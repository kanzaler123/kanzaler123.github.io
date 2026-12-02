---
id: quant-spec-decode
title: 模型量化与投机解码
titleEn: Quantization & SpecDecode
stage: 核心算法层
stageEn: Core Systems
stageOrder: 2
order: 3
prereqs: [chunked-pd-serving]
crossPrereqs: [roofline-arithmetic]
status: todo
deliverable: 单卡实测 W4A16(AWQ)/FP8 量化在不同 batch 下的收益拐点，并手写拒绝采样验证投机解码无损性
---

# 模型量化与投机解码

> **为什么要学**：回到 Roofline 第一性原理——LLM 推理的 Decode 阶段死死卡在 HBM 显存带宽上。对于单用户或小并发低延迟场景，在硬件带宽无法改变的前提下，打破物理延迟下限的唯二武器就是：**压缩每步读入字节数（量化）** 和 **读一次权重并行验证多个 Token（投机解码）**。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：小并发吐字速度被死死锁在“搬运整套模型权重”上，能打破这道物理墙的只有两招——把体重压缩 4 倍搬得更快（**INT4/FP8 量化**），或者搬一次体重顺手连验 5 个草稿字（**投机解码**）。
- **生活类比**：
  - **量化（AWQ / FP8）**：你每次搬运一本 16 公斤精装大辞典（BF16）只查 1 个词；把它压成 **4 公斤袖珍版（INT4）**，搬书速度快了近 4 倍！唯一怕把最重要的 1% 高频核心页印糊了，所以 **AWQ** 提前把这 1% 关键页字体放大再压缩，保住近乎无损精度。
  - **投机解码（Speculative Decoding）**：大师（大模型）审稿极准但翻书很慢，实习生（小草稿模型）写得飞快但偶有错字。与其让大师逐字从头写，不如让实习生先一口气飙 5 个字，大师翻**一次书**同时把 5 个字审完——对的直接签收，第一个错字按数学残差概率当场改对，**既快 2–3 倍又保证文章风格与大师亲笔 100% 一模一样！**
- **16 行零依赖可跑玩具**（10 行验证分组 INT4 压缩误差 + 投机解码理论加速比）：

```python
# 1. Per-Group 对称 INT4 量化（每组 4 个数压到 [-7, 7]，体积直降 4x！）
w = [0.12, -0.45, 0.89, -0.31]
scale = max(abs(v) for v in w) / 7.0
q = [max(-7, min(7, round(v / scale))) for v in w]
w_hat = [qi * scale for qi in q]
print(f"原始权重: {w}\nINT4编码: {q} | 还原最大误差 = {max(abs(a-b) for a,b in zip(w,w_hat)):.4f}")

# 2. 投机解码加速比公式：接受率 alpha=0.80，连猜 gamma=5 字，草稿耗时仅大模型 5%
alpha, gamma, c = 0.80, 5, 0.05
exp_tokens = (1 - alpha ** (gamma + 1)) / (1 - alpha)
speedup = exp_tokens / (1 + gamma * c)
print(f"投机解码 (alpha={alpha}, gamma={gamma}): 每轮平均吐 {exp_tokens:.2f} 字 -> 加速 {speedup:.2f}x (严格无损!)")
```

- **进入本节前记住这 3 个词**：
  1. **激活离群值（Outliers）**：极少数通道激活比其他通道大百倍，直接压扁朴素量化精度，催生了 AWQ 与 SmoothQuant；
  2. **Batch 收益拐点**：W4A16 只省带宽不加倍算力，小 Batch 狂飙 3×，大 Batch 进计算区后会被 BF16/FP8 反超；
  3. **修改版拒绝采样**：接受概率 $\min(1, p/q)$ + 残差分布 $\text{norm}(\max(0, p-q))$ 补采，数学上 100% 无损。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

算一笔无法绕开的物理速度上限账：
- **单卡 RTX 4090（带宽 $1.0\text{ TB/s}$）运行 7B BF16 模型（权重 $14\text{ GB}$）**：即便 GPU 算力无穷大（计算耗时为 0），每生成一个 Token 必须将 14 GB 权重完整扫一遍，单步耗时下限 $= 14 / 1000 = \mathbf{14\text{ ms}}$，单请求极限速度绝不可能超过 **$71\text{ tok/s}$**（算上实际带宽利用率和 KV 读取通常只有 $50 \sim 58\text{ tok/s}$）。
- **单卡 H100 SXM（$3.35\text{ TB/s}$）运行 70B BF16 模型（$140\text{ GB}$）**：物理延迟底线高达 **$41.8\text{ ms/tok}$**（$\le 24\text{ tok/s}$），而 Tensor Core 此时 **99.5% 都在空转**！

要突破这堵带宽墙，我们只有两条正交的物理学路径：

```mermaid
flowchart LR
    WALL["Decode 内存墙: 单步耗时 >= 读权重字节 / HBM 带宽"] --> Q["路径一: 量化 (压低每参数读取字节)"]
    WALL --> S["路径二: 投机解码 (一次读权重验证 gamma+1 个 Token)"]

    Q --> Q1["Weight-only W4A16 (AWQ / GPTQ + Marlin): 小 Batch 最高 3-4x 提速"]
    Q --> Q2["Weight+Act W8A8 (SmoothQuant / FP8): Prefill 与大 Batch 同步吃满 2x Tensor Core"]
    Q --> Q3["KV Cache 量化 (FP8 / INT8 KV): 长上下文并发容量翻倍"]

    S --> S1["Draft 廉价连猜 gamma 个 Token (小模型 / Medusa / EAGLE)"]
    S1 --> S2["Target 借空闲算力并行验证 gamma+1 位置"]
    S2 --> S3["修改版拒绝采样: 严格数学等价于原模型分布"]
```

## 2. 核心原理深挖

### 2.1 量化基础数学与“激活离群值（Outliers）”难题

低比特均匀量化将高精度浮点张量 $x$ 映射到 $b$-bit 整数 $q$，分为 **非对称（Asymmetric）** 与 **对称（Symmetric）** 两种：

$$
q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s \cdot (q - z)
$$

- **非对称量化**：$s = \frac{x_{\max} - x_{\min}}{2^b - 1},\; z = \operatorname{round}(-x_{\min} / s)$，充分利用整数域，适合非零中心分布（如 ReLU 后激活），但矩阵乘会多出零点交叉项开销；
- **对称量化**：$s = \frac{\max(|x|)}{2^{b-1}-1},\; z = 0$，GEMM 计算极致干净，工业界权重与 FP8 量化最常用。
- **量化粒度演进**：Per-Tensor（精度差）→ Per-Channel（权重按输出通道）→ **Per-Group（如 Group Size $= 128$）**——每 128 个 4-bit 权重共享 1 个 FP16 Scale，仅多占 $\frac{16}{128} = \mathbf{0.125\text{ bit/param}}$ 显存，却让 4-bit 精度大幅逼近 FP16！

**为什么大模型的激活值极难量化？（Dettmers *LLM.int8()* 核心发现）**
当 Transformer 超过 ~6.7B 参数后，隐藏层激活 $X$ 中约 $0.1\%$ 的固定特征通道会出现比其他通道大 **$10\times \sim 100\times$ 的系统性离群值（Outliers）**。如果直接对整行激活做 INT8 量化，巨大的 $\max(|X|)$ 会把缩放因子 $s$ 拉爆，导致其余 $99.9\%$ 正常激活值被全部压成 $0$ 或 $\pm 1$，困惑度（PPL）瞬间崩塌；而权重矩阵 $W$ 的分布则非常平滑均匀！

### 2.2 W4A16（GPTQ / AWQ）vs W8A8（SmoothQuant / FP8）与 Batch 收益拐点

围绕如何绕过激活离群值并匹配 GPU 硬件，业界演化出两大核心范式：

1. **Weight-only 量化（W4A16：权重 4-bit，激活保留 FP16/BF16）**：
   - **GPTQ（ICLR 2023）**：基于二阶海森矩阵 $H = 2 X^\top X$，逐列量化权重并用 $H^{-1}$ 将当前列的量化误差最优补偿到尚未量化的剩余列中。
   - **AWQ（MLSys 2024）**：发现保护那 **1% 与大激活通道相乘的显著权重** 即可保住绝大部分精度；为避免混合精度硬件灾难，AWQ 引入逐通道等价缩放：

     $$
     Y = X W = \left(X \cdot \operatorname{diag}(s)^{-1}\right)\left(\operatorname{diag}(s) \cdot W\right)
     $$

     将显著权重放大 $s_j > 1$ 倍（大幅压低其相对量化误差），并将逆缩放 $\operatorname{diag}(s)^{-1}$ 免费吸收到前一层 LayerNorm 权重中！推理期配合 **Marlin Kernel** 在寄存器内将 INT4 极速反量化（Dequantize）回 FP16，再喂给 FP16 Tensor Core。
2. **Weight + Activation 量化（W8A8：SmoothQuant INT8 / 原生 FP8）**：
   - **SmoothQuant（ICML 2023）**：用同样的数学等价变换，取迁移因子 $s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$（$\alpha \approx 0.5$），把激活离群值的极端尖峰**平滑迁移一半到原本好量化的权重上**，使 $X'$ 和 $W'$ 都能安全无损地落入 INT8，直接调用 **2× 算力的 INT8 Tensor Core**！
   - **原生 FP8（E4M3，Ada / Hopper / Blackwell）**：带 4 位指数位，天生兼容离群值动态范围（无需复杂离线校准），既将读权重字节减半，又激活 **2× 峰值的 FP8 Tensor Core**！

**关键定量洞察 — W4A16 的 Batch 收益拐点（高频必考）**：

| 量化方案 | 读权重字节 | 使用的计算单元 | 小 Batch（$B=1 \sim 16$，Memory-bound） | 大 Batch / Prefill（$B \ge 64$，Compute-bound） |
| :--- | :---: | :--- | :---: | :---: |
| **BF16 基线** | $2\Psi$ | BF16 Tensor Core ($1\times$) | $1.0\times$（基线） | $1.0\times$（基线） |
| **W4A16 (AWQ + Marlin)** | **$0.5\Psi$** | FP16 TC ($1\times$) + 反量化指令 | **极快（$2.5\times \sim 3.5\times$）** | **收益归零甚至反慢（$0.85\times \sim 1.0\times$）** |
| **W8A8 (FP8 / SmoothQuant)** | $1.0\Psi$ | **FP8/INT8 TC ($2\times$)** | 较快（$1.6\times \sim 1.9\times$） | **持续极快（$1.5\times \sim 1.9\times$）** |

为什么 W4A16 会在大 Batch 反被 BF16 追平甚至反超？因为 W4A16 仅压缩了**显存带宽需求（减至 $1/4$）**，**并没有提升 Tensor Core 峰值算力**（依然走 $1\times$ FP16 TC）！因此它的 Roofline 拐点提前到普通 BF16 拐点的 **$\mathbf{1/4}$**（如 H100 上 $B^* \approx 295 / 4 \approx 74$，RTX 4090 上约 $40 \sim 60$）：一旦 $B > B^*$ 进入 Compute-bound，W4A16 读权重快的红利彻底消失，反而还要白白支付 INT4 $\to$ FP16 的反量化指令延迟！

### 2.3 投机解码（Speculative Decoding）与修改版拒绝采样无损证明

核心直觉（Leviathan et al., ICML 2023）：小批量 Decode 算 1 个 Token 和同时并行算 $\gamma + 1$ 个 Token（例如 $\gamma = 5$），只要 $(\gamma + 1) \ll T^*$，GPU 耗时几乎一模一样（都是读一遍大模型权重）！
于是让一个极快的草稿模型 $q$ 先自回归连猜 $\gamma$ 个 Token $x_1, \dots, x_\gamma$，再交给目标大模型 $p$ 做 **1 次并行前向验证**。

**修改版拒绝采样（Modified Rejection Sampling）精确流程**：
依次检验 $i = 1, \dots, \gamma$ 的草稿 Token $x_i \sim q_i(\cdot)$：
1. 生成均匀随机数 $r \sim \mathcal{U}(0, 1)$；
2. 若 $r < \min\!\left(1,\; \frac{p_i(x_i)}{q_i(x_i)}\right)$，**接受** $x_i$，继续验下一个；
3. 否则在位置 $i$ **拒绝** $x_i$，丢弃 $x_{i+1:\gamma}$，立即从**残差归一化分布 $p'_i$** 重采样一个修正 Token 并结束本轮：

   $$
   p'_i(x) = \operatorname{norm}\!\left(\max(0,\; p_i(x) - q_i(x))\right) = \frac{\max(0,\; p_i(x) - q_i(x))}{\sum_y \max(0,\; p_i(y) - q_i(y))}
   $$

4. 若全部 $\gamma$ 个草稿均通过，则直接从 Target 已并行算出的第 $\gamma + 1$ 个位置采样 $x_{\gamma+1} \sim p_{\gamma+1}(\cdot)$（单轮最多狂赚 $\gamma + 1$ 个 Token！）。

**为什么最终输出分布与原大模型 $p(x)$ 数学上 100% 严格等价？**
设该位置被拒绝的总概率为 $\beta$：

$$
\beta = \sum_{y} q(y)\left(1 - \min\!\left(1, \frac{p(y)}{q(y)}\right)\right) = \sum_y \max(0,\; q(y) - p(y))
$$

因为 $\sum_y p(y) = \sum_y q(y) = 1$，把正差值与负差值拆开必有恒等式 $\sum_y \max(0, p(y) - q(y)) = \sum_y \max(0, q(y) - p(y)) = \beta$！于是对词表中**任意** Token $x$，最终采样到 $x$ 的全概率为：

$$
\begin{aligned}
P(\text{out} = x) &= P(\text{draft } x \text{ 且直接接受}) + P(\text{任意草稿被拒}) \cdot p'(x) \\
&= q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right) + \beta \cdot \frac{\max(0,\; p(x) - q(x))}{\beta} \\
&= \min(q(x), p(x)) + \max(0,\; p(x) - q(x)) = \mathbf{p(x)} \quad \blacksquare
\end{aligned}
$$

### 2.4 加速比公式、演进路线（Medusa / EAGLE）与大 Batch 失效边界

设单步平均接受概率为 $\alpha$，草稿模型与目标模型单步耗时之比为 $c = t_{\text{draft}} / t_{\text{target}}$，则每轮期望产出 Token 数与小 Batch 端到端加速比为：

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad \text{Speedup} \approx \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)\,(1 + \gamma c)}
$$

代入典型数据 $\alpha = 0.8, \gamma = 5, c = 0.05 \Rightarrow \mathbb{E}[\text{tokens}] = 3.69,\; \text{Speedup} \approx \mathbf{2.95\times}$！
- **架构演进**：独立小模型（双套 KV Cache 运维重）→ **Medusa**（顶层并挂多个并行头，缺乏草稿间依赖接受率一般）→ **EAGLE / EAGLE-2 / EAGLE-3**（复用 Target 倒数第二层隐状态特征 + 单层超轻自回归草稿头 + 动态草稿树验证，实测单步平均接受 $3.5 \sim 5.5$ Token，加速 $2.5\times \sim 4\times$）→ **Prompt Lookup / N-gram**（代码编辑、RAG 摘要场景直接零算力从上下文拷贝片段做草稿！）。
- **大 Batch 失效边界**：当服务器在线并发 Batch $B$ 已经把算力打满（$B \approx T^*$）时，投机解码让 Target 单步并行计算量暴增至 $B(\gamma + 1)$，验证时间不再“免费”而是随 $\gamma + 1$ 线性暴涨，所有被拒绝的草稿都变成纯粹的算力浪费——**高并发 Compute-bound 时开启投机解码反而会大幅拉低整体吞吐！**

## 3. 工程实战与最小可运行代码

### 代码一：手写投机解码修改版拒绝采样 + 20 万次蒙特卡洛严格无损验证

```python
# save as: spec_decode_proof_sim.py
import torch
import torch.nn.functional as F


def speculative_sample_one_step(p: torch.Tensor, q: torch.Tensor, n_samples: int = 200_000):
    """
    批量执行修改版拒绝采样，实测检验经验分布是否严格等于目标分布 p
    p, q: [V] 合法概率分布
    """
    # 1. 从草稿分布 q 批量采样提案 x
    x = torch.multinomial(q, num_samples=n_samples, replacement=True)
    # 2. 按概率 min(1, p(x)/q(x)) 决定是否接受
    accept_prob = torch.clamp(p[x] / q[x].clamp_min(1e-12), max=1.0)
    u = torch.rand(n_samples, device=p.device)
    accepted = u < accept_prob

    # 3. 被拒绝的样本从残差分布 norm(max(0, p - q)) 补采
    residual = torch.clamp(p - q, min=0.0)
    n_rej = int((~accepted).sum().item())
    out = x.clone()
    if n_rej > 0 and residual.sum() > 0:
        p_prime = residual / residual.sum()
        out[~accepted] = torch.multinomial(p_prime, num_samples=n_rej, replacement=True)

    emp_p = torch.bincount(out, minlength=p.numel()).float() / n_samples
    tvd = 0.5 * (emp_p - p).abs().sum().item()
    acc_rate = accepted.float().mean().item()
    return emp_p, tvd, acc_rate


def simulate_speedup_grid(c: float = 0.05):
    print(f"\n=== 投机解码理论加速比矩阵 (草稿开销比 c = {c}) ===")
    header = "alpha \\ gamma | " + " | ".join(f"g={g:2d}" for g in [1, 2, 3, 4, 5, 6, 8])
    print(header)
    print("-" * len(header))
    for alpha in [0.5, 0.65, 0.8, 0.9]:
        vals = []
        for g in [1, 2, 3, 4, 5, 6, 8]:
            exp_tok = (1.0 - alpha ** (g + 1)) / (1.0 - alpha)
            spd = exp_tok / (1.0 + g * c)
            vals.append(f"{spd:4.2f}x")
        print(f"   alpha={alpha:.2f} | " + " | ".join(vals))


if __name__ == "__main__":
    torch.manual_seed(0)
    V = 32
    logits_p = torch.randn(V) * 1.5
    logits_q = logits_p + torch.randn(V) * 0.7  # 模拟略有偏差的草稿模型
    p = F.softmax(logits_p, dim=-1)
    q = F.softmax(logits_q, dim=-1)

    emp_p, tvd, acc_rate = speculative_sample_one_step(p, q, n_samples=300_000)
    theory_acc = torch.minimum(p, q).sum().item()
    print(f"Empirical Accept Rate = {acc_rate:.4f} | Theory sum(min(p,q)) = {theory_acc:.4f}")
    print(f"Total Variation Distance (TVD) vs exact Target p: {tvd:.5f} (趋近 0 -> 严格无损!)")
    simulate_speedup_grid(c=0.05)
```

### 代码二：单卡暴露 W4A16（反量化开销）vs BF16 vs FP8 Batch 拐点微基准

```python
# save as: quant_inflection_microbench.py
import torch


def bench_ms(fn, iters=50):
    for _ in range(10): fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


if __name__ == "__main__":
    K, N = 4096, 11008  # Llama-7B FFN 单层权重形状
    W_bf16 = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    # 模拟打包的 INT4 权重（2 个 4-bit 打包进 1 个 uint8，体积仅为 BF16 的 1/4）
    W_packed = torch.randint(0, 255, (K // 2, N), device="cuda", dtype=torch.uint8)
    scales = torch.randn(K // 128, N, device="cuda", dtype=torch.bfloat16) * 0.01

    def w4a16_unfused(x):
        # 教学演示反量化：真实 Marlin 会在寄存器内融合解包，拐点比非融合更高但趋势完全一致
        lo = (W_packed & 0x0F).to(torch.bfloat16) - 8.0
        hi = ((W_packed >> 4) & 0x0F).to(torch.bfloat16) - 8.0
        w_deq = torch.cat([lo, hi], dim=0) * scales.repeat_interleave(128, dim=0)
        return x @ w_deq

    print(f"权重形状 [{K}, {N}] | BF16={W_bf16.numel()*2/1e6:.1f} MB vs Packed-INT4={W_packed.numel()/1e6:.1f} MB")
    print(f"{'Batch B':>8s} | {'BF16 (ms)':>10s} | {'BF16 TFLOPS':>12s} | {'备注 (Roofline 区间)':>24s}")
    print("-" * 64)
    for B in [1, 4, 16, 32, 64, 128, 256, 512]:
        x = torch.randn(B, K, device="cuda", dtype=torch.bfloat16)
        t_bf16 = bench_ms(lambda: x @ W_bf16)
        tflops = (2.0 * B * K * N) / (t_bf16 * 1e-3) / 1e12
        regime = "Memory-bound (W4A16 黄金区)" if B <= 32 else ("拐点过渡区" if B <= 128 else "Compute-bound (FP8 主场)")
        print(f"{B:8d} | {t_bf16:10.4f} | {tflops:12.2f} | {regime:>24s}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Song Han 教授公开课 `MIT 6.5940` (*EfficientML.ai*)**（PTQ/QAT 体系、激活离群值规律与权重/激活量化权衡）与 **`romitjain/awesome-llm-systems`**（推理系统加速全景）融通在同一张 **Decode Roofline 坐标系** 上，会得到一个极其通透的全局认知：**量化（Quantization）与投机解码（Speculative Decoding）并非两项毫不相干的技巧，而是分别沿 Roofline 图纵轴与横轴协同改造 Decode 物理瓶颈的两大正交杠杆！**

#### 统一视角一：Roofline 坐标轴上的“量化 × 投机解码”正交位移

回看推理阶段特性（衔接 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) 与 [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/)），Decode 单步耗时受控于 $t(B) = \max\!\left(\frac{b_w \Psi}{\text{BW}_{\text{HBM}}},\; \frac{2\Psi B}{\text{Peak}_{p}}\right)$：
1. **W4A16 量化（AWQ / GPTQ + Marlin）—— 压低内存斜坡，左移拐点 $4\times$**：
   - 权重每参数字节 $b_w$ 从 $2\text{ B}$ 压至 $0.5\text{ B}$（含 Group-128 Scale 共 $0.5156\text{ B}$），但计算单元依然是 $1\times$ FP16 Tensor Core，且叠加了寄存器解包反量化开销 $\delta_{\text{deq}}$。因此 **W4A16 的反量化收益拐点（Break-Even Batch Size $B^*$）** 为：

     $$
     B^*_{\text{W4A16}} \approx \frac{\text{Peak}_{\text{FP16}}}{\text{BW}_{\text{HBM}}} \cdot \frac{b_{w,\text{INT4}}}{b_{w,\text{BF16}}} \cdot \frac{1}{1 + \delta_{\text{deq}}} \approx \frac{1}{4} T^*_{\text{BF16}}
     $$

   - **定量解读（MIT 6.5940 核心结论）**：在 H100 上 $B^*_{\text{W4A16}} \approx 60\text{–}74$（RTX 4090 上约 $40\text{–}60$）。当在线并发 $B \ll B^*$ 时，W4A16 享受近 **$2.5\times \sim 3.5\times$ 带宽红利**；一旦 $B$ 跨过 $B^*$ 进入 Compute-bound 平台，W4A16 撞上 FP16 算力顶棚却还要多付反量化指令，被 BF16 追平甚至反超！
2. **W8A8 / 原生 FP8 量化（SmoothQuant / Hopper FP8）—— 内存带宽减半 + 算力顶棚翻倍 $2\times$**：
   - 同时砍掉 50% 权重字节 **并解锁 $2\times$ 峰值的 INT8 / FP8 Tensor Core**，Roofline 拐点位置几乎不变，却让整条斜坡和水平顶棚全线抬升近 $2\times$——因此无论小 Batch Decode、高并发 Decode 还是长文本 Prefill 都能稳定提速 **$1.5\times \sim 1.9\times$**！
3. **投机解码（Draft / EAGLE-3）—— 横向向右推送算术强度**：
   - 在线并发为 $B$ 时，通过一次权重读取并行验证 $B(\gamma+1)$ 个位置（或树验证的 $B \cdot N_{\text{tree}}$ 个节点），直接把工作点沿横轴右推 $(\gamma+1)\times$ 去吃掉原本闲置的 Tensor Core 算力！
   - **两者叠加与共有的大 Batch 失效边界**：W4A16 与投机解码叠加时须特别警惕——因为 W4A16 已把拐点左移到 $B^*_{\text{W4A16}} \approx 50$，若再叠加 $\gamma=5$（有效验证 Token 扩至 $6B$），哪怕 $B=10$ 就可能一脚踩进 Compute-bound！因此在高并发生产集群中，黄金搭配是 **FP8 W8A8 + 自适应动态投机长度 $\gamma(B)$**（且投机验证阶段天然可与下游 [constrained-decoding](/notes/05-capstone-and-internship/constrained-decoding/) 的文法掩码预校验结合）。

#### 统一视角二：`MIT 6.5940` PTQ / QAT 与离群值破解全景表

| 路线 / 方法 | 精度形态 | 应对激活离群值的数学本质 | 校准/训练成本 | 最佳部署画像 |
| :--- | :---: | :--- | :--- | :--- |
| **QAT** (量化感知训练) | 任意 | 训练期引入 STE 伪量化，让权重端到端适应舍入误差 | 极高（需大量步数微调） | 极低比特（W2 / 1.58-bit）或精度零容忍场景 |
| **GPTQ** (ICLR '23) | W4A16 | 利用海森逆矩阵 $H^{-1}=(2X^\top X)^{-1}$ 逐列向未量化权重补偿误差 | 中等（依赖校准集，易轻微过拟合） | 离线单卡低并发部署 |
| **AWQ** (MLSys '24) | W4A16 | 保护 1% 显著权重通道：$s_j \propto s_{X,j}^\alpha$ 放大权重、$s_j^{-1}$ 吸收进前置 Norm | **极低（20 点网格搜索，泛化极强）** | **单卡 / 小并发 ($B \le 32$) 极致低延迟** |
| **SmoothQuant** (ICML '23) | W8A8 INT8 | $s_j = \frac{\max(\lvert X_j\rvert)^\alpha}{\max(\lvert W_j\rvert)^{1-\alpha}}$ 将激活离群值平滑迁移一半到权重 | 极低（~512 样本统计通道峰值） | Ampere (A100/3090 无原生 FP8) 大并发吞吐 |
| **原生 FP8 (E4M3)** | W8A8 FP8 | 4 位指数天生容纳大动态范围，辅以 Per-Token/Block 缩放 | **近零（Dynamic Scaling 无需离线校准）** | **Ada / Hopper / Blackwell 生产集群主力** |

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `mit-han-lab/llm-awq` 与 Marlin 极速反量化内核

- **核心模块路径**：
  - `awq/quantize/auto_scale.py`：`auto_scale_block()`、`_search_module_scale()`、`apply_scale()`
  - `awq/quantize/auto_clip.py`：`auto_clip_block()`（在缩放后进一步按 Group 裁剪权重极值，压低量化步长）
  - 推理侧配套：`IST-DASLab/marlin` (`marlin/marlin_cuda_kernel.cu`) 及 vLLM `vllm/model_executor/layers/quantization/awq_marlin.py`
- **关键机制与工程取舍**：
  1. **零反传无过拟合的缩放搜索（`auto_scale.py`）**：AWQ 刻意不做梯度下降微调权重，而是先采集每层输入激活的通道均值 $s_X = \operatorname{mean}(|X|, \text{dim}=0)$，在 $\alpha \in [0, 1]$ 上做 **20 步一维网格搜索**，令 $s = s_X^\alpha$（并做几何均值归一化防数值溢出），直接选出使块重构误差 $\|Q(W \cdot \operatorname{diag}(s)) (\operatorname{diag}(s)^{-1} X) - WX\|_F^2$ 最小的 $\alpha^*$。随后 `apply_scale()` 将 $\operatorname{diag}(s)^{-1}$ 静态融合进前一层 RMSNorm/LayerNorm 或前驱线性投影，**推理期零额外算子开销**！
  2. **Marlin 为何比朴素 AWQ CUDA Kernel 快 $2\times \sim 3\times$？** 直接在线性布局里把 8 个 INT4 解包成 FP16 会触发海量移位与类型转换指令并导致共享内存冲突。Marlin 做了两步极致改造：① **离线权重重排（Repacking）**：加载模型时按 Tensor Core `mma.sync.m16n8k16` 寄存器碎片排布预先打乱并打包 INT4 权重，使 Warp 读入后零重排直进寄存器；② **PTX 位级魔法反量化 + `cp.async` 流水**：在寄存器内用极少量 `lop3`（三元逻辑指令）与 `sub.f16x2` 一次把 4-bit 整数直接拼成合法 IEEE-754 FP16 尾数再减去魔数偏置，完全绕开慢速 `int-to-float` 转换指令，并用多级 `cp.async` 异步流水与 Split-K 归约在小 $B$ 下逼近 90%+ HBM 带宽极限！

#### 2. `mit-han-lab/smoothquant`：跨层平滑迁移的简洁实现

- **核心模块路径**：
  - `smoothquant/calibration.py`：`get_act_scales()`（注册 PyTorch `forward_hook` 扫描约 512 条 Pile 样本，记录每个线性层输入张量按列的最大绝对值 $\max(|X_j|)$）
  - `smoothquant/smooth.py`：`smooth_ln_fcs()`（核心平滑变换函数）、`smooth_lm()`
- **工程细节与边界处理**：
  - `smooth_ln_fcs()` 面对 QKV 共享同一前驱 `LayerNorm` 的情况，取所有并列线性层同一输入通道的最大权重幅值 $\max_k |W^{(k)}_j|$ 计算统一平滑因子 $s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$，随后原地执行 `ln.weight /= s`、`ln.bias /= s`、`fc.weight *= s`，并用 `.clamp(min=1e-5)` 防止全零死通道除零炸出 `NaN`。平滑后直接导出给 TensorRT-LLM / CUTLASS 的 `W8A8` INT8 Tensor Core 线性层执行。

#### 3. `SafeAILab/EAGLE`（EAGLE-1 → EAGLE-2 → EAGLE-3）：特征级自回归草稿与树形验证

- **核心模块路径**：
  - `eagle/model/ea_model.py`：`EaModel.eagenerate()`、`tree_decoding()`、`evaluate_posterior()`（统一管理目标大模型前向、动态草稿树展开与树形修改版拒绝采样）
  - `eagle/model/cnets.py`（EAGLE-1/2 单层特征预测草稿头）与 `eagle/model/cnets1.py` / `traineagle3/`（**EAGLE-3 多层特征融合与 Training-Time Test 训练脚本**）
- **三代演进的关键数据结构与工程突破**：
  1. **EAGLE-1（特征级自回归 + Tree Attention Mask）**：直接拿小模型猜 Token 面临采样随机性干扰，而 Target 倒数第二层隐藏特征 $f_t$ 的结构规律性强得多。EAGLE-1 把当前步的目标特征 $f_t$ 与已采样出的下一个 Token 嵌入 $e_{t+1}$ 拼接送入**仅 1 层的超轻量 Transformer 草稿头**预测 $f_{t+1}$（复用 Target 冻结的 `lm_head` 得草稿概率 $q$），并把多条候选路径组织成一棵草稿树，构造定制的 **Tree Attention Mask**（每个树节点仅可见其祖先路径与历史上下文），让 Target 在 **1 次前向内并行验证整棵草稿树**！
  2. **EAGLE-2（上下文感知动态草稿树）**：发现不同语境下模型确定性差异巨大（写样板代码时草稿置信度高达 0.99，开放创作时仅 0.4）。EAGLE-2 用草稿头每层的累计条件概率实时剪枝和扩展树形拓扑，深度动态拉长，在不增加验证节点总数的前提下显著提高平均接受长度 $\tau$。
  3. **EAGLE-3（彻底摘除特征回归枷锁 + 多层特征融合 + Training-Time Test）**：
     - **致命瓶颈发现**：EAGLE-1/2 强迫草稿头用 L1/SmoothL1 损失去拟合 Target 顶层特征 $f_{t+1}$，这一过强约束反而限制了草稿头表达力，导致加大训练数据后接受长度 $\tau$ 几乎不再增长！
     - **两大重构**：① **放弃特征预测损失，直连词表 Token 蒸馏 + 多层特征融合**：不再只看倒数第二层，而是将 Target **浅层（低层语法）、中层（结构）、深层（语义）三层隐藏状态拼接后经线性投影融合**喂给草稿头，并直接在词表分布上用交叉熵监督；② **Training-Time Test（训练期多步自回归展开）**：训练时不再只喂 Target 的真值特征（Teacher Forcing），而是让草稿头用自己上一步吐出的草稿特征连续多步递推预测，彻底抹平“训练吃真特征、推理吃自产特征”的暴露偏差（Exposure Bias）！

---

### 4.3 核心论文精要与复现桥梁

#### 论文一：AWQ（Lin et al., MLSys 2024）
*《AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration》*

- **核心问题**：将 LLM 权重压至 4-bit（W4A16）时，直接 RTN（Round-to-Nearest）量化会导致严重精度崩塌；若仅把 1% 显著权重保留 FP16 做混合精度，硬件访存不规则会彻底毁掉 GPU 吞吐。
- **核心机制与洞察**：发现权重显著性并非由权重自身大小决定，而是由**与之相乘的激活幅值**决定（保护 0.1%–1% 大激活对应权重通道即可挽回绝大部分 PPL）。通过等价通道缩放 $W' = \operatorname{diag}(s) W,\; X' = X \operatorname{diag}(s)^{-1}$ 放大显著权重，令其相对舍入误差下降为 $1/s$ 倍（数学上无损吸收进前置 Norm），在不引入任何混合精度分支的前提下实现近无损 4-bit 压缩与小 Batch 下 **$2.5\times \sim 3.5\times$** 实测提速；同时牢记其大于拐点 $B^*_{\text{W4A16}}$ 后反输 BF16/FP8 的硬件边界。
- **单卡 / 本地复现桥梁**：运行本节点 Lab 1，在单卡上用 vLLM 对比同一 7B 模型的 `BF16` vs `AWQ-Marlin` vs `FP8` 在 `batch = 1 / 4 / 16 / 32 / 64 / 128` 下的吞吐曲线，亲手抓出 AWQ-Marlin 相对加速比跌回 $1.0\times$ 的精确拐点 $B^*$。

#### 论文二：SmoothQuant（Xiao et al., ICML 2023）
*《SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models》*

- **核心问题**：激活中约 0.1% 固定通道存在 $10\times\sim 100\times$ 离群值，导致常规 W8A8 INT8 量化精度崩溃，无法启用 GPU 的 $2\times$ 峰值 INT8 Tensor Core。
- **核心机制与公式**：利用数学等价缩放变换，将平滑因子设为：

  $$
  s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}, \qquad Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W) = \hat{X}\hat{W}
  $$

  在典型 $\alpha = 0.5$ 下把激活离群值的量化难度均匀转嫁一半给原本平坦的权重矩阵，以零推理期额外算子开销将 W8A8 精度拉回 FP16 水平，实现最高 $1.56\times$ 端到端提速与 $2\times$ 显存压缩。
- **单卡 / 本地复现桥梁**：在本地单卡加载一个 1.5B–7B 开源模型，跑 16 条校准文本 Hook 统计 `q_proj`/`gate_proj` 输入激活的逐通道最大值分布，可视化对比平滑前后的通道尖峰倍数（通常从 $50\times+$ 骤降至 $< 8\times$）及 INT8 模拟量化前后输出余弦相似度变化。

#### 论文三：Speculative Decoding（Leviathan et al. / Chen et al., ICML 2023）
*《Fast Inference from Transformers via Speculative Decoding》*

- **核心问题**：自回归 Decode 每步仅吐 1 个 Token 导致 Memory-bound 严重浪费算力，但常规近似加速（剪枝/蒸馏）会破坏原大模型输出分布。
- **核心机制与定量公式**：小模型 $q$ 串行提议 $\gamma$ 个 Token，大模型 $p$ 借闲置算力一次并行验证 $\gamma+1$ 个位置；配合**修改版拒绝采样**（以 $\min(1, p(x)/q(x))$ 接受，拒绝时从残差分布 $p'(x) = \operatorname{norm}(\max(0, p(x)-q(x)))$ 重采样），数学上 100% 严格保持目标分布 $p$ 无损！单轮期望产出 Token 数与小 Batch 理论加速比为：

  $$
  \mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad \text{Speedup} \approx \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(1 + \gamma c)}
  $$

- **单卡 / 本地复现桥梁**：运行本节点第 3 节 30 万次蒙特卡洛 TVD 归零验证 + Lab 2 的单卡双模型（`Qwen2.5-0.5B` + `3B`）带精确 `past_key_values.crop()` 回滚的真实投机解码闭环，实测代码补全（高 $\alpha \approx 0.85$）与开放写作（低 $\alpha \approx 0.55$）的真实加速差异。

#### 论文四：EAGLE-3（Li et al., NeurIPS 2025, `SafeAILab/EAGLE`）
*《EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test》*

- **核心问题**：EAGLE-1/2 受限于“显式回归目标顶层特征”的约束，草稿头表达上限受锁，即使把草稿训练数据扩大数倍，平均接受长度 $\tau$ 也停滞不前。
- **核心机制与突破**：彻底移除特征预测约束，转为**直接预测下一 Token 分布**，结合 **多层特征融合（低/中/高层隐藏状态拼接投影）** 与 **Training-Time Test（训练期多步自展开喂入自身预测状态）**，不仅打破了数据扩展天花板（随训练数据增多 $\tau$ 持续攀升），还把单轮平均接受长度 $\tau$ 推高至 **$5.0 \sim 6.5$ Tokens**（较 EAGLE-2 再提速 1.4×，较原生 BF16 Decode 实现 **$3\times \sim 6.5\times$** 严格无损加速！）。
- **单卡 / 本地复现桥梁**：在单张消费级 GPU 上用 `SafeAILab/EAGLE` 或 SGLang / vLLM 原生集成的 EAGLE-3 开关加载开源草稿头，在「代码生成（HumanEval）/ 对话（MT-Bench）/ 数学推理（GSM8K）」三类任务上对比 Vanilla Decode 与 EAGLE-3 的平均接受长度 $\tau$、端到端 `tok/s` 以及并发增大到 `batch=32/64` 时的动态衰减规律。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 公开课 / 资料库 | `MIT 6.5940` (*EfficientML.ai*, Song Han) · `romitjain/awesome-llm-systems` | PTQ/QAT 体系、激活离群值规律、W4A16 反量化拐点 $B^*_{\text{W4A16}}$、量化 × 投机解码正交 Roofline 位移模型 | [MIT 6.5940 EfficientML.ai](https://hanlab.mit.edu/courses/2024-fall-65940) · [awesome-llm-systems](https://github.com/romitjain/awesome-llm-systems) |
| 标杆源码 / 论文 | `mit-han-lab/llm-awq` · **AWQ** (MLSys 2024) · `IST-DASLab/marlin` | 1% 显著权重激活感知缩放、20 点网格搜索融合前置 Norm、Marlin 权重重排与 PTX `lop3` 寄存器反量化 | [GitHub: mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) · [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) |
| 标杆源码 / 论文 | `mit-han-lab/smoothquant` · **SmoothQuant** (ICML 2023) | $s_j=\max(\lvert X_j\rvert)^\alpha/\max(\lvert W_j\rvert)^{1-\alpha}$ 迁移激活尖峰至权重，零推理开销解锁 $2\times$ INT8 Tensor Core | [GitHub: mit-han-lab/smoothquant](https://github.com/mit-han-lab/smoothquant) · [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) |
| 奠基论文 | **Speculative Decoding** (Leviathan et al. / Chen et al., ICML 2023) | 修改版拒绝采样 + 残差分布 $p'$ 严格无损等价证明、期望产出 $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ 与大 Batch 失效边界 | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) |
| 标杆源码 / 论文 | `SafeAILab/EAGLE` · **EAGLE-3** (NeurIPS 2025) | EAGLE-1/2 特征草稿与动态树验证演进；EAGLE-3 去特征约束 + 多层隐藏特征融合 + Training-Time Test 推高接受长度 $\tau$ | [GitHub: SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE) · [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) |
| 跨节点衔接 | 上下游关联专题 | Decode 带宽受限根因、Chunked Prefill/PD 并发调度与结构化约束解码协同 | [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) · [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/) · [constrained-decoding](/notes/05-capstone-and-internship/constrained-decoding/) |


## 5. 知识掌握清单
- [ ] 能准确写出对称/非对称量化公式，说明 Group-wise 128 量化每参数仅增加 $0.125\text{ bit}$ 的开销来源
- [ ] 能讲清大模型激活离群值（Outliers）导致朴素 INT8 崩塌的原因，以及 SmoothQuant 与 AWQ 各自的数学破解之道
- [ ] 能定量画清 W4A16（AWQ + Marlin）与 W8A8（FP8 / SmoothQuant）随 Batch Size 变化的加速比拐点曲线
- [ ] 理解 FP8 KV Cache 量化如何同时提升 Decode 注意力带宽效率与长上下文并发容量
- [ ] 能不看资料现场推导出投机解码修改版拒绝采样（含残差分布 $p'(x)$）与原模型 $p(x)$ 严格等价的数学证明
- [ ] 能运用期望生成 Token 数公式 $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ 评估不同接受率 $\alpha$ 与草稿开销 $c$ 下的最优步长 $\gamma$
- [ ] 对比独立 Draft Model、Medusa、EAGLE 与 Prompt Lookup 的优缺点及适用业务场景
- [ ] 能用 Roofline 解释为何大并发 Compute-bound 时开启投机解码反而会降低系统总吞吐

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现 Per-Group INT4 量化、AWQ 通道缩放与无损投机解码拒绝采样，再运行 `python scripts/run-labs.py --node quant-spec-decode`（`--mode bugs` 复现拒绝采样有偏 Bug 与离群通道崩塌）。

### Lab 1：单卡 vLLM 量化收益拐点实测（`./labs/lab1_quant_batch_inflection.py`）
1. **实验步骤**：在单卡上用 vLLM 分别加载同一基座模型（如 `Qwen2.5-7B-Instruct`）的 ① **BF16**；② **AWQ (W4A16, 自动走 Marlin 内核)**；③ **FP8 (W8A8，若为 RTX 40 系列 Ada 或 Hopper)**，在固定输入 512 / 输出 128 下测试 `batch = 1 / 4 / 16 / 32 / 64 / 128` 对应的 Decode 吞吐（tok/s）与 Prefill TTFT，画出 `Batch Size vs 相对 BF16 加速比` 曲线。
2. **预期量化验证**：
   - `batch = 1` 时，AWQ (Marlin) 应比 BF16 快 **$2.0\times \sim 3.0\times$**；
   - 随着 Batch 升至 `64–128`，AWQ 相对加速比会明显回落并趋近甚至跌破 $1.0\times$，而 FP8 在全 Batch 区间及 Prefill 均稳定保持 **$1.4\times \sim 1.8\times$** 优势！
3. **常见踩坑点**：① **老卡强跑 FP8 走软件模拟**：RTX 30 系列（Ampere, sm_86）硬件没有原生 FP8 Tensor Core，强跑 FP8 会触发反量化回 FP16，测不到 W8A8 算力翻倍收益（RTX 3090 应对比 SmoothQuant INT8 或聚焦 BF16 vs AWQ-Marlin）；② 启动 vLLM 时务必检查日志确认 AWQ 已命中 `awq_marlin` 而非低效的朴素 `awq` CUDA kernel。

### Lab 2：单卡真实双模型（0.5B + 3B）带 KV 回滚投机解码闭环（`./labs/lab2_real_spec_decode.py`）
1. **实验步骤**：用 Hugging Face `transformers` 在单卡同时加载 `Qwen2.5-0.5B-Instruct`（Draft）与 `Qwen2.5-3B-Instruct`（Target），手写完整投机解码循环：① Draft 带 `past_key_values` 串行生成 $\gamma=5$ 个 Token 与概率 $q_{1:\gamma}$；② Target 一次性喂入这 5 个 Token 并行前向产出 $p_{1:6}$；③ 执行修改版拒绝采样，算出接受位置 $k$ 后，**精确截断/回滚两个模型的 `past_key_values` 到 `prev_len + k + 1`**！对比 Greedy（$T=0$）与采样（$T=0.8$）在「Python 代码补全」vs「开放式故事续写」上的平均接受率 $\alpha$ 与墙钟加速比。
2. **预期量化验证**：代码补全任务结构性强，平均接受率 $\alpha$ 通常高达 **$0.75 \sim 0.88$**（每步产出 $3 \sim 4$ Token），端到端加速 **$1.6\times \sim 2.4\times$**；开放故事续写熵更高，$\alpha$ 降至 $0.5 \sim 0.65$，加速比显著收窄。
3. **常见踩坑点**：① **KV Cache 长度差 1 位（Off-by-one Bug）**：一旦第 $k$ 个草稿被拒，Target 本轮其实已经把 $\gamma$ 个草稿全写进了 KV Cache，必须调用 `cache.crop(valid_len)` 精确裁掉被拒及之后的脏 KV，否则后续输出会瞬间乱码；② 确保 Draft 和 Target 共享**完全一致的 Tokenizer 词表**（同家族如 Qwen2.5-0.5B 与 3B/7B 词表尺寸需校验对齐）。

## 7. 过关自检题（含折叠参考要点）

1. **为什么同样是量化，W4A16（AWQ + Marlin Kernel）在 `batch = 1` 时能提速 2~3 倍，但在长 Prompt Prefill 或 `batch = 128` 时反而可能和 BF16 持平甚至变慢？**

<details><summary>参考思路与定量要点</summary>

- **小 Batch（Memory-bound）**：耗时完全取决于把权重从 HBM 读进片上的时间。W4A16 将权重压缩至 1/4 字节，理论带宽加速接近 $4\times$（扣除激活/KV 与反量化开销后实测 $2\times \sim 3\times$）。
- **大 Batch / Prefill（Compute-bound）**：W4A16 仅压缩存储与传输，真正计算时仍须在片上反量化成 FP16 并走 **$1\times$ FP16 Tensor Core**，峰值算力与 BF16 完全一样！一旦批次 Token 数越过 $T^*_{\text{W4A16}} \approx \frac{1}{4} T^*_{\text{BF16}}$，瓶颈转为算力受限，W4A16 省带宽的优势完全失效，多出来的 INT4→FP16 解包反量化指令反而成为纯负开销，因此性能被 BF16 追平甚至反超。

</details>

2. **SmoothQuant 与 AWQ 都是为了解决“激活离群值”导致的量化精度崩塌，请精准对比两者的设计目标与数学做法有何不同？**

<details><summary>参考思路与定量要点</summary>

- **设计目标不同**：SmoothQuant 面向 **W8A8（激活也要量化为 INT8）**，必须压低激活里的尖峰；AWQ 面向 **W4A16（激活保持 FP16 不量化）**，目标是重点保护与大激活通道相乘的那 1% 显著权重，避免 4-bit 舍入误差被大激活放大。
- **数学手法相反却同源（均利用 $XW = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$ 等价变换）**：
  - **SmoothQuant** 取 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ 除以 $X$、乘给 $W$，把激活离群值的极端动态范围**平滑转移一半给权重**，让两者折中都适配 INT8；
  - **AWQ** 通过网格搜索找到使误差最小的缩放因子 $s_j \propto \text{mean}(|X_j|)^\alpha$，专门把显著权重通道**放大**再做 4-bit 量化（等价于给予显著权重更精细的量化步长），而对应的 $s_j^{-1}$ 吸收到前一层 LayerNorm 中，推理零额外开销。

</details>

3. **请现场写出投机解码中：当 Draft 提议的 Token $x$ 被以概率 $1 - p(x)/q(x)$ 拒绝后，应该从什么分布重采样修正 Token？并完成“最终分布严格等于 $p(x)$”的一行核心证明。**

<details><summary>参考思路与定量要点</summary>

- 被拒绝后应从**残差归一化分布**采样：

  $$
  p'(x) = \frac{\max(0,\; p(x) - q(x))}{\sum_y \max(0,\; p(y) - q(y))}
  $$

- **核心证明**：总拒绝概率 $\beta = \sum_y q(y)\left(1 - \min\!\left(1, \frac{p(y)}{q(y)}\right)\right) = \sum_y \max(0, q(y)-p(y))$。由 $\sum_y (p(y)-q(y)) = 0$ 得正负差之和相等，即归一化分母 $\sum_y \max(0, p(y)-q(y)) = \beta$。因此输出任意 $x$ 的总概率为：

  $$
  P(\text{out}=x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \beta \cdot \frac{\max(0, p(x)-q(x))}{\beta} = \min(q(x), p(x)) + \max(0, p(x)-q(x)) = p(x)
  $$

  从而保证生成质量与原目标模型在数学上 100% 严格无损等价。

</details>

4. **当线上推理集群已经处于高并发 Compute-bound 满载状态时，为什么开启投机解码往往反而会导致整体吞吐下降？生产引擎（如 vLLM）应如何自适应处理？**

<details><summary>参考思路与定量要点</summary>

- 投机解码的“免费午餐”前提是：**Decode 处于 Memory-bound，GPU 有大量闲置 Tensor Core 算力可以免费顺带验证 $\gamma$ 个草稿 Token**。
- 在高并发（例如 $B = 256$）下，Tensor Core 已被打满。若开启 $\gamma = 5$ 的投机解码，单步验证 Token 数暴涨至 $B(\gamma+1) = 1536$，验证延迟近乎线性膨胀 $6\times$；而草稿总有拒绝率（哪怕 $\alpha = 0.8$，实际每步仅产出 $3.69$ 个有效 Token），这意味着近 $40\%$ 的宝贵算力花在了**被拒绝并丢弃的无效草稿**上，叠加 Draft 模型自身算力与显存开销，系统总有效吞吐（tokens/s）必然不升反降。
- **工业解法**：采用 **Dynamic Speculation（动态投机开关/动态 $\gamma$）**——根据当前运行 Batch Size 实时调节草稿长度 $\gamma(B)$，当并发 Batch 超过 Compute-bound 阈值时自动降为 $\gamma = 0$（关闭投机），在低谷期降延迟、高峰期保吞吐！

</details>
