---
id: mini-llm-train-gen
title: 最小 LLM 训练与采样
titleEn: Mini-LLM Train & Sample
stage: 模型闭环层
stageEn: Mini-LLM Loop
stageOrder: 3
order: 2
prereqs: [modern-transformer]
crossPrereqs: [testing-debugging]
status: todo
deliverable: 在纯 CPU 上手写 Warmup+Cosine LR、全局梯度裁剪、Temperature/Top-k/Top-p 采样并跑通最小 LLM 训练与自回归生成闭环
---

# 最小 LLM 训练与采样

> **章节定位**：前面五个节点你已经亲手造出了矩阵与交叉熵、自动微分、BPE 分词器、RoPE 自注意力与现代 Transformer 骨架；现在还差最后一把点火钥匙——**把“下一词预测目标、AdamW 优化、学习率预热衰减、梯度防爆裁剪、自回归解码采样”严丝合缝地串成端到端闭环**。走完本节，你将彻底亲手在 CPU 上把一个随机初始化的“胡话机器”训练成能背诵结构化规律并按温度/核采样续写的 Mini-LLM。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

训练并运行一个大语言模型，就像带一位赛车手从“考驾照”到“上赛道”的四个关键动作：

1. **右移 1 位构造训练题（Next-Token Prediction）**：拿一句 `"hello world"`，把输入设为 `"hello worl"`、标准答案设为右移一格的 `"ello world"`——模型在每个位置只看前面已经出现的字，同时做 10 道“猜下一个字”的填空题！如果粗心忘了右移（把输入和答案设成一样），模型 3 秒就会学会“原地抄答案”，训练 Loss 假装降到 `0.0001`，上场续写却只会无限复读同一个字。
2. **学习率预热 + 余弦退火（Warmup + Cosine Decay）= 起步慢给油、进弯缓收油**：刚初始化时权重一团乱麻，一上来猛踩大油门会把参数甩飞（梯度爆炸）；所以前几步线性预热把速度稳步提上来，中段全速冲刺，收尾沿着余弦曲线平滑减速，让参数稳稳停在 Loss 谷底。
3. **全局梯度裁剪（Gradient Clipping）= 方向盘防打滑限幅器**：偶尔撞上一条极怪的脏数据，算出来的梯度突然暴涨 100 倍；只要把所有参数梯度的总长度按比例等比缩回到阈值（如 `1.0`），既保留正确方向又防止一把把几小时的训练成果掀翻！
4. **温度（Temperature）+ Top-k / Top-p 采样 = 控制回答“死板还是天马行空”的旋钮**：
   - `T = 0`（贪心）：永远只挑概率第 1 名的词，最稳但也最死板；
   - `T < 1`（低温）：把高分拉更高，回答收敛保守；`T > 1`（高温）：把高低分拉平，更有创意但也更容易胡言乱语；
   - `Top-k` 只留前 $k$ 名候选词；`Top-p`（核采样）动态保留累积概率刚够 $p$（如 `90%`）的头部精英词，把长尾胡话一刀切掉！

把下面 18 行 PyTorch CPU 极简玩具跑一遍，直观感受温度 `T` 如何改变同一组 Logits 的采样分布：

```python
import torch

vocab = ["苹果", "香蕉", "火箭", "量子"]
logits = torch.tensor([3.0, 2.0, 0.5, -1.0])

for temp in [0.3, 1.0, 2.5]:
    probs = torch.softmax(logits / temp, dim=-1)
    bar = " | ".join(f"{w}:{p:.2%}" for w, p in zip(vocab, probs.tolist()))
    print(f"T={temp:<3} -> {bar}")

# Top-p=0.85 核采样演示：只保留累积概率刚跨过 85% 的头部候选词
probs = torch.softmax(logits, dim=-1)
sorted_p, sorted_idx = torch.sort(probs, descending=True)
keep = (torch.cumsum(sorted_p, dim=-1) - sorted_p) < 0.85
print("Top-p=0.85 保留候选词:", [vocab[i] for i in sorted_idx[keep].tolist()])
```

**本节只需先记住 3 个零门槛术语**：
- **AdamW（解耦权重衰减优化器）**：给每个参数自适应调步长，同时把正则缩减（Weight Decay）独立出来，且**只衰减 2D 权重矩阵、不衰减 1D 归一化/偏置参数**。
- **Gradient Clipping（全局梯度裁剪）**：当所有参数梯度的全局 L2 范数超过 `max_norm` 时整体按同一比例缩放，防止单步异常梯度炸毁权重。
- **Top-p / Nucleus Sampling（核采样）**：相比固定截断个数的 Top-k，按概率质量动态截断候选集合，在模型笃定时只留 1~2 个词、在开放创意时放宽更多候选。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

无数初学者拼出了结构完全正确的 Transformer，却在真正“训练 + 生成”这一公里集体翻车，常见四大真实事故如下：

1. **标签未右移 1 位（Identity Leak）的“虚假完美收敛”**：把 `y = x` 喂给交叉熵损失后，模型只需要让残差流直接把输入 Embedding 原样传给 `lm_head`，不到 10 步 Loss 就会狂跌到 `0.001`！如果你不写生成测试，会误以为自己训出了天才模型——实际上它根本没学会预测下一个词。
2. **采样时 `temperature = 0.0` 直接除零崩溃或出 `NaN`**：线上 Agent / Eval 评测经常传 `temperature=0` 要求确定性贪心解码。如果不先特判 `if temperature == 0.0: return argmax`，执行 `logits / 0.0` 会立刻抛出 `ZeroDivisionError` 或在张量中产生 `inf`/`NaN`！
3. **自回归生成超过 `block_size` 直接数组越界崩溃**：模型位置编码（或预计算 RoPE 缓存）最大长度是 `block_size`。当 `len(prompt) + generated_tokens > block_size` 时，若忘记在每步前向之前把上下文裁剪为 `idx[:, -block_size:]`，推理会在第 `block_size + 1` 个 Token 处当场崩溃。
4. **对所有参数无脑施加重权重衰减（Weight Decay）**：把 `weight_decay=0.1` 误加到 `RMSNorm.weight`（初始全 `1.0`）和 `bias` 上，等于强行把归一化缩放系数往 `0` 拉扯，严重破坏各层激活分布稳定性！

```mermaid
flowchart LR
    DATA["原始文本语料"] --> SHIFT["滑动窗口切片<br/>x = ids[i : i+T]<br/>y = ids[i+1 : i+T+1]"]
    SHIFT --> FWD["Modern LM 前向<br/>logits: (B, T, V)"]
    FWD --> LOSS["Cross-Entropy Loss<br/>对 (B*T, V) 与 (B*T)"]
    LOSS --> BWD["zero_grad(set_to_none=True)<br/>loss.backward()"]
    BWD --> CLIP["全局 L2 梯度裁剪<br/>clip_grad_norm_(max=1.0)"]
    CLIP --> OPT["Cosine Warmup LR<br/>AdamW (2D矩阵衰减 / 1D不衰减)"]
    OPT -. "迭代收敛" .-> FWD
    OPT --> GEN["自回归采样循环<br/>裁剪 block_size -> T/Top-k/Top-p"]
```

## 2. 核心原理深挖

### 2.1 AdamW：自适应一阶/二阶动量与解耦权重衰减

给定第 $t$ 步的梯度 $g_t = \nabla_\theta \mathcal{L}(\theta_{t-1})$、学习率 $\eta_t$、动量系数 $(\beta_1, \beta_2)$（LLM 典型取 `(0.9, 0.95)`）、数值稳定项 $\epsilon = 10^{-8}$ 与权重衰减率 $\lambda$：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

偏差修正（消除初期 $m_0 = v_0 = 0$ 引入的零偏）：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

**AdamW 核心创新（解耦权重衰减, Loshchilov & Hutter 2019）**：不再把 $\lambda \theta$ 混进梯度 $g_t$ 里被 $\sqrt{\hat{v}_t}$ 歪曲缩放，而是直接按学习率比例对权重做纯净衰减：

$$
\theta_t = \theta_{t-1} - \eta_t \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)
$$

> **与 Stage 4（`train-memory-zero`）的显存账本直连**：从上面公式一眼就能算清为什么 FP32 AdamW 是显存怪兽——每个参数除了存权重（4B）和梯度（4B），还必须为每个参数额外维护一阶动量 $m_t$（4B）和二阶动量 $v_t$（4B），单参数静态状态高达 `16 Bytes`！

### 2.2 线性预热 + 余弦退火学习率调度（Warmup + Cosine Decay）

沿用 `stanford-cs336/assignment1-basics` 与 `karpathy/nanoGPT` 的标准三段式分段函数（设预热步数 $T_w$，余弦终点步数 $T_c$，峰值学习率 $\alpha_{\max}$，下限学习率 $\alpha_{\min}$ 通常取 $0.1 \alpha_{\max}$）：

$$
\eta(t) = \begin{cases}
\dfrac{t}{T_w} \cdot \alpha_{\max} & t < T_w \\[8pt]
\alpha_{\min} + \dfrac{1}{2}\!\left(1 + \cos\!\left(\pi \dfrac{t - T_w}{T_c - T_w}\right)\right)(\alpha_{\max} - \alpha_{\min}) & T_w \le t \le T_c \\[8pt]
\alpha_{\min} & t > T_c
\end{cases}
$$

注意三段边界完全连续：$t = T_w$ 时 $\cos(0)=1 \implies \eta(T_w) = \alpha_{\max}$；中点 $t = \frac{T_w + T_c}{2}$ 时 $\cos(\frac{\pi}{2})=0 \implies \eta = \frac{\alpha_{\max}+\alpha_{\min}}{2}$；$t = T_c$ 时 $\cos(\pi)=-1 \implies \eta(T_c) = \alpha_{\min}$。

### 2.3 全局 L2 梯度裁剪（Global Gradient Norm Clipping）

将模型全部有梯度的参数拼成一个超级长向量 $g = (g^{(1)}, \dots, g^{(P)})$，计算全局 L2 欧氏范数：

$$
\|g\|_2 = \sqrt{\sum_{p} \sum_{i} (g^{(p)}_i)^2}
$$

给定上限阈值 $M$（常见取 `1.0`），若 $\|g\|_2 > M$，则对**所有参数梯度同乘一个标量缩放因子**：

$$
g^{(p)} \leftarrow g^{(p)} \cdot \frac{M}{\|g\|_2 + \epsilon}
$$

**为什么必须全局统一缩放，而不是逐个参数分别截断到 $[-M, M]$？** 逐元素截断（Value Clipping）会改变梯度向量的方向（偏离最速下降方向）；而全局 L2 范数缩放严格保持总梯度方向不变，仅缩短步长！

### 2.4 自回归采样：Temperature、Top-k 与 Top-p（Nucleus）数学定义

给定解码最新一步的 Logits 向量 $z \in \mathbb{R}^V$：

1. **温度缩放（Temperature Scaling）**：
   - 当 $T = 0$ 时直接退化为确定性贪心解码：$\hat{y} = \arg\max_i z_i$；
   - 当 $T > 0$ 时，定义温度调制分布：

$$
p_i(T) = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)}
$$

   - $T \to 0^+$ 时分布向 $\arg\max$ 尖锐聚焦；$T \to +\infty$ 时分布趋向均匀分布 $1/V$。
2. **Top-k 截断**：仅保留最大的 $k$ 个 Logits，其余全部置为 $-\infty$ 后重新归一化。
3. **Top-p（核采样, Holtzman et al. 2019）**：将概率按降序重排 $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(V)}$，找出满足累积概率首次达到或超过 $p$ 的最小前缀集合 $V^{(p)}$：

$$
V^{(p)} = \left\{(1), (2), \dots, (m^*)\right\}, \qquad m^* = \min\left\{m \;\middle|\; \sum_{j=1}^{m} p_{(j)} \ge p\right\}
$$

   工程实现的关键边界：**永远保留第 1 个最高概率词**（即便 $p_{(1)} > p$），并把第一个把累积和推过 $p$ 的词包含在内（即剔除满足“排在它前面的累积和已经 $\ge p$”的尾部词），随后对保留集合重新归一化做多项式采样。

## 3. 工程实战与最小可运行代码

下面是一段零外部下载、纯 PyTorch CPU 不到 2 秒即可跑完的完整端到端脚本：定义极简因果语言模型、构造右移 1 位的训练批次、用 Warmup + Cosine LR + 梯度裁剪 + AdamW 把 Loss 压低数倍，并用不同温度续写生成：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_lr(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return max_lr * (step / warmup)
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def sample_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None) -> int:
    if temperature == 0.0:
        return int(torch.argmax(logits).item())
    scaled = logits.float() / temperature
    if top_k is not None and top_k < scaled.numel():
        thresh = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class MiniBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


if __name__ == "__main__":
    torch.manual_seed(42)
    corpus = "alpha beta gamma delta. alpha beta gamma delta. " * 25
    chars = sorted(set(corpus))
    stoi, itos = {c: i for i, c in enumerate(chars)}, {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)

    V, D, T = len(chars), 32, 16
    emb, pos, blk, head = nn.Embedding(V, D), nn.Embedding(T, D), MiniBlock(D, 4), nn.Linear(D, V)
    params = list(emb.parameters()) + list(pos.parameters()) + list(blk.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=0.01)

    for step in range(120):
        lr = cosine_lr(step, 5e-3, 5e-4, 15, 120)
        for pg in opt.param_groups:
            pg["lr"] = lr
        ix = torch.randint(0, len(data) - T - 1, (16,))
        x = torch.stack([data[i : i + T] for i in ix])
        y = torch.stack([data[i + 1 : i + T + 1] for i in ix])  # 关键：右移 1 位！
        h = blk(emb(x) + pos(torch.arange(T)))
        loss = F.cross_entropy(head(h).view(-1, V), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step in (0, 59, 119):
            print(f"step={step:3d} | lr={lr:.5f} | loss={loss.item():.4f}")

    # 贪心自回归续写
    ctx = [stoi[c] for c in "alpha beta "]
    with torch.inference_mode():
        for _ in range(20):
            inp = torch.tensor([ctx[-T:]], dtype=torch.long)
            h = blk(emb(inp) + pos(torch.arange(inp.size(1))))
            nxt = sample_token(head(h)[0, -1], temperature=0.0)
            ctx.append(nxt)
    print("Generated:", "".join(itos[i] for i in ctx))
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

| 标杆来源 | 核心训练/采样范式 | 你将直接带进生产环境的工程细节 |
| :--- | :--- | :--- |
| **`karpathy/nanoGPT`** | `train.py` + `model.py` (`configure_optimizers`, `generate`) | ① 按参数维度拆分成 `decay_params`（`p.dim() >= 2`）与 `nodecay_params`（Norm 与 bias 不做 Weight Decay）；② 训练循环固定模板：`get_lr` → `zero_grad(set_to_none=True)` → `backward` → `clip_grad_norm_` → `step`；③ 生成前强行 `idx[:, -block_size:]` 裁剪防越界 |
| **`karpathy/nanochat`** | 现代极简训练/对话推理栈（引入 Muon + AdamW 分层优化与流式推理控制） | Embedding / LM Head 用 AdamW、2D 隐藏层权重可配正交化优化器（Muon），且在生成引擎中把 Prefill 与带 KV-Cache 的 Decode 明确解耦，直接衔接 Stage 3 推理引擎 |
| **`stanford-cs336/assignment1-basics`** | 要求从零手写 `AdamW`、`get_lr_cosine_schedule`、`gradient_clipping`、`get_batch`、Checkpoint 读写与 `decode` | 强调**可复现性与工程卫生**：独立单测检验学习率曲线拐点、梯度裁剪精确 L2 缩放比、Checkpoint 保存模型+优化器双状态以便断点续训 |
| **`rasbt/LLMs-from-scratch`** | 第 5 章全景拆解预训练循环、训练/验证集监控、温度缩放分布直方图与 Top-k 采样对比 | 强调“**先在小语料上过拟合验证（Overfit Sanity Check）**”——Karpathy 调试神经网络第一定律：如果模型连 1 条几百字的微型语料都过拟合不到接近 0 的 Loss，绝对不要去跑大规模训练！ |
| **`karpathy/micrograd`** | 把 `train_loop` 还原到最质朴的 `forward -> zero_grad -> backward -> update` 四拍 | 提醒我们不管模型从 10 个参数涨到 1000 亿参数、加上 ZeRO/FSDP 与混合精度，训练心跳的本质永远是这四拍的严格循环 |

## 5. 知识掌握清单
- [ ] 讲清语言模型自监督训练目标如何通过 `y = x` 右移 1 位构造，并能秒识别未右移导致的假性收敛
- [ ] 能写出 AdamW 的动量更新与解耦权重衰减公式，并解释为何 1D Norm/Bias 参数不应施加 Weight Decay
- [ ] 能不查表写出线性 Warmup + 余弦退火（Cosine Decay）三段式学习率调度函数
- [ ] 讲清全局 L2 梯度裁剪为何能保持总梯度方向不变，并能手写从零遍历 `p.grad` 的裁剪逻辑
- [ ] 准确区分 `temperature=0`（贪心）、Temperature 缩放、Top-k 与 Top-p（核采样）的行为差异与边界条件
- [ ] 理解为何自回归生成必须做 `idx[:, -block_size:]` 窗口裁剪及为何推理必须包裹 `torch.inference_mode()`
- [ ] 完成 `./labs/exercise.py` 并在纯 CPU 上跑通全部 5 项单测（含真实模型 Loss 显著收敛与跨窗口生成）与故障演练

## 6. 红灯驱动动手 Kata
本节点实验室位于 `./labs/`，使用 **PyTorch CPU（Tier 0，零外部下载，整套测试 < 3 秒）**：

1. **先看红灯**：运行 `python scripts/run-labs.py --node mini-llm-train-gen --no-record`，确认 5 项单测处于 `[TODO]` 红灯状态。
2. **动手填空**：`TinyCausalLM` 骨架已预置在 `./labs/exercise.py` 中，你需要集中精力从零实现核心训练与采样引擎：
   - `cosine_lr_schedule(step, max_lr, min_lr, warmup_steps, max_steps)`：线性预热 → 余弦衰减 → 下限截断
   - `clip_grad_norm_(parameters, max_norm, eps=1e-6)`：手写全局 L2 范数计算与原地等比缩放（返回裁剪前总范数）
   - `sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, generator=None)`：支持 `temperature == 0.0` 贪心、温度缩放、Top-k、Top-p 核采样与非法参数校验
   - `train_mini_lm(...)`：构造词表与右移 1 位训练批次、分组 AdamW、Cosine LR、梯度裁剪并记录完整 Loss 曲线
   - `generate_text(...)`：使用 `torch.inference_mode()`、`block_size` 上下文裁剪与 `sample_next_token` 自回归续写
3. **转绿验收**：运行 `python scripts/run-labs.py --node mini-llm-train-gen`，确认 5/5 测试全绿（验证学习率曲线、手写裁剪精度、采样分布约束、CPU 端到端 Loss 下降 >65%、超窗口续写无越界）。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node mini-llm-train-gen --mode bugs --no-record`，亲眼观察 `temperature=0.0` 除零报错以及标签忘记右移 1 位引发的“Loss 归零却复读垃圾”经典事故。

## 7. 过关自检题（含折叠参考要点）

1. **为什么在训练 Transformer 时，AdamW 的 `weight_decay` 通常只施加给 2D 及以上维度的矩阵权重，而把 `RMSNorm.weight` 和所有 `bias` 的 `weight_decay` 设为 `0.0`？**

<details>
<summary>参考思路与关键要点</summary>

- Weight Decay 本质是施加 L2 先验惩罚，把参数往 `0` 方向拉缩以抑制矩阵过拟合。
- 但 `RMSNorm.weight`（$\gamma$）初始化为全 **`1.0`**，代表每个特征通道的增益尺度；强行把它往 `0` 拉会人为压缩通道幅度并干扰归一化层恢复表达能力。`bias` 参数量极少且只控制偏移，不参与矩阵谱范数过拟合，因此工业标准（`nanoGPT` / Llama / Megatron）统一按 `p.dim() >= 2` 分组施加权重衰减。

</details>

2. **同样是截断长尾低概率词，为什么现代 LLM 聊天服务默认更推荐 Top-p（核采样，如 `top_p=0.9`）而不是单独用固定 Top-k（如 `top_k=40`）？**

<details>
<summary>参考思路与关键要点</summary>

- 模型在不同语境下的概率分布尖锐度差异极大：
  - **高确定性语境**（如 `"中国的首都是"`）：前 1 个词 `"北京"` 概率就高达 `98%`。固定 `top_k=40` 依然会把 39 个几乎不可能的荒谬词留在池子里，仍有机会采到胡话；而 `top_p=0.9` 会动态收缩到只剩 `"北京"` 这 1 个词！
  - **高开放性语境**（如 `"今天我打算去"`）：合理候选可能有上百个（超市、公园、健身房……），每个概率 `1%~3%`。`top_p=0.9` 会自动放宽候选池规模保留多样性，而过小的 `top_k` 会把合理创意提前截断。
- 因此 Top-p 实现了**随预测熵自适应的候选池大小**。

</details>

3. **你在训练一个最小语言模型时，发现第 10 步 Loss 就骤降到 `0.02`，但调用 `generate_text("hello")` 却吐出 `"hhhhhhhhhh"`，最先应该排查哪两个 Bug？**

<details>
<summary>参考思路与关键要点</summary>

- **头号嫌疑：目标标签忘了右移 1 位（`y = x` 而非 `y = x[1:]`）**。模型学会了最省力的恒等映射 $f(x_t) = x_t$，输入什么字就原样预测这个字——于是训练 Loss 瞬间趋零，到了自回归推理时给它 `"h"` 就预测 `"h"`，无限复读！
- **二号嫌疑：因果掩码缺失或符号写反**。训练时第 $t$ 个位置直接偷看到了第 $t+1$ 个位置的真实输入 Token，训练 Loss 极低；到了推理时未来 Token 并不存在，分布彻底崩坏。

</details>

4. **为什么在 `train_mini_lm` 里看到很多高效代码写 `optimizer.zero_grad(set_to_none=True)` 而不是传统的 `optimizer.zero_grad()`？**

<details>
<summary>参考思路与关键要点</summary>

- 传统的 `zero_grad(set_to_none=False)` 会对每个参数的梯度显存块执行一次全量 `memset` 写 `0.0`（白白消耗一次全参数 HBM 写带宽），并且在下一次反向传播时还要执行读-改-写（`grad += new_grad`）。
- 设置 `set_to_none=True` 直接把 `.grad` 指针置 `None` 释放引用，既省去了清零时的整块显存写操作，也让下一次反向传播首次写入直接覆写而非累加，在大模型训练中能带来免费的内存带宽与微秒级开销收益。

</details>

5. **恭喜走完 Stage 0B！本节实现的自回归循环每次生成 1 个新 Token 都要把整个历史序列 `idx[:, -block_size:]` 重新送进模型重算一遍，当生成 $N$ 个 Token 时总计算量是多少？这为 Stage 3 的哪个核心概念埋下了伏笔？**

<details>
<summary>参考思路与关键要点</summary>

- 无缓存的朴素自回归生成第 $1, 2, \dots, N$ 个 Token 时，每次都要重算前面全部历史 Token 的 $Q, K, V$ 与 FFN，总计算量正比于 $\sum_{t=1}^{N} t = O(N^2)$（若算上注意力内部 $O(t^2)$ 更是 $O(N^3)$ 级别！）。
- 但因为有因果掩码，历史 Token 的 $K$ 和 $V$ 向量一经算出就**永远不再改变**！把历史层每步算好的 $K, V$ 缓存下来复用，每步只需算最新 1 个 Token 的 $q_t, k_t, v_t$——这就是 Stage 3 的核心基石 **KV-Cache 与 Prefill / Decode 两阶段分离**！

</details>
