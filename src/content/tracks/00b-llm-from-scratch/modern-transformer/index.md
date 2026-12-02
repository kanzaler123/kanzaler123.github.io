---
id: modern-transformer
title: 组装现代 Transformer
titleEn: Modern Transformer Block
stage: 模型闭环层
stageEn: Mini-LLM Loop
stageOrder: 3
order: 1
prereqs: [self-attention-rope]
crossPrereqs: []
status: todo
deliverable: 用 PyTorch CPU 组装 Pre-Norm RMSNorm + SwiGLU + GQA 现代 Transformer Decoder 与权重共享 LM 并通过全套结构/因果单测
---

# 组装现代 Transformer

> **章节定位**：2017 年原论文《Attention Is All You Need》与 2019 年 GPT-2 只是起点；今天你用到的 Llama 3、Qwen 2.5、DeepSeek 与 Karpathy 最新一代 `nanochat`，几乎全部收敛到同一套**现代 Decoder-Only 标准件**：**Pre-Norm + RMSNorm + RoPE + GQA（分组查询注意力）+ SwiGLU 门控前馈 + 无偏置线性层**。本节带你彻底搞懂每一处升级背后的第一性原理，并亲手拼出完整可跑的现代 LLM 骨架。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

如果把大语言模型比作一座 32 层的“思考流水线大楼”，每个词向量乘电梯从 1 楼上到 32 楼，每层楼都只干两件事：**先“开圆桌会”互相交换情报（Attention），再回工位“独立消化推理”（FFN）**。现代架构对这栋大楼做了 4 项硬核精装：

1. **残差连接 + Pre-Norm = 电梯主干道始终畅通**：每层不是直接把旧向量替换成新向量，而是做增量修补 `x = x + sublayer(norm(x))`。把归一化（Norm）放在子层入口（Pre-Norm）而非主干道上，就像把安检门装在会议室门口而不是电梯井里——反向传播的梯度能沿着直通电梯从 32 楼一脚直达 1 楼，绝不半路堵死！
2. **RMSNorm = 去掉多余减法的极速稳压器**：传统 LayerNorm 要先算均值再减均值、再算方差，写回读出拖慢带宽；RMSNorm 发现只要按均方根（Root Mean Square）把向量长度拉回 1 就够稳了，少算一个均值还更快。
3. **GQA（分组查询注意力）= 4 个研究员共用 1 套资料柜**：生成长文本时每层都要把历史 K/V 存进显存（KV-Cache）。如果 32 个查询头各存一份 K/V，显存瞬间爆棚；GQA 让每 4 个或 8 个查询头共享同一组 K/V，**KV 显存直接砍掉 4~8 倍，效果却几乎零损失**！
4. **SwiGLU = 带“智能阀门”的双通道思考工位**：普通 MLP 只是一条单行道 `W2(ReLU(W1 x))`；SwiGLU 分出两条支路，一条算特征 `W3 x`，一条经过平滑门控 `SiLU(W1 x)` 决定“每个特征通道放行多少”，两路逐元素相乘后再汇总，表达能力显著更强。

把下面 18 行 PyTorch CPU 极简玩具跑一遍，直观对比普通 MHA 与 GQA 的 K/V 参数量与缓存开销差距：

```python
import torch, torch.nn as nn

d_model, n_heads, n_kv_heads = 512, 8, 2  # 每 4 个 Query 头共享 1 个 KV 头
head_dim = d_model // n_heads

# 传统 MHA: K 和 V 投影都需要 8 个头
mha_kv_params = 2 * d_model * (n_heads * head_dim)
# 现代 GQA: K 和 V 投影只需要 2 个头 -> 推理期 KV-Cache 也同步缩小 4 倍！
gqa_kv_params = 2 * d_model * (n_kv_heads * head_dim)

# 演示 GQA 中把 (B, n_kv_heads, T, D) 展开对齐到 n_heads
k = torch.randn(1, n_kv_heads, 10, head_dim)
group_size = n_heads // n_kv_heads
k_expanded = k.repeat_interleave(group_size, dim=1)  # (1, 8, 10, 64)

print(f"MHA K/V params={mha_kv_params:,} | GQA K/V params={gqa_kv_params:,} ({mha_kv_params//gqa_kv_params}x smaller!)")
print(f"KV shape before={tuple(k.shape)} -> after group repeat={tuple(k_expanded.shape)}")
```

**本节只需先记住 3 个零门槛术语**：
- **Pre-Norm 残差流（Residual Stream）**：把归一化放在子层输入前（`x + f(RMSNorm(x))`），保持主干道为纯净线性相加，保证深层梯度畅通。
- **RMSNorm & SwiGLU**：现代 LLM 的默认归一化层（仅缩放不减均值）与门控前馈层（三矩阵双支路相乘）。
- **GQA（Grouped-Query Attention）**：将多个 Query 头分组共享同一组 Key/Value 头，大幅压缩 KV-Cache 显存与 Decode 带宽压力。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

为什么 2023 年之后几乎所有顶级开源模型（Llama 2/3、Mistral、Qwen、Gemma、DeepSeek）都集体抛弃了 GPT-2 的 `Post-Norm / LayerNorm / GELU / MHA`，统一转向现代标准件？每一个改动背后都对应着真实训练崩溃或推理瓶颈：

1. **Post-Norm 在深层网络里梯度爆炸/消失**：原论文 Transformer 写成 `x = Norm(x + Sublayer(x))`，残差主干每次都要穿过非线性方差归一化层，深到 24 层以上时如果不配极精细的学习率 Warmup，开局几步梯度就炸掉；切换为 **Pre-Norm** 后，梯度在残差主干上拥有恒等雅可比矩阵 $I$，百层模型也能丝滑收敛。
2. **MHA 的 KV-Cache 成为推理吞吐的死穴**：对于 70B 参数、80 层、64 头的 MHA 模型，仅 1 条 8K 上下文请求的 BF16 KV-Cache 就要吃掉 `~20 GiB` 显存，单张 80G 显卡连 Batch=4 都跑不起来！引入 8:1 的 **GQA** 后，单条请求 KV-Cache 瞬间缩水 `8×` 至 `~2.5 GiB`，线上并发吞吐直接起飞。
3. **FFN 其实是模型真正的“知识仓库”，而 SwiGLU 显著提升每参数智能密度**：在一个标准 Transformer Block 里，Attention 参数约占 $4d^2$，而 FFN 占约 $8d^2$（全模型三分之二的参数都在 FFN 里！）。将普通双矩阵 `4d` MLP 升级为三矩阵 `~8/3 d` 的 **SwiGLU**，在总参数量和 FLOPs 持平的前提下，同等训练 Token 的困惑度（PPL）稳定优于 ReLU/GELU。
4. **GQA 广播维度写错导致头信息错位**：把 `(B, H_kv, T, D)` 强行 `reshape` 或错用 `repeat` 而不是按组连续重复 `repeat_interleave(groups, dim=1)`（或 `unsqueeze(2).expand(...).reshape(...)`），不会报维度错，但每个 Query 头配对到的 Key/Value 组彻底错乱！

```mermaid
flowchart TD
    IN["Token IDs (B, T)"] --> EMB["Token Embedding<br/>(B, T, d_model)"]
    EMB --> L1["Transformer Block × L 层"]

    subgraph BLK["单个现代 Pre-Norm Transformer Block"]
        direction TB
        X0["残差流 x"] --> N1["RMSNorm 1"]
        N1 --> GQA["GQA + RoPE 因果注意力<br/>(n_heads Q 共享 n_kv_heads K/V)"]
        GQA --> ADD1["残差相加 (+)"]
        X0 --> ADD1
        ADD1 --> N2["RMSNorm 2"]
        N2 --> SWI["SwiGLU FFN<br/>W2(SiLU(W1 x) ⊙ W3 x)"]
        SWI --> ADD2["残差相加 (+)"]
        ADD1 --> ADD2
    end

    L1 --> NF["Final RMSNorm"]
    NF --> HEAD["LM Head (可选与 Embedding 权重共享)<br/>Logits: (B, T, vocab_size)"]
```

## 2. 核心原理深挖

### 2.1 RMSNorm：去掉平移中心化后的精确公式与 FP32 稳健实现

传统 LayerNorm 先减均值 $\mu$ 再除以标准差 $\sigma$；Zhang & Sennrich (2019) 发现真正稳定深层训练的是<strong>重缩放不变性（Re-scaling Invariance）</strong>而非平移不变性。给定输入向量 $x \in \mathbb{R}^d$ 与可学习缩放参数 $\gamma \in \mathbb{R}^d$：

$$
\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma
$$

**工程黄金法则（`stanford-cs336` 与 Llama 源码铁律）**：在 BF16/FP16 混合精度训练中，平方和 $\sum x_i^2$ 极易溢出或丢失精度，因此必须**先将 `x` 升精度到 `torch.float32` 计算均方根与归一化，再转回原始 `x.dtype` 乘以 `weight`**！

同时注意到 RMSNorm 满足严格的正齐次缩放不变性：对任意正标量 $c > 0$（当 $\epsilon \to 0$ 时），

$$
\text{RMSNorm}(c \cdot x) = \text{RMSNorm}(x)
$$

### 2.2 SwiGLU 门控前馈网络与参数守恒尺寸 $\frac{8}{3} d$

SwiGLU（Shazeer, 2020）由 Swish/SiLU 激活函数与门控线性单元（GLU）组合而成，包含三个无偏置线性矩阵 $W_1, W_3 \in \mathbb{R}^{d \times d_{\text{ff}}}$（Gate 与 Up 投影）与 $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$（Down 投影）：

$$
\text{SiLU}(u) = u \cdot \sigma(u) = \frac{u}{1 + e^{-u}}, \qquad \text{SwiGLU}(x) = \big(\text{SiLU}(x W_1) \odot (x W_3)\big) W_2
$$

**为什么隐藏维度 $d_{\text{ff}}$ 从经典 GPT-2 的 $4d$ 缩成 $\approx \frac{8}{3} d$？**
- 经典两矩阵 MLP 参数量为 $2 \cdot d \cdot (4d) = 8 d^2$；
- SwiGLU 有三个矩阵，参数量为 $3 \cdot d \cdot d_{\text{ff}}$；令 $3 d \cdot d_{\text{ff}} = 8 d^2 \implies d_{\text{ff}} = \frac{8}{3} d \approx 2.67 d$！
- 工程上会把 $\frac{8}{3} d$ 向上取整为 `64` 或 `256`（小模型测试为 `8`）的倍数，以对齐 GPU Tensor Core 分块宽度。

### 2.3 MHA → GQA → MQA 统一谱系与 KV-Cache 账本

设查询头数为 $H_q$，键值头数为 $H_{kv}$（要求 $H_{kv} \mid H_q$，组大小 $G = H_q / H_{kv}$）：

| 注意力形态 | 键值头数 $H_{kv}$ | 单层 K/V 投影参数量 | 推理 KV-Cache 体积 | 代表模型 |
| :--- | :---: | :---: | :---: | :--- |
| **MHA（多头）** | $H_{kv} = H_q$ | $2 d^2$ | $1\times$（基准最大） | GPT-2、Llama 1、Llama 2 7B |
| **GQA（分组查询）** | $1 < H_{kv} < H_q$ | $\frac{2}{G} d^2$ | $\frac{1}{G}\times$（典型缩减 `4×–8×`） | Llama 3 (8:1)、Qwen 2.5、Mistral、`nanochat` |
| **MQA（多查询）** | $H_{kv} = 1$ | $\frac{2}{H_q} d^2$ | $\frac{1}{H_q}\times$（极致省显存） | PaLM、StarCoder |

每组内的 $G$ 个 Query 头 $q_{g \cdot G + r}$（$r = 0, \dots, G-1$）共享同一个旋转后的 Key 头 $k_g$ 与 Value 头 $v_g$：

$$
\text{head}_{g \cdot G + r} = \text{Attention}\big(R(q_{g \cdot G + r}),\; R(k_g),\; v_g\big)
$$

### 2.4 Pre-Norm 残差流与权重共享（Weight Tying）

- **Pre-Norm 块更新方程**：

$$
h = x + \text{GQA}\big(\text{RMSNorm}_1(x)\big), \qquad x_{\text{out}} = h + \text{SwiGLU}\big(\text{RMSNorm}_2(h)\big)
$$

  因为所有块的输出直接叠加进残差流，在所有 $L$ 层结束之后、进入 `lm_head` 之前**必须补加一个 Final RMSNorm**，把经过 $L$ 层累加后方差变大的残差流重新归一化。
- **权重共享（Weight Tying）**：将输入词嵌入矩阵 $E \in \mathbb{R}^{V \times d}$ 与输出语言模型头 $W_{\text{lm}} \in \mathbb{R}^{V \times d}$ 指向**同一块底层内存**（`self.lm_head.weight = self.tok_emb.weight`）。直觉上：两个语义相近的词不仅在输入空间向量相近，在输出预测空间也应给出相近的 Logits；对小模型还能省下高达 `20%–40%` 的参数量！

## 3. 工程实战与最小可运行代码

下面是一段零下载、纯 PyTorch CPU 可直接运行的现代 Transformer 解码器验证脚本，一站式验证 RMSNorm 缩放不变性、SwiGLU 形状、GQA 参数缩减与完整 LM 的端到端前向/反向传播：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    norm = RMSNorm(32)
    x = torch.randn(2, 6, 32)
    # 验证 RMSNorm(5 * x) ≈ RMSNorm(x) 的正齐次缩放不变性
    diff = (norm(x) - norm(5.0 * x)).abs().max().item()
    rms_out = norm(x).pow(2).mean(dim=-1).sqrt().mean().item()
    ffn = SwiGLU(32, 88)  # 8/3 * 32 ≈ 85.3 -> 对齐 8 的倍数 88
    y = ffn(norm(x))
    print(f"RMSNorm scale-invariance max diff={diff:.2e} | output RMS={rms_out:.4f}")
    print(f"SwiGLU out shape={tuple(y.shape)} | params={sum(p.numel() for p in ffn.parameters()):,}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 GPT-2 时代 vs 现代 LLM 架构一表看穿

| 架构组件 | GPT-2 / `karpathy/nanoGPT` | 现代 Llama / `karpathy/nanochat` / `CS336` | 核心进化动因 |
| :--- | :--- | :--- | :--- |
| **归一化层** | `LayerNorm`（带 `weight` + `bias`） | `RMSNorm`（无均值中心化、无偏置、FP32 归约） | 减少一次归约与访存，训练速度更快、数值同等稳定 |
| **位置编码** | 绝对可学习 `wpe = Embedding(T, d)` | `RoPE`（2D 旋转矩阵注入 Q/K） | 天然相对位置内积、支持长上下文频率缩放外推 |
| **注意力结构** | `MHA`（$H_{kv} = H_q$） | `GQA`（$H_{kv} \ll H_q$）+ 可选 QK-Norm | Decode 阶段 KV-Cache 显存与带宽直接缩减 `4×–8×` |
| **前馈网络** | `MLP`：`Linear(d,4d) -> GELU -> Linear(4d,d)` | `SwiGLU`：三矩阵无偏置、隐藏维 $\approx \frac{8}{3}d$ | 同等 FLOPs/参数量下困惑度显著更优 |
| **线性层偏置** | 带 `bias=True`（nanoGPT 可选关闭） | 全局 `bias=False`（Qwen 仅在 QKV 保留少量偏置） | 简化矩阵乘与算子融合，对大模型精度无损 |
| **权重共享** | `wte.weight = lm_head.weight` | 小模型常用共享；超大规模（70B+）常解绑提升容量 | 在小参数预算下显著节省词表冗余参数 |

### 4.2 跨项目源码脉络

- **`stanford-cs336/assignment1-basics`**：明确要求手写 `Linear`、`Embedding`、`RMSNorm`、`SwiGLU`、`MultiHeadSelfAttention`、`TransformerBlock` 与 `TransformerLM`，不借用 `nn.TransformerEncoderLayer`，并通过 `einops`/显式维度标注让每一步参数与 FLOPs 账本可精确核算。
- **`karpathy/nanoGPT`（`model.py`）**：保留了残差分支输出的特殊缩放初始化 `std = 0.02 / math.sqrt(2 * n_layer)`，防止随着层数 $L$ 变深、残差流连续累加 $2L$ 次导致初始激活方差线性膨胀。
- **`karpathy/nanochat`（`nanochat/gpt.py`）**：将 `nanoGPT` 全面现代化为 RoPE + RMSNorm + GQA + ReLU²/SwiGLU，成为学习现代 LLM 源码最清爽的 300 行模板。
- **`rasbt/LLMs-from-scratch`**：先用第 4 章拼通 GPT-2，再在后续章节平滑过渡到 Llama 3 的 RMSNorm / RoPE / SiLU-SwiGLU / GQA 替换对照，帮助学习者无缝打通两代架构。

## 5. 知识掌握清单
- [ ] 讲清 Pre-Norm 残差流为何比 Post-Norm 在深层 Transformer 中更易稳定训练
- [ ] 能不查表写出 RMSNorm 公式，并解释为何在低精度训练时必须转 FP32 求平方和
- [ ] 能写出 SwiGLU 的三矩阵公式，并口算为何隐藏维度设为 $\frac{8}{3}d$ 恰好与 $4d$ 普通 MLP 参数量持平
- [ ] 能解释 MHA、GQA、MQA 三者关系，算出 GQA 对 K/V 投影参数与推理 KV-Cache 的精确压缩倍率
- [ ] 讲清 Weight Tying（权重共享）的内存共享本质及其在小模型 vs 超大模型中的取舍
- [ ] 理解为什么在堆叠完 $L$ 个 Pre-Norm Block 后必须再加一层 Final RMSNorm 才能进 `lm_head`
- [ ] 完成 `./labs/exercise.py` 并通过全部 5 项单测（RMSNorm、SwiGLU、GQA、因果不变性、Weight Tying）

## 6. 红灯驱动动手 Kata
本节点实验室位于 `./labs/`，使用 **PyTorch CPU（Tier 0，零外部下载）**：

1. **先看红灯**：运行 `python scripts/run-labs.py --node modern-transformer --no-record`，确认 5 项单测初始为 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，依次完成：
   - `RMSNorm`（FP32 内部归一化 + 可学习 `weight`）
   - `SwiGLUFFN`（三矩阵无偏置 `w1, w3, w2` + 默认 $\approx \frac{8}{3}d$ 对齐 8 的倍数）
   - `GroupedQueryAttention`（支持 `n_heads % n_kv_heads == 0`、RoPE 与 `repeat_interleave` 分组对齐）
   - `TransformerBlock`（Pre-Norm 残差连接）
   - `ModernTransformerLM`（Token Embedding → $L$ 层 Block → Final RMSNorm → `lm_head` 与可选权重共享）
3. **转绿验收**：运行 `python scripts/run-labs.py --node modern-transformer`，目标 5/5 测试全绿。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node modern-transformer --mode bugs --no-record`，直观对比深层 Post-Norm vs Pre-Norm 的梯度衰减，以及错误 `repeat` 广播破坏 GQA 头分组对齐的隐蔽 Bug。

## 7. 过关自检题（含折叠参考要点）

1. **为什么说 Pre-Norm Transformer 像一条“直通高速路”，它如何从数学上防止深层网络梯度消失？**

<details>
<summary>参考思路与关键要点</summary>

- Pre-Norm 展开 $L$ 层后有 $x_L = x_0 + \sum_{l=0}^{L-1} F_l(\text{Norm}(x_l))$。
- 对输入 $x_0$ 求偏导时，梯度为 $\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \left(I + \sum_{l} \frac{\partial F_l}{\partial x_0}\right)$。其中的单位矩阵 $I$ 提供了一条**不受任何层权重或非线性缩放阻断的直通梯度通道**；而 Post-Norm 会在每层残差相加之后再乘以归一化雅可比，连乘 $L$ 次导致深层浅层梯度量级严重失衡。

</details>

2. **假设一个现代 LLM 有 32 层、$d_{\text{model}} = 4096$、32 个 Query 头、8 个 KV 头，单层 KV-Cache 在 GQA 下比 MHA 省了多少倍显存？对总模型参数量又减少了多少比例？**

<details>
<summary>参考思路与关键要点</summary>

- **KV-Cache 显存**：$H_q / H_{kv} = 32 / 8 = 4$，因此推理时每 Token 需要缓存的 K/V 显存**精确缩小为原来的 $1/4$（省下 75%）**！
- **总参数量**：单层 MHA 注意力参数为 $4 d^2$，FFN 约 $8 d^2$（单层共 $12 d^2$）；换成 4:1 GQA 后 K/V 投影从 $2d^2$ 降为 $0.5d^2$，单层参数变为 $10.5 d^2$，总参数仅减少约 `12.5%`。这也是 GQA 性价比惊人的原因：几乎不损失模型容量（参数主力在 FFN），却把推理最大瓶颈 KV-Cache 砍掉了 75%！

</details>

3. **在实现 GQA 时，把形状为 `(B, H_kv, T, D)` 的 Key 扩展为 `(B, H_q, T, D)`，写成 `k.repeat(1, G, 1, 1)` 和 `k.repeat_interleave(G, dim=1)` 在数学上有什么区别？哪个才是正确的分组对齐？**

<details>
<summary>参考思路与关键要点</summary>

- 设 $H_{kv}=2$（头 `[K0, K1]`）、组大小 $G=2$：
  - `repeat_interleave(2, dim=1)` 产出 `[K0, K0, K1, K1]`——前 2 个 Query 头 `[Q0, Q1]` 共享 `K0`，后 2 个 `[Q2, Q3]` 共享 `K1`（标准连续分组）；
  - `repeat(1, 2, 1, 1)` 产出 `[K0, K1, K0, K1]`——交错拼接！
- 虽然从零随机训练时两者都可收敛，但在加载预训练权重（如 Llama/Qwen）或与 FlashAttention / 推理引擎的 GQA CUDA Kernel 对接时，工业界统一约定连续分组布局 `[K0, K0, K1, K1]`，错用 `repeat` 会让加载的预训练模型立刻胡言乱语！

</details>

4. **为什么 `nanoGPT` 在初始化残差分支输出投影（`o_proj` 和 FFN 的 `w2`）时，要把标准差额外缩小 $\frac{1}{\sqrt{2L}}$？**

<details>
<summary>参考思路与关键要点</summary>

- 每一层 Transformer Block 有 2 次残差相加（Attention 1 次 + FFN 1 次），经过 $L$ 层共执行 $2L$ 次独立随机变量相加。若每次残差支路输出方差都是 $\sigma^2$，则 $L$ 层结束时残差流方差会膨胀到 $(1 + 2L)\sigma^2$。
- 将两个输出投影的初始化标准差缩放为 $\sigma / \sqrt{2L}$ 后，每个支路方差变为 $\sigma^2 / (2L)$，相加 $2L$ 次后总方差恰好保持在 $O(1)$ 常数级，与层数 $L$ 无关！

</details>
