---
id: self-attention-rope
title: 自注意力、掩码与 RoPE
titleEn: Self-Attention & RoPE
stage: 词元注意力层
stageEn: Tokens & Attention
stageOrder: 2
order: 2
prereqs: [micrograd-autograd, bpe-tokenizer]
crossPrereqs: []
status: todo
deliverable: 用 PyTorch CPU 实现缩放点积因果自注意力与 RoPE 旋转位置编码，验证相对位置不变性与零未来泄露
---

# 自注意力、掩码与 RoPE

> **章节定位**：分词器把句子变成了词向量序列，但每个词向量最初是“孤立的”——`"苹果"` 既不知道前文讲的是“手机”还是“水果”，也不知道自己排在第 3 个还是第 300 个。<strong>自注意力（Self-Attention）</strong>让词与词之间动态互相检索信息，<strong>因果掩码（Causal Mask）</strong>保证预测未来时绝不偷看答案，而 <strong>RoPE（旋转位置编码）</strong>用优雅的二维平面旋转，将“词与词的相对距离”直接刻进点积几何中。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

想象你在图书馆里写论文，桌上摆着前面刚读过的几张资料卡：

1. **Q / K / V = 检索单 / 书脊标签 / 正文笔记**：
   - 每个词都会投影出三个向量：**Query（$Q$，我现在要找什么信息？）**、**Key（$K$，我身上贴着什么检索标签？）**、**Value（$V$，如果选中我，我能提供什么内容？）**。
   - 当前词拿着自己的 $Q$ 去和前面所有词的 $K$ 做点积打分，分数经 Softmax 变成“注意力权重”，再对各词的 $V$ 做加权平均——这就是**按相关性动态查字典**！
2. **因果掩码（Causal Mask）= 考场防偷看挡板**：训练时整句话一次喂给 GPU 并行算，但位置 2 预测位置 3 时绝不能偷看位置 3、4、5 的内容。我们在 Softmax 前把未来位置的打分全填成 $-\infty$，经 $e^{-\infty} = 0$ 后，未来词的注意力权重严格清零。
3. **RoPE（旋转位置编码）= 给每个词的指针按座位号拨动钟表角度**：如果只看 $Q \cdot K$，把“猫追狗”和“狗追猫”调换位置会算出完全一样的内容！RoPE 把每两个相邻维度当成一个 2D 钟表指针，位置 $m$ 的词转过 $m\theta$ 角度，位置 $n$ 的词转过 $n\theta$ 角度——两个指针做点积时，**夹角只取决于相对距离 $(m - n)\theta$**，且指针长度（向量模长）完全不变！

运行下面 18 行 PyTorch CPU 极简玩具，亲眼验证“两个向量同时顺时针多转 100 步，它们的点积纹丝不动”：

```python
import math, torch

def rotate_2d(v: torch.Tensor, angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([v[0] * c - v[1] * s, v[0] * s + v[1] * c])

q = torch.tensor([1.2, -0.7])
k = torch.tensor([0.5, 1.8])
theta = 0.3  # 旋转角频率

# 场景 A：q 在位置 5，k 在位置 2（相对距离 3）
dot_a = torch.dot(rotate_2d(q, 5 * theta), rotate_2d(k, 2 * theta))
# 场景 B：q 平移到位置 105，k 平移到位置 102（相对距离依然是 3！）
dot_b = torch.dot(rotate_2d(q, 105 * theta), rotate_2d(k, 102 * theta))

print(f"pos (5, 2) dot   = {dot_a.item():.6f}")
print(f"pos (105, 102) dot = {dot_b.item():.6f}  <-- 严格相等，仅依赖相对距离 m - n！")
print(f"norm before={q.norm():.6f} | norm after={rotate_2d(q, 105 * theta).norm():.6f}")
```

**本节只需先记住 3 个零门槛术语**：
- **缩放点积注意力（Scaled Dot-Product Attention）**：把 $QK^\top$ 除以 $\sqrt{d_k}$ 再过 Softmax 乘以 $V$，防止维度大时 Softmax 饱和梯度消失。
- **因果掩码（Causal Mask）**：在 Softmax 之前把严格上三角位置（$j > i$）置为 $-\infty$，锁死自回归时间因果性。
- **RoPE（Rotary Position Embedding）**：把位置信息通过正交旋转矩阵注入 $Q$ 和 $K$（注意：**绝不旋转 $V$**），使内积天然编码相对位置 $(m - n)$。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

如果对自注意力、掩码与位置编码只停留在大致概念，动手写模型时会立刻踩中四个毁灭性陷阱：

1. **漏除 $\frac{1}{\sqrt{d_k}}$ 引发 Softmax 梯度死亡**：当每个头的维度 $d_k = 128$ 且 $q, k$ 各分量方差为 `1` 时，点积 $q \cdot k$ 的方差膨胀到 `128`（标准差 `11.3`）。打分动辄出现 `+25` 与 `-20`，Softmax 瞬间坍缩成接近 one-hot 的 `[0.999999, 0.000001, ...]`，反向传播梯度趋近于 `0`，深层网络根本训不动！
2. **因果掩码放错位置（放到 Softmax 之后或错填 `0`）**：
   - 把未来位置填 `0` 而不是 `-inf`：由于 $e^0 = 1 > 0$，未来词依然会分走大量注意力权重，训练时严重作弊（Loss 假装极低），上线自回归生成一团乱码；
   - 在 Softmax **之后**把上三角乘 `0`：每行注意力权重之和不再等于 `1`，数值尺度彻底漂移。
3. **GPT-2 绝对位置编码无法外推长文本**：`nanoGPT` 沿用 GPT-2 的可学习绝对位置表 `wpe = nn.Embedding(block_size, d_model)`，超过 `1024` 长度直接数组越界，且无法天然表达“相距 5 个词”的平移不变性。现代大模型（Llama / Qwen / DeepSeek / `nanochat`）已全面切换至 **RoPE**。
4. **把 RoPE 错用到 $V$ 或搞错旋转配对**：RoPE 只应作用在 $Q$ 和 $K$ 上以影响注意力打分；如果连 $V$ 也旋转了，不同位置的值向量在同一个加权空间里方向错乱。此外若 `cos`/`sin` 旋转正负号写反（如两行都写 `-`），矩阵不再正交，向量模长会被扭曲！

```mermaid
flowchart TD
    X["输入隐藏状态 X<br/>(B, T, d_model)"] --> QKV["线性投影 + 多头拆分<br/>Q, K, V: (B, H, T, D)"]
    QKV --> RQ["RoPE 旋转 Q<br/>(注入绝对位置 m)"]
    QKV --> RK["RoPE 旋转 K<br/>(注入绝对位置 n)"]
    QKV --> VPASS["V 保持原样不旋转"]
    RQ --> DOT["缩放点积 Q @ K^T / sqrt(D)<br/>内积仅依赖相对距离 (m - n)"]
    RK --> DOT
    DOT --> MASK["因果掩码 Causal Mask<br/>上三角 (j > i) 置为 -inf"]
    MASK --> SM["Softmax(dim=-1)<br/>行和恒为 1, 未来权重严格为 0"]
    SM --> AV["加权聚合 Attn @ V<br/>(B, H, T, D)"]
    VPASS --> AV
    AV --> OUT["合并多头 + W_O 输出投影<br/>(B, T, d_model)"]
```

## 2. 核心原理深挖

### 2.1 缩放点积因果自注意力与方差守恒证明

给定单个注意力头的查询 $Q \in \mathbb{R}^{T \times d_k}$、键 $K \in \mathbb{R}^{T \times d_k}$、值 $V \in \mathbb{R}^{T \times d_v}$，因果自注意力定义为：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

其中因果掩码矩阵 $M \in \mathbb{R}^{T \times T}$ 为：

$$
M_{i, j} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

**为什么缩放因子恰好是 $\frac{1}{\sqrt{d_k}}$？** 设 $q_r, k_r$ 独立同分布且满足均值 $0$、方差 $1$，则点积 $s = \sum_{r=1}^{d_k} q_r k_r$ 的均值为 $0$，方差为：

$$
\text{Var}(s) = \sum_{r=1}^{d_k} \text{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = d_k
$$

将 $s$ 除以 $\sqrt{d_k}$ 后，$\text{Var}\!\left(\frac{s}{\sqrt{d_k}}\right) = \frac{d_k}{(\sqrt{d_k})^2} = 1$，无论头维度 $d_k$ 取 `64`、`128` 还是 `256`，进入 Softmax 的打分分布方差始终恒定在 `1` 附近！

### 2.2 多头注意力（Multi-Head Attention, MHA）的并行子空间直觉

将隐藏维度 $d_{\text{model}}$ 切分为 $H$ 个独立头（每头维度 $d_k = d_{\text{model}} / H$），各头拥有独立的 $W_i^Q, W_i^K, W_i^V$ 子空间投影，拼接后经输出矩阵 $W^O$ 融合：

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O, \qquad \text{head}_i = \text{Attention}(X W_i^Q, X W_i^K, X W_i^V)
$$

在工程上，这 $H$ 个头并不是写 `for` 循环串行算的，而是把张量 reshape 为 `(B, T, H, D)` 后 `transpose(1, 2)` 变成 `(B, H, T, D)`，利用批量矩阵乘（Batched GEMM）一次性并行算完所有头！不同头可以自动分工：有的头专盯前一个相邻词（局部语法），有的头专盯跨百词的主语指代（长程依赖）。

### 2.3 RoPE（旋转位置编码）的精确二维配对与相对距离定理

RoPE（Su et al., *RoFormer*, 2021）将维度为偶数 $d$ 的向量 $x \in \mathbb{R}^d$ 划分为 $d/2$ 组相邻二维坐标对 $(x_{2i}, x_{2i+1})$（$i = 0, 1, \dots, d/2 - 1$），并为每组分配几何递减的旋转角频率：

$$
\theta_i = \Theta^{-2i / d} \quad (\text{默认基频 } \Theta = 10000\text{，长上下文模型如 Llama 3 调大至 } 500000)
$$

对位于序列索引 $m \in \{0, 1, \dots, T-1\}$ 的向量，第 $i$ 对坐标执行标准 2D 逆时针正交旋转：

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}
$$

将它写成复数形式 $z_i = x_{2i} + \mathrm{i} x_{2i+1}$，旋转就是乘以单位复数 $e^{\mathrm{i} m \theta_i}$。因此，位置 $m$ 的旋转后查询 $R_m q$ 与位置 $n$ 的旋转后键 $R_n k$ 的内积严格满足：

$$
(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n - m} k
$$

这一恒等式同时白送三大极品性质：
1. **严格模长守恒**：$R_m^\top R_m = I \implies \|R_m x\|_2 = \|x\|_2$，绝不破坏隐藏激活的数值方差；
2. **严格相对位置依赖**：只要 $(m - n)$ 不变，整体平移序列任意距离 $\Delta$，注意力打分分毫不差；
3. **多尺度频率谱**：低索引 $i$ 的频率 $\theta_i \approx 1$（高频指针，精细分辨相邻几词），高索引 $i$ 的频率 $\theta_i \approx \Theta^{-1}$（低频指针，感知千词级远距离衰减），类似二进制时钟的秒针、分针与时针！

> **工程细节提醒（Interleaved vs Half-Split 配对）**：原论文 RoFormer 与 `stanford-cs336` 使用相邻偶奇配对 `(x[..., 0::2], x[..., 1::2])`，HuggingFace Llama 实现使用前后半区配对 `(x[..., :d/2], x[..., d/2:])`。两者在数学上完全同构（只是维度置换等价），**唯一铁律是同一套权重的训练与推理必须严格采用同一种配对方式**！本节点 Kata 统一采用最直观、与论文块对角矩阵一致的相邻偶奇配对 `(0::2, 1::2)`。

## 3. 工程实战与最小可运行代码

下面是一段零下载、纯 PyTorch CPU 可直接运行的脚本，完整实现 RoPE + 因果自注意力，并用数值实验验证“未来 Token 改动对过去位置影响严格为 0”及“相对位置平移不变性”：

```python
import math
import torch
import torch.nn as nn


def precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    angles = torch.outer(pos, inv_freq)  # (T, D/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    T = x.size(-2)
    c = cos[:T].to(dtype=x.dtype, device=x.device)
    s = sin[:T].to(dtype=x.dtype, device=x.device)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    T = q.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return attn @ v, attn


if __name__ == "__main__":
    torch.manual_seed(0)
    B, H, T, D = 1, 2, 6, 8
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    cos, sin = precompute_rope(T, D)

    q_rot, k_rot = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    out1, attn1 = causal_sdpa(q_rot, k_rot, v)

    # 篡改最后一个未来 token (索引 T-1)，检查前 T-1 个位置的输出是否丝毫不受影响
    k2, v2 = k.clone(), v.clone()
    k2[:, :, -1, :] += 100.0
    v2[:, :, -1, :] -= 100.0
    out2, _ = causal_sdpa(q_rot, apply_rope(k2, cos, sin), v2)

    leak = (out1[:, :, :-1, :] - out2[:, :, :-1, :]).abs().max().item()
    upper_sum = torch.triu(attn1[0, 0], diagonal=1).abs().sum().item()
    print(f"Max future leakage on past tokens = {leak:.2e} | upper-tri attn sum = {upper_sum:.2e}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

| 标杆来源 | 核心实现与模块路径 | 工程取舍与跨代演进 |
| :--- | :--- | :--- |
| **`karpathy/nanoGPT`** | `model.py` 中的 `CausalSelfAttention`（含 `bias` 下三角掩码缓冲区与 `F.scaled_dot_product_attention(..., is_causal=True)` 快速路径） | 展示了手写 `scores.masked_fill(...)` 与 PyTorch 2.0 融合 FlashAttention 的完全数学等价性，并把 Q/K/V 合并成单个 `c_attn = nn.Linear(d, 3*d)` 减少 Kernel Launch 次数 |
| **`karpathy/nanochat`** | `nanochat/gpt.py` 用 RoPE 取代 GPT-2 绝对位置表，并在 Q/K 上加入 **QK-Norm**（对旋转后的 Q、K 做 RMSNorm） | 当模型加深加宽时，$QK^\top$ 注意力 Logits 容易出现尖刺（Attention Entropy Collapse），QK-Norm 无需调参即可极大稳定大步长训练 |
| **`stanford-cs336/assignment1-basics`** | 要求手写 `RotaryPositionalEmbedding` 与 `scaled_dot_product_attention`，并明确考察“预计算 `cos`/`sin` 缓存为 `persistent=False` buffer” | `persistent=False` 让 RoPE 旋转表不写入磁盘 Checkpoint，且推理外推更长上下文时只需按新长度动态重算缓存即可 |
| **`rasbt/LLMs-from-scratch`** | 第 3 章分 4 步拆解：无权重简化版 → 单头 QKV → 因果掩码与 Dropout → 并行多头 `view` + `transpose` | 强调因果掩码应使用 `register_buffer` 自动跟随 `.to(device)` 迁移设备，避免手写 `torch.ones(...)` 忘记指定 `device=q.device` 导致 CPU/CUDA 混用报错 |

## 5. 知识掌握清单
- [ ] 讲清 $Q$、$K$、$V$ 的物理直觉及缩放点积公式 $\text{softmax}(QK^\top / \sqrt{d_k} + M)V$ 的每一步张量形状
- [ ] 能口头推导为何必须除以 $\sqrt{d_k}$（保持点积方差为 1，防止 Softmax 饱和梯度消失）
- [ ] 讲清因果掩码为何必须在 Softmax **之前**填 $-\infty$（而非填 `0` 或在 Softmax 后清零）
- [ ] 能写出 RoPE 的 2D 正交旋转公式，并解释为何 $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ 天然只依赖相对距离
- [ ] 知道为什么 RoPE 只作用于 $Q$ 和 $K$ 而不作用于 $V$，且向量欧几里得范数严格不变
- [ ] 理解多头注意力 `(B, T, H*D) -> (B, H, T, D)` 的并行矩阵乘布局，以及为何 `O(T^2)` 矩阵是长上下文瓶颈
- [ ] 完成 `./labs/exercise.py` 并通过全部 5 项单测（含与 PyTorch 官方 SDPA 一致性、零未来泄露与 RoPE 不变性）

## 6. 红灯驱动动手 Kata
本节点实验室位于 `./labs/`，使用 **PyTorch CPU（Tier 0，零外部下载）**：

1. **先看红灯**：运行 `python scripts/run-labs.py --node self-attention-rope --no-record`，确认 5 项单测初始为 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，依次实现：
   - `precompute_rope_freqs(seq_len, head_dim, theta=10000.0, device=None)`：预计算 `(cos, sin)`，形状 `(seq_len, head_dim // 2)`
   - `apply_rope(x, cos, sin)`：对偶奇配对 `(0::2, 1::2)` 施加 2D 正交旋转
   - `scaled_dot_product_attention(q, k, v, is_causal=True)`：手写缩放、上三角 `-inf` 掩码、Softmax 与加权聚合，返回 `(out, attn_weights)`
   - `CausalSelfAttention`：组装 Q/K/V/O 线性投影、多头变形、RoPE 与因果 SDPA
3. **转绿验收**：运行 `python scripts/run-labs.py --node self-attention-rope`，验证 5/5 绿灯。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node self-attention-rope --mode bugs --no-record`，亲眼看到缺失因果掩码导致的未来信息泄露与忘除 $\sqrt{d_k}$ 引起的 Softmax 熵坍缩。

## 7. 过关自检题（含折叠参考要点）

1. **为什么做因果掩码时必须在 Softmax 之前把未来位置置为 $-\infty$，而不是置为 `0`？如果把掩码挪到 Softmax 之后把上三角乘以 `0` 又会有什么问题？**

<details>
<summary>参考思路与关键要点</summary>

- Softmax 前置为 `0`：$e^0 = 1$ 是一个正数，未来词依然会分走不可忽视的注意力权重，发生严重的**未来信息泄露（Data Leakage）**。置为 $-\infty$ 后 $e^{-\infty} = 0$，未来权重精确归零，同时剩余历史位置的概率自动重新归一化为 1。
- Softmax 后再把上三角乘 `0`：虽然未来词不再乘入 $V$，但历史词在 Softmax 阶段已经被未来词瓜分过分母，导致剩余历史位置的权重之和严格小于 `1`（且数值大小仍间接泄露了未来词的打分大小！）。

</details>

2. **如果某人错误地把 RoPE 同时应用到了 $Q$、$K$ 和 $V$ 三个张量上，会发生什么？**

<details>
<summary>参考思路与关键要点</summary>

- RoPE 的魔力在于内积中 $R_m^\top R_n = R_{n-m}$ 自动把绝对位置消元成了相对位置差。
- 但 $V$ 是拿来做**加权求和** $\sum_n \alpha_{m, n} V_n$ 的，并不和 $R_m$ 做抵消内积。如果把每个 $V_n$ 按各自绝对位置 $n$ 旋转后再相加，来自不同位置的语义相同特征会被拧向完全不同的方向甚至相互抵消，严重破坏语义聚合与外推能力。

</details>

3. **为什么 RoPE 的频率表 $\theta_i = \Theta^{-2i/d}$ 要横跨从 `1.0` 到 `1/10000` 的多个数量级，而不是所有维度都用同一个旋转速度？**

<details>
<summary>参考思路与关键要点</summary>

- 如果全部维度都用高频（如 $\theta = 1$），每间隔约 $2\pi \approx 6$ 个 Token 角度就转回原地产生周期混叠，模型无法区分“相距 1 个词”还是“相距 7 个词”。
- 如果全部维度都用极低频（如 $\theta = 10^{-4}$），相邻 5 个词的角度差微乎其微，模型丧失近距语序辨识力。
- 几何级数分布的频率就像**时钟的秒针、分针和时针**：高频维度负责精确区分近距离语序，低频维度负责无混叠地编码长距离相对跨度（以及支撑后续 NTK / YaRN 长上下文外推）。

</details>

4. **如果把输入序列长度 $T$ 从 `1024` 扩到 `8192`（放大 8 倍），本节手写的标准自注意力在显存和算力上分别放大多少倍？这引出了 AI Infra 哪两个王牌优化？**

<details>
<summary>参考思路与关键要点</summary>

- `scores = q @ k.transpose(-2, -1)` 与 `attn = softmax(scores)` 物化了一张形状为 `(B, H, T, T)` 的注意力矩阵：长度放大 `8×`，这张中间激活矩阵的**显存和算力双双暴涨 $8^2 = 64\times$**！
- 这正是 Stage 3/4 两大核心 Infra 技术的直接动机：
  1. **FlashAttention（Stage 4）**：利用分块 SRAM + Online Softmax，**永不把 $T \times T$ 矩阵写回 HBM**，把显存复杂度从 $O(T^2)$ 降到 $O(T)$；
  2. **KV-Cache 与 GQA / PagedAttention（Stage 0B 下节 & Stage 3）**：推理逐词生成时缓存历史 $K, V$ 避免重复投影，并用分组共享 KV 头与分页显存管理压榨长上下文吞吐。

</details>
