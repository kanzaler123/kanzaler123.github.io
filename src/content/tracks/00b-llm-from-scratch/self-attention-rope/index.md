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

> **章节定位**：上一章的 BPE 分词器把文本压缩成了整数序列，查表 Embedding 后每个词拥有了独立的初始向量——但此时它们彼此“失联”：`"苹果"` 既不知道前文是在讨论“乔布斯”还是“红富士”，也不知道自己排在第 3 个还是第 30,000 个。<strong>自注意力（Self-Attention）</strong>让序列中任意两个词在 $O(1)$ 路径跳数内动态互相检索信息；<strong>因果掩码（Causal Mask）</strong>在并行训练时锁死时间箭头、杜绝偷看未来；而 <strong>RoPE（Rotary Position Embedding，旋转位置编码）</strong>用极其优雅的二维正交旋转，把“相对距离”直接刻进了点积几何之中，成为 Llama 3、Qwen 2.5、DeepSeek-V3 等全部现代大模型的绝对标配。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话本质与图书馆检索类比

**一句话人话本质**：因果自注意力就是“每个词拿着检索单（$Q$）去匹配历史所有词的书脊标签（$K$），按匹配度做加权平均抄录它们的笔记（$V$），同时架一块挡板遮住未来的书”；而 RoPE 就是“在匹配前给每个词的 $Q$ 和 $K$ 按座位号拨动一组不同转速的钟表指针，让它们的点积天然只关心两人相隔几个座位”。

想象你坐在图书馆长桌前写一篇连续推理的论文，桌上按先后顺序摆着前面刚读过的资料卡：

1. **Q / K / V = 检索单 / 书脊标签 / 正文笔记**：
   - 每个位置的词向量 $x_t$ 都会经线性投影生成三个角色：**Query（$Q$，我现在要找什么线索？）**、**Key（$K$，我身上贴着什么检索关键词？）**、**Value（$V$，如果我被选中，我能贡献什么实质信息？）**。
   - 当前词拿着自己的 $Q$ 和前面所有词的 $K$ 做点积打分，分数除以 $\sqrt{d_k}$ 防止数值炸裂，经 Softmax 归一化为总和等于 `1` 的“注意力权重”，再对各词的 $V$ 做加权求和——这就是**完全可微的动态语义查表**！
2. **因果掩码（Causal Mask）= 考场防偷看挡板**：
   - 训练时为了吃满 GPU 并行算力，我们会把一整句话（比如 4,096 个词）**一次性并行塞进矩阵乘法**同时预测每个位置的下一个词。但位置 2 预测位置 3 时绝不能偷看位置 3、4、5 的答案！
   - 我们在 Softmax **之前**把未来位置（严格上三角 $j > i$）的打分全填成 $-\infty$，经 $e^{-\infty} = 0$ 后，未来词的注意力权重被严格清零，既保住了全并行吞吐，又守住了自回归因果律。
3. **RoPE（旋转位置编码）= 按座位号拨动多档钟表指针**：
   - 裸自注意力本质是“词袋集合运算”：把“猫追狗”和“狗追猫”调换语序，点积打分竟然一模一样！
   - RoPE 把向量每两个相邻维度配成一对 2D 平面指针：位置 $m$ 的词逆时针转过 $m\theta$ 角度，位置 $n$ 的词转过 $n\theta$ 角度。两个指针做点积时，**余弦夹角只取决于角度差 $(m - n)\theta$（相对距离）**，且旋转是正交变换，指针长度（向量模长）纹丝不动！

### 0.2 18 行 PyTorch CPU 极简可跑玩具

运行下面 18 行零下载 PyTorch CPU 脚本，亲眼验证“把两个词同时往后整体平移 100 个位置，只要相对距离不变，它们的 RoPE 点积纹丝不动且模长严格守恒”：

```python
import math, torch

def rotate_2d(v: torch.Tensor, angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([v[0] * c - v[1] * s, v[0] * s + v[1] * c])

q = torch.tensor([1.2, -0.7])
k = torch.tensor([0.5, 1.8])
theta = 0.3  # 旋转角频率

# 场景 A：q 在位置 5，k 在位置 2（相对距离 m - n = 3）
dot_a = torch.dot(rotate_2d(q, 5 * theta), rotate_2d(k, 2 * theta))
# 场景 B：q 平移到位置 105，k 平移到位置 102（相对距离依然是 3！）
dot_b = torch.dot(rotate_2d(q, 105 * theta), rotate_2d(k, 102 * theta))

print(f"pos (5, 2) dot     = {dot_a.item():.6f}")
print(f"pos (105, 102) dot = {dot_b.item():.6f}  <-- 严格相等，仅依赖相对距离 m - n！")
print(f"norm before={q.norm():.6f} | norm after={rotate_2d(q, 105 * theta).norm():.6f}")
```

### 0.3 进入本节前必须先记住的 3 个核心术语

- **缩放点积注意力（Scaled Dot-Product Attention, SDPA）**：把 $QK^\top$ 除以 $\sqrt{d_k}$ 稳住方差，再过 Causal Mask 与 Softmax 加权聚合 $V$，是 Transformer 的核心信息混合算子。
- **因果掩码（Causal Mask）**：在 Softmax 之前把严格上三角位置（$j > i$）置为 $-\infty$，锁死自回归时间因果性，保证未来信息泄露严格为 `0`。
- **RoPE（Rotary Position Embedding）**：仅对 $Q$ 和 $K$ 施加位置相关的分块 2D 正交旋转（**绝不旋转 $V$**），令注意力内积 $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ 天然编码相对距离且严格保持向量范数。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程与数学真相（Reality） |
| :--- | :--- |
| **误区 1**：“做因果掩码时把未来位置的打分填 `0` 就行了，或者等 Softmax 算完再把上三角乘以 `0` 遮掉。” | **两种写法全都是毁灭性 Bug！** ① Softmax 前填 `0`：因为 $e^0 = 1 > 0$，未来词依然分走巨额权重，训练时严重偷看答案（Loss 假装降到 `0.01`，推理生成全是乱码）；② Softmax 后乘 `0`：虽然表面上未来权重变 `0`，但历史词在 Softmax 阶段已经被未来词瓜分了分母，导致剩余行和严格小于 `1`，且概率大小依然隐式泄露了未来词的打分！**唯一正道是在 Softmax 前填 $-\infty$**。 |
| **误区 2**：“RoPE 既然是位置编码，应该像 Sinusoidal PE 一样直接加到输入 $X$ 上，或者对 $Q, K, V$ 三个张量一起旋转才公平。” | **彻底破坏数学不变量！** ① 如果把位置向量加到 $X$ 上，展开 $(q + p_m)^\top (k + p_n)$ 会冒出四项混杂的绝对交叉项，丧失平移不变性；② 如果连 $V$ 也旋转，由于 $V$ 是直接做加权求和 $\sum_n \alpha_{m,n} V_n$ 而非与 $R_m$ 配对抵消，来自不同位置的同义特征会被拧向不同方向相互抵消，语义聚合直接崩坏！**RoPE 只能作用于 $Q$ 和 $K$**。 |
| **误区 3**：“RoPE 的 `cos`/`sin` 只是常数查表，为了省显存直接和权重一起转成 FP16 或 BF16 来算 `angles = pos * inv_freq` 就行。” | **64K+ 长上下文的头号隐形杀手！** FP16 最大可表示正数仅为 **`65,504`**，当序列跨过 `65,536` 时位置索引直接溢出为 `inf`，$\cos(\infty) = \mathbf{NaN}$ 瞬间击穿整批推理！而 BF16 仅有 7 位尾数，在 `pos = 16,384` 时 `cos` 误差已高达 **`1.885`**（相位完全错乱）！生产中**必须强制在 FP32 中计算频率与旋转角**。 |

---

## 1. 为什么必须解决它？（第一性原理、物理账本与全景架构）

在 RNN（LSTM/GRU）时代，信息必须像接力棒一样从 $t=1 \to 2 \to \dots \to T$ 串行传递：第 1000 个词要想看到第 1 个词，梯度必须穿越 999 次矩阵连乘（极易梯度消失），且训练完全无法沿时间维并行，GPU 上万个核心只能干等。

Self-Attention 用**全连接动态路由矩阵 $Q K^\top \in \mathbb{R}^{T \times T}$** 一举打破了串行魔咒：任意两个词的距离缩短为 $O(1)$，整条序列所有时间步可以在 GPU Tensor Core 上一次并行算完！但这种“暴力全连接”也立刻带来了三大底层物理与数学难题：

### 1.1 物理账本一：$O(T^2)$ 算力与 HBM 中间矩阵显存爆炸墙

设微批次大小为 $B$、注意力头数为 $H$、序列长度为 $T$、单头维度为 $D$（$d_{\text{model}} = H \cdot D$）。标准手写自注意力的两大开销随 $T$ 呈平方级膨胀：
1. **单层 Attention 核心矩阵乘 FLOPs**（$Q K^\top$ 与 $A V$ 各占 $2 B H T^2 D$，不含 QKV/O 投影）：

   $$
   \text{FLOPs}_{\text{attn}} = 4 B H T^2 D \quad (\text{Causal 有效算力可省约一半，但朴素稠密矩阵乘仍算满 } 4 B H T^2 D)
   $$

2. **单层中间激活矩阵 HBM 显存占用**（朴素实现必须同时把打分矩阵 `scores` 和概率矩阵 `attn` 写入 HBM 供反向传播使用，BF16 = 2 字节）：

   $$
   \text{Mem}_{S, P} = 2 \times B \times H \times T^2 \times 2\text{ B} = 4 B H T^2\text{ Bytes}
   $$

取主流 8B 模型配置（**$B = 4,\; H = 32,\; D = 128$，BF16 精度**），看看随着上下文从 `1K` 拉长到 `128K`，单层标准自注意力的物理账本有多恐怖：

| 序列长度 $T$ | 单层 $S, P$ 矩阵大小 (`B=4, H=32`) | 单层 `S` + `P` HBM 显存 (BF16) | 单层 Attention FLOPs (`4BHT^2D`) | 32 层累计 `S` + `P` 显存（无重算） | 工程物理推论 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`1,024` (1K)** | `128 × 1K × 1K` | `0.54 GB` | `0.069 TFLOPs` | `17.2 GB` | 消费卡勉强可跑朴素实现 |
| **`4,096` (4K)** | `128 × 4K × 4K` | `8.59 GB` | `1.10 TFLOPs` | `274.9 GB` | 单卡 80GB H100 直接 OOM |
| **`8,192` (8K)** | `128 × 8K × 8K` | **`34.36 GB`** | `4.40 TFLOPs` | **`1.10 TB`** | 单层即可打爆 RTX 4090 (24GB)！ |
| **`32,768` (32K)** | `128 × 32K × 32K` | **`549.8 GB`** | `70.37 TFLOPs` | **`17.6 TB`** | 必须依赖 FlashAttention 将显存压回 $O(T)$ |
| **`131,072` (128K)** | `128 × 128K × 128K` | **`8,796 GB`** | `1,126 TFLOPs` | **`281.5 TB`** | 必须叠加 Ring / Context Parallelism 跨卡切分！ |

这张表直观揭示了整个 AI Infra 演进的第一驱动力：本节你手写的标准自注意力定义了**不可动摇的精确数学语义**，而后续 Stage 3/4 的 **KV-Cache、GQA、PagedAttention、FlashAttention 与 Context Parallel**，全都是在死守本节数学等价性的前提下，向这张 $O(T^2)$ 物理墙发起的围攻！

### 1.2 物理账本二：漏除 $\sqrt{d_k}$ 引发的 Softmax 方差爆炸与梯度死亡

当单头维度 $d_k = 128$ 或 $256$ 时，如果两个独立标准正态向量直接做点积 $s = q \cdot k$，其方差为 $\operatorname{Var}(s) = d_k$（当 $d_k = 256$ 时标准差高达 $\sigma = 16$！）。点积值轻易飙升到 `+35` 与 `-25`，经 Softmax 指数放大 $e^{35} \approx 1.6 \times 10^{15}$ 后，概率分布瞬间坍缩为接近 One-Hot 的 `[0.9999999, 1e-7, ...]`，信息熵跌至近零，反向传播梯度彻底消失（详见 2.1 节严格证明）。

### 1.3 物理账本三：为什么 GPT-2 绝对位置编码无法外推长文本？

早期 `nanoGPT`（GPT-2）使用可学习的绝对位置查找表 `wpe = nn.Embedding(1024, d_model)`，直接与词向量相加 `x = wte(idx) + wpe(pos)`。它存在三个致命硬伤：
1. **硬长度天花板**：位置 `1024` 根本没有训练过的表项，推理遇到 1025 个 Token 直接 `IndexError` 数组越界；
2. **缺乏平移不变性**：模型在位置 `10~15` 学到的短语搭配，挪到位置 `510~515` 时要重新适应完全不同的绝对位置偏置向量；
3. **跨层位置信号衰减**：位置信息只在第 0 层加过一次，穿过 32–80 层残差和 LayerNorm 后早已严重稀释；而 **RoPE 在每一层的 $Q, K$ 上都重新注入精确相对几何旋转**，彻底解决了这三大痛点！

### 1.4 现代 RoPE 因果多头自注意力全景数据流

```mermaid
flowchart TD
    X["输入隐藏状态 X<br/>shape: (B, T, d_model)"] --> FUSED["融合线性投影 W_QKV (bias=False)<br/>shape: (B, T, 3 * d_model)"]
    FUSED --> SPLIT["按通道切分 + 多头重排 transpose(1, 2)<br/>Q, K, V 各自形状: (B, H, T, D)"]
    SPLIT --> QN["可选 QK-Norm: RMSNorm(Q)<br/>抑制深层 Logits 尖刺"]
    SPLIT --> KN["可选 QK-Norm: RMSNorm(K)<br/>防止 Attention 熵坍缩"]
    SPLIT --> VPASS["V 保持原样 绝不旋转!<br/>(保护加权语义空间)"]
    QN --> RQ["RoPE 正交旋转 Q (FP32 预计算 cos/sin)<br/>注入绝对位置 m -> R_m q"]
    KN --> RK["RoPE 正交旋转 K (FP32 预计算 cos/sin)<br/>注入绝对位置 n -> R_n k"]
    RQ --> DOT["缩放批量点积 (Q_rot @ K_rot^T) / sqrt(D)<br/>内积仅依赖相对距离 (m - n), shape: (B, H, T, T)"]
    RK --> DOT
    DOT --> MASK["因果掩码 Causal Mask<br/>严格上三角 (j > i) 置为 -inf"]
    MASK --> SM["Safe Softmax(dim=-1)<br/>行减最大值防上溢, 未来权重严格为 0"]
    SM --> AV["加权值聚合 Attn @ V<br/>shape: (B, H, T, D)"]
    VPASS --> AV
    AV --> MERGE["transpose(1, 2).contiguous().view(B, T, d_model)<br/>+ 输出融合投影 W_O"]
    MERGE --> OUT["输出隐藏状态 O<br/>shape: (B, T, d_model)"]
```

---

## 2. 核心原理深挖

### 2.1 缩放点积自注意力与方差守恒的严格数学证明

给定单个注意力头的查询矩阵 $Q \in \mathbb{R}^{T_q \times d_k}$、键矩阵 $K \in \mathbb{R}^{T_k \times d_k}$、值矩阵 $V \in \mathbb{R}^{T_k \times d_v}$，缩放点积因果自注意力定义为：

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

其中自回归场景（$T_q = T_k = T$）的加性因果掩码矩阵 $M \in \mathbb{R}^{T \times T}$ 为：

$$
M_{i, j} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

#### 证明一：为什么缩放分母必须精确等于 $\sqrt{d_k}$？

假设经过 LayerNorm/RMSNorm 与恰当初始化后，查询向量 $q = (q_1, \dots, q_{d_k})^\top$ 与键向量 $k = (k_1, \dots, k_{d_k})^\top$ 的各分量近似独立同分布，满足 $\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$ 且 $\operatorname{Var}(q_r) = \operatorname{Var}(k_r) = 1$。考虑未缩放点积 $s = \sum_{r=1}^{d_k} q_r k_r$：

1. **均值**：由线性性与独立性，

   $$
   \mathbb{E}[s] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\,\mathbb{E}[k_r] = 0
   $$

2. **方差**：由于各项独立，方差直接相加；且 $\operatorname{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] - (\mathbb{E}[q_r k_r])^2 = \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] - 0 = 1 \cdot 1 = 1$，故：

   $$
   \operatorname{Var}(s) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = d_k \implies \operatorname{Std}(s) = \sqrt{d_k}
   $$

3. **除以 $\sqrt{d_k}$ 后的方差归一化**：

   $$
   \operatorname{Var}\!\left(\frac{s}{\sqrt{d_k}}\right) = \frac{1}{(\sqrt{d_k})^2}\operatorname{Var}(s) = \frac{d_k}{d_k} = 1
   $$

#### 证明二：Softmax 雅可比矩阵揭示的“饱和梯度死亡”机制

设单行打分向量为 $\tilde{s} = (\tilde{s}_1, \dots, \tilde{s}_T)$，输出概率为 $p_i = \frac{e^{\tilde{s}_i}}{\sum_l e^{\tilde{s}_l}}$。对 $\tilde{s}_j$ 求偏导可得 Softmax 的雅可比矩阵元素：

$$
\frac{\partial p_i}{\partial \tilde{s}_j} = p_i \left(\delta_{ij} - p_j\right) = \begin{cases} p_i (1 - p_i) & i = j \\ -p_i p_j & i \ne j \end{cases}
$$

**看清这个二次函数 $p_i(1 - p_i)$ 的致命脾气**：
- 当打分方差被控制在 $1$ 时，各 $p_i$ 均匀分布在 $(0, 1)$ 内部，梯度信号强劲畅通；
- 当忘记除 $\sqrt{d_k}$ 导致 $\tilde{s}$ 动辄差出 $20$ 时，最大值位置的 $p_{i^*} \approx 1 - 10^{-9}$，其余 $p_j \approx 10^{-9}$。代入雅可比矩阵：
  - 对角项 $p_{i^*}(1 - p_{i^*}) \approx 10^{-9} \to 0$；
  - 非对角项 $-p_i p_j \approx -10^{-9} \to 0$！
- 整个雅可比矩阵几乎沦为全零矩阵，反向传播链式法则经过 Softmax 时梯度瞬间乘以 $10^{-9}$ 直接截断——这就是“Softmax 饱和梯度死亡”！

#### 数值安全护栏：Safe Softmax

实际计算 $\operatorname{softmax}(\tilde{s})$ 时，直接算 $e^{\tilde{s}_j}$ 只要 $\tilde{s}_j > 88.7$（FP32）或 $> 11.09$（FP16）就会上溢为 `inf`，导致 `inf / inf = NaN`。利用指数平移不变性，先减去每行最大值 $m_i = \max_{j \le i} \tilde{s}_{i, j}$：

$$
p_{i, j} = \frac{\exp(\tilde{s}_{i, j} - m_i)}{\sum_{l=1}^{T} \exp(\tilde{s}_{i, l} - m_i)}
$$

由于每个有效项满足 $\tilde{s}_{i, j} - m_i \le 0$，指数结果严格落在 $(0, 1]$，彻底消除上溢，而分母中至少有一项（最大值本身）等于 $e^0 = 1$，保证分母 $\ge 1$ 绝不除以 `0`！

---

### 2.2 因果掩码（Causal Mask）精确数学与并行多头 Batched GEMM 内存布局

#### 1. 多头并行计算与张量 Stride 内存真相

单头注意力只有一组 $(W^Q, W^K, W^V)$，同一时刻只能按一种相关性加权（例如要么盯主语、要么盯前一个标点）。<strong>多头注意力（Multi-Head Attention, MHA）</strong>把 $d_{\text{model}}$ 拆成 $H$ 个维度为 $D = d_{\text{model}} / H$ 的独立表示子空间，并行运算后再拼接经 $W^O$ 融合：

$$
\operatorname{MHA}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_H) W^O, \qquad \operatorname{head}_h = \operatorname{Attention}(X W_h^Q,\; X W_h^K,\; X W_h^V)
$$

在工程实现中，千万不要写 `for h in range(n_heads)` 串行循环（会发射 $H$ 倍数量的小 GPU Kernel，Launch Overhead 直接把吞吐打残）！标准高效实现采用 **融合大矩阵乘 + 零拷贝维度重排 + 4D Batched GEMM**：

1. **融合 QKV 投影**：将 $W^Q, W^K, W^V$ 拼成单张权重 `W_qkv: (d_model, 3 * d_model)`，一次 GEMM 算出 `(B, T, 3 * d_model)` 再 `.chunk(3, dim=-1)`；
2. **多头拆分与转置**：`q = q.view(B, T, H, D).transpose(1, 2)` 得到 `(B, H, T, D)`。此时 PyTorch 执行 `q @ k.transpose(-2, -1)` 会自动把前两维 `(B, H)` 视为批量维，派发一次 `cublasGemmStridedBatchedEx` 在所有 SM 上满载并行算完全部 $B \times H$ 个头！
3. **为什么输出合头时必须写 `.transpose(1, 2).contiguous().view(B, T, C)`？**
   - `attn @ v` 的输出形状为 `(B, H, T, D)`，在内存中是按 `(H, T, D)` 连续排列的；
   - 调用 `.transpose(1, 2)` 仅仅交换了第 1 维和第 2 维的 **Stride（步长元数据）**，并未搬动底层内存，因此张量变成**非连续（Non-Contiguous）**；
   - `.view(B, T, C)` 要求被合并的末两维 `(H, D)` 在物理内存里紧挨在一起，若省略 `.contiguous()` 会直接抛出 `RuntimeError: view size is not compatible with input tensor's size and stride`！（也可改用 `.reshape(B, T, C)`，但显式写出 `.contiguous().view(...)` 能提醒工程师此处发生了一次物理转置拷贝，避免无意识的显存带宽浪费。）

> **架构演进伏笔（MHA $\to$ GQA $\to$ MLA）**：在推理 Decode 阶段，每个头都要缓存历史全部 $K, V$ 向量。为了压缩 KV-Cache 显存，现代大模型（Llama 3、Qwen 2.5）将 $K, V$ 头数减少为 $H_{kv} \ll H_q$（如 Llama 3 8B 使用 `32` 个 Q 头共享 `8` 个 KV 头，即 **GQA，Grouped-Query Attention**，KV-Cache 立省 `4×`！），而 DeepSeek-V2/V3 更进一步提出 **MLA（Multi-Head Latent Attention）** 将 KV 低秩联合压缩后再配合**解耦 RoPE**，详见下一章 [modern-transformer](/notes/00b-llm-from-scratch/modern-transformer/) 与 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/)。

---

### 2.3 RoPE（旋转位置编码）复数严格证明、三大性质与 Interleaved vs Half-Split 同构陷阱

#### 1. 分块正交旋转矩阵与复数严格证明

RoPE（Su et al., *RoFormer*, 2021）的核心问题极度纯粹：**是否存在一种只依赖绝对位置 $m$ 的变换 $f(q, m)$ 和 $f(k, n)$，使得它们的内积 $\langle f(q, m), f(k, n) \rangle$ 严格仅仅是 $(q, k, m - n)$ 的函数？**

先看二维平面 $d = 2$。把二维实向量 $x = (x_0, x_1)^\top \in \mathbb{R}^2$ 等价写成复数 $z = x_0 + \mathrm{i} x_1 \in \mathbb{C}$，定义位置旋转变换为乘以单位模复数 $e^{\mathrm{i} m \theta}$：

$$
f(x, m) = (x_0 + \mathrm{i} x_1) e^{\mathrm{i} m \theta} = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} x_0 \\ x_1 \end{pmatrix} = R_m(\theta)\, x
$$

利用实内积与复共轭乘积实部的等价关系 $\langle u, v \rangle_{\mathbb{R}^2} = \operatorname{Re}(u \, v^*)$，计算旋转后的内积：

$$
\langle f(q, m),\, f(k, n) \rangle = \operatorname{Re}\!\left[ \left(q\, e^{\mathrm{i} m \theta}\right) \left(k\, e^{\mathrm{i} n \theta}\right)^* \right] = \operatorname{Re}\!\left[ q\, k^*\, e^{\mathrm{i} (m - n) \theta} \right]
$$

**看那神奇的指数抵消：$e^{\mathrm{i} m \theta} \cdot e^{-\mathrm{i} n \theta} = e^{\mathrm{i} (m - n) \theta}$！绝对位置 $m$ 和 $n$ 在内积瞬间彻底消元，只留下纯粹的相对距离 $(m - n)$！**

推广到任意偶数维 $d$：将向量划分为 $d/2$ 组独立的二维平面 $(x_{2i}, x_{2i+1})$（$i = 0, 1, \dots, d/2 - 1$），分配几何递减的角频率：

$$
\theta_i = \Theta^{-2i / d}, \qquad \text{默认基频 } \Theta = 10000 \text{（Llama 3 扩至 } 500000\text{，Qwen 2.5 扩至 } 1000000\text{）}
$$

构造 $d \times d$ 分块对角正交旋转矩阵 $R_{\Theta, m}^d = \operatorname{diag}\!\left(R_m(\theta_0), R_m(\theta_1), \dots, R_m(\theta_{d/2-1})\right)$。由于每个 $2 \times 2$ 块满足正交性 $R_m(\theta_i)^\top = R_{-m}(\theta_i)$ 与群加法性 $R_{-m}(\theta_i) R_n(\theta_i) = R_{n-m}(\theta_i)$，立得：

$$
(R_{\Theta, m}^d\, q)^\top (R_{\Theta, n}^d\, k) = q^\top (R_{\Theta, m}^d)^\top R_{\Theta, n}^d\, k = q^\top R_{\Theta, n - m}^d\, k
$$

而且注意工程上**绝不会真的构造稠密的 $d \times d$ 稀疏块矩阵去乘向量**（那要花 $O(d^2)$ 计算），只需用逐元素广播乘法即可在 **$O(d)$** 时间完成精确旋转：

$$
\begin{aligned}
x'_{2i} &= x_{2i} \cos(m\theta_i) - x_{2i+1} \sin(m\theta_i) \\
x'_{2i+1} &= x_{2i} \sin(m\theta_i) + x_{2i+1} \cos(m\theta_i)
\end{aligned}
$$

#### 2. RoPE 白送的三大极品数学性质

1. **严格模长守恒（Norm Preservation）**：

   $$
   \|R_{\Theta, m}^d x\|_2^2 = x^\top (R_{\Theta, m}^d)^\top R_{\Theta, m}^d x = x^\top I x = \|x\|_2^2
   $$

   无论序列位置 $m$ 是 `5` 还是 `100,000`，向量欧几里得范数分毫不差，绝不破坏缩放点积的方差守恒假设，也不会随位置增大引发激活爆炸！
2. **严格相对位置平移不变性（Translation Invariance）**：
   对任意平移量 $\Delta \in \mathbb{Z}$，有 $(R_{m+\Delta} q)^\top (R_{n+\Delta} k) = q^\top R_{(n+\Delta)-(m+\Delta)} k = q^\top R_{n-m} k = (R_m q)^\top (R_n k)$；且当 $m = n$（词看自己）时，$R_m^\top R_m = I$，自注意力对角线点积与未旋转时**完全相等**！
3. **远程衰减特性（Long-Term Decay）**：
   记相对距离 $\Delta = m - n$，把 $d/2$ 个复平面内积按阿贝尔分布求和（Summation by Parts）重排，设部分和 $S_j = \sum_{i=0}^{j-1} e^{\mathrm{i}\Delta \theta_i}$ 与相邻维度差 $h_i = q_i k_i^*$，则：

   $$
   \left| \sum_{i=0}^{d/2-1} h_i e^{\mathrm{i}\Delta \theta_i} \right| \le \max_i |h_{i+1} - h_i| \sum_{j=1}^{d/2} |S_j|
   $$

   由于 $\theta_i = \Theta^{-2i/d}$ 几何跨度覆盖多个数量级，当相对距离 $\Delta$ 增大时，不同频率的单位复向量 $e^{\mathrm{i}\Delta \theta_i}$ 在单位圆上剧烈相位错开、互相抵消，导致上界系数 $\frac{1}{d/2}\sum_{j=1}^{d/2}|S_j|$ 随 $\Delta$ 增大呈振荡式自然衰减——模型无需手工加衰减偏置就天然具备“越近越相关、越远越谨慎”的归纳偏置！

#### 3. 工程头号暗坑：Interleaved `(0::2, 1::2)` vs Half-Split `(:d/2, d/2:)` 同构陷阱

开源生态里存在**两种互不兼容但数学同构**的二维配对约定：
- **Interleaved（相邻偶奇配对）**：把 `(x[0], x[1])`, `(x[2], x[3])`, ... 配成二维旋转对。代表实现：**RoFormer 原论文、Meta 官方 `llama3` (`torch.view_as_complex`)、`stanford-cs336`、以及本节点 `./labs/exercise.py`**。
- **Half-Split（前后半区配对）**：把 `(x[0], x[d/2])`, `(x[1], x[d/2+1])`, ... 配成二维旋转对，用 `rotate_half(x) = cat([-x2, x1])` 写成 `x * cos + rotate_half(x) * sin`。代表实现：**HuggingFace `transformers` (`LlamaRotaryEmbedding`)、GPT-NeoX、Qwen 2.5、vLLM/SGLang（默认 HF 布局）**。

**为什么两者在数学上完全等价，却绝不能混用同一份权重？**
存在一个固定的维度置换矩阵 $P$（把偶索引排前半、奇索引排后半），使得 $R_{\text{half}} = P R_{\text{interleaved}} P^\top$。若从零训练，线性层 $W_Q, W_K$ 会自动适配任意一种排列，最终表达能力 100% 等价；但如果你把 **Meta 官方训练好的 Interleaved 权重直接加载到 HuggingFace 的 Half-Split 代码里而不对 $W_Q, W_K$ 的输出行做置换 $P$**，旋转配对的坐标全部错位，旋转后向量的余弦相似度瞬间跌到 **`~0.58`**，模型会在不报任何 Shape 错误的情况下静默失智！（详见 2.7 节 War Story 1 与 4.2 节转换源码！）

---

### 2.4 长上下文外推密码：RoPE 基频 $\Theta$ 缩放、PI、NTK-Aware、YaRN 与 QK-Norm

如果模型只在 `4K` 长度（$\Theta = 10000$）上预训练过，直接推理 `32K` 文本（外推倍率 $s = L'/L = 8$）会发生什么？PPL 会在 `4,097` 之后直线飙升至几百！为什么标榜相对位置的 RoPE 还是不能免费无限外推？

**第一性原理视角——波长（Wavelength）与旋转圈数（Rotations）**：
第 $i$ 组二维平面的旋转波长（转满完整一圈 $2\pi$ 所需的 Token 距离）为：

$$
\lambda_i = \frac{2\pi}{\theta_i} = 2\pi \Theta^{2i / d}
$$

- **高频维度（小 $i$，如 $i=0, \lambda_0 = 2\pi \approx 6.28$）**：在 `4K` 训练期间已经完整旋转了 $4096 / 6.28 \approx 652$ 圈！所有 $(0, 2\pi)$ 相位角早被训练得滚瓜烂熟，**天然不怕外推**；
- **低频维度（大 $i$，如 $i = d/2 - 1, \lambda \approx 2\pi \times 10000 \approx 62,832$）**：在 `4K` 训练期间连 $1/15$ 圈都没转完（角度只见过 $[0, 0.41]$ 弧度）！一旦推理拉到 `32K`，角度冲到 `3.2` 弧度——模型从未见过的“分布外角度区域（OOD Phase）”，注意力打分彻底失控！

为了突破这个天花板，工业界在 2023–2025 年演进出了四代核心技术：

1. **Position Interpolation (PI, Chen et al. 2023)**：暴力把所有位置除以倍率 $s$（等价于全部频率同乘 $1/s$：$\theta'_i = \theta_i / s$）。低频确实被拉回了训练角度区间，但**把高频也一刀切变慢了 $s$ 倍**，导致模型看不清相邻 1~2 个词的精细语序，必须长微调恢复；
2. **NTK-Aware Scaling / ABF（Adjusted Base Frequency，Llama 3 & Qwen 2.5 采用）**：不改位置索引，而是把 RoPE 基频 $\Theta$ 放大：

   $$
   \Theta' = \Theta \cdot s^{\frac{d}{d - 2}} \quad \text{（或直接把基频从 } 10{,}000 \text{ 拉到 } 500{,}000 \sim 1{,}000{,}000\text{）}
   $$

   因为 $\theta_i = (\Theta')^{-2i/d}$，当 $i = 0$ 时 $\theta_0 \equiv 1$ **纹丝不动**（高频分辨率无损！），而越往高索引 $i$ 频率被拉伸得越多（低频平滑内插），几乎不损失短文精度！
3. **YaRN（Yet another RoPE extensioN, Peng et al. ICLR 2024）**：把 NTK 推向理论最优——引入<strong>按波长分段斜坡（NTK-by-parts）</strong>与**注意力温度重缩放（Attention Scaling）**：
   - 定义第 $i$ 维在原训练窗口 $L$ 内的旋转圈数 $r_i = L / \lambda_i$，设定两个阈值 $\beta_{\text{slow}} = 1$（不足 1 圈的低频维完全内插）与 $\beta_{\text{fast}} = 32$（超过 32 圈的高频维完全外推），构造分段线性权重 $\gamma_i = \operatorname{clip}\!\left(\frac{r_i - \beta_{\text{slow}}}{\beta_{\text{fast}} - \beta_{\text{slow}}},\, 0,\, 1\right)$，逐维混合频率：

     $$
     \theta_i^{\text{YaRN}} = (1 - \gamma_i) \frac{\theta_i}{s} + \gamma_i \theta_i
     $$

   - 同时，由于长序列下 Softmax 分母项数变多导致注意力熵增大、分布趋平，YaRN 额外给缩放点积施加温度修正系数：

     $$
     \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1 \quad \text{（工程上只需将预计算的 } \cos, \sin \text{ 同乘 } \sqrt{1/t}\text{，零额外算子开销！）}
     $$

   例如 $s = 4\times$ 时，$\sqrt{1/t} = 0.1 \ln(4) + 1 \approx \mathbf{1.1386}$，只需极少微调步骤就能把 `4K` 模型推到 `64K–128K`！
4. **QK-Norm（Dehghani et al. / `nanochat` / Gemma 2 & 3 / Qwen 3）**：
   即便除以了 $\sqrt{d_k}$，在大批次、大学习率、超深层（60+ 层）或超长上下文训练中，$W_Q, W_K$ 的权重范数依然会在训练中期不受控地膨胀，导致个别注意力头的 Logits 冲破 `50+`，触发 **Attention Entropy Collapse（注意力熵坍缩）与 Loss Spike 炸毁训练**！
   **极简神技 QK-Norm**：在送入 RoPE 之前（或之后，因 RMSNorm 与正交旋转范数兼容，现代 `nanochat`/Qwen 3 多在头内逐头施加 `RMSNorm`），对 $Q$ 和 $K$ 各自做一次 RMSNorm：

   $$
   \hat{q} = \operatorname{RMSNorm}(q), \qquad \hat{k} = \operatorname{RMSNorm}(k)
   $$

   由于 $\|\hat{q}\|_2 \approx \sqrt{d_k}$、$\|\hat{k}\|_2 \approx \sqrt{d_k}$，由柯西-施瓦茨不等式，缩放后的注意力打分被强力锁死在有界安全区间内，彻底根治大步长训练的注意力爆炸！

---

### 2.5 全过程手算推演（Worked Numerical Walkthrough：`T=3, D=4, \Theta=10000`）

下面我们用一组极其清爽、人人可用计算器逐位核对的数字（**单头序列长度 $T = 3$、头维度 $D = 4$、标准基频 $\Theta = 10000$**），从原始 $Q, K, V$ 一路手算到 RoPE 旋转、相对位置平移检验、因果掩码、Safe Softmax 与最终输出矩阵 $O$！（所有结果均由双精度 PyTorch 校验至 `1e-16`。）

#### 第 1 步：给定输入矩阵 $Q, K, V \in \mathbb{R}^{3 \times 4}$

$$
Q = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 1 & 0 \\ 1 & 1 & 0 & 1 \end{pmatrix}, \qquad
K = \begin{pmatrix} 1 & 0 & 0 & 1 \\ 1 & 1 & 1 & 0 \\ 0 & 1 & 1 & 1 \end{pmatrix}, \qquad
V = \begin{pmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 3 & 2 \\ 2 & 0 & 1 & 4 \end{pmatrix}
$$

注意 $Q$ 的三行欧几里得模长分别为 $\|q_0\| = \sqrt{2} \approx 1.4142$、$\|q_1\| = \sqrt{2} \approx 1.4142$、$\|q_2\| = \sqrt{3} \approx 1.7321$。

#### 第 2 步：计算 RoPE 频率表与各位置旋转角（Interleaved 偶奇配对）

因 $D = 4$，有 $D/2 = 2$ 组二维平面（高频平面 `dim (0, 1)` 与低频平面 `dim (2, 3)`）：
- $\theta_0 = 10000^{-0/4} = \mathbf{1.0\text{ rad}}$（高频秒针：每走 1 步转 `1 rad` $\approx 57.3^\circ$）
- $\theta_1 = 10000^{-2/4} = 10000^{-0.5} = \mathbf{0.01\text{ rad}}$（低频时针：每走 1 步转 `0.01 rad` $\approx 0.573^\circ$）

由此算出各位置（同时算上 $m=8, 10$ 用于马上验证平移不变性！）的精确 $(\cos, \sin)$ 表：

| 位置 $m$ | 角度 $(m\theta_0,\; m\theta_1)$ | $\cos(m\theta_0),\; \sin(m\theta_0)$ | $\cos(m\theta_1),\; \sin(m\theta_1)$ |
| :---: | :---: | :---: | :---: |
| **`m = 0`** | `(0.00, 0.00)` | `( 1.000000,  0.000000)` | `(1.000000, 0.000000)` |
| **`m = 1`** | `(1.00, 0.01)` | `( 0.540302,  0.841471)` | `(0.999950, 0.010000)` |
| **`m = 2`** | `(2.00, 0.02)` | `(-0.416147,  0.909297)` | `(0.999800, 0.019999)` |
| `m = 8` | `(8.00, 0.08)` | `(-0.145500,  0.989358)` | `(0.996802, 0.079915)` |
| `m = 10` | `(10.00, 0.10)` | `(-0.839072, -0.544021)` | `(0.995004, 0.099833)` |

#### 第 3 步：逐行应用 2D 正交旋转得到 $Q_{\text{rot}}$ 与 $K_{\text{rot}}$（验证模长守恒）

套用公式 $x'_{2i} = x_{2i}\cos - x_{2i+1}\sin,\; x'_{2i+1} = x_{2i}\sin + x_{2i+1}\cos$：
- **以 $q_2 = (1, 1, 0, 1)$ 在位置 $m=2$ 为例**：
  - 高频对 `(1, 1)` 转 `2 rad`：
    - $q'_{2,0} = 1\cdot(-0.416147) - 1\cdot(0.909297) = \mathbf{-1.325444}$
    - $q'_{2,1} = 1\cdot(0.909297) + 1\cdot(-0.416147) = \mathbf{0.493151}$
  - 低频对 `(0, 1)` 转 `0.02 rad`：
    - $q'_{2,2} = 0 - 1\cdot(0.019999) = \mathbf{-0.019999}$
    - $q'_{2,3} = 0 + 1\cdot(0.999800) = \mathbf{0.999800}$
  - 核对模长：$\sqrt{(-1.325444)^2 + 0.493151^2 + (-0.019999)^2 + 0.999800^2} = \sqrt{3.000000} = \mathbf{1.7321}$（与旋转前分毫不差！）。

完整旋转后矩阵（保留 4 位小数展示，中间计算保留全精度）：

$$
Q_{\text{rot}} = \begin{pmatrix}
1.0000 & 0.0000 & 1.0000 & 0.0000 \\
-0.8415 & 0.5403 & 1.0000 & 0.0100 \\
-1.3254 & 0.4932 & -0.0200 & 0.9998
\end{pmatrix}, \qquad
K_{\text{rot}} = \begin{pmatrix}
1.0000 & 0.0000 & 0.0000 & 1.0000 \\
-0.3012 & 1.3818 & 1.0000 & 0.0100 \\
-0.9093 & -0.4161 & 0.9798 & 1.0198
\end{pmatrix}
$$

#### 第 4 步：现场见证奇迹——验证 `(m=2, n=0)` 与 `(m=10, n=8)` 严格相等！

1. **在位置 `(m=2, n=0)` 计算 $q_2$ 与 $k_0$ 的旋转点积**（相对距离 $\Delta = m - n = 2$）：

   $$
   q_{2,\text{rot}}(2) \cdot k_{0,\text{rot}}(0) = (-1.325444)(1) + (0.493151)(0) + (-0.019999)(0) + (0.999800)(1) = \mathbf{-0.325644}
   $$

2. **现在把这对向量整体往后平移 8 格到 `(m=10, n=8)`**（相对距离依然是 $10 - 8 = 2$）：
   - $q_{2,\text{rot}}(10) = (-0.295051,\; -1.383093,\; -0.099833,\; 0.995004)$（四个坐标变得面目全非！）
   - $k_{0,\text{rot}}(8) = (-0.145500,\; 0.989358,\; -0.079915,\; 0.996802)$（四个坐标也变得面目全非！）
   - 做点积：

     $$
     (-0.295051)(-0.145500) + (-1.383093)(0.989358) + (-0.099833)(-0.079915) + (0.995004)(0.996802)
     $$

     $$
     = 0.042930 - 1.368374 + 0.007978 + 0.991822 = \mathbf{-0.325644} \quad (\text{误差 } 3.33 \times 10^{-16}\text{！})
     $$

#### 第 5 步：缩放点积 $\to$ 因果掩码 $\to$ Safe Softmax $\to$ 最终输出 $O$

1. **原始点积矩阵 $Q_{\text{rot}} K_{\text{rot}}^\top$**（注意对角线 $m=n$ 恰好等于未旋转的 $q_m \cdot k_m = 1, 2, 2$！）：

   $$
   Q_{\text{rot}} K_{\text{rot}}^\top = \begin{pmatrix} 1.000000 & 0.698781 & 0.070504 \\ -0.831471 & 2.000000 & 1.530252 \\ -0.325644 & 1.070605 & 2.000000 \end{pmatrix}
   $$

2. **缩放除以 $\sqrt{D} = \sqrt{4} = 2$，并施加严格上三角 $-\infty$ 因果掩码**：

   $$
   S_{\text{masked}} = \begin{pmatrix} 0.500000 & -\infty & -\infty \\ -0.415736 & 1.000000 & -\infty \\ -0.162822 & 0.535302 & 1.000000 \end{pmatrix}
   $$

3. **逐行 Safe Softmax（先减每行最大值 $m_i$ 再取指数归一化）**：
   - **第 0 行**（$m_0 = 0.5$）：$\left[e^0,\, e^{-\infty},\, e^{-\infty}\right] / 1 = \mathbf{[1.000000,\; 0.000000,\; 0.000000]}$
   - **第 1 行**（$m_1 = 1.0$）：差值 $[-1.415736, 0, -\infty]$ $\to$ 指数 $[0.242747, 1.0, 0]$，和 $= 1.242747$ $\implies \mathbf{[0.195331,\; 0.804669,\; 0.000000]}$
   - **第 2 行**（$m_2 = 1.0$）：差值 $[-1.162822, -0.464698, 0]$ $\to$ 指数 $[0.312603, 0.628325, 1.0]$，和 $= 1.940928$ $\implies \mathbf{[0.161058,\; 0.323724,\; 0.515218]}$

   注意力权重矩阵 $A$（每行严格和为 `1`，上三角严格为 `0`）：

   $$
   A = \begin{pmatrix} 1.000000 & 0.000000 & 0.000000 \\ 0.195331 & 0.804669 & 0.000000 \\ 0.161058 & 0.323724 & 0.515218 \end{pmatrix}
   $$

4. **加权聚合未旋转的 $V$ 得到最终输出 $O = A V$**：
   - 第 0 行：$1.0 \cdot [1, 2, 0, 1] = \mathbf{[1.000000,\; 2.000000,\; 0.000000,\; 1.000000]}$（完全不受未来 $v_1, v_2$ 影响！）
   - 第 1 行：$0.195331 [1,2,0,1] + 0.804669 [0,1,3,2] = \mathbf{[0.195331,\; 1.195331,\; 2.414007,\; 1.804669]}$
   - 第 2 行：$0.161058 [1,2,0,1] + 0.323724 [0,1,3,2] + 0.515218 [2,0,1,4] = \mathbf{[1.191493,\; 0.645841,\; 1.486390,\; 2.869377]}$

   与 PyTorch 官方融合核 `F.scaled_dot_product_attention(Q_rot, K_rot, V, is_causal=True)` 比对，最大绝对误差仅为 **`2.22e-16`**（IEEE-754 双精度机器 epsilon）！

---

### 2.6 位置编码演进对比与生产架构选型决策树

#### 1. 五代位置编码方案全景工程对比矩阵

| 位置编码方案 | 注入位置与方式 | 额外可学习参数 | 相对位置平移不变性 | 长上下文外推能力 | FlashAttention 硬件兼容性 | 工业界代表模型 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Sinusoidal APE** (2017) | 第 0 层加性 `X + PE` | `0` | 弱（交叉项破坏） | 差（实测 $> 1.5\times$ 即退化） | 完美 | 原始 Transformer |
| **Learned APE** (GPT-2) | 第 0 层加性 `X + wpe[pos]` | $L_{\max} \cdot d$ | 无 | **不可外推（直接越界报错）** | 完美 | GPT-2 / `nanoGPT` / BERT |
| **ALiBi** (ICLR 2022) | 注意力分数加固定线性斜率 $-m_h |i - j|$ | `0` | 强（显式距离惩罚） | **极强（零微调外推）**，但远距检索衰减过猛 | 中（需特制支持偏置的 FA 核） | BLOOM / MPT / Baichuan-1 |
| **标准 RoPE** (2021) | 每层对 $Q, K$ 施加正交旋转 | `0` | **严格平移不变** | 中（配合高 $\Theta$ 可直接预训练至 128K） | **完美**（融合进 QKV 后标准 FA 零改动） | Llama 1/2/3 / Mistral / DeepSeek |
| **RoPE + YaRN + QK-Norm** | 每层 `RMSNorm(Q,K)` + 分段波长缩放 + 温度修正 | 仅 $2D$ / 层 | **严格平移不变** | **旗舰级（低成本外推 $4\times \sim 32\times$）** | **完美**（温度因子直接吸收进 `cos/sin`） | Qwen 2.5/3 / DeepSeek-V3 / Gemma 2/3 |
| **iRoPE / 混合 NoPE** (2025) | 局部滑窗层用 RoPE + 全局层不加 PE（NoPE） | `0` | 局部严格 + 全局无偏 | **超百万 Token 检索（1M–10M）** | 完美 | Llama 4 / Cohere Command-A |

#### 2. 现代自注意力与位置编码选型决策树

```mermaid
flowchart TD
    START["设计 Transformer 注意力与位置编码"] --> Q1{"目标上下文窗口与训练阶段？"}
    Q1 -->|"短上下文 <= 8K 从零预训练"| R1["标准 RoPE (Theta = 10,000)<br/>FP32 预计算 persistent=False 缓存<br/>+ 融合 QKV 投影 + F.sdpa"]
    Q1 -->|"长上下文 32K ~ 128K 原生预训练"| R2["高基频 RoPE (Theta = 500,000 ~ 1,000,000)<br/>+ 分阶段递增长度预训练 (4K -> 32K -> 128K)<br/>+ 强烈建议开启 QK-Norm 防长文熵坍缩"]
    Q1 -->|"已有 4K/8K 权重 低成本扩至 64K~128K"| R3["采用 YaRN (NTK-by-parts + mscale 温度缩放)<br/>用 0.5%~2% 长文语料继续微调<br/>保持短文精度零退化"]
    Q1 -->|"超长百万上下文 (256K ~ 1M+)"| R4["RoPE (YaRN/高基频) + 局部/全局交替 iRoPE<br/>+ GQA/MLA 压缩 KV-Cache<br/>+ FlashAttention + Context Parallel"]
    R1 --> CHECK{"模型深度 >= 24 层或使用大学习率?"}
    R2 --> CHECK
    R3 --> CHECK
    CHECK -->|"是"| QK["务必加上逐头 QK-Norm (RMSNorm)<br/>并确保 RoPE 计算位于 autocast(enabled=False) FP32 区"]
    CHECK -->|"否 (小模型教学原型)"| BASE["标准 1/sqrt(d_k) 缩放即可稳定收敛"]
```

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：Interleaved vs Half-Split RoPE 静默错位导致权重转换后模型“胡言乱语”

1. **① 事故现象**：
   某团队将 Meta 官方开源的 Llama 3 权重（或自研训练框架产出的 Checkpoint）迁移到 HuggingFace / 自研 C++ 推理引擎。前向过程**没有任何 Shape 报错、没有 `NaN`、也没有异常日志**，但上线测试时模型短句还能磕磕绊绊蹦出几个英文词，稍微一长（超过 20 个 Token）就开始语法错乱、驴唇不对马嘴，验证集 PPL 从正常的 `6.1` 暴涨到 `45+`！
2. **② 根因链**：
   Meta 官方代码使用 **Interleaved 偶奇配对**（`torch.view_as_complex(x.reshape(..., -1, 2))`），而 HuggingFace / vLLM 默认使用 **Half-Split 前后半区配对**（`rotate_half`）。迁移脚本直接把 `wq.weight`、`wk.weight` 原样复制了过去，**遗漏了对输出行做维度置换 `permute`**！
   我们的 PyTorch 实测表明，对同一输入分别施加 Interleaved 与 Half-Split 旋转，输出的余弦相似度跌落至仅 **`0.5814`**（并非 `0`，所以模型在极短位置 $m=0$ 旋转角为 `0` 时完全一致、短句貌似还有点语义，位置越往后相位越歪，极具欺骗性！）。
3. **③ 诊断与定位脚本**：
   在排查任何跨框架推理精度退化时，**第一步就是固定 `pos = 0` vs `pos = 15` 逐层比对 `q_rot` 余弦相似度**：
   ```python
   import torch, torch.nn.functional as F

   def diagnose_rope_layout_mismatch(q_rot_ref: torch.Tensor, q_rot_new: torch.Tensor) -> None:
       sim_pos0 = F.cosine_similarity(q_rot_ref[..., 0, :].flatten(), q_rot_new[..., 0, :].flatten(), dim=0).item()
       sim_pos15 = F.cosine_similarity(q_rot_ref[..., 15, :].flatten(), q_rot_new[..., 15, :].flatten(), dim=0).item()
       print(f"pos=0 cosine={sim_pos0:.6f} | pos=15 cosine={sim_pos15:.6f}")
       # 典型症状：pos=0 完美 1.000000（因为 cos(0)=1, sin(0)=0 不旋转！），pos=15 暴跌至 ~0.58！
       if sim_pos0 > 0.9999 and sim_pos15 < 0.95:
           raise RuntimeError("ROPE LAYOUT MISMATCH! Check Interleaved (0::2, 1::2) vs Half-Split (:D/2, D/2:)!")
   ```
4. **④ 生产修复与门禁**：
   - 在从 Meta Interleaved 权重转换至 HF Half-Split 时，必须对每一层的 $W_Q$ 和 $W_K$ 执行精确的行置换（$W_V$ 和 $W_O$ **绝对不要置换**！）：
     ```python
     def permute_meta_to_hf(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
         # (n_heads * head_dim, d_in) -> 把每头内部的 (even, odd) 交错拆成 [all_evens, all_odds]
         return w.view(n_heads, head_dim // 2, 2, -1).transpose(1, 2).reshape_as(w)
     ```
   - **上线门禁**：任何推理引擎接入新权重前，必须在 CI 中跑一条长度为 `32` 的 Golden Input 逐层 Activation Diff（要求第 0 层 `q_rot` 与最终 Logits 的最大绝对误差 `< 1e-3`）。

---

#### 事故二：因果掩码错填 `0` 替代 `-inf` 引发“训练 Loss 神速归零，上线推理彻底失智”

1. **① 事故现象**：
   一位新人手写自注意力训练代码，刚训完第 1 个 Epoch 就兴奋地在群里报喜：“咱们新架构太强了，训练 Loss 200 步就从 `10.5` 狂降到 `0.02`！”结果一拿 Checkpoint 去做自回归 `generate()` 生成，吐出来的全是不连贯的胡言乱语！
2. **② 根因链**：
   打开代码一看，因果掩码写成了一行看似无害的 `scores = scores.masked_fill(upper_mask, 0.0)`（或者 `scores = scores * lower_tri_mask`）！
   - 当被遮挡的未来位置得分变为 `0.0` 而非 `-inf` 时，送入 Softmax 会算出 $e^{0.0} = \mathbf{1.0}$！如果历史正常打分是负数（例如 `-0.5`），未来位置的注意力权重反而比历史位置**还大**；
   - 训练阶段因为整条序列并行前向，第 $t$ 个位置通过非零未来权重直接把第 $t+1$ 个位置的正确答案抄进了自己的隐藏状态，轻轻松松把交叉熵 Loss 刷到趋近 `0`；
   - 一旦切到自回归推理，未来 Token 根本还没生成出来，模型失去“作弊抄答案的通道”，当场原形毕露！
3. **③ 诊断命令与自动零泄露探针**：
   不要等到训完才发现！每次修改 Attention 代码，用 10 行“未来扰动零泄露单测 + 梯度流断言”秒杀一切掩码 Bug：
   ```python
   def assert_zero_future_leakage(attn_module: torch.nn.Module, d_model: int, T: int = 12) -> None:
       attn_module.eval()
       x1 = torch.randn(2, T, d_model)
       x2 = x1.clone()
       x2[:, T // 2 :, :] += 100.0  # 暴力篡改后半段未来 Token
       with torch.no_grad():
           y1, y2 = attn_module(x1), attn_module(x2)
       max_leak = (y1[:, : T // 2, :] - y2[:, : T // 2, :]).abs().max().item()
       assert max_leak == 0.0, f"CAUSAL LEAK DETECTED: max_leak={max_leak:.3e}!"
   ```
4. **④ 生产修复与门禁**：
   - Softmax 前严格使用 `scores.masked_fill(mask, float("-inf"))`（或 FP16 早期兼容环境下用 `torch.finfo(scores.dtype).min`）；
   - 将 `assert_zero_future_leakage`（同时覆盖前向输出差与反向梯度 $\partial y_{t} / \partial x_{>t} \equiv 0$）列为所有 Attention 改动合入主干前的强制 PR 门禁。

---

#### 事故三：64K–128K 长上下文下 RoPE `cos/sin` 使用 FP16/BF16 计算引发“困惑度悬崖与 NaN 爆炸”

1. **① 事故现象**：
   某长文本模型（Llama 3 架构，$\Theta = 500{,}000$，$D = 128$）在 `4K–8K` 评测集上精度无懈可击，但把推理长度拉到 `32K` 时大海捞针（NIAH）召回率断崖暴跌，一跨过 `65,536`（64K）上下文更是直接全屏输出 **`NaN`**！
2. **② 根因链**：
   工程师在 `__init__` 或 `forward` 里把 RoPE 频率计算写在了全局 `torch.amp.autocast(dtype=torch.float16)`（或 `model.to(torch.bfloat16)`）上下文中，导致 `pos` 和 `inv_freq` 被隐式转成了低精度浮点再相乘！
   看我们用 PyTorch 实测出来的触目惊心的精度崩塌账本（$\Theta = 500{,}000, D = 128$，对比标准 FP32）：

   | 序列位置 `pos` | FP16 下的 `pos` 数值 | FP16 `cos` 最大绝对误差 | FP16 是否炸 `NaN` | BF16 `cos` 最大绝对误差 | 物理原因 |
   | :---: | :---: | :---: | :---: | :---: | :--- |
   | `1,024` | `1024.0` | `0.1678` | 否 | **`0.8689`** | BF16 仅 7 位尾数，`pos*1.0` 舍入误差 $> \pi/4$！ |
   | `16,384` | `16384.0` | **`1.2272`** | 否 | **`1.8850`** | 高频角度取模 $2\pi$ 后相位完全随机反转！ |
   | **`65,536`** | **`inf`（溢出！）** | **`nan`** | **是（全盘崩毁！）** | **`1.8913`** | **FP16 最大有限数仅 `65,504`，超过即变 `inf`！** |
   | **`131,072`** | **`inf`（溢出！）** | **`nan`** | **是（全盘崩毁！）** | **`1.9015`** | 只要序列超 64K，FP16 位置编码必炸无疑 |

   想想看：`cos` 的值域总共只有 `[-1, +1]`（跨度 2.0），而 BF16 在 16K 长度的误差竟然达到 **`1.885`**——相当于把旋转矩阵彻底变成了随机反相噪声！
3. **③ 诊断探针脚本**：
   ```python
   def audit_rope_precision(cos_cache: torch.Tensor, sin_cache: torch.Tensor, theta: float = 500000.0) -> None:
       T, half_d = cos_cache.shape
       inv_ref = 1.0 / (theta ** (torch.arange(0, half_d * 2, 2, dtype=torch.float64) / (half_d * 2)))
       ang_ref = torch.outer(torch.arange(T, dtype=torch.float64), inv_ref)
       err = (cos_cache.double() - torch.cos(ang_ref)).abs().max().item()
       assert torch.isfinite(cos_cache).all() and err < 1e-3, f"RoPE cache precision degraded: max_err={err:.4e}"
   ```
4. **④ 生产修复与门禁**：
   - 在 `LlamaRotaryEmbedding.forward` 中显式使用 **`with torch.amp.autocast(device_type=..., enabled=False):`** 强制在 **FP32（甚至超百万上下文下用 FP64 计算 `angles` 后再转 FP32）** 完成 `inv_freq`、`angles`、`cos`、`sin` 运算；
   - 若将 `cos/sin` 缓存为 buffer，务必声明 `persistent=False` 避免写入磁盘 Checkpoint，并在 `apply_rope` 中优先以 FP32 做旋转乘法再 `.to(x.dtype)` 转回 BF16（`transformers` 与 Meta `llama3` 均采用此铁律！）。

---

## 3. 工程实战与渐进式生产代码

### 3.1 渐进式实现路线：从逐头循环到融合 Batched RoPE + QK-Norm + YaRN

下面这份零下载、纯 PyTorch CPU 可直接运行的完整脚本，带你一口气走完工业级自注意力的三级进化：
1. **Stage 1 (`NaiveLoopMHA`)**：按教科书公式写 `for h in range(n_heads)` 逐头投影与计算，直观对照数学定义；
2. **Stage 2 (`ProductionRoPEAttention`)**：
   - 单次融合 `qkv_proj` + `(B, H, T, D)` 4D Batched GEMM；
   - 可选逐头 **QK-Norm**（`RMSNorm` 稳定深层训练）；
   - 支持 **FP32 强制精度的标准 RoPE 与 YaRN（NTK-by-parts + 温度缩放 `mscale`）** 动态频率构建，缓存标记 `persistent=False`；
   - 支持手动 Safe Causal SDPA（可导出权重供可解释性审计）与融合 `F.scaled_dot_product_attention(..., is_causal=True)` 双路径无缝切换；
3. **Stage 3（自动化验收与基准套件）**：内建零未来泄露校验、相对位置平移不变性检验、YaRN 频率分布验证，以及 `T = 64 / 256 / 512` 实测吞吐对比。

### 3.2 完整可运行渐进式生产代码（PyTorch CPU，零下载）

```python
from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_freqs(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """强制在 FP32 下预计算 (cos, sin) 旋转表，防止 64K+ 长上下文溢出与相位漂移。"""
    if seq_len <= 0 or head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"Invalid seq_len={seq_len} or head_dim={head_dim} (must be positive & even)")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(pos, inv_freq)  # (T, D/2), FP32
    return torch.cos(angles), torch.sin(angles)


def yarn_inv_freq(
    head_dim: int,
    base: float = 10000.0,
    scale: float = 4.0,
    orig_max_len: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """YaRN (ICLR 2024) NTK-by-parts 分段波长缩放 + 注意力温度修正系数 sqrt(1/t)。"""
    pos_freqs = base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    inv_freq_extrap = 1.0 / pos_freqs            # 高频维保持原样（外推）
    inv_freq_interp = 1.0 / (scale * pos_freqs)  # 低频维按 scale 降速（内插）
    rotations = orig_max_len / (2.0 * math.pi * pos_freqs)  # 原窗口内旋转圈数 r_i
    gamma = ((rotations - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0)
    inv_freq = inv_freq_interp * (1.0 - gamma) + inv_freq_extrap * gamma
    mscale = 0.1 * math.log(scale) + 1.0  # sqrt(1/t) 温度因子，直接乘进 cos/sin
    return inv_freq, mscale


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved 偶奇配对 (0::2, 1::2) 2D 正交旋转；内部升 FP32 计算防精度损失。"""
    orig_dtype = x.dtype
    T = x.size(-2)
    c = cos[:T].to(dtype=torch.float32, device=x.device)
    s = sin[:T].to(dtype=torch.float32, device=x.device)
    x_f = x.float()
    x_even, x_odd = x_f[..., 0::2], x_f[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


class RMSNorm(nn.Module):
    """用于 QK-Norm 的轻量逐头均方根归一化。"""
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


# ---------------------------------------------------------------------------
# Stage 1: 朴素逐头循环基线（直观对照公式，用于教学与性能对比基准）
# ---------------------------------------------------------------------------
class NaiveLoopMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.ModuleList([nn.Linear(d_model, self.head_dim, bias=False) for _ in range(n_heads)])
        self.wk = nn.ModuleList([nn.Linear(d_model, self.head_dim, bias=False) for _ in range(n_heads)])
        self.wv = nn.ModuleList([nn.Linear(d_model, self.head_dim, bias=False) for _ in range(n_heads)])
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        head_outs = []
        for h in range(self.n_heads):
            q = apply_rope(self.wq[h](x), cos, sin)
            k = apply_rope(self.wk[h](x), cos, sin)
            v = self.wv[h](x)  # V 绝不施加 RoPE！
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            head_outs.append(attn @ v)
        return self.wo(torch.cat(head_outs, dim=-1))


# ---------------------------------------------------------------------------
# Stage 2: 生产级融合 Batched RoPE + QK-Norm + YaRN 因果自注意力
# ---------------------------------------------------------------------------
class ProductionRoPEAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        use_qk_norm: bool = True,
        yarn_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # 始终以 FP32 预计算频率与角度；persistent=False 不污染 Checkpoint！
        if yarn_scale > 1.0:
            inv_freq, self.mscale = yarn_inv_freq(self.head_dim, base=rope_theta, scale=yarn_scale)
        else:
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            self.mscale = 1.0
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.register_buffer("cos", torch.cos(angles) * self.mscale, persistent=False)
        self.register_buffer("sin", torch.sin(angles) * self.mscale, persistent=False)

    def forward(self, x: torch.Tensor, use_sdpa: bool = True) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)

        # (B, T, H*D) -> (B, H, T, D) 一次性并行所有头的 Batched GEMM
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, self.cos, self.sin)
        k = apply_rope(k, self.cos, self.sin)

        if use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = attn @ v

        # 注意：transpose(1, 2) 产生非连续 stride，合并多头前必须 contiguous()
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


if __name__ == "__main__":
    torch.manual_seed(42)
    d_model, n_heads = 256, 8

    print("=== 1. Benchmark: NaiveLoopMHA vs BatchedManual vs BatchedSDPA (CPU) ===")
    for T in (64, 256, 512):
        x = torch.randn(2, T, d_model)
        cos_t, sin_t = precompute_rope_freqs(T, d_model // n_heads)
        m_naive = NaiveLoopMHA(d_model, n_heads).eval()
        m_prod = ProductionRoPEAttention(d_model, n_heads, max_seq_len=1024, use_qk_norm=True).eval()

        with torch.no_grad():
            _ = m_naive(x, cos_t, sin_t)
            _ = m_prod(x, use_sdpa=False)
            _ = m_prod(x, use_sdpa=True)

            iters = 10
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = m_naive(x, cos_t, sin_t)
            t_naive = (time.perf_counter() - t0) * 1000.0 / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = m_prod(x, use_sdpa=False)
            t_batched = (time.perf_counter() - t0) * 1000.0 / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = m_prod(x, use_sdpa=True)
            t_sdpa = (time.perf_counter() - t0) * 1000.0 / iters

            # 严格零未来泄露验证：篡改后半段输入，检查前半段输出最大变动
            x2 = x.clone()
            x2[:, T // 2 :, :] += 100.0
            y1, y2 = m_prod(x, use_sdpa=True), m_prod(x2, use_sdpa=True)
            leak = (y1[:, : T // 2, :] - y2[:, : T // 2, :]).abs().max().item()
            print(
                f"T={T:3d} | NaiveLoop={t_naive:5.2f} ms | BatchedManual={t_batched:5.2f} ms "
                f"({t_naive/t_batched:.2f}x) | BatchedSDPA={t_sdpa:5.2f} ms ({t_naive/t_sdpa:.2f}x) | leak={leak:.2e}"
            )

    print("\n=== 2. YaRN 4x Context Extension Frequency Check (head_dim=64) ===")
    inv_y, mscale = yarn_inv_freq(64, base=10000.0, scale=4.0)
    print(
        f"mscale={mscale:.4f} | high-freq[0]={inv_y[0]:.6f} (unchanged 1.0) | "
        f"low-freq[-1]={inv_y[-1]:.8f} (scaled toward 0.00002500)"
    )
```

### 3.3 实测性能基准与预期量化输出表

在普通笔记本 CPU（`B=2, d_model=256, n_heads=8, head_dim=32`，FP32）直接运行上述脚本的预期量化输出如下（在 GPU 上 Batched GEMM + FlashAttention SDPA 相对逐头循环的加速比更是高达 **`10× ~ 40×`**）：

| 序列长度 $T$ | `NaiveLoopMHA` (ms) | `BatchedManual` (ms) | `BatchedSDPA` (ms) | 相对 Naive 加速比 | 前半段未来泄露 (`leak`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `~3.11 ms` | `~1.23 ms` | `~1.01 ms` | **`3.09×`** | **`0.00e+00`** |
| `256` | `~6.09 ms` | `~2.16 ms` | `~1.95 ms` | **`3.11×`** | **`0.00e+00`** |
| `512` | `~8.40 ms` | `~6.65 ms` | `~4.42 ms` | **`1.90×`** | **`0.00e+00`** |

同时 YaRN `4×` 外推核验输出：`mscale = 1.1386`，最高频维度 `inv_freq[0] = 1.000000`（完全保持外推，局部语序零模糊），最低频维度 `inv_freq[-1] = 0.00003334`（平滑拉向 $10^{-4}/4 = 2.5\times 10^{-5}$ 完成内插）。

### 3.4 生产级自注意力与 RoPE 工程检查清单（Engineering Checklist）

- **RoPE 精度防线**：`inv_freq`、`pos`、`angles`、`cos/sin` 是否全程在 FP32 中计算（且在 `autocast` 下禁用自动降精度）？`apply_rope` 是否只在 `Q` 和 `K` 上调用、严格跳过 `V`？
- **Buffer 持久化与设备同步**：预计算 `cos/sin` 与因果掩码是否用 `self.register_buffer(..., persistent=False)` 注册（既自动跟随 `.to(device)` 迁移、又不把几百 MB 确定性三角函数表写进权重文件）？
- **动态位置偏移支持**：面向 KV-Cache 增量 Decode 或 Packed Sequences（多文档拼在同一条序列里）时，`apply_rope` 是否支持显式传入 `position_ids: (B, T)`，而不是写死 `cos[:T]` 从 `0` 开始切片？
- **Zero-Leakage & Layout CI 门禁**：是否对任意注意力改动强制运行未来扰动零泄露测试、偶奇 vs 前后半区布局校验、以及与 `F.scaled_dot_product_attention` 的数值一致性对齐？

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码解剖 × 顶会论文合流

### 4.1 多源知识融通与代际演进全景矩阵

| 标杆来源 | 核心模块与代码路径 | 必须吸收的架构取舍与跨代演进 |
| :--- | :--- | :--- |
| **`meta-llama/llama3`** | `llama/model.py` (`precompute_freqs_cis` / `apply_rotary_emb` / `Attention`) | 用 `torch.polar` + `torch.view_as_complex` 在 6 行代码内以复数乘法实现 Interleaved RoPE，清晰展现旋转的复分析本质；引入 GQA + `repeat_kv` 与 KV-Cache 切片 |
| **`huggingface/transformers`** | `models/llama/modeling_llama.py` (`LlamaRotaryEmbedding` / `rotate_half` / `apply_rotary_pos_emb`) | 采用 Half-Split 布局提升实数 SIMD 向量化友好度；显式用 `autocast(enabled=False)` 守卫 FP32 角度计算；统一封装 Default / Linear / Dynamic / YaRN / Llama3-Scaled 五种外推策略 |
| **`karpathy/nanoGPT`** | `model.py` (`CausalSelfAttention`) | 对比手写 `att.masked_fill(bias == 0, -inf)` 与 PyTorch 2.0 `F.scaled_dot_product_attention(..., is_causal=True)` 双路径；融合单矩阵 `c_attn = nn.Linear(n_embd, 3 * n_embd)` 减少 Kernel 启动开销 |
| **`karpathy/nanochat`** | `nanochat/gpt.py` (`CausalSelfAttention`) | 在极简教学代码里同步落地现代两大标配改造：**用 RoPE 彻底替代 GPT-2 `wpe`** + **对旋转后的 $Q, K$ 施加无参 `RMSNorm`（QK-Norm）** 稳住大步长训练 |
| **`stanford-cs336/assignment1-basics`** | `RotaryPositionalEmbedding` / `scaled_dot_product_attention` / `MultiHeadSelfAttention` | 刻意要求支持外部传入任意 `token_positions` 张量（直接兼容 Packed Sequence 与增量 Decode）、强制 `persistent=False` buffer、并考察手写无偏置 `W_Q/W_K/W_V/W_O` |
| **`rasbt/LLMs-from-scratch`** | 第 3 章 *Coding Attention Mechanisms* | 拆解四步梯度学习路径：无权重点积 $\to$ 单头可训练 QKV $\to$ 因果掩码与 Dropout $\to$ 并行多头 `view + transpose` + `register_buffer` 设备迁移避坑 |

---

### 4.2 标杆开源项目源码深度解剖（数据结构 + 核心代码逐行批注）

#### 1. `meta-llama/llama3` (`llama/model.py`)：复数视图实现 Interleaved RoPE

Meta 官方 Llama 3 的 RoPE 代码堪称 PyTorch 极简美学典范——它直接把相邻偶奇实数对视为复数平面上的 $z = x_{2i} + \mathrm{i} x_{2i+1}$，用复数乘法一次性完成全部 $d/2$ 组 2D 旋转：

```python
# 节选自 meta-llama/llama3/llama/model.py (逐行深度批注)
def precompute_freqs_cis(dim: int, end: int, theta: float = 500000.0) -> torch.Tensor:
    # 1. 强制在 FP32 计算几何递减角频率 theta_i = theta^(-2i/d)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)  # (T, D/2) 旋转角 m * theta_i
    # 2. torch.polar(abs=1, angle=freqs) 直接构造单位复数 cos(m*theta) + i*sin(m*theta) (complex64!)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(
    xq: torch.Tensor,  # (B, T, H_q, D)
    xk: torch.Tensor,  # (B, T, H_kv, D)
    freqs_cis: torch.Tensor,  # (T, D/2), complex64
) -> tuple[torch.Tensor, torch.Tensor]:
    # 3. 关键一步：reshape(..., -1, 2) 按相邻偶奇 (0::2, 1::2) 配对，升 FP32 后零拷贝视作复数!
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    # 4. 广播到 (1, T, 1, D/2) 与复数张量逐元素相乘：
    #    (a + bi)(c + di) = (ac - bd) + (ad + bc)i —— 精确等价于 2D 正交旋转!
    freqs_cis = freqs_cis.view(1, xq_.size(1), 1, xq_.size(-1))
    # 5. 视图转回实数 (..., D/2, 2) 并展平末两维回 (..., D)，再 cast 回原 BF16/FP16!
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
```

> **源码洞察**：注意 `xq.float()` 这一步不可省去——① `torch.view_as_complex` 在 PyTorch 中不支持 `bfloat16`/`float16`，② 正好顺带强迫旋转乘法在 **FP32（`complex64`）** 中完成，彻底杜绝了低精度舍入误差！

#### 2. `huggingface/transformers` (`modeling_llama.py`)：Half-Split 布局 + `autocast(enabled=False)` 守卫

HuggingFace 之所以放弃 `view_as_complex` 改用纯实数 Half-Split（`rotate_half`），是为了兼容不支持复数算子的导出后端（ONNX / TensorRT / 某些 NPU）并让全向量乘加更容易被编译器自动向量化：

```python
# 节选自 huggingface/transformers/src/transformers/models/llama/modeling_llama.py (精简批注版)
class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()
        # 支持 default / linear / dynamic / yarn / llama3 多种长上下文频率构造器
        inv_freq, self.attention_scaling = ROPE_INIT_FUNCTIONS[self.rope_type](config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)  # 绝不写入权重文件!

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        # position_ids: (B, T) —— 原生支持变长批次、Padding 左对齐、KV-Cache 任意起始偏移!
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        # 核弹级防坑守卫：强制关闭混合精度 autocast，死守 FP32 角度与三角函数计算!
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)  # (B, T, D/2)
            emb = torch.cat((freqs, freqs), dim=-1)  # 复制拼接成 (B, T, D) 匹配 Half-Split 广播!
            cos = emb.cos() * self.attention_scaling  # YaRN 的 sqrt(1/t) 零成本融进 cos/sin!
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将向量前半区 x1 与后半区 x2 交换并给 x2 取反：[-x2, x1]。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # cos/sin: (B, T, D) -> unsqueeze(1) 为 (B, 1, T, D) 广播至全部 H 个头
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    # 展开校验：前半区 = x1*cos - x2*sin，后半区 = x2*cos + x1*sin，与 2D 旋转完全同构！
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

#### 3. `karpathy/nanoGPT` & `karpathy/nanochat`：从经典 GPT-2 到现代 QK-Norm 进化

- **`nanoGPT` (`CausalSelfAttention`)**：展示了从手动 Mask 过渡到 FlashAttention 的无缝条件分支——在 `hasattr(F, 'scaled_dot_product_attention')` 时直接调用融合内核省去物化 `(B, H, T, T)` 矩阵；在回退路径中预先将下三角掩码注册为 `self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))` 避免每步动态分配内存；
- **`nanochat` (`nanochat/gpt.py`)**：在前瞻工程设计上果断删除绝对位置表 `wpe`，接入 RoPE 后紧接着在 `q, k = norm(q), norm(k)` 加上 **无额外可学习参数的纯 Functional RMSNorm QK-Norm**——两行代码既省掉了每层参数，又把大步长 Muon/AdamW 优化下的注意力熵坍缩压得服服帖帖！

---

### 4.3 核心奠基与前沿论文精要及本地复现桥梁

#### 论文一：Transformer 与缩放点积多头注意力奠基（Vaswani et al., NeurIPS 2017）
*《Attention Is All You Need》* (`arXiv:1706.03762`)
- **核心贡献**：彻底抛弃循环（RNN）与卷积（CNN），以 Scaled Dot-Product Attention + Multi-Head Attention + Sinusoidal PE 奠定整个大语言模型时代的算子基石，首次给出 $1/\sqrt{d_k}$ 方差归一化论证。
- **本地复现桥梁**：运行本节 `./labs/bugs.py`（`--mode bugs`），当 `head_dim = 256` 去掉 $1/\sqrt{d_k}$ 时，直接量化观测打分标准差暴涨至 `~16`、平均最大概率坍缩逼近 `1.0`、注意力熵骤降的完整退化曲线。

#### 论文二：旋转位置编码 RoPE 奠基（Su et al., arXiv 2021 / Neurocomputing 2024）
*《RoFormer: Enhanced Transformer with Rotary Position Embedding》* (`arXiv:2104.09864`)
- **核心贡献**：从复数内积出发，首次构造出仅通过正交旋转注入绝对位置、却在内积中自动涌现严格相对距离 $(m - n)$ 的位置编码方案；严格证明了模长守恒、线性注意力兼容性与阿贝尔分布求和远程衰减性质。
- **本地复现桥梁**：用本节 2.5 节的 `T=3, D=4` 数值脚本外加一段阿贝尔上界绘图代码，扫描相对距离 $\Delta \in [0, 512]$，实测绘制 $\frac{1}{d/2}\sum_{j=1}^{d/2} |\sum_{i=0}^{j-1} e^{\mathrm{i}\Delta\theta_i}|$ 随距离衰减的经典曲线，并对比 $\Theta = 10{,}000$ 与 $\Theta = 500{,}000$ 的衰减速率差异！

#### 论文三：YaRN 长上下文外推（Peng et al., ICLR 2024）
*《YaRN: Efficient Context Window Extension of Large Language Models》* (`arXiv:2309.00071`)
- **核心贡献**：通过波长与旋转圈数 $r_i = L/\lambda_i$ 剖析出 PI 毁高频、单纯外推毁低频的根本矛盾，提出 **NTK-by-parts 分段频率混合 + 注意力温度缩放 $\sqrt{1/t} = 0.1\ln(s) + 1$**，仅用原始预训练 `< 0.1%` 的数据量和极少算力即可将 Llama 2 的 `4K` 窗口无损扩展至 `64K` 与 `128K`。
- **本地复现桥梁**：用第 3.2 节的 `yarn_inv_freq` 函数，对比 PI、NTK-Aware（$\Theta' = \Theta \cdot s^{d/(d-2)}$）与 YaRN 在 `head_dim = 128, scale = 8` 时 64 个频率通道的数值分布曲线，直观看到高频零损伤与低频平滑过渡！

#### 论文四：QK-Norm 稳定超大规模注意力训练（Henry et al., EMNLP 2020; Dehghani et al., ICML 2023）
*《Query-Key Normalization for Transformers》* (`arXiv:2010.04245`) & *《Scaling Vision Transformers to 22 Billion Parameters》* (`arXiv:2302.05442`)
- **核心贡献**：揭示了随着模型规模与训练步数拉大，单靠 $1/\sqrt{d_k}$ 无法阻止 $Q, K$ 向量自身模长随梯度更新一路膨胀，最终导致注意力 Logits 突破阈值引发训练发散；提出在计算 $QK^\top$ 前对 $Q, K$ 施加 LayerNorm/RMSNorm（QK-Norm），将注意力熵稳稳锁在健康区间，现已成为 Gemma 2/3、Qwen 3、Llama 4 与 `nanochat` 稳定千卡大步长训练的标配组件。
- **本地复现桥梁**：在 `ProductionRoPEAttention` 中构造故意放大 `10×` 权重的极端初始化，分别开启/关闭 `use_qk_norm=True`，对比两者注意力 Logits 最大绝对值、Softmax 信息熵及反传梯度范数的天壤之别！

---

### 4.4 融通溯源速查与跨节点知识网

| 类型 | 来源 / 关联节点 | 核心衔接要点 | 深入入口 |
| :--- | :--- | :--- | :--- |
| 标杆官方源码 | `meta-llama/llama3` (`llama/model.py`) | `torch.polar` + `view_as_complex` Interleaved RoPE 复数原版实现 | [GitHub: meta-llama/llama3](https://github.com/meta-llama/llama3) |
| 标杆工业源码 | `huggingface/transformers` (`modeling_llama.py`) | Half-Split `rotate_half`、`autocast(enabled=False)` FP32 防护、YaRN 动态扩展 | [GitHub: huggingface/transformers](https://github.com/huggingface/transformers) |
| 公开课与教学仓 | `Stanford CS336` · `karpathy/nanoGPT` & `nanochat` | `persistent=False` 缓存、显式 `token_positions`、QK-Norm、融合 SDPA 路径 | [Stanford CS336](https://stanford-cs336.github.io/spring2025/) · [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) |
| 前置依赖 | 自动求导引擎与 BPE 分词器 | 反向传播梯度流如何穿越 Softmax/MatMul；输入 Token 序列来源 | [micrograd-autograd](/notes/00b-llm-from-scratch/micrograd-autograd/) · [bpe-tokenizer](/notes/00b-llm-from-scratch/bpe-tokenizer/) |
| 直接后继 | 现代 Transformer 与完整训练闭环 | 将本节 CausalSelfAttention 升级为 GQA + Pre-RMSNorm + SwiGLU 组装完整 LLM | [modern-transformer](/notes/00b-llm-from-scratch/modern-transformer/) · [mini-llm-train-gen](/notes/00b-llm-from-scratch/mini-llm-train-gen/) |
| Infra 跨阶段联动 | FlashAttention、KV-Cache、PagedAttention 与 Context Parallel | 用分块 SRAM 彻底消灭本节 $O(T^2)$ HBM 墙；推理 KV-Cache 旋转缓存策略与跨卡超长上下文并行 | [flash-attention](/notes/04-ai-infra-advanced/flash-attention/) · [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) · [paged-attention](/notes/03-ai-infra-basics/paged-attention/) · [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) |

---

## 5. 知识掌握清单
**L1 概念、几何直觉与物理账本**
- [ ] 能清晰讲出 $Q, K, V$ 的物理检索直觉，并手写缩放点积因果自注意力每一步的张量形状流转 `(B, T, d) -> (B, H, T, D) -> (B, H, T, T) -> (B, T, d)`
- [ ] 能定量计算长序列（如 `B=4, H=32, T=8192/32768`）下标准 Attention 中间矩阵 $S, P$ 造成的 $O(T^2)$ 显存爆炸账本，理解为何它是 FlashAttention 的直接动机
- [ ] 能解释为什么因果掩码必须在 Softmax **之前**填 $-\infty$（而非填 `0` 或在 Softmax 之后乘 `0`）
- [ ] 知道为什么 RoPE 只作用于 $Q$ 和 $K$ 而不作用于 $V$，且向量模长在任意序列位置下严格守恒

**L2 数学推导、长文外推与标杆源码**
- [ ] 能独立完成 $\operatorname{Var}(q \cdot k) = d_k$ 的方差守恒证明，并结合 Softmax 雅可比矩阵 $\partial p_i / \partial s_j = p_i(\delta_{ij} - p_j)$ 解释梯度饱和死亡机理
- [ ] 能用复数乘法推导 $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$，并手算完成 `T=3, D=4` 的完整 RoPE + Causal SDPA 数值推演
- [ ] 讲清 Interleaved `(0::2, 1::2)`（Meta Llama / CS336）与 Half-Split `(:d/2, d/2:)`（HuggingFace）的同构置换关系及权重互转 `permute` 原理
- [ ] 理解 RoPE 波长 $\lambda_i = 2\pi / \theta_i$ 与 PI / NTK-Aware（高基频 $\Theta$）/ YaRN（分段波长斜坡 + 温度缩放 $\sqrt{1/t}$）/ QK-Norm 的工程机理

**L3 生产系统排障与动手验收**
- [ ] 能定量解释为什么 FP16/BF16 计算 RoPE 旋转角会在 16K–64K+ 上下文引发相位乱码与 `NaN` 溢出，并写出 `autocast(enabled=False)` FP32 防护代码
- [ ] 知道为何多头输出合拼必须调用 `.transpose(1, 2).contiguous().view(B, T, C)` 以及 `register_buffer(..., persistent=False)` 的工程意义
- [ ] 完成 `./labs/exercise.py` 中的全部 4 个组件并通过 5/5 单元测试与 `--mode bugs` 故障注入演练

---

## 6. 红灯驱动动手 Kata 与进阶挑战
本节点实验室位于 `./labs/`，使用 **PyTorch CPU（Tier 0，零外部下载）**：

### 6.1 核心 TDD 红绿灯流程

1. **先看红灯**：运行 `python scripts/run-labs.py --node self-attention-rope --no-record`，确认 5 项单测初始处于 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，严格按以下函数与类签名实现核心模块：
   - `precompute_rope_freqs(seq_len: int, head_dim: int, theta: float = 10000.0, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]`：校验 `seq_len > 0`、`head_dim > 0` 且 `head_dim % 2 == 0`（非法抛 `ValueError`），返回形状均为 `(seq_len, head_dim // 2)` 的 `(cos, sin)` FP32 张量；
   - `apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor`：支持任意前导批维 `(..., seq_len, head_dim)`，采用偶奇配对 `(x[..., 0::2], x[..., 1::2])` 施加 2D 正交旋转并交错拼回原形状；
   - `scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True) -> tuple[torch.Tensor, torch.Tensor]`：计算 $QK^\top / \sqrt{D}$，当 `is_causal=True` 时对严格上三角 (`diagonal=1`) 置 `-inf`，经 `torch.softmax(..., dim=-1)` 乘以 `v`，返回 `(output, attn_weights)`；
   - `CausalSelfAttention(d_model: int, n_heads: int, max_seq_len: int = 256, use_rope: bool = True, rope_theta: float = 10000.0)`：初始化无偏置 Q/K/V/O 线性投影与 `persistent=False` RoPE 缓存，实现 `forward(x: (B, T, d_model)) -> (B, T, d_model)`。
3. **转绿验收**：运行 `python scripts/run-labs.py --node self-attention-rope`，验证 5/5 单测全绿。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node self-attention-rope --mode bugs --no-record`，亲眼对比“关闭因果掩码导致的未来信息严重泄露”与“`head_dim = 256` 忘除 $\sqrt{d_k}$ 引起的 Softmax 熵坍缩”。

### 6.2 必过边界条件矩阵（对照 `test_correctness.py`）

| 测试项与边界场景 | 验证输入与约束 | 必须满足的精确断言 | 常见踩坑 Bug |
| :--- | :--- | :--- | :--- |
| 奇数维度拦截与模长守恒 | `precompute_rope_freqs(16, 7)`；`x: (2, 3, 16, 12)` | 奇数维抛 `ValueError`；旋转前后 `norm(dim=-1)` 误差 `< 1e-5` | 旋转两行正负号写反导致矩阵不正交、模长畸变 |
| 相对位置平移不变性 | `m=9, n=4, delta=23`（比较 `(9,4)` 与 `(32,27)`） | 两处点积严格相等（5 位小数），不同距离 `(11,4)` 点积不同 | `angles` 用错广播维度或把 `cos`/`sin` 错切片 |
| 与官方 PyTorch SDPA 对齐 | `q,k,v: (2, 4, 10, 16), is_causal=True` | 与 `F.scaled_dot_product_attention` 误差 `< 1e-5`；上三角严格 `0.0`；行和恒为 `1.0` | 掩码 `diagonal=0` 把对角线自己也遮掉导致首行全 `-inf` 炸 `NaN` |
| 零未来泄露检验 | `x2[:, 7:, :] += 50.0` 篡改未来 Token | 前缀 `y1[:, :7, :]` 与 `y2[:, :7, :]` 绝对一致；`y[:, 7:, :]` 响应扰动 | 忘记传 `is_causal=True` 或错把掩码填 `0` |
| 端到端梯度健康流转 | `d_model=24, n_heads=3`, `loss = out.pow(2).mean()` | `x.grad` 及全部模块参数 `.grad` 均存在且 `isfinite().all()` | 原地修改张量破坏 Autograd 计算图 |

### 6.3 进阶 Stretch Challenges（面向中高级工程师）

1. **Challenge A（支持任意 `position_ids` 与 KV-Cache 增量 Decode）**：改造 `CausalSelfAttention.forward(x, past_kv=None, start_pos=0)`，让 Prefill（`T=16`）与逐 Token Decode（16 步每次喂 `T=1` + 缓存的历史 `K_rot, V`）的输出最大误差 `< 1e-5`（验证 RoPE 偏移切片与因果掩码在 `T_q=1, T_k>1` 时无需上三角掩码的细节！）。
2. **Challenge B（Meta Interleaved $\leftrightarrow$ HF Half-Split 权重无损互转验证器）**：编写单元测试，创建一个 Meta 布局的 `CausalSelfAttention` 与一个 HuggingFace `rotate_half` 布局的模块，实现 `permute_meta_to_hf` 转换 `W_q, W_k` 权重，断言两者在随机 `T=32` 序列上的输出差异 `< 1e-5`。
3. **Challenge C（64K 精度悬崖与 QK-Norm 抗爆炸实验）**：分别在 FP16、BF16 与 FP32 下运行 `pos = 65536` 的 RoPE 误差探针，并在 `10×` 放大权重初始化下对比开启/关闭 `RMSNorm` QK-Norm 的注意力熵与梯度范数。

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **【L1 因果掩码基础】为什么做因果掩码时必须在 Softmax 之前把严格上三角位置置为 $-\infty$，而不是置为 `0`？如果把掩码挪到 Softmax 之后把上三角乘以 `0` 又会出什么问题？**

<details>
<summary>参考思路与关键要点</summary>

- **Softmax 前置为 `0`**：$e^0 = 1 > 0$，未来词依然会分走不可忽视的注意力权重（当历史打分为负时，未来词权重甚至反超历史词），导致训练期严重偷看未来（Loss 虚假极低、自回归推理输出乱码）。置为 $-\infty$ 后 $e^{-\infty} = 0$，未来权重精确归零，同时剩余历史位置的概率分布自动正确归一化为 `1`。
- **Softmax 后再把上三角乘 `0`**：① 历史位置在 Softmax 阶段已经被未来位置瓜分了分母 $\sum_l e^{s_l}$，清零未来权重后每行权重和严格小于 `1`，破坏尺度守恒；② 剩余历史词的权重相对大小虽不变，但整体缩放因子 $\frac{1}{\sum_{l \le i} e^{s_l} + \sum_{l > i} e^{s_l}}$ 依然包含未来词打分信息，**仍然存在隐式未来信息泄露**！

</details>

2. **【L1 RoPE 物理意义】如果某人把 RoPE 同时应用到了 $Q$、$K$ 和 $V$ 三个张量上会发生什么？为什么 RoPE 的频率谱 $\theta_i = \Theta^{-2i/d}$ 要横跨多个数量级，而不是所有维度用同一个转速？**

<details>
<summary>参考思路与关键要点</summary>

- **为何绝不能旋转 $V$**：RoPE 的数学精髓在于内积中 $(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k$ 将绝对位置抵消为相对距离差。但 $V$ 用于**线性加权求和** $\sum_n \alpha_{m, n} V_n$，没有配对的 $R_m^\top$ 来抵消！若把各位置的 $V_n$ 按绝对位置 $n$ 旋转后再相加，相同语义特征会指向杂乱无章的角度甚至相互抵消，彻底破坏语义聚合与平移不变性（注：仅在理论上如果把输出再逆旋转 $R_m^\top$ 可抵消，但既多算一遍无谓旋转又让后续 $W_O$ 丧失直接特征对齐意义，工业界绝不旋转 $V$）。
- **为何要多尺度几何频率谱**：全用高频（$\theta \approx 1$）则每间隔 $2\pi \approx 6.28$ 个词就转回原地产生周期混叠，分不清距离 1 和距离 7；全用低频（$\theta \approx 10^{-4}$）则相邻 5 个词角度差几乎为 0，丧失近距语序辨识力。几何频率谱就像**秒针、分针与时针**：高频负责精细刻画近距语法，低频负责无混叠编码长程跨度并支撑远程衰减与 YaRN 外推。

</details>

3. **【L2 数学推导】请严格证明为何点积注意力要除以 $\sqrt{d_k}$，并结合 Softmax 的雅可比矩阵 $\frac{\partial p_i}{\partial s_j}$ 说明不缩放为何会导致深层网络“训不动”。**

<details>
<summary>参考思路与关键要点</summary>

- **方差守恒证明**：设 $q_r, k_r$ 独立同分布且均值 $0$、方差 $1$，则点积 $s = \sum_{r=1}^{d_k} q_r k_r$ 满足 $\mathbb{E}[s] = 0$，且 $\operatorname{Var}(s) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = d_k$。将 $s$ 除以 $\sqrt{d_k}$ 后，方差恒为 $\frac{d_k}{(\sqrt{d_k})^2} = 1$，与头维度 $d_k$ 无关。
- **梯度消失证明**：Softmax 雅可比元素为 $\frac{\partial p_i}{\partial \tilde{s}_j} = p_i(\delta_{ij} - p_j)$。若不除 $\sqrt{d_k}$，当 $d_k = 128 \sim 256$ 时打分标准差高达 $11.3 \sim 16$，经指数函数放大后最大项概率 $p_{i^*} \to 1$、其余 $p_j \to 0$。代入雅可比公式得 $p_i(1 - p_i) \to 0$ 且 $-p_i p_j \to 0$，整个雅可比矩阵趋近全零，反向传播梯度在 Softmax 处彻底消失！

</details>

4. **【L2 硬件与显存账本】在 `B=4, H=32, D=128`（BF16）配置下，如果把训练序列长度 $T$ 从 `1024` 拉长 8 倍到 `8192`，本节手写标准自注意力单层中间矩阵 `scores` 和 `attn` 的显存和算力各暴涨多少倍、具体占多少 GB？这直接引出了 AI Infra 的哪两项王牌技术？**

<details>
<summary>参考思路与关键要点</summary>

- **定量计算**：标准自注意力必须物化 `scores` 和 `attn` 两张 `(B, H, T, T)` 矩阵，长度放大 $8\times$ 后，**显存和算力双双暴涨 $8^2 = \mathbf{64\times}$**！
  - `T = 1024` 单层 `S + P`（BF16 = 2B）：$2 \times 4 \times 32 \times 1024^2 \times 2\text{ B} = \mathbf{0.54\text{ GB}}$；
  - `T = 8192` 单层 `S + P`：$0.54 \times 64 = \mathbf{34.36\text{ GB}}$（单层直接打爆 24GB RTX 4090，32 层高达 `1.10 TB`！）。
- **引出的两大王牌技术**：
  1. **FlashAttention（[flash-attention](/notes/04-ai-infra-advanced/flash-attention/)）**：通过分块 SRAM Tiling + Online Softmax + 反向重算，永不将 $T \times T$ 矩阵落盘到 HBM，把额外显存从 $O(T^2)$ 压回 **$O(T)$**；
  2. **KV-Cache + GQA + PagedAttention（[kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) / [paged-attention](/notes/03-ai-infra-basics/paged-attention/)）**：推理 Decode 期缓存历史 KV 避免重复计算，并用分组头共享与虚拟分页把长上下文并发吞吐推向极限。

</details>

5. **【L3 静默 Bug 诊断】把 Meta 官方 Llama 3 权重直接拷进 HuggingFace 格式的推理引擎后，程序既不报 Shape 错也不出 `NaN`，但模型输出在 20 个 Token 后开始逻辑崩溃、PPL 暴涨。请定位根因、解释为何 `pos=0` 时激活却完全一致，并给出精确权重修复公式。**

<details>
<summary>参考思路与关键要点</summary>

- **根因**：Meta 官方使用 **Interleaved 偶奇配对 `(0::2, 1::2)`**，而 HuggingFace 使用 **Half-Split 前后半区配对 `(:D/2, D/2:)`**。两者在数学上相差一个维度置换矩阵 $P$，直接拷贝 `W_q` / `W_k` 会导致旋转时配错坐标对，旋转后向量余弦相似度跌至 `~0.58`。
- **为何 `pos = 0` 完全一致**：位置 `0` 的旋转角 $0 \cdot \theta_i \equiv 0$，旋转矩阵退化为单位阵 $R_0 = I$（$\cos 0 = 1, \sin 0 = 0$），无论哪种布局输出都等于原向量，所以 `pos = 0` Diff 为 `0`，极具隐蔽性！必须检查 `pos >= 1`（如 `pos = 15`）的 `q_rot` 余弦相似度。
- **修复公式**：仅对每层的 `W_q` 与 `W_k` 输出行执行交错重排（**绝不动 `W_v` 和 `W_o`**）：
  `w.view(n_heads, head_dim // 2, 2, -1).transpose(1, 2).reshape_as(w)`。

</details>

6. **【L3 长文精度悬崖排查】一个支持 128K 上下文的 Llama 3 架构模型，在本地 `8K` 内测一切正常，但上线一旦接收超过 `65,536` Token 的长文档就瞬间全屏吐出 `NaN`（或者切到 BF16 后在 `32K` 就开始答非所问）。请从 IEEE-754 浮点格式底层给出完整归因与修复方案。**

<details>
<summary>参考思路与关键要点</summary>

- **FP16 `NaN` 归因**：IEEE-754 FP16 指数位仅 5 bit，最大有限正数仅为 **`65,504`**。若在 FP16 下计算 `pos = torch.arange(seq_len)` 或 `angles = pos * inv_freq`，当 `pos >= 65,536` 时直接上溢为 `inf`，接着求 $\cos(\infty), \sin(\infty)$ 直接产生 **`NaN`** 击穿整个前向计算！
- **BF16 答非所问归因**：BF16 虽然指数范围大不溢出，但尾数仅有 **7 bit**（精度仅 ~2 位有效十进制数字）。在 `pos = 16,384` 时相邻可表示数间距（ULP）高达 `128`，导致高频维 $m \cdot 1.0 \pmod{2\pi}$ 舍入误差远超 $\pi$，`cos` 误差实测高达 **`1.885`**（旋转相位彻底随机化）。
- **生产修复**：在 `RotaryEmbedding.forward` 中显式包裹 `with torch.amp.autocast(device_type=..., enabled=False):`，强制在 **FP32（超长上下文可用 FP64 算 `angles`）** 中计算 `inv_freq`、`pos`、`angles`、`cos`、`sin` 以及 `apply_rope` 乘法，旋转完毕后再 `.to(x.dtype)` 转回 BF16/FP16。

</details>

7. **【Staff 级系统设计 · 3 轮连环深挖追问链】假设你需要把公司已有的 `4K` 预训练窗口（$\Theta = 10{,}000$）的 8B RoPE 大模型，以最低算力成本无损扩展并部署成一个高吞吐 `128K` 长上下文生产推理服务（外推倍率 $s = 32\times$）。请依次接住面试官的 3 轮深挖追问：**

<details>
<summary>第 1 轮追问：算法层你会选 Position Interpolation (PI)、NTK-Aware 还是 YaRN？请结合波长与注意力熵说明原理，并给出最小成本的继续预训练（CPT）数据配方。</summary>

- **首选方案：YaRN（NTK-by-parts + 注意力温度缩放）结合高基频分阶段 CPT**：
  - **为何淘汰纯 PI**：$32\times$ 全维度线性降频会把高频维度（$\lambda_0 \approx 6.28$）直接拉糊成 $\lambda'_0 \approx 201$，模型连相邻 5 个词的精细语序都分不清，4K 短文基准掉点惨重；
  - **为何 YaRN 优于纯 NTK-Aware**：NTK 虽保护了最高频，但中低频边界仍有一段区域出现小幅 OOD 外推且未修正长序列下的注意力熵增。YaRN 按旋转圈数 $r_i = L / \lambda_i$ 在 $[\beta_{\text{slow}}=1, \beta_{\text{fast}}=32]$ 间做分段斜坡混合——**高频完全外推保短文精度，低频完全内插消 OOD 相位，中频平滑过渡**；同时叠加温度因子 $\sqrt{1/t} = 0.1\ln(32) + 1 \approx \mathbf{1.347}$（直接乘入 `cos/sin` 零算子开销），收紧 128K 长序列下过于平坦的 Softmax 分布！
  - **分阶段 CPT 配方**：采用课程学习 `4K -> 32K -> 128K`（各 2B–5B 优质长文档/代码仓库/合成多跳长文 QA，同时混入 30% 原高质量短文数据防灾难性遗忘），总 Token 不足原预训练的 `0.5%` 即可在 128K NIAH 达到近 100% 召回。

</details>

<details>
<summary>第 2 轮追问：部署 128K 推理引擎（如 vLLM / SGLang）时，KV-Cache 应该存【施加 RoPE 之后的 $K_{\text{rot}}$】还是【施加 RoPE 之前的原始 $K$】？这个架构决定对 Prefix Caching、滑窗驱逐与 DeepSeek MLA 分别有什么深远影响？</summary>

- **常规生产默认选【缓存旋转后的 $K_{\text{rot}}$】（Post-RoPE KV-Cache）**：
  - **优势**：Decode 每步只需对当前新生成的 **1 个** $q_t$ 和 $k_t$ 执行 $O(D)$ 的 RoPE 旋转并追加写入 Paged KV Block；随后 FlashDecoding 直接读取连续的 $K_{\text{rot}}$ 块做点积，**零额外算力开销**！
  - **Prefix Caching 兼容性**：只要多请求共享从位置 `0` 开始的相同前缀，相同 Token 在相同绝对位置 $n$ 对应的 $K_{\text{rot}}[n]$ 100% 比特一致，天然兼容 RadixAttention / Paged Prefix Cache！
- **什么时候必须缓存【旋转前的 $K_{\text{raw}}$】（Pre-RoPE KV-Cache）？**
  - **① 非前缀位置复用 / 滑窗驱逐重排（如 StreamingLLM / Attention Sink / RAG 文档动态拼接 CacheBlend）**：假设你想复用一段曾经算在位置 `[5000..6000]` 的 RAG 文档 KV，现在要把它拼到新请求的位置 `[1000..2000]`。如果缓存的是 $K_{\text{rot}}(5000)$，直接复用会导致位置差错位 4000 格！若缓存 $K_{\text{raw}}$（或利用正交群性质给 $K_{\text{rot}}$ 补乘一个相对偏移旋转 $R_{-4000}$！），即可实现**任意位置可搬迁的 KV 复用**！
  - **② DeepSeek MLA（Multi-Head Latent Attention）**：MLA 把全部头的 KV 压缩成一个极窄的潜在向量 $c_t^{KV}$ 存进 KV-Cache，但线性矩阵吸收 $W_Q^\top W_{UK}$ 不能跨越非线性的位置旋转 $R_n$！因此 DeepSeek 独创了 **Decoupled RoPE（解耦 RoPE）**——内容通道走低秩吸收不加 RoPE，另外单拎出一小段专用共享位置头 $k_t^R$ 施加 Post-RoPE 存入 Cache，一举兼得极低显存与精确位置编码！

</details>

<details>
<summary>第 3 轮追问：在 128K 长度下训练与 Serving 同时面临哪三座大山（显存/算力/数值稳定）？请给出端到端 Infra 落地方案。</summary>

- **① 显存与单卡极限（$O(T^2)$ 墙 $\to$ 线性与跨卡切分）**：
  - 单层标准 Attention 在 `128K` 下物化 `S, P` 需 `8.8 TB` 显存，必须全链路启用 **FlashAttention-2/3**（HBM 显存降为 $O(T)$）；
  - 训练期单卡仍装不下 128K 激活，需叠加 **Context Parallelism（Ring Attention / Ulysses Sequence Parallel）** 沿序列维把 128K 切分到 8 卡集群并行计算，且注意**切分后的每张卡必须拿自己的全局真实 `position_ids` 算 RoPE**，绝不能每张卡都从 `0` 开始算！
- **② 数值稳定性（防 64K+ 悬崖与熵坍缩）**：
  - 全部 RoPE 角度与 `cos/sin` 在 `autocast(enabled=False)` 下强制 FP32/FP64 预计算，绝不踩 FP16 `65504` 溢出雷区；
  - 若从头设计 128K 基座，在注意力层加入 **QK-Norm** 抑制长程训练中的 Logits 尖刺，并对极长推理结合 **Chunked Prefill**（如每 4K Token 分块预填充，详见 [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/)）避免 128K 单次 Prefill 独占 GPU 数十秒饿死在线 Decode 请求；
- **③ Serving 延迟与显存压榨**：
  - Decode 阶段用 **FlashDecoding (Split-K)** 解决 $T_q = 1, T_{kv} = 128\text{K}$ 时 SM 闲置问题，并叠加 **FP8 KV-Cache 量化 + GQA/MLA** 将单条 128K 请求的 KV 显存再砍 `2×–8×`。

</details>
