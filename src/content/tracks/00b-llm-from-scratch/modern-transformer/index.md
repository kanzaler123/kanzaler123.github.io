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

> **章节定位**：2017 年原论文《Attention Is All You Need》与 2019 年 GPT-2 只是现代大语言模型的起点。到了今天，无论是 Llama 3、Qwen 2.5、Mistral、Gemma 2，还是 DeepSeek 的稠密骨干与 Karpathy 最新一代 `nanochat`，几乎全部收敛到同一套**现代 Decoder-Only 标准件**：**Pre-Norm 残差高速路 + FP32 内部归约 RMSNorm + RoPE + GQA（分组查询注意力）+ SwiGLU 门控前馈 + 无偏置线性层 + $\frac{1}{\sqrt{2L}}$ 残差分支缩放初始化**。本节从梯度动力学、HBM 带宽屋顶线、Tensor Core 硬件对齐与显存/FLOPs 第一性原理账本出发，彻底打通每一处架构演进背后的系统权衡，并亲手拼装出工业级可验算、可排障的现代 Transformer LM。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 生活类比：32 层“思考流水线大楼”的四项硬核精装

如果把一个大语言模型比作一座 32 层（甚至 80 层、128 层）的“思考流水线大楼”，每个词元（Token）的隐藏向量就像一位带着工作日志的工程师，乘电梯从 1 楼一路上到 32 楼。在每一层楼里，所有 Token 只干两件事：**先“开圆桌会”跨位置交换上下文情报（Attention），再回各自工位“独立调用私有知识库做推理变换”（FFN）**。现代 LLM 对这栋 2017 年建成的老大楼做了 4 项决定生死的硬核精装：

1. **Pre-Norm 残差高速路 = 安检门装在会议室门口，而不是装在电梯井里**：
   每一层都不是推翻重写旧向量，而是往“残差主干道”上做增量修补：$x \leftarrow x + \text{Sublayer}(\text{Norm}(x))$。老架构（Post-Norm）把归一化安检门直接横卡在电梯井里（$\text{Norm}(x + \text{Sublayer}(x))$），楼层一旦超过 24 层，反向传播的梯度信号从 32 楼往下传时，每过一层都要被安检门反复扭曲缩放，传到 1 楼要么碎成渣（梯度消失）要么瞬间爆表（梯度爆炸）。现代 **Pre-Norm** 把安检门挪进了会议室门口，电梯井主干道变成纯粹的加法直通高速路——反向传播梯度一脚油门直达 1 楼，百层网络照样丝滑收敛！
2. **RMSNorm = 砍掉多余“算平均数”的极速稳压器**：
   传统 LayerNorm 在进会议室前要先统计全队身高平均值 $\mu$、每人减去平均值、再算标准差 $\sigma$，一趟数据来回读写 HBM 显存，带宽压力极大。RMSNorm 的发现极具物理直觉：维持神经网络稳定的核心是**把向量的整体能量长度（均方根 RMS）拉回 1**，至于是否把均值平移回 0，几乎不影响精度！去掉均值计算和偏置项 $\beta$ 后，访存与归约开销同步骤降。
3. **GQA（分组查询注意力）= 4 个或 8 个研究员共用 1 套巨型资料柜**：
   模型生成长文本时，每层都要把历史所有词元的 Key/Value 存进显存（即 KV-Cache）。如果 32 个查询头（Query Head）每人配 1 套独立资料柜（传统 MHA），单条 8K 上下文请求就要吃掉数 GiB 显存，高并发推理直接 OOM。**GQA** 让每 4 个或 8 个查询头组成一个小组，共享同一份 K/V 资料柜——**KV-Cache 显存与解码显存带宽瞬间砍掉 4~8 倍，模型智商却几乎零损失**。
4. **SwiGLU = 带“智能液压阀门”的双通道工位**：
   传统 MLP 是一条单行道 $W_2(\text{ReLU}(W_1 x))$，信息只能“全放”或“全掐死”。**SwiGLU** 在工位里并行拉出两条支路：一条算候选内容特征 $W_3 x$（Up 投影），另一条经过平滑门控 $\text{SiLU}(W_1 x)$（Gate 投影）实时计算“每个特征维度应该放行多少比例”，两路逐元素相乘后再经 $W_2$（Down 投影）写回残差流。哪怕总参数量与老 MLP 严格持平，这种按输入动态开关通道的乘法交互让每参数的知识密度大幅跃升。

### 0.2 极简可跑玩具：20 行代码直观感受 MHA vs GQA 参数与布局

把下面这段零下载、纯 PyTorch CPU 极简玩具跑一遍，直观对比普通 MHA 与现代 GQA 的 K/V 参数量差距，以及按组展开后的张量形状变化：

```python
import torch

d_model, n_heads, n_kv_heads = 512, 8, 2  # 每 4 个 Query 头共享 1 个 KV 头 (G=4)
head_dim = d_model // n_heads             # 64

# 1. 传统 MHA: K 和 V 投影各自需要 8 个头
mha_kv_params = 2 * d_model * (n_heads * head_dim)
# 2. 现代 GQA: K 和 V 投影各自只需要 2 个头 -> 推理期 KV-Cache 同步缩水 4 倍！
gqa_kv_params = 2 * d_model * (n_kv_heads * head_dim)

# 3. 演示 GQA 中把 (B, n_kv_heads, T, D) 展开对齐到 n_heads（连续分组布局）
k = torch.randn(1, n_kv_heads, 10, head_dim)
group_size = n_heads // n_kv_heads
k_copy = k.repeat_interleave(group_size, dim=1)               # 拷贝式展开: (1, 8, 10, 64)
k_view = k.unsqueeze(2).expand(1, n_kv_heads, group_size, 10, head_dim)  # 零拷贝 5D 视图！

print(f"MHA K/V params={mha_kv_params:,} | GQA K/V params={gqa_kv_params:,} ({mha_kv_params // gqa_kv_params}x smaller)")
print(f"repeat_interleave shape={tuple(k_copy.shape)}, bytes={k_copy.numel() * k_copy.element_size():,}")
print(f"5D zero-copy view shape={tuple(k_view.shape)}, storage_bytes={k_view.untyped_storage().nbytes():,} (same as k!)")
```

### 0.3 本节只需先记住 3 个零门槛术语

- **Pre-Norm 残差流（Residual Stream）**：把归一化放在每个子层的输入入口（$x + f(\text{RMSNorm}(x))$），保持主干道为纯净线性相加，为深层网络提供恒等梯度直通高速路。
- **RMSNorm & SwiGLU**：现代 LLM 的默认归一化层（仅按均方根缩放、不减均值、内部强制 FP32 归约）与门控前馈网络（无偏置三矩阵双支路逐元素相乘）。
- **GQA（Grouped-Query Attention）**：将 $H_q$ 个查询头划分为 $H_{kv}$ 个连续小组，组内 $G = H_q / H_{kv}$ 个 Query 头共享同一组 Key/Value 头，在几乎无损精度的前提下将 KV-Cache 显存与 Decode 访存带宽压缩 $G$ 倍。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程与数学真相（Reality） | 若信以为真会踩什么坑？ |
| :--- | :--- | :--- |
| **误区 1**：“Attention 是 Transformer 里最吃参数量和算力的绝对主角，FFN 只是个配角。” | 在现代 **GQA + SwiGLU** 架构中（如 Llama-3-8B），单个 Transformer Block 内 **SwiGLU FFN 占 80.77% 的参数量**，Attention 仅占 **19.23%**！即便在 $T = 4096$ 的中长序列上，线性投影 GEMM（其中 FFN 占大头）仍贡献了 **>85%** 的总前向 FLOPs，Attention 直到超长上下文（$T \ge 32\text{K}$）才在算力上反超。 | 做模型压缩、MoE 稀疏化或算子优化时死盯 Attention 权重剪枝，却忽视了占八成参数与算力的 FFN，导致投入产出比极低。 |
| **误区 2**：“RMSNorm 只是把 LayerNorm 的减均值省掉了，几个加减法算力微乎其微，换不换无所谓。” | 归一化层不是 Compute-Bound（算力受限），而是典型的 **Memory-Bound（HBM 带宽受限）** 算子（算术强度 $< 1\text{ FLOP/Byte}$）！LayerNorm 需要维护均值与方差双统计量及 $\gamma, \beta$ 两组可学习参数；RMSNorm 省去均值归约与 $\beta$ 读写，单算子可提速 **7%–64%**，且在 Triton/CUDA 融合核中大幅降低寄存器压力。同时切记：在 BF16/FP16 下若不转 FP32 做平方和归约，会直接触发精度塌陷或 `NaN`。 | 在 BF16 混合精度下直接对输入写 `x.pow(2).mean()` 而不做 `.float()` 升精度，训练几百步后梯度突然 NaN 崩溃却查不到原因。 |
| **误区 3**：“GQA 实现时用 `repeat` 还是 `repeat_interleave` 只要形状都是 `(B, H_q, T, D)` 就一样；并且 `repeat_interleave` 和 `expand` 没区别。” | 双重致命误解！① `k.repeat(1, G, 1, 1)` 产出交错布局 `[K0, K1, K0, K1]`，而工业界所有预训练权重与 FlashAttention 内核统一约定连续分组 `[K0, K0, K1, K1]`，混用会让加载好的 Llama/Qwen 权重瞬间胡言乱语；② `repeat_interleave` 会**真实分配并拷贝 $G$ 倍显存**，在长上下文直接 OOM，生产实现必须采用 5D 零拷贝广播视图或原生 `enable_gqa=True` 内核！ | 自己复现 Llama 推理框架时，加载官方权重后 PPL 飙升到 1000+，或在 32K 上下文 Decode 阶段被一份莫名其妙的 4× 临时 KV 拷贝打爆显存。 |

---

## 1. 为什么必须解决它？（第一性原理、物理账本与全景架构）

2019 年 GPT-2 确立了 Decoder-Only 自回归范式，但如果你把 GPT-2 原封不动放大到 70B 参数、80 层深度、128K 上下文并推上 H100 推理集群，会在**训练稳定性、HBM 带宽墙、每参数知识密度、KV-Cache 显存容量与大词表参数占比**五个维度同时撞墙。现代 Transformer 标准件的每一项演进，本质上都是在解这五本硬核物理账本：

### 1.1 五大物理账本与代际架构演进动因

1. **账本一：深层梯度流账本（Post-Norm vs Pre-Norm + $\frac{1}{\sqrt{2L}}$ 缩放）**
   - **Post-Norm 的梯度死穴**：原论文写成 $x_{l+1} = \text{Norm}(x_l + F_l(x_l))$。Xiong et al. (ICML 2020) 严格证明：在随机初始化下，Post-Norm 顶层（靠近输出）的期望梯度范数是 $O(1)$，而每往浅层回传一层，残差和的方差约为子层与主干之和（$\approx 2\sigma^2$），归一化层的雅可比矩阵会把梯度缩小 $\approx 1/\sqrt{2}$；经过 $L$ 层连乘后，顶层与底层的梯度量级差异巨大且在无 Warmup 时极易震荡发散。
   - **Pre-Norm 的直通高速路与副作用**：切换为 $x_{l+1} = x_l + F_l(\text{Norm}(x_l))$ 后，残差主干的雅可比矩阵含有一个干净的单位矩阵 $I$，无论模型堆到 32 层还是 128 层，梯度都可以沿恒等通道无损直达第 1 层！但新的物理账单随之出现：每层执行 2 次残差相加（Attention 一次、FFN 一次），经过 $L$ 层共累加 $2L$ 次，如果不控制子层输出投影的初始化尺度，残差流方差会在第 $L$ 层线性膨胀到 $O(2L)$。这就直接催生了两个必备补丁：**① 对 `o_proj` 和 FFN 的 `w2` 施加 $\frac{1}{\sqrt{2L}}$ 初始化缩放；② 在所有 $L$ 层之后、进 `lm_head` 之前强制补上一层 Final RMSNorm**。

2. **账本二：HBM 内存带宽账本（LayerNorm vs RMSNorm）**
   - 在现代 GPU（如 H100 SXM：BF16 算力 `989 TFLOPS`，HBM3 带宽 `3.35 TB/s`，屋顶线拐点算术强度 $\approx 295\text{ FLOPs/Byte}$）上，矩阵乘可以吃满 Tensor Core，但归一化层对每个元素只做约 $5\sim 7$ 次浮点运算却要读写至少 4 Bytes（BF16 读 2B + 写 2B），算术强度低至 $\approx 1.5\text{ FLOPs/Byte}$——**超过 99% 的时间全耗在等 HBM 搬运数据上**。
   - **RMSNorm** 砍掉均值计算与 $\beta$ 偏置参数后，无需在片上共享内存/寄存器中同时维护一阶矩和二阶矩，参数访存减半，且配合单趟归约融合内核（Fused Triton/CUDA Kernel）可在不损失任何下游指标的前提下稳定削减端到端训练与小批量推理延迟。

3. **账本三：每参数知识密度与硬件对齐账本（ReLU/GELU MLP vs SwiGLU $\frac{8}{3}d$）**
   - 在经典 Transformer Block 中，Attention 参数为 $4d^2$，双矩阵 `4d` MLP 参数为 $8d^2$——FFN 承载了模型绝大部分事实性知识与非线性推理容量。
   - Shazeer (2020) 证明，将普通两矩阵 MLP 替换为三矩阵双支路门控的 **SwiGLU**，并将隐藏维度从 $4d$ 收缩至 $\frac{8}{3}d \approx 2.67d$ 以严格守恒总参数量（$3d \cdot \frac{8}{3}d = 8d^2$）与总 FLOPs，在完全相同的计算预算下，预训练困惑度（PPL）与下游评测全线碾压 ReLU/GELU。
   - 进一步地，现代架构把 $d_{\text{ff}}$ 向上对齐到 `256` 的倍数，确保在 Tensor Core 16×16 MMA 指令、128B 缓存行与 `TP=8` 张量并行切分下完全无尾块填充浪费；而 **Llama-3** 更进一步引入 `ffn_dim_multiplier = 1.3`，将 GQA 省下的注意力参数预算重新回灌到 FFN 中（如 8B 模型中 $d_{\text{ff}} = 14336 = 3.5d$），把“知识仓库”撑得更大！

4. **账本四：Decode 阶段 KV-Cache 显存墙账本（MHA vs GQA）**
   - 自回归推理的 Decode 阶段每生成 1 个 Token，必须把该请求过去所有历史 Token 的 K 和 V 矩阵从 HBM 完整读取一遍。以 **BF16（2 Bytes）** 核算单条 8,192-token 请求的 KV-Cache 体积：
     - **Llama-3-8B**（$L=32, d_{\text{head}}=128$）：若用传统 32 头 MHA，单 Token 需 $2 \times 32 \times 32 \times 128 \times 2 = 512\text{ KiB}$，8K 上下文单请求吃掉 **`4.00 GiB`**；改用 4:1 GQA（$H_{kv}=8$）后，单 Token 骤降至 **`128 KiB`**，8K 上下文仅需 **`1.00 GiB`**（并发上限直接翻 4 倍！）。
     - **Llama-3-70B**（$L=80, H_q=64, d_{\text{head}}=128$）：若用传统 64 头 MHA，单 Token 需 **`2.5 MiB`**，一条 8K 请求狂吃 **`20.0 GiB`**，在单张 80GB H100 上装完 140GB 权重（即便 4 卡 TP 每卡剩 ~45GB）连 Batch=8 都直接 OOM；改用 8:1 GQA（$H_{kv}=8$）后，单 Token 压至 **`320 KiB`**，8K 请求仅需 **`2.50 GiB`**，线上并发吞吐起飞一个数量级！

5. **账本五：大词表时代的权重共享账本（Weight Tying vs Untying）**
   - 随着多语言与代码效率需求提升，现代词表从 GPT-2 的 `50,257` 暴涨到 Llama-3 的 `128,256`、Qwen2.5 的 `151,936`。
   - 对 **0.5B–3B 小模型**（例如 Qwen2.5-0.5B，$V=151{,}936, d=896$），单份词嵌入矩阵 $V \times d \approx 136\text{M}$ 就占了全模型的 **27%**！如果不做 Weight Tying，输入输出两份词表合计吞掉一半以上的参数预算，因此小模型几乎清一色绑定 `lm_head.weight = tok_emb.weight`。
   - 对 **8B–70B+ 大模型**（如 Llama-3-8B，单份词表 `525.3M` 仅占全模型 `6.54%`），解绑（Untied）既能释放输入语义空间与输出预测空间的几何各向异性约束（避免“高频词和近义词在输入输出端互相拉扯”），又能消除流水线并行（Pipeline Parallelism）中 Stage 0 与 Stage $P-1$ 之间额外的梯度同步通信瓶颈。

### 1.2 现代 Decoder-Only Transformer 全景数据流与张量维度图

```mermaid
flowchart TD
    IN["Token IDs<br/>shape: (B, T), int64"] --> EMB["Token Embedding Lookup<br/>E: (V, d_model), 0 FLOPs"]
    EMB --> X_IN["残差主干流 x_0<br/>shape: (B, T, d_model)"]
    X_IN --> LOOP["堆叠 L 个 Pre-Norm TransformerBlock"]

    subgraph BLK["单个现代 Pre-Norm Transformer Block (重复 L 次)"]
        direction TB
        RES0["残差主干输入 x<br/>shape: (B, T, d_model)"] --> N1["RMSNorm 1 (内部 FP32 归约)<br/>weight: (d_model,)"]
        N1 --> QKV["无偏置线性投影 (bias=False)<br/>W_Q: (d, H_q*D) | W_K,W_V: (d, H_kv*D)"]
        QKV --> ROPE["RoPE 2D 旋转位置编码<br/>仅作用于 Q 与 K (不作用于 V)"]
        ROPE --> GQA["GQA 因果注意力 (G = H_q / H_kv)<br/>5D Zero-Copy Expand / SDPA enable_gqa=True"]
        GQA --> OPROJ["输出投影 W_O: (H_q*D, d)<br/>初始化 std = 0.02 / sqrt(2*L)"]
        OPROJ --> ADD1["残差相加 (+)"]
        RES0 --> ADD1

        ADD1 --> N2["RMSNorm 2 (内部 FP32 归约)<br/>weight: (d_model,)"]
        N2 --> GATE["Gate 投影 W_1 (w_gate)<br/>shape: (d, d_ff), bias=False"]
        N2 --> UP["Up 投影 W_3 (w_up)<br/>shape: (d, d_ff), bias=False"]
        GATE --> SILU["SiLU 激活: u * sigmoid(u)"]
        SILU --> MUL["逐元素门控相乘 (⊙)"]
        UP --> MUL
        MUL --> DOWN["Down 投影 W_2 (w_down)<br/>shape: (d_ff, d), init std = 0.02 / sqrt(2*L)"]
        DOWN --> ADD2["残差相加 (+)"]
        ADD1 --> ADD2
    end

    LOOP --> BLK
    BLK --> NF["Final RMSNorm (必备!)<br/>抑制 L 层累加后的残差方差膨胀"]
    NF --> HEAD["LM Head: Linear(d_model, V, bias=False)<br/>小模型 Tied (共享 E 内存) / 大模型 Untied"]
    HEAD --> LOGITS["Next-Token Logits<br/>shape: (B, T, V)"]
```

---

## 2. 核心原理深挖

### 2.1 Pre-Norm 残差流方差动力学与 $\frac{1}{\sqrt{2L}}$ 输出投影初始化缩放

#### 2.1.1 反向传播梯度高速路的严格雅可比对比

将 $L$ 层 **Pre-Norm** 块沿深度递归展开：

$$
x_{l+1} = x_l + F_l\!\big(\text{Norm}_l(x_l)\big) \implies x_L = x_0 + \sum_{l=0}^{L-1} F_l\!\big(\text{Norm}_l(x_l)\big)
$$

（注：此处把每个 Block 拆成 Attention 子层和 FFN 子层，共有 $2L$ 个子层；为了符号紧凑先记每块总更新为 $F_l$）。由链式法则，损失函数 $\mathcal{L}$ 对任意浅层 $x_k$ 的梯度为：

$$
\frac{\partial \mathcal{L}}{\partial x_k} = \frac{\partial \mathcal{L}}{\partial x_L} \left( I + \sum_{l=k}^{L-1} \frac{\partial F_l(\text{Norm}_l(x_l))}{\partial x_k} \right)
$$

括号里的单位矩阵 $I$ 构成了**永不衰减的恒等梯度直通通道**——无论网络加深到 64 层还是 128 层，顶层梯度 $\frac{\partial \mathcal{L}}{\partial x_L}$ 都会以系数 `1.0` 直接投递给浅层 $x_k$，不会被连乘衰减掉。

反观传统 **Post-Norm**（$x_{l+1} = \text{Norm}_l(x_l + F_l(x_l))$），其反向传播雅可比是 $L-k$ 个非线性归一化雅可比矩阵的**连乘积**：

$$
\frac{\partial \mathcal{L}}{\partial x_k} = \frac{\partial \mathcal{L}}{\partial x_L} \prod_{l=k}^{L-1} \left( J_{\text{Norm}_l}\!\big(x_l + F_l(x_l)\big) \cdot \big(I + J_{F_l}(x_l)\big) \right)
$$

在初始化阶段，$x_l$ 与 $F_l(x_l)$ 近似独立且均具有方差 $O(1)$，相加后方差膨胀为 $2$，因此 $J_{\text{Norm}_l}$ 的特征值量级约为 $1/\sqrt{2}$。如果子层残差权重 $J_{F_l}$ 不够大，每经过一层归一化都会把直通信号压缩，导致深层与浅层梯度范数出现显著失配（在我们的 `./labs/bugs.py` 16 层故障注入演练中即可直观看到 Post-Norm 最后一层与第 0 层的梯度范数比急剧拉大）。

#### 2.1.2 前向残差方差膨胀与 $\frac{1}{\sqrt{2L}}$ 缩放的精确推导

然而 Pre-Norm 并非零代价的午餐。假设输入嵌入 $x_0$ 逐维方差为 $\sigma_0^2$，且每个残差支路（Attention 或 FFN，共 $2L$ 个支路）在初始化时相互近似零均值、近似不相关，单支路输出方差为 $\sigma_{\text{sub}}^2$。则前向传播到第 $L$ 层末（进入 Final RMSNorm 前），残差流的方差呈**线性增长**：

$$
\text{Var}(x_L) \approx \text{Var}(x_0) + \sum_{m=1}^{2L} \text{Var}(\Delta x_m) = \sigma_0^2 + 2L \cdot \sigma_{\text{sub}}^2
$$

若每个支路都按普通标准差初始化使 $\sigma_{\text{sub}}^2 \approx \sigma_0^2$，那么在 32 层模型末端，残差流方差暴涨 $65\times$（标准差暴涨 $\approx 8\times$）；到了 80 层模型末端，标准差暴涨 $\approx 12.7\times$！这会导致两个严重后果：
1. 越靠后的层，主干残差 $x_l$ 的幅值远大于新分支 $\Delta x_l$，使得浅层与深层对残差流的相对贡献极度失衡（深层退化成近似恒等映射，即所谓 **Depth Representation Collapse**）；
2. 若缺乏 **Final RMSNorm**，幅值膨胀数倍的 $x_L$ 直接乘以 `lm_head` 会产出极大 Logits，第一步交叉熵 Loss 就飙高且 Softmax 梯度饱和。

**GPT-2 / `nanoGPT` / 现代工程标准解法**：将所有直接写入残差流的**输出投影矩阵**（即每层的 `attn.o_proj` 与 `ffn.w2` / `down_proj`）的初始化标准差统一除以 $\sqrt{2L}$：

$$
\text{std}(W_O) = \text{std}(W_2) = \frac{\sigma_{\text{base}}}{\sqrt{2L}} \qquad (\text{典型 } \sigma_{\text{base}} = 0.02)
$$

于是每个残差支路的输出方差缩小为 $\sigma_{\text{sub}}^2 / (2L)$，累加 $2L$ 次后的总方差为：

$$
\text{Var}(x_L) \approx \sigma_0^2 + 2L \cdot \frac{\sigma_{\text{sub}}^2}{2L} = \sigma_0^2 + \sigma_{\text{sub}}^2 = O(1)
$$

**残差流幅值彻底与网络深度 $L$ 解耦！** 我们在第 3 节实测一个 16 层现代模型：加了 $1/\sqrt{2L}$ 缩放后，16 层末端残差流 RMS 仅从 `0.0200` 温和增长到 `0.0223`（`1.11×`）；而去掉该缩放后，末端 RMS 暴涨到 `0.0951`（`4.90×`）！

> **前沿演进提示（2024–2025 超深模型补丁）**：在超大规模/超长上下文训练中（如 Gemma-2、OLMo-2、Qwen3），Pre-Norm 仍可能在训练中后期出现“注意力 Logits 爆炸（Attention Entropy Collapse）”或“残差幅值缓慢漂移”。工业界为此补充了两项轻量补丁：① **QK-Norm**（在 RoPE 之前对每个头的 $Q, K$ 分别施加 RMSNorm，把点积上界锁死）；② **Peri-LN / Post-Sublayer Norm**（如 Gemma-2 在每个子层输出进入残差相加前再加一个 RMSNorm，兼得 Pre-Norm 的稳定与 Post-Norm 的深层表达力）。

---

### 2.2 RMSNorm：去掉均值中心化的几何本质、HBM 访存账本与 FP32 数值铁律

#### 2.2.1 数学定义、正齐次不变性与反向梯度几何

对比传统 LayerNorm 与 RMSNorm 对单个 Token 隐藏向量 $x \in \mathbb{R}^d$ 的变换：

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta, \qquad \mu = \frac{1}{d}\sum_{i=1}^d x_i,\; \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2
$$

$$
\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}, \qquad \text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma
$$

**几何本质**：
- 令 $\hat{x} = \frac{x}{\text{RMS}(x)}$，当 $\epsilon \to 0$ 时，$\|\hat{x}\|_2 = \sqrt{d}$。也就是说，RMSNorm 把任意非零向量 $x$ 沿着原点射线**精确投影到半径为 $\sqrt{d}$ 的超球面上**，再用逐通道缩放向量 $\gamma$ 做各向异性拉伸。
- 对任意正标量 $c > 0$（忽略极小 $\epsilon$），有严格**正齐次缩放不变性**：

  $$
  \text{RMSNorm}(c \cdot x) = \frac{c x}{\sqrt{\frac{1}{d}\sum_i c^2 x_i^2}} \odot \gamma = \frac{c x}{c \cdot \text{RMS}(x)} \odot \gamma = \text{RMSNorm}(x)
  $$

- **反向传播雅可比推导**：设上游梯度为 $g = \frac{\partial \mathcal{L}}{\partial y} \in \mathbb{R}^d$，记 $u = g \odot \gamma$，对 $x$ 求导可得一个极其优雅的闭式解：

  $$
  \frac{\partial \mathcal{L}}{\partial x} = \frac{1}{\text{RMS}(x)} \left( u - \frac{\langle u, \hat{x} \rangle}{d} \hat{x} \right)
  $$

  注意括号内的项正是把加权上游梯度 $u$ **投影到超球面在 $\hat{x}$ 处的切空间上**（减去沿径向 $\hat{x}$ 的分量）！这就是为什么即便去掉了均值中心化，RMSNorm 依然自带强梯度稳定机制——任何试图把激活值整体放大的径向梯度都会被自动滤除！

#### 2.2.2 HBM 访存账本：为什么 RMSNorm 在真实 GPU 上更快？

对于形状为 `(N, d)` 的激活张量（$N = B \cdot T$），在非融合的朴素实现与融合内核下对比两种归一化：

| 对比维度 | LayerNorm（含 $\gamma, \beta$） | RMSNorm（仅 $\gamma$） | 工程收益解析 |
| :--- | :--- | :--- | :--- |
| **统计量归约次数** | 2 次归约（先 $\mu$ 再 $\sigma^2$，或 Welford 维护双累加器） | **1 次归约**（仅求 $\sum x_i^2$） | 单趟读取即可算出归一化系数，减少 Warp/Block 同步屏障 |
| **可学习参数量 / 访存** | $2d$（读 $\gamma$ 与 $\beta$） | **$d$（仅读 $\gamma$）** | 消除 $\beta$ 读/写及对应反向 `dbeta` 跨 Block 归约 |
| **前向保存供反向的统计量** | 需缓存 $\mu$ 与 $r = 1/\sqrt{\sigma^2+\epsilon}$（每 Token 8 Bytes） | **仅缓存 `inv_rms`**（每 Token 4 Bytes） | 激活状态缓存减半 |
| **实测单算子加速** | `1.00×`（基准） | **`1.07×–1.64×`**（Zhang & Sennrich 2019） | 在小 Batch Decode 与内存受限场景收益最显著 |

#### 2.2.3 FP32 内部归约铁律（为什么 BF16 绝不能直接算平方和？）

在现代混合精度训练中，模型激活多为 `torch.bfloat16`（1 符号位 + 8 指数位 + **仅 7 位尾数**，机器精度 $\epsilon_{\text{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$）或 `torch.float16`（最大值仅 `65,504`）：
1. **FP16 溢出灾难**：若激活中出现少量离群特征值（如 $|x_i| \approx 300$，这在大模型中极常见），$x_i^2 = 90{,}000 > 65{,}504$，直接溢出为 `+inf`，`rsqrt(+inf) = 0`，随后与无穷大相乘瞬间产出全盘 `NaN`！
2. **BF16 累加吞噬精度灾难**：当 $d = 4096$ 或 $8192$ 做平方和累加时，前面已经累加到例如 `4096.0`，BF16 在 `4096` 附近的相邻可表示浮点数间隔高达 $4096 \times 2^{-7} = \mathbf{32.0}$！此时后面每个 $x_i^2 \approx 1.0$ 加进去都会被直接四舍五入吞掉（Swamping），导致算出的 RMS 严重失真！

因此，`meta-llama/llama3`、`stanford-cs336` 与 `huggingface/transformers` 全部强制执行同一条铁律：
```python
x_fp32 = x.float()
inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
out = (x_fp32 * inv_rms).to(x.dtype) * self.weight
```
先升 `float32` 做平方、均值、加 `eps`、`rsqrt` 与缩放，最后再转回 `x.dtype` 乘以可学习权重 `weight`！

---

### 2.3 SwiGLU 门控前馈网络、$\frac{8}{3}d$ 参数守恒与 Tensor Core 256 对齐

#### 2.3.1 三矩阵双支路门控公式与表达力剖析

给定输入 $x \in \mathbb{R}^{B \times T \times d}$，SwiGLU 定义三个无偏置线性投影矩阵：$W_1 \in \mathbb{R}^{d \times d_{\text{ff}}}$（常称 `w1` / `gate_proj`）、$W_3 \in \mathbb{R}^{d \times d_{\text{ff}}}$（常称 `w3` / `up_proj`）、$W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$（常称 `w2` / `down_proj`）：

$$
\text{SiLU}(u) = u \cdot \sigma(u) = \frac{u}{1 + e^{-u}}, \qquad \text{SwiGLU}(x) = \Big(\text{SiLU}(x W_1) \odot (x W_3)\Big) W_2
$$

为什么 SwiGLU 在同等参数量下能系统性战胜 ReLU / GELU？
1. **双线性乘法交互（Multiplicative Gating）**：把 SwiGLU 展开来看，每个隐藏神经元 $j$ 的激活是 $\sigma(\langle w_{1,j}, x\rangle) \cdot \langle w_{1,j}, x\rangle \cdot \langle w_{3,j}, x\rangle$。普通 MLP 只能通过单一超平面 $\langle w_j, x\rangle$ 切分空间，而 SwiGLU 引入了两个独立方向的内积乘积，相当于自带**上下文条件路由阀门**——$W_1$ 决定“当前语义语境下哪些知识槽应该开启”，$W_3$ 决定“开启后写入什么值”。
2. **平滑非单调导数与无死神经元**：SiLU 的导数 $\text{SiLU}'(u) = \sigma(u)\big(1 + u(1 - \sigma(u))\big)$ 在全实数域光滑连续，不存在 ReLU 在 $u < 0$ 区间恒为 0 引发的“神经元永久死亡”问题，同时在轻微负区允许微小负梯度通过，提供隐式正则化。

#### 2.3.2 参数守恒 $\frac{8}{3}d$ 推导与 Llama-3 的精确 `multiple_of = 256` 对齐公式

对比经典两矩阵 MLP 与三矩阵 SwiGLU 的总参数量（忽略偏置）：
- 经典 MLP（隐藏维 $4d$）：$\text{Params}_{\text{MLP}} = d \cdot 4d + 4d \cdot d = 8d^2$；
- SwiGLU（隐藏维 $d_{\text{ff}}$）：$\text{Params}_{\text{SwiGLU}} = 3 \cdot d \cdot d_{\text{ff}}$。

令两者参数量严格相等：

$$
3 d \cdot d_{\text{ff}} = 8 d^2 \implies d_{\text{ff}} = \frac{8}{3} d \approx 2.6667 d
$$

但在真实 GPU 集群上，$d_{\text{ff}}$ 绝不能随便取一个奇数或非对齐整数（比如 $d=4096$ 时 $\lfloor \frac{8}{3} \times 4096 \rfloor = 10922$），因为：
1. **NVIDIA Tensor Core MMA 指令**（BF16/FP16 的 `mma.sync.m16n8k16`、FP8 的 `wgmma.m64nNk32`）要求矩阵维度至少是 `16`/`64` 的倍数，否则触发慢速路径或尾块填充浪费算力；
2. **张量并行（TP=8）均匀切分**：在 8 卡单机内把 $d_{\text{ff}}$ 按列切到 8 张卡上，每卡分到 $d_{\text{ff}} / 8$ 列；如果 $d_{\text{ff}}$ 是 `256` 的倍数，那么切分到 8 卡后每卡仍是 `32` 的倍数，完美对齐 Warp 大小（32 线程）与 128B L2 缓存行！

这就是 `meta-llama/llama3` 源码中那条著名的硬件对齐公式：

$$
d_{\text{ff}} = M \cdot \left\lceil \frac{\left\lfloor \text{ffn\_dim\_multiplier} \cdot \left\lfloor \frac{2}{3} \cdot 4d \right\rfloor \right\rfloor}{M} \right\rceil
$$

以 **Llama-3-8B**（$d = 4096, M = 256, \text{ffn\_dim\_multiplier} = 1.3$）代入验算：
1. 基础 $4d = 16384$，乘 $\frac{2}{3}$ 下取整得 $\lfloor 16384 \times 2 / 3 \rfloor = 10922$；
2. 乘以扩展倍率 $1.3$（用以把 GQA 省下的注意力参数重新分配给 FFN 知识库）：$\lfloor 10922 \times 1.3 \rfloor = 14198$；
3. 向上对齐到 `256` 的倍数：$256 \times \lceil 14198 / 256 \rceil = 256 \times 56 = \mathbf{14{,}336}$！

> **生产算子融合技巧（Horizontal W13 Fusion）**：注意 `w1(x)` 与 `w3(x)` 拥有**完全相同的输入激活张量 `x`**！在 vLLM、SGLang、Megatron-LM 与 TorchTitan 中，生产代码不会连续发射两个独立的 GEMM（读两次 `x`），而是把权重预先在输出维拼接成单个大矩阵 $W_{13} = [W_1;\; W_3] \in \mathbb{R}^{d \times 2 d_{\text{ff}}}$：
> 1. 一次大 GEMM 算出 `gate_up = x @ W_13`（只读 1 次 `x`，算术强度翻倍、减少一次 Kernel Launch）；
> 2. 一个融合逐元素 Kernel (`silu_and_mul`) 直接从 `gate_up` 的前半与后半算出 `SiLU(gate) * up`；
> 3. 再做 `out = h @ W_2`。

---

### 2.4 MHA → GQA → MQA 统一谱系与 Zero-Copy Broadcast View 技巧

#### 2.4.1 统一数学表达与 Decode 阶段的算术强度跃迁

设查询头数 $H_q$、键值头数 $H_{kv}$（满足 $H_{kv} \mid H_q$），每组共享同一套 KV 的查询头数量为 $G = H_q / H_{kv}$，单头维度 $D = d_{\text{model}} / H_q$。第 $g$ 组内第 $r$ 个查询头（索引 $h = g \cdot G + r,\; g \in \{0,\dots,H_{kv}-1\},\; r \in \{0,\dots,G-1\}$）的输出为：

$$
\text{head}_{g \cdot G + r} = \text{Softmax}\!\left(\frac{\text{RoPE}(q_{g \cdot G + r})\,\text{RoPE}(k_g)^\top}{\sqrt{D}} + M_{\text{causal}}\right) v_g
$$

| 注意力形态 | 键值头数 $H_{kv}$ | 单层 K/V 投影参数 | 推理 KV-Cache 体积 | Batch=1 Decode 注意力算术强度 | 代表模型 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MHA（多头）** | $H_q$ | $2 d^2$ | $1\times$（最大） | $\approx 1\text{ FLOP/Byte}$ | GPT-2、Llama 1、Llama 2 7B |
| **GQA（分组查询）** | $1 < H_{kv} < H_q$ | $\frac{2}{G} d^2$ | $\frac{1}{G}\times$（典型 `4×–8×` 压缩） | **$\approx G\text{ FLOPs/Byte}$** | Llama 3 (4:1 / 8:1)、Qwen 2.5、Mistral |
| **MQA（多查询）** | $1$ | $\frac{2}{H_q} d^2$ | $\frac{1}{H_q}\times$（极致省显存） | $\approx H_q\text{ FLOPs/Byte}$ | PaLM、StarCoder、Falcon |
| **MLA（多头潜注意力）** | 低秩压缩潜向量 $d_c$ | 潜投影 $W^{DKV}$ | $\approx \frac{d_c + d_R}{2 H_q D}\times$（**`>15×`** 压缩） | 吸收矩阵后极高 | DeepSeek-V2 / V3 / R1 |

**极容易被忽略的底层硬件红利（为什么 GQA 连 Batch=1 也能加速 Decode？）**：
在自回归 Decode 生成单个 Token 时，MHA 每从 HBM 读入 1 份历史 $K_g, V_g$（占 $2 \cdot T \cdot D \cdot 2\text{ Bytes}$），只能服务 **1 个**查询向量 $q_h$（做 $2 \cdot 2 T D$ 次乘加 FLOPs），算术强度仅为 $\frac{4 T D}{4 T D} = 1\text{ FLOP/Byte}$，GPU 99.7% 的算力都在空等 HBM！换成 $G$-way GQA 后，同样从 HBM 读入 **1 份** $K_g, V_g$ 到片上 SRAM，可以同时复用给组内 **$G$ 个**查询向量做点积，算术强度直接提升 **$G$ 倍**——不仅显存容量省了 $G$ 倍，单请求 Decode 延迟也同步大幅下降！

#### 2.4.2 张量布局生死线：`repeat` vs `repeat_interleave` vs Zero-Copy 5D Broadcast View

假设 $H_{kv} = 2$（头 `[K0, K1]`），$H_q = 4$（组大小 $G = 2$）。对比三种把 `k: (B, H_kv, T, D)` 对齐到 `q: (B, H_q, T, D)` 的写法：

| 写法 | 展开后头序列布局 | 是否额外分配 HBM 显存？ | 工程评级与适用场景 |
| :--- | :--- | :---: | :--- |
| **`k.repeat(1, G, 1, 1)`** | `[K0, K1, K0, K1]`（**交错错乱!**） | 是（拷贝 $G\times$） | **致命 Bug！** 违背工业界连续分组约定，加载预训练权重必崩 |
| **`k.repeat_interleave(G, dim=1)`** | `[K0, K0, K1, K1]`（正确） | 是（拷贝 $G\times$，新 `data_ptr`） | 教学清晰、适合小模型单测（与 `./labs/exercise.py` 兼容），**生产长上下文慎用** |
| **5D 零拷贝视图 `q.view(B, H_kv, G, T, D)` + `k.unsqueeze(2)`** | `[K0, K0, K1, K1]`（正确） | **否（`0 Bytes` 新分配！`stride=0` 广播）** | **纯 PyTorch 生产推荐**：数学严格等价（误差 `0.00e+00`），避免 KV 显存膨胀 |
| **`F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)`** | 原生内核按 `h // G` 索引（正确） | **否（`0 Bytes` 且免物化 $T\times T$ 注意力矩阵）** | **PyTorch 2.5+ / FlashAttention 终极形态**：零拷贝 + $O(T)$ 显存 |

细看 **5D 零拷贝广播（Zero-Copy 5D Broadcast）** 的底层步长魔法：
- `k` 形状为 `(B, H_kv, T, D)`，执行 `k5 = k.unsqueeze(2)` 变成 `(B, H_kv, 1, T, D)`，底层内存指针 `data_ptr()` 完全不变，新增维度大小为 `1`（步长为 `0`）。
- 同时把 `q` 零拷贝重塑为 `q5 = q.view(B, H_kv, G, T, D)`——由于第 1 维连续排布为 `[Q0, Q1, Q2, Q3]`，按 `(H_kv=2, G=2)` 折叠后恰好自动分组为 `[[Q0, Q1], [Q2, Q3]]`！
- 此时 `torch.matmul(q5, k5.transpose(-2, -1))` 通过 PyTorch 原生广播机制自动让第 `g` 组的 `G` 个查询头共享 `k5[:, g, 0, :, :]`，**全程不分配 1 字节的 KV 拷贝缓冲**！（注意：如果你写成 `k.unsqueeze(2).expand(..., G, ...).reshape(B, H_q, T, D)`，`.reshape()` 跨非连续的广播维时会被迫触发一次隐式 `.contiguous()` 深拷贝！而停留在 5D 直接做 `matmul` 才是真正的零拷贝！）

---

### 2.5 参数量、激活显存与 $6ND$ 训练 FLOPs 第一性原理推导

#### 2.5.1 精确参数量公式

对于一个无偏置的现代 Decoder-Only Transformer（词表 $V$、层数 $L$、隐维 $d$、查询头 $H_q$、键值头 $H_{kv}$、头维 $D = d / H_q$、SwiGLU 隐藏维 $d_{\text{ff}}$）：

1. **单层 Attention 参数**：

   $$
   N_{\text{attn}} = \underbrace{d (H_q D)}_{W_Q} + \underbrace{d (H_{kv} D)}_{W_K} + \underbrace{d (H_{kv} D)}_{W_V} + \underbrace{(H_q D) d}_{W_O} = 2 d^2 \left(1 + \frac{H_{kv}}{H_q}\right)
   $$

   当 MHA ($H_{kv}=H_q$) 时为 $4d^2$；当 4:1 GQA 时为 $2.5d^2$；当 8:1 GQA 时为 $2.25d^2$。
2. **单层 SwiGLU FFN 参数**：

   $$
   N_{\text{ffn}} = 3 d \cdot d_{\text{ff}}
   $$

3. **单层 RMSNorm 参数**：$N_{\text{norm}} = 2d$。
4. **全模型总参数量**：

   $$
   N_{\text{total}} = \underbrace{V d}_{\text{tok\_emb}} + L \cdot \big(N_{\text{attn}} + N_{\text{ffn}} + 2d\big) + \underbrace{d}_{\text{norm\_f}} + \underbrace{(1 - \mathbb{I}_{\text{tied}}) \cdot V d}_{\text{lm\_head}}
   $$

#### 2.5.2 从单次矩阵乘 $2MKN$ 推出著名的 $6ND$ 训练公式

任何一次矩阵乘法 $A_{(M, K)} \times B_{(K, N)}$，输出矩阵有 $MN$ 个元素，每个元素需要 $K$ 次乘法与 $K$ 次加法（即 $K$ 次 FMA 乘累加 = $2K$ FLOPs），因此精确计算量为 **$2 M K N\text{ FLOPs}$**。

对于一批包含 $B \cdot T$ 个 Token 的输入：
- **所有线性投影（前向）**：权重矩阵 $W$ 有 $K \cdot N$ 个参数，每个 Token 乘一次 $W$ 恰好消耗 $2 K N$ FLOPs！把所有 $L$ 层投影和 `lm_head` 加起来（注意 `tok_emb` 是查表操作，消耗 **0 FLOPs**），总线性投影前向 FLOPs 为：

  $$
  \text{FLOPs}_{\text{proj}}^{\text{fwd}} = 2 \cdot (B T) \cdot N_{\text{linear}} \approx 2 N_{\text{non-emb}} \cdot (B T)
  $$

- **注意力点积 $QK^\top$ 与加权求和 $AV$（前向）**：对每层 $H_q$ 个头，$(T, D) \times (D, T)$ 耗 $2 H_q T^2 D = 2 T^2 d$ FLOPs，$AV$ 再耗 $2 T^2 d$ FLOPs，单层合计 **$4 B T^2 d$ FLOPs**（若采用因果 FlashAttention 跳过上三角零块，则减半为 **$2 B T^2 d$ FLOPs**）。
- **反向传播为何严格是前向的 $2\times$？** 对任意线性层 $Y = X W$，反向传播给定上游梯度 $\frac{\partial \mathcal{L}}{\partial Y}$ 必须算**两场**等规模矩阵乘：
  1. 传给上一层的激活梯度：$\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$（$2 M K N$ FLOPs）；
  2. 更新本层权重的参数梯度：$\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}$（$2 M K N$ FLOPs）。
- **合并前向 + 反向（$1 + 2 = 3\times$ 前向）**：当序列长度 $T$ 远小于 $d$ 的数倍（短/中上下文）时，总训练计算量收敛到 LLM Scaling Laws 最著名的黄金公式（设总训练 Token 数 $D_{\text{tok}}$）：

$$
C_{\text{train}} \approx 3 \times 2 N D_{\text{tok}} = \mathbf{6 N D_{\text{tok}}\;\text{FLOPs}}
$$

> 若显存吃紧开启**激活重计算（Activation Checkpointing / Gradient Checkpointing）**，反向传播时需要重跑一遍前向，训练总计算量变为 $(1 + 1 + 2) \times 2 N D_{\text{tok}} = \mathbf{8 N D_{\text{tok}}}$（算力增加 33%，换取激活显存从 $O(L)$ 暴降至 $O(\sqrt{L})$ 或 $O(1)$）。

---

### 2.6 Weight Tying（权重共享）的内存别名机制与梯度累加原理

在 PyTorch 中，实现权重共享仅需一行指针重定向：

```python
self.lm_head.weight = self.tok_emb.weight  # 两者指向同一块 Tensor 对象与底层 Storage！
```

这背后发生了两件深刻的事：
1. **底层显存零冗余**：`tok_emb.weight.data_ptr() == lm_head.weight.data_ptr()`，且 `model.parameters()` 会自动按 `id(param)` 去重，参数总量精确减少 $V \times d$，AdamW 的一阶/二阶动量显存同步减少 $16 \cdot V \cdot d$ Bytes！
2. **双端梯度自动叠加**：在计算图中，同一个叶节点张量 $E$ 同时作为图起点（Embedding 查表）与图终点（LM Head 线性投影）的输入。Autograd 反向传播会自动把两路梯度相加：

$$
\frac{\partial \mathcal{L}}{\partial E} = \underbrace{\frac{\partial \mathcal{L}}{\partial E_{\text{in}}}}_{\text{稀疏更新：仅命中当前 Batch 出现的 Token 行}} + \underbrace{\frac{\partial \mathcal{L}}{\partial W_{\text{lm}}}}_{\text{稠密更新：Cross-Entropy Softmax 推拉全词表 } V \text{ 行}}
$$

**工程直觉**：小模型低频词在输入端很少被抽到，但它在 `lm_head` 输出端每一步都会作为“负样本”收到来自 Softmax 的稠密梯度信号，因此 Weight Tying 对小模型起到了极强的正则化与低频词对齐作用；但到了 8B+ 大模型，输入表示需要提取语法/位置/词义，输出表示需要精确校准下一词概率分布（两者最优几何空间存在各向异性差异），而且在流水线并行（Pipeline Parallelism）中把第 1 阶段和最后 1 阶段的权重强行绑定会迫使首尾 GPU 每步额外执行跨机 `AllReduce`，因此 Llama-3-8B/70B 与 DeepSeek-V3 等大模型均选择 **Untied（解绑）**。

---

### 2.7 全过程手算推演：Llama-3-8B 全矩阵参数与单次前向 FLOPs 账本（Worked Numerical Walkthrough）

下面我们不靠任何黑盒 profiler，纯手工逐矩阵对账真实工业界标杆 **Meta Llama-3-8B**，验证它为什么不多不少恰好是 **8.03B** 参数，以及跑一条 `B=1, T=4096` 序列精确需要多少 TFLOPs！

**给定超参数规格（Llama-3-8B 官方配置）**：
- 词表大小 $V = 128{,}256$，隐藏维度 $d = 4{,}096$，层数 $L = 32$
- 注意力头数 $H_q = 32$，键值头数 $H_{kv} = 8$（组大小 $G = 4$），头维度 $D = 4096 / 32 = 128$
- FFN 维度 $d_{\text{ff}} = 14{,}336$（由 `multiple_of=256, ffn_dim_multiplier=1.3` 算得：$256 \times \lceil \lfloor 1.3 \times 10922 \rfloor / 256 \rceil = 256 \times 56 = 14336$）
- 权重策略：全局 `bias=False`，`tie_weights=False`（输入 Embedding 与输出 LM Head 解绑）

#### Step 1：逐矩阵精确参数对账（精确到个位！）

| 模块与权重矩阵 | 矩阵形状 | 单层参数算式 | 单层精确参数量 | 32 层/全模型精确参数量 | 占比 |
| :--- | :---: | :--- | ---: | ---: | ---: |
| **Token Embedding (`tok_emb`)** | $(128256, 4096)$ | $128256 \times 4096$ | — | `525,336,576` | `6.54%` |
| Attention `W_Q` | $(4096, 4096)$ | $4096 \times (32 \times 128)$ | `16,777,216` | `536,870,912` | `6.69%` |
| Attention `W_K` (4:1 GQA) | $(4096, 1024)$ | $4096 \times (8 \times 128)$ | `4,194,304` | `134,217,728` | `1.67%` |
| Attention `W_V` (4:1 GQA) | $(4096, 1024)$ | $4096 \times (8 \times 128)$ | `4,194,304` | `134,217,728` | `1.67%` |
| Attention `W_O` | $(4096, 4096)$ | $(32 \times 128) \times 4096$ | `16,777,216` | `536,870,912` | `6.69%` |
| *— Attention 单层小计 —* | — | $2.5 d^2$ | *`41,943,040`* | *`1,342,177,280`* | *`16.71%`* |
| SwiGLU `W_gate` (`w1`) | $(4096, 14336)$ | $4096 \times 14336$ | `58,720,256` | `1,879,048,192` | `23.40%` |
| SwiGLU `W_up` (`w3`) | $(4096, 14336)$ | $4096 \times 14336$ | `58,720,256` | `1,879,048,192` | `23.40%` |
| SwiGLU `W_down` (`w2`) | $(14336, 4096)$ | $14336 \times 4096$ | `58,720,256` | `1,879,048,192` | `23.40%` |
| *— SwiGLU FFN 单层小计 —* | — | $3 \times d \times 3.5d = 10.5 d^2$ | *`176,160,768`* | *`5,637,144,576`* | *`70.20%`* |
| Block `norm1` + `norm2` | $2 \times (4096,)$ | $2 \times 4096$ | `8,192` | `262,144` | `0.003%` |
| **单个 Transformer Block 合计** | — | — | **`218,112,000`** | **`6,979,584,000`** | **`86.92%`** |
| **Final RMSNorm (`norm_f`)** | $(4096,)$ | $4096$ | — | `4,096` | `0.000%` |
| **Output LM Head (`lm_head`)** | $(4096, 128256)$ | $4096 \times 128256$ | — | `525,336,576` | `6.54%` |
| **Llama-3-8B 全模型总参数** | — | $525.34\text{M} + 6979.58\text{M} + 4\text{K} + 525.34\text{M}$ | — | **`8,030,261,248`** | **`100.00%`** |

**两个一眼洞穿架构本质的量化结论**：
1. 在单个 Block 内部，SwiGLU FFN 占 $176.16\text{M} / 218.11\text{M} = \mathbf{80.77\%}$，而 Attention 仅占 $\mathbf{19.23\%}$！
2. 词表层（`tok_emb` + `lm_head`）合计 **`1.0507B`**，占全模型 **`13.08%`**——若换算成 BF16 权重文件大小，`8.03B × 2 Bytes = 16.06 GB`（约 `14.96 GiB`），与官方下载的 `safetensors` 权重体积严丝合缝！

#### Step 2：单次前向传播精确 FLOPs 对账（$B=1, T=4096$）

1. **Embedding Lookup**：纯内存寻址索引，消耗 **`0 FLOPs`**。
2. **单层线性投影 GEMM**（$W_Q, W_K, W_V, W_O, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$）：

   $$
   2 \times T \times (41{,}943{,}040 + 176{,}160{,}768) = 2 \times 4096 \times 218{,}103{,}808 = \mathbf{1{,}786.71\;\text{GFLOPs/layer}}
   $$

   32 层合计：$32 \times 1{,}786.706 = \mathbf{57.1746\;\text{TFLOPs}}$。
3. **单层注意力核计算（$QK^\top$ 与 $AV$）**：
   - 全矩阵形式（未跳过上三角）：$4 \times T^2 \times d = 4 \times 4096^2 \times 4096 = \mathbf{274.88\;\text{GFLOPs/layer}}$（32 层合计 `8.7961 TFLOPs`）；
   - 因果 FlashAttention（跳过上三角零块，省一半）：$2 \times T^2 \times d = \mathbf{137.44\;\text{GFLOPs/layer}}$（32 层合计 **`4.3980 TFLOPs`**）。
4. **输出 LM Head GEMM**（$(4096, 4096) \times (4096, 128256)$）：

   $$
   2 \times 4096 \times 525{,}336{,}576 = \mathbf{4.3036\;\text{TFLOPs}}
   $$

5. **总计前向与 $2NT$ / $6NT$ 经验公式误差校验**：
   - **精确因果前向**：$57.1746 + 4.3980 + 4.3036 = \mathbf{65.8762\;\text{TFLOPs}}$（全矩阵未剪枝前向为 `70.2743 TFLOPs`）。
   - **经典估算 $2 N_{\text{total}} T$**：$2 \times 8.03026\times 10^9 \times 4096 = \mathbf{65.7839\;\text{TFLOPs}}$——与精确因果前向的误差仅 **`0.14%`**！
   - **为什么会惊人吻合？** 因为经验公式误把 `tok_emb` 当成投影算了 `4.3036 TFLOPs`，同时忽略了 32 层因果注意力核的 `4.3980 TFLOPs`——在 $T=4096$ 时这两项恰好近乎完美抵消！
   - **完整 1 步训练（前向 + 反向 = $3\times$）**：精确因果训练耗时 **`197.63 TFLOPs`** vs 经典公式 $6 N T = \mathbf{197.35\;\text{TFLOPs}}$！若跑在 50% MFU 的单张 H100（有效算力 ~495 TFLOPS）上，单条 4K 序列 1 步前反向约需 $197.63 / 495 \approx \mathbf{0.40\;\text{秒}}$。

#### Step 3：KV-Cache 显存精算（BF16 = 2 Bytes）

- **GQA（8 KV 头）**：单 Token KV-Cache $= 2_{(\text{K\&V})} \times 32_{\text{layers}} \times 8_{\text{kv}} \times 128_{D} \times 2_{\text{Bytes}} = 131{,}072\text{ B} = \mathbf{128\;\text{KiB/token}}$；
  - 8K 上下文（8,192 tokens）单请求占用 **`1.00 GiB`**（相比 32 头 MHA 的 **`4.00 GiB`** 整整省下 75%！）。

---

### 2.8 生产架构选型决策树与定量对比

当你受命从零设计一个全新基础模型或改造现有架构时，可按以下决策树逐一锁定核心组件：

```mermaid
flowchart TD
    START["设计现代 Decoder-Only LLM 架构"] --> S1{"目标总参数规模与部署定位?"}
    S1 -- "端侧 / 小模型 (< 3B)" --> TIE["开启 Weight Tying<br/>省 20%-40% 词表参数"]
    S1 -- "中大规模 (7B - 70B+)" --> UNTIE["解绑 tok_emb 与 lm_head<br/>释放容量并避免 PP 跨机同步"]

    TIE --> S2{"目标上下文长度与并发 SLA?"}
    UNTIE --> S2

    S2 -- "短/中上下文 (<= 8K), 追求极简" --> GQA4["4:1 GQA + RoPE (theta=500k)<br/>兼顾精度与 4x KV 缩减"]
    S2 -- "长上下文 (32K-128K), 高并发" --> GQA8["8:1 GQA + 可选 QK-Norm<br/>8x KV 压缩 + 防止长距注意力发散"]
    S2 -- "超大规模 MoE / 极致低显存服务" --> MLA["MLA (多头潜注意力) 或 GQA+SWA<br/>KV-Cache 压缩 > 15x"]

    GQA4 --> S3{"层数深度 L 与训练稳定性风险?"}
    GQA8 --> S3
    MLA --> S3

    S3 -- "L <= 32, 标准预训练" --> PRENORM["Pre-Norm RMSNorm (FP32 归约)<br/>+ 1/sqrt(2L) 输出投影初始化 + Final RMSNorm"]
    S3 -- "L >= 48 或大 LR / FP8 训练" --> QKNORM["Pre-Norm RMSNorm + QK-Norm<br/>+ 可选 Logit Softcap / Peri-LN 抑制尖峰"]

    PRENORM --> FFN["SwiGLU 无偏置三矩阵<br/>d_ff 对齐 256 倍数 (2.67d ~ 3.5d)<br/>推理启用 W13 融合 GEMM"]
    QKNORM --> FFN
```

#### 四代标杆开源模型架构定量对比矩阵

| 维度 | **GPT-2 (1.5B, 2019)** | **Llama-3-8B / 70B (2024)** | **Qwen2.5-7B / 72B (2024)** | **DeepSeek-V3 (671B / 37B 激活, 2024)** |
| :--- | :--- | :--- | :--- | :--- |
| **归一化方式** | Pre-LN `LayerNorm`（带 `bias`） | Pre-LN `RMSNorm`（无 `bias`, FP32） | Pre-LN `RMSNorm`（无 `bias`, FP32） | Pre-LN `RMSNorm`（无 `bias`, FP32） |
| **位置编码** | 绝对可学习 `wpe`（上限 1024） | `RoPE`（$\theta = 500{,}000$，外推 128K） | `RoPE`（$\theta = 1{,}000{,}000$ + YaRN） | 解耦 `RoPE`（嵌入 MLA 潜空间） |
| **注意力与 KV 压缩** | MHA（25Q / 25KV，1:1） | GQA（8B: 32Q/8KV = **4:1**；70B: 64Q/8KV = **8:1**） | 极致 GQA（7B: 28Q/4KV = **7:1**；72B: 64Q/8KV = **8:1**） | **MLA**（低秩潜维 $d_c=512$，单层 KV 压缩 **~93%**） |
| **FFN 结构与宽深比** | 2 矩阵 GELU（$d_{\text{ff}} = 4d$） | 3 矩阵 SwiGLU（$d_{\text{ff}} = 3.5d$，对齐 256） | 3 矩阵 SwiGLU（7B: $d_{\text{ff}} \approx 5.29d$ 超宽补偿 GQA） | 细粒度 **MoE SwiGLU**（256 路由专家 + 1 共享专家，激活 8） |
| **线性层偏置策略** | 全部 `bias=True` | 全部 `bias=False` | **仅 Q/K/V 保留 `bias=True`**（增强长度外推），其余 `False` | 全部 `bias=False` |
| **词表大小 $V$** | `50,257` | `128,256` | `151,936` / `152,064`（256 对齐） | `129,280` |
| **权重共享策略** | `tie_weights=True` | 1B/3B `True`；8B/70B **`False`** | 0.5B/1.5B/3B `True`；7B/72B **`False`** | **`False`** |
| **单 Token BF16 KV-Cache** | `300 KiB`（1.5B 竟比 8B 还大！） | 8B: **`128 KiB`** / 70B: **`320 KiB`** | 7B: **`56 KiB`** / 72B: **`320 KiB`** | 671B 仅 **`~70 KiB`**（比 8B 稠密还省！） |
| **特殊稳定性/工程补丁** | `o_proj`/`c_proj` $\frac{1}{\sqrt{2L}}$ 缩放 | `ffn_dim_multiplier=1.3` + 大规模退火 | 超宽 FFN + 极窄 4 KV 头拉满推理并发 | FP8 细粒度块量化 + 无辅助 Loss 负载均衡 |

> 仔细看倒数第二行那个震撼的对比：**1.5B 参数的 GPT-2 单 Token KV-Cache 高达 `300 KiB`**，而参数量大它 **5.3 倍** 的 Llama-3-8B 仅需 **`128 KiB`**，参数量大它 **447 倍** 的 DeepSeek-V3 甚至仅需 **`~70 KiB`**！这就是架构演进直接改写推理经济学的第一性原理威力。

---

### 2.9 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：32 层模型忘做 $\frac{1}{\sqrt{2L}}$ 残差输出缩放，开局 200 步激活暴涨引发 BF16 发散

- **① 事故现象**：
  团队从 12 层玩具模型（124M）直接把 `n_layers` 放大到 32 层（1.5B）启动 BF16 混合精度训练。第 1 步初始 Loss 从理论值 $\ln(V) \approx 10.8$ 诡异跳到 `14.6`；前 200 步内尽管开了 Warmup，梯度范数仍在第 140 步突发锯齿震荡，到第 210 步 `lm_head` 产生极端 Logits 导致 Loss 飙升至 `inf/NaN`。
- **② 根因链**：
  工程师沿用了 PyTorch `nn.Linear` 默认的 Kaiming Uniform 初始化（未按残差分支数 $2L = 64$ 缩小 `o_proj` 和 `w2`）。32 层经过 64 次残差累加后，顶层残差流标准差膨胀至底层的 $\approx 8\times$；同时该版本把 `Final RMSNorm` 误写成了可跳过的可选层（或初始化后残差分支输出远压倒浅层信号），深浅层梯度失衡叠加大初始 Logits，在 BF16 7-bit 尾数下迅速引发 Softmax 梯度尖峰与数值溢出。
- **③ 诊断命令 / 检查脚本（15 行逐层激活 RMS 探针）**：
  ```python
  # 启动大规模训练前必跑的“第 0 步前向方差体检”
  def inspect_residual_growth(model, idx):
      handles, stats = [], []
      for i, blk in enumerate(model.blocks):
          def _hook(m, inp, out, layer_idx=i):
              rms = out.detach().float().pow(2).mean().sqrt().item()
              stats.append((layer_idx, rms, out.abs().max().item()))
          handles.append(blk.register_forward_hook(_hook))
      with torch.no_grad():
          logits = model(idx)
      for h in handles: h.remove()
      print(f"Init logits std={logits.float().std():.3f} | expected ~O(1), init CE ~ln(V)={math.log(model.vocab_size):.2f}")
      for i, rms, mx in stats[::max(1, len(stats)//4)] + [stats[-1]]:
          print(f"  layer {i:2d}: residual_rms={rms:.4f}, max_abs={mx:.4f}")
  ```
- **④ 生产修复与防回归门禁**：
  - 修复：对全模型每个 Block 的 `attn.o_proj.weight` 与 `ffn.w2.weight` 强制施加 $\text{std} = \sigma_{\text{base}} / \sqrt{2L}$，并强制保留 `Final RMSNorm`（不可设为 Identity）。
  - CI 防回归门禁：在单测中加入 `Init Sanity Gate`——断言第 0 步随机输入下，顶层残差 RMS 与底层残差 RMS 之比 `< 2.0`，且初始交叉熵损失落在 $[\ln V - 0.5,\; \ln V + 0.5]$ 区间内！

#### 事故 2：GQA 实现踩中 `repeat_interleave` 显存暴涨 OOM 与 `repeat` 权重错位双坑

- **① 事故现象**：
  两个经典线上版本翻车合并发生：
  - **现场 A（推理 OOM）**：把 Llama-3-8B 迁到自研长上下文微调框架，上下文拉到 32K 时比 HuggingFace 官方实现多吃掉 **24 GiB** 显存直接 OOM。
  - **现场 B（精度雪崩）**：某团队自己手写推理引擎加载官方 Llama-3-8B 权重，单测张量形状全部绿灯，一问 `"The capital of France is"` 却输出乱码 `"_quantum773///"`，困惑度高达 `842.5`！
- **② 根因链**：
  - 现场 A 在自注意力前向写了 `k = k.repeat_interleave(4, dim=1); v = v.repeat_interleave(4, dim=1)`，PyTorch Autograd 为了反向传播把展开后的 **4 倍大小** `K, V` 副本连同拷贝图节点全部保留在激活显存中，把 GQA 好不容易省下的 75% 显存原封不动吐了回去！
  - 现场 B 把 `repeat_interleave(4, dim=1)` 简写成了 `k.repeat(1, 4, 1, 1)`，导致 32 个 Query 头配对的 KV 顺序从 `[0,0,0,0, 1,1,1,1, ...]` 变成了 `[0,1,2,3,4,5,6,7, 0,1,2,...]`——除了第 0 个头和最后一个头，中间 30 个头全部连到了错误的 Key/Value 权重！
- **③ 诊断命令 / 检查脚本**：
  ```python
  # 探针 1：验证分组布局是否为连续分组 [0,0,1,1] 而非交错 [0,1,0,1]
  k_probe = torch.arange(n_kv_heads).view(1, n_kv_heads, 1, 1).float()
  assert k_probe.repeat_interleave(G, dim=1).flatten().tolist() == [i for i in range(n_kv_heads) for _ in range(G)]

  # 探针 2：检查是否零拷贝（data_ptr 与底层 storage 字节数未膨胀）
  k = torch.randn(2, 8, 4096, 128, dtype=torch.bfloat16)
  k_zc = k.unsqueeze(2).expand(2, 8, 4, 4096, 128)
  assert k_zc.data_ptr() == k.data_ptr() and k_zc.untyped_storage().nbytes() == k.untyped_storage().nbytes()
  ```
- **④ 生产修复与防回归门禁**：
  - 修复：训练与推理主路径统一升级为 PyTorch 2.5+ `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)` 或 **5D Zero-Copy Broadcast** `q.view(B, H_kv, G, T, D)` 与 `k.unsqueeze(2)`。
  - CI 防回归门禁：任何自定义 Attention 模块必须通过 **Golden Reference Parity Test**——用同一份固定种子权重对比官方 `SDPA(enable_gqa=True)` 输出，要求最大绝对误差 `< 1e-5`（FP32）且检查峰值显存不随 `group_size` 线性增长。

#### 事故 3：`safetensors` 序列化打破 Weight Tying，静默导致推理加载出随机 `lm_head`

- **① 事故现象**：
  某团队训练了一个 1.5B Weight-Tied 模型，保存时调用 `safetensors.torch.save_file(model.state_dict(), "model.safetensors")` 遭遇报错：`RuntimeError: Some tensors share memory, this will lead to duplicate memory on disk`。值班同学顺手改成 `{k: v.clone() for k, v in model.state_dict().items()}` 绕过报错保存了文件。后来下游微调框架加载权重时按配置忽略了冗余的 `lm_head.weight` 键却忘了在 `load_state_dict` 后重新执行 `tie_weights()`——或者反过来，微调时两份克隆矩阵各自独立更新后只导出了 `tok_emb.weight`——结果上线推理吐出完全随机的词表噪声！
- **② 根因链**：
  `safetensors` 零拷贝格式在设计上不允许同一份底层字节流对应两个别名键；一旦在保存/加载/FSDP 包装期间打破了 Python 对象引用别名（`lm_head.weight is tok_emb.weight`），两块矩阵就悄悄分裂成两个独立参数张量（总参数量暴增且各自梯度不再叠加），极难从常规 Loss 日志中第一时间察觉！
- **③ 诊断命令 / 检查脚本**：
  ```python
  def assert_weight_tying_integrity(model):
      if model.tie_weights:
          assert model.tok_emb.weight is model.lm_head.weight, "Weight tying object identity broken!"
          assert model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr(), "Storage aliasing broken!"
          # 检查 optimizer param_groups 中是否重复注册了同一参数
          all_ids = [id(p) for p in model.parameters()]
          assert len(all_ids) == len(set(all_ids)), "Duplicate tied param in model.parameters()!"
  ```
- **④ 生产修复与防回归门禁**：
  - 修复：使用 `safetensors.torch.save_model(model, path)` / `load_model(model, path)`（官方库会自动去重别名并在加载后恢复共享），并在 `model.load_state_dict(...)` 之后**强制调用幂等的 `model.tie_weights()` 方法**；在 FSDP/DDP 封装前先完成绑定或使用 `to_empty()` + `tie_weights()` 钩子。
  - CI 防回归门禁：在 Save→Reload 端到端单测中，强制断言加载后的新模型 `logits_reloaded` 与原模型 `logits_orig` 逐元素 `torch.allclose(..., atol=0.0)`，且 `data_ptr()` 依然严格相等！

---

## 3. 工程实战与渐进式生产代码

下面是一段**零下载、纯 PyTorch CPU 1 秒即可跑完**的完整生产级现代 Transformer 脚本。它不是简化玩具，而是直接包含：
1. FP32 内部归约 `RMSNorm`；
2. 硬件对齐 `SwiGLUFFN`；
3. 同时支持 **Zero-Copy 5D Broadcast View** 与 `repeat_interleave` 双路径校验的 `GroupedQueryAttention` + RoPE；
4. 集成 $\frac{1}{\sqrt{2L}}$ 残差分支缩放初始化与 `tie_weights` 的完整 `ModernTransformerLM`；
5. 精确架构审计器 `audit_architecture(...)`（一键核对任意规模模型的总参数、FFN 占比、因果前向 FLOPs 与 BF16 KV-Cache 账本）。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope(max_seq_len: int, head_dim: int, theta: float = 500_000.0):
    """预计算 Llama-3 风格 RoPE 余弦/正弦表（FP32 精度）。"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 Q 或 K 执行交错配对的 2D 旋转位置编码，x 形状 (B, H, T, D)。"""
    T = x.size(-2)
    c = cos[:T].to(dtype=x.dtype, device=x.device)
    s = sin[:T].to(dtype=x.dtype, device=x.device)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    """工业级 RMSNorm：强制 FP32 内部平方归约，防 BF16/FP16 累加失真或溢出。"""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """无偏置三矩阵 SwiGLU FFN，默认隐藏维按 8/3 * d_model 向上对齐 multiple_of。"""

    def __init__(self, d_model: int, hidden_dim: int | None = None, multiple_of: int = 8):
        super().__init__()
        if hidden_dim is None:
            raw = int(8 * d_model / 3)
            hidden_dim = max(multiple_of, ((raw + multiple_of - 1) // multiple_of) * multiple_of)
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)  # gate_proj
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)  # up_proj
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)  # down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GroupedQueryAttention(nn.Module):
    """支持 RoPE 与 Zero-Copy 5D 广播视图的因果分组查询注意力（GQA）。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
        rope_theta: float = 500_000.0,
    ):
        super().__init__()
        if d_model % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("d_model must divide n_heads, and n_heads must divide n_kv_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        cos, sin = precompute_rope(max_seq_len, self.head_dim, theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, zero_copy_gqa: bool = True) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)

        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        if zero_copy_gqa and self.group_size > 1:
            # 生产级 Zero-Copy 5D 广播：0 字节 KV 额外拷贝，与连续分组数学严格一致！
            q5 = q.view(B, self.n_kv_heads, self.group_size, T, self.head_dim)
            k5 = k.unsqueeze(2)  # (B, H_kv, 1, T, D)
            v5 = v.unsqueeze(2)
            scores = torch.matmul(q5, k5.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(attn, v5).reshape(B, self.n_heads, T, self.head_dim)
        else:
            if self.group_size > 1:
                k = k.repeat_interleave(self.group_size, dim=1)
                v = v.repeat_interleave(self.group_size, dim=1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int = 256, ffn_hidden_dim: int | None = None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, n_heads, n_kv_heads, max_seq_len)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden_dim)

    def forward(self, x: torch.Tensor, zero_copy_gqa: bool = True) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), zero_copy_gqa=zero_copy_gqa)
        x = x + self.ffn(self.norm2(x))
        return x


class ModernTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
        ffn_hidden_dim: int | None = None,
        tie_weights: bool = True,
        residual_scale_init: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.tie_weights = tie_weights

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, n_kv_heads, max_seq_len, ffn_hidden_dim)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights(residual_scale_init=residual_scale_init)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self, residual_scale_init: bool) -> None:
        base_std = 0.02
        resid_std = base_std / math.sqrt(2 * self.n_layers) if residual_scale_init else base_std
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=base_std)
        for blk in self.blocks:
            for proj in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.ffn.w1, blk.ffn.w3):
                nn.init.normal_(proj.weight, mean=0.0, std=base_std)
            # 残差分支写入矩阵（o_proj 与 w2）按 1/sqrt(2*L) 缩放，防止深层方差膨胀
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.ffn.w2.weight, mean=0.0, std=resid_std)

    def forward(self, idx: torch.Tensor, zero_copy_gqa: bool = True) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, zero_copy_gqa=zero_copy_gqa)
        return self.lm_head(self.norm_f(x))


def audit_architecture(
    vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int,
    d_ff: int, seq_len: int, tie_weights: bool = False,
) -> dict:
    """精确核算任意现代 Transformer 规格的参数量、块占比、因果前向 FLOPs 与 BF16 KV-Cache。"""
    d_head = d_model // n_heads
    attn_p = d_model * (n_heads * d_head) * 2 + d_model * (n_kv_heads * d_head) * 2
    ffn_p = 3 * d_model * d_ff
    block_p = attn_p + ffn_p + 2 * d_model
    emb_p = vocab_size * d_model
    lm_p = 0 if tie_weights else vocab_size * d_model
    total_p = emb_p + n_layers * block_p + d_model + lm_p
    fwd_proj = n_layers * 2 * seq_len * (attn_p + ffn_p) + 2 * seq_len * (vocab_size * d_model)
    fwd_attn_causal = n_layers * 2 * seq_len * seq_len * d_model
    kv_bf16_per_tok = 2 * n_layers * n_kv_heads * d_head * 2
    return {
        "total_params": total_p,
        "ffn_block_share": ffn_p / block_p,
        "fwd_tflops_causal": (fwd_proj + fwd_attn_causal) / 1e12,
        "kv_kib_per_tok": kv_bf16_per_tok / 1024,
        "kv_gib_at_seq": kv_bf16_per_tok * seq_len / (1024 ** 3),
    }


if __name__ == "__main__":
    torch.manual_seed(42)
    m = ModernTransformerLM(512, 64, 16, 8, 2, max_seq_len=64, tie_weights=True, residual_scale_init=True)
    m_unscaled = ModernTransformerLM(512, 64, 16, 8, 2, max_seq_len=64, tie_weights=True, residual_scale_init=False)
    x = torch.randint(0, 512, (2, 16))

    y_zc = m(x, zero_copy_gqa=True)
    y_ri = m(x, zero_copy_gqa=False)
    print(f"[Parity] Zero-Copy 5D GQA vs repeat_interleave max_diff = {(y_zc - y_ri).abs().max().item():.2e}")

    with torch.no_grad():
        h_s, h_u = m.tok_emb(x), m_unscaled.tok_emb(x)
        rms0_s, rms0_u = h_s.pow(2).mean().sqrt().item(), h_u.pow(2).mean().sqrt().item()
        for b1, b2 in zip(m.blocks, m_unscaled.blocks):
            h_s, h_u = b1(h_s), b2(h_u)
        rms16_s, rms16_u = h_s.pow(2).mean().sqrt().item(), h_u.pow(2).mean().sqrt().item()
    print(f"[Init] 16-layer residual RMS: scaled(1/sqrt(2L)) {rms0_s:.4f} -> {rms16_s:.4f} ({rms16_s/rms0_s:.2f}x) | unscaled {rms0_u:.4f} -> {rms16_u:.4f} ({rms16_u/rms0_u:.2f}x)")

    unique_p = sum(p.numel() for p in m.parameters())
    print(f"[Model] 16L ModernLM unique params = {unique_p:,} | tied={m.tok_emb.weight.data_ptr() == m.lm_head.weight.data_ptr()}")

    a = audit_architecture(128256, 4096, 32, 32, 8, 14336, 4096, tie_weights=False)
    print(f"[Llama-3-8B Audit] params={a['total_params']:,} ({a['total_params']/1e9:.2f}B) | FFN/block={a['ffn_block_share']:.2%} | Fwd(4K)={a['fwd_tflops_causal']:.2f} TFLOPs | KV={a['kv_kib_per_tok']:.0f} KiB/tok")
```

### 3.1 预期量化输出对照表（CPU 实测基准）

| 审计校验项 | 预期精确数值 / 实测输出 | 工程物理含义与验收红线 |
| :--- | :--- | :--- |
| **Zero-Copy 5D GQA vs `repeat_interleave` 误差** | `max_diff = 0.00e+00` | 证明 5D 零拷贝视图与拷贝展开在浮点比特级完全等价，可零风险替换进生产路径 |
| **16 层残差流 RMS 膨胀比（加 $1/\sqrt{2L}$ 缩放）** | `0.0200 -> 0.0223`（**`1.11×`**） | 残差主干幅值在 16 层（32 次残差相加）后保持 $O(1)$ 稳态 |
| **16 层残差流 RMS 膨胀比（未加缩放对照）** | `0.0194 -> 0.0951`（**`4.90×`**） | 不做缩放时方差随深度剧烈放大，拉到 64 层极易触发开局梯度爆表 |
| **16 层迷你模型去重总参数量（`tie_weights=True`）** | `739,392`（`tied=True`） | `tok_emb` 与 `lm_head` 共享 `data_ptr()`，省下 `512 × 64 = 32,768` 冗余参数 |
| **Llama-3-8B 架构账本对账结果** | `8,030,261,248` (`8.03B`), `FFN/block=80.77%`, `Fwd(4K)=65.88 TFLOPs`, `KV=128 KiB/tok` | 与 2.7 节手算全矩阵账本严丝合缝，可直接用于任何新架构的上线前容量规划 |

### 3.2 现代 Transformer 架构设计与上线前调优检查清单（Tuning Checklist）

- **维度整除与硬件对齐**：确认 `d_model % n_heads == 0`、`n_heads % n_kv_heads == 0`、`(d_model // n_heads) % 2 == 0`（RoPE 偶维要求），且训练卡数 `TP` 必须同时整除 `n_kv_heads` 与 `d_ff`（建议 `d_ff` 对齐 `256`、`vocab_size` 向上补齐到 `64` 或 `128` 的倍数以提升 `lm_head` GEMM 效率）。
- **数值稳健护栏**：所有 `RMSNorm` 内部强制转 `float32` 算平方和，Attention `softmax` 在低精度训练时务必加 `.float()` 再转回 `q.dtype`；若 `n_layers >= 48` 或 `seq_len >= 32K`，优先开启 **QK-Norm** 防止注意力熵坍塌。
- **RoPE 频率底数 $\theta$**：短上下文（$\le 4\text{K}$）用 `10,000.0`；中长上下文（32K–128K）需将底数提升至 `500,000.0`（Llama-3）或 `1,000,000.0`（Qwen2.5），并设为 `persistent=False` 避免污染 Checkpoint 文件。
- **初始化与绑定门禁**：残差输出投影（`o_proj`, `w2`）必须施加 `1 / sqrt(2 * n_layers)` 缩放；保存与加载带权重共享的模型后，必须有单测验证 `data_ptr()` 未断开。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码解剖 × 顶会论文合流

### 4.1 多源知识融通与代际演进全景矩阵

| 架构维度 | GPT-2 / `karpathy/nanoGPT` | `stanford-cs336` / `rasbt/LLMs-from-scratch` | `meta-llama/llama3` / `karpathy/nanochat` | 核心进化动因 |
| :--- | :--- | :--- | :--- | :--- |
| **归一化层** | `LayerNorm`（带 `weight` + `bias`） | 手写 FP32 归约 `RMSNorm` 并做精度单测 | `RMSNorm`（`nanochat` 甚至探索无参纯函数 `F.rms_norm` + QK-Norm） | 削减 Memory-Bound 访存与归约次数，保持数值同等稳定 |
| **位置编码** | 绝对可学习 `wpe = Embedding(T, d)` | 从绝对编码平滑过渡到交错/分段 `RoPE` | 高底数 `RoPE`（$\theta=500\text{k}$）+ YaRN/NTK 频率缩放 | 相对位置内积不变性 + 零参数长上下文外推 |
| **注意力结构** | `MHA`（$H_{kv} = H_q$） | 手写 `MultiHeadSelfAttention` → 扩展 `GQA` | 4:1 / 8:1 `GQA` + 原生 `SDPA(enable_gqa=True)` / FlashAttention | 将 Decode 阶段 KV-Cache 体积与访存延迟直接压降 `4×–8×` |
| **前馈网络** | `Linear(d, 4d) -> GELU -> Linear(4d, d)` | 推导 $\frac{8}{3}d$ 守恒并手写三矩阵 `SwiGLU` | `SwiGLU`（对齐 256，或 `nanochat` 的极速 $\text{ReLU}^2$ 探索） | 同等计算预算下困惑度显著领先，且利于 W13 算子融合 |
| **线性层偏置** | `bias=True`（nanoGPT 支持关闭） | 统一 `bias=False` 清晰核算无偏置 FLOPs | 全局 `bias=False`（仅 Qwen 在 QKV 保留少量偏置助力外推） | 简化 GEMM 与并行切分，减少冗余参数与 HBM 读写 |
| **初始化与绑定** | `0.02 / sqrt(2L)` 缩放 + 权重共享 | 强调 FLOPs/参数精确对账与 `tie_weights` 验证 | 小模型绑定、8B+ 解绑 + `nanochat` 残差门控/Logit Softcap | 解决深层方差膨胀、大词表瓶颈与超大规模训练稳定性 |

---

### 4.2 标杆开源项目源码深度解剖（数据结构 + 核心代码逐行批注）

#### 1. `meta-llama/llama3`（`llama/model.py`）——现代 LLM 的工业“宪法级”模板

Meta 官方的 `llama/model.py` 仅约 300 行，却定义了全球绝大多数开源模型与推理引擎的事实标准。以下提炼其最精华的三个数据结构与前向批注：

```python
# 源自 meta-llama/llama3/llama/model.py（精简批注版）
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # 仅 1D 缩放系数 gamma，无 bias！

    def _norm(self, x):
        # 关键：在调用处已转为 x.float()，此处用 rsqrt 避免 1.0 / sqrt(...) 两次内核/除法误差
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)    # 强制 FP32 归约 -> 还原原 dtype (BF16)
        return output * self.weight                  # 乘 weight 放在原 dtype 下（与张量精度对齐）


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """meta-llama 的 GQA 展开核心：先 unsqueeze + expand 形成逻辑广播视图。"""
    bs, slen, n_kv_heads, head_dim = x.shape         # 注意 Llama 内部保持 (B, T, H, D) 直到注意力前才转置
    if n_rep == 1:
        return x                                     # MHA 零开销直通
    return (
        x[:, :, :, None, :]                          # (B, T, H_kv, 1, D)
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)  # 零拷贝广播（stride=0）
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim) # ⚠ 注意：此处 reshape 跨广播维会触发一次物理拷贝；
                                                         #    因此真正零拷贝需保留 5D 或交给 FlashAttn 原生 GQA 内核！
    )


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, multiple_of: int, ffn_dim_multiplier: float | None):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)         # 传入 hidden_dim=4*dim -> 先缩到 8/3*dim
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)  # Llama-3-8B: 乘 1.3 -> 14198
        # 向上取整到 multiple_of (256) 的整数倍 -> 14336，对齐 Tensor Core 与 TP=8！
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = ColumnParallelLinear(dim, hidden_dim, bias=False, gather_output=False)  # Gate (按列切分)
        self.w2 = RowParallelLinear(hidden_dim, dim, bias=False, input_is_parallel=True)  # Down (按行切分 -> 仅 1 次 AllReduce!)
        self.w3 = ColumnParallelLinear(dim, hidden_dim, bias=False, gather_output=False)  # Up   (按列切分)

    def forward(self, x):
        # 精妙的 Megatron 张量并行配合：w1 和 w3 按列并行算出局部分片，逐元素 SiLU*up 完全在本地完成，
        # 最后 w2 按行并行后做一次 AllReduce 汇总回完整 d_model —— 整个 SwiGLU 仅需 1 次跨卡通信！
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

#### 2. `karpathy/nanochat`（`nanochat/gpt.py`）与 `nanoGPT`（`model.py`）——极简主义与前沿演进的教科书范本

Karpathy 在 `nanoGPT` 里留下了最经典的残差初始化模板，而在新一代 `nanochat` 中进一步把 2024–2025 的架构最佳实践浓缩进 300 行高可读代码：

```python
# 1) karpathy/nanoGPT/model.py：残差输出投影 1/sqrt(2*L) 缩放的标志性写法
for pn, p in self.named_parameters():
    if pn.endswith("c_proj.weight"):  # Attention o_proj 与 MLP down_proj 统一命名后缀
        torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

# 2) karpathy/nanochat/nanochat/gpt.py：极简现代 Block 演化亮点（概念批注）
def norm(x: torch.Tensor) -> torch.Tensor:
    # 直接调用 PyTorch 2.4+ 原生融合算子 F.rms_norm，且去掉可学习 gamma 参数（无参 RMSNorm！）
    # 理由：前后紧邻的无偏置线性层已完全吸收缩放自由度，减少 1D 参数同步开销
    return F.rms_norm(x, (x.size(-1),))

class CausalSelfAttention(nn.Module):
    def forward(self, x, cos_sin, kv_cache=None):
        q, k, v = self.c_q(x), self.c_k(x), self.c_v(x)
        # RoPE 旋转后立即施加 QK-Norm：大幅压制大 LR 与深层训练的注意力 Logits 尖峰！
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        # 原生 PyTorch 2.5+ SDPA 一行开启零拷贝 GQA（底层自动派发 FlashAttention / Efficient Attn）
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_kv_head != self.n_head))
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, -1))
```

#### 3. `huggingface/transformers`（`models/llama/modeling_llama.py`）——多后端分发与权重绑定防线

在生产生态最庞大的 `transformers` 中，阅读 `modeling_llama.py` 最值得吸收的两个工程抽象是：
1. **Attention 后端解耦（`ALL_ATTENTION_FUNCTIONS`）**：`LlamaAttention.forward` 本身不写死 `repeat_kv`！当后端为 `eager` 时调用 `repeat_kv` + 显式矩阵乘；当后端为 `sdpa` 时，若 `enable_gqa=True` 可用且无显式自定义 mask，直接把未展开的 `(B, H_kv, T, D)` 交给底层 C++ SDPA；当后端为 `flash_attention_2` 时，原生 CUDA Kernel 直接按 `head_idx // num_key_value_groups` 在 SRAM 内索引 KV，彻底零拷贝！
2. **权重绑定的生命周期钩子（`post_init()` → `_tie_weights()`）**：`LlamaForCausalLM` 将 `self.model.embed_tokens` 与 `self.lm_head` 的绑定关系注册在 `_tied_weights_keys = ["lm_head.weight"]` 中。每次实例化、设备迁移或 `from_pretrained` 加载权重完毕后，框架自动回调 `tie_weights()` 重新校验指针别名——这正是防住第 2.9 节“事故 3”的工业级范式！

---

### 4.3 核心奠基与前沿论文精要及本地复现桥梁

| 论文与发表出处 | 核心命题与颠覆性洞见 | 关键量化结论 | 本章/本地复现桥梁 |
| :--- | :--- | :--- | :--- |
| **Zhang & Sennrich (NeurIPS 2019)**<br>*Root Mean Square Layer Normalization* | 提出假设：LayerNorm 的成功源于**重缩放不变性**而非均值平移不变性；砍掉均值中心化与偏置项即可构造 RMSNorm。 | 在多个 Transformer 机器翻译与语言建模基准上精度与 LayerNorm 持平或略优，同时在 CPU/GPU 上实现 **`7%–64%`** 的单算子加速。 | 在本节第 3 节代码与 `./labs/exercise.py` 中直接实现 `RMSNorm`，并通过 `norm(7.5 * x) == norm(x)` 实证正齐次缩放不变性。 |
| **Shazeer (2020, arXiv:2002.05202)**<br>*GLU Variants Improve Transformer* | 系统评测了 ReGLU、GEGLU、Bilinear 与 **SwiGLU** 等门控线性单元变体，并确立将隐藏维缩为 $\frac{8}{3}d$ 以严格等参数对比的评测范式。 | 在 T5 架构等算力预算下，**SwiGLU 与 GEGLU** 在预训练对数困惑度与 GLUE/SuperGLUE 下游任务全面超越 ReLU/GELU（作者幽默地称其“缺乏神圣理论解释，全凭实验硬核胜出”）。 | 在 `./labs/exercise.py` 实现 `SwiGLUFFN` 验证三矩阵无偏置参数守恒与反向梯度流；可在 Stretch Challenge 中对比同等参数量 `4d GELU` 与 `8/3 d SwiGLU` 在 Mini-LLM 上的收敛 PPL。 |
| **Ainslie et al. (EMNLP 2023)**<br>*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* | 揭示 MHA（质量好但 Decode 慢）与 MQA（快但掉点/难训）之间存在连续谱系 **GQA**；同时证明可将已有 MHA 权重按组对 K/V 头做**均值池化（Mean Pooling）**，仅用 **5%** 预训练算力即可“向上转换（Uptraining）”成 GQA 模型！ | GQA-8 在质量上几乎追平 MHA，同时在推理延迟上逼近 MQA，成为 2023 年后几乎所有开源旗舰模型的绝对标配。 | 在 `./labs/exercise.py` 的 `GroupedQueryAttention` 验证 4:1 GQA 精确削减 75% K/V 参数；在 3 节代码验证 Zero-Copy 5D 广播实现。 |
| **Xiong et al. (ICML 2020)**<br>*On Layer Normalization in the Transformer Architecture* | 首次从均值场理论（Mean-Field Theory）严格解析推导了 Post-LN 与 Pre-LN 在初始化阶段的期望梯度分布，彻底解开了“为什么原始 Transformer 离了 Warmup 就必炸”的谜团。 | 证明 Post-LN 输出层梯度范数随深度保持 $O(1)$ 而底层衰减，不加 Warmup 时第 1 步即失稳；而 **Pre-LN** 跨层梯度范数有界均衡，即便去掉 Warmup 也能快速稳定收敛。 | 运行 `python scripts/run-labs.py --node modern-transformer --mode bugs --no-record`，亲眼观察 16 层 Post-Norm vs Pre-Norm 第 0 层与第 15 层的梯度范数比差距！ |
| **Press & Wolf (EACL 2017)**<br>*Using the Output Embedding to Improve Language Models* & **DeepSeek-AI (2024)** *DeepSeek-V2/V3* | Press & Wolf 奠定了输入输出词嵌入 **Weight Tying** 的理论与实证基础；而 DeepSeek-V2/V3 进一步突破 GQA 的极限，提出低秩联合压缩键值潜向量 **MLA（Multi-Head Latent Attention）**，把 KV-Cache 压缩推向 93%+ 新高度。 | Weight Tying 在小/中模型稳定降低困惑度并省去 20%–40% 参数；MLA 在 671B 超大规模下将单 Token KV-Cache 压至 ~70 KiB（优于 8B 稠密 GQA）。 | 在 `ModernTransformerLM` 对比 `tie_weights=True/False` 参数账本；MLA 的底层低秩吸收矩阵优化将在 Stage 4 进一步深挖。 |

---

### 4.4 融通溯源速查与跨节点知识网

本节点是 **Stage 0B（从零造 LLM）的架构集大成枢纽**，向上承接底层算子与注意力机制，向下直接把模型骨架交付给训练循环、推理引擎与分布式并行栈：

- **上游前置依赖（打通地基）**：
  - [自注意力与 RoPE（`self-attention-rope`）](/notes/00b-llm-from-scratch/self-attention-rope/)：GQA 中施加于 $Q, K$ 的旋转位置编码数学推导与因果掩码基础。
  - [BPE 分词器（`bpe-tokenizer`）](/notes/00b-llm-from-scratch/bpe-tokenizer/)：决定词表大小 $V$，直接影响 `tok_emb` / `lm_head` 占比与是否采用 Weight Tying。
  - [Micrograd 自动微分（`micrograd-autograd`）](/notes/00b-llm-from-scratch/micrograd-autograd/)：理解 Weight Tying 双端梯度自动累加与 Pre-Norm 反向传播链式法则的底层直觉。
  - [PyTorch 内核与张量步长（`pytorch-internals`）](/notes/00-foundations/pytorch-internals/)：理解 5D Zero-Copy Broadcast 中 `stride=0`、`data_ptr()` 与 `.reshape()` 隐式拷贝的底层存储机制。
- **下游直接衔接（驶向生产系统）**：
  - [最小 LLM 训练与采样（`mini-llm-train-gen`）](/notes/00b-llm-from-scratch/mini-llm-train-gen/)：把本章拼出的 `ModernTransformerLM` 接入 AdamW 参数分组（1D RMSNorm 不衰减！）、Warmup+Cosine/WSD 调度与自回归解码闭环。
  - [KV-Cache 与 Prefill/Decode 两阶段（`kv-cache-phases`）](/notes/03-ai-infra-basics/kv-cache-phases/)：把本章算出的 GQA 单 Token `128 KiB` 账本接入真实推理引擎显存管理。
  - [Roofline 算术强度分析（`roofline-arithmetic`）](/notes/03-ai-infra-basics/roofline-arithmetic/) & [Triton 融合算子开发（`triton-kernels`）](/notes/03-ai-infra-basics/triton-kernels/)：动手用 Triton 把本章的 `RMSNorm` 与 `SwiGLU` 融合成单趟 GPU Kernel 突破内存墙。
  - [FlashAttention 原理与实现（`flash-attention`）](/notes/04-ai-infra-advanced/flash-attention/)：零物化 $T\times T$ 注意力矩阵 + 原生 GQA 零拷贝内核。
  - [训练显存账本与 ZeRO/FSDP（`train-memory-zero`）](/notes/04-ai-infra-advanced/train-memory-zero/) & [MoE 与上下文并行（`moe-cp-scaling`）](/notes/04-ai-infra-advanced/moe-cp-scaling/)：将本章稠密 SwiGLU 升级为 DeepSeek-V3 级 MoE 架构并核算多卡显存切分。

---

## 5. 知识掌握清单
### L1 · 核心概念与直觉
- [ ] 能用“电梯主干道 vs 会议室门口安检门”类比，讲清 Pre-Norm 残差流为何比 Post-Norm 在深层网络中更易稳定收敛
- [ ] 能识别并反驳“Attention 是最大参数大头”、“RMSNorm 省的只是算力”、“`repeat` 与 `repeat_interleave` 无所谓”三大高频误区
- [ ] 能不查表写出 RMSNorm 与 SwiGLU 的数学表达式，并说清每层的无偏置（`bias=False`）设计惯例

### L2 · 数学推导与工程实现
- [ ] 能严格推导 Pre-Norm 的 $1/\sqrt{2L}$ 残差输出投影缩放初始化原理，并解释为何 $L$ 层之后必须补加 Final RMSNorm
- [ ] 能解释 BF16/FP16 下 RMSNorm 必须先升 FP32 求平方和的浮点精度机理，并能证明 RMSNorm 的正齐次缩放不变性与超球面切空间梯度投影特性
- [ ] 能口算为什么 SwiGLU 隐藏维设为 $\frac{8}{3}d$ 恰好与 $4d$ MLP 参数守恒，并能手算 Meta Llama-3 `multiple_of=256, ffn_dim_multiplier=1.3` 如何得出 $d_{\text{ff}}=14{,}336$
- [ ] 能讲清 MHA / GQA / MQA / MLA 的统一谱系，写出 Zero-Copy 5D 广播视图实现，并说明为什么 GQA 连 Batch=1 Decode 也能将注意力算术强度提升 $G$ 倍
- [ ] 能不靠工具手算任意现代 LLM（如 Llama-3-8B）的逐矩阵总参数量、单次前向 FLOPs（对账 $2NT$ / $6NT$）与 BF16 KV-Cache 显存

### L3 · 系统架构与生产排障
- [ ] 讲清 Weight Tying 的底层内存共享与双端梯度累加机制，能从容量、各向异性与 Pipeline Parallelism 通信开销三方面权衡小模型绑定 vs 8B+ 解绑
- [ ] 能够独立排查“深层激活方差爆炸”、“GQA 头交错错位/显存拷贝 OOM”与“`safetensors` 打破权重共享导致推理胡言乱语”三类真实生产事故
- [ ] 完成 `./labs/exercise.py` 并通过全部 5 项单测与故障注入演练

---

## 6. 红灯驱动动手 Kata 与进阶挑战
本节点实验室位于 `./labs/`，使用 **PyTorch CPU（Tier 0，零外部下载）**，所有测试与参考解答均已在本地就绪。

### 6.1 标准红灯 → 绿灯 → 故障注入四步走

1. **先看红灯**：在仓库根目录运行：
   ```bash
   python scripts/run-labs.py --node modern-transformer --no-record
   ```
   确认 5 项单测初始全部处于 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，严格保持函数与属性签名，依次完成以下 5 个核心类：
   - **`RMSNorm(d_model, eps=1e-6)`**：保存 `self.eps` 与全 1 可学习 `self.weight`；`forward` 必须先转 `x.float()` 计算 `torch.rsqrt(mean(x^2) + eps)`，再转回 `x.dtype` 乘以 `self.weight`。
   - **`SwiGLUFFN(d_model, hidden_dim=None)`**：当 `hidden_dim is None` 时将 `int(8 * d_model / 3)` 向上对齐为 `8` 的倍数（最小为 `8`）；创建无偏置（`bias=False`）的 `self.w1`（gate）、`self.w3`（up）、`self.w2`（down），前向返回 `self.w2(F.silu(self.w1(x)) * self.w3(x))`。
   - **`GroupedQueryAttention(d_model, n_heads, n_kv_heads, max_seq_len=256, rope_theta=10000.0)`**：校验 `d_model % n_heads == 0`、`n_heads % n_kv_heads == 0`（否则抛出 `ValueError`）与 `head_dim % 2 == 0`；创建无偏置 `q_proj, k_proj, v_proj, o_proj` 与 `persistent=False` 的 RoPE `cos/sin` buffer；前向对 $Q, K$ 施加 RoPE、按连续组对齐展开 $K, V$、执行带因果上三角 `-inf` 掩码的注意力并经 `o_proj` 汇总。
   - **`TransformerBlock(...)`**：实例化 `norm1, attn, norm2, ffn`，执行 Pre-Norm 残差更新 `x = x + self.attn(self.norm1(x))` 与 `x = x + self.ffn(self.norm2(x))`。
   - **`ModernTransformerLM(vocab_size, d_model, n_layers, n_heads, n_kv_heads=None, max_seq_len=256, ffn_hidden_dim=None, tie_weights=True)`**：组装 `tok_emb`、`blocks`（`nn.ModuleList`）、`norm_f`（Final RMSNorm）、无偏置 `lm_head`；当 `tie_weights=True` 时执行 `self.lm_head.weight = self.tok_emb.weight`。
3. **转绿验收**：运行：
   ```bash
   python scripts/run-labs.py --node modern-transformer
   ```
   目标 **5/5 测试全绿**（覆盖 RMSNorm 单位均方根与 `7.5×` 缩放不变性、SwiGLU 三矩阵无偏置与梯度回传、GQA 4× KV 参数缩减与非法头数校验、因果不变性与有限梯度、Weight Tying `data_ptr()` 共享与去重参数差值）。
4. **故障注入演练**：运行：
   ```bash
   python scripts/run-labs.py --node modern-transformer --mode bugs --no-record
   ```
   亲眼观测两类经典翻车现场：① `k.repeat(1, 2, 1, 1)` 产出 `[1.0, 9.0, 1.0, 9.0]` 把 Q1/Q2 组配对完全打乱 vs `repeat_interleave(2, dim=1)` 的正确布局 `[1.0, 1.0, 9.0, 9.0]`；② 16 层堆叠下 Post-Norm 第 15 层与第 0 层的梯度范数比失衡 vs Pre-Norm 的均衡梯度流。

### 6.2 容易漏测的 5 个边界条件检查

1. **属性命名契约**：`test_correctness.py` 会直接访问 `ffn.w1/w2/w3`、`gqa.k_proj/v_proj`、`model.tok_emb` 与 `model.lm_head`，请勿随意改名（例如写成 `gate_proj` 或 `embed`）。
2. **`n_kv_heads=None` 兜底**：`ModernTransformerLM` 默认 `n_kv_heads=None` 时必须退化为标准 MHA（`n_kv_heads = n_heads`）。
3. **RoPE Buffer 设备与精度同步**：`rope_cos` / `rope_sin` 必须通过 `register_buffer(..., persistent=False)` 注册，且前向切片时用 `.to(dtype=x.dtype, device=x.device)`，避免切换 CUDA 或 BF16 时报设备/类型不匹配。
4. **因果掩码严格单调**：修改序列最后一个 Token `idx2[:, -1]` 时，前缀 `0 .. T-2` 的全部 Logits 必须与原输出逐元素相等（`atol=1e-5`），任何跨位置的全局均值或写反的 `triu(..., diagonal=0)` 都会破坏该性质！
5. **`tie_weights=True` 与 `bias=False`**：`lm_head` 若误留默认 `bias=True`，虽不影响 `data_ptr()`，但会导致 `untied_params - tied_params` 偏离 `vocab_size * d_model` 或增加多余参数。

### 6.3 进阶挑战（Stretch Challenges）

- **挑战 1（Zero-Copy GQA + SDPA 性能对比）**：在你的实现中新增 `zero_copy=True` 分支（5D 广播）与 `use_sdpa=True` 分支（调用 PyTorch 2.5+ `F.scaled_dot_product_attention(..., enable_gqa=True)`），在 `B=2, T=512, H_q=16, H_kv=2, D=64` 上用 `tracemalloc` / `time.perf_counter` 对比三种实现的速度、内存峰值与数值误差（要求 `max_diff < 1e-5`）。
- **挑战 2（W13 水平融合 SwiGLU 核）**：将 `SwiGLUFFN` 中的 `w1` 和 `w3` 合并为单一投影 `w13 = nn.Linear(d_model, 2 * hidden_dim, bias=False)`，用 `.chunk(2, dim=-1)` 拆出 `gate, up`；写一个权重转换函数验证融合前后输出比特级等价，并测量在 `d_model=1024` 下的 CPU/GPU 吞吐增益。
- **挑战 3（32 层深网压力测试：QK-Norm + $\frac{1}{\sqrt{2L}}$ 初始化）**：把 `n_layers` 拉到 `32`，构造一组 10 步高学习率（`lr=3e-3`）随机训练压力测试，定量记录并对比三组配置的逐层残差 RMS 曲线与最大注意力 Logits 峰值：① 无缩放 Pre-Norm；② $\frac{1}{\sqrt{2L}}$ 缩放 Pre-Norm；③ $\frac{1}{\sqrt{2L}}$ 缩放 + QK-Norm。

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **[L1 · 梯度动力学] 为什么说 Pre-Norm Transformer 是一条“残差直通高速路”？请从雅可比矩阵层面证明它为何比 Post-Norm 更适合百层深网，并指出 Pre-Norm 引入的新副作用是什么？**

<details>
<summary>参考思路与关键要点</summary>

- **直通高速路证明**：Pre-Norm 递归展开 $L$ 层得 $x_L = x_0 + \sum_{l=0}^{L-1} F_l(\text{Norm}_l(x_l))$，反向传播雅可比为 $\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L}\left(I + \sum_{l} \frac{\partial F_l}{\partial x_0}\right)$。单位矩阵 $I$ 保证顶层梯度无需经过任何归一化非线性缩放即可无损直达最浅层；而 Post-Norm 的雅可比是 $\prod_l J_{\text{Norm}_l}(I + J_{F_l})$ 的连乘，初始化阶段每层归一化收缩约 $1/\sqrt{2}$，导致顶层/底层梯度严重失衡，高度依赖精细 Warmup。
- **Pre-Norm 的新副作用与对策**：① 残差流方差随深度线性累加膨胀（$O(1 + 2L)$）→ 必须对输出投影（`o_proj`, `w2`）施加 $1/\sqrt{2L}$ 缩放初始化，并在全栈末尾补加 **Final RMSNorm**；② 深层残差幅值变大后，靠后层的相对贡献变小（Representation Collapse）→ 前沿模型（如 Gemma-2、OLMo-2）采用 Peri-LN / QK-Norm 做二次稳压。

</details>

2. **[L2 · 定量计算] 设某现代 LLM 有 32 层、$d_{\text{model}} = 4096$、32 个 Query 头、8 个 KV 头、SwiGLU 隐藏维 $d_{\text{ff}} = 14336$。相比同规格 32 头 MHA 模型，GQA 让推理期单 Token BF16 KV-Cache 缩减了多少倍？总模型参数量减少了多少？对 Batch=1 的 Decode 算术强度带来什么变化？**

<details>
<summary>参考思路与关键要点</summary>

- **KV-Cache 缩减**：$G = H_q / H_{kv} = 32 / 8 = 4$，单 Token BF16 KV-Cache 从 $2 \times 32 \times 32 \times 128 \times 2 = 512\text{ KiB}$ 精确缩小为 **`128 KiB`**（缩小 **4 倍 / 省 75%**）。
- **总参数量减少比例**：单层 K/V 投影从 $2d^2 = 33.55\text{M}$ 降至 $0.5d^2 = 8.39\text{M}$，每层省下 $1.5d^2 = 25.17\text{M}$；32 层共省 **`805.3M`**。对比同规格 MHA 模型总参数（$8.030\text{B} + 0.805\text{B} = 8.836\text{B}$），总参数仅减少约 **`9.11%`**（若看单层内部，FFN 已占 80.77%，Attention 占比本来就不高）。
- **Batch=1 Decode 算术强度跃迁**：每从 HBM 读入 1 份历史 $K_g, V_g$，在片上 SRAM 中可复用服务组内 **4 个** Query 头，Attention 阶段算术强度直接提升 **`4×`**（从 $\approx 1$ 升至 $\approx 4\text{ FLOPs/Byte}$），连单并发解码延迟都同步提速。

</details>

3. **[L2 · 张量底层内存] 在 PyTorch 中把形状 `(B, H_kv, T, D)` 的 Key 扩展为 `(B, H_q, T, D)`，对比 `k.repeat(1, G, 1, 1)`、`k.repeat_interleave(G, dim=1)` 与 `q.view(B, H_kv, G, T, D)` + `k.unsqueeze(2)` 三种写法的头布局、显存分配与加载预训练权重时的后果。**

<details>
<summary>参考思路与关键要点</summary>

- **`k.repeat(1, G, 1, 1)`**：产出交错序列 `[K0, K1, K0, K1]`，**分配 $G\times$ 新显存**；与 Llama/Qwen/FlashAttention 统一约定的连续分组 `[K0, K0, K1, K1]` 冲突，加载开源权重后模型输出瞬间崩盘！
- **`k.repeat_interleave(G, dim=1)`**：产出正确连续分组 `[K0, K0, K1, K1]`，但会**物理拷贝 $G\times$ 显存**，在长上下文微调（Autograd 保存前向副本）或大 Batch 推理时极易 OOM。
- **5D 零拷贝广播（`q.view(B, H_kv, G, T, D)` + `k.unsqueeze(2)`）**：布局完全正确，且 `k.unsqueeze(2)` 共享原始 `data_ptr()`、仅通过步长 `0` 做广播，**额外显存分配为 `0 Bytes`**；在 PyTorch 2.5+ 生产代码中更推荐直接传未展开的 `k, v` 给 `F.scaled_dot_product_attention(..., enable_gqa=True)`，兼具零拷贝与 FlashAttention $O(T)$ 显存优势。

</details>

4. **[L2 · 数值精度与几何] 请推导 RMSNorm 在反向传播中对输入的偏导公式，解释其几何含义；并说明为什么 BF16/FP16 混合精度训练时，RMSNorm 内部必须强制转换成 FP32 计算平方和？**

<details>
<summary>参考思路与关键要点</summary>

- **反向传播与几何含义**：设 $\hat{x} = x / \text{RMS}(x)$、$u = \frac{\partial \mathcal{L}}{\partial y} \odot \gamma$，则 $\frac{\partial \mathcal{L}}{\partial x} = \frac{1}{\text{RMS}(x)}\left(u - \frac{\langle u, \hat{x}\rangle}{d}\hat{x}\right)$。几何上，它自动减掉了上游梯度沿向量径向 $\hat{x}$ 的投影，只保留超球面切空间分量，从而天然阻断激活尺度指数增长。
- **必须 FP32 的双浮点原因**：
  1. **FP16 溢出**：FP16 上限仅 `65,504`，激活离群值 $|x_i| > 256$ 一经平方就爆成 `+inf`，直接引发 `NaN`。
  2. **BF16 大数吃小数（Swamping）**：BF16 尾数仅 7 位（$\epsilon_{\text{mach}} \approx 7.8\times 10^{-3}$），在 $d=4096\sim 8192$ 做累加求和时，累计和达到数千后相邻浮点数间距高达 `16~32`，后续单个 $x_i^2 \approx 1$ 直接被舍入吞噬，导致归一化严重失真。

</details>

5. **[L3 · 分布式系统权衡] 为什么 GPT-2、Qwen2.5-0.5B、Llama-3.2-1B 都启用了 Weight Tying，而 Llama-3-8B/70B 与 DeepSeek-V3 却普遍解绑（Untied）？在 Pipeline Parallelism（流水线并行）下启用 Weight Tying 会带来哪些隐蔽工程痛点？**

<details>
<summary>参考思路与关键要点</summary>

- **参数占比与表达力权衡**：小模型（0.5B–3B）在 128K–152K 大词表下，单份词表矩阵（$V \times d$）占全模型 `20%–40%`，绑定可省巨额参数并让输出端稠密梯度帮输入端低频词做正则化；而 8B+ 模型单份词表占比已降至 `< 7%`（70B 更是 `< 1.5%`），解绑允许输入语义表示空间与输出概率分类空间各自优化（缓解词嵌入几何各向异性冲突），实证带来更低验证困惑度。
- **Pipeline Parallelism（PP）痛点**：PP 把模型按层切到多台机器上，`tok_emb` 在第 0 号流水线阶段（Stage 0），`lm_head` 在最后一个阶段（Stage $P-1$）。若两者绑定，必须跨首尾节点建立专门的通信组，每步反向传播结束后额外执行一次大张量（如 $128256 \times 4096 \times 4\text{B} \approx 2.1\text{ GB}$ FP32 梯度）跨机 `AllReduce`，打断流水线气泡重叠，还会让 Checkpoint 切分与 `safetensors` 序列化逻辑大幅复杂化。

</details>

6. **[L3 · 生产排障] 你在 8×H100 上用 BF16 从零预训练一个 24 层、$d=2048$ 的现代 Transformer，第 300 步突然 `loss=NaN`。检查发现前 299 步 `grad_norm` 在稳步攀升，且故障最早出现在第 18 层的 `RMSNorm` 和第 20 层的 `SwiGLU`。请给出完整的根因定位路径与全套架构级防线。**

<details>
<summary>参考思路与关键要点</summary>

- **排查路径**：
  1. 用前向/反向 NaN 钩子（`register_forward_hook` + `torch.autograd.set_detect_anomaly` 小步复现）精确定位**第一个产出非有限值或幅值 $> 10^4$ 的张量**，而不是只看最终 Loss。
  2. 检查 `RMSNorm` 源码是否漏写 `x.float()` 归约、或 `eps` 过小（如 BF16 下 `eps=1e-8` 被截断为 `0` 导致全零向量除零）。
  3. 检查 `SwiGLU` 的 `SiLU(w1(x)) * w3(x)`：由于是**双线性二次项相乘**，如果输入幅值放大 $10\times$，门控乘积幅值会放大 **$100\times$**！追踪此前第 18 层是否因注意力 Logits 尖峰（无 QK-Norm）把异常大激活注入了残差流。
  4. 核对 `o_proj` 和 `w2` 是否忘了 $1/\sqrt{2L}$ 缩放，以及 AdamW 参数分组是否误把 `RMSNorm.weight` 放进了 `weight_decay` 组。
- **全套架构级防线**：① `RMSNorm` 强制 FP32 内部归约 + `eps=1e-5/1e-6`；② Attention 内开启 **QK-Norm** 锁死点积上界；③ Attention Softmax 强制 FP32（并可选 Gemma-2 风格 `attn_logit_softcapping`）；④ `o_proj`/`w2` 严格 $1/\sqrt{2L}$ 初始化 + 全局 `clip_grad_norm_(1.0)`。

</details>

7. **[Staff-Level · 3 轮连环追问系统设计] 假设你作为架构负责人，需要从零设计一个约 `32B` 参数、支持 `128K` 上下文、目标在单机 `8×H100 (80GB)` 上实现高并发在线推理的现代 Decoder-Only LLM。请完成以下三轮递进式设计与追问：**
   - **Round 1（参数与显存容量规划）**：如何选定 $L, d, H_q, H_{kv}, d_{\text{ff}}, V$ 与 Weight Tying 策略，给出精确参数核算、8 卡 TP=8 权重显存占用与单条 128K 请求的 KV-Cache 预算？
   - **Round 2（深度与超长上下文训练稳定性）**：当模型加深到 64 层且在第二阶段把上下文从 8K 扩到 128K 时，Pre-Norm 出现深层表示退化与长距注意力熵坍塌，你在架构层和初始化层如何协同根治？
   - **Round 3（推理引擎极限吞吐压榨）**：模型上线后，产品要求 128K 长上下文场景并发吞吐再翻 4 倍，此时 HBM 带宽和 KV-Cache 容量成为绝对死穴。在不重训整个底座的前提下，以及在规划下一代底座架构时，你分别有哪些架构级与算子级杀手锏？

<details>
<summary>参考思路与关键要点（Staff-Level 三轮深度推演）</summary>

- **Round 1：32B 精确规格设计（对标 Qwen2.5-32B 工业黄金配比）**
  - **超参选型**：选 $L=64$、$d=5120$、$H_q=40$（$D=128$）、$H_{kv}=8$（**5:1 GQA**，且 `8` 恰好被单机 `TP=8` 整除，每卡独享 1 个完整 KV 头零冗余！）、$d_{\text{ff}} = 27{,}648$（$27648 = 108 \times 256$，且 $27648 / 8 = 3456$ 对齐 128；宽比 $5.4d$ 充分弥补 GQA 缩减的参数并塞满知识库）、$V=152{,}064$（对齐 256）、`tie_weights=False`、`bias=False`（或仅 QKV 留偏置）。
  - **精确账本核对**：
    - 单层 Attention：$2 \times 5120^2 \times (1 + 8/40) = 62.91\text{M}$；
    - 单层 SwiGLU：$3 \times 5120 \times 27648 = 424.67\text{M}$（占块 87.1%）；
    - 64 层合计：$64 \times 487.60\text{M} = 31.206\text{B}$；加 `tok_emb` + `lm_head`（$2 \times 152064 \times 5120 = 1.557\text{B}$）→ 总参数 **`32.76B`**！
  - **8×H100 (640GB 总显存) 部署账本**：
    - BF16 权重占 `65.5 GB`（分摊到 8 卡每卡仅 **`8.2 GB`**！剩余 `~70 GB/卡`、整机 `~560 GB` 可供 KV-Cache 与激活）；
    - 单 Token BF16 KV-Cache $= 2 \times 64 \times 8 \times 128 \times 2 = \mathbf{256\;\text{KiB/tok}}$；
    - 一条完整 **128K (131,072)** 上下文请求的 KV-Cache $= 131072 \times 256\text{ KiB} = \mathbf{32\;\text{GiB}}$（分摊到 8 卡每卡仅 `4 GiB`），整机在 BF16 下可同时稳稳扛住 **14+ 条满载 128K** 请求或上百条 8K 请求！

- **Round 2：64 层 + 128K 训练稳定性组合拳**
  1. **残差与初始化防线**：`o_proj` 与 `w2` 严格按 $\sigma / \sqrt{2 \times 64} = \sigma / 11.31$ 初始化；末尾强制保留 Final RMSNorm；若深层退化明显，可评估 Gemma-2 风格 Peri-LN（子层前后双 RMSNorm）。
  2. **注意力熵坍塌防线**：引入 **QK-Norm**（对每个 128 维 $Q, K$ 头独立做 RMSNorm），从根本上限制点积幅值随深度/训练步数发散，让大 LR 与 FP8 训练平稳过关。
  3. **128K 长上下文 RoPE 外推策略**：采用 **ABF（Adjusted Base Frequency）+ 两阶段渐进扩长**——预训练阶段先在 4K/8K 上以高底数 $\theta = 1{,}000{,}000$（或更高）训练，再在扩长退火阶段利用 YaRN / 长文档打包数据将上下文推至 128K，同时配合 Context Parallelism (Ring Attention) 切分 $O(T^2)$ 激活显存。

- **Round 3：在线吞吐再翻 4 倍的演进路线**
  - **不重训底座（存量推理优化）**：
    1. **FP8 KV-Cache 量化**（H100 原生 FP8 E4M3）：直接把 `256 KiB/tok` 砍半到 **`128 KiB/tok`**，并发上限翻 2 倍且精度几乎无损；
    2. **FP8 权重量化（W8A8 / W4A16）+ W13 融合 GEMM**：进一步压缩权重读取带宽并合并 SwiGLU 的两次输入读取；
    3. **PagedAttention + Prefix Caching + Chunked Prefill**：复用系统提示词与多轮对话前缀 KV，消除外部碎片并防止长 Prefill 阻塞短 Decode。
  - **下一代底座架构重构（从第一性原理再突破）**：
    1. **MLA（多头潜注意力，DeepSeek-V3 范式）**：把每层 $K, V$ 压缩到低秩潜空间 $d_c=512$，KV-Cache 直接再砍 **80%–90%**，推理期通过矩阵吸收保持高算术强度；
    2. **混合局部滑动窗口注意力（Sliding Window / Hybrid Local-Global，如 Gemma-2/Llama-4 3:1 交替）**：75% 的层只保留 4K 局部窗口 KV，仅 25% 的全局层保存完整 128K KV，显存立降 **~70%**；
    3. **细粒度 MoE 替换稠密 SwiGLU**：在总参数扩到 100B+ 提升智商的同时，每 Token 仅激活 10B–16B 专家参数，把单 Token FFN 访存与计算开销腰斩！

</details>
