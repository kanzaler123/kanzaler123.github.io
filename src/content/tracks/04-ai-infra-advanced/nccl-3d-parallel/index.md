---
id: nccl-3d-parallel
title: 集合通信与 3D 并行
titleEn: NCCL & 3D Parallelism
stage: 核心算法层
stageEn: Core Systems
stageOrder: 2
order: 2
prereqs: [train-memory-zero]
crossPrereqs: [gpu-architecture]
status: todo
deliverable: 单机多进程手写 Ring-AllReduce 与 Megatron TP 线性层并对齐梯度，写齐 DP/TP/PP 通信计算器
---

# 集合通信与 3D 并行

> **为什么要学**：单张 GPU 既装不下、也算不完百亿至万亿参数模型。**NCCL 集合通信原语 + 3D 并行（DP / TP / PP）+ Sequence Parallelism（SP）** 是 Megatron-LM、DeepSpeed 与 PyTorch FSDP2 的共同骨架，也是 AI Infra 面试最高频的定量计算与架构设计战场。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：3D 并行就是把一台装不下、算不完的大模型按“人多复制份（DP）、把一层横劈开（TP）、把楼层竖切段（PP）”三种切法合理分配到机内超快链路与跨机慢速网络上，让每张 GPU 尽量干活别傻等通信。
- **生活类比**：一家 64 人翻译公司要翻译 1,000 本书，办公楼有 8 间会议室，每间坐 8 人（**同室喊话极快 = 机内 NVLink**，**跨室打电话慢 18 倍 = 跨机 IB**）：
  - **TP（张量并行）**：同会议室 8 人把同一页草稿拆成 8 栏并行翻，翻完立刻当面核对拼合——沟通极密，必须锁死在同一会议室（机内 $\le 8$ 卡）；
  - **PP（流水线并行）**：把 1 本书按章节分给 4 个会议室接力审校，传给下一室只需发 1 份定稿，跨室开销很小；
  - **DP（数据并行）** + **Ring-AllReduce**：各团队同时翻不同的书，每晚围成一圈顺时针传小纸条汇总词典笔记（每人只需收发近 2 份数据，不管圈里有多少人带宽都稳满！）。
- **16 行零依赖可跑玩具**（10 行验证 4 卡 Ring-AllReduce 顺时针接力精确求和与单卡通信量公式）：

```python
# 4 张卡各自持有长度为 4 的向量，分成 4 块做 Ring-AllReduce
ranks = [[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400], [1000, 2000, 3000, 4000]]
N = len(ranks)
sent_elems = 0
# 阶段 1: Scatter-Reduce (N-1 步) + 阶段 2: AllGather (N-1 步)
for step in range(N - 1):
    msgs = [ranks[r][(r - step) % N] for r in range(N)]
    for r in range(N): ranks[r][(r - step - 1) % N] += msgs[(r - 1) % N]
    sent_elems += 1
for step in range(N - 1):
    msgs = [ranks[r][(r - step + 1) % N] for r in range(N)]
    for r in range(N): ranks[r][(r - step) % N] = msgs[(r - 1) % N]
    sent_elems += 1

print(f"所有卡完全一致: {ranks[0]} (每卡发送 {sent_elems} 块 == 2*(N-1)/N * 4 = {2*(N-1)} 块!)")
```

- **进入本节前记住这 3 个词**：
  1. **Ring-AllReduce**：拆成 `Scatter-Reduce + AllGather` 两段，大张量下单卡通信量恒为 $2\frac{N-1}{N}\Psi$（带宽最优）；
  2. **Column + Row Parallel（Megatron TP）**：第一层列切直接过逐元素 GeLU（零通信），第二层行切后只做 1 次 AllReduce；
  3. **1F1B 流水线气泡**：按层切分产生的首尾空闲时间占比 $\frac{p-1}{m+p-1}$，靠加大 Micro-batch $m$ 压扁。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：跨机开 `TP = 16` 虽然 IB 慢了点，但只要把 Batch Size 调得足够大就能像 FSDP 一样把通信藏住。 | **完全不可能！** 在 TP 的计算-通信重叠公式里，$T_{\text{comp}} \propto b s h d_{\text{ff}} / t$ 与 $T_{\text{comm}} \propto b s h$ 中的 **$b$ 和 $s$ 被精确消去**！能否藏住只取决于模型隐藏维宽度与硬件算力带宽比 $t_{\max} \approx 1.5 d_{\text{ff}} / (C_{\text{gpu}} / W_{\text{link}})$，加大 Batch 丝毫救不了跨机 TP。 |
| **误区 2**：1F1B 流水线调度比 GPipe 高级，能把理论气泡率 $\frac{p-1}{m+p-1}$ 直接砍半。 | 标准 1F1B 与 GPipe 的**理论气泡率公式一模一样**！1F1B 真正的神来之笔是把 Stage 0 的峰值激活显存从 **$O(m)$ 压降到 $O(p)$**，从而允许你放心拉大 $m \ge 4p$ 来间接压扁气泡；真正直接砍气泡的是 **Interleaved 1F1B**（除以 $v$）与 **ZeroBubble / DualPipe**。 |
| **误区 3**：开启 Sequence Parallelism（SP）会在每层前后新增额外通信，拖慢训练速度。 | **总通信量一字节都没变！** SP 只是把原本 RowParallel 出口的 1 次 `AllReduce`（$2\frac{t-1}{t}\Psi_{\text{act}}$）拆成出口的 `ReduceScatter`（$\frac{t-1}{t}$）与下层入口的 `AllGather`（$\frac{t-1}{t}$），白嫖零额外通信就消灭了 LayerNorm/Dropout/Residual 区的全部重复激活显存。 |
| **误区 4**：开启 Full Activation Checkpointing 后 GPU 算力更忙了，因此 MFU 会变高。 | 开启重计算提升的是 **HFU（硬件 FLOPs 利用率，按 $8ND$ 算）**，但有效模型产出仍严格按 **$6ND$** 核算 **MFU**！重计算让单步墙钟时间延长约 25%–33%，如果显存本就够用却盲开重计算，真实 MFU 反而会暴跌。 |
| **误区 5**：把 3D 并行中的 `PP` 与 `ZeRO-3` 强强联合，显存最省、速度最快。 | 经典反模式！PP 为了压气泡需要 $m \ge 4p$ 个 Micro-batch（如 $m=32$），叠加上 ZeRO-3 “算完即扔权重”会在**同一个 Step 内被迫反复执行 32 次全网权重 `AllGather`**，通信直接爆炸。工业黄金组合是 **`TP+SP + PP + ZeRO-1`**（或设 `PP=1` 走纯 FSDP2/HSDP）。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

用第一性原理算一笔硬账：训练一个 **70B Dense 模型（如 Llama-3-70B）** 过 **15T Tokens**，所需总浮点运算量为 $C \approx 6 N D = 6 \times 70\times 10^9 \times 15\times 10^{12} = \mathbf{6.3 \times 10^{24}\text{ FLOPs}}$。
- **算力墙**：单张 H100 SXM（按 45% 实测 MFU $\approx 445\text{ TFLOPS}$ 计）连续满载要算 **449 年**！即便扩展到 2,048 张 H100，仍需近 80 天。
- **显存墙**：70B 的 BF16 + AdamW 静态显存高达 $16 \times 70\text{B} = \mathbf{1.12\text{ TB}}$，是单张 80GB H100 的 **14 倍**。
- **互联带宽断层**：现代集群存在高达 **$18\times$ 的机内/机间带宽悬崖**（机内 NVLink 双向 $900\text{ GB/s}$ vs 跨机单口 400G IB $50\text{ GB/s}$）。3D 并行的终极艺术，就是把**不同通信频次与数据量的并行维度精准映射到对应的硬件互联层级**：

```mermaid
flowchart TD
    CLUSTER["大规模 GPU 集群 (例如 64 卡 = 8 机 x 8 卡)"] --> INTRA["机内 NVLink 域 (双向 900 GB/s)"]
    CLUSTER --> INTER["机间 InfiniBand 域 (单口 50 GB/s)"]

    INTRA --> TP["Tensor Parallelism (TP <= 8) + SP"]
    TP --> TP_NOTE["每层前反向共 4 次高频率 AllReduce / RS+AG"]

    INTER --> PP["Pipeline Parallelism (PP)"]
    INTER --> DP["Data Parallelism (DP / ZeRO-1/2 / HSDP)"]
    PP --> PP_NOTE["仅 Stage 边界点对点 P2P 传激活 (极低带宽需求, 控气泡)"]
    DP --> DP_NOTE["每步反向梯度分桶异步 Ring/Tree AllReduce (可与计算重叠)"]
```

## 2. 核心原理深挖

### 2.1 集合通信 5 大原语与 Ring-AllReduce 严格推导

设通信域包含 $N$ 张 GPU，每卡待通信张量大小为 $\Psi$ 字节，5 大 NCCL 核心原语的单卡发送/接收总字节数如下：

| 集合通信原语 | 语义（每卡输入 $\to$ 每卡输出） | 单卡最优发送字节数 | 典型应用场景 |
| :--- | :--- | :---: | :--- |
| **`Broadcast`** | Root 1 份数据发给全部 $N$ 卡 | $\Psi$（流水树/环） | 权重初始化同步 |
| **`ReduceScatter`** | $N$ 卡各有 $\Psi$，归约求和后每卡只拿 $\frac{1}{N}$ 分片 | $\frac{N-1}{N}\Psi$ | ZeRO-1/2/3 梯度归约、SP 入口 |
| **`AllGather`** | 每卡持有 $\frac{1}{N}\Psi$，拼接后每卡拿齐完整 $\Psi$ | $\frac{N-1}{N}\Psi$ | ZeRO-3 权重收集、SP 出口 |
| **`AllReduce`** | $N$ 卡归约求和并让每卡都拿到完整结果（`= RS + AG`） | **$2\frac{N-1}{N}\Psi$** | DDP 梯度同步、Megatron TP |
| **`All-to-All`** | 每卡把数据按目标卡切 $N$ 份，互相精准投递 | $\frac{N-1}{N}\Psi$ | DeepSpeed Ulysses、MoE EP |

**Ring-AllReduce 通信量与耗时严格推导**：
将 $N$ 张卡逻辑连成单向环，并把每卡大小为 $\Psi$ 的张量切成 $N$ 等份（每份 $\Psi / N$）：
1. **阶段一：Scatter-Reduce（共 $N-1$ 步）**：第 $k$ 步每张卡把 1 个分片发给顺时针下游、同时从上游接收 1 个分片并累加到本地对应分片。经过 $N-1$ 步，每张卡上恰好各有 1 个分片集齐了全部 $N$ 卡的完整求和结果。单卡发送总量 $= (N-1)\frac{\Psi}{N}$。
2. **阶段二：AllGather（共 $N-1$ 步）**：每张卡把自己那份已归约完成的终极分片沿环顺时针接力转发 $N-1$ 步（不再相加，直接覆盖）。结束后每张卡集齐全部 $N$ 份终极分片。单卡发送总量 $= (N-1)\frac{\Psi}{N}$。

合并两阶段，设单跳网络延迟为 $\alpha$、单向链路带宽为 $B$，则每卡总发送字节数与总耗时为：

$$
V_{\text{ring}} = 2 \cdot \frac{N-1}{N} \cdot \Psi, \qquad T_{\text{ring}} = 2(N-1)\alpha + 2\frac{N-1}{N}\frac{\Psi}{B}
$$

> **带宽最优 vs 延迟痛点**：大张量（$\Psi$ 很大）时，$T_{\text{ring}} \approx \frac{2\Psi}{B}$ 与卡数 $N$ 几乎无关（**带宽最优**，每条链路全程满载）；但在超大集群（如 $N=1024$）或小张量通信时，跳数项 $2(N-1)\alpha$ 线性爆炸！因此 NCCL 在大节点数下会自动切换至 **Double Binary Tree（双二叉树）AllReduce**，保持带宽最优同时把延迟从 $O(N)$ 压到 **$O(\log N)$**。

### 2.2 Megatron-LM Tensor Parallelism（TP）与 Sequence Parallelism（SP）

**TP（张量并行）** 将单个矩阵乘沿内部维切开。以 Transformer 的两层 MLP $Y = \operatorname{GeLU}(XA)B$（2-way TP）为例：
- 第一层 **列切（ColumnParallel）**：按列切分权重 $A = [A_1,\; A_2]$，输入 $X$ 广播到各卡，各卡独立算 $Z_i = \operatorname{GeLU}(X A_i)$。因为 $\operatorname{GeLU}$ 是**逐元素（Element-wise）非线性函数**，满足 $\operatorname{GeLU}([X A_1, X A_2]) = [\operatorname{GeLU}(X A_1), \operatorname{GeLU}(X A_2)]$，**中间完全无需通信！**
- 第二层 **行切（RowParallel）**：按行切分权重 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$，各卡各自乘出部分和 $Y_i = Z_i B_i$，最后做 **1 次 `AllReduce`** 即得精确结果：

$$
Y = Y_1 + Y_2 = \operatorname{GeLU}(X A_1) B_1 + \operatorname{GeLU}(X A_2) B_2
$$

- **为什么绝对不能反过来“先行切再列切”？** 若第一层就行切，产出的是部分和 $XA = X_1 A_1 + X_2 A_2$，因 $\operatorname{GeLU}(u+v) \neq \operatorname{GeLU}(u)+\operatorname{GeLU}(v)$，被迫在 $\operatorname{GeLU}$ 前立刻插一次 `AllReduce`，直接让通信次数翻倍！
- 同理，Multi-Head Attention 天然按 **Head 维列切 $W_Q, W_K, W_V$**、**行切输出投影 $W_O$**。于是每个 Transformer 层前向仅需 **2 次 `AllReduce`**（Attention 后 1 次、MLP 后 1 次），反向也需 **2 次 `AllReduce`**（对应列切入口的输入梯度汇总），每层单卡通信量共 $8 \frac{t-1}{t} b s h$ 字节（BF16）。由于通信严丝合缝卡在关键路径上，**TP 几乎总是锁死在单机 8 卡 NVLink 域内（$t \le 8$）**。
- **Sequence Parallelism（SP，Korthikanti et al.）**：纯 TP 中，LayerNorm、Dropout 和残差连接处的激活并未切分，在 $t$ 张 TP 卡上完整重复存了 $t$ 份！SP 将非 TP 区域的激活沿**序列长度维 $s$ 切成 $s/t$**，并巧妙地把原本的 `AllReduce` 拆为 RowParallel 出口的 **`ReduceScatter`** 与 ColumnParallel 入口的 **`AllGather`**——**总通信量一字节没变**，却消灭了全部重复激活显存！

### 2.3 Pipeline Parallelism（PP）与气泡率公式推导

当跨机扩展无法继续拉大 TP 时，**PP（流水线并行）** 把 $L$ 层按深度切给 $p$ 个 Stage（每 Stage 负责 $L/p$ 层），Stage 之间仅做轻量点对点 **P2P 激活传值**（每次仅 $2 b s h$ 字节），极其友好地跨越低速跨机网络。

设一个全局 Batch 被切为 $m$ 个 Micro-batch，每个 Micro-batch 前向耗时 $t_f$、反向耗时 $t_b$：
- **GPipe（先跑完 $m$ 个 Forward 再跑 $m$ 个 Backward）**：总耗时 $(m + p - 1)(t_f + t_b)$，有效算力时间 $m(t_f + t_b)$，**空闲气泡率（Bubble Fraction）** 为：

  $$
  F_{\text{bubble}}^{\text{GPipe / 1F1B}} = \frac{(p - 1)(t_f + t_b)}{(m + p - 1)(t_f + t_b)} = \frac{p - 1}{m + p - 1}
  $$

  痛点：必须同时把全部 $m$ 个 Micro-batch 的前向激活囤在显存里，峰值激活显存为 **$O(m)$**！
- **1F1B（One Forward One Backward，Megatron-LM）**：热身阶段仅填充 $p$ 个 Micro-batch，进入稳态后“做完 1 个 Forward 立刻做 1 个 Backward 并马上释放对应激活”。**理论气泡率与 GPipe 完全相同**，但它把峰值激活显存从 $O(m)$ 压降到了 **$O(p)$**（让我们可以放心调大 $m \ge 4p$ 把气泡压到 $<20\%$！）。
- **Interleaved 1F1B（虚拟流水线，每张卡分摊 $v$ 个非连续层块）**：气泡率直接缩小至约 $1/v$，代价是 P2P 通信次数增加 $v$ 倍：

  $$
  F_{\text{bubble}}^{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1}
  $$

- **ZeroBubble / DualPipe 前沿思路**：把反向计算拆解为 **输入梯度 $B$**（处于流水线关键路径，下游等它）与 **权重梯度 $W$**（不依赖后续 Stage，可随时塞进空泡里执行！），可将气泡率压低至接近 0%。

### 2.4 MFU 计算公式与 3D 并行黄金配比原则

评估整个分布式集群真实训练效率的行业统一标尺是 **MFU（Model FLOPs Utilization）**：以 Dense 模型理论有效计算量 $6 N D$（前向 $2ND$ + 反向 $4ND$；注意即便开了激活重计算实际算了 $8ND$，分子仍严格按 $6ND$ 计，避免“浪费算力刷高指标”）除以硬件理论峰值算力：

$$
\text{MFU} = \frac{6 \cdot N_{\text{params}} \cdot \text{Tokens/s}}{\text{Num\_GPUs} \times \text{Peak\_FLOPS}_{\text{BF16}}}
$$

（长序列 $s \ge 8\text{K}$ 时，需在分子加上 Attention 项 $12 \cdot L \cdot h \cdot s^2$ / 序列）。工业界优秀 Dense 3D 并行训练 MFU 通常在 **40%–55%**（H100 集群）。**3D 配比四步法**：① 先定 **TP+SP $\le 8$**（吃满单机 NVLink，优先放下模型与激活）；② 仍放不下则跨机上 **PP**（同时保持 $m \ge 4p$ 或开 Interleaved 控气泡）；③ 其余全部给 **DP + ZeRO-1/2**（或机内 FSDP2），通过 Gradient Bucketing 与反向计算异步重叠；④ 若激活仍爆，再叠加 Selective Checkpointing。

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

让我们亲手为 **64 张 80 GB H100 SXM（8 机 × 8 卡，机内 NVLink 单向 $450\text{ GB/s}$，跨机单口 400G IB 有效 $45\text{ GB/s}$，单卡峰值 $989\text{ TFLOPS}$ / 有效 $500\text{ TFLOPS}$ BF16）** 全参训练 **Llama-3-70B（$\Psi=70\text{B}, L=80, h=8192, d_{\text{ff}}=28672, a=64, n_{\text{kv}}=8$，Global Batch = 64 条 × 4096 = 262,144 Tokens）** 做一次完整的 3D 并行定量规划与 MFU 对账：

1. **第一步：校验 TP 上限与通信账本**
   - 机内 NVLink 算力带宽比 $\alpha_H^{\text{NVL}} = 500\text{T}/450\text{G} = 1,111\text{ FLOPs/B}$ $\Rightarrow t_{\max}^{\text{NVL}} \approx 1.5 \times 28672 / 1111 = \mathbf{38.7} \gg 8$；
   - 跨机 IB 算力带宽比 $\alpha_H^{\text{IB}} = 500\text{T}/45\text{G} = 11,111\text{ FLOPs/B}$ $\Rightarrow t_{\max}^{\text{IB}} \approx \mathbf{3.87} < 16$；
   - 结论铁律：**锁死 `TP = 8` + `SP` 在单机 NVLink 域内！** 单卡每层前反向 4 次 TP/SP 通信总字节（$b=1, s=4096$）：

     $$
     V_{\text{TP/layer}} = 16 \cdot \frac{7}{8} \cdot 1 \cdot 4096 \cdot 8192 = \mathbf{469.8\text{ MB/layer}}
     $$

     在 $450\text{ GB/s}$ NVLink 上仅耗 **$1.04\text{ ms/layer}$**，相比该层单卡约 $5.8\text{ ms}$ 的前反向计算占比不到 18%（且反向 $dX$ 通信可进一步藏在 $dW$ GEMM 背后压至 ~10%！）。

2. **第二步：选定 `PP = 4 (Interleaved v = 2)` + `DP = 2 (ZeRO-1)` 与静态显存对账**
   - 总静态显存 $16\Psi = 1,120\text{ GB}$；
   - 每卡权重 + 梯度（经 `TP=8, PP=4` 切分 32 份）：$4\Psi / 32 = 280 / 32 = \mathbf{8.75\text{ GB}}$；
   - 每卡 AdamW 优化器状态（经 `TP*PP*DP = 64` 路 ZeRO-1 全切）：$12\Psi / 64 = 840 / 64 = \mathbf{13.13\text{ GB}}$；
   - **单卡静态合计仅 `21.88 GB`**，为 80 GB H100 留出足足 58 GB 激活与缓冲空间！

3. **第三步：流水线气泡率、首尾不均修正与 MFU 核算**
   - 每个 DP 副本分担的 Micro-batch 数量：$m = G / (DP \times b) = 64 / (2 \times 1) = \mathbf{32}$；
   - 普通 1F1B 气泡率：$\frac{p-1}{m+p-1} = \frac{3}{32+3} = 8.57\%$；
   - 开启 **Interleaved 1F1B ($v=2$)**（每卡挂 2 个间隔的 10 层块）：气泡率直接腰斩至 $\frac{3}{2\times 32 + 3} = \mathbf{4.48\%}$！
   - **Stage 0 激活峰值校验**：1F1B 稳态下 Stage 0 最多同时挂 $p=4$ 个 Micro-batch 的未释放激活（而 Stage 3 仅挂 1 个），且 Stage 0 多出 128K Embedding、Stage 3 多出 128K LM-Head；工程上把 80 层按 `[19, 21, 21, 19]` 非均匀配层防止首尾 Stage 成为木桶！
   - **端到端 MFU 对账**：单个 Global Step 总有效 FLOPs = $6 \times 70\text{B} \times 262{,}144 = \mathbf{1.101 \times 10^{17}\text{ FLOPs}}$。若实测单步墙钟耗时为 **$3.45\text{ s}$**（即 $75,984\text{ tok/s}$），则集群真实 MFU 为：

     $$
     \text{MFU} = \frac{1.101 \times 10^{17} / 3.45}{64 \times 989 \times 10^{12}} = \mathbf{50.4\%}
     $$

     若此处误开了 Full Checkpointing 导致单步变慢到 $4.45\text{ s}$，虽然 HFU 看似涨到 `52.1%`，真实 MFU 会立刻跌至 **39.1%**！

### 2.6 3D/5D 并行拓扑映射决策树与权衡矩阵

```mermaid
flowchart TD
    START["给定集群卡数 N, 拓扑与目标模型规模 Psi"] --> Q1{"单机 8 卡 FSDP2 / ZeRO-3 能否装下静态 + 激活?"}
    Q1 -->|"能 (如 7B-32B Dense)"| HSDP["首选 HSDP (机内 FSDP2 + 机间 DDP)<br/>0 流水线气泡, 代码最简, 高 MFU"]
    Q1 -->|"不能 (如 70B-405B Dense)"| Q2["先设 TP = 8 + SP 严格锁死在机内 NVLink 域<br/>(绝不跨 IB 做 TP!)"]
    Q2 --> Q3{"模型按 TP=8 切分后仍放不下或序列超长 (>=64K)?"}
    Q3 -->|"超长序列激活主导"| CP["引入 Context Parallelism (机内 Ulysses / 机间 ZigZag Ring)"]
    Q3 -->|"模型层数/权重主导"| PP["跨机引入 PP (Interleaved 1F1B, 保 m >= 4p)<br/>首尾 Stage 少排 1-2 层防 Embedding/Head 木桶"]
    CP --> DP["剩余全部节点给 DP + ZeRO-1 (DistributedOptimizer)<br/>严禁 PP 叠 ZeRO-3; 梯桶异步重叠"]
    PP --> DP
```

| 并行轴 | 最佳部署互联域 | 切分对象 | 通信原语 | 主要性能瓶颈 / 调优死穴 |
| :--- | :--- | :--- | :--- | :--- |
| **TP + SP** | 机内 NVLink ($\le 8$) | 单层权重 + 全部激活 | `AllGather` + `ReduceScatter` | 通信卡在关键路径且无法靠大 Batch 摊薄 |
| **PP (1F1B / VPP)** | 跨机 IB/RoCE | 模型层深度 | 轻量 P2P `Send/Recv` | 小 $m$ 气泡大；Stage 0 挂 $p$ 份激活易 OOM；首尾词表不均 |
| **DP + ZeRO-1/2** | 跨机 IB/RoCE | 优化器 / 梯度 | 步末分桶 `RS + AG` | 步内无通信，梯度累积 $m$ 越大通信越隐形 |
| **ZeRO-3 / FSDP2** | 机内 NVLink（跨机需大 $B_{\text{local}}$） | 参数 + 梯度 + 优化器 | 逐层 `AG` + `RS` | 严禁叠加大 $m$ 的 PP；跨机小 Batch 必露通信气泡 |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：手写 Ring-AllReduce 与 1F1B 流水线在小张量下运行正常，张量放大到 16 MB 后全集群永久死锁（Hang）！
- **现场症状**：单元测试用 1 KB 张量跑 4 进程 Ring-AllReduce 与 P2P 1F1B 一切正常；一上真实 16 MB 梯度张量，所有进程瞬间卡死在 `dist.send()` 处直到 NCCL 30 分钟 Watchdog 超时崩溃。
- **排查根因**：代码里写了同步阻塞的 `dist.send(x, dst=right); dist.recv(buf, src=left)`！小张量（< Eager 阈值 ~64 KB）直接拷贝进内核 Socket/RDMA Eager 缓冲立即返回，掩盖了死锁；张量超过 Rendezvous 阈值后，`send` 必须死等对端调用 `recv` 才返回——环上所有卡全卡在 `send`，形成经典 **环形通信死锁**！
- **根治方案**：① 所有双向/环形 P2P 通信统一使用 **`dist.batch_isend_irecv([P2POp(isend, ...), P2POp(irecv, ...)])`** 一次性原子提交，或按奇偶 Rank 交错收发（偶数先发后收、奇数先收后发）；② CI 单测强制同时测 `1 KB` 与 `32 MB` 两种载荷尺寸。

#### 事故二：70B 模型 4-Stage 1F1B 训练（80 层均分每 Stage 20 层），Stage 1/2 显存才占 52 GB，Stage 0 却反复 OOM！
- **现场症状**：`TP=8, PP=4` 均分 80 层，按平均显存算每卡宽裕剩 28 GB；但一开跑 `Rank 0..7`（Stage 0）立刻 OOM 崩掉，而 Stage 1/2/3 远未触顶。
- **排查根因**：双倍不对称叠加在 Stage 0 上：① 1F1B 热身阶段 Stage 0 必须同时挂住 **$p = 4$ 个 Micro-batch 的前向激活**（而 Stage 3 只挂 1 个）；② Stage 0 额外背负了 128K 大词表 `Embedding` 权重与输入预处理，而 Stage 3 背负了 `LM-Head` + Cross-Entropy 峰值！
- **根治方案**：采用 **非均匀分层配比（Uneven Pipeline Splitting）**，将 `[20, 20, 20, 20]` 调整为 `[18, 22, 22, 18]`（Megatron-LM 支持 `--decoder-first-pipeline-num-layers` / `--decoder-last-pipeline-num-layers`），并在必要时仅对 Stage 0 开启 Selective Checkpointing，完美削平显存木桶。

#### 事故三：开启 Sequence Parallelism（SP）后，70B 模型验证集 Loss 跑了 5,000 步比单机基准高出 0.08 且梯度逐渐漂移！
- **现场症状**：手改框架加入 Megatron SP 后吞吐与显存双双达标，前 500 步 Loss 看起来也在降，但 5,000 步后发现与单卡对照存在不可忽视的收敛退化。
- **排查根因**：核对参数检查点发现同一 TP 组内 8 张卡上的 `RMSNorm.weight` 参数居然**各自越走越偏、彼此不再相等**！因为在 SP 模式下，每张卡的 `RMSNorm` 只处理了本地 $s/8$ 切片的 Token，反向算出的 `RMSNorm.weight.grad` 仅是局部 $1/8$ 梯度；工程实现漏掉了在 `optimizer.step()` 前对所有标有 `sequence_parallel=True` 的参数梯度补做一次跨 TP 域的极小 `AllReduce`！同时排查还抓出 `RowParallel` 中把 `bias` 误加在了 `AllReduce` 之前导致偏置被放大了 `8×`。
- **根治方案**：① 在分布式单元测试中固化 **全参数多卡一致性断言**：每步 `opt.step()` 后核对 TP 组内所有 Replicated 参数（Norm、RowParallel Bias）误差严格 `== 0.0`，且对比 1 卡基准全模型梯度 `< 1e-4`；② 严格在 `RowParallel` 归约之后加 Bias，并注册 SP 参数梯度同步钩子。

## 3. 工程实战与最小可运行代码

下面两段脚本使用 `torch.distributed` 的 `gloo` 后端，**无需多张 GPU，在你的单卡笔记本/台式机上启动 4 个本地进程即可直接跑通**，分别手写验证 **Ring-AllReduce** 与 **Megatron-LM TP（Column + Row Parallel）** 的前向与反向梯度精确对齐！

### 代码一：单机 4 进程手写无死锁 Ring-AllReduce（与 `dist.all_reduce` 精确对齐）

```python
# save as: ring_allreduce_demo.py
import os, torch, torch.distributed as dist, torch.multiprocessing as mp


def ring_allreduce(tensor: torch.Tensor) -> torch.Tensor:
    rank, world = dist.get_rank(), dist.get_world_size()
    chunks = list(tensor.clone().chunk(world))
    left, right = (rank - 1) % world, (rank + 1) % world
    recv_buf = torch.empty_like(chunks[0])

    # 阶段 1: Scatter-Reduce (N-1 步)，每步发 1 块、收 1 块并累加
    for step in range(world - 1):
        s_idx, r_idx = (rank - step) % world, (rank - step - 1) % world
        rq, sq = dist.irecv(recv_buf, src=left), dist.isend(chunks[s_idx].contiguous(), dst=right)
        sq.wait(); rq.wait()
        chunks[r_idx] += recv_buf
    # 阶段 2: AllGather (N-1 步)，接力转发终极归约块
    for step in range(world - 1):
        s_idx, r_idx = (rank - step + 1) % world, (rank - step) % world
        rq, sq = dist.irecv(recv_buf, src=left), dist.isend(chunks[s_idx].contiguous(), dst=right)
        sq.wait(); rq.wait()
        chunks[r_idx].copy_(recv_buf)
    return torch.cat(chunks, dim=0)


def worker(rank, world):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", "29511"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(100 + rank)
    x = torch.randn(1024)
    got, ref = ring_allreduce(x), x.clone()
    dist.all_reduce(ref, op=dist.ReduceOp.SUM)
    err = (got - ref).abs().max().item()
    print(f"[Rank {rank}] Ring-AllReduce vs dist.all_reduce max_err = {err:.2e}")
    assert err < 1e-5
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
```

### 代码二：单机 2 进程手写 Megatron-LM TP 两层 MLP（含前/反向通信 Autograd 钩子）

```python
# save as: megatron_tp_mlp_demo.py
import os, torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist, torch.multiprocessing as mp


class _CopyToTP(torch.autograd.Function):
    """ColumnParallel 入口 f：前向恒等，反向 AllReduce 汇总 dX"""
    @staticmethod
    def forward(ctx, x): return x
    @staticmethod
    def backward(ctx, g):
        out = g.clone(); dist.all_reduce(out, op=dist.ReduceOp.SUM); return out


class _ReduceFromTP(torch.autograd.Function):
    """RowParallel 出口 g：前向 AllReduce 汇总部分和，反向恒等"""
    @staticmethod
    def forward(ctx, x):
        out = x.clone(); dist.all_reduce(out, op=dist.ReduceOp.SUM); return out
    @staticmethod
    def backward(ctx, g): return g


class MegatronTPMLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, world):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(d_in, d_hidden // world))   # 列切
        self.w2 = nn.Parameter(torch.empty(d_hidden // world, d_out))  # 行切

    def forward(self, x):
        return _ReduceFromTP.apply(F.gelu(_CopyToTP.apply(x) @ self.w1) @ self.w2)


def worker(rank, world):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", "29512"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(42)
    B, D, H = 8, 64, 256
    x_full, W1, W2 = torch.randn(B, D, requires_grad=True), torch.randn(D, H, requires_grad=True), torch.randn(H, D, requires_grad=True)
    target = torch.randn(B, D)
    F.mse_loss(F.gelu(x_full @ W1) @ W2, target).backward()            # 单卡基准

    tp, hs = MegatronTPMLP(D, H, D, world), H // world
    with torch.no_grad():
        tp.w1.copy_(W1[:, rank*hs:(rank+1)*hs]); tp.w2.copy_(W2[rank*hs:(rank+1)*hs, :])
    x_tp = x_full.detach().clone().requires_grad_(True)
    y_tp = tp(x_tp); F.mse_loss(y_tp, target).backward()

    errs = [(y_tp - (F.gelu(x_full @ W1) @ W2)).abs().max().item(),
            (x_tp.grad - x_full.grad).abs().max().item(),
            (tp.w1.grad - W1.grad[:, rank*hs:(rank+1)*hs]).abs().max().item(),
            (tp.w2.grad - W2.grad[rank*hs:(rank+1)*hs, :]).abs().max().item()]
    print(f"[Rank {rank}] err_y={errs[0]:.2e} | err_dX={errs[1]:.2e} | err_dW1={errs[2]:.2e} | err_dW2={errs[3]:.2e}")
    assert max(errs) < 1e-5
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2,), nprocs=2, join=True)
```

**预期定量输出对照表（单机多进程精确对齐 + 64×H100 70B 方案对比）**：

| 验证场景 / 配置 | 核心观测指标 | 预期精确结果 | 工程判据解读 |
| :--- | :--- | :---: | :--- |
| **`ring_allreduce_demo.py`** (4 进程) | `max_err` vs `dist.all_reduce` | **$< 10^{-6}$** | 每卡严格发送 $2\frac{3}{4}\Psi = 1.5\Psi$，零阻塞死锁 |
| **`megatron_tp_mlp_demo.py`** (2/4 进程) | `err_y, err_dX, err_dW1, err_dW2` | **全部 $< 10^{-5}$** | 验证前向 1 次 `AR` + 反向 1 次 `AR` 与单卡完全等价 |
| **64×H100 70B：`TP=8, PP=4 (v=2), DP=2 + Z1`** | 静态显存 / 气泡率 / 预期 MFU | `21.9 GB` / `4.5%` / **`48%–54%`** | 机内吃满 NVLink、跨机极轻 P2P+低频 Z1，经典高稳配方 |
| **64×H100 70B：`TP=16, PP=2, DP=2`** (反例) | 跨机 TP 通信暴露 | MFU 暴跌至 **`< 22%`** | 跨机 IB 无法被大 Batch 掩盖，违反 TP 拓扑铁律 |
| **64×H100 70B：`TP=8, PP=4, DP=2 + Z3`** (反例) | 单步反复重拉参数 | 跨机通信暴涨 $32\times$ | `PP + ZeRO-3` 灾难组合，线上严禁出现 |

**分布式 3D 并行上线前 8 项工程检查清单**：
1. 跑 `nccl-tests`（`all_reduce_perf` / `sendrecv_perf`）核验机内 NVLink（~380–450 GB/s）与跨机 IB（~40–45 GB/s/NIC）实测总线带宽达标后再开训；
2. 确认逻辑 `DeviceMesh` 最内层轴（TP+SP）严格落在单机 NVLink 域内（$\le 8$），跨机绝不拉 TP；
3. 为所有 P2P 环/流水通信使用 `dist.batch_isend_irecv` 或奇偶交错调度，并在 32 MB 大张量下做零死锁验证；
4. 开启 SP 时，强制验证 `RMSNorm/LayerNorm` 权重梯度在 TP 域内完成了同步归约，且 `RowParallel` Bias 严格在归约后相加；
5. 开启 PP 时保持 $m \ge 4p$（或启用 Interleaved 1F1B），并对首尾 Stage 执行非均匀配层（少放 1–2 层）消除 Embedding/LM-Head 显存与耗时偏斜；
6. 严禁同时开启大微批 PP 与 ZeRO-3；跨机大集群统一采用 `TP+SP + PP + ZeRO-1/DistributedOptimizer` 或 `PP=1` 下的 HSDP/FSDP2；
7. 核算并上报 MFU 时严格使用 $6ND$（长序列加 $12Lhs^2$）作为分子，明确区分 MFU 与重计算后的 HFU；
8. 用 `nsys` 抽样捕获 2 步集群 Trace，肉眼核对反向 $dX$ 通信是否与 $dW$ GEMM 重叠、DP 梯度桶是否与反向重叠。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

分布式训练三大圣经——**Hugging Face *The Ultra-Scale Playbook***（5D 并行全景实战与重叠排障手册）、**Google DeepMind `jax-ml/scaling-book`**（$\alpha$-$\beta$ 通信模型与 TP/FSDP 临界点屋顶线）、**`bojieli/ai-infra-book` × `Stanford CS336`**（每层精确通信字节账本与 MFU/HFU 核算）——看似切入角不同，实则完全收敛于一套统一的 **“硬件拓扑 → 通信原语 → 重叠临界点 → 5D 映射”** 定量法则。

#### 统一视角一：`jax-ml/scaling-book` 的 $\alpha$-$\beta$ 代价模型与 TP vs FSDP 屋顶线临界点

设链路单跳延迟为 $\alpha$、单卡有效互联带宽为 $W_{\text{link}}$（$\beta = 1/W_{\text{link}}$）、GPU 实测有效 BF16 算力为 $C_{\text{gpu}}$、单卡算力带宽比为 $\alpha_H = C_{\text{gpu}} / W_{\text{link}}$（单位 $\text{FLOPs/Byte}$）：

1. **Ring vs Double Binary Tree 临界消息尺寸**：

   $$
   T_{\text{ring}}(V) = 2(N-1)\alpha + 2\frac{N-1}{N}\frac{V}{W_{\text{link}}}, \qquad T_{\text{tree}}(V) \approx 2\log_2(N)\alpha + 2\frac{V}{W_{\text{link}}}
   $$

   Ring 的带宽系数严格最优，但当集群扩大到 $N \ge 128$ 且梯度桶或激活消息 $V$ 较小时，$2(N-1)\alpha$ 延迟项碾压传输项，NCCL 会自动切向 **Double Binary Tree**，将延迟从 $O(N)$ 压到 $O(\log N)$。
2. **TP 通信-计算重叠临界上限（与 FSDP 的本质反差！）**：
   回顾前置节点 [train-memory-zero](/notes/04-ai-infra-advanced/train-memory-zero/)，FSDP / ZeRO-3 的重叠门槛是 **单卡本地 Token 批大小 $B_{\text{local}} \ge \frac{C_{\text{gpu}}}{W_{\text{link}}}$**（只要增大 Batch 就能藏住通信）。而 **Tensor Parallelism（TP）呈现出截然相反的物理规律**：对一层标准 SwiGLU MLP（隐藏维 $h$、中间维 $d_{\text{ff}}$，前向 3 次矩阵乘总计 $6 b s h d_{\text{ff}} / t$ FLOPs），前向 TP `AllReduce`（或 SP 下的 `AG + RS`）每卡通信量为 $2\frac{t-1}{t}\cdot 2bsh \approx 4bsh$ Bytes。令计算时间 $\ge$ 通信时间，**批大小 $b$ 与序列长 $s$ 竟然同时消去！**

   $$
   T_{\text{comp}}^{\text{TP}} \ge T_{\text{comm}}^{\text{TP}} \;\Longleftrightarrow\; \frac{6 b s h d_{\text{ff}}}{t \cdot C_{\text{gpu}}} \ge \frac{4 b s h}{W_{\text{link}}} \;\Longleftrightarrow\; t_{\max} \approx \frac{1.5 \cdot d_{\text{ff}}}{C_{\text{gpu}} / W_{\text{link}}}
   $$

   代入 **Llama-3-70B**（$d_{\text{ff}} = 28672$）与 **H100 SXM**（实测 $C_{\text{gpu}} \approx 500\text{ TFLOPS}$）：
   - **机内 NVLink（$W_{\text{link}} = 450\text{ GB/s} \Rightarrow \alpha_H \approx 1111$）**：$t_{\max} \approx \frac{1.5 \times 28672}{1111} \approx \mathbf{38}$（实际取 `TP = 8` 绰绰有余！）；
   - **跨机 400G IB（$W_{\text{link}} = 45\text{ GB/s} \Rightarrow \alpha_H \approx 11111$）**：$t_{\max} \approx \mathbf{3.8}$，且因 Attention 算力比 MLP 更小，跨机开 `TP = 16` 通信必然暴雷——**你无论把 Batch 调多大都救不了跨机 TP！**
3. **拓扑感知网格映射铁律（Topology-Aware Device Mesh）**：在多机集群排布逻辑维度 `[DP, PP, CP, EP, TP]` 时，必须让**通信最密、最难被 Batch 摊薄的轴居于最内层（吃 NVLink/NVSwitch）**，把<strong>轻量点对点（PP）</strong>与<strong>低频异步可掩盖（DP/ZeRO）</strong>推到外层（走跨机 IB Fat-Tree）。

#### 统一视角二：`bojieli/ai-infra-book` × `CS336` × *The Ultra-Scale Playbook* 逐层通信总账（5D 并行）

统一核算每张 GPU 在单个 Transformer 层（参数量 $\Psi_l$、BF16 = 2B、Micro-batch $b$、序列 $s$、隐藏维 $h$、每步 $m$ 个 Micro-batch）单次完整前反向迭代中的通信字节数与重叠特性：

| 并行轴 | 通信原语与触发频次 | 单卡每层通信量（Bytes，BF16） | 显存削减对象 | 重叠诊断与 MFU 调优要点（*Ultra-Scale Playbook*） |
| :--- | :--- | :---: | :--- | :--- |
| **TP** ($t$) | 每层 2 前向 + 2 反向 `AllReduce` | $16\frac{t-1}{t} b s h$ | 权重、梯度、优化器、TP 区激活 | **卡在关键路径**：须锁死机内 NVLink，并用 `async_allreduce` 把反向 $dX$ 归约重叠在 $dW$ GEMM 期间 |
| **SP** ($t$) | 拆分为 `AllGather` + `ReduceScatter` | **严格同上（0 增量！）** | 消灭非 TP 区 `10 sbh` 重复激活 | **永远与 TP 绑定开启**；在 Hopper 上进一步做 Ring/Chunked GEMM-AG 重叠 |
| **PP** ($p, v$) | 仅 Stage 边界 P2P `Send/Recv` | 每边界仅 $4 b s h$（前+反） | 按层深度切分全部静态状态 | **气泡杀手**：保持 $m \ge 4p$；注意首尾 Stage 多出大词表 `Embedding/LM-Head`，须少排 1–2 层防木桶偏斜！ |
| **DP / ZeRO-1,2** ($d$) | 每 Step 末尾 1 次分桶 `AR` / `RS+AG` | $4\frac{d-1}{d}\Psi_l$（除以 $m$ 步摊薄！） | ZeRO-1/2 切优化器/梯度 | **最佳扩展轴**：靠 Gradient Bucketing 重叠在反向计算期间，大 $m$ 下通信几乎隐形 |
| **CP / EP** | 环传 KV / `All-to-All`（见下节） | 视序列长 $s$ 与 $K/E$ | 超长激活 / 稀疏专家权重 | 5D 扩展前沿，详见 [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) |

> **MFU vs HFU 严谨辨析（CS336 × *Ultra-Scale Playbook*）**：开启全量 Activation Checkpointing 时，硬件真实跑了 $8ND$ FLOPs（**HFU，Hardware FLOPs Utilization** 可达 55%–65%），但有效产出仍只对应 $6ND$（**MFU** 约 42%–50%）。对外汇报和横评架构时，分子**必须死守 $6ND$**（长序列加上 $12 L h s^2$），绝不可拿重计算虚增的 FLOPs 掺水！

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `NVIDIA/Megatron-LM`（`megatron/core/`）：工业界 3D 并行代码教科书

- **核心模块路径**：
  - `megatron/core/tensor_parallel/layers.py`：`ColumnParallelLinear`、`RowParallelLinear`、`linear_with_grad_accumulation_and_async_allreduce`
  - `megatron/core/tensor_parallel/mappings.py`：4 大可微集合通信原语（`_CopyToModelParallelRegion`、`_ReduceFromModelParallelRegion`、`_ScatterToSequenceParallelRegion`、`_GatherFromSequenceParallelRegion`）
  - `megatron/core/pipeline_parallel/schedules.py`：`forward_backward_pipelining_without_interleaving`（标准 1F1B）与 `forward_backward_pipelining_with_interleaving`（虚拟流水线 Interleaved 1F1B）
  - `megatron/core/distributed/distributed_data_parallel.py`：`ParamAndGradBuffer` 连续梯度桶与异步重叠
- **三大精妙底层工程机制**：
  1. **反向 $dX$ 通信与 $dW$ 计算的极致重叠（`layers.py`）**：观察 `ColumnParallelLinear` 的反向传播——它需要算两个矩阵乘：① 输入梯度 $dX_{\text{local}} = dY \cdot W_i^\top$（随后必须做跨卡 `AllReduce` 或 SP `ReduceScatter` 才能传给上一层）；② 权重梯度 $dW_i = X^\top \cdot dY$（纯本地计算，下一层并不急着等它！）。Megatron 故意**先算 $dX_{\text{local}}$**，立刻以 `async_op=True` 发射非阻塞 `AllReduce/ReduceScatter`，紧接着在同一拍直接算 **$dW_i$ GEMM**，等 $dW_i$ 算完再 `handle.wait()`——凭空把一半的 TP 反向通信直接藏进了权重梯度计算背后！
  2. **SP 与 Bias 工程不变式**：`RowParallelLinear` 在 `skip_bias_add=False` 时，必须保证 **`bias` 只在 `AllReduce` 之后加一次**（否则加在归约前会被累加 $t$ 倍）；且在开启 SP 时，LayerNorm 的权重梯度在 $t$ 张卡上各自只看到了 $s/t$ 个 Token，因此优化器步之前必须对所有 SP 层的 `LayerNorm` 权重梯度额外补一次跨 TP 域的极小 `AllReduce`（工程中极易遗漏的隐蔽 Bug！）。
  3. **1F1B 与 Interleaved 1F1B 的防死锁 P2P 调度（`schedules.py`）**：标准 1F1B 严格按三段走——① **Warmup**：Rank $r$ 先连续跑 $p - 1 - r$ 个 Forward（注意 Stage 0 最多囤 $p$ 份激活，Stage $p-1$ 只囤 1 份，这就是为何 Stage 0 往往最先 OOM！）；② **Steady 1F1B**：每做 1 次 `forward_step` 后调用融合的 `send_forward_recv_backward`（内部用 `dist.batch_isend_irecv` 奇偶交错或统一提交防止环形 P2P 死锁！），紧接着跑 `backward_step` 并立刻 `del` 释放激活引用；③ **Cooldown**：收尾剩余反向。而 **Interleaved 1F1B** 通过 `model_chunk_id` 循环切换 `set_virtual_pipeline_model_parallel_rank()`，每卡负责间隔分布的 $v$ 组层，用 $v\times$ P2P 通信换取气泡率压缩至 $\frac{p-1}{vm+p-1}$。

#### 2. `deepspeedai/Megatron-DeepSpeed`：3D 并行与 ZeRO 联姻的隐蔽陷阱

- **核心模块路径**：`megatron/training.py`（DeepSpeed Engine 桥接）、`deepspeed/runtime/pipe/engine.py` & `schedule.py`（DeepSpeed PipelineEngine）。
- **核心工程取舍（为何工业界常用 `TP + PP + ZeRO-1`，却极少用 `PP + ZeRO-3`？）**：
  - 流水线并行（PP）为了压低气泡，单 Step 必须跑 $m \ge 4p$ 个 Micro-batch（如 $m = 32$）。
  - 如果此时把 **ZeRO-3** 叠在 **PP** 上，按标准 ZeRO-3 语义“每算完一层立刻丢弃权重”，意味着单个 Step 内要对每一层反复做 **$32$ 次前向 `AllGather` + $32$ 次反向 `AllGather`**，跨机通信量暴涨几十倍，MFU 瞬间腰斩！
  - 因此 `Megatron-DeepSpeed` 与现代 Megatron-Core 集群的黄金标准是：**`TP + SP`（机内）+ `PP`（跨机切层）+ `ZeRO-1 / DistributedOptimizer`（跨 DP 域切优化器状态，仅在整 Step 末尾全部 $m$ 个 Micro-batch 梯度累积完后才做 1 次 `ReduceScatter` 与 1 次 `AllGather`！）**；若想用 ZeRO-3 / FSDP2，则干脆置 `PP = 1` 消除微批反复重拉的冲突。

---

### 4.3 核心论文精要与复现桥梁

#### 论文：Megatron-LM 系列三部曲（Shoeybi '19 / Narayanan SC '21 / Korthikanti MLSys '23）
*《Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM》*(SC 2021) & *《Reducing Activation Recomputation in Large Transformer Models》*(MLSys 2023)

- **核心问题**：如何突破单卡与单机显存算力上限，在数千张 GPU 集群上稳定高效地训练 100B–1T 参数 Transformer，同时把算力利用率维持在 50%+ 且避免长序列激活爆炸？
- **核心机制与三大里程碑公式**：
  1. **PTD-P 3D 并行协同（SC 2021）**：将张量并行（TP 锁机内）、流水线并行（Interleaved 1F1B，气泡 $\frac{p-1}{vm+p-1}$，峰值激活由 $O(m) \to O(p)$）与数据并行（DP 异步分桶）统一组合，在 3,072 张 A100 上将 1T 模型训练推至 **52% 峰值算力（502 PFLOPS）**；同时推导出 **Scatter/Gather 通信优化**，减少跨机 P2P 传输中的 TP 冗余副本（因为 TP 内 $t$ 张卡的残差激活相同，跨 PP Stage 只需每张 TP 卡发自己那 $1/t$ 切片，对端机内 NVLink 再 `AllGather`，跨机 P2P 流量直接砍成 $1/t$！）。
  2. **Sequence Parallelism + Selective Recomputation（MLSys 2023）**：精确定量单层激活 $sbh(10 + \frac{24}{t} + 5\frac{as}{ht})$，证明 SP 将 `AllReduce` 拆成 `RS + AG` 零额外通信消灭 `10` 项冗余，配合仅重算 Attention/Softmax/Dropout（消灭 $5\frac{as}{ht}$ 项），用不到 10% 额外计算换取 5× 激活显存削减，显著优于传统全量重计算（+33% 计算）。
- **单卡 / 本地复现桥梁**：
  1. 在本节点 Lab 1 的单机多进程 `gloo` 环境上，不仅对齐 `ColumnParallel + RowParallel`（含 `RowParallel` Bias 延迟加法验证），还补齐 **`LayerNorm + SP（AllGather/ReduceScatter）`** 及 **LayerNorm 权重梯度跨 TP 域同步**，验证全参数梯度与单卡误差 $< 10^{-5}$；
  2. 在 Lab 2 的 3D 并行规划器中绘出 **GPipe vs 1F1B vs Interleaved 1F1B** 的逐拍甘特图（精确统计每张卡每个时间拍的活跃激活份数 $O(m)$ vs $O(p)$ 与气泡占比），再把训练运行时的实际通信轨道交由 [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) 的 `nsys` 与 `nccl-tests` 验证是否真正重叠！

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | Hugging Face *The Ultra-Scale Playbook* | 5D 并行全配方（DP/ZeRO + TP + SP + PP 1F1B/Interleaved + CP + EP）、首尾 Stage 配层均衡、重叠排障与 MFU 调优 | [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) |
| 开源书 | `jax-ml/scaling-book` (*How to Scale Your Model*) | $\alpha$-$\beta$ 集合通信模型（Ring vs Double Binary Tree）、TP 与 Batch 无关的重叠上限 $t_{\max}$ 及拓扑感知 Device Mesh 映射 | [Scaling Book: Parallelism](https://jax-ml.github.io/scaling-book/training/) |
| 公开课 / 开源书 | `bojieli/ai-infra-book` · `Stanford CS336` | DP/TP/SP/PP 逐层精确通信字节总账、MFU ($6ND$) vs HFU ($8ND$) 严谨核算 | [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) · [Stanford CS336](https://stanford-cs336.github.io/spring2025/) |
| 奠基论文 | **Megatron-LM** (SC 2021 / MLSys 2023) | PTD-P 3D 并行、Interleaved 1F1B 气泡与显存公式、跨 PP 切片 P2P 优化、SP + 选择性激活重计算 | [arXiv:2104.04473](https://arxiv.org/abs/2104.04473) · [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) |
| 标杆源码 | `NVIDIA/Megatron-LM` (`megatron/core/`) | `layers.py` 反向 $dX$ 通信与 $dW$ 计算重叠、`mappings.py` SP 原语、`schedules.py` 防死锁 1F1B / Interleaved 调度 | [GitHub: NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) (`megatron/core/`) |
| 标杆源码 | `deepspeedai/Megatron-DeepSpeed` | 3D 并行与 ZeRO-1 协同组合、为何 `PP + ZeRO-3` 产生微批重拉冲突的架构取舍 | [GitHub: deepspeedai/Megatron-DeepSpeed](https://github.com/deepspeedai/Megatron-DeepSpeed) · [train-memory-zero](/notes/04-ai-infra-advanced/train-memory-zero/) · [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) · [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) |


## 5. 知识掌握清单
- [ ] `[L1]` 熟记 5 大 NCCL 集合通信原语（Broadcast/RS/AG/AR/All-to-All）的语义、最优通信量公式及典型使用场景
- [ ] `[L1]` 能一步步画出 Ring-AllReduce 的 Scatter-Reduce 与 AllGather 两阶段，推导出 $2\frac{N-1}{N}\Psi$ 并说出其延迟缺陷与 Tree 解法
- [ ] `[L1]` 掌握 MFU $6ND$ 公式（含长序列 Attention 项及为何开启重计算分子仍死守 $6ND$ 而非 HFU）
- [ ] `[L2]` 能解释 DDP 的 Gradient Bucketing 为什么能将反向通信隐藏在逐层反向计算之后，以及为何不可过小或过大设桶
- [ ] `[L2]` 能写出 Megatron TP（MLP 列切 + 行切、Attention 按 Head 切）的前反向 `autograd.Function` 通信钩子，并说明为何不能先行切后列切
- [ ] `[L2]` 理解 Sequence Parallelism 如何将 `AllReduce` 拆成 `ReduceScatter + AllGather` 零增通信消灭重复激活，并规避 Norm 梯度与 Bias 陷阱
- [ ] `[L2]` 能独立推导 GPipe / 1F1B 气泡率 $\frac{p-1}{m+p-1}$ 与 Interleaved 1F1B $\frac{p-1}{vm+p-1}$，明确 1F1B 省的是 Stage 0 峰值激活显存
- [ ] `[L3]` 能从算力带宽比推导 TP 重叠上限 $t_{\max} \approx 1.5 d_{\text{ff}} / (C_{\text{gpu}}/W_{\text{link}})$，解释为何加大 Batch 救不了跨机 TP
- [ ] `[L3]` 深入理解 Megatron 反向 $dX$ 通信与 $dW$ GEMM 异步重叠、ZeroBubble $B/W$ 拆解以及严禁 `PP + ZeRO-3` 叠加的底层机理
- [ ] `[L3]` 面对具体集群（卡数、显存、NVLink/IB 带宽）与模型规模，能定量设计 `(TP, SP, PP, v, DP, ZeRO)` 方案并平衡首尾 Stage 显存

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现 Ring-AllReduce 步进仿真、$\alpha$-$\beta$ 延迟公式与 Megatron TP MLP，再运行 `python scripts/run-labs.py --node nccl-3d-parallel`（`--mode bugs` 复现先行切过 GeLU 崩塌与 PCIe 延迟悬崖）。

### Kata 输入/输出验证契约

| 核心验收模块 | 输入契约 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| **Ring-AllReduce 步进仿真** | $N$ 卡张量列表 | 严格走完 $N-1$ 步 Scatter-Reduce + $N-1$ 步 AllGather，各卡结果全等且单卡发送量严格为 $2\frac{N-1}{N}\Psi$ |
| **$\alpha$-$\beta$ 延迟与 Ring/Tree 模型** | 卡数 $N$、消息体积 $\Psi$、$(\alpha, B)$ | 精确计算 $T_{\text{ring}}$ 与 $T_{\text{tree}}$，识别大集群小消息的 Tree 胜出拐点 |
| **Megatron TP MLP 验证** | 输入 $X$ 与切分权重 $W_1, W_2$ | 列切过 GeLU 零通信 + 行切后 1 次 `AllReduce`，与单卡计算误差 $< 10^{-5}$ |

### Lab 1：单机多进程 Ring-AllReduce + Megatron TP/SP 闭环验证（`./labs/lab1_ring_and_tp.py`）
1. **实验步骤**：先跑通第 3 节的 4 进程 `ring_allreduce_demo.py` 与 2/4 进程 `megatron_tp_mlp_demo.py`；随后进阶改造 `MegatronTPMLP`：① 补全 **Bias 项**的正确切分与归约（思考：`RowParallel` 的 Bias 必须在 `AllReduce` **之后**加一次，否则会被重复加 `world` 倍！）；② 在 MLP 入口加一层 `LayerNorm` 并改造为 **Sequence Parallelism**（入口 `AllGather` 替代 `_CopyToTP`，出口 `ReduceScatter` 替代 `_ReduceFromTP`），验证前向与全梯度误差 `< 1e-5`。
2. **预期量化验证**：2 进程与 4 进程下，`err_y`、`err_dX`、`err_dW1`、`err_dW2`、`err_bias` 全部 **$< 10^{-5}$**。
3. **常见踩坑点**：① **死锁**：手写 Ring-AllReduce 若直接调用阻塞式 `dist.send()` 再 `dist.recv()`，所有进程同时卡在 `send` 上必然死锁！必须用非阻塞 `irecv` + `isend` 配对再统一 `.wait()`；② Windows 上 `torch.distributed` 仅支持 `gloo` 后端（不支持 `nccl`），实验张量放 CPU 跑通逻辑完全等价；③ `RowParallel` 误把 Bias 放在 `AllReduce` 之前加会导致输出偏差 `world` 倍。

### Lab 2：集群 3D 并行定量规划计算器（`./labs/lab2_3d_parallel_planner.py`）
1. **实验步骤**：写一个纯 Python 规划脚本，输入模型超参（如 Llama-3-70B：$L=80, h=8192, a=64, n_{\text{kv}}=8$，FFN $28672$）、集群规格（如 64 张 80GB H100，8 机 × 8 卡，NVLink $450\text{ GB/s}$ 单向，IB $50\text{ GB/s}$ 单向）与 Global Batch Size，自动枚举所有满足 `TP * PP * DP = 64` 且 `TP <= 8` 的合法 `(TP, PP, DP, ZeRO_stage)` 配置，输出每卡静态+激活显存、PP 气泡率、TP/DP 通信耗时估算与理论 MFU 排序。
2. **预期量化验证**：对 64 卡训 70B，计算器应自动排除会 OOM 的纯 DDP 方案，并把 `TP=8, PP=2/4, DP=4/2 + ZeRO-1`（或 `TP=8, PP=1, HSDP/FSDP`）排在综合 MFU 最前列（理论 MFU $\sim 45\% \sim 55\%$）。
3. **常见踩坑点**：计算跨机 DP 梯度 `AllReduce` 带宽时，若同一台 8 卡机器上有 8 个独立 IB 网卡且每张卡只跨机同步自己对应的 TP/PP Rank，可用带宽按单口 IB（$\sim 40\text{ GB/s}$ 有效）计，切勿直接把整机 8 口加总算在单张卡上！

### 进阶挑战（Stretch Challenges）

- **`[S1]` 手写完整 `LayerNorm + SP` 并验证跨 TP 梯度一致**：在 Lab 1 的 4 进程 `gloo` 脚本中接入 `RMSNorm` + SP（`Scatter`/`Gather`）与反向跨 TP 同步 `RMSNorm.weight.grad`，验证连续运行 5 步 `AdamW` 后，4 个进程权重与单卡基准误差 `< 1e-5`。
- **`[S2]` 1F1B vs Interleaved 1F1B vs ZeroBubble 甘特图仿真器**：写一个 80 行 Python 离散时间拍模拟器，输出 `p=4, m=16` 下三种调度的 ASCII/图表甘特图、每个 Stage 在每拍持有的最大激活份数与精确气泡率。
- **`[S3]` 实现反向 $dX$ 通信与 $dW$ 计算重叠演示**：改写 `MegatronTPMLP` 的自定义 `autograd.Function`，在 `ColumnParallel` 反向先算 $dX_{\text{local}}$ 立刻发射 `dist.all_reduce(..., async_op=True)`，再算 $dW_1 = X^\top dY$ 后 `handle.wait()`，验证梯度精度丝毫不变。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 请一步步描述 $N$ 卡 Ring-AllReduce 的两阶段数据流，并推导为何每张卡总发送字节数恒为 $2 \cdot \frac{N-1}{N} \cdot \Psi$；当集群扩大到 1024 卡时 Ring-AllReduce 会暴露什么问题？**

<details><summary>参考思路与定量要点</summary>

- 将每卡 $\Psi$ 字节数据均分为 $N$ 块（每块 $\Psi/N$）：
  1. **Scatter-Reduce（$N-1$ 步）**：每步各卡向下游发 1 块、收上游 1 块并累加，结束时每卡恰好持有 1 个全局求和完成的块，单卡发 $\frac{N-1}{N}\Psi$；
  2. **AllGather（$N-1$ 步）**：每步各卡把已完成的终极块沿环转发覆盖，结束时全卡集齐全部 $N$ 块，单卡再发 $\frac{N-1}{N}\Psi$。
- 总发送（与总接收）量均为 $2\frac{N-1}{N}\Psi$，总耗时 $T = 2(N-1)\alpha + 2\frac{N-1}{N}\frac{\Psi}{B}$。
- **1024 卡痛点**：首项延迟项 $2(N-1)\alpha$ 随卡数线性暴涨（2046 跳网络延迟！），小消息下延迟彻底压垮带宽项；NCCL 对此自动切换为 **Double Binary Tree**，将跳数延迟降至 $O(\log N)$。

</details>

2. **`[L1]` 为什么 Megatron-LM 的 MLP 必须是“第一层列切 + 第二层行切”，而不能反过来？开启 Sequence Parallelism（SP）后，通信量是增加了还是减少了？**

<details><summary>参考思路与定量要点</summary>

- 若先列切 $A=[A_1, A_2]$，则各卡算出的 $[XA_1, XA_2]$ 是完整隐藏维的不同列，逐元素激活函数 $\operatorname{GeLU}$ 可在各卡本地直接独立计算，随后第二层行切相乘只需在最后做 **1 次 `AllReduce`**。若反过来先行切，第一层产出的是部分和，必须先 `AllReduce` 拼完整才能过非线性 $\operatorname{GeLU}$，通信次数直接翻倍！
- **SP 通信量完全不变**：SP 只是将原本的 `AllReduce`（$2\frac{t-1}{t}\Psi_{\text{act}}$）在时间上拆分为 RowParallel 出口的 `ReduceScatter`（$\frac{t-1}{t}\Psi_{\text{act}}$）与下一层 ColumnParallel 入口的 `AllGather`（$\frac{t-1}{t}\Psi_{\text{act}}$），两者之和精确等于原来的 `AllReduce`，却把 LayerNorm/Dropout/Residual 的激活显存硬生生砍成 $1/t$。

</details>

3. **`[L2]` 1F1B 流水线调度相比 GPipe，理论气泡率一样吗？它到底优化了什么核心指标？Interleaved 1F1B 又是用什么代价把气泡压低 $v$ 倍的？**

<details><summary>参考思路与定量要点</summary>

- **理论气泡率完全一样**：两者均为 $\frac{p-1}{m+p-1}$。
- **1F1B 核心优化的是峰值激活显存**：GPipe 必须等全部 $m$ 个 Micro-batch 前向都跑完才开始反向，Stage 0 必须同时屯 $m$ 份激活（$O(m)$）；1F1B 在热身满 $p$ 个 Micro-batch 后就一前向一反向交替释放，峰值激活显存骤降至 **$O(p)$**，从而允许安全增大 $m$ 来间接摊薄气泡！
- **Interleaved 1F1B**：让每张卡承担 $v$ 个虚拟阶段（例如每卡管间隔分布的 $v$ 组层），将流水线填充时间缩短为原来的 $1/v$（气泡率降至 $\frac{p-1}{vm+p-1}$），代价是跨 Stage 的 **P2P 通信量与通信次数同时增加 $v$ 倍**。

</details>

4. **`[L2]` 给定 64 张 80GB H100（8 机 × 8 卡，机内 NVLink 900 GB/s，机间单口 IB 50 GB/s）训练 70B Dense 模型（BF16 + AdamW），你会如何设计 `(TP, PP, DP, ZeRO)` 并给出每一步的量化理由？**

<details><summary>参考思路与定量要点</summary>

- **静态总账**：70B 模型总静态显存 $= 16 \times 70\text{B} = 1120\text{ GB}$；64 卡总显存 $= 5120\text{ GB}$。
- **第 1 步（定 TP+SP）**：设为 **`TP = 8` + 开启 `SP`**，严格锁死在单机 8 卡 NVLink 域内（绝不跨 IB 做 TP）。此时每个模型副本跨 8 卡，静态显存降为 $1120 / 8 = 140\text{ GB/卡}$（仍超单卡 80 GB，说明必须继续跨机切模型或开 ZeRO）。
- **第 2 步（定 PP 与 DP + ZeRO-1）**：剩余维度为 8 台机器，有两种顶级方案：
  - **方案 A（推荐经典 Megatron）：`TP=8, PP=4, DP=2`（开启 Interleaved 1F1B $v=2$ + ZeRO-1）** —— 每卡权重+梯度仅 $\frac{4\Psi}{32} \approx 8.75\text{ GB}$，优化器状态经 DP=2 ZeRO-1 切分后仅 $\frac{12\Psi}{64} \approx 13.1\text{ GB}$，静态合计仅 **~22 GB/卡**，留出近 58 GB 给大序列激活！取 $m \ge 32$ 时 Interleaved 气泡仅 $\frac{3}{64+3} \approx 4.5\%$，且跨机只有轻量 P2P 和低频 DP 通信。
  - **方案 B（纯 FSDP2 / ZeRO-3 风格）：`TP=8, PP=1, DP=8 + ZeRO-2/3`** —— 0 流水线气泡，每卡静态状态 $1120 / 64 = 17.5\text{ GB}$，但跨机需承担频繁的参数 `AllGather`（若 Global Batch 够大、序列够长、每层计算能完全掩盖跨机 IB 通信，亦是非常简洁的高 MFU 方案）。

</details>

5. **`[L2]` 请用公式证明：为什么跨机开 `TP = 16` 哪怕把 Micro-batch Size 和序列长度放大 10 倍，也绝对无法像 FSDP 那样隐藏通信开销？**

<details><summary>参考思路与定量要点</summary>

- 对单层 SwiGLU MLP，每卡前向计算量 $F_{\text{TP}} = \frac{6 b s h d_{\text{ff}}}{t}$，单卡 TP 通信量 $V_{\text{TP}} \approx 4 b s h$ Bytes（BF16）；
- 通信耗时 $\le$ 计算耗时等价于：

  $$
  \frac{4 b s h}{W_{\text{link}}} \le \frac{6 b s h d_{\text{ff}}}{t \cdot C_{\text{gpu}}} \;\Longleftrightarrow\; t \le \frac{1.5 \cdot d_{\text{ff}}}{C_{\text{gpu}} / W_{\text{link}}}
  $$

- **$b$ 和 $s$ 在分子分母彻底约掉！** 物理直觉是：你把输入 Batch 放大 10 倍，矩阵乘计算量确实放大 10 倍，但跨 TP 卡需要归约的中间激活 $b s h$ 也严格同步放大 10 倍，计算通信比纹丝不动。在 400G IB（$45\text{ GB/s}$）配 H100（$500\text{ TFLOPS}$）下，$t_{\max} \approx 3.8$，跨机开 `TP=16` 注定被网络锁死。

</details>

6. **`[L3]` Megatron-LM 在 `ColumnParallelLinear` 反向传播中是如何白嫖隐藏一半 TP 通信的？ZeroBubble 流水线又是靠什么核心拆解把 PP 气泡逼近 0% 的？**

<details><summary>参考思路与定量要点</summary>

- **Megatron 反向 $dX$ 通信与 $dW$ GEMM 重叠**：`ColumnParallelLinear` 反向包含两个完全独立的矩阵乘——输入梯度 $dX_{\text{local}} = dY \cdot W_i^\top$（下游前一层急着要它，且必须跨 TP `AllReduce/ReduceScatter`）和权重梯度 $dW_i = X^\top \cdot dY$（纯本地计算，只需步末优化器用）。Megatron 故意**先算 $dX_{\text{local}}$**，立刻以 `async_op=True` 发起异步跨卡归约，马上在同一拍启动本地 $dW_i$ GEMM，等 $dW_i$ 算完再 `wait()`，把反向一半 TP 通信无缝隐藏！
- **ZeroBubble 流水线的 $B / W$ 拆解**：同理，整条流水线的反向传播也被拆成两个独立块——**输入梯度 $B$**（处于跨 Stage 关键路径，前一个 Stage 必须等 $B$ 才能继续反向）和**权重梯度 $W$**（不依赖后续 Stage，随时可推迟执行！）。调度器优先连续推 $F$ 与 $B$ 消除关键路径空等，再把积攒的 $W$ 块精准填进原本的流水线尾部气泡（Cooldown/Warmup 空隙），将气泡率硬压至接近 0%（代价是略微多暂存部分激活直到 $W$ 算完）。

</details>

7. **`[Staff]` 集群架构与排障三连追问：你要在 512 张 80 GB H100（64 机 × 8 卡，机内 NVLink 450 GB/s，每机 8×400G IB 有效 45 GB/s/NIC）上预训练一个 175B Dense 模型（$L=96, h=12288, s=8192$，Global Batch = 512 条 = 4.19M Tokens），请回答三连追问：**
   - **追问 A（最优 3D 并行切分设计）**：给出你的 `(TP, SP, PP, v, DP, ZeRO)` 与跨 PP 切片 P2P 优化方案，精确核算单卡静态显存、微批数 $m$ 与理论气泡率。
   - **追问 B（实测 MFU 从预期 50% 掉到 31% 的排查思路）**：集群跑起来后没有 OOM，但 MFU 只有 31%。列出你用 `nsys` 与 NCCL 日志最先排查的 4 个高发元凶（涵盖通信、负载不均、气泡、重计算）。
   - **追问 C（跨节点 P2P 流量砍 8 倍秘技）**：在 `TP=8 + SP, PP=8` 跨机传激活时，如果 8 张 TP 卡各自都向下一 Stage 发完整激活会发生什么浪费？Megatron SC 2021 的 Scatter/Gather P2P 优化怎么一行省下 87.5% 跨机 IB 流量？

<details><summary>Staff 级三连参考架构要点</summary>

- **追问 A（512 卡 175B 精确方案）**：
  - 总静态显存 $16\Psi = 2,800\text{ GB}$；
  - 选定 **`TP = 8 + SP`**（机内 NVLink）× **`PP = 8`**（跨 8 台机，开启 **Interleaved 1F1B $v=2$ 或 $3$**，且首尾 Stage 少排 2 层做 `[10, 12, ..., 12, 10]` 平衡词表）× **`DP = 8` + `ZeRO-1 (DistributedOptimizer)`**（总计 $8\times 8\times 8 = 512$ 卡）；
  - 单卡静态显存：权重+梯度 $= 4 \times 175 / 64 = \mathbf{10.94\text{ GB}}$，优化器 $= 12 \times 175 / 512 = \mathbf{4.10\text{ GB}}$，合计仅 **$15.04\text{ GB/卡}$**！
  - 微批数 $m = 512 / (DP=8 \times b=1) = \mathbf{64}$；开启 Interleaved $v=2$ 后，理论流水线气泡仅为 $\frac{8-1}{2\times 64 + 8 - 1} = \mathbf{5.19\%}$！
- **追问 B（31% MFU 四大高发元凶分诊）**：
  1. **误开 Full Checkpointing**：单卡静态才 15 GB，若盲开全重计算白白多算 33% FLOPs 直接把 MFU 从 48% 压到 36%；
  2. **NCCL 退化或网络丢包/PFC 风暴**：查 `NCCL_DEBUG=INFO` 是否误走 PCIe/Socket 而非 GPUDirect RDMA，或存在单台掉速 Straggler 慢卡拖累全部 512 卡的步末 `AllReduce`；
  3. **首尾 PP Stage 配层失衡 / 气泡暴露**：96 层均分 12 层导致首尾加了大词表比中间慢 25%，全部中间 6 个 Stage 每拍都在干等首尾 Stage；
  4. **未开通信重叠或小桶通信**：检查 `--overlap-grad-reduce`、`--overlap-param-gather`、`--tp-comm-overlap` 是否打开，避免 DP 与 TP 通信串行暴露。
- **追问 C（跨 PP Stage 切片 P2P 省 87.5% 跨机 IB 流量）**：
  - 在纯 TP（无 SP）中，同一节点的 8 张 TP 卡持有**完全一模一样**的 Layer 出口残差激活 $X \in \mathbb{R}^{b \times s \times h}$；若 8 张卡各自通过 IB 传给下一节点，同一份数据跨机重复发了 8 遍！
  - 开启 **SP + Scatter/Gather P2P** 后，每张 TP 卡本来就只持有 $s/8$ 长度的序列切片（大小缩小 $8\times$！），跨机 IB 每张卡仅点对点发送自己那 $1/8$ 切片给下一 Stage 对应 Rank（总跨机 IB 流量直接砍掉 **87.5% / $8\times$**！），到达下一节点后再用机内超快 $450\text{ GB/s}$ NVLink `AllGather` 拼齐进 ColumnParallel——完美契合机内机间带宽剪刀差！

</details>
