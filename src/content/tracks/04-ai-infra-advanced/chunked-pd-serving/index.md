---
id: chunked-pd-serving
title: 分块预填充与 PD 分离
titleEn: Chunked Prefill & PD
stage: 算子显存层
stageEn: Kernels & Memory
stageOrder: 1
order: 3
prereqs: []
crossPrereqs: [kv-cache-phases, continuous-batching]
status: todo
deliverable: 拆解 Sarathi-Serve/DistServe 原理，在单卡实测长 Prompt 混合负载下 Chunked Prefill 对 TPOT 的改善
---

# 分块预填充与 PD 分离

> **为什么要学**：基础的 Continuous Batching（迭代级连续批处理）一旦撞上 16K–64K 长上下文请求（例如 Coding Agent 塞进整个仓库代码或长文档 RAG），单次漫长的 Prefill 会瞬间把同卡上所有正在流式输出的 Decode 用户卡死数百毫秒甚至数秒。**Chunked Prefill（分块预填充）** 与 **PD Disaggregation（预填充-解码分离）** 是现代高 Goodput 大模型推理引擎（vLLM V1 / SGLang / TensorRT-LLM / Mooncake）的两大核心架构解法。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：当一位发了整本书（16K 字）的新用户和 8 位正在流式看回答的老用户挤在同一张 GPU 上时，不切块就会让 8 位老用户集体卡死半秒；**Chunked Prefill** 把长文切成小段见缝插针，**PD 分离**则干脆开两家专卖店彻底互不打扰。
- **生活类比**：一家咖啡店只有一台咖啡机。平时 8 位老客每次只要加一小口牛奶（Decode，每次 15ms）；突然冲进来一位要现磨 160 杯团购单的大客户（16K Prefill，一口气霸占机器 350ms），8 位老客瞬间全被晾在柜台前！
  - **Chunked Prefill（分块搭便车）**：店员把 160 杯拆成每批 10 杯，每做完 10 杯顺手给 8 位老客续杯，老客几乎无感卡顿；
  - **PD 分离**：大店直接把门店拆成 **A 店（专接大团购 Prefill）** 和 **B 店（专做快速续杯 Decode）**，A 店做完底料用高速传送带（RDMA/NVLink）发给 B 店，两拨客人都拿到极致体验！
- **16 行零依赖可跑玩具**（对比混部卡死 vs 切 16 块 vs PD 分离下的并发老客 P99 卡顿）：

```python
t_dec = 18.0       # 8 条在线 Decode 每步正常耗时 (ms)
t_pre_full = 320.0 # 1 条 16K 长 Prompt 整块 Prefill 耗时 (ms)

# 1. 传统混部：第 10 步整块长 Prefill 独占 GPU，老客瞬间吃下 338ms 停顿
colocated_p99 = t_pre_full + t_dec
# 2. Chunked Prefill (切 16 块每块 1024 Tok)：每步只做 1/16 长文 + 顺带捎上 8 条 Decode
chunked_step  = t_pre_full / 16 + 4.0  # 捎带 Decode 几乎白嫖权重带宽
# 3. PD 分离：Decode 节点完全独立，零干扰！
pd_p99        = t_dec

print(f"传统混部 Colocated | 老客最惨卡顿 = {colocated_p99:6.1f} ms (严重 Generation Stall!)")
print(f"分块预填充 Chunked | 老客单步上限 = {chunked_step:6.1f} ms (卡顿暴降 {colocated_p99/chunked_step:.1f}x!)")
print(f"PD 物理分离 Disagg | 老客单步耗时 = {pd_p99:6.1f} ms (100% 零干扰!)")
```

- **进入本节前记住这 3 个词**：
  1. **Generation Stall（生成卡顿）**：长 Prefill 独占 GPU 把同卡在线 Decode 的 TPOT 砸穿数百毫秒；
  2. **Piggybacking（搭便车）**：把少量 Decode Token 拼进 Prefill Chunk 同批前向，免费白嫖权重带宽；
  3. **PD Disaggregation（预填充-解码分离）**：Prefill 与 Decode 拆到独立节点池，靠高速 RDMA 异步传 KV Cache。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：Chunked Prefill 的块大小 `chunk_size` 设得越小（如 64 或 128），Decode 越平滑、整体性能越好。 | **严重适得其反！** 切得小于硬件 Roofline 拐点 $T^*$（H100 约 295）会让 Prefill 自身退回 Memory-bound 多读 $K$ 遍权重，同时让历史 KV Cache 被重复读取 **$\frac{K}{2}P$ 倍**，长文本 TTFT 与总吞吐双双塌方！黄金区恒在 **`512–2048`**。 |
| **误区 2**：Chunked Prefill 只改变调度顺序，既不增加计算量也不增加显存带宽流量。 | 线性层 FLOPs 确实不变，但 **Attention 的历史 KV Cache 读取量呈切块数 $K$ 线性膨胀**（$R_{\text{KV}} \approx \frac{K}{2}P$）！当上下文达到 32K–128K 且分块较细时，重读 KV 的 HBM 代价非常显著，这正是超长上下文需要演进到 PD 分离的核心原因之一。 |
| **误区 3**：PD 分离架构比 Chunked Prefill 先进一代，所以只要是多机集群就应该无脑上 PD 分离。 | PD 分离高度依赖 **高带宽低延迟互联（NVLink / 400G IB RDMA）** 与 **逐层流水传输**！若跨机只有普通 100G 以太网（有效 ~10 GB/s）跑 70B 16K Prompt（5 GB KV），裸传 KV 就要平添 **400–500 ms TTFT**，反而完败给机内 Chunked Prefill！ |
| **误区 4**：压测 Chunked Prefill 时连续发送同一篇 16K 长文章，发现 TTFT 只有 40 ms，证明优化效果逆天。 | **大概率触发了 Prefix Caching / RadixAttention 作弊！** 第 2 条起直接 100% 命中前缀缓存、0 计算跳过 Prefill！测真实 Prefill 干扰必须给每条长 Prompt 头部拼接**唯一随机 UUID** 或关闭前缀缓存。 |
| **误区 5**：PD 分离上线时按 `1:1` 固定切好 Prefill 节点和 Decode 节点，就能永远稳态最优。 | 真实业务的 Input/Output 长度比随昼夜剧烈潮汐变化（白天文档 RAG 呈 `12K:256` 需 `P:D = 3:1`；夜间代码/推理 CoT 呈 `512:4K` 需 `P:D = 1:4`）；静态死配比会造成一侧排队雪崩、另一侧 GPU 大量空转，生产必须具备弹性 P/D 角色切换。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

LLM 推理的两个阶段在硬件瓶颈上呈现出**极端撕裂的物理不对称性**。以单张 **H100 SXM**（BF16 Tensor Core $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$，Roofline 拐点 $\text{AI}_{\text{ridge}} \approx 295\text{ FLOPs/Byte}$）运行 **Llama-3-8B（BF16，权重 $16\text{ GB}$）** 为例：

- **Prefill 阶段（1 条 16K Prompt）**：一次并行处理 $T = 16384$ 个 Token，总计算量 $\approx 2 \times 8\text{B} \times 16384 \approx 262\text{ TFLOPs}$，在 H100 上耗时约 **$280 \sim 350\text{ ms}$**（完全 **Compute-bound**，算力打满）。
- **Decode 阶段（$B=16$ 条并发请求，每步各生成 1 Token）**：仅处理 $T = 16$ 个 Token，总计算量仅 $0.256\text{ TFLOPs}$，但必须把整份 $16\text{ GB}$ 权重从 HBM 完整读一遍，耗时约 **$6 \sim 12\text{ ms}$**（完全 **Memory-bandwidth-bound**，算力利用率不足 5%）。

在传统 Orca / vLLM v0 的 **Prefill-Prioritized Continuous Batching** 中，只要中途插进来一条 16K Prompt，调度器就会暂停全部正在生成的 Decode 请求去跑完整 Prefill——所有在线用户的 **TPOT（Time Per Output Token）** 瞬间从 $12\text{ ms}$ 飙升到 **$350\text{ ms}$**（暴涨近 $30\times$），形成严重的 **Generation Stall（生成卡顿）**；反过来若让 Decode 插队，新请求的 **TTFT（Time To First Token）** 又会被无限饿死。

```mermaid
flowchart LR
    REQ["混合到达流量 (短 Decode 流 + 16K 长 Prompt)"] --> PROB["传统混部冲突 (Generation Stall: P99 TPOT 暴涨 20x)"]
    PROB --> S1["解法一: Chunked Prefill (Sarathi-Serve)"]
    PROB --> S2["解法二: PD 分离 (DistServe / Mooncake)"]

    S1 --> S1A["将 16K Prompt 切为固定预算 Chunk (如 512 Tok)"]
    S1A --> S1B["Piggybacking 搭便车: Decode + Chunk 同批前向"]
    S1B --> S1C["单机/中小集群高性价比 (代价: KV 重复读)"]

    S2 --> S2A["Prefill 节点池 (高算力优 TTFT)"]
    S2 --> S2B["Decode 节点池 (大并发高带宽优 TPOT)"]
    S2A -->|"KV Cache 跨机高速传输 (NVLink / RDMA)"| S2B
```

## 2. 核心原理深挖

### 2.1 线性层 Roofline 算术强度与“搭便车（Piggybacking）”的物理本质

考虑 LLM 中占比超过 85% 计算量的线性投影层 $Y = X W^\top$（权重 $W$ 采用 BF16，每参数 $2\text{ Bytes}$；输入批次包含总计 $T$ 个 Token，激活访存量在 $T \ll d$ 时远小于权重）：
- 总浮点计算量：$\text{FLOPs} = 2 \cdot \Psi_{\text{linear}} \cdot T$；
- 权重 HBM 读取字节数：$\text{Bytes} = 2 \cdot \Psi_{\text{linear}}$；
- **算术强度（Arithmetic Intensity）** 惊人地简化为批次总 Token 数 $T$ 本身：

$$
\text{AI}_{\text{GEMM}}(T) = \frac{2 \cdot \Psi_{\text{linear}} \cdot T}{2 \cdot \Psi_{\text{linear}}} = T \quad (\text{FLOPs/Byte})
$$

于是单步线性层耗时遵循清晰的 Roofline 分段函数：

$$
t_{\text{linear}}(T) = \max\left(\frac{2\Psi_{\text{linear}}}{\text{BW}_{\text{HBM}}},\; \frac{2\Psi_{\text{linear}} \cdot T}{\text{Peak}_{\text{FLOPS}}}\right)
$$

拐点 Token 数即硬件的 Roofline 拐点 $T^* = \text{Peak}_{\text{FLOPS}} / \text{BW}_{\text{HBM}}$（**RTX 4090 BF16 约 $165 \sim 330$ Tokens**，**A100 约 $156$ Tokens**，**H100 约 $295$ Tokens**）。

**Sarathi-Serve（OSDI '24）的 Piggybacking 洞察**：
当一个 Batch 里只有 $B_{\text{dec}} = 16$ 个 Decode Token 时，$T = 16 \ll T^*$，95% 的 Tensor Core 都在干等权重加载；如果我们把一条长 Prompt 切成块大小 $C = 512$ 的 **Prefill Chunk**，并把这 16 个 Decode Token 直接拼进同一个前向批次（总 $T = 512 + 16 = 528$）：
1. **对 Decode 而言**：这 16 个 Token 借用了 Prefill Chunk 的权重读取，彻底免除了独立的权重搬运开销（相当于“免费白嫖”了显存带宽！）；
2. **对延迟而言**：单次迭代的总时间被牢牢锁死在 $C \approx 512$ Token 的处理耗时内（例如 $18 \sim 30\text{ ms}$），彻底消灭了数百毫秒级的 Generation Stall！

### 2.2 Chunked Prefill 的隐藏代价：KV Cache 二次重复读

天下没有免费的午餐。将长度为 $P$ 的长 Prompt 均匀切分成 $K = \lceil P / C \rceil$ 个 Chunk（第 $k$ 块包含 $C$ 个新 Token）时，虽然**线性层 GEMM 的总 FLOPs 一点没增加**，但 **Causal Self-Attention 的 HBM 读写量发生了恶化**：

计算第 $k$ 个 Chunk（$k = 1, 2, \dots, K$）的 Attention 时，当前 $C$ 个 Query Token 必须对**之前所有 $k-1$ 个 Chunk 已经写入 HBM 的历史 KV Cache** 以及本块 KV 做注意力计算。因此整个 Prompt 完成 Prefill 累计从 HBM 读取的 KV Token 总数为：

$$
R_{\text{KV}} = \sum_{k=1}^{K} k \cdot C = \frac{K(K+1)}{2} C \approx \frac{K}{2} P
$$

- **如果不分块（$K=1$）**：借助 FlashAttention，整个序列在片上 SRAM 内完成分块归约，KV 仅需按最小 IO 扫描，且无需反复跨核函数重读历史 KV；
- **如果切得过细（例如 $P=16384, C=128 \Rightarrow K=128$）**：前面的历史 KV Cache 会被反复从 HBM 拉出 **$64$ 倍**，导致 Attention 彻底退化为显存带宽受限，**长 Prompt 自身的 TTFT 反而严重劣化**！
- **工程黄金区间**：因此 `max_num_batched_tokens`（Chunk 预算 $C$）绝非越小越好，必须在**大于硬件 $T^*$（吃满 Tensor Core）** 与 **压低单步延迟（守住 TPOT SLO）** 之间寻找 Pareto 最优点，工业界通常落在 **$C \in [512, 2048]$**。

### 2.3 Prefill-Decode 分离（DistServe, OSDI '24）与 KV 传输延迟定量计算

即使开了 Chunked Prefill，仍有两类场景无解：① **极端严格的混合 SLO**（如要求 32K Prompt 的 TTFT $< 1\text{ s}$ 同时在线流式 TPOT $< 25\text{ ms}$）；② **Prefill 与 Decode 最优并行策略天然冲突**（Prefill 希望低 TP + 大 DP 提高算力效率，Decode 希望大 Batch 或高 TP/EP 聚拢多卡显存带宽与 KV 容量）。

**PD 分离（Disaggregation）** 干脆将集群拆成独立的 **Prefill 实例池** 与 **Decode 实例池**：Prefill 实例算完首字并生成全部 KV Cache 后，通过高速互联把 KV Cache 传输给选定的 Decode 实例接管后续生成。其生死线完全取决于 **KV Cache 传输延迟 $T_{\text{xfer}}$**！

首先计算 GQA（Grouped-Query Attention）架构下单个 Token 的 KV Cache 字节数：

$$
M_{\text{KV/tok}} = 2\;(\text{K 与 V}) \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{dtype}}
$$

代入两大主流开源模型（BF16，$b_{\text{dtype}} = 2\text{ B}$）与 16K Prompt（$P = 16384$）：
- **Llama-3-8B**（$L=32, n_{\text{kv}}=8, d_{\text{head}}=128$）：$M_{\text{KV/tok}} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ B} = \mathbf{128\text{ KB/tok}}$ $\Rightarrow$ 16K Prompt KV 体积 = **$2.0\text{ GB}$**；
- **Llama-3-70B**（$L=80, n_{\text{kv}}=8, d_{\text{head}}=128$）：$M_{\text{KV/tok}} = \mathbf{320\text{ KB/tok}}$ $\Rightarrow$ 16K Prompt KV 体积 = **$5.0\text{ GB}$**；
- **DeepSeek-V3（MLA 潜空间压缩）**：每层仅存压缩后的 $d_c + d_R^k = 512 + 64 = 576$ 维，$L=61$，单 Token 仅 **$70\text{ KB/tok}$**（同等规模 GQA 的 ~1/5，极大释放了 PD 传输压力！）。

由此算出传输 16K Prompt KV 的理论下限 $T_{\text{xfer}} = \frac{P \cdot M_{\text{KV/tok}}}{\text{BW}_{\text{link}}}$：

| 互联介质 | 单向有效带宽 | Llama-3-8B（2.0 GB KV） | Llama-3-70B（5.0 GB KV） | 工程可行性评价 |
| :--- | :---: | :---: | :---: | :--- |
| **机内 NVLink (H100)** | $\sim 450\text{ GB/s}$ | **$4.4\text{ ms}$** | **$11.1\text{ ms}$** | 几乎无感，天然适合机内 P/D 异构混部 |
| **跨机 400G IB RDMA** | $\sim 50\text{ GB/s}$ | **$40\text{ ms}$** | **$100\text{ ms}$** | 配合<strong>逐层流水传输（Layer-wise Streaming）</strong>可掩盖 |
| **跨机 100G RoCE/以太网** | $\sim 12.5\text{ GB/s}$ | $160\text{ ms}$ | $400\text{ ms}$ | 明显拖累 TTFT，必须搭配 KV 量化（FP8）或 Prefix Cache 复用 |

**逐层异步流水线（Mooncake / NIXL 核心技巧）**：Prefill 无需等全部 $L$ 层算完再发整个 5 GB KV，而是算完 Layer $l$ 立刻通过 GPUDirect RDMA 异步发射 Layer $l$ 的 KV 块，同时 GPU 继续计算 Layer $l+1$。只要单层传输时间 $\le$ 单层 Prefill 计算时间，最终只暴露最后一层的传输延迟 $\frac{1}{L} T_{\text{xfer}}$！

### 2.4 Goodput 与工业选型权衡矩阵

衡量在线推理集群的终极指标不是裸吞吐（tokens/s），而是 **Goodput**：在同时满足 $\text{TTFT} \le \text{SLO}_{\text{TTFT}}$ 与 $\text{TPOT} \le \text{SLO}_{\text{TPOT}}$ 约束下的最大有效请求吞吐（req/s）。

| 架构方案 | 适用规模与硬件条件 | 优势 | 核心挑战 / 代价 |
| :--- | :--- | :--- | :--- |
| **传统 Continuous Batching** | 仅短 Prompt（$< 1\text{K}$）场景 | 调度简单、零额外 KV 读取 | 遇长 Prompt 即出现灾难性 TPOT 毛刺 |
| **Chunked Prefill（vLLM V1 默认）** | **单机 / 中小集群 / 无高带宽 RDMA** | 无需跨机传 KV、显著压平 P99 TPOT、吃满算力 | 长 Prompt 存在 KV 重复读、P/D 仍共享同一并行拓扑 |
| **PD 分离 + 逐层 RDMA** | **大规模集群 + 长上下文 + 严格双 SLO** | 彻底零干扰、P/D 可独立选硬件与 TP/EP、Goodput 最高 | 需要 400G IB/NVLink、动态调整 P:D 配比应对流量潮汐 |
| **混合形态（PD + Prefill 侧 Chunk）** | 超大生产集群（如 DeepSeek / Mooncake） | Prefill 池内防巨长请求饿死短 Prompt，Decode 池零干扰 | 调度与 Prefix Cache 路由系统复杂度最高 |

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

让我们用 **Llama-3-70B（BF16，$L=80, n_{\text{kv}}=8, d_h=128 \Rightarrow M_{\text{KV/tok}} = 320\text{ KB/tok}$）** 在 **4×H100 TP=4（聚合算力 ~2000 TFLOPS 有效、聚合 HBM 带宽 12 TB/s）** 上处理 **16K 长 Prompt（总 KV = $5.0\text{ GB}$）**，把 **Chunked Prefill KV 重复读 U 型曲线** 与 **PD 分离逐层 RDMA + P:D 配比** 算个彻底：

1. **手算一：Chunked Prefill 切块数 $K$ 对历史 KV 重复读量的精确放大**
   - 设 $P = 16{,}384$，总 KV 体积 $V_{\text{KV}} = 5.0\text{ GB}$，分别取 `C = 16384 / 2048 / 1024 / 128`：
     - **`C = 16384 (K=1, 无分块)`**：Attention 读 KV = $1 \times 5.0 = 5.0\text{ GB}$，TTFT 最短（~160 ms），但在线 Decode 老客直接吃下 **160+ ms Generation Stall**！
     - **`C = 2048 (K=8)`**：历史 KV 读取倍数为 $\frac{K+1}{2} = 4.5\times \Rightarrow 22.5\text{ GB}$（在 12 TB/s 聚合带宽下仅多花 $1.9\text{ ms}$！），而每步耗时被死锁在 ~22 ms，老客完全无感！
     - **`C = 1024 (K=16)`**：读取倍数 $8.5\times \Rightarrow 42.5\text{ GB}$（仅多花 $3.5\text{ ms}$），单步锁死在 ~14 ms，**黄金甜点区**！
     - **`C = 128 (K=128, 反例)`**：不仅跌破 H100 拐点 $T^* \approx 295$ 导致 140 GB 权重多读 128 遍（单读权重就飙到 `128 × 11.7 ms = 1,497 ms`！），历史 KV 读取倍数更是炸到 **$64.5\times = 322.5\text{ GB}$**，TTFT 恶化接近 **$10\times$**！

2. **手算二：PD 分离下 400G IB 整包传输 vs 逐层异步流水（Layer-wise Streaming）**
   - 跨机单口 400G IB 有效带宽按 $40\text{ GB/s}$ 计（TP=4 每张卡各自传自己那 $1/4$ KV 即 $1.25\text{ GB}$，走 4 口聚合可达 $160\text{ GB/s}$；此处先算单链路对齐 5.0 GB）：
     - **朴素整包传输**：等 80 层全算完再发 $5.0\text{ GB}$ $\Rightarrow$ 暴露传输延迟 = $5.0 / 40 = \mathbf{125\text{ ms}}$；
     - **逐层异步 RDMA Streaming**：每层 KV 体积仅 $5.0\text{ GB} / 80 = \mathbf{64\text{ MB}}$，单层传输仅需 $64\text{ MB} / 40\text{ GB/s} = \mathbf{1.60\text{ ms}}$；而该层 Prefill 计算耗时约 **$2.0\text{ ms} > 1.60\text{ ms}$**！因此第 $0 \dots 78$ 层传输被 100% 隐藏在计算后，最终暴露尾延迟仅剩最后 1 层 **$1.60\text{ ms}$**（立砍 **78× 传输开销**！）。

3. **手算三：不同业务画像下的最优 `Prefill : Decode` 节点配比**
   - 假设单 Prefill 节点满载产能 $R_P = 30{,}000\text{ input tok/s}$，单 Decode 节点在 `TPOT <= 35 ms` 下满载产能 $R_D = 2{,}500\text{ output tok/s}$：
     - **长文档 RAG 业务（平均 Input = 12,000, Output = 256）**：每 QPS 消耗 Prefill 占比 $12000/30000 = 0.40$ 节点、Decode 占比 $256/2500 = 0.102$ 节点 $\Rightarrow$ 最优配比 **$N_P : N_D \approx 4 : 1$**；
     - **深度思考 Reasoning 业务（平均 Input = 512, Output = 4,096）**：每 QPS 消耗 Prefill $512/30000 = 0.017$ 节点、Decode $4096/2500 = 1.64$ 节点 $\Rightarrow$ 最优配比瞬间反转为 **$N_P : N_D \approx 1 : 96$（工程中约 1:8–1:16 配共享小池）**！

### 2.6 推理调度架构选型决策树与权衡矩阵

```mermaid
flowchart TD
    START["生产集群推理调度架构选型"] --> Q1{"部署规模为单机/中小集群 或 跨机无 400G IB RDMA?"}
    Q1 -->|"是"| CP["首选 Chunked Prefill (vLLM V1 / SGLang 默认)<br/>设 max_num_batched_tokens = 512-2048 兼顾双 SLO"]
    Q1 -->|"否 (大规模集群 + 400G IB / NVLink)"| Q2{"是否存在极端双 SLO 冲突 / 32K+ 长上下文 / 大 MoE EP 冲突?"}
    Q2 -->|"否 (常规短中等对话)"| CP_SCALE["多副本 Chunked Prefill + 前缀感知路由<br/>运维最简, 避免跨机状态复杂度"]
    Q2 -->|"是"| Q3{"业务是否有高比例跨轮/跨用户共享前缀 (多轮 Agent / RAG)?"}
    Q3 -->|"是"| MOON["KVCache 中心化 PD 分离 (Mooncake / NIXL + LMCache)<br/>GPU/DRAM/SSD 分层池 + 逐层 RDMA + 过载早拒"]
    Q3 -->|"否 (独立长请求为主)"| DIST["标准 PD 分离 (DistServe / SGLang PD Bootstrap)<br/>独立优化 P/D 并行拓扑 + 潮汐弹性扩缩 P:D 比例"]
```

| 决策维度 | 传统 Prefill-First CB | Chunked Prefill (vLLM V1) | 标准 PD 分离 (DistServe) | KVCache 中心化 PD (Mooncake) |
| :--- | :--- | :--- | :--- | :--- |
| **硬件网络门槛** | 任意单卡/集群 | 任意单卡/集群 | NVLink 或 400G IB RDMA | 400G IB + 多级 DRAM/SSD 池 |
| **长 Prompt 下 P99 TPOT** | 极差（百毫秒卡顿） | **良–优（压降 70%+）** | **极致（零干扰）** | **极致（零干扰）** |
| **P/D 并行拓扑解耦** | 强耦合 | 强耦合 | **完全解耦（含 MoE EP）** | **完全解耦** |
| **多轮 Agent 共享前缀** | 仅单机本地缓存 | 仅单机本地缓存 | 需外挂路由粘滞 | **全局 KVCache 池跨机零重算复用** |
| **系统与运维复杂度** | 低 | 低（开箱即用） | 高（Bootstrap + 弹性 P:D） | 极高（全局 Conductor + 早拒机制） |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：为追求极致丝滑把 `max_num_batched_tokens` 压到 256，上线后长文档 TTFT 暴涨 3.2×！
- **现场症状**：运维发现 TPOT 偶尔有 35 ms 波动，想通过激进缩小 Chunk 把单步压到 15 ms，于是把 H100 上 vLLM 的 `--max-num-batched-tokens` 从 `2048` 改成了 `256`；结果 TPOT 仅改善了 3 ms，16K RAG 请求的 P95 TTFT 却从 `650 ms` 惨跌到 `2,100 ms`，整卡吞吐直接腰斩。
- **排查根因**：`256` 直接跌破 H100 的 Roofline 拐点 $T^* \approx 295$（且扣除并发 Decode Token 后每步仅剩不到 200 个 Prefill Token！），不仅导致线性层权重被迫多读 64 遍退回 Memory-bound，还触发了 `K=80` 的历史 KV 疯狂重复读！
- **根治方案**：在 H100 上严守底线 `max_num_batched_tokens >= 1024`（推荐甜点 `1024–2048`），将 `256` 回调至 `1536` 后，P95 TTFT 立刻回落至 `680 ms` 且 P99 TPOT 稳居 `24 ms` 以内。

#### 事故二：在 100G RoCE 集群硬上 PD 分离跑 70B 32K 总结，Goodput 反而不如混部 Chunked Prefill！
- **现场症状**：团队照搬顶级论文在 16 卡（2 机 × 8 卡，机间仅 100G RoCE、无逐层流水）部署了 PD 分离，结果 32K 总结业务上线后 P95 TTFT 暴涨 420 ms、端到端 Goodput 比原 Chunked Prefill 还低 28%。
- **排查根因**：算账即破案——70B 32K BF16 KV 高达 **10 GB**，在 100G RoCE（有效 ~10 GB/s）下整包传输耗时直接高达 **1,000 ms**（即便 2 口聚合仍耗 500 ms），传输时间甚至超过了 Prefill 计算时间本身！
- **根治方案**：① 在现有 100G 机间网络条件下，立刻切回**单机 8 卡内做机内 NVLink PD 分离**（或直接开 Chunked Prefill + FP8 KV Cache）；② 等升级 400G IB 后，开启 **FP8 KV 传输（体积减半）+ NIXL/Mooncake 逐层异步流水传输** 再跨机 PD 分离。

#### 事故三：大促晚间流量从 RAG 转为长思考（Reasoning CoT），静态 2:2 PD 集群 Decode 池雪崩、Prefill 池空转 85%！
- **现场症状**：白天知识库问答（长输入短输出）期间 16 台 Prefill + 16 台 Decode 负载各占 75% 极其和谐；晚间大量用户开启深度推理思考模式（短输入 + 4K 长思维链），Decode 池队列爆满 TPOT 飙至 140 ms、大量触发抢占，而 Prefill 池 GPU 利用率跌至 12% 全员躺平。
- **排查根因**：静态锁死 `P:D = 1:1` 无法适应 I/O 比从 `10:1` 到 `1:8` 的剧烈切换，且缺少过载早拒机制导致 Decode 池被积压请求撑爆 KV。
- **根治方案**：① 在全局调度器实现 **基于双池队列水位的动态 P↔D 角色热切换**（模型权重本就完全相同！只需平滑排空某台空闲 Prefill 节点即可在秒级切换为 Decode 实例并注册进路由表）；② 借鉴 Mooncake 引入 **基于 TTFT 预测的早期拒绝（Early Rejection）** 兜底洪峰，确保在池内服务的所有请求 100% 守住双 SLO。

## 3. 工程实战与最小可运行代码

### 代码一：Chunked Prefill 干扰与 Roofline 延迟离散事件模拟器（纯 Python 零依赖即可运行）

先用第一性原理模拟器直观验证：为何把 16K Prompt 切成 `C=512 / 1024 / 2048` 能将并发 Decode 的 P99 TPOT 压低一个数量级，以及切得过小（`C=128`）如何引起 KV 重复读代价反噬 TTFT。

```python
# save as: chunked_prefill_sim.py
import math
import numpy as np

# 模拟单张 RTX 4090 运行 Llama-3-8B (BF16)
PEAK_TFLOPS = 165.0          # RTX 4090 BF16 实测有效稠密算力 (TFLOPS)
HBM_BW_GBS = 900.0           # 实测有效显存带宽 (GB/s)
WEIGHT_GB = 16.0             # 8B * 2B
KV_BYTES_PER_TOK = 128 * 1024  # Llama-3-8B: 128 KB/tok
PSI = 8e9


def step_latency_ms(n_dec: int, n_prefill_chunk: int, kv_prefix_len: int, dec_avg_ctx: int = 1024) -> float:
    """基于 Roofline + Attention KV 访存估算单次前向迭代耗时 (ms)"""
    total_toks = n_dec + n_prefill_chunk
    # 1. 线性层 GEMM：受限于权重读取 vs Tensor Core 计算
    gemm_mem_s = WEIGHT_GB / HBM_BW_GBS
    gemm_comp_s = (2.0 * PSI * total_toks) / (PEAK_TFLOPS * 1e12)
    t_gemm_s = max(gemm_mem_s, gemm_comp_s)

    # 2. Attention KV 读取开销：Decode 读各自历史 KV + Prefill Chunk 重读前置 KV
    dec_kv_bytes = n_dec * dec_avg_ctx * KV_BYTES_PER_TOK
    prefill_kv_bytes = (kv_prefix_len + n_prefill_chunk) * KV_BYTES_PER_TOK if n_prefill_chunk > 0 else 0
    # Prefill 注意力计算量 (2 * L * 2 * d * C * (prefix + C/2), d=4096, L=32)
    prefill_attn_flops = 2 * 32 * 2 * 4096 * n_prefill_chunk * (kv_prefix_len + 0.5 * n_prefill_chunk)
    t_attn_s = max((dec_kv_bytes + prefill_kv_bytes) / (HBM_BW_GBS * 1e9),
                   prefill_attn_flops / (PEAK_TFLOPS * 1e12))
    return (t_gemm_s + t_attn_s) * 1e3


def simulate(chunk_size: int | None, prompt_len: int = 16384, n_dec: int = 8, decode_steps: int = 60):
    tpot_samples = []
    ttft_ms = 0.0
    # 假设在第 10 个 Decode 步注入 1 条 16K 长 Prompt
    prefill_done = 0
    inject_step = 10
    for step in range(decode_steps):
        if step >= inject_step and prefill_done < prompt_len:
            c = prompt_len if chunk_size is None else min(chunk_size, prompt_len - prefill_done)
            dt = step_latency_ms(n_dec=0 if chunk_size is None else n_dec,
                                 n_prefill_chunk=c, kv_prefix_len=prefill_done)
            ttft_ms += dt
            prefill_done += c
            if chunk_size is None:
                # 传统非分块调度：Prefill 独占整步，Decode 全部暂停等待，紧接着再跑 Decode
                dt_dec = step_latency_ms(n_dec=n_dec, n_prefill_chunk=0, kv_prefix_len=0)
                tpot_samples.append(dt + dt_dec)  # 本轮 Decode 遭受完整 Generation Stall
            else:
                tpot_samples.append(dt)
        else:
            dt = step_latency_ms(n_dec=n_dec, n_prefill_chunk=0, kv_prefix_len=0)
            tpot_samples.append(dt)

    arr = np.array(tpot_samples)
    tag = "No-Chunk" if chunk_size is None else f"Chunk={chunk_size:4d}"
    print(f"[{tag:10s}] TTFT={ttft_ms:6.1f} ms | "
          f"TPOT P50={np.percentile(arr, 50):5.1f} ms | "
          f"P95={np.percentile(arr, 95):5.1f} ms | P99={np.percentile(arr, 99):6.1f} ms")


if __name__ == "__main__":
    print("=== 8 条在线 Decode 流遭遇 16K 长 Prompt 注入的干扰模拟 (RTX 4090 / 8B) ===")
    for cs in [None, 4096, 2048, 1024, 512, 128]:
        simulate(cs)
```

**预期定量输出对照表（`chunked_prefill_sim.py` · 16K 长 Prompt 注入 8 条在线 Decode 流）**：

| 调度配置 | 长 Prompt TTFT (ms) | Decode TPOT P50 (ms) | Decode TPOT P95 (ms) | Decode TPOT P99 (ms) | 工程形态解读 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`No-Chunk` (传统混部)** | ~1,615 ms | ~18.9 ms | ~18.9 ms | **~1,634 ms** | **灾难性 Generation Stall**（老客卡死 1.6 秒！） |
| **`Chunk=4096`** ($K=4$) | ~1,656 ms | ~18.9 ms | ~418 ms | ~425 ms | 仍有明显近半秒卡顿，不满足低延迟互动 SLO |
| **`Chunk=2048`** ($K=8$) | ~1,705 ms | ~18.9 ms | ~216 ms | ~224 ms | 显著改善，适合宽裕吞吐型场景 |
| **`Chunk=1024`** ($K=16$) | ~1,810 ms | ~18.9 ms | ~116 ms | **~122 ms** | 8B 在单 4090 上较均衡（H100 上对应 ~24 ms！） |
| **`Chunk=512`** ($K=32$) | ~2,015 ms | ~18.9 ms | ~65 ms | **~69 ms** | P99 卡顿较无分块狂降 **23×**，TTFT 仅增 ~24% |
| **`Chunk=128`** ($K=128$, 反例) | **~3,650 ms** (暴涨!) | ~28.5 ms | ~31.0 ms | ~33.5 ms | 跌破拐点 $T^*$ + 64× KV 重读，TTFT 彻底恶化！ |

*(注：在算力强 6× 的 H100 上，上述 `Chunk=1024/2048` 的单步延迟等比压缩至 `20–35 ms`，成为单卡/单机默认黄金甜点。)*

**Chunked Prefill & PD 分离上线前 8 项工程检查清单**：
1. 设定 `max_num_batched_tokens`（Chunk Size）前先算清目标 GPU 的 Roofline 拐点 $T^* = \text{Peak}/\text{BW}$，严禁低于 $T^*$ 触发权重反复重读；
2. 压测混合干扰流时务必给每条长 Prompt 加唯一随机前缀（或关闭前缀缓存），严防 Prefix Cache 制造虚假零卡顿假象；
3. 同时监控 **TTFT P95** 与 **Decode ITL/TPOT P99** 双曲线，而非只看平均吞吐或 P50；
4. 决定上跨机 PD 分离前，先精确手算 $P \cdot M_{\text{KV/tok}} / \text{BW}_{\text{link}}$；跨机带宽低于 200–400G 时优先机内 NVLink PD 或 Chunked Prefill；
5. 跨机 PD 分离必须开启 **逐层异步 RDMA 流水传输（NIXL / Mooncake `KVConnector`）** 与 **FP8 KV Cache 量化**，把暴露传输延迟压到最后 1 层；
6. 在 SGLang / vLLM V1 PD 架构中配置非阻塞 Bootstrap 握手与预留超时回收机制，防止异常 Prefill 挂死泄漏 Decode 端 KV 槽位；
7. 根据历史业务 Input/Output 分布配置 **弹性 P:D 角色切换策略**，应对白昼 RAG 与夜间 CoT Reasoning 流量潮汐；
8. 为洪峰场景配置类似 Mooncake 的 **过载早期拒绝（Early Rejection）**，守住存量在线请求的 Goodput 红线。

### 代码二：单卡 vLLM / SGLang 混合干扰流真实 SSE 压测客户端

直接对接本地运行的 OpenAI 兼容服务端（`vllm serve` 或 `python -m sglang.launch_server`），精确记录每条流式请求的 **TTFT** 与逐 Token 间隔 **TPOT（ITL）** 尾延迟：

```python
# save as: mixed_interference_bench.py
import asyncio, json, time
import aiohttp
import numpy as np

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "Qwen/Qwen2.5-3B-Instruct"  # 替换为你本地单卡加载的模型名


async def stream_req(session, prompt: str, max_tokens: int, tag: str):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    t0 = time.perf_counter()
    ttft, prev_t, itls = None, None, []
    async with session.post(URL, json=payload) as resp:
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                now = time.perf_counter()
                if ttft is None:
                    ttft = (now - t0) * 1e3
                else:
                    itls.append((now - prev_t) * 1e3)
                prev_t = now
    return tag, ttft or 0.0, itls


async def main():
    short_prompt = "请详细解释操作系统中虚拟内存与页表的工作原理，分点展开。"
    long_prompt = ("代码分析上下文：" + "def foo(x): return x * x + 1\n" * 1400) + "\n总结以上代码特征。"
    async with aiohttp.ClientSession() as sess:
        # 启动 8 条持续 Decode 的短请求
        tasks = [asyncio.create_task(stream_req(sess, short_prompt, 128, "decode")) for _ in range(8)]
        # 每隔 1.5s 注入 1 条长 Prompt 制造 Prefill 干扰
        for i in range(3):
            await asyncio.sleep(1.5)
            tasks.append(asyncio.create_task(stream_req(sess, long_prompt, 16, "long_prefill")))
        results = await asyncio.gather(*tasks)

    dec_itls = [x for tag, _, itls in results if tag == "decode" for x in itls]
    long_ttfts = [ttft for tag, ttft, _ in results if tag == "long_prefill"]
    print(f"Long Prompt TTFT  P50={np.percentile(long_ttfts, 50):.1f} ms | Max={max(long_ttfts):.1f} ms")
    print(f"Online Decode ITL P50={np.percentile(dec_itls, 50):.1f} ms | "
          f"P95={np.percentile(dec_itls, 95):.1f} ms | P99={np.percentile(dec_itls, 99):.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`bojieli/ai-infra-book`**（推理服务 Goodput 经济学）、**`lishichengyan/awesome-ai-infra`**（Chunked Prefill 与 PD 分离工程实践沉淀）、**Sarathi-Serve / DistServe** 学术框架，以及 **vLLM V1 / SGLang / Mooncake** 三大工业引擎汇合，可以提炼出一个高度统一的推理调度演进模型：**所有现代 LLM Serving 架构优化，本质都是在解决“Prefill 计算密集”与“Decode 带宽密集”在共享物理资源下的干扰耦合，并在双 SLO 约束下最大化单卡 Goodput（每美元 GPU 小时有效合规请求数）。**

#### 统一视角一：双 SLO Goodput 经济学（`bojieli/ai-infra-book` × `DistServe`）

只看裸吞吐（Raw Tokens/s）是推理系统设计中最大的伪命题：把 Batch 无限塞满或放任长 Prompt 霸占 GPU 确实能把裸吞吐刷高，但在线用户的 **TPOT P99** 会飙升至数百毫秒，流式打字机体验彻底崩溃。现代生产集群统一使用 **受限 Goodput** 作为唯一优化目标：

$$
\text{Goodput} = \max\; \lambda \quad \text{s.t.}\quad P_{90/99}(\text{TTFT}) \le \text{SLO}_{\text{TTFT}},\;\; P_{90/99}(\text{TPOT}) \le \text{SLO}_{\text{TPOT}}
$$

在此视角下，从基础迭代级批处理（参见前置节点 [continuous-batching](/notes/03-ai-infra-basics/continuous-batching/)）到 KVCache 中心化分离架构，经历了四代清晰跃迁：

| 架构代际 | 代表论文 / 引擎 | 核心调度抽象 | 消灭的痛点 | 残留代价 / 适用拐点 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Prefill-First CB** | Orca / vLLM v0 | 新请求 Prefill 优先抢占当前步 | 消灭了 Static Batching 尾部填充空泡 | 长 Prompt 注入触发百毫秒级 **Generation Stall**，TPOT 尾延迟雪崩 |
| **2. 统一分块混批** | **Sarathi-Serve** / **vLLM V1** / SGLang | 单一 `token_budget` 预算，Decode 搭 Prefill Chunk 便车 | 压平 P99 TPOT、线性层权重读只付 1 次；无需跨机高速网络 | 切 $K$ 块带来 $\approx\frac{K}{2}P$ 倍历史 KV 重复读；P 与 D 被迫绑定同一 TP/硬件 |
| **3. PD 池化分离** | **DistServe** / vLLM NIXL / SGLang PD | 独立 Prefill 池（低 TP 优 TTFT）+ Decode 池（高带宽/大并发优 TPOT） | 彻底 0 干扰、P/D 各自取最优并行拓扑与硬件机型 | 强依赖 NVLink / 400G IB RDMA 传 KV；流量潮汐需动态调节 $N_P : N_D$ |
| **4. KVCache 中心化分离** | **`kvcache-ai/Mooncake`** | 集群级 GPU/DRAM/SSD 分布式 `KVCache Pool` + 逐层 RDMA + 过载早拒 | 跨多轮 Agent 与共享前缀彻底跳过重复 Prefill 与冗余 KV 传输 | 调度器需同时感知前缀命中率、KV 传输拥塞与 Decode 显存水位 |

#### 统一视角二：`lishichengyan/awesome-ai-infra` 工程选型判据

何时留在 **Chunked Prefill**，何时必须切 **PD 分离**？归结为三条量化工程判据：
1. **互联带宽判据**：若集群跨机仅 100G RoCE（有效 $\sim 10\text{ GB/s}$）且模型 KV 体积大（无 MLA 压缩），整包传 16K KV 就吃掉 $200\sim 500\text{ ms}$ TTFT，不如先在机内开 Chunked Prefill + FP8 KV（结合 [quant-spec-decode](/notes/04-ai-infra-advanced/quant-spec-decode/)）；具备 400G IB / NVLink 时，逐层流水传输仅暴露 $\frac{1}{L} T_{\text{xfer}}$，PD 分离全面胜出。
2. **输入/输出长度比（I/O Ratio）方差判据**：Coding Agent / RAG 场景经常同时涌入 `32K 输入 + 200 输出` 与 `500 输入 + 4K 输出` 混合流量，单一 Chunk Budget 难以同时守住长输入 TTFT 和高并发 TPOT，且超长上下文切块 KV 重复读损耗显著，PD 分离成为刚需。
3. **MoE 并行拓扑冲突判据**：大 MoE 模型 Prefill 用小 EP 即可打满算力，而 Decode 为把每个专家拉回 Compute-bound 需要超大 EP（如 EP64–EP320），不拆开 P 与 D 根本无法同时取得最优部署形态。

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `vllm-project/vllm`（V1 架构）：极简统一 `token_budget` 与可插拔 `KVConnector`

- **核心模块路径**：
  - `vllm/v1/core/sched/scheduler.py`：`Scheduler.schedule()`（vLLM V1 彻底重写的核心调度循环）
  - `vllm/v1/core/kv_cache_manager.py`：统一块表与 Prefix Cache 命中计算（直接输出 `num_computed_tokens`）
  - `vllm/distributed/kv_transfer/kv_connector/v1/`：`KVConnectorBase_V1`、`nixl_connector.py`（对接 NVIDIA NIXL）、`mooncake_connector.py`
- **关键机制与精妙设计**：
  1. **消灭 Prefill / Decode 二分法**：vLLM v0 维护分离的 Prefill 与 Decode 分支逻辑，代码复杂且容易引入调度抖动。**vLLM V1 彻底移除了“Prefill 步 vs Decode 步”的概念**——每条请求只有一个统一进度状态 `num_computed_tokens`（已算完/命中前缀缓存的 Token 数）和总目标 `num_tokens`！每步迭代开始时置 `token_budget = max_num_batched_tokens`：
     - 先遍历 `running` 队列（含正在 Decode 和尚未切完的长 Prefill）：为每条请求分配 `num_new_tokens = min(req.num_tokens - req.num_computed_tokens, token_budget)`，确保所有在线 Decode 优先拿到 `1` 个（或投机解码的 $\gamma+1$ 个）预算，绝不饿死；
     - 剩余 `token_budget > 0` 时，再从 `waiting` 队列依次拉取新请求，按 `min(uncached_prompt_len, token_budget)` 切出 Prefill Chunk 拼进**同一个 Mixed Batch** 送入统一 FlashAttention / FlashInfer 变长核函数！
  2. **逐层异步 PD 传输钩子（`KVConnectorBase_V1`）**：在 Attention 算子前后埋入四个轻量生命周期回调：`start_load_kv` / `wait_for_layer_load`（Decode 端）与 `save_kv_layer` / `wait_for_save`（Prefill 端）。每算完第 $l$ 层 Attention，后台立即通过 NIXL/Mooncake RDMA 异步发射第 $l$ 层物理 KV Block（无需等待整网 $L$ 层结束，且直接对接 PagedAttention 非连续页块，零额外显存拷贝！）。

#### 2. `sgl-project/sglang` 与 `sgl-project/mini-sglang`：RadixTree 前缀感知 + 混合分块 + PD Bootstrap

- **核心模块路径**：
  - SGLang 主仓：`python/sglang/srt/managers/scheduler.py`（`get_new_batch_prefill`、`chunked_prefill_size`）、`python/sglang/srt/mem_cache/radix_cache.py`、`python/sglang/srt/disaggregation/`（`prefill.py`、`decode.py`、`mooncake/`、`nixl/`）
  - **`sgl-project/mini-sglang`**：SGLang 团队精简提炼的数千行教学/实验级完整引擎，剥离了庞杂的分布式兼容胶水，清晰呈现 `Scheduler → RadixCache → FlashInfer / Paged KV` 的端到端主链路，极适合单人通读。
- **关键机制与工程取舍**：
  - **前缀缓存与 Chunked Prefill 联动**：新请求到达时先走 `RadixCache.match_prefix()` 匹配已缓存前缀长度 $L_{\text{hit}}$，**仅对未命中的后缀 $P - L_{\text{hit}}$ 执行分块**，避免对热点系统提示词做无意义的 Chunk 切分与重复读（衔接下游多轮代理缓存节点 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/)）。
  - **非阻塞 Bootstrap 握手（SGLang PD 分离）**：Router 同时把请求元信息发往选定的 Prefill 与 Decode 实例；Decode 实例先预留好目标 Paged KV 显存槽位并通过轻量 HTTP/ZeroMQ Bootstrap 通道把本地 GPU KV Block 物理地址列表回传给 Prefill 实例；Prefill 实例随后在逐层前向中直接单边 **RDMA Write** 将 KV 精准落盘到 Decode 显存中，完成即发通知释放 Decode 进入生成循环，大幅降低双端同步等待。

#### 3. `kvcache-ai/Mooncake`：以 KVCache 为中心（KVCache-Centric）的分离架构预演

- **核心模块路径**：`mooncake-transfer-engine/`（`TransferEngine` 多网卡 RDMA / NVLink / NVMe-oF 统一零拷贝传输引擎，支持非连续地址批量 Scatter/Gather 写入）、`mooncake-store/`（分布式内存/显存对象存储层）。
- **核心架构洞察**：DistServe 把 PD 分离看作点对点流水线，而 **Mooncake（FAST 2025）** 进一步将集群中闲置的 **CPU DRAM、SSD 与 GPU HBM 统一抽象为一个全局可寻址的 `KVCache Pool`**。全局调度器 `Conductor` 不再盲目轮询，而是按 **前缀命中收益 − 传输排队耗时** 做感知路由；同时在流量洪峰超出集群容量时执行 **基于预测 TTFT 的早期拒绝（Early Rejection）**，宁可立刻拒绝过载新请求也不让已在服务的请求全体违约，死守高 Goodput（详见 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 深度展开）。

---

### 4.3 核心论文精要与复现桥梁

#### 论文一：Sarathi-Serve（Agrawal et al., OSDI 2024）
*《Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve》*

- **核心问题**：连续批处理陷入严重的吞吐-延迟两难——Prefill 优先策略（如 vLLM v0）用长 Prefill 打满算力，却导致正在流式输出的 Decode 请求遭遇数百毫秒 **Generation Stalls**；Decode 优先策略（如 FasterTransformer/部分启发式调度）保护了 TPOT，却严重饿死长 Prompt 的 TTFT 并浪费算力。
- **核心机制与关键公式**：提出 **Chunked Prefill（分块预填充）+ Stall-Free Batching（无停顿搭便车批处理）**：
  1. 预先离线标定一个贴近硬件算力饱和点且满足目标步延的 `token_budget` $C$（通常 $C \ge T^* = \text{Peak}_{\text{FLOPS}} / \text{BW}_{\text{HBM}}$）；
  2. 每次迭代先全量纳入当前所有活跃 Decode 请求（占 $B_{\text{dec}}$ 个 Token），再从等待中的 Prefill 请求切出 $C - B_{\text{dec}}$ 个 Token 组成混合批次；
  3. 依据线性层算术强度 $\text{AI}(T) = T$，Decode 零额外权重读取成本地“搭上” Prefill Chunk 的 HBM 权重读取便车，同时单步耗时被严格封顶，彻底消除 Generation Stall。
- **核心洞察与权衡**：在严格 TPOT SLO 下相比 Orca / vLLM v0 将单卡/多卡吞吐提升 **$1.3\times \sim 2.6\times$**；但其固有限制在于切 $K = \lceil P/C \rceil$ 块后历史 KV 被重复读取 $\approx \frac{K}{2}P$ 次，因此 $C$ 过小会反噬长文本 TTFT。
- **单卡 / 本地复现桥梁**：直接运行本节点第 3 节与 Lab 1 脚本：在单卡 vLLM / SGLang 上起 8 条并发 Decode 流并周期注入带随机 UUID 前缀（防 Prefix Cache 作弊！）的 16K Prompt，扫描 `--max-num-batched-tokens = 512 / 1024 / 2048 / 16384`，亲眼复现 P99 ITL 从数百毫秒断崖下跌 60%–85% 以及 $C$ 过小时 TTFT 反弹的 U 型曲线。

#### 论文二：DistServe（Zhong et al., OSDI 2024）
*《Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving》*

- **核心问题**：即便有了 Chunked Prefill，只要 Prefill 与 Decode 共卡部署（Colocated），两者仍面临两大根本结构性冲突：① **轻微但无法归零的计算/缓存干扰**；② **最优并行策略互相掣肘**——Prefill 是计算密集型，增大 TP 会增加通信开销且算力扩展递减，最适合小 TP + 高 DP/PP；而 Decode 是显存容量与带宽密集型，极严 TPOT SLO 下更需要大 TP 汇聚多卡显存带宽或更大池子攒大 Batch。
- **核心机制与定量模型**：
  1. **解耦部署与独立并行配置**：将集群划分为独立的 Prefill 池 $(TP_P, PP_P, N_P)$ 与 Decode 池 $(TP_D, PP_D, N_D)$，各自面向单一指标（TTFT vs TPOT）做针对性最优配置；
  2. **带宽感知放置（Bandwidth-Aware Placement）**：定量评估跨卡 KV 传输耗时 $T_{\text{xfer}} = \frac{P \cdot M_{\text{KV/tok}}}{\text{BW}_{\text{link}}}$——当单机 8 卡 NVLink（$450\text{ GB/s}$）足以放下模型时，优先把 P 实例与 D 实例放在**同一物理节点内走 NVLink 互传**（16K Llama-3-8B KV 仅 $4.4\text{ ms}$）；多节点模型则用跨机 IB RDMA 叠加逐层流水传输将暴露延迟压缩至 $\frac{1}{L} T_{\text{xfer}}$；
  3. **Goodput 优化搜索器**：在给定流量到达率、Prompt/Output 长度分布及双 SLO $(\text{TTFT}, \text{TPOT})$ 下，搜索最大化单 GPU Goodput 的最优 $(N_P, N_D, TP_P, TP_D)$。
- **单卡 / 本地复现桥梁**：无需多机集群，基于本节点第 3 节的 Roofline 模拟器与 Lab 2，扩展一个 **双 SLO Goodput 仿真脚本**：在同一批 8 卡预算下，对比「8 卡 Colocated + Chunked Prefill」与「$N_P$ 卡 Prefill + $N_D$ 卡 Decode（含 NVLink/IB 传输时间与排队模型）」在不同 `(TTFT_SLO, TPOT_SLO)` 组合下的最大达标 QPS，精确绘出两种架构的胜负分界线！

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 / 指南 | `bojieli/ai-infra-book` · `lishichengyan/awesome-ai-infra` | TTFT/TPOT 双 SLO Goodput 经济学、Chunked Prefill vs PD 分离三大工程选型判据（带宽 / I-O 比 / MoE 拓扑） | [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) · [awesome-ai-infra](https://github.com/lishichengyan/awesome-ai-infra) |
| 奠基论文 | **Sarathi-Serve** (Agrawal et al., OSDI 2024) | Stall-Free Batching（Decode-Maximal Piggybacking）、Chunked Prefill 算术强度复用与 $\frac{K}{2}P$ KV 重读权衡 | [arXiv:2403.02310](https://arxiv.org/abs/2403.02310) |
| 奠基论文 | **DistServe** (Zhong et al., OSDI 2024) | PD 分离解耦 P/D 并行配置、双 SLO Goodput 优化器、NVLink vs 400G IB KV 传输边界建模 | [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) |
| 标杆源码 | `vllm-project/vllm` (V1) | `vllm/v1/core/sched/scheduler.py` 统一 `token_budget` 混批调度、`KVConnectorBase_V1` 逐层 NIXL/Mooncake 异步传 KV | [GitHub: vllm-project/vllm](https://github.com/vllm-project/vllm) (`vllm/v1/core/sched/scheduler.py`) |
| 标杆源码 | `sgl-project/sglang` · `sgl-project/mini-sglang` | RadixCache 后缀分块协同、非阻塞 Bootstrap 单边 RDMA Write PD 分离、数千行极简教学实现 | [GitHub: sgl-project/sglang](https://github.com/sgl-project/sglang) · [mini-sglang](https://github.com/sgl-project/mini-sglang) |
| 标杆源码 / 论文 | `kvcache-ai/Mooncake` (FAST 2025) | KVCache-Centric 分布式内存池、`TransferEngine` 多通道零拷贝传输与过载早拒保护 Goodput | [GitHub: kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) · [continuous-batching](/notes/03-ai-infra-basics/continuous-batching/) · [quant-spec-decode](/notes/04-ai-infra-advanced/quant-spec-decode/) · [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) |


## 5. 知识掌握清单
- [ ] `[L1]` 能用 Roofline 算术强度（$\text{AI}_{\text{GEMM}} \approx T$）解释 Prefill（算力受限）与 Decode（带宽受限）的物理不对称性
- [ ] `[L1]` 能定量说明传统 Continuous Batching 遭遇长 Prompt 时产生 Generation Stall 的根本原因
- [ ] `[L1]` 理解 Chunked Prefill 的 Piggybacking 机制：为何混入 Decode Token 几乎不增加线性层耗时
- [ ] `[L2]` 能推导将长度 $P$ 的 Prompt 切为 $K$ 块时，KV Cache 重复读取量扩大到 $\approx \frac{K}{2}P$ 的负面代价，并解释 `chunk_size` 为何存在 U 型甜点
- [ ] `[L2]` 能手算任意 GQA/MLA 模型在给定序列长度下的 KV Cache 体积，并换算 NVLink / 400G IB / 100G RoCE 的传输耗时
- [ ] `[L2]` 理解 PD 分离中逐层异步流水传输（Layer-wise Streaming）如何将暴露延迟压缩至 $\frac{1}{L} T_{\text{xfer}}$
- [ ] `[L2]` 能读懂 vLLM V1 统一 `token_budget` 调度循环与 SGLang 非阻塞 Bootstrap 单边 RDMA Write 握手流程
- [ ] `[L3]` 能基于 Input/Output 长度分布计算集群最优 `Prefill : Decode` 实例配比，并解释业务潮汐下静态配比失效的原因
- [ ] `[L3]` 深入理解 Mooncake KVCache-Centric 分布式缓存池、全局感知路由与基于 TTFT 预测的 Early Rejection 如何最大化双 SLO Goodput
- [ ] `[L3]` 能结合集群规模、互联带宽、I/O 长度方差与 MoE 并行冲突，在 Chunked Prefill、DistServe 与 Mooncake 间做出精准选型

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现混部 / Chunked Prefill / PD 分离干扰模拟器与 Goodput 计算器，再运行 `python scripts/run-labs.py --node chunked-pd-serving`（`--mode bugs` 复现 Generation Stall 与过碎 Chunk 二次 KV 重读）。

### Kata 输入/输出验证契约

| 核心验收模块 | 输入契约 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| **Chunked Prefill 干扰模拟器** | 并发 Decode 数、长 Prompt 长度 $P$、Chunk 尺寸 $C$、硬件 Roofline | 精确复现 `No-Chunk` 巨大 P99 卡顿、黄金区间 `C=512..2048` 压平 TPOT、以及过碎 `C=128` 引发的 TTFT 恶化 |
| **PD 传输与逐层流水模型** | 模型 GQA/MLA 参数、序列长 $P$、层数 $L$、链路带宽 | 准确算出单 Token KV 字节数、整包传输时间与逐层重叠后仅剩单层的暴露尾延迟 |
| **双 SLO Goodput 评估器** | 请求流 `(ttft, tpot)` + 双红线阈值 | 准确剔除任一指标违约的请求，识别最大有效产能配比 |

### Lab 1：单卡 vLLM / SGLang 混合干扰压测实验（`./labs/lab1_chunked_prefill_bench.py`）
1. **实验步骤**：在单卡上用 vLLM（例如 `vllm serve Qwen/Qwen2.5-3B-Instruct --max-model-len 16384`）依次在以下 4 组配置下运行第 3 节的混合干扰脚本：① 关闭 Chunked Prefill（`--no-enable-chunked-prefill`）；② 开启并设 `--max-num-batched-tokens 512`；③ `1024`；④ `2048`。采集 8 条短流的 P50 / P95 / P99 ITL（TPOT）以及长请求的 TTFT，绘制延迟对比柱状图。
2. **预期量化验证**：关闭 Chunked Prefill 时，Decode P99 ITL 会出现肉眼可见的百毫秒级尖峰（如 $150 \sim 600\text{ ms}$）；开启 `chunk_size=512/1024` 后，P99 ITL 应暴跌 **50%–85%**，而长 Prompt TTFT 仅轻微上升 **5%–15%**。
3. **常见踩坑点**：① **忽略 Prefix Caching（APC）干扰**：如果连续注入一模一样的 `long_prompt`，vLLM/SGLang 会直接命中前缀缓存，第 2、3 条请求瞬间 0 计算完成！务必在每条长请求开头拼接唯一随机 UUID 前缀（或启动时加 `--no-enable-prefix-caching`）来测真实 Prefill 干扰；② vLLM V1 默认强制启用 Chunked Prefill，若想复现无分块基线，需调大 `--max-num-batched-tokens 16384` 或用 V0 引擎开关对照。

### Lab 2：PD 分离容量与互联带宽计算器（`./labs/lab2_pd_calculator.py`）
1. **实验步骤**：编写一个定量分析脚本，输入模型结构（对比 Llama-3-8B、Llama-3-70B 与 DeepSeek-V3 MLA）、请求到达率、平均 Input/Output 长度以及互联带宽（PCIe Gen4 32GB/s、100G RoCE 12.5GB/s、400G IB 50GB/s、NVLink 450GB/s），输出：① 单请求 KV 体积；② 全量传输 vs 逐层流水传输的暴露延迟；③ 为平衡算力/带宽所需的理论 **Prefill : Decode 实例配比**。
2. **预期量化验证**：对 16K 输入 + 512 输出的典型 Agent 负载，你会发现 Prefill 所需算力占比极高（P:D 配比往往偏向 2:1 或 3:1）；而对 512 输入 + 2K 输出的推理思考（Reasoning）负载，Decode 成为绝对大头（P:D 反转成 1:3 甚至 1:5）！
3. **常见踩坑点**：计算跨机 RDMA 吞吐时，不要直接用标称 `400 Gbps / 8 = 50 GB/s`，实际端到端小包/多层有效带宽通常按 75%–85%（约 $38 \sim 42\text{ GB/s}$）折算才贴近生产实测。

### 进阶挑战（Stretch Challenges）

- **`[S1]` 复现 vLLM V1 统一 `token_budget` 调度器**：用 60 行纯 Python 写出完全取消 Prefill/Decode 二分法的统一循环调度器（每条请求仅维护 `num_computed_tokens` 与 `num_tokens`），接入前缀命中长度 `hit_tokens` 并对比 FCFS vs 搭便车调度下的双 SLO Goodput。
- **`[S2]` 绘制 8×H100 “Colocated Chunked vs PD 分离” 胜负边界热力图**：在二维网格 `(TTFT_SLO in [0.3s..3.0s], TPOT_SLO in [15ms..80ms])` 上用离散仿真搜索 8 卡最优 `N_P : N_D`，自动绘出两种架构的精确胜负分界线。
- **`[S3]` Mooncake 过载早期拒绝（Early Rejection）仿真**：向固定容量的 PD 模拟集群注入 1.5× 超载泊松洪峰，对比“来者不拒（全部排队违约 Goodput 归零）”与“预测 TTFT 超 SLO 即刻早拒（保住 85%+ 有效 Goodput）”的巨大反差。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么 Sarathi-Serve 称把正在 Decode 的请求“搭便车（Piggybacking）”塞进一个 Chunked Prefill 批次里，几乎不增加额外耗时？请从 Roofline 模型定量解释。**

<details><summary>参考思路与定量要点</summary>

- 对于大模型的线性投影层，每步前向无论算几个 Token 都必须完整读取一次权重（$2\Psi$ 字节），因此算术强度 $\text{AI}(T) \approx T$。
- 单独跑小批量 Decode（如 $B=16$）时，算术强度远低于硬件 Roofline 拐点（H100 约 295），GPU 95% 的算力都在空转等权重。
- 当这 16 个 Decode Token 与一个 $C=512$ 的 Prefill Chunk 合并为 $T=528$ 的混合批次时，线性层总共只需读 **1 遍**权重，原本独立 Decode 的权重读取时间被完全省去；新增的计算量占比仅 $16 / 512 \approx 3\%$，同时拉高了整体算力利用率并压低了每步耗时上限。

</details>

2. **`[L1]` Chunked Prefill 的核心代价是什么？为什么 `chunk_size` 设成 64 或 128 往往适得其反？**

<details><summary>参考思路与定量要点</summary>

- 核心代价有二：① **KV Cache 重复读取**：长度 $P$ 的 Prompt 切成 $K = P / C$ 块后，第 $k$ 块做 Attention 必须重新从 HBM 读取前 $k-1$ 块已生成的 KV Cache，累计 KV 读取量膨胀为 $\sum_{k=1}^K k C \approx \frac{K}{2} P$，随切块数 $K$ 线性恶化；② **跌落算力屋顶线以下**：如果 $C$ 小于硬件拐点 $T^*$（例如设成 64），连 Prefill 自身也退化成 Memory-bound，需要多读 $K$ 遍模型权重！
- 结果就是 $C$ 过小时，Attention 带宽和重复读权重双双爆炸，TTFT 与整机吞吐大幅下跌。因此工程中 $C$ 通常需 $\ge T^*$（如 $512 \sim 2048$）。

</details>

3. **`[L2]` 既然 vLLM V1 已经默认开启 Chunked Prefill，什么情况下依然必须演进到 PD 分离（Disaggregation）？PD 分离引入了哪两大新工程难题？**

<details><summary>参考思路与定量要点</summary>

- **必须上 PD 分离的场景**：① 极长输入（32K–128K+）与极严格低抖动 TPOT SLO（如实时语音/代码补全要求 $<20\text{ ms}$）并存，Chunked Prefill 仍存在切块开销和轻微干扰；② Prefill 与 Decode 最优硬件/并行切分严重冲突（例如大 MoE 模型 Prefill 用小 EP 降延迟，Decode 用超大 EP 凑大 Batch 吃满带宽）。
- **两大新难题**：
  1. **KV Cache 跨节点高速传输瓶颈**：大上下文 KV 动辄数 GB，需要 NVLink / 400G IB GPUDirect RDMA 配合逐层异步流水传输（Layer-wise Transfer）与 KV 量化才能藏住延迟；
  2. **动态 P:D 节点配比与全局路由**：昼夜或业务切换会导致 Input/Output 长度比剧烈波动，静态 P:D 比例会造成一侧排队雪崩、另一侧 GPU 空转，需要弹性角色切换与 Prefix-Cache 感知的全局调度器。

</details>

4. **`[L2]` 以 Llama-3-70B（80 层、8 个 KV Head、$d_{\text{head}}=128$、BF16）为例，处理一条 32K Prompt 在 PD 分离架构下跨 400Gbps IB（有效 40 GB/s）传输 KV 需要多久？有哪些工程手段可以把这部分暴露延迟压到 50 ms 以内？**

<details><summary>参考思路与定量要点</summary>

- 单 Token KV 体积：$2 \times 80 \times 8 \times 128 \times 2\text{ B} = 320\text{ KB}$。
- 32K（$32768$）Token 总 KV 体积：$32768 \times 320\text{ KB} = 10\text{ GB}$。
- 若整包串行传输，耗时 $10\text{ GB} / 40\text{ GB/s} = \mathbf{250\text{ ms}}$。
- 压到 $50\text{ ms}$ 以内的三大组合拳：① **逐层流水重叠（Layer-wise Streaming）**：算第 $l+1$ 层时后台 RDMA 传第 $l$ 层（单层仅 $128\text{ MB}$，耗时 $3.2\text{ ms}$），仅暴露最后一层；② **FP8 KV Cache 量化**：传输体积直接腰斩至 $5\text{ GB}$；③ **跨节点分布式 Prefix Cache（如 Mooncake）**：对共享系统提示词/多轮对话历史直接命中 Decode 端缓存，跳过重复传输。

</details>

5. **`[L2]` vLLM V1 为什么彻底移除了传统的“Prefill Step vs Decode Step”分支判断？SGLang PD 分离的非阻塞 Bootstrap 握手又是如何避免双端显存拷贝与死等的？**

<details><summary>参考思路与定量要点</summary>

- **vLLM V1 统一 `token_budget` 精髓**：每条请求只剩两个标量 `num_computed_tokens`（含前缀命中）与 `num_tokens`；每步先满足 `running` 队列（保障所有 Decode 拿到 1 个预算不饿死），剩余 `token_budget` 切给未完或新来的 Prefill，直接拼成同一个变长 Mixed Batch 送入统一 Attention 内核与 Piecewise CUDA Graph，代码极简且彻底消除模式切换抖动；
- **SGLang 非阻塞 Bootstrap**：Router 同时把请求元数据下发给 P 与 D 实例；D 实例提前在自己显存分配好目标 Paged KV Block 并通过轻量 Bootstrap 把物理地址列表回传 P 实例；P 实例逐层算完后直接用 **单边 RDMA Write** 把数据零拷贝精准写入 D 实例显存页框，写完即触发轻量完成信号唤醒 D 实例开始 Decode，消除了双端临时中转缓冲与大包同步阻塞。

</details>

6. **`[L3]` 为什么 Mooncake（FAST 2025）在流量突增超过集群总容量时，要刻意执行“预测 TTFT 超标即刻早期拒绝（Early Rejection）”？这和传统 Web 网关的 FIFO 排队有什么本质不同？**

<details><summary>参考思路与定量要点</summary>

- 在传统 Web 短请求服务里，稍微排一下队可能还能扛过小峰值；但在有状态的大模型推理服务中，放任超载请求涌入队列会产生**雪崩式连锁反噬**：① 新请求在队列里空等 5 秒才轮到，**早就已经违约（TTFT > SLO）**，却依然要占用昂贵的 Prefill 算力把它算完，纯做无用功；② 这些已经违约的请求进池后还会进一步瓜分宝贵的 KV Cache，把原本健康的在途请求挤出触发 Preemption，最终导致 **100% 全员违约、Goodput 断崖归零**！
- Mooncake 全局调度器 `Conductor` 在准入时实时预测新请求到达目标 P/D 池的排队+计算 TTFT，一旦确认无法满足 SLO 立刻返回快速失败（让客户端降级或重试备集群），把全部 GPU 算力和 KV 池死守给能按时达标的请求，从而在超载洪峰下依然保住接近满载的最高 Goodput！

</details>

7. **`[Staff]` 架构设计三连追问：你要为一家 AI 编程与知识库公司设计一套 64 张 80 GB H100（8 机 × 8 卡，400G IB 满配）的 Llama-3-70B-FP8 推理集群，同时承载两类截然不同的线上流量：① 代码仓库 RAG（平均 Input 16K，Output 300，40% 共享仓库前缀，SLO: TTFT $\le 1.2\text{ s}$, TPOT $\le 35\text{ ms}$）；② 深度思考 CoT 问答（平均 Input 1K，Output 3,500，SLO: TTFT $\le 0.8\text{ s}$, TPOT $\le 25\text{ ms}$）。请回答三连追问：**
   - **追问 A（异构并行与 PD 池切分）**：70B-FP8（权重 ~70 GB）在 Prefill 池和 Decode 池分别应该用 `TP=2`、`TP=4` 还是 `TP=8`？为什么两个池子的最优 TP 大小并不相同？
   - **追问 B（KV 传输 + 前缀复用架构）**：针对 40% 共享代码仓库前缀的 RAG 流量，如果每次随机把请求分发到不同 Prefill 节点再全量 RDMA 传 16K KV 给 Decode 节点会造成什么巨大浪费？如何结合全局 KVCache 池 + 逐层 NIXL/Mooncake 彻底消除？
   - **追问 C（弹性潮汐调度与双 SLO 隔离）**：两类业务（RAG 长输入 vs CoT 长输出）的 TPOT 红线（35 ms vs 25 ms）和昼夜流量峰谷完全错位，如何设计弹性节点角色切换与准入隔离防止两类业务互相踩踏？

<details><summary>Staff 级三连参考架构要点</summary>

- **追问 A（P 池与 D 池的差异化 TP 选型）**：
  - **Prefill 池选小 TP（如 `TP=2` 或 `TP=4`）**：70B-FP8 权重 70 GB，`TP=2` 每卡仅占 35 GB 权重、余 45 GB 轻松跑 16K–32K Prefill！Prefill 属于 Compute-bound，小 TP 减少每层 2 次 AllReduce 通信占比，把更多副本给 DP 换取最高整群 Prefill 总吞吐（同时 `TP=2` 算 16K Prompt 在 2×H100 FP8 上耗时仅 ~0.45 s，远优于 1.2 s SLO）；
  - **Decode 池选更大 TP（如 `TP=4` 或 `TP=8`）**：CoT 业务要求极严的 `TPOT <= 25 ms` 且单条 4K+ 输出需扛高并发！`TP=8`（单机 8 卡 NVLink）将 70 GB 权重摊薄至每卡仅 **8.75 GB**，释放出高达 **~550 GB 的巨型 KV Cache 显存池**，同时汇聚 **26.8 TB/s 聚合 HBM 带宽**，在 100+ 高并发下依然能把 TPOT 死死压在 **15–22 ms**！这正是 DistServe 解耦 P/D 并行拓扑的核心威力。
- **追问 B（全局 KVCache 池 + 前缀感知路由消冗余）**：
  - 若随机路由，同一 16K 仓库前缀被多台 P 节点反复重算且反复经 RDMA 搬运；
  - 方案：① 引入 **全局前缀感知路由（Prefix-Aware Router）** + 集群级 **DRAM/SSD 分布式 KVCache Pool（Mooncake/LMCache）**；② 共享 16K 仓库前缀算完 1 次即缓存于集群 KV 池，后续命中请求只需在 Prefill 侧算未命中的私有后缀（通常 < 1K），再通过 **NIXL / Mooncake 逐层 RDMA + FP8 KV（仅 160 KB/tok，16K 仅 2.5 GB）** 将缺失块增量同步至 Decode 节点，大幅削减 40%+ Prefill 算力与跨机网络带宽！
- **追问 C（弹性池化 + 分级 SLO 隔离）**：
  - **优先隔离不同 TPOT 红线**：为 `TPOT <= 25 ms` 的 CoT 流量与 `TPOT <= 35 ms` 的 RAG 流量在 Decode 池内划定独立子池或按严格并发/延迟预算分桶调度，避免 RAG 突发拉高 Decode Batch 砸穿 CoT 的 25 ms 红线；
  - **潮汐弹性角色转换**：把 8 台 8 卡节点设为共享同权重镜像池，平时按 `3 机 Prefill (12×TP2 或 6×TP4) : 5 机 Decode (5×TP8)` 运行；调度器监控双池 `TTFT/TPOT` 队列水位与未来 5 分钟滑动趋势，当 P/D 负载严重失衡时，优雅排空闲置池的 1 台机器（Drain In-flight 请求），在 10 秒级无缝重新挂载为紧缺侧实例；极端瞬时洪峰叠加 **Early Rejection** 保护存量 Goodput 不崩盘。

</details>
