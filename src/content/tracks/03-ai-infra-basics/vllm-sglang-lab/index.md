---
id: vllm-sglang-lab
title: 单卡推理引擎部署压测
titleEn: Mini Engine & Serving Lab
stage: 调度引擎层
stageEn: Scheduling & Engines
stageOrder: 3
order: 2
prereqs: [continuous-batching, triton-kernels]
crossPrereqs: [network-sse-rpc, pytorch-profiler]
status: todo
deliverable: 在单卡部署 vLLM/SGLang 跑通多并发压测，绘制并发-TTFT-TPOT-吞吐曲线并分析 CUDA Graph 收益
---

# 单卡推理引擎部署压测

> **定位**：阶段 3 的终极收官——把前六章学到的 GPU 硬件上限、Roofline 拐点、KV Cache 账本、PagedAttention 与 Continuous Batching 全部映射回真实生产引擎（**vLLM** / **SGLang**），在你的单张 NVIDIA GPU 上亲手跑出压测曲线，摸清 **CUDA Graph** 与 **SLO Goodput 拐点**的真实手感。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：把模型真正跑上线时，光看“每秒最多能吐多少字”会骗死人——你必须同时盯住首字快不快（TTFT）、吐字卡不卡（TPOT），并用 **CUDA Graph** 把 CPU 一条条发号施令的空隙彻底压平。
- **生活类比**：
  - **CUDA Graph**：像餐厅大厨炒一道 250 个小动作的菜。Eager 模式是老板站在旁边每做完 1 个动作才喊一声“倒油！”“放盐！”（光喊口令就耽误一半时间）；CUDA Graph 则是提前把 250 个动作录成一张完整食谱贴在灶台前，老板只喊 **1 声“按 3 号套餐开炒！”**，大厨一气呵成零停顿！
  - **Goodput（有效吞吐）**：餐厅把 100 桌客人全放进大厅硬接单，虽然总上菜量看似最高，但每桌都要等 1 小时（全员差评退单）——真正赚钱的是“在客人耐心红线内准时上菜的有效单量”。
- **16 行零依赖可跑玩具**（一眼看穿低并发 CUDA Graph 提速 vs 过载 Goodput 归零）：

```python
# 1. CUDA Graph 摊销模型：单步 250 个小算子，每次 CPU 派发 20us (= 5.0ms 喊口令开销)
cpu_dispatch_ms = 250 * 0.020
for label, gpu_ms in [("低并发 B=1 ", 5.0), ("高并发 B=64", 60.0)]:
    eager_ms = gpu_ms + cpu_dispatch_ms * (0.8 if gpu_ms <= 10 else 0.05)
    graph_ms = gpu_ms + 0.015  # 1 次 cudaGraphLaunch
    print(f"{label} | Eager={eager_ms:5.2f}ms vs Graph={graph_ms:5.2f}ms -> 提速 {eager_ms/graph_ms:.2f}x")

# 2. Goodput vs 裸吞吐：SLO 要求 TTFT<=1000ms 且 TPOT<=50ms
reqs = [(180, 22), (240, 25), (1450, 35), (2100, 48)]  # (ttft_ms, tpot_ms)
good = sum(1 for ttft, tpot in reqs if ttft <= 1000 and tpot <= 50)
print(f"4 条请求总完成=100%，但满足双 SLO 的 Goodput 达标率仅 {100*good/len(reqs):.0f}%!")
```

- **进入本节前记住这 3 个词**：
  1. **CUDA Graph**：把几百个小算子预录成静态图，CPU 一键回放消除微秒级发射空泡；
  2. **Goodput（有效吞吐）**：同时守住 TTFT 与 TPOT 服务红线（SLO）的真实有效产能；
  3. **排队论膝点（Knee）**：并发接近饱和前延迟平缓，跨过临界点后等待时间指数爆炸。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：vLLM/SGLang 一启动还没发请求，`nvidia-smi` 就飙到 90% 显存，一定是发生了严重显存泄漏。 | 这是引擎为消除运行期 `cudaMalloc` 停顿与碎片，故意按 `gpu_memory_utilization` **一次性静态预分配 Paged KV 物理页框池**。90% 里大部分是空闲待分配的 KV Block，真正水位要看指标 `gpu_cache_usage_perc` 而非 `nvidia-smi`！ |
| **误区 2**：固定并发脚本（例如 32 个协程死循环发请求）测出 P95 TTFT = 280 ms，就说明线上能稳扛相同吞吐。 | 固定并发（Closed-loop）存在经典的 **Coordinated Omission（协调遗漏）偏差**——一旦服务端变慢，客户端自动被迫放慢发包频率，人为隐藏了排队雪崩！评估生产 SLA 必须用 **Open-loop 泊松到达流（`--request-rate`）** 测出真实临界 QPS。 |
| **误区 3**：开启 CUDA Graph 就能让所有场景（包括 16K 长 Prompt Prefill 与超大 Batch）直接提速 2×。 | CUDA Graph 只消除约 **4–6 ms/步的 CPU 算子派发气泡**，不减少 GPU 硬件计算或 HBM 读写。在低并发/小模型 Decode（GPU 物理耗时 5–10 ms）提速达 **1.5×–2.0×**；但在长 Prefill 或高并发（GPU 耗时 60–200 ms）时，CPU 早已在异步流里提前发完指令，收益收敛至 < 5%。 |
| **误区 4**：调大 `max_num_seqs` 让总输出吞吐（tok/s）越高，每百万 Token 的服务成本就越低。 | 盲目推高并发一旦跨过排队膝点或打爆 KV Pool 触发频繁 Preemption（抢占重算），用户 TTFT 飙至 10 秒以上全员超时退单，**满足双 SLO 的 Goodput 断崖归零**，有效单位成本反而飙升至无穷大。 |
| **误区 5**：只要把 `temperature=0` 且用同一份权重，vLLM 与 HuggingFace Transformers 的输出必然逐字 100% 相同。 | 浮点加法不满足结合律（Batch 尺寸变化、FlashAttention 分块顺序、连续批处理内不同请求混编）都会带来 $10^{-4}\text{–}10^{-3}$ 级 Logit 微扰；一旦某步 Top-1 与 Top-2 概率非常接近，就会翻转采样结果并沿自回归蝴蝶效应分叉。上线核验应先对齐实际输入 `token_ids`，再在同前缀下比对 `logprobs` 分布而非仅凭肉眼看文本。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

许多团队把模型权重塞进 HuggingFace `model.generate()` 搭个 FastAPI 就直接上线，结果一到真实多用户并发就全面雪崩：
- **低并发时慢得离谱（CPU Launch-bound）**：单步 32 层 Transformer Decode 需要依次发射 **200–300 个细碎 CUDA Kernel**（RMSNorm、QKV、RoPE、Attention、O、Residual、MLP、Sampler）。在 Python Eager 模式下，每次 Kernel 派发开销约 **15–25 µs**，累计高达 **4–6 ms**；而在 RTX 4090 上，3B BF16 模型（6 GB 权重）单步 HBM 读取物理耗时仅需 **~6.5 ms**！CPU 派发直接吃掉近一半耗时！
- **高并发时延迟雪崩（排队论膝点 + 抢占风暴）**：盲目堆大并发而不做科学压测，系统会跨越队列饱和点，TTFT 瞬间从 100 ms 指数飙升到 15 秒，陷入“总吞吐看似挺高，但 90% 用户早已超时断开（**Goodput 归零**）”的假象。

```mermaid
flowchart LR
    subgraph Eager["PyTorch Eager Decode (~250 Launches/Step)"]
        E1["CPU Launch K1 (20us)"] --> G1["GPU K1 (15us)"]
        G1 --> E2["CPU Bubble + Launch K2"]
        E2 --> G2["GPU K2 (15us)"]
        G2 --> E3["... x250 Kernels -> Huge CPU Bubbles"]
    end
    subgraph Graph["CUDA Graph Replay (1 Launch/Step)"]
        C1["Single cudaGraphLaunch (~15us)"] --> CG["GPU Executes Full DAG Back-to-Back (Zero Bubbles)"]
    end
```

## 2. 核心原理深挖

### 2.1 vLLM（V1）与 SGLang 核心架构横向对比

两者是目前开源界最主流的两大生产级 LLM 推理引擎，在核心设计上殊途同归又各有侧重：

| 架构维度 | vLLM (V1 架构) | SGLang (SRT 运行时) |
| :--- | :--- | :--- |
| **KV Cache 前缀复用** | **Automatic Prefix Caching (APC)**：固定块链式哈希 + LRU | **RadixAttention**：动态基数树（Radix Tree），天然支持任意粒度多轮/Tree-of-Thought 复用 |
| **调度器与重叠机制** | 独立 `EngineCore` 进程 + 统一 Chunked Prefill + 持久 Batch 增量更新 | `TokenizerManager` 解耦 + **Zero-Overhead Scheduler**（1 步前瞻重叠调度） |
| **结构化输出（JSON/Regex）** | 集成 `xgrammar` / `outlines` / `guidance` 掩码解码 | **Compressed FSM（压缩有限状态机）**，支持确定性 Token 跳跃（Jump-Forward Decoding） |
| **CUDA Graph 捕获** | **Piecewise CUDA Graph**（允许把变长 Attention 挖出图外，其余线性/Norm 全部录图） | 固定 Batch 桶 CUDA Graph + 与 FlashInfer 深度协同的 Decode Graph 捕获 |
| **生态与典型强项** | 模型覆盖最广、社区与云原生生态（Kubernetes/KServe）最成熟 | Agent 多轮共享前缀、DeepSeek MLA/DP Attention 与结构化输出吞吐极强 |

### 2.2 CUDA Graph 原理、收益边界与静态 Shape 桶限制

**CUDA Graph** 允许引擎在启动预热期执行一次虚拟 Forward，把期间发射的所有 200+ 个 CUDA Kernel 节点及其依赖边一次性**录制成一张常驻 GPU 驱动的静态有向无环图（DAG）**。在线上 Decode 时，CPU 只需调用 **1 次** `cudaGraphLaunch`（耗时仅 ~15 µs），GPU 硬件命令处理器自动背靠背连续执行全部算子，彻底消灭算子间的微秒级空泡！

**工程限制与“分桶填充（Bucket Padding）”技巧**：
- CUDA Graph 录制后，所有张量的**显存虚拟地址与 Shape 必须严格不变**，且图内不允许任何 CPU-GPU 同步（如 `if tensor.item() > 0:`）。
- 但线上每步 Decode 的动态 Batch Size $B$ 随时在变（如 3、7、13、29）。引擎的做法是：**启动时提前为一组离散 Batch 桶分别录制 CUDA Graph**（例如 `B in [1, 2, 4, 8, 16, 24, 32, 48, 64, ..., 512]`）；实际运行遇到 $B=13$ 时，只需将输入原地拷贝进 `B=16` 的静态缓冲张量（尾部 3 行填 Dummy Padding），直接回放 `B=16` 的图即可！
- **收益边界公式**：设单步纯 GPU 物理耗时为 $T_{\text{gpu}}$、Eager CPU 派发总开销为 $T_{\text{cpu}} \approx 4\text{–}6\;\text{ms}$，则 CUDA Graph 理论加速比为：

  $$
  \text{Speedup}_{\text{CG}} = \frac{\max(T_{\text{gpu}},\; T_{\text{cpu}}) + T_{\text{bubble}}}{T_{\text{gpu}}} \approx 1 + \frac{T_{\text{cpu}}}{T_{\text{gpu}}}
  $$

  当模型小、并发低（$T_{\text{gpu}} \approx 5\;\text{ms}$）时，加速比高达 **1.5×–2.2×**；当并发很高或处于长 Prefill（$T_{\text{gpu}} \approx 80\;\text{ms} \gg T_{\text{cpu}}$）时，CPU 发射早已被异步隐藏，CUDA Graph 收益自然收敛至 < 5%。

### 2.3 生产级关键参数解码（为什么一启动就占 90% 显存？）

启动 vLLM / SGLang 时，最容易困惑新人的现象是：**还没发任何请求，`nvidia-smi` 就显示显存直接飙到 90%！** 这并不是内存泄漏，而是 PagedAttention 启动初始化的精确三步曲：
1. 加载模型权重 $M_{\text{weights}}$；
2. 用 `max_num_batched_tokens` 跑一次 Dummy Forward 探针，精确量出最大激活显存峰值 $M_{\text{act\_peak}}$；
3. 计算剩余可用预算 $M_{\text{kv\_budget}} = \text{gpu\_memory\_utilization} \times M_{\text{total}} - M_{\text{weights}} - M_{\text{act\_peak}} - M_{\text{graph}}$，**一次性向 PyTorch 申请整块连续大显存切分成 $N$ 个物理 KV Block**，运行期彻底告别 `cudaMalloc` 抖动！

核心调优参数速查：
- `gpu_memory_utilization`（默认 `0.90`）：越大 KV 池越宽、并发越高；但若同卡还跑 Embedding/视觉模型或遇到 CUDA Graph 峰值 OOM，需下调至 `0.80–0.85`。
- `max_model_len`：限制单请求最大上下文（适当截断如 8192/16384 可显著减小激活与 BlockTable 预留）。
- `max_num_seqs` 与 `max_num_batched_tokens`：分别控制并发请求上限与每步总 Token 预算（见第 6 章 Chunked Prefill 权衡）。
- `enable_prefix_caching`：多轮对话与 Agent 场景强烈开启（SGLang 默认开启 RadixCache）。
- `enforce_eager`：关闭 CUDA Graph（仅在启动调试、Nsight 单算子定位或极度省显存时开启，生产切勿开启）。

### 2.4 排队论膝点与 SLO Goodput 拐点分析

由排队论（M/G/1 近似），当外部请求到达率 $\lambda$（QPS）逼近单卡最大服务率 $\mu$（系统利用率 $\rho = \lambda/\mu \to 1$）时，请求在 `Waiting` 队列中的等待时间呈双曲线爆炸：

$$
W_q \propto \frac{\rho}{1 - \rho} \cdot \mathbb{E}[T_{\text{service}}]
$$

因此压测曲线必然呈现经典的 **“平缓区 → 膝点（Knee） → 悬崖区”** 三段式形态：在膝点之前，增大并发使总吞吐近线性上升，TTFT 和 TPOT 仍稳在 SLO 线内；跨过膝点后，KV Block 耗尽叠加队列积压，TTFT 呈指数起飞。定义生产黄金优化目标 **Goodput**：

$$
\text{Goodput}(\lambda) = \lambda \cdot P\!\big(\text{TTFT} \le \text{SLO}_{\text{TTFT}}\;\land\;\text{TPOT} \le \text{SLO}_{\text{TPOT}}\big)
$$

真正的单卡容量评估不是盲目把并发打到 256 看最高 tokens/s，而是找出 **Goodput 达到峰值时的临界 QPS / 并发数**。

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

让我们以生产中最经典的单卡实验——在 **1×RTX 4090（24 GB GDDR6X，有效带宽 $1008\text{ GB/s}$，BF16 Tensor Core 实测有效算力 $\sim 140\text{ TFLOPS}$）** 上用 vLLM V1 部署 **Qwen2.5-7B-Instruct（BF16，$L=28$ 层，GQA $n_{kv}=4$，$d_h=128$）**，参数设为 `--gpu-memory-utilization 0.90 --max-model-len 8192 --block-size 16`——逐笔算清启动显存、CUDA Graph 提速与 Goodput 经济账：

1. **第一步：启动初始化显存精确切分（为何空载占满 21.6 GB？）**
   - 总允许预算：$24.0 \times 0.90 = \mathbf{21.60\text{ GB}}$；
   - 模型权重（7.6B 参数 × 2 B）：$15.20\text{ GB}$；
   - Dummy Forward 峰值激活（`max_num_batched_tokens=2048`）+ 采样工作区：$\sim 1.40\text{ GB}$；
   - CUDA Graph 分桶静态池（`B in [1,2,4,...,256]` 共享内存池 + Metadata）：$\sim 0.70\text{ GB}$；
   - **静态预分配 KV Cache 池**：$21.60 - 15.20 - 1.40 - 0.70 = \mathbf{4.30\text{ GB}}$。
   - 计算单 Token KV 字节数（BF16）：

     $$
     \text{KV/tok} = 2 \times L \times n_{kv} \times d_h \times 2\text{ B} = 2 \times 28 \times 4 \times 128 \times 2 = \mathbf{57,344\text{ B}} = \mathbf{56\text{ KB/tok}}
     $$

   - 物理块（`block_size=16`）大小：$16 \times 56\text{ KB} = 896\text{ KB}$ $\Rightarrow$ 池中总块数 $N_{\text{blocks}} = \lfloor 4.30\text{ GB} / 896\text{ KB} \rfloor \approx \mathbf{5,032\text{ 块}}$（总容量 **80,512 Tokens**，可承载 **9.8 条满 8K 上下文** 或 **39 条 2K 上下文** 零抢占并发！）。

2. **第二步：低并发 vs 高并发的 CUDA Graph 步时分解**
   - 28 层 Transformer 单步 Decode 约发射 $28 \times 8 + 10 = 234$ 个 Kernel，Python Eager CPU 派发约 $T_{\text{cpu}} \approx 4.6\text{ ms}$；CUDA Graph 单次 `cudaGraphLaunch` 仅 $0.015\text{ ms}$。
   - **低并发 `B=1`（平均上下文 2K）**：
     - HBM 读取总字节 = $15.2\text{ GB}$ 权重 + $1 \times 2048 \times 56\text{ KB} \approx 15.31\text{ GB}$；
     - 物理 GPU 耗时 $T_{\text{gpu}} = 15.31 / 1008 = \mathbf{15.2\text{ ms}}$；
     - Eager 实测步时 $\approx 15.2 + 3.7\text{ (未隐藏气泡)} = \mathbf{18.9\text{ ms}}$（52.9 tok/s），CUDA Graph 实测 $\approx \mathbf{15.3\text{ ms}}$（65.4 tok/s，**提速 1.24×**；若是 Qwen2.5-3B 仅 6.2 GB 权重，$T_{\text{gpu}}=6.2\text{ ms}$，提速跃升至 **1.60×–1.85×**！）。
   - **高并发 `B=32`（平均上下文 2K）**：
     - HBM 读取总字节 = $15.2\text{ GB} + 32 \times 114.7\text{ MB} = 18.87\text{ GB}$；外加 32 条并行 GEMM 接近算力拐点，实际 $T_{\text{gpu}} \approx \mathbf{26.5\text{ ms}}$；
     - 此时 $4.6\text{ ms}$ CPU 发射已被异步 CUDA Stream 深度隐藏，CUDA Graph 相比 Eager 收益自然收窄至 **~5%–8%**，但整卡输出吞吐已飙至 $32 / 0.0265 \approx \mathbf{1,207\text{ tok/s}}$！

3. **第三步：Goodput 拐点与百万输出 Token 单位成本换算（设单卡租价 `$0.60/h`）**
   - 设 SLO 红线为 `TTFT <= 1000 ms` 且 `TPOT <= 50 ms`：
     - `C=16`：P95 TTFT = `310 ms`、P95 TPOT = `24 ms`、总吞吐 = `690 tok/s`、Goodput 达标率 = **100%** $\Rightarrow$ 有效产能 `690 tok/s`，成本 = $\frac{0.60}{3600 \times 690 / 10^6} = \mathbf{\mathrm{USD}\,0.242 / 1\text{M tok}}$；
     - `C=32`：P95 TTFT = `780 ms`、P95 TPOT = `36 ms`、总吞吐 = `1,180 tok/s`、Goodput 达标率 = **98%** $\Rightarrow$ 有效产能 `1,156 tok/s`，成本降至 **\$0.144 / 1M tok（最优帕累托甜点）**；
     - `C=64`（超过 80K KV 池容量触发抢占风暴！）：P95 TTFT 飙升至 `4,600 ms`、P95 TPOT = `71 ms`、总裸吞吐看似仍有 `1,240 tok/s`，但 Goodput 达标率跌至 **12%** $\Rightarrow$ 有效产能塌方到 `149 tok/s`，有效单位成本反飙至 **\$1.12 / 1M tok（血亏 7.8×）**！

### 2.6 单卡引擎与压测配置决策树及权衡矩阵

```mermaid
flowchart TD
    START["单卡推理上线/压测选型"] --> Q1{"工作负载是否有高比例共享前缀 / 多轮 Agent / JSON 约束?"}
    Q1 -->|"是 (多轮 Agent / Tree / 复杂 JSON)"| SGL["优先 SGLang (SRT)<br/>RadixAttention + LPM 调度 + Compressed FSM"]
    Q1 -->|"否 (通用对话 / 异构模型 / K8s 生态)"| VLLM["优先 vLLM (V1 架构)<br/>Piecewise CUDA Graph + 统一 Chunked Prefill"]
    SGL --> Q2{"目标 GPU 架构是否为 Hopper (H100/H800)?"}
    VLLM --> Q2
    Q2 -->|"是 (SM90, 超长无共享 Prefill)"| FA3["Attention 后端选 FlashAttention-3<br/>吃满 TMA + WGMMA 异步流水"]
    Q2 -->|"否 (RTX 4090/A100 或 高共享前缀/FP8 KV)"| FI["Attention 后端选 FlashInfer<br/>Cascade 共享省流量 + Plan-Run 负载均衡"]
    FA3 --> Q3{"压测目标是单卡 SLO 承压上限还是引擎极限吞吐?"}
    FI --> Q3
    Q3 -->|"生产 SLO 容量定容"| POIS["必须用 Open-loop 泊松到达 (--request-rate)<br/>找 P95 TTFT/TPOT 首次触红线的临界 QPS"]
    Q3 -->|"算子/内核吞吐上限诊断"| CLOSED["用 Closed-loop 固定并发扫频 C=1..64<br/>对比 Eager vs CUDA Graph 与 Prefix Cache 开关"]
```

| 配置旋钮 | 低延迟交互档（单流/语音 Agent） | 均衡生产甜点档（SaaS 对话/RAG） | 离线高吞吐批处理档（批量评测/抽取） |
| :--- | :--- | :--- | :--- |
| **目标优化指标** | 极致低 TTFT (<300 ms) + 高单流速率 (>80 tok/s) | 最大化双 SLO Goodput 降低 \$/1M tok | 极致整卡 tok/s，不关心单条 TTFT |
| **`max_num_batched_tokens`** | `512 – 1024`（严防大 Prefill 拖卡 Decode） | `2048`（越过 GPU 算力拐点兼顾 TPOT） | `8192 – 16384`（拉满 Tensor Core 算力） |
| **CUDA Graph** | **必开**（小 Batch 收益高达 1.5×–2.0×） | **必开**（Piecewise/分桶覆盖常见并发） | 可开可关（大 Batch GPU 耗时掩盖 CPU） |
| **Prefix Caching / Radix** | 必开（多轮热前缀直降 TTFT） | 必开（按需配 LPM 调度防抖动） | 若请求按公共系统提示词排序批跑则收益极大 |
| **量化策略** | FP8 / AWQ W4A16（单流直接翻倍提速） | FP8 权重 + FP8 KV（扩容并发 2×） | FP8 W8A8（高并发 Compute-bound 算力翻倍） |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：压测报告 P95 TTFT 仅 240 ms，上线第一天真实流量 P95 TTFT 飙到 9.2 秒！
- **现场症状**：研发用 `asyncio.Semaphore(16)` 固定并发循环压测测出吞吐 1,100 tok/s、P95 TTFT 240 ms，自信地按 `6 QPS` 切入线上；结果高峰期真实用户请求虽只有 `5.5 QPS`，TTFT 却雪崩到 9.2 秒，大量请求超时重连进一步雪上加霜。
- **排查根因**：典型的 **Closed-loop Coordinated Omission（协调遗漏）+ 长尾 Prompt 分布失真**！固定并发脚本中，16 个协程等上个请求彻底结束才发下一个，且脚本里全是 100 Token 短测试 Prompt；而线上请求按随机泊松到达（存在瞬时微突发），还混杂了 10% 的 6K–12K 长文档总结，迅速击穿 `Waiting` 队列排队奇点（$\rho \to 1$）。
- **根治方案**：① 废除纯短文本固定并发验收，统一改用官方 `benchmark_serving.py --request-rate` 配合**真实生产脱敏 Prompt/Output 长度直方图**扫频；② 开启 Chunked Prefill（`max_num_batched_tokens=2048`）阻断长文档对短对话的队头阻塞；③ 在网关层配置按 Token 预算的准入限流与 20% 突发余量。

#### 事故二：多轮 Agent 上线“当前时间提示”小需求后，集群 GPU 利用率瞬间翻倍、TTFT 暴涨 6×
- **现场症状**：某 Agent 平台原本开启 SGLang RadixAttention / vLLM APC 后多轮缓存命中率高达 93%、TTFT 仅 140 ms。一次看似无害的业务发版把 `Current UTC time: 2026-05-01 14:23:05` 插到了 System Prompt 第一行，当天集群 TTFT 暴涨至 880 ms、GPU 算力直接打满扩容告警。
- **排查根因**：Prometheus 指标 `vllm:gpu_prefix_cache_hit_rate`（或 SGLang `cache_hit_rate`）在发版瞬间从 `0.93` 垂直跌落到 `0.00`！由于前缀哈希与基数树均要求从第 0 个 Token 起逐字匹配，第 1 行每秒跳变的时间戳使后面整段 8K 静态工具 Schema 与历史对话全部失效重算。
- **根治方案**：① 建立 Prompt Compiler 静态前缀规范——所有静态系统指令、工具定义、Few-shot 严格按确定性字典序置顶，所有动态时间戳/Trace ID/用户本轮输入严格追加至末尾；② 在 CI/CD 回归测试中加入 **Prefix Cache 命中率红线门禁（必须 $\ge 80\%$）** 防止业务误改 Prompt 布局。

#### 事故三：将 `max_model_len` 从 8K 调到 32K 后，vLLM 启动阶段在 CUDA Graph Capture 环节直接 OOM 崩溃
- **现场症状**：24 GB 卡跑 7B 模型原本在 `max_model_len=8192` 下稳如泰山，业务要求放开到 `32768`，改完参数后还没接收流量，启动到 `Capturing CUDA graphs` 第 18 个桶时直接报 `torch.OutOfMemoryError`。
- **排查根因**：调大 `max_model_len` 使探针阶段预留的 BlockTable 与激活缓冲扩大，而默认 `--gpu-memory-utilization 0.90` 把几乎全部剩余显存都切给了静态 KV Pool，导致随后录制大 Batch CUDA Graph 桶（`capture_sizes` 到 256/512）时 CUDA 驱动元数据与临时 Workspace 触顶 OOM。
- **根治方案**：① 启动期根据实际并发需求限制 `--cuda-graph-max-bs 64`（或 vLLM `--compilation-config` 精简录图桶）减少静态图内存占用；② 若同机混跑视觉编码器或 Embedding，将 `--gpu-memory-utilization` 调低至 `0.82–0.85` 留出安全缓冲；③ 长上下文场景开启 FP8 KV Cache（`--kv-cache-dtype fp8`）把 KV 池有效容量直接翻倍！

**生产观测核心 Prometheus 指标速查**：
```bash
# 查看 vLLM / SGLang 暴露的实时排队、KV 水位、抢占与前缀缓存命中率
curl -s http://127.0.0.1:8000/metrics | grep -E "num_requests_(running|waiting)|gpu_cache_usage_perc|num_preemptions|prefix_cache_hit|time_to_first_token|time_per_output_token"
```

## 3. 工程实战与最小可运行代码

下面的 `bench_openai_serving.py` 是同时兼容 **vLLM** 与 **SGLang** OpenAI 接口的异步流式压测工具（依赖 `pip install openai numpy`），自动完成 Warmup、并发扫频 `[1, 4, 8, 16, 32]`，精确计算每档并发下的 **P50/P95 TTFT、P50/P95 TPOT、总吞吐与 SLO Goodput 达标率**。

```python
import argparse
import asyncio
import time
from typing import List, Tuple
import numpy as np
from openai import AsyncOpenAI

PROMPTS = [
    "Explain how GPU Shared Memory bank conflicts happen and how padding fixes them in 200 words.",
    "Derive the exact KV Cache memory formula for GQA and compare Llama-3-8B with DeepSeek MLA.",
    "Compare Static Batching and Continuous Batching with Chunked Prefill in LLM inference engines.",
    "Explain why CUDA Graph speeds up low-batch LLM decoding and what bucket padding means.",
]

async def send_one(client: AsyncOpenAI, model: str, prompt: str, max_tokens: int) -> Tuple[float, float, int]:
    t0 = time.perf_counter()
    first_tok_t = None
    out_chunks = 0
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            out_chunks += 1
    t_end = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
    tpot = ((t_end - first_tok_t) / max(1, out_chunks - 1)) if first_tok_t and out_chunks > 1 else 0.0
    return ttft, tpot, out_chunks

async def bench_concurrency(base_url: str, model: str, concurrency: int,
                            num_reqs: int, max_tokens: int,
                            slo_ttft: float = 1.0, slo_tpot: float = 0.05):
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(concurrency)

    async def worker(idx: int):
        async with sem:
            return await send_one(client, model, PROMPTS[idx % len(PROMPTS)], max_tokens)

    t_start = time.perf_counter()
    results = await asyncio.gather(*(worker(i) for i in range(num_reqs)))
    wall_s = time.perf_counter() - t_start

    ttfts = np.array([r[0] for r in results]) * 1000.0   # ms
    tpots = np.array([r[1] for r in results]) * 1000.0   # ms
    total_toks = sum(r[2] for r in results)
    throughput = total_toks / wall_s
    good = sum(1 for r in results if r[0] <= slo_ttft and r[1] <= slo_tpot)
    goodput_pct = 100.0 * good / num_reqs
    print(f"C={concurrency:2d} | Thr={throughput:7.1f} tok/s | "
          f"TTFT P50/P95={np.percentile(ttfts,50):6.1f}/{np.percentile(ttfts,95):6.1f} ms | "
          f"TPOT P50/P95={np.percentile(tpots,50):5.1f}/{np.percentile(tpots,95):5.1f} ms | "
          f"Goodput={goodput_pct:5.1f}%")
    await client.close()

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    args = p.parse_args()

    # Warmup（触发 JIT 编译与 CUDA Graph 首次热路径，不计入正式统计）
    print(f"Warmup -> {args.base_url} ({args.model}) ...")
    c = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    await send_one(c, args.model, PROMPTS[0], 32)
    await c.close()

    print("开始多并发扫频压测（SLO: TTFT <= 1000ms, TPOT <= 50ms）:")
    for conc in args.concurrencies:
        await bench_concurrency(args.base_url, args.model, conc, max(conc * 2, 16), args.max_tokens)

if __name__ == "__main__":
    asyncio.run(main())
```

### 上线前核对模型输出

给 Transformers 参考实现和 vLLM 服务发送相同的消息「把 red 翻译成中文」。先固定权重版本、适配器、分词器、精度和生成配置，使用贪心解码。把两端套用模板后的**实际词元编号**保存下来。假设参考端收到 `[1,42,9]`，服务端收到 `[1,1,42,9]`。即使屏幕上看到的文字相同，两个模型也在回答不同的输入。检查模板是否已加入开头标记，编码时是否又加了一遍。

输入对齐后，使用相同前缀逐步比较候选词与 logprob，记录第一个分歧位置。若两个候选词的分数几乎相同，较小数值差异就能交换排名；它们随后生成的前缀也随之不同。若两端选出的词元一直相同，客户端却少显示半句，则检查 EOS、停止字符串和服务端截断。进行量化实验时，每次只换一个变量，再用留出任务验证质量。

**练习。** 给出三份跟踪记录。甲的首个输入编号就不同；乙输入相同，第六步两个候选的排序互换；丙完整词元序列相同，显示文本更短。分别写出首先应检查的层，并说明还需要什么证据。参考顺序为模板与分词、相同前缀下的数值计算、停止与输出处理。[vLLM 的参考模型对照方法](https://github.com/vllm-project/vllm/blob/main/docs/contributing/model/tests.md)

**预期定量压测基线表（RTX 4090 单卡 · Qwen2.5-3B-Instruct BF16 · Prompt=256 / Out=192 · 唯一前缀防缓存作弊）**：

| 并发数 `C` | 模式 | 总输出吞吐 (tok/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | 双 SLO Goodput (`TTFT<=1s, TPOT<=50ms`) | 关键瓶颈解读 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `--enforce-eager` | ~76 | 42 / 55 | 13.1 / 14.2 | 100% | **严重 CPU Launch-bound**（派发气泡占 ~45%） |
| **1** | **CUDA Graph** | **~134** (**1.76×**) | 34 / 44 | **7.4 / 8.1** | 100% | 消除 250 次内核派发，逼近 HBM 6.5 ms 物理底线 |
| **8** | **CUDA Graph** | ~760 | 68 / 105 | 10.4 / 12.6 | 100% | 吞吐近线性拉升，单流体验依然极流畅 |
| **32** | **CUDA Graph** | ~1,890 | 210 / 430 | 16.8 / 22.4 | 100% | 接近单卡帕累托高甜点，Eager 差距缩至 ~9% |
| **64** | **CUDA Graph** | ~2,350 | 780 / 1,680 | 27.1 / 38.5 | **72%** | 跨过排队膝点，P95 TTFT 击穿 1s 红线 |
| **128** | **CUDA Graph** | ~2,210 (倒退!) | 3,900 / 7,400 | 56.2 / 81.0 | **< 10%** | KV 池打满触发频繁抢占重算，Goodput 断崖崩塌 |

**单卡推理部署上线前 8 项工程检查清单**：
1. 压测前先做 Warmup（至少 3 条不同长度请求），剔除首轮 JIT/Triton 编译与 CUDA Graph 预热抖动；
2. 严禁把“纯相同 Prompt 并发”当真实吞吐汇报——测 Prefill 能力加随机唯一前缀，测 Prefix Cache 命中则单独建多轮对照实验；
3. 同时记录 **Closed-loop 并发扫频** 与 **Open-loop 泊松 `--request-rate` 扫频**，用双 SLO Goodput 峰值而非裸吞吐作为扩容依据；
4. 核对 `transformers` 参考实现与部署服务端的 `input_ids`（防双 BOS）、前 10 步 `logprobs` 与 `stop_token_ids` 截断规则；
5. 检查引擎启动日志中的 `# GPU blocks` 与 `Maximum concurrency`，确认能覆盖业务峰值并发 × 平均上下文长度（留足 20% 余量防抢占）；
6. 确认生产配置已开启 CUDA Graph（未误留 `--enforce-eager` / `--disable-cuda-graph`），且 `chunked_prefill` 预算处于 512–2048 甜点区；
7. 接入 Prometheus/Grafana 监控 5 大核心指标：`num_requests_waiting`、`gpu_cache_usage_perc`、`num_preemptions_total`、`prefix_cache_hit_rate`、TTFT/TPOT P99；
8. 为 Agent 多轮业务落实 Prompt 静态前置规范，严禁把动态时间戳或 UUID 置于 System Prompt 头部破坏前缀缓存。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `0xA1M/tiny-inference`、`MIT 6.5940`、`HuaizhengZhang/AI-Infra-from-Zero-to-Hero`、`ai-infra-curriculum/ai-infra-engineer-learning` 与 `lishichengyan/awesome-ai-infra` 的部署经验收束到同一套工程坐标系，可以把单卡推理引擎调优归结为<strong>一条帕累托前沿曲线（Pareto Frontier）</strong>与**一张跨引擎旋钮映射表**：

1. **部署吞吐–交互性帕累托前沿与单位成本账本（`MIT 6.5940` × `ai-infra-curriculum` × `AI-Infra-from-Zero-to-Hero`）**：
   - 行业评估推理部署不再孤立汇报“最高吞吐”或“最低单流延迟”，而是画 **`Interactivity`（单用户阅读速率 $= 1000 / \text{TPOT}_{\text{ms}}$，单位 tok/s/user）vs `Throughput per GPU`（整卡输出吞吐，单位 tok/s/GPU）** 的帕累托前沿：
     - **沿曲线右移（增并发 / 大 Batch）**：总吞吐逼近 Roofline 屋顶，但单用户 `Interactivity` 因 HBM 读取权重+KV 变重而下降；
     - **整条曲线向外上方扩张（真技术红利）**：开启 CUDA Graph、切换 FlashInfer 后端、启用 RadixAttention/APC 共享前缀、或应用 AWQ/FP8 量化与投机解码，能在**不牺牲单用户交互速度的前提下同步抬高整卡吞吐**！
   - **把压测 Goodput 直接换算为业务百万 Token 成本**：

     $$
     \text{Cost}_{\text{1M output tokens}} = \frac{\text{GPU 单卡时租 (USD/h)}}{3600 \times \text{Goodput}_{\text{tok/s}} / 10^6}
     $$

     举例：单张租赁成本 `2.0 USD/h` 的 GPU 在严格满足 `TTFT <= 1s, TPOT <= 50ms` 下实测 Goodput 从 400 tok/s 优化到 1,200 tok/s，百万输出 Token 物理推理成本直接从 **1.39 USD 骤降至 0.46 USD**——这正是大厂 AI Infra 团队用量化压测向业务证明工程价值的通用语言。

2. **科学压测四步方法论（`0xA1M/tiny-inference` × `lishichengyan/awesome-ai-infra`）**：
   - **先算容量再开跑**：读模型 `config.json` 算清物理 KV 块数与最大 8K/32K 并发，确保不把 OOM 抢占误当成正常吞吐瓶颈；
   - **区分固定并发（Closed-loop）与泊松到达（Open-loop）**：固定并发测试适合探测稳态吞吐极限，但会掩盖排队雪崩（Coordinated Omission 问题）；线上 SLA 承压必须用 **Poisson 到达率（`--request-rate`）** 扫频找出 P95 TTFT 指数起飞的临界 QPS；
   - **拆分输入/输出长度敏感度**：分别固定 `(Prompt=256, Out=256)`、`(Prompt=4096, Out=128)`（重 Prefill）与 `(Prompt=512, Out=1024)`（重 Decode）三组画像，并用唯一前缀 ID 隔离 Prefix Cache 干扰（除非专门评测缓存命中收益）；
   - **单卡 Attention 后端选型指南（`flashinfer-ai/flashinfer` vs FlashAttention）**：
     - 优先选 **FlashInfer**（vLLM `VLLM_ATTENTION_BACKEND=FLASHINFER` / SGLang `--attention-backend flashinfer`）：RTX 4090/A100 等非 Hopper 架构（无 FA3）、存在高比例共享 System Prompt/文档（触发 Cascade Attention 省 $B\times$ 流量）、变长偏斜 Batch（`plan()` 负载均衡 KV-Split）或启用 FP8 KV Cache；
     - 优先选 **FlashAttention-3**（SGLang `--attention-backend fa3`）：H100/H800 上的超长无共享 Prefill（吃满 Hopper TMA + WGMMA 异步 FP8 流水线）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

把 vLLM 与 SGLang 最关键的部署参数、CUDA Graph 实现与官方压测脚本并排拆解，做到调参知其所以然：

1. **vLLM vs SGLang 生产级核心部署旋钮一一对照表**：

| 调优目标 | `vllm-project/vllm` (V1 CLI / 源码位点) | `sgl-project/sglang` (SRT CLI / 源码位点) | 工程取舍与避坑指南 |
| :--- | :--- | :--- | :--- |
| **KV 显存池比例** | `--gpu-memory-utilization 0.90`（`v1/worker/gpu_worker.py`） | `--mem-fraction-static 0.88`（`srt/model_executor/model_runner.py`） | 同卡混跑或大 CUDA Graph 桶报 OOM 时降至 `0.80–0.85` |
| **Chunked Prefill 预算** | `--enable-chunked-prefill` + `--max-num-batched-tokens 2048`（V1 默认开启） | `--chunked-prefill-size 2048`（`srt/managers/scheduler.py`） | 低于硬件拐点 $\text{AI}^*$ 伤 TTFT，过高（如 16K）砸穿 TPOT P99；单卡甜点 **512–2048** |
| **前缀复用与缓存调度** | `--enable-prefix-caching`（固定块链式哈希 APC） | 默认开启 **RadixAttention** + `--schedule-policy lpm`（可用 `--disable-radix-cache` 消融） | Agent 多轮/分支树优先 SGLang LPM；无共享随机流量可关缓存省微弱哈希/树开销 |
| **CUDA Graph 控制** | `--enforce-eager`（关闭）；V1 默认 **Piecewise CUDA Graph**（`v1/worker/gpu_model_runner.py`） | `--disable-cuda-graph` / `--cuda-graph-max-bs 256`（`srt/model_executor/cuda_graph_runner.py`） | 录图桶上限越大占静态显存越多；小并发（$C \le 16$）关闭录图 TPOT 直接恶化 30%–55% |
| **Attention 后端** | `VLLM_ATTENTION_BACKEND=FLASHINFER` 或 `FLASH_ATTN` | `--attention-backend flashinfer` / `fa3` / `triton` | 单卡 4090/A100 跑共享前缀与 GQA 强烈建议实测对比 `flashinfer` 收益 |
| **官方压测入口** | `benchmarks/benchmark_serving.py` | `python/sglang/bench_serving.py` | 均支持 `--request-rate` 泊松到达、ShareGPT/Random 数据集与 TTFT/ITL/TPOT 分位数导出 |

2. **CUDA Graph 录图源码核心差异剖析**：
   - **`sglang` (`python/sglang/srt/model_executor/cuda_graph_runner.py`)**：典型的**全模型分桶静态录图**。启动时在预定义桶列表（如 `[1, 2, 4, 8, 12, 16, 24, 32, ..., max_bs]`）上依次做 Warmup $\to$ `torch.cuda.graph(g, pool=self.graph_memory_pool)` 录图，**所有桶共享同一份 `graph_memory_pool`** 避免激活显存成倍膨胀；同时与 FlashInfer 联动，在 Replay 前由 CPU 极速刷新 `forward_batch` 固定地址张量与 `plan()` 元数据缓冲，再一键 `replay()` 零气泡跑完 32 层。
   - **`vllm` V1 (`vllm/v1/worker/gpu_model_runner.py`)**：采用独创的 **Piecewise CUDA Graph（分段静态图）**——结合 `torch.compile` 将 Transformer 切分成“除 Attention 外的所有线性层/RMSNorm/MLP 子图”和“变长 Attention 算子”两部分；把占 Kernel 数量 90%+ 的线性与 Norm 子图全部录成 CUDA Graph，而把对变长 Chunked Prefill 极其敏感的 Attention 留在图外动态调度！这样**连混合了 Chunked Prefill 和 Decode 的 Batch 也能白嫖大部分 CUDA Graph 收益**，而不局限于纯 Decode 阶段。

### 4.3 核心论文精要与复现桥梁

**SGLang**（Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, **NeurIPS 2024**）

- **解决的核心痛点**：传统推理引擎将每次 LLM 调用视为彼此孤立的独立文本请求；但真实 Agent 工作流、多轮对话、Tree-of-Thought 与 JSON 结构化抽取本质上是**多步互联的语言模型程序（LM Programs）**，存在两大浪费：(1) 跨调用的庞大共享前缀反复重算；(2) 结构化 JSON/Regex 生成中，大量固定键名和语法标点（如 `{"status": "ok", "items": [`）居然逐 Token 浪费完整的 GPU Forward。
- **三大核心机制**：
  1. **RadixAttention（基数树自动前缀复用）**：将离散 KV 显存槽位组织为带引用计数的 **Radix Tree（压缩前缀树）**，请求结束后不立刻销毁 KV，而是挂入 LRU 驱逐队列；后续任何共享任意长度前缀的调用（多轮对话、Few-shot、Agent 分支探索）自动沿树零重算命中，把缓存管理从“用户手工声明”升级为“运行时完全透明自动复用”；
  2. **Cache-Aware Scheduling（最长前缀匹配调度 LPM）**：证明在多前缀并发工作负载下，朴素 FCFS 会让不同前缀轮番互相踢出缓存（缓存命中率趋近 0%）；按 Radix Tree 已命中长度降序调度（LPM）可在理论上界内最大化前缀复用，同时辅以饥饿老化机制避免冷请求饿死；
  3. **Compressed FSM Jump-Forward Decoding（压缩有限状态机跳跃解码）**：将 JSON Schema / 正则表达式编译为确定性有限状态机（FSM），并把单出度线性链（无分支的固定语法字符串）压缩为单条跳转边；解码一旦进入确定性边，**完全跳过自回归逐字 Forward，直接把整段固定字符串一次性拼入上下文并用一次并行 Prefill 校验推进状态**，在复杂 JSON 提取任务上直接将 Decode 步数压缩 **2×–3×**！
- **单卡本地复现桥梁**：
  - 在你的单张 GPU 上分别启动 `vllm serve`（开启 `--enable-prefix-caching`）与 `python -m sglang.launch_server`（默认 RadixAttention + `--schedule-policy lpm`），运行两项对照压测：
    1. **多轮共享前缀压测**：构造 8 组不同 4K System Prompt，每组发起 5 轮随机交错请求，对比开启/关闭缓存与 FCFS vs LPM 调度下的 **P50/P95 TTFT 与缓存命中率**；
    2. **结构化 JSON 解码压测**：用 `response_format={"type": "json_schema", ...}` 强制输出嵌套工具调用 JSON，对比自由生成 vs 约束解码（XGrammar / SGLang Compressed FSM）的端到端吞吐与合规率。

**跨阶段衔接**：本节点把 [continuous-batching](/notes/03-ai-infra-basics/continuous-batching/) 的调度机制与前六章所有底座知识合成了一套真枪实弹的单卡引擎压测框架；向前迈入阶段 4 [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/) 将把单卡引擎扩展到多卡 TP 与 Prefill–Decode 物理分离集群；而面向多轮 Agent 长尾工具停顿的 KV TTL 保活（Continuum）、跨机分层卸载（Mooncake/LMCache）与非前缀检索融合（CacheBlend），则将在阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 与你的 Agent Harness 彻底合流！

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 实战实验库 | `0xA1M/tiny-inference` | 单卡 KV 容量测算、固定并发 vs 泊松扫频与分位数压测实验方法论 | [0xA1M/tiny-inference](https://github.com/0xA1M/tiny-inference) |
| 生产源码 | `vllm-project/vllm` | V1 核心 CLI 旋钮、`Piecewise CUDA Graph`（`gpu_model_runner.py`）与 `benchmark_serving.py` | [vllm-project/vllm](https://github.com/vllm-project/vllm) |
| 生产源码 | `sgl-project/sglang` | SRT 部署旋钮、`cuda_graph_runner.py` 共享池分桶录图与 `bench_serving.py` | [sgl-project/sglang](https://github.com/sgl-project/sglang) |
| 内核引擎 | `flashinfer-ai/flashinfer` | 单卡 FlashInfer vs FA2/FA3 Attention 后端选型边界与 Cascade 共享前缀收益 | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) |
| 公开课与指南 | MIT 6.5940 & 开源路线图合集 | 吞吐–交互性帕累托前沿、百万 Token 推理成本账本与线上压测排障清单 | [AI-Infra-from-Zero-to-Hero](https://github.com/HuaizhengZhang/AI-Infra-from-Zero-to-Hero) · [ai-infra-engineer-learning](https://github.com/ai-infra-curriculum/ai-infra-engineer-learning) · [awesome-ai-infra](https://github.com/lishichengyan/awesome-ai-infra) · [MIT 6.5940](https://efficientml.ai) |
| 经典论文 | Zheng et al. (NeurIPS 2024) | **SGLang**：RadixAttention 基数树、LPM 缓存感知调度与压缩 FSM 跳跃解码 | `papers/README.md` (`vllm-sglang-lab`) |

## 5. 知识掌握清单
- [ ] `[L1]` 讲清楚 vLLM（BlockTable APC + V1 统一调度）与 SGLang（RadixAttention + Zero-Overhead Overlap）的核心差异
- [ ] `[L1]` 理解启动 vLLM/SGLang 尚未收到请求就占满 90% 显存的底层原因（Dummy 激活探测 + 静态预分配 KV Pool）
- [ ] `[L1]` 清晰解释 `gpu_memory_utilization`、`max_model_len`、`max_num_seqs`、`max_num_batched_tokens`、`enforce_eager` 的作用
- [ ] `[L2]` 能定量解释低并发 Decode 为何会严重 CPU Launch-bound，以及 CUDA Graph 的加速公式与收益边界
- [ ] `[L2]` 理解 CUDA Graph 的静态地址/Shape 约束，以及分桶 Padding、共享 `graph_memory_pool` 与 vLLM Piecewise CUDA Graph 的机制
- [ ] `[L2]` 掌握规范的 Serving 压测方法（Warmup、唯一前缀隔离、Closed-loop vs Open-loop 泊松扫频、P50/P95/P99 与 SLO Goodput 拐点）
- [ ] `[L2]` 能用排队论 $W_q \propto \frac{\rho}{1-\rho}$ 与 KV 抢占机制解释高并发下 TTFT 突然指数飙升及总吞吐反降的现象
- [ ] `[L3]` 能独立核算单卡 `GPU blocks` 容量、Goodput 峰值对应的百万输出 Token 成本，并绘制 Interactivity–Throughput 帕累托前沿
- [ ] `[L3]` 能系统执行上线前精度对齐（Token ID 模板核对 → 同前缀 Logprob 比对 → 停止符/截断校验）
- [ ] `[L3]` 能基于 Prometheus 指标快速定位 Prefix Cache 失效、Coordinated Omission 压测失真与 CUDA Graph 录图 OOM 等线上事故

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现压测遥测分位数/Goodput 分析器与 CUDA Graph 摊销模型，再运行 `python scripts/run-labs.py --node vllm-sglang-lab`（`--mode bugs` 复现过载零 Goodput 与 `--enforce-eager` 陷阱）。

### Kata 输入/输出验证契约

| 核心验收模块 | 输入数据 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| **遥测分位数 & Goodput 统计** | 请求级 `(ttft_s, tpot_s, out_tokens)` 样本流 + 双 SLO 阈值 | 准确计算 P50/P95/P99 分位数、端到端吞吐与**同时满足** `TTFT<=SLO_TTFT` 且 `TPOT<=SLO_TPOT` 的 Goodput 达标率 |
| **CUDA Graph 摊销解析模型** | 单步 Kernel 数、单次 CPU Launch 耗时、GPU 物理耗时 | 准确复现低并发（$T_{\text{gpu}} \approx T_{\text{cpu}}$）1.5×–2.0× 加速，以及高并发（$T_{\text{gpu}} \gg T_{\text{cpu}}$）收益收敛 |
| **故障注入对照（`--mode bugs`）** | 过载并发流与 `--enforce-eager` 退化配置 | 精确捕捉“总吞吐看似不低但 Goodput 暴跌”与“低并发关闭 CUDA Graph 导致 TPOT 翻倍”两大典型线上退化 |

### Lab 1：单卡对比 Eager 模式 vs CUDA Graph 真实收益
1. 选一个匹配你显存的模型（24G 卡推荐 `Qwen/Qwen2.5-3B-Instruct` 或 `Qwen/Qwen2.5-7B-Instruct` AWQ/BF16；8–12G 卡推荐 `Qwen/Qwen2.5-1.5B-Instruct`）。
2. 分别用两种模式启动 vLLM（或 SGLang 同理）：
   - **默认开启 CUDA Graph**：`vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --gpu-memory-utilization 0.85`
   - **强制关闭 CUDA Graph**：`vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --gpu-memory-utilization 0.85 --enforce-eager`
3. 分别运行 `./labs/bench_openai_serving.py --concurrencies 1 4 8 16 32` 并对比记录两组的 **TPOT P50/P95** 与 **Throughput**。
4. **预期测量范围**：
   - 在 `C=1` 与 `C=4` 时，开启 CUDA Graph 后 1.5B/3B 模型的 TPOT 通常直接降低 **25%–55%**（例如从 14 ms 降至 7.5 ms，单流速度直接从 ~70 tok/s 飙到 ~130 tok/s）；
   - 到 `C=32` 高并发时，两者吞吐差距迅速收窄至 **5%–15%**。
5. **常见坑点**：测试前缀缓存与真实吞吐时，如果 32 个并发请求发送**完全相同的 Prompt**，引擎会自动命中 Prefix Cache 跳过 Prefill 导致 TTFT 虚低；要测真实 Prefill 压力需给每条 Prompt 加上随机唯一前缀 ID（如 `f"[req-{idx}] "`）！

### Lab 2：绘制单卡并发-延迟-吞吐三维曲线并接入本地 Agent Harness
1. 使用你的压测数据（追加 `C=64` 直到触及明显延迟拐点）用 `matplotlib` 绘制双轴图：横轴为并发数 $C$，左轴为总吞吐（tokens/s），右轴为 P95 TTFT（ms）与 P95 TPOT（ms），在图上画一条虚线标出满足 `TTFT <= 1000 ms, TPOT <= 50 ms` 的**最大 Goodput 并发拐点**。
2. 对比单卡 **vLLM** 与 **SGLang**（`python -m sglang.launch_server --model-path Qwen/Qwen2.5-3B-Instruct --port 8000`）在同一压测脚本下的表现，并把这套本地 OpenAI 兼容服务端地址直接接入你前面阶段写的 Agent Harness，观察端到端多轮对话因 **Prefix Caching / RadixAttention** 带来的 TTFT 暴降！

### 进阶挑战（Stretch Challenges）

- **`[S1]` 改造 Open-loop 泊松压测器**：将第 3 节 `bench_openai_serving.py` 从 `asyncio.Semaphore` 固定并发改造为 `np.random.exponential(1.0 / qps)` 泊松发包器，在同一单卡上对比 Closed-loop 与 Open-loop 在临界负载附近的 P95 TTFT 差异，亲眼捕获 Coordinated Omission。
- **`[S2]` 绘制单卡 Interactivity–Throughput 帕累托前沿**：固定同一模型，分别测完 `(BF16 Eager)`、`(BF16 CUDA Graph)`、`(AWQ/FP8 + FlashInfer)` 三条曲线，横轴画 `Interactivity (tok/s/user)`、纵轴画 `Goodput (tok/s/GPU)`，并标注单百万 Token 租赁成本下降比例。
- **`[S3]` 自动化输出一致性回归套件**：写一个 50 行脚本，对比 `transformers` 参考模型与本地 `vllm serve` 在 20 条边界用例（含多轮 Chat Template、Unicode 表情、自定义 `stop` 字符串）上的实际输入 `token_ids`、Top-5 `logprobs` 最大差值与停止原因（`finish_reason`）。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么在低并发（$B=1\text{–}4$）时开启 CUDA Graph 对 Decode TPOT 提速极其显著，但在高并发大 Batch 或长 Prefill 阶段收益明显变小？**

<details><summary>参考思路与定量要点</summary>

CUDA Graph 消除的是 **CPU 侧逐个派发 ~250 个 CUDA Kernel 的固定发射开销 $T_{\text{cpu}}$（约 4–6 ms）**，并不减少 GPU 内部的 HBM 读取字节或 FLOPs 计算量：
- **低并发/小模型 Decode**：单步真实 GPU 执行时间 $T_{\text{gpu}}$ 本身只有 4–10 ms，与 $T_{\text{cpu}}$ 同量级，CPU Launch 气泡占比高达 35%–60%，录图消除气泡后立竿见影提速 1.4×–2×；
- **高并发 Decode 或长 Prefill**：单步 $T_{\text{gpu}}$ 涨至 30–200 ms，远大于 5 ms 的 CPU 派发总和；在异步 CUDA Stream 流水线下，CPU 早在 GPU 算完前几个大算子时就把后面几百个小算子全部提前入队完毕（完全被隐藏），因此 CUDA Graph 的边际收益骤降至 < 5%。

</details>

2. **`[L1]` 以 `--gpu-memory-utilization 0.9` 启动 vLLM 时，为什么连一个请求都没发，`nvidia-smi` 就已经占满 90% 显存？这部分显存到底干嘛去了？**

<details><summary>参考思路与定量要点</summary>

这是引擎为了**彻底避免运行期 `cudaMalloc` 阻塞与外碎片**而主动做的**静态 KV Block 显存池预占**：
1. 加载完权重后，vLLM 先跑一次最坏情况的 Dummy Forward 测出激活显存峰值 + CUDA Graph 静态缓冲区占用；
2. 将 `0.90 × 总显存` 减掉上述占用后的全部剩余空间，**一次性预分配为几千个等大的物理 KV Cache Block**（即 PagedAttention 的物理页框池）；
3. 引擎日志中会明确打印类似 `# GPU blocks: 4820, Maximum concurrency for 8192 tokens: 9.4x` 的信息——`nvidia-smi` 看到的 90% 里绝大部分都是**空着待用的 KV 物理块池**，并非真的已经被请求填满！

</details>

3. **`[L2]` 随着压测并发数不断升高，为什么 TTFT 会先保持平缓，跨过某个临界点后突然呈指数级飙升？如何根据线上 SLO 反推单卡最大承载 QPS？**

<details><summary>参考思路与定量要点</summary>

这由**排队论奇点**与**显存抢占正反馈**双重叠加导致：
1. **队列拥塞效应**：当请求到达率 $\lambda$ 接近单卡服务上限 $\mu$（利用率 $\rho = \lambda/\mu \to 1$）时，根据排队论等待延迟 $W_q \propto \frac{\rho}{1-\rho}$ 呈双曲线飙升，新请求长时间卡在 `Waiting` 队列里进不了 Prefill，导致 TTFT 急剧暴涨；
2. **抢占雪崩**：一旦并发推高至物理 KV 块耗尽，引擎被迫反复踢出并重算（Recomputation）已生成了一半的请求，进一步吞噬宝贵的 Prefill 算力，使有效服务率 $\mu$ 不升反降！

**反推最大承载 QPS 方法**：用真实业务的 Prompt/Output 长度分布构造 **Poisson 泊松到达流**（而非死循环固定并发），从小到大扫 QPS（如 1, 2, 4, 6, 8 req/s），绘制 P95 TTFT 与 P95 TPOT 曲线，两条曲线首次触碰 SLO 红线（如 TTFT=1s, TPOT=50ms）的**较小 QPS 交点**，再留 15%–20% 峰值突发余量，即为线上单卡安全承载 QPS。

</details>

4. **`[L2]` 在多轮 Agent 工具调用场景（每轮对话把 8K System Prompt + 工具定义 + 历史对话完整重传，仅末尾新增 100 Token）中，对比 vLLM APC 与 SGLang RadixAttention，它们为什么能让多轮 TTFT 下降 5×–10×？如果客户端不小心在 System Prompt 开头放了一个动态时间戳 `Current time: 12:01:03`，会发生什么灾难？**

<details><summary>参考思路与定量要点</summary>

多轮 Agent 场景的 95%+ 输入 Token 与上一轮前缀逐字完全一致。开启 APC / RadixAttention 后，引擎通过链式块哈希或 Radix 前缀树直接命中这 8K 个只读历史 KV 物理块（**零重算跳过 Prefill**），只需对末尾新增的 100 个 Token 做极短的增量 Prefill，计算量从 $8100$ Token 暴跌至 $100$ Token，TTFT 直接骤降 5×–10×！

**时间戳放开头的灾难**：由于自回归 Attention 的因果依赖和链式哈希机制（第 4 章已推导），只要**第 1 个块里的任意 1 个 Token 改变**（如每秒跳动的 `Current time`），整条链后续所有 8K Token 的哈希值/前缀路径将 **100% 全部失效（Cache Hit Rate = 0%）**！工程最佳实践是：**把静态不变的 System Prompt、工具 Schema 和 Few-shot 永远放在最前面，把动态时间戳、用户当前提问永远追加到 Prompt 最末尾！**

</details>

5. **`[L2]` 同样是 CUDA Graph，vLLM V1 的 Piecewise CUDA Graph 与传统全图分桶静态录图（如早期的 Decode-only Graph）有什么本质区别？它解决了什么痛点？**

<details><summary>参考思路与定量要点</summary>

- **传统全图静态录图的痛点**：一旦开启 Chunked Prefill，每一个 Step 的 Batch 里往往同时混合了“几百个新 Prefill Token”与“几十条历史 Decode 请求”，导致 Attention 算子的输入形状、KV 页表长度与访存模式每步都在剧烈变化，传统全模型静态录图只能回退到慢速 Eager 模式，或者被迫把 Prefill 和 Decode 硬拆开调度；
- **vLLM V1 Piecewise CUDA Graph 的巧思**：通过 `torch.compile` 在图切割点将变长 Attention 节点独立“挖出”图外动态执行，而把占 Kernel 总数 90%+ 的 RMSNorm、QKV 投影、RoPE、O 投影、SwiGLU MLP 等形状仅取决于总 Token 数 `num_tokens` 的子图按分桶全部录成静态 CUDA Graph；
- **工程红利**：即使在混合 Chunked Prefill + Decode 步中，90%+ 的细碎算子发射开销依然被 CUDA Graph 消除，兼顾了统一调度低抖动与低并发零气泡两大优势。

</details>

6. **`[L3]` 上线前做回归对比时，把同一条请求以 `temperature=0` 发给 HuggingFace Transformers 与本地 vLLM，发现两者的文本输出在第 18 个 Token 处突然分叉。请给出一条严格分层、可证伪的排查链路。**

<details><summary>参考思路与定量要点</summary>

按“输入编码 → 数值计算 → 后处理截断”三层由外向内逐层剥离：
1. **第一层（模板与分词对齐）**：打印两端应用 `chat_template` 后的原始 `input_ids` 列表。高频元凶是 `add_special_tokens=True` 叠加模板自带 BOS 造成 `[BOS, BOS, ...]` 双重起始符，或 Tokenizer 版本/特殊 Token 切分不一致；
2. **第二层（固定前缀 Logprob 对比）**：在确保 `input_ids` 100% 逐位一致后，对比第 18 步（分叉点）两端的 Top-5 候选 Token 与对应 `logprobs`：
   - 若 Top-1 与 Top-2 分差仅 `< 0.01`（近乎平手），则属于正常的浮点非结合律数值微扰（Batching/FlashAttention 分块顺序/BF16 累加差异）导致排名互换，属合理行为；
   - 若第 1 步或第 18 步 Logprob 差距高达 `> 0.1`，则指向真实 Bug（权重/RoPE `theta`/量化缩放加载错误、Attention Mask 或滑动窗口配置偏差）；
3. **第三层（解码后处理核对）**：若生成 `token_ids` 完全相同但客户端显示文本更短或格式异常，则排查 `stop` 字符串、`eos_token_id` 集合配置、SSE 流式 UTF-8 跨块截断或 `max_tokens` 预算上限。

</details>

7. **`[Staff]` 线上故障排障三连追问：某单卡集群（每节点 1×H100 跑 Llama-3-8B-FP8）支撑客服 Agent，过去一周稳定在 45 QPS、P95 TTFT = 280 ms、P95 TPOT = 18 ms。周三下午在总 QPS 完全不变的情况下，P99 TTFT 突然从 420 ms 飙升到 7.8 秒、且总输出吞吐反而下降了 22%。请按三步追问拆解排查与止血方案：**
   - **追问 A（60 秒黄金指标定位）**：不登录写代码，只看 Prometheus 面板里的 4 个指标，你怎么在 60 秒内区分事故根因是“Prefix Cache 失效”、“突发超长输入队头阻塞”还是“KV 池打满触发抢占风暴”？
   - **追问 B（为什么总吞吐不升反降 22%？）**：理论上排队只会拉长等待时间，什么内部物理机制会导致引擎真实产出吞吐倒退 22%？
   - **追问 C（短期止血 vs 长期根治架构）**：给出 5 分钟内无发版止血措施，以及下周必须落地的调度/路由级架构升级。

<details><summary>Staff 级三连参考排障要点</summary>

- **追问 A（60 秒 4 指标分诊矩阵）**：
  - 看 `prefix_cache_hit_rate`：若断崖暴跌（如 85% → 5%）且平均每请求输入 Token 未变 $\Rightarrow$ **前端改了 Prompt 前缀导致缓存全失效**；
  - 看 `num_preemptions_total` + `gpu_cache_usage_perc`：若显存池水位死顶 98%–100% 且抢占计数持续飙升 $\Rightarrow$ **KV 池耗尽引发抢占风暴**（通常由平均输出长度拉长或长上下文对话滞留触发）；
  - 看 `prompt_tokens` P99 与 `num_requests_waiting`：若命中率正常、抢占为 0，但出现少量 32K+ 巨型输入且 TPOT 同步尖刺 $\Rightarrow$ **`max_num_batched_tokens` 过大或未开 Chunked Prefill 导致的队头阻塞**。
- **追问 B（吞吐倒退 22% 的物理根因）**：
  - 当发生 **KV 抢占（Preemption / Recomputation）** 时，已生成到一半的请求被迫丢弃全部 KV Block 退回 Waiting 队列，再次入队后必须把“原始 Prompt + 已生成部分”作为新 Prefill 完整重算一遍！大量宝贵的 H100 算力消耗在<strong>重复生产同一批 Token 的无用功（Goodput/Work Amplification）</strong>上；
  - 或者 Prefix Cache 失效导致原本只需算 100 Token 的请求暴涨为重算 8,000 Token，Prefill 占比从 15% 飙升至 70%，硬生生把 Decode 有效输出吞吐挤掉 22%+。
- **追问 C（短期止血 + 长期架构）**：
  - **5 分钟止血**：① 若属 Prefix Cache 失效，立刻回滚 Prompt 变更；② 若属抢占风暴，在网关临时下调单卡并发上限 `max_num_seqs` 与超长请求截断/拒绝，立断正反馈重算环；③ 确认 `--enable-chunked-prefill` 已开且预算压到 `1024–2048` 保护 TPOT；
  - **长期根治**：① 接入 **前缀感知路由（Prefix-Aware Routing）** 把同一会话固定粘滞到同一副本，防负载均衡随机打散缓存；② 将单卡混合部署演进至 **PD 分离（Prefill–Decode Disaggregation）** 彻底隔离长 Prefill 与高敏感 Decode；③ 在 CI 加入真实泊松流量与 Prefix Cache 命中率回归门禁。

</details>
