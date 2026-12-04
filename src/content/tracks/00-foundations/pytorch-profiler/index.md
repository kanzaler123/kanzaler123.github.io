---
id: pytorch-profiler
title: Profiler 与编译基础
titleEn: Torch Profiler & Compile
stage: 剖析编译层
stageEn: Profiling & Compile
stageOrder: 3
order: 1
prereqs: [pytorch-internals]
crossPrereqs: []
status: todo
deliverable: 用 torch.profiler 抓取小模型 Trace，在 Perfetto 标出 Launch 空泡并对比 torch.compile 收益
---

# Profiler 与编译基础

> **章节定位**：AI Infra 性能工程的第一铁律是 **“先观测，再假设，后优化（Profile first, never guess）”**。本章在 PyTorch 层打通 **Kineto/Perfetto 时间线剖析**、**Memory Snapshot 显存取证**，以及 **`torch.compile`（Dynamo + AOTAutograd + Inductor/Triton）算子融合直觉**，为后续深入 Roofline、手写 Triton/CUDA 与 `nsys`/`ncu` 打下坚实桥梁。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

花大价钱买了一张顶级 GPU，结果训练或推理还是慢吞吞，就像雇了一位切菜飞快的米其林主厨，却发现每小时只出 5 盘菜——你不能靠猜，得先装一台<strong>厨房高速监控（Profiler）</strong>回放时间线：

- **未融合小算子的“反复回冰柜税”**：切菜、撒盐、拌酱、装盘本来可以在案板上**一口气做完**，结果旧流程每做一步都把碗放回大冰柜（HBM 显存）再拿出来——<strong>算子融合（`torch.compile`）</strong>就是把这 5 步合成 1 趟搬运，计算量一点没少，耗时却瞬间砍掉 3–5 倍！
- **发射空泡（Launch Bubbles）**：监控回放里，如果主厨每切 2 秒钟就要干站 10 秒等前台念下一道菜（CPU Python 派发太慢），时间线上就会出现大片刺眼白块——这就是 **CPU Launch-Bound**，靠 **CUDA Graphs** 把一整套菜单一次打包塞给后厨就能抹平空泡。
- **图断裂（Graph Break）**：好不容易把菜谱打包成一条高速流水线，你偏在中间插一句“尝一口咸不咸再决定（`if x.sum() > 0:`）”，流水线被迫拦腰截断退回手工操作。

运行下面 15 行 Python 玩具，10 秒算出一条 GPU 时间线上“主厨真正在干活的比例”和“等菜单发呆的空泡比例”：

```python
# 模拟 4 个 GPU 算子在时间轴上的 [开始微秒, 结束微秒]
gpu_kernels = [(0, 12), (28, 40), (56, 68), (85, 97)]

total_span = gpu_kernels[-1][1] - gpu_kernels[0][0]
busy_us = sum(end - start for start, end in gpu_kernels)
bubble_us = total_span - busy_us

print(f"总时长: {total_span} us | GPU 实干: {busy_us} us ({busy_us/total_span:.1%})")
print(f"空泡发呆: {bubble_us} us ({bubble_us/total_span:.1%}) -> 典型 CPU 发射慢于 GPU！")
# 对比算子融合流量：5 步未融合搬运 10 次显存 vs 融合后仅搬运 2 次 -> 理论省 5x 流量
print(f"5 步逐元素算子融合 HBM 流量压缩比: {(2 * 5) / 2:.1f}x")
```

**进入本节前记住这 3 个词**：
1. **时间线空泡（Idle Gap / Bubble）**：Perfetto 里 GPU 算子块之间的白色缝隙，往往暴露了 CPU 派发慢或 `.item()` 同步停顿。
2. **算子融合（Operator Fusion）**：把连续几个访存型小算子合成 1 个 GPU Kernel，把多次慢速 HBM 读写压缩为 1 读 1 写。
3. **图断裂（Graph Break）**：`torch.compile` 遇到数据依赖 `if` 或 `.item()` 时被迫把计算图拦腰切开，导致断裂两侧无法融合。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） | 踩坑的真实代价 |
| :--- | :--- | :--- |
| **误区 1：“`nvidia-smi` 显示 GPU-Util 98%，说明我的模型已经跑满显卡算力了。”** | **完全错误！** `nvidia-smi` 的 `GPU-Util` 只统计采样窗口内“是否至少有 1 个 Kernel 处于活跃状态”，**哪怕全卡 132 个 SM 只有 1 个 SM 在龟速跑低效内存搬运，`GPU-Util` 也能高达 99%！** 真正反映算力/带宽吃满程度的是 Perfetto 空泡率、MFU（Model FLOPs Utilization）与 `ncu` 硬件吞吐计数器。 | 盯着 `GPU-Util 95%` 以为优化到头，实则卡在未融合 Memory-Bound 小算子上，真实 Tensor Core 利用率不足 12%，白白多烧 5 倍 GPU 租赁费。 |
| **误区 2：“统计 GPU 忙碌时长时，把所有 GPU Kernel 的 `dur` 直接相加除以总时长即可。”** | **多 CUDA Stream 并发执行时直接相加会算出 >100% 的荒谬利用率！** 例如 Compute Stream 与 NCCL Comm Stream 重叠执行，必须先对所有 GPU 事件区间做**时间区间合并（Interval Union / Sweep-Line Merge）**，才能得到真实的 GPU 活跃挂钟时间与准确空泡率！ | 监控脚本报出“GPU 利用率 142%”，掩盖了真实存在的同步空泡，误判通信重叠收益。 |
| **误区 3：“开着 `torch.profiler(..., with_stack=True)` 录 20 步训练，用它的耗时当正式 Benchmark 结果。”** | **Profiler 自身带有显著的观测扰动（Observer Effect）！** `with_stack=True` 会在每次 CPU 算子发射时抓 Python 调用栈，可能把 CPU 发射延迟放大 2×–4×，把原本健康的程序人为扭曲成 CPU Launch-Bound，且 20 步 Trace JSON 轻易飙到数 GB 卡死 Perfetto。 | 用 Profiler 测出虚假的“优化前后对比数据”，汇报评审现场翻车。铁律：**Profiler 只用于定性/占比定位（`wait=1, warmup=1, active=2`），正式耗时基准一律脱离 Profiler 用独立 `torch.cuda.Event` 测量！** |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

根据 **阿姆达尔定律（Amdahl's Law）**，如果只优化占总耗时 15% 的模块，就算把它提速到无限快，端到端也只能加速 `1.18×`。没有时间线剖析工具盲目改代码，几乎注定白费力气。在单卡 PyTorch Eager 模式下，绝大多数低利用率问题都逃不出三大真实痛点：

1. **未融合逐元素算子的“HBM 反复搬运税”**：Transformer 中随处可见连续小算子（例如 `x + bias → SiLU → 门控乘 → 残差加 → RMSNorm`）。Eager 模式下每一步都单独启动一个 CUDA Kernel，把几百 MB 的激活张量从极慢的 HBM 显存**完整读出再写回 5 轮**——95% 的时间全浪费在显存搬运上，算力单元（ALU/Tensor Core）几乎全程在摸鱼。
2. **CPU 发射空泡（Launch-Bound Bubbles）**：在 Batch 较小或自回归 Decode 阶段（$B=1$），单个小算子在 GPU 上只算 `2–5 µs`，但 CPU 走完 Python 字节码 + ATen Dispatcher + `cudaLaunchKernel` 需要 `10–25 µs`！在 Perfetto 时间线上，GPU 流上出现大片刺眼的空白间隙，显卡利用率跌到 `< 30%`。
3. **瞬时显存尖峰（Transient OOM Spike）**：在 step 结尾打印 `memory_allocated()` 一切正常，但跑到一半突然 OOM——往往是因为某一行代码瞬间物化了巨型中间张量（如 FP32 的 `[B*S, Vocab=128000]` 交叉熵 logits 瞬间吃掉数 GB），不靠时间线显存快照根本抓不到元凶。

```mermaid
flowchart LR
    PY["Python Bytecode (Eager Model)"] --> DYN["TorchDynamo (PEP 523 Frame Hook + FX Graph + Guards)"]
    DYN -->|"Clean Full Graph"| AOT["AOTAutograd (Joint Fwd+Bwd Graph & Activation Partitioning)"]
    DYN -.->|"Graph Break (data-dependent if / .item / print)"| EAGER["Fallback to Python Eager (No Cross-Break Fusion!)"]
    AOT --> IND["TorchInductor (Loop Fusion + Triton Kernel Codegen)"]
    IND --> GPU["Fused GPU Kernel (1 HBM Read + On-Chip SRAM + 1 HBM Write)"]
```

## 2. 核心原理深挖

### 2.1 `torch.profiler`（Kineto/CUPTI）与 Perfetto 时间线四象限诊断

`torch.profiler.profile` 底层集成 **Kineto** 与 NVIDIA **CUPTI** 硬件事件库，同时采集 CPU 线程活动（Python 调用栈、ATen 算子、`cudaLaunchKernel`）与 GPU Stream 上的真实硬件 Kernel 执行块，并用 `correlation_id` 连线把“哪一行 Python 发射了哪一个 GPU Kernel”精准对应。导出 JSON 拖入 **[Perfetto UI](https://ui.perfetto.dev/)** 后，90% 的宏观性能瓶颈都能靠肉眼识别四种经典波形：

| 宏观瓶颈类型 | Perfetto 时间线视觉特征 | 底层成因 | 核心优化手段 |
| :--- | :--- | :--- | :--- |
| **Compute-Bound（算力受限）** | GPU Stream 被密集的 `gemm`/`flash_attn` 块填满，无缝隙，CPU 远远领先 | Tensor Core 饱和（最健康状态） | BF16/FP8 低精度、算法级降 FLOPs（GQA/MoE） |
| **Memory-Bound（访存受限）** | GPU 排满大量短小的 `elementwise`/`softmax`/`norm` 块，无大空泡但算力极低 | 算术强度低，反复读写 HBM | **`torch.compile` 算子融合**、手写 Triton 融合算子 |
| **CPU Launch-Bound（发射受限）** | GPU 算子之间出现**大片白色空泡（Idle Gaps）**，CPU 线程 100% 满载发射 | Python/ATen 派发慢于 GPU 执行 | **`torch.compile(mode="reduce-overhead")`**（CUDA Graphs）、去除 `.item()` 同步 |
| **Data / H2D Stall（数据阻塞）** | GPU 与主线程同时停摆，等待 `DataLoader` 或同步 `cudaMemcpyAsync` | 磁盘/CPU 预处理慢，或未使用锁页内存 | `pin_memory=True`、`non_blocking=True`、异步预取与增大 `num_workers` |

> **抓取规范**：务必使用 `schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)`，跳过冷启动且只录 2–4 步（避免 Trace JSON 膨胀到数 GB 把浏览器卡崩）。

### 2.2 算子融合的第一性原理：HBM 流量量化模型

设一个中间激活张量字节数为 $N$（例如 BF16 `[32, 2048, 4096]`，$N = 512\text{ MB}$），连续执行 $K$ 个逐元素（Elementwise）运算。在 Eager 模式下，每个算子各自从 HBM 读 $N$ 字节、写回 $N$ 字节，外加 $K$ 次内核启动开销 $t_{\text{launch}}$；而在融合后的单一 Triton Kernel 中，数据只需从 HBM 读入寄存器/SRAM 一次，连续做完 $K$ 步运算后再写回 HBM 一次：

$$
\text{Traffic}_{\text{eager}} \approx 2K \cdot N, \qquad \text{Traffic}_{\text{fused}} = 2 \cdot N
$$

对于访存受限的逐元素链路，理论加速比公式为：

$$
S_{\text{fusion}} = \frac{T_{\text{eager}}}{T_{\text{fused}}} \approx \frac{\frac{2K \cdot N}{\text{BW}_{\text{HBM}}} + K \cdot t_{\text{launch}}}{\frac{2N}{\text{BW}_{\text{HBM}}} + t_{\text{launch}}} \xrightarrow{\text{大张量}} K
$$

以单张 RTX 4090（$\text{BW}_{\text{HBM}} \approx 1008\text{ GB/s}$）为例：$K=5$ 个未融合算子处理 `512 MB` 张量需搬运 `~5 GB`（耗时 `~5 ms`），融合后仅搬运 `~1 GB`（耗时 `~1 ms`），单靠算子融合即可白赚 **4×–5×** 真实提速，且彻底消灭中间激活显存峰值！

### 2.3 `torch.compile` 三级编译管线与 Graph Break 治理

PyTorch 2.x 的 `torch.compile` 并非静态图框架，而是依托三级协同引擎在保持 Python 动态灵活性的同时自动产出高性能融合 Kernel：

1. **TorchDynamo（前端图捕获）**：利用 CPython **PEP 523** 帧评估钩子（`_PyInterpreterState_SetEvalFrameFunc`）在字节码层面动态拦截 Python 函数，符号追踪出纯张量计算图（**FX Graph**），并生成超轻量的 C++ **Guards**（检查输入张量的 `shape`/`dtype`/`device` 与全局变量是否变化）。
   - **Graph Break（图断裂）**：一旦遇到依赖张量数值的 Python 控制流（`if x.sum() > 0:`）、隐式同步（`.item()`、`print(x)`）或不可追踪的第三方 C 扩展，Dynamo 只能在此处**截断计算图**，切回原生 Python 解释器执行完再开启下一段子图。**图断裂两侧的算子绝对无法融合**，且可能诱发高频重编译（Recompilation），让 `torch.compile` 反而比 Eager 更慢！
2. **AOTAutograd（联合前反向图优化）**：提前把前向图和反向求导图一并追踪出来，通过 **Min-Cut Partitioner（最小割激活划分）** 智能决定哪些廉价中间结果在反向时直接重算（等价于自动细粒度 Activation Checkpointing）以换取更低显存占用。
3. **TorchInductor（后端代码生成）**：将 FX 图下降为循环级 IR，自动完成 Pointwise/Reduction 算子融合，在 GPU 端直接编译生成 **OpenAI Triton** 代码（在 CPU 端生成 C++/OpenMP）。

工程调优中最常用的 `torch.compile` 模式与调试开关对比：

| 配置 / 环境变量 | 底层额外动作 | 适用场景与代价 |
| :--- | :--- | :--- |
| `mode="default"` | Dynamo + AOTAutograd + Inductor 融合 Triton Kernel | **通用首选**，编译快，无额外显存代价 |
| `mode="reduce-overhead"` | 在融合基础上自动录制 **CUDA Graphs** 整图一键回放 | **根治 CPU Launch 空泡**（小 Batch / Decode 神器）；要求输入静态 Shape 且多占少量静态缓冲区 |
| `mode="max-autotune"` | 自动网格搜索最优 GEMM / Triton Tile 超参并融合 Epilogue | 追求极限吞吐的线上推理；首次编译耗时较长（分钟级） |
| `fullgraph=True` / `dynamic=True` | 遇任何 Graph Break 直接报错 / 启用符号维度避免变长重编译 | CI 质量门禁保证零断裂 / 应对 LLM 变长序列 `seq_len` |
| `TORCH_LOGS="graph_breaks,recompiles,output_code"` | 在终端直接打印所有图断裂原因、重编译触发点与**生成的完整 Triton 源码** | 学习 Inductor 融合机制与排查编译负优化的终极 X 光机 |

### 2.4 显存时间线取证：PyTorch Memory Snapshot

`torch.profiler` 侧重时间维度，排查显存峰值与碎片则配合 PyTorch 原生 **Memory Snapshot**：

```python
torch.cuda.memory._record_memory_history(max_entries=100_000)
# ... 运行 2-3 个典型 Forward + Backward Step ...
torch.cuda.memory._dump_snapshot("mem_snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

把生成的 `mem_snapshot.pickle` 拖进官方离线网页工具 **[pytorch.org/memory_viz](https://pytorch.org/memory_viz)**（数据纯浏览器本地解析不上传），即可看到横轴为时间、纵轴为显存地址的彩色“显存瀑布图”，悬停任意色块即可直接看到对应的精确 Python 代码行号与张量大小，瞬时尖峰和未释放泄漏一览无余。

### 2.5 全过程手算与逐帧推演（Worked Trace & Fusion Walkthrough）

#### 演练 A：多流重叠 Chrome Trace 的精确区间合并与瓶颈归类手算
假设从 `torch.profiler` 导出的一个单 Step Trace（总窗口 $t \in [1000, 3000]\ \mu\text{s}$，`total_span_us = 2000 µs`）包含以下 6 条 `ph == "X"` 事件：
1. `[GPU Compute Stream 7]` `gemm_qkv`：`[1000, 1400]`（`dur = 400 µs`）
2. `[GPU Comm Stream 12]` `ncclAllReduce`：`[1250, 1750]`（`dur = 500 µs`，与 `gemm_qkv` 重叠 `150 µs`！）
3. `[CPU Main Thread]` `aten::item`：`[1750, 2250]`（`dur = 500 µs`，强行等待 D2H 标量同步！）
4. `[GPU Compute Stream 7]` `fused_swiglu`：`[2260, 2460]`（`dur = 200 µs`）
5. `[GPU Compute Stream 7]` `gemm_down`：`[2600, 3000]`（`dur = 400 µs`）

**逐步手算核验**：
- **Step 1（错误直加陷阱）**：直接把 4 个 GPU 事件耗时相加得 $400 + 500 + 200 + 400 = 1500\ \mu\text{s}$（误算 GPU 利用率为 `75.0%`），重复计入了 `[1250, 1400]` 的 150 µs 重叠区！
- **Step 2（正确区间合并 Merge Intervals）**：
  - 按 `start` 排序：`[1000, 1400], [1250, 1750], [2260, 2460], [2600, 3000]`；
  - 合并前两段交叠区得 `[1000, 1750]`（长度 `750 µs`），后两段互不交叠分别为 `200 µs` 与 `400 µs`；
  - **真实 GPU 活跃总时长**：`gpu_active_us = 750 + 200 + 400 = 1350 µs`；
  - **真实 GPU 利用率**：`1350 / 2000 = 67.5%`；**发射/同步总空泡**：`launch_bubble_us = 650 µs`（占比 `32.5%`）。
- **Step 3（同步停顿归类）**：检测 `aten::item` 同步停顿 `500 µs`，占总时间窗 `500 / 2000 = 25.0% >= 20%` → 自动诊断为 **`sync_stalled`（同步停顿主导）**！消灭这一句 `.item()` 后，GPU 活跃占比将立涨至 `1350 / 1500 = 90.0%`！

#### 演练 B：不同张量规模下算子融合与 Launch 税的定量拐点手算
设 GPU 有效 HBM 带宽 $\text{BW} = 1000\text{ GB/s} = 10^6\text{ Bytes}/\mu\text{s}$，单次 Kernel 发射开销 $t_{\text{launch}} = 15\ \mu\text{s}$，连续 $K = 5$ 个逐点算子融合为 1 个 Kernel：
- **场景 1（小张量 Decode 阶段，$N = 256\text{ KiB} \approx 2.62 \times 10^5\text{ B}$）**：
  - Eager：`2 * 5 * 0.262 µs + 5 * 15 µs = 2.62 + 75.0 = 77.62 µs`（**96.6% 时间全是 CPU 发射税！**）
  - Fused：`2 * 0.262 µs + 15 µs = 0.52 + 15.0 = 15.52 µs` → 提速 **`5.00×`**（主要由**削减 Launch 次数**贡献，而非 HBM 带宽！）
- **场景 2（大张量 Prefill/训练阶段，$N = 128\text{ MiB} \approx 1.342 \times 10^8\text{ B}$）**：
  - Eager：`2 * 5 * 134.2 µs + 75 µs = 1342 + 75 = 1417 µs`（**94.7% 时间全是 HBM 读写！**）
  - Fused：`2 * 134.2 µs + 15 µs = 268.4 + 15 = 283.4 µs` → 提速 **`5.00×`**（主要由**消灭 $4\times 2N$ 次 HBM 搬运**贡献！）

### 2.6 性能剖析工具选型决策树与分层定位矩阵

```mermaid
flowchart TD
    S["发现模型训练或推理吞吐低于预期 / 突然 OOM"] --> Q1{"是否发生 CUDA OOM<br/>或显存周期性爬升?"}
    Q1 -->|"是"| M1["PyTorch Memory Snapshot<br/>(_record_memory_history + memory_viz)<br/>定位瞬时尖峰与泄漏引用行号"]
    Q1 -->|"否 (性能慢)"| Q2{"需要看 Python 代码行号映射<br/>还是跨进程/NCCL/内核细节?"}
    Q2 -->|"先查 Python 算子级热点<br/>(.item / DataLoader / 碎核)"| P1["Layer 1: torch.profiler + Perfetto UI<br/>(schedule wait=1, warmup=1, active=2)<br/>3 分钟识别四象限宏观瓶颈"]
    P1 -->|"发现大量未融合小算子或空泡"| P2["开启 torch.compile + TORCH_LOGS<br/>(graph_breaks / recompiles / output_code)"]
    P1 -->|"发现多卡 NCCL 阻塞或 OS/CPU 抖动"| P3["Layer 2: NVIDIA Nsight Systems (nsys)<br/>零 Python 失真全局系统与多流时间线"]
    Q2 -->|"跨进程 / 多卡 / C++ 扩展宏观调度"| P3
    Q2 -->|"已锁定单个热点 GPU Kernel<br/>想逼近硬件 90%+ 峰值"| P4["Layer 3: NVIDIA Nsight Compute (ncu)<br/>精确采集 Roofline / Occupancy / Warp Stall / Bank Conflict"]
```

| 剖析工具 | 剖析粒度 | 观测开销（失真度） | 最擅长抓捕的真凶 | 不擅长的盲区 |
| :--- | :--- | :---: | :--- | :--- |
| **`torch.profiler` + Perfetto** | Python 栈 → ATen → GPU Kernel | 中（`with_stack=True` 较高） | `.item()` 同步、DataLoader 卡顿、未融合碎核、Python Launch 空泡 | 多机 NCCL 底层细节、单 Kernel 内部寄存器/L1/Bank 冲突 |
| **PyTorch Memory Snapshot** | 单次 `cudaMalloc`/Allocator 分配与释放 | 极低（仅录元信息） | 瞬时 `logits` 显存尖峰、梯度图未 `detach` 泄漏、缓存碎片 | 无法反映计算耗时与 Kernel 调度 |
| **Nsight Systems (`nsys`)** | OS 线程 + CUDA API + 多流 + NCCL + NVTX | **极低（生产级）** | 多卡通信重叠率、PCIe/NVLink 争抢、CUDA Graph 回放缝隙 | 看不到单 Kernel 内部 Warp 指令停顿原因 |
| **Nsight Compute (`ncu`)** | 单个 GPU Kernel 硬件微架构计数器 | 极高（重放 Kernel 数十次） | 显存合并度、SMEM Bank Conflict、Tensor Core 利用率、Register Spilling | 无法看全局多算子时间线与 Python 发射空泡 |

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：每步打印一次 `loss.item()` 与梯度范数监控，把 8 卡训练吞吐悄悄拖慢 38%
- **事故现象与监控特征**：
  - 训练脚本逻辑正确、Batch Size 饱满，但 Perfetto 时间线上每个 Step 的末尾和反向传播中间出现两道长达 `12 ms` 的惨白 GPU 空窗，前方的 CPU 线程被一根长长的 `aten::_local_scalar_dense → cudaStreamSynchronize` 柱子死死钉住。
- **底层根因传导链**：
  - 开发者在训练循环里每步都写了 `if math.isnan(loss.item()): ...` 和 `wandb.log({"grad_norm": norm.item()})`。
  - `.item()` 强行阻断了 CPU 原本领先 GPU 的异步发射队列（Async Command Queue），迫使 CPU 停下来傻等 GPU 把此前排队的全部数百个 Kernel 算完、再通过 PCIe 传回这 4 个字节标量后，CPU 才能开始发射下一步的 DataLoader 和前向 Kernel——GPU 在同步结束后重新陷入空窗等待 CPU 填满队列！
- **一线诊断命令与核验指标**：
  ```bash
  # 1. 导出 2 步 Trace 并用本节 Kata 脚本直接扫描 sync_stalls
  python -c "import json; d=json.load(open('trace_transformer.json')); print([e['name'] for e in d['traceEvents'] if 'Synchronize' in e.get('name','') or 'item' in e.get('name','')][:15])"
  # 2. 用 torch.cuda.set_sync_debug_mode('warn') 在开发期把一切隐式 GPU->CPU 同步直接告警抓现行！
  python -c "import torch; torch.cuda.set_sync_debug_mode('warn'); x=torch.randn(4, device='cuda'); _=x.sum().item()"
  ```
- **生产级修复方案与防回归门禁**：
  1. 在训练热循环内严格禁止每步 `.item()`：仅在每隔 `N=50~100` 步的日志步将异步累计的 0-D GPU Tensor `running_loss += loss.detach()` 一次性拷回 CPU；
  2. NaN 检查改用 GPU 端非阻塞 `torch.isfinite(loss)` 结合 `GradScaler` 或异步检查步；
  3. **CI 门禁**：在单步测试中使用 `torch.cuda.set_sync_debug_mode("error")` 验证前向+反向+优化器步零意外同步！

#### 事故二：PyTorch 默认循环 `AdamW` 在 Perfetto 里爆出 600 个碎小 Kernel，导致小 Batch 吞吐翻倍受阻
- **事故现象与监控特征**：
  - 抓取 7B LoRA 或中小 Transformer 训练 Trace，发现 Forward + Backward 一共只占 55% 时间，而 `optimizer.step()` 竟然吃掉了 **45% 的挂钟时间**！放大 Perfetto 发现 `optimizer.step()` 区域密密麻麻排着 600 多个宽仅 `3 µs` 的独立 `elementwise_kernel`，中间全是 `15 µs` 宽的白色 CPU 发射缝隙！
- **底层根因传导链**：
  - 旧版或默认配置的 `torch.optim.AdamW(params)` 对模型里每一个独立参数张量（`weight`、`bias`、`norm` 共几百个）各自在 Python `for p in group["params"]:` 里逐个发射一连串小 Kernel（更新 `exp_avg`、`exp_avg_sq`、`p.data`），CPU 发射税彻底淹没实际计算！
- **一线诊断命令与核验指标**：
  ```bash
  # 检查 Profiler 表格中 Optimizer.step 占比与 Kernel 发射总数
  python -c "import inspect, torch; print(inspect.signature(torch.optim.AdamW))"
  ```
- **生产级修复方案与防回归门禁**：
  1. 将优化器一行升级为 **`torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)`**（单融合 Multi-Tensor Kernel 一次性更新全组参数，把 600+ 次 Kernel 发射压缩到数次，Optimizer 耗时通常暴降 **5×–10×**！）；若设备/配置不支持 `fused=True`，次选 `foreach=True`；
  2. 配合 `optimizer.zero_grad(set_to_none=True)` 消灭额外的清零 `memset` 写流量。

#### 事故三：Step 末尾显存仅占 55%，却在第 2 步前向尾部神秘触发 `CUDA OOM`
- **事故现象与监控特征**：
  - 24 GB 显存卡微调 Qwen-1.5B（`seq_len=4096, vocab=151936`）。日志在每个 Step 结束打印 `allocated = 13.2 GB / 24 GB`，可只要把 `batch_size` 从 1 提到 2 立刻在 `loss = F.cross_entropy(logits, labels)` 处爆出 `CUDA out of memory: Tried to allocate 4.53 GiB`。
- **底层根因传导链**：
  - 大词表输出头一次性物化了 FP32 `logits` `[B=2, T=4096, V=151936]` $= 2 \times 4096 \times 151936 \times 4\text{ B} = \mathbf{4.98\text{ GB}}$，紧接着 `F.cross_entropy` 内部还要再分配一份等大 `4.98 GB` 的 `log_softmax` 中间缓冲，瞬间叠加 **~10 GB 瞬时尖峰**打爆显存！但由于它很快在 `backward` 后释放，在 Step 末尾打点监控根本抓不到！
- **一线诊断命令与核验指标**：
  ```python
  # 录制显存历史快照，即使 OOM 崩溃也会在 except 块里完整保留崩溃前一微秒的现场！
  torch.cuda.memory._record_memory_history(max_entries=100_000)
  try:
      run_training_step()
  except torch.cuda.OutOfMemoryError:
      torch.cuda.memory._dump_snapshot("oom_crash.pickle")
      raise
  ```
- **生产级修复方案与防回归门禁**：
  1. 用 `pytorch.org/memory_viz` 打开 `oom_crash.pickle`，一眼锁定 `lm_head` / `cross_entropy` 处的红色巨型尖峰；
  2. 替换为分块 **Fused Linear Cross-Entropy（如 `Liger-Kernel`，详见 [`blackwell-cute-fp4`](/notes/04-ai-infra-advanced/blackwell-cute-fp4/)）**，把 10 GB 瞬时尖峰压到 `< 600 MB`；同时在外部碎片明显时配置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`！

## 3. 工程实战与最小可运行代码

下面这份单卡脚本（`profiler_compile_lab.py`）同时完成两个核心实战：（1）用 `torch.profiler` 剖析一个迷你 Transformer Block 的 Forward + Backward 并导出 `trace_transformer.json` 供 Perfetto 查看；（2）对比 5 步连续逐元素/归一化链路在 Eager、`torch.compile(default)` 与 `torch.compile(reduce-overhead)` 下的耗时、Kernel 数量与精度一致性。

> **强烈推荐运行命令**（同时打印 Inductor 自动生成的 Triton Kernel 源码与图断裂报告）：
> `TORCH_LOGS="graph_breaks,output_code" python profiler_compile_lab.py`

```python
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, schedule


# === Part 1: 待融合的 5 步连续算子链路（高 HBM 搬运税典型代表） ===
def unfused_swiglu_rms(x: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    h = x + bias                             # Op 1: HBM R/W
    h = torch.nn.functional.silu(h)          # Op 2: HBM R/W
    h = h * gate                             # Op 3: HBM R/W
    h = h + x                                # Op 4: Residual HBM R/W
    rms = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
    return h * rms * w                       # Op 5: RMSNorm HBM R/W


# === Part 2: 迷你 Transformer Block（用于 Perfetto Trace 剖析） ===
class MiniTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 16):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        return x + self.mlp(self.ln2(x))


def cuda_bench(fn, args, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        out = fn(*args)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        out = fn(*args)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("需要单卡 NVIDIA GPU 运行 Profiler 与 Inductor Triton 编译。")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(device)} | dtype={dtype}\n")

    # 1. Eager vs torch.compile 算子融合实测
    x = torch.randn(16, 1024, 2048, device=device, dtype=dtype)
    gate = torch.randn_like(x)
    bias = torch.randn(2048, device=device, dtype=dtype)
    w = torch.ones(2048, device=device, dtype=dtype)

    t_eager, ref = cuda_bench(unfused_swiglu_rms, (x, gate, bias, w))
    compiled_def = torch.compile(unfused_swiglu_rms, mode="default", fullgraph=True)
    t_def, out_def = cuda_bench(compiled_def, (x, gate, bias, w))

    max_diff = (ref.float() - out_def.float()).abs().max().item()
    print(f"[Fusion] Eager: {t_eager:.3f} ms | torch.compile(default): {t_def:.3f} ms "
          f"| Speedup: {t_eager / t_def:.2f}x | max_diff={max_diff:.2e}\n")

    # 2. 使用 torch.profiler 抓取小 Transformer Block 的 Forward + Backward Trace
    model = MiniTransformerBlock().to(device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    inp = torch.randn(8, 512, 1024, device=device, dtype=dtype)

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = model(inp).pow(2).mean()
            loss.backward()
            opt.step()
            prof.step()

    prof.export_chrome_trace("trace_transformer.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
    print("\n已导出 trace_transformer.json -> 打开 https://ui.perfetto.dev 拖入分析时间线！")


if __name__ == "__main__":
    main()
```

> **Windows 特别提示**：TorchInductor 生成 Triton Kernel 依赖 Linux 下的 `triton` 后端；如果你在 Windows 上开发，建议在 **WSL2（Ubuntu + NVIDIA CUDA）** 中运行 `torch.compile` 实测（`torch.profiler` 与 Perfetto 在原生 Windows 与 WSL2 均可直接运行）。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`Stanford CS336`（Profiling & Benchmarking 讲义）**、**`GPU MODE`（`torch.profiler` / Perfetto / `torch.compile` 全栈专题）**、**PyTorch 2（ASPLOS 2024）论文**，以及 **`vllm-project/vllm` / `sgl-project/sglang` 生产编译与 CUDA Graph 架构** 放在同一套性能工程闭环中，你可以建立一张极清晰的三步决策地图：**先用时间线定位“三座大山”之一 → 再按瓶颈选“算子融合 vs CUDA Graph” → 最后用分层 Profiler 下钻到硬件极限**。

1. **三层剖析工具的渐进职责边界（`CS336` × `GPU MODE`）**：
   - **第一层：`torch.profiler` + Perfetto（PyTorch 算子级）**：带完整 Python 调用栈与 `correlation_id` 连线，最适合抓 **CPU Launch-Bound 空泡**、**隐式同步（`.item()`）**、**DataLoader 供给断流**与 **未融合逐元素小算子碎片**；注意 `with_stack=True` 自身有 CPU 采集开销，因此必须配合 `schedule(wait=1, warmup=1, active=2)` 且只用于定性定位，精确耗时看独立 `cuda.Event`。
   - **第二层：NVIDIA Nsight Systems（`nsys`，系统全局时间线级）**：零 Python 包装失真，同时透视多进程 CPU 线程、OS 调度、CUDA Stream、NCCL 集合通信与 PCIe/NVLink 重叠。
   - **第三层：NVIDIA Nsight Compute（`ncu`，单 Kernel 硬件计数器级）**：针对热点单算子输出精确 SM Occupancy、L1/L2 命中率、Warp Stall 归因与 Roofline 打点。
2. **两大加速引擎的互补本质：算子融合（Inductor/Triton）vs 整图回放（CUDA Graphs）**：
   - **`torch.compile`（TorchDynamo + AOTAutograd + TorchInductor）** 解决的是 **Memory-Bandwidth-Bound（HBM 反复读写）**：把 $K$ 个逐元素/归约算子合并成 1 个 Triton Kernel，将 HBM 流量从 $2KN$ 压缩至 $2N$，同时通过 AOTAutograd 最小割自动消减训练中间激活。
   - **CUDA Graphs（`mode="reduce-overhead"` 或推理引擎手动录制）** 解决的是 **CPU Launch-Bound（GPU 空泡）**：把几十~几百个 Kernel 的拓扑与固定指针录制成一张硬件命令图，运行时 CPU 仅发一条 `cudaGraphLaunch`（`~3–5 µs`），直接把 30 层 Transformer 的数百次 Python/ATen 发射开销压成单次触发！

| 瓶颈现象（Perfetto 证据） | 核心根因 | `torch.compile`（默认融合）收益 | CUDA Graph 录制回放收益 | 生产推理引擎（vLLM / SGLang）组合策略 |
| :--- | :--- | :--- | :--- | :--- |
| **长串 `add`/`silu`/`norm` 紧挨无空隙，GPU 算力低** | HBM 带宽受限（低算术强度） | **极大（2×–5×）**：融合为单 Triton Kernel | 较小（未减少 HBM 读写次数） | 开启 Inductor 融合 Norm / RoPE / SwiGLU Epilogue |
| **小 Batch / Decode 期 GPU 出现大片白色空泡，CPU 满载** | CPU Launch-Bound（发射慢于计算） | 中等（减少 Kernel 数量但仍有发射开销） | **极大（1.5×–3×）**：单次 `cudaGraphLaunch` 抹平空泡 | 按离散 Batch 档位（`1,2,4,8,16...`）录制 CUDA Graphs + Padding |
| **动态变长 Attention + 分页 KV-Cache** | 每步 `seq_len` 与 BlockTable 动态变化 | 易触发重编译或无法静态融合 Attention | 整图录制易失效 | **vLLM Piecewise Compile**（在 Attention 处切图）或 **SGLang 静态缓冲 + `CudaGraphRunner`** |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `pytorch/pytorch` × `GPU MODE`：`torch.compile` 三级管线源码脉络
- **第一级 TorchDynamo（字节码捕获与续体生成）**：
  - 核心路径：`torch/_dynamo/eval_frame.py`（挂载 CPython PEP 523 钩子）、`torch/_dynamo/symbolic_convert.py`（逐条解释 Python 字节码构建 FX 图）、`torch/_dynamo/guards.py`（生成高速 C++ Guard 校验链）。
  - **Graph Break 的真实底层动作**：遇到不可追踪操作（如 `if x.sum() > 0:`）时，Dynamo 并非简单“报错放弃”，而是把断裂点**之前**的指令编译为子图 A，把断裂点**之后**的剩余字节码动态重组成一个新的 Python **续体函数（Continuation Function）**，先回退 Eager 执行完条件分支，再对续体函数重新进入 Dynamo 编译子图 B。虽然保证了 100% 语义正确性，但子图 A 与 B 之间失去跨界融合机会且多出一轮 Guard 检查与帧切换。
- **第二级 AOTAutograd（假张量追踪与最小割激活划分）**：
  - 核心路径：`torch/_functorch/aot_autograd.py`（使用零显存占用的 `FakeTensor` 提前联合追踪前向+反向图）、`torch/_functorch/partitioners.py`（`min_cut_rematerialization_partition`）。
  - **工程巧思**：AOTAutograd 把“哪些前向中间激活需要存进 HBM 留给反向，哪些便宜算子（如 `silu`/`mul`）宁可在反向时顺手重算”建模为图论的 **最小割（Min-Cut / Max-Flow）问题**——以显存字节数作为边权、禁止割断昂贵的 GEMM 节点，自动产出显存与速度双优的前反向划分！
- **第三级 TorchInductor（循环级 IR 与 Triton 代码生成）**：
  - 核心路径：`torch/_inductor/ir.py`（`Pointwise`、`Reduction`、`ExternKernel`）、`torch/_inductor/scheduler.py`（融合决策器，决定哪些 `SchedulerNode` 共享同一循环边界并合并）、`torch/_inductor/codegen/triton.py`（将融合后的循环渲染成带 `tl.load`/`tl.store` 与边界 Mask 的标准 `@triton.jit` 源码）。

#### 2. `vllm-project/vllm`：为什么生产引擎要用“分段编译（Piecewise `torch.compile`）+ CUDA Graph”？
- **关键模块路径**：
  - `vllm/compilation/backends.py`（`VllmBackend`）与 `vllm/compilation/piecewise_backend.py`（`PiecewiseBackend`）
  - `vllm/v1/worker/gpu_model_runner.py`（`capture_model`、`cudagraph_capture_sizes` 与离散档位填充）
- **核心工程取舍**：
  - 推理引擎不能直接对整个 Transformer 调一个黑盒 `torch.compile(mode="reduce-overhead")`，因为 **PagedAttention** 需要每步读取动态变化的 `block_tables`、`slot_mapping` 与变长序列元数据，且本身依赖高度手写优化的 FlashAttention / FlashInfer Kernel，不应由 Inductor 重写。
  - vLLM V1 给出的架构解法极其优雅：**显式指定分割算子（`splitting_ops=["vllm.unified_attention_with_output"]`）**。TorchDynamo 先将整模型捕获为干净的单一大图，再由 `PiecewiseBackend` 在每个 Attention 节点处**主动有计划地切分**——Attention 之外的全部算子（RMSNorm、QKV Linear、RoPE、SwiGLU MLP、残差加）交给 TorchInductor 做极致融合与自定义 Pass 优化（如量化融合），再按离散 Token 桶（如 `[1, 2, 4, 8, 16, ..., 512]`）对分段子图或全图录制 CUDA Graphs！从而同时吃到“Inductor 融合 + 手写顶级 Attention Kernel + CUDA Graph 零发射空泡”三份红利。

#### 3. `sgl-project/sglang`：`CudaGraphRunner` 与共享图显存池设计
- **关键模块路径**：
  - `python/sglang/srt/model_executor/cuda_graph_runner.py`（`CudaGraphRunner`、`capture()`、`replay()`、`capture_bs`）
  - `python/sglang/srt/model_executor/forward_batch_info.py`（静态元数据视图组装）
- **三个精妙的工程不变量**：
  1. **静态缓冲区 + 原地拷贝（Copy-In）**：因为 CUDA Graph 录死的是具体显存地址指针，SGLang 预先为最大捕获档位分配好静态 `input_ids`、`positions`、`out_cache_loc`、`req_pool_indices` 缓冲区；每次 Decode `replay()` 前仅将当前 Batch 元数据通过极轻量异步拷贝填入静态缓冲区头部，不足档位处做无害 Padding，执行完毕切片取回真实 Batch 结果。
  2. **从大到小倒序录制 + 共享 `graph_pool_handle()`**：如果为 20 个不同 Batch 档位各自独立录制 CUDA Graph，每个 Graph 都会私有锁定一份激活显存，总显存开销膨胀 20 倍！SGLang 严格按 `capture_bs` **从大到小**顺序录制，并将首个最大档位创建的 `torch.cuda.graph_pool_handle()` 传给后续所有档位——所有 CUDA Graph 共享同一块底层显存池，额外显存占用几乎恒定为单次最大档位，且彻底规避显存碎片。
  3. **按需叠加 `--enable-torch-compile`**：Decode 阶段优先靠 `CudaGraphRunner` 彻底干掉 Launch 空泡；当需要进一步榨干小模型或逐元素算子带宽时，再叠加 `torch.compile` 在被录制的 Graph 内部完成 Triton 融合。

### 4.3 核心论文精要与复现桥梁

#### 精读论文：*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*（Jason Ansel et al., ASPLOS 2024）
- **要解决的核心问题**：前代深度学习编译器（TorchScript、TensorFlow Graph/XLA）长期陷入“易用性与性能二选一”的死锁——静态图要求用户重写受限 Python 子集、丧失动态调试能力，而动态 Eager 模式在 163 个真实模型上因未融合 HBM 往返与 Python/ATen 发射开销白白损失 `1.5×–3×` 性能。
- **核心机制与数学直觉**：
  1. **PEP 523 运行时帧捕获（TorchDynamo）+ Sound Partial Graph Capture**：直接在 CPython 字节码求值入口拦截并符号执行，对每个编译缓存条目生成微秒级 C++ **Guards** 校验形状/类型/全局变量；遇到任意不支持的 Python 特性（第三方 C 扩展、动态控制流）时通过 **Graph Break + Continuation** 优雅降级而非崩溃，实现在真实复杂代码库上近 100% 兼容。
  2. **Define-by-Run 循环级编译后端（TorchInductor）**：将 2000+ ATen 算子降维到约 250 个规范核心原语（PrimTorch），统一映射到循环级 IR 后直接生成 **OpenAI Triton**（GPU）与 OpenMP C++（CPU），把连续 $K$ 个访存受限算子的 HBM 流量从 $2KN$ 降为 $2N$，理论加速比随张量规模收敛至 $S_{\text{fusion}} \to K$。
- **关键实验结论**：论文在 TorchBench、HuggingFace、TIMM 共 **163 个真实模型**上验证——TorchDynamo 无源码修改安全捕获率超 **99%**；TorchInductor 相对 Eager 在 BF16/FP16 训练上取得 **~2.27× 几何平均加速**（推理约 **1.5×–2.0×**），彻底确立了“动态前端 + 字节码捕获 + Triton 后端”的现代 AI 编译器范式。
- **单卡 / 本地复现与跨阶段衔接**：
  - **本地立刻可复现**：直接运行本节 Lab 2，用 `TORCH_LOGS="graph_breaks,guards,output_code"` 亲手对比 `unfused_swiglu_rms` 编译前后的 Kernel 总数与生成的 `@triton.jit` 源码，再故意注入 `if h.sum() > 0:` 复现 Graph Break 退化并用 `torch.where` 修复。
  - **直通阶段 3（亲手写 Triton 算子）**：进入 [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/)，你已经看懂 Inductor 生成的 `@triton.jit` 模板，下一步就能脱离编译器黑盒，亲手写出比 PyTorch 朴素版更快的 Fused Softmax 与 RMSNorm！
  - **直通阶段 3（单卡推理引擎压测）**：进入 [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/)，在真实单卡上对比开启/关闭 `--enforce-eager`（即开关 CUDA Graph）对 Decode TPOT 与吞吐的悬殊差距。
  - **直通阶段 4（系统与硬件级深潜）**：进入 [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/)，从本节的 `torch.profiler` 升级到 `nsys` 与 `ncu`，把宏观空泡诊断推进到 Warp Stall 计数器与 HBM Roofline 精准归因。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **核心论文** | Jason Ansel et al., *PyTorch 2*（ASPLOS 2024） | PEP 523 字节码捕获、Sound Partial Graph（Graph Break）、PrimTorch 与 Inductor 2.27× 几何平均加速 | [pytorch2-2.pdf](https://docs.pytorch.org/assets/pytorch2-2.pdf) |
| **顶级公开课** | `Stanford CS336`（Profiling & Benchmarking） | 分离 CPU Launch-Bound 与 GPU 算力/带宽瓶颈，`torch.profiler` → `nsys` → `ncu` 分层剖析纪律 | [github.com/stanford-cs336](https://github.com/stanford-cs336) |
| **硬核社区公开课** | `GPU MODE` Lectures（Profiler & `torch.compile`） | Perfetto 时间线精读、TorchDynamo/AOTAutograd 最小割/TorchInductor 全栈编译机制 | [github.com/gpu-mode/lectures](https://github.com/gpu-mode/lectures) |
| **标杆源码** | `pytorch/pytorch`（`_dynamo` / `_functorch` / `_inductor`） | `symbolic_convert.py`、`min_cut_rematerialization_partition` 与 `codegen/triton.py` 融合渲染 | [symbolic_convert.py](https://github.com/pytorch/pytorch/blob/main/torch/_dynamo/symbolic_convert.py) / [triton.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/triton.py) |
| **标杆源码** | `vllm-project/vllm`（Piecewise Compile + CUDA Graph） | 以 `unified_attention` 为分割点的分段 `torch.compile` 与离散桶 CUDA Graph 捕获 | [piecewise_backend.py](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/piecewise_backend.py) / [gpu_model_runner.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_model_runner.py) |
| **标杆源码** | `sgl-project/sglang`（`CudaGraphRunner`） | 静态缓冲区原地拷贝、倒序捕获共享 `graph_pool_handle()` 与 Decode 零空泡回放 | [cuda_graph_runner.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/cuda_graph_runner.py) |
| **官方文档 / 工具** | PyTorch Profiler Recipe & Perfetto UI / Memory Viz | `schedule(wait/warmup/active)` 采集规范、Chrome Trace 关联线分析与显存瀑布图取证 | [ui.perfetto.dev](https://ui.perfetto.dev/) / [pytorch.org/memory_viz](https://pytorch.org/memory_viz) |

## 5. 知识掌握清单
- [ ] 能规范配置 `torch.profiler.profile`（含 `schedule(wait/warmup/active)`、`with_stack`、`profile_memory`）并导出 Chrome Trace JSON
- [ ] 能在 Perfetto UI 中定位 `Python 栈 → cudaLaunchKernel → GPU Stream Kernel` 的完整关联链路与 Idle Gap 空泡
- [ ] 能根据 Perfetto 时间线波形准确区分 Compute-Bound、Memory-Bound、CPU Launch-Bound 与 H2D Data Stall 四类瓶颈
- [ ] 能用公式定量估算 $K$ 个逐元素算子融合前后 HBM 读写流量缩减与理论加速比
- [ ] 讲清 `torch.compile` 三级引擎（TorchDynamo、AOTAutograd、TorchInductor）各自的职责与协同流程
- [ ] 理解 `Graph Break`（图断裂）与 Recompilation 的诱因、性能危害及 `fullgraph=True`/`dynamic=True` 的用法
- [ ] 会使用 `TORCH_LOGS="graph_breaks,recompiles,output_code"` 检查图断裂并阅读自动生成的 Triton Kernel 代码
- [ ] 会采集 `torch.cuda.memory._dump_snapshot` 并在 PyTorch Memory Viz 中定位瞬时显存峰值与外部碎片

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 Python 跨平台可跑，无需 GPU）**：打开 [`./labs/exercise.py`](./labs/exercise.py) 动手实现 Chrome/Perfetto Trace 时间线解析器（区间合并算真实 GPU 利用率与发射空泡率）、同步停顿点（`aten::item` / `cudaStreamSynchronize`）检测器、Graph Break 热点归因与融合加速比估算，运行 `python scripts/run-labs.py --node pytorch-profiler` 验证通关；运行 `--mode bugs` 可复现多流重叠算超 100% 利用率与图断裂退化陷阱（详见 [`./labs/README.md`](./labs/README.md)）。

### Lab 1：小 Transformer Block 的 Perfetto 全链路剖析与显存瀑布取证
- **目标文件**：`./labs/profile_transformer.py` 与 `./labs/perfetto_findings.md`
- **操作步骤**：
  1. 在单卡 GPU 上运行第 3 节的 `MiniTransformerBlock` 训练 4 步，同时叠加 `torch.cuda.memory._record_memory_history()` 导出 `trace_transformer.json` 与 `mem_snapshot.pickle`。
  2. 将 `trace_transformer.json` 拖入 `https://ui.perfetto.dev`：按 `W/S/A/D` 缩放到单个 Step 的 Forward + Backward，找出并截图标注：(a) 耗时 Top-5 GPU Kernel；(b) 任意一处明显的 CPU Launch 空泡或 Optimizer 小算子碎片；(c) 分别对比 `batch_size=1`（Launch-bound 严重）与 `batch_size=16`（Compute-bound 主导）时 GPU 空泡比例的巨大差异。
  3. 将 `mem_snapshot.pickle` 拖入 `https://pytorch.org/memory_viz`，定位整个 Step 的显存最高峰值精确发生在前向/反向哪一行代码。
- **预期观察**：`batch_size=1` 时 GPU Stream 碎片化严重、空泡占比极高；`AdamW` 逐参数更新会发射大量极短的逐元素 Kernel（提示：开启 `AdamW(..., fused=True)` 后再抓一次对比空泡消失效果！）。
- **常见踩坑**：在未加 `schedule(wait=1, warmup=1, active=2)` 时直接录第 0 步，Trace 里全是 CUDA 初始化与 cuBLAS 建库噪音，且打开 `with_stack=True` 录制过多步会让 JSON 突破几百 MB 卡死浏览器。

### Lab 2：`torch.compile` 融合收益对比、故意制造 Graph Break 与读懂生成的 Triton 代码
- **目标文件**：`./labs/compile_fusion_lab.py`
- **操作步骤（Linux / WSL2 + 单卡 GPU）**：
  1. 分别在 Eager 与 `torch.compile(mode="default")` 下对第 3 节的 `unfused_swiglu_rms` 抓取 `torch.profiler` Trace，统计单次调用发射的 GPU Kernel 总数量与总耗时。
  2. 运行 `TORCH_LOGS="output_code" python ./labs/compile_fusion_lab.py > inductor_triton.log 2>&1`，在日志中找出 Inductor 生成的 `@triton.jit` 函数，数一数它对输入张量执行了几次 `tl.load` 和几次 `tl.store`。
  3. **故障注入实验**：在 `unfused_swiglu_rms` 中间故意插入两行带数据依赖的语句 `if h.sum() > 0: h = h * 1.0001`，去掉 `fullgraph=True`，用 `TORCH_LOGS="graph_breaks"` 运行，观察 Graph Break 日志、Kernel 数量反弹以及性能退化；再改用无分支的 `torch.where(h.sum() > 0, h * 1.0001, h)` 修复图断裂并重测！
- **预期观察**：无断裂时 5+ 个 Eager Kernel 被融合成 1–2 个 Triton Kernel，提速 `2.5×–4.5×`；注入 `if h.sum() > 0:` 后 `TORCH_LOGS` 明确报告图断裂且不仅失去融合收益，还多了 CPU-GPU 同步；改用 `torch.where` 后重新恢复单图融合。
- **常见踩坑**：在 Windows 原生 Python 中直接跑 Inductor 会提示缺少 `triton` 后端，务必在 WSL2 Ubuntu 中完成 Triton 代码生成观察。

### 6.2 生产级进阶改造挑战（Stretch Challenges）
1. **挑战 1（真实 Trace JSON 端到端管道）**：把 Lab 1 导出的真实 `trace_transformer.json` 喂给你在 `./labs/exercise.py` 实现的 `analyze_trace_timeline()` 与 `detect_sync_stalls()`，对比开启 `AdamW(fused=True)` 前后的空泡率变化！
2. **挑战 2（`set_sync_debug_mode` 零同步回归测试）**：给训练单步编写一条 pytest 门禁，在 `torch.cuda.set_sync_debug_mode("error")` 上下文下执行完整 Forward + Backward + `AdamW(fused=True)`，确保代码库日后无人能偷偷合入 `.item()` 同步回归。
3. **挑战 3（CUDA Graph 共享显存池复现）**：手动用 `torch.cuda.CUDAGraph()` 与 `torch.cuda.graph_pool_handle()` 为 `B=1, 2, 4, 8` 四个档位按从大到小倒序录制推理图，实测开启共享显存池 vs 独立录制 4 份 Graph 的峰值显存差异！

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **如何通过设置环境变量看到 `torch.compile`（TorchInductor）在底层自动生成的 Triton Kernel 代码以及所有图断裂（Graph Break）位置？**

<details>
<summary>参考思路与关键要点</summary>

- PyTorch 2.x 提供了统一的结构化编译日志开关 `TORCH_LOGS`，无需改业务代码即可透视编译全流程：
  - 查看生成的完整 Triton / C++ 代码：`TORCH_LOGS="output_code" python app.py`
  - 定位所有图断裂原因与行号：`TORCH_LOGS="graph_breaks" python app.py`
  - 排查变长输入导致的反复重编译：`TORCH_LOGS="recompiles,guards" python app.py`
  - 也可组合使用：`TORCH_LOGS="graph_breaks,recompiles,output_code"`，或在代码中调 `torch._dynamo.explain(fn)(*args)` 获取结构化图断裂统计。

</details>

2. **什么是 `Graph Break`（图断裂）？为什么图断裂过多不仅会让 `torch.compile` 失去优化收益，甚至可能比原生 Eager 模式更慢？**

<details>
<summary>参考思路与关键要点</summary>

- **定义**：TorchDynamo 在追踪 Python 字节码构建 FX 计算图时，一旦遇到无法静态/符号表达的操作（如数据依赖的 `if tensor.sum() > 0:`、`.item()`、`print()`、NumPy 互操作或不支持的 C 扩展），就必须中断当前图捕获，把前面的计算编成一个子图，退回原生 Python 解释器执行该操作，然后再重新开启下一段子图捕获。
- **性能倒退的三大原因**：(1) **融合被腰斩**——跨越断裂点的相邻算子无法合并进同一个 Triton Kernel，中间结果被迫重新写回 HBM；(2) **Guard 校验与子图切换开销倍增**——原本整图只需校验 1 次 Guards，断成 20 张碎图就要做 20 次框架切换与 Guard 检查；(3) **破坏 CUDA Graphs**——`reduce-overhead` 无法把包含大量 Python 断点的整段前向录制成单一 CUDA Graph。

</details>

3. **在 Perfetto 时间线上，GPU Stream 里的算子块之间出现大量空白间隙（Idle Gap），通常意味着什么瓶颈？有哪些由浅入深的排查与优化手段？**

<details>
<summary>参考思路与关键要点</summary>

- GPU 出现大片空白间隙说明 **GPU 处于饥饿等待状态**，最常见三类成因：(1) **CPU Launch-Bound**（CPU 线程全满，Python/ATen 发射小算子慢于 GPU 执行速度）；(2) **隐式同步阻塞**（代码中夹杂 `.item()` / `.cpu()` / `nonzero()` 或 `empty_cache()` 强行同步）；(3) **数据供给/H2D 阻塞**（CPU 卡在 DataLoader 或同步 `cudaMemcpy`）。
- **逐级优化手段**：
  1. 选中空泡前后的 CPU 栈，立刻消灭 `.item()`/`print()` 等热循环同步点；
  2. DataLoader 开启 `pin_memory=True` + `to(device, non_blocking=True)` + 多进程预取；
  3. 将零碎小算子（如逐参数 Optimizer、连续 Elementwise）替换为融合版（`AdamW(fused=True)` / `torch.compile(mode="default")`），大幅减少 Kernel 发射总数；
  4. 对小 Batch / Decode 阶段开启 **`torch.compile(mode="reduce-overhead")`**（底层使用 **CUDA Graphs**），把整段几十个 Kernel 的发射压缩为 CPU 端单次 `cudaGraphLaunch`（仅几微秒），彻底抹平空泡。

</details>

4. **为什么说 `torch.compile(mode="reduce-overhead")` 在 LLM Decode（每次生成 1 个 Token）或小 Batch 场景收益极大，却在输入 Shape 每次都随机变化的场景里容易“翻车”？**

<details>
<summary>参考思路与关键要点</summary>

- `reduce-overhead` 的杀手锏是 **CUDA Graphs**：把静态固定内存地址、固定网格维度的一串 CUDA Kernel 拓扑结构提前录制下来，后续每次推理只需 CPU 发一条轻量级回放指令，彻底消除 Python 与驱动层的逐 Kernel 发射延迟。
- 然而 CUDA Graph 强依赖**静态张量形状与固定显存指针**。如果每步请求的 `seq_len` 或 `batch_size` 都在随机变动，不仅会不断触发 TorchDynamo 重编译，还会为每一种新 Shape 单独录制并缓存一份静态显存池的 CUDA Graph，导致编译卡顿与显存暴涨！生产推理引擎（如 vLLM / SGLang）的解法是 **Bucket Padding**：仅预先为离散档位（如 `B = 1, 2, 4, 8, 16, 32, 64`）录制 CUDA Graphs，实际请求向上对齐到最近档位回放。

</details>

5. **连续 5 个逐元素算子（如 `add -> silu -> mul -> add -> rmsnorm`）经 `torch.compile` 融合后，为什么总计算量（FLOPs）几乎一点没少，实际运行时间却能缩短 3×–5×？**

<details>
<summary>参考思路与关键要点</summary>

- 逐元素与归约算子的算术强度（FLOPs / Byte）极低，远低于现代 GPU 的 Roofline 算力-带宽拐点（例如 RTX 4090 FP16 拐点超过 `160–320 FLOPs/Byte`），它们 100% 处于 **Memory-Bandwidth-Bound（显存带宽受限）** 区间，真正决定耗时的不是乘法和激活运算，而是 **HBM 显存读写字节数**。
- 算子融合虽然没有减少一次浮点运算，但把原本 5 轮“HBM 读 → 算 → HBM 写”（共 `10N` 字节 HBM 流量）压缩成了 1 轮“HBM 读 → 在极速片上寄存器/SRAM 里连续算完 5 步 → HBM 写”（仅 `2N` 字节 HBM 流量），外加省掉 4 次内核启动开销，因此能直接兑现接近显存流量缩减倍率的 3×–5× 端到端提速。

</details>

6. **【现场定量速算】一段 `2000 µs` 的多流 Perfetto Trace 中，Compute Stream 有 2 个 Kernel 分别占 `[0, 600]` 与 `[1200, 1800]`，Comm Stream 有 1 个 NCCL Kernel 占 `[400, 1000]`，同时主线程在 `[1000, 1200]` 发生一次 `cudaStreamSynchronize`。① 直接把 GPU 耗时相加为什么错？② 真实 GPU 活跃时长、利用率与空泡率各是多少？**

<details>
<summary>参考思路与定量推导</summary>

- **① 直接相加的错误**：Compute 与 Comm 两个 Stream 在 `[400, 600]` 存在 `200 µs` 并发重叠；直接相加得到 $600 + 600 + 600 = 1800\ \mu\text{s}$（误算利用率 90%），当多流重叠更密集时甚至会算出 **>100%** 的荒谬数字。
- **② 精确区间合并推导**：
  - 合并 `[0, 600]` 与 `[400, 1000]` → `[0, 1000]`（长度 `1000 µs`）；
  - 第二段 `[1200, 1800]`（长度 `600 µs`）；
  - **真实 GPU 活跃时长**：$1000 + 600 = \mathbf{1600\ \mu\text{s}}$；
  - **真实 GPU 利用率**：$1600 / 2000 = \mathbf{80.0\%}$；
  - **总空泡时长与占比**：$2000 - 1600 = \mathbf{400\ \mu\text{s}}$（**20.0%**），其中 `[1000, 1200]` 的 `200 µs` 由显式同步停顿直接造成，`[1800, 2000]` 的 `200 µs` 为尾端空泡。

</details>

7. **【大厂 Staff 级连环追问链】主问：线上 8 卡大模型训练任务 MFU 只有 22%（同行同硬件可达 48%），请给出你从零开始系统化排查、定位并优化到 45%+ 的完整方法论与工具链路。**

<details>
<summary>完整 Staff 级主答 + 3 轮递进深挖追问</summary>

- **主问系统化排障三层漏斗**：
  1. **Step 1（宏观定量对账）**：先核实 MFU 计算公式（$6ND / (T_{\text{step}} \cdot \text{Peak TFLOPS})$）与数据吞吐基线，排除 Batch Size 过小或大量 Padding 造成的有效 Token 浪费（见 [`data-pipeline-stability`](/notes/04-ai-infra-advanced/data-pipeline-stability/)）。
  2. **Step 2（`torch.profiler` + `nsys` 抓时间线四象限）**：用 `schedule(wait=2, warmup=2, active=2)` 抓 2 步，把总 Step 墙钟时间拆成 4 块占比：**① Data/H2D 停顿、② CPU Launch/Sync 空泡、③ 未被计算掩盖的裸露 NCCL 通信时间、④ GPU 实际计算时间（GEMM/Attention vs 逐点碎核）**。按占比最大项（阿姆达尔定律）逐一击破！
  3. **Step 3（`ncu` 单核下钻）**：等空泡、通信暴露与碎核全部消除后，再针对耗时 Top-3 Kernel 跑 `ncu` 检查 Tensor Core 命中率、L2/HBM 带宽、Shared Memory Bank Conflict 与 Occupancy。

- **追问 1：如果在 `nsys` 里看到 GPU Stream 中间有大批 50ms 的大空窗，而此时 CPU 线程显示在等 `DataLoader.__next__`，你怎么区分是磁盘 I/O 慢、Tokenizer CPU 算力不够，还是 H2D 拷贝阻塞？**
  - **要点**：三项直接证据分离：① 看 `iostat -xz 1` 磁盘读取延迟与带宽是否打满（判磁盘 I/O）；② 用 `py-spy top --pid <worker_pid>` 看 DataLoader 子进程是否 100% 卡在分词/解压/Python 序列化（判 CPU 预处理瓶颈，解决：离线预分词为连续 `mmap` `.bin` 切片 + 增 `num_workers`）；③ 在 `nsys` CUDA API 轨看 `cudaMemcpyAsync` 是否退化为同步 `cudaMemcpy`（判忘记开 `pin_memory=True` 与 `.to(device, non_blocking=True)`）。

- **追问 2：如果 `torch.profiler` 显示 `Memory-Bound` 逐点小算子占 30% 耗时，你上了 `torch.compile`，结果编译完不仅没提速反而慢了 10%，怎么在 5 分钟内定位真凶？**
  - **要点**：立即跑两条命令：① `TORCH_LOGS="graph_breaks,recompiles"` 查是否藏着隐形 Graph Break（如 `.item()`、`print`）把图撕碎，或变长序列触发 8 次重编译直接 `fallback to eager`；② `TORCH_LOGS="ddp_graphs"` / `nsys` 核对是否因全局整图编译破坏了 FSDP/DDP 的通信预取重叠，若破坏则立刻改为 **Regional Compilation（逐 `TransformerBlock` 开 `fullgraph=True`）**！

- **追问 3：你给 20 个离散 Batch 档位录制了 CUDA Graph 消灭了 Decode 空泡，结果服务启动后显存暴涨 18 GB 直接 OOM 了，问题出在哪？SGLang / vLLM 是怎么做到 20 个档位只占 1 份显存的？**
  - **要点**：每个独立录制的 CUDA Graph 默认绑定各自私有的临时显存池，20 个档位重复锁定了 20 份中间激活缓冲！工业解法（见 SGLang `CudaGraphRunner`）：**① 严格按 Batch 档位从大到小倒序录制；② 首个最大档位创建全局唯一的 `pool = torch.cuda.graph_pool_handle()`，后续全部 19 个档位录制时显式传入同一个 `pool`**——因为同一时刻只会回放其中一个档位的 Graph，底层物理显存得以 100% 复用，额外显存开销瞬间压回单份最大档位！

</details>
