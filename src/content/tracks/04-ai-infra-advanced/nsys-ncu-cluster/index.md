---
id: nsys-ncu-cluster
title: nsys/ncu 剖析与互联
titleEn: Nsight Profiling & RDMA
stage: 扩展剖析层
stageEn: Scale & Profiling
stageOrder: 3
order: 2
prereqs: [flash-attention, nccl-3d-parallel, quant-spec-decode]
crossPrereqs: [pytorch-profiler]
status: todo
deliverable: 单卡注入 4 类典型性能反模式并用 nsys/ncu 逐一抓取定位与修复，输出完整优化前后对照表
---

# nsys/ncu 剖析与互联

> **为什么要学**：前面掌握的硬件、算子、推理调度与分布式并行理论，最终都要收敛到一个核心工程能力——**“丢给你一个跑得慢、抖动大甚至频繁掉卡的系统，你能不能在 10 分钟内用工具抓出真凶并一刀见血修复？”** 精通 `nsys` + `ncu` 性能手术刀与集群高速互联/容错常识，是 AI Infra 工程师区别于纸上谈兵的终极分水岭。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：`nvidia-smi` 显示 99% 利用率经常是假象——排查 GPU 慢的铁律是先用 **`nsys` 拍全景监控**看时间线上有没有大片空洞和排队（CPU 同步/小核气泡/通信阻塞），锁定罪魁算子后再用 **`ncu` 上显微镜**看它卡在算力、显存还是延迟。
- **生活类比**：工厂总产值惨淡，但厂门口打卡机（`nvidia-smi`）显示“全天 99% 时间车间都亮着灯”！为什么？因为只要里头有 **1 名工人**慢吞吞地拧 1 颗螺丝，打卡机就报 100%！
  - **`nsys`（全局时间线监控录像）**：拉出 24 小时流水线甘特图，一眼就能看见“每隔 2 分钟整条线就停电等老板签字（`cudaStreamSynchronize`）”或“卡车拉货期间车间全员发呆（未重叠的 NCCL 通信）”；
  - **`ncu`（单工位高清显微镜）**：等锁定最慢的那台机器，再放大检查到底是因为传送带太窄（Memory-bound / 非合并访存）还是机器真的转冒烟了（Compute-bound）。
- **16 行零依赖可跑玩具**（5 行算出两条时间线的“计算-通信重叠率”，一眼抓出未重叠的 NCCL 气泡）：

```python
# 模拟单步训练时间线 (单位 ms): 计算流 [0, 10], 通信流分别在串行 [10, 16] vs 异步重叠 [3, 9]
def exposed_comm_ratio(comp_span, comm_span):
    lo, hi = max(comp_span[0], comm_span[0]), min(comp_span[1], comm_span[1])
    overlap = max(0.0, hi - lo)
    comm_dur = comm_span[1] - comm_span[0]
    return (comm_dur - overlap) / comm_dur

for label, comm in [("串行未重叠 NCCL", (10.0, 16.0)), ("异步完全重叠 NCCL", (3.0, 9.0))]:
    exp_pct = exposed_comm_ratio((0.0, 10.0), comm) * 100
    print(f"{label} | 暴露通信气泡占比 = {exp_pct:5.1f}% -> {'告警: 需异步流/分桶重叠!' if exp_pct > 50 else '健康!'}")
```

- **进入本节前记住这 3 个词**：
  1. **`nsys` 先行，`ncu` 手术**：先看全局时间线查空隙与同步，再针对单个热点 Kernel 看硬件计数器；
  2. **SOL% 与 Warp Stall**：`ncu` 里双 SOL 都低代表 Latency-bound，`Long Scoreboard` 指向访存慢，`Math Pipe` 才是满载；
  3. **GPUDirect RDMA**：网卡绕过 CPU 和主机内存直接读写远端 GPU 显存，是跨机多卡不掉速的生命线。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：`nvidia-smi` 显示 `GPU-Util = 99%`，说明我的 GPU 算力已经被完美吃满了。 | `GPU-Util` 仅仅衡量采样窗口内“至少有 1 个任意小 Kernel 在跑”的时间比例！哪怕一个只占 1 个 SM 的标量 Kernel 或死等同步的 `ncclKernel` 都能把 `GPU-Util` 刷成 100%，真实算力必须看 **MFU** 与 **DCGM `TENSOR_ACTIVE`**。 |
| **误区 2**：为了查清训练为什么慢，直接把 `ncu python train.py` 跑起来看硬件计数器最权威。 | **灾难级操作！** `ncu` 会将每个 Kernel 反复重放几十次，直接让整个训练脚本变慢 **$100\times\text{–}1000\times$**，而且完全丢掉了 CPU 阻塞、隐式同步和 NCCL 空窗等系统级视角！铁律是**先 `nsys` 抓全景，锁定单核后再 `ncu --launch-count 1`**。 |
| **误区 3**：跑 `nccl-tests` 的 `all_reduce_perf` 看到 `algbw = 230 GB/s`，说明 450 GB/s 的 H100 NVLink 掉速了一半！ | `algbw = S / t` 没算 Ring-AllReduce 的算法通信系数！对比物理链路线速必须看 **`busbw = algbw * 2(N-1)/N`**——230 × 1.75 = **`402.5 GB/s`**，实则已经吃满 **89.4% NVLink 硬件线速**！ |
| **误区 4**：在 `DataLoader` 里加上 `pin_memory=True` 就自动实现了 H2D 拷贝与 GPU 计算重叠。 | 仅开 `pin_memory=True` 但没配 `.to("cuda", non_blocking=True)` 与**独立 CUDA Copy Stream**，拷贝依然阻塞在默认流上串行排队！三件套缺一不可，且需在 `nsys` 核对 Memory Stream 与 Compute Stream 上下并行。 |
| **误区 5**：在训练循环里每步调用 `torch.cuda.empty_cache()` 能及时释放显存防 OOM 还能提速。 | `empty_cache()` 只释放 PyTorch Caching Allocator 里空闲预留块，绝不会腾出被张量占用的显存防 OOM；相反它强迫下步重新触发昂贵的同步 `cudaMalloc/cudaFree` 全局锁死，在 `nsys` 上砸出长达几十毫秒的黑屏毛刺！ |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

生产环境中最经典的幻觉就是盯着 `nvidia-smi` 看：**`GPU-Util = 99%`，可一算实际训练 MFU 只有可怜的 `12%`！**

为什么 `nvidia-smi` 会“撒谎”？因为它的 `GPU-Util` 指标定义仅仅是：**过去采样窗口内，GPU 上“至少有 1 个任意大小的 Kernel 在运行”的时间占比**！哪怕你的 GPU 上 100% 的时间里只跑着一个仅占 1 个 SM（利用率 $< 1\%$）的碎小标量 Kernel，`nvidia-smi` 依然会理直气壮地报 `100%`！

真正的性能排障必须严格遵循 **自顶向下的三层漏斗诊断法**：

```mermaid
flowchart TD
    START["症状: 训练 MFU 极低 / 推理尾延迟尖刺 (即使 GPU-Util=99%)"] --> NSYS["第一层: Nsight Systems (nsys) 全局时间线"]

    NSYS --> C1["现象 A: GPU 轨道布满黑色空隙?"]
    NSYS --> C2["现象 B: NCCL 通信轨道占据主导?"]
    NSYS --> C3["现象 C: GPU 算子紧密无缝且耗时很长?"]

    C1 --> F1["定位 CPU Launch-bound / 隐式同步 / H2D 阻塞 / cudaMalloc 抖动"]
    C2 --> F2["排查跨机互联带宽 (PCIe vs IB) / Overlap 失效 / Straggler 慢节点"]
    C3 --> NCU["第二层: Nsight Compute (ncu) 单算子微架构剖析"]
    NCU --> F3["分析 Roofline 落点 + Occupancy + Top Warp Stall -> 算子融合/访存调优"]
```

## 2. 核心原理深挖

### 2.1 `nsys` vs `ncu` 黄金协同工作流与微架构关键指标

> **铁律：永远先用 `nsys` 看系统全局时间线，锁定热点 Kernel 后，再用 `ncu` 精准外科手术式剖析单个 Kernel！**
> 直接把整个 PyTorch 训练循环丢给 `ncu` 是灾难性的：`ncu` 为采集上百个硬件性能计数器，需要把每个 Kernel 反复重放（Kernel Replay）几十次，程序会瞬间慢 **$100\times \sim 1000\times$**，而且 `ncu` 完全丢弃了 CPU 阻塞、多 Stream 并发与 H2D/NCCL 间隙等系统级视角！

1. **Nsight Systems（`nsys`）必查 4 条核心轨道**：
   - **NVTX Ranges**：用 `torch.cuda.nvtx.range_push/pop` 标出 `forward / backward / step / dataloader`，快速对齐代码行；
   - **CUDA API（CPU 侧）**：紧盯有没有高频 `cudaStreamSynchronize`、`cudaDeviceSynchronize` 或漫长的 `cudaMalloc`；
   - **GPU Compute Stream**：看算子排布是否像紧挨着的砖墙；只要出现大片空白缝隙，一定是 CPU 喂得不够快或发生隐式同步；
   - **Memory & NCCL Streams**：检查 `H2D/D2H` 拷贝与 `ncclKernel` 是否与主计算流真正异步重叠（Overlap）。
2. **Nsight Compute（`ncu`）必查 4 大微架构体检指标**：
   - **SOL（Speed of Light）**：对比 `Compute (SM) Throughput %` 与 `Memory Throughput %`。一方 $> 75\%$ 即明确归类 Compute-bound 或 Memory-bound；**若两者都 $< 50\%$，大概率是 Latency-bound**（Occupancy 过低、短小 Kernel 启动占比过高或指令依赖链太长）；
   - **GPU Roofline Chart**：直接标出算子当前的实测算术强度（FLOPs/Byte）离硬件斜坡与顶棚差多远；
   - **Achieved Occupancy & Limiters**：排查是不是单线程寄存器过多（Spilling）或 Shared Memory 开太大把每 SM 常驻 Block 数卡死在 1；
   - **Warp State Statistics（Top Warp Stall Reason，最值钱的排障线索！）**：
     - **`Stall Long Scoreboard`**：Warp 在苦等 Global / L2 显存数据返回 $\to$ 优化合并访存、`float4` 向量化、增加双缓冲或提高 Occupancy；
     - **`Stall Short Scoreboard`**：卡在 Shared Memory 或特殊数学单元 $\to$ 检查 32-Bank Conflict；
     - **`Stall Barrier`**：Warp 卡在 `__syncthreads()` 等慢兄弟 $\to$ 检查 Block 内负载不均或减少同步；
     - **`Stall Math Pipe Throttle`**：算力管线塞满了 $\to$ 恭喜！你已经把硬件算力压榨到接近极限。

### 2.2 4 大经典 GPU 性能反模式（`nsys` 特征指纹与根治药方）

| 性能反模式 | 常见错误写法 | `nsys` 时间线特征指纹 | 根治工程药方 |
| :--- | :--- | :--- | :--- |
| **1. 热循环隐式同步** | 每步 `loss.item()`、`print(t)`、`if (x > 0).any():`、`.cpu()` | 密集 `cudaStreamSynchronize`，GPU 轨道每步断崖式黑屏 | 异步 GPU 累加日志张量，每 $N$ 步（如 50 步）才同步读取 1 次 |
| **2. 零碎小算子 CPU Launch-bound** | 数百个 $< 5\text{ }\mu\text{s}$ 逐元素小算子、手写 Python 循环 | CPU 侧 `cudaLaunchKernel` 密密麻麻排满，GPU 轨道呈稀疏针刺状 | `torch.compile`（Inductor 算子融合）+ **CUDA Graph** 整图捕获单次发射 |
| **3. 同步 DataLoader / 非 Pinned H2D** | 默认 `pin_memory=False`、同步 `.cuda()` 无预取 | H2D 拷贝前出现 CPU 分页转存毛刺，H2D 与计算严格串行无重叠 | `pin_memory=True, num_workers=4` + `.to('cuda', non_blocking=True)` + 双 Stream 预取 |
| **4. 动态 Shape 触发 `cudaMalloc` 抖动** | 变长序列频繁撑爆 Allocator 缓存池引发碎片重整 | 偶发长达 $10 \sim 100\text{ ms}$ 的 `cudaMalloc / cudaFree` 全局锁死尖峰 | 序列长度分桶 Padding（对齐 64/128）、预分配工作区、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

### 2.3 集群互联带宽阶梯与 GPUDirect RDMA 原理

理解机内与机间的数量级鸿沟，才能一眼看穿分布式 Trace 里 NCCL 为什么突然变慢：

| 互联层级 | 典型硬件形态 | 单向标称带宽 | 双向聚合带宽 | 典型延迟 | 适合承载的并行流量 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **PCIe Gen4 x16** | 主流单机 / 消费卡（RTX 4090 / A100 PCIe） | $32\text{ GB/s}$（实测 $\sim 25$） | $64\text{ GB/s}$ | $\sim 1\text{–}2\text{ }\mu\text{s}$ | H2D 喂数据、低频异步 Checkpoint（**切忌跑重 TP！**） |
| **PCIe Gen5 x16** | H100 PCIe / RTX 5090 / NIC 总线 | $64\text{ GB/s}$（实测 $\sim 52$） | $128\text{ GB/s}$ | $\sim 1\text{ }\mu\text{s}$ | 挂载 400G InfiniBand 网卡（正好喂饱 $50\text{ GB/s}$ NIC） |
| **NVLink 4.0 + NVSwitch** | 8× H100 SXM 机内全互联 | **$450\text{ GB/s}$** | **$900\text{ GB/s}$** | $< 1\text{ }\mu\text{s}$ | **TP + SP**、机内 ZeRO-3 / Ulysses / EP |
| **NVLink 5.0 + NVL72** | GB200 NVL72 跨机柜 72 卡域 | **$900\text{ GB/s}$** | **$1800\text{ GB/s}$** | $< 1\text{ }\mu\text{s}$ | 72 卡超大规模 EP / TP 统一高带宽域 |
| **InfiniBand NDR 400G / RoCEv2** | 跨机 RDMA 网络（每机常配 8 卡 8 网口） | **$50\text{ GB/s}$ / NIC**（整机 400） | $100\text{ GB/s}$ / NIC | $\sim 2\text{–}5\text{ }\mu\text{s}$ | 跨机 DP / PP / PD KV 传输 / DualPipe EP |

**为什么 GPUDirect RDMA 相比传统 TCP/IP 能把跨机通信提速一个数量级？**
- **传统 TCP/IP 路径**：`GPU HBM` $\xrightarrow{\text{PCIe}}$ `Host Pinned RAM` $\xrightarrow{\text{CPU 拷贝}}$ `OS 内核 Socket Buffer` $\xrightarrow{\text{PCIe}}$ `网卡 NIC` $\to$ 网络（经历 **3 次内存搬运 + OS 内核态上下文切换 + CPU 协议栈开销**，不仅延迟暴涨至百微秒级，还把主机内存带宽打穿）。
- **GPUDirect RDMA 路径**：借助 PCIe Peer-to-Peer 与 `nvidia-peermem` 内核模块，InfiniBand/RoCE 网卡直接绕过 CPU 与主机内存，经由 PCIe Switch **直连直写远端与本地 GPU HBM**（`GPU HBM ↔ PCIe Switch ↔ NIC ↔ Network`）——**零主机内存拷贝、零 CPU 介入**，将跨机通信稳定推进微秒延迟与 90%+ 线速！

### 2.4 大规模集群稳定性与真实故障画像（Llama-3 16K H100 实战）

根据 Meta *The Llama 3 Herd of Models*（Section 3.3）披露的 **16,384 张 H100 连续 54 天预训练真实运维统计**：
- 54 天内共发生 **419 次意外中断**（平均**每 3 小时就挂 1 次集群！**），但靠自动化故障隔离与秒级恢复，仍实现了 **$> 90\%$ 的有效训练时间**！
- **故障根因分布**：GPU 自身故障占 **30.1%**（常见致命硬件错误码如 `Xid 79` GPU 掉总线、`Xid 48/63/94` HBM3 不可纠正双比特 **ECC Error**），HBM3 显存单独占 **17.2%**，软件 Bug 占 **14.8%**，光模块/网卡/交换机网络故障占 **~7%**。
- **木桶效应与 Straggler（慢节点）**：同步 `AllReduce` 要求全集群步伐一致——只要 16,384 张卡里有 **1 张卡因散热降频或网卡微丢包慢了 30%**，剩下 16,383 张卡就会陪它一起降速 30%！工业级应对三板斧：① 作业启动前必跑 **DCGM 诊断 + `nccl-tests` 环测**筛选病卡；② **异步内存快照落盘（Async Checkpointing）**，先秒级拷进主机内存再后台写分布式存储，把 10 分钟保存压到数秒；③ Slurm / K8s 自动摘除故障节点并用热备池自动续训。

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

用三笔真实的量化诊断账本，把 `nccl-tests` 带宽验算、多卡 Trace 慢节点抓捕与 `ncu` 扇区放大彻底看穿：

1. **手算一：`nccl-tests` 8×H100 SXM NVLink 验收（`AlgBW` vs `BusBW`）**
   - 硬件标称单向 NVLink 4.0 带宽：$450\text{ GB/s}$；测试张量 $S = 1.074\text{ GB}$（$1\text{ GiB}$），实测 `all_reduce_perf` 耗时 $t = 4.67\text{ ms}$：

     $$
     \text{AlgBW} = \frac{1.074}{0.00467} = \mathbf{230.0\text{ GB/s}}, \qquad \text{BusBW} = 230.0 \times \frac{2 \times (8 - 1)}{8} = \mathbf{402.5\text{ GB/s}}
     $$

   - 链路效率 $= 402.5 / 450 = \mathbf{89.4\%}$（极度健康！）；若某故障机因容器配置漏挂 NVSwitch 退化到 PCIe Gen4，实测 `t = 87.5 ms` $\Rightarrow \text{BusBW} = \mathbf{21.5\text{ GB/s}}$（立抓 18.7× 拓扑降级！）。

2. **手算二：64 卡集群多 Rank `nsys` 时间线抓取隐蔽 Straggler**
   - 某训练步预期纯计算耗时 $T_{\text{comp}} = 80\text{ ms}$、理论可完全隐藏的梯度 `AllReduce` 耗时 $T_{\text{comm}} = 10\text{ ms}$；
   - 实际拉出 64 张卡时间线发现：
     - **Rank 0–62**：在 `t = 60 ms` 就发起 `ncclDevKernel_AllReduce`，一直空旋到 `t = 115 ms` 才结束（表观通信长达 **55 ms**！）；
     - **Rank 63**：因散热降频频率掉至 1.1 GHz，直到 `t = 105 ms` 才算完并踏入 `ncclKernel`，随后全部 64 卡在 `t = 115 ms` 齐刷刷结束（实际纯传输仅 **10 ms**）！
   - 结论：**通信本身一点都没慢！** 是 Rank 63 这 1 张慢卡拖长了 45 ms，使全群 64 卡单步从 80 ms 暴涨到 115 ms，整体 MFU 从 `50.0%` 惨跌至 $50\% \times \frac{80}{115} = \mathbf{34.8\%}$！

3. **手算三：`ncu` Global Sectors/Request 非合并访存带宽浪费核算**
   - 一个 `float32`（4 B）Kernel 读取 `16M` 元素（理论最小流量 `64 MB`），在 RTX 4090（1008 GB/s）上实测耗时 `0.58 ms`（表观有效数据吞吐仅 `110 GB/s`，仅标称的 11%），但 `ncu` 居然显示 `Memory SOL = 89%`！
   - 翻开 `Memory Workload Analysis` 一看破案：`Global Load Sectors per Request = 32`（1 个 Warp 32 线程各读 4 B = 128 B = **理想 4 个 32B Sector**；实测 32 个 Sector 意味着硬件被迫拉回了 **$32 \times 32\text{ B} = 1024\text{ B}$** 缓存扇区，真实显存总吞吐高达 $110 \times 8 = \mathbf{880\text{ GB/s}}$，但 **87.5% 的拉回字节全被丢弃浪费**！）。把 `threadIdx.x` 改为连续维后，Sectors/Req 从 `32 → 4`，耗时立降 $7.5\times$ 至 `0.077 ms`！

### 2.6 全栈性能剖析与集群排障决策树及权衡矩阵

```mermaid
flowchart TD
    START["告警: MFU 低 / 尾延迟尖刺 / 集群挂死"] --> Q1{"作业是否完全卡死无进展 (Hang / Watchdog Timeout)?"}
    Q1 -->|"是"| FR["打开 NCCL Flight Recorder (TORCH_NCCL_DUMP_ON_TIMEOUT=1)<br/>30 秒比对各 Rank Collective 序号锁死肇事卡"]
    Q1 -->|"否 (在跑但慢)"| Q2["第 1 步: nsys 抓稳态 3-5 步全景 Trace (cudaProfilerApi)"]
    Q2 --> Q3{"GPU Compute Stream 出现大片黑窗空隙?"}
    Q3 -->|"是 (CPU/H2D 空隙)"| CPUFIX["查 CUDA API 轨道: 清除 .item()/empty_cache()<br/>开 pin_memory+独立拷贝流 / CUDA Graph 消除碎核"]
    Q3 -->|"是 (大片暴露 NCCL 块)"| NETFIX["多 Rank 对齐查 Straggler; 跑 nccl-tests 验 BusBW<br/>查 nvidia-peermem / NVLink 降级 / 梯桶重叠"]
    Q3 -->|"否 (GPU 算子无缝紧贴但耗时长)"| NCU["第 2 步: ncu --launch-count 1 剖析 Top 3 热点 Kernel<br/>读 SOL% + Roofline + Top Warp Stall + Sectors/Spill"]
```

| 诊断工具 | 开销 | 观测粒度 | 最擅长的抓捕目标 | 绝对不能干的事 |
| :--- | :---: | :--- | :--- | :--- |
| **`DCGM Exporter`** | $< 0.5\%$ | 秒级集群全天候 | `TENSOR_ACTIVE`、XID/ECC 坏卡、热降频 Straggler | 不能看单个算子微架构或 CPU 阻塞 |
| **`PyTorch Profiler`** | $5\%\text{–}15\%$ | Python 栈 + CUDA | 快速关联 Python 代码行与 PyTorch 算子 | 缺乏底层系统 OS 线程、底层硬件计数器与多机精确时钟 |
| **`nsys` (Nsight Systems)** | $< 5\%$ | 纳秒级系统全流 | CPU 同步、碎核空泡、H2D/NCCL 重叠与多 Rank 对齐 | 无法查看 SM 内部 Bank Conflict、Register Spill 与 Warp Stall |
| **`ncu` (Nsight Compute)** | **$100\times\text{–}1000\times$** | 单 Kernel 微架构 | SOL%、Roofline、Warp Stall、Sectors、Spill | **严禁不加过滤直接包整个训练/推理脚本运行！** |
| **`nccl-tests` / Flight Recorder** | 独立压测 / 零开销 | 集合通信总线 | 核验 `BusBW` 线速、定位拓扑降级与挂死肇事 Rank | 不能替代真实应用内的重叠度检查 |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：训练脚本仅加了一行 `if grad_norm > 1.0: log(...)`，全群 MFU 无声暴跌 38%！
- **现场症状**：工程师为了在控制台实时监控梯度爆炸，在每步反向后加了一行 `if total_norm > 1.0: logger.warn(f"spike {total_norm:.2f}")`，`nvidia-smi` 依然漂亮地报 `96%`，但 64 卡步时从 `1.10 s` 拖慢到了 `1.78 s`。
- **排查根因**：`nsys` 拉出时间线触目惊心——每个 Step 末尾出现一根长达数百毫秒的 `cudaStreamSynchronize` 阻塞针！因为 `total_norm` 是 GPU Tensor，放进 Python `if` 条件分支逼迫主机 CPU 瞬间拉停整条异步 GPU 流水线等结果回传！
- **根治方案**：彻底禁止在热循环内对 GPU Tensor 做任何隐式同步判断（`.item()`、`if t > 0:`、`print(t)`）；将每步标量异步拷贝进预先锁页的环形记录缓冲，每 50 步统一同步刷一次日志，步时瞬间回落至 `1.11 s`。

#### 事故二：机房升级宿主机 Linux 内核后，64×H100 跨机训练吞吐突然腰斩，且零报错日志！
- **现场症状**：例行安全补丁升级内核并重启节点后，训练作业照常能跑通没有任何崩溃，但跨机 DP/EP 通信时间从 `18 ms` 飙升到 `74 ms`，整群 MFU 从 51% 摔到 26%。
- **排查根因**：跑一遍 L3 门禁 `nccl-tests` 立马现原形——跨机 400G IB 的 `BusBW` 从健康值 **`44.5 GB/s`** 跌成了 **`11.2 GB/s`**！紧接着 `lsmod | grep nvidia_peermem` 返回空！原来内核升级后忘了为新内核编译加载 `nvidia-peermem` DKMS 模块，导致 **GPUDirect RDMA 静默回退成了经由 Host RAM 两次中转的慢速路径**！
- **根治方案**：① 重新安装并自动绑定 `nvidia-peermem` 内核模块（并校验 `NCCL_DEBUG=INFO` 打印 `NET/IB ... GDRDMA`）；② 将 L2/L3 `nccl-tests` 门禁固化进节点上线自动化健康检查脚本，凡 `BusBW < 38 GB/s` 禁止调度入训练池。

#### 事故三：512 卡训练每 6 小时随机 Hang 死在 `NCCL Watchdog Timeout`，排查两周找不到原因
- **现场症状**：作业跑得正欢突然全群 512 卡 `GPU-Util = 100%` 却不再打印新 Step，30 分钟后齐刷刷抛出 `Watchdog caught collective operation timeout`，512 份日志长得一模一样完全分不清谁先卡住。
- **排查根因**：开启 **NCCL Flight Recorder**（`TORCH_NCCL_TRACE_BUFFER_SIZE=10000` + `TORCH_NCCL_DUMP_ON_TIMEOUT=1`）后下一次复现仅用 2 分钟就精准破案——导出的 JSON 显示 511 个 Rank 全部推进到了 `Collective Seq #48,219 (AllReduce)`，唯有 `Rank 317` 还停留在 `#48,218` 没进入！顺藤摸瓜查 `Rank 317` 的 OS 栈，发现该节点挂接的远程对象存储客户端偶发 TCP 半开死等，把它的 `DataLoader` 线程彻底卡死！
- **根治方案**：① 全集群训练模板强制默认开启 PyTorch NCCL Flight Recorder；② 为所有远程存储客户端配置严格读取超时与本地 SSD 异步预取重试机制，彻底根绝单点卡死拖垮全群。

## 3. 工程实战与最小可运行代码

### 代码一：单卡 4 大性能反模式埋雷与修复对比台（自带 NVTX 打点，直接喂给 `nsys`）

```python
# save as: nsys_antipattern_clinic.py
import time
import torch
import torch.nn as nn


def timed_nvtx(name, fn, iters=30):
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(name)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1e3 / iters
    torch.cuda.nvtx.range_pop()
    return dt_ms


def demo_1_implicit_sync():
    """反模式 1: 热循环内频繁 .item() 引发隐式 cudaStreamSynchronize"""
    x = torch.randn(2048, 2048, device="cuda")
    w = torch.randn(2048, 2048, device="cuda")

    def bad():
        acc = 0.0
        for _ in range(10):
            y = x @ w
            acc += y[0, 0].item()      # 每次循环强行把 GPU 流水线拉停等 CPU！
        return acc

    def good():
        acc = torch.zeros((), device="cuda")
        for _ in range(10):
            y = x @ w
            acc += y[0, 0]             # 全程留在 GPU 异步排队，循环外统一同步 1 次
        return acc.item()

    return timed_nvtx("1_sync_BAD", bad, 15), timed_nvtx("1_sync_GOOD", good, 15)


def demo_2_launch_bound():
    """反模式 2: 零碎小算子 CPU Launch-bound vs CUDA Graph 整图发射"""
    x = torch.randn(1024, 128, device="cuda")

    def micro_ops(t):
        for _ in range(40):
            t = t * 1.001 + 0.001
        return t

    # 预热并捕获 CUDA Graph
    static_x = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            static_y = micro_ops(static_x)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = micro_ops(static_x)

    return timed_nvtx("2_launch_BAD", lambda: micro_ops(x), 50), \
           timed_nvtx("2_graph_GOOD", lambda: g.replay(), 50)


def demo_3_pinned_h2d():
    """反模式 3: 普通 Pageable 内存同步拷贝 vs Pinned Memory + non_blocking 异步流"""
    cpu_pageable = torch.randn(8192, 1024)                 # 32 MB 普通分页内存
    cpu_pinned = cpu_pageable.pin_memory()                 # 32 MB 锁页内存
    work = torch.randn(2048, 2048, device="cuda")
    copy_stream = torch.cuda.Stream()

    def bad():
        d = cpu_pageable.to("cuda")                        # 同步阻塞，无法与计算重叠
        _ = work @ work
        return d

    def good():
        with torch.cuda.stream(copy_stream):
            d = cpu_pinned.to("cuda", non_blocking=True)   # 独立流 DMA 异步搬运
        _ = work @ work                                    # 默认流并行计算！
        torch.cuda.current_stream().wait_stream(copy_stream)
        return d

    return timed_nvtx("3_h2d_BAD", bad, 25), timed_nvtx("3_h2d_GOOD", good, 25)


def demo_4_dynamic_alloc():
    """反模式 4: 动态大 Shape 反复触发分配/释放抖动 vs 预分配切片复用"""
    shapes = [2048, 4096, 6144, 8192, 3072, 7168]
    idx = [0]
    pool = torch.empty((8192, 2048), device="cuda", dtype=torch.float32)

    def bad():
        n = shapes[idx[0] % len(shapes)]
        idx[0] += 1
        buf = torch.empty((n, 2048), device="cuda")
        buf.fill_(1.0)
        del buf
        torch.cuda.empty_cache()                           # 模拟缓存池抖动触发真实 cudaFree/Malloc

    def good():
        n = shapes[idx[0] % len(shapes)]
        idx[0] += 1
        view = pool[:n]                                    # 零分配，直接切静态缓冲池视图！
        view.fill_(1.0)

    return timed_nvtx("4_alloc_BAD", bad, 30), timed_nvtx("4_alloc_GOOD", good, 30)


if __name__ == "__main__":
    torch.cuda.profiler.start()
    cases = [
        ("1. 热循环隐式同步 (.item)", demo_1_implicit_sync()),
        ("2. 零碎小算子 vs CUDA Graph", demo_2_launch_bound()),
        ("3. Pageable H2D vs Pinned异步", demo_3_pinned_h2d()),
        ("4. 动态 Alloc 抖动 vs 预分配", demo_4_dynamic_alloc()),
    ]
    torch.cuda.profiler.stop()
    print(f"{'性能反模式场景':28s} | {'Bad (ms)':>9s} | {'Good (ms)':>9s} | {'加速比':>7s}")
    print("-" * 64)
    for name, (t_bad, t_good) in cases:
        print(f"{name:28s} | {t_bad:9.3f} | {t_good:9.3f} | {t_bad/t_good:6.2f}x")
```

**预期定量输出对照表（`nsys_antipattern_clinic.py` 单卡 RTX 4090 / A100 典型实测区间）**：

| 性能反模式场景 | `Bad` 耗时 (ms) | `Good` 耗时 (ms) | 实测加速比 | `nsys` 视觉指纹变化 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 热循环隐式同步 (`.item()`)** | `~2.40 – 4.20` | `~1.10 – 1.80` | **`1.8x – 2.8x`** | 10 根 `cudaStreamSynchronize` 锯齿针缩减为 1 次 |
| **2. 零碎小算子 vs CUDA Graph** | `~0.85 – 1.60` | `~0.10 – 0.22` | **`5.0x – 10.0x`** | 40 个稀疏发射小针刺合并为 1 个连续实心块 |
| **3. Pageable H2D vs Pinned 异步** | `~3.80 – 6.50` | `~1.40 – 2.50` | **`2.2x – 3.2x`** | H2D 与 GEMM 从前后串行变为上下双流完全并行 |
| **4. 动态 Alloc 抖动 vs 预分配** | `~1.80 – 5.50` | `~0.18 – 0.35` | **`6.0x – 15.0x`** | `cudaFree`/`cudaMalloc` 全局同步长毛刺彻底消失 |

**集群剖析与高速互联验收前 8 项工程检查清单**：
1. 严禁拿 `nvidia-smi GPU-Util` 汇报训练或推理效率，统一切换为 **$6ND$ MFU** 与 **DCGM `SM_ACTIVE` / `TENSOR_ACTIVE`**；
2. 遵循“先 `nsys --capture-range=cudaProfilerApi` 抓稳态 3–5 步 → 再 `ncu --kernel-name ... --launch-count 1` 钻热点核”两级纪律，严禁全脚本裸跑 `ncu`；
3. 排查代码热循环，彻底清零每步 `.item()`、`print(t)`、`if (t > 0):`、`x[bool_mask]` 与 `torch.cuda.empty_cache()`；
4. 确认 DataLoader 开启 `pin_memory=True`、`non_blocking=True` 叠加独立 Copy Stream，并用 `nsys` 验证 H2D 与计算重叠；
5. 新机器上架与内核升级后必跑 L2/L3 `nccl-tests` 门禁，用 **`BusBW`**（而非 `AlgBW`）核对机内 NVLink $\ge 85\%$、跨机 IB $\ge 80\%$ 线速且 `GDRDMA` 生效；
6. 多机分布式任务默认开启 **NCCL Flight Recorder**（`TORCH_NCCL_TRACE_BUFFER_SIZE=10000` + `DUMP_ON_TIMEOUT=1`），确保任何 Hang 死 1 分钟定责；
7. 读 `ncu` 报告时按固定四件套核查：`SOL%` → `Roofline` → `Top Warp Stall` → `Global Load Sectors/Req & Local Spill Bytes`；
8. 接入 DCGM 监控 `XID` 错误、HBM `DBE ECC` 与单卡时钟频率，自动隔离散热降频 Straggler 与静默算错（SDC）病卡。

### 代码二：`nsys` 与 `ncu` 生产级命令行速查表

```bash
# 1. 全局时间线抓 Trace（仅抓 cudaProfilerApi.start/stop 之间的稳态区间，体积小且干净）
nsys profile -o clinic_report --force-overwrite true \
  -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
  python nsys_antipattern_clinic.py

# 2. 终端快速汇总 CUDA API 同步耗时与 Top GPU Kernels（无需开 GUI 也能先判案）
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum clinic_report.nsys-rep

# 3. 外科手术式剖析单个热点 Kernel（务必用 --kernel-name + --launch-count 1 精准锁定！）
ncu --set full --export sgemm_profile --force-overwrite \
  --kernel-name regex:sgemm_2d_tiled --launch-skip 5 --launch-count 1 \
  python sgemm_2d_tile_demo.py
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`GPU MODE`**（单机 `nsys` 全局时间线 + `ncu` 微架构计数器手术台）、**Hugging Face *The Ultra-Scale Playbook***（多机分布式 Trace 重叠排障与瓶颈归因）、**`HuaizhengZhang/AI-Infra-from-Zero-to-Hero`**（全栈生产可观测性与集群稳定性体系）以及 **`deepseek-ai/open-infra-index`**（公开生产级 Perfetto Trace 与 IBGDA 调优）融通，可以把零散的排障经验沉淀为一套从 **单 Warp 指令停顿** 直抵 **万卡集群容错** 的四层可观测性诊断闭环。

#### 统一视角一：`GPU MODE` 单算子 `ncu` 诊断决策树（SOL → Roofline → Warp Stall → Sectors）

用 `nsys` 确认瓶颈确实落在某个耗时长的 GPU Kernel（而非 CPU 阻塞或空窗）后，进入 `ncu` 必须按固定四步读取硬件计数器，直接把微架构信号翻译成代码修改动作：

| `ncu` 诊断信号 / 计数器 | 量化异常判据 | 底层硬件根因 | 直接对应的代码手术动作 |
| :--- | :--- | :--- | :--- |
| **SOL (`Compute %` vs `Memory %`)** | 两者均 $< 50\%$ | **Latency-bound**（Occupancy 过低 / 指令流太短 / 依赖链长） | 调低每线程寄存器/SMEM 抬高活跃 Warp；融合碎小算子减少发射 |
| **`Stall Long Scoreboard`** | 稳居 Top 1–2 Stall 原因 | Warp 死等 Global / L2 `LDG` 数据返回 | 检查下项 **Sectors/Req**；加 `float4` 向量化、双缓冲 `cp.async` / TMA、调高 Triton `num_stages` |
| **Global Load Sectors / Request** | `float` 标量读 $> 4$ sectors/req（理想 $= 4$） | **非合并访存（Uncoalesced）** 造成缓存行扇区浪费 | 将 `threadIdx.x` 重新映射到最内层连续维（呼应 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/)） |
| **`Stall Short Scoreboard`** + Bank Conflicts | `Shared Load Bank Conflicts` 显著 $> 0$ | SMEM 32-Bank 串行冲突或 SFU 特殊数学单元堵塞 | 对 SMEM Tile 加 `+1/+4` Padding 或改用 CuTe XOR Swizzle；`exp` 换 `exp2` |
| **`Stall Barrier`** | 大量 Warp 停在 `__syncthreads()` | Block 内 Warp 分支发散或负载极度不均 | 消除跨 Warp 同步（如 FA-2 Split-Q 替代 Split-K）；归约改用 `__shfl_down_sync` |
| **Local Memory Store/Load $> 0$** | 非零本地内存读写 | **Register Spilling（寄存器溢出到 Global/L1！）** | 缩小 2D 微块 `TM × TN`、精简局部数组或调整 `--maxrregcount` |
| **`Stall Math Pipe Throttle`** | 伴随 SOL Compute $> 75\%$ | ALU / Tensor Core 算力管线已打满 | **接近硬件物理极限**！进一步提速需升级低精度（BF16 → FP8）或改算法减 FLOPs |

#### 统一视角二：*The Ultra-Scale Playbook* 集群级多 Rank Trace 排障指纹

在 64–1024 卡分布式训练中，单看 1 张卡的 Trace 往往会产生严重误判，必须把多张 Rank 的时间线上下对齐联合判读：
1. **未重叠的裸露 NCCL 气泡（Exposed Collective Bubbles）**：观察 Compute Stream 与 NCCL Stream——若 `ncclDevKernel_AllReduce/AllGather` 发生期间主计算流完全空白，说明梯度分桶过大/过小、FSDP `prefetch` 未生效，或单卡 $B_{\text{local}}$ 跌破通信隐藏临界点（衔接 [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/)）。
2. **Straggler（慢节点 / 病卡）的经典指纹**：在多 Rank 并排 Trace 中，**正常 Rank 进入 `ncclKernel` 的开始时间戳很早但耗时拉得极长，而有且仅有某 1 张 Rank 进入 `ncclKernel` 的时间最晚、且一进来全集群所有 Rank 在同一微秒齐刷刷结束**——那张最晚进入通信的卡就是拖垮全集群的真凶（常见根因：散热降频、主机 CPU 抢占、单张 IB 网卡丢包重传或 HBM 边缘降速）！
3. **DataLoader 喂数卡顿**：每步迭代开头所有 Rank 整齐出现数十毫秒空白，CPU 轨道停在 `__getitem__` / 远程对象存储拉取或未开 `pin_memory=True` 的分页拷贝。
4. **NVLink vs IB/RoCE 拥塞退化**：若机内 TP `AllReduce` 耗时突然飙高 $10\times$，大概率是容器/驱动异常导致 NCCL 悄悄降级走了 **PCIe / SHM（`PHB/SYS`）** 而非 **NVLink（`NVL`）**；若跨机 DP/EP 掉速，需立即核查是否丢失 `nvidia-peermem` 导致退回主机内存转发，或 RoCEv2 网络未正确配平 **PFC（Priority Flow Control）+ ECN（显式拥塞通知）** 引发严重尾延迟与丢包重传！

#### 统一视角三：`HuaizhengZhang/AI-Infra-from-Zero-to-Hero` × `deepseek-ai/open-infra-index` 生产可观测性与容错

大规模集群不仅要快，还要在数千张卡连续跑数周时“**看得清、扛得住、不静默算错**”：
- **硬件指标替代虚假 `GPU-Util`**：生产监控统一接入 **DCGM Exporter → Prometheus/Grafana**，核心紧盯 `DCGM_FI_PROF_SM_ACTIVE`、`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`（真实 Tensor Core 活跃率）、`DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL`、`DCGM_FI_DEV_XID_ERRORS` 以及 HBM 不可纠正 **DBE ECC 错误计数**。
- **静默数据损坏（SDC, Silent Data Corruption）治理**：最阴险的硬件故障不是直接报 `Xid 79` 宕机，而是某颗故障 Tensor Core 默默算错几位浮点数却不报错，导致数万卡训练 Loss 莫名发散或吐出 `NaN`！工业界对策包括：周期性在空闲窗口跑轻量确定性矩阵乘校验（Checksum Canary）、实时监控单 Rank 梯度范数离群跳变，以及自动隔离可疑节点。

---

### 4.2 标杆源码与工具深度拆解（模块路径、核心机制与工程取舍）

#### 1. `NVIDIA/nccl-tests`：集群通信带宽验收的“黄金尺子”

- **核心模块路径**：`src/all_reduce.cu`、`src/alltoall.cu`、`src/common.cu`（含 `getBw()` 带宽换算核心函数）及 `doc/PERFORMANCE.md`。
- **关键数学换算（`AlgBW` vs `BusBW`）**：新手跑完 `all_reduce_perf` 常常把 `algbw` 当成硬件带宽并误以为“显卡只跑出一半速度”！`nccl-tests` 定义了两个严格区分的指标（张量字节数 $S$、实测耗时 $t$、卡数 $N$）：

  $$
  \text{AlgBW} = \frac{S}{t}, \qquad \text{BusBW}_{\text{AllReduce}} = \text{AlgBW} \cdot \frac{2(N-1)}{N}, \qquad \text{BusBW}_{\text{AG/RS/All2All}} = \text{AlgBW} \cdot \frac{N-1}{N}
  $$

  - **为什么必须看 `BusBW`？** `BusBW` 乘上了最优环形算法下每张卡硬件链路的真实总数据移动系数，使其**与卡数 $N$ 无关，可直接与物理单向带宽上限比对**！例如 8 卡 H100 SXM（单向 NVLink $450\text{ GB/s}$）跑大消息 `all_reduce_perf`，健康机器的 `BusBW` 应稳达 **$370 \sim 410\text{ GB/s}$**（约 85%–90% 线速）；跨机 8 机 64 卡 400G IB（单卡单向 $50\text{ GB/s}$）应达 **$42 \sim 47\text{ GB/s}$**。任何显著低于该阈值的结果都应立即触发 `NCCL_DEBUG=INFO` 与 `NCCL_TOPO_DUMP_FILE=topo.xml` 排查拓扑降级。

#### 2. `deepseek-ai/open-infra-index` × `deepseek-ai/profile-data`：真实生产级万卡框架 Trace 解剖

- **核心模块与公开数据**：`deepseek-ai/profile-data`（DeepSeek 开源周放出的真实 H800 训练 `DualPipe` 与推理 `Prefill/Decode` Perfetto/Chrome JSON Trace，可直接拖进 `ui.perfetto.dev` 逐微秒放大查看！）及 `deepseek-ai/DeepEP` 中的 IBGDA 调优参数。
- **打开这份真实生产 Trace 你能直接看到的三条硬核工程真相**：
  1. **计算与通信并轨无缝拼接**：在 `train.json` 中可以看到主计算流上紧密排布的 `FlashMLA / DeepGEMM` 算子与通信流上仅占 ~20 个 SM 的 `DeepEP dispatch/combine` 完整上下并行，几乎找不到传统 Megatron Trace 里那种大片暴露在外的通信黑窗。
  2. **双 Batch 推理微批乒乓（Micro-batch Ping-Pong in Serving）**：在推理 Decode Trace 中，DeepSeek 将在线 Batch 拆成两个微批交替执行——当微批 A 正在走纯 RDMA IBGDA 通信等待专家返回时，微批 B 正在占满全部 SM 跑 Attention/MLP，把极度敏感的 Decode TPOT 中的通信暴露压至近零！
  3. **IBGDA 与 QP 调优取舍**：使用 `NVSHMEM_IBGDA_NUM_RC_PER_PE` 为每对通信节点配置足够多的 InfiniBand RC QP（Queue Pair）防止单队列头阻塞，并用环境变量锁定通信 SM 配额，在通信延迟与计算算力之间取得最优平衡。

#### 3. PyTorch Profiler + `nsys` + NCCL Flight Recorder 工程组合

- **核心排障环境变量与开关**：
  - `TORCH_NCCL_TRACE_BUFFER_SIZE=10000` + `TORCH_NCCL_DUMP_ON_TIMEOUT=1`（**NCCL Flight Recorder 飞行记录仪**）：分布式训练最怕“集群卡死 Watchdog 超时却不知道是谁漏发了集合通信”。开启飞行记录仪后，每个 Rank 在内存中循环记录最近一万条集合通信的序列号、Shape 与入队/完成状态，一旦超时自动 Dump JSON，30 秒锁定哪张 Rank 没进 `AllReduce`！
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`：消除动态变长训练/推理下 Caching Allocator 大块碎片触发的百毫秒级 `cudaMalloc/Free` 停顿。

---

### 4.3 工程规范、经典基准与跨阶段衔接

本节点聚焦实证测量与系统工程方法论（无单一算法论文），以工业界最权威的 **大规模集群可靠性基准** 与 **四级上线验收 SOP** 作为核心规范，并串起前后阶段全部实战节点：

#### 1. 工业级可靠性标杆：Meta *The Llama 3 Herd of Models*（Section 3.3 实证基线）

Meta 披露的 **16,384 张 H100 连续 54 天预训练** 确立了现代大规模 AI Infra 的运维基准线：
- **故障常态化认知**：54 天发生 419 次非计划中断（MTBF 仅约 **3 小时**），其中 GPU 硬件故障 **30.1%**（`Xid 79/48/63/94`）、HBM3 显存故障 **17.2%**、软件与驱动 Bug **14.8%**、网络/光模块/交换机 **~7%**；
- **90%+ 有效训练时间（Goodput Time）的四大支柱**：① 作业启动前自动化健康扫描（DCGM + 成对 `nccl-tests` 筛病卡）；② **异步内存快照（Async Checkpointing）** 配合高速分布式存储把存盘停顿从分钟级压到秒级；③ 发现 Xid/ECC 或 Straggler 自动踢出节点并从热备池无缝接替重启；④ 利用 NCCL Flight Recorder 快速界定软硬件挂起责任。

#### 2. 四级集群与算子性能验收标准 SOP

在任何新机器上架或新模型训练/部署上线前，按由底向上顺序通过四道硬门禁：
1. **L1 单卡算力与带宽基线**：测 `cublas` BF16/FP8 GEMM 达到硬件标称 80%+、拷贝带宽达到 HBM 标称 85%+，确认无散热降频或功耗墙锁定；
2. **L2 机内互联门禁**：跑 8 卡 `all_reduce_perf`（1B–8GB），核对 `BusBW` 吃满 NVLink 标称 85%+ 且 `NCCL_DEBUG=INFO` 确认走 `NVL` 而非 `PHB/PXB`；
3. **L3 跨机网络门禁**：多机两两配对及全集跑 `all_reduce_perf` 与 `alltoall_perf`，确认 GPUDirect RDMA 生效、无单机网卡掉速或 RoCE PFC 死锁，筛出全部 Straggler；
4. **L4 端到端 Trace 审计**：用 `nsys --capture-range=cudaProfilerApi` 抓稳态 3–5 步，逐条核销 4 大反模式（隐式同步 / Launch-bound / 非锁页 H2D / Alloc 抖动）与暴露通信气泡，再对 Top 3 最重 GPU Kernel 拉起 `ncu` 做微架构收尾。

#### 3. 跨阶段知识与实战闭环衔接

- **承接上游基础（Stage 0）**：在 [pytorch-profiler](/notes/00-foundations/pytorch-profiler/) 中你掌握了 PyTorch Kineto 的 Python/CUDA 轻量时间线追踪；本节点将其全面升级至硬件计数器级 `nsys` / `ncu`、CUDA Graph 捕获、GPU 内存池排障与多机 RDMA/NCCL 排错。
- **反哺同阶段核心（Stage 4）**：本节点的 `ncu` Roofline / SOL / Warp Stall 诊断直接驱动 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) 的 10 级 SGEMM 与 DeepGEMM 调优，同时用 `nsys` 多流轨道与 `nccl-tests` BusBW 为 [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) 的 TP/PP/DP 重叠与 MFU 核算提供铁证。
- **直通下游毕业大考（Stage 5）**：在最终的端到端压测节点 [capstone-bench](/notes/05-capstone-and-internship/capstone-bench/) 中，本节点的 `nsys` 尾延迟归因、反模式清零清单与 Goodput 基准方法论将直接作为你完整 Agent × LLM 推理服务的回归门禁与调优交付件！

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 公开课 / 社区 | `GPU MODE` · NVIDIA *Nsight Systems / Compute Guide* | `nsys`→`ncu` 两级诊断漏斗、SOL/Roofline/Occupancy/Warp Stall（`Long/Short Scoreboard`, `Barrier`, `Math Pipe Throttle`, Sectors & Spilling）完整决策树 | [GPU MODE](https://github.com/gpu-mode/lectures) · [Nsight Compute Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| 开源书 | Hugging Face *The Ultra-Scale Playbook* | 多 Rank Trace 对齐排查未重叠 NCCL 气泡、Straggler 慢节点时间线指纹、DataLoader 阻塞与 NVLink/IB 降级 | [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) |
| 开源书 / 基础设施总目 | `HuaizhengZhang/AI-Infra-from-Zero-to-Hero` · `deepseek-ai/open-infra-index` | 生产级 DCGM 可观测性、IBGDA/RDMA 调优、SDC 静默数据损坏防护、DeepSeek 公开生产 Perfetto Trace (`profile-data`) 解剖 | [AI-Infra-from-Zero-to-Hero](https://github.com/HuaizhengZhang/AI-Infra-from-Zero-to-Hero) · [open-infra-index](https://github.com/deepseek-ai/open-infra-index) · [profile-data](https://github.com/deepseek-ai/profile-data) |
| 标杆工具 / 工业基准 | `NVIDIA/nccl-tests` · Meta *Llama 3 Herd of Models* (Sec. 3.3) | `AlgBW` vs `BusBW` 精确换算公式、NCCL Flight Recorder 挂起排障、16,384 卡 54 天真实故障画像（Xid/ECC/Straggler）与四级验收 SOP | [GitHub: NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests) · [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) |
| 跨阶段衔接 | 上下游关联专题 | PyTorch Kineto 基础、CUDA GEMM 微架构优化、3D 并行通信重叠与最终端到端压测交付 | [pytorch-profiler](/notes/00-foundations/pytorch-profiler/) · [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) · [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) · [capstone-bench](/notes/05-capstone-and-internship/capstone-bench/) |


## 5. 知识掌握清单
- [ ] `[L1]` 能用第一性原理戳穿“为何 `nvidia-smi` 显示 `GPU-Util = 100%` 但真实 MFU 仅 12%”的常见误区
- [ ] `[L1]` 牢记先 `nsys` 看系统时间线、再 `ncu` 钻单个热点 Kernel 的排障铁律，熟练写出两者的精准采样命令
- [ ] `[L1]` 熟记 PCIe Gen4/5、NVLink 4/5 与 400G InfiniBand 的数量级带宽阶梯及各自适配的并行流量
- [ ] `[L2]` 能一眼识别 4 大 GPU 反模式（隐式同步、Launch-bound、非 Pinned H2D、`cudaMalloc` 抖动）的 `nsys` 视觉指纹并完成修复
- [ ] `[L2]` 能根据 `ncu` 的 SOL %、Roofline 落点、Global Sectors/Req、Spill Bytes 与 Top Warp Stall 准确给出算子手术动作
- [ ] `[L2]` 能画出 GPUDirect RDMA 相比传统 TCP/IP 省去的三次拷贝路径与 CPU 介入开销，并会查 `nvidia-peermem` 降级
- [ ] `[L2]` 能用 `BusBW = AlgBW * 2*(N-1)/N` 校验 `nccl-tests` 实测是否跑满硬件标称带宽，避免误把 `AlgBW` 当线速
- [ ] `[L3]` 能从多 Rank 对齐 Trace 中识别暴露 NCCL 气泡与 Straggler 慢节点指纹（“最晚进入、齐刷刷结束”）
- [ ] `[L3]` 掌握 NCCL Flight Recorder 定位分布式挂死、DCGM 监控 `TENSOR_ACTIVE`/XID/ECC 以及 SDC 静默数据损坏防护闭环
- [ ] `[L3]` 能完整落地新集群 L1→L4 四级上线验收 SOP，并读懂 DeepSeek 公开 Perfetto Trace 的双微批乒乓与 SM 隔离技术

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现区间并集/重叠计算与 4 大性能反模式自动诊断器，再运行 `python scripts/run-labs.py --node nsys-ncu-cluster`（`--mode bugs` 复现 99% 假利用率与串行 NCCL 气泡）。

### Kata 输入/输出验证契约

| 核心验收模块 | 输入契约 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| **时间线区间并集与重叠计算器** | 计算流区间列表 + 通信流区间列表 | 准确算出真实重叠时长、暴露通信气泡占比，精准区分串行 NCCL 与完全隐藏通信 |
| **4 大反模式与 Straggler 诊断器** | 模拟 Trace 事件（Sync / Launch / H2D / Alloc / Multi-Rank 步时） | 准确自动标出主瓶颈类别、`BusBW` 换算值与拖垮全集群的 Straggler Rank ID |
| **故障注入对照（`--mode bugs`）** | 假高利用率（99% GPU-Util / 12% MFU）与未重叠通信案例 | 戳穿表面指标幻觉并给出精确根因与修复建议 |

### Lab 1：单卡 4 大反模式埋雷与 `nsys` 手术台（`./labs/lab1_nsys_antipattern_clinic.py`）
1. **实验步骤**：用 `nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi` 抓取第 3 节 `nsys_antipattern_clinic.py` 的完整 Trace；用桌面端 **Nsight Systems GUI** 打开 `.nsys-rep` 文件，按 NVTX 区间放大对比 4 组 `BAD` 与 `GOOD`，逐一截图标注：① `cudaStreamSynchronize` 阻塞条；② 40 个碎片小 Kernel vs 单个 `cudaGraphLaunch`；③ Pageable H2D 与计算串行 vs 独立 Stream 重叠；④ `cudaMalloc/Free` 全局停顿毛刺，整理出完整优化前后耗时对照表。
2. **预期量化验证**：4 组修复后的实测加速比通常都在 **$1.8\times \sim 8\times$** 之间（其中 CUDA Graph 针对碎小算子常达 **$3\times \sim 10\times$**，取消每步 `empty_cache()` 抖动可达 **$5\times+$**）。
3. **常见踩坑点**：① **Windows 权限问题**：若 `nsys` 提示 OS Runtime 追踪权限不足，请以管理员权限启动终端，或先去掉 `osrt` 仅跑 `-t cuda,nvtx`；② 忘记先预热（Warmup）就把第 1 次 JIT 编译/cuBLAS 初始化混进 Trace，干扰主体分析（务必在 `cudaProfilerStart()` 前预热 3–5 步）。

### Lab 2：用 `ncu` 体检你手写的 CUDA / Triton 算子（`./labs/lab2_ncu_kernel_clinic.md`）
1. **实验步骤**：挑选你在 `cuda-gemm-opt` 中手写的 V2（Coalesced SGEMM）与 V5（2D Register Tiled SGEMM），或 `flash-attention` 的 Triton Kernel，执行 `ncu --set full --kernel-name regex:... --launch-skip 3 --launch-count 1` 抓出 `.ncu-rep` 报告。在 Nsight Compute GUI 记录 4 项硬指标：`Compute (SM) Throughput %`、`Memory Throughput %`、`Achieved Occupancy %`、`Top 2 Warp Stall Reasons`。据此做至少 **1 轮针对性调优**（例如扩大 Tile / 加 `float4` 向量化 / 调整 Triton `num_stages`），再次运行 `ncu` 对比数据变化。
2. **预期量化验证**：从 V2 升级到 V5 后，你应在 `ncu` 里亲眼看到 `Memory Throughput %` 高企、Top Stall 为 `Stall Long Scoreboard` 的 Memory-bound 形态，成功转变为 `Compute Throughput %` 跃升至 **60%–80%+**、Roofline 落点显著向右上方移动的 Compute-bound 形态！
3. **常见踩坑点**：① **报 `ERR_NVGPUCTRPERM` 性能计数器无权限**：在 NVIDIA Control Panel → Developer → Manage GPU Performance Counters 中勾选“Allow access to the GPU performance counters to all users”（Linux 下加内核参数 `NVreg_RestrictProfilingToAdminUsers=0` 或使用 `sudo` 运行 `ncu`）；② 不加 `--launch-count 1` 导致剖析耗时漫长，切记每次只精准打点 1 次 Kernel 发射！

### 进阶挑战（Stretch Challenges）

- **`[S1]` 编写自动解析 `nsys` SQLite 导出的诊断脚本**：运行 `nsys export --type=sqlite clinic_report.nsys-rep`，用 Python `sqlite3` 自动统计 `cudaStreamSynchronize` 总阻塞耗时、平均 Kernel 时长（抓 Launch-bound）与 H2D-Compute 重叠率，输出一份自动化体检打分报告。
- **`[S2]` 解剖 `deepseek-ai/profile-data` 真实 H800 生产 Trace**：下载 DeepSeek 公开的训练/推理 Perfetto JSON 拖入 `ui.perfetto.dev`，截图标出 `DualPipe` 中 `DeepEP` 通信与 `DeepGEMM/FlashMLA` 并轨重叠以及推理双微批乒乓的精确微秒边界。
- **`[S3]` 实现 `nccl-tests` BusBW 自动验收门禁脚本**：写一个支持解析 `all_reduce_perf` / `alltoall_perf` 输出的自动化脚本，按芯片与互联配置（NVLink4 / 400G IB / PCIe4）自动校验大包 `BusBW` 线速占比并输出红绿放行结论。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么 `nvidia-smi` 显示 `GPU-Util = 99%`，模型实际训练 MFU 却只有 12%？真正该用什么指标和工具看真实的硬件算力利用率？**

<details><summary>参考思路与定量要点</summary>

- `nvidia-smi` 的 `GPU-Util` 是**时间占比而非空间/算力占比**：只要采样周期内 GPU 上有任意哪怕 1 个只占 1% SM 的极小 Kernel 在执行，它就显示接近 100%。大量 Memory-bound 算子、低 Occupancy 算子、甚至等待同步的 NCCL 通信 Kernel 都会把 `GPU-Util` 刷成 99%！
- 真实评估应分层看：① **端到端宏观**：按 $6ND$ 算 **MFU**（对比硬件峰值 BF16/FP8 TFLOPS）；② **集群监控**：看 **DCGM 的 `SM_ACTIVE` 与 `TENSOR_ACTIVE`（FP16/BF16 Tensor Core 活跃度）**；③ **单算子精准剖析**：用 **`ncu`** 看 `Compute (SM) Throughput %`、Tensor Pipe 利用率与 Roofline 落点。

</details>

2. **`[L1]` 排查一个慢任务时，为什么铁律是“先 `nsys` 看全局时间线，再 `ncu` 钻单个热点 Kernel”？直接上 `ncu` 会遇到哪两大致命问题？**

<details><summary>参考思路与定量要点</summary>

- **问题一（极端重放开销）**：`ncu` 需要多次重放每个 Kernel 以采集完整硬件事件计数器，直接包整个训练/推理任务会导致运行慢 $100\times \sim 1000\times$ 甚至永远跑不完。
- **问题二（系统级盲区）**：`ncu` 逐个隔离重放 GPU Kernel，**完全看不到 GPU 外部和 Kernel 之间的空窗**——如果真正瓶颈是 CPU 侧 Python 阻塞、隐式 `.item()` 同步、DataLoader 没开 `pin_memory` 或是 NCCL 跨机阻塞，`ncu` 里单个算子可能看起来跑得飞快，让你彻底查错方向！因此必须先用低开销（$<5\%$）的 `nsys` 抓全景定位真凶，确认瓶颈确实落在某个具体长耗时 GPU Kernel 上后，再精准拉起 `ncu`。

</details>

3. **`[L2]` GPUDirect RDMA 相比传统 TCP/IP 跨机传输张量，省掉了哪几次昂贵的数据拷贝和 CPU 介入？**

<details><summary>参考思路与定量要点</summary>

- **传统 TCP/IP 跨机发送路径**：`GPU HBM` $\xrightarrow{\text{拷贝 1 (PCIe)}}$ `Host 用户态内存` $\xrightarrow{\text{拷贝 2 (CPU)}}$ `OS 内核态 Socket Buffer` $\xrightarrow{\text{拷贝 3 (PCIe)}}$ `NIC 网卡`（接收端再反向拷贝 3 次，全程伴随 CPU 中断、系统调用上下文切换与 TCP 协议栈处理）。
- **GPUDirect RDMA 路径**：借助 PCIe P2P 寻址与 RDMA 网卡，网卡直接跨越 PCIe Switch 访问 GPU HBM 物理地址（`GPU HBM ↔ PCIe Switch ↔ NIC ↔ Network`），**彻底省去 Host 内存与 OS 内核态的 2–3 次多余拷贝、零 CPU 协议栈介入**，带宽吃满 400G IB 线速、延迟降至数微秒。

</details>

4. **`[L2]` 在 `nsys` 时间线上，如果你看到 `cudaStreamSynchronize` 频繁出现且 GPU 算子轨道之间满是大片黑色间隙，第一反应应该去 PyTorch 代码里搜哪几类典型写法？**

<details><summary>参考思路与定量要点</summary>

- 第一时间全局搜索任何**逼迫 CPU 读取 GPU 标量/控制流或触发现场内存整理**的代码：
  1. **热循环标量回传**：`loss.item()`、`.cpu()`、`.numpy()`、`print(gpu_tensor)`、在每步往 TensorBoard/WandB 写标量；
  2. **数据依赖的 Python 分支/索引**：`if (grad_norm > max_norm):`、基于 GPU 布尔掩码的动态索引 `x[mask]`（输出 Shape 未知，CPU 必须等 GPU 算完 `nonzero()` 计数才知道分配多大显存！）；
  3. **同步拷贝与显存干预**：缺少 `non_blocking=True` 的 `.to('cuda')`（尤其是未锁页张量）以及热循环中误调用的 `torch.cuda.empty_cache()` 或手动 `torch.cuda.synchronize()`。

</details>

5. **`[L2]` 在 64 卡多 Rank 并排 `nsys` 时间线里，怎么一眼区分“整个集群网络链路拥塞”与“仅有 1 张病卡掉速成为 Straggler”？`nccl-tests` 中为什么必须看 `BusBW` 而非 `AlgBW`？**

<details><summary>参考思路与定量要点</summary>

- **网络全局拥塞 vs 单卡 Straggler 指纹**：
  - **单卡 Straggler**：63 张健康卡都很早进入 `ncclKernel` 并在里面空旋等待很久，而有且仅有那 1 张病卡进入 `ncclKernel` 的时间最晚，且**它一进去，全部 64 张卡几乎在下一微秒齐刷刷结束通信**！通信通道本身极快，慢的是病卡的计算/喂数；
  - **全局网络拥塞/降级**：64 张卡几乎同时齐刷刷进入 `ncclKernel`，但所有卡都在真正缓慢传数据并耗时极长，结束时间同步延后；
- **`BusBW` vs `AlgBW`**：`AlgBW = S / t` 未计入最优 Ring 算法每卡真实物理收发的系数 $\frac{2(N-1)}{N}$（AllReduce）；只有 `BusBW = AlgBW * 2(N-1)/N` 消除了卡数 $N$ 的依赖，直接对应硬件单向物理线速（如 H100 NVLink 450 GB/s 健康值应达 370–410 GB/s）。

</details>

6. **`[L3]` 用 `ncu` 剖析一个自定义算子时，你分别看到了以下三种微架构信号组合，请各给出精准根因和对应代码改法：**
   - **组合 A**：`Compute SOL = 22%`, `Memory SOL = 28%`, `Occupancy = 12.5%`, `Local Memory Spill Bytes = 256 B`；
   - **组合 B**：`Compute SOL = 18%`, `Memory SOL = 86%`, `Top Stall = Long Scoreboard`, `Global Load Sectors/Req = 24`；
   - **组合 C**：`Compute SOL = 42%`, `Memory SOL = 51%`, `Top Stall = Short Scoreboard`, `Shared Load Bank Conflicts = 1.8M`。

<details><summary>参考思路与定量要点</summary>

- **组合 A（Latency-bound + 严重 Register Spilling）**：双 SOL 均 < 30% 说明既没吃满算力也没吃满带宽，罪魁是寄存器溢出到慢速 Local Memory 且把 Occupancy 死压在 12.5%。**改法**：缩小 2D 微块 `TM × TN` 或减少线程私有数组，用 `ptxas -v` 将 `spill bytes` 清零并释放活跃 Warp；
- **组合 B（严重非合并访存导致的伪带宽饱和）**：`float` 理想是 `4 sectors/req`，实测 `24` 说明 83% 的 HBM 缓存行流量全是无用字节浪费！**改法**：调整线程索引映射让 `threadIdx.x` 对齐最内层连续内存维，叠加 `float4` 128-bit 向量加载与双缓冲；
- **组合 C（Shared Memory 32-Bank 冲突堵塞）**：`Short Scoreboard` 指向 SMEM 延迟排队，百万级 Bank Conflicts 拖垮指令发射。**改法**：对 SMEM Tile 加 `+1/+4` Padding 或改用零空间浪费的 CuTe XOR Swizzle 布局。

</details>

7. **`[Staff]` 战时排障三连追问：昨晚机房维护升级驱动/内核后，今早一个运行在 128 张 H100（16 机 × 8 卡，400G IB，3D 并行）上的 70B 预训练任务恢复拉起，但 MFU 从维护前的 49.5% 暴跌到了 18.2%，没有任何报错退出，且所有卡 `nvidia-smi` 都显示 `98%`。你作为值班 AI Infra Lead 接手后只有 20 分钟定位根因并恢复，请按三步追问给出完整作战手册：**
   - **追问 A（前 5 分钟零侵入宏观分诊）**：先查哪 3 项集群级指标/命令，把问题范围瞬间缩小到“单机坏卡/Straggler”、“机内 NVLink 降级”还是“跨机 RDMA/网络异常”？
   - **追问 B（中间 10 分钟抓铁证）**：如果初步怀疑跨机通信退化，怎么用 `nccl-tests` + `NCCL_DEBUG=INFO` + 1 份 3 步 `nsys` Trace 拿到无可辩驳的硬件/驱动铁证？（精确写出要盯的日志关键字和数值门槛）
   - **追问 C（后 5 分钟止血与防复发门禁）**：假定最终确认是其中 2 台机器升级内核后丢了 `nvidia-peermem` 且有 1 张卡触发 PCIe 降级（Gen5 → Gen3）兼热降频，如何分钟级恢复训练，并把什么硬门禁写进机房维护 SOP 防止下次再犯？

<details><summary>Staff 级三连参考作战要点</summary>

- **追问 A（前 5 分钟 3 项宏观分诊）**：
  1. 看 **DCGM Grafana 面板**：对比 128 张卡的 `TENSOR_ACTIVE`、`GPU_CLOCK`、`TEMP` 与 `XID/ECC` 热力图——瞬间排除全群算力下降还是个别卡温度/时钟异常掉速（Straggler）；
  2. 看 **训练日志步时拆解与多节点硬件自检**：批量 `pdsh` 在 16 台机跑 `nvidia-smi topo -m`、`nvidia-smi --query-gpu=pcie.link.gen.current,clocks.sm --format=csv` 与 `lsmod | grep nvidia_peermem`；
  3. 抽查 2 台跨机节点的 IB 端口计数器（`ethtool -S` / `perfquery` 看有无 `port_xmit_discards` / PFC 暂停帧风暴 / 链路降速）。
- **追问 B（中间 10 分钟铁证锁定）**：
  - 跑 **L2 机内 8 卡 + L3 跨机配对 `all_reduce_perf`**：健康基线为机内 NVLink `BusBW >= 370 GB/s`、跨机 400G IB `BusBW >= 40 GB/s`；若跨机跌至 `10–15 GB/s` 且开启 `NCCL_DEBUG=INFO` 后日志打印 `NET/IB ... Using Host Memory` 而**未见 `GDRDMA`**（或见 `PXB/SYS` 替代 `NVL`），铁证锁定 GPUDirect RDMA 失效；
  - 对故障前后的正常节点 + 可疑节点同抓 3 步 `nsys --capture-range=cudaProfilerApi`：上下对齐多 Rank 时间线，一眼看到计算轨道与裸露 NCCL 轨道是否被单台慢节点或全群慢 RDMA 拉长。
- **追问 C（分钟级止血 + 运维防复发门禁）**：
  - **分钟级止血**：立刻对 2 台缺失 `nvidia-peermem` 和 1 台降频病机执行 K8s/Slurm `Cordon & Drain` 隔离，用热备池 3 台健康节点无缝顶替并从最新异步检查点续训，10 分钟内先把 128 卡 MFU 救回 49%+；线下再重装 DKMS 模块并报修散热故障卡；
  - **制度化防复发门禁**：将 **L1–L4 自动化健康检查（`DCGM Diag` + `nvidia-peermem`/PCIe Gen5 断言 + 机内/跨机 `nccl-tests BusBW` 红线）** 强制绑定为机房维护后节点重新 `Uncordon` 进生产池的自动化 Pre-flight Admission Gate，未达标节点永远无法进入训练作业池！

</details>
