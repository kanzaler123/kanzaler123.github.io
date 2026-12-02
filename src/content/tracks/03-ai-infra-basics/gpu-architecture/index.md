---
id: gpu-architecture
title: GPU 架构与存储层次
titleEn: GPU Architecture & Memory
stage: 硬件建模层
stageEn: Hardware & Modeling
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [cpp-memory-cache, pytorch-internals]
status: todo
deliverable: 摸清本机 GPU 的 SM/Warp/Tensor Core/HBM 规格，用微基准实测显存带宽与算力上限
---

# GPU 架构与存储层次

> **定位**：所有算子优化、显存管理与推理调度，本质上都是在与 GPU 的物理计算单元和分级存储系统博弈。掌握 SM、Warp、Tensor Core 与 HBM/SRAM 之间 10 倍以上的速度鸿沟，是进入 AI Infra 的第一把钥匙。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：GPU 就像一座把几万名“算术快手”塞进同一栋楼的超级工厂，真正的瓶颈几乎从来不是他们算得慢，而是从大楼外面的仓库（显存）往工位（片上缓存）搬原料太慢。
- **生活类比**：把 CPU 想象成 **4 位全能米其林主厨**（菜刀、调料全在手边，单道复杂菜极快）；把 GPU 想象成 **10,000 名流水线切菜工**，每 **32 人绑成一排齐步走（Warp）**。如果切菜工每次切完一片菜都要跑到 500 米外的大仓库（HBM）再拿下一片，99% 时间都花在跑步上；聪明的办法是：一排 32 人**顺手一次抱回整筐连续摆放的菜（合并访存）**，放在桌边小篮子（SRAM）里切完再换下一筐，并且让好几批工人轮流上场，谁在等搬菜就立刻换下一批干活（延迟隐藏）。
- **15 行零依赖可跑玩具**（感受“整筐连续拿”vs“满仓库乱跑”的搬运次数悬殊）：

```python
# 模拟 1 个 Warp (32 名线程) 各自读取 1 个 4 字节数字，仓库每次最少整箱搬 128 字节
def count_128b_trips(byte_addrs):
    return len({addr // 128 for addr in byte_addrs})

coalesced = [tid * 4 for tid in range(32)]         # 32 人读连续地址 -> 同属 1 箱
strided   = [tid * 1024 * 4 for tid in range(32)]  # 32 人跨行读列 -> 散落 32 箱

print(f"连续合并访存: 搬 {count_128b_trips(coalesced):>2} 箱 (带宽利用率 100%)")
print(f"跨步跳读访存: 搬 {count_128b_trips(strided):>2} 箱 (吞吐暴跌，大量搬运白费!)")

# 顺便算一算分块复用：N x N 矩阵乘把 T x T 原料留在桌边小篮子，搬运量直接缩小 T 倍
N, T = 1024, 32
print(f"朴素搬运元素数 = {2*N**3:,} | {T}x{T} 分块搬运 = {2*N**3//T:,} (省下 {T}x 搬运!)")
```

- **进入本节前记住这 3 个词**：
  1. **Warp（线程束）**：32 个硬件绑在一起齐步走的最小执行编队；
  2. **SRAM vs HBM**：手边极快但极小的“工作台篮子” vs 楼外极大但很慢的“主仓库”；
  3. **合并访存（Coalescing）**：32 人读连续地址合为一车拉走，跳过地址就会拆成 32 趟空跑。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

现代大语言模型推理和训练面临的根本物理矛盾是**算力膨胀远快于显存带宽增长（Memory Wall）**。以 NVIDIA H100 SXM5 为例，其 BF16 Tensor Core 理论算力高达 **989 TFLOPS**，而片外 HBM3 显存带宽仅为 **3.35 TB/s**。这意味着 GPU 每从 HBM 搬运 1 字节 BF16 数据，计算单元就已经有能力完成约 **295 次浮点运算**；如果你的代码只是把数据从 HBM 读进来做一两次乘加就写回（例如朴素的 Elementwise 算子或 Batch=1 的 Decode），99% 以上的 Tensor Core 都在干等数据。

与此同时，GPU 内部存储存在剧烈的层级断层：片上 **Shared Memory（SRAM）** 的聚合带宽可达 **19–33 TB/s**、延迟仅 **20–30 个时钟周期**，容量却只有 **16–30 MB**；片外 **HBM/GDDR** 容量高达 **24–80 GB**（大 3 个数量级），但延迟高达 **400–600 周期**、带宽低 10 倍以上。如何在不依赖 CPU 式庞大缓存和复杂分支预测的前提下，用海量并发隐藏数百周期的访存延迟、并把热数据留在片上 SRAM 反复复用，正是 GPU 架构设计的核心命题。

```mermaid
flowchart TD
    G["GPU Chip (Grid / Kernel Launch)"] --> SM1["SM 0 (Thread Block / CTA)"]
    G --> SMN["SM N-1 (Thread Block / CTA)"]
    SM1 --> WS["Warp Schedulers (32 Threads SIMT)"]
    WS --> CC["CUDA Cores (FP32 / INT32)"]
    WS --> TC["Tensor Cores (MMA Matrix Units)"]
    WS --> RF["Register File (256 KB / SM, ~1 cycle)"]
    SM1 --> SRAM["L1 Cache / Shared Memory SRAM (128-256 KB / SM, ~25 cycles)"]
    SRAM --> L2["Unified L2 Cache (40-72 MB, ~200 cycles)"]
    SMN --> L2
    L2 --> HBM["Global Memory HBM / GDDR (24-80 GB, ~500 cycles)"]
```

### 1.1 进入 Triton 前的必修桥接：CUDA 基础编程模型最小心智

哪怕后续日常优先用 Triton 写融合算子，也**必须先建立 CUDA 线程与存储的最小心智模型**，否则无法理解 Triton 的 `BLOCK_SIZE`、`num_warps` 与合并访存边界：

```cpp
// 最小 CUDA Kernel 心智：每个线程负责 1 个元素，通过 Grid/Block 坐标定位全局下标
__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // 全局唯一线程 ID
    if (idx < n) {                                    // 边界保护（末尾 Block 可能越界）
        c[idx] = a[idx] + b[idx];                     // 相邻 threadIdx.x 读相邻地址 -> 合并访存!
    }
}
// 启动配置：vec_add<<<ceil(n / 256), 256>>>(a, b, c, n);
```

- **四级执行坐标**：`Grid`（整次 Kernel 启动，由多个 Block 组成）→ `Block / CTA`（落到同一个 SM，共享一块 Shared Memory，可用 `__syncthreads()` 块内同步）→ `Warp`（32 个连续线程，SIMT 锁步执行，遇到 `if/else` 不同走向会产生 **Warp Divergence** 串行执行两支）→ `Thread`（独占寄存器切片）。
- **合并访存（Memory Coalescing）**：同一 Warp 的 32 个线程若读取连续 128B 显存地址，硬件会合并为 **1 次内存事务**；若跨步随机读取，会被拆成多达 32 次事务，实测有效带宽暴跌 10× 以上。

## 2. 核心原理深挖

### 2.1 CPU vs GPU 设计哲学与硬件执行层级

CPU 面向<strong>低延迟（Latency-oriented）</strong>单线程任务，把大部分晶体管花在多级大缓存、乱序执行和分支预测上；GPU 面向<strong>高吞吐（Throughput-oriented）</strong>数据并行任务，把晶体管集中投入海量精简 ALU、Tensor Core 和超大寄存器堆，通过**零开销上下文切换**来隐藏访存延迟。

软件编程模型与物理硬件存在严格的四级映射关系：
- **Grid → 整个 GPU**：一次 Kernel Launch 启动一个 Grid。
- **Thread Block（CTA）→ 单个 SM**：一个 Block 内的所有线程必然调度到同一个 SM 上，共享该 SM 的 Shared Memory 并可通过 `__syncthreads()` 同步。
- **Warp（32 个连续线程）→ SM 内的 Warp Scheduler**：GPU 的最小硬件调度单元，32 个线程采用 **SIMT（Single Instruction, Multiple Threads）** 模式锁步执行。
- **Thread → CUDA Core / Tensor Core 通道**：每个线程拥有独立寄存器切片；Tensor Core 则以整个 Warp（或 Hopper 上的 Warp Group，128 线程）协同执行单条矩阵乘加指令（如 `mma.sync` / `wgmma`）。

### 2.2 主流 NVIDIA GPU 硬件规格定量对比

AI Infra 工程师必须对消费级单卡与数据中心主力卡的关键指标了然于胸（下表算力均为 **Dense 稠密算力**，不含 2:4 结构化稀疏翻倍宣传值）：

| 硬件指标 | RTX 4090 (Ada, AD102) | A100 SXM4 80GB (Ampere) | H100 SXM5 80GB (Hopper) |
| :--- | :---: | :---: | :---: |
| **SM 数量** | 128 | 108 | 132 |
| **FP32 CUDA Core** | 16,384 (82.6 TFLOPS) | 6,912 (19.5 TFLOPS) | 16,896 (67.0 TFLOPS) |
| **Tensor Core (BF16/FP16)** | 165.2 TFLOPS (FP32 累加)* | 312 TFLOPS | 989 TFLOPS |
| **Tensor Core (FP8 稠密)** | 330.3 TFLOPS (FP32 累加) | 不支持 | 1,979 TFLOPS |
| **单 SM 寄存器堆** | 256 KB (65,536 × 32-bit) | 256 KB (65,536 × 32-bit) | 256 KB (65,536 × 32-bit) |
| **单 SM L1 / Shared Mem** | 128 KB (SRAM 上限 100 KB) | 192 KB (SRAM 上限 164 KB) | 256 KB (SRAM 上限 228 KB) |
| **片上 L2 Cache** | 72 MB | 40 MB | 50 MB |
| **显存容量与位宽** | 24 GB GDDR6X (384-bit) | 80 GB HBM2e (5120-bit) | 80 GB HBM3 (5120-bit) |
| **显存理论带宽** | **1,008 GB/s** (~1.01 TB/s) | **2,039 GB/s** (~2.04 TB/s) | **3,350 GB/s** (3.35 TB/s) |
| **单 SM 最大常驻 Warp** | 48 Warps (1,536 线程) | 64 Warps (2,048 线程) | 64 Warps (2,048 线程) |

> *工程避坑提示*：消费级 RTX 4090 的 BF16/FP16 Tensor Core 在使用 **FP32 累加**（PyTorch 默认高精度 GEMM 路径）时峰值被硬件限制为 **165.2 TFLOPS**，仅在 FP16 累加时达到 330.3 TFLOPS。这就是为什么你在 4090 上实测 `torch.matmul` BF16 最高只能跑到 ~145–155 TFLOPS，而不是宣传页上的 330 TFLOPS。

### 2.3 延迟隐藏（Little's Law）与 Occupancy 定量推导

为什么 GPU 不需要 CPU 那样的大 L1/L2 也能吃满 HBM 带宽？由排队论的 **Little's Law** 可精确计算打满带宽所需的在途访存字节数（Bytes in Flight）：

$$
\text{Bytes in Flight} = \text{Bandwidth} \times \text{Latency}
$$

以 A100（$\beta = 2039\;\text{GB/s}$，HBM 访问延迟 $L \approx 400\;\text{ns}$）为例：

$$
\text{Bytes in Flight} = 2039 \times 10^9\;\text{B/s} \times 400 \times 10^{-9}\;\text{s} \approx 815.6\;\text{KB}
$$

分摊到 108 个 SM 上，每个 SM 在任一时刻必须维持约 **$7.55\;\text{KB}$** 的未完成访存请求。由于一次合并的 Warp 访存事务为 128 字节（32 线程 × 4 字节），单个 SM 至少需要维持 $\lceil 7550 / 128 \rceil \approx 59$ 个并发访存事务（靠多活跃 Warp + 单线程指令级并行 ILP 共同撑起）。

**占用率（Occupancy）** 衡量单个 SM 上实际常驻的活跃 Warp 比例：

$$
\text{Occupancy} = \frac{\text{Active Warps per SM}}{\text{Max Warps per SM}}
$$

活跃 Block 数量受限于三类硬件资源的木桶短板：

$$
N_{\text{blocks/SM}} = \min\!\left(N_{\max},\;\left\lfloor\frac{R_{\text{SM}}}{R_{\text{thread}} \cdot T_{\text{block}}}\right\rfloor,\;\left\lfloor\frac{S_{\text{SM}}}{S_{\text{block}}}\right\rfloor,\;\left\lfloor\frac{W_{\max}}{\lceil T_{\text{block}}/32 \rceil}\right\rfloor\right)
$$

其中 $R_{\text{SM}} = 65536$ 个 32-bit 寄存器。若每个线程消耗 128 个寄存器，一个 SM 最多只能容纳 $65536 / 128 = 512$ 个线程（16 Warps），在 A100 上 Occupancy 最高仅 $16/64 = 25\%$；但要注意 **Occupancy 并非越高越好**——FlashAttention 和 CUTLASS GEMM 往往故意把 Occupancy 压到 25%–50%，换取更多寄存器和 Shared Memory 做大 Tile 复用，只要足量 ILP 能隐藏延迟即可。

### 2.4 合并访存、Bank Conflict 与分支发散

1. **合并访存（Memory Coalescing）**：Global Memory 按 32 字节 Sector（4 个 Sector 组成 128B Cache Line）传输。当一个 Warp 的 32 个线程访问连续地址 `base + tid * 4` 时，只需 **1 次 128B 事务**（带宽利用率 100%）；若按大步长跨行读取导致 32 个线程落入 32 个不同 Sector，硬件被迫发起 32 次 32B 传输（1,024 字节），有效带宽暴跌至 **1/8**！
2. **Shared Memory Bank Conflict**：Shared Memory 在物理上划分为 **32 个等宽 Bank**（每 Bank 宽 4 字节），地址按 `bank_id = (byte_addr / 4) % 32` 轮转映射。若同 Warp 的多个线程访问同一 Bank 的**不同地址**，访问会被串行化（最坏 32 路冲突延迟暴涨 32×）。经典解法是矩阵转置 Tile 声明为 `tile[32][33]`（Padding +1 列）或使用 XOR Swizzling 错开 Bank。
3. **分支发散（Warp Divergence）**：若同 Warp 内 32 线程遇到 `if (tid % 2 == 0) A(); else B();`，由于 SIMT 指令发射器单周期只能广播一条指令，硬件必须先用掩码 `0x55555555` 执行 `A()`（偶数线程干活、奇数线程空转），再用 `0xAAAAAAAA` 执行 `B()`，吞吐直接腰斩。应尽量让分支条件按 Warp 粒度对齐（如 `if ((tid / 32) % 2 == 0)`）。

## 3. 工程实战与最小可运行代码

下面的单卡微基准脚本 `gpu_microbench.py` 直接在 PyTorch 中测量：（1）本机 GPU 物理档案；（2）超大张量拷贝的实测显存带宽（刻意超过 L2 容量以打穿缓存）；（3）大尺寸 BF16/FP16 Tensor Core 实测 TFLOPS；（4）合并访存与跨步访存的真实带宽断崖。

```python
import torch

def cuda_time_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters

def main():
    assert torch.cuda.is_available(), "需要可用的 NVIDIA CUDA GPU"
    prop = torch.cuda.get_device_properties(0)
    print(f"=== GPU 硬件档案: {prop.name} ===")
    print(f"SM 数量: {prop.multi_processor_count} | Compute Capability: {prop.major}.{prop.minor}")
    print(f"显存容量: {prop.total_memory / 1024**3:.2f} GiB | 单 SM Shared Mem: {prop.shared_memory_per_multiprocessor // 1024} KiB")
    print(f"L2 Cache: {prop.L2_cache_size / 1024**2:.1f} MiB | Warp Size: {prop.warp_size}\n")

    # 1. 实测 HBM/GDDR 显存带宽：单张量 512 MiB（远超 L2 Cache），读写总流量 1024 MiB
    num_elems = 128 * 1024 * 1024  # 128M * 4B = 512 MiB
    x = torch.empty(num_elems, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    t_copy = cuda_time_ms(lambda: y.copy_(x))
    bytes_moved = 2 * x.numel() * x.element_size()  # 1 read + 1 write
    bw_gbs = (bytes_moved / 1e9) / (t_copy / 1e3)
    print(f"[带宽测试] 512 MiB Copy: {t_copy:.3f} ms -> 有效显存带宽 = {bw_gbs:.1f} GB/s")

    # 2. 合并访存 vs 跨步访存对比（行归约连续 vs 列归约跨步）
    mat = torch.randn(8192, 8192, dtype=torch.float32, device="cuda")  # 256 MiB
    t_row = cuda_time_ms(lambda: mat.sum(dim=1))
    t_col = cuda_time_ms(lambda: mat.sum(dim=0))
    mat_bytes = mat.numel() * mat.element_size()
    print(f"[访存模式] 连续行规约: {(mat_bytes/1e9)/(t_row/1e3):.1f} GB/s | 跨步列规约: {(mat_bytes/1e9)/(t_col/1e3):.1f} GB/s")

    # 3. 实测 Tensor Core 算力峰值（M=N=K=8192，算术强度 > 2700 FLOPs/Byte，纯 Compute-bound）
    M = N = K = 8192
    for dtype, name in [(torch.bfloat16, "BF16"), (torch.float16, "FP16")]:
        a = torch.randn(M, K, dtype=dtype, device="cuda")
        b = torch.randn(K, N, dtype=dtype, device="cuda")
        t_gemm = cuda_time_ms(lambda: torch.matmul(a, b), warmup=10, iters=30)
        tflops = (2.0 * M * N * K / 1e12) / (t_gemm / 1e3)
        print(f"[算力测试] {name} GEMM ({M}x{N}x{K}): {t_gemm:.3f} ms -> 实测算力 = {tflops:.1f} TFLOPS")

if __name__ == "__main__":
    main()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `jax-ml/scaling-book`（硬件架构章）、`bojieli/ai-infra-book`（硬件定量账本）、`Stanford CS336`（Lecture 5 GPU Architecture）与 `GPU MODE`（硬件 Profiling 直觉）放进同一个坐标系里观察，四份权威资料其实都在反复强调同一条贯穿整个 AI Infra 的**硬件三层物理比例定律**：

1. **代际剪刀差（`jax-ml/scaling-book` × `bojieli/ai-infra-book`）**：芯片演进的核心规律不是“一切都在变快”，而是**计算密度膨胀远快于片外与片间搬运**。把单卡微架构和卡间互联放在同一张账本上对比：

| 硬件维度 | RTX 4090 (Ada) | A100 SXM4 (Ampere) | H100 SXM5 (Hopper) | 工程含义（算子与并行边界） |
| :--- | :---: | :---: | :---: | :--- |
| **BF16 稠密算力 $\pi$** | 165.2 TFLOPS | 312 TFLOPS | 989 TFLOPS | H100 相对 A100 涨 **3.17×**（FP8 达 1979 TFLOPS） |
| **HBM / GDDR 带宽 $\beta_{\text{mem}}$** | 1.01 TB/s | 2.04 TB/s | 3.35 TB/s | 仅涨 **1.64×** $\Rightarrow$ 内存墙加剧近 2 倍 |
| **片上 SRAM 聚合容量** | ~12.8 MB | ~17.7 MB | ~30.1 MB | 每代仅线性微增，必须靠 Tiling 把热点钉在 SRAM |
| **卡间互联（双向）** | PCIe 4.0 (~64 GB/s) | NVLink 3 (600 GB/s) | NVLink 4 (900 GB/s) | NVLink 单向带宽（450 GB/s）仅为 HBM 的 **1/7.4** |
| **算力/片外带宽比 ($\pi/\beta_{\text{mem}}$)** | 164 FLOPs/B | 153 FLOPs/B | 295 FLOPs/B | 决定单卡算子从访存受限跨入计算受限的阈值 |
| **算力/单向互联比 ($\pi/\beta_{\text{link}}$)** | ~5,160 FLOPs/B | ~1,040 FLOPs/B | ~2,200 FLOPs/B | 决定多卡 Tensor Parallel 通信能否被计算掩盖 |

2. **SM 硬件执行模型统一心智图（`Stanford CS336` Lecture 5）**：CS336 用“**四级调度 + 两条生命线**”精准浓缩了 GPU 微架构：
   - **SIMT 32 线程 Warp 是唯一真实执行单元**：单条指令由 Warp Scheduler 广播给 32 个 lane，控制流必须在 Warp 粒度对齐才无分支发散；
   - **Occupancy 是延迟隐藏手段，而非终极优化目标**：每个 SM 有 4 个 Warp Scheduler（Ampere/Ada/Hopper），每周期最多各发射 1 条指令；只要每个 Scheduler 队列里随时有至少 1 个 Ready Warp 顶上 HBM 停顿空隙（结合循环展开提供的单线程 ILP），把 Occupancy 从 100% 主动降到 25%–50% 以换取每线程更多寄存器与更大 Shared Memory Tile，往往反而带来最高实测吞吐；
   - **两条访存生命线**：Global Memory 必须让 Warp 内连续 32 个线程对齐 **128B 合并事务（4 × 32B Sector）**；Shared Memory 必须按 4B 步长错开 **32 个物理 Bank**（`bank = (addr / 4) % 32`），避免同周期多地址撞 Bank 退化为串行访问。
3. **从纸面规格到真机微基准（`GPU MODE` Profiling 直觉）**：`GPU MODE` 强调纸面标称值只是理论天花板，真机运行存在三层隐形折损——**Boost 频率随 TDP 功耗墙动态回落**、**L2 Cache 命中制造“伪超高带宽”假象**、以及**极小张量陷入 CPU Kernel Launch 气泡**。因此一切硬件认知都必须落地到“冷热分离 + 击穿 L2 + `cudaEvent` 同步 + `ncu` 硬件计数器核验”的闭环上。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

在直接啃上万行 CUDA/CUTLASS 源码之前，[`srush/gpu-puzzles`](https://github.com/srush/gpu-puzzles) 是把抽象的 `Grid / Block / Thread / Shared Memory` 压成肌肉记忆的最佳代码靶场。其核心实现集中在仓库根目录的 **`GPU_puzzlers.py`**（配套交互笔记本 **`GPU_puzzlers.ipynb`**），通过 Numba CUDA 模拟器可视化每道题的线程坐标、全局读写与共享内存访问次数。14 道题并非零散练习，而是一条严格递进的 GPU 编程阶梯：

| 闯关阶段 | 题目路径（`GPU_puzzlers.py`） | 核心映射机制与代码范式 | 必须吃透的硬件工程不变量 |
| :--- | :--- | :--- | :--- |
| **Stage 1：单 Block 映射与越界保护** | Puzzle 1 (`map`) → Puzzle 3 (`guard`) → Puzzle 4 (`map_2d`) → Puzzle 5 (`broadcast`) | 1D 线程 `i = cuda.threadIdx.x`；2D 线程 `(i, j)` 与行主序步长；`if i < size:` 越界守卫 | 硬件按 Warp（32 线程）启动，网格维度通常大于真实张量尺寸；**所有 Global Load/Store 前必须加边界守卫**，否则静默越界踩内存 |
| **Stage 2：跨 SM 网格划分** | Puzzle 6 (`blocks`) → Puzzle 7 (`blocks_2d`) | 经典全局索引公式：`i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x` | 当数据量超过单 Block 上限（1,024 线程）时，把任务拆成海量独立 CTA 喂满全部 108–132 个 SM，避免 Wave Quantization 尾波闲置 |
| **Stage 3：片上 SRAM 复用与同步** | Puzzle 8 (`shared`) → Puzzle 9 (`pool`) → Puzzle 10 (`dot`) → Puzzle 11 (`conv`) | 声明 `shared = cuda.shared.array(TPB, numba.float32)`，先协作搬运再 `cuda.syncthreads()` 计算 | **致命坑点**：绝不可将 `cuda.syncthreads()` 放在可能导致部分线程跳过的 `if i < size:` 分支内，否则未进入分支的线程永远不到达屏障，直接触发 **GPU 死锁**！正确写法是先按守卫向 SRAM 写真实值或 `0.0` 填充，统一出分支后再同步 |
| **Stage 4：片上树形归约与分块 GEMM** | Puzzle 12 (`prefix_sum`) → Puzzle 13 (`axis_sum`) → Puzzle 14 (`matmul`) | Puzzle 14 将 $A, B$ 切为 `TPB × TPB` 共享瓦片，沿 $K$ 维步进 `for k in range(0, size, TPB):` 累加到局部寄存器 `acc` | 朴素 GEMM 每算 1 个输出元素读 $2K$ 次全局内存；分块后每个元素被同 Block 内 `TPB` 个线程复用，**全局内存流量直接下降 `TPB` 倍**——这正是下一章 Roofline 算术强度爬坡的物理根源 |

**关键工程取舍剖析（`srush/gpu-puzzles` vs 生产 CUDA）**：
- `gpu-puzzles` 为了可视化教学，把单线程处理粒度定为 1 个标量元素且默认使用 `TPB = 3` 或 `8`；在真实 NVIDIA GPU 上，单 Block 至少应取 32 的倍数（常见 128/256），且生产 GEMM 会进一步做 **Thread-level Register Tiling**（每线程算 $8\times 8$ 输出子块）与 **`float4` 128-bit 向量化加载**，把 Shared Memory 读取压力也压缩 $8\times$。
- 在 Puzzle 11（1D 卷积 Halo 边界）和 Puzzle 14（边界非整除矩阵）中，故意让 `shared[local_i, local_j] = 0` 的零填充策略避免了内层累加循环中反复判断 `if`，以极小的搬运分支换取计算内循环零发散——这一技巧在 Triton 的 `tl.load(..., mask=mask, other=0.0)` 中被直接标准化。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点聚焦硬件底层物理模型（无独立顶会论文条目，论文精读从下一章 Roofline 原论文起步），工程落地重点在于建立可复现的**硬件标定与 Profiling 规范**：

1. **`GPU MODE` + Nsight Compute (`ncu`) 核心诊断四指标**：排查任何自定义算子时，先看四组硬件计数器而非猜代码：
   - **SOL Compute% vs Memory%（Speed of Light）**：哪个超过 70%–80% 就说明逼近哪条物理墙；两者都低于 40% 则属于 Latency-bound / Launch-bound 病态区间；
   - **Warp Stall Reasons**：`Long Scoreboard` 占比高说明卡在 HBM/L2 访存延迟（需提 Occupancy/ILP 或预取），`Short Scoreboard` 说明卡在 Shared Memory/特殊函数，`Barrier` 说明 `__syncthreads()` 负载不均，`Math Pipe Throttle` 才是理想的计算饱和；
   - **L1/TEX Global Load Sector 效率**：`Bytes Requested / Bytes Transferred` 理想为 100%，若跌至 12.5%–25% 即确认发生严重非合并访存；
   - **Shared Bank Conflicts**：`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`，矩阵转置和 GEMM 优化后必须压到接近 0。
2. **经典教材与刷题基准闭环**：配合 *PMPP* 第 4 版 Ch. 1–6 补齐硬件细节，并在 [`LeetGPU`](https://leetgpu.com) 上用真实云端 GPU 完成 Vector Add、Matrix Transpose（用 `tile[32][33]` 消除 32 路 Bank Conflict）与 Parallel Reduction 三道基准题，核验自己的有效带宽是否达到设备理论值的 80%+。
3. **跨阶段知识衔接**：
   - **向上承接**：对照阶段 0 的 [cpp-memory-cache](/notes/00-foundations/cpp-memory-cache/)，体会 CPU（64B Cache Line + 深大 L1/L2/L3 + 乱序执行）与 GPU（128B 合并事务 + 极简浅 SRAM + 海量 Warp 零开销切换）两种截然相反的存储哲学；
   - **同阶递进**：带着本节标定出的 $\pi_{\text{peak}}$ 与 $\beta_{\text{mem}}$ 直接进入 [roofline-arithmetic](/notes/03-ai-infra-basics/roofline-arithmetic/) 推导算术强度拐点 $\text{AI}^*$，并在 [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/) 中看编译器如何接管合并访存与 Bank Swizzling；
   - **高阶实战**：阶段 4 的 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) 将把 Puzzle 14 的玩具级 Tiled MatMul 一步步手搓到双缓冲、寄存器分块与 Tensor Core MMA 逼近 cuBLAS 90%+。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | `jax-ml/scaling-book` | GPU SM / Tensor Core / HBM / SRAM / NVLink 多代规格与算力/带宽剪刀差 | [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book) |
| 开源书 | `bojieli/ai-infra-book` | 第一性原理硬件定量账本与卡内/卡间带宽比例分析 | [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| 公开课 | Stanford CS336 (Lecture 5) | SIMT 32 线程 Warp、Occupancy 权衡、128B 合并访存与 32-Bank 冲突模型 | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) · [中文笔记](https://github.com/QihongRuan/stanford-cs336-notes) |
| 公开课 | GPU MODE (Lectures 1 & 3) | Nsight Compute (`ncu`) SOL / Warp Stall 计数器解读与真机微基准避坑 | [gpu-mode/lectures](https://github.com/gpu-mode/lectures) |
| 标杆源码 | `srush/gpu-puzzles` | `GPU_puzzlers.py` Puzzles 1–14：线程映射、越界守卫、SRAM 同步与分块 GEMM | [srush/gpu-puzzles](https://github.com/srush/gpu-puzzles) |
| 教材与评测 | *PMPP* 4th Ed. & LeetGPU | Ch. 1–6 系统硬件理论与在线真卡 Transpose/Reduction 带宽实战 | [leetgpu.com](https://leetgpu.com) |

## 5. 知识掌握清单
- [ ] 能脱口而出 CPU（低延迟）与 GPU（高吞吐、零开销 Warp 切换）在晶体管预算上的本质差异
- [ ] 牢记 `Grid → Thread Block (CTA) → Warp (32 Threads) → Thread` 到 GPU / SM / Warp Scheduler / Tensor Core 的硬件映射
- [ ] 熟知 RTX 4090、A100、H100 的 SM 数量、显存带宽、BF16 稠密算力与片上 SRAM 容量量级
- [ ] 能用 Little's Law 推算打满 HBM 带宽所需的在途字节数，并理解 Occupancy 的三项资源约束
- [ ] 讲清楚 128B 合并访存（Coalescing）与 32-Bank Shared Memory 冲突的物理机制及 Padding 解法
- [ ] 理解 SIMT 分支发散（Warp Divergence）为何使吞吐减半以及 Warp 对齐分支的规避策略
- [ ] 能独立使用 `torch.cuda.Event`（含 Warmup 与 `synchronize`）无偏差地测量 GPU 真实带宽与 TFLOPS

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 补全 SM Occupancy、128B 合并访存与分块流量模型，再运行 `python scripts/run-labs.py --node gpu-architecture`（`--mode bugs` 可演练寄存器断崖与跨步访存故障）。

### Lab 1：绘制本机 GPU 硬件档案与实测带宽/算力达标率
1. 在 `./labs/gpu_microbench.py` 运行第 3 节代码，并执行 `nvidia-smi -q -d CLOCK,MEMORY,POWER` 记录当前 Boost 频率与功耗墙。
2. 查阅官方白皮书填好本机理论显存带宽与 BF16/FP16 稠密 TFLOPS，计算 **实测/理论达成率**。
3. **预期参考范围**：
   - 大张量 `copy_` 有效显存带宽通常可达理论峰值的 **78%–90%**（例如 RTX 4090 实测约 820–900 GB/s，A100 实测约 1650–1800 GB/s）。
   - 8192³ BF16 GEMM 通常可达理论稠密峰值的 **75%–92%**（例如 RTX 4090 实测约 135–155 TFLOPS，注意不是 330 TFLOPS）。
4. **常见坑点**：
   - 张量太小（如 < 64 MiB）会全部命中 40–72 MiB 的 L2 Cache，导致你测出虚高的 3,000+ GB/s“伪显存带宽”！
   - 忘记 `torch.cuda.synchronize()` 或直接用 `time.time()` 测异步 CUDA Launch，会只测到几微秒的 CPU 派发时间。

### Lab 2：扫描张量尺寸探测 L2 Cache 边界与功耗降频
1. 修改 `gpu_microbench.py`，让 `y.copy_(x)` 的单张量大小从 `1 MiB` 按 2 倍递增扫到 `512 MiB`，打印每个尺寸的有效带宽（GB/s），用 `matplotlib` 画出 `Tensor Size vs Effective Bandwidth` 阶梯曲线。
2. **预期现象**：当 `2 * Tensor Size` 小于本机 L2 Cache 容量时，有效带宽会出现一个明显的高原平台（2–5× HBM 带宽）；跨过 L2 容量阈值后骤降至 HBM/GDDR 真实带宽。
3. 将结果图表和结论记录在 `./labs/gpu_profile_report.md` 中，作为后续 Roofline 章节的基准标定数据。

## 7. 过关自检题（含折叠参考要点）

1. **GPU 几乎没有复杂分支预测器，它是如何隐藏高达 400–600 周期的 HBM 访存延迟的？请结合 Little's Law 给出数量级估算。**

<details><summary>参考思路与定量要点</summary>

GPU 依靠 **SM 上驻留海量 Warp 的零开销上下文切换（Hardware Multithreading）** 与 **单线程指令级并行（ILP）** 隐藏延迟：所有活跃 Warp 的上下文始终保存在 SM 庞大的 256 KB 物理寄存器堆中，切换只需改变 Warp Scheduler 的指针（0 周期开销）。当 Warp A 发出 HBM Load 停顿时，调度器在下一周期无缝发射 Warp B/C/D 的指令。

按 Little's Law 估算（以 A100 为例：$\beta \approx 2\;\text{TB/s}$，$L \approx 400\;\text{ns}$）：全卡需维持 $2\times 10^{12} \times 4\times 10^{-7} = 800\;\text{KB}$ 在途字节，平均每 SM 约 $7.4\;\text{KB}$（约 58 条 128B 合并访存事务）。因此需要足够活跃 Warp 叠加向量化访存（如 `float4` 16B Load）才能把 HBM 通道喂饱。

</details>

2. **假设某 CUDA Kernel 每个 Block 有 256 个线程，每个线程占用 96 个 32-bit 寄存器、每个 Block 使用 32 KB Shared Memory。在 A100（每 SM 65,536 寄存器、164 KB Shared Memory、上限 64 Warps / 32 Blocks）上，它的理论最大 Occupancy 是多少？瓶颈在哪个资源？**

<details><summary>参考思路与定量要点</summary>

每个 Block 占 $256 / 32 = 8$ 个 Warps，按三项资源分别求单个 SM 可容纳的 Block 数：
- **寄存器上限**：每 Block 需 $256 \times 96 = 24,576$ 个寄存器 $\Rightarrow \lfloor 65,536 / 24,576 \rfloor = 2$ Blocks（16 Warps）。
- **Shared Memory 上限**：$\lfloor 164 / 32 \rfloor = 5$ Blocks（40 Warps）。
- **Warp 数量上限**：$\lfloor 64 / 8 \rfloor = 8$ Blocks。

取最小值 $N_{\text{blocks/SM}} = 2$，共 $2 \times 8 = 16$ 个活跃 Warps，因此理论最大 **Occupancy = 16 / 64 = 25%**，瓶颈在**寄存器用量过大（Register Pressure）**。实际工程中可用 `__launch_bounds__` 或降低局部变量来缓解，但注意过度限制寄存器会引发 Register Spilling（溢出到本地/全局内存），反而大幅降速。

</details>

3. **同一个 Warp 内 32 个线程执行 `if (tid % 2 == 0) f(); else g();` 与执行 `if (tid < 16) f(); else g();` 都会发生分支发散吗？为什么？如何改写才能完全消除？**

<details><summary>参考思路与定量要点</summary>

**两者都会发生完全等价的 2 路分支发散！** 因为硬件调度粒度是整个 32 线程的 Warp，只要同一个 Warp 内部同时存在走 `if` 和走 `else` 的线程，SM 就必须串行执行两个分支路径（先屏蔽另一半线程执行 `f()`，再切换执行 `g()`），使该段代码的执行时间变为 $T(f) + T(g)$。

只有当分支条件对**同一 Warp 内全部 32 个线程取值一致**时——例如 `if ((tid / 32) % 2 == 0)`（按 Warp ID 分支）——才会零发散，不同 Warp 可以各自独立执行不同路径。

</details>

4. **为什么在 RTX 4090 上用 PyTorch 跑大尺寸 BF16 矩阵乘，实测最高只有 ~150 TFLOPS，远低于很多表格写的 330 TFLOPS？**

<details><summary>参考思路与定量要点</summary>

这是 Ada Lovelace 消费级芯片（AD102）的**硬件累加精度限速策略**：RTX 4090 的 BF16/FP16 Tensor Core 在使用 **FP16 累加器**时理论稠密算力为 330.3 TFLOPS，但在使用 **FP32 累加器**（为防止大矩阵乘加溢出与精度退化，PyTorch/cuBLAS 的 BF16/FP16 默认路径均为 FP32 累加）时被硬件砍半至 **165.2 TFLOPS**。因此 150 TFLOPS 已经达到 165.2 TFLOPS 硬件上限的 **~91%**，属于极高利用率，而非代码写差了。（对比数据中心卡 A100/H100，其 FP16/BF16 Tensor Core 在 FP32 累加下全速运行，无此砍半限制。）

</details>
