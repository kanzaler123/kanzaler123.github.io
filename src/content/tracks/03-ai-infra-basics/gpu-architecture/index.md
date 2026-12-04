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

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1**：“CUDA/Triton 算子优化的目标就是把 SM Occupancy（占用率）拉到 100%。” | **Occupancy 只是隐藏延迟的手段，而非目的！** 每个 SM 仅有 4 个 Warp Scheduler，只要常驻 25%–50% 的活跃 Warp 配合单线程指令级并行（ILP）就足以掩盖 HBM/SRAM 延迟；盲目压低每线程寄存器去硬凑 100% Occupancy 会触发 **Register Spilling（溢出到本地/片外显存）**，性能瞬间腰斩！ | 强行加 `--maxrregcount=32` 或缩小 Tile 后，Occupancy 从 37.5% 涨到 100%，但 GEMM/FlashAttention 实测 TFLOPS 反跌 45%！ |
| **误区 2**：“在 PyTorch 里测 GPU 算子带宽，直接给 8 MiB 张量跑 `y.copy_(x)` 并用 `time.perf_counter()` 计时就行。” | 两大测量致命失真：① 不加 `torch.cuda.synchronize()` 测到的只是 ~15 µs 的 CPU Kernel 入队时间（算出几万 GB/s 假数据）；② 8 MiB × 2 = 16 MiB 完全装得进 RTX 4090 的 72 MiB L2 Cache（或 H100 的 50 MiB L2），测出来的是 **L2 伪带宽**而非真实 HBM/GDDR 带宽！ | 拿虚假的 3,200 GB/s 带宽做 Roofline 标定，导致后续整套推理系统容量估算与瓶颈归因全部跑偏。 |
| **误区 3**：“RTX 4090 官方标注 Tensor Core 330 TFLOPS（甚至 660 TFLOPS 稀疏），我的 PyTorch BF16 GEMM 才跑 150 TFLOPS 说明代码没调优。” | 660 TFLOPS 是 2:4 结构化稀疏宣传口径，330 TFLOPS 是 **FP16 累加器**峰值；消费级 Ada 芯片（AD102）在工业界默认高精度 **BF16/FP16 + FP32 累加**路径下，硬件峰值被锁死在 **165.2 TFLOPS**！实测 150 TFLOPS 已经吃满物理上限的 **90.8%**！ | 对着已经逼近物理极限的 cuBLAS GEMM 浪费整周时间瞎折腾，而真正该优化的是上游的 Memory-bound 算子和 Launch 气泡。 |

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

---

### 2.5 全过程硬件数值推演（Worked Numerical Walkthrough：Occupancy 木桶 × 32-Bank 冲突消除 × 128B 合并事务）

#### 推演 1：H100 SXM5 单 SM 资源木桶与 Occupancy 精确手算
H100 单 SM 物理配额：`Max Warps = 64`（2,048 线程）、`Max Blocks = 32`、`Register File = 65,536 × 32-bit`（按 Warp 256 寄存器粒度分配）、`Max Configurable SRAM = 228 KiB`。对比两个真实内核配置：

| Kernel 配置 | Block 线程数 (`Warps`) | 每线程寄存器 | 每 Block SRAM | 寄存器上限 Block | SRAM 上限 Block | Warp 上限 Block | 最终 `Blocks/SM` | 理论 Occupancy | 工程点评 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A: 标准 VectorAdd / Norm** | `256` (`8`) | `32` | `0 KiB` | $\lfloor 65536/8192 \rfloor = 8$ | `32` | $\lfloor 64/8 \rfloor = 8$ | **`8`** (`64 Warps`) | **100.0%** | 需极高活跃 Warp 隐藏 HBM 延迟 |
| **B: CUTLASS / FA3 重型 Tile** | `256` (`8`) | `168` | `96 KiB` | $\lfloor 65536/(256 \times 168) \rfloor = 1$ | $\lfloor 228/96 \rfloor = 2$ | `8` | **`1`** (`8 Warps` -> 调 `128` 线程可放 `2` Blocks) | **12.5%–25.0%** | 靠大 Tile 数据复用 + WGMMA/TMA 异步隐藏，实测 **>90% SOL**！ |

> **寄存器粒度陷阱**：硬件寄存器并非按单线程精细切分，而是按 **Warp（32 线程）且向上取整到 256 的倍数**分配！若某 Kernel 每线程用 65 个寄存器（只多 1 个！），单 Warp 占用从 `32 × 64 = 2048` 跳涨至 `2304`，导致单 SM 驻留 Warp 数瞬间跨崖下跌！

#### 推演 2：Shared Memory 32-Bank Conflict 地址推导与 `+1` Padding / XOR Swizzle 消除
设 `float tile[32][32]` 存放在连续 Shared Memory 中，每个 `float` 占 4 字节，Bank 编号为 $\text{bank}(r, c) = (r \cdot 32 + c) \bmod 32$：
- **按行读取**（固定 $r=0$，$c = \text{tid} \in [0, 31]$）：$\text{bank}(0, c) = c \bmod 32 = \{0, 1, \dots, 31\}$ $\implies$ **32 个线程命中 32 个不同 Bank，0 冲突，1 周期完成！**
- **按列读取（矩阵转置 / GEMM B 瓦片）**（固定 $c=0$，$r = \text{tid} \in [0, 31]$）：$\text{bank}(r, 0) = (32r) \bmod 32 = \mathbf{0}$ $\implies$ **全部 32 个线程撞死在 Bank 0，爆发最坏 32-Way Bank Conflict，延迟暴涨 32×！**
- **解法 A（`+1` Padding：`float tile[32][33]`）**：

  $$
  \text{bank}(r, c) = (32r + r + c) \bmod 32 = (r + c) \bmod 32
  $$

  当固定 $c=0$、$r \in [0, 31]$ 时，Bank 变为 $\{0, 1, \dots, 31\}$ —— **32-Way 冲突直接归零**，仅多耗 `3.1%` SRAM！
- **解法 B（零额外空间的 XOR Swizzle — CUTLASS / FlashAttention 标配）**：
  写/读时把列索引映射为 $c' = c \oplus r$（按位异或），物理数组仍保持严格 2 的幂 `tile[32][32]`（利于 Tensor Core `ldmatrix` 16B 对齐！）：
  - 行访问（$r=5, c \in [0,31]$）：$c \oplus 5$ 仍是 $[0, 31]$ 的双射置换 → **0 冲突**；
  - 列访问（$c=0, r \in [0,31]$）：$0 \oplus r = r$ → **Bank $\{0..31\}$，0 冲突且 0 字节 Padding 浪费！**

#### 推演 3：128B Sector 合并访存与 400 ns 延迟隐藏账本
在 H100（$\beta = 3.35\text{ TB/s}, L \approx 450\text{ ns}, 132\text{ SM}$）上打满 HBM 带宽所需的全卡在途访存字节数为：

$$
\text{Bytes in Flight} = 3.35 \times 10^{12} \times 4.5 \times 10^{-7} = \mathbf{1.507\text{ MB}} \implies \frac{1507\text{ KB}}{132\text{ SM}} = \mathbf{11.4\text{ KB/SM}}
$$

每个 Warp 发起 1 条 128B（`float4` 向量化可达 512B！）合并访存事务，单 SM 只需约 **23–90 个并发在途事务**即可喂饱 HBM3 通道——这就是为何高带宽算子必须优先用 `float4`（16B/thread）向量化加载。

---

### 2.6 GPU 微架构性能诊断决策树与硬件计数器矩阵

```mermaid
flowchart TD
    Start["运行 Nsight Compute (ncu) 体检目标 CUDA/Triton 算子"] --> SOL{"查看 SOL Compute% 与 SOL Memory%？"}
    SOL -->|"Memory% >= 75%"| Mem["已撞 HBM 带宽墙：优化方向是减少总搬运量（Kernel Fusion / 量化 / SRAM Tiling）"]
    SOL -->|"Compute% >= 75%"| Comp["已撞算力屋顶：优化方向是切更低精度（FP8/FP4 Tensor Core）或算法降 FLOPs"]
    SOL -->|"两者均 < 50%（病态低效区！）"| Stall{"检查 Warp Stall Top-1 原因与访存效率？"}
    Stall -->|"Global Sector 效率 < 50%"| FixCoal["非合并跨步访存：重排线程步长让相邻 tid 读连续 128B + 用 float4 向量化"]
    Stall -->|"Shared Bank Conflict 高"| FixBank["32-Bank 冲突：加 tile[32][33] Padding 或 XOR Swizzle (col ^ row)"]
    Stall -->|"Local Memory > 0 字节"| FixSpill["Register Spilling 寄存器溢出：缩小 Tile/展开度 或降低局部变量存活期"]
    Stall -->|"Stall Long Scoreboard 高且 Grid Blocks < SM 数"| FixOcc["延迟未隐藏或 Wave Quantization：拆分 Grid 铺满 SM（如 Split-K / Split-KV）+ 提 ILP"]
    Stall -->|"Kernel 单次 < 10us（Launch-bound）"| FixLaunch["CPU 派发气泡：上 CUDA Graph 或算子融合"]
```

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：微基准张量小于 72 MiB L2 Cache，在 RTX 4090 上测出“3,400 GB/s 假显存带宽”误导容量规划

- **① 事故现象与真实日志**：
  某团队在做单卡部署评估时，写了段 10 行 PyTorch 脚本对 `16 MiB` 张量循环拷贝 100 次测显存带宽，报告单卡带宽高达 `3,420 GB/s`（官方物理上限才 `1,008 GB/s`！），据此乐观承诺单卡 7B 模型能跑 `240 tok/s`，上线后实测只有 `58 tok/s`：
  ```text
  [BAD BENCH] tensor=16 MiB (R+W=32 MiB < 72 MiB L2!) -> 0.0098 ms -> Fake BW = 3,421 GB/s!
  [FIXED BENCH] tensor=512 MiB (R+W=1024 MiB >> L2!)   -> 1.158 ms  -> True GDDR6X BW = 884.3 GB/s (87.7% peak)
  ```
- **② 底层根因链**：RTX 4090 片上 L2 Cache 高达 72 MiB（H100 为 50 MiB）。重复迭代中 `16 MiB` 的输入输出全部常驻 L2，压根没走片外显存总线！
- **③ 一线诊断命令**：
  ```bash
  # 用 Nsight Compute 核验真实 DRAM 字节 vs L2 命中率（命中率 >90% 即未打穿 L2！）
  ncu --metrics dram__bytes.sum,lts__t_sector_hit_rate.pct python gpu_microbench.py
  ```
- **④ 生产修复与防回归 CI 门禁**：带宽微基准单张量必须严格 `>= 4 × L2_cache_size`（或像 `triton.testing.do_bench` 一样在每次迭代前分配 `256 MiB` 哑张量做 `zero_()` 冲刷 L2 Cache），并在标定报告中强制附带 `实测/理论 <= 95%` 合理性校验。

#### 事故 2：自定义算子局部变量过多引发 `Register Spilling`，`ncu` 抓出隐形本地显存写爆性能跌 3.8×

- **① 事故现象与真实日志**：
  工程师手写了一个融合算子，为了省 Shared Memory 把每线程局部数组开成了 `float tmp[64]` 并用动态下标索引 `tmp[k]`。代码顺利编译运行、Occupancy 看起来也不差，但实测有效带宽只有 `230 GB/s`（不到 A100 的 12%）：
  ```text
  [PTXAS -v] Used 255 registers, 256 bytes spill stores, 384 bytes spill loads!
  [NCU] l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum = 18,432,000 (MASSIVE LOCAL MEM TRAFFIC!)
  ```
- **② 底层根因链**：GPU 寄存器不支持运行期动态寻址（`tmp[k]` 当 `k` 非编译期常量时无法映射到寄存器编号），且 64+ 局部标量超出了单线程最大 255 个寄存器的硬上限；编译器被迫把整个数组溢出（Spill）到 **Local Memory**（物理上就在慢速 L1/L2/HBM 里！），每步内循环都在疯狂读写片外显存！
- **③ 一线诊断命令**：编译 CUDA 时加 `-Xptxas -v`（Triton 导出 `kernel.asm["ptx"]` 搜索 `.local` 指令），或用 `ncu --metrics l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` 秒杀定位。
- **④ 生产修复与防回归 CI 门禁**：给循环加 `#pragma unroll` 让下标成为编译期常量、缩小单线程累加寄存器尺寸或改用 Shared Memory，并在 CI 性能门禁中硬断言 `spill_stores == 0` 且 `spill_loads == 0`。

#### 事故 3：非对齐 Grid 遭遇 **Wave Quantization（尾波效应）**，把 Batch 从 132 涨到 133 耗时反而暴涨 1.85×

- **① 事故现象与真实日志**：
  在 132 个 SM 的 H100 上运行某自定义 1-CTA/SM 的重型 GEMM Kernel：`M` 对应 `132` 个 Tile 时耗时 `0.42 ms`；业务把输入微涨 1 行变成 `133` 个 Tile 时，耗时突然跳涨到 **`0.79 ms`（+88%！）**。
- **② 底层根因链**：单个 SM 一次最多常驻 1 个该 CTA，132 个 Tile 恰好在 **1 个 Wave** 内铺满 132 个 SM 并行算完；第 133 个 Tile 溢出形成**第 2 个 Wave**——此时 131 个 SM 彻底空转干等那 1 个 SM 跑完第 133 个 Tile，耗时几乎翻倍！
- **③ 生产修复与防回归 CI 门禁**：尽量将 `M, N` 或推理 CUDA Graph 桶尺寸对齐到 SM 数或 Tile 整数倍，对小 Tile 数大 $K$ 矩阵采用 **Split-K / Stream-K** 动态切分把计算均匀铺满全部 SM，消灭尾波空转！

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

#### 预期真机定量输出参考表（Expected Quantitative Output Across GPUs）

| 测试项 | RTX 4090 (24G, 1008 GB/s, 165.2 TF*) | A100 SXM4 (80G, 2039 GB/s, 312 TF) | H100 SXM5 (80G, 3350 GB/s, 989 TF) | 达标体检线 |
| :--- | :---: | :---: | :---: | :--- |
| **512 MiB `copy_` 实测带宽** | `840–910 GB/s` | `1,650–1,820 GB/s` | `2,750–3,020 GB/s` | 达到理论峰值 **80%–90%** |
| **8192×8192 连续行归约 vs 跨步列归约** | ~`820 GB/s` vs ~`120–260 GB/s` | ~`1,620 GB/s` vs ~`280–520 GB/s` | ~`2,680 GB/s` vs ~`450–850 GB/s` | 跨步访存显著掉速（非合并惩罚） |
| **8192³ BF16 GEMM 实测算力** | `138–155 TFLOPS` | `250–285 TFLOPS` | `780–890 TFLOPS` | 达到稠密理论峰值 **80%–92%** |

#### GPU 架构体检与算子开发 8 项核对清单
- [ ] 是否明确区分了本卡的 **Dense 稠密算力**、**FP32 累加限速（如 4090 165.2 TF）** 与 2:4 稀疏宣传值？
- [ ] 微基准测 HBM 带宽时是否确保单张量 `>= 4 × L2 Cache` 并使用 `torch.cuda.Event` + `synchronize()`？
- [ ] Global Load/Store 是否保证同 Warp 32 线程访问连续 128B 地址（合并访存）且尽可能使用 `float4` 向量化？
- [ ] Shared Memory 是否通过 `+1` Padding 或 XOR Swizzle 消除 32-Bank 冲突？
- [ ] `__syncthreads()` 是否绝对不写在存在部分线程跳过的条件分支内（防 GPU 永久死锁）？
- [ ] 核查 `-Xptxas -v` / `ncu` 确认 `Local Memory Spill == 0` 字节，无隐形寄存器溢出？
- [ ] 理解 Occupancy 与寄存器/SRAM 复用的权衡，不盲目追求 100% Occupancy 而牺牲 Tile 大小？
- [ ] Grid 启动维度是否留意 SM 数量整除对齐与 Wave Quantization，小 Batch 长 $K$ 时考虑 Split-K / Split-KV？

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
- [ ] **[L1]** 能脱口而出 CPU（低延迟）与 GPU（高吞吐、零开销 Warp 切换）在晶体管预算上的本质差异
- [ ] **[L1]** 牢记 `Grid → Thread Block (CTA) → Warp (32 Threads) → Thread` 到 GPU / SM / Warp Scheduler / Tensor Core 的硬件映射
- [ ] **[L1]** 熟知 RTX 4090、A100、H100 的 SM 数量、显存带宽、BF16/FP8 稠密算力、L2 与片上 SRAM 容量量级（含 4090 FP32 累加 165.2 TF 坑）
- [ ] **[L2]** 能用 Little's Law 推算打满 HBM 带宽所需的在途字节数（如 H100 ~1.5 MB / 11.4 KB per SM），并手算 Occupancy 的三项资源木桶
- [ ] **[L2]** 讲清楚 128B 合并访存（Coalescing）与 32-Bank Shared Memory 冲突的物理机制，以及 `tile[32][33]` Padding 与 XOR Swizzle (`col ^ row`) 两种解法
- [ ] **[L2]** 理解 SIMT 分支发散（Warp Divergence）为何使吞吐减半以及 Warp 对齐分支的规避策略
- [ ] **[L2]** 理解 `__syncthreads()` 放在部分线程分支内的死锁机理，以及 `Register Spilling` 落盘到 Local Memory 的性能灾难
- [ ] **[L3]** 能独立使用 `torch.cuda.Event`（含 Warmup、L2 击穿与 `synchronize`）无偏差地测量 GPU 真实带宽与 TFLOPS
- [ ] **[L3]** 掌握 Nsight Compute (`ncu`) 四大核心体检指标（SOL Compute/Memory%、Warp Stall、Global Sector 效率、Shared Bank Conflict）
- [ ] **[L3]** 理解 Wave Quantization（尾波效应）与 Split-K / Split-KV 对消除 SM 闲置的核心意义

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

### Stretch Challenges（底层硬件进阶挑战）
1. **Challenge 1 · 矩阵转置 32-Bank Conflict 消除真机验证**：在 LeetGPU 或本地 CUDA 写 3 个版本的 `4096×4096` 矩阵转置（Naive 非合并写 → Shared `tile[32][32]` 32-way 冲突 → Shared `tile[32][33]` / XOR Swizzle 零冲突），对比有效带宽从 ~150 GB/s 爬坡至理论值 85%+，并用 `ncu` 验证 Bank Conflict 计数器清零。
2. **Challenge 2 · Wave Quantization 阶梯锯齿曲线实测**：固定 `N=4096, K=4096`，将 BF16 GEMM 的 `M` 按 `128` 步长从 `128` 扫到 `4096`，记录每次 `TFLOPS` 并找出耗时发生明显台阶跳变的 SM 尾波位置。
3. **Challenge 3 · 通关 `srush/gpu-puzzles` Puzzles 1–14**：完成从 1D Map、越界 Guard、Shared Memory 同步到 Puzzle 14 分块 GEMM 的全部 14 关，并总结每关对应的硬件不变量。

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

5. **【L2 · SRAM 冲突消除】在 `float tile[32][32]` 中，按列读取 `tile[tid][col]` 会发生 32-way Shared Memory Bank Conflict。请解释为什么 `tile[32][33]`（+1 Padding）与 XOR Swizzle（`tile[r][c ^ r]`）都能把冲突降为 0，以及为什么现代 Tensor Core 算子（CUTLASS / FA3）更偏爱 XOR Swizzle？**

<details><summary>参考思路与定量要点</summary>

- **`+1` Padding 原理**：行步长从 32 变为 33 后，`bank(r, c) = (33r + c) % 32 = (r + c) % 32`，固定列 `c` 遍历 `r=0..31` 刚好落入 32 个互不相同的 Bank（0 冲突）。
- **XOR Swizzle 原理**：对固定 `r`，`c ^ r` 是 `[0, 31]` 的双射；对固定 `c`，`c ^ r` 也是 `[0, 31]` 的双射，因此行读与列读都 0 冲突。
- **为何 Tensor Core 偏爱 XOR Swizzle**：① 零额外 SRAM 浪费（当单 Block 吃紧 228 KB 时省下 3%–6% 极其珍贵）；② 严格保持 16-byte / 128-byte 地址对齐，完美兼容 Hopper TMA 异步张量拷贝和 `ldmatrix` 128-bit 向量指令，而 `+1` Padding 会破坏 16B 对齐导致无法直接走向量指令！

</details>

6. **【L2/L3 · 硬件排障审计】你在 `ncu` 报告里看到某个手写 CUDA 算子呈现：`SOL Compute = 18%`、`SOL Memory = 22%`、`Achieved Occupancy = 88%`、`Long Scoreboard Stall = 15%`、`Local Memory Stores = 412 MB`、`Global Load Sector Efficiency = 25%`。请 1 分钟内诊断出全部 2 个根因并给出修改优先级。**

<details><summary>参考思路与关键要点</summary>

1. **头号根因 — Register Spilling（`Local Memory Stores = 412 MB`）**：尽管 Occupancy 高达 88%，但大量局部数组被编译器溢写到了慢速 Local Memory（物理落盘 L1/L2/HBM），制造巨量额外隐形访存！**修复**：检查 `-Xptxas -v`、展开动态下标数组或移入 Shared Memory、允许合理增多寄存器并接受 Occupancy 降至 50%。
2. **二号根因 — 严重非合并全局访存（`Global Load Sector Efficiency = 25%`）**：每搬运 128B 只有 32B 是有效数据，白白浪费 75% 显存总线带宽！**修复**：调整线程 `threadIdx.x` 映射方向使其沿最内层连续维度访存，并使用 `float4` 向量化读写。

</details>

7. **【L3 · Staff 级 3 轮连环压测追问】假设你是 GPU 性能工程师，拿到一块全新的下一代加速器（标称 2,000 TFLOPS FP8 / 1,000 TFLOPS BF16、4.8 TB/s HBM3e、144 SM、每 SM 256 KB SRAM、64 MB L2），面试官连续三轮追问：**
   - **Turn 1**：上机第一天没有任何现成文档，你如何设计一套 30 分钟内跑完的硬件摸底微基准套件，精确标定出该卡的真实 HBM 带宽、L2 容量与带宽、BF16/FP8 算力以及 `NVLink` 双向带宽？
   - **Turn 2**：你的团队正在写一个自定义长上下文 Decode Attention 算子，发现在 `Batch=4, KV_Heads=8` 时 `ncu` 报告 `SOL Memory` 只有 `19%`，而同卡大 Tensor `copy_` 能跑到 `88%`——从 SM 调度架构解释为什么会这么慢，怎么改 Grid 设计瞬间翻倍？
   - **Turn 3**：如果把单卡 144 SM 扩展到 8 卡 NVLink（单向 900 GB/s）和 64 卡 InfiniBand（单向 50 GB/s），请对比卡内 HBM、NVLink 与 IB 的三级「算力/带宽比」，解释为什么这个剪刀差直接决定了 TP、PP、DP/EP 各自只能放在哪一层？

<details><summary>参考思路与 Staff 级三轮连环应答框架</summary>

- **Turn 1（30 分钟四项真机标定法）**：
  - ① **L2 容量与带宽阶梯扫频**：用 `y.copy_(x)` 从 `1 MiB` 倍增扫至 `1 GiB`（配 `cudaEvent` + 冲刷 L2），曲线从高位平台断崖跌落的拐点即为真实 L2 容量（~64 MB），`>= 512 MiB` 处的稳定值即真实 HBM3e 带宽（预期 ~4.1–4.3 TB/s）；
  - ② **稠密算力标定**：跑 `M=N=K=8192/16384` BF16 与 FP8 GEMM 剔除 Warmup 与降频，测真实稳定 TFLOPS（预期 ~82%–90% 标称值）；
  - ③ **核发射开销标定**：循环发射 10,000 个空 Kernel 测单次 CPU Launch 延迟（通常 5–15 µs）；
  - ④ **互联标定**：跑 `nccl-tests` `all_reduce_perf` 测机内 NVLink 有效总线带宽（`busbw`）与跨机 IB 带宽。
- **Turn 2（SM 利用率不足 + Split-KV 破局）**：
  - `Batch=4 × KV_Heads=8 = 32` 个 Thread Block，但全卡有 **144 个 SM**！这意味着整整 `112 / 144 = 77.8%` 的 SM 彻底空转在睡大觉，仅凭 32 个 SM 根本发不出足够并发在途字节去喂饱 4.8 TB/s HBM3e（由 Little's Law，全卡需要 >2 MB 在途字节）！
  - **解法**：沿历史 KV 序列长度维引入 **Split-KV / FlashDecoding**，把每条长序列劈成 `S_splits = 8` 段，Grid 瞬间膨胀到 `4 × 8 × 8 = 256` 个 Block 铺满全部 144 个 SM（最后加极轻量 Stage 2 LSE 合并），有效带宽立刻从 19% 飙升至 75%+！
- **Turn 3（三级算力/带宽剪刀差定死并行拓扑）**：
  - ① 卡内 HBM（BF16）：$1000 / 4.8 \approx \mathbf{208\text{ FLOPs/B}}$；
  - ② 机内 NVLink（单向 0.9 TB/s）：$1000 / 0.9 \approx \mathbf{1,111\text{ FLOPs/B}}$（带宽窄 5.3×）——每层需要两次高频 AllReduce 的 **Tensor Parallel（TP=8）** 只能被严格锁在机内 NVLink 域；
  - ③ 跨机 IB（单向 0.05 TB/s）：$1000 / 0.05 = \mathbf{20,000\text{ FLOPs/B}}$（比 HBM 窄 **96×**！）——跨机只能放通信算术强度极高的 **Pipeline Parallel（每 stage 仅传少量激活 P2P）**、**Data Parallel / FSDP（按整步梯度分摊通信）** 以及带节点限制路由的 **Expert Parallel**！

</details>
