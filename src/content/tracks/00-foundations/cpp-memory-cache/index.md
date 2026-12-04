---
id: cpp-memory-cache
title: C++ 内存布局与缓存
titleEn: C++ Memory & Cache
stage: 系统并发层
stageEn: Systems & Async
stageOrder: 1
order: 3
prereqs: []
crossPrereqs: [computer-bits-mem, cpu-gpu-mental]
status: todo
deliverable: 复现矩阵行/列遍历与分块 GEMM 基准实验，结合 64B Cache Line 量化解释性能差异
---

# C++ 内存布局与缓存

> **章节定位**：PyTorch/NumPy 帮我们隐藏了内存地址，但到了 AI Infra 核心战场——理解 `Stride`、写 Triton/CUDA 算子、做 Shared Memory Tiling 与 Global Memory Coalescing、优化 `llama.cpp`/`ggml` 端侧推理或排查双路服务器 MoE CPU Offload 带宽腰斩时，底层遵循的完全是同一套物理法则：**存储器层次结构、缓存行局部性与多核一致性协议**。本章用最小够用的 C++ 子集把这层窗户纸彻底捅破，为你建立从 CPU 64B Cache Line 直通 GPU 128B Warp Coalescing 的硬核第一性直觉。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 0.1 生活类比：大厨、料理台与地下室冰柜

想象你在厨房做菜（**CPU 算力极快**，每秒几十亿次切配），但大冰柜在楼下地下室（**主存 DRAM 很慢**，来回跑一趟要花 250 个节拍），你手边只有一块很小的料理台（**L1 缓存极快但很小**，只有 32–48 KB），而且电梯规定每次下楼必须**一整箱搬 16 颗土豆**上来（**64 字节缓存行 Cache Line** = 16 个 `float32`）：

- **按行读矩阵（顺手拿同一箱）**：你下楼搬一箱 16 颗土豆上来，顺着切完这 16 颗才再下一次楼——搬运次数缩减到 **1/16**！而且贴心的搬运工（**硬件预取器 Hardware Prefetcher**）看你按顺序一箱箱拿，会提前把下一箱放在厨房门口等你。
- **按列读矩阵（跨箱挑着拿）**：第 1 箱只切 1 颗就扔掉，再跑下楼搬第 100 箱切 1 颗……**93.75% 的搬运全是白干**，大厨 99% 的时间都耗在跑楼梯上。更糟的是，如果储物架编号正好撞上 2 的幂次规律，你每次拿的新箱子还会精准把刚搬上来的箱子踢回地下室！
- **分块计算（Tiling / Cache Blocking）**：既然料理台放不下整间冰柜，就把大矩阵切成刚好放进料理台的小方块，在手边反复复用算完再换下一块。
- **伪共享（False Sharing）**：两名大厨各切自己的胡萝卜和青椒，本该互不干扰；但如果他俩的食材恰好装在<strong>同一个土豆箱（同一条 64B Cache Line）</strong>里，厨房安全员（**MESI 缓存一致性协议**）规定同一时刻只许一人碰箱子，结果两位大厨不停抢箱子，双人做菜反倒比单人慢好几倍！

### 0.2 极简可跑玩具：10 秒算清“跑多少次地下室”

运行下面 16 行 Python 玩具，10 秒算出按行扫 vs 按列扫需要“跑多少次地下室”：

```python
LINE_FLOATS = 16  # 一条 64B Cache Line 一次搬 16 个 float32
rows, cols = 64, 64

def count_loads(order: str) -> int:
    last_line, misses = -1, 0
    coords = ((r, c) for r in range(rows) for c in range(cols)) if order == "row" \
        else ((r, c) for c in range(cols) for r in range(rows))
    for r, c in coords:
        flat_idx = r * cols + c           # 二维矩阵在内存里本质是一维长条
        cache_line = flat_idx // LINE_FLOATS
        if cache_line != last_line:       # 换了新箱子 -> 触发一次缓存未命中
            misses += 1
            last_line = cache_line
    return misses

print(f"按行扫描 Miss: {count_loads('row'):4d} 次 | 按列扫描 Miss: {count_loads('col'):4d} 次")
```

你会看到：`按行扫描 Miss: 256 次 | 按列扫描 Miss: 4096 次`——完全相同的 4096 个数字，仅仅改变了外层和内层循环顺序，缓存行切换次数立刻暴涨 **16 倍**！

### 0.3 进入本节前记住这 3 个词

1. **缓存行（64B Cache Line）**：CPU 每次从内存搬数据的最小打包单位（16 个 `float32` 或 32 个 `bf16`），顺着读才能吃满带宽，跨着写还会引发多核伪共享。
2. **步长（Stride）**：二维/多维张量压扁成一维内存时，每一维跳一格要跨过多少元素；末尾维步长为 `1` 才是连续内存，才能触发硬件预取与 SIMD 向量加载。
3. **分块（Tiling / Blocking）**：把大矩阵切成能塞进高速缓存的小块反复算，让一次慢速搬运支撑 $B$ 倍计算量（CPU L1/L2 缓存与 GPU Shared Memory 通用铁律）。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 认知误区（Myth） | 工程真相（Reality） | 真实性能 / 事故后果 |
| :--- | :--- | :--- |
| **误区 1**：“算法复杂度都是 $O(N^3)$，循环顺序只是代码风格，开 `-O3` 编译器会自动帮我优化成一样快。” | C/C++ 必须严格遵守 **IEEE-754 浮点加法非结合律**与**指针别名安全（Pointer Aliasing）**。未显式给 `-ffast-math` 与 `__restrict__` 时，编译器不敢随意交换含累加的嵌套循环，更无法自动生成面向本机 L1/L2 容量定制的 Packing + 分块微核。 | 同样开 `-O3 -march=native`，1024×1024 GEMM 的 `i-j-k` 仍只有 `~1.5 GFLOPS`，而手改 `i-k-j` + Tiling 可达 `30–50+ GFLOPS`——**20×–30× 的真实悬崖**。 |
| **误区 2**：“多线程各自读写自己独立的数组元素、不加任何互斥锁，吞吐就一定随核数线性扩展。” | 硬件维护缓存一致性（MESI 协议）的最小单位是 **64 字节缓存行**，不是 8 字节 `int64`！只要两个线程高频写的独立变量落入同一条 64B Cache Line，核间互联总线就会疯狂发送 `Read For Ownership (RFO)` 失效消息。 | 8 核并行累加紧邻计数器时，总吞吐不仅没有变快，反而**倒退到单核的 1/5–1/10**，CPU 利用率 800% 却全烧在缓存行乒乓上。 |
| **误区 3**：“矩阵尺寸取 2 的幂次（如 `4096 × 4096`）最规整、最对齐，性能一定比 `4099 × 4099` 更好。” | L1d 缓存采用 **组相联（Set-Associative）+ VIPT** 硬件索引，32 KB 8 路缓存每路恰好 `4 KB`（$2^{12}$ 字节）。宽度 4096 的 `float32` 矩阵行跨度为 `16 KB`（4 KB 的整数倍），按列访问时所有行精准撞进**同一个 Cache Set**，瞬间触发毁灭性 Conflict Miss！ | 按列扫描或未优化转置 `4096 × 4096` 时，耗时往往比更大的 `4099 × 4099` **反慢 3×–8×**；在 GPU Shared Memory 上同样会撞出 32-Way Bank Conflict。 |

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

### 1.1 存储墙（Memory Wall）与跨两个数量级的硬件断层

近三十年来，处理器的浮点算力以每年 ~50%–60% 的速率狂飙（多核 + AVX-512 / Tensor Core），而主存（DRAM）的随机访问延迟每年只改善不到 ~7%——这就是体系结构史上著名的 **存储墙（Memory Wall, Wulf & McKee 1995）**。

以一台现代双路 AI 推理/训练宿主服务器（如 AMD EPYC Genoa / Intel Xeon Sapphire Rapids，主频 `~3.0 GHz`，单周期 `~0.33 ns`）为例，从寄存器一路向下走到远端 NUMA 内存乃至 GPU 显存，容量、延迟与带宽存在跨越 **两个多数量级** 的断层：

| 存储层级 | 典型容量（每核 / 每路） | 访问延迟（周期 / 时间） | 实测带宽量级 | 最小传输粒度 | AI Infra 典型对应物 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **向量寄存器（YMM/ZMM）** | `512 B – 2 KB` / 核 | `1 cycle` (`~0.3 ns`) | `~1–2 TB/s` / 核 | `32 B / 64 B` 向量 | CUDA Thread Registers |
| **L1d Cache（每核私有）** | `32 KB – 48 KB` / 核 | `4–5 cycles` (`~1.2 ns`) | `~250–400 GB/s` / 核 | `64 B` Cache Line | GPU SM Shared Memory / L1 |
| **L2 Cache（每核私有）** | `512 KB – 2 MB` / 核 | `12–16 cycles` (`~4 ns`) | `~100–200 GB/s` / 核 | `64 B` Cache Line | GPU L2 Cache (40–96 MB) |
| **L3 LLC（多核共享）** | `32 MB – 384 MB` / 路 | `40–60 cycles` (`~15–20 ns`) | `~400–800 GB/s` / 路 | `64 B` Cache Line | 多 SM 共享大缓存 / 互联片上 SRAM |
| **本地主存（Local DRAM）** | `256 GB – 2 TB` / 路 | `240–300 cycles` (`~80–100 ns`) | `~200–400 GB/s` / 路 (8–12ch DDR5) | `64 B` Burst | GPU HBM3e (`~3.35–8 TB/s`) |
| **远端主存（Remote NUMA）** | 跨 Socket UPI/xGMI | `420–550 cycles` (`~140–180 ns`) | `~60–120 GB/s`（跨路瓶颈） | `64 B` + 互联帧 | 跨卡 PCIe / 慢链路访存 |

> **关键算术直觉（Compute-to-Memory Ratio）**：一台支持 AVX-512 的单核 CPU 在 3 GHz 下每周期可执行 2 条 512-bit FMA（$2 \times 16 \times 2 = 64$ FLOPs/cycle），单核峰值算力高达 **`192 GFLOPS`**。但一次 L3 Miss 回退到 DRAM 的延迟（`~90 ns`）期间，该核原本可以执行 **`17,000+` 次浮点运算**！哪怕单核独占 `50 GB/s` DRAM 带宽，每秒最多也只能搬来 `12.5 G` 个 `float32`，即每搬 1 个 `float32` 必须至少复用 **15.4 次乘加计算**（算术强度 $\text{AI} \ge 3.84\text{ FLOPs/Byte}$），否则 ALU 90% 的时间都在空转等数据！

### 1.2 AI Infra 一线工程的四大真实痛点

1. **同一套数学，10×–50× 的真实速度差**：同样计算 $1024 \times 1024$ 的矩阵乘法（$2.15 \times 10^9$ 次浮点运算），把三重循环从 `i-j-k` 改为 `i-k-j` 再加上分块（Tiling）与寄存器微核，单核性能就能从 `~1.5 GFLOPS` 飙升到 `~30–60+ GFLOPS`。算法复杂度全是 $O(N^3)$，差距 100% 来自 Cache 命中率与向量化。
2. **非连续访存浪费 93.75% 内存带宽**：CPU 与主存交换数据的最小单位是 **64 Byte Cache Line**（16 个 `float32`）。按列遍历大矩阵、或在 PyTorch DataLoader / 预处理中对非连续 Tensor 做逐元素拷贝时，每次搬来 64 字节只用 4 字节，剩余 60 字节还没碰到就被挤出缓存。
3. **多线程反而更慢（False Sharing + NUMA 跨槽）**：在多核数据加载器、Token 采样器、KV-Cache 块表统计器中，紧邻的每线程计数器会因 MESI 伪共享触发 5×–10× 吞吐崩塌；而在双路服务器上跑 DeepSeek/Mixtral 的 **CPU MoE Offload** 或 **`llama.cpp` 端侧/混合推理**时，不注意 NUMA First-Touch 策略会让远端 Socket 跨 UPI/xGMI 抢带宽，推理速度直接腰斩！
4. **CPU 缓存直觉直接决定 GPU 算子上限**：后续进入 GPU 写 CUDA/Triton 算子时，几乎所有性能优化手法（合并访存、Shared Memory Tiling、寄存器分块、Bank Conflict 规避）都是本章 CPU 物理法则的 1:1 映射——在 CPU 上练透的字节级直觉，到 GPU 上可直接零阻力复用。

```mermaid
flowchart TD
    CORE["CPU Core (Scalar ALU + AVX2/AVX-512 FMA Units)"]
    REG["Vector Registers (16x YMM 256b / 32x ZMM 512b, ~0.3 ns)"]
    L1["L1d Cache (32-48 KB, 8-12 way VIPT, ~1.2 ns, 4-5 cyc)"]
    L2["L2 Private Cache (512 KB-2 MB, ~4 ns, 14 cyc)"]
    L3["L3 Shared LLC (32-384 MB, Ring/Mesh + MESI Directory, ~18 ns)"]
    LOCAL["Local NUMA DRAM (DDR5 8-12ch, ~90 ns, ~300 GB/s)"]
    REMOTE["Remote Socket DRAM via UPI/xGMI (~160 ns, ~50% BW penalty)"]

    CORE <-->|"FMA 32-64 FLOPs/cycle"| REG
    REG <-->|"Aligned 32B/64B Vector Load/Store"| L1
    L1 <-->|"64B Cache Line (16x fp32) + HW Prefetcher"| L2
    L2 <-->|"64B Cache Line + Coherency RFO/Inv"| L3
    L3 <-->|"Stride-1: 100% Utilized vs Stride-N: 6.25% Utilized"| LOCAL
    L3 <-.->|"Cross-Socket Miss (Bad First-Touch)"| REMOTE
```

---

## 2. 核心原理深挖

### 2.1 C++ 最小够用内存模型：连续布局、对齐、AoS vs SoA 与 RAII

读懂 PyTorch C++（ATen / c10）、`ggml` 与 CUDA 代码不需要啃完 C++20 全家桶，但必须建立精确到**每一个字节地址**的底层模型：

#### 1. 栈（Stack）vs 堆（Heap）与 64B 对齐分配
- **栈（Stack）**：函数局部变量分配在线程栈上，仅靠单条 `sub rsp, N` 指令移动栈指针，分配/释放零开销、天然位于 L1d 热区，但容量受限（Linux 默认 `8 MB`、`ulimit -s` 可查，Windows 默认 `1 MB`），切忌在栈上声明 `float buf[4096][4096]`（64 MB 直接栈溢出 `SIGSEGV`）。
- **堆（Heap）与对齐分配**：大张量通过 `std::vector<float>`、`aligned_alloc(64, bytes)` 或 POSIX `posix_memalign` 分配在堆上，底层是一段虚拟地址严格连续的字节流。默认 `malloc` 仅保证 `16 B` 对齐，若希望张量首地址严格落在一个 **64B Cache Line 起点**（避免 AVX-512 一次 `64B` 加载横跨两条 Cache Line 引发 **Cache Line Split** 罚时），高性能推理引擎（如 `ggml`、`OneDNN`、`c10::alloc_cpu`）一律按 `64 B` 对齐分配。

#### 2. 值传递 vs 指针传递与 `__restrict__` 消除别名障碍
对 `std::vector<float>` 做值传递会触发整块堆内存深拷贝（`O(N)` 分配 + 带宽浪费）；高性能算子一律传递 `const T&` 或裸指针 `const float* __restrict__`。
为什么 `__restrict__` 如此致命？看下面极简循环：

```cpp
void scale_add(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; ++i) {
        c[i] = a[0] * b[i]; // 若编译器怀疑 c 指向了 a[0] 的地址，每次循环都必须重新从内存 load a[0]！
    }
}
```

在没有 `__restrict__` 时，C/C++ 标准要求编译器保守假设 `c` 可能与 `a` 重叠（**Pointer Aliasing**），因此不敢把 `a[0]` 提升到循环外寄存器，也必须生成昂贵的运行时重叠检测分支才敢向量化。加上 `const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c`，即向编译器签下契约：**三段内存绝不重叠**，编译器立刻放手做寄存器提升（LICM）和无分支 AVX2/AVX-512 向量化！

#### 3. 结构体对齐（Alignment）、填充（Padding）与 AoS vs SoA 布局

CPU 访问自然对齐地址（如 8 字节 `double` 位于 8 的整数倍地址）才能单次事务完成。编译器遵守两条硬规则：① 每个成员的偏移量必须是其自身对齐值（通常等于 `sizeof(T)`）的整数倍；② 结构体总 `sizeof` 必须是其**最大成员对齐值**的整数倍。

```cpp
struct BadLayout  { char a; double b; char c; };
// 内存排布: [a:1B][pad:7B][b:8B][c:1B][pad:7B] -> sizeof = 24 Bytes (浪费 14B = 58.3%!)

struct GoodLayout { double b; char a; char c; };
// 内存排布: [b:8B][a:1B][c:1B][pad:6B]         -> sizeof = 16 Bytes (按字段大小降序排布省 33% 内存!)
```

更深一层，当你要处理百万个对象（如 KV-Cache Block 元数据、粒子坐标、稀疏特征 `(index, value, scale, timestamp)`），但热循环只扫描其中 1 个字段时，**AoS（Array of Structures）** 与 **SoA（Structure of Arrays）** 会拉开 **4×–8×** 的带宽鸿沟：

```text
[AoS: struct BlockMeta { int32_t block_id; float score; int64_t last_ts; char pad[48]; }; // 64B/item]
Memory: | id0 score0 ts0 pad | id1 score1 ts1 pad | id2 score2 ts2 pad | ...
         <---- 64B Line 0 ---> <---- 64B Line 1 --->
         只扫描 score 求 Top-K 时：每条 64B 缓存行仅用到 4B 的 score（利用率 6.25%，浪费 93.75% 带宽，且无法连续 SIMD 加载！）

[SoA: struct BlockMetaPool { float* scores; int32_t* block_ids; int64_t* last_ts; };]
scores: | s0 s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12 s13 s14 s15 | s16 ...
         <----------------- 64B Line 0 (16 个 score 紧密排列) ----------------->
         扫描 score 求 Top-K 时：每条 64B 缓存行 100% 利用，AVX-512 一条指令吞下 16 个 score 并发比较！
```

> **AI Infra 实战延伸（AoSoA）**：当算子需要**同时访问同一组权重和它的量化缩放因子**（例如 `ggml` 的 `Q4_0` 量化：每 32 个 4-bit 权重共用 1 个 FP16 `scale`），纯 SoA 需要维护两条流且容易丢失局部性，工程上常用折中布局 **AoSoA（Array of Structures of Arrays）**：每 32 个权重 + 1 个 scale 打包成一个 18 字节微结构，兼顾顺序流式加载与 SIMD 宽度。

#### 4. RAII（Resource Acquisition Is Initialization）
C++ 高性能基础设施的防泄漏基石：在构造函数中申请堆内存、互斥锁、文件句柄或 CUDA Stream，在析构函数中**无论是否抛异常都确定性释放**。典型范例包括 `std::unique_ptr<float[], AlignedDeleter>`、`std::lock_guard<std::mutex>`，以及 PyTorch 底层的 `c10::intrusive_ptr<TensorImpl>` 和 `c10::cuda::CUDAStreamGuard`。

---

### 2.2 多维张量的扁平映射：Row-Major、Col-Major、Shape 与 Stride 代数

物理主存（DRAM）与 GPU 显存（HBM）硬件上只有一根线性的**一维字节地址总线**，不存在“二维内存”。任何 $D$ 维张量都由四元组 `(base_ptr, storage_offset, shape, stride)` 完整刻画，逻辑坐标 $(i_0, i_1, \dots, i_{D-1})$ 对应的元素级一维线性偏移量精确为：

$$
\text{offset}(i_0, i_1, \dots, i_{D-1}) = o + \sum_{k=0}^{D-1} i_k \cdot s_k
$$

对应的物理字节地址为 $\text{addr} = \text{base\_ptr} + \text{offset}(i_0, \dots, i_{D-1}) \times \text{sizeof}(T)$。

1. **Row-Major（行主序，C / C++ / NumPy / PyTorch 默认）**：最后一维在内存中紧密相邻，步长按后缀积递归定义：

$$
s_{D-1} = 1, \qquad s_k = \prod_{m=k+1}^{D-1} N_m
$$

   例如 `shape = (2, 3, 4)` 的三维张量，Row-Major 步长为 `stride = (12, 4, 1)`，坐标 `(1, 2, 3)` 映射到 `1*12 + 2*4 + 3*1 = 23`。
2. **Column-Major（列主序，Fortran / BLAS / cuBLAS / Julia 默认）**：第 0 维在内存中紧密相邻，$s_0 = 1, s_k = \prod_{m=0}^{k-1} N_m$。这也是为什么在调用 cuBLAS 计算行主序矩阵乘 $C = A B$ 时，常利用恒等式 $C^\top = B^\top A^\top$ 把行主序的 $A, B$ 直接当成列主序的 $A^\top, B^\top$ 传进去，零拷贝完成转置适配！
3. **Stride 代数实现零拷贝变形**：
   - **转置（Transpose / Permute）**：只交换 `shape` 与 `stride`，如 `(3, 4), stride=(4, 1)` 变为 `(4, 3), stride=(1, 4)`，拷贝 0 字节，但最内维步长变为 4，丧失步长 1 局部性。
   - **切片（Slice）**：修改 `storage_offset` 与 `shape`，带步进切片（如 `::2`）直接将对应维 `stride` 乘以 2。
   - **零成本广播（Expand / Broadcast）**：将广播维的 **`stride` 设为 `0`**！例如把 `(1, 1024)` 广播成 `(4096, 1024)` 时，`stride = (0, 1)`，无论行索引 `i` 是 0 还是 4095，计算出的地址永远落回同一行，显存增量 0 字节。
   - **滑动窗口（`as_strided` / im2col）**：甚至可以让步长重叠（如对长度 10 的 1D 向量用 `shape=(8, 3), stride=(1, 1)` 构造宽度 3 的零拷贝滑窗视图）。

---

### 2.3 64B Cache Line、组相联缓存映射、VIPT 与 Conflict Miss

理解缓存行为不能停留在“小块快、大块慢”的模糊印象，必须看清硬件把一个 64 位内存地址拆成三段的精确电路逻辑！

#### 1. 组相联（Set-Associative）地址位拆解与 VIPT 奥秘
以经典的 **`32 KB`、8 路组相联（8-way）、`64 B` Cache Line** 的 L1d Cache 为例：
- 总缓存行数 $= 32,768\text{ B} / 64\text{ B} = 512$ lines；
- 组数（Number of Sets）$S = 512 / 8 = 64$ sets（需要 $\log_2 64 = 6$ bit 索引）；
- 行内偏移（Block Offset）：$64\text{ B} = 2^6\text{ B}$（需要 $6$ bit 偏移）。

任意 64 位内存地址的硬件切分如下：

```text
 63                                         12 11         6 5          0
+---------------------------------------------+------------+------------+
|                Tag (52 bits)                | Set Index  | Line Offset|
|         (来自物理地址 PPN，经 TLB 翻译)        |  (6 bits)  |  (6 bits)  |
+---------------------------------------------+------------+------------+
                                               |<--- 12 bits = 4 KB --->|
                                               恰等于操作系统 4 KB 虚拟页内偏移！
```

> **拍案叫绝的硬件设计（VIPT, Virtually Indexed, Physically Tagged）**：注意到 `Set Index (6b) + Line Offset (6b) = 12 bits`，恰好等于操作系统 **4 KB 页大小（$2^{12}$）的页内偏移**！这意味着地址低 12 位在虚拟地址（VA）和物理地址（PA）中完全一致！于是 CPU 可以在查 TLB 翻译虚拟页号的同时，**并行**用虚拟地址的 `[11:6]` 直接读取对应 Cache Set 里 8 路的数据与 Tag，等 TLB 把物理页号（PPN）吐出来立刻与 8 路 Tag 比对——把原本串行的“TLB + L1 查表”压进了短短 **4 个时钟周期**！这也是为什么几乎所有经典 4 KB 页 CPU 的 L1d 每路容量都卡死在 **4 KB**（32 KB 8-way 或 48 KB 12-way）的深层硬件原因！

#### 2. 缓存失效的 3C 分类与 2 的幂次冲突失效（Conflict Miss）
根据 Mark Hill 的经典 **3C 模型**，所有 Cache Miss 必属其一：
1. **Compulsory Miss（冷启动/强制失效）**：数据第一次被访问，必然未在缓存中。步长 1 访问 `float32` 时，每 16 个元素仅发生 1 次 Compulsory Miss（理论下界 Miss Rate $= 1/16 = 6.25\%$）。
2. **Capacity Miss（容量失效）**：活跃工作集总大小超过了当前缓存总容量（例如工作集 64 KB > 32 KB L1d），不得不按 LRU/PLRU 驱逐旧行。
3. **Conflict Miss（冲突失效）**：总工作集远小于缓存容量，但多个活跃地址的 **`Set Index` 比特位 `[11:6]` 完全相同**，把某 1 个 Set 的 8 路瞬间塞满，而其余 63 个 Set 空空如也！

**致命陷阱：2 的幂次步长碰撞**！当你在上述 32 KB 8-way L1d 上按列扫描 `N = 4096` 的 `float32` 矩阵时：
- 相邻两行同一列的字节跨度为 $\Delta = 4096 \times 4\text{ B} = 16,384\text{ B} = 4 \times 4096\text{ B}$；
- `16,384` 的低 12 位全是 `0`！因此第 0 行、第 1 行、第 2 行……第 4095 行的同一列元素的 `Set Index` **100% 相同**！
- 整个 32 KB L1d 瞬间退化成只能存 **8 个 `float32` 所在行（512 B）** 的迷你缓存！不仅 L1d 爆掉，连 `dTLB`（通常仅 64 项 × 4 KB = 256 KB 覆盖范围）也会因为每跳一行就跨越 4 个 4 KB 内存页而发生 **TLB 颠簸（TLB Thrashing）**，每次页表遍历（4 级 Page Walk）额外再吃 `20–50 cycles`！
- 只需把行宽 Padding 到 `4099`（或 `4096 + 16 = 4112`，即多加 1 条 64B Cache Line，满足 $\gcd(\text{lines\_per\_row}, S) = \gcd(257, 64) = 1$），相邻行的 Set Index 就会均匀轮转铺满全部 64 个 Set，Conflict Miss 瞬间消失！

#### 3. 硬件预取器（Hardware Prefetcher）的边界
现代 CPU 的 L1/L2 内置多套硬件预取器（L1 Next-Line / IP-Stride Prefetcher、L2 Streamer / Spatial Prefetcher）：
- 当检测到步长 1 或小于约 `2 KB` 的规则短步长时，预取器会提前把未来 2–8 条 Cache Line 拉入 L1/L2，几乎完全隐藏 90 ns 的 DRAM 延迟；
- **致命硬限制**：为了不触发未经授权的跨页缺页异常（Page Fault），**硬件预取器严禁自动跨越 4 KB 物理页边界**！因此，一旦你的步长达到 `4096 B`（如按列读 `N=1024` 的 FP32 矩阵），每访问 1 个元素就跨越 1 个 4 KB 页边界，硬件预取器彻底失明，暴露出赤裸裸的 90 ns DRAM 串行延迟！

---

### 2.4 循环顺序（`ijk` vs `ikj`）、分块矩阵乘（Cache Blocking）与精确容量推导

以 AI 计算的绝对心脏——通用矩阵乘（GEMM）$C_{M \times N} = A_{M \times K} \cdot B_{K \times N}$（总浮点运算 $2MNK$ FLOPs）为例，改变三层循环 `(i, j, k)` 的 6 种全排列顺序，算法复杂度一模一样，硬件行为却天差地别：

| 循环顺序 | 最内层变量 | `A[i][k]` 访存步长 | `B[k][j]` 访存步长 | `C[i][j]` 访存步长 | 内层写回频率 | SIMD 向量化友好度 | 单核相对吞吐（$N=1024$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`i-j-k`**（教科书默认） | `k` | 步长 1 | **步长 $N$（灾难！）** | 步长 0（寄存器累加） | 循环外 1 次 | 差（需跨行 Gather + 水平归约） | `1.0×`（~1.5 GFLOPS） |
| **`j-i-k`** | `k` | 步长 1 | **步长 $N$（灾难！）** | 步长 0（寄存器累加） | 循环外 1 次 | 差（同 `i-j-k`） | `1.0×` |
| **`i-k-j`**（**最优非分块**） | `j` | 步长 0（寄存器标量） | **步长 1** | **步长 1** | 每步读改写 `C` | **极佳（标量广播 + 连续 FMA）** | **`~10×–15×`** |
| **`k-i-j`** | `j` | 步长 0（寄存器标量） | **步长 1** | **步长 1** | 每步读改写 `C` | **极佳（与 `i-k-j` 近似）** | **`~10×–14×`** |
| **`j-k-i`** | `i` | **步长 $N$** | 步长 0 | **步长 $N$** | 每步跨行写 `C` | 极差（双双跨行 Miss） | `~0.6×`（最慢！） |
| **`k-j-i`** | `i` | **步长 $N$** | 步长 0 | **步长 $N$** | 每步跨行写 `C` | 极差（同 `j-k-i`） | `~0.6×` |

#### 为什么仅靠 `i-k-j` 还不够？——分块（Cache Blocking / Loop Tiling）的数学必然性
当 $N = 1024$ 时，矩阵 `B` 和 `C` 各占 $4\text{ MiB}$，远大于 `32 KB` 的 L1d 和 `512 KB` 的 L2！在 `i-k-j` 中，每当 `k` 遍历 `0..1023` 时，内层 `j` 扫完一整行 `B`（4 KB）和 `C`（4 KB），等下一轮 `i+1` 想重新使用 `B` 的第 0 行时，整张 `4 MiB` 的 `B` 早已被后续行从 L1 和 L2 里挤得一干二净——**时间局部性（Temporal Locality）几乎为零**！

<strong>分块（Loop Tiling）</strong>利用矩阵乘加结合律，把外层 `(i, k, j)` 切成步长 $B$ 的小块 `(ii, kk, jj)`，强制三个 $B \times B$ 的子块同时常驻 L1d Cache：

$$
3 B^2 \cdot \text{sizeof}(T) \le C_{\text{L1}}
$$

（考虑组相联冲突余量与指令/栈变量占用，工程上取有效容量系数 $\alpha \in [0.5, 0.75]$，即 $3 B^2 \cdot \text{sizeof}(T) \le \alpha \, C_{\text{L1}}$。）

此时，每从低速主存/L2 加载一次 $A_{\text{tile}}$（$B^2$ 元素）和 $B_{\text{tile}}$（$B^2$ 元素），都能在 L1 内反复复用完成 $2B^3$ 次浮点运算！由此得出决定一切 AI 算子性能的核心定理——**分块算术强度（Tile Arithmetic Intensity）与主存流量压缩律**：

$$
\text{AI}_{\text{tile}} = \frac{2 B^3 \text{ FLOPs}}{2 B^2 \cdot \text{sizeof}(T) \text{ Bytes}} = \frac{B}{\text{sizeof}(T)} \text{ FLOPs/Byte}
$$

$$
\text{DRAM Traffic}_{\text{tiled}} \approx \frac{2 M N K}{B} \cdot \text{sizeof}(T) \implies \text{Data Reuse Factor} = \Theta(B)
$$

以 `float32`（`4 B`）为例，取 $B = 32$ 即可把算术强度从朴素的 `< 0.5 FLOPs/Byte` 拉升到 **`8 FLOPs/Byte`**，直接把低速内存流量砍掉 **32 倍**！

> **工业级进阶（GotoBLAS 非对称三级分块 + Packing）**：真正逼近 90%+ 理论峰值的 OpenBLAS / OneDNN 不会只用对称方块 $B \times B$，而是针对各级缓存定制非对称尺寸 $(M_C, K_C, N_C)$ + 寄存器微核 $(M_R, N_R)$：把 $M_R \times N_R$（如 AVX2 `6×16` 或 AVX-512 `14×32`）的 `C` 累加器锁死在向量寄存器，把 $K_C \times N_R$ 的 `B` 微面板（Micro-panel）装入 L1d，把 $M_C \times K_C$ 的 `A` 面板装入 L2，把 $K_C \times N_C$ 的 `B` 面板装入 L3——且在进入计算前先将面板 **Pack（重排）成严格连续的微面板**，以 $O(N^2)$ 的微小拷贝代价彻底消灭 $O(N^3)$ 主循环里的一切 TLB Miss 与组相联 Conflict Miss！

---

### 2.5 SIMD 向量化（AVX2 / AVX-512 / ARM NEON）、内存对齐与寄存器累加

把数据顺畅喂进 L1 之后，瓶颈立刻上移到**核心计算吞吐**。标量指令每周期只算 1 对浮点数，而现代 CPU 全部内置宽位宽 **SIMD（Single Instruction, Multiple Data）** 向量引擎：

| 指令集架构 | 向量寄存器数量与位宽 | 单指令并发 `float32` 数 | 单指令并发 `bf16/fp16` 数 | 典型单核 FMA 峰值（2 FMA/cyc） | 推荐内存对齐 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **x86 SSE4.2** | `16 × 128-bit` (`XMM0–15`) | 4 | 8（需转换） | `16 FLOPs/cycle` | `16 B` |
| **x86 AVX2 + FMA3** | `16 × 256-bit` (`YMM0–15`) | **8** | 16（经 F16C） | **`32 FLOPs/cycle`** | `32 B` |
| **x86 AVX-512** | `32 × 512-bit` (`ZMM0–31`) | **16** | **32**（含 BF16 DPBF16PS） | **`64 FLOPs/cycle`**（FP32） | `64 B`（对齐 Cache Line） |
| **ARM64 NEON** | `32 × 128-bit` (`V0–31`) | 4 | 8（ARMv8.2-FP16） | `16 FLOPs/cycle` | `16 B` |
| **ARM64 SVE / Apple AMX** | 可变 `128–2048b` / 矩阵协处理器 | 4–64 | 8–128 | 视微架构（M-series AMX 极高） | `64 B` |

写好 SIMD 算子必须跨越三道隐形工程门槛：
1. **广播-乘加（Broadcast-FMA）优于水平点积**：在 `i-k-j` 循环内，把标量 `a_ik` 用 `_mm256_set1_ps(a_ik)` 广播到 `YMM` 寄存器全部 8 个通道，再连续加载 `b_row[j..j+7]` 与 `c_row[j..j+7]` 执行单条 `_mm256_fmadd_ps(va, vb, vc)`——全程零跨通道洗牌（Zero Shuffle），吞吐直接拉满！相比之下，`i-j-k` 即使强行向量化也必须在循环尾做昂贵的水平求和归约（Horizontal Reduction）。
2. **用多累加器展开（Unrolling）藏住 FMA 流水线延迟**：现代 x86 的 `vfmadd231ps` 吞吐是每周期 2 条（Reciprocal Throughput = `0.5 cyc`），但**单条指令的流水线延迟（Latency）是 `4 cycles`**！如果你的循环只有 1 个累加寄存器 `acc = fmadd(a, b, acc)`，下一条指令必须苦等 4 周期才能读到上一条的 `acc`，算力瞬间暴跌 **8 倍**（只有理论峰值的 12.5%）！必须同时维护 $4 \times 2 = 8$ 个互不依赖的独立向量累加器（如计算 `C` 的 `4×16` 或 `6×16` 寄存器子块），才能把 2 条 FMA 流水线填到 100% 满载！
3. **内存对齐与 Cache Line Split 罚时**：虽然现代 AVX2 的非对齐加载 `_mm256_loadu_ps` 在不跨 64B 边界时与 `_mm256_load_ps` 同速，但只要起始地址没有按 32B/64B 对齐，就会有高达 50%–100% 的向量加载横跨两条 Cache Line，触发 **L1d Split Load**，带宽直接腰斩！

---

### 2.6 多核 MESI 缓存一致性、伪共享（False Sharing）与 NUMA 跨槽惩罚

#### 1. MESI 协议状态机与伪共享的物理机制
每个 CPU 核心拥有私有的 L1/L2 缓存。为了保证所有核心看到同一份内存视图，硬件在 **64B Cache Line 粒度**运行 **MESI**（或 Intel MESIF / AMD MOESI）缓存一致性协议，每条缓存行处于四种状态之一：
- **M (Modified)**：仅本核缓存有副本，且已被修改（脏行），与主存不一致；
- **E (Exclusive)**：仅本核缓存有副本，与主存一致；本核可直接静默写入升为 `M`，无需发总线广播；
- **S (Shared)**：多个核共享只读副本，与主存一致；若任一核想写入，必须先向总线广播 **RFO（Read For Ownership / Invalidate）**，把其他核的副本全置为 `I`；
- **I (Invalid)**：副本失效，下次访问必须重新触发缓存未命中并经互联总线/L3 拉取。

```mermaid
stateDiagram-v2
    [*] --> Invalid
    Invalid --> Exclusive: "Local Read (No other core holds line)"
    Invalid --> Shared: "Local Read (Another core holds line)"
    Invalid --> Modified: "Local Write (Broadcast RFO / Invalidate)"
    Exclusive --> Modified: "Local Write (Silent, Zero Bus Traffic)"
    Exclusive --> Shared: "Remote Read Snoop"
    Shared --> Modified: "Local Write (Broadcast Invalidate to peers!)"
    Shared --> Invalid: "Remote Write RFO (Invalidated!)"
    Modified --> Shared: "Remote Read Snoop (Writeback / Forward)"
    Modified --> Invalid: "Remote Write RFO (Flush + Ownership Transfer -> Ping-Pong!)"
```

<strong>伪共享（False Sharing）</strong>正是这条状态机的宿命副产品：

```text
错误布局: struct Counters { std::atomic<int64_t> c0; std::atomic<int64_t> c1; };
Cache Line 0 (64 Bytes):
+--------------------+--------------------+----------------------------------------+
| c0 (Core 0 writes) | c1 (Core 1 writes) |             unused 48 Bytes            |
+--------------------+--------------------+----------------------------------------+
  t=1: Core 0 写 c0 -> 发送 RFO -> Core 1 整条 Line 0 变 Invalid! (Line 在 Core 0 变 M)
  t=2: Core 1 写 c1 -> Miss! 发送 RFO -> 强行夺回 Line 0，Core 0 变 Invalid! (跨核罚时 ~40-100 cycles)
  t=3: Core 0 写 c0 -> Miss! 再次反抢... 两个毫不相干的变量陷入永无止境的缓存行乒乓！

正确布局: struct alignas(64) PaddedCounter { std::atomic<int64_t> val; };
Cache Line 0: [ Core 0: val (8B) | padding (56B) ]  --> 永久独占状态 M，零总线消息！
Cache Line 1: [ Core 1: val (8B) | padding (56B) ]  --> 永久独占状态 M，零总线消息！
```

> **C++17 标准常量**：优先使用 `alignas(64)`（或在开启 `-Wno-interference-size` 了解 ABI 边界时使用 `std::hardware_destructive_interference_size`；注意在部分 Intel 架构上，L2 相邻行预取器会一次预取相邻两条 64B Line，极端高争用锁结构有时甚至对齐到 **`128 B`**）。比填充更优的黄金法则是：**热循环内只写线程栈私有寄存器变量，退出循环后再一次性原子累加或归约写回**！

#### 2. NUMA（Non-Uniform Memory Access）与 Linux First-Touch 陷阱
在 AI Infra 常见的双路（2-Socket）或四路服务器上，每个 CPU Socket 直接挂载本地内存控制器与 DDR5 通道，形成一个独立的 **NUMA Node**，节点间通过 Intel UPI 或 AMD Infinity Fabric (xGMI) 互联：
- **本地访存（Local Access）**：延迟 `~85 ns`，单路满载带宽 `~250–380 GB/s`；
- **跨槽远端访存（Remote Access）**：延迟飙升至 `~150–180 ns`（`~1.8×–2.1×`），且所有跨槽流量挤在带宽窄得多的 UPI/xGMI 链路上，聚合带宽直接腰斩！
- **Linux First-Touch 隐形炸弹**：Linux 操作系统调用 `malloc`/`mmap` 时并不会真正分配物理内存页，而是等到<strong>第一次写入（触发缺页中断 Page Fault）</strong>时，才把物理页分配到**当前执行写入的 CPU 核心所属的 NUMA Node**！如果你在单线程 `main()`（运行在 Socket 0）里用 `std::vector<float> W(size, 0.0f)` 初始化了一个 32 GB 的 MoE 权重矩阵，那么 **100% 的物理页全被钉死在 Node 0**；随后启动 64 核 OpenMP 并行推理时，Node 1 上的 32 个核全部被迫跨槽拉数据，内存控制器一边过载排队一边闲置！
- **根治三板斧**：
  1. **并行 First-Touch 初始化**：用与计算阶段完全相同的 OpenMP 线程绑定与分块循环并行初始化大数组（而非 `std::vector(N, 0.0f)` 或单线程 `memset`）；
  2. **进程级 NUMA 亲和性绑定**：单路任务用 `numactl --cpunodebind=0 --membind=0 ./app`，跨双路共享只读大模型权重用 `numactl --interleave=all ./app` 把物理页按 4 KB/2 MB 轮询摊匀到两个节点；
  3. **多卡 GPU 对齐拓扑**：用 `nvidia-smi topo -m` 确认每张 GPU 挂载在哪颗 CPU Socket 的 PCIe Root Complex 上，DataLoader Worker 必须绑在同 NUMA Node 上，否则 H2D PCIe 拷贝要绕道一次跨槽互联！

---

### 2.7 全过程手算 / 逐帧推演（Worked Numerical / Memory Walkthrough）

纸上得来终觉浅，下面我们拿起笔，**不跳过任何一个比特与字节**，亲手推演两道面试与调优必考的核心算账题！

#### 推演一：`1024 × 1024` FP32 矩阵按行求和 vs 按列求和的精确缓存行抓取次数

**硬件与数据设定**：
- 矩阵 $M$：`1024 × 1024` 的 `float32` 行主序矩阵，起始地址对齐到 `0x0000_0000`；
- 总元素数 $= 1024 \times 1024 = 1,048,576$ 个 `float32`；
- 总字节数 $= 1,048,576 \times 4\text{ B} = 4,194,304\text{ B} = \mathbf{4.00\text{ MiB}}$；
- 矩阵占据的 64B Cache Line 总数 $= 4,194,304 / 64 = \mathbf{65,536\text{ lines}}$（每行恰好 $1024 \times 4 / 64 = 64$ 条 Cache Line）；
- 目标 CPU 缓存规格：
  - **L1d**：`32 KB`，8-way，64B Line → $S_{\text{L1}} = 32768 / (8 \times 64) = 64$ sets，每路跨度 $64 \times 64 = \mathbf{4,096\text{ B}}$（地址 `[11:6]` 为 L1 Set Index）；
  - **L2**：`512 KB`，8-way，64B Line → $S_{\text{L2}} = 512 \times 1024 / (8 \times 64) = 1,024$ sets，每路跨度 $1024 \times 64 = \mathbf{65,536\text{ B}}$（地址 `[15:6]` 为 L2 Set Index）。

**路径 A：按行遍历（`for i in 0..1023: for j in 0..1023: sum += M[i][j]`）**
1. 访问 `M[0][0]`（字节地址 `0`）：L1 Miss！从 L2/DRAM 拉回 `Line 0`（包含 `M[0][0]..M[0][15]` 共 16 个 float）。
2. 访问 `M[0][1]..M[0][15]`（字节地址 `4..60`）：全部落在 `Line 0` 内 → **连续 15 次 L1 Hit**！
3. 访问 `M[0][16]`（字节地址 `64`）：进入 `Line 1` → 触发 1 次 L1 Miss（且硬件预取器早已将其预拉入 L1/L2），随后 `M[0][17]..M[0][31]` 又是 15 次 Hit。
4. 扫完所有 `1024 × 1024` 元素：
   - **L1d 总缓存行加载（Miss）次数**：$\frac{1,048,576}{16} = \mathbf{65,536\text{ 次}}$；
   - **L1d Miss 率**：$\frac{65,536}{1,048,576} = \mathbf{6.25\%}$（达到物理理论最优下界！）；
   - **Cache Line 有效字节利用率**：$\frac{64\text{ B}}{64\text{ B}} = \mathbf{100\%}$；
   - **L1d 实际搬运流量**：$65,536 \times 64\text{ B} = \mathbf{4.00\text{ MiB}}$。

**路径 B：按列遍历（`for j in 0..1023: for i in 0..1023: sum += M[i][j]`）**
1. 先算第 `j=0` 列中相邻两行的地址间隔：
   - `M[0][0]` 地址 $= 0 = \texttt{0x000000}$ → L1 Set Index `[11:6]` $= 0$；
   - `M[1][0]` 地址 $= 1024 \times 4 = 4096 = \texttt{0x001000}$ → L1 Set Index `[11:6]` $= \mathbf{0}$！
   - `M[i][0]` 地址 $= i \times 4096$ → **全部 1024 行的 Set Index 全等于 `0`**！
2. 观察 L1d Set 0 的驱逐惨案：
   - `i = 0..7`：8 条缓存行填满 Set 0 的全部 8 路（8 次 L1 Miss）；
   - `i = 8`：访问 `M[8][0]`，再次哈希到 Set 0，LRU 立刻把 `M[0][0]..M[0][15]` 所在的 `Line 0` **踢出 L1d**！
   - 当第 0 列跑完（`i = 1023`），Set 0 里仅存着 `i = 1016..1023` 最后 8 行的缓存行。
3. 接下来切到第 `j = 1` 列，回到 `M[0][1]`：
   - 虽然 `M[0][1]` 原本就和 `M[0][0]` 在同一条 `Line 0` 里，但 `Line 0` 早在 1015 步前就被踢出 L1d 了！于是 `M[0][1]` **再次触发 L1 Miss**！
   - 紧接着看 **L2 缓存能否救场？** `M[i][0]` 的地址增量是 `4096 B`（$2^{12}$），落在 L2 Set Index `[15:6]` 中时，只有 `[15:12]` 这 4 个比特会变，意味着 1024 行全部挤进区区 $2^4 = 16$ 个 L2 Set 里！这 16 个 Set 总容量仅有 $16 \times 8\text{ ways} = 128$ 条缓存行 $\ll 1024$ 行！结果 **`Line 0` 连 L2 都被彻底踢飞，一路跌穿到 L3 甚至 DRAM**！
4. 扫完所有 `1024 × 1024` 元素：
   - **L1d 总缓存行加载（Miss）次数**：**`1,048,576 次`**（每一次元素读取全部 Miss！）；
   - **L1d Miss 率**：**`100.0%`**；
   - **Cache Line 有效字节利用率**：$\frac{4\text{ B}}{64\text{ B}} = \mathbf{6.25\%}$（93.75% 搬运彻底浪费！）；
   - **L1d 实际搬运流量**：$1,048,576 \times 64\text{ B} = \mathbf{64.00\text{ MiB}}$——**精准膨胀 16×**！外加硬件预取器因跨越 4 KB 页彻底失效、dTLB 64 项全部击穿，实测耗时往往暴涨 **15×–30×**！

| 量化指标（$1024 \times 1024$ FP32） | 行主序遍历（Row-Major） | 列主序遍历（Col-Major） | 差距倍率 |
| :--- | :---: | :---: | :---: |
| **L1d Cache Line 加载次数** | `65,536` 次 | **`1,048,576` 次** | **16.0× 流量爆炸** |
| **L1d Miss 率** | `6.25%`（理论下界） | **`100.0%`** | 16.0× |
| **单条 64B Line 有效利用率** | `100.0%`（64/64 B） | **`6.25%`（4/64 B）** | 1/16 |
| **L1d ↔ 下级缓存搬运总字节** | `4.00 MiB` | **`64.00 MiB`** | **16.0×** |
| **硬件预取 & dTLB 状态** | 全速预取 + 1024 次顺序页切换 | 跨 4 KB 页预取失明 + L2 组冲突 + dTLB 颠簸 | 实测延迟差 **15×–30×** |

---

#### 推演二：面向 `32 KB` L1d 的分块 GEMM 最优 Tile Size $B$ 精确推导

我们要为 `32 KB`（`32,768 Bytes`）的 L1d 设计 $C = A \cdot B$（$N = 1024$，FP32 `sizeof(float) = 4 B`）的三块驻留分块尺寸 $B$：

1. **理论容量硬上限**：三个 $B \times B$ 子块（`A_tile`, `B_tile`, `C_tile`）同时驻留 L1d，须满足：

$$
3 \cdot B^2 \cdot 4\text{ B} \le 32,768\text{ B} \implies B^2 \le \frac{32,768}{12} = 2730.67 \implies B \le 52.25
$$

2. **引入工程安全系数与对齐约束**：
   - **安全系数 $\alpha = 0.70$**：留出 30% 容量给组相联哈希冲突余量、栈局部变量和微码缓冲：$3 B^2 \cdot 4 \le 0.70 \times 32,768 = 22,937.6\text{ B} \implies B \le \mathbf{43.7}$；
   - **64B Cache Line & SIMD 宽度对齐**：每条 Cache Line 装 16 个 `float32`，AVX2 一次算 8 个 `float32`，因此 $B$ 必须是 `16` 的整数倍（避免子块行尾半条缓存行浪费与标量收尾分支）。
3. **候选值逐档验算对比**：

| 候选 Tile Size $B$ | 3 个工作块总字节（$12B^2$） | 占 32 KB L1d 比例 | 占 512 KB L2 比例 | 每子块行跨 Cache Line 数 | 算术强度 $\text{AI}=B/4$ | 工程判断 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B = 16`** | `3,072 B` (`3.0 KB`) | `9.4%` | `0.6%` | `1` 条 | `4.0 FLOPs/B` | 过小：循环控制开销占比大，复用率未吃满 |
| **`B = 32`** | `12,288 B` (`12.0 KB`) | **`37.5%`** | `2.3%` | `2` 条 | **`8.0 FLOPs/B`** | **L1d 黄金甜点**：零容量溢出、高抗冲突、完美对齐 |
| **`B = 48`** | `27,648 B` (`27.0 KB`) | `84.4%` | `5.3%` | `3` 条 | **`12.0 FLOPs/B`** | 激进 L1d 甜点：需配合 Packing 避免冲突，否则逼近驱逐线 |
| **`B = 64`** | `49,152 B` (`48.0 KB`) | **`150%`（溢出 L1d!）** | **`9.4%`** | `4` 条 | `16.0 FLOPs/B` | 溢入 L2：但在 **48 KB L1d**（Intel Ice Lake+/Golden Cove）或面向 L2 分块时往往跑出全场最高分！ |
| **`B = 128`** | `196,608 B` (`192.0 KB`) | `600%` | `37.5%` | `8` 条 | `32.0 FLOPs/B` | 适合作为 L2 外层块，内部应再嵌套一层 L1/寄存器子块 |

> **关键洞察**：如果你在 `32 KB` L1d 的 AMD Zen3/Zen4 上跑实验，`B = 32` 往往紧咬或胜过 `B = 64`；而在 `48 KB` L1d 的 Intel 12/13/14 代或 Xeon Sapphire Rapids 上，$3 \times 64^2 \times 4 = 48\text{ KB}$ 恰好处在 L1d + L2 甜蜜耦合区，`B = 64` 经常登顶！若是 **BF16（`2 B`）**，同等 L1d 容量下元素数翻倍，$B$ 可直接扩大 $\sqrt{2} \approx 1.41\times$（如从 `32` 升到 `48` 或 `64`）。

---

### 2.8 生产架构选型决策树与定量对比

在真实 AI Infra 项目里，并不是每段 C++ 代码都要手写汇编级 AVX-512 Packing 微核。请严格按以下决策树与定量矩阵做投入产出比（ROI）最高的工程选型：

```mermaid
flowchart TD
    START["CPU 计算/内存热点 (已用 perf 确认耗时占比 > 15%)"]
    Q1{"是否属于标准密集线性代数 (GEMM/GEMV/Conv)?"}
    BLAS["直接调用成熟 BLAS / GEMM 库 (OpenBLAS / MKL / BLIS / ggml-cpu)"]
    Q2{"瓶颈是访存带宽/Cache Miss (L1/LLC Miss 高)?"}
    LAYOUT["优化内存布局与访存模式: 改 Row-Major 内层步长1 / SoA / 打破 2 的幂次步长"]
    Q3{"算子是否具备 O(N^3) 或滑窗类数据复用?"}
    TILE["引入 L1/L2 Cache Blocking (3*B^2*sizeof <= 0.7*C_L1) + 寄存器微核展开"]
    SIMD["启用 SIMD 向量化 (-O3 -march=native + __restrict__ + 64B 对齐 / AVX2 intrinsics)"]
    Q4{"是否开启多线程并行 (OpenMP / 线程池)?"}
    PAR["隔离写状态 alignas(64) 消 False Sharing + 并行 First-Touch / numactl 绑核"]
    DONE["perf stat 验证 IPC / L1 Miss / 内存带宽逼近硬件 Roofline"]

    START --> Q1
    Q1 -->|"是 (95% 生产场景)"| BLAS --> Q4
    Q1 -->|"否 (自定义量化/采样/预处理算子)"| Q2
    Q2 -->|"是"| LAYOUT --> Q3
    Q2 -->|"否 (Compute-bound)"| SIMD --> Q4
    Q3 -->|"是"| TILE --> SIMD
    Q3 -->|"否 (Streaming 1-pass)"| SIMD
    Q4 -->|"是"| PAR --> DONE
    Q4 -->|"否 (单核场景)"| DONE
```

| 优化方案层级 | 典型工程改动成本 | 单核 FP32 GEMM ($N=1024$) 实测量级 | 多核扩展效率（16 核） | 适用生产场景 |
| :--- | :--- | :---: | :---: | :--- |
| **Level 0: 朴素 `i-j-k`** | 基线代码（5 行） | `~1–2 GFLOPS`（`~2%` 峰值） | 差（争抢带宽） | 仅作正确性对照基准，严禁上生产 |
| **Level 1: `i-k-j` + `__restrict__`** | 改 2 行循环 + 关键字 | `~12–25 GFLOPS`（`~20%` 峰值） | 中等 | 简单预处理、中小矩阵快速止血 |
| **Level 2: L1/L2 Tiling (`B=32/64`)** | +20 行嵌套分块 | `~25–45 GFLOPS`（`~40%` 峰值） | 良好（按行块切分） | 自定义融合算子、教学与原型验证 |
| **Level 3: Tiling + 4×8 寄存器微核 + SIMD** | +100 行内联/SIMD 展开 | `~45–70 GFLOPS`（`~65%` 峰值） | 优秀 | 自定义量化算子（如 W4A8/Q4_K 解压融合） |
| **Level 4: GotoBLAS Packing + 汇编微核 + NUMA 绑核** | 生产库（OpenBLAS/MKL/`ggml`） | **`~75–120+ GFLOPS`（`>85%` 峰值）** | **近线性（13×–15×）** | 生产级推理引擎、BLAS 后端首选 |

---

### 2.9 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故现场 1：多线程 KV-Cache 统计计数数组遭遇 False Sharing，8 核吞吐倒退至单核 1/10

- **① 事故现象与 Profiler 特征**：
  某在线推理网关的 C++ Token 调度器将 8 个 Worker 线程的请求延迟分桶和 KV-Cache 命中数存进全局数组 `std::atomic<uint64_t> kv_hits[8];`。上线压测发现：单线程 QPS 为 `420k/s`，开到 8 线程后 CPU 吃满 `800%`，总 QPS 反而暴跌到 **`65k/s`**！`perf stat` 显示 `IPC`（Instructions Per Cycle）从正常的 `2.8` 骤降至 **`0.18`**，`LLC-store-misses` 飙升 40 倍。
- **② 底层根因链**：
  `uint64_t` 仅占 8 字节，8 个线程的原子变量 `kv_hits[0..7]` 总长恰好 **64 字节**——全部挤在**同一条 64B Cache Line**里！每个 Worker 每处理一个 Token 就在热路径执行 `kv_hits[tid].fetch_add(1, std::memory_order_relaxed)`，导致 8 颗核心通过 L3 Ring/Mesh 总线疯抢这条缓存行的 MESI `Modified` 独占权。虽然用了 `relaxed` 内存序省去了全局栅栏，但硬件的**缓存行一致性乒乓**无法绕过，每次原子加耗时从 `~5 cycles` 恶化为 `~350 cycles`！
- **③ 一线诊断命令**：
  ```bash
  # 1. 全局快速确认 IPC 断崖与缓存失效暴增
  perf stat -e cycles,instructions,L1-dcache-load-misses,cache-misses,LLC-store-misses -p <PID> -- sleep 5

  # 2. 精准捕获跨核 HITM (Hit Modified) 伪共享缓存行与精确源码行号！
  perf c2c record -F 60000 -a --call-graph dwarf -p <PID> -- sleep 10
  perf c2c report --stdio --sort=tot,rmt,lcl  # 重点看 "Total Records" 与 "Rmt/Lcl HitM" 最高的偏移地址

  # 3. 静态检查结构体字节布局与 Cache Line 边界
  pahole -C WorkerStats ./inference_gateway
  ```
- **④ 生产修复与防回归门禁**：
  - **立即修复**：改为 `struct alignas(64) AlignedCounter { std::atomic<uint64_t> count{0}; };`（或 128B 防相邻行预取干扰）；更进一步，热循环内部只改线程私有 `thread_local uint64_t local_hits`，每 1000 个 Token 或每 10 ms 批量刷入全局指标一次。
  - **防回归 CI 门禁**：在头文件中加入编译期硬断言 `static_assert(sizeof(AlignedCounter) >= 64 && alignof(AlignedCounter) >= 64, "Prevent false sharing!");`，并把 `perf c2c` 的 `HitM` 阈值纳入压测准出检查。

#### 事故现场 2：宽度恰好 `4096` 的嵌入特征转置触发 L1/L2 组相联 Conflict Miss，预处理延迟飙升 6×

- **① 事故现象与 Profiler 特征**：
  推荐与多模态特征预处理流水线（C++ PyBind11 扩展）升级模型维度，把输入特征矩阵从 `(Batch=1024, Dim=3072)` 升级为 `(Batch=1024, Dim=4096)`（FP32），计算量仅增加 `33%`，但其中一步特征转置 + 归一化算子耗时却从 **`2.1 ms` 暴涨到 `13.4 ms`（6.4× 退化！）**。`perf stat` 观测到 `L1-dcache-load-misses` 占比从 `11%` 跳升至 **`94.2%`**，`dTLB-load-misses` 暴涨 18 倍。
- **② 底层根因链**：
  升级前的 `Dim = 3072`（行字节跨度 `12 KB = 3 × 4 KB`），$\gcd(3, 64) = 1$，按列读时虽然跨行但地址落在不同 L1/L2 Set 上；升级后 `Dim = 4096`，行字节跨度变成 `16 KB`（$2^{14}\text{ B}$）——精确是 L1d 单路大小 `4 KB` 的 4 倍、也是 512 KB 8-way L2 单路 `64 KB` 的 1/4！转置循环按列写入输出矩阵时，全部 1024 行撞进极少数几个 Cache Set，引发毁灭性 **Conflict Miss + 4 KB Store-to-Load Forwarding Aliasing + dTLB Thrashing**！
- **③ 一线诊断命令**：
  ```bash
  # 采集 L1/L2/LLC 及 dTLB 失效计数
  perf stat -e cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,L1-dcache-stores,dTLB-load-misses ./feature_bench --dim 4096

  # 无硬件 PMU（如容器/WSL2）时用 Cachegrind 精确还原 L1/LL Miss 率到具体源码行
  valgrind --tool=cachegrind --D1=32768,8,64 --LL=16777216,16,64 ./feature_bench --dim 4096
  cg_annotate cachegrind.out.<pid> | head -n 40
  ```
- **④ 生产修复与防回归门禁**：
  - **立即修复**：① 对转置算子实施 **`32 × 32` 2D Tiled Transpose**（分块内读写都在 L1d 中完成，完全消除长步长跨行写）；② 对大矩阵行尾分配预留 Leading Dimension Padding（如 `ld = (cols % 1024 == 0) ? cols + 16 : cols`），打破 2 的幂次冲突。
  - **防回归 CI 门禁**：性能基准套件强制同时覆盖 **2 的幂次尺寸（`1024, 2048, 4096`）** 与 **非 2 的幂次尺寸（`1027, 2051, 4099`）**，一旦两者单元素耗时偏差超过 `15%`，CI 自动标红阻断合并！

#### 事故现场 3：双路 EPYC 服务器运行 MoE CPU Offload / `llama.cpp` 混合推理，NUMA 跨槽访存致内存带宽腰斩 48%

- **① 事故现象与 Profiler 特征**：
  在双路 128 核 AMD EPYC（2 个 NUMA Node，共 24 通道 DDR5，理论双路总带宽 `~700 GB/s`）上部署 DeepSeek-V3/R1 MoE 专家 CPU Offload 推理引擎。Decode 阶段是纯 Memory-Bound 的 GEMV，团队预期实测带宽应达 `~500 GB/s`，但实测吞吐换算出来的有效带宽仅 **`245 GB/s`**（腰斩 48%！），且观察到 Node 0 内存通道打满 100% 时 Node 1 通道利用率不到 5%。
- **② 底层根因链**：
  模型加载阶段由 Python 主线程（调度在 Socket 0）单线程 `mmap` + `memcpy` 读取 180 GB 的 GGUF/Safetensors 专家权重到主机内存。按照 **Linux First-Touch 策略**，操作系统把几乎全部权重物理页（直到 Node 0 内存接近吃满前）全都分配在了 **NUMA Node 0**！推理启动 128 个 OpenMP 线程横跨 Socket 0 与 Socket 1 同时做矩阵向量乘时，Socket 1 上的 64 个核心全部通过狭窄的跨槽 **xGMI 互联链路** 去抢 Node 0 的内存控制器，导致 Node 0 队列排长龙、Node 1 本地 12 通道 DDR5 全程躺平！
- **③ 一线诊断命令**：
  ```bash
  # 1. 查看服务器 NUMA 拓扑、CPU 归属与节点间距离矩阵（10=本地, 20/32=跨槽）
  numactl --hardware

  # 2. 查看目标进程在各 NUMA Node 上的物理页驻留分布（一眼看穿是否全堆在 Node 0!）
  numastat -p <PID>

  # 3. 实时监测跨 NUMA 远端内存访问占比（Intel/AMD PMU 或 numastat -c）
  numastat -c <process_name>
  lscpu | grep -E "NUMA|Socket|L1d|L2|L3"
  ```
- **④ 生产修复与防回归门禁**：
  - **立即修复**：① 若权重全节点共享，启动命令加 **`numactl --interleave=all`**（或针对专家矩阵按行切分，用 OpenMP 并行 First-Touch 把前半权重初始化在 Node 0、后半初始化在 Node 1，并配合 `OMP_PROC_BIND=close OMP_PLACES=cores` 固定线程亲和性）；② 若跑多实例服务，按 Socket 拆分为 2 个完全独立的单 NUMA 实例（`numactl --cpunodebind=0 --membind=0` 与 `--cpunodebind=1 --membind=1`），消除一切跨槽流量，总吞吐立即从 `245 GB/s` 飙升至 `~540 GB/s`！
  - **防回归 CI / K8s 门禁**：Kubernetes 部署声明 `TopologyManager: single-numa-node` + `CPUManagerPolicy: static`（独占整核），并在启动探针脚本中校验 `numastat -p $PID` 节点均衡度。

---

## 3. 工程实战与最小可运行代码

### 3.1 完整 C++17 多维硬件基准套件（`cache_gemm_bench.cpp`）

下面是一份零外部依赖的生产级 C++17 基准程序，一次运行定量实测四大核心物理效应：
1. **$4096 \times 4096$ vs $4099 \times 4099$ 行/列遍历**：亲眼观测 64B Cache Line 悬崖与 2 的幂次组相联 Conflict Miss，输出真实有效带宽（`GB/s`）；
2. **$1024 \times 1024$ GEMM 四阶演化**：对比 `i-j-k` → `i-k-j` → `Tiled (B=16/32/64/128)` → **`4×8` 寄存器展开微核 + `__restrict__` (`tiled_reg4x8`)**，严格校验数值精度（`max_err`）；
3. **双线程 False Sharing 实测**：对比紧邻 `UnpaddedCounters` 与 `alignas(64) PaddedCounters` 在 $2 \times 10^8$ 次并发写入下的真实 MESI 乒乓代价。

**编译与运行命令**：
- Linux / WSL2 / MinGW：
  ```bash
  g++ -O3 -march=native -std=c++17 -pthread cache_gemm_bench.cpp -o cache_gemm_bench
  ./cache_gemm_bench
  ```
- Windows MSVC（Developer PowerShell）：
  ```powershell
  cl /O2 /arch:AVX2 /std:c++17 /EHsc cache_gemm_bench.cpp
  .\cache_gemm_bench.exe
  ```

```cpp
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 64B Cache Line 对齐的 RAII 堆缓冲区（防 Cache Line Split）
struct AlignedDeleter {
    void operator()(float* p) const noexcept {
#if defined(_MSC_VER)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

using AlignedFloatBuf = std::unique_ptr<float[], AlignedDeleter>;

static AlignedFloatBuf alloc_aligned_floats(size_t count, size_t alignment = 64) {
    size_t bytes = ((count * sizeof(float) + alignment - 1) / alignment) * alignment;
#if defined(_MSC_VER)
    void* ptr = _aligned_malloc(bytes, alignment);
#else
    void* ptr = std::aligned_alloc(alignment, bytes);
#endif
    if (!ptr) {
        std::fprintf(stderr, "Aligned allocation failed for %zu bytes\n", bytes);
        std::exit(1);
    }
    return AlignedFloatBuf(static_cast<float*>(ptr));
}

// === Benchmark 1: 64B Cache Line 行遍历 vs 列遍历 & 2 的幂次 Conflict Miss ===
static void bench_row_vs_col(int N) {
    const size_t total = static_cast<size_t>(N) * N;
    auto M = alloc_aligned_floats(total);
    std::fill_n(M.get(), total, 1.0f);
    volatile double sink = 0.0; // volatile 防止 -O3 死代码消除（DCE）

    // 预热缺页（First-Touch），排除首次缺页中断干扰
    double warm = 0.0;
    for (size_t idx = 0; idx < total; idx += 1024) warm += M[idx];
    sink = warm;

    auto t0 = Clock::now();
    double sum_row = 0.0;
    for (int i = 0; i < N; ++i) {
        const float* __restrict__ row = &M[static_cast<size_t>(i) * N];
        for (int j = 0; j < N; ++j) sum_row += row[j];
    }
    double ms_row = elapsed_ms(t0);
    sink = sum_row;

    t0 = Clock::now();
    double sum_col = 0.0;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) sum_col += M[static_cast<size_t>(i) * N + j];
    double ms_col = elapsed_ms(t0);
    sink = sum_col;

    const double bytes_gb = static_cast<double>(total * sizeof(float)) / 1e9;
    std::printf(
        "[Row vs Col %4dx%-4d] Row: %6.2f ms (%5.1f GB/s) | Col: %7.2f ms (%4.2f GB/s) | Ratio: %5.2fx (sum=%.0f)\n",
        N, N, ms_row, bytes_gb / (ms_row * 1e-3), ms_col, bytes_gb / (ms_col * 1e-3),
        ms_col / ms_row, static_cast<double>(sink));
}

// === Benchmark 2: GEMM i-j-k -> i-k-j -> Tiled -> 4x8 Register-Blocked ===
static void gemm_ijk(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    std::fill_n(C, static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < N; ++k) acc += A[i * N + k] * B[k * N + j]; // B 跨行跳步 N!
            C[i * N + j] = acc;
        }
}

static void gemm_ikj(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    std::fill_n(C, static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            const float a_ik = A[i * N + k]; // 标量驻留寄存器，内层循环连续扫 B 与 C
            const float* __restrict__ b_row = &B[k * N];
            float* __restrict__ c_row = &C[i * N];
            for (int j = 0; j < N; ++j) c_row[j] += a_ik * b_row[j];
        }
}

static void gemm_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N, int BS) {
    std::fill_n(C, static_cast<size_t>(N) * N, 0.0f);
    for (int ii = 0; ii < N; ii += BS)
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS) {
                const int i_end = std::min(ii + BS, N);
                const int k_end = std::min(kk + BS, N);
                const int j_end = std::min(jj + BS, N);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        const float a_ik = A[i * N + k];
                        const float* __restrict__ b_row = &B[k * N];
                        float* __restrict__ c_row = &C[i * N];
                        for (int j = jj; j < j_end; ++j) c_row[j] += a_ik * b_row[j];
                    }
            }
}

// 4 行 x 8 列（恰好 1 条 AVX2 256-bit 向量）寄存器微核：减少 4x 的 B 读流量与 8x 的 C 写回
static void gemm_tiled_reg4x8(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N, int BS) {
    std::fill_n(C, static_cast<size_t>(N) * N, 0.0f);
    for (int ii = 0; ii < N; ii += BS)
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS) {
                const int i_end = std::min(ii + BS, N);
                const int k_end = std::min(kk + BS, N);
                const int j_end = std::min(jj + BS, N);
                int i = ii;
                for (; i + 4 <= i_end; i += 4) {
                    int j = jj;
                    for (; j + 8 <= j_end; j += 8) {
                        // 4x8 = 32 个 FP32 累加器常驻 4 个 AVX2 YMM 寄存器，隐藏 4-cycle FMA 延迟！
                        float c0[8], c1[8], c2[8], c3[8];
                        for (int t = 0; t < 8; ++t) {
                            c0[t] = C[(i + 0) * N + j + t];
                            c1[t] = C[(i + 1) * N + j + t];
                            c2[t] = C[(i + 2) * N + j + t];
                            c3[t] = C[(i + 3) * N + j + t];
                        }
                        for (int k = kk; k < k_end; ++k) {
                            const float a0 = A[(i + 0) * N + k];
                            const float a1 = A[(i + 1) * N + k];
                            const float a2 = A[(i + 2) * N + k];
                            const float a3 = A[(i + 3) * N + k];
                            const float* __restrict__ b = &B[k * N + j];
                            for (int t = 0; t < 8; ++t) {
                                const float bt = b[t];
                                c0[t] += a0 * bt;
                                c1[t] += a1 * bt;
                                c2[t] += a2 * bt;
                                c3[t] += a3 * bt;
                            }
                        }
                        for (int t = 0; t < 8; ++t) {
                            C[(i + 0) * N + j + t] = c0[t];
                            C[(i + 1) * N + j + t] = c1[t];
                            C[(i + 2) * N + j + t] = c2[t];
                            C[(i + 3) * N + j + t] = c3[t];
                        }
                    }
                    // 列尾不足 8 的安全标量收尾
                    for (; j < j_end; ++j)
                        for (int r = 0; r < 4; ++r)
                            for (int k = kk; k < k_end; ++k)
                                C[(i + r) * N + j] += A[(i + r) * N + k] * B[k * N + j];
                }
                // 行尾不足 4 的安全标量收尾
                for (; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        const float a_ik = A[i * N + k];
                        for (int j = jj; j < j_end; ++j) C[i * N + j] += a_ik * B[k * N + j];
                    }
            }
}

// === Benchmark 3: 多核 MESI False Sharing vs alignas(64) ===
struct UnpaddedCounters {
    std::atomic<int64_t> a{0};
    std::atomic<int64_t> b{0}; // 与 a 落入同一条 64B Cache Line!
};

struct PaddedCounters {
    alignas(64) std::atomic<int64_t> a{0};
    alignas(64) std::atomic<int64_t> b{0}; // 独立 Cache Line，彻底消灭乒乓!
};

static void bench_false_sharing(int64_t iters = 100'000'000) {
    UnpaddedCounters bad;
    auto t0 = Clock::now();
    {
        std::thread t1([&] { for (int64_t i = 0; i < iters; ++i) bad.a.fetch_add(1, std::memory_order_relaxed); });
        std::thread t2([&] { for (int64_t i = 0; i < iters; ++i) bad.b.fetch_add(1, std::memory_order_relaxed); });
        t1.join();
        t2.join();
    }
    double ms_bad = elapsed_ms(t0);

    PaddedCounters good;
    t0 = Clock::now();
    {
        std::thread t1([&] { for (int64_t i = 0; i < iters; ++i) good.a.fetch_add(1, std::memory_order_relaxed); });
        std::thread t2([&] { for (int64_t i = 0; i < iters; ++i) good.b.fetch_add(1, std::memory_order_relaxed); });
        t1.join();
        t2.join();
    }
    double ms_good = elapsed_ms(t0);

    std::printf(
        "[False Sharing 2T x %.0e] Unpadded: %7.2f ms | alignas(64): %6.2f ms | Speedup: %.2fx (sum=%lld)\n",
        static_cast<double>(iters), ms_bad, ms_good, ms_bad / ms_good,
        static_cast<long long>(good.a.load() + good.b.load()));
}

int main() {
    std::printf("=== 1. 64B Cache Line Traversal & Power-of-2 Conflict Miss ===\n");
    bench_row_vs_col(4096);
    bench_row_vs_col(4099); // 打破 2 的幂次步长冲突，对比列遍历耗时变化！

    std::printf("\n=== 2. Single-Core FP32 GEMM (1024x1024, 2.15 GFLOPs) ===\n");
    const int N = 1024;
    auto A = alloc_aligned_floats(static_cast<size_t>(N) * N);
    auto B = alloc_aligned_floats(static_cast<size_t>(N) * N);
    auto C_ref = alloc_aligned_floats(static_cast<size_t>(N) * N);
    auto C_test = alloc_aligned_floats(static_cast<size_t>(N) * N);
    for (int i = 0; i < N * N; ++i) {
        A[i] = static_cast<float>((i % 97) - 48) * 0.01f;
        B[i] = static_cast<float>((i % 89) - 44) * 0.01f;
    }
    const double flops = 2.0 * N * N * N;

    auto run = [&](const char* name, auto fn, bool check) {
        auto t0 = Clock::now();
        fn();
        double ms = elapsed_ms(t0), gflops = (flops / (ms * 1e-3)) / 1e9;
        float max_err = 0.0f;
        if (check)
            for (int i = 0; i < N * N; ++i) max_err = std::max(max_err, std::fabs(C_test[i] - C_ref[i]));
        std::printf("[GEMM %-14s] %8.2f ms | %6.2f GFLOPS | max_err=%.2e\n", name, ms, gflops, max_err);
    };

    run("i-j-k", [&] { gemm_ijk(A.get(), B.get(), C_ref.get(), N); }, false);
    run("i-k-j", [&] { gemm_ikj(A.get(), B.get(), C_test.get(), N); }, true);
    for (int bs : {16, 32, 64, 128}) {
        char label[32];
        std::snprintf(label, sizeof(label), "tiled-%d", bs);
        run(label, [&] { gemm_tiled(A.get(), B.get(), C_test.get(), N, bs); }, true);
    }
    run("tiled-reg4x8", [&] { gemm_tiled_reg4x8(A.get(), B.get(), C_test.get(), N, 64); }, true);

    std::printf("\n=== 3. Multi-Core MESI False Sharing ===\n");
    bench_false_sharing();
    return 0;
}
```

### 3.2 预期定量输出参考表（典型现代 x86-64 AVX2 桌面/服务器 CPU）

在不同微架构（Intel 12/13/14 代、AMD Zen3/Zen4、Apple M2/M3）下绝对数值会有所差异，但**数量级比例与拐点规律高度一致**：

| 实验项 | 预期耗时范围 | 预期有效带宽 / 算力 | 关键物理现象解读 |
| :--- | :---: | :---: | :--- |
| **`Row vs Col 4096×4096`** | Row `~2–4 ms` vs Col `~45–95 ms` | Row `~20–35 GB/s` vs Col `~0.7–1.5 GB/s` | 列遍历触发 64B 浪费 + 2 的幂次 L1/L2 冲突 + dTLB 击穿，慢 **15×–30×** |
| **`Row vs Col 4099×4099`** | Row `~2–4 ms` vs Col `~18–35 ms` | Col 回升至 `~2.0–3.8 GB/s` | 仅增加 3 列打破 2 的幂次步长，列遍历反而**提速 2×–3×**！ |
| **`GEMM i-j-k (1024)`** | `~900–1600 ms` | `~1.3–2.4 GFLOPS`（基线 `1×`） | `B` 跨行跳步 `4 KB`，L1/L2 全线崩盘，无法自动向量化 |
| **`GEMM i-k-j (1024)`** | `~90–180 ms` | `~12–24 GFLOPS`（**`~10×`**） | `B`/`C` 步长 1 + AVX2 广播 FMA，但 4 MiB 矩阵仍溢出 L1/L2 |
| **`GEMM tiled-32 / 64`** | `~55–110 ms` | `~20–39 GFLOPS`（**`~18×`**） | 3 工作块常驻 L1/L2，显著削减 L2/DRAM 流量；`B=128` 略回落 |
| **`GEMM tiled-reg4x8`** | **`~35–65 ms`** | **`~33–62 GFLOPS`（`~28×`）** | 4×8 累加器常驻 4 个 YMM 寄存器，L1 读指令砍掉 4×，藏住 FMA 延迟 |
| **`False Sharing (2T)`** | Unpadded `~1100–2400 ms` vs `alignas(64)` `~250–500 ms` | Speedup **`3.5×–7.0×`** | `alignas(64)` 彻底消灭 MESI 跨核 `RFO` 乒乓 |

> **精度校验说明**：由于浮点加法不满足严格结合律，`i-k-j` / `tiled` 与 `i-j-k` 之间的 `max_err` 应在 `1e-5 ~ 1e-4` 数量级（完全正常的 IEEE-754 FP32 舍入误差）；若出现 `> 1e-2` 甚至 `NaN`，说明分块边界或数组清零存在 Bug！

### 3.3 高性能 C++ 内存与缓存工程检查清单

- [ ] **编译器选项**：微基准必加 `-O3 -march=native`（否则只用老旧 SSE、掩盖缓存差异），且结果必写 `volatile` 槽位或打印输出防止 DCE 归零。
- [ ] **指针无别名承诺**：底层算子指针参数全部标注 `const float* __restrict__` / `float* __restrict__`，热点分配按 `64 B` 对齐。
- [ ] **步长 1 铁律**：最内层循环访问的数组索引步长必须为 `1`；若遇到必须转置/按列读取，先做 `32×32` 分块转置或 Packing。
- [ ] **防 2 的幂次步长冲突**：对宽为 `1024 / 2048 / 4096` 的静态矩阵加行尾 Padding 或分块，压测必测幂次与非幂次两种尺寸。
- [ ] **零伪共享并发**：多线程写状态必按 `alignas(64)` 隔离或改为栈局部累加，双路服务器必显式配置 `numactl` 或并行 First-Touch。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **CSAPP 第 6 章**、Ulrich Drepper 的经典长文（*What Every Programmer Should Know About Memory*）、**`bojieli/ai-infra-book`**（存储层次与局部性定量视角）、**`CMU 10-414 / 714`（Needle）**、**`srush/Tensor-Puzzles`**、**`flame/how-to-optimize-gemm`**、**`ggml`** 以及 **`siboehm/SGEMM_CUDA`** 融通在一起，底层其实只讲两件彼此咬合的事：**逻辑视图的零拷贝代数（Stride Algebra）** 与 **物理内存的分级分块复用（Hierarchical Tiling）**。

1. **逻辑与物理的彻底解耦（`Tensor-Puzzles` × `CMU 10-414`）**：
   - `Tensor-Puzzles` 用 21 道禁止循环的广播谜题训练你的第一反应：**绝大多数张量重排（转置、切片、广播、滑窗）本质只是改写元数据 `(offset, shape, stride)`，而非搬运字节**。例如把长度 $N$ 的向量扩展为 $N \times N$ 矩阵，仅仅是把广播维的 `stride` 设为 `0`，内存增长为 $0$ 字节。
   - 但 `CMU 10-414` 马上给出硬币的另一面：一旦步长不再满足末尾维 $s_{D-1}=1$，硬件预取与 SIMD/合并访存立刻失效；此时框架必须在进入计算密集算子前做显式 **Compactification（紧凑化重排）**，用一次 $O(N^2)$ 的线性带宽代价，换取后续 $O(N^3)$ GEMM 几十倍的缓存命中收益。
2. **存储层次与算术强度的跨硬件同构（`bojieli/ai-infra-book` × `CSAPP` × `SGEMM_CUDA`）**：
   - `bojieli/ai-infra-book` 强调，无论在 CPU 还是 GPU 上，优化算子都遵循同一个定量不等式——让片上工作集的数据复用率（算术强度 $\text{AI} = \text{FLOPs}/\text{Bytes}$）跨过硬件 Roofline 拐点。对 $B \times B$ 分块矩阵乘，片上每加载 $2B^2$ 个元素可完成 $2B^3$ 次浮点运算，即 $\text{AI}_{\text{tile}} = \frac{2B^3}{2B^2 \cdot \text{sizeof}(\text{dtype})} = \frac{B}{\text{sizeof}(\text{dtype})}$。
   - 当分块把访存从低速主存（DRAM/HBM）搬进高速片上存储（L1/SRAM）后，**下一层瓶颈必然立刻转移到更靠近 ALU 的那一档**（L1 → 向量寄存器，或 Shared Memory → CUDA 线程寄存器）。这就是 CPU 与 GPU 高性能 GEMM 优化路径呈现出惊人 1:1 对称性的根本物理原因：

| 优化维度 | CPU 侧实现（`CSAPP` / `Needle` / `flame` / `ggml`） | GPU 侧严格对应（`siboehm/SGEMM_CUDA` / CUTLASS） | 攻克的同一物理瓶颈 |
| :--- | :--- | :--- | :--- |
| **最小传输粒度对齐** | `i-j-k` → `i-k-j`（内层步长 1 吃满 64B Cache Line） | Kernel 1 → **Kernel 2（Global Memory Coalescing）**（32 线程连续访问凑齐 128B 事务） | 消除非连续访存 93.75% 带宽浪费 |
| **片上高速缓存分块** | L1/L2 `gemm_tiled`（$3B^2 \cdot 4 \le C_{\text{L1}}$） | **Kernel 3（Shared Memory Blocking）**（$B_M \times B_K$ / $B_K \times B_N$ 装入 SRAM） | 把主存/HBM 流量压缩 $\Theta(B)$ 倍 |
| **寄存器级微核复用** | `Needle AlignedDot` / `flame MMult_4x4` / `reg4x8`（累加器驻留 YMM/ZMM） | **Kernel 4 & 5（1D/2D Blocktiling）**（单线程用寄存器算 $8 \times 8$ 输出子块） | 把 L1/Shared Memory 读带宽再降 $4\times\text{–}8\times$ |
| **宽向量加载指令** | AVX2/AVX-512 256/512-bit 对齐向量加载 + `__restrict__` | **Kernel 6（`float4` 128-bit Vectorized Load）** | 减少发射指令条数、拉满总线位宽 |
| **硬件索引冲突规避** | `N=4096` 改 `N=4099` / Packing 打破 L1 组相联 Conflict Miss | Shared Memory 行尾 `+1` Padding 或 Swizzle 消除 32-Bank Conflict | 消除 2 的幂次步长引发的硬件槽位碰撞 |

---

### 4.2 标杆源码行级深度拆解（模块路径、核心机制与工程取舍）

#### 1. `CMU 10-414 / 714`（Needle C++ NDArray 后端）：从 Strided View 到对齐分块微核
- **关键模块路径**：
  - `python/needle/backend_ndarray/ndarray.py`（`NDArray` 视图层：`permute`、`broadcast_to`、`reshape`、`compact`）
  - `src/ndarray_backend_cpu.cc`（`Compact`、`Matmul`、`MatmulTiled`、`AlignedDot`）
- **行级源码机制剖析**：
  1. **多维步长紧凑化（`Compact`）**：当 `NDArray` 经过任意次切片、转置或广播后调用 `.compact()`，C++ 后端维护一个长度为 `ndim` 的坐标计数器 `idx[]`，按 `out->ptr[cnt++] = a.ptr[offset + sum(idx[d] * strides[d])]` 单趟压平为严格 Row-Major 的连续数组。PyTorch 的 `.contiguous()` 底层走的正是这套逻辑。
  2. **块主序布局 + `AlignedDot` 微核**：Needle 的 `MatmulTiled` 要求输入预先重排为 4D 块主序 `(m/TILE, n/TILE, TILE, TILE)`（默认 `TILE = 8`），使每个 $8 \times 8$ 子块内部严格连续；在核心函数 `AlignedDot` 中，源码显式写下：
     ```cpp
     void AlignedDot(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out) {
         a = (const float*)__builtin_assume_aligned(a, TILE * ELEM_SIZE);   // 32B 对齐承诺
         b = (const float*)__builtin_assume_aligned(b, TILE * ELEM_SIZE);
         out = (float*)__builtin_assume_aligned(out, TILE * ELEM_SIZE);
         for (size_t i = 0; i < TILE; ++i)
             for (size_t k = 0; k < TILE; ++k)
                 for (int j = 0; j < TILE; ++j)
                     out[i * TILE + j] += a[i * TILE + k] * b[k * TILE + j]; // 纯 AVX2 FMA 无标量收尾！
     }
     ```
     这一组合拳同时消除了**指针别名疑虑**、**32B 非对齐分叉**与**动态尾数循环判断**，让 GCC/Clang 自动吐出极度干净的 `vbroadcastss` + `vfmadd231ps` 向量汇编！

#### 2. `flame/how-to-optimize-gemm`（GotoBLAS 渐进演进）：Packing + 5 层分块微核
- **关键模块路径**：`src/MMult_4x4_3.c` → `src/MMult_4x4_15.c`（`AddDot4x4`、`PackMatrixA`、`PackMatrixB`）
- **行级源码机制剖析**：
  - 为什么单靠第 3 节的 `gemm_tiled_reg4x8` 只能拿到 ~50%–65% 峰值，而 `MMult_4x4_15.c` 和 OpenBLAS 能冲破 **85%–95%**？秘密就在 **`PackMatrixA` 与 `PackMatrixB`**！
  - 在 `gemm_tiled_reg4x8` 里，即使分了 `64×64` 块，块内每一行在原矩阵里依然间隔 `N * 4 = 4096 B`（跨页 + L1 组冲突），访问 `A` 的 4 行需要同时占用 4 条不同的 TLB 表项与预取流。
  - `MMult_4x4_15.c` 引入经典 **GotoBLAS 5 层循环结构（`jc` 切 L3 → `pc` 切 K → `PackB` → `ic` 切 L2 → `PackA` → `jr/ir` 驱动 `4×4` 寄存器微核）**：
    - `PackMatrixA` 把 $M_C \times K_C$ 的子块按 $M_R = 4$ 行为一组，**转置并压平**成连续的微面板 `packedA`；
    - `PackMatrixB` 把 $K_C \times N_C$ 的子块按 $N_R = 4$（或 16）列为一组，压平成连续的微面板 `packedB`；
    - 进入最内层 `AddDot4x4` 时，微核只需用自增指针 `a_ptr += 4; b_ptr += 4;` 严格顺序扫过两段紧凑数组——**零 TLB Miss、零 Conflict Miss、硬件预取 100% 命中**！而 Packing 本身只是 $O(M K + K N)$ 的轻量拷贝，被 $O(M N K)$ 的计算彻底摊薄！

#### 3. `ggml` / `llama.cpp` 端侧 LLM 引擎：面向 L1 Cache Line 设计的量化块与 CPU GEMV/GEMM
- **关键模块路径**：`ggml/src/ggml-cpu/ggml-cpu.c`（`ggml_compute_forward_mul_mat`）、`ggml/src/ggml-cpu/arch/x86/quants.c`（`ggml_vec_dot_q4_0_q8_0`）
- **行级源码机制剖析**：
  - 在 CPU 上跑大模型（如 LLaMA-3 8B Q4_0），瓶颈是极限压缩内存流量并贴合 AVX2/NEON 指令宽度。`ggml` 定义了极具 AoSoA 智慧的 `block_q4_0`：
    ```c
    #define QK4_0 32
    typedef struct {
        ggml_half d;              // 2 Bytes: 本组 32 个权重的 FP16 缩放因子 delta
        uint8_t qs[QK4_0 / 2];    // 16 Bytes: 32 个 4-bit 量化权重（低 4 位前 16 个，高 4 位后 16 个！）
    } block_q4_0;                 // 总计 18 Bytes -> 32 个权重仅 0.5625 B/param，一条 64B 行装 3.5 组！
    ```
  - **为什么把前 16 个权重放低 4 位、后 16 个放高 4 位，而不是相邻交错？** 因为这样在 `ggml_vec_dot_q4_0_q8_0` 中，只需一条 `_mm256_and_si256(bytes, 0x0F)` 就能瞬间解出前 16 个 `int8`，一条 `_mm256_srli_epi16(bytes, 4)` + 掩码就解出后 16 个 `int8`，立刻喂给 AVX2 `_mm256_maddubs_epi16` 做整数点积累加，全程零标量位拆解！
  - 同时，在 `ggml_compute_forward_mul_mat` 中，多线程切分输出矩阵行块时**显式按 Cache Line / `chunk_size` 对齐**，防止两个线程写同一条 64B 输出行触发 False Sharing，并对 Prefill 阶段（大 Batch）自动切换至 L2/L3 Cache-Blocked GEMM，Decode 阶段（`Batch=1`）切换至纯带宽极限流式 GEMV！

#### 4. `srush/Tensor-Puzzles` × `siboehm/SGEMM_CUDA`：直通 GPU 算子优化的无缝桥接
- **`Tensor-Puzzles`**（`Tensor Puzzles.ipynb`）：用 `arange(j)[None, :] >= arange(j)[:, None]`（`stride=(0, 1)` 与 `(1, 0)`）构造上三角掩码，与后续 Triton 手写 Causal Attention Mask `offs_m[:, None] >= offs_n[None, :]` **完全同构**。
- **`siboehm/SGEMM_CUDA`**（`src/kernels/1_naive.cuh` → `6_kernel_vectorize.cuh`）：
  - `1_naive.cuh` 把 `threadIdx.x` 错绑到行索引导致同一 Warp 跨行读 `A`、按列写 `C`（和 CPU `i-j-k` 如出一辙）；
  - `2_kernel_global_mem_coalescing.cuh` 仅交换 `threadIdx.x` 到列索引实现 128B 合并访存，吞吐立刻飙升 **~6×**；
  - `3_kernel_shared_mem_blocking.cuh` → `5_kernel_2D_blocktiling.cuh` 依次引入 Shared Memory Tile 与线程级 $8 \times 8$ 寄存器分块，在 RTX A6000 上从 `< 3%` 一路逼近 `> 90%` cuBLAS 峰值！

---

### 4.3 经典教材/论文沉淀、量化基线与本地复现桥接

本节点由三部计算机体系结构与数值计算圣经共同奠基：
1. **Bryant & O'Hallaron（*CSAPP*, 3rd Ed, Chapter 6: *The Memory Hierarchy*）**：系统给出存储器山（Memory Mountain）的二维空间/时间局部性实测曲面、组相联地址切分与矩阵乘循环重排经典定量分析。
2. **Ulrich Drepper（2007, *What Every Programmer Should Know About Memory*）**：系统工程师必读 114 页红宝书，透彻拆解 DRAM 行缓冲（Row Buffer Open/Close）、VIPT L1 索引、MESI 缓存一致性、TLB/HugePages、NUMA 远端惩罚以及硬件预取器实测曲线。
3. **Kazushige Goto & Robert A. van de Geijn（ACM TOMS 2008, *Anatomy of High-Performance Matrix Multiplication*）**：奠定现代一切 CPU BLAS（OpenBLAS/BLIS/MKL）的理论基石——严格证明了为何 Packing + 非对称三级缓存分块（把 `A` 面板锁在 L2、`B` 微面板锁在 L1、消除 TLB Miss）是逼近硬件 FMA 峰值的唯一通途。

**从经典论文到本地复现的 1:1 桥接**：
- 想亲眼验证 *CSAPP Ch.6* 的存储器山悬崖 → 运行第 3 节 `cache_gemm_bench.cpp` 中的 `bench_row_vs_col(4096)` vs `(4099)`；
- 想亲手复现 *Drepper Sec 3.3 / 6.2* 的组相联冲突与 MESI False Sharing → 运行 `python scripts/run-labs.py --node cpp-memory-cache --mode bugs` 与 `bench_false_sharing()`；
- 想亲手体验 *Goto & van de Geijn* 的分层分块与寄存器复用 → 对比 `gemm_ijk` → `gemm_ikj` → `gemm_tiled` → `gemm_tiled_reg4x8`，并完成 Section 6 Stretch Challenge 1 手写 `PackMatrixA/B`！

**跨阶段精准衔接**：
- **紧接下一跳（同阶段框架层）**：进入 [pytorch-internals](/notes/00-foundations/pytorch-internals/)，把本节手算的 `offset + sum(i_k * stride_k)` 映射到 PyTorch 真实的 `c10::TensorImpl`、`UntypedStorage` 与 `.view()`/`.reshape()`/`.expand()` 零拷贝行为。
- **直通阶段 3（GPU 硬件与 Roofline / 端侧部署）**：进入 [gpu-architecture](/notes/03-ai-infra-basics/gpu-architecture/) 与 [roofline-arithmetic](/notes/03-ai-infra-basics/roofline-arithmetic/)，对照本节的 `L1/L2/L3/DRAM` 与 $\text{AI}=B/\text{sizeof}(T)$，建立 GPU `Registers → Shared Memory → L2 → HBM` 量化模型；同时可在 [edge-llamacpp-gguf](/notes/03-ai-infra-basics/edge-llamacpp-gguf/) 中看到 `ggml` CPU 量化核如何极限压榨本节的 Cache Line 与 SIMD 带宽。
- **直通阶段 4（手写高性能 CUDA GEMM）**：在 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) 中，本节的 CPU `gemm_tiled_reg4x8`、2 的幂次冲突失效与 Packing 思想将完整演化为 Shared Memory Tiling、2D Register Tiling、Swizzle 消 Bank Conflict 与异步双缓冲流水线。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **经典教材 / 长文** | *CSAPP*（3rd Ed）Ch. 6 & Ulrich Drepper *Memory* | VIPT 组相联映射、2 的幂次冲突、TLB 颠簸、MESI 伪共享与 NUMA 实测 | [cpumemory.pdf](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf) |
| **奠基论文** | Goto & van de Geijn（ACM TOMS 2008） | *Anatomy of High-Performance Matrix Multiplication*：非对称三级分块与 Packing | [ACM TOMS 34(3)](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf) |
| **开源书** | `bojieli/ai-infra-book` | 跨 CPU/GPU 存储层次定量视角、Cache Line 局部性与算术强度 Roofline 衔接 | [github.com/bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| **公开课 / 标杆源码** | `CMU 10-414 / 714`（Needle C++ Backend） | Strided `NDArray` 视图与 `Compact`、`MatmulTiled` + `AlignedDot` 对齐微核 | [dlsyscourse.org](https://dlsyscourse.org/) |
| **生产推理源码** | `ggml` / `llama.cpp`（`ggml-cpu.c`） | `block_q4_0` AoSoA 量化块布局、AVX2/NEON 向量点积与防伪共享线程切分 | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| **交互谜题库** | `srush/Tensor-Puzzles` | 21 道零循环张量广播/视图代数题，固化 `stride=0` 与多维偏移直觉 | [github.com/srush/Tensor-Puzzles](https://github.com/srush/Tensor-Puzzles) |
| **标杆源码** | `flame/how-to-optimize-gemm` | GotoBLAS 渐进式单核 GEMM 优化（Packing + 4×4 寄存器分块 + SIMD） | [github.com/flame/how-to-optimize-gemm](https://github.com/flame/how-to-optimize-gemm) |
| **标杆源码** | `siboehm/SGEMM_CUDA` | Kernel 1–6 逐步演示 CPU Cache Line/Tiling 如何 1:1 迁移到 GPU 合并访存与 SRAM | [github.com/siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) |

---

## 5. 知识掌握清单
**L1 · 底层直觉与物理模型**
- [ ] 熟记寄存器 / L1d / L2 / L3 / Local DRAM / Remote NUMA 的容量、延迟周期与带宽量级，能用第一性原理解释存储墙（Memory Wall）
- [ ] 能手工计算任意 C++ `struct` 的字节对齐与 Padding，能对比 AoS、SoA 与 AoSoA 在热字段扫描中的缓存行利用率差异
- [ ] 能写出任意 $D$ 维张量由 `shape` / `stride` / `storage_offset` 到一维物理字节地址的精确公式，理解 `stride=0` 广播与转置零拷贝本质
- [ ] 能画出 32 KB 8-way VIPT L1d 缓存的 `[Tag | Set Index | Line Offset]` 比特切分，解释为何单路容量恰好等于 `4 KB` 页大小

**L2 · 量化分析与工程实操**
- [ ] 能手算 `1024×1024` FP32 矩阵按行 vs 按列求和的精确缓存行加载次数（`65,536` vs `1,048,576`）并解释 2 的幂次 Conflict Miss 与预取器跨 4 KB 页失明
- [ ] 能完整对比 GEMM 六种循环排列，并基于 $3 B^2 \cdot \text{sizeof}(T) \le \alpha \, C_{\text{L1}}$ 推导出适合本机 L1d/L2 的对齐分块尺寸 $B$ 与算术强度 $\text{AI} = B / \text{sizeof}(T)$
- [ ] 理解 `__restrict__` 消除指针别名、64B 对齐防 Cache Line Split，以及用多累加器（如 `4×8` 寄存器微核）隐藏 4-cycle FMA 流水线延迟的原理
- [ ] 能清晰阐述 CPU 64B Cache Line / L1 Tiling / Conflict Miss 与 GPU 128B Warp Coalescing / Shared Memory Tiling / 32-Bank Conflict 的 1:1 同构性

**L3 · 多核一致性与生产排障**
- [ ] 能用 MESI 状态机解释多线程伪共享（False Sharing）的 RFO 乒乓机制，并用 `alignas(64)` 与线程私有局部累加彻底根治
- [ ] 理解双路服务器 NUMA 架构与 Linux First-Touch 陷阱，能用 `numactl` / 并行 First-Touch 修复跨槽带宽腰斩
- [ ] 熟练使用 `perf stat`、`perf c2c`、`valgrind --tool=cachegrind`、`numastat` 定位生产环境中的 L1/LLC Miss、伪共享与 NUMA 失衡事故

---

## 6. 单卡 / 本地动手 Lab
### 6.1 TDD Kata 快速通关（纯 Python 零编译器依赖）

打开 [`./labs/exercise.py`](./labs/exercise.py)，按 Red → Green → Refactor 流程补全全部 6 个核心函数/类，用纯 Python 亲手造出一台 **64B 组相联 LRU 缓存模拟器** 与 **伪共享静态检测器**（详见 [`./labs/README.md`](./labs/README.md)）：

```bash
# 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node cpp-memory-cache

# 2. 编辑 ./labs/exercise.py，补全 6 个 Kata 目标后重跑直到 5/5 PASS (GREEN)
python scripts/run-labs.py --node cpp-memory-cache

# 3. 运行故障注入演练（复现 cols=128 vs 144 组冲突悬崖 + 4 线程 Line 0 伪共享碰撞）
python scripts/run-labs.py --node cpp-memory-cache --mode bugs

# 4. 对照参考实现
python scripts/run-labs.py --node cpp-memory-cache --mode solution --no-record
```

**Kata 设计契约与边界用例清单（严格对齐 `test_correctness.py`）**：

| 目标函数 / 类（`./labs/exercise.py`） | 核心契约与公式 | 必须通过的边界条件（Edge Cases） |
| :--- | :--- | :--- |
| `compute_row_major_strides(shape)` | 按后缀积返回行主序步长元组，如 `(2, 3, 4)` → `(12, 4, 1)` | 空元组 `()` 或包含 `<= 0` 的维度必须抛出 `ValueError` |
| `tensor_linear_offset(indices, strides, storage_offset=0)` | 返回 `storage_offset + sum(i_k * stride_k)` | `len(indices) != len(strides)` 时必须抛出 `ValueError`；支持非零 `storage_offset` 与乱序/零步长 |
| `CacheLineSimulator(num_sets, ways, line_size_bytes)` | `line_addr = byte_addr // L`, `set_idx = line_addr % S`, `tag = line_addr // S`；每 Set 用 `OrderedDict` 维护 LRU | `access()` 命中返回 `True` 并 `move_to_end(tag)`，未命中满载时 `popitem(last=False)` 驱逐最久未用行并返回 `False`；`stats()` 在 `total == 0` 时不除零 |
| `simulate_matrix_traversal(rows, cols, order, ...)` | 构造 `(rows, cols)` 行主序字节地址，按 `'row'` 或 `'col'` 喂给模拟器 | `order="row"` 在 64B 行下 FP32 `miss_rate` 精确为 `0.0625`；`order="col"` 触发高失效；非法 `order` 抛 `ValueError` |
| `simulate_gemm_cache(n, mode, block_size, ...)` | 模拟 `n×n` GEMM 的 `A`/`B`/`C` 三个无重叠基址访存序列（`'ijk'` / `'ikj'` / `'tiled'`） | 在 `n=64, block_size=16, 8 sets × 8 ways` 下：`ikj` Miss < `0.15 × ijk`，`tiled` Miss < `0.5 × ikj` 且 `hit_rate > 0.98` |
| `detect_false_sharing(field_offsets, field_sizes, line_size_bytes=64)` | 字段覆盖行范围 `offset // L .. (offset + size - 1) // L`，返回所有同线字段对 `(field_a, field_b, line_idx)` | 严格保证 `field_a < field_b`、结果去重并排序；正确处理**单个大字段横跨多条缓存行**的场景；`size == 0` 跳过 |

### 6.2 Lab 1：行/列遍历、冲突失效与硬件性能计数器实测
- **目标文件**：`./labs/cache_stride_lab.cpp` 与 `./labs/cache_report.md`
- **操作步骤**：
  1. 编译运行第 3 节代码，对比 `N=4096` 与 `N=4099` 两种尺寸下行遍历与列遍历的耗时倍率与实测 `GB/s`。
  2. 在 Linux（原生或支持 PMU 的环境）用 `perf stat -e cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-load-misses,dTLB-load-misses ./cache_stride_lab` 分别采集行遍历与列遍历的硬件缓存失效数；若在 WSL2 无硬件 PMU，可改用 `valgrind --tool=cachegrind` 精确模拟 L1/LL Miss 率。
  3. 用 64B Cache Line 公式计算理论最小 Miss 次数 $\frac{N^2 \times 4}{64}$，与工具实测值对比写入报告。
- **预期观察**：`N=4096` 时按列遍历通常比按行慢 `10×–30×`；改成 `N=4099` 后列遍历往往明显变快（消除了组相联冲突失效）；行遍历 L1 Miss 率约 `~6.25%`，列遍历接近 `100%`。
- **常见踩坑**：忘记加 `-O3` 会让循环指令本身成为瓶颈掩盖缓存差异；加了 `-O3` 又忘记用 `volatile` 接收累加结果会导致编译器直接把整个基准循环优化成 0 ns。

### 6.3 Lab 2：GEMM 循环重排、Tile Size 扫描与伪共享复现
- **目标文件**：`./labs/gemm_and_false_sharing.cpp`
- **操作步骤**：
  1. 对 $N=1024$ 与 $N=1536$ 矩阵扫描 Tile Size $B \in \{8, 16, 32, 64, 128, 256\}$，绘制“Tile Size vs GFLOPS”曲线，找出本机 CPU 的最优分块拐点并结合本机 L1d/L2 容量（Linux 查 `lscpu | grep cache`，Windows PowerShell 查 `Get-CimInstance Win32_CacheMemory`）解释原因。
  2. 运行第 3 节的 `bench_false_sharing()`，并将线程数扩展到 `2, 4, 8` 核，记录 Unpadded vs `alignas(64)` vs `thread_local 局部累加` 的耗时曲线。
- **预期观察**：`i-k-j` 相比 `i-j-k` 提速 `8×–15×`；Tiled GEMM 在 $B=32\text{–}64$ 附近达到峰值；`tiled-reg4x8` 进一步拉升 `1.5×–2×`；伪共享实验中加了 `alignas(64)` 后 2 线程提速 `3×–7×`，8 线程提速可达 `10×+`。
- **常见踩坑**：在未加 `-march=native` 时编译器只生成老旧 SSE 指令而不启用 AVX2/FMA，导致 `i-k-j` 和 `tiled-reg4x8` 无法发挥完整 8 路向量化收益。

### 6.4 进阶拓展挑战（Stretch Challenges）

1. **挑战 1（手写 GotoBLAS Packing 微核）**：在 `gemm_tiled_reg4x8` 基础上，为 $64 \times 64$ 块加上 `PackMatrixA`（按 4 行压平）与 `PackMatrixB`（按 8 列压平），并用显式 AVX2 Intrinsics（`_mm256_broadcast_ss` + `_mm256_fmadd_ps`）重写微核，与本机 `numpy.matmul`（OpenBLAS/MKL 单线程 `OMP_NUM_THREADS=1`）同场竞技，看你能追到工业级 BLAS 峰值的百分之几！
2. **挑战 2（AoS vs SoA KV-Cache 热度扫描基准）**：构造 `2,000,000` 个模拟 KV-Cache 块元数据（包含 `int32_t block_id`、`float attn_score`、`int64_t last_access_ts`、`uint8_t pad[48]`），分别用 AoS 与 SoA 布局扫描全部 `attn_score` 统计超过阈值的块数，实测两者耗时倍率并用 `perf stat` 验证 L1/LLC 流量差。
3. **挑战 3（多核 OpenMP + NUMA First-Touch 实测）**：在双路 Linux 服务器（或查看本机多核负载）上用 `#pragma omp parallel for` 实现大向量 SAXPY（$y = a x + y$，总大小 4 GB），对比“单线程 `std::vector` 初始化”与“并行 First-Touch 初始化 + `OMP_PROC_BIND=close`”的聚合内存带宽差异，用 `numastat -p` 截屏留证。

---

## 7. 过关自检题（含折叠参考要点）

1. **【L1 · 原理直觉】同样是 $O(N^3)$ 的三重循环矩阵乘法，为什么仅仅把内层循环从 `i-j-k` 改成 `i-k-j` 就能提速近十倍？**

<details>
<summary>参考思路与关键要点</summary>

- 在行主序存储下，`i-j-k` 最内层循环变量是 `k`：`A[i][k]` 是步长 1 连续访问，但 `B[k][j]` 每次迭代跨过一整行（步长 $N \times 4\text{ B}$）。当 $N=1024$ 时，每步跳跃 `4 KB`，取回的 64B Cache Line 里只用到 1 个 `float`（利用率 6.25%），同时触发 L1d 组相联冲突失效且跨 4 KB 页令硬件预取器失明。
- 改为 `i-k-j` 后，最内层循环变量变成 `j`：`A[i][k]` 提升为循环外标量驻留寄存器，`B[k][j]` 与 `C[i][j]` **双双变为步长 1 连续流式访问**，一条 64B Cache Line 内的 16 个 `float` 利用率达 100%，硬件预取全速命中，同时编译器可以自动生成 AVX2/AVX-512 广播乘加（`vbroadcastss` + `vfmadd231ps`）指令并行计算 8–16 路浮点乘加。

</details>

2. **【L1 · 一致性模型】什么是伪共享（False Sharing）？多线程各自修改两个完全独立的相邻 `int64` 计数器，为什么会互相拖慢数倍甚至十倍？如何根治？**

<details>
<summary>参考思路与关键要点</summary>

- 多核 CPU 维护缓存一致性（如 MESI 协议）的最小粒度不是单个变量，而是整条 **64B Cache Line**。
- 当两个相邻的 8 字节计数器落在同一条 64B Cache Line 时，Core 0 写入 `counter[0]` 必须先向互联总线广播 RFO（Read For Ownership）使 Core 1 私有 L1 中该整行变为 `Invalid`；紧接着 Core 1 写 `counter[1]` 又触发 Cache Miss 并反过来抢夺独占权、踢掉 Core 0 的副本。两个核心陷入高频“缓存行乒乓（Cache Line Ping-Pong）”，每次写入被迫退化为跨核 L3/互联延迟（40–300+ cycles）。
- **根治方案**：(1) 用 `alignas(64)`（极端情况考虑相邻行预取器用 `alignas(128)`）将每线程写状态隔离到独立 Cache Line；(2) 更优做法是在线程私有栈局部变量/寄存器里完成热循环累加，循环结束后再一次性合并写回。

</details>

3. **【L2 · 硬件定量计算】给定一块 `32 KB`、8 路组相联、`64 B` Cache Line 的 L1d，请手算行主序 `1024 × 1024` FP32 矩阵按行求和 vs 按列求和的精确 L1d 缓存行加载次数，并解释为什么 `N=4096` 往往比更大的 `N=4099` 更慢。**

<details>
<summary>参考思路与关键要点</summary>

- **缓存参数拆解**：总行数 $32768 / 64 = 512$，组数 $S = 512 / 8 = 64$（`Set Index` 占地址比特 `[11:6]`），每路步长 $64 \times 64 = 4096\text{ B}$（`4 KB`）。
- **按行求和**：总字节 $1024^2 \times 4 = 4\text{ MiB}$，共 $65,536$ 条 Cache Line。每加载 1 条命中后续 15 个元素 → 精确 L1d 加载 **`65,536` 次**（Miss 率 `6.25%`，流量 `4 MiB`）。
- **按列求和**：行字节跨度为 $1024 \times 4 = 4096\text{ B}$，低 12 位全为 `0`，同一列全部 1024 行精准映射到**同一个 L1 Set**（仅 8 路），扫完第 0 列后 `row 0` 早已逐出 L1（且因为 $4096\text{ B}$ 只遍历 L2 1/64 的 Set，连 512 KB L2 也会全部驱逐）→ 回到第 1 列时全部重新 Miss → 精确 L1d 加载 **`1,048,576` 次**（Miss 率 `100%`，流量 `64 MiB`，精确放大 **16×**）。
- **`N=4096` vs `N=4099`**：`N=4096` 行跨度 `16 KB` 是 `4 KB` 的整数倍，所有列元素撞死在同一个 Set；改为 `4099` 后 $\gcd(4099, 1024) = 1$，相邻行均匀分散到全部 64 个 Set，Conflict Miss 消失，因此虽然元素更多反而快数倍。

</details>

4. **【L2 · 编译器与微架构】在 C++ 算子签名中，为什么 `const float* __restrict__` 和 `4×8` 多累加器展开常常能带来 `2×–4×` 额外加速？它们分别攻克了什么底层瓶颈？**

<details>
<summary>参考思路与关键要点</summary>

- **`__restrict__` 攻克指针别名障碍**：无 `__restrict__` 时编译器必须假设输出指针 `C` 可能与输入 `A`/`B` 内存重叠，不敢把 `A[i][k]` 长期缓存在寄存器里，也难以生成零分支的纯 SIMD 向量循环；加 `__restrict__` 解除别名顾虑，激活激进寄存器提升与自动向量化。
- **`4×8` 多累加器展开攻克 FMA 流水线延迟与 L1 读带宽**：现代 CPU 的 AVX2 FMA 指令吞吐为每周期 2 条，但单条延迟高达 `4 cycles`。单累加器形成紧依赖链，每 4 周期才能发射 1 条（损失 87.5% 算力）；用 4 个独立 `YMM` 向量累加器（`4×8` 子块）同时打破数据依赖链填满流水线，同时每加载 1 次 `B` 的 8 个元素就复用乘以 4 行的 `A`，把 L1d 加载指令减少 4×、把 `C` 的写回频率减少 $K_{\text{tile}}$ 倍。

</details>

5. **【L2 · 跨硬件统一视角】CPU 分块矩阵乘（Tiled GEMM）与后续 GPU Shared Memory Tiling（及 FlashAttention 分块）在数学和访存目标上有什么完全一致的本质？**

<details>
<summary>参考思路与关键要点</summary>

- **完全一致的物理目标**：绕过“低速大容量存储（CPU DRAM / GPU HBM）”的带宽墙，把工作集切分成能完全放进“高速小容量片上存储（CPU L1/L2 / GPU Shared Memory & Registers）”的小块（Tile）。
- **完全一致的数学本质**：利用乘加结合律（FlashAttention 则结合 Online Softmax 的分块重缩放结合律），把全局计算拆分为 $B \times B$ 小块增量累加；每从慢速内存加载 $O(B^2)$ 数据，在片上高速存储里反复复用完成 $O(B^3)$ 次计算，从而将算术强度（FLOPs / Byte）提高 $\Theta(B)$ 倍，把算子从 Memory-Bound 推向 Compute-Bound。

</details>

6. **【L3 · 生产 Bug 诊断】下面这段 C++ 多线程推理预处理代码在 16 核双路服务器上运行极慢（比预期慢 8×），请找出其中隐藏的至少 3 处内存/缓存/NUMA 级性能缺陷并逐一给出修复方案：**
```cpp
struct TokenStat { char flag; double score; int64_t count; };
std::vector<TokenStat> global_stats(16); // 按 tid 索引写入
std::vector<float> weights(4096ULL * 4096ULL, 0.0f); // 主线程初始化

#pragma omp parallel num_threads(16)
{
    int tid = omp_get_thread_num();
    for (int col = tid; col < 4096; col += 16) {
        for (int row = 0; row < 4096; ++row) {
            if (weights[row * 4096 + col] > 0.0f) {
                global_stats[tid].count++;
                global_stats[tid].score += weights[row * 4096 + col];
            }
        }
    }
}
```

<details>
<summary>参考思路与关键要点</summary>

这段短短 15 行代码竟然精准踩爆了本章全部四大雷区：
1. **缺陷一（按列遍历 + `4096` 2 的幂次 Conflict Miss）**：内层循环沿 `row` 跳步 `4096 × 4 B = 16 KB`，93.75% 缓存行浪费 + 100% L1/L2 Set Conflict Miss + 硬件预取器跨页失明！**修复**：改外层按 `row` 切分线程（`#pragma omp for schedule(static)`），内层按 `col` 步长 1 连续扫描。
2. **缺陷二（结构体 Padding 浪费 + 严重 False Sharing）**：`sizeof(TokenStat) = 24 Bytes`（`char` 后浪费 7B Padding），相邻 2–3 个线程的 `global_stats[tid]` 挤在同一条 64B Cache Line 里！且在内层循环每次命中都直接写共享数组，触发 16 核毁灭性 MESI 乒乓！**修复**：① 将 `TokenStat` 字段降序排列并 `alignas(64)`；② 热循环内只累加到线程栈私有寄存器 `int64_t local_cnt = 0; double local_score = 0.0;`，退出循环后再一次性写回 `global_stats[tid]`。
3. **缺陷三（单线程初始化导致 NUMA First-Touch 倾斜）**：主线程执行 `std::vector<float> weights(..., 0.0f)` 把全部 64 MB 权重页锁死在 Socket 0 的 NUMA 节点上，Socket 1 上的 8 个核全部被迫跨槽远端读取。**修复**：改用未初始化分配或 `mmap`，在 OpenMP 并行区域内按与计算一致的 `static` 行分块执行并行 First-Touch 初始化，并配合 `OMP_PROC_BIND=close`。

</details>

7. **【L3 · Staff 级三轮连续深挖（Follow-up Chain）】假设你负责一家大模型推理公司的 CPU MoE Expert Offload 引擎（部署在双路 128 核 EPYC 服务器，24 通道 DDR5，32 KB 8-way L1d + 1 MB L2 + 256 MB L3）。最近把隐藏维从 3072 扩到 4096 并开启 128 线程后，Decode 阶段吞吐不升反降 55%，Prefill 阶段 GEMM 算力仅达到理论 AVX-512 峰值的 18%。请完整走完面试官的三轮连环追问：**
   - **Turn 1（诊断与指标归因）**：你会用哪三条一线 Linux 诊断命令在 5 分钟内分别隔离定位：NUMA 跨槽瓶颈、缓存冲突/失效率、以及多线程伪共享？预期分别看到什么异常特征？
   - **Turn 2（Decode GEMV vs Prefill GEMM 分治重构）**：定位到所有根因后，为什么 Decode 阶段（Batch=1–4）和 Prefill 阶段（Batch=512）必须采用截然不同的缓存优化策略？请给出各自的精确数学约束与内存布局改造。
   - **Turn 3（极限逼近硬件峰值）**：在 Prefill 阶段把算力从 18% 推到 85%+ 时，即使做好了 L1/L2 对称分块（`B=32`），`perf` 仍显示存在大量 `dTLB-load-misses` 与 L1 读指令瓶颈，最后一步架构级杀招是什么？如何防止未来模型维度改动导致回退？

<details>
<summary>参考思路与关键要点（Staff 级完整三轮推演）</summary>

- **Turn 1（5 分钟精准定界三板斧）**：
  1. **查 NUMA 分布**：运行 `numactl --hardware` + `numastat -p <PID>`。若看到 90%+ 物理页集中在 Node 0 而进程 128 核横跨 Node 0/1，即可铁证单线程模型加载触发了 First-Touch 倾斜，Socket 1 跨 xGMI 争抢带宽导致 Decode 带宽腰斩。
  2. **查 Cache / TLB 冲突**：运行 `perf stat -e cycles,instructions,L1-dcache-load-misses,LLC-load-misses,dTLB-load-misses -p <PID> -- sleep 5`。若看到维度从 3072 升至 4096 后 `L1-dcache-load-misses` 与 `dTLB-load-misses` 暴涨数倍、`IPC < 0.8`，即可确认 2 的幂次步长冲突与未分块访存。
  3. **查伪共享（False Sharing）**：运行 `perf c2c record -F 60000 -p <PID> -- sleep 5 && perf c2c report --stdio`。若在路由计分板、Token 输出缓冲或线程池队列地址上出现极高 `Rmt HitM`（跨 Socket Modified 命中），即揪出多线程写碰撞缓存行。

- **Turn 2（Decode vs Prefill 的 Roofline 分治）**：
  - **Decode 阶段（低 Batch，纯 Memory-Bound，算术强度 $\text{AI} \approx 0.5\text{–}2\text{ FLOPs/Byte}$）**：核心瓶颈是 **DDR5 聚合内存带宽** 而非算力！此时 Tiling 几乎无复用收益，优化核心是：① **权重量化为 AoSoA 紧凑块**（如 `Q4_0`/`Q4_K`，把每参数字节从 2B 砍到 0.56B，理论吞吐直接翻 3.5×）；② **NUMA 物理分片（Sharding）**——按专家或按输出通道切分权重，由 Node 0 和 Node 1 的本地线程各自执行 First-Touch 加载本地那一半权重，零跨槽流量，吃满全部 24 通道 DDR5；③ 线程切分输出通道必须按 **64B/128B 缓存行对齐**（配合栈局部累加），彻底消灭 128 核写结果时的 False Sharing。
  - **Prefill 阶段（大 Batch，Compute-Bound，算术强度远超 Roofline 拐点）**：瓶颈在 **L1/L2 复用与 AVX-512 FMA 管线填充**！必须切换到分块 GEMM，确保三工作块满足 $3 B^2 \cdot \text{sizeof}(T) \le 0.7 \, C_{\text{L1}}$，并启用 AVX-512 `VNNI`/`BF16`（`vdpbf16ps`）向量指令。

- **Turn 3（冲刺 85%+ 峰值的架构级杀招与防回归门禁）**：
  - **消除 `dTLB-load-misses` 与 L1 读带宽瓶颈的终极杀招 = GotoBLAS Packing + 寄存器级非对称微核 + 2 MB HugePages**：
    1. **Packing 重排**：在进入内层微核前，用 $O(N^2)$ 代价将 $M_C \times K_C$ 的 `A` 面板与 $K_C \times N_C$ 的 `B` 面板分别按微核宽度（如 AVX-512 的 $M_R \times N_R = 14 \times 32$）重新压平为严格连续的微面板！原本跨 4096 行宽导致的 2 的幂次 Conflict Miss 和每步跳页的 dTLB Miss 瞬间归零！
    2. **吃满 32 个 ZMM 寄存器**：在 $14 \times 32$ 微核中，用 28 个 ZMM 寄存器锁死输出子块 `C`（14 行 × 2 向量 = 448 个 FP32 累加器），仅留 4 个 ZMM 交替做 `B` 的连续向量加载与 `A` 的标量广播——把 L1d 加载指令减少 `14×`，完全藏住 4-cycle FMA 延迟，将单核算力推向 85%–92% 理论峰值！
    3. **启用 Transparent/Explicit 2 MB HugePages**（`madvise(MADV_HUGEPAGE)`）：使 64 项 dTLB 的覆盖范围从区区 `256 KB` 跃升至 **`128 MB`**，一举解决大模型权重表的页表遍历开销。
  - **防回归工程门禁**：① CI 基准测试强制覆盖 2 的幂次与素数维度（如 `4096` vs `4099`）并校验 `Achieved GFLOPS / Peak >= 75%` 与 `Effective BW >= 75% DDR5 Peak`；② 结构体加 `static_assert(alignof(T) >= 64)`；③ 生产 K8s 开启 `TopologyManager: single-numa-node` 并在启动阶段自检 `numastat` 节点均衡度。

</details>
