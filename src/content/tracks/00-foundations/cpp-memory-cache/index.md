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

> **章节定位**：PyTorch/NumPy 帮我们隐藏了内存地址，但到了 AI Infra 核心战场——理解 `Stride`、写 Triton/CUDA 算子、做 Shared Memory Tiling 与 Global Memory Coalescing 时，底层遵循的完全是同一套物理法则：**存储器层次结构与局部性原理**。本章用最小够用的 C++ 子集把这层窗户纸彻底捅破。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

想象你在厨房做菜（**CPU 算力极快**），但大冰柜在楼下地下室（**主存 DRAM 很慢**），你手边只有一块很小的料理台（**L1 缓存极快但很小**），而且每次下楼必须**一整箱搬 16 颗土豆**上来（**64 字节缓存行 Cache Line** = 16 个 `float32`）：

- **按行读矩阵（顺手拿同一箱）**：你下楼搬一箱 16 颗土豆上来，顺着切完这 16 颗才再下一次楼——搬运次数缩减到 **1/16**！
- **按列读矩阵（跨箱挑着拿）**：第 1 箱只切 1 颗就扔掉，再跑下楼搬第 100 箱切 1 颗……**93.75% 的搬运全是白干**，大厨 99% 的时间都耗在跑楼梯上。
- **分块计算（Tiling）**：既然料理台放不下整间冰柜，就把大矩阵切成刚好放进料理台的小方块，在手边反复用完再换下一块。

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

**进入本节前记住这 3 个词**：
1. **缓存行（64B Cache Line）**：CPU 每次从内存搬数据的最小打包单位（16 个 `float32`），顺着读才能吃满带宽。
2. **步长（Stride）**：二维/多维张量压扁成一维内存时，每一维跳一格要跨过多少元素；末尾维步长为 `1` 才是连续内存。
3. **分块（Tiling）**：把大矩阵切成能塞进高速缓存的小块反复算，让一次慢速搬运支撑 $B$ 倍计算量（CPU 缓存与 GPU Shared Memory 通用铁律）。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

近三十年来，处理器算力增长了上万倍，而主存（DRAM）访问延迟只改善了不到 10 倍——这就是计算机体系结构中著名的 **存储墙（Memory Wall）**。以一台现代 x86-64 服务器/台式机 CPU 为例，各级存储的容量与访问延迟存在跨越两个数量级的断层：

- **寄存器（Registers）**：几百字节，延迟 `~0.3 ns`（1 cycle）
- **L1 Data Cache（每核私有）**：`32–48 KB`，延迟 `~1 ns`（4 cycles），带宽 `~200–400 GB/s/核`
- **L2 Cache（每核私有）**：`512 KB–2 MB`，延迟 `~4 ns`（12–14 cycles）
- **L3 Cache（多核共享）**：`16–64 MB`，延迟 `~15 ns`（40–50 cycles）
- **主存 DRAM**：数十~数百 GB，延迟 `~80–100 ns`（200–300 cycles），带宽仅 `~40–100 GB/s`

这种数量级断层直接制造了三个惊人的性能悬崖：

1. **同一套数学，10×–50× 的真实速度差**：同样计算 $1024 \times 1024$ 的矩阵乘法（$2.15 \times 10^9$ 次浮点运算），把三重循环从 `i-j-k` 改为 `i-k-j` 再加上分块（Tiling），单核性能就能从 `~1.5 GFLOPS` 飙升到 `~20–50+ GFLOPS`。算法时间复杂度都是 $O(N^3)$，差别全在 Cache 命中率。
2. **非连续访存浪费 93.75% 内存带宽**：CPU 与主存交换数据的最小单位是 **64 Byte Cache Line**（16 个 `float32`）。按列遍历大矩阵时，每次只用取回的 64 字节里的 4 字节，其余 60 字节还没用到就被踢出缓存。
3. **多线程反而更慢（False Sharing 伪共享）**：两个线程各自累加属于自己的独立变量，仅仅因为这两个 `int64` 在内存里挨着、落入同一条 64B Cache Line，就会触发核间缓存一致性协议（MESI）剧烈乒乓失效，多线程吞吐反而不如单线程。

```mermaid
flowchart TD
    CORE["CPU Core (ALU / AVX2 / AVX-512 SIMD)"]
    L1["L1d Cache (32-48 KB, ~1 ns / 4 cycles)"]
    L2["L2 Cache (512 KB-2 MB, ~4 ns / 14 cycles)"]
    L3["L3 Shared Cache (16-64 MB, ~15 ns / 45 cycles)"]
    DRAM["Main Memory DRAM (GBs, ~80-100 ns / 250 cycles)"]

    CORE <-->|"Registers / 256-512 bit Vector"| L1
    L1 <-->|"64B Cache Line (16 x fp32)"| L2
    L2 <-->|"64B Cache Line"| L3
    L3 <-->|"Stride-1: 100% Line Utilized vs Stride-N: 6.25% Utilized"| DRAM
```

## 2. 核心原理深挖

### 2.1 C++ 最小够用内存模型：连续布局、对齐与 RAII

读懂 PyTorch C++（ATen）与 CUDA 代码不需要啃完 C++20 全家桶，但必须对内存布局有精确到字节的直觉：

- **栈（Stack）vs 堆（Heap）**：局部变量在栈上分配，LIFO 移动栈指针仅 1 条指令，空间有限（通常 `1–8 MB`）；大张量缓冲区通过 `std::vector<float>` / `new[]` / `aligned_alloc` 分配在堆上，底层是一段**物理/虚拟地址严格连续的字节流**。
- **值传递 vs 引用/指针传递**：对 `std::vector` 做值传递会触发整块堆内存深拷贝；高性能代码一律使用 `const T&` 或裸指针 `const float* __restrict__`（`__restrict__` 承诺指针无别名冲突，让编译器放心把数据缓存在寄存器并向量化）。
- **结构体对齐（Alignment）与填充（Padding）**：CPU 访问自然对齐地址（如 8 字节 `double` 位于 8 的整数倍地址）才能单次完成。编译器会自动插入 Padding 字节：

```cpp
struct BadLayout  { char a; double b; char c; }; // sizeof = 24 Bytes (浪费 14B Padding!)
struct GoodLayout { double b; char a; char c; }; // sizeof = 16 Bytes (仅 6B Padding)
```

- **RAII（资源获取即初始化）**：在构造函数中申请内存/锁/CUDA Stream，在析构函数中确定性释放（如 `std::unique_ptr`、`std::lock_guard`）。PyTorch 底层的 `c10::intrusive_ptr` 和 `CUDAStreamGuard` 全靠 RAII 防止异常路径下的显存与锁泄漏。

### 2.2 多维张量的扁平映射：Row-Major、Shape 与 Stride

计算机主存与 GPU 显存本质上都是**一维字节数组**，不存在硬件层面的“二维数组”。一个 $D$ 维张量由 `base_ptr`、`storage_offset` $o$、`shape` $(N_0, \dots, N_{D-1})$ 和 `stride` $(s_0, \dots, s_{D-1})$ 唯一刻画，任意坐标的元素线性偏移量为：

$$
\text{offset}(i_0, i_1, \dots, i_{D-1}) = o + \sum_{k=0}^{D-1} i_k \cdot s_k
$$

对于 C/C++/PyTorch 默认的 **Row-Major（行主序）** 连续张量，最后一维在内存中相邻，步长递归定义为：

$$
s_{D-1} = 1, \qquad s_k = \prod_{m=k+1}^{D-1} N_m
$$

例如 `shape = (3, 4)` 的矩阵，Row-Major 步长为 `stride = (4, 1)`，逻辑位置 `(i, j)` 映射到 `i * 4 + j`。对它做 `transpose(0, 1)` 时，框架**零字节搬运**，仅仅把元数据改成 `shape = (4, 3), stride = (1, 4)`——此时最后一维步长变成 4，丧失了步长为 1 的连续空间局部性，这正是后续 `.contiguous()` 必须真实拷贝数据的根源。

### 2.3 64B Cache Line、组相联冲突与伪共享（False Sharing）

现代 x86-64 与 ARM 服务器 CPU 的 Cache Line 大小通常为 **64 Bytes**（恰好装下 16 个 `float32` 或 32 个 `bf16`）。由此衍生出三条决定算子性能的铁律：

1. **空间局部性与硬件预取（Hardware Prefetcher）**：当内层循环按步长 1 访问 `A[i * N + j]`（`j++`），首次访问 `j=0` 触发 Cache Miss 拉入 64B 后，紧接着 `j=1..15` 全部 L1 命中；同时硬件预取器识别出固定步长模式，提前把下一条 Cache Line 预加载到 L1/L2，几乎完全隐藏 80 ns 的 DRAM 延迟。
2. **2 的幂次步长冲突失效（Set-Associativity Conflict Miss）**：L1d Cache 通常是 8 路或 12 路组相联（如 `32 KB / 64 B / 8 ways = 64 sets`，低 12 位地址决定索引与页内偏移）。当按列遍历宽度为 `N = 4096`（行字节跨度 $16\text{ KB} = 2^{14}$，低 12 位全相同）的矩阵时，所有行的同一列全部映射到**同一个 Cache Set**，导致 8 路瞬间挤爆、Cache 容量形同虚设，性能比 `N = 4099` 还慢数倍！
3. **伪共享（False Sharing）**：在多核并行累加时，如果核 0 写 `counter[0]`、核 1 写 `counter[1]`，二者虽逻辑无关却落在同一条 64B Cache Line 中。根据 MESI 缓存一致性协议，核 0 每次写前必须将核 1 的整条 Cache Line 置为 `Invalid` 并通过互联总线拉取独占权，核 1 紧接着反抢，造成 `~40–100 cycles/次` 的剧烈缓存颠簸。工程标准解法是用 `alignas(64)` 把每线程独立状态对齐到不同 Cache Line，或先在局部寄存器变量累加完毕再一次性写回。

### 2.4 分块矩阵乘（Tiled GEMM）与 CPU → GPU 的直觉迁移

对于矩阵乘法 $C_{M \times N} = A_{M \times K} B_{K \times N}$（总计算量 $2MNK$ FLOPs），三种 CPU 实现的性能差距触目惊心：

| 实现方案 | 内层循环访问模式（`A / B / C`） | 空间/时间局部性 | SIMD 向量化友好度 | 典型单核实测量级（$N=1024$） |
| :--- | :--- | :--- | :--- | :--- |
| **朴素 `i-j-k`** | `A[i][k]` 连续，**`B[k][j]` 跨行步长 $N$**，`C[i][j]` 寄存器 | `B` 每次迭代几乎全 Miss | 差（需 gather 或归约） | ~1–2 GFLOPS（基准 1×） |
| **循环重排 `i-k-j`** | `A[i][k]` 寄存器标量，**`B[k][j]` 与 `C[i][j]` 双双步长 1** | 完美空间局部性 + 硬件预取 | 极佳（AVX FMA 广播乘加） | ~10–25 GFLOPS（~10×） |
| **分块 Tiled `i-k-j`** | 划分为 $B \times B$ 小块常驻 L1/L2，块内 `i-k-j` | 同时最大化空间与时间局部性 | 极佳 + 极低 L2/DRAM 流量 | ~25–50+ GFLOPS（~20×+） |

分块（Tiling / Blocking）背后的第一性原理是**提高数据复用率（Data Reuse）与算术强度（Arithmetic Intensity）**。若将三个 $B \times B$ 的子块同时装入 L1d（满足 $3 B^2 \cdot \text{sizeof}(\text{float}) \le C_{\text{L1}}$，对 32 KB L1 可取 $B \approx 32\text{–}64$），每从低速内存加载一次 $B^2$ 个元素，会在高速缓存内参与 $B^3$ 次乘加计算，使主存访存量缩减 $B$ 倍：

$$
\text{DRAM Traffic}_{\text{tiled}} \approx \frac{2MNK}{B} \cdot \text{sizeof}(\text{float}) \implies \text{Data Reuse Factor} = \Theta(B)
$$

> **通往 GPU / CUDA 的桥梁**：你在这里掌握的每一个概念都能 1:1 映射到后续 GPU 阶段——CPU 的 **64B Cache Line 连续访问** 对应 GPU 的 **Warp 合并访存（128B/32B Coalescing）**；CPU 的 **L1/L2 Tiling** 对应 GPU 的 **Shared Memory (SRAM) Tiling（CUTLASS / FlashAttention 核心）**；CPU 的 **AVX FMA 向量寄存器** 对应 GPU 的 **Tensor Core MMA 指令**。

## 3. 工程实战与最小可运行代码

下面是一份零外部依赖的 C++17 基准程序（`cache_gemm_bench.cpp`），同时完成两大实测：（1）$4096 \times 4096$（64 MB > L3）大矩阵行遍历 vs 列遍历；（2）$1024 \times 1024$ GEMM 在 `i-j-k`、`i-k-j` 与 `Tiled (B=64)` 下的 GFLOPS 与精度校验。

编译与运行命令：
- Linux / WSL2 / MinGW：`g++ -O3 -march=native -std=c++17 cache_gemm_bench.cpp -o cache_gemm_bench && ./cache_gemm_bench`
- Windows MSVC：`cl /O2 /arch:AVX2 /std:c++17 cache_gemm_bench.cpp && cache_gemm_bench.exe`

```cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// === Benchmark 1: 64B Cache Line 行遍历 vs 列遍历 ===
void bench_row_vs_col(int N) {
    std::vector<float> M(static_cast<size_t>(N) * N, 1.0f);
    volatile double sink = 0.0; // volatile 防止编译器将整段循环优化掉

    auto t0 = Clock::now();
    double sum_row = 0.0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) sum_row += M[static_cast<size_t>(i) * N + j];
    double ms_row = elapsed_ms(t0);
    sink = sum_row;

    t0 = Clock::now();
    double sum_col = 0.0;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) sum_col += M[static_cast<size_t>(i) * N + j];
    double ms_col = elapsed_ms(t0);
    sink = sum_col;

    std::printf("[Row vs Col %dx%d] Row: %7.2f ms | Col: %7.2f ms | Ratio: %.2fx (sum=%.0f)\n",
                N, N, ms_row, ms_col, ms_col / ms_row, static_cast<double>(sink));
}

// === Benchmark 2: GEMM i-j-k vs i-k-j vs Tiled ===
void gemm_ijk(const float* A, const float* B, float* C, int N) {
    std::fill(C, C + static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < N; ++k) acc += A[i * N + k] * B[k * N + j]; // B 跨行跳步 N
            C[i * N + j] = acc;
        }
}

void gemm_ikj(const float* A, const float* B, float* C, int N) {
    std::fill(C, C + static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            const float a_ik = A[i * N + k]; // 标量驻留寄存器，内层循环连续扫 B 与 C
            const float* b_row = &B[k * N];
            float* c_row = &C[i * N];
            for (int j = 0; j < N; ++j) c_row[j] += a_ik * b_row[j];
        }
}

void gemm_tiled(const float* A, const float* B, float* C, int N, int BS) {
    std::fill(C, C + static_cast<size_t>(N) * N, 0.0f);
    for (int ii = 0; ii < N; ii += BS)
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS)
                for (int i = ii; i < std::min(ii + BS, N); ++i)
                    for (int k = kk; k < std::min(kk + BS, N); ++k) {
                        const float a_ik = A[i * N + k];
                        const float* b_row = &B[k * N];
                        float* c_row = &C[i * N];
                        for (int j = jj; j < std::min(jj + BS, N); ++j) c_row[j] += a_ik * b_row[j];
                    }
}

int main() {
    bench_row_vs_col(4096);
    bench_row_vs_col(4099); // 打破 2 的幂次步长冲突，对比列遍历耗时变化！

    const int N = 1024;
    std::vector<float> A(N * N), B(N * N), C_ref(N * N), C_test(N * N);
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
        std::printf("[GEMM %-12s] %8.2f ms | %6.2f GFLOPS | max_err=%.2e\n", name, ms, gflops, max_err);
    };

    run("i-j-k", [&] { gemm_ijk(A.data(), B.data(), C_ref.data(), N); }, false);
    run("i-k-j", [&] { gemm_ikj(A.data(), B.data(), C_test.data(), N); }, true);
    for (int bs : {16, 32, 64, 128}) {
        char label[32];
        std::snprintf(label, sizeof(label), "tiled-%d", bs);
        run(label, [&] { gemm_tiled(A.data(), B.data(), C_test.data(), N, bs); }, true);
    }
    return 0;
}
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **CSAPP 第 6 章**、Ulrich Drepper 的经典长文（*What Every Programmer Should Know About Memory*）、**`bojieli/ai-infra-book`**（存储层次与局部性定量视角）、**`CMU 10-414 / 714`（Needle）**、**`srush/Tensor-Puzzles`** 以及 **`siboehm/SGEMM_CUDA`** 融通在一起，底层其实只讲两件彼此咬合的事：**逻辑视图的零拷贝代数（Stride Algebra）** 与 **物理内存的分级分块复用（Hierarchical Tiling）**。

1. **逻辑与物理的彻底解耦（`Tensor-Puzzles` × `CMU 10-414`）**：
   - `Tensor-Puzzles` 用 21 道禁止循环的广播谜题训练你的第一反应：**绝大多数张量重排（转置、切片、广播、滑窗）本质只是改写元数据 `(offset, shape, stride)`，而非搬运字节**。例如把长度 $N$ 的向量扩展为 $N \times N$ 矩阵，仅仅是把广播维的 `stride` 设为 `0`，内存增长为 $0$ 字节。
   - 但 `CMU 10-414` 马上给出硬币的另一面：一旦步长不再满足末尾维 $s_{D-1}=1$，硬件预取与 SIMD/合并访存立刻失效；此时框架必须在进入计算密集算子前做显式 **Compactification（紧凑化重排）**，用一次 $O(N^2)$ 的线性带宽代价，换取后续 $O(N^3)$ GEMM 几十倍的缓存命中收益。
2. **存储层次与算术强度的跨硬件同构（`bojieli/ai-infra-book` × `CSAPP` × `SGEMM_CUDA`）**：
   - `bojieli/ai-infra-book` 强调，无论在 CPU 还是 GPU 上，优化算子都遵循同一个定量不等式——让片上工作集的数据复用率（算术强度 $\text{AI} = \text{FLOPs}/\text{Bytes}$）跨过硬件 Roofline 拐点。对 $B \times B$ 分块矩阵乘，片上每加载 $2B^2$ 个元素可完成 $2B^3$ 次浮点运算，即 $\text{AI}_{\text{tile}} = \frac{2B^3}{2B^2 \cdot \text{sizeof}(\text{dtype})} = \frac{B}{\text{sizeof}(\text{dtype})}$。
   - 当分块把访存从低速主存（DRAM/HBM）搬进高速片上存储（L1/SRAM）后，**下一层瓶颈必然立刻转移到更靠近 ALU 的那一档**（L1 → 向量寄存器，或 Shared Memory → CUDA 线程寄存器）。这就是 CPU 与 GPU 高性能 GEMM 优化路径呈现出惊人 1:1 对称性的根本物理原因：

| 优化维度 | CPU 侧实现（`CSAPP` / `Needle` / `flame`） | GPU 侧严格对应（`siboehm/SGEMM_CUDA`） | 攻克的同一物理瓶颈 |
| :--- | :--- | :--- | :--- |
| **最小传输粒度对齐** | `i-j-k` → `i-k-j`（内层步长 1 吃满 64B Cache Line） | Kernel 1 → **Kernel 2（Global Memory Coalescing）**（32 线程连续访问凑齐 128B 事务） | 消除非连续访存 93.75% 带宽浪费 |
| **片上高速缓存分块** | L1/L2 `gemm_tiled`（$3B^2 \cdot 4 \le C_{\text{L1}}$） | **Kernel 3（Shared Memory Blocking）**（$B_M \times B_K$ / $B_K \times B_N$ 装入 SRAM） | 把主存/HBM 流量压缩 $\Theta(B)$ 倍 |
| **寄存器级微核复用** | `Needle AlignedDot` / `flame MMult_4x4`（累加器驻留 AVX 寄存器） | **Kernel 4 & 5（1D/2D Blocktiling）**（单线程用寄存器算 $8 \times 8$ 输出子块） | 把 L1/Shared Memory 读带宽再降 $8\times$ |
| **宽向量加载指令** | AVX2/AVX-512 256/512-bit 对齐向量加载 + `__restrict__` | **Kernel 6（`float4` 128-bit Vectorized Load）** | 减少发射指令条数、拉满总线位宽 |
| **硬件索引冲突规避** | `N=4096` 改 `N=4099` 打破 L1 组相联 Conflict Miss | Shared Memory 行尾 `+1` Padding 或 Swizzle 消除 32-Bank Conflict | 消除 2 的幂次步长引发的硬件槽位碰撞 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `CMU 10-414 / 714`（Needle C++ NDArray 后端）：从 Strided View 到对齐分块微核
- **关键模块路径**：
  - `python/needle/backend_ndarray/ndarray.py`（`NDArray` 视图层：`permute`、`broadcast_to`、`reshape`、`compact`）
  - `src/ndarray_backend_cpu.cc`（`Compact`、`Matmul`、`MatmulTiled`、`AlignedDot`）
- **核心机制与工程取舍**：
  1. **多维步长紧凑化（`Compact`）**：当 `NDArray` 经过任意次切片、转置或广播后调用 `.compact()`，C++ 后端维护一个长度为 `ndim` 的坐标计数器数组，按 `out[cnt++] = a[offset + sum(idx[d] * strides[d])]` 单趟遍历，把任意非连续视图压平为严格 Row-Major 的连续数组。PyTorch 的 `.contiguous()` 底层走的正是这套逻辑。
  2. **块主序布局 + `AlignedDot` 微核**：Needle 的 `MatmulTiled` 并未停留在朴素三重分块循环，而是要求输入预先重排为 4D 块主序 `(m/TILE, n/TILE, TILE, TILE)`（默认 `TILE = 8`），使每个 $8 \times 8$ 子块内部完全连续；在核心点积函数 `AlignedDot(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out)` 中，显式写入 `__builtin_assume_aligned(a, TILE * ELEM_SIZE)` 搭配 `__restrict__`。这一工程技巧直接向 GCC/Clang 做出<strong>“无指针别名 + 32 字节严格对齐”</strong>双重承诺，迫使编译器生成零标量收尾的纯 AVX2 FMA 向量指令序列。

#### 2. `srush/Tensor-Puzzles`：用 21 道题固化零拷贝 View Algebra
- **关键模块路径**：`Tensor Puzzles.ipynb`（21 道题覆盖 `outer`、`triu`、`cumsum`、`roll`、`compress`、`scatter_add`、`sequence_mask` 等）。
- **核心思想拆解**：
  - 题目严禁使用任何 `for` 循环与高级现成算子，只允许 `arange`、`where`、切片和广播。例如构造上三角掩码 `triu` 时，用 `arange(j)[None, :] >= arange(j)[:, None]` 将两个长度 $j$ 的 1D 视图广播为 $(1, j)$ 与 $(j, 1)$（`stride=(0, 1)` 与 `(1, 0)`）直接做比较——整个构造逻辑与你在后续 Triton 里写 Causal Attention Mask `offs_m[:, None] >= offs_n[None, :]` **完全同构**！
  - 这套训练的真正工程红利在于：写 PyTorch/Triton 代码时，你会本能地检查“这一步是不是只改了 stride、有没有意外触发 `.contiguous()` 隐式拷贝”。

#### 3. `flame/how-to-optimize-gemm` 与 `siboehm/SGEMM_CUDA`：阶梯式逼近硬件峰值
- **CPU 侧关键路径**：`flame/how-to-optimize-gemm` 中的 `src/MMult_4x4_3.c` → `MMult_4x4_15.c`（GotoBLAS 思路：外层分块适配 L2/L3 + **Packing** 将非连续面板拷贝为连续微面板消除 TLB/Cache Conflict Miss + 4×4 Register Micro-kernel）。
- **GPU 侧桥接路径**：`siboehm/SGEMM_CUDA` 中的 `src/kernels/1_naive.cuh` → `6_kernel_vectorize.cuh`。
  - 在 `1_naive.cuh` 中，作者故意把相邻 `threadIdx.x` 映射到矩阵的行索引 `x`，导致同一 Warp 内 32 个线程在读取 `A` 时跨行跳步、写 `C` 时按列跳步（与本节 CPU `i-j-k` 犯了完全一样的错误！）。
  - 仅在 `2_kernel_global_mem_coalescing.cuh` 中把 `threadIdx.x` 交换映射到列索引 `y` 实现合并访存，吞吐立刻飙升 **~6×**；随后 `3_kernel_shared_mem_blocking.cuh` 引入 Shared Memory Tile 复用，再由 `5_kernel_2D_blocktiling.cuh` 引入线程级 $8 \times 8$ 寄存器分块，在 RTX A6000 上从最初不到 `3%` 的 cuBLAS 性能一路逼近 `> 90%`！

### 4.3 工程规范、经典基准与跨阶段衔接

本节点背后的理论奠基是 **Goto & van de Geijn（ACM TOMS 2008, *Anatomy of High-Performance Matrix Multiplication*）** 与 **Ulrich Drepper（2007, *What Every Programmer Should Know About Memory*）** 共同确立的访存工程铁律：

- **必须牢记的四条量化基准线**：
  1. **64B Cache Line 空间利用率公式**：连续步长 1 访问 `float32` 时，理论最低 L1 Cache Miss 率为 $4 / 64 = 6.25\%$；一旦列遍历步长 $\ge 16$ 个 `float32`，Miss 率跃升至 $100\%$。
  2. **L1/L2 分块尺寸估算准则**：对 L1d 容量 $C_{\text{L1}}$（常见 `32–48 KB`），三工作块同时驻留需满足 $3 B^2 \cdot \text{sizeof}(\text{dtype}) \le 0.7 \cdot C_{\text{L1}}$（留出关联度冲突余量），对应 `float32` 约 $B \in [32, 48]$；面向 L2（`512 KB–2 MB`）则取 $B \in [128, 256]$。
  3. **多核并发缓存行隔离**：跨线程高频写变量必须按 `alignas(64)`（C++17 `std::hardware_destructive_interference_size`）隔离，或优先在线程私有寄存器累加完毕后单次归约写回，杜绝 MESI 伪共享乒乓。
  4. **编译器基准防失真规范**：C++ 性能微基准必须开启 `-O3 -march=native` 并将累加结果写入 `volatile` 槽位或打印输出，否则 DCE（死代码消除）会让基准结果退化为虚假 `0 ns`。
- **跨阶段精准衔接**：
  - **紧接下一跳（同阶段框架层）**：进入 [pytorch-internals](/notes/00-foundations/pytorch-internals/)，把本节手算的 `offset + sum(i_k * stride_k)` 映射到 PyTorch 真实的 `c10::TensorImpl`、`UntypedStorage` 与 `.view()`/`.reshape()`/`.expand()` 零拷贝行为。
  - **直通阶段 3（GPU 硬件建模）**：进入 [gpu-architecture](/notes/03-ai-infra-basics/gpu-architecture/)，对照本节的 `L1/L2/L3/DRAM` 延迟与带宽阶梯，直接建立 GPU `Registers → Shared Memory (SRAM) → L2 → HBM` 四级层次与 Warp 合并访存模型。
  - **直通阶段 4（手写高性能 CUDA GEMM）**：在 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) 中，本节的 CPU `gemm_tiled`、2 的幂次冲突失效与寄存器微核将完整演化为 Shared Memory Tiling、2D Register Tiling、Swizzle 消 Bank Conflict 与异步双缓冲流水线。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **经典教材 / 长文** | *CSAPP*（3rd Ed）Ch. 6 & Ulrich Drepper *Memory* | 组相联 Cache Set 映射、2 的幂次冲突失效、MESI 一致性与伪共享实验 | [cpumemory.pdf](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf) |
| **开源书** | `bojieli/ai-infra-book` | 跨 CPU/GPU 存储层次定量视角、Cache Line 局部性与算术强度 Roofline 衔接 | [github.com/bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| **公开课 / 标杆源码** | `CMU 10-414 / 714`（Needle C++ Backend） | Strided `NDArray` 视图与 `Compact` 紧凑化、`MatmulTiled` + `AlignedDot` 对齐向量微核 | [dlsyscourse.org](https://dlsyscourse.org/) |
| **交互谜题库** | `srush/Tensor-Puzzles` | 21 道零循环张量广播/视图代数题，固化 `stride=0` 与多维偏移直觉 | [github.com/srush/Tensor-Puzzles](https://github.com/srush/Tensor-Puzzles) |
| **标杆源码** | `flame/how-to-optimize-gemm` | GotoBLAS 渐进式单核 GEMM 优化（Packing + 4×4 寄存器分块 + SIMD） | [github.com/flame/how-to-optimize-gemm](https://github.com/flame/how-to-optimize-gemm) |
| **标杆源码** | `siboehm/SGEMM_CUDA` | Kernel 1–6 逐步演示 CPU Cache Line/Tiling 如何 1:1 迁移到 GPU 合并访存与 Shared Memory | [github.com/siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) |

## 5. 知识掌握清单
- [ ] 熟记 L1/L2/L3/DRAM 容量与访问延迟量级，能用第一性原理解释存储墙（Memory Wall）
- [ ] 能手工计算任意 C++ `struct` 的字节对齐与 Padding，理解 AoS vs SoA 内存布局优劣
- [ ] 能写出任意 $D$ 维张量由 `shape`/`stride`/`storage_offset` 到一维物理偏移的精确公式
- [ ] 能用 64B Cache Line 与硬件预取器定量解释大矩阵按行遍历 vs 按列遍历 5×–20× 的性能差距
- [ ] 能解释 `N=4096`（2 的幂次步长）下为何还会叠加组相联缓存冲突失效（Conflict Miss）
- [ ] 理解多核 MESI 缓存一致性下伪共享（False Sharing）成因及 `alignas(64)` 修复手段
- [ ] 能推导 Tiled GEMM 如何把主存流量降低 $\Theta(B)$ 倍，并合理估算适合 L1/L2 的 Tile Size
- [ ] 能清晰阐述 CPU Cache Tiling 与后续 GPU Shared Memory Tiling 的数学与访存同构性

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 Python 零编译器依赖，跨平台可跑）**：打开 [`./labs/exercise.py`](./labs/exercise.py) 动手实现 64B Cache Line 组相联模拟器、张量 Stride 偏移计算、2D 分块 GEMM 缓存命中率评估与伪共享（False Sharing）检测器，运行 `python scripts/run-labs.py --node cpp-memory-cache` 验证通关；运行 `--mode bugs` 可直观看见 2 的幂次步长冲突失效与伪共享陷阱（详见 [`./labs/README.md`](./labs/README.md)）。

### Lab 1：行/列遍历、冲突失效与硬件性能计数器实测
- **目标文件**：`./labs/cache_stride_lab.cpp` 与 `./labs/cache_report.md`
- **操作步骤**：
  1. 编译运行第 3 节代码，对比 `N=4096` 与 `N=4099` 两种尺寸下行遍历与列遍历的耗时倍率。
  2. 在 Linux（原生或支持 PMU 的环境）用 `perf stat -e cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-load-misses ./cache_stride_lab` 分别采集行遍历与列遍历的硬件缓存失效数；若在 WSL2 无硬件 PMU，可改用 `valgrind --tool=cachegrind` 精确模拟 L1/LL Miss 率。
  3. 用 64B Cache Line 公式计算理论最小 Miss 次数 $\frac{N^2 \times 4}{64}$，与工具实测值对比写入报告。
- **预期观察**：`N=4096` 时按列遍历通常比按行慢 `6×–20×`；改成 `N=4099` 后列遍历往往明显变快（消除了组相联冲突失效）；行遍历 L1 Miss 率约 `~6.25%`（每 16 个 float 仅 Miss 1 次），列遍历接近 `100%`。
- **常见踩坑**：忘记加 `-O3` 会让循环指令本身成为瓶颈掩盖缓存差异；加了 `-O3` 又忘记用 `volatile` 接收累加结果会导致编译器直接把整个基准循环优化成 0 ns。

### Lab 2：GEMM 循环重排、Tile Size 扫描与伪共享复现
- **目标文件**：`./labs/gemm_and_false_sharing.cpp`
- **操作步骤**：
  1. 对 $N=1024$ 与 $N=1536$ 矩阵扫描 Tile Size $B \in \{8, 16, 32, 64, 128, 256\}$，绘制“Tile Size vs GFLOPS”曲线，找出本机 CPU 的最优分块拐点并结合本机 L1d/L2 容量（Linux 查 `lscpu | grep cache`）解释原因。
  2. 新增一段 2 线程实验：线程 0 和线程 1 各自循环累加 $2 \times 10^8$ 次，对比 `struct Shared { std::atomic<long> a, b; }` 与 `struct Padded { alignas(64) std::atomic<long> a; alignas(64) std::atomic<long> b; }` 的实测耗时差。
- **预期观察**：`i-k-j` 相比 `i-j-k` 提速 `6×–15×`；Tiled GEMM 在 $B=32\text{–}64$ 附近达到峰值（过大时 3 个工作块溢出 L1/L2，性能回落）；伪共享实验中加了 `alignas(64)` 后耗时通常缩短 `3×–8×`。
- **常见踩坑**：在未加 `-march=native` 时编译器只生成老旧 SSE 指令而不启用 AVX2/FMA，导致 `i-k-j` 无法发挥完整向量化收益。

## 7. 过关自检题（含折叠参考要点）

1. **同样是 $O(N^3)$ 的三重循环矩阵乘法，为什么仅仅把内层循环从 `i-j-k` 改成 `i-k-j` 就能提速近十倍？**

<details>
<summary>参考思路与关键要点</summary>

- 在行主序存储下，`i-j-k` 最内层循环变量是 `k`：`A[i][k]` 是步长 1 连续访问，但 `B[k][j]` 每次迭代跨过一整行（步长 $N \times 4\text{ B}$）。当 $N=1024$ 时，每步跳跃 `4 KB`，取回的 64B Cache Line 里只用到 1 个 `float`，其余 15 个全被浪费，且硬件预取失效。
- 改为 `i-k-j` 后，最内层循环变量变成 `j`：`A[i][k]` 提升为循环外标量驻留寄存器，`B[k][j]` 与 `C[i][j]` **双双变为步长 1 连续流式访问**，一条 64B Cache Line 内的 16 个 `float` 利用率达 100%，硬件预取全速命中，同时编译器可以自动生成 AVX2/AVX-512 向量 FMA 指令并行计算 8–16 路浮点乘加。

</details>

2. **什么是伪共享（False Sharing）？多线程各自修改两个完全独立的相邻 `int64` 计数器，为什么会互相拖慢数倍？如何根治？**

<details>
<summary>参考思路与关键要点</summary>

- 多核 CPU 维护缓存一致性（如 MESI 协议）的最小粒度不是单个变量，而是整条 **64B Cache Line**。
- 当两个相邻的 8 字节计数器落在同一条 64B Cache Line 时，Core 0 写入 `counter[0]` 必须先向总线广播使 Core 1 私有 L1 中该整行失效（Invalidate）；紧接着 Core 1 写 `counter[1]` 又触发 Cache Miss 并反过来踢掉 Core 0 的副本。两个核心陷入高频“缓存行乒乓（Cache Line Ping-Pong）”，每次写入被迫退化为 L3/跨核总线延迟。
- **根治方案**：(1) 用 `alignas(64)`（或 C++17 `std::hardware_destructive_interference_size`）将每线程计数器填充隔离到独立 Cache Line；(2) 更优做法是在线程私有栈局部变量/寄存器里完成累加，循环结束后再合并一次。

</details>

3. **为什么大矩阵按列遍历时，矩阵宽度 $N=4096$ 往往比宽度更大的 $N=4099$ 反而更慢？**

<details>
<summary>参考思路与关键要点</summary>

- 现代 CPU L1d Cache 通常是 8 路或 12 路组相联结构，Cache Set 索引由内存地址的特定低位比特决定（如 32 KB 8 路缓存中，每路大小为 `4 KB = 2^{12}`，地址每隔 `4 KB` 映射到同一个 Set）。
- 当 `N=4096` 且元素为 4 字节 `float` 时，相邻两行同一列的地址差为 `16 KB`（正好是 `4 KB` 的整数倍），这意味着列遍历访问的所有元素全部碰撞进**同一个 Cache Set**，超过 8 个元素就开始互相驱逐（Conflict Miss），等效缓存瞬间退化到仅剩几百字节。
- 而 `N=4099` 打破了 2 的幂次对齐，地址均匀分散到所有 Cache Set，充分利用了整块 L1/L2 容量。在高性能计算中，有时会刻意给矩阵行尾加少量 Padding（如 Leading Dimension 偏移）来规避此现象（GPU Shared Memory 避免 Bank Conflict 也是完全相同的道理！）。

</details>

4. **CPU 分块矩阵乘（Tiled GEMM）与后续 GPU Shared Memory Tiling（及 FlashAttention 分块）在数学和访存目标上有什么完全一致的本质？**

<details>
<summary>参考思路与关键要点</summary>

- **完全一致的物理目标**：绕过“低速大容量存储（CPU DRAM / GPU HBM）”的带宽墙，把工作集切分成能完全放进“高速小容量片上存储（CPU L1/L2 / GPU Shared Memory & Registers）”的小块（Tile）。
- **完全一致的数学本质**：利用矩阵加法结合律，把大矩阵内积拆分为若干 $B \times B$ 小块乘加的累加；每从慢速内存加载 $O(B^2)$ 数据，在片上高速存储里反复复用完成 $O(B^3)$ 次计算，从而将算术强度（FLOPs / Byte）提高 $\Theta(B)$ 倍，把算子从 Memory-Bound 推向 Compute-Bound。

</details>

5. **在 C++ 中编写高性能张量算子时，函数签名里的 `const float* __restrict__` 和 `std::vector` 的值传递分别意味着什么？**

<details>
<summary>参考思路与关键要点</summary>

- 如果按值传递 `std::vector<float> A`，每次调用都会在堆上重新分配内存并完整拷贝整个张量，带来致命的延迟和内存翻倍；必须通过 `const std::vector<float>&` 或指针视图传递。
- 在底层算子循环中，编译器默认必须保守假设指针 `A`、`B`、`C` 在内存上可能重叠（Pointer Aliasing），因此每次修改 `C[j]` 后可能不敢把 `A[i][k]` 留在寄存器里，也不敢自动展开 SIMD 向量化。加上 `__restrict__`（C99 `restrict`）向编译器承诺各指针指向互不重叠的内存区间，是触发激进向量化与寄存器提升的关键优化提示。

</details>
