---
id: cuda-gemm-opt
title: CUDA 归约与 GEMM
titleEn: CUDA Reduction & GEMM
stage: 算子显存层
stageEn: Kernels & Memory
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [gpu-architecture, roofline-arithmetic]
status: todo
deliverable: 在单卡/LeetGPU 完成 CUDA 并行归约与 Shared Memory Tiled GEMM，消除 Bank Conflict 并测 GFLOPS
---

# CUDA 归约与 GEMM

> **为什么要学**：Triton 帮你屏蔽了线程块内调度与 Shared Memory 布局，但要真正理解高性能算子库（cuBLAS / CUTLASS / FlashInfer）逼近硬件屋顶线的底层机制，并打穿 AI Infra 面试高频的“手撕 CUDA 算子”环节，必须亲手把 **Parallel Reduction** 和 **Tiled + Register-Blocked GEMM** 调到极致。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：手写高性能 CUDA 矩阵乘的秘诀就是“层层囤货 + 错峰取货”——把数据先搬到片上共享内存（SMEM）、再囤进线程贴身寄存器里反复复用，同时用 `+1` 列偏移彻底避免 32 人同时堵在同一个储物柜门口。
- **生活类比**：假设 32 个工人在 **32 个并排的储物柜（Bank 0–31）** 里取零件。如果图纸按每行 32 格整齐摆好，大家横向读一行时，0 号拿 0 号柜、1 号拿 1 号柜……一拍同时完成；可一旦要**竖着读同一列**，0 号、32 号、64 号……全挤在 **0 号储物柜**门口排长队，32 个人被迫排队拿 32 轮（**32-way Bank Conflict**）！天才又朴素的解法是：每行故意多留 1 个空位变成 **33 格（`tile[32][33]`）**，瞬间第 0、1、2… 人自动错开到 0、1、2… 号柜，零排队一拍取完！
- **15 行零依赖可跑玩具**（1 秒亲眼验证 `tile[32][32]` 32 路大堵车 vs `tile[32][33]` 零冲突）：

```python
from collections import Counter

def bank_conflict_way(stride):
    # 32 个线程竖着读取第 0 列：第 tx 个线程访问偏移 tx * stride，映射到 32 个 Bank
    banks = [(tx * stride) % 32 for tx in range(32)]
    return max(Counter(banks).values()), len(set(banks))

for name, stride in [("无 Padding tile[32][32]", 32), ("+1 Padding tile[32][33]", 33)]:
    way, active = bank_conflict_way(stride)
    print(f"{name} -> 最大冲突路数 = {way:>2}-way | 同时干活的 Bank = {active:>2}/32")

# 顺便看并行树形归约：1024 个数串行加要 1023 步，折半树形只要 log2(1024) = 10 步！
n, steps = 1024, 0
while n > 1: n //= 2; steps += 1
print(f"1024 元素树形归约仅需 {steps} 轮折半合并！")
```

- **进入本节前记住这 3 个词**：
  1. **Bank Conflict（存储体冲突）**：32 个线程撞进同一个 Shared Memory Bank 取不同地址，被迫排队串行；
  2. **Tiling（分块复用）**：先从 HBM 搬一块进 SMEM，再搬一小块进寄存器，把每字节数据榨干几十倍；
  3. **Warp Shuffle**：同 Warp 32 个线程直接隔空互传寄存器数据，绕过 Shared Memory 与同步屏障。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：只要把矩阵放进 Shared Memory，就一定能跑出接近 cuBLAS 的高算力。 | 仅做 $32\times 32$ SMEM Tiling 只能消除 Global Memory 带宽墙（实测常卡在 **15%–25% cuBLAS**）；不配合 **2D Register Tiling（外积复用）**，内层循环每做 1 条 `FFMA` 仍需发射 2 条 `LDS` 指令，算力会被 SMEM 发射与读延迟彻底卡死。 |
| **误区 2**：SM Occupancy（活跃 Warp 占用率）必须拉到 100%，Kernel 速度才能达到最快。 | 高性能 GEMM 常常刻意只跑 **25%–50% Occupancy**！因为每个线程保留 100–128 个寄存器做 $8\times 8$ 寄存器外积（高 ILP 指令级并行），单线程内就能发出几十条独立 `FFMA` 隐藏延迟，其收益远超强行压低寄存器数换取 100% Occupancy（反而引发频繁 SMEM 读或寄存器溢出）。 |
| **误区 3**：在 Ampere/Ada/Hopper 显卡上直接拿手写 FP32 SGEMM 和 PyTorch `A @ B` 比，跑不到 20% 一定是自己写烂了。 | PyTorch 在较新 GPU 上默认可能开启 **TF32 Tensor Core**（`allow_tf32=True`），其理论峰值远超纯 FP32 CUDA Core！公平比对纯 FP32 算子前必须先执行 `torch.backends.cuda.matmul.allow_tf32 = False`（同理 cuBLAS FP32 模式）。 |
| **误区 4**：在条件分支 `if (row < M)` 里调用 `__syncthreads()` 只要逻辑没错就很安全。 | 致命死锁陷阱！`__syncthreads()` 要求**整个 Thread Block 内所有线程**必须共同抵达同一屏障指令；只要边界块里哪怕 1 个越界线程提前绕过了该分支，整个 Block 就会在硬件上永久挂死（CUDA Hang）。正确写法是把边界判断放在内存读/写处（越界补 `0.0f`），让全部线程无条件走完所有屏障。 |
| **误区 5**：既然 2D Register Tiling 越大数据复用越高，把微块设到 $T_M=T_N=16$ 就能轻松反超 cuBLAS。 | 单个 CUDA 线程的硬件寄存器硬上限是 **255 个 32-bit 寄存器**；仅 $16\times 16$ 累加器就需 256 个寄存器，直接触发灾难性的 **Register Spilling（溢出到慢速 Local Memory / HBM）**，性能瞬间腰斩甚至暴跌 70%。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

以一块典型的单卡 **RTX 4090**（FP32 峰值 $82.6\text{ TFLOPS}$，GDDR6X 显存带宽 $1.008\text{ TB/s}$）与数据中心 **H100 SXM**（FP32 $67\text{ TFLOPS}$ / BF16 Tensor Core $989\text{ TFLOPS}$，HBM3 $3.35\text{ TB/s}$）为例，计算其 FP32 Roofline 拐点（Ridge Point）：

$$
\text{AI}_{\text{ridge}}^{\text{4090, FP32}} = \frac{82.6 \times 10^{12}}{1.008 \times 10^{12}} \approx 81.9\text{ FLOPs/Byte}
$$

再看一个朴素（Naive）的 $M=N=K=4096$ 单精度矩阵乘（SGEMM，$C = AB$）：总浮点运算量为 $2MNK = 137.4\text{ GFLOPs}$，但每个线程计算 $C[i,j]$ 的内积时，每做 1 次 FMA（$2\text{ FLOPs}$）都要直接从 Global Memory 读 1 个 `float` 的 $A[i,k]$ 和 1 个 `float` 的 $B[k,j]$（共 $8\text{ Bytes}$），其算术强度仅有：

$$
\text{AI}_{\text{naive}} = \frac{2K}{8K} = 0.25\text{ FLOPs/Byte} \ll 81.9\text{ FLOPs/Byte}
$$

这意味着 Naive SGEMM **99.7% 的时间都在等显存**，在 RTX 4090 上实测通常只有 $0.3 \sim 1.5\text{ TFLOPS}$（不到 `cuBLAS` 的 3%）。要突破内存墙，必须把数据沿着 GPU 存储金字塔逐级搬运并最大化复用：

```mermaid
flowchart LR
    HBM["Global Memory / HBM (~1-3.35 TB/s, ~400 cycles)"] -->|"128B 合并访存 (Coalescing)"| L2["L2 Cache (~5-12 TB/s, ~200 cycles)"]
    L2 -->|"Block Tile 分块搬运"| SMEM["Shared Memory / 32 Banks (~19 TB/s, ~25 cycles)"]
    SMEM -->|"Padding / Swizzle 零冲突读取"| REG["Register File (~256 KB/SM, ~1 cycle)"]
    REG -->|"2D Thread Tiling 外积复用"| CORE["FP32 CUDA Cores / Tensor Cores"]
```

## 2. 核心原理深挖

### 2.1 Global Memory Coalescing（合并访存）与 128B 事务模型

GPU 的最小调度执行单元是 **Warp（32 个连续线程）**。当一个 Warp 发射 `LDG` 全局内存读取指令时，硬件访存单元（LSU）会把 32 个线程请求的地址合并成若干个 **32B Sector / 128B Cache Line** 事务。

- **合并访问（Coalesced）**：假设线程 `lane_id`（$0 \dots 31$）访问 `float` 数组 `ptr[base + lane_id]`（且 `base` 对齐 32 元素），32 个线程共需 $32 \times 4 = 128\text{ Bytes}$，仅触发 **1 次 128B 显存事务**，带宽利用率 100%。
- **跨步访问（Strided）**：在 Naive GEMM 中，若误把 `row = blockIdx.x * blockDim.x + threadIdx.x`、把 `col` 映射到 `threadIdx.y`，则同 Warp 内 32 个线程的 `row` 连续、但访问行主序矩阵 $C[\text{row}, \text{col}]$ 和 $A[\text{row}, k]$ 时相邻线程地址间隔 $N \times 4\text{ Bytes}$。32 个地址落入 32 条不同 Cache Line，瞬间放大为 **32 次独立内存事务**，有效带宽直接跌至 $\frac{1}{32}$！
- **黄金法则**：始终让 `threadIdx.x` 对应最内层连续内存维度（即列索引 `col`），保证同 Warp 读取 $B[k, \text{col}]$ 与写回 $C[\text{row}, \text{col}]$ 完全合并。

### 2.2 Shared Memory 32-Bank 映射与 Bank Conflict 数学消除

为了实现线程块（Thread Block）内的数据共享，每个 SM 配有高速片上 Shared Memory（如 Ampere/Ada/Hopper 每 SM 最高 $100 \sim 228\text{ KB}$）。硬件将 Shared Memory 按 **4 Bytes（32-bit Word）** 交错切分为 **32 个独立 Bank**：

$$
\text{bank\_id}(\text{byte\_addr}) = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32
$$

在同一个时钟周期内，如果同 Warp 的 32 个线程访问的 32 个地址落在不同的 Bank（或访问同一个地址触发硬件 Broadcast），只需 **1 个事务**；若 $k$ 个线程访问**同一 Bank 的不同地址**，就会发生 **$k$-way Bank Conflict**，硬件被迫串行化为 $k$ 次发射，延迟扩大 $k$ 倍。

考虑经典的矩阵分块 `__shared__ float tile[32][32]`：
- **按行读** `tile[0][tid]`：地址偏移 $0, 1, \dots, 31$ 个 `float`，$\text{bank\_id} = \text{tid} \bmod 32$，32 个 Bank 满打满算，**0 冲突**。
- **按列读** `tile[tid][0]`：相邻线程元素间距为 $32$ 个 `float`（$128\text{ B}$），映射到：

  $$
  \text{bank\_id} = (32 \cdot \text{tid}) \bmod 32 = 0 \quad (\forall\, \text{tid} \in [0, 31])
  $$

  全部 32 个线程撞在 Bank 0 上，造成最恶劣的 **32-way Bank Conflict**！
- **Padding 消除法**：仅需多开 1 列，声明为 `__shared__ float tile[32][33]`。此时按列读元素间距变为 $33$：

  $$
  \text{bank\_id} = (33 \cdot \text{tid}) \bmod 32 = (32 \cdot \text{tid} + \text{tid}) \bmod 32 = \text{tid} \bmod 32
  $$

  因为 $\gcd(33, 32) = 1$，32 个线程完美错开到 32 个不同 Bank，冲突彻底归零！
- **现代 Swizzle 消除法（CUTLASS / FlashAttention）**：Padding 会破坏 16B 对齐（阻碍 `float4` / `ldmatrix`）且浪费空间。现代算子改用按位异或映射 $\text{col}' = \text{col} \oplus \text{row}$（或块粒度 XOR Swizzle），既零额外空间又支持 128-bit 向量化加载。

### 2.3 Parallel Reduction（并行归约）优化阶梯与 Warp Shuffle

归约（如 `Sum` / `Max`，Softmax 和 LayerNorm 的核心原语）属于典型的 **Memory-Bound 算子**（每读 1 个 `float` 只做 1 次加法，$\text{AI} = 0.25$），其理论极限是打满 GPU HBM 峰值带宽。Mark Harris 经典优化阶梯：

1. **交错寻址（Interleaved Addressing）**：`if (tid % (2 * s) == 0)` —— 同 Warp 内奇数/偶数线程走不同分支产生 **Warp Divergence**，且整数取模极慢。
2. **顺序寻址（Sequential Addressing）**：跨度 `s` 从 `blockDim.x / 2` 每次右移减半，`if (tid < s) sdata[tid] += sdata[tid + s]` —— 活跃线程集中在低号 Warp，彻底消除分支发散与 Bank Conflict。
3. **加载时先归约（Grid-Stride Loop）**：让每个线程先在寄存器中循环累加多个 Global 元素，使发射的 Block 数量适中且减少一半以上同步开销。
4. **Warp Shuffle（`__shfl_down_sync`）**：当归约规模缩至 32 线程以内（同属一个 Warp），直接通过寄存器交换指令在线程间传递数据，**零 Shared Memory 访问、零 `__syncthreads()` 同步**：
   - 一个包含 1024 线程（32 个 Warp）的 Block，先各 Warp 内做 5 步 Shuffle（`offset = 16, 8, 4, 2, 1`）；
   - 仅由每个 Warp 的 `lane 0` 把结果写入 32 元素的 `__shared__ float warp_sums[32]`；
   - 同步 1 次后，由 Warp 0 再做 1 次 5 步 Shuffle 即得整块最终结果。

### 2.4 CUDA GEMM 优化阶梯与多级数据复用数学

按照 Simon Boehm 经典 SGEMM 路线，每一级优化本质上都在**提升更低层级存储器的算术强度**：

| 优化版本 | 关键技术 | Global 访存复用倍数 | SMEM 访存复用倍数 | 典型实测（% cuBLAS） | 核心瓶颈转移 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| V1 Naive | `row = tid.x` 非合并 | $1\times$ | — | ~1% – 2% | Global 非合并事务雪崩 |
| V2 Coalesced | `col = tid.x` 合并访存 | $1\times$ | — | ~8% – 12% | Global 带宽打满（$\text{AI}=0.25$） |
| V3 SMEM Tiled | $B_M=B_N=B_K=32$ 分块 | $32\times$ | $1\times$ | ~15% – 22% | **SMEM 指令与带宽受限** |
| V4 1D Thread Tile | 每线程算 $T_M=8$ 个元素 | $64\times$ | $\sim 2\times$ | ~35% – 45% | `Bs` 仍在频繁读 SMEM |
| V5 2D Register Tile | 每线程算 $T_M \times T_N$ 微块（如 $8\times 8$） | $128\times$ | $\frac{T_M T_N}{T_M+T_N} = 4\times$ | ~65% – 78% | 标量 `LDG` 发射与寄存器压力 |
| V6 Vectorize + DB | `float4` 向量化 + 双缓冲预取 | $128\times$ | $4\times$ | ~85% – 93% | 接近 FP32 发射与指令调度极限 |

重点推导 **V3 → V5 的关键飞跃**：
- 在 V3（$32\times 32$ SMEM Tiling）中，每个 Block 读入 $2 \times 32^2$ 个 `float`（$8\text{ KB}$），做 $2 \times 32^3$ 次 FLOPs，Global 算术强度从 $0.25$ 暴涨 $32\times$ 到 $8\text{ FLOPs/Byte}$。但内层循环每做 1 次 `FFMA`（$2\text{ FLOPs}$），仍要发 2 条 `LDS` 指令从 Shared Memory 读 $8\text{ B}$，导致算力单元被 Shared Memory 读延迟和指令发射卡死。
- 引入 **2D Register Tiling**：让每个线程维护 $T_M \times T_N$ 个寄存器累加器 `acc[TM][TN]`。内层 $k$ 循环每一步只需从 SMEM 加载 $T_M$ 个 `A` 元素到 `regA[TM]`、$T_N$ 个 `B` 元素到 `regB[TN]`，即可在寄存器内直接完成 $T_M \times T_N$ 次外积（Outer Product）FMA！此时 Shared Memory 的算术强度为：

$$
\text{AI}_{\text{smem}} = \frac{2 \cdot T_M T_N}{4 \cdot (T_M + T_N)} = \frac{T_M T_N}{2(T_M + T_N)}\text{ FLOPs/Byte}
$$

当 $T_M = T_N = 8$ 时，每个线程只需加载 $8+8=16$ 个 `float`，就能连续发射 $64$ 条 `FFMA`，Shared Memory 访存量骤降 **4 倍**，彻底解放 FP32 算力管线（注意每线程寄存器数上限为 255，过大 $T_M, T_N$ 会触发 Register Spilling 溢出到 Local Memory 反而变慢）。

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

以在 **RTX 4090（128 SM，纯 FP32 峰值 $82.6\text{ TFLOPS}$，GDDR6X 带宽 $1008\text{ GB/s}$，每 SM 65,536 个 32-bit 寄存器，每 SM 最多 100 KB SMEM）** 上运行 **$M=N=K=4096$ 纯 FP32 SGEMM** 为例，逐层精算 Roofline 上限、数据复用与 SM 硬件资源账本：

1. **总计算量与硬件 Roofline 屋顶**
   - 总 FLOPs = $2 M N K = 2 \times 4096^3 = \mathbf{137.44\text{ GFLOPs}}$；
   - 理论纯 FP32 算力下限：$137.44\text{ GFLOPs} / 82.6\text{ TFLOPS} = \mathbf{1.664\text{ ms}}$；
   - 算术强度拐点：$\text{AI}_{\text{ridge}} = 82.6 / 1.008 = \mathbf{81.9\text{ FLOPs/Byte}}$。

2. **三级优化的访存量与算术强度跃迁核算**
   - **V2（仅 Global 合并访存，无 SMEM）**：每线程计算 1 个 $C[i,j]$ 读 $4096$ 个 $A$ 与 $4096$ 个 $B$（$32\text{ KB}$），全矩阵总 Global 读流量高达 $4096^2 \times 32\text{ KB} = \mathbf{536.9\text{ GB}}$！即便 GDDR6X 100% 满载也需 $536.9 / 1008 = \mathbf{532.6\text{ ms}}$（折算仅 $0.26\text{ TFLOPS}$——实际因 L2 缓存命中一部分约跑 $3\text{–}8\text{ TFLOPS}$）。
   - **V3（$B_M=B_N=B_K=32$ SMEM Tiling）**：Grid 共 $(4096/32)^2 = 16,384$ 个 Block，每个 Block 沿 $K$ 迭代 $128$ 次，每次加载 `As[32][32]` + `Bs[32][32]` = $8\text{ KB}$；全矩阵 Global 流量骤降 $32\times$ 至 **$16.78\text{ GB}$**（$\text{AI}_{\text{gmem}} = 137.44 / 16.78 = \mathbf{8.19\text{ FLOPs/B}}$），但内层每条 `FFMA`（2 FLOPs）仍配 2 条 `LDS.32`（8 B），$\text{AI}_{\text{smem}} = \mathbf{0.25\text{ FLOPs/B}}$，被 SMEM 彻底锁死在 ~14–18 TFLOPS。
   - **V5/V6（$B_M=B_N=128, B_K=8, T_M=T_N=8$，每 Block $16\times 16 = 256$ 线程 + `float4`）**：
     - Grid = $(4096/128)^2 = 1,024$ 个 Block（恰为 128 SM 的整数倍 $8\text{ Wave}$，无尾部 Wave Quantization 浪费！）；
     - 每 Block 每步 $K$-tile 加载 `As[8][128]` + `Bs[8][128]` = $8\text{ KB}$，全矩阵 Global 流量再降 $4\times$ 至 **$4.19\text{ GB}$**（$\text{AI}_{\text{gmem}} = \mathbf{32.8\text{ FLOPs/B}}$，叠加 L2 复用已彻底摆脱 HBM 带宽墙！）；
     - 寄存器外积复用：每线程每步 `LDS` 读 `regA[8]` + `regB[8]` = $64\text{ B}$，执行 $8 \times 8 = 64$ 条 `FFMA`（$128\text{ FLOPs}$），$\text{AI}_{\text{smem}} = 128 / 64 = \mathbf{2.0\text{ FLOPs/B}}$（直接抬升 **$8\times$**！）。

3. **SM 硬件资源账本与 Occupancy 校验**
   - **寄存器预算**：每线程 `acc[8][8]`（64）+ `regA[8]`（8）+ `regB[8]`（8）+ 双缓冲预取与索引（~28）$\approx \mathbf{108\text{ regs/thread}}$（远低于 255 上限，**0 字节 Register Spilling**！）；每 Block 需 $256 \times 108 = 27,648\text{ regs}$ $\Rightarrow$ 每 SM 最多常驻 $\lfloor 65536 / 27648 \rfloor = \mathbf{2\text{ Blocks/SM}}$（512 线程/SM，理论 Occupancy = $512 / 1536 = \mathbf{33.3\%}$）；
   - **SMEM 预算**：双缓冲需 $2 \times 8\text{ KB} = 16\text{ KB/Block}$ $\Rightarrow$ 2 Blocks 仅占 $32\text{ KB} \le 100\text{ KB/SM}$，充裕无瓶颈；
   - **Bank Conflict 核验**：写入转置后的 `As[8][128]` 若不处理，跨步读写可能撞 Bank；采用 XOR Swizzle（`col' = col ^ row`）或每行 `+4` float Padding（保持 16B 对齐兼容 `float4`），`ncu` 实测 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum = 0`，实测冲上 **62–72 TFLOPS（~85%–93% cuBLAS FP32）**！

### 2.6 CUDA 算子与 GEMM 编程路线决策树及权衡矩阵

```mermaid
flowchart TD
    START["矩阵乘 / 融合算子开发需求"] --> Q1{"是否为标准稠密 GEMM 或常见融合 (GEMM+Bias+GELU)?"}
    Q1 -->|"是"| CUBLAS["首选 cuBLAS / cuBLASLt (官方 Epilogue 融合)<br/>零开发成本直接吃满 95%+ 硬件峰值"]
    Q1 -->|"否 (自定义量化 / 非标准累加 / 特殊 Attention)"| Q2{"是否属于 Memory-bound 逐元素/归约 或 中等复杂度自定义算子?"}
    Q2 -->|"是"| TRITON["首选 OpenAI Triton<br/>Python 高效开发, 自动处理 Coalescing 与常规流水"]
    Q2 -->|"否 (Compute-bound 压榨 Hopper/Blackwell 极限)"| Q3{"需要细粒度 Warp Specialization / TMA / FP8-FP4 非标缩放?"}
    Q3 -->|"是 (快速研究/定制微内核)"| TKDG["选用 ThunderKittens (16x16 Tile C++) 或 DeepGEMM 轻量 JIT<br/>~100-300 行直驱 PTX WGMMA + TMA"]
    Q3 -->|"是 (全架构企业级通用算子库)"| CUTLASS["选用 CUTLASS / CuTe 布局代数<br/>完整覆盖 SM80-SM100 与跨架构 Epilogue 模板"]
```

| 维度 | Raw CUDA C++ | OpenAI Triton | ThunderKittens / DeepGEMM | CUTLASS / CuTe |
| :--- | :--- | :--- | :--- | :--- |
| **代码量（高性能 GEMM）** | 250–600 行 | 60–100 行 | 100–300 行 | 800–3000 行模板 |
| **编译速度** | 秒级 | 秒级（JIT） | 秒级（轻量 JIT） | 分钟级（模板实例化重） |
| **Hopper TMA/WGMMA 掌控** | 需手写内联 PTX | 编译器黑盒生成 | **原生一等公民封装** | 完整支持（学习曲线陡） |
| **最适合的工程定位** | 面试手撕、理解硬件微架构、定制归约 | 80% 业务自定义融合算子主力 | 前沿 FP8/FP4/Attention 极限突破 | 生产级通用 BLAS/引擎底座 |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：手写 2D Register Tiled SGEMM 在 A100 上只跑出 PyTorch `A @ B` 的 16%，反复调参一周毫无起色
- **现场症状**：工程师按 Simon Boehm 教程一步步写完 V6（`float4` + 2D Register Tiling + Padding），实测达到 `15.5 TFLOPS`；但拿 `torch.matmul(A, B)` 当基线一跑竟有 `98 TFLOPS`，以为自己写的 Kernel 存在重大 Bug 卡在 16%。
- **排查根因**：A100 的纯 FP32 CUDA Core 理论峰值本来就只有 **`19.5 TFLOPS`**！他的 `15.5 TFLOPS` 实际上已经达到了惊人的 **79.5% 纯 FP32 硬件峰值**；而 PyTorch 的 `torch.matmul` 默认在 Ampere 上开启了 **TF32 Tensor Core**（峰值 `156 TFLOPS`），拿标量 FP32 去跟 Tensor Core 硬拼闹了大乌龙！
- **根治方案**：建立严格基准纪律——比对纯 FP32 CUDA Core 必须显式设置 `torch.backends.cuda.matmul.allow_tf32 = False`；若要冲刺 100+ TFLOPS，则必须切换到 `wmma`/`mma.sync`/`wgmma` Tensor Core 路径。

#### 事故二：Tiled GEMM 在 $K=512$ 单元测试全绿，放大到 $K=4096$ 线上训练偶发精度崩塌
- **现场症状**：自定义 CUDA GEMM 跑 $512\times 512$ 与 cuBLAS 误差 `< 1e-4`；但接入真实模型跑到 $K=4096$ 时，每次运行结果都不确定，大约 15% 的元素误差飙到 `> 5.0`。
- **排查根因**：典型的 **缺失第二个 `__syncthreads()` 造成 SMEM 读写数据竞争（WAR Hazard）**！内层 $K$-tile 计算完后，快的 Warp 还没等慢的 Warp 读完当前轮的 `As`/`Bs`，就冲进下一轮循环往 `As`/`Bs` 覆写了下一块数据。$K=512$ 时由于 Block 调度碰巧步调一致掩盖了竞争，放大 $K$ 后不同 Warp 遭遇不同内存延迟立刻暴露。
- **根治方案**：① 在每个 $K$-tile 加载之后与计算之后**成对放置 `__syncthreads()`**（除非使用 Double Buffering 交替写 `buf[stage ^ 1]`）；② 上线前强制使用 `compute-sanitizer --tool racecheck ./test_gemm` 扫出全部 SMEM 竞争。

#### 事故三：为了进一步减少 SMEM 访存，把微块从 $T_M=T_N=8$ 激进扩大到 $12\times 12$，TFLOPS 反跌 62%！
- **现场症状**：按理论公式，$12\times 12$ 的 $\text{AI}_{\text{smem}}$ 比 $8\times 8$ 又高了 50%；结果编译完一跑，RTX 4090 上吞吐反而从 65 TFLOPS 断崖跌到 24 TFLOPS。
- **排查根因**：`nvcc --ptxas-options=-v` 一行揭晓真相：`Used 255 registers, 192 bytes spill stores, 192 bytes spill loads`！累加器 `144` + 缓存与双缓冲临时寄存器直接击穿 255 单线程硬上限，导致内层循环每轮都在反复把累加器 **Spill 写回并读出慢速 Local Memory（HBM/L1）**。
- **根治方案**：① 每次修改分块参数必看 `ptxas -v` 的 `spill stores/loads`（生产红线必须严格为 `0 bytes`）；② 使用 `__launch_bounds__(256, 2)` 引导编译器平衡寄存器与最小驻留 Block 数，将微块稳定锁定在 $T_M=T_N=8$ 或通过 Autotune 在无溢出合法空间内寻优。

**CUDA 内核诊断 3 条黄金命令**：
```bash
# 1. 编译期立即检查每线程寄存器数、SMEM 用量与是否发生 Register Spilling
nvcc -O3 -arch=sm_89 --ptxas-options=-v gemm.cu -o gemm
# 2. 检测 Shared Memory 竞态与全局内存越界（消灭幽灵随机错）
compute-sanitizer --tool racecheck ./gemm
# 3. Nsight Compute 一键采集 Bank Conflict、合并访存率与 Stall 原因
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,launch__registers_per_thread python sgemm_2d_tile_demo.py
```

## 3. 工程实战与最小可运行代码

下面两段代码均通过 `torch.utils.cpp_extension.load_inline` 内联编译，可在任意单张 NVIDIA GPU 上直接运行并对比基准。

### 代码一：Warp Shuffle 并行归约（Grid-Stride + 零 SMEM 冲突）

```python
# save as: warp_reduction_demo.py
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <cuda_runtime.h>
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}
__global__ void block_reduce_sum_kernel(const float* __restrict__ x, float* __restrict__ out, int N) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x, idx = blockIdx.x * blockDim.x + tid, stride = blockDim.x * gridDim.x;
    float sum = 0.0f;
    for (int i = idx; i < N; i += stride) sum += x[i];   // Grid-Stride 隐藏访存延迟
    sum = warp_reduce_sum(sum);                           // 第一级：Warp 内寄存器直传
    int lane = tid & 31, warp_id = tid >> 5;
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    sum = (tid < ((blockDim.x + 31) >> 5)) ? warp_sums[lane] : 0.0f;
    if (warp_id == 0) {                                   // 第二级：Warp 0 最终归约
        sum = warp_reduce_sum(sum);
        if (lane == 0) atomicAdd(out, sum);
    }
}
torch::Tensor launch_reduce_sum(torch::Tensor x) {
    auto out = torch::zeros({1}, x.options());
    int N = x.numel(), threads = 256, blocks = min((N + threads * 4 - 1) / (threads * 4), 1024);
    block_reduce_sum_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}
"""
mod = load_inline(name="warp_reduce_mod", cpp_sources="torch::Tensor launch_reduce_sum(torch::Tensor x);",
                  cuda_sources=cuda_src, functions=["launch_reduce_sum"])

if __name__ == "__main__":
    N = 1 << 24  # 64 MB
    x = torch.randn(N, device="cuda", dtype=torch.float32)
    assert torch.allclose(mod.launch_reduce_sum(x).squeeze(), x.sum(), rtol=1e-4, atol=1e-2)
    for _ in range(10): mod.launch_reduce_sum(x)
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(100): mod.launch_reduce_sum(x)
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / 100.0
    print(f"Warp Shuffle Reduce OK | {ms:.4f} ms | Effective BW = {(N * 4)/(ms * 1e-3)/1e9:.1f} GB/s")
```

### 代码二：Shared Memory + 2D Register Tiled SGEMM（零 Bank Conflict + 合并写回）

```python
# save as: sgemm_2d_tile_demo.py
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <cuda_runtime.h>
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4; // 16x16 = 256 threads/block
__global__ void sgemm_2d_tiled(const float* __restrict__ A, const float* __restrict__ B,
                               float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BK][BM + 1], Bs[BK][BN + 1];     // +1 Padding 规避 Bank Conflict
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * blockDim.x + tx;
    int row_base = blockIdx.y * BM, col_base = blockIdx.x * BN;
    float acc[TM][TN] = {0.0f}, regA[TM], regB[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < (BM * BK) / 256; ++i) {      // 256 线程协作搬运 As 与 Bs
            int lin = tid + i * 256;
            int ar = lin / BK, ac = lin % BK, br = lin / BN, bc = lin % BN;
            As[ac][ar] = (row_base + ar < M && k0 + ac < K) ? A[(row_base + ar) * K + k0 + ac] : 0.0f;
            Bs[br][bc] = (k0 + br < K && col_base + bc < N) ? B[(k0 + br) * N + col_base + bc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {                   // 外积复用：8 次 LDS 换 16 次 FMA
            #pragma unroll
            for (int m = 0; m < TM; ++m) regA[m] = As[k][ty + m * 16];
            #pragma unroll
            for (int n = 0; n < TN; ++n) regB[n] = Bs[k][tx + n * 16]; // 连续跨步 = 1，零 Bank 冲突
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n) acc[m][n] = fmaf(regA[m], regB[n], acc[m][n]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = row_base + ty + m * 16;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int gc = col_base + tx + n * 16;             // 同 Warp 相邻 tx 地址连续，合并写回 C
            if (gr < M && gc < N) C[gr * N + gc] = acc[m][n];
        }
    }
}
torch::Tensor launch_sgemm(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    sgemm_2d_tiled<<<dim3((N+BN-1)/BN, (M+BM-1)/BM), dim3(16, 16)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    return C;
}
"""
mod = load_inline(name="sgemm_2d_mod", cpp_sources="torch::Tensor launch_sgemm(torch::Tensor A, torch::Tensor B);",
                  cuda_sources=cuda_src, functions=["launch_sgemm"])

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False  # 关闭 TF32 公平对比纯 FP32
    M = N = K = 2048
    A, B = torch.randn(M, K, device="cuda"), torch.randn(K, N, device="cuda")
    print("Max abs diff:", (mod.launch_sgemm(A, B) - A @ B).abs().max().item())
    def tflops(fn, iters=30):
        for _ in range(5): fn()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        for _ in range(iters): fn()
        e.record(); torch.cuda.synchronize()
        return 2.0 * M * N * K / (s.elapsed_time(e) / iters * 1e-3) / 1e12
    tc, tb = tflops(lambda: mod.launch_sgemm(A, B)), tflops(lambda: A @ B)
    print(f"2D Tiled SGEMM: {tc:.2f} TFLOPS | cuBLAS: {tb:.2f} TFLOPS ({100*tc/tb:.1f}% cuBLAS)")
```

**预期定量输出对照表（RTX 4090 / 纯 FP32 关闭 TF32 / $M=N=K=4096$ & 归约 $N=2^{24}$）**：

| 算子版本 | 核心指标 | 实测预期区间 (RTX 4090) | 硬件效率 / 占比 | 主导瓶颈诊断 |
| :--- | :--- | :---: | :---: | :--- |
| **Reduce V1** (交错寻址 SMEM) | Effective BW | $180\text{–}280\text{ GB/s}$ | 18%–28% HBM | Warp Divergence + 取模开销 |
| **Reduce V3** (Grid-Stride + Warp Shuffle) | Effective BW | **$780\text{–}900\text{ GB/s}$** | **78%–90% HBM** | 逼近 GDDR6X 物理读带宽极限 |
| **SGEMM V1** (Naive `row=tid.x`) | FP32 TFLOPS | $0.8\text{–}1.5\text{ TFLOPS}$ | ~1.5% cuBLAS | 32× 非合并 Global 事务雪崩 |
| **SGEMM V2** (Coalesced `col=tid.x`) | FP32 TFLOPS | $5.5\text{–}8.5\text{ TFLOPS}$ | ~10% cuBLAS | HBM 带宽墙（$\text{AI}=0.25$） |
| **SGEMM V3** ($32\times 32$ SMEM Tile) | FP32 TFLOPS | $12\text{–}17\text{ TFLOPS}$ | ~20% cuBLAS | SMEM `LDS` 读延迟与发射墙 |
| **SGEMM V5** (本文 `BM=BN=64, TM=TN=4`) | FP32 TFLOPS | **$32\text{–}45\text{ TFLOPS}$** | **~50%–62% cuBLAS** | 标量 `LDG` 指令多、块尺寸较小 |
| **SGEMM V6+** (`BM=BN=128, TM=TN=8, float4, DB`) | FP32 TFLOPS | **$60\text{–}70\text{ TFLOPS}$** | **~85%–93% cuBLAS** | 逼近 FP32 发射与 cuBLAS 上限 |

**CUDA 算子研发上线前 8 项工程检查清单**：
1. 性能计时严格使用 `torch.cuda.Event(enable_timing=True)` + Warmup + `torch.cuda.synchronize()`，杜绝测到异步 CPU Launch 虚高速度；
2. 对比纯 FP32 CUDA 算子与 PyTorch 时务必显式设置 `allow_tf32 = False`；
3. 检查每条全局内存读取与写回是否让 `threadIdx.x` 对应连续列维，确认 `ncu` 合并度接近 100%；
4. 用 `ptxas -v` 验证 `spill stores = 0 bytes` 且 `spill loads = 0 bytes`，杜绝隐性 Register Spilling；
5. 对非 2 次幂或任意边界尺寸（如 $M=1003, N=2049, K=517$）做边界越界单测，并跑 `compute-sanitizer --tool memcheck` 与 `racecheck`；
6. 确认所有 `__syncthreads()` 均位于全 Block 一致可达的控制流外，绝不放在依赖 `threadIdx` 的早退分支中；
7. 使用 `float4`（128-bit 向量化）前校验输入张量首地址与主步长（`K`, `N`）均满足 16 字节对齐，不满足时自动回退标量尾处理；
8. 为 Hopper/Blackwell FP8 低精度矩阵乘配置两级 FP32 累加提升或块级缩放测试，核对大 $K$ 维（$K \ge 4096$）下与 FP64 真值的相对误差。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

如果把 **`siboehm/SGEMM_CUDA`**（CUDA Core 标量/向量优化）、**`CMU 10-414 / 714`**（自研框架 Needle 的 CUDA GEMM 后端）、**`GPU MODE`**（CUTLASS / CuTe 布局代数与 Tensor Core MMA）、**`HazyResearch/thunderkittens`**（Tile-centric 抽象）以及 **`deepseek-ai/DeepGEMM`**（Hopper 原生 FP8 WGMMA + TMA）放在同一个硬件坐标系下俯瞰，它们解决的是同一个核心矛盾：**如何沿 `HBM → L2 → SMEM → Register → Compute Pipe` 逐级抬高算术强度、消灭访存与同步气泡，并让数据布局与硬件微架构指令严丝合缝。**

#### 统一视角一：`siboehm/SGEMM_CUDA` 完整 10 级优化阶梯与瓶颈迁移

理解手工 CUDA GEMM 的最佳路径，是完整吃透 Simon Boehm 从 ~300 GFLOPS 推至 93%+ cuBLAS 的 10 步阶梯（外加生产级异步双缓冲），**每一步都精准拆除上一步暴露出的新瓶颈**：

| 阶段 | Kernel 演进 | 核心改动 | 拆除的瓶颈 | 暴露的新瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `1_naive` | `row = tid.x`，每线程算 1 个 $C[i,j]$ | 基线实现（~1–2% cuBLAS） | 同 Warp 跨步访问全局内存，触发 32 次 128B 事务雪崩 |
| **Step 2** | `2_global_mem_coalescing` | `col` 绑定 `threadIdx.x % 32` | 消除非合并访存，128B 事务利用率回升至 100% | HBM 带宽打满，$\text{AI}=0.25$ 远低于算力拐点 |
| **Step 3** | `3_shared_mem_blocking` | $32\times 32$ SMEM Tiling 分块复用 | Global 流量骤降 $32\times$（$\text{AI}_{\text{gmem}} \to 8$） | **SMEM 读延迟与 `LDS` 指令发射墙**（每 1 次 FMA 仍需 2 次 `LDS`） |
| **Step 4** | `4_1D_blocktiling` | $B_M=B_N=64, B_K=8, T_M=8$ | 每线程缓存 1 个 `Bs` 元素做 8 次 FMA，削减 `Bs` SMEM 读 | `As` 依然每步重读，SMEM 压力仍未彻底释放 |
| **Step 5** | `5_2D_blocktiling` | $B_M=B_N=128, B_K=8, T_M=T_N=8$ | 寄存器外积 `regM[8] × regN[8]`，SMEM 读量降为 $\frac{T_M+T_N}{T_M T_N}=\frac{1}{4}$ | 标量 `LDG.32`/`LDS.32` 指令数过多；加载 `As` 时跨步无法向量化 |
| **Step 6** | `6_vectorize` | `float4` (`LDG.128`) + 写入 `As` 时**顺手转置** | 访存指令数砍至 $1/4$；转置后 `As` 按列连续支持 `LDS.128` 向量读 | 转置写/读若不调整布局易触发 SMEM Bank Conflict |
| **Step 7–8** | `7_resolve_bank_conflicts` / `8_extra_cols` | 线性化访存顺序 + Padding（+1/+4 列）或 XOR Swizzle | 彻底消灭 32-Bank 串行化冲突（`Stall Short Scoreboard` 骤降） | 手工写死的 `BM/BN/BK/TM/TN` 未贴合具体芯片 SM 与寄存器配额 |
| **Step 9** | `9_autotune` | 自动化搜索 `(BM, BN, BK, TM, TN, threads)` | 找到 Occupancy 与寄存器微块的最优帕累托平衡点 | Block 内跨 Warp 访问 `As/Bs` 局部性仍不够规整 |
| **Step 10** | `10_warptiling` | 引入第三级 **Warp Tile (`WM × WN`)** + 线程子块步长 | 对齐 Warp 级硬件执行模型，彻底规范 SMEM 广播与寄存器布局（>93% cuBLAS） | GMEM→SMEM 同步加载期间计算管线仍存在周期性停顿 |
| **生产延展** | **Double Buffering / `cp.async`** | 双份 SMEM 缓冲 + Ampere `cp.async` / Hopper TMA 异步拷贝 | 将下一轮 $K$-tile 搬运完全隐藏在当前轮 FMA/MMA 计算之后 | 逼近寄存器/指令发射/Tensor Core 硬件物理上限 |

#### 统一视角二：四大 GPU Kernel 编程范式的抽象层定位

结合 **CMU 10-414/714**、**GPU MODE**、**Triton**（详见前置节点 [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/)）、**ThunderKittens** 与 **DeepGEMM**，现代算子工程清晰分层为四条技术路线：

| 抽象层级 | 代表体系 | 最小编程单元 | 核心优势 | 核心代价 / 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **框架级最小后端** | `CMU 10-414/714` Needle (`ndarray_backend_cuda.cu`) | 线程 / 标量 Tile | 清晰揭示 Autograd 张量 `Compact/Strided` 视图如何下沉到 CUDA GEMM | 教学与理解框架-算子边界为主，不含 Tensor Core 流水 |
| **编译器声明式** | OpenAI Triton | Program Block（自动分片） | 极高开发效率，自动处理 Coalescing、部分 Swizzle 与软件流水 | 难以精细控制 Hopper Warp Specialization、精细寄存器配额与非标准累加 |
| **Tile-centric C++** | **`HazyResearch/thunderkittens`** | **16×16 Register/Shared Tile** | 贴合 Tensor Core 原生 16×16 形态；~100 行可读 CUDA 逼近 FA-3/cuBLAS | 需手写 WarpGroup 调度模板，生态仍在高速演进 |
| **极致模板 / 轻量 JIT** | **CUTLASS/CuTe**（GPU MODE） vs **`deepseek-ai/DeepGEMM`** | Layout 代数 / 原生 PTX `WGMMA` + `TMA` | 榨干硬件最后一滴性能（Hopper FP8、细粒度缩放、Grouped GEMM） | CUTLASS 模板极重编译慢；DeepGEMM 用极简 Python JIT 规避模板膨胀 |

> **LeetGPU 实战闭环**：理解上述层次后，通过在 **LeetGPU** 上限时手写 `Vector Add → Parallel Reduction → Softmax → Tiled GEMM → FlashAttention`，能把 Coalescing、Bank Conflict、Warp Shuffle 与 2D Blocktiling 固化为面试肌肉记忆，再用 [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) 的 `ncu` 计数器逐项核验。

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `deepseek-ai/DeepGEMM`：~300 行核心代码跑赢重型模板库的 Hopper FP8 杰作

- **核心模块路径**：
  - `deep_gemm/include/deep_gemm/fp8_gemm.cuh`（核心 ~300 行 Hopper FP8 Persistent GEMM / Grouped GEMM 内核）
  - `deep_gemm/include/deep_gemm/mma_utils.cuh` & `tma_utils.cuh`（轻量封装 PTX `wgmma` 与 Hopper TMA 异步描述符，完全摒弃重型 CUTLASS Collective 模板）
  - `deep_gemm/jit/compiler.py` & `deep_gemm/jit_kernels/gemm.py`（运行时极简 JIT 编译管线，按 `(N, K, BLOCK_M, BLOCK_N, kNumStages)` 现编现缓存）
- **四大硬核机制与工程取舍**：
  1. **轻量 JIT 消除 C++ 模板爆炸**：传统 CUTLASS 需在离线编译期穷举数百种 `Shape/Stage/Layout` 组合，代码晦涩且编译耗时数十分钟。DeepGEMM 直接把具体矩阵的 `SHAPE_N`、`SHAPE_K`、分块参数作为 JIT 编译期 `constexpr` 注入，让 `nvcc` 彻底做死代码消除与循环展开，核心内核干净到可一口气通读。
  2. **细粒度 FP8 块级缩放（$1\times 128$ 激活 × $128\times 128$ 权重）**：为抑制大模型激活离群值，激活沿 $K$ 维每 128 元素共享 1 个 FP32 Scale $s_A$，权重每 $128\times 128$ 块共享 1 个 Scale $s_B$。由于单轮 $K$-tile 宽度恰好设为 `BLOCK_K = 128`，整轮 WGMMA 内部所有元素共享同一个标量乘积 $s_A \cdot s_B$，**无需在乘法前逐元素反量化**，只需在每轮 $K=128$ 结束后统一乘 1 次标量！
  3. **两级 FP32 累加破解 Hopper Tensor Core 14-bit（FP22）精度漂移**：Hopper `WGMMA` 指令（`wgmma.mma_async.sync.aligned.m64nNk32.f32.e4m3.e4m3`）虽然名义上累加到 FP32 寄存器，但硬件内部乘加树为了面积与功耗实际**将中间尾数截断到了仅约 13–14 bit（俗称 FP22）**！当 $K$ 维很大时（如 7168），连续 WGMMA 会累积明显精度漂移。DeepGEMM 的神来之笔是维护两级累加器：内层仅让 WGMMA 连续累积 1 个 `BLOCK_K=128`（4 条 `m64nNk32` 指令），随即在 **CUDA Core 上用真 FP32 `FFMA` 指令**将内层结果乘以缩放因子 $s_A \cdot s_B$ 后归并进外层高精度 `final_accum` 寄存器——既彻底根治了 FP22 精度误差，又利用 WarpGroup 异步发射把 CUDA Core 的 `FFMA` 提升隐藏在下一组 WGMMA 流水线中！
  4. **TMA Multicast + 非 2 次幂 Block 选型 + 统一 Grouped GEMM**：利用 Hopper Thread Block Cluster 的 TMA 多播（一次 HBM 读同时喂给多个 SM 的 SMEM）降 L2 流量；允许 `BLOCK_N` 取非 2 次幂（如 `BLOCK_N = 112`）以在给定 SMEM/寄存器预算下精准卡满 SM 占用率；并在几乎同一套 300 行骨架上无缝支持 MoE 的 **Contiguous / Masked Grouped GEMM**（参见 [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/)）。

#### 2. `HazyResearch/thunderkittens`：16×16 Tile 抽象与 LCF 模板

- **核心模块路径**：
  - `include/types/register/rt.cuh`（`rt<dtype, H, W, layout>` 寄存器 Tile，封装 Tensor Core 碎片布局）、`include/types/shared/st.cuh`（自带无 Bank Conflict Swizzle 布局的 Shared Tile）、`include/types/global/gl.cuh`（封装 TMA 全局张量描述符）
  - `include/ops/warp/memory/` 与 `include/ops/group/wgmma/`（Warp / WarpGroup 级 `load_async`、`mma_AB`、`mma_ABt` 原语）
  - `include/common/util.cuh` 与 `prototype/lcf/`（**Load-Compute-Store 通用 Producer-Consumer 异步模板**）
- **工程取舍与设计哲学**：
  - **为什么锚定 $16\times 16$？** NVIDIA 从 Ampere `mma.sync.m16n8k16` 到 Hopper `wgmma.m64nNk16`（4 个 Warp 各占 16 行），硬件最小原生矩阵块高度始终是 16；同时 16×16 BF16（512 Bytes）与 SMEM 128B Swizzle 缓存行天然对齐。ThunderKittens 把“线程如何瓜分 16×16 碎片”隐藏在 `rt`/`st` 类型内部，让开发者像写 NumPy 一样写 `warpgroup::mma_AB(C_accum, A_smem, B_smem)`，同时保留对 **Producer-Consumer 异步 Barrier** 和 **Register 分配**的完全掌控（弥补了 Triton 的黑盒短板，又避免了 CUTLASS CuTe 复杂的层级 `Layout` 模板推导）。

#### 3. `GPU MODE` × CUTLASS/CuTe 布局代数与 `CMU 10-414` Needle 后端

- **CuTe 布局代数精髓（`NVIDIA/cutlass` `include/cute/layout.hpp` & `swizzle.hpp`）**：GPU MODE 专题把令人望而生畏的 CuTe 拆解为两条简洁数学公理——任何多维内存布局都是映射 $L: \text{Coord} \to \text{Offset}$，由 `(Shape, Stride)` 对定义；Bank-conflict-free 的 XOR Swizzle 统一写作模板参数 `Swizzle<B, M, S>`（把地址位 `[M+S, M+S+B)` 与 `[M, M+B)` 异或），使 128-bit `ldmatrix` 在任意转置方向均实现 **0-way Bank Conflict** 且零 Padding 空间浪费。
- **Needle CUDA 后端（`CMU 10-414/714` `src/ndarray_backend_cuda.cu`）**：揭示深度学习框架底层如何把任意 `transpose/slice` 得到的非连续视图先 `Compact` 规整为连续内存，再分派给 `Tiled GEMM` 内核——这正是你在 PyTorch 里调用 `A.T @ B` 时为何不能直接套用朴素 `row * K + k` 偏移的根因。

---

### 4.3 核心论文精要与复现桥梁

#### 论文一：ThunderKittens（Spector et al., ICLR 2025）
*《ThunderKittens: Simple, Fast, and Adorable AI Kernels》*

- **核心问题**：Hopper/Blackwell 时代新增 TMA、WGMMA、Warp Specialization 等异步微架构特性，导致手写高性能算子陷入两难——**Triton 等高层编译器难以发挥异步流水极限，而 CUTLASS/CuTe 动辄数千行深层模板极大抬高了算法迭代门槛**。
- **核心机制与洞察**：提出 **Tile-centric（以 $16\times 16$ 块为一等公民）** 的嵌入式 CUDA DSL，并抽象出可复用的 **LCF（Load-Compute-Store）Producer-Consumer 流水模板**：Producer WarpGroup 仅负责用 TMA 填满循环 SMEM 队列，Consumer WarpGroup 专注发射 WGMMA 与片上归约。实测表明仅需 ~100 行清晰 CUDA 代码，即可在 H100 上达到 **93% cuBLAS 吞吐** 并在 FlashAttention-3 级别注意力、线性注意力与状态空间模型（SSM）上实现与专家手调内核相当甚至更高的速度。
- **单卡 / 本地复现桥梁**：即便手头只有单张消费级 GPU（RTX 30/40 系列，非 Hopper），也可直接研读其 `include/types/register/rt.cuh` 与 `kernels/gemm/`，对照你在本节点 Lab 2 写的 `sgemm_2d_tiled`（手写标量索引）与 [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/) 的 Triton GEMM，从 **“线程视角 vs Warp Tile 视角 vs Block 编译视角”** 实测三者的寄存器数、Shared Memory 占用与 `ncu` 指标差异。

#### 论文二：DeepSeek-V3 Technical Report & DeepGEMM（DeepSeek-AI, arXiv 2025.01 & Open Source Week）
*《DeepSeek-V3 Technical Report》（Section 3.3 FP8 Mixed Precision Framework）× `deepseek-ai/DeepGEMM`*

- **核心问题**：大规模 FP8 训练与 MoE 推理面临三重卡点：① Per-tensor FP8 缩放被激活离群值击穿；② Hopper Tensor Core FP8 WGMMA 硬件累加器仅约 14-bit 尾数精度（FP22），大 $K$ 维下误差漂移严重；③ MoE 变长 Grouped GEMM 与重型 CUTLASS 模板不友好。
- **核心机制与定量洞察**：
  - 提出 **$1\times 128$ 激活 + $128\times 128$ 权重细粒度块缩放**，并证明只需每 `BLOCK_K = 128` 步执行一次 **两级 FP32 累加提升**：

    $$
    C_{\text{FP32}} \leftarrow C_{\text{FP32}} + (s_A^{(k)} \cdot s_B^{(k)}) \cdot \operatorname{WGMMA}_{\text{FP22}}\!\left(\hat{A}_k, \hat{B}_k\right)
    $$

    即可把 671B 模型 FP8 训练相对 BF16 的 Loss 误差锁死在 **$< 0.25\%$**，同时在 H800 上跑出高达 **1350+ TFLOPS FP8** 吞吐。
- **单卡 / 本地复现桥梁**：无需 H100 集群，在任意本地单卡上用 PyTorch 即可 20 行复现 **“FP22 累加漂移 vs 两级 FP32 提升”** 数值实验：固定 $K = 8192$，在每步 $K=32$ 块累加后用位掩码截断 `float32` 低 10 位尾数模拟 Hopper WGMMA 的 14-bit 精度，对比“全程不提升”与“每 $K=128$ 提升到完整 FP32 累加器”相对 FP64 真值的相对误差（你会亲眼看到误差下降超过一个数量级！）；进一步衔接 [flash-attention](/notes/04-ai-infra-advanced/flash-attention/) 的 FP8 Incoherent Quantization 与 [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) 的 `ncu` Roofline 剖析。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `siboehm/SGEMM_CUDA` | 完整 10 步 SGEMM 优化阶梯（Coalescing → SMEM → 1D/2D Blocktiling → `float4` & 转置 → Bank Conflict → Autotune → Warptiling）与瓶颈迁移 | [GitHub: siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) (`src/kernels/1_naive.cuh` – `10_kernel_warptiling.cuh`) |
| 标杆源码 | `deepseek-ai/DeepGEMM` | ~300 行 JIT FP8 GEMM/Grouped GEMM、$1\times 128$ / $128\times 128$ 块缩放、TMA Multicast + WGMMA 两级 FP32 累加破除 FP22 精度漂移 | [GitHub: deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (`deep_gemm/include/deep_gemm/fp8_gemm.cuh`) |
| 标杆源码 / 论文 | `HazyResearch/thunderkittens` · **ThunderKittens** (ICLR 2025) | $16\times 16$ Tile-centric C++ 抽象（`rt`/`st`/`gl`）与 LCF Producer-Consumer 异步模板，平衡开发效率与 Hopper 极致算力 | [GitHub: HazyResearch/thunderkittens](https://github.com/HazyResearch/thunderkittens) (`include/types/register/rt.cuh`) |
| 论文 / 工程报告 | **DeepSeek-V3 Technical Report** (arXiv 2025.01) | Section 3.3 细粒度 FP8 混合精度训练框架与 Hopper 累加精度实证分析 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) · [open-infra-index](https://github.com/deepseek-ai/open-infra-index) |
| 公开课 / 社区 | `CMU 10-414 / 714` · `GPU MODE` | Needle 框架 CUDA 后端张量下沉、CUTLASS/CuTe `(Shape, Stride)` 布局代数、`Swizzle<B,M,S>` 与 Tensor Core MMA 剖析 | [CMU 10-414/714](https://dlsyscourse.org/) · [GPU MODE Lectures](https://github.com/gpu-mode/lectures) |
| 实战平台 / 经典书 | `LeetGPU` · *PMPP* (4th Ed.) · Mark Harris Reduction | 限时 CUDA/Triton 真机对练、Occupancy/Tile 约束方程与 7 级并行归约优化阶梯 | [LeetGPU](https://leetgpu.com/) · [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/) · [flash-attention](/notes/04-ai-infra-advanced/flash-attention/) · [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) |


## 5. 知识掌握清单
- [ ] `[L1]` 能脱口而出 GPU 存储金字塔（Global / L2 / Shared / Register）的容量级差、带宽级差与延迟周期
- [ ] `[L1]` 能从 128B Cache Line 事务角度量化分析合并访存（Coalescing）与跨步访问的性能雪崩
- [ ] `[L1]` 能用 $\lfloor \text{addr}/4 \rfloor \bmod 32$ 推导 32-way Bank Conflict，并会用 Padding 与 XOR Swizzle 消除冲突
- [ ] `[L2]` 掌握 Parallel Reduction 从交错寻址 → 顺序寻址 → Grid-Stride → `__shfl_down_sync` 的完整演进
- [ ] `[L2]` 能用算术强度公式定量说明为何 SMEM Tiling 后仍需 2D Register Tiling 才能解放 FMA 算力
- [ ] `[L2]` 理解 `float4`（128-bit 向量化访存）、转置写入 `As`、Double Buffering 与 Register Spilling 对 Occupancy 的权衡
- [ ] `[L2]` 熟练使用 `torch.utils.cpp_extension.load_inline`、`nvcc --ptxas-options=-v` 与 `compute-sanitizer` 调试 CUDA C++ Kernel
- [ ] `[L3]` 能完整复述 Simon Boehm 10 步 SGEMM 阶梯每一步拆除的旧瓶颈与暴露的新瓶颈，以及 Warp Tiling 的硬件动机
- [ ] `[L3]` 能解释 Hopper FP8 `WGMMA` 14-bit（FP22）硬件累加截断根因，以及 `DeepGEMM` 两级 FP32 累加提升的工程解
- [ ] `[L3]` 能区分 Raw CUDA、Triton、ThunderKittens/DeepGEMM 与 CUTLASS/CuTe 的适用边界，并用 `ncu` 计数器定位慢算子瓶颈

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现分块 Tiled GEMM、32-Bank 冲突检测器与并行树形归约，再运行 `python scripts/run-labs.py --node cuda-gemm-opt`（`--mode bugs` 复现 32-way Bank Conflict 与分块越界脏值）。

### Kata 输入/输出验证契约

| 核心验收能力 | 输入契约 | 必须满足的关键不变量 |
| :--- | :--- | :--- |
| **32-Bank 冲突检测器** | 线程地址偏移数组 / 二维 Tile 步长 | 准确按 $\lfloor \text{byte\_addr}/4 \rfloor \bmod 32$ 计算最大同 Bank 不同地址路数（`tile[32][32]` 按列读报 `32-way`，`tile[32][33]` 报 `1-way` 零冲突） |
| **分块 Tiled GEMM 模拟器** | 任意尺寸（含非整除边界）矩阵 $A, B$ 与分块 `(BM, BN, BK)` | 正确处理越界补零，输出与 `A @ B` 精度对齐 `< 1e-5` 且正确统计 Global 访存缩减倍数 |
| **并行树形归约器** | 任意长度浮点数组 | 精确执行 $\lceil \log_2 N \rceil$ 轮折半合并，消除交错分支发散与越界脏值 |

### Lab 1：Warp Shuffle 并行归约带宽极限挑战（`./labs/lab1_warp_reduction.py`）
1. **实验步骤**：基于 `load_inline` 在单卡上实现 3 个版本的 Sum Reduction：① 朴素交错寻址 SMEM 归约；② 顺序寻址 SMEM 归约；③ Grid-Stride + `__shfl_down_sync` 归约。在 $N = 2^{24}, 2^{26}$ 两个尺寸上对比有效带宽（GB/s）并与 `torch.sum` 对照。
2. **预期量化验证**：版本 ③ 的有效显存带宽应达到你显卡标称显存带宽的 **75%–90%**（例如 RTX 4090 上约 $750 \sim 900\text{ GB/s}$，RTX 3090 上约 $700 \sim 830\text{ GB/s}$），相比版本 ① 提速 $3\times \sim 6\times$。
3. **常见踩坑点**：① 忘了用 `torch.cuda.Event` 或漏掉 `torch.cuda.synchronize()` 导致测到的是 CPU Launch 时间而非真实 GPU 执行时间；② 使用 `atomicAdd` 时没有把 Block 数控制在合适范围（如 512–1024）导致原子锁竞争；③ `N` 很大时直接把 `float32` 累加做 `atol=1e-6` 断言失败（浮点累加顺序不同存在 $O(\sqrt{N}\epsilon)$ 误差，应设 `rtol=1e-4`）。

### Lab 2：Simon Boehm SGEMM 4 级优化阶梯实测（`./labs/lab2_sgemm_ladder.py`）
1. **实验步骤**：在 $M=N=K=2048$ 与 $4096$ 下，依次实现并跑通 ① Naive（`row = tid.x`）→ ② Coalesced（`col = tid.x`）→ ③ SMEM Tiled（$32\times 32$）→ ④ 2D Register Tiled（$B_M=B_N=64, B_K=16, T_M=T_N=4$ 或 $8$，尝试叠加 `float4` 加载），输出每一版的 `TFLOPS`、相对于 `torch.matmul`（cuBLAS）的百分比以及最大绝对误差。
2. **预期量化验证**：你应观察到清晰的性能阶梯跃升：V1 (< 3% cuBLAS) → V2 (~10%) → V3 (~18–25%) → V4（**50%–75% cuBLAS**）；且 `torch.backends.cuda.matmul.allow_tf32 = False` 关闭 TF32 后对比才公平（否则 cuBLAS 默认走 TF32 Tensor Core，峰值远超纯 FP32 CUDA Core！）。
3. **常见踩坑点**：① **忘记关闭 TF32**（Ampere 及以后显卡 PyTorch 可能走 TF32，对比纯 FP32 算子时务必先设 `torch.backends.cuda.matmul.allow_tf32 = False`）；② 循环内漏写第二个 `__syncthreads()`，导致快 Warp 提前覆写下一轮 `As/Bs` 引发随机精度炸裂。

### 进阶挑战（Stretch Challenges）

- **`[S1]` `float4` 向量化 + 转置 SMEM 冲刺 80%+ cuBLAS**：改造第 3 节代码二，将 `BM=BN=128, BK=8, TM=TN=8`，使用 `reinterpret_cast<const float4*>` 做 128-bit 合并加载并在写入 `As` 时顺手转置，结合 `LDS.128` 实测单卡 TFLOPS 逼近 cuBLAS FP32 的 80%–90%。
- **`[S2]` Double Buffering 软件流水重叠**：分配 `As[2][BK][BM+4]` 与 `Bs[2][BK][BN+4]`，在计算第 `k` 轮外积的同时把第 `k+1` 轮数据异步/预取进另一半缓冲（Ampere+ 可进一步尝试 `cp.async.ca.shared.global`），用 `ncu` 验证 `Stall Long Scoreboard` 占比显著下降。
- **`[S3]` 复现 Hopper FP22 WGMMA 精度漂移与 DeepGEMM 两级 FP32 提升**：在纯 PyTorch 中写一个 20 行位掩码函数（将 FP32 尾数截断低 10 位模拟 14-bit 累加），在 $K=8192$ 上对比“全程低精度累加”与“每 `BLOCK_K=128` 提升至真 FP32 累加”相对 FP64 真值的相对 L2 误差，亲眼见证误差暴降超过 1 个数量级。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么在 Naive CUDA GEMM 中，仅仅把 `threadIdx.x` 从映射矩阵行 `row` 改为映射列 `col`，性能就能暴涨 5~10 倍？**

<details><summary>参考思路与定量要点</summary>

- CUDA 中同 Warp 的 32 个线程按 `threadIdx.x` 连续编号并同步发射访存指令。
- 行主序下，元素 `[row, col]` 对应的线性地址是 `row * N + col`。若 `threadIdx.x` 映射 `row`，同 Warp 读取 $A[\text{row}, k]$ 和写入 $C[\text{row}, \text{col}]$ 时相邻线程步长高达 $N$ 个 `float`（$4N$ 字节），32 个请求落入 32 条独立 128B Cache Line，触发 **32 次内存事务**（其中每个 128B 仅用了 4B，带宽利用率跌至 $1/32 \approx 3.1\%$）。
- 改为 `threadIdx.x` 映射 `col` 后，同 Warp 读取 $B[k, \text{col}]$ 与写回 $C[\text{row}, \text{col}]$ 地址完全连续，合并为 **1 次 128B 事务**；同时读取 $A[\text{row}, k]$ 时同 Warp 32 个线程访问同一地址，直接命中 L1 Broadcast，访存效率提升一个数量级。

</details>

2. **`[L1]` Shared Memory 的 32 个 Bank 如何映射地址？为什么按列读 `__shared__ float tile[32][32]` 会触发 32-way Bank Conflict，加 1 列变成 `[32][33]` 就能彻底解决？**

<details><summary>参考思路与定量要点</summary>

- Shared Memory 以 4B（32-bit）为单位轮转分配到 32 个 Bank：$\text{bank\_id} = \lfloor \text{byte\_addr} / 4 \rfloor \bmod 32$。
- 在 `tile[32][32]` 中，按列读取 `tile[tid][c]` 时第 `tid` 个线程的元素偏移为 $32 \cdot \text{tid} + c$，映射到 $(32 \cdot \text{tid} + c) \bmod 32 = c \bmod 32$。32 个线程全部命中同一个 Bank $c$ 的不同地址，导致 **32-way Bank Conflict**，吞吐骤降至 $1/32$。
- 改为 `tile[32][33]` 后，偏移变为 $33 \cdot \text{tid} + c$，映射为 $(33 \cdot \text{tid} + c) \bmod 32 = (\text{tid} + c) \bmod 32$。因 $\gcd(33, 32) = 1$，32 个线程一一映射到 32 个互不相同的 Bank，实现 **0 Conflict**。

</details>

3. **`[L2]` 既然 Shared Memory Tiling（$32\times 32$）已经把 Global Memory 流量砍掉了 32 倍，为什么实测性能仍不到 cuBLAS 的 25%，必须再做 2D Register Tiling？**

<details><summary>参考思路与定量要点</summary>

- Shared Memory Tiling 只解决了 **Global → SMEM** 的带宽墙，却没有解决 **SMEM → Register** 的带宽和指令发射墙。
- 在每线程只算 1 个输出元素时，内层循环每执行 1 条 `FFMA`（$2\text{ FLOPs}$）就必须配对发射 2 条 `LDS`（从 SMEM 读 $8\text{ B}$），算术强度停留在 $0.25\text{ FLOPs/Byte}$，Warp 调度器大量时间都在等 `LDS` 延迟与指令队列。
- 2D Register Tiling 让每线程计算 $T_M \times T_N$ 微块：每步 $k$ 仅需 $T_M + T_N$ 次 `LDS` 即可在寄存器内发射 $T_M T_N$ 条外积 `FFMA`，SMEM 读流量下降 $\frac{T_M T_N}{T_M + T_N}$ 倍（$8\times 8$ 时降 4 倍），从而真正把计算单元打满。

</details>

4. **`[L2]` 为什么 2D Register Tiling 的微块尺寸 $T_M \times T_N$ 不能无限放大（例如设为 $16 \times 16$）？会出现什么微架构副作用？**

<details><summary>参考思路与定量要点</summary>

- 每个 CUDA 线程的硬件寄存器硬上限为 **255 个 32-bit 寄存器**，且每个 SM 总寄存器池固定（通常 65,536 个 32-bit 寄存器）。
- 若设 $T_M = T_N = 16$，仅累加器 `acc[16][16]` 就需 **256 个寄存器**，直接突破单线程 255 上限，编译器被迫触发 **Register Spilling（寄存器溢出）**，将多余变量逐出到位于 Global Memory（经 L1/L2 缓存）的 Local Memory，延迟从 1 cycle 恶化到数百 cycles。
- 即使未溢出，单线程占用过多寄存器也会急剧压低 SM **Occupancy**（常驻活跃 Warp 数减少），导致无法通过 Warp 切换隐藏全局访存延迟。工业界 SGEMM 常取 $T_M=T_N=8$（约 64 累加器 + 16 缓存 + 辅助寄存器 $\approx 100 \sim 128$ 个/线程）。

</details>

5. **`[L2]` 既然 `+1` Padding 就能消除 Bank Conflict，为什么 CUTLASS、FlashAttention 等现代生产级 Tensor Core 内核几乎全面改用 XOR Swizzle 而不再用 `+1` Padding？**

<details><summary>参考思路与定量要点</summary>

- **破坏 16B 对齐导致向量化指令失效**：`float4`（128-bit `LDG.128`/`STS.128`）与 Tensor Core 专用的 `ldmatrix` / Hopper TMA 硬件描述符都强要求每行地址按 **16 Bytes（或 128 Bytes）对齐**；加 1 个 `float`（4 B）或 1 个 `half`（2 B）会彻底破坏对齐，若改成加 4 个 `float`（16 B）或 8 个 `half` 又会浪费宝贵的片上 SMEM 容量（直接砍掉流水级数 `num_stages` 或 Occupancy）；
- **XOR Swizzle 两全其美**：通过把列块索引与行索引做按位异或（如 `col' = col ^ row`），因为异或是集合上的双射，**零额外字节开销、严格保持 16B/128B 向量对齐**，且无论按行写还是转置按列读都严格落入互异的 Bank，实现零冲突与零空间浪费。

</details>

6. **`[L3]` `deepseek-ai/DeepGEMM` 为什么只用 ~300 行代码就能在 Hopper FP8 GEMM 上追平甚至超越重型 CUTLASS 模板？它是如何解决 Hopper Tensor Core 神秘的 “FP22 精度漂移” 问题的？**

<details><summary>参考思路与定量要点</summary>

- **轻量 JIT 取代 C++ 模板爆炸**：CUTLASS 为覆盖所有通用形状与数据类型需离线展开数百层模板，编译极慢；DeepGEMM 直接在运行期按实际矩阵 `(N, K, BLOCK_M, BLOCK_N)` 注入 `constexpr` 做轻量 `nvcc` JIT，只针对 Hopper SM90 原生封装 `TMA + WGMMA`，代码简洁到 300 行且编译器可做彻底循环展开与死代码消除；
- **破解 Hopper FP8 WGMMA 的 14-bit（FP22）累加截断**：Hopper FP8 `WGMMA` 虽然对外宣称累加到 FP32 寄存器，但硬件乘加树内部为省芯片面积实际把中间尾数截断到了仅 **~13–14 bit**；当 $K=7168$ 时连续累加会导致明显数值漂移甚至训练发散。DeepGEMM 采用 **两级 FP32 累加**：每个 `BLOCK_K=128` 块内由 WGMMA 极速跑完 4 条 `m64nNk32`，随即在 **CUDA Core 上用完整 23-bit 尾数 FP32 `FFMA`** 乘以本块缩放因子 $s_A \cdot s_B$ 归并到外层 `final_accum` 寄存器——既 100% 消除精度漂移，又借异步 WarpGroup 流水把 CUDA Core 提升耗时几乎完全掩盖！

</details>

7. **`[Staff]` 性能排障三连追问：团队为 H100 推理引擎手写了一个融合算子 `Fused_FP8_GEMM_SiLU`（尺寸 $M=256, N=4096, K=4096$），单元测试精度完全对齐，但压测吞吐只有 cuBLASLt FP8 的 31%。你只有 15 分钟用 `ncu` 定位并给出改造方案，请回答三连追问：**
   - **追问 A（`ncu` 第一眼看哪 4 个指标？）**：如何用 Roofline、`Warp Stall`、`Bank Conflicts` 与 `Wave Quantization` 四大指标快速把问题锁定到精确微架构层级？
   - **追问 B（Wave Quantization 陷阱）**：当 $M=256, N=4096$、Kernel 分块设为 `BM=128, BN=128` 时，全网格只有多少个 Thread Block？在拥有 132 个 SM 的 H100 上，单靠改哪一个分块维度就能瞬间把吞吐拉升 1.6× 以上？
   - **追问 C（小 $M$ 维度的 Split-K / Persistent Kernel 改造）**：如果线上 Decode 阶段 $M$ 进一步降到 `M=32`，无论怎么切 `BM, BN` 全网格都填不满 132 个 SM，你会用哪两种高阶技巧救活 SM 利用率并控制原子归约代价？

<details><summary>Staff 级三连参考排障要点</summary>

- **追问 A（`ncu` 4 指标分诊）**：
  1. `SOL (Speed of Light) Compute vs Memory %`：确认两者是否都低（若均 < 40%，不是带宽墙也不是算力墙，而是**网格太小 SM 饿死 / Latency-bound / 同步阻塞**）；
  2. `Warp State Statistics`：`Stall Long Scoreboard` 高说明缺乏异步双缓冲/TMA 流水隐藏 HBM 延迟；`Stall Short Scoreboard` / `MIO Throttle` 高说明存在 SMEM Bank Conflict 或 `LDS` 过载；`Stall Barrier` 高说明块内负载不均或多余 `__syncthreads()`；
  3. `Memory Workload Analysis`：核查 Global 合并度（Bytes/Sector）、SMEM Bank Conflicts 次数以及 `Local Memory Spill Bytes`（必须为 0）；
  4. `Launch Statistics`：看总 Grid Blocks 数量与 132 SM 的整除余数（Wave Quantization 尾波浪费）。
- **追问 B（Wave Quantization 精确算账）**：
  - `M=256, N=4096` 配 `BM=128, BN=128` 时，Grid 总 Block 数仅为 $(256/128) \times (4096/128) = 2 \times 32 = \mathbf{64\text{ Blocks}}$！在 **132 SM 的 H100 上，足足 68 个 SM（超过一半算力！）全程处于彻底闲置状态**，理论利用率天花板直接被砍半！
  - 仅需将分块改为 `BM=64, BN=128`（Grid = $4 \times 32 = \mathbf{128\text{ Blocks}}$，命中 97% 的 132 SM，几乎完美单波满载）或 `BM=64, BN=64`（256 Blocks，约 2 Waves），即可在零算法改动下瞬间把吞吐拉升 **1.6×–1.9×**！
- **追问 C（小 $M=32$ 的 Split-K 与 Stream-K 救场）**：
  1. **Split-K 并行**：当 $M=32, N=4096$ 时，沿 $K=4096$ 切分为 $S_k = 4\text{ 或 }8$ 份让更多 Block 并行吃满 132 个 SM；为避免高并发 `atomicAdd` 锁竞争与非确定性误差，采用 **两阶段归约（Workspace Buffer + 轻量 Epilogue Reduction Kernel）** 或在每个 Split-K 完成时用轻量级 Semaphore 顺序合并，再融合执行 `SiLU`；
  2. **Stream-K + Persistent Kernel**：按全卡 132 个 SM 发射恰好 132 个常驻持久 Block，把所有输出 Tile 的所有 $K$-step 均匀划给 132 个 SM 严格零尾波切分（彻底根除任意小 $M$ 下的 Wave Quantization），并结合 TMA 异步多播减少小 $M$ 读大权重矩阵 $B$ 的 L2/HBM 冗余流量。

</details>
