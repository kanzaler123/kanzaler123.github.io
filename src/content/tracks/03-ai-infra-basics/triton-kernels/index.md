---
id: triton-kernels
title: Triton 算子融合入门
titleEn: Triton Kernel Fusion
stage: 算子缓存层
stageEn: Kernels & KV Cache
stageOrder: 2
order: 3
prereqs: [roofline-arithmetic]
crossPrereqs: [pytorch-internals]
status: todo
deliverable: 通关 Triton Puzzles 核心题并单卡手写 Fused Softmax + RMSNorm，实测带宽超越 PyTorch 朴素版
---

# Triton 算子融合入门

> **定位**：对于熟悉 Python/PyTorch 的工程师，**OpenAI Triton** 是跨入 GPU 算子编写的最短路径——你只需用 Block 级（张量瓦片）视角设计数据分块与片上复用，编译器自动完成合并访存、Shared Memory 调度与软件流水线；几十行 Python 代码就能写出在带宽上超越原生多步 PyTorch **2.5×–4×** 的融合算子。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：算子融合（Kernel Fusion）就是把本来要反复把半成品“搬回大仓库再扛出来”的 5 道工序，合并成工人**一次搬到工位上连做 5 步再送回**，直接省掉 75% 的搬运时间。
- **生活类比**：你要给 10,000 个苹果做“洗净 → 削皮 → 切块 → 装盒”。未融合的朴素 PyTorch 就像 4 个各自独立的车间：1 号车间把 10,000 个苹果从冷库搬出来洗完再搬回冷库；2 号车间再全搬出来削皮再搬回去……全程搬运 8 趟！Triton 融合算子则是让每位工人一次抱一筐苹果（一个 **Block Tile**）坐在桌前把 4 步一气呵成，冷库进出从 **8 趟直降到 2 趟（1 进 1 出）**，瞬间提速 3–4 倍。
- **14 行零依赖可跑玩具**（算清朴素 Softmax 5 个算子 vs Triton 单次融合的片外显存搬运量）：

```python
M, N, elem_bytes = 4096, 4096, 2  # 4096x4096 BF16 张量 (32 MiB)
V_mb = (M * N * elem_bytes) / (1024 ** 2)

# 朴素 Softmax 拆成 5 个独立算子，每次都要读写片外 HBM：
naive_passes = [("max", 1), ("sub", 2), ("exp", 2), ("sum", 1), ("div", 2)]
naive_mb = sum(p * V_mb for _, p in naive_passes)
fused_mb = 2 * V_mb  # Triton 融合：1 次读入 SRAM/寄存器 + 1 次写出结果

print(f"单张量体积 = {V_mb:.1f} MiB")
print(f"未融合 5 算子总 HBM 搬运 = {naive_mb:.1f} MiB ({sum(p for _,p in naive_passes)}x 趟)")
print(f"Triton 单核融合 HBM 搬运 = {fused_mb:.1f} MiB (2x 趟) -> 理论提速 {naive_mb/fused_mb:.1f}x!")
```

- **进入本节前记住这 3 个词**：
  1. **Kernel Fusion（算子融合）**：消灭中间结果落盘 HBM，把多步搬运压回 1 读 1 写；
  2. **Block Tile（瓦片程序）**：Triton 面向整块张量切片写代码，不用手工操心单线程坐标；
  3. **FP32 内部累加**：输入可以是 FP16/BF16，但片上求和/指数必须转 FP32，防止溢成 `NaN`。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1**：“Triton 写的 Softmax / RMSNorm 只要加个 `mask = offs < n_cols`，`other` 随便填默认值 `0.0` 就不会越界出错。” | **越界填充值 `other` 照样参与整块 `tl.max` 和 `tl.sum` 规约！** 对全负数行 `[-2.5, -4.1, ...]`，Softmax 填 `other=0.0` 会把 `tl.max` 错拉到 `0.0` 并让每个越界槽产生 `exp(0)=1.0` 污染分母；而 RMSNorm 虽要填 `0.0`，分母却必须除以真实 `n_cols` 绝不能除以 `BLOCK_SIZE`！ | 在 `N=3000`（非 2 的幂）时静默算出彻底错误的概率分布或被缩小的方差，训练 Loss 不收敛却毫无报错！ |
| **误区 2**：“我的模型是 BF16/FP16 推理，Triton 算子内部直接全用 BF16 算平方和、指数与累加更快更省寄存器。” | **完全本末倒置！** 归约算子 100% 是 Memory-bound（卡在 HBM 搬运 2B 数据），片上寄存器转 `tl.float32` 算完再转回 BF16 写回 HBM **几乎零降速**；反之直接用 FP16 会让 $x^2 > 65504$ 或 $e^{12}$ 秒爆 `inf/NaN`，直接用 BF16 累加 4096 项会因 7 位尾数吞没小数导致严重精度漂移！ | 推理中途随机爆出全屏 `NaN`，或与官方参考实现误差超标 10×–50×。 |
| **误区 3**：“有了 `torch.compile`，手写 Triton 算子已经彻底过时；或者反过来，手写 Triton 一定在所有算子上都能吊打 CUTLASS/CUDA。” | **两极误判！** `torch.compile`（Inductor）确实能自动融合规则逐元素/归约算子（覆盖 80% 简单场景）；但面对复杂算法级融合（FlashAttention、PagedAttention、Fused MoE、Split-KV）必须手写 Triton；而压榨 Hopper/Blackwell 最后 15% 极限（Warp Specialization、TMA、自定义寄存器 FP4 反量化）仍需 CUTLASS/CuTe/PTX！ | 要么在简单算子上重复造轮子，要么在复杂核心算子上被默认编译器性能锁死。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在 Roofline 模型中我们已经看到，LLM 里的非矩阵乘算子（`Softmax`、`RMSNorm`、`LayerNorm`、`RoPE`、`SwiGLU`、`Residual Add`）全部是极度 **Memory-bandwidth-bound** 的（算术强度仅 0.2~2 FLOPs/Byte）。

如果你在 PyTorch Eager 模式下按数学公式顺手写出朴素 Softmax：
`m = x.max(-1, keepdim=True)[0]; y = torch.exp(x - m); out = y / y.sum(-1, keepdim=True)`
PyTorch 会依次发射 **5 个独立的 CUDA Kernel**，每次都要把整块几百 MB 的张量从片外 HBM 搬进片上算一步，再写回 HBM，下个算子又重新从 HBM 读进来——不仅白白消耗了 **4× 额外显存带宽**，还叠加了 5 次 CUDA Launch 开销！

**算子融合（Kernel Fusion）** 的本质极其朴素：把一整行数据**只从 HBM 读进片上 SRAM/寄存器一次**，在片上把 `max → sub → exp → sum → div` 全部算完，再把最终结果**写回 HBM 一次**，将 HBM 流量压到理论物理下界！

```mermaid
flowchart LR
    subgraph Naive["Unfused PyTorch Softmax (~8x HBM Passes)"]
        N1["HBM Read X -> max"] --> N2["HBM R/W -> sub"]
        N2 --> N3["HBM R/W -> exp"]
        N3 --> N4["HBM Read -> sum"]
        N4 --> N5["HBM R/W -> div -> Out"]
    end
    subgraph Fused["Triton Fused Softmax (2x HBM Passes)"]
        F1["tl.load Row X Once (HBM -> SRAM/Regs)"] --> F2["On-Chip FP32: max -> sub -> exp -> sum -> div"]
        F2 --> F3["tl.store Row Y Once (SRAM/Regs -> HBM)"]
    end
```

> **从 CUDA 过渡到 Triton 的心智桥接**（建议先通读 [gpu-architecture](/notes/03-ai-infra-basics/gpu-architecture/) §1.1 的 CUDA 执行模型）：
> - 在 **CUDA** 中，你写的是“单个 `Thread` 的逻辑”，需要手动算 `threadIdx.x`、声明 `__shared__`、写 `__syncthreads()` 并操心 32-Bank Conflict；
> - 在 **Triton** 中，你写的是“整个 `Program`（对应一个 CUDA Thread Block / Tile）对一块连续张量的操作”，只需用 `tl.program_id(0)` 切分数据块，编译器自动在底层把这块 Tile 拆解到 `num_warps × 32` 个硬件线程上，自动完成合并访存与 Shared Memory 流水线调度。

## 2. 核心原理深挖

### 2.1 Triton Block-Level SPMD vs CUDA Thread-Level SIMT

| 对比维度 | 手写 CUDA C++ (Thread-level) | OpenAI Triton (Block-level) |
| :--- | :--- | :--- |
| **编程心智模型** | 面向单个标量线程（`threadIdx.x`） | 面向整个 Program 实例操作的 **1D/2D Block 向量张量** |
| **内存合并（Coalescing）** | 手动设计线程与地址步长映射 | 编译器基于连续 `tl.arange` 自动生成 128B 合并向量 Load |
| **Shared Memory 与 Bank 冲突** | 手动声明 `__shared__`、加 Padding/Swizzle、`__syncthreads()` | 编译器自动布局 SRAM、插入异步屏障并做 Bank 无冲突调度 |
| **片上规约（Sum / Max）** | 手写 `__shfl_xor_sync` Warp Shuffle + Block 归约树 | 直接调用高层原语 `tl.sum(x, axis=0)` / `tl.max(x, axis=0)` |
| **适用边界** | 极致调优：Hopper Warp Specialization、手搓 TMA/WGMMA、极低比特反量化 | 绝大多数融合算子、FlashAttention、自定义量化 GEMM、快速原型 |

### 2.2 核心原语与 HBM 访存流量定量推导

写通任意 Triton 算子只需吃透五个原语：
1. **程序定位**：`pid = tl.program_id(axis=0)`（相当于 CUDA 的 `blockIdx.x`）；
2. **块内偏移**：`offsets = tl.arange(0, BLOCK_SIZE)`（`BLOCK_SIZE` 必须是编译期常量 `tl.constexpr` 且为 **2 的幂**，如 `triton.next_power_of_2(N)`）；
3. **越界掩码**：`mask = offsets < N`（防止非 2 的幂维度越界读写非法显存）；
4. **带默认值读写**：`x = tl.load(ptr + offsets, mask=mask, other=0.0)`（做 `tl.max` 时 `other` 必须设为 `-float("inf")`，否则填充的 0 会污染全负数行的最大值！）；
5. **片上规约**：`tl.sum(x, axis=0)`、`tl.max(x, axis=0)`。

**严格推导 Kernel Fusion 的理论带宽加速比**：
设输入矩阵 $X \in \mathbb{R}^{M \times N}$，精度 BF16（每元素 $b=2$ 字节），单张量体积 $V = M N b$（忽略仅占 $M b$ 的行标量）：
- **朴素 PyTorch Softmax（5 个 Kernel）**：
  - `max`: 读 $X$（$1V$）；`sub`: 读 $X$ 写 $X_1$（$2V$）；`exp`: 读 $X_1$ 写 $X_2$（$2V$）；`sum`: 读 $X_2$（$1V$）；`div`: 读 $X_2$ 写 $Y$（$2V$）；
  - 总片外 HBM 流量：$B_{\text{naive}} = \mathbf{8V}$。
- **Triton Fused Softmax（1 个 Kernel）**：
  - 读 $X$ 一次（$1V$），写 $Y$ 一次（$1V$），总片外 HBM 流量：$B_{\text{fused}} = \mathbf{2V}$。
  - **理论加速比**：$\frac{B_{\text{naive}}}{B_{\text{fused}}} = \frac{8V}{2V} = \mathbf{4.0\times}$！
- **Fused RMSNorm（$y_i = \frac{x_i}{\sqrt{\frac{1}{N}\sum x_j^2 + \epsilon}} \cdot w_i$）**：
  - 朴素 PyTorch（`x.pow(2)` → `mean` → `rsqrt` → `x * rsqrt` → `* w`）：读/写 $X$ 及中间张量约 **$7V$**；
  - Triton Fused RMSNorm：读 $X$ 一次、读共享权重 $W$（$Nb \ll V$，常驻 L2）、写 $Y$ 一次 $\Rightarrow \approx \mathbf{2V}$，**理论加速比 $\approx 3.5\times$**！

### 2.3 数值稳定性与 FP32 内部累加铁律

在大模型工程中，写 Softmax / RMSNorm / LayerNorm 有两条不可违背的数值红线：
1. **必须先转 `tl.float32` 再做归约与非线性运算**：
   - **FP16 动态范围极窄**（最大值仅 $65504$）：一旦 $x_i > 11.1$，$e^{x_i}$ 立刻溢出为 `inf`；RMSNorm 中 $x_i^2$ 超过 256 也会直接平方爆炸成 `inf`；
   - **BF16 尾数仅 7 位**（精度约 $2^{-7} \approx 0.0078$）：对 $N = 4096$ 或 $8192$ 个元素直接做 BF16 累加，大数吃小数（Swamping）会导致方差/分母严重失真。
   - **标准范式**：`x = tl.load(...).to(tl.float32)` → 片上全部用 FP32 算完 → `tl.store(..., out.to(X.dtype.element_ty))`。片上寄存器算 FP32 几乎零额外耗时，因为算子本就卡在 HBM 带宽！
2. **Safe Softmax**：永远先算 `x_safe = x - tl.max(x, axis=0)`，确保所有指数项 $\le 0$，彻底杜绝 `exp` 上溢 `NaN`。

### 2.4 `@triton.autotune` 与编译器关键性能旋钮

Triton 通过三个核心超参掌控底层的 PTX/SASS 生成质量：
- **`BLOCK_SIZE`**：单 Program 处理的元素数。单行归约类算子取 `next_power_of_2(N)`（当 $N$ 极大如 128K 词表 Softmax 塞不下 SRAM 时，需改为循环分块 Online Softmax）；
- **`num_warps`**（常见 4 / 8 / 16）：分配给单个 Program 的 Warp 数。增大可提升宽行规约并行度，但每个线程分得的寄存器变少，过高会触发 Register Spilling；
- **`num_stages`**（常见 2–4）：在含循环的 Kernel（如 MatMul、FlashAttention、Tiled RMSNorm）中开启软件流水线多缓冲，通过硬件 `cp.async` 在计算第 $k$ 块的同时异步预取第 $k+1$ 块数据。

---

### 2.5 全过程数值与片上预算推演（Worked Numerical Walkthrough：HBM 流量 × 越界哨兵 × L2 Swizzle）

#### 推演 1：`4096 × 8192` BF16 Softmax 在 H100（有效带宽 `2.85 TB/s`）上的精确耗时与流量账本
- 单张量体积 $V = 4096 \times 8192 \times 2\text{ B} = \mathbf{64.0\text{ MiB}}$（约 `67.1 MB`），单次 Kernel Launch 约 `12 µs`：
  - **未融合朴素 PyTorch（5 个 Kernel）**：总 HBM 流量 $= 8V = 536.9\text{ MB}$，纯访存耗时 $536.9 / 2850 = 0.188\text{ ms}$，叠加 5 次 Launch `0.060 ms` $\implies$ 总耗时 **`~0.248 ms`**（有效带宽仅 `~541 GB/s`，不到 HBM 的 19%！）；
  - **Triton Fused Softmax（1 个 Kernel）**：总 HBM 流量 $= 2V = 134.2\text{ MB}$，纯访存耗时 $134.2 / 2850 = 0.047\text{ ms}$，仅 1 次 Launch `0.012 ms` $\implies$ 总耗时 **`~0.059 ms`**（有效带宽跃升至 **`~2,275–2,650 GB/s`**，实测提速 **`4.2×`**！）。

#### 推演 2：`n_cols = 3000, BLOCK_SIZE = 4096` 越界哨兵 `other=0.0` 灾难精确手算
假设某行 3,000 个真实元素全为 `-3.0`（理论每项 Softmax 概率必为 $1/3000 = \mathbf{0.0003333}$），尾部 `1,096` 个越界槽（`col >= 3000`）：
- **错误填写 `other=0.0`**：`row_max` 被越界 `0.0` 拉高到 `0.0`；真实项 `exp(-3.0 - 0.0) = 0.04979`，但 `1,096` 个越界槽算出 `exp(0.0 - 0.0) = 1.0`！分母变成 $3000 \times 0.04979 + 1096 \times 1.0 = \mathbf{1245.36}$，真实元素输出概率惨跌至 $0.04979 / 1245.36 = \mathbf{0.000040}$（全部 3,000 个真实概率加起来竟然只有 **`0.12`** 而非 `1.0`！！）；
- **正确填写 `other=-float("inf")`**：`row_max = -3.0`；真实项 `exp(0.0) = 1.0`，1,096 个越界槽 `exp(-inf) = 0.0`！分母精确等于 `3000.0`，每项概率精确为 `0.0003333`，总和严丝合缝等于 **`1.000000`**！

#### 推演 3：Triton 2D MatMul 的 `GROUP_SIZE_M` L2 Cache Swizzle 复用率手算
假设计算 `M=N=K=4096` 矩阵乘，`BLOCK_M = BLOCK_N = 128`（输出 `32 × 32 = 1024` 个 Block）：
- **朴素行主序 Launch**：前 32 个 CTA 依次算第 0 行的 `B_0 .. B_31`（需要把整块 `B` 矩阵 `32 MiB` 全部拉进 L2 一次），等算到第 1 行时 `B_0` 已被挤出 L2，32 行共重读 `B` 32 遍；
- **L2 Swizzle（`GROUP_SIZE_M = 8`）**：按 `8 × 32` 超级分组列优先发射 CTA（8 个同列 CTA 共享同一列 `B_j` 瓦片并同时常驻 SM/L2！），仅需 1 次 HBM 加载 `B_j` 即可被 8 行 `A` 瓦片并发命中 L2，实测 HBM 流量再降 **30%–45%**，MatMul 提速 **10%–18%**！

---

### 2.6 GPU 算子实现路线决策树与工程边界

```mermaid
flowchart TD
    Start["面临自定义 GPU 算子性能优化需求"] --> Q1{"是否由规则 PyTorch 逐元素 / 规约算子串联（如 RMSNorm + SiLU + Residual）？"}
    Q1 -->|"是"| S1["路线 A（首选零维护成本）：torch.compile (TorchInductor 自动生成融合 Triton Kernel)"]
    Q1 -->|"否（非规则索引 / 跨步分页 / 算法级融合）"| Q2{"是否属于核心大矩阵乘 (GEMM/FP8/FP4) 或 Hopper 极限注意力 (FA3/FlashMLA)？"}
    Q2 -->|"否（自定义 Softmax / RoPE / Paged KV 写入 / Split-KV / Fused MoE / 反向重算）"| S2["路线 B（80% 算子开发主力）：手写 OpenAI Triton + @triton.autotune + TRITON_INTERPRET=1 验证"]
    Q2 -->|"是（需压榨最后 15% 极限：Warp Specialization / TMA / PTX 位级反量化）"| S3["路线 C：优先复用 cuBLAS / CUTLASS / DeepGEMM / FlashInfer / ThunderKittens；仅极少数自研写 CUDA C++/PTX"]
```

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：对 128K 词表 Cross-Entropy 直接套用单 Pass `BLOCK_SIZE = next_power_of_2(128256) = 131072`，触发编译卡死与 Register Spilling 慢 9×

- **① 事故现象与真实日志**：
  某团队把 `triton_softmax` 照搬去给 Llama-3（词表 $V = 128,256$）写 Fused Cross-Entropy，结果首次编译卡住 45 秒，运行后有效带宽跌到惨不忍睹的 `110 GB/s`：
  ```text
  [TRITON PTX AUDIT] BLOCK_SIZE=131072 -> per-thread registers=255 (MAX!), spill stores=14,336 bytes!
  [BENCH] Naive PyTorch CE = 2.4 ms | Single-pass Triton(B=131072) = 19.8 ms (8.2x SLOWER!)
  ```
- **② 底层根因链**：单个 CTA 尝试把 `131,072 × 4B = 512 KB` FP32 行向量硬塞进单 SM 仅 `256 KB` 的物理寄存器堆，瞬间触发海啸级 **Local Memory Register Spilling**，把片上计算退化成片外显存反复读写！
- **③ 一线诊断命令**：
  ```bash
  # 检查编译后的 PTX 是否出现 .local 内存溢出指令与寄存器用量
  TRITON_PRINT_AUTOTUNING=1 python -c "import my_op; print(my_op.kernel.asm['ptx'].count('.local'))"
  ```
- **④ 生产修复与防回归 CI 门禁**：当列宽 $N > 8192$ 时，必须改为 **Chunked Online Softmax / 分块两遍循环**（如固定 `BLOCK_SIZE = 4096`，参考 `linkedin/Liger-Kernel` `fused_linear_cross_entropy.py` 分块消费词表并直接原地融合梯度计算），彻底消灭 Spilling，带宽回升至 `85%+` 峰值且省掉数 GB `logits` 显存！

#### 事故 2：对非连续转置张量 `x.transpose(0, 1)` 直接按 `col_offsets` 步长 `1` 加载，静默算出完全错误的结果

- **① 事故现象与真实日志**：
  自定义 Triton RMSNorm 在常规 `[B*S, H]` 张量上所有单元测试全绿，但接入多头特征重排后的非连续张量 `x = raw.transpose(1, 2)`（此时 `x.stride(-1) != 1`！）后，训练 Loss 突然发散到 `12.4` 且无任何报错！
- **② 底层根因链**：内核里写死了 `x_ptr + row_idx * x_row_stride + col_offsets`（默认假设最内层列步长 `x_col_stride == 1`），遇到非连续视图时按错位地址读进了相邻特征通道的数据！
- **③ 生产修复与防回归 CI 门禁**：
  1. 在 Python wrapper 入口显式检查 `if not x.is_contiguous(): x = x.contiguous()`，或者显式传入 `x_col_stride` 参与地址计算；
  2. **CI 算子契约门禁**：所有 Triton 算子单元测试必须强制覆盖四组奇异用例——**非 2 的幂维度（`N=3001`）、全负数/极大值（`±1e4`）、非连续切片（`x[:, ::2]`）以及空/极小 Batch（`M=1`）**！

#### 事故 3：误用 `time.perf_counter()` 测 Triton 算子且未刷新 L2 Cache，上线真实增益缩水一半

- **① 事故现象**：在 `M=128, N=1024`（仅 256 KB）上循环 1000 次计时测出“Triton 跑出 4,200 GB/s”，合入线上大模型后真实提速远不如预期。
- **② 根因与修复**：256 KB 全驻留在 L2 Cache 内且未统计 L2 冷启延迟；严格统一使用 `triton.testing.do_bench(fn, warmup=25, rep=100)`（自动刷新 L2 Cache 并在 GPU Event 上取稳态中位数），并按真实生产张量尺寸（`M >= 4096`）验收有效带宽达标率。

## 3. 工程实战与最小可运行代码

下面的 `triton_fused_ops.py` 完整实现并评测 **Fused Softmax** 与 **Fused RMSNorm** 两个生产级核心算子，自动完成严格 FP32 对齐验证（`torch.allclose`）并用 `triton.testing.do_bench` 扫隐层维度 $N \in [1024, 8192]$ 对比有效带宽（GB/s）。

```python
import torch
import triton
import triton.language as tl

@triton.jit
def fused_softmax_kernel(
    out_ptr, x_ptr,
    x_row_stride, out_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x_ptrs = x_ptr + row_idx * x_row_stride + col_offsets
    # 关键：越界位用 -inf 填充防止污染 max；并立刻转 FP32 保证规约与 exp 数值稳定
    row = tl.load(x_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    # 越界位 exp(-inf) == 0.0，天然不影响 sum
    denominator = tl.sum(numerator, axis=0)
    out = numerator / denominator

    out_ptrs = out_ptr + row_idx * out_row_stride + col_offsets
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask)

def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.ndim == 2
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4 if BLOCK_SIZE <= 2048 else (8 if BLOCK_SIZE <= 8192 else 16)
    out = torch.empty_like(x)
    fused_softmax_kernel[(n_rows,)](
        out, x, x.stride(0), out.stride(0), n_cols,
        BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
    )
    return out

@triton.jit
def fused_rmsnorm_kernel(
    out_ptr, x_ptr, w_ptr,
    x_row_stride, out_row_stride,
    n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x = tl.load(x_ptr + row_idx * x_row_stride + col_offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    out = (x * rstd) * w
    tl.store(out_ptr + row_idx * out_row_stride + col_offsets, out.to(out_ptr.dtype.element_ty), mask=mask)

def triton_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4 if BLOCK_SIZE <= 2048 else 8
    out = torch.empty_like(x)
    fused_rmsnorm_kernel[(n_rows,)](
        out, x, w, x.stride(0), out.stride(0), n_cols, eps,
        BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
    )
    return out

def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    m = xf.max(dim=-1, keepdim=True).values
    ex = torch.exp(xf - m)
    return (ex / ex.sum(dim=-1, keepdim=True)).to(x.dtype)

def naive_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

def main():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    M = 4096
    print(f"{'Op / Shape':<22} | {'Naive(GB/s)':>11} | {'Torch(GB/s)':>11} | {'Triton(GB/s)':>12} | {'Speedup':>7}")
    print("-" * 75)
    for N in [1024, 2048, 4096, 8192]:
        x = torch.randn(M, N, device="cuda", dtype=dtype)
        w = torch.randn(N, device="cuda", dtype=dtype)
        bytes_2x = 2 * x.numel() * x.element_size()  # 理论最小 HBM 流量：1 read + 1 write

        # 数值对齐验证
        assert torch.allclose(triton_softmax(x), torch.softmax(x, dim=-1), atol=1e-2, rtol=1e-2)
        assert torch.allclose(triton_rmsnorm(x, w), naive_rmsnorm(x, w), atol=1e-2, rtol=1e-2)

        t_naive_sm = triton.testing.do_bench(lambda: naive_softmax(x))
        t_torch_sm = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
        t_triton_sm = triton.testing.do_bench(lambda: triton_softmax(x))
        gb = lambda ms: (bytes_2x / 1e9) / (ms / 1e3)
        print(f"Softmax ({M}x{N:<4})  | {gb(t_naive_sm):11.1f} | {gb(t_torch_sm):11.1f} | {gb(t_triton_sm):12.1f} | {t_naive_sm/t_triton_sm:6.2f}x")

        t_naive_rn = triton.testing.do_bench(lambda: naive_rmsnorm(x, w))
        t_comp_rn = triton.testing.do_bench(lambda: torch.nn.functional.rms_norm(x, (N,), w, 1e-6))
        t_triton_rn = triton.testing.do_bench(lambda: triton_rmsnorm(x, w))
        print(f"RMSNorm ({M}x{N:<4})  | {gb(t_naive_rn):11.1f} | {gb(t_comp_rn):11.1f} | {gb(t_triton_rn):12.1f} | {t_naive_rn/t_triton_rn:6.2f}x")

if __name__ == "__main__":
    main()
```

#### 预期定量基准输出参考表（`M=4096, BF16`，RTX 4090 / H100 量级）

| Op / Shape | Naive PyTorch 有效带宽 | PyTorch 内置 / Compile | **Triton Fused 有效带宽** | 相对 Naive 提速 |
| :--- | :---: | :---: | :---: | :---: |
| **`Softmax (4096×4096)`** | ~`180–220 GB/s` (4090) / ~`650 GB/s` (H100) | ~`720 GB/s` / ~`2,300 GB/s` | **`760–840 GB/s` / `2,550–2,850 GB/s`** | **`3.5×–4.2×`** |
| **`RMSNorm (4096×8192)`** | ~`200–250 GB/s` (4090) / ~`780 GB/s` (H100) | ~`740 GB/s` / ~`2,400 GB/s` | **`780–850 GB/s` / `2,600–2,900 GB/s`** | **`3.1×–3.8×`** |

#### Triton 算子研发与上线 8 项核对清单
- [ ] 是否先用 `TRITON_INTERPRET=1` 在 CPU 上完成越界掩码与边界逻辑单步排错？
- [ ] `tl.load` 的越界哨兵 `other` 是否按算子语义严格设置（Softmax 为 `-float("inf")`，RMSNorm 为 `0.0` 且分母除以真实 `n_cols`）？
- [ ] FP16/BF16 输入的规约与非线性运算是否全部在片上转 `tl.float32` 累加后再转回低精度写回？
- [ ] Python Wrapper 是否对非连续输入做了 `.contiguous()` 保护或显式传入所有维度的 `stride`？
- [ ] 宽行（$N > 8192$）是否改为分块循环（Chunked/Online）防止 `BLOCK_SIZE` 撑爆寄存器触发 `.local` Spilling？
- [ ] 单元测试是否覆盖奇异非对齐尺寸（`3001`）、全负数、极大值及 `torch.allclose` 精度门槛？
- [ ] 2D MatMul / Fused MoE 是否启用 `GROUP_SIZE_M` L2 Swizzle 并用 `@triton.autotune` 搜索 `(BLOCK, num_warps, num_stages)`？
- [ ] 性能基准是否统一用 `triton.testing.do_bench`（自动刷 L2）并检查 `kernel.asm["ptx"]` 确认 0 Spill 与 `ld.global.v4` 向量化？

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `GPU MODE` 的编译器降级链路、`Stanford CS336` Lecture 6 与 Assignment 2 的梯度算子实践、以及 `srush/triton-puzzles` / `vukrosic/gpu-kernels-from-scratch` 的阶梯路线融通在一起，可以把 Triton 的底层黑盒彻底拆成一张透明的<strong>“抽象—编译—性能”三层模型</strong>：

1. **Triton 编译器五级降级流水线（`GPU MODE` 核心内功）**：写 Triton 时你只操作 `Block` 张量，但真正决定带宽能否打满 85%+ 的，是编译器把 Python AST 一步步降级为 GPU 机器码的过程：
   - **Python AST $\to$ TTIR（Triton IR）**：保留硬件无关的 Block 级语义（`tt.load`、`tt.dot`、`tt.reduce`），完成死代码消除与常量折叠；
   - **TTIR $\to$ TTGIR（Triton GPU IR，最关键优化层！）**：编译器在此注入具体 GPU 架构的物理布局属性——包括线程级 **`BlockedLayout`**（决定每线程连续加载 4/8/16B 以满足 128B 合并访存）、共享内存 **`SwizzledSharedLayout`**（用 XOR 交错消除 32-Bank Conflict）、张量核心 **`NvidiaMmaLayout`**（映射到 `mma.sync` / Hopper `wgmma` 片段）以及依据 `num_stages` 生成 **`cp.async` / TMA 多级软件流水线**；
   - **TTGIR $\to$ LLVM IR $\to$ PTX $\to$ SASS**：经由 `ptxas` 完成最终寄存器分配与指令排程。工程上只要跑 `TRITON_DUMP_IR=1` 或打印 `kernel.asm["ttgir"] / kernel.asm["ptx"]`，就能一眼查出编译器是否退化为标量加载，或因 `BLOCK_SIZE` 过大触发了致命的 `local memory` 寄存器溢出（Register Spilling）！

2. **从指针直觉到复杂融合算子的双轨阶梯（`srush/triton-puzzles` × `vukrosic/gpu-kernels-from-scratch` × `Stanford CS336`）**：

| 能力跃迁阶段 | `srush/triton-puzzles` 对应关卡 | `gpu-kernels-from-scratch` / `CS336` 对应实现 | 本阶段真正吃透的核心算子机制 |
| :--- | :--- | :--- | :--- |
| **1. 1D 访存与守卫** | Puzzles 1–2（向量加与边界） | `Vector Add` | `pid * BLOCK + arange`、2 的幂次对齐与 `mask` 边界保护 |
| **2. 2D 广播与分块** | Puzzles 3–6（Outer Broadcast、2D Tiling、融合前反向） | `CS336` Assignment 2 `WeightedSum` 前反向 | `x[:, None] + y[None, :]` 2D 指针构造、`tl.make_block_ptr` 张量描述符与反向 `tl.atomic_add` 规避策略 |
| **3. 跨块归约与单 Pass 融合** | Puzzles 7–8（长向量求和、长行 Softmax） | `Fused Softmax` & `RMSNorm` | $N > B_0$ 时的分块循环、`other=-inf` vs `0.0` 防污染铁律与片上 FP32 累加 |
| **4. 2D 矩阵乘与 L2 Swizzle** | Puzzles 11–12（MatMul & 量化 MatMul） | `Tiled MatMul` | `tl.dot` 调用 Tensor Core、**`GROUP_SIZE_M` L2 块重排**提升 $B$ 瓦片命中率、寄存器内 INT4 位解包融合反量化 |
| **5. 在线分块注意力** | Puzzles 9–10（FlashAttention & 2D Conv） | `FlashAttention` & `CS336` FA-2 前反向 | Online Softmax 动态重缩放 $(m_i, l_i)$ 与反向重算（引入 $D_i = \text{rowsum}(O_i \circ dO_i)$ 省去存 $S^2$ 矩阵） |

3. **`Stanford CS336` Assignment 2 的反向工程洞察**：手写前向融合算子只是入门，工业界训练侧（如 `WeightedSum` 和 `FlashAttention-2` 反向）的核心难点在于**避免高竞争 `atomic_add`**：当多个行 Block 都要向同一个权重梯度向量 `dw` 累加时，直接在内循环写 `tl.atomic_add` 会让 HBM 原子操作串行成灾难；CS336 示范的标准做法是每个行 Block 先写入独立的中间局部缓冲区 `partial_dw[pid_row, :]`，再由极轻量的第二阶段规约核完成汇总（或按列切分让单一 Block 独占写回）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

读懂玩具教程后，直接对照三大推理引擎里最经典的三个**生产级 Triton 算子**，看工业代码如何把硬件约束化繁为简：

1. **`GeeeekExplorer/nano-vllm`：`nanovllm/layers/attention.py`（`store_kvcache_kernel`，~25 行）**
   - **执行流与数据结构**：Grid 为 1D `(N,)`（总 Token 数），每个 Program 处理单个 Token 的 K 和 V 向量（长度为 $D = n_{\text{kv}} \cdot d_h$）。首先从 `slot_mapping_ptr` 读出预计算好的扁平物理槽位 `slot`，遇到 `-1`（Padding 或已命中 Prefix Cache）立即 `return`；否则按 `key_stride` 连续加载 `D` 个元素并直接写入 `k_cache_ptr + slot * D`（以及对应 `v_cache_ptr`）。
   - **工程取舍**：故意将 `[num_blocks, block_size, n_kv, d_h]` 视为一维扁平槽位数组，把页表乘法留在 CPU 预处理，换来 GPU 端零整数取模与 100% 连续向量化 `tl.store`；代价是要求 `D` 最好为 2 的幂（非 2 的幂如 Qwen2.5-7B 的 `4 × 128 = 512` 恰好是，而部分奇异头数需配合 `next_power_of_2(D)` 与 `mask` 避免越界）。

2. **`sgl-project/sglang`：`python/sglang/srt/layers/attention/triton_ops/decode_attention.py`（两阶段 Split-KV / FlashDecoding）**
   - **痛点与核心机制**：在低并发长上下文 Decode（如 $B=2, S=32\text{K}$）中，若按传统 `(batch, num_kv_heads)` 启动 Grid，总 Block 数只有 $2 \times 8 = 16$ 个，在 132 个 SM 的 H100 上 **88% 的 SM 彻底闲置**！SGLang 将 Decode 拆成两阶段 Triton Kernel：
     - **Stage 1（`_fwd_kernel_stage1`）**：沿历史 KV 序列维强行切分为 `NUM_KV_SPLITS` 段（Grid 变为 `(batch, num_kv_heads, NUM_KV_SPLITS)`），瞬间把活跃 CTA 拉升至数百个铺满全卡 SM！每个 Block 独立完成自己那一段历史 KV 的局部 Online Softmax，写出局部输出 `mid_o` 与标量对数归一化因子 `mid_lse`；
     - **Stage 2（`_fwd_kernel_stage2`）**：极轻量的规约 Kernel 读回 `NUM_KV_SPLITS` 份 `(mid_o, mid_lse)`，按精确 LSE 权重 $w_k = \frac{\exp(\text{lse}_k - m_{\max})}{\sum_j \exp(\text{lse}_j - m_{\max})}$ 合并出最终输出。
   - **工程取舍**：为了避免额外分配显存，SGLang 还把同一 GQA 组内的 $g = n_q / n_{\text{kv}}$ 个 Query Head 打包进同一个 Block 内走 `tl.dot` 或向量广播（`KV_GROUP_NUM` 维度复用），同时把 `num_kv_splits` 根据 `batch_size` 动态调整（大 Batch 时 `splits=1` 省掉 Stage 2 额外写回）。

3. **`vllm-project/vllm`：`vllm/model_executor/layers/fused_moe/fused_moe.py`（`fused_moe_kernel` 分组矩阵乘）**
   - **痛点与核心机制**：MoE 层（如 Mixtral 8x7B、DeepSeek-V3 256 专家）里每个 Token 动态路由到 Top-$k$ 个不同专家，如果对每个专家逐个调用 `torch.matmul`，会爆发几十上百次微小 Kernel Launch 气泡且严重碎片化。vLLM 的经典两步解法：
     - **Step 1（`moe_align_block_size`）**：先用轻量重排算子将路由结果 `(token_id, expert_id)` 按 `expert_id` 聚桶排序，并把每个专家的 Token 数向上填充对齐到 `BLOCK_SIZE_M`（填充位标为越界哨兵 `num_valid_tokens`），产出 `sorted_token_ids` 与 `expert_ids`；
     - **Step 2（`fused_moe_kernel`）**：发射单个 2D Grid，每个 CTA 通过 `expert_ids[pid_m]` 查出自己属于哪个专家，一次性用 `sorted_token_ids` 聚集加载 `BLOCK_SIZE_M` 个激活行，与该专家的连续权重块做 `tl.dot`（配合 `GROUP_SIZE_M` L2 重排，甚至顺手在 Epilogue 融合乘上路由门控权重 `topk_weights` 与 FP8/INT8 块缩放因子！）。
   - **工程取舍**：填充对齐会引入少量空算（尤其极小 Batch 时单个专家只分到 1–2 个 Token 却按 `BLOCK_SIZE_M=16` 计算），但换取了 **1 次单 Kernel 融合发射 + 规则 Tensor Core 满速执行**，成为整个工业界 MoE 推理的标配范式。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点无独立顶会论文映射（Triton 原始设计背景见 Tillet et al., MAPL 2019），重点在于建立像编译器工程师一样**调试、验证和评测 GPU 算子的硬规范**：

1. **四步硬核调试与基准纪律（`GPU MODE` × `LeetGPU`）**：
   - **逻辑排错**：先设环境变量 `TRITON_INTERPRET=1` 在 CPU Python 解释器里单步 `print` 或 `pdb` 排查越界索引与掩码 Bug，逻辑 100% 无误后再切回真卡编译；
   - **数值验收**：不仅测 `N = 1024/4096` 等 2 的幂，还必须测**奇异非对齐尺寸**（如 `N = 3001`、`M = 17`）、**非连续 Stride 张量**（如 `x[:, ::2]` 或转置切片）以及**全负数/极大值输入**（专抓 Softmax `other=0.0` 和 FP16 溢出）；
   - **汇编体检**：检查 `kernel.asm["ptx"]` 是否生成了向量化 `ld.global.v4` / `st.global.v4` 指令，并确认 `ncu` 报告的 `Local Memory Overhead` 为 0 字节（无 Register Spilling）；
   - **公平计时**：坚持使用 `triton.testing.do_bench`（内置 L2 Cache 刷新与自动稳态迭代），并在 [`LeetGPU`](https://leetgpu.com) 上对照同卡排行榜检查自己的有效带宽是否达到设备实测带宽上限的 **80%–90%**。
2. **跨阶段知识衔接**：
   - **向上承接**：本节把 [roofline-arithmetic](/notes/03-ai-infra-basics/roofline-arithmetic/) 中停留在斜坡最左侧的 `Softmax / RMSNorm / RoPE` 真正向右上方推升 3×–4×；
   - **同阶闭环**：融合算子与分桶静态图配合，直接服务下一阶段收官节点 [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/) 的端到端低延迟部署；
   - **高阶实战**：当需要把矩阵乘与注意力压榨到硬件最后 15% 极限（Hopper TMA + WGMMA + Warp Specialization + 寄存器位级反量化）时，沿着本节打下的分块与 Online Softmax 地基，直奔阶段 4 的 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) 与 [flash-attention](/notes/04-ai-infra-advanced/flash-attention/)。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 公开课 | Stanford CS336 (Lecture 6 & Assg. 2) | Triton `WeightedSum` 前反向（去原子加冲突）与 FlashAttention-2 前反向路径 | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) · [中文笔记](https://github.com/QihongRuan/stanford-cs336-notes) |
| 公开课 | GPU MODE (Triton 系列) | AST $\to$ TTIR $\to$ TTGIR 物理布局/Swizzle/流水线 $\to$ LLVM/PTX 编译器体检 | [gpu-mode/lectures](https://github.com/gpu-mode/lectures) |
| 交互与刷题 | `srush/triton-puzzles` & LeetGPU | Puzzles 1–12 块指针到量化 MatMul/FA 闯关与真卡基准评测纪律 | [srush/triton-puzzles](https://github.com/srush/triton-puzzles) · [leetgpu.com](https://leetgpu.com) |
| 教学源码 | `vukrosic/gpu-kernels-from-scratch` | Vector Add $\to$ Softmax $\to$ RMSNorm $\to$ Tiled MatMul $\to$ FlashAttention 五阶梯 | [vukrosic/gpu-kernels-from-scratch](https://github.com/vukrosic/gpu-kernels-from-scratch) |
| 生产源码 | `nano-vllm` / `sglang` / `vllm` | `store_kvcache_kernel`、`decode_attention.py`（Split-KV）与 `fused_moe.py`（Grouped GEMM） | [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) · [sglang](https://github.com/sgl-project/sglang) · [vllm](https://github.com/vllm-project/vllm) |

## 5. 知识掌握清单
- [ ] **[L1]** 讲清楚 Triton Block-level SPMD 编程模型与 CUDA Thread-level 编程模型的分工差异
- [ ] **[L1]** 熟练运用 `tl.program_id`、`tl.arange`、2 的幂 `BLOCK_SIZE`、`mask`、`other` 与 `tl.load`/`tl.store`
- [ ] **[L1]** 能定量算出朴素 PyTorch Softmax / RMSNorm 的 HBM 往返次数（$8V / 7V \to 2V$），以及融合后的理论加速比（3.5×–4×）
- [ ] **[L2]** 深刻理解为什么 FP16/BF16 归约与 `exp` 必须在片上转 `tl.float32` 累加，且能手算 `other=0.0` 对全负数行造成的灾难误差
- [ ] **[L2]** 掌握 `@triton.autotune` 中 `BLOCK_SIZE`、`num_warps`、`num_stages` 对寄存器、占用率和异步流水线的影响，能识别宽行 Spilling 陷阱
- [ ] **[L2]** 掌握 Triton 编译流水线 `Python AST -> TTIR -> TTGIR (Blocked/Swizzled/MMA) -> LLVM -> PTX/SASS` 及 `TRITON_INTERPRET=1` 调试法
- [ ] **[L2]** 掌握 `torch.allclose`（含奇异尺寸、非连续张量、全负数覆盖）与 `triton.testing.do_bench` 的规范评测方法
- [ ] **[L3]** 理解 2D MatMul 中 `GROUP_SIZE_M` L2 Swizzle 块重排对提升 L2 缓存命中率的定量原理
- [ ] **[L3]** 读懂生产级三大 Triton 算子：`nano-vllm` `store_kvcache_kernel`、`sglang` Split-KV `decode_attention` 与 `vllm` `fused_moe_kernel`
- [ ] **[L3]** 客观认知 `torch.compile`、手写 Triton 与 CUTLASS/CuTe/CUDA 的能力边界，能针对具体算子选出最高 ROI 实现路线

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现 Block-Tiled Fused Softmax & RMSNorm 及 HBM 流量计数器，再运行 `python scripts/run-labs.py --node triton-kernels`（`--mode bugs` 复现 `other=0.0` 全负数崩溃与 FP16 溢出）。

### Lab 1：手写 Fused Softmax 与 Fused RMSNorm 并超越原生 PyTorch
1. 将第 3 节代码存为 `./labs/triton_fused_ops.py` 运行（确保环境已安装 `triton`，Linux 直接可用；Windows 需 WSL2 或 `triton-windows`）。
2. 在表格中对比三列有效带宽：**Naive PyTorch** vs **PyTorch 内置融合算子 / `torch.compile`** vs **你的 Triton Kernel**，并与你在第 1 章测得的显存带宽上限对比（看是否吃满 **80%–90%** 真实带宽）。
3. **预期测量范围**：
   - 在 RTX 4090 上（真实带宽 ~880 GB/s），Naive Softmax 仅 ~160–220 GB/s，你的 Triton Fused Softmax 可飙至 **700–820 GB/s**（实测 **3.0×–4.0×** 加速！）；
   - 试着把 `fused_rmsnorm_kernel` 进一步升级为 **Fused Residual Add + RMSNorm**（把 Transformer 每层必经的 `h = x + residual; y = rmsnorm(h)` 合二为一），再测一次带宽提升！
4. **常见坑点**：忘记给 `tl.load(..., other=0.0)` 导致越界位置读入脏垃圾值参与 `tl.sum(x*x)`，结果随机出现 `NaN` 或间歇性精度不对齐！

### Lab 2：为大维度（$N = 32768$）实现带 `@triton.autotune` 的分块（Tiled）RMSNorm
1. 当 $N = 32768$ 或 $65536$（如超宽 FFN 或词表投影）时，单次 `BLOCK_SIZE = next_power_of_2(N)` 会塞爆单 SM 寄存器导致性能断崖下跌甚至编译失败。
2. 在 `./labs/triton_tiled_rmsnorm.py` 中使用 `for off in range(0, n_cols, BLOCK_SIZE):` 两遍循环（第一遍片上累加平方和求 `rstd`，第二遍乘 `rstd * w` 写回），并用 `@triton.autotune` 自动搜索 `BLOCK_SIZE in [1024, 2048, 4096]` 与 `num_warps in [4, 8]` 的最优组合。

### Stretch Challenges（生产级算子进阶挑战）
1. **Challenge 1 · Fused Residual Add + RMSNorm 前反向（`torch.autograd.Function` 完整闭环）**：手写 `RMSNorm` 反向核函数，按 CS336 范式避免在每行内循环里直接对全局 `dw` 调高竞争 `tl.atomic_add`，改为局部缓冲 + 第二阶段归约，并通过 `torch.autograd.gradcheck` 校验。
2. **Challenge 2 · Fused Chunked Online Softmax（支持 $V = 128,256$ 词表零 Spilling）**：用 `BLOCK_SIZE = 4096` 循环两遍实现支持 128K 词表的无溢出 Online Softmax，对比 `BLOCK_SIZE=131072` 的编译耗时、PTX `.local` 计数与实测带宽。
3. **Challenge 3 · 复现 `Liger-Kernel` 风格 Fused SwiGLU (`silu(gate) * up`)**：将 Llama/Qwen FFN 的 `SiLU` 与逐元素乘法融合进单个 Triton Kernel（同时写出前向与反向），测算 32 层模型端到端训练显存与步时收益。

## 7. 过关自检题（含折叠参考要点）

1. **朴素 PyTorch 实现一行 Softmax（`max → sub → exp → sum → div`）需要读写多少次 HBM？Triton 融合后降到了几次？如果改成 `torch.compile(naive_softmax)`，它能达到和手写 Triton 接近的速度吗，背后发生了什么？**

<details><summary>参考思路与定量要点</summary>

- **朴素 PyTorch**：5 个独立 Kernel 共约 **8 次** 整张量 HBM 流量（5 读 + 3 写，忽略极小行标量），外加 5 次 CUDA Launch；
- **Triton 融合版**：降到物理理论极限 **2 次**（1 读 + 1 写），流量直降 **4×**；
- **`torch.compile`（TorchInductor）**：对于 Softmax、RMSNorm、Residual+Activation 这类规则逐元素/归约算子，TorchInductor 底层**会自动生成融合后的 Triton Kernel**！因此 `torch.compile` 往往能逼近手写 Triton 90%–100% 的性能；手写 Triton 的不可替代价值主要在于编译器搞不定的复杂非规则访存与算法级融合（如 FlashAttention、PagedAttention、Fused MoE、自定义量化反量化融合）。

</details>

2. **在 FP16 / BF16 的 Triton Softmax 和 RMSNorm 中，为什么必须在片上转成 `tl.float32` 算规约和 `exp`，写回时再转回低精度？这样做会拖慢算子速度吗？**

<details><summary>参考思路与定量要点</summary>

- **数值原因**：FP16 最大表示值仅 65,504，平方 $x^2$ 或指数 $e^x$ 极易溢出 `inf/NaN`；BF16 虽然指数位宽与 FP32 相同不易溢出，但尾数仅 7 位（相对精度约 0.78%），在 $N=4096+$ 维度求和时会产生剧烈舍入漂移。
- **性能影响**：**几乎零降速！** 因为 Softmax 和 RMSNorm 是极度 Memory-bound 算子（$\text{AI} \approx 1.25 \ll 150+$），瓶颈 100% 在于从 HBM 读入和写回的字节数（读写仍是 2 字节 BF16/FP16，未增任何 HBM 流量！），片上寄存器空余的 FP32 CUDA Core 算力完全被 HBM 访存时间免费掩盖。

</details>

3. **为什么在 Triton Softmax 中，当 `n_cols = 3000`、`BLOCK_SIZE = 4096` 时，`tl.load` 的 `other` 参数必须设为 `-float("inf")` 而不能用默认值 `0.0`？而在 RMSNorm 中 `other` 又必须设为 `0.0`？**

<details><summary>参考思路与定量要点</summary>

因为 `col_offsets >= 3000` 的 1,096 个填充槽位同样会参与 `tl.max` 和 `tl.sum` 规约：
- **Softmax**：如果某行真实元素全是负数（如 `[-2.0, -5.0, ...]`), 填入 `0.0` 会导致 `tl.max` 错算成 `0.0`，且 `exp(0.0) = 1.0` 会给分母 `tl.sum` 凭空多加 `1096.0`，彻底毁掉概率分布！设为 `-float("inf")` 则既不影响 `tl.max`，经过 `tl.exp(-inf)` 又精确变成 `0.0` 丝毫不影响 `tl.sum`！
- **RMSNorm**：计算的是 $\frac{1}{N}\sum x_j^2$，填充槽位必须设为 `0.0` 才对平方和贡献 `0`，同时分母除以的是**真实列数 `n_cols`（3000）**，绝不能除以 `BLOCK_SIZE`（4096）！

</details>

4. **Triton 帮工程师屏蔽了哪些 CUDA 痛点？但在什么高级场景下，FlashAttention-3 或 CUTLASS 团队依然坚持手写 CUDA C++ / PTX？**

<details><summary>参考思路与定量要点</summary>

Triton 屏蔽了线程级地址合并计算、Shared Memory 静态布局与 Bank Conflict 规避、Warp Shuffle 归约树和大部分双缓冲软件流水线调度。

但在压榨 Hopper/Blackwell 架构最后 15%–25% 极限硬件性能时，Triton 的高层抽象仍有短板：
1. **Warp Specialization（Warp 特化）**：将同一 Block 内不同 Warp Group 分工为“专职 TMA 异步搬运生产者”与“专职 WGMMA 计算消费者”，配合硬件异步屏障（`mbarrier`）实现极致重叠；
2. **自定义寄存器重排（Register Layout）**：例如 W4A16/FP4 在寄存器内用位运算做极速反量化（`lop3` / `prmt` PTX 指令）并无缝喂给 Tensor Core 片段；
3. **跨 CTA 分布式 Shared Memory（Cluster DSMEM）与精细 Persistent Kernel 调度**。因此工程最佳实践是：**80% 融合与原型用 Triton，最核心的 20% 热点大算子（GEMM / FA3 / FlashMLA）调 CUTLASS/CuTe 库或手写 CUDA**。

</details>

5. **【L2 · 反向传播工程】在手写 Triton RMSNorm 反向算子计算权重梯度 `dw` 时，有 `M = 4096` 个行 Block 都需要向长度为 `N = 4096` 的同一个向量 `dw` 累加贡献。为什么直接在内循环调用 `tl.atomic_add(dw_ptr + cols, partial_dw)` 会让性能雪崩？标准工业解法是什么？**

<details><summary>参考思路与关键要点</summary>

- **高竞争原子锁串行化**：4,096 个并发 Block 同时对同一组 4,096 个地址发起 HBM 原子浮点加法，所有请求在 L2 原子操作单元排队串行执行，延迟暴涨 5×–15×！
- **标准两阶段无冲突归约（如 `Liger-Kernel` / CS336）**：① Stage 1 让固定数量（如 `SM_COUNT` = 132 个）的 Persistent Block 各自处理多行并把累加结果写入专属缓冲行 `partial_dw[sm_id, :]`（零原子竞争！）；② Stage 2 用极轻量 Kernel 对 `[132, N]` 沿第 0 维求和写回最终 `dw`（仅 132 行，耗时 `< 10 µs`）！

</details>

6. **【L2/L3 · 代码排障审计】下面这段 Triton 融合 RMSNorm 算子在 `N = 4096` 连续张量上能通过，但在线上遇到了 3 个隐藏 Bug，请 2 分钟内全部指出：**

```python
@triton.jit
def buggy_rmsnorm(out_ptr, x_ptr, w_ptr, stride, n_cols, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + pid * stride + offs, mask=offs < n_cols)          # Bug 1
    w = tl.load(w_ptr + offs, mask=offs < n_cols, other=0.0)
    mean_sq = tl.sum(x * x, axis=0) / BLOCK                               # Bug 2 & Bug 3
    out = x * tl.rsqrt(mean_sq + eps) * w
    tl.store(out_ptr + pid * stride + offs, out, mask=offs < n_cols)
```

<details><summary>参考思路与 3 处 Bug 逐一拆解</summary>

1. **Bug 1（漏设 `other=0.0`）**：当 `n_cols` 不是 2 的幂时，`mask=offs < n_cols` 屏蔽掉的尾部槽位默认包含未定义垃圾值（甚至残留 `NaN`），直接污染 `tl.sum(x * x)`！必须加 `other=0.0`。
2. **Bug 2（未在片上转 `tl.float32` 累加）**：如果输入 `x` 是 FP16/BF16，直接做 `x * x` 和 `tl.sum` 会触发 FP16 平方溢出 `inf/NaN` 或 BF16 大数吃小数精度崩塌！必须 `.to(tl.float32)` 算完再转回目标精度写回。
3. **Bug 3（分母错除以 `BLOCK` 而非 `n_cols`）**：当 `n_cols = 3000, BLOCK = 4096` 时，除以 `4096` 会把真实均方值缩小 $3000/4096 = 0.732\times$，导致输出整体放大 $1.17\times$！必须除以真实列数 `n_cols`。

</details>

7. **【L3 · Staff 级 3 轮连环算子设计追问】你所在的大模型推理引擎团队准备用 Triton 打造一套覆盖 Llama-3 / DeepSeek-V3 的自定义算子库，面试官连续三轮压测追问：**
   - **Turn 1**：对于 Transformer 每层都跑的 `Residual Add + RMSNorm + FP8 动态量化（算 per-token scale 并写出 FP8 激活）`，请算清未融合（3 个 PyTorch Kernel）vs 单 Triton 融合核的 HBM 流量差，以及融合核里必须怎么处理 FP8 `max_abs` 规约？
   - **Turn 2**：面对 `DeepSeek-V3` 256 个路由专家的 MoE 层，为什么不能用 Python 循环调 256 次 `torch.matmul`，而必须用 vLLM 风格的 `moe_align_block_size + fused_moe_kernel`？在 `Batch = 4` 小并发下这个方案会暴露什么新浪费？
   - **Turn 3**：上线后发现你写的 Triton 算子在首次收到新序列长度或新 Batch 时，请求 TTFT 突然卡顿 800 ms——这属于什么问题，你如何在生产引擎里做到冷启动与运行期 0 编译抖动？

<details><summary>参考思路与 Staff 级三轮连环应答框架</summary>

- **Turn 1（三合一融合 + FP8 Per-Token 动态缩放）**：
  - 未融合 3 步（`Add`: 读 2 写 1 = `3V`；`RMSNorm`: 读 1 写 1 = `2V`；`Dynamic FP8 Quant`: 读 1 BF16 写 0.5 FP8 = `1.5V`）合计 **`6.5V`**（外加 3 次 Launch）；
  - 单核融合：读 `x` 与 `residual`（`2V`），片上 FP32 完成 `h = x + residual`（写回新的 `residual` `1V`）、算 `y = rmsnorm(h) * w`、立刻在片上寄存器求该行 `row_scale = tl.max(tl.abs(y), axis=0) / 448.0`（E4M3 最大有限值 `448`），将 `y / row_scale` 转 FP8 写出（`0.5V` + 标量 scale）——总流量压至 **`3.5V`（近 2× 提速且省掉 2 个中间大张量分配）**！
- **Turn 2（Grouped MoE 融合与小 Batch 填充浪费）**：
  - 256 次独立 `matmul` 会制造 `256 × 15 µs ≈ 3.8 ms` 的纯 Launch 气泡且每小核连 10 个 SM 都填不满；`moe_align_block_size` 按专家聚桶并对齐 `BLOCK_SIZE_M` 让单次 `fused_moe_kernel` 铺满全卡 SM。
  - **小 Batch 痛点**：当 `B = 4, top_k = 8` 时共 32 个 Token 散落在 ~30 个不同专家，每个专家仅 1 个有效 Token 却被迫按 `BLOCK_SIZE_M = 16` 填充 15 行空算（空算率高达 `93.75%`！）；解法是小 Batch 时将 `BLOCK_SIZE_M` 调至最小（16）并切走专门的 **Low-Batch GEMV / Split-K Grouped Kernel**，或靠超大并发 EP 把单专家 Token 数拉高！
- **Turn 3（JIT 冷编译抖动根治）**：
  - 800 ms 尖刺是 **Triton JIT 首次遇到新 `constexpr` 签名或 `@triton.autotune` 现场跑几十组配置测速**导致的！
  - **生产零抖动三件套**：① 把随请求变化的维度（如 `n_rows` / `seq_len`）设为普通运行期参数而非 `tl.constexpr`，对 `autotune` 的 `key` 仅保留少量离散桶（如模型隐藏维 `N`）；② 镜像构建或服务启动 Ready 探针前完成 **AOT 离线预编译 + 预热全部分桶签名**，并挂载持久化 Triton 编译缓存卷（`TRITON_CACHE_DIR`）；③ 生产推理严禁线上现跑 `autotune`，改为离线标定好的静态 JSON 配置表查表分发！

</details>
