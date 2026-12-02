---
id: pytorch-internals
title: PyTorch 底层与异步执行
titleEn: PyTorch Internals & CUDA
stage: 协议隔离层
stageEn: Protocols & Isolation
stageOrder: 2
order: 3
prereqs: [cpp-memory-cache]
crossPrereqs: [mini-llm-train-gen]
status: todo
deliverable: 实测同步/异步 CUDA 计时偏差，并用脚本验证 Stride 零拷贝视图与 Caching Allocator 行为
---

# PyTorch 底层与异步执行

> **章节定位**：会用 PyTorch 写 Transformer 只是算法入口；AI Infra 要求你一眼穿透 `torch.Tensor` 表面，看到底层的 **`TensorImpl`/`Storage`/`Stride` 内存视图、C++ ATen Dispatcher、CUDA Stream 异步生产者-消费者队列**，以及 **`CUDACachingAllocator` 显存池机制**。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

用 PyTorch 跑 GPU 算子时，有两个最容易让人一头雾水的现象：“为什么转置这么快？”和“为什么我测出来 GPU 只需要 0.01 毫秒？”。用两个生活场景秒懂：

- **零拷贝视图（`Storage` + `Stride` = 同一本书换两张目录）**：你在显存里存了一块 100 MB 的数字（**`Storage`**）。调用 `x.transpose(0, 1)` 时，PyTorch 根本**没挪动一个字节**，只是在索引目录（**`Stride`**）上改了两行“跳行规则”——瞬间完成、零新增显存！
- **CPU-GPU 异步发射（前台点单 vs 后厨炒菜）**：你在 Python 里写 `c = a @ b` 时，CPU 就像前台服务员把小票放进出菜口（**CUDA Stream 队列**）就立刻转身接下一单了，后厨（GPU）其实刚点火！如果你拿普通秒表 `time.perf_counter()` 掐时间，测的只是“递小票的 0.02 毫秒”，而不是“炒好菜的 3 毫秒”——想测真时间必须喊一声 `torch.cuda.synchronize()` 等菜上齐。
- **显存池（`CUDACachingAllocator` = 自备周转箱）**：`del x` 后 `nvidia-smi` 显存不降不是泄漏，而是 PyTorch 怕频繁找显卡要箱子太慢，把空箱子先留自己仓库里方便下次微秒级复用。

运行下面 14 行极简 PyTorch 玩具（纯 CPU 也能跑），亲眼验证 `transpose` 真的零字节拷贝：

```python
import torch

x = torch.arange(12).reshape(3, 4)
x_t = x.transpose(0, 1)  # 只改 stride，不搬数据！

print("原矩阵 stride:", x.stride(), "首地址:", hex(x.data_ptr()))
print("转置后 stride:", x_t.stride(), "首地址:", hex(x_t.data_ptr()))
print("共享同一块物理内存?", x.data_ptr() == x_t.data_ptr())  # True!

x_t[0, 1] = 999          # 改转置视图，原张量跟着变，彻底证明零拷贝
print("改 x_t[0,1] 后原矩阵 x[1,0] =", x[1, 0].item())
```

**进入本节前记住这 3 个词**：
1. **视图与步长（View & Stride）**：`transpose`/`slice`/`expand`/`view` 只改元数据不拷显存；不连续时调 `view` 会报错提醒，调 `reshape` 则可能偷偷拷一份。
2. **异步发射与同步点（Async Stream & Sync）**：CPU 往 CUDA 队列扔完任务就跑；`loss.item()` 会强迫 CPU 干等 GPU 排空队列，在循环里乱用会让显卡利用率暴跌。
3. **显存池（Allocated vs Reserved）**：`allocated` 是活张量真占用的，`reserved` 是 PyTorch 缓存池握在手里的，绝不要在训练循环里乱调 `empty_cache()`。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

哪怕写了两年 PyTorch，没有系统学过底层机制的人在单卡优化和压测中仍会高频踩进四个大坑：

1. **假装加速 50 倍的“空气计时”**：直接用 `time.perf_counter()` 包裹一个 `4096×4096` FP16 矩阵乘，输出 `0.03 ms`——实际上 GPU 算完要 `1.5–3.0 ms`！因为 CPU 往 CUDA Stream 塞完 Launch 指令就立刻返回了，`perf_counter()` 测的只是 **CPU 发射延迟（~10–30 µs）** 而非 GPU 执行时间。
2. **热循环里一句 `loss.item()` 让 GPU 利用率暴跌到 20%**：正常情况下 CPU 提前把几十个 Kernel 排进队列，GPU 流水线无缝衔接；但 `loss.item()`、`print(tensor)` 或 `if x.max() > 0:` 必须把数值从显存读回主机内存，**强制触发 `cudaStreamSynchronize`** 排空整条流水线，CPU 和 GPU 互相干等！
3. **隐式拷贝与显存莫名翻倍**：对非连续张量（如 `transpose(1, 2)` 后的 Attention 激活）调用 `.reshape()` 或 `.contiguous()` 会在底层静默申请一块新显存并触发 HBM 拷贝；而在日志列表里随手写 `losses.append(loss)` 忘了 `.detach()`，会把**每一步的整张 Autograd 计算图与全部 Saved Tensors 锁死在显存中**，跑几百步直接 OOM。
4. **误把显存池当成“显存泄漏”**：`del big_tensor` 之后，`nvidia-smi` 显示的显存纹丝不动，于是到处乱插 `torch.cuda.empty_cache()`——殊不知一次 `cudaFree` 耗时长达 `0.5–5 ms` 且会**全局同步所有 CUDA Stream**，乱调反而把训练/推理吞吐打骨折！

```mermaid
sequenceDiagram
    participant PY as Python / ATen Dispatcher (CPU)
    participant Q as CUDA Stream FIFO Queue
    participant GPU as GPU SMs (Async Execution)

    PY->>Q: Launch Kernel 1 (~15 us CPU enqueue)
    PY->>Q: Launch Kernel 2 (~15 us CPU enqueue)
    Q->>GPU: Execute Kernel 1 (1200 us on GPU)
    PY->>Q: Launch Kernel 3 (~15 us CPU enqueue)
    Note over PY,GPU: Pipeline Overlap: CPU runs ahead of GPU!
    PY->>Q: Call loss.item() / cuda.synchronize()
    Q->>GPU: Execute Kernel 2 & Kernel 3
    GPU-->>PY: D2H Copy Result (Pipeline Drained & Stalled!)
```

### 1.1 前置速查：浮点数精度、存储/带宽单位与 Transformer 计算账本

进入后续 GPU / 推理 / 分布式训练前，先把最容易混淆的三组底层直觉钉死：

| 数值格式 | 位宽布局（符号+指数+尾数） | 每元素字节 | 动态范围 / 精度特点 | 典型用途 |
| :--- | :---: | :---: | :--- | :--- |
| **FP32** | `1 + 8 + 23` | `4 B` | 范围大（$10^{\pm 38}$）且精度高 | 优化器主权重、Softmax/LayerNorm 累加器 |
| **FP16** | `1 + 5 + 10` | `2 B` | 最大值仅 `65504`，训练易上溢需 Loss Scaling | 推理权重/激活、Ampere/Ada Tensor Core |
| **BF16** | `1 + 8 + 7` | `2 B` | 与 FP32 同指数范围，不易溢出，尾数略粗 | **现代 LLM 训练与推理默认基准格式** |
| **FP8 (E4M3/E5M2)** | `1+4+3` / `1+5+2` | `1 B` | Hopper/Blackwell 算力翻倍、显存减半 | H100/B200 高吞吐推理与低精度训练 |
| **INT4 (W4A16)** | 4-bit 整数量化 + 分组缩放 | `0.5 B` | 权重显存再砍 4×，推理期片上反量化 | 单卡部署大模型、降低 Decode 带宽压力 |

- **单位防坑**：① `1 GiB = 1024^3 B`（显存与操作系统常用），`1 GB = 10^9 B`（厂商标称带宽如 `3.35 TB/s` 用十进制）；② 网络带宽 `400 Gbps`（小 `b` 为 bit）折合 `50 GB/s`（大 `B` 为 Byte，除以 8）；③ **FLOP** 是计算总量（一次乘或加），**FLOPS**（带 `S`）是每秒吞吐速率；**延迟（Latency, ms）** 与 **吞吐（Throughput, tokens/s）** 是两个正交指标。
- **Transformer 单层前向计算直觉**（隐藏维 $d$，序列长 $S$，Batch $B$，FFN 升维 $4d$ 或 SwiGLU 三矩阵 $\approx 8d^2$）：
  - 线性投影（QKV + O 占 $4d^2$，MLP 占 $8d^2$）单层前向计算量约 $24 B S d^2$ FLOPs（即每个 Token 约 $2N_{\text{param}}$ FLOPs，训练前向+反向约 $6N_{\text{param}}$ FLOPs）；
  - Self-Attention $QK^\top$ 与 $PV$ 合计 $4 B S^2 d$ FLOPs——短序列由线性层主导，超长序列（如 $S \gg 6d$）后 $O(S^2)$ 注意力反超成为算力大头。

## 2. 核心原理深挖

### 2.1 `TensorImpl` 与 `UntypedStorage`：零拷贝视图（View）的物理本质

PyTorch 内部把一个张量拆分为两层完全解耦的对象（Edward Z. Yang 的经典分离架构）：

- **`UntypedStorage`（物理数据层）**：持有指向 CPU 堆或 GPU HBM 的一块一维连续原始字节缓冲区（`data_ptr()`）及字节总长度（`nbytes()`），通过引用计数在多个张量之间共享。
- **`TensorImpl`（逻辑视图层）**：极轻量的 C++ 元数据结构，记录 `sizes`（Shape）、`strides`、`storage_offset`、`dtype`、`device` 与 `DispatchKeySet`。

任意多维坐标 $(i_0, \dots, i_{D-1})$ 对应的真实字节物理地址精确遵循：

$$
\text{addr}(i_0, \dots, i_{D-1}) = \text{data\_ptr} + \left(\text{storage\_offset} + \sum_{k=0}^{D-1} i_k \cdot \text{stride}_k\right) \times \text{sizeof}(\text{dtype})
$$

理解这个公式，PyTorch 所有形态变换操作的开销立刻一目了然：

| 操作 | 是否拷贝显存 | 元数据变化与底层本质 |
| :--- | :---: | :--- |
| `x.transpose(d0, d1)` / `permute` | **零拷贝** | 交换对应维度的 `shape` 与 `stride`，破坏末尾维度 `stride=1` 连续性 |
| `x[a:b, c:d]`（基础切片） | **零拷贝** | 调整 `storage_offset`、`shape` 与步长（高级索引 `x[idx_tensor]` 则必须拷贝！） |
| `x.expand(1024, 1024)` | **零拷贝** | 把广播维度的 **`stride` 设为 `0`**，逻辑放大百万倍却不额外占 1 字节显存！ |
| `x.view(...)` | **零拷贝** | 严格要求张量步长兼容新形状，否则直接抛 `RuntimeError`（强提醒，防隐式拷贝） |
| `x.reshape(...)` | **视情况而定** | 兼容时返回零拷贝 View，不兼容时**静默调用 `.contiguous()` 触发真实拷贝** |
| `x.contiguous()` | 非连续时拷贝 | 已连续则返回自身；非连续则分配新 `Storage` 按行主序重新排布字节 |

### 2.2 PyTorch Dispatcher 与 Autograd 显存账本

当你调用 `y = torch.matmul(a, b)` 时，底层并不存在一个巨型 `if-else` 分发函数，而是经过一套高性能的 **多维分派表（ATen Dispatcher）**：

1. Python C-API（`torch._C`）解包参数并进入 C++ ATen 入口；
2. Dispatcher 读取输入张量的 64 位位掩码 `DispatchKeySet`（按优先级排序：`AutogradCUDA` → `CUDA` → `CPU` 等）；
3. 若处于训练模式且输入 `requires_grad=True`，先命中 `AutogradCUDA` 包装层：把前向计算结果与反向求导所需的<strong>中间激活（Saved Tensors）</strong>挂到输出张量的 `grad_fn` 节点上，再剥离 Autograd Key 重新派发到 `CUDA` 内核（如 cuBLAS `cublasGemmEx`）。

**反向传播显存来源的数学直觉**：对于线性层 $Y = X W^\top$，反向求权重梯度 $\nabla W = (\nabla Y)^\top X$ 必须用到前向输入 $X$，因此 Autograd 必须将 $X$ 一直保留在显存里直到 Backward 算完该层才释放。由此得出两条推理/评估铁律：
- **`torch.no_grad()`**：关闭 Autograd 包装，不再保存 Saved Tensors 与构建 `grad_fn` 图。
- **`torch.inference_mode()`**：比 `no_grad()` 更彻底，连视图跟踪与张量 Version Counter 都一并关闭，CPU Dispatch 延迟更低，是线上推理的默认标配。

### 2.3 CUDA 异步执行、Stream 与精确基准测试范式

在 PyTorch 的默认执行模型中，CPU 只是**异步命令发射器**，向默认 CUDA Stream（FIFO 命令队列）推入 `cudaLaunchKernel` 数据包后立刻继续执行下一行 Python；GPU 后台按顺序异步取指令执行。因此，正确的 GPU 基准测试必须严格满足三个条件：

1. **必须 Warmup（预热 5–20 次）**：首次运行包含 CUDA Context 初始化、cuBLAS 句柄创建、Workspace 显存申请、JIT/PTX 加载以及 GPU 频率从省电档拉升至 Boost 频率，不预热会把冷启动噪音混入测试结果。
2. **使用 `torch.cuda.Event(enable_timing=True)`**：`start.record()` 与 `end.record()` 会把两个硬件打点指令直接排入同一个 CUDA Stream 中，由 GPU 硬件时钟精确记录两个事件之间的真实执行耗时，彻底剥离 CPU 发射抖动。
3. **读耗时前必须同步**：调用 `torch.cuda.synchronize()`（或 `end.synchronize()`）确保 GPU 已真正执行完 `end` 事件，再计算 `start.elapsed_time(end)`（单位毫秒）并换算实测算力：

$$
\text{Achieved TFLOPS} = \frac{2 M N K}{t_{\text{sec}} \times 10^{12}}
$$

### 2.4 `CUDACachingAllocator`：显存池、三组数字与碎片治理

为什么 PyTorch 不直接每次分配张量都调 `cudaMalloc`、释放时调 `cudaFree`？因为原生 `cudaMalloc`/`cudaFree` 耗时长达毫秒级，且 **`cudaFree` 隐式触发全设备同步**，会彻底摧毁异步流水线！

PyTorch 内置的 **`CUDACachingAllocator`** 采用两级分池策略：
- **Small Pool**：服务 $\le 1\text{ MB}$ 的小张量，向驱动按 `2 MB` 块（Segment）批量申请。
- **Large Pool**：服务 $> 1\text{ MB}$ 的大张量，按 `20 MB`（或向上取整）块批量申请；所有请求均按 `512 B` 对齐，内部维护空闲 `Block` 树，支持 Best-Fit 查找、块切分（Split）与相邻空闲块合并（Coalesce）。

排查显存时务必看懂三组数字的严格偏序关系：

$$
\texttt{memory\_allocated()} \;\le\; \texttt{memory\_reserved()} \;\le\; \texttt{nvidia-smi Used}
$$

| 指标 | 获取方式 | 精确物理含义 |
| :--- | :--- | :--- |
| **`allocated`** | `torch.cuda.memory_allocated()` | 当前存活 Python Tensor 实际占用的字节数（`del x` 后立刻下降） |
| **`reserved`** | `torch.cuda.memory_reserved()` | Caching Allocator 已向 CUDA 驱动申请并缓存在池里的总显存（`del x` 后**保留复用**） |
| **`nvidia-smi`** | 驱动级观测 | `reserved` + CUDA Context 固定开销（`~300–600 MB`）+ cuBLAS/cuDNN 内部 Workspace |

**外部碎片与 OOM 治理**：当变长序列（如 LLM 动态 Batch）反复分配/释放不同尺寸的大块张量时，池中可能出现 `reserved` 很高、`allocated` 不高，却找不到一块连续空闲 Block 满足新请求而报错 `CUDA out of memory (reserved ... unallocated)`。PyTorch 2.x 提供了革命性环境变量：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

它基于 CUDA 虚拟内存管理 API（`cuMemCreate` / `cuMemMap`），允许在不连续的物理显存页上拼接出连续的虚拟显存段，极大缓解变长序列场景下的外部显存碎片！而 `torch.cuda.empty_cache()` 仅将**完全空闲的整块 Segment** 归还给驱动（通常只在多进程共享单卡、或即将切换到外部 CUDA 库前偶尔调用，绝不可放进训练热循环）。

## 3. 工程实战与最小可运行代码

下面这份单卡全功能实测脚本（`pytorch_internals_lab.py`）一站式验证三大核心原理：（1）`Storage`/`Stride` 零拷贝与 `.contiguous()` 拷贝开销；（2）错误计时（`perf_counter`）vs 正确计时（Warmup + `cuda.Event`）的惊人偏差及实测 FP16 TFLOPS；（3）Caching Allocator 三阶段观测与 `losses.append(loss)` 计算图泄漏对比。

```python
import time
import torch


def check_views_and_strides(device: torch.device) -> None:
    print("=== 1. Storage / Stride 零拷贝视图 vs .contiguous() ===")
    x = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    x_t = x.transpose(0, 1)
    x_slice = x[10:20, 100:200]
    x_exp = x[:1, :].expand(4096, 4096)

    print(f"x       : shape={tuple(x.shape)} stride={x.stride()} ptr={hex(x.data_ptr())} contig={x.is_contiguous()}")
    print(f"x.T     : shape={tuple(x_t.shape)} stride={x_t.stride()} ptr={hex(x_t.data_ptr())} contig={x_t.is_contiguous()}")
    print(f"x_slice : offset={x_slice.storage_offset()} ptr_diff={(x_slice.data_ptr()-x.data_ptr())//2} elems")
    print(f"x_exp   : shape={tuple(x_exp.shape)} stride={x_exp.stride()} (0-stride broadcast = 0 extra bytes!)")

    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    x_c = x_t.contiguous()  # 触发真实 HBM 32MB 读 + 32MB 写拷贝
    e.record()
    torch.cuda.synchronize()
    print(f"x.T.contiguous() ptr changed: {x_c.data_ptr() != x.data_ptr()} | copy time: {s.elapsed_time(e):.3f} ms\n")


def bench_cuda_timing(device: torch.device, N: int = 4096, iters: int = 30) -> None:
    print("=== 2. 错误异步计时 vs 正确 CUDA Event 计时 (4096x4096 FP16 GEMM) ===")
    a = torch.randn(N, N, dtype=torch.float16, device=device)
    b = torch.randn(N, N, dtype=torch.float16, device=device)

    # 预热：完成 cuBLAS 初始化与 GPU 升频
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize()

    # 错误姿势：无 synchronize，仅测到了 CPU Launch 入队耗时
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    wrong_ms = (time.perf_counter() - t0) * 1000 / iters
    torch.cuda.synchronize()

    # 正确姿势：CUDA Event 硬件打点 + 同步
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = a @ b
    end.record()
    torch.cuda.synchronize()
    right_ms = start.elapsed_time(end) / iters

    tflops = (2.0 * N * N * N) / (right_ms * 1e-3) / 1e12
    print(f"WRONG (perf_counter, no sync): {wrong_ms:7.4f} ms/iter  <-- 严重失真（仅 CPU 发射耗时）")
    print(f"RIGHT (cuda.Event + sync)    : {right_ms:7.4f} ms/iter  | Achieved = {tflops:.2f} TFLOPS\n")


def inspect_caching_allocator(device: torch.device) -> None:
    print("=== 3. CUDACachingAllocator 与计算图泄漏对比 ===")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def report(tag: str) -> None:
        alloc = torch.cuda.memory_allocated() / 1024**2
        resv = torch.cuda.memory_reserved() / 1024**2
        print(f"  [{tag:<24}] allocated={alloc:7.1f} MB | reserved={resv:7.1f} MB")

    report("Baseline")
    big = torch.empty((1024, 1024, 64), dtype=torch.float32, device=device)  # 256 MB
    report("After alloc 256MB")
    del big
    report("After del (still cached!)")
    torch.cuda.empty_cache()
    report("After empty_cache()")

    # 演示忘记 .detach() 钉死计算图 vs 正确 detach
    w = torch.randn(1024, 1024, device=device, requires_grad=True)
    leaked = []
    for _ in range(15):
        x = torch.randn(512, 1024, device=device)
        leaked.append((x @ w).sum())  # 错误：保留了每步 512x1024 的输入激活 x！
    report("15 steps WITHOUT detach")
    leaked.clear()
    torch.cuda.empty_cache()

    clean = []
    for _ in range(15):
        x = torch.randn(512, 1024, device=device)
        clean.append((x @ w).sum().detach())  # 正确：切断图引用，x 立即回收到池中复用
    report("15 steps WITH detach")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 NVIDIA CUDA 设备，请在带单卡 GPU 的环境运行。")
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(dev)}\n")
    check_views_and_strides(dev)
    bench_cuda_timing(dev)
    inspect_caching_allocator(dev)
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Edward Z. Yang 的《PyTorch Internals》**、**`Stanford CS336`（Lectures 1–6）**、**`CMU 10-414 / 714`（Needle）**、**`srush/Tensor-Puzzles`** 以及 **`GPU MODE`（PyTorch 底层与 CUDA 显存池专题）** 五条脉络合流，你会发现整个 PyTorch 运行时可以压缩成四条互为因果的底层公理——吃透这四条，任何 PyTorch 显存泄漏、算子慢速或异步同步 Bug 都能在五分钟内定位：

1. **公理一：数据与视图分离（`CS336` × `Needle` × `Tensor-Puzzles`）**：
   - 物理显存只认一维连续字节块（`UntypedStorage`），逻辑多维张量只是一个轻量视图描述符（`TensorImpl`：`sizes`、`strides`、`storage_offset`）。
   - `Stanford CS336` 要求对每一个张量做**精确字节对账**（$\text{Bytes} = \prod_k N_k \times \text{sizeof}(\text{dtype})$），例如 BF16 权重每个参数占 `2 B`，而 FP32 AdamW 优化器每参数要吃 `16 B`（参数 + 梯度 + 一阶/二阶动量）；`Tensor-Puzzles` 则强化“只要能靠 `stride=0` 广播、切片和 `einsum` 视图表达，就绝不物化庞大的中间拷贝张量”。
2. **公理二：动态 DAG 反向自动微分即显存最大账单（`CMU 10-414 Needle` × `CS336`）**：
   - `Needle` 用不到 200 行 Python 揭示了 PyTorch Autograd 的全部本质：前向执行时动态记录一张由 `(Op, inputs)` 构成的 Wengert Tape / DAG；调用 `.backward()` 时按反向拓扑序遍历节点，将上游伴随梯度 `out_grad` 经 `op.gradient()` 累加回每个叶子参数。
   - 为什么反向传播需要海量显存？因为非线性算子与矩阵乘（$Y = XW^\top \implies \nabla W = (\nabla Y)^\top X$）的局部雅可比依赖前向输入 $X$——所以前向必须把中间激活挂在 `grad_fn` 上锁死直到反向经过该节点。忘记 `.detach()`、未包 `torch.inference_mode()`，本质都是让整张 DAG 无法释放！
3. **公理三：64 位位掩码多维分派取代分支判断（`Edward Yang` × `GPU MODE`）**：
   - 一个算子调用需要同时正交组合设备（CPU/CUDA）、机制（Autograd/Vmap/FakeTensor/Compile）与数据类型，PyTorch 通过 `DispatchKeySet` 优先级位掩码按栈式剥离派发，实现几乎零分支损耗的 C++ 函数表跳转。
4. **公理四：异步队列与显存池的契约守恒（`CS336` × `GPU MODE`）**：
   - CPU 与 GPU 通过 CUDA Stream FIFO 队列解耦运行，因此基准测试必须遵循 **`CS336` 黄金纪律（Warmup + `cuda.Event` + `synchronize`）**；而 `CUDACachingAllocator` 通过把 `cudaMalloc`/`cudaFree` 挡在池外、并在多 Stream 共享张量时用 `record_stream()` 延迟回收，保住了整个异步流水线不被全局同步震碎。

| 底层子系统 | 教学极简原型（`CMU 10-414 Needle`） | 生产级实现（`pytorch/pytorch`） | 核心工程升级点 |
| :--- | :--- | :--- | :--- |
| **张量存储与视图** | `NDArray`（`_handle` + `_shape` + `_strides` + `_offset`） | `c10::TensorImpl` + `c10::StorageImpl`（`intrusive_ptr`） | 零成本 C++ 原子引用计数、视图 Version Counter 防原地写破坏梯度 |
| **算子分派** | Python 层 `if device == cuda` 分发至 `ndarray_backend_cuda.cu` | `ATen Dispatcher` + 64-bit `DispatchKeySet` | 支持 Autograd / Functionalize / FakeTensor / Custom Op 无侵入正交叠加 |
| **反向自动微分** | `compute_gradient_of_variables()` 反向拓扑排序 | `torch/csrc/autograd/engine.cpp`（多线程 C++ 引擎） | 反向图跨 CUDA Stream 并发执行、SavedTensor Hooks 支持激活重计算/卸载 |
| **显存管理** | 直接封装底层 `cudaMalloc` / `cudaFree` | `CUDACachingAllocator`（Small/Large Pool + `ExpandableSegment`） | 消灭毫秒级驱动分配与全局同步，通过 CUDA VMM API 根治变长外部碎片 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `CMU 10-414 / 714`（Needle）：亲手看穿 Autograd 与自定义 CUDA 算子的极简骨架
- **关键模块路径**：
  - `python/needle/autograd.py`（`Value`、`Tensor`、`Op`、`find_topo_sort`、`compute_gradient_of_variables`）
  - `python/needle/backend_ndarray/ndarray.py`（`NDArray` Strided View）与 `src/ndarray_backend_cuda.cu`（CUDA 算子绑定）
- **核心机制拆解**：
  - 在 `compute_gradient_of_variables(output_tensor, out_grad)` 中，Needle 先对计算图做后序 DFS 得到拓扑序，再倒序弹出每个节点 `node`：把所有下游传回的局部梯度求和得到 `adjoint`，调用 `node.op.gradient_as_tuple(adjoint, node)` 算出各输入的梯度并追加进 `node_to_output_grads_list`。整个过程清晰暴露了两大核心开销：(1) 梯度累加时多分支汇聚（如残差连接 `y = x + f(x)`）必须保留输入直至所有消费者反向完毕；(2) `ndarray_backend_cuda.cu` 里每个算子只需按一维线程索引 `gid = blockIdx.x * blockDim.x + threadIdx.x` 计算偏移，立刻打通“Python 张量接口 → pybind11 → C++/CUDA Kernel”的完整垂直链路。

#### 2. `pytorch/pytorch` × `GPU MODE`：Dispatcher、`CUDACachingAllocator` 与多 Stream 同步契约
- **关键模块路径**：
  - `c10/core/TensorImpl.h` 与 `c10/core/DispatchKeySet.h`
  - `aten/src/ATen/core/dispatch/Dispatcher.h`（`callUnboxed` / `callBoxed`）
  - `c10/cuda/CUDACachingAllocator.cpp`（`DeviceCachingAllocator`、`BlockPool`、`ExpandableSegment`、`record_stream`、`process_events`）
  - `c10/cuda/CUDAStream.h` 与 `c10/cuda/CUDAEvent.h`
- **三个最易引发线上事故的深水机制**：
  1. **Dispatcher 剥离式递归（Redispatch）**：调用 `torch.matmul` 时，`DispatchKeySet` 按最高优先级先命中 `AutogradCUDA` 核函数（位于生成的 `VariableType` 中）；该包装层保存前向输入、挂接 `MmBackward0` 到输出张量后，**剔除 `Autograd` 位掩码**再次调 `Dispatcher`，这一次直接落入 `CUDA` 后端调用 cuBLAS。`torch.inference_mode()` 之所以比 `torch.no_grad()` 更快，正是因为它在线程局部状态（TLS）中直接屏蔽了 `ADInplaceOrView` 与版本计数更新，连这一层轻包装都跳过。
  2. **`CUDACachingAllocator` 分块切分、合并与 `ExpandableSegment`**：分配器在 `small_blocks`（$\le 1\text{ MB}$，以 `2 MB` Segment 申请）与 `large_blocks`（$> 1\text{ MB}$，以 `20 MB` 起步申请）两棵红黑树/有序集合里按 Best-Fit 查找空闲 `Block`；块过大就 `split`，释放时若前后物理相邻块也空闲就 `coalesce` 合并。开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后，底层不再一次性 `cudaMalloc` 固定大小的物理连续段，而是调用 CUDA 驱动 VMM API（`cuMemAddressReserve` 预留巨型连续虚拟地址区间 + 按需 `cuMemCreate`/`cuMemMap` 挂接离散物理显存页），让逻辑连续大张量可以跨越碎片化物理页无缝生长。
  3. **多 CUDA Stream 异步同步与 `record_stream()` 显存安全契约**：
     - 同一个 CUDA Stream 内所有 Kernel 严格 FIFO 串行；但 **Stream A 与 Stream B 之间没有任何隐式顺序**！跨流同步的零 CPU 阻塞正统姿势是 `ev = torch.cuda.Event(); ev.record(stream_a); stream_b.wait_event(ev)`（纯 GPU 硬件信号量等待，CPU 丝毫不卡顿）。
     - **致命 UAF（Use-After-Free）陷阱**：假如张量 `x` 在 `stream_a` 分配并计算，随后传给 `stream_b` 异步通信或消费，但 Python 主线程在 `stream_a` 上很快就 `del x` 了。`CUDACachingAllocator` 默认只看分配流 `stream_a` 的进度，可能会在 `stream_b` **还没读完 `x` 之前就把这块显存重新分给新张量并写脏**！正确做法是在跨流消费前显式调用 **`x.record_stream(stream_b)`**——分配器会在释放该块时向 `stream_b` 插入一个 `CUDAEvent`，放进延迟释放队列，直到 `process_events()` 确认 `stream_b` 已真正越过该事件才允许复用这块显存。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点背后的框架设计范式由 **Paszke et al.（NeurIPS 2019, *PyTorch: An Imperative Style, High-Performance Deep Learning Library*）** 与 **Stanford CS336 基准测试规范** 共同奠定：

- **必须内化的四条 GPU 性能与显存工程铁律**：
  1. **基准测试四步法（CS336 Discipline）**：固定输入与随机种子 → 预热 $5\text{–}20$ 次（消除 Context/cuBLAS 初始化与 GPU 升频抖动）→ 用 `torch.cuda.Event(enable_timing=True)` 包裹多次迭代并在读耗时前调用 `torch.cuda.synchronize()` → 报告中位数耗时及换算后的 `Achieved TFLOPS` / `GB/s`（绝不拿 `time.perf_counter()` 裸测异步 GPU 算子）。
  2. **热循环“零隐式同步”检查清单**：严禁在每个训练/Decode Step 中随意执行 `.item()`、`.cpu()`、`print(tensor)`、`torch.nonzero()`、`if tensor > 0:` 或 `torch.cuda.empty_cache()`；若需记录标量 loss，先在 GPU 端做张量累加，每 $N$ 步（如每 50 步）批量同步一次。
  3. **防隐式拷贝原则**：在性能关键路径（Attention / RoPE / KV-Cache 切片）一律优先用 `x.view(...)` 而非 `x.reshape(...)`，借 `RuntimeError` 强制暴露不连续性；对 `expand()` 生成的 `stride=0` 广播视图做原地写入前必须先 `.clone()`。
  4. **三组显存数字对账规范**：排查 OOM 时固定同时记录 `allocated`、`reserved`、`max_memory_allocated` 与 `nvidia-smi`，一旦发现 `reserved - allocated` 占比超过 20% 立即开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 并抓 Memory Snapshot。
- **跨阶段精准衔接**：
  - **紧接下一跳（同阶段剖析编译层）**：进入 [pytorch-profiler](/notes/00-foundations/pytorch-profiler/)，用 `torch.profiler` + Perfetto 亲眼验证本节讲的 CPU 发射提前量、`.item()` 同步断崖与显存瀑布图，并迈入 `torch.compile` 编译融合栈。
  - **直通阶段 3（GPU 底层架构）**：进入 [gpu-architecture](/notes/03-ai-infra-basics/gpu-architecture/)，把本节的 CUDA Stream 队列与 TFLOPS 指标下沉到 SM、Warp 调度器、Tensor Core 与 HBM 带宽的真实硬件模型中。
  - **直通阶段 4（大模型训练显存账本与 ZeRO）**：在 [train-memory-zero](/notes/04-ai-infra-advanced/train-memory-zero/) 中，本节的 Autograd Saved Tensors 与 $16\Psi$ 静态显存账本将直接扩展为激活重计算（Activation Checkpointing）和 ZeRO-1/2/3 多卡分片显存与通信精确公式。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **经典神文 / 论文** | Edward Z. Yang *PyTorch Internals* & Paszke et al.（NeurIPS 2019） | `Tensor`/`Storage`/`Stride`/`Dispatcher`/`Autograd` 五大抽象与命令式高性能设计取舍 | [blog.ezyang.com/2019/05/pytorch-internals](http://blog.ezyang.com/2019/05/pytorch-internals/) |
| **顶级公开课** | `Stanford CS336`（Lectures 1–6） | 精确显存字节对账、异步 CUDA 执行模型与严谨 GPU 基准测试纪律 | [github.com/stanford-cs336](https://github.com/stanford-cs336) |
| **公开课 / 标杆源码** | `CMU 10-414 / 714`（Needle） | Tape/DAG 反向拓扑自动微分、Strided `NDArray` 与自定义 CUDA 算子垂直打通 | [dlsyscourse.org](https://dlsyscourse.org/) |
| **交互谜题库** | `srush/Tensor-Puzzles` | 零拷贝 `stride=0` 广播视图与无中间副本张量变换直觉 | [github.com/srush/Tensor-Puzzles](https://github.com/srush/Tensor-Puzzles) |
| **硬核社区公开课** | `GPU MODE` Lectures | PyTorch Dispatcher 源码导读、`CUDACachingAllocator` 碎片治理与多 Stream 同步契约 | [github.com/gpu-mode/lectures](https://github.com/gpu-mode/lectures) |
| **标杆源码 / 官方文档** | `pytorch/pytorch`（`c10`/`ATen`）& PyTorch CUDA Docs | `TensorImpl.h`、`Dispatcher.h`、`CUDACachingAllocator.cpp`、`record_stream()` 与 `expandable_segments` | [CUDACachingAllocator.cpp](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp) / [CUDA Semantics](https://pytorch.org/docs/stable/notes/cuda.html) |

## 5. 知识掌握清单
- [ ] 讲清 `TensorImpl` 元数据与 `UntypedStorage` 底层缓冲区的分离关系，能手算任意 `stride`/`offset` 字节地址
- [ ] 准确区分零拷贝 View（`transpose`/`slice`/`expand`/`view`）与可能触发显存拷贝的操作（`reshape`/`contiguous`/高级索引）
- [ ] 理解 `expand()` 如何通过把 `stride` 置为 `0` 实现零显存广播，以及何时会导致写冲突
- [ ] 讲清 Python → C++ ATen Dispatcher（`DispatchKeySet`）→ Autograd → CUDA Kernel 的完整调用链路
- [ ] 明确训练前向 Saved Tensors 的显存占用来源，以及 `torch.inference_mode()` 比 `torch.no_grad()` 更快的底层原因
- [ ] 掌握 GPU 精确计时三要素（Warmup + `torch.cuda.Event(enable_timing=True)` + `synchronize()`）并会换算 TFLOPS
- [ ] 能识别并排查训练/推理热循环中的隐式 CPU-GPU 同步点（`.item()`、`.cpu()`、`torch.nonzero()`、`if tensor:`）
- [ ] 理解 `CUDACachingAllocator` 的 `allocated` / `reserved` / `nvidia-smi` 三组数字差异与 `expandable_segments:True` 原理

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（CPU / 单卡 GPU 双适配）**：先打开 [`./labs/exercise.py`](./labs/exercise.py) 补全零拷贝 Stride 检查、精度字节/GiB 换算、Transformer 算力拐点与地址偏移公式，再运行 `python scripts/run-labs.py --node pytorch-internals` 从 RED 跑成 GREEN；运行 `--mode bugs` 可复现异步假计时与非连续 `view()` / `expand()` 陷阱，有 GPU 时还可运行 `python ./labs/benchmark.py` 实测真实 TFLOPS（详见 [`./labs/README.md`](./labs/README.md)）。

### Lab 1：Stride 零拷贝验证、同步计时偏差与实测 TFLOPS
- **目标文件**：`./labs/stride_and_timing.py`
- **操作步骤**：
  1. 在单卡 GPU 上运行第 3 节的 `check_views_and_strides` 与 `bench_cuda_timing`，将矩阵尺寸从 $N=512$ 扫描到 $N=8192$（步进 2 倍），记录每档的 `wrong_ms`、`right_ms`、偏差倍率与实测 FP16 TFLOPS。
  2. 将实测峰值 TFLOPS 与你显卡的官方 FP16 Tensor Core 理论算力（例如 RTX 4090 非稀疏 FP16 约 `165 / 330 TFLOPS`，RTX 3090 约 `142 TFLOPS`）相除，计算硬件算力利用率（MFU 雏形）。
  3. 额外构造一个 `x = torch.randn(4096, 4096, device="cuda")` 并对比 `x.sum()` vs `x.T.sum()` vs `x.T.contiguous().sum()` 的执行耗时。
- **预期观察**：$N=4096$ 时错误计时通常比真实 GPU 耗时偏小 `20×–100×`；小尺寸 $N=512$ 时算力利用率极低（受 Launch 延迟与 SM 占用率不足拖累），$N \ge 4096$ 时迅速逼近显卡理论峰值。
- **常见踩坑**：在笔记本 GPU 上连续跑满载基准可能触发温度降频（Thermal Throttling），建议每次测量前做简短 Warmup 并取中位数（Median）而非平均值。

### Lab 2：隐式同步惩罚（`.item()` 杀手）与 `CUDACachingAllocator` 显存池观测
- **目标文件**：`./labs/allocator_and_sync.py`
- **操作步骤**：
  1. 写一段 500 步的小型前向热循环（每步执行 2 次 `1024×1024` FP16 矩阵乘并求标量 `loss`），对比两种写法：
     - **A（高频同步）**：每步立刻执行 `total += loss.item()`；
     - **B（延迟同步）**：循环内用 GPU 标量累积 `total_gpu += loss.detach()`，500 步结束后仅调一次 `total_gpu.item()`。
  2. 编写显存池实验：循环分配 512 MB → 打印 `allocated`、`reserved` 与另开终端 `nvidia-smi` 的真实显存 → `del` 后再打印三者 → 调 `torch.cuda.empty_cache()` 后再打印三者，并测试把 `torch.cuda.empty_cache()` 塞进 100 步训练循环内外的吞吐量退化。
- **预期观察**：写法 B 比写法 A 快 `2×–5×`（小算子场景差异更惊人）；`del` 后 `allocated` 归零但 `reserved` 与 `nvidia-smi` 不变；热循环内调用 `empty_cache()` 会引发显著性能回退。
- **常见踩坑**：验证延迟同步收益时务必在循环最外层加 `torch.cuda.synchronize()`，否则写法 B 会因为异步没算完而测出虚假极低耗时。

## 7. 过关自检题（含折叠参考要点）

1. **为什么在 GPU 基准测试前必须做 Warmup（预热），且必须用 `torch.cuda.Event` 配合 `synchronize()` 而不是直接用 `time.perf_counter()`？**

<details>
<summary>参考思路与关键要点</summary>

- **必须 Warmup**：首次执行算子会触发一次性冷启动开销——CUDA 运行时上下文初始化、cuBLAS/cuDNN 句柄和工作区显存分配、算子 JIT 编译/缓存加载，以及显卡频率从 Idle 爬升到 Boost Clock。不预热会严重污染实测数据。
- **必须同步 + `cuda.Event`**：PyTorch CUDA 调用是异步的，`a @ b` 在 CPU 端只花 `~15 µs` 把 Launch 命令压入 Stream FIFO 就返回了，直接用 `perf_counter()` 测不到真实 GPU 耗时。`cuda.Event` 直接把硬件时间戳指令插入 CUDA Stream 队列，与前后算子严格串行执行，`synchronize()` 后读取 `elapsed_time` 才能精准剔除 CPU 发射开销拿到真实 GPU 执行时长。

</details>

2. **`del x` 之后，为什么 PyTorch 默认不立刻调用 `cudaFree` 把显存还给操作系统，而是保留在 `CUDACachingAllocator` 池里？什么时候才应该调用 `torch.cuda.empty_cache()`？**

<details>
<summary>参考思路与关键要点</summary>

- **不立刻 `cudaFree` 的两大原因**：(1) `cudaMalloc`/`cudaFree` 是昂贵的驱动级系统调用（毫秒级），而训练/推理每一步要创建销毁成千上万个临时激活张量；(2) 更致命的是，`cudaFree` 会**隐式触发全局设备同步**，强行排空所有 CUDA Stream，彻底破坏 CPU-GPU 异步流水线。留在缓存池里再次分配只需 `~1 µs` 且零同步。
- **关于 `empty_cache()`**：在 PyTorch 自身 OOM 前，Caching Allocator **会自动尝试释放缓存块重试**，因此“每步调 `empty_cache()` 防 OOM”是常见误区，不仅防不住真峰值 OOM，反而疯狂触发 `cudaFree` 拖慢训练。只有在多进程共享同一张 GPU 需要让出空闲显存给别的进程，或排查显存碎片基准时才需要手动调用。

</details>

3. **为什么在训练或推理热循环里频繁调用 `loss.item()` 或 `torch.nonzero()` 会严重拖慢 GPU 吞吐？**

<details>
<summary>参考思路与关键要点</summary>

- `loss.item()` 需要把 GPU 显存中的标量值拷贝回 CPU 内存构造 Python `float`，因此被迫阻塞等待 CUDA Stream 中排在它前面的**所有未完成 Kernel 全部算完**（隐式 `cudaStreamSynchronize`）。原本领先 GPU 几十个算子的 CPU 发射队列瞬间被抽干，GPU 陷入等 CPU 重新发指令的空泡停顿。
- `torch.nonzero(mask)` 同理：输出张量的形状取决于 GPU 里有多少个非零元素（Data-Dependent Shape），CPU 端必须在把新张量交给后续算子前知道它的 `shape` 来分配内存，因此被迫触发隐式 D2H 同步！工程上应把日志打印改为每 $N$ 步同步一次，或用 GPU 端掩码乘法/定长操作替代 `nonzero()`。

</details>

4. **为什么说 `x.view(...)` 比 `x.reshape(...)` 在高性能 AI Infra 代码中更安全？`x.expand(...)` 零拷贝广播隐藏着什么写入陷阱？**

<details>
<summary>参考思路与关键要点</summary>

- `view()` 只修改 `TensorImpl` 的 `shape`/`stride`（绝对零拷贝），一旦张量在内存中不满足连续性兼容条件就立刻抛异常暴露问题；而 `reshape()` 会在不兼容时**静默回退为 `.contiguous()` 分配新显存并整块拷贝**，在性能敏感的 Attention/KV-Cache 代码中可能悄悄引入高昂的 HBM 流量与峰值显存飙升。
- `expand()` 把广播维度的 `stride` 设为 `0`，意味着多个逻辑索引指向**完全相同的物理内存地址**。如果对 `expand` 后的张量做原地写入（in-place，如 `x_exp += 1`），同一个物理元素会被并发/重复改写多次，产生未定义行为或数值错误，因此原地修改前必须先 `.clone()`。

</details>

5. **当 `torch.cuda.memory_allocated()` 只有 10 GB、`torch.cuda.memory_reserved()` 却高达 22 GB，结果申请一个 2 GB 新张量仍报 CUDA OOM 时，发生了什么？如何定位与治理？**

<details>
<summary>参考思路与关键要点</summary>

- 这是典型的 **显存外部碎片（External Fragmentation）**：Caching Allocator 池子里总共还有 12 GB 空闲显存，但因为此前变长序列反复分配/释放不同大小的张量，这些空闲空间被几个存活的小张量切碎成许多小于 2 GB 的离散“空洞”，无法满足连续 2 GB 物理地址请求。
- **治理手段**：(1) 开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，利用 CUDA 虚拟内存页映射把离散物理页拼成连续虚拟段，从根源消除外部碎片；(2) 对变长输入做 Bucketing（分桶定长对齐）或 PagedAttention 分页管理（将巨型连续 KV-Cache 拆成固定大小的 Block，直接打通 Stage 3 核心思想）。

</details>
