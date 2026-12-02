---
id: torch-compile-stack
title: torch.compile 编译栈
titleEn: torch.compile Stack
stage: 剖析编译层
stageEn: Profiling & Compile
stageOrder: 3
order: 2
prereqs: [pytorch-internals]
crossPrereqs: []
status: todo
deliverable: 实现 FX 图捕获/Graph Break 检测与算子融合 HBM 流量分析器，量化验证融合收益
---

# torch.compile 编译栈

> **章节定位**：`pytorch-internals` 让你看懂了 Eager 模式下每个算子如何逐一走 ATen Dispatcher 并异步排入 CUDA Stream；而在真实的大模型训练与推理中，逐算子执行会反复读写 HBM 并支付高昂的 Python 发射税。本节彻底拆解 PyTorch 2.x 的核心引擎 **`torch.compile`**——从 **TorchDynamo（PEP 523 字节码图捕获与 Guard）**、**AOTAutograd（联合前反向图与 Min-Cut 重计算）**、**PrimTorch（算子降维）** 到 **TorchInductor（算子融合与 Triton 代码生成）**，让你一眼诊断 Graph Break、动态 Shape 重编译风暴与算子融合的真实 HBM 带宽收益。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

为什么同样的 4 行激活函数代码，加上一行 `@torch.compile` 往往能快 **2×–4×**，而有时加上去反而变慢？用两个生活场景秒懂：

- **算子融合（Operator Fusion = “四次单点外卖”变成“一次合单配送”）**：
  - 在默认 Eager 模式下，执行 `y = gelu(x * scale + bias)` 时，GPU 就像一位严格按行执行的厨师：先把 `x` 和 `scale` 从冷库（**HBM 显存**）搬上灶台（**SRAM / 寄存器**），乘完之后**立刻搬回冷库**；接着再从冷库搬出中间结果和 `bias`，加完**又搬回冷库**；最后再搬出来算 `gelu`……真正计算只花了 1 微秒，**95% 的时间全花在来回搬运（HBM 读写）上**！
  - `torch.compile` 的算子融合把乘法、加法和 `gelu` 合并成**一个融合 Kernel**：把 `x`、`scale`、`bias` 一次搬进片上寄存器，连续算完所有步骤，只把最终结果 `y` 写回 HBM 一次，瞬间省掉一大半显存流量！
- **Graph Break 与 Guard（高速路口的“自动安检闸机”）**：
  - `torch.compile` 第一次跑你的 Python 函数时，会录下一段高速直通录像（**FX 计算图**），并在入口立几块安检牌（**Guard**，比如“输入必须是 BF16、维度必须是 2 维”）。下次再来符合条件的输入就直接上高速；
  - 如果你在函数里写了 `if x.sum().item() > 0:` 或调用了外部 C 扩展，编译器看不透运行时的真实数值，只能**在半路拉闸下高速（Graph Break）**，退回慢吞吞的 Python 解释器跑完这一行，再重新上高速——高速被切得支离破碎，融合机会也就丢光了！

运行下面 16 行极简 PyTorch 玩具（纯 CPU 即可运行），亲眼看到一行 `.item()` 如何把整张计算图劈成两半：

```python
import torch

def clean_fn(x, bias):
    return torch.relu(x * 2.0 + bias)

def broken_fn(x, bias):
    y = x * 2.0 + bias
    if y.sum().item() > 0:  # 依赖张量具体数值的 Python 分支 -> 强制 Graph Break！
        return torch.relu(y)
    return y

x, b = torch.randn(4, 8), torch.randn(8)
exp_clean = torch._dynamo.explain(clean_fn)(x, b)
exp_broken = torch._dynamo.explain(broken_fn)(x, b)
print(f"clean_fn : graphs={exp_clean.graph_count}, breaks={exp_clean.graph_break_count}")
print(f"broken_fn: graphs={exp_broken.graph_count}, breaks={exp_broken.graph_break_count}")
print("断点原因 :", exp_broken.break_reasons[0].reason.splitlines()[0])
```

**进入本节前记住这 3 个词**：
1. **TorchDynamo 与 Graph Break**：靠 CPython 帧评估钩子（PEP 523）在字节码层无侵入抓取 FX 图；遇到数据依赖分支或 `.item()` 就被迫断图退回 Python。
2. **Guard 与重编译（Recompile）**：编译好的高速图只在 Guard 条件满足时复用；变长序列如果不标记动态维度（`dynamic=True` / `SymInt`），每个新长度都会触发重编译风暴。
3. **算子融合（Operator Fusion）**：TorchInductor 把连续访存受限（Memory-Bound）的逐点/归约算子合进同一个 Triton/C++ Kernel，直接把中间结果留在 SRAM/寄存器里，大幅削减 HBM 读写字节数。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在现代 Transformer 训练（RMSNorm → Residual → SwiGLU → RoPE → CrossEntropy）与推理 Decode 阶段，绝大多数非 GEMM 算子都处于 **Memory-Bound（访存受限）** 区间，Eager 执行暴露出四个系统级死穴：

1. **HBM 带宽浪费（中间激活往返墙）**：以一条 4 步逐点链 `add_bias -> mul_scale -> gelu -> mask` 为例（张量大小 $N$ 字节），Eager 模式会发射 4 个独立 Kernel，每次把输入读进芯片、把中间张量写回 HBM 再在下个 Kernel 读出，累计搬运 $11N$ 字节；而融合后的单个 Kernel 仅在入口读一次原始输入与外部参数、在出口写一次结果，只需 $5N$ 字节——**同样一块 GPU，带宽开销直接砍掉一半以上**！
2. **CPU 发射税（Python & ATen Dispatch Overhead）**：Decode 阶段单卡 Batch 较小时，一个短小 Elementwise Kernel 在 GPU 上仅耗时 `3–8 µs`，但 Python 解释器 + ATen Dispatcher 发射一次 Kernel 需要 `15–30 µs`——**GPU 一大半时间在等 CPU 发指令（CPU-Bound 气泡）**。
3. **隐形 Graph Break 悄悄废掉优化**：开发时加了 `torch.compile`，日志没开 `fullgraph=True`，结果代码里隐藏着 `print(loss)`、`.item()`、字典动态改键或非追踪库调用，编译后实际被切成了 12 个碎图，既没融合上又多付了 Guard 校验税，性能甚至**倒退**。
4. **变长输入引发重编译风暴（Recompilation Thrash）**：LLM 请求的 `seq_len` 每次都在变化（`128, 129, 134, 211...`）。如果不开启符号动态形状（Symbolic Shapes / `SymInt`），静态 Shape Guard 每次失配都会触发重编译，直到撞上 `cache_size_limit`（默认 8 次）直接放弃编译退回 Eager！

```mermaid
flowchart LR
    A["Python 字节码 (CPython PEP 523 Frame Hook)"] --> B["TorchDynamo 符号执行 + Guard 生成"]
    B -->|"命中静态/符号 Guard"| C["FX Graph IR (ATen 算子图)"]
    B -->|"遇到 .item() / 数据依赖分支"| X["Graph Break: 退回 Python Eager 再续接下一子图"]
    C --> D["AOTAutograd: 联合前反向图 + PrimTorch 降维"]
    D --> E["Min-Cut Partitioner (决定激活存 HBM 还是重算)"]
    E --> F["TorchInductor (依赖分析 + 算子融合调度)"]
    F --> G["Triton (GPU) / OpenMP C++ (CPU) 融合内核"]
    G -.->|"可选 mode=reduce-overhead"| H["CUDA Graph 整图录制回放 (零 CPU 发射税)"]
```

## 2. 核心原理深挖

### 2.1 `torch.compile` 四层编译栈职责边界

PyTorch 2.x 之所以能在不牺牲 Python 动态灵活性的前提下拿到接近手写 CUDA 的性能，靠的是四层职责高度解耦的流水线：

| 层级 | 核心组件 | 输入 → 输出 | 解决的核心系统问题 |
| :--- | :--- | :--- | :--- |
| **前端图捕获层** | **TorchDynamo** | Python Bytecode → FX Graph + Guards + Resume Fn | 通过 PEP 523 拦截帧执行，无需改模型代码即可安全抓取子图；遇不支持语法优雅断图而非崩溃 |
| **自动微分与切分层** | **AOTAutograd** | Forward FX Graph → Forward + Backward Joint Graph | 在编译期提前追踪出反向计算图，让**反向传播同样享受算子融合**，并用 Min-Cut 决策激活重计算 |
| **算子规范化层** | **PrimTorch** | 2000+ ATen 算子 → ~250 Core ATen / Prim Ops | 极大收敛后端需要实现的算子数量，避免为上千个语义重复的 API 分别手写代码生成器 |
| **后端代码生成层** | **TorchInductor** | 规范化 FX Graph → Triton / C++ 融合内核 | Define-by-Run Loop-level IR，执行点算/归约算子融合、访存布局优化与自动调优（Autotune） |

### 2.2 Graph Break 机理、Guard 校验与 0/1 特化法则

#### 为什么不能把所有 Python 代码都塞进一张静态图？
TorchDynamo 本质是一个**轻量级 Python 字节码抽象解释器**。它逐条扫描 `co_code` 字节码，把张量包装为 `TensorVariable`（只记录元信息如 `shape`、`dtype`、`device`，不执行真实计算），把算子调用录制成 FX Node。一旦遇到以下四类操作，符号解释器无法推演后续控制流，必须插入 **Graph Break**，并动态合成一个 **Continuation / Resume Function** 负责断点之后的字节码：

1. **Data-Dependent Control Flow（数据依赖控制流）**：`if x.sum() > 0:`、`x.item()`、`.tolist()`、`.nonzero()`（输出 Shape 依赖张量内容）。
2. **不可追踪的副作用与外部 C 扩展**：I/O 日志（`print`）、调用未注册的第三方 C++/NumPy 库或原地修改外部全局状态。
3. **动态异常与复杂 Python 反射**：在热路径中捕获运行时张量异常或动态 `exec`/`setattr`。
4. **显式编译器屏障**：`torch._dynamo.graph_break()`（有时在推理框架如 vLLM 中刻意使用，用于把自定义 FlashAttention/PagedAttention 算子隔离在分段编译之外）。

#### Guard 机制与 `SymInt` 0/1 特化法则
每次捕获 FX 图时，Dynamo 会记录一份 **Guards 清单**（例如：`L['x'].size()[0] == 4`, `L['x'].dtype == torch.bfloat16`, `L['x'].stride()[1] == 1`），并编译成极快的 C++ Guard 校验函数。每次函数被再次调用时，先花 `~1–3 µs` 检查 Guard：
- **全部通过**：零 Python 开销直接跳入已编译产物；
- **任一失配**：触发重新追踪与重编译；若同一帧触发超过 `torch._dynamo.config.recompile_limit`（默认 8 次），该帧被标记为 `fail_to_compile` 永久退回 Eager！
- **动态维度（`dynamic=True` / `torch._dynamo.mark_dynamic`）与 0/1 特化**：开启符号形状后，变化的维度会被抽象为符号整数 `s0`（`SymInt`），生成一份支持任意长度的通用 Triton 内核。但 PyTorch 2 有一条极易踩坑的**0/1 特化法则（0/1 Specialization Rule）**：维度为 `0`（空张量）或 `1`（可能触发广播语义改变、步长退化）的输入**永远被单独特化**，只有 `dim >= 2` 才会落入通用 `SymInt` 缓存槽——因此如果你的测试集里先喂了 `batch=1` 再喂 `batch=4, 8, 16`，你会观测到正好 **2 次编译**（一次特化给 `1`，一次通用给 `>=2`），之后全部命中缓存！

### 2.3 算子融合（Operator Fusion）与 HBM 流量定量账本

回顾 `pytorch-internals` 与 Roofline 模型：对于逐点算子（Elementwise）与轻量归约算子（LayerNorm / RMSNorm / Softmax），算术强度（Arithmetic Intensity）通常仅 `0.25–2 FLOPs/Byte`，远低于现代 GPU 的拐点（H100 BF16 约 `295 FLOPs/Byte`），因此执行时间几乎完全正比于 **HBM 读写总字节数**：

$$
T_{\text{mem-bound}} \approx \frac{\text{Bytes}_{\text{read}} + \text{Bytes}_{\text{write}}}{\text{HBM Bandwidth}}
$$

考虑一条长度为 $K$ 的可融合逐点算子链（例如 `add_bias -> mul_scale -> silu -> residual_add`），中间各步产生的张量与输入张量规模均为 $B_{\text{tensor}} = N \times \text{sizeof}(\text{dtype})$ 字节，第 $i$ 步除了消费上一步输出（第 0 步消费 $I_0$ 个初始张量）外，还额外从 HBM 读取 $e_i$ 个外部张量（如 `bias`、`scale`、`residual`）：

- **Eager 逐算子总 HBM 流量**：每步都把输出落盘回 HBM，下一步再读回来：

  $$
  \text{Bytes}_{\text{eager}} = B_{\text{tensor}} \cdot \left(I_0 + 2(K - 1) + 1 + \sum_{i=0}^{K-1} e_i\right) = B_{\text{tensor}} \cdot \left(I_0 + 2K - 1 + \sum_{i=0}^{K-1} e_i\right)
  $$

- **Inductor 融合单 Kernel 总 HBM 流量**：所有 $K-1$ 个中间张量全程驻留寄存器/SRAM，彻底省去 $2(K-1)$ 次 HBM 读写：

  $$
  \text{Bytes}_{\text{fused}} = B_{\text{tensor}} \cdot \left(I_0 + 1 + \sum_{i=0}^{K-1} e_i\right)
  $$

- **流量压缩比（理论最高加速上限）**：

  $$
  \text{Traffic Reduction} = \frac{\text{Bytes}_{\text{eager}}}{\text{Bytes}_{\text{fused}}} = 1 + \frac{2(K - 1)}{I_0 + 1 + \sum e_i}
  $$

**哪些算子能融、哪些不能融？**
- **Pointwise + Pointwise**：无条件水平/垂直融合（如 `bias + scale + gelu + dropout`）。
- **Pointwise + Reduction（如 RMSNorm / Softmax / CrossEntropy）**：可融合进同一个行内归约 Triton Kernel（将前驱/后继逐点变换塞进归约循环体内）。
- **GEMM / MatMul 边界**：独立大矩阵乘通常调用 cuBLAS/CUTLASS 或专门的模板化 Triton GEMM，作为天然融合屏障切分前后两组 Pointwise 融合区；仅简单 Epilogue（如 `MatMul + Bias + GELU`）在模板支持时可融合。

### 2.4 AOTAutograd Min-Cut 重计算与 CUDA Graphs 协同

在训练场景下，`AOTAutograd` 把前向图与反向图拼接成一张 **Joint Graph**，再用 **Min-Cut Partitioner（最小割切分器）** 回答一个经典权衡问题：**前向算出的中间激活，到底应该存进 HBM 留给反向用，还是直接丢掉、等反向时在寄存器里顺手重算一遍？**

- 对于 **便宜的逐点算子**（如 `exp`、`sigmoid`、`relu`、`mul`、`add`），把它们产生的激活写回 HBM 再在反向读出，带宽耗时远大于在反向 Kernel 里花几个周期重算一遍——Min-Cut 会主动将其划入**重计算侧（Rematerialize）**，同时降低显存峰值与 HBM 流量！
- 对于 **昂贵的计算密集型算子**（如 `MatMul`、`FlashAttention`），重算代价极高，Min-Cut 会将其输出明确标记为 **Saved Tensor** 存入 HBM。

最后，当开启 `torch.compile(model, mode="reduce-overhead")` 时，Inductor 会在每个稳定子图外层自动包一层 **CUDA Graph**（先录制完整 Kernel 序列与固定内存地址，再由 CPU 一条指令整图发射），把残余的 Python/CUDA Launch 税压到接近于零——这也是推理框架（vLLM / SGLang）在 Decode 阶段压榨低延迟的核心手段。

## 3. 工程实战与最小可运行代码

下面这段纯 CPU 可运行的 PyTorch 脚本完整演示了三个生产诊断动作：① 使用 `torch.fx.symbolic_trace` 抽取模块算子序列；② 使用 `torch._dynamo.explain` 量化检测正常路径与含 `.item()` 分支的 Graph Break 差异；③ 基于真实算子链计算 Eager vs 融合后的 HBM 字节流量节省比。

```python
"""torch.compile 编译栈三件套诊断脚本（纯 CPU 即可运行）。"""
from __future__ import annotations

import torch
import torch.nn as nn


class FusedMLPBlock(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.scale = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        # 连续 3 个可融合逐点操作：mul -> gelu -> add(residual)
        return torch.nn.functional.gelu(h * self.scale) + residual


def analyze_fx_and_dynamo() -> None:
    torch._dynamo.reset()
    block = FusedMLPBlock(16)
    gm = torch.fx.symbolic_trace(block)
    ops = [
        (n.name, n.op, str(n.target))
        for n in gm.graph.nodes
        if n.op not in ("placeholder", "output")
    ]
    print("FX 捕获到的执行节点序列:")
    for item in ops:
        print(" ", item)

    x, res = torch.randn(4, 16), torch.randn(4, 16)
    exp_ok = torch._dynamo.explain(block)(x, res)
    print(f"\n无断点模块: graphs={exp_ok.graph_count}, breaks={exp_ok.graph_break_count}, ops={exp_ok.op_count}")

    def leaky_fn(t: torch.Tensor) -> torch.Tensor:
        z = torch.relu(t + 1.0)
        if z.mean().item() > 0.5:  # 隐形 Graph Break 杀手
            z = z * 0.5
        return z + 2.0

    exp_bad = torch._dynamo.explain(leaky_fn)(x)
    print(f"含 .item() 函数: graphs={exp_bad.graph_count}, breaks={exp_bad.graph_break_count}")
    if exp_bad.break_reasons:
        print("  断点根因:", exp_bad.break_reasons[0].reason.splitlines()[0])


def compare_fusion_hbm(num_elements: int = 4096 * 4096, dtype_bytes: int = 2) -> None:
    # 模拟: x -> add_bias(+1 extra) -> mul_scale(+1 extra) -> gelu(+0) -> add_residual(+1 extra)
    extra_reads = [1, 1, 0, 1]
    k = len(extra_reads)
    tensor_bytes = num_elements * dtype_bytes
    eager_transfers = 1 + 2 * (k - 1) + 1 + sum(extra_reads)
    fused_transfers = 1 + 1 + sum(extra_reads)
    print(
        f"\n[HBM 流量账本 BF16 16M elems] "
        f"Eager={eager_transfers * tensor_bytes / 1e6:.1f} MB vs "
        f"Fused={fused_transfers * tensor_bytes / 1e6:.1f} MB "
        f"(带宽流量压缩 {eager_transfers / fused_transfers:.2f}x)"
    )


if __name__ == "__main__":
    analyze_fx_and_dynamo()
    compare_fusion_hbm()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **PyTorch 2 论文（ASPLOS '24）**、**`pytorch/pytorch` 编译器源码** 以及 **vLLM / SGLang 生产编译集成** 贯通起来，看懂现代深度学习编译器的设计哲学转变：

1. **为什么第一代静态图编译器（TorchScript / XLA 早期追踪）在 Python 生态屡屡碰壁？** 传统编译器要求“整段模型代码必须 100% 可静态捕获”，一旦研发人员在模型里塞了一句日志、第三方 tokenizer 或动态字典就彻底报错瘫痪。**TorchDynamo** 的划时代突破在于放弃“全有或全无”，转而直接在 CPython **PEP 523 Frame Evaluation API** 层捕获字节码——**能融的绝不放过，不能融的就地安全 Graph Break 交还 Python，再无缝接回下一张图**。
2. **为什么必须把 Autograd 拉进编译期（AOTAutograd）？** 如果只在 Eager 自动微分里分别编译前向和反向，就无法做跨前反向的 **Min-Cut 激活重计算** 与反向逐点融合，也无法消除 Autograd 节点创建的 CPU 税。AOTAutograd 把 `fw + bw` 合并成联合 FX 图，让同一套 Inductor 融合与显存规划器同时加速前向和反向。
3. **为什么工业推理引擎（vLLM / SGLang）对 `torch.compile` 采取“分段编译 + Piecewise CUDA Graph”？** 在 LLM 推理里，PagedAttention / FlashInfer 依赖复杂的变长块表与高度手写的定制 CUDA 内核，Inductor 无法超越它，也不该把它硬塞进单一静态 CUDA Graph。vLLM V1 通过注册自定义不透明算子（Custom Op）作为切分点，让 `torch.compile` 专注融合 Attention 之外的所有 **RMSNorm + RoPE + QKV/MLP 残差链**，再按分段录制 Piecewise CUDA Graph，把通用编译器的灵活性和定制 Attention 内核的极限速度融为一体。

### 4.2 标杆源码深度拆解（`pytorch/pytorch` 关键路径与工程取舍）

| 源码路径（`pytorch/pytorch`） | 核心职责 | 必须盯住的工程细节与取舍 |
| :--- | :--- | :--- |
| `torch/_dynamo/eval_frame.py` | PEP 523 CPython 帧评估拦截入口、缓存查找与重编译上限管理 | 用 C 扩展（`_C._dynamo.eval_frame`）实现微秒级 Guard 检查路径，命中缓存时彻底绕过 Python 侧 Dynamo 逻辑 |
| `torch/_dynamo/symbolic_convert.py` | `InstructionTranslator` 字节码抽象解释器与 Graph Break 切分器 | 逐条翻译 Python 字节码；遇不可追踪指令时调用 `output.compile_subgraph()` 并动态生成 `resume_in_*` 续跑字节码函数 |
| `torch/_dynamo/guards.py` | Guard 表达式生成、0/1 形状特化与 `SymInt` 符号约束构建 | 将大量 Python 约束降编译为 C++ `GuardManager` 树，控制热路径 Guard 校验延迟在 `~1–3 µs` |
| `torch/_functorch/aot_autograd.py` & `partitioners.py` | 联合前反向图捕获与 **Min-Cut Partitioner** | 使用最大流最小割（`min_cut_rematerialization_partition`）在“保存中间激活的显存/带宽成本”与“反向重算成本”之间求最优切分 |
| `torch/_inductor/scheduler.py` & `codegen/triton.py` | 节点依赖图、算子融合评分（`can_fuse`）与 Triton Kernel 生成 | 将逐点/归约节点按循环维度对齐并合入单个 `TritonKernel`，用 `TORCH_LOGS="output_code"` 可直接导出生成的可读 Triton 源码 |

**关键工程取舍**：`torch.compile` 不是零成本魔法——首次编译可能耗费数秒到数分钟（受 `max-autotune` 的矩阵分块搜索影响），且动态 Shape 如果没有正确约束 `mark_dynamic`，重编译成本会彻底吞噬收益。线上推理服务必须配合 **预热（Warmup）+ 编译产物磁盘缓存（`TORCHINDUCTOR_CACHE_DIR`）+ 分桶 Shape 策略** 才能稳定兑现加速。

### 4.3 核心论文与排障命令速查

1. **PyTorch 2 论文（ASPLOS 2024）— *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation***（Ansel et al.）
   - 系统论证了 TorchDynamo + AOTAutograd + PrimTorch + TorchInductor 如何在 163 个真实开源模型上做到 **93%+ 零代码修改编译成功率**，并取得 **~1.5×–2.3×** 平均训练加速。
2. **线上必背四大诊断环境变量**：
   - `TORCH_LOGS="graph_breaks"`：打印所有 Graph Break 的精确代码行号与原因；
   - `TORCH_LOGS="recompiles"`：定位触发重编译的精确 Guard 差异（比如哪个维度从 `128` 变 `129`）；
   - `TORCH_LOGS="output_code"`：导出 TorchInductor 实际生成的 Triton / C++ 融合源码；
   - `torch.compile(fn, fullgraph=True)`：在 CI 中把任何隐形 Graph Break 直接升格为硬报错。

#### 跨阶段知识网络衔接

- **上游基础**：衔接 [`pytorch-internals`](/notes/00-foundations/pytorch-internals/)——先懂 `Storage/Stride`、ATen Dispatcher 和 CUDA 异步流，才能看穿 `torch.compile` 省掉的正是 Dispatcher 税和中间张量 HBM 搬运。
- **下游推理与内核优化**：衔接 [`triton-kernels`](/notes/03-ai-infra-basics/triton-kernels/)（亲手写 TorchInductor 生成的同类 Triton 融合内核）与 [`vllm-sglang-lab`](/notes/03-ai-infra-basics/vllm-sglang-lab/)（理解推理引擎的 Piecewise CUDA Graph 集成）。

## 5. 知识掌握清单
- [ ] 能脱口而出 `torch.compile` 四层架构（TorchDynamo → AOTAutograd → PrimTorch → TorchInductor）各自输入输出与职责
- [ ] 能用 `torch._dynamo.explain` 和 `TORCH_LOGS="graph_breaks,recompiles"` 精准揪出代码中的隐形 Graph Break 与重编译源头
- [ ] 掌握 4 类典型 Graph Break 触发场景（`.item()`、数据依赖分支、外部 I/O、不可追踪库）及其无断点改写手法（如 `torch.where`）
- [ ] 讲清静态 Shape Guard、动态符号维度（`SymInt`）与 PyTorch **0/1 特化法则**，避免变长序列重编译风暴
- [ ] 能手算任意算子链在 Eager vs 融合后的 HBM 读写字节数与流量压缩比，准确判断 `MatMul` 等融合屏障位置
- [ ] 理解 AOTAutograd Min-Cut 切分器如何权衡“保存中间激活占显存/带宽”与“反向重算便宜逐点算子”
- [ ] 理解 `mode="reduce-overhead"`（CUDA Graph）与推理引擎 Piecewise Compilation 的适用场景与边界限制

## 6. 红灯驱动动手 Kata
> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU，无需 MSVC/Triton 工具链）**：
> 1. 先运行 `python scripts/run-labs.py --node torch-compile-stack` 确认初始红灯（`TODO`）；
> 2. 打开 `./labs/exercise.py`，依次实现 5 个核心函数：`inspect_dynamo_graph_breaks`、`capture_fx_op_sequence`、`estimate_hbm_traffic`、`detect_recompilation_thrash`、`plan_min_cut_rematerialization`；
> 3. 再次运行 `python scripts/run-labs.py --node torch-compile-stack` 直到 **5/5 PASS（GREEN）**；
> 4. 运行 `python scripts/run-labs.py --node torch-compile-stack --mode bugs` 亲眼复现 **隐形 Graph Break 碎图事故** 与 **未标记动态维度导致的 0/1 特化及重编译风暴**（参考实现见 `./labs/solution.py`）。

## 7. 过关自检题（含折叠参考要点）

1. **为什么把 `if x.sum().item() > 0: y = x * 2` 改写成 `torch.where(x.sum() > 0, x * 2, x)` 就能消除 Graph Break？两种写法在计算量上有什么工程取舍？**

<details><summary>参考思路与关键要点</summary>

- **消除断点原因**：`if x.sum().item() > 0:` 把张量数值拉回 CPU 标量并控制 Python 解释器跳转，TorchDynamo 在编译期无法预知分支走向，被迫插断图并同步 CPU-GPU 流水线；`torch.where` 把条件判断留在张量算子图内部，无需读回标量即可生成一整张可融合的静态/符号 FX 图。
- **工程取舍**：`torch.where` 会同时对两个分支求值（若某分支包含很重的计算，可能带来多余 FLOPs），但它省去了 CPU-GPU 同步停顿与断图后的融合损失；对于轻量逐点分支几乎必赚，对于极重分支才考虑 `torch.cond` 高阶控制流算子。

</details>

2. **假设一条 BF16 链为 `x -> add_bias -> mul_scale -> silu -> residual_add`（全部逐点可融合，每张量 32 MB）。请手算 Eager 模式与全融合单 Kernel 各自的 HBM 总流量与压缩比；如果中间插了一个不可融合的 `MatMul`，流量怎么变？**

<details><summary>参考思路与关键要点</summary>

- **全逐点 Eager**：4 个算子分别搬运 `(x, bias -> t1)` 3 份、`(t1, scale -> t2)` 3 份、`(t2 -> t3)` 2 份、`(t3, res -> out)` 3 份，合计 **11 份张量 = 352 MB**。
- **全融合 1 Kernel**：入口一次读入 `x, bias, scale, res` 共 4 份，片上连续算完写回 `out` 1 份，合计 **5 份张量 = 160 MB**，流量压缩 **2.20×**。
- **插入 `MatMul` 屏障**：`MatMul` 将前后切分为独立融合组（前驱组写回 HBM → `MatMul` 读入并写回 → 后继组读入并写回），核数从 1 变 3，跨边界处必须额外支付一次 HBM 落盘与重读。

</details>

3. **开启 `dynamic=True` 后，你依次输入形状为 `(1, 16)`、`(4, 16)`、`(8, 32)`、`(1, 64)`、`(16, 128)` 的张量。为什么不是只编译 1 次，而是触发了多次重编译？**

<details><summary>参考思路与关键要点</summary>

- **0/1 特化法则**：TorchDynamo 将维度值 `0` 和 `1` 视为可能改变广播语义与步长结构的特殊常量，不会直接泛化为通用 `SymInt`（`>= 2`）。
- 第 1 次 `(1, 16)` 编译出第 0 维特化为 `1`、第 1 维为 `SymInt`（或首次静态后在第 2 次泛化）的图；当 `(4, 16)` 到来时第 0 维变为 `>=2`，触发一次面向通用 `SymInt` 的编译；之后 `(8, 32)` 和 `(16, 128)` 直接命中通用图缓存，而 `(1, 64)` 命中 `dim0 == 1` 的特化图缓存。生产预热时应避免只用 `batch=1` 做 Warmup！

</details>

4. **AOTAutograd 的 Min-Cut 切分器为什么宁可“反向多算一遍 `gelu` 或 `mul`”，也不愿意把它们的输出存进 HBM？这与普通的 Gradient Checkpointing 有什么联系和区别？**

<details><summary>参考思路与关键要点</summary>

- **物理直觉**：逐点算子的计算成本远低于把一整张大激活张量写回 HBM 再在反向读出的带宽成本。在反向 Kernel 里顺手重算它们，既省了显存峰值，又往往让端到端速度**不降反升**（省掉了 HBM 带宽）。
- **与手工 Gradient Checkpointing 的区别**：手工 Checkpointing 通常按整个 Transformer Block 粗粒度丢弃所有激活（包含昂贵的 `MatMul` 和 `Attention`，牺牲约 33% 额外算力换取大幅显存下降）；而 AOTAutograd Min-Cut 是在算子图细粒度上自动执行最小割，优先只重算几乎零算力代价的 Memory-Bound 节点，把昂贵的 GEMM 输出保留下来。

</details>
