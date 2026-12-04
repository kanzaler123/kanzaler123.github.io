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

> **章节定位**：[`pytorch-internals`](/notes/00-foundations/pytorch-internals/) 让你看懂了 Eager 模式下每个算子如何逐一走 ATen Dispatcher 并异步排入 CUDA Stream；而在真实的大模型训练与推理中，逐算子执行会反复把庞大中间张量写回 HBM 又立刻读出，并支付高昂的 Python 发射税。本节彻底拆解 PyTorch 2.x 的核心编译引擎 **`torch.compile`**——从 **TorchDynamo（CPython PEP 523 字节码图捕获与 C++ Guard 树）**、**AOTAutograd（联合前反向图与最大流 Min-Cut 激活重计算）**、**PrimTorch（2000+ 算子降维至 ~250 Core ATen）** 到 **TorchInductor（Loop-level IR 算子融合与 Triton 代码生成）**，再到工业级推理引擎 **vLLM / SGLang 的 Piecewise CUDA Graph 分段编译集成**，让你具备一眼诊断 Graph Break、动态 Shape 重编译风暴、CUDA Graph 静态内存陷阱与算子融合真实带宽收益的生产级功力。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话白话本质
`torch.compile` 是在**不强迫你重写 Python 模型代码**的前提下，在字节码层把连续的小算子录制成计算图，交给后端合成为极少数融合 GPU 内核（Triton）并可选套上 CUDA Graph，从而同时消灭 **HBM 显存无谓往返** 与 **CPU Python 发射税** 的 JIT（即时）编译器。

### 0.2 生活类比：合单外卖 vs 高速安检闸机
为什么同样的 4 行激活函数代码，加上一行 `@torch.compile` 往往能快 **2×–4×**，而有时加上去反而变慢甚至 OOM？用两个生活画面秒懂：

- **算子融合（Operator Fusion = “四次单点外卖”合并成“一次合单配送”）**：
  - 在默认 Eager 模式下，执行 `y = gelu(x * scale + bias) + residual` 时，GPU 像一位死板按行干活的厨师：先把 `x` 和 `scale` 从冷库（**HBM 显存**）搬上灶台（**SRAM / 寄存器**），乘完之后**立刻搬回冷库**；接着再从冷库搬出中间结果和 `bias`，加完**又搬回冷库**；再搬出来算 `gelu`、再搬回去；最后再搬出来加 `residual`……真正做浮点运算只花了 1 微秒，**超过 90% 的时间全浪费在冷库与灶台的往返搬运（HBM 读写）上**！
  - `torch.compile` 的 TorchInductor 后端会把这 4 步合并成**一个融合 Triton Kernel**：把 `x`、`scale`、`bias`、`residual` 一次性搬进寄存器，在芯片内部一口气算完所有步骤，只把最终结果 `y` 写回 HBM 一次，显存搬运量直接腰斩！
- **Graph Break 与 Guard（高速路口的“自动 ETC 安检闸机”）**：
  - 首次执行被编译函数时，TorchDynamo 会录下一段高速直通录像（**FX 计算图**），并在高速入口立几块安检牌（**Guard**，例如“输入必须是 BF16、2 维张量、最后一维连续”）。后续调用只要过 ETC 闸机耗时 `~1–3 µs` 检查全部通过，就直接零 Python 开销飞驰进融合内核；
  - 如果你在函数半路写了 `if x.sum().item() > 0:`、打印日志 `print(loss)` 或调用未注册的第三方 C 扩展，编译器在编译期看不透运行时的真实数值或副作用，只能**在半路拉闸下高速（Graph Break）**，退回慢吞吞的 Python 解释器跑完那一行，再重新排队上高速——整条高速被劈得支离破碎，融合机会全丢光，还得每段都交一次安检税！

### 0.3 极简可跑玩具（纯 CPU 验证 `.item()` 如何把整张图劈成两半）

```python
import torch

def clean_fn(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # 纯张量运算：整段可捕获为 1 张完整 FX 图并融合为单个 Kernel
    return torch.relu(x * 2.0 + bias)

def broken_fn(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    y = x * 2.0 + bias
    if y.sum().item() > 0:  # 依赖张量具体数值的 Python 控制流 -> 强制 Graph Break！
        return torch.relu(y)
    return y

x, b = torch.randn(4, 8), torch.randn(8)
exp_clean = torch._dynamo.explain(clean_fn)(x, b)
exp_broken = torch._dynamo.explain(broken_fn)(x, b)
print(f"clean_fn : graphs={exp_clean.graph_count}, breaks={exp_clean.graph_break_count}, ops={exp_clean.op_count}")
print(f"broken_fn: graphs={exp_broken.graph_count}, breaks={exp_broken.graph_break_count}, ops={exp_broken.op_count}")
print("断点根因 :", exp_broken.break_reasons[0].reason.splitlines()[0])
```

**进入本节前记住这 3 个核心词**：
1. **TorchDynamo & Graph Break**：基于 CPython **PEP 523** 帧评估钩子在字节码层无侵入抓图；遇数据依赖分支或 `.item()` 优雅断图并生成 `resume_in_*` 续跑函数。
2. **Guard 与 0/1 特化法则**：编译产物受 C++ `GuardManager` 保护；即使开了 `dynamic=True`，维度 `0` 和 `1` 仍会被独立特化，只有 `dim >= 2` 才落入通用符号维度 `SymInt`。
3. **算子融合（Operator Fusion）与 Min-Cut**：TorchInductor 把连续 Memory-Bound 逐点/归约算子合进单 Triton Kernel；AOTAutograd 用最小割决定前向激活是存进 HBM 还是在反向寄存器里顺手重算。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） | 踩坑的真实代价 |
| :--- | :--- | :--- |
| **误区 1：“只要套上 `@torch.compile`，不管什么模型和算子都能自动快 2×–4×。”** | **`torch.compile` 只能榨干 Memory-Bound 逐点/归约算子的 HBM 冗余读写与 CPU 发射税。** 如果模型 85% 耗时已经压在大尺寸 `cuBLAS` GEMM 或手写 `FlashAttention-3` 上（Compute-Bound），`torch.compile` 带来的端到端加速往往只有 **10%–25%**；若存在隐形 Graph Break 或频繁重编译，甚至会**比 Eager 更慢**！ | 盲目给高大 Batch GEMM 密集层开 `max-autotune`，启动编译苦等 15 分钟，上线提速不足 5%，还把容器冷启动 SLA 彻底打穿。 |
| **误区 2：“`torch.compile` 没报错跑通了，就说明整张模型图已经完美全图编译。”** | **TorchDynamo 默认采取“安全退化”策略（`fullgraph=False`）！** 遇到 `print()`、`.item()`、NumPy 转换、动态字典改键时它**默认静默插入 Graph Break 并继续跑**，不会抛任何异常。你以为自己在跑 1 张大图，实际上可能被切成了 18 张碎图！ | 生产训练多花了一堆 Guard 检查和编译内存，性能毫无起色甚至因为切碎 DDP/FSDP 通信桶导致多卡吞吐暴跌。必须用 `fullgraph=True` 或 `TORCH_LOGS="graph_breaks"` 审计！ |
| **误区 3：“开了 `dynamic=True` 就再也不会重编译，且用 `batch=1` 预热一次就够了。”** | **大错特错！** ① PyTorch 强制执行 **0/1 特化法则**，用 `batch=1` 预热只会编译 `dim0 == 1` 的静态特化版本，线上第一个 `batch=4` 请求进来照样卡死重编译数秒；② 即使开了 `dynamic=True`，只要步长（stride）、连续性、设备、或触发新的符号不等式守卫（如 `s0 % 16 == 0`），依然会触发重编译！ | 在线 LLM 服务刚上线时首分钟 P99 TTFT 飙升到 12 秒，引发上游网关大面积超时雪崩。生产预热必须覆盖 `batch=1` 与 `batch>=2`（或显式 `mark_dynamic`）。 |

---

## 1. 为什么必须解决它？（第一性原理、物理账本与全景架构）

在现代 Transformer 训练（`RMSNorm → QKV → RoPE → Attention → O_Proj → Residual → RMSNorm → SwiGLU → Residual → CrossEntropy`）与推理 Decode 阶段，除了核心 GEMM 与 FlashAttention 处于 Compute-Bound 或高度手写优化之外，其余大量“胶水算子”全部卡在 **Memory-Bound（访存受限）** 与 **CPU-Launch-Bound（发射受限）** 两个物理墙上：

1. **HBM 带宽浪费墙（中间张量反复落盘）**：
   - 在 H100 SXM 上，BF16 Tensor Core 算力高达 `989 TFLOPS`，而 HBM3 带宽仅 `3.35 TB/s`，拐点算术强度 $\text{AI}^* = 989 / 3.35 \approx \mathbf{295\text{ FLOPs/Byte}}$。
   - 像 SwiGLU 门控激活 `silu(gate) * up`、RMSNorm、RoPE 旋转、Dropout、Residual Add 这类逐点/归约算子，算术强度只有 **`0.25 ~ 3 FLOPs/Byte`**，连拐点的 1% 都不到！
   - 若以 Eager 执行一条 4 步逐点链（假设单个 BF16 激活张量 `[B=4, T=4096, D=4096]` 体积为 $4 \times 4096 \times 4096 \times 2\text{ B} = \mathbf{134.2\text{ MB}}$），Eager 需要发射 4 个 Kernel 并搬运 11 份张量合计 **$1.48\text{ GB}$** HBM 流量（耗时 `~440 µs`）；融合为 1 个 Triton Kernel 后仅搬运 5 份合计 **$0.67\text{ GB}$**（耗时 `~200 µs`），单链直接省下 **54.5% 的物理带宽时间**！
2. **CPU Python/ATen 发射税（Kernel Launch Bubble）**：
   - 在 Decode 阶段（`B=1~8`），一个小型 RMSNorm 或 RoPE Kernel 在 GPU 上真正运行仅需 **`3–8 µs`**，但 CPython 字节码解释 + PyTorch ATen C++ Dispatcher 查表 + `cudaLaunchKernel` 往往消耗 **`15–35 µs`** 的 CPU 墙钟时间！
   - 一层 Transformer 拆散后有 20–30 个小算子，32 层就是近 1,000 次 Python→CUDA 发射——仅 CPU 发射税就能吃掉 **`15–30 ms/token`**，GPU 计算流里布满密密麻麻的灰色空泡（Idle Bubbles），白白浪费十几万元的显卡！
3. **训练反向传播的“存 vs 算”带宽错配**：
   - Eager PyTorch Autograd 机械地把前向算子的中间输出（如 `silu`、`gelu`、`softmax` 输入/中间态）全部写进 HBM 留给反向使用。在大模型长上下文下，这些廉价逐点激活吞噬了数十 GB 珍贵显存，且反向再把它们从 HBM 读回来比**在反向融合 Kernel 里用空闲 ALU 当场重算一遍**还要慢得多！
4. **传统静态图编译器（TorchScript / 早期 XLA）的生态失败**：
   - 强迫工程师用受限子集重写整个模型（不能用任意 Python 容器、控制流或第三方库），维护成本极高。AI 基础设施亟需一套**兼容 99% 原生 Python 习惯、局部不可编译时优雅降级、可编译区域直达 Triton/CUDA Graph 极限性能**的新一代编译栈。

```mermaid
flowchart LR
    PY["Python 函数字节码<br/>(CPython PEP 523 Frame Hook)"] --> DYN["TorchDynamo<br/>抽象解释器 + C++ GuardManager"]
    DYN -->|"Guard 命中 (~1-3 us)"| CACHE["直接跳转已编译产物<br/>(零 Python 解释开销)"]
    DYN -->|"首次追踪 / Guard 失配"| FX["FX Graph IR<br/>(FakeTensor 元信息追踪)"]
    DYN -->|"遇 .item() / I/O / 不可追踪扩展"| BRK["Graph Break 切分<br/>回退 Eager + 合成 resume_in_* 函数"]
    BRK -->|"断点后继续捕获下一子图"| FX
    FX --> AOT["AOTAutograd<br/>联合前反向图 (Joint Graph)"]
    AOT --> PRIM["PrimTorch 算子降维<br/>(2000+ ATen -> ~250 Core ATen)"]
    PRIM --> CUT["Min-Cut Partitioner<br/>(最大流最小割: 存 HBM vs 反向重算)"]
    CUT --> IND["TorchInductor<br/>Define-by-Run Loop IR + 融合调度"]
    IND --> TRI["Triton GPU 内核 / OpenMP C++<br/>(Pointwise + Reduction 融合 + Autotune)"]
    TRI -.->|"mode=reduce-overhead / vLLM Piecewise"| CG["CUDA Graph 静态回放<br/>(彻底消灭 CPU 发射气泡)"]
```

---

## 2. 核心原理深挖

### 2.1 `torch.compile` 四层编译栈职责与中间表示（IR）演进

PyTorch 2.x 没有采用大而全的单体黑盒编译器，而是将“前端 Python 语义捕获”、“自动微分切分”、“算子规范化”与“硬件代码生成”严格解耦为四层，每层之间以标准 **FX Graph** 通信：

| 编译层级 | 核心组件 | 输入 IR → 输出 IR | 解决的本质系统问题 | 关键可观测/调试抓手 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 · 前端图捕获** | **TorchDynamo** | CPython Bytecode → FX Graph + C++ Guards + Resume Fn | 通过 **PEP 523** 拦截栈帧，用 `FakeTensor` 零显存追踪符号形状，遇不支持语法安全断图不崩 | `torch._dynamo.explain(fn)`<br/>`TORCH_LOGS="graph_breaks,guards,recompiles"` |
| **L2 · 前反向联合** | **AOTAutograd** | Forward FX → Forward FX + Backward FX (Joint) | 在编译期提前追踪出反向图，让反向传播同样享受算子融合，并用 **Min-Cut** 消除低效中间激活存盘 | `TORCH_LOGS="aot_graphs"`<br/>`functorch.compile.min_cut_rematerialization_partition` |
| **L3 · 算子降维** | **PrimTorch** | 2000+ ATen Ops → ~250 Core ATen / ~250 Prim Ops | 将语义重叠的高层算子（如 `addcmul`、`silu`、`layer_norm`）分解为正交基础集，大幅降低后端工程量 | `torch._decomp.core_aten_decompositions()` |
| **L4 · 融合与代码生成** | **TorchInductor** | Core ATen FX → Loop-level IR → Triton / C++ / Cutlass | 依赖分析、垂直/水平算子融合、连续访存重排、模板 GEMM 调优（Autotune）与 CUDA Graph 封装 | `TORCH_LOGS="output_code,fusion"`<br/>`TORCHINDUCTOR_CACHE_DIR` |

> **关键设计直觉（FakeTensor 零显存追踪）**：AOTAutograd 与 Inductor 在编译整张 70B 级分布式模型图时，并不会真的去 GPU 分配几十 GB 物理张量，而是将所有真实张量映射为只携带 `(shape, stride, dtype, device, storage_offset)` 元数据的 **`FakeTensor`**（底层复用 `__torch_dispatch__`）。因此哪怕编译包含数千个节点的复杂前反向图，追踪阶段的内存占用也微乎其微！

### 2.2 TorchDynamo 字节码拦截、Graph Break 与 Guard 0/1 特化法则

#### 1. PEP 523 帧拦截与 `InstructionTranslator` 抽象解释
Python 3.6 引入的 **PEP 523** 允许 C 扩展替换 CPython 默认的栈帧求值函数 `_PyEval_EvalFrameDefault`。当你调用 `compiled_fn = torch.compile(fn)` 时，Dynamo 并没有立刻编译任何东西，而是把自定义评估钩子挂到 CPython 运行时：
1. 当线程首次进入 `fn` 的栈帧时，Dynamo 的 C 入口（`eval_frame.c`）先查该代码对象（`PyCodeObject`）的缓存链表；
2. 缓存为空时，把栈帧交给 Python 侧的 `InstructionTranslator`，后者像一台轻量级虚拟机，逐条解析 `co_code` 字节码（`LOAD_FAST`, `CALL`, `BINARY_OP`, `POP_JUMP_IF_FALSE` 等），把局部变量包装成 `VariableTracker`（张量对应 `TensorVariable`，整数对应 `ConstantVariable` 或 `SymNodeVariable`）；
3. 所有对 PyTorch 算子的调用都被追加为 `FX Node`；最终 Dynamo 用字节码重写器把原函数体替换为“**调用已编译图 + 返回结果**”的极简字节码，并绑定一份由 C++ `GuardManager` 驱动的快路径检查树。

#### 2. 四大 Graph Break 根因与无断点改写铁律
一旦 `InstructionTranslator` 遇到无法静态推演后续控制流或带不可逆外部副作用的字节码，就必须调用 `output.compile_subgraph()` 提前截断当前子图，并在断点处动态合成一个 **`resume_in_<fn>_at_<line>`** 续跑函数：

| Graph Break 类型 | 典型踩坑写法 | 无断点生产改写方案 |
| :--- | :--- | :--- |
| **数据依赖标量控制流** | `if loss.item() > 10:` / `if x.sum() > 0:` | 轻量分支改用 **`torch.where(cond, a, b)`**；重型双分支用 **`torch.cond(pred, true_fn, false_fn, operands)`**；指标上报改为异步步末批量读回 |
| **数据依赖输出形状** | `idx = x.nonzero()` / `x[mask]` 布尔索引 | 改用固定形状掩码乘法 `x * mask` 或 `torch.where`，或对不可避免的变长稀疏算子显式封装 `@torch.library.custom_op` + `register_fake` |
| **外部 I/O 与未追踪库** | `print(x.shape)` / `logger.info(...)` / `np.clip(x.numpy(), ...)` | 热路径禁用 `print`/`logging`（或加 `if not torch.compiler.is_compiling():` 守卫）；NumPy 运算全改用等价 PyTorch 原生算子 |
| **不支持的自定义 C++/Triton 扩展** | 直接在 `forward` 里调用裸 `@triton.jit` 或未经注册的 `pybind11` CUDA 扩展 | 用 **`@torch.library.custom_op`**（PyTorch 2.4+ 标准接口）注册算子及 `register_fake` 抽象形状推演，让 Dynamo 把它当作单个黑盒原子节点留在全图内！ |

#### 3. Guard 树、`SymInt` 动态形状与 **0/1 特化法则**
每次编译生成的 `GuardManager` 会检验所有隐含假设，包括：输入张量的 `dtype`、`device`、`requires_grad`、`ndim`、各维 `size` 与 `stride`、全局配置开关（如 `torch.is_grad_enabled()`）以及闭包/模块属性版本 ID。每次调用热路径检查仅花 `~1–3 µs`。
- **静态编译（默认 `dynamic=None`）**：第 1 次按具体形状（如 `T=128`）静态特化；当第 2 次遇到不同形状（如 `T=256`）触发重编译时，Dynamo 的 **Automatic Dynamic Shapes** 会自动将该变化维升级为符号整数 `s0`（`SymInt`），生成通用动态内核！
- **0/1 特化法则（0/1 Specialization Rule）**：维度值等于 `0`（空张量，很多核函数直接跳过）或 `1`（触发广播、步长退化 `stride=0`，影响矩阵乘到向量乘的路由）永远不会被合并进通用 `SymInt >= 2` 的符号空间！因此：
  - `dim == 0` 独占一份特化图；
  - `dim == 1` 独占一份特化图；
  - `dim >= 2` 共享一份通用 `SymInt` 动态图（除非代码里写了 `if x.shape[0] % 8 == 0:` 之类的额外守卫分裂符号空间）。
- **重编译熔断阈值**：同一个栈帧若累计触发超过 `torch._dynamo.config.recompile_limit`（默认 `8` 次，早期名为 `cache_size_limit`），Dynamo 会判定该帧不可稳定编译，将其标记为 `fail_to_compile` 并永久回退到慢速 Eager 执行！

### 2.3 算子融合（Operator Fusion）与 HBM 流量数学模型

对于逐点（Pointwise）与轻量归约（Reduction）算子，执行时间严格受限于 HBM 访存总量。设张量元素数为 $N$、单元素字节数为 $b$，单张量体积 $B_{\text{tensor}} = N \cdot b$。对于一条含 $K$ 个连续可融合算子的链条，第 0 步读入 $I_0$ 个初始主输入，第 $i$ 步额外从 HBM 读入 $e_i$ 个外部参数/残差张量（为简化起见假设外部参数与主张量同规模；若是 1D 向量如 `bias`/`gamma`，其字节数仅 $D \cdot b \ll B \cdot T \cdot D \cdot b$，在精确账本中应按实际字节单独计入）：

- **Eager 逐算子总 HBM 字节流量**：

  $$
  \text{Bytes}_{\text{eager}} = B_{\text{tensor}} \cdot \left(I_0 + 2(K - 1) + 1 + \sum_{i=0}^{K-1} e_i\right) = B_{\text{tensor}} \cdot \left(I_0 + 2K - 1 + \sum_{i=0}^{K-1} e_i\right)
  $$

- **Inductor 单融合 Kernel 总 HBM 字节流量**（彻底消灭 $K-1$ 个中间张量的“写回 + 重读”共 $2(K-1)$ 次搬运）：

  $$
  \text{Bytes}_{\text{fused}} = B_{\text{tensor}} \cdot \left(I_0 + 1 + \sum_{i=0}^{K-1} e_i\right)
  $$

- **融合带宽加速理论上限**：

  $$
  \text{Speedup}_{\text{upper}} = \frac{\text{Bytes}_{\text{eager}}}{\text{Bytes}_{\text{fused}}} = 1 + \frac{2(K - 1)}{I_0 + 1 + \sum_{i=0}^{K-1} e_i}
  $$

**TorchInductor 融合边界规则（四类调度图元）**：
1. **Pointwise + Pointwise（垂直/水平融合）**：只要循环迭代空间同构（或经由广播/索引变换对齐），无条件融进同一个 `TritonKernel` 循环体。
2. **Pointwise + Reduction（归约前后融合）**：如 `residual_add → rms_norm → cast_fp8`——前驱 `residual_add` 被吸进归约读数循环，后继 `cast_fp8` 被吸进归约写回 Epilogue，整条 3 步链只需 1 趟 HBM 扫描！
3. **Reduction + Reduction（同轴多归约融合）**：若相邻两个归约沿同一维度且行长适合片上 SRAM（Persistent Reduction），Inductor 可将二者合并在同一 Block 内共享寄存器数据。
4. **Extern / Template 屏障（GEMM / FlashAttention / Collective Comm）**：大矩阵乘（调用 cuBLAS 或 Triton Template GEMM）、自定义 FlashAttention 以及 NCCL 集合通信（`all_reduce`）天然切断融合链；仅在开启 `max-autotune` 且模板支持时，可将紧随 GEMM 后的简单逐点 Epilogue（`MatMul + Bias + GELU`）融进 GEMM 写回阶段。

### 2.4 AOTAutograd Min-Cut 重计算与 CUDA Graphs 协同

#### 1. 最大流最小割（Min-Cut Rematerialization Partitioner）
将前向图与反向图合为 **Joint Graph** $G = (V, E)$：前向输入与权重连向源点 $S$，反向梯度输出连向汇点 $T$。任意一条从前向指向反向的跨割边 $(u \to v)$ 代表：**必须把前向节点 $u$ 的输出张量保存在 HBM 中，留到反向节点 $v$ 消费**。
- 如果给每条边赋予容量权重：便宜逐点节点（`exp`, `silu`, `mul`, `add`, `cast`）的切边容量设为张量字节数 $w_{\text{mem}}$，而昂贵计算节点（`mm`, `bmm`, `sdpa`, `conv`）的出边容量设为 $\infty$（禁止重算），求该图的 **S-T 最小割（Min-Cut）** 就等价于：**在不重算任何昂贵矩阵乘的前提下，寻找跨前反向 HBM 保存字节数最小的切分方案！**
- 割线左侧节点属于前向，割线右侧原本在前向计算的便宜逐点节点会被自动“推过割线”到反向侧重算——于是既省下了激活显存，又因为免掉了 HBM 落盘与重读而让反向更快！

#### 2. Inductor + CUDA Graph（`mode="reduce-overhead"`）的底层真相
即使算子融合把 100 个 Kernel 压成 20 个，在 Decode `batch=1~4` 下每次启动 20 个 Kernel 仍需消耗几百微秒 CPU 开销。开启 `reduce-overhead` 时，Inductor 通过 **`CUDAGraphTrees`** 自动录制子图的整条 CUDA Kernel 发射序列：
- 后续推理 CPU 只需发出 **1 次 `cudaGraphLaunch`（耗时 `~3–5 µs`）** 即可驱动 GPU 连续执行全部数十个融合 Kernel，彻底抹平 CPU 气泡；
- **致命约束（静态内存地址复用）**：CUDA Graph 录制时把输出张量的 GPU 物理指针写死在图里，下一次 `replay()` 会**原地覆写同一块物理显存**！因此如果用户把上一步的输出张量存进列表留到下一步再用而不 `.clone()`（或不用 `torch.compiler.cudagraph_mark_step_begin()`），就会遭遇**静默数据篡改（Silent Corruption）**！

---

### 2.5 全过程手算与逐帧推演（Worked Numerical & Trace Walkthrough）

光背概念不够，下面我们用**真实数字与精确状态表**，亲手走通 `torch.compile` 生产中最关键的三笔账：

#### 演练 A：Transformer SwiGLU + Residual Block 的精确 HBM 流量手算
考虑 **Llama-3-8B** 一层 MLP 在推理 Prefill（`B=2, T=2048`，总 Token 数 $M = 4096$，$d=4096$，$d_{\text{ff}}=14336$，精度 **BF16 = 2 Bytes**）中的非线性后半段（紧接在 `gate_proj` 与 `up_proj` 两个 GEMM 输出之后）：

$$
\text{Step 1: } a = \operatorname{sigmoid}(\text{gate}), \quad \text{Step 2: } s = \text{gate} \odot a, \quad \text{Step 3: } h = s \odot \text{up}
$$

- 单个 `[M=4096, d_ff=14336]` BF16 张量的精确体积：

  $$
  B_{\text{ff}} = 4096 \times 14336 \times 2\text{ B} = 117{,}440{,}512\text{ B} \approx \mathbf{112.0\text{ MiB}}
  $$

- **① Eager 模式逐算子搬运账本（3 个独立 Kernel）**：
  1. `sigmoid(gate)`：读 `gate` (112 MiB) + 写 `a` (112 MiB) = **224 MiB**
  2. `mul(gate, a)`：读 `gate` (112 MiB) + 读 `a` (112 MiB) + 写 `s` (112 MiB) = **336 MiB**
  3. `mul(s, up)`：读 `s` (112 MiB) + 读 `up` (112 MiB) + 写 `h` (112 MiB) = **336 MiB**
  - **Eager 合计 HBM 流量**：$224 + 336 + 336 = \mathbf{896.0\text{ MiB}}$（8 份张量搬运）！
  - 在有效 HBM 带宽 `2.5 TB/s` 的 H100 上，仅这 3 行胶水代码就耗掉 $896\text{ MiB} / 2500\text{ GB/s} \approx \mathbf{375.8\ \mu\text{s}}$（外加 3 次 Kernel Launch）。
- **② TorchInductor 融合单 Kernel 账本（1 个 Triton Kernel）**：
  - 入口从 HBM 仅读 `gate` (112 MiB) + `up` (112 MiB)，在寄存器里连续算出 `a = sigmoid(gate)`、`s = gate * a`、`h = s * up`，最后写回 `h` (112 MiB)！
  - **Fused 合计 HBM 流量**：$112 + 112 + 112 = \mathbf{336.0\text{ MiB}}$（3 份张量搬运）！
  - **精确压缩比**：$896 / 336 = \mathbf{2.67\times}$！耗时骤降至 **`140.9 µs`**；乘以 Llama-3-8B 全模型 32 层，仅 SwiGLU 融合一项每轮前向就净省 $(375.8 - 140.9) \times 32 = \mathbf{7.52\text{ ms}}$！

#### 演练 B：变长序列流下的 0/1 特化与 Guard 缓存逐请求推演
假设你部署了一个编译函数 `fn = torch.compile(model, dynamic=True)`，其输入为 `(B, T, 4096)`，动态维集合为 `{0, 1}`。依次涌入以下 **7 条真实在线请求**，逐条核对 TorchDynamo 的 Guard Key 与编译命中轨迹：

| 请求序号 | 输入 Shape `(B, T)` | 规范化 Guard Key（遵循 0/1 特化） | 缓存查表结果 | 累计编译次数 | 原因与工程解读 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| Step 0 | `(1, 128)` | `(1, "SymInt")` | **MISS → 编译 #1** | 1 | `B=1` 触发 0/1 特化锁死为常量 `1`；`T=128 >= 2` 泛化为 `SymInt` |
| Step 1 | `(1, 512)` | `(1, "SymInt")` | **HIT（缓存 #1）** | 1 | 复用 `B=1` 特化图，`T=512` 满足 `SymInt >= 2`，零重编译！ |
| Step 2 | `(4, 256)` | `("SymInt", "SymInt")` | **MISS → 编译 #2** | 2 | `B=4` 不满足 `B==1` Guard，触发通用双动态维度编译！ |
| Step 3 | `(8, 1024)` | `("SymInt", "SymInt")` | **HIT（缓存 #2）** | 2 | `B>=2, T>=2` 完美命中通用动态图，耗时仅 ~2 µs Guard 校验 |
| Step 4 | `(1, 1)` | `(1, 1)` | **MISS → 编译 #3** | 3 | `T=1`（如单 Token Decode！）再次触发 0/1 特化，编译单字专用图 |
| Step 5 | `(16, 1)` | `("SymInt", 1)` | **MISS → 编译 #4** | 4 | 批量 Decode（`B>=2, T=1`），独立编译 Batch Decode 专用图 |
| Step 6 | `(32, 1)` | `("SymInt", 1)` | **HIT（缓存 #4）** | 4 | 完美命中批量 Decode 专用图！ |

> **关键发现**：哪怕全程开了 `dynamic=True`，一个同时承接 Prefill（`T>=2`）与 Decode（`T=1`）、单路（`B=1`）与多路（`B>=2`）的推理服务，其稳态 Guard 槽位天然有 **$2 \times 2 = 4$ 种组合**！如果上线前只拿 `(1, 128)` 预热，线上遇到 `(4, 256)`、`(1, 1)`、`(16, 1)` 时依然会接连卡死 3 次编译！

#### 演练 C：AOTAutograd Min-Cut 在显存预算下的精确切分推演
给定一条 5 算子前向链（激活体积总计 `260 MB`，显存预算 `180 MB`）：
- `op1: linear_qkv`（非逐点，激活 `80 MB`，重算代价 `50.0`）→ **必须保留**
- `op2: gelu`（逐点，激活 `40 MB`，重算代价 `2.0`，单位代价 `0.05/MB`）
- `op3: mul_scale`（逐点，激活 `40 MB`，重算代价 `1.0`，单位代价 `0.025/MB`）
- `op4: flash_attn`（非逐点，激活 `60 MB`，重算代价 `120.0`）→ **必须保留**
- `op5: add_bias`（逐点，激活 `40 MB`，重算代价 `0.8`，单位代价 `0.020/MB`）

**Min-Cut 切分决策过程**：
1. 初始全部保存：`saved = 260 MB > 180 MB`（超标 `80 MB`）；
2. 将可重算逐点算子按 `recompute_cost / activation_bytes` 升序排列：`add_bias (0.020) < mul_scale (0.025) < gelu (0.050)`；
3. 第 1 轮把 `add_bias` 移入重算侧：`saved = 260 - 40 = 220 MB > 180 MB`，累计重算代价 `0.8`；
4. 第 2 轮把 `mul_scale` 移入重算侧：`saved = 220 - 40 = 180 MB <= 180 MB`，达标停止！
5. **最终方案**：保存 `[linear_qkv, gelu, flash_attn]`（占 `180 MB`），仅重算 `[add_bias, mul_scale]`（总额外算力代价仅 `1.8`，相比重算 `linear_qkv` 的 `50.0` 低了 **28 倍**！）。

---

### 2.6 生产架构选型决策树与编译模式定量对比

面对不同业务负载（训练 vs 推理、静态 Shape vs 变长序列、纯 PyTorch vs 定制 CUDA 扩展），如何选择正确的 `torch.compile` 策略？

```mermaid
flowchart TD
    Q1{"工作负载特征是什么?"} -->|"大模型多卡预训练 / 后训练<br/>(固定微批形状, 长运行)"| T1["torch.compile(mode='default')<br/>+ fullgraph=False 审计零意外断点<br/>+ 开启 TorchInductor 持久化磁盘缓存"]
    Q1 -->|"在线 LLM 推理服务<br/>(变长 Prefill + 极低延迟 Decode)"| I1{"是否包含自定义 Paged/FlashInfer<br/>非标准变长 Attention 算子?"}
    I1 -->|"是 (如 vLLM / SGLang 引擎)"| I2["分段编译 Piecewise torch.compile<br/>+ 自定义 CustomOp 隔离 Attention<br/>+ 分桶 Batch Size 的 Piecewise CUDA Graph"]
    I1 -->|"否 (标准模型小并发服务)"| I3{"输入 Shape 是否高度动态?"}
    I3 -->|"稳定分桶 (如 1/2/4/8/16)"| I4["mode='reduce-overhead'<br/>(融合 + 自动 CUDA Graph)<br/>切记 mark_step_begin() 防覆写!"]
    I3 -->|"高度变长无分桶"| I5["dynamic=True + mark_dynamic<br/>+ 覆盖 4 组 0/1 组合预热<br/>(慎用 CUDA Graph 防显存池膨胀)"]
    Q1 -->|"极致算子极限榨取<br/>(如定制 FP8/NVFP4/MLA 核心)"| K1{"是否已触及 Inductor 融合天花板?"}
    K1 -->|"先压榨编译器"| K2["mode='max-autotune-no-cudagraphs'<br/>(搜索最优 Triton GEMM 模板)"]
    K1 -->|"仍落后硬件峰值 > 20%"| K3["手写 Triton / CUTLASS CuTe 算子<br/>并通过 @torch.library.custom_op 接入主图"]
```

#### 六大执行模式定量特性对照矩阵

| 执行 / 编译模式 | 首次编译耗时 | 运行期 CPU 发射税 | 额外显存占用 | 动态 Shape 容忍度 | 典型生产适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PyTorch Eager** | `0 s` | 极高（`15–35 µs/op`） | 基准（无编译缓存） | 100% 原生支持 | 快速原型、动态调试、单次短脚本 |
| **`mode="default"`** | `10–40 s` | 中低（内核数砍 3–5×） | 极低（甚至省激活显存） | 高（配合 `dynamic=True`） | **90% 训练与通用推理默认首选** |
| **`mode="reduce-overhead"`** | `15–60 s` | **极低（`~3–5 µs/graph`）** | **高**（每组 Shape 独占静态 CUDA Graph 显存池） | 低（Shape 多易 OOM） | 固定分桶 Batch 的低延迟 Decode 推理 |
| **`mode="max-autotune"`** | `3–15 min` | **极低**（含 CUDA Graph） | 高（Graph 池 + Autotune） | 低 | 离线长驻高吞吐服务（必开 `TORCHINDUCTOR_CACHE_DIR`） |
| **`mode="max-autotune-no-cudagraphs"`** | `3–15 min` | 中低 | 低 | 中高 | **万卡长周期训练**（拿满 GEMM 模板红利又规避 Graph 显存限制） |
| **Piecewise Compile + CustomOp (vLLM V1)** | `20–90 s` | **极低**（仅切分点少量 Launch） | 中（按分桶共享内存池） | **极高**（Attention 动态，其余分桶 Graph） | **工业级大模型 Serving 引擎黄金范式** |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：线上推理 TTFT 周期性飙升至 12 秒锯齿，随后全局退化比 Eager 还慢 30%
- **事故现象与监控特征**：
  - 某团队将自研 Qwen-7B 推理服务开启 `torch.compile(model)` 后上线。监控大盘显示前 10 分钟内每隔十几秒就出现一次 **`TTFT = 8,000 ~ 14,000 ms`** 的恐怖尖峰，随后尖峰消失，但稳态平均延迟反而比未编译的 Eager 版本高出 20%–30%。
  - 日志里出现被忽略的告警：`torch._dynamo hit config.recompile_limit (8) function: forward ... falling back to eager`。
- **底层根因传导链**：
  - 线上每个用户请求的 `seq_len` 各不相同（`137, 241, 89, 512, 303...`），且代码里使用了**未声明动态维度的 KV Cache 切片索引**（或 Python 原生整数作为张量标量参数 `pos_id: int` 传入，默认被当作静态常量 Guard！）。
  - 前 8 个不同 `pos_id`/`seq_len` 连续触发 8 次完整 Inductor+Triton 重编译（每次卡住 Event Loop/推理线程 5–12 秒）；第 9 次撞破 `recompile_limit=8` 后，TorchDynamo 直接放弃治疗、将热路径退化回 Eager，同时每次调用仍需遍历失败的 8 条 Guard 链表，白白多交 Guard 检查税！
- **一线诊断命令与核验指标**：
  ```bash
  # 1. 一键打印每一次重编译的精确触发行号与 Guard 差异字段
  TORCH_LOGS="recompiles,guards" python serve_bench.py 2>&1 | head -n 80
  # 2. 导出结构化 tlparse  HTML 报告，可视化每一帧的编译次数、耗时与失败原因
  TORCH_TRACE="/tmp/torch_trace" python serve_bench.py
  tlparse /tmp/torch_trace
  # 3. 检查代码内是否把 Python int 传入热路径导致常量特化
  python -c "import torch; print('recompile_limit =', torch._dynamo.config.recompile_limit)"
  ```
- **生产级修复方案与防回归门禁**：
  1. 对变长维度显式调用 `torch._dynamo.mark_dynamic(x, dim=1, min=2, max=32768)`，或将变长输入填充/分桶到有限档位（如 `[1, 2, 4, 8, 16, 32, 64]`）；
  2. 将热路径里频繁变化的 Python `int`（如 `step_idx`、`seq_pos`）包装为 **0-D GPU Tensor** 或启用 `torch._dynamo.config.capture_scalar_outputs = True` 配合动态标量；
  3. **CI 硬门禁**：在回归测试中用 20 组随机长度输入跑完后，断言 `torch._dynamo.utils.counters["stats"]["unique_graphs"] <= 4` 且 `torch._dynamo.utils.counters["recompiles"] == 0`（预热后零重编译）！

#### 事故二：开启 `mode="reduce-overhead"` 后模型输出神秘复读/数值篡改，并在运行 2 小时后爆 OOM
- **事故现象与监控特征**：
  - 将多轮采样循环套上 `torch.compile(step_fn, mode="reduce-overhead")` 后，验证集准确率神秘暴跌，偶发出现“第 $t$ 步保存的 Logits 突然变成了第 $t+1$ 步的值”；同时 `nvidia-smi` 显示显存随着请求长度种类增多呈阶梯状单调爬升，最终触发 `CUDA out of memory`。
  - 偶发报错：`RuntimeError: Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run.`
- **底层根因传导链**：
  - `reduce-overhead` 底层启用 **CUDAGraphTrees**，为每一种唯一输入 Shape 分配一块**静态私有显存池**并录制固定指针。
  - **故障 A（静默覆写）**：用户在 `for t in range(steps): history.append(compiled_step(x))` 中直接保留了图输出张量的引用；下一轮回放时 CUDA Graph 直接覆盖了同一块显存，导致 `history[0]` 的底层数据被 `history[1]` 覆盖！
  - **故障 B（显存池爆炸）**：输入 `seq_len` 未做分桶，出现了 300 种不同长度，CUDA Graph 为每种长度各留了一套独立的静态中间激活池，很快吃光 80 GB HBM！
- **一线诊断命令与核验指标**：
  ```bash
  # 1. 开启 CUDA Graph 详细录制与显存池追踪日志
  TORCH_LOGS="cudagraphs" python infer.py
  # 2. 在怀疑覆写处临时关闭 CUDA Graph 做对照组校验数值 Diff
  TORCHINDUCTOR_CUDAGRAPHS=0 python infer.py
  # 3. 检查是否因未分桶导致录制了过多的 Graph 实例（健康值通常 <= 32）
  TORCH_LOGS="cudagraphs" python infer.py 2>&1 | grep -c "recording cudagraph"
  ```
- **生产级修复方案与防回归门禁**：
  1. 在每次迭代入口显式调用 `torch.compiler.cudagraph_mark_step_begin()`，且对需要跨步持久保存的输出执行 `.clone()` 拷贝脱离静态池；
  2. 严格限制录制 CUDA Graph 的输入 Shape 档位（如 vLLM 默认仅对 `B ∈ {1, 2, 4, 8, 16, 24, 32, ..., 512}` 录制分桶 Graph，超出或 Prefill 路径直接走非 Graph 编译分支）；
  3. **CI 门禁**：对 `reduce-overhead` 产物执行 `max_abs_diff(eager_outputs, compiled_outputs) < 1e-3` 逐步骤全量留存比对测试。

#### 事故三：多卡 FSDP / DDP 训练开启 `torch.compile` 后 MFU 不升反降 25%，NCCL 通信完全无法与计算重叠
- **事故现象与监控特征**：
  - 8×H100 上训练 7B 模型，单独测单层前向 `torch.compile` 提速 1.4×；但接入分布式 DDP/FSDP 完整训练循环后，总吞吐（tokens/s）反而下降 25%！打开 `torch.profiler` Perfetto Trace 发现：原本与反向 GEMM 完美重叠的 `ncclAllReduce` / `ncclReduceScatter` 变成了**一段段串行阻塞的红色长条**，GPU 计算流出现大量空窗！
- **底层根因传导链**：
  - 训练脚本在每层 Transformer Block 内部留了一句无害的梯度范数监控 `if step % 100 == 0: log_norm(h.detach().norm().item())` 或自定义 Python Hook。
  - 这条隐形 **Graph Break** 把每个 Transformer Block 劈成两段碎图！DDP/FSDP 的编译器优化器（`DDPOptimizer` / `SimpleFSDP`）只有在看到完整连续图时才能将梯度桶（Gradient Bucket）切分与反向计算流水线对齐；一旦被 Graph Break 切碎，不仅每层融合腰斩，而且触发了同步点迫使 CUDA Stream 提前等待 NCCL 集合通信完成，彻底毁掉计算-通信重叠（Overlap）！
- **一线诊断命令与核验指标**：
  ```bash
  # 1. 强行开启 fullgraph=True 跑 1 步，瞬间暴露所有藏在模块深处的隐形断点
  # (或在单步脚本中打开 graph_breaks + ddp_graphs 日志)
  TORCH_LOGS="graph_breaks,ddp_graphs" torchrun --nproc_per_node=2 train.py --max_steps=2
  # 2. 用 PyTorch Profiler 对比开启编译前后的通信-计算重叠率 (Comm Overlap %)
  ```
- **生产级修复方案与防回归门禁**：
  1. **区域级编译（Regional Compilation）+ `fullgraph=True`**：与其盲目编译整个含日志/评测钩子的 `Trainer.step()`，不如采用 **TorchTitan 推荐范式**——仅对每一个 `TransformerBlock` 单独调用 `block.compile(fullgraph=True)`！既强迫块内 0 断点、100% 保住层间 FSDP/DDP 通信预取重叠，又把 32 层编译时间从 32 倍压缩为 **1 份同构块复用编译（提速 20×）**！
  2. 将所有指标监控的 `.item()` 同步推迟到 Optimizer Step 之后的异步日志线程执行；
  3. **CI 门禁**：对核心 `TransformerBlock` 强制启用 `torch.compile(block, fullgraph=True)` 单元测试，任何人在块内误加 `.item()` / `print()` 直接红灯拦截合入！

---

## 3. 工程实战与渐进式生产代码（Baseline → 陷阱对比 → 生产分析与微基准）

下面是一套零额外依赖（仅需纯 CPU `torch` 即可完整运行）的渐进式工程诊断与性能验证套件，包含四个生产级模块：
1. **反面陷阱模块 vs 无断点优化模块**：对比含隐形 `.item()` 的破图代码与 `torch.where` 无断点改写；
2. **FX 图与 Dynamo 诊断器**：自动抽取计算图算子序列、打印 Graph Break 根因；
3. **融合 HBM 流量与 Roofline 账本引擎**：支持任意算子链（含 `MatMul` 等融合屏障），精确输出 Eager vs Fused 搬运字节数与理论加速上限；
4. **0/1 特化与重编译风暴模拟器 + CPU 实测微基准**：复现 `dynamic=False` 重编译雪崩 vs `dynamic=True` 稳态命中，并实测 `eager` vs `compiled`（若环境有编译器）或纯模拟延迟对比。

```python
"""torch.compile 编译栈全链路工程诊断、HBM 账本与重编译模拟器（纯 CPU 可直接运行）。"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. 渐进式对比：陷阱版本 (隐形 Graph Break) vs 生产无断点版本 (fullgraph=True)
# ============================================================================
class BuggyGatedBlock(nn.Module):
    """反面教材：热路径含 .item() 数据依赖分支与 print，导致静默 Graph Break。"""

    def __init__(self, d_model: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w_gate(x)
        up = self.w_up(x)
        h = F.silu(gate) * up
        # 致命陷阱：把 GPU/张量标量拉回 Python 做条件分支 -> 强制断图 + 同步气泡！
        if h.abs().mean().item() > 10.0:
            h = h * 0.1
        out = self.w_down(h)
        return out * self.scale + x


class ProductionGatedBlock(nn.Module):
    """生产级无断点版本：用 torch.where 留在张量图内，100% 通过 fullgraph=True。"""

    def __init__(self, d_model: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        # 工程优化：将 gate 与 up 合并为单次大 GEMM，进一步提升 Tensor Core 利用率
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        h = F.silu(gate) * up
        # 无断点改写：条件判断完全留在 FX 图内，TorchInductor 直接融进同一个 Kernel！
        too_large = h.abs().mean() > 10.0
        h = torch.where(too_large, h * 0.1, h)
        out = self.w_down(h)
        return out * self.scale + x


# ============================================================================
# 2. HBM 流量与融合边界分析器（支持 MatMul/SDPA 融合屏障）
# ============================================================================
@dataclass(frozen=True)
class OpSpec:
    name: str
    extra_reads: int = 0   # 除上游主激活外，需额外从 HBM 读入的同尺寸张量数
    fusible: bool = True   # False 表示 GEMM / FlashAttention / NCCL 等融合屏障


def audit_hbm_fusion(
    ops: list[OpSpec],
    num_elements: int,
    dtype_bytes: int = 2,
    hbm_bw_gbs: float = 2500.0,
) -> dict[str, Any]:
    tensor_bytes = num_elements * dtype_bytes
    eager_transfers = 0
    for i, op in enumerate(ops):
        reads = (1 if i == 0 else 1) + op.extra_reads
        eager_transfers += reads + 1  # +1 output write

    # 将连续 fusible=True 算子合并为单个融合 Kernel；fusible=False 独立成核
    fused_groups: list[list[OpSpec]] = []
    buf: list[OpSpec] = []
    for op in ops:
        if op.fusible:
            buf.append(op)
        else:
            if buf:
                fused_groups.append(buf)
                buf = []
            fused_groups.append([op])
    if buf:
        fused_groups.append(buf)

    fused_transfers = 0
    for grp in fused_groups:
        reads = 1 + sum(o.extra_reads for o in grp)
        fused_transfers += reads + 1  # 每个融合组仅入口读一次、出口写一次

    eager_mb = eager_transfers * tensor_bytes / (1024 ** 2)
    fused_mb = fused_transfers * tensor_bytes / (1024 ** 2)
    eager_us = (eager_transfers * tensor_bytes) / (hbm_bw_gbs * 1e9) * 1e6
    fused_us = (fused_transfers * tensor_bytes) / (hbm_bw_gbs * 1e9) * 1e6
    return {
        "eager_kernels": len(ops),
        "fused_kernels": len(fused_groups),
        "eager_mb": eager_mb,
        "fused_mb": fused_mb,
        "ratio": eager_transfers / fused_transfers,
        "eager_us": eager_us,
        "fused_us": fused_us,
    }


# ============================================================================
# 3. TorchDynamo 0/1 特化与重编译风暴仿真器
# ============================================================================
def simulate_dynamo_guards(
    shapes: list[tuple[int, ...]],
    dynamic_dims: set[int],
    recompile_limit: int = 8,
) -> dict[str, Any]:
    seen: set[tuple[Any, ...]] = set()
    compiles = 0
    hits = 0
    failed_to_compile = False
    trace: list[str] = []
    for step, shp in enumerate(shapes):
        key = tuple(
            "SymInt" if (idx in dynamic_dims and dim >= 2) else dim
            for idx, dim in enumerate(shp)
        )
        if key in seen:
            hits += 1
            trace.append(f"step={step:02d} shape={shp} -> key={key} [HIT]")
        elif compiles < recompile_limit:
            seen.add(key)
            compiles += 1
            trace.append(f"step={step:02d} shape={shp} -> key={key} [COMPILE #{compiles}]")
        else:
            failed_to_compile = True
            trace.append(f"step={step:02d} shape={shp} -> [FALLBACK TO EAGER! limit={recompile_limit}]")
    return {
        "compiles": compiles,
        "hits": hits,
        "failed_to_compile": failed_to_compile,
        "trace": trace,
    }


def run_full_diagnostics() -> None:
    torch.manual_seed(42)
    x = torch.randn(4, 32, 64)

    print("=== [1] TorchDynamo Graph Break 诊断对比 ===")
    for name, mod in [("BuggyGatedBlock", BuggyGatedBlock()), ("ProductionGatedBlock", ProductionGatedBlock())]:
        torch._dynamo.reset()
        exp = torch._dynamo.explain(mod)(x)
        print(f"  {name:22s} | graphs={exp.graph_count} | breaks={exp.graph_break_count} | ops={exp.op_count}")
        if exp.break_reasons:
            print(f"    -> 断点根因: {exp.break_reasons[0].reason.splitlines()[0]}")

    print("\n=== [2] FX 静态图算子序列抽取 (ProductionGatedBlock) ===")
    gm = torch.fx.symbolic_trace(ProductionGatedBlock())
    nodes = [f"{n.name}({n.op})" for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    print("  FX Ops:", " -> ".join(nodes))

    print("\n=== [3] HBM 流量账本 (BF16, M=4096, D=4096, H100 2.5 TB/s 有效带宽) ===")
    chain_pure = [
        OpSpec("add_bias", extra_reads=1, fusible=True),
        OpSpec("mul_scale", extra_reads=1, fusible=True),
        OpSpec("silu", extra_reads=0, fusible=True),
        OpSpec("residual_add", extra_reads=1, fusible=True),
    ]
    chain_with_gemm = [
        OpSpec("rms_norm", extra_reads=0, fusible=True),
        OpSpec("qkv_matmul", extra_reads=0, fusible=False),  # GEMM 融合屏障
        OpSpec("rope_rot", extra_reads=1, fusible=True),
        OpSpec("residual_add", extra_reads=1, fusible=True),
    ]
    for title, chain in [("纯逐点 4 算子链", chain_pure), ("含 GEMM 屏障混合链", chain_with_gemm)]:
        r = audit_hbm_fusion(chain, num_elements=4096 * 4096, dtype_bytes=2)
        print(
            f"  {title:14s} | Kernels: {r['eager_kernels']}->{r['fused_kernels']} | "
            f"HBM: {r['eager_mb']:.0f}->{r['fused_mb']:.0f} MiB ({r['ratio']:.2f}x) | "
            f"耗时估: {r['eager_us']:.1f}->{r['fused_us']:.1f} us"
        )

    print("\n=== [4] 变长推理流重编译风暴对比 (静态 vs dynamic={0,1}) ===")
    live_shapes = [(1, 128), (1, 256), (4, 192), (8, 512), (2, 77), (6, 333), (12, 900), (1, 1), (16, 1), (32, 1)]
    r_static = simulate_dynamo_guards(live_shapes, dynamic_dims=set())
    r_dyn = simulate_dynamo_guards(live_shapes, dynamic_dims={0, 1})
    print(f"  静态 Shape 模式 : compiles={r_static['compiles']}, hits={r_static['hits']}, fallback_eager={r_static['failed_to_compile']}")
    print(f"  动态 SymInt 模式: compiles={r_dyn['compiles']}, hits={r_dyn['hits']}, fallback_eager={r_dyn['failed_to_compile']}")
    for line in r_dyn["trace"][:6]:
        print("   ", line)


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_full_diagnostics()
    print(f"\n诊断套件执行完毕，总耗时 {(time.perf_counter() - t0) * 1000:.1f} ms")
```

#### 预期量化输出对照表（运行后核对你的结果）

| 诊断项 | 基准 / 陷阱组 | 生产优化组 | 核心工程结论 |
| :--- | :--- | :--- | :--- |
| **TorchDynamo 图捕获** | `graphs=2, breaks=1`（`.item()` 断图） | **`graphs=1, breaks=0`**（可过 `fullgraph=True`） | `torch.where` 将分支留在张量图内，彻底消除断图与 CPU 同步 |
| **纯逐点 4 算子链 HBM** | `4 Kernels · 352 MiB · 147.6 µs` | **`1 Kernel · 160 MiB · 67.1 µs`（2.20× 压缩）** | 消除 3 次中间激活落盘与重读（共 6 份张量搬运） |
| **含 GEMM 屏障混合链** | `4 Kernels · 320 MiB · 134.2 µs` | **`3 Kernels · 256 MiB · 107.4 µs`（1.25× 压缩）** | GEMM 天然切分前后融合组，仅后半段 2 个逐点算子发生融合 |
| **10 步变长流重编译** | `compiles=8, hits=0, fallback_eager=True` | **`compiles=4, hits=6, fallback_eager=False`** | 动态 `SymInt` 彻底防重编译退化，且清晰暴露 4 组 0/1 特化槽位 |

#### 生产部署 `torch.compile` 调优 Checklist
- [ ] **持久化缓存必开**：容器内将 `TORCHINDUCTOR_CACHE_DIR` 与 `TORCHINDUCTOR_FX_GRAPH_CACHE=1` 挂载到持久卷，把二次重启编译耗时从几分钟压到几秒。
- [ ] **训练用区域编译（Regional Compilation）**：逐层对同构 `TransformerBlock` 调 `block.compile(fullgraph=True)`，避免整模型巨图导致数十分钟编译时长与打破 FSDP 通信重叠。
- [ ] **推理分桶预热覆盖 0/1 组合**：启动健康检查就绪前，用 `(B=1, T=1)`、`(B=2, T=1)`、`(B=1, T=64)`、`(B=2, T=64)` 及各 CUDA Graph 分桶 Batch 完成全量 Warmup。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码解剖 × 顶会论文合流

### 4.1 多源知识融通与代际演进全景矩阵

回顾深度学习编译器十年演进，从早期静态图到 PyTorch 2.x 与工业推理引擎分段编译，底层演进主线始终围绕<strong>“在不杀死 Python 动态生态的前提下，最大限度消除 HBM 流量与 CPU 发射税”</strong>：

| 代际 / 体系 | 代表项目 | 图捕获方式 | 遇到动态控制流时的表现 | 后端代码生成 | 核心工程局限与演进动因 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **第一代静态图** | TensorFlow 1.x / Theano | 手工构建计算图 API | 必须用专用 `tf.cond` / `tf.while_loop` | Eigen / XLA | 调试极痛苦，脱离 Python 生态 |
| **第二代源码/轨迹追踪** | TorchScript (`jit.trace` / `jit.script`) | AST 静态编译或单次执行轨迹录制 | `trace` 静默丢弃分支造成逻辑 Bug；`script` 频繁报语法不支持 | NNC / NVFuser | 开源模型开箱成功率低（`<50%`），维护负担重 |
| **第三代全图函数式** | JAX `jax.jit` + XLA | 纯函数 Tracer（严禁原地修改与副作用） | 静态参数需标 `static_argnums`，遇数据依赖形状受限 | XLA HLO → GPU/TPU | TPU/规则训练王者，但改造既有 PyTorch 生态成本高 |
| **第四代字节码混合 JIT** | **PyTorch 2 `torch.compile`** | **CPython PEP 523 字节码抽象解释 (TorchDynamo)** | **自动插入 Graph Break + Resume Fn，93%+ 开源模型零改码即跑** | **TorchInductor (Triton / C++) + CUDAGraphTrees** | 首次编译延迟高；需治理 0/1 特化与隐藏断点 |
| **第五代推理分段编译** | **vLLM V1 Piecewise Compile** | Dynamo + CustomOp 隔离 Attention 切分点 | Attention 走手写 FlashAttention/FlashInfer，外围全融合 + 分桶 Graph | Triton + FlashInfer + Piecewise CUDA Graph | 兼得编译器全自动融合与顶级手写 Attention 内核极限速度 |

---

### 4.2 标杆开源项目源码深度解剖（数据结构 + 核心代码逐行批注）

#### 1. `pytorch/pytorch`：TorchDynamo 字节码捕获 → AOTAutograd Min-Cut → TorchInductor Triton 生成

**核心源码地图与关键数据结构**：
- **`torch/csrc/dynamo/eval_frame.c`（C 扩展热路径）**：
  - 核心结构体 `CacheEntry` 以单向链表挂在 `PyCodeObject` 的 `co_extra` 槽位上，每个节点包含 `{check_fn (C++ GuardManager*), code (重写后的 PyCodeObject*), next}`。
  - **热路径执行逻辑（每次调用仅 ~1–3 µs）**：
    ```c
    // 简化自 torch/csrc/dynamo/eval_frame.c :: _custom_eval_frame()
    CacheEntry* entry = get_extra_cache(frame->f_code);
    while (entry != NULL) {
        if (run_guard_manager(entry->check_fn, frame->f_locals, frame->f_globals)) {
            // 100% 命中 Guard：零 Python Dynamo 税，直接执行编译后跳转字节码！
            return eval_frame_default(tstate, frame_with_code(frame, entry->code), throw_flag);
        }
        entry = entry->next;
    }
    // 全部未命中：若链表长度 >= recompile_limit 则永久回退 Eager，否则进入 Python InstructionTranslator 重编译
    ```
- **`torch/_dynamo/symbolic_convert.py`（字节码抽象解释与 Graph Break 切分）**：
  - `InstructionTranslator` 维护一份虚拟求值栈 `self.stack: list[VariableTracker]` 与 `self.output: OutputGraph`（内含正在录制的 `torch.fx.Graph`）。
  - 当扫描到 `CALL` 指令发现是 `TensorVariable.item()` 时，抛出内部控制流异常 `Unsupported("Tensor.item")`；外层捕获后执行：
    1. 将目前已经录制的 FX 节点调用 `output.compile_subgraph()` 打包成子图 #1；
    2. 现场把当前字节码偏移 `inst.offset` 之后的残余字节码封装为新函数 `resume_in_fn_at_line_42(stack_vars..., locals...)`；
    3. 重写当前帧字节码为：`调用子图 #1 → 在原生 Eager 里跑 .item() → 尾调用 resume_in_fn_at_line_42(...)`（让续跑函数再次进入 PEP 523 钩子被编译成子图 #2！）。
- **`torch/_functorch/partitioners.py`（Min-Cut 激活重计算核心）**：
  - `min_cut_rematerialization_partition(joint_module, _joint_inputs)` 借助 `networkx` 构建有向流图，对不可重算节点（`is_compute_intensive` 如 `aten.mm`、`aten.convolution`、`aten._scaled_dot_product_flash_attention`）赋边容 `INF`，对便宜逐点节点赋边容 `numel * dtype_bytes`，调用 `nx.minimum_cut(G, "source", "sink")` 直接求出最优跨割 Saved Tensors 集合！
- **`torch/_inductor/scheduler.py` & `codegen/triton.py`（融合调度与 Triton 落盘）**：
  - `Scheduler.fuse_nodes()` 枚举拓扑相邻的 `SchedulerNode` 对，通过 `can_fuse_vertical(node1, node2)` 与 `can_fuse_horizontal()` 检查循环范围（`LoopBody` 迭代空间）是否兼容、是否存在写后读依赖冲突，并按**预估节省的 HBM 字节数**贪心打分合并！
  - 开启 `TORCH_LOGS="output_code"` 时，你会看到 Inductor 自动吐出极其干净的 `@triton.jit` 融合内核——例如把 `RMSNorm + Residual` 融成一个内含 `tl.load`、`tl.sum`、`tl.rsqrt`、`tl.store` 的单遍核函数！

#### 2. `vllm-project/vllm`（V1 引擎）：Piecewise `torch.compile` + 分桶 CUDA Graph 工业级集成

- **核心源码路径**：
  - `vllm/compilation/backends.py`（`VllmBackend` 自定义编译后端与子图切分器）
  - `vllm/compilation/decorators.py`（`@support_torch_compile` 模型装饰器）
  - `vllm/compilation/cuda_piecewise_backend.py`（分段静态 CUDA Graph 录制与分桶调度）
- **为什么 vLLM V1 不直接用 `torch.compile(model, mode="reduce-overhead")`？**
  1. 在 Continuous Batching + Chunked Prefill 混合批次里，`unified_attention`（PagedAttention / FlashInfer）接收变长页表、BlockTable 指针与不规则序列长度，无法被单张静态 CUDA Graph 统一捕获，且手写 CUDA 内核远超通用编译器。
  2. **vLLM V1 的神级解法（Split-Graph Piecewise Compilation）**：
     - 首先将 `vllm.unified_attention_with_output` 注册为不透明的 **`@torch.library.custom_op`**（`splitting_ops` 名单），让 TorchDynamo 无断点捕获**一整张全模型 FX 图**（0 Graph Break！）；
     - 接着在自定义后端 `VllmBackend` 中，按 `splitting_ops` 把整张大图精准切分为：`Subgraph_0 (RMSNorm+QKV+RoPE)` → `[Eager FlashInfer Attention]` → `Subgraph_1 (O_Proj+Residual+RMSNorm+SwiGLU)` → ...；
     - 对每一个子图分别用 TorchInductor 生成融合 Triton 内核，并仅对**非 Attention 子图**按预设 Batch 分桶（`1, 2, 4, 8, 16, ..., 512`）录制 **Piecewise CUDA Graph**！
     - 结果：Attention 保持 100% 灵活的 Paged/Ragged FlashInfer 极限性能，而 Attention 之外的全部几十个胶水层不仅实现算子融合，还以极低的 CPU Launch 税近乎零气泡连续发射！

---

### 4.3 核心论文与权威技术报告精要及单卡/本地复现桥梁

#### 论文一：PyTorch 2（Ansel et al., ASPLOS 2024）
*《PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation》*

- **核心贡献与关键实证结论**：
  - 首次系统阐述 **TorchDynamo + AOTAutograd + PrimTorch + TorchInductor** 四层设计。在横跨 TorchBench、HuggingFace Transformers、TIMM 共 **163 个真实开源模型**的大规模基准上，TorchDynamo 实现了 **93%+ 零代码修改编译成功率**（远超 TorchScript 的不足 50%），在 A100 上取得 **1.5×–2.3×** 的平均端到端训练加速（推理小 Batch 配合 CUDA Graph 最高达 **3×+**）。
  - **关键消融发现**：AOTAutograd 的 Min-Cut 激活重计算不仅把部分模型的训练显存降低了 20%–35%，还因为削减了反向 HBM 读写而额外贡献了 **8%–15%** 的挂钟提速！
- **单卡 / 本地复现桥梁**：
  - 在本地任一单卡 GPU（RTX 4090 / A100 等）上，分别用 `Eager`、`torch.compile(m, mode="default")`、`torch.compile(m, mode="reduce-overhead")` 跑一个 6 层手写 Llama Decoder（来自 [`modern-transformer`](/notes/00b-llm-from-scratch/modern-transformer/)），用 `TORCH_LOGS="output_code"` 打开生成的 `.py` 文件，亲眼对照 Inductor 自动生成的 Triton RMSNorm/SwiGLU 内核与你在 [`triton-kernels`](/notes/03-ai-infra-basics/triton-kernels/) 手写的内核！

#### 论文二：TVM / Halide / XLA 与 Loop-Level 调度思想（Chen et al., OSDI 2018; Ragan-Kelley et al., PLDI 2013）
*《TVM: An Automated End-to-End Optimizing Compiler for Deep Learning》* & *《Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation》*

- **核心洞察（Algorithm vs Schedule 分离）**：
  - 算子融合和分块优化的数学本质是**把“算什么（Algorithm）”与“按什么循环次序/分块/缓存布局去算（Schedule）”彻底解耦**。TorchInductor 的 Define-by-Run Loop IR 直接继承了这一血统——每个算子先被降维成纯下标映射表达式 `lambda i, j: ...`，于是融合两个算子在 IR 层就退化成了极其优雅的**函数复合（Inline Substitution）**！
- **单卡 / 本地复现桥梁**：
  - 在纯 CPU 上对一个 3 步链 `lambda x, b: torch.gelu(x * 2.0 + b)` 运行 `TORCH_LOGS="ir_post_fusion" python -c "..."`，观察 Inductor 如何把三个 `Pointwise` 节点内联折叠为单一 `ComputedBuffer` 循环体。

#### 工程架构报告：vLLM V1 架构演进与 Piecewise `torch.compile`（vLLM Team, 2025）
- **核心机制**：通过 `@torch.library.custom_op` 避免 Dynamo Graph Break，同时在后端显式切分 Attention 边界、复用共享内存池录制分桶 Piecewise CUDA Graph，实现高达 1.5×–1.7× 的引擎端到端吞吐跃升。
- **本地复现桥梁**：编写一个包含自定义 `@torch.library.custom_op("mylib::opaque_attn", mutates_args=())` + `register_fake` 的极简模块，用 `torch._dynamo.explain` 验证整图 `breaks == 0`，且自定义算子作为原子节点完整保留在 FX 图中。

---

### 4.4 融通溯源速查与跨节点知识网

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 顶会论文 | **PyTorch 2** (Ansel et al., ASPLOS '24) | PEP 523 字节码捕获、C++ Guard 树、AOTAutograd Min-Cut、PrimTorch 降维与 Inductor Triton 融合 | [ASPLOS '24 Paper](https://docs.pytorch.org/assets/pytorch2-2.pdf) |
| 标杆源码 | `pytorch/pytorch` (`_dynamo` / `_functorch` / `_inductor`) | `eval_frame.c` 缓存链表、`symbolic_convert.py` 断图续跑、`partitioners.py` 最小割、`scheduler.py` 融合打分 | [GitHub: pytorch/pytorch](https://github.com/pytorch/pytorch) |
| 工业集成 | `vllm-project/vllm` (`vllm/compilation/`) & `pytorch/torchtitan` | Piecewise Compilation + CustomOp 隔离 Attention、Regional Compilation 逐块 `fullgraph=True` 护住 FSDP 重叠 | [GitHub: vllm-project/vllm](https://github.com/vllm-project/vllm) · [pytorch/torchtitan](https://github.com/pytorch/torchtitan) |
| 诊断工具 | `TORCH_LOGS` & `tlparse` (`meta-pytorch/tlparse`) | `graph_breaks` / `recompiles` / `guards` / `output_code` / `cudagraphs` 一线排障全套命令 | [PyTorch Compiler Troubleshooting](https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html) |
| 跨节点衔接 | 上下游关联专题 | 底层张量视图与 Dispatcher、Profiler Trace 剖析、手写 Triton 融合内核、推理引擎 CUDA Graph 压测 | [`pytorch-internals`](/notes/00-foundations/pytorch-internals/) · [`pytorch-profiler`](/notes/00-foundations/pytorch-profiler/) · [`triton-kernels`](/notes/03-ai-infra-basics/triton-kernels/) · [`vllm-sglang-lab`](/notes/03-ai-infra-basics/vllm-sglang-lab/) |

---

## 5. 知识掌握清单
**L1 · 原理与编译架构**
- [ ] 能脱口而出 `torch.compile` 四层架构（TorchDynamo → AOTAutograd → PrimTorch → TorchInductor）各自输入输出 IR 与核心职责
- [ ] 讲清 TorchDynamo 为何选择在 CPython PEP 523 字节码层抓图，以及 `FakeTensor` 零显存追踪机制
- [ ] 讲清静态 Shape Guard、动态符号维度（`SymInt`）与 PyTorch **0/1 特化法则**，能手推任意请求序列的编译缓存命中轨迹
- [ ] 理解 AOTAutograd Min-Cut 最小割如何在“保存激活占 HBM/带宽”与“反向重算廉价逐点算子”间自动求最优切分

**L2 · 工程定量与实战**
- [ ] 能手算任意算子链（含 `MatMul` 等融合屏障）在 Eager vs 融合后的 HBM 读写字节数、流量压缩比与理论耗时节省
- [ ] 掌握 4 类典型 Graph Break 根因及无断点改写（`torch.where`、`torch.cond`、`@torch.library.custom_op`）
- [ ] 完成 `./labs/exercise.py` 全部 5 项单测并运行 `--mode bugs` 复现碎图与重编译风暴事故

**L3 · 生产排障与系统集成**
- [ ] 熟练使用 `TORCH_LOGS="graph_breaks,recompiles,output_code,cudagraphs"` 与 `tlparse` 定位线上编译退化
- [ ] 讲清 `mode="reduce-overhead"` CUDA Graph 静态地址覆写陷阱与 `cudagraph_mark_step_begin()` 修复法
- [ ] 理解多卡 FSDP/DDP 训练的 **Regional Compilation** 范式与 vLLM V1 的 **Piecewise CUDA Graph** 集成原理

---

## 6. 红灯驱动动手 Kata 与进阶挑战
### 6.1 内置 Red→Green Kata 操作与设计契约（Tier 0 纯 CPU，零外部工具链依赖）

1. **先看红灯**：运行 `python scripts/run-labs.py --node torch-compile-stack`，确认 5 项单测初始为 `[TODO]` 红灯状态。
2. **逐项实现 `./labs/exercise.py` 的 5 个核心函数**（严格遵守输入校验与返回字段契约）：
   - `inspect_dynamo_graph_breaks(fn, *args)`：必须先执行 `torch._dynamo.reset()` 清空缓存，再调用 `torch._dynamo.explain(fn)(*args)`，返回含 `graph_count`、`graph_break_count`、`op_count`、`break_reasons`（提取每个 `r.reason` 字符串）与 `is_fullgraph`（当且仅当 `graph_break_count == 0 and graph_count == 1`）的字典。
   - `capture_fx_op_sequence(module)`：使用 `torch.fx.symbolic_trace(module)` 追踪并过滤掉 `placeholder` 与 `output` 节点，按拓扑序返回 `{name, op, target, num_inputs}` 列表。
   - `estimate_hbm_traffic(chain_ops, num_elements, dtype_bytes=2, initial_inputs=1)`：将最大连续 `fusible=True` 段合并为 1 个 Kernel，每个 `fusible=False` 屏障独立成核；注意空链或非正数参数必须抛 `ValueError`！
   - `detect_recompilation_thrash(shape_trace, dynamic_dims=None)`：精确实现 PyTorch **0/1 特化法则**（仅当 `idx in dynamic_dims and dim >= 2` 时规范化为 `"SymInt"`，而 `0` 和 `1` 永远保留精确整数），统计 `compile_count`、`cache_hits`、`unique_guard_keys` 与 `recompiled_steps`。
   - `plan_min_cut_rematerialization(ops, memory_budget_bytes)`：不可重算节点（`is_cheap_pointwise=False`）强制保留；超预算时按 `recompute_cost / max(1, activation_bytes)` 升序（平局按 `name` 字典序）贪心移入重算集合直至达标或无便宜节点可移，保留 `saved_ops` 原顺序！
3. **转绿验收**：运行 `python scripts/run-labs.py --node torch-compile-stack` 直到 **5/5 PASS（GREEN）**。
4. **生产故障注入演练**：运行 `python scripts/run-labs.py --node torch-compile-stack --mode bugs`，亲眼目睹隐形 `.item()` 断图与未开动态维度的重编译雪崩（参考实现见 `./labs/solution.py`）。

### 6.2 生产级进阶改造挑战（Stretch Challenges）
1. **挑战 1（CustomOp 零断点封装）**：用 `@torch.library.custom_op` + `register_fake` 封装一个包含 NumPy 逻辑或手写 Triton Kernel 的黑盒算子，将其插入 `ProductionGatedBlock` 中间，验证 `torch.compile(block, fullgraph=True)` 依然 0 断点通过！
2. **挑战 2（自动提取并审计 Inductor 生成的 Triton 源码）**：在有 GPU 的机器上运行 `TORCH_LOGS="output_code"` 编译 `ProductionGatedBlock`，找到生成的 `triton_poi_fused_*` 内核文件，手工清点里面有几条 `tl.load` 与 `tl.store`，验证是否与你 `estimate_hbm_traffic` 手算的张量搬运次数完全吻合！
3. **挑战 3（精准 2D 异构张量体积的 HBM 模型）**：把 `estimate_hbm_traffic` 扩展为支持每个外部参数独立指定形状（例如 1D `bias [D]` 仅占 $D \cdot b$ 字节，而 2D 激活 `[M, D]` 占 $M \cdot D \cdot b$ 字节），分析当 `M=1`（Decode）vs `M=4096`（Prefill）时权重/偏置读取占比的戏剧性翻转！

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **【第一性原理】为什么把 `if x.sum().item() > 0: y = x * 2` 改写成 `torch.where(x.sum() > 0, x * 2, x)` 就能消除 Graph Break？这两种写法在计算量、同步开销与适用边界上有什么本质取舍？**

<details><summary>参考思路与关键要点</summary>

- **消除断点的底层机理**：`.item()` 强行触发一次 **GPU→CPU 同步拷回**，并让 Python 解释器的 `POP_JUMP_IF_FALSE` 字节码依赖运行期才存在的张量具体数值。TorchDynamo 抽象解释器在编译期只有 `FakeTensor` 元信息，无法预判分支走向，被迫在断点处截断 FX 图并生成 `resume_in_*` 续跑函数。改用 `torch.where` 后，条件判断完全变成了一个标准 ATen 逐点算子，整条链被捕获为 1 张完整图并由 Inductor 融合进单个 Triton Kernel。
- **工程取舍**：`torch.where` 会对两个分支都求值（Eagerly evaluates both branches），若某一分支是轻量逐点操作，额外 ALU 计算在 Memory-Bound 算子里几乎零成本，省下的 CPU-GPU 同步与 HBM 流量收益压倒性；但若分支内部包含昂贵的 GEMM 或整层专家计算，就应改用高阶控制流算子 **`torch.cond`**（仅执行命中的单分支）。

</details>

2. **【第一性原理】TorchDynamo 与早期 TorchScript（`jit.trace` / `jit.script`）以及 JAX `jax.jit` 相比，最核心的架构创新是什么？为什么它能在 163 个真实开源模型上做到 93%+ 零改码编译通过？**

<details><summary>参考思路与关键要点</summary>

- **对比 `jit.trace`**：`jit.trace` 只录一次运行轨迹，遇到 `if` 分支会静默把未走的分支丢掉，导致换输入时**悄无声息算错结果**；TorchDynamo 生成 **C++ Guards**，只要条件变化就自动重编译或切分，**严格保证与 Eager 语义 100% 等价**。
- **对比 `jit.script` & `jax.jit`**：两者均要求整段函数满足严格静态子集（无任意 Python 副作用/原地修改），导致大量现实 PyTorch 代码（含日志、自定义数据结构、外部 C 扩展）直接报错失败。
- **TorchDynamo 核心创新**：放弃“全有或全无”，利用 **CPython PEP 523 帧评估钩子**在字节码层局部抓图——能追踪的合并为最大连续 FX 子图交给 AOTAutograd+Inductor 压榨性能，不能追踪的就地安全插入 **Graph Break** 交还原生 Python 解释器执行，再由自动合成的 `resume_in_*` 续跑函数接管后续字节码。

</details>

3. **【现场定量速算】在 H100（有效 HBM 带宽 `2.5 TB/s`）上，有一条 BF16 算子链 `x -> add_bias -> mul_scale -> silu -> residual_add`（全部逐点可融合，每张量形状 `[4096, 4096]` = `32 MiB`，假设 `bias/scale/residual` 均按同尺寸计）。① 请手算 Eager 与单融合 Kernel 各自的 HBM 总流量、流量压缩比及估算耗时；② 如果在 `mul_scale` 和 `silu` 之间插入一个不可融合的 `MatMul`（同尺寸读写），融合后会有几个 Kernel，HBM 总流量变为多少？**

<details><summary>参考思路与定量推导</summary>

- **① 全逐点可融合链**：
  - 单张量体积 $B = 4096 \times 4096 \times 2\text{ B} = 33{,}554{,}432\text{ B} = \mathbf{32\text{ MiB}}$。
  - **Eager（4 Kernels）**：
    - `add_bias`：读 `x, bias` + 写 `t1` = 3 份；
    - `mul_scale`：读 `t1, scale` + 写 `t2` = 3 份；
    - `silu`：读 `t2` + 写 `t3` = 2 份；
    - `residual_add`：读 `t3, res` + 写 `out` = 3 份；
    - 合计 **$11$ 份 = $352\text{ MiB}$**（约 $369.1\text{ MB}$），耗时 $\approx 369.1\text{ MB} / 2500\text{ GB/s} \approx \mathbf{147.6\ \mu\text{s}}$。
  - **Fused（1 Kernel）**：入口读 `x, bias, scale, res`（4 份），片上算完写 `out`（1 份），合计 **$5$ 份 = $160\text{ MiB}$**（约 $167.8\text{ MB}$），耗时 $\approx \mathbf{67.1\ \mu\text{s}}$。
  - **流量压缩比**：$352 / 160 = \mathbf{2.20\times}$。
- **② 中间插入不可融合 `MatMul` 屏障**：
  - 融合组被切分为 **3 个 Kernel**：`[add_bias, mul_scale]`（读 3 写 1 = 4 份）→ `[MatMul]`（读激活 1 + 写输出 1 = 2 份，另加权重读取）→ `[silu, residual_add]`（读 2 写 1 = 3 份）。
  - 仅计激活与外部逐点张量流量变为 $4 + 2 + 3 = \mathbf{9}$ 份（**$288\text{ MiB}$**），比无屏障融合多出 4 份跨界落盘/重读流量！

</details>

4. **【现场定量速算】某在线服务开启 `torch.compile(fn, dynamic=True)`，按顺序收到 6 个批次形状 `(1, 16)`、`(4, 16)`、`(8, 32)`、`(1, 64)`、`(16, 1)`、`(32, 1)`（两个维度均动态）。请精确列出每一次请求的 Guard Key、是否命中缓存、以及总共触发了几次编译？为什么上线预热只跑一次 `(1, 16)` 会引发线上延迟毛刺？**

<details><summary>参考思路与定量推导</summary>

- **PyTorch 0/1 特化法则**：仅 `dim >= 2` 泛化为 `"SymInt"`，而 `dim == 0` 或 `dim == 1` 永远保留为精确整数常量。
- **逐条推演**：
  1. `(1, 16)` → Guard `(1, "SymInt")` → **编译 #1**
  2. `(4, 16)` → Guard `("SymInt", "SymInt")` → **编译 #2**
  3. `(8, 32)` → Guard `("SymInt", "SymInt")` → **HIT (#2)**
  4. `(1, 64)` → Guard `(1, "SymInt")` → **HIT (#1)**
  5. `(16, 1)` → Guard `("SymInt", 1)` → **编译 #3**
  6. `(32, 1)` → Guard `("SymInt", 1)` → **HIT (#3)**
- **总计触发 3 次编译、3 次命中**。如果上线前只用 `(1, 16)` 预热，则只填充了 `(1, "SymInt")` 槽位，线上首次出现多 Batch Prefill `(4, 16)` 或多 Batch Decode `(16, 1)` 时就会在真实用户请求链路中现场卡死数秒触发重编译！

</details>

5. **【故障与源码诊断】某团队训练 7B 模型时发现开启 `torch.compile(full_model)` 后，单卡显存下降了 15%，但 8 卡 FSDP 训练速度反而比 Eager 慢了 20%，且首次编译耗时 18 分钟。请从编译栈与分布式通信交互角度定位全部 2 个根因，并给出 TorchTitan 推荐的工业解法。**

<details><summary>参考思路与关键要点</summary>

- **根因 1（隐形 Graph Break 撕裂 FSDP 通信重叠）**：对整张 `full_model` 编译且未加 `fullgraph=True` 时，块间/块内的日志、指标 `.item()` 或自定义通信钩子触发大量 Graph Break，导致 FSDP 的异步 `AllGather` 预取与反向 `ReduceScatter` 无法与计算流重叠，退化为串行等待。
- **根因 2（巨图展开导致编译时长爆炸）**：整模型 32 层被展开为一张含数千节点的巨型 FX 图，TorchInductor 的依赖图分析、调度与代码生成复杂度呈超线性增长，导致冷启动编译长达十余分钟。
- **工业级解法（Regional Compilation）**：
  1. 不对顶层 `model` 整图编译，而是遍历同构的 `model.layers`，对每个 `TransformerBlock` 独立应用 `block.compile(fullgraph=True)`；
  2. 32 个结构相同的层可高度复用编译缓存，编译时间立减 **10×–20×**；
  3. 块内 `fullgraph=True` 强制零断点拿满所有 RMSNorm/RoPE/SwiGLU 融合，块外完整保留 FSDP2 的层间通信-计算重叠流水线！

</details>

6. **【故障诊断】为什么开启 `torch.compile(step_fn, mode="reduce-overhead")` 跑自回归解码循环时，可能会抛出 `accessing tensor output of CUDAGraphs that has been overwritten` 或发生静默结果错乱？除了关掉 CUDA Graph，该如何从根源优雅修复？**

<details><summary>参考思路与关键要点</summary>

- **底层根因**：`reduce-overhead` 底层通过 **CUDAGraphTrees** 录制固定 GPU 物理内存地址的 Kernel 发射图。当循环第 $t+1$ 步回放同一张 Graph 时，会**原地覆写**第 $t$ 步写出的静态输出缓冲；如果调用方把第 $t$ 步返回的张量直接存进历史列表或传给后续未同步的消费者，就会读到被篡改的脏数据或触发框架的活体检查报错。
- **正确修复手法**：
  1. 在每一轮解码步开头显式声明 **`torch.compiler.cudagraph_mark_step_begin()`**，告知 CUDAGraphTrees 上一步生命周期边界；
  2. 对任何需要跨步留存的返回值执行显式 **`.clone()`**（把结果从静态 Graph 缓冲拷到常规动态分配器显存中），由于输出仅是小体积 logits/next_token，拷贝开销微乎其微；
  3. 对动态 Batch 做好固定档位 Padding 分桶，防止为数百种不同形状各自创建静态显存池导致 OOM。

</details>

7. **【大厂 Staff 级连环追问链】主问：请从端到端架构视角，设计一套将 `torch.compile` 深度集成进高并发 LLM 推理引擎（如 vLLM V1 / SGLang）的完整方案。**

<details><summary>完整 Staff 级主答 + 3 轮递进深挖追问</summary>

- **主问核心架构方案**：
  - 不能对包含 PagedAttention/FlashInfer 的整模型直接套 `reduce-overhead`，而应采用 **CustomOp 注册 + Piecewise Split Compilation + 分桶 CUDA Graph + 持久化磁盘缓存**：
    1. 用 `@torch.library.custom_op` + `register_fake` 把变长分页注意力（`unified_attention`）与多卡 `all_reduce` 注册为不透明原语，确保 TorchDynamo 无断点捕获完整全模型 FX 图；
    2. 自定义编译后端在 `splitting_ops` 处将整图精准切分为“外围密集子图（RMSNorm/QKV/RoPE/O_Proj/SwiGLU）”与“不透明 Attention 节点”；
    3. 对外围子图走 TorchInductor 融合为 Triton 内核，并按预设 Batch 分桶（如 `1, 2, 4, 8, ..., 256, 512`）录制 Piecewise CUDA Graph，通过全局共享显存池复用跨分桶激活内存。

- **追问 1：为什么 AOTAutograd Min-Cut 切分器在训练时至关重要，但在纯推理引擎集成中基本退场？推理时后端最核心的优化变成什么？**
  - **要点**：推理无反向传播（`torch.inference_mode()`），不存在“保存前向激活给反向用”的跨割代价，因此 Min-Cut 退化为纯前向图。推理时后端的头号核心变成：**① 消除短序列/小 Batch 下的 CPU Launch 税（Piecewise CUDA Graph）**；**② 融合权重量化反量化（W4A16/FP8）与逐点胶水层（RMSNorm + Quantize FP8 融合，避免额外写一遍 BF16 激活回 HBM）**；**③ 与多卡 TP `all_reduce` 的 CustomOp 融合（如 Residual Add + RMSNorm + AllReduce 融合内核）**。

- **追问 2：如果线上集群有 200 台推理节点弹性扩容，开启 `max-autotune` 后每台新 Pod 启动都要现场编译 8 分钟，怎么解决冷启动 SLA？**
  - **要点**：构建 **AOT 编译产物缓存流水线（Artifact Caching / MegaCache）**：① 在 CI/CD 阶段用目标同款 GPU 型号（相同 SM 架构、CUDA/Triton/PyTorch 版本）预先跑通全部分桶 Warmup；② 打包 `TORCHINDUCTOR_CACHE_DIR` 与 FX Graph Cache（开启 `TORCHINDUCTOR_FX_GRAPH_CACHE=1` + `TORCHINDUCTOR_AUTOGRAD_CACHE=1`）打入容器镜像或推至高速对象存储/共享只读卷；③ 扩容 Pod 启动时直接命中磁盘预编译 `.cubin`/Triton 产物，把冷启动编译时间从 8 分钟压缩至 **5–15 秒**！

- **追问 3：当某条融合后的 RMSNorm+FP8 算子在 B200 上实测带宽仍只有理论值的 65%，你怎么判断瓶颈是在 TorchDynamo、TorchInductor 代码生成、还是硬件本身？**
  - **要点**：三步闭环定位法：① 用 `nsys` 看 GPU Timeline 是否有 CPU Launch 间隙或 Graph Break 碎核（排 Dynamo/Graph 问题）；② 用 `TORCH_LOGS="output_code"` 导出 Inductor 生成的 Triton 源码，检查是否发生非向量化访存、多余的 FP32 类型回退、或 `XBLOCK/RBLOCK` 分块过小导致 Occupancy / 带宽吃不满；③ 用 `ncu --set full` 看 `dram__throughput.avg.pct_of_peak_sustained_elapsed`、L2 命中率与 Register Spilling——若确为 Inductor 启发式调度未能利用 Hopper/Blackwell 硬件特性（如 TMA/PDL/2-SM 协同），则手写定制 Triton/CuTe Kernel 并用 `@torch.library.custom_op` 无缝插回主编译图！

</details>
