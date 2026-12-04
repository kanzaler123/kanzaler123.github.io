---
id: train-memory-zero
title: 训练显存账本与 ZeRO
titleEn: Training Memory & ZeRO
stage: 算子显存层
stageEn: Kernels & Memory
stageOrder: 1
order: 2
prereqs: []
crossPrereqs: [pytorch-internals, roofline-arithmetic]
status: todo
deliverable: 单卡实测 FP32/BF16+AdamW/重计算显存峰值并精确对账，推导出 ZeRO-1/2/3 显存与通信公式
---

# 训练显存账本与 ZeRO

> **为什么要学**：训练大模型撞上的第一堵墙几乎永远是 `CUDA Out of Memory`。只有把权重、梯度、AdamW 优化器状态和前向激活值精确核算到**每一字节**，才能彻底看懂混合精度、激活重计算、ZeRO-1/2/3 和 PyTorch FSDP2 到底省掉了哪一块、又用怎样的计算或通信作为代偿。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：训练大模型之所以动不动就显存爆炸，是因为你不仅要放模型本身（$2\Psi$），还得养活比它胖 7 倍的“梯度 + 优化器三件套”（共 **$16\Psi$**）和漫山遍野的“中间草稿纸（激活值）”；**ZeRO** 就是把这份 16 倍重的家当平摊给多张卡各自保管一份。
- **生活类比**：假设 8 位工程师合伙维护一本 14 GB 的代码仓库（权重）外加 98 GB 的历史提交与调试笔记（梯度 + AdamW 状态，总共 **112 GB**）。传统 **DDP** 像每人电脑里都死存一份完整 112 GB 拷贝，直接撑爆硬盘；**ZeRO-1/2/3** 则是大家建共享局域网分担存储——ZeRO-1 先把最胖的 84 GB 优化器笔记按人头均分（单人立刻瘦身 70%，而且沟通量一字节没多！），ZeRO-3 连代码本体都拆成 8 份，写到哪段再临时借来看一眼，单人硬盘瞬间压到 **14 GB**！
- **16 行零依赖可跑玩具**（算出 7B 模型在 8 卡 DDP vs ZeRO-1/2/3 下的单卡静态显存与通信量）：

```python
psi_gb = 7.0  # 7B 参数（每 1*Psi 字节 = 7 GB）
N = 8         # 8 张 GPU 数据并行

configs = [
    ("标准 DDP",  16 * psi_gb,                2.0),
    ("ZeRO-1  ",   4 * psi_gb + 12 * psi_gb/N, 2.0),
    ("ZeRO-2  ",   2 * psi_gb + 14 * psi_gb/N, 2.0),
    ("ZeRO-3  ",  16 * psi_gb / N,             3.0),
]
for name, vram_gb, comm_x in configs:
    print(f"{name} | 单卡静态显存 = {vram_gb:6.2f} GB | 单步通信量 = {comm_x:.1f} * Psi")
```

- **进入本节前记住这 3 个词**：
  1. **$16\Psi$ 静态显存**：BF16 权重(2) + 梯度(2) + FP32 主权重(4) + AdamW 动量 $m,v$(4+4)，少一字节都不行；
  2. **激活重计算（Checkpointing）**：前向扔掉中间草稿纸，反向用到时重算一遍（多花 33% 算力省 80% 激活显存）；
  3. **ZeRO-1/2/3（FSDP）**：逐级把优化器、梯度、权重按卡数切分，用可控通信换取 $N$ 倍显存容量。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：开启 BF16 混合精度训练后，静态模型显存会从 $16\Psi$ 直接腰斩成 $8\Psi$。 | **一字节都没省！** 因为仍必须存 BF16 权重($2\Psi$) + 梯度($2\Psi$) + **FP32 Master Weights ($4\Psi$)** + FP32 AdamW $m,v$ ($8\Psi$) = 依然是 **$16\Psi$**（若配 FP32 梯度累积缓冲甚至是 **$18\Psi$**）。BF16 省的是**激活值体积减半**与吃满 Tensor Core 算力！ |
| **误区 2**：BF16 动态范围跟 FP32 一模一样（$10^{\pm 38}$），所以不需要 Loss Scaling，也不需要 FP32 Master Weights。 | 不需要 Loss Scaling 是对的，但**绝对不能省 FP32 Master Weights**！BF16 只有 7 位尾数（精度步长 $\sim 0.78\%$），单步微小权重更新 $\Delta w \approx 10^{-4}$ 加到 $w=1.0$ 上会被直接舍入吞没（Swamping），导致训练彻底停滞。 |
| **误区 3**：开启 ZeRO-1 和 ZeRO-2 省了 75%–87.5% 静态显存，代价一定是大幅增加多卡通信量。 | **零额外通信！** ZeRO-1/2 只是把 DDP 原本的一次 `AllReduce`（$2\Psi$）拆为等价的 `ReduceScatter`($1\Psi$) + 本地优化器步 + `AllGather`($1\Psi$)，通信总字节数与 DDP 严格完全一致！唯有 ZeRO-3 / FSDP 才增加 50% 通信至 $3\Psi$。 |
| **误区 4**：只要开到 ZeRO-3 / FSDP，训练长上下文（如 16K–32K）就绝对不会再 OOM。 | ZeRO-3 **只切分静态显存，完全不切分单卡的动态激活值**！长上下文下每卡仍需独立存储自己 micro-batch 的全部前向激活 + 当前层未切分权重 + 超大词表 FP32 Logits，不配 FlashAttention、Checkpointing 或 SP/CP 照样秒炸 OOM。 |
| **误区 5**：训练脚本跑通 Step 0 没 OOM，后面就不会 OOM 了。 | PyTorch `AdamW` 的一阶/二阶动量状态 $m, v$（高达 $8\Psi$！）是在 <strong>Step 0 末尾第一次 `opt.step()` 时才延迟分配（Lazy Allocation）</strong>的！因此真正峰值显存总是出现在 **Step 1 的前反向**，做显存压测至少必须跑满 3 步。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

许多初学者有一个致命直觉误区：“7B 模型权重用 BF16 存只要 $7\text{B} \times 2\text{ B} = 14\text{ GB}$，我的 24GB RTX 4090 应该能轻松微调吧？”——现实是哪怕 `batch_size=1`、`seq_len=128` 也会瞬间 OOM。

原因在于全参数训练的静态显存不是 $2\Psi$，而是 **$16\Psi$ 字节**（BF16 混合精度 + AdamW）：7B 模型仅静态状态就需要 $7 \times 16 = 112\text{ GB}$，是单张 80GB H100 显存的 $1.4\times$、单张 24GB RTX 4090 的 $4.7\times$；再加上动辄数十 GB 的前向激活值（Activations），不靠显存拆分与重计算，根本无法启动训练。

```mermaid
flowchart TD
    VRAM["单卡训练峰值显存 (Peak VRAM)"] --> STATIC["静态显存 (Static State = 16*Psi Bytes)"]
    VRAM --> DYN["动态显存 (Activations = O(L * b * s * h))"]
    VRAM --> BUF["临时缓冲与碎片 (CUDA Allocator / Comm Buffers)"]

    STATIC --> P["模型权重 BF16 (2*Psi)"]
    STATIC --> G["梯度 BF16 (2*Psi)"]
    STATIC --> O["AdamW 状态 FP32 (Master 4*Psi + m 4*Psi + v 4*Psi = 12*Psi)"]

    O -->|"ZeRO-1 切分"| Z1["省掉 75% 静态显存 (通信仍为 2*Psi)"]
    G -->|"ZeRO-2 叠加切分"| Z2["省掉 87.5% 静态显存 (通信仍为 2*Psi)"]
    P -->|"ZeRO-3 / FSDP2 全切"| Z3["静态显存降为 16*Psi/N (通信增至 3*Psi)"]
    DYN -->|"Activation Checkpointing"| CKPT["+33% FLOPs 换取激活显存骤降"]
```

## 2. 核心原理深挖

### 2.1 静态显存账本（$16\Psi$ 逐字节核算）与 BF16 精度陷阱

设模型可训练参数个数为 $\Psi$，对比纯 FP32 与 BF16/FP16 混合精度搭配 AdamW 的静态显存构成（单位：**字节**）：

| 显存组件 | 纯 FP32 + AdamW | BF16 混合精度 + AdamW（标准） | Megatron/DeepSpeed（带 FP32 梯度累积） |
| :--- | :---: | :---: | :---: |
| 前向/反向权重 | $4\Psi$（FP32） | $2\Psi$（BF16） | $2\Psi$（BF16） |
| 梯度（Gradients） | $4\Psi$（FP32） | $2\Psi$（BF16） | $4\Psi$（FP32 梯度主缓冲） |
| 优化器：FP32 Master Weights | $0$（权重本身即 FP32） | $4\Psi$（FP32） | $4\Psi$（FP32） |
| 优化器：一阶动量 $m_t$ | $4\Psi$（FP32） | $4\Psi$（FP32） | $4\Psi$（FP32） |
| 优化器：二阶动量 $v_t$ | $4\Psi$（FP32） | $4\Psi$（FP32） | $4\Psi$（FP32） |
| **静态显存合计** | **$16\Psi$ Bytes** | **$16\Psi$ Bytes** | **$18\Psi$ Bytes** |

> **关键洞察 1**：BF16 混合精度**并不会减少静态显存**（仍是 $16\Psi$，甚至 $18\Psi$），它真正的收益在于：① 激活值体积减半；② 激活/权重 HBM 带宽减半；③ 激活 Tensor Core BF16 算力（通常是 FP32 的 $4\times \sim 16\times$）。

> **关键洞察 2：为什么 BF16 无需 Loss Scaling，却仍必须保留 FP32 Master Weights？**
> - **FP16**（1 符号 + 5 指数 + 10 尾数）：最大仅 $65504$，最小正规数 $6.1\times 10^{-5}$，反向小梯度极易直接下溢为 $0$，因此必须乘以动态缩放因子（Dynamic Loss Scaling）把梯度抬进表达区，更新前再除回去。
> - **BF16**（1 符号 + 8 指数 + 7 尾数）：指数位与 FP32 完全一致（范围 $10^{\pm 38}$），梯度绝不轻易下溢，无需 Loss Scaling；但它的尾数只有 7 位，精度步长 $\text{ULP}_{\text{BF16}}(w) \approx 2^{-7} |w| \approx 7.8 \times 10^{-3} |w|$。
> - 当权重 $w \approx 1.0$、单步更新量 $\Delta w = \eta \cdot \hat{m}_t / \sqrt{\hat{v}_t} \approx 10^{-4}$ 时，由于 $|\Delta w| < \frac{1}{2}\text{ULP}_{\text{BF16}}(1.0) \approx 3.9 \times 10^{-3}$，直接在 BF16 上执行 $w \leftarrow w - \Delta w$ 会被舍入回原值 $w$，出现<strong>更新吞没（Swamping）</strong>导致 Loss 纹丝不动！因此必须用 FP32 Master Weights 累加微小更新，再截断拷贝回 BF16 供下一次前向使用。

### 2.2 动态显存账本：激活值公式、梯度累积与选择性重计算

为了反向传播求导（链式法则 $\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}$），前向传播必须把每一层算子的输入张量（Saved Tensors）留在显存里。根据 Megatron-LM v3（Korthikanti et al.）对标准 Transformer 层（BF16 = 2B，FFN 中间维 $4h$，未使用 FlashAttention）的精确核算，单层激活显存为：

$$
M_{\text{act/layer}} = s \cdot b \cdot h \left(34 + \frac{5 a s}{h}\right)\text{ Bytes}
$$

其中 $b$ 为 micro-batch size，$s$ 为序列长度，$h$ 为隐藏维，$a$ 为注意力头数。代入 7B 级模型（$L=32, h=4096, a=32, b=1, s=4096$）：
- 线性部分 $34 \cdot s b h \cdot L \approx 18.2\text{ GB}$；
- 二次 Attention 部分 $5 a s^2 b \cdot L \approx 85.9\text{ GB}$！随 $s^2$ 爆炸，瞬间淹没静态显存。

驯服激活显存的三大武器：
1. **梯度累积（Gradient Accumulation）**：将全局 Batch $B = b \cdot k$ 拆为 $k$ 个 micro-batch 串行前反向并原地累加梯度，每 $k$ 步才 `optimizer.step()`。激活峰值严格锁定在 $O(b)$，零额外计算，但会拉长单步时间且不降低静态显存。
2. **全量激活重计算（Activation Checkpointing）**：每层仅保存进入该层的输入张量（每层仅 $2sbh$ 字节），反向算到该层时重新跑一遍前向恢复中间激活。因为标准训练中 $\text{FLOPs}_{\text{fwd}} : \text{FLOPs}_{\text{bwd}} \approx 1 : 2$（前向 $2ND$、反向 $4ND$），多算一遍前向让总计算量从 $6ND \to 8ND$，即以 **+33.3% 的计算时间** 换取 80%–90% 的激活显存削减。
3. **选择性重计算（Selective Recomputation，Megatron-LM v3）**：观察到上述公式里 $\frac{5as}{h}$ 项（Attention $QK^\top$、Softmax、Dropout）占了大头显存但 FLOPs 占比极低，而线性层 GEMM 相反。因此**只重算 Attention/Softmax/Dropout（或配合 FlashAttention）**，保留线性层输入，仅增加 $<10\%$ 计算量就能砍掉 $\sim 70\%$ 激活显存。

### 2.3 ZeRO-1 / 2 / 3 显存公式与 $2\Psi$ vs $3\Psi$ 通信推导

数据并行（DDP）中每张卡完整复制一份 $16\Psi$ 静态状态，造成严重的 $N$ 倍冗余。**ZeRO（Zero Redundancy Optimizer）** 将冗余状态按数据并行度 $N$ 均匀切分到 $N$ 张卡上（下表显存单位为 **Bytes**，通信量为单卡单步总收发元素个数；BF16 乘以 $2$ 即为通信字节数）：

| 并行策略 | 切分对象 | 单卡静态显存（Bytes） | 7B 模型 $N=8$ 单卡静态显存 | 单卡通信量（按元素数 $\Psi$ 计） | 通信分解细节 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **标准 DDP** | 无 | $16\Psi$ | $112.0\text{ GB}$ | $2\Psi \cdot \frac{N-1}{N} \approx 2\Psi$ | 反向 Gradient `AllReduce`（$1\Psi$ RS + $1\Psi$ AG） |
| **ZeRO-1** ($P_{os}$) | 优化器状态（$12\Psi$） | $4\Psi + \frac{12\Psi}{N}$ | $38.5\text{ GB}$ | $\approx 2\Psi$ | 反向 Gradient `ReduceScatter` ($1\Psi$) + 更新后 Param `AllGather` ($1\Psi$) |
| **ZeRO-2** ($P_{os+g}$) | 优化器 + 梯度（$14\Psi$） | $2\Psi + \frac{14\Psi}{N}$ | $26.25\text{ GB}$ | $\approx 2\Psi$ | 同上：逐层梯度归约完立刻释放非本卡分片（通信量仍为 $2\Psi$！） |
| **ZeRO-3 / FSDP** ($P_{os+g+p}$) | 优化器 + 梯度 + 参数 | $\frac{16\Psi}{N}$ | $14.0\text{ GB}$ | $\approx 3\Psi$（**+50%**） | 前向 Param `AllGather` ($1\Psi$) + 反向 Param `AllGather` ($1\Psi$) + 反向 Grad `ReduceScatter` ($1\Psi$) |

**为什么 ZeRO-1 和 ZeRO-2 一字节通信都没多？**
因为一次 `AllReduce` 在底层通信原语上严格等价于 `ReduceScatter`（通信量 $\frac{N-1}{N}\Psi$）紧跟 `AllGather`（通信量 $\frac{N-1}{N}\Psi$）。ZeRO-1/2 只是把 `AllReduce` 拆开：反向传播只做前半段 `ReduceScatter`，每张卡拿到自己负责那 $\frac{1}{N}$ 的归约梯度后立刻就地更新自己那 $\frac{1}{N}$ 的优化器与权重，更新完再做后半段 `AllGather` 广播最新权重给所有卡——总通信量纹丝不动，依然是 **$2\Psi$**！

而 **ZeRO-3** 连权重本身都不常驻全量：前向算到第 $l$ 层前必须先 `AllGather` 拼齐第 $l$ 层权重，算完立刻释放；反向回到第 $l$ 层时权重早已释放，只好再做一遍 `AllGather` 拼回来求导，求完再 `ReduceScatter` 梯度。因此多出来的那 **$1\Psi$** 正是**前向传播的权重 `AllGather`**（若开启重计算且跨模块，实际参数收集还会与 Prefetch 流水线深度耦合）。

### 2.4 PyTorch FSDP2（`DTensor`）架构演进与 Prefetch 隐藏

早期 PyTorch **FSDP1** 为了合并通信，把整个子模块的所有参数硬拼成一根一维大张量 `FlatParameter`。这带来了诸多工程噩梦：难以对单个权重设置冻结（LoRA）、难以混用不同 dtype（如 FP8 权重 + BF16 Norm）、Checkpoint 合并转换痛苦。

新一代 **PyTorch FSDP2（`torch.distributed.fsdp.fully_shard`）** 彻底抛弃 `FlatParameter`，改用 **Per-Parameter `DTensor`**：
- 每个参数独立沿第 0 维切分（`Shard(0)`），保持原张量语义，天然兼容 `torch.compile`、LoRA 冻结与无痛分布式 Checkpoint（DCP）；
- **通信-计算重叠（Prefetching）**：在独立 CUDA 通信流上，计算第 $l$ 层矩阵乘的同时提前 `AllGather` 第 $l+1$ 层的 `DTensor` 权重，反向计算第 $l$ 层的同时异步 `ReduceScatter` 第 $l+1$ 层的梯度。只要满足单层计算耗时 $\ge$ 单层 `AllGather` 耗时，ZeRO-3 多出的 50% 通信就能被近乎完全隐藏。

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

以一台真实的 **8×H100 SXM（单卡 80 GB HBM3，机内 NVLink 单向 $450\text{ GB/s}$，实测有效 BF16 算力 $500\text{ TFLOPS}$）** 全参训练 **Llama-3-8B（$\Psi=8.03\text{B}, L=32, h=4096, a=32, V=128{,}256$，单卡 $b=2, s=4096$）** 为例，逐字节把静态、动态、隐形词表大头与通信隐藏条件全部对账清楚：

1. **静态显存逐级对账（总静态 $16\Psi = 128.5\text{ GB}$）**
   - **纯 DDP ($N=8$)**：$128.5\text{ GB/卡}$ $\Rightarrow$ 80 GB H100 直接启动即 OOM！
   - **ZeRO-1 ($N=8$)**：$4\Psi + 12\Psi/8 = 32.1 + 12.0 = \mathbf{44.1\text{ GB/卡}}$（立省 84.4 GB，且通信量仍为 $2\Psi$）；
   - **ZeRO-2 ($N=8$)**：$2\Psi + 14\Psi/8 = 16.1 + 14.1 = \mathbf{30.2\text{ GB/卡}}$（通信量仍为 $2\Psi$）；
   - **ZeRO-3 / FSDP2 ($N=8$)**：$16\Psi/8 = \mathbf{16.1\text{ GB/卡}}$（外加当前层 + Prefetch 下一层全量权重缓冲约 `~1.0 GB`）。

2. **动态激活 + 隐形 128K 词表 Logits 大头对账（$b=2, s=4096$）**
   - **未开 FlashAttention & 未开重计算**：
     - 线性层激活：$34 \cdot s b h \cdot L = 34 \times 4096 \times 2 \times 4096 \times 32 = \mathbf{36.5\text{ GB}}$；
     - 二次 Attention 激活：$5 \cdot a s^2 b \cdot L = 5 \times 32 \times 4096^2 \times 2 \times 32 = \mathbf{171.8\text{ GB}}$（合计 **208.3 GB**，哪怕开 ZeRO-3 照样瞬间炸卡！）；
   - **叠加 FlashAttention-2（消除 $O(s^2)$）+ 全量 Checkpointing**：
     - 32 层边界输入保存：$32 \times (2 \cdot b s h) = 32 \times 67.1\text{ MB} = \mathbf{2.15\text{ GB}}$；
     - 单层峰值临时激活（反向重算 1 层）：$\sim \mathbf{1.15\text{ GB}}$；
     - **致命隐形大头 — 128K 大词表 FP32 Cross-Entropy Logits**：

       $$
       M_{\text{logits}} = b \cdot s \cdot V \times 4\text{ B (FP32)} \times 2\text{ (前向+反向梯度)} = 2 \times 4096 \times 128256 \times 8\text{ B} = \mathbf{8.40\text{ GB}}
       $$

       （若 `b=4` 直接飙到 **16.8 GB**！采用 **Liger-Kernel / Chunked Fused Cross-Entropy** 沿 Token 维分块算损失，可将此项瞬间压到 $< 0.3\text{ GB}$！）。
   - **单卡最终峰值总账（FSDP2 + FlashAttn + Full Ckpt + Fused CE）**：

     $$
     16.1\text{ (Static)} + 1.0\text{ (Prefetch)} + 3.3\text{ (Ckpt Act)} + 0.3\text{ (Fused CE)} + 3.5\text{ (CUDA/Alloc)} \approx \mathbf{24.2\text{ GB}} \ll 80\text{ GB}
     $$

     剩余 55 GB 宽裕显存甚至允许关闭 Full Ckpt 改用零重算（仅占 `16.1 + 36.5 + 3.5 ≈ 56.1 GB`），直接白捡 **+33% 训练吞吐**！

3. **FSDP2 通信隐藏校验（NVLink vs 跨机 400G IB）**
   - 本例单卡本地 Token 批大小 $B_{\text{local}} = b \cdot s = 2 \times 4096 = \mathbf{8,192\text{ Tokens/GPU}}$；
   - 机内 NVLink 重叠门槛：$B_{\min}^{\text{NVLink}} = C_{\text{gpu}} / W_{\text{link}} = 500\text{T} / 450\text{G} \approx \mathbf{1,111\text{ Tokens/GPU}}$ $\Rightarrow 8,192 \gg 1,111$，**通信 100% 被完美隐藏！**
   - 若直接无脑跨机 8 节点（64 卡）跑纯 ZeRO-3 走单口 400G IB（有效 $45\text{ GB/s}$）：门槛飙至 $B_{\min}^{\text{IB}} \approx \mathbf{11,111\text{–}22,222\text{ Tokens/GPU}}$ $\Rightarrow 8,192 < B_{\min}^{\text{IB}}$，必然暴露通信气泡，必须切换为 **HSDP（机内 8 卡 FSDP2 + 机间 8 节点 DDP）**！

### 2.6 训练显存优化与切分选型决策树及权衡矩阵

```mermaid
flowchart TD
    START["全参训练显存预算超单卡上限?"] --> Q1{"瓶颈主要是动态激活还是静态 16*Psi 模型状态?"}
    Q1 -->|"动态激活主导 (长序列 / 大 Batch)"| ACT["第 1 步: 开启 FlashAttention + Fused Chunked CE<br/>第 2 步: 减小 b 配梯度累积 / Selective Checkpointing<br/>第 3 步: 仍爆则开启 Full Checkpointing (+33% FLOPs)"]
    Q1 -->|"静态 16*Psi 主导 (7B-70B+)"| Q2{"当前训练规模是单机 (<=8 卡 NVLink) 还是多机 (IB)?"}
    Q2 -->|"单卡极限微调"| SINGLE["PEFT LoRA/QLoRA 或 ZeRO-Offload CPU<br/>(以 PCIe 带宽换显存容量)"]
    Q2 -->|"单机 <=8 卡 NVLink"| INTRA["首选 PyTorch FSDP2 (ZeRO-3) 或 ZeRO-2<br/>机内 450GB/s NVLink 轻松 100% 隐藏 Prefetch 通信"]
    Q2 -->|"多机集群 (64-1024+ 卡)"| Q3{"单机 8 卡 FSDP2 是否已能装下模型静态状态?"}
    Q3 -->|"能装下 (如 7B-32B)"| HSDP["首选 HSDP (机内 FSDP2 + 机间 DDP)<br/>避开跨机 IB 高频 AllGather 气泡"]
    Q3 -->|"装不下 (70B-671B)"| D3["升级至 3D 并行 (机内 TP+SP + 跨机 PP + ZeRO-1)<br/>严禁 PP 叠加 ZeRO-3 引发微批重拉灾难!"]
```

| 显存优化武器 | 削减对象 | 显存削减幅度 | 额外计算 / 通信代价 | 推荐启用优先级 |
| :--- | :--- | :---: | :--- | :---: |
| **FlashAttention-2/3** | Attention $O(s^2)$ 激活 | **60%–85% 激活** | **反向反而快 2×–4×**（零净代价） | **P0（无条件必开）** |
| **Chunked Fused CE (Liger)** | `[b, s, V]` 大词表 Logits | **95% 词表显存** | **更省 HBM 带宽反而提速** | **P0（大词表必开）** |
| **ZeRO-1 / ZeRO-2** | 优化器 $12\Psi$ / 梯度 $2\Psi$ | **75%–87.5% 静态** | **0 额外通信**（与 DDP 同为 $2\Psi$） | **P0（多卡默认开）** |
| **FSDP2 / ZeRO-3 (机内)** | 全静态 $16\Psi$ | **$N\times$ 线性切分** | $+50\%$ 通信（NVLink 几乎全隐藏） | **P1（单机大模型主力）** |
| **Full Checkpointing** | 中间层激活 | **80%–90% 激活** | $+33.3\%$ FLOPs（HFU 升、吞吐降 ~25%） | **P2（显存真紧才开）** |
| **ZeRO-Offload (CPU)** | 优化器 / 权重卸载内存 | 极大幅突破显存墙 | 受 PCIe $24\text{ GB/s}$ 限制速度大幅下降 | **P3（低预算单机保底）** |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：训练脚本跑通 Step 0 显存还剩 22 GB，跑到 Step 1 突然原地 `CUDA Out of Memory`！
- **现场症状**：微调 14B 模型在 80 GB A100 上跑验证，Step 0 的 Forward 和 Backward 丝滑结束，日志打印 `alloc=57.8 GB / 80 GB`；结果刚进 Step 1 的 Forward 就瞬间爆出 `Tried to allocate 1.2 GiB` OOM。
- **排查根因**：`torch.cuda.memory._record_memory_history()` 导出 `memory_viz` 一眼锁定真相——① `AdamW` 在 Step 0 末尾第一次 `opt.step()` 时才延迟分配一阶/二阶动量 $m, v$（直接暴涨 $8\Psi$ 吃掉 14 GB+）；② 更隐蔽的是 `opt.zero_grad()` 没传 `set_to_none=True`，导致 Step 1 反向梯度和新激活叠加在保留的旧梯度缓冲上，同时 PyTorch Caching Allocator 因长短张量混布产生了 6 GB 不可复用碎片（`reserved - allocated` 差值巨大）！
- **根治方案**：① 始终使用 `opt.zero_grad(set_to_none=True)`；② 显存测试至少跑满 3 步；③ 设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 借助虚拟内存段映射彻底根治 Caching Allocator 碎片假 OOM。

#### 事故二：Llama-3（128K 词表）微调时明明开了 Full Checkpointing，激活峰值却比公式多出整整 16 GB！
- **现场症状**：按 Megatron 激活公式算完静态+重计算总显存应只有 38 GB，但在 `b=4, s=4096` 下实测峰值高达 55 GB 频频 OOM，百思不得其解。
- **排查根因**：Memory Snapshot 显示最高的那根“针尖尖峰”精准落在 `F.cross_entropy(logits.float(), labels)`！Llama-3 / Qwen2.5 词表膨胀到了 **128,256 / 151,936**，把 `[4, 4096, 128256]` 实体化并强转为 FP32 算损失与梯度瞬间吃掉 **$16.8\text{ GB}$** 瞬态峰值，远超前面 32 层 Transformer 全部重计算激活之和！
- **根治方案**：替换标准 `nn.CrossEntropyLoss` 为 **Chunked / Fused Linear Cross-Entropy（如 `Liger-Kernel` `LigerFusedLinearCrossEntropyLoss`）**，永不实体化完整的 `[B, S, V]` 大张量，按 4096 Token 切片在片上融合算完 `Linear + CE + dW/dX`，该 16.8 GB 尖峰瞬间缩水到 `< 0.5 GB`！

#### 事故三：将 8 卡 FSDP2（MFU 51%）直接扩容到 64 卡跨机纯 FSDP2，MFU 暴跌至 19%！
- **现场症状**：8B 模型在单机 8×H100 上跑 FSDP2 满载 MFU 51%，直接把 `world_size` 拉到 8 机 64 卡，期待 8× 线性提速，结果总吞吐只涨了不到 3×，单卡 MFU 惨跌至 19%。
- **排查根因**：`nsys` 时间线清晰看到每一层算完都在苦等红色 NCCL `AllGather` 与 `ReduceScatter` 阻塞！单卡 `B_local = 4096` Tokens 在跨 64 卡 400G IB 上远低于 Scaling Book 通信隐藏临界点（$11,111\text{–}22,222$ Tokens/GPU），跨机 ZeRO-3 的 $3\Psi$ 高频同步通信彻底暴露。
- **根治方案**：利用 PyTorch FSDP2 的 2D `DeviceMesh((8, 8))` 一键切换为 **HSDP（机内 8 卡 `Shard(0)` FSDP2 + 机间 8 节点 `Replicate` DDP 分桶异步 `AllReduce`）**，跨机只剩步末 1 次可完全隐藏的梯度通信，MFU 立刻反弹回 **49.5%**！

**显存与碎片诊断 2 条黄金配置/命令**：
```bash
# 1. 开启 CUDA 可扩展虚拟内存段，立治大张量反复分配引发的 Caching Allocator 碎片假 OOM
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# 2. 在代码里录制前 3 步精确分配时间线，拖拽至 https://pytorch.org/memory_viz 看穿每一字节尖峰
# torch.cuda.memory._record_memory_history(max_entries=100000)
# ... run 3 steps ...
# torch.cuda.memory._dump_snapshot("mem_snapshot.pickle")
```

## 3. 工程实战与最小可运行代码

下面的单卡脚本构建了一个约 120M 参数的 MiniGPT，自动在 4 种训练配置下实测 `torch.cuda.max_memory_allocated()` 并与理论静态公式逐项对账，同时用 10 行实验直观复现“纯 BF16 无 Master Weights 导致权重更新完全卡死（Swamping）”的现象。

```python
# save as: memory_ledger_bench.py
import gc
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class TransformerBlock(nn.Module):
    def __init__(self, d_model=768, n_heads=12):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab=32000, d_model=768, n_layers=12, n_heads=12):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.emb.weight  # weight tying

    def forward(self, idx, use_ckpt=False):
        x = self.emb(idx)
        for blk in self.blocks:
            x = checkpoint(blk, x, use_reentrant=False) if use_ckpt else blk(x)
        return self.head(self.ln_f(x))


def run_profile(name, amp_bf16=False, use_ckpt=False, batch=4, seq=512, accum=1):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = MiniGPT().cuda()
    psi = sum(p.numel() for p in model.parameters())
    # PyTorch AMP 典型配置：权重/梯度常驻 FP32（或手动 BF16 参数 + FP32 master），这里统一标准 AdamW
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for step in range(3):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x = torch.randint(0, 32000, (batch, seq), device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                logits = model(x, use_ckpt=use_ckpt)
                loss = logits.float().mean() / accum
            loss.backward()
        opt.step()

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    static_theory_mb = (16 * psi) / (1024 ** 2)  # 16*Psi Bytes (FP32 params+grads+m+v)
    print(f"[{name:24s}] Psi={psi/1e6:.1f}M | Static Theory={static_theory_mb:6.1f} MB "
          f"| Peak Alloc={peak_mb:7.1f} MB | Act+Tmp={peak_mb - static_theory_mb:7.1f} MB")
    del model, opt


def demo_bf16_swamping():
    """验证为什么纯 BF16 不留 FP32 Master Weight 会吞没小更新"""
    w_bf16 = torch.tensor([1.0], dtype=torch.bfloat16, device="cuda")
    w_fp32 = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    step_update = 1e-4  # 典型 lr * grad 量级
    for _ in range(1000):
        w_bf16 = w_bf16 - torch.tensor([step_update], dtype=torch.bfloat16, device="cuda")
        w_fp32 = w_fp32 - step_update
    print(f"\n[BF16 Swamping Check] 1000 steps of -1e-4 from 1.0:")
    print(f"  Pure BF16 weight : {w_bf16.item():.6f}  (完全卡死！更新被 ULP 吞没)")
    print(f"  FP32 Master -> BF16: {w_fp32.to(torch.bfloat16).item():.6f}  (精准更新到 ~0.90)")


if __name__ == "__main__":
    run_profile("FP32 + AdamW (B=4)",        amp_bf16=False, use_ckpt=False, batch=4, accum=1)
    run_profile("BF16 AMP + AdamW (B=4)",    amp_bf16=True,  use_ckpt=False, batch=4, accum=1)
    run_profile("BF16 + Full Ckpt (B=4)",    amp_bf16=True,  use_ckpt=True,  batch=4, accum=1)
    run_profile("BF16 + GradAccum (b=1x4)",  amp_bf16=True,  use_ckpt=False, batch=1, accum=4)
    demo_bf16_swamping()
```

**预期定量输出对照表（`memory_ledger_bench.py` · 120M MiniGPT · `vocab=32000, seq=512`）**：

| 实验配置 | 理论静态 ($16\Psi$) | 实测峰值 `Peak Alloc` | 动态激活+词表+临时 (`Act+Tmp`) | 关键定量现象解读 |
| :--- | :---: | :---: | :---: | :--- |
| **`FP32 + AdamW (B=4)`** | ~1,830 MB | ~4,650 MB | ~2,820 MB | 静态精确占 $16\Psi$，全精度激活 + `[4,512,32000]` logits 占大头 |
| **`BF16 AMP + AdamW (B=4)`** | ~1,830 MB | ~3,450 MB | ~1,620 MB | **静态 $16\Psi$ 一字节未减！** 但前向中间激活体积直接砍半 |
| **`BF16 + Full Ckpt (B=4)`** | ~1,830 MB | ~2,420 MB | **~590 MB** (**省 64%**) | 12 层中间激活几乎清零，剩余大头主要为 FP32 `logits` (256 MB) |
| **`BF16 + GradAccum (b=1x4)`** | ~1,830 MB | ~2,260 MB | **~430 MB** (**省 73%**) | Micro-batch 缩小 $4\times$，动态激活与 `logits` 同步缩小为 $1/4$ |
| **`BF16 Swamping Check`** | — | Pure BF16 = `1.000000` | FP32 Master = `0.902344` | 1000 步 `-1e-4` 更新在纯 BF16 上彻底卡死，铁证 Master Weights 必要性 |

**训练显存治理上线前 8 项工程检查清单**：
1. 开跑前先按静态公式 $M_{\text{static}} = 16\Psi / N$ + 激活公式 + **词表 `b*s*V*8 B` Logits 峰值** 对账，确认留足至少 15% 显存缓冲；
2. 任何显存基准压测至少跑满 **3 个完整训练步**（覆盖 Step 0 末尾 AdamW 懒分配的 $8\Psi$ 动量台阶），同时打印 `allocated` 与 `reserved`；
3. 全流程默认开启 `opt.zero_grad(set_to_none=True)` 与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 防碎片假 OOM；
4. 100K+ 大词表模型（Llama-3/Qwen/DeepSeek）必须用 **Fused Chunked Cross-Entropy（如 Liger-Kernel）** 替代原生 `nn.CrossEntropyLoss`；
5. 优先用 FlashAttention + Selective Recomputation 压激活，只在显存真不够时再开 Full Checkpointing（避免白扔 33% 算力）；
6. 多机扩展前先算 Scaling Book 通信重叠门槛 $B_{\text{local}} \ge C_{\text{gpu}} / W_{\text{link}}$，跨机 IB 若 $B_{\text{local}}$ 不达标立即改用 **HSDP** 或 **3D + ZeRO-1**；
7. 严禁把 **PP（大 $m$ 微批）与 ZeRO-3** 盲目叠加，防止单步内反复 `m` 次全网重拉参数砸穿 MFU；
8. 遇到疑难 OOM 时导出 PyTorch Memory Snapshot（`pytorch.org/memory_viz`），直接定位到精确行号与峰值张量形状再动刀。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

市面上讲训练显存与 ZeRO 的资料往往各用一套符号，极易让人迷失。本节把三大顶级教材——**Google DeepMind `jax-ml/scaling-book`**（通信-计算临界点推导）、**Hugging Face *The Ultra-Scale Playbook***（全链路精确显存账本与 FSDP2 演进）、**`bojieli/ai-infra-book` × `Stanford CS336`**（DDP 梯度分桶重叠与 ZeRO-1 优化器分片工程实现）——统一到同一套精确数学账本中。

#### 统一视角一：静态 $16\Psi$ vs 动态激活（含 TP / SP 精确化）总账

在任意 $N_d$ 路数据并行（DP / ZeRO）与 $t$ 路张量并行（TP）混合拓扑下，单卡显存峰值可分解为互不重漏的两大项（单位：**Bytes**，假设 BF16 权重/激活、AdamW FP32 状态）：

1. **静态模型状态（*The Ultra-Scale Playbook* × ZeRO 统一公式）**：

   $$
   M_{\text{static}} = \frac{1}{t}\left(\underbrace{\frac{2\Psi}{d_p}}_{\text{BF16 权重}} + \underbrace{\frac{2\Psi}{d_g}}_{\text{BF16 梯度}} + \underbrace{\frac{12\Psi}{d_o}}_{\text{FP32 Master}+m+v}\right)
   $$

   其中 DDP 取 $(d_p, d_g, d_o)=(1,1,1)$、ZeRO-1 取 $(1,1,N_d)$、ZeRO-2 取 $(1,N_d,N_d)$、ZeRO-3/FSDP 取 $(N_d,N_d,N_d)$。若保留 FP32 梯度累积主缓冲（Megatron/DeepSpeed 标配），梯度项由 $2\Psi$ 变为 $4\Psi$（总静态 $18\Psi$）。
2. **动态激活显存（*The Ultra-Scale Playbook* × Megatron-LM v3 精确公式）**：
   对 $L$ 层标准 Transformer（无 FlashAttention、Micro-batch $b$、序列长 $s$、隐藏维 $h$、注意力头数 $a$），单卡保存的全部前向激活为：

   $$
   M_{\text{act}} = s \cdot b \cdot h \cdot L \left(\underbrace{10}_{\text{LayerNorm/Residual/Dropout}} + \underbrace{\frac{24}{t}}_{\text{QKV/O/MLP 线性层}} + \underbrace{5\frac{a s}{h t}}_{\text{Attention } QK^\top / \text{Softmax}}\right)\text{ Bytes}
   $$

   - 当 $t=1$ 时退化为第 2.2 节的 $34 + \frac{5as}{h}$；
   - **关键洞察**：纯 TP 只能把 `24` 和 `5as/h` 除以 $t$，却切不动非 TP 区域的 `10`；开启 **Sequence Parallelism（SP）** 后 `10` 也变为 $\frac{10}{t}$（详见 [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/)）；
   - **Full vs Selective Activation Recomputation**：
     - **Full Checkpointing**：每层只保留输入 $2sbh$ 字节（总计 $2sbhL$），显存削减 $85\%\sim 95\%$，代价是重算前向使总 FLOPs 从 $6ND \to 8ND$（**$+33.3\%$ 计算时间**）；
     - **Selective Recomputation**：仅丢弃并重算二次项 $5\frac{as}{ht}$（或直接叠加 FlashAttention 让其永不落地 HBM），以 **$< 10\%$ 额外算力** 换掉长序列下 $70\%+$ 的激活峰值。

#### 统一视角二：`jax-ml/scaling-book` 的 FSDP / ZeRO-3 通信-计算全隐藏临界点

ZeRO-3 / FSDP 虽然把静态显存压到 $\frac{16\Psi}{N_d}$，但每步引入了 $3\Psi$ 通信（前向 `AllGather` + 反向 `AllGather` + 反向 `ReduceScatter`）。**到底需要多大的单卡本地 Batch（以 Token 数 $B_{\text{local}} = b \cdot s$ 计），才能让逐层异步 Prefetch 把这 $3\Psi$ 通信 100% 藏在计算背后？**

对单层参数量 $\Psi_l$（权重 BF16 占 $2\Psi_l$ 字节，单卡双向/环状有效互联带宽为 $W_{\text{link}}$，GPU 实测有效算力为 $C_{\text{gpu}}$）：
- **前向**：计算量 $2 \Psi_l B_{\text{local}}$ FLOPs，权重 `AllGather` 通信量 $2 \Psi_l \frac{N_d-1}{N_d} \approx 2\Psi_l$ Bytes；
- **反向**：计算量 $4 \Psi_l B_{\text{local}}$ FLOPs，通信包含权重 `AllGather`（$2\Psi_l$ Bytes）与梯度 `ReduceScatter`（BF16 为 $2\Psi_l$、若用 FP32 归约则为 $4\Psi_l$ Bytes）；
- 令通信耗时 $\le$ 计算耗时，层参数量 $\Psi_l$ 奇迹般**完全消去**！得到 Scaling Book 最核心的 FSDP 重叠不等式：

$$
B_{\text{local}} \ge \frac{2 \cdot r_{\text{comm/comp}} \cdot C_{\text{gpu}}}{W_{\text{link}}}
$$

其中 $r_{\text{comm/comp}}$ 为每层通信字节数与有效 FLOPs 系数比（在全双工单向链路上，纯 BF16 通信下全步总通信 $6\Psi_l$ 字节对 $6\Psi_l B_{\text{local}}$ FLOPs 得 $B_{\text{local}} \ge \frac{C_{\text{gpu}}}{W_{\text{link}}}$；若反向使用 FP32 梯度归约或考虑非完全双工/单方向瓶颈，系数抬升至 $1.5\times \sim 2\times$）。直接代入 **H100 SXM**（实测 $C_{\text{gpu}} \approx 500\text{ TFLOPS}$ BF16）算两笔硬账：
- **机内 NVLink 4.0（单向 $W_{\text{link}} = 450\text{ GB/s}$）**：$B_{\text{local}} \ge \frac{500\times 10^{12}}{450\times 10^9} \approx \mathbf{1{,}111\text{ Tokens/GPU}}$ —— 只要单卡塞进 1 条 2K 序列，机内 FSDP 通信瞬间被 100% 掩盖！
- **跨机单口 400G IB（有效 $W_{\text{link}} \approx 45\text{ GB/s}$）**：$B_{\text{local}} \ge \mathbf{11{,}111 \sim 22{,}222\text{ Tokens/GPU}}$ —— 若单卡 Micro-batch 放不下这么多 Token，跨机纯 ZeRO-3 必然暴露大片通信气泡！这也正是工业界 **HSDP（机内 FSDP2 + 机间 DDP）** 诞生的根本定量理由。

#### 统一视角三：`Stanford CS336` Assignment 2 与 `bojieli/ai-infra-book` 的重叠工程观

CS336 Assignment 2 要求亲手从零写出两块工业基石，直接戳穿了“以为开 DDP/ZeRO 只是包一层 API”的表象：
1. **Gradient Bucketing Overlap（梯度分桶异步重叠）**：在反向传播中，不能等整网算完才调一次 `AllReduce`（零重叠），也不能每个小 Parameter 算完就发一次小包 `AllReduce`（被延迟 $\alpha$ 拖死）。正确做法是按参数反向就绪顺序将多个梯度拼进固定大小桶（如 `25 MB`），每个桶最后一个参数触发 PyTorch `register_post_accumulate_grad_hook` 时立刻发起异步 `dist.all_reduce(bucket, async_op=True)`，让第 $l$ 层的通信与第 $l-1$ 层的反向 GEMM 严格并行（其底层 Autograd Hook 机制衔接 [pytorch-internals](/notes/00-foundations/pytorch-internals/)）。
2. **极简 ZeRO-1（`ShardedOptimizer`）**：不必改模型前反向任何一行代码，仅在自定义 `Optimizer` 内把全局 `params` 按参数字节均匀切分给各 Rank，每张卡的内部 `AdamW` 只持有自己那 $\frac{1}{N_d}$ 的 `param_groups` 与 FP32 $m,v$；每次 `step()` 更新完本地分片后，仅执行一次 `dist.broadcast`（或 `all_gather`）同步最新权重，即可立砍 75% 静态显存！

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `microsoft/DeepSpeed`（及 `deepspeedai/Megatron-DeepSpeed`）

- **核心模块路径**：
  - `deepspeed/runtime/zero/stage_1_and_2.py`：`DeepSpeedZeroOptimizer`（ZeRO-1/2 统一引擎）
  - `deepspeed/runtime/zero/stage3.py`：`DeepSpeedZeroOptimizer_Stage3`（ZeRO-3 全切分引擎）
  - `deepspeed/runtime/zero/partition_parameters.py`：`Init` 上下文管理器、`ZeroParamStatus` 枚举（`AVAILABLE` / `NOT_AVAILABLE` / `INFLIGHT`）
  - `deepspeed/runtime/zero/parameter_offload.py` & `partitioned_param_coordinator.py`：前反向 Hook 与确定性 Prefetch 协调器
- **关键数据结构与执行流**：
  1. **ZeRO-1/2 的 IPG Bucket 机制（`stage_1_and_2.py`）**：DeepSpeed 将参数按数据类型展平并切分为 `fp32_partitioned_groups_flat`（仅存本卡 $\frac{1}{N_d}$ 优化器分片）与 `bit16_groups`（全量前向权重）。反向传播中，Hook 将就绪梯度拷贝到定长 **IPG Buffer（`ipg_buffer`，即 ZeRO-R 的 Constant-Size Buffer $C_B$）**，满桶即触发 `reduce_ipg_grads()` 异步 `ReduceScatter`，并立刻清空非本卡负责的梯度显存（ZeRO-2 相比 ZeRO-1 省下的 $2\Psi(1-\frac{1}{N_d})$ 正在此处即时释放！）。
  2. **ZeRO-3 的参数状态机与 Step-0 轨迹录播（`partitioned_param_coordinator.py`）**：每个参数被挂载 `ds_status` 状态机与 `ds_tensor`（仅存 $\frac{1}{N_d}$ 分片）。由于 PyTorch 动态图在首次运行前不知道下一层要用到哪些权重，DeepSpeed 在 **Step 0 自动记录模块执行拓扑序列（Trace）**；从 **Step 1 开始**，`PartitionedParameterCoordinator.fetch_sub_module()` 根据录播序列提前向通信流投递 `all_gather_coalesced` 预取下一子模块参数（将状态置为 `INFLIGHT`），并在 `release_sub_module()` 算完即释放回 `NOT_AVAILABLE`，同时维护活跃显存上限防止过度 Prefetch 导致 OOM。
  3. **工程取舍**：DeepSpeed ZeRO-3 高度依赖给每个 `nn.Parameter` 注入自定义属性与猴子补丁（Monkey-Patch），对复杂自定义控制流或 `torch.compile` 兼容性不如原生张量切分，但它的 **ZeRO-Offload / ZeRO-Infinity（CPU RAM + NVMe 分级卸载）** 依然是超低预算单机跑巨型模型微调的王者。

#### 2. `pytorch/pytorch` 原生 FSDP2（`fully_shard` × `DTensor`）

- **核心模块路径**：
  - `torch/distributed/fsdp/_fully_shard/_fsdp_param.py`（`FSDPParam`：将单个参数封装为沿第 0 维切分的 `DTensor(Shard(0))`）
  - `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py`（`FSDPParamGroup`：`unshard()`、`post_forward()`、`pre_backward()`、`post_backward()` 生命周期）
  - `torch/distributed/fsdp/_fully_shard/_fsdp_state.py`（前反向 Hook 注册与显式 Prefetch 队列）
- **核心架构演进（为何彻底抛弃 FSDP1 `FlatParameter`）**：
  - FSDP1 把整个子模块所有权重拍扁成一整块 `FlatParameter`，导致单个权重无法独立冻结（LoRA 极痛苦）、无法混存不同 dtype（如 FP8 线性层 + BF16 LayerNorm）、且保存/加载 Checkpoint 时必须昂贵地重构映射。
  - **FSDP2 的 Per-Parameter `DTensor`**：每个参数保持独立张量身份，通信时由 `FSDPParamGroup` 临时按组调用 `foreach_all_gather` / `foreach_reduce_scatter` 合并进连续通信缓冲（兼得 `FlatParameter` 的高带宽大包效率与单参数的灵活性），并原生无缝对接 `torch.compile`、2D/3D `DeviceMesh`（轻松组合 **HSDP + TP**）以及 **DCP（Distributed Checkpoint）** 无重排秒级存盘。

---

### 4.3 核心论文精要与复现桥梁

#### 论文：ZeRO（Rajbhandari et al., SC 2020）
*《ZeRO: Memory Optimizations Toward Training Trillion Parameter Models》*

- **核心问题**：传统数据并行（DDP）将模型状态在 $N_d$ 张卡上冗余复制 $N_d$ 份，显存利用率极低；而单纯放大模型并行（TP/PP）会在跨机网络暴露高额通信或流水气泡。论文提出：**在不牺牲数据并行天然高扩展性的前提下，能否彻底消灭全部状态冗余与剩余动态内存碎片？**
- **核心机制与精确公式**：论文实际由 **ZeRO-DP（消除模型状态冗余）** 与 **ZeRO-R（消除剩余激活与临时碎片）** 两部分构成：
  - **ZeRO-DP 三阶段**：
    - **$P_{os}$（ZeRO-1）**：仅切分优化器状态 $12\Psi$，单卡静态显存降至 $4\Psi + \frac{12\Psi}{N_d}$（$N_d$ 足够大时逼近 **$4\times$** 显存削减），总通信量维持 **$2\Psi$**（与 DDP 零差异）；
    - **$P_{os+g}$（ZeRO-2）**：叠加切分梯度 $2\Psi$，静态显存降至 $2\Psi + \frac{14\Psi}{N_d}$（逼近 **$8\times$** 削减），总通信量依然为 **$2\Psi$**；
    - **$P_{os+g+p}$（ZeRO-3）**：全切分参数+梯度+优化器，静态显存实现与卡数 **$N_d\times$ 严格线性缩放** $\frac{16\Psi}{N_d}$，代价是总通信量增加 $50\%$ 至 **$3\Psi$**。
  - **ZeRO-R 三项常被忽略但极其关键的工程优化**：
    1. **$P_a$（Partitioned Activation Checkpointing）**：在开启 TP 时，把每层 Checkpoint 边界保存的输入激活也按 TP 卡数切分（后来演化为 Megatron Sequence Parallelism 的先声），算前再 `AllGather` 恢复；
    2. **$C_B$（Constant-Size Buffers）**：限制通信临时缓冲上限（如 `reduce_bucket_size`），避免大模型单次全量通信缓冲撑爆显存；
    3. **$M_D$（Memory Defragmentation）**：把长生命周期张量（Checkpoint 激活、梯度分片）与短生命周期临时张量隔离分配，大幅降低 CUDA Caching Allocator 碎片导致的假 OOM。
- **单卡 / 本地复现桥梁**：
  1. 在本节点 Lab 1 的单卡 120M–300M `MiniGPT` 上，对照公式 $16\Psi$（以及 `logits` $[b,s,V]$ FP32 隐形大头）把峰值显存核对到误差 $< 5\%$；
  2. 写一个 50 行纯 Python **ZeRO-1/2/3 显存与通信重叠模拟器**：输入模型参数量 $\Psi$、层数 $L$、$N_d$、$B_{\text{local}}$ 与互联带宽（NVLink $450\text{ GB/s}$ vs IB $45\text{ GB/s}$），自动绘制“通信暴露比例 vs $B_{\text{local}}$”曲线，亲眼验证 Scaling Book 的重叠拐点；
  3. 进一步在单机多进程 `gloo` 下实现 CS336 风格的 `ShardedOptimizer`（ZeRO-1）并与 [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) 的 TP/PP 组合，以及对比 [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) 中 MoE 的大权重分片压力。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | `jax-ml/scaling-book` (*How to Scale Your Model*) | FSDP / ZeRO-3 通信-计算全重叠临界点 $B_{\text{local}}$ 不等式与机内 NVLink vs 跨机 IB 拐点定量核算 | [Scaling Book: Training & FSDP](https://jax-ml.github.io/scaling-book/training/) |
| 开源书 | Hugging Face *The Ultra-Scale Playbook* | $16\Psi$ 静态账本、含 TP/SP 的激活精确公式 $sbhL(10+\frac{24}{t}+5\frac{as}{ht})$、Full vs Selective 重计算与 FSDP2 演进 | [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) |
| 公开课 / 开源书 | `Stanford CS336` (Assignment 2) · `bojieli/ai-infra-book` | DDP 梯度分桶异步重叠（`register_post_accumulate_grad_hook`）、手写 ZeRO-1 优化器分片与显存对账 | [Stanford CS336](https://stanford-cs336.github.io/spring2025/) · [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| 奠基论文 | **ZeRO** (Rajbhandari et al., SC 2020) | $P_{os}/P_{os+g}/P_{os+g+p}$ 精确 $4\times/8\times/N_d\times$ 显存与 $2\Psi \to 3\Psi$ 通信公式，以及 ZeRO-R ($P_a, C_B, M_D$) 碎片治理 | [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) |
| 标杆源码 | `microsoft/DeepSpeed` (`deepspeedai/Megatron-DeepSpeed`) | `stage_1_and_2.py` IPG 分桶释放、`stage3.py` `ZeroParamStatus` 状态机与 Step-0 轨迹录播确定性 Prefetch | [GitHub: deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed) (`deepspeed/runtime/zero/`) |
| 标杆源码 | `pytorch/pytorch` (FSDP2) | `DTensor` Per-Parameter `Shard(0)`、`FSDPParamGroup` 批合并通信与 `unshard/reshard` 生命周期 | [GitHub: pytorch/pytorch](https://github.com/pytorch/pytorch) (`torch/distributed/fsdp/_fully_shard/`) · [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) · [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) · [pytorch-internals](/notes/00-foundations/pytorch-internals/) |


## 5. 知识掌握清单
- [ ] `[L1]` 能脱口而出 BF16 混合精度 + AdamW 的 $16\Psi$（以及带 FP32 梯度缓冲的 $18\Psi$）每一项的精确字节构成
- [ ] `[L1]` 能解释为什么 BF16 混合精度并不减少静态显存，而省的是激活显存与 HBM 读写并解锁 Tensor Core 算力
- [ ] `[L1]` 能从尾数位 ULP 角度解释为何 BF16 无需 Loss Scaling 却依然离不开 FP32 Master Weights（防 Swamping）
- [ ] `[L2]` 能写出单层 Transformer 激活显存的定量组成 $sbh(10 + 24/t + 5as/ht)$，区分线性项、二次项与隐形大词表 Logits 峰值
- [ ] `[L2]` 理解 Gradient Accumulation、Full Checkpointing（+33% FLOPs）与 Selective Recomputation 的计算-显存权衡
- [ ] `[L2]` 能独立推导 ZeRO-1、ZeRO-2、ZeRO-3 的单卡静态显存公式及通信量为何是 $2\Psi / 2\Psi / 3\Psi$
- [ ] `[L2]` 理解 PyTorch FSDP2 `DTensor` 相比 FSDP1 `FlatParameter` 的架构优势及 ZeRO-R ($P_a, C_B, M_D$) 碎片治理
- [ ] `[L3]` 能推导 Scaling Book 的 FSDP/ZeRO-3 通信-计算重叠门槛 $B_{\text{local}} \ge C_{\text{gpu}} / W_{\text{link}}$，定量区分机内 NVLink 与跨机 IB 拐点
- [ ] `[L3]` 能解释为什么工业界常用 HSDP 或 `TP+PP+ZeRO-1`，而规避 `PP + ZeRO-3` 叠加与跨机盲开纯 ZeRO-3
- [ ] `[L3]` 熟练使用 `torch.cuda.memory._record_memory_history()`（Memory Snapshot）、`expandable_segments` 与 Chunked Cross-Entropy 根治线上 OOM

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现 $16\Psi$/$18\Psi$ 静态账本、三档重计算激活公式与 ZeRO-1/2/3 计算器，再运行 `python scripts/run-labs.py --node train-memory-zero`（`--mode bugs` 复现 14GB 误区与纯 BF16 权重卡死）。

### Kata 输入/输出验证契约

| 核心验收模块 | 输入契约 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| **静态显存账本（$16\Psi / 18\Psi$）** | 参数量 $\Psi$、数据类型、梯度缓冲选项 | 精确分拆权重、梯度、FP32 Master、AdamW $m,v$，戳穿“7B 只要 14GB”误区 |
| **三档激活显存计算器** | $(L, b, s, h, a, t)$ 与重计算模式（None / Selective / Full） | 准确反映二次 Attention 项随 $s^2$ 增长及三档削减比与 +33% FLOPs 代价 |
| **ZeRO-1/2/3 静态与通信计算器** | $\Psi$、DP 卡数 $N$、阶段号 | 精准输出静态公式与通信量（ZeRO-1/2 严格 $2\Psi$、ZeRO-3 为 $3\Psi$） |

### Lab 1：MiniGPT 训练显存精确对账实验（`./labs/lab1_memory_ledger.py`）
1. **实验步骤**：将第 3 节的 `MiniGPT` 扩展为同时统计 `alloc_after_model`、`alloc_after_fwd`、`alloc_after_bwd`、`alloc_after_step` 四个阶段的显存，并在 **纯 FP32**、**BF16 AMP**、**BF16 + 全量 Checkpointing**、**BF16 + 4× 梯度累积** 四个模式下各跑 5 步，同时记录 `torch.cuda.memory_reserved()`（缓存池预留）与 `allocated`（真实张量占用），导出理论值与实测值的误差核对表。
2. **预期量化验证**：
   - `alloc_after_step`（第 1 步后，因为 AdamW 的 $m, v$ 状态在第 1 次 `opt.step()` 才懒分配！）相比模型刚加载时应精确增长约 **$3\times$ 参数显存**（$+4\Psi$ 梯度 $+8\Psi$ 优化器状态），静态对账误差应 **$< 5\%$**；
   - 开启 Full Checkpointing 后，`Act+Tmp` 显存应骤降 **60%–80%**，同时单步耗时增加约 **25%–35%**；
   - `batch=1, accum=4` 的激活峰值应仅为 `batch=4, accum=1` 的约 **1/4**。
3. **常见踩坑点**：① **只在 Step 0 测峰值**：AdamW 优化器状态是在第 1 次 `opt.step()` 时延迟分配的，因此 Step 1 的峰值远高于 Step 0，必须至少跑 2~3 步！② **忽略 `logits` 词表投影大张量**：`[B, S, vocab]` 经 `CrossEntropyLoss` 转 FP32 时，$(4 \times 512 \times 32000 \times 4\text{ B} = 256\text{ MB})$ 会成为隐形大头，对账时务必把这一项单独算进去！

### Lab 2：导出 PyTorch Memory Snapshot 与选择性重计算验证（`./labs/lab2_memory_snapshot.py`）
1. **实验步骤**：调用 `torch.cuda.memory._record_memory_history(max_entries=100000)` 并在 3 步训练后导出 `snapshot.pickle`，拖入官方可视化页面 `pytorch.org/memory_viz` 观察锯齿状的“前向爬坡 → 反向释放 → 优化器状态台阶”；再修改 `TransformerBlock`，仅对 Attention 模块做 `checkpoint` 而保留 MLP，对比全量重计算与选择性重计算的显存/耗时折中。
2. **预期量化验证**：在 `seq_len = 2048` 且使用朴素 Attention（非 FlashAttention）时，仅重算 Attention 即可砍掉 **55%–70%** 的动态显存，而步时增幅不到 **12%**。
3. **常见踩坑点**：在 PyTorch 2.x 中 `nn.MultiheadAttention` 默认可能自动路由至 Flash/Memory-Efficient SDPA；若想观察传统 $O(s^2)$ Attention 激活爆炸与 Selective Recomputation 对比，请用 `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` 强制走标准数学路径做对照实验。

### 进阶挑战（Stretch Challenges）

- **`[S1]` 手写 CS336 级 `ShardedOptimizer`（极简 ZeRO-1）**：在单机 4 进程 `gloo` 下不改模型代码，实现只持有本地 $\frac{1}{N}$ 参数分片的自定义优化器，在 `step()` 末尾用 `dist.broadcast` 同步最新参数，验证与单卡 `AdamW` 参数更新 10 步完全一致且优化器状态占用降为 $1/4$。
- **`[S2]` 实现 Chunked Fused Cross-Entropy 削平 128K 词表尖峰**：把 `MiniGPT` 词表扩到 `128256`，分别用原生 `F.cross_entropy` 与自研沿序列分块（每块 256 Token）计算 Loss 与梯度的自定义 `autograd.Function` 跑单卡对比，实测峰值显存立降数 GB 且梯度精确对齐 `< 1e-5`。
- **`[S3]` 模拟 FSDP2 跨机通信暴露拐点**：基于 4.1 节 Scaling Book 不等式，写脚本绘制不同 $B_{\text{local}} \in [512, 32768]$ 下“机内 NVLink FSDP2”与“跨机 400G IB FSDP2”的通信暴露占比曲线，精确标出 HSDP 接管拐点。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 用 BF16 混合精度 + AdamW 训练一个 7B 模型（不开启 ZeRO），权重、梯度和优化器状态各自占多少 GB？为什么 BF16 已经和 FP32 有相同的动态范围了，却还必须存一份 FP32 Master Weights？**

<details><summary>参考思路与定量要点</summary>

- 参数量 $\Psi = 7 \times 10^9$（按 $1\text{ GB} = 10^9\text{ B}$ 估算）：
  - BF16 权重：$2\Psi \approx 14\text{ GB}$；
  - BF16 梯度：$2\Psi \approx 14\text{ GB}$（若保留 FP32 梯度累积缓冲则为 $28\text{ GB}$）；
  - AdamW 优化器状态：FP32 Master Weight ($28\text{ GB}$) + 一阶矩 $m$ ($28\text{ GB}$) + 二阶矩 $v$ ($28\text{ GB}$) = **$84\text{ GB}$**；
  - 静态显存总计 **$112\text{ GB}$**（若含 FP32 梯度则为 $126\text{ GB}$）。
- BF16 的 8 位指数使其不惧下溢（无需 FP16 的 Loss Scaling），但仅 7 位尾数导致相对精度只有 $\sim 2^{-7} \approx 0.78\%$。训练中每步权重更新量 $\eta \cdot g$ 通常比权重本身小 $10^3 \sim 10^4$ 倍，直接加减会被舍入吞没（Swamping）导致参数不更新；FP32（23 位尾数）Master Weights 负责无损累积微小更新，再同步截断至 BF16 权重。

</details>

2. **`[L1]` 为什么 ZeRO-1 和 ZeRO-2 的总通信量与标准 DDP 完全一样（都是 $2\Psi$），而 ZeRO-3 的通信量增加了 50%（变成 $3\Psi$）？多出来的 $1\Psi$ 精确发生在哪一步？**

<details><summary>参考思路与定量要点</summary>

- 标准 DDP 反向阶段对梯度执行一次 `AllReduce`，底层等价于 `ReduceScatter`（单卡通信 $\frac{N-1}{N}\Psi$）+ `AllGather`（单卡通信 $\frac{N-1}{N}\Psi$），合计 $2\frac{N-1}{N}\Psi \approx 2\Psi$。
- **ZeRO-1 / ZeRO-2** 并没有增加新通信，只是把 `AllReduce` 拆成两半并把优化器步插在中间：反向只做 `ReduceScatter`（$1\Psi$），各卡就地更新自己那 $\frac{1}{N}$ 的权重分片，更新完后再执行 `AllGather`（$1\Psi$）恢复完整权重供下次前向，总计仍是 $2\Psi$。
- **ZeRO-3 / FSDP** 连权重也只存 $\frac{1}{N}$ 分片：前向逐层必须 `AllGather` 参数（$1\Psi$）且算完即丢；反向求导时不得不**再 `AllGather` 一次参数**（$1\Psi$），随后 `ReduceScatter` 梯度（$1\Psi$），总计 $3\Psi$。多出来的 $1\Psi$ 就是**前向传播时收集参数分片的 `AllGather`**（也可理解为反向时为了避免常驻全量参数而多做了一次 `AllGather`）。

</details>

3. **`[L2]` 假设 8 卡训练一个 7B 模型开启 ZeRO-3（无 Offload），静态显存每卡只有 14 GB，为什么在单卡 24 GB 显存下开启大序列长度仍可能瞬间 OOM？**

<details><summary>参考思路与定量要点</summary>

- ZeRO-3 只切分了**静态显存**（参数、梯度、优化器），它**完全不切分单卡的动态激活值（Activations）**！每张数据并行卡仍需独立保存自己负责的 micro-batch 全部前向激活。
- 此外，ZeRO-3 在任意时刻仍需在显存中常驻当前正在计算层（以及正在 Prefetch 的下一层）的**全量未切分权重** + 通信临时缓冲区（Communication Bucket）+ 超大词表 FP32 Logits 瞬态张量 + CUDA Caching Allocator 内存碎片。
- 解决大序列 OOM 必须叠加 **Activation Checkpointing**、**FlashAttention**、**Chunked Fused Cross-Entropy**、减小 micro-batch 配合梯度累积，或者引入 **Tensor Parallelism + Sequence Parallelism / Context Parallelism** 切分激活。

</details>

4. **`[L2]` Megatron-LM v3 提出的 Selective Activation Recomputation（选择性激活重计算）为什么专挑 Attention / Softmax / Dropout 重算，却保留线性层（QKV / MLP GEMM）的激活？**

<details><summary>参考思路与定量要点</summary>

- 从计算量与激活体积的<strong>性价比（Memory Saved / Extra FLOPs）</strong>看：
  - 线性层 GEMM 贡献了 Transformer 超过 90% 的 FLOPs，但其输入激活体积仅与序列长度 $s$ 成线性关系（$O(bsh)$）；重算它们耗时极贵、省显存有限。
  - 核心 Attention（$QK^\top$、Softmax、Attention Dropout）的激活体积按序列长度平方增长（$O(bas^2)$，长序列下占总激活 60%–80%），但计算量在中等序列长度下占比很低。
- 因此仅丢弃并重算 Attention 相关激活，就能用不到 **10% 的额外算力开销** 换回 **70% 左右的激活显存下降**（而在 FlashAttention 普及后，这部分激活天然不再落入 HBM，与 Selective Recomputation 珠联璧合）。

</details>

5. **`[L2]` 同样是跑 ZeRO-3 / FSDP，什么时候适合在跨机 InfiniBand 上开全量 ZeRO-3，什么时候应该改用 HSDP（Hybrid Sharded Data Parallel）？**

<details><summary>参考思路与定量要点</summary>

- ZeRO-3 每步需要 $3\Psi$ 通信（且每次前向/反向逐层阻塞在 `AllGather` 上），对网络带宽极度敏感。
- 根据 Scaling Book 通信隐藏临界不等式 $B_{\text{local}} \ge C_{\text{gpu}} / W_{\text{link}}$：在 H100 + 跨机 400G IB（有效 $45\text{ GB/s}$）上，需要单卡本地吞吐 $B_{\text{local}} \ge 11\text{K}\text{–}22\text{K}$ Tokens 才能把跨机权重 `AllGather` 隐藏在矩阵乘背后；若单卡显存装不下这么大的 Micro-batch，跨机纯 ZeRO-3 必然暴露大片通信气泡、MFU 暴跌。
- **HSDP（2D Sharding）** 在**机内 8 卡 NVLink 域做 ZeRO-3 / FSDP**（吃满 $450\text{ GB/s}$ NVLink，单机 8 卡即可轻松装下 7B–32B 静态状态且仅需 $B_{\text{local}} \ge 1.1\text{K}$ 即可完美隐藏），而在**机间 IB 域只做标准 DDP**（仅需步末 1 次梯度 `AllReduce`，极易重叠）。

</details>

6. **`[L3]` PyTorch FSDP2（`fully_shard`）为什么彻底弃用了 FSDP1 的 `FlatParameter` 而全面改用 Per-Parameter `DTensor(Shard(0))`？它是如何做到既不丧失大包通信效率、又同时获得单参数灵活性的？**

<details><summary>参考思路与定量要点</summary>

- **FSDP1 `FlatParameter` 的四大痛点**：把整个模块几十个不同参数强行拼成一根 1D 扁平大张量，导致：① 无法对单个参数独立设 `requires_grad=False`（LoRA 与部分冻结极度别扭）；② 同组内无法混放不同 dtype（如 FP8 线性层 + BF16 LayerNorm）；③ 与 `torch.compile` 图追踪冲突频发；④ 分布式 Checkpoint 存盘与换卡数加载极其痛苦；
- **FSDP2 的双赢解法**：在逻辑模型语义上，每个权重都是独立的 `DTensor`（沿 dim-0 切分 `Shard(0)`），原生支持独立冻结、混合精度、无痛 `DCP` 存盘与 `torch.compile`；而在底层通信执行层，`FSDPParamGroup` 仍会在发起 `unshard()` / `post_backward()` 时用 `foreach_all_gather` / `foreach_reduce_scatter` 把同层一组参数临时打包进连续大通信缓冲区合并发射，**通信大包效率丝毫不输 `FlatParameter`**！

</details>

7. **`[Staff]` 线上排障与架构重构三连追问：团队在 32 张 80 GB H100（4 机 × 8 卡，机内 NVLink 450 GB/s，跨机单口 400G IB 有效 45 GB/s）上用纯 32 路 FSDP2 全参训练一个 32B 模型（152K 大词表，序列长 `s=8192`），当前遇到双重灾难：① `b=2` 直接在 Step 1 OOM；② 降到 `b=1` 虽能跑起来，实测 MFU 却只有惨淡的 21%。请按三步追问拆解根因并把 MFU 拉升至 48%+：**
   - **追问 A（精确核算 `b=2` 为何在 Step 1 炸卡）**：32B 模型 32 路 FSDP2 单卡静态显存仅 16 GB，怎么会在 80 GB H100 上 OOM？请精确点出 3 个被漏算的吃显存元凶并给字节数。
   - **追问 B（精确诊断 `b=1` 为何 MFU 暴跌到 21%）**：用 Scaling Book 临界不等式证明单卡 `b=1, s=8192` 在跨机 32 路 FSDP2 下为何通信彻底暴露。
   - **追问 C（端到端重构方案与预期显存/MFU 对账）**：给出不降词表、不减序列长前提下的完整 4 步改造组合拳（分布式拓扑 + 损失函数 + 重计算策略 + Allocator 配置），并核对改造后的单卡峰值显存与目标 MFU。

<details><summary>Staff 级三连参考架构要点</summary>

- **追问 A（Step 1 OOM 三大元凶精确算账）**：
  1. **152K 大词表 FP32 Cross-Entropy Logits**：`b=2, s=8192, V=152000` 经 FP32 前反向实体化瞬间吃掉 $2 \times 8192 \times 152000 \times 4\text{ B} \times 2 \approx \mathbf{19.9\text{ GB}}$！
  2. **未开 Selective/Full Checkpointing 的 64 层线性激活**：32B 模型 $L=64, h=5120$，即使开了 FlashAttention，线性层激活 $34 \cdot s b h L$ 在 `b=2, s=8192` 下高达 $34 \times 8192 \times 2 \times 5120 \times 64 \approx \mathbf{182\text{ GB}}$（仅 `b=1` 也要 91 GB，若不重计算单这一项就彻底击穿 80 GB）；
  3. **Step 1 AdamW 懒分配 + FSDP2 Prefetch 全量层缓冲 + Allocator 碎片**：16 GB 静态状态在 Step 1 才满载，叠加 2 层未切分权重缓冲（~2 GB）与未开 `expandable_segments` 的碎片（~6–10 GB）直接把卡打爆。
- **追问 B（`b=1` 跨机 FSDP2 21% MFU 根因）**：
  - `b=1, s=8192` 时 $B_{\text{local}} = 8,192\text{ Tokens/GPU}$；
  - 跨 4 机跑纯 32 路 FSDP2 时，每层前向 `AllGather` + 反向 `AllGather` + 反向 FP32 `ReduceScatter` 均需穿越 400G IB（$45\text{ GB/s}$），通信隐藏门槛高达 **$15,000\text{–}22,000\text{ Tokens/GPU}$**；$8,192$ 远低于门槛，超过一半时间耗在跨机 NCCL 同步等待上；叠加可能开启了 Full Checkpointing（再多花 33% 算力），有效 MFU 直接跌至 ~21%！
- **追问 C（拉升至 48%+ MFU 的四步组合拳）**：
  1. **拓扑改为 HSDP（`DeviceMesh(4, 8)`：机内 8 卡 FSDP2 + 机间 4 节点 DDP）**：32B 静态 $512\text{ GB}$ 在机内 8 卡分摊仅 **$64\text{ GB/卡}$**？（注意：64 GB 静态已偏紧！更优解是 **`TP=4 (或 8) + SP` 机内 + `DP=8 (或 4)` 配 `ZeRO-1/2`**，或在机内 8 卡用 **`TP=4 + SP` + 跨 4 机 `FSDP2(DP=8)` 配 `b=2` + 梯度累积**：
     - 若用 **`TP=8 + SP`（机内）+ `DP=4 + ZeRO-2`（跨 4 机 IB）**：静态权重+梯度/8 + 优化器/32 = $\frac{4 \times 32\text{B}}{8} + \frac{12 \times 32\text{B}}{32} = 16 + 12 = \mathbf{28\text{ GB/卡}}$！跨机只有步末 1 次异步 `ReduceScatter + AllGather`（$2\Psi$），经梯度累积 $k=4\text{–}8$ 彻底摊薄为 **< 2% 通信暴露**！
  2. **激活显存减压**：SP 自动把线性激活除以 8（从 182 GB 暴降至 **~22.8 GB**，直接**无需开 Full Checkpointing** 省回全部 33% 算力！）；
  3. **词表尖峰清零**：接入 **Liger-Kernel Fused Chunked Cross-Entropy**（或并行词表切分 `VocabParallelCrossEntropy`），把 19.9 GB Logits 尖峰压到 **< 1.0 GB**；
  4. **碎片与重叠护栏**：设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `opt.zero_grad(set_to_none=True)` + Megatron 反向 $dX$ 通信与 $dW$ GEMM 重叠。
  - **改造后对账**：单卡总峰值显存 `28 (Static) + 22.8 (SP Act) + 1.0 (Fused CE) + 4.0 (Temp) ≈ 55.8 GB <= 80 GB`，零重计算损失、机内满载 NVLink、跨机极低通信，实测 MFU 可稳稳拉升至 **48%–54%**！

</details>
