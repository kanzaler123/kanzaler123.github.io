---
id: roofline-arithmetic
title: Roofline 与推理算术
titleEn: Roofline & LLM Arithmetic
stage: 硬件建模层
stageEn: Hardware & Modeling
stageOrder: 1
order: 2
prereqs: [gpu-architecture]
crossPrereqs: [pytorch-profiler]
status: todo
deliverable: 画出本机 GPU Roofline 曲线，定位 VectorAdd/LayerNorm/GEMM/MatVec 瓶颈并算清拐点
---

# Roofline 与推理算术

> **定位**：拿到任何算子或模型部署配置，AI Infra 工程师的第一反应永远不是盲目改代码，而是先用纸笔算一笔账——它到底撞在了<strong>显存带宽斜坡（Memory-bound）</strong>还是<strong>算力屋顶（Compute-bound）</strong>上？Roofline 模型是贯穿算子融合、量化、Batching 与分布式并行的统一第一性框架。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：Roofline 就是给任何一段 GPU 代码做“体检”的尺子——先看它每搬 1 字节数据能做几次计算，一眼判断它到底是卡在“搬货慢（带宽墙）”还是“算得慢（算力顶）”。
- **生活类比**：一家快递打包站每小时最多搬进来 **3.35 吨原料（显存带宽）**，站里机器每小时最多能打 **989 个大包（算力屋顶）**。如果你每搬 1 公斤原料只顺手敲 1 下锤子（单用户 Decode），哪怕再买 10 倍快的打包机也毫无用处，因为传送带根本供不上货；只有把 300 个客户的包裹**攒成一批共享同一批模具（增大 Batch）**，才终于让打包机满速转起来。
- **15 行零依赖可跑玩具**（亲手算出 H100 拐点与 Batch 从 1 到 512 的屋顶爬坡）：

```python
PEAK_TFLOPS, HBM_BW_TBS = 989.0, 3.35   # H100 BF16 规格
RIDGE = PEAK_TFLOPS / HBM_BW_TBS        # 硬件拐点 ~= 295.2 FLOPs/Byte

def roofline_gemm(M, N=4096, K=4096, elem_bytes=2):
    flops = 2 * M * N * K
    moved = (M * K + K * N + M * N) * elem_bytes
    ai = flops / moved
    tflops = min(PEAK_TFLOPS, HBM_BW_TBS * ai)
    regime = "搬货墙(Memory)" if ai < RIDGE else "算力顶(Compute)"
    return ai, tflops, regime

for B in (1, 16, 128, 512):
    ai, tf, reg = roofline_gemm(B)
    print(f"Batch={B:>3} | AI={ai:6.1f} F/B | 理论极限={tf:6.1f} TFLOPS | {reg}")
```

- **进入本节前记住这 3 个词**：
  1. **算术强度（AI）**：`计算量 ÷ 搬运字节数`，衡量“搬一趟货干了多少活”；
  2. **硬件拐点（Ridge Point）**：算力峰值 ÷ 带宽峰值，跨过这条线才算真正用满 GPU；
  3. **Memory-bound vs Compute-bound**：前者靠量化/融合/凑 Batch 治，后者靠更高算力/更低精度治，绝不能治错病。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

新手做 GPU 优化最常踩的坑是**治错病**：对着一个 `LayerNorm` 或 Batch=1 的 LLM Decode 拼命调 Tensor Core / FP8 算力，耗时纹丝不动；或者对着已经 Compute-bound 的大尺寸 Prefill GEMM 纠结减少少量激活访存，收益几乎为零。根本原因在于没有量化<strong>计算量（FLOPs）</strong>与<strong>片外显存搬运量（Bytes）</strong>的比值。

GPU 执行任何算子的耗时下界由“算完需要的时间”和“搬完需要的时间”中的**较大者**决定：

$$
T_{\text{lower}} = \max\!\left(\frac{\text{FLOPs}}{\pi_{\text{peak}}},\;\frac{\text{Bytes}}{\beta_{\text{HBM}}}\right)
$$

在 H100 上，BF16 峰值算力 $\pi_{\text{peak}} = 989\;\text{TFLOPS}$ 与显存带宽 $\beta_{\text{HBM}} = 3.35\;\text{TB/s}$ 的比值高达 **295 FLOPs/Byte**；这意味着在**理想化 Roofline 模型**下，只要你的算子每搬运 1 字节片外数据所做的浮点运算少于 295 次，算力单元就必然处于饥饿状态。

> **严谨边界提醒（理想模型 ≠ 全部现实瓶颈）**：将算子划分为 Memory-bound 与 Compute-bound 是**理想一阶性能上界判断**，假设数据均从 HBM 流入且零调度开销。真实 GPU 执行中还存在第三类常见瓶颈——**Latency / Overhead-bound**（小张量高频 Kernel Launch 发射开销、CPU 同步等待、未填满 SM 的 Wave Quantization、Warp 分支分化，或热数据完全命中 L2 Cache 而短暂突破 HBM 斜坡）。因此必须结合 `§2` 的经验屋顶折扣与 `nsys/ncu` 实测共同定位。

```mermaid
flowchart LR
    Op["Target Kernel / Model Layer"] --> Calc["Compute Arithmetic Intensity: AI = FLOPs / Bytes"]
    Calc --> Cmp{"Compare AI vs Hardware Ridge Point AI*"}
    Cmp -->|"AI < AI* (Slope: Memory-bound)"| Mem["Bottleneck: HBM Bandwidth"]
    Cmp -->|"AI >= AI* (Roof: Compute-bound)"| Comp["Bottleneck: Tensor Core FLOPS"]
    Mem --> M1["Increase Data Reuse: Kernel Fusion / Tiling / Higher Batch"]
    Mem --> M2["Shrink Bytes Read: Weight & KV Quantization (INT8 / FP8 / INT4)"]
    Comp --> C1["Higher Peak Compute: Tensor Core / Low-Precision FP8 / FP4"]
    Comp --> C2["Algorithmic Reduction: Sparse / MoE / FlashAttention Tiling"]
```

## 2. 核心原理深挖

### 2.1 Roofline 方程与硬件拐点（Ridge Point）

定义任意算子的<strong>算术强度（Arithmetic Intensity, AI）</strong>为片外 HBM 读写每字节所对应的浮点运算次数：

$$
\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}\quad(\text{FLOPs/Byte})
$$

则该算子在目标 GPU 上能达到的理论性能上限（屋顶线方程）为：

$$
\text{Perf}_{\max}(\text{AI}) = \min\!\big(\pi_{\text{peak}},\;\beta_{\text{HBM}} \times \text{AI}\big)
$$

当斜坡与水平屋顶相交时，得到决定硬件性格的唯一核心参数——**硬件拐点（Ridge Point / Ops:Byte Ratio）**：

$$
\text{AI}^* = \frac{\pi_{\text{peak}}}{\beta_{\text{HBM}}}
$$

| GPU 型号 | 计算精度 | 峰值算力 $\pi_{\text{peak}}$ | 显存带宽 $\beta_{\text{HBM}}$ | 硬件拐点 $\text{AI}^*$ (FLOPs/Byte) |
| :--- | :---: | :---: | :---: | :---: |
| **RTX 4090** | BF16 (FP32 累加) | 165.2 TFLOPS | 1.008 TB/s | **164** |
| **A100 SXM4 80GB** | BF16 / FP16 | 312 TFLOPS | 2.039 TB/s | **153** |
| **H100 SXM5 80GB** | BF16 / FP16 | 989 TFLOPS | 3.350 TB/s | **295** |
| **H100 SXM5 80GB** | FP8 (稠密) | 1,979 TFLOPS | 3.350 TB/s | **591** |

**洞察**：从 A100 到 H100，BF16 算力涨了 3.17×，HBM 带宽只涨了 1.64×，导致硬件拐点从 **153 飙升到 295**（FP8 下更达 **591**）。越新的 GPU 越“偏科算力”，Memory-bound 问题在推理侧变得空前尖锐。

### 2.2 矩阵乘法（GEMM）vs 向量-矩阵乘（MatVec）精确推导

Transformer 95% 以上的计算发生在形如 $Y = X W$ 的线性层，其中激活 $X \in \mathbb{R}^{M \times K}$、权重 $W \in \mathbb{R}^{K \times N}$、输出 $Y \in \mathbb{R}^{M \times N}$。设每个元素占 $b$ 字节（BF16/FP16 下 $b=2$，FP8/INT8 下 $b=1$，INT4 下 $b=0.5$）：

- **浮点运算量**：输出矩阵共 $MN$ 个元素，每个元素由长度为 $K$ 的内积（$K$ 次乘 + $K$ 次加）得到：

  $$
  \text{FLOPs} = 2MNK
  $$

- **理论最小片外访存量**（假设片上缓存复用理想，只读 $X, W$ 一次、写 $Y$ 一次）：

  $$
  \text{Bytes}_{\min} = (MK + KN + MN)\cdot b
  $$

- **算术强度解析式**：

  $$
  \text{AI}_{\text{GEMM}} = \frac{2MNK}{(MK + KN + MN)\cdot b} = \frac{2}{b \cdot \left(\frac{1}{N} + \frac{1}{M} + \frac{1}{K}\right)}
  $$

将这个简洁公式代入 LLM 推理的三种典型场景（设模型隐藏维 $K = N = 4096$，BF16 $b=2$）：

1. **单请求 Decode（MatVec，$M = 1$）**：

   $$
   \text{AI} = \frac{2}{2 \cdot \left(\frac{1}{4096} + 1 + \frac{1}{4096}\right)} \approx \mathbf{1.0\;\text{FLOP/Byte}} \ll \text{AI}^*
   $$

   读完 33.5 MB 权重矩阵只算了 1 个 Token！算力利用率不到 $1/295 \approx 0.34\%$。
2. **批量 Decode（小 Batch，$M = B \ll K, N$）**：忽略 $1/K$ 和 $1/N$，得到 LLM 推理最著名的黄金近似式：

   $$
   \text{AI}_{\text{decode}}(B) \approx \frac{2B}{b}
   $$

   - BF16 ($b=2$)：$\text{AI} \approx B$。要打满 A100/H100 算力，Batch Size $B$ 必须分别达到 **~153 / ~295**！
   - INT4 权重量化（W4A16，读权重占 $b_w = 0.5$ 字节）：$\text{AI} \approx 4B$，仅需 1/4 的 Batch Size 就能爬上屋顶，且低 Batch 延迟直接提速近 4×！
3. **长文本 Prefill（大 GEMM，$M = N = K = 4096$）**：

   $$
   \text{AI} = \frac{2}{2 \cdot (3 / 4096)} = \frac{4096}{3} \approx \mathbf{1365\;\text{FLOPs/Byte}} \gg \text{AI}^*
   $$

   稳稳站在算力屋顶上，完美吃满 Tensor Core。

### 2.3 常见算子算术强度与 Transformer $2P$ / $6P$ 速算法

逐元素和归约算子没有任何二次复用，天然落在最左侧的极度 Memory-bound 区域：
- **Vector Add**（$z = x + y$，BF16）：每元素 1 FLOP，读 2 写 1 共 6 字节 $\Rightarrow \text{AI} = 1/6 \approx \mathbf{0.17\;\text{FLOP/Byte}}$。
- **Fused Softmax / RMSNorm**（BF16）：每元素约 5 FLOPs，融合后读 1 写 1 共 4 字节 $\Rightarrow \text{AI} \approx \mathbf{1.25\;\text{FLOPs/Byte}}$（若未融合拆成 5 个算子，访存暴涨 4×，AI 跌至 ~0.3）。

**整网 Transformer 算力速算（模型参数量 $P$，不含词表 Embedding）**：
- **推理 Forward（每 Token）**：每个线性层参数参与 1 次乘法 + 1 次加法（2 FLOPs），因此前向线性计算总量严格等于：

  $$
  \text{FLOPs}_{\text{fwd/token}} \approx 2P
  $$

  若序列长度为 $S$，因果 Self-Attention（$QK^T$ 与 $PV$，下三角占一半）额外贡献 $2 L S d_{\text{model}}$ FLOPs/token（即整个长度为 $S$ 的 Prefill 额外增加 $2 L S^2 d_{\text{model}}$ FLOPs）。当 $S \ll 6 d_{\text{model}}$ 时线性层占绝对主导。
- **训练单步（Forward + Backward，每 Token）**：反向传播需要算对激活的梯度 $\nabla_X$（$2P$）和对权重的梯度 $\nabla_W$（$2P$），总计 **$2P + 4P = 6P$**（若开启全层 Activation Checkpointing 重算前向，则增至 **$8P$**）。

## 3. 工程实战与最小可运行代码

下面的 `roofline_bench.py` 在你的单卡上实测 `VectorAdd`、`LayerNorm`、`Softmax` 以及不同 $M$（1 到 4096）下的 BF16 GEMM，自动标定本机 Roofline 拐点并生成高清对数坐标 Roofline 图 `roofline.png`。

```python
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

def bench_ms(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

def main():
    assert torch.cuda.is_available()
    dev = torch.device("cuda")
    dtype, b = torch.bfloat16, 2

    # 1. 标定本机实测显存带宽与 BF16 算力上限
    buf_a = torch.empty(128 * 1024 * 1024, dtype=torch.float32, device=dev)
    buf_b = torch.empty_like(buf_a)
    peak_bw = (2 * buf_a.numel() * 4 / 1e9) / (bench_ms(lambda: buf_b.copy_(buf_a)) / 1e3)  # GB/s

    gA = torch.randn(8192, 8192, dtype=dtype, device=dev)
    gB = torch.randn(8192, 8192, dtype=dtype, device=dev)
    peak_tflops = (2.0 * 8192**3 / 1e12) / (bench_ms(lambda: gA @ gB) / 1e3)
    ridge_ai = (peak_tflops * 1e12) / (peak_bw * 1e9)  # FLOPs/Byte
    print(f"标定上限 -> 实测带宽: {peak_bw:.1f} GB/s | BF16 算力: {peak_tflops:.1f} TFLOPS | 拐点 AI*: {ridge_ai:.1f} FLOPs/B\n")

    records = []
    # 2. Memory-bound 算子实测 (shape: 4096 x 8192 -> 64 MiB BF16)
    R, C = 4096, 8192
    x = torch.randn(R, C, dtype=dtype, device=dev)
    y = torch.randn(R, C, dtype=dtype, device=dev)
    w = torch.ones(C, dtype=dtype, device=dev)

    ops = [
        ("VectorAdd", lambda: x + y, R * C * 1.0, 3 * R * C * b),
        ("Softmax", lambda: F.softmax(x, dim=-1), R * C * 5.0, 2 * R * C * b),
        ("LayerNorm", lambda: F.layer_norm(x, (C,), w), R * C * 7.0, 2 * R * C * b),
    ]
    for name, fn, flops, nbytes in ops:
        ms = bench_ms(fn)
        ai = flops / nbytes
        tflops = (flops / 1e12) / (ms / 1e3)
        bw = (nbytes / 1e9) / (ms / 1e3)
        records.append((name, ai, tflops, ms, bw))

    # 3. 扫 GEMM M 维度：从 MatVec (M=1) 爬坡到 Compute-bound (M=4096)
    K, N = 4096, 4096
    W = torch.randn(K, N, dtype=dtype, device=dev)
    for M in [1, 8, 32, 64, 128, 256, 1024, 4096]:
        X = torch.randn(M, K, dtype=dtype, device=dev)
        ms = bench_ms(lambda: X @ W)
        flops = 2.0 * M * N * K
        nbytes = (M * K + K * N + M * N) * b
        ai = flops / nbytes
        tflops = (flops / 1e12) / (ms / 1e3)
        bw = (nbytes / 1e9) / (ms / 1e3)
        records.append((f"GEMM M={M}", ai, tflops, ms, bw))

    print(f"{'Operator':<14} | {'AI (F/B)':>9} | {'Time(ms)':>8} | {'TFLOPS':>8} | {'Eff BW(GB/s)':>12}")
    print("-" * 64)
    for name, ai, tflops, ms, bw in records:
        print(f"{name:<14} | {ai:9.2f} | {ms:8.4f} | {tflops:8.2f} | {bw:12.1f}")

    # 4. 绘制双对数 Roofline 曲线
    ai_grid = np.logspace(-1, 3.5, 400)
    roof = np.minimum(peak_tflops, (peak_bw / 1e3) * ai_grid)
    plt.figure(figsize=(9, 5.5))
    plt.loglog(ai_grid, roof, "k-", lw=2.2, label=f"Empirical Roofline (AI*={ridge_ai:.0f})")
    plt.axvline(ridge_ai, ls="--", color="gray", alpha=0.7)
    for name, ai, tflops, _, _ in records:
        plt.scatter(ai, tflops, s=55)
        plt.annotate(name, (ai, tflops), textcoords="offset points", xytext=(5, 4), fontsize=8)
    plt.xlabel("Arithmetic Intensity (FLOPs / Byte)")
    plt.ylabel("Performance (TFLOPS)")
    plt.title(f"Single-GPU Roofline ({torch.cuda.get_device_name(0)})")
    plt.grid(True, which="both", ls=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("roofline.png", dpi=150)
    print("\n已保存 Roofline 图表至 ./roofline.png")

if __name__ == "__main__":
    main()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

新手同时阅读 `jax-ml/scaling-book`、`bojieli/ai-infra-book`、`Stanford CS336` 与 `romitjain/awesome-llm-systems` 汇总的资料时，最容易被五花八门的符号（$N$ vs $P$、$D$ vs $S$、Attention 到底算 $2 L d s^2$ 还是 $4 L d s^2$）绕晕。下面用**一套统一符号体系**将三大定量圣经彻底打通：设模型非词表参数量为 $N$（同前文 $P$）、层数 $L$、隐藏维 $d$、序列长度 $s$、批大小 $B$、单元素字节数 $b$（BF16 为 2，FP8 为 1，W4 为 0.5）。

1. **临界批大小与三维 Roofline（`jax-ml/scaling-book` Part 1 & Part 7）**：
   - **片外访存临界批大小（Critical Batch Size）**：在 BF16 Decode 线性层 $(B, d)\times(d, F)$ 中，计算量为 $2 B d F$，权重读入量为 $2 d F$（当 $B \ll d, F$ 时激活读写可忽略），因此算术强度直接化简为 $\text{AI}_{\text{BF16}} \approx B$！令 $\text{AI} = \text{AI}^*$ 即得核心结论：

     $$
     B_{\text{crit}} = \frac{b_w}{2} \cdot \frac{\pi_{\text{peak}}}{\beta_{\text{HBM}}}
     $$

     在 BF16（$b_w = 2$）下，$B_{\text{crit}}$ 数值上等于硬件拐点——A100 约 **153**、TPU v5e/v5p 约 **240**、H100 SXM5 约 **295** 个 Token！这也是 `scaling-book` 强调“单卡 BF16 Decode 不凑够 ~240–300 个并发 Token，硬件永远在吃土”的数学根源。
   - **扩展至通信 Roofline（Compute vs Communication）**：`scaling-book` 将单卡 Roofline 原样推广到多卡并行。任一分布式阶段耗时下界由**三维极大值**决定：

     $$
     T_{\text{step}} \ge \max\!\left(\frac{\text{FLOPs}}{\pi_{\text{peak}}},\;\frac{\text{Bytes}_{\text{HBM}}}{\beta_{\text{HBM}}},\;\frac{\text{Bytes}_{\text{comm}}}{\beta_{\text{link}}}\right)
     $$

     当计算与通信重叠时，隐藏通信的充要条件是**通信算术强度** $\frac{\text{FLOPs}}{\text{Bytes}_{\text{comm}}} \ge \frac{\pi_{\text{peak}}}{\beta_{\text{link}}}$（H100 NVLink 单向 450 GB/s 下约 **2,200 FLOPs/B**；跨机 InfiniBand 50 GB/s 下高达 **~20,000 FLOPs/B**），这直接定死了 Tensor Parallel 为何止步于单机 8 卡 NVLink 域内。

2. **Transformer 线性层 vs 注意力精确账本与因子对齐（`bojieli/ai-infra-book` × `CS336` Lecture 2）**：
   - **线性层总计算量**：对 $D$ 个 Token 的数据集或序列，前向线性计算严格为 **$2 N D$**（反向 $4 N D$，全训 $6 N D$）。特别注意现代 LLaMA/Qwen 采用 **SwiGLU 三矩阵 FFN**（`gate_proj` + `up_proj` + `down_proj`，参数量 $3 d d_{\text{ff}}$ 而非传统 GPT-2 的 $2 d d_{\text{ff}}$），按总参数量 $N$ 计入 $2ND$ 依然严丝合缝。
   - **Attention 的 $4 L d s^2$ vs $2 L d s^2$ 系数对账**：单层完整 $Q K^T$（$2 d s^2$）加 $P V$（$2 d s^2$）合计 **$4 L d s^2$** FLOPs（不含因果掩码跳过上三角的写法，也是 Megatron/部分论文汇报 MFU 时的常见口径）；若扣除因果下三角掩码（FlashAttention 物理跳算上三角），真实有效浮点运算量精确减半为 **$2 L d s^2$**。由此推导出**注意力超越线性层成为主导的临界序列长度**：

     $$
     2 L d s^2 = 2 N s \approx 2 (12 L d^2) s \implies s_{\text{crossover}} \approx 12 d
     $$

     对 $d = 4096$ 的 7B–8B 模型，直到 $s \approx 49\text{K}$ 以后 Attention 才真正反超线性层成为算力主力；但在 $s \le 8\text{K}$ 时，线性层仍占 85%+ FLOPs。

3. **全算子谱系算术强度统一对照表（`romitjain/awesome-llm-systems` × `Stanford CS336` × Kipply）**：

| 算子类别 | 典型代表 | FLOPs（单步/单行） | 最小 HBM Bytes（BF16, $b=2$） | 算术强度 $\text{AI}$ (FLOPs/B) | 物理区域与首选优化杠杆 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **逐元素算子** | `Add / SiLU / RoPE` | $1\text{–}3$ / elem | $4\text{–}6$ B / elem | **0.17–0.75** | 极度 Memory-bound $\Rightarrow$ Kernel Fusion |
| **归约归一化** | `RMSNorm / Softmax` | $5\text{–}7$ / elem | $4$ B / elem（融合后） | **1.25–1.75** | Memory-bound $\Rightarrow$ 单 Pass 融合（消 4× 往返） |
| **Decode 线性层** | $B=1$ MatVec | $2 K N$ | $2 K N$（权重主导） | **~1.0** | 极度 Memory-bound $\Rightarrow$ Batching / W4A16 量化 |
| **Decode Attention** | GQA（组比 $g = n_q/n_{\text{kv}}$） | $4 g S d_h$ | $4 S d_h$（读历史 K,V） | **$g$**（MHA=1，GQA=4–8） | Memory-bound $\Rightarrow$ GQA / MLA / FP8 KV |
| **Prefill GEMM** | $(B S, d)\times(d, F)$ | $2 B S d F$ | $2(B S d + d F + B S F)$ | **500–2,000+** | Compute-bound $\Rightarrow$ Tensor Core / FP8 / 算法稀疏 |
| **FlashAttention** | 片上分块 $B_r \times B_c$ | $2 S^2 d$（因果） | $O(S d + S^2 d / M_{\text{SRAM}})$ | **$\propto B_r, d$（可达 200+）** | 经 IO-Aware Tiling 从斜坡跃迁至 Compute-bound |

> **关键洞见**：留意表格第 4 行！在 Decode Attention 中，读取同一个 KV Head 的历史向量会被同组的 $g = n_q / n_{\text{kv}}$ 个 Query Head 同时复用，因此 GQA 不仅省显存，还把 Decode Attention 的算术强度直接拉高了 $g$ 倍（而 DeepSeek MLA 吸收后 $g$ 等效于全部 128 个头，直接把 Decode Attention 推向屋顶附近）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

量化建模不能停留在草稿纸上，必须与开源课程代码和真机分析工具对齐口径。下面拆解三个核心实践入口的内部计算逻辑与工程取舍：

1. **Stanford CS336 资源核算与 MFU vs HFU 口径（`stanford-cs336/lectures` Lecture 2 & `assignment1/2`）**：
   - 在代码实测中必须严格区分 **MFU（Model FLOPs Utilization）** 与 **HFU（Hardware FLOPs Utilization）**：

     $$
     \text{MFU} = \frac{\text{理论最小模型 FLOPs} / T_{\text{step}}}{\pi_{\text{peak}}},\qquad \text{HFU} = \frac{\text{实际执行 FLOPs（含重算/Padding）} / T_{\text{step}}}{\pi_{\text{peak}}}
     $$

   - 工程取舍：开启 Activation Checkpointing 会把训练步计算量从 $6ND$ 推到 $8ND$，导致 HFU 看似高达 60% 而 MFU 只有 45%；评估系统真实吞吐只能以 **MFU**（或推理侧 **Tokens/s/GPU**）为准绳，绝不能用包含无效重算或 Padding 的 HFU 自欺欺人。
2. **`jax-ml/scaling-book` 与 `bojieli/ai-infra-book` 的解析式延迟估算器**：
   - 两本书都将整网单步预测抽象为“**逐算子累加而非全局平均**”：绝不能把整网总 FLOPs 除以整网总 Bytes 得到一个“平均 AI”就判断整网是 Compute-bound！因为总延迟是 $\sum_i \max(T_{\text{math}, i}, T_{\text{mem}, i})$，而非 $\max(\sum_i T_{\text{math}, i}, \sum_i T_{\text{mem}, i})$（由凸函数不等式，前者严格大于等于后者）。
   - 真实工程折扣因子：由于 Tile Quantization（矩阵维度未整除 $128\times 128$ Tensor Core 瓦片）、Wave Quantization（CTA 数量不是 SM 数的整数倍）以及 Epilogue 写回开销，生产估算器通常对 $\pi_{\text{peak}}$ 取 **75%–85%** 折扣、对 $\beta_{\text{HBM}}$ 取 **80%–88%** 折扣作为“经验屋顶（Empirical Roof）”。
3. **实证校核工具链（PyTorch `FlopCounterMode` + Nsight Compute Roofline）**：
   - 在 PyTorch 中可用 `torch.utils.flop_counter.FlopCounterMode` 自动按 aten 算子级统计前向/反向精确 GEMM 与 Attention FLOPs；再配合 `ncu --set roofline python roofline_bench.py` 读取硬件实际发生的全链路 DRAM 字节（包含 L2 Miss 写放大与非合并额外 Sector 流量），将**算法理论 AI**与**硬件实测 AI**同时打在同一张图上——两者之间的水平距离直接暴露了 L2 缓存复用率或非合并访存的浪费比例。

### 4.3 核心论文精要与复现桥梁

**Roofline**（Samuel Williams, Andrew Waterman, David Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, **CACM 2009**）

- **解决的核心痛点**：传统峰值算力基准（如 LINPACK）只报告理想算力上限，让工程师在多核处理器与众核加速器上无法判断程序慢是因为“没吃满计算流水线”、“没吃满内存带宽”，还是“算子本身局部性太差”。
- **核心数学模型与“多层天花板（Ceilings）”机制**：
  - 外层包络线由操作强度（Operational Intensity，$\text{OI} = \text{FLOPs}/\text{DRAM Bytes}$）决定，性能上限 $\text{Perf}(\text{OI}) = \min(\pi,\; \beta \times \text{OI})$，交点即硬件拐点 $\text{OI}^* = \pi / \beta$。
  - **原论文最容易被二手博客遗漏的精华——分层天花板（Performance Ceilings）**：真实硬件并不是只有一条外屋顶，而是由若干条**水平算力天花板**（例如“未启用 Tensor Core 的 FP32 CUDA Core 屋顶” → “BF16 Tensor Core 屋顶” → “FP8 Tensor Core 屋顶”）和若干条**斜向带宽天花板**（例如“非合并跨步访存斜坡” → “普通标量合并访存斜坡” → “128-bit 向量化 + 预取满载斜坡”）共同切割出的优化路线图。
  - **核心工程洞察**：任何实测工作点都落在某两层天花板夹成的区域内——如果它在外屋顶正下方很远处，应**垂直破壁**（消除非合并访存、开启 Tensor Core/FMA、消除 Launch 气泡）；一旦顶到外斜坡，单靠微调指令已物理无解，必须**向右平移**（靠 Tiling、Kernel Fusion、增大 Batch 或权重量化提高 $\text{OI}$）。
- **单卡本地复现桥梁**：
  - 直接扩展本节点第 3 节 `roofline_bench.py`，在同一张双对数图上额外画出**两条水平屋顶**（FP32 标量 GEMM 屋顶 vs BF16 Tensor Core 屋顶）和**两条斜向带宽线**（跨步列规约斜坡 vs 连续拷贝满载斜坡），把 `VectorAdd`、`Softmax`、`LayerNorm`、`GEMM (M=1..4096)` 全部打点上去，即可 1:1 复现 Williams et al. (2009) 的多层天花板诊断图！

**跨阶段衔接**：本节的算术强度和临界批大小模型直接承接 [gpu-architecture](/notes/03-ai-infra-basics/gpu-architecture/) 的硬件参数；向后直接驱动 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/)（Prefill 与 Decode 两阶段瓶颈分离）、[triton-kernels](/notes/03-ai-infra-basics/triton-kernels/)（借算子融合向右拉高 $\text{AI}$），并作为阶段 5 [infra-sys-design](/notes/05-capstone-and-internship/infra-sys-design/) 容量规划与 GPU 选型面试题的底层计算引擎。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | `jax-ml/scaling-book` | 硬件拐点 $B_{\text{crit}}$、BF16 Decode $\text{AI}\approx B$ 与通信 Roofline 三维模型 | [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book) |
| 开源书 | `bojieli/ai-infra-book` | 线性层 $2ND$ vs 注意力 $4Lds^2/2Lds^2$ 系数对账、逐层延迟累加与 HBM 字节账本 | [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| 公开课 | Stanford CS336 (Lectures 2 & 5) | 资源核算、SwiGLU 参数统计、MFU vs HFU 口径辨析与算子谱系 AI | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) · [中文笔记](https://github.com/QihongRuan/stanford-cs336-notes) |
| 知识库与博文 | `romitjain/awesome-llm-systems` & Kipply | 常见 LLM 算子算术强度全景谱系与推理带宽临界点精讲 | [romitjain/awesome-llm-systems](https://github.com/romitjain/awesome-llm-systems) · [Kipply](https://kipp.ly/transformer-inference-arithmetic/) |
| 经典论文 | Williams et al. (CACM 2009) | *Roofline* 原论文：$\text{OI}^* = \pi/\beta$、分层算力/带宽天花板与垂直/右移优化策略 | `papers/README.md` (`roofline-arithmetic`) |

## 5. 知识掌握清单
- [ ] 牢记算术强度 $\text{AI} = \text{FLOPs}/\text{Bytes}$ 与硬件拐点 $\text{AI}^* = \pi_{\text{peak}}/\beta_{\text{HBM}}$ 的定义及物理单位
- [ ] 能不查表估算出 RTX 4090 / A100 / H100 在 BF16 与 FP8 下的 $\text{AI}^*$ 数量级
- [ ] 能独立推导出 $(M, K)\times(K, N)$ GEMM 的算术强度公式，以及小 Batch 近似 $\text{AI} \approx 2B/b$
- [ ] 理解为什么 $M=1$ 的 MatVec 算术强度约等于 1 FLOP/Byte，而 $M$ 增至 64 时耗时几乎不变
- [ ] 掌握 Transformer 推理单 Token 近似 $2P$ FLOPs、训练单 Token 近似 $6P$ FLOPs 的推导及 Attention 项修正
- [ ] 能根据算子落在 Roofline 图上的位置（斜坡上、屋顶上、或远低于屋顶线）精准诊断瓶颈与对应优化手段

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 完成 Roofline 拐点与瓶颈分类器，再运行 `python scripts/run-labs.py --node roofline-arithmetic`（`--mode bugs` 复现稀疏标称误诊与 Decode 治错病）。

### Lab 1：绘制本机实测 Roofline 并验证 MatVec 到 GEMM 的“免费吞吐区间”
1. 将第 3 节脚本保存为 `./labs/roofline_bench.py` 运行，观察输出表格和 `roofline.png`。
2. 重点对比 `GEMM M=1`、`M=8`、`M=32`、`M=64` 的 `Time(ms)` 与 `TFLOPS` 列。
3. **预期测量现象**：
   - 当 $M$ 从 1 增至 32~64 时，单次 GEMM 耗时几乎停留在 **0.03–0.05 ms 平台**（因为读权重 $W$ 的 32 MiB 远大于读激活 $X$），而实测 TFLOPS 暴涨 **30×–60×**！
   - 当 $M$ 跨过本机拐点 $\text{AI}^*$（约 150–250）后，耗时开始随 $M$ 线性增长，TFLOPS 紧贴水平屋顶。
4. **常见坑点**：$M=1$ 时权重仅 32 MiB，在 RTX 4090（72 MiB L2）或 H100（50 MiB L2）上会被 **L2 Cache 缓存命中**！为了测到真实 HBM 访存，请在进阶版里把 $W$ 扩大到 `(8192, 16384)`（256 MiB）或循环切分多个不同权重矩阵打破 L2 缓存。

### Lab 2：定量验证权重量化（FP16 vs INT8/FP8）对临界 Batch 的左移效应
1. 在 `./labs/roofline_quant_sim.py` 中，分别测算或用公式画出同一张 GPU 上 **BF16（$b=2$）**、**W8A16（$b_w=1$）** 与 **W4A16（$b_w=0.5$）** 线性层在 $B \in [1, 512]$ 下的理论延时与吞吐曲线。
2. 标出各自达到算力屋顶的临界 Batch Size $B^*$，并解释为什么当 $B > B^*$ 后，W4A16 反而可能因反量化指令开销而慢于原生 FP8/BF16。

## 7. 过关自检题（含折叠参考要点）

1. **在 BF16 下计算 $(M, 4096) \times (4096, 4096)$ 矩阵乘，为什么当 $M$ 从 1 增加到 64 时，总耗时几乎不变，而吞吐却暴涨几十倍？**

<details><summary>参考思路与定量要点</summary>

当 $M \le 64$ 时，权重 $W$ 占 $4096 \times 4096 \times 2 = 32\;\text{MiB}$，而激活 $X$ 和输出 $Y$ 合起来仅占 $2 \times 64 \times 4096 \times 2 = 1\;\text{MiB}$（不到总访存量的 3%）。

因为算术强度 $\text{AI} \approx M \le 64 \ll \text{AI}^*$（A100 为 153，4090 为 164），整个区间完全处于 **Memory-bound 斜坡**，耗时几乎只由“把 32 MiB 权重读进片上”决定，几乎不随 $M$ 变化；但有效计算量 $2MNK$ 随 $M$ 线性增长了 64 倍，于是吞吐直接暴涨 ~64 倍。这正是推理引擎拼命做 Continuous Batching 凑大 Decode Batch 的物理第一性原理！

</details>

2. **假设某个手写算子经过实测，落在 Roofline 斜坡**下方很远处<strong>（算术强度 2 FLOPs/Byte，但实测显存带宽只达到硬件峰值的 15%），可能是什么原因？</strong>

<details><summary>参考思路与定量要点</summary>

Roofline 曲线给出的是**理论上限**，工作点掉在斜坡下方很远说明**连瓶颈资源（HBM 带宽）本身都没吃满**。四大典型根因：
1. **未合并访存（Uncoalesced Access）**：跨步或随机索引导致 Cache Line 有效字节利用率跌至 1/8~1/32；
2. **CPU Launch-bound**：张量太小，单个 Kernel 执行仅需 2–3 µs，而 CPU 派发延迟高达 15–20 µs，大量时间花在空泡等待（需 CUDA Graph 或 Fusion）；
3. **Wave Quantization / 未打满 SM**：启动的 Thread Block 总数远小于 GPU 的 SM 数量（如只启动 16 个 Block 跑在 128 个 SM 上，87% 的 SM 闲置）；
4. **低 Occupancy + 缺乏 ILP**：在途访存字节数远低于 Little's Law 要求，无法隐藏 500 周期 HBM 延迟。

</details>

3. **算子融合（Kernel Fusion）和权重量化（W4A16）在 Roofline 图上分别把工作点往哪个方向移动？**

<details><summary>参考思路与定量要点</summary>

两者都将工作点**水平向右上方移动（增大算术强度 $\text{AI}$，沿斜坡向上爬升获得更高实测 TFLOPS）**，但机制互补：
- **Kernel Fusion**（如把 Softmax 的 5 步融合为 1 步）：计算量 FLOPs 不变，把中间结果的 HBM 读写全部留在片上 SRAM/寄存器，大幅降低分母 $\text{Bytes}$；
- **W4A16 权重量化**：计算量 FLOPs 不变（反量化后仍用 FP16 Tensor Core 算），权重从 2 Byte 压到 0.5 Byte 使分母 $\text{Bytes}$ 缩小近 4×，临界 Batch $B^*$ 从 $\text{AI}^*$ 骤降到 $\text{AI}^*/4$。（注意：若是 **W8A8 FP8 量化**，则同时减小分母 Bytes 2× **且把屋顶 $\pi_{\text{peak}}$ 抬高 2×**，对 Prefill 和 Decode 双重加速！）

</details>

4. **请手算：一个 7B 参数的稠密 Transformer 在 A100（有效算力 200 TFLOPS，有效带宽 1.6 TB/s）上，BF16 精度下：(a) Prefill 2048 个 Token 至少需要多少毫秒？(b) Batch=1 时 Decode 生成 1 个 Token 至少需要多少毫秒（忽略少量 KV）？**

<details><summary>参考思路与定量要点</summary>

- **(a) Prefill 2048 Tokens（Compute-bound）**：
  - 线性层计算量 $\approx 2 P S = 2 \times 7\times 10^9 \times 2048 \approx 28.67\;\text{TFLOPs}$；
  - 因果 Attention 额外计算量（取 $L=32, d=4096$）：$2 L S^2 d = 2 \times 32 \times 2048^2 \times 4096 \approx 1.10\;\text{TFLOPs}$；
  - 总计 $\approx 29.8\;\text{TFLOPs}$，耗时下界 $T_{\text{prefill}} \ge \frac{29.8}{200} \approx \mathbf{149\;\text{ms}}$。
- **(b) Batch=1 Decode（Memory-bound）**：
  - 每步必须读完整套 BF16 权重：$7\times 10^9 \times 2\;\text{B} = 14\;\text{GB}$；
  - 耗时下界 $T_{\text{decode}} \ge \frac{14\;\text{GB}}{1600\;\text{GB/s}} = \mathbf{8.75\;\text{ms}}$（理论极限速度 $\approx 114\;\text{tokens/s}$）。

</details>
