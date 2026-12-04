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

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1**：“把整张 Transformer 的总 FLOPs 除以总 HBM Bytes，算出一个全局平均 AI > 300，就认定整网是 Compute-bound。” | **严重违反凸函数不等式！** 真实总耗时是逐算子累加 $\sum_i \max(T_{\text{math},i}, T_{\text{mem},i})$，而不是 $\max(\sum T_{\text{math},i}, \sum T_{\text{mem},i})$！哪怕大 GEMM 算力吃满，夹在中间的 100 多个未融合 RMSNorm / RoPE / Softmax / Residual 仍可能吃掉整网 30%–45% 的墙钟耗时。 | 误判瓶颈，放着极度 Memory-bound 的 Norm/Attention 不融合，对着已达 90% 的 GEMM 徒劳调参。 |
| **误区 2**：“W4A16 权重量化把权重缩小 4 倍，所以在任何 Batch Size 下都一定比 BF16 或 FP8 更快。” | W4A16 仅缩小了读取字节（在斜坡上把低 Batch 延迟砍到 1/4，把临界批大小左移至 $B_{\text{crit}}/4$）；但一旦并发批大小跨过 $B^*$ 进入 Compute-bound 屋顶，W4A16 仍要反量化成 FP16 走 BF16/FP16 算力顶，**既附带反量化指令开销，又吃不到 FP8 翻倍的 Tensor Core 屋顶**！ | 高并发批量推理或长 Prefill 盲目上 W4A16，实测吞吐反而比原生 FP8（W8A8）慢 **1.8×–2.3×**！ |
| **误区 3**：“训练日志里 HFU 达到 62%，说明我的训练集群效率很高、已经接近硬件极限。” | **绝不能把 HFU（Hardware FLOPs Utilization）当 MFU（Model FLOPs Utilization）！** 开启全层 Activation Checkpointing 会凭空多算 33% 前向重算（$6P \to 8P$），未做 Sequence Packing 的 Padding 也在空烧 Tensor Core；HFU 62% 对应的有效 MFU 可能只有惨淡的 **38%**！ | 对外汇报虚高利用率掩盖了严重的 Padding 浪费与冗余重算，白白多烧数百万美元训练卡时。 |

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

---

### 2.4 全过程定量推演（Worked Numerical Walkthrough：Llama-3-8B 在 H100 上三种精度的完整 Roofline 爬坡与临界翻转）

设部署目标为 **Llama-3-8B**（非词表参数 $P = 7.0\text{B}$，$L=32, d=4096$），硬件为 **1×H100 SXM5**（经验有效屋顶取理论 85%：$\pi_{\text{BF16}} = 840\text{ TFLOPS}$，$\pi_{\text{FP8}} = 1,680\text{ TFLOPS}$，$\beta_{\text{HBM}} = 2.85\text{ TB/s}$），忽略少量短序列 KV 读取，完整手算 **BF16 (W16A16)**、**W4A16 (Marlin)** 与 **FP8 (W8A8)** 三种精度在不同有效 Batch $B$ 下的单步耗时与吞吐：

1. **经验硬件拐点与临界 Batch Size $B_{\text{crit}}$**：
   - **BF16（$b_w=2$）**：$\text{AI}^*_{\text{BF16}} = 840 / 2.85 = \mathbf{294.7\text{ F/B}} \implies B_{\text{crit}} \approx \mathbf{295}$；
   - **W4A16（$b_w=0.5$，仍走 BF16 屋顶 840 TF）**：$\text{AI}_{\text{W4}} \approx 4B = 294.7 \implies B_{\text{crit}} \approx \mathbf{74}$（左移 **4×**！）；
   - **FP8（$b_w=1$，屋顶翻倍至 1,680 TF）**：$\text{AI}^*_{\text{FP8}} = 1680 / 2.85 = \mathbf{589.5\text{ F/B}}$，且 $\text{AI}_{\text{FP8}} \approx 2B \implies B_{\text{crit}} \approx \mathbf{295}$！
2. **多档 Batch 单步耗时（`ms`）与整卡吞吐（`tok/s`）精确对账表**：

| 有效批大小 $B$ | BF16 单步耗时 / 吞吐 (`14 GB` 权重) | W4A16 单步耗时 / 吞吐 (`3.5 GB` 权重) | FP8 W8A8 单步耗时 / 吞吐 (`7 GB` 权重) | 当前最优精度胜者 |
| :---: | :---: | :---: | :---: | :--- |
| **$B = 1$** (极速单流) | `4.91 ms` / `204 tok/s` (Mem) | **`1.23 ms` / `814 tok/s` (Mem)** | `2.46 ms` / `407 tok/s` (Mem) | **W4A16 完胜**（快 BF16 `4×`、快 FP8 `2×`！） |
| **$B = 32$** (中小并发) | `4.91 ms` / `6,517 tok/s` (Mem) | **`1.23 ms` / `26,016 tok/s` (Mem)** | `2.46 ms` / `13,008 tok/s` (Mem) | **W4A16 完胜**（仍未触顶，单流延迟最稳） |
| **$B = 128$** (中高并发) | `4.91 ms` / `26,069 tok/s` (Mem) | `2.13 ms` / `60,000 tok/s` (**已撞 840TF 顶!**) | `2.46 ms` / `52,032 tok/s` (Mem) | **W4A16 略胜，但已逼近与 FP8 交叉点！** |
| **$B = 200$** (高并发临界) | `4.91 ms` / `40,733 tok/s` (Mem) | `3.33 ms` / `60,000 tok/s` (Compute 锁顶) | **`2.46 ms` / `81,301 tok/s` (Mem 爬坡中)** | **FP8 正式反超 W4A16！**（交叉点精确在 $B = 148$！） |
| **$B = 512$ / Prefill** | `8.53 ms` / `60,000 tok/s` (Compute) | `8.53 ms` / `60,000 tok/s` (+反量化略慢) | **`4.27 ms` / `120,000 tok/s` (Compute)** | **FP8 绝对碾压**（吞吐为 W4A16/BF16 的 **2.0×**！） |

> **W4A16 vs FP8 精确交叉点公式**：令 W4A16 算力上限耗时 $\frac{2PB}{\pi_{\text{BF16}}}$ 等于 FP8 带宽下限耗时 $\frac{P \cdot 1}{\beta_{\text{HBM}}}$，即得：
> $$B_{\text{cross}}(\text{W4A16 vs FP8}) = \frac{\pi_{\text{BF16}}}{2 \cdot \beta_{\text{HBM}}} = \frac{1}{2} \text{AI}^*_{\text{BF16}} \approx \mathbf{148}$$
> 只要你的线上有效 Decode Batch（或 Chunked Prefill 混合 Token 数）超过 `148`，**FP8 W8A8 全面反杀 W4A16**！这就是为什么 H100 大集群生产部署几乎清一色选 FP8，而单卡低并发/本地工作站偏爱 W4A16！

---

### 2.5 Roofline 诊断决策树与多层优化天花板矩阵

```mermaid
flowchart TD
    Start["拿到慢算子或慢模型部署配置"] --> M1["实测 FLOPs、有效 HBM Bytes 与硬件 AI*"]
    M1 --> Pos{"工作点落在 Roofline 图的哪个区域？"}
    Pos -->|"远低于屋顶线与斜坡（垂直落后 > 40%）"| Vert["先垂直破壁（还没碰到物理墙！）"]
    Vert --> V1["排查 4 大隐形杀手：CPU Launch 气泡 (CUDA Graph) / 非合并访存 / SM 尾波闲置 / Register Spill"]
    Pos -->|"紧贴左侧斜坡（Memory-bound, AI < AI*）"| Right["向右上方平移（增大 AI = FLOPs / Bytes）"]
    Right --> R1["算子层：Kernel Fusion 消中间 HBM 读写 / SRAM Tiling"]
    Right --> R2["系统层：Continuous Batching 凑大 B / Speculative Decoding 自构造 Batch"]
    Right --> R3["压缩层：W4A16 权重量化 / GQA & MLA & FP8 KV 缩减读取字节"]
    Pos -->|"紧贴水平屋顶（Compute-bound, AI >= AI*）"| Up["抬高屋顶或砍算法 FLOPs"]
    Up --> U1["硬件/精度：升级 FP8 / FP4 Tensor Core（屋顶直接 2x-4x！）"]
    Up --> U2["算法层：MoE 稀疏激活 / Prefix Cache 零重算 / 因果上三角跳过"]
```

---

### 2.6 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：对着 Memory-bound 的低并发 Decode 服务盲目从 A100 升级 H100 并切 FP8 算力（却忘把权重转为 FP8），单流延迟几乎零提升

- **① 事故现象与真实日志**：
  某团队低并发（$B=2$）70B 客服助手觉得响应慢，斥巨资把推理机从 2×A100 换成 2×H100（标称算力飙升 3.17×！），却依然加载 BF16 权重。上线一测 TPOT 仅从 `35 ms` 降到 `21 ms`（1.6×），远不如预期 3×+：
  ```text
  [DIAGNOSIS] 70B BF16 on 2xH100 (B=2): AI = 2.0 FLOPs/Byte << AI*(295)!
  [UTILIZATION] Tensor Core SOL = 0.7%, HBM3 BW SOL = 86.2% (100% MEMORY-BOUND!)
  ```
- **② 底层根因链**：$B=2$ 的 Decode 算术强度仅 `2 FLOPs/B`，完全贴死在 HBM 斜坡最底端，H100 涨的 3.17× 算力压根用不上，收益 100% 来自 HBM3 带宽比 HBM2e 涨的 `3.35 / 2.04 = 1.64×`！
- **③ 生产修复与防回归 CI 门禁**：对低并发延迟敏感业务，真正高 ROI 的手段是 **减少每步读取字节**（启用 **W4A16 Marlin** 或 **FP8 权重量化**直接把读权重耗时再砍半/砍至 1/4）+ **EAGLE-3 投机解码**（把单请求 $M=1$ 扩成 $M=\gamma+1$ 免费白嫖斜坡算力）；在任何硬件选型评审前强制提交一页 Roofline 定量测算表！

#### 事故 2：把含全层重算与 Padding 的 HFU 报成 MFU，掩盖了 45% 的训练集群算力黑洞

- **① 事故现象与真实日志**：
  某 64 卡 H100 预训练任务用 `FlopCounterMode` 统计每步实际执行的 FLOPs 除以 `step_time` 报出“集群利用率 58%”。三个月后复核有效训练 Tokens 吞吐，发现每卡实际吞吐比同尺寸公开基线慢了整整 40%！
  ```text
  [AUDIT] Reported HFU = 58.0% (counted 8ND w/ full recompute + 32% right-padding wasted tokens!)
  [TRUE MFU] 6 * N * D_valid / (step_time * 989 TF) = 58.0% * (6/8) * 0.68 = 29.6% MFU!!
  ```
- **② 底层根因链**：把包含重算（$8/6 = 1.33\times$）和空白 `<pad>` Token（32% 废算）的硬件执行量当成了模型有效贡献，制造了虚假繁荣。
- **③ 生产修复与防回归 CI 门禁**：训练监控强制按公式 $\text{MFU} = \frac{(6 P + 6 L S_{\text{valid}} d) \cdot D_{\text{valid}}}{T_{\text{step}} \cdot N_{\text{gpu}} \cdot \pi_{\text{peak}}}$ 仅对**非 Padding 真实 Token**统计有效 MFU；开启 Sequence Packing 消灭 32% Padding 浪费，并把全层重算改为选择性重算（Selective Checkpointing），真实 MFU 从 29.6% 一举拉升至 **51.4%**！

#### 事故 3：对 $M=1..64$ 的小权重矩阵测 Roofline 落入 L2 Cache，错把临界 Batch 算偏 3 倍

- **① 事故现象与真实日志**：
  工程师用 `(4096, 4096)` BF16 权重（仅 `32 MiB`）在 RTX 4090（72 MiB L2）上跑 `M=1..64` GEMM，测得 `M=1` 有效带宽 `2,950 GB/s`，反推出临界 Batch $B_{\text{crit}} \approx 52$，导致线上配低 `max_num_seqs=48` 严重欠载！
- **② 底层根因链**：32 MiB 权重全程驻留在 L2 里没回 HBM，把 L2 带宽错当成 HBM 带宽算小了硬件拐点 $\text{AI}^* = \pi/\beta$。
- **③ 生产修复**：测真实大模型的 Roofline 斜坡必须把模拟权重扩大到 `>= 256 MiB`（或循环遍历 8 个不同权重矩阵轮流相乘打穿 L2），才能还原真实 7B–70B 模型逐层流式读 HBM 的物理行为。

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

#### 预期单卡 Roofline 实测参考表（RTX 4090 / A100 / H100 量级）

| Operator | 理论 AI (`FLOPs/B`) | 物理瓶颈区 | RTX 4090 预期 TFLOPS / 带宽 | H100 SXM5 预期 TFLOPS / 带宽 |
| :--- | :---: | :---: | :---: | :---: |
| **`VectorAdd` (64 MiB)** | `0.17` | Memory-bound | `0.14 TF` / `~840 GB/s` | `0.48 TF` / `~2,850 GB/s` |
| **`Softmax` (Fused)** | `1.25` | Memory-bound | `1.00 TF` / `~800 GB/s` | `3.30 TF` / `~2,650 GB/s` |
| **`GEMM M=1` (击穿 L2 后)** | `1.00` | Memory-bound | `0.85 TF` / `~850 GB/s` | `2.80 TF` / `~2,800 GB/s` |
| **`GEMM M=64`** | `62.1` | 斜坡爬坡（吞吐涨 ~60×） | `52 TF` / `~830 GB/s` | `175 TF` / `~2,810 GB/s` |
| **`GEMM M=1024 / 4096`** | `683 / 1365` | **Compute-bound 屋顶** | **`145–155 TF`** | **`820–880 TF`** |

#### Roofline 性能建模 8 项核对清单
- [ ] 做任何算子/模型优化前，是否先手算了理论 FLOPs、最小 HBM Bytes 与 $\text{AI}$ vs $\text{AI}^*$？
- [ ] 多算子整网估算是否采用逐层累加 $\sum_i \max(T_{\text{math},i}, T_{\text{mem},i})$ 而非错误的全局平均 AI？
- [ ] 是否明确区分了 **MFU（有效模型算力利用率）** 与包含重算/Padding 的 **HFU**？
- [ ] 在做低精度选型（BF16 vs W4A16 vs FP8）时，是否算清了并发批大小 $B$ 相对交叉点 $B_{\text{cross}} = \text{AI}^*_{\text{BF16}}/2$ 的位置？
- [ ] 长上下文估算是否计入了因果 Attention 项 $2 L S^2 d$ 并检验是否跨越临界长度 $s_{\text{crossover}} \approx 12 d$？
- [ ] 多卡扩展评估是否纳入了第三维 **通信 Roofline**（NVLink ~2,200 FLOPs/B vs IB ~20,000 FLOPs/B）？
- [ ] 真机打点测试是否对小矩阵做了 L2 Cache 冲刷，防止测出高于 HBM 上限的假带宽？
- [ ] 当实测点远低于 Roofline 外包络线时，是否优先排查非合并访存、CPU Launch 气泡、Wave Quantization 与 Register Spilling？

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
- [ ] **[L1]** 牢记算术强度 $\text{AI} = \text{FLOPs}/\text{Bytes}$ 与硬件拐点 $\text{AI}^* = \pi_{\text{peak}}/\beta_{\text{HBM}}$ 的定义及物理单位
- [ ] **[L1]** 能不查表估算出 RTX 4090 / A100 / H100 在 BF16 与 FP8 下的 $\text{AI}^*$ 数量级与临界批大小 $B_{\text{crit}}$
- [ ] **[L1]** 能独立推导出 $(M, K)\times(K, N)$ GEMM 的算术强度公式，以及小 Batch 近似 $\text{AI} \approx 2B/b_w$
- [ ] **[L2]** 理解为什么 $M=1$ 的 MatVec 算术强度约等于 1 FLOP/Byte，而 $M$ 增至 64 时耗时几乎不变、吞吐暴涨 60×
- [ ] **[L2]** 能精确推导 **W4A16 vs FP8 (W8A8)** 的并发吞吐交叉点 $B_{\text{cross}} \approx \text{AI}^*_{\text{BF16}}/2$（H100 约 148）
- [ ] **[L2]** 掌握 Transformer 推理单 Token 近似 $2P$ FLOPs、训练单 Token 近似 $6P$ FLOPs 的推导，以及 Attention $2 L S^2 d$ 临界长度 $s \approx 12d$
- [ ] **[L2]** 清晰辨析 **MFU vs HFU** 口径差异，绝不被全层重算和 Padding 制造的高 HFU 迷惑
- [ ] **[L3]** 能运用三维 Roofline（算力 / HBM 带宽 / NVLink & IB 通信带宽）界定 TP/PP/DP 的物理通信掩盖边界
- [ ] **[L3]** 掌握 Williams et al. (2009) 的多层天花板诊断法，能针对“远低于斜坡/屋顶”与“贴近斜坡/屋顶”开出精确优化处方
- [ ] **[L3]** 能在单卡实测绘制经验 Roofline 图并配合 PyTorch `FlopCounterMode` + `ncu --set roofline` 完成公式与硬件计数器对账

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

### Stretch Challenges（性能建模进阶挑战）
1. **Challenge 1 · 复现 Williams et al. (2009) 多层天花板 Roofline 图**：扩展 `roofline_bench.py`，在同一双对数坐标系中同时绘制 FP32 标量屋顶 vs BF16 Tensor Core 屋顶，以及跨步访存斜坡 vs 合并满载斜坡，把 10 个算子实测点标注在对应天花板夹层中。
2. **Challenge 2 · 编写逐层 LLM 延迟与 MFU 预测器**：读取任意 HuggingFace `config.json`（支持 GQA/SwiGLU/MoE），逐算子累加 $\sum_i \max(T_{\text{math},i}, T_{\text{mem},i})$ 预测 Prefill TTFT 与 Decode TPOT，并与单卡实测误差对账（目标误差 `< 15%`）。
3. **Challenge 3 · 通信 Roofline 多卡 TP 拐点仿真器**：基于 $T = \max(\text{FLOPs}/\pi, \text{Bytes}_{\text{HBM}}/\beta_{\text{HBM}}, \text{Bytes}_{\text{comm}}/\beta_{\text{link}})$，计算 Llama-3-70B 在 `TP=2, 4, 8, 16`（机内 NVLink vs 跨机 IB）下隐藏 TP AllReduce 通信所需的最小 Batch Size $B_{\text{comm}}^*$。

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

5. **【L2 · 架构交叉点】在 H100 SXM5（BF16 有效 840 TF、FP8 有效 1,680 TF、HBM 有效 2.85 TB/s）上部署 8B 模型，为什么当并发批大小 $B = 32$ 时 W4A16 比 FP8 快 2×，但当 $B = 256$ 时 FP8 反而比 W4A16 快 1.7×？请推导出精确交叉批大小 $B_{\text{cross}}$。**

<details><summary>参考思路与精确推导</summary>

- **低批 $B=32$（两者都在斜坡）**：耗时完全由权重读取字节决定，W4A16 权重（$0.5P$）只有 FP8（$1.0P$）的一半，因此 W4A16 快整整 **2×**！
- **高批 $B=256$（W4A16 已撞 BF16 算力顶，FP8 仍在向 2× 屋顶爬坡）**：W4A16 反量化后走 BF16 Tensor Core，在 $B = \text{AI}^*_{\text{BF16}}/4 \approx 74$ 时就撞死在 `840 TF` 天花板上；而 FP8 屋顶高达 `1,680 TF`，带宽墙允许它一路免费吃到 $B \approx 295$！
- **精确交叉点**：令 W4A16 屋顶耗时 $\frac{2PB}{\pi_{\text{BF16}}}$ 等于 FP8 斜坡耗时 $\frac{P}{\beta_{\text{HBM}}}$，解得 $B_{\text{cross}} = \frac{\pi_{\text{BF16}}}{2\beta_{\text{HBM}}} = \frac{840}{2 \times 2.85} \approx \mathbf{147.4}$！故 $B > 148$ 后 FP8 全面胜出。

</details>

6. **【L2/L3 · 通信 Roofline 与 GQA 算术强度】为什么 GQA（$n_q = 32, n_{\text{kv}} = 8$）除了把 KV Cache 显存压小 4 倍外，还能把 Decode Attention 算子的算术强度直接拉高 4 倍？如果进一步在 8×H100 上启用 TP=8，隐藏单层 AllReduce 通信需要多大 Batch？**

<details><summary>参考思路与定量推导</summary>

- **GQA 拉高 Decode Attention 算术强度**：每从 HBM 读取 1 组历史 KV 向量（$2 S d_h \cdot 2\text{B} = 4 S d_h$ 字节），片上同时复用于同组的 $g = n_q / n_{\text{kv}} = 4$ 个 Query 头做 $QK^T$ 和 $PV$ 乘加（共 $4 g S d_h$ FLOPs），因此 $\text{AI}_{\text{attn}} = \frac{4 g S d_h}{4 S d_h} = \mathbf{g = 4\;\text{FLOPs/Byte}}$（是 MHA 的 4 倍，而 DeepSeek MLA 矩阵吸收后等效 $g=128$）！
- **TP=8 通信 Roofline 估算**：在 H100 NVLink（单向有效 ~400 GB/s，BF16 有效 840 TF）上，通信拐点 $\approx 840 / 0.4 = 2,100\text{ FLOPs/B}$。单个 MLP 层（$h=8192, d_{\text{ff}}=28672$）在 TP=8 下单卡算力 $6 B h d_{\text{ff}} / 8$，Ring AllReduce 通信量 $\approx 2 \cdot \frac{7}{8} \cdot 2 B h = 3.5 B h$ 字节，通信 AI $= \frac{6 d_{\text{ff}}}{8 \times 3.5} \approx \mathbf{6,144\text{ FLOPs/B}} > 2,100$（注意 $B$ 分子分母消去！只要矩阵维度够宽，大模型的 TP=8 通信在机内 NVLink 上天然容易掩盖；但一旦跨到 50 GB/s 的 InfiniBand，拐点飙至 `16,800 FLOPs/B`，6,144 < 16,800 立刻变成通信瓶颈！）。

</details>

7. **【L3 · Staff 级 3 轮连环压测追问】公司计划用 H100 集群同时支撑两类内部大模型服务：业务 A 是面向 IDE 用户的实时代码补全（单请求低延迟 TPOT < 15 ms，中低并发），业务 B 是离线批量合同审阅（高吞吐 32K 长输入，能接受 100 ms TPOT）。面试官连续三轮发难：**
   - **Turn 1**：只用 Roofline 模型做第一性推演，你会分别给业务 A 和业务 B 选择什么量化格式（BF16 / W4A16 / FP8）和批调度策略？
   - **Turn 2**：上线后监控发现业务 B 在 32K 上下文下 Attention 占比远高于团队按 $2P$ 估算的值，且 Prefill 吞吐比公式低了 35%——用本节的精确公式找出你遗漏的两项物理开销。
   - **Turn 3**：如果明年硬件换代到 Blackwell B200（FP4 算力 9,000 TFLOPS、HBM3e 带宽 8 TB/s），硬件拐点 $\text{AI}^*$ 会变成多少？这对整个 LLM 推理架构（Batching、Speculative Decoding、MoE、PD 分离）意味着什么根本性冲击？

<details><summary>参考思路与 Staff 级三轮连环应答框架</summary>

- **Turn 1（Roofline 驱动的异构部署策略）**：
  - **业务 A（低延迟实时补全，低并发 $B < 64$）**：深陷左侧 Memory-bound 斜坡，首选 **W4A16（Marlin）或 FP4 + EAGLE-3 投机解码 + CUDA Graph**——先将权重读取字节压至 1/4 直接斩断单步带宽下界，再用投机解码把 $B=1$ 扩成 $M=\gamma+1$ 免费吃满斜坡算力；
  - **业务 B（32K 高吞吐离线审阅，$B \cdot S \gg 1000$）**：稳居右侧 Compute-bound 屋顶，**严禁使用 W4A16**（会撞 BF16 低屋顶反慢 2×！），必须选 **原生 FP8 (W8A8) + FP8 KV Cache + 大 Batch Continuous Batching / Chunked Prefill**，直接吃满翻倍的 FP8 Tensor Core 屋顶！
- **Turn 2（32K 长上下文漏算的两大开销）**：
  - ① **遗漏了二次方因果 Attention 项 $2 L S^2 d$**：当 $S = 32,768$、$d = 4096$ 时，$S$ 已逼近临界长度 $12 d = 49,152$，Attention FLOPs 占到线性层 $2PS$ 的 **`67%`**（占整网总 FLOPs 的 40%！），仅按 $2P$ 估算会严重低估 40% 计算量！
  - ② **遗漏了逐算子叠加损失与长上下文 KV 带宽/Tile 折损**：此外真实有效屋顶受限于经验折扣（75%–85%）以及长序列下 Softmax/RoPE/KV 写入和显存碎片带来的额外延迟。
- **Turn 3（Blackwell B200 时代 `AI* = 1,125 FLOPs/B` 的架构剧变）**：
  - B200 在 FP4 下 $\text{AI}^* = 9000 / 8 = \mathbf{1,125\text{ FLOPs/Byte}}$（按 $b_w = 0.5\text{ B}$ 计算，临界批大小仍高达 $B_{\text{crit}} = 0.25 \times 1125 \approx \mathbf{281}$ 个并发 Token！）；
  - **三大架构冲击**：① 内存墙被再一次急剧拉高，小 Batch 算力饥饿空前严重，**投机解码（MTP/EAGLE）与超大规模 Continuous Batching** 从可选项变成必选项；② **Prefill 与 Decode 的物理撕裂进一步扩大**，集群级 **PD 分离（Disaggregation）** 与 **EP/DP 大规模专家并行** 成为标配；③ 低比特（FP8/NVFP4）不仅压缩权重，更必须同步下沉到 **激活与 KV Cache**（全栈 W4A4 + FP8 KV）才能真正释放 9,000 TFLOPS 算力屋顶！

</details>
