---
id: kv-cache-phases
title: 推理两阶段与 KV 账本
titleEn: Prefill, Decode & KV Cache
stage: 算子缓存层
stageEn: Kernels & KV Cache
stageOrder: 2
order: 1
prereqs: [roofline-arithmetic]
crossPrereqs: []
status: todo
deliverable: 单卡实测有无 KV Cache 的逐 Token 延迟与显存曲线，在固定模型与 memory_allocated 净增量口径下完成公式对账与误差归因
---

# 推理两阶段与 KV 账本

> **定位**：自回归大语言模型推理之所以与传统 CNN/BERT 服务截然不同，根源在于它分裂为物理瓶颈截然相反的 **Prefill** 与 **Decode** 两阶段，并且必须用庞大的 **KV Cache** 换取时间复杂度从 $O(S^2)$ 降至 $O(S)$。算清这笔显存与带宽账，是读懂 vLLM、SGLang、量化和 MLA 的共同地基。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：大模型回答问题分两半——先一口气读完你的整篇提问并记好笔记（Prefill），再边翻笔记边一个字一个字往外蹦（Decode），而这本越写越厚的笔记就是 KV Cache。
- **生活类比**：每个历史词元都有保存 K/V 的卡片。生成下一词时直接读取已有卡片，仍须将新查询与历史键比较。长度为 S 时这一步要算 S 个注意力分数，从 1 累加到 N 步要算 N(N+1)/2 个。
- **16 行零依赖可跑玩具**（直观对比无缓存 $O(S^2)$ 重算 vs KV Cache 增量步数与显存账本）：

```python
# 1. 计算量对比：连续生成 500 个字，无缓存总读字数 vs 有 KV Cache
gen_tokens = 500
no_cache_work = sum(t * t for t in range(1, gen_tokens + 1))  # 每步全重算注意力
kv_cache_work = sum(t for t in range(1, gen_tokens + 1))      # 每步只算新字对历史
print(f"生成 {gen_tokens} 步注意力分数位置计数: 无缓存={no_cache_work:,} vs KV Cache={kv_cache_work:,} (位置数比 {no_cache_work/kv_cache_work:.0f}，耗时需实测)")

# 2. 显存账本：Llama-3-8B (32层, 8个KV头, 128维, BF16占2字节) 在 32K 上下文下的单请求笔记体积
L, n_kv, d_head, S, b = 32, 8, 128, 32768, 2
kv_gib = (2 * L * n_kv * d_head * S * b) / (1024 ** 3)
print(f"Llama-3-8B @ 32K 单请求 KV Cache = {kv_gib:.2f} GiB (8 个并发用户就吃掉 {8*kv_gib:.0f} GiB!)")
```

- **进入本节前记住这 3 个词**：
  1. **Prefill（预填充）**：并行读完用户整段 Prompt，决定首字延迟 **TTFT**，吃的是算力；
  2. **Decode（逐字解码）**：每次只吐 1 个新字却要重读整套权重和全部历史笔记，决定吐字流畅度 **TPOT**，卡的是带宽；
  3. **KV Cache**：以显存空间换取免重算时间，也是决定单卡并发上限的头号显存大户。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1**：“算 KV Cache 显存时直接拿模型的 `num_attention_heads` 乘 `head_dim` 就行，或者把权重体积当成推理总显存。” | 现代模型几乎全部采用 **GQA**（如 Llama-3-8B $n_q=32$ 但 $n_{\text{kv}}=8$，Qwen2.5-7B $n_{\text{kv}}=4$）或 **MLA**（缓存单一 576 维潜向量，**没有 K/V 2 倍系数**）！误用 $n_q$ 会把容量算偏 4×–7×；而忽略长上下文 KV 则会在 32K 并发时瞬间 OOM！ | 部署规划严重失真：要么误以为单卡跑不动多买了 4 倍昂贵 GPU，要么低估长上下文 KV 在高并发下把线上服务打崩 OOM。 |
| **误区 2**：“只要 GPU 显存还剩一半没装满 KV Cache，我就可以一直加并发 Batch，速度不会掉。” | **单卡并发受「容量墙」与「TPOT 带宽墙」双刀夹击！** 在长上下文（如 32K）下，哪怕 80 GB 显存还空着 30 GB，单步 Decode 读权重 + 读全批 KV 的总字节数早已把 HBM 带宽吃穿，TPOT 跌破 50 ms 人类阅读红线！ | 显存利用率刚到 60%，用户吐字就已经卡成 8 tok/s 的 PPT，Goodput 断崖式暴跌。 |
| **误区 3**：“上个 2-bit KV 量化或 H2O Token 驱逐，在 WikiText-2 上测困惑度（PPL）只涨了 0.08，可以直接无脑上 Agent 生产。” | **PPL 对“丢失文档中某一个精确数字、代码变量名或 JSON 订单号”极其迟钝！** 有损 Token 驱逐（H2O/SnapKV）在长程多轮工具调用或大海捞针（NIAH/RULER）场景下会静默扔掉关键历史参数，导致 Agent 编造错误参数调用工具！ | 线上工具调用参数幻觉率暴涨，出现“看着很流畅但关键 ID/金额全错”的高危生产事故。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在没有 KV Cache 时，每生成第 $t$ 个新 Token，Transformer 都要把前缀全部 $t$ 个 Token 重新过一遍全部网络层，固定初始前缀，生成 $N$ 个词元时，线性投影累计处理 $O(N^2)$ 个位置，全注意力累计计算 $O(N^3)$ 个分数。引入 **KV Cache** 后，历史 Token 的 Key/Value 投影向量被缓存在 HBM 中，每步只需对最新的 1 个 Token 做投影并与缓存做注意力计算，单步计算量降至常数级线性层 + $O(S)$ 注意力。

但这个以空间换时间的交易立刻催生了两大硬件级痛点：
1. **容量墙（KV Cache 吞噬显存）**：以 MHA 架构的 7B–8B 模型为例，在 32K 上下文下，单条请求的 KV Cache 就高达 **16 GiB**——比模型权重本身还大！显存很快被几条并发请求吃光，导致并发上不去。
2. **带宽墙（Decode 极度 Memory-bound）**：Decode 阶段每吐出 1 个 Token，GPU 都必须把<strong>整套模型权重（十几 GB）+ 全部历史 KV Cache（几 GB）</strong>从 HBM 搬进片上算一遍。在单卡 RTX 4090（1 TB/s）上，即使理想零开销，BF16 7B 模型 Batch=1 吐字上限也被物理锁死在 ~65 tokens/s！

```mermaid
flowchart LR
    Req["User Prompt (S tokens)"] --> Pre["Prefill Phase (Parallel GEMM, M = B*S)"]
    Pre -->|"Compute-bound -> TTFT"| KVW["Write Initial KV Cache to HBM"]
    KVW --> Dec["Decode Loop (1 Token/Step/Seq, M = B)"]
    Dec -->|"Memory-BW-bound -> TPOT / ITL"| KVR["Read All Weights + Full KV Cache from HBM"]
    KVR -->|"Append 1 New K,V"| Check{"EOS or Max Tokens?"}
    Check -->|"No"| Dec
    Check -->|"Yes"| Done["Release KV Slots & Return Output"]
```

## 2. 核心原理深挖

### 2.1 推理服务核心 SLO 指标与两阶段物理对比

生产环境衡量 LLM 推理引擎绝不只看平均速度，而是看四个严格解耦的指标：
- **TTFT（Time To First Token）**：用户发出请求到看见第一个字的延迟，由**排队延迟 + Prefill 耗时**主导（决定首屏交互体感）。
- **TPOT / ITL（Time Per Output Token / Inter-Token Latency）**：相邻输出 Token 的平均/逐字间隔，由 **Decode 阶段**主导（人类阅读舒适线约 30–50 ms/token，即 20–33 tok/s）。
- **Throughput（总吞吐）**：系统每秒为所有并发用户生成的总 Output Tokens/s。
- **Goodput（有效吞吐）**：**同时满足 TTFT 与 TPOT SLO 约束**的请求所贡献的有效吞吐（单纯堆大 Batch 拉高 Throughput 却把 TTFT 拖到 10 秒，Goodput 可能归零）。

| 维度 | Prefill 阶段（首字计算） | Decode 阶段（自回归逐字生成） |
| :--- | :--- | :--- |
| **输入形状** | $(B \cdot S_{\text{prompt}},\; d)$ 并行大矩阵 | $(B,\; d)$ 极瘦矩阵 / 向量 |
| **主导算子与 AI** | 大尺寸 GEMM，$\text{AI} \gg \text{AI}^*$ | MatVec / 瘦 GEMM + KV 读，$\text{AI} \approx 2B/b_w \ll \text{AI}^*$ |
| **Roofline 瓶颈** | **Compute-bound**（吃满 Tensor Core） | **Memory-bandwidth-bound**（受限于 HBM 带宽） |
| **延迟下界估算** | $\frac{2 P B S + 2 L B S^2 d}{\pi_{\text{eff}}}$ | $\frac{P \cdot b_w + M_{\text{KV}}(B, S)}{\beta_{\text{HBM}}}$ |
| **主导 SLO** | **TTFT** | **TPOT / ITL** |

### 2.2 KV Cache 显存精确公式与主流架构对比

对于标准 Transformer（MHA / MQA / GQA），每层缓存 Key 和 Value 两个张量（因子 2），每个 Token 在单层占 $2 \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{dtype}}$ 字节，总显存精确公式为：

$$
M_{\text{KV}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times S \times B \times b_{\text{dtype}}
$$

其中 $L$ 为层数，$n_{\text{kv}}$ 为 KV 头数，$d_{\text{head}}$ 为单头维度，$S$ 为上下文长度（Prompt + 已生成），$B$ 为并发请求数，$b_{\text{dtype}}$ 为每元素字节数（BF16/FP16 为 2，FP8/INT8 为 1）。

为了突破 KV 容量墙，注意力机制经历了 **MHA → MQA → GQA → MLA** 的四代演进（下表统一按 **BF16, $b=2$**、上下文 **$S = 32768$ (32K)** 单条请求计算）：

| 模型与注意力架构 | $L$ | $n_q / n_{\text{kv}}$ | $d_{\text{head}}$ (或潜维) | 每 Token KV 大小 | **32K 单请求 KV** | 相对 MHA 压缩比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-2-7B (MHA)** | 32 | 32 / 32 | 128 | 512 KiB | **16.00 GiB** | 1× |
| **Llama-3-8B (GQA)** | 32 | 32 / 8 | 128 | 128 KiB | **4.00 GiB** | 4× |
| **Qwen2.5-7B (GQA)** | 28 | 28 / 4 | 128 | 56 KiB | **1.75 GiB** | 7× |
| **DeepSeek-V3 671B (MLA)** | 61 | 128 / 潜向量 | $d_c=512,\; d_R=64$ | **68.6 KiB** | **2.14 GiB** | **~58×** |

### 2.3 DeepSeek MLA（多头潜在注意力）与矩阵吸收原理

**MLA（Multi-head Latent Attention）** 打破了“压缩 KV 必损多头表达能力”的魔咒：它先将输入 $h_t$ 投影到一个极低维的共享潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（$d_c = 512 \ll n_h d_h = 16384$），并单独拼接一小段带位置编码的 Decoupled RoPE Key $k_t^R \in \mathbb{R}^{64}$。每层每 Token 只需缓存 $[c_t^{KV};\; k_t^R]$ 共 $512+64=576$ 个标量（**不再有 K、V 的 2 倍系数**）：

$$
M_{\text{KV}}^{\text{MLA}} = L \times (d_c + d_R) \times S \times B \times b_{\text{dtype}}
$$

**为什么 Decode 阶段不需要把历史 $c_j^{KV}$ 还原回庞大的 $k_j, v_j$？** 答案是**矩阵吸收（Matrix Absorption）**：在计算注意力分数 $q_t^T k_j$ 时，利用矩阵结合律把解压矩阵 $W^{UK}$ 吸收到当前单 Token 的 Query 上：

$$
q_t^T k_j = q_t^T \big(W^{UK} c_j^{KV}\big) = \big((W^{UK})^T q_t\big)^T c_j^{KV} = \tilde{q}_t^T c_j^{KV}
$$

同理，把 Value 解压矩阵 $W^{UV}$ 吸收到输出投影 $W^O$ 中。由于 Decode 每步只处理 1 个新 Query $q_t$，把 $W^{UK}$ 乘在 $q_t$ 上几乎不增计算量，却让硬件直接对着压缩潜向量 $c_j^{KV}$ 做注意力，使 HBM 读取量直降数十倍！

### 2.4 单卡显存总账本与最大并发计算

在一张物理显存为 $M_{\text{GPU}}$ 的单卡上，静态与动态显存分为四块：

$$
M_{\text{GPU}} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{activations}} + M_{\text{runtime}}
$$

- $M_{\text{weights}} = P \cdot b_w$（如 Llama-3-8B BF16 占 ~14.96 GiB，INT4 占 ~4.5 GiB）；
- $M_{\text{runtime}}$：CUDA Context（~0.5–0.8 GiB）+ PyTorch 缓存碎片与 CUDA Graph 缓冲区（~0.8–1.5 GiB）；
- $M_{\text{activations}}$：Prefill 时单层最大中间激活峰值（随 `max_num_batched_tokens` 增长，约 0.5–2 GiB）；
- 剩余全部显存 $M_{\text{KV\_pool}} = \text{util} \cdot M_{\text{GPU}} - M_{\text{weights}} - M_{\text{activations}} - M_{\text{runtime}}$ 决定最大并发数 $B_{\max} = \lfloor M_{\text{KV\_pool}} / M_{\text{KV}}(1, S) \rfloor$。

---

### 2.5 全过程数值推演（Worked Numerical Walkthrough：单卡 H100 容量墙 vs TPOT 带宽墙双约束手算）

在 **1×H100 SXM5（80 GiB, `util=0.90` → 72 GiB 可用，经验有效 HBM3 带宽 $\beta = 2.85\text{ TB/s}$）** 上部署 **Llama-3-8B（BF16 权重 $15.0\text{ GiB}$，$c_{\text{kv}} = 128\text{ KiB/tok}$，激活+运行时预留 $3.0\text{ GiB}$ → KV 池可用 $54.0\text{ GiB}$）**，要求业务 **TPOT SLO $\le 25\text{ ms}$**（即单用户 $\ge 40\text{ tok/s}$）。

我们分别核算 **短上下文（$S = 2,048$）** 与 **超长上下文（$S = 32,768$）** 的双约束并发上限：

1. **单请求 KV 体积**：
   - $S = 2\text{K}$：$2048 \times 128\text{ KiB} = \mathbf{0.25\text{ GiB}}$；
   - $S = 32\text{K}$：$32768 \times 128\text{ KiB} = \mathbf{4.00\text{ GiB}}$；
2. **在 `TPOT <= 25 ms` 内，HBM3 每步最多允许读取的总字节预算**：

   $$
   M_{\text{read\_max}} = 2850\text{ GB/s} \times 0.025\text{ s} = \mathbf{71.25\text{ GB}} \approx \mathbf{66.36\text{ GiB}}
   $$

   扣除每步必读的权重 `15.0 GiB`，留给整批 KV 读取的**带宽上限预算**为 `66.36 - 15.0 = 51.36 GiB`！
3. **双刀夹击对照表（一眼看清瓶颈翻转）**：

| 上下文配置与精度 | 单请求 KV 体积 | 显存容量上限 $B_{\text{cap}}$ (`54 GiB` 池) | TPOT=25ms 带宽上限 $B_{\text{bw}}$ (`51.36 GiB` 预算) | 最终安全并发 $B_{\max}$ | 真正先撞上的墙 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BF16 权重 + BF16 KV @ $S=2\text{K}$** | `0.25 GiB` | `216` | `205` | **`205`** | 两者几乎同步撞墙（且接近 $B_{\text{crit}}=295$） |
| **BF16 权重 + BF16 KV @ $S=32\text{K}$** | `4.00 GiB` | `13` | `12` | **`12`** | **KV 读流量 `48 GiB` 反超权重 `15 GiB` 3.2×！** |
| **FP8 权重 (`7.5G`) + FP8 KV @ $S=32\text{K}$** | **`2.00 GiB`** | `30` (`61.5G` 池) | **`29`** (`58.8G` 预算) | **`29`（并发翻 2.4×！）** | 权重和 KV 双减半，吞吐同步翻倍 |
| **若收紧至 `TPOT <= 12 ms`（BF16 @ $S=32\text{K}$）** | `4.00 GiB` | `13`（显存够！） | **`4`** (`31.8 - 15 = 16.8 GiB`) | **`4`！** | **显存只用了 30%，带宽墙已提前锁死并发！** |

> **关键公式验证**：权重/KV 读取翻转临界点 $(B \cdot S)_{\text{flip}} = \frac{15.0\text{ GiB}}{128\text{ KiB}} = \mathbf{122,880\text{ tokens}}$——在 `32K` 上下文下，只要超过 **4 条并发请求**，GPU 每步花在搬运 KV Cache 上的时间就已经超过搬运整个 8B 模型权重！

---

### 2.6 KV Cache 优化路线决策树与工程边界

```mermaid
flowchart TD
    Start["推理遭遇 KV 显存不足或长上下文 Decode TPOT 超标"] --> Q1{"是否拥有模型预训练/架构选型权限？"}
    Q1 -->|"是（自研或选开源基座）"| Arch["源头降维：优先选 GQA (4x-8x) 或 DeepSeek MLA (最高 ~58x 压缩 + 矩阵吸收)"]
    Q1 -->|"否（已锁定现成权重）"| Q2{"业务能否容忍 0.5%-2% 长文召回精度风险？"}
    Q2 -->|"绝对不能（Coding / 金融 / 精确工具调用 Agent）"| Lossless["坚持 100% 数学无损三板斧"]
    Lossless --> L1["1. PagedAttention + Prefix Caching / RadixAttention（零碎片 + 多轮零重算）"]
    Lossless --> L2["2. FP8 E4M3 KV Cache（Hopper/Ada 近乎无损，容量与带宽直接翻倍！）"]
    Lossless --> L3["3. LMCache / Mooncake Host DRAM 分层卸载 + PD 分离"]
    Q2 -->|"允许极轻度有损（长文总结 / 闲聊 / 极端超长上下文）"| Lossy["有损压缩前必跑 RULER / NIAH 多针检索门禁"]
    Lossy --> Y1["按查询页级稀疏加载 (Quest / NSA) 或 Per-Channel K / Per-Token V 4-bit 量化"]
```

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：显存评估漏算 `memory_reserved` 与激活峰值 + 混淆 `n_q` 与 `n_kv`，上线 30 分钟触发高频 OOM 崩溃

- **① 事故现象与真实日志**：
  某团队将 Qwen2.5-7B 部署在 24 GiB 卡上，误按“权重 14.2 GiB + 16 条 8K KV 共 7 GiB = 21.2 GiB < 24 GiB”上线。第一波 8K 并发一打进来，服务立刻在 Prefill 瞬间崩溃：
  ```text
  torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.24 GiB.
  GPU 0 has a total capacity of 23.65 GiB of which 412.00 MiB is free.
  Process has 22.84 GiB memory in use (19.12 GiB allocated, 2.98 GiB reserved but unallocated + 0.74 GiB CUDA context).
  ```
- **② 底层根因链**：
  1. 静态账本里漏掉了三块硬刚需开销：① CUDA Context + cuBLAS Workspace（`~0.8 GiB`）；② 8K Prefill 时单层 FFN 中间激活与 `logits [8192, 152064]` FP32 峰值（`~1.8 GiB`）；③ PyTorch Caching Allocator 的预留碎片（`~2–3 GiB`）；
  2. 24 GiB 卡的真实安全上限是 `0.85–0.90 × 24 = 20.4–21.6 GiB`，扣除权重 `14.2 GiB` 和运行时/激活 `2.6 GiB`，真正留给 KV Pool 的只有 **`3.6–4.8 GiB`**！
- **③ 一线诊断脚本**：在服务预热期打印 `allocated`、`reserved` 与 `nvidia-smi` 三联指标差值，并用 `max_num_batched_tokens` 限制单步 Prefill 激活峰值（Chunked Prefill），同时用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 压低碎片。

#### 事故 2：启用激进 Token 驱逐（H2O 保留 20% KV）后 PPL 几乎无变化，但 Coding Agent 工具参数幻觉率暴涨 6×

- **① 事故现象与真实日志**：
  某团队为了在 24 GiB 卡塞进 32K 长上下文，上线了激进的 20% H2O Token 驱逐，在 WikiText-2 上测得困惑度仅从 `6.12` 涨到 `6.21` 便放行上线。一周后客诉激增——Agent 在第 6 轮频繁传错第 1 轮用户给定的订单号与文件路径。
- **② 底层根因链**：第 1 轮中的精确数字/UUID 在第 2–5 轮无关推理中暂时分到的注意力分数较低，被 H2O 按历史累积分数永久驱逐出 KV Cache；第 6 轮模型真正需要引用该 ID 时 KV 早已灰飞烟灭，只能靠概率编造！
- **③ 生产修复与防回归 CI 门禁**：对工具调用/代码/精确检索型 Agent，**禁用不可逆 Token 驱逐**，改用无损 **FP8 KV Cache + Prefix Caching + Host DRAM 卸载**；任何 KV 压缩改动上线前必须过 **RULER / Multi-Needle NIAH** 与 **多轮精确参数保真回归集**，绝不单凭 PPL 放行！

#### 事故 3：DeepSeek MLA 推理内核误在 Prefill 阶段启用矩阵吸收，导致长 Prompt TTFT 慢 3.5×

- **① 事故现象与真实日志**：
  团队自研 MLA 推理引擎时，为了“代码简洁统一”，把 Decode 用的矩阵吸收公式 $\tilde{q}_t = (W^{UK})^\top q_t$ 直接复用到 8K Prefill 路径上，结果实测 Prefill TTFT 比标准展开慢了 **3.5 倍**！
- **② 底层根因链**：Prefill 是 **Compute-bound**！正常展开后每个头内积维是 $d_h = 128$，而吸收到潜空间后内积维暴涨为 $d_c = 512$（整整 `4×`），导致 $O(S^2 d)$ 的注意力矩阵乘 FLOPs 暴增 4 倍！
- **③ 生产修复**：严格落实 `vllm/model_executor/models/deepseek_v2.py` 的双路径纪律——**Prefill 展开走 `d_h=128` 省 FLOPs，Decode 吸收走 `d_c=512` 省 HBM 读带宽**！

## 3. 工程实战与最小可运行代码

### 3.1 通用 LLM 显存与 Decode 带宽极限计算器（`llm_memory_calculator.py`）

```python
from dataclasses import dataclass

@dataclass
class ModelConfig:
    name: str
    params_b: float       # 总参数量 (Billion，决定显存占用)
    num_layers: int
    num_kv_heads: int     # GQA/MHA 使用；MLA 时设为 0
    head_dim: int
    mla_latent_dim: int = 0   # DeepSeek MLA: d_c + d_rope
    active_params_b: float = 0.0  # MoE 单 Token 激活参数量（0 表示稠密模型）

    def kv_bytes_per_token(self, kv_dtype_bytes: int = 2) -> int:
        if self.mla_latent_dim > 0:
            return self.num_layers * self.mla_latent_dim * kv_dtype_bytes
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * kv_dtype_bytes

def analyze(cfg: ModelConfig, gpu_vram_gib=24.0, gpu_bw_gbs=900.0,
            seq_len=8192, weight_bytes=2.0, kv_bytes=2, reserve_gib=2.5):
    w_gib = cfg.params_b * 1e9 * weight_bytes / (1024**3)
    kv_tok = cfg.kv_bytes_per_token(kv_bytes)
    kv_req_gib = kv_tok * seq_len / (1024**3)
    avail_kv = max(0.0, gpu_vram_gib - w_gib - reserve_gib)
    max_batch = int(avail_kv // kv_req_gib) if kv_req_gib > 0 else 0

    # Batch=1 时的带宽受限理论 Decode 速度上限（MoE 每步只需读取激活专家参数）
    active_b = cfg.active_params_b if cfg.active_params_b > 0 else cfg.params_b
    step_bytes_b1 = active_b * 1e9 * weight_bytes + kv_tok * seq_len
    max_tps_b1 = gpu_bw_gbs * 1e9 / step_bytes_b1
    print(f"[{cfg.name}] 权重={w_gib:.2f} GiB | KV/tok={kv_tok/1024:.1f} KiB | "
          f"{seq_len} ctx 单请求KV={kv_req_gib:.2f} GiB | {gpu_vram_gib:.0f}G卡最大并发={max_batch} | "
          f"B=1理论极限={max_tps_b1:.1f} tok/s")

if __name__ == "__main__":
    models = [
        ModelConfig("Qwen2.5-3B (GQA)",   3.09, 36, 2, 128),
        ModelConfig("Qwen2.5-7B (GQA)",   7.62, 28, 4, 128),
        ModelConfig("Llama-3-8B (GQA)",   8.03, 32, 8, 128),
        ModelConfig("DeepSeek-V3 (MLA)", 671.0, 61, 0,   0, mla_latent_dim=576, active_params_b=37.0),
    ]
    print("=== 单卡 24 GiB (有效带宽 900 GB/s), BF16, SeqLen=8192 ===")
    for m in models:
        analyze(m, gpu_vram_gib=24.0, gpu_bw_gbs=900.0, seq_len=8192)
    print("\n=== 80 GiB 卡 (有效带宽 1800 GB/s), BF16, SeqLen=32768 ===")
    for m in models[:3]:
        analyze(m, gpu_vram_gib=80.0, gpu_bw_gbs=1800.0, seq_len=32768)
```

### 3.2 单卡实测：无 KV Cache vs 有 KV Cache 逐 Token 延迟曲线（`kv_cache_bench.py`）

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # 可按显存换成 0.5B / 3B

@torch.inference_mode()
def greedy_loop(model, input_ids, steps=256, use_cache=True):
    torch.cuda.reset_peak_memory_stats()
    cur_ids = input_ids.clone()
    past_kv = None
    step_ms = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_cache:
            model_in = cur_ids if past_kv is None else cur_ids[:, -1:]
            out = model(input_ids=model_in, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
        else:
            out = model(input_ids=cur_ids, use_cache=False)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000)
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    return step_ms, peak_mib

def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    ids = tok("Explain GPU memory hierarchy in detail:", return_tensors="pt").input_ids.to("cuda")
    for flag in [False, True]:
        ms, peak = greedy_loop(model, ids, steps=256, use_cache=flag)
        print(f"use_cache={str(flag):5s} | TTFT={ms[0]:.2f}ms | Step50={ms[49]:.2f}ms | "
              f"Step256={ms[-1]:.2f}ms | Total={sum(ms):.0f}ms | PeakMem={peak:.1f} MiB")

if __name__ == "__main__":
    main()
```

#### 预期定量对账基线表（Expected Quantitative Verification Output）

| 实验项 | `use_cache=False` (无 KV Cache) | `use_cache=True` (开启 KV Cache) | 物理机理验证 |
| :--- | :---: | :---: | :--- |
| **Step 1 (TTFT)** | 约 `18–35 ms` | 约 `18–35 ms` | 首步均为 Prefill，两者基本一致 |
| **Step 50 / Step 256 单步耗时** | 随长度线性/二次爬升（`45 ms -> 210+ ms`） | 近乎平坦水平线（`~12–18 ms`，Python Eager 略高） | 消除 $O(S^2)$ 历史重算，每步退化为常数级权重读 + $O(S)$ KV 读 |
| **总耗时（256 步）** | 慢 **4×–12×** | 快 **4×–12×** | 上下文越长 KV Cache 加速比越夸张 |
| **净显存增量 vs 公式 $M_{\text{KV}}$** | 仅存激活无持久化 KV | `memory_allocated` 净增量与公式误差 `< 5%` | `reserved` 和 `nvidia-smi` 会叠加 Allocator 池与 CUDA Context |

#### KV Cache 显存与带宽工程 8 项核对清单
- [ ] 核算显存时是否使用 `num_key_value_heads`（GQA）或单一 `d_c + d_R`（MLA，无 `2×` 系数），而非误用 `num_attention_heads`？
- [ ] 容量规划是否同时核算了 **VRAM 容量上限 $B_{\text{cap}}$** 与 **TPOT 带宽上限 $B_{\text{bw}}$** 并取较小者？
- [ ] 显存总账是否扣除了 `CUDA Context`、`Activation Peak`、`CUDA Graph` 与 `Allocator` 碎片余量（留足 10%–15%）？
- [ ] 对账实测是否严格使用 `@torch.inference_mode()` + `memory_allocated()` 净增量而非裸看 `nvidia-smi`？
- [ ] 在 Hopper/Ada 显卡上是否评估并开启了近乎无损的 `--kv-cache-dtype fp8`（容量与 KV 带宽直接翻倍）？
- [ ] 若部署 MLA 模型，是否确认 Prefill 走展开路径（保算力）而 Decode 走矩阵吸收路径（省 HBM 带宽）？
- [ ] 启用任何有损 KV 压缩（2/4-bit 或 Token 驱逐）前，是否通过了 RULER / Multi-Needle NIAH 精确召回门禁？
- [ ] 计算 $(B \cdot S)_{\text{flip}} = M_W / c_{\text{kv}}$，明确线上业务何时从“权重带宽主导”跨入“KV 带宽主导”？

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `bojieli/ai-infra-book`、`jax-ml/scaling-book`、`MIT 6.5940`、`romitjain/awesome-llm-systems` 与 `TreeAI-Lab/Awesome-KV-Cache-Management` 融通到同一张推理账本上，可以把 KV Cache 的全部系统问题归结为**一个交叉点方程**与**四条正交压缩轴线**：

1. **推理总账本与“权重主导 $\to$ KV 主导”的临界交叉点（`bojieli/ai-infra-book` × `jax-ml/scaling-book`）**：
   - 单步 Decode 从 HBM 搬运的总字节由两部分构成：全批共享一次读取的权重 $M_W = P \cdot b_w$，以及随批大小与上下文线性增长的 KV Cache $M_{\text{KV}} = B \cdot S \cdot c_{\text{kv}}$（其中单 Token KV 字节 $c_{\text{kv}} = 2 L n_{\text{kv}} d_h s_{\text{dtype}}$，MLA 为 $L(d_c + d_R) s_{\text{dtype}}$）。
   - 令 $M_{\text{KV}} = M_W$，解出 **Decode 瓶颈从权重读取翻转到 KV 读取的总上下文令牌临界值**：

     $$
     (B \cdot S)_{\text{flip}} = \frac{P \cdot b_w}{c_{\text{kv}}}
     $$

   - 代入真机数据立刻看清不同架构的命运分水岭（均取 BF16）：
     - **Llama-2-7B (MHA, $c_{\text{kv}} = 512\;\text{KiB}$)**：$(B \cdot S)_{\text{flip}} \approx \frac{14\;\text{GB}}{512\;\text{KiB}} \approx \mathbf{28.7\text{K}}$ tokens —— 仅 8 条 4K 请求就让 KV 读取量反超模型权重！
     - **Llama-3-8B (GQA 4×, $c_{\text{kv}} = 128\;\text{KiB}$)**：临界值推后至 **~131K** tokens；
     - **Qwen2.5-7B (GQA 7×, $c_{\text{kv}} = 56\;\text{KiB}$)**：临界值高达 **~272K** tokens；
     - **DeepSeek-V3 (MoE 37B active + MLA, $c_{\text{kv}} = 68.6\;\text{KiB}$)**：激活权重 74 GB（BF16）/ 37 GB（FP8），临界值超过 **550K–1.1M** tokens，彻底解放长上下文高并发！
   - **最大并发硬边界双约束**：单卡安全并发 $B_{\max}$ 同时受**显存容量预算**和**TPOT 延迟 SLO**双刀夹击：

     $$
     B_{\max} = \min\!\left(\left\lfloor\frac{\text{util}\cdot M_{\text{GPU}} - M_W - M_{\text{act}} - M_{\text{rt}}}{S \cdot c_{\text{kv}}}\right\rfloor,\;\left\lfloor\frac{\beta_{\text{HBM}}\cdot \text{SLO}_{\text{TPOT}} - M_W}{S \cdot c_{\text{kv}}}\right\rfloor\right)
     $$

     短上下文往往先撞上显存容量或临界 Batch $B_{\text{crit}}$；超长上下文则常常在显存尚未用完前，就先撞上读 KV 导致的 TPOT 延迟墙！

2. **KV Cache 优化全景四象限（`MIT 6.5940` × `TreeAI-Lab/Awesome-KV-Cache-Management` × `romitjain/awesome-llm-systems`）**：
   过去三年（2024–2026）数百篇 KV Cache 论文表面眼花缭乱，本质全部落在四个互不冲突、可叠加组合的维度上：

| 优化维度 | 代表方法 / 论文 | 核心物理机制 | 压缩比 / 收益 | 精度与工程取舍 |
| :--- | :--- | :--- | :---: | :--- |
| **1. 模型架构级**（训练期确定） | **GQA / MQA**、**DeepSeek MLA**、**SWA (Sliding Window)**、**YOCO / CLA**（跨层共享 KV） | 从源头减少 $n_{\text{kv}}$、低秩压缩潜空间 $c_t^{KV}$ 或截断局部窗口 | **4×–58×** | 精度几乎无损，但需预训练或继续预训练改造 |
| **2. Token 驱逐与选择**（有损稀疏） | **StreamingLLM**（Attention Sink + 滑窗）、**H2O**（累积注意力重击者）、**SnapKV**（观测窗口聚类）、**Quest**（查询感知页级 Top-K） | 利用注意力矩阵高度稀疏性，仅保留锚点 Token + 高分 Token | **2×–10×** | 摘要/对话损失极小，但**大海捞针（NIAH）与精确代码检索风险高**，生产中偏向 Quest 等保留全量 KV 仅做稀疏加载的方案 |
| **3. 精度压缩量化**（`MIT 6.5940` 重点） | **FP8 E4M3/E5M2 KV**、**KIVI**（2-bit 非对称量化）、**KVQuant**（RoPE 前量化 + 非均匀码本） | 降低 $s_{\text{dtype}}$；**核心发现**：Key 存在固定通道离群值（须 **Per-Channel** 量化），Value 沿 Token 波动（须 **Per-Token** 量化） | **2×–8×** | FP8 KV 在 Hopper/Ada 上近乎无损且硬件原生；INT4/2-bit 需定制反量化融合 Attention Kernel |
| **4. 系统级虚拟化、共享与卸载**（100% 无损） | **PagedAttention**、**RadixAttention / APC**、**CacheBlend**、**Mooncake / LMCache** | 消除物理碎片、跨请求零重算复用前缀、GPU $\leftrightarrow$ Host DRAM / NVMe 分层存储池 | 并发 **2×–5×**，TTFT 降 **5×–10×** | **数学 100% 等价无损**，是当前工业界推理引擎默认底座 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

要把理论公式与真实推理引擎对齐，重点拆解两个标杆仓库在两阶段分支调度与 MLA 矩阵吸收上的源码实现：

1. **`GeeeekExplorer/nano-vllm`：`nanovllm/layers/attention.py`（极简两阶段分流）**：
   - 在 `Attention.forward(q, k, v)` 中，引擎先调用 Triton `store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)` 把当前步新算出的 K/V 离散写入预分配物理池；
   - 紧接着依据 `context.is_prefill` 走向两条物理特性完全不同的 FlashAttention 内核：
     - **Prefill 分支**：调用 `flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, ...)`。如果命中部分 Prefix Cache（`context.block_tables is not None`），直接将分页 `k_cache, v_cache` 和 `block_table` 传给变长内核，**跳过已缓存前缀的计算**，只算新增 Suffix Token 的 $Q$ 对全量历史 $K, V$ 的注意力；
     - **Decode 分支**：调用 `flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache, cache_seqlens=context.context_lens, block_table=context.block_tables)`，每个请求仅 1 个 Query 向量，内核按页表流式扫描历史 KV。
   - **工程取舍**：`nano-vllm` 显式分离 Prefill 与 Decode 两个分支，代码不足 80 行极易读懂，但无法在同一个 GPU Kernel 内混合执行 Chunked Prefill 与 Decode（vLLM V1 和 FlashInfer 则统一成了单一路 Ragged+Paged 内核）。

2. **`vllm-project/vllm`：`vllm/model_executor/models/deepseek_v2.py` 与 `vllm/v1/attention/backends/mla/`（MLA 双路径矩阵吸收）**：
   - **数据结构**：MLA 不再维护成对的 `[k_cache, v_cache]`，而是为每层分配单一紧凑 KV 张量 `[num_blocks, block_size, d_c + d_R]`（DeepSeek-V2/V3 中为 `512 + 64 = 576`），每 Token 省去 `2×` 成对系数与多头展开膨胀。
   - **Prefill 路径（不吸收，保算力）**：在 Prefill 阶段，输入先降维得到 $c_t^{KV}$（同时立刻写入 KV Cache），随后通过 `kv_b_proj`（即 $W^{UK}, W^{UV}$）**展开**成完整 $n_h$ 个头的 $K_{\text{nope}}, V$，拼接位置编码 $k_t^R$ 后送入标准 FlashAttention。为何不在 Prefill 吸收？因为吸收后内积维从 $d_h = 128$ 涨到 $d_c = 512$，会让原本就 Compute-bound 的 Prefill Attention FLOPs 暴涨 **4×**！
   - **Decode 路径（矩阵吸收，省带宽）**：在 Decode 阶段，权重加载期已提前把 `kv_b_proj` 拆分为 `W_UK_T` 和 `W_UV` 两个矩阵。运行时对当前仅 1 个 Token 的 $q_{\text{nope}}$ 执行轻量批量矩阵乘 `q_absorbed = bmm(q_nope, W_UK_T)`，直接让 `[q_absorbed; q_pe]`（维度 $512+64$）与缓存里的紧凑潜向量 `[c_kv; k_pe]` 做 **FlashMLA / FlashInfer MLA Attention**，最后再把注意力输出乘以 `W_UV` 恢复出多头输出送入 `o_proj`。如此一来，HBM 只需读入 576 维潜向量，实现近 **58×** 的 KV 带宽压缩！
   - **FP8 KV Cache 实现细节**（`vllm/model_executor/models/llama.py` 与 `cache_kernels.cu`）：开启 `--kv-cache-dtype fp8` 后，每层挂载极轻量的标量缩放因子 `k_scale / v_scale`，在写入 KV Cache 的 `reshape_and_cache` 内核中顺手完成 BF16 $\to$ FP8 E4M3 量化，并在 PagedAttention / FlashInfer 读取时在寄存器内免费乘回 `scale`，几乎零额外访存，直接把单卡 KV 容量与长上下文 Decode 带宽翻倍！

### 4.3 工程规范、经典基准与跨阶段衔接

本节点汇总多本架构书与 KV 分类谱系（独立顶会论文精读安排在下一节点 PagedAttention/FlashInfer 以及阶段 4/5 专题节点），工程落地必须遵守三条生产红线：

1. **显存账本精确核验规范**：在单卡标定模型 KV 占用时，始终用 `@torch.inference_mode()` 关闭计算图，并用 `torch.cuda.memory_allocated()`（真实张量净占用）而非 `memory_reserved()`（含 PyTorch Caching Allocator 池化碎片）与公式 $M_{\text{KV}}$ 对齐；若误差超过 5%，首要排查 `DynamicCache` 预分配增量或 `torch.bfloat16` 被意外回退为 `float32`。
2. **有损 KV 压缩的必备防回退基准**：启用任何有损 KV 策略（如 2-bit/4-bit KIVI 或 H2O/SnapKV Token 驱逐）前，绝不能只测 WikiText-2 困惑度（PPL 对丢失细节极其迟钝！），必须跑 **RULER** 或 **Needle-in-a-Haystack（NIAH，多针检索）** 以及多轮工具调用 JSON 参数保真测试，确保长上下文精确召回不崩盘。
3. **跨阶段知识衔接**：
   - **向上承接**：本节的 Prefill/Decode 物理对立与双约束公式，直接是 [roofline-arithmetic](/notes/03-ai-infra-basics/roofline-arithmetic/) 算术强度在自回归模型上的具象展开；
   - **同阶递进**：算清单条请求的 KV 账本后，多请求并发立刻撞上 60%–80% 连续显存碎片墙——下一节点 [paged-attention](/notes/03-ai-infra-basics/paged-attention/) 将用虚拟内存分页彻底消灭碎片；
   - **高阶实战**：精度轴（W4A16/FP8 与投机解码突破 Decode 带宽墙）深入见阶段 4 [quant-spec-decode](/notes/04-ai-infra-advanced/quant-spec-decode/)；多轮共享、非前缀融合（CacheBlend）与跨介质卸载（Mooncake/LMCache/Continuum）深入见阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/)。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | `bojieli/ai-infra-book` | 推理两阶段账本、权重/KV 读取翻转临界点与 DeepSeek MLA 定量对比 | [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| 开源书 | `jax-ml/scaling-book` | Inference 章节：Prefill/Decode 瓶颈分离、HBM 容量/SLO 双边界与 PD 分离动因 | [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book) |
| 公开课 | MIT 6.5940 (*EfficientML.ai*) | KV Cache 压缩全景：StreamingLLM、Per-Channel K / Per-Token V 量化原理 | [efficientml.ai](https://efficientml.ai) |
| 知识库 | `TreeAI-Lab/Awesome-KV-Cache-Management` | 2024–2026 KV 优化四象限（架构/驱逐/量化/系统虚拟化卸载）完整脉络 | [TreeAI-Lab/Awesome-KV-Cache-Management](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management) |
| 知识库与博文 | `romitjain/awesome-llm-systems` & Kipply | LLM 底层系统基础索引与推理带宽受限方程 | [romitjain/awesome-llm-systems](https://github.com/romitjain/awesome-llm-systems) · [Kipply](https://kipp.ly/transformer-inference-arithmetic/) |
| 标杆源码 | `GeeeekExplorer/nano-vllm` & `vllm-project/vllm` | `attention.py` 两阶段分发与 `deepseek_v2.py` MLA Prefill 展开 / Decode 矩阵吸收 | [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) · [vllm](https://github.com/vllm-project/vllm) |

## 5. 知识掌握清单
- [ ] **[L1]** 准确区分 **TTFT**、**TPOT / ITL**、**Throughput** 与 **Goodput** 四个推理核心指标及其业务 SLO 含义
- [ ] **[L1]** 能从 Roofline 解释 Prefill（Compute-bound）与 Decode（Memory-bandwidth-bound）截然相反的瓶颈
- [ ] **[L1]** 能默写 KV Cache 精确字节公式 $M_{\text{KV}} = 2 L n_{\text{kv}} d_{\text{head}} S B b$ 并手算 Llama-3-8B / Qwen2.5-7B 在 32K 下的显存
- [ ] **[L2]** 清楚 MHA → MQA → GQA → MLA 的演进脉络，掌握 MLA 潜向量公式 $L(d_c + d_R) S B b$ 及为何只在 Decode 做矩阵吸收
- [ ] **[L2]** 能推导出权重/KV 读取翻转临界点 $(B \cdot S)_{\text{flip}} = \frac{P b_w}{c_{\text{kv}}}$，并用容量墙 + TPOT 带宽墙双约束反推最大安全并发
- [ ] **[L2]** 理解单卡显存四项总账本，并能清晰区分 `memory_allocated`、`memory_reserved` 与 `nvidia-smi` 的差值来源
- [ ] **[L2]** 掌握 Decode 单步延迟下界公式，理解提升 Decode 吞吐唯二的第一性路径（提有效 Batch / 减 HBM 读取字节）
- [ ] **[L3]** 掌握 KV Cache 四象限优化谱系（架构降维 / 有损稀疏 / 精度量化 Per-Channel K & Per-Token V / 系统虚拟化卸载）
- [ ] **[L3]** 理解为何不能单靠 WikiText-2 PPL 验收有损 KV 压缩，必须引入 RULER / NIAH 多针精确检索门禁
- [ ] **[L3]** 理解 Prefill 与 Decode 同机混跑为何引发 Generation Stall，及 Chunked Prefill 与 PD 分离的解耦思路

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现精确 KV 字节账本与增量缓存解码，再运行 `python scripts/run-labs.py --node kv-cache-phases`（`--mode bugs` 复现头数混淆与脏缓存越界）。

### Lab 1：验证有/无 KV Cache 的时间与显存曲线
1. 在 `./labs/kv_cache_bench.py` 运行第 3.2 节脚本（可选 Qwen2.5-1.5B 或 3B），将 `steps` 拉长到 512，把 `step_ms` 画出折线图。
2. **预期观测结果**：
   - `use_cache=False`：每步重算前缀。分别测单步与累计耗时，记录随前缀长度的变化；
   - `use_cache=True`：除第 1 步（TTFT）稍高外，后续每步耗时几乎是一条平坦水平线（仅因读取渐长的 KV Cache 略有微弱上升）。
3. **常见坑点**：HuggingFace 原生循环在开启 `use_cache=True` 时，由于纯 Python Eager 调度开销，小模型（0.5B/1.5B）实测速度往往远低于理论带宽极限（这是 CPU Launch-bound，后续 `vllm-sglang-lab` 用 CUDA Graph 解决）。

### Lab 2：公式预测 vs 实测显存与带宽对账（限定统计口径）
1. 用 `./labs/starter.py`（或在单卡上加载同精度静态 KV 模型）在 `@torch.inference_mode()` 下构造不同序列长度 `S = 512 / 2048 / 4096`，严格区分三类显存指标：
   - **纯张量净增量**（`torch.cuda.memory_allocated()` 或 KV 张量对象 `nbytes` 之和）：仅统计 K/V Tensor 真实字节，可与公式 $M_{\text{KV}} = 2 L n_{\text{kv}} d_{\text{head}} S B b$ 做精确对齐（固定长序列下通常偏差在数个百分点内）；
   - **Allocator 预留量**（`torch.cuda.memory_reserved()`）：受 PyTorch Block 粒度和碎片影响，必然高于公式值；
   - **进程总显存**（`nvidia-smi`）：叠加 CUDA Context（约 300–600 MiB）、cuBLAS Workspace 与临时激活。
2. 对比理论预测 $M_{\text{KV}}$ 与净增量实测值，并量化解释 `allocated` / `reserved` / `nvidia-smi` 三者差值来源（而非脱离硬件与口径追求统一百分比门槛）。

### Stretch Challenges（KV 系统进阶挑战）
1. **Challenge 1 · MLA 矩阵吸收数值等价与耗时对照**：在纯 PyTorch 中实现 1 层迷你 MLA（$d_c=64, d_R=16, n_h=8, d_h=32$），编写标准展开前向 vs 矩阵吸收解码前向，验证两者数值误差 `< 1e-5`，并分别在 `S_q=2048`（Prefill）与 `S_q=1, S_kv=4096`（Decode）下测速证明为何双路径缺一不可！
2. **Challenge 2 · Key Per-Channel vs Value Per-Token 量化误差验证**：从真实 1.5B/3B 模型抓出第 15 层的真实 `K` 与 `V` 激活张量，统计通道离群值峰度，定量对比对称 Per-Tensor vs Per-Channel K / Per-Token V 4-bit 量化对注意力分数的相对误差。
3. **Challenge 3 · 双约束容量规划器**：扩展 `llm_memory_calculator.py`，自动画出 `S = 1K..128K` 下的 $B_{\text{cap}}(S)$ 与 $B_{\text{bw}}(S, \text{TPOT\_SLO})$ 双曲线交点，一键输出单卡最大 Goodput 并发与最优量化档位。

## 7. 过关自检题（含折叠参考要点）

1. **Llama-3-8B（$L=32, n_{\text{kv}}=8, d_{\text{head}}=128$, BF16）在 32K 上下文下，单条请求的 KV Cache 占多少 GiB？在一张 24 GiB 的 RTX 4090 上（BF16 权重约 15.0 GiB，运行时与激活预留 2.5 GiB），最多能同时并发几条 32K 请求？**

<details><summary>参考思路与定量要点</summary>

代入精确公式（注意 $32\text{K} = 32768$）：
- 单 Token KV：$2 \times 32 \times 8 \times 128 \times 2\;\text{B} = 131,072\;\text{B} = 128\;\text{KiB/token}$；
- 32K 单请求 KV：$128\;\text{KiB} \times 32768 = 4,194,304\;\text{KiB} = \mathbf{4.00\;\text{GiB}}$；
- RTX 4090 可用 KV 显存池：$24.0 - 15.0 - 2.5 = 6.5\;\text{GiB}$；
- 最大并发数：$\lfloor 6.5 / 4.0 \rfloor = \mathbf{1}$ **条**！如果要把 24G 单卡上的 32K 并发提上去，必须对权重做 INT4/FP8 量化（省出 ~10 GiB）或开启 KV Cache FP8 量化（单请求减半至 2 GiB）。

</details>

2. **为什么说 Decode 阶段提升吞吐的第一性原理只有两条：提高有效批大小（Batching）或减少每步从 HBM 读入的字节数？投机解码（Speculative Decoding）属于哪一条？**

<details><summary>参考思路与定量要点</summary>

Decode 阶段处于 Roofline 左侧斜坡，瓶颈是 $T_{\text{step}} \approx \frac{P \cdot b_w + M_{\text{KV}}}{\beta_{\text{HBM}}}$，系统吞吐 $\text{TPS} = \frac{N_{\text{tokens\_per\_step}}}{T_{\text{step}}}$。在硬件带宽 $\beta_{\text{HBM}}$ 固定时，只有两个物理杠杆：
1. **增大分子 $N_{\text{tokens\_per\_step}}$（分摊权重读取）**：Continuous Batching 增大并发 $B$，让一次权重读取同时服务 $B$ 个 Token；
2. **减小分母字节数**：权重量化（FP8/INT4）、GQA/MLA/KV 量化、稀疏 MoE（只激活部分参数权重）。

**投机解码（Speculative Decoding）本质上属于第一条杠杆的“单请求内自构造 Batch”**：草稿小模型快速猜出 $\gamma$ 个候选 Token，目标大模型在 1 次 Forward 中并行验证 $\gamma+1$ 个 Token（把 $M=1$ 变成 $M=\gamma+1$），只读一次大模型权重就期望接受多个 Token！

</details>

3. **DeepSeek MLA 相比 GQA 为什么既能把 KV Cache 压到 68.6 KiB/token，又几乎不掉精度？它的矩阵吸收（Matrix Absorption）发生在 Prefill 还是 Decode 阶段，为什么？**

<details><summary>参考思路与定量要点</summary>

GQA 强行让多个 Query 头共享同一组低容量 Key/Value 投影，损失了头间表达自由度；而 **MLA 是先用共享低秩潜空间 $c_t^{KV}$ 做信息瓶颈压缩，再通过每个头独立的高秩升维矩阵 $W^{UK}_h, W^{UV}_h$ 恢复出完整多头表示**，因此表达能力接近 MHA，存储却比 GQA 更小。

**矩阵吸收主要用在 Decode 阶段**（而非 Prefill）：
- Decode 是 Memory-bound，吸收 $W^{UK}$ 后无需从潜向量解压出完整的 $S$ 个历史 Key（避免高显存占用和额外 HBM 读写），直接用吸收后的 $\tilde{q}_t$ 与紧凑的 $c_j^{KV}$ 点积即可；
- Prefill 是 Compute-bound，若做矩阵吸收反而会增大每 Token 与长序列做 $QK^T$ 时的内积维度（从 $d_{\text{head}}=128$ 涨到 $d_c=512$），增加 4× Attention FLOPs；因此 Prefill 通常直接展开 $K, V$ 走标准 FlashAttention，仅把紧凑的 $c_t^{KV}$ 写入 KV Cache 供后续 Decode 吸收使用！

</details>

4. **既然 Prefill（Compute-bound）和 Decode（Memory-bound）物理特性截然相反，如果把它们混在同一个节点甚至同一个 Step 里跑，会产生什么互相干扰？业界有哪些主流解法？**

<details><summary>参考思路与定量要点</summary>

直接混跑会引发严重的 **Prefill 阻塞 Decode 尾延迟（Generation Stall）**：一条 16K 长度的新 Prompt 进入 Prefill 可能占用整张 GPU 300–500 ms，导致所有正在流畅吐字的并发用户瞬间卡顿 0.5 秒（P99 ITL/TPOT 彻底违约）。

业界两大核心解法：
1. **单机/同实例内：Chunked Prefill（分块预填充）**（Sarathi-Serve / vLLM V1 / SGLang）— 将长 Prompt 切成固定 Token 预算块（如 512 tokens），每步与正在 Decode 的 Token 拼成一个混合 Batch，既稳住了 TPOT，又让 Decode 搭便车白嫖 Prefill 的大 GEMM 算力；
2. **多机集群级：PD 分离（Prefill-Decode Disaggregation）**（DistServe / Splitwise / Mooncake）— 独立部署 Prefill 节点（低 TP、追求高算力）和 Decode 节点（高并发、追求高带宽与大 KV 池），算完 Prefill 后通过 RDMA/NVLink 异步传输 KV Cache 给 Decode 节点，实现 TTFT 与 TPOT 的完全解耦。

</details>

5. **【L2 · 量化细节】KIVI 与 KVQuant 论文揭示了 Key Cache 和 Value Cache 在数值分布上有一个根本不对称性：为什么 Key 应该做 `Per-Channel` 量化，而 Value 应该做 `Per-Token` 量化？**

<details><summary>参考思路与关键要点</summary>

- **Key（沿特征通道分布极端离群）**：实验观察到 Key 张量中存在少量**跨所有 Token 位置持续幅值巨大的固定离群通道（Persistent Channel Outliers）**，如果按 Token 量化，这些离群通道会把整个 Token 的 scale 撑大数十倍导致其余通道精度归零；因此对 Key 沿序列维分组做 **Per-Channel** 量化能精准隔离离群通道。
- **Value（沿通道平稳、沿 Token 存在特定尖峰）**：Value 张量没有固定的通道离群模式，但不同 Token（如 Attention Sink 或关键实体词）幅值差异大，且新生成的 Value 可以随 Token 到达即时独立量化无需缓存等凑齐通道组，因此 **Per-Token** 量化精度最高且流式友好！

</details>

6. **【L2/L3 · 带宽翻转计算】已知 Llama-3-70B（$L=80, n_{\text{kv}}=8, d_h=128$）采用 FP8 权重（`70 GB`）与 FP8 KV Cache（$b=1$），请计算：(a) 每 Token KV Cache 大小；(b) 在多少总上下文 Token 数 $(B \cdot S)_{\text{flip}}$ 时，单步 Decode 读取 KV 的流量会反超读取整套 70B 权重？**

<details><summary>参考思路与精确手算</summary>

- **(a) 单 Token FP8 KV 字节**：

  $$
  c_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 1\;\text{B} = 163,840\;\text{B} = \mathbf{160\;\text{KiB/token}}
  $$

- **(b) 权重/KV 读取翻转临界点**：

  $$
  (B \cdot S)_{\text{flip}} = \frac{70 \times 10^9\;\text{B}}{163,840\;\text{B}} \approx \mathbf{427,246\;\text{tokens}}
  $$

  这意味着在 `32K` 上下文下，只要整机并发达到 `14` 条请求，读取 KV Cache 的 HBM 带宽就已经超过读取整个 70B 模型权重；而在 `4K` 短上下文下，要超过 `106` 条并发请求才会翻转！

</details>

7. **【L3 · Staff 级 3 轮连环架构追问】假设你要为一家拥有 200 万日活的长文档分析与多轮 Coding Agent 平台选型并设计推理 KV 底座（平均上下文 24K、并发波动 5×、硬 SLO：`TTFT <= 1.2s`, `TPOT <= 35ms`），面试官连续追问：**
   - **Turn 1**：备选模型 A 是 70B GQA（$n_{\text{kv}}=8$），备选模型 B 是 671B/37B-active MoE + MLA（$d_c+d_R=576$）。只从每 Token KV 字节、显存容量和单步 Decode 读取字节三项算账，解释为什么长上下文高并发场景下 B 的单 Token 服务成本甚至可能比 A 更低？
   - **Turn 2**：上线后你发现 Agent 每轮调沙箱跑单元测试要等 8 秒，这 8 秒里 24K 的 KV Cache 白白占着 HBM 导致并发减半；如果直接踢掉重算，8 秒后下一轮 TTFT 又飙破 2.5 秒违约——你怎么用分级 KV 存储算清“保留在 HBM vs 异步卸载到 Host DRAM vs 重算”的临界驻留时间？
   - **Turn 3**：如果业务提出明年要支持 128K 超长上下文，在单机 8×H100 节点上哪怕开了 FP8 KV 依然会先撞上 `TPOT <= 35ms` 的带宽墙，你会按什么顺序组合哪些系统与算法手段守住 SLO？

<details><summary>参考思路与 Staff 级三轮连环应答框架</summary>

- **Turn 1（MoE + MLA 的长上下文单位经济性反超）**：
  - 按 FP8（$b=1$）算账：70B GQA 每 Token KV 为 `160 KiB`，每步读取激活权重 `70 GB`；671B/37B MLA 每 Token KV 仅 $61 \times 576 \times 1 = \mathbf{34.3\;\text{KiB}}$（比 70B GQA 还小 **4.66×**！），且每步激活权重仅 `37 GB`（几乎减半！）；
  - 虽然 671B 总权重需要更多卡（如 8 卡 FP8）来装静态参数，但摊到长上下文（24K）高并发单卡上，其 **KV 容量大 4.7× 且每步读权重与读 KV 带宽双双暴降**，在大规模并发稳态下每百万 Token 硬件折旧成本显著反超稠密 70B！
- **Turn 2（工具等待期分级卸载临界时间推导）**：
  - 24K 上下文 FP8 KV（以 70B 为例）体积约 $24576 \times 160\text{ KiB} \approx 3.75\text{ GiB}$；经 PCIe Gen5（双向 ~45 GB/s）异步卸载到 Host DRAM 与回载单程仅需 `~83 ms`，而重算 24K Prefill 在单卡上需 `~1.8–2.5 s`（慢 **20×+**）！
  - 因此只要工具停顿时间 $T_{\text{tool}} > 2 \times T_{\text{pcie\_transfer}}$（约 `0.2 s`）且 HBM 水位高于阈值（如 `75%`），通过 **LMCache / Mooncake / Continuum** 在调用工具瞬间立刻将 KV 异步卸载到廉价的 1 TB Host DRAM，腾出 HBM 给活跃解码请求，工具返回前 100 ms 预取回显存——既不丢 HBM 并发，又把热轮 TTFT 死压在 `< 200 ms`！
- **Turn 3（128K 超长上下文守住 `TPOT <= 35 ms` 组合拳）**：
  - ① **精度与硬件底层**：全链路 **FP8 权重 + FP8 KV Cache** + **FlashDecoding / FlashInfer Split-KV** 吃满 HBM3 带宽；
  - ② **跨卡切分 KV 读取带宽**：利用 **TP=8 + Context Parallelism / Distributed Decode** 把 128K 的单条 KV 均匀切到 8 张卡并行读（有效 KV 带宽暴涨 8×，从 2.85 TB/s 推到 ~22 TB/s！）；
  - ③ **架构与稀疏演进**：采用 **PD 分离**把 128K 巨型 Prefill 彻底隔离出 Decode 池，并在超长上下文基座选型上引入硬件对齐稀疏注意力（如 **DeepSeek NSA / Quest 页级 Top-K 稀疏加载**），把每步 Decode 读取的 KV 字节再砍 4×–8×！

</details>
