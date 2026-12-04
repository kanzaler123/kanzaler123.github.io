---
id: data-pipeline-stability
title: 训练数据管线与稳定性
titleEn: Data Pipeline & Stability
stage: 算子显存层
stageEn: Kernels & Memory
stageOrder: 1
order: 4
prereqs: []
crossPrereqs: [mini-llm-train-gen]
status: todo
deliverable: 实现 Sequence Packing 与跨文档块对角因果掩码、Loss Spike/z-loss 检测及 Chinchilla 算力规划器
---

# 训练数据管线与稳定性

> **为什么要学**：很多人以为大模型训练的成败只看算子多快、集群多大，但真实百亿/千亿预训练现场最常见的三大烧钱灾难往往出在<strong>“喂数据—稳梯度—定规模”</strong>这条隐形生命线上：① 朴素填充（Padding）把 70% GPU 算力浪费在算 `0` 上，或粗暴拼接引发跨文档注意力串味；② 跑了两周的训练在第 38,000 步突发 **Loss Spike / NaN** 功亏一篑；③ 算力预算敲定时选错参数量 $N$ 与数据量 $D$ 配比，上线后推理账单贵出 5 倍。本节一次性打通预训练数据管线、数值稳定护栏与 Scaling Laws 算力规划。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：大规模预训练要同时守住三道底线——把短文本严丝合缝塞满 GPU 显存且互相隔绝不串味（**Sequence Packing + 块对角掩码**）、给发飙的 Logits 和梯度装上自动泄压阀（**QK-Norm + z-loss + Spike 熔断**）、以及在开机前就用数学算出“造多大尺寸、喂多少书最划算”（**Chinchilla & 推理感知 Scaling Laws**）。
- **生活类比**：
  - **Sequence Packing + 块对角因果掩码**：把长短不一的快递盒装进固定尺寸的集装箱（例如 8192 长度）。朴素 Padding 是“一个盒子独占一整个集装箱，剩下 75% 塞满空气”；直接拼箱不加隔板则会让两家包裹串味（文档 B 偷看文档 A）；**Packing + 块对角掩码 + 位置清零** 则是“把多个包裹严密拼箱塞到 99% 满，并在每两个包裹间立起不透明隔板”。
  - **z-loss 与 QK-Norm**：Cross-Entropy 就像一个只看“海拔差”的温度计——就算所有分数同时飘到 $+500$ 也不影响概率比值，但低精度浮点数（BF16）在高海拔会瞬间失真爆表；**z-loss** 就像一根柔和的橡皮筋，始终把分数均值拉回 $0$ 附近的安全精度区。
  - **Chinchilla vs 推理过训（Over-training）**：开餐厅时如果只算“一次性培训厨师的费用”，Chinchilla 告诉你厨师脑容量（$N$）和菜谱量（$D$）按 $1:20$ 配比最省钱；但如果未来一年每天要服务百万食客（推理），哪怕花 $10\times$ 培训费把小个子厨师（8B）练到大师水准，长远账本也比雇大块头厨师（70B）便宜得多！
- **16 行零依赖可跑玩具**（直观对比 Padding vs Packing 利用率 + 估算 Chinchilla 最优配比）：

```python
# 1. 朴素 Padding vs Best-Fit Sequence Packing 有效算力对比
docs = [120, 480, 95, 310, 620, 180, 240, 410]
L_max = 1024
pad_eff = sum(docs) / (len(docs) * L_max)
bins = []
for d in sorted(docs, reverse=True):
    fit = [(cap - d, i) for i, cap in enumerate(bins) if cap >= d]
    if fit: bins[min(fit)[1]] -= d
    else: bins.append(L_max - d)
pack_eff = sum(docs) / (len(bins) * L_max)
print(f"Padding 利用率 = {pad_eff:.1%} ({len(docs)} 槽) -> Packing 利用率 = {pack_eff:.1%} ({len(bins)} 槽, 提速 {len(docs)/len(bins):.2f}x!)")

# 2. Chinchilla 算力最优配比 (C = 6ND, D_opt ≈ 20 * N_opt)
C = 1e23  # 约 1000 张 H100 跑 ~1.2 天有效算力 (1e23 FLOPs)
N_opt = (C / (6 * 20)) ** 0.5
D_opt = 20 * N_opt
print(f"算力 C={C:.1e} FLOPs -> Chinchilla 最优: N≈{N_opt/1e9:.1f}B 参数, D≈{D_opt/1e9:.1f}B Tokens")
```

- **进入本节前记住这 3 个词**：
  1. **块对角因果掩码（Block-Diagonal Causal Mask）**：拼箱（Packing）必配的文档隔离墙与 RoPE 位置重置，消灭 70% Padding 浪费且零跨文档泄露；
  2. **Logit z-loss 与 QK-Norm**：稳住 BF16/FP8 大规模训练数值动态范围、压制 Loss Spike 的两大轻量级核心护栏；
  3. **推理感知过训（Inference-Optimal Over-training）**：打破 Chinchilla $D \approx 20N$ 教条，用更多训练数据换取线上小模型的十倍推理红利。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：做 Sequence Packing 只要在两篇文档中间插一个 `<eos>` Token 拼起来就行，模型自己会学会隔断。 | 仅插 `<eos>` 不加**块对角因果掩码**仍会让文档 B 关注文档 A（跨文档污染），且不重置 `position_ids` 会让排在槽位尾部的短文档顶着 7000+ 的超长 RoPE 位置下标训练！同时还会错失 FlashAttention `varlen` 把计算量从 $O(L_{\max}^2)$ 砍至 $O(\sum \ell_k^2)$ 的数倍加速。 |
| **误区 2**：加 Output z-loss 破坏了 Cross-Entropy 的平移不变性，会拉低模型的真实预测准确率。 | z-loss 权重极小（$\lambda_z \approx 10^{-4}$），在 $\log Z \approx 0$ 附近几乎零惩罚；它只会在 Logits 无约束飘向 $+50/+100$ 击穿 BF16 的 7-bit 尾数精度前把重心温柔拉回零点，反而大幅提升大规模训练收敛质量与学习率容忍度。 |
| **误区 3**：Llama-3 8B 训了 15T Tokens（$D/N=1875$），说明 Chinchilla 的 $D \approx 20N$ Scaling Law 已经过时甚至被推翻了。 | Chinchilla 从未被推翻——它精确给出了**纯训练算力固定 $C=6ND$** 下的最优解；Llama-3/Qwen 优化的是**全生命周期算力 $6ND + 2ND_{\text{infer}}$**，在海量线上推理的摊薄下，刻意过训小模型才是最优解。 |
| **误区 4**：线上训练检测到 Loss Spike 后，只要继续用普通滑动平均（EMA）平滑曲线，过几步自然就会恢复。 | 如果把突发 `loss = 80.0` 或 `NaN` 混进 EMA 均值/方差更新，瞬间就会污染检测基线导致后续连续发散全部漏报；真正工业级监控必须严格隔离异常步，对单步毛刺执行 Skip-Step，对连续发散自动回滚检查点并跳过坏数据窗口。 |
| **误区 5**：训练集内部已经用 MinHash LSH 去重干净了，所以拿公开题库或线上工单评测的分数一定真实可靠。 | 内部去重挡不住**训练-评测跨集泄露（Contamination）**！同一工单的原始聊天与改写摘要、或评测基准被网页爬虫混入预训练语料，都会导致测试集分数虚高；必须按实体 ID/工单隔离划分，并用精确摘要 + n-gram 近似去污染核验且分别报告全量与去污染子集得分。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

把一次真实的万亿 Token 预训练拆开来看，你会发现计算之外的四大隐形黑洞：

1. **语料脏污与近似重复（Duplicate Memorization）**：原始网页语料（Common Crawl）中存在海量模板页与镜像复刻。未经 **MinHash LSH 模糊去重** 的语料会让模型把宝贵容量浪费在死记硬背重复片段上，实测可令同等 FLOPs 下的下游评测暴跌，且极易引发训练后期记忆过拟合。
2. **Padding 算力黑洞 vs 拼箱串味**：网页文档长度高度偏态（大量 200–800 Token 短文夹杂少数 8K 长文）。若单条样本直接补零到 $L_{\max}=8192$，不仅 GEMM 白算 80% 无效零向量，Self-Attention 还要按 $O(L_{\max}^2)$ 付出平方级代价；但若简单把文档拼接成一条长序列不做掩码隔离，第 2 篇文档的 Token 会关注第 1 篇毫无关系的文本，同时 RoPE 位置编码一路递增，彻底扭曲模型的长程注意力先验。
3. **大规模训练的“幽灵炸弹” — Loss Spike**：在 1B 以下玩具模型里几乎见不到的数值灾难，在 7B–70B+ 配合大 Batch（4M+ Tokens/step）与 BF16 混合精度时频繁爆发：某层注意力分数 $Q K^\top / \sqrt{d_k}$ 突然冲高导致 Softmax 塌缩为 One-Hot（熵崩塌），或者输出头 `lm_head` 的 $\log \sum e^{z_v}$ 漂移出 BF16 有效分辨率，梯度范数瞬间拉爆 $100\times$，如果不及时隔离或回滚就会永久毁掉权重分布。
4. **错误规模配比的巨额沉没成本**：在 $10^{23}\text{–}10^{25}$ FLOPs 预算下，是该训一个 70B 模型喂 1.4T 数据，还是训一个 8B 模型喂 15T 数据？如果不把**上线推理总 Token 消费量 $D_{\text{infer}}$** 放进总成本目标函数，就会陷入“训练看起来省了、线上推理天天亏钱”的陷阱。

```mermaid
flowchart LR
    RAW["万亿级原始语料<br/>(Web / Code / Math)"] --> DEDUP["datatrove 清洗与去重<br/>(URL/启发式过滤 + MinHash LSH)"]
    DEDUP --> PACK["离线分词分片 + Sequence Packing<br/>(Best-Fit 拼箱, 利用率 > 98%)"]
    PACK --> MASK["块对角因果掩码 + RoPE 位置重置<br/>(cu_seqlens / FlexAttention 零串味)"]
    MASK --> STAB["稳定训练护栏<br/>(QK-Norm + Logit z-loss + Spike 自动熔断)"]
    STAB --> SCALE["Scaling Laws 闭环规划<br/>(Chinchilla 20N vs 推理感知过训)"]
```

## 2. 核心原理深挖

### 2.1 万亿级数据清洗与 MinHash LSH 去重数学

工业界预训练数据管线（如 FineWeb / Dolma / DCLM）必须以流式多进程并行处理数十 TB 原始文本，核心瓶颈在**全库近似去重**（朴素两两比较复杂度 $O(M^2)$ 在十亿文档规模下彻底不可行）。

**MinHash + LSH（局部敏感哈希）核心公式**：
1. 将每篇文档切分为 $k$-shingles（如 5-gram 词串）集合 $A, B$，相似度用 Jaccard 系数度量：$s = J(A, B) = \frac{|A \cap B|}{|A \cup B|}$；
2. 对每个文档用 $b \times r$ 个独立哈希函数取最小哈希签名（MinHash 性质：$\Pr[h_{\min}(A) = h_{\min}(B)] = s$）；
3. 将签名分成 $b$ 个波段（Bands），每个波段含 $r$ 行；**只要任意 1 个波段的 $r$ 行完全碰撞，两篇文档就被划入同一候选桶**，碰撞概率为：

   $$
   P(\text{candidate} \mid s) = 1 - \left(1 - s^r\right)^b
   $$

   其跃迁阈值精确位于 $t \approx (1/b)^{1/r}$！例如 FineWeb 取 $b=14, r=8$（112 哈希签名），阈值 $t \approx (1/14)^{1/8} \approx \mathbf{0.72}$：相似度 $0.85$ 的重复页碰撞率高达 $99.6\%$，而相似度 $0.3$ 的无关文档误报率低于 $0.1\%$，整体复杂度从 $O(M^2)$ 压降至 **$O(M)$ 线性扫描**！

### 2.2 Sequence Packing、块对角因果掩码与 RoPE 重置

把变长文档集合 $\{d_1, d_2, \dots, d_m\}$ 装入定长训练序列槽位 $L_{\max}$ 时，工业引擎主要采用两种装箱策略：
- **在线流式拼接（Concat-and-Chunk）**：最简单但会把文档硬切两半；
- **Best-Fit Decreasing (FFD/BFD) 完整文档装箱**：按文档长度降序（或在缓冲区窗口内排序），每次把当前文档塞入“能装下且剩余空间最小”的槽位，可将**完整文档截断率大幅压低**，同时把有效 Token 利用率 $\eta = \frac{\sum |d_k|}{N_{\text{bins}} \cdot L_{\max}}$ 推高至 **$97\% \sim 99.5\%$**。

**确保拼箱后数学 100% 等价于独立文档训练的两大不变量**：
1. **块对角因果注意力掩码（Block-Diagonal Causal Mask）**：给槽位内每个位置标注归属文档号 `doc_ids[i]`（尾部剩余 Padding 标记为 `-1`），位置 $i$ 仅允许关注同文档内的历史位置 $j$：

   $$
   M_{i,j} = \mathbb{I}\!\left(j \le i \;\land\; \text{doc\_ids}[i] = \text{doc\_ids}[j] \;\land\; \text{doc\_ids}[i] \ge 0\right)
   $$

   - 在 CUDA 底层，FlashAttention-2/3 与 PyTorch `FlexAttention` 不再构造占显存的 $L_{\max} \times L_{\max}$ 稠密掩码，而是直接传入累计边界数组 `cu_seqlens = [0, len(d_0), len(d_0)+len(d_1), ...]`，不仅杜绝串味，还把注意力计算量从 $O(L_{\max}^2)$ 骤降到 **$O\!\left(\sum_k |d_k|^2\right)$**（8 篇 1K 短文拼成 8K 槽位时，注意力计算量直接暴降 **$8\times$**！）。
2. **文档级 RoPE 位置编码重置（Per-Doc Position ID Reset）**：每当开启新文档时，`position_ids` 必须归零重算（`[0,1,2, 0,1,2,3, 0,1]`），而不是沿全局下标递增到 8000——否则模型在短文档上会错误地承受超长 RoPE 衰减相位，且无法正确学习文档起始边界！

### 2.3 大规模训练稳定性：QK-Norm、Logit z-loss、Spike 熔断与 WSD 调度

| 稳定性机制 | 针对的底层失效根因 | 数学定义 / 工程做法 | 代表大模型 |
| :--- | :--- | :--- | :--- |
| **QK-Norm** | 注意力点积 $q^\top k / \sqrt{d_k}$ 随权重增长发散，触发 Softmax 熵塌缩与梯度尖峰 | 注意力前对每头 $Q, K$ 独立做 RMSNorm：$\tilde{q}=\text{RMSNorm}(q),\;\tilde{k}=\text{RMSNorm}(k)$ | ViT-22B, Chameleon, Gemma-2, Qwen3 |
| **Output z-loss** | Softmax 平移不变导致 $\log Z = \log\sum_v e^{z_v}$ 漂移出 BF16 有效尾数精度 | 加辅助惩罚 $\mathcal{L}_z = \lambda_z \cdot \mathbb{E}\!\left[(\log \sum_v e^{z_v})^2\right]$（$\lambda_z \approx 10^{-4}$） | PaLM, Chameleon, OLMo-2, DeepSeek |
| **Logit Soft-Capping** | 极端 Logit 冲爆 $\exp(z)$ 或梯度过陡 | $z \leftarrow c \cdot \tanh(z / c)$（如 Attention $c=50$, 词表 $c=30$） | Gemma-2, Grok-1 |
| **EMA Spike 熔断回滚** | 坏数据批次或低精度舍入共振引发 Loss/GradNorm 突发毛刺 | 用健康步维护因果 EWMA $(\mu,\sigma)$；超 $\mu + k\sigma$ 或出现 NaN 时跳过批次或回滚检查点 | PaLM, Llama-3, MegaScale |
| **WSD 学习率调度** | Cosine 强耦合预设总步数 $D$，不利于中途加数据续训或中途切出多档 Scaling 点 | Warmup $\to$ 恒定高峰 Stable $\to$ 短促 Cool-down Decay（如最后 10% 步数退火） | MiniCPM, DeepSeek-V3, OLMo-2 |

**为什么在线检测 Loss Spike 绝不能把异常步本身混进滑动均值/方差？**
这是一个极容易写错的工程细节：如果某一步突然爆出 `loss = 80.0` 或 `NaN`，检测器若盲目把它喂进 `ema_mean = 0.9 * ema_mean + 0.1 * loss`，会瞬间把均值拉偏、方差炸大百倍，导致接下来连续数十步的真实发散全部被“宽容的阈值”放行（甚至全变成 `NaN`）！因此工业监控器必须严格执行<strong>“先因果判定、仅用健康步更新基线统计量”</strong>的隔离逻辑。

### 2.4 Chinchilla Scaling Laws 与推理感知 Over-training 规划

在预训练中，Transformer 单步前向加反向的浮点计算量满足经典近似 $C \approx 6 N D$（其中 $N$ 为非词表活跃参数量，$D$ 为训练总 Token 数）。**Hoffmann et al. (Chinchilla, 2022)** 建立了参数与数据的幂律损失曲面，**Besiroglu et al. (Epoch AI, 2024)** 进一步给出了无舍入偏差的精确复现参数：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad (E=1.8172,\; A=482.01,\; B=2085.43,\; \alpha=0.3478,\; \beta=0.3658)
$$

> **工业坑点提示**：Chinchilla 原论文正文曾将拟合参数粗糙截断为 $\alpha=0.34, \beta=0.28$，直接代入闭式公式会在 $C=5.76\times 10^{23}$ 处偏离至 $D/N \approx 92$；使用 Epoch AI 精修复现参数则精确命中原论文实测的 $N_{\text{opt}} \approx 72\text{B},\; D_{\text{opt}} \approx 1.33\text{T},\; D/N \approx 18.4\text{–}20$！

**固定训练算力 $C = 6ND$ 下的拉格朗日最优闭式解**：
最小化 $L(N, D)$ 约束于 $ND = C/6$，令一阶导数为零得平衡条件 $\alpha A N^{-\alpha} = \beta B D^{-\beta}$，化简直接给出精确闭式公式：

$$
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}, \qquad N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}}
$$

代入精确复现常数得 $\frac{\beta}{\alpha+\beta} \approx 0.513,\; \frac{\alpha}{\alpha+\beta} \approx 0.487$，在 $10^{22}\text{–}10^{25}$ FLOPs 区间内最优配比稳定落在 **$D_{\text{opt}} / N_{\text{opt}} \approx 18\text{–}20\text{ Tokens/Param}$**！

**超越 Chinchilla — 推理感知总成本规划（Sardana et al., ICML 2024）**：
如果模型训练完毕后将服务 $D_{\text{infer}}$ 个线上推理 Token（每 Token 推理计算量约 $2N$ FLOPs），则全生命周期总算力账本变为：

$$
C_{\text{total}}(N, D) = \underbrace{6 N D}_{\text{训练算力}} + \underbrace{2 N D_{\text{infer}}}_{\text{线上总推理算力}} \qquad \text{s.t.}\;\; L(N, D) = L_{\text{target}}
$$

在同等目标损失 $L_{\text{target}}$ 下，把模型参数 $N$ 缩小并用更长数据 $D(N) = \left(\frac{B}{L_{\text{target}} - E - A/N^\alpha}\right)^{1/\beta}$ **刻意过训（Over-train）**，虽然让训练算力 $6ND$ 略微上升，却让海量线上推理算力 $2N D_{\text{infer}}$ 线性大降！这正是现代开源主力全面突破 $20N$ 的第一性原理：

| 模型 | 活跃参数 $N$ | 训练数据 $D$ | Token/参数比 ($D/N$) | 策略定位 |
| :--- | :---: | :---: | :---: | :--- |
| **GPT-3 (2020)** | 175B | 0.3T | $1.7\times$ | 严重欠训（早期大参数时代） |
| **Chinchilla (2022)** | 70B | 1.4T | **$20\times$** | 纯训练算力最优基准线 |
| **Llama-3 8B (2024)** | 8B | 15T | **$1875\times$** | 极致推理感知过训（小模型扛大并发） |
| **DeepSeek-V3 (2024)** | 37B (总 671B) | 14.8T | **$400\times$** (按活跃参数) | MoE 稀疏低推理开销 + 万亿级充分过训 |

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

让我们把预训练管线中三大核心环节——**MinHash 去重**、**Sequence Packing 注意力算力节省** 与 **Chinchilla vs 推理过训盈亏平衡点**——全部用真实数字算穿：

1. **手算一：FineWeb 级 MinHash LSH 碰撞曲线（$b=14$ 波段 × $r=8$ 行 = 112 签名）**
   - 跃迁阈值：$t \approx (1/b)^{1/r} = (1/14)^{1/8} \approx \mathbf{0.719}$；
   - 两篇无关网页（Jaccard $s = 0.30$）：$P = 1 - (1 - 0.30^8)^{14} = 1 - (1 - 6.56\times 10^{-5})^{14} \approx \mathbf{0.092\%}$（几乎零误杀！）；
   - 两篇高相似模板/镜像页（Jaccard $s = 0.85$）：$P = 1 - (1 - 0.85^8)^{14} = 1 - (1 - 0.2725)^{14} \approx \mathbf{98.8\%}$（高召回精准捕获！）。

2. **手算二：8 篇 1,024-Token 文档装进 $L_{\max}=8192$ 槽位的三种做法对比**
   - **做法 A（朴素 Padding，8 条独立槽位各补 7,168 个零）**：有效 Token 利用率仅 **$12.5\%$**；GEMM 多算 $8\times$ 无用功；Attention 成对交互总数 = $8 \times 8192^2 = \mathbf{536.9\text{M}}$；
   - **做法 B（粗暴拼接不加块对角掩码，1 条 8K 槽位）**：有效利用率 100%，但产生大量跨文档脏注意力，且 Attention 交互数 = $1 \times 8192^2 = \mathbf{67.1\text{M}}$；
   - **做法 C（Sequence Packing + `cu_seqlens` 块对角因果掩码 + RoPE 重置）**：有效利用率 **100%**、零跨文档泄露，且 Attention 交互数仅 $8 \times 1024^2 = \mathbf{8.39\text{M}}$——相比做法 B 再省 **$8\times$ 注意力算力**，相比做法 A 狂省 **$64\times$ 注意力算力**！

3. **手算三：Chinchilla 最优 70B vs 推理过训 14B 的商业盈亏平衡线**
   - 假设目标验证集 Loss 锁定在 Chinchilla 70B 水平（$N_1=70\text{B}, D_1=1.4\text{T}$）：
     - **方案 1（70B Chinchilla）**：训练算力 $C_{\text{train},1} = 6 \times 70\text{B} \times 1.4\text{T} = \mathbf{5.88 \times 10^{23}\text{ FLOPs}}$；每服务 $1\text{T}$ 线上推理 Token 耗算力 $2 \times 70\text{B} \times 1\text{T} = \mathbf{1.40 \times 10^{23}\text{ FLOPs}}$；
     - **方案 2（14B 过训模型，$D_2=9.5\text{T}$ 达到同等 Loss）**：训练算力 $C_{\text{train},2} = 6 \times 14\text{B} \times 9.5\text{T} = \mathbf{7.98 \times 10^{23}\text{ FLOPs}}$（训练多花 **35.7%** 算力！）；但每服务 $1\text{T}$ 线上推理 Token 仅耗 $2 \times 14\text{B} \times 1\text{T} = \mathbf{0.28 \times 10^{23}\text{ FLOPs}}$（单 Token 推理成本暴降 **$5\times$**！）；
   - **求全生命周期盈亏平衡推理量 $D_{\text{infer}}^*$**：

     $$
     5.88 + 1.40 \cdot D_{\text{infer}}^* = 7.98 + 0.28 \cdot D_{\text{infer}}^* \;\Longrightarrow\; D_{\text{infer}}^* = \frac{2.10}{1.12} \approx \mathbf{1.875\text{T Tokens}}
     $$

   - 对一个日均消耗 100B 推理 Token 的上线模型来说，**仅仅上线 19 天就能彻底回本**，随后整年省下近 **80% 的推理 GPU 集群账单**！

### 2.6 数据管线、稳定性护栏与规模规划决策树及权衡矩阵

```mermaid
flowchart TD
    START["大规模预训练开机前设计"] --> Q1{"语料准备阶段: 文本长度偏态且含大量网页模板?"}
    Q1 -->|"是"| PIPE["datatrove 四阶段 MinHash LSH 去重<br/>+ Best-Fit Packing + cu_seqlens 块对角掩码 + RoPE 重置"]
    PIPE --> Q2{"训练数值护栏: 模型 >= 7B 或使用 FP8/大 Batch?"}
    Q2 -->|"是"| STAB["必配 QK-Norm + Output z-loss (1e-4)<br/>+ 因果隔离 EWMA Spike 熔断 + 确定性断点 DataLoader"]
    Q2 -->|"小模型实验 (<1B)"| BASE["标准 Pre-RMSNorm + GradClip 1.0 + 监控 GradNorm/MaxLogit"]
    STAB --> Q3{"模型上线生命周期推理量 D_infer 是否远大于 20N?"}
    BASE --> Q3
    Q3 -->|"是 (开源基座 / 高并发 API)"| OVER["推理感知过训 (100N - 1500N) + WSD 学习率调度<br/>随时支持中途 Cool-down 产出多版本"]
    Q3 -->|"否 (一次性科研探索 / 固定算力刷榜)"| CHIN["Chinchilla 算力最优配比 (D ≈ 20N)<br/>先用小模型 IsoFLOPs + muP 锁定最优超参"]
```

| 稳定性 / 调度组件 | 额外算力开销 | 解决的核心隐患 | 典型参数配置 | 工程注意事项 |
| :--- | :---: | :--- | :--- | :--- |
| **QK-Norm** | $< 0.5\%$ | Attention Logit 发散与 Softmax 熵塌缩 | Head-dim RMSNorm | 几乎零代价，现代 7B+ 模型标配（Gemma-2/Qwen3） |
| **Output z-loss** | $< 0.1\%$ | BF16 输出层 $\log Z$ 高海拔精度漂移 | $\lambda_z = 10^{-4}$ | 仅惩罚 $(\log \sum e^{z_v})^2$，不伤收敛精度 |
| **Logit Soft-Capping** | $\sim 1\%\text{–}2\%$ | 极端尖峰引爆指数梯度 | Attn $c=50$, Head $c=30$ | 需 FlashInfer/FA 自定义 Variant 融合避免额外 HBM 读 |
| **WSD 调度** | $0\%$ | Cosine 锁死总步数无法中途加料续训 | 85% Stable + 15% Decay | 冷却期可混入高质量数学/代码数据大幅抬升最终指标 |
| **因果 EWMA Spike 检测** | $0\%$ | 坏数据批次引发 Loss/GradNorm 发散 | 阈值 $\mu + 4\sigma$ | **严禁异常步回写均值/方差**，连续报警自动回滚跳批 |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：Sequence Packing 上线后吞吐狂涨 3.4×，但长上下文检索评测（NIAH）离奇暴跌 28%！
- **现场症状**：团队将 7B 预训练从 Padding 升级为 Best-Fit Packing + FlashAttention `cu_seqlens`，Token 利用率从 29% 飙到 98.6%，单步速度飞涨，Training Loss 看起来也正常下降；直到中期评测才发现 4K–8K 长程大海捞针（Needle-in-a-Haystack）断崖下跌 28%。
- **排查根因**：核对数据加载器与 RoPE 模块发现——他们正确传了 `cu_seqlens` 给 FlashAttention 做好了跨文档掩码隔离，却**忘了重置每篇拼接文档的 `position_ids`**！代码直接传入全局 `torch.arange(8192)`，导致大量 500-Token 短文获得了 `[6000..6500]` 的虚假高位 RoPE 旋转角，严重扭曲了长距离相对位置的注意力衰减模式。
- **根治方案**：① 在 Packing 构建器中同步产出分段归零的 `position_ids`（`[0..len(d0)-1, 0..len(d1)-1, ...]`）并传入 `flash_attn_varlen_func` 与 RoPE；② 在单元测试中加入不变量断言：**单篇文档独立前向的输出与它被塞在 8K 槽位末尾的输出，最大绝对误差必须 `< 1e-4`**！

#### 事故二：32B 预训练在第 24,100 步突发 Loss Spike，自动监控却全程静默，白烧 400 步价值 \$180K 算力！
- **现场症状**：千卡集群半夜在第 24,100 步遭遇一个含异常重复二进制乱码的分片，Loss 从 `1.82` 飙升至 `11.4` 随后跌回 `2.95` 再也降不回 `1.82`；值班监控器竟只在 24,100 步闪了一下提示，之后 400 步全程“绿色健康”。
- **排查根因**：打开监控脚本发现致命 Bug——检测逻辑写了 `is_spike = loss > ema + 4 * std` 之后，**无条件执行了 `ema = 0.9 * ema + 0.1 * loss` 与方差更新**！第 24,100 步的 `11.4` 直接把 `ema` 拉高到 `2.78`、`std` 炸大到 `2.8`，致使后面一直停在 `2.95` 的永久性模型损伤完美落进“正常区间”。
- **根治方案**：① 严格落实**因果隔离统计**：只要判定为 Spike 或 `NaN/Inf`，绝不更新健康基线 `(ema, var)`；② 接入 `torchtitan` 式确定性可回滚 DataLoader，一旦连续 3 步触发 Spike 或 `grad_norm > 10 * ema_grad`，自动回滚到前一个健康 Checkpoint 并跳过触发前 100 步的脏分片范围。

#### 事故三：内部客服模型自测正确率飙到 91%，灰度上线后真实用户满意率却只有 62%！
- **现场症状**：团队先对 500 万条历史工单做了 MinHash LSH 去重，再按消息粒度随机 95/5 切分训练集与验证集，训完后验证集一举拿下 91% 高分，结果全量灰度口碑崩盘。
- **排查根因**：按消息粒度切分让**同一通客诉工单的多轮对话和坐席改写摘要**同时落进了训练集与测试集！虽然表面文字略有差异逃过了精确哈希，但核心答案早已被模型死记硬背。
- **根治方案**：① 强制按<strong>业务实体/原始工单 ID（Group Split）</strong>与<strong>时间切分（Temporal Split）</strong>构造绝对隔离的冻结测试集；② 引入上游 `lm-evaluation-harness` 级 n-gram 跨集去污染审计，验收报告强制双栏并列披露“全量得分”与“严格去污染子集得分”。

## 3. 工程实战与最小可运行代码

下面这段纯 CPU PyTorch 脚本将验证两个最容易在生产中踩坑的关键不变量：① **块对角因果掩码**确保修改文档 A 丝毫不影响文档 B 的注意力输出（绝对误差为 `0.0`）；② **Output z-loss** 在不改变预测概率的前提下，把高海拔漂移的 Logits 稳稳拉回零点附近：

```python
# save as: packing_mask_and_zloss_demo.py
import torch
import torch.nn.functional as F


def block_diag_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
    L, D = q.shape
    idx = torch.arange(L)
    # 块对角因果掩码: j <= i 且同属有效文档
    mask = (idx[None, :] <= idx[:, None]) & (doc_ids[:, None] == doc_ids[None, :]) & (doc_ids[:, None] >= 0)
    scores = (q @ k.T) / (D ** 0.5)
    scores = scores.masked_fill(~mask, float("-inf"))
    # Padding 行全为 -inf 时 softmax 用 nan_to_num 清零
    probs = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
    return probs @ v


if __name__ == "__main__":
    torch.manual_seed(0)
    # 拼箱: Doc 0 (长度 3) + Doc 1 (长度 4) + 1 个 Padding (-1)
    doc_ids = torch.tensor([0, 0, 0, 1, 1, 1, 1, -1])
    q, k, v = torch.randn(8, 16), torch.randn(8, 16), torch.randn(8, 16)
    out1 = block_diag_attention(q, k, v, doc_ids)

    # 剧烈篡改 Doc 0 的 K/V，验证 Doc 1 输出丝毫不受影响！
    k2, v2 = k.clone(), v.clone()
    k2[:3] *= 50.0; v2[:3] += 100.0
    out2 = block_diag_attention(q, k2, v2, doc_ids)
    leak = (out1[3:7] - out2[3:7]).abs().max().item()
    print(f"块对角掩码隔离验证: 篡改 Doc 0 后 Doc 1 最大输出漂移 = {leak:.2e} (严格 0 泄露!)")

    # 验证 z-loss 把漂移的 logits (+25 偏置) 拉回安全数值区，同时 CE 保持不变
    logits = (torch.randn(16, 128) + 25.0).requires_grad_(True)
    targets = torch.randint(0, 128, (16,))
    ce = F.cross_entropy(logits, targets)
    log_z = torch.logsumexp(logits, dim=-1)
    z_loss = 1e-4 * (log_z ** 2).mean()
    (ce + z_loss).backward()
    print(f"漂移前 mean(log Z)={log_z.mean().item():.2f} | CE={ce.item():.3f} | z_loss={z_loss.item():.4f} | 梯度均值={logits.grad.mean().item():.6f} (>0 拉低漂移!)")
```

### 把考试题和训练资料分开

MinHash 能筛出疑似重复文档。即使训练集内部已经去重，同一工单的聊天记录和改写摘要仍可能分别进入训练集和测试集。先为每份记录保存来源、原始工单号、内容摘要值和清洗规则版本，按工单而非按消息划分集合。切片和改写继承原工单的集合。冻结一份评测清单，随后新收的线上难例可以进入下一轮训练。

**练习。** 工单 A 的两条记录是「钱已经扣了但订单没付」和「扣款成功、订单仍未支付」；工单 B 是另一位用户的相似故障。若 A 的原文在训练集而其摘要在测试集，先把 A 的两条归入同一集合。B 与 A 有相似措辞，但可能是独立事件，需保留来源并复核，不能只看相似度就删除。对跨集的完整内容摘要值做精确匹配，再抽查近似匹配的误报及漏报。

假设十道题答对八道，其中三道与训练工单重合且全答对。全量成绩是 8/10，剩余题是 5/7，报告时保留两个分母。这个差值提示分数对样本重合敏感；是否背过某个答案还需更多证据。把训练清单、评测清单和处理代码版本一起保存，换模型时复用同一组独立题。[评测去污染的上游做法](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md)

**预期定量输出对照表（`packing_mask_and_zloss_demo.py` 与 8K 预训练管线基线）**：

| 验证维度 | 基准 / 错误做法 | 工程正确做法 | 预期定量观测值 |
| :--- | :--- | :--- | :--- |
| **跨文档注意力泄露** | 直接拼接不加块对角掩码 | `doc_ids` 块对角因果掩码 | 篡改 Doc 0 后 Doc 1 输出漂移从 `> 1.5` 降至严格 **`0.00e+00`** |
| **Best-Fit Packing 利用率** | 独立 Padding 到 `L_max=1024` | BFD 拼箱 + `cu_seqlens` | 有效 Token 利用率从 **`30.0%`** 跃升至 **`80%–98.5%`**，速度提 **$2.6\times\text{–}3.5\times$** |
| **Output z-loss 拉回力** | 仅用标准 CE（Logits 偏置 `+25`） | `CE + 1e-4 * (log Z)^2` | `CE` 几乎不变，`logits.grad.mean() > 0` 持续产生温和负向拉回梯度 |
| **因果 Spike 检测隔离** | 异常步混入 EMA 更新 | 仅健康步更新 `(mu, sigma)` | 突发 `80.0` 或 `NaN` 后基线纹丝不动，连续发散 100% 持续报警 |

**预训练数据管线与稳定性上线前 8 项工程检查清单**：
1. 语料清洗流水线必须固化版本号与分片哈希清单，确保 MinHash LSH 去重后按工单/来源做好训练-评测集严格去污染；
2. 对 Sequence Packing 写死端到端不变式单测：**单篇文档独立运行 vs 塞入拼箱槽位末尾，输出与梯度误差均 `< 1e-4`**（同时检验块对角掩码与 RoPE `position_ids` 重置）；
3. 核对 Padding Token（`doc_ids == -1`）在损失函数里严格设置 `ignore_index=-100` 且在全遮罩注意力行不触发 `(-inf)-(-inf)=NaN`；
4. 7B+ 模型或 FP8 训练默认开启 **QK-Norm** 与 **Output z-loss ($\lambda_z \approx 10^{-4}$)**，并在监控面板记录每层 `max_attention_logit` 与 `mean(log Z)`；
5. 线上 Loss Spike 监控器严格执行“先因果判定、仅健康步更新统计量”，并配通自动 Skip-Step / 回滚跳过坏分片的恢复链路；
6. 采用确定性可断点续读的分布式 DataLoader（如 `torchtitan` stateful dataloader），演练节点宕机重启后 **0 重复、0 跳读样本**；
7. 启用 **WSD（Warmup-Stable-Decay）** 学习率调度以保留随时扩数据续训与多档冷却切分能力，避免 Cosine 锁死总步数；
8. 开机前先用小代理模型跑 **IsoFLOPs + $\mu$P** 验证缩放斜率，再结合业务预期推理量 $D_{\text{infer}}$ 核算 $6ND + 2ND_{\text{infer}}$ 锁定最终 $(N, D)$。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`huggingface/datatrove`**（万亿级 FineWeb 清洗引擎）、**`stanford-cs336/assignment3-scaling`**（IsoFLOPs 与 $\mu$P 算力规划实战）、**`pytorch/torchtitan`**（原生确定性续读与 FlexAttention 块对角掩码）以及 **Chinchilla / Wortsman / Sardana** 三大奠基论文合流，可以提炼出大规模预训练的**三条第一性原理定律**：
1. **有效信息密度决定算力天花板（Data Quality & Packing Law）**：算力固定时，去重过滤决定“每 Token 的有效信息熵”，Sequence Packing + `cu_seqlens` + RoPE 重置决定“物理 FLOPs 中有多少比例花在真实有效 Token 上而非 Padding 空气上”——两者叠加往往带来比底层算子微调更大数量级的端到端收益；
2. **动态范围失控是万卡稳定性总根源（Numerical Stability Law）**：无论是 Attention 熵塌缩（靠 **QK-Norm** 稳住）还是词表 Logit 高海拔漂移（靠 **z-loss** 拉回），本质都是在 BF16/FP8 低尾数位硬件上把激活与梯度死锁在高精度安全区，再配合因果隔离监控与 WSD 退火兜底；
3. **Scaling Law 永远服从全生命周期目标函数（Lifecycle Economics Law）**：纯训练预算 $6ND$ 导出 Chinchilla $20N$ 基准，加上推理算力 $2ND_{\text{infer}}$ 导出百倍过训小模型路线，而在开机前用 $<1\%$ 算力跑 IsoFLOPs 小模型外推则是避免千万美元盲赌的唯一科学护栏。

### 4.2 标杆源码与公开课深度拆解

1. **`huggingface/datatrove`（工业级万亿 Token 数据清洗框架，FineWeb 幕后引擎）**：
   - **核心路径**：`src/datatrove/pipeline/dedup/minhash.py`（四阶段分布式 MinHash：`MinhashDedupSignature` $\to$ `MinhashDedupBuckets` $\to$ `MinhashDedupCluster` $\to$ `MinhashDedupFilter`）、`src/datatrove/pipeline/filters/`（Gopher/C4/FineWeb 质量过滤器）与 `src/datatrove/pipeline/tokens/tokenizer.py`（流式直接产出定长 `.ds` 二进制分片供训练器零开销 `mmap` 读取）。
   - **工程洞见**：`datatrove` 把 PB 级语料处理彻底解耦为无状态分片流水线（每个 Worker 仅需极低内存即可处理单个 Parquet 分片），并在最后一步把分词、洗牌与分片边界索引一次性固化，避免训练集群 GPU 在线实时分词抢占 CPU 算力。

2. **`stanford-cs336/assignment3-scaling`（斯坦福 CS336 公开课 Scaling Laws 实战范式）**：
   - **核心方法论 — IsoFLOPs 实验设计**：在固定算力预算 $C_i \in \{10^{18}, 10^{19}, 10^{20}\}$ 下扫描多组 $(N, D)$ 组合，对每条等算力曲线拟合二次谷底 $(N^*(C_i), D^*(C_i))$，再在对数坐标下做线性回归反推外推指数 $a = \frac{\beta}{\alpha+\beta}$ 与 $b = \frac{\alpha}{\alpha+\beta}$；配合 **$\mu$P（Maximal Update Parametrization）** 将小代理模型上调优好的最优学习率零成本迁移到百亿大模型，用不到 1% 的探路算力锁定主力训练配方！

3. **`pytorch/torchtitan`（PyTorch 原生大规模预训练参考实现）**：
   - **核心路径**：`torchtitan/components/dataloader.py`（基于 `torchdata` 的可中断精确断点恢复流式加载器，确保故障重启后 **0 重复样本、0 跳读样本**）、`torchtitan/models/llama3/`（集成 `FlexAttention` 块对角文档掩码 + 可选 `QK-Norm` + 分布式 `grad_norm` 监控与 `loss` 聚合）。
   - **工程取舍**：用 `FlexAttention` 把 `doc_ids[q] == doc_ids[kv] & q >= kv` 编译成零稠密掩码的融合块稀疏内核，免除了维护多套手写 CUDA 变长接口的负担，并原生兼容 `torch.compile` 与 FSDP2。

### 4.3 核心论文精要与复现桥梁

- ***Training Compute-Optimal Large Language Models* (Hoffmann et al., NeurIPS 2022, Chinchilla)**：推翻 Kaplan 等人“参数量增速远快于数据量”的早期结论，通过三种独立拟合路径（固定模型、IsoFLOPs、联合参数曲面）确立了 $N_{\text{opt}} \propto C^{0.5},\; D_{\text{opt}} \propto C^{0.5}$（$D \approx 20N$）的黄金基准（经 Epoch AI 2024 无舍入复现参数校正后精确吻合）。
- ***Small-scale Proxies for Large-scale Transformer Training Instabilities* (Wortsman et al., ICLR 2024)**：系统揭示了学习率敏感度与 **Attention Logit 增长 / Output Logit 漂移** 在小模型即可复现的早期信号，定量证实 **QK-Norm + z-loss** 联合使用可让模型容忍高 $2\times\text{–}4\times$ 的学习率且彻底抚平 Loss Spike。
- ***Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws* (Sardana et al., ICML 2024)**：首次将上线推理总需求 $D_{\text{infer}}$ 显式纳入全生命周期算力约束 $C_{\text{total}} = 6ND + 2ND_{\text{infer}}$，严格从数学上解释了 Llama-3 / Gemma / Qwen 为何选择百倍级过训小模型。
- ***MiniCPM / OLMo-2 WSD 实践（Hu et al., COLM 2024 / AI2 2025）***：证实 **Warmup-Stable-Decay（WSD）** 在保持平台期持续训练的同时，只需在最后 10% 冷却期混入高质数据退火即可追平甚至反超 Cosine 调度，使“单次大训练衍生多档检查点 + 随时追加语料续训”成为 2025–2026 大模型预训练默认范式。
- **单卡本地复现桥梁**：在单张消费级 GPU 上用 30M/60M 迷你 GPT 即可完整复现两项论文级核心实验：① 固定 $C \in \{10^{16}, 3\times 10^{16}, 10^{17}\}$ FLOPs 画出 3 条 IsoFLOPs 抛物线并拟合 $N^*(C)$ 斜率；② 故意将学习率拉高到临界边缘，对比“裸 Pre-LN”vs“QK-Norm + z-loss”的 Loss Spike 频次与 $\log Z$ 漂移轨迹。

### 4.4 融通溯源速查

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `huggingface/datatrove` | 分布式四阶段 MinHash LSH 去重、启发式过滤与预分词分片落地 | [GitHub: huggingface/datatrove](https://github.com/huggingface/datatrove) |
| 公开课实战 | `stanford-cs336/assignment3-scaling` | IsoFLOPs 等算力包络线拟合、Scaling 指数外推与算力预算规划 | [GitHub: stanford-cs336/assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling) |
| 标杆源码 | `pytorch/torchtitan` | 确定性断点续读 DataLoader、FlexAttention 块对角掩码与稳定性指标监控 | [GitHub: pytorch/torchtitan](https://github.com/pytorch/torchtitan) |
| 核心论文 | **Chinchilla** (2022) · **Wortsman et al.** (ICLR 2024) · **Beyond Chinchilla** (ICML 2024) | $C=6ND$ 闭式最优解、QK-Norm+z-loss 稳定性规律、推理感知过训模型与 WSD 调度 | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) · [arXiv:2309.14322](https://arxiv.org/abs/2309.14322) · [arXiv:2401.00448](https://arxiv.org/abs/2401.00448) |
| 跨节点衔接 | 上下游关联专题 | 从零训练闭环、下一代 Blackwell FP4 稳定性挑战与万卡集群故障容错恢复 | [mini-llm-train-gen](/notes/00b-llm-from-scratch/mini-llm-train-gen/) · [blackwell-cute-fp4](/notes/04-ai-infra-advanced/blackwell-cute-fp4/) · [cluster-net-fault-k8s](/notes/04-ai-infra-advanced/cluster-net-fault-k8s/) |

## 5. 知识掌握清单
- [ ] `[L1]` 能解释朴素 Padding、粗暴拼接与 Sequence Packing + 块对角掩码三者在算力利用率与语义隔离上的本质区别
- [ ] `[L1]` 能说出 QK-Norm、Output z-loss 与梯度裁剪各自针对的数值失效环节
- [ ] `[L1]` 能说清 Chinchilla $D \approx 20N$ 与 Llama-3 百倍过训并不矛盾，本质在于优化目标函数是否包含推理成本 $2ND_{\text{infer}}$
- [ ] `[L2]` 能用 $P(\text{match}) = 1 - (1 - s^r)^b$ 计算 MinHash LSH 的模糊去重碰撞概率与跃迁阈值 $t \approx (1/b)^{1/r}$
- [ ] `[L2]` 能实现 Best-Fit Sequence Packing、跨文档块对角因果掩码与文档级 RoPE `position_ids` 重置，并核算 $O(\sum \ell_k^2)$ 注意力加速比
- [ ] `[L2]` 能推导 Output z-loss $\lambda_z (\log \sum_v e^{z_v})^2$ 如何解决 BF16 Logits 高海拔漂移，以及全遮罩 Padding 行的 `NaN` 防护
- [ ] `[L2]` 能实现因果隔离的 EWMA Loss Spike 检测器（绝不让异常步污染基线均值与方差）并设计分级自动回滚策略
- [ ] `[L3]` 能从 $L(N,D)=E+A/N^\alpha+B/D^\beta$ 与 $C=6ND$ 独立推导拉格朗日闭式最优解，并解释原论文参数截断坑点与 Epoch AI 校正
- [ ] `[L3]` 能基于全生命周期成本公式 $6ND + 2ND_{\text{infer}}$ 算出小模型过训相对 Chinchilla 基线的盈亏平衡推理量 $D_{\text{infer}}^*$
- [ ] `[L3]` 能设计端到端防数据泄露（工单/时间分组切分 + 去污染双分母报告）与 WSD + IsoFLOPs/$\mu$P 大模型开机规划方案

## 6. 红灯驱动动手 Kata
> **TDD Kata 快速入口**：
> 1. 先看红灯：`python scripts/run-labs.py --node data-pipeline-stability --mode exercise`
> 2. 补全 `./labs/exercise.py` 中的 5 个核心函数：`pack_sequences_best_fit`、`build_block_diagonal_causal_mask`、`compute_ce_with_z_loss`、`detect_loss_spikes`、`plan_chinchilla_compute`
> 3. 验证绿灯：`python scripts/run-labs.py --node data-pipeline-stability`
> 4. 故障注入演练：`python scripts/run-labs.py --node data-pipeline-stability --mode bugs`（亲手触发无块对角掩码导致的跨文档注意力泄露，以及异常步污染滑动均值导致的漏检事故）
> 5. 核对参考答案：`python scripts/run-labs.py --node data-pipeline-stability --mode solution`

### Kata 输入/输出验证契约

| 目标函数 | 核心输入 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| `pack_sequences_best_fit` | 变长文档长度列表 + `max_len` | 按 BFD 装入最少槽位，每槽总长 $\le L_{\max}$，同步给出有效利用率 $\eta$ |
| `build_block_diagonal_causal_mask` | `doc_ids`（含 `-1` Padding） | 精确满足 $j \le i \land \text{doc}[i] = \text{doc}[j] \land \text{doc}[i] \ge 0$，保证零跨文档泄露 |
| `compute_ce_with_z_loss` | `logits`, `targets`, `z_loss_weight` | 正确计算 CE + $\lambda_z \cdot \text{mean}((\log\sum e^z)^2)$，并在高位偏移下返回正向恢复梯度 |
| `detect_loss_spikes` | 训练损失序列 + 阈值系数 $k$ | 严格因果判定：异常步与 `NaN/Inf` 绝不污染后续滑动均值与方差 |
| `plan_chinchilla_compute` | 算力预算 $C$（及可选 $D_{\text{infer}}$） | 用精确复现常数算出 $(N_{\text{opt}}, D_{\text{opt}})$ 满足 $D/N \approx 18\text{–}20$ 且 $6ND = C$ |

### 进阶挑战（Stretch Challenges）

- **`[S1]` 手写完整 MinHash LSH 近似去重器**：用 5-gram Shingles + $b=14, r=8$ 对 10,000 条含人工改写重复的文本跑去重，实测不同 Jaccard 相似度区间的召回率曲线是否精确贴合 $1 - (1 - s^r)^b$。
- **`[S2]` FlexAttention / `cu_seqlens` 拼箱等价性验证**：用 PyTorch `torch.nn.attention.flex_attention` 写出 `doc_id` 块对角 `score_mod/mask_mod` + 分段归零 RoPE `position_ids`，严格验证 4 篇变长文档拼箱后的前向输出与梯度和各自独立前向误差 $< 10^{-4}$。
- **`[S3]` 全生命周期过训优化器**：基于 Epoch AI 拟合常数写一个数值优化脚本，给定目标验证集 Loss $L_{\text{target}}$ 与未来 1 年预期线上推理量 $D_{\text{infer}}$，自动绘出总成本 $C_{\text{total}}(N)$ 的 U 型曲线并标出最优过训倍比 $D/N$。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 在 Sequence Packing 中，如果忘记构建块对角因果掩码或忘记重置 `position_ids`，分别会导致什么具体问题？**

<details><summary>参考思路与关键要点</summary>

- **漏掉块对角因果掩码**：后一篇文档的 Query 会关注到前一篇毫无关联的文档 Key/Value，产生严重的跨文档上下文污染（Cross-Document Leakage），不仅拉低训练信号信噪比，还会让模型学出“在文档开头莫名关联无关上文”的幻觉；同时无法享受 FlashAttention `varlen` 把复杂度从 $O(L_{\max}^2)$ 压到 $O(\sum \ell_k^2)$ 的红利。
- **漏掉 `position_ids` 重置**：同一槽位里排在末尾的短文档会获得 6000–8000 的超高 RoPE 位置下标，而非从 0 开始，破坏短文起点的位置分布先验，导致推理时短输入与长输入的位置泛化出现偏差。

</details>

2. **`[L1]` Cross-Entropy 损失本身对 Logits 加任意常数（$z_v \leftarrow z_v + c$）完全不变，那为什么在大规模 BF16 训练中还要额外加一个看起来“破坏平移不变性”的 z-loss？**

<details><summary>参考思路与关键要点</summary>

- 数学上实数域平移不变，但**硬件浮点（BF16 仅 7 位尾数）不是实数域**！当 $\log Z = \log \sum_v e^{z_v}$ 毫无约束地漂移到 $+50$ 或 $+100$ 时，相对差距较小的有效词表 logits 会被截断损失尾数精度，且前向指数/反向梯度极易溢出导致 `NaN`；
- 加入权重极小（$\lambda_z \approx 10^{-4}$）的 $\mathcal{L}_z = \lambda_z (\log Z)^2$ 后，对正常处于 $0$ 附近的 logits 几乎零干扰，一旦 $\log Z$ 漂离零点就会产生温和的恢复梯度将其拉回零点附近的高精度安全区，大幅减少 Loss Spike。

</details>

3. **`[L2]` 为什么 Chinchilla 论文给出 $D \approx 20N$ 的“算力最优法则”，而 Llama-3 8B 却喂了足足 15T Tokens（$D/N \approx 1875$），这不是违背了 Scaling Law 吗？**

<details><summary>参考思路与关键要点</summary>

- **没有违背，而是优化的目标函数变了**：Chinchilla 优化的是“仅花一份固定训练算力 $C_{\text{train}} = 6ND$ 达到最低 Loss”；
- 当把部署后庞大的用户推理成本纳入全生命周期算力 $C_{\text{total}} = 6ND + 2ND_{\text{infer}}$ 时，在达到同一目标 Loss 的等值线上，**缩小模型尺寸 $N$ 并增加训练数据 $D$**（Over-training）虽提高了单次训练成本，却把后续万亿次推理请求的显存占用、延迟和电费成倍砍低！只要 $D_{\text{infer}}$ 足够大，百倍过训小模型在商业和系统上都完胜 Chinchilla 基准点。

</details>

4. **`[L2]` 在线训练监控器检测 Loss Spike 时，为什么要严格把异常步隔离在滑动均值/方差更新之外？遇到持续性 Loss Spike 工程上应如何自动处置？**

<details><summary>参考思路与关键要点</summary>

- **防基线污染**：如果异常高 Loss（甚至 `NaN`）进入 EWMA 更新，会瞬间拉高均值、撑大标准差 $\sigma$（或直接让统计量变成 `NaN`），导致后续连续发散步低于 $\mu + k\sigma$ 而被漏报；
- **分级自动处置**：① 偶发单步尖峰（梯度范数飙高或 NaN）：通过 GradScaler / 动态梯度裁剪或 **Skip-Step** 跳过本步参数更新并记录脏数据分片 ID；② 连续多步 Spike 或 Loss 回不来：自动回滚至前一个健康 Checkpoint，跳过触发尖峰前 100–200 步的数据区间（PaLM / Llama-3 经验表明多数 Spike 由特定坏数据与权重状态共振触发），必要时微降学习率继续训练。

</details>

5. **`[L2]` MinHash LSH 去重公式为 $P(\text{candidate} \mid s) = 1 - (1 - s^r)^b$。假设签名总长度固定为 $b \times r = 128$，把方案从 $(b=16, r=8)$ 改成 $(b=8, r=16)$，去重行为会发生什么变化？**

<details><summary>参考思路与关键要点</summary>

- 跃迁阈值 $t \approx (1/b)^{1/r}$：
  - $(b=16, r=8)$：$t \approx (1/16)^{1/8} \approx \mathbf{0.707}$（更宽松的去重门槛，连相似度 ~0.75 的轻度改写页都会被聚拢过滤，去重更激进、误杀风险略升）；
  - $(b=8, r=16)$：$t \approx (1/8)^{1/16} \approx \mathbf{0.878}$（更严格的去重门槛，几乎只抓高度一致的镜像页，误杀率骤降但会漏掉大量 0.75–0.85 的近似模板重复）；
- 工程中 FineWeb/Dolma 常选 $t \in [0.70, 0.80]$（如 $b=14, r=8$），并在聚类后保留每簇代表文档与来源追溯元数据。

</details>

6. **`[L3]` 为什么 2024–2026 年主流大模型预训练（DeepSeek-V3 / OLMo-2 / MiniCPM）纷纷用 WSD（Warmup-Stable-Decay）取代传统的 Cosine 学习率调度？它如何与 IsoFLOPs / $\mu$P 协同工作？**

<details><summary>参考思路与关键要点</summary>

- **Cosine 的致命僵硬性**：Cosine 必须在开机前写死总步数 $T_{\max}$——若想中途追加新语料续训，学习率已跌到接近 0 学不动，强行重新拉高又会产生剧烈 Loss 震荡；且中途切出的中间 Checkpoint 处于高学习率区，评测表现虚低无法直接用于 Scaling 拟合或上线；
- **WSD 的三重红利**：① 长期维持恒定高学习率（Stable 阶段），训练可以无限延续加料；② 随时可从任意步数分叉出一个短促的 10% 冷却退火分支（Decay），快速拿到多档算力 $C_1, C_2, C_3$ 的最优收敛点画 IsoFLOPs 曲线，而不必重头跑 3 次完整 Cosine；③ 冷却退火期恰好可以混入高密度代码/数学/长文本精品数据，实现“阶段退火 + 能力跃升”一举两得！配合 $\mu$P 按模型宽度缩放初始化与学习率，小代理模型调好的峰值学习率可直接迁移至千亿主力模型。

</details>

7. **`[Staff]` 架构规划三连追问：公司批给你 \$2,000,000 的 H100 算力预算（按有效吞吐折算约可用训练算力 $C \approx 4\times 10^{23}\text{ FLOPs}$），要求从零预训练一个面向内部编码与客服 Agent 的主力模型（上线后预计每日消耗 500 亿输出 Token，需服务 1 年以上）。请回答三连追问：**
   - **追问 A（模型尺寸与数据规模敲定）**：如果盲从 Chinchilla $20N$ 你会训出多大参数模型？结合年推理量 $D_{\text{infer}} \approx 18\text{T Tokens}$，你会如何调整 $(N, D)$ 配比并给出数学论证？
   - **追问 B（数据管线与防泄露验收体系）**：如何设计从 15 TB 原始网页+代码库+企业工单到最终 `.ds` 预分词打包分片的流水线，并保证线上自测评测集零污染？
   - **追问 C（开机前探路实验与稳定性防线）**：在花掉这 \$2M 之前，你最多用 2% 预算（\$40K）做哪些前置探路实验？正式开跑后如何配置数值护栏与自动容错恢复，确保不因 Loss Spike 或节点挂掉浪费算力？

<details><summary>Staff 级三连参考架构要点</summary>

- **追问 A（全生命周期 $(N, D)$ 规划）**：
  - 若盲从 Chinchilla $C=6ND, D=20N$：$N_{\text{chin}} = \sqrt{4\times 10^{23}/120} \approx \mathbf{57.7\text{B}}$，仅喂 $1.15\text{T}$ 数据。上线服务 $18\text{T}$ 推理 Token 将消耗 $2 \times 57.7\text{B} \times 18\text{T} = \mathbf{2.08\times 10^{24}\text{ FLOPs}}$（是训练算力的 **5.2 倍**，光推理 GPU 年账单就超 \$1,000 万！）；
  - **推理感知过训决策**：将 Dense 模型压至 **$N \approx 8\text{B}\text{–}14\text{B}$**（或采用 3B–6B 活跃参数的轻量 MoE），把 $4\times 10^{23}$ 预算投向 **$D \approx 5\text{T}\text{–}8\text{T}$ 高质量代码/中英/推理语料**（$D/N \approx 400\text{–}800\times$）；不仅训练期内算力预算完全吻合，后续全年推理算力成本直接狂降 **$4\times\text{–}7\times$**，且单张 H100/RTX 4090 就能扛超高并发！
- **追问 B（PB 级清洗 + 去污染流水线）**：
  - 清洗层：用 `datatrove` 分片流式跑 URL/规则过滤 → 精确哈希 → MinHash LSH ($b=14, r=8$) 模糊去重 → 质量分类器打分与代码/数学上采样；
  - 打包层：离线预分词并用 Best-Fit Packing 生成 8K 槽位 `.ds` 分片，同步固化 `cu_seqlens` 与文档级归零 `position_ids`（并用单元测试核验零跨文档泄露）；
  - 去污染层：企业内部工单按原始 Ticket ID + 时间窗口严格切分冻结留出评测集，对公开评测集执行 13-gram 跨集去污染过滤并保留“全量 / 去污染”双分母基线报告。
- **追问 C（\$40K 探路实验 + 线上稳定防线）**：
  - **2% 探路实验**：① 跑 150M / 400M / 1B 三档小代理模型的 **IsoFLOPs** 验证当前语料配方与词表下的缩放斜率是否健康（若斜率异常平坦立刻停机查语料质量！）；② 借助 **$\mu$P** 在 400M 模型上扫描确认最优峰值学习率、Batch Size 临界点与权重衰减，无缝迁移到主力 14B 模型；③ 在 1B 模型上高学习率压测验证 QK-Norm + z-loss 抑制 Spike 有效性；
  - **正式训练防线**：架构开启 **QK-Norm + Output z-loss ($\lambda_z=10^{-4}$) + WSD 调度**（最后 10% 冷却混入精品代码/推理/长上下文退火）；运行时部署 **因果隔离 EWMA 监控 + `torchtitan` 确定性断点 DataLoader + 异步内存检查点**，遇连续 Spike 自动回滚并隔离脏分片，保障全周期 Goodput 有效算力 > 95%。

</details>
