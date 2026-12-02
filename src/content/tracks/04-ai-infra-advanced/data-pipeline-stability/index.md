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

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 标杆源码与公开课深度拆解

1. **`huggingface/datatrove`（工业级万亿 Token 数据清洗框架，FineWeb 幕后引擎）**：
   - **核心路径**：`src/datatrove/pipeline/dedup/minhash.py`（四阶段分布式 MinHash：`MinhashDedupSignature` $\to$ `MinhashDedupBuckets` $\to$ `MinhashDedupCluster` $\to$ `MinhashDedupFilter`）、`src/datatrove/pipeline/filters/`（Gopher/C4/FineWeb 质量过滤器）与 `src/datatrove/pipeline/tokens/tokenizer.py`（流式直接产出定长 `.ds` 二进制分片供训练器零开销 `mmap` 读取）。
   - **工程洞见**：`datatrove` 把 PB 级语料处理彻底解耦为无状态分片流水线（每个 Worker 仅需极低内存即可处理单个 Parquet 分片），并在最后一步把分词、洗牌与分片边界索引一次性固化，避免训练集群 GPU 在线实时分词抢占 CPU 算力。

2. **`stanford-cs336/assignment3-scaling`（斯坦福 CS336 公开课 Scaling Laws 实战范式）**：
   - **核心方法论 — IsoFLOPs 实验设计**：在固定算力预算 $C_i \in \{10^{18}, 10^{19}, 10^{20}\}$ 下扫描多组 $(N, D)$ 组合，对每条等算力曲线拟合二次谷底 $(N^*(C_i), D^*(C_i))$，再在对数坐标下做线性回归反推外推指数 $a = \frac{\beta}{\alpha+\beta}$ 与 $b = \frac{\alpha}{\alpha+\beta}$；配合 **$\mu$P（Maximal Update Parametrization）** 将小代理模型上调优好的最优学习率零成本迁移到百亿大模型，用不到 1% 的探路算力锁定主力训练配方！

3. **`pytorch/torchtitan`（PyTorch 原生大规模预训练参考实现）**：
   - **核心路径**：`torchtitan/components/dataloader.py`（基于 `torchdata` 的可中断精确断点恢复流式加载器，确保故障重启后 **0 重复样本、0 跳读样本**）、`torchtitan/models/llama3/`（集成 `FlexAttention` 块对角文档掩码 + 可选 `QK-Norm` + 分布式 `grad_norm` 监控与 `loss` 聚合）。

### 4.2 核心论文精要与溯源速查

- ***Training Compute-Optimal Large Language Models* (Hoffmann et al., NeurIPS 2022, Chinchilla)**：推翻 Kaplan 等人“参数量增速远快于数据量”的早期结论，通过三种独立拟合路径（固定模型、IsoFLOPs、联合参数曲面）确立了 $N_{\text{opt}} \propto C^{0.45},\; D_{\text{opt}} \propto C^{0.55}$（$D \approx 20N$）的黄金基准。
- ***Small-scale Proxies for Large-scale Transformer Training Instabilities* (Wortsman et al., ICLR 2024)**：系统揭示了学习率敏感度与 **Attention Logit 增长 / Output Logit 漂移** 在小模型即可复现的早期信号，定量证实 **QK-Norm + z-loss** 联合使用可让模型容忍高 $2\times\text{–}4\times$ 的学习率且彻底抚平 Loss Spike。
- ***Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws* (Sardana et al., ICML 2024)**：首次将上线推理总需求 $D_{\text{infer}}$ 显式纳入全生命周期算力约束 $C_{\text{total}} = 6ND + 2ND_{\text{infer}}$，严格从数学上解释了 Llama-3 / Gemma / Qwen 为何选择百倍级过训小模型。

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `huggingface/datatrove` | 分布式四阶段 MinHash LSH 去重、启发式过滤与预分词分片落地 | [GitHub: huggingface/datatrove](https://github.com/huggingface/datatrove) |
| 公开课实战 | `stanford-cs336/assignment3-scaling` | IsoFLOPs 等算力包络线拟合、Scaling 指数外推与算力预算规划 | [GitHub: stanford-cs336/assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling) |
| 标杆源码 | `pytorch/torchtitan` | 确定性断点续读 DataLoader、FlexAttention 块对角掩码与稳定性指标监控 | [GitHub: pytorch/torchtitan](https://github.com/pytorch/torchtitan) |
| 核心论文 | **Chinchilla** (2022) · **Wortsman et al.** (ICLR 2024) · **Beyond Chinchilla** (ICML 2024) | $C=6ND$ 闭式最优解、QK-Norm+z-loss 稳定性规律、推理感知过训模型 | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) · [arXiv:2309.14322](https://arxiv.org/abs/2309.14322) · [arXiv:2401.00448](https://arxiv.org/abs/2401.00448) |
| 跨节点衔接 | 上下游关联专题 | 从零训练闭环、下一代 Blackwell FP4 稳定性挑战与万卡集群故障容错恢复 | [mini-llm-train-gen](/notes/00b-llm-from-scratch/mini-llm-train-gen/) · [blackwell-cute-fp4](/notes/04-ai-infra-advanced/blackwell-cute-fp4/) · [cluster-net-fault-k8s](/notes/04-ai-infra-advanced/cluster-net-fault-k8s/) |

## 5. 知识掌握清单
- [ ] 能用 $P(\text{match}) = 1 - (1 - s^r)^b$ 计算 MinHash LSH 的模糊去重碰撞概率与跃迁阈值
- [ ] 能实现 Best-Fit Sequence Packing，定量对比 Padding 与 Packing 的有效 Token 利用率及注意力 $O(\sum \ell_k^2)$ 加速比
- [ ] 能写出跨文档块对角因果掩码规则，并说明为何必须同步对每个打包文档重置 RoPE `position_ids`
- [ ] 能推导 Output z-loss $\lambda_z (\log \sum_v e^{z_v})^2$ 如何解决 BF16 Logits 高海拔漂移，以及 QK-Norm 为何能阻止注意力熵塌缩
- [ ] 能实现因果隔离的 EWMA Loss Spike 检测器（不让异常步污染基线均值与方差）
- [ ] 能推导 Chinchilla 在 $C = 6ND$ 约束下的最优闭式解 $N_{\text{opt}}, D_{\text{opt}}$ 与 $D \approx 20N$ 的来源
- [ ] 能结合全生命周期成本 $6ND + 2ND_{\text{infer}}$ 解释现代模型为何刻意采用 Inference-Optimal Over-training

## 6. 红灯驱动动手 Kata
> **TDD Kata 快速入口**：
> 1. 先看红灯：`python scripts/run-labs.py --node data-pipeline-stability --mode exercise`
> 2. 补全 `./labs/exercise.py` 中的 5 个核心函数：`pack_sequences_best_fit`、`build_block_diagonal_causal_mask`、`compute_ce_with_z_loss`、`detect_loss_spikes`、`plan_chinchilla_compute`
> 3. 验证绿灯：`python scripts/run-labs.py --node data-pipeline-stability`
> 4. 故障注入演练：`python scripts/run-labs.py --node data-pipeline-stability --mode bugs`（亲手触发无块对角掩码导致的跨文档注意力泄露，以及异常步污染滑动均值导致的漏检事故）
> 5. 核对参考答案：`python scripts/run-labs.py --node data-pipeline-stability --mode solution`

## 7. 过关自检题（含折叠参考要点）

1. **在 Sequence Packing 中，如果忘记构建块对角因果掩码或忘记重置 `position_ids`，分别会导致什么具体问题？**

<details><summary>参考思路与关键要点</summary>

- **漏掉块对角因果掩码**：后一篇文档的 Query 会关注到前一篇毫无关联的文档 Key/Value，产生严重的跨文档上下文污染（Cross-Document Leakage），不仅拉低训练信号信噪比，还会让模型学出“在文档开头莫名关联无关上文”的幻觉；同时无法享受 FlashAttention `varlen` 把复杂度从 $O(L_{\max}^2)$ 压到 $O(\sum \ell_k^2)$ 的红利。
- **漏掉 `position_ids` 重置**：同一槽位里排在末尾的短文档会获得 6000–8000 的超高 RoPE 位置下标，而非从 0 开始，破坏短文起点的位置分布先验，导致推理时短输入与长输入的位置泛化出现偏差。

</details>

2. **Cross-Entropy 损失本身对 Logits 加任意常数（$z_v \leftarrow z_v + c$）完全不变，那为什么在大规模 BF16 训练中还要额外加一个看起来“破坏平移不变性”的 z-loss？**

<details><summary>参考思路与关键要点</summary>

- 数学上实数域平移不变，但**硬件浮点（BF16 仅 7 位尾数）不是实数域**！当 $\log Z = \log \sum_v e^{z_v}$ 毫无约束地漂移到 $+50$ 或 $+100$ 时，相对差距较小的有效词表 logits 会被截断损失尾数精度，且前向指数/反向梯度极易溢出导致 `NaN`；
- 加入权重极小（$\lambda_z \approx 10^{-4}$）的 $\mathcal{L}_z = \lambda_z (\log Z)^2$ 后，对正常处于 $0$ 附近的 logits 几乎零干扰，一旦 $\log Z$ 漂离零点就会产生温和的恢复梯度将其拉回零点附近的高精度安全区，大幅减少 Loss Spike。

</details>

3. **为什么 Chinchilla 论文给出 $D \approx 20N$ 的“算力最优法则”，而 Llama-3 8B 却喂了足足 15T Tokens（$D/N \approx 1875$），这不是违背了 Scaling Law 吗？**

<details><summary>参考思路与关键要点</summary>

- **没有违背，而是优化的目标函数变了**：Chinchilla 优化的是“仅花一份固定训练算力 $C_{\text{train}} = 6ND$ 达到最低 Loss”；
- 当把部署后庞大的用户推理成本纳入全生命周期算力 $C_{\text{total}} = 6ND + 2ND_{\text{infer}}$ 时，在达到同一目标 Loss 的等值线上，**缩小模型尺寸 $N$ 并增加训练数据 $D$**（Over-training）虽提高了单次训练成本，却把后续万亿次推理请求的显存占用、延迟和电费成倍砍低！只要 $D_{\text{infer}}$ 足够大，百倍过训小模型在商业和系统上都完胜 Chinchilla 基准点。

</details>

4. **在线训练监控器检测 Loss Spike 时，为什么要严格把异常步隔离在滑动均值/方差更新之外？遇到持续性 Loss Spike 工程上应如何自动处置？**

<details><summary>参考思路与关键要点</summary>

- **防基线污染**：如果异常高 Loss（甚至 `NaN`）进入 EWMA 更新，会瞬间拉高均值、撑大标准差 $\sigma$（或直接让统计量变成 `NaN`），导致后续连续发散步低于 $\mu + k\sigma$ 而被漏报；
- **分级自动处置**：① 偶发单步尖峰（梯度范数飙高或 NaN）：通过 GradScaler / 动态梯度裁剪或 **Skip-Step** 跳过本步参数更新并记录脏数据分片 ID；② 连续多步 Spike 或 Loss 回不来：自动回滚至前一个健康 Checkpoint，跳过触发尖峰前 100–200 步的数据区间（PaLM / Llama-3 经验表明多数 Spike 由特定坏数据与权重状态共振触发），必要时微降学习率继续训练。

</details>
