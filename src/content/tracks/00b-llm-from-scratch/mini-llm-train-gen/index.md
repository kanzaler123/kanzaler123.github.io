---
id: mini-llm-train-gen
title: 最小 LLM 训练与采样
titleEn: Mini-LLM Train & Sample
stage: 模型闭环层
stageEn: Mini-LLM Loop
stageOrder: 3
order: 2
prereqs: [modern-transformer]
crossPrereqs: [testing-debugging]
status: todo
deliverable: 在纯 CPU 上手写 Warmup+Cosine LR、全局梯度裁剪、Temperature/Top-k/Top-p 采样并跑通最小 LLM 训练与自回归生成闭环
---

# 最小 LLM 训练与采样

> **章节定位**：前面五个节点你已经亲手造出了矩阵与交叉熵、自动微分、BPE 分词器、RoPE 自注意力与现代 Transformer 骨架；现在还差最后一把点火钥匙——**把“下一词预测目标、解耦权重衰减 AdamW、学习率预热退火（Cosine / WSD）、梯度累积与全局 L2 防爆裁剪、断点续训 Checkpoint、自回归多策略解码采样”严丝合缝地拧成端到端闭环**。走完本节，你不仅能在纯 CPU 上把随机初始化的“胡话机器”训练成按规律续写的 Mini-LLM，更能彻底掌握支撑万亿 Token 预训练与高并发在线推理的核心数值机制与排障武器库。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 生活类比：带一位赛车手从“考驾照”到“上赛道”的四拍动作

训练并运行一个大语言模型，就像带一位赛车手完成发车、巡航、避险与赛场决策四个关键动作：

1. **右移 1 位构造训练题（Next-Token Prediction）= 遮住下一格做连续填空**：
   拿一句 `"hello world"`，把输入设为 `"hello worl"`、标准答案设为整体右移一格的 `"ello world"`——依托因果掩码，模型在每个位置只看前面已经出现的字，一次前向传播就并行做了 10 道“猜下一个字”的填空题！如果粗心忘了右移（把答案错设为 `y = x`），模型不到 10 步就能学会“原地抄答案”，训练 Loss 假装掉到 `0.001`，一上场续写却只会把最后一个字复读到天荒地老。
2. **学习率预热 + 退火（Warmup + Cosine / WSD）= 起步慢给油、弯道缓收油**：
   刚初始化时权重是一团乱麻，AdamW 优化器里的历史二阶动量统计也还是一片空白；如果开局第 1 步就一脚油门踩满峰值学习率，参数瞬间被甩出跑道（Loss Spike / 梯度爆炸）。所以前几步必须线性预热稳步提速，中段全速巡航，尾声沿余弦（Cosine）或 `1-sqrt` 退火（WSD）平滑收油，让权重稳稳落进损失谷底。
3. **全局梯度裁剪（Global Gradient Clipping）= 方向盘防打滑限幅器**：
   预训练语料里难免混入乱码、超长重复 HTML 或异常标点，某一步算出来的梯度可能突然暴涨 50 倍。全局 L2 裁剪不改变方向盘指向（**严格保持总梯度方向不变**），只把过长的总步长等比缩回到安全阈值（如 `1.0`），防止单步脏数据掀翻几百小时的训练成果。
4. **温度（Temperature）+ Top-k / Top-p / Min-p 采样 = 控制回答“严谨还是发散”的调音台**：
   - `T = 0`（贪心）：永远只挑第 1 名，确定性最高，写代码/做数学最稳，但长文本容易掉进复读死循环；
   - `T < 1`（低温）：拉大头尾差距，分布更尖锐保守；`T > 1`（高温）：压平分差，更有创意但也更易冒胡话；
   - `Top-k` 固定只留前 $k$ 名；`Top-p`（核采样）按累积概率动态保留刚够 $p$（如 `90%`）的头部精英；`Min-p` 则以最高概率词为锚点（$p_i \ge p_{\text{base}} \cdot p_{\max}$）切掉长尾垃圾，在高温创意生成下稳健得多！

### 0.2 极简可跑玩具：18 行代码直观观察 Temperature 与 Top-p 如何重塑分布

把下面这段零下载 PyTorch CPU 玩具跑一遍，亲眼看同一组 Logits 在不同温度与核截断下的概率演变：

```python
import torch

vocab = ["苹果", "香蕉", "火箭", "量子"]
logits = torch.tensor([3.0, 2.0, 0.5, -1.0])

for temp in [0.3, 1.0, 2.5]:
    probs = torch.softmax(logits / temp, dim=-1)
    bar = " | ".join(f"{w}:{p:.2%}" for w, p in zip(vocab, probs.tolist()))
    print(f"T={temp:<3} -> {bar}")

# Top-p=0.85 核采样演示：只保留累积概率刚跨过 85% 的最小头部集合
probs = torch.softmax(logits, dim=-1)
sorted_p, sorted_idx = torch.sort(probs, descending=True)
# 关键边界：(cumsum - sorted_p) < top_p，确保第 1 个跨过阈值 0.85 的词也被保留！
keep = (torch.cumsum(sorted_p, dim=-1) - sorted_p) < 0.85
print("Top-p=0.85 保留候选词:", [vocab[i] for i in sorted_idx[keep].tolist()])
```

### 0.3 本节只需先记住 3 个零门槛术语

- **AdamW（解耦权重衰减优化器）**：结合一阶/二阶自适应动量与解耦权重衰减的现代 LLM 默认优化器；工业铁律是**只衰减 2D 及以上权重矩阵，1D 归一化与偏置参数衰减率必须为 `0.0`**。
- **Gradient Clipping（全局梯度裁剪）**：计算全模型所有非空参数梯度的全局 L2 欧氏范数 $\|g\|_2$，超限 `max_norm` 时对全部梯度同乘标量 $M / (\|g\|_2 + \epsilon)$，保方向、限步长。
- **Top-p / Nucleus & Min-p Sampling（自适应截断采样）**：相比固定候选个数的 Top-k，按概率质量动态调节候选池大小，模型笃定时只留 1–2 个词、开放发散时自动放宽候选池。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程与数学真相（Reality） | 若信以为真会踩什么坑？ |
| :--- | :--- | :--- |
| **误区 1**：“AdamW 里的 `weight_decay` 就是在 Loss 里加上 L2 正则项 $\frac{\lambda}{2}\|\theta\|_2^2$，只是写法不同。” | 在无自适应缩放的 SGD 中两者等价，但在 **Adam 中完全不等价**！传统 L2 正则把 $\lambda \theta$ 混进梯度 $g_t$，随后被自适应分母 $\sqrt{\hat{v}_t}$ 除以缩放——大梯度权重的有效衰减被严重削弱，小梯度权重反而被过度衰减；**AdamW** 把衰减项 $-\eta_t \lambda \theta_{t-1}$ 彻底解耦出动量，恢复各参数一致的衰减比例。 | 误用旧版 `torch.optim.Adam(..., weight_decay=0.1)` 代替 `AdamW`，导致超参耦合严重、泛化与验证集 PPL 明显落后。 |
| **误区 2**：“梯度累积 4 步只需连续跑 4 次 `loss.backward()` 再 `step()`，或者每个 micro-batch 求 `mean` 再除以 `4`，效果和大 Batch 完全一样。” | 双重隐蔽陷阱！① 若忘记缩放，总梯度放大 4 倍，等效步长/衰减比例错乱；② 若是**变长序列或带 Padding/Mask 的 SFT 训练**，各 micro-batch 有效 Token 数 $N_k$ 不同，对每个 micro-batch 先求 `mean` 再除以 $K$ 会让**短样本里的每个 Token 权重暴涨数倍**（2024 年 Unsloth 曝光的 HuggingFace Trainer 历史级 Bug）！正确做法是用 `reduction="sum"` 累加，除以整个大 Batch 的**总有效 Token 数** $\sum_k N_k$。 | 微调/预训练开启 `grad_accum > 1` 后，验证集指标神秘低于单卡大 Batch，梯度排查却看似毫无报错。 |
| **误区 3**：“采样时同时开了 `Temperature` 和 `Top-p`，先截断还是先除温度差不多。” | **数学结果截然不同！** 先做 Top-p 再除以低温 $T < 1$，会把本该在低温下概率骤降的长尾词强行留在核集合里；而在高温 $T > 1$ 下又会过早把平缓分布切死。工业标准管线（vLLM / llama.cpp / HF）严格遵守：**惩罚（Repetition/Presence）→ `T==0` 贪心短路 → Temperature 缩放 → Top-k → Min-p / Top-p → Softmax 重归一化 → Multinomial**。 | 调低温度想让模型变严谨，却因为管线顺序写反，模型照样高频吐出莫名其妙的次优词；或漏写 `remove[0]=False` 触发全 `-inf` 导致线上 `multinomial` `NaN` 崩卡！ |

---

## 1. 为什么必须解决它？（第一性原理、物理账本与全景架构）

无数工程师照着论文拼出了结构 100% 正确的 Transformer，却在“训练循环 + 自回归解码”这最后一公里接连翻车。把系统拆解到第一性原理，这里横亘着四座必须精确算清的物理大山：

### 1.1 四大核心痛点与系统账本

1. **优化器显存与稳定性账本（AdamW 解耦衰减 + 16 Bytes/Param 静态显存墙）**
   - 为什么现代 LLM 训练几乎全部锁死 AdamW 而不是省显存的 SGD？因为 Transformer 各层（Embedding、Attention Q/K/V/O、SwiGLU、RMSNorm）的梯度海森矩阵曲率（Hessian Spectrum）跨越多个数量级——高频词与低频词的梯度幅值相差可达 `1000×`，SGD 单一学习率要么让高频词震荡发散、要么让低频词纹丝不动；AdamW 的逐参数二阶动量 $v_t$ 充当了对角线预条件器（Diagonal Preconditioner），把各方向有效步长拉平到 $O(\eta_t)$。
   - **代价账本**：每个可训练参数除了权重本身，还必须维护梯度 $g_t$、一阶动量 $m_t$、二阶动量 $v_t$。在标准混合精度训练（BF16 前反向 + FP32 主权重与优化器状态）下，静态显存账本为：

     $$
     \underbrace{2\text{B}}_{\text{BF16 权重}} + \underbrace{2\text{B}}_{\text{BF16 梯度}} + \underbrace{4\text{B}}_{\text{FP32 Master 权重}} + \underbrace{4\text{B}}_{\text{FP32 } m_t} + \underbrace{4\text{B}}_{\text{FP32 } v_t} = \mathbf{16\;\text{Bytes/param}}
     $$

     这意味着哪怕一个 8B 模型，光静态训练状态就要吃掉 **$128\text{ GB}$**（远超单张 80GB H100！），这也直接引出了 Stage 4 的 ZeRO/FSDP 切分。

2. **早期 Loss Spike 与发散防线（Warmup + 全局梯度裁剪）**
   - 即便使用了 Pre-Norm 架构，在训练第 $1 \sim 100$ 步期间，AdamW 的二阶动量 $v_t$ 仅基于极少数几个随机 Batch 估计，方差估计噪声极大（尤其当某参数前几步梯度恰好接近 0 时，$\sqrt{\hat{v}_t}$ 极小，突然来一个正常梯度会把更新步长瞬间放大）。**线性 Warmup** 给 $v_t$ 留出建立稳定统计估计的缓冲期。
   - 而在中后期，万亿级网页语料不可避免存在长重复串、破损编码或极端难样本，单步局部梯度范数会突然从常态 `0.3–0.8` 飙升至 `30–100+`。若不施加**全局 L2 梯度裁剪**（典型 `max_norm = 1.0`），这一个坏 Batch 就能把二阶动量 $v_t$ 污染、把权重甩进平坦死区，形成不可逆的 **Loss Spike**。

3. **概率陷阱与退化坍塌（Greedy Repetition Loop vs 核采样族）**
   - 直觉上，既然模型输出了每个词的概率，每一步都选最大概率（贪心解码）或全局最大联合概率（Beam Search）应该是最好的？Holtzman et al. (ICLR 2020) 用惊人实验打破了这个直觉：**在开放式文本生成中，高概率序列往往是单调、空洞且不断自我复读的退化文本（“I don't know. I don't know. I don't know.”）**！
   - 根源在于正反馈循环：一旦模型重复了一句短语，因果注意力会给该短语极高的自复制注意力权重，导致下一次重复该短语的条件概率越来越接近 `1.0`！反观人类自然文本，其信息熵始终处于中等波动带——不选最无聊的死板词，也绝不选长尾胡话词。这就是 **Temperature + Top-k + Top-p + Min-p + Repetition Penalty** 协同治理的核心信息论动因。

4. **工程高频四大“静默致命伤”**
   - **未右移 1 位（Identity Leak）**：`y = x` 使模型学会恒等映射，Loss 假装降到 `0.001`，生成却只会无限复读最后一个字符。
   - **`temperature == 0.0` 除零崩盘**：线上 Agent / Eval 大量传 `T=0` 要求确定性输出，未特判直接 `logits / 0.0` 抛出 `ZeroDivisionError` 或全 `NaN`。
   - **超 `block_size` 越界崩溃**：未在自回归每步执行 `idx[:, -block_size:]` 裁剪，生成长度跨过窗口瞬间崩溃。
   - **无缓存自回归的 $O(N^2)$–$O(N^3)$ 算力黑洞**：每次吐 1 个新 Token 就把全部历史重算一遍，生成 1000 个 Token 做了 ~50 万 Token-step 的重复计算——为 Stage 3 的 **KV-Cache** 埋下最直接的工程伏笔！

### 1.2 端到端训练闭环与多策略解码管线全景图

```mermaid
flowchart TD
    CORPUS["原始语料 Token IDs"] --> WIN["构造右移 1 位窗口<br/>x = ids[i : i+T]<br/>y = ids[i+1 : i+T+1]"]

    subgraph TRAIN["宏观一步训练闭环 (Macro Step t)"]
        direction TB
        WIN --> ACCUM["梯度累积循环 k = 1 .. K<br/>zero_grad(set_to_none=True)"]
        ACCUM --> FWD["ModernTransformerLM 前向<br/>logits: (B_micro, T, V)"]
        FWD --> LOSS["Token-Sum Cross-Entropy<br/>loss_k = CE_sum(logits, y) / TotalValidTokens"]
        LOSS --> BWD["loss_k.backward() 累加梯度<br/>(避免变长 micro-batch 权重失真!)"]
        BWD --> CLIP["全局 L2 梯度裁剪 (FP32 累加)<br/>||g||_2 > max_norm 时整体同乘 scale"]
        CLIP --> LR["学习率调度器<br/>Warmup + Cosine / WSD (1-sqrt 退火)"]
        LR --> OPT["参数分组 AdamW 更新<br/>2D+ 矩阵 wd=0.1 | 1D Norm/Bias wd=0.0"]
    end

    OPT -. "循环迭代 + 定期保存 Checkpoint<br/>(model + opt + step + RNG)" .-> WIN
    OPT --> EVAL["验证集留出评估 (model.eval + inference_mode)<br/>顺序无重叠窗口 NLL / Bits-Per-Byte"]

    EVAL --> DECODE

    subgraph DECODE["自回归解码与多策略采样管线 (严格顺序不可颠倒!)"]
        direction TB
        CTX["上下文裁剪 idx[:, -block_size:]<br/>(或生产环境复用 KV-Cache)"] --> LOGIT["取末位 Logits z: (V,)<br/>强制转 FP32"]
        LOGIT --> PEN["1. 重复/存在/频率惩罚<br/>(正值除 theta_r, 负值乘 theta_r)"]
        PEN --> TCHK{"2. temperature == 0.0 ?"}
        TCHK -- "是 (确定性贪心)" --> ARGMAX["argmax(z) 直接返回<br/>绝不除以 0!"]
        TCHK -- "否 (随机采样)" --> TEMP["3. 温度缩放: z = z / T"]
        TEMP --> TOPK["4. Top-k 截断<br/>低于第 k 大者置 -inf"]
        TOPK --> MINP["5. Min-p / Top-p (Nucleus) 截断<br/>强制 remove[0] = False 防全 -inf"]
        MINP --> MULT["6. Softmax 重归一化 + Multinomial 采样<br/>追加新 Token 并循环"]
    end
```

---

## 2. 核心原理深挖

### 2.1 AdamW 数学推导、解耦权重衰减与参数分组铁律

#### 2.1.1 精确更新方程与偏差修正

设第 $t$ 步（$t \ge 1$）经过全局裁剪后的梯度为 $g_t = \nabla_\theta \mathcal{L}(\theta_{t-1})$，学习率为 $\eta_t$，一阶与二阶指数移动平均系数为 $(\beta_1, \beta_2)$（LLM 预训练黄金默认 `(0.9, 0.95)`，比视觉默认的 `0.999` 响应更快，能更快忘掉过期曲率并减少 Loss Spike），数值保护项 $\epsilon = 10^{-8}$，权重衰减率为 $\lambda$：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

由于 $m_0 = v_0 = 0$，前几十步的原始动量系统性偏向 `0`（例如 $t=1, \beta_2=0.95$ 时 $v_1 = 0.05 g_1^2$ 仅为真实二阶矩的 5%！），因此必须做**精确偏差修正（Bias Correction）**：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

最后执行 **AdamW 解耦权重衰减更新（Loshchilov & Hutter, ICLR 2019）**：

$$
\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right) = (1 - \eta_t \lambda)\,\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

#### 2.1.2 为什么耦合 L2 正则（L2-Adam）存在根本数学缺陷？

如果在原始损失函数上加 L2 惩罚 $\tilde{\mathcal{L}}(\theta) = \mathcal{L}(\theta) + \frac{\lambda}{2}\|\theta\|_2^2$，送进标准 Adam 的梯度变成 $\tilde{g}_t = g_t + \lambda \theta_{t-1}$。把 $\tilde{g}_t$ 代入更新项（忽略动量平滑的瞬时视角）：

$$
\Delta \theta_{\text{L2-Adam}} \approx -\eta_t \frac{g_t + \lambda \theta_{t-1}}{\sqrt{\hat{v}_t} + \epsilon} = -\eta_t \frac{g_t}{\sqrt{\hat{v}_t} + \epsilon} - \underbrace{\left(\frac{\eta_t \lambda}{\sqrt{\hat{v}_t} + \epsilon}\right)}_{\text{被历史梯度幅值歪曲的衰减率!}} \theta_{t-1}
$$

看清括号里的灾难了吗？
- 当某个权重平时承受**大梯度**（$\sqrt{\hat{v}_t}$ 大），它的有效衰减系数 $\frac{\eta_t \lambda}{\sqrt{\hat{v}_t}}$ 被强行**缩小**，正则化失效；
- 当某个权重平时梯度很小（$\sqrt{\hat{v}_t}$ 小），它的有效衰减系数被暴烈**放大**，权重被强行压死归零！
- 更糟的是，最优学习率 $\eta$ 与最优正则系数 $\lambda$ 深度耦合，调参空间变成狭长对角沟壑。**AdamW** 把 $-\eta_t \lambda \theta_{t-1}$ 移到自适应分母之外，让每个衰减权重都享受纯净一致的收缩比例 $(1 - \eta_t \lambda)$！

#### 2.1.3 参数分组铁律：为何 `RMSNorm.weight` 与 `bias` 绝不可施加 Weight Decay？

工业标杆代码（`nanoGPT` / Llama / Megatron-LM / TorchTitan）统一把参数分为两组：
- **Decay 组（`weight_decay = 0.1` 或 `0.01`）**：所有 2D 及以上权重矩阵（`p.ndim >= 2`，即 $W_Q, W_K, W_V, W_O, W_1, W_2, W_3$ 与 `lm_head`；注：部分超大规模实践也会把 `tok_emb` 单独设为 `wd=0.0` 或较小值以保护低频词向量，而 `nanoGPT` 默认随 2D 一起衰减）。
- **No-Decay 组（`weight_decay = 0.0`）**：所有 1D 参数（`p.ndim < 2`），核心是 **`RMSNorm.weight`（$\gamma$）、`LayerNorm.weight/bias` 与所有线性 `bias`**。

**物理原因**：`RMSNorm.weight`（$\gamma$）初始化为全 **`1.0`**，代表每个通道维持单位幅度的中性尺度。对它施加 Weight Decay 等于把 $\gamma$ 持续向 **`0.0`** 拉扯——而非向中性值 `1.0` 拉扯！一旦 $\gamma$ 萎缩，前向信号被强行压缩、反向梯度被人为削弱，深层网络极易出现收敛停滞甚至表示坍塌！

---

### 2.2 学习率调度演进：Warmup + Cosine Annealing 与 WSD（Warmup-Stable-Decay）

#### 2.2.1 经典三段式：线性预热 + 余弦退火（Warmup + Cosine Annealing）

设预热步数为 $T_w$（典型占总步数 `1%–5%`），余弦衰减终点为 $T_c$，峰值学习率 $\alpha_{\max}$，底线学习率 $\alpha_{\min}$（通常取 $0.1 \alpha_{\max}$）：

$$
\eta_{\text{cos}}(t) = \begin{cases}
\dfrac{t}{T_w}\,\alpha_{\max} & t < T_w \\[8pt]
\alpha_{\min} + \dfrac{1}{2}\!\left(1 + \cos\!\left(\pi \dfrac{t - T_w}{T_c - T_w}\right)\right)(\alpha_{\max} - \alpha_{\min}) & T_w \le t \le T_c \\[8pt]
\alpha_{\min} & t > T_c
\end{cases}
$$

检查三个关键拐点（与 `./labs/test_correctness.py` 单元测试严格一致）：
- $t = 0 \implies \eta = 0$（启动安全）；
- $t = T_w \implies \cos(0) = 1 \implies \eta = \alpha_{\max}$（平滑衔接无跳变）；
- 中点 $t = \frac{T_w + T_c}{2} \implies \cos(\frac{\pi}{2}) = 0 \implies \eta = \frac{\alpha_{\max} + \alpha_{\min}}{2}$；
- 终点 $t = T_c \implies \cos(\pi) = -1 \implies \eta = \alpha_{\min}$。

#### 2.2.2 为什么现代旗舰模型（DeepSeek-V3 / Qwen2.5 / MiniCPM）集体转向 WSD 调度？

Cosine Annealing 有一个在工业大规模预训练中极其痛苦的硬伤：**你必须在第 0 步就提前锁死总训练步数 $T_c$！**
假设你原计划训 2T Tokens，设好了 $T_c = 2\text{T}$。训完后老板拍板追加 1000 张卡再多训 3T 高质量数据——此时学习率已经降到了 $0.1\alpha_{\max}$，继续用极小学习率几乎学不动新知识；而如果把学习率重新拉高（Re-warmup），会立刻引发剧烈 Loss Spike 破坏原有表示！

**WSD（Warmup-Stable-Decay，Hu et al. 2024 MiniCPM / Hägele et al. 2024）** 彻底解耦了“探索长度”与“收敛退火”：

$$
\eta_{\text{WSD}}(t) = \begin{cases}
\dfrac{t}{T_w}\,\alpha_{\max} & t < T_w \quad (\text{Warmup 预热期}) \\[8pt]
\alpha_{\max} & T_w \le t < T_s \quad (\text{Stable 恒定高 LR 巡航期}) \\[8pt]
\alpha_{\min} + f_{\text{decay}}\!\left(\dfrac{t - T_s}{T_{\text{total}} - T_s}\right)(\alpha_{\max} - \alpha_{\min}) & T_s \le t \le T_{\text{total}} \quad (\text{Decay 快速退火期})
\end{cases}
$$

其中退火核 $f_{\text{decay}}(u)$（$u \in [0, 1]$）最常用 **`1 - sqrt(u)`**（MiniCPM / 实证最优）或线性衰减 `1 - u` / 余弦半波。

**WSD 的两大工业杀手锏**：
1. **无限续训（Continual Pretraining）零阻力**：主干分支永远保持在 Stable 平台期的高学习率 $\alpha_{\max}$ 上往前跑，每训完 500B / 1T Token 就分叉（Fork）出一个临时分支，用仅占总预算 **10%–20%** 的步数做快速退火就能拿到比同 Token 量 Cosine 更低的最终 Loss！
2. **数据退火黄金配方（Data Annealing / Mid-training）**：在最后 10%–20% 的 Decay 退火阶段，把语料配比切换成极高密度的数学推理、高质量代码、合成教科书与长上下文数据，能在学习率快速下降、权重落入最终盆地的黄金窗口期内，把模型基准能力大幅拉升！

---

### 2.3 全局 L2 梯度裁剪与梯度累积（Gradient Accumulation）的变长 Token 归一化陷阱

#### 2.3.1 全局 L2 裁剪为何严格保持梯度方向？

把所有拥有非空梯度的参数张量逻辑拼成一个巨型向量 $g = (g^{(1)}, g^{(2)}, \dots, g^{(P)})$，强制在 **FP32** 下计算全局欧氏 L2 范数（避免 BF16/FP16 平方溢出）：

$$
\|g\|_2 = \sqrt{\sum_{p=1}^{P} \sum_{i} \big(\text{float32}(g^{(p)}_i)\big)^2}
$$

当且仅当 $\|g\|_2 > M$ 时，构造单一全局标量缩放因子 $s = \frac{M}{\|g\|_2 + \epsilon} < 1$，原地更新全部梯度 $g^{(p)} \leftarrow s \cdot g^{(p)}$。

- **方向守恒证明**：裁剪后的向量 $g_{\text{clip}} = s \cdot g$ 与原向量 $g$ 的余弦相似度为 $\frac{\langle s g, g\rangle}{\|s g\|_2 \|g\|_2} = \mathbf{1.0000}$，严格沿最速下降方向前进！
- **反例（逐元素截断 Value Clipping）**：若对每个分量分别执行 `clamp(-1, 1)`，向量 `(0.5, 50.0)` 会被强行扭曲成 `(0.5, 1.0)`，方向角偏转超过 **$25^\circ$**，在峡谷型损失曲面上会剧烈震荡！

#### 2.3.2 梯度累积（Gradient Accumulation）的变长 Token 归一化陷阱（精确反例证明）

在显存不足以一次塞进大 Batch（如全局 `1024` 条序列 = `4M tokens`）时，我们会把一个 Macro-Batch 拆成 $K$ 个 Micro-Batch 顺序执行前向+反向，让 PyTorch 自动把梯度累加到 `.grad` 上，最后做一次裁剪和 `opt.step()`。

**当每个 Micro-Batch 有效 Token 数严格相等时**（如固定长度预训练无 Padding）：

$$
\frac{1}{K}\sum_{k=1}^{K} \left(\frac{1}{N} \sum_{j=1}^{N} \nabla \ell_{k,j}\right) = \frac{1}{KN} \sum_{k,j} \nabla \ell_{k,j}
$$

此时直接写 `(loss / K).backward()` 与单大 Batch 完全数学等价。

**但一旦出现变长序列、Padding 掩码（`ignore_index=-100`）或 SFT 仅计算 Assistant 回复 Loss 时，灾难降临！**
设 $K = 2$，Micro-Batch 1 包含 $N_1 = 10$ 个有效回复 Token（平均损失梯度 $\bar{g}_1$），Micro-Batch 2 包含 $N_2 = 100$ 个有效回复 Token（平均损失梯度 $\bar{g}_2$）：
- **真实 Macro-Batch 精确梯度**（共 $110$ 个有效 Token，每个 Token 权重严格平等为 $1/110$）：

  $$
  g_{\text{exact}} = \frac{10 \cdot \bar{g}_1 + 100 \cdot \bar{g}_2}{110} = \frac{1}{11}\bar{g}_1 + \frac{10}{11}\bar{g}_2
  $$

- **错误写法（每个 micro-batch 取默认 `mean` 再除以 $K=2$）**：

  $$
  g_{\text{buggy}} = \frac{1}{2}\bar{g}_1 + \frac{1}{2}\bar{g}_2
  $$

  算出单个 Token 的隐含权重：Micro-Batch 1 中每个 Token 拿到了 $\frac{1}{2 \times 10} = \frac{1}{20}$ 的权重，而 Micro-Batch 2 中每个 Token 仅拿到 $\frac{1}{2 \times 100} = \frac{1}{200}$——**短回复里的每个 Token 被凭空赋予了长回复 Token 10 倍的梯度话语权！**

**绝对正确的工业解法（Token-Sum Normalization）**：
先统计整个 Macro-Batch 的总有效 Token 数 `total_valid_tokens = sum((yb != -100).sum() for _, yb in micro_batches)`，再对每个 Micro-Batch 用 `reduction="sum"`：
```python
loss_sum = F.cross_entropy(logits.view(-1, V), yb.view(-1), ignore_index=-100, reduction="sum")
(loss_sum / total_valid_tokens).backward()
```
我们在第 3 节实测把 16 条序列故意拆成极不均匀的 `(4 + 12)` 两个 Micro-Batch，用上述方法与单次 16-Batch 对比，全模型所有参数梯度最大误差仅 **`8.94e-08`**（FP32 机器精度级别）！

---

### 2.4 自回归采样族的完整数学谱系：惩罚、Temperature、Top-k、Top-p、Min-p 与 KV-Cache 复杂度鸿沟

给定模型最新时间步输出的原始 Logits 向量 $z \in \mathbb{R}^V$（强制升精度到 `float32`），现代推理引擎（vLLM / SGLang / llama.cpp）的<strong>规范六步管线（顺序严禁颠倒）</strong>如下：

1. **重复/存在/频率惩罚（Repetition / Presence / Frequency Penalty）**：
   - **CTRL 乘性重复惩罚**（$\theta_r \ge 1.0$，常用于开源模型本地推理；设历史已出现集合为 $S$）：

     $$
     z_i' = \begin{cases} z_i / \theta_r & i \in S \text{ 且 } z_i > 0 \\ z_i \cdot \theta_r & i \in S \text{ 且 } z_i \le 0 \\ z_i & i \notin S \end{cases}
     $$

     **千万注意负值分支！** 如果某历史词的 Logit 为 `-2.0`，盲目除以 `1.2` 会变成 `-1.67`（变大了！反而**鼓励**模型重复这个词！），因此负数必须**乘以** $\theta_r$ 变成 `-2.4` 才算真正压低概率！
   - **OpenAI / vLLM 加性惩罚**（对所有符号统一有效，更易调参）：给定词 $i$ 在历史中出现次数 $c_i$，

     $$
     z_i' = z_i - \alpha_p \cdot \mathbb{I}[c_i > 0] - \alpha_f \cdot c_i
     $$

2. **贪心短路（`temperature == 0.0`）**：
   直接返回 $\hat{y} = \arg\max_i z_i'$，永不执行浮点除法！
3. **温度缩放（Temperature Scaling, $T > 0$）**：

   $$
   z_i^{(T)} = \frac{z_i'}{T}, \qquad p_i(T) = \frac{\exp(z_i^{(T)})}{\sum_{j=1}^{V} \exp(z_j^{(T)})}
   $$

   信息论视角：分布的香农熵 $H(p(T)) = -\sum_i p_i(T)\ln p_i(T)$ 关于 $T$ 严格单调递增——$T \to 0^+$ 时熵趋于 `0`（退化为狄拉克单点分布 $\arg\max$）；$T \to +\infty$ 时熵趋于 $\ln V$（均匀随机乱猜）。
4. **Top-k 截断**：
   仅保留 $z^{(T)}$ 中最大的 $k$ 个元素，其余严格小于第 $k$ 大值的分量全部置为 $-\infty$（注意用 `< kth_val` 而非按索引硬截断可保证并列最大值公平存活）。
5. **Min-p 相对阈值截断（Nguyen et al., 2024）**：
   先算当前概率 $p = \text{Softmax}(z^{(T)})$，找最高概率 $p_{\max} = \max_j p_j$，给定相对基准系数 $p_{\text{base}} \in (0, 1)$（常用 `0.05–0.1`），保留集合：

   $$
   V^{(\text{min-p})} = \left\{i \;\middle|\; p_i \ge p_{\text{base}} \cdot p_{\max}\right\}
   $$

   **为什么 Min-p 成为高温生成的救星？** 假设在 $T = 1.5$ 下，模型对“首都”的最高概率词 `"Paris"` 是 `0.70`，而后面 200 个胡话词各占 `0.001`。`Top-p=0.9` 为了凑够剩余 `0.20` 的概率质量，会把这 **200 个胡话词全放进采样池**！而 `Min-p=0.1` 的动态底线是 $0.1 \times 0.70 = \mathbf{0.07}$，瞬间把这 200 个垃圾词全部一刀斩断；反过来在高度开放语境下若 $p_{\max} = 0.15$，底线自动降至 $0.015$，充分放行所有合理创意选项！
6. **Top-p / Nucleus 核采样（Holtzman et al., ICLR 2020）**：
   将存活 Logits 降序排列得到 $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(V)}$，找出累积概率**首次达到或超过 $p$** 的最小前缀集合：

   $$
   V^{(p)} = \left\{(1), (2), \dots, (m^*)\right\}, \qquad m^* = \min\left\{m \;\middle|\; \sum_{j=1}^{m} p_{(j)} \ge p\right\}
   $$

   代码防爆铁律：计算 `remove_mask = (cum_probs - sorted_probs) >= top_p` 后，**必须显式补一句 `remove_mask[0] = False`**，保证无论 $p$ 设得多小（哪怕 `top_p=0.01` 而 $p_{(1)} = 0.99$）至少保留最高概率的第 1 名，彻底杜绝全 `-inf` 经 Softmax 变成全 `NaN`！随后对存活集合重新 Softmax 并 `torch.multinomial(..., num_samples=1)` 抽样。

#### 2.4.2 无缓存自回归 vs KV-Cache 的算力复杂度鸿沟（直通 Stage 3 伏笔）

在本章的纯教学 `generate_text` 中，为了极简清晰，每生成 1 个新 Token 都要把整个上下文 `tokens[-block_size:]` 重新送进模型算一遍。设 Prompt 很短，连续生成 $N$ 个 Token（且 $N \le \text{block\_size}$）：
- **无缓存（Naive Autoregressive）**：第 $t$ 步（$t = 1, \dots, N$）前向计算量为 $O(t d^2 + t^2 d)$，对 $t = 1 \dots N$ 求和得总计算量：

  $$
  \sum_{t=1}^{N} O(t d^2 + t^2 d) = \mathbf{O(N^2 d^2 + N^3 d)}
  $$

- **带 KV-Cache（生产推理引擎）**：因为因果掩码保证历史 Token $1 \dots t-1$ 永远看不到未来 Token $t$，它们的 $K, V$ 向量一经算出就**终身不变**！每步只需缓存历史 $K, V$，仅对最新 1 个 Token 算投影 $O(d^2)$ 和与历史做注意力点积 $O(t d)$，总计算量骤降为：

  $$
  \sum_{t=1}^{N} O(d^2 + t d) = \mathbf{O(N d^2 + N^2 d)}
  $$

生成 $N = 2048$ 个 Token 时，KV-Cache 直接消除了超过 **`1000×`** 的冗余矩阵乘算力！这正是 Stage 3 [KV-Cache 与 Prefill/Decode 两阶段](/notes/03-ai-infra-basics/kv-cache-phases/) 要展开的全部核心主题。

---

### 2.5 全过程手算推演：全局裁剪 + AdamW 单步更新 & 5-Token 混合采样重归一化（Worked Numerical Walkthrough）

光看符号永远是纸上谈兵——下面我们用精确小数逐帧手算**训练端 1 步完整优化**与**推理端 1 步完整采样**，每一位数都经 Python 精确核验！

#### Part A：全局 L2 梯度裁剪 + 参数分组 AdamW 单步逐项追踪（$t = 2$）

**已知条件**：
- 迷你模型含 2 个参数张量（共 4 个标量）：
  - 2D 权重矩阵（Decay 组，$\lambda = 0.1$）：$W = [1.00,\; -0.50]$
  - 1D RMSNorm 缩放（No-Decay 组，$\lambda = 0.0$）：$\gamma = [1.00,\; 1.00]$
- 超参数：$\eta_2 = 10^{-3}$，$\beta_1 = 0.9$，$\beta_2 = 0.95$，$\epsilon = 10^{-8}$，裁剪阈值 $M = 1.0$。
- 上一步（$t=1$）动量状态：$m_1 = [+0.10, -0.05, +0.05, -0.02]$，$v_1 = [0.04, 0.01, 0.01, 0.0025]$。
- 本步（$t=2$）反向传播产出的原始异常大梯度：$g_W^{\text{raw}} = [+3.2,\; -1.6]$，$g_\gamma^{\text{raw}} = [+1.6,\; -0.8]$。

**Step 1：全局 L2 范数计算与等比裁剪**

$$
\|g^{\text{raw}}\|_2 = \sqrt{3.2^2 + (-1.6)^2 + 1.6^2 + (-0.8)^2} = \sqrt{10.24 + 2.56 + 2.56 + 0.64} = \sqrt{16.00} = \mathbf{4.00}
$$

因 $4.00 > M = 1.0$，计算全局统一缩放因子（忽略极小 $\epsilon = 10^{-6}$）：

$$
s = \frac{1.0}{4.0} = \mathbf{0.25}
$$

全部 4 个分量原地同乘 `0.25`，得裁剪后梯度：$g = [+0.80,\; -0.40,\; +0.40,\; -0.20]$（验证裁剪后范数：$\sqrt{0.64+0.16+0.16+0.04} = \mathbf{1.00}$！）。

**Step 2：偏差修正系数（$t=2$）**

$$
1 - \beta_1^2 = 1 - 0.9^2 = \mathbf{0.1900}, \qquad 1 - \beta_2^2 = 1 - 0.95^2 = \mathbf{0.0975}
$$

**Step 3：逐参数 AdamW 更新账本（附带错误 L2-Adam 对比！）**

| 参数 | 原值 $\theta_1$ | 裁剪后 $g_2$ | $m_2 = 0.9m_1 + 0.1g_2$ | $\hat{m}_2 = \frac{m_2}{0.19}$ | $v_2 = 0.95v_1 + 0.05g_2^2$ | $\hat{v}_2 = \frac{v_2}{0.0975}$ | 梯度步长 $\Delta_{\text{grad}}$ | 解耦衰减 $\Delta_{\text{wd}} = \eta\lambda\theta_1$ | **AdamW 新值 $\theta_2$** | *(对照: L2-Adam)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W[0,0]` (`wd=0.1`) | `+1.000000` | `+0.80` | `+0.17000` | `+0.89474` | `0.070000` | `0.717949` | `+0.001056` | **`+0.000100`** | **`+0.998844`** | *`+0.998944`* |
| `W[0,1]` (`wd=0.1`) | `-0.500000` | `-0.40` | `-0.08500` | `-0.44737` | `0.017500` | `0.179487` | `-0.001056` | **`-0.000050`** | **`-0.498894`** | *`-0.498944`* |
| `gamma[0]` (`wd=0`) | `+1.000000` | `+0.40` | `+0.08500` | `+0.44737` | `0.017500` | `0.179487` | `+0.001056` | **`0.000000`** | **`+0.998944`** | *`+0.998944`* |
| `gamma[1]` (`wd=0`) | `+1.000000` | `-0.20` | `-0.03800` | `-0.20000` | `0.004375` | `0.044872` | `-0.000944` | **`0.000000`** | **`+1.000944`** | *`+1.000944`* |

**细品这张表的三个神级细节**：
1. **自适应尺度不变性**：`W[0,0]` 的梯度 `+0.80` 是 `W[0,1]` 梯度 `-0.40` 的整整 2 倍，但由于二阶矩 $\sqrt{\hat{v}_2}$ 也同步大 2 倍（`0.84732` vs `0.42366`），两者的梯度步长绝对值**完全相等**（都是 `0.001056`）！
2. **解耦衰减精准拉向 0**：`W[0,0]=+1.0` 被干净衰减 `-0.000100`，`W[0,1]=-0.5` 被衰减 `+0.000050`（双双按比例向 `0` 收缩）；而 1D `gamma` 在 No-Decay 组里衰减严格为 `0.000000`，免遭误伤！
3. **L2-Adam 失真实锤**：看最后一列 `W[0,0]`，在 L2-Adam 中因为大梯度淹没了 `0.1 * 1.0` 且被 `sqrt(v_hat)=0.85` 缩放，新值变成了 `+0.998944`——衰减作用几乎完全消失（和 `wd=0` 的 `gamma[0]` 跑成了一模一样的结果）！

---

#### Part B：5-Token 混合采样（`T=0.7` + `Top-k=4` + `Top-p=0.85`）逐帧概率重归一化

**已知 5 词表原始 Logits**：
`z = {"Paris": 3.50, "London": 2.80, "Berlin": 2.10, "Tokyo": 1.00, "Banana": -0.50}`
采样参数：`temperature = 0.7`，`top_k = 4`，`top_p = 0.85`。

| 候选词 | 原始 $z_i$ | Step 1: 温度缩放 $z_i / 0.7$ | Step 2: `Top-k=4` 掩码后概率 $p_k$ | Step 3: 排在前面的累积和 `prev_cum` | `prev_cum < 0.85`? (`Top-p=0.85`) | Step 4: **最终重归一化采样概率** |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| **`Paris`** | `3.50` | `5.000` | `65.30%` | `0.00%` | **KEEP**（cum→`65.30%`） | **`73.11%`** |
| **`London`** | `2.80` | `4.000` | `24.02%` | `65.30%` | **KEEP**（cum→`89.33%`） | **`26.89%`** |
| `Berlin` | `2.10` | `3.000` | `8.84%` | `89.33%` | **PRUNE** ($\ge 85\%$) | `0.00%` |
| `Tokyo` | `1.00` | `1.429` | `1.84%` | `98.16%` | **PRUNE** ($\ge 85\%$) | `0.00%` |
| `Banana` | `-0.50` | `-0.714` → **`-inf`** | `0.00%` | `100.00%` | 已由 Top-k 淘汰 | `0.00%` |

- **Step 4 重归一化算式校验**：存活总概率质量 $Z_p = 0.653027 + 0.240235 = 0.893262$，于是：

  $$
  p_{\text{final}}(\text{Paris}) = \frac{0.653027}{0.893262} = \mathbf{73.11\%}, \qquad p_{\text{final}}(\text{London}) = \frac{0.240235}{0.893262} = \mathbf{26.89\%}
  $$

- **反面教材对比（如果把顺序写反：先 `Top-p=0.85` 再除以 `T=0.7`！）**：
  在原始 $T = 1.0$ 下，Softmax 概率为 `Paris=54.24%`、`London=26.94%`、`Berlin=13.38%`、`Tokyo=4.45%`、`Banana=0.99%`。此时前两个词累积和仅 $54.24\% + 26.94\% = \mathbf{81.18\%} < 85\%$，于是 **`Berlin` 会被错误放行进核集合**！顺序一错，候选池成员直接变样！

---

### 2.6 生产选型决策树与定量对比（LR 调度 & 解码采样策略）

```mermaid
flowchart TD
    ROOT["LLM 训练与采样生产选型"] --> BRANCH{"当前所处阶段?"}

    BRANCH -- "预训练 / 续训 LR 调度" --> LRQ{"总 Token 预算是否一次性写死?"}
    LRQ -- "是 (固定小实验 / 学术基线)" --> COS["Warmup (1%-5%) + Cosine Annealing<br/>min_lr = 0.1 * max_lr"]
    LRQ -- "否 (工业长周期 / 持续预训练 / 数据退火)" --> WSD["WSD: Warmup -> Stable -> 1-sqrt Decay<br/>随时 Fork 10%-20% 高质数据退火分支"]

    BRANCH -- "在线推理采样策略" --> TASK{"目标业务任务类型?"}
    TASK -- "代码生成 / 数学证明 / JSON 工具调用" --> CODE["Greedy (T=0.0) 或极低温 T=0.1~0.2<br/>搭配 Constrained Decoding (JSON Schema)"]
    TASK -- "通用对话 / RAG 问答 / Agent 推理" --> CHAT["T=0.6~0.8 + Top-p=0.9 + 轻量重复惩罚<br/>兼顾事实准确与自然流畅"]
    TASK -- "小说创意写作 / 头脑风暴 (高温 T>=1.0)" --> CREA["T=1.0~1.3 + Min-p=0.05~0.10<br/>防高温下 Top-p 长尾胡话泄漏"]
```

#### 表 1：主流学习率调度器定量对比

| 调度策略 | 固定预算终态 PPL | 持续预训练（追加 Token）灵活性 | 中途数据退火能力 | 超参敏感度 | 工业代表模型 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Constant（恒定 LR）** | 差（在谷底持续震荡无法沉降） | 高 | 无 | 中 | 极少单独用于终态模型 |
| **Warmup + Cosine Annealing** | 优（经典强基线） | **极差**（`max_steps` 写死，扩训需重暖易 Spike） | 弱（末端 LR 已掉底） | 需精确预估 `T_c` | GPT-3、Llama 1/2、Chinchilla |
| **WSD（Warmup-Stable-Decay）** | **极优（同等预算持平或反超 Cosine）** | **极高**（主干永留 Stable 平台，按需分叉退火） | **极强**（10%–20% 退火窗口切换高质语料收益巨大） | 低（仅需关注 Stable LR 与退火比例） | **DeepSeek-V3、Qwen2.5、MiniCPM、Llama-3 退火阶段** |

#### 表 2：生产级解码采样策略全景对比

| 解码策略 | 核心参数与典型值 | 代码 / 数学 / JSON | 通用对话 / RAG | 创意写作 | 推理额外延迟与显存开销 | 主要风险 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **Greedy（贪心）** | `T = 0.0` | **极佳（首选）** | 中（偏机械） | 差（易复读） | 最低（仅 1 次 `argmax`） | 长文本陷入死循环复读 |
| **Beam Search（束搜索）** | `num_beams = 4` | 中（翻译/摘要佳） | 差 | 极差 | **极高（KV-Cache 翻 $B$ 倍）** | 开放对话产生“平庸空洞废话”，现代 LLM 聊天已基本淘汰 |
| **Temp + Top-k** | `T=0.7, k=40` | 中 | 良 | 良 | 低（部分排序 $O(V)$） | 固定 $k$ 无法自适应分布熵（高确定性语境仍留垃圾词） |
| **Temp + Top-p（核采样）** | `T=0.7, p=0.9` | 良（需低温） | **极佳（行业默认）** | 良 | 中（全词表排序 $O(V\log V)$） | 高温 $T > 1.0$ 时极易放行上百个极低概率长尾词 |
| **Temp + Min-p** | `T=1.0~1.3, min_p=0.08` | 良 | **极佳** | **极佳（首选）** | **低（无需全排序！仅求 `max` + 阈值掩码）** | 若 `min_p` 设太大（如 `>0.3`）会退化为近似贪心 |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：梯度累积未按总有效 Token 归一化，导致等效学习率暴涨与短样本梯度劫持

- **① 事故现象**：
  团队单卡 4-Batch SFT 微调一切正常，为了凑够全局 Batch=32 开启 `grad_accum_steps = 8`。上线第一版后 Loss 在前 50 步剧烈震荡甚至飙升发散；修复“忘除 8”后，又发现同样有效大 Batch 下，开了 `grad_accum=8` 的验证集 Loss 始终比 8 卡单步直跑高出 `0.12`，且模型变得极度偏爱输出简短敷衍回答！
- **② 根因链**：
  - 第一轮 Bug：工程师写成了循环 8 次 `loss.backward()` 却忘记缩放，导致累积梯度放大 8 倍——虽然 AdamW 一阶/二阶矩一定程度抵消了梯度尺度，但全局 `clip_grad_norm_(1.0)` 的实际触发阈值相当于被悄悄压窄了 8 倍，且 `eps` 比例失衡。
  - 第二轮隐蔽 Bug（著名的 **Variable-Length Grad-Accum Bug**）：SFT 数据包含长代码（1000 回复 Token）和短问答（10 回复 Token），每步默认 `F.cross_entropy(..., reduction="mean") / 8` 导致含短问答的 Micro-Batch 中每个 Token 获得了含长代码 Micro-Batch Token **高达 `100×` 的梯度权重**，把模型活生生训成了“只背短回复”！
- **③ 诊断命令 / 检查脚本（10 行黄金等价探针）**：
  ```python
  # 在 CI 里永久运行的梯度累积比特级等价测试（故意构造不均匀有效 Token 数！）
  def verify_grad_accum_equivalence(model_fn, micro_batches, pad_id=-100):
      m1, m2 = model_fn(), model_fn()
      m2.load_state_dict(m1.state_dict())
      # 基准：拼成单一大 Batch 直接算全局有效 Token 平均 Loss
      X_all = torch.cat([x for x, _ in micro_batches], dim=0)
      Y_all = torch.cat([y for _, y in micro_batches], dim=0)
      F.cross_entropy(m1(X_all).view(-1, m1.vocab_size), Y_all.view(-1), ignore_index=pad_id).backward()
      # 累积：按宏观总有效 Token 数归一化
      total_valid = sum((y != pad_id).sum().item() for _, y in micro_batches)
      for xb, yb in micro_batches:
          loss_sum = F.cross_entropy(m2(xb).view(-1, m2.vocab_size), yb.view(-1), ignore_index=pad_id, reduction="sum")
          (loss_sum / total_valid).backward()
      max_diff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m1.parameters(), m2.parameters()))
      assert max_diff < 1e-5, f"Grad-accum mismatch! max_diff={max_diff:.2e}"
  ```
- **④ 生产修复与防回归门禁**：
  - 修复：所有带 Padding/Mask 的梯度累积训练（含 DDP/FSDP `no_sync()` 区间）一律使用 `reduction="sum"` 并除以跨 Micro-Batch / 跨卡 `AllReduce` 后的真实总有效 Token 数；在预训练等长无 Padding 打包（Sequence Packing）下再简化为除以 `accum_steps`。
  - CI 防回归门禁：将上述 `verify_grad_accum_equivalence` 纳入训练框架必跑单测，覆盖不等长与全 Padding 边界！

#### 事故 2：把 `weight_decay=0.1` 误加到 `RMSNorm.weight`（与 `bias`），引发深层激活萎缩与收敛停滞

- **① 事故现象**：
  某团队从零预训练一个 1.3B 现代 Transformer，直接使用了一行看似干净的代码 `torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)`。前 5000 步 Loss 下降正常，但到第 20,000 步后验证集 PPL 诡异卡死不再下降，比同类论文基线高了 `1.8` 个点。
- **② 根因链**：
  `model.parameters()` 把 65 个 `RMSNorm.weight`（初始全 `1.0`）全部塞进了 `weight_decay = 0.1` 组！经过 20,000 步后，$(1 - 3\times 10^{-4} \times 0.1)^{20000} \approx e^{-0.6} \approx \mathbf{0.55}$——在缺乏大梯度反向抗衡的通道上，RMSNorm 增益 $\gamma$ 被硬生生往 `0` 砍掉近一半，导致进入注意力与 SwiGLU 的有效信号幅度持续塌缩、有效学习率在归一化层与线性层之间严重失配！
- **③ 诊断命令 / 检查脚本（启动前参数分组体检器）**：
  ```python
  def audit_optimizer_param_groups(model, optimizer):
      id2name = {id(p): n for n, p in model.named_parameters()}
      for gi, pg in enumerate(optimizer.param_groups):
          wd = pg["weight_decay"]
          bad = [id2name[id(p)] for p in pg["params"] if wd > 0.0 and (p.ndim < 2 or "norm" in id2name[id(p)].lower())]
          assert not bad, f"CRITICAL: weight_decay={wd} mistakenly applied to 1D/Norm params: {bad[:5]}"
          print(f"Group {gi}: wd={wd:<5} | tensors={len(pg['params']):3d} | numel={sum(p.numel() for p in pg['params']):,}")
  ```
- **④ 生产修复与防回归门禁**：
  - 修复：永远通过专用工厂函数 `build_adamw_param_groups(model, weight_decay)` 显式按 `p.ndim >= 2`（且排除任何 `norm` / `bias`）拆分参数组，同时按 `id(p)` 去重防止 Weight Tying 重复注册。
  - CI 防回归门禁：训练脚本进入第 0 步前强制调用 `audit_optimizer_param_groups`，违规直接 `AssertionError` 拒启！

#### 事故 3：采样管线忘保 Top-1 或先做 Top-p 再除温度，线上突发 `multinomial` `NaN` 崩卡事故

- **① 事故现象**：
  在线推理网关上线自定义 PyTorch 采样器一周后，每隔几小时就随机在某张 GPU 上抛出致命异步异常：`RuntimeError: CUDA error: device-side assert triggered — probability tensor contains either inf, nan or element < 0`，直接把整张推理卡上的 64 个并发请求全部打挂重启！
- **② 根因链**：
  排查出三条交织的致命代码路径：
  1. 某客户业务请求传了 `top_p=0.5`，而当时模型极度确信第 1 个词的概率 $p_{(1)} = 0.92 > 0.5$。采样器把核掩码写成了 `remove = torch.cumsum(sorted_probs, dim=-1) > top_p` 却**漏写了 `remove[0] = False`**！结果连第 1 个词都被置成 `-inf`，整行全 `-inf` 经 `softmax` 算出全 `NaN`，送入 `torch.multinomial` 当场触发 CUDA `device-side assert` 炸毁整个 CUDA Context！
  2. 另一条路径中，用户传了 `temperature = 0.001` 且在 `bfloat16` 下直接 `logits / 0.001`，产生 `+inf` 导致 `softmax` 出现 `inf / inf = NaN`。
  3. 还有一处代码先按 `top_p` 截断再除以 `temperature`，导致低温请求频繁泄出低分异常词。
- **③ 诊断命令 / 检查脚本（极端边界模糊测试）**：
  ```python
  # 采样器上线前必过的 5 项极端压力测试（Fuzzing Gate）
  def fuzz_sampler(sample_fn):
      cases = [
          ("greedy_zero_temp", torch.tensor([3.0, 1.0, -5.0]), dict(temperature=0.0)),
          ("tiny_top_p_high_p1", torch.tensor([10.0, 0.0, -5.0]), dict(temperature=1.0, top_p=0.01)),
          ("extreme_low_temp_bf16", torch.tensor([50.0, 49.0, -10.0], dtype=torch.bfloat16), dict(temperature=1e-4, top_p=0.9)),
          ("all_equal_logits", torch.zeros(100), dict(temperature=0.7, top_k=5, top_p=0.5)),
          ("large_neg_logits", torch.tensor([-1e4, -1e4 - 1.0, -1e4 - 2.0]), dict(temperature=0.8, top_p=0.8)),
      ]
      for name, lg, kw in cases:
          tid = sample_fn(lg, **kw)
          assert 0 <= tid < lg.numel(), f"Sampler failed on {name}: got {tid}"
  ```
- **④ 生产修复与防回归门禁**：
  - 修复：① 入口强制 `logits.detach().float()` 升 FP32 并检查 `torch.isfinite`；② 特判 `temperature == 0.0`（或 `< 1e-5`）直接走 `argmax`；③ 严格按 **Penalty → Temperature → Top-k → Min-p → Top-p (`remove[0]=False`) → Softmax → Multinomial** 顺序执行；④ 兜底处理 `probs` 极端下溢（若全零则回退 `argmax`）。
  - CI 防回归门禁：将上述 `fuzz_sampler` 写入 PR 门禁，任何采样逻辑改动必须全绿通过。

---

## 3. 工程实战与渐进式生产代码

下面是一段**零下载、纯 PyTorch CPU 约 2 秒即可跑完**的完整生产级 Mini-LLM 训练与采样引擎脚本，一站式验证五大工程关键机制：
1. **Cosine vs WSD（`1-sqrt` 退火）** 双学习率调度器实测对比；
2. **不等长 Micro-Batch（`4 + 12` 序列）Token-Sum 梯度累积** 与单次 16-Batch 的梯度比特级等价校验；
3. **参数分组 AdamW**（2D 矩阵衰减 / 1D 归一化与偏置零衰减 + Weight Tying 去重）；
4. **零误差断点续训 Checkpoint**（在第 60 步保存 `model + optimizer + RNG` 状态并在新实例上恢复 Weight Tying 续训，对比连续跑 120 步的 Loss 最大误差为 `0.00e+00`！）；
5. **工业六步规范采样器**（支持 CTRL 符号感知 `repetition_penalty`、`T=0` 贪心、`Temperature`、`Top-k`、`Min-p`、`Top-p`）。

```python
import io
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_lr_cosine(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    """三段式线性预热 + 余弦退火 + 下限截断。"""
    if warmup > 0 and step < warmup:
        return max_lr * (step / warmup)
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def get_lr_wsd(step: int, max_lr: float, min_lr: float, warmup: int, stable_end: int, total: int) -> float:
    """现代 WSD（Warmup-Stable-Decay）调度器，退火阶段采用 1-sqrt 曲线。"""
    if warmup > 0 and step < warmup:
        return max_lr * (step / warmup)
    if step < stable_end:
        return max_lr
    if step >= total:
        return min_lr
    u = (step - stable_end) / max(1, total - stable_end)
    decay_factor = 1.0 - math.sqrt(u)
    return min_lr + decay_factor * (max_lr - min_lr)


def build_adamw_param_groups(model: nn.Module, weight_decay: float = 0.05) -> list[dict]:
    """按参数维度严格分组（2D+ 衰减 / 1D 不衰减），并按 id() 去重保护 Weight Tying。"""
    decay, no_decay, seen = [], [], set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.ndim >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def clip_global_grad_norm_(parameters, max_norm: float, eps: float = 1e-6) -> float:
    """纯手写 FP32 全局 L2 梯度裁剪：严格保方向、原地缩放并返回裁剪前总范数。"""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_norm = math.sqrt(sum(g.detach().float().pow(2).sum().item() for g in grads))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)
    return total_norm


def sample_next_token_prod(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    repetition_penalty: float = 1.0,
    seen_tokens: list[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """工业规范六步采样管线：Penalty -> T==0 Greedy -> Temp -> Top-k -> Min-p -> Top-p。"""
    if logits.ndim != 1:
        raise ValueError(f"logits must be 1D, got {tuple(logits.shape)}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    x = logits.detach().float().clone()

    # 1. CTRL 符号感知重复惩罚（正值除、负值乘，防止把负分越压越高！）
    if repetition_penalty != 1.0 and seen_tokens:
        for tid in set(seen_tokens):
            x[tid] = x[tid] / repetition_penalty if x[tid] > 0 else x[tid] * repetition_penalty

    # 2. 确定性贪心短路（绝不除以 0.0！）
    if temperature == 0.0:
        return int(torch.argmax(x).item())

    # 3. 温度缩放（必须位于 Top-k / Min-p / Top-p 之前！）
    x = x / temperature

    # 4. Top-k 截断
    if top_k is not None and 0 < top_k < x.numel():
        kth = torch.topk(x, top_k).values[-1]
        x = x.masked_fill(x < kth, float("-inf"))

    # 5. Min-p 相对底线截断（p_i >= min_p * p_max）
    if min_p is not None and 0.0 < min_p < 1.0:
        probs_pre = torch.softmax(x, dim=-1)
        x = x.masked_fill(probs_pre < min_p * probs_pre.max(), float("-inf"))

    # 6. Top-p (Nucleus) 核采样（强制 remove[0]=False 杜绝全 -inf -> NaN！）
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(x, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum_probs - sorted_probs) >= top_p
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        chosen = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        return int(sorted_idx[chosen].item())

    probs = torch.softmax(x, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


class MiniBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class MiniLM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 32, heads: int = 4, block_size: int = 16):
        super().__init__()
        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(block_size, d)
        self.blk = MiniBlock(d, heads)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        # 现代初始化规范：词嵌入 std=0.02，确保初始交叉熵 Loss 贴近理论值 ln(V)！
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        self.head.weight = self.emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        h = self.blk(self.emb(idx) + self.pos(torch.arange(T, device=idx.device)))
        return self.head(self.ln_f(h))


def train_and_verify(data, V, T, sched_name: str, resume_at: int | None = None):
    torch.manual_seed(42)
    gen = torch.Generator().manual_seed(42)
    model = MiniLM(V, d=32, heads=4, block_size=T)
    pgs = build_adamw_param_groups(model, weight_decay=0.05)
    opt = torch.optim.AdamW(pgs, lr=6e-3, betas=(0.9, 0.95))
    losses, max_gnorm = [], 0.0
    for step in range(120):
        lr = (
            get_lr_cosine(step + 1, 6e-3, 6e-4, 15, 120)
            if sched_name == "Cosine"
            else get_lr_wsd(step + 1, 6e-3, 6e-4, 15, 90, 120)
        )
        for pg in opt.param_groups:
            pg["lr"] = lr
        b_ix = torch.randint(0, len(data) - T - 1, (16,), generator=gen)
        xb = torch.stack([data[i : i + T] for i in b_ix])
        yb = torch.stack([data[i + 1 : i + T + 1] for i in b_ix])  # 关键：右移 1 位！
        loss = F.cross_entropy(model(xb).view(-1, V), yb.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = clip_global_grad_norm_(model.parameters(), max_norm=1.0)
        max_gnorm = max(max_gnorm, gn)
        opt.step()
        losses.append(loss.item())

        # 在 step == resume_at 处演示完整 Checkpoint 保存 + 零误差断点续训（含恢复 Weight Tying！）
        if resume_at is not None and step == resume_at:
            buf = io.BytesIO()
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": gen.get_state()}, buf)
            buf.seek(0)
            ckpt = torch.load(buf, weights_only=False)
            model = MiniLM(V, d=32, heads=4, block_size=T)
            model.load_state_dict(ckpt["model"])
            model.head.weight = model.emb.weight  # 重新绑定，防序列化断链！
            opt = torch.optim.AdamW(build_adamw_param_groups(model, 0.05), lr=6e-3, betas=(0.9, 0.95))
            opt.load_state_dict(ckpt["opt"])
            gen.set_state(ckpt["rng"])
    return model, losses, max_gnorm, pgs


if __name__ == "__main__":
    torch.set_num_threads(1)
    corpus = "alpha beta gamma delta. alpha beta gamma delta. " * 25
    chars = sorted(set(corpus))
    stoi, itos = {c: i for i, c in enumerate(chars)}, {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)
    V, T = len(chars), 16

    # 1. 不均匀 Micro-Batch (4 + 12) Token-Sum 梯度累积 vs 单大 Batch (16) 精确等价验算
    torch.manual_seed(0)
    m_macro, m_accum = MiniLM(V, 32, 4, T), MiniLM(V, 32, 4, T)
    m_accum.load_state_dict(m_macro.state_dict())
    m_accum.head.weight = m_accum.emb.weight
    ix = torch.arange(0, 16)
    X = torch.stack([data[i : i + T] for i in ix])
    Y = torch.stack([data[i + 1 : i + T + 1] for i in ix])
    F.cross_entropy(m_macro(X).view(-1, V), Y.view(-1)).backward()
    total_toks = Y.numel()
    for xb, yb in ((X[:4], Y[:4]), (X[4:], Y[4:])):
        (F.cross_entropy(m_accum(xb).view(-1, V), yb.view(-1), reduction="sum") / total_toks).backward()
    max_gdiff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m_macro.parameters(), m_accum.parameters()))
    print(f"[GradAccum Parity] Uneven (4+12) token-sum vs 16-batch max grad diff = {max_gdiff:.2e}")

    # 2. Cosine vs WSD 收敛对比 + Checkpoint 断点续训比特级一致性校验
    for sched in ("Cosine", "WSD"):
        m, ls, mgn, pgs = train_and_verify(data, V, T, sched)
        m.eval()
        ctx = [stoi[c] for c in "alpha beta "]
        with torch.inference_mode():
            for _ in range(18):
                inp = torch.tensor([ctx[-T:]], dtype=torch.long)
                ctx.append(sample_next_token_prod(m(inp)[0, -1], temperature=0.0))
        print(
            f"[{sched:6s}] init={ls[0]:.4f} (lnV={math.log(V):.2f}) -> mid={ls[59]:.4f} -> final={ls[-1]:.4f} "
            f"| max_gnorm={mgn:.2f} | gen={''.join(itos[i] for i in ctx)!r}"
        )
        if sched == "WSD":
            _, ls_res, _, _ = train_and_verify(data, V, T, "WSD", resume_at=59)
            resume_diff = max(abs(a - b) for a, b in zip(ls, ls_res))
            print(f"[Ckpt Resume] WSD continuous vs resumed@step60 max loss diff = {resume_diff:.2e}")
            print(f"[ParamGroups] decay(2D+)={sum(p.numel() for p in pgs[0]['params']):,} | no_decay(1D)={sum(p.numel() for p in pgs[1]['params']):,}")
```

### 3.1 预期量化输出对照表（CPU 实测基准）

| 审计校验项 | 预期精确数值 / 实测输出 | 工程物理含义与验收红线 |
| :--- | :--- | :--- |
| **不均匀 `(4+12)` Token-Sum 累积 vs 16-Batch 梯度差** | `max_grad_diff = 8.94e-08` | 证明 `reduction="sum" / total_valid_tokens` 在变长/不均匀微批下严格等价于大 Batch |
| **初始交叉熵 Loss vs 理论底线 $\ln(V)$** | `2.4886` vs `ln(12) = 2.48` | 验证 `std=0.02` 初始化健康无爆炸，未泄露未来标签 |
| **Cosine 120 步收敛轨迹与贪心续写** | `2.4886 -> 0.1016 -> 0.0757` (`max_gnorm=2.22`)，续写 `'alpha beta gamma delta. alpha'` | Loss 下降 **`97%`**，准确学会完整周期规律与超窗口续写 |
| **WSD（1-sqrt 退火）120 步收敛轨迹** | `2.4886 -> 0.0918 -> 0.0646` (`max_gnorm=6.65`)，续写 `'alpha beta gamma delta. alpha'` | 恒定高 LR 巡航 + 后 25% `1-sqrt` 快速退火，终态 Loss 甚至优于 Cosine |
| **Checkpoint 第 60 步断点续训一致性** | `max_loss_diff = 0.00e+00` | 模型权重、Weight Tying 别名、AdamW 动量与采样器 RNG 全量恢复，实现**比特级无缝续训** |
| **AdamW 参数分组统计** | `decay(2D+)=13,184` \| `no_decay(1D)=480` | 所有 1D `LayerNorm`/偏置参数被精准隔离在 `wd=0.0` 安全组 |

### 3.2 收官练习 · 接回自己的分词器与模型（`train_bpe_lm` 集成契约）

完成前两课的 `ByteLevelBPE`（`bpe-tokenizer`）与 `ModernTransformerLM`（`modern-transformer`）后，在本课 `./labs/exercise.py` 中实现终极收官函数 `train_bpe_lm(tokenizer, model_type, train_text, valid_text, prompt, *, steps=30, seq_len=12, max_new_tokens=6)`。单测会把你前两课亲手写出的两个类直接注入进来，保留已有字符模型作为对照，打通整个 Stage 0B 的“分词 → 现代架构 → 训练 → 留出评估 → 续写解码”大闭环：

1. **严防数据泄露的分词器拟合**：准备两篇不同的文档分别作为 `train_text` 和 `valid_text`；**仅用 `train_text` 学习 BPE（目标词表 `vocab_size=264`）**，再用学好的同一个分词器分别编码训练与验证文档（绝不可把验证文档混入 BPE 统计！）。随后用实际词表长度 `len(tokenizer.vocab)` 实例化 `ModernTransformerLM`（配置 `d_model=24, n_layers=1, n_heads=4, n_kv_heads=2, max_seq_len=seq_len` 开启 2:1 GQA）。
2. **右移训练与精确无重叠留出验证**：从训练 Token 序列抽取长度为 `seq_len + 1` 的窗口（前 `seq_len` 作输入，右移 1 位作目标）完成 `steps` 步优化。训练后切换到 `model.eval()` + `torch.inference_mode()`，按顺序把验证文档切分为每组至多 `seq_len` 个预测位置的非重叠块（步长 `seq_len`，每块取 `valid_ids[start : start + seq_len + 1]`），让验证文档中的**每一个下一词目标恰好计入一次**！用总负对数似然（`reduction="sum"`）除以验证目标总数 `len(valid_ids) - 1`，末尾不足 `seq_len` 的短块按实际长度精确累加。
3. **贪心续写与跨分词器公平评估指标（BPB）**：用同一 BPE 编码 `prompt`，逐步裁剪上下文 `generated[-seq_len:]` 并贪心（`temperature=0.0`）续写 `max_new_tokens` 个词元，最后一次性 `tokenizer.decode(generated)` 还原文本，返回字典 `{"model": ..., "train_losses": ..., "validation_loss": ..., "generated_ids": ..., "text": ...}`。
   > **跨分词器评测黄金法则（Bits-Per-Byte, BPB）**：永远不要拿字符级模型和 BPE 模型的单 Token 交叉熵 Loss 直接比大小！词表越大，每个 Token 承载的信息越多、单 Token Loss 天然越高。跨分词器公平对比的唯一通用货币是 **每字节负对数似然（NLL-per-byte）或每字节比特数（BPB）**：
   > $$\text{BPB} = \frac{\sum \text{NLL}_{\text{nats}}}{\text{UTF-8 总字节数} \times \ln 2}$$

### 3.3 训练与解码调优检查清单（Tuning Checklist）

- **第 0 步 Overfit Sanity Check（Karpathy 第一定律）**：在大规模拉起多卡训练前，先拿 1 个单 Batch 跑 100 步；如果 Loss 不能压到 `< 0.05`，必然存在目标未右移、因果掩码写反、学习率错数量级或梯度断流 Bug，严禁开跑！
- **监控四联仪（必看指标）**：每步记录 `train_loss`、`grad_norm`（裁剪前原始范数，常态应稳定在 `0.2–1.5`，连续尖峰即早期预警）、`lr`、`tok/s`，每固定 Token 间隔记录 `val_bpb`（留出文档防背诵过拟合）。
- **AdamW 超参基准**：预训练默认 `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.1`（2D+ 矩阵）与 `0.0`（1D Norm/Bias），`clip_grad_norm_(1.0)`；`zero_grad(set_to_none=True)` 省去梯度显存清零带宽。
- **线上解码默认预设**：代码/工具调用/数学题锁 `T=0.0`（或 `T=0.1`）；通用对话 `T=0.7, top_p=0.9`；创意长文 `T=1.0~1.2, min_p=0.06~0.10` + 轻量 `presence_penalty=0.1~0.3`。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码解剖 × 顶会论文合流

### 4.1 多源知识融通与训练/采样范式全景矩阵

| 标杆来源 | 核心训练/采样范式 | 你将直接带进生产环境的工程细节 |
| :--- | :--- | :--- |
| **`karpathy/nanoGPT`** | `train.py` + `model.py`（`configure_optimizers`, `get_lr`, `generate`） | ① 按 `p.dim() >= 2` 自动切分 `decay`/`nodecay` 并开启 `fused=True` CUDA AdamW；② 固定训练心跳 `get_lr → grad_accum → clip_grad_norm_ → step → zero_grad(set_to_none=True)`；③ 生成前强制 `idx[:, -block_size:]` 防越界 |
| **`karpathy/nanochat`** | 现代分层优化（Embedding/LM Head 用 AdamW + 隐藏层 2D 矩阵用 Muon 正交化优化器）+ Prefill/Decode 解耦引擎 | 将训练循环与带 KV-Cache 的流式推理引擎彻底分层，直接对接 Stage 3 推理系统；同时演示无冗余抽象下的高 MFU 工程美学 |
| **`stanford-cs336/assignment1-basics`** | 全手写 `AdamW`、`get_lr_cosine_schedule`、`gradient_clipping`、`get_batch`、`save/load_checkpoint` 与 `decode` | 极度强调**数值正确性与可复现性**：独立单测验证 LR 曲线边界、梯度裁剪精确 L2 缩放、Checkpoint 保存模型+优化器双状态无缝续训 |
| **`pytorch/torchtitan`** | PyTorch 官方大规模 LLM 分布式预训练标杆（FSDP2 + TP + CP + `torch.compile`） | 展示单机玩具循环如何无痛升级到千卡集群：DTensor 跨卡全局 `clip_grad_norm_`（`foreach=True` 融合核）、WSD/Cosine 调度器解耦、异步分布式 Checkpoint（DCP）与确定性数据流恢复 |
| **`rasbt/LLMs-from-scratch`** | 第 5 章全景拆解预训练循环、训练/验证 Loss 曲线监控、Temperature 分布直方图与 Top-k 采样对比 | 强调“留出验证集监控”与“先过拟合微型样本再扩规模”的工程卫生规范 |
| **`karpathy/micrograd`** | 把 `train_loop` 还原到最质朴的 `forward → zero_grad → backward → update` 四拍 | 提醒我们不管模型从 10 个参数涨到 1 万亿参数、套上 ZeRO/FSDP/FP8 与 3D 并行，训练心跳的本质永远是这四拍的严格数学守恒 |

---

### 4.2 标杆开源项目源码深度解剖（数据结构 + 核心代码逐行批注）

#### 1. `karpathy/nanoGPT`（`model.py` & `train.py`）——单机现代训练循环的教科书黄金模板

```python
# 1) 源自 karpathy/nanoGPT/model.py：工业级 AdamW 参数分组与融合 CUDA 内核探测
def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
    param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
    # 铁律：所有 2D+ 矩阵（线性层与 Embedding）做衰减；所有 1D（LayerNorm/RMSNorm/bias）零衰减！
    decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    # fused=True 将全模型所有参数的 AdamW 更新融合成单次/极少数 CUDA Kernel Launch，消除数百次 Python 调度开销！
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == "cuda"
    return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)

# 2) 源自 karpathy/nanoGPT/train.py：带混合精度、DDP no_sync 梯度累积与梯度裁剪的完整一步心跳
for micro_step in range(gradient_accumulation_steps):
    if ddp:
        # 仅在最后一个 micro_step 才触发跨卡 AllReduce 梯度同步，前 K-1 步本地纯累积省通信！
        model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
    with ctx:  # torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
        logits, loss = model(X, Y)
        loss = loss / gradient_accumulation_steps  # 等长无 Padding 预训练可简化为除以 K
    X, Y = get_batch("train")  # 在 GPU 反向计算的同时异步预取下一个 micro-batch，隐藏 IO 延迟！
    scaler.scale(loss).backward()

if grad_clip != 0.0:
    scaler.unscale_(optimizer)  # 若启用 FP16 GradScaler，裁剪前必须先反缩放回真实梯度量级！
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)  # 释放 .grad 引用，免除全量 HBM memset 写零！
```

#### 2. `stanford-cs336/assignment1-basics`——手写优化器与 Checkpoint 契约的“去黑盒化”解剖

Stanford CS336 明确禁止调用 `torch.optim.AdamW`，要求你亲手写出以下 25 行代码，亲眼看见解耦权重衰减与动量状态在内存中的真实运转：

```python
# 源自 stanford-cs336/assignment1-basics 核心设计模式（逐行批注）
class AdamWFromScratch(torch.optim.Optimizer):
    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)  # 一阶动量 (4B/param)
                    state["v"] = torch.zeros_like(p)  # 二阶动量 (4B/param)
                state["t"] += 1
                t, m, v = state["t"], state["m"], state["v"]

                # 1. 原地更新一阶、二阶指数滑动平均（不分配新大张量）
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)

                # 2. 高效合并偏差修正系数到等效步长 alpha_t，少做两次全张量除法！
                alpha_t = lr * math.sqrt(1.0 - b2 ** t) / (1.0 - b1 ** t)

                # 3. 先执行纯净自适应步进，再执行完全解耦的权重衰减（两者顺序无关，均不互相污染！）
                p.addcdiv_(m, v.sqrt().add_(eps), value=-alpha_t)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)  # 严格对应 theta <- (1 - eta*lambda) * theta！
```
> **注意第 2 步那个极其精妙的数值优化**：把 $\frac{\hat{m}_t}{\sqrt{\hat{v}_t}} = \frac{m_t / (1-\beta_1^t)}{\sqrt{v_t / (1-\beta_2^t)}}$ 化简成标量 `alpha_t = lr * sqrt(1 - b2^t) / (1 - b1^t)`，再直接对未修正的 `m` 和 `v` 做一次融合 `addcdiv_`，**省去了整整两次全参数 HBM 读写**！（这也是 PyTorch 官方 C++ `AdamW` 内核的标准写法！）

#### 3. `pytorch/torchtitan`——从单机到千卡 FSDP2/DTensor 的全局裁剪与并行优化演进

当你的模型从本章单机 CPU 扩展到千卡集群时，你在本章手写的 `clip_grad_norm_` 只需做两处分布式演进即可直接用于 405B 大模型（见 `torchtitan/distributed/utils.py`）：
1. **局部平方和 + 跨分片 AllReduce**：在 FSDP2 / Tensor Parallelism 下，每个参数被分片成 `DTensor` 分布在多张卡上。`clip_grad_norm_` 先用 `foreach=True` 批量 CUDA Kernel 在单卡上一次算出所有本地分片梯度的平方和，再跨分片维度做一次极轻量的 **单标量 `AllReduce(SUM)`** 拼出全局精确的 $\|g\|_2^2$，最后每张卡用同一个全局标量 `scale` 原地缩放各自本地分片——**数学结果与单机全量裁剪完全一致！**
2. **线上高吞吐采样引擎对接（vLLM `Sampler`）**：在本章的循环里我们用 Python 逐条处理 1D `logits: (V,)`；在线上服务 Batch=256、$V = 152{,}064$ 时，vLLM 把整批 `(256, 152064)` 的温度向量、Top-k 向量、Top-p 向量、Min-p 向量打包成 GPU 张量，用融合 Triton/CUDA / FlashInfer Rejection-Sampling Kernel 在 **< 0.3 ms** 内一次性并行完成全部 256 条请求的混合采样，彻底消除 Python 循环与 Host-Device 同步气泡！

---

### 4.3 核心奠基与前沿论文精要及本地复现桥梁

| 论文与发表出处 | 核心命题与颠覆性洞见 | 关键量化结论 | 本章/本地复现桥梁 |
| :--- | :--- | :--- | :--- |
| **Loshchilov & Hutter (ICLR 2019)**<br>*Decoupled Weight Decay Regularization (AdamW)* | 首次严格证明 L2 正则与 Weight Decay 在自适应优化器（Adam）中并不等价，提出将权重衰减彻底解耦出动量计算。 | 在相同算力下显著缩小 Adam 与带精细调参 SGD 之间的泛化鸿沟，并让最优学习率 $\eta$ 与衰减率 $\lambda$ 近乎正交可独立调优，成为几乎所有 Transformer 的默认优化器。 | 在 2.5 节手算账本中直接对比 `W[0,0]` 在 AdamW (`0.998844`) vs L2-Adam (`0.998944`) 的数值失真；并在 4.2 节剖析 CS336 手写实现。 |
| **Holtzman et al. (ICLR 2020)**<br>*The Curious Case of Neural Text Degeneration* | 揭示开放式语言生成中的 **Likelihood Trap（概率陷阱）**：贪心与 Beam Search 等最大化概率解码导致高频重复退化；提出随分布熵自适应的 **Nucleus（Top-p）采样**。 | 人类自然语言每步词元概率在宽广区间内剧烈起伏，而 Beam Search 很快掉进高概率低熵重复环；Top-p 在多种生成基准上的流畅度与多样性大幅领先贪心、Beam Search 与固定 Top-k。 | 在 `./labs/exercise.py` 亲手实现 `sample_next_token` 的 Top-p 逻辑（含 `remove[0]=False` 边界护栏），并在 2.5 节手算核截断重归一化。 |
| **Hu et al. (2024, MiniCPM) & Hägele et al. (2024)**<br>*MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (WSD Schedule)* | 打破 Cosine Annealing 必须预先锁定总步数的枷锁，系统提出并大范围验证 **WSD（Warmup-Stable-Decay）** 调度器与 `1-sqrt` 快速退火曲线。 | 仅需在 Stable 恒定高 LR 平台末尾附加 10%–20% 退火阶段，最终 Loss 即可追平甚至超越精心调校的 Cosine，同时解锁“永续预训练 + 多路数据退火实验”工业流水线。 | 在本章第 3 节代码中直接实现了 `get_lr_wsd` 并与 `get_lr_cosine` 同种子实测对比（120 步终态 Loss `0.0646` vs `0.0757`）！ |
| **Kaplan et al. (2020) & Hoffmann et al. (NeurIPS 2022, Chinchilla)**<br>*Training Compute-Optimal Large Language Models* | 建立计算量 $C \approx 6ND$ 与参数规模 $N$、训练 Token 数 $D$ 之间的幂律 Scaling Laws；Chinchilla 修正了 Kaplan 的模型偏大结论，指出**训练计算最优配比为 $D \approx 20 N$**。 | 70B 参数的 Chinchilla（训 1.4T Tokens）以 1/4 参数量完胜 280B Gopher（训 300B Tokens）；而现代 **Llama-3-8B 训了 15T Tokens（$D \approx 1875 N$！）**，主动“推理最优过度训练”以把线上服务成本压到极致。 | 结合上一章推导的 $6ND$ 账本，可一键估算任意模型达到 Chinchilla 最优（20N）或 Llama-3 级过训所需的精确 GPU-Hours。 |
| **Nguyen et al. (2024, arXiv:2407.01082)**<br>*Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs* | 指出 Top-p 在高温（$T \ge 1.0$）下会放行大量极低概率长尾垃圾词，提出按相对峰值比例截断的 **Min-p 采样**（$p_i \ge p_{\text{base}} \cdot p_{\max}$）。 | 在高温创意写作、数学多样性采样（Pass@k）与指令遵循评测中，Min-p 显著优于 Top-p/Top-k，且只需单趟求 `max` 无需全词表排序，成为 `llama.cpp` 与 vLLM 核心特性。 | 已集成在本章第 3 节 `sample_next_token_prod` 中，且可在第 6 节 Stretch Challenge 2 中亲手对比高温 `T=1.5` 下 Top-p 与 Min-p 的连贯性差距！ |

---

### 4.4 融通溯源速查与跨节点知识网

本节点是 **Stage 0B（从零造 LLM）的收官闭环站**，把前面 5 课的所有零件点火拉通，并正式打开通往 Stage 3（推理引擎）与 Stage 4（分布式训练）的大门：

- **上游前置依赖（核心组件汇合）**：
  - [组装现代 Transformer（`modern-transformer`）](/notes/00b-llm-from-scratch/modern-transformer/)：提供 `ModernTransformerLM` 骨架、`RMSNorm` 1D 参数（本节 No-Decay 保护对象）与 Weight Tying（本节 Checkpoint 续训必须重绑的对象）。
  - [BPE 分词器（`bpe-tokenizer`）](/notes/00b-llm-from-scratch/bpe-tokenizer/)：本节 `train_bpe_lm` 收官练习的直接输入，以及 BPB（Bits-Per-Byte）跨分词器评估基准。
  - [Micrograd 自动微分（`micrograd-autograd`）](/notes/00b-llm-from-scratch/micrograd-autograd/) & [线代与概率直觉（`linalg-prob-intuition`）](/notes/00b-llm-from-scratch/linalg-prob-intuition/)：交叉熵损失、Softmax 数值稳定性与反向传播梯度的理论起点。
  - [测试与调试工程（`testing-debugging`）](/notes/00a-zero-foundations/testing-debugging/)：红灯驱动 Kata、随机种子固定（Determinism）与梯度等价断言等测试方法论。
- **下游直接衔接（走向真实集群与生产引擎）**：
  - [KV-Cache 与 Prefill/Decode 两阶段（`kv-cache-phases`）](/notes/03-ai-infra-basics/kv-cache-phases/) & [Continuous Batching 调度（`continuous-batching`）](/notes/03-ai-infra-basics/continuous-batching/)：彻底消除本节无缓存自回归的 $O(N^3)$ 冗余计算，把单请求采样循环升级为多请求并发推理引擎。
  - [训练显存账本与 ZeRO/FSDP（`train-memory-zero`）](/notes/04-ai-infra-advanced/train-memory-zero/)：接过本节算出的 AdamW `16 Bytes/param` 显存账本，学习如何将权重、梯度与优化器状态切分到多卡。
  - [数据管线与大规模训练稳定性（`data-pipeline-stability`）](/notes/04-ai-infra-advanced/data-pipeline-stability/)：将本节的梯度裁剪、Loss Spike 监测与 WSD 退火放大到万亿 Token 工业预训练集群。
  - [量化与投机解码（`quant-spec-decode`）](/notes/04-ai-infra-advanced/quant-spec-decode/) & [受约束解码（`constrained-decoding`）](/notes/05-capstone-and-internship/constrained-decoding/)：在采样管线中引入 Draft-Verify 投机采样提速与 FSM/JSON Schema 语法掩码，确保 Agent 工具调用 100% 合法！

---

## 5. 知识掌握清单
### L1 · 核心概念与直觉
- [ ] 能讲清语言模型自监督训练目标如何通过 `y = x` 右移 1 位构造，并能秒识别未右移（Identity Leak）导致的“Loss 归零却复读垃圾”现象
- [ ] 能识别并反驳“AdamW 等于 L2 正则”、“变长 Micro-Batch 直接取 mean 除 K 等于大 Batch”、“Top-p 与 Temperature 顺序无所谓”三大高频误区
- [ ] 能准确区分 `temperature=0`（贪心）、Temperature 缩放、Top-k、Top-p（核采样）与 Min-p 的行为特点及适用业务场景

### L2 · 数学推导与工程实现
- [ ] 能写出 AdamW 的动量更新、偏差修正与解耦权重衰减方程，并从代数上证明为什么 L2-Adam 会扭曲衰减率，以及为何 1D `RMSNorm`/偏置必须排除在衰减之外
- [ ] 能不查表写出线性 Warmup + 余弦退火（Cosine Decay）与现代 **WSD（Warmup-Stable-Decay）** 两种学习率调度函数，并讲清 WSD 为何称霸持续预训练
- [ ] 能从零手写 FP32 全局 L2 梯度裁剪，证明其严格保持梯度方向不变，并能写出变长序列下完全精确的 Token-Sum 梯度累积公式
- [ ] 能独立手算一组 5-Token Logits 经过 `Temperature -> Top-k -> Top-p` 后的精确截断集合与重归一化概率，并解释为什么 CTRL 重复惩罚必须区分正负号
- [ ] 能讲清 `optimizer.zero_grad(set_to_none=True)` 的显存带宽红利、自回归 `idx[:, -block_size:]` 窗口裁剪必要性，以及无缓存生成 $O(N^2 d^2 + N^3 d)$ 复杂度的由来

### L3 · 系统工程与生产排障
- [ ] 能设计零误差断点续训 Checkpoint（含模型权重、Weight Tying 重绑、优化器动量与 RNG 状态），并用 Bits-Per-Byte (BPB) 公平对比不同分词器的留出验证表现
- [ ] 能够独立诊断并修复“变长梯度累积短样本权重劫持”、“误衰减 RMSNorm 引发收敛停滞”与“`remove[0]=False` 缺失导致 `multinomial` 线崩”三类真实生产事故
- [ ] 完成 `./labs/exercise.py` 全部 6 个函数（含串联 BPE 与现代 Transformer 的 `train_bpe_lm` 收官练习）并通过全部 6 项单测与故障演练

---

## 6. 红灯驱动动手 Kata 与进阶挑战
本节点实验室位于 `./labs/`，使用 **PyTorch CPU（Tier 0，零外部下载）**。`TinyCausalLM` 骨架已预置在 `./labs/exercise.py` 中，你可以把全部精力集中在核心训练循环、采样引擎与端到端收官集成上。

### 6.1 标准红灯 → 绿灯 → 故障注入四步走

1. **先看红灯**：在仓库根目录运行：
   ```bash
   python scripts/run-labs.py --node mini-llm-train-gen --no-record
   ```
   确认 6 项单测初始全部为 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，严格保持函数签名与返回值契约，依次实现以下 **6 个核心函数**：
   - **`cosine_lr_schedule(step, max_lr, min_lr, warmup_steps, max_steps) -> float`**：实现线性预热 $[0, T_w)$ → 余弦衰减 $[T_w, T_c]$ → 下限截断 `min_lr`（兼容 `max_steps <= warmup_steps` 退化边界）。
   - **`clip_grad_norm_(parameters, max_norm, eps=1e-6) -> float`**：手写遍历非空 `p.grad`，在 FP32 下累加全局 L2 范数；若 `total_norm > max_norm` 则原地乘以 `max_norm / (total_norm + eps)`，返回**裁剪前**原始范数。
   - **`sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, generator=None) -> int`**：校验 1D `logits`、`temperature >= 0`、`top_k >= 1`、`0 < top_p <= 1`（非法则抛 `ValueError`）；特判 `temperature == 0.0` 返回 `argmax`；否则严格按 **Temperature → Top-k → Top-p（强制保留 Top-1！）→ Multinomial（透传 `generator`）** 采样。
   - **`train_mini_lm(corpus, steps=120, seq_len=16, batch_size=12, d_model=32, n_heads=4, n_layers=2, max_lr=5e-3, seed=42) -> dict`**：构造字符词表 `stoi/itos`、`TinyCausalLM`、2D/1D 分组 AdamW、Cosine LR、右移 1 位训练批次、全局梯度裁剪，返回 `{"model", "stoi", "itos", "loss_history", "initial_loss", "final_loss"}`。
   - **`generate_text(model, stoi, itos, prompt, max_new_tokens, temperature=0.8, top_k=None, top_p=None, seed=42) -> str`**：切换 `model.eval()` 并包裹 `torch.inference_mode()`，每步严格执行 `tokens[-model.block_size:]` 窗口裁剪并调用 `sample_next_token` 续写，返回完整解码字符串。
   - **`train_bpe_lm(tokenizer, model_type, train_text, valid_text, prompt, *, steps=30, seq_len=12, max_new_tokens=6) -> dict`**：收官大集成！仅在 `train_text` 上拟合 `vocab_size=264` 的 `ByteLevelBPE`，实例化 4Q/2KV GQA 的 `ModernTransformerLM`，训练后按顺序无重叠窗口精确计算 `valid_text` 平均 NLL，再贪心续写返回 `{"model", "train_losses", "validation_loss", "generated_ids", "text"}`。
3. **转绿验收**：运行：
   ```bash
   python scripts/run-labs.py --node mini-llm-train-gen
   ```
   目标 **6/6 测试全绿**（覆盖三段式 Cosine LR 精确拐点、手写全局梯度裁剪、贪心/Top-k/Top-p 分布与校验、结构化语料 CPU 收敛 Loss 降幅 `>65%` 且正确贪心续写、超 `block_size` 无越界生成，以及 BPE + 现代 Transformer 全链路留出验证精度匹配至小数点后 4 位！）。
4. **故障注入演练**：运行：
   ```bash
   python scripts/run-labs.py --node mini-llm-train-gen --mode bugs --no-record
   ```
   亲眼见证两大经典事故：① `temperature=0.0` 直接除零崩溃 vs 贪心短路保护；② `y = x` 忘右移 1 位导致训练 Loss 漂亮归零但贪心续写 `"alpha"` 永远卡死复读 `"aaaaaaaaaaaa"` vs 正确右移 `y = x[1:]` 学会真实续写！

### 6.2 容易漏测的 5 个边界条件检查

1. **返回“裁剪前”范数**：`clip_grad_norm_` 必须返回裁剪**之前**的 `total_norm`（监控日志需要看到真实的梯度尖峰大小！），而非裁剪后的 `max_norm`；且所有参数梯度全为 `None` 时应安全返回 `0.0`。
2. **`generator` 显式透传**：`sample_next_token` 中调用 `torch.multinomial(probs, num_samples=1, generator=generator)` 必须透传 `generator`，否则测试里的可复现种子统计会飘移。
3. **`top_p` 截断极小值边界**：测试会喂 `p[0] > 0.70` 且 `top_p = 0.55`——必须保证只保留索引 `0` 且绝不因全部置 `-inf` 而出 `NaN`（关键：`remove_mask = (cum_probs - sorted_probs) >= top_p; remove_mask[0] = False`）。
4. **验证集末尾短窗口权重**：在 `train_bpe_lm` 中计算 `validation_loss` 时，最后一个窗口长度可能小于 `seq_len`！如果对每个窗口先取 `mean` 再求窗口均值，就会触发与“变长梯度累积”完全同源的短块权重失真 Bug，测试 `assertAlmostEqual(..., places=4)` 会直接红灯！必须用 `reduction="sum"` 累加全部窗口后统一除以 `len(valid_ids) - 1`。
5. **`train_bpe_lm` 防验证泄露**：`tokenizer.train(train_text, vocab_size=264)` 只能喂 `train_text`！测试会用独立参考分词器逐项校验 `tok.merges == reference.merges`。

### 6.3 进阶挑战（Stretch Challenges）

- **挑战 1（WSD 调度器与多轮退火实证）**：实现 `wsd_lr_schedule(step, max_lr, min_lr, warmup_steps, stable_end, max_steps, decay_type="1-sqrt")`，在你的 `train_mini_lm` 基础上增加多轮分叉实验——先用 Stable LR 跑 100 步保存 Checkpoint，分别从第 60 步与第 100 步分叉做 30 步 `1-sqrt` 退火，对比同总步数 Cosine 的最终验证集 BPB。
- **挑战 2（Min-p + Repetition Penalty 高温压力对比）**：扩展 `sample_next_token` 支持 `min_p` 与符号感知 `repetition_penalty`，在 `T = 1.5` 的高温设置下分别用 `top_p=0.9` 与 `min_p=0.08` 生成 200 字符，统计非法字符/低概率乱码出现率与 3-gram 重复率。
- **挑战 3（Token-Normalized Grad Accum + Bit-Exact Checkpoint 续训引擎）**：把 `train_mini_lm` 升级为支持变长 Padding（`ignore_index=-100`）、`grad_accum_steps` 与任意步中断保存/加载的微型训练框架，编写自动化单测确保：① `grad_accum=4` 与 `batch=4x` 的首步梯度误差 `< 1e-6`；② 第 50 步断电重启恢复后，第 51–120 步的 Loss 轨迹与不中断运行误差 `== 0.0`！

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **[L1 · 优化器核心] 为什么在训练 Transformer 时，必须用 `AdamW` 替代传统带 `weight_decay` 的 `Adam`？并且为什么必须把 `RMSNorm.weight` 和所有 `bias` 的 `weight_decay` 设为 `0.0`？**

<details>
<summary>参考思路与关键要点</summary>

- **AdamW vs L2-Adam**：传统 L2 正则把 $\lambda \theta$ 加进梯度 $g_t$，在 Adam 中会被自适应分母 $\sqrt{\hat{v}_t}$ 除以缩放，导致大梯度参数的实际权重衰减被削弱、小梯度参数被过度衰减，且学习率 $\eta$ 与正则率 $\lambda$ 强耦合。AdamW 将权重衰减彻底解耦为 $\theta_t = (1-\eta_t\lambda)\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$，让每个衰减参数获得一致收缩比。
- **为何排除 1D 参数**：`RMSNorm.weight`（$\gamma$）初始化为全 **`1.0`**，控制各通道信号增益；施加 Weight Decay 会强行把 $\gamma$ 向 `0.0` 压缩而非向 `1.0` 正则，引发深层激活幅度萎缩与收敛停滞。`bias` 参数量极小且仅提供偏移自由度、不贡献矩阵谱范数过拟合，故工业界统一按 `p.ndim >= 2` 分组施加重衰减。

</details>

2. **[L2 · 采样策略深度] 同样是截断长尾低概率词，为什么现代对话模型默认用 Top-p 而非单独固定 Top-k？当我们需要高温（`T=1.5`）创意生成时，Top-p 会暴露什么缺陷？Min-p 如何优雅修补它？**

<details>
<summary>参考思路与关键要点</summary>

- **Top-p 胜过固定 Top-k**：模型每步分布熵波动极大。高确定性语境（如 `"中国的首都是"`）第 1 名概率高达 98%，固定 `top_k=40` 仍放行 39 个荒谬词，而 `top_p=0.9` 动态收缩到只留 1 个词；高开放性语境（如 `"周末我打算去"`）有上百个 1%–2% 的合理词，`top_p=0.9` 自动扩池保留多样性。
- **高温下 Top-p 的长尾泄漏缺陷**：当 `T=1.5` 拉平分布时，即便合理候选仅占 60% 概率质量，剩下的 30% 质量可能分散在 500 个各占 `0.06%` 的胡话词里——`top_p=0.9` 为了凑够 90% 会把这 500 个胡话词全放进采样池！
- **Min-p 的修补机制**：定义动态底线 $p_i \ge p_{\text{base}} \cdot p_{\max}$。只要头部词明显领先（例如 $p_{\max}=0.4, p_{\text{base}}=0.1 \implies$ 底线 `0.04`），所有 `0.06%` 的长尾垃圾瞬间被一刀切净；而真正势均力敌时 $p_{\max}$ 降低，底线同步下调保留创意。且 Min-p 无需 $O(V\log V)$ 全词表排序，对大词表 GPU 采样极其友好！

</details>

3. **[L2 · 排障实战] 你训练一个最小语言模型时，第 10 步 Loss 就骤降到 `0.02`，但调用 `generate_text("hello")` 却吐出 `"hhhhhhhhhh"`（或者 `"oooooooooo"`），最先应该排查哪两个 Bug？如何用 5 行单测永久防回归？**

<details>
<summary>参考思路与关键要点</summary>

- **头号嫌疑（目标未右移 1 位 Identity Leak）**：误把 `y = x` 喂给交叉熵，模型只需把输入词嵌入沿残差直通送给 `lm_head` 就学会了恒等映射 $f(x_t)=x_t$，训练 Loss 瞬间趋近于 0；到了推理时输入末位是 `"o"`，它就忠实地预测 `"o"`，无限复读！
- **二号嫌疑（因果掩码缺失或对角线/符号写反）**：例如把 `triu(..., diagonal=1)` 写成了 `tril` 或忘记填 `-inf`，导致位置 $t$ 偷看到了位置 $t+1$ 的真实输入，训练 Loss 极低但自回归推理时未来 Token 不存在，分布彻底崩盘。
- **5 行永久防回归单测**：① 数据构造单测断言 `torch.equal(x[:, 1:], y[:, :-1])`；② 模型因果不变性单测：克隆输入 `idx2 = idx1.clone()`，篡改最后一个 Token `idx2[:, -1] ^= 1`，断言前缀 Logits `torch.allclose(model(idx1)[:, :-1], model(idx2)[:, :-1], atol=1e-5)`！

</details>

4. **[L2 · 内存与算力账本] 解释 `optimizer.zero_grad(set_to_none=True)` 的底层内存优化机理；并推导无缓存自回归生成 $N$ 个 Token 的计算复杂度，说明它如何引出 KV-Cache。**

<details>
<summary>参考思路与关键要点</summary>

- **`set_to_none=True` 机理**：传统 `zero_grad(set_to_none=False)` 会对每个参数的梯度张量执行全量 HBM `memset` 写 `0.0`（白耗一次全参数写带宽），且下次反向传播首次写梯度时还要执行“读-改-写”累加（`grad += new_grad`）。置 `None` 后直接释放引用：免除清零写带宽、下次反向首次直接覆写、且在非梯度累积阶段能短暂降低峰值显存。
- **无缓存自回归复杂度**：第 $t$ 步把全部 $t$ 个 Token 重送进模型，投影耗 $O(t d^2)$、注意力耗 $O(t^2 d)$；连续生成 $N$ 步求和得 $\sum_{t=1}^N O(t d^2 + t^2 d) = \mathbf{O(N^2 d^2 + N^3 d)}$。而因果掩码保证了历史 Token 的 $K, V$ 永远不再改变，因此只需缓存历史每层 $K, V$，每步只算新 Token 1 个位置，复杂度骤降至 $\mathbf{O(N d^2 + N^2 d)}$——这就是 KV-Cache 的第一性原理。

</details>

5. **[L3 · 梯度累积数学证明] 为什么在变长序列（如带 Padding 的 SFT）下，使用“对每个 Micro-Batch 先求默认 `mean` Loss 再除以 `grad_accum_steps`”是一个严重数学 Bug？请给出具体数字反例及分布式多卡（DDP/FSDP）下的正确实现方式。**

<details>
<summary>参考思路与关键要点</summary>

- **精确数字反例**：设 `accum_steps = 2`，Micro-Batch 1 有 `10` 个有效回复 Token，Micro-Batch 2 有 `100` 个有效回复 Token。真实全局 Macro-Batch 共 `110` 个有效 Token，每个 Token 应占权重 `1/110`。但若分别求 `mean` 再除以 `2`，Micro-Batch 1 中每个 Token 获得了 $\frac{1}{2 \times 10} = \frac{1}{20}$ 的权重，而 Micro-Batch 2 中每个 Token 仅得 $\frac{1}{2 \times 100} = \frac{1}{200}$——短样本的单个 Token 权重被人为放大了 **10 倍**，严重扭曲梯度方向并诱导模型偏向短回复！
- **多卡分布式正确修复**：
  1. 在所有 Micro-Batch 循环开始前（或结束 `opt.step()` 前），统计本卡整个 Macro-Batch 的有效 Token 数 $N_{\text{local}} = \sum_{k=1}^{K} \sum \mathbb{I}[y_k \neq -100]$；
  2. 若用 DDP/FSDP（默认跨 $W$ 张卡对梯度取平均），先对 $N_{\text{local}}$ 做一次单标量 `AllReduce(SUM)` 得到全局有效 Token 总数 $N_{\text{global}}$；
  3. 每个 Micro-Batch 计算 `loss_sum = F.cross_entropy(..., ignore_index=-100, reduction="sum")`，按 `loss_sum * W / N_global` 反向传播（乘以 $W$ 是为了精确抵消 DDP/FSDP 梯度同步时的除以 $W$！），于是每张卡、每个有效 Token 的最终贡献严格等于 `1 / N_global`！

</details>

6. **[L3 · 前沿调度器设计] 为什么 DeepSeek-V3、Qwen2.5、MiniCPM 纷纷抛弃 Cosine Annealing 改用 WSD（Warmup-Stable-Decay）调度？如果在 WSD 稳定期中段需要升级语料质量或扩长上下文，该如何编排退火阶段？**

<details>
<summary>参考思路与关键要点</summary>

- **Cosine 的三大工程死穴**：① 必须在训练前写死总步数 $T_c$，无法根据在线 Eval 曲线动态决定继续加训还是提前停止；② 续训时 LR 已掉到低谷，不升 LR 学不动、重升 LR 引发严重 Loss Spike；③ 无法在不浪费算力的情况下并行测试多个不同终点的 Scaling 曲线（必须从头重训多份 Cosine）。
- **WSD 编排策略（两阶段主干 + 多路退火）**：
  1. **Warmup + Stable 主干**：用覆盖广度最高的通用预训练语料，在恒定峰值学习率 $\alpha_{\max}$ 上长期推进，每隔固定里程碑（如 500B / 1T Token）保存主干 Checkpoint；
  2. **Mid-training / Context Extension**：在主干后段保持高/中稳定 LR，逐步调大 RoPE $\theta$ 并将长文档打包比例提升至 32K–128K；
  3. **10%–20% Decay 快速退火分支**：从 Stable 主干 Fork 出来，采用 `1-sqrt` 或线性退火将 LR 降至接近 `0`（或 `0.01 * max_lr`），同时把数据配比切换成极高信噪比的数学/代码/高质量合成教科书语料，在权重收敛进最终低谷的最后 10% 窗口内榨取最大能力增益！

</details>

7. **[Staff-Level · 3 轮连环追问系统设计] 你被任命为某 7B 基础模型研发线的训练与推理闭环技术负责人，需要同时把关“2T Token 万卡级预训练主循环”和“线上 256 并发高吞吐采样解码网关”。请应对以下三轮连环拷问：**
   - **Round 1（容错与零误差断点续训架构）**：预训练要连续跑 3 周，期间硬件故障不可避免。如何设计一套支持 **Bit-Exact / Near-Exact 无缝续训** 的状态持久化方案？除了模型权重，必须保存哪些经常被遗漏的关键状态？
   - **Round 2（400B Token 突发不可恢复 Loss Spike 的 5 分钟急救手册）**：半夜 3 点告警响起：训练到 400B Token 时 `train_loss` 从 `1.72` 突然飙到 `4.80` 且 `grad_norm` 飙到 `65.0`，连续 50 步回落缓慢。你的自动化止血与根因定位 SOP 是什么？
   - **Round 3（大词表高并发在线采样性能优化）**：上线后词表 $V = 152{,}064$、单机并发 `Batch = 256`，每个请求的 `temperature / top_k / top_p / min_p / repetition_penalty` 都由调用方动态传入且各不相同。为什么朴素 PyTorch 逐请求循环或 `torch.sort` 会把 Decode 吞吐直接打折 30%？如何设计生产级 GPU 向量化采样器？

<details>
<summary>参考思路与关键要点（Staff-Level 三轮深度推演）</summary>

- **Round 1：万卡级零误差断点续训（Deterministic Checkpointing）**
  - **必须全量持久化的 6 大状态**（漏掉任意一项都会导致续训曲线出现锯齿跳变！）：
    1. **模型参数**（及 Weight Tying 重绑元数据，若用 FSDP2 走 PyTorch DCP 异步分片写入内存再落盘，避免卡停 I/O 堵塞训练）；
    2. **优化器完整状态**（FP32 Master Weights + 一阶动量 $m_t$ + 二阶动量 $v_t$ + 步数计数器 $t$；丢掉优化器状态重启等于一阶二阶矩归零，立刻引发巨大 Loss Spike！）；
    3. **学习率调度器状态与全局 `step` / 已消耗 Token 计数**；
    4. **确定性数据流游标（DataLoader Stateful Cursor）**：精确记录每个 Data Parallel Rank 当前读到的 Shard ID、文档偏移量与 Shuffle 种子，避免重启后重复学同一批旧数据（过拟合）或跳过大批数据；
    5. **全链路随机数生成器（RNG）状态**：Python `random`、NumPy、`torch.get_rng_state()`、`torch.cuda.get_rng_state_all()`（确保 Dropout、数据采样的确定性）；
    6. **混合精度状态**（若用 FP16/FP8，需存 `GradScaler` 或延迟缩放 `amax_history`）。

- **Round 2：400B Token Loss Spike 5 分钟急救与根因定位 SOP**
  - **止血第 1 步（自动回滚 + 跳过毒数据）**：训练框架内置健康守护进程（Watchdog）：一旦检测到 `loss > ema_loss + 5 * std` 持续 $N$ 步或出现 `NaN`，自动从最近健康 Checkpoint（如 399B Token 处）回滚，<strong>跳过故障前后 100–500 步对应的毒数据批次（Skip-Batch，PaLM / Llama-3 经典策略）</strong>并先恢复主线训练止损！
  - **根因定位第 2 步（离线回放毒批次）**：把跳过的那几个精确 Batch Dump 出来在单机 8 卡上做单步离线重放，挂载前向/反向探针检查三大根因：
    1. **数据污染**：检查这批样本是否存在超长重复单 Token 序列、异常控制字符、未过滤的二进制 Base64 垃圾或极短有效 Token 导致梯度归一化失真；
    2. **数值与架构失稳**：追踪第一个出现极端幅值的层——是否是 Attention Logits 爆炸（需查是否漏开 QK-Norm 或 FP32 Softmax）、还是 AdamW 某通道二阶动量 $v_t$ 过小叠加 $\beta_2$ 过大导致瞬时更新过大；
    3. **长期防线加固**：收紧梯度裁剪（或采用自适应梯度裁剪如 ZClip）、启用 `z-loss` 惩罚（$\lambda_z \log^2 Z$ 压制 `lm_head` Logit 漂移，PaLM/Chameleon/OLMo 标配）、必要时微降 Stable LR 或提高 $\epsilon$（如 `1e-8 -> 1e-6`）压低分母噪声。

- **Round 3：256 并发 × 152K 大词表 GPU 向量化采样架构**
  - **为什么朴素实现会把 Decode 打折 30%？**
    1. **CPU-GPU 同步灾难**：Python 循环对 256 个请求分别调用 `.item()` 或分支判断 `if temp == 0`，每次触发 Host-Device 同步屏障，让 H100 在 Decode 每步仅 `10~15 ms` 的预算里白等几毫秒；
    2. **全词表排序 $O(B \cdot V \log V)$ 瓶颈**：对 `(256, 152064)` 做全量 `torch.sort` 涉及 `38.9M` 个浮点元素反复访存与归约，内存带宽与归并延迟极高！
  - **生产级 GPU 采样器架构（对标 vLLM / SGLang / FlashInfer）**：
    1. **全 Batch 张量化参数分发（Zero Host Sync）**：把 256 个请求的 `temps: (256, 1)`、`top_ks: (256,)`、`top_ps: (256,)`、`min_ps: (256,)` 一次性打包传上 GPU。对于 `temp == 0` 的贪心请求，把其对应槽位的有效温度置 `1.0` 并单独用布尔掩码 `is_greedy: (256,)` 在末尾 `torch.where(is_greedy, argmax_ids, sampled_ids)` 合并——**全程零 Python 循环、零 `if` 分支、零 CPU 同步！**
    2. **分级快速通道（Fast-Path Bucketizing）**：若全 Batch 均为 Greedy，直接跳过全部惩罚/排序，一行 `argmax(dim=-1)` 在 `< 0.05 ms` 结束；若启用 `min_p` 且无 `top_p`，彻底绕开排序，仅需一次单趟 fused max + threshold + softmax；
    3. **免排序 GPU 核采样（FlashInfer Dual-Pivot Rejection Sampling）**：现代推理引擎已用**免排序拒绝采样 CUDA Kernel**取代全词表 `torch.sort`！在片上 SRAM 内迭代寻找概率阈值枢轴（Pivot）并用 Gumbel-Max / 拒绝采样直接抽取严格服从 Top-k + Top-p 联合分布的样本，把 256×152K 的采样总延迟压到 **`< 0.3 ms`**（占整步 Decode 耗时 `< 2%`）！

</details>
