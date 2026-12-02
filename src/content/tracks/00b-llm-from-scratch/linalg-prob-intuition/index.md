---
id: linalg-prob-intuition
title: 矩阵、概率与交叉熵直觉
titleEn: Linear Algebra & Entropy
stage: 数学微梯度层
stageEn: Math & Autograd
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [python-core-eng, computer-bits-mem]
status: todo
deliverable: 纯 Python 实现矩阵乘、数值稳定 Softmax / Log-Softmax、交叉熵与困惑度并通过单测与溢出故障演练
---

# 矩阵、概率与交叉熵直觉

> **章节定位**：大语言模型看似神秘，剥开外壳只剩三件核心数学工具：**矩阵乘法**（批量做加权打分）、**Softmax**（把原始打分变成总和为 1 的概率分布）与**交叉熵 / 困惑度**（量化模型“猜错下一个词时有多惊讶”）。本节从零建立工程与数值直觉，彻底消除公式恐惧，并直面 IEEE-754 浮点溢出与下溢陷阱。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

想象你在运营一家“下一句台词猜谜游戏厅”：

1. **向量与点积 = 兴趣契合度打分**：把每句上下文的特征写成一排数字（比如 `[科幻度, 幽默度, 学术度]`），把词表里每个候选词的“喜好”也写成一排数字。两排数字逐项相乘再相加，就是**点积（Dot Product）**——方向越一致，分数越高；矩阵乘法只是把“1 个上下文 × 5 万个候选词”一次性批量算完的表格流水线。
2. **Softmax = 把任意分数归一化成“下注概率”**：模型算出来的原始打分（Logits）可能是 `[1000, 1001, 999]` 或 `[-3.2, 5.4, 0.1]`，正负大小都没范围。Softmax 先做指数放大（拉开差距、全变正数），再除以总和，变成 `[0.24, 0.67, 0.09]` 这样加起来等于 100% 的概率分布。
3. **交叉熵（Cross-Entropy）= 押注猜错后的“惊讶罚分”**：假设正确答案是第 2 个词。如果你给它押了 `99%` 概率，罚分接近 `0`（毫不惊讶）；如果你只押了 `1%` 概率，罚分飙到 `4.6`（大吃一惊）；如果你给它押了 `0%`，罚分直接无穷大。<strong>困惑度（Perplexity）</strong>更直观：如果模型在 10 个词里完全瞎蒙（每个词 `10%`），困惑度正好等于 `10`——相当于“模型在每一步平均要在几个等概率候选词之间犹豫不决”。

把下面这 16 行纯 Python 玩具粘贴到终端里运行，10 秒感受“原始打分 → 概率 → 罚分 → 犹豫词数”的完整链路：

```python
import math

# 3 个候选词 ["猫", "火箭", "量子"] 的原始打分（logits），正确答案索引是 0 ("猫")
logits = [2.5, 0.8, -0.5]
target = 0

# 1) 减去最大值防 e^x 爆炸，再算 Softmax 概率
m = max(logits)
exps = [math.exp(z - m) for z in logits]
probs = [e / sum(exps) for e in exps]

# 2) 交叉熵 = -ln(押在正确答案上的概率)，困惑度 = e^(交叉熵)
loss = -math.log(probs[target])
ppl = math.exp(loss)
print(f"probs={[round(p, 3) for p in probs]} | loss={loss:.3f} | perplexity={ppl:.2f}")
```

**本节只需先记住 3 个零门槛术语**：
- **Logits（对数几率 / 原始打分）**：模型最后一层线性输出、尚未变成概率的任意实数打分向量。
- **Log-Sum-Exp（对数求和指数技巧）**：给所有 Logits 同减最大值再做指数运算，数学结果完全等价，却能让 `e^1000` 永不溢出。
- **Perplexity（困惑度, PPL）**：`exp(交叉熵)`，可以直白地理解为模型预测下一个词时的“等效盲猜分支数”。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

哪怕还没写过一行 PyTorch，只要开始手写神经网络或排查真实 LLM 训练崩溃，这三个底层数学与数值坑几乎人人都要撞一次：

1. **朴素 Softmax 在 FP32/FP16 下直接炸出 `NaN`**：FP64 只要遇到 $z = 710$ 就会因 $e^{710} > 1.79 \times 10^{308}$ 触发 `OverflowError`；FP16 更脆弱，$z = 11.1$ 就能让 $e^z$ 超过 `65504` 变成 `inf`，紧接着 `inf / inf = NaN`，一瞬间污染整张梯度图导致训练报废。
2. **先算 Softmax 再取 `log` 触发下溢崩溃**：当模型极度不看好正确答案时（如正确词打分比最高词低 `800`），`softmax(z)[y]` 在 IEEE-754 浮点中下溢归零成 `0.0`，再执行 `-math.log(0.0)` 直接抛出 `ValueError: math domain error`（或产生 `+inf` 梯度爆炸）。
3. **分不清 Loss 数值好坏与维度错配**：训练刚启动时 Loss 到底该是多少？词表大小 $V = 50257$ 时，均匀随机初始化的理论初始 Loss 必然约等于 $\ln(50257) \approx 10.82$（对应困惑度 `50257`）。如果第一步 Loss 变成 `18.5`，说明权重初始化方差过大导致 Logits 尖锐；如果只有 `2.0`，说明大概率出现了**数据标签泄露**！

```mermaid
flowchart LR
    X["输入激活向量 X<br/>shape: (B, d)"] --> MM["矩阵乘线性映射<br/>Z = X @ W + b<br/>shape: (B, V)"]
    MM --> SHIFT["数值稳定平移<br/>Z' = Z - max(Z)<br/>消灭 exp 上溢"]
    SHIFT --> LSE["Log-Sum-Exp 融合<br/>log p_i = Z'_i - log(sum(exp(Z')))<br/>消灭 log(0) 下溢"]
    LSE --> CE["交叉熵损失<br/>L = -mean(log p_{target})"]
    CE --> PPL["困惑度 PPL = exp(L)<br/>等效词表分支数"]
    CE --> GRAD["极简解析梯度<br/>dL/dZ = p - one_hot(y)"]
```

## 2. 核心原理深挖

### 2.1 矩阵乘法作为批量点积与内存访问直觉

给定左矩阵 $A \in \mathbb{R}^{M \times K}$ 与右矩阵 $B \in \mathbb{R}^{K \times N}$，矩阵乘法 $C = AB \in \mathbb{R}^{M \times N}$ 定义为：

$$
C_{i, j} = \sum_{k=0}^{K-1} A_{i, k} B_{k, j}
$$

在 LLM 中，几乎所有重计算都逃不出这个公式：
- **Token 线性投影**（QKV、Output、FFN、LM Head）：$M = B \cdot T$（总 Token 数），$K = d_{\text{in}}$，$N = d_{\text{out}}$。每一行输出都是当前 Token 表示向量与对应权重列的点积。
- **单次 GEMM 计算量（FLOPs）**：每个输出元素需要 $K$ 次乘法与 $K$ 次加法（$K$ 次 FMA），因此总浮点运算量为：

$$
\text{FLOPs}(M, K, N) = 2 M K N
$$

### 2.2 数值稳定 Softmax 与 Log-Sum-Exp 恒等式

对于任意 Logits 向量 $z = (z_1, \dots, z_V) \in \mathbb{R}^V$，令 $m = \max_j z_j$。由于分子分母同乘 $e^{-m}$ 严格相等，Softmax 满足**平移不变性（Shift Invariance）**：

$$
p_i = \text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}} = \frac{e^{z_i - m}}{\sum_{j=1}^{V} e^{z_j - m}}
$$

平移后所有指数的幂次满足 $z_j - m \le 0$，因此 $e^{z_j - m} \in (0, 1]$，**彻底杜绝指数上溢**；同时至少有一项满足 $z_{j^*} - m = 0 \implies e^0 = 1$，因此分母 $\sum_j e^{z_j - m} \ge 1$，**彻底杜绝除以零**。

进一步求对数概率（Log-Softmax）时，**绝对不要**写 `log(softmax(z))`，而应直接展开融合：

$$
\log p_i = \log \text{softmax}(z)_i = (z_i - m) - \log \left(\sum_{j=1}^{V} e^{z_j - m}\right)
$$

即使某一项 $z_i - m = -1000$，虽然 $e^{-1000}$ 在求和中下溢为 $0$，但前面保留了精确的线性项 $(z_i - m) = -1000$，因此 $\log p_i$ 仍精确稳定、绝不出现 $-\infty$！这也是 PyTorch `F.cross_entropy` 和 `stanford-cs336` 作业坚持融合 `log_softmax` + NLL 的根本原因。

### 2.3 交叉熵、KL 散度、信息熵与困惑度

设真实下一词的分布为 $q$（在语言模型训练中为 one-hot 分布，仅目标词 $y$ 处 $q_y = 1$），模型预测分布为 $p = \text{softmax}(z)$：

$$
H(q, p) = -\sum_{i=1}^{V} q_i \log p_i = -\log p_y = \log \left(\sum_{j=1}^{V} e^{z_j - m}\right) - (z_y - m)
$$

对大小为 $N$ 的一个批次样本取平均，即得到语言模型训练的核心目标函数（负对数似然, NLL）：

$$
\mathcal{L} = \frac{1}{N} \sum_{n=1}^{N} \left(-\log p_{n, y_n}\right), \qquad \text{PPL} = \exp(\mathcal{L})
$$

从信息论视角，交叉熵可以精确分解为真实分布的固有不确定性（香农熵 $H(q)$）与模型偏差（KL 散度 $D_{\text{KL}}(q \| p) \ge 0$）之和：

$$
H(q, p) = H(q) + D_{\text{KL}}(q \| p)
$$

因此最小化交叉熵完全等价于最小化预测分布 $p$ 与真实语言分布 $q$ 之间的 KL 散度。

### 2.4 Softmax + 交叉熵的极简解析梯度

对第 $j$ 个 Logit $z_j$ 求偏导，繁杂的指数和分母竟奇迹般地全部消元：

$$
\frac{\partial \mathcal{L}}{\partial z_j} = p_j - \mathbf{1}[j = y]
$$

这条公式美得不可思议，且具有极强的物理直觉：
- 对正确类别 $j = y$：梯度为 $p_y - 1 \le 0$，反向梯度下降 $z_y \leftarrow z_y - \eta (p_y - 1) = z_y + \eta(1 - p_y)$ 会**把正确词的打分往上推**，错得越离谱（$p_y$ 越小）推力越大；
- 对错误类别 $j \ne y$：梯度为 $p_j \ge 0$，梯度下降 $z_j \leftarrow z_j - \eta p_j$ 会**把错误词的打分往下压**，模型在哪个错误词上押注越重，挨的惩罚越狠；
- 所有梯度之和 $\sum_j (p_j - \mathbf{1}[j=y]) = 1 - 1 = 0$，天然零均值守恒！

## 3. 工程实战与最小可运行代码

下面是一段零依赖、纯 Python 可直接运行的完整数值验证脚本，演示矩阵乘投影 → 数值稳定 Log-Softmax → 交叉熵与困惑度 → 用中心有限差分亲自验算 $\frac{\partial \mathcal{L}}{\partial z_j} = p_j - \mathbf{1}[j=y]$：

```python
import math


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m, k = len(a), len(a[0])
    k2, n = len(b), len(b[0])
    assert k == k2, f"Shape mismatch: ({m}, {k}) @ ({k2}, {n})"
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def log_softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    lse = m + math.log(sum(math.exp(z - m) for z in logits))
    return [z - lse for z in logits]


def cross_entropy_single(logits: list[float], target: int) -> float:
    return -log_softmax(logits)[target]


if __name__ == "__main__":
    # 模拟 2 个 Token 的 3 维隐藏状态，映射到 4 维词表
    h = [[1.0, -0.5, 2.0], [0.2, 1.5, -1.0]]
    w = [[0.5, -0.2, 0.1, 0.8], [0.3, 0.9, -0.4, 0.2], [0.7, -0.1, 0.6, -0.3]]
    logits_batch = matmul(h, w)
    targets = [0, 1]

    losses = [cross_entropy_single(z, y) for z, y in zip(logits_batch, targets)]
    mean_loss = sum(losses) / len(losses)
    print(f"Batch mean cross-entropy = {mean_loss:.6f} | PPL = {math.exp(mean_loss):.4f}")

    # 用中心有限差分检验解析梯度 dL/dz_j == p_j - 1[j == y]
    z0, y0 = logits_batch[0], targets[0]
    probs = [math.exp(lp) for lp in log_softmax(z0)]
    eps = 1e-6
    for j in range(len(z0)):
        z_plus = z0[:j] + [z0[j] + eps] + z0[j + 1 :]
        z_minus = z0[:j] + [z0[j] - eps] + z0[j + 1 :]
        num_grad = (cross_entropy_single(z_plus, y0) - cross_entropy_single(z_minus, y0)) / (2 * eps)
        ana_grad = probs[j] - (1.0 if j == y0 else 0.0)
        print(f"  logit[{j}]: numeric={num_grad:+.6f} | analytic={ana_grad:+.6f} | diff={abs(num_grad - ana_grad):.2e}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 五大标杆资料的统一视角

把 **`stanford-cs336/assignment1-basics`**、**`karpathy/nanoGPT`**、**`karpathy/nanochat`**、**`rasbt/LLMs-from-scratch`** 与 **`karpathy/micrograd`** 放在一起看，你会发现它们在“矩阵乘 + Softmax + 交叉熵”这一底层地基上高度一致，又各自补充了关键工程细节：

| 标杆来源 | 在本节的核心落点 | 关键工程洞察 |
| :--- | :--- | :--- |
| **`stanford-cs336/assignment1-basics`** | 要求手写 `softmax` 与 `cross_entropy`，明确禁止调用 `F.softmax` / `F.cross_entropy` | 强制执行 `max` 减法与 Log-Sum-Exp 融合，并强调“训练前先手算随机基线 $\ln(V)$ 检查数据与模型是否正常” |
| **`karpathy/nanoGPT`** | `model.py` 中 `F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)` | 把 `(B, T, V)` 展平为 `(B*T, V)` 一次批量计算，支持 `ignore_index` 屏蔽 Padding 或 Prompt 区域不计入损失 |
| **`karpathy/nanochat`** | 引入 **Logit Softcapping / Z-loss** 视角预防超大模型训练中 Logits 漂移 | 在 BF16 下当 Logits 绝对值飙升时，即使做了 max 平移也会损失尾数精度并导致 Softmax 梯度消失，控制 Logits 尺度与数值稳定同等重要 |
| **`rasbt/LLMs-from-scratch`** | 第 5 章直观可视化 `logits -> probs -> target_probs -> neg_log_probs -> perplexity` | 清晰展示如何把语言建模的整个预测质量浓缩成一个可解释指标（PPL），帮助初学者建立训练曲线读图直觉 |
| **`karpathy/micrograd`** | 用标量拆解线性层点积与损失函数求导 | 证明了看似庞大的矩阵乘本质上不过是海量“乘加（multiply-add）”原子节点的规整并行排列 |

### 4.2 从单节点数值稳定直通 AI Infra（FlashAttention 与 Online Softmax）

今天亲手写下的 `m = max(logits)` 两遍扫描（第 1 遍找最大值 $m$，第 2 遍求 $\sum e^{z_j - m}$），到了 Stage 4 的 **`flash-attention`** 会直接演化为 **Online Softmax** 算法：在 GPU SRAM 分块流式计算注意力时，无需把完整的 $S \times S$ 分数矩阵写回慢速 HBM，只需动态维护局部最大值 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{block}})$ 并用 rescale 因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 修正累加分母——底层数学与本节的平移不变性一脉相承！

## 5. 知识掌握清单
- [ ] 能用生活类比向零基础同伴讲清 Logits、Softmax、交叉熵与困惑度（PPL）四个概念
- [ ] 能不查资料写出矩阵乘法 $(M, K) \times (K, N)$ 的索引循环与 $2MKN$ FLOPs 公式
- [ ] 能从 IEEE-754 浮点溢出与下溢视角，解释为何必须使用 `max` 平移与 Log-Sum-Exp 融合
- [ ] 知道词表大小为 $V$ 时，随机初始化模型的理论初始交叉熵是 $\ln(V)$、困惑度是 $V$
- [ ] 能推导并直观解释 Softmax + 交叉熵梯度 $\frac{\partial \mathcal{L}}{\partial z_j} = p_j - \mathbf{1}[j=y]$ 的物理含义
- [ ] 理解 `log(softmax(z))` 分两步写为何会在极端负 Logit 下产生 `log(0)` 灾难
- [ ] 完成 `./labs/exercise.py` 全部函数并通过 `run-labs.py` 绿灯验证与 `bugs.py` 故障演练

## 6. 红灯驱动动手 Kata
本节点实验室位于 `./labs/`，采用纯 Python + `math`（**Tier 0 CPU，零外部下载**）：

1. **先看红灯**：运行 `python scripts/run-labs.py --node linalg-prob-intuition --no-record`，确认 5 项测试全部处于 `[TODO]`（`NotImplementedError`）红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，依次实现：
   - `matmul(a, b)`（含维度不匹配时抛出 `ValueError`）
   - `stable_softmax(logits)`（支持极端大/小值与空列表校验）
   - `log_softmax(logits)`（使用 Log-Sum-Exp 融合，避免 `log(0)`）
   - `cross_entropy_loss(logits_batch, targets)`
   - `perplexity(loss)`
3. **转绿验收**：运行 `python scripts/run-labs.py --node linalg-prob-intuition`，目标 5/5 测试全绿；如需比对思路可查看 `./labs/README.md` 的折叠提示或参考 `./labs/solution.py`。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node linalg-prob-intuition --mode bugs --no-record`（或直接运行 `python labs/bugs.py`），亲眼目睹朴素 `exp(z)` 上溢与 `log(softmax(z))` 下溢崩溃。

## 7. 过关自检题（含折叠参考要点）

1. **为什么对 Logits 所有元素同时减去同一个常数 $m = \max_j z_j$，不会改变 Softmax 的输出概率？如果改成只对大于 0 的元素减 $m$ 行不行？**

<details>
<summary>参考思路与关键要点</summary>

- 数学上 $\frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{e^{-m} e^{z_i}}{e^{-m} \sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}$，因为公因子 $e^{-m} > 0$ 在分子分母中严格约去。
- 必须对**所有元素**减去同一个常数！如果只对部分元素减 $m$，就无法提取公因子，会彻底破坏原本的相对差值与概率分布。

</details>

2. **假设你正在从零训练一个词表大小 $V = 32000$ 的模型，第 0 步（还没更新参数）打印出的训练 Loss 分别是 (A) `10.37`、(B) `28.4`、(C) `0.45`，请分别诊断发生了什么？**

<details>
<summary>参考思路与关键要点</summary>

- 均匀随机预测的理论基准为 $\ln(32000) \approx 10.373$。
- **(A) `10.37`**：非常健康！说明初始权重把各词 Logits 集中在 0 附近，模型起步阶段近似均匀分布。
- **(B) `28.4`**：典型**初始化过大**（如 LM Head 权重标准差太大，或忘除 $\sqrt{d}$），导致初始 Logits 出现极端尖峰，模型“盲目自信地猜错”，带来巨大初始梯度震荡。
- **(C) `0.45`**：高危预警！还没训练 Loss 就远低于随机基线，极大概率发生了**标签未右移（identity leak，`y = x`）**、**因果掩码泄露未来 Token**或测试集极度退化（全是同一个 Padding Token）。

</details>

3. **既然 `stable_softmax` 已经防止了指数上溢，为什么计算交叉熵时仍然不能写 `-math.log(stable_softmax(logits)[target])`？**

<details>
<summary>参考思路与关键要点</summary>

- `stable_softmax` 只防止了**上溢**（$e^{z_i - m} \le 1$），但无法防止**下溢**：当正确类别的打分 $z_y$ 远小于最大值 $m$（例如 $z_y - m = -800$）时，在 IEEE-754 FP64 中 $e^{-800}$ 会直接下溢为精确的 `0.0`。
- 随后对其求对数 `-math.log(0.0)` 会直接抛出 `ValueError` 或变成 `+inf`。而融合的 `log_softmax` 直接计算 $-(z_y - m) + \log \sum_j e^{z_j - m} \approx 800.0$，完全避免先取指数再取对数的精度损失与下溢崩溃。

</details>

4. **为什么说交叉熵梯度 $\frac{\partial \mathcal{L}}{\partial z_j} = p_j - \mathbf{1}[j=y]$ 在工程上极其理想？试对比用均方误差（MSE）直接套在 Softmax 概率上的缺点。**

<details>
<summary>参考思路与关键要点</summary>

- 在交叉熵下，梯度大小正比于概率误差本身 $|p_j - q_j|$：即使模型错得离谱（比如正确词概率 $p_y = 0.0001$，处于 Softmax 饱和区），对 $z_y$ 的梯度依然保持接近 $-1$ 的强劲推力，不会陷入梯度消失。
- 如果改用 MSE 损失 $\frac{1}{2}\sum (p_j - q_j)^2$，链式求导会额外乘上 Softmax 的雅可比因子 $p_y(1 - p_y)$；当 $p_y \approx 0$ 时梯度被乘以近乎 `0` 的系数而严重**饱和停滞**，模型明明错得最惨却几乎学不动！

</details>
