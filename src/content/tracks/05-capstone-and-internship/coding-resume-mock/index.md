---
id: coding-resume-mock
title: 手撕代码与实习模拟
titleEn: Coding Drills & Mock Prep
stage: 验收冲刺层
stageEn: Ship & Interview
stageOrder: 3
order: 2
prereqs: [capstone-bench, infra-sys-design]
crossPrereqs: [cuda-gemm-opt]
status: todo
deliverable: 完成高频手撕题清单（算子/并发/状态机）、简历量化重写与至少 2 轮完整项目深挖模拟面试
---

# 手撕代码与实习模拟

> **定位**：AI Infra / Agent Infra 实习面试的临门一脚只考三件事：**限时手撕硬核代码零卡壳**、**简历每一行数字都扛得住 5 层连环追问**、**结构化表达透出真实工程品味**。本节点将你前 5 个阶段的积累收口为可直接拿 Offer 的考前闭环。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：懂原理不等于 25 分钟在共享屏幕上能零 Bug 默写出来——AI/Agent Infra 面试最高频的不是偏门竞赛题，而是 4 个反复出现的底层原语（**数值稳定 Online Softmax、LRU 前缀缓存、令牌桶限流、有界异步重试**），加上**把简历每条数字练到经得起 5 层连环追问**。
- **生活类比（驾校科目三路考 vs 看交规书）**：
  - 看懂了 FlashAttention 和异步并发的原理，就像背熟了科目一交通法规；但面试官把空白 IDE 推到你面前，就像考官让你立刻上车变道入库——平时没闭卷敲过肌肉记忆，临场就会在 `exp(1000)` 溢出、把 `Semaphore` 锁错套在 `sleep()` 外面、或者忘了重抛 `CancelledError` 这些细节上直接熄火。
  - **数值稳定 Softmax 一秒直觉**：直接算 $e^{1000}$ 计算机立刻溢出报错；只要所有数先减去最大值 $1000$ 变成 $e^{0}=1$，数学结果**丝毫不变**，却永远不会溢出！
- **极简可跑玩具（10 行纯 Python 秒懂为什么面试必考 Safe / Online Softmax）**：

```python
import math
xs = [1000.0, 1001.0, 999.0]
try:
    naive = [math.exp(x) for x in xs]
except OverflowError as e:
    print("朴素 exp(x) 直接崩了:", e)
m = max(xs)
exps = [math.exp(x - m) for x in xs]
safe_probs = [e / sum(exps) for e in exps]
print("减去最大值后稳定概率:", [round(p, 4) for p in safe_probs])
```

- **进入本节前记住这 3 个词**：
  1. **数值与并发不变量（Invariants）**：比背模板更值钱的是锁死防溢出（Online Softmax `m_new`）、防矩形 Mask 错位（`diagonal=past_len+1`）、防锁内休眠（`Semaphore` 在重试循环内）和防时钟回拨（`time.monotonic()`）这几条铁律。
  2. **消融证据链（Ablation Evidence）**：简历里每一个百分比收益，背后都必须有“基线条件 + 单因素消融 + 代价折衷 + 可点击复现链接”四件套。
  3. **五层深挖防线（5-Layer Defense）**：任何项目在面试官面前都会经历选型 → 实现 → 归因 → 故障 → 10× 规模演进五层连环追问，提前卡片化推演才能反客为主。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产与大厂面试真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1**：“刷完 500 道 LeetCode 动态规划和图论，AI Infra / Agent Infra 实习手撕就稳了。” | 通用算法只过在线机试初筛；**一二面 80% 的现场共享屏手撕考的是领域核心原语**：GQA + 增量 KV Cache、数值稳定 Online Softmax、CUDA Warp Reduction / Tiled GEMM、PagedAttention BlockManager（CoW）、`asyncio` 有界重试池与 Token Bucket 限流器。 | 刷了半年竞赛题，面试官让 25 分钟手写带 `past_kv` 的矩形 Causal Mask 或异步信号量退避池时直接卡死在 `diagonal=1` 与锁内 `sleep()` 死锁上。 |
| **误区 2**：“简历把 vLLM、SGLang、DeepSpeed、LangGraph、MCP、K8s 全写上去显得技术栈广，更容易过筛选。” | 资深面试官看到“熟悉 / 了解 / 基于 X 搭建了 Y”零数字、零基线的堆词简历会直接按“调包同学”速筛；相反，**1 个打穿底层的融合 Capstone 项目 + 完整单因素消融表 + 可验证 GitHub/展示站链接**，含金量碾压 5 个泛泛而谈的玩具 Demo。 | 投 50 份简历石沉大海，好不容易进一面被面试官挑简历里最虚的一行追问 2 分钟当场露馅。 |
| **误区 3**：“把项目背景和架构图背熟、准备一份通用自我介绍就能扛住项目深挖。” | 真正决定给 Strong Hire（SP/SSP）的不是第 1 层的“你做了什么”，而是第 3–5 层的**反事实追问**：“你报的 TTFT 降 68% 怎么排除冷热缓存偏差？”“显存换了什么代价？”“并发涨 10 倍先崩哪个组件、怎么拆架构？” | 前 10 分钟流畅背完架构，面试官只要切入边界条件或线上故障假设立刻词穷，评价停留在“只照着教程跑通，缺乏真实系统直觉”。 |

> 接下来进入 `§1` 与 `§2`，你将拿到 AI Infra × Agent Infra 面试转化漏斗剖析、9 题手撕清单、手算推演、临场决策树、3 个高频面试翻车急救案例、简历量化重写对照表与 5 层项目深挖防线。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

很多实力不错的同学倒在终面，往往输在“懂原理但没练过临场输出”的三大断层：

1. **手撕断层**：懂 GQA 和 KV Cache 原理，但面试共享屏幕上让你 25 分钟写出无 bug 的 `repeat_kv` + causal mask + 增量解码，却在张量广播维度和缓存拼接处卡死；或写 `asyncio` 任务池忘记取消传播与信号量释放。
2. **简历断层**：满篇“熟悉 vLLM 原理、实现了基于 LangGraph 的多 Agent 系统”，既无痛点基线也无实测数据，一面直接被当成调包同学按八股速筛。
3. **深挖断层**：简历上好不容易写了“TTFT 降低 62%”，但面试官连续追问第 3 层（怎么排除了缓存预热偏差？显存换了什么代价？扩到 10 倍并发先崩哪？），瞬间词穷。
4. **表达与边界断层**：写代码前不先和面试官确认函数签名、异常语义、空输入与并发取消契约，埋头敲完才发现和预期接口不符；或者答系统设计时想到哪说到哪，没有先定流量/显存/带宽硬约束就盲目堆组件。

从一线 AI Infra（大模型推理/训练引擎组）与 Agent Infra（平台/沙箱/评测组）的真实校招/实习转化数据来看，绝大多数候选人并非输在知识面不够广，而是输在以下几个高淘汰率关卡：

| 面试环节 | 典型淘汰率 | 面试官核心考察信号（Hire vs No-Hire） | 候选人最高频失分动作 | 本章对应闭环武器 |
| :--- | :---: | :--- | :--- | :--- |
| **简历初筛（30 秒扫读）** | ~75% | 跨层痛点清晰、基线与消融数字可信、有真实可跑源码与压测图 | 满屏“熟悉/了解”、无基准对比数字、只列框架名 | `§2.2` 简历量化重写模板 + `capstone-bench` 证据链 |
| **现场手撕（25–30 min）** | ~55% | 先对齐接口/边界、核心不变量零 Bug、当场写单测并精准报复杂度 | `exp()` 溢出、Chunked Mask 用 `diagonal=1`、`sem` 包 `sleep`、吞 `CancelledError` | `§2.1` 9 题闭卷清单 + `§2.4` 手算不变量 + `§6` 4 件套 Kata |
| **项目 5 层深挖（25 min）** | ~50% | 说清“为什么不选 B”、量化代价折衷、讲出真实踩坑日志与 10× 演进 | 背架构图、说不清消融拆分、被问故障一致性和扩展性立刻卡壳 | `§2.3` 5 层追问防线卡 + `§2.4` 实战逐字答辩脚本 |
| **系统设计与加面（30–45 min）** | ~45% | 1 分钟白板估算 VRAM/带宽/QPS、主动识别瓶颈迁移与 SLO 权衡 | 不算数字直接画框、只谈理想路径不谈背压/抢占/回退 | 联动 `infra-sys-design` + `§7` Q7 3 轮 Staff 级连环压测 |

```mermaid
flowchart LR
    A["限时手撕闭卷刷题 (AI Infra 5 题 + Agent 并发 4 题)"] --> B["简历量化重构 (痛点 + 方案 + 消融数字 + 展示站直链)"]
    B --> C["5 层项目深挖防线卡 (选型 / 原理 / 归因 / 故障 / 10x)"]
    C --> D["2 轮全真模拟面试 (AI Infra 专场 + Agent Infra 专场)"]
    D --> E["录音复盘 + 薄弱点定向补丁 -> 投递拿 Offer"]
```

## 2. 完整方法论：手撕评分 Rubric、简历量化重写与 5 层项目深挖

### 2.1 高频手撕题限时清单与 4 维打分标准（单题 20~30 min）

- **AI Infra 硬核 5 题**：
  1. **GQA + 增量 KV Cache Forward**（PyTorch）：精准处理 Prefill 与 Decode 阶段不同的 Attention Mask 与 KV 拼接，数值对齐无 Cache 版本误差 $< 10^{-5}$。
  2. **Online Softmax / 简化版 FlashAttention Forward**（Python/Triton）：分块维护 running max $m_i$ 与归一化因子 $l_i$，不物化 $O(N^2)$ 注意力矩阵。
  3. **CUDA Warp Shuffle 归约 & Shared Memory Tiled GEMM**（CUDA C++ / Triton）：避免 Bank Conflict、处理非对齐边界条件。
  4. **极简 PagedAttention BlockManager 或 Ring-AllReduce 模拟**：物理块表分配/引用计数写时复制（CoW），或两阶段 Reduce-Scatter + AllGather 模拟。
  5. **Transformer 显存 / FLOPs / MFU 定量计算函数**（如 `infra-sys-design` 模板）。
- **Agent Infra & 系统并发 4 题**：
  1. **有界并发异步任务池（`asyncio`）**：`Semaphore` 限流 + 单任务 `wait_for` 超时 + 指数退避带抖动（Jitter）重试 + 取消传播。
  2. **令牌桶限流（Token Bucket）+ 三态熔断器（Closed / Open / Half-Open）**。
  3. **LRU / Prefix Radix Tree 缓存**：支持前缀匹配裂变与引用计数驱逐。
  4. **Checkpoint / Replay 状态机循环**：基于 WAL 恢复进度并跳过已落盘的幂等步骤。
- **通用算法底盘**：LeetCode Hot 100 高频图论（拓扑排序/最短路）、LRU/LFU、Trie、单调栈、并发队列，确保机试初筛稳过。
- **手撕自评 Rubric（满分 20 分，≥16 分达标）**：① 核心逻辑正确与单测通过（8 分）；② 边界条件/空输入/超时资源释放（4 分）；③ 时间与空间复杂度准确分析（4 分）；④ 边写边讲结构清晰、主动先沟通接口（4 分）。

### 2.2 简历量化重写（Before vs After 实战模板）

**重写铁律**：彻底删除“熟悉 / 了解 / 实现了”，强制采用 **`[跨层痛点] + [核心工程方案] + [含基线条件的量化收益] + [可验证链接]`**。

| 维度 | 修改前（典型筛选淘汰写法） | 修改后（高辨识度实习 Offer 写法） |
| :--- | :--- | :--- |
| **推理 × Agent 前缀与解码** | 熟悉 SGLang 和 XGrammar，用它们搭建了一个 Coding Agent 后端，提高了响应速度和 JSON 准确率。 | 针对 16 并发 10 轮 Coding Agent 重复 Prefill 占 90%+ 及 JSON 重试痛点，设计 Append-Only `ContextCompiler` + 前缀哈希路由网关并接入 SGLang RadixAttention 与 XGrammar；RTX 4090 单卡实测 Warm Turn **P95 TTFT 降低 68%**（820ms→260ms）、缓存命中率达 **89%**、工具调用首跳合规率 **100%**（Decode 吞吐损耗 <3%）。 |
| **沙箱与 Durable Harness** | 使用 Docker 实现了一个安全代码执行环境，支持多轮 Agent 任务运行和错误日志记录。 | 构建面向多轮代码执行的 **Docker Warm Pool + Durable WAL Harness**，实现只读根文件系统、cgroup 限额、Egress 域名白名单及幂等重放防重；沙箱 P95 交付延迟从 **680ms 压至 48ms**，在 30 题自动化回归集上 `pass^3` 提升 14%，通过死循环/进程崩溃故障注入零槽位泄漏验证。 |
| **Agentic RL 底座** | 学习了 verl 框架，在单卡上微调了 Qwen 0.5B 模型并做了 GRPO 实验。 | 拆解 `verl` 3D-HybridEngine 并自研单卡多轮 Coding GRPO 闭环（异步 Rollout + 暖池单测 Verifier + 严格 Observation `loss_mask` 移位对齐）；实测消除长尾等待后 Rollout 吞吐提升 **1.8×**，50 步训练验证集工具正确率提升 **+19%**，并附关闭 Observation Mask 导致 KL 发散的完整消融证据。 |

### 2.3 项目深挖 5 层连环追问卡片库（考前必写）

为简历上的融合项目提前备好这 5 层问答，面试官无论从哪切入都在你的火力网内：

1. **L1 架构选型层**：为什么选 SGLang RadixAttention / XGrammar / Docker Warm Pool，而不是纯 vLLM / Prompt 重试 / Firecracker？各自临界点在哪？
2. **L2 底层实现层**：你的 `ContextCompiler` 如何保证工具表顺序与截断幂等？FSM 掩码如何处理跨符号 BPE Token？多轮 GRPO `shift_mask` 移位细节怎么防止错位 1 个 Token？
3. **L3 压测归因层**：你报的“TTFT 降 68%”是如何排除 Warmup 和提示词长度差异的？单因素消融中每项优化分别贡献了多少？对应的显存或吞吐代价是多少？
4. **L4 故障与一致性层**：工具执行到一半 Worker 宕机重启，如何保证非幂等外部调用不被重复执行？并发瞬时打满沙箱池时怎么背压而不是 OOM？
5. **L5 10× 规模演进层**：现在是单卡 16 并发，若扩到 64 卡、1000 并发多租户生产集群，最先崩溃的三个模块是什么？你会如何切分成分布式路由、LMCache/Mooncake 与 Firecracker 集群？

---

### 2.4 全过程手算与逐字推演（Worked Numerical & Interview Walkthrough）

下面把面试官最爱现场让你**边画边算**的两道核心原语（Online Softmax 流式递推 + GQA Chunked Prefill 矩形因果掩码）以及一场真实的 **5 层项目深挖逐字攻防**完整走一遍，做到闭卷也能像念九九乘法表一样丝滑。

#### 推演 A：Online Softmax 单遍流式不变量手算（为什么 `xs = [1000.0, 1001.0, 999.0]` 绝不溢出）

朴素 Softmax 需要计算 $\sum e^{x_j}$，对 `x = 1000.0` 在 IEEE-754 FP64 中 $e^{1000} > 1.79 \times 10^{308}$ 立刻抛出 `OverflowError`（在 FP32/BF16 中 $x > 88.7$ 就变成 `inf`，`inf / inf = NaN`）。传统 Safe Softmax 需要读两遍 HBM（第 1 遍求 $m = \max x$，第 2 遍求 $d = \sum e^{x-m}$），而 FlashAttention / Triton 必考的 **Online Softmax（Milakov & Gimelshein, 2018）** 仅用 **1 遍流式扫描** 即可同时锁定最终最大值 $m$ 与归一化分母 $d$：

$$
m_t = \max(m_{t-1}, x_t), \qquad d_t = d_{t-1} \cdot e^{m_{t-1} - m_t} + e^{x_t - m_t}
$$

逐元素手算 `xs = [1000.0, 1001.0, 999.0]`（初始 $m_0 = -\infty,\; d_0 = 0$）：

| 流式步 $t$ | 读入 $x_t$ | 新最大值 $m_t$ | 缩放旧分母 $d_{t-1} \cdot e^{m_{t-1}-m_t}$ | 当前项 $e^{x_t - m_t}$ | 累计分母 $d_t$ | 数值安全校验 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Init** | — | $-\infty$ | `0.0` | — | `0.0` | 约定 $0 \cdot e^{-\infty} = 0$（代码以首个元素初始化 $m=x_0, d=1.0$ 避开 `0*inf` NaN！） |
| **$t=1$** | `1000.0` | `1000.0` | `0.0` | $e^{0} = 1.000000$ | `1.000000` | 指数自变量 $= 0 \le 0$，绝不溢出 |
| **$t=2$** | `1001.0` | **`1001.0`** | $1.0 \cdot e^{1000-1001} = e^{-1} \approx 0.367879$ | $e^{0} = 1.000000$ | **`1.367879`** | 自动将历史全部项统一重标定到新基准 `1001.0`！ |
| **$t=3$** | `999.0` | `1001.0` | $1.367879 \cdot e^{0} = 1.367879$ | $e^{-2} \approx 0.135335$ | **`1.503215`** | 仅做乘加，零回读历史元素 |

第二遍发射最终概率 $p_i = e^{x_i - m_3} / d_3$：
- $p_0 = e^{-1} / 1.503215 = \mathbf{0.244728}$
- $p_1 = e^{0} / 1.503215 = \mathbf{0.665241}$
- $p_2 = e^{-2} / 1.503215 = \mathbf{0.090031}$
- 校验和：$0.244728 + 0.665241 + 0.090031 = \mathbf{1.000000}$，全过程指数输入恒 $\le 0$（值域 $(0, 1]$），哪怕输入是 `[10000.0, 10001.0, 9999.0]` 也完全免疫上溢！

#### 推演 B：GQA + Chunked Prefill 矩形因果掩码坐标验真（`past_len = 6, seq_len = 4`）

假设已完成前 6 个历史 Token（位置 `0..5`）的 KV Cache 写入，现在新到达一个 4-token Chunk（位置 `6..9`），总序列长 `total_len = 10`，注意力分数矩阵 `scores` 形状为 `[4, 10]`：

```text
Key Column j:   0   1   2   3   4   5 | 6   7   8   9
              [----- past_kv (6) -----|--- new (4) ---]
Query i=0 (pos 6): 1   1   1   1   1   1 | 1   X   X   X   <- 允许看到 col <= 6，屏蔽 col >= 7 (j - i >= 7)
Query i=1 (pos 7): 1   1   1   1   1   1 | 1   1   X   X   <- 允许看到 col <= 7，屏蔽 col >= 8 (j - i >= 7)
Query i=2 (pos 8): 1   1   1   1   1   1 | 1   1   1   X   <- 允许看到 col <= 8，屏蔽 col >= 9 (j - i >= 7)
Query i=3 (pos 9): 1   1   1   1   1   1 | 1   1   1   1   <- 允许看到 col <= 9，无屏蔽
```

- **正确公式**：屏蔽条件为 $j - i \ge \text{past\_len} + 1 = 7$，即 `torch.triu(ones(4, 10), diagonal=past_len + 1)`！
- **经典翻车对比**：如果随手写成 `diagonal=1`，则 `i=0` 会把 `col 1..9` 全部屏蔽掉，连自己历史里的 5 个 KV Token（`1..5`）以及自身位置 `6` 全变成 `-inf`，导致增量解码与全量前向误差高达 `O(1)` 而不是 `< 1e-5`！

#### 推演 C：5 层项目深挖高分逐字答辩样本（应对“TTFT 降 68%”灵魂追问）

> - **面试官 L1（选型）**：“你为什么用 SGLang RadixAttention + XGrammar，而不是直接用 vLLM + Prompt 报错重试？”
>   **高分答法**：“我们的负载是 16 并发 10 轮 Coding Agent，静态前缀占 3.8K 且每轮共享工具返回上下文。SGLang 的 Radix Tree 原生按前缀最长匹配（LPM）调度且支持树状跨请求共享，在多分支探索时缓存命中率比朴素 FIFO 高 18–25%；解码期用 XGrammar 预编译上下文无关文法掩码（CPU 掩码开销 `< 0.1 ms/token`），把首跳合法 JSON 率从 91% 提到 100%，省掉了整轮重试的 600 ms+ 往返。临界点在于：如果是无共享前缀的单轮短问答，直接用 vLLM V1 反而更轻。”
> - **面试官 L2（底层细节）**：“如果两个 JSON 工具 Schema 字段顺序随机变化，或者 `ContextCompiler` 把第 2 轮长日志事后截断了，会发生什么？”
>   **高分答法**：“都会瞬间击穿前缀链式哈希！KV Block 按 16-token 链式哈希定位，索引 0 附近改 1 个字节就会级联失效后面所有块。所以我们定了三条编译铁律：Tools 按 `name` 字典序 + `sort_keys=True` 序列化；动态时间戳和检索片段只拼尾部；超过 4KB 的工具日志在**首次入库瞬间**就落盘换句柄，绝不事后回改旧回合。”
> - **面试官 L3（压测归因）**：“你说 P95 TTFT 从 820 ms 降到 260 ms，怎么排除冷启动 Warmup 和输入长度分布干扰？显存换了什么代价？”
>   **高分答法**：“压测严格固定了 30 条真实多轮轨迹、固定温度 0、前置 5 轮 Warmup 剔除 JIT/CUDA Graph 编译抖动，且单独拆出 Cold Turn 1 与 Warm Turn 2–10 分别报 P50/P95/P99。消融拆分显示：仅改静态前缀+外置句柄贡献了 47% TTFT 下降，再叠加 LPM 路由贡献余下 21%；代价是 Radix Tree 保留非活跃前缀多占约 18% KV 显存，高并发压测下需靠 LRU 叶子驱逐避免挤占活跃解码槽位。”
> - **面试官 L4（故障一致）**：“如果第 4 步调完支付/写代码工具后 Worker 崩了重启，怎么保证既不丢状态又不重复执行？”
>   **高分答法**：“借助 WAL 状态机实现至少一次调度 + 幂等键防重：调外部工具前先写 `INTENT(run_id, step, idempotency_key)`，完成落盘 `COMMITTED` 与结果哈希；重启重放时命中 `COMMITTED` 直接短路返回缓存观测，命中未提交 `INTENT` 则先携带同一幂等键查询外部网关执行结果再决定续跑或补偿。”
> - **面试官 L5（10× 演进）**：“扩到 64 卡、1000 并发多租户生产集群，最先崩哪三个点？”
>   **高分答法**：“第一是单机前缀路由热点，需要升级为 Prefix-Aware + Bounded-Load 一致性哈希网关（如 `llm-d` / Mooncake Router）；第二是单卡 VRAM 装不下 1000 路工具等待期的 KV Cache，需要引入 LMCache / Mooncake 把冷 KV 异步卸载到 Host DRAM / RDMA KV 池；第三是 Docker 共享宿主机内核无法抗多租户恶意逃逸，沙箱层必须升级为 Firecracker MicroVM + Snapshot Warm Pool。”

---

### 2.5 面试临场决策树与四大赛道评分矩阵

面对 25–45 分钟高压现场面试，大脑容易进入“想到哪敲到哪”的恐慌模式。用下面这棵<strong>临场标准作业决策树（SOP Decision Tree）</strong>强迫自己按高分工程师节奏推进：

```mermaid
flowchart TD
    Start["收到面试题（Live Coding / Project Deep-Dive / System Design）"] --> Type{"题型判断？"}
    Type -->|"手撕代码（25-30 min）"| C1["前 3 分钟先停手：复述需求 + 确认输入/空值/并发/精度契约"]
    C1 --> C2{"核心坑点属于哪一类？"}
    C2 -->|"数值/张量（GQA / Softmax / RoPE / GEMM）"| C3["锁定 3 不变量：防 exp 上溢 + past_len/diagonal 偏移 + FP32 归约与边界清零"]
    C2 -->|"并发/缓存/状态机（Async / LRU / Bucket / WAL）"| C4["锁定 3 不变量：sem 在重试内 + 重抛 CancelledError + monotonic 时钟与 O(1) 结构"]
    C3 --> C5["15 分钟写完干净实现 -> 5 分钟现场跑边界单测 -> 2 分钟主动报时间/空间复杂度与优化方向"]
    C4 --> C5

    Type -->|"项目深挖（20-30 min）"| P1["30 秒 STAR-M 锚定：痛点基线 + 核心机制 + 实测消融数字"]
    P1 --> P2["被追问底层/故障/10x 时：原理一句话定调 -> 点名核心数据结构 -> 锚定回 Capstone 实测图表"]

    Type -->|"系统设计（30-45 min）"| S1["前 3 分钟反问 SLO（TTFT/TPOT/QPS/模型/并发）-> 白板算显存与带宽硬约束"]
    S1 --> S2["先画端到端 MVP 闭环 -> 再按瓶颈迁移逐层加调度/缓存/隔离/容错 -> 主动标出 3 个权衡取舍"]
```

四类核心面试题型的临场时间分配与评分权重矩阵：

| 题型赛道 | 典型时长 | 高分黄金时间切分（沟通 / 核心实现 / 验证复盘） | 面试官一票否决红线（Instant No-Hire） | 拉开差距的 Strong Hire 加分动作 |
| :--- | :---: | :---: | :--- | :--- |
| **Track 1 · GPU / Triton 算子** | 25–30 min | `4m 访存与分块设计` / `16m 编码` / `5m 边界与 Bank 校验` | 漏越界 `mask`、`tl.load` 越界填 `0.0` 做 Softmax、完全算不清 Shared Memory 字节数 | 主动推导出 Arithmetic Intensity、Bank Conflict `+1` Padding 或 XOR Swizzle、FP32 累加防下溢 |
| **Track 2 · Transformer / KV / 采样** | 20–25 min | `3m Shape 与 Mask 对齐` / `14m 编码` / `5m allclose 验证` | 增量解码与全量前向不一致、漏加 `past_len`、Top-p 误删第 1 高概率 Token | 现场手写 Prefill + Chunked Prefill + Decode 三阶段 `max_diff < 1e-5` 断言并指出 GQA KV 字节省了几倍 |
| **Track 3 · 异步并发 / 缓存 / 状态机** | 25 min | `3m 状态与锁边界` / `15m 编码` / `7m 故障注入单测` | `async with sem:` 包住 `sleep`、吞掉 `CancelledError`、用 `time.time()` 做限流器 | 主动注入超时+取消+NTP 回拨三个故障用例，指出 `OrderedDict` 块级哈希与 Radix Tree 的权衡 |
| **Track 4 · 项目深挖与系统设计** | 30–45 min | `3m 约束与指标` / `20m 核心推演` / `10m 故障与 10× 演进` | 简历数字说不清基线条件、无法解释为何不选替代方案、被追问 3 层就含糊其辞 | 拿出单因素消融数据、真实排障日志与 `kanzaler123.github.io` 压测图，主动给出代价折衷与演进临界点 |

---

### 2.6 真实面试翻车现场与急救排障手册（War Stories & Debugging Playbook）

#### 事故现场 1：手撕 `asyncio` 并发重试池把 `Semaphore` 锁套在 `backoff sleep` 外面，面试官一加故障用例当场死锁

- **① 翻车现象与面试现场日志**：候选人在 15 分钟内飞快写完了 `run_bounded_retries`，普通成功用例一次通过。面试官微笑着加了一个压测场景：`max_concurrency=2`，提交 1 个必败重试任务（退避 `0.2s + 0.4s`）+ 4 个仅需 `5 ms` 的健康任务，总墙钟时间预期 `< 0.7 s` 且 4 个健康任务应在 `< 30 ms` 内全部先完成。实测输出触目惊心：
  ```text
  [INTERVIEWER TEST] max_concurrency=2, 2 flaky tasks (backoff 0.2s+0.4s) + 4 healthy tasks (5ms each)
  Naive impl: healthy tasks finished at t=618.4 ms (BLOCKED FOR 600ms BY SLEEPING FAILED TASKS!)
  Cancel test: outer task.cancel() caught by `except BaseException:` -> worker kept retrying 3x (ZOMBIE!)
  ```
- **② 底层根因链**：
  1. 代码写成了 `async with sem: for attempt in range(max_retries + 1): ... await asyncio.sleep(backoff)`——2 个失败任务在长达 `0.6 s` 的退避休眠期内死抓着全部 2 个信号量槽位不放，导致后面 4 个 5ms 健康任务活活饿死在队列外；在生产工具网关上，这会直接把单点抖动放大为全服雪崩！
  2. 捕获异常时顺手写了裸 `except:` 或 `except BaseException:` 而未先重抛 `asyncio.CancelledError`，导致上层 `wait_for` 或用户断开取消请求时，退避重试循环竟然把取消信号吞掉继续往上游发请求。
- **③ 一线诊断脚本（10 行计时探针立刻揪出锁内休眠与吞取消）**：
  ```python
  import asyncio, time

  async def audit_concurrency_invariants(runner_fn):
      t0 = time.perf_counter()
      healthy_done_ms = []
      async def slow_fail():
          raise RuntimeError("boom")
      async def fast_ok():
          await asyncio.sleep(0.005)
          healthy_done_ms.append((time.perf_counter() - t0) * 1000)
          return "ok"
      # 2 failing tasks (backoff 0.1s + 0.2s = 0.3s) + 2 fast tasks with max_conc=2
      res = await asyncio.gather(
          runner_fn([slow_fail, slow_fail, fast_ok, fast_ok], max_concurrency=2, timeout_s=0.05, max_retries=2, base_backoff_s=0.1),
          return_exceptions=True,
      )
      # If sem releases during backoff, fast_ok finishes well before 100ms!
      print(f"fast_ok completion times (ms): {[round(x, 1) for x in healthy_done_ms]} | result={res}")
  ```
- **④ 生产修复与防回归 CI 门禁**：
  - 永远把 `async with sem:` 缩到**单次尝试的最内层**，只包裹 `await asyncio.wait_for(factory(), timeout=timeout_s)`，将 `await asyncio.sleep(backoff)` 彻底移出 `async with sem:` 块外；
  - 异常分支第一顺位永远写 `except asyncio.CancelledError: raise`；
  - **考前自测门禁**：本节点 `python scripts/run-labs.py --node coding-resume-mock --mode bugs` 已内置这两类经典 Bug 注入测试，考前必须闭卷通过 `test_correctness.py` 全部边界用例！

#### 事故现场 2：手撕 `TokenBucketLimiter` 误用 `time.time()` 遭遇时钟回拨 + `LRUPrefixBlockCache` 命中忘记刷新 Recency

- **① 翻车现象与面试现场日志**：候选人实现了限流器与 LRU 前缀缓存，面试官追问“如果服务器 NTP 同步把墙钟向后拨了 5 秒，或者同一段 8-token System Prompt 被高频访问但后续又写入 3 个新会话，你的代码会发生什么？”随后一跑单元测试两个隐蔽缺陷同时暴露：
  ```text
  [TEST 1: NTP Backwards Jump t=10.0 -> t=5.0]
    Buggy TokenBucket: dt = -5.0 -> _tokens = 2.0 + (-5.0 * 10) = -48.0 -> DENIED FOR NEXT 4.8 SECONDS!
  [TEST 2: Hot Prefix Access + Eviction (cap=3)]
    put([1..4, 5..8]) -> match([1..4]) HIT! -> put([9..12, 13..16])
    Buggy LRU: evicted [1..4] (THE HOTTEST SYSTEM PROMPT!) instead of [5..8]!
  ```
- **② 底层根因链**：
  1. `time.time()` 是可被 NTP / 闰秒 / 虚拟化宿主机校时向后跳变的**墙钟时间（Wall Clock）**；未做 `now > self._last_ts` 保护时，负的 `dt` 会直接把剩余令牌扣成巨额负数，且如果把 `_last_ts` 覆写为回拨后的旧时间，之后时间追上时还会凭空多发双倍令牌！
  2. `LRUPrefixBlockCache.match_prefix()` 只做了 `if key in self._store:` 查表，忘了调用 `self._store.move_to_end(key)` 将命中的前缀块提升到 MRU 队尾；结果热点 System Prompt 块反而最早被 `popitem(last=False)` 淘汰，线上一旦发生淘汰就会引发全局 Prefix Cache 命中率断崖下跌。
- **③ 一线诊断与修复要点**：
  - 限流器/熔断器计时器一律默认注入 `clock=time.monotonic`，并在 `allow()` 中强制写 `if now > self._last_ts: dt = now - self._last_ts; self._tokens = min(self.capacity, self._tokens + dt * self.rate_per_sec); self._last_ts = now`（回拨时既不扣令牌也不回拨 `_last_ts`）；
  - `LRUPrefixBlockCache` 每次 `match_prefix()` 命中和 `put_prefix()` 重复写入时，必须严格调用 `self._store.move_to_end(key)` 保持 $O(1)$ 真实 LRU 序。

#### 事故现场 3：简历数字无法承受第 3 层消融追问，把“含冷启动偏差的 Demo 提速”写成生产结论导致终面挂

- **① 翻车现象与面试对话还原**：候选人简历写着“优化自研 Agent 推理服务，TTFT 降低 74%、吞吐提升 3.2×”。终面 Bar Raiser 连续三问：
  1. “你的基线 1.2 s TTFT 是不是把第 1 次模型加载/CUDA Graph 编译冷启动也算进去了？”——候选人支支吾吾；
  2. “3.2× 吞吐是在什么并发度、输入/输出长度分布和什么 TPOT SLA 约束下测的？没卡 TPOT 的纯吞吐对比没有意义。”——候选人答不出 SLA 与长度分布；
  3. “你同时开了 Prefix Cache、Chunked Prefill 和 FP8，每个改动单独贡献了多少？有没有哪个带来了精度下降或显存代价？”——候选人从未跑过单因素消融。
- **② 底层根因链**：没有把压测环境、随机种子、Warmup 剥离、SLA Goodput 口径与单因素消融表当成“代码级交付物”固化进仓库，仅凭某次顺手跑出的最好看数字写简历，经不起专业系统工程师的交叉盘问。
- **③ 考前证据审计清单（Resume Evidence Guardrail）**：
  在把任何一行量化成果写上简历前，必须在本地项目目录用一份 `bench_manifest.json` 核验以下 6 项全部落盘可查：
  1. **硬件与版本锁死**：GPU 型号/显存、CUDA/PyTorch/vLLM/SGLang 精确版本号；
  2. **负载分布透明**：Prompt/Output Token 分布（均值、P95）、并发度、到达模式（Poisson vs 闭环）；
  3. **冷热分离**：明确剔除 Warmup 轮次，分别给出 Cold Turn 1 与 Warm Turn 2–N 的 P50/P95/P99；
  4. **单因素消融表**：`Baseline -> +Opt1 -> +Opt1+Opt2 -> Full` 每一步独立指标变化；
  5. **反向代价指标**：明确列出优化付出的显存、准确率（如 `pass^k` / perplexity）或 CPU 额外开销；
  6. **公开直链**：每个数字都能点进 GitHub 仓库脚本或 `kanzaler123.github.io` 交互图表复现。

## 3. 工程实战与最小可运行模板

下面是一份可直接运行的 **全栈高频手撕六件套自测包（`coding_drill_pack.py`）**：既包含 **PyTorch GQA + 增量 KV Cache（含 Chunked Prefill 矩形因果掩码）** 与 **三态熔断器**，又完整覆盖本节点 Kata 考核的 **纯 Python 4 大核心原语（Naive 缺陷版 vs Production 不变量版对照）**：
1. **Online Softmax 1D/2D**（对比朴素 `exp(x)` 上溢崩溃 vs 1-pass 流式运行最大值重标定）；
2. **LRU Prefix Block Cache**（$O(1)$ `OrderedDict` 链式前缀块匹配 + MRU 刷新 + LRU 淘汰）；
3. **Token-Bucket 限流器**（单调时钟 + 抗 NTP 回拨不变量）；
4. **`asyncio` 有界并发重试池**（证明 `Semaphore` 在重试循环内让健康请求零阻塞 + `CancelledError` 严格穿透）。

建议合上本页，自己新建文件限时 25 分钟闭卷默写后对比跑测！

```python
"""高频手撕全栈自测包：1) Online Softmax  2) LRU Prefix Cache  3) TokenBucket  4) Async Pool+Breaker  5) PyTorch GQA+KV Cache."""
from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from typing import Awaitable, Callable, Sequence, TypeVar

T = TypeVar("T")


# ============================================================================
# Primitive 1: Numerically Stable Online Softmax (1D / 2D)
# ============================================================================
def online_softmax_1d(xs: Sequence[float]) -> list[float]:
    if not xs:
        raise ValueError("input sequence must not be empty")
    m = xs[0]
    d = 1.0
    for x in xs[1:]:
        m_new = x if x > m else m
        d = d * math.exp(m - m_new) + math.exp(x - m_new)
        m = m_new
    return [math.exp(x - m) / d for x in xs]


def online_softmax_2d(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    return [online_softmax_1d(row) for row in matrix]


# ============================================================================
# Primitive 2: O(1) LRU Prefix Block Cache (vLLM APC / Radix Essence)
# ============================================================================
class LRUPrefixBlockCache:
    def __init__(self, capacity_blocks: int, block_size: int = 4) -> None:
        if capacity_blocks <= 0 or block_size <= 0:
            raise ValueError("capacity_blocks and block_size must be positive")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self._store: OrderedDict[tuple[int, ...], int] = OrderedDict()
        self.evictions = 0

    def _prefix_keys(self, tokens: Sequence[int]) -> list[tuple[int, ...]]:
        n_blocks = len(tokens) // self.block_size
        return [tuple(tokens[: (i + 1) * self.block_size]) for i in range(n_blocks)]

    def match_prefix(self, tokens: Sequence[int]) -> int:
        matched_blocks = 0
        for key in self._prefix_keys(tokens):
            if key not in self._store:
                break
            self._store.move_to_end(key)  # CRITICAL: promote hit block to MRU!
            matched_blocks += 1
        return matched_blocks * self.block_size

    def put_prefix(self, tokens: Sequence[int]) -> int:
        evicted_now = 0
        for key in self._prefix_keys(tokens):
            if key in self._store:
                self._store.move_to_end(key)
                continue
            while len(self._store) >= self.capacity_blocks:
                self._store.popitem(last=False)
                self.evictions += 1
                evicted_now += 1
            self._store[key] = 1
        return evicted_now


# ============================================================================
# Primitive 3: Monotonic-Clock Token-Bucket Rate Limiter (NTP-Jump Safe)
# ============================================================================
class TokenBucketLimiter:
    def __init__(self, rate_per_sec: float, capacity: float, clock: Callable[[], float] = time.monotonic) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate_per_sec = rate_per_sec
        self.capacity = capacity
        self._clock = clock
        self._tokens = float(capacity)
        self._last_ts = self._clock()

    def allow(self, cost: float = 1.0) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        now = self._clock()
        if now > self._last_ts:  # Immune to backwards clock jumps
            dt = now - self._last_ts
            self._tokens = min(self.capacity, self._tokens + dt * self.rate_per_sec)
            self._last_ts = now
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False


# ============================================================================
# Primitive 4: Circuit Breaker + Bounded Async Retry Pool (Sem INSIDE Retry!)
# ============================================================================
class CircuitBreaker:
    """三态熔断器：CLOSED -> OPEN -> HALF_OPEN。"""
    def __init__(self, fail_threshold: int = 3, recovery_s: float = 0.2) -> None:
        self.fail_threshold, self.recovery_s = fail_threshold, recovery_s
        self.failures, self.opened_at = 0, 0.0
        self.state = "CLOSED"

    def allow(self) -> bool:
        if self.state == "OPEN":
            if time.monotonic() - self.opened_at >= self.recovery_s:
                self.state = "HALF_OPEN"
                return True
            return False
        return True

    def on_success(self) -> None:
        self.failures, self.state = 0, "CLOSED"

    def on_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.fail_threshold:
            self.state, self.opened_at = "OPEN", time.monotonic()


async def run_bounded_retries(
    task_factories: Sequence[Callable[[], Awaitable[T]]],
    max_concurrency: int,
    timeout_s: float,
    max_retries: int = 2,
    base_backoff_s: float = 0.01,
    breaker: CircuitBreaker | None = None,
) -> list[T]:
    if max_concurrency < 1 or timeout_s <= 0 or max_retries < 0:
        raise ValueError("invalid concurrency/timeout/retries")
    sem = asyncio.Semaphore(max_concurrency)

    async def _worker(fn: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(max_retries + 1):
            try:
                async with sem:  # CRITICAL: ONLY wrap the single attempt, NEVER backoff sleep!
                    if breaker is not None and not breaker.allow():
                        raise RuntimeError("CIRCUIT_OPEN")
                    res = await asyncio.wait_for(fn(), timeout=timeout_s)
                if breaker is not None:
                    breaker.on_success()
                return res
            except asyncio.CancelledError:
                raise  # CRITICAL: never swallow cancellation
            except RuntimeError as exc:
                if str(exc) == "CIRCUIT_OPEN":
                    raise
                if breaker is not None:
                    breaker.on_failure()
                if attempt == max_retries:
                    raise
                await asyncio.sleep(base_backoff_s * (2**attempt))
            except Exception:
                if breaker is not None:
                    breaker.on_failure()
                if attempt == max_retries:
                    raise
                await asyncio.sleep(base_backoff_s * (2**attempt))
        raise RuntimeError("unreachable")

    return list(await asyncio.gather(*(_worker(fn) for fn in task_factories)))


# ============================================================================
# Primitive 5 (Optional PyTorch): GQA + Incremental / Chunked Prefill KV Cache
# ============================================================================
def run_gqa_check_if_torch_available() -> str:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return "SKIPPED (torch not installed)"

    class GQAAttentionWithKVCache(nn.Module):
        def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
            super().__init__()
            assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
            self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
            self.head_dim = d_model // n_heads
            self.n_rep = n_heads // n_kv_heads
            self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
            self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
            self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
            self.wo = nn.Linear(d_model, d_model, bias=False)

        def forward(
            self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            bsz, seq_len, _ = x.shape
            q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            present_kv = (k, v)
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
            total_len = k_exp.size(2)
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if seq_len > 1:
                past_len = total_len - seq_len
                mask = torch.triu(
                    torch.ones(seq_len, total_len, device=x.device, dtype=torch.bool),
                    diagonal=past_len + 1,  # CRITICAL for Chunked Prefill!
                )
                scores = scores.masked_fill(mask, float("-inf"))
            out = torch.matmul(F.softmax(scores, dim=-1), v_exp)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
            return self.wo(out), present_kv

    torch.manual_seed(0)
    attn = GQAAttentionWithKVCache(d_model=64, n_heads=8, n_kv_heads=2).eval()
    x = torch.randn(2, 10, 64)
    full_out, _ = attn(x)
    # Test BOTH Chunked Prefill (4 + 2) AND single-token Decode (4 steps)
    c1, kv = attn(x[:, :4])
    c2, kv = attn(x[:, 4:6], past_kv=kv)
    outs = [c1, c2]
    for i in range(6, 10):
        o, kv = attn(x[:, i : i + 1], past_kv=kv)
        outs.append(o)
    max_diff = (full_out - torch.cat(outs, dim=1)).abs().max().item()
    assert max_diff < 1e-5, f"KV Cache mismatch: {max_diff}"
    return f"PASS (max_diff={max_diff:.2e})"


async def run_self_tests() -> None:
    # 1) Online Softmax extreme logits (10000+ would overflow naive exp!)
    probs = online_softmax_1d([10000.0, 10001.0, 9999.0])
    assert abs(sum(probs) - 1.0) < 1e-12 and abs(probs[1] - 0.6652409558) < 1e-6

    # 2) LRU Prefix Block Cache MRU promotion & eviction
    cache = LRUPrefixBlockCache(capacity_blocks=3, block_size=4)
    assert cache.put_prefix([1, 2, 3, 4, 5, 6, 7, 8]) == 0
    assert cache.match_prefix([1, 2, 3, 4]) == 4  # promote block 1 to MRU
    assert cache.put_prefix([1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16]) == 1  # evicts [1..8], keeps [1..4]
    assert cache.match_prefix([1, 2, 3, 4]) == 4 and cache.match_prefix([1, 2, 3, 4, 5, 6, 7, 8]) == 4

    # 3) TokenBucket backwards-clock immunity
    fake_t = [10.0]
    lim = TokenBucketLimiter(rate_per_sec=2.0, capacity=2.0, clock=lambda: fake_t[0])
    assert lim.allow(2.0) and not lim.allow(1.0)
    fake_t[0] = 5.0  # NTP backwards jump!
    assert not lim.allow(0.5)
    fake_t[0] = 10.5  # +0.5s after original 10.0 -> exactly +1.0 token refilled
    assert lim.allow(1.0)

    # 4) Async bounded retries: healthy task NOT blocked by failing task backoff!
    state = {"flaky": 0}
    healthy_elapsed_ms: list[float] = []
    t0 = time.perf_counter()

    async def flaky_then_ok() -> str:
        state["flaky"] += 1
        if state["flaky"] == 1:
            raise ValueError("transient")
        return "recovered"

    async def fast_healthy() -> str:
        await asyncio.sleep(0.005)
        healthy_elapsed_ms.append((time.perf_counter() - t0) * 1000.0)
        return "fast"

    res = await run_bounded_retries([flaky_then_ok, fast_healthy], max_concurrency=1, timeout_s=0.1, max_retries=2, base_backoff_s=0.06)
    assert res == ["recovered", "fast"] and healthy_elapsed_ms[0] < 40.0

    # 5) Optional GQA + Chunked Prefill KV Cache check
    gqa_status = run_gqa_check_if_torch_available()
    print(
        f"[ALL PASS] OnlineSoftmax=[{probs[0]:.4f},{probs[1]:.4f},{probs[2]:.4f}] | "
        f"LRUEvictions={cache.evictions} | HealthyDuringBackoff={healthy_elapsed_ms[0]:.1f}ms | GQA={gqa_status}"
    )


if __name__ == "__main__":
    asyncio.run(run_self_tests())
```

#### 预期定量验收基线表（Expected Quantitative Verification Output）

| 自测模块 | 验收断言 / 压力探针 | Naive 缺陷版实测表现 | Production 不变量版预期输出 |
| :--- | :--- | :--- | :--- |
| **Online Softmax** | `xs = [10000.0, 10001.0, 9999.0]` | `OverflowError: math range error` / `NaN` | `[0.2447, 0.6652, 0.0900]`，误差 `< 1e-12` |
| **LRU Prefix Cache** | `cap=3`, 热点块读后插入 2 新块 | 误淘汰热点 `[1..4]`（命中归 0） | 精准淘汰冷块 `[1..8]`，`evictions=1`，热点保持命中 `4` |
| **Token Bucket** | `t=10.0 -> 5.0` NTP 时钟回拨 | `_tokens` 变 `-10.0`，服务拒流 5s | 忽略回拨不扣令牌，`t=10.5` 精确回充 `1.0` 令牌 |
| **Async Retry Pool** | `max_conc=1`，故障退避 `60ms` + 健康任务 `5ms` | 健康任务被迫干等 `> 65 ms` | 退避期间释放 `sem`，健康任务 `< 15 ms` 即完成 |
| **GQA + Chunked KV** | `4 + 2 + 1×4` 增量 vs `10` 全量前向 | `diagonal=1` 导致误差 `> 0.35` | `diagonal=past_len+1`，`max_diff < 1e-5` |

#### 考前交卷 8 项自检清单（Live-Coding Pre-Submit Checklist）
- [ ] 是否在敲第一行代码前花 2 分钟向面试官复述并确认了空输入、非法参数与异常语义？
- [ ] 所有指数/归约计算是否锁定防溢出基准（减去最大值、FP32 累加）且无 `0 * inf` NaN？
- [ ] 涉及 KV Cache 拼接与 Chunked Prefill 时，是否校验了 `past_len` 偏移与矩形掩码 `diagonal=past_len+1`？
- [ ] 所有限流/熔断/超时计时是否使用单调时钟 `time.monotonic()`（并支持依赖注入 Mock 时钟做单测）？
- [ ] `asyncio.Semaphore` 是否严格放在重试循环内部，且 `except asyncio.CancelledError: raise` 置于最前？
- [ ] LRU/缓存数据结构是否做到查/改/淘汰均为 $O(1)$，且命中有显式刷新 Recency？
- [ ] 是否现场编写了至少 1 条正常路径 + 2 条极端边界单测（空/溢出/回拨/并发取消）？
- [ ] 写完后是否主动口述时间复杂度、空间复杂度以及工程扩缩到 10× 规模的下一个演进点？

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

市面上四个高星大模型/Agent 面试仓库（`Imironman123/llm-interview-notes`、`adongwanai/AgentGuide`、`youngyangyang04/llm-master`、`ChanChiChoi/llm-from-zero-to-interview`）与真机算子刷题平台（`LeetGPU`、`srush/triton-puzzles`）彼此有大量内容重叠——如果按仓库逐本死背，不仅低效还极易陷入“八股背得熟、现场敲不出、追问三层就卡壳”的误区。

把这 5 个来源去重合并后，AI Infra × Agent Infra 实习面试的真实考察面恰好收敛为**四条结构化冲刺赛道（4-Track Sprint Bank）**，每条赛道明确分工、绝不重复刷题：

| 冲刺赛道 | 融通后的核心来源 | 面试考察形式与限时 | 核心去重题库清单 | 达标通关标准 |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1 · 手撕 GPU / Triton 算子** | `LeetGPU`（主战真卡）+ `srush/triton-puzzles`（边界补强） | 共享屏手写 CUDA C++ / Triton（25–30 min） | Vector Add、Warp Shuffle Reduction、Fused Softmax、RMSNorm、Shared Memory Tiled MatMul、FlashAttention Forward | 零查文档写出正确指针/掩码逻辑，能口头算清 Shared Memory 占用、Bank Conflict 与合并访存 |
| **Track 2 · 手撕 Transformer / KV / 采样组件** | `ChanChiChoi/llm-from-zero-to-interview`（手撕主库）+ `Imironman123/llm-interview-notes`（定量校验） | 白板/在线 IDE 写纯 PyTorch（20–25 min） | BPE 分词合并、RoPE 旋转位置编码、GQA + 增量 KV Cache（含 Chunked Prefill Mask）、SwiGLU + RMSNorm、LoRA 线性层、Top-k / Top-p / Temperature 采样 | 现场构造 `torch.allclose` 数值对齐单测误差 $<10^{-5}$，精准处理 `past_len` 偏移与广播维度 |
| **Track 3 · 手撕异步并发 / 调度器 / 状态机** | `adongwanai/AgentGuide`（工程架构）+ `youngyangyang04/llm-master`（vLLM/MCP 机制） | Python `asyncio` / 数据结构手写（25 min） | 有界并发异步池（信号量+超时+指数退避+取消传播）、Token Bucket + 三态熔断器、PagedAttention BlockManager（CoW）或 Prefix Radix Tree、Durable WAL Checkpoint 重放 FSM | 并发与超时故障注入下**零槽位泄漏、零吞取消异常、零非幂等重放**，时间/空间复杂度一次报准 |
| **Track 4 · 简历量化与 5 层项目深挖防线** | `Imironman123/llm-interview-notes`（系统深挖）+ `adongwanai/AgentGuide`（Agent 防线）+ `youngyangyang04/llm-master`（源码级真题） | 20–30 min 简历项目 5 层连环追问 + 源码对照 | vLLM/SGLang 调度与 KV 内存源码深挖、DeepSpeed ZeRO 通信量、MCP/沙箱安全边界、融合项目 5 层防线（选型/实现/归因/故障/10× 演进） | 把一切抽象八股顺滑锚定回**自己写过的代码模块、实测消融数字与展示站图表** |

### 4.2 四大赛道高频失分点与源码级不变量拆解

#### 1) Track 1（GPU / Triton 算子：`LeetGPU` × `triton-puzzles`）必守不变量

- **越界掩码与归约哨兵值**：Triton 写 Fused Softmax 时，对越界列 `mask = cols < N` 做 `tl.load(..., other=-float("inf"))`（**绝不能填 `0.0`**，否则负数行求 `tl.max` 会被错误拉抬到 `0.0`）；RMSNorm / Softmax 在 BF16/FP16 输入下必须转 `tl.float32` 做平方和与指数归约后再转回低精度，避免下溢或方差精度崩塌。
- **CUDA Warp Shuffle 与 Tiled GEMM 边界**：Warp 级归约采用 `for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);`，跨 Warp 经 Shared Memory 二次归约；Tiled MatMul 加载 A/B 分块时必须做双重越界清零保护（`row < M && k_idx < K`），并在列共享内存布局中对易冲突步幅加 `+1` Padding 规避 32-way Bank Conflict。
- **FlashAttention Forward 核心递推**：分块遍历 $K_j, V_j$ 时在线维护行最大值 $m_i$ 与指数归一化分母 $l_i$：

  $$
  m_{\text{new}} = \max(m_i, m_{ij}), \qquad l_{\text{new}} = e^{m_i - m_{\text{new}}} l_i + e^{m_{ij} - m_{\text{new}}} l_{ij}
  $$

  $$
  O_{\text{new}} = e^{m_i - m_{\text{new}}} O_i + e^{m_{ij} - m_{\text{new}}} P_{ij} V_j
  $$

  **高频陷阱**：在遍历完所有 $K_j$ 分块前不要急着除以 $l_{\text{new}}$（循环末尾统一做一次 $O / l$ 即可减少除法并提升数值稳定），且 Causal Mask 仅需作用在主对角线分块内，上三角块直接 `continue` 跳过。

#### 2) Track 2（Transformer / KV / 采样：`llm-from-zero-to-interview`）必守不变量

- **RoPE 增量位置偏移（头号扣分点）**：旋转公式对相邻或前后半维 $(x_0, x_1)$ 施加 $(x_0\cos\theta - x_1\sin\theta,\; x_0\sin\theta + x_1\cos\theta)$；Decode 单步推理时**必须从 `position_id = past_len` 开始查表**，漏加 `past_len` 会让所有新生成 Token 永远被旋转到位置 `0`。
- **GQA + Chunked Prefill 因果掩码**：如本节点第 3 节代码所示，当 `past_kv` 非空且新输入 `seq_len > 1` 时，注意力矩阵是 `[seq_len, past_len + seq_len]` 的矩形，上三角因果掩码必须设 `diagonal = past_len + 1` 而非 `1`；KV 头复制必须用 `repeat_interleave(n_rep, dim=1)` 保持组内连续对应（而非整组 `repeat` 错乱配对）。
- **LoRA 初始化与 Top-p（Nucleus）边界截断**：
  - LoRA 必须初始化 $A \sim \mathcal{N}(0, \sigma^2)$、**$B = \mathbf{0}$**，保证训练第 0 步增量 $\Delta W = \frac{\alpha}{r}BA = \mathbf{0}$ 不破坏预训练权重起点。
  - Top-p 采样将概率降序排列并计算累积和 `cumsum` 后，屏蔽掩码必须**右移一位**：`remove_mask[..., 1:] = cumsum[..., :-1] > p` 且 `remove_mask[..., 0] = False`——保证刚好跨过阈值 $p$ 的那个边界 Token 以及概率最高的第 1 个 Token 绝不被误删！
- **BPE 合并优先级**：编码推理时必须按训练词表记录的 **Merge Rank 最小者优先**迭代合并相邻 Token 对，而非从左到右贪心匹配。

#### 3) Track 3（异步并发 / 调度 / 状态机：`AgentGuide` × `llm-master`）必守不变量

- **`asyncio` 并发池三条铁律**：① `async with sem:` **必须放在重试循环内部**（严禁包在 `backoff sleep` 外面占着茅坑休眠堵死健康请求）；② `except asyncio.CancelledError: raise` 必须在兜底异常前显式重抛；③ Token Bucket 与 Circuit Breaker 计时器必须使用单调时钟 `time.monotonic()`，防止 NTP 校时回拨引发永久熔断或令牌负数。
- **Paged KV BlockManager 与 Prefix Radix Tree**：块表支持写时复制（CoW）时，修改引用计数 `ref_count > 1` 的物理块前必须分配新块并递减原块计数；Radix Tree 驱逐仅允许从 `lock_ref == 0` 的叶节点自底向上回收。
- **Durable WAL 状态机**：任何非幂等工具调用前先落盘 `INTENT` 记录，执行完毕再写入 `COMMITTED` 与结果摘要；崩溃重放时命中已提交步骤直接返回缓存结果，杜绝重复扣费或重复执行。

#### 4) Track 4（源码深挖与项目 5 层反杀：`llm-interview-notes` × `AgentGuide` × `llm-master`）

`youngyangyang04/llm-master` 与 `Imironman123/llm-interview-notes` 汇总了大厂面试最爱深追的源码模块——**vLLM（`LLMEngine` / `Scheduler` / `BlockSpaceManager`）**、**DeepSpeed（ZeRO-1/2/3 分片与卸载通信）**、**SGLang（`RadixCache` / Overlap Scheduler）** 以及 **MCP（JSON-RPC 传输与工具网关权限隔离）**。回答这类问题的高分策略是<strong>“原理一句定调 → 核心数据结构点名 → 立刻锚定回自己的 Capstone 实测”</strong>：
- 例：当面试官按 `llm-master` 题库追问“vLLM 发生显存不足抢占（Preemption）时 Swap 和 Recompute 怎么选？”时，先报出两者的核心权衡（Swap 占 PCIe 带宽与 Host RAM、Recompute 吃 Prefill 算力），紧接着自然切回你在融合项目中做的单卡定量测算（如 Qwen2.5-7B@16K PCIe 回载 ~41 ms vs 重算 ~1,500 ms 的临界公式及 LMCache 消融数据），顺势把面试主动权拉回自己的 5 层防线内。

### 4.3 经典论文底座、工程规范与 14 天单卡/本地复现冲刺

#### 高频手撕原语的经典论文与本地复现桥接

面试官考察的每一道手撕原语都不是凭空编造的，而是大厂核心论文与开源引擎的最简骨架——答题时顺口点出出处与论文核心结论，立刻形成降维打击：

| 手撕原语 | 经典论文 / 开源出处 | 核心思想一句话锚定 | 本地纯 CPU / 单卡 5 分钟复现路径 |
| :--- | :--- | :--- | :--- |
| **Online Softmax / FlashAttention** | Milakov & Gimelshein (2018) *Online normalizer*; Dao et al. (ICLR 2024) *FlashAttention-2* | 1-pass 流式重标定 running max $m_i$ 与分母 $l_i$，消除 $O(N^2)$ HBM 物化 | 运行本章 Kata `online_softmax_1d/2d` + 回练 [`flash-attention`](/notes/04-ai-infra-advanced/flash-attention/) |
| **LRU Prefix Block Cache / Radix** | Kwon et al. (SOSP 2023) *PagedAttention*; Zheng et al. (NeurIPS 2024) *SGLang* | 链式前缀块哈希 / 前缀基数树配合 LRU 叶子驱逐实现跨请求零重算复用 | 运行本章 Kata `LRUPrefixBlockCache` + 回练 [`agentic-prefix-kv`](/notes/05-capstone-and-internship/agentic-prefix-kv/) |
| **Bounded Async Pool + Breaker** | Nygard *Release It!* (2nd Ed.); Trio *Notes on Structured Concurrency* | `Semaphore` 只锁单次执行、取消异常严格向上穿透、三态熔断阻断级联雪崩 | 运行本章 Kata `run_bounded_retries` + 回练 [`python-asyncio`](/notes/00-foundations/python-asyncio/) |
| **ACI 与 5 层评测防线** | Yang et al. (NeurIPS 2024) *SWE-agent*; Anthropic *Building Effective Agents* | 精简正交动作空间 + 可操作报错契约 + `pass^k` 一致性评测门禁 | 联调 [`capstone-bench`](/notes/05-capstone-and-internship/capstone-bench/) 生成单因素消融表与展示站直链 |

#### 考前 14 天双栈闭卷冲刺排期（零重复、强输出）

1. **Day 1–4（底层手撕肌肉记忆）**：每天限时 2 题完成 Track 1（`LeetGPU` 6 道核心算子 + `triton-puzzles` 前 8 关）与 Track 2（`llm-from-zero-to-interview` 的 BPE / RoPE / GQA+KV / LoRA / Top-p 闭卷默写与单测验证）。
2. **Day 5–8（系统并发与定量查漏）**：闭卷限时刷通 Track 3 全部 4 道并发/调度/状态机真题，并用 `Imironman123/llm-interview-notes` 逐条过筛显存、带宽、ZeRO/3D 并行与推理调度公式盲点。
3. **Day 9–11（简历量化与 5 层防线定稿）**：对照 `AgentGuide` 与本节点 2.2 节完成 1 页简历量化改写（挂齐 GitHub 与 `kanzaler123.github.io` 直链），为每个主项目写出完整 5 层连环追问卡片并核对源码行号与消融表数字。
4. **Day 12–14（全真计时模拟与定向补丁）**：完成 1 场 45 分钟 **AI Infra 专场** + 1 场 45 分钟 **Agent Infra 专场**模拟面试，全程录音转写，针对暴露出的卡壳点当晚补齐代码单测与速算推导。

#### 跨阶段闭环衔接

- **系统设计与量化速算防线**：直接联动 [`infra-sys-design`](/notes/05-capstone-and-internship/infra-sys-design/) 的 1 页定量速算卡与 6 大高频白板模板，补齐面试中“非编程轮”的架构推演能力。
- **作品集与实测证据源头**：直接引用 [`capstone-bench`](/notes/05-capstone-and-internship/capstone-bench/) 产出的消融表、三层 Trace 截图与展示站直链，让简历上的每一个百分数都能当场亮出证据。
- **Triton 算子底层补强**：若 Track 1 手撕 Triton 指针算术或二维分块掩码卡顿，立即回查 [`triton-kernels`](/notes/03-ai-infra-basics/triton-kernels/) 复习 Block Pointer 与 Softmax/RMSNorm 内存布局。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| GPU 在线刷题平台 | **LeetGPU** & **triton-puzzles** | 真卡限时 CUDA/Triton 算子（Vector Add / Reduction / Softmax / RMSNorm / Tiled GEMM / FlashAttention） | [`leetgpu.com`](https://leetgpu.com) · [`srush/triton-puzzles`](https://github.com/srush/triton-puzzles) |
| 从零手撕题库 | **llm-from-zero-to-interview** | 纯 PyTorch 手撕 BPE、RoPE、GQA+KV Cache、SwiGLU、LoRA、Top-p 采样与高危边界不变量 | [`ChanChiChoi/llm-from-zero-to-interview`](https://github.com/ChanChiChoi/llm-from-zero-to-interview) |
| AI Infra 高频考点 | **llm-interview-notes** | 推理/训练显存与通信定量速算、PagedAttention/Chunked Prefill/PD 分离、ZeRO/3D 并行与量化高频深挖 | [`Imironman123/llm-interview-notes`](https://github.com/Imironman123/llm-interview-notes) |
| Agent 工程演进防线 | **AgentGuide** | AI Infra × Agent 工程栈演进、Context 纪律、MCP 安全、沙箱隔离与 `pass^k` 评测架构答辩 | [`adongwanai/AgentGuide`](https://github.com/adongwanai/AgentGuide) |
| 源码级大厂真题 | **llm-master** | vLLM / DeepSpeed / SGLang 源码级追问、Agent 编排与 MCP 协议大厂面试真题拆解 | [`youngyangyang04/llm-master`](https://github.com/youngyangyang04/llm-master) |

## 5. 知识掌握清单
- [ ] **[L1]** 闭卷 5 分钟内手推 Online Softmax 单遍流式重标定公式，并解释为何必须用首个元素初始化以防 `0 * inf` NaN
- [ ] **[L1]** 闭卷 25 分钟内独立写出 GQA + KV Cache Forward，并现场通过全量 vs Chunked Prefill + Decode 数值一致性测试（误差 `< 1e-5`）
- [ ] **[L1]** 闭卷写出 `TokenBucketLimiter`（单调时钟 + 抗 NTP 回拨）与三态 `CircuitBreaker`，并注入时钟回拨用例验证
- [ ] **[L2]** 闭卷写出 Online Softmax / 分块注意力核心递推公式与 Triton/Python 实现，并口述越界 `other=-inf` 与 FP32 累加不变量
- [ ] **[L2]** 在 LeetGPU 或本地完成 Warp Shuffle 归约与 Shared Memory Tiled GEMM 算子练习，算清 Bank Conflict 与合并访存
- [ ] **[L2]** 闭卷 25 分钟内写出 `asyncio` 限并发+超时+退避重试+取消传播任务池，并能现场构造单测证明锁内无休眠、取消不吞异常
- [ ] **[L2]** 闭卷写出 $O(1)$ `LRUPrefixBlockCache` / Prefix Radix Tree 与支持 WAL Checkpoint 重放的极简状态机
- [ ] **[L2]** 简历所有项目条目完成量化改写（零空泛“熟悉/了解”），附上硬件/负载基线、消融数据及 GitHub / `kanzaler123.github.io` 链接
- [ ] **[L3]** 为融合项目写出完整的 **5 层深挖问答卡片**（选型、原理、归因、故障、10× 演进）并完成 1 份可核验的 `bench_manifest.json`
- [ ] **[L3]** 完成至少 **2 轮全真计时模拟面试**（AI Infra 专场 + Agent Infra 专场），录音转写并逐项补齐卡壳代码与速算推导

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node coding-resume-mock` 观察红灯（`TODO`），在 `labs/exercise.py` 闭卷完成高频四件套（`online_softmax_1d` / `online_softmax_2d`、`LRUPrefixBlockCache`、`TokenBucketLimiter`、`run_bounded_retries`）直到全绿，再用 `python scripts/run-labs.py --node coding-resume-mock --mode bugs` 复现 `exp` 溢出、锁内退避堵死与系统时钟回拨故障（参考实现见 `labs/solution.py`，可用 `--mode solution` 验证环境）。

### Kata 设计契约与高危边界速查表（`./labs/exercise.py`）

| 导出符号 | 核心契约与输入约束 | 必考边界用例（`test_correctness.py` 覆盖） |
| :--- | :--- | :--- |
| `online_softmax_1d(xs)` / `online_softmax_2d(matrix)` | 1-pass 流式 `(m, d)` 重标定 + 2nd-pass 输出概率；空序列抛 `ValueError` | `[10000.0, 10001.0, 9999.0]` 零上溢；全负数 `[-1e5, -1e5-1]` 零下溢；空输入抛 `ValueError` |
| `LRUPrefixBlockCache(capacity_blocks, block_size)` | `match_prefix(tokens)` 返回最长连续命中 Token 数并调 `move_to_end`；`put_prefix(tokens)` 溢出按 FIFO/LRU 淘汰并累计 `self.evictions` | 非整块尾数截断忽略；热点前缀被 `match_prefix` 访问后绝不能先于冷块被淘汰；参数 `<= 0` 抛 `ValueError` |
| `TokenBucketLimiter(rate_per_sec, capacity, clock)` | 支持注入单调时钟；`allow(cost=1.0)` 仅在 `now > _last_ts` 时回充且封顶 `capacity` | `cost < 0` 抛 `ValueError`；`clock()` 回拨时令牌不变且 `_last_ts` 不回退；令牌不足时不扣除残余令牌 |
| `run_bounded_retries(task_factories, max_concurrency, timeout_s, max_retries, base_backoff_s)` | `sem` 只包单次 `wait_for(factory(), timeout)`；重抛 `CancelledError`；退避在锁外；`gather` 保序 | 参数非法抛 `ValueError`；故障退避期间健康任务零阻塞抢先完成；外部 `cancel()` 立即穿透终止 |

### Lab 1：9 题双栈手撕代码闭卷计时通关
- **执行步骤**：在 `./labs/coding-drills/` 目录下，对 2.1 节列出的 5 道 AI Infra 题与 4 道 Agent Infra 并发题逐一开启 25 分钟倒计时闭卷敲完并编写 `pytest` 验证脚本；在 `./notes/drill-log.md` 记录每题耗时、首次卡点与二次重写耗时。
- **定量验收标准**：9 道题全部 **100% 通过单元测试**，二次复写单题耗时均压至 **≤ 20 分钟**，且能口头准确报出每题时间/空间复杂度。

### Lab 2：精修实习简历 + 2 轮全真模拟面试复盘
- **执行步骤**：按 2.2 节重写 1 页精炼实习简历（附 GitHub 融合项目链接 + `kanzaler123.github.io` 展示站链接）；分别进行 1 轮 **AI Infra 专场**（45 min：项目深挖 + 定量速算 + GQA/Triton 手撕）与 1 轮 **Agent Infra 专场**（45 min：项目深挖 + 沙箱/KV 系统设计 + `asyncio` 并发手撕），将逐题回答录音转写和改进项整理进 `./notes/mock-interviews.md`。
- **验收标准**：两轮模拟均能在 5 层连环追问下全程引用自己真实代码与实测数字作答，并将暴露出的薄弱点全部补齐对应笔记与代码测试。

### Stretch Challenges（冲刺 SSP / Staff 级拔高挑战）
1. **Challenge 1 · 手撕融合大题（GQA + RoPE + Online Softmax Tiled Attention）**：在 35 分钟内把 RoPE 增量 `past_len` 旋转、GQA `repeat_interleave` 与 2D 分块 Online Softmax 拼成单个不物化 $O(N^2)$ 矩阵的纯 PyTorch 模块，验证 `N=512` 下与 `F.scaled_dot_product_attention` 误差 `< 1e-5`。
2. **Challenge 2 · `LRUPrefixBlockCache` 升级为带引用计数锁定（`pin_ref`）的 Radix Tree**：支持进行中的并发请求 `pin` 住共享前缀节点禁止驱逐、请求结束 `unpin` 后按叶子 LRU 自动回收，并写出并发交替 `pin/unpin/evict` 压力测试。
3. **Challenge 3 · 45 分钟高压抗干扰全真模拟**：请同学或 AI 面试官在手撕中途动态变更需求（例如“第 15 分钟把单机 `TokenBucket` 改成多 Worker 共享 Redis Lua 原子限流”或“把 `run_bounded_retries` 加上 Full Jitter + 全局总超时预算”），训练在节奏被打乱时依然先对齐不变量再下笔的工程定力。

## 7. 过关自检题（含折叠参考要点）

1. **手写 `asyncio` 并发任务池时，为什么 `except Exception:` 前必须单独显式 `except asyncio.CancelledError: raise`？以及 `asyncio.Semaphore` 应该放在重试循环外还是循环内？**

<details><summary>参考思路与定量要点</summary>

- **严禁吞掉取消异常**：虽然 Python 3.8+ 中 `CancelledError` 继承自 `BaseException`，但若有人手滑写了裸 `except:` 或不恰当拦截，会导致外层超时/停机信号失效，协程沦为僵尸任务。显式重抛是生产级 `asyncio` 的铁律。
- **Semaphore 必须放在单次尝试内部（重试循环内）**：若把 `async with sem:` 包在 `sleep(backoff)` 外面，失败任务在指数退避休眠的几秒里会死占并发坑位，把所有健康请求全堵死！放进内部才能在退避期间释放坑位给其他任务。

</details>

2. **在手写增量解码 GQA + KV Cache 时，为什么在 Chunked Prefill（`seq_len > 1` 且 `past_kv is not None`）场景下，直接套用 `torch.triu(..., diagonal=1)` 的方阵因果掩码会悄悄算错？**

<details><summary>参考思路与定量要点</summary>

- 当 `past_len > 0` 且当前新 chunk 长度为 `seq_len > 1` 时，注意力分数矩阵形状是 `[seq_len, past_len + seq_len]`（矩形而非方阵！）。
- 第 $i$ 个新 Token 可以看到全部 `past_len` 个历史 Token 以及当前 chunk 内的 $0\dots i$ 个 Token，即只应屏蔽列索引 $> \text{past\_len} + i$ 的位置，因此上三角掩码的对角偏移必须是 `diagonal=past_len + 1`，而不是 `1`。这是面试手撕 KV Cache 最经典的隐藏扣分点。

</details>

3. **当面试官对你简历上“P95 TTFT 降低 68%”发出灵魂追问：“如果你不能改上层 Prompt，也不能换引擎，怎么进一步把尾延迟再降一半？”你如何回答？**

<details><summary>参考思路与定量要点</summary>

- 展示多维度系统工具箱而非单一手段：
  - ① **调度层**：启用 **Chunked Prefill** 避免长请求阻塞队列，并按 LPM（最长前缀匹配）聚类调度减少 KV 抖动；
  - ② **存储与路由层**：工具等待期启用 **LMCache Host DRAM 异步卸载** 避免显存不足被迫驱逐重算，多实例侧引入 **Prefix-Aware + Bounded-Load 路由** 消热点；
  - ③ **精度与计算层**：开启 **FP8 KV Cache / FP8 GEMM** 翻倍有效显存容量与 Prefill 算力；超长高并发场景进一步拆分为 **PD 分离** 架构消除 Prefill 与 Decode 互相干扰。

</details>

4. **反问环节（面试最后 5 分钟），怎么问出既展现你 AI Infra × Agent Infra 专业度又能获取真实团队含金量信息的问题？**

<details><summary>参考思路与定量要点</summary>

- 避开泛泛的“团队做什么业务”，改问具体架构瓶颈与工程现实：
  - ① “团队目前线上多轮 Agent 负载里，推理侧（Prefix Cache/KV 分层/受限解码）和执行侧（沙箱隔离/长尾容错）哪一环目前是最痛的瓶颈？”
  - ② “如果我作为实习生加入，前 2~3 个月大概会切入哪一块可量化的系统指标（例如 TTFT、沙箱启动、或 Agentic RL Rollout 吞吐）？”
  - ③ “团队内部怎么平衡推理/后训练优化带来的速度收益与多轮任务准确率回归门禁？”

</details>

5. **【L2 · 数值与算法边界】手撕 Online Softmax 与 Top-p（Nucleus）采样时，分别有哪一个看似无害的边界写法会在线上制造静默 `NaN` 或截断灾难？**

<details><summary>参考思路与定量要点</summary>

- **Online Softmax 的 `0 * inf` 与越界哨兵陷阱**：
  - ① 如果初始化 `m = -inf, d = 0.0`，在第一个元素为 `-inf`（全被 Mask 的行）时会算出 `(-inf) - (-inf) = NaN`；并且若首元素正常进入 `d * exp(-inf - x)` 在某些语言/硬件里要注意跳过或直接用首元素初始化 `m = xs[0], d = 1.0`；
  - ② Triton 分块加载时对越界列 `cols >= N` 必须设 `other=-float("inf")`，绝不能设 `0.0`（否则全负行最大值被拉到 `0.0`，导致概率严重扭曲）。
- **Top-p 采样的掩码右移 1 位铁律**：
  - 降序排序后算 `cumsum`，如果直接写 `remove_mask = cumsum > p`，当第 1 个 Token 概率 `0.95 > p=0.90` 时，**连概率最高的第 1 个 Token 都会被屏蔽掉**，全行 `-inf` 后 Softmax 直接输出全 `NaN`！
  - 正确写法必须右移一位：`remove_mask[..., 1:] = cumsum[..., :-1] > p; remove_mask[..., 0] = False`，确保跨过阈值 $p$ 的边界 Token 以及 Top-1 永远保留。

</details>

6. **【L2/L3 · 生产代码排障审计】下面这段候选人在面试中手写的 `PrefixCache + Limiter` 工具网关有 4 处隐藏生产 Bug，请 2 分钟内全部揪出并给出修复方案：**

```python
class LeakyGateway:
    def __init__(self, cap_blocks: int, rps: float):
        self.cache = OrderedDict()
        self.cap = cap_blocks
        self.tokens, self.rps, self.last = rps, rps, time.time()

    def allow(self):
        now = time.time()
        self.tokens = min(self.rps, self.tokens + (now - self.last) * self.rps)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False

    def match(self, blocks: list[tuple[int, ...]]) -> int:
        hits = 0
        for b in blocks:
            if b in self.cache:
                hits += 1
            else:
                break
        return hits

    async def call_many(self, fns):
        sem = asyncio.Semaphore(4)
        async def run(fn):
            async with sem:
                for i in range(3):
                    try:
                        return await fn()
                    except BaseException:
                        await asyncio.sleep(0.1 * (2 ** i))
        return await asyncio.gather(*(run(f) for f in fns))
```

<details><summary>参考思路与 4 处 Bug 逐一拆解</summary>

1. **Bug 1（NTP 时钟回拨扣成负令牌）**：`allow()` 使用墙钟 `time.time()` 且未判断 `now > self.last`。NTP 回拨会使 `now - self.last < 0`，把 `self.tokens` 扣成负数导致服务长时间拒流。**修复**：改用 `time.monotonic()`（支持注入）并只在 `now > self.last` 时回充。
2. **Bug 2（LRU 命中未更新 Recency）**：`match()` 命中缓存块后未调用 `self.cache.move_to_end(b)`，退化成 FIFO 队列，高频 System Prompt 会被最早淘汰。**修复**：每次命中立即 `self.cache.move_to_end(b)`。
3. **Bug 3（`Semaphore` 包住重试退避休眠导致并发饿死）**：`async with sem:` 放在 `for i in range(3):` 外层，失败任务在 `sleep(0.1/0.2/0.4s)` 期间死占全部 4 个并发槽位，阻塞所有健康任务，且缺少单次 `asyncio.wait_for` 超时。**修复**：将 `async with sem:` 移入 `for` 循环内部仅包裹 `await asyncio.wait_for(fn(), timeout=...)`。
4. **Bug 4（`except BaseException:` 吞掉 `CancelledError` 且重试耗尽静默返回 `None`）**：拦截 `BaseException` 会吞掉任务取消与 `KeyboardInterrupt`，且第 3 次失败后未重抛原异常而是跳出循环返回 `None`。**修复**：显式 `except asyncio.CancelledError: raise`，捕获 `except Exception:` 并在 `i == 2` 时 `raise`。

</details>

7. **【L3 · Staff 级 3 轮连环压测追问】假如你作为 AI Infra × Agent Infra 实习/全职候选人，刚刚 20 分钟零 Bug 手撕完 GQA+KV Cache 与 `asyncio` 并发池，面试官顺势发起 3 轮连环深度追问——请一次性给出系统级高分应答：**
   - **Turn 1**：你刚写的 `LRUPrefixBlockCache` 是单进程 `OrderedDict`，如果现在扩展到 8 张 H100（每卡 80 GB）组成推理集群服务 500 并发多轮 Coding Agent，你的单机哈希表会怎样失效？如何重新设计跨实例前缀路由与多层 KV 存储？
   - **Turn 2**：假设你在路由层引入了 Prefix-Aware 路由把同一会话粘性打到同一张卡，结果大促/压测期间 200 个用户同时使用同一个超长代码库前缀，导致 1 号卡队列打爆（P99 TTFT 飙到 5s）、其余 7 张卡空转 80%，怎么破？
   - **Turn 3**：为了压低单卡 Decode 成本，产品要求把这套服务的 P95 TPOT 死卡在 `25 ms` 以内，同时允许最高 `32K` 长上下文突刺到达；你会如何把 `Chunked Prefill`、量化（FP8/W4A16）、PD 分离与 Agent 侧 `ContextCompiler` 联动成一个闭环治理方案？

<details><summary>参考思路与 Staff 级三轮连环应答框架</summary>

- **Turn 1 应答（分布式前缀视图 + 分层 KV 卸载）**：
  - 单机 `OrderedDict` 无法跨节点共享，若网关用普通 Round-Robin 负载均衡，同一会话第 1 轮在卡 0、第 2 轮打到卡 3，缓存命中率会从 ~90% 暴跌到 $1/8 = 12.5\%$！
  - **两层解法**：① 控制面在路由网关维护近似全局 Radix/Block 索引（或依赖周期性节点 KV 块事件同步，如 vLLM Router / SGLang Router / `llm-d` EPP），按最长前缀匹配亲和分发；② 数据面引入 **LMCache / Mooncake**，在 Agent 等待沙箱工具执行的 5–30 秒空窗期把热 KV 从 HBM 异步卸载到 Host DRAM 甚至跨机 RDMA KV 池，防止显存驱逐后重算。
- **Turn 2 应答（Bounded-Load Prefix-Aware 路由 + 热点前缀多副本复制）**：
  - 纯 Prefix-Aware 路由在公共超长前缀（如热门代码库或统一 System Prompt）上必然引发“羊群热点效应”。
  - **量化防雪崩机制**：① 路由打分函数采用综合代价 $\text{Score}(n) = \alpha \cdot \text{EstPrefillMs}(n, \text{miss\_tokens}) + \beta \cdot \text{QueueWaitMs}(n)$，并设硬负载上界（例如当最亲和节点的 `running + waiting` 负载超过集群均值 $1.25\times$ 或排队超阈值时强制溢出到次优空闲节点）；② 对高频公共热点前缀允许在 2–4 个节点同时缓存副本（Prefix Replication），既保留高命中又把并发打散。
- **Turn 3 应答（跨层协同硬保 `P95 TPOT <= 25 ms`）**：
  - **Agent 上层源头减负**：`ContextCompiler` 强制 `>4KB` 工具日志外置句柄、静态前缀零漂移、滞回压缩，把有效上下文峰值先砍掉 60%–70%；
  - **单卡调度防抖**：开启 **Chunked Prefill**（如 `max_num_batched_tokens = 2048`），把 32K 突发长 Prompt 切成 16 块与 Decode 步合批，彻底消除 400 ms+ 的 Prefill 抢占毛刺；
  - **精度与硬件算力翻倍**：模型权重与 KV Cache 启用 **FP8（H100 原生 Tensor Core 翻倍算力 + KV 显存减半）**，使每步 Decode 读取字节减半、单卡有效并发翻倍；
  - **高负载彻底解耦**：当 32K Prefill 流量占比超过集群预算阈值、Chunked Prefill 仍无法守住 `P95 TPOT <= 25 ms` 时，通过 <strong>PD 分离（Prefill-Decode Disaggregation + NIXL/RDMA KV 传输）</strong>把长 Prefill 物理隔离到独立 P 节点池，按实时输入/输出比动态调整 `P:D` 卡数配比，构建端到端 SLO 闭环。

</details>
