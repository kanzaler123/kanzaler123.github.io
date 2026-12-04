---
id: context-compiler
title: 上下文编译与预算治理
titleEn: Context Window Compiler
stage: 协议上下文层
stageEn: Protocol & Context
stageOrder: 2
order: 1
prereqs: [agent-loop-fsm]
crossPrereqs: []
status: todo
deliverable: 实现可控 Token 预算的 ContextCompiler，支持大输出外置句柄、摘要压缩并保前缀稳定
---

# 上下文编译与预算治理

> **核心定位**：Context Window 不是廉价无限的硬盘，而是 Agent 最昂贵、最稀缺且受注意力预算与 KV Cache 哈希双重约束的<strong>「L1 工作内存」</strong>。多轮工具调用极易诱发上下文平方级膨胀、注意力退化（Context Rot / Lost-in-the-Middle）与 Prefix KV Cache 雪崩。将原始事件日志与每次发往 LLM 的 `messages[]` 彻底解耦为<strong>「不可变存储层 vs 纯函数编译视图层」</strong>，并用编译器思维精确治理 Token 预算、大输出外置句柄与前缀不变量，是把 Agent 成本压低 5–10 倍、TTFT 压低 3–8 倍且显著提升长程任务通过率的核心工程。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 0.1 一句话本质与生活类比

- **一句话大白话本质**：大模型的上下文窗口就像一张很贵的小书桌，不能把 3000 行日志和每轮废话全堆上去，而是要像整理桌面一样“固定手册放最左、大厚资料存抽屉留编号、易变便签放最右”。
- **生活类比**：你去窗口办业务，如果每次补交 1 页材料都要把前面 20 页封面重写一遍（比如首页印了每秒变化的钟表时间），审核员就得从第 1 页重新逐字审一遍（缓存全失效）；如果前面 20 页纹丝不动、只把新便签贴在最后，审核员扫一眼最后 1 页就能秒过！

### 0.2 极简可跑玩具（16 行体验“大日志外置句柄 + 静态前缀不失效”）

```python
import hashlib

artifacts = {}
def externalize(text: str, limit: int = 40) -> str:
    if len(text) <= limit:
        return text
    h = "art_" + hashlib.sha256(text.encode()).hexdigest()[:8]
    artifacts[h] = text
    return f"[已外置 {h}, 共{len(text)}字, 预览='{text[:20]}...']"

sys_rule = "你是严谨的排障助手（绝不放动态时间戳）"
h1 = hashlib.sha256(sys_rule.encode()).hexdigest()[:10]
big_log = "ERROR: OOM at line 180\n" * 50
compact = externalize(big_log)
h2 = hashlib.sha256(sys_rule.encode()).hexdigest()[:10]
print(f"前缀稳定={h1 == h2}, 压缩后={compact}, 可找回原长={len(artifacts[list(artifacts)[0]])}")
```

### 0.3 进入本节前记住这 3 个词

1. **存储与视图分离**：完整历史只追加存盘，每次发给模型的是按预算现算的裁剪投影，绝不原地删改原始记录。
2. **前缀缓存稳定（Prefix Stability）**：把不变的系统规则放最前、动态时间或检索片段放最后，推理引擎就能直接复用 80%+ 历史算力。
3. **大输出外置句柄（Artifact Handle）**：超长日志先落盘只留“编号 + 预览”，需要看哪几行再让模型按编号切片来翻。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1：「现在模型窗口都标称 200K–1M 了，把日志和历史全塞进去反正装得下，没必要折腾编译与外置」** | **“能装下” $\neq$ “注意力能看清” $\neq$ “付得起账单”**。受 Transformer $O(L^2)$ 注意力竞争与长程位置衰减影响，模型在 60K–100K 噪音上下文中会发生显著的 **Context Rot** 与 **Lost-in-the-Middle**；同时每轮无裁剪追加会让 $T$ 轮总输入量呈平方级 $O(T^2)$ 增长。 | 准确率随轨迹拉长断崖式下滑（模型反复修改已修好的代码、忘记开头约束），单次编码任务账单动辄飙升至数美元且 TTFT 跌破 10 秒。 |
| **误区 2：「每轮用滑动窗口从历史头部 `pop(0)` 弹掉最旧 1 条消息，窗口永远不爆，既省 Token 又省钱」** | **逐轮前移头部是 Prefix KV Cache 杀手**。只要历史消息索引整体左移 1 位，紧跟在 System Prompt 之后的全部对话前缀在推理引擎里就会 100% 哈希失配，每轮都被迫重算完整 Prefill。实测往往出现“总 Token 更少，但未缓存 Prefill Token 和 API 费用反而更高”的倒挂。 | 失去 80%–90% 的 Cached Input 折扣，同时过早丢弃第 1 轮的用户硬约束和早期报错线索，引发反复试错死循环。 |
| **误区 3：「只要在请求里开了 Prompt Caching，成本就自动打 1 折，代码怎么拼 Prompt 无所谓」** | **Prefix Cache 严格从第 0 个 Token 逐块向后匹配**。如果在 System Prompt 顶部放入秒级时间戳、UUID、随机工具顺序，或在 3 轮后回头修改第 1 轮工具输出，缓存读取命中率会瞬间归零。更糟的是，在采用 `1.25×` Cache Write 计费的云端 API 上，每轮未命中还要白缴 25% 缓存写入溢价！ | 开启缓存后账单不仅没降，反而比关掉缓存**贵出 23%**，且本地 GPU 集群 Prefill 队列被打满引发全线超时。 |

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

把所有对话与工具返回值无脑 `messages.append(...)` 塞进模型，从系统复杂度与经济学第一性原理出发，在线上极快就会撞上四堵硬墙：

1. **多轮对话的 $O(T^2)$ Prefill 平方账单爆炸**：假设静态前缀（System + Tools）为 $S$ tokens，每轮平均新增历史 $\Delta$ tokens（助手推理 + 工具输出）。由于无状态 LLM API 每轮都必须重新发送完整历史，一个 $T$ 轮 Agent 轨迹的累计输入 Token 总量为等差数列求和：

   $$
   N_{\text{total}}(T) = \sum_{t=1}^{T} \big(S + (t - 1)\Delta\big) = T S + \frac{T(T - 1)}{2}\Delta
   $$

   若不加外置治理，某轮 `grep` 或 `pytest` 吐出 $\Delta_3 = 18,000$ tokens，这 18,000 tokens 不仅在第 4 轮计费一次，还会在第 4、5、6……直到第 20 轮被**重复发送 17 次**（白烧 $17 \times 18,000 = 306,000$ 输入 Token！），单次大输出瞬间撑爆 32K 工作窗口触发 HTTP 400 `context_length_exceeded`。
2. **注意力预算耗尽与上下文腐烂（Context Rot）**：Transformer 自回归注意力需要在当前 Query 与全部 $L$ 个历史 Key 之间做 Softmax 归一化竞争（$\sum_{j=1}^L \alpha_{i,j} = 1$）。随着无关日志与陈旧试错堆积，有效信号（用户硬约束、关键报错行）分到的注意力权重被急剧稀释，加上 RoPE 长程衰减与训练语料分布偏斜，造成经典的 **Lost-in-the-Middle** U 形召回退化——模型只记得最开头和最末尾，中段关键约束“视而不见”。
3. **无意击穿 Prefix KV Cache 引发成本与延迟雪崩**：现代云端 API（OpenAI Cached Input 50%–90% 折扣、Anthropic Prompt Caching 90% 折扣）与自托管推理引擎（vLLM Automatic Prefix Caching / SGLang RadixAttention）高度依赖相邻两轮的<strong>最长公共前缀（LCP）</strong>跳过重复 Prefill。只要在索引 `0` 附近塞入 `Current time: 14:23:05` 或动态 `trace_id`，第 0 个 KV Block 哈希立刻失配，级联击穿后续全部数万 Token 的 KV 复用，导致 TTFT 飙升 5–10 倍、推理吞吐暴跌。
4. **原地删改历史导致调试与评估灾难**：许多初级框架直接在内存里执行 `messages.pop(1)` 或原地覆盖旧轮次的长输出 `messages[3]["content"] = "...truncated..."`。一旦线上任务跑偏，工程师永远无法还原第 4 步模型当时真实看到的上下文快照，也无法基于同一份原始轨迹做离线回放（Trajectory Replay）与不同压缩策略的 A/B 评估。

核心系统解法是引入确定性的 `ContextCompiler`，将不可变事件流编译为严格受预算约束、前缀高度稳定、大负载外置可按需精读的消息视图：

```mermaid
flowchart LR
    Log["Append-Only Event Store (Immutable Source of Truth)"] --> Ext["Artifact Externalizer (>4KB Spill to .artifacts/)"]
    Ext --> Comp["ContextCompiler (Budget + Hysteresis Compaction)"]
    Static["Static Prefix (System Prompt + Sorted Tool Schemas)"] --> Comp
    Mem["Retrieved Memory & Dynamic Metadata (Tail Injection)"] --> Comp
    Comp --> View["Compiled messages[] (Append-Only Prefix Layout)"]
    View --> Cache["LLM Engine Prefix KV Cache (vLLM APC / SGLang Radix / Cloud)"]
    Ext -.->|"grep_artifact / read_slice"| View
```

---

## 2. 核心原理深挖

### 2.1 状态存储层 vs 上下文视图层分离（Event Sourcing 投影模型）

生产级 Agent 架构必须贯彻与数据库内核（WAL 日志 vs 物化视图）完全同构的分层原则：

- **Event Store（真理层，严格 Append-Only）**：以不可变事件流持久化记录每一次用户输入、模型原始思考与 `tool_calls`、完整未截断工具原始输出（或其落盘内容寻址哈希）、校验报错、人工审批与 Compaction Checkpoint 事件。**永远不删除、不原地覆写历史事件。**
- **Context View（编译投影层，纯函数 `compile(events, budget, policy)`）**：每次 Agent 状态机进入 `COMPILING` 阶段准备调用 LLM 时，由 `ContextCompiler` 根据当前预算策略、已落盘的 Checkpoint 摘要指针与外置句柄规则，纯函数式地投影出本次发往 API 的 `messages[]`。
- **三大系统红利**：
  1. **确定性排障与根因归因**：能清晰区分“模型推理失败”与“编译器截掉了关键报错行”；
  2. **离线重放与策略压测**：同一份线上 Event Store 轨迹可以零副作用地喂给 5 套不同压缩阈值（85%→40% vs 75%→30%）或不同摘要模型做离线 A/B 评测（衔接 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/)）；
  3. **天然保护 Prefix Cache**：因为旧事件只追加不修改，只要没有跨越 Compaction 水位，第 $t$ 轮编译出的消息列表永远严格是第 $t-1$ 轮消息列表的**超前缀（Strict Prefix Extension）**（除最末尾的动态 Footer 外）。

---

### 2.2 精确 Token 预算分区与装箱数学模型

上下文编译本质上是一个**带优先级约束与前缀不可变约束的一维在线装箱问题（Prefix-Preserving Online Bin Packing）**。设模型硬上下文窗口为 $W_{\max}$，为本轮回复与隐藏思考（Reasoning / Tool Call JSON）硬预留的输出预算为 $B_{\text{out}}$（如 4,096–8,192 tokens），为消息封装角色标记与 Tokenizer 细微漂移保留的安全余量为 $B_{\text{safety}}$（通常 256–512 tokens），则单轮输入 Token 的绝对硬上界为：

$$
B_{\text{usable}} = W_{\max} - B_{\text{out}} - B_{\text{safety}}
$$

扣除固定与半固定槽位（系统提示词 $T_{\text{sys}}$、按名排序的工具定义 $T_{\text{tools}}$、结构化工作摘要 $T_{\text{summary}}$、本轮尾注入检索与实时元信息 $T_{\text{dynamic}}$）后，分配给追加式交互轨迹与工具观测的弹性工作区预算为：

$$
B_{\text{work}} = B_{\text{usable}} - \left(T_{\text{sys}} + T_{\text{tools}} + T_{\text{summary}} + T_{\text{dynamic}}\right)
$$

#### 精确 Token 计量的两个一线工程陷阱

1. **绝不能在生产用 `len(text) // 4` 替代真实 Tokenizer**：英文散文大约 1 token $\approx 3.8\text{–}4.2$ 字符，但**中文常见汉字约 1–2 字符即占 1–2 个 BPE Token，密集 JSON/堆栈日志因标点与缩进往往 2.2–2.8 字符就占 1 Token**。用 `len // 4` 估算中文日志或压缩 JSON 时，实际 Token 数可能高达估算值的 **2.2×–3.0×**，直接撞穿 $W_{\max}$ 报 HTTP 400（底层原理见 [bpe-tokenizer](/notes/00b-llm-from-scratch/bpe-tokenizer/)）。生产环境必须调用模型对应的精确 Tokenizer（`tiktoken`、`AutoTokenizer` 或 Provider 官方 `count_tokens` 端点）计量，且保留 $B_{\text{safety}}$。
2. **计入 Chat Template 封装开销（Message Framing Overhead）**：每条消息除了 `content` 文本，在模型侧还会被拼上角色边界特殊 Token（如 `<|im_start|>assistant\n...<|im_end|>\n`），每条消息额外消耗约 **4–7 tokens**，每个 `tool_call` 的结构包装再额外消耗约 **12–20 tokens**。在 40 轮多工具轨迹中，仅封装头就占 500–900 tokens，漏算极易在临界水位踩雷。

| 上下文分区（由前向后严格排布） | 典型预算占比 | 变更频率 | Prefix KV Cache 策略 | 溢出与治理原则 |
| :--- | :---: | :---: | :--- | :--- |
| **Zone 1：System Prompt** | 5%–10% | 跨会话固定 | **绝对静态置顶**，长驻热缓存 | 严禁塞入时间戳、UUID、用户名等动态变量 |
| **Zone 2：Tool Schemas** | 5%–15% | 极低（按名排序） | 紧跟 System，**严禁动态增删重排** | 工具超 30 个改路由或解码期掩码，不改前缀文本 |
| **Zone 3：Working Summary / Memory Anchors** | 5%–10% | 低（仅跨高水位更新） | 置于静态区之后、热历史之前 | 强 Schema 锚点覆写，绝不丢失约束/路径/报错 |
| **Zone 4：Working History（Append-Only）** | 45%–60% | 每轮尾追加 | **只追加不回改**，享 85%–95% 复用 | 越 85% 高水位时一次性批压缩至 ~40% 低水位 |
| **Zone 5：Tool Outputs（Handle-Offloaded）** | 包含于 Zone 4 | 首次入库即定型 | **首次进入即外置**，严禁事后回改 | 超 4KB 自动落盘 `.artifacts/`，留头尾+句柄 |
| **Zone 6：Dynamic Footer（RAG / 时间 / TODO）** | 5%–10% | 每轮变化 | **必须压在最尾部**，零污染前缀 | 按分数截断 Top-$K$，独立预算硬封顶 |
| **Zone 7：Output Reserve（`max_tokens`）** | 10%–15% | 固定预留 | 不计入输入，硬扣除 | 绝不挪用，防止工具 JSON 触发 `length` 截断 |

---

### 2.3 Append-Only 静态前缀不变量与 Causal KV Prefix Cache 经济学

#### 1. 底层硬件机理：Causal Attention 链式块哈希

在 Decoder-Only Transformer 中，因果注意力掩码（Causal Mask）决定了位置 $i$ 的 Key 与 Value 向量 $K_i, V_i$ 是前缀序列 $x_0, x_1, \dots, x_i$ 的确定性函数。只要前 $L$ 个 Token ID 完全一致，推理引擎（vLLM PagedAttention APC / SGLang RadixAttention / 云端 Prompt Caching）就无需重新计算这 $L$ 个位置的矩阵乘（GEMM），而是直接从显存或二级内存（CPU DRAM / NVMe）复用已算好的 KV Tensor。

在 vLLM Automatic Prefix Caching 中，物理显存按固定块大小 $B = 16$ tokens 切分为 KV Block，每个块的内容寻址键采用**链式前缀哈希（Chained Prefix Hash）**：

$$
h_0 = \text{Hash}\big(\text{tokens}[0 : B]\big), \qquad h_m = \text{Hash}\big(h_{m-1},\; \text{tokens}[mB : (m+1)B]\big)
$$

SGLang 的 **RadixAttention** 则将所有历史请求的 Token 序列组织成一棵前缀基数树（Radix Tree），树上每条边携带一段共享 Token 序列及其对应的 KV 物理页指针，配合 LRU 叶子优先驱逐策略实现跨请求、跨多轮对话的自动前缀复用。

设相邻两轮发往模型的输入 Token 序列分别为 $P_{t-1}$ 与 $P_t$，其最长公共前缀（Longest Common Prefix）长度为 $\text{LCP}(P_{t-1}, P_t)$，则第 $t$ 轮经过块对齐后的**实际 Prefix Cache 命中率**为：

$$
\rho_t = \frac{\lfloor \text{LCP}(P_{t-1}, P_t) / B \rfloor \cdot B}{|P_t|}
$$

**雪崩效应推论**：由链式哈希公式 $h_m = \text{Hash}(h_{m-1}, \dots)$ 立即可知——只要第 $k$ 个 Block 哪怕只改动了 **1 个标点或 1 位秒数**，$h_k$ 就会改变，并像多米诺骨牌一样级联导致 $h_{k+1}, h_{k+2}, \dots, h_M$ **全部失效**！如果改动发生在 $k = 0$（System Prompt 开头），整段 20,000 Token 的缓存命中率直接从 95% 跌至 **0%**。

#### 2. 前缀失效的精确经济学公式（含 `1.25×` Cache Write 暗坑）

设基础未缓存输入单价为 $p_{\text{in}}$，缓存读单价为 $p_{\text{read}} = \alpha \cdot p_{\text{in}}$（主流云端 $\alpha = 0.10$ 即 1 折，部分平台 $\alpha = 0.50$），缓存写单价为 $p_{\text{write}} = \beta \cdot p_{\text{in}}$（OpenAI 无写溢价 $\beta = 1.0$，Anthropic 5 分钟缓存写溢价 $\beta = 1.25$）。

在一个 $T$ 轮的严格 Append-Only 轨迹中，记第 $t$ 轮输入总长度为 $L_t = S + \sum_{k=1}^{t-1} \delta_k$（其中静态前缀 $S$ 跨会话预热命中缓存），每轮新追加的增量 Token 为 $\delta_t$，则 $T$ 轮总输入账单对比为：

- **反模式（前缀每轮击穿，缓存命中率 0%）**：

  $$
  C_{\text{naive}} = \beta_{\text{eff}} \cdot p_{\text{in}} \sum_{t=1}^{T} L_t \approx \beta_{\text{eff}} \cdot p_{\text{in}} \left(T S + \frac{T(T-1)}{2}\bar{\delta}\right)
  $$

  注意：如果团队开启了 Anthropic `cache_control` 却未修复头部时间戳 Bug，则 $\beta_{\text{eff}} = 1.25$，每轮都在花 `1.25×` 写入一个下一轮永远读不到的废缓存，账单反而比不开缓存**贵 25%**！
- **规范编译（Append-Only 静态前缀，缓存命中率 $\bar{\rho} \approx 90\%+$）**：
  每一段增量 $\delta_k$ 仅在首次出现时按 $p_{\text{write}}$ 付一次费，随后所有轮次均按 $p_{\text{read}} = 0.1 p_{\text{in}}$ 读缓存：

  $$
  C_{\text{opt}} \approx \underbrace{p_{\text{write}} \sum_{t=1}^{T} \delta_t}_{\text{线性 } O(T)\text{ 增量写}} + \underbrace{0.1 \cdot p_{\text{in}} \sum_{t=1}^{T} L_{t-1}}_{\text{平方项打 1 折}}
  $$

当 $T = 10\text{–}30$ 轮时，结合大输出外置句柄将单轮异常 $\delta_3$ 从 18,000 压降至 320，两项叠加即可稳定产生 **7×–15× 的端到端输入成本下降**，且本地自部署 GPU 的 Prefill 计算量（FLOPs）同样下降 85%–94%！

#### 3. 守住 Prefix Cache 的四条编译铁律（The Four Iron Laws）

1. **铁律一：静前动后（Static-Head, Volatile-Tail）**：System Prompt 与工具定义绝对禁止包含秒级时间、随机 `request_id`、实时天气/余额、动态 RAG 片段。确需告知模型的当前时间或检索上下文，统一打包为尾部的 `[DYNAMIC_FOOTER]`；如果日期必须进系统指令，粒度粗化到 `YYYY-MM-DD`（每天仅失效 1 次）。
2. **铁律二：确定性规范序列化（Canonical Serialization）**：Tool Schema 列表按 `name` 字典序固定排序，JSON 序列化统一开启 `sort_keys=True` 与固定分隔符，杜绝 Python `set` 迭代顺序、动态插件加载顺序或多线程注册竞态导致两轮间键序抖动。
3. **铁律三：滞回批量压缩而非逐轮滑窗（Hysteresis Batch Compaction）**：绝不在每轮都从头部弹掉 1 条旧消息！允许历史纯 Append-Only 单调增长直到逼近**高水位** $H = 0.85 \cdot B_{\text{usable}}$，此时才一次性将较早轮次压缩为结构化摘要，使总占用回落至**低水位** $L \approx 0.40 \cdot B_{\text{usable}}$。这样在两次压缩之间的连续 6–12 轮内，前缀缓存始终维持在 85%–95% 高命中区间（类似操作系统页回收与 GC 的滞回设计）。
4. **铁律四：首次入库即定型，严禁回改旧消息（Never Mutate Committed Turns）**：大工具输出的截断或外置句柄替换，**必须在工具返回首次写入上下文视图的那一刻一次性完成**；严禁在第 1 轮把 15K 日志放进历史，等到第 4 轮超预算了再回头把第 1 轮那条消息删掉或改短——回改第 1 轮会立即炸毁第 2、3、4 轮的全部已缓存前缀！

---

### 2.4 大输出外置句柄、渐进式结构化压缩与 Lost-in-the-Middle 退化机理

#### 1. 观测外置句柄模式（Observation Externalization / Handle-Offloading）

在编码、数据查询与运维 Agent 中，单次 `pytest`、`grep`、`kubectl logs` 或 `SELECT` 动辄吐出 500–5,000 行（10KB–200KB）。粗暴截断（`text[:4000]`）会扔掉藏在尾部或中段的真实报错堆栈，而直接全塞进窗口又会触发 OOM 与平方计费。生产级 Harness 的标准解法是**内容寻址外置句柄 + 双模精读工具**：

- **落盘与内容寻址**：工具返回字节数超过阈值（如 `> 4096 bytes` 或 `> 120 lines`）时，中间件按内容 SHA-256 哈希写入 `.artifacts/<run_id>/art_<call_id>_<hash10>.log`。使用内容哈希既保证幂等去重，又使同一输出跨次重放句柄完全确定。
- **紧凑结构化预览**：注入上下文的仅是一段 ~250–350 tokens 的高信息密度卡片——包含 `handle`、总字节数、总行数、**前 $N$ 行（Head，保留文件头/命令表头）+ 后 $M$ 行（Tail，保留 Python Traceback 结尾与汇总失败数）**，并提示可用精读工具。
- **双模按需精读（$O(1)$ 定位）**：只给 `read_artifact_slice(handle, start_line, end_line)` 是不够的（面对 5000 行日志线性翻页需要 50 轮），必须配套提供 **`grep_artifact(handle, pattern, context_lines=3)`**——模型先一轮正则定位到精确行号（如 `L1842`），再按需切片精读上下 20 行，将探索复杂度从 $O(L)$ 压缩至 $O(1)$。
- **路径穿越安全沙箱**：所有切片与检索工具必须强制校验 `target = (artifact_dir / handle).resolve(); assert target.is_relative_to(artifact_dir)`，硬拦截模型幻觉或 Prompt Injection 诱导的 `../../.env` 越权读文件攻击。
- **边界安全截断（UTF-8 & JSON Boundary Guard）**：即便在必须内联截断小片段时，也绝不能对裸字节做 `raw_bytes[:4000].decode("utf-8")`（会切碎多字节汉字报错），也不能把结构化 JSON 从中间拦腰斩断塞进模型（半截 JSON 引号未闭合极易诱导后续生成乱码）；必须优先按**完整行边界**截断，对超大 JSON 优先按数组元素条数截断并包装为合法 JSON 摘要对象 `{"truncated": true, "total_items": 842, "sample_head": [...], "artifact_handle": "..."}`。

#### 2. 渐进式摘要压缩（Progressive Compaction）与高熵锚点保护

当长程轨迹（如 30–80 轮复杂重构任务）即使做了大输出外置也终于逼近 85% 高水位时，需要按代价从低到高执行三级降载：

1. **一级轻载：陈旧工具体清理（Tool Result Clearing / Observation Masking）**：最便宜且零 LLM 调用开销的手段——在跨越滞回批处理边界时，将早已消化完毕的早期大型工具输出替换为极简占位符 `[Cleared: read_file('auth.py') 240 lines; re-read if needed]`，同时保留工具调用名、参数与模型当时的推理结论。OpenHands 与 Anthropic 的实践均表明，仅清理旧工具观测体就能释放 40%–65% 空间且几乎不掉准确率。
2. **二级重载：强 Schema 结构化摘要（Structured Anchor Compaction）**：调用摘要模型把被压缩区间浓缩为 600–1,000 tokens 的结构化 JSON/Markdown 检查点，**强约束保留四类绝不可丢的高熵锚点（High-Entropy Anchors）**：
   - `user_hard_constraints`：用户最初的不可妥协边界（如“严禁改公开函数签名”“仅允许使用 Python 标准库”）；
   - `verified_locations`：已确认的精确文件路径、符号名、精确行号与外置 Artifact 句柄；
   - `exact_errors_and_failed_attempts`：**精确报错码、堆栈根因与已证伪的失败方案**（最关键！丢失负样本会让压缩后的 Agent 立刻把已经失败过的补丁再写一遍）；
   - `completed_milestones_and_next_step`：已通过的测试清单与下一步原子计划。
3. **三级隔离：上下文重置（Context Reset）与子代理分治（Sub-Agent Isolation）**：当任务跨越天然阶段边界（如“阶段 1：定位根因”完成，进入“阶段 2：编写修复与回归测试”），把高熵锚点写入工作区外部文件（如 `PROGRESS.md` / `todo.md`）后彻底开启干净新窗口，或将 20 次文件搜索封装进独立窗口的 Sub-Agent 仅回吐 500 Token 蒸馏报告，可彻底根除累积 Context Rot。

#### 3. Lost-in-the-Middle 注意力退化与版面排布启示

Liu et al. (TACL 2024) 在 *Lost in the Middle* 中实证揭示了长上下文 LLM 的经典 **U 形召回曲线（U-Shaped Recall Curve）**：当关键信息位于 Prompt 最前端（Primacy Effect，且受益于 Attention Sink 机制）或最末端（Recency Effect，离当前生成 Token 相对位置距离最小、RoPE 衰减最弱）时，模型准确率可达 75%–92%；一旦相同信息被埋在长上下文中段（30%–70% 位置），准确率会骤跌 **20–35 个百分点**，甚至低于完全不给参考文档的闭卷基线！

这一硬件与注意力物理定律直接导出了现代 Agent 上下文排布的黄金对称结构：**静态规则与核心约束钉死在最前端（保 Prefix Cache + Primacy 注意力）**，而**当前执行进度、待办 `todo.md` 复述与最新动态检索结果钉死在最末端（零破坏 Prefix Cache + 激活 Recency 注意力）**——这正是 Manus 与 Claude Code 在超长任务中不跑偏的共同底层密码。

---

### 2.5 全过程手算 / 逐帧推演（Worked Numerical Walkthrough）

下面我们完整手算一个真实的 **10 轮 Coding Agent** 任务，逐轮对比两种工程实现方案的 Token 占用、OOM 崩溃点、Prefix Cache 命中率与最终美元账单。

#### 场景与计费假设（完全透明可手算复核）

- **窗口预算**：模型硬上限 $W_{\max} = 32,768$（32K），输出预留 $B_{\text{out}} = 4,096$，安全余量 $B_{\text{safety}} = 512$ $\implies$ **单轮可用输入预算 $B_{\text{usable}} = 28,160$ tokens**。
- **静态前缀**：`System Prompt + 14 个按名排序 Tool Schemas` $= 4,500$ tokens（跨会话预热常驻缓存，按 $B = 16$ 块对齐为 $\lfloor 4500/16 \rfloor \times 16 = 4,496$ tokens）。
- **任务负载**：Turn 1 用户需求 $= 500$ tokens（故 Turn 1 输入总长 $= 5,000$ tokens）；每轮助手输出（推理 + 工具调用）稳定为 $400$ tokens（10 轮合计 $4,000$ output tokens）。
- **工具返回体大小（每轮结束后进入下一轮输入）**：
  - T1 `list_dir`：500 tokens；T2 `read_file`：600 tokens；
  - **T3 `grep_repo`（爆发点！）**：原始返回 **`18,000` tokens** $\xrightarrow{\text{外置句柄}}$ 仅 **`320` tokens**；
  - **T4 `pytest` 详细日志**：原始返回 **`5,500` tokens** $\xrightarrow{\text{外置句柄}}$ 仅 **`320` tokens**；
  - T5 `read_artifact_slice`：400 tokens；T6 `edit_file`：300 tokens；
  - **T7 `pytest` 复测**：原始返回 **`5,000` tokens** $\xrightarrow{\text{外置句柄}}$ 仅 **`320` tokens**；
  - T8 `git_diff`：400 tokens；T9 `ruff_lint`：300 tokens；T10 输出最终总结。
- **对比方案**：
  - **方案 A（Naive 反模式）**：在 System Prompt 头部注入动态时间戳 `Current time: HH:MM:SS`（导致 0% Prefix Cache 命中）+ 原始工具返回全量直灌上下文；
  - **方案 B（Production `ContextCompiler`）**：严格 Append-Only 静态前缀（动态时间戳放尾部）+ $> 4\text{KB}$ 工具返回自动外置为 320-token 句柄卡片。
- **代表性前沿编码模型定价**：未缓存基础输入 **\$5.00 / 1M**、缓存读 **\$0.50 / 1M**（90% 折扣）、输出 **\$25.00 / 1M**（同时核算开启 `1.25×` = **\$6.25 / 1M** 缓存写溢价的 Anthropic 计费口径）。

#### 10 轮逐帧预算与缓存命中手算明细表

| 轮次 | 本轮结束后新增工具体（原始 vs 外置） | 方案 A 输入 Token（0% 缓存） | 方案 A 状态 | 方案 B 输入 Token | 方案 B 块对齐缓存命中（$B=16$） | 方案 B 未缓存增量 | 方案 B 缓存命中率 $\rho_t$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** | `list_dir` (500 / 500) | 5,000 | 正常 | 5,000 | 4,496 | 504 | 89.9% |
| **T2** | `read_file` (600 / 600) | 5,900 | 正常 | 5,900 | 4,992 | 908 | 84.6% |
| **T3** | **`grep_repo` (18,000 / 320)** | 6,900 | 正常 | 6,900 | 5,888 | 1,012 | 85.3% |
| **T4** | **`pytest` (5,500 / 320)** | 25,300 | 逼近上限 (90%) | 7,620 | 6,896 | 724 | 90.5% |
| **T5** | `read_slice` (400 / 400) | **31,200** | **💥 OOM 爆窗！** | 8,340 | 7,616 | 724 | 91.3% |
| **T6** | `edit_file` (300 / 300) | *32,000* | *(需扩 64K 窗口)* | 9,140 | 8,336 | 804 | 91.2% |
| **T7** | **`pytest` (5,000 / 320)** | *32,700* | *(需扩 64K 窗口)* | 9,840 | 9,136 | 704 | 92.8% |
| **T8** | `git_diff` (400 / 400) | *38,100* | *(需扩 64K 窗口)* | 10,560 | 9,840 | 720 | 93.2% |
| **T9** | `ruff_lint` (300 / 300) | *38,900* | *(需扩 64K 窗口)* | 11,360 | 10,560 | 800 | 93.0% |
| **T10** | 最终总结 | *39,600* | *(需扩 64K 窗口)* | **12,060** | 11,360 | 700 | **94.2%** |
| **合计** | 10 轮输出均 $= 4,000$ | **255,600** | **T5 即爆 32K！** | **86,720** | **79,120** | **7,600** | **平均 91.24%** |

#### 终局账单精确核对（手算验真）

1. **方案 A（若被迫切到 64K 窗口强行跑完 10 轮）**：
   - 未缓存输入费：$255,600 \times \mathrm{USD}\,5.00 / 10^6 = \mathrm{USD}\,1.2780$
   - 输出费：$4,000 \times \mathrm{USD}\,25.00 / 10^6 = \mathrm{USD}\,0.1000$
   - **总费用**：**\$1.3780**（更扎心的是：如果团队开了 Anthropic Prompt Caching 却没修时间戳 Bug，255,600 tokens 全按 `1.25×` 缓存写计费，输入费飙到 $\mathrm{USD}\,1.5975$，总费用高达 **\$1.6975**！）
2. **方案 B（Append-Only 静态前缀 + 外置句柄，轻松留在 32K 窗口内，峰值仅占 42.8%）**：
   - 缓存读费：$79,120 \times \mathrm{USD}\,0.50 / 10^6 = \mathrm{USD}\,0.03956$
   - 未缓存增量费：$7,600 \times \mathrm{USD}\,5.00 / 10^6 = \mathrm{USD}\,0.03800$（若按 `1.25×` 缓存写溢价计算为 $7,600 \times \mathrm{USD}\,6.25 / 10^6 = \mathrm{USD}\,0.04750$）
   - 输出费：$4,000 \times \mathrm{USD}\,25.00 / 10^6 = \mathrm{USD}\,0.10000$
   - **总费用**：无写溢价口径 **\$0.1776**（比方案 A **便宜 7.76×**！仅看 Prefill 输入费是 $\mathrm{USD}\,1.2780$ vs $\mathrm{USD}\,0.0776$，**便宜 16.5×**！）；含 `1.25×` 写溢价口径 **\$0.1871**（比方案 A 裸跑便宜 **7.37×**，比方案 A 踩缓存写陷阱便宜 **9.07×**！）。

> **核心工程结论**：仅仅依靠「静态前缀不变量」与「大输出外置句柄」两项纯软件编译治理，不换模型、不降智，就能同时消灭 **Turn 5 OOM 崩溃**、把 **10 轮成本从 ~\$1.38–\$1.70 砸到 ~\$0.18（近 8× 降本）**，并让 Prefill 算力需求骤降 **97%**（未缓存 Prefill 从 255,600 降至 7,600 tokens）！

---

### 2.6 生产架构选型决策树与定量对比

不同长度、工具密度与记忆跨度的 Agent 场景，应组合不同的上下文编译策略而非生搬硬套：

```mermaid
flowchart TD
    Start["设计 Agent ContextCompiler 治理策略"] --> Q1{"是否存在单次 >4KB 的工具大输出（日志/代码/SQL）？"}
    Q1 -->|"是"| AddExt["必选基座：Artifact Externalizer 外置句柄 + grep/read_slice"]
    Q1 -->|"否（短问答/轻工具）"| Q2{"典型会话长度是否超过 15 轮或逼近可用预算？"}
    AddExt --> Q2

    Q2 -->|"否（短程 3-10 轮）"| SolAppend["方案 A：纯 Append-Only 静态前缀 + 尾注入（免压缩，90%+ 缓存命中）"]
    Q2 -->|"是（长程 15-100+ 轮）"| Q3{"任务是否包含高噪音局部探索（如搜 20 个文件找调用链）？"}

    Q3 -->|"是"| AddSub["叠加分治：Sub-Agent 独立窗口隔离探索 + 仅回吐精简报告"]
    Q3 -->|"否"| Q4{"跨超长阶段是否需要保留高精度锚点与负样本经验？"}
    AddSub --> Q4

    Q4 -->|"低精度容忍（闲聊/无状态客服）"| SolSlide["方案 B：低频分块截断 / 简单滑动窗口（警惕缓存降级）"]
    Q4 -->|"高精度要求（Coding / SRE / 研究）"| Q5{"是否跨越多个会话或超 100 轮长期协作？"}

    Q5 -->|"单会话长程（15-60 轮）"| SolCompact["方案 C（主流生产默认）：外置句柄 + 85%→40% 滞回清理/结构化 Compaction"]
    Q5 -->|"跨会话/超长程（100+ 轮）"| SolHier["方案 D：分级记忆（Core/External Note + Hybrid RAG 尾注入 + 阶段 Context Reset）"]
```

五种核心上下文治理架构的定量对比：

| 治理架构策略 | 多轮平均 Prefix Cache 命中率 | 额外 LLM 摘要成本 | 高熵锚点与约束留存率 | 长程准确率（对抗 Context Rot） | 工程实现复杂度 | 典型最佳适用场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **全量直灌（No Governance）** | 85%–92%（静态前缀正确时） | 0 | 高（未爆窗前） | **差**（中段严重衰减 + 易 OOM） | 极低 | 仅限 < 5 轮短对话原型 |
| **朴素逐轮滑窗（Sliding Window）** | **10%–25%**（每轮前移毁历史缓存） | 0 | **极差**（早轮约束与报错被弹丢） | 差（反复重复已失败方案） | 低 | 无状态短程闲聊客服 |
| **外置句柄（Handle Offloading）** | **88%–95%**（首次入库即定型） | 0（仅按需增 1–2 轮切片调工具） | **极高**（原始数据 100% 无损落盘） | **高**（消灭噪音撑爆窗口） | 中 | **所有 Coding / SRE / SQL Agent 必选基座** |
| **滞回批处理压缩（85%→40% Clearing + Compaction）** | **78%–90%**（压缩区间内全命中） | 低（每 8–12 轮触发 1 次轻量摘要） | **高**（强 Schema 锚点锁死约束与负样本） | **高**（控制工作区在最佳注意力区间） | 中高 | **15–60 轮长程编程、排障、深度研究 Agent** |
| **分级记忆 + 子代理分治（Hierarchical + Sub-Agent）** | **85%–93%**（主循环前缀极净） | 中（子代理独立窗口开销） | **极高**（`NOTES.md` / Archival DB 持久存储） | **最高**（探索噪音与主推理物理隔离） | 高 | 超长程自主研发（Claude Code / Manus / OpenHands） |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：System Prompt 顶部注入 `current_time = datetime.now()` 导致 Prefix Cache 归零、月度账单暴涨 3.4 倍

- **① 事故现象与真实日志**：
  某 SaaS 客服与代码助手在发版增加“让模型感知当前北京时间”特性后，未见任何报错，但一周后财务告警显示 LLM API 费用环比暴涨 **3.4 倍**；同时自部署 vLLM 集群的监控面板上 TTFT P99 从 420 ms 恶化至 **2.6 s**。拉取 API 返回的 `usage` 字段，看到触目惊心的全零命中：
  ```json
  // OpenAI 响应 usage 采样（第 8 轮，总输入 19,420 tokens）
  {"prompt_tokens": 19420, "completion_tokens": 312, "prompt_tokens_details": {"cached_tokens": 0}}

  // Anthropic 响应 usage 采样（更惨：每轮全额缴 1.25x Cache Write 溢价，Cache Read 为 0！）
  {"input_tokens": 12, "cache_creation_input_tokens": 19408, "cache_read_input_tokens": 0, "output_tokens": 312}
  ```
- **② 底层根因链**：
  1. 新上线的 Prompt 模板在第 1 行写入了 `f"Current timestamp: {datetime.now().isoformat()}\n{STATIC_SYSTEM_PROMPT}"`；
  2. 每隔几秒钟发出的下一轮请求，第 0 个 16-token KV Block（`tokens[0:16]`）就因秒数/微秒数变化而哈希改变；
  3. 依据链式哈希 $h_m = \text{Hash}(h_{m-1}, \text{tokens}[mB:(m+1)B])$，第 0 块失配级联击穿后续全部 1,213 个 KV Block（含 5,200 tokens 的工具定义与前 7 轮完整历史），缓存复用率从 94% 瞬间归零；在 Anthropic 侧还叠加上了每轮 `1.25×` 的无效缓存写入罚金。
- **③ 一线诊断命令 / 检查脚本**：
  抓取任意同一会话连续两轮真实发出的请求 JSON，用 12 行脚本精确找出**第 1 个分叉字节与分叉 Token 位置**：
  ```python
  import json

  def find_first_prefix_divergence(turn_prev: list[dict], turn_curr: list[dict]) -> str:
      """Locate exact character offset where two consecutive compiled prompts diverge."""
      s1 = json.dumps(turn_prev, sort_keys=True, ensure_ascii=False)
      s2 = json.dumps(turn_curr, sort_keys=True, ensure_ascii=False)
      n = min(len(s1), len(s2))
      for i in range(n):
          if s1[i] != s2[i]:
              return (
                  f"DIVERGENCE at char {i} / {len(s1)} ({i/max(1,len(s1)):.1%} prefix preserved)\n"
                  f"  prev: ...{s1[max(0,i-30):i+50]!r}\n"
                  f"  curr: ...{s2[max(0,i-30):i+50]!r}"
              )
      return f"PERFECT APPEND-ONLY EXTENSION (100% of {len(s1)} prev chars preserved)"
  ```
- **④ 生产修复与防回归 CI 门禁**：
  1. **剥离动态变量至尾部**：立刻将 `Current timestamp`、`user_timezone`、`trace_id` 从 `system[0]` 移除，改放至最新一条消息末尾的 `[DYNAMIC_FOOTER]`（若只需日期则粗化为静态 `YYYY-MM-DD`）；
  2. **线上可观测告警**：在 Prometheus/OTel 埋点上报 `prompt_cache_hit_ratio = cached_tokens / prompt_tokens`（详见 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/)），对多轮会话（`turn >= 2`）平均命中率跌破 70% 配置 P2 实时告警；
  3. **CI 静态前缀纯度门禁**：在单元测试中相隔 1.1 秒（或 Mock 不同时钟/UUID）连续两次调用 `compiler.compile()`，硬断言 `c1.messages[0] == c2.messages[0]` 且相邻非压缩轮次 `prefix_reuse_ratio >= 0.80`。

---

#### 事故二：中途原地回改旧历史消息 + 工具列表乱序，击穿 SGLang Radix Tree KV 前缀

- **① 事故现象与真实日志**：
  某团队已经清理了 System Prompt 时间戳，但在自部署 SGLang 集群压测 20 轮 Coding Agent 时，依然发现 `sglang:cache_hit_rate` 指标剧烈锯齿震荡（`91% → 14% → 88% → 11% → 86% → 9%`），GPU 显存里出现大量短命孤儿 Radix 节点频繁触发 LRU 淘汰：
  ```text
  [SGLang Router Metrics] session=sess_77a2
    turn=1 prompt=4820  cached=4480 (92.9%)  ttft=145ms
    turn=2 prompt=6100  cached=4800 (78.7%)  ttft=192ms
    turn=3 prompt=14200 cached=6096 (42.9%)  ttft=540ms   # tool_3 returned 8K log
    turn=4 prompt=9100  cached=4480 (49.2%)  ttft=485ms   # <-- WHY did turn 1-2 cache VANISH?!
    turn=5 prompt=10300 cached=0    ( 0.0%)  ttft=890ms   # <-- EVEN SYSTEM+TOOLS VANISHED!
  ```
- **② 底层根因链**：
  通过导出 Turn 3 → Turn 4 → Turn 5 的原始 Token ID 序列比对，定位到两处隐蔽破坏：
  1. **Turn 4 失配根因（事后回改旧工具结果）**：团队写了一个“延迟截断器”——当总 Token 超过 12K 时，回头遍历旧历史把 2 轮前超过 2000 字符的 `messages[4]`（Turn 3 的工具结果）原地替换成 `"[truncated]"`。这直接改写了第 4,800 Token 之后的内容，导致 Radix Tree 在该处分叉，Turn 3–4 的中间分支全部失效；
  2. **Turn 5 归零根因（动态工具注册顺序抖动）**：Turn 5 新接入了一个按需发现的 MCP 插件，代码用 Python `dict` 合并后以未排序列表传给 `tools=[...]`，导致工具数组的排列从 `[bash, grep, read]` 变成了 `[read, bash, grep]`——直接击穿了位于序列最前方的 Zone 2（Tool Schemas），把连 System 在内的大片前缀一锅端！
- **③ 一线诊断命令 / 检查脚本**：
  使用真实 Tokenizer 将相邻两轮编译结果编码为 Token ID 数组，精确定位在哪个 Message 边界、哪个 Block 发生前缀断裂：
  ```python
  def diagnose_token_prefix_drop(toks_prev: list[int], toks_curr: list[int], block_size: int = 16) -> dict:
      lcp = 0
      for a, b in zip(toks_prev, toks_curr):
          if a != b:
              break
          lcp += 1
      return {
          "prev_len": len(toks_prev),
          "curr_len": len(toks_curr),
          "lcp_tokens": lcp,
          "block_aligned_hit": (lcp // block_size) * block_size,
          "first_mismatch_block": lcp // block_size,
          "mismatch_pair": (toks_prev[lcp] if lcp < len(toks_prev) else None,
                            toks_curr[lcp] if lcp < len(toks_curr) else None),
      }
  ```
- **④ 生产修复与防回归 CI 门禁**：
  1. **取消“事后回改”改为“入库即外置”**：工具返回体在首次落盘进入 Event Store 视图时就完成 `> 4KB` 外置句柄化，此后绝不单独篡改历史中间节点；确需清理旧工具体时，仅在跨越 85% 滞回水位时与 Compaction 打包执行一次批量刷新；
  2. **工具定义排序 + 尾部追加或 Masking**：核心工具始终按 `name` 字典序固定；新增技能/说明不修改 System/Tools 头部，而是像 `learn-claude-code` `v4` 那样通过 `tool_result` 追加在对话尾部，或像 Manus 那样在工具清单固定全集的前提下于解码层用状态机掩码禁用不可用工具；
  3. **CI 门禁**：对完整 15 轮录制轨迹执行 `ContextCompiler` 回放断言——除明确标记 `compacted=True` 的轮次外，每一轮都必须满足 `lcp_tokens >= prev_len - dynamic_footer_tokens`（严格单调前缀扩展不变量）。

---

#### 事故三：朴素字符切片 `text[:4000]` 截断多字节 UTF-8 与 JSON 半截对象，触发参数幻觉与解码崩溃

- **① 事故现象与真实日志**：
  某跨境电商客服 Agent 的订单查询工具返回大型中文 JSON 列表，研发为了防止撑爆上下文，在网关加了一行“快捷截断”：`content = raw_bytes[:4000].decode("utf-8")`（另一处写了 `text[:4000]`）。上线当天爆发两类离奇故障：
  ```text
  # 故障 A：按字节硬切劈开 3 字节中文汉字，进程直接 500 崩溃
  UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 3998-3999: unexpected end of data

  # 故障 B：按字符硬切把 JSON 拦腰截在字符串值中间，导致后续模型输出彻底错乱
  tool_result tail: ...,{"order_id":"ORD_8821","note":"客户备注：加急发顺丰，不要放菜鸟
  assistant next turn: 调用 refund_order(order_id="ORD_8821", reason="不要放菜鸟\"}\n...}")  # 闭合引号错位+幻觉编造!
  ```
- **② 底层根因链**：
  1. UTF-8 是变长编码（ASCII 1 字节，常见汉字 3 字节，Emoji 4 字节），任意按固定字节下标 `[:4000]` 切片有约 $2/3$ 的概率切在某个汉字的续字节中间，必然引发 `UnicodeDecodeError`；
  2. 即使按 Python `str` 字符切分（`text[:4000]`）避开了编码崩溃，但把结构化 JSON 对象或代码块从字符串引号内部拦腰截断后，留给 LLM 的上下文里残留着**未闭合的 `{`、`[` 与 `"`**。在自回归续写偏置下，模型极易把截断处错认为未完指令、凭空补全不存在的字段值，甚至在接下来的 `tool_calls` JSON 中产生引号转义错乱。
- **③ 一线诊断命令 / 检查脚本**：
  编写边界安全截断器，自动识别 JSON 数组/对象与纯文本行边界，并严密验证 UTF-8 完整性与 JSON 合法性：
  ```python
  import json

  def safe_utf8_truncate_bytes(data: bytes, max_bytes: int) -> str:
      """Truncate UTF-8 bytes without ever splitting a multi-byte codepoint."""
      if len(data) <= max_bytes:
          return data.decode("utf-8")
      # Step back while landing on UTF-8 continuation bytes (10xxxxxx)
      cut = max_bytes
      while cut > 0 and (data[cut] & 0xC0) == 0x80:
          cut -= 1
      return data[:cut].decode("utf-8")

  def safe_summarize_large_json(raw_json: str, handle: str, max_items: int = 3) -> str:
      """Preserve valid JSON syntax when offloading oversized structured payloads."""
      obj = json.loads(raw_json)
      if isinstance(obj, list):
          envelope = {"externalized": True, "handle": handle, "total_items": len(obj), "head_sample": obj[:max_items]}
      elif isinstance(obj, dict):
          keys = list(obj.keys())
          envelope = {"externalized": True, "handle": handle, "total_keys": len(keys), "sample_keys": keys[:10]}
      else:
          envelope = {"externalized": True, "handle": handle, "preview": str(obj)[:200]}
      return json.dumps(envelope, ensure_ascii=False)
  ```
- **④ 生产修复与防回归 CI 门禁**：
  1. **严禁对原始工具结果使用裸 `[:N]` 切片**：全部收口到统一的 `ArtifactExternalizer`，文本日志按**完整换行符行边界**截取 Head/Tail，JSON 负载按<strong>合法 JSON 结构包络（Envelope）</strong>抽样并附外置 `handle`；
  2. **CI 边界模糊测试（Fuzzing）**：在单测中构造含中英混合、4 字节 Emoji（`🚀`）、嵌套 JSON 与超长无换行单行（Minified JS）的四类输入，遍历截断长度 `N in range(1, 100)`，强制断言：无 `UnicodeDecodeError`、JSON 外置包络 100% 通过 `json.loads()`、原内容通过 `handle` 100% 字节级无损还原。

---

## 3. 工程实战与最小可运行代码

### 3.1 生产级 `ContextCompiler` + `ArtifactExternalizer` 与三策略基准对比

以下代码是纯 Python 标准库可运行的生产骨架（Python 3.11+，零外部依赖），完整集成了：
1. **`ArtifactExternalizer`**：`> 4KB`（示例调低阈值便于快速演示）自动内容寻址落盘 + Head/Tail 预览 + 防路径穿越的 `read_slice()` 与 `grep_artifact()`；
2. **`ContextCompiler`**：静态前缀（System + 字典序固定 Tools）+ Append-Only 事件投影（绝不篡改入参 `events`）+ 85% 高水位滞回结构化锚点压缩 + 尾部动态 Footer + 16-token 块对齐 Prefix Cache 命中率精确核算；
3. **内置 A/B/C 三策略 10 轮基准压测**：直观对比「头部时间戳 + 裸灌」「逐轮滑窗」「生产 `ContextCompiler`」的累计输入、缓存命中、未缓存 Prefill 与爆窗次数。

```python
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class Event:
    role: str
    content: str
    tool_call_id: str | None = None


class ArtifactExternalizer:
    """Spills oversized tool outputs to disk with content-addressed handles, slice & grep lookup."""

    def __init__(self, artifact_dir: Path, byte_threshold: int = 4096, head: int = 12, tail: int = 12) -> None:
        self.artifact_dir = artifact_dir.resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.byte_threshold, self.head, self.tail = byte_threshold, head, tail

    def process_output(self, call_id: str, raw_output: str) -> str:
        raw_bytes = raw_output.encode("utf-8")
        if len(raw_bytes) <= self.byte_threshold:
            return raw_output
        digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
        handle = f"art_{call_id}_{digest}.log"
        (self.artifact_dir / handle).write_text(raw_output, encoding="utf-8")
        lines = raw_output.splitlines()
        head_txt = "\n".join(lines[: self.head])
        tail_txt = "\n".join(lines[-self.tail :]) if len(lines) > self.head else ""
        omitted = max(0, len(lines) - self.head - self.tail)
        return (
            f"[ARTIFACT_EXTERNALIZED handle={handle} bytes={len(raw_bytes)} lines={len(lines)}]\n"
            f"Use `grep_artifact(handle, pattern)` or `read_slice(handle, start_line, end_line)`.\n"
            f"--- HEAD ---\n{head_txt}\n--- ... {omitted} lines omitted ... ---\n--- TAIL ---\n{tail_txt}"
        )

    def _safe_resolve(self, handle: str) -> Path:
        target = (self.artifact_dir / handle).resolve()
        if not target.is_relative_to(self.artifact_dir) or not target.is_file():
            raise PermissionError(f"Blocked invalid or escaping artifact handle: {handle!r}")
        return target

    def read_slice(self, handle: str, start_line: int, end_line: int) -> str:
        lines = self._safe_resolve(handle).read_text(encoding="utf-8").splitlines()
        s, e = max(1, start_line), min(len(lines), end_line)
        return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))

    def grep_artifact(self, handle: str, pattern: str, *, context_lines: int = 1, max_hits: int = 10) -> str:
        lines = self._safe_resolve(handle).read_text(encoding="utf-8").splitlines()
        rx = re.compile(pattern)
        hits: list[str] = []
        for idx, text in enumerate(lines, start=1):
            if rx.search(text):
                lo, hi = max(1, idx - context_lines), min(len(lines), idx + context_lines)
                block = "\n".join(f"  {j}: {lines[j - 1]}" for j in range(lo, hi + 1))
                hits.append(f"[match L{idx}]\n{block}")
                if len(hits) >= max_hits:
                    break
        return "\n".join(hits) if hits else f"[NO_MATCH pattern={pattern!r}]"


@dataclass
class BudgetPolicy:
    max_window_tokens: int = 1600
    output_reserve: int = 256
    safety_margin: int = 64
    high_watermark_ratio: float = 0.85
    keep_recent: int = 4
    kv_block_size: int = 16

    @property
    def usable_tokens(self) -> int:
        return self.max_window_tokens - self.output_reserve - self.safety_margin


@dataclass
class CompileResult:
    messages: list[dict[str, Any]]
    total_tokens: int
    lcp_tokens: int
    aligned_cached_tokens: int
    prefix_reuse_ratio: float
    compacted: bool
    overflow: bool


def _approx_bpe_tokens(text: str) -> list[str]:
    """Deterministic sub-word tokenizer proxy (~4 chars/token) for zero-dependency benchmarking."""
    return re.findall(r"[A-Za-z0-9_]{1,4}|[^\sA-Za-z0-9_]", text)


def _aligned_lcp(prev: list[str], curr: list[str], block_size: int = 16) -> tuple[int, int]:
    lcp = 0
    for a, b in zip(prev, curr):
        if a != b:
            break
        lcp += 1
    return lcp, (lcp // block_size) * block_size


class ContextCompiler:
    """Compiles immutable Event Store into prefix-cache-friendly budgeted prompt views."""

    def __init__(
        self,
        system_prompt: str,
        tool_schemas: list[dict[str, Any]],
        policy: BudgetPolicy | None = None,
        tokenize: Callable[[str], list[str]] = _approx_bpe_tokens,
    ) -> None:
        self.system_prompt = system_prompt
        self.tool_schemas = sorted(tool_schemas, key=lambda s: s["name"])
        self.policy = policy or BudgetPolicy()
        self.tokenize = tokenize
        self._summary: dict[str, list[str]] | None = None
        self._compacted_upto = 0
        self._prev_tokens: list[str] = []

    def _build_structured_summary(self, old_events: list[Event]) -> dict[str, list[str]]:
        anchors: dict[str, list[str]] = {"constraints": [], "errors": [], "handles": [], "steps": []}
        for ev in old_events:
            if ev.role == "user" and len(anchors["constraints"]) < 3:
                anchors["constraints"].append(ev.content[:100])
            if "ERROR" in ev.content or "FAILED" in ev.content:
                anchors["errors"].append(ev.content[:100])
            if "ARTIFACT_EXTERNALIZED" in ev.content:
                anchors["handles"].append(ev.content.splitlines()[0])
            if ev.role == "assistant":
                anchors["steps"].append(ev.content[:80])
        return {k: v[-4:] for k, v in anchors.items()}

    def compile(self, events: list[Event], *, dynamic_footer: str = "") -> CompileResult:
        usable = self.policy.usable_tokens
        high_watermark = int(usable * self.policy.high_watermark_ratio)

        def _assemble() -> tuple[list[dict[str, Any]], list[str]]:
            tools_blob = json.dumps(self.tool_schemas, sort_keys=True, ensure_ascii=False)
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": f"{self.system_prompt}\n[TOOLS]\n{tools_blob}"}
            ]
            if self._summary is not None:
                summary_blob = json.dumps(self._summary, sort_keys=True, ensure_ascii=False)
                msgs.append({"role": "system", "content": f"[STRUCTURED_WORKING_SUMMARY]\n{summary_blob}"})
            for ev in events[self._compacted_upto :]:
                m: dict[str, Any] = {"role": ev.role, "content": ev.content}
                if ev.tool_call_id:
                    m["tool_call_id"] = ev.tool_call_id
                msgs.append(m)
            if dynamic_footer:  # Volatile metadata MUST sit at the tail!
                msgs.append({"role": "user", "content": f"[DYNAMIC_FOOTER]\n{dynamic_footer}"})
            toks = [t for m in msgs for t in self.tokenize(json.dumps(m, sort_keys=True, ensure_ascii=False))]
            return msgs, toks

        msgs, toks = _assemble()
        compacted = False
        if len(toks) > high_watermark and (len(events) - self._compacted_upto) > self.policy.keep_recent:
            cut = len(events) - self.policy.keep_recent
            self._summary = self._build_structured_summary(events[:cut])
            self._compacted_upto = cut
            msgs, toks = _assemble()
            compacted = True

        lcp, aligned = _aligned_lcp(self._prev_tokens, toks, self.policy.kv_block_size)
        reuse = round(aligned / len(toks), 4) if toks else 0.0
        self._prev_tokens = toks
        return CompileResult(msgs, len(toks), lcp, aligned, reuse, compacted, len(toks) > usable)


def _run_abc_benchmark() -> None:
    tools = [
        {"name": "grep_artifact", "params": ["handle", "pattern"]},
        {"name": "read_slice", "params": ["handle", "start_line", "end_line"]},
        {"name": "run_pytest", "params": ["target"]},
    ]
    base_sys = "You are a deterministic coding agent. Never skip unit tests or modify public API signatures."
    policy = BudgetPolicy(max_window_tokens=1600, output_reserve=256, safety_margin=64)

    with tempfile.TemporaryDirectory() as tmp:
        ext = ArtifactExternalizer(Path(tmp), byte_threshold=400, head=3, tail=3)
        huge_log = "\n".join(
            f"test_{i:04d} FAILED: AssertionError expected status=200 got=500" if i == 184 else f"test_{i:04d} PASSED in 0.01s"
            for i in range(1, 251)
        )
        ext_obs = ext.process_output("pytest_t3", huge_log)
        handle = re.search(r"handle=(\S+)", ext_obs).group(1)
        print("Grep recovery:", ext.grep_artifact(handle, "FAILED", context_lines=1))

        raw_events: list[Event] = [Event("user", "Fix failing checkout test without changing public API.")]
        ext_events: list[Event] = list(raw_events)
        comp_c = ContextCompiler(base_sys, tools, policy)
        prev_a: list[str] = []
        prev_b: list[str] = []
        stats = {k: {"tot": 0, "cached": 0, "overflows": 0, "compactions": 0, "peak": 0} for k in ("A", "B", "C")}

        for t in range(1, 11):
            asst = Event("assistant", f"Turn {t}: inspecting module_{t}.py and validating checkout assertions.")
            raw_tool = Event("tool", huge_log if t == 3 else f"Turn {t} ok: checked module_{t}.py latency=12ms rows=42", f"c{t}")
            ext_tool = Event("tool", ext_obs if t == 3 else raw_tool.content, f"c{t}")
            raw_events.extend([asst, raw_tool])
            ext_events.extend([asst, ext_tool])

            # Mode A: anti-pattern (live timestamp at system[0] + raw dump)
            msgs_a = [{"role": "system", "content": f"REQ_TS=17750448{t:02d}\n{base_sys}"}] + [
                {"role": e.role, "content": e.content} for e in raw_events
            ]
            toks_a = [tk for m in msgs_a for tk in _approx_bpe_tokens(json.dumps(m, sort_keys=True))]
            _, cached_a = _aligned_lcp(prev_a, toks_a, 16)
            prev_a = toks_a
            stats["A"]["tot"] += len(toks_a); stats["A"]["cached"] += cached_a
            stats["A"]["peak"] = max(stats["A"]["peak"], len(toks_a))
            stats["A"]["overflows"] += int(len(toks_a) > policy.usable_tokens)

            # Mode B: naive sliding window (pop oldest every turn + externalized)
            msgs_b = [{"role": "system", "content": base_sys}] + [
                {"role": e.role, "content": e.content} for e in ext_events[-6:]
            ]
            toks_b = [tk for m in msgs_b for tk in _approx_bpe_tokens(json.dumps(m, sort_keys=True))]
            _, cached_b = _aligned_lcp(prev_b, toks_b, 16)
            prev_b = toks_b
            stats["B"]["tot"] += len(toks_b); stats["B"]["cached"] += cached_b
            stats["B"]["peak"] = max(stats["B"]["peak"], len(toks_b))
            stats["B"]["overflows"] += int(len(toks_b) > policy.usable_tokens)

            # Mode C: production ContextCompiler (static prefix + externalized + 85% hysteresis compaction + tail footer)
            res_c = comp_c.compile(ext_events, dynamic_footer=f"REQ_TS=17750448{t:02d}")
            stats["C"]["tot"] += res_c.total_tokens; stats["C"]["cached"] += res_c.aligned_cached_tokens
            stats["C"]["peak"] = max(stats["C"]["peak"], res_c.total_tokens)
            stats["C"]["overflows"] += int(res_c.overflow); stats["C"]["compactions"] += int(res_c.compacted)

        print(f"\nUsable Budget = {policy.usable_tokens} tokens (10-turn trajectory):")
        for k, s in stats.items():
            hit = s["cached"] / s["tot"]
            print(f"  Mode {k}: total_in={s['tot']:6,d}, cached={s['cached']:6,d} ({hit:6.1%}), uncached={s['tot']-s['cached']:6,d}, peak={s['peak']:5,d}, overflows={s['overflows']}, compactions={s['compactions']}")


if __name__ == "__main__":
    _run_abc_benchmark()
```

### 3.2 预期定量实测输出表（A/B/C 三策略对照基准）

本地运行上述脚本（`Usable Budget = 1,280 tokens`，Turn 3 注入 250 行模拟 `pytest` 日志并在第 184 行埋入隐蔽 `FAILED` 报错）的真实实测数据如下：

| 策略模式 | 10 轮总输入 Token | 16-Block 缓存命中 Token | 平均缓存命中率 | **未缓存 Prefill Token（真金白银算力）** | 单轮峰值 Token | 爆窗次数 | 压缩次数 | 关键发现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mode A：头部时间戳 + 裸灌** | 24,793 | 0 | **0.0%** | **24,793** | 3,308 | **8 / 10** | 0 | 灾难性 OOM + 0% 缓存命中 |
| **Mode B：逐轮滑窗 + 外置句柄** | 2,915 | 528 | **18.1%** | **2,387** | 405 | 0 | 0 | 表面省 Token，但第 4 轮就丢光用户原始约束，且**未缓存 Prefill 反超 Mode C 33.6%！** |
| **Mode C：生产 `ContextCompiler`** | 6,971 | **5,184** | **74.4%** | **1,787** | 1,039 | **0** | **1** | 保留 **2.4× 更完整上下文** 与全部硬约束锚点，未缓存算力比 Mode A 省 **13.9×**、比 Mode B 还省 **25.1%**，且 `grep_artifact` 1 轮精准还原 L184 报错！ |

### 3.3 上线前生产工程核对清单（Engineering Checklist）

- [ ] **存储与视图解耦**：原始事件日志只追加不修改，`compile()` 对输入 `events` 做只读投影并有 `deepcopy` 不变性单测。
- [ ] **真实 Tokenizer 计量**：替换占位字符估算器为模型匹配 Tokenizer（`tiktoken` / `AutoTokenizer`），计入消息封装头开销与 `safety_margin`。
- [ ] **静态前缀纯度**：`messages[0]` 与 `tools[]` 无时间戳、无随机 UUID、字典序稳定，动态元信息与 RAG 切片严格压在尾部。
- [ ] **外置句柄安全与完备**：超 4KB 工具输出在首次进入时落盘，配套 `grep_artifact` + `read_slice` 与 `is_relative_to()` 路径穿越防御。
- [ ] **滞回压缩与锚点保护**：高水位（85%）→ 低水位（~40%）批量触发，结构化摘要强制保留约束、路径、精确报错码与已排除失败尝试。
- [ ] **缓存可观测性**：监控每条多轮会话的 `cached_tokens / prompt_tokens` 分布，异常跌破阈值自动告警。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Anthropic *Effective Context Engineering for AI Agents***、**Manus *Context Engineering Lessons***、**`shareAI-lab/learn-claude-code`**、**`All-Hands-AI/OpenHands`**、**`letta-ai/letta`（原 MemGPT）** 与 **SGLang RadixAttention / vLLM APC** 放在计算机体系结构存储层次视角下融通，可以建立一条贯穿应用层到 GPU 显存的统一心智模型——**上下文窗口就是同时受注意力预算与前缀哈希约束的「L1 Cache」**：

- **信息论维度（高信噪比最小充分集）**：Anthropic 将“Prompt Engineering”升格为“Context Engineering”，其黄金判据不是把 200K 窗口塞满，而是筛选出**在当前步能最大化正确行为概率的最小高信号 Token 集合**。
- **操作系统虚拟内存维度（Working Set vs External Store）**：Letta、Manus 与 Claude Code 不约而同地把文件系统/外部存储视作“无限外存”，把 Context Window 视作受限物理 RAM；`ContextCompiler` 正是维护工作集、处理按需缺页中断（`read_slice` / `grep`）与滞回页回收（Compaction）的内核内存管理器。
- **推理硬件维度（Causal KV Prefix 局部性）**：正如 CPU 编程要照顾 Cache Line 局部性，Agent 编译器的排布纪律直接决定底层 GPU 的 Prefix KV Cache 复用率。Manus 甚至将其列为**生产 Agent 最重要的第一监控指标**。

| 工程杠杆 | Anthropic *Effective Context Eng.* | Manus *Context Lessons* | `shareAI-lab/learn-claude-code` | `All-Hands-AI/OpenHands` | 对 Prefix KV Cache 的影响 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **静态骨架治理** | 指令精简清晰、工具无重叠 | **严禁中途删改工具定义**，改用解码状态机掩码禁用工具 | 固定核心 4 工具 + `v4` 尾部按需注入技能 | 静态 System + 规范化 Action Schema | **最优**：跨会话 100% 稳定命中前 2K–6K Token |
| **大输出与外部存储** | **JIT 轻量化句柄**按需读取 | **文件系统即无限外存**，保留可还原路径/URL 指针 | `bash`/`read_file` 边界截断 + 偏移切片 | `ObservationMaskingCondenser` 屏蔽旧观测体 | **最优**：首次定型，不破坏后续增量前缀 |
| **长程溢出与防遗忘** | Tool Clearing + Compaction + `NOTES.md` + Sub-Agent | **尾部复述 `todo.md`** 对抗 Lost-in-the-Middle + **保留失败错误轨迹** | `v2` 外化 `TodoManager` + `v3` 子代理隔离探索 | `AmortizedForgettingCondenser` + `LLMSummarizingCondenser` 滞回批压缩 | **高命中**：滞回批处理保护区间内连续 6–12 轮缓存 |

---

### 4.2 标杆源码行级解剖（Line-Level Source Code Anatomy）

#### ① `shareAI-lab/learn-claude-code`：极简 Coding Agent 的确定性前缀演进

在 `v1_basic_agent.py` → `v4_skills_agent.py` 四代演进中，可以直观看到一线 Coding Agent 如何用极少代码恪守编译器铁律：
- **尾部技能注入（`v4_skills_agent.py` 的 `SkillLoader`）**：当 Agent 需要加载专项领域规范（如 PDF 处理、前端规范）时，代码**绝不覆写 `system_prompt`**，而是让模型调用 `load_skill(name)`，将整份领域手册作为普通 `tool_result` **追加在对话尾部**。这一行架构选择让此前全部历史轮次的 Prefix Cache 保持 100% 完好无损。
- **子代理上下文防火墙（`v3_subagent.py` 的 `run_subagent()`）**：把“全局搜索 20 个文件厘清调用链”这类高噪音探索下放给独占全新局部 `sub_messages = []` 的子代理；子代理耗尽 30K Token 探索完毕后整份历史就地销毁，仅把 500 Token 的结构化结论作为一条干净的 `tool_result` 返回主代理。
- **外化待办状态机（`v2_todo_agent.py` 的 `TodoManager`）**：把长程计划外化为受校验的结构化任务清单，并在每步状态变化时同步呈现在近期交互流尾部，持续把全局目标锚定在 Recency 高注意力区。

#### ② `All-Hands-AI/OpenHands`：`Condenser` 可组合上下文压缩管线

在 **`openhands/memory/condenser/impl/`** 中，OpenHands 把上下文压缩抽象为一套高度解耦、可链式组合的纯函数算子（`CondenserPipeline`）：
- **`ObservationMaskingCondenser`（`observation_masking.py`）**：只保留最近 `attention_window` 条工具观测体的原文，将其余较早的 `Observation` 内容替换为紧凑占位提示（保留对应 `Action` 与工具调用结构），零 LLM 调用费用即可削减 50%+ Token；
- **`AmortizedForgettingCondenser`（`amortized_forgetting_condenser.py`）**：教科书级的**滞回批处理遗忘器**——只有当事件总数超过 `max_size` 时，才一次性将历史裁剪回 `max_size // 2`（永远钉死头部 `keep_first` 条含系统与初始任务的锚点事件），避免逐轮滑动窗口对 KV Cache 的毁灭性打击；
- **`LLMSummarizingCondenser`（`llm_summarizing_condenser.py`）**：在 `AmortizedForgettingCondenser` 的同样滞回边界上，调用摘要模型把被遗忘区间的事件蒸馏为一个不可变的 `AgentCondensationObservation` 事件追加写入 Event Stream（Event Sourcing 思想的纯粹落地：旧事件仍在存储层，视图层通过 `Condensation` 标记跳过已总结区间！）。

#### ③ `letta-ai/letta`（原 MemGPT）：工作内存页管理与“修改头部”代价权衡

在 **`letta/memory.py`** 与 **`letta/services/archive_manager.py`** 中，Letta 将上下文划分为三区：`System Instructions`（不可变）→ `Core Memory`（带字符硬上限的命名块 `human`/`persona`，通过 `core_memory_replace` 编辑）→ `Message Buffer`（溢出历史落盘到 `Recall Memory`，长文档存入 `Archival Memory` 分页检索）。其最值得警惕的工程权衡在于：**由于 `Core Memory` 紧贴 `System` 位于窗口最前段，每次调用 `core_memory_replace` 修改其中 1 个字，都会立即使紧随其后的全部对话历史 Prefix Cache 失效**。因此生产调优必须压低 `Core Memory` 的写入频率（仅在里程碑或 Compaction 边界更新），把高频变更的短期草稿与检索片段移至尾部。

#### ④ `sgl-project/sglang`：`RadixCache` 前缀基数树与 Agent 编译器的跨层协同

打开 **`python/sglang/srt/mem_cache/radix_cache.py`**，可以看到应用层 `ContextCompiler` 编译出的每条消息究竟如何在推理引擎内部流转：
- **`RadixCache.match_prefix(key: list[int])`**：沿着基数树从根节点逐段比对输入 Token ID 序列，只要前面哪怕 1 个 Token 不同（如时间戳或工具排序抖动），匹配就在根节点立即终止返回空前缀；
- **`RadixCache.insert(key, value)` 与引用计数 `lock_ref`**：正在 Prefill/Decode 的请求会通过 `inc_lock_ref()` 锁住路径上所有 KV 物理页不被驱逐；请求一结束即 `dec_lock_ref()` 释放锁，该节点进入 LRU 队列；
- **关键的跨层交互盲区——工具执行停顿期（Tool-Wait Pause）的 LRU 驱逐**：当你的 Agent 在第 5 轮发出一个耗费 **8 秒**的 `pytest` 工具调用时，第 5 轮推理请求早已结束、锁已释放！在高并发多租户 SGLang 集群上，这 8 秒内涌入的其他租户流量极易把你刚刚辛辛苦苦保住的 20,000 Token KV 节点从 GPU 显存里 LRU 驱逐掉！因此**前端 Prefix 稳定只是必要条件**，在阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 中你将进一步学习通过 **LMCache / Mooncake CPU-DRAM KV 卸载** 与 **Prefix-Aware 粘性路由** 打通端到端长程 KV 保活。

---

### 4.3 经典与前沿论文精要及本地复现桥梁

1. **Liu et al. (TACL 2024) — *Lost in the Middle: How Language Models Use Long Contexts***
   - **核心实证**：在多文档问答与 KV 检索基准上系统测量了长上下文位置敏感性，揭示出跨越多种模型规模与架构的 **U 形准确率曲线**——关键事实置于上下文开头（Primacy）或末尾（Recency）时表现最佳，置于中间时性能暴跌 20%–35%。
   - **工程落地**：直接指导了 `ContextCompiler` 的双极锚定版面（静态规则钉头部、当前任务清单与最新检索结果钉尾部）以及控制活跃工作区长度的必要性。
2. **Anthropic (2025) — *Effective Context Engineering for AI Agents***
   - **核心贡献**：正式提出 **Context Rot（注意力预算耗尽退化）** 概念与四大生产范式：① **JIT 轻量化句柄加载**（用路径/句柄 + `grep` 取代启动期粗暴预加载）；② **Tool Result Clearing + 滞回结构化 Compaction**；③ **结构化外部笔记（`NOTES.md`）支撑 Context Reset**；④ **Sub-Agent 脏上下文分治隔离**。
3. **Manus Engineering Blog (2025) — *Context Engineering for AI Agents: Lessons from Building Manus***
   - **五条血泪一线定律**：
     1. **把 KV-Cache 命中率视为生产 Agent 第一生命线指标**（在 Manus 的真实生产流量中，输入与输出 Token 比例高达 **100:1**，KV Cache 命中率直接决定单位经济模型能否盈利！）；
     2. **Mask, Don't Remove（掩码而非删改工具定义）**：动态增删工具会瞬间击穿整段前缀缓存；Manus 保持全部工具定义静态不变，仅在解码层通过响应前缀状态机约束当前步可选的工具名前缀（如 `browser_*` vs `shell_*`）；
     3. **Use the File System as Context**：把文件系统当作无限、持久化、可被 Agent 主动读写检索的外部内存，压缩时只需保留可无损恢复的文件路径/URL；
     4. **Manipulate Attention Through Recitation**：通过让 Agent 持续更新并把 `todo.md` 复述到上下文最末尾，把全局目标强行推进模型最高注意力的 Recency 区，彻底根治 50 步长任务跑偏；
     5. **Keep the Wrong Stuff In**：不要把工具报错和失败尝试悄悄抹掉——把精简后的失败观察留在上下文里，能让模型隐式更新后验分布，避免在同一条死胡同里反复打转。
4. **Zheng et al. (NeurIPS 2024) — *SGLang: Efficient Execution of Structured Language Model Programs***
   - **核心贡献**：提出 **RadixAttention**，将多轮 Agent、Few-Shot、思维树（Tree-of-Thoughts）的 KV 缓存复用统一到一棵自动维护的 LRU 前缀基数树上，在复杂 Agentic 工作负载中实现最高 **5×–6× 吞吐提升**。

#### 本地复现桥梁与跨章节知识导航

- **向前回溯底层基础**：精确 Token 计数依赖于 [bpe-tokenizer](/notes/00b-llm-from-scratch/bpe-tokenizer/) 的子词编码与中文/代码膨胀特性；前缀缓存的显存块管理建立在阶段 3 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) 与 [paged-attention](/notes/03-ai-infra-basics/paged-attention/) 之上。
- **横向贯通 Agent 运行时闭环**：本节直接为 [agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/) 提供 `COMPILING` 编译视图、承接 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 产出的大工具观测体，并为下一节点 [hybrid-memory](/notes/01-agent-infra-basics/hybrid-memory/) 划定「跨会话检索片段强制尾注入 + 独立 Token 预算上限」的硬边界。
- **向深打通推理系统压测**：在本地单卡启动开启 `--enable-prefix-caching` 的 vLLM 或 SGLang，将本节 Lab 1 生成的 10 轮反模式与规范编译轨迹直接回放并采集服务端 `prefix_cache_hit_rate` 与真实 TTFT 曲线，无缝衔接阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 的长程 KV 卸载与粘性路由压测。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 核心工程文 | Anthropic, *Effective Context Engineering for AI Agents* (2025) | Context Rot 与注意力预算、JIT 句柄加载、Tool Clearing + Compaction、外部笔记与 Sub-Agent 隔离 | [anthropic.com/engineering/effective-context-engineering-for-ai-agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) |
| 核心工程文 | Manus, *Context Engineering for AI Agents: Lessons from Building Manus* (2025) | 100:1 输入输出比与 KV Cache 第一指标、Mask-Don't-Remove 工具掩码、文件系统外存、`todo.md` 尾复述与保留失败轨迹 | [manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) |
| 经典论文 | Liu et al. (TACL 2024), *Lost in the Middle* | 长上下文 U 形召回退化曲线、首尾强注意力效应与双极排布原理 | [arxiv.org/abs/2307.03172](https://arxiv.org/abs/2307.03172) |
| 标杆源码 | `All-Hands-AI/OpenHands` & `shareAI-lab/learn-claude-code` | `ObservationMasking` / `AmortizedForgetting` / `LLMSummarizing` 滞回压缩管线、`v3_subagent` 隔离与 `v4` 尾部技能注入 | [github.com/All-Hands-AI/OpenHands](https://github.com/All-Hands-AI/OpenHands) / [github.com/shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) |
| 标杆源码 | `letta-ai/letta` & `sgl-project/sglang` | Core/Recall/Archival 内存分层与头部改写代价、`radix_cache.py` 前缀树匹配与工具停顿期 LRU 驱逐 | [github.com/letta-ai/letta](https://github.com/letta-ai/letta) / [github.com/sgl-project/sglang](https://github.com/sgl-project/sglang) |
| 本仓库衔接 | 跨阶段前置与下游章节 | Tokenizer / 记忆 / 底层 KV 缓存闭环 | [bpe-tokenizer](/notes/00b-llm-from-scratch/bpe-tokenizer/) · [hybrid-memory](/notes/01-agent-infra-basics/hybrid-memory/) · [paged-attention](/notes/03-ai-infra-basics/paged-attention/) · [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) |

---

## 5. 知识掌握清单
**L1：核心概念与第一性原理**
- [ ] 彻底落实「不可变 Append-Only 事件存储层」与「纯函数投影的编译视图层」架构分离，绝不原地篡改原始历史
- [ ] 理解多轮 Agent 的 $O(T^2)$ Prefill 账单放大规律、Context Rot 与 Lost-in-the-Middle 的 U 形召回退化规律
- [ ] 能写出完整的 7 分区上下文预算分配模型（$B_{\text{usable}} = W_{\max} - B_{\text{out}} - B_{\text{safety}}$），理解为何生产不能仅靠 `len // 4` 替代真实 Tokenizer

**L2：工程实现与故障治理**
- [ ] 掌握四条 Prefix Cache 友好编译铁律：静前动后、工具与 JSON 键确定性排序、85%→40% 滞回批压缩而非逐轮滑窗、首次入库即定型绝不回改旧消息
- [ ] 掌握大输出外置句柄完整工程闭环：超 4KB 内容寻址落盘 + 头尾预览卡片 + `grep_artifact` / `read_slice` $O(1)$ 精读 + `is_relative_to()` 路径穿越防御
- [ ] 能写出 UTF-8 字节安全与 JSON 结构包络安全截断器，彻底规避半截汉字崩溃与未闭合引号幻觉
- [ ] 掌握结构化 Compaction 模板设计，强制锁定四类高熵锚点（用户硬约束、精确路径行号、精确报错码与已证伪失败方案、已完成里程碑）

**L3：系统级优化与推理引擎协同**
- [ ] 深刻理解 16-token KV Block 链式前缀哈希与 SGLang Radix Tree 匹配机理，能手算相邻轮次块对齐前缀复用率 $\rho_t$ 及含 `1.25×` 写溢价的端到端成本模型
- [ ] 能编写前缀分叉定位脚本快速诊断线上 `cached_tokens == 0` 或缓存命中率锯齿震荡事故，并将静态前缀纯度与单调扩展不变量固化为 CI 门禁
- [ ] 理解 Manus「Mask-Don't-Remove 工具掩码」「`todo.md` 尾复述」与 OpenHands `ObservationMasking` / `AmortizedForgetting` 的底层取舍
- [ ] 理解多轮工具执行停顿期（Tool-Wait Pause）引发 SGLang/vLLM 显存 KV 被 LRU 驱逐的跨层瓶颈，并知道 CPU 卸载与粘性路由的演进方向

---

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node context-compiler` 验证（查看参考实现运行 `python scripts/run-labs.py --node context-compiler --mode solution --no-record`，生产故障演练运行 `python scripts/run-labs.py --node context-compiler --mode bugs`）。

### 6.1 Kata 接口设计契约与必过边界用例矩阵

`./labs/exercise.py` 中的全部导出符号及其测试套件强制校验的契约细节如下：

| 符号 / 方法签名 | 核心职责 | 必过边界用例与常见陷阱（对应 `test_correctness.py` & `bugs.py`） |
| :--- | :--- | :--- |
| `approx_tokens(text)` | 保守估算文本 Token 数（约 4 字符/token，最小为 1） | `"" -> 1`，`"abcd" -> 1`，`"abcde" -> 2`（严格等价 `max(1, (len(text) + 3) // 4)`） |
| `CompiledContext` | 编译结果数据类 | 包含 `messages`、`total_tokens`、`prefix_hash`、`artifact_store`、`dropped_count` 五个字段 |
| `ContextCompiler(max_tokens=400, externalize_threshold_chars=240)` | 初始化预算上限、外置字符阈值与句柄存储 `self.artifact_store` | 多次调用间保持 `artifact_store` 可查询 |
| `externalize_if_large(content)` | 超阈值内容内容寻址外置并返回紧凑预览 | ① 长度 `<= externalize_threshold_chars` 原样返回；② 超限时计算确定性句柄 `'art_' + sha256[:10]` 存入 `self.artifact_store`，返回包含句柄的短预览 |
| `read_artifact(handle, start=0, length=200)` | 按字符切片无损召回已外置内容 | ① 精确返回 `stored[start : start + length]`；② 句柄不存在时**必须抛出 `KeyError`** |
| `compile(system_prompt, history, *, dynamic_footer=None)` | 纯函数编译不可变历史为受预算约束的前缀稳定视图 | ① **绝不可原地修改调用方传入的 `history` 列表或内部字典**；② `messages[0]` 钉死静态 `system_prompt`，计算 16 位十六进制 `sha256` `prefix_hash`；③ 仅对 `role == "tool"` 的超长消息调用 `externalize_if_large()`；④ `dynamic_footer` 必须置于 `messages` 最尾部，确保跨轮 `prefix_hash` 100% 稳定；⑤ 总 Token 严守 `<= self.max_tokens`，优先保留最新轮次并精确上报 `dropped_count` |

### 6.2 Lab 1：真实 Tokenizer 预算编译器与 Prefix Cache 复用率实测

1. 在 `./labs/test_context_compiler.py` 中接入 `tiktoken`（或你本地模型对应的 HuggingFace `AutoTokenizer`），实现支持 16-token 块对齐统计的 `ContextCompiler`。
2. 模拟一个 10 轮 Agent 轨迹，跑三组对照实验：
   - **对照组 A（反模式）**：每轮在 System Prompt 顶部注入 `Current timestamp: {time.time()}`；
   - **对照组 B（滑窗模式）**：静态 System，但每轮用滑动窗口从历史头部弹掉最旧 1 条消息；
   - **实验组 C（规范编译）**：严格静前动后 + 只追加 + 高低水位（85% → 40%）批量压缩。
3. **预期指标**：输出 10 轮平均前缀复用率 $\bar{\rho}$ 与累计未缓存 Token：对照组 A 应接近 `0%`，对照组 B 仅命中 System 区（`< 25%`），实验组 C 在非压缩轮次应稳定 $\ge 80\%$，且没有任何一轮总 Token 超出 `usable_budget`。
4. **常见踩坑**：仅用字符数 `len(text) // 4` 估算中文或代码 Token 误差高达 2–3 倍，极易触发服务端 `context_length_exceeded`；务必接入真实 Tokenizer 并计入消息封装头余量。

### 6.3 Lab 2：大工具输出外置句柄中间件与分段读取闭环

1. 在 `./labs/artifact_middleware.py` 中封装大输出外置中间件：拦截任何 `> 4096 bytes` 的工具返回（构造一份 3000 行含 2 处隐蔽报错的模拟 `pytest` 日志），自动落盘到 `./labs/.artifacts/`，上下文仅保留前 20 行 + 后 20 行 + 句柄元数据。
2. 配套注册 `read_artifact_slice(handle, start_line, end_line)` 与 `grep_artifact(handle, pattern)` 两个只读工具，接入你的 FSM 循环让模型自行定位 3000 行日志第 1842 行的真实报错根因。
3. **预期验证**：全过程单轮 Prompt Token 保持在 4000 以内（对比裸灌日志节省 $> 80\%$ Token），且模型能精准读出第 1842 行报错并拒绝 `../` 路径穿越请求。
4. **常见踩坑**：未对 `handle` 做路径规范化校验导致 `read_artifact_slice("../../.env", 1, 20)` 泄密；必须用 `Path.resolve().is_relative_to(artifact_dir)` 硬拦截。

### 6.4 进阶挑战（Stretch Challenges）

1. **挑战 1（真实 vLLM/SGLang 实测打点）**：将 Lab 1 的三组 10 轮请求直接打向开启 `--enable-prefix-caching` 的本地单卡 vLLM 或 SGLang 服务，抓取真实 `TTFT`（ms）与引擎指标 `prefix_cache_hit_rate`，绘制三组策略的 10 轮 TTFT 折线对比图。
2. **挑战 2（实现 OpenHands 风格的可组合 `CondenserPipeline`）**：把「`ArtifactExternalizer` → `ObservationMaskingCondenser`（屏蔽 6 轮前的旧观测体）→ `AmortizedLLMSummarizer`（85% 滞回结构化锚点压缩）」串成可配置流水线，并在 30 轮合成排障轨迹上验证第 1 轮用户约束在第 30 轮依然 100% 留存。
3. **挑战 3（多格式边界安全截断器）**：扩展 `ArtifactExternalizer` 自动嗅探工具返回的载荷类型（JSON 数组/对象、CSV 表格、Python Traceback 日志、Minified 单行文本），分别输出合法的结构化预览卡片，并用基于属性的模糊测试（Property-Based Testing）验证任意中英文与 Emoji 负载均 0 崩溃、0 损坏 JSON 语法。

---

## 7. 过关自检题（含折叠参考要点）

1. **【L1 · 缓存机理】为什么在多轮 Agent 循环里，给 System Prompt 开头加上 `Current time: 11:32:05` 会让多轮推理的 TTFT 和成本成倍上升？在 Anthropic Prompt Caching 上为什么甚至可能出现“开了缓存比不开还贵”的反直觉现象？**

<details>
<summary>参考思路与关键要点</summary>

- **链式块哈希雪崩**：Transformer 的 Causal Mask 决定了位置 $i$ 的 KV 状态依赖所有前缀 $0 \dots i-1$。推理引擎按 $B = 16$ tokens 分块计算链式哈希 $h_m = \text{Hash}(h_{m-1}, \text{tokens}[mB:(m+1)B])$。索引 0 附近每秒变化的时间戳直接使 $h_0$ 失配，级联导致后续全部数万 Token（工具定义 + 多轮历史）KV Cache 100% 失效，每轮被迫全量重算 Prefill。
- **`1.25×` 缓存写溢价倒挂**：Anthropic 5 分钟 Prompt Caching 的缓存写入单价为基准输入价的 `1.25×`，缓存读为 `0.10×`。若头部时间戳让缓存读命中率归零，系统相当于每轮都在花 `1.25×` 价格往缓存里写一份下一轮永远读不到的废数据，导致账单反而比关掉缓存**暴涨 25%**！
- **解法**：把动态时间、请求 ID、RAG 片段统一移至最新消息尾部 `[DYNAMIC_FOOTER]`，或将日期粗化为静态 `YYYY-MM-DD`。

</details>

2. **【L1 · 压缩策略对比】为什么「每轮从历史头部 `pop` 掉最旧 1 条消息」的滑动窗口策略，在多轮 Agent 里反而比「等到 85% 水位一次性压缩到 40%」更慢更贵？**

<details>
<summary>参考思路与关键要点</summary>

- **每轮前移彻底摧毁历史前缀缓存**：逐轮从头部淘汰消息会让紧跟在 System + Tools 后面的整段历史起始位置每轮都左移错位，导致对话历史部分的 Prefix KV Cache 命中率归零（每轮只能复用 System + Tools）。正如第 3.2 节基准实测所示，Mode B（滑窗）虽总输入更少，但未缓存 Prefill Token（2,387）反比保留 2.4× 更多上下文的 Mode C（1,787）**高出 33.6%**。
- **滞回批压缩（Hysteresis Batch Compaction）**：允许历史纯 Append-Only 追加直到触及 85% 高水位，一次性压缩回 40% 低水位。仅在跨越阈值那一轮刷新摘要前缀；两次压缩之间的连续 6–12 轮均享受 85%–95% 的高前缀复用率，同时通过结构化摘要保住早期用户约束。

</details>

3. **【L2 · 架构解耦】为什么要坚持「原始事件历史只追加，发给模型的上下文是编译投影」？如果直接原地删改 `messages` 数组会带来哪三类工程灾难？**

<details>
<summary>参考思路与关键要点</summary>

- **事后归因盲区**：原地截断或覆盖后，原始日志丢失了真实完整工具输出和早期轮次，任务出错时无法分辨是「模型推理错误」还是「编译器把关键报错行裁没了」。
- **丧失离线回放与 A/B 评估能力**：评估不同压缩阈值、不同摘要模板或新模型时，必须基于同一份完整不可变原始轨迹重新运行 `compile()`；原地破坏历史会使线上采集的宝贵轨迹彻底失去回归评测价值。
- **隐蔽击穿 Prefix Cache**：如果代码在运行中途原地修改早期 `messages[k]`（如事后截断 3 轮前的工具结果），会瞬间破坏从该位置往后的全部已缓存 KV Prefix。

</details>

4. **【L2 · 摘要防失忆】做上下文摘要压缩（Compaction）时，最容易丢掉哪类信息导致 Agent 陷入“原地打转”？结合 Manus 工程经验说明如何同时防丢锚点与防目标跑偏？**

<details>
<summary>参考思路与关键要点</summary>

- **最易丢失的四类高熵锚点**：① 精确坐标（文件路径、函数名、精确报错行号、外置 Artifact 句柄）；② **负样本经验**（已经尝试过且失败的补丁与失败原因——丢掉它模型立刻会重复犯同一错误）；③ 用户隐性硬约束（如“不要改公开 API 签名”）；④ 已通过的里程碑状态。
- **双保险防范策略**：
  1. **强 Schema 结构化摘要 + 保留失败轨迹**：废弃泛泛的“请总结以上对话”，强制摘要按固定槽位抽取 `user_constraints`、`verified_locations`、`exact_errors_and_failed_attempts`、`completed_steps`，并在活跃窗口中保留精简报错轨迹（Manus 的 *Keep the Wrong Stuff In* 原则）；
  2. **尾部复述全局目标（Recitation）**：利用 Lost-in-the-Middle 的尾部强注意力效应，把持续更新的 `todo.md` / 当前子目标清单放置在对话最末尾，既不污染静态前缀缓存，又能在 50+ 步长任务中牢牢锁住注意力不跑偏。

</details>

5. **【L2 · 外置检索与安全】当工具输出 5000 行日志被外置到 `.artifacts/` 句柄后，除了提供按行号切片读取工具，为什么通常还要配一个 `grep_artifact` 工具？接口实现上必须堵死什么高危安全漏洞？**

<details>
<summary>参考思路与关键要点</summary>

- **$O(L) \to O(1)$ 定位效率**：如果只给按行号翻页的 `read_artifact_slice(handle, start, end)`，每次读 100 行最坏需要 50 轮线性盲扫才能撞见报错行，消耗的步数和累计 Prefill 反而超过直接读日志。配上 `grep_artifact(handle, pattern, context_lines=3)` 后，模型 1 轮正则即可定位精确行号，再 1 轮切片精读上下文，将探索步数压至常数级 $O(1)$。
- **路径穿越漏洞（Path Traversal）**：若模型幻觉或被 Prompt Injection 诱导传入 `handle="../../.env"` 或绝对路径 `"/etc/passwd"`，直接字符串拼接 `artifact_dir / handle` 会导致宿主敏感凭据泄漏。必须执行规范化路径校验：`target = (artifact_dir / handle).resolve()` 并硬断言 `target.is_relative_to(artifact_dir.resolve())` 且 `target.is_file()`。

</details>

6. **【L3 · 定量计算与排障诊断】某 20 轮 Coding Agent 静态前缀（System + Tools）为 6,000 tokens，每轮增量（助手输出 300 + 工具输出 900）为 1,200 tokens，定价：未缓存输入 \$3.00/1M，缓存读 \$0.30/1M，缓存写 \$3.75/1M（`1.25×`），输出 \$15.00/1M。(a) 计算「静态前缀稳定（首轮预热命中 6,000，此后全部 Append-Only）」vs「头部误加时间戳（0% 命中，且开启了 `cache_control` 持续无效写）」两者的 20 轮总输入费用比；(b) 若你的 SGLang 监控显示前缀命中率呈 `92% → 14% → 89% → 12%` 规律性每两轮骤降一次，最可能的两类根因是什么？怎么最快定位？**

<details>
<summary>参考思路与关键要点</summary>

- **(a) 精确成本手算**：
  - 第 $t$ 轮输入长度 $L_t = 6,000 + (t - 1) \times 1,200$（$t = 1 \dots 20$，首轮 6,000，第 20 轮 28,800）。
  - 20 轮累计总输入 Token：

    $$
    \sum_{t=1}^{20} L_t = \frac{20 \times (6,000 + 28,800)}{2} = 348,000\text{ tokens}
    $$

  - **反模式（0% 命中 + 误开 `1.25×` 缓存写）**：全部 348,000 tokens 按 \$3.75/1M 计费：

    $$
    C_{\text{bad}} = 348,000 \times \mathrm{USD}\,3.75 / 10^6 = \mathbf{\mathrm{USD}\,1.3050}
    $$

    （即便不开缓存按基准 \$3.00/1M 计费也要 $\mathrm{USD}\,1.0440$）。
  - **规范编译（Append-Only，首轮静态前缀 6,000 命中热缓存，每轮仅新增 1,200 写缓存，其余全读缓存）**：
    - 20 轮累计新写入缓存 Token（第 2–20 轮各写 1,200，共 19 次）：$19 \times 1,200 = 22,800$ tokens $\implies 22,800 \times \mathrm{USD}\,3.75 / 10^6 = \mathrm{USD}\,0.0855$；
    - 20 轮累计缓存读 Token：$348,000 - 22,800 = 325,200$ tokens（平均命中率 **93.45%**）$\implies 325,200 \times \mathrm{USD}\,0.30 / 10^6 = \mathrm{USD}\,0.09756$；
    - 总输入费用：$C_{\text{opt}} = \mathrm{USD}\,0.0855 + \mathrm{USD}\,0.09756 = \mathbf{\mathrm{USD}\,0.1831}$！
  - **费用比**：反模式是规范编译的 **7.13×**（对比不开缓存也是 **5.70×**），仅 20 轮输入就多烧 \$1.12！
- **(b) 锯齿震荡（92% → 14% → 89% → 12%）排障定位**：
  - **高频根因 1（多副本无亲和轮询负载均衡）**：集群部署了 2 台 SGLang Worker 节点，前端 LB 采用 Round-Robin 轮询——奇数轮落在 Node A、偶数轮落在 Node B，或每两轮切换一次节点导致本地显存 Radix Tree 失配；
  - **高频根因 2（低阈值频繁回改历史 / 隔轮动态切换工具子集）**：例如按轮次交替注入不同 RAG/工具列表到前缀靠前位置，或滞回高/低水位设得过于接近（如 85%→80%）导致隔一轮就触发一次 Compaction 刷新前缀。
  - **最快定位手法**：先按 `worker_pod_id` 分组看单轮请求是否跨节点漂移；若在同一节点内震荡，立刻抓相邻两轮 `prompt_token_ids` 跑 `diagnose_token_prefix_drop()` 找到精确分叉 Block 下标——分叉在 Block 0 说明污染了 System，在 Zone 2 说明工具列表变动，在历史中段说明存在原地回改旧消息或过密压缩。

</details>

7. **【Staff 级系统设计 · 三连追问链（3-Turn Follow-Up Chain）】你负责为一个 10,000 DAU、平均每会话 50 轮的自主 Coding Agent 平台设计上下文编译与推理协同架构，底层采用云端 Claude API 与自托管多机 SGLang 集群混布。**
   - **追问 1（动态 MCP 工具集 vs 前缀缓存不变量）**：平台接入了 120 个租户 MCP 工具，全塞进 Zone 2 会吃掉 28,000 tokens；但如果每轮用语义检索动态替换 Top-10 工具列表，又会每轮击穿 Prefix Cache 导致费用暴涨。你怎么打破这个两难死结？
   - **追问 2（工具执行 15 秒停顿期的 KV 显存驱逐）**：用户在自托管 SGLang 集群上跑 `cargo test` 耗时 15 秒，前端 `ContextCompiler` 前缀 100% 稳定，但测试跑完发起下一轮请求时 `cached_tokens` 仍然经常掉回 20%。根因是什么？如何在系统架构层根治？
   - **追问 3（多分支并行探索的零冲突编译与可审计回放）**：为提升难题解决率，架构升级为“第 10 轮后分叉出 3 条并行 Sub-Agent 探索分支，择优合并回主干”。如何设计 Event Store、外置 Artifact 与 Radix Tree 共享方案，做到 3 条分支共享前 10 轮 KV 计算、互不污染且支持确定性离线重放？

<details>
<summary>参考思路与关键要点（Staff-Level 三连深度拆解）</summary>

- **追问 1 解答（元工具间接发现 + 状态机解码掩码 + 工具池分桶）**：
  1. **静态元工具极简前缀（Meta-Tool Pattern，云端+自部署通用）**：Zone 2 永远只注册 6–8 个极简核心工具（含 `search_tools(query)` 与 `call_mcp_tool(tool_name, args_json)` 或按需 `load_tool_spec(name)`），将前缀永久锁定在 ~2,500 tokens；当模型需要冷门 MCP 工具时，查出的工具 Schema 作为 `tool_result` **追加到对话尾部**而非修改 Zone 2，100% 保护历史 Prefix Cache；
  2. **自托管集群进阶方案（Manus Mask-Don't-Remove）**：对高频固定的 30 个核心工具始终保留在静态 Zone 2 绝不增删，仅在 SGLang/vLLM 侧依据 Agent 当前 FSM 阶段（如 `READ_ONLY_PLAN` vs `APPLY_EDIT`）通过 Constrained Decoding 掩码屏蔽禁止调用的工具名前缀，做到**零前缀变动 + 强工具权限隔离**；
  3. **租户固定工具集分桶**：对重度依赖同一组 MCP 的项目空间，按 `workspace_id` 在会话创建时一次性冻结并按名排序工具清单，整个 50 轮生命周期内严禁中途热增删。

- **追问 2 解答（Tool-Wait Pause 显存 LRU 驱逐治理）**：
  1. **根因诊断**：SGLang 在第 $t$ 轮生成 `tool_calls` 结束后即释放该请求在 Radix Tree 上的 `lock_ref` 引用计数，KV 页进入 GPU HBM LRU 淘汰队列。在 15 秒的 `cargo test` 空窗期内，同卡上其他并发用户的 Prefill/Decode 请求迅速把这批 25K Token 的冷 KV 页挤出显存；
  2. **三层系统级根治方案**：
     - **L7 路由层（Prefix-Aware Sticky Routing）**：推理网关按 `session_id` / 前缀哈希做一致性粘性路由（如 SGLang Router / vLLM Production Stack），确保 15 秒后回来的第 $t+1$ 轮精准打回原 GPU 节点；
     - **二级内存卸载层（HBM → Host DRAM / NVMe KV Offload）**：接入 SGLang HiCache / LMCache / Mooncake，当活跃 Agent 会话的 KV 页因显存压力被 HBM 淘汰时，通过 PCIe DMA 异步换出到大容量 Host DRAM（单机 1–2 TB 可存数百个长程会话 KV）；15 秒后请求归来时从 DRAM 以 ~30–50 GB/s 回加载，比全量重算 25K Prefill 快 **4×–8×**；
     - **调度感知提示（Tool-Wait TTL Hint）**：Agent Runtime 在发出预计耗时 10–30 秒的异步工具调用时，在请求头附带 `X-KV-Keepalive-Hint: 20s`，让推理引擎优先淘汰已完成会话而非处于短暂停顿期的活跃 Agent 会话。

- **追问 3 解答（DAG 事件树 + 内容寻址 Artifact + Radix Fork 共享）**：
  1. **DAG 事件存储（Parent-Pointer Event DAG）**：将线性 Event Store 升级为类似 Git Commit 的不可变有向无环图，每条事件记录 `(event_id, parent_id, branch_id, payload)`。第 10 轮分叉出 `branch_A/B/C` 时，三条分支的起点共同指向同一个 `parent_id = evt_10`，天然零拷贝共享前 10 轮事件且物理隔离；
  2. **Radix Tree 零重算前缀共享**：将 `branch_A/B/C` 通过粘性路由发往**同一 SGLang Worker 节点**——由于三条分支编译出的前 10 轮 Token 序列字节级 100% 相同，SGLang `RadixCache` 会把前 10 轮 KV 页作为共享父节点，3 条分支并发探索时直接 **0 重算复用**前 10 轮 KV 显存（显存占用仅增长增量部分而非 $3\times$）；
  3. **内容寻址 Artifact 与主干收敛**：3 条分支产生的大日志按 SHA-256 存入统一只读对象存储（天然去重）；评审器选出胜出分支 `branch_B` 后，仅将 `branch_B` 的精简结论（或 `evt_10 -> branch_B_tip` 路径）合并入主干，失败分支的原始 DAG 节点原样归档供离线 RL/评估回放，既不污染主干上下文，又满足 100% 确定性审计追踪。

</details>
