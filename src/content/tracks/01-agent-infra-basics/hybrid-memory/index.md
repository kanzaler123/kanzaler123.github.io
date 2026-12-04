---
id: hybrid-memory
title: 混合检索与跨会话记忆
titleEn: Hybrid Retrieval & Memory
stage: 记忆整合层
stageEn: Memory & Harness
stageOrder: 3
order: 1
prereqs: [context-compiler]
crossPrereqs: []
status: todo
deliverable: 用 SQLite FTS5 + 本地向量 + RRF 搭建混合记忆库，在 30 题自建集量化对比 Recall@5
---

# 混合检索与跨会话记忆

> **核心定位**：单次会话的 Context Window 再大，也装不下千万行代码仓库、团队运维手册以及跨天的用户偏好与历史经验。不靠黑盒 RAG 框架，从零亲手搭建一套<strong>「SQLite FTS5 稀疏检索 + 本地向量稠密检索 + RRF 倒数排名融合 + 四层记忆与冲突消解治理」</strong>的无黑盒混合引擎，才能彻底看透 Agent Memory 与检索召回的真实数学边界、系统瓶颈与生产故障模式。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：只靠关键词搜容易错过“换种说法”的笔记，只靠语义向量搜又常漏掉精确报错码；把两路结果按名次合并（RRF），再把过时的旧笔记标上作废，Agent 才能又准又稳地翻记忆。
- **生活类比**：找一份技术资料，图书管理员 A 只按书名精确编号查（像 BM25，搜 `ERR_4092` 百发百中），管理员 B 懂行话能听懂你的大白话描述（像向量检索，听懂“显存碎了”就是 `PagedAttention`）。让他们各自交出 Top-5 榜单，谁在两张榜单上综合名次靠前（RRF 投票）就优先拿给模型看！
- **极简可跑玩具（15 行体验“BM25 排名 + 向量排名 → RRF 无参融合”）**：

```python
bm25_rank = ["doc_err_4092", "doc_paged_kv", "doc_docker"]
dense_rank = ["doc_semantic_gpu", "doc_paged_kv", "doc_err_4092"]

def rrf_merge(list_a: list[str], list_b: list[str], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for lst in (list_a, list_b):
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])

for doc, score in rrf_merge(bm25_rank, dense_rank):
    print(f"{doc:<18} -> RRF={score:.5f}")
```

- **进入本节前记住这 3 个词**：
  1. **稀疏 + 稠密双路召回**：SQLite FTS5（BM25）专打精确报错码与符号，余弦向量专打同义改写与概念查询。
  2. **倒数排名融合（RRF）**：不比原始分数的绝对大小，只按两路排名的 $1/(60+\text{rank})$ 相加，免调权且双路共识自然登顶。
  3. **冲突覆盖（Superseding）**：新偏好或新规范入库时软作废旧记录，防止过时结论反复被召回带偏模型。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 真实工程后果 |
| :--- | :--- | :--- |
| **误区 1**：“把文档硬切成 500 字送进最新的 Dense Embedding 模型 + 向量库，语义理解够强就能覆盖一切查询。” | 稠密向量在预训练对比学习中主动压缩表层字面差异，且受 BPE 子词切分与嵌入空间各向异性锥体影响，对低频精确标识符（`ERR_CUDA_700`、`OOM-137`、SKU 编码、UUID、私有函数名、RPC 错误码 `-32602`）区分度极低。 | 代码库与运维排障场景中，纯 Dense 向量检索在精确符号查询上的 `Recall@5` 常跌至 **0%–25%**，模型把 `ERR_CUDA_719` 当成 `ERR_CUDA_700` 给出错误修法。 |
| **误区 2**：“把 BM25 分数和余弦相似度各自做 Min-Max 归一化后再按 `0.5 * norm(bm25) + 0.5 * norm(cos)` 加权，比只看排名的 RRF 保留了更多分数信息。” | 候选集级 Min-Max 归一化在跨查询时极度脆弱：当一条语义查询完全没有精确词命中、BM25 仅返回噪声分数 `[0.11, 0.34]` 时，Min-Max 依然把噪声最高分强行拉伸为 `1.000`，直接压垮真实的 `0.86` 向量命中；而余弦相似度又扎堆在 `[0.65, 0.85]`，极微小波动被放大数倍。 | 线上一旦切换文档语料或 Embedding 模型版本，精心调参的线性权重瞬间失效，召回率大幅震荡；基于序数的 **RRF** 严格满足单调变换不变性，免校准即可稳定超越线性加权。 |
| **误区 3**：“长期记忆库只需要不断 Append 追加写入，靠向量检索和模型自己的理解力，自然会采信更新的那一条。” | 向量相似度对时间戳与版本状态**完全盲视**。旧规则（如“Python 统一用 conda 管理”）往往比新规则（如“团队全面迁移至 uv”）包含更多用户旧习惯里的字面词，在双路检索中反排第 1；且只改主表状态而忘删 FTS5 倒排项会留下幽灵命中。 | 形成**跨会话记忆污染（Memory Poisoning）**：几周后模型在超过半数新会话里持续复用已废弃的端口、旧 API 与历史上试错失败的命令。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

许多团队上线 Agent 记忆与知识检索时，直接采用“固定 500 字硬切 → 调一次 Embedding → 扔进向量库 → 召回 Top-5 拼进 Prompt”的流水线，在真实工程流量下很快会遭遇六类可量化的系统级翻车：

1. **纯向量检索在精确符号上的结构性盲区**：当你搜索精确报错码 `CUDA_ERROR_ILLEGAL_ADDRESS` / `ERR_CUDA_700` / `OOM-137`、配置项 `kv_block_size`、函数名 `compile_messages`、工单号或版本号 `v2.11.1` 时，通用 Embedding 模型会把语义相近却完全无关的段落排在前面（实测精确符号子集 `Recall@5` 常低于 **20%–35%**），召回率反而不如一条毫秒级的 BM25 倒排查询。
2. **纯关键词检索在同义改写与跨语言上的零命中**：用户问「上次怎么解决显存碎片问题的？」，而团队笔记里写的是「通过 PagedAttention 分块管理 KV 缓存」。字面交集为空，BM25 直接返回空集（`Recall@5 = 0%`）。
3. **切片断章取义（Contextless Chunks）击穿召回天花板**：按固定 500 字符硬切代码或 Markdown 文档，一个切片里只有“该参数默认值为 16，超过后会触发 OOM”，却彻底丢失了“它属于哪个文件、哪一节、针对哪个框架”。Anthropic 公开实测显示，仅消除切片失语（结合 Contextual Header + BM25 + Rerank）就能将 Top-20 检索失败率从 **5.7%** 压低至 **1.9%**（降幅 **67%**）。
4. **记忆库幻觉污染（Memory Poisoning）与版本冲突**：不加门禁地把 Agent 每轮试错过程、错误假设和过期配置原样追加进长期记忆。实测中，只要同一主题下存在未作废的旧配置记录，多轮对话的规范遵循准确率会随时间滑坡 **30%–55%**，模型反复被自己的历史错误锚定带偏。
5. **多租户后过滤饥饿（Post-Filter Starvation）与越权泄露**：先在全局向量库取 Top-20 再按 `tenant_id` 或 `project_id` 过滤，若某小租户数据仅占全库 0.5%，全局 Top-20 过滤后大概率剩 **0 条结果**；若忘记在 FTS5 与向量两路同时注入强制命名空间谓词，更会造成灾难性的跨租户记忆泄露。
6. **非前缀 RAG 块击穿推理引擎 Prefix Cache**：即使召回 100% 精准，若把动态变化的 Top-5 检索切片拼进 System Prompt 头部，每轮都会导致整个会话历史 Prefix KV Cache 失效（详见 [context-compiler](/notes/01-agent-infra-basics/context-compiler/)）；即使放在尾部，跨不同查询高频复用的 4K–16K 检索文档块因前置排列不同，也会让传统 Prefix Caching 命中率归零，推高 **2–3× TTFT**。

生产级混合检索与记忆引擎必须打通<strong>「写路径治理（结构切片 + 语境前缀 + 写入门禁 + 冲突消解状态机）」</strong>与<strong>「读路径漏斗（命名空间预过滤 + 稀疏/稠密双路召回 + RRF 融合 + 时间衰减与精排 + 尾预算注入）」</strong>：

```mermaid
flowchart LR
    subgraph WritePath["Write Path (Offline Docs & Verified Agent Episodes)"]
        Raw["Raw Docs / Code / Verified Turns"] --> Chunk["Structure-Aware Chunking (AST / Heading + Context Header)"]
        Chunk --> Gate["Write Gate & Conflict Resolver (ADD / UPDATE / DELETE / NOOP)"]
        Gate --> Tx["Atomic SQLite Transaction (Active Flag + superseded_by Tombstone)"]
    end

    Tx --> FTS["SQLite FTS5 Index (BM25 + CJK Pre-Tokenizer)"]
    Tx --> Vec["Dense Vector Store (NumPy BLAS / HNSW Index)"]

    subgraph ReadPath["Read Path (Scoped Hybrid Retrieval Funnel)"]
        Q["User / Agent Query + tenant_id"] --> Scope["Mandatory Pre-Filter (tenant_id & active=1)"]
        Scope --> FTS
        Scope --> Vec
        FTS --> RRF["RRF Fusion: sum 1 / (k + rank_i), k=60"]
        Vec --> RRF
        RRF --> Decay["Kind-Aware Time Decay + Cross-Encoder Rerank (Top-20 -> Top-5)"]
        Decay --> Budget["Token-Budgeted Tail Injection (<=15% Window) -> ContextCompiler"]
    end
```

## 2. 核心原理深挖

### 2.1 四层 Agent 记忆分类学与多租户命名空间隔离

借鉴认知心理学（Tulving 记忆系统模型）与现代 OS 分层存储设计，生产级 Agent 记忆绝不能把对话原文、用户偏好、排障复盘和操作 SOP 全混进同一张表，而应清晰划分为**四层正交记忆**：

| 记忆层级 | 认知类比与存储内容 | 存储介质与延迟目标 | 可变性与冲突策略 | 时间衰减 $\lambda$ | 典型读写触发时机 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Working Memory（工作记忆）** | 当前会话的活跃上下文窗口（System + 活跃消息 + 外置句柄指针） | 进程内存 + 推理引擎 GPU KV Cache（$0\text{ ms}$ 检索） | 每轮由 `ContextCompiler` 纯函数重新投影与压窗 | 极高（会话结束即回收） | 每轮 LLM 推理前编译、每轮观测后追加 |
| **2. Episodic Memory（情景记忆）** | 过往具体任务的结构化经验复盘（`[时间/环境/根因/已验证修复/反模式]`） | SQLite FTS5 + Dense 向量索引（$< 20\text{ ms}$） | 追加为主，同类故障新复盘可叠加权重，失败探索需蒸馏为 `[ANTI-PATTERN]` | 中等（半衰期 $t_{1/2} \approx 30\text{--}90\text{ 天}$） | 任务终态验收通过后异步沉淀；遇到相似报错时检索 |
| **3. Semantic Memory（语义/事实记忆）** | 跨会话持久的用户偏好、团队硬规范、架构事实、领域术语表 | SQLite 主表 + 向量 + 可选实体图（$< 20\text{ ms}$） | **唯一真值（Single Source of Truth）**：冲突必走 `UPDATE / superseded_by` 软归档 | 极低（$\lambda \approx 0$，仅因显式变更失效） | 检测到明确偏好/规范变更时写入；新会话启动或相关查询召回 |
| **4. Procedural Memory（程序/技能记忆）** | 可复用的多步操作 SOP、代码模板、工具组合配方、领域 Skill 指令 | 版本化 Markdown/YAML + FTS5/意图索引（$< 10\text{ ms}$） | 版本化演进（Git / Semantic Version），经成功轨迹评估后晋升 | 极低（仅随工具/API 契约升级淘汰） | 任务类型命中触发条件时按需尾注入（参考 `learn-claude-code` `v4` Skills） |

**多租户命名空间隔离（Multi-Tenant Namespace Isolation）硬纪律**：
在企业多用户、多仓库环境中，一条记忆记录的归属必须由强类型复合作用域键 `(tenant_id, project_id, user_id, scope)` 锚定，其中 `scope ∈ {"session", "project", "user", "org_shared"}`：
- **SQLite FTS5 侧强制 JOIN 预过滤**：永远不要单独查询 `memories_fts` 取完 `LIMIT 20` 再在 Python 层按 `tenant_id` 过滤，而必须在 SQL 内与主表 `memories` 做等值连接：`WHERE memories_fts MATCH ? AND m.tenant_id = ? AND m.namespace IN (?, 'org_shared') AND m.active = 1`，并在主表建立复合索引 `CREATE INDEX idx_mem_scope ON memories(tenant_id, namespace, active, kind)`。
- **稠密向量侧强制作用域切片**：本地小规模引擎（$< 10\text{ 万}$）先按 `WHERE tenant_id = ? AND active = 1` 取出对应租户行再做点积（若单租户仅数千条，比全库扫还快一个数量级）；大规模 HNSW 向量库（如 Qdrant / pgvector）必须使用 **Filtered HNSW / Partition-per-Tenant**，杜绝全局 Top-K 后过滤导致的“小租户召回归零”。

### 2.2 结构感知切片与 Contextual Retrieval（决定召回天花板的第一步）

检索系统的准确率上限，往往不是被 Embedding 模型维数决定的，而是被**切片（Chunking）边界与语境完整度**决定的：

1. **结构感知切分（Structure-Aware Chunking）**：
   - **Markdown / 技术手册**：严禁按固定 500 字符在句子或代码块中间一刀切。应构建标题栈状态机，按 `# / ## / ###` 边界切分，确保每个代码块（` ```...``` `）与 Markdown 表格作为原子块不被腰斩；若单节超过目标上限（如 450–600 tokens），才在段落边界按 10%–15% overlap 二次切分，并为每个子切片自动继承完整面包屑路径 `[Doc: hybrid-memory.md > 2.3 BM25 数学解剖]`。
   - **源代码文件**：使用 `tree-sitter` 或 Python `ast` 按顶层 `class` / `def` / `async def` 边界切分，保留函数签名、装饰器、所属类名与关键 import 依赖。
   - **Small-to-Big（父子切片索引）**：用较小的子切片（150–250 tokens）做精准向量与 BM25 匹配，命中后回查其所属的父切片（600–1000 tokens）送给 LLM，兼顾“小切片高信噪比”与“大切片完整语境”。
2. **Contextual Retrieval（上下文前缀补全）**：
   - **核心缺陷**：即便按标题切分，某一段切片仍可能只写着“将其从 16 调大至 32 后吞吐下降 18%”，缺失主语（什么参数？在哪个组件？）。
   - **解决方案**：在入库索引前，将完整文档（利用 Prompt Caching 复用前缀）与当前切片送给轻量模型生成 40–80 字语境说明（例如：`[语境: 本文讨论 vLLM PagedAttention 中 kv_block_size 参数对显存碎片与吞吐的影响]`），将其与原切片拼接后**同时喂给 BM25 倒排索引与 Dense Embedding 模型**。
   - **定量收益与成本摊销**：Anthropic 官方在代码库、财报、论文等 5 类基准上的实测表明：纯 Dense Embedding 的 Top-20 检索失败率为 **5.7%**；引入 Contextual Embeddings 后降至 **3.7%**（降幅 35%）；再叠加上下文 BM25（Contextual BM25 + RRF）降至 **2.9%**（降幅 49%）；最后叠加 Cross-Encoder Rerank 降至 **1.9%**（总降幅 **67%**）。由于整篇源文档作为静态前缀命中 Prompt Cache，生成每百万文档 Token 的语境前缀成本仅约 **\$1.02**，是一次性离线建库极高 ROI 的优化。

### 2.3 稀疏检索 BM25 数学解剖与稠密向量的精确符号盲区

#### ① BM25 的完整概率公式与参数物理意义

BM25（Best Matching 25，源自 Robertson & Sparck Jones 的 2-Poisson 概率检索模型）对查询词集合 $q = \{t_1, \dots, t_m\}$ 与文档 $d$ 的相关性打分定义为：

$$
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}
$$

其中逆文档频率（Robertson-Sparck Jones 平滑形式，保证对常见词非负）为：

$$
\text{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5} + 1\right)
$$

深入拆解每一项的系统行为：
- **罕见词杠杆 $\text{IDF}(t)$**：$N$ 为总文档数，$n(t)$ 为包含词项 $t$ 的文档数。在 $N=10,000$ 篇技术文档中，停用词/高频词 `"memory"` 若出现在 $n(t)=3,000$ 篇文档中，其 $\text{IDF} \approx \ln(3.33) \approx 1.20$；而精确错误码 `"OOM-137"` 若仅出现在 $n(t)=3$ 篇文档中，其 $\text{IDF} = \ln\left(\frac{9997.5}{3.5} + 1\right) \approx 7.96$——**单次命中就拥有高频词 6.6 倍的区分权重！**
- **词频非线性饱和 $k_1 \in [1.2, 2.0]$**：普通 TF-IDF 对词频线性计分，容易被“关键字堆砌”的垃圾文档刷榜。BM25 的词频因子满足当 $f(t, d) \to \infty$ 时存在严格上界 $k_1 + 1$（当 $k_1 = 1.2$ 时上限为 $2.2$）：同一文档里出现 1 次得 $1.0$，出现 3 次得 $1.57$，出现 50 次也不过 $2.15$，有效抑制长日志里重复刷屏的同一错误行霸榜。
- **文档长度归一化 $b \in [0, 1]$**：当 $|d| > \text{avgdl}$ 时，分母增大，对冗长文档施加惩罚（防止 2000 字大杂烩文档仅靠字多碰巧撞中所有词）；当 $b = 0$ 时完全关闭长度惩罚，典型默认值 $b = 0.75$（代码切片或短记忆条目可适当下调至 $b = 0.5$）。
- **SQLite FTS5 实现细节与三大陷阱**：
  1. **负号排序约定**：SQLite FTS5 内置 `bm25(table)` **返回负数（越小越相关，例如 `-14.82` 比 `-4.15` 更相关）**，因此 SQL 必须写 **`ORDER BY bm25(docs_fts) ASC`**！写反成 `DESC` 会把最不相关的文档排在最前面。
  2. **多列加权**：FTS5 支持 `bm25(docs_fts, 0.0, 2.0, 1.0)` 对标题列赋予 2× 权重、正文列 1× 权重（`UNINDEXED` 列权重填 `0.0`）。
  3. **FTS5 语法字符注入崩溃**：直接把用户输入 `code: -32602` 或 `C++ std::vector` 传给 `MATCH ?`，FTS5 解析器会把 `-32602` 误解析为 `NOT column 32602`、把 `code:` 解析为列限定符，直接抛出 `sqlite3.OperationalError`！生产代码必须先经正则提取有效 Token，再对每个词严格双引号转义并用 `OR` 连接：`"code" OR "32602"`（或保留负号词组 `"-32602"` 配合自定义分词）。

#### ② 为什么 Dense Embedding 必然在精确标识符上失效？

理解为什么不能“只靠更好的 Embedding 模型解决一切”，需要直面 Transformer 双塔编码器的三个底层物理约束：
1. **子词切碎（Subword Fragmentation）**：BPE / WordPiece 词表不会收录你公司的私有错误码、工单号或变量名。`ERR_CUDA_700` 会被拆成 `["ERR", "_", "CU", "DA", "_", "700"]`，与 `ERR_CUDA_719` 共享前 5/6 个子词 Token！池化（Mean / CLS Pooling）后，两个截然不同的致命错误向量余弦相似度常高达 **$0.92+$**。
2. **表征各向异性锥体（Anisotropy / Narrow Cone）**：经对比学习（InfoNCE）训练的稠密嵌入并非均匀分布在超球面上，而是高度坍缩在一个狭小圆锥内——同一技术领域的任意两段毫不相干文本，其余弦相似度往往挤在 **$[0.62, 0.84]$** 的极窄区间内，导致细微字面差异被淹没在背景余弦噪底中。
3. **语义泛化目标与字面精确性的内在张力**：Embedding 的训练目标是把“显存不足”“OOM”“CUDA out of memory”拉近，这意味着它**按设计**就会弱化单个字符/数字位的变化。试图靠调大向量维度去硬记百万个 SKU/错误码，本质上是在用有损连续压缩器去做哈希表的活。

#### ③ SQLite FTS5 中文（CJK）分词陷阱与双端预分词策略

SQLite FTS5 默认分词器 `unicode61` 仅把空白符与标点视为词边界。英文有天然空格，而连续中文句子 `"如何解决显存碎片问题"` 会被 `unicode61` 整体当成 **1 个长度为 10 的巨型 Token** 写入倒排表——用户搜索 `"显存碎片"` 时倒排表里根本没有这个词，命中数为 **0**！

工程上针对中英混合技术文档有三种落地策略：

| 分词方案 | 实现机制 | 精确英文符号保留 | 中文短词/子串召回 | 索引体积倍率 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 A：双端混合正则预分词（零依赖）** | 入库与查询双端执行 `re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text)` 空格拼接后送入 `unicode61` | 100% 完整保留 `CUDA_ERROR_700`、`kv_block_size` | 单字全覆盖，配合 BM25 IDF 自然聚合词组 | ~1.2× | **零外部依赖标准库基线**（本节 Kata 与 `solution.py` 采用） |
| **方案 B：`jieba` 搜索引擎模式 + ASCII 保护** | 中文段走 `jieba.cut_for_search`，英文/数字/下划线标识符原样保留不切碎 | 100% 保留，且可加领域词典（`显存碎片`、`上下文编译`） | 词粒度极准，BM25 IDF 噪声远低于单字 | ~1.4× | **生产级中文技术库首选**（$< 10\text{ 万}$ 切片） |
| **方案 C：FTS5 原生 `tokenize='trigram'`** | 对所有文本滑动 3 字符切片建倒排 | 3 字符以上子串可精确匹配（支持模糊中缀匹配） | **致命短板：$< 3$ 字中文查询（如 `"缓存"`、`"熔断"`）直接失效**，需降级 `LIKE` | ~2.8–3.5× | 仅适合长代码标识符中缀搜索，不建议单独用于中文问答 |

### 2.4 稠密向量检索与 HNSW 近似最近邻（Recall-Latency-Memory 三难权衡）

当文档切片通过 Bi-Encoder 映射为 $L_2$ 归一化向量 $\mathbf{v} \in \mathbb{R}^D$（$\|\mathbf{v}\|_2 = 1$）后，余弦相似度退化为一次高效的点积运算 $\cos(\mathbf{v}_q, \mathbf{v}_d) = \mathbf{v}_q^\top \mathbf{v}_d$。

#### ① 暴力线性扫描何时够用？量化拐点计算

很多团队在只有 5,000 条记忆切片时就急着部署 Kubernetes + 分布式向量集群，这是典型的过度架构。用第一性原理算一笔带宽账：
- 假设语料规模 $N = 10,000$ 条，维度 $D = 512$，FP32 存储占用仅 $10,000 \times 512 \times 4\text{ B} \approx \mathbf{20.5\text{ MB}}$（FP16 仅 **10.2 MB**），完全常驻进程内存甚至 CPU L3 缓存！
- 一次查询矩阵-向量乘 $\mathbf{M}_{N \times D} \cdot \mathbf{v}_q$ 共需 $2 N D \approx 1.02 \times 10^7$ 次浮点运算、读取 $20.5\text{ MB}$ 内存。在现代服务器/桌面 CPU（内存带宽 $\ge 40\text{ GB/s}$，OpenBLAS/AVX2 SIMD）下，`numpy` 精确暴力扫描耗时仅为 **$0.8\text{--}2.0\text{ ms}$**，且召回率是 **100.0% 精确最近邻（Exact NN）**，零近似损失、零建图内存开销！
- **真正需要引入 ANN（HNSW）的拐点**：当 $N$ 突破 **$10^5\text{--}10^6$** 或并发 QPS $> 100$、单次线性扫描超过 $25\text{--}30\text{ ms}$ 时，复杂度才成为瓶颈，此时引入 **HNSW（Hierarchical Navigable Small World）** 将查询复杂度从 $O(N \cdot D)$ 压缩至 $O(\log N \cdot D)$。

#### ② HNSW 分层小世界图核心机制与三大参数

HNSW 把一维概率跳表（Skip List）的思想推广到高维邻近图：
- **指数衰减层级采样**：每个新插入向量按概率分配最高层级 $l = \lfloor -\ln(\text{uniform}(0, 1)) \cdot m_L \rfloor$（其中 $m_L = 1 / \ln(M)$）。绝大多数节点只落在第 0 层，极少数“高速公路枢纽节点”向上延伸到高层。
- **两阶段贪心路由**：查询时从最高层的固定入口点出发，在每一层做贪心最近邻跳跃（`ef = 1`），快速跨越全局语义空间；到达第 0 层后，开启宽度为 `efSearch` 的动态优先队列精搜，返回 Top-$K$。
- **三参数 Recall-Latency-Memory 权衡**：
  - **`M`（每节点最大双向连接数，典型 `16–32`）**：第 0 层上限 $M_{\max 0} = 2M$。每增一倍，图邻接表内存翻倍，高维召回提升但写入变慢。每节点图结构额外内存约为 $(M_{\max 0} + \sum_{l \ge 1} M \cdot P(\text{level} \ge l)) \times 4\text{ B} \approx 2.2 M \times 4\text{ B}$（`M=16` 时约 $140\text{ B/node}$）。
  - **`efConstruction`（建图候选队列宽度，典型 `100–200`）**：越大图质量越高、后期查询更快，仅影响离线构建/写入耗时，不影响内存。
  - **`efSearch`（查询候选队列宽度，典型 `64–256`，必须 $\ge K$）**：在线调节 Recall vs Latency 的主旋钮，查询延迟与 `efSearch` 近似呈线性正比。

#### ③ 百万级向量内存账本与量化压缩（FP32 vs SQ8 vs BQ）

对于 $N = 1,000,000$ 条、$D = 1024$ 维向量（$M = 16$，每节点 HNSW 图拓扑约 $140\text{ B}$）：

| 向量表示与量化方式 | 单向量字节数 | 1M 向量纯数据内存 | 1M + HNSW($M=16$) 总内存 | Recall@10 相对损益 | 典型工程定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32（原始浮点）** | $4,096\text{ B}$ | `4.10 GB` | `~4.24 GB` | 基准 `100%` | 精度上限、$< 50\text{ 万}$ 规模默认 |
| **FP16 / BF16** | $2,048\text{ B}$ | `2.05 GB` | `~2.19 GB` | `< 0.1%` 损失 | 性价比极高的无损内存减半 |
| **SQ8（标量 int8 量化）** | $1,024\text{ B}$ | `1.02 GB` | `~1.16 GB` | `0.3%–1.0%` 损失（精排重打分可补回） | **百万级生产默认首选**（内存降 4×，SIMD 加速 2–3×） |
| **BQ（1-bit 二值量化 + 过采样重算）** | $128\text{ B}$ | `0.13 GB` | `~0.27 GB` | 仅粗召降 5%–10%，配合 4× 过采样 FP16 重算可恢复至 `98%+` | 千万至亿级高维向量（$D \ge 1024$）极致省内存方案 |

### 2.5 倒数排名融合（RRF）的尺度不变性证明与 Cross-Encoder 精排漏斗

#### ① 为什么 RRF 在数学上碾压朴素线性加权与 Min-Max 归一化？

给定 $m$ 个异构检索通道（如 $m=2$：BM25 与 Dense），每路输出候选文档的严格序数排名 $r_i(d) \in \{1, 2, \dots, C\}$（未进入该路候选集则贡献 $0$），**Reciprocal Rank Fusion（RRF，Cormack et al., SIGIR 2009）** 定义融合得分为：

$$
\text{RRF}(d) = \sum_{i=1}^{m} \frac{w_i}{k + r_i(d)}, \qquad \text{默认 } w_i = 1,\; k = 60
$$

从数学性质上看，RRF 具备三条令生产系统极度省心的不变量：
1. **严格单调变换不变性（Scale & Distribution Invariance）**：对第 $i$ 路检索器原始分数 $s_i(d)$ 施加任意严格单调递增函数 $g_i(\cdot)$（例如切换 Embedding 模型温度、更换 BM25 的 $k_1$ 或更改 IDF 底数），排名 $r_i(d)$ 完全不变，因此 $\text{RRF}(d)$ **纹丝不动**。反观线性融合 $\alpha s_{\text{BM25}} + (1-\alpha) s_{\text{cos}}$，一旦语料平均长度变化导致 BM25 分值翻倍，最优 $\alpha$ 立即漂移。
2. **抗单路异常值（Outlier Immunity）**：Min-Max 归一化将分母设为 $\max(s) - \min(s)$。只要候选集里混入一篇超高分文档（或一条毫无匹配度的全噪声查询），其余所有文档的归一化分数就会被剧烈压缩或虚高拉伸；而 RRF 的每一项严格落在有界区间 $\left[\frac{1}{k+C},\; \frac{1}{k+1}\right]$ 内，单个极端高分永远无法破坏另一路的表决权。
3. **平滑常数 $k = 60$ 的共识奖励机制**：
   - 若文档 $d_{\text{both}}$ 在两路同时排第 5，得分为 $\frac{1}{65} + \frac{1}{65} = \mathbf{0.030769}$；
   - 若文档 $d_{\text{single}}$ 只在单路排第 1 而另一路完全落榜，得分为 $\frac{1}{61} + 0 = \mathbf{0.016393}$；
   - 两路中上游共识得分几乎是单路冠军的 **1.88 倍**！同时，将 $k$ 从 `10` 调到 `60`，降低了第 1 名与第 2 名之间的悬殊落差（$k=10$ 时 $\frac{1}{11} - \frac{1}{12} = 0.0076$ 占比 8.3%；$k=60$ 时 $\frac{1}{61} - \frac{1}{62} = 0.00026$ 占比仅 1.6%），防止单路偶然抖动主导最终排序。

#### ② 工业级三阶段检索漏斗：Bi-Encoder + BM25 → RRF → Cross-Encoder 精排

RRF 极快（$< 0.2\text{ ms}$）且召回极稳，但它只看排名，无法理解查询与文档之间的细粒度否定词、版本限定与条件逻辑（例如“未拆封可退” vs “拆封不可退”）。因此生产系统普遍采用三阶段漏斗：

| 架构层级 | 输入交互机制 | 在线计算复杂度 | 细粒度语义理解 | 典型延迟预算（$N=10^5$） | 工程角色 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bi-Encoder（双塔稠密）** | Query 与 Doc 独立编码，离线存向量，在线仅点积 | $O(\log N \cdot D)$（HNSW） | 中（向量瓶颈丢失词间交叉） | `3–8 ms` | 粗召语义 Top-50 |
| **BM25（倒排稀疏）** | 精确词项倒排表求交 + IDF/TF-Length 打分 | $O(|q| \cdot \bar{L}_{\text{post}})$ | 零泛化，但精确符号 100% 锐利 | `1–4 ms` | 粗召符号 Top-50 |
| **ColBERT（晚期交互）** | 离线存每 Token 向量，在线算 MaxSim $\sum_i \max_j \mathbf{q}_i^\top \mathbf{d}_j$ | $O(K \cdot |q| \cdot |d|)$ | 较高（词级匹配，但索引体积膨胀 10–20×） | `10–20 ms` | 中等规模高精度单阶段/替代粗召 |
| **Cross-Encoder（交叉精排）** | `[CLS] query [SEP] doc` 拼接后过完整 Transformer Self-Attention | $O(K \cdot (|q|+|d|)^2)$，无法离线缓存 | **极高**（精确捕捉否定、条件、代码逻辑） | `25–50 ms`（$K=20$，BGE-Reranker/MiniLM GPU） | 对 RRF Top-20 精排输出最终 Top-5 |

### 2.6 记忆写入治理：冲突消解状态机（ADD/UPDATE/DELETE/NOOP）、时间衰减与尾注入预算

长期记忆与静态文档库最大的本质区别在于：**文档库近似只读，而 Agent 记忆库是持续演化的可变状态机**。如果缺乏写入治理，召回引擎越强，把陈旧错误喂给模型的速度就越快。

1. **写入门禁（Write Gating）**：
   - 严禁在 Agent 每一次 Tool Call 中间步骤落盘长期记忆。仅在**任务终态验收通过**（如单测 PASS、用户显式确认）或**显式偏好声明**时触发后台异步记忆提取器；
   - 失败轨迹若要入库，必须经反思蒸馏转化为显式反模式结构：`[ANTI-PATTERN] 不要使用 X（原因：触发 Y 错误）-> [VERIFIED FIX] 改为 Z`，绝不原样存储错误命令。
2. **四态冲突消解状态机（`ADD / UPDATE / DELETE / NOOP`）**：
   - 新提取的原子事实 $f_{\text{new}}$ 入库前，先以 $f_{\text{new}}$ 作为查询检索同作用域 `(tenant_id, namespace)` 下最相近的 Top-5 既有活跃记忆 $\{m_1, \dots, m_5\}$；
   - 交由轻量结构化决策器输出确定性动作：
     - **`ADD`**：全新正交事实 → 原子事务插入 `memories` 与 `memories_fts`；
     - **`UPDATE`**：事实细化或版本更迭（如 `conda -> uv`、`端口 5432 -> 6432`）→ 事务内插入新记录 `m_new`，将旧记录标记 **`active = 0, superseded_by = m_new`**（保留完整审计血缘不物理硬删！），并**同步 `DELETE FROM memories_fts WHERE id = m_old`** 彻底清除倒排幽灵项；
     - **`DELETE`**：用户明确撤回或事实已被证实错误 → 标记 `active = 0, superseded_by = '__DELETED__'` 并同步删 FTS5；
     - **`NOOP`**：语义完全重复 → 零写入，仅可选刷新 `last_verified_at` 时间戳。
3. **分类型时间衰减加权（Kind-Aware Time Decay）**：
   在 RRF 之后、最终截断之前，对情景记忆（Episodic）叠加温和的指数时间衰减，而对稳定语义事实（Semantic）和有效 SOP（Procedural）关闭衰减：

   $$
   S_{\text{final}}(d) = \text{RRF}(d) \cdot \left( (1 - \alpha_{\text{rec}}) + \alpha_{\text{rec}} \cdot e^{-\lambda_{\text{kind}} \cdot \Delta t_d} \right), \qquad \lambda_{\text{kind}} = \frac{\ln 2}{t_{1/2,\;\text{kind}}}
   $$

   其中 $\alpha_{\text{rec}} \in [0.15, 0.30]$ 控制时效性占比（设置残余下界 $1 - \alpha_{\text{rec}}$，确保一篇极其精准的经典老故障复盘不会因为超过半年就被彻底清零）；典型配置：Semantic 设 $\lambda = 0$（永不自动过期），Episodic 设半衰期 $t_{1/2} = 45\text{ 天}$（$\lambda \approx 0.0154\text{ day}^{-1}$）。
4. **独立 Token 预算与尾部注入纪律**：
   进入 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 时，检索到的记忆块必须遵守两条铁律：① 设独立硬预算上限（典型 $\le 15\%$ 可用上下文窗口，如 32K 窗口内不超过 `1,500–2,500 tokens`），超出按最终得分逐块截断而非硬砍半句话；② **严格注入动态消息尾部**（当前轮次的用户指令附近或工具结果区），**严禁拼进 System Prompt 头部**，防止每轮检索结果微调击穿推理引擎的 Prefix KV Cache。

### 2.7 全过程手算推演（Worked Numerical Walkthrough）：BM25 + Dense + RRF（k=60）精准召回 `OOM-137`

为了彻底看穿 BM25、余弦向量、Min-Max 线性融合与 RRF ($k=60$) 在真实排障查询中的数学差异，下面我们在一个 $N = 10,000$ 篇运维知识库（平均文档长度 $\text{avgdl} = 120$ tokens，$k_1 = 1.2,\; b = 0.75$）中，手工逐项推演查询：

> **查询 $q$**：`"容器退出码 OOM-137 导致推理服务重启怎么排查"`

#### 第一步：手算精确报错码 `OOM-137` 在 BM25 中的压倒性贡献

假设精准报错码 `OOM-137` 在 10,000 篇文档中仅出现在 $n(t) = 3$ 篇文档中。在文档 `D2_exact_oom137`（长度 $|d| = 96$ tokens）中，`OOM-137` 出现了 $f(t, d) = 2$ 次：

1. **计算逆文档频率 $\text{IDF}(\text{OOM-137})$**：

   $$
   \text{IDF}(\text{OOM-137}) = \ln\left(\frac{10000 - 3 + 0.5}{3 + 0.5} + 1\right) = \ln(2856.4286 + 1) = \ln(2857.4286) \approx \mathbf{7.9577}
   $$

2. **计算长度归一化后的饱和词频因子**：

   $$
   \text{DL\_norm} = 1 - 0.75 + 0.75 \times \frac{96}{120} = 0.25 + 0.60 = 0.85
   $$

   $$
   \text{TF\_sat} = \frac{2 \times (1.2 + 1)}{2 + 1.2 \times 0.85} = \frac{4.4}{2 + 1.02} = \frac{4.4}{3.02} \approx \mathbf{1.4570}
   $$

3. **单一项 `OOM-137` 的 BM25 贡献**：

   $$
   \text{BM25}_{\text{OOM-137}}(D2) = 7.9577 \times 1.4570 \approx \mathbf{11.5940}
   $$

   再加上 `"退出码"`、`"容器"` 等辅助词的贡献约 `3.23`，`D2` 总 BM25 得分飙升至 **`14.82`**，毫无悬念稳居 **BM25 #1**！

#### 第二步：5 篇候选文档在双路召回、Min-Max 线性加权与 RRF（$k=60$）中的完整对决

| 候选文档 ID | 文档内容摘要 | BM25 原始分（排名） | Dense 余弦分（排名） | 朴素 Min-Max `0.5/0.5`（排名） | RRF ($k=60$) 计算式与终值（排名） | Cross-Encoder 精排分（终排） |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **`D1_true_runbook`**（**真实完整答案**） | 排查推理 Pod 退出码 `OOM-137` 触发容器重启：核对 cgroup `memory.max` 与 vLLM `gpu-memory-utilization` | `13.40` (**#2**) | `0.838` (**#2**) | $0.5(0.9042)+0.5(0.8829)=\mathbf{0.8935}$ (#1) | $\frac{1}{60+2} + \frac{1}{60+2} = 0.016129 + 0.016129 = \mathbf{0.032258}$ (**#1**) | **`0.96`** (**#1**) |
| **`D2_exact_oom137`**（**纯精确码手册**） | Linux 退出码 `OOM-137`（SIGKILL 128+9）底层内核 OOM Killer `dmesg` 诊断命令 | `14.82` (**#1**) | `0.691` (**#12**) | $0.5(1.0000)+0.5(0.2207)=\mathbf{0.6104}$ (#3) | $\frac{1}{60+1} + \frac{1}{60+12} = 0.016393 + 0.013889 = \mathbf{0.030282}$ (**#3**) | **`0.91`** (**#2**) |
| **`D3_generic_mem`**（**泛化内存文档，无 `OOM-137`**） | 推理服务内存持续上涨与容器频繁重启通用指南：排查堆泄漏与 GC 周期 | `4.15` (**#9**) | `0.864` (**#1**) | $0.5(0.2800)+0.5(1.0000)=\mathbf{0.6400}$ (#2) | $\frac{1}{60+9} + \frac{1}{60+1} = 0.014493 + 0.016393 = \mathbf{0.030886}$ (**#2**) | `0.38` (#4) |
| **`D4_jvm_137_old`**（旧 Java 工单） | 历史工单：Java 容器 `OOM-137` 由 `-Xmx` 超出限制引起 | `8.90` (**#3**) | `0.642` (**#18**) | $0.5(0.6005)+0.5(0.0000)=\mathbf{0.3003}$ (#5) | $\frac{1}{60+3} + \frac{1}{60+18} = 0.015873 + 0.012821 = \mathbf{0.028694}$ (**#4**) | `0.54` (#3) |
| **`D5_restart_pol`**（纯语义噪音） | `systemd Restart=always` 与 Docker restart policy 重启策略对比 | `0.00` (**落榜**) | `0.805` (**#3**) | $0.5(0.0000)+0.5(0.7342)=\mathbf{0.3671}$ (#4) | $0 + \frac{1}{60+3} = \mathbf{0.015873}$ (**#5**) | `0.11` (#5) |

#### 第三步：从这 5 组数字中读出 4 条关键系统洞察

1. **纯向量检索的致命翻车**：如果只跑 Dense 向量取 Top-5，泛化综述 `D3_generic_mem`（`0.864`）霸占 #1，纯重启策略噪音 `D5_restart_pol`（`0.805`）冲进 #3，而最硬核的底层内核诊断手册 `D2_exact_oom137` 掉到了 **#12**——直接跌出 Top-5，模型完全不知道 `137 = 128 + 9 (SIGKILL)` 且应该查 `dmesg`！
2. **RRF 免校准推举双路共识登顶 #1**：不用调任何分数映射参数，RRF ($k=60$) 自动将同时在 BM25 (#2) 与 Dense (#2) 表现优异的真实主答案 `D1_true_runbook` 以 **`0.032258`** 稳推至 **#1**，压过单路向量冠军 `D3`（`0.030886`）与单路 BM25 冠军 `D2`（`0.030282`）；同时将 `D2_exact_oom137` 从向量 #12 一把拉回 **#3**，把纯语义噪音 `D5_restart_pol` 断崖式压到 #5（`0.015873`，仅为双路共识的一半！）。
3. **直面朴素 Min-Max 的脆性陷阱**：上表里 Min-Max 看似也把 `D1` 排在了 #1，但那完全是因为本例恰好存在高分 BM25 命中。只要换一条**无精确符号的纯语义查询**（例如 `"如何缓解长对话显存碎片"`），BM25 全表最高分只是偶然撞中 `"如何"` 的噪声分 `0.42`，Min-Max 仍会把 `0.42` 强行归一化为 **`1.0000`**，导致随机噪声文档在 `0.5/0.5` 混合中反超语义相似度 `0.85` 的真答案！而 RRF 对单路落榜项严格给 `0`、且对跨模态尺度漂移完全免疫。
4. **精确理解对称 RRF 的微妙边界与 Cross-Encoder 的终极收口**：仔细对比 `D2_exact_oom137`（BM25 #1 + Dense #12 → `0.030282`）与 `D3_generic_mem`（BM25 #9 + Dense #1 → `0.030886`）——在无权对称 RRF ($w_{\text{BM25}} = w_{\text{Dense}} = 1$) 下，因为 $9 < 12$，`D3` 仍以 `0.000604` 的微弱优势暂排 `D2` 之前。这精准解释了为什么工业界要采用 **“RRF 粗融取 Top-20 → Cross-Encoder 精排取 Top-5”**：Cross-Encoder 在全注意力层中一眼识别出查询硬性要求 `OOM-137`，立刻将 `D1`（`0.96`）与 `D2`（`0.91`）锁定前两名，把缺失精确报错码的泛化文档 `D3`（`0.38`）压至第 4！

### 2.8 生产架构选型决策树与定量对比

选择记忆与检索存储引擎时，切忌“一上来就拉起三套分布式组件”。应根据**语料切片规模、多租户隔离要求、跨会话事实演化复杂度与运维预算**按拐点演进：

```mermaid
flowchart TD
    Start["Start: Design Agent Hybrid Memory & Retrieval"] --> Q1{"Corpus Size & Concurrency?"}
    Q1 -->|"< 100K chunks & Single-Node / CLI / Edge"| S1["SQLite FTS5 + Local NumPy Cosine + RRF (Zero Ops, Single .db File)"]
    Q1 -->|"100K - 5M chunks & SaaS Multi-Tenant"| Q2{"Already Running PostgreSQL?"}
    Q1 -->|"> 5M chunks or > 200 QPS Dedicated Search"| S3["Dedicated Dual-Engine: Qdrant / Milvus (HNSW+SQ8) + ES / OpenSearch (BM25) + RRF"]
    Q2 -->|"Yes (Strong ACID + RBAC JOIN)"| S2["PostgreSQL Stack: pgvector (HNSW) + pg_search / BM25 + SQL Pre-Filter"]
    Q2 -->|"No / Need Native Hybrid Prefetch & Quantization"| S3
    S1 --> Q3{"Need Multi-Hop Entity Evolution & Auto Conflict Resolution?"}
    S2 --> Q3
    S3 --> Q3
    Q3 -->|"Yes (Long-Lived User/Org Memory)"| S4["Add Async Governance Layer: Mem0-Style ADD/UPDATE/DELETE + Optional Graph / Letta Memory Blocks"]
    Q3 -->|"No (Mostly Docs + Simple Superseded Facts)"| S5["Keep Lightweight Write Gate + superseded_by Tombstone + Periodic Eval CI"]
```

| 维度 | SQLite FTS5 + 本地向量 + RRF | PostgreSQL (`pgvector` + BM25) | 专用双引擎（Qdrant / Milvus + ES） | 记忆治理/图谱层（Mem0 / Letta / GraphRAG） |
| :--- | :--- | :--- | :--- | :--- |
| **最佳语料拐点** | $10^2 \text{--} 10^5$ 切片 | $10^5 \text{--} 5 \times 10^6$ 切片 | $5 \times 10^6 \text{--} 10^9+$ 切片 | 叠加于前三者之上（治理 $10^3 \text{--} 10^7$ 活跃事实） |
| **典型 P95 查询延迟** | `2–18 ms`（$N \le 5\text{ 万}$ 内存点积） | `15–45 ms`（HNSW + 预过滤） | `10–35 ms`（原生分片 + 量化 SIMD） | 读路径 $+5\text{--}30\text{ ms}$（图跳查）；写路径异步 `500–1500 ms`（LLM 消解） |
| **1M×1024d 内存估算** | 不适用（超单机线性拐点） | `~4.5 GB` (FP32) / `~2.3 GB` (halfvec) | `~1.2 GB` (SQ8) / `~0.3 GB` (BQ+mmap) | 依赖底层向量库 + 图存储边表 |
| **双索引 ACID 一致性** | **极强**（单事务原子双写主表与 FTS5） | **极强**（同一 PG 事务提交，零孤儿索引） | **弱（最终一致）**（需 Outbox/CDC 补偿防双引擎漂移） | 需事务表 + 异步幂等重试队列防实体悬挂 |
| **多租户隔离安全性** | SQL `WHERE tenant_id = ?` 预过滤 | 行级安全策略（RLS）+ 分区/预过滤 | Payload Index Cardinality 自适应预过滤 / Tenant Sharding | 强绑定 `user_id / agent_id / org_id` 作用域 |
| **中文 CJK 支持** | 需双端预分词（正则 / `jieba`） | `pg_jieba` / `zhparser` / `pg_search` | ES `ik` / `smartcn` + Qdrant Sparse SPLADE/BM25 | 依赖底层检索 + 多语言 LLM 事实抽取 |
| **运维复杂度与典型月费** | **极低（\$0，单文件）** | 低–中（复用现有 RDS，\$50–\$300/月） | 中–高（独立集群监控扩缩容，\$300–\$2,000+/月） | 额外异步小模型抽取调用费（约 \$0.0005–\$0.002/轮） |

### 2.9 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：纯 Dense Embedding RAG 在精确错误码与函数名查询上 `Recall@5` 跌至 `0%`

- **① 事故现象与日志**：某研发团队上线内部“代码仓 + 运维排障 Agent”，底层采用主流 1024 维商业 Embedding + 向量库。上线第一周，工程师在群里高频吐槽：“查具体报错码和函数名几乎全在胡说！” 抽查线上 Trace 日志如下：

```text
[TRACE run_id=8f3a2] query="线上推理服务报 ERR_CUDA_700 且函数 compile_prefix_view_v2 抛异常怎么修"
[VECTOR_TOP5]
  #1 doc_4412 (cos=0.871): "CUDA_ERROR_LAUNCH_FAILED (719) 常见核函数越界排查指南"
  #2 doc_1093 (cos=0.864): "如何优化 compile_messages 上下文编译吞吐"
  #3 doc_8821 (cos=0.859): "GPU 显存不足与驱动版本不匹配通用排障流程"
  #4 doc_3015 (cos=0.848): "CUDA 错误码分类概述（同步与异步错误）"
  #5 doc_9102 (cos=0.841): "vLLM 推理服务启动参数最佳实践"
[GOLD_DOC] doc_7749 ("ERR_CUDA_700: CUDA_ERROR_ILLEGAL_ADDRESS in compile_prefix_view_v2") -> Vector Rank: #34 (cos=0.782) -> Recall@5 = 0.0!
```

- **② 底层根因链**：
  1. `ERR_CUDA_700` 与 `ERR_CUDA_719` 经 BPE 切分后绝大部分子词相同，高维向量被压缩到同一个“CUDA 运行时报错”语义簇中；
  2. 私有函数名 `compile_prefix_view_v2` 未出现在 Embedding 模型预训练语料中，被切碎后与高频文档 `compile_messages` 发生语义混淆；
  3. 架构上缺失 BM25 精确稀疏通道，导致拥有极高 IDF（$\text{IDF} > 8.0$）的黄金锚点符号彻底丧失区分度。
- **③ 一线诊断脚本（分桶暴露符号盲区与余弦方差坍缩）**：

```python
import statistics
# 对评测集拆分 exact_symbol 与 semantic 两桶，快速定位纯向量盲区
def diagnose_blindspot(eval_cases, search_fn, embed_fn):
    for bucket in ("exact_symbol", "semantic"):
        recalls, cos_spreads = [], []
        for q, gold_ids in eval_cases[bucket]:
            hits = search_fn(q, top_k=5)
            recalls.append(len(set(h.doc_id for h in hits) & gold_ids) / len(gold_ids))
            scores = [h.raw_cosine for h in hits]
            if len(scores) >= 2:
                cos_spreads.append(max(scores) - min(scores))
        print(f"[{bucket:12s}] Recall@5={statistics.mean(recalls):.3f} | Top5 cos spread={statistics.mean(cos_spreads):.4f}")
# 事故现场输出：[exact_symbol] Recall@5=0.133 | Top5 cos spread=0.0281  <-- 严重坍缩！
```

- **④ 生产修复与防回归 CI 门禁**：
  - 接入 SQLite FTS5 BM25（或 Qdrant/ES 稀疏路）+ RRF ($k=60$) 双路融合，并对 RRF Top-20 加配 Cross-Encoder 精排，事故后 `exact_symbol` 桶 `Recall@5` 从 **13.3% 跃升至 93.3%**；
  - **CI 门禁**：在 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 中强制拆分 `exact_symbol`（至少 15 题，含报错码/函数名/端口号/负号错误码）与 `semantic`（至少 15 题）两套评测集，要求双桶 `Recall@5` 同时达标（如 $\ge 0.90$ / $\ge 0.85$）方可合并检索改动。

#### 事故 2：SQLite FTS5 默认 `unicode61` 致中文召回全线归零 + 特殊标点查询触发 500 崩溃

- **① 事故现象与日志**：团队按网上教程把 SQLite FTS5 接入桌面 Coding Agent，英文测试全过，一发给国内开发者使用立刻爆发两类工单：

```text
[CASE A] query="怎么排查显存碎片导致的延迟抖动"
  -> SQL: SELECT id FROM memories_fts WHERE memories_fts MATCH '"怎么排查显存碎片导致的延迟抖动"'
  -> BM25 hits: [] (0 rows! 尽管库内明确存有 "通过 PagedAttention 解决显存碎片问题")

[CASE B] query="MCP tools/call 返回 code: -32602 怎么修"
  -> SQL: SELECT id FROM memories_fts WHERE memories_fts MATCH 'MCP tools/call 返回 code: -32602 怎么修'
  -> CRASH: sqlite3.OperationalError: fts5: syntax error near "/"  (若去掉斜杠则报 no such column: code / 32602)
```

- **② 底层根因链**：
  1. FTS5 默认 `tokenize='unicode61'` 仅按空白与标点切分，未对中文做分词；倒排词典里存的是整段无空格长串 `"解决显存碎片问题"`，任意子串均无法匹配；
  2. 用户原始 query 未经清洗转义直接拼进 `MATCH ?`，触发了 FTS5 布尔查询 DSL 的保留语法（`/` 语法错、`:` 被当列名前缀、`-` 被当 `NOT` 算子）。
- **③ 一线诊断命令（直查 FTS5 真实倒排词典 `fts5vocab`）**：

```sql
-- 在 sqlite3 命令行中挂载只读词典虚表，3 秒抓出“整句中文巨型 Token”
CREATE VIRTUAL TABLE temp.v_terms USING fts5vocab(memories_fts, row);
SELECT term, doc, cnt FROM temp.v_terms ORDER BY length(term) DESC LIMIT 10;
-- 异常现场输出：
-- term                                     | doc | cnt
-- 通过PagedAttention解决显存碎片问题提高吞吐 |  1  |  1   <-- 实锤！整句变成了一个词！
```

- **④ 生产修复与防回归 CI 门禁**：
  - 建立统一的 `_tokenize_for_fts()` 预处理管线（零依赖方案按 `[A-Za-z0-9_]+|[\u4e00-\u9fff]` 空格切分；中文生产环境用 `jieba.cut_for_search` + ASCII 标识符保护），并在入库与查询双端调用同一函数；
  - 查询侧永远将每个清洗后的 Token 包裹双引号并以 `OR` 连接（`"MCP" OR "32602" OR "显" OR "存"`），绝不把原始用户输入直接送进 `MATCH`；
  - **CI 门禁**：单元测试强制覆盖脏字符集（`-32602`、`std::vector<int>`、`foo/bar:baz`、`a"b*c`）和纯中文子串查询，且通过 `fts5vocab` 断言倒排表中不存在长度 $> 12$ 的连续汉字 Token。

#### 事故 3：追加式长期记忆缺乏冲突覆盖与 FTS5 同步清理，过期配置持续毒化生产 Agent

- **① 事故现象与日志**：基础设施团队将数据库只读代理端口从 `5432` 迁移至 PgBouncer `6432`，并把 Python 依赖管理从 `conda` 统一迁至 `uv`。团队向记忆库写入了两条新规范，但接下来两周内，Agent 在 **68%** 的新排障会话里依然输出 `conda activate` 与直连 `5432` 的脚本：

```text
[TRACE run_id=c91e0] query="连一下线上只读库查慢查询，顺便用 conda 建个分析环境"
[HYBRID_TOP3]
  #1 mem_0041 (2025-11-02, active=1): "只读库直连 5432 端口，Python 统一用 conda 管理依赖。"  rrf=0.03226
  #2 mem_0388 (2026-03-18, active=1): "团队已全面迁移至 uv 与 PgBouncer 6432 端口。"        rrf=0.02985
[AGENT_OUTPUT] "好的，先执行 conda activate analytics 再 psql -p 5432 ..."  <-- 生产连接被防火墙拒连！
```

- **② 底层根因链**：
  1. 记忆库采用纯 Append-Only 写入，新记录 `mem_0388` 入库时没有走冲突检测与 `supersedes_id` 软作废；
  2. 由于用户在提问中习惯性提到了旧词 `"conda"`，旧记忆 `mem_0041` 在 BM25 上拿了 #1、向量上拿了 #2，反而凭借双路共识打败了不含 `"conda"` 字面的新真值 `mem_0388`；
  3. 后续另一名工程师尝试热修，只执行了 `UPDATE memories SET active = 0 WHERE id = 'mem_0041'`，却忘了 `DELETE FROM memories_fts WHERE id = 'mem_0041'`，导致 FTS5 倒排表膨胀且 `LIMIT 20` 候选槽位持续被已作废的幽灵记录占满！
- **③ 一线诊断脚本（审计主表与 FTS5 幽灵差集 + 活跃冲突簇）**：

```sql
-- 1. 抓出主表已失效但仍残留在 FTS5 倒排表中的“幽灵索引”（正常应严格为 0 行）
SELECT f.id FROM memories_fts f
LEFT JOIN memories m ON m.id = f.id
WHERE m.id IS NULL OR m.active = 0;

-- 2. 巡检同租户、同主题下存在多条活跃 Semantic 事实的潜在冲突组
SELECT tenant_id, context_header, COUNT(*) AS active_cnt
FROM memories
WHERE kind = 'semantic' AND active = 1
GROUP BY tenant_id, context_header
HAVING active_cnt > 1;
```

- **④ 生产修复与防回归 CI 门禁**：
  - 所有 Semantic 偏好/规范变更必须经由单一事务内的原子 `upsert(..., supersedes_id=old_id)`（上游由 `ADD/UPDATE/DELETE/NOOP` 冲突消解器判定），同步将旧记录置 `active = 0, superseded_by = new_id` 并从 `memories_fts` 删除；
  - 对外提供 `audit_lineage(mem_id)` 随时回溯历史版本，兼顾“检索零污染”与“变更可审计”；
  - **CI 门禁**：强制运行 `test_superseding_deactivates_stale_memory`（确保即使用户拿旧词 `"conda"` 查询，也绝不返回已作废的 `m_old`）并断言 `memories_fts` 与 `memories WHERE active = 1` 的集合对称差严格为 `0`。

## 3. 工程实战与最小可运行代码

下面是一套**零外部第三方依赖、开箱即可直接 `python` 运行**的生产级混合检索与记忆治理参考实现，完整包含：
1. **双端 CJK + ASCII 安全分词器**（彻底解决 SQLite FTS5 中文零召回与 `-32602`/标点崩溃）；
2. **多租户命名空间强制预过滤（`tenant_id`）** + **事务级 `supersedes_id` 冲突软作废与 FTS5 同步清理**；
3. **BM25 + Dense 余弦 + RRF（$k=60$）+ 分类型指数时间衰减**；
4. **内置双桶评测基准（精确符号查询 vs 语义同义查询）**，自动量化对比 `BM25-only`、`Dense-only` 与 `Hybrid + RRF` 的 `Recall@5`、`MRR@5` 与查询延迟（实际 Lab 中仅需将 `embed_fn` 替换为 `BAAI/bge-small-zh-v1.5` 或 `Qwen3-Embedding` 即可升级为真实语义编码器）。

```python
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Callable, Sequence


def tokenize_for_fts(text: str) -> list[str]:
    """Extract intact ASCII identifiers/error-codes (keeping leading minus codes) + CJK chars."""
    return re.findall(r"-?[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*|[\u4e00-\u9fff]", text)


def _hash_embed_fallback(text: str, dim: int = 128) -> list[float]:
    """Zero-dependency char-trigram + token hash embedding (swap for bge-small/Qwen3-Embedding)."""
    vec = [0.0] * dim
    norm_txt = re.sub(r"\s+", " ", text.lower()).strip()
    feats = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", norm_txt)
    if len(norm_txt) >= 3:
        feats.extend(norm_txt[i : i + 3] for i in range(len(norm_txt) - 2))
    for feat in feats or [norm_txt]:
        idx = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little") % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


@dataclass(frozen=True)
class SearchHit:
    mem_id: str
    kind: str
    context_header: str
    content: str
    final_score: float
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridMemoryStore:
    """SQLite FTS5 (BM25) + Dense Cosine + RRF + Time Decay + Multi-Tenant + Superseding."""

    # Half-life in days per memory kind (None = no decay for stable semantic/procedural truth)
    HALF_LIFE_DAYS: dict[str, float | None] = {
        "semantic": None,
        "procedural": None,
        "doc": None,
        "episodic": 45.0,
    }

    def __init__(
        self,
        db_path: str = ":memory:",
        embed_fn: Callable[[str], list[float]] = _hash_embed_fallback,
        rrf_k: int = 60,
        recency_alpha: float = 0.20,
    ) -> None:
        self.conn = sqlite3.connect(db_path)
        self.embed_fn = embed_fn
        self.rrf_k = rrf_k
        self.recency_alpha = recency_alpha
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                context_header TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_mem_tenant_active
                ON memories (tenant_id, active, kind);
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                id UNINDEXED,
                indexed_tokens,
                tokenize='unicode61'
            );
            """
        )

    def upsert(
        self,
        mem_id: str,
        content: str,
        kind: str = "doc",
        context_header: str = "",
        *,
        tenant_id: str = "default",
        supersedes_id: str | None = None,
        created_at: float | None = None,
    ) -> None:
        indexed_text = f"{context_header}\n{content}".strip()
        emb = self.embed_fn(indexed_text)
        fts_tokens = " ".join(tokenize_for_fts(indexed_text))
        ts = time.time() if created_at is None else created_at
        with self.conn:
            if supersedes_id:
                self.conn.execute(
                    "UPDATE memories SET active = 0, superseded_by = ? WHERE id = ? AND tenant_id = ?",
                    (mem_id, supersedes_id, tenant_id),
                )
                self.conn.execute("DELETE FROM memories_fts WHERE id = ?", (supersedes_id,))
            self.conn.execute(
                """
                INSERT OR REPLACE INTO memories
                (id, tenant_id, kind, context_header, content, embedding_json, created_at, active, superseded_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, NULL)
                """,
                (mem_id, tenant_id, kind, context_header, content, json.dumps(emb), ts),
            )
            self.conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
            self.conn.execute("INSERT INTO memories_fts (id, indexed_tokens) VALUES (?, ?)", (mem_id, fts_tokens))

    def _bm25_search(self, query: str, limit: int, tenant_id: str) -> list[str]:
        tokens = tokenize_for_fts(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens if t.replace('"', ""))
        rows = self.conn.execute(
            """
            SELECT m.id FROM memories_fts f
            JOIN memories m ON m.id = f.id
            WHERE memories_fts MATCH ? AND m.tenant_id = ? AND m.active = 1
            ORDER BY bm25(memories_fts) ASC, m.id ASC
            LIMIT ?
            """,
            (fts_query, tenant_id, limit),
        ).fetchall()
        return [r[0] for r in rows]

    def _dense_search(self, query: str, limit: int, tenant_id: str) -> list[str]:
        q_vec = self.embed_fn(query)
        rows = self.conn.execute(
            "SELECT id, embedding_json FROM memories WHERE tenant_id = ? AND active = 1",
            (tenant_id,),
        ).fetchall()
        scored = [(rid, _cosine(q_vec, json.loads(ej))) for rid, ej in rows]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [rid for rid, _ in scored[:limit]]

    def _time_decay_factor(self, kind: str, created_at: float, now_ts: float) -> float:
        half_life = self.HALF_LIFE_DAYS.get(kind)
        if half_life is None:
            return 1.0
        age_days = max(0.0, (now_ts - created_at) / 86400.0)
        lam = math.log(2.0) / half_life
        return (1.0 - self.recency_alpha) + self.recency_alpha * math.exp(-lam * age_days)

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        *,
        tenant_id: str = "default",
        mode: str = "hybrid",
        now_ts: float | None = None,
    ) -> list[SearchHit]:
        now = time.time() if now_ts is None else now_ts
        bm25_ids = self._bm25_search(query, candidate_k, tenant_id) if mode in ("hybrid", "bm25") else []
        dense_ids = self._dense_search(query, candidate_k, tenant_id) if mode in ("hybrid", "dense") else []
        bm25_rank = {d: r for r, d in enumerate(bm25_ids, start=1)}
        dense_rank = {d: r for r, d in enumerate(dense_ids, start=1)}
        candidates = set(bm25_rank) | set(dense_rank)
        if not candidates:
            return []
        ph = ",".join("?" for _ in candidates)
        meta = {
            r[0]: r[1:]
            for r in self.conn.execute(
                f"SELECT id, kind, context_header, content, created_at FROM memories WHERE id IN ({ph})",
                tuple(candidates),
            )
        }
        ranked: list[SearchHit] = []
        for d in candidates:
            kind, header, content, created_at = meta[d]
            rrf = (1.0 / (self.rrf_k + bm25_rank[d]) if d in bm25_rank else 0.0) + (
                1.0 / (self.rrf_k + dense_rank[d]) if d in dense_rank else 0.0
            )
            final = rrf * self._time_decay_factor(kind, created_at, now)
            ranked.append(SearchHit(d, kind, header, content, round(final, 6), round(rrf, 6), bm25_rank.get(d), dense_rank.get(d)))
        ranked.sort(key=lambda h: (-h.final_score, h.mem_id))
        return ranked[:top_k]

    def verify_index_integrity(self) -> int:
        """Return count of orphan FTS5 entries not matching active rows (must be 0)."""
        row = self.conn.execute(
            """
            SELECT COUNT(*) FROM memories_fts f
            LEFT JOIN memories m ON m.id = f.id
            WHERE m.id IS NULL OR m.active = 0
            """
        ).fetchone()
        return int(row[0])


def run_benchmark() -> None:
    # Controlled semantic encoder: maps broad concepts cleanly but blurs sibling error codes
    concept_axes = [
        ["pagedattention", "显存碎片", "kv", "fragmentation", "block", "缓存块"],
        ["oom", "内存", "重启", "cgroup", "memory", "killer", "container", "exit"],
        ["cuda", "gpu", "kernel", "triton", "报错", "核函数", "越界"],
        ["uv", "conda", "python", "虚拟环境", "依赖管理", "package"],
        ["prefix", "前缀", "首字延迟", "ttft", "cache", "缓存命中"],
        ["mcp", "json-rpc", "参数校验", "协议", "schema", "gateway", "error", "code"],
    ]

    def sim_semantic_embed(text: str) -> list[float]:
        low = text.lower()
        return [float(sum(1 for kw in axis if kw in low)) for axis in concept_axes]

    store = HybridMemoryStore(embed_fn=sim_semantic_embed)
    now = 1_780_000_000.0
    corpus = [
        ("m_conda_old", "semantic", "[Env Policy]", "Use conda to manage all Python environments.", 120, None),
        ("m_uv_new", "semantic", "[Env Policy]", "Migrated all Python projects to uv package manager.", 5, "m_conda_old"),
        ("doc_01_cuda719", "doc", "[GPU Debug]", "Generic CUDA GPU kernel error ERR_CUDA_719 launch failure guide.", 20, None),
        ("doc_02_cuda_all", "doc", "[GPU Debug]", "Overview of CUDA GPU kernel errors and Triton debugging tips.", 18, None),
        ("doc_03_cuda_drv", "doc", "[GPU Debug]", "CUDA GPU kernel driver mismatch and memory access troubleshooting.", 16, None),
        ("doc_04_oom_gen", "doc", "[Container Guide]", "Generic memory growth, container OOM killer and exit troubleshooting.", 14, None),
        ("doc_05_oom_gc", "doc", "[Container Guide]", "Container memory leak and OOM restart tuning for inference pods.", 12, None),
        ("doc_06_oom_lim", "doc", "[Container Guide]", "Setting container cgroup memory limits to avoid OOM restarts.", 11, None),
        ("doc_07_mcp_gen", "doc", "[MCP Spec]", "JSON-RPC protocol error code -32601 method not found in MCP gateway.", 9, None),
        ("doc_08_mcp_parse", "doc", "[MCP Spec]", "JSON-RPC protocol error code -32700 parse error in MCP schema.", 8, None),
        ("doc_09_mcp_int", "doc", "[MCP Spec]", "JSON-RPC protocol error code -32603 internal error in MCP gateway.", 8, None),
        ("doc_10_cuda700", "episodic", "[GPU Debug]", "Fix ERR_CUDA_700 by checking index bounds in Triton kernel.", 7, None),
        ("doc_11_oom137", "episodic", "[K8s Runbook]", "Exit code OOM-137 triggers SIGKILL; check cgroup memory.max and dmesg.", 2, None),
        ("doc_12_mcp32602", "doc", "[MCP Spec]", "JSON-RPC error code -32602 signals invalid tool schema params.", 4, None),
        ("doc_13_paged", "doc", "[vLLM Engine]", "PagedAttention manages KV cache in non-contiguous 16-token blocks.", 15, None),
        ("doc_14_prefix", "doc", "[Context Compiler]", "Keep static system prefix first to preserve vLLM APC TTFT cache hits.", 6, None),
    ]
    for mid, kind, hdr, body, age_days, sup in corpus:
        store.upsert(mid, body, kind, hdr, tenant_id="team_alpha", supersedes_id=sup, created_at=now - age_days * 86400)
    # Cross-tenant isolation canary (same error code in another tenant must NEVER leak!)
    store.upsert("d_secret_beta", "Confidential ERR_CUDA_700 key=sk-secret-beta", "episodic", "[Beta]", tenant_id="team_beta", created_at=now)

    eval_queries = [
        ("exact", "CUDA kernel ERR_CUDA_700", {"doc_10_cuda700"}),
        ("exact", "container exit OOM-137", {"doc_11_oom137"}),
        ("exact", "MCP error code: -32602", {"doc_12_mcp32602"}),
        ("semantic", "如何解决大模型显存碎片问题", {"doc_13_paged"}),
        ("semantic", "怎么降低多轮对话首字延迟提高前缀缓存命中", {"doc_14_prefix"}),
        ("semantic", "新项目应该用什么工具做依赖管理", {"m_uv_new"}),
    ]

    print(f"Index integrity orphan_fts_rows={store.verify_index_integrity()} (expected 0)")
    for mode in ("bm25", "dense", "hybrid"):
        exact_r, sem_r, mrrs, latencies_ms = [], [], [], []
        for bucket, q, gold in eval_queries:
            t0 = time.perf_counter()
            hits = store.search(q, top_k=3, tenant_id="team_alpha", mode=mode, now_ts=now)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            ids = [h.mem_id for h in hits]
            assert "m_conda_old" not in ids and "d_secret_beta" not in ids
            recall = len(set(ids) & gold) / len(gold)
            rr = next((1.0 / (i + 1) for i, hid in enumerate(ids) if hid in gold), 0.0)
            (exact_r if bucket == "exact" else sem_r).append(recall)
            mrrs.append(rr)
        all_r = (sum(exact_r) + sum(sem_r)) / len(eval_queries)
        print(
            f"mode={mode:<6s} | Exact R@3={sum(exact_r)/len(exact_r):.3f} "
            f"| Semantic R@3={sum(sem_r)/len(sem_r):.3f} | Overall R@3={all_r:.3f} "
            f"| MRR@3={sum(mrrs)/len(mrrs):.3f} | AvgLat={sum(latencies_ms)/len(latencies_ms):.2f}ms"
        )


if __name__ == "__main__":
    run_benchmark()
```

#### 预期量化输出表（运行上面评测脚本的真实基准对照）

| 检索模式 | 精确符号桶 `Recall@3` | 语义同义桶 `Recall@3` | 全集 `Recall@3` | 全集 `MRR@3` | 单次平均延迟（本机 SQLite） | 安全与一致性检查 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bm25`（纯稀疏）** | **`1.000`** | `0.000`（零字面重合语义题全失灵） | `0.500` | `0.417` | `~0.1 ms` | `orphan_fts = 0`，跨租户 0 泄露 |
| **`dense`（纯稠密）** | `0.333`（同类错误码干扰导致 2/3 漏召） | **`1.000`** | `0.667` | `0.583` | `~0.1 ms` | `orphan_fts = 0`，跨租户 0 泄露 |
| **`hybrid`（BM25 + Dense + RRF）** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.806`** | `~0.2 ms` | 旧记录 `m_conda_old` 与他租户 `d_secret_beta` 严格 0 命中 |

#### 生产上线前工程检查清单（Engineering Checklist）

- [ ] **双端分词一致性**：确认入库建索引与线上查询调用同一个 `tokenize_for_fts()`，且通过 `fts5vocab` 抽检无连续中文长串 Token。
- [ ] **FTS5 语法逃逸防护**：对 `-32602`、`foo:bar`、`a/b`、`*`、未闭合引号做回归测试，确保 0 `sqlite3.OperationalError`。
- [ ] **强制租户预过滤**：`tenant_id` 与 `active = 1` 必须下推至 SQL `WHERE` / HNSW Pre-filter，禁止全局 Top-K 后过滤。
- [ ] **双索引事务原子性**：`upsert` / `supersedes_id` 在同一 SQLite 事务内同步更新主表与 `memories_fts`，并定时跑孤儿索引对账脚本。
- [ ] **负号 `bm25()` 排序核验**：确认 SQL 明确使用 `ORDER BY bm25(...) ASC`，并附带第二稳定排序键（如 `m.id ASC`）保证同分确定性。
- [ ] **尾部预算保护**：检索返回块拼装进 `ContextCompiler` 时携带独立 Token 上限与来源引用头，绝不改写静态 System 前缀。

### 检索命中之后，回答有没有原文支持

假设唯一有效的政策 P2 第 3 条写着「未拆封耳机自签收起七日内可退」。让检索器把这段原文排在第一位，再评下面三条回复。

| 用户问题 | 回复 | 核查 |
|---|---|---|
| 昨天签收，耳机未拆，可以退吗？ | 可以，须在签收七日内申请。 | 品类、状态和期限均有第 3 条支持。 |
| 昨天签收，已经拆封，还能退吗？ | 可以，所有耳机都能退。 | 正确段落已命中，回答擅自删掉了「未拆封」的条件。该条也不足以断言所有拆封品均不可退。 |
| 退回的运费谁付？ | 商家承担。 | 原文没有运费信息。应说明资料不足，再查运费条款。 |

**练习。** 为每个可核查的结论标注「原文支持、与原文冲突、证据不足」并写下条款和原句。标记某条记录已废止时，同时记录其适用日期。随后刻意拿掉 P2 再运行第一题。若候选中没有 P2，应查切片和召回；若 P2 已进上下文却遗漏适用条件，应查回答生成；若知识库缺条款，应补资料或追问。分别报告检索命中数、有依据的结论数／全部可核查结论数、无答案题中正确说明资料不足的题数。这样才能认出「一律拒答」或「引了文档却答错」的系统。[Ragas 的逐条证据核查实现](https://github.com/vibrantlabsai/ragas/blob/main/src/ragas/metrics/collections/faithfulness/metric.py)

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

现代 Agent 记忆与检索系统经常陷入两个极端：要么退化成“盲目 Embedding + Top-5 塞 Prompt”的脆弱 RAG，要么堆砌出难以维护的多库重型黑盒。将 **`letta-ai/letta`（原 MemGPT）**、**`mem0ai/mem0`**、**`qdrant/qdrant`（原生混合预取 HNSW 引擎）**、**本地 SQLite FTS5 + 稠密向量 + RRF 引擎** 与 **CacheBlend（EuroSys 2025 Best Paper）** 合流审视，可以提炼出 Agent 记忆基础设施的三条正交设计轴——**“存什么（分层写入治理）” × “怎么找（双路召回、预过滤与融合）” × “怎么喂给推理引擎（KV 缓存协同）”**：

| 融通维度 | `letta-ai/letta` (MemGPT 路线) | `mem0ai/mem0` (抽取消解路线) | `qdrant/qdrant` (混合引擎路线) | 本地 SQLite FTS5 + Dense + RRF | CacheBlend (EuroSys 2025) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心抽象隐喻** | **OS 虚拟内存**：LLM 主控页换入/换出（Core / Recall / Archival） | **语义状态机**：后台 LLM 管线执行事实抽取 + 冲突消解 | **统一多向量分片引擎**：单 API 声明式 `Prefetch` + 服务端 `RRF` | **零黑盒单文件混合漏斗**：结构切片 + Contextual Header + RRF | **RAG 知识块 KV 融合**：跨非前缀检索块的底层推理加速 |
| **谁决定读写记忆？** | **Agent 自身显式调用记忆工具**（内生控制，高自由度、多消耗步数） | **外挂管线自动拦截对话并异步更新**（外生控制，主 Agent 无感） | 宿主通过声明式 Query API 一次下发稀疏+稠密预取与预过滤 | 宿主运行时按写入门禁显式落盘，推理前/工具期混合召回 | 推理引擎层透明接管，自动复用并选择性重算检索块 KV |
| **冲突与过时事实治理** | 模型主动调 `core_memory_replace` 覆写热块；归档库靠检索自行甄别 | 显式四态消解 **`ADD / UPDATE / DELETE / NOOP`** + 实体图谱同步清理 | Point Payload 版本号 + Filtered Delete / Overwrite 原子更新 | `superseded_by` 软归档 + 同步清理 FTS5 索引 + 情景时间衰减 | 预计算文档块 KV 持久化缓存，知识更新仅刷新变更块 KV |
| **最适生产边界** | 需要跨天长期人格/工作台记忆的陪伴型或长驻型自主 Agent | 多用户偏好、事实画像、客服/助手跨会话语义记忆 | 百万至亿级高并发混合检索、严格多租户 Payload 预过滤 | 代码库、技术文档、运维排障与单机轻量 Agent Harness | 高并发长文档 RAG 在线推理服务（压低 2.2–3.3× TTFT） |

**SQLite FTS5 + Dense + RRF 的核心工程权衡（为什么它是最强本地基线）**：
- **分数融合无超参陷阱**：BM25 得分无界且随词项 IDF 剧烈波动（SQLite FTS5 的 `bm25()` **返回负值，越小越相关**，必须 `ORDER BY bm25(...) ASC`），而余弦相似度常扎堆在 $[0.65, 0.85]$。使用 RRF 评分 $\sum_i \frac{1}{k + r_i}$（$k=60$）彻底摆脱了跨模态分数校准的脆弱性；
- **中文分词与索引体积权衡**：SQLite FTS5 默认 `unicode61` 仅按空白/标点分词，对无空格中文技术文档召回极差。工程上在 $< 10\text{ 万}$ 切片规模时有两条极简解法：① 入库和查询双端用正则混合或 `jieba.cut_for_search` 预分词空格拼接（保留英文符号原样），精准度高；② 直接建 `tokenize='trigram'` 虚表，零外部依赖但对 2 字短词需降级 `LIKE` 兜底且索引体积增大约 2–3 倍；
- **单文件零运维拐点**：1 万条 512 维 FP32 向量全量仅占约 `20 MB` 内存，用 `numpy` 单次矩阵点积耗时 $< 2\text{ ms}$，完全不需要为了几万条记忆强行拉起独立分布式向量库；只有当语料规模突破十万至百万级、线性扫描超过 `30 ms` 时，才需要引入 HNSW 图索引（如 `pgvector` / `qdrant` / `faiss`）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① `letta-ai/letta`：OS 式三级虚拟内存与自编辑 Memory Blocks 源码解剖

在 **`letta/memory.py`**、**`letta/schemas/block.py`**、**`letta/services/archive_manager.py`** 与 **`letta/services/tool_executor/core_tool_executor.py`** 中，Letta 将有限上下文窗口封装成类操作系统的分页虚拟内存：

- **可编译的热记忆块（`Block` & `Memory.compile()`）**：
  - `Block` 对象携带四个硬约束字段：`label`（如 `"human"`、`"persona"`、`"project_rules"`）、`value`（当前文本内容）、`limit`（硬字符上限，典型 `2000–5000 chars`，写入超限直接报错拒写，倒逼模型做摘要压缩而非无限追加）与 `read_only` 标志；
  - `Memory.compile()` 将全部活跃 `Block` 渲染为带 `<memory_blocks>` XML 边界和实时字符计数（`chars_current / chars_limit`）的结构化区块，直接挂载至主上下文。
- **三级存储分工与分页换入/换出（Archival Paging）**：
  1. **`Core Memory`（L1 在上下文热块）**：零检索延迟，每次推理随主上下文直接可见；
  2. **`Recall Memory`（L2 时序对话日志库）**：保存溢出 FIFO 窗口的完整历史消息，通过 `conversation_search(query, start_date, end_date, page)` 分页拉回；
  3. **`Archival Memory`（L3 归档向量/全文库）**：将长文档与历史归档存为 `Passage` 对象，通过 `archival_memory_search(query, page, limit)` 分页 `page-in`，单次仅返回一页（如 5–10 条）防止撑爆主窗口。
- **自编辑记忆工具闭环与 Heartbeat 续算机制**：
  - 在 `core_tool_executor.py` 中，注册 `core_memory_append`、`core_memory_replace`、`archival_memory_insert`、`archival_memory_search` 等内核级工具；当模型调用这些工具并设置 `request_heartbeat=True` 时，运行时把工具执行结果回灌上下文后**不把控制权交还给用户**，而是立即触发下一次 LLM 推理（模拟硬件缺页中断恢复执行）。
- **工程取舍批判**：极高的自主多跳检索自由度，但付出双重系统代价：① 每次内存读写都消耗一整轮完整 LLM RTT 与输出 Token；② 高频调用 `core_memory_replace` 修改位于消息头部的 `Core Memory` 会**每改一次就击穿整条会话的 Prefix KV Cache**（这也是为何我们在 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 中强调高频可变记忆必须后移至动态尾部或采用批量延迟刷写）。

#### ② `mem0ai/mem0`：`Memory.add()` 四态抽取-消解-图谱同步源码解剖

在 **`mem0/memory/main.py`**（核心入口 `Memory.add()` → `_add_to_vector_store()`）与 **`mem0/configs/prompts.py`**（`FACT_RETRIEVAL_PROMPT` / `DEFAULT_UPDATE_MEMORY_PROMPT`）中，`mem0` 采用**外置异步治理管线**，彻底消除主 Agent 的步数负担与记忆污染：

1. **阶段 1 · 原子事实抽取（Fact Extraction）**：将最新对话轮次送入 `FACT_RETRIEVAL_PROMPT`，要求轻量 LLM 仅输出 JSON 列表 `{"facts": [...]}`（剥离寒暄、试错抱怨与中间推理，只保留客观持久事实）。若 `facts` 为空则直接短路返回，零写入开销；
2. **阶段 2 · 相似旧记忆召回（Candidate Lookup）**：对每条候选事实 $f_j$ 计算 Embedding，向向量库按 `(user_id / agent_id / run_id)` 过滤检索最相似的 Top-5 既有记忆，为防 LLM 幻觉伪造 UUID，代码里用连续短整数 `0, 1, 2, ...` 构建临时 `temp_uuid_mapping` 喂给下一步；
3. **阶段 3 · 四态冲突消解状态机（`ADD / UPDATE / DELETE / NOOP`）**：将「旧记忆短 ID 列表 + 新候选事实列表」送入 `DEFAULT_UPDATE_MEMORY_PROMPT`，模型输出强结构化变更集：
   - **`ADD`**：生成新 UUID，调用 `vector_store.insert()` 并向 SQLite 历史表写审计事件；
   - **`UPDATE`**：通过 `temp_uuid_mapping` 还原真实 `memory_id`，用融合后的新文本与新 Embedding 原地覆盖向量记录，同时在历史表中留存 `prev_value -> new_value` 变更轨迹；
   - **`DELETE`**：删除与新事实直接矛盾的旧条目并写 `DELETE` 审计日志；
   - **`NOOP`**：事实已存在或语义等价，零向量库写操作。
4. **阶段 4 · 可选图记忆联动（Hybrid Vector + Graph）**：开启 Graph Memory 后并行触发 `_add_to_graph()`，抽取 `(source, relationship, destination)` 实体三元组，并在旧关系失效时执行冲突边清理，解决纯向量检索难以处理的多跳实体查询（如“张三负责的微服务的上游数据库端口是多少”）。
- **工程取舍批判**：用每次对话结束后异步执行的 1–2 次廉价小模型调用（约 \$0.0005–\$0.0015），换取极高的长期记忆信噪比；生产部署中**必须**将 `Memory.add()` 放进后台异步队列（如 Celery / asyncio background task + 幂等去重），严禁同步阻塞主回复延迟。

#### ③ `qdrant/qdrant`：HNSW 过滤预估器与服务端原生 Hybrid Prefetch + RRF 源码解剖

当本地 SQLite 突破 10 万切片迈向百万/千万级生产集群时，**`qdrant/qdrant`**（Rust 实现）展示了工业级混合向量引擎的两项杀手级内部机制：

- **自适应预过滤 HNSW（`lib/segment/src/index/hnsw_index/hnsw.rs`）**：
  - 面对带 `tenant_id` 条件的混合检索，Qdrant 先利用 Payload 倒排索引估算满足过滤条件的基数 `cardinality`：
    - 若满足条件的点极少（如某小租户仅有 800 条文档，低于 `full_scan_threshold`），引擎直接**绕过 HNSW 图**，对这 800 条向量执行 SIMD 精确线性扫描（$< 1\text{ ms}$ 且 100% 召回，彻底消灭“后过滤归零”事故）；
    - 若满足条件的点适中，则在 HNSW 图上使用<strong>附加连接边（Additional Payload Links）</strong>进行图遍历：建图时专门为高选择性 Payload 键值补建局部子图连接边，防止过滤条件把原 HNSW 图剪断成孤岛导致搜索卡死；
- **声明式多路预取与服务端 RRF 融合（`lib/collection/src/shards/local_shard/query.rs` & `lib/collection/src/collection/query.rs`）**：
  - 传统做法需要客户端先后发两次网络请求（查一次 ES、查一次向量库）再在应用层合并。Qdrant 的 Universal Query API 支持单次 RPC 提交多组 `Prefetch` 子查询（例如一路查 `dense` 向量 Top-50，另一路查内置倒排 `sparse` BM25/SPLADE 向量 Top-50），在分片本地并行召回后，由服务端 `Fusion::Rrf` 直接完成倒数排名融合，并可继续串联第三阶段重排（如 ColBERT MaxSim 多向量精排），显著压低跨网络 RTT 与序列化开销。

### 4.3 核心论文精要与复现桥梁

#### 论文 1：BM25 — *The Probabilistic Relevance Framework: BM25 and Beyond*（Robertson & Zaragoza, FnTIR 2009）

- **核心问题与贡献**：早期向量空间 TF-IDF 缺乏概率理论基础，无法解释为何词频收益应当饱和、文档长度惩罚该如何量化。两位作者系统化推导了基于 2-Poisson 词频分布的概率相关性排序框架（PRF），给出现代搜索引擎统治 30 年的标准打分公式 **Okapi BM25**（以及面向多字段标题/正文的 **BM25F**）。
- **关键工程洞见**：论文严谨证明了为何词频饱和系数 $k_1$ 与文档长度归一化系数 $b$ 不能随意设为极端值——对于短标题/记忆片段，$b$ 过大反而会错误惩罚信息丰富的完整条目；而针对多字段（`title` + `body`）应先对字段词频做加权线性合成再进饱和函数（BM25F），而不是对每字段算完 BM25 再相加（避免同一词在两字段重复突破饱和上限）。
- **本地复现桥梁**：本节 §2.7 的 `OOM-137` 完整手算过程与 SQLite FTS5 的 `bm25(docs_fts, ...)` 权重实验正是 BM25 / BM25F 理论的直接代码落地。

#### 论文 2：RRF — *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*（Cormack, Clarke & Buettcher, SIGIR 2009）

- **核心问题与贡献**：信息检索界长期尝试用有监督排序学习（Learning-to-Rank）或线性分数加权来融合多路检索引擎，但在跨域迁移时频繁过拟合。Cormack 等人提出极其简洁的无监督倒数排名融合公式 $\text{RRF}(d) = \sum_i \frac{1}{k + r_i(d)}$，在 TREC 多项大规模评测集上证明：仅用固定常数 **$k = 60$**，RRF 在无需任何训练标注的前提下，稳定击败了单路检索器、CombMNZ 分数融合以及经典的 Condorcet 投票法。
- **为什么是 $k = 60$？**：论文通过消融实验证实，$k$ 过小（如 $k=1$）会过度放大单路 Top-1 的偶然波动，$k$ 过大（如 $k=1000$）会抹平头尾部区分度，而在 $k \in [50, 70]$ 区间内性能曲线呈现宽广平滑的高原，$k=60$ 成为跨越 15 年依然稳居 Qdrant / Elasticsearch / OpenSearch 默认值的黄金常数。
- **本地复现桥梁**：在 Lab 2 的 30 题自建集上，将 `rrf_k` 分别设为 `10`、`60`、`200` 并对比朴素 Min-Max `0.5/0.5` 融合，亲眼验证 `k=60` 在精确符号 + 语义混合场景下的鲁棒高原。

#### 论文 3：HNSW — *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*（Malkov & Yashunin, IEEE TPAMI 2020, `arXiv:1603.09320`）

- **核心问题与贡献**：高维向量空间受“维度灾难”制约，KD-Tree 等空间划分树在 $D > 20$ 时退化为暴力全扫；单层 NSW 邻近图虽具小世界性质，但随着数据量增长度分布膨胀导致路由跳数上升。作者创新性地引入**多层指数稀疏跳表结构 + 启发式多样化选边（Algorithm 4 `SELECT-NEIGHBORS-HEURISTIC`）**，保留跨越不同簇方向的长程边而非只连物理最近的邻居，将 $O(N)$ 搜索压至对数级 $O(\log N)$ 且支持动态增量插入，奠定了今日几乎所有主流向量库（FAISS / hnswlib / Qdrant / pgvector / Milvus）的索引基石。
- **本地复现桥梁**：当语料超过 5 万条时，可用 `hnswlib` 或 `faiss` 固定 `M=16, efConstruction=200`，扫描 `efSearch ∈ {16, 32, 64, 128, 256}` 绘制自己的 Recall@10 vs P95 Latency 帕累托前沿曲线，并与 `numpy` 暴力扫描交叉定位本机硬件的真实拐点。

#### 论文 4：MemGPT — *Towards LLMs as Operating Systems*（Packer et al., 2023, `arXiv:2310.08560`）

- **核心问题**：有限上下文窗口（即使扩展到 128K+ 依然受限于注意力衰减、Lost-in-the-Middle 与线性推演成本）无法支撑长文档分析与跨周连续交互。
- **核心机制与形式化抽象**：借用操作系统<strong>虚拟内存（Virtual Memory）</strong>思想，将物理有限的 Context Window 映射为「Main Context（System Instructions + Working Context + FIFO Message Queue）」，将无限外部存储映射为「External Context（Recall + Archival Storage）」。当 Main Context 占用率突破预设警告阈值（如 70%）时，Runtime 主动向模型注入一条类似硬件中断的 **`Memory Pressure Warning` 系统消息**，触发模型调用函数把关键状态 `page-out` 到 Working/Archival 存储，随后运行时截断旧 FIFO 队列（例如淘汰前 50% 并将递归摘要压入队列头）；当后续需要历史细节时，模型主动发起查询函数将对应页 `page-in` 回窗口。
- **本地最小复现桥梁**：本节点第 3 节代码与 Lab 1/Lab 2 已经构成了 MemGPT External Context 的最小无黑盒复现——将 `HybridMemoryStore`（SQLite FTS5 + 本地 Embedding + RRF）作为 Archival Store，接入 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 水位告警触发器与 `memory_search` / `memory_upsert` 工具，在 30 题自建集（15 题精确符号 + 15 题语义同义改写）上量化验收 `Recall@5` 与 `MRR@5`，直观验证双路混合 + 冲突覆写对记忆召回与防污染的真实增益。

#### 论文 5：CacheBlend — *Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*（Yao et al., EuroSys 2025 Best Paper, `YaoJiayi/CacheBlend`）

- **为什么这篇底层系统论文必须放进 `hybrid-memory`？** 它是打通上层 RAG/记忆检索与底层 LLM 推理引擎的关键桥梁！
- **核心问题（非前缀检索块击穿 Prefix Cache）**：在前一节点 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 里我们强调必须把动态检索到的 Top-$K$ 记忆片段放在消息尾部以保护静态前缀。但在高频 RAG 场景下，被检索出的 Top-$K$ 文档块本身可能长达 4K–16K Token，且同一篇知识库文档会被成百上千次不同查询反复召回——**只是每次召回时它前面的文档顺序与历史上下文各不相同**！由于 Causal Self-Attention 的前缀依赖性，传统 Prefix Caching（vLLM APC / SGLang RadixAttention）遇到位于非前缀位置的已缓存文档块时，命中率直接归零，被迫每次全量重算 Prefill。
- **核心观察与机制（HKVD 局部性 + 选择性 Top-15% KV 重算）**：
  - 作者先对比「直接把各文档块离线预计算的 KV 拼接（无交叉注意力）」与「全量重新 Prefill」的 KV 偏差，发现跨块交叉注意力导致的显著偏差高度集中在少数高敏感 Token 上——称为 **HKVD（High KV Deviation）Token**，且**跨层高度相关**：在浅层（如第 1–2 层）KV 偏差最大的 Top-$r\%$ Token，在更深的所有 Transformer 层中依然是偏差最大的那批 Token！
  - 因此，**CacheBlend** 在运行时先从 CPU RAM / Disk 加载各检索块的预计算 KV，**仅对全部 Token 中由浅层偏差选出的 Top-$15\%$（典型 $r \approx 15\%$）Token 做选择性重新计算（Selective Recomputation）以修补跨块注意力依赖**，同时把这 15% 的 GPU 重算与其余 KV 块从存储层加载的 I/O 流水线完全重叠（Pipeline Overlap）。
- **关键定量收益**：相比全量 Prefill，CacheBlend 将 RAG 场景的 **TTFT 降低 $2.2\text{--}3.3\times$**，**推理吞吐提升 $2.8\text{--}5\times$**，同时生成质量（F1 / Rouge-L）与全量重算几乎无损；相比盲目直接拼接预计算 KV 则大幅消除跨文档推理幻觉。
- **单卡最小复现桥梁与跨阶段衔接**：在单张 GPU 上用小模型（如 1.5B–3B）即可复现 CacheBlend 核心主张——将 3 个已缓存文档块以不同顺序拼接输入模型，测量三组对比：① 全量 Prefill（准确度上限与最慢 TTFT）；② 零重算直接拼装独立预计算 KV（最快但困惑度/准确率暴跌）；③ 仅重算前向第 2 层 KV L2 偏差 Top-15% Token（恢复接近全量精度并显著压低计算量）。本节点向上承接 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 的尾部注入预算，向右装配进 [minimal-harness](/notes/01-agent-infra-basics/minimal-harness/) 的端到端检索闭环，向下关联 [paged-attention](/notes/03-ai-infra-basics/paged-attention/) 显存块管理并直连阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 的 LMCache / Mooncake / CacheBlend 完整 KV 池化体系。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 奠基 IR 论文 | Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009) | 2-Poisson 概率推导、$k_1$ 饱和上界、$b$ 长度归一化与多字段 BM25F 合成准则 | [doi.org/10.1561/1500000019](https://doi.org/10.1561/1500000019) |
| 奠基融合论文 | Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion* (SIGIR 2009) | $\sum \frac{1}{k+r_i}$ 单调变换不变性、$k=60$ 鲁棒高原与免训练超越线性加权 | [dl.acm.org/doi/10.1145/1571941.1572114](https://dl.acm.org/doi/10.1145/1571941.1572114) |
| 奠基 ANN 论文 | Malkov & Yashunin, *HNSW* (IEEE TPAMI 2020) | 指数层级跳表、启发式多样选边、`M / efConstruction / efSearch` 缩放规律 | [arxiv.org/abs/1603.09320](https://arxiv.org/abs/1603.09320) |
| 经典论文 & 源码 | Packer et al., *MemGPT* (2023) & `letta-ai/letta` | OS 虚拟内存分层（Core/Recall/Archival）、`letta/memory.py` 自编辑 `Block` 与前缀缓存改写代价 | [arxiv.org/abs/2310.08560](https://arxiv.org/abs/2310.08560) / [github.com/letta-ai/letta](https://github.com/letta-ai/letta) |
| 标杆源码 | `mem0ai/mem0` | `mem0/memory/main.py` 事实抽取 → 向量召回 → `ADD / UPDATE / DELETE / NOOP` 冲突消解状态机与混合向量+图实体联动 | [github.com/mem0ai/mem0](https://github.com/mem0ai/mem0) |
| 标杆引擎源码 | `qdrant/qdrant` | `hnsw.rs` 基数自适配预过滤防小租户饥饿、`query.rs` 声明式多路 `Prefetch` + 服务端原生 `Fusion::Rrf` | [github.com/qdrant/qdrant](https://github.com/qdrant/qdrant) |
| 前沿顶会论文 | Yao et al., *CacheBlend* (EuroSys 2025 Best Paper) · `YaoJiayi/CacheBlend` | 非前缀 RAG 块击穿 Prefix Cache 根因、HKVD 跨层相关性、Top-15% 选择性 KV 重算（TTFT 降 2.2–3.3×） | [github.com/YaoJiayi/CacheBlend](https://github.com/YaoJiayi/CacheBlend) |
| 工程实测 & 引擎 | Anthropic *Contextual Retrieval* & SQLite FTS5 | 上下文前缀补全降 67% 检索失败率、FTS5 `bm25()` 负序、`fts5vocab` 诊断与中文预分词/`trigram` 权衡 | [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval) / [sqlite.org/fts5.html](https://www.sqlite.org/fts5.html) |

**本仓库关联前置与进阶章节**：
- 上游上下文预算与前缀稳定性纪律：[context-compiler](/notes/01-agent-infra-basics/context-compiler/)
- 下游整车装配与端到端闭环验收：[minimal-harness](/notes/01-agent-infra-basics/minimal-harness/)
- 自动化检索分桶评测与回归 CI 门禁：[eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/)
- 底层 KV 缓存分页与 RAG 跨块缓存融合：[paged-attention](/notes/03-ai-infra-basics/paged-attention/) · [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/)

## 5. 知识掌握清单
**L1 · 基础原理与零黑盒实现**
- [ ] 能清晰区分 Working / Episodic / Semantic / Procedural 四层 Agent 记忆模型及其存储介质、衰减策略与读写触发时机
- [ ] 掌握结构感知切片（Markdown 标题面包屑 / 代码 AST 切分 / 父子切片）与 Contextual Retrieval 上下文前缀补全方法
- [ ] 能写出并手算 BM25 评分公式（IDF、词频饱和 $k_1$、长度归一化 $b$），理解 SQLite FTS5 `bm25()` 负数排序约定与语法字符转义
- [ ] 掌握 RRF 倒数排名融合公式 $\sum \frac{1}{k + r_i(d)}$ 及其严格单调变换不变性与免分数归一化优势

**L2 · 性能调优、中文工程与写入治理**
- [ ] 能解释 Dense Embedding 在精确标识符/错误码（如 `ERR_CUDA_700`、`OOM-137`）上失效的底层原因（子词切碎 + 各向异性锥体）
- [ ] 掌握 SQLite FTS5 中文 CJK 召回排障（`fts5vocab` 验词 + 双端预分词 / `jieba` / `trigram` 选型权衡）
- [ ] 理解 HNSW 分层小世界图核心直觉、`M / efConstruction / efSearch` 调参权衡，以及 FP32/SQ8/BQ 内存账本与暴力扫描拐点
- [ ] 能清晰对比 Bi-Encoder 粗召、ColBERT 晚期交互与 Cross-Encoder 精排的复杂度差异，落地三阶段检索漏斗
- [ ] 能实现带 `tenant_id` 强制预过滤、`superseded_by` 事务级双索引软作废与分类型时间衰减的记忆治理引擎，防止记忆污染与跨租户泄露

**L3 · 生产架构决策与跨层系统协同**
- [ ] 能在自建评测集（精确符号桶 + 语义同义桶 + 原文忠实度核查）上独立量化对比 `Recall@5`、`MRR@5` 与查询 P95 延迟
- [ ] 理解非前缀 RAG 块为何击穿 vLLM/SGLang Prefix Cache，以及 CacheBlend 选择性重算 Top-15% HKVD Token 的系统原理与尾部注入纪律

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node hybrid-memory` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Kata 契约与边界条件清单（对应 `./labs/exercise.py`）

在补全 `./labs/exercise.py` 中的全部 `# TODO(Kata)` 时，请务必对照以下严格设计契约（单测 `test_correctness.py` 与故障演练 `bugs.py` 会逐项验证）：

| 函数 / 方法签名 | 必须满足的边界契约与易错点 |
| :--- | :--- |
| `cosine_similarity(a, b) -> float` | 纯 Python 零第三方依赖；若两向量长度不等或为空列表，必须抛 `ValueError`；若任一向量模长为 `0.0`，必须安全返回 `0.0`（不得 `ZeroDivisionError`）。 |
| `rrf_fuse(bm25_ids, dense_ids, *, k=60) -> list[tuple[str, float]]` | 排名从 `1` 开始计算 $\sum \frac{1}{k + r_i(d)}$；按得分**降序**排列，**同分时按 `doc_id` 字典序升序** tie-break 保证完全确定性。 |
| `evaluate_recall_at_k(retrieved, relevant, k) -> float` | 计算 `|set(retrieved[:k]) & relevant| / len(relevant)`；当 `k <= 0` 或 `relevant` 为空集时安全返回 `0.0`。 |
| `HybridMemoryEngine.upsert(doc_id, text, *, title="", supersedes_id=None)` | 拼接 `title + "\n" + text` 生成向量（`self.embed_fn`）与 FTS5 预分词文本（必须同时保留 ASCII 标识符 `[A-Za-z0-9_]+` 与单字中文 `[\u4e00-\u9fff]`）；在同一 `with self.conn:` 事务内，若传入 `supersedes_id`，须更新旧记录 `active = 0, superseded_by = doc_id` 并**同步 `DELETE FROM docs_fts WHERE doc_id = ?`**。 |
| `HybridMemoryEngine.bm25_search(query, limit=10) -> list[str]` | 先提取合法 Token 并加双引号用 `OR` 拼接（防止 `-32602`、`code:` 触发 `OperationalError`）；SQL 必须 `JOIN docs d ON d.doc_id = f.doc_id WHERE docs_fts MATCH ? AND d.active = 1 ORDER BY bm25(docs_fts) ASC, d.doc_id ASC LIMIT ?`。 |
| `HybridMemoryEngine.dense_search(query, limit=10) -> list[str]` | 仅扫描 `WHERE active = 1` 的记录，调用 `cosine_similarity`，按 `(-score, doc_id)` 排序截断 `[:limit]`。 |
| `HybridMemoryEngine.search(query, *, top_k=5, candidate_k=20) -> list[SearchHit]` | 分别取双路 `candidate_k` 候选，经 `rrf_fuse(..., k=self.rrf_k)[:top_k]` 融合后回查元数据构造 `SearchHit`（保留准确的 `bm25_rank` 与 `dense_rank`，未命中路填 `None`）。 |

### Lab 1：SQLite FTS5 + 本地 Embedding + RRF 混合检索引擎
1. 在 `./labs/hybrid_engine.py` 中，将上面骨架的 `embed_fn` 替换为真实的本地单卡/CPU Embedding 模型（如 `BAAI/bge-small-zh-v1.5` 或 `Qwen3-Embedding`，用 `sentence-transformers` 或 `torch` 推理并用 `numpy` 做向量矩阵点积加速）。
2. 实现一个 Markdown 标题切片器（自动保留 `# / ## / ###` 路径作为 `context_header`），将你本仓库或课程的 10–20 篇真实文档/代码切片入库到持久化 SQLite 文件 `./labs/memory.db`。
3. **预期验证**：确认纯中文查询（测试 FTS5 中文分词/预分词是否生效）与精确英文符号查询都能返回合理候选，且单次混合查询 P95 延迟 $< 50\text{ ms}$（千级切片规模）。
4. **常见踩坑**：SQLite FTS5 默认 `unicode61` 分词器不会对连续汉字做词粒度切分（把整句中文当成一个超长 Token），导致中文 BM25 命中极差！务必在入库和查询前做中文分词（如 `jieba` 用空格隔开或正则拆字）或采用 `trigram` 分词器。

### Lab 2：30 题自建评测集量化对比（BM25 vs Dense vs Hybrid+RRF）
1. 在 `./labs/eval_retrieval.py` 中基于你的入库语料手工构造 30 条带标准答案 `gold_doc_ids` 的测试题：
   - **15 题精确符号/报错码/参数名查询**（如 `Mcp-Session-Id`、`-32602`、`is_relative_to`、`OOM-137`）；
   - **15 题自然语言语义概念查询**（故意避开原文关键词，如“如何防止多轮对话击穿显存缓存”）。
2. 分别运行「纯 BM25」「纯 Dense 向量」「BM25 + Dense + RRF（$k=60$）」三种模式，打印对比表格：各自在这两类子集及总集上的 `Recall@5`、`MRR@5` 与平均查询耗时。
3. **预期结果**：在 15 题精确查询上 BM25 显著领先纯 Dense；在 15 题语义查询上 Dense 显著领先纯 BM25；而 **Hybrid + RRF 在全集 30 题上的 `Recall@5` 应同时优于或持平任何单一路检索**。

### 进阶挑战（Stretch Challenges）

1. **Stretch 1 · 接入真实 Cross-Encoder 精排并绘制 Precision/Latency 帕累托曲线**：在 Lab 2 的 RRF Top-20 之后接入本地 `BAAI/bge-reranker-v2-m3`（或 `ms-marco-MiniLM-L-6-v2`），测试候选宽度 $K_{\text{rerank}} \in \{5, 10, 20, 40\}$ 对 `MRR@5` 与单次 P95 延迟的影响，找出你本机硬件上最优的精排拐点。
2. **Stretch 2 · 多租户隔离压测与 HNSW 预过滤饥饿复现**：构造 50,000 条模拟切片（99% 属于大租户 `org_mega`，1% 属于小租户 `org_tiny`），用 `hnswlib` 对比“全局 Top-20 后过滤” vs “按租户预过滤/分区索引”在 `org_tiny` 上的 `Recall@5` 坍塌幅度与越权测试（0 泄露断言）。
3. **Stretch 3 · 搭建异步 Mem0 风格 `ADD/UPDATE/DELETE/NOOP` 冲突消解流水线**：编写包含 20 轮连续用户偏好变更的模拟对话脚本（含 6 次直接推翻、5 次细化补充、9 次重复闲聊），接入轻量本地模型驱动冲突消解状态机并写入 `HybridMemoryStore`，量化测量**记忆库压缩比、过期事实残留率（目标 0%）与审计血缘完整率（目标 100%）**。

## 7. 过关自检题（含折叠参考要点）

1. **[L1] 为什么在代码库或运维日志场景下，纯向量检索经常表现不如简单的 BM25？RRF 公式 $\sum \frac{1}{k + r_i(d)}$ 为什么不需要对两路分数做归一化？**

<details>
<summary>参考思路与关键要点</summary>

- **纯向量在符号场景的底层短板**：Dense Embedding 通过有损低维连续投影泛化语义，在 BPE 子词切分下会将 `ERR_CUDA_700` 与 `ERR_CUDA_719` 切出高度重叠的子词，再叠加对比学习造成的嵌入空间各向异性（同类技术文档余弦挤在 `0.65–0.85`），抹平了罕见精确符号之间的关键差异；而 BM25 的倒排索引 + 逆文档频率 $\text{IDF}(t)$ 恰恰对罕见精确 Token 赋予极高区分度（万篇语料中出现 3 次即获 $\text{IDF} \approx 7.96$）。
- **RRF 免归一化与抗漂移原理**：BM25 输出无界实数且受查询词数、IDF 和语料长度分布剧烈影响，余弦相似度分布窄且随模型温度漂移。线性融合甚至候选集 Min-Max 归一化都会在“单路全噪声查询”时把垃圾分拉伸成 `1.0` 压垮真答案；而 RRF 仅依赖**序数排名** $r_i(d) \in \mathbb{N}^+$，严格满足任意单调变换不变性，且固定 $k=60$ 天然奖励双路共识（两路 #5 得分 `0.0308` 远超单路 #1 的 `0.0164`），无需脆弱调权。

</details>

2. **[L1] Bi-Encoder（双塔召回）和 Cross-Encoder（交叉编码器重排）在计算复杂度和语义交互深度上有什么本质区别？为什么生产系统必须「先双塔粗召再交叉精排」？**

<details>
<summary>参考思路与关键要点</summary>

- **交互深度**：Bi-Encoder 分别独立编码 Query 和 Doc，两者只在最后的向量点积相遇，信息压缩瓶颈极大，难以处理“未拆封可退 vs 已拆封不可退”等条件限定与否定逻辑；Cross-Encoder 将 `[CLS] query [SEP] doc` 拼成单一序列送入 Transformer，每一层 Self-Attention 都让查询词与文档词全量交互比对，精度极高。
- **复杂度约束**：对 $N = 10^6$ 条文档，Bi-Encoder 可离线预计算全部文档向量，在线仅编码 1 次 Query + $O(\log N)$ HNSW 搜索（毫秒级）；Cross-Encoder 无法离线缓存文档表示，全库扫需跑 $10^6$ 次前向传播，延迟不可接受。因此必须采用三阶段漏斗：BM25 + Bi-Encoder 双路粗召各 Top-50 → RRF 无参融合取 Top-20 → Cross-Encoder 对 20 条候选精排取最终 Top-5（总延迟可控在 `40–60 ms`）。

</details>

3. **[L2] 为什么 SQLite FTS5 默认配置在中文技术文档上的 BM25 召回率经常惨不忍睹？直接把用户输入送进 `MATCH ?` 还会触发什么致命异常？**

<details>
<summary>参考思路与关键要点</summary>

- **中文零召回根因**：SQLite FTS5 默认 `unicode61` 仅按空白与标点切词。无空格的连续中文句子会被整个当成一个超长巨型 Token 写入倒排表（可用 `fts5vocab` 虚表实证），导致任意短词子串查询全部未命中。解法包括：① 入库/查询双端统一预分词（零依赖正则保留 ASCII 标识符 + 拆分单字汉字，或生产用 `jieba.cut_for_search` + 领域词典）；② 使用 `tokenize='trigram'`（但需注意 $< 3$ 字短词查询失效的降级处理与 3× 索引体积）。
- **语法注入崩溃**：直接把 `code: -32602` 或 `tools/call` 传入 `MATCH ?` 会被 FTS5 DSL 解析器当成列限定符、`NOT` 算子或非法斜杠抛出 `sqlite3.OperationalError`。必须对提取后的每个 Token 包裹双引号并显式用 `OR` 拼接。

</details>

4. **[L2] 如果把 Agent 每一轮的错误尝试与死循环日志原样塞进长期记忆库，后续检索时会产生什么后果？工程上应该如何治理写入与冲突覆盖？**

<details>
<summary>参考思路与关键要点</summary>

- **记忆污染与锚定放大（Memory Poisoning）**：错误轨迹往往与未来遇到的问题共享大量关键词与相似报错语境，在 BM25 与 Dense 两路都极易排进 Top-3。模型看到自己历史上的错误命令和过期配置后，受上下文锚定效应影响反复重蹈覆辙，形成顽固的跨会话退化。
- **治理四步法**：① **写入门禁**：仅在任务终态验证通过后异步沉淀，严禁写入中间试错过程；② **反模式蒸馏**：有价值的失败教训需压缩为 `[ANTI-PATTERN] ... -> [VERIFIED FIX] ...`；③ **四态冲突消解 + 事务双索引同步**：通过 `ADD / UPDATE / DELETE / NOOP` 将过期 Semantic 事实标为 `active = 0, superseded_by = new_id`，并**在同一事务中同步 `DELETE FROM memories_fts`** 防幽灵倒排；④ **分类型时间衰减**：对 Episodic 设半衰期衰减，对稳定 Semantic 设 $\lambda = 0$。

</details>

5. **[L2] 在把混合检索结果注入 `ContextCompiler` 时，为什么强调「必须放在动态尾部且设独立 Token 预算」，而不是拼进 System Prompt？如果检索块本身在高频查询中反复复用，还会遇到什么底层瓶颈？**

<details>
<summary>参考思路与关键要点</summary>

- **保护 Prefix KV Cache 与工作记忆**：每轮检索返回的 Top-5 随当前子问题动态变化。拼进 System Prompt 会导致每轮改写前缀、整条对话的 Prefix KV Cache 全部失效；置于当前轮次动态尾部并设独立上限（如 $\le 15\%$ 窗口），既保住历史前缀 100% 命中，又防止检索长文挤爆当前报错堆栈与近期工具观测。
- **非前缀块复用瓶颈（CacheBlend 视角）**：当同一批长文档块（4K–16K tokens）在成百上千个不同查询中被以不同顺序召回并放在动态尾部时，因 Causal Attention 前缀依赖，传统 Prefix Caching（vLLM APC / SGLang RadixAttention）仍无法命中这些非前缀块。推理层需借助 **CacheBlend** 预计算各文档块 KV，仅对浅层偏差最大的 **Top-15% HKVD Token** 做选择性重算并重叠 I/O，即可压低 $2.2\text{--}3.3\times$ TTFT。

</details>

6. **[L3 · 定量计算与故障诊断] 某多租户 SaaS 记忆库存储了 $N = 1,000,000$ 条切片（$D = 1024$ 维向量，HNSW 参数 $M = 16$），其中小租户 `tenant_small` 仅有 $10,000$ 条数据（占全库 1%）。现有两项线上故障：① 单机内存告急，运维估算只需 1 GB 却飙到 4.3 GB；② `tenant_small` 用户频繁反馈“明确存过的文档经常一条都搜不到”，排查发现代码逻辑是“先全局 HNSW 检索 Top-20，再在应用层 `if doc.tenant_id == 'tenant_small'` 过滤”。请：① 精确计算当前内存占用与改用 SQ8 量化后的节省量；② 定量计算该后过滤逻辑导致召回为 0 条的概率；③ 给出生产级修复方案。**

<details>
<summary>参考思路与关键要点</summary>

- **① 内存账本定量计算**：
  - FP32 原始向量：$10^6 \times 1024 \times 4\text{ B} = 4.096 \times 10^9\text{ B} \approx \mathbf{3.81\text{ GiB}\;(4.10\text{ GB})}$；
  - HNSW 图拓扑开销（$M = 16$，第 0 层上限 $2M=32$ 条 4B 邻接 ID + 少量高层链接，平均约 $2.2 M \times 4\text{ B} \approx 140\text{ B/node}$）：$10^6 \times 140\text{ B} \approx \mathbf{0.14\text{ GB}}$，加上主键与元数据映射，总计约 **`4.24–4.35 GB`**，与运维观测完全吻合；
  - **改为 SQ8（int8 标量量化）后**：单向量降至 $1024\text{ B}$，百万向量仅 **`1.02 GB`**，叠加 HNSW 图总内存降至 **`~1.16 GB`**（直降 **72.6%**，且配合 Top-50 原始 FP16 精排重算几乎无损 Recall）。
- **② 后过滤饥饿概率计算**：
  - 在小租户占比 $p = 0.01$ 的简化基线下（尤其是泛化查询在各租户分布近似均匀时），全局 Top-20 中**一条都不属于 `tenant_small`** 的概率高达 $(1 - 0.01)^{20} = 0.99^{20} \approx \mathbf{81.8\%}$！即使查询略微偏向该租户使命中率翻倍到 $p = 0.05$，空结果率仍有 $0.95^{20} \approx \mathbf{35.8\%}$。
- **③ 生产修复方案**：
  - **绝对禁止全局 Top-K 后过滤**；
  - 方案 A（推荐）：采用 Qdrant / pgvector 的 **Cardinality-Aware 预过滤**——对于仅 1 万条数据的 `tenant_small`，预估基数低于阈值时直接切为针对该租户子集的 SIMD 精确扫描（$10^4 \times 1024$ SQ8 仅 10 MB，耗时 $< 2\text{ ms}$ 且 100% 召回），对大租户则走带 Payload 附加边的 Filtered HNSW；
  - 方案 B（超强隔离）：按大租户独立分片/集合（Tenant-per-Partition）+ 小租户走 `tenant_id` 索引路由，同步在 BM25/FTS5 侧把 `tenant_id = ?` 下推至 SQL/ES `filter` 子句，并在 CI 中加入 1% 小租户召回率与跨租户 0 泄露断言。

</details>

7. **[L3 · Staff 级三连追问（系统设计面试真题）] 假设你负责为一家 50,000 名工程师的科技公司设计统一的企业级多租户 Hybrid Memory Service（同时覆盖代码仓库、故障 Runbook 与个人偏好记忆），要求 P95 延迟 $< 80\text{ ms}$ 且严禁跨团队越权泄露。请依次回答面试官的三轮连续追问：**
   - **追问 1（架构选型与读写隔离）**：核心存储与检索漏斗怎么搭？如何把 P95 压在 `80 ms` 内并严格证明租户/仓库 ACL 不会泄露？
   - **追问 2（上线 3 个月后的记忆腐化危机）**：系统上线 3 个月后，开发者投诉即使新版 API v2 文档已入库，Agent 仍反复引用旧故障复盘里的 v1 废弃参数，但合规团队又要求保留所有历史记录以供审计——根因是什么？怎么在不破坏审计性的前提下彻底根治？
   - **追问 3（推理层 TTFT 爆炸联动排障）**：记忆召回准确率终于达标，但 SRE 发现高并发时段 Top-5 召回片段平均长达 6,000 tokens，且 80% 的高频查询都在反复命中同一批知识库文档（仅排序不同），导致即便 System Prompt 的 Prefix Cache 命中率高达 99%，vLLM 端到端 TTFT 仍飙升至 2.4 秒——为什么 Prefix Caching 救不了它？如何从检索层到推理层联合改造？

<details>
<summary>参考思路与关键要点（Staff 级三连完整答辩）</summary>

- **Turn 1 回答（架构与 80 ms 延迟预算分配）**：
  - **分层存储选型**：5 万工程师对应千万级代码/文档切片 + 亿级个人记忆，单机 SQLite 已越过拐点，选用**专用分布式双引擎**（Qdrant/Milvus HNSW+SQ8 存稠密向量 + Elasticsearch/OpenSearch 存 BM25 倒排，配自定义代码/中文分词器），元数据与权限表落 PostgreSQL（由 Outbox/CDC 保证最终一致与定时对账）。
  - **80 ms 延迟预算切分**：① 权限解析 + Query Embedding（本地 GPU batching，`< 12 ms`）；② 并行双路预过滤粗召（BM25 Top-50 `10 ms` ‖ Filtered HNSW Top-50 `14 ms`，并行取 max `14 ms`）；③ RRF ($k=60$) + 分类型时间衰减（`< 1 ms`）；④ 轻量 Cross-Encoder GPU 批精排 Top-20 → Top-5（`35 ms`）；⑤ 序列化与网络开销（`8 ms`）→ 合计 P95 约 **`70 ms < 80 ms`**。
  - **零泄露安全防线**：每条切片入库绑定 `acl_tokens`（如 `org:eng`, `repo:payments-core`, `user:u123`）；查询时网关先根据调用方 JWT 展开实时权限集，**作为强制 Pre-filter 下推至 ES `terms` filter 与 Qdrant Payload Pre-filter**；外加仓库权限撤销时通过 CDC 5 秒内刷新索引 + 每日定时运行 Canary 越权探针测试。

- **Turn 2 回答（治理记忆腐化且满足合规审计）**：
  - **根因诊断**：两重机制叠加——① 旧故障复盘（Episodic）虽是过去事实，却与用户当前口语报错高度重合，且未被 v2 文档入库事件触发冲突标记；② 系统未对 Semantic 事实（最新 API 契约）与 Episodic 历史事件做**状态分离与版本覆盖**，导致旧复盘与新规范在 RRF 中同场竞技并胜出。
  - **无损审计的根治方案**：
    1. **逻辑软作废 + 版本血缘表（Immutable Audit Log + Active Projection）**：在主表新增 `status ∈ {active, superseded, deprecated}`、`valid_from`、`valid_to`、`superseded_by` 与 `doc_version`；历史记录**永不物理删除**以 100% 满足合规审计，但所有在线检索索引（BM25 & HNSW）仅保留 `status = 'active'` 或强制注入 `status == 'active'` 预过滤；
    2. **事件驱动异步消解（Mem0 路线）**：每当新文档/新 API v2 合并至主干时，触发异步冲突扫描任务，用新版变更声明检索旧记忆库中最相关的 Top-20 历史条目，由离线消解器判定 `UPDATE / SUPERSEDE / KEEP_AS_HISTORICAL`，对引用 v1 废弃参数的旧复盘打标 `deprecated_api_v1` 并降权/归档；
    3. **差异化时间衰减与显式年代标注**：Episodic 记忆引入半衰期衰减并在注入 `ContextCompiler` 的上下文头中强制附带 `[Recorded: 2025-09-10 | Status: Active | API: v2]`，杜绝模型将历史陈案误当现行规范。

- **Turn 3 回答（打通检索层与推理引擎 KV 缓存）**：
  - **根因定位**：vLLM APC / SGLang RadixAttention 依赖**严格逐 Token 相同的前缀树（Radix Tree）**。System Prompt 位于最前端所以 99% 命中，但后面拼入的 6,000 tokens 检索块是 `[Chunk_A, Chunk_B, Chunk_C]`——当下一个请求命中 `[Chunk_B, Chunk_A, Chunk_D]` 时，前缀在首个不同文档块处即告分叉，导致全部 6,000 个检索 Token 必须从头全量 Prefill（$O(L^2)$ 注意力与大权重读取推高 TTFT 至 2.4s）。
  - **端到端联合改造方案**：
    1. **检索层低成本立竿见影优化（Canonical Ordering + Chunk Deduplication）**：对 RRF + Rerank 选出的 Top-5 块（若下游模型对顺序不敏感或按高相关置尾抗 Lost-in-the-Middle），将高频热门公共文档块按确定性字典序/热度序固定排布在检索区前部，最大化提升传统 RadixAttention 的前缀复用率；
    2. **推理层架构升级（CacheBlend + 分布式 KV 池化）**：引入类似 **CacheBlend / LMCache** 的非前缀块级 KV 缓存层——对高热知识库文档离线/首次命中后预计算并持久化其独立 KV 块至 CPU DRAM / NVMe 池；在线请求到达时直接异步加载各检索块的预计算 KV，仅通过前 1–2 层偏差识别并**选择性重算 Top-15% 的 HKVD Token** 修补跨块交叉注意力，并与 KV 加载 I/O 流水线重叠，最终将 6K RAG Prefill 的 TTFT 从 `2.4 s` 压回 **`0.7–0.9 s`**（降幅 $2.5\text{--}3\times$）且端到端回答准确率基本无损（详见 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/)）。

</details>
