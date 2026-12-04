---
id: constrained-decoding
title: 语法受限解码引擎
titleEn: Constrained Decoding FSM
stage: 交叉专题层
stageEn: Cross-Stack Infra
stageOrder: 1
order: 2
prereqs: []
crossPrereqs: [structured-tool-call, continuous-batching]
status: todo
deliverable: 拆解 XGrammar 掩码重叠原理，手写极简 JSON Schema FSM LogitsProcessor 并实测吞吐开销
---

# 语法受限解码引擎

> **定位**：依赖 Prompt 祈祷 + Pydantic 捕获异常重试来保障 Agent 工具调用 JSON 合法，不仅无法做到 100% 合规，还会触发高昂的多轮重试延迟。**Constrained Decoding（语法受限解码）** 将形式语言自动机直接下沉到推理引擎的采样层，在每步 Decode 精确封禁非法 Token，实现“首跳 100% 合法 + 微秒级零感知开销”。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：大模型每次吐字前都会给词表里十几万个候选词打分（Logits）；**语法受限解码**就是在模型抽签前的最后一微秒，把所有“接在后面会破坏 JSON 语法”的词分数强制改写成 $-\infty$（抽中概率 0%），逼着它 100% 吐出合法格式。
- **生活类比（填表防错镂空尺 + 印章快进）**：
  - 以前靠 Prompt 祈祷模型“请务必只输出 JSON，千万别写废话”，就像口头叮嘱小朋友在白纸上工整填表——稍微分心就会多写一句“好的，以下是 JSON：”导致程序解析崩溃重来。
  - **语法掩码（FSM Logits Mask）** 就像盖在纸上的一块动态**镂空模板尺**：当前格子只允许填 `true` 或 `false`，尺子就把其余 128,000 个字全遮死，笔尖根本落不到非法位置；
  - **Jump-Forward 快进** 更聪明：遇到表里印死的固定字段名（如 `","code":`），根本不用等小朋友一笔一画慢慢写，直接“啪”一下盖个印章整段跳过！
- **极简可跑玩具（12 行纯 Python 演示 $-\infty$ 掩码如何秒杀高分乱码）**：

```python
import math
vocab = ["{", "}", "true", "JUNK"]
logits = [0.2, -1.0, 1.5, 99.0]             # 模型发疯给乱码 JUNK 打了全场最高分 99.0
allowed = [True, False, False, False]       # 当前在 JSON 开头，只允许输出 '{'
masked = [s if ok else -math.inf for s, ok in zip(logits, allowed)]
best_tok = vocab[max(range(len(vocab)), key=lambda i: masked[i])]
print("无掩码选出:", vocab[max(range(len(vocab)), key=lambda i: logits[i])])
print("加掩码选出:", best_tok, "| 掩码后得分:", masked)
```

> 接下来进入 `§1` 与 `§2`，你将看到工业界 XGrammar 如何在 128K 超大词表下用“99% 离线预编译 + CPU/GPU 重叠”把这套镂空尺压缩到 `<40 μs`。

### 0.4 初学者高频误区 vs 真实系统（Myth vs Reality）

| 常见直觉误区（Myth） | 真实生产系统物理现实（Reality） | 工程后果与反制铁律 |
| :--- | :--- | :--- |
| **误区 1**：“把非法 Token 的 Logits 设为 `0.0` 就不会选中它了吧？” | Softmax 中 $e^{0} = 1$！当合法 Token 的原始 Logits 全为负数（如 `-3.5`）时，设为 `0.0` 反而把所有非法乱码捧成了全场最高概率，系统瞬间吐出彻底崩坏的乱码！ | 掩码非法位必须严格置为 **`-inf`（或 FP16 安全下界 `-1e9` / `torch.finfo(dtype).min`）**，并在 Kata `--mode bugs` 里亲眼复现 `0.0` 误掩码事故。 |
| **误区 2**：“受限解码会拖慢 GPU 推理速度，因此只适合离线批处理、不适合线上高并发。” | 朴素逐 Token 跑正则确实慢（50–200 ms/step），但 **XGrammar 99% 静态切分 + CPU/GPU 异步重叠** 可把净增 ITL 压至 **$< 40\,\mu\text{s}$**，配合 **Jump-Forward 快进** 省去 25%–40% 确定性解码步数，宏观看甚至**比自由解码更快**。 | 在生产 vLLM / SGLang 显式开启 `--grammar-backend xgrammar`，并对相同 JSON Schema 做 `schema_hash` 跨请求编译缓存。 |
| **误区 3**：“只要套上严格 JSON Schema 受限解码，Agent 任务准确率一定更高。” | 如果 Schema 强制模型第 1 个 Token 就直接吐最终分类标签或复杂参数 JSON，等于强行封杀自然语言思维链（CoT），在复杂数学与代码推理上准确率可能**反降 10%–25%**！ | 坚持“先思考后约束”铁律：Schema 首字段设为自由文本 `"thought"` / `"plan"`，或对推理模型启用两阶段文法（`</think>` 之前完全自由，闭合后切换严格 JSON 掩码）。 |
| **误区 4**：“只要禁止跨符号 BPE Token（如 `": "`、`"},\n"`），就能避免字符级语法和 Subword 词表错位。” | 强行抹杀高频跨符号组合 Token 会迫使模型退化到低频单字符 Token，不仅把输出长度拉长 30%–60%，更会严重扭曲模型训练期习得的条件概率分布导致重复胡言。 | 必须离线在字符级 DFA/PDA 上逐字节模拟全部 128K 词表 Token 的转移路径，完整保留合法的跨符号 BPE Token，并在 Jump-Forward 边界执行局部重分词。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在生产级 Agent 系统中，只要使用 7B~32B 中小尺寸或 FP8/INT4 量化模型执行复杂嵌套 Tool Calling，自由生成就会频繁出现三大顽疾：

1. **格式幻觉与重试雪崩**：多一层 Markdown 代码块包裹、漏掉闭合大括号、把 `int` 写成字符串或编造未声明的枚举值。一旦触发外层重试，整条多轮上下文重新排队，端到端延迟直接翻倍。
2. **大词表朴素校验的性能灾难**：现代模型词表规模普遍达到 $|V| = 128\text{K}\sim 152\text{K}$（Llama-3 / Qwen2.5）。若每步 Decode 在 CPU 上逐个遍历 128K 个 Token 跑正则或 JSON 解析，单步耗时可达 **50~200 ms**，直接把 15 ms/token 的 GPU 解码拖垮成 CPU 瓶颈。
3. **固定模板键名浪费大量 Decode 步数**：一次 Tool Call 中的 `{"thought": "`, `", "tool_name": "`, `", "arguments": {` 等确定性结构字符可能占到 30%~40% 的输出 Token，本不需要 GPU 逐个做昂贵的自回归前向推理。

```mermaid
flowchart LR
    A["JSON Schema / Regex / EBNF"] --> B["离线语法编译器 (DFA / PDA)"]
    B --> C["词表切分 (99% 上下文无关预计算 + 1% 上下文相关)"]
    C --> D["CPU 异步掩码线程 (与 GPU Forward 重叠)"]
    E["GPU Transformer Decode Forward"] --> F["Logits Bitmask 融合 (非法置 -inf)"]
    D --> F
    F --> G{"唯一确定转移链?"}
    G -->|"是 (Jump-Forward)"| H["压缩 FSM 快进跳过多步 Decode"]
    G -->|"否"| I["正常采样并推进自动机状态"]
    H --> E
    I --> E
```

## 2. 核心原理深挖

### 2.1 形式语言编译管线：DFA vs CFG + PDA

不同复杂度的结构化协议对应不同的乔姆斯基文法层级：

- **正则表达式 / 扁平 JSON Schema → 确定性有限自动机（DFA / FSM）**：状态集合 $Q$ 有限且可在请求到达前完全展开。只需在运行时维护单个整型状态 `state_id`，查表即可获得合法转移集合，开销最低。
- **任意递归嵌套 JSON / SQL / Python → 上下文无关文法（CFG / EBNF）+ 下推自动机（PDA）**：正则无法匹配任意深度的括号配对（泵引理决定）。因此必须编译为带显式调用栈的 PDA，每当进入子规则（如嵌套对象或数组）时压栈，闭合时弹栈。

### 2.2 分词边界错位难题（Tokenization Misalignment）

为什么不能直接在字符级过滤输出？因为 LLM 的输出单位是 **BPE Subword Token**，而语法规则定义在 **字节 / 字符级**，两者存在严重错位：

- **跨终结符 Token**：词表中常见 `": "`、`"},\n  \""`、`true,` 这类同时跨越冒号、引号、逗号甚至换行的超级 Token。若只按单个语法终结符切分就会误杀高频 Token，导致生成概率分布严重畸变。
- **半截 Token**：一个多字节 UTF-8 中文字符或长关键字（如 `false` 被拆成 `fa` + `lse`）在单个 Token 内部尚未到达语法终结态，但仍是合法的中间前缀。

**正确解法（前缀自动机离线索引）**：对词表中的每个 Token $v \in V$，将其解码为原始字节串 $s_v$；在状态 $q$ 下，从 $q$ 出发逐字节驱动自动机转移，只要中途不落入死态（Dead State），即判定 $v$ 在状态 $q$ 下合法，并将其计入位图 `mask[q][v] = 1`。

### 2.3 XGrammar 的三大极致优化（从 50 ms 压到 < 40 μs）

`mlc-ai/xgrammar` 之所以成为 vLLM 与 SGLang 的默认受限解码引擎，核心在于解决了 CFG+PDA 在 128K 词表上的速度瓶颈：

1. **上下文无关 vs 上下文相关 Token 切分**：
   - 对 PDA 的任意当前栈顶规则位置 $p$，词表中 **99%+ 的 Token** 仅凭当前局部规则就能确定是否合法（**Context-Independent Tokens**），无需查看调用栈下层！这部分在语法编译期预计算为紧凑的 **Adaptive Token Mask**（根据稀疏度自适应存成位图或 Token ID 列表）。
   - 只有极少数（<1%，如 `}`、`]`、`,` 等可能触发弹栈的边界 Token）属于 **Context-Dependent Tokens**，在运行时结合当前 PDA 栈动态检查。每步 CPU 需动态判断的 Token 数从 128,000 暴降到几百个！
2. **持久化执行栈（Persistent Execution Stack）**：采用树形共享节点存储 PDA 栈帧，支持 $O(1)$ 压栈/弹栈、多分支并行展开与 Speculative Decoding 拒绝后的零拷贝状态回滚。
3. **CPU-GPU 异步重叠（Mask Overlap）**：在第 $t$ 步 GPU 执行 Transformer Forward（耗时通常 10~30 ms）的**同时**，CPU 后台线程基于第 $t-1$ 步已采样的 Token 推进自动机并算好第 $t$ 步的位图掩码（< 40 μs），Forward 结束瞬间只需一次极轻量的 CUDA Bitmask Kernel 把非法 Logits 置为 $-\infty$。端到端 ITL 几乎零额外开销！

### 2.4 Jump-Forward Decoding 与模型推理质量保护

- **Jump-Forward / Compressed FSM Decoding（SGLang）**：当自动机进入确定性链条（例如生成完 `thought` 闭合引号后，下一步必然依次输出 `, "tool_name": "`）时，引擎不逐个 Token 做 Decode，而是沿着 FSM 单出边一路快进提取整段确定字符串，将其重新 Tokenize 后作为一个小型 Prefill 块直接写入 KV Cache，直接省下 5~15 步 Decode。
- **警惕“语法牢笼”损害推理质量**：实证研究表明，若 Schema 强迫模型第 1 个 Token 就直接吐最终分类标签或复杂参数，剥夺了模型用自然语言展开思维链（CoT）的空间，任务准确率会显著下滑。**工程铁律**：在 Agent Tool Schema 中将 `"reasoning"` / `"thought"` 设为首字段（自由字符串），或采用两阶段语法（先自由思考至 `</think>`，再无缝切换进严格 JSON Schema）。

### 2.5 手算演练（Worked Numerical Walkthrough）：128K 词表掩码内存、微秒级重叠与 Jump-Forward 提速账

用真实的 Llama-3 / Qwen2.5 规格（词表 $|V| = 128{,}256$、单步 GPU Decode 耗时 $T_{\text{gpu}} = 18\text{ ms}$、Batch Size $B = 64$），逐项算清受限解码的物理账本：

1. **单状态 `int32` Bitmask 显存/内存开销**：
   - 每个 Token 占 1 bit，单个状态全词表位图大小：

     $$
     M_{\text{bitmask}} = \left\lceil \frac{128{,}256}{32} \right\rceil \times 4\text{ B} = 4{,}008 \times 4\text{ B} = \mathbf{16.03\text{ KB}}
     $$

   - 当并发 $B = 64$ 条请求各自维护 1 份当前步位图，每步通过 PCIe Gen5（$50\text{ GB/s}$）从 CPU H2D 拷贝到 GPU 的总数据量仅：

     $$
     64 \times 16.03\text{ KB} = \mathbf{1.03\text{ MB}} \quad \Longrightarrow \quad T_{\text{H2D}} \approx \frac{1.03\text{ MB}}{50\text{ GB/s}} \approx \mathbf{20.6\,\mu\text{s}}
     $$

   - 在 H100（$3.35\text{ TB/s}$ HBM 带宽）上执行 `apply_token_bitmask_inplace`（读 1 MB bitmask + 读写 $64 \times 128{,}256 \times 2\text{ B} \approx 16.4\text{ MB}$ BF16 Logits），理论内核耗时仅 **$33.8\text{ MB} / 3.35\text{ TB/s} \approx 10\,\mu\text{s}$**！

2. **朴素全词表遍历 vs XGrammar 99%/1% 切分耗时对比**：
   - **朴素在线检查**：每步需在 CPU 对全部 128,256 个 Token 逐一解码并尝试驱动 PDA 转移（假设每 Token 需 $0.6\,\mu\text{s}$），单请求单步耗时 $128{,}256 \times 0.6\,\mu\text{s} \approx \mathbf{77\text{ ms}}$；64 并发下直接把 18 ms 的 GPU 拖死成 **CPU 吞吐暴跌 $4.3\times$ 以上**。
   - **XGrammar 切分**：99.2%（127,230 个）Context-Independent Token 离线查预编译位图耗时 **$< 2\,\mu\text{s}$**；仅剩 0.8%（~1,026 个）Context-Dependent 边界 Token 需在线查持久化 PDA 栈，单请求约 **$32\,\mu\text{s}$**。在 8 核 CPU 线程池并发下，64 条请求的掩码生成总计仅 **$0.26\text{ ms} \ll T_{\text{gpu}} = 18\text{ ms}$**！
   - 经异步重叠后，单步有效耗时：

     $$
     T_{\text{step}}^{\text{eff}} = \max(18\text{ ms},\; 0.26\text{ ms}) + 0.03\text{ ms} = \mathbf{18.03\text{ ms}} \quad (\text{吞吐损失仅 } \mathbf{0.17\%}!)
     $$

3. **Jump-Forward 确定性快进步数与端到端收益**：
   - 假设一次包含 4 个固定键名的嵌套 Tool Call 共生成 80 tokens，其中固定键名与结构串（`{"thought":"`, `","tool_name":"`, `","arguments":{"query":"`, `","top_k":`, `}}`）共占 **28 tokens（35%）**，分布在 5 段确定性单出边链上：
   - **普通受限解码**：80 步 Decode $\times 18\text{ ms} = \mathbf{1{,}440\text{ ms}}$；
   - **Jump-Forward 快进**：省去 28 步自回归 Decode（仅需 52 步 Decode），多出 5 次微型 Prefill（每次平均 5.6 tokens，与当前 Batch Chunked Prefill 融合耗时仅 ~1.5 ms/次），总耗时 $= 52 \times 18 + 5 \times 1.5 = \mathbf{943.5\text{ ms}}$ —— **不仅 100% 语法合法，端到端延迟反而比自由解码快 34.5%！**

### 2.6 选型决策树与临界拐点矩阵（Decision Tree & Scaling Thresholds）

```mermaid
flowchart TD
    S0["需要约束 LLM 输出特定格式/协议"] --> Q1{"语法是否含任意深度递归嵌套 (复杂 JSON / SQL / 代码)?"}
    Q1 -->|"否 (纯枚举/固定正则/扁平 JSON)"| Q2{"是否追求极致零维护或已在 vLLM/SGLang 线上?"}
    Q2 -->|"生产引擎内"| XG["默认选 XGrammar 后端 + schema_hash 编译缓存"]
    Q2 -->|"轻量离线脚本/教学"| OUT["Outlines DFA 预索引足够清晰"]
    Q1 -->|"是 (嵌套 Tool Schema / EBNF)"| XG
    XG --> Q3{"输出是否含 25%+ 固定模板键名且未开启激进投机解码?"}
    Q3 -->|"是"| JF["开启 SGLang Compressed FSM Jump-Forward + 局部重分词"]
    Q3 -->|"否"| OV["纯 CPU/GPU 异步掩码重叠 (兼容 Speculative Rollback)"]
    JF --> Q4{"任务是否需要复杂多步推理?"}
    OV --> Q4
    Q4 -->|"是"| COT["强制 thought 首字段或两阶段 </think> 切换文法"]
    Q4 -->|"否 (纯抽取/路由分类)"| DIRECT["直接约束结构化 JSON Schema"]
```

| 决策维度 | Prompt + 外层重试 | Outlines（DFA） | XGrammar（CFG+PDA） | XGrammar + Jump-Forward |
| :--- | :--- | :--- | :--- | :--- |
| **语法合规保证** | 85%–98%（量化小模型易崩） | 100%（限正则/有限嵌套） | **100%**（支持任意递归 CFG） | **100%** |
| **单步 CPU 延迟（128K 词表）** | 0（但重试惩罚 $2\times\text{–}3\times$） | $< 50\,\mu\text{s}$（首次编译秒级） | **$< 40\,\mu\text{s}$**（编译 10–100 ms） | **$< 40\,\mu\text{s}$ + 跳过 25%–40% 步** |
| **投机解码回滚成本** | 无状态 | 需拷贝/重放 DFA 轨迹 | **$O(1)$ 零拷贝持久化栈 Rollback** | 需与草稿验证边界协同（常按场景互斥开关） |
| **主要工程风险** | 尾延迟重试雪崩 + 死循环 | 复杂 Schema 编译超时/状态爆炸 | 动态 schema 爆掉缓存导致 CPU 毛刺 | 粗暴拼接字符串引发 BPE 重分词分布漂移 |

### 2.7 生产事故与排障手册（Production War Stories & Debugging Playbook）

#### 事故 1：动态用户 Schema 缓存雪崩（Grammar Compilation Storm）
- **故障现象**：某 Multi-Agent 平台允许每个请求动态携带不同业务表的 JSON Schema。上线后集群平时 ITL 稳定 18 ms，但每逢整点定时任务触发，所有请求的 TTFT 突然从 200 ms 飙升到 3.5 秒，GPU 利用率跌到 10%，CPU 核打满 100%。
- **第一性原理根因**：研发把带时间戳或唯一 `request_id` 注释字段的原始 JSON Schema 字符串直接当作 `CompiledGrammar` 缓存键！导致几乎每个请求都缓存未命中，高频触发 XGrammar CPU 编译器（单次复杂 Schema 编译 40–120 ms），几十并发瞬间把推理进程控制线程（Python GIL + 编译线程池）彻底塞满，GPU 饥饿空转！
- **排障定位与永久修复**：
  1. 监控指标直看 `grammar_compile_time_ms` 与 `grammar_cache_hit_ratio`（事故时命中率 `< 2%`）；
  2. 在计算 `schema_hash` 前对 JSON Schema 执行**规范化清洗（Canonicalization）**：剔除 `description` / `title` / 注释等不影响自动机结构的元字段，对键名递归排序后再做 SHA-256，命中率瞬间拉回 **98%+**；
  3. 为语法编译器配置独立低优先级线程池与单次编译硬超时（如 500 ms），并在请求进入 GPU 队列前异步预编译。

#### 事故 2：EOS / Tool 停止符遗漏导致的“无限空白符死循环”
- **故障现象**：接入自研 EBNF 文法约束工具调用后，模型准确生成了合法的闭合大括号 `}`，但没有停止生成，反而一口气输出了 2,048 个空格/换行符直到触发 `max_tokens` 截断，浪费 15× Decode 算力。
- **第一性原理根因**：模型微调时在 Tool Call 结束后习惯输出专属停止符（如 `<|eot_id|>` 或 `<|im_end|>`），而自研文法编译器只把标准 `<eos>` 接入了自动机的接受态（Accept State），且正则允许 JSON 末尾存在 `\s*`（任意尾随空白）。模型想吐 `<|im_end|>` 却被位掩码置成了 $-\infty$，被迫只能不断选唯一合法的空格与换行直到打满长度上限！
- **排障定位与永久修复**：
  1. 打印接受态下 `mask == True` 的全部合法 Token ID 列表，立刻发现 `<|im_end|>` / `<|eot_id|>` 被误封禁；
  2. 将当前模型 `stop_token_ids` 全集显式并入所有接受态的合法位图，并严禁 JSON 闭合后允许无界 `\s*` 尾随空白；
  3. 每次切换底座模型或更新 Chat Template 时，自动化跑一条“接受态合法停止符断言测试”。

#### 事故 3：Jump-Forward 边界未做局部重分词导致参数乱码（OOD Retokenization Drift）
- **故障现象**：团队魔改引擎开启 Jump-Forward 快进后，吞吐提升了 38%，但线上 SQL 生成 Tool 的语义准确率离奇下降 11%，经常在参数值开头吐出莫名其妙的转义反斜杠或重复键名。
- **第一性原理根因**：模型前一步刚输出完 `"search`（未闭合引号），自动机检测到闭合引号加上固定键名 `","arg":"` 是唯一出边链，于是直接对 `","arg":"` 单独 `encode()` 并硬拼到原序列末尾。然而在 BPE 词表里，`search"` 原本是合并 Token，强行切碎后产生了模型预训练/微调阶段极少见过的异常碎片边界序列（OOD Tokenization），扰乱了后续 Attention 的条件分布！
- **排障定位与永久修复**：
  1. 抽取坏案例对比 `tokenizer.encode(full_text)` 与 Jump-Forward 拼接出的 `token_ids`，立刻可见边界处多了 1–2 个被撕裂的碎片 Token；
  2. 参照 SGLang `xgrammar_backend.py` 实现**边界回退 + 局部重分词**：回退末尾 1–2 个可能跨边界的 Token（对应回退 KV 槽位），将尾部文本与快进字符串合并重分词后一次性作为微型 Prefill 写回准确 KV Cache。

## 3. 工程实战与最小可运行代码

下面是一份纯 Python + PyTorch 可直接运行的极简 JSON Schema FSM `LogitsProcessor`：完整实现了**字符级状态机 → BPE 词表离线预索引 → 位掩码施加 → Jump-Forward 确定性快进**，并内置微秒级开销压测（零外部权重依赖即可直接运行验证）。

```python
"""极简 JSON FSM LogitsProcessor + Jump-Forward 解码演示（可直接运行）。"""
import json
import time
from dataclasses import dataclass, field
import torch


@dataclass
class CharDFA:
    """最小字符级 DFA，支持固定键值 JSON: {"tool":"(calc|search)","arg":"[a-z0-9_]+"}"""
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    accept_states: set[int] = field(default_factory=set)

    @classmethod
    def build_tool_json_dfa(cls) -> "CharDFA":
        dfa = cls()
        s = 0
        # 1) 固定前缀 '{"tool":"'
        for ch in '{"tool":"':
            dfa.transitions.setdefault(s, {})[ch] = s + 1
            s += 1
        # 2) 枚举分支: calc | search
        branch_start = s
        end_tool = 100
        for name, base in [("calc", 20), ("search", 40)]:
            cur = branch_start
            for i, ch in enumerate(name):
                nxt = end_tool if i == len(name) - 1 else base + i
                dfa.transitions.setdefault(cur, {})[ch] = nxt
                cur = nxt
        # 3) 固定中段 '","arg":"'
        s = end_tool
        for ch in '","arg":"':
            dfa.transitions.setdefault(s, {})[ch] = s + 1
            s += 1
        # 4) 参数正文 [a-z0-9_]+
        arg_loop = s + 1
        valid_arg_chars = "abcdefghijklmnopqrstuvwxyz0123456789_"
        for ch in valid_arg_chars:
            dfa.transitions.setdefault(s, {})[ch] = arg_loop
            dfa.transitions.setdefault(arg_loop, {})[ch] = arg_loop
        # 5) 固定结尾 '"}'
        close_1 = arg_loop + 1
        close_2 = arg_loop + 2
        dfa.transitions.setdefault(arg_loop, {})['"'] = close_1
        dfa.transitions.setdefault(close_1, {})["}"] = close_2
        dfa.accept_states.add(close_2)
        return dfa

    def step_string(self, state: int, text: str) -> int | None:
        cur = state
        for ch in text:
            nxt = self.transitions.get(cur, {}).get(ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def jump_forward(self, state: int) -> tuple[str, int]:
        """沿唯一出边压缩快进，返回确定性字符串与新状态。"""
        out: list[str] = []
        cur = state
        while len(self.transitions.get(cur, {})) == 1 and cur not in self.accept_states:
            ch, nxt = next(iter(self.transitions[cur].items()))
            out.append(ch)
            cur = nxt
        return "".join(out), cur


class MiniFSMLogitsProcessor:
    def __init__(self, dfa: CharDFA, id_to_token: list[str], eos_id: int) -> None:
        self.dfa = dfa
        self.vocab_size = len(id_to_token)
        self.eos_id = eos_id
        # 1) 离线构建词表级状态转移图，并反向 BFS 剪除无法抵达接受态的死胡同分支
        all_states = set(dfa.transitions.keys()) | dfa.accept_states
        rev_adj: dict[int, set[int]] = {}
        raw_edges: dict[int, list[tuple[int, int]]] = {st: [] for st in all_states}
        for st in all_states:
            for tid, piece in enumerate(id_to_token):
                if tid == eos_id or not piece:
                    continue
                nxt = dfa.step_string(st, piece)
                if nxt is not None:
                    raw_edges[st].append((tid, nxt))
                    rev_adj.setdefault(nxt, set()).add(st)
        live, queue = set(dfa.accept_states), list(dfa.accept_states)
        while queue:
            cur = queue.pop()
            for prev in rev_adj.get(cur, ()):
                if prev not in live:
                    live.add(prev)
                    queue.append(prev)
        # 2) 为所有可达活状态预编译 State -> Valid Token Boolean Mask
        self.state_masks: dict[int, torch.Tensor] = {}
        self.token_next_state: dict[tuple[int, int], int] = {}
        for st in live:
            mask = torch.zeros(self.vocab_size, dtype=torch.bool)
            if st in dfa.accept_states:
                mask[eos_id] = True
            for tid, nxt in raw_edges[st]:
                if nxt in live:
                    mask[tid] = True
                    self.token_next_state[(st, tid)] = nxt
            self.state_masks[st] = mask

    def apply_mask(self, state: int, logits: torch.Tensor) -> torch.Tensor:
        mask = self.state_masks[state].to(logits.device)
        return logits.masked_fill(~mask, float("-inf"))


def demo_and_bench() -> None:
    # 模拟含单字符回退与跨符号 BPE Token（如 '","arg":"', '"}'）的词表
    vocab = ["<eos>", "{", "}", '"tool"', ":", '"', "calc", "search", '","arg":"', "foo", "bar", "_1", '"}', "BAD_JSON", "```"]
    dfa = CharDFA.build_tool_json_dfa()
    proc = MiniFSMLogitsProcessor(dfa, vocab, eos_id=0)

    # 1) 100 次随机噪声 Logits 采样，验证 100% 合法 JSON + Jump-Forward
    torch.manual_seed(42)
    valid_cnt, total_steps_normal, total_steps_jf = 0, 0, 0
    for use_jf in (False, True):
        for _ in range(100):
            state, text = 0, ""
            while state not in dfa.accept_states:
                if use_jf:
                    jumped, state = dfa.jump_forward(state)
                    text += jumped
                    if state in dfa.accept_states:
                        break
                logits = torch.randn(len(vocab))
                masked = proc.apply_mask(state, logits)
                tid = int(torch.distributions.Categorical(logits=masked).sample())
                if tid == 0:
                    break
                text += vocab[tid]
                state = proc.token_next_state[(state, tid)]
                if use_jf:
                    total_steps_jf += 1
                else:
                    total_steps_normal += 1
            obj = json.loads(text)
            assert obj["tool"] in ("calc", "search") and len(obj["arg"]) > 0
            if not use_jf:
                valid_cnt += 1
    # 2) 微基准：查表掩码耗时
    logits = torch.randn(len(vocab))
    t0 = time.perf_counter()
    for _ in range(10000):
        _ = proc.apply_mask(0, logits)
    avg_us = (time.perf_counter() - t0) * 1e6 / 10000
    print(f"JSON 合规率: {valid_cnt}/100 (100%) | 平均步数: 普通={total_steps_normal/100:.1f} vs Jump-Forward={total_steps_jf/100:.1f} | 掩码耗时={avg_us:.1f} us/step")


if __name__ == "__main__":
    demo_and_bench()
```

### 本节实验预期定量输出对照表

| 运行脚本 / 实验环节 | 关键观察指标 | 健康参考值 | 异常信号与排查指向 |
| :--- | :--- | :--- | :--- |
| `0` 节极简玩具 | 高分乱码 `JUNK (99.0)` 掩码前后选中词 | 无掩码选 `JUNK` → 加掩码 100% 选 `{`，非法位为 `-inf` | 若非法位写成 `0.0`，当合法位 logits 为负时会反选乱码 |
| `demo_and_bench()`（本节代码） | JSON 合规率 / 普通 vs Jump-Forward 平均步数 / 掩码耗时 | `100/100 (100%)`；步数降 **35%–55%**；查表耗时 `< 30 us/step` | 若出现 `KeyError` 或 `json.loads` 报错，说明反向 BFS 死胡同剪枝漏删死态边 |
| Lab 1（真实 151K 词表） | 在线遍历 vs 离线预计算位图单步延迟 | 延迟降幅 **$\ge 100\times$**（从 ~80 ms 压至 `< 1 ms`） | 若内存暴涨，需对稀疏状态切换为 Accepted Token ID 列表（Adaptive Mask） |
| Lab 2（单卡 XGrammar） | 合规率 / Decode 吞吐损失 / `thought` 前置准确率 | 语法合规 **100%**；吞吐损失 **< 5%**；`thought` 前置显著挽回推理掉点 | 若吞吐损失 $> 10\%$，检查是否关闭异步重叠或未命中 Schema 编译缓存 |

### 工程落地 8 项上线前核对清单（Checklist）

1. **严格 `-inf` 掩码不变量**：断言所有非法位在 Softmax 前为 `-inf`（绝非 `0.0`），并断言每个活跃非终止态至少存在 1 个合法 Token（杜绝全 `-inf` 产生 `NaN` 崩溃）；
2. **多停止符接受态全覆盖**：同时将 `<eos>`、`<|eot_id|>`、`<|im_end|>` 等模型原生停止符接入自动机接受态，严防无限空白符死循环；
3. **Schema 规范化编译缓存**：剥离 `description/title` 注释并排序字段后计算 `schema_hash`，保障线上编译缓存命中率 `> 95%`；
4. **CPU/GPU 流水线重叠验证**：在 Nsight Systems 轨迹上确认 CPU 掩码线程完全藏在 GPU Forward 窗口内，无主线程同步阻塞；
5. **Jump-Forward 局部重分词保护**：开启快进时必须校验拼接边界 Token 与整串重新分词的一致性，杜绝 OOD 碎片 Token 污染分布；
6. **推理质量防“语法牢笼”**：复杂决策类 Tool Schema 强制前置 `"thought"` 自由文本字段，或对思考模型采用 `</think>` 两阶段切换文法；
7. **投机解码与回滚协同**：若同时开启 Speculative Decoding，验证拒绝 $k$ 个草稿 Token 后持久化 PDA 栈 `Rollback(k)` 与串行逐个采样完全同态；
8. **编译超时与降级隔离**：为超大/恶意正则设置编译超时与最大状态数上限，避免单个异常客户端把推理服务 CPU 核打满。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `dottxt-ai/outlines`、`mlc-ai/xgrammar` 与 `sgl-project/sglang` 放到同一套形式语言 × 推理引擎协同视角下观察，现代语法受限解码的演进本质上是对**三道核心系统瓶颈**的逐层击穿：

1. **文法表达能力瓶颈（FSM/DFA vs CFG/PDA）**：`Outlines` 将正则表达式和 JSON Schema 编译为确定性有限自动机（DFA），在扁平结构下查表复杂度为 $O(1)$，但受泵引理限制无法原生表达任意深度的递归嵌套 JSON、SQL 或编程语言语法（强行展开嵌套深度会导致状态空间指数爆炸）。`XGrammar` 升级为字节级上下文无关文法（CFG/EBNF）+ 下推自动机（PDA），原生覆盖任意递归嵌套结构与复杂 Tool Calling Schema。
2. **128K 词表在线校验瓶颈（全表遍历 → 99% 离线预计算位图）**：朴素 CFG 解析器每步需对 $|V|\approx 128\text{K}\sim 152\text{K}$ 个 BPE Token 逐一试跑自动机，单步 CPU 耗时 50–200 ms，远超 GPU 前向本身。`XGrammar` 的决定性突破在于发现：**在任意 PDA 栈顶规则位置，词表中超过 99% 的 Token 的合法性完全不依赖调用栈下层上下文**（Context-Independent Tokens），可离线编译为紧凑的自适应位掩码；运行时仅需对不到 1% 的跨规则边界 Token（Context-Dependent Tokens）查栈验证，将每步 CPU 掩码开销直接压至 **$<40\,\mu\text{s}$**。
3. **端到端解码步数与延迟瓶颈（CPU-GPU 异步重叠 + Jump-Forward 快进）**：
   - **异步掩码重叠**：有效单步耗时满足

     $$
     T_{\text{step}}^{\text{eff}} = \max\!\left(T_{\text{gpu\_fwd}},\; T_{\text{cpu\_mask}}\right) + T_{\text{bitmask\_kernel}}
     $$

     由于 $T_{\text{cpu\_mask}}<40\,\mu\text{s}\ll T_{\text{gpu\_fwd}}\approx 10\text{–}30\text{ ms}$，只要在后台线程与 GPU Forward 重叠推进自动机状态，外显 ITL 增量几乎归零。
   - **压缩 FSM 快进（SGLang Jump-Forward）**：Tool Calling JSON 中固定键名与结构符号（如 `{"status": "`, `", "arguments": {`）往往占输出 Token 的 $f_{\text{det}}\approx 25\%\text{–}40\%$。沿唯一出边链确定性快进后将整段字符串作为微型 Prefill 一次性回填 KV Cache，把 $k$ 次内存带宽受限的 Decode 折叠为 1 次算力密集的 Prefill，**让受限解码在宏观上反而比自由解码更快**。

#### 三大标杆受限解码引擎架构对比

| 维度 | `dottxt-ai/outlines` | `mlc-ai/xgrammar` | `sgl-project/sglang`（XGrammar + Compressed FSM） |
| :--- | :--- | :--- | :--- |
| **底层形式自动机** | Regex → Interegular DFA（纯 FSM） | 字节级 EBNF / CFG + **持久化 PDA 栈** | 生产默认挂 XGrammar，正则/确定性子图融合压缩 FSM |
| **递归嵌套 JSON / 代码语法** | 需人为截断嵌套深度（易状态爆炸） | **原生支持任意递归嵌套**与完整 JSON Schema | 完整继承 XGrammar 表达力 |
| **128K 词表每步 CPU 开销** | 查表 $O(1)$（但首编构建慢，纯 Python 需秒级） | **$<40\,\mu\text{s}$**（99%+ 上下文无关预编译 + <1% 查栈） | **近零感知开销**（重叠调度器完全藏进 GPU Forward） |
| **Jump-Forward 确定性快进** | 早期实验支持，与批处理引擎解耦较松 | 引擎侧聚焦高速掩码，配合调度器触发快进 | **深度内建**：跨边界重分词防分布漂移 + 微型 Prefill 回填 KV |
| **投机解码（Speculative）兼容性** | 状态回退需拷贝/重放 | 持久化树形栈支持 **$O(1)$ 零拷贝 `Rollback`** | 支持多步回滚与高并发 Continuous Batching 协同 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `mlc-ai/xgrammar`：99% 词表静态切分、持久化栈与位掩码融合

精读核心 C++ 源码路径即可吃透微秒级受限解码的全部底层机关：

- **离线词表切分与自适应压缩（`cpp/grammar_compiler.cc`、`cpp/compiled_grammar_impl.h`）**：
  - 编译 JSON Schema / EBNF 为字节级有限状态机集合后，编译器对每个规则位置 $p$ 离线模拟全部 128K BPE Token 的字节串转移：若某个 Token 在当前规则内部即落入死态（必非法）或完全留在当前规则内未触碰规则退出边（必合法），即归入 **Context-Independent Tokens**（实测占 128K 词表的 **99%+**）；只有可能触碰规则末尾并引发 PDA 弹栈（如 `}`、`]`、`,`、闭合引号 `"` 等）的极少数 Token（**<1%**）被标记为 **Context-Dependent Tokens**。
  - 为压低内存占用，`AdaptiveTokenMask` 根据单个规则位置的合法 Token 稀疏度自动选型：稠密时存原始 `int32` Bitset（128K 词表仅占 $\lceil 128256/32\rceil \times 4\text{ B} \approx 16\text{ KB}$），极稀疏时直接存排序后的 Accepted Token ID 列表，极稠密时存 Rejected Token ID 列表。
- **持久化执行栈与回滚（`cpp/grammar_matcher.cc`、`cpp/support/persistent_stack.h`）**：
  - PDA 的调用栈不采用扁平 `std::vector` 深拷贝，而是以<strong>父指针共享节点树（Persistent Execution Stack）</strong>维护多个并行解析分支。`AcceptToken` 推进状态、`FillNextTokenBitmask` 合并静态预计算位图与动态查栈结果（仅校验那几百个上下文相关 Token），`Rollback(num_tokens)` 只需将栈顶历史指针回退 $k$ 步即可完成 $O(1)$ 恢复——这直接打通了与 Speculative Decoding 拒绝回退的兼容。
- **GPU 位掩码融合与编译缓存取舍**：
  - CPU 产出的压缩位掩码（`[batch_size, ceil(|V|/32)]` 的 `int32` 张量）异步拷贝至 GPU，由轻量化 CUDA Kernel `apply_token_bitmask_inplace` 在 $<10\,\mu\text{s}$ 内按位将非法 Logits 置为 $-\infty$。
  - **关键工程取舍**：复杂嵌套 JSON Schema 的首次编译仍需 10–100 ms CPU 时间，因此生产服务必须以 `schema_hash` 为键维护跨请求 `CompiledGrammar` 缓存池；同时注意 BPE 特殊控制符（EOS/Tool 停止符）必须准确接入接受态，否则模型在 JSON 闭合后无法停止生成。

#### 2) `dottxt-ai/outlines`：JSON Schema → Regex → DFA 离线索引范本

- **核心阅读路径**：`outlines/fsm/json_schema.py`（`build_regex_from_schema` 递归将 JSON Schema 字段类型、必填项、枚举和顺序约束翻译为正则表达式）、`outlines/fsm/guide.py`（`RegexGuide` 与 `create_states_mapping` 离线遍历词表建立 `dfa_state -> allowed_token_ids` 哈希索引）。
- **核心教学价值与取舍**：代码结构极度直观，是亲手理解“BPE 跨符号 Token 如何沿字符级 DFA 转移”与“离线索引把在线验证降为 $O(1)$ 查表”的最佳入口；但在生产侧，纯 DFA 面对递归 Schema、大型正则并集或超长字符串约束时状态数易膨胀，且缺少持久化 PDA 栈，因此主流推理引擎普遍将其作为正则轻场景后端，而将复杂 JSON/CFG 切换至 `XGrammar`。

#### 3) `sgl-project/sglang`：异步重叠调度与 Jump-Forward 跨边界重分词

- **核心阅读路径**：`python/sglang/srt/constrained/xgrammar_backend.py`（`XGrammarGrammarBackend` 负责后台编译缓存，`XGrammarGrammar` 封装 `fill_vocab_mask` 与 `try_jump_forward`）与 `python/sglang/srt/managers/scheduler.py`（Zero-Overhead Overlap Scheduler 在 GPU 执行当前 Batch Forward 时于 CPU 线程提前准备下一轮位掩码）。
- **Jump-Forward 隐蔽工程陷阱（Retokenization Boundary Hazard）**：
  - 当自动机检测到唯一确定路径（例如闭合上一个字段引号后紧跟 `", "arguments": {"`）并快进拼接字符串时，**不能直接把快进字符串独立 Tokenize 后粗暴拼到旧 Token 序列末尾**！因为 BPE 分词对边界敏感，直接拼接可能拆碎原本会被合并的高频跨符号 Token（如 `","`），产生训练分布从未见过的碎片 Token 序列（Out-of-Distribution Tokenization），导致后续参数生成质量暴跌。
  - SGLang 的正确解法是：在快进前检查末尾若干 Token 的字符边界，连同确定性字符串一起做<strong>局部重分词（Retokenization）</strong>并在必要时回退 1–2 个边缘 KV 槽位，再以单个微型 Prefill 块一次性写回准确 KV Cache。
  - **工程取舍**：Jump-Forward 在固定键名密集的 Tool Calling 中可节省 20%–40% Decode 步数；但当请求处于极短单字段输出或开启激进投机解码时，重分词与 Prefill 插入的调度同步成本可能抵消收益，需按输出结构密度开关控制。

### 4.3 核心论文精要与复现桥梁

1. **XGrammar（2024，`arXiv:2411.15100`）— *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models***（Dong et al.）
   - **核心问题**：如何在不牺牲上下文无关文法（CFG/EBNF）通用表达力的前提下，把 128K 大词表的受限解码单步开销从几十毫秒压缩至微秒级，使其在生产推理引擎中实现零吞吐损失。
   - **核心机制**：提出四大技术协同——① 词表静态切分（99%+ Context-Independent 离线 `AdaptiveTokenMask` + <1% Context-Dependent 在线查栈）；② 字节级 PDA 与树形持久化执行栈（$O(1)$ 分支与回滚）；③ 跨请求语法编译缓存与子规则复用；④ CPU 异步掩码计算与 GPU Transformer Forward 流水线重叠。
   - **定量洞察与单卡复现桥梁**：单步 CPU 掩码生成延迟 **$<40\,\mu\text{s}$**，较传统 CFG 受限解码提速高达 **100×**，在端到端 LLM 服务中吞吐开销接近于零。可对照本节点第 3 节 `MiniFSMLogitsProcessor` 完成 Lab 1（在 151K 真实 Qwen2.5 词表上对比在线遍历 vs 离线位图预计算），并在 Lab 2 中实测 SGLang/vLLM XGrammar 后端的合规率、ITL 增量与 `thought` 首字段准确率保护效果。
2. **Outlines（2023，`arXiv:2307.09702`）— *Efficient Guided Generation for Large Language Models***（Willard & Louf）
   - **核心问题**：形式化定义字符级正则/FSM 与 Subword BPE 词表之间的对齐语义，证明可将每步合法 Token 检索从 $O(|V|)$ 降至 $O(1)$ 查表。
   - **关键洞察与复现桥梁**：揭示了“不能粗暴封禁跨符号 BPE Token”这一概率分布保真原则；结合本节点第 3 节的反向 BFS 死胡同剪枝代码即可直观复现其状态→词表索引构建全过程。
3. **SGLang Compressed FSM（NeurIPS 2024）— *Efficient Execution of Structured Language Model Programs***（Zheng et al.）
   - **核心机制**：压缩 FSM 合并单出边状态实现 **Jump-Forward Decoding**，将确定性语法模板从逐 Token Decode 转化为一次微型 Prefill，配合局部重分词维持模型原生分布。
   - **定量洞察与复现桥梁**：在结构化 JSON 抽取与多字段 Tool Calling 基准上可将端到端解码吞吐提升 1.5×–3×；本节点第 3 节脚本已内置普通逐 Token 采样 vs `jump_forward()` 平均步数对比，可直接扩展接入真实单卡 SGLang 验证。

#### 跨阶段知识网络衔接

- **上层工具调用协议**：衔接 [`structured-tool-call`](/notes/01-agent-infra-basics/structured-tool-call/)，理解为什么生产 Agent 必须把 Schema 设计（`thought` 前置 / 严格枚举 / 两阶段 `</think>` 切换）与底层 XGrammar 联调，而非单靠外层重试。
- **推理引擎实战底座**：衔接 [`vllm-sglang-lab`](/notes/03-ai-infra-basics/vllm-sglang-lab/)，在单卡部署时显式开启 `--grammar-backend xgrammar` 并用 `/metrics` 监控编译耗时与 ITL。
- **下游融合项目集成**：在 [`capstone-build`](/notes/05-capstone-and-internship/capstone-build/) 中把 XGrammar 接入 Agent Gateway，彻底消灭多轮工具调用格式错误导致的重试长尾。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 + 论文 | **XGrammar** · 2024（`arXiv:2411.15100`） | 99% 上下文无关词表预编译位图、`AdaptiveTokenMask`、持久化 PDA 栈与 CPU-GPU 重叠（$<40\,\mu\text{s}$） | [`mlc-ai/xgrammar`](https://github.com/mlc-ai/xgrammar)（`cpp/grammar_matcher.cc` / `compiled_grammar_impl.h`） |
| 教学源码 + 论文 | **Outlines** · 2023（`arXiv:2307.09702`） | JSON Schema → Regex → Interegular DFA 与 BPE 词表离线索引、FSM vs PDA 边界对比 | [`dottxt-ai/outlines`](https://github.com/dottxt-ai/outlines)（`outlines/fsm/guide.py` / `json_schema.py`） |
| 生产引擎 + 论文 | **SGLang** · NeurIPS '24 | Compressed FSM Jump-Forward 确定性快进、边界重分词防分布漂移与异步重叠集成 | [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`srt/constrained/xgrammar_backend.py`） |

## 5. 知识掌握清单
- [ ] `[L1]` 理解采样层 `logits[~mask] = -inf` 相比外层 Prompt+重试的本质区别，并能解释为何误设为 `0.0` 会引发 Softmax 乱码灾难
- [ ] `[L1]` 能清晰区分 DFA（正则/扁平 JSON）与 CFG+PDA（任意递归嵌套 JSON/代码语法）的乔姆斯基表达能力差异
- [ ] `[L1]` 掌握避免“语法牢笼”损伤推理质量的 Schema 设计规范（`thought` 前置 / `</think>` 两阶段切换文法）
- [ ] `[L2]` 能解释 BPE 分词边界错位与跨符号 Token 问题，并推导字符级自动机 → `State -> Valid Token Bitset` 离线预索引及反向 BFS 死胡同剪枝算法
- [ ] `[L2]` 能手算 128K 词表单状态 Bitmask 内存大小（~16 KB）、H2D 拷贝耗时与 XGrammar 99% vs 1% 词表切分后的净增延迟（$<40\,\mu\text{s}$）
- [ ] `[L2]` 讲清 CPU 异步掩码计算与 GPU Transformer Forward 的流水线重叠公式 $T_{\text{step}}^{\text{eff}} = \max(T_{\text{gpu\_fwd}}, T_{\text{cpu\_mask}}) + T_{\text{kernel}}$
- [ ] `[L2]` 理解 SGLang Jump-Forward Decoding 的触发条件、微型 Prefill 回填 KV Cache 机制以及端到端提速计算
- [ ] `[L3]` 能解释持久化执行栈（Persistent Execution Stack）如何以 $O(1)$ 零拷贝实现多分支展开与 Speculative Decoding 拒绝回滚
- [ ] `[L3]` 能分析 Jump-Forward 粗暴拼接字符串导致的 BPE 边界重分词漂移（OOD Tokenization），并写出边界回退 + 局部重分词修复逻辑
- [ ] `[L3]` 能在生产中定位并修复“动态 Schema 击穿编译缓存导致 CPU 打满”与“接受态遗漏停止符导致无限空白符死循环”两类线上故障

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node constrained-decoding` 观察红灯（`TODO`），在 `labs/exercise.py` 实现 JSON FSM 预编译位掩码与 Jump-Forward 确定性快进直到全绿，再用 `--mode bugs` 复现 `0.0` 误掩码与非法输出故障（参考实现见 `labs/solution.py`）。

### Kata 验收契约表（Contract Matrix）

| 验证环节 | 入口命令 / 文件 | 核心不变量与通过门槛 | 故障注入对照（`--mode bugs`） |
| :--- | :--- | :--- | :--- |
| Tier 0 Red→Green Kata | `python scripts/run-labs.py --node constrained-decoding` | 预编译状态掩码剔除所有死胡同分支；非法位严格 `-inf`；随机噪声 Logits 采样 100% 产出合法 JSON；Jump-Forward 步数严格少于普通采样 | 掩码误用 `0.0` 导致高概率采出非法乱码；跳过死态剪枝导致采样卡死 |
| Lab 1 真实大词表压测 | `Qwen/Qwen2.5-0.5B-Instruct`（151K 词表） | 100/100 通过 Pydantic 校验；预计算位图单步 CPU 延迟较在线遍历下降 **$\ge 100\times$**（`< 1 ms/step`） | 朴素在线遍历单步卡顿 50–200 ms 拖垮 GPU |
| Lab 2 单卡 XGrammar 对照 | SGLang / vLLM `--grammar-backend xgrammar` | 语法合规率 **100%**；纯 Decode 吞吐损失 **< 5%**；量化对比 `thought` 前置对推理准确率的保护幅度 | 无 `thought` 首字段强约束导致复杂推理准确率显著下滑 |

### Lab 1：接入真实 HuggingFace Tokenizer 升级你的 FSM LogitsProcessor
- **执行步骤**：把第 3 节的 `MiniFSMLogitsProcessor` 接入真实小模型（如 `Qwen/Qwen2.5-0.5B-Instruct` 151K 词表），分别测试：① 每步在线遍历全词表（朴素法）；② 离线预计算位图索引（缓存法），在复杂 Tool Call Schema 上生成 100 条结果并校验 JSON Schema。
- **定量验收标准**：离线预计算版 100/100 通过 Pydantic 校验；单步 CPU 掩码延迟相比朴素在线遍历下降 **≥ 100×**（压至 **< 1 ms/step**），并记录首次编译索引耗时与内存占用。

### Lab 2：单卡 vLLM / SGLang 实测 XGrammar 端到端收益
- **执行步骤**：在单卡 SGLang 或 vLLM（显式指定 XGrammar 后端）上构造 100 条多层嵌套 Tool Calling 请求，对比三组策略：① 自由生成（无重试）；② 自由生成 + 失败 Pydantic 重试（最多 3 次）；③ XGrammar 受限解码（分别测 `thought` 前置 vs 无 `thought` 字段）。
- **定量验收标准**：输出对照表涵盖**语法合规率、任务语义准确率、P50/P95 端到端延迟、Decode 吞吐（tok/s）**；验证 XGrammar 语法合规率达 **100%** 且纯 Decode 吞吐损失 **< 5%**，同时量化对比 `thought` 前置对任务准确率的保护幅度。

### 进阶挑战任务（Stretch Challenges）

- **`[S1]` AdaptiveTokenMask 压缩器实现**：在 Lab 1 的 151K 词表预索引中实现三态自适应存储（合法率 `< 2%` 存 `int32` Accepted IDs、合法率 `> 98%` 存 Rejected IDs、其余存压缩 `int32` Bitset），统计 50 个状态的内存总压缩倍数。
- **`[S2]` 两阶段 `</think>` 推理-结构化切换自动机**：扩展 `MiniFSMLogitsProcessor`，实现自由文本思考态（允许任意非保留 Token 直到输出 `</think>`）→ 自动切换进严格 JSON Tool Call 态，并验证切换边界无任何非法字符泄漏。
- **`[S3]` 投机解码多步回滚（Rollback）一致性测试**：为你的 FSM/PDA 维护轻量级历史栈，随机生成草稿步数 $k \in [1, 5]$ 与随机接受位置 $a \in [0, k]$，断言 `advance(k)` 后执行 `rollback(k - a)` 得到的下一轮合法位掩码与逐步推进 $a$ 次完全按位相等。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 在词表规模 128K 的模型上，朴素受限解码为什么会彻底拖垮 GPU 吞吐？XGrammar 用哪三招把开销压到几乎为零？**

<details><summary>参考思路与定量要点</summary>

- **瓶颈根源**：GPU 单步 Decode 往往只需 10~25 ms；若每步在 CPU 上遍历 128K Token 跑语法解析器，单步 CPU 开销高达 50~200 ms，GPU 严重空转。
- **XGrammar 三板斧**：① **词表拆分**：99%+ 上下文无关 Token 离线编译为紧凑 Adaptive Token Mask，每步动态校验 Token 数从 128K 降至几百；② **持久化栈（Persistent Stack）**：树形共享 PDA 栈支持 $O(1)$ 分支与零拷贝回滚；③ **CPU-GPU 重叠**：CPU 掩码准备完全藏在 GPU Transformer 前向计算窗口里，单步净增延迟压到几十微秒以内。

</details>

2. **`[L1]` BPE 分词器的“跨符号 Token”（如 `"},\n  \""`）在构建语法掩码时会带来什么坑？如果简单禁止所有跨符号 Token 会发生什么？**

<details><summary>参考思路与定量要点</summary>

- **坑点**：语法规则定义在字符级，但一个 BPE Token 可能连续跨越多个自动机状态，甚至在某个状态走到一半停在中间节点。
- **禁止跨符号 Token 的后果**：模型训练时高频见过的组合 Token 被人为抹零，概率质量被迫转移到罕见单字符 Token 上，不仅拉长输出 Token 数（增加 Decode 步数与 KV 显存），还会扭曲模型原有的条件概率分布，导致生成退化或重复。正确做法是在字符级 DFA/PDA 上模拟整段 Token 字节串的状态转移。

</details>

3. **`[L2]` Jump-Forward Decoding 在什么条件下触发？快进写入的确定性字符串为什么不能直接忽略 KV Cache？且为何还必须警惕边界重分词问题？**

<details><summary>参考思路与定量要点</summary>

- **触发条件**：当前自动机状态仅存在唯一合法字符转移链路（非接受态且出度为 1），典型如 JSON 固定键名 `", "arguments": {"`。
- **必须回填 KV Cache**：快进只是跳过逐 Token 采样，后续生成的参数值仍需对这些固定键名做 Attention。引擎会把快进出的整段字符串重新 Tokenize，在下一步作为微型 Prefill 一次性前向写入 KV Cache，把 $k$ 次内存带宽受限的 Decode 合并成 1 次极快的 Prefill。
- **边界重分词防护**：不能把快进字符串独立分词后硬拼到旧 Token 末尾，否则可能撕碎原本会合并的跨边界 BPE Token 形成 OOD 碎片序列；需回退末尾 1–2 个边缘 Token 与快进串合并做局部重分词再回填 KV。

</details>

4. **`[L2]` 受限解码保证了 100% 语法正确，但它会不会拉低 Agent 的真实任务成功率？工程上如何规避？**

<details><summary>参考思路与定量要点</summary>

- **确实可能拉低质量**：两类常见伤害——① **剥夺思维链空间**（要求首 Token 直接输出枚举答案或复杂参数，模型来不及推理）；② **Tokenization 边界强扭**（不合理的正则强制切碎常见词导致概率畸变）。
- **规避方案**：① 在工具 Schema 中始终保留首字段 `"thought"` / `"plan"` 允许自由文本推理，再约束后续 `"tool_name"` 与 `"arguments"`；② 对支持 `<think>...</think>` 的推理模型采用两阶段文法，仅在闭合思考标签后开启严格 JSON 约束；③ 约束尽量贴近模型微调时的原生 Tool Call 格式模板。

</details>

5. **`[L2]` 为什么在构建 `MiniFSMLogitsProcessor` 的状态转移图时，除了检查字符转移合法，还必须执行一次“反向 BFS 死胡同剪枝”？漏做这一步会出现什么线上 Bug？**

<details><summary>参考思路与定量要点</summary>

- **死胡同状态（Dead-End State）的由来**：某些字符级 DFA 状态本身有合法入边，但如果词表中缺少能从该状态继续走到接受态（Accept State）的 BPE Token（例如某个长关键词只存在完整 Token、缺少后半截单字符 Token），一旦跳入该状态就会在下一步面临**全词表掩码全为 `False`（所有 Logits 都是 `-inf`）**；
- **线上崩溃**：全 `-inf` 进入 Softmax 立刻产出 `NaN`，触发 CUDA device-side assert 或把整个 Continuous Batching 批次拖崩！因此必须在离线构建索引时从接受态出发做反向 BFS，仅保留能抵达接受态的活状态与活转移边。

</details>

6. **`[L3]` 在同时开启 Speculative Decoding（草稿步数 $K=5$）与 XGrammar 受限解码的推理引擎中，草稿验证与自动机状态推进应当如何配合？为什么持久化执行栈（Persistent Stack）对此至关重要？**

<details><summary>参考思路与定量要点</summary>

- **草稿生成阶段受限**：若 Draft Model 自由生成草稿而仅在 Target 验证时套掩码，草稿在 JSON 结构边界处大概率吐出非法格式导致接受率暴跌；因此必须让 Draft Model 也同步受限于同一份语法状态机，连推 $K$ 步产生 $K$ 个语法合法草稿 Token；
- **部分拒绝后的回滚**：Target Model 并行验证后可能只接受前 $a$ 个 Token（$0 \le a \le K$），并在第 $a+1$ 步基于 Target 掩码后的分布重新采样修正 Token。此时语法匹配器必须把状态瞬间回退 $K - a$ 步；
- **持久化栈优势**：传统数组栈必须每步深拷贝整条调用栈快照（$O(D)$ 内存拷贝），而 XGrammar 的树形持久化栈每步仅挂接一个父指针节点，回滚 $K - a$ 步只是把当前指针移回历史节点索引，严格 **$O(1)$ 零拷贝**，彻底兼容高频投机回退。

</details>

7. **`[L3 · Staff 系统架构追问]` 你们的 Agent 推理平台支持 128 并发、200+ 种动态变化的工具 JSON Schema，目前线上采用“自由生成 + 失败 Pydantic 重试”，结果 P99 延迟高达 6.8 秒、小模型格式错误率 14%。请分三轮阐述如何改造为基于 XGrammar 的零感知受限解码架构，并同时防住性能退化、推理掉点与缓存风暴。**

<details><summary>参考思路与 Staff 三轮深度回答要点</summary>

- **第 1 轮（端到端架构与延迟账）**：
  - 在推理引擎层（SGLang / vLLM）接入 `--grammar-backend xgrammar`，关闭外层格式重试循环，直接把 14% 的二次重算排队延迟清零；
  - 核算 128 并发 128K 词表每步掩码传输仅 $128 \times 16\text{ KB} \approx 2\text{ MB}$（H2D + CUDA bitmask kernel 总计 $< 60\,\mu\text{s}$），CPU 后台线程池计算掩码完全重叠进 ~20 ms GPU Forward 中，纯单步 ITL 增幅 $< 0.5\%$；
  - 对固定键名占比 $> 30\%$ 的多字段 Tool Call 开启 SGLang Jump-Forward + 边界局部重分词，再额外砍掉 25%–35% 解码步数。
- **第 2 轮（编译缓存风暴与多停止符防雷）**：
  - 动态工具 Schema 在进入编译器前先做 Canonicalization（剥离动态注释/`description`/字段排序后求 SHA-256），共享全节点 LRU `CompiledGrammar` 缓存池并支持按公共子规则（如通用 JSON 字符串/数字子自动机）复用；
  - 强制自动化测试校验所有原生停止符（`<|eot_id|>` / `<|im_end|>` / `<eos>`）均合法接入接受态，禁止闭合后无界 `\s*`，消灭死循环截断事故；
  - 为未知恶意/病态正则设定 300 ms 编译熔断阈值与独立低优线程池，绝不阻塞主推理事件循环。
- **第 3 轮（质量保护与灰度验证闭环）**：
  - 为防“语法牢笼”杀伤推理能力，规定复杂工具调用统一采用 `</think>` 两阶段切换文法或强制首字段 `"thought"` 自由文本；
  - 灰度 A/B 对照不仅看 **JSON 合规率（99.9%+ → 100%）** 与 **P99 延迟（6.8 s → < 2.2 s）**，更必须在离线 Eval Harness 上死盯 **端到端任务 pass@1 / pass^3 准确率不降反升** 后再全量推开。

</details>
