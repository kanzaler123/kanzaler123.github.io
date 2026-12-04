---
id: otel-tracing
title: OTel 全链路追踪体系
titleEn: OTel GenAI Tracing
stage: 隔离观测层
stageEn: Sandbox & Tracing
stageOrder: 2
order: 1
prereqs: [durable-execution, multi-agent-orch]
crossPrereqs: []
status: todo
deliverable: 接入兼容 OTel GenAI 语义的 Span 采集，输出含耗时瀑布图与 Token/缓存成本拆解的报告
---

# OTel 全链路追踪体系

> **没有可观测性，优化 Agent 就是盲人摸象**：传统 Web 服务的请求是一条线性 RPC 链路（耗时 50ms、状态码 `200/500` 一目了然）；而生产级 Agent 一次用户请求背后，往往嵌套着 15 轮推理迭代、3 个并发子 Agent、20 次 MCP 工具调用与代码沙箱执行，墙钟耗时 48 秒、最终输出了一句看似通顺却完全错误的结论。传统文本日志和 HTTP Access Log 对这类故障毫无办法——你必须建立基于 **OpenTelemetry（OTel）** 的结构化全链路 Span 追踪体系，向下承接 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 与 [multi-agent-orch](/notes/02-agent-infra-advanced/multi-agent-orch/) 的复杂异步拓扑，向上为 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/) 与 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 输送高保真事实底座。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话大白话本质

给 Agent 一次任务里的每一轮思考、每一次工具调用和每一笔缓存折扣贴上<strong>父子编号（Span 树）</strong>和**高精度秒表**，把“慢了 30 秒、返回 200 OK 却莫名多花 4 倍钱”的概率型黑盒，展开成一张一眼定位真凶的**耗时瀑布图与 Token 账单**。

### 0.2 生活类比：跨省快递物流单 + 急诊科并行会诊单

用两个生活画面同时理解 **Trace 因果树** 与 **关键路径（Critical Path）**：

- **物流总单号与分段扫码 = `trace_id` + 嵌套 `Span`**：快递从下单到签收慢了 3 天，如果系统只给你一句“状态：已送达（HTTP 200 OK）”，你根本不知道堵在哪儿；贴上统一的物流总单号（`trace_id`）和每一站的进出扫码时间戳（`Span`），展开一看立刻发现“分拣站 A 卡了 68 小时、省外干线只用 4 小时”，精准止损。
- **医院急诊科并行化验 = 并发扇出与关键路径**：急诊室同时把病人的血常规（10 分钟）、胸片（15 分钟）和核酸 PCR（45 分钟）并行送检。三项检查的**累计工时**是 $10 + 15 + 45 = 70$ 分钟，但决定病人何时拿到诊断书的<strong>真实墙钟耗时（关键路径）</strong>只有 45 分钟——你花重金把血常规从 10 分钟优化到 1 分钟，病人等待时间一秒都不会少！多 Agent 并发调用工具时的性能优化同理：不算出关键路径，90% 的优化都是在做无用功。

### 0.3 极简可跑玩具（16 行体验“父子 Span 嵌套计时 + 缓存命中率成本对比”）

```python
import time
from contextlib import contextmanager

spans, stack = [], []
@contextmanager
def span(name: str, **attrs):
    parent = stack[-1] if stack else None
    t0 = time.perf_counter() * 1000
    stack.append(name)
    try: yield
    finally:
        stack.pop()
        spans.append((parent, name, round(time.perf_counter() * 1000 - t0, 1), attrs))

with span("agent.run"):
    with span("llm.chat", input_tok=4000, cached_tok=3400): time.sleep(0.03)
    with span("tool.pytest"): time.sleep(0.02)
for p, n, ms, a in spans: print(f"{p or 'ROOT'} -> {n}: {ms}ms | attrs={a}")
```

运行输出（先子后父结束，清晰保留嵌套因果边）：

```text
agent.run -> llm.chat: 30.4ms | attrs={'input_tok': 4000, 'cached_tok': 3400}
agent.run -> tool.pytest: 20.3ms | attrs={'...': ...}
ROOT -> agent.run: 51.1ms | attrs={}
```

> 注意：上面 16 行玩具用的是全局 `stack` 列表，在单线程里没问题，但在 Python `asyncio.gather` 多 Agent 并发下会瞬间**串树崩溃**——这正是第 2.3 节引入 `contextvars.ContextVar` 的根本原因。

**进入本节前记住这 3 个词**：
1. **Trace & Span 树**：一次完整任务共用一个 128-bit `trace_id`，内部每步操作各自是一个带 64-bit `span_id` 与 `parent_span_id` 的节点，构成嵌套因果 DAG。
2. **`contextvars` 与 `traceparent`**：进程内异步并发靠 `ContextVar` 隔离父子关系不串树，跨进程 HTTP/MCP/A2A 靠 W3C `traceparent` 请求头接力。
3. **GenAI 语义指标**：把 `gen_ai.usage.input_tokens`、`gen_ai.usage.cache_read.input_tokens`、`gen_ai.usage.output_tokens` 与 `gen_ai.response.finish_reasons` 绑定进 Span，专抓“返回 200 却悄悄失血”的隐性故障。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） | 踩坑的真实代价 |
| :--- | :--- | :--- |
| **误区 1：“用 Python `logging` 打结构化 JSON 日志再加个 `request_id` 就够了，上 OpenTelemetry 是大厂过度设计。”** | **平铺日志无法还原并行嵌套拓扑，也算不出关键路径与独占耗时（Exclusive Time）。** 当一个主管 Agent 并发派生 3 个子 Agent、每个子 Agent 再通过 MCP 调沙箱和 vLLM 时，`request_id` 只能把 60 行杂乱日志归到一堆，既不知道哪个工具归属哪个子 Agent 的第几轮推理，也无法跨语言（Python → Go 沙箱 → C++ 推理引擎）对齐时钟；更致命的是，手写私有日志格式会让你彻底锁死在自研脚本里，无法零代码切换 Langfuse / Arize Phoenix / Grafana Tempo。 | 每次排查线上慢请求都要人工 `grep` 三个服务的日志文件拼时间线，平均定位耗时（MTTR）动辄 2 小时以上。 |
| **误区 2：“监控面板显示接口 99.9% 返回 `HTTP 200 OK`、P50 延迟正常，说明线上 Agent 非常健康。”** | **Agent 线上 70% 的高损故障是“HTTP 200 静默失血”！** 例如：某次改动在 System Prompt 头部拼入秒级时间戳，KV Prefix Cache 命中率从 85% 跌到 0%，月度 Token 账单暴涨 3.8 倍；或模型因 `max_tokens` 截断（`finish_reason="length"`）导致 JSON 解析失败并被框架静默吞错重试 3 次；或上下文压缩误删约束导致答非所问。传统 RED（Rate/Error/Duration）指标对这三类事故几乎全盲。 | 直到月底收到多出 \$29,000 的账单或大客户投诉质量滑坡，团队才后知后觉发版引入了退化。 |
| **误区 3：“为了排障方便，把每步完整的 Prompt、工具返回体全部同步上报给观测平台，数据越全越好。”** | **三大生产灾难同步引爆**：① 同步导出（`SimpleSpanProcessor`）会在每次 Span 结束时阻塞 Python Event Loop 数十毫秒，观测后端一抖动直接拖垮主站；② 单个 Coding Agent 读取大文件或日志输出动辄 150KB，15 轮对话累加 2MB 直接击穿 OTLP gRPC 默认 4MB 帧上限并每周写爆数 TB ClickHouse；③ 未脱敏的原始工具入出参直接把用户手机号、`Authorization: Bearer` 令牌与 `sk-` API Key 裸奔进分析库，触发严重数据合规事故。 | 观测系统从“救火队”变成“纵火犯”：引发线上 P99 雪崩、存储账单反超业务服务器、安全审计勒令停服整改。 |

---

## 1. 为什么必须解决它？（第一性原理、定量痛点与全景架构）

传统微服务调用是**浅树、确定性、低成本**的（一次电商下单平均 6~8 个 Span，单次计算成本不足 \$0.00001）；而多轮 Multi-Agent 执行是**深树、概率性、二次方成本膨胀**的。

### 1.1 定量算一笔账：一次 15 轮 Multi-Agent 请求的隐藏延迟与账单黑洞

以生产环境一个典型的 **Coding / Deep Research Agent** 为例：完成一次复杂任务需要 **15 轮迭代**、触发 **3 个并发子 Agent** 与 **20 次 MCP / 沙箱工具调用**。假设基础 System Prompt + Tool Schema 为 `3,000 tokens`，每轮新增工具返回与推理历史 `800 tokens`，输出 `250 tokens`：

- **输入 Token 的二次方累计（Prefix 重复投喂）**：

  $$
  T_{\text{in,total}} = \sum_{t=1}^{15} \bigl(3000 + 800(t - 1)\bigr) = 15 \times 3000 + 800 \times \frac{14 \times 15}{2} = 45{,}000 + 84{,}000 = 129{,}000 \text{ tokens}
  $$

  输出 Token 累计 $T_{\text{out,total}} = 15 \times 250 = 3{,}750 \text{ tokens}$。
- **隐形成本断崖（按主流前沿模型 \$3.00/1M 输入、\$0.30/1M 缓存命中、\$15.00/1M 输出计费）**：

| 运行工况（均返回 `HTTP 200 OK`） | 缓存命中率 | 未命中输入成本 | 缓存命中成本 | 输出成本 | 单次任务总成本 | 月跑 10 万次总账单 | 端到端 P95 墙钟延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **健康基线（前缀稳定 + 并行工具）** | 85% | \$0.05805 | \$0.03290 | \$0.05625 | **\$0.1472** | **\$14,720 / 月** | **14.2 s** |
| **事故 A：System Prompt 插入动态时间戳** | **0%** | \$0.38700 | \$0.00000 | \$0.05625 | **\$0.4433 (+201%)** | **\$44,325 / 月** | **26.8 s (Prefill 排队)** |
| **事故 B：3 轮静默 Pydantic 校验重试 + 工具超时** | 75% | \$0.11900 | \$0.03570 | \$0.07800 | **\$0.2327 (+58%)** | **\$23,270 / 月** | **48.6 s (木桶拖尾)** |

仅一个“在 System Prompt 头部加了 `datetime.now()`”的 1 行代码失误，就能在**错误率 0.00%** 的情况下让团队每月静默失血 **\$29,605**！

### 1.2 生产 Agent 四大可观测性痛点

1. **账单与延迟“隐形失血”（Prefix Cache 悄悄失效）**：不仅动态时间戳会击穿缓存，Python `set` 无序序列化工具列表、每步从头部滑窗截断历史消息、或在多副本 vLLM/SGLang 集群中未启用 Prefix-Aware 路由（详见 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/)），都会让 `cache_read.input_tokens` 归零、TTFT 从 350ms 恶化至 3.8s。
2. **多 Agent 并发下的尾延迟黑洞（Straggler Amplification）**：一次研究任务墙钟耗时 48 秒，用户以为模型推理变慢；拉出嵌套瀑布图才发现，`worker-1` 和 `worker-3` 都在 4 秒内完成，主控一直在同步 `asyncio.gather` 空等 `worker-2` 内部某个 MCP 工具的第 3 次连接超时重试（耗时 39 秒）。
3. **静默逻辑失败（HTTP 200 却答非所问）**：工具调用返回了空数组、上下文编译器（[context-compiler](/notes/01-agent-infra-basics/context-compiler/)）把关键格式约束裁剪掉了、或模型输出因 `max_tokens` 被截断（`finish_reason="length"`）导致工具调用解析降级——这些不会抛出传统异常栈，必须把**决策上下文属性**绑定到每一个 Span 上。
4. **跨进程与跨语言追踪断链**：一次 Agent 任务跨越 FastAPI 网关（Python）→ Agent Runtime（Python `asyncio`）→ MCP Server（Node/TypeScript 或 Python）→ 代码执行沙箱（Go/Firecracker，见 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/)）→ vLLM 推理引擎（Python/C++）。任何一跳忘记透传 W3C `traceparent`，调用树就会碎成满地孤儿片段。

### 1.3 端到端全链路追踪与异步观测全景架构

```mermaid
sequenceDiagram
    participant U as "Client / API Gateway"
    participant R as "Agent Runtime (invoke_agent)"
    participant L as "LLM Gateway / vLLM (chat)"
    participant M as "MCP Tool Server (execute_tool)"
    participant S as "Sandbox Daemon (sandbox.exec)"
    participant C as "OTel Collector (Tail Sampling + PII Redact)"
    participant DB as "ClickHouse / Langfuse / Phoenix"

    U->>R: "HTTP POST /run (注入或生成 128-bit trace_id)"
    Note over R: "Span: agent.step[1] -> context.compile (contextvars 隔离)"
    R->>L: "HTTP + traceparent: 00-{trace}-{span1}-01"
    L-->>R: "SSE First Token (TTFT=320ms) + Usage(in=4200, cached=3600, out=180)"
    R->>M: "MCP JSON-RPC + _meta.traceparent: 00-{trace}-{span2}-01"
    M->>S: "gRPC Exec + metadata.traceparent: 00-{trace}-{span3}-01"
    S-->>M: "exit_code=0, cpu_ms=140, mem_peak_mb=96"
    M-->>R: "Tool Result + Artifact SHA-256 Ref"
    R-->>U: "Final Answer (热路径零阻塞 put_nowait)"
    R--)C: "Async BatchSpanProcessor -> OTLP/gRPC (脱敏后批量刷盘)"
    M--)C: "Async OTLP/gRPC Export"
    S--)C: "Async OTLP/gRPC Export"
    C->>DB: "尾部采样决策: 100%留错误/慢/贵 Trace, 5%留正常 Trace"
```

---

## 2. 核心原理深挖

### 2.1 OTel 核心数据模型、5 层 Span 拓扑与关键路径数学

OpenTelemetry 用统一的树状有向无环图（DAG）描述分布式执行过程：

- **`Trace`**（128-bit `trace_id`，32 位小写十六进制）：对应一次完整的用户任务（一次 Agent Run），串联所有跨进程与跨协程操作。
- **`Span`**（64-bit `span_id` + `parent_span_id`）：代表一段带起止单调高精度时间戳的逻辑工作单元，核心构成包含：
  - **`SpanKind`**：区分 `INTERNAL`（内部逻辑/上下文编译）、`CLIENT`（发起 LLM/MCP RPC）、`SERVER`（接收请求）、`PRODUCER / CONSUMER`（异步队列派发）；
  - **`Attributes`**：低基数结构化键值对（模型名、Token 数、工具名、错误码）；
  - **`Events`**：Span 生命周期内的离散时间点（如流式响应首个 Token 到达 `gen_ai.first_token`、触发熔断重试 `retry.attempt`）；
  - **`Links`**：用于非父子因果关联（例如批处理多个用户请求合并成一个 GPU Batch，或 Durable Execution 从中断检查点恢复后关联前一次 Trace）；
  - **`Status`**：`UNSET` / `OK` / `ERROR`（及错误描述）。

#### 生产级 Agent 的 5 层标准 Span 拓扑

1. **`invoke_agent <agent_id>`（根 Span / 子 Agent 根 Span）**：记录 `gen_ai.agent.id`、`gen_ai.conversation.id`、总步数、累计美元成本、终态（`completed / degraded / budget_exceeded / loop_broken`）。
2. **`agent.step`（单轮规划-执行周期）**：对应状态机的一轮循环（见 [agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/)）；在多 Agent 编排中，并发扇出的子 Agent 在其下嵌套子级 `invoke_agent`。
3. **`context.compile`（上下文编译与内存检索）**：记录编译前后 Token 数、裁剪/压缩段落数、RAG 检索召回文档 ID 与耗时，专治“上下文丢约束”。
4. **`chat <model>`（LLM 推理调用）**：记录 `TTFT`、`TPOT`、输入/缓存命中/缓存写入/输出 Token、`finish_reasons` 与解码温度。
5. **`execute_tool <tool_name>` / `sandbox.exec`（执行面）**：记录工具名、规范化参数哈希、重试次数、沙箱退出码、CPU/内存峰值与外置大输出 Artifact URI。

#### 关键路径（Critical Path）与独占耗时（Exclusive Time）的严格数学定义

初学者写瀑布图分析器时最常犯两个数学错误：**① 把所有子 Span 时长直接相加，结果得出 `占比 175%` 或负数独占时间**；**② 优化了非关键路径上的并发分支，上线后用户感知延迟纹丝不动**。

设任意 Span $u$ 的起止时间区间为 $I(u) = [s_u, e_u]$，其直接子节点集合为 $\mathcal{C}(u)$：

1. **包含耗时（Inclusive Duration）**：

   $$
   D_{\text{inc}}(u) = e_u - s_u
   $$

2. **独占耗时（Exclusive / Self Duration）——必须用区间并集而非求和**：

   $$
   D_{\text{self}}(u) = D_{\text{inc}}(u) - \mu\!\left(\bigcup_{v \in \mathcal{C}(u)} \bigl([s_v, e_v] \cap [s_u, e_u]\bigr)\right)
   $$

   其中 $\mu(\cdot)$ 为一维实数区间并集的勒贝格测度（工程实现：把子区间按起点排序后合并重叠区间，再求合并后各互不相交区间的长度和）。**只有用区间并集，并发扇出节点 $u$ 的独占耗时才恒满足 $D_{\text{self}}(u) \ge 0$**，精确反映框架调度、序列化与协程切换的真实开销！
3. **关键路径（Critical Path）回溯算法**：
   - 借鉴 Google *Dapper* 与 Meta *Canopy* 的阻塞边分析：在同步等待扇出（如 `await asyncio.gather(t1, t2, t3)`）中，父节点在所有子节点完成前被阻塞，因此**最后一个结束的子节点 $v^* = \arg\max_{v \in \mathcal{C}(u)} e_v$ 位于关键路径上**，而更早结束的并行兄弟节点 $v \ne v^*$ 的耗时被完全隐藏（Slack $= e_{v^*} - e_v > 0$）。
   - 沿根 Span 递归分解非重叠的阻塞阶段，得到的路径节点耗时之和**严格等于根 Span 的真实墙钟耗时** $D_{\text{wall}} = \sum_{w \in \text{CP}} D_{\text{self}}(w)$。优化任何不在 $\text{CP}$ 上的 Span 对降低端到端延迟的边际收益为 **0**！

---

### 2.2 OTel GenAI Semantic Conventions（2025 规范）与精准缓存计费模型

遵循社区标准 `open-telemetry/semantic-conventions` 的 GenAI 语义约定，能让你的埋点无需改一行业务代码，同时无缝接入 **Langfuse**、**Arize Phoenix**、**Grafana Tempo**、**Datadog LLM Observability** 与 **Pydantic Logfire**。

| 标准属性键（Attribute Key） | 类型与示例值 | 工程排障与成本核算价值 |
| :--- | :--- | :--- |
| `gen_ai.operation.name` | `invoke_agent` / `chat` / `execute_tool` / `embeddings` | 强制对齐有限操作枚举，用于统一看板聚合 |
| `gen_ai.provider.name`（旧 `gen_ai.system`） | `openai` / `anthropic` / `vllm` / `sglang` | 区分上游供应商与自建推理集群稳定性 |
| `gen_ai.request.model` / `gen_ai.response.model` | 请求 `gpt-4o`；实际响应 `gpt-4o-2024-11-20` | 锁定底层快照漂移，定位上游静默切版本导致的退化 |
| `gen_ai.usage.input_tokens` | 整数（如 `6000`） | 追踪上下文二次方膨胀拐点 |
| `gen_ai.usage.cache_read.input_tokens` | 整数（如 `4800`；兼容早期 `cache_read_input_tokens`） | 计算缓存命中率 $\text{HitRate} = \frac{T_{\text{cache\_read}}}{T_{\text{in,total}}}$ |
| `gen_ai.usage.cache_creation.input_tokens` | 整数（Anthropic 首次写入前缀缓存产生，常为 1.25× 价） | 避免只算省钱漏算首轮缓存写入溢价 |
| `gen_ai.usage.output_tokens` | 整数（如 `300`；推理模型含 `reasoning_tokens`） | 核算最昂贵的 Decode 成本，识别思维链啰嗦失控 |
| `gen_ai.response.finish_reasons` | 字符串数组（`["stop"]` / `["tool_calls"]` / `["length"]`） | 秒级发现隐性截断导致的畸形 JSON 工具调用 |
| `gen_ai.server.time_to_first_token` | 浮点秒数（TTFT，如 `0.34`） | 区分 Prefill 排队/缓存失效 vs Decode 生成慢 |
| `gen_ai.server.time_per_output_token` | 浮点秒数（TPOT，如 `0.018`） | 衡量 GPU 显存带宽与 Batch 并发压力 |
| `gen_ai.tool.name` / `gen_ai.tool.call.id` | `sandbox.pytest` / `call_abc123` | 精确对齐 LLM 发出的调用指令与实际工具执行 Span |
| `error.type` / `tool.retry_count` | `TimeoutError` / `2` | 识别高故障工具与重试放大倍数 |

#### 跨供应商 Token 计费口径的隐蔽深坑（务必统一归一化！）

在多模型路由网关中，直接照搬 API 返回的 `input_tokens` 算账是**极高频的真实财务 Bug**：
- **OpenAI / DeepSeek / vLLM 口径**：`prompt_tokens`（即 `input_tokens`）**已经包含**了 `cached_tokens`！未命中数必须做减法：

  $$
  T_{\text{uncached}} = \max\bigl(0,\; T_{\text{input}} - T_{\text{cache\_read}}\bigr)
  $$

- **Anthropic Claude 口径**：API 返回的 `usage.input_tokens` **仅代表未命中部分**，不包含 `cache_read_input_tokens` 和 `cache_creation_input_tokens`！总输入 Token 为三者之和：

  $$
  T_{\text{in,total}}^{\text{Anthropic}} = T_{\text{input}}^{\text{raw}} + T_{\text{cache\_read}} + T_{\text{cache\_creation}}
  $$

**最佳实践**：在 Tracer 写入 Span 属性前统一归一化为 OTel 语义（`gen_ai.usage.input_tokens` 表示总输入，`gen_ai.usage.cache_read.input_tokens` 表示其中缓存命中部分，`gen_ai.usage.cache_creation.input_tokens` 表示缓存写入部分），然后用统一公式精准核算每条 Span 美元成本：

$$
C_{\text{span}} = \frac{T_{\text{uncached}}}{1000} R_{\text{in}} + \frac{T_{\text{cache\_read}}}{1000} R_{\text{read}} + \frac{T_{\text{cache\_creation}}}{1000} R_{\text{write}} + \frac{T_{\text{out}}}{1000} R_{\text{out}}
$$

同时严格遵守 **低基数 Span 命名规范**：Span 名必须写成 `chat qwen2.5-32b`、`execute_tool mcp.search_code`，**绝对禁止**把 `user_id`、`session_id` 或动态路径拼进 Span 名（如 `execute_tool read_file /tmp/u_9921.py`），否则会将 Prometheus / ClickHouse 衍生指标的基数瞬间拉爆到千万级。

---

### 2.3 跨协程与跨进程上下文传播：`contextvars`、W3C `traceparent` 与 MCP/A2A 边界

Agent 追踪最容易出 Bug 的地方不在“打点本身”，而在**上下文传播（Context Propagation）**。必须同时守住“进程内”与“跨进程”两条边界。

#### 1) 进程内并发：`contextvars.ContextVar` 的底层机制与 3 个隐形陷阱

Python 3.7+ 的 `contextvars` 底层基于不可变持久化数据结构 **HAMT（Hash Array Mapped Trie）**，以 $O(1)$ 写时复制（Copy-on-Write）为每个 `asyncio.Task` 维护独立上下文字典：

- **正常情况**：调用 `asyncio.create_task()` 或 `asyncio.gather()` 时，事件循环自动执行 `contextvars.copy_context()`，子协程拿到当前父 Span 的快照；子协程内 `set()` 新 Span 时只修改自己的独立分支，绝不会污染兄弟协程。
- **陷阱 A：忘记 `reset(token)` 导致跨请求污染**。Web 框架（如 FastAPI/Uvicorn）或连接池复用协程/线程时，若 Span 退出未在 `finally` 中调用 `var.reset(token)`，下一个完全无关用户的请求会继承上一个请求的 `trace_id`！
- **陷阱 B：`ThreadPoolExecutor.submit()` 不会自动拷贝 `contextvars`！** 当 Agent 把阻塞型工具（如 `psycopg2` 同步查库、本地 PDF 解析）扔进 `loop.run_in_executor(executor, fn)` 时，工作线程里的 `_CURRENT_TRACE_ID.get()` 会瞬间变成 `None`，导致所有子 Span 断链成为孤儿 Root Span！必须改用 Python 3.9+ 的 `asyncio.to_thread(fn)`（内部已自动 `contextvars.copy_context().run`）或显式封装 `ctx = contextvars.copy_context(); executor.submit(ctx.run, fn)`。
- **陷阱 C：跨协程边界 `yield` 的异步生成器**。在 `async def gen(): with tracer.span(...): yield chunk` 中，如果消费方在不同 Task 中迭代或提前 `aclose()` 触发 GC 清理，调用 `reset(token)` 会直接抛出 `ValueError: <Token> was created in a different Context`！流式 LLM 场景必须由外层调用方或显式 `Span.end()` 生命周期管理，而非在 `async generator` 内套上下文管理器。

#### 2) 跨进程边界：W3C Trace Context 规范与四类 Agent 传输协议

跨进程调用严格遵循 **W3C Trace Context Level 1/2** 标准，核心载体是固定 55 字节的 `traceparent` 字符串与可选的厂商扩展 `tracestate`：

```text
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
             ^^ ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ ^^^^^^^^^^^^^^^^ ^^
             |  |                                |                └─ trace-flags (8-bit hex: bit0=sampled, 01=采样)
             |  |                                └─ parent-id (16 lowercase hex, 64-bit, 禁止全 0)
             |  └─ trace-id (32 lowercase hex, 128-bit, 禁止全 0)
             └─ version (2 hex, 当前规范 00; 拒绝 ff)
```

W3C 规范的严格校验红线（也是本节 Kata `parse_traceparent` 的契约要点）：
1. 必须恰好 4 段以 `-` 分隔；`version` 不可为 `ff`；
2. `trace_id` 必须为 32 位合法十六进制字符，且**绝不能全为 0**（`00000000000000000000000000000000` 属于非法无效 ID）；
3. `parent_span_id` 必须为 16 位合法十六进制字符，且**绝不能全为 0**；
4. `trace_flags` 必须为 2 位合法十六进制字符。

在 Agent 四类跨进程协议中的标准注入位置：

| 传输边界 | 标准载体位置 | 关键工程细节 |
| :--- | :--- | :--- |
| **HTTP / REST（Agent → LLM Gateway / vLLM）** | HTTP Header `traceparent`、`tracestate`、`baggage` | `baggage` 携带低基数租户/实验标 `tenant=acme,exp=v2` 方便路由与分桶分析 |
| **gRPC（Agent → Sandbox Daemon）** | `grpc.aio` Trailing/Initial Metadata（全小写键 `traceparent`） | 利用 OTel gRPC Client/Server Interceptor 自动注入提取 |
| **MCP（Model Context Protocol，见 [mcp-protocol](/notes/01-agent-infra-basics/mcp-protocol/)）** | Streamable HTTP 走 HTTP Header；JSON-RPC / `stdio` 走 `params._meta.traceparent` | MCP 2025 规范明确保留 `_meta` 字段用于分布式追踪透传，Server 端不可将其传给工具业务入参 |
| **A2A / 异步消息队列（见 [a2a-interop-protocol](/notes/02-agent-infra-advanced/a2a-interop-protocol/)）** | A2A Task `metadata.traceparent` 或 Kafka/Redis Stream Header | 跨长时间异步唤醒（如人工审批 6 小时后恢复）建议用 **SpanLink** 连接原 Trace，避免产生长达 6 小时的畸形超宽瀑布图 |

---

### 2.4 热路径零阻塞架构：`BatchSpanProcessor`、尾部采样与 PII 脱敏管道

可观测性系统的第一铁律是：**观测模块自身绝不能成为生产系统的可用性单点（Observability must never take down production）**。

#### 1) `SimpleSpanProcessor` vs `BatchSpanProcessor` 有界异步导出

- **严禁上线 `SimpleSpanProcessor`**：每次 `span.end()` 同步执行网络序列化与 HTTP/gRPC 发送。在单次 15 轮 Agent 请求里产生 45 个 Span，哪怕每次导出只有 15ms，也会平白叠加 675ms 延迟；一旦观测后端抖动超时 5 秒，整个业务事件循环立刻彻底僵死。
- **生产标配 `BatchSpanProcessor`**：
  - 业务线程/协程结束 Span 时仅执行内存级 `put_nowait()`（耗时 `< 5 µs`）写入**有界环形缓冲队列**（默认 `max_queue_size=2048`，高并发 Agent 网关建议调至 `8192`）；
  - 队列满时**立即丢弃 Span 并原子递增 `otel_dropped_spans_total` 告警指标**，绝不阻塞、绝不无限撑爆内存；
  - 独立后台线程/协程按 `max_export_batch_size=512` 或 `schedule_delay_millis=5000` 批量压缩（gzip/zstd）经 OTLP/gRPC 发送，配置短超时 `export_timeout_millis=2000` 与指数退避熔断。

#### 2) 头部采样（Head-Based）vs 尾部采样（Tail-Based Sampling）

高并发 Agent 平台（例如 200 QPS、每条 Trace 35 个 Span、平均每 Span 6KB）每天产生超过 **6 亿条 Span、3.6 TB 原始数据**。全量存 ClickHouse 成本惊人，但盲目采样又会丢掉最值钱的故障现场：

- **头部采样（Head-Based Sampling）的致命缺陷**：在请求入口（还不知道这次会不会出错、慢不慢、贵不贵）就掷骰子决定采 5%。若某个致命 Bug 每天只在边缘路径触发 10 次，5% 头部采样把它**一条不剩全部漏掉**的概率高达：

  $$
  P(\text{漏检}) = (1 - 0.05)^{10} = 0.95^{10} \approx 59.87\%
  $$

- **尾部采样（Tail-Based Sampling）的黄金策略**：应用侧 **100% 导出**到集群内的 **OTel Collector 层**，Collector 按 `trace_id` 一致性哈希把同一条 Trace 的全部跨进程 Span 路由到同一个 Tail-Sampling Collector 实例，在内存中缓冲等待 `decision_wait`（普通微服务 10~30s，长程 Agent 需调至 60~120s）后统一裁决：
  - **100% 必留策略**：`status == ERROR`、总延迟 `> 15s`（P99 慢请求）、单次成本 `> $0.25`、缓存命中率 `< 30%`、出现 `finish_reason == "length"` 截断、或命中灰名单/金丝雀实验标签；
  - **概率留存策略**：其余完全健康的正常请求仅按 `2%~5%` 采样入库作为基线统计。
- **Tail Sampler Collector 内存容量精确估算公式**：

  $$
  \text{RAM}_{\text{buffer}} = \text{QPS} \times N_{\text{spans/trace}} \times S_{\text{span}} \times T_{\text{decision\_wait}} \times F_{\text{overhead}}
  $$

  其中 Go runtime 结构体与索引放大系数 $F_{\text{overhead}} \approx 2.5$。例如：`QPS = 100`、`30 spans/trace`、`4 KB/span`、`decision_wait = 60 s`：

  $$
  \text{RAM}_{\text{buffer}} = 100 \times 30 \times 4\,\text{KB} \times 60 \times 2.5 = 1.8\,\text{GB/集群}
  $$

  分摊到 4 台 Collector 副本（前置 `loadbalancingexporter` 按 `traceID` 路由），每台仅占约 450MB 缓冲内存（预留 2GB Limit 绰绰有余），却能以 **1/15 的 ClickHouse 存储账单换取 100% 的异常现场保留率**！

#### 3) 导出前 PII 脱敏与大载荷外置（Redaction & Externalization）

在 Span 离开应用进程进入网络前，挂载前置 `RedactingSpanProcessor`（并在 OTel Collector 侧配置 `transformprocessor` 二道兜底）：
1. **敏感键名强制覆盖**：键名命中 `authorization / api_key / token / password / cookie / secret` 一律替换为 `[REDACTED_SECRET]`；
2. **正则内容洗刷**：扫描字符串值中的 `sk-[A-Za-z0-9]{20,}`、`Bearer [A-Za-z0-9._-]+`、JWT（`eyJ...`）、邮箱、手机号、18 位身份证号与银行卡号，替换为带类型标签的哈希占位（如 `[EMAIL:sha256:8f3a1c]`，既保护隐私又保留去重关联能力）；
3. **超大属性阈值外置**：单条 Attribute 超过 `4 KB` 时，截断保留前 512 字节预览，将完整正文异步写入加密 S3 / 对象存储，仅在 Span 里记录 `artifact.sha256` 与 `artifact.uri`。

---

### 2.5 全过程手算推演（9-Span 并行 Agent 瀑布图、关键路径与精确成本核对）

下面我们对一次真实的 Coding Agent 运行（`trace_id = 4bf92f3577b34da6a3ce929d0e0e4736`）逐 Span 手算验证。任务包含：**规划前上下文编译 → 第 1 轮 LLM 规划 → 并行扇出 3 个 MCP/沙箱工具 → 工具后上下文编译 → 第 2 轮 LLM 综合回复**。

#### Step 1：9 条 Span 原始采集清单与精确算账表

默认模型费率（与本节 Kata `compute_llm_cost_summary` 默认费率严格一致）：
- 未命中输入 $R_{\text{in}} = \mathrm{USD}\,0.003 / 1\text{K}$、缓存命中输入 $R_{\text{read}} = \mathrm{USD}\,0.0003 / 1\text{K}$（1 折）、输出 $R_{\text{out}} = \mathrm{USD}\,0.015 / 1\text{K}$。

| # | `span_id` | `parent_id` | Span 名称（低基数标准名） | 起止时间 `[start, end]` (ms) | 包含耗时 $D_{\text{inc}}$ | 独占耗时 $D_{\text{self}}$ | Input / Cached / Output Tokens | 单 Span 费用 (USD) | 是否在关键路径 |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `s100` | `None` | `invoke_agent coder-v2` | `[0, 3900]` | **3,900 ms** | **150 ms** | — | — | **YES (根容器)** |
| 2 | `s201` | `s100` | `context.compile (pre)` | `[20, 100]` | 80 ms | 80 ms | — | — | **YES** |
| 3 | `s202` | `s100` | `chat qwen2.5-32b (plan)` | `[120, 1120]` | 1,000 ms | 1,000 ms | `4000 / 3200 / 200` | **\$0.00636** | **YES** |
| 4 | `s203` | `s100` | `agent.tool_fanout` | `[1150, 2650]` | 1,500 ms | **50 ms** | — | — | **YES (扇出容器)** |
| 5 | `s301` | `s203` | `execute_tool mcp.search` | `[1170, 1770]` | 600 ms | 600 ms | — | — | NO (Slack=850ms) |
| 6 | `s302` | `s203` | `execute_tool mcp.docs` | `[1170, 2170]` | 1,000 ms | 1,000 ms | — | — | NO (Slack=450ms) |
| 7 | `s303` | `s203` | `execute_tool sandbox.pytest` | `[1170, 2620]` | **1,450 ms** | **1,450 ms** | — | — | **YES (木桶瓶颈!)** |
| 8 | `s204` | `s100` | `context.compile (post)` | `[2660, 2730]` | 70 ms | 70 ms | — | — | **YES** |
| 9 | `s205` | `s100` | `chat qwen2.5-32b (synth)` | `[2760, 3860]` | 1,100 ms | 1,100 ms | `6000 / 4800 / 300` | **\$0.00954** | **YES** |

#### Step 2：区间并集手算独占耗时（避免并行负数陷阱）

1. **检查并行扇出容器 `s203` (`[1150, 2650]`, $D_{\text{inc}} = 1500\text{ ms}$)**：
   - 若天真相减：$1500 - (600 + 1000 + 1450) = -1550\text{ ms}$（荒谬的负数！）。
   - 正确区间并集计算：

     $$
     [1170, 1770] \cup [1170, 2170] \cup [1170, 2620] = [1170, 2620] \implies \mu = 2620 - 1170 = 1450\text{ ms}
     $$

     因此 $D_{\text{self}}(\text{s203}) = 1500 - 1450 = 50\text{ ms}$（包含扇出派发 `[1150, 1170] = 20ms` 与汇总聚合 `[2620, 2650] = 30ms`）。
2. **检查根容器 `s100` (`[0, 3900]`, $D_{\text{inc}} = 3900\text{ ms}$)**：
   - 5 个直接子区间互不相交，并集测度为 $80 + 1000 + 1500 + 70 + 1100 = 3750\text{ ms}$；
   - $D_{\text{self}}(\text{s100}) = 3900 - 3750 = 150\text{ ms}$（精确对应 6 段调度间隙：$20 + 20 + 30 + 10 + 30 + 40 = 150\text{ ms}$）。

#### Step 3：累计子 Span 时长（`6,800 ms`）vs 真实墙钟关键路径（`3,900 ms`）

- **所有非根 Span 累计工时**：

  $$
  \sum_{i=2}^{9} D_{\text{inc}}(s_i) = 80 + 1000 + 1500 + 600 + 1000 + 1450 + 70 + 1100 = \mathbf{6{,}800\text{ ms}}
  $$

  （其中 7 个叶子 Span 的实际工作工时总计 $80 + 1000 + 600 + 1000 + 1450 + 70 + 1100 = 5{,}300\text{ ms}$）。
- **真实墙钟关键路径分解（总计严格等于 `3,900 ms = 100.00%`）**：
  - `s303 execute_tool sandbox.pytest`：`1,450 ms`（**37.18%** — 头号尾延迟瓶颈！）
  - `s205 chat (synth)`：`1,100 ms`（**28.21%**）
  - `s202 chat (plan)`：`1,000 ms`（**25.64%**）
  - `s100` + `s203` 编排调度间隙：`150 + 50 = 200 ms`（**5.13%**）
  - `s201` + `s204` 上下文编译：`80 + 70 = 150 ms`（**3.85%**）
  - 核对总和：$1450 + 1100 + 1000 + 200 + 150 = \mathbf{3{,}900\text{ ms}}$！
- **架构决策推论**：并行工具 `mcp.search`（600ms）与 `mcp.docs`（1000ms）被 `sandbox.pytest`（1450ms）完全掩盖。若工程团队把精力花在给 `mcp.docs` 加 Redis 缓存（1000ms → 50ms），端到端 P95 延迟将减少 **0 ms**；而把 `sandbox.pytest` 换成热池预热沙箱（见 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/)）把 1450ms 降到 500ms，就能瞬间削掉近 1 秒的真实用户等待！

#### Step 4：缓存感知精准成本核对

- **第 1 轮推理 `s202`**：未命中 $4000 - 3200 = 800$，缓存命中 $3200$，输出 $200$：

  $$
  C_{\text{s202}} = 0.8 \times 0.003 + 3.2 \times 0.0003 + 0.2 \times 0.015 = 0.00240 + 0.00096 + 0.00300 = \mathbf{\mathrm{USD}\,0.00636}
  $$

- **第 2 轮推理 `s205`**：未命中 $6000 - 4800 = 1200$，缓存命中 $4800$，输出 $300$：

  $$
  C_{\text{s205}} = 1.2 \times 0.003 + 4.8 \times 0.0003 + 0.3 \times 0.015 = 0.00360 + 0.00144 + 0.00450 = \mathbf{\mathrm{USD}\,0.00954}
  $$

- **整条 Trace 汇总**：
  - 总输入 $10{,}000$、总缓存命中 $8{,}000$（$\text{CacheHitRate} = \mathbf{80.0\%}$）、未命中输入 $2{,}000$、总输出 $500$；
  - 实际总账单：$\mathrm{USD}\,0.00636 + \mathrm{USD}\,0.00954 = \mathbf{\mathrm{USD}\,0.01590}$；
  - 反事实对照（若缓存全部失效、$\text{HitRate} = 0\%$）：$10 \times 0.003 + 0.5 \times 0.015 = \mathrm{USD}\,0.03000 + \mathrm{USD}\,0.00750 = \mathbf{\mathrm{USD}\,0.03750}$；
  - **前缀缓存单次净省 \$0.02160（总费用直降 57.6%，输入费用直降 72.0%）**！

---

### 2.6 生产架构选型决策树与定量对比

不同规模团队对追踪后端的选型绝不能盲目照搬“全套重量级栈”，请按以下决策树与定量表按需落地：

```mermaid
flowchart TD
    S["Agent 可观测性选型起点"] --> Q1{"是否为单机本地研发<br/>或原型快速调试?"}
    Q1 -- "是 (个人/POC)" --> A1["Arize Phoenix 本地模式<br/>(SQLite + Parquet + OTLP:6006)<br/>或轻量 AsyncOTelTracer -> JSONL"]
    Q1 -- "否 (线上多服务生产)" --> Q2{"是否已有成熟 OTel APM<br/>(Grafana Tempo / Jaeger / Datadog)<br/>且重基础设施统一?"}
    Q2 -- "是, 只需通用分布式追踪" --> A2["OTel SDK -> OTel Collector<br/>(Tail Sampling + PII Redact)<br/>-> Grafana Tempo / ClickHouse"]
    Q2 -- "否, 或急需 Prompt版本/<br/>美元账单/Eval数据集闭环" --> Q3{"数据合规要求是否强制<br/>私有化自托管 (On-Prem/VPC)?"}
    Q3 -- "必须私有化自托管" --> A3["OTel Collector 双写架构:<br/>基础设施指标 -> Prometheus/Tempo<br/>GenAI Span -> Self-Hosted Langfuse v3<br/>(ClickHouse + PG + Redis + S3)"]
    Q3 -- "允许托管 SaaS 且重评测迭代" --> A4["Langfuse Cloud / Braintrust /<br/>Pydantic Logfire (全托管 OTLP)<br/>+ 本地 Collector 前置 PII 脱敏"]
```

#### 四大主流可观测方案定量对比

| 选型维度 | 纯 Stdout JSON 日志 + ELK | OTel + Jaeger / Grafana Tempo | 自托管 `Langfuse v3` (OTLP 接入) | `Arize Phoenix` (本地 / 轻量部署) |
| :--- | :--- | :--- | :--- | :--- |
| **原生 GenAI 语义（Token/缓存/成本/Prompt）** | 无（全靠手写解析脚本） | 弱（仅展示原始 Span KV，无内置成本表） | **极强**（内置多模型缓存折扣表、Prompt 版本与 Dataset） | **强**（OpenInference 语义 + RAG 召回 + Span 级 Eval） |
| **跨进程瀑布图与关键路径** | 极差（需人工按时间拼接） | **极强**（原生百万级微服务瀑布图 + TraceQL） | 强（面向 Agent 对话/步骤优化的树状时间轴） | 强（开发者友好的本地瀑布图 + DataFrame 导出） |
| **Tail Sampling 尾部采样支持** | 无 | **原生无缝**（经 OTel Collector 统一调度） | **无缝**（经前置 OTel Collector 尾部采样后送入） | 中等（适合全量本地采集或前置 Collector 过滤） |
| **1,000 万 Span/月 基础设施月成本估算** | \$450–\$900（ES 倒排索引昂贵） | **\$120–\$280**（对象存储 Parquet + 无索引扫描） | \$250–\$550（ClickHouse 列存压缩比高 + S3 外置大字段） | 单机 \$0–\$80（SQLite/PG，不建议单机超千万 Span） |
| **复杂聚合查询 P95 延迟（千万级）** | 3–12 s（高基数字段易 OOM） | 0.8–3 s（TraceQL 扫描） | **0.2–1.5 s**（ClickHouse 列存 OLAP 强项） | > 5 s（SQLite 单机瓶颈，建议导 Parquet 用 DuckDB） |
| **运维复杂度** | 中 | 中（Collector + Tempo + S3） | 较高（CH + PG + Redis + S3 + Worker） | **极低**（`pip install arize-phoenix` 一条命令启动） |
| **最佳适用阶段** | 仅作兜底崩溃日志，勿作主追踪 | 已有 SRE 团队的统一观测底座 | **中大型团队生产 LLMOps 主平台** | 个人研发、CI 评测诊断、小团队快速迭代 |

> **大厂标配双写架构（Dual-Export via OTel Collector）**：应用代码**只对接标准 OTel SDK**，只向本地边车/网关 OTel Collector 发一份 OTLP 数据；在 Collector 配置文件中用 `exporters` 同时路由至 **Grafana Tempo**（给 SRE 与基础服务链路统一告警）和 **Langfuse / ClickHouse**（给算法与 Agent 团队做 Prompt 对比、美元账单审计与在线评测），**彻底消除业务代码的供应商锁死**！

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：跨 `ThreadPoolExecutor` 与 MCP 边界忘传上下文，父子 Span 树碎裂成“孤儿星海”

- **① 事故现象与现场日志**：
  一次版本升级把阻塞式 PDF 解析与内部 SQL 查询工具挪到线程池执行，同时新接入了一个独立的 Node.js MCP Server。上线后在 Langfuse / Tempo 查询单个用户会话，发现原本 1 棵完整的 Trace 树碎裂成了 **14 条互不相连的 Root Trace**；主管 `invoke_agent` 显示总耗时 `18.4s` 但下方空空如也，成本大盘按 `trace_id` 汇总时严重低估单任务费用，慢请求告警全部失效。
  ```text
  [WARN] trace_audit: session_id=sess_8831 spawned 14 distinct root traces in 18.4s!
  root trace_id=91a4... name="invoke_agent" duration=18420ms children=2
  orphan trace_id=3c7f... name="execute_tool.pdf_parse" parent_span_id=None duration=4120ms
  orphan trace_id=e802... name="mcp.server.sql_query" parent_span_id=None duration=9850ms
  ```
- **② 底层根因链**：
  1. 业务层调用了 `loop.run_in_executor(thread_pool, sync_pdf_parse, path)`。Python 标准库 `concurrent.futures.ThreadPoolExecutor` **不会自动拷贝当前协程的 `contextvars.Context`**，导致工作线程内新建 Span 时读取到 `parent_span_id=None`，擅自生成了全新的随机 `trace_id`；
  2. MCP 客户端在组装 JSON-RPC `tools/call` 请求体时，遗漏了将 `inject_traceparent()` 写入 `params._meta.traceparent`，导致远端 Node.js MCP Server 找不到上游上下文，各自起新树。
- **③ 一线诊断命令 / 检查脚本**：
  ```sql
  -- 在 ClickHouse / Langfuse 观测库中秒查过去 1 小时的“孤儿 Span 率”
  SELECT
      name,
      count() AS total_spans,
      countIf(parent_span_id IS NULL AND name NOT LIKE 'invoke_agent%') AS orphan_roots,
      round(orphan_roots * 100.0 / total_spans, 2) AS orphan_pct
  FROM observations
  WHERE start_time >= now() - INTERVAL 1 HOUR
  GROUP BY name
  HAVING orphan_roots > 0
  ORDER BY orphan_pct DESC;
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **代码修复**：全局封禁裸调 `loop.run_in_executor`，统一改用自带上下文拷贝的 `await asyncio.to_thread(fn, *args)`，或封装 `ContextAwareThreadPoolExecutor`（在 `submit` 内显式绑定 `ctx = contextvars.copy_context(); super().submit(ctx.run, fn, *args)`）；在 MCP Client 统一传输层中间件强制注入 `params._meta["traceparent"]`。
  - **CI 门禁**：在端到端集成测试中运行 1 次含线程池工具 + 跨进程 MCP 的完整任务，强断言 `len({s.trace_id for s in spans}) == 1` 且 `sum(1 for s in spans if s.parent_span_id is None) == 1`。

#### 事故二：误用 `SimpleSpanProcessor` 遭遇后端抖动，同步阻塞 Event Loop 拖垮全站 P99

- **① 事故现象与现场日志**：
  某周二晚高峰，自托管的 OTel Collector 所在节点因磁盘维护短暂丢包 45 秒。运维原以为最多丢 45 秒监控数据，结果 **10 秒内整个在线 Agent 网关 CPU 飙低、P99 延迟从 2.1s 暴涨至 24.8s、上游 Nginx 爆发大面积 `504 Gateway Timeout`**！开启异步调试后看到满屏慢回调告警：
  ```text
  WARNING asyncio: Executing <Task finished name='Task-491' coro=<run_agent()>> took 42.817 seconds
  urllib3.exceptions.ReadTimeoutError: HTTPConnectionPool(host='otel-collector', port=4318): Read timed out. (read timeout=10)
  ```
- **② 底层根因链**：
  研发在本地联调时为了“立刻看到 Span 输出”把 `TracerProvider` 的处理器写成了 `SimpleSpanProcessor(OTLPSpanExporter())`，上线时忘记切回 `BatchSpanProcessor`。`SimpleSpanProcessor.on_end()` 在**每次 Span 退出时同步阻塞调用 HTTP POST**，默认超时高达 10 秒！单个 Agent 请求有 30 个 Span，同步阻塞在 `asyncio` 单线程事件循环上，直接把同一进程内所有并发用户的协程全部卡死。
- **③ 一线诊断命令 / 检查脚本**：
  ```bash
  # 1. 线上热采样 Python 进程 10 秒，立刻抓出阻塞 Event Loop 的罪魁祸首栈帧
  py-spy top --pid $(pgrep -f uvicorn) --duration 10
  # 现场一眼可见 94% 采样帧停在: opentelemetry/sdk/trace/export/__init__.py:SimpleSpanProcessor.on_end -> requests.post

  # 2. 本地或预发环境用 asyncio 慢回调探测（>15ms 即告警）
  PYTHONASYNCIODEBUG=1 python -c "import asyncio; ..."
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **代码修复**：在启动自检中硬校验所有注册的 SpanProcessor 必须为异步有界 `BatchSpanProcessor(exporter, max_queue_size=8192, max_export_batch_size=512, schedule_delay_millis=3000, export_timeout_millis=2000)`，严禁 `SimpleSpanProcessor` 进入生产环境；同时导出 `otel_dropped_spans_total` 到 Prometheus 监控。
  - **CI 混沌门禁**：在压测脚本中将 OTLP Endpoint 指向本地“黑洞慢代理”（延迟 5s 后返回 503），并发执行 100 次 Agent 请求，强断言主业务成功率 `== 100%` 且 P99 延迟较关闭追踪基线增幅 `< 2 ms`。

#### 事故三：未脱敏导出原始 Prompt 与工具输出，客户 PII 与生产密钥直泄 ClickHouse 并一周写爆 1.8 TB

- **① 事故现象与现场日志**：
  安全合规团队做季度抽检时，在观测平台的搜索框里随便搜了一声 `Authorization: Bearer` 与 `sk-proj-`，瞬间命中 **3,412 条含真实客户生产 API Key、数据库密码及用户手机号/身份证号的 Span**！与此同时，SRE 告警 ClickHouse 存储盘在 7 天内暴涨 **1.8 TB**，磁盘使用率冲到 96%。
  ```text
  [ALERT] ClickHouse disk_usage=96.2% (table=observations, compressed=1.82TB, top_attr="tool.output" p99_len=148,200 bytes)
  [SEC-P0] SecretScanner detected 3,412 live credentials (sk-*, ghp_*, Bearer eyJ*) in trace attributes!
  ```
- **② 底层根因链**：
  1. 团队为了方便看排查上下文，给自动插桩插件开了 `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`，且把工具读取的 `.env` 配置文件、外部 HTTP 响应头、150KB 的日志检索结果原封不动塞进 `tool.output` Attribute；
  2. 应用层虽然给业务 `logging` 写过脱敏过滤器，但 **OTel Span 导出走独立通道**，完全绕过了日志脱敏层；且每轮对话重复把前面 100KB 的工具输出再塞进下一轮 `llm.messages`，产生 $O(N^2)$ 存储放大。
- **③ 一线诊断命令 / 检查脚本**：
  ```sql
  -- 1. 排查 ClickHouse 中占存储 Top-5 的超大 Span 属性
  SELECT
      name,
      count() AS cnt,
      round(quantile(0.99)(length(output))) AS p99_bytes,
      round(sum(length(input) + length(output)) / 1024 / 1024 / 1024, 2) AS raw_gb
  FROM observations
  WHERE start_time >= now() - INTERVAL 7 DAY
  GROUP BY name
  ORDER BY raw_gb DESC LIMIT 10;

  -- 2. 扫描观测库中的密钥泄露（发现后立即启动轮换与 TTL 清理）
  SELECT count() FROM observations
  WHERE match(input, '(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|Bearer\\s+[A-Za-z0-9._-]{20,})')
     OR match(output, '(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|Bearer\\s+[A-Za-z0-9._-]{20,})');
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **两道纵深脱敏**：① 应用侧 `RedactingSpanProcessor` 导出前按敏感键名 + 正则（密钥/邮箱/手机号/证件号）强制脱敏，并对超过 `4 KB` 的字段截断并转为 `sha256` + S3 加密引用（与上下文存储解耦）；② OTel Collector 侧配置 `transformprocessor` 二次兜底扫描。
  - **CI 金丝雀门禁（Canary Secret Test）**：在 CI 单测中故意把假金丝雀密钥 `sk-canary-99887766554433221100` 和测试邮箱塞入 Prompt 与工具返回体，断言落盘到 OTLP Exporter 的 JSON 字节流中**零次出现金丝雀原文**，且单条 Span 序列化体积极限 `< 16 KB`。

---

## 3. 工程实战与最小可运行代码

下面给出一个**零外部依赖、可直接运行的生产级微缩版 OTel GenAI 追踪引擎**，完整涵盖：
1. **`RedactingSpanProcessor`**：出口前密钥/PII 脱敏 + 超长属性阈值截断与 `sha256` 摘要；
2. **`AsyncOTelTracer`**：`contextvars` 异步并发隔离 + 严格 W3C `traceparent` 编解码（拒绝全 0 ID）+ 非阻塞有界批量队列与 `dropped_spans` 熔断统计；
3. **`TailSampler`**：基于错误、延迟、成本与缓存命中率的多规则尾部采样决策器；
4. **`analyze_trace_waterfall`**：基于<strong>区间并集（Interval Union）</strong>计算精确独占耗时（Exclusive Time）、自动提取真关键路径（Critical Path）并核算缓存感知美元成本；
5. **微基准验证（Benchmark）**：实测对比“同步阻塞导出 vs 异步有界批量导出”在观测后端 15ms 抖动下的延迟劣化差异与黑洞断网容灾。

```python
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import random
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

_CURRENT_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
_CURRENT_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("span_id", default=None)

# 脱敏正则与敏感键名集合
_SECRET_KEY_RE = re.compile(r"(api[_-]?key|token|secret|password|authorization|cookie)", re.IGNORECASE)
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,})\b")),
    ("BEARER", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE)),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
]


def redact_value(key: str, value: Any, max_str_bytes: int = 4096) -> Any:
    """导出前 PII/密钥脱敏与超大载荷摘要截断。"""
    if _SECRET_KEY_RE.search(key):
        return "[REDACTED_SECRET]"
    if isinstance(value, str):
        out = value
        for tag, pat in _PII_PATTERNS:
            out = pat.sub(
                lambda m: f"[REDACTED_{tag}:{hashlib.sha256(m.group(0).encode()).hexdigest()[:8]}]",
                out,
            )
        raw_bytes = out.encode("utf-8")
        if len(raw_bytes) > max_str_bytes:
            digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
            preview = out[:256]
            return f"{preview}... [TRUNCATED bytes={len(raw_bytes)} sha256={digest}]"
        return out
    if isinstance(value, dict):
        return {str(k): redact_value(str(k), v, max_str_bytes) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(key, item, max_str_bytes) for item in value]
    return value


@dataclass
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ms: float
    end_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(max(0.0, self.end_ms - self.start_ms), 3)


def format_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    return f"00-{trace_id}-{span_id}-{'01' if sampled else '00'}"


def parse_traceparent(header: str) -> tuple[str, str]:
    """严格按 W3C Trace Context 校验并解析 traceparent。"""
    parts = header.strip().lower().split("-")
    if len(parts) != 4:
        raise ValueError(f"Invalid traceparent format: {header}")
    ver, tid, pid, flags = parts
    if ver == "ff" or len(ver) != 2 or len(tid) != 32 or len(pid) != 16 or len(flags) != 2:
        raise ValueError(f"Invalid traceparent field length: {header}")
    int(ver, 16); int(tid, 16); int(pid, 16); int(flags, 16)
    if tid == "0" * 32 or pid == "0" * 16:
        raise ValueError(f"All-zero trace_id or parent_id is forbidden by W3C spec: {header}")
    return tid, pid


class TailSampler:
    """尾部采样器：100% 保留异常/慢/高成本/低缓存命中 Trace，正常请求按比例采样。"""

    def __init__(
        self,
        *,
        slow_threshold_ms: float = 3000.0,
        high_cost_usd: float = 0.05,
        low_cache_hit: float = 0.40,
        normal_sample_rate: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.slow_threshold_ms = slow_threshold_ms
        self.high_cost_usd = high_cost_usd
        self.low_cache_hit = low_cache_hit
        self.normal_sample_rate = normal_sample_rate
        self._rng = random.Random(seed)

    def decide(self, spans: Sequence[SpanRecord]) -> tuple[bool, str]:
        if not spans:
            return False, "empty"
        if any(s.status == "ERROR" for s in spans):
            return True, "policy:error_status"
        for s in spans:
            reasons = s.attributes.get("gen_ai.response.finish_reasons") or []
            if "length" in reasons:
                return True, "policy:truncated_output"
        wall_ms = max(s.end_ms for s in spans) - min(s.start_ms for s in spans)
        if wall_ms >= self.slow_threshold_ms:
            return True, f"policy:slow_trace({wall_ms:.0f}ms)"
        cost = compute_llm_cost_summary(spans)
        if cost["total_cost_usd"] >= self.high_cost_usd:
            return True, f"policy:high_cost(${cost['total_cost_usd']:.4f})"
        if cost["input_tokens"] >= 2000 and cost["cache_hit_rate"] < self.low_cache_hit:
            return True, f"policy:low_cache_hit({cost['cache_hit_rate']:.0%})"
        keep = self._rng.random() < self.normal_sample_rate
        return keep, ("policy:probabilistic_keep" if keep else "policy:probabilistic_drop")


class AsyncOTelTracer:
    """兼容 OTel GenAI 语义、W3C traceparent、PII 脱敏与非阻塞有界批量导出的异步追踪器。"""

    def __init__(self, out_path: str = "traces.jsonl", max_queue: int = 2048, simulated_io_ms: float = 0.0):
        self.out_path = Path(out_path)
        self._queue: asyncio.Queue[SpanRecord] = asyncio.Queue(maxsize=max_queue)
        self.dropped_spans = 0
        self.exported_spans = 0
        self.simulated_io_ms = simulated_io_ms
        self._worker_task: asyncio.Task[None] | None = None

    def start_exporter(self) -> None:
        self._worker_task = asyncio.create_task(self._export_loop())

    async def shutdown(self) -> None:
        if self._worker_task:
            await self._queue.join()
            self._worker_task.cancel()
            await asyncio.gather(self._worker_task, return_exceptions=True)

    async def _export_loop(self) -> None:
        while True:
            batch = [await self._queue.get()]
            while len(batch) < 64 and not self._queue.empty():
                batch.append(self._queue.get_nowait())
            if self.simulated_io_ms > 0:
                await asyncio.sleep(self.simulated_io_ms / 1000.0)
            with self.out_path.open("a", encoding="utf-8") as f:
                for sp in batch:
                    f.write(json.dumps(asdict(sp), ensure_ascii=False) + "\n")
                    self.exported_spans += 1
                    self._queue.task_done()

    def inject_traceparent(self) -> dict[str, str]:
        tid, sid = _CURRENT_TRACE_ID.get(), _CURRENT_SPAN_ID.get()
        return {"traceparent": format_traceparent(tid, sid)} if tid and sid else {}

    @asynccontextmanager
    async def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        remote_traceparent: str | None = None,
    ) -> AsyncIterator[SpanRecord]:
        trace_id, parent_id = (
            parse_traceparent(remote_traceparent)
            if remote_traceparent
            else (_CURRENT_TRACE_ID.get() or secrets.token_hex(16), _CURRENT_SPAN_ID.get())
        )
        rec = SpanRecord(
            trace_id=trace_id,
            span_id=secrets.token_hex(8),
            parent_span_id=parent_id,
            name=name,
            start_ms=time.perf_counter() * 1000.0,
            attributes=dict(attributes or {}),
        )
        t_tok = _CURRENT_TRACE_ID.set(trace_id)
        s_tok = _CURRENT_SPAN_ID.set(rec.span_id)
        try:
            yield rec
        except Exception as exc:
            rec.status = "ERROR"
            rec.attributes.update({"error.type": type(exc).__name__, "error.message": str(exc)[:200]})
            raise
        finally:
            rec.end_ms = time.perf_counter() * 1000.0
            rec.attributes = {str(k): redact_value(str(k), v) for k, v in rec.attributes.items()}
            _CURRENT_TRACE_ID.reset(t_tok)
            _CURRENT_SPAN_ID.reset(s_tok)
            try:
                self._queue.put_nowait(rec)  # 铁律: 热路径绝不 await，满队宁丢不堵
            except asyncio.QueueFull:
                self.dropped_spans += 1


def compute_llm_cost_summary(
    spans: Sequence[SpanRecord],
    *,
    input_rate_per_1k: float = 0.003,
    cached_rate_per_1k: float = 0.0003,
    output_rate_per_1k: float = 0.015,
) -> dict[str, Any]:
    """按 OTel GenAI 语义核算缓存命中率与精确美元成本。"""
    in_tok = cached_tok = out_tok = 0
    for sp in spans:
        a = sp.attributes
        s_in = int(a.get("gen_ai.usage.input_tokens", 0))
        s_cached = int(
            a.get("gen_ai.usage.cache_read.input_tokens", a.get("gen_ai.usage.cache_read_input_tokens", 0))
        )
        s_out = int(a.get("gen_ai.usage.output_tokens", 0))
        in_tok += s_in
        cached_tok += min(s_cached, s_in)
        out_tok += s_out
    uncached = max(0, in_tok - cached_tok)
    hit_rate = (cached_tok / in_tok) if in_tok > 0 else 0.0
    cost_usd = (
        (uncached / 1000.0) * input_rate_per_1k
        + (cached_tok / 1000.0) * cached_rate_per_1k
        + (out_tok / 1000.0) * output_rate_per_1k
    )
    return {
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "uncached_input_tokens": uncached,
        "output_tokens": out_tok,
        "cache_hit_rate": round(hit_rate, 4),
        "total_cost_usd": round(cost_usd, 6),
    }


def _union_interval_ms(intervals: list[tuple[float, float]]) -> float:
    """用区间并集计算子 Span 覆盖时长，杜绝并行子 Span 导致的负独占耗时。"""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda x: x[0])
    cur_s, cur_e = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def analyze_trace_waterfall(spans: Sequence[SpanRecord], trace_id: str) -> dict[str, Any]:
    """打印瀑布图、区间并集独占耗时、关键路径占比及缓存成本报告。"""
    t_spans = [s for s in spans if s.trace_id == trace_id]
    if not t_spans:
        return {}
    t0 = min(s.start_ms for s in t_spans)
    wall_ms = max(s.end_ms for s in t_spans) - t0 or 1.0
    children: dict[str | None, list[SpanRecord]] = {}
    for s in t_spans:
        children.setdefault(s.parent_span_id, []).append(s)

    # 标记关键路径：从根向下在重叠/并行子组中选中最晚结束的阻塞分支
    cp_ids: set[str] = set()

    def mark_cp(node: SpanRecord) -> None:
        cp_ids.add(node.span_id)
        kids = sorted(children.get(node.span_id, []), key=lambda x: x.start_ms)
        if not kids:
            return
        # 按重叠合并成并发阶段组，每组里最晚结束者为该阶段阻塞瓶颈
        groups: list[list[SpanRecord]] = [[kids[0]]]
        grp_end = kids[0].end_ms
        for k in kids[1:]:
            if k.start_ms < grp_end:
                groups[-1].append(k)
                grp_end = max(grp_end, k.end_ms)
            else:
                groups.append([k])
                grp_end = k.end_ms
        for g in groups:
            straggler = max(g, key=lambda x: x.end_ms)
            mark_cp(straggler)

    roots = sorted(children.get(None, []), key=lambda x: x.start_ms)
    if roots:
        mark_cp(max(roots, key=lambda x: x.end_ms))

    print(f"\n=== OTel GenAI Waterfall | trace={trace_id[:12]}... | Wall={wall_ms:.1f}ms ===")
    print(f"{'Span Hierarchy':<30} |{'Timeline (30 cols)':<30}| {'Inc ms':>7} | {'Self ms':>7} | CP?")
    print("-" * 86)

    non_root_sum = 0.0

    def walk(pid: str | None, depth: int) -> None:
        nonlocal non_root_sum
        for s in sorted(children.get(pid, []), key=lambda x: x.start_ms):
            kids = children.get(s.span_id, [])
            clipped = [(max(s.start_ms, k.start_ms), min(s.end_ms, k.end_ms)) for k in kids if k.end_ms > s.start_ms]
            self_ms = max(0.0, s.duration_ms - _union_interval_ms(clipped))
            if pid is not None:
                non_root_sum += s.duration_ms
            offset_cols = int(((s.start_ms - t0) / wall_ms) * 30)
            bar_cols = max(1, int((s.duration_ms / wall_ms) * 30))
            bar = " " * min(29, offset_cols) + "#" * min(30 - min(29, offset_cols), bar_cols)
            cp_flag = "*" if s.span_id in cp_ids else " "
            print(f"{'  ' * depth + s.name:<30} |{bar:<30}| {s.duration_ms:7.1f} | {self_ms:7.1f} |  {cp_flag}")
            walk(s.span_id, depth + 1)

    walk(None, 0)
    cost = compute_llm_cost_summary(t_spans)
    print(f"Work Sum(non-root)={non_root_sum:.1f}ms vs Wall-Clock={wall_ms:.1f}ms (Parallelism={non_root_sum/wall_ms:.2f}x)")
    print(f"Tokens={cost['input_tokens']} (Cached={cost['cached_tokens']}, Hit={cost['cache_hit_rate']:.1%}), Out={cost['output_tokens']}, Cost=${cost['total_cost_usd']:.5f}")
    return {"wall_ms": wall_ms, "non_root_sum_ms": non_root_sum, "cost": cost, "cp_count": len(cp_ids)}


async def run_demo_and_benchmark() -> None:
    path = Path("demo_traces.jsonl")
    path.unlink(missing_ok=True)
    tracer = AsyncOTelTracer(str(path), max_queue=1024, simulated_io_ms=15.0)
    tracer.start_exporter()

    async with tracer.span("invoke_agent coder-v2", {"gen_ai.operation.name": "invoke_agent", "api_key": "sk-secret-do-not-leak-1234567890"}) as root:
        async with tracer.span("context.compile"):
            await asyncio.sleep(0.015)
        async with tracer.span("chat qwen2.5-32b", {"gen_ai.operation.name": "chat", "gen_ai.request.model": "qwen2.5-32b"}) as s1:
            await asyncio.sleep(0.10)
            s1.attributes.update({
                "gen_ai.usage.input_tokens": 4000,
                "gen_ai.usage.cache_read.input_tokens": 3200,
                "gen_ai.usage.output_tokens": 200,
                "gen_ai.response.finish_reasons": ["tool_calls"],
            })
        async with tracer.span("agent.tool_fanout"):
            hdr = tracer.inject_traceparent()["traceparent"]

            async def run_tool(tname: str, sec: float) -> None:
                async with tracer.span(f"execute_tool {tname}", {"gen_ai.tool.name": tname, "user_contact": "alice@corp.com"}, remote_traceparent=hdr):
                    await asyncio.sleep(sec)

            await asyncio.gather(
                run_tool("mcp.search", 0.06),
                run_tool("mcp.docs", 0.10),
                run_tool("sandbox.pytest", 0.145),
            )
        async with tracer.span("chat qwen2.5-32b", {"gen_ai.operation.name": "chat", "gen_ai.request.model": "qwen2.5-32b"}) as s2:
            await asyncio.sleep(0.11)
            s2.attributes.update({
                "gen_ai.usage.input_tokens": 6000,
                "gen_ai.usage.cache_read.input_tokens": 4800,
                "gen_ai.usage.output_tokens": 300,
                "gen_ai.response.finish_reasons": ["stop"],
            })

    await tracer.shutdown()
    raw_lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records = [SpanRecord(**d) for d in raw_lines]
    # 校验脱敏无泄露
    raw_text = path.read_text(encoding="utf-8")
    assert "sk-secret-do-not-leak" not in raw_text and "alice@corp.com" not in raw_text
    analyze_trace_waterfall(records, root.trace_id)

    # 尾部采样判定演示
    sampler = TailSampler(slow_threshold_ms=300.0)
    keep, reason = sampler.decide(records)
    print(f"TailSampler decision -> keep={keep} ({reason}) | dropped_spans={tracer.dropped_spans}")

    # 基准验证：满队黑洞容灾（不启 exporter，连续打 500 条 Span 验证主热路径零阻塞 + 精确计数丢弃）
    blackhole = AsyncOTelTracer("blackhole.jsonl", max_queue=64)
    t_b0 = time.perf_counter()
    for i in range(500):
        async with blackhole.span(f"probe.{i % 5}"):
            pass
    elapsed_ms = (time.perf_counter() - t_b0) * 1000.0
    print(f"Blackhole Resilience -> 500 spans took {elapsed_ms:.2f}ms (avg {elapsed_ms/500:.3f}ms/span), dropped={blackhole.dropped_spans}")
    path.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(run_demo_and_benchmark())
```

### 3.1 预期定量输出对照表

运行上述脚本后，本地预期定量指标与生产对照基准如下：

| 验证指标 | 本地脚本预期输出 | 生产验收红线 | 验证意义 |
| :--- | :--- | :--- | :--- |
| **端到端墙钟耗时 vs 子 Span 累计** | Wall `~380 ms` vs Sum(non-root) `~650 ms`（并行度 `1.7x`） | 并行扇出必显并行增益，独占耗时恒 `>= 0` | 验证区间并集与关键路径算法无负数/双计 Bug |
| **前缀缓存命中率与美元成本** | `Hit=80.0%`、`Cost=$0.01590`（无缓存对照 `$0.03750`） | 生产核心链路缓存命中率监控告警线 `>= 70%` | 防止“HTTP 200 隐形账单暴涨” |
| **敏感信息金丝雀脱敏** | 落盘 JSON 断言零出现 `sk-secret` 与明文邮箱 | 线上金丝雀检测 0 漏网，单属性 `<= 4 KB` | 杜绝凭据与 PII 泄漏至 ClickHouse |
| **黑洞断网 500 Span 热路径耗时** | 总耗时 `< 15 ms`（单 Span `< 0.03 ms`），`dropped=436` | 后端宕机时业务成功率 `100%`，P99 增幅 `< 2 ms` | 验证 `put_nowait` 有界队列彻底切断反向雪崩 |

### 3.2 生产上线前工程检查清单（Engineering Checklist）

- [ ] **全局唯一 `TracerProvider`**：多模块只初始化一次 `BatchSpanProcessor`，并在进程收到 `SIGTERM` 时调用 `provider.force_flush(timeout_millis=3000)` 刷出尾部缓冲；
- [ ] **低基数 Span 名审计**：禁止任何 UUID、文件路径、用户 ID 或 SQL 字面量进入 Span Name；
- [ ] **跨线程/跨进程全覆盖**：所有同步阻塞工具统一走 `asyncio.to_thread()`；HTTP/gRPC/MCP/A2A 四类出口统一走公共 Client 中间件自动注入 `traceparent`；
- [ ] **供应商 Token 口径归一化**：在写入 `gen_ai.usage.*` 前统一换算 OpenAI（含缓存）与 Anthropic（不含缓存）口径差异；
- [ ] **Collector 双保险脱敏 + 尾部采样**：应用侧前置 `RedactingSpanProcessor`，Collector 侧配置 `loadbalancingexporter(traceID)` + `tailsamplingprocessor` + `transformprocessor`；
- [ ] **独立观测熔断监控**：为 `otel_dropped_spans_total` 与 Collector 队列水位配置独立告警，防止“失明运行”。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

现代 Agent 可观测性已经彻底走出“各家框架发明一套私有日志 JSON”的蛮荒时代，全面收敛为 **「OpenTelemetry 传输与语义标准底座 + OTel Collector 尾部采样/脱敏网关 + 垂直 Agent 观测/评估应用层」** 的三层格局。将 **OpenTelemetry GenAI Semantic Conventions** 与三大一线开源生态——**`langfuse/langfuse`**、**`Arize-ai/phoenix`** 和 **`pydantic/logfire`** 并列拆解，能清晰看到四者如何分工互补：

1. **统一标准协议层（OTel GenAI Semantic Conventions + W3C Trace Context）**：
   - 核心操作枚举 **`gen_ai.operation.name`** 将 Agent 全链路强制对齐到有限标准语义：`invoke_agent`（对应 `agent.run` 根或子 Agent 调用）→ `chat`（对应 `llm.chat` 推理步）→ `execute_tool`（对应 `tool.execute` 外部工具/沙箱调用），要求 Span 名遵循 `{gen_ai.operation.name} {gen_ai.request.model}`（如 `chat qwen2.5-32b`）的低基数规范，防止 Prometheus/ClickHouse 索引爆炸。
   - **成本与缓存核心字段统一**：`gen_ai.request.model`、`gen_ai.usage.input_tokens`、`gen_ai.usage.output_tokens` 以及前缀缓存命中统计 **`gen_ai.usage.cache_read.input_tokens`**（部分早期 SDK/版本记为 `gen_ai.usage.cache_read_input_tokens`，落地时应固定语义包版本并在 Ingestion 映射层同时兼容两种键名），配合缓存创建字段 `gen_ai.usage.cache_creation.input_tokens`，直接支撑单步有效计费与前缀命中率 $\text{HitRate} = \frac{T_{\text{cache\_read}}}{T_{\text{input}}}$ 的精确核算。
   - **标准父子 Span 树模型**：`invoke_agent` 作为根 Span 绑定 `gen_ai.agent.id` 与 `gen_ai.conversation.id`，其下嵌套每轮 `chat` 与并发 `execute_tool`，跨进程经 W3C `traceparent` 穿透至 MCP Server、Sandbox Daemon 与推理网关。

2. **三大开源生产栈的定位与核心取舍矩阵**：

| 对比维度 | `langfuse/langfuse` | `Arize-ai/phoenix` | `pydantic/logfire` |
| :--- | :--- | :--- | :--- |
| **核心定位** | 全栈生产 LLMOps 平台（追踪 + Prompt 版本 + 成本 + 评测闭环） | 开发者本地优先 / 轻量化 AI 追踪与 RAG/Eval 诊断台 | 零样板 Python/OTel 原生工程观测（深度融合 Pydantic 生态） |
| **语义协议** | 原生 OTLP (`/api/public/otel/v1/traces`) + 自研 Observations 映射 | 主导 **OpenInference**（建立在 OTel 之上的 LLM/Agent 语义扩展） | 纯正 OpenTelemetry SDK + `pydantic-core` 校验事件原生埋点 |
| **存储引擎** | **混合重架构**：ClickHouse (OLAP 轨迹) + PostgreSQL (OLTP 元数据) + Redis/BullMQ + S3 | **轻量嵌入优先**：本地零配置 SQLite (`~/.phoenix/`) + Parquet 导入导出（生产可切 Postgres） | 标准 OTLP 后端导出（云端列式存储或对接任意 OTel Collector） |
| **最擅长解决的问题** | 团队协作、线上 Prompt 灰度版本关联、精准美元账单表、线上 Trace 一键沉淀 Eval 数据集 | 单条命令本地拉起排查、非侵入式自动插桩、检索 Chunk 相关性诊断与 Span 级 LLM-as-a-Judge | 极低心智负担接入、毫秒级定位结构化输出 `ValidationError` 与异步并发 `contextvars` 链路 |
| **工程代价** | 自托管组件多（需运维 CH/PG/Redis/S3），适合团队级生产集群 | 多租户权限与企业级 Prompt 管理较弱，偏单机/小团队研发与评测分析 | 深度绑定 Python/Pydantic 生态，非 Python 微服务需走标准 OTel 接入 |

---

### 4.2 标杆源码行级拆解（模块路径、核心机制与工程取舍）

#### 1) `open-telemetry/opentelemetry-python`：`BatchSpanProcessor` 环形队列与 `contextvars_context.py` 行级源码解剖

- **核心模块路径**：
  - `opentelemetry-sdk/src/opentelemetry/sdk/trace/export/__init__.py`：`BatchSpanProcessor`（及新版 `BatchLogRecordProcessor` 同源机制）；
  - `opentelemetry-api/src/opentelemetry/context/contextvars_context.py`：`ContextVarsRuntimeContext`；
  - `opentelemetry-api/src/opentelemetry/trace/propagation/tracecontext.py`：`TraceContextTextMapPropagator`。
- **行级机制深潜**：
  - **环形覆盖队列防 OOM（`BatchSpanProcessor`）**：SDK 内部使用 `collections.deque([], max_queue_size)` 充当固定容量环形缓冲，配合一个 `threading.Condition` 唤醒单一后台守护线程 `worker_thread`。在 `on_end(span)` 热路径中，直接 `self.queue.appendleft(span)`——**由于 `deque` 设置了 `maxlen`，队列满时 C 层面自动从右端静默淘汰最旧 Span，实现零锁争用与恒定内存上界**；仅当 `len(self.queue) >= self.max_export_batch_size` 时才 `notify()` 提前唤醒后台线程，否则后台线程每 `schedule_delay_millis`（默认 5000ms）醒来批量 `pop()` 最多 `max_export_batch_size`（默认 512）条 Span 交给 `OTLPSpanExporter`。
  - **关键的 `fork()` 安全陷阱**：由于 `BatchSpanProcessor` 持有后台线程，在 Gunicorn / uWSGI `preload_app=True` 多进程 `os.fork()` 场景下，子进程会丢失父进程的导出线程导致 Span 永远滞留内存！源码为此专门注册了 `os.register_at_fork(after_in_child=self._at_fork_reinit)` 重新拉起子进程后台线程。
  - **Token 化不可变上下文栈（`contextvars_context.py`）**：`attach(context)` 直接调用 `self._current_context.set(context)` 返回标准 `Token`；`detach(token)` 调用 `self._current_context.reset(token)` 并捕获 `ValueError` 记录错误日志而非直接崩溃应用——正是这套设计解释了为何在异步生成器跨 Task 退出时会看到 OTel 的 `Failed to detach context` 告警！
  - **严格 W3C 校验正则（`tracecontext.py`）**：使用预编译正则 `_TRACEPARENT_HEADER_FORMAT_RE` 强制匹配 `^[ \t]*([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?[ \t]*$`，并显式拒绝 `version == "ff"` 或全零 `trace_id / span_id`。

#### 2) `langfuse/langfuse`：Observations 统一建模、混合存储与缓存精准计费

- **核心模块路径**：
  - `web/src/pages/api/public/otel/v1/traces/` & `packages/shared/src/server/ingestion/`：`OtelIngestionProcessor` 将标准 OTLP Protobuf/JSON Span 映射为内部模型；
  - `packages/shared/clickhouse/migrations/` & `packages/shared/prisma/schema.prisma`：ClickHouse 轨迹大表与 PostgreSQL 事务元数据表分离设计；
  - `worker/src/queues/` & `worker/src/features/usage/`：基于 Redis + BullMQ 的异步摄取、分档计费核算与在线 LLM-as-a-Judge 评估队列。
- **核心机制与数据流**：
  - **Trace / Observation (`GENERATION` · `SPAN` · `EVENT`) / Score 四层模型**：Langfuse 把所有 OTel Span 统一落入 `observations` 表，通过识别 `gen_ai.operation.name == "chat"` 或存在 `gen_ai.request.model` 自动归类为 `GENERATION`（绑定 `prompt_name` / `prompt_version`、`usage_details` 与 `cost_details`），工具/子图归类为 `SPAN`；外部人工标注或自动评测写入 `scores` 表并关联到具体 `trace_id` 或 `observation_id`。
  - **为什么采用「ClickHouse 反范式 + PostgreSQL + S3」混合存储？** 早期仅用 Postgres 存全量 LLM Prompt/Completion 会在百万级 Span 时迅速打爆 B-Tree 索引与 `VACUUM`。v3 架构把高频分析型 `traces/observations/scores` 迁移至 ClickHouse `ReplacingMergeTree`，并在 `observations` 行内冗余 `user_id / session_id / trace_id` 避免大表 JOIN；原始超大 Payload 经 S3 对象存储落盘；计费引擎按 `gen_ai.response.model` 正则匹配 `models` 阶梯价格表，**分别对普通 `input`、`cache_read_input_tokens`、`cache_creation_input_tokens` 与 `output` 独立核算精确美元成本**。
  - **线上 Trace → Eval 数据集飞轮**：当运营或自动告警发现低分/报错 Trace 时，通过 Dataset API 将该 Trace 的脱敏输入与期望输出一键沉淀为 `DatasetItem`，直接驱动后续版本的批量回归对比。

#### 3) `Arize-ai/phoenix`：OpenInference 自动插桩与 SQLite/Parquet 本地诊断

- **核心模块路径**：
  - `packages/phoenix-otel/` 与 `openinference-instrumentation-*` 系列插件：非侵入式自动插桩层；
  - `src/phoenix/server/` & `src/phoenix/db/`：内置 OTLP HTTP（`:6006/v1/traces`）与 gRPC（`:4317`）接收器及 SQLite 嵌入式存储；
  - `packages/phoenix-evals/`：Span 级 LLM-as-a-Judge 分类器与检索文档相关性诊断。
- **核心机制与取舍**：
  - **非侵入式 Monkey-Patch / Wrapper（基于 `wrapt`）**：安装 `openinference-instrumentation-openai` 等插件后，无需手写 `with tracer.span(...)`，插件通过 `wrapt.wrap_function_wrapper` 拦截 SDK 客户端同步/异步流式方法，将消息数组、工具 Schema、检索到的 `retrieval.documents` 及嵌入元数据按 OpenInference 语义打进标准 OTel Span。
  - **SQLite + Parquet 极简分析流**：默认在 `~/.phoenix/` 下以单文件 SQLite 持久化全部 Trace，开发者本地 `px.launch_app()` 即可交互式查看瀑布图；更关键的是 `px.Client().get_spans_dataframe()` 可一键导出为 **Pandas DataFrame / Parquet 列式文件**，方便用 Python/DuckDB 对数百条 Agent 轨迹做批处理检索召回诊断、幻觉率聚类与离线评分写回。

#### 4) `pydantic/logfire`：零样板 OTel 封装、`pydantic-core` Rust 钩子与 `contextvars` 加固

- **核心模块路径**：
  - `logfire/_internal/main.py` & `logfire/_internal/config.py`：`logfire.configure()` 封装 OTel `TracerProvider`、`BatchSpanProcessor` 与异步安全导出配置；
  - `logfire/_internal/integrations/pydantic.py`：接入 Pydantic v2 底层 Rust 引擎 `pydantic-core` 的插件钩子（`PluggableSchemaValidator`）。
- **核心工程亮点**：
  - **零手工埋点的结构化输出排障**：Agent 工程中最隐蔽的故障之一是模型输出的 Tool Call 参数或 Structured Output 触发 Pydantic `ValidationError` 后被框架静默吞掉重试，导致延迟翻倍却查不到根因。启用 `logfire.instrument_pydantic(record="failure")` 后，Rust 校验器在每次解析失败时自动在当前活跃父 Span 下挂载子 Span，精确记录字段路径、期望类型与模型输出的畸形载荷。
  - **零泄漏 `contextvars` 异步传播**：Logfire 在 FastAPI 请求 → `asyncio.gather` 多 Agent 并发扇出 → 嵌套工具调用 → Pydantic 校验的完整链路中自动对齐 OTel Context，杜绝高并发协程交叉串树。

---

### 4.3 经典论文、行业规范与本地复现闭环（Classic & Frontier Specs/Papers + Local Repro Bridge）

| 论文 / 规范 | 作者与年份 | 不可替代的核心思想 | 与本节本地代码 / Kata 的复现映射 |
| :--- | :--- | :--- | :--- |
| ***Dapper, a Large-Scale Distributed Systems Tracing Infrastructure*** | Sigelman et al. (Google, 2010) | 确立分布式追踪三大基石：**① 低开销异步带外收集**（热路径零阻塞）；**② 应用透明的 Span 树上下文传播**；**③ 自适应采样权衡存储与覆检率** | 直接映射第 3 节 `AsyncOTelTracer` 的 `put_nowait` 非阻塞有界队列 + `TailSampler` 采样策略，及 `./labs/exercise.py` 中的 `GenAITracer` |
| ***Canopy: An End-to-End Performance Tracing and Analysis System*** | Kaldor et al. (Meta, SOSP 2017) | 突破简单 RPC 树局限，提出面向高度并行/异步执行图的**端到端执行模型与关键路径（Critical Path）自动提取**，把“谁阻塞了用户等待”变成可计算图论问题 | 直接映射第 2.5 节 9-Span 区间并集独占耗时与第 3 节 `analyze_trace_waterfall()` 的重叠阶段最晚完成者回溯算法 |
| **W3C Trace Context Level 1 / 2** | W3C Distributed Tracing WG (2021–2025) | 标准化 55 字节 `traceparent` 与 `tracestate` 跨进程透传协议，彻底终结各厂 `X-B3-TraceId` / `uber-trace-id` 割据 | 直接映射 `./labs/exercise.py` 的 `format_traceparent()` 与 `parse_traceparent()` 严格校验实现 |
| **OpenTelemetry GenAI Semantic Conventions** | OTel GenAI SIG (2024–2025) | 制定 `gen_ai.operation.name`、`gen_ai.usage.cache_read.input_tokens`、`gen_ai.server.time_to_first_token` 与 Agent/Tool 标准 Span 拓扑 | 直接映射 `./labs/exercise.py` 的 `compute_llm_cost_summary()` 与 `./labs/bugs.py` 的 Drill 2 前缀缓存退化捕获实验 |

#### 跨阶段闭环衔接

- **承接上游**：[multi-agent-orch](/notes/02-agent-infra-advanced/multi-agent-orch/) 并发扇出多 Worker 时，本节的 `contextvars` 隔离与嵌套 `invoke_agent` Span 树是定位慢分支木桶效应与验证跨 Worker 前缀缓存命中率的唯一透视镜；[durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 长程挂起恢复时通过 `SpanLink` 串起跨天执行的完整因果脉络；底层 Prefill / Prefix Cache 命中原理详见 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/)。
- **输血下游**：包含完整编译上下文、LLM 决策与工具入出参的 OTel Trace，可无损转换为 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/) 的离线 Cassette 录像带用于零副作用时间旅行调试；Langfuse / Phoenix 捕获的线上报错与高成本 Trace 一键沉淀为 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 的黄金回归用例，并把异常外泄探测信号联动至 [agent-security-redteam](/notes/02-agent-infra-advanced/agent-security-redteam/)。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 行业标准 | OpenTelemetry GenAI Semantic Conventions & W3C Trace Context | `gen_ai.operation.name`、`gen_ai.usage.cache_read.input_tokens`、Agent 嵌套 Span 规范与 `traceparent` 跨进程校验 | [`open-telemetry/semantic-conventions`](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) · [W3C Trace Context](https://www.w3.org/TR/trace-context/) |
| 标杆源码 | `open-telemetry/opentelemetry-python` | `BatchSpanProcessor` 有界 `deque` 环形缓冲、`os.register_at_fork` 线程重建与 `contextvars_context.py` Token 隔离 | [`opentelemetry-python`](https://github.com/open-telemetry/opentelemetry-python) |
| 标杆源码 | `langfuse/langfuse` | Trace/Observation/Score 模型、`OtelIngestionProcessor`、ClickHouse+PG+Redis+S3 混合存储、缓存分档计费与 Trace→Dataset 闭环 | [`langfuse/langfuse`](https://github.com/langfuse/langfuse) · [OTel Integration Docs](https://langfuse.com/docs/opentelemetry/get-started) |
| 标杆源码 | `Arize-ai/phoenix` | OpenInference `wrapt` 自动插桩、本地 SQLite (`~/.phoenix/`) 与 Parquet 导出、`phoenix-evals` Span 级评估 | [`Arize-ai/phoenix`](https://github.com/Arize-ai/phoenix) · [OpenInference Spec](https://github.com/Arize-ai/openinference) |
| 标杆源码 | `pydantic/logfire` | 零样板 OTel SDK 封装、`pydantic-core` Rust 验证钩子自动生成 Validation Span 与异步 `contextvars` 传播 | [`pydantic/logfire`](https://github.com/pydantic/logfire) · [Pydantic Plugin Docs](https://logfire.pydantic.dev/docs/integrations/pydantic/) |
| 经典论文 | Google *Dapper* (2010) · Meta *Canopy* (SOSP '17) | 低开销异步带外追踪、采样架构权衡、高并发异步执行图的关键路径（Critical Path）抽取 | [Dapper Technical Report](https://research.google/pubs/dapper-a-large-scale-distributed-systems-tracing-infrastructure/) · [Canopy SOSP '17](https://dl.acm.org/doi/10.1145/3132747.3132749) |

---

## 5. 知识掌握清单
**L1 · 核心概念与协议规范**
- [ ] 掌握 OTel `Trace / Span / SpanKind / Event / Link / Attribute / Status` 模型，并能设计覆盖 Agent 全生命周期的 5 层低基数 Span 树
- [ ] 熟记 OTel GenAI Semantic Conventions 核心字段（`gen_ai.operation.name`、输入/缓存命中/缓存写入/输出 Token、TTFT/TPOT、`finish_reasons`、`error.type`）
- [ ] 能严格区分 OpenAI/vLLM 与 Anthropic 的缓存 Token 上报口径差异，写出零误差的统一美元计费公式
- [ ] 能写出符合 W3C Trace Context 规范的 `traceparent` 编解码与合法性校验（拒绝非法长度、版本号 `ff` 与全零 ID）

**L2 · 异步并发、分析算法与安全脱敏**
- [ ] 理解 Python `contextvars.ContextVar` 的 HAMT 隔离机制，清楚 `asyncio.gather`、`asyncio.to_thread`、`ThreadPoolExecutor` 与 `async generator` 四种场景下的上下文传播差异
- [ ] 掌握用<strong>区间并集（Interval Union）</strong>计算并行子 Span 的独占耗时（Exclusive Time），并能从并行瀑布图中准确抽取真实墙钟关键路径（Critical Path）
- [ ] 掌握跨 HTTP、gRPC、MCP（`params._meta.traceparent`）与 A2A/消息队列的跨进程追踪上下文接力方案
- [ ] 能在应用侧 `RedactingSpanProcessor` 与 Collector 侧双重脱敏 API Key、Bearer Token、PII 并将超长工具输出截断外置为 `sha256` 摘要

**L3 · 生产架构与事故排障**
- [ ] 掌握 `BatchSpanProcessor` 有界队列防反压原理，能通过断网黑洞压测验证热路径零劣化（P99 增幅 `< 2ms`、业务成功率 `100%`）
- [ ] 能为高并发网关设计「Trace-ID 一致性哈希负载均衡 + Tail-Based Sampling Collector」集群，并准确估算内存缓冲水位
- [ ] 能独立根据瀑布图、缓存命中率曲线与 ClickHouse 诊断 SQL，快速排查 Prefix Cache 失效、孤儿 Span 断链与 `SimpleSpanProcessor` 阻塞事故

---

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node otel-tracing` 验证（参考实现：`python scripts/run-labs.py --node otel-tracing --mode solution --no-record`；故障演练：`python scripts/run-labs.py --node otel-tracing --mode bugs`）。

### 6.1 Kata 接口契约与边界条件（严格对齐 `./labs/exercise.py`）

| 待实现函数 / 方法 | 输入签名与契约要求 | 必测边界条件（Edge Cases） |
| :--- | :--- | :--- |
| `format_traceparent(trace_id, span_id, *, sampled=True)` | 输出标准 W3C 字符串 `'00-<trace_id>-<span_id>-<01\|00>'` | `sampled=True` 末尾为 `01`，`sampled=False` 为 `00` |
| `parse_traceparent(header)` | 解析合法 `traceparent` 并返回 `(trace_id, parent_span_id)` | 段数不为 4、长度非 `2-32-16-2`、含非十六进制字符、或全零 ID 时必须抛 `ValueError` |
| `compute_llm_cost_summary(spans, *, input_rate_per_1k=0.003, cached_rate_per_1k=0.0003, output_rate_per_1k=0.015)` | 汇总 `gen_ai.usage.{input_tokens, cache_read.input_tokens, output_tokens}`，返回含 6 个键的字典：`input_tokens`, `cached_tokens`, `uncached_input_tokens`, `output_tokens`, `cache_hit_rate`, `total_cost_usd` | 无任何 LLM Span 时 `input_tokens=0` 且 `cache_hit_rate=0.0`（不可除零）；`cached_tokens` 异常大于 `input_tokens` 时需截断为 `min(cached, input)` 防止负费用 |
| `build_waterfall(spans, trace_id)` | 按 `parent_span_id` 重建指定 `trace_id` 的前序遍历树（同级按 `start_ms` 升序），返回行字典含 `span_id`, `parent_span_id`, `name`, `depth`, `offset_ms`, `duration_ms`, `pct_of_total`, `status` | 需过滤掉其他 `trace_id` 的 Span；总时长为 `0` 时避免除零；当某子 Span 的 `parent_span_id` 不在当前列表（跨进程断链）时不能静默丢弃 |
| `GenAITracer.inject_traceparent()` & `GenAITracer.span(...)` | 从 `_CURRENT_TRACE_ID` / `_CURRENT_SPAN_ID` 读写上下文；支持 `remote_traceparent` 接入下游树；使用可注入 `clock_ms` 计时；异常时置 `status="ERROR"`、写入 `error.type` / `error.message` 并重新抛出 | **必须**在 `finally` 中 `reset(token)` 保证退出根 Span 后 `inject_traceparent() == {}`；在 `asyncio.gather` 并发分支中 `tool.A` 必须严格挂在 `worker.A` 下、绝不串到 `worker.B` |

### 6.2 Lab 1：为多 Agent Runtime + 跨进程工具服务接入全链路 OTel 追踪

1. 将第 3 节的 `AsyncOTelTracer`（或官方 `opentelemetry-sdk` + `OTLPSpanExporter`）集成到你的 `MultiAgentOrchestrator` 与一个独立的本地 HTTP/MCP Tool Server 中，确保每个并发 Worker 生成的子 Span 准确挂在对应 `invoke_agent` 子节点之下，且跨 HTTP/MCP 请求通过 `traceparent` 保持同一 `trace_id`。
2. 在本地用 Docker 拉起 `Arize Phoenix`（`:6006`）或 `Langfuse`（或导出标准 JSONL），运行一次含 3 个并发 Worker + 1 个阻塞线程池工具 + 至少 1 次工具报错重试的任务，验证所有跨进程 Span 严丝合缝地出现在同一棵树中，孤儿根 Span 数严格等于 `0`。
3. **排雷提示**：在 `asyncio.gather` 创建子协程前就必须进入父 Span；阻塞工具必须走 `asyncio.to_thread`；先跑通 `python scripts/run-labs.py --node otel-tracing --mode bugs` 亲眼观察全局父变量串树与缓存失效账单暴涨两个故障演练！

### 6.3 Lab 2：编写 Trace 瀑布图与瓶颈诊断 CLI，复现并定位“Prefix Cache 失效事故”

1. 编写 CLI 脚本 `./labs/trace_report.py <trace_id>`，输入一条 Trace，自动打印：① 耗时瀑布图与关键路径标记（`*`）；② 基于区间并集的独占耗时占比（`chat` vs `execute_tool` vs `context.compile` vs 编排调度间隙）；③ 每步 `input_tokens` 增长曲线与 Prefix Cache 命中率；④ 预估美元成本及“若无缓存”反事实差价。
2. 刻意制造两组对比 Trace：A 组在 System Prompt 头部注入秒级动态时间戳（破坏前缀缓存），B 组把时间戳移到最后一条 User Message 或按小时取整。运行分析 CLI，用实测数据对比两组的缓存命中率、TTFT 与成本差异，并把诊断报告写入 `./notes/`。

### 6.4 进阶挑战（Stretch Challenges）

1. **挑战 1：实现 Meta *Canopy* 风格的精确关键路径提取器**：扩展 `build_waterfall`，不仅返回前序树，还为每行输出 `exclusive_ms`（严格使用区间并集算法）与 `is_critical_path: bool` 标记，并对同一父节点下“先串行、再并行扇出、再串行”的混合阶段正确识别每个并发阶段的 Straggler，断言所有关键路径节点的 `exclusive_ms` 之和精确等于整条 Trace 的墙钟总时长。
2. **挑战 2：搭建本地 OTel Collector 尾部采样与双写实验台**：编写一份完整的 `otel-collector-config.yaml`，配置 `otlp` receiver → `transform` 脱敏 processor → `tailsampling` processor（保留所有 `ERROR`、耗时 `> 5s` 或 `gen_ai.usage.cache_read.input_tokens == 0` 的 Trace，其余 10% 采样）→ 同时导出到 `debug` 与本地 `Arize Phoenix`，写压测脚本灌入 200 条混合 Trace 验证 100% 异常召回与 ~90% 正常流量削减。
3. **挑战 3：混沌黑洞导出器与金丝雀脱敏 CI 套件**：实现一个可控延迟/随机 503 的本地 Mock OTLP Server，验证 `BatchSpanProcessor` 在下游完全不可用 30 秒期间，主 Agent 并发吞吐与 P99 延迟劣化 `< 2 ms`、`dropped_spans` 指标单调递增且内存驻留恒定；同时注入 5 类金丝雀 PII/API Key 断言落盘零泄露。

---

## 7. 过关自检题（含折叠参考要点）

1. **【L1 · 基础定位】为什么传统后端的 HTTP Access Log 与 Prometheus RED 指标不足以排查 Agent 故障？GenAI Trace 补齐了哪些决定性维度？**

<details>
<summary>参考思路与关键要点</summary>

- **因果拓扑与关键路径缺失**：一次用户请求内包含数十次串并行模型推理、子 Agent 扇出与 MCP 工具交互，平铺 HTTP 日志无法还原父子因果树，更无法用区间并集区分“被并行掩盖的非瓶颈耗时”与“真正决定用户等待的 Straggler 关键路径”。
- **HTTP 200 静默失血不可见**：Prefix Cache 命中率归零（账单暴涨 3~4 倍）、上下文压缩误删约束、`finish_reason="length"` 截断、Pydantic 校验失败静默重试、工具返回空结果全部表现为 HTTP 200 OK；只有将 `input/cache_read/output tokens`、TTFT/TPOT、`finish_reasons` 与工具元数据按 OTel GenAI 语义绑定在每个 Span 上，才能把隐性退化量化为可告警、可归因的工程事实。

</details>

2. **【L1 · 跨进程协议】当 Agent Runtime 通过 HTTP/JSON-RPC 调用远程 MCP Server，MCP Server 再通过 gRPC 调用本地沙箱，最后网关调 vLLM 时，如何确保四者的 Span 挂在同一棵 Trace 树下？**

<details>
<summary>参考思路与关键要点</summary>

- **统一遵循 W3C Trace Context 逐跳接力**：
  1. Agent Runtime 在根 Span `invoke_agent` 下创建客户端子 Span `S1`，发往 MCP Server 时将 `traceparent: 00-<trace_id>-<S1>-01` 注入 HTTP Header（Streamable HTTP）或 JSON-RPC `params._meta.traceparent`（stdio/通用 MCP 传输）。
  2. MCP Server 入口中间件提取并严格校验 `traceparent`（长度、十六进制、非全零），保留相同 `trace_id`、将 `S1` 设为 `parent_span_id` 创建自己的服务端 Span `S2`。
  3. MCP Server 调沙箱时保持 `trace_id` 不变，把 `parent_span_id` 更新为自己的新客户端 Span `S3` 写入 gRPC Metadata；沙箱与 vLLM 依此类推。
- **异步汇聚成树**：四个异构进程（Python / Node / Go / C++）各自通过 `BatchSpanProcessor` 将 Span 异步导出至同一 OTel Collector，后端按 `trace_id` 聚合并依据 `parent_span_id` 自动拼装出完整跨进程调用树。

</details>

3. **【L2 · 定量手算】某条 Trace 包含 4 个核心 Span（均挂在根 Span `root [0, 2400ms]` 下）：`llm.1 [50, 850ms]`（OpenAI 口径返回 `prompt_tokens=5000, cached_tokens=4000, completion_tokens=200`）；随后并发扇出两个工具 `tool.A [900, 1400ms]` 与 `tool.B [900, 1700ms]`；最后 `llm.2 [1750, 2350ms]`（`prompt_tokens=6000, cached_tokens=0, completion_tokens=400`）。按未命中输入 `$0.003/1K`、缓存命中 `$0.0003/1K`、输出 `$0.015/1K` 计算：① 真实墙钟耗时 vs 子 Span 累计耗时；② `root` 的独占耗时；③ 整条 Trace 的缓存命中率、总美元成本与诊断结论。**

<details>
<summary>参考思路与关键要点</summary>

- **① 真实墙钟耗时 vs 子 Span 累计耗时**：
  - 墙钟总耗时 $D_{\text{wall}} = 2400\text{ ms}$；
  - 4 个子 Span 累计耗时 $= 800 + 500 + 800 + 600 = \mathbf{2{,}700\text{ ms}}$（并行工具阶段 `tool.A` 的 `500 ms` 被 `tool.B` 的 `800 ms` 完全覆盖，关键路径为 `llm.1 (800ms) -> tool.B (800ms) -> llm.2 (600ms)` + `root` 调度间隙 `200ms` = `2,400 ms`）。
- **② `root` 的独占耗时（区间并集）**：
  - 合并 4 个子区间：`[50, 850]`（800ms）、`[900, 1400] ∪ [900, 1700] = [900, 1700]`（800ms）、`[1750, 2350]`（600ms），总覆盖测度 $= 800 + 800 + 600 = 2{,}200\text{ ms}$；
  - 因此 $D_{\text{self}}(\text{root}) = 2400 - 2200 = \mathbf{200\text{ ms}}$（对应 4 段间隙 `50+50+50+50=200ms`）。若错误地直接求和相减会得出 `2400 - 2700 = -300ms`。
- **③ 缓存命中率、总成本与诊断结论**：
  - 总输入 $= 5000 + 6000 = 11{,}000$，总缓存命中 $= 4000 + 0 = 4{,}000$，未命中输入 $= 7{,}000$，总输出 $= 600$；
  - 整体缓存命中率 $= 4000 / 11000 \approx \mathbf{36.36\%}$；
  - 总费用 $= 7.0 \times 0.003 + 4.0 \times 0.0003 + 0.6 \times 0.015 = \mathrm{USD}\,0.0210 + \mathrm{USD}\,0.0012 + \mathrm{USD}\,0.0090 = \mathbf{\mathrm{USD}\,0.0312}$；
  - **关键诊断**：第 2 轮 `llm.2` 输入涨到 6,000 但缓存命中突然归零（第 1 轮还命中 80%），首要嫌疑是工具返回后上下文编译器修改/重写了早期历史前缀，或在并发路由下第 2 轮请求被打到了无缓存的另一台推理副本！

</details>

4. **【L2 · 根因排查】如果某条线上 Trace 显示「`chat` 耗时占关键路径 85%，每步 `input_tokens` 线性增长，但 `cache_read.input_tokens` 始终为 0」，你会按什么优先级顺序排查？**

<details>
<summary>参考思路与关键要点</summary>

- **P0（Prefix 动态字节破坏）**：比对连续两步发给模型的原始请求字节序列（或按块算 Prefix Hash），检查 System Prompt、Tool Schema 定义或历史消息头部是否混入了每步变化的内容——典型元凶包括毫秒级时间戳、随机 `request_id`/`UUID`、Python `set`/未排序字典导致的 JSON 键序抖动，或中途改写早期工具消息。
- **P1（上下文压缩策略破坏前缀不变性）**：检查 `context.compile` Span 是否每步都从头部滑窗丢弃或重摘要早期消息；头部哪怕少 1 个 Token 都会导致整段后续 KV Prefix 全部失效，应改为分块追加式摘要（Append-only Compaction）或在达到硬水位时批量折叠。
- **P2（多副本推理路由无亲和性 / 缓存门槛未达标）**：检查多副本 vLLM/SGLang 网关是否开启基于会话/前缀哈希的 **Prefix-Aware Routing**（随机轮询会导致相邻两步落到不同 GPU 节点全盘落空）；同时确认单次共享前缀长度是否超过供应商最小缓存阈值（如 OpenAI 要求 `>= 1024 tokens`、Anthropic 需显式加 `cache_control` 断点且达标）。

</details>

5. **【L2 · 并发与高可用】在高并发 Agent 网关中：① 为什么使用 `ThreadPoolExecutor` 执行阻塞工具容易造成 Span 断链，该如何根治？② 当观测后端突然宕机或延迟飙升至 10 秒时，如何保证 Tracer 绝对不拖垮线上业务？**

<details>
<summary>参考思路与关键要点</summary>

- **① 线程池断链根因与根治**：
  - Python `asyncio.create_task()` 会自动复制当前协程的 `contextvars.Context`，但标准库 `ThreadPoolExecutor.submit()` 不会复制上下文，子线程读到 `_CURRENT_TRACE_ID == None` 从而新建孤儿根 Trace。
  - **根治方案**：优先使用 Python 3.9+ 的 `await asyncio.to_thread(fn, *args)`（其内部自动执行 `contextvars.copy_context().run`）；若使用自定义线程池，则封装 `ContextAwareThreadPoolExecutor` 在 `submit` 时捕获并传递当前 Context。
- **② 观测故障完全隔离（Zero-Blast-Radius）**：
  - **禁用 `SimpleSpanProcessor`**，强制使用有界环形队列的异步 `BatchSpanProcessor`；
  - 业务协程 `span.end()` 仅做非阻塞内存入队（`put_nowait` / `deque(maxlen=N)`），队列满直接丢弃并递增 `otel_dropped_spans_total` 指标——**业务可用性永远优先于观测完整性**；
  - 后台导出器配短超时（`export_timeout_millis <= 2000`）与退避熔断，防止死连接耗尽文件描述符与线程池。

</details>

6. **【L3 · 生产架构计算】某多 Agent 平台峰值流量为 `300 QPS`，平均每次请求产生 `40` 个 Span（平均每条 Span 序列化前占内存 `5 KB`），单次长任务 P99 持续 `90 秒`。现计划部署 OTel Collector 集群做尾部采样（Tail-Based Sampling，保留全部错误/超 15 秒/高成本 Trace，正常请求采 5%）。请回答：① 为什么不能用普通轮询负载均衡把流量发给多台 Tail-Sampling Collector？② 估算整个 Collector 集群的缓冲内存水位与合理副本数；③ 若偶发有持续 5 分钟的超长 Agent 任务超过 `decision_wait`，应如何架构处理？**

<details>
<summary>参考思路与关键要点</summary>

- **① 为什么禁止普通轮询（Round-Robin）**：Tail Sampling 必须在同一节点看到一条 Trace 的全部跨进程 Span 才能做完整决策（例如第 38 个 Span 报错，但前 37 个 Span 落在另外两台 Collector 上就会被当成正常请求误丢弃，导致“残缺半棵树”）。正确架构是**两层 Collector**：第一层 Gateway Collector 配置 `loadbalancingexporter` 按 `routing_key: traceID` 做一致性哈希，将相同 `trace_id` 的所有 Span 稳定路由到同一台第二层 Tail-Sampling Collector。
- **② 内存水位精确估算**：
  - 若设 `decision_wait = 90 s`、Go 运行时内存放大系数取 $2.5$：

    $$
    \text{RAM}_{\text{total}} = 300 \times 40 \times 5\,\text{KB} \times 90 \times 2.5 = 13.5\,\text{GB}
    $$

  - 工程上需留至少 2× 峰值突发冗余（约 `27 GB`），部署 **6~8 台** `8 GB RAM` 规格的 Tail-Sampling Collector 副本（单机常驻约 `2.2 GB` 缓冲，留足 GC 与流量翻倍余量），可将落盘 ClickHouse 的流量削减约 **90%+**。
- **③ 处理超长 5 分钟任务超过 `decision_wait` 的三大工程解法**：
  - 不应盲目把全局 `decision_wait` 调到 300 秒（会把集群内存放大 3.3 倍）；
  - 解法 A（**SpanLink 拆链**）：将跨分钟的异步长作业拆分为阶段性子 Trace，通过 `SpanLink` 关联同一 `conversation_id / run_id`；
  - 解法 B（**Streaming Span 决策缓存**）：对携带 `agent.long_running=true` 标签的 Trace 提前由规则命中直接 100% 放行（利用 OTel Tail Sampler 的 `decision_cache` 记住该 `trace_id` 已放行，后续迟到的 Span 自动跟随透传入库）。

</details>

7. **【L3 · Staff-Level 三连追问面试现场】上线两周后，财务和 SRE 联合发来 P1 告警：「核心多 Agent 编程助手过去 7 天月化 LLM 账单飙升了 3.2 倍，但网关 HTTP 错误率稳定在 0.1%，且 P50 端到端延迟只涨了 15%」。请分三轮完成 Staff 级排查与架构治理。**

<details>
<summary>参考思路与关键要点（三轮递进标准答卷）</summary>

- **Turn 1（第一现场：如何用 OTel GenAI 指标在 10 分钟内定界真凶，而不是盲猜模型涨价？）**
  - 立刻在 ClickHouse / Langfuse 按发版前后 7 天对比 4 个核心派生指标：
    1. **平均步数与每步 `input_tokens` 分布**：排查是否发生上下文膨胀或局部重试增多；
    2. **`cache_hit_rate` 分模型/分步骤趋势**：观察是否出现 Prefix Cache 局部或全量击穿（注意：为什么账单涨 3.2× 但 P50 延迟只涨 15%？因为大部分耗时在并行沙箱工具上，Prefill 延迟在非极端长度下仅占小头，而费用却按未命中 Token 10× 飙升！）；
    3. **`gen_ai.response.finish_reasons` 与隐藏 `ValidationError` 子 Span 频率**：排查结构化输出静默重试；
    4. **工具层 `output_bytes` 分布与 `gen_ai.response.model`**：检查是否被路由到了更贵模型或单个工具吐出巨量垃圾文本喂进了后续 10 轮上下文。
- **Turn 2（深入根因：排查发现三重合力——① 某 MCP 文件搜索工具开始返回未截断的 40KB 构建日志导致后 8 轮输入膨胀；② 某次工具 Schema 改动引发 28% 的 Pydantic 校验静默重试；③ 重试时往历史里插入了带毫秒时间戳的错误提示，击穿了剩余轮次的 Prefix Cache。如何量化每一项对 3.2× 账单的归因贡献？）**
  - 利用 Span 级属性做**反事实归因拆解**：
    - 统计带 `pydantic.validation_error` 或同 step 多次 `chat` Span 的多余 Token，精确算出“静默校验重试”贡献的美元占比；
    - 对比命中大日志工具（`tool.output_bytes > 10KB`）的 Trace vs 正常 Trace 的步均 `input_tokens` 增量，算出“工具载荷污染”贡献；
    - 对重试后所有 `cache_read.input_tokens == 0` 的 Span 按健康 80% 命中率重算反事实费用，算出“缓存击穿”贡献。
  - 三项归因之和与 3.2× 账单增幅闭合后，按 ROI 顺序逐项根治：工具出口硬截断+外置 Artifact 引用、修紧 Schema 枚举、重试错误提示移除动态时间戳并追加在尾部。
- **Turn 3（架构长治久安：如何重构追踪、采样与 CI 门禁体系，确保同类“静默涨费”以后上线前就被拦截？）**
  1. **线上实时护栏（Tail Sampling + 成本异常告警）**：在 OTel Collector 配置成本/缓存尾部采样规则（`cache_hit_rate < 50%` 或单次费用 `> 2× 基线` 100% 留存并触发 Slack/PagerDuty 告警），把发现周期从“7 天后财务告警”缩短到 **5 分钟**；
  2. **CI 预发黄金回归门禁**：将此次事故 Trace 沉淀为 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/) 与 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 的黄金回归用例，PR 合并门禁强校验：`cache_hit_rate` 跌幅 `<= 5%`、单任务 `total_cost_usd` 涨幅 `<= 10%`、`ValidationError` 重试率 `<= 2%`、任何 `tool.output` 注入上下文长度 `<= 4 KB`；
  3. **多模型网关统一归一化与零开销保障**：在网关层统一归一化 OpenAI/Anthropic 缓存计费字段，并定期运行黑洞导出混沌压测与金丝雀 PII 脱敏测试，保证可观测底座本身高可用、低成本、零泄密。

</details>
