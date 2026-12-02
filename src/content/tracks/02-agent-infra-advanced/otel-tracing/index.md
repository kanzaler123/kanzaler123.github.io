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

> **没有可观测性，优化 Agent 就是盲人摸象**：传统 Web 服务的请求是一条线性 RPC 链路（耗时 50ms、状态码 200/500 一目了然）；而生产级 Agent 一次用户请求背后，往往嵌套着 15 轮推理迭代、3 个并发子 Agent、20 次 MCP 工具调用与代码沙箱执行，墙钟耗时 48 秒、最终输出了一句看似通顺却完全错误的结论。传统文本日志和 HTTP Access Log 对这类故障毫无办法——你必须建立基于 OpenTelemetry（OTel）的结构化全链路 Span 追踪体系。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：给 Agent 一次任务里的每一轮思考、每一次工具调用和每一笔缓存折扣贴上父子编号和秒表，把“慢了 30 秒还莫名多花钱”的黑盒展开成一目了然的耗时瀑布图。
- **生活类比**：快递从下单到签收慢了 3 天，如果只看到“状态：已送达（200 OK）”，你根本不知道堵在哪儿；贴上统一的物流总单号（`trace_id`）和每一站的扫码时间戳（`Span`），展开一看立刻发现“分拣站 A 卡了 68 小时、省外干线只用 4 小时”，精准止损。
- **极简可跑玩具（16 行体验“父子 Span 嵌套计时 + 缓存命中率成本对比”）**：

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

- **进入本节前记住这 3 个词**：
  1. **Trace & Span 树**：一次完整任务共用一个 `trace_id`，内部每步操作各自是一个带 `parent_span_id` 的 Span 节点。
  2. **`contextvars` 与 `traceparent`**：进程内异步并发靠 `ContextVar` 隔离父子关系不串树，跨进程 HTTP/MCP 靠 W3C `traceparent` 请求头接力。
  3. **GenAI 语义指标**：把 `input_tokens`、`cache_read.input_tokens`、`output_tokens` 与 `finish_reasons` 绑定进 Span，专抓“返回 200 却悄悄失血”的隐性故障。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

以下是生产 Agent 上线后最常见、也最难用 `print` / 普通日志定位的三类事故：

1. **账单与延迟“隐形失血”（Prefix Cache 悄悄失效）**：某次发版不小心在 System Prompt 头部插入了精确到秒的 `current_time`，导致每一步的 KV Cache / Prompt Prefix Cache 命中率从 82% 暴跌到 0%。所有接口依然返回 `200 OK`，但每步 Prefill 重复计算全量历史，TTFT 从 400ms 恶化到 3.8s，账单暴涨 4 倍。
2. **多 Agent 并发下的尾延迟黑洞**：一次研究任务耗时 52 秒，终端用户以为是模型变慢；只有拉出嵌套瀑布图才发现，90% 的时间卡在 `worker-2` 内部某个 MCP 工具的第 3 次连接超时重试，而主控一直在同步空等。
3. **静默逻辑失败（HTTP 200 却答非所问）**：工具调用返回了空数组、上下文编译器把关键约束裁剪掉了、或模型输出因 `max_tokens` 被截断（`finish_reason="length"`）导致 JSON 解析降级——这些都不是传统异常栈，必须把**决策上下文属性**绑定到每一个 Span 上。

```mermaid
sequenceDiagram
    participant U as "Client / Gateway"
    participant R as "Agent Runtime (agent.run)"
    participant L as "LLM Engine / vLLM (llm.call)"
    participant M as "MCP Tool Server (tool.call)"
    participant S as "Sandbox Daemon (sandbox.exec)"

    U->>R: "HTTP POST /run (生成 trace_id)"
    Note over R: "Span: agent.step[1] -> context.compile"
    R->>L: "HTTP + traceparent: 00-{trace}-{span1}-01"
    L-->>R: "Tokens(in=4200, cached=3600, out=180) + TTFT=320ms"
    R->>M: "MCP Call + traceparent: 00-{trace}-{span2}-01"
    M->>S: "Exec RPC + traceparent: 00-{trace}-{span3}-01"
    S-->>M: "exit_code=0, cpu_ms=140"
    M-->>R: "Tool Result + Artifact Ref"
    R-->>U: "Final Answer (异步批量导出全部 Span -> OTLP)"
```

## 2. 核心原理深挖

### 2.1 OTel 核心数据模型与 Agent Span 树分层

OpenTelemetry 用统一的树状有向无环图描述分布式执行过程：
- **`Trace`**（128-bit `trace_id`）：对应一次完整的用户任务（一次 Agent Run），串联所有跨进程与跨协程操作。
- **`Span`**（64-bit `span_id` + `parent_span_id`）：代表一段带起止高精度时间戳的逻辑工作单元，附带结构化键值对 `attributes`、时间点 `events`（如首个 Token 到达 `first_token_received`）和状态码 `status (OK / ERROR)`。
- **推荐的 Agent 5 层标准 Span 拓扑**：
  1. `agent.run`（根 Span）：记录 `run_id`、总费用、总步数、终态（`completed / degraded / budget_exceeded`）。
  2. `agent.step`（循环迭代 Span）：区分单轮决策，支持在多 Agent 下嵌套 `agent.subagent` 子树。
  3. `context.compile`（上下文编译 Span）：记录压缩前后 Token 数、被丢弃/外置的消息段数，专治“上下文丢失约束”。
  4. `llm.call`（推理调用 Span）：记录 TTFT、TPOT、缓存命中率、采样参数与终止原因。
  5. `tool.call` / `sandbox.exec`（执行面 Span）：记录工具名、规范化参数摘要、重试次数、退出码与资源占用。

### 2.2 OTel GenAI Semantic Conventions 核心字段表

遵循社区标准 `open-telemetry/semantic-conventions` 的 GenAI 语义约定，能让你的埋点无需改代码直接接入 Langfuse、Arize Phoenix、Grafana Tempo 或 Datadog：

| 标准属性键（Attribute Key） | 含义与示例值 | 工程排障价值 |
| :--- | :--- | :--- |
| `gen_ai.system` / `gen_ai.request.model` | 推理后端与模型名（如 `vllm` / `qwen2.5-32b`） | 按模型维度聚合对比延迟与错误率 |
| `gen_ai.usage.input_tokens` / `output_tokens` | 单次输入/输出 Token 数 | 定位上下文膨胀拐点与成本归因 |
| `gen_ai.usage.cache_read.input_tokens` | 命中 KV / Prefix Cache 的输入 Token 数 | 实时计算缓存命中率 $\text{HitRate} = \frac{\text{cached}}{\text{input}}$ |
| `gen_ai.response.finish_reasons` | 终止原因（`stop` / `tool_calls` / `length` / `content_filter`） | 秒级发现隐性截断导致的 JSON 畸形 |
| `gen_ai.server.time_to_first_token` | 首 Token 延迟 TTFT（秒/毫秒） | 区分 Prefill 拥塞 vs Decode 慢 |
| `error.type` / `tool.name` / `tool.retry_count` | 标准化错误分类与工具维度标签 | 统计哪些工具是系统的可用性短板 |

### 2.3 跨进程上下文传播：W3C `traceparent` 与 `contextvars`

单进程内多 Agent 并发时，绝不能把“当前父 Span”存成全局变量（多个 `asyncio.Task` 会互相覆盖父子关系）；在 Python 异步运行时里必须使用 **`contextvars.ContextVar`**，它能随每个协程 Task 自动继承和隔离上下文。

跨进程（Agent Runtime → MCP Server → Sandbox → 本地 vLLM）则严格遵循 **W3C Trace Context** 规范，在 HTTP Header 或 JSON-RPC `_meta` 字段中透传 `traceparent`：

```text
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
             ^^ ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ ^^^^^^^^^^^^^^^^ ^^
             |  |                                |                └─ trace-flags (01=sampled)
             |  |                                └─ parent_span_id (16 hex)
             |  └─ trace_id (32 hex)
             └─ version (00)
```

下游服务解析出 `trace_id` 与 `parent_span_id` 后以此创建自己的子 Span，即使跨机器、跨语言（Python 调 Go 沙箱再调 C++ vLLM），所有 Span 也能在 OTLP 后端自动拼成一棵完整调用树。

### 2.4 热路径零阻塞、尾部采样与敏感数据脱敏

- **异步批量导出（BatchSpanProcessor）**：严禁在主推理热路径里同步 `POST` 单条 Span 到远端观测平台。主路径仅把 Span `put_nowait()` 放入有界内存队列（满了宁可丢弃统计指标并递增 `dropped_spans` 计数，也绝不反压拖垮线上业务），由独立后台协程按批量大小或时间窗口刷盘/发往 OTLP。
- **尾部采样（Tail Sampling）**：高流量生产环境全量存原始 Prompt/Tool Payload 成本极高。头部采样（入口随机采 5%）容易漏掉稀有的严重报错；尾部采样先在 Collector 缓冲整条 Trace，**100% 保留报错、高延迟（> P99）、缓存命中率骤降或高成本 Trace**，正常成功请求仅按 1%~5% 采样。
- **PII 与凭据脱敏**：在导出前通过正则/字段白名单处理器自动抹除 `Authorization`、API Key、邮箱、手机号与大段二进制输出（超出阈值仅留 `sha256` 与截断预览）。

## 3. 工程实战与最小可运行代码

下面给出一个零外部依赖、支持 `contextvars` 异步并发隔离、W3C `traceparent` 编解码、非阻塞异步批量落盘 JSONL 以及**终端耗时瀑布图分析器**的完整最小实现：

```python
import asyncio
import contextvars
import json
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

_current_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
_current_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("span_id", default=None)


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
        return max(0.0, self.end_ms - self.start_ms)


class AsyncOTelTracer:
    """兼容 OTel GenAI 语义与 W3C traceparent 的非阻塞异步 Span 追踪器。"""

    def __init__(self, out_path: str = "traces.jsonl", max_queue: int = 1024):
        self.out_path = Path(out_path)
        self._queue: asyncio.Queue[SpanRecord] = asyncio.Queue(maxsize=max_queue)
        self.dropped_spans = 0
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
            while len(batch) < 32 and not self._queue.empty():
                batch.append(self._queue.get_nowait())
            with self.out_path.open("a", encoding="utf-8") as f:
                for sp in batch:
                    f.write(json.dumps(asdict(sp), ensure_ascii=False) + "\n")
                    self._queue.task_done()

    def inject_traceparent(self) -> dict[str, str]:
        tid, sid = _current_trace_id.get(), _current_span_id.get()
        return {"traceparent": f"00-{tid}-{sid}-01"} if tid and sid else {}

    @staticmethod
    def parse_traceparent(header: str) -> tuple[str, str]:
        parts = header.strip().split("-")
        if len(parts) != 4 or len(parts[1]) != 32 or len(parts[2]) != 16:
            raise ValueError(f"Invalid traceparent: {header}")
        return parts[1], parts[2]

    @asynccontextmanager
    async def span(
        self, name: str, attributes: dict[str, Any] | None = None, remote_traceparent: str | None = None
    ) -> AsyncIterator[SpanRecord]:
        trace_id, parent_id = (
            self.parse_traceparent(remote_traceparent)
            if remote_traceparent
            else (_current_trace_id.get() or secrets.token_hex(16), _current_span_id.get())
        )
        rec = SpanRecord(trace_id, secrets.token_hex(8), parent_id, name, time.time() * 1000.0, attributes=dict(attributes or {}))
        t_tok, s_tok = _current_trace_id.set(trace_id), _current_span_id.set(rec.span_id)
        try:
            yield rec
        except Exception as exc:
            rec.status = "ERROR"
            rec.attributes.update({"error.type": type(exc).__name__, "error.message": str(exc)[:200]})
            raise
        finally:
            rec.end_ms = time.time() * 1000.0
            _current_trace_id.reset(t_tok)
            _current_span_id.reset(s_tok)
            try:
                self._queue.put_nowait(rec)  # 永不阻塞热路径
            except asyncio.QueueFull:
                self.dropped_spans += 1


def print_waterfall(jsonl_path: str, trace_id: str) -> None:
    spans = [s for s in map(json.loads, Path(jsonl_path).read_text(encoding="utf-8").splitlines()) if s["trace_id"] == trace_id]
    if not spans:
        return
    t0 = min(s["start_ms"] for s in spans)
    total = max(s["end_ms"] for s in spans) - t0 or 1.0
    children: dict[str | None, list[dict[str, Any]]] = {}
    for s in spans:
        children.setdefault(s["parent_span_id"], []).append(s)
    total_in = total_cached = 0
    print(f"\n=== Trace Waterfall: {trace_id[:12]}... (Total: {total:.1f} ms) ===")

    def walk(pid: str | None, depth: int) -> None:
        nonlocal total_in, total_cached
        for s in sorted(children.get(pid, []), key=lambda x: x["start_ms"]):
            dur = s["end_ms"] - s["start_ms"]
            bar = " " * int(((s["start_ms"] - t0) / total) * 30) + "#" * max(1, int((dur / total) * 30))
            total_in += int(s["attributes"].get("gen_ai.usage.input_tokens", 0))
            total_cached += int(s["attributes"].get("gen_ai.usage.cache_read.input_tokens", 0))
            print(f"{'  ' * depth + s['name']:<26} |{bar:<30}| {dur:6.1f} ms [{s['status']}]")
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    hit_rate = (total_cached / total_in * 100.0) if total_in else 0.0
    print(f"Summary -> InputTokens={total_in}, CachedTokens={total_cached}, CacheHitRate={hit_rate:.1f}%")


async def demo() -> None:
    path = "demo_traces.jsonl"
    Path(path).unlink(missing_ok=True)
    tracer = AsyncOTelTracer(path)
    tracer.start_exporter()
    async with tracer.span("agent.run", {"agent.id": "coder-v2"}) as root:
        async with tracer.span("agent.step.1"):
            async with tracer.span("context.compile", {"context.pruned_msgs": 2}):
                await asyncio.sleep(0.03)
            async with tracer.span("llm.call", {"gen_ai.system": "vllm", "gen_ai.request.model": "qwen2.5-32b"}) as s:
                await asyncio.sleep(0.18)
                s.attributes.update({"gen_ai.usage.input_tokens": 4800, "gen_ai.usage.cache_read.input_tokens": 3900, "gen_ai.usage.output_tokens": 210, "gen_ai.response.finish_reasons": ["tool_calls"]})
            headers = tracer.inject_traceparent()  # 模拟远程 MCP 服务收到 HTTP Header 后挂在同一棵树下
            async with tracer.span("tool.call.pytest", {"tool.name": "pytest"}, remote_traceparent=headers["traceparent"]):
                await asyncio.sleep(0.12)
    await tracer.shutdown()
    print_waterfall(path, root.trace_id)


if __name__ == "__main__":
    asyncio.run(demo())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

现代 Agent 可观测性已经彻底走出“各家框架发明一套私有日志 JSON”的蛮荒时代，全面收敛为 **「OpenTelemetry 传输与语义标准底座 + 垂直 Agent 观测/评估应用层」** 的分层格局。将 **OpenTelemetry GenAI Semantic Conventions** 与三大一线开源生态——**`langfuse/langfuse`**、**`Arize-ai/phoenix`** 和 **`pydantic/logfire`** 并列拆解，能清晰看到四者如何分工互补：

1. **统一标准协议层（OTel GenAI Semantic Conventions + W3C Trace Context）**：
   - 核心操作枚举 **`gen_ai.operation.name`** 将 Agent 全链路强制对齐到有限的标准语义：`invoke_agent`（对应 `agent.run` 根或子 Agent 调用）→ `chat`（对应 `llm.chat` 推理步）→ `execute_tool`（对应 `tool.execute` 外部工具/沙箱调用），并要求 Span 名遵循 `{gen_ai.operation.name} {gen_ai.request.model}`（如 `chat qwen2.5-32b`）的低基数命名规范，防止 Prometheus/ClickHouse 索引爆炸。
   - **成本与缓存核心字段统一**：`gen_ai.request.model`、`gen_ai.usage.input_tokens`、`gen_ai.usage.output_tokens` 以及前缀缓存命中统计 **`gen_ai.usage.cache_read.input_tokens`**（部分早期 SDK/版本记为 `gen_ai.usage.cache_read_input_tokens`，落地时应固定语义包版本并在 Ingestion 映射层同时兼容两种键名），配合缓存创建字段 `gen_ai.usage.cache_creation.input_tokens`，直接支撑单步有效计费与前缀命中率 $\text{HitRate} = \frac{T_{\text{cache\_read}}}{T_{\text{input}}}$ 的精确核算。
   - **标准父子 Span 树模型**：`invoke_agent (agent.run)` 作为根 Span 绑定 `gen_ai.agent.id` 与 `gen_ai.conversation.id`，其下嵌套每轮 `chat (llm.chat)` 与并发 `execute_tool (tool.execute)`，跨进程经 W3C `traceparent` 穿透至 MCP Server、Sandbox Daemon 与推理网关。

2. **三大开源生产栈的定位与核心取舍矩阵**：

| 对比维度 | `langfuse/langfuse` | `Arize-ai/phoenix` | `pydantic/logfire` |
| :--- | :--- | :--- | :--- |
| **核心定位** | 全栈生产 LLMOps 平台（追踪 + Prompt 版本 + 成本 + 评测闭环） | 开发者本地优先 / 轻量化 AI 追踪与 RAG/Eval 诊断台 | 零样板 Python/OTel 原生工程观测（深度融合 Pydantic 生态） |
| **语义协议** | 原生 OTLP (`/api/public/otel/v1/traces`) + 自研 Observations 映射 | 主导 **OpenInference**（建立在 OTel 之上的 LLM/Agent 语义扩展） | 纯正 OpenTelemetry SDK + `pydantic-core` 校验事件原生埋点 |
| **存储引擎** | **混合重架构**：ClickHouse (OLAP 轨迹) + PostgreSQL (OLTP 元数据) + Redis/BullMQ + S3 | **轻量嵌入优先**：本地零配置 SQLite (`~/.phoenix/`) + Parquet 导入导出（生产可切 Postgres） | 标准 OTLP 后端导出（云端列式存储或对接任意 OTel Collector） |
| **最擅长解决的问题** | 团队协作、线上 Prompt 灰度版本关联、精准美元账单表、线上 Trace 一键沉淀 Eval 数据集 | 单条命令本地拉起排查、非侵入式自动插桩、检索 Chunk 相关性诊断与 Span 级 LLM-as-a-Judge | 极低心智负担接入、毫秒级定位结构化输出 `ValidationError` 与异步并发 `contextvars` 链路 |
| **工程代价** | 自托管组件多（需运维 CH/PG/Redis/S3），适合团队级生产集群 | 多租户权限与企业级 Prompt 管理较弱，偏单机/小团队研发与评测分析 | 深度绑定 Python/Pydantic 生态，非 Python 微服务需走标准 OTel 接入 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `langfuse/langfuse`：Observations 统一建模、混合存储与 Trace→Dataset 闭环

- **核心模块路径**：
  - `web/src/pages/api/public/otel/v1/traces/` & `packages/shared/src/server/ingestion/`：`OtelIngestionProcessor` 将标准 OTLP Protobuf/JSON Span 映射为内部模型。
  - `packages/shared/clickhouse/migrations/` & `packages/shared/prisma/schema.prisma`：ClickHouse 轨迹大表与 PostgreSQL 事务元数据表分离设计。
  - `worker/src/queues/`：基于 Redis + BullMQ 的异步摄取、成本计算与在线 LLM-as-a-Judge 评估队列。
- **核心机制与数据流**：
  - **Trace / Observation (Generation · Span · Event) / Score 四层模型**：Langfuse 把所有 OTel Span 统一落入 `observations` 表，通过 `type` 字段区分为 `GENERATION`（模型推理，绑定 `prompt_name` / `prompt_version`、`usage_details` 与 `cost_details`）、`SPAN`（工具/子图/检索）和 `EVENT`（离散事件）；外部人工标注或自动评测写入 `scores` 表并关联到具体 `trace_id` 或 `observation_id`。
  - **为什么采用「ClickHouse 反范式 + PostgreSQL + S3」混合存储？** 早期仅用 Postgres 存全量 LLM Prompt/Completion 会在百万级 Span 时迅速打爆索引与 VACUUM。v3 架构把高频分析型 `traces/observations/scores` 迁移至 ClickHouse，并在 `observations` 行内冗余 `user_id / session_id / trace_id` 避免大表 JOIN；超大原始 Payload 经 S3 对象存储落盘；计费模块按模型名正则匹配 `models` 价格表，分别对普通 Input、Cache Read Input（如 0.1× 折扣价）、Cache Creation Input 与 Output Token 独立核算精确美元成本。
  - **线上 Trace → Eval 数据集飞轮**：当运营或自动告警发现低分/报错 Trace 时，通过 Dataset API 将该 Trace 的规范化输入与期望输出一键沉淀为 `DatasetItem`，直接驱动后续版本的批量回归对比。

#### 2) `Arize-ai/phoenix`：OpenInference 自动插桩与 SQLite/Parquet 本地诊断

- **核心模块路径**：
  - `packages/phoenix-otel/` 与 `openinference-instrumentation-*` 系列插件：非侵入式自动插桩层。
  - `src/phoenix/server/` & `src/phoenix/db/`：内置 OTLP HTTP（`:6006/v1/traces`）与 gRPC（`:4317`）接收器及 SQLite 嵌入式存储。
  - `packages/phoenix-evals/`：Span 级 LLM-as-a-Judge 分类器与检索文档相关性诊断。
- **核心机制与取舍**：
  - **非侵入式 Monkey-Patch / Wrapper**：安装 `openinference-instrumentation-openai` 等插件后，应用无需手写一行 `with tracer.span(...)`，插件自动拦截 SDK 客户端方法，将消息数组、工具 Schema、检索到的 `retrieval.documents` 及嵌入向量元数据按 OpenInference 语义规范打进标准 OTel Span。
  - **SQLite + Parquet 极简工作流**：默认在 `~/.phoenix/` 下以单文件 SQLite 持久化全部 Trace，开发者在本地 `px.launch_app()` 即可打开可视化瀑布图；更关键的是内置 `px.Client().get_spans_dataframe()` 可一键导出为 **Pandas DataFrame / Parquet 列式文件**，方便直接写 Python 脚本对数百条 Agent 轨迹做批处理检索召回诊断、幻觉率聚类与离线 LLM-as-a-Judge 评分写回。

#### 3) `pydantic/logfire`：零样板 OTel 封装、`pydantic-core` Rust 钩子与 `contextvars` 安全传播

- **核心模块路径**：
  - `logfire/_internal/main.py` & `logfire/_internal/config.py`：`logfire.configure()` 封装 OTel `TracerProvider`、`BatchSpanProcessor` 与异步安全导出配置。
  - `logfire/_internal/integrations/pydantic.py`：接入 Pydantic v2 底层 Rust 引擎 `pydantic-core` 的插件钩子（`PluggableSchemaValidator`）。
- **核心工程亮点**：
  - **零手工埋点的结构化输出排障**：Agent 工程中最隐蔽的故障之一是模型输出的 Tool Call 参数或 Structured Output 触发 Pydantic `ValidationError` 后被框架静默吞掉重试，导致延迟翻倍却查不到根因。启用 `logfire.instrument_pydantic(record="all")`（或仅记录失败 `record="failure"`）后，Rust 校验器在每次模型解析失败时自动在当前活跃父 Span 下挂载子 Span，精确记录字段路径、期望类型与模型输出的畸形载荷。
  - **零泄漏 `contextvars` 异步传播**：Logfire 复用并加固了 OTel Python 基于 `contextvars.ContextVar` 的上下文栈管理，确保在 FastAPI 请求 → `asyncio.gather` 多 Agent 并发扇出 → 嵌套工具调用 → Pydantic 校验的完整链路中，每个协程严格继承自己的父 Span，并在上下文退出时自动 `detach(token)`，杜绝高并发协程交叉串树。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点核心依据为工业界标准规范（**OpenTelemetry GenAI Semantic Conventions**、**W3C Trace Context Level 1/2** 与 **OpenInference 规范**），生产上线前必须通过三项可观测性工程红线验收：

1. **热路径延迟零劣化基准（Zero-Overhead Hot Path）**：对比关闭追踪 vs 开启 OTel `BatchSpanProcessor`（默认 `max_queue_size=2048`、`schedule_delay_millis=5000`）时网关 P99 额外耗时应 `< 2ms`；当人为切断 OTLP 后端网络模拟宕机时，Agent 主业务成功率必须保持 **100%**，仅递增 `otel_dropped_spans_total` 计数而不发生协程阻塞或 OOM。
2. **跨进程断树率 = 0%**：在 `Agent Runtime -> HTTP/MCP Server -> Sandbox Daemon -> vLLM` 四跳链路中，逐跳校验 `traceparent` 透传，确保 100% 的下游 Span 正确归属同一 `trace_id`，无孤儿根 Span。
3. **语义合规与隐私脱敏基准**：所有 `llm.chat` Span 必须上报 `gen_ai.operation.name`、`gen_ai.request.model`、`gen_ai.usage.input_tokens`、`gen_ai.usage.cache_read.input_tokens` 与 `gen_ai.response.finish_reasons`；同时在 SpanProcessor 导出前完成 `Bearer / sk-` 密钥与 PII 脱敏。
4. **跨阶段衔接**：
   - 承接 [multi-agent-orch](/notes/02-agent-infra-advanced/multi-agent-orch/)：并发扇出多 Worker 时，本节的 `contextvars` 隔离与嵌套 `invoke_agent` Span 树是定位慢分支木桶效应与验证跨 Worker 前缀缓存命中率的唯一透视镜；
   - 输血 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/)：包含完整编译上下文、LLM 决策与工具入出参的 OTel Trace，可无损转换为离线 Cassette 录像用于零副作用回放；
   - 赋能 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/)：Langfuse / Phoenix 将线上报错与高延迟 Trace 直接沉淀为回归集样本，并把 Span 级耗时、Token 成本与安全违例信号统一喂给 CI 门禁。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 行业标准 | OpenTelemetry GenAI Semantic Conventions & W3C Trace Context | `gen_ai.operation.name`、`gen_ai.usage.cache_read.input_tokens`、Agent 嵌套 Span 规范与 `traceparent` 跨进程传播 | [`open-telemetry/semantic-conventions`](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai) · [W3C Trace Context](https://www.w3.org/TR/trace-context/) |
| 标杆源码 | `langfuse/langfuse` | Trace/Observation/Score 模型、`OtelIngestionProcessor`、ClickHouse+PG+Redis+S3 混合存储、成本核算表与 Trace→Dataset 闭环 | [`langfuse/langfuse`](https://github.com/langfuse/langfuse) · [OTel Integration Docs](https://langfuse.com/docs/opentelemetry/get-started) |
| 标杆源码 | `Arize-ai/phoenix` | OpenInference 自动插桩、本地 SQLite (`~/.phoenix/`) 与 Parquet 导出、`phoenix-evals` Span 级评估与 RAG 诊断 | [`Arize-ai/phoenix`](https://github.com/Arize-ai/phoenix) · [OpenInference Spec](https://github.com/Arize-ai/openinference) |
| 标杆源码 | `pydantic/logfire` | 零样板 OTel SDK 封装、`pydantic-core` Rust 验证钩子自动生成 Validation Span 与异步 `contextvars` 防泄漏传播 | [`pydantic/logfire`](https://github.com/pydantic/logfire) · [Pydantic Plugin Docs](https://logfire.pydantic.dev/docs/integrations/pydantic/) |

## 5. 知识掌握清单
- [ ] 掌握 OTel `Trace / Span / Event / Attribute / Status` 模型，并能设计覆盖 Agent 全生命周期的 5 层 Span 树
- [ ] 熟记 OTel GenAI Semantic Conventions 核心字段（输入/输出 Token、缓存命中 Token、TTFT、Finish Reason、Error Type）
- [ ] 理解 Python 异步并发下为何必须用 `contextvars.ContextVar` 维护活跃 Span，而不是线程局部变量或全局变量
- [ ] 能写出 W3C `traceparent` 的注入与解析逻辑，将 Agent Runtime → MCP Server → Sandbox → 推理服务串入同一棵树
- [ ] 掌握非阻塞异步批量导出（有界队列 + 丢弃计数防反压）与头部采样 vs 尾部采样的架构权衡
- [ ] 能在 Exporter 管道中对 API Key、PII 及超大工具输出做前置脱敏与截断，防止观测库泄漏密钥或写爆磁盘
- [ ] 能根据 Trace 瀑布图和缓存命中率曲线，快速定位 Prefill 缓存失效、工具长尾超时和静默截断故障

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node otel-tracing` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：为多 Agent Runtime + 跨进程工具服务接入全链路 OTel 追踪
1. 将上文的 `AsyncOTelTracer`（或官方 `opentelemetry-sdk` + `OTLPSpanExporter`）集成到你的 `MultiAgentOrchestrator` 与一个独立的本地 HTTP/MCP Tool Server 中，确保每个并发 Worker 生成的子 Span 准确挂在对应 `agent.subagent` 之下，且跨 HTTP 请求通过 `traceparent` 保持同一 `trace_id`。
2. 在本地用 Docker 拉起 `Arize Phoenix` 或 `Langfuse`（或继续导出标准 JSONL），运行一次含 3 个并发 Worker + 至少 1 次工具报错重试的任务，验证所有跨进程 Span 严丝合缝地出现在同一棵树中，且无任何孤儿 Root Span。
3. **常见坑点**：在 `asyncio.gather` 创建子协程前就必须进入父 Span；跨线程池调用 `asyncio.to_thread` 时要注意 `contextvars` 自动拷贝行为；切忌忘记在 `finally` 中 `reset(token)` 否则会导致上下文泄漏污染下一个请求。

### Lab 2：编写 Trace 瀑布图与瓶颈诊断 CLI，复现并定位“Prefix Cache 失效事故”
1. 编写 CLI 脚本 `./labs/trace_report.py <trace_id>`，输入一条 Trace，自动打印：① 耗时瀑布图；② 分层耗时占比（`llm.call` vs `tool.call` vs `context.compile`）；③ 每步 `input_tokens` 增长曲线与 Prefix Cache 命中率；④ 预估美元成本。
2. 刻意制造两组对比 Trace：A 组在 System Prompt 头部注入动态时间戳（破坏前缀缓存），B 组把时间戳移到最后一条 User Message 或按小时取整。运行分析 CLI，用数据对比两组的缓存命中率与 TTFT 差异，并把诊断结论写入 `./notes/`。

## 7. 过关自检题（含折叠参考要点）

1. **为什么传统后端的 HTTP Access Log 与 Prometheus 指标不足以排查 Agent 故障？GenAI Trace 补齐了哪些决定性维度？**

<details>
<summary>参考思路与关键要点</summary>

- **因果拓扑缺失**：一次用户请求内包含数十次串并行模型与工具交互，平铺的 HTTP 日志无法还原嵌套因果树（哪个子 Agent 的哪一步触发了哪次重试）。
- **静默语义失败不可见**：模型幻觉、上下文裁剪丢约束、`finish_reason="length"` 截断、Prefix Cache 失效全部返回 HTTP 200，只有把 `input/cached/output tokens`、TTFT、编译后上下文摘要与工具入参绑定在 Span 属性上，才能把“为什么答错/变慢”变成可观测事实。

</details>

2. **当 Agent Runtime 通过 HTTP 调用远程 MCP Server，MCP Server 再调用本地 vLLM 时，如何确保三者的 Span 挂在同一棵 Trace 树下？**

<details>
<summary>参考思路与关键要点</summary>

- **协议层透传**：遵循 W3C Trace Context 标准，Agent Runtime 在发往 MCP Server 的 HTTP Header（或 JSON-RPC `_meta`）中注入 `traceparent: 00-<trace_id>-<current_span_id>-01`。
- **逐跳继承与重签**：MCP Server 入口中间件提取 `trace_id` 与 `parent_span_id`，生成自己的 `span_id`；再往下游 vLLM 发请求时，保持 `trace_id` 不变，把 `parent_span_id` 更新为 MCP Server 自己的 `span_id` 继续透传。三方异步上报到同一 OTLP 后端即可自动组装成树。

</details>

3. **如果某条线上 Trace 显示「`llm.call` 耗时占总时长 85%，每步 `input_tokens` 线性增长，但 `cache_read.input_tokens` 始终为 0」，你会按什么顺序排查？**

<details>
<summary>参考思路与关键要点</summary>

- **第一嫌疑（Prefix 动态破坏）**：检查 System Prompt、Tool Schema 列表或历史消息前缀中是否混入了每步变化的内容（如毫秒级时间戳、随机 UUID、无序遍历的 Python `set`/字典键序、或中途修改早期消息内容）。
- **第二嫌疑（上下文压缩方式破坏前缀）**：检查是否在每步都从头部滑窗丢弃或重写早期消息，导致整个消息前缀每次都与上一步不同，从而使 KV Cache 无法复用。
- **第三嫌疑（推理侧配置/路由）**：检查多副本 vLLM/SGLang 网关是否开启了 Prefix-Aware Routing（如 Session Affinity），避免同一会话的连续请求被随机负载均衡打到不同 GPU 节点导致缓存全部落空。

</details>

4. **在高并发 Agent 网关中，如果观测后端（如 Langfuse / Tempo）突然宕机或延迟飙升至 10 秒，如何保证 Tracer 不会把线上 Agent 服务一起拖死？**

<details>
<summary>参考思路与关键要点</summary>

- **解耦与非阻塞入队**：业务协程结束 Span 时只做内存操作 `queue.put_nowait(span)`，绝不在热路径上做网络 IO 或 `await queue.put()`（防止反压阻塞请求）。
- **有界缓冲与优雅丢弃**：队列设硬容量上限（如 4096 条），满队时主动丢弃最旧或最新 Span 并暴露 `otel_dropped_spans_total` 告警指标——系统可用性永远高于观测完整性。
- **导出器隔离**：后台批量导出协程配独立短超时（如 2s）与熔断退避，避免重试风暴耗尽连接池。

</details>
