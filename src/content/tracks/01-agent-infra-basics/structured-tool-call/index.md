---
id: structured-tool-call
title: 工具调用与结构化输出
titleEn: Tool Use & Schema Output
stage: 核心闭环层
stageEn: Core Loop
stageOrder: 1
order: 2
prereqs: [agent-loop-fsm]
crossPrereqs: [network-sse-rpc]
status: todo
deliverable: 用原始 HTTP+SSE 跑通并行 Tool Calling 与 Pydantic 校验失败反馈自动重试
---

# 工具调用与结构化输出

> **核心定位**：LLM 输出的本质是概率分布采样的 Token 文本流，而下游工具是强类型、带契约约束的程序函数。真正理解原始 HTTP/SSE 报文里的流式 `tool_calls` 增量拼接、并行调用 `tool_call_id` 协议不变量，以及三层结构化可靠性阶梯，是把 Agent 从「偶尔能跑」推进到「生产可用」的关键门槛。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：大模型吐出来的是按字蹦出来的碎文本，工具函数要的是严丝合缝的表格数据；本节就是把碎文本拼成完整订单、安检打回错单并保证“有叫必有回”。
- **生活类比**：餐厅里一桌客人同时点了 3 道菜（编号 `#1`、`#2`、`#3`），传菜员是对讲机断断续续报菜名，你必须按桌号槽位把碎片拼齐；如果 `#2` 写着“辣度=999”超标，厨房不能直接把 `#2` 扔垃圾桶装没看见，必须贴条“#2 辣度超标请重填”退回给客人，否则整桌订单会卡死报错。
- **极简可跑玩具（17 行体验“分片拼接 + 安检退单 + 1:1 回执”）**：

```python
import json

chunks = [(0, '{"city":'), (1, '{"city":"SH"}'), (0, '"BJ","days":99}')]
slots = {}
for idx, piece in chunks:
    slots[idx] = slots.get(idx, "") + piece

for idx, raw in sorted(slots.items()):
    args = json.loads(raw)
    if args.get("days", 1) > 7:
        reply = {"call_id": f"c{idx}", "error": "days 必须 <= 7，请修正重试"}
    else:
        reply = {"call_id": f"c{idx}", "result": f"{args['city']} 晴 24°C"}
    print(reply)
```

- **进入本节前记住这 3 个词**：
  1. **按 `index` 拼装（SSE Assembly）**：流式返回时多个工具调用的参数碎片会穿插到达，必须按整数槽位 `index` 分别拼齐。
  2. **1:1 回执不变量（`tool_call_id`）**：模型一次发起 3 个工具调用，就必须原封不动回传 3 条带对应 ID 的结果，哪怕其中 1 个失败。
  3. **校验回灌自愈（Validation Retry）**：参数类型或范围违规时，把精简报错当工具结果喂回模型，让它在有限次重试内自动改对。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在真实生产流量里，超过一半的 Agent 运行时故障并非模型“不够聪明”，而是死在**模型输出流与工具函数接口之间的协议裂缝**上：

1. **流式分片撕裂 JSON**：开启 `stream=true` 降低首字延迟（TTFT）后，一个工具调用的 `arguments` 字段会被推理引擎按 Token 切成几十个 SSE `data:` 帧，且多个并行工具调用的增量块会交错到达。一旦按普通文本拼接或漏看 `index`，JSON 立刻损毁。
2. **孤悬 `tool_call_id` 触发 HTTP 400 雪崩**：当模型一次发起 3 个并行工具调用，若第 2 个工具超时抛出异常而被直接跳过，下一轮发往 LLM API 的消息数组就会缺少对应的 `tool` / `tool_result` 回执。OpenAI 与 Anthropic 服务端都会直接拒收整条请求（HTTP 400），令整个会话彻底报废。
3. **语义合法但契约违法的参数幻觉**：JSON 语法虽然合法，却漏填必填字段、把 `int` 写成 `"42"`、编造不在枚举里的字段名，或把 `limit=1000000` 塞给数据库查询。若不做强校验边界直接执行，轻则工具报错，重则拖垮下游服务。
4. **错误路径混为一谈**：把「网络/JSON 解析截断」「Pydantic 参数契约校验失败」和「工具业务执行失败」全部一刀切抛异常或一律盲目重试，会造成无意义的重复计费与死循环。

下面的时序图展示了生产级流式工具调用与校验自愈闭环的完整数据流：

```mermaid
sequenceDiagram
    participant Loop as "Agent FSM"
    participant LLM as "LLM API (SSE Stream)"
    participant Asm as "SSE Delta Assembler"
    participant Val as "Pydantic Validator"
    participant Exec as "Parallel TaskGroup"

    Loop->>LLM: "POST /chat/completions (stream=true, tools)"
    loop "SSE data chunks"
        LLM-->>Asm: "delta.content / delta.tool_calls[index]"
    end
    Asm-->>Loop: "Assembled Text + ToolCalls[]"
    Loop->>Val: "Validate each call.arguments against Schema"
    alt "Schema ValidationError"
        Val-->>Loop: "Structured ValidationError (tool_call_id preserved)"
        Loop->>LLM: "Feed error as tool message -> Self-heal retry"
    else "All Valid"
        Loop->>Exec: "Fan-out parallel calls via asyncio.TaskGroup"
        Exec-->>Loop: "1:1 tool_result per tool_call_id (incl. timeout)"
        Loop->>LLM: "Next turn with complete tool_results"
    end
```

## 2. 核心原理深挖

### 2.1 原始 SSE Wire Protocol 与增量拼接机理

脱离高层 SDK，直接看线上真实跑的 HTTP/SSE 字节流，两大主流协议的增量编码设计一目了然：

- **OpenAI Chat Completions API**：采用 `data: {...}\n\n` 帧格式，以 `data: [DONE]` 结束。多个并行工具调用通过 **`delta.tool_calls[].index`** 区分槽位。只有每个槽位的**首个 chunk** 携带 `id` 和 `function.name`，后续十几个 chunk 往往只带 `index` 和 `function.arguments` 文本碎片：

```json
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a1","type":"function","function":{"name":"query_sql","arguments":""}}]},"finish_reason":null}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"limit\":"}}]},"finish_reason":null}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"SHA\"}"}}]},"finish_reason":null}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"10}"}}]},"finish_reason":null}]}
data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}
```

- **Anthropic Messages API**：采用带命名 `event:` 的块生命周期模型：`content_block_start`（声明 `type: "tool_use"`, `id`, `name` 与 `index`）→ 若干个 `content_block_delta`（`type: "input_json_delta"`, `partial_json`）→ `content_block_stop` → `message_delta`（`stop_reason: "tool_use"`）。
- **截断哨兵检查**：必须在拼接完成后显式检查 `finish_reason` / `stop_reason`。若因 `max_tokens` 触顶返回 `length` / `max_tokens`，即使拼出的字符串看起来像半截 JSON，也绝不能送去执行工具，而应识别为输出截断故障。

### 2.2 并行工具调用与 `tool_call_id` 协议不变量

现代模型常在单轮决策中同时发出多个独立查询（例如同时读 3 个源码文件）。串行执行会让总耗时变成 $\sum_i t_i$，而用 `asyncio.TaskGroup` 配合 `asyncio.Semaphore` 并发派发可将墙钟延迟压至 $\max_i t_i$。

并行派发必须死守一条铁律——**1:1 回执不变量**：

> 如果 `assistant` 消息包含 $K$ 个 `tool_calls`，则紧随其后的消息流中**必须**包含恰好 $K$ 条对应的 `tool`（OpenAI）或 `tool_result`（Anthropic）消息，且每一条的 `tool_call_id` 严格一一匹配，哪怕某一个工具参数校验失败、超时或抛出未捕获异常。

在 `asyncio.TaskGroup` 中尤其要注意：**不要让单个工具异常直接冒泡打爆整个 `TaskGroup`**，否则其余已成功或正在跑的工具会被连带取消。每个子任务内部必须 `try/except` 捕获超时和业务异常，转化为结构化错误回执返回（同时放行 `asyncio.CancelledError`）。

### 2.3 Schema 工程：降低参数幻觉率的第一性原理

工具 Schema 会被直接序列化进模型的 System/Tool Token 序列，它的设计质量直接决定参数准确率与 Token 开销：

- **强约束优于自然语言祈祷**：优先用 JSON Schema 的 `enum`、`minimum`/`maximum`、`pattern`、`required` 和 `additionalProperties: false`，而不是在 `description` 里写一大段“请务必不要传非法值”。
- **扁平优先，减少深层嵌套**：超过 3 层的嵌套对象和复杂 `anyOf`/`oneOf` 联合类型会显著增加弱模型或量化模型的结构错误率；字段名应自解释（如 `start_line_1indexed` 优于模糊的 `offset`）。
- **精简描述控制上下文噪声**：每个工具描述 1–2 句说清**何时用、何时不用、边界条件**即可，避免把整份 REST API 文档塞进 Schema 挤占上下文预算。

### 2.4 三层结构化保障阶梯与错误分流

工程上不能只依赖单一手段保证输出合法，应按场景在三层保障阶梯中做权衡：

| 保障层级 | 核心机制 | 100% 语法合规 | 延迟 / 吞吐开销 | 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **L1：应用层校验回灌（Pydantic + Retry）** | 自由解码后本地校验，把 `ValidationError` 当 Observation 喂回重试（如 `instructor`） | 否（依赖重试收敛，通常 1–2 轮） | 失败时增加整轮 RTT 与 Prefill 成本 | 跨语义约束（如 `end_date > start_date`）、所有模型通用 |
| **L2：Provider Structured Outputs** | 服务端开启 `strict: true` / `response_format: json_schema` | **是**（受限于 Schema 子集） | 首次编译 Schema 略增延迟，后续缓存 | 云端 API 强契约调用，仍需应用层做业务语义校验 |
| **L3：推理引擎受限解码（Constrained Decoding）** | 推理层用 FSM/PDA 掩码每步 logits（如 XGrammar / Outlines / vLLM） | **是**（Token 级零非法分支） | CPU 掩码计算 < 1ms/step，几乎无重试 | 自托管本地推理集群（衔接阶段 5.1 `constrained-decoding`） |

同时，运行时必须将错误严格分流为三条路径：**① 解析/截断失败**（`finish_reason == "length"` 或非法 JSON → 提示精简输出或调大 `max_tokens`）；**② 参数契约校验失败**（Pydantic `ValidationError` → 零副作用直接回灌精确字段错误，限重试 2 次）；**③ 工具执行失败**（下游超时/5xx/权限拒绝 → 交由 Tool Gateway 熔断或转结构化 Observation）。

## 3. 工程实战与最小可运行代码

以下代码演示两个生产核心组件：① 原始 SSE 多路增量拼接器（同时还原交错的文本与多个 `tool_calls`）；② 基于 Pydantic v2 的强类型校验自愈 + `asyncio.TaskGroup` 并发派发器（保证超时下依然维持 1:1 `tool_call_id` 协议合法性）：

```python
from __future__ import annotations

import asyncio, json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal
from pydantic import BaseModel, Field, ValidationError, model_validator


@dataclass
class _PartialToolCall:
    id: str = ""; name: str = ""; arguments_chunks: list[str] = field(default_factory=list)

class SSEToolCallAssembler:
    """Reassembles interleaved text deltas and multi-index streaming tool_calls."""
    def __init__(self) -> None:
        self.text_chunks: list[str] = []; self._calls: dict[int, _PartialToolCall] = {}; self.finish_reason: str | None = None

    def feed_sse_line(self, raw_line: str) -> str | None:
        line = raw_line.strip()
        if not line.startswith("data:") or (payload := line[5:].strip()) == "[DONE]": return None
        chunk = json.loads(payload)
        if not chunk.get("choices"): return None
        choice = chunk["choices"][0]
        if choice.get("finish_reason") is not None: self.finish_reason = choice["finish_reason"]
        delta = choice.get("delta", {})
        if text := delta.get("content"): self.text_chunks.append(text)
        for tc in delta.get("tool_calls") or []:
            slot = self._calls.setdefault(int(tc["index"]), _PartialToolCall())
            if tc.get("id"): slot.id = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"): slot.name += fn["name"]
            if fn.get("arguments"): slot.arguments_chunks.append(fn["arguments"])
        return delta.get("content")

    def finalize(self) -> dict[str, Any]:
        if self.finish_reason == "length":
            raise ValueError("LLM output truncated (finish_reason=length); tool JSON incomplete.")
        calls = [{"id": s.id, "name": s.name, "raw_arguments": "".join(s.arguments_chunks)} for _, s in sorted(self._calls.items())]
        return {"text": "".join(self.text_chunks), "tool_calls": calls, "finish_reason": self.finish_reason}

class LogQueryArgs(BaseModel):
    service: Literal["auth", "billing", "gateway"]
    start_ts: int = Field(ge=0); end_ts: int = Field(ge=0); limit: int = Field(default=50, ge=1, le=500)

    @model_validator(mode="after")
    def check_time_range(self) -> "LogQueryArgs":
        if self.end_ts <= self.start_ts: raise ValueError("end_ts must be strictly greater than start_ts")
        return self

@dataclass(frozen=True)
class RegisteredTool:
    name: str; schema: type[BaseModel]; handler: Callable[[BaseModel], Awaitable[str]]; timeout_s: float = 1.0


async def dispatch_tool_calls_parallel(
    raw_calls: list[dict[str, Any]], registry: dict[str, RegisteredTool], max_concurrency: int = 4
) -> list[dict[str, Any]]:
    """Executes tool calls concurrently while guaranteeing 1:1 tool_call_id responses."""
    sem = asyncio.Semaphore(max_concurrency)
    results: list[dict[str, Any] | None] = [None] * len(raw_calls)

    async def _run_one(pos: int, call: dict[str, Any]) -> None:
        cid, name, raw_args = call["id"], call["name"], call["raw_arguments"]
        spec = registry.get(name)
        if spec is None:
            results[pos] = {"role": "tool", "tool_call_id": cid, "content": json.dumps({"error": "UNKNOWN_TOOL"})}
            return
        try:
            validated = spec.schema.model_validate(json.loads(raw_args))
        except json.JSONDecodeError as exc:
            err = {"error": "JSON_PARSE_ERROR", "detail": str(exc)}
            results[pos] = {"role": "tool", "tool_call_id": cid, "content": json.dumps(err)}
            return
        except ValidationError as exc:
            # Pydantic v2 ctx may contain raw ValueError objects; extract clean JSON-safe fields
            clean_errs = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
            results[pos] = {"role": "tool", "tool_call_id": cid, "content": json.dumps({"error": "SCHEMA_VALIDATION_ERROR", "errors": clean_errs})}
            return
        async with sem:
            try:
                async with asyncio.timeout(spec.timeout_s):
                    output = await spec.handler(validated)
            except TimeoutError:
                output = json.dumps({"error": "TOOL_TIMEOUT", "timeout_s": spec.timeout_s})
            except Exception as exc:
                output = json.dumps({"error": "TOOL_RUNTIME_ERROR", "detail": str(exc)})
        results[pos] = {"role": "tool", "tool_call_id": cid, "content": output}

    async with asyncio.TaskGroup() as tg:
        for idx, c in enumerate(raw_calls):
            tg.create_task(_run_one(idx, c))
    return [r for r in results if r is not None]


async def _demo() -> None:
    sse_frames = [
        'data: {"choices":[{"delta":{"content":"Checking logs..."},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"query_logs","arguments":"{\\"service\\":\\"auth\\","}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"query_logs","arguments":"{\\"service\\":\\"billing\\",\\"start_ts\\":200,\\"end_ts\\":100}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"start_ts\\":100,\\"end_ts\\":200}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":2,"id":"c3","function":{"name":"query_logs","arguments":"{\\"service\\":\\"gateway\\",\\"start_ts\\":100,\\"end_ts\\":200}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
        "data: [DONE]",
    ]
    asm = SSEToolCallAssembler()
    for line in sse_frames: asm.feed_sse_line(line)
    async def fake_query(args: LogQueryArgs) -> str:
        await asyncio.sleep(0.5 if args.service == "gateway" else 0.02)
        return json.dumps({"service": args.service, "rows": 12})

    reg = {"query_logs": RegisteredTool("query_logs", LogQueryArgs, fake_query, timeout_s=0.15)}
    for msg in await dispatch_tool_calls_parallel(asm.finalize()["tool_calls"], reg): print(msg)

if __name__ == "__main__": asyncio.run(_demo())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

工具调用与结构化输出的全部复杂度，源于<strong>连续概率空间（LLM 采样）</strong>与<strong>离散强类型契约（程序函数调用）</strong>之间的鸿沟。将 **OpenAI / Anthropic 原生线协议**、**`pydantic/pydantic-ai`（及 `instructor` 应用层重试闭环）**、以及 **`mlc-ai/xgrammar` 与 `dottxt-ai/outlines`（推理引擎层受限解码）** 放到同一条「端到端契约保障管线」中审视，就能看清两类看似割裂的技术栈其实是**跨层协同的上下游**：

```text
[推理引擎层: XGrammar / Outlines]   ──(Token 级 Logit 掩码: 100% CFG/JSON 语法合法)──▶
[传输协议层: OpenAI / Anthropic SSE] ──(index 槽位分片重组 + finish_reason 哨兵 + tool_call_id 1:1)──▶
[应用语义层: Pydantic / ModelRetry]  ──(跨字段业务校验 + 精简 ValidationError 回灌自愈)──▶
[并发执行层: TaskGroup + Semaphore]  ──(异常隔离不连坐 + 严格 1:1 回执)
```

| 对比维度 | 传输线协议（OpenAI / Anthropic SSE） | 应用层校验自愈（`pydantic-ai` / `instructor`） | 引擎层受限解码（`mlc-ai/xgrammar` / `dottxt-ai/outlines`） |
| :--- | :--- | :--- | :--- |
| **介入位置** | HTTP/SSE 字节流解帧与多轮消息历史拼装 | 模型生成完整 JSON 后的客户端反序列化边界 | 推理服务端每一步 Decode 采样前的 Logits 向量（$|\mathcal{V}|$ 维） |
| **解决哪类错误** | 分片交错撕裂、`max_tokens` 截断误执行、孤悬 `tool_call_id` HTTP 400 | 语义越界（如 `end_ts <= start_ts`）、业务存在性检查、旧模型缺字段 | 语法非法 JSON、枚举外值、类型错位、多余字段（`additionalProperties: false`） |
| **确定性保证** | 协议不变量由客户端代码 100% 强保证 | 概率收敛（通常 1–2 次重试），失败成本 = 整轮额外 Prefill+Decode | **100% 数学保证**合法文法子集（将非法 Token logit 置 $-\infty$） |
| **延迟与开销特征** | 零额外网络 RTT，仅微秒级字符串缓冲拼接 | 命中失败时延迟翻倍、产生二次计费与上下文膨胀 | 首次编译文法有毫秒级编译开销，单步掩码可做到 $< 0.1\text{ ms}$ 甚至与 GPU 异步重叠 |

**三条跨来源定量与架构洞见**：
1. **不要用重试去补语法漏洞，也不要指望文法引擎解决业务逻辑**：在自部署推理集群（vLLM / SGLang）开启 XGrammar 或云端开启 `strict: true` 后，语法解析失败率直接归零；但诸如“SQL 表名是否存在”“结束时间晚于开始时间”“分页偏移是否越界”这类**上下文敏感（Context-Sensitive）业务语义**无法用正则或 CFG 表达，仍必须依赖应用层的 Pydantic 校验与 `ModelRetry` 回灌。
2. **协议健壮性决定并发上限**：OpenAI 与 Anthropic 的流式工具调用均围绕**整数槽位 `index` 多路复用**与<strong>`tool_call_id` 严格 1:1 回执</strong>构建。只要客户端同时守住「按 `index` 聚合」「检查 `finish_reason != "length"`」「单个工具崩溃绝不丢弃回执」三条不变量，上层状态机就能零故障切换任意兼容后端。
3. **工具 Schema 本身是 Prompt 压缩问题**：Schema 每增加一层不必要嵌套或冗余描述，不仅在每轮 Prefill 重复计费，还会显著放大推理端编译 FSM/PDA 状态表的体积与首次冷启动延迟。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① OpenAI & Anthropic Wire Protocol：SSE 分片重组与协议不变量对照

脱离官方 SDK 看底层 HTTP 帧（底层原理衔接 [network-sse-rpc](/notes/00-foundations/network-sse-rpc/)），两家协议在状态机结构上高度同构但字段命名与生命周期粒度不同：

- **OpenAI Chat Completions SSE**：所有增量塞在 `choices[0].delta.tool_calls[]` 数组中；**仅每个 `index` 的首帧携带 `id` 和 `function.name`**，后续帧仅携带 `index` 与 `function.arguments` 字符串碎片。隐蔽陷阱有二：① 开启 `stream_options.include_usage=true` 时，尾帧 `choices` 为空数组 `[]`，解析器若直接索引 `choices[0]` 会瞬间崩溃；② 某些兼容网关（如部分本地推理包装层）会把 `function.name` 也拆成多帧，因此累加 `slot.name += fn["name"]` 比直接赋值更稳健。
- **Anthropic Messages SSE**：采用显式事件类型（`event: content_block_start / content_block_delta / content_block_stop / message_delta`）。`content_block_start` 就一次性确定块索引 `index`、类型 `tool_use`、`id` 与 `name`，随后所有 `input_json_delta` 仅携带 `partial_json`，最终由 `message_delta` 给出 `stop_reason: "tool_use"` 或 `"max_tokens"`。其消息配对要求更严格：下一条 `role: "user"` 消息的 `content` 数组**开头**必须包含与前一条 `assistant` 中每个 `tool_use.id` 一一对应的 `tool_result` 块。

#### ② `pydantic/pydantic-ai`：`ModelRetry` 统一自愈机制拆解

在 **`pydantic_ai/tools.py`**、**`pydantic_ai/exceptions.py`** 与 **`pydantic_ai/_agent_graph.py`** 中，`pydantic-ai` 将「Schema 校验失败」与「业务工具主动纠偏」统一成了同一个极简机制：

- **统一重试异常 `ModelRetry(message: str)`**：不仅框架在 `pydantic.TypeAdapter.validate_json()` 抛出 `ValidationError` 时会自动捕获并提取精简字段错误，**任何工具函数内部在发现业务语义错误（如“查无此订单号，请核对格式”）时也可直接 `raise ModelRetry(...)`**。
- **精细计数与限次熔断**：在 `CallToolsNode` 中，每个工具（以及最终结构化输出校验）都维护独立的 `retries` 计数器并与 `max_retries` 比对：未超限时构造 `RetryPromptPart(content=..., tool_name=..., tool_call_id=...)` 保持 1:1 `tool_call_id` 协议合法并回流 `ModelRequestNode`；一旦超过重试上限则抛出 `UnexpectedModelBehavior` 硬中止，彻底杜绝因某个顽固参数错配引起的无限计费循环。
- **与 `jxnl/instructor` 的工程取舍对比**：`instructor`（`instructor/core/retry.py`）通过 monkey-patch / 包装单次 API 调用实现轻量“单步结构化抽取 + 重试”，适合确定性信息抽取流水线；而 `pydantic-ai` 将重试提升为整个 Agent 状态图的一等消息节点（`RetryPromptPart`），天然兼容多工具并行调用中「工具 A 成功、工具 B 需重试」的部分成功场景。

#### ③ `mlc-ai/xgrammar` 与 `dottxt-ai/outlines`：引擎层文法掩码机制预览

两款标杆开源库代表了推理引擎侧受限解码的两代技术路径（深度算子与集成压测详见阶段 5 [constrained-decoding](/notes/05-capstone-and-internship/constrained-decoding/)）：

- **`dottxt-ai/outlines`（FSM 正则/JSON 索引先驱 + Rust 核心 `outlines-core`）**：将 JSON Schema 递归展平编译为正则表达式，再转为确定性有限状态机（DFA/FSM），离线预计算每个 FSM 状态 $q$ 对应的合法 Token 集合 $M(q) \subseteq \mathcal{V}$。在线解码时仅需 $O(1)$ 查表即可拿到 Bitmask，但在面对**深度递归文法或任意嵌套 JSON Schema** 时，正则/FSM 表达力受限且状态数可能指数膨胀。
- **`mlc-ai/xgrammar`（字节级 PDA + 上下文无关/相关词表切分）**：使用<strong>字节级下推自动机（Byte-level Pushdown Automaton, PDA）</strong>直接支持完整上下文无关文法（CFG，覆盖任意嵌套 JSON Schema 与编程语言文法）。其核心系统创新在于发现：对任意 PDA 状态，词表中 **99% 以上的 Token 是否合法仅取决于当前局部规则，而与完整调用栈无关（Context-Independent Tokens）**。XGrammar 将词表拆分为两部分——占 99%+ 的上下文无关 Token 掩码在编译期预计算并压入紧凑的 **Adaptive Token Mask Cache**，在线解码时仅对剩余 $< 1\%$ 的上下文相关 Token 动态模拟栈展开，且将 CPU 掩码计算与 GPU 前向传播流水线重叠，最终在 128K 词表上实现每步 $< 40\;\mu\text{s}$ 级的极低开销，已成为 vLLM、SGLang、TensorRT-LLM 的默认结构化后端。

### 4.3 工程规范、经典基准与跨阶段衔接

- **协议与 Schema 互操作规范**：
  - **JSON Schema Draft 2020-12 严苛子集（OpenAI `strict: true` 约束清单）**：开启服务端 Structured Outputs 时，所有对象节点必须声明 `"additionalProperties": false`，且 `properties` 中**每个字段都必须出现在 `required` 数组里**（可选字段改用 `"type": ["string", "null"]` 表达）；不支持动态 `patternProperties` 或无限递归 `$ref`。写跨后端工具注册表时，建议在注册期做一次静态 Schema Linter 校验，避免上线切换 Provider 时突发 HTTP 400。
  - **结构化输出评测基准（JSONSchemaBench / BFCL）**：业界常用 **Berkeley Function Calling Leaderboard（BFCL）** 评测并行调用、多轮调用、不可调用拒答（Irrelevance Detection）与 AST 级参数准确率；用 **JSONSchemaBench** 衡量引擎级受限解码在复杂真实世界 Schema 上的编译耗时与合规率。你在 Lab 2 中构造的“嵌套对象 + 跨字段校验 + 3 路并行部分超时”测试集，正是 BFCL 并行与错误恢复维度的本地微缩版。
- **跨阶段知识桥梁**：
  - **向前回溯底层传输**：本节的 SSE 分块解析、半包处理与客户端断连取消传播，直接建立在阶段 0 [network-sse-rpc](/notes/00-foundations/network-sse-rpc/) 的流式字节帧与背压基础之上。
  - **向右接入标准工具生态**：掌握单个 LLM API 的 Tool Calling 后，下一步在 [mcp-protocol](/notes/01-agent-infra-basics/mcp-protocol/) 中把硬编码的本地工具注册表升级为跨进程 JSON-RPC 2.0 标准发现协议，并注意 MCP 返回的 `inputSchema` 同样要遵循本节的 Schema 精简与严格校验规则。
  - **向深打通推理引擎层**：在阶段 5 [constrained-decoding](/notes/05-capstone-and-internship/constrained-decoding/) 中，你将亲手实现极简 JSON Schema FSM `LogitsProcessor`，并在单卡 vLLM / SGLang 上量化实测开启 XGrammar 前后的 TTFT/TPOT 吞吐开销与 Jump-Forward 加速收益。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 协议规范 | OpenAI & Anthropic Tool Use / Structured Outputs Docs | SSE `delta.tool_calls[index]` 与 `input_json_delta` 增量分片、`finish_reason="length"` 截断检查、`tool_call_id` 1:1 配对不变量、`strict: true` Schema 子集 | [platform.openai.com/docs/guides/structured-outputs](https://platform.openai.com/docs/guides/structured-outputs) / [docs.anthropic.com](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/overview) |
| 标杆源码 | `pydantic/pydantic-ai` | `pydantic_ai/tools.py`、`exceptions.py` 与 `_agent_graph.py` 中 `ModelRetry` / `RetryPromptPart` 统一自愈重试与独立重试上限控制 | [github.com/pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) |
| 标杆源码 | `mlc-ai/xgrammar` | 字节级 PDA 支持通用 CFG、99%+ 上下文无关 Token 预计算掩码缓存（Adaptive Mask Cache）与 CPU-GPU 异步重叠思路 | [github.com/mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) |
| 标杆源码 | `dottxt-ai/outlines` | 正则/JSON Schema 到 FSM 编译、`outlines-core` Rust 状态-词表索引与 FSM vs CFG 表达力边界 | [github.com/dottxt-ai/outlines](https://github.com/dottxt-ai/outlines) |
| 标杆源码 | `jxnl/instructor` | `instructor/core/retry.py` 单步结构化校验失败重写为最小修正消息的经典模式与和 `pydantic-ai` 适用边界对比 | [github.com/jxnl/instructor](https://github.com/jxnl/instructor) |

## 5. 知识掌握清单
- [ ] 看懂 OpenAI Chat Completions / Responses API 与 Anthropic Messages API 的原始 Tool Calling 报文与 SSE delta 格式
- [ ] 能不借助官方 SDK，用 `httpx.AsyncClient.stream()` 手写多路并发 `tool_calls` 增量拼接器并正确处理 `finish_reason="length"` 截断
- [ ] 掌握基于 `asyncio.TaskGroup` + `Semaphore` 的并行工具派发，并保证所有分支在任何失败下都维持 `tool_call_id` 1:1 回执不变量
- [ ] 掌握 JSON Schema 工程规范（`enum`/`Literal`、数值上下界、`additionalProperties: false`、扁平化字段）以压低参数幻觉率
- [ ] 能清晰对比三层结构化输出阶梯（Pydantic 重试 / Provider Strict Mode / 推理层 Constrained Decoding）的延迟、成本与合规边界
- [ ] 能将「JSON 解析截断」「Pydantic 契约校验失败」「工具运行时异常」分离为三条不同处理路径
- [ ] 能实现限制最大重试次数的 Pydantic `ValidationError` 自愈回灌闭环，避免校验失败导致无限循环

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node structured-tool-call` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：原生 HTTP + SSE 流式增量拼接器
1. 在 `./labs/raw_sse_client.py` 中直接用 `httpx.AsyncClient.stream("POST", ...)` 调用本地 vLLM/Ollama 或云端 OpenAI 兼容接口（严禁使用 `openai` Python SDK）。
2. 构造一个鼓励模型同时调用 2 个工具（如查两个城市天气或读两个文件）的 Prompt，实时在终端流式打印 `delta.content` 文本的同时，在后台通过 `SSEToolCallAssembler` 还原全部并行 `tool_calls`。
3. **预期验证**：打印收到的原始 SSE 帧数量、每个 `tool_call` 被拆分的 chunk 数量，并断言拼接后的 JSON 全部通过 `json.loads()`。
4. **常见踩坑**：不同兼容服务商有时会在最后一个 usage chunk 中返回空的 `choices: []`，解析前必须判断 `if not chunk.get("choices"): continue`。

### Lab 2：复杂嵌套 Schema 自愈重试 + 3 路并行部分超时协议测试
1. 在 `./labs/test_structured_dispatch.py` 中定义一个含嵌套子对象与跨字段校验器（如时间区间合法性、枚举值、列表非空）的 Pydantic v2 工具 Schema。
2. **场景 A（校验自愈）**：构造一个 Mock/真实 LLM 会话，第 1 轮故意输出缺必填字段且类型错误的 JSON，验证你的框架将精简后的 `ValidationError` 回灌给模型，并在 ≤ 2 次重试内产出合法参数成功执行。
3. **场景 B（并行部分超时回填）**：同时派发 3 个并行工具调用，其中第 2 个故意超时，第 3 个故意校验失败。断言返回结果列表长度严格等于 3，顺序与 `tool_call_id` 完整覆盖，且将其拼回消息历史后能被真实 LLM 接口（或严格协议校验器）无 HTTP 400 接收。
4. **常见踩坑**：不要把完整 Pydantic traceback 或原始 `exc.errors()`（其 `ctx` 含不可 JSON 序列化的 `ValueError` 对象）直接灌回模型；提取精简后的 `{loc, msg, type}` 字段列表既防序列化崩溃又省 Token。

## 7. 过关自检题（含折叠参考要点）

1. **流式 SSE 模式下，一个 `tool_call` 的 `arguments` 可能被切成十几个 chunk 到达，且多个并行调用交错发送，增量拼接器如何精准区分它们？**

<details>
<summary>参考思路与关键要点</summary>

- 在 OpenAI 协议中，不能按 `id` 做聚合键，因为只有该工具调用的首个 chunk 携带 `id` 和 `function.name`，后续参数碎片仅携带整型 `index`（`0, 1, 2...`）。拼接器必须以 `index` 为主键维护槽位字典，首帧写入 `id`/`name`，后续帧按 `index` 不断向 `arguments_chunks` 追加字符串，流结束后按 `index` 排序再统一 `"".join()` 并 `json.loads()`。
- 在 Anthropic 协议中，同样以 `content_block_start` 给出的 `index` 为主键，持续拼接对应 `index` 的 `input_json_delta.partial_json`，在 `content_block_stop` 时封口。

</details>

2. **为什么并行调用 3 个工具时，哪怕第 2 个工具超时或参数非法，也必须向消息历史补齐对应 `tool_call_id` 的错误消息，而不能直接丢弃？**

<details>
<summary>参考思路与关键要点</summary>

- **服务端协议强校验**：OpenAI 与 Anthropic 的多轮工具协议都要求 `assistant` 消息中的每一个 `tool_call_id`（或 `tool_use.id`）必须在紧邻的后续回合里获得对应的 `tool`（或 `tool_result`）响应，否则 API 直接返回 HTTP 400 Bad Request，导致会话无法继续。
- **语义完整性**：模型发出了 3 个意图，如果静默丢弃其中 1 个，即便协议不报错，模型也无法区分该工具是「尚未执行」还是「执行失败」，从而极易重复发起调用或基于残缺信息产生幻觉。

</details>

3. **应用层「Pydantic 校验失败回灌重试」与推理引擎层「Constrained Decoding（如 XGrammar）」在延迟、成本与合规性上有什么根本差异？两者是替代关系吗？**

<details>
<summary>参考思路与关键要点</summary>

- **合规性**：应用层重试是概率收敛，无法保证 100% 不失败；Constrained Decoding 在每个 Decode 步把不符合 JSON Schema / CFG 语法的 Token logit 置为 $-\infty$，可提供 100% 语法与结构合规。
- **延迟与成本**：应用层一旦触发重试就需要再跑一次完整的 Prefill + Decode，延迟翻倍且额外计费；Constrained Decoding 在单次生成内完成，现代优化引擎（如 XGrammar）将掩码开销压到毫秒级，几乎不增加端到端延迟。
- **互补而非完全替代**：语法受限解码只能保证上下文无关文法或正则级约束，无法表达复杂业务逻辑（如「`end_ts > start_ts`」「引用的文件路径必须在仓库内存在」）。生产最佳实践是 **Constrained Decoding 保格式 + Pydantic 校验保业务语义**。

</details>

4. **为什么流式工具调用结束后必须检查 `finish_reason == "length"`，而不能只靠 `try: json.loads()` 捕获异常？**

<details>
<summary>参考思路与关键要点</summary>

- `json.loads()` 失败只告诉你「字符串不是合法 JSON」，却无法区分是「模型输出语法错误」还是「触发 `max_tokens` 被硬截断」。
- 如果是因为 `max_tokens` 截断导致半截 JSON，盲目按语法错误让模型重试（不调大 `max_tokens` 或不拆小参数），模型下一轮还是会在同一位置截断。显式检查 `finish_reason` 才能采取正确恢复动作（例如增大输出上限或提示模型分批写文件）。

</details>

5. **使用 `asyncio.TaskGroup` 并行执行多个工具时，如果不小心让其中一个工具抛出未捕获异常，会发生什么？正确的写法是什么？**

<details>
<summary>参考思路与关键要点</summary>

- `asyncio.TaskGroup` 遵循结构化并发的「Fail-Fast」语义：只要组内任意一个 Task 抛出未捕获的非取消异常，TaskGroup 会立刻取消组内所有其他正在执行的兄弟 Task，并在退出 `async with` 时抛出 `ExceptionGroup`。
- 在并行 Tool Calling 中，一个非致命工具报错或超时**不应**连坐取消其他正常的工具调用（特别是已发生外部 I/O 的工具）。正确做法是在每个子协程 `_run_one` 内部捕获 `TimeoutError` 和 `Exception`（严禁捕获 `CancelledError`），统一包装成带 `tool_call_id` 的结构化错误结果写入结果槽位。

</details>
