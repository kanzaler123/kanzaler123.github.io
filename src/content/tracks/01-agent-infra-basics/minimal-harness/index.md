---
id: minimal-harness
title: 最小 Harness 整合
titleEn: Minimal Agent Harness
stage: 记忆整合层
stageEn: Memory & Harness
stageOrder: 3
order: 2
prereqs: [hybrid-memory, mcp-protocol, tool-gateway]
crossPrereqs: []
status: todo
deliverable: 整合状态机、MCP 网关、Context 编译器与记忆库，跑通完整多轮任务端到端冒烟测试
---

# 最小 Harness 整合

> **核心定位**：这是阶段 1 的收官验收节点——把前面拆开深挖的 6 块积木（显式 FSM、流式工具解析、上下文编译器、MCP 协议、工具网关、混合记忆库）装配成一套属于你自己的 **Minimal Agent Harness（nano-Claude Code 级内核）**。整合的目的不是写一堆胶水代码，而是用真实的端到端多轮任务检验**模块边界是否清爽、依赖是否可替换、瓶颈是否可观测**，并为阶段 2 的持久化断点续跑、安全沙箱与 OTel 链路追踪打下整洁地基。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把前 6 节拆开造好的发动机、方向盘、油表和刹车，通过干净的接口插槽拼成一辆“想换引擎只换插座、踩油门全程有仪表盘记录”的最小整车（Minimal Harness）。
- **生活类比**：装一台台式机时，主板、CPU、显卡、电源各走标准插槽（Protocol 接口），而不是把电线焊死成一团浆糊。哪天你想把云端大模型换成单卡本地 vLLM，只需换插一块“模型卡”，状态机、预算表和工具安全门禁一行代码不用动！
- **极简可跑玩具（17 行体验“可替换组件 + 预算表 + 事件流整车装配”）**：

```python
tools = {"read_cfg": lambda a: f"{a['f']}:kv_block=16"}
events, tokens, max_tokens = [], 0, 500
def fake_llm(step: int, msgs: list[str]) -> tuple[str, dict | None, int]:
    return ("read_cfg", {"f": "vllm.yaml"}, 200) if step == 1 else ("done", {"ans": msgs[-1]}, 180)

msgs = ["审计 vllm 配置"]
for step in range(1, 6):
    action, arg, cost = fake_llm(step, msgs)
    tokens += cost
    events.append((step, action, tokens))
    if tokens > max_tokens:
        print("FAILED: budget_exceeded"); break
    if action == "done":
        print("COMPLETED:", arg["ans"], "| events:", events); break
    msgs.append(tools[action](arg))
```

- **进入本节前记住这 3 个词**：
  1. **依赖反转（Ports & Adapters）**：核心循环只认抽象接口不写死具体 SDK，零网络 Mock 就能毫秒级测全链路。
  2. **预算守卫（BudgetGuard）**：把最大步数、总 Token、总美元费用统一收口，超任意一项立刻熔断停机。
  3. **统一事件流与资源栈**：所有状态迁移通过回调事件对外广播，所有外部连接用 `AsyncExitStack` 后进先出零泄漏回收。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

单独写好 6 个脚本很容易，但一拼成完整系统，缺乏架构边界的设计立刻就会演变成难以维护的“泥球（Big Ball of Mud）”：

1. **上帝对象（God Class）失控耦合**：把 `httpx` 流式解析、`sqlite3` 查询、文件路径权限检查、`print()` 终端着色和 `while` 循环全揉进一个 800 行的 `Agent` 类里。结果换个本地 vLLM 后端要改 15 处，单测状态机必须联网调真实 API。
2. **工具源分裂造成安全旁路**：本地 Python 工具走一套派发逻辑，MCP Server 工具另走一套，结果 `ToolGateway` 的审批门禁、密钥脱敏和熔断保护只在本地工具生效，MCP 工具成了后门。
3. **资源生命周期泄漏**：一个 Harness 同时持有 `httpx.AsyncClient` 连接池、多个 `stdio` MCP 子进程和 SQLite 连接。任务中途报错或 `Ctrl+C` 时，如果不用统一异步生命周期栈管理，就会留下大量 `Unclosed client session` 警告与僵尸子进程。
4. **端到端延迟黑盒**：一个 6 步任务跑了 42 秒，却根本不知道是「LLM 首字等待（Prefill）」「长输出 Decode」「MCP 工具 I/O」还是「Prefix Cache 击穿」吃掉了时间，进入阶段 2/3 时无从优化。

一套边界清爽的分层 Minimal Harness 架构应当呈现严格的**单向依赖与协议反转**：

```mermaid
flowchart TD
    Entry["CLI / HTTP API Entry (Event Consumer)"] --> Runtime["AgentRuntime (Explicit FSM Core)"]
    Runtime --> LLM["LLMBackend Protocol (vLLM / Ollama / Cloud SSE)"]
    Runtime --> Compiler["ContextCompiler (Budget + Prefix Stability)"]
    Runtime --> Gateway["ToolGateway (Risk / HITL / Breaker / Redact)"]
    Runtime --> Sink["EventSink (Console Renderer + JSONL Trace)"]
    Compiler --> Memory["HybridMemoryStore (SQLite FTS5 + Dense + RRF)"]
    Compiler --> Artifacts["ArtifactExternalizer (.artifacts/ Spill)"]
    Gateway --> LocalTools["Local Workspace Tools (read / slice / patch)"]
    Gateway --> MCP["MCP Client Pool (stdio / Streamable HTTP)"]
```

## 2. 核心原理深挖

### 2.1 边界纪律与依赖反转（Ports & Adapters）

判断你的 Harness 是否达到工程级，最直接的标准是<strong>“核心状态机对外部基础设施零直接 `import`”</strong>。通过 Python `typing.Protocol` 定义 4 个极薄边界契约：

| 模块 | 单一职责（应该做什么） | 严禁越界（绝对不能做什么） | 抽象接口（Port） |
| :--- | :--- | :--- | :--- |
| **`AgentRuntime`（FSM）** | 状态迁移、步数/预算/死循环护栏、产出事件流 | 严禁 `import httpx/sqlite3/openai`、严禁 `print()`、严禁直接读写业务文件 | 依赖注入 `LLMBackend`, `ContextCompiler`, `ToolGateway` |
| **`LLMBackend`** | HTTP/SSE 原始帧收发、流式 `tool_calls` 增量拼接、提取 usage 与 TTFT | 严禁保存多轮会话状态、严禁执行工具逻辑 | `async def stream_turn(messages, tools) -> TurnStream` |
| **`ContextCompiler`** | 纯函数投影事件流、维护预算与 Prefix 稳定、接入记忆与外置句柄 | 严禁修改原始 `Event Store`、严禁发起网络工具调用 | `def compile(events, query) -> CompileResult` |
| **`ToolGateway`** | 统一收口本地与 MCP 工具，执行 Schema/路径/HITL/限流/熔断/脱敏 | 严禁耦合具体模型格式、严禁吞掉 `CancelledError` | `async def execute(call, actor) -> ToolResult` |

### 2.2 统一命名空间与一键切换模型后端

- **本地单卡 ↔ 云端 API 零代码切换**：因为 vLLM、SGLang、Ollama 与主流云端 API 均提供 OpenAI 兼容的 `/v1/chat/completions` 流式协议，只需将 `base_url`、`api_key`、`model`、`context_window` 收拢为 `ModelProfile` 配置对象，一套 `OpenAICompatBackend` 就能通过命令行参数 `--profile local-vllm` / `--profile cloud` 一键热切换，核心代码 **0 行改动**。
- **本地工具与 MCP 工具统一入网**：Harness 启动初始化阶段，依次连接配置中的所有 MCP Server，调用 `tools/list` 拿到远端工具元数据，自动加上命名空间前缀（例如 `mcp__git__status`）并配以默认风险等级策略，**全部统一注册进同一个 `ToolGateway`**。对 FSM 和模型而言，本地工具与远程 MCP 工具完全透明且享受同等安全护栏。

### 2.3 统一事件流与端到端延迟解剖

在 Harness 中，把每一轮的执行拆解为可精确计时的原子指标写入 `EventSink`（同时支持终端精简渲染与 `.traces/<run_id>.jsonl` 落盘）：

$$
T_{\text{total}} = \sum_{s=1}^{N} \left( T_{\text{compile}, s} + \underbrace{T_{\text{TTFT}, s} + T_{\text{decode}, s}}_{T_{\text{LLM}, s}} + T_{\text{tool}, s} \right)
$$

跑完 5 个端到端多轮任务后，从 JSONL 轨迹中统计四项核心基线数据：
1. **LLM 等待占比 vs 工具执行占比**：定位任务是推理受限（Compute/Memory-bound）还是工具 I/O 受限；
2. **相邻轮次 TTFT 随步数变化曲线** 与 **Prefix 复用率 $\rho_s$**：直接验证你在 `context-compiler` 中做的静态前缀设计在本地 vLLM/SGLang 上是否真的换来了首字加速；
3. **Token 消耗分布**：System/Tools 固定开销 vs 工具返回占比 vs 压缩触发次数；
4. **网关拦截与重试统计**：Schema 校验自愈次数、大输出外置次数、审批拦截与熔断触发次数。

### 2.4 资源生命周期栈（`AsyncExitStack`）与分层测试金字塔

一个真实的 Harness 同时持有异步 HTTP 连接池、多个 MCP 子进程与 SQLite 连接。使用标准库 `contextlib.AsyncExitStack` 统一托管所有资源，能保证无论正常结束、抛出异常还是收到 `SIGINT`，所有资源严格按 **LIFO（后进先出）** 顺序安全释放：
- **底层单测（毫秒级、零网络）**：向 `MinimalAgentHarness` 注入 `ScriptedMockLLM`（预置多轮返回序列），确定性验证完整编排链路、审批拒绝回灌、大输出外置与取消清理；
- **端到端冒烟测试（真实模型 + 真实本地工作区）**：连接本地单卡 vLLM/Ollama 或云端 API，跑通跨文件阅读、记忆检索、补丁生成与人工确认写入的完整闭环。

## 3. 工程实战与最小可运行代码

下面是一份可直接运行的 `MinimalAgentHarness` 装配骨架，演示基于 `Protocol` 的干净依赖反转、`AsyncExitStack` 统一资源托管、本地 + MCP 工具统一收口到网关，以及结构化性能剖面统计：

```python
from __future__ import annotations

import asyncio, json, time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol


# 1. Clean Boundary Protocols (Ports) — Zero concrete infra imports in FSM core
@dataclass(frozen=True)
class ToolCallSpec:
    id: str; name: str; arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMTurnResult:
    text: str; tool_calls: list[ToolCallSpec]
    prompt_tokens: int; completion_tokens: int; ttft_ms: float; total_ms: float


class LLMBackend(Protocol):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMTurnResult: ...


class ContextCompilerPort(Protocol):
    def compile(self, events: list[dict[str, Any]], rag_query: str) -> tuple[list[dict[str, Any]], int, float]: ...


class ToolGatewayPort(Protocol):
    def list_tool_schemas(self) -> list[dict[str, Any]]: ...
    async def execute(self, call: ToolCallSpec) -> tuple[str, float]: ...


@dataclass(frozen=True)
class ModelProfile:
    name: str; base_url: str; model: str; max_window_tokens: int = 32_768


@dataclass
class RunMetrics:
    steps: int = 0; llm_ttft_ms: float = 0.0; llm_total_ms: float = 0.0; tool_total_ms: float = 0.0
    prompt_tokens: int = 0; completion_tokens: int = 0
    prefix_reuse_samples: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        avg_reuse = sum(self.prefix_reuse_samples) / len(self.prefix_reuse_samples) if self.prefix_reuse_samples else 0.0
        return {
            "steps": self.steps, "llm_total_ms": round(self.llm_total_ms, 1),
            "llm_ttft_ms": round(self.llm_ttft_ms, 1), "tool_total_ms": round(self.tool_total_ms, 1),
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "avg_prefix_reuse": round(avg_reuse, 4),
        }


# 2. Minimal Agent Harness Assembly with AsyncExitStack Resource Management
class MinimalAgentHarness:
    def __init__(
        self, llm: LLMBackend, compiler: ContextCompilerPort, gateway: ToolGatewayPort,
        max_steps: int = 10, trace_path: Path | None = None,
    ) -> None:
        self.llm, self.compiler, self.gateway = llm, compiler, gateway
        self.max_steps, self.trace_path, self._stack = max_steps, trace_path, AsyncExitStack()

    async def __aenter__(self) -> "MinimalAgentHarness":
        # Register httpx.AsyncClient, MCP StdioMCPClient, and SQLite stores on self._stack
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._stack.aclose()

    def _emit_trace(self, rec: dict[str, Any]) -> None:
        if self.trace_path:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def run(self, user_goal: str) -> tuple[str, RunMetrics]:
        events: list[dict[str, Any]] = [{"role": "user", "content": user_goal}]
        metrics, tools = RunMetrics(), self.gateway.list_tool_schemas()
        for step in range(1, self.max_steps + 1):
            metrics.steps = step
            messages, tok_count, reuse = self.compiler.compile(events, rag_query=user_goal)
            if step > 1: metrics.prefix_reuse_samples.append(reuse)
            turn = await self.llm.complete(messages, tools)
            metrics.llm_ttft_ms += turn.ttft_ms; metrics.llm_total_ms += turn.total_ms
            metrics.prompt_tokens += turn.prompt_tokens; metrics.completion_tokens += turn.completion_tokens
            self._emit_trace({"step": step, "tokens": tok_count, "prefix_reuse": reuse, "ttft_ms": turn.ttft_ms})
            if not turn.tool_calls:
                events.append({"role": "assistant", "content": turn.text})
                return turn.text, metrics
            events.append({"role": "assistant", "content": turn.text, "tool_calls": [
                {"id": c.id, "name": c.name, "arguments": c.arguments} for c in turn.tool_calls
            ]})
            results = await asyncio.gather(*(self.gateway.execute(c) for c in turn.tool_calls))
            for call, (obs, ms) in zip(turn.tool_calls, results):
                metrics.tool_total_ms += ms
                events.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": obs})
        return "[ABORTED]: max_steps reached.", metrics


# 3. Deterministic Smoke Test Wiring (Zero Network, Millisecond Verification)
class _StubCompiler:
    def compile(self, events: list[dict[str, Any]], rag_query: str) -> tuple[list[dict[str, Any]], int, float]:
        return list(events), sum(len(json.dumps(e)) // 4 for e in events), 0.88


class _StubGateway:
    def __init__(self) -> None:
        self._fn: dict[str, Callable[[dict[str, Any]], Awaitable[str]]] = {
            "local__read_file": self._read, "mcp__memory__search": self._search,
        }

    def list_tool_schemas(self) -> list[dict[str, Any]]:
        return [{"name": n} for n in sorted(self._fn)]

    async def _read(self, args: dict[str, Any]) -> str:
        await asyncio.sleep(0.02); return f"{args['path']}: kv_block_size = 16"

    async def _search(self, args: dict[str, Any]) -> str:
        await asyncio.sleep(0.02); return f"hit({args['q']}): keep static prefix first."

    async def execute(self, call: ToolCallSpec) -> tuple[str, float]:
        t0 = time.perf_counter(); out = await self._fn[call.name](call.arguments)
        return out, round((time.perf_counter() - t0) * 1000.0, 2)


class _ScriptedLLM:
    def __init__(self) -> None: self.turn = 0
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMTurnResult:
        self.turn += 1; await asyncio.sleep(0.03)
        if self.turn == 1:
            return LLMTurnResult("Reading code + notes.", [
                ToolCallSpec("c1", "local__read_file", {"path": "compiler.py"}),
                ToolCallSpec("c2", "mcp__memory__search", {"q": "prefix cache"}),
            ], 320, 45, 18.0, 52.0)
        return LLMTurnResult("Verified kv_block_size=16 and prefix stability.", [], 410, 28, 11.0, 48.0)


async def _smoke_demo() -> None:
    async with MinimalAgentHarness(_ScriptedLLM(), _StubCompiler(), _StubGateway()) as harness:
        ans, metrics = await harness.run("Audit compiler.py against our prefix cache notes")
        print("Answer :", ans, "\nMetrics:", json.dumps(metrics.summary()))

if __name__ == "__main__":
    asyncio.run(_smoke_demo())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

作为阶段 1 的收官整合节点，最核心的架构问题已经不再是“怎么写出单个组件”，而是<strong>“一个 Coding / Autonomous Agent Harness 究竟应该有多薄、多厚？复杂性应该放在模型、环境反馈，还是编排运行时？”</strong>

把行业最具代表性的三套标杆开源架构——**`SWE-agent/mini-swe-agent`**（极致极简）、**`shareAI-lab/learn-claude-code`**（渐进式教学/轻量实战）与 **`OpenHands/OpenHands`**（全栈生产事件流平台）——放到同一张架构谱系图里横向解剖，就能彻底看透 Agent Harness 设计的“复杂度-可控性”帕累托前沿：

| 对比维度 | `SWE-agent/mini-swe-agent`（极简基准极） | `shareAI-lab/learn-claude-code`（轻量实战中轴） | `OpenHands/OpenHands`（全栈平台极） |
| :--- | :--- | :--- | :--- |
| **核心代码量级** | 核心循环 **~100 行**纯 Python（`DefaultAgent`） | `v0` (~50 行) → `v4` (~550 行) 渐进演进 | 万行级生产框架 + 独立容器 Runtime SDK |
| **工具与 ACI 形态** | **纯无状态 Bash**（每步仅执行单条独立 Shell 命令，零专用编辑器包装） | 精简专用核心工具（`bash`/`read`/`write`/`edit`）+ `Todo` + `Subagent` + `Skill` | 强类型多模态 Action 体系（Cmd / FileEdit / Browse / IPython / Delegate） |
| **状态与事件建模** | 极简线性 `messages: list[dict]` + Jinja2 模板渲染观测 | 显式控制循环 + 分离的 `Todo` 状态与子代理局部历史 + 轨迹日志 | 全系统围绕不可变 **`EventStream` 发布-订阅账本** 解耦控制面与执行面 |
| **执行隔离与并发** | 直接对接本地 subprocess / Docker / Singularity 执行器，无常驻 Shell 会话状态 | 本地受控工作区执行，侧重单用户 CLI 交互体验 | 宿主机控制器 + 沙箱内独立 **Action Execution Server** HTTP/WS 远程解耦 |
| **代表优势与隐性短板** | **强模型下零框架包袱**，SWE-bench Verified 超 **74%**；但缺 HITL 审批、多工具网关、持久化断点与前端流式协作 | **可理解性与工程实用性最佳平衡**，几乎与你本阶段手写的 `mini_harness/` 一一对应；需补齐沙箱隔离与崩溃续跑 | 天然支持多 Agent 委派、前端实时观测、容器隔离、暂停恢复与安全分析；但学习曲线、调试链路与运维开销陡增 |

**三方融通后的两条核心架构定论**：
1. **不要用臃肿的框架抽象去掩盖糟糕的环境反馈**：`mini-swe-agent` 仅凭 ~100 行代码就在 SWE-bench Verified 上跑出 >74% 的成绩，直接戳破了“工具越多、封装越花哨 Agent 就越强”的迷思。当底座模型已经具备强代码推理能力时，**干净确定性的命令输出、清晰的错误退出码、以及线性无损的轨迹历史**远比几十个容易互相冲突的自定义工具包装器更有效。
2. **引入每一层生产抽象，都必须对应一个真实系统非功能需求（NFR）**：`mini-swe-agent` 面向离线基准评测（Benchmark），可以接受进程崩了重跑；一旦走向真实多用户生产（需要 Web 实时推送、断网/重启断点续跑、高危命令人工审批、不可信代码容器强隔离、跨团队统一 OTel 追踪），你就会自然沿着 **`mini-swe-agent` → `learn-claude-code` / 本阶段 `mini_harness` → `OpenHands` 事件流分层运行时** 这条演进阶梯平滑生长，而绝不会在第一天就盲目过度设计。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① `SWE-agent/mini-swe-agent`：百行内核为何能跑出 >74%？

精读 **`src/minisweagent/agents/default.py`**（核心类 `DefaultAgent`），会惊叹于它把整个执行周期压榨到了极致纯粹的 4 个方法：

- **线性无状态循环（`run()` → `step()` → `query()` → `get_observation()`）**：
  - `query()`：直接将当前 `self.messages` 发给底层模型接口（同时检查 `cost_limit` 与 `step_limit` 硬熔断，超限直接抛 `LimitsExceeded` 终结异常）；
  - `parse_action()`：不强依赖各家厂商差异巨大的 Function Calling 协议，而是用极简正则提取响应中唯一一个 fenced bash 代码块（若不唯一则把格式错误作为观测直接回灌模型自愈）；
  - `execute_action()`：把命令丢给可插拔的 `Environment.execute()`（通过 `subprocess.run` 或容器执行），**故意不维持易卡死、易污染环境变量的交互式 PTY 长连接**——每条命令独立执行并返回 `{output, returncode}`，由 Jinja2 模板格式化（附带长输出头尾截断）后追加回 `messages[]`；
  - **显式终止契约**：模型在命令输出特定哨兵标记（如打印完成标识并退出）时抛出 `Submitted` 异常优雅结束，避免模糊猜测模型何时算“修完了”。
- **工程取舍洞察**：无状态命令执行彻底消除了交互式 Shell 常见的“进程挂起等用户输入 `y/n`”“前一步 `cd` 路径漂移导致后一步全错”两类顽疾；代价是无法直接交互式调试（如 `gdb`），必须靠非交互 CLI 命令完成操作。

#### ② `shareAI-lab/learn-claude-code`：渐进式 Coding Harness 与 `mini_harness/` 对标

对照你在本节点 Lab 1 中亲手装配的 `mini_harness/`，回看 `shareAI-lab/learn-claude-code`（从 `v0_bash_agent.py` 到 `v4_skills_agent.py`）的完整骨架，可以看到双方在核心边界上高度同构：

- **显式 FSM + 工具分发边界**：循环核心严格以模型 `stop_reason` 驱动迁移，不把具体工具逻辑硬编码进循环体，而是统一经由工具派发映射表路由并把可恢复报错转成结构化 `tool_result` 回灌；
- **上下文治理与子任务隔离**：通过 `v2` 外化任务清单防长程遗忘、`v3` 子代理独立窗口隔离脏探索日志、`v4` 尾部按需加载领域技能保前缀稳定，完整对应你装配进 `mini_harness/` 的 `ContextCompiler` 纪律；
- **你的 `mini_harness/` 更进一步补齐的生产底座**：相比教学脚本，你在本阶段额外用 `Protocol` 依赖反转解耦了 `LLMBackend`、接入了标准 MCP 协议栈、立起了带风险分级/HITL/限流/熔断/脱敏的 `ToolGateway`、配齐了 `AsyncExitStack` 零泄漏资源栈与 JSONL 耗时轨迹剖析，已经具备直接迈入阶段 2 工业级改造的干净结构。

#### ③ `OpenHands/OpenHands`：生产级事件流与解耦沙箱运行时拆解

当系统需要同时承载 Web UI、异步多任务、并发评测与不可信代码执行时，**`OpenHands/OpenHands`** 展示了全栈工业级 Harness 的标准三层解耦：

- **`openhands/events/stream.py`（`EventStream` 唯一事实源）**：
  - 放弃把状态散落在内存 `messages[]` 里的做法，而是将系统内一切输入输出统一抽象为强类型不可变 **`Action`**（`CmdRunAction`、`FileEditAction`、`AgentFinishAction`、`AgentDelegateAction`）与 **`Observation`**（`CmdOutputObservation`、`FileEditObservation`、`ErrorObservation`）。
  - 所有组件（`AgentController`、`Runtime`、持久化 `FileStore`、WebSocket 前端推送器、安全分析器）都只作为订阅者挂载到 `EventStream` 上——这正是你在第 2 节采用的“Append-Only 事件流 + 投影视图”在大型分布式平台上的完全体。
- **`openhands/controller/agent_controller.py`（`AgentController` 显式状态机总控）**：
  - 驱动标准生产状态机（`INIT`、`RUNNING`、`AWAITING_USER_INPUT`、`AWAITING_USER_CONFIRMATION`、`PAUSED`、`FINISHED`、`ERROR`、`REJECTED`），内置 `StuckDetector`（识别重复操作、循环报错与无进展空转）、迭代/费用上限熔断，以及父子 Agent 委派栈（Delegate）管理。
- **`openhands/runtime/base.py` 与 `openhands/runtime/impl/eventstream/eventstream_runtime.py`（容器隔离执行 SDK）**：
  - 将“大脑（Controller）”与“手脚（Runtime）”通过网络边界物理切开：`AgentController` 跑在宿主机控制面，通过 `EventStream` 把 `Action` 发送给跑在独立 Docker / 远程云容器里的 `Action Execution Server`，后者在隔离环境中执行并返回 `Observation` 写回事件流。即使模型执行了破坏性命令或 Fork Bomb，宿主机控制面与事件账本依然安然无恙。

### 4.3 核心论文精要与复现桥梁

#### 论文 1：SWE-bench（ICLR 2024）& SWE-agent / mini-swe-agent（NeurIPS 2024 / 2025）

- **核心问题与贡献**：早期代码评测（HumanEval / MBPP）只考单函数补全，与真实软件工程脱节。**SWE-bench** 从 12 个真实 Python 开源仓库抓取了 2,294 个真实 GitHub Issue + PR，要求 Agent 在完整代码仓中定位缺陷、生成多文件补丁并通过原本隐藏的 **FAIL_TO_PASS + PASS_TO_PASS 终态单元测试**（后续精筛出 500 题人工核验无歧义的 **SWE-bench Verified**，成为业界公认黄金标尺）。
- **核心架构洞见（ACI 演进与逆向简化）**：
  - 第一代 **SWE-agent（NeurIPS 2024）** 提出了 **ACI（Agent-Computer Interface）** 概念：证明给模型设计带行号窗口的专门代码浏览器、带语法校验的编辑命令和精简错误提示，相比裸 Shell 能大幅抬升当时模型的修复率；
  - 第二代 **`mini-swe-agent`** 则用实证给出了更深刻的反直觉启示——随着前沿模型（Claude 3.7/4、o3、DeepSeek-R1/V3 等）原生工具与命令行熟练度跃升，**复杂专用 ACI 的边际收益迅速收敛甚至成为限制模型灵活性的枷锁**，反而是极致克制的 ~100 行无状态 Bash 闭环拿下了 >74% 的高分。这对所有 Agent Infra 工程师是一剂清醒剂：**Harness 设计必须随模型能力演进持续做减法，定期审计哪些脚手架代码已经过时！**

#### 论文 2：OpenHands — *An Open Platform for AI Software Developers as Generalist Agents*（Wang et al., ICLR 2025, `arXiv:2407.16741`）

- **核心问题**：学术界和工业界存在大量孤立、不可复用的 Agent 脚本，难以在统一接口下横向评测不同模型、不同工具集、不同多 Agent 策略，也缺乏安全沙箱与事件回放基础设施。
- **核心架构贡献**：提出基于 **EventStream（强类型 Action/Observation 有序日志）+ Sandbox Runtime（容器隔离执行服务端）+ Multi-Agent Delegation + 统一评测 Harness（覆盖 SWE-bench、WebArena、GAIA、OSWorld 等 15+ 基准）** 的开源平台抽象，清晰界定了「单机极简循环」与「多租户可回放平台」之间的工程分水岭。

#### 本地复现桥梁与阶段 2 跃迁路线图

- **本地最小对照复现实验**：选 5–10 个本地真实 Python 小型 Bug 修复题（带 `pytest` 终态测试），在同一个本地模型或云端模型下对比两条路径：① 用 ~100 行 `mini-swe-agent` 风格无状态 Bash 循环跑一遍；② 用你装配完成的 `mini_harness/`（带专用读/切片工具 + `ContextCompiler` 外置句柄 + `ToolGateway` + 混合记忆）跑一遍，在 `./labs/stage1_review.md` 中对比两者的**任务通过率、总步数、TTFT 曲线、Prefix 复用率与 Token 总成本**——亲手感受“极简脚手架 vs 结构化 Harness”的真实量化边界。
- **直通阶段 2 的四条清晰演化边**：
  1. 回顾核心闭环源头 [agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/)：当前内存状态机一崩即丢进度 → 进入阶段 2.1 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 引入 SQLite WAL/Checkpoint 实现崩溃零重复续跑；
  2. 当前本地命令执行与宿主机共享进程/文件系统边界 → 进入阶段 2.4 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) 对标 OpenHands Runtime 为高危执行套上加固容器与微虚拟机暖池；
  3. 当前 5 题手工端到端冒烟测试无法自动化拦截退化 → 进入阶段 2.7 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 搭建对标 SWE-bench / τ-bench 的 20–30 题终态单测与 `pass@k` / `pass^k` 回归 CI 门禁。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 & 论文 | `SWE-agent/mini-swe-agent` & SWE-bench / SWE-agent (ICLR 2024 / NeurIPS 2024) | `src/minisweagent/agents/default.py` (~100 行 `DefaultAgent`)、无状态 Bash 循环 >74% SWE-bench Verified、ACI 演进与 Harness 做减法哲学 | [github.com/SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) / [arxiv.org/abs/2310.06770](https://arxiv.org/abs/2310.06770) |
| 标杆源码 | `shareAI-lab/learn-claude-code` | `v0 → v4` 渐进式编码 Harness（显式 FSM、工具分发、外化计划、子代理上下文隔离、按需技能与轨迹留痕）与 `mini_harness/` 逐模块对标 | [github.com/shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) |
| 顶会论文 & 源码 | OpenHands (ICLR 2025, `arXiv:2407.16741`) · `OpenHands/OpenHands` | `openhands/events/stream.py` (`EventStream`)、`controller/agent_controller.py` (`AgentController`) 与 `runtime/impl/eventstream/` 容器解耦执行 SDK | [github.com/OpenHands/OpenHands](https://github.com/OpenHands/OpenHands) / [arxiv.org/abs/2407.16741](https://arxiv.org/abs/2407.16741) |
| 工程模式参考 | `pydantic/pydantic-ai` & `modelcontextprotocol/python-sdk` | `Protocol` / `RunContext` 依赖反转、统一 Model 抽象与 `AsyncExitStack` 多 MCP `ClientSession` 零泄漏生命周期托管 | [github.com/pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) / [github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) |

## 5. 知识掌握清单
- [ ] 将阶段 1 全部 6 个模块 cleanly 装配成独立可导入的 Python 包（如 `mini_harness/`），无循环导入与上帝类
- [ ] 核心 FSM 模块严格通过 `Protocol` 依赖反转，零直接依赖 `httpx` / `sqlite3` / 具体厂商 SDK / 终端 `print()`
- [ ] 支持通过配置文件或环境变量一键切换模型后端（本地单卡 vLLM/SGLang/Ollama ↔ 云端 API），零代码修改
- [ ] 本地工具与 MCP Server 发现的外部工具统一带命名空间前缀注册进同一个 `ToolGateway`，共享权限、脱敏与熔断策略
- [ ] 使用 `contextlib.AsyncExitStack` 统一管理 HTTP 连接池、SQLite 句柄与 MCP 子进程生命周期，异常/取消时零泄漏
- [ ] 全链路输出可读的端到端事件流与 JSONL 轨迹日志（含每步状态、Token 水位、Prefix 复用率、LLM 与工具耗时拆分）
- [ ] 能基于 5 个真实多轮端到端任务的实测数据，定位延迟与 Token 瓶颈并清晰识别进入阶段 2 需要补齐的能力缺口

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node minimal-harness` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：装配 `mini_harness/` 标准分层包与后端一键切换
1. 在 `./labs/mini_harness/` 下组织清晰目录结构：`runtime.py`（FSM）、`llm_openai_compat.py`（原生 HTTP+SSE 解析）、`compiler.py`（上下文编译与外置句柄）、`mcp_client.py`（stdio MCP 客户端）、`gateway.py`（权限/审批/限流/熔断/脱敏）、`memory.py`（SQLite FTS5 + 向量 + RRF）、`cli.py`（入口与事件渲染）。
2. 先编写纯本地确定性集成测试（注入 `ScriptedMockLLM`），5 秒内跑通全链路：并行调用、校验失败自愈、大输出外置切片读取、高危工具 HITL 审批拒绝、优雅 `Ctrl+C` 退出。
3. 再配置两个 `ModelProfile`（本地 vLLM/Ollama 与云端 API），验证仅切换 `--profile` 参数即可无改动跑通同一任务。
4. **常见踩坑**：在 `runtime.py` 里忍不住顺手写了 `from mini_harness.llm_openai_compat import ...` 导致测试难以 Mock；严格通过构造函数注入 `Protocol` 依赖。

### Lab 2：5 个端到端多轮真实任务验收与《阶段 1 瓶颈复盘报告》
1. 设计并真实跑通 5 个渐进复杂度的端到端多轮任务，并保存完整 JSONL 轨迹：
   - **任务 1**：跨 3 个源码文件定位指定函数实现并总结数据流（并行只读调用）；
   - **任务 2**：先查混合记忆库里的项目规范，再按规范审查一段代码（记忆召回 + 尾注入）；
   - **任务 3**：运行产生 $> 4\text{KB}$ 输出的测试/日志命令，触发外置句柄并按行切片定位报错（Artifact 中间件）；
   - **任务 4**：通过手写 MCP Server 调用外部工具完成多步查询，并验证错误 `isError=true` 自愈（MCP 整合）；
   - **任务 5**：生成修改补丁并调用 `destructive` 写文件工具，人工审批通过后落盘并跑单测验证（HITL 门禁闭环）。
2. 编写 `./labs/stage1_review.md`（《阶段 1 架构复盘与瓶颈观察》），用表格汇总 5 个任务的：总步数、总耗时、LLM 等待占比 vs 工具执行占比、第 1 轮 vs 第 5 轮 TTFT 变化、Prefix 复用率以及观察到的真实痛点。

## 7. 过关自检题（含折叠参考要点）

1. **请画出你自己这套 Minimal Harness 的模块依赖图和数据流向——如果明天要把 LLM 后端从云端 API 换成单卡本地 vLLM（或把 OpenAI 格式换成 Anthropic 原生格式），需要改哪几个文件、几行代码？**

<details>
<summary>参考思路与关键要点</summary>

- **理想边界答卷**：如果只是把云端 OpenAI 兼容端点换成本地 vLLM/SGLang/Ollama，只需修改配置文件中的 `ModelProfile`（`base_url`、`model`、`api_key`、`max_window_tokens`），**0 行核心代码改动**。
- 如果要切换为不同线协议（如 Anthropic Messages API），只需新增一个实现 `LLMBackend` 协议的适配器文件 `llm_anthropic.py`（负责消息格式转换与 Anthropic SSE 块拼接），然后在入口 `cli.py` 的装配处替换注入实例；`runtime.py`、`compiler.py`、`gateway.py`、`memory.py` **一行不改**。若发现改后端必须动 FSM 或工具代码，说明协议抽象已泄漏。

</details>

2. **为什么 MCP Server 发现的外部工具也必须统一注册进 `ToolGateway`，而不是让 FSM 直接持有 `MCPClient` 并调用 `tools/call`？**

<details>
<summary>参考思路与关键要点</summary>

- **零安全旁路**：外部 MCP Server 往往由第三方编写，更可能出现慢响应、意外返回超长日志、泄露敏感令牌，甚至存在 Tool Poisoning 风险。一旦 FSM 绕过网关直连 MCP，熔断器、令牌桶、输出脱敏、审计日志与 HITL 审批门禁就会对全部 MCP 工具彻底失效。
- **统一可观测与命名隔离**：统一经过 `ToolGateway` 包装后，本地工具与 MCP 工具共享同一套计时指标、命名空间（防工具重名覆盖）和大输出外置中间件，FSM 无需关心工具底层运行在本地进程还是远端容器。

</details>

3. **在端到端跑完 5 个多轮任务后，如果发现总耗时中 85% 都在等 LLM，且第 5 轮的 TTFT 比第 1 轮慢了 4 倍，最可能的原因有哪些？怎么快速定位？**

<details>
<summary>参考思路与关键要点</summary>

- **首要排查 Prefix Cache 击穿**：先看轨迹日志里的 `prefix_reuse` 字段——是否因为每轮改动了 System Prompt、工具列表顺序不固定、或者把动态记忆/时间戳拼在了消息头部？若 `prefix_reuse` 接近 0，说明每轮都在重算全量 Prefill。
- **次要排查上下文膨胀**：检查 `compiled_tokens` 曲线——是否某个工具吐出了大段未外置的日志，导致输入长度线性/二次飙升？
- **推理端排查（预告阶段 3）**：若本地自部署推理引擎（vLLM/SGLang）未开启 `--enable-prefix-caching`，或单卡显存吃紧导致 KV Cache 块频繁被驱逐（Eviction），即便客户端前缀 100% 稳定，服务端也无法命中缓存。

</details>

4. **为什么 Harness 应该使用 `contextlib.AsyncExitStack` 统一管理外部连接与子进程，而不是在 `__del__` 析构函数里清理资源？**

<details>
<summary>参考思路与关键要点</summary>

- Python 的 `__del__` 是同步函数，无法 `await` 异步关闭 `httpx.AsyncClient.aclose()` 或等待子进程 `await proc.wait()`；而且 `__del__` 的触发时机由垃圾回收器决定，程序退出时事件循环往往已经关闭，必然报 `RuntimeError: Event loop is closed` 并留下僵尸子进程。
- `AsyncExitStack` 在异步上下文管理器退出时（包括异常与 `CancelledError` 路径）严格按 LIFO 顺序依次 `await` 每个资源的 `__aexit__`，保证先停上层会话、再关 MCP 子进程管道、最后关闭 HTTP 连接池与数据库句柄。

</details>

5. **目前这套 Minimal Harness 如果跑一个耗时 10 分钟、包含 15 步的复杂任务，跑到第 6 步突然进程崩溃或机器断电，会发生什么？怎么解决？（带着这个问题进入阶段 2！）**

<details>
<summary>参考思路与关键要点</summary>

- **当前脆弱点**：当前 Harness 的状态机变量（`step`、`events`、已执行过的工具回执、预算计数器）全部驻留在进程内存中。第 6 步崩溃重启后：① 已花掉的 5 步 LLM 费用与时间全部作废；② 更致命的是，若第 5 步刚执行完一个不可逆写工具（如发 PR / 改数据库），从头重跑会引发重复副作用；③ 代码执行工具跑在宿主机同进程/同用户下，缺乏容器隔离；④ 缺乏跨服务标准 OpenTelemetry 分布式追踪与确定性离线回放评测。
- **直通阶段 2 路线图**：这正是阶段 2 要攻克的三大生产级命题——**持久化断点续跑（Durable Execution & Checkpoint Replay）**、<strong>安全执行沙箱（Container / MicroVM Sandbox）</strong>与**全链路 OTel 可观测与 CI 轨迹评测**。

</details>
