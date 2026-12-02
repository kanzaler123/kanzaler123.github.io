---
id: agent-loop-fsm
title: Agent 循环与状态机
titleEn: Agent Loop & State Machine
stage: 核心闭环层
stageEn: Core Loop
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [python-asyncio]
status: todo
deliverable: 不依赖框架手写显式状态机 ReAct 循环，支持步数/超时/死循环熔断与流式事件回调
---

# Agent 循环与状态机

> **核心定位**：不同 Agent 框架的控制流实现各有取舍——既可以是极简的 `while` 工具循环（如 `mini-swe-agent`），也可以是消息驱动的 Actor 模型或工作流图（如 LangGraph）。本节选择用<strong>显式有限状态机（Explicit FSM）</strong>作为工程建模范式来亲手实现控制内核，原因在于它能最清晰地把「上下文编译 → 推理决策 → 行动执行 → 观测归档 → 状态迁移」边界显式化，从而以最小复杂度驾驭超时、取消、死循环熔断与后续断点续跑。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把大模型“边想边调工具”的过程，从容易失控烧钱的裸 `while True`，变成每个阶段都有明确路标和刹车闸的交通红绿灯。
- **生活类比**：把实习生派去修电表却只说“修好为止”，他可能对着一把打不开的锁反复拧 50 次；显式状态机就像给他一张带打卡格的工单（`接单 → 查表 → 拧螺丝 → 看读数 → 完工/上报`），同一把锁拧 3 次打不开就强制停手并上报，绝不原地死磕。
- **极简可跑玩具（16 行体验“为什么需要状态机 + 死循环刹车”）**：

```python
state, step, recent = "INIT", 0, []
fake_llm = lambda s: ("read", "missing.cfg") if s < 5 else ("done", "ok")

while step < 8:
    step += 1
    state = "THINKING"
    action, arg = fake_llm(step)
    if action == "done":
        state = "COMPLETED"; break
    state = "ACTING"
    recent.append(f"{action}:{arg}")
    if len(recent) >= 3 and len(set(recent[-3:])) == 1:
        state = "FAILED (spin_loop_breaker)"; break
    state = "OBSERVING"  # 模拟把工具报错回灌给下一轮
print(f"终态={state}, 实际步数={step}, 最近调用={recent}")
```

- **进入本节前记住这 3 个词**：
  1. **显式状态机（Explicit FSM）**：把“正在想 / 正在调工具 / 看结果 / 已失败”变成明确的状态变量，而不是藏在多层 `if` 嵌套里。
  2. **死循环熔断（Spin-Loop Breaker）**：连续多次用相同参数撞同一个错时果断刹车，止住二次方飙升的 Token 账单。
  3. **可恢复观测（Observation）**：普通工具报错不要直接让程序崩溃，而是打包成文字告诉模型，让它下一轮自己改参数。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

很多初学者写 Agent 的第一版代码往往是一个裸 `while True:` 循环或递归函数，在 Demo 里跑两轮似乎没问题，一进入真实生产就会集中暴露四类致命故障：

1. **二次方成本与延迟雪崩**：多轮循环里每走一步，历史对话与工具输出都会追加进 Prompt。在没有 Prefix Cache 命中或未做截断时，第 $t$ 步的输入 Token 近似随步数线性增长，总 Prefill 成本呈 $O(N^2)$ 扩张。一旦模型陷入死循环，单次任务几分钟就能烧掉几十美元。
2. **重复调用死循环（Spin Loop）**：当某个工具返回模糊错误（如 `File not found`）或权限拒绝时，模型常会以完全相同的参数连续重试 5–20 轮，直到撞上上下文窗口上限才崩溃。
3. **孤儿协程与资源泄漏**：用户点击「停止生成」或前端断开 SSE 连接时，若没有自顶向下的结构化取消传播，正在读取流式响应的 `httpx` 连接或跑在后台的子进程工具会继续空转，迅速耗尽连接池与文件描述符。
4. **不可观测、不可恢复的黑盒调用栈**：把循环藏在多层递归或 `if/elif` 嵌套里，一旦需要做流式 UI 推送、OpenTelemetry Span 埋点或第 6 步崩溃后的 Checkpoint 恢复，整个控制流必须推倒重来。

用**显式状态机**建模控制流，把每一步的输入状态、迁移条件和终态约束全部显式化，是生产级 Agent Runtime 的第一块基石：

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> COMPILING : "initialize budget & session"
    COMPILING --> THINKING : "compiled messages ready"
    THINKING --> COMPLETED : "stop_reason = end_turn"
    THINKING --> ACTING : "stop_reason = tool_calls"
    THINKING --> FAILED : "fatal API / budget exceeded"
    ACTING --> OBSERVING : "tool results or timeout errors"
    OBSERVING --> COMPILING : "loop check ok & step < max_steps"
    OBSERVING --> FAILED : "max_steps or spin-loop abort"
    INIT --> ABORTED : "external cancel"
    COMPILING --> ABORTED : "external cancel"
    THINKING --> ABORTED : "external cancel"
    ACTING --> ABORTED : "external cancel"
    OBSERVING --> ABORTED : "external cancel"
    COMPLETED --> [*]
    FAILED --> [*]
    ABORTED --> [*]
```

## 2. 核心原理深挖

### 2.1 Workflow 与 Agent 的工程边界

Anthropic 在 *Building Effective Agents* 中给出了极关键的工程判据：**Workflow 是由确定性代码编排 LLM 与工具；Agent 是由 LLM 动态决定下一步调用什么工具以及何时停止。** 盲目把确定性流程塞进自主循环，只会放大延迟方差与失败面。

| 编排形态 | 控制权归属 | 延迟与成本上界 | 调试与确定性 | 典型生产场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Prompt Chaining（串行链）** | 确定性代码 | 严格可预测 | 极高，可逐段单测 | 文档抽取 → 校验 → 格式化入库 |
| **Routing（路由分发）** | 分类器 + 代码 | 严格可预测 | 高，边界清晰 | 客服意图分流、不同复杂度模型路由 |
| **Parallelization（并行扇出）** | 确定性代码 | 受最慢分支限制 | 高 | 多维度代码安全审计、多数投票评估 |
| **Orchestrator-Worker** | 规划模型 + 代码调度 | 中等可控 | 中 | 已知任务边界的多文件并行修改 |
| **Autonomous Agent FSM** | 模型自主决策循环 | **无天然上界，必须加护栏** | 低，依赖轨迹回放 | 开放式 Debug、未知代码库探索、根因排查 |

### 2.2 显式 FSM 与事件流（Event Stream）解耦

生产 Runtime 绝不能在循环内部直接 `print()` 或操作 WebSocket，而应将整个执行过程建模为 **`AsyncIterator[AgentEvent]`**：

- **状态显式枚举**：`INIT`、`COMPILING`、`THINKING`、`ACTING`、`OBSERVING` 以及三大终态 `COMPLETED`、`FAILED`、`ABORTED`。每次迁移必须经过统一的校验函数（检查步数、预算、死循环指纹与取消信号）。
- **不可变事件产出**：每进入一个关键节点就 `yield` 强类型事件（`PhaseChanged`、`TextDelta`、`ToolCallStarted`、`ToolCallFinished`、`GuardrailTriggered`、`RunFinished`）。
- **展示层彻底解耦**：CLI 终端渲染器、Web SSE 接口、JSONL 离线轨迹落盘器、OpenTelemetry Tracer 都只是这个事件流的消费者，核心状态机零 UI 依赖。

### 2.3 防失控护栏与成本增长数学模型

假设初始系统提示词与工具 Schema 共占 $L_0$ 个 Token，每轮推理产出 $O_t$ 个 Token，工具返回观测占 $R_t$ 个 Token（令单轮净增 $\Delta L_k = O_k + R_k$）。在无 Prefix Cache 命中时，跑满 $N$ 步的总输入 Token 消耗为：

$$
T_{\text{in}}(N) = \sum_{t=1}^{N} \left( L_0 + \sum_{k=1}^{t-1} \Delta L_k \right) = N L_0 + \sum_{k=1}^{N-1} (N - k)\Delta L_k \approx N L_0 + \frac{N(N-1)}{2}\overline{\Delta L}
$$

如果单轮平均新增 $\overline{\Delta L} = 1500$ tokens，跑 30 步仅历史重放就会吞掉约 $65\text{ 万}$ 输入 Token。因此生产护栏必须同时覆盖五个维度：

1. **步数上限（`max_steps`）**：硬上限（如 12–25 步），在剩余 1 步时可选注入「请直接总结当前进展」的收尾提示。
2. **两级超时**：单步 LLM 首字/总耗时超时 + 单个工具调用超时，以及覆盖整个 Run 的总墙钟时间上限（`wall_clock_budget_s`）。
3. **Token / 费用硬预算**：每步结束累加 `prompt_tokens`、`completion_tokens` 与折算美元成本，超阈值立即迁移至 `FAILED`。
4. **死循环检测（Loop Detection）**：对每轮调用计算规范化指纹 `sig = (tool_name, canonical_json(args))`，并在滑动窗口（如最近 6 次调用）中统计重复频次或连续相同报错指纹；采用**分级干预**：首次触发（如连续 2 次）注入警告 Observation 引导模型换思路，再次触发（连续 3 次）直接硬熔断。
5. **可恢复错误 vs 致命错误分流**：工具超时、文件不存在、参数错误属于**可恢复错误**，应封装为结构化 Observation 喂回模型自愈；而 API Key 失效（401）、上下文硬溢出且压缩失败、预算耗尽、外部取消属于**致命错误**，必须立刻终止循环。

### 2.4 结构化并发与优雅取消传播

在 Python 3.11+ `asyncio` 中，`asyncio.CancelledError` 继承自 `BaseException` 而非 `Exception`。这意味着：

- **绝对不要**用裸 `except BaseException:` 吞掉取消信号；若必须在清理逻辑中捕获，做完清理后必须 `raise` 重新抛出。
- 使用 `asyncio.timeout(...)` 包裹单步与全局墙钟预算，用 `asyncio.TaskGroup` 托管并发工具调用——一旦外层 `Task.cancel()` 触发，取消信号会自动向下游所有在途 HTTP 流和工具协程广播，并等待 `finally` 块释放连接池与子进程，确保零孤儿任务。

## 3. 工程实战与最小可运行代码

下面是一份零外部框架依赖、可直接用 `python3` 运行的显式 FSM Agent 循环骨架，完整演示状态迁移、事件流产出、步数/死循环护栏、结构化工具报错回灌以及优雅取消回收：

```python
from __future__ import annotations

import asyncio, json, time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable


class AgentPhase(str, Enum):
    INIT = "INIT"; COMPILING = "COMPILING"; THINKING = "THINKING"
    ACTING = "ACTING"; OBSERVING = "OBSERVING"
    COMPLETED = "COMPLETED"; FAILED = "FAILED"; ABORTED = "ABORTED"


@dataclass(frozen=True)
class AgentEvent:
    kind: str; step: int; phase: AgentPhase
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.monotonic)

@dataclass(frozen=True)
class ToolCall:
    id: str; name: str; arguments: dict[str, Any]

@dataclass(frozen=True)
class LLMResponse:
    text: str; tool_calls: list[ToolCall]; prompt_tokens: int; completion_tokens: int

@dataclass
class RunConfig:
    max_steps: int = 8; step_timeout_s: float = 10.0; tool_timeout_s: float = 3.0
    wall_clock_budget_s: float = 30.0; max_total_tokens: int = 64_000
    loop_warn_threshold: int = 2; loop_abort_threshold: int = 3

class LoopDetector:
    """Sliding-window duplicate tool call detector using canonical JSON signatures."""
    def __init__(self, window: int = 8) -> None: self._recent: deque[str] = deque(maxlen=window)
    def record_and_count(self, call: ToolCall) -> int:
        sig = f"{call.name}:{json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)}"
        self._recent.append(sig)
        return sum(1 for item in self._recent if item == sig)

LLMCallable = Callable[[list[dict[str, Any]]], Awaitable[LLMResponse]]
ToolRunner = Callable[[ToolCall], Awaitable[str]]


async def run_agent_fsm(
    user_query: str, llm_call: LLMCallable, tool_runner: ToolRunner, cfg: RunConfig | None = None
) -> AsyncIterator[AgentEvent]:
    cfg = cfg or RunConfig()
    phase, step, total_tokens = AgentPhase.INIT, 0, 0
    started_at, detector = time.monotonic(), LoopDetector()
    history: list[dict[str, Any]] = [{"role": "user", "content": user_query}]

    def transition(new_phase: AgentPhase, **payload: Any) -> AgentEvent:
        nonlocal phase
        phase = new_phase
        return AgentEvent("phase_changed", step, phase, payload)

    yield AgentEvent("run_started", 0, phase, {"query": user_query})
    try:
        async with asyncio.timeout(cfg.wall_clock_budget_s):
            while True:
                step += 1
                if step > cfg.max_steps:
                    yield transition(AgentPhase.FAILED, reason="max_steps_exceeded"); return

                yield transition(AgentPhase.COMPILING)
                compiled_messages = list(history)  # Hook for ContextCompiler

                yield transition(AgentPhase.THINKING)
                async with asyncio.timeout(cfg.step_timeout_s):
                    resp = await llm_call(compiled_messages)

                total_tokens += resp.prompt_tokens + resp.completion_tokens
                yield AgentEvent("llm_response", step, phase, {
                    "tool_calls": [c.name for c in resp.tool_calls], "total_tokens": total_tokens
                })
                if total_tokens > cfg.max_total_tokens:
                    yield transition(AgentPhase.FAILED, reason="token_budget_exceeded"); return

                if not resp.tool_calls:
                    history.append({"role": "assistant", "content": resp.text})
                    yield transition(AgentPhase.COMPLETED, answer=resp.text); return

                history.append({
                    "role": "assistant", "content": resp.text,
                    "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls],
                })
                yield transition(AgentPhase.ACTING, count=len(resp.tool_calls))
                observations: list[dict[str, Any]] = []

                for call in resp.tool_calls:
                    repeats = detector.record_and_count(call)
                    if repeats >= cfg.loop_abort_threshold:
                        yield AgentEvent("guardrail_triggered", step, phase, {"type": "spin_loop", "tool": call.name})
                        yield transition(AgentPhase.FAILED, reason="spin_loop_detected"); return
                    try:
                        async with asyncio.timeout(cfg.tool_timeout_s):
                            output, status = await tool_runner(call), "ok"
                    except TimeoutError:
                        output, status = f"TOOL_TIMEOUT: `{call.name}` > {cfg.tool_timeout_s}s.", "timeout"
                    except Exception as exc:  # Recoverable error -> Observation (never catch CancelledError!)
                        output, status = f"TOOL_ERROR ({type(exc).__name__}): {exc}", "error"

                    if repeats == cfg.loop_warn_threshold:
                        output += "\n[SYSTEM WARNING]: Identical tool call repeated; change strategy."
                    observations.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": output})
                    yield AgentEvent("tool_finished", step, phase, {"tool": call.name, "status": status})

                yield transition(AgentPhase.OBSERVING, observations=len(observations))
                history.extend(observations)
    except TimeoutError:
        yield transition(AgentPhase.FAILED, reason="timeout", elapsed_s=round(time.monotonic() - started_at, 2))
    except asyncio.CancelledError:
        yield transition(AgentPhase.ABORTED, reason="external_cancel"); raise


async def _demo() -> None:
    turn = 0
    async def mock_llm(_msgs: list[dict[str, Any]]) -> LLMResponse:
        nonlocal turn; turn += 1; await asyncio.sleep(0.02)
        return LLMResponse("Checking config.yaml.", [ToolCall(f"c{turn}", "read_file", {"path": "config.yaml"})], 400 * turn, 60)

    async def mock_tool(call: ToolCall) -> str:
        raise FileNotFoundError(f"{call.arguments['path']} does not exist")

    async for ev in run_agent_fsm("Inspect config.yaml", mock_llm, mock_tool):
        print(f"[step={ev.step}] {ev.phase.value:10s} | {ev.kind:19s} | {ev.payload}")


if __name__ == "__main__":
    asyncio.run(_demo())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Anthropic *Building Effective Agents***、**`shareAI-lab/learn-claude-code`**、**`pydantic/pydantic-ai`** 与 **ReAct（ICLR 2023）** 并置对照，会发现四者虽分属工程范式文章、教学级极简脚手架、生产强类型运行时与学术论文，却全部收敛到同一个第一性模型——**Augmented LLM（增强型大模型）+ 显式控制迁移方程**：

$$
(s_{t+1}, e_t) = \delta\!\left(s_t,\; \pi_{\theta}(\text{Compile}(H_t)),\; \text{Env}(a_t)\right)
$$

其中 $s_t$ 是显式状态节点，$H_t$ 是不可变轨迹历史，$\pi_\theta$ 仅负责输出离散控制信号（`stop_reason`、`tool_calls` 或结构化终态），而所有**预算守卫、并发派发、重试与持久化**都属于外部确定性 Harness。四类资料在不同维度上互补出完整的架构光谱：

| 融通维度 | Anthropic *Building Effective Agents* | `shareAI-lab/learn-claude-code` | `pydantic/pydantic-ai` | ReAct (ICLR 2023) |
| :--- | :--- | :--- | :--- | :--- |
| **核心抽象单元** | Augmented LLM（检索 + 工具 + 记忆）作为最小原语 | `v0 → v4` 逐层只加一个机制的渐进式脚本 | 强类型 `pydantic-graph` 节点对象（`GraphNode`） | 交替轨迹 $(T_t, A_t, O_t)$（推理-行动-观测） |
| **控制权与退出条件** | 先用确定性 Workflow，仅在任务步数不可预知时才切入自主 Loop | 严格由 `stop_reason == "tool_use"` 驱动继续，否则立刻退出 | 节点 `run()` 返回下一个节点实例或 `End[OutputT]` | 模型生成 `Finish[ans]` 动作或撞上限止步 |
| **工程极简原则** | **Minimal Abstraction**：直接调底层 LLM API，警惕框架掩盖 Prompt 与控制流 | **80% 模型 + 20% Harness**：代码只做闭环、工具和护栏，不替模型硬编码策略 | **类型驱动边界**：用泛型 `RunContext[DepsT]` 消除隐式全局状态 | 用环境真实观测替代纯 CoT 的脑内幻觉 |
| **核心失效模式与解药** | 过度编排放大延迟与错误面 → 从简单 Chain 演进到 Agent | 缺显式计划与上下文隔离 → `v2` 引入 `TodoManager`，`v3` 引入 Subagent | 工具参数/终态 schema 漂移 → `ModelRetry` 统一回灌与限次熔断 | 重复查询/局部陷入死胡同 → 与 CoT-SC 协同或加护栏 |

**三条跨来源统一工程法则**：
1. **复杂性必须由环境反馈证明，而非由框架预设**：Anthropic 与 `learn-claude-code` 共同强调——不要先画一张 12 节点的复杂 DAG；先跑通 50 行显式闭环，只在观测到真实失效模式（迷失方向、上下文撑爆、专业规则太长）时，才按需加入下一层原语。
2. **控制流与观测流分离是迈向生产的分水岭**：`learn-claude-code` 的 `v0`/`v1` 展示核心 `while` 闭环本质，但一旦进入生产（如 `pydantic-ai` 的 `agent.iter()`），就必须把每一步提升为一等可迭代对象，才能无侵入挂载超时、审计与人工审批。
3. **ACI（Agent-Computer Interface）与 HCI 同等重要**：Anthropic 明确指出，你在工具参数设计、错误返回格式、绝对路径约束上投入的工程时间，回报率往往高于反复微调 System Prompt——这也直接引出下一节点 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 的协议契约设计。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① `shareAI-lab/learn-claude-code`：`v0 → v4` 递进式 Harness 演进拆解

该仓库将现代 Coding Agent 拆解为 5 个严格单变量递增的独立脚本，非常适合用来校准「每一行抽象到底解决了什么具体病症」：

- **`v0_bash_agent.py`（~50 行 · 单工具证明）**：全仓仅暴露 1 个 `bash` 工具，围绕 `while True → llm() → if stop_reason != "tool_use": break → execute → append tool_result` 闭环运行。核心洞察是 **“模型本身即策略引擎”**：只要能读写文件与执行命令，单工具即可完成绝大多数软件工程探索，证明重型框架并非 Agency 的前提。
- **`v1_basic_agent.py`（~200 行 · 结构化核心工具集与安全边界）**：将高频操作拆为 4 个专用工具（`bash`、`read_file`、`write_file`、`edit_file`），加入基础工作区路径校验、输出截断与统一的 `dispatch` 分发器。工程取舍在于：用**专用低歧义工具**替代模型在 Bash 里拼脆弱的 `sed/awk` 单行命令，显著降低编辑损坏率。
- **`v2_todo_agent.py`（~300 行 · 显式计划外化 `TodoManager`）**：面对 10+ 步长程任务，纯隐式 ReAct 极易在上下文拉长后遗忘早期子目标。`v2` 引入结构化任务清单工具（限制同时仅 1 项 `in_progress`，强制更新状态），通过把计划锚定在工具状态中对抗长程注意力漂移。
- **`v3_subagent.py`（~450 行 · 上下文隔离分治）**：新增 `Task` 工具与子代理注册表（区分只读探索型与读写执行型）。父 Agent 派发子任务后，子 Agent 在**全新干净的 `messages[]`** 中执行繁琐的 `grep`/读文件探索，结束后只把浓缩总结回传父循环——从根源避免主循环被几十 KB 中间探索日志污染（衔接 [context-compiler](/notes/01-agent-infra-basics/context-compiler/)）。
- **`v4_skills_agent.py`（~550 行 · 按需技能加载 `SkillLoader`）**：不把所有领域的冗长规范一次性塞进 System Prompt，而是仅注入轻量化 Skill 目录元数据，由模型在匹配到特定任务时按需拉取完整领域 SOP，兼顾前缀缓存稳定与低噪声上下文。

#### ② `pydantic/pydantic-ai`：`_agent_graph.py` 强类型显式状态图拆解

如果说 `learn-claude-code` 展示了 Agent Loop 的极简骨架，那么 **`pydantic_ai/_agent_graph.py`** 则代表了生产级强类型 FSM 的工业实现范式：

- **核心节点数据流**：基于 `pydantic-graph` 将单次运行显式建模为 4 个强类型状态节点构成的闭环：
  1. `UserPromptNode`：装载用户输入、动态 System Prompt/Instructions，校验运行初始状态与依赖上下文 `RunContext[DepsT]`，迁移至 `ModelRequestNode`；
  2. `ModelRequestNode`：编译当前消息列表与工具定义，执行流式/非流式模型请求（支持 `node.stream(ctx)` 细粒度吐出文本与工具调用增量），拿到 `ModelResponse` 后迁移至 `CallToolsNode`；
  3. `CallToolsNode`：统一解析 `ModelResponse` 中的普通工具调用与**终态结构化输出工具（Final Result Tool）**。若普通工具或终态输出校验失败抛出 `ModelRetry`，则封装为 `RetryPromptPart` 回灌并迁移回 `ModelRequestNode`；若最终输出合法且无待执行工具，则迁移至 `End[OutputT]` 终态。
- **核心工程不变量与取舍**：
  - **可单步步进（Steppable Iterator）**：通过 `async with agent.iter(...) as agent_run: async for node in agent_run:`，调用方可在任意节点迁移边界插入日志、权限暂停、预算检查或人工审批，无需修改核心循环代码；
  - **天然适配 Durable Execution**：由于全部运行状态收口在可序列化的 `GraphRunState`（消息历史 + `Usage` 统计 + 当前节点类型）中，外层 Temporal / DBOS 只需在 `ModelRequestNode` 与 `CallToolsNode` 边界包一层持久化 Activity，即可实现进程崩溃后断点续跑——直接无缝衔接阶段 2.1 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/)；
  - **取舍成本**：相比 50 行 `while` 循环，强类型泛型图（`Graph[GraphAgentState, GraphAgentDeps, OutputT]`）显著提高了初学阅读门槛与类型体操复杂度，但换来了编译期契约检查与零副作用节点拦截能力。

### 4.3 核心论文精要与复现桥梁

#### 论文 1：ReAct — *Synergizing Reasoning and Acting in Language Models*（Yao et al., ICLR 2023）

- **核心问题**：纯 **Chain-of-Thought（CoT）** 仅依赖模型参数内的静态知识做闭门推演，在需要外部事实或动态状态的多跳任务（如 HotpotQA、Fever）中存在严重的**事实幻觉（Hallucination）与误差级联传播**；而纯 **Act-Only** 策略缺乏显式中间规划，无法针对异常环境反馈动态调整策略或维护子目标。
- **核心机制与形式化**：将传统智能体动作空间 $\mathcal{A}$ 扩充为 $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$，其中 $\mathcal{L}$ 是自然语言思考空间（Thought）。执行思考动作 $\hat{a}_t \in \mathcal{L}$ **不改变外部环境状态**，仅作为语义工作内存写入当前上下文轨迹 $c_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t)$，从而在推理（Thought）与物理/工具行动（Action）之间形成双向增益：
  - **Reason → Act**：Thought 负责拆解多跳目标、抽取关键实体、诊断工具报错并规划下一步动作；
  - **Act → Reason**：Action 从环境拉回真实 Observation（如 API/文件/搜索结果），即时锚定事实并打断 CoT 的幻觉自洽链条。
- **关键定量结论**：在 HotpotQA 基准上，纯 CoT 的错误案例中有 **56%** 源于事实幻觉；引入 ReAct 后幻觉率大幅压低，且与 CoT-SC（自洽采样）结合形成 `ReAct → CoT-SC` 回退策略时，显著超越单一范式；在 ALFWorld 与 WebShop 交互式决策任务上，ReAct 相比纯模仿学习/强化学习基线获得大幅绝对成功率提升且仅需极少示例。
- **与现代 Tool Calling 的演进差异**：2023 年原论文依赖 Few-Shot 文本模板 + `Stop Sequence`（如遇到 `Observation:` 强行截断生成）模拟工具调用；现代生产系统已将 `Thought` 演化为原生 Reasoning Tokens / 文本块，将 `Action` 演化为原生 `tool_calls` JSON 结构（详见 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/)），但**交替锚定防幻觉**的第一性机理完全一致。
- **本地单卡/API 最小复现桥梁**：复用本节点 Lab 1 的 `fsm_loop.py`，构造 10 道需要查询本地 2–3 个配置文件才能答对的多跳诊断题（如“找出服务 A 指向的端口并在配置 B 中核对限流阈值”），对比三组运行结果：① 禁用工具的纯 CoT（测事实幻觉率）；② 关闭思维链直出 `tool_calls` 的 Act-Only（测错误恢复率与步数）；③ 完整 ReAct FSM（测端到端准确率、总 Token 与平均步数）。

#### 工程经典：Anthropic — *Building Effective Agents*（2024）

- **核心命题**：给工程团队一套可落地的**复杂度晋升阶梯**——从单次 Augmented LLM 出发，依次经过五类确定性 Workflow（Prompt Chaining、Routing、Parallelization、Orchestrator-Workers、Evaluator-Optimizer），仅当问题路径无法提前穷举且容忍更高成本方差时，才启用自主 Agent Loop。
- **与本项目跨阶段衔接**：本节点解决「单进程内可控 FSM 闭环」；横向进入 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 夯实协议解析，进入 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 解决多轮 $O(N^2)$ 成本与前缀缓存稳定性，纵向进入 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 将内存状态机升级为可抗进程崩溃的 WAL/Checkpoint 持久化状态机。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 工程范式 | Anthropic, *Building Effective Agents* (2024) | Augmented LLM 原语、Workflow vs Agent 五类编排边界、Minimal Abstraction 与 ACI 工具接口工程原则 | [anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents) |
| 标杆源码 | `shareAI-lab/learn-claude-code` | `v0_bash_agent.py` → `v4_skills_agent.py` 五阶段单变量演进、`stop_reason` 显式分支、Todo/Subagent/Skill 渐进分层 | [github.com/shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) |
| 标杆源码 | `pydantic/pydantic-ai` | `pydantic_ai/_agent_graph.py` 强类型状态图（`UserPromptNode → ModelRequestNode → CallToolsNode → End`）、`agent.iter()` 步进钩子与持久化接口 | [github.com/pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) |
| 经典论文 | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (ICLR 2023) | 扩展动作空间 $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$、Thought-Action-Observation 互锚定抑制 CoT 56% 幻觉、本地多跳对比实验设计 | [arxiv.org/abs/2210.03629](https://arxiv.org/abs/2210.03629) |

## 5. 知识掌握清单
- [ ] 能清晰界定 Workflow（Chain / Router / Parallel / Orchestrator-Worker）与自主 Agent Loop 的适用边界
- [ ] 能用显式有限状态机建模完整生命周期：`INIT → COMPILING → THINKING → ACTING → OBSERVING → COMPLETED / FAILED / ABORTED`
- [ ] 能将 Agent 执行引擎抽象为纯 `AsyncIterator[AgentEvent]` 事件流，完全解耦 CLI / Web SSE 与核心状态机
- [ ] 掌握多轮循环下 $O(N^2)$ 输入 Token 膨胀机理，并落地 `max_steps`、单步超时、总墙钟超时与 Token/费用硬预算
- [ ] 能实现基于规范化参数指纹的滑动窗口死循环检测（Loop Detection），并设计「先警告、后熔断」的分级策略
- [ ] 能准确区分可恢复错误（转结构化 Observation 回灌）与致命错误（立即迁移至 `FAILED`）
- [ ] 掌握 `asyncio.timeout`、`asyncio.TaskGroup` 与 `asyncio.CancelledError` 的正确传播与清理机制，杜绝孤儿协程

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node agent-loop-fsm` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：零框架手写显式 FSM Agent Loop（接入真实模型）
1. 在 `./labs/fsm_loop.py` 中，仅依赖 `asyncio` + `httpx`（不引入 LangChain/LangGraph/OpenAI SDK），将上面骨架中的 `mock_llm` 替换为向本地 vLLM/Ollama 或云端 OpenAI 兼容接口发送真实请求的异步函数。
2. 注册 2 个本地只读工具（如 `list_dir`、`read_text`），并实现独立的终端事件渲染器（消费 `AsyncIterator[AgentEvent]` 实时打印阶段切换、耗时与累计 Token）。
3. **预期验证**：跑通一个需要 3 步工具调用的多步问答任务，完整记录每步状态迁移日志；确认核心状态机模块中不含任何 `print()` 或终端耦合代码。
4. **常见踩坑**：忘记把 `assistant` 带 `tool_calls` 的消息写入 `history` 就直接写 `tool` 消息，导致服务端返回 HTTP 400。

### Lab 2：四场景自动化故障注入测试集
1. 在 `./labs/test_fsm_guardrails.py` 中用 `pytest-asyncio` 编写 4 个确定性测试（使用可控 Mock LLM/Tool 即可快速回归）：
   - **测试 A（步数熔断）**：模型永远返回新工具调用，验证在 `step == max_steps + 1` 时准时进入 `FAILED (max_steps_exceeded)`。
   - **测试 B（工具卡死恢复）**：工具 `await asyncio.sleep(999)`，验证 `tool_timeout_s=0.2` 后转为 `TOOL_TIMEOUT` Observation 喂回模型，模型下一轮换参数后正常 `COMPLETED`。
   - **测试 C（死循环打断）**：模型连续 3 轮调用完全相同参数，验证第 2 轮注入系统警告，第 3 轮准时触发 `spin_loop_detected`。
   - **测试 D（优雅取消零泄漏）**：在 `ACTING` 阶段中途从外部对运行任务调用 `task.cancel()`，断言收到 `ABORTED` 事件，且 `asyncio.all_tasks()` 中无残留后台工具任务。
2. **常见踩坑**：在工具异常捕获处误写了 `except BaseException:`，吞掉 `CancelledError`，导致外部取消被当成普通工具错误继续跑下一轮！

## 7. 过关自检题（含折叠参考要点）

1. **为什么生产环境里把工具报错转化为结构化 Observation 喂回模型，通常比直接抛出异常中断更稳？哪些致命错误必须立刻中止循环？**

<details>
<summary>参考思路与关键要点</summary>

- **可自愈性**：绝大多数工具报错（文件路径拼错、SQL 语法错误、单次查询超时、参数类型越界）本身就是高价值环境反馈。将其格式化为包含错误类型、原因与修正提示的 Observation 回灌后，模型往往能在下一轮自动修正参数完成任务，大幅提高端到端成功率。
- **必须立刻中止的致命错误**：鉴权失效（HTTP 401/403 无法靠重试恢复）、模型上下文物理溢出且压缩无效、Token/费用/步数/墙钟硬预算耗尽、检测到不可收敛的死循环（连续 $k$ 次同指纹调用）、以及外部取消信号（`CancelledError`）。这些错误继续喂回模型只会空耗成本。

</details>

2. **显式状态机相比嵌套递归函数，在可观测性、超时治理和后续扩展断点续跑（Durable Execution）上有什么结构性优势？**

<details>
<summary>参考思路与关键要点</summary>

- **可观测性**：状态机将隐式的程序计数器（PC）提升为一等数据（`AgentPhase` + `step`），每次迁移都能自然映射为结构化日志和 OpenTelemetry Span，随时能看清任务卡在 `THINKING` 还是 `ACTING`。
- **超时治理**：迭代循环天然适配统一预算守卫（每轮迁移前集中检查 `step`、`total_tokens`、墙钟时间），不存在递归深度溢出或深层嵌套超时互相打架的问题。
- **断点续跑**：递归函数的运行状态散落在 Python 调用栈帧里，进程一崩就彻底丢失；而显式状态机的全部状态收敛为一个可序列化的 State 对象（`phase`、`step`、`history`、`budget`），只要在每次迁移边界持久化快照，进程重启就能精准从断点恢复（直接衔接阶段 2.1）。

</details>

3. **面对一个步骤确定的业务流程（如「拉取工单 → 抽取字段 → 写数据库」），强行上自主 Agent Loop 会带来哪三类反效果？**

<details>
<summary>参考思路与关键要点</summary>

- **延迟与成本不可控**：自主循环每次决策都需要额外一次完整 LLM 往返，且模型可能执行多余的探索步骤，P99 延迟和 Token 消耗显著劣于确定性 Chain。
- **可靠性退化**：把原本 100% 确定性的控制流交给概率采样，可能出现跳步、重复写入或错误终止，引入本不存在的失败模式。
- **测试与合规困难**：确定性 Workflow 可以对每个节点做输入/输出快照回归，而自主循环的轨迹空间呈指数级发散，难以向审计或业务方证明流程必然遵守规定顺序。

</details>

4. **在多轮 Agent 循环中，为什么死循环检测不能只比对 `tool_name`，还需要对 `arguments` 做规范化序列化，并且区分“警告”和“硬熔断”？**

<details>
<summary>参考思路与关键要点</summary>

- **为何不能只比对 `tool_name`**：合法的任务经常连续多次调用同一个工具（例如连续 5 次调用 `read_file` 读取不同文件，或分页调用 `search_logs`）。若仅按工具名判重会误杀正常探索。
- **规范化序列化**：JSON 对象键序不保证一致（`{"a":1,"b":2}` 与 `{"b":2,"a":1}` 语义等价），必须使用 `json.dumps(args, sort_keys=True)` 生成稳定指纹；进阶实践还会连同错误指纹一起哈希，识别「微调无关参数但持续撞同一个错」的伪变化死循环。
- **分级干预价值**：连续 2 次重复可能是偶发模型波动，注入 `[SYSTEM WARNING]` 往往能把模型拉回正轨；只有连续 3 次以上仍无进展时硬熔断，才能在成功率与防烧钱之间取得最优平衡。

</details>

5. **在 Python `asyncio` 实现 Agent Loop 时，外部取消任务时最容易出现哪两种并发 Bug？应如何防范？**

<details>
<summary>参考思路与关键要点</summary>

- **Bug 1：误吞 `CancelledError`**。在兜底异常处理中写 `except BaseException:` 或在 `finally` 里执行 `return`，导致取消信号被静默吞噬，状态机继续发起下一轮 LLM 请求。防范：工具兜底只捕 `except Exception:`，捕 `CancelledError` 仅做清理后必须 `raise`。
- **Bug 2：孤儿后台协程/子进程泄漏**。用裸 `asyncio.create_task()` 派发工具却未跟踪取消，父协程退出后子任务仍在后台跑 HTTP 请求或子进程。防范：统一使用 `asyncio.TaskGroup` 托管并发工具，并在 HTTP 客户端与子进程上使用 `async with` 确保退出时强制关闭连接与终止进程。

</details>
