---
noteTitle: 动手实验代码
order: 1
---

# 最小 Harness 整合 · 动手实验代码

## Lab · 最小 Agent Harness 端到端整合 (`minimal-harness`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，确定性 Mock LLM，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node minimal-harness`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `ToolRegistry`、`BudgetGuard` 与 `MinimalAgentHarness.run`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node minimal-harness --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node minimal-harness --mode bugs`

## 实验目标
1. 将显式 FSM（`INIT → PLANNING → EXECUTING → COMPLETED / FAILED`）、`BudgetGuard`、`ToolRegistry` 与 `on_event` 事件流回调清晰解耦整合。
2. 保证工具列表按字典序稳定排序、工具异常优雅转为 Observation、步数/Token/美元费用任一超限立刻熔断。
3. 使用确定性 Mock LLM 在毫秒级完成端到端多轮闭环回归测试。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: Minimal Agent Harness (FSM + BudgetGuard + ToolRegistry + EventStream).

Implement the TODO(Kata) methods below, then verify with:
    python scripts/run-labs.py --node minimal-harness
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class HarnessState(str, Enum):
    INIT = "INIT"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class BudgetConfig:
    max_steps: int = 8
    max_tokens: int = 4000
    max_cost_usd: float = 1.0


@dataclass(frozen=True)
class LLMTurn:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class HarnessEvent:
    kind: str
    step: int
    state: HarnessState
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class HarnessResult:
    final_state: HarnessState
    answer: str
    steps: int
    total_tokens: int
    total_cost_usd: float
    error: str | None = None
    events: list[HarnessEvent] = field(default_factory=list)


class ToolRegistry:
    """Deterministic tool registry with sorted tool discovery and isolated exception handling."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[str, Callable[[dict[str, Any]], str]]] = {}

    def register(self, name: str, fn: Callable[[dict[str, Any]], str], description: str = "") -> None:
        self._tools[name] = (description, fn)

    def list_names(self) -> list[str]:
        """Return registered tool names sorted lexicographically (for Prefix Cache determinism)."""
        # TODO(Kata): Return sorted list of registered tool names.
        raise NotImplementedError("TODO(Kata): implement ToolRegistry.list_names")

    def invoke(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        """Invoke a registered tool safely.

        Return (True, str(output)) on success, or (False, '[ERROR] ...') on unknown tool / exception.
        """
        # TODO(Kata): Implement safe tool invocation returning (ok, output_str).
        raise NotImplementedError("TODO(Kata): implement ToolRegistry.invoke")


class BudgetGuard:
    """Tracks cumulative token/cost usage and enforces step, token, and dollar ceilings."""

    def __init__(self, config: BudgetConfig | None = None) -> None:
        self.config = config or BudgetConfig()
        self.total_tokens = 0
        self.total_cost_usd = 0.0

    def record_usage(self, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> None:
        """Accumulate prompt+completion tokens and cost_usd."""
        # TODO(Kata): Update self.total_tokens and self.total_cost_usd.
        raise NotImplementedError("TODO(Kata): implement BudgetGuard.record_usage")

    def check(self, step: int) -> str | None:
        """Return a violation reason string if step > max_steps, total_tokens > max_tokens,
        or total_cost_usd > max_cost_usd; otherwise return None.
        """
        # TODO(Kata): Implement budget guardrail checks.
        raise NotImplementedError("TODO(Kata): implement BudgetGuard.check")


class MinimalAgentHarness:
    """End-to-end minimal Agent Harness wiring FSM, BudgetGuard, ToolRegistry, and EventStream callback."""

    def __init__(
        self,
        llm_fn: Callable[[list[dict[str, Any]], list[str]], LLMTurn],
        registry: ToolRegistry,
        *,
        budget: BudgetConfig | None = None,
        on_event: Callable[[HarnessEvent], None] | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.registry = registry
        self.budget_config = budget or BudgetConfig()
        self.on_event = on_event

    def run(self, goal: str) -> HarnessResult:
        """Drive the end-to-end Harness loop:
        1. Emit 'run_started', check budget before and after each llm_fn(messages, sorted_tool_names).
        2. Transition INIT -> PLANNING -> EXECUTING -> PLANNING ... -> COMPLETED (or FAILED on budget violation).
        3. Invoke each tool_call via registry.invoke, append {'role':'tool','tool_call_id':...,'content':...},
           and emit 'tool_executed' events to both result.events and self.on_event.
        4. Emit 'budget_exceeded' on budget breach and 'run_finished' on exit.
        """
        # TODO(Kata): Implement the integrated MinimalAgentHarness.run loop.
        raise NotImplementedError("TODO(Kata): implement MinimalAgentHarness.run")
```

## `test_correctness.py`

```python
"""Correctness test suite for minimal-harness Kata."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
BudgetConfig = MOD.BudgetConfig
BudgetGuard = MOD.BudgetGuard
HarnessState = MOD.HarnessState
LLMTurn = MOD.LLMTurn
MinimalAgentHarness = MOD.MinimalAgentHarness
ToolRegistry = MOD.ToolRegistry


class TestMinimalHarness(unittest.TestCase):
    def test_tool_registry_deterministic_order_and_safe_invoke(self):
        reg = ToolRegistry()
        reg.register("z_tool", lambda _: "z")
        reg.register("a_tool", lambda a: str(a["x"] * 2))
        reg.register("bad_tool", lambda _: (_ for _ in ()).throw(ValueError("bad arg")))

        self.assertEqual(reg.list_names(), ["a_tool", "bad_tool", "z_tool"])
        self.assertEqual(reg.invoke("a_tool", {"x": 21}), (True, "42"))
        ok_u, msg_u = reg.invoke("missing", {})
        self.assertFalse(ok_u)
        self.assertIn("[ERROR]", msg_u)
        ok_b, msg_b = reg.invoke("bad_tool", {})
        self.assertFalse(ok_b)
        self.assertIn("ValueError", msg_b)

    def test_budget_guard_enforces_steps_tokens_and_cost(self):
        guard = BudgetGuard(BudgetConfig(max_steps=3, max_tokens=500, max_cost_usd=0.05))
        self.assertIsNone(guard.check(1))
        guard.record_usage(200, 100, 0.02)
        self.assertEqual(guard.total_tokens, 300)
        self.assertIsNone(guard.check(3))
        self.assertIn("max_steps", guard.check(4) or "")

        guard.record_usage(250, 0, 0.01)
        self.assertIn("max_tokens", guard.check(2) or "")

        guard2 = BudgetGuard(BudgetConfig(max_steps=10, max_tokens=10000, max_cost_usd=0.03))
        guard2.record_usage(10, 10, 0.04)
        self.assertIn("max_cost", guard2.check(1) or "")

    def test_end_to_end_multi_turn_harness_with_event_callback(self):
        reg = ToolRegistry()
        reg.register("read_cfg", lambda a: f"{a['file']}:kv_block=16")
        reg.register("search_mem", lambda a: f"hit({a['q']}):static_prefix")
        streamed = []
        turn_i = {"n": 0}

        def scripted_llm(messages, tools):
            turn_i["n"] += 1
            self.assertEqual(tools, ["read_cfg", "search_mem"])
            if turn_i["n"] == 1:
                return LLMTurn(
                    content="Inspecting config and memory.",
                    tool_calls=[
                        {"id": "c1", "name": "read_cfg", "args": {"file": "vllm.yaml"}},
                        {"id": "c2", "name": "search_mem", "args": {"q": "prefix"}},
                    ],
                    prompt_tokens=200,
                    completion_tokens=40,
                    cost_usd=0.002,
                )
            joined = " ".join(m["content"] for m in messages if m["role"] == "tool")
            self.assertIn("kv_block=16", joined)
            self.assertIn("static_prefix", joined)
            return LLMTurn(
                content="Audit passed: kv_block=16 with static_prefix.",
                prompt_tokens=280,
                completion_tokens=30,
                cost_usd=0.003,
            )

        harness = MinimalAgentHarness(
            scripted_llm,
            reg,
            budget=BudgetConfig(max_steps=5, max_tokens=2000, max_cost_usd=0.5),
            on_event=streamed.append,
        )
        res = harness.run("Audit vllm config")
        self.assertEqual(res.final_state, HarnessState.COMPLETED)
        self.assertEqual(res.steps, 2)
        self.assertEqual(res.total_tokens, 550)
        self.assertAlmostEqual(res.total_cost_usd, 0.005, places=6)
        self.assertEqual(streamed, res.events)
        kinds = [e.kind for e in res.events]
        self.assertIn("run_started", kinds)
        self.assertIn("tool_executed", kinds)
        self.assertIn("run_finished", kinds)

    def test_harness_aborts_on_token_budget_breach(self):
        reg = ToolRegistry()
        reg.register("ping", lambda _: "pong")

        def pricey_llm(_messages, _tools):
            return LLMTurn(
                tool_calls=[{"id": "c1", "name": "ping", "args": {}}],
                prompt_tokens=400,
                completion_tokens=200,
                cost_usd=0.01,
            )

        harness = MinimalAgentHarness(pricey_llm, reg, budget=BudgetConfig(max_steps=10, max_tokens=500))
        res = harness.run("burn tokens")
        self.assertEqual(res.final_state, HarnessState.FAILED)
        self.assertIn("max_tokens", res.error or "")
        self.assertTrue(any(e.kind == "budget_exceeded" for e in res.events))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for minimal-harness.

Run with:
    python scripts/run-labs.py --node minimal-harness --mode bugs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_runaway_cost_without_budget_guard() -> None:
    print("=== Drill 1: Verbose LLM Cost Runaway vs BudgetGuard ===")
    reg = solution.ToolRegistry()
    reg.register("grep", lambda _: "match line 42")

    def expensive_llm(_msgs, _tools):
        return solution.LLMTurn(
            tool_calls=[{"id": "c1", "name": "grep", "args": {}}],
            prompt_tokens=1500,
            completion_tokens=300,
            cost_usd=0.06,
        )

    harness = solution.MinimalAgentHarness(
        expensive_llm,
        reg,
        budget=solution.BudgetConfig(max_steps=20, max_tokens=100_000, max_cost_usd=0.10),
    )
    res = harness.run("scan repo forever")
    assert res.final_state == solution.HarnessState.FAILED
    assert "max_cost" in (res.error or "")
    print(f"[FIX] BudgetGuard stopped runaway loop at step={res.steps}, cost=${res.total_cost_usd:.3f}: {res.error}\n")


def drill_2_nondeterministic_tools_and_tool_crash() -> None:
    print("=== Drill 2: Tool Order Determinism & Recoverable Tool Crash Inside Harness ===")
    reg_a = solution.ToolRegistry()
    reg_a.register("write_patch", lambda _: "ok")
    reg_a.register("read_file", lambda _: (_ for _ in ()).throw(PermissionError("denied")))
    reg_b = solution.ToolRegistry()
    reg_b.register("read_file", lambda _: "ok")
    reg_b.register("write_patch", lambda _: "ok")
    assert reg_a.list_names() == reg_b.list_names() == ["read_file", "write_patch"]
    print(f"[FIX] Deterministic sorted tool names protect Prefix Cache: {reg_a.list_names()}")

    turn = {"n": 0}

    def recovering_llm(msgs, _tools):
        turn["n"] += 1
        if turn["n"] == 1:
            return solution.LLMTurn(tool_calls=[{"id": "t1", "name": "read_file", "args": {}}], prompt_tokens=50)
        assert "PermissionError" in msgs[-1]["content"]
        return solution.LLMTurn(content="Reported permission denial cleanly.", prompt_tokens=80)

    harness = solution.MinimalAgentHarness(recovering_llm, reg_a)
    res = harness.run("read secret")
    assert res.final_state == solution.HarnessState.COMPLETED
    print(f"[FIX] Harness isolated tool PermissionError into observation -> {res.answer}")


if __name__ == "__main__":
    drill_1_runaway_cost_without_budget_guard()
    drill_2_nondeterministic_tools_and_tool_crash()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: Minimal Agent Harness (FSM + BudgetGuard + ToolRegistry + EventStream)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class HarnessState(str, Enum):
    INIT = "INIT"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class BudgetConfig:
    max_steps: int = 8
    max_tokens: int = 4000
    max_cost_usd: float = 1.0


@dataclass(frozen=True)
class LLMTurn:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class HarnessEvent:
    kind: str
    step: int
    state: HarnessState
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class HarnessResult:
    final_state: HarnessState
    answer: str
    steps: int
    total_tokens: int
    total_cost_usd: float
    error: str | None = None
    events: list[HarnessEvent] = field(default_factory=list)


class ToolRegistry:
    """Deterministic tool registry with sorted tool discovery and isolated exception handling."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[str, Callable[[dict[str, Any]], str]]] = {}

    def register(self, name: str, fn: Callable[[dict[str, Any]], str], description: str = "") -> None:
        self._tools[name] = (description, fn)

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def invoke(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        entry = self._tools.get(name)
        if entry is None:
            return False, f"[ERROR] unknown tool: {name}"
        _, fn = entry
        try:
            return True, str(fn(args))
        except Exception as exc:
            return False, f"[ERROR] {type(exc).__name__}: {exc}"


class BudgetGuard:
    """Tracks cumulative token/cost usage and enforces step, token, and dollar ceilings."""

    def __init__(self, config: BudgetConfig | None = None) -> None:
        self.config = config or BudgetConfig()
        self.total_tokens = 0
        self.total_cost_usd = 0.0

    def record_usage(self, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> None:
        self.total_tokens += max(0, prompt_tokens) + max(0, completion_tokens)
        self.total_cost_usd = round(self.total_cost_usd + max(0.0, cost_usd), 6)

    def check(self, step: int) -> str | None:
        if step > self.config.max_steps:
            return f"max_steps_exceeded ({step} > {self.config.max_steps})"
        if self.total_tokens > self.config.max_tokens:
            return f"max_tokens_exceeded ({self.total_tokens} > {self.config.max_tokens})"
        if self.total_cost_usd > self.config.max_cost_usd:
            return f"max_cost_exceeded ({self.total_cost_usd} > {self.config.max_cost_usd})"
        return None


class MinimalAgentHarness:
    """End-to-end minimal Agent Harness wiring FSM, BudgetGuard, ToolRegistry, and EventStream callback."""

    def __init__(
        self,
        llm_fn: Callable[[list[dict[str, Any]], list[str]], LLMTurn],
        registry: ToolRegistry,
        *,
        budget: BudgetConfig | None = None,
        on_event: Callable[[HarnessEvent], None] | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.registry = registry
        self.budget_config = budget or BudgetConfig()
        self.on_event = on_event

    def run(self, goal: str) -> HarnessResult:
        guard = BudgetGuard(self.budget_config)
        events: list[HarnessEvent] = []
        messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
        tool_names = self.registry.list_names()
        state = HarnessState.INIT
        step = 0

        def emit(kind: str, payload: dict[str, Any] | None = None) -> None:
            ev = HarnessEvent(kind=kind, step=step, state=state, payload=payload or {})
            events.append(ev)
            if self.on_event is not None:
                self.on_event(ev)

        def transition(new_state: HarnessState, **payload: Any) -> None:
            nonlocal state
            state = new_state
            emit("state_changed", {"to": new_state.value, **payload})

        emit("run_started", {"goal": goal, "tools": tool_names})

        while True:
            step += 1
            violation = guard.check(step)
            if violation:
                transition(HarnessState.FAILED, reason=violation)
                emit("budget_exceeded", {"reason": violation})
                emit("run_finished", {"final_state": state.value})
                return HarnessResult(
                    final_state=state,
                    answer="",
                    steps=step - 1,
                    total_tokens=guard.total_tokens,
                    total_cost_usd=guard.total_cost_usd,
                    error=violation,
                    events=events,
                )

            transition(HarnessState.PLANNING)
            turn = self.llm_fn(list(messages), tool_names)
            guard.record_usage(turn.prompt_tokens, turn.completion_tokens, turn.cost_usd)
            emit(
                "llm_turn",
                {
                    "tool_calls": [c["name"] for c in turn.tool_calls],
                    "total_tokens": guard.total_tokens,
                    "total_cost_usd": guard.total_cost_usd,
                },
            )

            violation = guard.check(step)
            if violation:
                transition(HarnessState.FAILED, reason=violation)
                emit("budget_exceeded", {"reason": violation})
                emit("run_finished", {"final_state": state.value})
                return HarnessResult(
                    final_state=state,
                    answer="",
                    steps=step,
                    total_tokens=guard.total_tokens,
                    total_cost_usd=guard.total_cost_usd,
                    error=violation,
                    events=events,
                )

            if not turn.tool_calls:
                messages.append({"role": "assistant", "content": turn.content})
                transition(HarnessState.COMPLETED)
                emit("run_finished", {"final_state": state.value, "steps": step})
                return HarnessResult(
                    final_state=state,
                    answer=turn.content,
                    steps=step,
                    total_tokens=guard.total_tokens,
                    total_cost_usd=guard.total_cost_usd,
                    error=None,
                    events=events,
                )

            messages.append({"role": "assistant", "content": turn.content, "tool_calls": turn.tool_calls})
            transition(HarnessState.EXECUTING, count=len(turn.tool_calls))
            for idx, call in enumerate(turn.tool_calls):
                call_id = str(call.get("id") or f"call_{step}_{idx}")
                tool_name = str(call["name"])
                ok, output = self.registry.invoke(tool_name, call.get("args") or {})
                emit("tool_executed", {"tool": tool_name, "tool_call_id": call_id, "ok": ok})
                messages.append({"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": output})
```

</details>
