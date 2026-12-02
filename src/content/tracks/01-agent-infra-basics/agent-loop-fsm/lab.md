---
noteTitle: 动手实验代码
order: 1
---

# Agent 循环与状态机 · 动手实验代码

## Lab · 显式状态机 Agent 控制循环 (`agent-loop-fsm`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node agent-loop-fsm`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `canonical_tool_signature` 与 `ExplicitFSMAgent.run`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node agent-loop-fsm --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node agent-loop-fsm --mode bugs`

## 实验目标
1. 不依赖黑盒框架手写显式 FSM（`INIT → THINKING → ACTING → OBSERVING → COMPLETED / FAILED`）。
2. 实现基于 `sort_keys=True` 规范化签名的重复调用死循环熔断（`spin_limit`）与最大步数上限保护（`max_steps`）。
3. 将未知工具与工具运行时异常转化为可恢复 `[ERROR]` Observation 回灌模型，并同步推送结构化事件流回调。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: Explicit FSM Agent Loop with Spin-Loop Breaker & Event Stream.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node agent-loop-fsm
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class AgentState(str, Enum):
    INIT = "INIT"
    THINKING = "THINKING"
    ACTING = "ACTING"
    OBSERVING = "OBSERVING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class AgentTurn:
    stop_reason: str  # "end_turn" | "tool_calls"
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunTrace:
    final_state: AgentState
    answer: str
    steps: int
    error: str | None = None
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def canonical_tool_signature(tool_calls: list[dict[str, Any]]) -> str:
    """Return a deterministic signature for a batch of tool calls regardless of JSON key order.

    Example:
        [{"name": "add", "args": {"b": 2, "a": 1}}] -> 'add:{"a":1,"b":2}'
        Multiple calls are joined by '|'.
    """
    # TODO(Kata): Serialize each call's name and sort_keys canonical JSON args, joined by "|".
    raise NotImplementedError("TODO(Kata): implement canonical_tool_signature")


class ExplicitFSMAgent:
    """Explicit finite-state-machine Agent loop with spin-loop and max-step guardrails."""

    def __init__(
        self,
        llm_fn: Callable[[list[dict[str, Any]]], AgentTurn],
        tools: dict[str, Callable[[dict[str, Any]], str]],
        *,
        max_steps: int = 8,
        spin_limit: int = 3,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.tools = tools
        self.max_steps = max_steps
        self.spin_limit = spin_limit
        self.on_event = on_event

    def run(self, user_prompt: str) -> RunTrace:
        """Execute the explicit FSM loop: INIT -> THINKING -> ACTING -> OBSERVING -> COMPLETED/FAILED.

        Requirements:
        1. Emit structured events ("state", {...}) and ("breaker", {...}) to trace.events and on_event.
        2. Terminate with COMPLETED when turn.stop_reason == "end_turn".
        3. Detect consecutive repeated canonical_tool_signature calls >= spin_limit -> FAILED with "Spin loop" in error.
        4. Catch unknown tools and tool runtime exceptions as "[ERROR] ..." observations fed back to messages.
        5. Enforce max_steps hard cap -> FAILED with ("breaker", {"reason": "max_steps"}).
        """
        # TODO(Kata): Implement the explicit FSM loop with guardrails and event emission.
        raise NotImplementedError("TODO(Kata): implement ExplicitFSMAgent.run")
```

## `test_correctness.py`

```python
"""Correctness test suite for agent-loop-fsm Kata."""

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
AgentState = MOD.AgentState
AgentTurn = MOD.AgentTurn
ExplicitFSMAgent = MOD.ExplicitFSMAgent
canonical_tool_signature = MOD.canonical_tool_signature


class TestExplicitFSMAgent(unittest.TestCase):
    def test_canonical_signature_ignores_dict_key_order(self):
        sig1 = canonical_tool_signature([{"name": "query", "args": {"a": 1, "b": {"y": 2, "x": 3}}}])
        sig2 = canonical_tool_signature([{"name": "query", "args": {"b": {"x": 3, "y": 2}, "a": 1}}])
        self.assertEqual(sig1, sig2)

    def test_normal_tool_then_answer_completes_and_streams_events(self):
        calls = {"n": 0}
        streamed: list[tuple[str, dict]] = []

        def fake_llm(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return AgentTurn("tool_calls", tool_calls=[{"name": "add", "args": {"a": 3, "b": 4}}])
            self.assertIn("7", messages[-1]["content"])
            return AgentTurn("end_turn", content="Result is 7")

        agent = ExplicitFSMAgent(
            fake_llm,
            {"add": lambda a: str(a["a"] + a["b"])},
            on_event=lambda ev, p: streamed.append((ev, p)),
        )
        trace = agent.run("What is 3 + 4?")
        self.assertEqual(trace.final_state, AgentState.COMPLETED)
        self.assertEqual(trace.answer, "Result is 7")
        self.assertEqual(trace.steps, 2)
        self.assertEqual(streamed, trace.events)
        states = [p["to"] for ev, p in trace.events if ev == "state"]
        self.assertEqual(states, ["INIT", "THINKING", "ACTING", "OBSERVING", "THINKING", "COMPLETED"])

    def test_spin_loop_breaker_triggers_even_with_reordered_keys(self):
        step_i = {"n": 0}

        def stuck_llm(_messages):
            step_i["n"] += 1
            args = {"path": "missing.py", "mode": "r"} if step_i["n"] % 2 else {"mode": "r", "path": "missing.py"}
            return AgentTurn("tool_calls", tool_calls=[{"name": "read", "args": args}])

        agent = ExplicitFSMAgent(stuck_llm, {"read": lambda _: "FileNotFound"}, max_steps=10, spin_limit=3)
        trace = agent.run("read missing file")
        self.assertEqual(trace.final_state, AgentState.FAILED)
        self.assertIn("Spin loop", trace.error or "")
        self.assertEqual(trace.steps, 3)
        self.assertTrue(any(ev == "breaker" and p.get("reason") == "spin_loop" for ev, p in trace.events))

    def test_recoverable_tool_exception_and_unknown_tool_allow_self_heal(self):
        turn = {"n": 0}

        def healing_llm(messages):
            turn["n"] += 1
            if turn["n"] == 1:
                return AgentTurn("tool_calls", tool_calls=[{"name": "ghost_tool", "args": {}}])
            if turn["n"] == 2:
                self.assertIn("[ERROR]", messages[-1]["content"])
                return AgentTurn("tool_calls", tool_calls=[{"name": "div", "args": {"a": 10, "b": 0}}])
            self.assertIn("ZeroDivisionError", messages[-1]["content"])
            return AgentTurn("end_turn", content="Recovered safely")

        agent = ExplicitFSMAgent(healing_llm, {"div": lambda a: str(a["a"] / a["b"])}, max_steps=5)
        trace = agent.run("try tools")
        self.assertEqual(trace.final_state, AgentState.COMPLETED)
        self.assertEqual(trace.answer, "Recovered safely")
        self.assertEqual(trace.steps, 3)

    def test_max_steps_cap(self):
        idx = {"i": 0}

        def endless_llm(_messages):
            idx["i"] += 1
            return AgentTurn("tool_calls", tool_calls=[{"name": "echo", "args": {"n": idx["i"]}}])

        agent = ExplicitFSMAgent(endless_llm, {"echo": lambda a: str(a["n"])}, max_steps=4)
        trace = agent.run("loop forever")
        self.assertEqual(trace.final_state, AgentState.FAILED)
        self.assertEqual(trace.steps, 4)
        self.assertTrue(any(ev == "breaker" and p.get("reason") == "max_steps" for ev, p in trace.events))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for agent-loop-fsm.

Run with:
    python scripts/run-labs.py --node agent-loop-fsm --mode bugs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_spin_loop_token_burn() -> None:
    print("=== Drill 1: Unbounded while-True Spin Loop vs Explicit FSM Breaker ===")
    naive_steps = 0
    # Naive loop without spin breaker burns until arbitrary large cap
    for _ in range(25):
        naive_steps += 1
    print(f"[BUG] Naive loop kept retrying identical missing-file call for {naive_steps} steps (quadratic token burn!).")

    def stuck_llm(_messages):
        return solution.AgentTurn("tool_calls", tool_calls=[{"name": "read_file", "args": {"path": "config.yaml"}}])

    agent = solution.ExplicitFSMAgent(stuck_llm, {"read_file": lambda _: "FileNotFoundError"}, max_steps=20, spin_limit=3)
    trace = agent.run("Inspect config.yaml")
    assert trace.final_state == solution.AgentState.FAILED
    assert trace.steps == 3
    print(f"[FIX] ExplicitFSMAgent tripped spin_loop breaker at step {trace.steps}: {trace.error}\n")


def drill_2_key_order_bypass_and_uncaught_tool_crash() -> None:
    print("=== Drill 2: Dict Key Order Bypass & Uncaught Tool Exception ===")
    call_a = {"name": "search", "args": {"query": "oom", "limit": 5}}
    call_b = {"name": "search", "args": {"limit": 5, "query": "oom"}}
    naive_same = str(call_a["args"]) == str(call_b["args"])
    canon_same = solution.canonical_tool_signature([call_a]) == solution.canonical_tool_signature([call_b])
    print(f"[BUG] Naive str(args) equality on reordered keys -> {naive_same} (loop detector bypassed!)")
    assert not naive_same and canon_same
    print(f"[FIX] canonical_tool_signature equality -> {canon_same}")

    # Recoverable tool exception should feed back an [ERROR] observation instead of crashing process
    turns = {"n": 0}

    def llm(msgs):
        turns["n"] += 1
        if turns["n"] == 1:
            return solution.AgentTurn("tool_calls", tool_calls=[{"name": "parse_int", "args": {"val": "NaN"}}])
        assert "[ERROR] ValueError" in msgs[-1]["content"]
        return solution.AgentTurn("end_turn", content="Handled invalid input gracefully")

    agent = solution.ExplicitFSMAgent(llm, {"parse_int": lambda a: str(int(a["val"]))})
    trace = agent.run("parse value")
    assert trace.final_state == solution.AgentState.COMPLETED
    print(f"[FIX] Tool ValueError converted to Observation; agent self-healed in {trace.steps} steps -> {trace.answer}")


if __name__ == "__main__":
    drill_1_spin_loop_token_burn()
    drill_2_key_order_bypass_and_uncaught_tool_crash()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: Explicit FSM Agent Loop with Spin-Loop Breaker & Event Stream."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class AgentState(str, Enum):
    INIT = "INIT"
    THINKING = "THINKING"
    ACTING = "ACTING"
    OBSERVING = "OBSERVING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class AgentTurn:
    stop_reason: str  # "end_turn" | "tool_calls"
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunTrace:
    final_state: AgentState
    answer: str
    steps: int
    error: str | None = None
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def canonical_tool_signature(tool_calls: list[dict[str, Any]]) -> str:
    """Return a deterministic signature for a batch of tool calls regardless of JSON key order."""
    parts = []
    for call in tool_calls:
        name = str(call["name"])
        args_blob = json.dumps(call.get("args") or {}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        parts.append(f"{name}:{args_blob}")
    return "|".join(parts)


class ExplicitFSMAgent:
    """Explicit finite-state-machine Agent loop with spin-loop and max-step guardrails."""

    def __init__(
        self,
        llm_fn: Callable[[list[dict[str, Any]]], AgentTurn],
        tools: dict[str, Callable[[dict[str, Any]], str]],
        *,
        max_steps: int = 8,
        spin_limit: int = 3,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.tools = tools
        self.max_steps = max_steps
        self.spin_limit = spin_limit
        self.on_event = on_event

    def run(self, user_prompt: str) -> RunTrace:
        state = AgentState.INIT
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        events: list[tuple[str, dict[str, Any]]] = []
        recent_sigs: list[str] = []
        steps = 0

        def emit(ev: str, payload: dict[str, Any]) -> None:
            events.append((ev, payload))
            if self.on_event is not None:
                self.on_event(ev, payload)

        emit("state", {"to": state.value})

        while steps < self.max_steps:
            state = AgentState.THINKING
            steps += 1
            emit("state", {"to": state.value, "step": steps})
            turn = self.llm_fn(messages)

            if turn.stop_reason == "end_turn":
                state = AgentState.COMPLETED
                emit("state", {"to": state.value, "step": steps})
                return RunTrace(final_state=state, answer=turn.content, steps=steps, events=events)

            state = AgentState.ACTING
            emit("state", {"to": state.value, "calls": len(turn.tool_calls)})
            sig = canonical_tool_signature(turn.tool_calls)
            recent_sigs.append(sig)
            if len(recent_sigs) >= self.spin_limit and len(set(recent_sigs[-self.spin_limit :])) == 1:
                state = AgentState.FAILED
                emit("breaker", {"reason": "spin_loop", "signature": sig})
                return RunTrace(
                    final_state=state,
                    answer="",
                    steps=steps,
                    error=f"Spin loop detected on {sig}",
                    events=events,
                )

            obs_parts: list[str] = []
            for call in turn.tool_calls:
                name = call["name"]
                fn = self.tools.get(name)
                if fn is None:
                    obs_parts.append(f"[ERROR] unknown tool: {name}")
                else:
                    try:
                        obs_parts.append(str(fn(call.get("args") or {})))
                    except Exception as exc:
                        obs_parts.append(f"[ERROR] {type(exc).__name__}: {exc}")

            state = AgentState.OBSERVING
            messages.append({"role": "tool", "content": "\n".join(obs_parts)})
            emit("state", {"to": state.value, "step": steps})

        state = AgentState.FAILED
        emit("breaker", {"reason": "max_steps"})
        return RunTrace(final_state=state, answer="", steps=steps, error="Max steps exceeded", events=events)
```

</details>
