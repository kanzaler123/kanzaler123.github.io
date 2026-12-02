---
noteTitle: 动手实验代码
order: 1
---

# 确定性轨迹回放调试 · 动手实验代码

## Lab · 工具轨迹录制、离线确定性 Mock 回放与漂移诊断 (`trajectory-replay`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，完全离线零副作用）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node trajectory-replay`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `canonical_args_hash`、`TrajectoryRecorder.call`、`MockReplayEngine.replay_call` 与 `summarize_failure_taxonomy`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node trajectory-replay --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node trajectory-replay --mode bugs`

## 实验目标
1. 剔除易变元数据（`request_id` / `timestamp` / `trace_id`）并做规范化 JSON 哈希，录制不可变 `TrajectoryCassette`。
2. 实现零外部副作用的离线 `MockReplayEngine`，精准分类捕获 `STEP_MISSING`、`TOOL_DRIFT` 与 `ARGS_DRIFT`。
3. 聚合失败轨迹的 `Failure Taxonomy` 帕累托频次排行，以数据驱动根因修复。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: Tool Recorder, Deterministic Offline Mock Replay, Drift Detection & Failure Taxonomy.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node trajectory-replay
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

VOLATILE_KEYS = frozenset({"request_id", "timestamp", "trace_id"})


def canonical_args_hash(args: dict[str, Any]) -> str:
    """Strip VOLATILE_KEYS, serialize with sort_keys=True compact JSON, and return 16-hex-char SHA-256."""
    # TODO(Kata): Implement canonical argument hashing ignoring volatile metadata fields.
    raise NotImplementedError("TODO(Kata): implement canonical_args_hash")


@dataclass
class ToolInteraction:
    step_idx: int
    tool_name: str
    args: dict[str, Any]
    args_hash: str
    result: Any
    ok: bool = True


@dataclass
class TrajectoryCassette:
    run_id: str
    steps: list[ToolInteraction] = field(default_factory=list)
    failure_tag: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "TrajectoryCassette":
        data = json.loads(raw)
        steps = [ToolInteraction(**item) for item in data.get("steps", [])]
        return cls(run_id=data["run_id"], steps=steps, failure_tag=data.get("failure_tag"))


class CassetteDriftError(KeyError):
    """Raised when offline replay diverges from recorded trajectory steps, tool name, or canonical arguments."""

    def __init__(self, drift_kind: str, message: str) -> None:
        self.drift_kind = drift_kind  # "STEP_MISSING" | "TOOL_DRIFT" | "ARGS_DRIFT"
        super().__init__(f"[{drift_kind}] {message}")


class TrajectoryRecorder:
    """Intercepts live tool calls and records canonical interactions into a TrajectoryCassette."""

    def __init__(
        self,
        run_id: str,
        live_tools: dict[str, Callable[[dict[str, Any]], Any]],
    ) -> None:
        self.live_tools = live_tools
        self.cassette = TrajectoryCassette(run_id=run_id)

    def call(self, step_idx: int, tool_name: str, args: dict[str, Any]) -> ToolInteraction:
        """Execute live_tools[tool_name] with volatile keys stripped, capture result or exception
        into a ToolInteraction (ok=True/False), append to self.cassette.steps, and return it.
        """
        # TODO(Kata): Implement live tool call recording into TrajectoryCassette.
        raise NotImplementedError("TODO(Kata): implement TrajectoryRecorder.call")


class MockReplayEngine:
    """Offline zero-side-effect replay engine with strict step, tool-name, and argument-drift detection."""

    def __init__(self, cassette: TrajectoryCassette) -> None:
        self.cassette = cassette
        self._by_step: dict[int, ToolInteraction] = {st.step_idx: st for st in cassette.steps}
        self.replayed_count = 0

    def replay_call(self, step_idx: int, tool_name: str, args: dict[str, Any]) -> ToolInteraction:
        """Deterministically return the recorded ToolInteraction without calling any real tool.

        Raise CassetteDriftError with:
        - 'STEP_MISSING' if step_idx was not recorded
        - 'TOOL_DRIFT' if recorded.tool_name != tool_name
        - 'ARGS_DRIFT' if canonical_args_hash(args) != recorded.args_hash
        Increment self.replayed_count on exact hit.
        """
        # TODO(Kata): Implement strict offline mock replay and drift classification.
        raise NotImplementedError("TODO(Kata): implement MockReplayEngine.replay_call")


def summarize_failure_taxonomy(cassettes: Sequence[TrajectoryCassette]) -> list[tuple[str, int]]:
    """Count non-None failure_tag values across cassettes, sorted by (-count, tag)."""
    # TODO(Kata): Implement Failure Taxonomy Pareto frequency summary.
    raise NotImplementedError("TODO(Kata): implement summarize_failure_taxonomy")
```

## `test_correctness.py`

```python
"""Correctness test suite for trajectory-replay Kata."""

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
CassetteDriftError = MOD.CassetteDriftError
MockReplayEngine = MOD.MockReplayEngine
TrajectoryCassette = MOD.TrajectoryCassette
TrajectoryRecorder = MOD.TrajectoryRecorder
canonical_args_hash = MOD.canonical_args_hash
summarize_failure_taxonomy = MOD.summarize_failure_taxonomy


class TestTrajectoryReplay(unittest.TestCase):
    def test_canonical_args_hash_strips_volatile_keys_and_ignores_key_order(self):
        h1 = canonical_args_hash({"q": "auth", "limit": 5, "request_id": "req-1", "timestamp": 100})
        h2 = canonical_args_hash({"limit": 5, "q": "auth", "trace_id": "tr-9", "timestamp": 999})
        h3 = canonical_args_hash({"q": "billing", "limit": 5})
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_record_serialize_and_zero_side_effect_replay(self):
        side_effects = {"calls": 0}

        def charge_refund(args):
            side_effects["calls"] += 1
            return {"refunded": args["order_id"], "usd": args["usd"]}

        rec = TrajectoryRecorder("run-replay-1", {"refund": charge_refund})
        i1 = rec.call(1, "refund", {"order_id": "ord-7", "usd": 20, "request_id": "r1"})
        self.assertTrue(i1.ok)
        self.assertEqual(side_effects["calls"], 1)

        # Roundtrip through JSON cassette on disk/memory
        loaded = TrajectoryCassette.from_json(rec.cassette.to_json())
        engine = MockReplayEngine(loaded)
        replayed = engine.replay_call(1, "refund", {"usd": 20, "order_id": "ord-7", "timestamp": 123456})
        self.assertEqual(replayed.result, {"refunded": "ord-7", "usd": 20})
        self.assertEqual(engine.replayed_count, 1)
        # Critical invariant: live tool was NEVER called again!
        self.assertEqual(side_effects["calls"], 1)

    def test_replay_engine_detects_step_tool_and_args_drift(self):
        rec = TrajectoryRecorder("run-drift", {"search": lambda a: f"hits:{a['q']}"})
        rec.call(1, "search", {"q": "kv_cache"})
        engine = MockReplayEngine(rec.cassette)

        with self.assertRaises(CassetteDriftError) as c_step:
            engine.replay_call(2, "search", {"q": "kv_cache"})
        self.assertEqual(c_step.exception.drift_kind, "STEP_MISSING")

        with self.assertRaises(CassetteDriftError) as c_tool:
            engine.replay_call(1, "delete_file", {"q": "kv_cache"})
        self.assertEqual(c_tool.exception.drift_kind, "TOOL_DRIFT")

        with self.assertRaises(CassetteDriftError) as c_args:
            engine.replay_call(1, "search", {"q": "different_query"})
        self.assertEqual(c_args.exception.drift_kind, "ARGS_DRIFT")

    def test_failure_taxonomy_pareto_summary(self):
        cassettes = [
            TrajectoryCassette("r1", failure_tag="retrieval_miss"),
            TrajectoryCassette("r2", failure_tag="arg_schema_error"),
            TrajectoryCassette("r3", failure_tag="retrieval_miss"),
            TrajectoryCassette("r4", failure_tag=None),
            TrajectoryCassette("r5", failure_tag="arg_schema_error"),
            TrajectoryCassette("r6", failure_tag="retrieval_miss"),
            TrajectoryCassette("r7", failure_tag="tool_loop"),
        ]
        summary = summarize_failure_taxonomy(cassettes)
        self.assertEqual(summary, [("retrieval_miss", 3), ("arg_schema_error", 2), ("tool_loop", 1)])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for trajectory-replay.

Run with:
    python scripts/run-labs.py --node trajectory-replay --mode bugs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_volatile_metadata_false_miss() -> None:
    print("=== Drill 1: Volatile request_id/timestamp Breaking Naive Replay vs Canonical Hash ===")
    a1 = {"query": "oom_bug", "request_id": "req-001", "timestamp": 1700000001}
    a2 = {"query": "oom_bug", "request_id": "req-999", "timestamp": 1700009999}
    assert a1 != a2
    print("[BUG] Naive dict equality treated identical tool calls with new request_id/timestamp as a MISS!")

    rec = solution.TrajectoryRecorder("run-vol", {"search": lambda a: [f"doc:{a['query']}"]})
    rec.call(1, "search", a1)
    engine = solution.MockReplayEngine(rec.cassette)
    hit = engine.replay_call(1, "search", a2)
    assert hit.result == ["doc:oom_bug"]
    print(f"[FIX] Canonical hash matched offline replay with 0 live calls -> {hit.result}\n")


def drill_2_refactor_drift_detection_and_pareto_taxonomy() -> None:
    print("=== Drill 2: Silent Refactor Drift Caught Offline & Failure Taxonomy Pareto ===")
    live_calls = 0

    def dangerous_refund(a):
        nonlocal live_calls
        live_calls += 1
        return {"refunded": a["amount"]}

    rec = solution.TrajectoryRecorder("run-prod-77", {"issue_refund": dangerous_refund})
    rec.call(1, "issue_refund", {"amount": 50})
    rec.cassette.failure_tag = "compaction_constraint_loss"

    engine = solution.MockReplayEngine(rec.cassette)
    try:
        # Simulated buggy refactor accidentally doubled refund amount from 50 to 100!
        engine.replay_call(1, "issue_refund", {"amount": 100})
        raise AssertionError("Should have raised ARGS_DRIFT")
    except solution.CassetteDriftError as exc:
        assert exc.drift_kind == "ARGS_DRIFT" and live_calls == 1
        print(f"[FIX] Offline replay caught refactored amount bug before prod (live_calls={live_calls}): {exc}")

    pareto = solution.summarize_failure_taxonomy(
        [
            rec.cassette,
            solution.TrajectoryCassette("r2", failure_tag="retrieval_miss"),
            solution.TrajectoryCassette("r3", failure_tag="retrieval_miss"),
        ]
    )
    assert pareto[0] == ("retrieval_miss", 2)
    print(f"[FIX] Failure Taxonomy Pareto prioritizes top infra root cause first: {pareto}")


if __name__ == "__main__":
    drill_1_volatile_metadata_false_miss()
    drill_2_refactor_drift_detection_and_pareto_taxonomy()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: Tool Recorder, Deterministic Offline Mock Replay, Drift Detection & Failure Taxonomy."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

VOLATILE_KEYS = frozenset({"request_id", "timestamp", "trace_id"})


def canonical_args_hash(args: dict[str, Any]) -> str:
    """Strip volatile metadata keys and hash canonical sorted JSON to a 16-hex-char digest."""
    cleaned = {k: v for k, v in args.items() if k not in VOLATILE_KEYS}
    blob = json.dumps(cleaned, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class ToolInteraction:
    step_idx: int
    tool_name: str
    args: dict[str, Any]
    args_hash: str
    result: Any
    ok: bool = True


@dataclass
class TrajectoryCassette:
    run_id: str
    steps: list[ToolInteraction] = field(default_factory=list)
    failure_tag: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "TrajectoryCassette":
        data = json.loads(raw)
        steps = [ToolInteraction(**item) for item in data.get("steps", [])]
        return cls(run_id=data["run_id"], steps=steps, failure_tag=data.get("failure_tag"))


class CassetteDriftError(KeyError):
    """Raised when offline replay diverges from recorded trajectory steps, tool name, or canonical arguments."""

    def __init__(self, drift_kind: str, message: str) -> None:
        self.drift_kind = drift_kind  # "STEP_MISSING" | "TOOL_DRIFT" | "ARGS_DRIFT"
        super().__init__(f"[{drift_kind}] {message}")


class TrajectoryRecorder:
    """Intercepts live tool calls and records canonical interactions into a TrajectoryCassette."""

    def __init__(
        self,
        run_id: str,
        live_tools: dict[str, Callable[[dict[str, Any]], Any]],
    ) -> None:
        self.live_tools = live_tools
        self.cassette = TrajectoryCassette(run_id=run_id)

    def call(self, step_idx: int, tool_name: str, args: dict[str, Any]) -> ToolInteraction:
        if tool_name not in self.live_tools:
            raise KeyError(f"Unknown live tool: {tool_name}")
        ahash = canonical_args_hash(args)
        cleaned_args = {k: v for k, v in args.items() if k not in VOLATILE_KEYS}
        try:
            res = self.live_tools[tool_name](cleaned_args)
            interaction = ToolInteraction(
                step_idx=step_idx,
                tool_name=tool_name,
                args=cleaned_args,
                args_hash=ahash,
                result=res,
                ok=True,
            )
        except Exception as exc:
            interaction = ToolInteraction(
                step_idx=step_idx,
                tool_name=tool_name,
                args=cleaned_args,
                args_hash=ahash,
                result=f"{type(exc).__name__}: {exc}",
                ok=False,
            )
        self.cassette.steps.append(interaction)
        return interaction


class MockReplayEngine:
    """Offline zero-side-effect replay engine with strict step, tool-name, and argument-drift detection."""

    def __init__(self, cassette: TrajectoryCassette) -> None:
        self.cassette = cassette
        self._by_step: dict[int, ToolInteraction] = {st.step_idx: st for st in cassette.steps}
        self.replayed_count = 0

    def replay_call(self, step_idx: int, tool_name: str, args: dict[str, Any]) -> ToolInteraction:
        recorded = self._by_step.get(step_idx)
        if recorded is None:
            raise CassetteDriftError("STEP_MISSING", f"No recorded interaction at step {step_idx}")
        if recorded.tool_name != tool_name:
            raise CassetteDriftError(
                "TOOL_DRIFT",
                f"Step {step_idx} expected tool '{recorded.tool_name}', got '{tool_name}'",
            )
        actual_hash = canonical_args_hash(args)
        if actual_hash != recorded.args_hash:
            raise CassetteDriftError(
                "ARGS_DRIFT",
                f"Step {step_idx} args drift for '{tool_name}': expected {recorded.args_hash}, got {actual_hash}",
            )
        self.replayed_count += 1
        return recorded


def summarize_failure_taxonomy(cassettes: Sequence[TrajectoryCassette]) -> list[tuple[str, int]]:
    """Aggregate non-None failure_tag values into a descending Pareto list [(tag, count), ...]."""
    counts = Counter(c.failure_tag for c in cassettes if c.failure_tag)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))
```

</details>
