---
noteTitle: 动手实验代码
order: 1
---

# 多 Agent 异步编排 · 动手实验代码

## Lab · 异步多 Agent Supervisor-Worker 并发编排 (`multi-agent-orch`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ `asyncio` 标准库，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node multi-agent-orch`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `SharedBudgetPool.charge` 与 `SupervisorOrchestrator.run`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node multi-agent-orch --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node multi-agent-orch --mode bugs`

## 实验目标
1. 用全局 `asyncio.Semaphore` 控制并发上限并追踪真实峰值并发度，防上游 429 限流雪崩。
2. 为每个子 Worker 分配独立局部上下文并将过程写入 `artifact_store`，杜绝上下文串扰。
3. 实现单分支 `asyncio.timeout`、协程安全共享预算池与 Quorum 部分失败优雅降级。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: Async Supervisor-Worker Multi-Agent Orchestrator.

Implement the TODO(Kata) methods below, then verify with:
    python scripts/run-labs.py --node multi-agent-orch
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class TaskBrief:
    subtask_id: str
    objective: str
    timeout_s: float = 1.0
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkerOutcome:
    subtask_id: str
    ok: bool
    summary: str = ""
    artifact_ref: str = ""
    tokens_used: int = 0
    error: str | None = None
    elapsed_ms: float = 0.0


@dataclass
class OrchestrationReport:
    status: str  # "COMPLETED" | "FAILED_BELOW_QUORUM"
    degraded: bool
    total_tokens: int
    max_observed_concurrency: int
    succeeded: list[WorkerOutcome]
    failed: list[WorkerOutcome]


class BudgetExceededError(RuntimeError):
    """Raised when concurrent workers attempt to spend beyond the shared token budget."""


class SharedBudgetPool:
    """Coroutine-safe atomic shared token budget pool across concurrent workers."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self.used_tokens = 0
        self._lock = asyncio.Lock()

    async def charge(self, tokens: int) -> None:
        """Atomically check and add tokens under self._lock; raise BudgetExceededError if over max_tokens."""
        # TODO(Kata): Implement coroutine-safe shared budget charging.
        raise NotImplementedError("TODO(Kata): implement SharedBudgetPool.charge")


WorkerFn = Callable[[TaskBrief, list[str]], Awaitable[tuple[str, int]]]


class SupervisorOrchestrator:
    """Fan-out/Fan-in orchestrator with global Semaphore backpressure, context isolation, and partial-failure resilience."""

    def __init__(
        self,
        worker_fn: WorkerFn,
        *,
        max_concurrency: int = 3,
        token_budget: int = 5000,
        min_quorum: float = 0.6,
    ) -> None:
        self.worker_fn = worker_fn
        self.max_concurrency = max_concurrency
        self.min_quorum = min_quorum
        self._sem = asyncio.Semaphore(max_concurrency)
        self.budget = SharedBudgetPool(token_budget)
        self.artifact_store: dict[str, list[str]] = {}
        self._active = 0
        self._peak = 0

    async def run(self, briefs: list[TaskBrief]) -> OrchestrationReport:
        """Fan out all briefs concurrently and collect into an OrchestrationReport.

        Requirements:
        1. Enforce global max_concurrency via self._sem and track max_observed_concurrency.
        2. Give every worker a fresh isolated local_context list and persist it in self.artifact_store[ref] on success.
        3. Enforce per-branch brief.timeout_s via asyncio.timeout without cancelling healthy siblings.
        4. Charge worker token usage against self.budget; isolate TimeoutError/BudgetExceededError/Exception into failed outcomes.
        5. Compute status='COMPLETED' when len(succeeded)/len(briefs) >= min_quorum else 'FAILED_BELOW_QUORUM',
           and set degraded=(len(failed) > 0).
        """
        # TODO(Kata): Implement fan-out/fan-in orchestration with Semaphore, isolation, timeout & quorum.
        raise NotImplementedError("TODO(Kata): implement SupervisorOrchestrator.run")
```

## `test_correctness.py`

```python
"""Correctness test suite for multi-agent-orch Kata."""

from __future__ import annotations

import asyncio
import importlib
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
BudgetExceededError = MOD.BudgetExceededError
SharedBudgetPool = MOD.SharedBudgetPool
SupervisorOrchestrator = MOD.SupervisorOrchestrator
TaskBrief = MOD.TaskBrief


class TestMultiAgentOrchestrator(unittest.TestCase):
    def test_shared_budget_pool_blocks_overspend(self):
        async def _run():
            pool = SharedBudgetPool(max_tokens=100)
            await pool.charge(60)
            self.assertEqual(pool.used_tokens, 60)
            with self.assertRaises(BudgetExceededError):
                await pool.charge(50)
            self.assertEqual(pool.used_tokens, 60)

        asyncio.run(_run())

    def test_semaphore_caps_concurrency_and_isolates_worker_contexts(self):
        async def worker(brief: TaskBrief, ctx: list[str]) -> tuple[str, int]:
            # Each worker must start with only its own objective, never sibling mutations
            self.assertEqual(len(ctx), 1)
            ctx.append(f"private_note_{brief.subtask_id}")
            await asyncio.sleep(0.03)
            self.assertEqual(ctx[-1], f"private_note_{brief.subtask_id}")
            return f"done:{brief.subtask_id}", 100

        async def _run():
            briefs = [TaskBrief(f"w{i}", f"Analyze module {i}", timeout_s=1.0) for i in range(6)]
            orch = SupervisorOrchestrator(worker, max_concurrency=2, token_budget=1000, min_quorum=1.0)
            report = await orch.run(briefs)
            self.assertEqual(report.status, "COMPLETED")
            self.assertFalse(report.degraded)
            self.assertLessEqual(report.max_observed_concurrency, 2)
            self.assertEqual(len(report.succeeded), 6)
            self.assertEqual(report.total_tokens, 600)
            for out in report.succeeded:
                self.assertIn(out.artifact_ref, orch.artifact_store)

        asyncio.run(_run())

    def test_partial_failure_timeout_and_exception_preserve_healthy_branches(self):
        async def mixed_worker(brief: TaskBrief, ctx: list[str]) -> tuple[str, int]:
            if brief.subtask_id == "slow":
                await asyncio.sleep(0.5)
                return "too late", 100
            if brief.subtask_id == "crash":
                raise RuntimeError("503 upstream failure")
            await asyncio.sleep(0.01)
            ctx.append("ok")
            return f"summary:{brief.subtask_id}", 120

        async def _run():
            briefs = [
                TaskBrief("ok1", "Repo A", timeout_s=0.5),
                TaskBrief("ok2", "Repo B", timeout_s=0.5),
                TaskBrief("ok3", "Repo C", timeout_s=0.5),
                TaskBrief("slow", "Hung repo", timeout_s=0.05),
                TaskBrief("crash", "Flaky repo", timeout_s=0.5),
            ]
            orch = SupervisorOrchestrator(mixed_worker, max_concurrency=4, token_budget=2000, min_quorum=0.6)
            report = await orch.run(briefs)
            self.assertEqual(report.status, "COMPLETED")
            self.assertTrue(report.degraded)
            self.assertEqual({o.subtask_id for o in report.succeeded}, {"ok1", "ok2", "ok3"})
            self.assertEqual({o.subtask_id for o in report.failed}, {"slow", "crash"})

        asyncio.run(_run())

    def test_below_quorum_marks_failed_and_budget_breach_stops_excess(self):
        async def pricey_worker(brief: TaskBrief, _ctx: list[str]) -> tuple[str, int]:
            await asyncio.sleep(0.01)
            return f"res:{brief.subtask_id}", 400

        async def _run():
            briefs = [TaskBrief(f"t{i}", f"Task {i}", timeout_s=0.5) for i in range(4)]
            # Budget allows only 1 worker (400 <= 500), so 1/4 = 0.25 < min_quorum 0.6
            orch = SupervisorOrchestrator(pricey_worker, max_concurrency=4, token_budget=500, min_quorum=0.6)
            report = await orch.run(briefs)
            self.assertEqual(report.status, "FAILED_BELOW_QUORUM")
            self.assertEqual(len(report.succeeded), 1)
            self.assertEqual(len(report.failed), 3)
            self.assertLessEqual(report.total_tokens, 500)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for multi-agent-orch.

Run with:
    python scripts/run-labs.py --node multi-agent-orch --mode bugs
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


async def drill_1_gather_fail_fast_vs_partial_resilience() -> None:
    print("=== Drill 1: Bare asyncio.gather Wiping Out Healthy Siblings vs Isolated Fan-In ===")

    async def worker(brief: solution.TaskBrief, _ctx: list[str]) -> tuple[str, int]:
        await asyncio.sleep(0.01)
        if brief.subtask_id == "bad":
            raise RuntimeError("Upstream 429 rate limit")
        return f"valuable-work-{brief.subtask_id}", 150

    briefs = [solution.TaskBrief(f"good-{i}", f"Analyze {i}") for i in range(4)] + [
        solution.TaskBrief("bad", "Flaky endpoint")
    ]
    try:
        await asyncio.gather(*(worker(b, []) for b in briefs))
    except RuntimeError as exc:
        print(f"[BUG] Bare asyncio.gather crashed on 1 branch ({exc}), discarding all 4 completed branches!")

    orch = solution.SupervisorOrchestrator(worker, max_concurrency=2, token_budget=2000, min_quorum=0.6)
    rep = await orch.run(briefs)
    assert rep.status == "COMPLETED" and rep.degraded and len(rep.succeeded) == 4
    print(f"[FIX] SupervisorOrchestrator preserved {len(rep.succeeded)}/5 branches (peak_conc={rep.max_observed_concurrency}, status={rep.status}).\n")


async def drill_2_hung_worker_and_budget_guard() -> None:
    print("=== Drill 2: Hung Worker Tail-Latency Isolation & Shared Token Cap ===")

    async def mixed(brief: solution.TaskBrief, _ctx: list[str]) -> tuple[str, int]:
        if brief.subtask_id == "hung":
            await asyncio.sleep(5.0)
        await asyncio.sleep(0.01)
        return "ok", 300

    briefs = [
        solution.TaskBrief("a", "fast A", timeout_s=0.3),
        solution.TaskBrief("b", "fast B", timeout_s=0.3),
        solution.TaskBrief("hung", "stalled branch", timeout_s=0.05),
    ]
    orch = solution.SupervisorOrchestrator(mixed, max_concurrency=3, token_budget=700, min_quorum=0.6)
    rep = await orch.run(briefs)
    assert rep.status == "COMPLETED" and len(rep.succeeded) == 2 and rep.failed[0].subtask_id == "hung"
    print(f"[FIX] Hung branch isolated in {rep.failed[0].elapsed_ms}ms ({rep.failed[0].error}); total_tokens={rep.total_tokens} <= 700.")


if __name__ == "__main__":
    asyncio.run(drill_1_gather_fail_fast_vs_partial_resilience())
    asyncio.run(drill_2_hung_worker_and_budget_guard())
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: Async Supervisor-Worker Multi-Agent Orchestrator."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class TaskBrief:
    subtask_id: str
    objective: str
    timeout_s: float = 1.0
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkerOutcome:
    subtask_id: str
    ok: bool
    summary: str = ""
    artifact_ref: str = ""
    tokens_used: int = 0
    error: str | None = None
    elapsed_ms: float = 0.0


@dataclass
class OrchestrationReport:
    status: str  # "COMPLETED" | "FAILED_BELOW_QUORUM"
    degraded: bool
    total_tokens: int
    max_observed_concurrency: int
    succeeded: list[WorkerOutcome]
    failed: list[WorkerOutcome]


class BudgetExceededError(RuntimeError):
    """Raised when concurrent workers attempt to spend beyond the shared token budget."""


class SharedBudgetPool:
    """Coroutine-safe atomic shared token budget pool across concurrent workers."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self.used_tokens = 0
        self._lock = asyncio.Lock()

    async def charge(self, tokens: int) -> None:
        async with self._lock:
            if self.used_tokens + tokens > self.max_tokens:
                raise BudgetExceededError(
                    f"Shared budget exceeded: {self.used_tokens} + {tokens} > {self.max_tokens}"
                )
            self.used_tokens += tokens


WorkerFn = Callable[[TaskBrief, list[str]], Awaitable[tuple[str, int]]]


class SupervisorOrchestrator:
    """Fan-out/Fan-in orchestrator with global Semaphore backpressure, context isolation, and partial-failure resilience."""

    def __init__(
        self,
        worker_fn: WorkerFn,
        *,
        max_concurrency: int = 3,
        token_budget: int = 5000,
        min_quorum: float = 0.6,
    ) -> None:
        self.worker_fn = worker_fn
        self.max_concurrency = max_concurrency
        self.min_quorum = min_quorum
        self._sem = asyncio.Semaphore(max_concurrency)
        self.budget = SharedBudgetPool(token_budget)
        self.artifact_store: dict[str, list[str]] = {}
        self._active = 0
        self._peak = 0

    async def _run_branch(self, brief: TaskBrief) -> WorkerOutcome:
        t0 = time.perf_counter()
        # Isolated per-worker context list — never shared with supervisor or sibling workers
        local_context: list[str] = [f"OBJECTIVE: {brief.objective}"]
        try:
            async with asyncio.timeout(brief.timeout_s):
                async with self._sem:
                    self._active += 1
                    self._peak = max(self._peak, self._active)
                    try:
                        summary, tokens = await self.worker_fn(brief, local_context)
                    finally:
                        self._active -= 1
                await self.budget.charge(tokens)
            ref = f"artifact://{brief.subtask_id}"
            self.artifact_store[ref] = list(local_context)
            return WorkerOutcome(
                subtask_id=brief.subtask_id,
                ok=True,
                summary=summary,
                artifact_ref=ref,
                tokens_used=tokens,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except TimeoutError:
            return WorkerOutcome(
                subtask_id=brief.subtask_id,
                ok=False,
                error=f"Timeout after {brief.timeout_s}s",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return WorkerOutcome(
                subtask_id=brief.subtask_id,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    async def run(self, briefs: list[TaskBrief]) -> OrchestrationReport:
        self._active = 0
        self._peak = 0
        outcomes = await asyncio.gather(*(self._run_branch(b) for b in briefs))
        succeeded = [o for o in outcomes if o.ok]
        failed = [o for o in outcomes if not o.ok]
        ratio = len(succeeded) / max(1, len(briefs))
        status = "COMPLETED" if ratio >= self.min_quorum else "FAILED_BELOW_QUORUM"
        return OrchestrationReport(
            status=status,
            degraded=len(failed) > 0,
            total_tokens=self.budget.used_tokens,
            max_observed_concurrency=self._peak,
            succeeded=succeeded,
            failed=failed,
        )
```

</details>
