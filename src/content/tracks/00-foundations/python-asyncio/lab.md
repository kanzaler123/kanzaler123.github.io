---
noteTitle: 动手实验代码
order: 1
---

# Python 异步并发模型 · 动手实验代码

## Lab Kata · Python 异步并发调度器 (`python-asyncio`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（含 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：5 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `bugs.py`：真实故障注入演练（信号量内退避饥饿 + 误吞 `CancelledError`）

## Red → Green → Refactor 通关流程

```bash
## 1. 先跑一遍确认起手为 RED [TODO]
python scripts/run-labs.py --node python-asyncio

## 2. 编辑 ./labs/exercise.py，补全 run_bounded_tasks() 与 measure_event_loop_lag()
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node python-asyncio

## 4. 演练真实线上故障并观察现象
python scripts/run-labs.py --node python-asyncio --mode bugs

## 5. 参考标准答案验证
python scripts/run-labs.py --node python-asyncio --mode solution --no-record
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：Semaphore 与退避重试的嵌套顺序</summary>

一定要把 `await asyncio.sleep(backoff)` 写在 `async with sem:` **外面**！否则失败任务在空等退避期间会继续霸占信号量槽位，导致其他健康任务被迫排队饿死（`test_retry_recovers_and_releases_semaphore_during_backoff` 会专门卡住这一点）。

</details>

<details>
<summary>提示 2：精确处理 `CancelledError` 与超时</summary>

Python 3.8+ 中 `asyncio.CancelledError` 继承自 `BaseException` 而非 `Exception`，而 `asyncio.TimeoutError`（3.11 起等同内置 `TimeoutError`）继承自 `Exception`。因此写：
```python
except asyncio.CancelledError:
    raise
except Exception as exc:
    ...
```
既能重试超时与业务异常，又绝不会误吞上游取消信号。

</details>

<details>
<summary>提示 3：Event Loop Lag 探针的启动时序</summary>

在 `measure_event_loop_lag` 里，先用 `asyncio.create_task(_probe())` 启动后台探针，用 `asyncio.Event` + 一次 `await asyncio.sleep(probe_interval_s)` 确保探针已经挂入定时器队列后再 `await coro`，并在 `finally` 中通知探针退出并 `await probe_task`，避免遗留悬空任务。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: Bounded Async Scheduler & Event Loop Lag Probe.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node python-asyncio
Compare with reference solution:
    python scripts/run-labs.py --node python-asyncio --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node python-asyncio --mode bugs
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass
class TaskResult:
    task_id: str
    ok: bool
    value: Any = None
    error: str | None = None
    attempts: int = 0


async def run_bounded_tasks(
    tasks: list[tuple[str, Callable[[], Awaitable[Any]]]],
    *,
    max_concurrency: int = 8,
    timeout_s: float = 0.2,
    max_retries: int = 2,
    backoff_base_s: float = 0.01,
) -> list[TaskResult]:
    """Execute async jobs with semaphore backpressure, per-attempt timeout & retries.

    Requirements:
    1. Validate `max_concurrency >= 1` and `max_retries >= 0` (raise ValueError otherwise).
    2. Limit concurrent in-flight attempts to `max_concurrency` using `asyncio.Semaphore`.
    3. Enforce `timeout_s` per attempt via `asyncio.wait_for(fn(), timeout=timeout_s)`.
    4. Retry up to `max_retries` times on `Exception` (including `TimeoutError`) with
       exponential backoff `backoff_base_s * (2 ** (attempts - 1))` **OUTSIDE** the Semaphore!
    5. NEVER swallow `asyncio.CancelledError` — re-raise it immediately.
    6. Return `list[TaskResult]` in the exact same order as `tasks`.
    """
    # TODO(Kata): Implement bounded semaphore scheduling, per-attempt timeout,
    # exponential backoff outside the semaphore, and transparent cancellation.
    raise NotImplementedError("TODO(Kata): implement run_bounded_tasks()")


async def measure_event_loop_lag(
    coro: Awaitable[Any],
    *,
    probe_interval_s: float = 0.01,
) -> float:
    """Measure the maximum event loop lag (in milliseconds) while `coro` executes.

    Hint:
    - Spawn a background probe task that loops until a stop Event is set:
      record `t0 = time.perf_counter()`, `await asyncio.sleep(probe_interval_s)`,
      compute `lag_ms = max(0.0, (time.perf_counter() - t0 - probe_interval_s) * 1000.0)`,
      and track the maximum.
    - Let the probe start ticking before awaiting `coro`, then clean up in `finally`.
    """
    # TODO(Kata): Implement the background Event Loop Lag probe.
    raise NotImplementedError("TODO(Kata): implement measure_event_loop_lag()")
```

## `test_correctness.py`

```python
import asyncio
import importlib
import os
import time
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
run_bounded_tasks = mod.run_bounded_tasks
measure_event_loop_lag = mod.measure_event_loop_lag


class TestAsyncScheduler(unittest.TestCase):
    def test_concurrency_limit_and_order_preserved(self):
        in_flight = 0
        peak = 0

        async def _run():
            nonlocal in_flight, peak

            def make_job(idx: int):
                async def job():
                    nonlocal in_flight, peak
                    in_flight += 1
                    peak = max(peak, in_flight)
                    await asyncio.sleep(0.01 + (idx % 3) * 0.004)
                    in_flight -= 1
                    return idx * 10

                return job

            tasks = [(f"t{i}", make_job(i)) for i in range(25)]
            res = await run_bounded_tasks(tasks, max_concurrency=5, timeout_s=0.5)
            self.assertEqual(len(res), 25)
            self.assertEqual([r.task_id for r in res], [f"t{i}" for i in range(25)])
            self.assertEqual([r.value for r in res], [i * 10 for i in range(25)])
            self.assertTrue(all(r.ok for r in res))
            self.assertLessEqual(peak, 5)
            self.assertGreaterEqual(peak, 2)

        asyncio.run(_run())

    def test_retry_recovers_and_releases_semaphore_during_backoff(self):
        calls = {"flaky": 0}
        events: list[str] = []

        async def _run():
            async def flaky():
                calls["flaky"] += 1
                if calls["flaky"] == 1:
                    events.append("flaky_fail_1")
                    raise RuntimeError("transient 503")
                events.append("flaky_ok")
                return "recovered"

            async def fast():
                events.append("fast_ok")
                return "fast"

            # max_concurrency=1 with long backoff (0.12s): if flaky releases semaphore
            # during backoff sleep, `fast` MUST finish before `flaky` retries!
            res = await run_bounded_tasks(
                [("flaky", flaky), ("fast", fast)],
                max_concurrency=1,
                max_retries=2,
                backoff_base_s=0.12,
                timeout_s=0.5,
            )
            self.assertTrue(res[0].ok and res[0].value == "recovered")
            self.assertEqual(res[0].attempts, 2)
            self.assertTrue(res[1].ok and res[1].value == "fast")
            self.assertEqual(
                events[:2],
                ["flaky_fail_1", "fast_ok"],
                "Backoff sleep must run OUTSIDE `async with sem:` so fast tasks are not starved!",
            )

        asyncio.run(_run())

    def test_timeout_and_cancellation_propagates(self):
        async def _run():
            async def slow():
                await asyncio.sleep(1.0)
                return "late"

            res = await run_bounded_tasks([("slow", slow)], timeout_s=0.02, max_retries=0)
            self.assertFalse(res[0].ok)
            self.assertIn("TimeoutError", res[0].error or "")
            self.assertEqual(res[0].attempts, 1)

            async def cancel_target():
                await asyncio.sleep(2.0)

            task = asyncio.create_task(run_bounded_tasks([("c", cancel_target)], timeout_s=5.0))
            await asyncio.sleep(0.015)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(_run())

    def test_invalid_arguments_raise_value_error(self):
        async def _noop():
            return 1

        async def _run():
            with self.assertRaises(ValueError):
                await run_bounded_tasks([("a", _noop)], max_concurrency=0)
            with self.assertRaises(ValueError):
                await run_bounded_tasks([("a", _noop)], max_retries=-1)

        asyncio.run(_run())

    def test_event_loop_lag_detects_sync_block_vs_to_thread(self):
        async def _run():
            async def sync_blocker():
                time.sleep(0.07)

            async def offloaded_blocker():
                await asyncio.to_thread(time.sleep, 0.07)

            lag_bad = await measure_event_loop_lag(sync_blocker(), probe_interval_s=0.01)
            lag_good = await measure_event_loop_lag(offloaded_blocker(), probe_interval_s=0.01)
            self.assertGreater(lag_bad, 35.0)
            self.assertLess(lag_good, lag_bad * 0.6)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `python-asyncio`.

Demonstrates two classic production asyncio bugs and contrasts them with fixed behavior:
  1. Sleeping (retry backoff) INSIDE `asyncio.Semaphore` -> starves concurrency slots.
  2. Swallowing `asyncio.CancelledError` via `except BaseException:` -> leaks zombie work.

Run directly:
    python scripts/run-labs.py --node python-asyncio --mode bugs
"""

from __future__ import annotations

import asyncio
import time


async def drill_backoff_inside_semaphore() -> None:
    print("=== [Bug 1] Retry backoff sleep INSIDE asyncio.Semaphore ===")
    sem_bad = asyncio.Semaphore(1)
    sem_good = asyncio.Semaphore(1)
    order_bad: list[str] = []
    order_good: list[str] = []

    async def worker(name: str, fail_once: bool, sem: asyncio.Semaphore, order: list[str], buggy: bool) -> None:
        failed = False
        if buggy:
            # BUG: wrapping the entire retry loop inside `async with sem:` holds the slot during backoff!
            async with sem:
                while True:
                    if fail_once and not failed:
                        failed = True
                        order.append(f"{name}:fail")
                        await asyncio.sleep(0.12)
                        continue
                    await asyncio.sleep(0.01)
                    order.append(f"{name}:done")
                    return
        else:
            # FIX: acquire the semaphore per attempt and sleep backoff OUTSIDE `async with sem:`!
            while True:
                need_backoff = False
                async with sem:
                    if fail_once and not failed:
                        failed = True
                        order.append(f"{name}:fail")
                        need_backoff = True
                    else:
                        await asyncio.sleep(0.01)
                        order.append(f"{name}:done")
                        return
                if need_backoff:
                    await asyncio.sleep(0.12)

    t0 = time.perf_counter()
    await asyncio.gather(
        worker("flaky", True, sem_bad, order_bad, buggy=True),
        worker("healthy", False, sem_bad, order_bad, buggy=True),
    )
    bad_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    await asyncio.gather(
        worker("flaky", True, sem_good, order_good, buggy=False),
        worker("healthy", False, sem_good, order_good, buggy=False),
    )
    good_ms = (time.perf_counter() - t0) * 1000

    print(f"  BUGGY order={order_bad} ({bad_ms:.1f} ms) <- healthy starved behind flaky's backoff!")
    print(f"  FIXED order={order_good} ({good_ms:.1f} ms) <- healthy ran immediately during backoff!\n")
    assert order_bad == ["flaky:fail", "flaky:done", "healthy:done"]
    assert order_good == ["flaky:fail", "healthy:done", "flaky:done"]


async def drill_swallowing_cancelled_error() -> None:
    print("=== [Bug 2] Swallowing asyncio.CancelledError via bare `except BaseException:` ===")
    leaked_ticks = 0

    async def buggy_task() -> str:
        nonlocal leaked_ticks
        for _ in range(3):
            try:
                await asyncio.sleep(0.05)
            except BaseException:
                # BUG: swallows CancelledError (which inherits from BaseException in Python 3.8+)!
                leaked_ticks += 1
        return "survived_cancel_and_kept_billing_llm!"

    async def clean_task() -> str:
        try:
            await asyncio.sleep(0.5)
            return "unreachable"
        except asyncio.CancelledError:
            # FIX: clean up resources, then ALWAYS re-raise CancelledError.
            raise

    t_bad = asyncio.create_task(buggy_task())
    await asyncio.sleep(0.01)
    t_bad.cancel()
    res_bad = await t_bad
    print(f"  BUGGY task result={res_bad!r} (swallowed cancel {leaked_ticks}x -> zombie token spend!)")
    assert leaked_ticks >= 1

    t_good = asyncio.create_task(clean_task())
    await asyncio.sleep(0.01)
    t_good.cancel()
    cancelled_cleanly = False
    try:
        await t_good
    except asyncio.CancelledError:
        cancelled_cleanly = True
    print(f"  FIXED task cancelled cleanly={cancelled_cleanly} -> immediate resource release!")
    assert cancelled_cleanly


async def main() -> None:
    await drill_backoff_inside_semaphore()
    await drill_swallowing_cancelled_error()
    print("\nAll python-asyncio fault-injection drills observed and verified.")


if __name__ == "__main__":
    asyncio.run(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: Bounded Async Scheduler & Event Loop Lag Probe."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass
class TaskResult:
    task_id: str
    ok: bool
    value: Any = None
    error: str | None = None
    attempts: int = 0


async def run_bounded_tasks(
    tasks: list[tuple[str, Callable[[], Awaitable[Any]]]],
    *,
    max_concurrency: int = 8,
    timeout_s: float = 0.2,
    max_retries: int = 2,
    backoff_base_s: float = 0.01,
) -> list[TaskResult]:
    """Execute async jobs with semaphore backpressure, per-attempt timeout & retries.

    Key engineering invariants:
    1. Acquire Semaphore only around the actual attempt (NOT around backoff sleep!).
    2. Enforce `timeout_s` per attempt inside the Semaphore.
    3. Never swallow `asyncio.CancelledError`; let cancellation propagate immediately.
    4. Preserve input task ordering in the returned list.
    """
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    sem = asyncio.Semaphore(max_concurrency)

    async def _worker(task_id: str, fn: Callable[[], Awaitable[Any]]) -> TaskResult:
        attempts = 0
        last_err = ""
        while attempts <= max_retries:
            attempts += 1
            try:
                async with sem:
                    val = await asyncio.wait_for(fn(), timeout=timeout_s)
                    return TaskResult(task_id=task_id, ok=True, value=val, attempts=attempts)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempts <= max_retries:
                    # Backoff MUST happen outside `async with sem:` so idle retry waits
                    # do not starve healthy tasks waiting for concurrency slots.
                    await asyncio.sleep(backoff_base_s * (2 ** (attempts - 1)))
        return TaskResult(task_id=task_id, ok=False, error=last_err, attempts=attempts)

    coros = [_worker(tid, fn) for tid, fn in tasks]
    return list(await asyncio.gather(*coros))


async def measure_event_loop_lag(
    coro: Awaitable[Any],
    *,
    probe_interval_s: float = 0.01,
) -> float:
    """Measure the maximum event loop lag (in milliseconds) while `coro` executes.

    A background probe repeatedly sleeps for `probe_interval_s` and computes:
        lag_ms = max(0.0, (actual_elapsed - probe_interval_s) * 1000.0)
    Blocking the main thread (e.g. `time.sleep`) stalls the probe and spikes lag_ms.
    """
    if probe_interval_s <= 0:
        raise ValueError("probe_interval_s must be > 0")

    max_lag_ms = 0.0
    stop = asyncio.Event()
    started = asyncio.Event()

    async def _probe() -> None:
        nonlocal max_lag_ms
        started.set()
        while not stop.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(probe_interval_s)
            lag_ms = max(0.0, (time.perf_counter() - t0 - probe_interval_s) * 1000.0)
            if lag_ms > max_lag_ms:
                max_lag_ms = lag_ms

    probe_task = asyncio.create_task(_probe())
    try:
        await started.wait()
        await asyncio.sleep(probe_interval_s)  # Let probe arm at least one timer tick
        await coro
    finally:
        stop.set()
        await probe_task

    return max_lag_ms
```

</details>
