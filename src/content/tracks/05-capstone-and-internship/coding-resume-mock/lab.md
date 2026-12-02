---
noteTitle: 动手实验代码
order: 1
---

# 手撕代码与实习模拟 · 动手实验代码

## Lab · AI/Agent Infra 高频面试手撕四件套 (`coding-resume-mock`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node coding-resume-mock` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，限时 25 分钟闭卷补全四大面试高频原语：
     - **Online Softmax (1D / 2D)**（FlashAttention 核心数值稳定递推）；
     - **LRU Prefix Block Cache**（`OrderedDict` $O(1)$ 最长前缀块命中与淘汰）；
     - **Token-Bucket Rate Limiter**（单调时钟限流与突发容量封顶）；
     - **Async Bounded Retry Runner**（`Semaphore` 置于重试循环内、超时控制、指数退避与严禁吞掉 `CancelledError`）；
  3. 反复运行 `python scripts/run-labs.py --node coding-resume-mock` 直到全部测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node coding-resume-mock --mode bugs`，观察 `exp(1000)` 溢出、锁内退避堵死健康请求与墙钟回拨三大高频挂科点；
  5. 参考实现位于 `solution.py`。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): High-Frequency AI / Agent Infra Live-Coding Kata Bundle.

Four high-frequency interview primitives to implement from scratch:
  1. Online Softmax 1D / 2D (numerically stable running-max streaming pass)
  2. LRU Prefix Block Cache (O(1) OrderedDict prefix block caching & LRU eviction)
  3. Token-Bucket Rate Limiter (monotonic clock refill capped at burst capacity)
  4. Async Bounded Retry Runner (Semaphore INSIDE retry loop + timeout + CancelledError propagation)

Run:
    python scripts/run-labs.py --node coding-resume-mock
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from typing import Awaitable, Callable, Sequence, TypeVar

T = TypeVar("T")


def online_softmax_1d(xs: Sequence[float]) -> list[float]:
    """Compute numerically stable Online Softmax over a 1D sequence.

    Requirements:
    - Raise `ValueError` on empty input.
    - First streaming pass computes running `(m, d)`:
        m_new = max(m, x)
        d = d * exp(m - m_new) + exp(x - m_new)
        m = m_new
    - Second pass emits `[exp(x - m) / d for x in xs]`.
    - Must NEVER overflow on large logits such as `[10000.0, 10001.0, 9999.0]`.
    """
    raise NotImplementedError("TODO: implement online_softmax_1d")


def online_softmax_2d(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Apply `online_softmax_1d` independently along each row (last axis) of a 2D matrix."""
    raise NotImplementedError("TODO: implement online_softmax_2d")


class LRUPrefixBlockCache:
    """O(1) OrderedDict-backed LRU cache for chained prefix token blocks."""

    def __init__(self, capacity_blocks: int, block_size: int = 4) -> None:
        if capacity_blocks <= 0 or block_size <= 0:
            raise ValueError("capacity_blocks and block_size must be positive")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self._store: OrderedDict[tuple[int, ...], int] = OrderedDict()
        self.evictions = 0

    def _prefix_keys(self, tokens: Sequence[int]) -> list[tuple[int, ...]]:
        """Return cumulative block-aligned prefix keys: `tuple(tokens[:k*block_size])`."""
        n_blocks = len(tokens) // self.block_size
        return [tuple(tokens[: (i + 1) * self.block_size]) for i in range(n_blocks)]

    def match_prefix(self, tokens: Sequence[int]) -> int:
        """Return longest contiguous cached prefix length in tokens, promoting hit blocks to MRU.

        Walk cumulative prefix keys from block 1 upward; stop at the first miss.
        For every hit key, call `self._store.move_to_end(key)`.
        """
        raise NotImplementedError("TODO: implement LRUPrefixBlockCache.match_prefix")

    def put_prefix(self, tokens: Sequence[int]) -> int:
        """Insert/refresh all full prefix blocks for `tokens`, evicting LRU blocks on overflow.

        Requirements:
        - Walk `_prefix_keys(tokens)` in order.
        - If key already exists, refresh recency (`move_to_end`).
        - If inserting a new key would exceed `capacity_blocks`, evict the oldest block
          (`popitem(last=False)`) and increment `self.evictions` (and local return counter).
        - Return number of evictions triggered by this call.
        """
        raise NotImplementedError("TODO: implement LRUPrefixBlockCache.put_prefix")


class TokenBucketLimiter:
    """Deterministic Token-Bucket rate limiter using an injectable monotonic clock."""

    def __init__(
        self,
        rate_per_sec: float,
        capacity: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate_per_sec = rate_per_sec
        self.capacity = capacity
        self._clock = clock
        self._tokens = float(capacity)
        self._last_ts = self._clock()

    def allow(self, cost: float = 1.0) -> bool:
        """Refill elapsed tokens (clamped to `capacity`, immune to negative dt) and try consuming `cost`.

        Requirements:
        - Raise `ValueError` if `cost < 0`.
        - Compute `now = self._clock()`. Only advance when `now > self._last_ts`:
          `dt = now - self._last_ts`, `self._tokens = min(self.capacity, self._tokens + dt * self.rate_per_sec)`,
          and `self._last_ts = now` (ignoring backwards clock jumps without moving `_last_ts` back!).
        - If `self._tokens >= cost`: deduct `cost` and return `True`; otherwise leave tokens unchanged and return `False`.
        """
        raise NotImplementedError("TODO: implement TokenBucketLimiter.allow")


async def run_bounded_retries(
    task_factories: Sequence[Callable[[], Awaitable[T]]],
    max_concurrency: int,
    timeout_s: float,
    max_retries: int = 2,
    base_backoff_s: float = 0.01,
) -> list[T]:
    """Run async tasks with bounded concurrency, per-attempt timeout, backoff retries & cancel safety.

    Requirements:
    - Validate `max_concurrency >= 1`, `timeout_s > 0`, `max_retries >= 0`.
    - Create `sem = asyncio.Semaphore(max_concurrency)`.
    - CRITICAL INVARIANT: `async with sem:` MUST wrap ONLY the single attempt
      (`await asyncio.wait_for(factory(), timeout=timeout_s)`), NEVER the backoff sleep!
    - CRITICAL INVARIANT: Explicitly re-raise `asyncio.CancelledError` without retrying.
    - On other `Exception`s (including `asyncio.TimeoutError`): retry up to `max_retries` times
      with exponential backoff `await asyncio.sleep(base_backoff_s * (2 ** attempt))` OUTSIDE `sem`.
      Re-raise on final failed attempt.
    - Preserve input order in the returned list via `asyncio.gather(...)`.
    """
    raise NotImplementedError("TODO: implement run_bounded_retries")
```

## `test_correctness.py`

```python
import asyncio
import importlib
import math
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

TARGET = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
online_softmax_1d = TARGET.online_softmax_1d
online_softmax_2d = TARGET.online_softmax_2d
LRUPrefixBlockCache = TARGET.LRUPrefixBlockCache
TokenBucketLimiter = TARGET.TokenBucketLimiter
run_bounded_retries = TARGET.run_bounded_retries


class TestCodingResumeMockBundle(unittest.TestCase):
    def test_online_softmax_1d_and_2d_numerical_stability(self):
        # Huge shifted logits would overflow naive math.exp(x)
        xs = [10000.0, 10001.0, 9999.0]
        probs = online_softmax_1d(xs)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        ref_raw = [math.exp(-1.0), math.exp(0.0), math.exp(-2.0)]
        ref_z = sum(ref_raw)
        for p, r in zip(probs, [v / ref_z for v in ref_raw]):
            self.assertAlmostEqual(p, r, places=9)

        mat = online_softmax_2d([[1000.0, 1000.0], [-5000.0, -4999.0]])
        self.assertAlmostEqual(mat[0][0], 0.5, places=9)
        self.assertAlmostEqual(sum(mat[1]), 1.0, places=9)
        self.assertGreater(mat[1][1], mat[1][0])

    def test_lru_prefix_block_cache_hits_and_evicts_oldest(self):
        cache = LRUPrefixBlockCache(capacity_blocks=3, block_size=2)
        cache.put_prefix([1, 2, 3, 4])  # inserts (1,2) and (1,2,3,4) -> size 2
        cache.put_prefix([9, 9])        # inserts (9,9) -> size 3 (full)
        # Touch (1,2) -> now MRU order is (1,2,3,4), (9,9), (1,2)
        self.assertEqual(cache.match_prefix([1, 2, 99, 99]), 2)
        # Inserting (7,8) must evict LRU (1,2,3,4) and keep (1,2) & (9,9)!
        ev = cache.put_prefix([7, 8])
        self.assertEqual(ev, 1)
        self.assertEqual(cache.match_prefix([1, 2, 3, 4]), 2)
        self.assertEqual(cache.match_prefix([9, 9]), 2)
        self.assertEqual(cache.match_prefix([7, 8]), 2)

    def test_token_bucket_rate_limiter_with_fake_clock(self):
        now = [10.0]
        bucket = TokenBucketLimiter(rate_per_sec=5.0, capacity=2.0, clock=lambda: now[0])
        self.assertTrue(bucket.allow(1.0))
        self.assertTrue(bucket.allow(1.0))
        self.assertFalse(bucket.allow(1.0))  # exhausted
        # Clock jump backwards must never break, go negative, or rewind _last_ts
        now[0] = 8.0
        self.assertFalse(bucket.allow(1.0))
        # Advance by 0.25s past 10.0 -> +1.25 tokens (exact in IEEE-754 binary float)
        now[0] = 10.25
        self.assertTrue(bucket.allow(1.0))
        self.assertFalse(bucket.allow(1.0))
        # Large advance caps at capacity=2.0
        now[0] = 100.0
        self.assertTrue(bucket.allow(2.0))
        self.assertFalse(bucket.allow(0.1))

    def test_async_bounded_retries_bounds_concurrency_and_preserves_order(self):
        async def run():
            in_flight = 0
            peak = 0
            attempts = [0, 0, 0, 0]

            def make_task(idx: int):
                async def _work() -> int:
                    nonlocal in_flight, peak
                    in_flight += 1
                    peak = max(peak, in_flight)
                    try:
                        attempts[idx] += 1
                        await asyncio.sleep(0.01)
                        if idx == 1 and attempts[idx] == 1:
                            raise RuntimeError("transient_error")
                        return idx * 10
                    finally:
                        in_flight -= 1

                return _work

            res = await run_bounded_retries(
                [make_task(i) for i in range(4)],
                max_concurrency=2,
                timeout_s=0.2,
                max_retries=2,
                base_backoff_s=0.005,
            )
            self.assertEqual(res, [0, 10, 20, 30])
            self.assertLessEqual(peak, 2)
            self.assertEqual(attempts[1], 2)

        asyncio.run(run())

    def test_async_runner_releases_semaphore_during_backoff_and_propagates_cancel(self):
        async def run():
            # With max_concurrency=1, task 0 fails fast and backs off for 0.08s.
            # Task 1 MUST run and finish DURING task 0's backoff sleep!
            events: list[str] = []
            t0_calls = 0

            async def flaky_first() -> str:
                nonlocal t0_calls
                t0_calls += 1
                if t0_calls == 1:
                    events.append("t0_fail")
                    raise ValueError("retry_me")
                events.append("t0_ok")
                return "A"

            async def fast_second() -> str:
                events.append("t1_ok")
                return "B"

            out = await run_bounded_retries(
                [flaky_first, fast_second],
                max_concurrency=1,
                timeout_s=0.2,
                max_retries=1,
                base_backoff_s=0.06,
            )
            self.assertEqual(out, ["A", "B"])
            self.assertEqual(events, ["t0_fail", "t1_ok", "t0_ok"])

            # Verify CancelledError is strictly propagated, not swallowed as a retryable error
            started = asyncio.Event()

            async def hang():
                started.set()
                await asyncio.sleep(5.0)
                return "never"

            task = asyncio.create_task(
                run_bounded_retries([hang], max_concurrency=1, timeout_s=2.0, max_retries=3)
            )
            waiter = asyncio.create_task(started.wait())
            done, pending = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                if p is waiter:
                    p.cancel()
            if task in done:
                await task
                self.fail("Task finished before cancellation could be tested")
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`coding-resume-mock`).

Demonstrates 3 high-frequency interview failure modes against `solution.py`:
  1. Naive `exp(x)` softmax crashes with OverflowError on large logits [1000.0, 1001.0].
  2. Holding `asyncio.Semaphore` OUTSIDE backoff sleep stalls healthy concurrent tasks.
  3. Wall-clock backwards jump breaks naive token-bucket math (negative tokens!).
"""

from __future__ import annotations

import asyncio
import math
from solution import TokenBucketLimiter, online_softmax_1d, run_bounded_retries


def drill_1_naive_softmax_overflow() -> None:
    xs = [1000.0, 1001.0, 999.0]
    overflowed = False
    try:
        _ = [math.exp(x) for x in xs]
    except OverflowError:
        overflowed = True
    assert overflowed
    stable = online_softmax_1d(xs)
    assert abs(sum(stable) - 1.0) < 1e-9
    print(f"[BUG 1 REPRODUCED] Naive exp(1000) raised OverflowError; online_softmax_1d={ [round(p, 4) for p in stable] }")


def drill_2_semaphore_held_during_backoff_stalls_healthy_tasks() -> None:
    async def run() -> None:
        sem = asyncio.Semaphore(1)
        buggy_order: list[str] = []
        calls = 0

        async def buggy_t0():
            nonlocal calls
            async with sem:  # BUG: Semaphore held across retry backoff sleep!
                for attempt in range(2):
                    calls += 1
                    if attempt == 0:
                        buggy_order.append("t0_fail")
                        await asyncio.sleep(0.04)  # Hogging the only slot!
                    else:
                        buggy_order.append("t0_ok")
                        return

        async def buggy_t1():
            async with sem:
                buggy_order.append("t1_ok")

        await asyncio.gather(buggy_t0(), buggy_t1())
        assert buggy_order == ["t0_fail", "t0_ok", "t1_ok"]  # t1 starved until t0 finished backoff!

        # Contrast with solution.run_bounded_retries: t1 runs during t0's backoff!
        good_order: list[str] = []
        g_calls = 0

        async def good_t0():
            nonlocal g_calls
            g_calls += 1
            if g_calls == 1:
                good_order.append("t0_fail")
                raise RuntimeError("transient")
            good_order.append("t0_ok")
            return "A"

        async def good_t1():
            good_order.append("t1_ok")
            return "B"

        await run_bounded_retries([good_t0, good_t1], max_concurrency=1, timeout_s=0.2, max_retries=1, base_backoff_s=0.04)
        assert good_order == ["t0_fail", "t1_ok", "t0_ok"]
        print(
            f"[BUG 2 REPRODUCED] Sem-outside-retry starved healthy task ({buggy_order}) "
            f"vs Sem-inside-retry ({good_order})"
        )

    asyncio.run(run())


def drill_3_wall_clock_rollback_poisoning() -> None:
    # Buggy bucket without max(0.0, dt) lets NTP wall-clock rollback drain tokens negative!
    tokens = 2.0
    dt_bug = 95.0 - 100.0  # NTP stepped clock back by 5s
    tokens_buggy = min(2.0, tokens + dt_bug * 5.0)
    assert tokens_buggy < 0.0

    now = [100.0]
    safe = TokenBucketLimiter(rate_per_sec=5.0, capacity=2.0, clock=lambda: now[0])
    now[0] = 95.0
    assert safe.allow(1.0) is True
    print(
        f"[BUG 3 REPRODUCED] Unclamped clock jump drove tokens to {tokens_buggy:.1f} (blackhole outage); "
        f"monotonic-clamped TokenBucket remained healthy"
    )


if __name__ == "__main__":
    drill_1_naive_softmax_overflow()
    drill_2_semaphore_held_during_backoff_stalls_healthy_tasks()
    drill_3_wall_clock_rollback_poisoning()
    print("All 3 Live-Coding fault-injection drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): High-Frequency AI / Agent Infra Live-Coding Kata Bundle."""

from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from typing import Awaitable, Callable, Sequence, TypeVar

T = TypeVar("T")


def online_softmax_1d(xs: Sequence[float]) -> list[float]:
    if not xs:
        raise ValueError("Input sequence must be non-empty")
    m = -math.inf
    d = 0.0
    for x in xs:
        m_new = x if x > m else m
        d = d * math.exp(m - m_new) + math.exp(x - m_new)
        m = m_new
    return [math.exp(x - m) / d for x in xs]


def online_softmax_2d(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    if not matrix:
        raise ValueError("Matrix must be non-empty")
    return [online_softmax_1d(row) for row in matrix]


class LRUPrefixBlockCache:
    """O(1) OrderedDict-backed LRU cache for chained prefix token blocks."""

    def __init__(self, capacity_blocks: int, block_size: int = 4) -> None:
        if capacity_blocks <= 0 or block_size <= 0:
            raise ValueError("capacity_blocks and block_size must be positive")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self._store: OrderedDict[tuple[int, ...], int] = OrderedDict()
        self.evictions = 0

    def _prefix_keys(self, tokens: Sequence[int]) -> list[tuple[int, ...]]:
        n_blocks = len(tokens) // self.block_size
        return [tuple(tokens[: (i + 1) * self.block_size]) for i in range(n_blocks)]

    def match_prefix(self, tokens: Sequence[int]) -> int:
        matched_blocks = 0
        for key in self._prefix_keys(tokens):
            if key not in self._store:
                break
            self._store.move_to_end(key)
            matched_blocks += 1
        return matched_blocks * self.block_size

    def put_prefix(self, tokens: Sequence[int]) -> int:
        evicted_here = 0
        for key in self._prefix_keys(tokens):
            if key in self._store:
                self._store.move_to_end(key)
                continue
            if len(self._store) >= self.capacity_blocks:
                self._store.popitem(last=False)
                self.evictions += 1
                evicted_here += 1
            self._store[key] = 1
        return evicted_here


class TokenBucketLimiter:
    """Deterministic Token-Bucket rate limiter using an injectable monotonic clock."""

    def __init__(
        self,
        rate_per_sec: float,
        capacity: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate_per_sec = rate_per_sec
        self.capacity = capacity
        self._clock = clock
        self._tokens = float(capacity)
        self._last_ts = self._clock()

    def allow(self, cost: float = 1.0) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        now = self._clock()
        if now > self._last_ts:
            dt = now - self._last_ts
            self._tokens = min(self.capacity, self._tokens + dt * self.rate_per_sec)
            self._last_ts = now
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False


async def run_bounded_retries(
    task_factories: Sequence[Callable[[], Awaitable[T]]],
    max_concurrency: int,
    timeout_s: float,
    max_retries: int = 2,
    base_backoff_s: float = 0.01,
) -> list[T]:
    if max_concurrency < 1 or timeout_s <= 0 or max_retries < 0:
        raise ValueError("Invalid concurrency, timeout, or retries")
    sem = asyncio.Semaphore(max_concurrency)

    async def _run_one(factory: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(max_retries + 1):
            try:
                async with sem:
                    return await asyncio.wait_for(factory(), timeout=timeout_s)
            except asyncio.CancelledError:
                raise
            except Exception:
                if attempt == max_retries:
                    raise
                await asyncio.sleep(base_backoff_s * (2**attempt))
        raise AssertionError("Unreachable")

    return list(await asyncio.gather(*(_run_one(fn) for fn in task_factories)))
```

</details>
