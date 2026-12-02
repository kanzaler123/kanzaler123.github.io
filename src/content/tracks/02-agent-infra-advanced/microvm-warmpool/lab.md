---
noteTitle: 动手实验代码
order: 1
---

# MicroVM 沙箱与暖池 · 动手实验代码

## Lab · MicroVM 预热暖池管理与冷热启动 P95 仿真 (`microvm-warmpool`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ `asyncio` 标准库，无需 `/dev/kvm` 或 Docker）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node microvm-warmpool`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `percentile`、`estimate_pool_size`、`WarmPool` 与 `run_latency_comparison`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node microvm-warmpool --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node microvm-warmpool --mode bugs`

## 实验目标
1. 实现利特尔法则水位估算与异步补池的 `WarmPool` 管理器，做到命中暖池 $O(1)$ 毫秒级分配。
2. 严守多租户安全铁律：使用过的沙箱归还即销毁（`tainted=True, destroyed=True`），绝不复用脏实例。
3. 验证突发脉冲打空暖池时的平滑冷启降级，并量化对比 Cold vs Warm 的 P95 延迟加速比。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: Pre-Warmed MicroVM/Sandbox Pool Manager & Cold-vs-Warm P95 Simulation.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node microvm-warmpool
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class SandboxInstance:
    sandbox_id: str
    created_at: float
    from_warm_pool: bool = False
    destroyed: bool = False
    tainted: bool = False


class SimulatedVMBackend:
    """Fast deterministic async MicroVM backend simulating boot and teardown latency."""

    def __init__(self, *, boot_latency_s: float = 0.025, destroy_latency_s: float = 0.002) -> None:
        self.boot_latency_s = boot_latency_s
        self.destroy_latency_s = destroy_latency_s
        self._seq = 0
        self.boot_count = 0
        self.destroy_count = 0
        self.destroyed_ids: list[str] = []

    async def boot(self) -> SandboxInstance:
        await asyncio.sleep(self.boot_latency_s)
        self._seq += 1
        self.boot_count += 1
        return SandboxInstance(sandbox_id=f"vm-{self._seq:04d}", created_at=time.monotonic())

    async def destroy(self, inst: SandboxInstance) -> None:
        await asyncio.sleep(self.destroy_latency_s)
        inst.destroyed = True
        self.destroy_count += 1
        self.destroyed_ids.append(inst.sandbox_id)


def percentile(values: Sequence[float], p: float) -> float:
    """Compute nearest-rank percentile p in [0, 100], rounded to 2 decimals (0.0 for empty input)."""
    # TODO(Kata): Implement nearest-rank percentile computation.
    raise NotImplementedError("TODO(Kata): implement percentile")


def estimate_pool_size(arrival_rate_rps: float, boot_time_s: float, burst_buffer: int = 2) -> int:
    """Estimate warm pool target watermark using Little's Law: ceil(arrival_rate_rps * boot_time_s) + burst_buffer."""
    # TODO(Kata): Implement Little's Law warm pool sizing formula.
    raise NotImplementedError("TODO(Kata): implement estimate_pool_size")


class WarmPool:
    """Pre-warmed sandbox pool with async replenishment, burst fallback, and destroy-on-release isolation."""

    def __init__(
        self,
        backend: SimulatedVMBackend,
        *,
        target_size: int = 4,
        max_boot_concurrency: int = 4,
        max_idle_age_s: float = 60.0,
    ) -> None:
        self.backend = backend
        self.target_size = target_size
        self.max_idle_age_s = max_idle_age_s
        self._ready: asyncio.Queue[SandboxInstance] = asyncio.Queue(maxsize=target_size)
        self._boot_sem = asyncio.Semaphore(max_boot_concurrency)
        self._replenish_event = asyncio.Event()
        self._closed = False
        self._replenisher: asyncio.Task[None] | None = None
        self.pool_hits = 0
        self.cold_fallbacks = 0

    @property
    def ready_count(self) -> int:
        return self._ready.qsize()

    async def start(self) -> None:
        """Pre-warm target_size instances into self._ready and start background async replenisher."""
        # TODO(Kata): Boot initial warm instances and start background replenish loop.
        raise NotImplementedError("TODO(Kata): implement WarmPool.start")

    async def acquire(self) -> SandboxInstance:
        """Pop a fresh ready instance in O(1) (discarding stale instances older than max_idle_age_s),
        wake the replenisher, and increment pool_hits; if empty, fall back to backend.boot()
        under self._boot_sem and increment cold_fallbacks.
        """
        # TODO(Kata): Implement O(1) warm acquire with stale eviction and graceful cold fallback.
        raise NotImplementedError("TODO(Kata): implement WarmPool.acquire")

    async def release(self, inst: SandboxInstance) -> None:
        """Security invariant: mark inst.tainted=True and destroy it via backend.destroy(inst); NEVER reuse."""
        # TODO(Kata): Implement destroy-on-release isolation.
        raise NotImplementedError("TODO(Kata): implement WarmPool.release")

    async def close(self) -> None:
        """Stop background replenisher and destroy all remaining idle instances in self._ready."""
        # TODO(Kata): Implement graceful pool shutdown and idle VM cleanup.
        raise NotImplementedError("TODO(Kata): implement WarmPool.close")


async def run_latency_comparison(
    n_requests: int = 10,
    *,
    target_size: int = 6,
    boot_latency_s: float = 0.025,
) -> dict[str, Any]:
    """Compare cold on-demand boot P95 latency vs WarmPool acquire P95 latency.

    Return {'cold_p95_ms', 'warm_p95_ms', 'pool_hits', 'cold_fallbacks', 'speedup'}.
    """
    # TODO(Kata): Benchmark cold boots vs WarmPool hits and return P95 comparison summary.
    raise NotImplementedError("TODO(Kata): implement run_latency_comparison")
```

## `test_correctness.py`

```python
"""Correctness test suite for microvm-warmpool Kata."""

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
SimulatedVMBackend = MOD.SimulatedVMBackend
WarmPool = MOD.WarmPool
estimate_pool_size = MOD.estimate_pool_size
percentile = MOD.percentile
run_latency_comparison = MOD.run_latency_comparison


class TestMicroVMWarmPool(unittest.TestCase):
    def test_littles_law_sizing_and_percentile(self):
        self.assertEqual(estimate_pool_size(arrival_rate_rps=10.0, boot_time_s=0.5, burst_buffer=3), 8)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95), 50.0)
        self.assertEqual(percentile([], 95), 0.0)

    def test_warm_hit_destroy_on_release_and_replenish(self):
        async def _run():
            backend = SimulatedVMBackend(boot_latency_s=0.015, destroy_latency_s=0.001)
            pool = WarmPool(backend, target_size=3, max_boot_concurrency=3)
            await pool.start()
            self.assertEqual(pool.ready_count, 3)

            inst1 = await pool.acquire()
            self.assertTrue(inst1.from_warm_pool)
            self.assertEqual(pool.pool_hits, 1)
            await pool.release(inst1)
            self.assertTrue(inst1.tainted)
            self.assertTrue(inst1.destroyed)
            self.assertIn(inst1.sandbox_id, backend.destroyed_ids)

            # Wait briefly for async replenisher to restore target_size
            await asyncio.sleep(0.06)
            self.assertEqual(pool.ready_count, 3)

            # Next acquire MUST be a brand-new sandbox_id (zero reuse!)
            inst2 = await pool.acquire()
            self.assertNotEqual(inst2.sandbox_id, inst1.sandbox_id)
            await pool.release(inst2)
            await pool.close()
            self.assertEqual(pool.ready_count, 0)

        asyncio.run(_run())

    def test_burst_exceeding_watermark_gracefully_falls_back_to_cold_boot(self):
        async def _run():
            backend = SimulatedVMBackend(boot_latency_s=0.015, destroy_latency_s=0.001)
            pool = WarmPool(backend, target_size=2, max_boot_concurrency=4)
            await pool.start()

            # Burst of 5 simultaneous acquires > target_size=2
            leased = await asyncio.gather(*(pool.acquire() for _ in range(5)))
            self.assertEqual(len({x.sandbox_id for x in leased}), 5)
            self.assertEqual(pool.pool_hits, 2)
            self.assertEqual(pool.cold_fallbacks, 3)
            for inst in leased:
                await pool.release(inst)
            await pool.close()

        asyncio.run(_run())

    def test_latency_comparison_shows_warm_p95_drastically_beats_cold_p95(self):
        res = asyncio.run(run_latency_comparison(n_requests=8, target_size=6, boot_latency_s=0.03))
        self.assertGreater(res["cold_p95_ms"], 20.0)
        self.assertLess(res["warm_p95_ms"], res["cold_p95_ms"] * 0.5)
        self.assertGreaterEqual(res["pool_hits"], 6)
        self.assertGreater(res["speedup"], 2.0)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for microvm-warmpool.

Run with:
    python scripts/run-labs.py --node microvm-warmpool --mode bugs
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


async def drill_1_dirty_sandbox_reuse_vs_destroy_on_release() -> None:
    print("=== Drill 1: Cross-Tenant Leak via Dirty Sandbox Reuse vs Destroy-on-Release ===")
    # Naive pool bug: pushing a used sandbox back into the ready queue lets tenant B read tenant A's files!
    naive_pool_mem: list[dict[str, str]] = [{"id": "sbx-1", "tmp_secret": ""}]
    vm_a = naive_pool_mem.pop()
    vm_a["tmp_secret"] = "TENANT_A_JWT_SECRET"
    naive_pool_mem.append(vm_a)  # BUG: reused without destroy!
    vm_b = naive_pool_mem.pop()
    assert vm_b["tmp_secret"] == "TENANT_A_JWT_SECRET"
    print(f"[BUG] Reused sandbox leaked Tenant A data to Tenant B: {vm_b['tmp_secret']}")

    backend = solution.SimulatedVMBackend(boot_latency_s=0.01, destroy_latency_s=0.001)
    pool = solution.WarmPool(backend, target_size=2)
    await pool.start()
    inst_a = await pool.acquire()
    await pool.release(inst_a)
    inst_b = await pool.acquire()
    assert inst_a.destroyed and inst_a.tainted and inst_b.sandbox_id != inst_a.sandbox_id
    await pool.release(inst_b)
    await pool.close()
    print(f"[FIX] WarmPool destroyed {inst_a.sandbox_id} on release and issued clean {inst_b.sandbox_id}.\n")


async def drill_2_cold_tail_latency_and_burst_degradation() -> None:
    print("=== Drill 2: Cold-Start P95 Tail Latency vs WarmPool & Burst Fallback ===")
    comp = await solution.run_latency_comparison(n_requests=8, target_size=6, boot_latency_s=0.03)
    assert comp["warm_p95_ms"] < comp["cold_p95_ms"] * 0.5
    print(
        f"[FIX] Cold P95={comp['cold_p95_ms']}ms -> Warm P95={comp['warm_p95_ms']}ms "
        f"(speedup={comp['speedup']}x, hits={comp['pool_hits']}, fallbacks={comp['cold_fallbacks']})"
    )


if __name__ == "__main__":
    asyncio.run(drill_1_dirty_sandbox_reuse_vs_destroy_on_release())
    asyncio.run(drill_2_cold_tail_latency_and_burst_degradation())
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: Pre-Warmed MicroVM/Sandbox Pool Manager & Cold-vs-Warm P95 Simulation."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class SandboxInstance:
    sandbox_id: str
    created_at: float
    from_warm_pool: bool = False
    destroyed: bool = False
    tainted: bool = False


class SimulatedVMBackend:
    """Fast deterministic async MicroVM backend simulating boot and teardown latency."""

    def __init__(self, *, boot_latency_s: float = 0.025, destroy_latency_s: float = 0.002) -> None:
        self.boot_latency_s = boot_latency_s
        self.destroy_latency_s = destroy_latency_s
        self._seq = 0
        self.boot_count = 0
        self.destroy_count = 0
        self.destroyed_ids: list[str] = []

    async def boot(self) -> SandboxInstance:
        await asyncio.sleep(self.boot_latency_s)
        self._seq += 1
        self.boot_count += 1
        return SandboxInstance(sandbox_id=f"vm-{self._seq:04d}", created_at=time.monotonic())

    async def destroy(self, inst: SandboxInstance) -> None:
        await asyncio.sleep(self.destroy_latency_s)
        inst.destroyed = True
        self.destroy_count += 1
        self.destroyed_ids.append(inst.sandbox_id)


def percentile(values: Sequence[float], p: float) -> float:
    """Compute nearest-rank percentile p in [0, 100] (returns 0.0 for empty input)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(float(ordered[idx]), 2)


def estimate_pool_size(arrival_rate_rps: float, boot_time_s: float, burst_buffer: int = 2) -> int:
    """Estimate warm pool watermark using Little's Law: ceil(lambda * T_boot) + burst_buffer."""
    return math.ceil(max(0.0, arrival_rate_rps) * max(0.0, boot_time_s)) + max(0, burst_buffer)


class WarmPool:
    """Pre-warmed sandbox pool with async replenishment, burst fallback, and destroy-on-release isolation."""

    def __init__(
        self,
        backend: SimulatedVMBackend,
        *,
        target_size: int = 4,
        max_boot_concurrency: int = 4,
        max_idle_age_s: float = 60.0,
    ) -> None:
        self.backend = backend
        self.target_size = target_size
        self.max_idle_age_s = max_idle_age_s
        self._ready: asyncio.Queue[SandboxInstance] = asyncio.Queue(maxsize=target_size)
        self._boot_sem = asyncio.Semaphore(max_boot_concurrency)
        self._replenish_event = asyncio.Event()
        self._closed = False
        self._replenisher: asyncio.Task[None] | None = None
        self.pool_hits = 0
        self.cold_fallbacks = 0

    @property
    def ready_count(self) -> int:
        return self._ready.qsize()

    async def _boot_into_pool(self) -> None:
        async with self._boot_sem:
            if self._closed or self._ready.full():
                return
            inst = await self.backend.boot()
            inst.from_warm_pool = True
            if self._closed:
                await self.backend.destroy(inst)
                return
            try:
                self._ready.put_nowait(inst)
            except asyncio.QueueFull:
                await self.backend.destroy(inst)

    async def _replenish_loop(self) -> None:
        while not self._closed:
            deficit = self.target_size - self._ready.qsize()
            if deficit > 0:
                await asyncio.gather(*(self._boot_into_pool() for _ in range(deficit)))
            self._replenish_event.clear()
            try:
                await asyncio.wait_for(self._replenish_event.wait(), timeout=0.05)
            except TimeoutError:
                pass

    async def start(self) -> None:
        await asyncio.gather(*(self._boot_into_pool() for _ in range(self.target_size)))
        self._replenisher = asyncio.create_task(self._replenish_loop())

    async def acquire(self) -> SandboxInstance:
        while True:
            try:
                inst = self._ready.get_nowait()
                self._replenish_event.set()
                if time.monotonic() - inst.created_at > self.max_idle_age_s:
                    await self.backend.destroy(inst)
                    continue
                self.pool_hits += 1
                return inst
            except asyncio.QueueEmpty:
                self.cold_fallbacks += 1
                self._replenish_event.set()
                async with self._boot_sem:
                    inst = await self.backend.boot()
                    inst.from_warm_pool = False
                    return inst

    async def release(self, inst: SandboxInstance) -> None:
        """Security invariant: tainted sandboxes are NEVER returned to the pool; always destroy."""
        inst.tainted = True
        await self.backend.destroy(inst)

    async def close(self) -> None:
        self._closed = True
        self._replenish_event.set()
        if self._replenisher is not None:
            self._replenisher.cancel()
            await asyncio.gather(self._replenisher, return_exceptions=True)
            self._replenisher = None
        while not self._ready.empty():
            inst = self._ready.get_nowait()
            await self.backend.destroy(inst)


async def run_latency_comparison(
    n_requests: int = 10,
    *,
    target_size: int = 6,
    boot_latency_s: float = 0.025,
) -> dict[str, Any]:
    """Compare on-demand cold boot P95 latency against WarmPool acquire P95 latency."""
    cold_backend = SimulatedVMBackend(boot_latency_s=boot_latency_s, destroy_latency_s=0.001)
    cold_ms: list[float] = []
    for _ in range(n_requests):
        t0 = time.perf_counter()
        inst = await cold_backend.boot()
        cold_ms.append((time.perf_counter() - t0) * 1000.0)
        await cold_backend.destroy(inst)

    warm_backend = SimulatedVMBackend(boot_latency_s=boot_latency_s, destroy_latency_s=0.001)
    pool = WarmPool(warm_backend, target_size=target_size, max_boot_concurrency=target_size)
    await pool.start()
    warm_ms: list[float] = []
    try:
        for _ in range(n_requests):
            t0 = time.perf_counter()
            inst = await pool.acquire()
            warm_ms.append((time.perf_counter() - t0) * 1000.0)
            await pool.release(inst)
            await asyncio.sleep(boot_latency_s * 0.4)
    finally:
        hits = pool.pool_hits
        fallbacks = pool.cold_fallbacks
        await pool.close()

    cold_p95 = percentile(cold_ms, 95)
    warm_p95 = percentile(warm_ms, 95)
    speedup = round(cold_p95 / max(warm_p95, 0.05), 2)
    return {
        "cold_p95_ms": cold_p95,
        "warm_p95_ms": warm_p95,
        "pool_hits": hits,
        "cold_fallbacks": fallbacks,
        "speedup": speedup,
    }
```

</details>
