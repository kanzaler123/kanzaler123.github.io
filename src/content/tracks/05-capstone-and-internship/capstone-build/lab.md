---
noteTitle: 动手实验代码
order: 1
---

# 端到端融合项目落地 · 动手实验代码

## Lab · 端到端 Mini Agentic Serving 融合流水线 (`capstone-build`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node capstone-build` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，补全确定性前缀编译 `compile_stable_prefix`、带负载防热点的 `PrefixAwareRouter`、受限 JSON Schema 守卫 `validate_constrained_json` 与有界并发早拒流水线 `MiniAgenticServingPipeline`；
  3. 反复运行 `python scripts/run-labs.py --node capstone-build` 直到全部测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node capstone-build --mode bugs`，观察未排序工具定义破坏前缀、纯亲和热点打爆单节点以及缺少 `finally` 槽位泄漏三种生产事故；
  5. 参考实现位于 `solution.py`。

## 实验目标
1. 打通“上层上下文前缀稳定哈希 → 集群前缀感知与防热点路由 → 并发早拒准入 → 下游受限 JSON 校验”四段跨层契约。
2. 验证在后端抛异常、Schema 校验失败或外部取消协程时，并发计数与 Worker 负载槽位严格归零、零泄漏。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): End-to-End Mini Agentic Serving Pipeline.

Integrates:
  1. Deterministic prefix compilation (sorted tool schemas -> stable prefix hash)
  2. Prefix-aware + bounded-load anti-hotspot router
  3. Constrained JSON schema guard
  4. Bounded concurrency early-rejection admission controller with leak-proof cleanup

Run:
    python scripts/run-labs.py --node capstone-build
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Sequence


@dataclass
class WorkerState:
    """Simulated inference worker state."""

    worker_id: str
    capacity: int
    active_load: int = 0
    cached_prefixes: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ServingRequest:
    """Incoming Agentic Serving request."""

    req_id: str
    system_prompt: str
    tools: dict[str, str]
    user_query: str
    required_keys: tuple[str, ...]


@dataclass(frozen=True)
class ServingResponse:
    """Structured pipeline response with routing & admission telemetry."""

    req_id: str
    status: str  # "OK" | "REJECTED_OVERLOAD" | "SCHEMA_ERROR" | "BACKEND_ERROR"
    worker_id: str | None
    prefix_hash: str
    cache_hit: bool
    payload: dict | None
    error: str | None = None


def compile_stable_prefix(system_prompt: str, tools: dict[str, str]) -> tuple[str, str]:
    """Serialize static system prompt + key-sorted tools into `(prefix_text, prefix_hash)`.

    Requirements:
    - Tools MUST be serialized in deterministic sorted-key order (`json.dumps(tools, sort_keys=True)`)
      so equivalent tool dicts with different insertion orders yield identical hashes.
    - `prefix_text = f"[SYS]\\n{system_prompt}\\n[TOOLS]\\n{sorted_tools_json}\\n"`
    - `prefix_hash = sha256(prefix_text.encode("utf-8")).hexdigest()[:16]`
    """
    raise NotImplementedError("TODO: implement deterministic compile_stable_prefix")


class PrefixAwareRouter:
    """Prefix-affinity router with bounded-load anti-hotspot scoring.

    Scoring formula for eligible workers (`w.active_load < w.capacity`):
        hit = 1.0 if prefix_hash in w.cached_prefixes else 0.0
        score(w) = alpha * hit - beta * (w.active_load / w.capacity)

    Pick the eligible worker maximizing `score(w)` (tie-break by lowest `active_load`,
    then lexicographically smallest `worker_id`).
    """

    def __init__(
        self,
        workers: Sequence[WorkerState],
        alpha: float = 1.0,
        beta: float = 1.5,
    ) -> None:
        if not workers:
            raise ValueError("Router requires at least one worker")
        self.workers = list(workers)
        self.alpha = alpha
        self.beta = beta

    def route(self, prefix_hash: str) -> tuple[WorkerState | None, bool]:
        """Select best eligible worker and return `(worker, cache_hit)`.

        If all workers are at capacity (`active_load >= capacity`), return `(None, False)`.
        """
        raise NotImplementedError("TODO: implement anti-hotspot PrefixAwareRouter.route")


def validate_constrained_json(raw_output: str, required_keys: Sequence[str]) -> dict:
    """Parse `raw_output` as a strict JSON object and verify all `required_keys` are present.

    Requirements:
    - Parse via `json.loads(raw_output)`; raise `ValueError` on `JSONDecodeError`.
    - Must be a JSON object (`isinstance(obj, dict)`); raise `ValueError` otherwise.
    - Every key in `required_keys` must exist in `obj` with a non-None value (and if str,
      non-empty after `.strip()`); raise `ValueError` listing missing/empty keys otherwise.
    """
    raise NotImplementedError("TODO: implement strict validate_constrained_json")


BackendFn = Callable[[str, str, str], Awaitable[str]]


class MiniAgenticServingPipeline:
    """Bounded-concurrency Agentic Serving gateway combining routing, admission & JSON guard."""

    def __init__(
        self,
        router: PrefixAwareRouter,
        max_concurrent: int,
        backend_fn: BackendFn,
    ) -> None:
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.router = router
        self.max_concurrent = max_concurrent
        self.backend_fn = backend_fn
        self.in_flight = 0

    async def handle_request(self, req: ServingRequest) -> ServingResponse:
        """Process one serving request with early rejection and leak-proof cleanup.

        Requirements:
        1. Compile `(prefix_text, prefix_hash)` via `compile_stable_prefix`.
        2. Early-rejection admission check: if `self.in_flight >= self.max_concurrent`,
           return `ServingResponse(..., status="REJECTED_OVERLOAD", worker_id=None,
           cache_hit=False, payload=None, error="concurrency_limit")`.
        3. Call `worker, hit = self.router.route(prefix_hash)`. If `worker is None`,
           return `ServingResponse(..., status="REJECTED_OVERLOAD", worker_id=None,
           cache_hit=False, payload=None, error="workers_saturated")`.
        4. Increment `self.in_flight += 1` and `worker.active_load += 1`.
        5. Inside `try ... finally` (so slots are ALWAYS released even on cancellation/error!):
           - Invoke `raw = await self.backend_fn(worker.worker_id, full_prompt, prefix_hash)`
             where `full_prompt = f"{prefix_text}[USER]\\n{req.user_query}\\n"`.
           - Add `prefix_hash` to `worker.cached_prefixes` once backend finishes.
           - Validate with `validate_constrained_json(raw, req.required_keys)`:
             - On success -> return `status="OK"`, `payload=parsed`.
             - On `ValueError` -> return `status="SCHEMA_ERROR"`, `error=str(e)`.
           - On any other `Exception` (do NOT swallow `asyncio.CancelledError`!) ->
             return `status="BACKEND_ERROR"`, `error=str(e)`.
        """
        raise NotImplementedError("TODO: implement MiniAgenticServingPipeline.handle_request")
```

## `test_correctness.py`

```python
import asyncio
import importlib
import json
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

TARGET = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
WorkerState = TARGET.WorkerState
ServingRequest = TARGET.ServingRequest
compile_stable_prefix = TARGET.compile_stable_prefix
PrefixAwareRouter = TARGET.PrefixAwareRouter
validate_constrained_json = TARGET.validate_constrained_json
MiniAgenticServingPipeline = TARGET.MiniAgenticServingPipeline


class TestCapstoneServingPipeline(unittest.TestCase):
    def test_stable_prefix_ignores_tool_dict_insertion_order(self):
        p1, h1 = compile_stable_prefix("Be precise.", {"read": "r", "bash": "b", "edit": "e"})
        p2, h2 = compile_stable_prefix("Be precise.", {"edit": "e", "bash": "b", "read": "r"})
        self.assertEqual(p1, p2)
        self.assertEqual(h1, h2)

    def test_prefix_router_hits_cache_and_spills_hotspots(self):
        w0 = WorkerState("w0", capacity=4, active_load=0, cached_prefixes={"pfxA"})
        w1 = WorkerState("w1", capacity=4, active_load=0, cached_prefixes=set())
        router = PrefixAwareRouter([w0, w1], alpha=1.0, beta=1.5)

        # Moderate load (2/4 -> score 1.0 - 0.75 = 0.25 > 0.0): sticks to cached w0!
        w0.active_load = 2
        chosen, hit = router.route("pfxA")
        self.assertEqual(chosen.worker_id, "w0")
        self.assertTrue(hit)

        # Hotspot load (3/4 -> score 1.0 - 1.125 = -0.125 < 0.0): spills over to idle w1!
        w0.active_load = 3
        chosen2, hit2 = router.route("pfxA")
        self.assertEqual(chosen2.worker_id, "w1")
        self.assertFalse(hit2)

        # Full cluster returns (None, False)
        w0.active_load, w1.active_load = 4, 4
        self.assertEqual(router.route("pfxA"), (None, False))

    def test_constrained_json_guard(self):
        ok = validate_constrained_json('{"thought":"check","tool":"pytest"}', ("thought", "tool"))
        self.assertEqual(ok["tool"], "pytest")
        for bad in ("not json", '["list"]', '{"thought":"only"}', '{"thought":" ","tool":"x"}'):
            with self.assertRaises(ValueError):
                validate_constrained_json(bad, ("thought", "tool"))

    def test_end_to_end_pipeline_admission_cache_and_zero_slot_leak(self):
        async def run():
            workers = [WorkerState("w0", capacity=2), WorkerState("w1", capacity=2)]
            router = PrefixAwareRouter(workers)

            async def backend(wid: str, prompt: str, pfx: str) -> str:
                await asyncio.sleep(0.02)
                if "BAD_JSON" in prompt:
                    return "{broken"
                if "BOOM" in prompt:
                    raise RuntimeError("gpu_oom")
                return json.dumps({"thought": "ok", "tool": f"run_on_{wid}"})

            pipe = MiniAgenticServingPipeline(router, max_concurrent=2, backend_fn=backend)
            tools = {"bash": "run", "read": "open"}

            # 1) Cold request warms w0
            r1 = await pipe.handle_request(ServingRequest("r1", "SYS", tools, "q1", ("thought", "tool")))
            self.assertEqual(r1.status, "OK")
            self.assertFalse(r1.cache_hit)

            # 2) Warm follow-up hits the cached worker
            r2 = await pipe.handle_request(ServingRequest("r2", "SYS", tools, "q2", ("thought", "tool")))
            self.assertEqual(r2.status, "OK")
            self.assertTrue(r2.cache_hit)
            self.assertEqual(r2.worker_id, r1.worker_id)

            # 3) Burst 4 concurrent requests against max_concurrent=2 -> 2 accepted, 2 early-rejected
            burst = await asyncio.gather(
                pipe.handle_request(ServingRequest("b1", "SYS", tools, "q", ("thought", "tool"))),
                pipe.handle_request(ServingRequest("b2", "SYS", tools, "BAD_JSON", ("thought", "tool"))),
                pipe.handle_request(ServingRequest("b3", "SYS", tools, "q", ("thought", "tool"))),
                pipe.handle_request(ServingRequest("b4", "SYS", tools, "q", ("thought", "tool"))),
            )
            statuses = [b.status for b in burst]
            self.assertEqual(statuses.count("REJECTED_OVERLOAD"), 2)
            self.assertIn("SCHEMA_ERROR", statuses)
            self.assertIn("OK", statuses)

            # 4) Backend error handled cleanly without leaking slots
            r_err = await pipe.handle_request(ServingRequest("e1", "SYS", tools, "BOOM", ("thought", "tool")))
            self.assertEqual(r_err.status, "BACKEND_ERROR")
            self.assertEqual(pipe.in_flight, 0)
            self.assertTrue(all(w.active_load == 0 for w in workers))

        asyncio.run(run())

    def test_cancellation_releases_worker_load_and_inflight(self):
        async def run():
            w0 = WorkerState("w0", capacity=1)
            router = PrefixAwareRouter([w0])
            started = asyncio.Event()

            async def slow_backend(wid: str, prompt: str, pfx: str) -> str:
                started.set()
                await asyncio.sleep(5.0)
                return '{"thought":"late","tool":"x"}'

            pipe = MiniAgenticServingPipeline(router, max_concurrent=1, backend_fn=slow_backend)
            task = asyncio.create_task(
                pipe.handle_request(ServingRequest("c1", "SYS", {"a": "1"}, "slow", ("thought", "tool")))
            )
            waiter = asyncio.create_task(started.wait())
            done, pending = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                if p is waiter:
                    p.cancel()
            if task in done:
                await task  # Propagate NotImplementedError immediately in exercise mode!
                self.fail("Task finished before cancellation could be tested")
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(pipe.in_flight, 0)
            self.assertEqual(w0.active_load, 0)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`capstone-build`).

Demonstrates 3 real cross-layer Agentic Serving bugs against `solution.py`:
  1. Unsorted tool schema dict busts prefix hash across identical tool sets.
  2. Naive prefix-only routing (beta=0) pins 100% hotspot traffic onto w0 while w1 sits idle.
  3. Missing `finally` cleanup leaks active_load slots on schema/backend errors until cluster deadlocks.
"""

from __future__ import annotations

import hashlib
import json
from solution import PrefixAwareRouter, WorkerState, compile_stable_prefix


def drill_1_unsorted_tools_hash_drift() -> None:
    t1 = {"read": "r", "bash": "b"}
    t2 = {"bash": "b", "read": "r"}
    bad1 = hashlib.sha256(json.dumps(t1).encode()).hexdigest()[:16]
    bad2 = hashlib.sha256(json.dumps(t2).encode()).hexdigest()[:16]
    _, good1 = compile_stable_prefix("SYS", t1)
    _, good2 = compile_stable_prefix("SYS", t2)
    assert bad1 != bad2 and good1 == good2
    print(f"[BUG 1 REPRODUCED] Unsorted tools drifted hash ({bad1} != {bad2}); sorted stayed identical ({good1})")


def drill_2_hotspot_collapse_without_bounded_load() -> None:
    w0 = WorkerState("w0", capacity=4, active_load=3, cached_prefixes={"hot"})
    w1 = WorkerState("w1", capacity=4, active_load=0, cached_prefixes=set())
    naive_router = PrefixAwareRouter([w0, w1], alpha=1.0, beta=0.0)  # ignores load!
    bounded_router = PrefixAwareRouter([w0, w1], alpha=1.0, beta=1.5)
    naive_w, _ = naive_router.route("hot")
    bounded_w, _ = bounded_router.route("hot")
    assert naive_w.worker_id == "w0" and bounded_w.worker_id == "w1"
    print(
        f"[BUG 2 REPRODUCED] Pure affinity router (beta=0) overloaded {naive_w.worker_id} (3/4 -> 4/4); "
        f"bounded-load router spilled to idle {bounded_w.worker_id} (0/4)"
    )


def drill_3_missing_finally_slot_leak() -> None:
    w = WorkerState("w0", capacity=1)
    # Buggy handler increments active_load without try/finally
    w.active_load += 1
    try:
        raise ValueError("malformed_json")
    except ValueError:
        pass  # forgot to decrement w.active_load!
    router = PrefixAwareRouter([w])
    chosen, _ = router.route("any")
    assert chosen is None
    print("[BUG 3 REPRODUCED] Missing `finally` leaked worker slot (active_load=1/1 -> permanent REJECTED_OVERLOAD)")


if __name__ == "__main__":
    drill_1_unsorted_tools_hash_drift()
    drill_2_hotspot_collapse_without_bounded_load()
    drill_3_missing_finally_slot_leak()
    print("All 3 Capstone Serving Pipeline fault-injection drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): End-to-End Mini Agentic Serving Pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Sequence


@dataclass
class WorkerState:
    """Simulated inference worker state."""

    worker_id: str
    capacity: int
    active_load: int = 0
    cached_prefixes: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ServingRequest:
    """Incoming Agentic Serving request."""

    req_id: str
    system_prompt: str
    tools: dict[str, str]
    user_query: str
    required_keys: tuple[str, ...]


@dataclass(frozen=True)
class ServingResponse:
    """Structured pipeline response with routing & admission telemetry."""

    req_id: str
    status: str
    worker_id: str | None
    prefix_hash: str
    cache_hit: bool
    payload: dict | None
    error: str | None = None


def compile_stable_prefix(system_prompt: str, tools: dict[str, str]) -> tuple[str, str]:
    sorted_tools_json = json.dumps(tools, sort_keys=True, ensure_ascii=False)
    prefix_text = f"[SYS]\n{system_prompt}\n[TOOLS]\n{sorted_tools_json}\n"
    prefix_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:16]
    return prefix_text, prefix_hash


class PrefixAwareRouter:
    """Prefix-affinity router with bounded-load anti-hotspot scoring."""

    def __init__(
        self,
        workers: Sequence[WorkerState],
        alpha: float = 1.0,
        beta: float = 1.5,
    ) -> None:
        if not workers:
            raise ValueError("Router requires at least one worker")
        self.workers = list(workers)
        self.alpha = alpha
        self.beta = beta

    def route(self, prefix_hash: str) -> tuple[WorkerState | None, bool]:
        eligible = [w for w in self.workers if w.active_load < w.capacity]
        if not eligible:
            return None, False

        def key_fn(w: WorkerState) -> tuple[float, int, str]:
            hit = 1.0 if prefix_hash in w.cached_prefixes else 0.0
            score = self.alpha * hit - self.beta * (w.active_load / w.capacity)
            # We want highest score, then lowest active_load, then smallest worker_id
            return (-score, w.active_load, w.worker_id)

        best = min(eligible, key=key_fn)
        return best, (prefix_hash in best.cached_prefixes)


def validate_constrained_json(raw_output: str, required_keys: Sequence[str]) -> dict:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Constrained output must be a JSON object")
    missing = [
        k
        for k in required_keys
        if k not in parsed
        or parsed[k] is None
        or (isinstance(parsed[k], str) and not parsed[k].strip())
    ]
    if missing:
        raise ValueError(f"Missing or empty required keys: {missing}")
    return parsed


BackendFn = Callable[[str, str, str], Awaitable[str]]


class MiniAgenticServingPipeline:
    """Bounded-concurrency Agentic Serving gateway combining routing, admission & JSON guard."""

    def __init__(
        self,
        router: PrefixAwareRouter,
        max_concurrent: int,
        backend_fn: BackendFn,
    ) -> None:
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.router = router
        self.max_concurrent = max_concurrent
        self.backend_fn = backend_fn
        self.in_flight = 0

    async def handle_request(self, req: ServingRequest) -> ServingResponse:
        prefix_text, prefix_hash = compile_stable_prefix(req.system_prompt, req.tools)
        if self.in_flight >= self.max_concurrent:
            return ServingResponse(
                req_id=req.req_id,
                status="REJECTED_OVERLOAD",
                worker_id=None,
                prefix_hash=prefix_hash,
                cache_hit=False,
                payload=None,
                error="concurrency_limit",
            )
        worker, hit = self.router.route(prefix_hash)
        if worker is None:
            return ServingResponse(
                req_id=req.req_id,
                status="REJECTED_OVERLOAD",
                worker_id=None,
                prefix_hash=prefix_hash,
                cache_hit=False,
                payload=None,
                error="workers_saturated",
            )

        self.in_flight += 1
        worker.active_load += 1
        full_prompt = f"{prefix_text}[USER]\n{req.user_query}\n"
        try:
            raw = await self.backend_fn(worker.worker_id, full_prompt, prefix_hash)
            worker.cached_prefixes.add(prefix_hash)
            try:
                payload = validate_constrained_json(raw, req.required_keys)
            except ValueError as exc:
                return ServingResponse(
                    req_id=req.req_id,
                    status="SCHEMA_ERROR",
                    worker_id=worker.worker_id,
                    prefix_hash=prefix_hash,
                    cache_hit=hit,
                    payload=None,
                    error=str(exc),
                )
            return ServingResponse(
                req_id=req.req_id,
                status="OK",
                worker_id=worker.worker_id,
                prefix_hash=prefix_hash,
                cache_hit=hit,
                payload=payload,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ServingResponse(
                req_id=req.req_id,
                status="BACKEND_ERROR",
                worker_id=worker.worker_id,
                prefix_hash=prefix_hash,
                cache_hit=hit,
                payload=None,
                error=str(exc),
            )
        finally:
            worker.active_load -= 1
            self.in_flight -= 1
```

</details>
