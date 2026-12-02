---
noteTitle: 动手实验代码
order: 1
---

# OTel 全链路追踪体系 · 动手实验代码

## Lab · OTel GenAI 嵌套 Span 追踪、缓存成本核算与瀑布图剖析 (`otel-tracing`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库 `contextvars`，零外部观测集群依赖）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node otel-tracing`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `format_traceparent`、`parse_traceparent`、`compute_llm_cost_summary`、`build_waterfall` 与 `GenAITracer`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node otel-tracing --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node otel-tracing --mode bugs`

## 实验目标
1. 基于 `contextvars.ContextVar` 实现异步并发零串树的嵌套 Span 追踪器与 W3C `traceparent` 跨进程传播。
2. 按 OTel GenAI 语义字段核算输入/缓存命中/输出 Token 与折扣后真实美元成本，量化暴露 Prefix Cache 退化。
3. 从原始 Span 列表重建嵌套耗时瀑布图（`depth`、`offset_ms`、`pct_of_total`）。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: OTel-GenAI Nested Span Tracer, Cost Accounting & Waterfall Breakdown.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node otel-tracing
"""

from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

_CURRENT_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("otel_trace_id", default=None)
_CURRENT_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("otel_span_id", default=None)


@dataclass
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ms: float
    end_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(max(0.0, self.end_ms - self.start_ms), 3)


def format_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    """Format a W3C traceparent header: '00-<trace_id>-<span_id>-<01|00>'."""
    # TODO(Kata): Format W3C traceparent string.
    raise NotImplementedError("TODO(Kata): implement format_traceparent")


def parse_traceparent(header: str) -> tuple[str, str]:
    """Parse W3C traceparent '00-<32hex>-<16hex>-<2hex>' -> (trace_id, parent_span_id), or raise ValueError."""
    # TODO(Kata): Validate and parse W3C traceparent header.
    raise NotImplementedError("TODO(Kata): implement parse_traceparent")


def compute_llm_cost_summary(
    spans: Sequence[SpanRecord],
    *,
    input_rate_per_1k: float = 0.003,
    cached_rate_per_1k: float = 0.0003,
    output_rate_per_1k: float = 0.015,
) -> dict[str, Any]:
    """Sum gen_ai.usage.{input_tokens, cache_read.input_tokens, output_tokens} across spans.

    Return dict with keys:
        input_tokens, cached_tokens, uncached_input_tokens, output_tokens, cache_hit_rate, total_cost_usd
    """
    # TODO(Kata): Compute cache-aware token and USD cost accounting.
    raise NotImplementedError("TODO(Kata): implement compute_llm_cost_summary")


def build_waterfall(spans: Sequence[SpanRecord], trace_id: str) -> list[dict[str, Any]]:
    """Build a pre-order tree waterfall breakdown for spans belonging to trace_id.

    Each row dict must contain:
        span_id, parent_span_id, name, depth, offset_ms, duration_ms, pct_of_total, status
    """
    # TODO(Kata): Reconstruct parent->child span tree ordered by start_ms with depth & latency pct.
    raise NotImplementedError("TODO(Kata): implement build_waterfall")


class GenAITracer:
    """ContextVars-isolated nested Span tracer supporting W3C traceparent propagation."""

    def __init__(self, clock_ms: Callable[[], float] | None = None) -> None:
        self._clock_ms = clock_ms or (lambda: time.perf_counter() * 1000.0)
        self.spans: list[SpanRecord] = []

    def inject_traceparent(self) -> dict[str, str]:
        """Return {'traceparent': ...} from active ContextVars, or {} when outside any span."""
        # TODO(Kata): Read active trace_id/span_id from ContextVars and format traceparent.
        raise NotImplementedError("TODO(Kata): implement GenAITracer.inject_traceparent")

    @contextmanager
    def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        *,
        remote_traceparent: str | None = None,
    ) -> Iterator[SpanRecord]:
        """Context manager that creates a nested SpanRecord using ContextVars (or remote_traceparent).

        Requirements:
        1. Inherit trace_id & parent_span_id from ContextVars (or parse remote_traceparent).
        2. Record start_ms/end_ms using self._clock_ms() and append finished SpanRecord to self.spans.
        3. On exception, mark status='ERROR', record error.type & error.message, and re-raise.
        4. Always reset ContextVar tokens in finally to prevent cross-request leakage.
        """
        # TODO(Kata): Implement nested span context manager with ContextVar propagation & error capture.
        raise NotImplementedError("TODO(Kata): implement GenAITracer.span")
```

## `test_correctness.py`

```python
"""Correctness test suite for otel-tracing Kata."""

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
GenAITracer = MOD.GenAITracer
build_waterfall = MOD.build_waterfall
compute_llm_cost_summary = MOD.compute_llm_cost_summary
format_traceparent = MOD.format_traceparent
parse_traceparent = MOD.parse_traceparent


class FakeClockMs:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def step(self, delta_ms: float) -> None:
        self.now += delta_ms


class TestOTelTracing(unittest.TestCase):
    def test_w3c_traceparent_roundtrip_and_validation(self):
        tid = "4bf92f3577b34da6a3ce929d0e0e4736"
        sid = "00f067aa0ba902b7"
        hdr = format_traceparent(tid, sid)
        self.assertEqual(hdr, f"00-{tid}-{sid}-01")
        self.assertEqual(parse_traceparent(hdr), (tid, sid))
        with self.assertRaises(ValueError):
            parse_traceparent("invalid-header")

    def test_nested_spans_remote_propagation_and_waterfall(self):
        clk = FakeClockMs(1000.0)
        tracer = GenAITracer(clock_ms=clk)

        with tracer.span("agent.run") as root:
            clk.step(10.0)
            with tracer.span("llm.chat") as llm:
                clk.step(50.0)
                llm.attributes.update(
                    {
                        "gen_ai.usage.input_tokens": 2000,
                        "gen_ai.usage.cache_read.input_tokens": 1600,
                        "gen_ai.usage.output_tokens": 200,
                    }
                )
            hdr = tracer.inject_traceparent()["traceparent"]
            # Simulate downstream MCP server attaching to the same trace via W3C traceparent
            with tracer.span("mcp.tool.exec", remote_traceparent=hdr):
                clk.step(40.0)

        # ContextVars must be cleanly reset outside root span
        self.assertEqual(tracer.inject_traceparent(), {})

        wf = build_waterfall(tracer.spans, root.trace_id)
        self.assertEqual([r["name"] for r in wf], ["agent.run", "llm.chat", "mcp.tool.exec"])
        self.assertEqual([r["depth"] for r in wf], [0, 1, 1])
        self.assertAlmostEqual(wf[0]["duration_ms"], 100.0, places=2)
        self.assertAlmostEqual(wf[1]["pct_of_total"], 50.0, places=2)
        self.assertAlmostEqual(wf[2]["pct_of_total"], 40.0, places=2)

        cost = compute_llm_cost_summary(tracer.spans)
        self.assertEqual(cost["input_tokens"], 2000)
        self.assertEqual(cost["cached_tokens"], 1600)
        self.assertEqual(cost["uncached_input_tokens"], 400)
        self.assertAlmostEqual(cost["cache_hit_rate"], 0.8, places=4)
        # 0.4 * 0.003 + 1.6 * 0.0003 + 0.2 * 0.015 = 0.0012 + 0.00048 + 0.003 = 0.00468
        self.assertAlmostEqual(cost["total_cost_usd"], 0.00468, places=6)

    def test_error_span_marks_status_and_reraises(self):
        tracer = GenAITracer()
        with self.assertRaises(KeyError):
            with tracer.span("tool.bad"):
                raise KeyError("missing_key")
        self.assertEqual(len(tracer.spans), 1)
        self.assertEqual(tracer.spans[0].status, "ERROR")
        self.assertEqual(tracer.spans[0].attributes["error.type"], "KeyError")

    def test_async_concurrent_tasks_preserve_isolated_parents(self):
        tracer = GenAITracer()

        async def branch(name: str, delay: float) -> str:
            with tracer.span(f"worker.{name}") as parent:
                await asyncio.sleep(delay)
                with tracer.span(f"tool.{name}") as child:
                    await asyncio.sleep(0.005)
                    self.assertEqual(child.parent_span_id, parent.span_id)
                return parent.span_id

        async def _run():
            with tracer.span("supervisor.run") as root:
                p_a, p_b = await asyncio.gather(branch("A", 0.02), branch("B", 0.005))
                self.assertNotEqual(p_a, p_b)
            by_name = {s.name: s for s in tracer.spans}
            self.assertEqual(by_name["tool.A"].parent_span_id, by_name["worker.A"].span_id)
            self.assertEqual(by_name["tool.B"].parent_span_id, by_name["worker.B"].span_id)
            self.assertEqual(by_name["worker.A"].parent_span_id, root.span_id)
            self.assertEqual(by_name["worker.B"].parent_span_id, root.span_id)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for otel-tracing.

Run with:
    python scripts/run-labs.py --node otel-tracing --mode bugs
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


async def drill_1_global_span_cross_contamination() -> None:
    print("=== Drill 1: Global active_span Corruption Under Asyncio vs ContextVars ===")
    naive_global = {"parent": None}
    naive_links: dict[str, str | None] = {}

    async def buggy_worker(name: str, delay: float) -> None:
        naive_global["parent"] = f"worker.{name}"
        await asyncio.sleep(delay)
        naive_links[f"tool.{name}"] = naive_global["parent"]

    await asyncio.gather(buggy_worker("A", 0.03), buggy_worker("B", 0.01))
    assert naive_links["tool.A"] == "worker.B"
    print(f"[BUG] Global span variable corrupted parent tree: tool.A attached to {naive_links['tool.A']}!")

    tracer = solution.GenAITracer()

    async def clean_worker(name: str, delay: float) -> None:
        with tracer.span(f"worker.{name}"):
            await asyncio.sleep(delay)
            with tracer.span(f"tool.{name}"):
                pass

    with tracer.span("root"):
        await asyncio.gather(clean_worker("A", 0.03), clean_worker("B", 0.01))
    by_name = {s.name: s for s in tracer.spans}
    assert by_name["tool.A"].parent_span_id == by_name["worker.A"].span_id
    assert by_name["tool.B"].parent_span_id == by_name["worker.B"].span_id
    print("[FIX] ContextVars-isolated GenAITracer kept worker.A -> tool.A and worker.B -> tool.B strictly separate.\n")


def drill_2_silent_prefix_cache_regression() -> None:
    print("=== Drill 2: Silent Prefix Cache Regression Exposed by GenAI Cost Accounting ===")
    healthy = [
        solution.SpanRecord("t1", "s1", None, "llm.chat", 0, 120, attributes={
            "gen_ai.usage.input_tokens": 10_000,
            "gen_ai.usage.cache_read.input_tokens": 8_500,
            "gen_ai.usage.output_tokens": 200,
        })
    ]
    regressed = [
        solution.SpanRecord("t2", "s2", None, "llm.chat", 0, 820, attributes={
            "gen_ai.usage.input_tokens": 10_000,
            "gen_ai.usage.cache_read.input_tokens": 0,
            "gen_ai.usage.output_tokens": 200,
        })
    ]
    c_ok = solution.compute_llm_cost_summary(healthy)
    c_bad = solution.compute_llm_cost_summary(regressed)
    assert c_bad["total_cost_usd"] > c_ok["total_cost_usd"] * 3
    print(f"[BUG] Cache-broken trace (HTTP 200 OK!) hit_rate={c_bad['cache_hit_rate']:.0%}, cost=${c_bad['total_cost_usd']:.5f}")
    print(f"[FIX] Healthy cached trace hit_rate={c_ok['cache_hit_rate']:.0%}, cost=${c_ok['total_cost_usd']:.5f} (>3x cheaper!)")


if __name__ == "__main__":
    asyncio.run(drill_1_global_span_cross_contamination())
    drill_2_silent_prefix_cache_regression()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: OTel-GenAI Nested Span Tracer, Cost Accounting & Waterfall Breakdown."""

from __future__ import annotations

import contextvars
import re
import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

_CURRENT_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("otel_trace_id", default=None)
_CURRENT_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("otel_span_id", default=None)
_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


@dataclass
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ms: float
    end_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(max(0.0, self.end_ms - self.start_ms), 3)


def format_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    """Format a W3C traceparent header: 00-<32hex trace_id>-<16hex span_id>-<flags>."""
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"


def parse_traceparent(header: str) -> tuple[str, str]:
    """Parse W3C traceparent header and return (trace_id, parent_span_id) or raise ValueError."""
    m = _TRACEPARENT_RE.match(header.strip().lower())
    if not m:
        raise ValueError(f"Invalid W3C traceparent header: {header!r}")
    return m.group(1), m.group(2)


def compute_llm_cost_summary(
    spans: Sequence[SpanRecord],
    *,
    input_rate_per_1k: float = 0.003,
    cached_rate_per_1k: float = 0.0003,
    output_rate_per_1k: float = 0.015,
) -> dict[str, Any]:
    """Aggregate OTel GenAI token counts, prefix cache hit rate, and cache-aware dollar cost."""
    total_in = 0
    total_cached = 0
    total_out = 0
    for sp in spans:
        attrs = sp.attributes
        inp = int(attrs.get("gen_ai.usage.input_tokens", 0))
        cached = min(inp, int(attrs.get("gen_ai.usage.cache_read.input_tokens", 0)))
        out = int(attrs.get("gen_ai.usage.output_tokens", 0))
        total_in += inp
        total_cached += cached
        total_out += out

    uncached_in = max(0, total_in - total_cached)
    hit_rate = round(total_cached / total_in, 4) if total_in > 0 else 0.0
    cost = (
        (uncached_in / 1000.0) * input_rate_per_1k
        + (total_cached / 1000.0) * cached_rate_per_1k
        + (total_out / 1000.0) * output_rate_per_1k
    )
    return {
        "input_tokens": total_in,
        "cached_tokens": total_cached,
        "uncached_input_tokens": uncached_in,
        "output_tokens": total_out,
        "cache_hit_rate": hit_rate,
        "total_cost_usd": round(cost, 6),
    }


def build_waterfall(spans: Sequence[SpanRecord], trace_id: str) -> list[dict[str, Any]]:
    """Build a pre-order nested waterfall latency breakdown for a single trace_id."""
    trace_spans = [s for s in spans if s.trace_id == trace_id]
    if not trace_spans:
        return []
    t0 = min(s.start_ms for s in trace_spans)
    total = max(s.end_ms for s in trace_spans) - t0
    denom = total if total > 0 else 1.0

    ids = {s.span_id for s in trace_spans}
    children: dict[str | None, list[SpanRecord]] = {}
    for s in trace_spans:
        parent_key = s.parent_span_id if s.parent_span_id in ids else None
        children.setdefault(parent_key, []).append(s)

    rows: list[dict[str, Any]] = []

    def walk(pid: str | None, depth: int) -> None:
        for sp in sorted(children.get(pid, []), key=lambda x: (x.start_ms, x.span_id)):
            dur = sp.duration_ms
            rows.append(
                {
                    "span_id": sp.span_id,
                    "parent_span_id": sp.parent_span_id,
                    "name": sp.name,
                    "depth": depth,
                    "offset_ms": round(max(0.0, sp.start_ms - t0), 3),
                    "duration_ms": dur,
                    "pct_of_total": round((dur / denom) * 100.0, 2),
                    "status": sp.status,
                }
            )
            walk(sp.span_id, depth + 1)

    walk(None, 0)
    return rows


class GenAITracer:
    """ContextVars-isolated nested Span tracer supporting W3C traceparent propagation."""

    def __init__(self, clock_ms: Callable[[], float] | None = None) -> None:
        self._clock_ms = clock_ms or (lambda: time.perf_counter() * 1000.0)
        self.spans: list[SpanRecord] = []

    def inject_traceparent(self) -> dict[str, str]:
        tid = _CURRENT_TRACE_ID.get()
        sid = _CURRENT_SPAN_ID.get()
        if tid and sid:
            return {"traceparent": format_traceparent(tid, sid)}
        return {}

    @contextmanager
    def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        *,
        remote_traceparent: str | None = None,
    ) -> Iterator[SpanRecord]:
        if remote_traceparent is not None:
            trace_id, parent_id = parse_traceparent(remote_traceparent)
        else:
            trace_id = _CURRENT_TRACE_ID.get() or secrets.token_hex(16)
            parent_id = _CURRENT_SPAN_ID.get()

        rec = SpanRecord(
            trace_id=trace_id,
            span_id=secrets.token_hex(8),
            parent_span_id=parent_id,
            name=name,
            start_ms=self._clock_ms(),
            attributes=dict(attributes or {}),
        )
        tok_t = _CURRENT_TRACE_ID.set(trace_id)
        tok_s = _CURRENT_SPAN_ID.set(rec.span_id)
        try:
            yield rec
        except Exception as exc:
            rec.status = "ERROR"
            rec.attributes["error.type"] = type(exc).__name__
            rec.attributes["error.message"] = str(exc)
            raise
        finally:
            rec.end_ms = self._clock_ms()
            _CURRENT_TRACE_ID.reset(tok_t)
            _CURRENT_SPAN_ID.reset(tok_s)
            self.spans.append(rec)
```

</details>
