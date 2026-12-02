---
noteTitle: 动手实验代码
order: 1
---

# 单卡推理引擎部署压测 · 动手实验代码

## Lab Kata · Serving 压测遥测分析与 CUDA Graph 摊销模型 (`vllm-sglang-lab`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库；无需起真实 vLLM 服务即可离线验证压测统计与 CUDA Graph 收益模型）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node vllm-sglang-lab --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `percentile`：线性插值分位数计算器；
   - `analyze_serving_traces`：从流式 Token 时间戳轨迹精确计算 TTFT/TPOT/ITL 的 P50/P95/P99、输出吞吐与双 SLO Goodput；
   - `model_cuda_graph_step`：离散 Batch 桶填充与 Eager vs CUDA Graph CPU 派发开销摊销模型。
3. **跑绿灯**：`python scripts/run-labs.py --node vllm-sglang-lab`
4. **故障注入演练**：`python scripts/run-labs.py --node vllm-sglang-lab --mode bugs`（复现“总吞吐虚高但 Goodput 归零”与“误开 `--enforce-eager` 拖垮低并发”）
5. **参考答案**：`python scripts/run-labs.py --node vllm-sglang-lab --mode solution`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): Serving Benchmark Telemetry Analyzer & CUDA Graph Amortization Model.

运行验证：
  python scripts/run-labs.py --node vllm-sglang-lab --mode exercise
核对参考答案：
  python scripts/run-labs.py --node vllm-sglang-lab --mode solution
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestTrace:
    req_id: str
    arrive_s: float
    token_timestamps_s: list[float]


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (0 <= q <= 100), matching numpy.percentile."""
    # TODO(Kata): 排序 values 并按 pos = (q/100) * (n-1) 做线性插值返回分位数（空列表返回 0.0）
    raise NotImplementedError("TODO(Kata): implement percentile")


def analyze_serving_traces(
    traces: list[RequestTrace],
    *,
    slo_ttft_ms: float = 1000.0,
    slo_tpot_ms: float = 50.0,
) -> dict:
    """Compute TTFT/TPOT/ITL P50/P95/P99, output throughput, and SLO Goodput from request traces.

    Definitions:
      - TTFT (ms) = (ts[0] - arrive_s) * 1000
      - TPOT (ms) = ((ts[-1] - ts[0]) / (len(ts) - 1)) * 1000  (0.0 if len(ts) <= 1)
      - ITL (ms)  = each consecutive (ts[i+1] - ts[i]) * 1000 across all requests
      - wall_s    = max(last_ts) - min(arrive_s)
      - A request satisfies SLO iff ttft <= slo_ttft_ms AND tpot <= slo_tpot_ms.

    Return dict with keys:
      "num_requests", "wall_s", "output_throughput_tok_s", "qps",
      "goodput_ratio", "goodput_qps", "goodput_tok_s",
      "ttft_ms" ({"p50","p95","p99"}), "tpot_ms" ({"p50","p95","p99"}), "itl_ms" ({"p50","p95","p99"}).
    """
    # TODO(Kata): 从请求轨迹精确计算 TTFT/TPOT/ITL 分位数、总输出吞吐与满足双 SLO 的 Goodput
    raise NotImplementedError("TODO(Kata): implement analyze_serving_traces")


def model_cuda_graph_step(
    *,
    batch_size: int,
    gpu_step_ms: float,
    num_kernels: int = 250,
    launch_overhead_us: float = 20.0,
    graph_launch_us: float = 15.0,
    capture_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 128),
) -> dict:
    """Model Eager vs CUDA Graph decode step latency, speedup, and bucket padding overhead.

    Rules:
      - Pick smallest bucket >= batch_size from sorted(capture_buckets); None if batch_size > max bucket.
      - cpu_launch_ms = num_kernels * launch_overhead_us / 1000.0
      - eager_step_ms = max(gpu_step_ms, cpu_launch_ms) + 0.25 * min(gpu_step_ms, cpu_launch_ms)
      - If bucket found: graph_step_ms = gpu_step_ms + graph_launch_us / 1000.0,
        padding_ratio = (bucket - batch_size) / bucket.
      - Else fall back to eager_step_ms with padding_ratio = 0.0.
      - speedup = eager_step_ms / graph_step_ms.
    """
    # TODO(Kata): 选择离散 CUDA Graph Batch 桶并计算 Eager vs Graph 单步耗时、Padding 率与加速比
    raise NotImplementedError("TODO(Kata): implement model_cuda_graph_step")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

RequestTrace = mod.RequestTrace
percentile = mod.percentile
analyze_serving_traces = mod.analyze_serving_traces
model_cuda_graph_step = mod.model_cuda_graph_step


class TestServingTelemetryAndCudaGraph(unittest.TestCase):
    def test_percentile_linear_interpolation(self):
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertAlmostEqual(percentile(vals, 50), 30.0, places=6)
        self.assertAlmostEqual(percentile(vals, 25), 20.0, places=6)
        self.assertAlmostEqual(percentile(vals, 95), 48.0, places=6)

    def test_analyze_serving_traces_ttft_tpot_itl_and_goodput(self):
        # 4 requests over wall window [0.0, 1.5]:
        # r1: TTFT=100ms, 5 tokens spaced 20ms -> TPOT=20ms (PASS)
        # r2: TTFT=200ms, 5 tokens spaced 30ms -> TPOT=30ms (PASS)
        # r3: TTFT=1200ms (>1000ms SLO!), 5 tokens spaced 20ms -> FAIL TTFT
        # r4: TTFT=150ms, 5 tokens spaced 80ms (>50ms SLO!) -> FAIL TPOT
        traces = [
            RequestTrace("r1", 0.0, [0.10, 0.12, 0.14, 0.16, 0.18]),
            RequestTrace("r2", 0.1, [0.30, 0.33, 0.36, 0.39, 0.42]),
            RequestTrace("r3", 0.2, [1.40, 1.42, 1.44, 1.46, 1.48]),
            RequestTrace("r4", 0.3, [0.45, 0.53, 0.61, 0.69, 0.77]),
        ]
        rep = analyze_serving_traces(traces, slo_ttft_ms=1000.0, slo_tpot_ms=50.0)
        self.assertEqual(rep["num_requests"], 4)
        self.assertAlmostEqual(rep["wall_s"], 1.48, places=6)
        self.assertAlmostEqual(rep["output_throughput_tok_s"], 20 / 1.48, places=4)
        self.assertAlmostEqual(rep["goodput_ratio"], 0.5, places=6)
        self.assertAlmostEqual(rep["goodput_tok_s"], 10 / 1.48, places=4)
        self.assertAlmostEqual(rep["ttft_ms"]["p50"], 175.0, places=4)
        self.assertAlmostEqual(rep["tpot_ms"]["p50"], 25.0, places=4)
        self.assertAlmostEqual(rep["itl_ms"]["p99"], 80.0, places=4)

    def test_cuda_graph_amortization_and_bucket_padding(self):
        # Low-batch memory-bound decode (gpu_step=5ms, cpu_launch=5ms) -> large speedup
        low = model_cuda_graph_step(batch_size=13, gpu_step_ms=5.0, num_kernels=250, launch_overhead_us=20.0)
        self.assertEqual(low["selected_bucket"], 16)
        self.assertAlmostEqual(low["padding_ratio"], 3 / 16, places=6)
        self.assertGreater(low["speedup"], 1.2)

        # High-batch / long prefill (gpu_step=80ms >> cpu_launch=5ms) -> diminishing speedup
        high = model_cuda_graph_step(batch_size=64, gpu_step_ms=80.0, num_kernels=250, launch_overhead_us=20.0)
        self.assertEqual(high["selected_bucket"], 64)
        self.assertAlmostEqual(high["padding_ratio"], 0.0, places=6)
        self.assertLess(high["speedup"], 1.05)

        # Exceeds max capture bucket -> falls back to eager (speedup == 1.0)
        fallback = model_cuda_graph_step(batch_size=256, gpu_step_ms=50.0, capture_buckets=(1, 4, 16, 64))
        self.assertIsNone(fallback["selected_bucket"])
        self.assertAlmostEqual(fallback["speedup"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: Serving Throughput Illusion & Enforcing Eager Mode."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import RequestTrace, analyze_serving_traces, model_cuda_graph_step


def drill_1_high_throughput_zero_goodput_cliff() -> None:
    """Fault 1: Overloaded server boasts high total tok/s while queuing drives TTFT past SLO (Goodput=0!)."""
    print("=== Drill 1: 过载排队雪崩——总吞吐虚高但 Goodput 归零 ===")
    # Healthy concurrency: TTFT=180ms, TPOT=22ms, 20 tokens/req
    healthy_traces = [
        RequestTrace(f"ok-{i}", arrive_s=i * 0.1, token_timestamps_s=[i * 0.1 + 0.18 + k * 0.022 for k in range(20)])
        for i in range(10)
    ]
    # Overloaded concurrency: 2.5x higher raw tok/s, but queuing pushes TTFT to 3.2s (> 1.0s SLO)!
    overloaded_traces = [
        RequestTrace(f"bad-{i}", arrive_s=i * 0.02, token_timestamps_s=[i * 0.02 + 3.2 + k * 0.045 for k in range(20)])
        for i in range(40)
    ]
    ok = analyze_serving_traces(healthy_traces, slo_ttft_ms=1000.0, slo_tpot_ms=50.0)
    bad = analyze_serving_traces(overloaded_traces, slo_ttft_ms=1000.0, slo_tpot_ms=50.0)

    print(f"  [健康并发] Thr={ok['output_throughput_tok_s']:6.1f} tok/s | TTFT P95={ok['ttft_ms']['p95']:6.1f} ms | Goodput={ok['goodput_ratio']*100:5.1f}%")
    print(f"  [过载悬崖] Thr={bad['output_throughput_tok_s']:6.1f} tok/s | TTFT P95={bad['ttft_ms']['p95']:6.1f} ms | Goodput={bad['goodput_ratio']*100:5.1f}% (全部违约!)")
    assert bad["output_throughput_tok_s"] > ok["output_throughput_tok_s"]
    assert ok["goodput_ratio"] == 1.0 and bad["goodput_ratio"] == 0.0
    print("  [根治] 永远用双 SLO (TTFT + TPOT) Goodput 寻找帕累托拐点，切忌盲目看裸 tokens/s。\n")


def drill_2_enforce_eager_in_production_low_batch() -> None:
    """Fault 2: Accidentally leaving `--enforce-eager` on in production severely hurts low-batch decode."""
    print("=== Drill 2: 线上误留 --enforce-eager 导致小并发 Decode 白白损失近半速度 ===")
    low_b = model_cuda_graph_step(batch_size=1, gpu_step_ms=4.5, num_kernels=260, launch_overhead_us=22.0)
    high_b = model_cuda_graph_step(batch_size=64, gpu_step_ms=45.0, num_kernels=260, launch_overhead_us=22.0)

    print(f"  [B=1  小并发] Eager={low_b['eager_step_ms']:.2f} ms vs Graph={low_b['graph_step_ms']:.2f} ms -> CUDA Graph 提速 {low_b['speedup']:.2f}x!")
    print(f"  [B=64 大并发] Eager={high_b['eager_step_ms']:.2f} ms vs Graph={high_b['graph_step_ms']:.2f} ms -> CUDA Graph 提速 {high_b['speedup']:.2f}x (已被 GPU 计算隐藏)")
    assert low_b["speedup"] > 1.4
    assert high_b["speedup"] < 1.1
    print("  [根治] 生产环境务必启用 CUDA Graph / Piecewise CUDA Graph，仅在排障时临时开 --enforce-eager。\n")


if __name__ == "__main__":
    drill_1_high_throughput_zero_goodput_cliff()
    drill_2_enforce_eager_in_production_low_batch()
    print("All Serving Benchmark fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): Serving Benchmark Telemetry Analyzer & CUDA Graph Amortization Model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestTrace:
    req_id: str
    arrive_s: float
    token_timestamps_s: list[float]


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (0 <= q <= 100), matching numpy.percentile."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (q / 100.0) * (len(xs) - 1)
    lo = int(pos)
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def analyze_serving_traces(
    traces: list[RequestTrace],
    *,
    slo_ttft_ms: float = 1000.0,
    slo_tpot_ms: float = 50.0,
) -> dict:
    """Compute TTFT/TPOT/ITL P50/P95/P99, output throughput, and SLO Goodput from traces."""
    if not traces:
        raise ValueError("traces must be non-empty")

    ttfts_ms: list[float] = []
    tpots_ms: list[float] = []
    itls_ms: list[float] = []
    total_output_tokens = 0
    good_reqs = 0
    good_output_tokens = 0

    t_start = min(r.arrive_s for r in traces)
    t_end = max(r.token_timestamps_s[-1] for r in traces if r.token_timestamps_s)
    wall_s = max(1e-9, t_end - t_start)

    for r in traces:
        ts = r.token_timestamps_s
        if not ts:
            continue
        ttft = (ts[0] - r.arrive_s) * 1000.0
        ttfts_ms.append(ttft)
        if len(ts) > 1:
            tpot = ((ts[-1] - ts[0]) / (len(ts) - 1)) * 1000.0
            for a, b in zip(ts[:-1], ts[1:]):
                itls_ms.append((b - a) * 1000.0)
        else:
            tpot = 0.0
        tpots_ms.append(tpot)
        total_output_tokens += len(ts)
        if ttft <= slo_ttft_ms and tpot <= slo_tpot_ms:
            good_reqs += 1
            good_output_tokens += len(ts)

    n = len(ttfts_ms)
    return {
        "num_requests": n,
        "wall_s": wall_s,
        "output_throughput_tok_s": total_output_tokens / wall_s,
        "qps": n / wall_s,
        "goodput_ratio": good_reqs / max(1, n),
        "goodput_qps": good_reqs / wall_s,
        "goodput_tok_s": good_output_tokens / wall_s,
        "ttft_ms": {
            "p50": percentile(ttfts_ms, 50),
            "p95": percentile(ttfts_ms, 95),
            "p99": percentile(ttfts_ms, 99),
        },
        "tpot_ms": {
            "p50": percentile(tpots_ms, 50),
            "p95": percentile(tpots_ms, 95),
            "p99": percentile(tpots_ms, 99),
        },
        "itl_ms": {
            "p50": percentile(itls_ms, 50),
            "p95": percentile(itls_ms, 95),
            "p99": percentile(itls_ms, 99),
        },
    }


def model_cuda_graph_step(
    *,
    batch_size: int,
    gpu_step_ms: float,
    num_kernels: int = 250,
    launch_overhead_us: float = 20.0,
    graph_launch_us: float = 15.0,
    capture_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 128),
) -> dict:
    """Model Eager vs CUDA Graph decode step latency, speedup, and bucket padding overhead.

    - Eager mode pays per-kernel CPU dispatch overhead `num_kernels * launch_overhead_us / 1000.0`
      which stalls GPU execution when gpu_step_ms is small (modeled as exposed CPU launch + GPU work
      or max(gpu_step_ms, cpu_launch_ms) + residual bubble). Here we use the clean first-order model:
        cpu_launch_ms = num_kernels * launch_overhead_us / 1000.0
        eager_ms = max(gpu_step_ms, cpu_launch_ms) + min(gpu_step_ms, cpu_launch_ms) * 0.25
        (capturing partial async overlap while exposing launch bubbles for tiny kernels)
      Wait: when `gpu_step_ms` scales linearly with padded bucket in compute-bound or stays flat in
      memory-bound, let's keep the exact formula transparent:
        graph_ms = gpu_step_ms + graph_launch_us / 1000.0
    """
    bucket = next((b for b in sorted(capture_buckets) if b >= batch_size), None)
    use_graph = bucket is not None
    cpu_launch_ms = (num_kernels * launch_overhead_us) / 1000.0
    # First-order eager latency: CPU dispatch bottleneck + exposed inter-kernel bubbles
    eager_ms = max(gpu_step_ms, cpu_launch_ms) + 0.25 * min(gpu_step_ms, cpu_launch_ms)
    if use_graph:
        graph_ms = gpu_step_ms + (graph_launch_us / 1000.0)
        padding_ratio = (bucket - batch_size) / bucket
    else:
        graph_ms = eager_ms
        padding_ratio = 0.0

    return {
        "batch_size": batch_size,
        "selected_bucket": bucket,
        "padding_ratio": padding_ratio,
        "cpu_launch_ms": cpu_launch_ms,
        "eager_step_ms": eager_ms,
        "graph_step_ms": graph_ms,
        "speedup": eager_ms / max(1e-9, graph_ms),
    }
```

</details>
