---
noteTitle: 动手实验代码
order: 1
---

# Profiler 与编译基础 · 动手实验代码

## Lab Kata · Profiler 时间线解析、同步停顿与 Graph Break 热点诊断 (`pytorch-profiler`)

- **硬件要求**：Tier 0（纯 Python，无需 GPU 即可剖析标准 Chrome/Perfetto Trace 格式）
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（`merge_intervals`、`detect_sync_stalls`、`analyze_trace_timeline`、`detect_graph_break_hotspots`、`estimate_fusion_speedup`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：5 项自动化正确性测试（多流区间合并、Launch 空泡率、同步停顿识别、Graph Break 归因、HBM 融合加速比）
  - `bugs.py`：故障注入演练（未合并多流导致 >100% 虚假 GPU 利用率 + `if h.sum() > 0:` 图断裂破坏算子融合）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node pytorch-profiler

## 2. 编辑 ./labs/exercise.py，补全 5 个剖析与编译分析函数
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node pytorch-profiler

## 4. 运行故障注入演练
python scripts/run-labs.py --node pytorch-profiler --mode bugs

## 5. 对照参考答案
python scripts/run-labs.py --node pytorch-profiler --mode solution --no-record
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：为什么计算 GPU 利用率必须先做区间合并（`merge_intervals`）？</summary>

现代训练/推理常常在 Compute Stream 和 NCCL Comm Stream 上并发跑算子，两个 Kernel 的 `[ts, ts + dur]` 在时间轴上高度重叠。如果直接 `sum(dur) / total_span`，算出来的 GPU 利用率会轻松超过 `100%`！先按起点排序并合并重叠区间，再用合并后的总覆盖时长除以 `total_span_us`，才能得到真实的设备忙碌率与空泡率。

</details>

<details>
<summary>提示 2：区分同步与异步拷贝（`cudaMemcpy` vs `cudaMemcpyAsync`）</summary>

排查隐式 CPU-GPU 同步点时，匹配 `cudaStreamSynchronize`、`cudaDeviceSynchronize`、`aten::item`、`aten::_local_scalar_dense`、`aten::nonzero`，以及**不含 `async`** 的 `cudaMemcpy`；切忌把异步 `cudaMemcpyAsync` 误判为同步停顿。

</details>

<details>
<summary>提示 3：算子融合的 HBM 流量与启动延迟模型</summary>

对于 $K$ 个连续逐元素算子、张量大小 $N$ 字节、HBM 带宽 $B$ GB/s（$= 1000 B$ Bytes/µs）：
- 未融合耗时：$T_{\text{eager}} = \frac{2KN}{1000 B} + K \cdot t_{\text{launch}}$
- 融合耗时：$T_{\text{fused}} = \frac{2N}{1000 B} + t_{\text{launch}}$
当张量足够大时，加速比逼近 $K$ 倍。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: Profiler Trace Timeline Analyzer, Sync Stall & Graph-Break Detector.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node pytorch-profiler
Compare with reference solution:
    python scripts/run-labs.py --node pytorch-profiler --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node pytorch-profiler --mode bugs
"""

from __future__ import annotations

GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_op"}


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent `[start, end]` intervals (ignoring `end <= start`)."""
    # TODO(Kata): Sort valid intervals and merge overlapping ranges.
    raise NotImplementedError("TODO(Kata): implement merge_intervals()")


def detect_sync_stalls(events: list[dict], *, min_stall_us: float = 100.0) -> list[dict]:
    """Detect CPU-GPU synchronization stalls from Chrome Trace `ph=='X'` events with `dur >= min_stall_us`.

    Recognize:
      - `cudaStreamSynchronize` / `cudaDeviceSynchronize` -> cause `'explicit_cuda_synchronize'`
      - `aten::item` / `aten::_local_scalar_dense` -> cause `'d2h_scalar_item_sync'`
      - `aten::nonzero` -> cause `'data_dependent_shape_sync'`
      - synchronous `cudaMemcpy` (not containing `'async'`) -> cause `'synchronous_memcpy'`
    Return list of `{'name', 'ts', 'dur', 'cause'}` sorted by `(-dur, ts)`.
    """
    # TODO(Kata): Scan trace events and classify CPU-GPU sync bottlenecks.
    raise NotImplementedError("TODO(Kata): implement detect_sync_stalls()")


def analyze_trace_timeline(events: list[dict], *, min_stall_us: float = 100.0) -> dict:
    """Compute GPU utilization, launch-bubble ratio, and bottleneck classification from trace events.

    Requirements:
    - Filter `ph == 'X'` and `dur > 0`.
    - `total_span_us = max(ts + dur) - min(ts)`.
    - Collect GPU intervals (`cat.lower()` in `GPU_CATEGORIES` or startswith `'gpu'`),
      MERGE overlapping multi-stream intervals to get `gpu_active_us` (never > `total_span_us`!).
    - `gpu_utilization = gpu_active_us / total_span_us`, `launch_bubble_us = total_span_us - gpu_active_us`.
    - Classify `bottleneck_class`:
      `'sync_stalled'` if sync stalls >= 20% of `total_span_us`;
      else `'cpu_launch_bound'` if `bubble_ratio >= 0.35`;
      else `'gpu_busy_bound'` (or `'empty'` when no events).
    """
    # TODO(Kata): Parse Chrome Trace timeline and compute utilization / bubble / bottleneck metrics.
    raise NotImplementedError("TODO(Kata): implement analyze_trace_timeline()")


def detect_graph_break_hotspots(
    break_events: list[dict],
    *,
    total_ops: int | None = None,
) -> dict:
    """Aggregate TorchDynamo graph breaks by `(location, reason)` and compute `subgraph_count` & `fusion_efficiency`.

    Expected keys: `break_count`, `subgraph_count` (`break_count + 1`), `total_recompiles`,
    `fusion_efficiency`, and `hotspots` (sorted by `(-count, -recompiles, location, reason)`).
    """
    # TODO(Kata): Group graph breaks into ranked hotspots and summarize recompiles.
    raise NotImplementedError("TODO(Kata): implement detect_graph_break_hotspots()")


def estimate_fusion_speedup(
    num_ops: int,
    tensor_bytes: int,
    hbm_bw_gbps: float,
    launch_us: float = 15.0,
) -> dict[str, float | int]:
    """Estimate speedup of fusing `num_ops` consecutive memory-bound ops into 1 kernel.

    Formula:
      - `eager_traffic_bytes = 2 * num_ops * tensor_bytes`
      - `fused_traffic_bytes = 2 * tensor_bytes`
      - `bytes_per_us = hbm_bw_gbps * 1000.0`
      - `eager_us = eager_traffic_bytes / bytes_per_us + num_ops * launch_us`
      - `fused_us = fused_traffic_bytes / bytes_per_us + launch_us`
    """
    # TODO(Kata): Compute HBM traffic reduction and theoretical fusion speedup.
    raise NotImplementedError("TODO(Kata): implement estimate_fusion_speedup()")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
merge_intervals = mod.merge_intervals
detect_sync_stalls = mod.detect_sync_stalls
analyze_trace_timeline = mod.analyze_trace_timeline
detect_graph_break_hotspots = mod.detect_graph_break_hotspots
estimate_fusion_speedup = mod.estimate_fusion_speedup


class TestPyTorchProfiler(unittest.TestCase):
    def test_merge_intervals_handles_multistream_overlap(self):
        merged = merge_intervals([(10.0, 30.0), (20.0, 50.0), (60.0, 70.0), (50.0, 55.0), (5.0, 5.0)])
        self.assertEqual(merged, [(10.0, 55.0), (60.0, 70.0)])

    def test_timeline_detects_cpu_launch_bound_bubbles(self):
        # 4 tiny 10us GPU kernels separated by 40us CPU dispatch gaps -> heavy launch-bound bubbles!
        events = [
            {"name": "aten::add", "cat": "cpu_op", "ph": "X", "ts": 0, "dur": 45},
            {"name": "elementwise_k1", "cat": "kernel", "ph": "X", "ts": 10, "dur": 10},
            {"name": "aten::silu", "cat": "cpu_op", "ph": "X", "ts": 50, "dur": 45},
            {"name": "elementwise_k2", "cat": "kernel", "ph": "X", "ts": 60, "dur": 10},
            {"name": "aten::mul", "cat": "cpu_op", "ph": "X", "ts": 100, "dur": 45},
            {"name": "elementwise_k3", "cat": "kernel", "ph": "X", "ts": 110, "dur": 10},
            {"name": "aten::rsqrt", "cat": "cpu_op", "ph": "X", "ts": 150, "dur": 50},
            {"name": "elementwise_k4", "cat": "kernel", "ph": "X", "ts": 190, "dur": 10},
        ]
        summary = analyze_trace_timeline(events)
        self.assertEqual(summary["total_span_us"], 200.0)
        self.assertEqual(summary["gpu_active_us"], 40.0)
        self.assertAlmostEqual(summary["gpu_utilization"], 0.20, places=4)
        self.assertAlmostEqual(summary["bubble_ratio"], 0.80, places=4)
        self.assertEqual(summary["kernel_count"], 4)
        self.assertEqual(summary["bottleneck_class"], "cpu_launch_bound")

    def test_multistream_overlap_never_exceeds_100_percent_and_detects_sync_stalls(self):
        # Two overlapping CUDA streams running GEMM + AllReduce concurrently, followed by an aten::item sync stall
        events = [
            {"name": "gemm_stream0", "cat": "kernel", "ph": "X", "ts": 0, "dur": 100},
            {"name": "nccl_stream1", "cat": "kernel", "ph": "X", "ts": 20, "dur": 100},
            {"name": "aten::item", "cat": "cpu_op", "ph": "X", "ts": 120, "dur": 250},
            {"name": "cudaStreamSynchronize", "cat": "cuda_runtime", "ph": "X", "ts": 125, "dur": 240},
            {"name": "cudaMemcpyAsync", "cat": "cuda_runtime", "ph": "X", "ts": 380, "dur": 120},  # async -> NOT a sync stall!
            {"name": "post_kernel", "cat": "kernel", "ph": "X", "ts": 370, "dur": 130},
        ]
        stalls = detect_sync_stalls(events, min_stall_us=100.0)
        self.assertEqual(len(stalls), 2)
        self.assertEqual(stalls[0]["name"], "aten::item")
        self.assertEqual(stalls[0]["cause"], "d2h_scalar_item_sync")
        self.assertEqual(stalls[1]["cause"], "explicit_cuda_synchronize")

        summary = analyze_trace_timeline(events, min_stall_us=100.0)
        # Merged GPU active = [0, 120] (120) + [370, 500] (130) = 250us out of 500us (raw sum was 330us!)
        self.assertEqual(summary["gpu_active_us"], 250.0)
        self.assertEqual(summary["raw_gpu_sum_us"], 330.0)
        self.assertLessEqual(summary["gpu_utilization"], 1.0)
        self.assertEqual(summary["bottleneck_class"], "sync_stalled")

    def test_graph_break_hotspots_and_recompiles(self):
        breaks = [
            {"location": "model.py:42", "reason": "data-dependent control flow (if x.sum() > 0)", "recompiles": 2},
            {"location": "model.py:42", "reason": "data-dependent control flow (if x.sum() > 0)", "recompiles": 1},
            {"location": "model.py:88", "reason": "call to print()", "recompiles": 0},
        ]
        report = detect_graph_break_hotspots(breaks, total_ops=12)
        self.assertEqual(report["break_count"], 3)
        self.assertEqual(report["subgraph_count"], 4)
        self.assertEqual(report["total_recompiles"], 3)
        self.assertAlmostEqual(report["fusion_efficiency"], 9 / 12, places=4)
        self.assertEqual(report["hotspots"][0]["location"], "model.py:42")
        self.assertEqual(report["hotspots"][0]["count"], 2)

    def test_fusion_speedup_hbm_traffic_model(self):
        # 5 consecutive ops on 512 MB tensor @ 1000 GB/s HBM: ~5x traffic reduction & ~4.9x speedup
        res = estimate_fusion_speedup(num_ops=5, tensor_bytes=512_000_000, hbm_bw_gbps=1000.0, launch_us=15.0)
        self.assertEqual(res["traffic_reduction"], 5)
        self.assertEqual(res["eager_traffic_bytes"], 5 * res["fused_traffic_bytes"])
        self.assertGreater(res["speedup"], 4.5)
        self.assertLessEqual(res["speedup"], 5.01)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `pytorch-profiler`.

Demonstrates two real-world profiling & compilation traps (runs pure CPU, zero GPU needed):
  1. Summing raw overlapping multi-stream kernel durations -> bogus >100% GPU utilization!
  2. Data-dependent `if h.sum() > 0:` causing TorchDynamo Graph Breaks & destroying 5x fusion speedup.

Run directly:
    python scripts/run-labs.py --node pytorch-profiler --mode bugs
"""

from __future__ import annotations

from solution import analyze_trace_timeline, detect_graph_break_hotspots, estimate_fusion_speedup


def drill_unmerged_multistream_utilization() -> None:
    print("=== [Bug 1] Summing raw multi-stream kernel durations reports bogus >100% GPU utilization ===")
    # Stream 0 (compute) and Stream 1 (NCCL AllReduce) overlap heavily inside a 100us window
    events = [
        {"name": "gemm_s0", "cat": "kernel", "ph": "X", "ts": 0, "dur": 80},
        {"name": "nccl_s1", "cat": "kernel", "ph": "X", "ts": 10, "dur": 80},
        {"name": "cpu_wait", "cat": "cpu_op", "ph": "X", "ts": 0, "dur": 100},
    ]
    res = analyze_trace_timeline(events)
    buggy_util = res["raw_gpu_sum_us"] / res["total_span_us"]
    fixed_util = res["gpu_utilization"]

    print(f"  BUGGY raw sum / span  = {buggy_util*100:5.1f}%  <- impossible >100% GPU utilization!")
    print(f"  FIXED merged interval = {fixed_util*100:5.1f}%  (active={res['gpu_active_us']}us / span={res['total_span_us']}us)\n")
    assert buggy_util > 1.0
    assert fixed_util == 0.9


def drill_graph_break_destroys_fusion() -> None:
    print("=== [Bug 2] Data-dependent `if h.sum() > 0:` Graph Break breaks 5-op Triton fusion ===")
    fused = estimate_fusion_speedup(num_ops=5, tensor_bytes=256_000_000, hbm_bw_gbps=1000.0, launch_us=15.0)
    # 2 graph breaks chop the 5-op chain into 3 tiny subgraphs -> loses cross-break fusion + adds D2H sync!
    breaks = [
        {"location": "swiglu.py:18", "reason": "Tensor.item() / data-dependent if h.sum() > 0", "recompiles": 1},
        {"location": "swiglu.py:21", "reason": "print(h.shape) logging inside forward", "recompiles": 0},
    ]
    gb = detect_graph_break_hotspots(breaks, total_ops=5)
    # Broken into 3 subgraphs: must flush/reload intermediate activations across each break (3x HBM R/W instead of 1x)
    broken_traffic_bytes = 2 * gb["subgraph_count"] * 256_000_000
    print(
        f"  CLEAN fullgraph=True : 1 fused kernel | HBM traffic = {fused['fused_traffic_bytes']/1e6:.0f} MB "
        f"| speedup = {fused['speedup']:.2f}x"
    )
    print(
        f"  BUGGY {gb['break_count']} Graph Breaks : {gb['subgraph_count']} split subgraphs | "
        f"HBM traffic inflated to {broken_traffic_bytes/1e6:.0f} MB ({gb['subgraph_count']}x worse!)"
    )
    print(f"  Top Graph Break hotspot: {gb['hotspots'][0]}")
    assert broken_traffic_bytes == 3 * fused["fused_traffic_bytes"]


if __name__ == "__main__":
    drill_unmerged_multistream_utilization()
    drill_graph_break_destroys_fusion()
    print("\nAll pytorch-profiler fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: Profiler Trace Timeline Analyzer, Sync Stall & Graph-Break Detector."""

from __future__ import annotations

from collections import defaultdict

GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_op"}
SYNC_PATTERNS = (
    "cudastreamsynchronize",
    "cudadevicesynchronize",
    "aten::item",
    "aten::_local_scalar_dense",
    "aten::nonzero",
)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent `[start, end]` intervals (ignores empty/invalid spans)."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for start, end in valid[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _classify_sync_cause(name: str) -> str | None:
    low = name.lower()
    if "cudamemcpy" in low and "async" not in low:
        return "synchronous_memcpy"
    for pat in SYNC_PATTERNS:
        if pat in low:
            if "item" in pat or "local_scalar" in pat:
                return "d2h_scalar_item_sync"
            if "nonzero" in pat:
                return "data_dependent_shape_sync"
            return "explicit_cuda_synchronize"
    return None


def detect_sync_stalls(events: list[dict], *, min_stall_us: float = 100.0) -> list[dict]:
    """Identify CPU-GPU synchronization stalls (`aten::item`, `cudaStreamSynchronize`, etc.).

    Returns hotspots sorted by descending `dur` (microseconds).
    """
    stalls: list[dict] = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0))
        if dur < min_stall_us:
            continue
        name = str(ev.get("name", ""))
        cause = _classify_sync_cause(name)
        if cause is not None:
            stalls.append(
                {
                    "name": name,
                    "ts": float(ev.get("ts", 0.0)),
                    "dur": dur,
                    "cause": cause,
                }
            )
    stalls.sort(key=lambda item: (-item["dur"], item["ts"]))
    return stalls


def analyze_trace_timeline(events: list[dict], *, min_stall_us: float = 100.0) -> dict:
    """Parse Chrome/Perfetto JSON trace events to compute GPU utilization & launch-bubble ratio.

    Key invariant: overlapping multi-stream GPU kernels MUST be interval-merged before dividing
    by `total_span_us` so `gpu_utilization` never exceeds 1.0!
    """
    complete = [ev for ev in events if ev.get("ph") == "X" and float(ev.get("dur", 0.0)) > 0.0]
    if not complete:
        return {
            "total_span_us": 0.0,
            "gpu_active_us": 0.0,
            "raw_gpu_sum_us": 0.0,
            "gpu_utilization": 0.0,
            "launch_bubble_us": 0.0,
            "bubble_ratio": 0.0,
            "kernel_count": 0,
            "avg_kernel_dur_us": 0.0,
            "sync_stall_count": 0,
            "bottleneck_class": "empty",
        }

    min_ts = min(float(ev["ts"]) for ev in complete)
    max_end = max(float(ev["ts"]) + float(ev["dur"]) for ev in complete)
    total_span_us = max(0.0, max_end - min_ts)

    gpu_intervals: list[tuple[float, float]] = []
    raw_gpu_sum_us = 0.0
    for ev in complete:
        cat = str(ev.get("cat", "")).lower()
        if cat in GPU_CATEGORIES or cat.startswith("gpu"):
            ts = float(ev["ts"])
            dur = float(ev["dur"])
            gpu_intervals.append((ts, ts + dur))
            raw_gpu_sum_us += dur

    merged_gpu = merge_intervals(gpu_intervals)
    gpu_active_us = sum(e - s for s, e in merged_gpu)
    gpu_utilization = (gpu_active_us / total_span_us) if total_span_us > 0 else 0.0
    launch_bubble_us = max(0.0, total_span_us - gpu_active_us)
    bubble_ratio = (launch_bubble_us / total_span_us) if total_span_us > 0 else 0.0

    stalls = detect_sync_stalls(complete, min_stall_us=min_stall_us)
    stall_total_us = sum(s["dur"] for s in stalls)

    if total_span_us > 0 and (stall_total_us / total_span_us) >= 0.20:
        bottleneck_class = "sync_stalled"
    elif bubble_ratio >= 0.35:
        bottleneck_class = "cpu_launch_bound"
    else:
        bottleneck_class = "gpu_busy_bound"

    kernel_count = len(gpu_intervals)
    return {
        "total_span_us": round(total_span_us, 3),
        "gpu_active_us": round(gpu_active_us, 3),
        "raw_gpu_sum_us": round(raw_gpu_sum_us, 3),
        "gpu_utilization": round(gpu_utilization, 6),
        "launch_bubble_us": round(launch_bubble_us, 3),
        "bubble_ratio": round(bubble_ratio, 6),
        "kernel_count": kernel_count,
        "avg_kernel_dur_us": round(raw_gpu_sum_us / kernel_count, 3) if kernel_count else 0.0,
        "sync_stall_count": len(stalls),
        "bottleneck_class": bottleneck_class,
    }


def detect_graph_break_hotspots(
    break_events: list[dict],
    *,
    total_ops: int | None = None,
) -> dict:
    """Aggregate TorchDynamo graph-break records into ranked hotspots and fusion efficiency."""
    grouped: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    total_recompiles = 0

    for ev in break_events:
        loc = str(ev.get("location", "<unknown>"))
        reason = str(ev.get("reason", "unknown"))
        recomp = int(ev.get("recompiles", 0))
        grouped[(loc, reason)][0] += 1
        grouped[(loc, reason)][1] += recomp
        total_recompiles += recomp

    hotspots = [
        {"location": loc, "reason": reason, "count": cnt, "recompiles": recomp}
        for (loc, reason), (cnt, recomp) in grouped.items()
    ]
    hotspots.sort(key=lambda h: (-h["count"], -h["recompiles"], h["location"], h["reason"]))

    break_count = len(break_events)
    subgraph_count = break_count + 1
    if total_ops is not None and total_ops > 0:
        fusion_eff = max(0.0, min(1.0, (total_ops - break_count) / total_ops))
    else:
        fusion_eff = 1.0 / subgraph_count

    return {
        "break_count": break_count,
        "subgraph_count": subgraph_count,
        "total_recompiles": total_recompiles,
        "fusion_efficiency": round(fusion_eff, 6),
        "hotspots": hotspots,
    }


def estimate_fusion_speedup(
    num_ops: int,
    tensor_bytes: int,
    hbm_bw_gbps: float,
    launch_us: float = 15.0,
) -> dict[str, float | int]:
    """First-order HBM bandwidth + launch-overhead speedup model for fusing K elementwise ops.

    Traffic_eager = 2 * K * N,  Traffic_fused = 2 * N.
    T_eager = Traffic_eager / BW + K * t_launch,  T_fused = Traffic_fused / BW + t_launch.
    """
    if num_ops < 1 or tensor_bytes <= 0 or hbm_bw_gbps <= 0 or launch_us < 0:
        raise ValueError("Invalid fusion speedup parameters")

    eager_traffic = 2 * num_ops * tensor_bytes
    fused_traffic = 2 * tensor_bytes
    bytes_per_us = hbm_bw_gbps * 1000.0  # GB/s == 10^9 B/s == 10^3 B/us

    eager_us = (eager_traffic / bytes_per_us) + num_ops * launch_us
    fused_us = (fused_traffic / bytes_per_us) + launch_us
    return {
        "eager_traffic_bytes": eager_traffic,
        "fused_traffic_bytes": fused_traffic,
        "traffic_reduction": num_ops,
        "eager_us": round(eager_us, 4),
        "fused_us": round(fused_us, 4),
        "speedup": round(eager_us / fused_us, 4),
    }
```

</details>
