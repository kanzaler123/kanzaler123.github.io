---
noteTitle: 动手实验代码
order: 1
---

# nsys/ncu 剖析与互联 · 动手实验代码

## Lab Kata · Nsight Systems/Compute 四大性能反模式自动诊断诊所 (`nsys-ncu-cluster`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，无需安装 Nsight 即可掌握时间线重叠数学与 4 大性能病灶诊断规则）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node nsys-ncu-cluster --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `interval_union_duration` & `interval_overlap_duration`：精确区间并集与双指针重叠计算；
   - `diagnose_trace_antipatterns`：自动识别并定位四大经典性能反模式（`host_device_sync_stall`、`launch_bound_tiny_kernels`、`uncoalesced_hbm_low_throughput`、`unoverlapped_nccl_comm_bubble`）。
3. **跑绿灯**：`python scripts/run-labs.py --node nsys-ncu-cluster`
4. **故障注入演练**：`python scripts/run-labs.py --node nsys-ncu-cluster --mode bugs`（复现“nvidia-smi 99% 假象”与“小核气泡 + 串行 NCCL 双杀 MFU”）
5. **参考答案**：`python scripts/run-labs.py --node nsys-ncu-cluster --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Automated Nsight Systems/Compute Trace & Kernel Anti-Pattern Clinic.

运行验证：
  python scripts/run-labs.py --node nsys-ncu-cluster --mode exercise
核对参考答案：
  python scripts/run-labs.py --node nsys-ncu-cluster --mode solution
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TraceEvent:
    name: str
    stream: str
    category: str       # "compute", "nccl", "cuda_api", "h2d"
    start_us: float
    dur_us: float

    @property
    def end_us(self) -> float:
        return self.start_us + self.dur_us


@dataclass(frozen=True)
class KernelMetrics:
    name: str
    dur_us: float
    compute_sol_pct: float
    memory_sol_pct: float
    global_load_eff_pct: float
    warp_stall_top: str


def interval_union_duration(intervals: list[tuple[float, float]]) -> float:
    """Compute exact union duration of potentially overlapping `(start, end)` time intervals."""
    # TODO(Kata): 排序并合并重叠时间区间，返回并集总时长
    raise NotImplementedError("TODO(Kata): implement interval_union_duration")


def interval_overlap_duration(
    a_intervals: list[tuple[float, float]],
    b_intervals: list[tuple[float, float]],
) -> float:
    """Compute exact overlapped duration between two sets of `(start, end)` time intervals."""
    # TODO(Kata): 合并两组区间后用双指针计算精确重叠时长（用于衡量 NCCL 通信与计算流的重叠率）
    raise NotImplementedError("TODO(Kata): implement interval_overlap_duration")


def diagnose_trace_antipatterns(
    events: list[TraceEvent],
    kernels: list[KernelMetrics],
) -> dict:
    """Diagnose 4 classic GPU performance anti-patterns from nsys trace events & ncu kernel metrics.

    Detection rules:
      1. "host_device_sync_stall": cuda_api sync events (`Synchronize`/`sync` in name) covering >= 15%
         of wall_us OR (>= 3 sync events and gpu_idle_ratio >= 25%).
      2. "launch_bound_tiny_kernels": >= 10 compute events with median dur_us < 15.0 and gpu_idle_ratio >= 20%.
      3. "uncoalesced_hbm_low_throughput": any KernelMetrics with `global_load_eff_pct < 50.0`.
      4. "unoverlapped_nccl_comm_bubble": nccl_total_us > 0 and `(nccl_total_us - nccl_overlap_us) / nccl_total_us >= 0.50`.

    Return dict with:
      - "findings": list of triggered bug tags
      - "recommendations": dict mapping each triggered tag to an actionable fix string
      - "metrics": dict containing "wall_us", "gpu_idle_ratio", "sync_count", "sync_ratio",
        "compute_kernel_count", "median_compute_kernel_us", "uncoalesced_kernels",
        "nccl_total_us", "nccl_exposed_ratio".
    """
    # TODO(Kata): 实现四大 nsys/ncu 性能反模式（隐式同步、零碎小核、非合并访存、未重叠 NCCL 气泡）自动诊断器
    raise NotImplementedError("TODO(Kata): implement diagnose_trace_antipatterns")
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

TraceEvent = mod.TraceEvent
KernelMetrics = mod.KernelMetrics
interval_union_duration = mod.interval_union_duration
interval_overlap_duration = mod.interval_overlap_duration
diagnose_trace_antipatterns = mod.diagnose_trace_antipatterns


class TestNsysNcuClinic(unittest.TestCase):
    def test_interval_union_and_overlap_exact_geometry(self):
        a = [(0.0, 10.0), (5.0, 20.0), (30.0, 40.0)]
        b = [(15.0, 35.0)]
        self.assertAlmostEqual(interval_union_duration(a), 30.0, places=6)
        # Overlap with [15,35]: [15,20] (5) + [30,35] (5) = 10
        self.assertAlmostEqual(interval_overlap_duration(a, b), 10.0, places=6)

    def test_detects_all_four_classic_antipatterns(self):
        # 1) Host-device sync stall + 2) Launch-bound tiny kernels + 4) Unoverlapped NCCL
        events = [TraceEvent(f"tiny_{i}", "compute", "compute", i * 20.0, 4.0) for i in range(12)]
        events.extend(
            [
                TraceEvent("cudaStreamSynchronize", "cpu", "cuda_api", 240.0, 120.0),
                TraceEvent("ncclKernel_AllReduce", "nccl", "nccl", 360.0, 200.0),
            ]
        )
        # 3) Uncoalesced HBM kernel
        kernels = [
            KernelMetrics(
                name="strided_col_sum",
                dur_us=180.0,
                compute_sol_pct=12.0,
                memory_sol_pct=18.0,
                global_load_eff_pct=25.0,
                warp_stall_top="Stall Long Scoreboard",
            )
        ]
        res = diagnose_trace_antipatterns(events, kernels)
        self.assertEqual(
            set(res["findings"]),
            {
                "host_device_sync_stall",
                "launch_bound_tiny_kernels",
                "uncoalesced_hbm_low_throughput",
                "unoverlapped_nccl_comm_bubble",
            },
        )
        self.assertAlmostEqual(res["metrics"]["nccl_exposed_ratio"], 1.0, places=5)
        self.assertEqual(res["metrics"]["uncoalesced_kernels"], ["strided_col_sum"])

    def test_healthy_overlapped_trace_reports_zero_antipatterns(self):
        events = [
            TraceEvent("flash_attn_fwd", "compute", "compute", 0.0, 300.0),
            TraceEvent("gemm_mlp_bwd", "compute", "compute", 300.0, 300.0),
            TraceEvent("ncclKernel_ReduceScatter", "nccl", "nccl", 50.0, 220.0),
            TraceEvent("ncclKernel_AllGather", "nccl", "nccl", 320.0, 220.0),
        ]
        kernels = [
            KernelMetrics(
                name="flash_attn_fwd",
                dur_us=300.0,
                compute_sol_pct=82.0,
                memory_sol_pct=45.0,
                global_load_eff_pct=96.0,
                warp_stall_top="Stall Math Pipe Throttle",
            )
        ]
        res = diagnose_trace_antipatterns(events, kernels)
        self.assertEqual(res["findings"], [])
        self.assertAlmostEqual(res["metrics"]["nccl_exposed_ratio"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Fake 99% GPU-Util Illusion & Serialized NCCL Bubble."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import KernelMetrics, TraceEvent, diagnose_trace_antipatterns


def drill_1_nvidia_smi_99_percent_util_hides_uncoalesced_and_sync_bugs() -> None:
    """Fault 1: Uncoalesced kernel runs continuously (nvidia-smi says 99%!) while real SOL throughput is <15%."""
    print("=== Drill 1: nvidia-smi 报 99% 利用率，实则深陷非合并访存与同步空泡 ===")
    events = [
        TraceEvent("naive_strided_gemm", "stream0", "compute", 0.0, 200.0),
        TraceEvent("cudaStreamSynchronize", "cpu", "cuda_api", 200.0, 120.0),
        TraceEvent("naive_strided_gemm", "stream0", "compute", 320.0, 200.0),
        TraceEvent("cudaStreamSynchronize", "cpu", "cuda_api", 520.0, 120.0),
    ]
    kernels = [
        KernelMetrics(
            name="naive_strided_gemm",
            dur_us=200.0,
            compute_sol_pct=9.5,
            memory_sol_pct=14.0,
            global_load_eff_pct=12.5,
            warp_stall_top="Stall Long Scoreboard",
        )
    ]
    diag = diagnose_trace_antipatterns(events, kernels)
    print(f"  命中反模式 = {diag['findings']}")
    print(f"  GPU 空泡率 = {diag['metrics']['gpu_idle_ratio']*100:.1f}% | 同步占比 = {diag['metrics']['sync_ratio']*100:.1f}% | 病灶 Kernel = {diag['metrics']['uncoalesced_kernels']}")
    assert "host_device_sync_stall" in diag["findings"]
    assert "uncoalesced_hbm_low_throughput" in diag["findings"]
    print("  [根治] 绝不轻信 nvidia-smi GPU-Util，用 nsys 抓时间线同步空泡 + ncu 看 SOL% 与 Global Load Sector 效率。\n")


def drill_2_launch_bound_tiny_kernels_and_unoverlapped_nccl() -> None:
    """Fault 2: 20 tiny unfused kernels + serialized NCCL AllReduce kill training MFU."""
    print("=== Drill 2: 零碎小算子 Launch-bound + 串行 NCCL 通信气泡双杀 MFU ===")
    # 20 tiny 4us kernels spaced 25us apart (CPU dispatch gap = 21us each!) + 300us serial NCCL at end
    events = [TraceEvent(f"elem_{i}", "stream0", "compute", i * 25.0, 4.0) for i in range(20)]
    events.append(TraceEvent("ncclKernel_AllReduce", "comm_stream", "nccl", 500.0, 300.0))

    diag = diagnose_trace_antipatterns(events, kernels=[])
    print(f"  命中反模式 = {diag['findings']}")
    print(f"  中位算子耗时 = {diag['metrics']['median_compute_kernel_us']:.1f} us | NCCL 暴露占比 = {diag['metrics']['nccl_exposed_ratio']*100:.1f}%")
    assert "launch_bound_tiny_kernels" in diag["findings"]
    assert "unoverlapped_nccl_comm_bubble" in diag["findings"]

    # Fix: fused compute (400us) overlapped on separate stream with 300us NCCL -> clean!
    fixed_events = [
        TraceEvent("fused_gemm_bwd", "stream0", "compute", 0.0, 400.0),
        TraceEvent("ncclKernel_AllReduce", "comm_stream", "nccl", 50.0, 300.0),
    ]
    fixed_diag = diagnose_trace_antipatterns(fixed_events, kernels=[])
    print(f"  [修复后重叠] 命中反模式 = {fixed_diag['findings']} | NCCL 暴露占比 = {fixed_diag['metrics']['nccl_exposed_ratio']*100:.1f}%")
    assert fixed_diag["findings"] == []
    print("  [根治] 用 torch.compile / CUDA Graph 消除小算子气泡，并在独立 NCCL 流上做梯度分桶异步重叠。\n")


if __name__ == "__main__":
    drill_1_nvidia_smi_99_percent_util_hides_uncoalesced_and_sync_bugs()
    drill_2_launch_bound_tiny_kernels_and_unoverlapped_nccl()
    print("All Nsight Profiling & Cluster fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Automated Nsight Systems/Compute Trace & Kernel Anti-Pattern Clinic."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TraceEvent:
    name: str
    stream: str
    category: str       # "compute", "nccl", "cuda_api", "h2d"
    start_us: float
    dur_us: float

    @property
    def end_us(self) -> float:
        return self.start_us + self.dur_us


@dataclass(frozen=True)
class KernelMetrics:
    name: str
    dur_us: float
    compute_sol_pct: float
    memory_sol_pct: float
    global_load_eff_pct: float
    warp_stall_top: str


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def interval_union_duration(intervals: list[tuple[float, float]]) -> float:
    """Total non-overlapping duration covered by a list of `(start, end)` intervals."""
    return sum(max(0.0, e - s) for s, e in _merge_intervals(intervals))


def interval_overlap_duration(
    a_intervals: list[tuple[float, float]],
    b_intervals: list[tuple[float, float]],
) -> float:
    """Exact overlapped duration between two sets of `(start, end)` intervals."""
    ma = _merge_intervals(a_intervals)
    mb = _merge_intervals(b_intervals)
    i = j = 0
    overlap = 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            overlap += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def diagnose_trace_antipatterns(
    events: list[TraceEvent],
    kernels: list[KernelMetrics],
) -> dict:
    """Diagnose 4 classic GPU performance anti-patterns from nsys trace events & ncu kernel metrics.

    Detects:
      1. "host_device_sync_stall": sync API calls (`cudaStreamSynchronize` / `cudaDeviceSynchronize`)
         totaling >= 15% of trace wall time (or >= 3 sync stalls with GPU idle ratio >= 25%).
      2. "launch_bound_tiny_kernels": >= 10 compute kernels with median duration < 15 us and
         inter-kernel GPU idle ratio >= 20%.
      3. "uncoalesced_hbm_low_throughput": any kernel with `global_load_eff_pct < 50.0` (strided HBM access).
      4. "unoverlapped_nccl_comm_bubble": NCCL stream duration > 0 with exposed (non-overlapped with compute)
         fraction >= 50%.
    """
    findings: list[str] = []
    recommendations: dict[str, str] = {}

    compute_evs = [e for e in events if e.category == "compute"]
    nccl_evs = [e for e in events if e.category == "nccl"]
    sync_evs = [
        e
        for e in events
        if e.category == "cuda_api" and ("Synchronize" in e.name or "sync" in e.name.lower())
    ]

    all_starts = [e.start_us for e in events] or [0.0]
    all_ends = [e.end_us for e in events] or [1.0]
    wall_us = max(1e-6, max(all_ends) - min(all_starts))

    compute_intervals = [(e.start_us, e.end_us) for e in compute_evs]
    nccl_intervals = [(e.start_us, e.end_us) for e in nccl_evs]
    gpu_busy_us = interval_union_duration(compute_intervals + nccl_intervals)
    gpu_idle_ratio = max(0.0, 1.0 - gpu_busy_us / wall_us)

    # 1. Host-Device Sync Stall
    sync_total_us = interval_union_duration([(e.start_us, e.end_us) for e in sync_evs])
    sync_ratio = sync_total_us / wall_us
    if sync_evs and (sync_ratio >= 0.15 or (len(sync_evs) >= 3 and gpu_idle_ratio >= 0.25)):
        findings.append("host_device_sync_stall")
        recommendations["host_device_sync_stall"] = (
            "Remove per-step .item()/print()/cudaStreamSynchronize from hot loops; accumulate on GPU and sync every N steps."
        )

    # 2. Launch-Bound Tiny Kernels
    comp_durs = sorted(e.dur_us for e in compute_evs)
    median_kernel_us = comp_durs[len(comp_durs) // 2] if comp_durs else 0.0
    if len(compute_evs) >= 10 and median_kernel_us < 15.0 and gpu_idle_ratio >= 0.20:
        findings.append("launch_bound_tiny_kernels")
        recommendations["launch_bound_tiny_kernels"] = (
            "Fuse tiny elementwise kernels with torch.compile / Triton and capture steady-state decode with CUDA Graph."
        )

    # 3. Uncoalesced HBM Low-Throughput
    uncoalesced_kernels = [k.name for k in kernels if k.global_load_eff_pct < 50.0]
    if uncoalesced_kernels:
        findings.append("uncoalesced_hbm_low_throughput")
        recommendations["uncoalesced_hbm_low_throughput"] = (
            f"Fix strided global memory access in {uncoalesced_kernels}: map threadIdx.x to contiguous dim or stage via Shared Memory."
        )

    # 4. Unoverlapped NCCL Comm Bubble
    nccl_total_us = interval_union_duration(nccl_intervals)
    nccl_overlap_us = interval_overlap_duration(nccl_intervals, compute_intervals)
    nccl_exposed_ratio = (
        (nccl_total_us - nccl_overlap_us) / nccl_total_us if nccl_total_us > 0.0 else 0.0
    )
    if nccl_total_us > 0.0 and nccl_exposed_ratio >= 0.50:
        findings.append("unoverlapped_nccl_comm_bubble")
        recommendations["unoverlapped_nccl_comm_bubble"] = (
            "Move NCCL collectives to a dedicated async comm stream, enable gradient bucketing / FSDP2 prefetching, or check stragglers."
        )

    return {
        "findings": findings,
        "recommendations": recommendations,
        "metrics": {
            "wall_us": wall_us,
            "gpu_idle_ratio": gpu_idle_ratio,
            "sync_count": len(sync_evs),
            "sync_ratio": sync_ratio,
            "compute_kernel_count": len(compute_evs),
            "median_compute_kernel_us": median_kernel_us,
            "uncoalesced_kernels": uncoalesced_kernels,
            "nccl_total_us": nccl_total_us,
            "nccl_exposed_ratio": nccl_exposed_ratio,
        },
    }
```

</details>
