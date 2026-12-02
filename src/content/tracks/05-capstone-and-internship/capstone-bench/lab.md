---
noteTitle: 动手实验代码
order: 1
---

# 压测复盘与展示站蒸馏 · 动手实验代码

## Lab · 控制变量 A/B 消融压测与统计门禁引擎 (`capstone-bench`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node capstone-bench` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，补全线性插值分位数 `percentile`、固定种子 `bootstrap_median_ci`、带 Warmup 剔除的 `summarize_variant`、显著性与质量回归判定 `compare_ablation` 及 Markdown 报告生成器；
  3. 反复运行 `python scripts/run-labs.py --node capstone-bench` 直到全部测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node capstone-bench --mode bugs`，观察未剔除预热尖刺、平均值掩盖 P99 长尾以及静默质量掉点三大压测失真陷阱；
  5. 参考实现位于 `solution.py`。

## 实验目标
1. 构建可直接嵌入 CI 与论文/展示站复盘的统计严谨 A/B 消融聚合器（P50/P95/P99 + 95% Bootstrap CI + 内存增量 + 质量回归门禁）。
2. 确保任何“提速 2× 但通过率暴跌”的伪优化都被自动拦截为 `BLOCK_QUALITY_REGRESSION`。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): Controlled A/B Ablation & Percentile Statistics Engine.

Complete all TODO functions below so `test_correctness.py` passes!
Run:
    python scripts/run-labs.py --node capstone-bench
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class BenchSample:
    """One recorded benchmark request sample."""

    latency_ms: float
    ttft_ms: float
    peak_mem_mb: float
    passed: bool


@dataclass(frozen=True)
class VariantSummary:
    """Aggregated percentile, CI, memory, and pass-rate summary for one ablation variant."""

    name: str
    valid_n: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    ttft_p95_ms: float
    ci95_p50: tuple[float, float]
    peak_mem_mb: float
    pass_rate: float


@dataclass(frozen=True)
class RegressionReport:
    """Statistical comparison and ship/block verdict between Baseline and Candidate."""

    baseline: str
    candidate: str
    speedup_p50: float
    speedup_p95: float
    mem_delta_mb: float
    pass_rate_delta: float
    significant_improvement: bool
    quality_regressed: bool
    verdict: str  # "SHIP_IMPROVED" | "BLOCK_QUALITY_REGRESSION" | "NO_SIGNIFICANT_GAIN"


def percentile(values: Sequence[float], p: float) -> float:
    """Exact linear-interpolation percentile on `values` for `p in [0.0, 1.0]`.

    Requirements:
    - Raise `ValueError` if `values` is empty or `p < 0.0` or `p > 1.0`.
    - Sort a copy of `values`: `s = sorted(values)`.
    - Compute fractional position `pos = p * (len(s) - 1)`, `lo = floor(pos)`, `hi = ceil(pos)`,
      and linearly interpolate `s[lo] + (pos - lo) * (s[hi] - s[lo])`.
    """
    raise NotImplementedError("TODO: implement linear-interpolation percentile")


def bootstrap_median_ci(
    values: Sequence[float],
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute deterministic seeded bootstrap confidence interval `(lo, hi)` for the median.

    Requirements:
    - Validate `values` non-empty, `n_boot >= 10`, and `0.0 < alpha < 1.0`.
    - Use `rng = random.Random(seed)` and draw `n_boot` bootstrap resamples of length `len(values)`
      via `rng.choices(values, k=len(values))`, computing `statistics.median(sample)` each time.
    - Return `(percentile(boot_medians, alpha / 2.0), percentile(boot_medians, 1.0 - alpha / 2.0))`.
    """
    raise NotImplementedError("TODO: implement deterministic bootstrap_median_ci")


def summarize_variant(
    name: str,
    samples: Sequence[BenchSample],
    warmup_ratio: float = 0.1,
    n_boot: int = 500,
    seed: int = 42,
) -> VariantSummary:
    """Trim leading warmup samples and compute P50/P95/P99, CI, peak memory, and pass rate.

    Requirements:
    - Validate `0.0 <= warmup_ratio < 1.0` and at least 1 sample remains after dropping
      `drop_n = int(len(samples) * warmup_ratio)` leading samples.
    - Compute:
      - `p50_ms`, `p95_ms`, `p99_ms` from trimmed `latency_ms`
      - `ttft_p95_ms` from trimmed `ttft_ms`
      - `ci95_p50` via `bootstrap_median_ci(latencies, n_boot=n_boot, alpha=0.05, seed=seed)`
      - `peak_mem_mb = max(s.peak_mem_mb for s in trimmed)`
      - `pass_rate = sum(1 for s in trimmed if s.passed) / len(trimmed)`
    """
    raise NotImplementedError("TODO: implement warmup-trimmed summarize_variant")


def compare_ablation(
    baseline: VariantSummary,
    candidate: VariantSummary,
    max_pass_drop: float = 0.01,
) -> RegressionReport:
    """Compare candidate against baseline with statistical significance & quality regression gate.

    Rules:
    - `speedup_p50 = baseline.p50_ms / candidate.p50_ms`
    - `speedup_p95 = baseline.p95_ms / candidate.p95_ms`
    - `mem_delta_mb = candidate.peak_mem_mb - baseline.peak_mem_mb`
    - `pass_rate_delta = candidate.pass_rate - baseline.pass_rate`
    - `significant_improvement = candidate.ci95_p50[1] < baseline.ci95_p50[0]`
      (non-overlapping 95% CIs strictly favoring candidate!)
    - `quality_regressed = pass_rate_delta < -max_pass_drop`
    - `verdict`:
      - `"BLOCK_QUALITY_REGRESSION"` if `quality_regressed`
      - `"SHIP_IMPROVED"` if `significant_improvement`
      - `"NO_SIGNIFICANT_GAIN"` otherwise
    """
    raise NotImplementedError("TODO: implement compare_ablation with regression gating")


def render_ablation_markdown(
    baseline: VariantSummary,
    candidates: Sequence[VariantSummary],
    max_pass_drop: float = 0.01,
) -> str:
    """Render a GitHub-Flavored Markdown ablation table comparing baseline + all candidates.

    Table columns MUST include:
    `| Variant | N | P50 (95% CI) | P95 | P99 | Speedup | Mem Delta (MB) | Pass Rate | Verdict |`
    - Row 1 is `baseline` with speedup `1.00x`, mem delta `+0.0`, verdict `BASELINE`.
    - Subsequent rows evaluate each candidate via `compare_ablation(baseline, cand, max_pass_drop)`.
    """
    raise NotImplementedError("TODO: implement render_ablation_markdown")
```

## `test_correctness.py`

```python
import importlib
import os
import random
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

TARGET = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
BenchSample = TARGET.BenchSample
percentile = TARGET.percentile
bootstrap_median_ci = TARGET.bootstrap_median_ci
summarize_variant = TARGET.summarize_variant
compare_ablation = TARGET.compare_ablation
render_ablation_markdown = TARGET.render_ablation_markdown


class TestCapstoneBenchEngine(unittest.TestCase):
    def test_percentile_linear_interpolation_and_validation(self):
        vals = [40.0, 10.0, 30.0, 20.0]
        self.assertAlmostEqual(percentile(vals, 0.0), 10.0)
        self.assertAlmostEqual(percentile(vals, 0.5), 25.0)
        self.assertAlmostEqual(percentile(vals, 0.25), 17.5)
        self.assertAlmostEqual(percentile(vals, 1.0), 40.0)
        with self.assertRaises(ValueError):
            percentile([], 0.5)
        with self.assertRaises(ValueError):
            percentile(vals, 1.5)

    def test_warmup_trimming_removes_cold_start_outliers(self):
        # First 5 samples (10% of 50) are huge cold-start CUDA Graph compile spikes!
        cold = [BenchSample(latency_ms=5000.0, ttft_ms=4500.0, peak_mem_mb=12000.0, passed=True) for _ in range(5)]
        steady = [BenchSample(latency_ms=100.0 + (i % 5), ttft_ms=30.0, peak_mem_mb=8200.0, passed=True) for i in range(45)]
        s_trimmed = summarize_variant("steady", cold + steady, warmup_ratio=0.1)
        s_raw = summarize_variant("raw", cold + steady, warmup_ratio=0.0)

        self.assertEqual(s_trimmed.valid_n, 45)
        self.assertLess(s_trimmed.p99_ms, 110.0)
        self.assertGreater(s_raw.p99_ms, 4000.0)
        self.assertEqual(s_trimmed.peak_mem_mb, 8200.0)

    def test_bootstrap_ci_is_deterministic_and_brackets_median(self):
        rng = random.Random(123)
        data = [rng.gauss(200.0, 15.0) for _ in range(80)]
        ci1 = bootstrap_median_ci(data, n_boot=300, seed=7)
        ci2 = bootstrap_median_ci(data, n_boot=300, seed=7)
        self.assertEqual(ci1, ci2)
        med = percentile(data, 0.5)
        self.assertLessEqual(ci1[0], med)
        self.assertGreaterEqual(ci1[1], med)

    def test_ablation_ships_significant_speedup_and_blocks_quality_regression(self):
        rng = random.Random(9)
        base_samples = [BenchSample(rng.gauss(400.0, 15.0), 120.0, 10000.0, True) for _ in range(60)]
        fast_ok = [BenchSample(rng.gauss(180.0, 10.0), 40.0, 10500.0, True) for _ in range(60)]
        fast_broken = [
            BenchSample(rng.gauss(150.0, 10.0), 35.0, 9500.0, (i % 5 != 0))  # 80% pass rate!
            for i in range(60)
        ]

        b = summarize_variant("B0", base_samples)
        o1 = summarize_variant("O1_prefix_xgrammar", fast_ok)
        bad = summarize_variant("O2_over_quantized", fast_broken)

        rep_ok = compare_ablation(b, o1)
        self.assertEqual(rep_ok.verdict, "SHIP_IMPROVED")
        self.assertTrue(rep_ok.significant_improvement)
        self.assertFalse(rep_ok.quality_regressed)
        self.assertGreater(rep_ok.speedup_p50, 2.0)
        self.assertAlmostEqual(rep_ok.mem_delta_mb, 500.0, places=3)

        rep_bad = compare_ablation(b, bad)
        self.assertEqual(rep_bad.verdict, "BLOCK_QUALITY_REGRESSION")
        self.assertTrue(rep_bad.quality_regressed)

    def test_markdown_report_contains_required_columns_and_verdicts(self):
        base = summarize_variant("B0", [BenchSample(300.0, 100.0, 8000.0, True) for _ in range(20)])
        cand = summarize_variant("O1", [BenchSample(150.0, 40.0, 8400.0, True) for _ in range(20)])
        md = render_ablation_markdown(base, [cand])
        self.assertIn("| Variant | N | P50 (95% CI) | P95 | P99 | Speedup | Mem Delta (MB) | Pass Rate | Verdict |", md)
        self.assertIn("`B0`", md)
        self.assertIn("`O1`", md)
        self.assertIn("2.00x", md)
        self.assertIn("+400.0", md)
        self.assertIn("`SHIP_IMPROVED`", md)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`capstone-bench`).

Demonstrates 3 classic benchmark distortion traps against `solution.py`:
  1. Forgetting warmup trimming lets cold-start compilation spikes inflate P99 by 30x.
  2. Reporting arithmetic Mean hides catastrophic P99 tail latency blowups.
  3. Shipping a 2.5x speedup without quality gating passes silent 15% accuracy regression.
"""

from __future__ import annotations

from solution import BenchSample, compare_ablation, percentile, summarize_variant


def drill_1_untrimmed_warmup_distortion() -> None:
    samples = [BenchSample(3500.0, 3000.0, 12000.0, True) for _ in range(4)] + [
        BenchSample(100.0 + (i % 4), 25.0, 8000.0, True) for i in range(46)
    ]
    untrimmed = summarize_variant("no_trim", samples, warmup_ratio=0.0)
    trimmed = summarize_variant("trimmed_10pct", samples, warmup_ratio=0.1)
    assert untrimmed.p99_ms > trimmed.p99_ms * 25.0
    print(
        f"[BUG 1 REPRODUCED] Untrimmed warmup inflated P99 from {trimmed.p99_ms:.1f}ms -> {untrimmed.p99_ms:.1f}ms"
    )


def drill_2_mean_hides_tail_blowup() -> None:
    lats = [25.0] * 97 + [1200.0, 1800.0, 2400.0]
    mean_ms = sum(lats) / len(lats)
    p99_ms = percentile(lats, 0.99)
    assert mean_ms < 90.0 and p99_ms > 1800.0
    print(
        f"[BUG 2 REPRODUCED] Mean latency looks calm ({mean_ms:.1f}ms) while P99 exploded to {p99_ms:.1f}ms ({p99_ms/mean_ms:.1f}x!)"
    )


def drill_3_silent_quality_regression_blocked() -> None:
    base = summarize_variant("B0", [BenchSample(400.0, 100.0, 9000.0, True) for _ in range(40)])
    bad_fast = summarize_variant(
        "aggressive_int3",
        [BenchSample(160.0, 35.0, 5000.0, i % 6 != 0) for i in range(40)],
    )
    rep = compare_ablation(base, bad_fast)
    assert rep.speedup_p50 > 2.0 and rep.verdict == "BLOCK_QUALITY_REGRESSION"
    print(
        f"[BUG 3 REPRODUCED] Candidate achieved {rep.speedup_p50:.2f}x speedup but dropped pass rate by "
        f"{rep.pass_rate_delta*100:.1f}% -> gate verdict: {rep.verdict}"
    )


if __name__ == "__main__":
    drill_1_untrimmed_warmup_distortion()
    drill_2_mean_hides_tail_blowup()
    drill_3_silent_quality_regression_blocked()
    print("All 3 Capstone Benchmark fault-injection drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): Controlled A/B Ablation & Percentile Statistics Engine."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class BenchSample:
    """One recorded benchmark request sample."""

    latency_ms: float
    ttft_ms: float
    peak_mem_mb: float
    passed: bool


@dataclass(frozen=True)
class VariantSummary:
    """Aggregated percentile, CI, memory, and pass-rate summary for one ablation variant."""

    name: str
    valid_n: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    ttft_p95_ms: float
    ci95_p50: tuple[float, float]
    peak_mem_mb: float
    pass_rate: float


@dataclass(frozen=True)
class RegressionReport:
    """Statistical comparison and ship/block verdict between Baseline and Candidate."""

    baseline: str
    candidate: str
    speedup_p50: float
    speedup_p95: float
    mem_delta_mb: float
    pass_rate_delta: float
    significant_improvement: bool
    quality_regressed: bool
    verdict: str


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        raise ValueError("values must be non-empty")
    if p < 0.0 or p > 1.0:
        raise ValueError("p must be in [0.0, 1.0]")
    s = sorted(values)
    pos = p * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def bootstrap_median_ci(
    values: Sequence[float],
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    if not values:
        raise ValueError("values must be non-empty")
    if n_boot < 10 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid bootstrap parameters")
    rng = random.Random(seed)
    n = len(values)
    medians = [float(statistics.median(rng.choices(values, k=n))) for _ in range(n_boot)]
    return percentile(medians, alpha / 2.0), percentile(medians, 1.0 - alpha / 2.0)


def summarize_variant(
    name: str,
    samples: Sequence[BenchSample],
    warmup_ratio: float = 0.1,
    n_boot: int = 500,
    seed: int = 42,
) -> VariantSummary:
    if not (0.0 <= warmup_ratio < 1.0):
        raise ValueError("warmup_ratio must be in [0.0, 1.0)")
    drop_n = int(len(samples) * warmup_ratio)
    trimmed = samples[drop_n:]
    if not trimmed:
        raise ValueError("No valid samples left after warmup trimming")

    lats = [s.latency_ms for s in trimmed]
    ttfts = [s.ttft_ms for s in trimmed]
    return VariantSummary(
        name=name,
        valid_n=len(trimmed),
        p50_ms=percentile(lats, 0.50),
        p95_ms=percentile(lats, 0.95),
        p99_ms=percentile(lats, 0.99),
        ttft_p95_ms=percentile(ttfts, 0.95),
        ci95_p50=bootstrap_median_ci(lats, n_boot=n_boot, alpha=0.05, seed=seed),
        peak_mem_mb=max(s.peak_mem_mb for s in trimmed),
        pass_rate=sum(1 for s in trimmed if s.passed) / len(trimmed),
    )


def compare_ablation(
    baseline: VariantSummary,
    candidate: VariantSummary,
    max_pass_drop: float = 0.01,
) -> RegressionReport:
    if candidate.p50_ms <= 0 or candidate.p95_ms <= 0:
        raise ValueError("Latencies must be strictly positive")
    speedup_p50 = baseline.p50_ms / candidate.p50_ms
    speedup_p95 = baseline.p95_ms / candidate.p95_ms
    mem_delta_mb = candidate.peak_mem_mb - baseline.peak_mem_mb
    pass_rate_delta = candidate.pass_rate - baseline.pass_rate
    significant = candidate.ci95_p50[1] < baseline.ci95_p50[0]
    regressed = pass_rate_delta < -max_pass_drop
    if regressed:
        verdict = "BLOCK_QUALITY_REGRESSION"
    elif significant:
        verdict = "SHIP_IMPROVED"
    else:
        verdict = "NO_SIGNIFICANT_GAIN"
    return RegressionReport(
        baseline=baseline.name,
        candidate=candidate.name,
        speedup_p50=speedup_p50,
        speedup_p95=speedup_p95,
        mem_delta_mb=mem_delta_mb,
        pass_rate_delta=pass_rate_delta,
        significant_improvement=significant,
        quality_regressed=regressed,
        verdict=verdict,
    )


def render_ablation_markdown(
    baseline: VariantSummary,
    candidates: Sequence[VariantSummary],
    max_pass_drop: float = 0.01,
) -> str:
    lines = [
        "| Variant | N | P50 (95% CI) | P95 | P99 | Speedup | Mem Delta (MB) | Pass Rate | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        (
            f"| `{baseline.name}` | {baseline.valid_n} | "
            f"{baseline.p50_ms:.1f} [{baseline.ci95_p50[0]:.1f}, {baseline.ci95_p50[1]:.1f}] | "
            f"{baseline.p95_ms:.1f} | {baseline.p99_ms:.1f} | 1.00x | +0.0 | "
            f"{baseline.pass_rate * 100:.1f}% | `BASELINE` |"
        ),
    ]
    for cand in candidates:
        rep = compare_ablation(baseline, cand, max_pass_drop=max_pass_drop)
        sign = "+" if rep.mem_delta_mb >= 0 else ""
        lines.append(
            f"| `{cand.name}` | {cand.valid_n} | "
            f"{cand.p50_ms:.1f} [{cand.ci95_p50[0]:.1f}, {cand.ci95_p50[1]:.1f}] | "
            f"{cand.p95_ms:.1f} | {cand.p99_ms:.1f} | **{rep.speedup_p50:.2f}x** | "
            f"{sign}{rep.mem_delta_mb:.1f} | {cand.pass_rate * 100:.1f}% | `{rep.verdict}` |"
        )
    return "\n".join(lines)
```

</details>
