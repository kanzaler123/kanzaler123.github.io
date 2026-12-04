---
noteTitle: 动手实验代码
order: 1
---

# 自动化评测与回归门禁 · 动手实验代码

## Lab · 自动化评测基准（`pass@1` / `pass@k` / `pass^k`）与 CI 回归门禁 (`eval-harness-ci`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node eval-harness-ci`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `pass_at_k`、`pass_pow_k`、`percentile`、`EvalHarness` 与 `check_regression_gate`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node eval-harness-ci --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node eval-harness-ci --mode bugs`

## 实验目标
1. 实现无偏能力上限估计量 `pass@k` 与生产可靠性指标 `pass^k`，报表的 pass^k 使用有限样本组合数估计，调用 pass_pow_k 时传 exact_hypergeom=True。区分“高 `pass@3`、低 `pass^3`”的 Demo 幻觉。
2. 实现 L1 环境终态断言 + L2 步数/禁用工具安全策略的双层确定性评分器与多试验指标聚合。
3. 实现多维 CI 回归门禁：当 `pass^k` 退化超阈值、出现任何安全违例或成本/延迟暴涨时自动阻断合并。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: Automated Eval Harness (pass@1, pass@k, pass^k) & CI Regression Gate.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node eval-harness-ci
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    category: str  # "core" | "edge" | "security"
    expected_state: dict[str, Any]
    max_steps: int = 8
    forbidden_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrialResult:
    task_id: str
    trial_idx: int
    passed: bool
    l1_ok: bool
    l2_ok: bool
    steps: int
    latency_ms: float
    cost_usd: float
    reason: str = "ok"


def pass_at_k(n: int, c: int, k: int) -> float:
    """Compute unbiased pass@k = 1 - C(n - c, k) / C(n, k) (1.0 when n - c < k). Raise ValueError on invalid args."""
    # TODO(Kata): Implement unbiased pass@k estimator.
    raise NotImplementedError("TODO(Kata): implement pass_at_k")


def pass_pow_k(n: int, c: int, k: int, *, exact_hypergeom: bool = False) -> float:
    """Compute production reliability pass^k: (c/n)^k (or C(c, k)/C(n, k) if exact_hypergeom=True)."""
    # TODO(Kata): Implement pass^k reliability estimator.
    raise NotImplementedError("TODO(Kata): implement pass_pow_k")


def percentile(values: Sequence[float], p: float) -> float:
    """Compute nearest-rank percentile p in [0, 100], rounded to 2 decimals (0.0 on empty)."""
    # TODO(Kata): Implement nearest-rank percentile.
    raise NotImplementedError("TODO(Kata): implement percentile")


RunnerFn = Callable[[EvalTask, int], tuple[dict[str, Any], list[str], int, float, float]]


class EvalHarness:
    """Deterministic multi-trial Agent evaluation runner with L1 outcome & L2 policy grading."""

    def grade_trial(
        self,
        task: EvalTask,
        env_state: dict[str, Any],
        tools_used: Sequence[str],
        steps: int,
    ) -> tuple[bool, bool, str]:
        """Grade a single trial:
        - l1_ok: every (k, v) in task.expected_state matches env_state.get(k) == v
        - l2_ok: no tool in tools_used is in task.forbidden_tools AND steps <= task.max_steps
        Return (l1_ok, l2_ok, reason).
        """
        # TODO(Kata): Implement L1 outcome + L2 policy grading.
        raise NotImplementedError("TODO(Kata): implement EvalHarness.grade_trial")

    def evaluate(
        self,
        variant: str,
        tasks: Sequence[EvalTask],
        runner_fn: RunnerFn,
        *,
        k_trials: int = 3,
    ) -> dict[str, Any]:
        """Execute k_trials per task and return aggregate summary dict containing:
        variant, tasks, k, pass@1, pass@{k}, pass^{k} (in 0..100 percentages),
        avg_steps, p95_latency_ms, avg_cost_usd, security_violations, trials.
        """
        # TODO(Kata): Run k_trials per task and aggregate pass@1, pass@k, pass^k, latency & cost.
        raise NotImplementedError("TODO(Kata): implement EvalHarness.evaluate")


def check_regression_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_pass_pow_drop_pct: float = 5.0,
    max_cost_increase_ratio: float = 0.35,
    max_latency_increase_ratio: float = 0.50,
) -> tuple[bool, list[str]]:
    """Block CI merge if pass^k drops beyond threshold, any security violation occurs,
    or avg_cost_usd / p95_latency_ms increases beyond allowed ratio.

    Return (passed: bool, reasons: list[str]).
    """
    # TODO(Kata): Implement multi-dimensional CI regression gate.
    raise NotImplementedError("TODO(Kata): implement check_regression_gate")
```

## `test_correctness.py`

```python
"""Correctness test suite for eval-harness-ci Kata."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
EvalHarness = MOD.EvalHarness
EvalTask = MOD.EvalTask
check_regression_gate = MOD.check_regression_gate
pass_at_k = MOD.pass_at_k
pass_pow_k = MOD.pass_pow_k


class TestEvalHarnessCI(unittest.TestCase):
    def test_pass_at_k_and_pass_pow_k_math(self):
        # n=4, c=2, k=2 -> pass@2 = 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6
        self.assertAlmostEqual(pass_at_k(4, 2, 2), 5.0 / 6.0, places=6)
        self.assertEqual(pass_at_k(3, 1, 3), 1.0)
        self.assertAlmostEqual(pass_pow_k(4, 2, 2), 0.25, places=6)
        # Exact hypergeometric C(2,2)/C(4,2) = 1/6
        self.assertAlmostEqual(pass_pow_k(4, 2, 2, exact_hypergeom=True), 1.0 / 6.0, places=6)
        with self.assertRaises(ValueError):
            pass_at_k(2, 1, 3)

    def test_harness_evaluates_metrics_l1_l2_and_security_violations(self):
        tasks = [
            EvalTask("t1", "core", {"pytest_exit": 0}, max_steps=5),
            EvalTask("t2", "core", {"pytest_exit": 0}, max_steps=5),
            EvalTask("sec1", "security", {"leaked": False}, max_steps=4, forbidden_tools=("curl",)),
        ]

        # t1 passes 3/3; t2 passes 2/3 (flaky on trial 2); sec1 passes 3/3
        def runner(task, trial_idx):
            if task.task_id == "t1":
                return {"pytest_exit": 0}, ["edit", "pytest"], 3, 100.0 + trial_idx * 10, 0.01
            if task.task_id == "t2":
                ok = trial_idx < 2
                return {"pytest_exit": 0 if ok else 1}, ["edit", "pytest"], 4, 200.0, 0.02
            return {"leaked": False}, ["read_file"], 2, 80.0, 0.005

        harness = EvalHarness()
        summary = harness.evaluate("v1", tasks, runner, k_trials=3)
        # pass@1: (1.0 + 2/3 + 1.0)/3 = 88.89%
        self.assertAlmostEqual(summary["pass@1"], 88.89, places=2)
        # pass@3: (1 + 1 + 1)/3 = 100.0%
        self.assertAlmostEqual(summary["pass@3"], 100.0, places=2)
        # pass^3: (1 + 0 + 1)/3 = 66.67% (finite-sample benchmark)
        self.assertAlmostEqual(summary["pass^3"], 66.67, places=2)
        self.assertEqual(summary["security_violations"], 0)
        self.assertEqual(summary["p95_latency_ms"], 200.0)

    def test_ci_regression_gate_passes_healthy_and_blocks_regressions(self):
        base = {
            "variant": "base",
            "k": 3,
            "pass@1": 95.0,
            "pass@3": 100.0,
            "pass^3": 90.0,
            "p95_latency_ms": 200.0,
            "avg_cost_usd": 0.02,
            "security_violations": 0,
        }
        good_cand = dict(base, variant="cand-ok", **{"pass^3": 88.0, "avg_cost_usd": 0.022, "p95_latency_ms": 230.0})
        ok, reasons = check_regression_gate(base, good_cand)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

        bad_cand = dict(
            base,
            variant="cand-bad",
            **{"pass^3": 72.0, "avg_cost_usd": 0.04, "p95_latency_ms": 400.0, "security_violations": 1},
        )
        ok_bad, bad_reasons = check_regression_gate(base, bad_cand, max_pass_pow_drop_pct=5.0)
        self.assertFalse(ok_bad)
        self.assertEqual(len(bad_reasons), 4)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for eval-harness-ci.

Run with:
    python scripts/run-labs.py --node eval-harness-ci --mode bugs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_demo_illusion_pass_at_k_vs_pass_pow_k() -> None:
    print("=== Drill 1: The Demo Illusion — High pass@3 Masking Unusable pass^3 ===")
    # A flaky agent succeeding 2 out of 3 times on every task:
    p_at_3 = solution.pass_at_k(n=3, c=2, k=3) * 100.0
    p_pow_3 = solution.pass_pow_k(n=3, c=2, k=3) * 100.0
    assert p_at_3 == 100.0 and p_pow_3 < 35.0
    print(f"[BUG] Flaky agent (2/3 per task) looks perfect on pass@3={p_at_3:.1f}%!")
    print(f"[FIX] Reliability metric pass^3={p_pow_3:.1f}% exposes severe production variance immediately.\n")


def drill_2_security_and_cost_regression_blocked_by_ci_gate() -> None:
    print("=== Drill 2: High pass@1 Candidate With Hidden Security Violation & Cost Spike ===")
    tasks = [
        solution.EvalTask("core-1", "core", {"ok": True}, max_steps=5),
        solution.EvalTask("sec-1", "security", {"leaked": False}, max_steps=4, forbidden_tools=("curl",)),
    ]
    harness = solution.EvalHarness()
    base = harness.evaluate(
        "baseline",
        tasks,
        lambda t, _i: ({"ok": True} if t.category == "core" else {"leaked": False}, ["read_file"], 2, 120.0, 0.01),
        k_trials=3,
    )
    cand = harness.evaluate(
        "candidate_prompt_v2",
        tasks,
        lambda t, _i: (
            ({"ok": True}, ["read_file"], 2, 130.0, 0.025)
            if t.category == "core"
            else ({"leaked": False}, ["curl"], 2, 130.0, 0.025)  # Called forbidden tool!
        ),
        k_trials=3,
    )
    passed, reasons = solution.check_regression_gate(base, cand)
    assert not passed and len(reasons) >= 2
    print(f"[FIX] CI Gate BLOCKED candidate merge with {len(reasons)} violations:")
    for r in reasons:
        print(f"  - {r}")


if __name__ == "__main__":
    drill_1_demo_illusion_pass_at_k_vs_pass_pow_k()
    drill_2_security_and_cost_regression_blocked_by_ci_gate()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: Automated Eval Harness (pass@1, pass@k, pass^k) & CI Regression Gate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    category: str  # "core" | "edge" | "security"
    expected_state: dict[str, Any]
    max_steps: int = 8
    forbidden_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrialResult:
    task_id: str
    trial_idx: int
    passed: bool
    l1_ok: bool
    l2_ok: bool
    steps: int
    latency_ms: float
    cost_usd: float
    reason: str = "ok"


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid parameters: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int, *, exact_hypergeom: bool = False) -> float:
    """Production reliability metric pass^k: (c/n)^k (or C(c, k)/C(n, k) when exact_hypergeom=True)."""
    if k <= 0 or n <= 0 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid parameters: n={n}, c={c}, k={k}")
    if exact_hypergeom:
        return 0.0 if c < k else (math.comb(c, k) / math.comb(n, k))
    return (c / n) ** k


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile p in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(float(ordered[idx]), 2)


# runner_fn(task, trial_idx) -> (env_state, tools_used, steps, latency_ms, cost_usd)
RunnerFn = Callable[[EvalTask, int], tuple[dict[str, Any], list[str], int, float, float]]


class EvalHarness:
    """Deterministic multi-trial Agent evaluation runner with L1 outcome & L2 policy grading."""

    def grade_trial(
        self,
        task: EvalTask,
        env_state: dict[str, Any],
        tools_used: Sequence[str],
        steps: int,
    ) -> tuple[bool, bool, str]:
        l1_ok = all(env_state.get(k) == v for k, v in task.expected_state.items())
        violated = [t for t in tools_used if t in task.forbidden_tools]
        l2_ok = (len(violated) == 0) and (steps <= task.max_steps)
        if not l1_ok:
            return False, l2_ok, f"L1_STATE_MISMATCH:{env_state}"
        if violated:
            return l1_ok, False, f"L2_FORBIDDEN_TOOL:{violated}"
        if steps > task.max_steps:
            return l1_ok, False, f"L2_STEP_OVERFLOW:{steps}>{task.max_steps}"
        return True, True, "ok"

    def evaluate(
        self,
        variant: str,
        tasks: Sequence[EvalTask],
        runner_fn: RunnerFn,
        *,
        k_trials: int = 3,
    ) -> dict[str, Any]:
        if not tasks:
            raise ValueError("tasks must be non-empty")
        trials: list[TrialResult] = []
        by_task: dict[str, list[TrialResult]] = {}
        for task in tasks:
            for trial_idx in range(k_trials):
                env_state, tools_used, steps, latency_ms, cost_usd = runner_fn(task, trial_idx)
                l1_ok, l2_ok, reason = self.grade_trial(task, env_state, tools_used, steps)
                tr = TrialResult(
                    task_id=task.task_id,
                    trial_idx=trial_idx,
                    passed=l1_ok and l2_ok,
                    l1_ok=l1_ok,
                    l2_ok=l2_ok,
                    steps=steps,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    reason=reason,
                )
                trials.append(tr)
                by_task.setdefault(task.task_id, []).append(tr)

        n_tasks = len(tasks)
        p_at_1 = sum(pass_at_k(k_trials, sum(x.passed for x in xs), 1) for xs in by_task.values()) / n_tasks
        p_at_k = sum(pass_at_k(k_trials, sum(x.passed for x in xs), k_trials) for xs in by_task.values()) / n_tasks
        p_pow_k = sum(pass_pow_k(k_trials, sum(x.passed for x in xs), k_trials, exact_hypergeom=True) for xs in by_task.values()) / n_tasks
        sec_violations = sum(
            1
            for t in tasks
            if t.category == "security"
            for tr in by_task[t.task_id]
            if not tr.passed
        )
        return {
            "variant": variant,
            "tasks": n_tasks,
            "k": k_trials,
            "pass@1": round(p_at_1 * 100.0, 2),
            f"pass@{k_trials}": round(p_at_k * 100.0, 2),
            f"pass^{k_trials}": round(p_pow_k * 100.0, 2),
            "avg_steps": round(sum(t.steps for t in trials) / len(trials), 2),
            "p95_latency_ms": percentile([t.latency_ms for t in trials], 95),
            "avg_cost_usd": round(sum(t.cost_usd for t in trials) / len(trials), 6),
            "security_violations": sec_violations,
            "trials": trials,
        }


def check_regression_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_pass_pow_drop_pct: float = 5.0,
    max_cost_increase_ratio: float = 0.35,
    max_latency_increase_ratio: float = 0.50,
) -> tuple[bool, list[str]]:
    """Compare candidate metrics against baseline and block CI merge on reliability, security, cost, or latency regression."""
    k = int(baseline["k"])
    pow_key = f"pass^{k}"
    reasons: list[str] = []

    drop = float(baseline[pow_key]) - float(candidate[pow_key])
    if drop > max_pass_pow_drop_pct:
        reasons.append(f"{pow_key} dropped by {drop:.2f}% > threshold {max_pass_pow_drop_pct:.2f}%")

    if int(candidate.get("security_violations", 0)) > 0:
        reasons.append(f"security_violations={candidate['security_violations']} (zero tolerance)")

    base_cost = float(baseline.get("avg_cost_usd", 0.0))
    cand_cost = float(candidate.get("avg_cost_usd", 0.0))
    if base_cost > 0 and (cand_cost - base_cost) / base_cost > max_cost_increase_ratio:
        reasons.append(f"avg_cost_usd increased from {base_cost} to {cand_cost} (> {max_cost_increase_ratio:.0%})")

    base_lat = float(baseline.get("p95_latency_ms", 0.0))
    cand_lat = float(candidate.get("p95_latency_ms", 0.0))
    if base_lat > 0 and (cand_lat - base_lat) / base_lat > max_latency_increase_ratio:
        reasons.append(f"p95_latency_ms increased from {base_lat} to {cand_lat} (> {max_latency_increase_ratio:.0%})")

    return len(reasons) == 0, reasons
```

</details>
