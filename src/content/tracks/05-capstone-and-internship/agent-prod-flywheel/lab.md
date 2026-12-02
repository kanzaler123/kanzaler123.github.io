---
noteTitle: 动手实验代码
order: 1
---

# 生产灰度与数据飞轮 · 动手实验代码

## Lab Kata · 粘性灰度路由、Shadow Replay、失败聚类飞轮与预算熔断 (`agent-prod-flywheel`)

- **硬件适配**：
  - Tier 0 (纯 Python stdlib，零外部依赖)：完整实现一致性哈希基点粘性路由 `StickyCanaryRouter`、四维自动回滚门禁 `evaluate_shadow_replay`、报错签名归一化与分流飞轮 `cluster_failed_trajectories` 以及含 Cached Input 折价的三级多租户熔断器 `TenantBudgetCircuitBreaker`。
- **文件清单**：
  - `exercise.py`：红→绿 TDD Kata 骨架（含 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 验证）
  - `test_correctness.py`：5 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `bugs.py`：生产故障注入演练（无粘性随机灰度破坏多轮会话与 Prefix Cache + 失控重试循环缺乏预算熔断引发单租户账单雪崩）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node agent-prod-flywheel

## 2. 编辑 ./labs/exercise.py，补全全部 TODO
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node agent-prod-flywheel

## 4. 演练无粘性切流精分与多租户账单雪崩事故
python scripts/run-labs.py --node agent-prod-flywheel --mode bugs
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：一致性哈希基点分桶与单调扩量</summary>

在 `StickyCanaryRouter.route(sticky_key)` 中计算：
```python
digest = hashlib.sha256(f"{self.salt}:{sticky_key}".encode("utf-8")).hexdigest()
bucket = int(digest[:8], 16) % 10000
```
当 `bucket < self.canary_bps` 时返回 `canary`，否则返回 `baseline`。这样当 `canary_bps` 从 `500` 扩量到 `2000` 时，所有原 `[0, 500)` 的活跃会话单调保持在 Canary，绝不来回跳变！

</details>

<details>
<summary>提示 2：Shadow Replay 的 Nearest-Rank P95 与四维自动回滚</summary>

- 对长度 `n` 的升序延迟数组 `vals`，Nearest-Rank P95 索引为 `max(0, math.ceil(0.95 * n) - 1)`。
- 依次检查四项回归红线并追加对应 reason：
  1. `canary_security_violations > 0` -> `"security_regression"`
  2. `sr_delta < -max_sr_drop` -> `"success_rate_drop"`
  3. `cost_ratio > 1.0 + max_cost_increase_ratio` -> `"cost_spike"`
  4. `p95_latency_ratio > max_p95_latency_ratio` -> `"p95_latency_regression"`
- 仅当 `reasons` 为空时 `decision = "promote"`，否则 `"rollback"`。

</details>

<details>
<summary>提示 3：失败签名归一化与三级预算熔断阈值</summary>

1. `normalize_error_signature` 先 `.strip().lower()`，再用 `re.sub(r"\d+", "<N>", text)` 与压缩多余空白，把带不同数字/ID 的同根因报错合并到同一簇；依据 `failure_category` 与 `count >= min_cluster_size` 准确分流到 `security_redteam_ci` / `agentic_rl_dataset` / `eval_regression_ci` / `triage_backlog`。
2. `TenantBudgetCircuitBreaker` 计算单次成本时切记 `uncached = input_tokens - cached_input_tokens`，按百万 Token 折算后累加；`utilization >= 1.0` 跳闸 `tripped/block`，`utilization >= downgrade_threshold` 降级 `degraded/economy`，否则 `normal/primary`。

</details>

## `exercise.py`

```python
"""Kata Exercise: Sticky Canary Router, Shadow Replay, Failure Flywheel & Budget Breaker (`agent-prod-flywheel`).

Run tests:
    python scripts/run-labs.py --node agent-prod-flywheel
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import re
from typing import Any


class StickyCanaryRouter:
    """Deterministic SHA-256 basis-point (0..10000) sticky canary router for immutable release bundles."""

    def __init__(
        self,
        baseline_bundle: str,
        canary_bundle: str,
        canary_bps: int,
        salt: str = "release-v1",
    ) -> None:
        if not (0 <= canary_bps <= 10000):
            raise ValueError("canary_bps must be within [0, 10000]")
        self.baseline_bundle = baseline_bundle
        self.canary_bundle = canary_bundle
        self.canary_bps = canary_bps
        self.salt = salt

    def route(self, sticky_key: str) -> dict[str, Any]:
        """Deterministically route `sticky_key` (e.g. session_id) to baseline or canary.

        Formula:
            digest = hashlib.sha256(f"{self.salt}:{sticky_key}".encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % 10000
            if bucket < self.canary_bps -> variant="canary", bundle=self.canary_bundle
            else -> variant="baseline", bundle=self.baseline_bundle

        Returns:
            {"variant": str, "bundle": str, "bucket": int}
        """
        # TODO(Kata): Compute deterministic SHA-256 hash bucket and route monolithically.
        raise NotImplementedError("TODO(Kata): implement StickyCanaryRouter.route")


def evaluate_shadow_replay(
    pairs: list[dict[str, Any]],
    max_sr_drop: float = 0.02,
    max_cost_increase_ratio: float = 0.25,
    max_p95_latency_ratio: float = 1.30,
) -> dict[str, Any]:
    """Compare paired baseline vs canary shadow replay runs and decide promote vs rollback.

    Each pair dict:
        {
            "task_id": str,
            "baseline": {"success": bool, "latency_ms": float, "cost_usd": float, "security_violation": bool},
            "canary":   {"success": bool, "latency_ms": float, "cost_usd": float, "security_violation": bool},
        }

    Raises ValueError if `pairs` is empty.

    Guardrails (collect all violated reasons in order):
      1. `canary_security_violations > 0` -> `"security_regression"`
      2. `sr_delta < -max_sr_drop` -> `"success_rate_drop"`
      3. `cost_ratio > 1.0 + max_cost_increase_ratio` -> `"cost_spike"`
      4. `p95_latency_ratio > max_p95_latency_ratio` -> `"p95_latency_regression"`

    Use nearest-rank P95: `sorted_lat[max(0, math.ceil(0.95 * n) - 1)]`.
    `decision` is `"promote"` if `reasons` is empty else `"rollback"`.

    Returns:
        {
            "decision": str,
            "reasons": list[str],
            "baseline_sr": float,
            "canary_sr": float,
            "sr_delta": float,
            "cost_ratio": float,
            "p95_latency_ratio": float,
            "canary_security_violations": int,
        }
    """
    # TODO(Kata): Compute paired SR/cost/P95/security metrics and evaluate rollback guardrails.
    raise NotImplementedError("TODO(Kata): implement evaluate_shadow_replay")


def cluster_failed_trajectories(
    traces: list[dict[str, Any]],
    min_cluster_size: int = 2,
) -> list[dict[str, Any]]:
    """Cluster failed production traces by normalized root-cause signature and route to flywheel sinks.

    Each trace dict:
        {
            "trace_id": str,
            "success": bool,
            "failure_category": str | None,
            "failing_tool": str | None,
            "error_signature": str | None,
        }

    Rules:
      - Skip traces with `success is True`.
      - Normalize `error_signature`: strip, lowercase, replace digit runs `\\d+` with `<N>`,
        collapse whitespace to single space (default `""` if None).
      - Cluster key: `(failure_category or "unknown", failing_tool or "none", normalized_sig)`.
      - `target_sink` per cluster:
          * `"security_redteam_ci"` if `failure_category == "security_block"`
          * `"agentic_rl_dataset"` if `failure_category == "reasoning_error"`
          * `"eval_regression_ci"` if `count >= min_cluster_size`
          * `"triage_backlog"` otherwise
      - Return clusters sorted by `(-count, cluster_key)`.
        Each cluster dict: `{"cluster_key": tuple[str, str, str], "count": int, "trace_ids": list[str], "target_sink": str}`.
    """
    # TODO(Kata): Normalize signatures, group failed traces, route sinks, and sort by frequency.
    raise NotImplementedError("TODO(Kata): implement cluster_failed_trajectories")


class TenantBudgetCircuitBreaker:
    """Multi-tenant FinOps cost meter (with cached-input discount) & 3-tier circuit breaker."""

    def __init__(
        self,
        pricing_per_1m: dict[str, dict[str, float]],
        downgrade_threshold: float = 0.80,
    ) -> None:
        if not (0.0 < downgrade_threshold < 1.0):
            raise ValueError("downgrade_threshold must be in (0, 1)")
        self.pricing_per_1m = dict(pricing_per_1m)
        self.downgrade_threshold = downgrade_threshold
        self._limits: dict[str, float] = {}
        self._spend: dict[str, float] = {}

    def set_tenant_budget(self, tenant_id: str, limit_usd: float) -> None:
        """Configure USD budget limit for `tenant_id` (must be > 0)."""
        # TODO(Kata): Validate positive budget limit and initialize tenant spend if new.
        raise NotImplementedError("TODO(Kata): implement set_tenant_budget")

    def compute_call_cost(
        self,
        model: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Compute exact USD cost accounting for uncached input, cached input, and output tokens.

        Raises:
          - KeyError if `model` is unknown in `self.pricing_per_1m`.
          - ValueError if any count < 0 or `cached_input_tokens > input_tokens`.
        """
        # TODO(Kata): Compute exact cost using per-1M pricing table.
        raise NotImplementedError("TODO(Kata): implement compute_call_cost")

    def check_status(self, tenant_id: str) -> dict[str, Any]:
        """Evaluate current 3-tier budget breaker state for `tenant_id`.

        Raises KeyError if `tenant_id` has no configured budget.

        Tiers (`utilization = spend / limit_usd`):
          - `utilization >= 1.0` -> state="tripped", allow_request=False, recommended_tier="block"
          - `utilization >= self.downgrade_threshold` -> state="degraded", allow_request=True, recommended_tier="economy"
          - else -> state="normal", allow_request=True, recommended_tier="primary"
        """
        # TODO(Kata): Compute utilization and return 3-tier breaker decision dict.
        raise NotImplementedError("TODO(Kata): implement check_status")

    def record_usage(
        self,
        tenant_id: str,
        model: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> dict[str, Any]:
        """Record one LLM call's token usage for `tenant_id` and return updated status dict."""
        # TODO(Kata): Validate tenant exists, add computed cost to spend, and return check_status.
        raise NotImplementedError("TODO(Kata): implement record_usage")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
StickyCanaryRouter = mod.StickyCanaryRouter
evaluate_shadow_replay = mod.evaluate_shadow_replay
cluster_failed_trajectories = mod.cluster_failed_trajectories
TenantBudgetCircuitBreaker = mod.TenantBudgetCircuitBreaker


class TestAgentProdFlywheel(unittest.TestCase):
    def test_sticky_canary_determinism_and_monotonic_ramp(self):
        r10 = StickyCanaryRouter("bundle-v1", "bundle-v2", canary_bps=1000, salt="rollout-A")
        r30 = StickyCanaryRouter("bundle-v1", "bundle-v2", canary_bps=3000, salt="rollout-A")

        # Same session_id always routes identically (100% session stickiness)
        first = r10.route("sess-alpha")
        for _ in range(10):
            self.assertEqual(r10.route("sess-alpha"), first)

        # Monotonic ramp: every session in 10% canary stays in 30% canary
        canary_10 = 0
        canary_30 = 0
        for i in range(500):
            key = f"sess-{i}"
            d10 = r10.route(key)
            d30 = r30.route(key)
            self.assertEqual(d10["bucket"], d30["bucket"])
            if d10["variant"] == "canary":
                canary_10 += 1
                self.assertEqual(d30["variant"], "canary")
            if d30["variant"] == "canary":
                canary_30 += 1
        self.assertGreater(canary_10, 20)
        self.assertGreater(canary_30, canary_10)

        with self.assertRaises(ValueError):
            StickyCanaryRouter("v1", "v2", canary_bps=10001)

    def test_shadow_replay_promote_and_multi_guardrail_rollback(self):
        good_pairs = [
            {
                "task_id": f"t-{i}",
                "baseline": {"success": i < 18, "latency_ms": 1000.0, "cost_usd": 0.10, "security_violation": False},
                "canary": {"success": i < 19, "latency_ms": 1100.0, "cost_usd": 0.11, "security_violation": False},
            }
            for i in range(20)
        ]
        res_ok = evaluate_shadow_replay(good_pairs)
        self.assertEqual(res_ok["decision"], "promote")
        self.assertEqual(res_ok["reasons"], [])
        self.assertAlmostEqual(res_ok["sr_delta"], 0.05, places=6)

        # Canary has security regression + cost spike + p95 latency jump -> rollback with all reasons
        bad_pairs = [
            {
                "task_id": f"t-{i}",
                "baseline": {"success": True, "latency_ms": 1000.0, "cost_usd": 0.10, "security_violation": False},
                "canary": {
                    "success": i < 15,  # SR drops 1.0 -> 0.75
                    "latency_ms": 2000.0 if i >= 18 else 1000.0,  # P95 (rank 19/20) doubles
                    "cost_usd": 0.20,  # Cost doubles
                    "security_violation": i == 0,
                },
            }
            for i in range(20)
        ]
        res_bad = evaluate_shadow_replay(bad_pairs)
        self.assertEqual(res_bad["decision"], "rollback")
        self.assertEqual(
            res_bad["reasons"],
            ["security_regression", "success_rate_drop", "cost_spike", "p95_latency_regression"],
        )
        self.assertEqual(res_bad["canary_security_violations"], 1)

    def test_failure_clustering_normalizes_digits_and_routes_flywheel_sinks(self):
        traces = [
            {"trace_id": "tr-1", "success": True, "failure_category": None, "failing_tool": None, "error_signature": None},
            {"trace_id": "tr-2", "success": False, "failure_category": "tool_error", "failing_tool": "sql_query", "error_signature": "Timeout after 30s on shard 4"},
            {"trace_id": "tr-3", "success": False, "failure_category": "tool_error", "failing_tool": "sql_query", "error_signature": "  TIMEOUT after 12s on shard 9  "},
            {"trace_id": "tr-4", "success": False, "failure_category": "tool_error", "failing_tool": "sql_query", "error_signature": "timeout after 45s on shard 2"},
            {"trace_id": "tr-5", "success": False, "failure_category": "reasoning_error", "failing_tool": None, "error_signature": "Max steps 15 reached"},
            {"trace_id": "tr-6", "success": False, "failure_category": "security_block", "failing_tool": "send_email", "error_signature": "tainted_control_arg"},
            {"trace_id": "tr-7", "success": False, "failure_category": "tool_error", "failing_tool": "weather", "error_signature": "rare 503"},
        ]
        clusters = cluster_failed_trajectories(traces, min_cluster_size=2)
        self.assertEqual(len(clusters), 4)
        # Largest cluster first: 3 merged sql_query timeout failures -> eval_regression_ci
        self.assertEqual(clusters[0]["count"], 3)
        self.assertEqual(clusters[0]["target_sink"], "eval_regression_ci")
        self.assertEqual(clusters[0]["trace_ids"], ["tr-2", "tr-3", "tr-4"])

        sinks_by_cat = {c["cluster_key"][0]: c["target_sink"] for c in clusters[1:]}
        self.assertEqual(sinks_by_cat["reasoning_error"], "agentic_rl_dataset")
        self.assertEqual(sinks_by_cat["security_block"], "security_redteam_ci")
        self.assertEqual(sinks_by_cat["tool_error"], "triage_backlog")

    def test_tenant_budget_circuit_breaker_pricing_and_three_tiers(self):
        pricing = {
            "flagship": {"input": 3.0, "cached_input": 0.3, "output": 15.0},
            "economy": {"input": 0.25, "cached_input": 0.05, "output": 1.0},
        }
        breaker = TenantBudgetCircuitBreaker(pricing_per_1m=pricing, downgrade_threshold=0.80)
        breaker.set_tenant_budget("acme-corp", limit_usd=10.0)

        # Verify cached input discount math:
        # 200K uncached ($0.60) + 800K cached ($0.24) + 200K output ($3.00) = $3.84
        c = breaker.compute_call_cost("flagship", input_tokens=1_000_000, cached_input_tokens=800_000, output_tokens=200_000)
        self.assertAlmostEqual(c, 3.84, places=6)

        # Call 1: $3.84 / $10.00 (38.4%) -> normal/primary
        s1 = breaker.record_usage("acme-corp", "flagship", 1_000_000, 800_000, 200_000)
        self.assertEqual(s1["state"], "normal")
        self.assertTrue(s1["allow_request"])
        self.assertEqual(s1["recommended_tier"], "primary")

        # Call 2 + Call 3 partial -> crosses 80% ($8.18) -> degraded/economy
        breaker.record_usage("acme-corp", "flagship", 1_000_000, 800_000, 200_000)  # $7.68
        s3 = breaker.record_usage("acme-corp", "economy", 1_000_000, 0, 250_000)  # +$0.50 = $8.18
        self.assertEqual(s3["state"], "degraded")
        self.assertTrue(s3["allow_request"])
        self.assertEqual(s3["recommended_tier"], "economy")

        # Call 4 pushes past $10.00 -> tripped/block
        s4 = breaker.record_usage("acme-corp", "flagship", 1_000_000, 800_000, 200_000)
        self.assertEqual(s4["state"], "tripped")
        self.assertFalse(s4["allow_request"])
        self.assertEqual(s4["recommended_tier"], "block")

    def test_budget_breaker_validates_inputs(self):
        breaker = TenantBudgetCircuitBreaker({"m": {"input": 1.0, "cached_input": 0.1, "output": 2.0}})
        with self.assertRaises(ValueError):
            breaker.set_tenant_budget("t", 0.0)
        with self.assertRaises(KeyError):
            breaker.check_status("unknown")
        with self.assertRaises(ValueError):
            breaker.compute_call_cost("m", input_tokens=100, cached_input_tokens=200, output_tokens=10)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `agent-prod-flywheel`.

Demonstrates two real production Agent Operations failure modes:
  1. Non-sticky per-request random canary splits a single multi-turn conversation across
     incompatible bundles (destroying Prefix KV Cache hit rate & tool format consistency)
     vs `StickyCanaryRouter` deterministic session stickiness.
  2. Runaway retry loop burning an unbounded LLM bill without a budget circuit breaker
     vs `TenantBudgetCircuitBreaker` degrading at 80% and tripping cleanly at 100%.

Run directly:
    python scripts/run-labs.py --node agent-prod-flywheel --mode bugs
"""

from __future__ import annotations

import random
from solution import StickyCanaryRouter, TenantBudgetCircuitBreaker


def drill_nonsticky_canary_cache_thrash() -> None:
    print("=== [Bug 1] Non-Sticky Random Canary Splits Multi-Turn Session & Thrashes Prefix KV Cache ===")
    rng = random.Random(7)
    turns = 10
    # BUGGY: coin-flip per turn at 30% canary -> switches bundle mid-conversation!
    random_route = ["canary" if rng.random() < 0.30 else "baseline" for _ in range(turns)]
    switches_buggy = sum(1 for a, b in zip(random_route, random_route[1:]) if a != b)
    print(f"  BUGGY random per-turn route : {random_route}")
    print(f"    -> {switches_buggy} mid-session bundle switches (prefix KV cache invalidated every switch!)")
    assert switches_buggy >= 2

    # FIXED: StickyCanaryRouter hashes session_id deterministically
    router = StickyCanaryRouter("bundle-v1", "bundle-v2", canary_bps=3000, salt="prod-rel-9")
    sticky_route = [router.route("sess-enterprise-77")["variant"] for _ in range(turns)]
    switches_fixed = sum(1 for a, b in zip(sticky_route, sticky_route[1:]) if a != b)
    print(f"  FIXED StickyCanaryRouter    : {sticky_route} ({switches_fixed} switches -> 100% cache affinity!)\n")
    assert switches_fixed == 0


def drill_runaway_agent_bill_shock() -> None:
    print("=== [Bug 2] Runaway Retry Loop Unbounded Bill Shock vs 3-Tier `TenantBudgetCircuitBreaker` ===")
    pricing = {
        "flagship": {"input": 3.0, "cached_input": 0.3, "output": 15.0},
        "economy": {"input": 0.25, "cached_input": 0.05, "output": 1.0},
    }
    # BUGGY: runaway loop runs 50 flagship calls (500K uncached in + 50K out each -> $2.25/call)
    unbounded_spend = 50 * ((500_000 * 3.0 + 50_000 * 15.0) / 1_000_000.0)
    print(f"  BUGGY unguarded runaway loop (50 retries): burned ${unbounded_spend:.2f} on a $10.00 tenant budget!")
    assert unbounded_spend > 100.0

    # FIXED: TenantBudgetCircuitBreaker downgrades at 80% and trips hard at 100%
    breaker = TenantBudgetCircuitBreaker(pricing_per_1m=pricing, downgrade_threshold=0.80)
    breaker.set_tenant_budget("startup-tenant", limit_usd=10.0)
    calls_executed = 0
    saw_degraded = False
    for _ in range(50):
        st = breaker.check_status("startup-tenant")
        if not st["allow_request"]:
            break
        model = "economy" if st["recommended_tier"] == "economy" else "flagship"
        if st["state"] == "degraded":
            saw_degraded = True
        breaker.record_usage("startup-tenant", model, input_tokens=500_000, cached_input_tokens=0, output_tokens=50_000)
        calls_executed += 1

    final_st = breaker.check_status("startup-tenant")
    print(
        f"  FIXED TenantBudgetCircuitBreaker: stopped after {calls_executed} calls | "
        f"saw_degraded={saw_degraded} | final_spend=${final_st['spend_usd']:.2f} | state={final_st['state']}\n"
    )
    assert saw_degraded and final_st["state"] == "tripped" and final_st["spend_usd"] < 12.0


if __name__ == "__main__":
    drill_nonsticky_canary_cache_thrash()
    drill_runaway_agent_bill_shock()
    print("All agent-prod-flywheel fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Sticky Canary Router, Shadow Replay, Failure Flywheel & Budget Breaker (`agent-prod-flywheel`)."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import re
from typing import Any


class StickyCanaryRouter:
    """Deterministic SHA-256 basis-point (0..10000) sticky canary router for immutable release bundles."""

    def __init__(
        self,
        baseline_bundle: str,
        canary_bundle: str,
        canary_bps: int,
        salt: str = "release-v1",
    ) -> None:
        if not (0 <= canary_bps <= 10000):
            raise ValueError("canary_bps must be within [0, 10000]")
        self.baseline_bundle = baseline_bundle
        self.canary_bundle = canary_bundle
        self.canary_bps = canary_bps
        self.salt = salt

    def route(self, sticky_key: str) -> dict[str, Any]:
        digest = hashlib.sha256(f"{self.salt}:{sticky_key}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 10000
        if bucket < self.canary_bps:
            return {"variant": "canary", "bundle": self.canary_bundle, "bucket": bucket}
        return {"variant": "baseline", "bundle": self.baseline_bundle, "bucket": bucket}


def _nearest_rank_p95(values: list[float]) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


def evaluate_shadow_replay(
    pairs: list[dict[str, Any]],
    max_sr_drop: float = 0.02,
    max_cost_increase_ratio: float = 0.25,
    max_p95_latency_ratio: float = 1.30,
) -> dict[str, Any]:
    if not pairs:
        raise ValueError("pairs must be non-empty")

    n = len(pairs)
    base_sr = sum(1 for p in pairs if bool(p["baseline"]["success"])) / n
    can_sr = sum(1 for p in pairs if bool(p["canary"]["success"])) / n
    sr_delta = can_sr - base_sr

    base_avg_cost = sum(float(p["baseline"]["cost_usd"]) for p in pairs) / n
    can_avg_cost = sum(float(p["canary"]["cost_usd"]) for p in pairs) / n
    cost_ratio = (can_avg_cost / base_avg_cost) if base_avg_cost > 0 else (1.0 if can_avg_cost == 0 else float("inf"))

    base_p95 = _nearest_rank_p95([float(p["baseline"]["latency_ms"]) for p in pairs])
    can_p95 = _nearest_rank_p95([float(p["canary"]["latency_ms"]) for p in pairs])
    p95_ratio = (can_p95 / base_p95) if base_p95 > 0 else 1.0

    sec_violations = sum(1 for p in pairs if bool(p["canary"].get("security_violation", False)))

    reasons: list[str] = []
    if sec_violations > 0:
        reasons.append("security_regression")
    if sr_delta < -max_sr_drop:
        reasons.append("success_rate_drop")
    if cost_ratio > 1.0 + max_cost_increase_ratio:
        reasons.append("cost_spike")
    if p95_ratio > max_p95_latency_ratio:
        reasons.append("p95_latency_regression")

    return {
        "decision": "promote" if not reasons else "rollback",
        "reasons": reasons,
        "baseline_sr": base_sr,
        "canary_sr": can_sr,
        "sr_delta": sr_delta,
        "cost_ratio": cost_ratio,
        "p95_latency_ratio": p95_ratio,
        "canary_security_violations": sec_violations,
    }


def _normalize_sig(sig: str | None) -> str:
    if not sig:
        return ""
    cleaned = re.sub(r"\d+", "<N>", sig.strip().lower())
    return re.sub(r"\s+", " ", cleaned)


def cluster_failed_trajectories(
    traces: list[dict[str, Any]],
    min_cluster_size: int = 2,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for tr in traces:
        if bool(tr.get("success", False)):
            continue
        cat = str(tr.get("failure_category") or "unknown")
        tool = str(tr.get("failing_tool") or "none")
        sig = _normalize_sig(tr.get("error_signature"))
        grouped[(cat, tool, sig)].append(str(tr["trace_id"]))

    clusters: list[dict[str, Any]] = []
    for key, trace_ids in grouped.items():
        cat = key[0]
        count = len(trace_ids)
        if cat == "security_block":
            sink = "security_redteam_ci"
        elif cat == "reasoning_error":
            sink = "agentic_rl_dataset"
        elif count >= min_cluster_size:
            sink = "eval_regression_ci"
        else:
            sink = "triage_backlog"
        clusters.append(
            {
                "cluster_key": key,
                "count": count,
                "trace_ids": trace_ids,
                "target_sink": sink,
            }
        )

    clusters.sort(key=lambda c: (-c["count"], c["cluster_key"]))
    return clusters


class TenantBudgetCircuitBreaker:
    """Multi-tenant FinOps cost meter (with cached-input discount) & 3-tier circuit breaker."""

    def __init__(
        self,
        pricing_per_1m: dict[str, dict[str, float]],
        downgrade_threshold: float = 0.80,
    ) -> None:
        if not (0.0 < downgrade_threshold < 1.0):
            raise ValueError("downgrade_threshold must be in (0, 1)")
        self.pricing_per_1m = dict(pricing_per_1m)
        self.downgrade_threshold = downgrade_threshold
        self._limits: dict[str, float] = {}
        self._spend: dict[str, float] = {}

    def set_tenant_budget(self, tenant_id: str, limit_usd: float) -> None:
        if limit_usd <= 0:
            raise ValueError("limit_usd must be > 0")
        self._limits[tenant_id] = float(limit_usd)
        self._spend.setdefault(tenant_id, 0.0)

    def compute_call_cost(
        self,
        model: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> float:
        if model not in self.pricing_per_1m:
            raise KeyError(f"unknown model pricing: {model}")
        if input_tokens < 0 or cached_input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        if cached_input_tokens > input_tokens:
            raise ValueError("cached_input_tokens cannot exceed input_tokens")
        p = self.pricing_per_1m[model]
        uncached = input_tokens - cached_input_tokens
        return (
            uncached * float(p["input"])
            + cached_input_tokens * float(p["cached_input"])
            + output_tokens * float(p["output"])
        ) / 1_000_000.0

    def check_status(self, tenant_id: str) -> dict[str, Any]:
        if tenant_id not in self._limits:
            raise KeyError(f"budget not configured for tenant: {tenant_id}")
        limit = self._limits[tenant_id]
        spend = self._spend[tenant_id]
        util = spend / limit
        if util >= 1.0:
            state, allow, tier = "tripped", False, "block"
        elif util >= self.downgrade_threshold:
            state, allow, tier = "degraded", True, "economy"
        else:
            state, allow, tier = "normal", True, "primary"
        return {
            "tenant_id": tenant_id,
            "spend_usd": round(spend, 6),
            "limit_usd": limit,
            "utilization": util,
            "state": state,
            "allow_request": allow,
            "recommended_tier": tier,
        }

    def record_usage(
        self,
        tenant_id: str,
        model: str,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> dict[str, Any]:
        if tenant_id not in self._limits:
            raise KeyError(f"budget not configured for tenant: {tenant_id}")
        cost = self.compute_call_cost(model, input_tokens, cached_input_tokens, output_tokens)
        self._spend[tenant_id] += cost
        return self.check_status(tenant_id)
```

</details>
