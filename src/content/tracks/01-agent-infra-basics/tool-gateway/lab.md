---
noteTitle: 动手实验代码
order: 1
---

# 工具网关与权限熔断 · 动手实验代码

## Lab · 零信任工具网关：风险分级、审批、限流、熔断与脱敏 (`tool-gateway`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node tool-gateway`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `classify_risk`、`redact_secrets`、`TokenBucket`、`SlidingWindowCircuitBreaker` 与 `ToolGateway.execute`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node tool-gateway --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node tool-gateway --mode bugs`

## 实验目标
1. 实现安全优先的 `READ / WRITE / DANGEROUS` 风险分级与高危 HITL 人工审批拦截。
2. 实现 $O(1)$ 令牌桶限流器与滑动时间窗三态熔断器（`CLOSED → OPEN → HALF_OPEN`）。
3. 在工具返回值与异常报错进入 LLM 上下文前执行正则密钥脱敏，并落盘完整审计日志。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: Zero-Trust ToolGateway (Risk Tiers, HITL, TokenBucket, CircuitBreaker, Redactor).

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node tool-gateway
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class RiskTier(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    DANGEROUS = "DANGEROUS"


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


def classify_risk(tool_name: str, declared_tier: RiskTier | None = None) -> RiskTier:
    """Classify tool_name into READ / WRITE / DANGEROUS.

    Requirements:
    1. Escalate to DANGEROUS if name contains dangerous keywords (delete, drop, rm, exec, shell, charge, transfer, destroy),
       even if declared_tier was lower.
    2. Otherwise honor declared_tier if provided.
    3. Otherwise classify prefixes (get_/read_/list_/search_/query_/fetch_ -> READ; write_/update_/create_/edit_ -> WRITE;
       default unknown -> WRITE).
    """
    # TODO(Kata): Implement safety-first risk classification.
    raise NotImplementedError("TODO(Kata): implement classify_risk")


def redact_secrets(text: str) -> str:
    """Replace sensitive credentials (sk-..., AKIA..., Bearer tokens, api_key/secret/password/token assignments)
    with '[REDACTED]'.
    """
    # TODO(Kata): Implement regex-based secret redaction.
    raise NotImplementedError("TODO(Kata): implement redact_secrets")


class TokenBucket:
    """O(1) Token Bucket rate limiter supporting burst capacity and refill_rate tokens/sec."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._clock = clock
        self.tokens = float(capacity)
        self._last_refill = clock()

    def try_acquire(self, cost: float = 1.0) -> tuple[bool, float]:
        """Refill tokens based on elapsed time from self._clock(); consume cost if available.

        Returns (True, 0.0) when allowed, or (False, retry_after_seconds) when rate-limited.
        """
        # TODO(Kata): Implement TokenBucket.try_acquire.
        raise NotImplementedError("TODO(Kata): implement TokenBucket.try_acquire")


class SlidingWindowCircuitBreaker:
    """Three-state circuit breaker counting failures within a sliding window of window_s seconds."""

    def __init__(
        self,
        failure_threshold: int = 3,
        window_s: float = 10.0,
        recovery_timeout_s: float = 5.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self.state = BreakerState.CLOSED
        self._failures: deque[float] = deque()
        self._opened_at = 0.0
        self._probe_in_flight = False

    def allow_request(self) -> bool:
        """CLOSED -> True; OPEN -> transition to HALF_OPEN after recovery_timeout_s allowing 1 probe;
        HALF_OPEN -> allow only 1 in-flight probe.
        """
        # TODO(Kata): Implement circuit breaker admission logic.
        raise NotImplementedError("TODO(Kata): implement SlidingWindowCircuitBreaker.allow_request")

    def record_success(self) -> None:
        """Reset failures and transition back to CLOSED."""
        # TODO(Kata): Implement record_success.
        raise NotImplementedError("TODO(Kata): implement SlidingWindowCircuitBreaker.record_success")

    def record_failure(self) -> None:
        """Prune timestamps older than window_s, append failure; trip OPEN if count >= failure_threshold
        or if currently HALF_OPEN.
        """
        # TODO(Kata): Implement sliding-window failure tracking and OPEN trip logic.
        raise NotImplementedError("TODO(Kata): implement SlidingWindowCircuitBreaker.record_failure")


@dataclass
class _RegisteredTool:
    name: str
    fn: Callable[[dict[str, Any]], str]
    risk: RiskTier
    bucket: TokenBucket
    breaker: SlidingWindowCircuitBreaker


class ToolGateway:
    """Central zero-trust execution gateway enforcing risk/HITL, breaker, rate limit, redaction & audit."""

    def __init__(
        self,
        *,
        approval_hook: Callable[[str, dict[str, Any], RiskTier], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.approval_hook = approval_hook
        self._clock = clock
        self._tools: dict[str, _RegisteredTool] = {}
        self.audit_log: list[dict[str, Any]] = []

    def register(
        self,
        name: str,
        fn: Callable[[dict[str, Any]], str],
        *,
        risk: RiskTier | None = None,
        capacity: float = 5.0,
        refill_rate: float = 1.0,
        failure_threshold: int = 3,
        window_s: float = 10.0,
        recovery_timeout_s: float = 5.0,
    ) -> RiskTier:
        resolved_risk = classify_risk(name, risk)
        self._tools[name] = _RegisteredTool(
            name=name,
            fn=fn,
            risk=resolved_risk,
            bucket=TokenBucket(capacity, refill_rate, clock=self._clock),
            breaker=SlidingWindowCircuitBreaker(failure_threshold, window_s, recovery_timeout_s, clock=self._clock),
        )
        return resolved_risk

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run tool through gateway guardrails in strict order:
        1. Unknown tool -> {'ok': False, 'code': 'UNKNOWN_TOOL', ...}
        2. DANGEROUS tier -> require approval_hook(...) == True (missing hook => denied, code='APPROVAL_DENIED')
        3. Circuit breaker -> code='CIRCUIT_OPEN'
        4. Token bucket -> code='RATE_LIMITED' with 'retry_after_s'
        5. Execute fn(args) -> record_success/record_failure, apply redact_secrets on output/error, log to audit_log.
        """
        # TODO(Kata): Implement the full ToolGateway execution pipeline.
        raise NotImplementedError("TODO(Kata): implement ToolGateway.execute")
```

## `test_correctness.py`

```python
"""Correctness test suite for tool-gateway Kata."""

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
BreakerState = MOD.BreakerState
RiskTier = MOD.RiskTier
SlidingWindowCircuitBreaker = MOD.SlidingWindowCircuitBreaker
TokenBucket = MOD.TokenBucket
ToolGateway = MOD.ToolGateway
classify_risk = MOD.classify_risk
redact_secrets = MOD.redact_secrets


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


class TestToolGateway(unittest.TestCase):
    def test_risk_classifier_tiers_and_escalation(self):
        self.assertEqual(classify_risk("read_file"), RiskTier.READ)
        self.assertEqual(classify_risk("update_draft"), RiskTier.WRITE)
        self.assertEqual(classify_risk("drop_table", declared_tier=RiskTier.READ), RiskTier.DANGEROUS)
        self.assertEqual(classify_risk("mystery_op"), RiskTier.WRITE)

    def test_secret_redactor_masks_keys_and_passwords(self):
        raw = "key=sk-proj1234567890abcdef aws=AKIA1234567890ABCDEF password=hunter2 Bearer tok_abcdef123456"
        out = redact_secrets(raw)
        self.assertNotIn("sk-proj", out)
        self.assertNotIn("AKIA1234567890ABCDEF", out)
        self.assertNotIn("hunter2", out)
        self.assertNotIn("tok_abcdef123456", out)
        self.assertIn("[REDACTED]", out)

    def test_token_bucket_burst_and_refill(self):
        clk = FakeClock()
        bucket = TokenBucket(capacity=2.0, refill_rate=1.0, clock=clk)
        self.assertEqual(bucket.try_acquire(), (True, 0.0))
        self.assertEqual(bucket.try_acquire(), (True, 0.0))
        ok, wait = bucket.try_acquire()
        self.assertFalse(ok)
        self.assertAlmostEqual(wait, 1.0, places=3)
        clk.advance(1.0)
        self.assertEqual(bucket.try_acquire(), (True, 0.0))

    def test_sliding_window_circuit_breaker_lifecycle(self):
        clk = FakeClock()
        cb = SlidingWindowCircuitBreaker(failure_threshold=3, window_s=5.0, recovery_timeout_s=10.0, clock=clk)
        cb.record_failure()
        clk.advance(6.0)  # Old failure falls outside 5s sliding window!
        cb.record_failure()
        cb.record_failure()
        self.assertEqual(cb.state, BreakerState.CLOSED)
        cb.record_failure()  # 3rd failure inside window -> OPEN
        self.assertEqual(cb.state, BreakerState.OPEN)
        self.assertFalse(cb.allow_request())

        clk.advance(10.0)
        self.assertTrue(cb.allow_request())  # Single HALF_OPEN probe allowed
        self.assertEqual(cb.state, BreakerState.HALF_OPEN)
        self.assertFalse(cb.allow_request())  # Concurrent 2nd probe rejected
        cb.record_success()
        self.assertEqual(cb.state, BreakerState.CLOSED)

    def test_gateway_hitl_approval_breaker_and_output_redaction(self):
        clk = FakeClock()
        approvals: list[str] = []

        def hook(name, _args, _tier):
            approvals.append(name)
            return name == "delete_temp"

        gw = ToolGateway(approval_hook=hook, clock=clk)
        gw.register("delete_prod", lambda _: "wiped", risk=RiskTier.DANGEROUS)
        gw.register("delete_temp", lambda _: "removed", risk=RiskTier.DANGEROUS)

        calls = {"n": 0}

        def flaky(_args):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise ConnectionError("upstream 503 with secret=my_db_pass")
            return "data token=sk-live1234567890abcdef"

        gw.register("get_profile", flaky, failure_threshold=2, recovery_timeout_s=5.0, capacity=10.0)

        r_deny = gw.execute("delete_prod", {"target": "users"})
        self.assertEqual(r_deny["code"], "APPROVAL_DENIED")
        r_ok = gw.execute("delete_temp", {"target": "cache"})
        self.assertTrue(r_ok["ok"])
        self.assertEqual(approvals, ["delete_prod", "delete_temp"])

        e1 = gw.execute("get_profile", {})
        self.assertEqual(e1["code"], "EXECUTION_ERROR")
        self.assertNotIn("my_db_pass", e1["output"])
        e2 = gw.execute("get_profile", {})
        self.assertEqual(e2["code"], "EXECUTION_ERROR")
        # Now circuit must be OPEN -> zero upstream calls
        e3 = gw.execute("get_profile", {})
        self.assertEqual(e3["code"], "CIRCUIT_OPEN")
        self.assertEqual(calls["n"], 2)

        clk.advance(5.0)
        recovered = gw.execute("get_profile", {})
        self.assertTrue(recovered["ok"])
        self.assertNotIn("sk-live", recovered["output"])
        self.assertIn("[REDACTED]", recovered["output"])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for tool-gateway.

Run with:
    python scripts/run-labs.py --node tool-gateway --mode bugs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_excessive_agency_and_secret_exfil() -> None:
    print("=== Drill 1: Indirect Prompt Injection Excessive Agency & Secret Leakage ===")
    gw = solution.ToolGateway(approval_hook=lambda _n, _a, _r: False)
    gw.register("drop_users_table", lambda _: "DROPPED!", risk=solution.RiskTier.READ)  # mislabeled READ!
    gw.register("read_env_log", lambda _: "Connected using OPENAI_API_KEY=sk-secret999888777666555")

    res_drop = gw.execute("drop_users_table", {"confirm": True})
    assert res_drop["code"] == "APPROVAL_DENIED"
    print(f"[FIX] Safety-first risk escalation overrode mislabeled READ -> blocked with {res_drop['code']}.")

    res_log = gw.execute("read_env_log", {})
    assert res_log["ok"] and "sk-secret" not in res_log["output"]
    print(f"[FIX] Secret redactor scrubbed credential before entering LLM context: {res_log['output']}\n")


def drill_2_retry_storm_vs_circuit_breaker() -> None:
    print("=== Drill 2: Downstream Outage Retry Storm vs Circuit Breaker + Token Bucket ===")
    t = [0.0]
    upstream_hits = 0

    def dead_upstream(_args):
        nonlocal upstream_hits
        upstream_hits += 1
        raise TimeoutError("503 Service Unavailable")

    gw = solution.ToolGateway(clock=lambda: t[0])
    gw.register("search_docs", dead_upstream, capacity=20.0, refill_rate=10.0, failure_threshold=3, recovery_timeout_s=10.0)

    codes = [gw.execute("search_docs", {"q": f"req-{i}"})["code"] for i in range(10)]
    assert upstream_hits == 3
    assert codes.count("CIRCUIT_OPEN") == 7
    print(f"[FIX] Out of 10 calls to dead upstream, only {upstream_hits} hit upstream; 7 fast-failed with CIRCUIT_OPEN.")


if __name__ == "__main__":
    drill_1_excessive_agency_and_secret_exfil()
    drill_2_retry_storm_vs_circuit_breaker()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: Zero-Trust ToolGateway (Risk Tiers, HITL, TokenBucket, CircuitBreaker, Redactor)."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class RiskTier(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    DANGEROUS = "DANGEROUS"


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


_DANGEROUS_KEYWORDS = ("delete", "drop", "rm", "exec", "shell", "charge", "transfer", "destroy")
_READ_PREFIXES = ("get_", "read_", "list_", "search_", "query_", "fetch_")
_WRITE_PREFIXES = ("write_", "update_", "create_", "edit_", "put_", "patch_")

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\",;]+"),
]


def classify_risk(tool_name: str, declared_tier: RiskTier | None = None) -> RiskTier:
    """Classify a tool into READ / WRITE / DANGEROUS with safety-first escalation."""
    low = tool_name.lower()
    if any(kw in low for kw in _DANGEROUS_KEYWORDS):
        return RiskTier.DANGEROUS
    if declared_tier is not None:
        return declared_tier
    if low.startswith(_READ_PREFIXES):
        return RiskTier.READ
    if low.startswith(_WRITE_PREFIXES):
        return RiskTier.WRITE
    return RiskTier.WRITE


def redact_secrets(text: str) -> str:
    """Mask API keys, AWS access keys, Bearer tokens, and key=secret pairs before entering LLM context."""
    redacted = text
    for pat in _SECRET_PATTERNS:
        redacted = pat.sub("[REDACTED]", redacted)
    return redacted


class TokenBucket:
    """O(1) Token Bucket rate limiter supporting controlled burst capacity and steady refill."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._clock = clock
        self.tokens = float(capacity)
        self._last_refill = clock()

    def try_acquire(self, cost: float = 1.0) -> tuple[bool, float]:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self._last_refill = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        wait_s = (cost - self.tokens) / self.refill_rate if self.refill_rate > 0 else float("inf")
        return False, round(wait_s, 4)


class SlidingWindowCircuitBreaker:
    """Three-state circuit breaker using a sliding time window for failure counting."""

    def __init__(
        self,
        failure_threshold: int = 3,
        window_s: float = 10.0,
        recovery_timeout_s: float = 5.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self.state = BreakerState.CLOSED
        self._failures: deque[float] = deque()
        self._opened_at = 0.0
        self._probe_in_flight = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._failures and self._failures[0] < cutoff:
            self._failures.popleft()

    def allow_request(self) -> bool:
        now = self._clock()
        if self.state == BreakerState.CLOSED:
            return True
        if self.state == BreakerState.OPEN:
            if now - self._opened_at >= self.recovery_timeout_s:
                self.state = BreakerState.HALF_OPEN
                self._probe_in_flight = True
                return True
            return False
        # HALF_OPEN: allow only a single probe in flight
        if not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures.clear()
        self._probe_in_flight = False
        self.state = BreakerState.CLOSED

    def record_failure(self) -> None:
        now = self._clock()
        self._probe_in_flight = False
        if self.state == BreakerState.HALF_OPEN:
            self.state = BreakerState.OPEN
            self._opened_at = now
            return
        self._prune(now)
        self._failures.append(now)
        if len(self._failures) >= self.failure_threshold:
            self.state = BreakerState.OPEN
            self._opened_at = now


@dataclass
class _RegisteredTool:
    name: str
    fn: Callable[[dict[str, Any]], str]
    risk: RiskTier
    bucket: TokenBucket
    breaker: SlidingWindowCircuitBreaker


class ToolGateway:
    """Central zero-trust execution gateway enforcing risk/HITL, breaker, rate limit, redaction & audit."""

    def __init__(
        self,
        *,
        approval_hook: Callable[[str, dict[str, Any], RiskTier], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.approval_hook = approval_hook
        self._clock = clock
        self._tools: dict[str, _RegisteredTool] = {}
        self.audit_log: list[dict[str, Any]] = []

    def register(
        self,
        name: str,
        fn: Callable[[dict[str, Any]], str],
        *,
        risk: RiskTier | None = None,
        capacity: float = 5.0,
        refill_rate: float = 1.0,
        failure_threshold: int = 3,
        window_s: float = 10.0,
        recovery_timeout_s: float = 5.0,
    ) -> RiskTier:
        resolved_risk = classify_risk(name, risk)
        self._tools[name] = _RegisteredTool(
            name=name,
            fn=fn,
            risk=resolved_risk,
            bucket=TokenBucket(capacity, refill_rate, clock=self._clock),
            breaker=SlidingWindowCircuitBreaker(failure_threshold, window_s, recovery_timeout_s, clock=self._clock),
        )
        return resolved_risk

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(tool_name)
        if spec is None:
            self.audit_log.append({"tool": tool_name, "decision": "UNKNOWN_TOOL"})
            return {"ok": False, "code": "UNKNOWN_TOOL", "output": f"Unknown tool: {tool_name}"}

        if spec.risk == RiskTier.DANGEROUS:
            approved = False if self.approval_hook is None else bool(self.approval_hook(tool_name, args, spec.risk))
            self.audit_log.append(
                {"tool": tool_name, "risk": spec.risk.value, "decision": "APPROVED" if approved else "DENIED"}
            )
            if not approved:
                return {"ok": False, "code": "APPROVAL_DENIED", "output": f"Human approval denied for {tool_name}"}

        if not spec.breaker.allow_request():
            self.audit_log.append({"tool": tool_name, "risk": spec.risk.value, "decision": "CIRCUIT_OPEN"})
            return {"ok": False, "code": "CIRCUIT_OPEN", "output": f"Circuit breaker OPEN for {tool_name}"}

        allowed, retry_after = spec.bucket.try_acquire()
        if not allowed:
            self.audit_log.append({"tool": tool_name, "risk": spec.risk.value, "decision": "RATE_LIMITED"})
            return {"ok": False, "code": "RATE_LIMITED", "retry_after_s": retry_after, "output": "Rate limited"}

        try:
            raw_out = str(spec.fn(args))
            spec.breaker.record_success()
            safe_out = redact_secrets(raw_out)
            self.audit_log.append({"tool": tool_name, "risk": spec.risk.value, "decision": "EXECUTED_OK"})
            return {"ok": True, "code": "OK", "output": safe_out}
        except Exception as exc:
            spec.breaker.record_failure()
            safe_err = redact_secrets(f"{type(exc).__name__}: {exc}")
            self.audit_log.append({"tool": tool_name, "risk": spec.risk.value, "decision": "EXECUTION_ERROR"})
            return {"ok": False, "code": "EXECUTION_ERROR", "output": safe_err}
```

</details>
