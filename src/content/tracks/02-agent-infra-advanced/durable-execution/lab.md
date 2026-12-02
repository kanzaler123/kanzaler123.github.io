---
noteTitle: 动手实验代码
order: 1
---

# 持久化执行与断点续跑 · 动手实验代码

## Lab · SQLite WAL 持久化执行与零重复调用恢复 (`durable-execution`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 内置 `sqlite3`，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node durable-execution`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `make_idempotency_key` 与 `DurableRunEngine` 方法
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node durable-execution --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node durable-execution --mode bugs`

## 实验目标
1. 开启 SQLite `WAL` + `synchronous=FULL` 记录每步状态（`STARTED → COMPLETED`）、确定性幂等键与输出快照。
2. 模拟进程崩溃重启后从 Checkpoint 恢复，断言已完成副作用步骤执行次数严格为 `1`（零重复调用），且失败步骤不被误缓存。
3. 实现零常驻内存的 HITL 人工审批挂起（`SuspendedRunError`）与跨进程唤醒续跑。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: SQLite WAL Durable Execution Engine with Replay & HITL Suspend.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node durable-execution
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable


class SuspendedRunError(Exception):
    """Raised when a workflow pauses at an approval gate so worker memory can be released."""

    def __init__(self, run_id: str, step_id: str, reason: str) -> None:
        self.run_id = run_id
        self.step_id = step_id
        self.reason = reason
        super().__init__(f"Run {run_id} suspended at {step_id}: {reason}")


def make_idempotency_key(run_id: str, step_id: str) -> str:
    """Derive a deterministic 24-hex-char SHA-256 idempotency key from f'{run_id}:{step_id}'."""
    # TODO(Kata): Compute deterministic sha256(f"{run_id}:{step_id}").hexdigest()[:24].
    raise NotImplementedError("TODO(Kata): implement make_idempotency_key")


class DurableRunEngine:
    """SQLite WAL-backed durable execution engine guaranteeing zero-duplicate replay after crashes."""

    def __init__(self, db_path: str | Path) -> None:
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS step_checkpoints (
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                status TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                result_json TEXT,
                PRIMARY KEY (run_id, step_id)
            );
            CREATE TABLE IF NOT EXISTS approvals (
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                approved INTEGER NOT NULL,
                reviewer TEXT NOT NULL,
                PRIMARY KEY (run_id, step_id)
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DurableRunEngine":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def get_completed(self, run_id: str, step_id: str) -> tuple[bool, Any]:
        """Return (True, decoded_result) if (run_id, step_id) is COMPLETED in SQLite; else (False, None)."""
        # TODO(Kata): Query step_checkpoints for COMPLETED status and deserialize result_json.
        raise NotImplementedError("TODO(Kata): implement DurableRunEngine.get_completed")

    def run_step(self, run_id: str, step_id: str, activity_fn: Callable[[], Any]) -> Any:
        """Execute activity_fn durably:
        1. If already COMPLETED, return cached result without invoking activity_fn.
        2. Otherwise write & commit STARTED (with make_idempotency_key), execute activity_fn(),
           then update & commit COMPLETED with JSON-serialized result.
        """
        # TODO(Kata): Implement memoized replay + WAL write-ahead STARTED -> COMPLETED commit.
        raise NotImplementedError("TODO(Kata): implement DurableRunEngine.run_step")

    def wait_approval(self, run_id: str, step_id: str, reason: str) -> dict[str, Any]:
        """Check approvals table; if present return {'approved': bool, 'reviewer': str},
        otherwise record SUSPENDED in step_checkpoints and raise SuspendedRunError.
        """
        # TODO(Kata): Implement stateless HITL approval check and suspend persistence.
        raise NotImplementedError("TODO(Kata): implement DurableRunEngine.wait_approval")

    def grant_approval(self, run_id: str, step_id: str, *, approved: bool, reviewer: str = "human") -> None:
        """Persist human approval decision in approvals table so the run can resume."""
        # TODO(Kata): Insert or replace approval decision and commit.
        raise NotImplementedError("TODO(Kata): implement DurableRunEngine.grant_approval")
```

## `test_correctness.py`

```python
"""Correctness test suite for durable-execution Kata."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
DurableRunEngine = MOD.DurableRunEngine
SuspendedRunError = MOD.SuspendedRunError
make_idempotency_key = MOD.make_idempotency_key


class TestDurableExecution(unittest.TestCase):
    def test_idempotency_key_deterministic_and_unique(self):
        k1 = make_idempotency_key("run-1", "step-charge")
        k2 = make_idempotency_key("run-1", "step-charge")
        k3 = make_idempotency_key("run-2", "step-charge")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertEqual(len(k1), 24)

    def test_crash_and_replay_zero_duplicate_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wal.db"
            side_effects = {"step1": 0, "step2": 0, "step3": 0}

            def workflow(engine, *, crash_on_step2: bool = False):
                r1 = engine.run_step("run-001", "step1", lambda: self._inc(side_effects, "step1", "logs_ok"))
                if crash_on_step2:
                    raise SystemExit("Simulated SIGKILL before step2 commits")
                r2 = engine.run_step("run-001", "step2", lambda: self._inc(side_effects, "step2", f"patched:{r1}"))
                r3 = engine.run_step("run-001", "step3", lambda: self._inc(side_effects, "step3", f"tested:{r2}"))
                return r3

            with DurableRunEngine(db_path) as eng1:
                with self.assertRaises(SystemExit):
                    workflow(eng1, crash_on_step2=True)

            with DurableRunEngine(db_path) as eng2:
                final_res = workflow(eng2, crash_on_step2=False)

            self.assertEqual(final_res, "tested:patched:logs_ok")
            self.assertEqual(side_effects, {"step1": 1, "step2": 1, "step3": 1})

    def test_failed_step_is_not_cached_and_retries_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "retry.db"
            attempts = {"n": 0}

            def flaky_activity():
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("transient 503")
                return {"ok": True, "attempt": attempts["n"]}

            with DurableRunEngine(db_path) as eng:
                with self.assertRaises(RuntimeError):
                    eng.run_step("run-retry", "fetch", flaky_activity)
                done, _ = eng.get_completed("run-retry", "fetch")
                self.assertFalse(done)
                res = eng.run_step("run-retry", "fetch", flaky_activity)
                self.assertEqual(res, {"ok": True, "attempt": 2})
                res_again = eng.run_step("run-retry", "fetch", flaky_activity)
                self.assertEqual(res_again, {"ok": True, "attempt": 2})
                self.assertEqual(attempts["n"], 2)

    def test_stateless_hitl_approval_suspend_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hitl.db"
            executed = {"prepare": 0, "deploy": 0}

            def deploy_flow(eng):
                plan = eng.run_step("run-hitl", "prepare", lambda: self._inc(executed, "prepare", "build-v2"))
                decision = eng.wait_approval("run-hitl", "approve_prod", "Deploy build-v2 to prod?")
                if not decision["approved"]:
                    return "aborted"
                return eng.run_step("run-hitl", "deploy", lambda: self._inc(executed, "deploy", f"live:{plan}"))

            with DurableRunEngine(db_path) as eng1:
                with self.assertRaises(SuspendedRunError) as ctx:
                    deploy_flow(eng1)
                self.assertEqual(ctx.exception.step_id, "approve_prod")

            # Process exited; hours later an operator grants approval in a new process
            with DurableRunEngine(db_path) as eng2:
                eng2.grant_approval("run-hitl", "approve_prod", approved=True, reviewer="alice")
                result = deploy_flow(eng2)

            self.assertEqual(result, "live:build-v2")
            self.assertEqual(executed, {"prepare": 1, "deploy": 1})

    @staticmethod
    def _inc(counter: dict[str, int], key: str, value: str) -> str:
        counter[key] += 1
        return value


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for durable-execution.

Run with:
    python scripts/run-labs.py --node durable-execution --mode bugs
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_in_memory_crash_double_charge() -> None:
    print("=== Drill 1: In-Memory Crash Causing Duplicate Billing vs WAL Replay ===")
    naive_charges = 0

    def naive_run(crash: bool) -> None:
        nonlocal naive_charges
        naive_charges += 1  # step 1: charge card
        if crash:
            raise RuntimeError("Pod OOMKilled before step 2")

    try:
        naive_run(crash=True)
    except RuntimeError:
        naive_run(crash=False)
    print(f"[BUG] In-memory restart re-executed step 1 -> total charges = {naive_charges} (DOUBLE CHARGE!)")
    assert naive_charges == 2

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "wal.db"
        wal_charges = 0

        def charge() -> str:
            nonlocal wal_charges
            wal_charges += 1
            return "tx_001"

        with solution.DurableRunEngine(db) as eng1:
            eng1.run_step("order-42", "charge", charge)
            # Crash happens here before next step!
        with solution.DurableRunEngine(db) as eng2:
            tx = eng2.run_step("order-42", "charge", charge)
            assert tx == "tx_001"
        assert wal_charges == 1
        print(f"[FIX] DurableRunEngine replayed cached tx={tx} -> total charges = {wal_charges}\n")


def drill_2_crash_after_effect_idempotency_window() -> None:
    print("=== Drill 2: Crash-After-Effect Window Mitigated by Idempotency Key ===")
    external_ledger: dict[str, int] = {}

    def idempotent_remote_pay(idem_key: str, amount: int) -> dict[str, int]:
        if idem_key not in external_ledger:
            external_ledger[idem_key] = amount
        return {"ledger_entries": len(external_ledger), "amount": external_ledger[idem_key]}

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "window.db"
        idem_key = solution.make_idempotency_key("order-99", "remote_pay")

        def crash_right_after_remote_call() -> dict[str, int]:
            idempotent_remote_pay(idem_key, 500)
            raise SystemExit("SIGKILL 1ms before local WAL COMMIT!")

        with solution.DurableRunEngine(db) as eng1:
            try:
                eng1.run_step("order-99", "remote_pay", crash_right_after_remote_call)
            except SystemExit:
                print("[BUG] Process crashed AFTER remote payment succeeded but BEFORE local COMPLETED commit.")

        # Recovery retries the in-doubt step using the exact same deterministic idempotency_key
        with solution.DurableRunEngine(db) as eng2:
            res = eng2.run_step("order-99", "remote_pay", lambda: idempotent_remote_pay(idem_key, 500))
            assert res["ledger_entries"] == 1
            assert len(external_ledger) == 1
            print(f"[FIX] Replay reused key={idem_key[:10]}... -> external_ledger entries = {len(external_ledger)} (zero double-pay!)")


if __name__ == "__main__":
    drill_1_in_memory_crash_double_charge()
    drill_2_crash_after_effect_idempotency_window()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: SQLite WAL Durable Execution Engine with Replay & HITL Suspend."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable


class SuspendedRunError(Exception):
    """Raised when a workflow pauses at an approval gate so worker memory can be released."""

    def __init__(self, run_id: str, step_id: str, reason: str) -> None:
        self.run_id = run_id
        self.step_id = step_id
        self.reason = reason
        super().__init__(f"Run {run_id} suspended at {step_id}: {reason}")


def make_idempotency_key(run_id: str, step_id: str) -> str:
    """Derive a deterministic idempotency key for (run_id, step_id) to deduplicate external side effects."""
    return hashlib.sha256(f"{run_id}:{step_id}".encode("utf-8")).hexdigest()[:24]


class DurableRunEngine:
    """SQLite WAL-backed durable execution engine guaranteeing zero-duplicate replay after crashes."""

    def __init__(self, db_path: str | Path) -> None:
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS step_checkpoints (
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                status TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                result_json TEXT,
                PRIMARY KEY (run_id, step_id)
            );
            CREATE TABLE IF NOT EXISTS approvals (
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                approved INTEGER NOT NULL,
                reviewer TEXT NOT NULL,
                PRIMARY KEY (run_id, step_id)
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DurableRunEngine":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def get_completed(self, run_id: str, step_id: str) -> tuple[bool, Any]:
        row = self.conn.execute(
            "SELECT status, result_json FROM step_checkpoints WHERE run_id=? AND step_id=?",
            (run_id, step_id),
        ).fetchone()
        if row and row[0] == "COMPLETED":
            return True, json.loads(row[1])
        return False, None

    def run_step(self, run_id: str, step_id: str, activity_fn: Callable[[], Any]) -> Any:
        done, cached = self.get_completed(run_id, step_id)
        if done:
            return cached

        idem_key = make_idempotency_key(run_id, step_id)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO step_checkpoints (run_id, step_id, status, idempotency_key, result_json)
            VALUES (?, ?, 'STARTED', ?, NULL)
            """,
            (run_id, step_id, idem_key),
        )
        self.conn.commit()

        result = activity_fn()

        self.conn.execute(
            "UPDATE step_checkpoints SET status='COMPLETED', result_json=? WHERE run_id=? AND step_id=?",
            (json.dumps(result, ensure_ascii=False), run_id, step_id),
        )
        self.conn.commit()
        return result

    def wait_approval(self, run_id: str, step_id: str, reason: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT approved, reviewer FROM approvals WHERE run_id=? AND step_id=?",
            (run_id, step_id),
        ).fetchone()
        if row:
            return {"approved": bool(row[0]), "reviewer": row[1]}

        idem_key = make_idempotency_key(run_id, step_id)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO step_checkpoints (run_id, step_id, status, idempotency_key, result_json)
            VALUES (?, ?, 'SUSPENDED', ?, ?)
            """,
            (run_id, step_id, idem_key, json.dumps({"reason": reason}, ensure_ascii=False)),
        )
        self.conn.commit()
        raise SuspendedRunError(run_id, step_id, reason)

    def grant_approval(self, run_id: str, step_id: str, *, approved: bool, reviewer: str = "human") -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO approvals (run_id, step_id, approved, reviewer) VALUES (?, ?, ?, ?)",
            (run_id, step_id, 1 if approved else 0, reviewer),
        )
        self.conn.commit()
```

</details>
