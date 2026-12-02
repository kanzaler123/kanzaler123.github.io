---
noteTitle: 动手实验代码
order: 1
---

# 连续批处理与引擎调度 · 动手实验代码

## Lab Kata · Continuous Batching 与 Chunked Prefill 迭代级调度 (`continuous-batching`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node continuous-batching --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现 `run_static_batching` 与带分块预算的 `run_continuous_batching`
3. **跑绿灯**：`python scripts/run-labs.py --node continuous-batching`（验证空泡消除、分块压低单步 Token 峰值与延迟到达约束）
4. **故障注入演练**：`python scripts/run-labs.py --node continuous-batching --mode bugs`（复现长短混排木桶空泡与无分块长 Prompt 尖刺）
5. **参考答案 / 对比演练**：
   - `python scripts/run-labs.py --node continuous-batching --mode solution`
   - `python 03-ai-infra-basics/continuous-batching/labs/benchmark.py`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): Static Batching vs Iteration-Level Continuous Batching (+ Chunked Prefill).

运行验证：
  python scripts/run-labs.py --node continuous-batching --mode exercise
核对参考答案：
  python scripts/run-labs.py --node continuous-batching --mode solution
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RequestSpec:
    req_id: str
    arrive_step: int
    prefill_tokens: int
    decode_tokens: int


@dataclass
class ScheduleReport:
    total_steps: int
    busy_slot_steps: int
    total_slot_steps: int
    max_tokens_in_step: int

    @property
    def utilization(self) -> float:
        return self.busy_slot_steps / max(1, self.total_slot_steps)


def run_static_batching(requests: list[RequestSpec], *, max_batch: int = 2) -> ScheduleReport:
    """Group requests into fixed batches of size `max_batch`; each batch runs until its longest request finishes.

    Step 0 of a batch processes each request's prefill_tokens; steps 1..r.decode_tokens process 1 decode token.
    Requests finishing early sit idle as padding bubbles until the longest request in the batch completes.
    """
    # TODO(Kata): 按 max_batch 分组执行静态批处理，统计总步数、有效槽位步数与单步最大 Token 数
    raise NotImplementedError("TODO(Kata): implement run_static_batching")


def run_continuous_batching(
    requests: list[RequestSpec],
    *,
    max_batch: int = 2,
    chunk_budget: int | None = None,
) -> ScheduleReport:
    """Iteration-level scheduler with optional Chunked Prefill token budget.

    At each step:
      1. Admit arrived unfinished requests into `active` up to `max_batch`.
      2. For each active request: if prefill remains, consume up to remaining `chunk_budget`
         (or full prefill if chunk_budget is None); else consume 1 decode token.
      3. Immediately evict requests with rem_p == 0 and rem_d == 0 so new requests can join next step.
    """
    # TODO(Kata): 实现迭代级连续批调度循环，支持按 chunk_budget 切分 Prefill 并立即释放已完成请求槽位
    raise NotImplementedError("TODO(Kata): implement run_continuous_batching")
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

RequestSpec = mod.RequestSpec
run_continuous_batching = mod.run_continuous_batching
run_static_batching = mod.run_static_batching


class TestContinuousBatching(unittest.TestCase):
    def test_continuous_eliminates_padding_bubbles_over_static(self):
        reqs = [
            RequestSpec("R1", 0, 8, 2),
            RequestSpec("R2", 0, 2, 10),
            RequestSpec("R3", 0, 12, 2),
            RequestSpec("R4", 0, 4, 8),
        ]
        stat = run_static_batching(reqs, max_batch=2)
        cont = run_continuous_batching(reqs, max_batch=2)

        self.assertLess(cont.total_steps, stat.total_steps)
        self.assertGreater(cont.utilization, stat.utilization)

    def test_chunked_prefill_bounds_step_token_spike(self):
        reqs = [
            RequestSpec("R1", 0, 16, 4),
            RequestSpec("R2", 0, 2, 6),
        ]
        unchunked = run_continuous_batching(reqs, max_batch=2, chunk_budget=None)
        chunked = run_continuous_batching(reqs, max_batch=2, chunk_budget=4)
        self.assertLess(chunked.max_tokens_in_step, unchunked.max_tokens_in_step)

    def test_delayed_arrival_respects_arrive_step(self):
        reqs = [
            RequestSpec("early", 0, 4, 2),
            RequestSpec("late", 5, 4, 2),
        ]
        rep = run_continuous_batching(reqs, max_batch=2)
        # Early finishes at step 3, idle steps 3..4, late runs steps 5..7 -> total 8 steps
        self.assertEqual(rep.total_steps, 8)
        self.assertEqual(rep.busy_slot_steps, 6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: Static Batching Head-of-Line Blocking & Unchunked Prefill Spikes."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import RequestSpec, run_continuous_batching, run_static_batching


def drill_1_static_batch_straggler_bubble() -> None:
    """Fault 1: Mixing 1 long-output request with short requests wastes >50% GPU slots in Static Batching."""
    print("=== Drill 1: 长短输出混排下 Static Batching 木桶空泡灾难 ===")
    reqs = [
        RequestSpec("short-A", 0, 16, 2),
        RequestSpec("long-B", 0, 16, 60),
        RequestSpec("short-C", 0, 16, 2),
        RequestSpec("short-D", 0, 16, 2),
    ]
    stat = run_static_batching(reqs, max_batch=2)
    cont = run_continuous_batching(reqs, max_batch=2)
    print(f"  Static Batching     : steps={stat.total_steps:>2} | util={stat.utilization*100:5.1f}% (short-A 早早吐完却霸占槽位 58 步!)")
    print(f"  Continuous Batching : steps={cont.total_steps:>2} | util={cont.utilization*100:5.1f}% (空槽即刻回填 short-C/D!)")
    assert stat.utilization < 0.60
    assert cont.utilization > stat.utilization
    assert cont.total_steps < stat.total_steps
    print("  [根治] 采用 Iteration-Level Continuous Batching，每步结束立即回收 EOS 请求槽位。\n")


def drill_2_unchunked_long_prefill_tpot_spike() -> None:
    """Fault 2: A single 8192-token prompt without Chunked Prefill causes a massive single-step token spike."""
    print("=== Drill 2: 关闭 Chunked Prefill 时长 Prompt 制造单步巨型尖刺（阻塞并发 Decode）===")
    reqs = [
        RequestSpec("dec-1", 0, 8, 20),
        RequestSpec("dec-2", 0, 8, 20),
        RequestSpec("huge-rag", 3, 8192, 4),
    ]
    unchunked = run_continuous_batching(reqs, max_batch=3, chunk_budget=None)
    chunked = run_continuous_batching(reqs, max_batch=3, chunk_budget=512)
    print(f"  无分块 Continuous : max_tokens_in_step = {unchunked.max_tokens_in_step:>5} (Decode 被单步 8192 Tok 拖垮 TPOT!)")
    print(f"  分块 Chunk=512    : max_tokens_in_step = {chunked.max_tokens_in_step:>5} (峰值下降 {unchunked.max_tokens_in_step / chunked.max_tokens_in_step:.1f}x!)")
    assert unchunked.max_tokens_in_step >= 8192
    assert chunked.max_tokens_in_step <= 514
    print("  [根治] 在调度器中设置 max_num_batched_tokens (Chunk Budget)，将长 Prefill 切块与 Decode 搭便车。\n")


if __name__ == "__main__":
    drill_1_static_batch_straggler_bubble()
    drill_2_unchunked_long_prefill_tpot_spike()
    print("All Continuous Batching fault drills completed cleanly.")
```

## `benchmark.py`

```python
"""Benchmark: Compare Static vs Continuous vs Chunked Prefill across skewed lengths."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "solution")
mod = importlib.import_module(TARGET)
RequestSpec = mod.RequestSpec
run_continuous_batching = mod.run_continuous_batching
run_static_batching = mod.run_static_batching


def main() -> None:
    reqs = [
        RequestSpec("short-1", 0, 4, 2),
        RequestSpec("long-1", 0, 32, 24),
        RequestSpec("short-2", 1, 8, 3),
        RequestSpec("med-1", 2, 16, 10),
        RequestSpec("short-3", 3, 4, 2),
        RequestSpec("long-2", 4, 24, 18),
    ]
    print(f"Target: {TARGET}")
    s = run_static_batching(reqs, max_batch=3)
    c = run_continuous_batching(reqs, max_batch=3)
    cp = run_continuous_batching(reqs, max_batch=3, chunk_budget=8)
    for name, r in [("Static", s), ("Continuous", c), ("Continuous+Chunked(8)", cp)]:
        print(f"{name:<22} | steps={r.total_steps:>2} | util={r.utilization*100:>5.1f}% | max_step_tokens={r.max_tokens_in_step}")


if __name__ == "__main__":
    main()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): Static Batching vs Iteration-Level Continuous Batching (+ Chunked Prefill)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RequestSpec:
    req_id: str
    arrive_step: int
    prefill_tokens: int
    decode_tokens: int


@dataclass
class ScheduleReport:
    total_steps: int
    busy_slot_steps: int
    total_slot_steps: int
    max_tokens_in_step: int

    @property
    def utilization(self) -> float:
        return self.busy_slot_steps / max(1, self.total_slot_steps)


def run_static_batching(requests: list[RequestSpec], *, max_batch: int = 2) -> ScheduleReport:
    total_steps = 0
    busy = 0
    max_tok = 0
    for i in range(0, len(requests), max_batch):
        batch = requests[i : i + max_batch]
        batch_len = max(1 + r.decode_tokens for r in batch)
        total_steps += batch_len
        for step in range(batch_len):
            step_tok = 0
            for r in batch:
                if step == 0:
                    busy += 1
                    step_tok += r.prefill_tokens
                elif step <= r.decode_tokens:
                    busy += 1
                    step_tok += 1
            max_tok = max(max_tok, step_tok)
    return ScheduleReport(total_steps, busy, total_steps * max_batch, max_tok)


def run_continuous_batching(
    requests: list[RequestSpec],
    *,
    max_batch: int = 2,
    chunk_budget: int | None = None,
) -> ScheduleReport:
    pending = [
        {"spec": r, "rem_p": r.prefill_tokens, "rem_d": r.decode_tokens, "done": False}
        for r in requests
    ]
    active: list[dict] = []
    step = 0
    busy = 0
    max_tok = 0

    while any(not item["done"] for item in pending):
        for item in pending:
            if not item["done"] and item["spec"].arrive_step <= step and item not in active and len(active) < max_batch:
                active.append(item)

        if not active:
            step += 1
            continue

        budget = chunk_budget if chunk_budget is not None else 10**9
        step_tok = 0
        for item in active:
            if item["rem_p"] > 0:
                take = min(item["rem_p"], max(1, budget)) if chunk_budget is not None else item["rem_p"]
                item["rem_p"] -= take
                budget = max(0, budget - take)
                step_tok += take
                busy += 1
            elif item["rem_d"] > 0:
                item["rem_d"] -= 1
                step_tok += 1
                busy += 1

        max_tok = max(max_tok, step_tok)
        for item in list(active):
            if item["rem_p"] == 0 and item["rem_d"] == 0:
                item["done"] = True
                active.remove(item)
        step += 1

    return ScheduleReport(step, busy, step * max_batch, max_tok)
```

</details>
