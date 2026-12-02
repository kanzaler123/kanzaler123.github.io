---
noteTitle: 动手实验代码
order: 1
---

# Agentic RL 基础设施 · 动手实验代码

## Lab · 多轮 Agentic GRPO 核心引擎与严格 Observation Mask (`agentic-rl-infra`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node agentic-rl-infra` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，实现多轮轨迹掩码构造 `build_trajectory_loss_mask`（含 Next-Token 移位对齐）、组内相对优势 `compute_group_advantages`、Schulman 非负 KL 近似以及裁剪 GRPO 损失；
  3. 反复运行 `python scripts/run-labs.py --node agentic-rl-infra` 直到全部测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node agentic-rl-infra --mode bugs`，观察漏遮 Observation、Off-by-one 移位错位与朴素 KL 取负值三类致命后训练 Bug；
  5. 参考实现位于 `solution.py`。

## 实验目标
1. 精确实现多轮 `Prompt -> Assistant -> Observation -> Assistant` 的 Token 级 `loss_mask` 与 `shift_mask = raw_mask[1:]` Next-Token 对齐，零 Off-by-one 误差。
2. 实现 GRPO 组内相对优势归一化、PPO/GRPO 比率裁剪代理目标与 Schulman 非负 $k_3$ KL 惩罚。
3. 通过扰动测试验证：无论 Observation 位置上的 `logp` 发生多大剧变，GRPO 最终 Loss 严格零泄露、完全不变。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): Multi-Turn Agentic GRPO Core Engine & Observation Loss Masking.

Complete all TODO functions below so `test_correctness.py` passes!
Run:
    python scripts/run-labs.py --node agentic-rl-infra
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

VALID_ROLES = {"prompt", "assistant", "observation"}


@dataclass(frozen=True)
class Segment:
    """One contiguous role segment inside a multi-turn Agentic RL trajectory."""

    role: str  # "prompt" | "assistant" | "observation"
    tokens: tuple[int, ...]


def build_trajectory_loss_mask(
    segments: Sequence[Segment],
) -> tuple[list[int], list[int], list[int]]:
    """Pack multi-turn segments into `(input_ids, raw_mask, shift_mask)`.

    Requirements:
    - Validate every `seg.role` is in `VALID_ROLES`; raise `ValueError` otherwise.
    - Concatenate all tokens into `input_ids`.
    - Construct `raw_mask` of the same length as `input_ids`:
      - `1` ONLY for `role == "assistant"`
      - `0` STRICTLY for `role == "prompt"` and `role == "observation"`
    - Construct `shift_mask = raw_mask[1:]` (aligned with causal next-token targets
      `target_ids[t] = input_ids[t + 1]` predicted by `logits[t]`).
      For empty or 1-token sequences, `shift_mask` is `[]`.
    - Return `(input_ids, raw_mask, shift_mask)`.
    """
    raise NotImplementedError("TODO: implement multi-turn build_trajectory_loss_mask")


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Compute GRPO group-relative normalized advantages: `(r_i - mean) / (std + eps)`.

    Requirements:
    - Raise `ValueError` if `rewards` is empty.
    - Use population standard deviation `sqrt(mean((r_i - mean)^2))`.
    - If `std == 0.0` (all group rewards identical), return `[0.0] * len(rewards)` cleanly.
    """
    raise NotImplementedError("TODO: implement GRPO compute_group_advantages")


def schulman_kl_approx(ref_logp: float, new_logp: float) -> float:
    """Unbiased non-negative Schulman k3 KL estimator: `exp(ref - new) - (ref - new) - 1`.

    Always satisfies `kl >= 0.0` and equals `0.0` when `new_logp == ref_logp`.
    """
    raise NotImplementedError("TODO: implement Schulman non-negative KL approximation")


def grpo_token_objective(
    new_logp: float,
    old_logp: float,
    ref_logp: float,
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> float:
    """Compute per-token GRPO objective (to be MAXIMIZED; loss is its negation):

        ratio = exp(new_logp - old_logp)
        clipped = min(max(ratio, 1 - clip_eps), 1 + clip_eps)
        surrogate = min(ratio * advantage, clipped * advantage)
        return surrogate - kl_beta * schulman_kl_approx(ref_logp, new_logp)
    """
    raise NotImplementedError("TODO: implement clipped GRPO token surrogate + KL")


def compute_grpo_batch_loss(
    trajectories_new_lp: Sequence[Sequence[float]],
    trajectories_old_lp: Sequence[Sequence[float]],
    trajectories_ref_lp: Sequence[Sequence[float]],
    shift_masks: Sequence[Sequence[int]],
    rewards: Sequence[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> float:
    """Compute masked batch GRPO loss over a group of G multi-turn trajectories.

    Requirements:
    - Validate all 5 outer sequences have the same non-zero length `G`.
    - Compute group advantages via `compute_group_advantages(rewards)`.
    - For each trajectory `i` and next-token position `t`:
      - Validate `len(new_lp) == len(old_lp) == len(ref_lp) == len(shift_mask)`.
      - Strictly skip / zero out any position where `shift_masks[i][t] == 0`
        (so even arbitrary extreme values at observation positions CANNOT leak into loss!).
      - Accumulate `obj_sum += grpo_token_objective(...)` and `active_count += 1`
        only when `shift_masks[i][t] == 1`.
    - Return `-obj_sum / max(active_count, 1)`.
    """
    raise NotImplementedError("TODO: implement masked compute_grpo_batch_loss")
```

## `test_correctness.py`

```python
import importlib
import math
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

TARGET = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
Segment = TARGET.Segment
build_trajectory_loss_mask = TARGET.build_trajectory_loss_mask
compute_group_advantages = TARGET.compute_group_advantages
schulman_kl_approx = TARGET.schulman_kl_approx
grpo_token_objective = TARGET.grpo_token_objective
compute_grpo_batch_loss = TARGET.compute_grpo_batch_loss


class TestAgenticRLGRPO(unittest.TestCase):
    def test_multi_turn_mask_and_next_token_shift_alignment(self):
        segs = [
            Segment("prompt", (1, 2, 3)),
            Segment("assistant", (10, 11)),
            Segment("observation", (90, 91, 92)),
            Segment("assistant", (20, 21)),
        ]
        ids, raw_mask, shift_mask = build_trajectory_loss_mask(segs)
        self.assertEqual(ids, [1, 2, 3, 10, 11, 90, 91, 92, 20, 21])
        self.assertEqual(raw_mask, [0, 0, 0, 1, 1, 0, 0, 0, 1, 1])
        # Target sequence is ids[1:] = [2, 3, 10, 11, 90, 91, 92, 20, 21]
        # Only predictions whose target is an assistant token (10, 11, 20, 21) have mask == 1!
        self.assertEqual(shift_mask, [0, 0, 1, 1, 0, 0, 0, 1, 1])
        targets = ids[1:]
        active_targets = [tok for tok, m in zip(targets, shift_mask) if m == 1]
        self.assertEqual(active_targets, [10, 11, 20, 21])

    def test_invalid_role_raises_value_error(self):
        with self.assertRaises(ValueError):
            build_trajectory_loss_mask([Segment("system_hack", (1, 2))])

    def test_group_advantages_zero_mean_and_identical_reward_safety(self):
        adv = compute_group_advantages([1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(sum(adv), 0.0, places=7)
        self.assertAlmostEqual(adv[0], 1.0, places=5)
        self.assertAlmostEqual(adv[1], -1.0, places=5)
        # All identical rewards must not produce NaN or divide-by-zero
        flat = compute_group_advantages([0.5, 0.5, 0.5, 0.5])
        self.assertEqual(flat, [0.0, 0.0, 0.0, 0.0])

    def test_schulman_kl_strictly_non_negative(self):
        self.assertAlmostEqual(schulman_kl_approx(-1.5, -1.5), 0.0, places=12)
        for delta in (-2.0, -0.5, -0.01, 0.01, 0.5, 2.0):
            kl = schulman_kl_approx(-1.0 + delta, -1.0)
            self.assertGreater(kl, 0.0)

    def test_grpo_clipping_positive_and_negative_advantages(self):
        # Positive advantage, ratio = exp(0.5) ~ 1.6487 > 1.2 -> clipped at 1.2 * A
        obj_pos = grpo_token_objective(-0.5, -1.0, -0.5, advantage=2.0, clip_eps=0.2, kl_beta=0.0)
        self.assertAlmostEqual(obj_pos, 1.2 * 2.0, places=7)
        # Negative advantage, ratio = exp(-0.5) ~ 0.6065 < 0.8 -> min(ratio*A, 0.8*A) = 0.8 * A
        obj_neg = grpo_token_objective(-1.5, -1.0, -1.5, advantage=-2.0, clip_eps=0.2, kl_beta=0.0)
        self.assertAlmostEqual(obj_neg, 0.8 * (-2.0), places=7)

    def test_batch_loss_completely_immune_to_observation_perturbations(self):
        segs = [
            Segment("prompt", (1, 2)),
            Segment("assistant", (10, 11)),
            Segment("observation", (90, 91)),
            Segment("assistant", (20,)),
        ]
        _, _, smask = build_trajectory_loss_mask(segs)
        # len(smask) = 6; indices 0(prompt), 3(obs), 4(obs) are masked out (0)
        new_a = [[-1.0, -0.8, -0.9, -2.0, -2.0, -0.7], [-1.0, -1.2, -1.1, -2.0, -2.0, -1.3]]
        old_lp = [[-1.0, -0.9, -0.9, -2.0, -2.0, -0.8], [-1.0, -1.1, -1.1, -2.0, -2.0, -1.2]]
        ref_lp = [[-1.0, -0.95, -0.95, -2.0, -2.0, -0.85], [-1.0, -1.05, -1.05, -2.0, -2.0, -1.15]]
        rewards = [1.0, 0.0]

        loss_clean = compute_grpo_batch_loss(new_a, old_lp, ref_lp, [smask, smask], rewards)
        # Inject extreme logp perturbations ONLY on masked-out observation positions (3 and 4)
        new_perturbed = [list(row) for row in new_a]
        new_perturbed[0][3] = -50.0
        new_perturbed[0][4] = -40.0
        new_perturbed[1][3] = -60.0
        loss_perturbed = compute_grpo_batch_loss(new_perturbed, old_lp, ref_lp, [smask, smask], rewards)
        self.assertAlmostEqual(loss_clean, loss_perturbed, places=12)
        self.assertTrue(math.isfinite(loss_clean))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`agentic-rl-infra`).

Demonstrates 3 catastrophic multi-turn Agentic RL bugs against `solution.py`:
  1. Leaking Observation tokens (`mask=1`) corrupts GRPO loss & explodes KL on tool errors.
  2. Off-by-one shift bug (`raw_mask[:-1]` instead of `raw_mask[1:]`) trains on `<obs>` start token
     while dropping the final assistant token!
  3. Naive `new_logp - ref_logp` KL estimator yields illegal negative KL values vs Schulman k3.
"""

from __future__ import annotations

from solution import (
    Segment,
    build_trajectory_loss_mask,
    compute_grpo_batch_loss,
    schulman_kl_approx,
)


def drill_1_observation_mask_leak() -> None:
    segs = [
        Segment("prompt", (1, 2)),
        Segment("assistant", (10, 11)),
        Segment("observation", (90, 91, 92)),
        Segment("assistant", (20,)),
    ]
    _, _, good_mask = build_trajectory_loss_mask(segs)
    # Bug: observation tokens erroneously marked 1!
    leaked_mask = [0, 1, 1, 1, 1, 1, 1]
    new_lp = [[-1.0, -0.8, -0.8, -8.0, -8.0, -8.0, -0.7], [-1.0, -1.2, -1.2, -8.0, -8.0, -8.0, -1.3]]
    old_lp = [[-1.0, -0.8, -0.8, -8.0, -8.0, -8.0, -0.7], [-1.0, -1.2, -1.2, -8.0, -8.0, -8.0, -1.3]]
    ref_lp = [[-1.0, -0.85, -0.85, -1.0, -1.0, -1.0, -0.75], [-1.0, -1.15, -1.15, -1.0, -1.0, -1.0, -1.25]]
    rewards = [1.0, 0.0]

    loss_good = compute_grpo_batch_loss(new_lp, old_lp, ref_lp, [good_mask, good_mask], rewards)
    loss_leaked = compute_grpo_batch_loss(new_lp, old_lp, ref_lp, [leaked_mask, leaked_mask], rewards)
    assert abs(loss_leaked - loss_good) > 10.0
    print(
        f"[BUG 1 REPRODUCED] Observation mask leak explodes loss: "
        f"clean_loss={loss_good:.4f} vs leaked_obs_loss={loss_leaked:.4f}"
    )


def drill_2_off_by_one_shift_bug() -> None:
    segs = [
        Segment("prompt", (1, 2)),
        Segment("assistant", (10, 11)),
        Segment("observation", (90, 91)),
    ]
    ids, raw_mask, good_shift = build_trajectory_loss_mask(segs)
    targets = ids[1:]  # [2, 10, 11, 90, 91]
    buggy_shift = raw_mask[:-1]  # Off-by-one! Forgot to left-shift!
    good_trained = [t for t, m in zip(targets, good_shift) if m == 1]
    buggy_trained = [t for t, m in zip(targets, buggy_shift) if m == 1]
    assert good_trained == [10, 11]
    assert 90 in buggy_trained and 10 not in buggy_trained
    print(
        f"[BUG 2 REPRODUCED] Off-by-one shift_mask (`raw[:-1]`): "
        f"trained targets={buggy_trained} (leaked obs token 90, dropped assistant token 10!) vs correct={good_trained}"
    )


def drill_3_negative_naive_kl() -> None:
    ref_lp, new_lp = -0.5, -1.2
    naive_kl = new_lp - ref_lp  # Negative!
    schulman_kl = schulman_kl_approx(ref_lp, new_lp)
    assert naive_kl < 0.0 and schulman_kl > 0.0
    print(
        f"[BUG 3 REPRODUCED] Naive KL (new-ref) = {naive_kl:.4f} (< 0 violates Gibbs inequality); "
        f"Schulman k3 KL = {schulman_kl:.4f} (>= 0)"
    )


if __name__ == "__main__":
    drill_1_observation_mask_leak()
    drill_2_off_by_one_shift_bug()
    drill_3_negative_naive_kl()
    print("All 3 Agentic RL GRPO fault-injection drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): Multi-Turn Agentic GRPO Core Engine & Observation Loss Masking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

VALID_ROLES = {"prompt", "assistant", "observation"}


@dataclass(frozen=True)
class Segment:
    """One contiguous role segment inside a multi-turn Agentic RL trajectory."""

    role: str
    tokens: tuple[int, ...]


def build_trajectory_loss_mask(
    segments: Sequence[Segment],
) -> tuple[list[int], list[int], list[int]]:
    input_ids: list[int] = []
    raw_mask: list[int] = []
    for seg in segments:
        if seg.role not in VALID_ROLES:
            raise ValueError(f"Unknown segment role: {seg.role!r}")
        mask_val = 1 if seg.role == "assistant" else 0
        for tok in seg.tokens:
            input_ids.append(tok)
            raw_mask.append(mask_val)
    shift_mask = raw_mask[1:] if len(raw_mask) > 1 else []
    return input_ids, raw_mask, shift_mask


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    if not rewards:
        raise ValueError("rewards must be non-empty")
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r == 0.0:
        return [0.0] * n
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def schulman_kl_approx(ref_logp: float, new_logp: float) -> float:
    delta = ref_logp - new_logp
    return math.exp(delta) - delta - 1.0


def grpo_token_objective(
    new_logp: float,
    old_logp: float,
    ref_logp: float,
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> float:
    ratio = math.exp(new_logp - old_logp)
    clipped = min(max(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
    surrogate = min(ratio * advantage, clipped * advantage)
    kl = schulman_kl_approx(ref_logp, new_logp)
    return surrogate - kl_beta * kl


def compute_grpo_batch_loss(
    trajectories_new_lp: Sequence[Sequence[float]],
    trajectories_old_lp: Sequence[Sequence[float]],
    trajectories_ref_lp: Sequence[Sequence[float]],
    shift_masks: Sequence[Sequence[int]],
    rewards: Sequence[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> float:
    g = len(rewards)
    if g == 0 or not (
        len(trajectories_new_lp) == len(trajectories_old_lp) == len(trajectories_ref_lp) == len(shift_masks) == g
    ):
        raise ValueError("All trajectory batch inputs must have identical non-zero length G")

    advantages = compute_group_advantages(rewards)
    obj_sum = 0.0
    active_count = 0

    for i in range(g):
        new_seq = trajectories_new_lp[i]
        old_seq = trajectories_old_lp[i]
        ref_seq = trajectories_ref_lp[i]
        mask_seq = shift_masks[i]
        if not (len(new_seq) == len(old_seq) == len(ref_seq) == len(mask_seq)):
            raise ValueError(f"Sequence length mismatch in trajectory {i}")
        adv = advantages[i]
        for n_lp, o_lp, r_lp, m in zip(new_seq, old_seq, ref_seq, mask_seq):
            if m == 0:
                continue
            obj_sum += grpo_token_objective(
                n_lp, o_lp, r_lp, adv, clip_eps=clip_eps, kl_beta=kl_beta
            )
            active_count += 1

    return -obj_sum / max(active_count, 1)
```

</details>
