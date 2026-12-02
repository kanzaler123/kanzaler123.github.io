---
noteTitle: 动手实验代码
order: 1
---

# 训练数据管线与稳定性 · 动手实验代码

## Lab Kata · Sequence Packing 块对角掩码、z-loss/Spike 检测与 Chinchilla 规划 (`data-pipeline-stability`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，离线验证 Best-Fit Sequence Packing、跨文档零泄露块对角掩码、带 `ignore_index` 的 Output z-loss、因果隔离 Loss Spike 检测器与推理感知 Scaling Laws 规划器）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node data-pipeline-stability --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `pack_sequences_best_fit`：Best-Fit Decreasing 装箱，输出 `input_ids`、`doc_ids`、按文档重置的 `position_ids`、`cu_seqlens` 及 Packing/Padding 效率对比；
   - `build_block_diagonal_causal_mask`：生成严格隔离跨文档与 Padding 位置的布尔因果掩码；
   - `compute_ce_with_z_loss`：计算标准 Cross-Entropy 与辅助 Output z-loss $\lambda_z \mathbb{E}[(\log \sum e^{z})^2]$；
   - `detect_loss_spikes`：在线因果 EWMA 异常检测（严格禁止异常步与 NaN 污染运行统计量）；
   - `plan_chinchilla_compute`：求解 Chinchilla 闭式最优点 $(N_{\text{opt}}, D_{\text{opt}})$ 以及计入 `infer_tokens` 后的推理感知最优过训方案。
3. **跑绿灯**：`python scripts/run-labs.py --node data-pipeline-stability`
4. **故障注入演练**：`python scripts/run-labs.py --node data-pipeline-stability --mode bugs`（复现漏写块对角掩码引发跨文档注意力泄露，以及异常步污染均值导致漏检）
5. **参考答案**：`python scripts/run-labs.py --node data-pipeline-stability --mode solution`

## 渐进式提示（卡壳时逐级展开）

<details><summary>Hint 1：概念与数据结构提示</summary>

- `pack_sequences_best_fit` 先把超长文档截断到 `max_seq_len`，再按文档长度从大到小排序（BFD）。维护每个槽位已存文档列表和已用长度，每次挑选剩余空间 `rem >= len(doc)` 且 `rem` 最小的槽位放入；找不到就新开槽位。
- 每个槽位中，第 $k$ 篇文档的 `doc_ids` 填 `k`、`position_ids` 填 `0, 1, ..., len(d)-1`；尾部未填满的 Padding 位置 `input_ids` 填 `pad_token_id`、`doc_ids` 填 `-1`、`position_ids` 填 `0`。
- `build_block_diagonal_causal_mask` 只需三项按位与：`(j <= i) & (doc_ids[..., :, None] == doc_ids[..., None, :]) & (doc_ids[..., :, None] >= 0)`。

</details>

<details><summary>Hint 2：核心数学与算法思路</summary>

- `compute_ce_with_z_loss`：将 `logits` 展平为 `[N, V]`、`targets` 展平为 `[N]`，有效掩码 `valid = targets != ignore_index`。`ce_loss = F.cross_entropy(logits_2d, targets_1d, ignore_index=ignore_index)`；`log_z = torch.logsumexp(logits_2d[valid], dim=-1)`；`z_loss = z_loss_weight * (log_z ** 2).mean()`。
- `detect_loss_spikes`：首步用有限值初始化 `ema_mean = loss, ema_var = 1e-4`。后续每步先判定是否 `not finite`，若 `t >= warmup_steps` 再判定 `(loss - ema_mean) > spike_z_thresh * sqrt(max(ema_var, 1e-8))` 或 `grad_norm > grad_norm_thresh`。**仅在非异常步**才更新 `ema_mean` 与 `ema_var`！
- `plan_chinchilla_compute`：
  - $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$，$N_{\text{opt}} = G (C/6)^{\frac{\beta}{\alpha+\beta}}$，$D_{\text{opt}} = G^{-1} (C/6)^{\frac{\alpha}{\alpha+\beta}}$。
  - 当 `infer_tokens > 0` 时，固定目标损失 $L_{\text{opt}} = E + A/N_{\text{opt}}^\alpha + B/D_{\text{opt}}^\beta$。对任意候选 $N < N_{\text{opt}}$（只要满足 $L_{\text{opt}} - E - A/N^\alpha > 0$），反解出达到相同损失所需的数据量 $D(N) = \left(\frac{B}{L_{\text{opt}} - E - A/N^\alpha}\right)^{1/\beta}$，在合理区间内最小化 $6 N D(N) + 2 N D_{\text{infer}}$ 即可！

</details>

<details><summary>Hint 3：边界条件与排坑检查</summary>

- `build_block_diagonal_causal_mask` 要同时支持 1D `[L]` 和 2D `[B, L]` 两种输入形状（可用 `doc_ids.unsqueeze(-1)` 与 `doc_ids.unsqueeze(-2)` 统一广播）。
- `pack_sequences_best_fit` 若输入空文档（长度为 0）应跳过；`cu_seqlens` 每个槽位应以 `0` 开头，包含每篇真实文档的累计结束下标（不含尾部 Padding）。
- `plan_chinchilla_compute` 当 `infer_tokens == 0` 时，`inference_opt_N == N_opt`、`inference_opt_D == D_opt`、`overtrain_ratio == 1.0`。

</details>

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Sequence Packing, Block-Diagonal Mask, z-loss/Spike Detection & Chinchilla Planner.

运行验证：
  python scripts/run-labs.py --node data-pipeline-stability --mode exercise
核对参考答案：
  python scripts/run-labs.py --node data-pipeline-stability --mode solution
"""

from __future__ import annotations

import torch


def pack_sequences_best_fit(
    docs: list[list[int]],
    *,
    max_seq_len: int,
    pad_token_id: int = 0,
) -> dict:
    """Pack variable-length token documents into fixed-length bins via Best-Fit Decreasing (BFD).

    Rules:
      - Ignore empty docs; truncate any doc longer than `max_seq_len` to `max_seq_len`.
      - Sort documents by length descending (BFD).
      - For each doc, place it into the existing bin with the smallest remaining capacity >= len(doc);
        if none fits, open a new bin of capacity `max_seq_len`.
      - Construct per-bin tensors of shape `[num_bins, max_seq_len]` (dtype `torch.long`):
          * `input_ids`: concatenated doc tokens, right-padded with `pad_token_id`.
          * `doc_ids`: local doc index `0, 1, 2, ...` inside each bin; `-1` on padding positions.
          * `position_ids`: resets to `0, 1, ..., len(doc)-1` for every packed doc; `0` on padding.
      - `cu_seqlens`: list of cumulative sequence-length lists per bin, e.g. `[0, len(d0), len(d0)+len(d1), ...]`.
      - `packing_efficiency`: `total_real_tokens / (num_bins * max_seq_len)`.
      - `naive_pad_efficiency`: `total_real_tokens / (num_valid_docs * max_seq_len)`.

    Return dict with keys:
      "input_ids", "doc_ids", "position_ids", "cu_seqlens", "num_bins",
      "packing_efficiency", "naive_pad_efficiency".
    """
    # TODO(Kata): 实现 Best-Fit Decreasing 序列拼箱、按文档重置 position_ids 与 cu_seqlens 生成
    raise NotImplementedError("TODO(Kata): implement pack_sequences_best_fit")


def build_block_diagonal_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build boolean block-diagonal causal attention mask supporting `[L]` or `[B, L]` doc_ids.

    Position `i` may attend to position `j` iff:
      1) `j <= i` (causal),
      2) `doc_ids[..., i] == doc_ids[..., j]` (same document — zero cross-doc leakage), AND
      3) `doc_ids[..., i] >= 0` (exclude padding tokens marked as -1).

    Return bool tensor of shape `[L, L]` (for 1D input) or `[B, L, L]` (for 2D input).
    """
    # TODO(Kata): 构造支持 [L] 与 [B, L] 的跨文档块对角因果布尔掩码
    raise NotImplementedError("TODO(Kata): implement build_block_diagonal_causal_mask")


def compute_ce_with_z_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> dict:
    """Compute token Cross-Entropy loss plus PaLM/Chameleon auxiliary Output z-loss.

    - `logits`: shape `[..., vocab_size]`, `targets`: shape `[...]` (long).
    - Filter valid positions `valid = (targets != ignore_index)`.
    - `ce_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index)`
    - `log_z = torch.logsumexp(flat_logits[valid], dim=-1)`
    - `z_loss = z_loss_weight * (log_z ** 2).mean()`
    - `total_loss = ce_loss + z_loss`
    Return dict of scalar PyTorch tensors:
      "total_loss", "ce_loss", "z_loss", "mean_log_z".
    """
    # TODO(Kata): 实现带 ignore_index 掩码的 Cross-Entropy + Output z-loss（保持可微梯度）
    raise NotImplementedError("TODO(Kata): implement compute_ce_with_z_loss")


def detect_loss_spikes(
    losses: list[float],
    grad_norms: list[float],
    *,
    ema_decay: float = 0.9,
    spike_z_thresh: float = 4.0,
    grad_norm_thresh: float = 5.0,
    warmup_steps: int = 10,
) -> dict:
    """Causal online EWMA detector for training Loss Spikes & Gradient Explosions.

    Must NOT allow detected spikes or non-finite values to corrupt running `ema_mean` / `ema_var`:
      - Initialize `ema_mean` and `ema_var = 1e-4` on the first finite step.
      - At step `t`:
          * If `loss` or `grad_norm` is NaN/Inf -> flag spike.
          * Else if `t >= warmup_steps`:
              std = sqrt(max(ema_var, 1e-8))
              if `(loss - ema_mean) > spike_z_thresh * std` or `grad_norm > grad_norm_thresh` -> flag spike.
          * ONLY if NOT flagged as spike (and finite), update causal EWMA:
              diff = loss - ema_mean
              ema_mean = ema_decay * ema_mean + (1 - ema_decay) * loss
              ema_var  = ema_decay * ema_var  + (1 - ema_decay) * (diff ** 2)
    Return dict:
      "spike_steps" (list[int]), "healthy_ema_mean" (float), "rollback_recommended" (bool: len(spike_steps) > 0).
    """
    # TODO(Kata): 实现严格因果隔离（不污染基线统计量）的在线 Loss Spike 与梯度爆炸检测器
    raise NotImplementedError("TODO(Kata): implement detect_loss_spikes")


def plan_chinchilla_compute(
    compute_flops: float,
    *,
    infer_tokens: float = 0.0,
    E: float = 1.8172,
    A: float = 482.01,
    B: float = 2085.43,
    alpha: float = 0.3478,
    beta: float = 0.3658,
) -> dict:
    """Compute Chinchilla training-optimal (N_opt, D_opt) under C = 6*N*D and inference-aware over-training plan.

    1. Training-optimal closed form (Hoffmann et al. 2022):
         G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
         N_opt = G * ((compute_flops / 6.0) ** (beta / (alpha + beta)))
         D_opt = (1.0 / G) * ((compute_flops / 6.0) ** (alpha / (alpha + beta)))
         predicted_loss = E + A / (N_opt ** alpha) + B / (D_opt ** beta)
    2. Inference-aware optimal point (Sardana et al. 2024):
       - If `infer_tokens <= 0`: `inference_opt_N = N_opt`, `inference_opt_D = D_opt`, `overtrain_ratio = 1.0`.
       - If `infer_tokens > 0`: holding target loss fixed at `predicted_loss`, find smaller `N <= N_opt`
         (with `D(N) = (B / (predicted_loss - E - A / N^alpha))^(1/beta)`) that minimizes total lifecycle FLOPs
         `C_total(N) = 6 * N * D(N) + 2 * N * infer_tokens`.
         Set `overtrain_ratio = (inference_opt_D / inference_opt_N) / (D_opt / N_opt)`.

    Return dict with keys:
      "N_opt", "D_opt", "tokens_per_param", "predicted_loss",
      "inference_opt_N", "inference_opt_D", "overtrain_ratio".
    """
    # TODO(Kata): 实现 Chinchilla 闭式算力最优点求解及推理感知全生命周期过训规划器
    raise NotImplementedError("TODO(Kata): implement plan_chinchilla_compute")
```

## `test_correctness.py`

```python
import importlib
import math
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

pack_sequences_best_fit = mod.pack_sequences_best_fit
build_block_diagonal_causal_mask = mod.build_block_diagonal_causal_mask
compute_ce_with_z_loss = mod.compute_ce_with_z_loss
detect_loss_spikes = mod.detect_loss_spikes
plan_chinchilla_compute = mod.plan_chinchilla_compute


class TestDataPipelineStability(unittest.TestCase):
    def test_best_fit_sequence_packing_and_position_reset(self):
        docs = [
            [11, 12, 13, 14, 15],   # len 5
            [21, 22, 23],           # len 3
            [31, 32, 33, 34],       # len 4
            [41, 42, 43, 44],       # len 4
            [51, 52],               # len 2
            [],                     # empty doc should be ignored
        ]
        res = pack_sequences_best_fit(docs, max_seq_len=8, pad_token_id=99)
        # Total real tokens = 18 -> BFD packs (5+3=8), (4+4=8), (2+pad6=8) => 3 bins
        self.assertEqual(res["num_bins"], 3)
        self.assertGreater(res["packing_efficiency"], res["naive_pad_efficiency"] * 1.5)
        self.assertAlmostEqual(res["packing_efficiency"], 18.0 / 24.0, places=6)

        # Verify position_ids reset to 0 at every packed doc boundary and doc_ids=-1 on padding
        for b in range(res["num_bins"]):
            cu = res["cu_seqlens"][b]
            self.assertEqual(cu[0], 0)
            for k in range(len(cu) - 1):
                s, e = cu[k], cu[k + 1]
                expected_pos = torch.arange(e - s, dtype=torch.long)
                self.assertTrue(torch.equal(res["position_ids"][b, s:e], expected_pos))
                self.assertTrue(torch.all(res["doc_ids"][b, s:e] == k).item())
            if cu[-1] < 8:
                self.assertTrue(torch.all(res["doc_ids"][b, cu[-1] :] == -1).item())
                self.assertTrue(torch.all(res["input_ids"][b, cu[-1] :] == 99).item())

    def test_block_diagonal_mask_zero_cross_document_leakage(self):
        doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, -1, -1]])
        mask = build_block_diagonal_causal_mask(doc_ids)
        self.assertEqual(tuple(mask.shape), (1, 8, 8))
        # Doc 1 cannot attend to Doc 0
        self.assertFalse(mask[0, 3:6, 0:3].any().item())
        # Padding queries attend to nothing
        self.assertFalse(mask[0, 6:, :].any().item())
        # Within Doc 1 causal lower-triangle is strictly True
        expected_doc1 = torch.tril(torch.ones((3, 3), dtype=torch.bool))
        self.assertTrue(torch.equal(mask[0, 3:6, 3:6], expected_doc1))

        # End-to-end attention invariance check when perturbing Doc 0
        torch.manual_seed(0)
        q, k, v = torch.randn(1, 8, 12), torch.randn(1, 8, 12), torch.randn(1, 8, 12)
        scores1 = (q @ k.transpose(-1, -2)).masked_fill(~mask, float("-inf"))
        out1 = torch.nan_to_num(F.softmax(scores1, dim=-1), nan=0.0) @ v

        k_pert, v_pert = k.clone(), v.clone()
        k_pert[:, :3] += 100.0
        v_pert[:, :3] -= 50.0
        scores2 = (q @ k_pert.transpose(-1, -2)).masked_fill(~mask, float("-inf"))
        out2 = torch.nan_to_num(F.softmax(scores2, dim=-1), nan=0.0) @ v_pert
        self.assertAlmostEqual((out1[:, 3:6] - out2[:, 3:6]).abs().max().item(), 0.0, places=6)

    def test_ce_with_z_loss_penalizes_logit_drift_and_respects_ignore_index(self):
        torch.manual_seed(1)
        base_logits = torch.randn(2, 6, 32)
        targets = torch.randint(0, 32, (2, 6))
        targets[:, -2:] = -100  # Padding ignored

        low_logits = base_logits.clone().requires_grad_(True)
        drifted_logits = (base_logits + 30.0).clone().requires_grad_(True)

        r_low = compute_ce_with_z_loss(low_logits, targets, z_loss_weight=1e-3, ignore_index=-100)
        r_drift = compute_ce_with_z_loss(drifted_logits, targets, z_loss_weight=1e-3, ignore_index=-100)

        # CE is shift-invariant, but z-loss dramatically penalizes the +30 drift!
        self.assertAlmostEqual(r_low["ce_loss"].item(), r_drift["ce_loss"].item(), places=4)
        self.assertGreater(r_drift["z_loss"].item(), r_low["z_loss"].item() * 20.0)

        r_drift["total_loss"].backward()
        # Ignored positions receive exact zero gradient; valid positions receive positive downward push
        self.assertEqual(drifted_logits.grad[:, -2:].abs().max().item(), 0.0)
        self.assertGreater(drifted_logits.grad[:, :-2].sum().item(), 0.0)

    def test_causal_loss_spike_detector_isolates_corrupted_steps(self):
        losses = [3.0 - 0.01 * t for t in range(30)]
        grads = [0.8] * 30
        # Inject: (1) loss spike at t=15, (2) grad explosion at t=20, (3) NaN at t=24
        losses[15] = 12.0
        grads[20] = 18.0
        losses[24] = float("nan")

        res = detect_loss_spikes(
            losses, grads, ema_decay=0.85, spike_z_thresh=4.0, grad_norm_thresh=5.0, warmup_steps=8
        )
        self.assertEqual(res["spike_steps"], [15, 20, 24])
        self.assertTrue(res["rollback_recommended"])
        # Healthy EMA must remain finite and close to ~2.7–2.9 (unpolluted by 12.0 or NaN!)
        self.assertTrue(math.isfinite(res["healthy_ema_mean"]))
        self.assertLess(res["healthy_ema_mean"], 3.1)
        self.assertGreater(res["healthy_ema_mean"], 2.5)

    def test_chinchilla_closed_form_and_inference_aware_overtraining(self):
        # 5.76e23 FLOPs (near original Chinchilla scale ~70B / 1.4T)
        base = plan_chinchilla_compute(compute_flops=5.76e23, infer_tokens=0.0)
        self.assertAlmostEqual(6.0 * base["N_opt"] * base["D_opt"], 5.76e23, delta=5.76e17)
        self.assertGreater(base["tokens_per_param"], 15.0)
        self.assertLess(base["tokens_per_param"], 30.0)
        self.assertAlmostEqual(base["overtrain_ratio"], 1.0, places=6)

        # Adding massive inference demand (100T serving tokens) MUST shrink N and overtrain D!
        inf_plan = plan_chinchilla_compute(compute_flops=5.76e23, infer_tokens=1e14)
        self.assertLess(inf_plan["inference_opt_N"], base["N_opt"] * 0.7)
        self.assertGreater(inf_plan["inference_opt_D"], base["D_opt"] * 1.5)
        self.assertGreater(inf_plan["overtrain_ratio"], 2.0)

        # Verify equal quality (same predicted loss) with strictly lower total lifecycle FLOPs!
        loss_inf = (
            1.8172
            + 482.01 / (inf_plan["inference_opt_N"] ** 0.3478)
            + 2085.43 / (inf_plan["inference_opt_D"] ** 0.3658)
        )
        self.assertAlmostEqual(loss_inf, base["predicted_loss"], places=4)
        c_chinchilla_total = 6 * base["N_opt"] * base["D_opt"] + 2 * base["N_opt"] * 1e14
        c_overtrain_total = 6 * inf_plan["inference_opt_N"] * inf_plan["inference_opt_D"] + 2 * inf_plan["inference_opt_N"] * 1e14
        self.assertLess(c_overtrain_total, c_chinchilla_total)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Cross-Document Packing Leakage & Spike-Polluted EMA Blindness."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import build_block_diagonal_causal_mask, detect_loss_spikes


def drill_1_naive_concat_without_block_diagonal_mask_leaks_across_docs() -> None:
    """Fault 1: Packing documents with a plain causal mask lets Doc 1 attend into unrelated Doc 0."""
    print("=== Drill 1: Sequence Packing 漏加块对角掩码导致跨文档注意力严重泄露 ===")
    torch.manual_seed(0)
    doc_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    q, k, v = torch.randn(8, 16), torch.randn(8, 16), torch.randn(8, 16)
    k_mod, v_mod = k.clone(), v.clone()
    k_mod[:4] += 10.0
    v_mod[:4] += 25.0  # Completely change Doc 0 content

    # Buggy: plain lower-triangular causal mask ignores doc boundaries
    plain_mask = torch.tril(torch.ones((8, 8), dtype=torch.bool))
    out_bad_1 = F.softmax((q @ k.T).masked_fill(~plain_mask, float("-inf")), dim=-1) @ v
    out_bad_2 = F.softmax((q @ k_mod.T).masked_fill(~plain_mask, float("-inf")), dim=-1) @ v_mod
    bad_drift = (out_bad_1[4:] - out_bad_2[4:]).abs().max().item()

    # Fixed: block-diagonal causal mask strictly isolates docs
    good_mask = build_block_diagonal_causal_mask(doc_ids)
    out_ok_1 = F.softmax((q @ k.T).masked_fill(~good_mask, float("-inf")), dim=-1) @ v
    out_ok_2 = F.softmax((q @ k_mod.T).masked_fill(~good_mask, float("-inf")), dim=-1) @ v_mod
    good_drift = (out_ok_1[4:] - out_ok_2[4:]).abs().max().item()

    print(f"  [缺陷: 朴素因果掩码] 篡改 Doc 0 后 Doc 1 输出漂移 = {bad_drift:.4f} (严重串味!)")
    print(f"  [修复: 块对角掩码  ] 篡改 Doc 0 后 Doc 1 输出漂移 = {good_drift:.6f} (严格 0 泄露!)")
    assert bad_drift > 5.0 and good_drift == 0.0
    print("  [根治] Packing 必须同时配合 Block-Diagonal Mask (FlashAttention cu_seqlens) 与每文档重置 RoPE position_ids。\n")


def drill_2_polluting_ema_with_spike_hides_consecutive_divergence() -> None:
    """Fault 2: Updating running mean/variance with a huge spike blinds the detector to subsequent spikes."""
    print("=== Drill 2: 异常 Loss Spike 污染滑动方差，导致后续持续发散被彻底漏检 ===")
    losses = [2.5 + 0.01 * ((t % 3) - 1) for t in range(25)]
    grads = [0.7] * 25
    losses[15] = 40.0  # Huge spike
    losses[16] = 8.0   # Still catastrophically diverged (+5.5 above baseline!)
    losses[17] = 7.5

    # Fixed causal isolated detector catches ALL three diverged steps
    good = detect_loss_spikes(losses, grads, ema_decay=0.9, spike_z_thresh=4.0, warmup_steps=8)

    # Buggy detector blindly updates EMA with step 15's loss=40.0 -> variance explodes, masking steps 16 & 17!
    mean, var = losses[0], 1e-4
    bad_spikes = []
    for t, l in enumerate(losses):
        if t >= 8 and (l - mean) > 4.0 * (var**0.5):
            bad_spikes.append(t)
        diff = l - mean
        mean = 0.9 * mean + 0.1 * l
        var = 0.9 * var + 0.1 * (diff * diff)  # BUG: spike pollutes baseline!

    print(f"  [缺陷: 污染基线检测器] 仅报出 {bad_spikes} -> 放过了持续崩塌的步数 16、17!")
    print(f"  [修复: 隔离基线检测器] 精准捕获全部异常步 {good['spike_steps']} (健康均值={good['healthy_ema_mean']:.2f})")
    assert good["spike_steps"] == [15, 16, 17]
    assert 16 not in bad_spikes and 17 not in bad_spikes
    print("  [根治] 异常步与 NaN 必须严格隔离在基线统计之外，连续触发立即触发检查点回滚并跳过脏数据区间。\n")


if __name__ == "__main__":
    drill_1_naive_concat_without_block_diagonal_mask_leaks_across_docs()
    drill_2_polluting_ema_with_spike_hides_consecutive_divergence()
    print("All Data Pipeline & Stability fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Sequence Packing, Block-Diagonal Mask, z-loss/Spike Detection & Chinchilla Planner."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def pack_sequences_best_fit(
    docs: list[list[int]],
    *,
    max_seq_len: int,
    pad_token_id: int = 0,
) -> dict:
    clean_docs = [list(d[:max_seq_len]) for d in docs if len(d) > 0]
    if not clean_docs:
        raise ValueError("docs must contain at least one non-empty sequence")

    sorted_docs = sorted(clean_docs, key=len, reverse=True)
    bins: list[list[list[int]]] = []
    bin_rem: list[int] = []

    for doc in sorted_docs:
        doc_len = len(doc)
        best_idx = -1
        best_rem = max_seq_len + 1
        for idx, rem in enumerate(bin_rem):
            if rem >= doc_len and rem < best_rem:
                best_rem = rem
                best_idx = idx
        if best_idx >= 0:
            bins[best_idx].append(doc)
            bin_rem[best_idx] -= doc_len
        else:
            bins.append([doc])
            bin_rem.append(max_seq_len - doc_len)

    num_bins = len(bins)
    input_ids = torch.full((num_bins, max_seq_len), pad_token_id, dtype=torch.long)
    doc_ids = torch.full((num_bins, max_seq_len), -1, dtype=torch.long)
    position_ids = torch.zeros((num_bins, max_seq_len), dtype=torch.long)
    cu_seqlens: list[list[int]] = []

    total_real_tokens = 0
    for b_idx, bin_docs in enumerate(bins):
        offset = 0
        cu = [0]
        for local_doc_id, doc in enumerate(bin_docs):
            dlen = len(doc)
            input_ids[b_idx, offset : offset + dlen] = torch.tensor(doc, dtype=torch.long)
            doc_ids[b_idx, offset : offset + dlen] = local_doc_id
            position_ids[b_idx, offset : offset + dlen] = torch.arange(dlen, dtype=torch.long)
            offset += dlen
            cu.append(offset)
            total_real_tokens += dlen
        cu_seqlens.append(cu)

    return {
        "input_ids": input_ids,
        "doc_ids": doc_ids,
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
        "num_bins": num_bins,
        "packing_efficiency": total_real_tokens / float(num_bins * max_seq_len),
        "naive_pad_efficiency": total_real_tokens / float(len(clean_docs) * max_seq_len),
    }


def build_block_diagonal_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    seq_len = doc_ids.shape[-1]
    idx = torch.arange(seq_len, device=doc_ids.device)
    causal = idx[None, :] <= idx[:, None]
    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    valid_q = doc_ids.unsqueeze(-1) >= 0
    return causal & same_doc & valid_q


def compute_ce_with_z_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> dict:
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        raise ValueError("No valid (non-ignored) targets present")

    ce_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index)
    log_z = torch.logsumexp(flat_logits[valid], dim=-1)
    z_loss = z_loss_weight * (log_z**2).mean()
    total_loss = ce_loss + z_loss
    return {
        "total_loss": total_loss,
        "ce_loss": ce_loss,
        "z_loss": z_loss,
        "mean_log_z": log_z.mean(),
    }


def detect_loss_spikes(
    losses: list[float],
    grad_norms: list[float],
    *,
    ema_decay: float = 0.9,
    spike_z_thresh: float = 4.0,
    grad_norm_thresh: float = 5.0,
    warmup_steps: int = 10,
) -> dict:
    if len(losses) != len(grad_norms):
        raise ValueError("losses and grad_norms must have equal length")

    spike_steps: list[int] = []
    ema_mean: float | None = None
    ema_var: float = 1e-4

    for t, (loss, gn) in enumerate(zip(losses, grad_norms)):
        finite = math.isfinite(loss) and math.isfinite(gn)
        if not finite:
            spike_steps.append(t)
            continue

        if ema_mean is None:
            ema_mean = float(loss)
            ema_var = 1e-4
            continue

        is_spike = False
        if t >= warmup_steps:
            std = math.sqrt(max(ema_var, 1e-8))
            if (loss - ema_mean) > spike_z_thresh * std or gn > grad_norm_thresh:
                is_spike = True

        if is_spike:
            spike_steps.append(t)
        else:
            diff = loss - ema_mean
            ema_mean = ema_decay * ema_mean + (1.0 - ema_decay) * loss
            ema_var = ema_decay * ema_var + (1.0 - ema_decay) * (diff * diff)

    return {
        "spike_steps": spike_steps,
        "healthy_ema_mean": float(ema_mean if ema_mean is not None else float("nan")),
        "rollback_recommended": len(spike_steps) > 0,
    }


def plan_chinchilla_compute(
    compute_flops: float,
    *,
    infer_tokens: float = 0.0,
    E: float = 1.8172,
    A: float = 482.01,
    B: float = 2085.43,
    alpha: float = 0.3478,
    beta: float = 0.3658,
) -> dict:
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    a_exp = beta / (alpha + beta)
    b_exp = alpha / (alpha + beta)

    n_opt = G * ((compute_flops / 6.0) ** a_exp)
    d_opt = (1.0 / G) * ((compute_flops / 6.0) ** b_exp)
    pred_loss = E + A / (n_opt**alpha) + B / (d_opt**beta)

    if infer_tokens <= 0.0:
        inf_n, inf_d, overtrain = n_opt, d_opt, 1.0
    else:
        # Minimum feasible N where A / N^alpha < pred_loss - E
        n_min_asymp = (A / (pred_loss - E)) ** (1.0 / alpha)
        lo = math.log(n_min_asymp * 1.005)
        hi = math.log(n_opt)

        def total_cost(log_n: float) -> float:
            n = math.exp(log_n)
            rem = pred_loss - E - A / (n**alpha)
            if rem <= 1e-12:
                return float("inf")
            d = (B / rem) ** (1.0 / beta)
            return 6.0 * n * d + 2.0 * n * infer_tokens

        # Golden-section search on strictly unimodal log-N objective
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(80):
            m1 = hi - phi * (hi - lo)
            m2 = lo + phi * (hi - lo)
            if total_cost(m1) < total_cost(m2):
                hi = m2
            else:
                lo = m1
        inf_n = math.exp(0.5 * (lo + hi))
        inf_d = (B / (pred_loss - E - A / (inf_n**alpha))) ** (1.0 / beta)
        overtrain = (inf_d / inf_n) / (d_opt / n_opt)

    return {
        "N_opt": n_opt,
        "D_opt": d_opt,
        "tokens_per_param": d_opt / n_opt,
        "predicted_loss": pred_loss,
        "inference_opt_N": inf_n,
        "inference_opt_D": inf_d,
        "overtrain_ratio": overtrain,
    }
```

</details>
