---
noteTitle: 动手实验代码
order: 1
---

# Triton 算子融合入门 · 动手实验代码

## Lab Kata · Block-Tiled 融合 Softmax / RMSNorm 与 HBM 流量账本 (`triton-kernels`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，零 Linux-only Triton 编译依赖；逻辑与 Triton Block-level SPMD + `mask/other` + FP32 片上累加语义 100% 同构）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node triton-kernels --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `block_tiled_fused_softmax`：支持非 2 的幂维度与多块在线归约（尾部 `-inf` 填充、FP32 内部累加）+ HBM 字节统计（验证单块 4× 流量缩减）；
   - `block_tiled_fused_rmsnorm`：分块 FP32 平方和归约（免疫 FP16 离群值平方溢出）+ HBM 字节统计（验证 >3× 流量缩减）。
3. **跑绿灯**：`python scripts/run-labs.py --node triton-kernels`
4. **故障注入演练**：`python scripts/run-labs.py --node triton-kernels --mode bugs`（复现 `other=0.0` 全负数行崩溃与 FP16 平方和 `NaN` 溢出）
5. **参考答案**：`python scripts/run-labs.py --node triton-kernels --mode solution`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): Block-Tiled Fused Softmax, Fused RMSNorm & HBM Traffic Ledger.

运行验证：
  python scripts/run-labs.py --node triton-kernels --mode exercise
核对参考答案：
  python scripts/run-labs.py --node triton-kernels --mode solution
"""

from __future__ import annotations

import torch


def block_tiled_fused_softmax(x: torch.Tensor, *, block_size: int = 64) -> tuple[torch.Tensor, dict]:
    """Block-tiled online safe softmax (FP32 internal accumulation) + HBM traffic telemetry.

    Requirements:
      - Input x has shape [M, N] (N may not be a multiple of block_size).
      - Tile columns by `block_size`; cast each tile to FP32, pad tail lanes with -inf
        when computing running max & exp denominator (never let 0.0 corrupt all-negative rows!).
      - Return (out, stats) where stats contains:
        * "tensor_bytes": V = M * N * elem_bytes
        * "unfused_hbm_bytes": 8 * V (5 eager kernels: max 1V + sub 2V + exp 2V + sum 1V + div 2V)
        * "fused_hbm_bytes": 2 * V if block_size >= N else 3 * V
        * "traffic_reduction": unfused_hbm_bytes / fused_hbm_bytes
    """
    # TODO(Kata): 实现分块在线 FP32 Safe Softmax（尾部 -inf 填充）并返回输出张量及 HBM 流量统计
    raise NotImplementedError("TODO(Kata): implement block_tiled_fused_softmax")


def block_tiled_fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    block_size: int = 64,
) -> tuple[torch.Tensor, dict]:
    """Block-tiled Fused RMSNorm with FP32 square-sum accumulation + HBM traffic ledger.

    Requirements:
      - Input x has shape [M, N], weight has shape [N].
      - Accumulate sum(x^2) in FP32 across column tiles of size `block_size`, compute
        rstd = rsqrt(sum_sq / N + eps), then multiply x * rstd * weight and cast back to x.dtype.
      - Return (out, stats) with:
        * "tensor_bytes": V = M * N * elem_bytes
        * "unfused_hbm_bytes": 7 * V + weight.nbytes
        * "fused_hbm_bytes": (2 * V if block_size >= N else 3 * V) + weight.nbytes
        * "traffic_reduction": unfused_hbm_bytes / fused_hbm_bytes
    """
    # TODO(Kata): 实现分块 FP32 累加的 Fused RMSNorm 并返回输出张量及 HBM 流量统计
    raise NotImplementedError("TODO(Kata): implement block_tiled_fused_rmsnorm")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

block_tiled_fused_softmax = mod.block_tiled_fused_softmax
block_tiled_fused_rmsnorm = mod.block_tiled_fused_rmsnorm


class TestTritonFusedOps(unittest.TestCase):
    def test_fused_softmax_all_negative_non_power_of_2_and_traffic(self):
        torch.manual_seed(0)
        # Non-power-of-2 N=137, shifted negative to catch wrong other=0.0 padding bugs
        x = torch.randn(12, 137, dtype=torch.float32) - 10.0
        ref = torch.softmax(x, dim=-1)

        out_single, stats_single = block_tiled_fused_softmax(x, block_size=256)
        self.assertTrue(torch.allclose(out_single, ref, atol=1e-6, rtol=1e-5))
        self.assertAlmostEqual(stats_single["traffic_reduction"], 4.0, places=6)

        # Multi-tile (block_size < N) still exact and reduces traffic by 8/3 >= 2.66x
        out_tiled, stats_tiled = block_tiled_fused_softmax(x, block_size=32)
        self.assertTrue(torch.allclose(out_tiled, ref, atol=1e-6, rtol=1e-5))
        self.assertGreater(stats_tiled["traffic_reduction"], 2.6)

    def test_fused_rmsnorm_fp16_outliers_and_3x_traffic_reduction(self):
        torch.manual_seed(7)
        x = torch.randn(16, 193, dtype=torch.float16)
        x[0, 5] = 300.0  # Would overflow FP16 if squared without FP32 cast
        w = torch.randn(193, dtype=torch.float16)

        xf = x.float()
        ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(torch.float16)

        out_single, stats_single = block_tiled_fused_rmsnorm(x, w, eps=1e-6, block_size=256)
        self.assertTrue(torch.isfinite(out_single).all())
        self.assertTrue(torch.allclose(out_single.float(), ref.float(), atol=2e-2, rtol=2e-2))
        self.assertGreater(stats_single["traffic_reduction"], 3.0)

        out_tiled, _ = block_tiled_fused_rmsnorm(x, w, eps=1e-6, block_size=48)
        self.assertTrue(torch.allclose(out_tiled.float(), ref.float(), atol=2e-2, rtol=2e-2))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: Triton Mask Padding & Low-Precision Accumulation Bugs."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import block_tiled_fused_rmsnorm, block_tiled_fused_softmax


def drill_1_softmax_zero_padding_corrupts_all_negative_row() -> None:
    """Fault 1: Using tl.load(..., other=0.0) instead of -inf corrupts Softmax on all-negative rows."""
    print("=== Drill 1: Triton Softmax 越界 mask 误填 other=0.0 污染全负数行 ===")
    # Row has N=5 elements, all strongly negative; Triton pads to next_power_of_2(5) = 8
    x = torch.tensor([[-5.0, -6.0, -7.0, -8.0, -9.0]], dtype=torch.float32)
    ref, _ = block_tiled_fused_softmax(x, block_size=8)

    # Buggy Triton kernel pads 3 tail slots with 0.0 instead of -inf!
    padded_buggy = torch.cat([x[0], torch.zeros(3)], dim=0)
    m_buggy = padded_buggy.max()  # 0.0 instead of -5.0!
    num_buggy = torch.exp(padded_buggy - m_buggy)
    # Tail slots contribute exp(0)=1.0 each (total +3.0) to denominator!
    out_buggy = (num_buggy / num_buggy.sum())[:5]

    print(f"  [正确 other=-inf] sum(probs) = {ref.sum().item():.6f} | probs = {[round(v, 4) for v in ref[0].tolist()]}")
    print(f"  [错误 other=0.0 ] sum(probs) = {out_buggy.sum().item():.6f} | probs = {[round(v, 5) for v in out_buggy.tolist()]} (概率和跌至 0.3%!)")
    assert abs(ref.sum().item() - 1.0) < 1e-6
    assert out_buggy.sum().item() < 0.02
    print("  [根治] Softmax / LogSumExp 的 tl.load 掩码越界默认值必须为 -float('inf')，使 exp(-inf)=0。\n")


def drill_2_fp16_rmsnorm_square_overflow_nan() -> None:
    """Fault 2: Accumulating x*x directly in FP16 overflows to inf/NaN when |x| > 256 (or sum > 65504)."""
    print("=== Drill 2: FP16 下未转 FP32 直接算 RMSNorm 平方和触发 inf -> 0/NaN 崩塌 ===")
    torch.manual_seed(0)
    # Realistic LLM hidden activation with outlier ~300.0 (exceeds sqrt(65504)=255.9!)
    x = torch.randn(4, 1024, dtype=torch.float16)
    x[0, 17] = 300.0
    w = torch.ones(1024, dtype=torch.float16)

    good, _ = block_tiled_fused_rmsnorm(x, w, eps=1e-6, block_size=256)
    # Buggy pure-FP16 RMSNorm (no .to(tl.float32)):
    bad_sq = (x * x).mean(dim=-1, keepdim=True)  # 300^2 = 90000 -> FP16 inf!
    bad = x * torch.rsqrt(bad_sq + torch.tensor(1e-6, dtype=torch.float16)) * w

    print(f"  [FP32 片上累加] row 0 finite={torch.isfinite(good[0]).all().item()} | max_abs={good[0].abs().max().item():.2f}")
    print(f"  [纯 FP16 累加 ] row 0 mean(x^2)={bad_sq[0].item()} | row 0 all-zero/NaN={not torch.isfinite(bad[0]).all().item() or bad[0].abs().max().item() == 0.0}")
    assert torch.isfinite(good).all()
    assert torch.isinf(bad_sq[0]).item() and (torch.isnan(bad[0]).any().item() or bad[0].abs().max().item() == 0.0)
    print("  [根治] tl.load 后立即 .to(tl.float32)，所有归约与 rsqrt/exp 在 FP32 寄存器完成，tl.store 前再转回。\n")


if __name__ == "__main__":
    drill_1_softmax_zero_padding_corrupts_all_negative_row()
    drill_2_fp16_rmsnorm_square_overflow_nan()
    print("All Triton Kernel Fusion fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): Block-Tiled Fused Softmax, Fused RMSNorm & HBM Traffic Ledger."""

from __future__ import annotations

import torch


def block_tiled_fused_softmax(x: torch.Tensor, *, block_size: int = 64) -> tuple[torch.Tensor, dict]:
    """Block-tiled online safe softmax (FP32 internal accumulation) + HBM traffic telemetry.

    Simulates Triton's blockwise tiled reduction over arbitrary non-power-of-2 column width N,
    reading each row once (pass-1 online max/sum when block_size >= N, or 2-pass tiled when N > block_size)
    while avoiding intermediate N-wide HBM tensors produced by unfused eager ops.
    """
    assert x.ndim == 2, "Expected 2D tensor [M, N]"
    m, n = x.shape
    elem_bytes = x.element_size()
    out = torch.empty_like(x)

    for r in range(m):
        row = x[r]
        # Pass 1 (online blockwise max & denominator): identical math to Triton block reduction
        m_running = torch.tensor(float("-inf"), dtype=torch.float32, device=x.device)
        l_running = torch.tensor(0.0, dtype=torch.float32, device=x.device)
        for c0 in range(0, n, block_size):
            c1 = min(n, c0 + block_size)
            tile = row[c0:c1].float()
            # Emulate masked padding with -inf so padded lanes never corrupt max or sum
            if c1 - c0 < block_size:
                pad = torch.full((block_size - (c1 - c0),), float("-inf"), dtype=torch.float32, device=x.device)
                tile_padded = torch.cat([tile, pad], dim=0)
            else:
                tile_padded = tile
            m_tile = tile_padded.max()
            m_new = torch.maximum(m_running, m_tile)
            l_running = l_running * torch.exp(m_running - m_new) + torch.exp(tile_padded - m_new).sum()
            m_running = m_new

        # Pass 2: normalize and write once
        for c0 in range(0, n, block_size):
            c1 = min(n, c0 + block_size)
            tile = row[c0:c1].float()
            out[r, c0:c1] = (torch.exp(tile - m_running) / l_running).to(x.dtype)

    v = m * n * elem_bytes
    # Single-block fits entirely in SRAM (1 read + 1 write = 2V); multi-tile reads input twice + 1 write = 3V
    fused_bytes = 2 * v if block_size >= n else 3 * v
    unfused_bytes = 8 * v  # max(1V) + sub(2V) + exp(2V) + sum(1V) + div(2V) = 8V
    stats = {
        "tensor_bytes": v,
        "unfused_hbm_bytes": unfused_bytes,
        "fused_hbm_bytes": fused_bytes,
        "traffic_reduction": unfused_bytes / fused_bytes,
    }
    return out, stats


def block_tiled_fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    block_size: int = 64,
) -> tuple[torch.Tensor, dict]:
    """Block-tiled Fused RMSNorm with FP32 square-sum accumulation + HBM traffic ledger."""
    assert x.ndim == 2 and weight.ndim == 1 and x.shape[1] == weight.shape[0]
    m, n = x.shape
    elem_bytes = x.element_size()
    out = torch.empty_like(x)

    for r in range(m):
        row = x[r]
        sum_sq = torch.tensor(0.0, dtype=torch.float32, device=x.device)
        for c0 in range(0, n, block_size):
            c1 = min(n, c0 + block_size)
            tile = row[c0:c1].float()
            # Masked padding uses other=0.0 so out-of-bounds lanes contribute 0 to sum_sq
            sum_sq = sum_sq + (tile * tile).sum()
        rstd = torch.rsqrt(sum_sq / n + eps)
        for c0 in range(0, n, block_size):
            c1 = min(n, c0 + block_size)
            tile = row[c0:c1].float()
            w_tile = weight[c0:c1].float()
            out[r, c0:c1] = (tile * rstd * w_tile).to(x.dtype)

    v = m * n * elem_bytes
    w_bytes = n * weight.element_size()
    # Unfused eager: pow2(2V) + mean(1V) + mul_rstd(2V) + mul_w(2V + w_bytes) = 7V + w_bytes
    unfused_bytes = 7 * v + w_bytes
    # Fused: single-block 1 read X + 1 read W(cached) + 1 write Y = 2V + w_bytes; multi-tile 3V + w_bytes
    fused_bytes = (2 * v if block_size >= n else 3 * v) + w_bytes
    stats = {
        "tensor_bytes": v,
        "unfused_hbm_bytes": unfused_bytes,
        "fused_hbm_bytes": fused_bytes,
        "traffic_reduction": unfused_bytes / fused_bytes,
    }
    return out, stats
```

</details>
