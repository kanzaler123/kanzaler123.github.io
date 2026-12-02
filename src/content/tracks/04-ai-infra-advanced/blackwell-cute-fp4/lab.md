---
noteTitle: 动手实验代码
order: 1
---

# Blackwell、CuTe 与 FP4 · 动手实验代码

## Lab Kata · CuTe Layout/Swizzle、MXFP4/NVFP4 微缩放与 Fused Linear CE (`blackwell-cute-fp4`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，离线完整验证 CuTe Layout 坐标映射、`Swizzle<B,M,S>` 零 Bank 冲突、OCP MXFP4 vs NVIDIA NVFP4 精确码表微缩放量化，以及大词表 Fused Linear Cross-Entropy 零 `logits` 落盘与精确梯度等价）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node blackwell-cute-fp4 --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `cute_layout_offset`、`cute_swizzle` & `count_bank_conflicts`：CuTe 逻辑坐标到物理偏移映射、`Swizzle<B,M,S>` 自逆位异或洗牌，以及考虑同字广播的 32-Bank 冲突模拟器；
   - `quantize_mxfp4` & `dequantize_mxfp4`：每 32 元素共享 E8M0（2-幂）尺度的 OCP MXFP4（E2M1）编解码；
   - `quantize_nvfp4` & `dequantize_nvfp4`：每 16 元素共享 FP8 E4M3 精细尺度 + 全局 FP32 尺度的 Blackwell NVFP4 编解码；
   - `fused_linear_cross_entropy_chunked`：按 `chunk_size` 分块流式计算 Loss、`grad_hidden`、`grad_weight`（绝不物化完整 `[N, V]` `logits`）并核算显存压缩倍数。
3. **跑绿灯**：`python scripts/run-labs.py --node blackwell-cute-fp4`
4. **故障注入演练**：`python scripts/run-labs.py --node blackwell-cute-fp4 --mode bugs`（复现未 Swizzle 列访存触发 8-way Bank Conflict 与大词表全量落盘显存峰值对比）
5. **参考答案**：`python scripts/run-labs.py --node blackwell-cute-fp4 --mode solution`

## 渐进式提示（卡壳时逐级展开）

<details><summary>Hint 1：概念与数据结构提示</summary>

- `cute_swizzle(offset, b_bits, m_base, s_shift)` 严格遵循位运算：`mask = ((1 << b_bits) - 1) << m_base`，返回 `offset ^ ((offset >> s_shift) & mask)`。
- `count_bank_conflicts(byte_offsets, num_banks=32, bank_width_bytes=4)`：每个字节偏移对应的 4B 字地址是 `word = off // bank_width_bytes`，其所属 Bank 为 `bank = word % num_banks`。对每个 Bank 统计去重后的 `word` 集合大小（同一 `word` 属于硬件广播，不产生额外冲突），取所有 Bank 的最大值即为冲突路数（`1` 表示无冲突）。
- FP4 E2M1 的 8 个非负网格值为 `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`；可用 3 bit 存幅值索引 `0..7`、最高第 4 bit（`0x08`）存符号位，完美放进 4-bit 码字 `0..15`！

</details>

<details><summary>Hint 2：核心数学与算法思路</summary>

- **MXFP4 (`block_size=32`)**：每块求 `amax = max(|block|)`；若 `amax > 0`，`scale = 2 ** ceil(log2(amax / 6.0))`（纯 2 的整数次幂 E8M0），否则 `scale = 0.0`。归一化 `block / scale` 后就近匹配 E2M1 码表。`bpw = 4.0 + 8.0 / block_size = 4.25`。
- **NVFP4 (`block_size=16`)**：
  1. `global_scale = max(|x|) / (6.0 * 448.0)`（全零张量取 `1.0`）；
  2. 每块理想局部尺度 `raw_local = (amax / 6.0) / global_scale`；
  3. 用 `torch.frexp` 模拟 FP8 E4M3 正数精度（3 位有效尾数，即 `m_q = round(m * 16.0) / 16.0`，夹紧范围 `[2^-9, 448.0]`）；
  4. 有效尺度 `eff_scale = global_scale * local_scale_e4m3`，归一化后映射 E2M1。`bpw = 4.0 + 8.0 / block_size = 4.5`。
- **Fused Linear CE**：先算全局有效 Token 数 `n_valid = (targets != ignore_index).sum()`。按 `chunk_size` 遍历 `[s:e]`：
  - `logits_c = h_c @ weight.T`
  - 数值稳定 `log_probs = logits_c - torch.logsumexp(logits_c, dim=-1, keepdim=True)`，`probs = log_probs.exp()`
  - 有效行累计 NLL 损失；令 `d_logits = probs`，有效行目标列减 `1.0`，无效行整行清零，整体除以 `n_valid`；
  - `grad_hidden[s:e] = d_logits @ weight`；`grad_weight += d_logits.T @ h_c`。

</details>

<details><summary>Hint 3：边界条件与排坑检查</summary>

- `cute_layout_offset` 需校验 `len(coord) == len(shape) == len(stride)` 且 `0 <= c < s`，越界抛出 `ValueError`。
- `quantize_mxfp4` 与 `quantize_nvfp4` 遇到全零块时必须保证零输出且无 `NaN/Inf`（注意 `log2(0)` 会出 `-inf`，需先 `.clamp_min(1e-12)` 再配合 `torch.where(amax > 0, ..., 0.0)`）。
- `fused_linear_cross_entropy_chunked` 中计算 `peak_logits_elements` 应为 `min(chunk_size, N) * V`（而非固定 `chunk_size * V`），以正确处理 `N < chunk_size` 的边界情况。

</details>

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): CuTe Layout/Swizzle, MXFP4/NVFP4 Microscaling & Fused Linear Cross-Entropy.

运行验证：
  python scripts/run-labs.py --node blackwell-cute-fp4 --mode exercise
核对参考答案：
  python scripts/run-labs.py --node blackwell-cute-fp4 --mode solution
"""

from __future__ import annotations

import torch

# Exact FP4 E2M1 positive magnitude levels (sign bit stored in bit 3: 0x08)
E2M1_POS_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def cute_layout_offset(
    coord: tuple[int, ...],
    shape: tuple[int, ...],
    stride: tuple[int, ...],
) -> int:
    """Evaluate CuTe Layout(shape, stride) at multi-dimensional logical coordinate `coord`.

    Validate `len(coord) == len(shape) == len(stride)` and `0 <= c < s` for every dimension
    (raise `ValueError` otherwise). Return `sum(c * d for c, d in zip(coord, stride))`.
    """
    # TODO(Kata): 实现 CuTe Layout (Shape, Stride) 坐标边界检查与物理偏移内积计算
    raise NotImplementedError("TODO(Kata): implement cute_layout_offset")


def cute_swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    """Apply CuTe involutive bit-XOR swizzle `Swizzle<B, M, S>(offset)`.

    Formula: `offset ^ ((offset >> s_shift) & (((1 << b_bits) - 1) << m_base))`.
    Raise `ValueError` if `s_shift < b_bits` (overlapping source/target bits breaks bijectivity).
    """
    # TODO(Kata): 实现 CuTe Swizzle<B, M, S> 自逆位异或重映射并校验 S >= B
    raise NotImplementedError("TODO(Kata): implement cute_swizzle")


def count_bank_conflicts(
    byte_offsets: list[int],
    *,
    num_banks: int = 32,
    bank_width_bytes: int = 4,
) -> int:
    """Count maximum Shared Memory bank conflict degree for a warp's simultaneous byte accesses.

    - Each access maps to word address `w = off // bank_width_bytes` and `bank = w % num_banks`.
    - Multiple accesses to the *same* word address in a bank are served via hardware broadcast (1 txn).
    - Distinct word addresses mapping to the same bank serialize into k-way bank conflicts.
    - Return max distinct word addresses hitting any single bank (1 = conflict-free; 0 if empty).
    """
    # TODO(Kata): 模拟 CUDA 32-Bank Shared Memory 冲突度统计（正确处理同字广播）
    raise NotImplementedError("TODO(Kata): implement count_bank_conflicts")


def quantize_mxfp4(x: torch.Tensor, *, block_size: int = 32) -> dict:
    """OCP MXFP4 microscaling quantization: 32 elements share 1 power-of-2 E8M0 scale + E2M1 4-bit codes.

    - Last dim of `x` must be divisible by `block_size` (default 32).
    - Per block: `amax = max(|block|)`; if `amax == 0`, `scale = 0.0`,
      else `scale = 2.0 ** ceil(log2(amax / 6.0))` (exact power-of-2 E8M0 scale).
    - Normalize `y = block / scale` (0 where scale == 0), snap to nearest E2M1 level in
      `E2M1_POS_LEVELS` with sign bit in bit 3 (`code = (sign_bit << 3) | mag_idx`, uint8 in [0, 15]).
    - Return dict: `{"codes": uint8, "scales": float32, "orig_shape": tuple, "block_size": int, "bpw": float}`
      where `bpw = 4.0 + 8.0 / block_size` (4.25 for block_size=32).
    """
    # TODO(Kata): 实现 OCP MXFP4（每 32 元素共享 E8M0 2-幂尺度 + E2M1 码字编码）
    raise NotImplementedError("TODO(Kata): implement quantize_mxfp4")


def dequantize_mxfp4(q_pack: dict) -> torch.Tensor:
    """Dequantize OCP MXFP4 payload back to float32 tensor of `orig_shape`."""
    # TODO(Kata): 解码 E2M1 码字并乘回 E8M0 块尺度还原 MXFP4 张量
    raise NotImplementedError("TODO(Kata): implement dequantize_mxfp4")


def quantize_nvfp4(x: torch.Tensor, *, block_size: int = 16) -> dict:
    """Blackwell NVFP4 two-level microscaling: global FP32 scale + per-16 FP8 E4M3 local scale + E2M1.

    - Last dim of `x` must be divisible by `block_size` (default 16).
    - `global_scale = max(|x|) / (6.0 * 448.0)` (if tensor is all zeros, `global_scale = 1.0`).
    - Per block: `raw_local = (block_amax / 6.0) / global_scale`; quantize positive `raw_local`
      to FP8 E4M3 precision (clamp to [2^-9, 448.0], round 3-bit mantissa via `frexp`: `round(m * 16) / 16`;
      0.0 for all-zero blocks).
    - Effective block scale `eff_scale = global_scale * local_scales`.
    - Snap `block / eff_scale` to nearest E2M1 4-bit code (`uint8` in [0, 15]).
    - Return dict:
      `{"codes": uint8, "local_scales": float32, "global_scale": float, "orig_shape": tuple, "block_size": int, "bpw": float}`
      where `bpw = 4.0 + 8.0 / block_size` (4.5 for block_size=16).
    """
    # TODO(Kata): 实现 Blackwell NVFP4 两级微缩放（全局 FP32 + 每 16 元素 E4M3 精细尺度 + E2M1）
    raise NotImplementedError("TODO(Kata): implement quantize_nvfp4")


def dequantize_nvfp4(q_pack: dict) -> torch.Tensor:
    """Dequantize Blackwell NVFP4 payload back to float32 tensor of `orig_shape`."""
    # TODO(Kata): 解码 NVFP4 E2M1 码字并乘回 global_scale * local_scales 还原张量
    raise NotImplementedError("TODO(Kata): implement dequantize_nvfp4")


def fused_linear_cross_entropy_chunked(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 32,
    ignore_index: int = -100,
) -> dict:
    """Liger-Kernel style chunked Fused Linear Cross-Entropy without materializing full `[N, V]` logits.

    - `hidden`: `[N, D]`, `weight`: `[V, D]`, `targets`: `[N]` (long).
    - Iterate over token chunks `[s:e]` of size `chunk_size`:
        1. Compute local `logits_c = hidden[s:e] @ weight.T` (only `[c, V]` live in memory!).
        2. Compute numerically stable chunk NLL loss (ignoring `ignore_index`) and exact
           `d_logits_c = (softmax(logits_c) - one_hot(targets_c)) / n_valid` (0 on ignored rows).
        3. Immediately compute `grad_hidden[s:e] = d_logits_c @ weight` and accumulate
           `grad_weight += d_logits_c.T @ hidden[s:e]`.
    - Return dict with:
        "loss" (float), "grad_hidden" (`[N, D]` tensor), "grad_weight" (`[V, D]` tensor),
        "peak_logits_elements" (`min(chunk_size, N) * V`),
        "naive_logits_elements" (`N * V`),
        "memory_reduction_ratio" (`naive_logits_elements / peak_logits_elements`).
    """
    # TODO(Kata): 实现分块流式 Fused Linear Cross-Entropy（零全量 logits 落盘，精确返回 loss 与 dH/dW）
    raise NotImplementedError("TODO(Kata): implement fused_linear_cross_entropy_chunked")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

cute_layout_offset = mod.cute_layout_offset
cute_swizzle = mod.cute_swizzle
count_bank_conflicts = mod.count_bank_conflicts
quantize_mxfp4 = mod.quantize_mxfp4
dequantize_mxfp4 = mod.dequantize_mxfp4
quantize_nvfp4 = mod.quantize_nvfp4
dequantize_nvfp4 = mod.dequantize_nvfp4
fused_linear_cross_entropy_chunked = mod.fused_linear_cross_entropy_chunked


class TestBlackwellCuteFP4(unittest.TestCase):
    def test_cute_layout_mapping_and_bounds_validation(self):
        # Row-major 4x8: stride=(8, 1); Col-major 4x8: stride=(1, 4)
        self.assertEqual(cute_layout_offset((2, 5), (4, 8), (8, 1)), 21)
        self.assertEqual(cute_layout_offset((2, 5), (4, 8), (1, 4)), 22)
        # Nested 2x2 tiled layout flattened as 4D: (tile_r, in_r, tile_c, in_c)
        self.assertEqual(cute_layout_offset((1, 2, 1, 3), (2, 4, 2, 4), (32, 4, 16, 1)), 59)
        with self.assertRaises(ValueError):
            cute_layout_offset((4, 0), (4, 8), (8, 1))

    def test_cute_swizzle_involution_and_zero_bank_conflict(self):
        # 8x32 FP32 matrix (row stride = 128 bytes = 32 banks * 4 bytes/bank)
        # Swizzle<3, 4, 3> XORs bits [7..9] (row mod 8) into bits [4..6] (16-byte chunk in row)
        raw_col0 = [r * 128 + 0 for r in range(8)]
        swz_col0 = [cute_swizzle(off, 3, 4, 3) for off in raw_col0]

        # Must be strictly self-inverse (involutive)
        for off, swz in zip(raw_col0, swz_col0):
            self.assertEqual(cute_swizzle(swz, 3, 4, 3), off)

        # Raw column access hits 8-way bank conflict; swizzled access is strictly conflict-free (1-way)!
        self.assertEqual(count_bank_conflicts(raw_col0, num_banks=32, bank_width_bytes=4), 8)
        self.assertEqual(count_bank_conflicts(swz_col0, num_banks=32, bank_width_bytes=4), 1)

        # Same-word broadcast must be 1-way (no conflict)
        self.assertEqual(count_bank_conflicts([16] * 32, num_banks=32, bank_width_bytes=4), 1)

        with self.assertRaises(ValueError):
            cute_swizzle(128, b_bits=4, m_base=2, s_shift=2)  # S < B illegal

    def test_mxfp4_and_nvfp4_microscaling_accuracy_and_bpw(self):
        torch.manual_seed(42)
        w = torch.randn(8, 256) * 0.5
        w[:, ::32] *= 4.0  # Inject sparse local outliers
        w[7, :] = 0.0      # Zero-row safety check

        mx_pack = quantize_mxfp4(w, block_size=32)
        nv_pack = quantize_nvfp4(w, block_size=16)

        self.assertAlmostEqual(mx_pack["bpw"], 4.25, places=6)
        self.assertAlmostEqual(nv_pack["bpw"], 4.50, places=6)
        self.assertLessEqual(int(mx_pack["codes"].max().item()), 15)
        self.assertLessEqual(int(nv_pack["codes"].max().item()), 15)

        # Verify MXFP4 positive scales are exact powers of 2
        pos_mx = mx_pack["scales"][mx_pack["scales"] > 0]
        log2_mx = torch.log2(pos_mx)
        self.assertTrue(torch.allclose(log2_mx, torch.round(log2_mx), atol=1e-5))

        w_mx = dequantize_mxfp4(mx_pack)
        w_nv = dequantize_nvfp4(nv_pack)
        self.assertFalse(torch.isnan(w_mx).any().item())
        self.assertFalse(torch.isnan(w_nv).any().item())
        self.assertEqual(float(w_mx[7].abs().max().item()), 0.0)
        self.assertEqual(float(w_nv[7].abs().max().item()), 0.0)

        mse_mx = (w[:7] - w_mx[:7]).pow(2).mean().item()
        mse_nv = (w[:7] - w_nv[:7]).pow(2).mean().item()
        # NVFP4 (16-elem + E4M3 mantissa) decisively outperforms MXFP4 (32-elem + power-of-2 E8M0)
        self.assertLess(mse_nv, mse_mx * 0.65)
        self.assertLess(mse_nv, 0.025)

    def test_fused_linear_cross_entropy_exact_gradients_and_memory_savings(self):
        torch.manual_seed(7)
        N, D, V = 130, 32, 257  # Non-divisible chunk boundary test
        h = torch.randn(N, D, requires_grad=True)
        w = torch.randn(V, D, requires_grad=True)
        targets = torch.randint(0, V, (N,))
        targets[::11] = -100  # Ignored padding targets

        # Naive PyTorch reference (materializes full [N, V] logits)
        loss_ref = F.cross_entropy(h @ w.T, targets, ignore_index=-100)
        loss_ref.backward()

        # Chunked Fused Linear Cross-Entropy (chunk_size=16 => >8x peak logits reduction)
        res = fused_linear_cross_entropy_chunked(h, w, targets, chunk_size=16, ignore_index=-100)
        self.assertAlmostEqual(res["loss"], loss_ref.item(), places=5)
        self.assertTrue(torch.allclose(res["grad_hidden"], h.grad, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(res["grad_weight"], w.grad, atol=1e-5, rtol=1e-4))
        self.assertEqual(res["peak_logits_elements"], 16 * V)
        self.assertEqual(res["naive_logits_elements"], N * V)
        self.assertGreater(res["memory_reduction_ratio"], 8.0)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Unswizzled SMEM Bank Conflicts & Materialized Large-Vocab Logits OOM."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import (
    count_bank_conflicts,
    cute_swizzle,
    dequantize_mxfp4,
    dequantize_nvfp4,
    fused_linear_cross_entropy_chunked,
    quantize_mxfp4,
    quantize_nvfp4,
)


def drill_1_unswizzled_smem_column_read_causes_8way_bank_conflict() -> None:
    """Fault 1: Reading an unswizzled 128B-stride SMEM tile by column serializes into an 8-way bank conflict."""
    print("=== Drill 1: 未加 CuTe Swizzle 的 Shared Memory 按列访存触发 8-way Bank 冲突 ===")
    # 8 rows x 32 float32 elements (row stride = 128 bytes = exact multiple of 32 banks * 4B)
    raw_offsets = [r * 128 + 0 for r in range(8)]
    swz_offsets = [cute_swizzle(off, b_bits=3, m_base=4, s_shift=3) for off in raw_offsets]

    bad_way = count_bank_conflicts(raw_offsets, num_banks=32, bank_width_bytes=4)
    good_way = count_bank_conflicts(swz_offsets, num_banks=32, bank_width_bytes=4)
    print(f"  [无 Swizzle] 列访问 Bank 冲突度 = {bad_way}-way (SMEM 有效带宽直跌至 1/{bad_way}!)")
    print(f"  [加 Swizzle] 列访问 Bank 冲突度 = {good_way}-way (全并发零冲突，且 0 额外填充字节!)")
    assert bad_way == 8 and good_way == 1
    print("  [根治] 用 CuTe Swizzle<B, M, S> 取代手工列填充（Padding），零显存膨胀同时满速对接 TMA/MMA。\n")


def drill_2_per_tensor_fp4_collapse_and_large_vocab_logits_explosion() -> None:
    """Fault 2: Naive per-tensor FP4 collapses under outliers + materializing [N, V] logits blows up VRAM."""
    print("=== Drill 2: 朴素 Per-Tensor FP4 精度崩塌 vs NVFP4 微缩放 + 大词表 Fused Linear CE 省显存 ===")
    torch.manual_seed(0)
    w = torch.randn(4, 256) * 0.3
    w[0, 0] = 12.0  # Single outlier ruins naive per-tensor FP4!

    # Naive per-tensor FP4: 1 global scale forces 99.9% weights to quantize to 0.0
    g_s = float(w.abs().max().item()) / 6.0
    levels = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    q_naive = levels[((w / g_s).unsqueeze(-1) - levels).abs().argmin(dim=-1)] * g_s
    mse_naive = (w - q_naive).pow(2).mean().item()

    mse_mx = (w - dequantize_mxfp4(quantize_mxfp4(w))).pow(2).mean().item()
    mse_nv = (w - dequantize_nvfp4(quantize_nvfp4(w))).pow(2).mean().item()
    print(f"  [FP4 量化 MSE] Per-Tensor={mse_naive:.5f} -> MXFP4={mse_mx:.5f} -> NVFP4={mse_nv:.5f} (精度提升 {mse_naive/mse_nv:.1f}x!)")
    assert mse_nv < mse_mx < mse_naive * 0.5

    # Large-vocab logits peak check (scaled-down CPU verification of 16x peak reduction)
    h = torch.randn(256, 16)
    lm_w = torch.randn(512, 16)
    tgt = torch.randint(0, 512, (256,))
    res = fused_linear_cross_entropy_chunked(h, lm_w, tgt, chunk_size=16)
    print(f"  [Fused Linear CE] 峰值 Logits 元素从 {res['naive_logits_elements']} 降至 {res['peak_logits_elements']} (缩减 {res['memory_reduction_ratio']:.1f}x!)")
    assert res["memory_reduction_ratio"] == 16.0
    print("  [根治] Blackwell 侧启用 NVFP4 16-元素微缩放，输出头侧必开 Liger-Kernel Fused Linear CE 消灭显存尖峰。\n")


if __name__ == "__main__":
    drill_1_unswizzled_smem_column_read_causes_8way_bank_conflict()
    drill_2_per_tensor_fp4_collapse_and_large_vocab_logits_explosion()
    print("All Blackwell, CuTe & FP4 fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): CuTe Layout/Swizzle, MXFP4/NVFP4 Microscaling & Fused Linear Cross-Entropy."""

from __future__ import annotations

import torch

E2M1_POS_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_TABLE = torch.tensor(E2M1_POS_LEVELS, dtype=torch.float32)


def cute_layout_offset(
    coord: tuple[int, ...],
    shape: tuple[int, ...],
    stride: tuple[int, ...],
) -> int:
    if not (len(coord) == len(shape) == len(stride)):
        raise ValueError("coord, shape, and stride must have identical rank")
    offset = 0
    for c, s, d in zip(coord, shape, stride):
        if c < 0 or c >= s:
            raise ValueError(f"Coordinate {c} out of bounds for shape dimension {s}")
        offset += int(c) * int(d)
    return offset


def cute_swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    if b_bits < 0 or m_base < 0 or s_shift < b_bits:
        raise ValueError(f"Invalid Swizzle<{b_bits}, {m_base}, {s_shift}>: require S >= B >= 0, M >= 0")
    mask = ((1 << b_bits) - 1) << m_base
    return offset ^ ((offset >> s_shift) & mask)


def count_bank_conflicts(
    byte_offsets: list[int],
    *,
    num_banks: int = 32,
    bank_width_bytes: int = 4,
) -> int:
    if not byte_offsets:
        return 0
    bank_words: dict[int, set[int]] = {}
    for off in byte_offsets:
        word = off // bank_width_bytes
        bank = word % num_banks
        bank_words.setdefault(bank, set()).add(word)
    return max(len(words) for words in bank_words.values())


def _encode_e2m1(y: torch.Tensor) -> torch.Tensor:
    table = _E2M1_TABLE.to(device=y.device, dtype=y.dtype)
    sign_bit = (y < 0).to(torch.uint8)
    mag_idx = (y.abs().unsqueeze(-1) - table).abs().argmin(dim=-1).to(torch.uint8)
    # Canonicalize -0.0 to +0.0 code (0)
    sign_bit = torch.where(mag_idx == 0, torch.zeros_like(sign_bit), sign_bit)
    return (sign_bit << 3) | mag_idx


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    table = _E2M1_TABLE.to(device=codes.device)
    mag_idx = (codes & 0x07).long()
    sign = torch.where(((codes >> 3) & 0x01) == 1, -1.0, 1.0)
    return sign * table[mag_idx]


def quantize_mxfp4(x: torch.Tensor, *, block_size: int = 32) -> dict:
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by block_size={block_size}")
    xf = x.float()
    orig_shape = tuple(xf.shape)
    blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // block_size, block_size)
    amax = blocks.abs().amax(dim=-1)
    scales = torch.where(
        amax > 0,
        torch.pow(2.0, torch.ceil(torch.log2(amax.clamp_min(1e-12) / 6.0))),
        torch.zeros_like(amax),
    )
    safe_s = scales.unsqueeze(-1).clamp_min(1e-12)
    normed = torch.where(scales.unsqueeze(-1) > 0, blocks / safe_s, torch.zeros_like(blocks))
    codes = _encode_e2m1(normed)
    return {
        "codes": codes,
        "scales": scales,
        "orig_shape": orig_shape,
        "block_size": block_size,
        "bpw": 4.0 + 8.0 / float(block_size),
    }


def dequantize_mxfp4(q_pack: dict) -> torch.Tensor:
    vals = _decode_e2m1(q_pack["codes"]) * q_pack["scales"].float().unsqueeze(-1)
    return vals.reshape(q_pack["orig_shape"])


def _quantize_positive_e4m3(val: torch.Tensor) -> torch.Tensor:
    clamped = val.clamp(min=2.0**-9, max=448.0)
    mantissa, exp = torch.frexp(clamped)
    # 3 explicit mantissa bits => 16 steps in [0.5, 1.0) -> step = 1/16
    q_mantissa = torch.round(mantissa * 16.0) / 16.0
    q_val = torch.ldexp(q_mantissa, exp).clamp(max=448.0)
    return torch.where(val > 0, q_val, torch.zeros_like(val))


def quantize_nvfp4(x: torch.Tensor, *, block_size: int = 16) -> dict:
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by block_size={block_size}")
    xf = x.float()
    orig_shape = tuple(xf.shape)
    global_amax = float(xf.abs().max().item())
    global_scale = (global_amax / (6.0 * 448.0)) if global_amax > 0.0 else 1.0

    blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // block_size, block_size)
    amax = blocks.abs().amax(dim=-1)
    raw_local = (amax / 6.0) / max(global_scale, 1e-12)
    local_scales = _quantize_positive_e4m3(raw_local)
    eff_scales = (global_scale * local_scales).unsqueeze(-1)
    normed = torch.where(eff_scales > 0, blocks / eff_scales.clamp_min(1e-12), torch.zeros_like(blocks))
    codes = _encode_e2m1(normed)
    return {
        "codes": codes,
        "local_scales": local_scales,
        "global_scale": global_scale,
        "orig_shape": orig_shape,
        "block_size": block_size,
        "bpw": 4.0 + 8.0 / float(block_size),
    }


def dequantize_nvfp4(q_pack: dict) -> torch.Tensor:
    eff_scales = (float(q_pack["global_scale"]) * q_pack["local_scales"].float()).unsqueeze(-1)
    vals = _decode_e2m1(q_pack["codes"]) * eff_scales
    return vals.reshape(q_pack["orig_shape"])


def fused_linear_cross_entropy_chunked(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 32,
    ignore_index: int = -100,
) -> dict:
    h = hidden.detach().float()
    w = weight.detach().float()
    t = targets.detach().long()
    n_tokens, d_model = h.shape
    vocab_size = w.shape[0]

    valid_all = t != ignore_index
    n_valid = int(valid_all.sum().item())
    if n_valid == 0:
        raise ValueError("targets must contain at least one non-ignored label")

    grad_hidden = torch.zeros_like(h)
    grad_weight = torch.zeros_like(w)
    total_nll = 0.0

    for s in range(0, n_tokens, chunk_size):
        e = min(s + chunk_size, n_tokens)
        h_c = h[s:e]
        t_c = t[s:e]
        valid_c = t_c != ignore_index

        logits_c = h_c @ w.T  # Only [chunk, V] materialized!
        lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
        log_probs_c = logits_c - lse_c
        probs_c = log_probs_c.exp()

        if valid_c.any():
            v_idx = torch.nonzero(valid_c, as_tuple=True)[0]
            v_tgt = t_c[v_idx]
            total_nll += float((-log_probs_c[v_idx, v_tgt]).sum().item())

            d_logits_c = probs_c
            d_logits_c[v_idx, v_tgt] -= 1.0
            d_logits_c[~valid_c] = 0.0
            d_logits_c /= float(n_valid)

            grad_hidden[s:e] = d_logits_c @ w
            grad_weight += d_logits_c.T @ h_c

    peak_elems = min(chunk_size, n_tokens) * vocab_size
    naive_elems = n_tokens * vocab_size
    return {
        "loss": total_nll / float(n_valid),
        "grad_hidden": grad_hidden,
        "grad_weight": grad_weight,
        "peak_logits_elements": peak_elems,
        "naive_logits_elements": naive_elems,
        "memory_reduction_ratio": naive_elems / float(peak_elems),
    }
```

</details>
