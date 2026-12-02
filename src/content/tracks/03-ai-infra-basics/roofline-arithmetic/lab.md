---
noteTitle: 动手实验代码
order: 1
---

# Roofline 与推理算术 · 动手实验代码

## Lab Kata · Roofline 算术强度计算与批大小拐点实测 (`roofline-arithmetic`)

- **硬件适配**：
  - Tier 0 (CPU)：纯 Python/PyTorch 跑通全部 Roofline 算术强度、硬件拐点与经验折扣单测；`benchmark.py` 自动回退至 CPU 维度。
  - Tier 1/2 (NVIDIA GPU)：运行 `benchmark.py` 扫描 `M = 1..1024`，亲眼观察 Memory-bound 斜坡段吞吐随 `M` 线性爬升直至撞上算力屋顶。

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node roofline-arithmetic --mode exercise`（确认全部 `# TODO(Kata)` 呈 `TODO` 红灯）
2. **动手补全**：打开 `exercise.py`，独立实现 `HardwareSpec` 有效算力/带宽/拐点、`gemm_arithmetic_intensity` 与 `predict_roofline`
3. **跑绿灯**：再次执行 `python scripts/run-labs.py --node roofline-arithmetic` 直到 100% PASS
4. **故障注入演练**：`python scripts/run-labs.py --node roofline-arithmetic --mode bugs`（复现稀疏标称误诊与 Decode 治错病）
5. **参考答案 / 基准测试**：
   - `python scripts/run-labs.py --node roofline-arithmetic --mode solution`
   - `python 03-ai-infra-basics/roofline-arithmetic/labs/benchmark.py`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): Roofline Arithmetic Intensity, Ridge Point & Bottleneck Classifier.

运行验证：
  python scripts/run-labs.py --node roofline-arithmetic --mode exercise
核对参考答案：
  python scripts/run-labs.py --node roofline-arithmetic --mode solution
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops: float
    hbm_bw_tb_s: float
    compute_eff: float = 1.0
    bw_eff: float = 1.0

    @property
    def effective_peak_tflops(self) -> float:
        """Return empirical compute ceiling = peak_tflops * compute_eff."""
        # TODO(Kata): 乘以实测算力达成率 compute_eff 返回有效算力屋顶（TFLOPS）
        raise NotImplementedError("TODO(Kata): implement HardwareSpec.effective_peak_tflops")

    @property
    def effective_bw_tb_s(self) -> float:
        """Return empirical HBM bandwidth = hbm_bw_tb_s * bw_eff."""
        # TODO(Kata): 乘以实测带宽达成率 bw_eff 返回有效显存带宽（TB/s）
        raise NotImplementedError("TODO(Kata): implement HardwareSpec.effective_bw_tb_s")

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity crossover (FLOPs/Byte) = effective_peak_tflops / effective_bw_tb_s."""
        # TODO(Kata): 用有效算力屋顶除以有效显存带宽，得到硬件拐点 AI* (FLOPs/Byte)
        raise NotImplementedError("TODO(Kata): implement HardwareSpec.ridge_point")


def gemm_arithmetic_intensity(m: int, n: int, k: int, elem_bytes: float = 2.0) -> float:
    """Compute AI = 2*M*N*K / ((M*K + K*N + M*N) * elem_bytes).

    Args:
        m: Batch / sequence token dimension M.
        n: Output feature dimension N.
        k: Reduction dimension K.
        elem_bytes: Bytes per element (2.0 for BF16/FP16, 4.0 for FP32, 1.0 for FP8).
    """
    # TODO(Kata): 计算理论最小片外访存字节数 (MK + KN + MN) * elem_bytes 与 2*M*N*K 浮点运算量之比
    raise NotImplementedError("TODO(Kata): implement gemm_arithmetic_intensity")


def predict_roofline(hw: HardwareSpec, ai_flops_per_byte: float) -> dict:
    """First-order Roofline upper bound (ideal or empirical).

    Returns a dict with keys:
      - "ridge_point": float, hw.ridge_point
      - "attainable_tflops": float, min(hw.effective_peak_tflops, hw.effective_bw_tb_s * ai_flops_per_byte)
      - "regime": "memory-bound" if ai < 0.9 * ridge,
                  "compute-bound" if ai > 1.1 * ridge,
                  else "balanced"
    """
    # TODO(Kata): 计算斜坡可达性能与屋顶取 min，并按 [0.9*ridge, 1.1*ridge] 边界判定瓶颈区间
    raise NotImplementedError("TODO(Kata): implement predict_roofline")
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

HardwareSpec = mod.HardwareSpec
gemm_arithmetic_intensity = mod.gemm_arithmetic_intensity
predict_roofline = mod.predict_roofline


class TestRooflineArithmetic(unittest.TestCase):
    def test_h100_ridge_point_and_gemm_regimes(self):
        h100 = HardwareSpec("H100 SXM BF16", peak_tflops=989.0, hbm_bw_tb_s=3.35)
        self.assertAlmostEqual(h100.ridge_point, 989.0 / 3.35, places=3)

        # Decode B=1 MatVec: M=1, K=4096, N=4096, BF16 => AI ~= 1.0 FLOPs/Byte -> memory-bound
        ai_decode = gemm_arithmetic_intensity(1, 4096, 4096, elem_bytes=2.0)
        self.assertAlmostEqual(ai_decode, 1.0, delta=0.01)
        pred_dec = predict_roofline(h100, ai_decode)
        self.assertEqual(pred_dec["regime"], "memory-bound")
        self.assertAlmostEqual(pred_dec["attainable_tflops"], 3.35 * ai_decode, places=2)

        # Large Prefill GEMM: M=4096, N=4096, K=4096, BF16 => AI = 1365.3 -> compute-bound
        ai_prefill = gemm_arithmetic_intensity(4096, 4096, 4096, elem_bytes=2.0)
        self.assertGreater(ai_prefill, h100.ridge_point)
        pred_pre = predict_roofline(h100, ai_prefill)
        self.assertEqual(pred_pre["regime"], "compute-bound")
        self.assertAlmostEqual(pred_pre["attainable_tflops"], 989.0, places=2)

    def test_empirical_discount_scales_roof_and_ridge(self):
        ideal = HardwareSpec("A100", 312.0, 2.04)
        emp = HardwareSpec("A100-emp", 312.0, 2.04, compute_eff=0.80, bw_eff=0.85)
        self.assertAlmostEqual(emp.effective_peak_tflops, 312.0 * 0.80, places=3)
        self.assertAlmostEqual(emp.effective_bw_tb_s, 2.04 * 0.85, places=4)
        self.assertLess(emp.effective_peak_tflops, ideal.effective_peak_tflops)
        self.assertLess(emp.ridge_point, ideal.ridge_point)

    def test_balanced_band_and_quantization_boost(self):
        h100 = HardwareSpec("H100", 989.0, 3.35)
        pred_bal = predict_roofline(h100, h100.ridge_point)
        self.assertEqual(pred_bal["regime"], "balanced")
        self.assertAlmostEqual(pred_bal["attainable_tflops"], 989.0, places=3)

        ai_bf16 = gemm_arithmetic_intensity(16, 4096, 4096, elem_bytes=2.0)
        ai_int4 = gemm_arithmetic_intensity(16, 4096, 4096, elem_bytes=0.5)
        self.assertAlmostEqual(ai_int4 / ai_bf16, 4.0, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: Roofline Modeling Pitfalls in Production."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import HardwareSpec, gemm_arithmetic_intensity, predict_roofline


def drill_1_sparse_marketing_spec_misdiagnosis() -> None:
    """Fault 1: Using 2:4 sparse / FP16-accum marketing TFLOPS distorts Ridge Point by 2x."""
    print("=== Drill 1: 误用 2:4 稀疏/宣传算力导致 Roofline 拐点误判 2x ===")
    # RTX 4090 BF16 FP32-accum real dense peak = 165.2 TFLOPS; marketing sheet quotes 330.3 (or 660 sparse)
    real_4090 = HardwareSpec("RTX 4090 Dense (FP32-accum)", peak_tflops=165.2, hbm_bw_tb_s=1.008)
    buggy_4090 = HardwareSpec("RTX 4090 Marketing Sheet", peak_tflops=660.6, hbm_bw_tb_s=1.008)

    # Batch=200 GEMM (M=200, N=4096, K=4096, BF16): AI ~= 190.7 FLOPs/Byte
    ai = gemm_arithmetic_intensity(200, 4096, 4096, elem_bytes=2.0)
    real_pred = predict_roofline(real_4090, ai)
    buggy_pred = predict_roofline(buggy_4090, ai)

    print(f"  GEMM M=200 AI = {ai:.1f} FLOPs/Byte")
    print(f"  [真实稠密规格] Ridge={real_pred['ridge_point']:.1f} -> regime={real_pred['regime']} (已撞上算力顶!)")
    print(f"  [误用稀疏标称] Ridge={buggy_pred['ridge_point']:.1f} -> regime={buggy_pred['regime']} (误诊为访存受限!)")
    assert real_pred["regime"] == "compute-bound"
    assert buggy_pred["regime"] == "memory-bound"
    print("  [根治] 永远用 Dense 实测累加精度（及 compute_eff/bw_eff 经验折扣）构建 Roofline 屋顶。\n")


def drill_2_wrong_treatment_for_decode_matvec() -> None:
    """Fault 2: Buying 3x compute GPU (FP8 TC) barely speeds up B=1 Decode if HBM BW is unchanged."""
    print("=== Drill 2: 对 Memory-bound Decode 盲目升级算力（治错病）===")
    h100_bf16 = HardwareSpec("H100 BF16", peak_tflops=989.0, hbm_bw_tb_s=3.35)
    h100_fp8_weights_bf16_read = HardwareSpec("H100 FP8 Compute (still BF16 read)", peak_tflops=1979.0, hbm_bw_tb_s=3.35)

    # B=1 Decode MatVec still reading BF16 weights (elem_bytes=2)
    ai_bf16 = gemm_arithmetic_intensity(1, 4096, 4096, elem_bytes=2.0)
    p_bf16 = predict_roofline(h100_bf16, ai_bf16)
    p_fp8_wrong = predict_roofline(h100_fp8_weights_bf16_read, ai_bf16)

    # Correct treatment: shrink weight bytes to INT4 (0.5B) -> AI jumps 4x
    ai_int4 = gemm_arithmetic_intensity(1, 4096, 4096, elem_bytes=0.5)
    p_int4 = predict_roofline(h100_bf16, ai_int4)

    print(f"  B=1 BF16 Decode (仅加倍算力): {p_bf16['attainable_tflops']:.2f} -> {p_fp8_wrong['attainable_tflops']:.2f} TFLOPS (加速 1.00x!)")
    print(f"  B=1 INT4 量化 (压减搬运字节): {p_bf16['attainable_tflops']:.2f} -> {p_int4['attainable_tflops']:.2f} TFLOPS (加速 {p_int4['attainable_tflops']/p_bf16['attainable_tflops']:.2f}x!)")
    assert abs(p_fp8_wrong["attainable_tflops"] - p_bf16["attainable_tflops"]) < 1e-9
    assert p_int4["attainable_tflops"] > 3.9 * p_bf16["attainable_tflops"]
    print("  [根治] 在斜坡左侧（AI < AI*），只有减小 Bytes（量化/融合）或增大 Batch 才能提速。\n")


if __name__ == "__main__":
    drill_1_sparse_marketing_spec_misdiagnosis()
    drill_2_wrong_treatment_for_decode_matvec()
    print("All Roofline fault drills completed cleanly.")
```

## `benchmark.py`

```python
"""Benchmark: Sweep GEMM batch size M on GPU (or CPU fallback) to observe Roofline slope -> ceiling."""

from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "solution")
gemm_arithmetic_intensity = importlib.import_module(TARGET).gemm_arithmetic_intensity


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    elem_bytes = 2.0 if dtype == torch.bfloat16 else 4.0
    k = n = 2048 if device == "cuda" else 512
    w = torch.randn(k, n, device=device, dtype=dtype)

    print(f"Target: {TARGET} | Device: {device} | dtype: {dtype} | K=N={k}")
    print(f"{'M':>6} | {'AI (F/B)':>10} | {'Latency (ms)':>13} | {'Achieved GFLOPS':>15}")
    print("-" * 54)
    for m in (1, 4, 16, 64, 256, 1024):
        x = torch.randn(m, k, device=device, dtype=dtype)
        for _ in range(5):
            _ = x @ w
        if device == "cuda":
            torch.cuda.synchronize()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = x @ w
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / iters
        gflops = (2.0 * m * n * k) / (ms * 1e6)
        ai = gemm_arithmetic_intensity(m, n, k, elem_bytes=elem_bytes)
        print(f"{m:>6} | {ai:>10.2f} | {ms:>13.4f} | {gflops:>15.1f}")


if __name__ == "__main__":
    main()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): Roofline Arithmetic Intensity, Ridge Point & Bottleneck Classifier."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops: float
    hbm_bw_tb_s: float
    compute_eff: float = 1.0
    bw_eff: float = 1.0

    @property
    def effective_peak_tflops(self) -> float:
        return self.peak_tflops * self.compute_eff

    @property
    def effective_bw_tb_s(self) -> float:
        return self.hbm_bw_tb_s * self.bw_eff

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity crossover (FLOPs/Byte) = TFLOPS / (TB/s)."""
        return self.effective_peak_tflops / self.effective_bw_tb_s


def gemm_arithmetic_intensity(m: int, n: int, k: int, elem_bytes: float = 2.0) -> float:
    """Compute AI = 2*M*N*K / ((M*K + K*N + M*N) * elem_bytes)."""
    flops = 2.0 * m * n * k
    bytes_moved = (m * k + k * n + m * n) * elem_bytes
    return flops / bytes_moved


def predict_roofline(hw: HardwareSpec, ai_flops_per_byte: float) -> dict:
    """First-order Roofline upper bound (ideal or empirical)."""
    mem_tflops = hw.effective_bw_tb_s * ai_flops_per_byte
    attainable = min(hw.effective_peak_tflops, mem_tflops)
    ridge = hw.ridge_point
    if ai_flops_per_byte < ridge * 0.9:
        regime = "memory-bound"
    elif ai_flops_per_byte > ridge * 1.1:
        regime = "compute-bound"
    else:
        regime = "balanced"
    return {
        "ridge_point": ridge,
        "attainable_tflops": attainable,
        "regime": regime,
    }
```

</details>
