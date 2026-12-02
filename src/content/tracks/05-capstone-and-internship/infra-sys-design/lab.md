---
noteTitle: 动手实验代码
order: 1
---

# 定量速算与系统设计 · 动手实验代码

## Lab · AI Infra 定量速算库 (`infra-sys-design`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node infra-sys-design` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，实现 KV 显存并发上限、Roofline 算术强度与临界批大小、Little's Law 并发、ZeRO/TP 通信分析以及集群训练卡数与 `$/1M output tokens` 成本估算器；
  3. 反复运行 `python scripts/run-labs.py --node infra-sys-design` 直到全部精度容差测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node infra-sys-design --mode bugs`，观察用 MHA 误算 GQA 放大 8×、低估 ZeRO-3 通信量与用裸吞吐误估百万 Token 成本三种白板翻车事故；
  5. 参考实现位于 `solution.py`。

## 实验目标
1. 把白板口算固化为经单元测试验证的可复算定量工具库，覆盖推理显存/并发、Roofline、排队论、分布式通信与集群经济性 5 大公式家族。
2. 对 Qwen2.5-7B、Llama-3-70B 与 RTX 4090 / H100 SXM 精确核验数量级与容差边界。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): Back-of-the-Envelope AI Infra Quantitative Calculator Library.

Complete all TODO functions below so `test_correctness.py` passes!
Run:
    python scripts/run-labs.py --node infra-sys-design
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Transformer model dimensions needed for quantitative Infra sizing."""

    name: str
    params_b: float  # Billions of parameters (e.g. 70.6 for Llama-3-70B)
    layers: int
    n_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class GpuSpec:
    """Accelerator hardware specifications."""

    name: str
    hbm_gb: float
    hbm_bw_tbps: float  # Memory bandwidth in TB/s (e.g. 3.35 for H100 SXM)
    peak_tflops: float  # Dense compute peak in TFLOPS (e.g. 989 for H100 BF16)
    usd_per_hour: float = 2.5


def kv_bytes_per_token(model: ModelSpec, kv_dtype_bytes: int = 2) -> int:
    """Exact KV Cache bytes per token across all layers (GQA-aware):

        2 * layers * n_kv_heads * head_dim * kv_dtype_bytes

    Raise `ValueError` if `kv_dtype_bytes <= 0`.
    """
    raise NotImplementedError("TODO: implement kv_bytes_per_token")


def max_kv_concurrency(
    model: ModelSpec,
    gpu: GpuSpec,
    seq_len: int,
    tp: int = 1,
    weight_bytes: float = 2.0,
    kv_dtype_bytes: int = 2,
    hbm_usable_ratio: float = 0.85,
) -> int:
    """Maximum concurrent sequences of length `seq_len` fitting in TP-sharded HBM.

    Formula (matching `infra-sys-design` cheatsheet):
      - `weight_gb_per_gpu = (model.params_b * weight_bytes) / tp`
      - `usable_kv_gb_per_gpu = max(0.0, gpu.hbm_gb * hbm_usable_ratio - weight_gb_per_gpu)`
      - `kv_gb_per_seq = (kv_bytes_per_token(model, kv_dtype_bytes) * seq_len) / (1024 ** 3)`
      - Return `int((usable_kv_gb_per_gpu * tp) // kv_gb_per_seq)`
    Validate `seq_len > 0` and `tp >= 1`.
    """
    raise NotImplementedError("TODO: implement max_kv_concurrency")


def roofline_critical_batch(gpu: GpuSpec, weight_bytes: float = 2.0) -> tuple[float, float]:
    """Compute `(ridge_arithmetic_intensity, critical_batch_size)` for autoregressive Decode.

    Formulas:
      - `ridge_ai = gpu.peak_tflops / gpu.hbm_bw_tbps`  (FLOPs / Byte)
      - `critical_batch = (weight_bytes * ridge_ai) / 2.0`
    Validate `gpu.hbm_bw_tbps > 0` and `weight_bytes > 0`.
    """
    raise NotImplementedError("TODO: implement roofline_critical_batch")


def littles_law_concurrency(arrival_qps: float, mean_latency_s: float) -> float:
    """Compute average in-flight concurrency via Little's Law: `L = arrival_qps * mean_latency_s`.

    Raise `ValueError` if either input is negative.
    """
    raise NotImplementedError("TODO: implement littles_law_concurrency")


def zero_and_tp_comm_analysis(
    params_b: float,
    dp: int,
    tp: int,
    hidden_dim: int,
    seq_len: int,
    batch_size: int,
    dtype_bytes: int = 2,
    zero_stage: int = 3,
) -> dict[str, float]:
    """Quantify ZeRO Ring-AllReduce / AllGather traffic and per-layer TP communication ratio.

    Requirements:
    - Validate `dp >= 1`, `tp >= 1`, and `zero_stage in (1, 2, 3)`.
    - `zero_multiplier = 2.0 if zero_stage in (1, 2) else 3.0`
    - `zero_comm_gb = zero_multiplier * ((dp - 1) / dp) * (params_b * dtype_bytes)`
    - Each Transformer layer runs 2 TP AllReduces (Attention + MLP) on activation tensor
      of `act_bytes = batch_size * seq_len * hidden_dim * dtype_bytes`; each Ring-AllReduce
      transfers `2 * ((tp - 1) / tp) * act_bytes` per GPU:
      `tp_allreduce_per_layer_mb = (2 * 2 * ((tp - 1) / tp) * act_bytes) / (1024 ** 2)`
    - Approximate per-layer dense FLOPs per TP shard:
      `layer_flops_per_gpu = (24.0 * batch_size * seq_len * (hidden_dim ** 2)) / tp`
    - `tp_comm_bytes_per_flop = (tp_allreduce_per_layer_mb * (1024 ** 2)) / layer_flops_per_gpu`
    - Return dict with keys:
      `"zero_comm_gb"`, `"tp_allreduce_per_layer_mb"`, `"tp_comm_bytes_per_flop"`.
    """
    raise NotImplementedError("TODO: implement zero_and_tp_comm_analysis")


def estimate_cluster_and_cost(
    params_b: float,
    train_tokens_t: float,
    target_days: float,
    gpu: GpuSpec,
    mfu: float,
    serving_goodput_tok_s: float,
) -> dict[str, float]:
    """Estimate training cluster GPU count, training dollar cost, and serving $/1M output tokens.

    Formulas:
      - Total training FLOPs: `total_flops = 6.0 * (params_b * 1e9) * (train_tokens_t * 1e12)`
      - Effective FLOPs/GPU/sec: `eff_flops_s = (gpu.peak_tflops * 1e12) * mfu`
      - `required_train_gpus = float(math.ceil(total_flops / (target_days * 86400.0 * eff_flops_s)))`
      - `train_cost_usd = required_train_gpus * target_days * 24.0 * gpu.usd_per_hour`
      - `usd_per_1m_output_tokens = (gpu.usd_per_hour / (3600.0 * serving_goodput_tok_s)) * 1e6`
    Validate all numerical inputs are strictly positive and `0 < mfu <= 1.0`.
    """
    raise NotImplementedError("TODO: implement estimate_cluster_and_cost")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

TARGET = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
ModelSpec = TARGET.ModelSpec
GpuSpec = TARGET.GpuSpec
kv_bytes_per_token = TARGET.kv_bytes_per_token
max_kv_concurrency = TARGET.max_kv_concurrency
roofline_critical_batch = TARGET.roofline_critical_batch
littles_law_concurrency = TARGET.littles_law_concurrency
zero_and_tp_comm_analysis = TARGET.zero_and_tp_comm_analysis
estimate_cluster_and_cost = TARGET.estimate_cluster_and_cost


class TestInfraSysDesignCalculators(unittest.TestCase):
    QWEN_7B = ModelSpec("Qwen2.5-7B", params_b=7.6, layers=28, n_kv_heads=4, head_dim=128)
    LLAMA_70B = ModelSpec("Llama-3-70B", params_b=70.6, layers=80, n_kv_heads=8, head_dim=128)
    RTX_4090 = GpuSpec("RTX 4090", hbm_gb=24.0, hbm_bw_tbps=1.01, peak_tflops=165.0, usd_per_hour=0.60)
    H100_SXM = GpuSpec("H100 SXM", hbm_gb=80.0, hbm_bw_tbps=3.35, peak_tflops=989.0, usd_per_hour=3.00)

    def test_kv_bytes_per_token_and_max_concurrency(self):
        # Qwen2.5-7B FP16: 2 * 28 * 4 * 128 * 2 = 57,344 bytes = 56 KB/tok
        self.assertEqual(kv_bytes_per_token(self.QWEN_7B, kv_dtype_bytes=2), 57_344)
        # Llama-3-70B FP16: 2 * 80 * 8 * 128 * 2 = 327,680 bytes = 320 KB/tok
        self.assertEqual(kv_bytes_per_token(self.LLAMA_70B, kv_dtype_bytes=2), 327_680)

        # 4x H100 TP=4 BF16 Llama-3-70B @ 16K context -> ~26 concurrent sequences
        conc_70b = max_kv_concurrency(self.LLAMA_70B, self.H100_SXM, seq_len=16384, tp=4)
        self.assertEqual(conc_70b, 26)
        # 1x RTX 4090 BF16 Qwen2.5-7B @ 8K context -> usable 5.2 GB / 0.4375 GiB = 11 concurrent sequences
        conc_7b = max_kv_concurrency(self.QWEN_7B, self.RTX_4090, seq_len=8192, tp=1)
        self.assertEqual(conc_7b, 11)

    def test_roofline_ridge_and_critical_batch(self):
        ridge_h100, b_bf16 = roofline_critical_batch(self.H100_SXM, weight_bytes=2.0)
        self.assertAlmostEqual(ridge_h100, 989.0 / 3.35, places=4)
        self.assertAlmostEqual(b_bf16, ridge_h100, places=4)

        _, b_fp8 = roofline_critical_batch(self.H100_SXM, weight_bytes=1.0)
        self.assertAlmostEqual(b_fp8, ridge_h100 / 2.0, places=4)

    def test_littles_law_concurrency(self):
        self.assertAlmostEqual(littles_law_concurrency(12.5, 4.0), 50.0, places=6)
        with self.assertRaises(ValueError):
            littles_law_concurrency(-1.0, 2.0)

    def test_zero_and_tp_communication_ratios(self):
        z2 = zero_and_tp_comm_analysis(70.0, dp=8, tp=8, hidden_dim=8192, seq_len=4096, batch_size=1, zero_stage=2)
        z3 = zero_and_tp_comm_analysis(70.0, dp=8, tp=8, hidden_dim=8192, seq_len=4096, batch_size=1, zero_stage=3)
        # ZeRO-3 transfers 3*Psi vs ZeRO-2's 2*Psi -> exact 1.5x ratio
        self.assertAlmostEqual(z3["zero_comm_gb"] / z2["zero_comm_gb"], 1.5, places=6)
        self.assertAlmostEqual(z2["zero_comm_gb"], 2.0 * (7 / 8) * 140.0, places=5)

        tp1 = zero_and_tp_comm_analysis(70.0, dp=8, tp=1, hidden_dim=8192, seq_len=4096, batch_size=1, zero_stage=2)
        self.assertEqual(tp1["tp_allreduce_per_layer_mb"], 0.0)
        self.assertGreater(z2["tp_comm_bytes_per_flop"], 0.0)
        # TP=8 activation per layer: 4096*8192*2 = 64 MiB -> 4*(7/8)*64 = 224 MiB
        self.assertAlmostEqual(z2["tp_allreduce_per_layer_mb"], 224.0, places=5)

    def test_cluster_gpu_count_and_cost_per_million_tokens(self):
        res = estimate_cluster_and_cost(
            params_b=70.0,
            train_tokens_t=15.0,
            target_days=30.0,
            gpu=self.H100_SXM,
            mfu=0.45,
            serving_goodput_tok_s=500.0,
        )
        # Total FLOPs = 6 * 70e9 * 15e12 = 6.3e24; 30d * 86400 * 989e12 * 0.45 = 1.1535696e21 -> ceil = 5462 GPUs
        self.assertEqual(res["required_train_gpus"], 5462.0)
        self.assertAlmostEqual(res["train_cost_usd"], 5462.0 * 30.0 * 24.0 * 3.00, places=2)
        # $3.00/hr / (3600 * 500 tok/s) * 1e6 = $1.6667 / 1M tokens
        self.assertAlmostEqual(res["usd_per_1m_output_tokens"], (3.00 / 1_800_000.0) * 1e6, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`infra-sys-design`).

Demonstrates 3 classic AI Infra whiteboard estimation blunders against `solution.py`:
  1. Using MHA query heads (64) instead of GQA KV heads (8) overestimates Llama-3-70B KV by 8x!
  2. Treating ZeRO-3 comm as 2*Psi instead of 3*Psi underestimates FSDP Full-Shard traffic by 33%.
  3. Computing $/1M tokens with peak batch throughput instead of SLO Goodput understates real cost.
"""

from __future__ import annotations

from solution import (
    GpuSpec,
    ModelSpec,
    estimate_cluster_and_cost,
    kv_bytes_per_token,
    max_kv_concurrency,
    zero_and_tp_comm_analysis,
)

H100 = GpuSpec("H100 SXM", hbm_gb=80.0, hbm_bw_tbps=3.35, peak_tflops=989.0, usd_per_hour=3.0)


def drill_1_mha_vs_gqa_8x_blunder() -> None:
    llama70_gqa = ModelSpec("Llama-3-70B (GQA)", 70.6, layers=80, n_kv_heads=8, head_dim=128)
    llama70_mha_bug = ModelSpec("Llama-3-70B (MHA bug)", 70.6, layers=80, n_kv_heads=64, head_dim=128)
    kv_good = kv_bytes_per_token(llama70_gqa)
    kv_bad = kv_bytes_per_token(llama70_mha_bug)
    c_good = max_kv_concurrency(llama70_gqa, H100, seq_len=16384, tp=4)
    c_bad = max_kv_concurrency(llama70_mha_bug, H100, seq_len=16384, tp=4)
    assert kv_bad == 8 * kv_good and c_bad == 3 and c_good == 26
    print(
        f"[BUG 1 REPRODUCED] MHA-vs-GQA mistake: KV={kv_bad/1024:.0f}KB/tok (8x wrong!) "
        f"-> predicts max_conc={c_bad} instead of true {c_good}"
    )


def drill_2_zero3_comm_underestimate() -> None:
    z2 = zero_and_tp_comm_analysis(70.0, dp=8, tp=8, hidden_dim=8192, seq_len=4096, batch_size=1, zero_stage=2)
    z3 = zero_and_tp_comm_analysis(70.0, dp=8, tp=8, hidden_dim=8192, seq_len=4096, batch_size=1, zero_stage=3)
    assert z3["zero_comm_gb"] > z2["zero_comm_gb"] * 1.49
    print(
        f"[BUG 2 REPRODUCED] ZeRO-3 comm is {z3['zero_comm_gb']:.1f} GB/step (3*Psi), "
        f"NOT ZeRO-2's {z2['zero_comm_gb']:.1f} GB/step (missing forward AllGather undercounts by 33%!)"
    )


def drill_3_raw_throughput_vs_goodput_cost() -> None:
    # Raw saturated throughput = 2500 tok/s (violating TPOT SLO), true SLO Goodput = 800 tok/s
    fake_cost = estimate_cluster_and_cost(70.0, 1.0, 1.0, H100, 0.45, serving_goodput_tok_s=2500.0)["usd_per_1m_output_tokens"]
    true_cost = estimate_cluster_and_cost(70.0, 1.0, 1.0, H100, 0.45, serving_goodput_tok_s=800.0)["usd_per_1m_output_tokens"]
    assert true_cost > fake_cost * 3.0
    print(
        f"[BUG 3 REPRODUCED] Raw peak throughput claims ${fake_cost:.3f}/1M tok, "
        f"while true SLO Goodput costs ${true_cost:.3f}/1M tok ({true_cost/fake_cost:.2f}x higher!)"
    )


if __name__ == "__main__":
    drill_1_mha_vs_gqa_8x_blunder()
    drill_2_zero3_comm_underestimate()
    drill_3_raw_throughput_vs_goodput_cost()
    print("All 3 Infra System Design estimation drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): Back-of-the-Envelope AI Infra Quantitative Calculator Library."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Transformer model dimensions needed for quantitative Infra sizing."""

    name: str
    params_b: float
    layers: int
    n_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class GpuSpec:
    """Accelerator hardware specifications."""

    name: str
    hbm_gb: float
    hbm_bw_tbps: float
    peak_tflops: float
    usd_per_hour: float = 2.5


def kv_bytes_per_token(model: ModelSpec, kv_dtype_bytes: int = 2) -> int:
    if kv_dtype_bytes <= 0:
        raise ValueError("kv_dtype_bytes must be positive")
    return 2 * model.layers * model.n_kv_heads * model.head_dim * kv_dtype_bytes


def max_kv_concurrency(
    model: ModelSpec,
    gpu: GpuSpec,
    seq_len: int,
    tp: int = 1,
    weight_bytes: float = 2.0,
    kv_dtype_bytes: int = 2,
    hbm_usable_ratio: float = 0.85,
) -> int:
    if seq_len <= 0 or tp < 1:
        raise ValueError("seq_len must be positive and tp >= 1")
    weight_gb_per_gpu = (model.params_b * weight_bytes) / tp
    usable_kv_gb_per_gpu = max(0.0, gpu.hbm_gb * hbm_usable_ratio - weight_gb_per_gpu)
    kv_gb_per_seq = (kv_bytes_per_token(model, kv_dtype_bytes) * seq_len) / (1024**3)
    return int((usable_kv_gb_per_gpu * tp) // kv_gb_per_seq)


def roofline_critical_batch(gpu: GpuSpec, weight_bytes: float = 2.0) -> tuple[float, float]:
    if gpu.hbm_bw_tbps <= 0 or weight_bytes <= 0:
        raise ValueError("hbm_bw_tbps and weight_bytes must be positive")
    ridge_ai = gpu.peak_tflops / gpu.hbm_bw_tbps
    critical_batch = (weight_bytes * ridge_ai) / 2.0
    return ridge_ai, critical_batch


def littles_law_concurrency(arrival_qps: float, mean_latency_s: float) -> float:
    if arrival_qps < 0 or mean_latency_s < 0:
        raise ValueError("arrival_qps and mean_latency_s must be non-negative")
    return arrival_qps * mean_latency_s


def zero_and_tp_comm_analysis(
    params_b: float,
    dp: int,
    tp: int,
    hidden_dim: int,
    seq_len: int,
    batch_size: int,
    dtype_bytes: int = 2,
    zero_stage: int = 3,
) -> dict[str, float]:
    if dp < 1 or tp < 1:
        raise ValueError("dp and tp must be >= 1")
    if zero_stage not in (1, 2, 3):
        raise ValueError("zero_stage must be 1, 2, or 3")
    zero_mult = 2.0 if zero_stage in (1, 2) else 3.0
    zero_comm_gb = zero_mult * ((dp - 1) / dp) * (params_b * dtype_bytes)

    act_bytes = batch_size * seq_len * hidden_dim * dtype_bytes
    tp_allreduce_bytes = 2.0 * 2.0 * ((tp - 1) / tp) * act_bytes
    tp_allreduce_per_layer_mb = tp_allreduce_bytes / (1024**2)

    layer_flops_per_gpu = (24.0 * batch_size * seq_len * (hidden_dim**2)) / tp
    tp_comm_bytes_per_flop = tp_allreduce_bytes / layer_flops_per_gpu
    return {
        "zero_comm_gb": zero_comm_gb,
        "tp_allreduce_per_layer_mb": tp_allreduce_per_layer_mb,
        "tp_comm_bytes_per_flop": tp_comm_bytes_per_flop,
    }


def estimate_cluster_and_cost(
    params_b: float,
    train_tokens_t: float,
    target_days: float,
    gpu: GpuSpec,
    mfu: float,
    serving_goodput_tok_s: float,
) -> dict[str, float]:
    if (
        params_b <= 0
        or train_tokens_t <= 0
        or target_days <= 0
        or serving_goodput_tok_s <= 0
        or not (0.0 < mfu <= 1.0)
    ):
        raise ValueError("Invalid positive/MFU parameters")
    total_flops = 6.0 * (params_b * 1e9) * (train_tokens_t * 1e12)
    eff_flops_s = (gpu.peak_tflops * 1e12) * mfu
    required_train_gpus = float(math.ceil(total_flops / (target_days * 86400.0 * eff_flops_s)))
    train_cost_usd = required_train_gpus * target_days * 24.0 * gpu.usd_per_hour
    usd_per_1m_output_tokens = (gpu.usd_per_hour / (3600.0 * serving_goodput_tok_s)) * 1e6
    return {
        "required_train_gpus": required_train_gpus,
        "train_cost_usd": train_cost_usd,
        "usd_per_1m_output_tokens": usd_per_1m_output_tokens,
    }
```

</details>
