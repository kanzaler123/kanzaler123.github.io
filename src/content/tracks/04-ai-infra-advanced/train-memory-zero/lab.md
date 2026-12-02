---
noteTitle: 动手实验代码
order: 1
---

# 训练显存账本与 ZeRO · 动手实验代码

## Lab Kata · 训练显存精确账本与 ZeRO-1/2/3 通信权衡 (`train-memory-zero`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ + PyTorch 复现 BF16 Swamping）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node train-memory-zero --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `static_training_memory_bytes`：精确核算 FP32 / BF16+AdamW 的 $16\Psi$（与带 FP32 梯度累积的 $18\Psi$）静态显存；
   - `transformer_activation_bytes`：核算标准 / Selective Checkpointing / Full Checkpointing 三档激活显存；
   - `zero_stage_ledger`：核算 DDP 与 ZeRO-1/2/3 的单卡静态显存与单步通信量（证明 ZeRO-1/2 零额外通信，ZeRO-3 增加 50% 通信）。
3. **跑绿灯**：`python scripts/run-labs.py --node train-memory-zero`
4. **故障注入演练**：`python scripts/run-labs.py --node train-memory-zero --mode bugs`（复现 7B 训练 14GB 显存误区与纯 BF16 权重更新吞没卡死）
5. **参考答案**：`python scripts/run-labs.py --node train-memory-zero --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Training Memory Ledger (16*Psi, Activations, Checkpointing) & ZeRO-1/2/3.

运行验证：
  python scripts/run-labs.py --node train-memory-zero --mode exercise
核对参考答案：
  python scripts/run-labs.py --node train-memory-zero --mode solution
"""

from __future__ import annotations


def static_training_memory_bytes(
    num_params: int,
    *,
    precision: str = "bf16_amp",
    fp32_grad_accum: bool = False,
) -> dict:
    """Exact byte breakdown of static model state for AdamW training.

    Modes:
      - "fp32": weights=4*Psi, grads=4*Psi, master_weights=0, opt_m=4*Psi, opt_v=4*Psi -> total=16*Psi
      - "bf16_amp": weights=2*Psi, grads=(4*Psi if fp32_grad_accum else 2*Psi),
                    master_weights=4*Psi, opt_m=4*Psi, opt_v=4*Psi -> total=16*Psi (or 18*Psi)

    Return dict with keys:
      "weights_bytes", "grads_bytes", "master_weights_bytes", "opt_m_bytes", "opt_v_bytes", "total_bytes".
    """
    # TODO(Kata): 逐项核算 FP32 / BF16 混合精度 + AdamW 的静态显存组成（16*Psi / 18*Psi 字节）
    raise NotImplementedError("TODO(Kata): implement static_training_memory_bytes")


def transformer_activation_bytes(
    *,
    num_layers: int,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    num_heads: int,
    tp_size: int = 1,
    checkpoint_mode: str = "none",
) -> int:
    """Megatron-LM v3 per-rank BF16 activation memory formula across checkpointing modes.

    - "none":      L * s * b * h * (10 + 24/tp + 5 * a * s / (h * tp))
    - "selective": L * s * b * h * (10 + 24/tp)
    - "full":      L * 2 * s * b * h
    Return integer bytes (rounded).
    """
    # TODO(Kata): 实现标准 / 选择性重计算 / 全量重计算三种模式下的 Transformer 动态激活显存公式
    raise NotImplementedError("TODO(Kata): implement transformer_activation_bytes")


def zero_stage_ledger(
    num_params: int,
    dp_size: int,
    *,
    zero_stage: int,
    elem_bytes: int = 2,
) -> dict:
    """Exact per-rank static memory (Bytes) & per-step communication volume for DDP (0) and ZeRO-1/2/3.

    Static memory per rank:
      - stage 0 (DDP):    16 * Psi
      - stage 1 (ZeRO-1): 4 * Psi + 12 * Psi / N
      - stage 2 (ZeRO-2): 2 * Psi + 14 * Psi / N
      - stage 3 (ZeRO-3): 16 * Psi / N
    Per-rank comm elements: comm_factor * ((N - 1) / N) * Psi, where comm_factor is 2 for stages 0/1/2 and 3 for stage 3.

    Return dict with keys:
      "zero_stage", "dp_size", "static_bytes_per_rank", "memory_reduction_vs_ddp",
      "comm_elements_per_rank", "comm_bytes_per_rank", "comm_multiplier_psi".
    """
    # TODO(Kata): 核算 DDP 与 ZeRO-1/2/3 的单卡静态显存与单步通信量（验证 2*Psi vs 3*Psi）
    raise NotImplementedError("TODO(Kata): implement zero_stage_ledger")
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

static_training_memory_bytes = mod.static_training_memory_bytes
transformer_activation_bytes = mod.transformer_activation_bytes
zero_stage_ledger = mod.zero_stage_ledger


class TestTrainMemoryZero(unittest.TestCase):
    def test_static_16psi_and_18psi_ledgers(self):
        psi = 7_000_000_000
        fp32 = static_training_memory_bytes(psi, precision="fp32")
        bf16 = static_training_memory_bytes(psi, precision="bf16_amp", fp32_grad_accum=False)
        bf16_g32 = static_training_memory_bytes(psi, precision="bf16_amp", fp32_grad_accum=True)

        self.assertEqual(fp32["total_bytes"], 16 * psi)
        self.assertEqual(fp32["master_weights_bytes"], 0)
        self.assertEqual(bf16["total_bytes"], 16 * psi)
        self.assertEqual(bf16["master_weights_bytes"], 4 * psi)
        self.assertEqual(bf16_g32["total_bytes"], 18 * psi)

    def test_activation_checkpointing_modes_and_tp_scaling(self):
        # 7B-like layer: L=32, b=1, s=4096, h=4096, a=32
        act_none = transformer_activation_bytes(
            num_layers=32, batch_size=1, seq_len=4096, hidden_dim=4096, num_heads=32, tp_size=1, checkpoint_mode="none"
        )
        act_sel = transformer_activation_bytes(
            num_layers=32, batch_size=1, seq_len=4096, hidden_dim=4096, num_heads=32, tp_size=1, checkpoint_mode="selective"
        )
        act_full = transformer_activation_bytes(
            num_layers=32, batch_size=1, seq_len=4096, hidden_dim=4096, num_heads=32, tp_size=1, checkpoint_mode="full"
        )
        # Check exact formulas: none = 32*4096*4096*(34 + 160) = 194 * 32 * 4096^2
        self.assertEqual(act_none, 32 * 4096 * 4096 * 194)
        self.assertEqual(act_sel, 32 * 4096 * 4096 * 34)
        self.assertEqual(act_full, 32 * 4096 * 4096 * 2)
        self.assertLess(act_full, act_sel)
        self.assertLess(act_sel, act_none)

    def test_zero_1_2_3_memory_and_communication_invariants(self):
        psi = 7_000_000_000
        z0 = zero_stage_ledger(psi, dp_size=8, zero_stage=0, elem_bytes=2)
        z1 = zero_stage_ledger(psi, dp_size=8, zero_stage=1, elem_bytes=2)
        z2 = zero_stage_ledger(psi, dp_size=8, zero_stage=2, elem_bytes=2)
        z3 = zero_stage_ledger(psi, dp_size=8, zero_stage=3, elem_bytes=2)

        # 7B on 8 GPUs: 112 GB -> 38.5 GB -> 26.25 GB -> 14.0 GB
        self.assertAlmostEqual(z0["static_bytes_per_rank"] / 1e9, 112.0, places=4)
        self.assertAlmostEqual(z1["static_bytes_per_rank"] / 1e9, 38.5, places=4)
        self.assertAlmostEqual(z2["static_bytes_per_rank"] / 1e9, 26.25, places=4)
        self.assertAlmostEqual(z3["static_bytes_per_rank"] / 1e9, 14.0, places=4)

        # Crucial ZeRO invariant: ZeRO-1 and ZeRO-2 add ZERO extra comm vs DDP; ZeRO-3 adds exact +50%
        self.assertAlmostEqual(z1["comm_bytes_per_rank"], z0["comm_bytes_per_rank"], places=4)
        self.assertAlmostEqual(z2["comm_bytes_per_rank"], z0["comm_bytes_per_rank"], places=4)
        self.assertAlmostEqual(z3["comm_bytes_per_rank"] / z0["comm_bytes_per_rank"], 1.5, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Training VRAM Misestimation & BF16 Weight Swamping."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import static_training_memory_bytes, transformer_activation_bytes, zero_stage_ledger


def drill_1_2psi_weight_myth_vs_16psi_and_s2_activation_oom() -> None:
    """Fault 1: Assuming 7B BF16 training needs only 14GB causes instant OOM on 24GB/80GB GPUs."""
    print("=== Drill 1: 误把 7B 权重体积 (14GB) 当成训练显存导致瞬间 OOM ===")
    psi_7b = 7_000_000_000
    static = static_training_memory_bytes(psi_7b, precision="bf16_amp")
    act_none = transformer_activation_bytes(
        num_layers=32, batch_size=1, seq_len=4096, hidden_dim=4096, num_heads=32, checkpoint_mode="none"
    )
    act_sel = transformer_activation_bytes(
        num_layers=32, batch_size=1, seq_len=4096, hidden_dim=4096, num_heads=32, checkpoint_mode="selective"
    )
    z3_8 = zero_stage_ledger(psi_7b, dp_size=8, zero_stage=3)

    gb = 1e9
    print(f"  [误区] 仅看权重 BF16          = {static['weights_bytes']/gb:6.1f} GB")
    print(f"  [真相] 7B 全参静态显存 (16Ψ)  = {static['total_bytes']/gb:6.1f} GB (单张 80GB H100 都装不下!)")
    print(f"  [激活] s=4096 无重计算激活    = {act_none/gb:6.1f} GB -> 选择性重计算直降至 {act_sel/gb:5.1f} GB!")
    print(f"  [破局] 8 卡 ZeRO-3 单卡静态   = {z3_8['static_bytes_per_rank']/gb:6.1f} GB (降幅 {z3_8['memory_reduction_vs_ddp']:.1f}x)")
    assert static["total_bytes"] == 8 * static["weights_bytes"]
    assert act_sel < act_none * 0.25
    print("  [根治] 训练立项前必须按 16*Psi + 激活公式算账，组合使用 ZeRO/FSDP2 + Selective Checkpointing。\n")


def drill_2_pure_bf16_without_fp32_master_weight_swamping() -> None:
    """Fault 2: Updating BF16 weights directly without FP32 Master Weights causes total training freeze."""
    print("=== Drill 2: 省掉 FP32 Master Weights 直接在 BF16 上更新导致小梯度被 ULP 彻底吞没 ===")
    w_bf16 = torch.tensor([1.0], dtype=torch.bfloat16)
    w_fp32 = torch.tensor([1.0], dtype=torch.float32)
    lr_grad = 1e-4  # Smaller than 0.5 * ULP_BF16(1.0) ~= 3.9e-3!
    for _ in range(1000):
        w_bf16 = w_bf16 - torch.tensor([lr_grad], dtype=torch.bfloat16)
        w_fp32 = w_fp32 - lr_grad

    print(f"  1000 步 -1e-4 更新后 | 纯 BF16 权重 = {w_bf16.item():.6f} (纹丝不动! Loss 卡死)")
    print(f"  1000 步 -1e-4 更新后 | FP32 Master  = {w_fp32.to(torch.bfloat16).item():.6f} (精准收敛到 ~0.90)")
    assert abs(w_bf16.item() - 1.0) < 1e-6
    assert abs(w_fp32.item() - 0.9) < 1e-4
    print("  [根治] BF16 训练必须保留 4*Psi FP32 Master Weights（或采用随机舍入 Stochastic Rounding）。\n")


if __name__ == "__main__":
    drill_1_2psi_weight_myth_vs_16psi_and_s2_activation_oom()
    drill_2_pure_bf16_without_fp32_master_weight_swamping()
    print("All Training Memory & ZeRO fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Training Memory Ledger (16*Psi, Activations, Checkpointing) & ZeRO-1/2/3."""

from __future__ import annotations


def static_training_memory_bytes(
    num_params: int,
    *,
    precision: str = "bf16_amp",
    fp32_grad_accum: bool = False,
) -> dict:
    """Exact byte breakdown of static model state for AdamW training.

    Modes:
      - "fp32": weights=4*Psi, grads=4*Psi, master_weights=0, opt_m=4*Psi, opt_v=4*Psi -> total=16*Psi
      - "bf16_amp": weights=2*Psi, grads=(4*Psi if fp32_grad_accum else 2*Psi),
                    master_weights=4*Psi, opt_m=4*Psi, opt_v=4*Psi -> total=16*Psi (or 18*Psi)
    """
    psi = int(num_params)
    if precision == "fp32":
        weights = 4 * psi
        grads = 4 * psi
        master_weights = 0
    elif precision == "bf16_amp":
        weights = 2 * psi
        grads = 4 * psi if fp32_grad_accum else 2 * psi
        master_weights = 4 * psi
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    opt_m = 4 * psi
    opt_v = 4 * psi
    total = weights + grads + master_weights + opt_m + opt_v
    return {
        "weights_bytes": weights,
        "grads_bytes": grads,
        "master_weights_bytes": master_weights,
        "opt_m_bytes": opt_m,
        "opt_v_bytes": opt_v,
        "total_bytes": total,
    }


def transformer_activation_bytes(
    *,
    num_layers: int,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    num_heads: int,
    tp_size: int = 1,
    checkpoint_mode: str = "none",
) -> int:
    """Megatron-LM v3 per-rank BF16 activation memory formula across checkpointing modes.

    - "none":      L * s * b * h * (10 + 24/tp + 5 * a * s / (h * tp))
    - "selective": L * s * b * h * (10 + 24/tp)   (recomputes O(s^2) attention scores/softmax/dropout)
    - "full":      L * 2 * s * b * h              (stores only BF16 input tensor per layer)
    """
    s, b, h, a, t = seq_len, batch_size, hidden_dim, num_heads, tp_size
    if checkpoint_mode == "none":
        per_layer = s * b * h * (10.0 + 24.0 / t + (5.0 * a * s) / (h * t))
    elif checkpoint_mode == "selective":
        per_layer = s * b * h * (10.0 + 24.0 / t)
    elif checkpoint_mode == "full":
        per_layer = 2.0 * s * b * h
    else:
        raise ValueError(f"Unsupported checkpoint_mode: {checkpoint_mode}")
    return int(round(num_layers * per_layer))


def zero_stage_ledger(
    num_params: int,
    dp_size: int,
    *,
    zero_stage: int,
    elem_bytes: int = 2,
) -> dict:
    """Exact per-rank static memory (Bytes) & per-step communication volume for DDP (0) and ZeRO-1/2/3.

    Assumes standard BF16 mixed-precision + AdamW (2*Psi params, 2*Psi grads, 12*Psi FP32 optimizer state).
    Per-rank comm elements per step:
      - Stage 0 (DDP), 1 (ZeRO-1), 2 (ZeRO-2): 2 * (N - 1) / N * Psi
      - Stage 3 (ZeRO-3 / FSDP):               3 * (N - 1) / N * Psi  (+50% from forward param AllGather)
    """
    psi = float(num_params)
    n = int(dp_size)
    if n < 1:
        raise ValueError("dp_size must be >= 1")
    if zero_stage == 0:
        static_bytes = 16.0 * psi
        comm_factor = 2.0
    elif zero_stage == 1:
        static_bytes = 4.0 * psi + (12.0 * psi) / n
        comm_factor = 2.0
    elif zero_stage == 2:
        static_bytes = 2.0 * psi + (14.0 * psi) / n
        comm_factor = 2.0
    elif zero_stage == 3:
        static_bytes = (16.0 * psi) / n
        comm_factor = 3.0
    else:
        raise ValueError("zero_stage must be in {0, 1, 2, 3}")

    ring_scale = (n - 1) / n
    comm_elements = comm_factor * ring_scale * psi
    comm_bytes = comm_elements * elem_bytes
    return {
        "zero_stage": zero_stage,
        "dp_size": n,
        "static_bytes_per_rank": static_bytes,
        "memory_reduction_vs_ddp": (16.0 * psi) / static_bytes,
        "comm_elements_per_rank": comm_elements,
        "comm_bytes_per_rank": comm_bytes,
        "comm_multiplier_psi": comm_factor,
    }
```

</details>
