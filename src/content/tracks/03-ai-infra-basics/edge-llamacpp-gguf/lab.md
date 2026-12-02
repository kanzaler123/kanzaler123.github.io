---
noteTitle: 动手实验代码
order: 1
---

# 端侧推理与 GGUF 卸载 · 动手实验代码

## Lab Kata · GGUF 块量化（Q8_0 / Q4_K）、mmap 内存估算与 MoE 异构卸载 (`edge-llamacpp-gguf`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，离线即可跑通 `Q8_0`、`Q4_K` 二级超块 Nibble 打包、GGUF `mmap` 工作集抖动检测与 671B 级 MoE 异构卸载调度器）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node edge-llamacpp-gguf --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `quantize_q8_0` & `dequantize_q8_0`：每 32 权重对称 INT8 块量化（$8.50\text{ bpw}$）与全零块防除零；
   - `quantize_q4_k_superblock` & `dequantize_q4_k_superblock`：256 权重（8×32）二级超块量化（6-bit 子块 `scale/min` + 4-bit Nibble 位打包，$4.50\text{ bpw}$）；
   - `estimate_gguf_mmap_footprint`：GGUF 权重 + KV Cache 在 GPU VRAM 与 CPU RAM 中的分布估算，以及 `vram_oom` / `thrashing_risk` 判定；
   - `plan_moe_hybrid_offload`：MoE 热稠密部优先钉 GPU、冷路由专家留 CPU 就地计算的异构调度与延迟对比。
3. **跑绿灯**：`python scripts/run-labs.py --node edge-llamacpp-gguf`
4. **故障注入演练**：`python scripts/run-labs.py --node edge-llamacpp-gguf --mode bugs`（复现 `mmap` 超物理内存触发 SSD Thrashing 与 MoE 朴素 PCIe 权重搬运灾难）
5. **参考答案**：`python scripts/run-labs.py --node edge-llamacpp-gguf --mode solution`

## 渐进式提示（卡壳时逐级展开）

<details><summary>Hint 1：概念与数据结构提示</summary>

- `Q8_0` 将最后一维按 `block_size=32` 切块，每块只需 1 个最大绝对值导出的标量 `scale = max(|block|) / 127.0`。
- `Q4_K` 超块形状为 `[..., num_superblocks, 8, 32]`：每个 32-元素子块先求非负偏移 `raw_m = -min(0, block.min)` 与步长 `raw_s = (block.max - min(0, block.min)) / 15.0`，再在 8 个子块维度上做二级 6-bit 量化（分母 `63.0`）。
- 4-bit Nibble 打包：偶数位放低 4 位 `lo & 0x0F`，奇数位放高 4 位 `(hi & 0x0F) << 4`，按位或合成 1 字节 `uint8`，长度减半。

</details>

<details><summary>Hint 2：核心数学与算法思路</summary>

- `Q4_K` 反量化：`eff_s = d * q_scales`、`eff_m = dmin * q_mins`，解包后还原为 `eff_s * q4 - eff_m`。注意 `bpw` 按标准 `block_q4_K` 结构体每 256 权重占 `144` 字节核算，固定等于 `144 * 8 / 256 = 4.5`。
- `estimate_gguf_mmap_footprint`（统一使用 GiB = $1024^3$ 字节，参数量按 $10^9$ 计）：
  - `model_gib = (num_params_b * 1e9 * (bpw / 8.0)) / (1024 ** 3)`
  - `kv_gib = (2 * n_layers * n_kv_heads * head_dim * ctx_len * kv_bytes) / (1024 ** 3)`
  - 卸载比例 `gpu_frac = min(max(gpu_layers, 0), n_layers) / n_layers`，按比例拆分到 GPU VRAM 与 CPU RAM。
- `plan_moe_hybrid_offload` 两阶段贪心放置：
  1. 先把全部层的 `dense_gb`（Attention + Router + Shared Expert）优先放入 GPU（只要装得下）；
  2. 剩余 VRAM 预算再逐层装入 `routed_experts_gb`（装不下的冷路由专家留在 CPU）；
  3. 计算 `hybrid_compute_ms`（GPU 扫热部 + GPU 侧激活专家；CPU 扫 CPU 侧激活专家；PCIe 仅对冷专家在 CPU 的层传双向 `2 * activation_mb_per_layer`）以及 `naive_pcie_stream_ms`（CPU 侧激活专家经 PCIe 传给 GPU）。

</details>

<details><summary>Hint 3：边界条件与排坑检查</summary>

- **全零块防 NaN**：当某个 `Q8_0` 块或 `Q4_K` 子块/超块全为 `0` 时，`scale` 或 `d` 为 `0.0`，除法前务必用 `torch.where(scale > 0, ..., 0)` 或 `.clamp_min(1e-12)` 避免产生 `NaN/Inf`。
- **字节单位统一**：`plan_moe_hybrid_offload` 中 `activation_mb_per_layer` 单位是 MB（按 $1024$ 换算为 GB，即 `mb / 1024.0`），带宽单位是 `GB/s`，结果时间统一换算成毫秒（`* 1000.0`）。
- **MoE 活跃比例**：对于非 MoE 层或 `routed_experts_gb == 0` 的层，不需要跨 PCIe 传冷专家激活。

</details>

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): GGUF Block Quantization (Q8_0 / Q4_K), mmap Footprint & MoE Hybrid Offload.

运行验证：
  python scripts/run-labs.py --node edge-llamacpp-gguf --mode exercise
核对参考答案：
  python scripts/run-labs.py --node edge-llamacpp-gguf --mode solution
"""

from __future__ import annotations

import torch


def quantize_q8_0(
    weights: torch.Tensor,
    *,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric GGML Q8_0 block quantization along the last dimension.

    - `weights` last dimension must be divisible by `block_size` (default 32).
    - Reshape to `[..., num_blocks, block_size]`.
    - `scales = max(|block|) / 127.0` (float32, shape `[..., num_blocks]`).
    - When a block is all zeros (`scale == 0`), quantized values must be all zeros (no NaN!).
    - `qs = clamp(round(block / scales), -127, 127).to(torch.int8)`.
    Return `(qs, scales)`.
    """
    # TODO(Kata): 实现 GGML Q8_0 对称块量化（处理全零块防除零），返回 (qs, scales)
    raise NotImplementedError("TODO(Kata): implement quantize_q8_0")


def dequantize_q8_0(qs: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize Q8_0 blocks back to float32 tensor with last dim `num_blocks * block_size`."""
    # TODO(Kata): 按 scales * qs 还原 Q8_0 浮点张量并恢复二维/一维形状
    raise NotImplementedError("TODO(Kata): implement dequantize_q8_0")


def quantize_q4_k_superblock(weights: torch.Tensor) -> dict:
    """Two-level GGML Q4_K super-block quantization (256 weights = 8 sub-blocks x 32).

    - `weights` last dimension must be divisible by 256.
    - View as `[..., num_sb, 8, 32]`.
    - Per sub-block (32 weights):
        sub_min = clamp(min(block), max=0.0)
        sub_max = max(block)
        raw_s   = (sub_max - sub_min) / 15.0
        raw_m   = -sub_min  (non-negative offset)
    - Super-block level (across the 8 sub-blocks):
        d        = max(raw_s) / 63.0  (shape `[..., num_sb, 1]`)
        dmin     = max(raw_m) / 63.0  (shape `[..., num_sb, 1]`)
        q_scales = clamp(round(raw_s / d), 0, 63).to(torch.uint8)      (0 where d == 0)
        q_mins   = clamp(round(raw_m / dmin), 0, 63).to(torch.uint8)   (0 where dmin == 0)
    - Effective sub-block params: `eff_s = d * q_scales`, `eff_m = dmin * q_mins`.
    - 4-bit unsigned weights: `q4 = clamp(round((block + eff_m) / eff_s), 0, 15).to(torch.uint8)` (0 where eff_s == 0).
    - Nibble bit-packing along the 32-element axis into 16 uint8 bytes:
        `packed_q4 = (q4[..., 0::2] & 0x0F) | ((q4[..., 1::2] & 0x0F) << 4)`.
    - Return dict containing:
        "d", "dmin", "q_scales", "q_mins", "packed_q4", "orig_shape", "bpw"
      where `"bpw"` is the GGUF block_q4_K bits-per-weight (`144 * 8 / 256 = 4.5`).
    """
    # TODO(Kata): 实现 Q4_K 二级超块（8x32, 6-bit 子尺度/偏移 + 4-bit Nibble 打包）量化
    raise NotImplementedError("TODO(Kata): implement quantize_q4_k_superblock")


def dequantize_q4_k_superblock(packed: dict) -> torch.Tensor:
    """Unpack 4-bit nibbles and reconstruct float32 tensor from `quantize_q4_k_superblock` output."""
    # TODO(Kata): 解包 packed_q4 高低 4-bit Nibble，按 (d*q_scales)*q4 - (dmin*q_mins) 还原张量
    raise NotImplementedError("TODO(Kata): implement dequantize_q4_k_superblock")


def estimate_gguf_mmap_footprint(
    *,
    num_params_b: float,
    bpw: float,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    ctx_len: int,
    kv_bytes: float = 2.0,
    ram_gb: float = 32.0,
    vram_gb: float = 16.0,
    gpu_layers: int = 0,
) -> dict:
    """Estimate GGUF mmap model + KV memory split across GPU VRAM and CPU RAM (in GiB, 1024^3).

    - `model_gib = (num_params_b * 1e9 * (bpw / 8.0)) / (1024 ** 3)`
    - `kv_gib = (2 * n_layers * n_kv_heads * head_dim * ctx_len * kv_bytes) / (1024 ** 3)`
    - `gpu_frac = min(max(gpu_layers, 0), n_layers) / n_layers`
    - `gpu_vram_gib = gpu_frac * (model_gib + kv_gib)`
    - `cpu_ram_gib = (1.0 - gpu_frac) * (model_gib + kv_gib)`
    - `vram_oom = gpu_vram_gib > vram_gb`
    - `thrashing_risk = cpu_ram_gib > ram_gb * 0.85` (leaves 15% OS headroom before page-cache thrashing)
    Return dict with keys:
      "model_gib", "kv_gib", "gpu_vram_gib", "cpu_ram_gib", "vram_oom", "thrashing_risk".
    """
    # TODO(Kata): 核算 GGUF 模型与 KV Cache 的 GiB 显存/内存账本，并判定 OOM 与 mmap 抖动风险
    raise NotImplementedError("TODO(Kata): implement estimate_gguf_mmap_footprint")


def plan_moe_hybrid_offload(
    layers: list[dict],
    *,
    vram_budget_gb: float,
    gpu_bw_gbs: float,
    cpu_bw_gbs: float,
    pcie_bw_gbs: float,
    active_expert_ratio: float,
    activation_mb_per_layer: float = 0.032,
) -> dict:
    """Plan hot/cold CPU-GPU placement for an MoE model and compare decode latency vs naive PCIe streaming.

    Each item in `layers` has:
      {"name": str, "dense_gb": float, "routed_experts_gb": float, "is_moe": bool}

    Placement policy (2-pass hot-first):
      1. Pass 1 (Hot Dense First): Place each layer's `dense_gb` (Attention + Router + Shared Expert)
         onto GPU if it fits in remaining `vram_budget_gb`, else CPU.
      2. Pass 2 (Routed Experts): With remaining `vram_budget_gb`, greedily place whole layers'
         `routed_experts_gb` onto GPU; any that don't fit stay resident in CPU RAM.

    Decode per-token latency model (milliseconds):
      - `gpu_active_gb = gpu_dense_gb + active_expert_ratio * gpu_routed_gb`
      - `cpu_active_gb = cpu_dense_gb + active_expert_ratio * cpu_routed_gb`
      - `pcie_act_gb = (cpu_handoff_layers * 2.0 * activation_mb_per_layer) / 1024.0`
        (where `cpu_handoff_layers` counts layers with `routed_experts_gb > 0` placed on CPU while dense is on GPU,
         or layers transitioning between GPU and CPU; specifically count layers where routed experts are on CPU
         and `routed_experts_gb > 0`).
      - `hybrid_compute_ms = (gpu_active_gb / gpu_bw_gbs + cpu_active_gb / cpu_bw_gbs + pcie_act_gb / pcie_bw_gbs) * 1000.0`
      - `naive_pcie_stream_ms = (gpu_active_gb / gpu_bw_gbs + cpu_active_gb / pcie_bw_gbs) * 1000.0`
      - `speedup_vs_naive = naive_pcie_stream_ms / max(hybrid_compute_ms, 1e-12)`

    Return dict with:
      "vram_used_gb", "cpu_ram_used_gb", "gpu_dense_layers", "gpu_routed_layers",
      "cpu_routed_layers", "hybrid_compute_ms", "naive_pcie_stream_ms",
      "speedup_vs_naive", "placements" (list of {"name", "dense_device", "routed_device"}).
    """
    # TODO(Kata): 实现热稠密部优先驻留 GPU、冷路由专家由 CPU 就地计算的 MoE 异构卸载规划器
    raise NotImplementedError("TODO(Kata): implement plan_moe_hybrid_offload")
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

quantize_q8_0 = mod.quantize_q8_0
dequantize_q8_0 = mod.dequantize_q8_0
quantize_q4_k_superblock = mod.quantize_q4_k_superblock
dequantize_q4_k_superblock = mod.dequantize_q4_k_superblock
estimate_gguf_mmap_footprint = mod.estimate_gguf_mmap_footprint
plan_moe_hybrid_offload = mod.plan_moe_hybrid_offload


class TestEdgeLlamaCppGGUF(unittest.TestCase):
    def test_q8_0_roundtrip_accuracy_and_zero_block_safety(self):
        torch.manual_seed(0)
        w = torch.randn(4, 128) * 0.6
        w[2, 32:64] = 0.0  # All-zero block must not produce NaN

        qs, scales = quantize_q8_0(w, block_size=32)
        self.assertEqual(qs.dtype, torch.int8)
        self.assertEqual(tuple(qs.shape), (4, 4, 32))
        self.assertEqual(tuple(scales.shape), (4, 4))
        self.assertGreaterEqual(int(qs.min().item()), -127)
        self.assertLessEqual(int(qs.max().item()), 127)
        self.assertEqual(float(scales[2, 1].item()), 0.0)

        w_hat = dequantize_q8_0(qs, scales)
        self.assertEqual(tuple(w_hat.shape), tuple(w.shape))
        self.assertFalse(torch.isnan(w_hat).any().item())
        max_err = (w - w_hat).abs().max().item()
        self.assertLess(max_err, 0.03)

    def test_q4_k_superblock_nibble_packing_and_asymmetric_precision(self):
        torch.manual_seed(7)
        # Positive-biased distribution highlights Q4_K sub-block offset advantage
        w = torch.randn(2, 512) * 0.2 + 0.5
        w[1, 256:512] = 0.0  # All-zero super-block safety

        packed = quantize_q4_k_superblock(w)
        self.assertAlmostEqual(packed["bpw"], 4.5, places=6)
        self.assertEqual(packed["packed_q4"].dtype, torch.uint8)
        self.assertEqual(tuple(packed["packed_q4"].shape), (2, 2, 8, 16))
        self.assertLessEqual(int(packed["q_scales"].max().item()), 63)
        self.assertLessEqual(int(packed["q_mins"].max().item()), 63)

        w_hat = dequantize_q4_k_superblock(packed)
        self.assertEqual(tuple(w_hat.shape), (2, 512))
        self.assertFalse(torch.isnan(w_hat).any().item())
        self.assertEqual(float(w_hat[1, 256:512].abs().max().item()), 0.0)

        mse_q4k = (w[0] - w_hat[0]).pow(2).mean().item()
        # Compare against naive symmetric 4-bit per-32 block
        b = w[0].view(-1, 32)
        sym_s = (b.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-12)
        w_sym = (torch.round(b / sym_s).clamp(-7, 7) * sym_s).reshape(-1)
        mse_sym = (w[0] - w_sym).pow(2).mean().item()
        self.assertLess(mse_q4k, mse_sym * 0.6)
        self.assertLess(mse_q4k, 0.005)

    def test_gguf_mmap_footprint_oom_and_thrashing_detection(self):
        # 70B Q4_K_M (~4.85 bpw) on 32 GB RAM + 16 GB VRAM
        # 0 GPU layers -> ~40 GiB in CPU RAM -> thrashing risk on 32 GB RAM!
        cpu_only = estimate_gguf_mmap_footprint(
            num_params_b=70.0,
            bpw=4.85,
            n_layers=80,
            n_kv_heads=8,
            head_dim=128,
            ctx_len=8192,
            kv_bytes=2.0,
            ram_gb=32.0,
            vram_gb=16.0,
            gpu_layers=0,
        )
        self.assertGreater(cpu_only["model_gib"], 39.0)
        self.assertGreater(cpu_only["kv_gib"], 2.4)
        self.assertFalse(cpu_only["vram_oom"])
        self.assertTrue(cpu_only["thrashing_risk"])

        # Offloading 40/80 layers to 16 GB VRAM causes VRAM OOM (~21 GiB > 16 GB)
        oom_case = estimate_gguf_mmap_footprint(
            num_params_b=70.0,
            bpw=4.85,
            n_layers=80,
            n_kv_heads=8,
            head_dim=128,
            ctx_len=8192,
            kv_bytes=2.0,
            ram_gb=64.0,
            vram_gb=16.0,
            gpu_layers=40,
        )
        self.assertTrue(oom_case["vram_oom"])
        self.assertFalse(oom_case["thrashing_risk"])

        # Offloading 24/80 layers with 64 GB RAM + 16 GB VRAM fits cleanly
        healthy = estimate_gguf_mmap_footprint(
            num_params_b=70.0,
            bpw=4.85,
            n_layers=80,
            n_kv_heads=8,
            head_dim=128,
            ctx_len=8192,
            kv_bytes=2.0,
            ram_gb=64.0,
            vram_gb=16.0,
            gpu_layers=24,
        )
        self.assertFalse(healthy["vram_oom"])
        self.assertFalse(healthy["thrashing_risk"])
        self.assertAlmostEqual(
            healthy["gpu_vram_gib"] + healthy["cpu_ram_gib"],
            healthy["model_gib"] + healthy["kv_gib"],
            places=5,
        )

    def test_moe_hybrid_offload_hot_priority_and_speedup_over_pcie_streaming(self):
        # DeepSeek-R1-like 60-layer MoE: dense (MLA + Shared) = 0.25 GB/layer (15 GB total),
        # routed experts = 6.0 GB/layer (360 GB total), active ratio = 8/256 = 0.03125
        layers = [
            {"name": f"layer_{i}", "dense_gb": 0.25, "routed_experts_gb": 6.0, "is_moe": True}
            for i in range(60)
        ]
        plan = plan_moe_hybrid_offload(
            layers,
            vram_budget_gb=22.0,
            gpu_bw_gbs=1000.0,
            cpu_bw_gbs=160.0,
            pcie_bw_gbs=24.0,
            active_expert_ratio=8.0 / 256.0,
            activation_mb_per_layer=0.064,
        )
        # All 60 layers' dense hot components (15 GB) MUST land on GPU first;
        # remaining 7 GB fits exactly 1 layer's routed experts (6 GB) on GPU, 59 on CPU.
        self.assertEqual(plan["gpu_dense_layers"], 60)
        self.assertEqual(plan["gpu_routed_layers"], 1)
        self.assertEqual(plan["cpu_routed_layers"], 59)
        self.assertAlmostEqual(plan["vram_used_gb"], 21.0, places=5)
        self.assertLessEqual(plan["vram_used_gb"], 22.0)
        # CPU in-place compute at 160 GB/s beats naive PCIe 24 GB/s streaming by > 5x!
        self.assertGreater(plan["speedup_vs_naive"], 5.0)
        self.assertLess(plan["hybrid_compute_ms"], 100.0)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: mmap Page-Cache Thrashing & Naive PCIe MoE Weight Streaming."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import estimate_gguf_mmap_footprint, plan_moe_hybrid_offload


def drill_1_mmap_ram_overflow_causes_ssd_thrashing_collapse() -> None:
    """Fault 1: Exceeding physical RAM under mmap triggers full-file SSD thrashing every token."""
    print("=== Drill 1: mmap 超出物理内存触发 LRU 顺序扫盘抖动 (SSD Thrashing) ===")
    ram_gb = 32.0
    ddr5_bw = 100.0  # GB/s
    nvme_bw = 3.5    # GB/s effective random/mixed page-fault throughput

    # Case A: 70B Q4_K_M (~42 GiB total) on 32 GB RAM with 0 GPU offload -> spills out of Page Cache
    bad = estimate_gguf_mmap_footprint(
        num_params_b=70.0, bpw=4.85, n_layers=80, n_kv_heads=8, head_dim=128,
        ctx_len=4096, kv_bytes=2.0, ram_gb=ram_gb, vram_gb=24.0, gpu_layers=0,
    )
    # Under cyclic LRU scan when working_set > RAM, nearly 100% of layers miss Page Cache per token!
    t_bad_ms = (bad["cpu_ram_gib"] / nvme_bw) * 1000.0

    # Case B: Offload 36/80 layers to 24 GB GPU -> CPU working set drops to ~22.6 GiB (< 85% of 32 GB)
    good = estimate_gguf_mmap_footprint(
        num_params_b=70.0, bpw=4.85, n_layers=80, n_kv_heads=8, head_dim=128,
        ctx_len=4096, kv_bytes=2.0, ram_gb=ram_gb, vram_gb=24.0, gpu_layers=36,
    )
    t_good_ms = (good["gpu_vram_gib"] / 900.0 + good["cpu_ram_gib"] / ddr5_bw) * 1000.0

    print(f"  [抖动事故] CPU 工作集={bad['cpu_ram_gib']:.1f} GiB > 85% RAM ({ram_gb*0.85:.1f} GiB), thrashing_risk={bad['thrashing_risk']}")
    print(f"            每步触发全盘缺页读 -> {t_bad_ms:.0f} ms/tok ({1000/t_bad_ms:.2f} tok/s)")
    print(f"  [正常卸载] GPU={good['gpu_vram_gib']:.1f} GiB + CPU={good['cpu_ram_gib']:.1f} GiB, thrashing_risk={good['thrashing_risk']}")
    print(f"            全量驻留 Page Cache -> {t_good_ms:.1f} ms/tok ({1000/t_good_ms:.2f} tok/s, 快 {t_bad_ms/t_good_ms:.1f}x!)")
    assert bad["thrashing_risk"] and not good["thrashing_risk"]
    assert t_bad_ms > t_good_ms * 30.0
    print("  [根治] 保证常驻 CPU 权重+KV 留出 15%+ OS 余量，或降低量化档位/切分 GPU 层，必要时启用 --mlock。\n")


def drill_2_naive_pcie_weight_streaming_vs_ktransformers_cpu_compute() -> None:
    """Fault 2: Streaming cold MoE experts over PCIe stalls decode at ~2 tok/s vs in-place CPU compute."""
    print("=== Drill 2: MoE 朴素经 PCIe 搬运冷专家 vs CPU 就地计算（仅传 KB 激活） ===")
    layers = [
        {"name": f"layer_{i}", "dense_gb": 0.25, "routed_experts_gb": 6.0, "is_moe": True}
        for i in range(60)
    ]
    plan = plan_moe_hybrid_offload(
        layers,
        vram_budget_gb=22.0,
        gpu_bw_gbs=1000.0,
        cpu_bw_gbs=180.0,
        pcie_bw_gbs=24.0,
        active_expert_ratio=8.0 / 256.0,
        activation_mb_per_layer=0.064,
    )
    print(f"  [朴素经 PCIe 搬专家权重] {plan['naive_pcie_stream_ms']:.1f} ms/tok ({1000/plan['naive_pcie_stream_ms']:.2f} tok/s) -> 彻底撞死 PCIe 24 GB/s 墙!")
    print(f"  [异构卸载 CPU 就地计算 ] {plan['hybrid_compute_ms']:.1f} ms/tok ({1000/plan['hybrid_compute_ms']:.2f} tok/s) -> 提速 {plan['speedup_vs_naive']:.2f}x!")
    assert plan["speedup_vs_naive"] > 5.0
    print("  [根治] 把每步必用的 Attention/MLA/Shared Expert 锁死在 GPU，冷路由专家原地留在 CPU DDR5 并用 AMX/AVX-512 计算。\n")


if __name__ == "__main__":
    drill_1_mmap_ram_overflow_causes_ssd_thrashing_collapse()
    drill_2_naive_pcie_weight_streaming_vs_ktransformers_cpu_compute()
    print("All Edge llama.cpp & GGUF fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): GGUF Block Quantization (Q8_0 / Q4_K), mmap Footprint & MoE Hybrid Offload."""

from __future__ import annotations

import torch


def quantize_q8_0(
    weights: torch.Tensor,
    *,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weights.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {weights.shape[-1]} must be divisible by block_size={block_size}")
    w = weights.float()
    lead_shape = w.shape[:-1]
    num_blocks = w.shape[-1] // block_size
    blocks = w.reshape(*lead_shape, num_blocks, block_size)
    max_abs = blocks.abs().amax(dim=-1)
    scales = max_abs / 127.0
    safe_scales = scales.unsqueeze(-1).clamp_min(1e-12)
    q_float = torch.where(
        scales.unsqueeze(-1) > 0,
        torch.round(blocks / safe_scales),
        torch.zeros_like(blocks),
    )
    qs = q_float.clamp(-127, 127).to(torch.int8)
    return qs, scales


def dequantize_q8_0(qs: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    recon = qs.float() * scales.float().unsqueeze(-1)
    return recon.reshape(*qs.shape[:-2], qs.shape[-2] * qs.shape[-1])


def quantize_q4_k_superblock(weights: torch.Tensor) -> dict:
    if weights.shape[-1] % 256 != 0:
        raise ValueError(f"Last dim {weights.shape[-1]} must be divisible by 256 for Q4_K super-block")
    w = weights.float()
    orig_shape = tuple(w.shape)
    lead_shape = w.shape[:-1]
    num_sb = w.shape[-1] // 256
    sb = w.reshape(*lead_shape, num_sb, 8, 32)

    sub_min = torch.clamp(sb.amin(dim=-1), max=0.0)
    sub_max = sb.amax(dim=-1)
    raw_s = (sub_max - sub_min) / 15.0
    raw_m = -sub_min

    d = raw_s.amax(dim=-1, keepdim=True) / 63.0
    dmin = raw_m.amax(dim=-1, keepdim=True) / 63.0

    q_scales = torch.where(
        d > 0,
        torch.round(raw_s / d.clamp_min(1e-12)),
        torch.zeros_like(raw_s),
    ).clamp(0, 63).to(torch.uint8)
    q_mins = torch.where(
        dmin > 0,
        torch.round(raw_m / dmin.clamp_min(1e-12)),
        torch.zeros_like(raw_m),
    ).clamp(0, 63).to(torch.uint8)

    eff_s = (d * q_scales.float()).unsqueeze(-1)
    eff_m = (dmin * q_mins.float()).unsqueeze(-1)

    q4 = torch.where(
        eff_s > 0,
        torch.round((sb + eff_m) / eff_s.clamp_min(1e-12)),
        torch.zeros_like(sb),
    ).clamp(0, 15).to(torch.uint8)

    lo = q4[..., 0::2] & 0x0F
    hi = (q4[..., 1::2] & 0x0F) << 4
    packed_q4 = (lo | hi).to(torch.uint8)

    return {
        "d": d,
        "dmin": dmin,
        "q_scales": q_scales,
        "q_mins": q_mins,
        "packed_q4": packed_q4,
        "orig_shape": orig_shape,
        "bpw": (144.0 * 8.0) / 256.0,
    }


def dequantize_q4_k_superblock(packed: dict) -> torch.Tensor:
    d = packed["d"].float()
    dmin = packed["dmin"].float()
    q_scales = packed["q_scales"].float()
    q_mins = packed["q_mins"].float()
    packed_q4 = packed["packed_q4"]

    lo = (packed_q4 & 0x0F).float()
    hi = ((packed_q4 >> 4) & 0x0F).float()
    q4 = torch.stack([lo, hi], dim=-1).reshape(*packed_q4.shape[:-1], packed_q4.shape[-1] * 2)

    eff_s = (d * q_scales).unsqueeze(-1)
    eff_m = (dmin * q_mins).unsqueeze(-1)
    recon = eff_s * q4 - eff_m
    return recon.reshape(packed["orig_shape"])


def estimate_gguf_mmap_footprint(
    *,
    num_params_b: float,
    bpw: float,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    ctx_len: int,
    kv_bytes: float = 2.0,
    ram_gb: float = 32.0,
    vram_gb: float = 16.0,
    gpu_layers: int = 0,
) -> dict:
    gib = float(1024**3)
    model_gib = (num_params_b * 1e9 * (bpw / 8.0)) / gib
    kv_gib = (2.0 * n_layers * n_kv_heads * head_dim * ctx_len * kv_bytes) / gib
    gpu_frac = min(max(gpu_layers, 0), n_layers) / float(n_layers)
    total_gib = model_gib + kv_gib
    gpu_vram_gib = gpu_frac * total_gib
    cpu_ram_gib = (1.0 - gpu_frac) * total_gib
    return {
        "model_gib": model_gib,
        "kv_gib": kv_gib,
        "gpu_vram_gib": gpu_vram_gib,
        "cpu_ram_gib": cpu_ram_gib,
        "vram_oom": gpu_vram_gib > vram_gb,
        "thrashing_risk": cpu_ram_gib > ram_gb * 0.85,
    }


def plan_moe_hybrid_offload(
    layers: list[dict],
    *,
    vram_budget_gb: float,
    gpu_bw_gbs: float,
    cpu_bw_gbs: float,
    pcie_bw_gbs: float,
    active_expert_ratio: float,
    activation_mb_per_layer: float = 0.032,
) -> dict:
    remaining_vram = float(vram_budget_gb)
    dense_devices: list[str] = []
    routed_devices: list[str] = []

    gpu_dense_gb = 0.0
    cpu_dense_gb = 0.0
    gpu_routed_gb = 0.0
    cpu_routed_gb = 0.0
    gpu_dense_layers = 0
    gpu_routed_layers = 0
    cpu_routed_layers = 0

    # Pass 1: prioritize hot dense weights (Attention + Router + Shared Expert) on GPU
    for layer in layers:
        d_gb = float(layer["dense_gb"])
        if d_gb <= remaining_vram + 1e-12:
            dense_devices.append("gpu")
            remaining_vram -= d_gb
            gpu_dense_gb += d_gb
            gpu_dense_layers += 1
        else:
            dense_devices.append("cpu")
            cpu_dense_gb += d_gb

    # Pass 2: greedily place routed experts onto remaining VRAM
    for layer in layers:
        r_gb = float(layer.get("routed_experts_gb", 0.0))
        if not layer.get("is_moe", False) or r_gb <= 0.0:
            routed_devices.append("none")
            continue
        if r_gb <= remaining_vram + 1e-12:
            routed_devices.append("gpu")
            remaining_vram -= r_gb
            gpu_routed_gb += r_gb
            gpu_routed_layers += 1
        else:
            routed_devices.append("cpu")
            cpu_routed_gb += r_gb
            cpu_routed_layers += 1

    gpu_active_gb = gpu_dense_gb + active_expert_ratio * gpu_routed_gb
    cpu_active_gb = cpu_dense_gb + active_expert_ratio * cpu_routed_gb
    pcie_act_gb = (cpu_routed_layers * 2.0 * activation_mb_per_layer) / 1024.0

    hybrid_compute_ms = (
        gpu_active_gb / gpu_bw_gbs + cpu_active_gb / cpu_bw_gbs + pcie_act_gb / pcie_bw_gbs
    ) * 1000.0
    naive_pcie_stream_ms = (
        gpu_active_gb / gpu_bw_gbs + cpu_active_gb / pcie_bw_gbs
    ) * 1000.0
    speedup_vs_naive = naive_pcie_stream_ms / max(hybrid_compute_ms, 1e-12)

    placements = [
        {
            "name": layer["name"],
            "dense_device": dense_devices[i],
            "routed_device": routed_devices[i],
        }
        for i, layer in enumerate(layers)
    ]

    return {
        "vram_used_gb": gpu_dense_gb + gpu_routed_gb,
        "cpu_ram_used_gb": cpu_dense_gb + cpu_routed_gb,
        "gpu_dense_layers": gpu_dense_layers,
        "gpu_routed_layers": gpu_routed_layers,
        "cpu_routed_layers": cpu_routed_layers,
        "hybrid_compute_ms": hybrid_compute_ms,
        "naive_pcie_stream_ms": naive_pcie_stream_ms,
        "speedup_vs_naive": speedup_vs_naive,
        "placements": placements,
    }
```

</details>
