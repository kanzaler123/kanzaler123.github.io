---
noteTitle: 动手实验代码
order: 1
---

# 分块预填充与 PD 分离 · 动手实验代码

## Lab Kata · 混部 vs Chunked Prefill vs PD 分离干扰模拟器与 Goodput (`chunked-pd-serving`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，离线即可复现 Sarathi-Serve 与 DistServe/Mooncake 核心物理权衡）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node chunked-pd-serving --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `estimate_step_latency_ms`：基于 Roofline 与 KV 访存的单步延迟模型；
   - `simulate_interference`：对比 `colocated`、`chunked` 与 `pd_disagg`（含逐层异步 RDMA 流水线）在 16K 长 Prompt 注入下的 TTFT、P99 TPOT 与 KV 重读倍数；
   - `compute_goodput`：双 SLO 约束下的有效吞吐计算器。
3. **跑绿灯**：`python scripts/run-labs.py --node chunked-pd-serving`
4. **故障注入演练**：`python scripts/run-labs.py --node chunked-pd-serving --mode bugs`（复现传统混部 Generation Stall 与 Chunk 过碎 KV 二次重读反噬）
5. **参考答案**：`python scripts/run-labs.py --node chunked-pd-serving --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Colocated vs Chunked Prefill vs PD-Disaggregated Scheduler & Goodput.

运行验证：
  python scripts/run-labs.py --node chunked-pd-serving --mode exercise
核对参考答案：
  python scripts/run-labs.py --node chunked-pd-serving --mode solution
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServingHardware:
    peak_tflops: float = 165.0
    hbm_bw_gb_s: float = 900.0
    weight_gb: float = 16.0
    num_params: float = 8e9
    kv_bytes_per_tok: int = 128 * 1024
    num_layers: int = 32
    hidden_dim: int = 4096
    rdma_bw_gb_s: float = 50.0


def estimate_step_latency_ms(
    hw: ServingHardware,
    *,
    n_dec: int,
    n_prefill_chunk: int,
    kv_prefix_len: int = 0,
    dec_avg_ctx: int = 1024,
) -> float:
    """First-order Roofline + Attention KV memory step latency model (milliseconds).

    Combine:
      1. Linear GEMM time = max(weight_gb / hbm_bw_gb_s, 2 * num_params * total_toks / (peak_tflops * 1e12))
      2. Attention time   = max((dec_kv_bytes + prefill_kv_bytes) / (hbm_bw_gb_s * 1e9),
                                prefill_attn_flops / (peak_tflops * 1e12))
         where prefill_kv_bytes = (kv_prefix_len + n_prefill_chunk) * kv_bytes_per_tok (if n_prefill_chunk > 0 else 0)
         and prefill_attn_flops = 2 * L * 2 * d * C * (kv_prefix_len + 0.5 * C).
    Return (t_gemm_s + t_attn_s) * 1e3.
    """
    # TODO(Kata): 按 Roofline 线性层耗时 + Attention KV 访存/算力耗时之和估算单步延迟 (ms)
    raise NotImplementedError("TODO(Kata): implement estimate_step_latency_ms")


def simulate_interference(
    hw: ServingHardware,
    *,
    mode: str,
    prompt_len: int = 16384,
    n_dec: int = 8,
    decode_steps: int = 60,
    inject_step: int = 10,
    chunk_size: int = 512,
    layerwise_stream: bool = True,
) -> dict:
    """Simulate 1 long-prompt injection into `n_dec` active decode streams under 3 architectures.

    Modes:
      - "colocated": Monolithic prefill at `inject_step` blocks decode (`tpot = dt_pre + dt_dec`).
      - "chunked":   Split `prompt_len` into chunks of `chunk_size` piggybacking `n_dec` decodes;
                     accumulate `kv_tokens_read += prefill_done + c` to quantify KV re-read cost!
      - "pd_disagg": Prefill runs on separate node + KV transfer over `hw.rdma_bw_gb_s` (with optional
                     layerwise streaming hiding L-1 layers); Decode node suffers zero stall!

    Return dict with keys:
      "mode", "ttft_ms", "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms", "kv_reread_factor", "tpot_samples_ms".
    """
    # TODO(Kata): 实现 colocated / chunked / pd_disagg 三种调度仿真，统计 TTFT、TPOT P50/P95/P99 与 KV 重读倍数
    raise NotImplementedError("TODO(Kata): implement simulate_interference")


def compute_goodput(
    request_metrics: list[tuple[float, float]],
    *,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    wall_s: float,
) -> dict:
    """Compute SLO-compliant goodput from `(ttft_ms, tpot_ms)` pairs over `wall_s` seconds.

    Return dict: {"total_requests", "good_requests", "goodput_ratio", "goodput_req_s"}.
    """
    # TODO(Kata): 统计同时满足 TTFT 与 TPOT SLO 的有效请求比例与 Goodput (req/s)
    raise NotImplementedError("TODO(Kata): implement compute_goodput")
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

ServingHardware = mod.ServingHardware
estimate_step_latency_ms = mod.estimate_step_latency_ms
simulate_interference = mod.simulate_interference
compute_goodput = mod.compute_goodput


class TestChunkedAndPDServing(unittest.TestCase):
    def test_step_latency_piggybacking_free_decode_bandwidth(self):
        hw = ServingHardware()
        # 512-token prefill alone vs 512-token prefill + 8 decode tokens: weight read is amortized!
        t_pre_only = estimate_step_latency_ms(hw, n_dec=0, n_prefill_chunk=512, kv_prefix_len=0)
        t_dec_only = estimate_step_latency_ms(hw, n_dec=8, n_prefill_chunk=0)
        t_piggy = estimate_step_latency_ms(hw, n_dec=8, n_prefill_chunk=512, kv_prefix_len=0)
        self.assertLess(t_piggy, t_pre_only + t_dec_only)

    def test_colocated_vs_chunked_vs_pd_p99_tpot_and_kv_reread(self):
        hw = ServingHardware()
        colo = simulate_interference(hw, mode="colocated", prompt_len=16384, n_dec=8, decode_steps=60)
        chunk = simulate_interference(hw, mode="chunked", prompt_len=16384, n_dec=8, decode_steps=60, chunk_size=1024)
        pd_stream = simulate_interference(hw, mode="pd_disagg", prompt_len=16384, n_dec=8, decode_steps=60, layerwise_stream=True)
        pd_block = simulate_interference(hw, mode="pd_disagg", prompt_len=16384, n_dec=8, decode_steps=60, layerwise_stream=False)

        # Ordering of P99 TPOT: PD Disagg < Chunked << Colocated
        self.assertLess(pd_stream["tpot_p99_ms"], chunk["tpot_p99_ms"])
        self.assertLess(chunk["tpot_p99_ms"], colo["tpot_p99_ms"] * 0.25)

        # Layerwise RDMA streaming reduces PD TTFT vs blocking transfer
        self.assertLess(pd_stream["ttft_ms"], pd_block["ttft_ms"])

        # Chunked prefill with K=16 chunks has KV re-read factor (K+1)/2 = 8.5x
        self.assertAlmostEqual(chunk["kv_reread_factor"], 8.5, places=4)
        self.assertAlmostEqual(colo["kv_reread_factor"], 1.0, places=4)

    def test_goodput_calculation(self):
        # 5 requests: 3 pass both SLOs, 1 fails TTFT, 1 fails TPOT
        metrics = [(400.0, 25.0), (800.0, 45.0), (1500.0, 20.0), (300.0, 90.0), (950.0, 49.0)]
        gp = compute_goodput(metrics, slo_ttft_ms=1000.0, slo_tpot_ms=50.0, wall_s=2.0)
        self.assertEqual(gp["good_requests"], 3)
        self.assertAlmostEqual(gp["goodput_ratio"], 0.6, places=6)
        self.assertAlmostEqual(gp["goodput_req_s"], 1.5, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Generation Stall & Over-Chunked KV Re-read Explosion."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import ServingHardware, simulate_interference


def drill_1_colocated_generation_stall_vs_chunked_and_pd() -> None:
    """Fault 1: Monolithic 16K prefill stalls online decode users by >10x on P99 TPOT."""
    print("=== Drill 1: 传统混部 16K 长 Prompt 注入触发严重 Generation Stall ===")
    hw = ServingHardware()
    colo = simulate_interference(hw, mode="colocated", prompt_len=16384, n_dec=8, decode_steps=60)
    chunk = simulate_interference(hw, mode="chunked", prompt_len=16384, n_dec=8, decode_steps=60, chunk_size=1024)
    pd = simulate_interference(hw, mode="pd_disagg", prompt_len=16384, n_dec=8, decode_steps=60, layerwise_stream=True)

    for rep in (colo, chunk, pd):
        print(f"  [{rep['mode']:9s}] TTFT={rep['ttft_ms']:7.1f} ms | TPOT P50={rep['tpot_p50_ms']:5.1f} ms | P99={rep['tpot_p99_ms']:7.1f} ms | KV_reread={rep['kv_reread_factor']:.1f}x")
    assert colo["tpot_p99_ms"] > 5.0 * chunk["tpot_p99_ms"]
    assert pd["tpot_p99_ms"] < chunk["tpot_p99_ms"]
    print("  [根治] 单机开启 Chunked Prefill 压平 P99 TPOT；大规模严 SLO 集群采用 PD 分离 + 逐层 RDMA 流水。\n")


def drill_2_over_chunking_quadratic_kv_reread_degrades_ttft() -> None:
    """Fault 2: Setting chunk_size=64 (too tiny, < T*) causes quadratic KV cache re-reads and ruins TTFT."""
    print("=== Drill 2: Chunk 切得过碎 (C=64 < T*) 引发二次 KV 重复读反噬 TTFT ===")
    hw = ServingHardware()
    sweet = simulate_interference(hw, mode="chunked", prompt_len=16384, n_dec=8, decode_steps=300, chunk_size=1024)
    tiny = simulate_interference(hw, mode="chunked", prompt_len=16384, n_dec=8, decode_steps=300, chunk_size=64)

    print(f"  [甜点 Chunk=1024] TTFT={sweet['ttft_ms']:7.1f} ms | KV 重复读={sweet['kv_reread_factor']:5.1f}x")
    print(f"  [过碎 Chunk=64  ] TTFT={tiny['ttft_ms']:7.1f} ms | KV 重复读={tiny['kv_reread_factor']:5.1f}x (TTFT 恶化 {tiny['ttft_ms']/sweet['ttft_ms']:.2f}x!)")
    assert tiny["kv_reread_factor"] > 10.0 * sweet["kv_reread_factor"]
    assert tiny["ttft_ms"] > 2.0 * sweet["ttft_ms"]
    print("  [根治] Chunk 预算 C 必须高于硬件 Roofline 拐点 T*，工业界甜点通常落在 [512, 2048]。\n")


if __name__ == "__main__":
    drill_1_colocated_generation_stall_vs_chunked_and_pd()
    drill_2_over_chunking_quadratic_kv_reread_degrades_ttft()
    print("All Chunked Prefill & PD Disaggregation fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Colocated vs Chunked Prefill vs PD-Disaggregated Scheduler & Goodput."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ServingHardware:
    peak_tflops: float = 165.0           # Effective dense BF16 TFLOPS (e.g., RTX 4090)
    hbm_bw_gb_s: float = 900.0           # Effective HBM/GDDR bandwidth (GB/s)
    weight_gb: float = 16.0              # Model weight footprint (GB), e.g., 8B BF16
    num_params: float = 8e9
    kv_bytes_per_tok: int = 128 * 1024   # Llama-3-8B: 128 KiB/tok
    num_layers: int = 32
    hidden_dim: int = 4096
    rdma_bw_gb_s: float = 50.0           # 400G IB RDMA unidirectional (~50 GB/s)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (q / 100.0) * (len(xs) - 1)
    lo = int(pos)
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def estimate_step_latency_ms(
    hw: ServingHardware,
    *,
    n_dec: int,
    n_prefill_chunk: int,
    kv_prefix_len: int = 0,
    dec_avg_ctx: int = 1024,
) -> float:
    """First-order Roofline + Attention KV memory step latency model (milliseconds)."""
    total_toks = n_dec + n_prefill_chunk
    if total_toks == 0:
        return 0.0
    gemm_mem_s = hw.weight_gb / hw.hbm_bw_gb_s
    gemm_comp_s = (2.0 * hw.num_params * total_toks) / (hw.peak_tflops * 1e12)
    t_gemm_s = max(gemm_mem_s, gemm_comp_s)

    dec_kv_bytes = n_dec * dec_avg_ctx * hw.kv_bytes_per_tok
    prefill_kv_bytes = (kv_prefix_len + n_prefill_chunk) * hw.kv_bytes_per_tok if n_prefill_chunk > 0 else 0
    prefill_attn_flops = (
        2.0 * hw.num_layers * 2.0 * hw.hidden_dim * n_prefill_chunk * (kv_prefix_len + 0.5 * n_prefill_chunk)
    )
    t_attn_s = max(
        (dec_kv_bytes + prefill_kv_bytes) / (hw.hbm_bw_gb_s * 1e9),
        prefill_attn_flops / (hw.peak_tflops * 1e12),
    )
    return (t_gemm_s + t_attn_s) * 1e3


def simulate_interference(
    hw: ServingHardware,
    *,
    mode: str,
    prompt_len: int = 16384,
    n_dec: int = 8,
    decode_steps: int = 60,
    inject_step: int = 10,
    chunk_size: int = 512,
    layerwise_stream: bool = True,
) -> dict:
    """Simulate 1 long-prompt injection into `n_dec` active decode streams under 3 architectures.

    Modes:
      - "colocated": Monolithic prefill stalls all decode streams for the full prefill duration.
      - "chunked":   Prefill split into `chunk_size` piggybacking `n_dec` decode tokens each step.
      - "pd_disagg": Dedicated Prefill node computes prompt + transfers KV over RDMA (layerwise
                     pipelining hides all but last layer when transfer <= compute); Decode node
                     runs uninterrupted with zero TPOT stall!
    """
    tpot_samples: list[float] = []
    ttft_ms = 0.0
    kv_tokens_read = 0

    if mode == "colocated":
        for step in range(decode_steps):
            dt_dec = estimate_step_latency_ms(hw, n_dec=n_dec, n_prefill_chunk=0)
            if step == inject_step:
                dt_pre = estimate_step_latency_ms(hw, n_dec=0, n_prefill_chunk=prompt_len, kv_prefix_len=0)
                ttft_ms = dt_pre
                kv_tokens_read = prompt_len
                tpot_samples.append(dt_pre + dt_dec)
            else:
                tpot_samples.append(dt_dec)
    elif mode == "chunked":
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        prefill_done = 0
        for step in range(decode_steps):
            if step >= inject_step and prefill_done < prompt_len:
                c = min(chunk_size, prompt_len - prefill_done)
                dt = estimate_step_latency_ms(hw, n_dec=n_dec, n_prefill_chunk=c, kv_prefix_len=prefill_done)
                ttft_ms += dt
                kv_tokens_read += prefill_done + c
                prefill_done += c
                tpot_samples.append(dt)
            else:
                dt_dec = estimate_step_latency_ms(hw, n_dec=n_dec, n_prefill_chunk=0)
                tpot_samples.append(dt_dec)
    elif mode == "pd_disagg":
        # Prefill runs on separate node; Decode node sees zero stall!
        dt_pre = estimate_step_latency_ms(hw, n_dec=0, n_prefill_chunk=prompt_len, kv_prefix_len=0)
        kv_total_bytes = prompt_len * hw.kv_bytes_per_tok
        xfer_total_ms = (kv_total_bytes / (hw.rdma_bw_gb_s * 1e9)) * 1e3
        if layerwise_stream:
            # Layer-wise async RDMA overlaps layers 0..L-2 with compute; exposes only max(compute, xfer_tail)
            per_layer_pre = dt_pre / hw.num_layers
            per_layer_xfer = xfer_total_ms / hw.num_layers
            exposed_xfer_ms = (
                per_layer_xfer
                if per_layer_xfer <= per_layer_pre
                else xfer_total_ms - (hw.num_layers - 1) * per_layer_pre
            )
            ttft_ms = dt_pre + max(0.0, exposed_xfer_ms)
        else:
            ttft_ms = dt_pre + xfer_total_ms
        kv_tokens_read = prompt_len
        dt_dec = estimate_step_latency_ms(hw, n_dec=n_dec, n_prefill_chunk=0)
        tpot_samples = [dt_dec for _ in range(decode_steps)]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return {
        "mode": mode,
        "ttft_ms": ttft_ms,
        "tpot_p50_ms": _percentile(tpot_samples, 50),
        "tpot_p95_ms": _percentile(tpot_samples, 95),
        "tpot_p99_ms": _percentile(tpot_samples, 99),
        "kv_reread_factor": kv_tokens_read / max(1, prompt_len),
        "tpot_samples_ms": tpot_samples,
    }


def compute_goodput(
    request_metrics: list[tuple[float, float]],
    *,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    wall_s: float,
) -> dict:
    """Compute SLO-compliant goodput from a list of `(ttft_ms, tpot_ms)` pairs over `wall_s` seconds."""
    total = len(request_metrics)
    good = sum(1 for ttft, tpot in request_metrics if ttft <= slo_ttft_ms and tpot <= slo_tpot_ms)
    return {
        "total_requests": total,
        "good_requests": good,
        "goodput_ratio": good / max(1, total),
        "goodput_req_s": good / max(1e-9, wall_s),
    }
```

</details>
