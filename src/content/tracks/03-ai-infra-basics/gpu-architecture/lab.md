---
noteTitle: 动手实验代码
order: 1
---

# GPU 架构与存储层次 · 动手实验代码

## Lab Kata · GPU SM 占用率、128B 合并访存与分块流量模型 (`gpu-architecture`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，无需 GPU 即可精确推演硬件微架构账本）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node gpu-architecture --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `calculate_sm_occupancy`：基于寄存器 / Shared Memory / Warp / Block 上限的四木桶 Occupancy 计算器；
   - `count_warp_memory_transactions`：统计 32 线程 Warp 的 128B Cache Line 与 32B Sector 事务数及合并效率；
   - `tiling_hbm_traffic_report`：验证 $T \times T$ SRAM 分块将 GEMM 片外流量精确压缩 $T$ 倍；
   - `littles_law_bytes_in_flight`：用 Little's Law 核算打满 HBM 带宽所需的在途字节数与并发事务数。
3. **跑绿灯**：`python scripts/run-labs.py --node gpu-architecture`
4. **故障注入演练**：`python scripts/run-labs.py --node gpu-architecture --mode bugs`（复现寄存器膨胀 Occupancy 断崖与跨步访存 8× 带宽暴跌）
5. **参考答案**：`python scripts/run-labs.py --node gpu-architecture --mode solution`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): GPU SM Occupancy, 128B Coalescing Counter & Tiling HBM Traffic.

运行验证：
  python scripts/run-labs.py --node gpu-architecture --mode exercise
核对参考答案：
  python scripts/run-labs.py --node gpu-architecture --mode solution
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUArchSpec:
    name: str
    num_sms: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    regs_per_sm: int = 65536
    smem_bytes_per_sm: int = 167936
    warp_size: int = 32


def calculate_sm_occupancy(
    arch: GPUArchSpec,
    *,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes_per_block: int,
) -> dict:
    """Compute active blocks/SM, active warps/SM, occupancy ratio, and limiting resource.

    Four hardware constraints per SM:
      - "max_blocks": arch.max_blocks_per_sm
      - "warps": arch.max_warps_per_sm // ceil(threads_per_block / arch.warp_size)
      - "registers": arch.regs_per_sm // max(1, regs_per_thread * threads_per_block)
      - "shared_memory": arch.smem_bytes_per_sm // smem_bytes_per_block (or max_blocks_per_sm if 0)

    Return dict with keys:
      "active_blocks_per_sm", "active_warps_per_sm", "occupancy", "limiter", "limits".
    """
    # TODO(Kata): 按四项硬件约束取短板最小值，返回活跃 Block/Warp 数、Occupancy 与瓶颈资源名称
    raise NotImplementedError("TODO(Kata): implement calculate_sm_occupancy")


def count_warp_memory_transactions(
    byte_addresses: list[int],
    *,
    elem_bytes: int = 4,
    cache_line_bytes: int = 128,
    sector_bytes: int = 32,
) -> dict:
    """Count distinct 128B cache lines and 32B sectors touched by a warp's byte addresses.

    For each address `addr` covering `[addr, addr + elem_bytes - 1]`, collect all touched
    128B cache-line indices (`pos // cache_line_bytes`) and 32B sector indices (`pos // sector_bytes`).
    Return dict with:
      "requested_bytes", "cache_lines_128b", "sectors_32b", "transferred_bytes", "efficiency".
    """
    # TODO(Kata): 统计 Warp 内全部线程命中的不同 128B Cache Line 与 32B Sector 数量及带宽利用率
    raise NotImplementedError("TODO(Kata): implement count_warp_memory_transactions")


def tiling_hbm_traffic_report(
    m: int,
    n: int,
    k: int,
    *,
    tile_size: int,
    elem_bytes: int = 4,
) -> dict:
    """Compare global HBM read bytes for naive scalar GEMM vs square `tile_size` SRAM-tiled GEMM.

    - Naive GEMM reads 2 * M * N * K * elem_bytes.
    - Tiled GEMM with ceil(M/T) x ceil(N/T) output tiles reads (ceil(N/T)*M*K + ceil(M/T)*K*N) * elem_bytes.
    Return dict with: "naive_read_bytes", "tiled_read_bytes", "reduction_factor".
    """
    # TODO(Kata): 核算 Naive GEMM vs 分块 SRAM Tiled GEMM 的 HBM 读字节数与流量缩减倍数
    raise NotImplementedError("TODO(Kata): implement tiling_hbm_traffic_report")


def littles_law_bytes_in_flight(hbm_bw_gb_s: float, hbm_latency_ns: float, num_sms: int) -> dict:
    """Little's Law: compute total bytes in flight, per-SM bytes, and ceil(per_sm_bytes / 128) transactions."""
    # TODO(Kata): 用 Little's Law (BW * Latency) 推算全卡与单 SM 在途字节数及所需 128B 并发事务数
    raise NotImplementedError("TODO(Kata): implement littles_law_bytes_in_flight")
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

GPUArchSpec = mod.GPUArchSpec
calculate_sm_occupancy = mod.calculate_sm_occupancy
count_warp_memory_transactions = mod.count_warp_memory_transactions
tiling_hbm_traffic_report = mod.tiling_hbm_traffic_report
littles_law_bytes_in_flight = mod.littles_law_bytes_in_flight


class TestGPUArchitecture(unittest.TestCase):
    def test_sm_occupancy_register_and_smem_limiters(self):
        a100 = GPUArchSpec("A100", num_sms=108, max_warps_per_sm=64, max_blocks_per_sm=32, regs_per_sm=65536, smem_bytes_per_sm=164 * 1024)
        # 128 regs/thread * 256 threads = 32768 regs/block -> 2 blocks/SM -> 16 warps -> 25%
        res_reg = calculate_sm_occupancy(a100, threads_per_block=256, regs_per_thread=128, smem_bytes_per_block=16 * 1024)
        self.assertEqual(res_reg["active_blocks_per_sm"], 2)
        self.assertEqual(res_reg["active_warps_per_sm"], 16)
        self.assertAlmostEqual(res_reg["occupancy"], 0.25, places=6)
        self.assertEqual(res_reg["limiter"], "registers")

        # 64 KiB SMEM/block on 164 KiB SM -> 2 blocks/SM limited by shared_memory
        res_smem = calculate_sm_occupancy(a100, threads_per_block=256, regs_per_thread=32, smem_bytes_per_block=64 * 1024)
        self.assertEqual(res_smem["active_blocks_per_sm"], 2)
        self.assertEqual(res_smem["limiter"], "shared_memory")

    def test_coalesced_vs_strided_and_misaligned_transactions(self):
        # Coalesced: 32 threads x 4B starting at 0 -> 1 x 128B line, 4 x 32B sectors, 100% eff
        coal = count_warp_memory_transactions([i * 4 for i in range(32)], elem_bytes=4)
        self.assertEqual(coal["cache_lines_128b"], 1)
        self.assertEqual(coal["sectors_32b"], 4)
        self.assertAlmostEqual(coal["efficiency"], 1.0, places=6)

        # Misaligned by 4 bytes: spans 2 cache lines and 5 sectors (80% eff)
        mis = count_warp_memory_transactions([4 + i * 4 for i in range(32)], elem_bytes=4)
        self.assertEqual(mis["cache_lines_128b"], 2)
        self.assertEqual(mis["sectors_32b"], 5)
        self.assertAlmostEqual(mis["efficiency"], 128.0 / 160.0, places=6)

        # Stride 64 floats (256B): 32 separate 128B lines and 32 sectors -> 12.5% eff
        strided = count_warp_memory_transactions([i * 256 for i in range(32)], elem_bytes=4)
        self.assertEqual(strided["cache_lines_128b"], 32)
        self.assertEqual(strided["sectors_32b"], 32)
        self.assertAlmostEqual(strided["efficiency"], 0.125, places=6)

    def test_tiling_hbm_traffic_reduction_equals_tile_size(self):
        rep = tiling_hbm_traffic_report(1024, 1024, 1024, tile_size=32, elem_bytes=4)
        self.assertAlmostEqual(rep["reduction_factor"], 32.0, places=6)
        self.assertEqual(rep["naive_read_bytes"], 2 * (1024**3) * 4)
        self.assertEqual(rep["tiled_read_bytes"], rep["naive_read_bytes"] // 32)

    def test_littles_law_a100_bytes_in_flight(self):
        rep = littles_law_bytes_in_flight(hbm_bw_gb_s=2039.0, hbm_latency_ns=400.0, num_sms=108)
        self.assertAlmostEqual(rep["total_bytes_in_flight"], 815600.0, places=1)
        self.assertAlmostEqual(rep["bytes_per_sm"], 815600.0 / 108.0, places=2)
        self.assertEqual(rep["transactions_128b_per_sm"], 59)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: GPU Register Occupancy Cliff & Uncoalesced Strided Memory."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import GPUArchSpec, calculate_sm_occupancy, count_warp_memory_transactions


def drill_1_register_bloat_occupancy_cliff() -> None:
    """Fault 1: Increasing regs_per_thread from 32 to 128 slashes SM occupancy from 100% to 25%."""
    print("=== Drill 1: 单线程寄存器膨胀引发 SM Occupancy 断崖式暴跌 ===")
    a100 = GPUArchSpec("A100", num_sms=108, max_warps_per_sm=64, max_blocks_per_sm=32)
    lean = calculate_sm_occupancy(a100, threads_per_block=256, regs_per_thread=32, smem_bytes_per_block=16384)
    bloated = calculate_sm_occupancy(a100, threads_per_block=256, regs_per_thread=128, smem_bytes_per_block=16384)

    print(f"  [32 regs/thread ] active_warps={lean['active_warps_per_sm']:>2}/64 | occupancy={lean['occupancy']*100:5.1f}% | limiter={lean['limiter']}")
    print(f"  [128 regs/thread] active_warps={bloated['active_warps_per_sm']:>2}/64 | occupancy={bloated['occupancy']*100:5.1f}% | limiter={bloated['limiter']}")
    assert lean["occupancy"] == 1.0
    assert bloated["occupancy"] == 0.25 and bloated["limiter"] == "registers"
    print("  [根治] 用 --ptxas-options=-v / ncu 检查每线程寄存器数；带宽受限算子需控寄存器保延迟隐藏。\n")


def drill_2_strided_access_destroys_hbm_bandwidth() -> None:
    """Fault 2: Column-strided warp access turns 1 coalesced 128B load into 32 separate transactions (12.5% eff)."""
    print("=== Drill 2: 跨步访存破坏 128B 合并事务导致有效带宽暴跌 8x ===")
    coalesced_addrs = [tid * 4 for tid in range(32)]
    strided_addrs = [tid * 4096 * 4 for tid in range(32)]  # Row stride = 4096 floats

    good = count_warp_memory_transactions(coalesced_addrs, elem_bytes=4)
    bad = count_warp_memory_transactions(strided_addrs, elem_bytes=4)
    print(f"  [连续合并访存] 128B lines={good['cache_lines_128b']:>2} | 32B sectors={good['sectors_32b']:>2} | eff={good['efficiency']*100:5.1f}%")
    print(f"  [跨行步长访存] 128B lines={bad['cache_lines_128b']:>2} | 32B sectors={bad['sectors_32b']:>2} | eff={bad['efficiency']*100:5.1f}% (7/8 带宽纯浪费!)")
    assert good["cache_lines_128b"] == 1 and abs(good["efficiency"] - 1.0) < 1e-9
    assert bad["cache_lines_128b"] == 32 and abs(bad["efficiency"] - 0.125) < 1e-9
    print("  [根治] 永远让 threadIdx.x (lane_id) 映射最内层连续内存维，或先协作转置进 Shared Memory。\n")


if __name__ == "__main__":
    drill_1_register_bloat_occupancy_cliff()
    drill_2_strided_access_destroys_hbm_bandwidth()
    print("All GPU Architecture fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): GPU SM Occupancy, 128B Coalescing Counter & Tiling HBM Traffic."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUArchSpec:
    name: str
    num_sms: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    regs_per_sm: int = 65536          # 256 KB = 65536 x 32-bit regs
    smem_bytes_per_sm: int = 167936   # e.g. A100 164 KiB
    warp_size: int = 32


def calculate_sm_occupancy(
    arch: GPUArchSpec,
    *,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes_per_block: int,
) -> dict:
    """Compute active blocks/SM, active warps/SM, occupancy ratio, and limiting resource."""
    warps_per_block = math.ceil(threads_per_block / arch.warp_size)
    lim_blocks = arch.max_blocks_per_sm
    lim_warps = arch.max_warps_per_sm // warps_per_block
    lim_regs = arch.regs_per_sm // max(1, regs_per_thread * threads_per_block)
    lim_smem = (
        arch.smem_bytes_per_sm // smem_bytes_per_block
        if smem_bytes_per_block > 0
        else arch.max_blocks_per_sm
    )

    limits = {
        "max_blocks": lim_blocks,
        "warps": lim_warps,
        "registers": lim_regs,
        "shared_memory": lim_smem,
    }
    active_blocks = min(limits.values())
    active_warps = active_blocks * warps_per_block
    occupancy = active_warps / arch.max_warps_per_sm
    limiter = min(limits, key=lambda k: limits[k])
    return {
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "occupancy": occupancy,
        "limiter": limiter,
        "limits": limits,
    }


def count_warp_memory_transactions(
    byte_addresses: list[int],
    *,
    elem_bytes: int = 4,
    cache_line_bytes: int = 128,
    sector_bytes: int = 32,
) -> dict:
    """Count 128B cache-line & 32B sector transactions for a 32-thread warp load.

    Returns dict with:
      - requested_bytes: len(byte_addresses) * elem_bytes
      - cache_lines_128b: distinct 128B aligned lines touched
      - sectors_32b: distinct 32B aligned sectors touched
      - transferred_bytes: sectors_32b * sector_bytes
      - efficiency: requested_bytes / transferred_bytes
    """
    lines: set[int] = set()
    sectors: set[int] = set()
    for addr in byte_addresses:
        start = addr
        end = addr + elem_bytes - 1
        for line_id in range(start // cache_line_bytes, end // cache_line_bytes + 1):
            lines.add(line_id)
        for sec_id in range(start // sector_bytes, end // sector_bytes + 1):
            sectors.add(sec_id)

    requested = len(byte_addresses) * elem_bytes
    transferred = len(sectors) * sector_bytes
    efficiency = requested / max(1, transferred)
    return {
        "requested_bytes": requested,
        "cache_lines_128b": len(lines),
        "sectors_32b": len(sectors),
        "transferred_bytes": transferred,
        "efficiency": efficiency,
    }


def tiling_hbm_traffic_report(
    m: int,
    n: int,
    k: int,
    *,
    tile_size: int,
    elem_bytes: int = 4,
) -> dict:
    """Compare global HBM read traffic for naive scalar GEMM vs square `tile_size` SRAM-tiled GEMM.

    - Naive GEMM: each of M*N output elements reads K elements of A and K elements of B -> 2*M*N*K*elem_bytes.
    - Tiled GEMM (BM=BN=BK=tile_size): each output tile loads (M/T)*(N/T) blocks, each loading K/T tiles
      of A (T*T) and B (T*T) -> total reads = (M*K*(N/T) + K*N*(M/T))*elem_bytes = (2*M*N*K/T)*elem_bytes.
      (Uses exact ceil(N/T) and ceil(M/T) for non-divisible shapes.)
    """
    naive_read_bytes = 2 * m * n * k * elem_bytes
    tiles_m = math.ceil(m / tile_size)
    tiles_n = math.ceil(n / tile_size)
    # Each column of output tiles re-reads A once; each row of output tiles re-reads B once
    tiled_read_bytes = (tiles_n * m * k + tiles_m * k * n) * elem_bytes
    reduction_factor = naive_read_bytes / max(1, tiled_read_bytes)
    return {
        "naive_read_bytes": naive_read_bytes,
        "tiled_read_bytes": tiled_read_bytes,
        "reduction_factor": reduction_factor,
    }


def littles_law_bytes_in_flight(hbm_bw_gb_s: float, hbm_latency_ns: float, num_sms: int) -> dict:
    """Little's Law: total bytes in flight = BW * Latency, plus per-SM bytes and 128B transactions."""
    total_bytes = hbm_bw_gb_s * hbm_latency_ns  # (1e9 B/s) * (1e-9 s) = B
    per_sm_bytes = total_bytes / num_sms
    txns_per_sm = math.ceil(per_sm_bytes / 128.0)
    return {
        "total_bytes_in_flight": total_bytes,
        "bytes_per_sm": per_sm_bytes,
        "transactions_128b_per_sm": txns_per_sm,
    }
```

</details>
