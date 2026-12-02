---
noteTitle: 动手实验代码
order: 1
---

# CUDA 归约与 GEMM · 动手实验代码

## Lab Kata · Shared-Memory Tiled GEMM、32-Bank 冲突检测与并行树形归约 (`cuda-gemm-opt`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，零 NVCC 编译门槛即可精确验证分块 GEMM 复用倍数、32-Bank 冲突与树形归约）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node cuda-gemm-opt --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `tiled_gemm_forward`：支持任意非整除 $(M, N, K)$ 的 Shared-Memory Tiled GEMM 与全局访存复用计数；
   - `count_smem_bank_conflicts` & `analyze_smem_column_access`：验证 32-Bank 广播规则与 `tile[32][32]` (32-way) vs `tile[32][33]` (0 冲突)；
   - `parallel_tree_reduce_sum`：顺序寻址并行树形归约（$O(\log_2 N)$ 步）。
3. **跑绿灯**：`python scripts/run-labs.py --node cuda-gemm-opt`
4. **故障注入演练**：`python scripts/run-labs.py --node cuda-gemm-opt --mode bugs`（复现 32-way Bank Conflict 与分块越界脏值污染）
5. **参考答案**：`python scripts/run-labs.py --node cuda-gemm-opt --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Shared-Memory Tiled GEMM, 32-Bank Conflict Counter & Tree Reduction.

运行验证：
  python scripts/run-labs.py --node cuda-gemm-opt --mode exercise
核对参考答案：
  python scripts/run-labs.py --node cuda-gemm-opt --mode solution
"""

from __future__ import annotations

import torch


def tiled_gemm_forward(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
) -> tuple[torch.Tensor, dict]:
    """Explicit Shared-Memory Tiled GEMM (C = A @ B) with boundary guards & global-read counter.

    Requirements:
      - Support arbitrary M, N, K (not necessarily multiples of block_m/block_n/block_k).
      - Loop outer tiles (i0, j0) and inner K tiles k0; accumulate in FP32 and cast back to a.dtype.
      - Track total elements loaded from global memory (`tiled_global_elems_read`), compare with
        naive scalar GEMM (`naive_global_elems_read = 2 * M * N * K`), and return `(C, stats)`
        with keys: "naive_global_elems_read", "tiled_global_elems_read", "reuse_factor", "smem_tiles_loaded".
    """
    # TODO(Kata): 实现支持任意边界的 3D 分块 Shared-Memory Tiled GEMM 并统计全局访存复用倍数
    raise NotImplementedError("TODO(Kata): implement tiled_gemm_forward")


def count_smem_bank_conflicts(word_addresses: list[int], *, num_banks: int = 32) -> dict:
    """Count Shared Memory bank conflict degree for a 32-thread warp access.

    Hardware rules (32 banks, 4-byte word stride):
      - `bank = word_addr % num_banks`.
      - Identical word addresses hitting the same bank use hardware broadcast (count as 1 unique word!).
      - `max_way` = max number of DISTINCT word addresses mapped to any single bank.
      - Return dict: {"max_way", "conflict_free" (max_way <= 1), "extra_serialized_txns" (max(0, max_way-1)), "active_banks"}.
    """
    # TODO(Kata): 按 bank = word_addr % num_banks 统计每个 Bank 命中的唯一字地址数（注意广播不算冲突）
    raise NotImplementedError("TODO(Kata): implement count_smem_bank_conflicts")


def analyze_smem_column_access(tile_rows: int = 32, tile_cols: int = 32, *, col_padding: int = 0) -> dict:
    """Analyze bank conflicts when 32 threads read column 0 (`smem[tx][0]`) of a [tile_rows][tile_cols + col_padding] tile.

    Must return count_smem_bank_conflicts(...) plus key `"stride": tile_cols + col_padding`.
    """
    # TODO(Kata): 构造列访问字偏移 [tx * (tile_cols + col_padding) for tx in range(min(32, tile_rows))] 并调用冲突统计
    raise NotImplementedError("TODO(Kata): implement analyze_smem_column_access")


def parallel_tree_reduce_sum(values: list[float]) -> tuple[float, int]:
    """Simulate sequential-addressing parallel tree reduction returning (total_sum, num_tree_steps).

    Pad to next power-of-2 with 0.0, halve stride `s = size // 2, size // 4, ..., 1`,
    summing `buf[tid] += buf[tid + s]` for `tid in range(s)`.
    """
    # TODO(Kata): 实现顺序寻址并行树形归约，返回 (总和, 树形归约步数 ceil(log2(N)))
    raise NotImplementedError("TODO(Kata): implement parallel_tree_reduce_sum")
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

tiled_gemm_forward = mod.tiled_gemm_forward
count_smem_bank_conflicts = mod.count_smem_bank_conflicts
analyze_smem_column_access = mod.analyze_smem_column_access
parallel_tree_reduce_sum = mod.parallel_tree_reduce_sum


class TestCudaGemmOpt(unittest.TestCase):
    def test_tiled_gemm_non_multiple_shapes_and_global_reuse(self):
        torch.manual_seed(42)
        a = torch.randn(53, 67)
        b = torch.randn(67, 41)
        out, stats = tiled_gemm_forward(a, b, block_m=16, block_n=16, block_k=16)
        self.assertTrue(torch.allclose(out, a @ b, atol=1e-4, rtol=1e-4))
        self.assertGreater(stats["reuse_factor"], 10.0)

        # Exact divisible square case: 64x64 with tile=16 -> exact 16x global read reduction
        a2 = torch.randn(64, 64)
        b2 = torch.randn(64, 64)
        out2, stats2 = tiled_gemm_forward(a2, b2, block_m=16, block_n=16, block_k=16)
        self.assertTrue(torch.allclose(out2, a2 @ b2, atol=1e-4, rtol=1e-4))
        self.assertAlmostEqual(stats2["reuse_factor"], 16.0, places=5)

    def test_32_bank_conflict_elimination_and_broadcast_rule(self):
        # Naive smem[tx][0] with stride=32 -> 32-way conflict
        naive = analyze_smem_column_access(32, 32, col_padding=0)
        self.assertEqual(naive["max_way"], 32)
        self.assertFalse(naive["conflict_free"])

        # +1 padded smem[tx][0] with stride=33 -> 0 conflict (1-way across all 32 banks)
        padded = analyze_smem_column_access(32, 32, col_padding=1)
        self.assertEqual(padded["max_way"], 1)
        self.assertTrue(padded["conflict_free"])
        self.assertEqual(padded["active_banks"], 32)

        # Broadcast: all 32 threads reading the EXACT same word address 7 -> 1-way conflict-free!
        bcast = count_smem_bank_conflicts([7] * 32, num_banks=32)
        self.assertEqual(bcast["max_way"], 1)
        self.assertTrue(bcast["conflict_free"])

    def test_parallel_tree_reduce_sum_exact_and_log2_steps(self):
        vals = [float(i) for i in range(1, 101)]  # 100 elements -> ceil(log2(100)) = 7 steps
        total, steps = parallel_tree_reduce_sum(vals)
        self.assertAlmostEqual(total, 5050.0, places=5)
        self.assertEqual(steps, 7)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: 32-Way Shared Memory Bank Conflict & Missing Tile Bounds."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import analyze_smem_column_access, tiled_gemm_forward


def drill_1_32way_smem_bank_conflict_vs_plus1_padding() -> None:
    """Fault 1: Unpadded __shared__ float tile[32][32] suffers worst-case 32-way bank conflict on column reads."""
    print("=== Drill 1: 未加 +1 Padding 导致 Shared Memory 列读取 32-way Bank Conflict ===")
    naive = analyze_smem_column_access(tile_rows=32, tile_cols=32, col_padding=0)
    padded = analyze_smem_column_access(tile_rows=32, tile_cols=32, col_padding=1)

    print(f"  [tile[32][32] 无 Padding] stride={naive['stride']} -> max_way={naive['max_way']:>2}-way 冲突 | 额外串行事务={naive['extra_serialized_txns']} (带宽跌至 1/32!)")
    print(f"  [tile[32][33] +1 Padding] stride={padded['stride']} -> max_way={padded['max_way']:>2}-way (无冲突!) | active_banks={padded['active_banks']}/32")
    assert naive["max_way"] == 32 and not naive["conflict_free"]
    assert padded["max_way"] == 1 and padded["conflict_free"]
    print("  [根治] 声明 tile[32][33]（gcd(33,32)=1）或使用 CUTLASS XOR Swizzle 彻底打散 Bank 映射。\n")


def drill_2_forgetting_tile_zero_guard_corrupts_tail_gemm() -> None:
    """Fault 2: Reading garbage into unguarded tail tiles on non-multiple K silently corrupts C."""
    print("=== Drill 2: 非整除尺寸分块 GEMM 漏写越界零填充守卫导致末尾块输出污染 ===")
    torch.manual_seed(0)
    m, k, n = 20, 22, 18  # Not multiples of block_k=16!
    a = torch.randn(m, k)
    b = torch.randn(k, n)
    ref, _ = tiled_gemm_forward(a, b, block_m=16, block_n=16, block_k=16)

    # Simulate dirty shared memory buffer where out-of-bounds K lanes retain garbage 10.0 instead of 0.0
    a_dirty = torch.cat([a, torch.full((m, 10), 10.0)], dim=1)
    b_dirty = torch.cat([b, torch.full((10, n), 10.0)], dim=0)
    bad_c, _ = tiled_gemm_forward(a_dirty, b_dirty, block_m=16, block_n=16, block_k=16)
    err = (bad_c - ref).abs().max().item()

    print(f"  正确边界守卫 max_err vs A@B = {(ref - a @ b).abs().max().item():.2e}")
    print(f"  越界槽位未填 0.0 导致误差   = {err:.1f} (脏 Shared Memory 垃圾值混入内积!)")
    assert (ref - a @ b).abs().max().item() < 1e-4
    assert err > 500.0
    print("  [根治] 协作加载瓦片时用条件三目运算符对越界位显式写 0.0，切忌把 __syncthreads() 放进 if 分支。\n")


if __name__ == "__main__":
    drill_1_32way_smem_bank_conflict_vs_plus1_padding()
    drill_2_forgetting_tile_zero_guard_corrupts_tail_gemm()
    print("All CUDA GEMM Opt fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Shared-Memory Tiled GEMM, 32-Bank Conflict Counter & Tree Reduction."""

from __future__ import annotations

import math
from collections import Counter
import torch


def tiled_gemm_forward(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
) -> tuple[torch.Tensor, dict]:
    """Explicit Shared-Memory Tiled GEMM (C = A @ B) with boundary guards & SMEM/HBM traffic counter."""
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    m, k = a.shape
    _, n = b.shape
    c = torch.zeros((m, n), dtype=torch.float32, device=a.device)

    global_elems_read = 0
    smem_tiles_loaded = 0

    for i0 in range(0, m, block_m):
        i1 = min(m, i0 + block_m)
        for j0 in range(0, n, block_n):
            j1 = min(n, j0 + block_n)
            acc = torch.zeros((i1 - i0, j1 - j0), dtype=torch.float32, device=a.device)
            for k0 in range(0, k, block_k):
                k1 = min(k, k0 + block_k)
                # Collaboratively load As [bm, bk] and Bs [bk, bn] into on-chip Shared Memory
                as_tile = a[i0:i1, k0:k1].float()
                bs_tile = b[k0:k1, j0:j1].float()
                global_elems_read += as_tile.numel() + bs_tile.numel()
                smem_tiles_loaded += 2
                acc = acc + (as_tile @ bs_tile)
            c[i0:i1, j0:j1] = acc

    naive_elems_read = 2 * m * n * k
    stats = {
        "naive_global_elems_read": naive_elems_read,
        "tiled_global_elems_read": global_elems_read,
        "reuse_factor": naive_elems_read / max(1, global_elems_read),
        "smem_tiles_loaded": smem_tiles_loaded,
    }
    return c.to(a.dtype), stats


def count_smem_bank_conflicts(word_addresses: list[int], *, num_banks: int = 32) -> dict:
    """Count Shared Memory bank conflict degree for a 32-thread warp access.

    Each address is a 32-bit word index (byte_addr // 4).
    Hardware rule:
      - Threads accessing the SAME word address in the same bank broadcast in 1 transaction (no conflict!).
      - Distinct word addresses mapping to the SAME bank serialize; max distinct addresses per bank
        is the conflict way (`max_way`: 1 = conflict-free, 32 = worst-case 32-way conflict).
    """
    bank_to_distinct_words: dict[int, set[int]] = {}
    for w in word_addresses:
        bank = w % num_banks
        bank_to_distinct_words.setdefault(bank, set()).add(w)

    max_way = max((len(words) for words in bank_to_distinct_words.values()), default=0)
    extra_serialized_txns = max(0, max_way - 1)
    return {
        "max_way": max_way,
        "conflict_free": max_way <= 1,
        "extra_serialized_txns": extra_serialized_txns,
        "active_banks": len(bank_to_distinct_words),
    }


def analyze_smem_column_access(tile_rows: int = 32, tile_cols: int = 32, *, col_padding: int = 0) -> dict:
    """Analyze bank conflicts when 32 threads read column 0 (`smem[tx][0]`) of a [tile_rows][tile_cols + col_padding] tile."""
    stride = tile_cols + col_padding
    word_addrs = [tx * stride for tx in range(min(32, tile_rows))]
    res = count_smem_bank_conflicts(word_addrs, num_banks=32)
    res["stride"] = stride
    return res


def parallel_tree_reduce_sum(values: list[float]) -> tuple[float, int]:
    """Simulate sequential-addressing parallel tree reduction (eliminating warp divergence & bank conflicts).

    Returns (reduced_sum, num_tree_steps) where num_tree_steps = ceil(log2(len(values))).
    """
    if not values:
        return 0.0, 0
    n = len(values)
    # Pad to next power of 2 with identity element 0.0
    size = 1 << (n - 1).bit_length()
    buf = [float(v) for v in values] + [0.0] * (size - n)
    steps = 0
    s = size // 2
    while s > 0:
        # Sequential addressing: threads 0..s-1 add buf[tid + s] into buf[tid]
        for tid in range(s):
            buf[tid] += buf[tid + s]
        steps += 1
        s //= 2
    return buf[0], steps
```

</details>
