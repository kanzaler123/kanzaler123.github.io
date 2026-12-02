---
noteTitle: 动手实验代码
order: 1
---

# C++ 内存布局与缓存 · 动手实验代码

## Lab Kata · 64B 缓存行模拟器、分块 GEMM 与伪共享检测 (`cpp-memory-cache`)

- **硬件要求**：Tier 0（纯 Python，零 C++ 编译器依赖，Windows / Linux / macOS 全平台秒跑）
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（`compute_row_major_strides`、`CacheLineSimulator`、`simulate_gemm_cache`、`detect_false_sharing`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：5 项自动化正确性测试（步长公式、LRU 64B 缓存行、行/列遍历悬崖、GEMM 分块、伪共享检测）
  - `bugs.py`：故障注入演练（2 的幂次步长组相联冲突失效 + 多核伪共享碰撞）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node cpp-memory-cache

## 2. 编辑 ./labs/exercise.py，补全 64B 缓存行与分块模拟器
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node cpp-memory-cache

## 4. 运行故障注入演练，观察 2 的幂次冲突失效与伪共享
python scripts/run-labs.py --node cpp-memory-cache --mode bugs

## 5. 对照参考答案
python scripts/run-labs.py --node cpp-memory-cache --mode solution --no-record
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：组相联缓存的地址拆解（Line / Set / Tag）</summary>

给定字节地址 `byte_addr`：
```python
line_addr = byte_addr // self.line_size_bytes
set_idx = line_addr % self.num_sets
tag = line_addr // self.num_sets
```
每个 Set 用一个 `collections.OrderedDict` 即可 O(1) 实现 LRU：命中时 `cache_set.move_to_end(tag)`，满载驱逐时 `cache_set.popitem(last=False)`。

</details>

<details>
<summary>提示 2：为什么 `ikj` 与 `tiled` 的缓存失效远低于 `ijk`？</summary>

- `ijk` 内层沿 `k` 扫 `B[k, j]`，每次跨过一整行 `n * 4` 字节；
- `ikj` 把 `A[i, k]` 提到外层寄存器，内层沿 `j` 同步顺序扫描 `B[k, j]` 与 `C[i, j]`（双双步长 1，64B 缓存行利用率 100%）；
- `tiled` 外加 `(ii, kk, jj)` 三层步进 `block_size` 的分块循环，让小块长期留在有限容量 L1 中反复复用，不再在行尾被踢出。

</details>

<details>
<summary>提示 3：跨缓存行字段的伪共享判定</summary>

一个起始偏移 `offset`、长度 `size` 的字段可能横跨多条缓存行，其覆盖区间为 `range(offset // L, (offset + size - 1) // L + 1)`。按 `line_idx` 聚合所有触及该行的字段名，每条行内任意两两有序组合 `(a, b, line_idx)`（`a < b`）即为一处伪共享冲突。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: 64B Cache Line Simulator, Tiled GEMM & False Sharing Detector.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node cpp-memory-cache
Compare with reference solution:
    python scripts/run-labs.py --node cpp-memory-cache --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node cpp-memory-cache --mode bugs
"""

from __future__ import annotations

from collections import OrderedDict


def compute_row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute C/PyTorch row-major element strides for an arbitrary D-dimensional shape.

    Example: `(2, 3, 4)` -> `(12, 4, 1)`. Raise `ValueError` on empty/non-positive dims.
    """
    # TODO(Kata): Compute suffix products for row-major strides.
    raise NotImplementedError("TODO(Kata): implement compute_row_major_strides()")


def tensor_linear_offset(
    indices: tuple[int, ...],
    strides: tuple[int, ...],
    storage_offset: int = 0,
) -> int:
    """Compute 1D flat storage element offset: `storage_offset + sum(i_k * stride_k)`."""
    # TODO(Kata): Validate equal rank and return linear offset.
    raise NotImplementedError("TODO(Kata): implement tensor_linear_offset()")


class CacheLineSimulator:
    """Set-associative LRU data cache simulator (default 64B Cache Line).

    Address mapping:
      - `line_addr = byte_addr // line_size_bytes`
      - `set_idx   = line_addr % num_sets`
      - `tag       = line_addr // num_sets`
    Maintain an LRU OrderedDict per set with capacity `ways`.
    """

    def __init__(self, num_sets: int = 8, ways: int = 8, line_size_bytes: int = 64) -> None:
        self.num_sets = num_sets
        self.ways = ways
        self.line_size_bytes = line_size_bytes
        self.hits = 0
        self.misses = 0

    def access(self, byte_addr: int) -> bool:
        """Simulate a single memory access at `byte_addr`. Return True on hit, False on miss."""
        # TODO(Kata): Implement set-associative LRU lookup, promotion, and eviction.
        raise NotImplementedError("TODO(Kata): implement CacheLineSimulator.access()")

    def stats(self) -> dict[str, float | int]:
        """Return `{'hits', 'misses', 'total', 'hit_rate', 'miss_rate'}`."""
        # TODO(Kata): Compute hit_rate and miss_rate from self.hits and self.misses.
        raise NotImplementedError("TODO(Kata): implement CacheLineSimulator.stats()")


def simulate_matrix_traversal(
    rows: int,
    cols: int,
    order: str = "row",
    *,
    elem_bytes: int = 4,
    num_sets: int = 8,
    ways: int = 4,
    line_size_bytes: int = 64,
) -> dict[str, float | int | str]:
    """Simulate 64B cache misses when scanning a `(rows, cols)` row-major matrix in 'row' or 'col' order."""
    # TODO(Kata): Traverse coordinates in row or col order and feed byte addresses to CacheLineSimulator.
    raise NotImplementedError("TODO(Kata): implement simulate_matrix_traversal()")


def simulate_gemm_cache(
    n: int,
    mode: str = "ijk",
    *,
    block_size: int = 8,
    elem_bytes: int = 4,
    num_sets: int = 8,
    ways: int = 4,
    line_size_bytes: int = 64,
) -> dict[str, float | int | str]:
    """Simulate L1 cache misses for `n x n` GEMM across `ijk`, `ikj`, and 2D/3D `tiled` modes."""
    # TODO(Kata): Simulate memory access sequences for 'ijk', 'ikj', and blocked 'tiled' GEMM.
    raise NotImplementedError("TODO(Kata): implement simulate_gemm_cache()")


def detect_false_sharing(
    field_offsets: dict[str, int],
    field_sizes: dict[str, int],
    *,
    line_size_bytes: int = 64,
) -> list[tuple[str, str, int]]:
    """Detect all pairs `(field_a, field_b, cache_line_idx)` (`field_a < field_b`) sharing a cache line.

    A field at `[offset, offset + size)` spans lines `offset // L` through `(offset + size - 1) // L`.
    """
    # TODO(Kata): Group fields by spanned cache line indices and report conflicting pairs.
    raise NotImplementedError("TODO(Kata): implement detect_false_sharing()")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
compute_row_major_strides = mod.compute_row_major_strides
tensor_linear_offset = mod.tensor_linear_offset
CacheLineSimulator = mod.CacheLineSimulator
simulate_matrix_traversal = mod.simulate_matrix_traversal
simulate_gemm_cache = mod.simulate_gemm_cache
detect_false_sharing = mod.detect_false_sharing


class TestCppMemoryCache(unittest.TestCase):
    def test_row_major_strides_and_linear_offset(self):
        strides = compute_row_major_strides((2, 3, 4))
        self.assertEqual(strides, (12, 4, 1))
        self.assertEqual(tensor_linear_offset((1, 2, 3), strides), 1 * 12 + 2 * 4 + 3)
        # Transposed view (stride swap) + non-zero storage_offset
        self.assertEqual(tensor_linear_offset((2, 1), (1, 4), storage_offset=10), 16)
        with self.assertRaises(ValueError):
            compute_row_major_strides(())

    def test_cache_line_simulator_lru_and_64b_granularity(self):
        sim = CacheLineSimulator(num_sets=1, ways=2, line_size_bytes=64)
        # 16 sequential float32 values (0..60 bytes) fit in ONE 64B cache line -> 1 miss, 15 hits!
        for i in range(16):
            hit = sim.access(i * 4)
            self.assertEqual(hit, i != 0)
        self.assertEqual(sim.misses, 1)
        self.assertEqual(sim.hits, 15)

        # Load line 1 and line 2 into 2-way set -> evicts line 0 (LRU)
        self.assertFalse(sim.access(64))
        self.assertFalse(sim.access(128))
        self.assertFalse(sim.access(0))  # line 0 was evicted

    def test_row_major_vs_col_major_miss_rate_cliff(self):
        # 64 x 64 float32 matrix = 16 KB > 2 KB simulated L1 cache (8 sets x 4 ways x 64B)
        row_res = simulate_matrix_traversal(64, 64, order="row", num_sets=8, ways=4)
        col_res = simulate_matrix_traversal(64, 64, order="col", num_sets=8, ways=4)

        # Row-major: 1 miss per 16 floats = exactly 6.25% miss rate!
        self.assertAlmostEqual(row_res["miss_rate"], 1.0 / 16.0, places=4)
        # Column-major on 256B row stride thrashes L1 -> near 100% miss rate!
        self.assertGreater(col_res["miss_rate"], 0.90)
        self.assertGreater(col_res["misses"], row_res["misses"] * 10)

    def test_gemm_loop_order_and_tiled_hit_rate(self):
        # N=64 float32 matrix = 16 KB > 4 KB mini L1 (8 sets x 8 ways x 64B),
        # while BS=16 aligns to 1 full 64B cache line (16 floats) and 16x16 tile = 1 KB < 4 KB L1!
        ijk = simulate_gemm_cache(64, mode="ijk", num_sets=8, ways=8)
        ikj = simulate_gemm_cache(64, mode="ikj", num_sets=8, ways=8)
        tiled = simulate_gemm_cache(64, mode="tiled", block_size=16, num_sets=8, ways=8)

        # i-k-j slashes misses dramatically vs i-j-k, and 2D/3D tiling cuts misses by >2x further!
        self.assertLess(ikj["misses"], ijk["misses"] * 0.15)
        self.assertLess(tiled["misses"], ikj["misses"] * 0.5)
        self.assertGreater(tiled["hit_rate"], 0.98)

    def test_false_sharing_detection_unpadded_vs_alignas64(self):
        # Two adjacent 8-byte atomic counters share Cache Line 0
        unpadded = detect_false_sharing(
            {"thread0_cnt": 0, "thread1_cnt": 8, "thread2_cnt": 64},
            {"thread0_cnt": 8, "thread1_cnt": 8, "thread2_cnt": 8},
        )
        self.assertEqual(unpadded, [("thread0_cnt", "thread1_cnt", 0)])

        # alignas(64) places each counter in its own 64B cache line -> zero false sharing!
        padded = detect_false_sharing(
            {"thread0_cnt": 0, "thread1_cnt": 64, "thread2_cnt": 128},
            {"thread0_cnt": 8, "thread1_cnt": 8, "thread2_cnt": 8},
        )
        self.assertEqual(padded, [])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `cpp-memory-cache`.

Demonstrates two iconic hardware cache traps without needing a C++ compiler:
  1. Power-of-2 stride Set-Associativity Conflict Miss (`N=64` vs `N=67` column scan) + GEMM `i-j-k` thrashing.
  2. Multi-threaded False Sharing (two adjacent `int64` counters colliding on Cache Line 0 vs `alignas(64)`).

Run directly:
    python scripts/run-labs.py --node cpp-memory-cache --mode bugs
"""

from __future__ import annotations

from solution import detect_false_sharing, simulate_gemm_cache, simulate_matrix_traversal


def drill_power_of_two_conflict_and_gemm_thrash() -> None:
    print("=== [Bug 1] Power-of-2 Stride Conflict Miss (`cols=128` vs `cols=144`) & GEMM `i-j-k` ===")
    # 8 sets * 64B = 512B per way. A row of 128 floats = 512B (8 lines) -> EVERY row's col 0 maps to Set 0!
    # Padding by +1 cache line (cols=144, 9 lines/row, gcd(9,8)=1) spreads rows evenly across all 8 sets!
    pow2 = simulate_matrix_traversal(16, 128, order="col", num_sets=8, ways=4)
    padded = simulate_matrix_traversal(16, 144, order="col", num_sets=8, ways=4)
    print(f"  BUGGY cols=128 (power-of-2 stride) col-scan miss_rate = {pow2['miss_rate']*100:5.1f}% ({pow2['misses']} misses)")
    print(f"  FIXED cols=144 (+1 line padding)   col-scan miss_rate = {padded['miss_rate']*100:5.1f}% ({padded['misses']} misses)")
    assert pow2["miss_rate"] == 1.0
    assert padded["miss_rate"] < 0.10

    ijk = simulate_gemm_cache(64, mode="ijk", num_sets=8, ways=8)
    tiled = simulate_gemm_cache(64, mode="tiled", block_size=16, num_sets=8, ways=8)
    print(f"  GEMM 64x64 i-j-k misses = {ijk['misses']:6d} vs tiled(B=16) misses = {tiled['misses']:5d} ({ijk['misses']/tiled['misses']:.1f}x fewer!)\n")
    assert ijk["misses"] > tiled["misses"] * 20


def drill_false_sharing_layout() -> None:
    print("=== [Bug 2] False Sharing: adjacent per-thread counters colliding in 64B Cache Line ===")
    # struct BadCounters { int64_t t0; int64_t t1; int64_t t2; int64_t t3; };
    bad_offsets = {"t0": 0, "t1": 8, "t2": 16, "t3": 24}
    sizes = {"t0": 8, "t1": 8, "t2": 8, "t3": 8}
    bad_conflicts = detect_false_sharing(bad_offsets, sizes)

    # struct alignas(64) GoodCounters { ... };
    good_offsets = {"t0": 0, "t1": 64, "t2": 128, "t3": 192}
    good_conflicts = detect_false_sharing(good_offsets, sizes)

    print(f"  BUGGY packed struct   : {len(bad_conflicts)} colliding thread pairs on Line 0 -> MESI ping-pong!")
    print(f"  FIXED alignas(64)     : {len(good_conflicts)} colliding pairs -> linear multicore scaling!")
    assert len(bad_conflicts) == 6
    assert len(good_conflicts) == 0


if __name__ == "__main__":
    drill_power_of_two_conflict_and_gemm_thrash()
    drill_false_sharing_layout()
    print("\nAll cpp-memory-cache fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: 64B Cache Line Simulator, Tiled GEMM & False Sharing Detector."""

from __future__ import annotations

from collections import OrderedDict


def compute_row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute C/PyTorch row-major element strides for an arbitrary D-dimensional shape."""
    if not shape or any(d <= 0 for d in shape):
        raise ValueError("shape must be a non-empty tuple of positive integers")
    strides = [1] * len(shape)
    for k in range(len(shape) - 2, -1, -1):
        strides[k] = strides[k + 1] * shape[k + 1]
    return tuple(strides)


def tensor_linear_offset(
    indices: tuple[int, ...],
    strides: tuple[int, ...],
    storage_offset: int = 0,
) -> int:
    """Compute 1D flat storage element offset: storage_offset + sum(i_k * stride_k)."""
    if len(indices) != len(strides):
        raise ValueError("indices and strides must have identical length")
    return storage_offset + sum(i * s for i, s in zip(indices, strides))


class CacheLineSimulator:
    """Set-associative LRU data cache simulator (default 64B Cache Line)."""

    def __init__(self, num_sets: int = 8, ways: int = 8, line_size_bytes: int = 64) -> None:
        if num_sets <= 0 or ways <= 0 or line_size_bytes <= 0:
            raise ValueError("num_sets, ways, and line_size_bytes must be positive")
        self.num_sets = num_sets
        self.ways = ways
        self.line_size_bytes = line_size_bytes
        self._sets: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(num_sets)]
        self.hits = 0
        self.misses = 0

    def access(self, byte_addr: int) -> bool:
        """Simulate a single memory read/write at `byte_addr`. Returns True on hit, False on miss."""
        if byte_addr < 0:
            raise ValueError("byte_addr must be non-negative")
        line_addr = byte_addr // self.line_size_bytes
        set_idx = line_addr % self.num_sets
        tag = line_addr // self.num_sets
        cache_set = self._sets[set_idx]

        if tag in cache_set:
            cache_set.move_to_end(tag)
            self.hits += 1
            return True

        self.misses += 1
        if len(cache_set) >= self.ways:
            cache_set.popitem(last=False)  # Evict LRU way
        cache_set[tag] = None
        return False

    def stats(self) -> dict[str, float | int]:
        total = self.hits + self.misses
        hit_rate = (self.hits / total) if total > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": total,
            "hit_rate": hit_rate,
            "miss_rate": 1.0 - hit_rate if total > 0 else 0.0,
        }


def simulate_matrix_traversal(
    rows: int,
    cols: int,
    order: str = "row",
    *,
    elem_bytes: int = 4,
    num_sets: int = 8,
    ways: int = 4,
    line_size_bytes: int = 64,
) -> dict[str, float | int | str]:
    """Compare 64B cache line miss behavior for row-major vs column-major matrix scans."""
    if order not in ("row", "col"):
        raise ValueError("order must be 'row' or 'col'")
    sim = CacheLineSimulator(num_sets=num_sets, ways=ways, line_size_bytes=line_size_bytes)
    strides = compute_row_major_strides((rows, cols))

    if order == "row":
        for i in range(rows):
            for j in range(cols):
                addr = tensor_linear_offset((i, j), strides) * elem_bytes
                sim.access(addr)
    else:
        for j in range(cols):
            for i in range(rows):
                addr = tensor_linear_offset((i, j), strides) * elem_bytes
                sim.access(addr)

    out = sim.stats()
    out["order"] = order
    return out


def simulate_gemm_cache(
    n: int,
    mode: str = "ijk",
    *,
    block_size: int = 8,
    elem_bytes: int = 4,
    num_sets: int = 8,
    ways: int = 4,
    line_size_bytes: int = 64,
) -> dict[str, float | int | str]:
    """Simulate L1 cache misses for `n x n` GEMM across `ijk`, `ikj`, and 2D/3D `tiled` loops."""
    if mode not in ("ijk", "ikj", "tiled"):
        raise ValueError("mode must be 'ijk', 'ikj', or 'tiled'")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    sim = CacheLineSimulator(num_sets=num_sets, ways=ways, line_size_bytes=line_size_bytes)
    # Offset B and C by 1 cache line extra padding so base matrices don't artificially self-collide at (0,0)
    mat_bytes = n * n * elem_bytes
    base_a = 0
    base_b = mat_bytes + line_size_bytes
    base_c = base_b + mat_bytes + line_size_bytes

    if mode == "ijk":
        for i in range(n):
            row_a = base_a + i * n * elem_bytes
            row_c = base_c + i * n * elem_bytes
            for j in range(n):
                for k in range(n):
                    sim.access(row_a + k * elem_bytes)            # A[i, k] stride-1
                    sim.access(base_b + (k * n + j) * elem_bytes)  # B[k, j] stride-N (cache killer!)
                sim.access(row_c + j * elem_bytes)                # C[i, j] writeback
    elif mode == "ikj":
        for i in range(n):
            row_a = base_a + i * n * elem_bytes
            row_c = base_c + i * n * elem_bytes
            for k in range(n):
                sim.access(row_a + k * elem_bytes)  # A[i, k] hoisted to register
                row_b = base_b + k * n * elem_bytes
                for j in range(n):
                    sim.access(row_b + j * elem_bytes)  # B[k, j] stride-1
                    sim.access(row_c + j * elem_bytes)  # C[i, j] stride-1
    else:
        for ii in range(0, n, block_size):
            i_end = min(ii + block_size, n)
            for kk in range(0, n, block_size):
                k_end = min(kk + block_size, n)
                for jj in range(0, n, block_size):
                    j_end = min(jj + block_size, n)
                    for i in range(ii, i_end):
                        row_a = base_a + i * n * elem_bytes
                        row_c = base_c + i * n * elem_bytes
                        for k in range(kk, k_end):
                            sim.access(row_a + k * elem_bytes)
                            row_b = base_b + k * n * elem_bytes
                            for j in range(jj, j_end):
                                sim.access(row_b + j * elem_bytes)
                                sim.access(row_c + j * elem_bytes)

    out = sim.stats()
    out["mode"] = mode
    return out


def detect_false_sharing(
    field_offsets: dict[str, int],
    field_sizes: dict[str, int],
    *,
    line_size_bytes: int = 64,
) -> list[tuple[str, str, int]]:
    """Detect pairs of thread-hot fields sharing the same 64B cache line (MESI ping-pong).

    Returns sorted list of `(field_a, field_b, cache_line_index)` with `field_a < field_b`.
    """
    if line_size_bytes <= 0:
        raise ValueError("line_size_bytes must be positive")
    line_to_fields: dict[int, list[str]] = {}
    for name, offset in field_offsets.items():
        if name not in field_sizes or field_sizes[name] <= 0 or offset < 0:
            raise ValueError(f"Invalid offset/size for field {name!r}")
        size = field_sizes[name]
        first_line = offset // line_size_bytes
        last_line = (offset + size - 1) // line_size_bytes
        for line_idx in range(first_line, last_line + 1):
            line_to_fields.setdefault(line_idx, []).append(name)

    conflicts: set[tuple[str, str, int]] = set()
    for line_idx, names in line_to_fields.items():
        sorted_names = sorted(names)
        for i in range(len(sorted_names)):
            for j in range(i + 1, len(sorted_names)):
                conflicts.add((sorted_names[i], sorted_names[j], line_idx))

    return sorted(conflicts)
```

</details>
