---
noteTitle: 动手实验代码
order: 1
---

# PagedAttention 显存分页 · 动手实验代码

## Lab Kata · PagedAttention 分页显存池与 Copy-on-Write (`paged-attention`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node paged-attention --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现 `PagedKVBlockManager` 的物理块分配/回收、`allocate_sequence`、`fork_sequence`、写时复制 `append_token` 与 `free_sequence`
3. **跑绿灯**：`python scripts/run-labs.py --node paged-attention`（验证零拷贝 Fork、局部共享块 CoW、满块零拷贝扩展与 OOM 边界）
4. **故障注入演练**：`python scripts/run-labs.py --node paged-attention --mode bugs`（复现无 CoW 兄弟分支踩踏与引用计数泄漏 OOM）
5. **参考答案**：`python scripts/run-labs.py --node paged-attention --mode solution`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): Mini PagedAttention BlockManager with Prefix Sharing & Copy-on-Write.

运行验证：
  python scripts/run-labs.py --node paged-attention --mode exercise
核对参考答案：
  python scripts/run-labs.py --node paged-attention --mode solution
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    tokens: list[int] = field(default_factory=list)


class PagedKVBlockManager:
    def __init__(self, num_blocks: int, block_size: int = 4) -> None:
        self.block_size = block_size
        self.blocks = [PhysicalBlock(i) for i in range(num_blocks)]
        self.free_ids: list[int] = list(range(num_blocks - 1, -1, -1))
        self.tables: dict[str, list[int]] = {}
        self.cow_events = 0

    def _alloc(self) -> int:
        """Pop a free physical block id, set ref_count=1, clear tokens; raise MemoryError if empty."""
        # TODO(Kata): 空闲池为空时抛出 MemoryError，否则弹出一个物理块并将 ref_count 置 1
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager._alloc")

    def _decref(self, bid: int) -> None:
        """Decrement ref_count of block `bid`; recycle to free_ids when ref_count reaches 0."""
        # TODO(Kata): 递减引用计数，归零时清空 tokens 并归还到 free_ids
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager._decref")

    def allocate_sequence(self, seq_id: str, prompt_tokens: list[int]) -> list[int]:
        """Slice prompt_tokens by block_size, allocate physical blocks, store BlockTable for seq_id."""
        # TODO(Kata): 按 block_size 切分 prompt_tokens，逐块调用 _alloc() 填充并登记到 self.tables[seq_id]
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager.allocate_sequence")

    def fork_sequence(self, src_seq_id: str, dst_seq_id: str) -> list[int]:
        """Zero-copy fork (parallel sampling / shared prefix): increment ref_count of shared blocks."""
        # TODO(Kata): 零拷贝复制逻辑页表，并为所有共享物理块递增 ref_count
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager.fork_sequence")

    def append_token(self, seq_id: str, token_id: int) -> int:
        """Append 1 token to seq_id: allocate new block if full, or Copy-on-Write if shared (ref_count > 1)."""
        # TODO(Kata): 满块时申请新块；若末尾块 ref_count > 1 则执行 Copy-on-Write 并自增 self.cow_events
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager.append_token")

    def free_sequence(self, seq_id: str) -> None:
        """Release all logical blocks owned by seq_id via _decref."""
        # TODO(Kata): 弹出 seq_id 的页表并逐块调用 _decref 释放引用
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager.free_sequence")

    def read_sequence_tokens(self, seq_id: str) -> list[int]:
        """Gather logical tokens across physical blocks in seq_id's BlockTable."""
        # TODO(Kata): 按页表顺序拼接物理块中的 tokens 并返回
        raise NotImplementedError("TODO(Kata): implement PagedKVBlockManager.read_sequence_tokens")

    @property
    def used_block_count(self) -> int:
        return len(self.blocks) - len(self.free_ids)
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

PagedKVBlockManager = mod.PagedKVBlockManager


class TestPagedKVBlockManager(unittest.TestCase):
    def test_zero_copy_fork_and_copy_on_write(self):
        mgr = PagedKVBlockManager(num_blocks=8, block_size=4)
        # 6 tokens -> 2 blocks (4 + 2)
        mgr.allocate_sequence("s1", [10, 11, 12, 13, 14, 15])
        self.assertEqual(mgr.used_block_count, 2)

        # Fork shares both blocks with zero new allocations
        mgr.fork_sequence("s1", "s2")
        self.assertEqual(mgr.used_block_count, 2)
        self.assertEqual(mgr.tables["s1"], mgr.tables["s2"])

        # Appending to s2 triggers CoW on last block while block 0 stays shared!
        mgr.append_token("s2", 99)
        self.assertEqual(mgr.cow_events, 1)
        self.assertEqual(mgr.used_block_count, 3)
        self.assertEqual(mgr.tables["s1"][0], mgr.tables["s2"][0])
        self.assertNotEqual(mgr.tables["s1"][1], mgr.tables["s2"][1])
        self.assertEqual(mgr.read_sequence_tokens("s1"), [10, 11, 12, 13, 14, 15])
        self.assertEqual(mgr.read_sequence_tokens("s2"), [10, 11, 12, 13, 14, 15, 99])

        # Freeing s1 preserves shared block 0 for s2, freeing only s1's private block
        mgr.free_sequence("s1")
        self.assertEqual(mgr.used_block_count, 2)
        self.assertEqual(mgr.read_sequence_tokens("s2"), [10, 11, 12, 13, 14, 15, 99])

        mgr.free_sequence("s2")
        self.assertEqual(mgr.used_block_count, 0)

    def test_append_across_block_boundary_without_unnecessary_cow(self):
        mgr = PagedKVBlockManager(num_blocks=6, block_size=4)
        # Exactly 1 full shared block
        mgr.allocate_sequence("p1", [1, 2, 3, 4])
        mgr.fork_sequence("p1", "p2")
        # Appending to full shared block allocates a fresh block directly (no CoW needed!)
        mgr.append_token("p2", 5)
        self.assertEqual(mgr.cow_events, 0)
        self.assertEqual(mgr.used_block_count, 2)
        self.assertEqual(mgr.read_sequence_tokens("p1"), [1, 2, 3, 4])
        self.assertEqual(mgr.read_sequence_tokens("p2"), [1, 2, 3, 4, 5])

    def test_oom_raises_memory_error(self):
        mgr = PagedKVBlockManager(num_blocks=2, block_size=4)
        with self.assertRaises(MemoryError):
            mgr.allocate_sequence("huge", list(range(12)))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: PagedAttention Memory Corruption & Leak Failures."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import PagedKVBlockManager


def drill_1_missing_cow_corrupts_sibling_beam() -> None:
    """Fault 1: Appending to a shared block without Copy-on-Write silently corrupts sibling sequences."""
    print("=== Drill 1: 忘记 Copy-on-Write 导致并行采样/Beam Search 兄弟分支互相踩踏 ===")
    mgr = PagedKVBlockManager(num_blocks=8, block_size=4)
    mgr.allocate_sequence("beam_A", [10, 11, 12, 13, 14, 15])
    mgr.fork_sequence("beam_A", "beam_B")

    # Simulate a buggy append that writes directly into the shared last block without checking ref_count > 1
    shared_bid = mgr.tables["beam_B"][-1]
    assert mgr.blocks[shared_bid].ref_count == 2
    mgr.blocks[shared_bid].tokens.append(999)  # BUG: in-place mutation of shared physical block!

    tokens_a = mgr.read_sequence_tokens("beam_A")
    tokens_b = mgr.read_sequence_tokens("beam_B")
    print(f"  [Buggy 无 CoW] beam_A 竟凭空长出 beam_B 的 token 999: {tokens_a}")
    assert 999 in tokens_a and tokens_a == tokens_b

    # Contrast with healthy CoW
    healthy = PagedKVBlockManager(num_blocks=8, block_size=4)
    healthy.allocate_sequence("beam_A", [10, 11, 12, 13, 14, 15])
    healthy.fork_sequence("beam_A", "beam_B")
    healthy.append_token("beam_B", 999)
    print(f"  [健康 CoW]     beam_A={healthy.read_sequence_tokens('beam_A')} | beam_B={healthy.read_sequence_tokens('beam_B')} (cow_events={healthy.cow_events})")
    assert healthy.read_sequence_tokens("beam_A") == [10, 11, 12, 13, 14, 15]
    assert healthy.cow_events == 1
    print("  [根治] 写入任何物理块前必须检查 ref_count > 1，触发新块分配 + 数据拷贝 + 旧块 decref。\n")


def drill_2_refcount_leak_exhausts_pool() -> None:
    """Fault 2: Failing to decref forked blocks on free/preemption leaks GPU KV blocks until OOM."""
    print("=== Drill 2: 释放/抢占请求时漏掉引用计数递减导致显存池缓慢泄漏至 OOM ===")
    mgr = PagedKVBlockManager(num_blocks=4, block_size=4)
    mgr.allocate_sequence("sys", [1, 2, 3, 4])
    mgr.fork_sequence("sys", "req1")
    # BUG: drop table entry without calling _decref -> shared block ref_count stays stuck at 2 forever!
    mgr.tables.pop("req1")
    mgr.free_sequence("sys")  # Decrements ref_count from 2 -> 1, block NEVER returns to free pool!

    leaked_blocks = mgr.used_block_count
    print(f"  所有请求逻辑上已结束，但仍占用物理块数 = {leaked_blocks} (预期应为 0 -> 永久泄漏!)")
    assert leaked_blocks == 1
    try:
        mgr.allocate_sequence("new_req", list(range(16)))  # Needs all 4 blocks
        raise AssertionError("Should have hit MemoryError due to 1 leaked block!")
    except MemoryError as exc:
        print(f"  新请求申请 4 块时触发 OOM: {exc}")
    print("  [根治] 所有异常退出、超时取消、Preemption 抢占路径都必须走统一的 finally free_sequence()。\n")


if __name__ == "__main__":
    drill_1_missing_cow_corrupts_sibling_beam()
    drill_2_refcount_leak_exhausts_pool()
    print("All PagedAttention fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): Mini PagedAttention BlockManager with Prefix Sharing & Copy-on-Write."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    tokens: list[int] = field(default_factory=list)


class PagedKVBlockManager:
    def __init__(self, num_blocks: int, block_size: int = 4) -> None:
        self.block_size = block_size
        self.blocks = [PhysicalBlock(i) for i in range(num_blocks)]
        self.free_ids: list[int] = list(range(num_blocks - 1, -1, -1))
        self.tables: dict[str, list[int]] = {}
        self.cow_events = 0

    def _alloc(self) -> int:
        if not self.free_ids:
            raise MemoryError("KV physical block pool exhausted (trigger preemption)")
        bid = self.free_ids.pop()
        self.blocks[bid].ref_count = 1
        self.blocks[bid].tokens = []
        return bid

    def _decref(self, bid: int) -> None:
        blk = self.blocks[bid]
        blk.ref_count -= 1
        if blk.ref_count == 0:
            blk.tokens = []
            self.free_ids.append(bid)

    def allocate_sequence(self, seq_id: str, prompt_tokens: list[int]) -> list[int]:
        table: list[int] = []
        for i in range(0, len(prompt_tokens), self.block_size):
            bid = self._alloc()
            self.blocks[bid].tokens = list(prompt_tokens[i : i + self.block_size])
            table.append(bid)
        self.tables[seq_id] = table
        return list(table)

    def fork_sequence(self, src_seq_id: str, dst_seq_id: str) -> list[int]:
        """Zero-copy fork (parallel sampling / shared prefix): increment ref_count."""
        src_table = self.tables[src_seq_id]
        for bid in src_table:
            self.blocks[bid].ref_count += 1
        self.tables[dst_seq_id] = list(src_table)
        return list(src_table)

    def append_token(self, seq_id: str, token_id: int) -> int:
        table = self.tables[seq_id]
        if not table or len(self.blocks[table[-1]].tokens) == self.block_size:
            bid = self._alloc()
            self.blocks[bid].tokens.append(token_id)
            table.append(bid)
            return bid

        last_bid = table[-1]
        last_blk = self.blocks[last_bid]
        # Copy-on-Write if appending into a shared partially-filled block
        if last_blk.ref_count > 1:
            new_bid = self._alloc()
            self.blocks[new_bid].tokens = list(last_blk.tokens) + [token_id]
            self._decref(last_bid)
            table[-1] = new_bid
            self.cow_events += 1
            return new_bid

        last_blk.tokens.append(token_id)
        return last_bid

    def free_sequence(self, seq_id: str) -> None:
        for bid in self.tables.pop(seq_id, []):
            self._decref(bid)

    def read_sequence_tokens(self, seq_id: str) -> list[int]:
        out: list[int] = []
        for bid in self.tables[seq_id]:
            out.extend(self.blocks[bid].tokens)
        return out

    @property
    def used_block_count(self) -> int:
        return len(self.blocks) - len(self.free_ids)
```

</details>
