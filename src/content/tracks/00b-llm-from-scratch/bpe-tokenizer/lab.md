---
noteTitle: 动手实验代码
order: 1
---

# BPE 分词器与词表原理 · 动手实验代码

## Lab · 字节级 BPE 分词器 (`bpe-tokenizer`)

- **硬件适配**：Tier 0（纯 CPU，仅依赖 Python 标准库，零外部下载）。
- **红灯驱动流程**：
  1. 先运行 `python scripts/run-labs.py --node bpe-tokenizer --no-record`，确认 5 项单测处于 `[TODO]` 红灯状态。
  2. 编辑 `./exercise.py`，实现 `get_pair_stats`、`merge_pair` 与 `ByteLevelBPE` 类。
  3. 运行 `python scripts/run-labs.py --node bpe-tokenizer` 验收 5/5 绿灯。
  4. 运行故障注入演练 `python scripts/run-labs.py --node bpe-tokenizer --mode bugs --no-record`。

## Kata 任务清单

在 `exercise.py` 中实现：

1. `get_pair_stats(ids)`：返回相邻二元组 `(ids[i], ids[i+1])` 的频次字典。
2. `merge_pair(ids, pair, new_id)`：从左到右非重叠地把所有相邻 `pair` 替换为 `new_id`。
3. `ByteLevelBPE.train(text, vocab_size)`：
   - 校验 `vocab_size >= 256`（否则抛 `ValueError`）；
   - 初始化基础 256 字节词表，迭代最多 `vocab_size - 256` 轮；
   - 每轮选频次最高的相邻对（频次相同则取元组字典序最小者），更新 `self.merges` 与 `self.vocab`。
4. `ByteLevelBPE.encode(text)`：将 UTF-8 字节按 `self.merges` 中的**最小 Rank（最早合并 ID）**迭代合并直至无可合并配对。
5. `ByteLevelBPE.decode(ids)`：拼接所有 `self.vocab[i]` 字节后统一执行 `decode("utf-8", errors="replace")`。

## 渐进提示（卡壳时逐层展开）

<details>
<summary>提示 1：merge_pair 的游标步进</summary>

使用 `while i < len(ids):` 循环：
- 如果 `i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]`：追加 `new_id` 并执行 `i += 2`；
- 否则追加 `ids[i]` 并执行 `i += 1`。

</details>

<details>
<summary>提示 2：确定性破平局写法</summary>

统计完 `stats = get_pair_stats(ids)` 后，用一行即可选出频次最高、平局时字典序最小的配对：
```python
best_pair = min(stats.items(), key=lambda kv: (-kv[1], kv[0]))[0]
```

</details>

<details>
<summary>提示 3：encode 如何严格遵循 Merge Rank 顺序</summary>

```python
ids = list(text.encode("utf-8"))
while len(ids) >= 2:
    stats = get_pair_stats(ids)
    best_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
    if best_pair not in self.merges:
        break
    ids = merge_pair(ids, best_pair, self.merges[best_pair])
return ids
```

</details>

## 故障演练 (`bugs.py`)

`bugs.py` 注入了两个分词工程中最隐蔽的真实 Bug：
- **Bug 1（从左到右贪心编码替代最小 Merge Rank 编码）**：在嵌套规则 `(b,c)->256`, `(a,b)->257`, `(a,256)->258` 上编码 `"abc"` 时，贪心写法错失最高层完整合并。
- **Bug 2（逐 Token 解码 UTF-8 触发 `UnicodeDecodeError`）**：对被拆成多字节 Token 的中文/Emoji 逐个调用 `.decode("utf-8")` 当场崩溃，对比拼接字节后统一解码的无损还原。

## `exercise.py`

```python
"""Kata Exercise: Byte-Level BPE Tokenizer from Scratch.

Implement UTF-8 byte-level BPE training, rank-ordered encoding, and lossless decoding
using only the Python standard library.
Run verification from workspace root:
    python scripts/run-labs.py --node bpe-tokenizer
"""

from __future__ import annotations


def get_pair_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count frequencies of all adjacent token ID pairs (ids[i], ids[i+1])."""
    # TODO(Kata): Return dict mapping each adjacent (a, b) pair to its count
    raise NotImplementedError("Implement get_pair_stats(ids) in exercise.py")


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping left-to-right occurrences of `pair` with `new_id`."""
    # TODO(Kata): Scan left-to-right; advance by 2 on match, else 1
    raise NotImplementedError("Implement merge_pair(ids, pair, new_id) in exercise.py")


class ByteLevelBPE:
    """UTF-8 Byte-Level Byte Pair Encoding tokenizer (zero <UNK>, lossless round-trip)."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        """Train BPE merge rules on `text` up to `vocab_size` (>= 256).

        Tie-breaking rule: pick highest frequency, breaking ties by smallest pair tuple.
        """
        # TODO(Kata): Reset merges/vocab, iteratively merge top pair up to vocab_size - 256 times
        raise NotImplementedError("Implement ByteLevelBPE.train in exercise.py")

    def encode(self, text: str) -> list[int]:
        """Encode `text` into token IDs by repeatedly applying the lowest-rank eligible merge."""
        # TODO(Kata): Convert UTF-8 bytes to ints and merge by lowest rank in self.merges
        raise NotImplementedError("Implement ByteLevelBPE.encode in exercise.py")

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string (concatenate bytes before decoding)."""
        # TODO(Kata): Join self.vocab[i] bytes and decode UTF-8 with errors='replace'
        raise NotImplementedError("Implement ByteLevelBPE.decode in exercise.py")
```

## `test_correctness.py`

```python
"""Unit tests for Stage 0B Node 3: bpe-tokenizer."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
target = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestBPETokenizer(unittest.TestCase):
    def test_merge_pair_handles_overlapping_runs(self) -> None:
        self.assertEqual(target.merge_pair([5, 5, 5], (5, 5), 256), [256, 5])
        self.assertEqual(target.merge_pair([5, 5, 5, 5], (5, 5), 256), [256, 256])
        self.assertEqual(target.merge_pair([1, 2, 3, 2, 3, 4], (2, 3), 257), [1, 257, 257, 4])

    def test_train_compresses_corpus_and_respects_vocab_limit(self) -> None:
        corpus = "low lower lowest newer wider " * 15 + "注意力机制 注意力机制 " * 10
        tok = target.ByteLevelBPE()
        tok.train(corpus, vocab_size=285)
        self.assertLessEqual(len(tok.vocab), 285)
        self.assertGreater(len(tok.merges), 0)

        encoded = tok.encode(corpus)
        raw_byte_len = len(corpus.encode("utf-8"))
        self.assertLess(len(encoded), raw_byte_len * 0.6)
        self.assertEqual(tok.decode(encoded), corpus)

    def test_lossless_roundtrip_ascii_cjk_and_unseen_emoji(self) -> None:
        tok = target.ByteLevelBPE()
        tok.train("hello world transformer bpe tokenizer " * 10, vocab_size=276)
        samples = [
            "hello transformer!",
            "注意力机制从零实现：中文多字节测试",
            "Mixed 代码 def foo(x): return x + 1 🚀🔥✨",
        ]
        for s in samples:
            ids = tok.encode(s)
            self.assertEqual(tok.decode(ids), s)

    def test_encode_strictly_follows_merge_rank_priority(self) -> None:
        # Construct explicit merge hierarchy:
        #   rank 256: ('b', 'c') -> 256
        #   rank 257: ('a', 'b') -> 257
        #   rank 258: ('a', 256) -> 258 ("abc")
        # Correct rank-ordered encoding on "abc" merges ('b','c') FIRST -> [258].
        tok = target.ByteLevelBPE()
        a, b, c = ord("a"), ord("b"), ord("c")
        tok.merges = {(b, c): 256, (a, b): 257, (a, 256): 258}
        tok.vocab[256] = b"bc"
        tok.vocab[257] = b"ab"
        tok.vocab[258] = b"abc"

        ids = tok.encode("abc")
        self.assertEqual(ids, [258])
        self.assertEqual(tok.decode(ids), "abc")

    def test_edge_cases_and_validation(self) -> None:
        tok = target.ByteLevelBPE()
        with self.assertRaises(ValueError):
            tok.train("abc", vocab_size=200)

        tok.train("abc", vocab_size=256)
        self.assertEqual(len(tok.merges), 0)
        self.assertEqual(tok.encode(""), [])
        self.assertEqual(tok.decode([]), "")
        self.assertEqual(tok.decode(tok.encode("X")), "X")


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for bpe-tokenizer.

Demonstrates two real tokenizer engineering bugs:
  1. Left-to-right greedy encoding instead of lowest-merge-rank-first encoding.
  2. Decoding UTF-8 per token instead of concatenating bytes across token boundaries.
"""

from __future__ import annotations

from solution import ByteLevelBPE, merge_pair


def buggy_left_to_right_encode(tok: ByteLevelBPE, text: str) -> list[int]:
    """BUG: merges the first eligible pair scanning left-to-right, ignoring merge ranks."""
    ids = list(text.encode("utf-8"))
    changed = True
    while changed and len(ids) >= 2:
        changed = False
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            if pair in tok.merges:
                ids = merge_pair(ids, pair, tok.merges[pair])
                changed = True
                break
    return ids


def buggy_per_token_decode(tok: ByteLevelBPE, ids: list[int]) -> str:
    """BUG: decodes each token's bytes independently -> crashes on split multi-byte UTF-8."""
    return "".join(tok.vocab[i].decode("utf-8") for i in ids)


def main() -> int:
    print("=== Bug 1: Wrong Encode Priority (Left-to-Right Greedy vs Lowest Merge Rank) ===")
    tok = ByteLevelBPE()
    a, b, c = ord("a"), ord("b"), ord("c")
    tok.merges = {(b, c): 256, (a, b): 257, (a, 256): 258}
    tok.vocab[256], tok.vocab[257], tok.vocab[258] = b"bc", b"ab", b"abc"

    bug_ids = buggy_left_to_right_encode(tok, "abc")
    ok_ids = tok.encode("abc")
    print(f"  [BUGGY] left-to-right encode('abc') -> {bug_ids} (stuck at 2 fragmented tokens!)")
    print(f"  [FIXED] rank-ordered  encode('abc') -> {ok_ids} (clean single merged token [258]!)")

    print("\n=== Bug 2: Per-Token UTF-8 Decoding Crash on Multi-Byte CJK / Emoji ===")
    byte_tok = ByteLevelBPE()
    sample = "中文🚀"
    raw_ids = byte_tok.encode(sample)  # multi-byte chars split across base byte tokens
    try:
        _ = buggy_per_token_decode(byte_tok, raw_ids)
    except UnicodeDecodeError as exc:
        print(f"  [BUGGY] per-token decode({raw_ids[:4]}...) -> UnicodeDecodeError: {exc}")
    ok_text = byte_tok.decode(raw_ids)
    print(f"  [FIXED] joined-bytes decode -> {ok_text!r} (lossless match: {ok_text == sample})")

    print("\n[DRILL OK] Observed merge-order corruption and UTF-8 boundary decoding crashes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Byte-Level BPE Tokenizer from Scratch."""

from __future__ import annotations


def get_pair_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count frequencies of all adjacent token ID pairs."""
    counts: dict[tuple[int, int], int] = {}
    for a, b in zip(ids, ids[1:]):
        pair = (a, b)
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping left-to-right occurrences of `pair` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(ids)
    p0, p1 = pair
    while i < n:
        if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteLevelBPE:
    """UTF-8 Byte-Level Byte Pair Encoding tokenizer."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        """Train BPE merge rules up to `vocab_size` (>= 256)."""
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}.")
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256
        for step in range(num_merges):
            if len(ids) < 2:
                break
            stats = get_pair_stats(ids)
            if not stats:
                break
            best_pair = min(stats.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            new_id = 256 + step
            ids = merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str) -> list[int]:
        """Encode `text` by repeatedly applying the lowest-rank eligible merge."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_pair_stats(ids)
            best_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Concatenate byte chunks for all token IDs and decode as UTF-8."""
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")
```

</details>
