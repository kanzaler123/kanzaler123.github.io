---
noteTitle: 动手实验代码
order: 1
---

# 上下文编译与预算治理 · 动手实验代码

## Lab · 上下文编译、大输出外置与前缀稳定 (`context-compiler`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node context-compiler`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `approx_tokens`、`externalize_if_large`、`read_artifact` 与 `compile`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node context-compiler --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node context-compiler --mode bugs`

## 实验目标
1. 实现 Token 预算裁剪与不可变编译投影（不篡改调用方原始 `history`），确保总 Token 严格不超过 `max_tokens`。
2. 对超大工具输出自动外置为确定性可逆句柄（`artifact_store`），支持按偏移切片读取。
3. 保证静态 System Prefix 跨轮次哈希完全稳定，将易变信息置于 `dynamic_footer` 尾部保护 Prefix KV Cache。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: Token-Budget ContextCompiler with Prefix Stability & Output Externalization.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node context-compiler
"""

from __future__ import annotations

from dataclasses import dataclass


def approx_tokens(text: str) -> int:
    """Estimate token count conservatively (~4 chars per token, minimum 1)."""
    # TODO(Kata): Return max(1, (len(text) + 3) // 4).
    raise NotImplementedError("TODO(Kata): implement approx_tokens")


@dataclass
class CompiledContext:
    messages: list[dict[str, str]]
    total_tokens: int
    prefix_hash: str
    artifact_store: dict[str, str]
    dropped_count: int = 0


class ContextCompiler:
    """Compile append-only message history into a budgeted, prefix-cache-stable prompt view."""

    def __init__(self, *, max_tokens: int = 400, externalize_threshold_chars: int = 240) -> None:
        self.max_tokens = max_tokens
        self.externalize_threshold_chars = externalize_threshold_chars
        self.artifact_store: dict[str, str] = {}

    def externalize_if_large(self, content: str) -> str:
        """If len(content) > externalize_threshold_chars, store full content under a deterministic
        handle 'art_<10-char-sha256>' in self.artifact_store and return a compact preview containing
        the handle; otherwise return content unchanged.
        """
        # TODO(Kata): Implement oversized output externalization.
        raise NotImplementedError("TODO(Kata): implement ContextCompiler.externalize_if_large")

    def read_artifact(self, handle: str, start: int = 0, length: int = 200) -> str:
        """Return a slice [start : start + length] of the stored artifact or raise KeyError if missing."""
        # TODO(Kata): Implement slice lookup from self.artifact_store.
        raise NotImplementedError("TODO(Kata): implement ContextCompiler.read_artifact")

    def compile(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        *,
        dynamic_footer: str | None = None,
    ) -> CompiledContext:
        """Compile immutable history into CompiledContext without mutating caller's history list.

        Requirements:
        1. Pin static system_prompt at messages[0] and compute 16-hex-char sha256 prefix_hash.
        2. Externalize oversized role=='tool' messages via externalize_if_large().
        3. Place dynamic_footer (if provided) at the TAIL so static prefix stays 100% cache-stable.
        4. Keep most recent turns fitting within self.max_tokens and report accurate dropped_count.
        """
        # TODO(Kata): Implement budgeted, prefix-stable context compilation.
        raise NotImplementedError("TODO(Kata): implement ContextCompiler.compile")
```

## `test_correctness.py`

```python
"""Correctness test suite for context-compiler Kata."""

from __future__ import annotations

import copy
import importlib
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
ContextCompiler = MOD.ContextCompiler
approx_tokens = MOD.approx_tokens


class TestContextCompiler(unittest.TestCase):
    def test_approx_tokens_baseline(self):
        self.assertEqual(approx_tokens(""), 1)
        self.assertEqual(approx_tokens("abcd"), 1)
        self.assertEqual(approx_tokens("abcde"), 2)

    def test_large_tool_output_externalized_recoverable_and_non_mutating(self):
        compiler = ContextCompiler(max_tokens=300, externalize_threshold_chars=100)
        huge_log = "ERROR line\n" * 80
        history = [{"role": "user", "content": "check logs"}, {"role": "tool", "content": huge_log}]
        snapshot = copy.deepcopy(history)

        res = compiler.compile("You are a deterministic coding agent.", history)
        self.assertEqual(history, snapshot, "compile() must NOT mutate caller history")
        self.assertEqual(len(res.artifact_store), 1)
        handle = next(iter(res.artifact_store))
        self.assertEqual(res.artifact_store[handle], huge_log)
        self.assertIn(handle, res.messages[-1]["content"])
        self.assertLessEqual(res.total_tokens, 300)
        self.assertEqual(compiler.read_artifact(handle, 0, 10), "ERROR line")
        with self.assertRaises(KeyError):
            compiler.read_artifact("art_nonexistent")

    def test_prefix_hash_stable_across_turns_with_dynamic_footer_at_tail(self):
        compiler = ContextCompiler(max_tokens=200)
        sys_prompt = "STATIC_SYSTEM_RULES_V1"
        c1 = compiler.compile(sys_prompt, [{"role": "user", "content": "turn 1"}], dynamic_footer="time=10:00:01")
        c2 = compiler.compile(
            sys_prompt,
            [{"role": "user", "content": "turn 1"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "turn 2"}],
            dynamic_footer="time=10:00:09",
        )
        self.assertEqual(c1.prefix_hash, c2.prefix_hash)
        self.assertEqual(c1.messages[0], c2.messages[0])
        self.assertIn("time=10:00:09", c2.messages[-1]["content"])

    def test_budget_enforced_and_oldest_turns_dropped(self):
        compiler = ContextCompiler(max_tokens=60, externalize_threshold_chars=500)
        history = [{"role": "user", "content": f"message_{i} " + ("x" * 60)} for i in range(6)]
        res = compiler.compile("SYS", history)
        self.assertLessEqual(res.total_tokens, 60)
        self.assertGreater(res.dropped_count, 0)
        self.assertIn("message_5", res.messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for context-compiler.

Run with:
    python scripts/run-labs.py --node context-compiler --mode bugs
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_timestamp_prefix_cache_thrashing() -> None:
    print("=== Drill 1: Dynamic Timestamp in System Prompt Breaking Prefix KV Cache ===")
    naive_hashes = [
        hashlib.sha256(f"NOW=2026-01-01T12:00:0{t}\nYou are an agent.".encode()).hexdigest()[:16]
        for t in range(5)
    ]
    naive_hit_rate = (len(naive_hashes) - len(set(naive_hashes))) / (len(naive_hashes) - 1)
    print(f"[BUG] Putting live timestamp at system[0] -> prefix cache hit rate = {naive_hit_rate:.0%}")
    assert naive_hit_rate == 0.0

    compiler = solution.ContextCompiler(max_tokens=300)
    static_sys = "You are a deterministic coding agent."
    fixed_hashes = [
        compiler.compile(static_sys, [{"role": "user", "content": f"step {t}"}], dynamic_footer=f"NOW=12:00:0{t}").prefix_hash
        for t in range(5)
    ]
    fixed_hit_rate = (len(fixed_hashes) - len(set(fixed_hashes))) / (len(fixed_hashes) - 1)
    print(f"[FIX] Moving dynamic metadata to tail footer -> prefix cache hit rate = {fixed_hit_rate:.0%}\n")
    assert fixed_hit_rate == 1.0


def drill_2_huge_log_budget_overflow() -> None:
    print("=== Drill 2: 12KB Pytest Log Blowing Context Window Without Externalization ===")
    huge_log = "\n".join(f"test_{i:04d} PASSED" if i != 180 else "test_0180 FAILED AssertionError" for i in range(400))
    naive_tokens = solution.approx_tokens(huge_log)
    print(f"[BUG] Naive raw tool append consumes {naive_tokens} tokens (overflows 300-token budget!).")
    assert naive_tokens > 300

    compiler = solution.ContextCompiler(max_tokens=300, externalize_threshold_chars=120)
    compiled = compiler.compile("SYS", [{"role": "user", "content": "run pytest"}, {"role": "tool", "content": huge_log}])
    assert compiled.total_tokens <= 300
    assert len(compiled.artifact_store) == 1
    handle = next(iter(compiled.artifact_store))
    idx = huge_log.index("FAILED")
    recovered = compiler.read_artifact(handle, max(0, idx - 15), 50)
    assert "FAILED" in recovered
    print(f"[FIX] Externalized to {handle}: compiled_tokens={compiled.total_tokens} <= 300; slice recovery='{recovered.strip()}'")


if __name__ == "__main__":
    drill_1_timestamp_prefix_cache_thrashing()
    drill_2_huge_log_budget_overflow()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: Token-Budget ContextCompiler with Prefix Stability & Output Externalization."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def approx_tokens(text: str) -> int:
    """Estimate token count conservatively (~4 chars per token, minimum 1)."""
    return max(1, (len(text) + 3) // 4)


@dataclass
class CompiledContext:
    messages: list[dict[str, str]]
    total_tokens: int
    prefix_hash: str
    artifact_store: dict[str, str]
    dropped_count: int = 0


class ContextCompiler:
    """Compile append-only message history into a budgeted, prefix-cache-stable prompt view."""

    def __init__(self, *, max_tokens: int = 400, externalize_threshold_chars: int = 240) -> None:
        self.max_tokens = max_tokens
        self.externalize_threshold_chars = externalize_threshold_chars
        self.artifact_store: dict[str, str] = {}

    def externalize_if_large(self, content: str) -> str:
        """Spill oversized tool content into artifact_store and return a compact deterministic handle."""
        if len(content) <= self.externalize_threshold_chars:
            return content
        handle = "art_" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:10]
        self.artifact_store[handle] = content
        head = content[:80].replace("\n", " ")
        return f"[EXTERNALIZED handle={handle} chars={len(content)} preview='{head}...']"

    def read_artifact(self, handle: str, start: int = 0, length: int = 200) -> str:
        """Read a character slice from an externalized artifact handle safely."""
        if handle not in self.artifact_store:
            raise KeyError(f"Unknown artifact handle: {handle}")
        start = max(0, start)
        length = max(0, length)
        return self.artifact_store[handle][start : start + length]

    def compile(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        *,
        dynamic_footer: str | None = None,
    ) -> CompiledContext:
        # 1. Pin immutable static system prompt at index 0 for KV Prefix Cache stability
        pinned = [{"role": "system", "content": system_prompt}]
        prefix_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]

        # 2. Externalize oversized tool outputs without mutating caller input
        processed: list[dict[str, str]] = []
        for msg in history:
            content = msg["content"]
            if msg.get("role") == "tool":
                content = self.externalize_if_large(content)
            processed.append({"role": msg["role"], "content": content})

        # 3. Reserve budget for pinned static prefix and optional tail dynamic footer
        used = approx_tokens(system_prompt)
        footer_msgs: list[dict[str, str]] = []
        if dynamic_footer:
            footer_cost = approx_tokens(dynamic_footer)
            if used + footer_cost <= self.max_tokens:
                footer_msgs.append({"role": "user", "content": dynamic_footer})
                used += footer_cost

        # 4. Keep as many most-recent turns as fit within max_tokens
        kept_rev: list[dict[str, str]] = []
        for msg in reversed(processed):
            cost = approx_tokens(msg["content"])
            if used + cost <= self.max_tokens:
                kept_rev.append(msg)
                used += cost
            else:
                break

        dropped_count = len(processed) - len(kept_rev)
        final_messages = pinned + list(reversed(kept_rev)) + footer_msgs
        return CompiledContext(
            messages=final_messages,
            total_tokens=used,
            prefix_hash=prefix_hash,
            artifact_store=dict(self.artifact_store),
            dropped_count=dropped_count,
        )
```

</details>
