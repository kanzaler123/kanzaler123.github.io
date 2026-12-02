---
noteTitle: 动手实验代码
order: 1
---

# Agent 前缀与 KV 协同 · 动手实验代码

## Lab · 多轮 Agent 前缀与 KV 缓存 TTL 保活仿真 (`agentic-prefix-kv`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node agentic-prefix-kv` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，按 docstring 补全链式前缀块哈希、`PrefixKVCache`（含 Continuum 风格 TTL 保活与高水位驱逐）及多轮工作负载仿真；
  3. 反复运行 `python scripts/run-labs.py --node agentic-prefix-kv` 直到全部测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node agentic-prefix-kv --mode bugs`，观察动态时间戳破坏前缀、非链式哈希错误碰撞以及 `TTL=0` 提前驱逐风暴；
  5. 如卡壳，可对照 `solution.py` 核对实现细节。

## 实验目标
1. 实现链式前缀块哈希 `chunk_prefix_hashes`（对应 vLLM APC / LMCache `H_i = sha256(H_{i-1} || chunk_i)`），确保前序任意 Token 变更都会使后续块哈希级联失效。
2. 实现有界容量的 `PrefixKVCache`，支持最长连续前缀匹配与 **Continuum KV Cache TTL 保活策略**（在工具等待窗口内优先驱逐已过期块，仅在全池被钉驻时按最早过期时间优雅回退）。
3. 量化对比多轮工具调用 Agent 在 `TTL=0`（立即驱逐）与 `TTL > tool_wait_s`（保活）下的缓存命中率、重算 Token 节省量与平均作业完成时间（JCT）。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): Multi-Turn Agent Prefix KV Cache with Continuum TTL Keepalive.

Complete all TODO functions/methods below so `test_correctness.py` passes!
Run:
    python scripts/run-labs.py --node agentic-prefix-kv
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TurnEvent:
    """One LLM inference turn inside a multi-turn Agent session."""

    session_id: str
    turn_idx: int
    start_time: float  # seconds
    tokens: tuple[int, ...]
    tool_wait_s: float = 0.0


@dataclass
class CacheBlockMeta:
    """Metadata for a single cached KV prefix block."""

    block_hash: str
    last_access: float
    pin_until: float


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregate multi-turn serving metrics for comparing KV policies."""

    total_prompt_tokens: int
    cached_tokens: int
    recomputed_tokens: int
    hit_rate: float
    evictions: int
    avg_jct_ms: float


def chunk_prefix_hashes(tokens: Sequence[int], block_size: int = 4) -> list[str]:
    """Compute chained content hashes for all complete blocks of size `block_size`.

    Requirements:
    - Validate `block_size > 0` (raise `ValueError` otherwise).
    - Ignore trailing tokens that do not fill a complete block (`len(tokens) // block_size`).
    - Each block hash MUST chain from the previous block hash:
        `prev = "GENESIS"`
        `h_i = sha256(f"{prev}|" + ",".join(map(str, block_tokens))).hexdigest()[:16]`
      so modifying any earlier token invalidates every downstream block hash.
    """
    raise NotImplementedError("TODO: implement chained block prefix hashing")


class PrefixKVCache:
    """Fixed-capacity Prefix KV Cache with Continuum-style TTL keepalive for tool waits."""

    def __init__(self, capacity_blocks: int, block_size: int = 4, ttl_s: float = 0.0) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self.ttl_s = ttl_s
        self.blocks: dict[str, CacheBlockMeta] = {}

    def match_and_touch(self, tokens: Sequence[int], now: float) -> int:
        """Match the longest contiguous cached prefix and refresh `last_access`.

        Requirements:
        - Compute chained block hashes via `chunk_prefix_hashes(tokens, self.block_size)`.
        - Walk blocks in order from block 0; stop immediately at the FIRST cache miss
          (prefix KV attention requires an unbroken prefix from index 0).
        - For every hit block, update `meta.last_access = now`.
        - Return `matched_blocks * self.block_size`.
        """
        raise NotImplementedError("TODO: implement longest-prefix match and LRU touch")

    def _evict_one(self, now: float, protected: set[str]) -> bool:
        """Evict one resident block not in `protected`.

        Continuum TTL policy:
        1. Prefer expired blocks (`meta.pin_until <= now`) and evict the one with the
           smallest `(meta.last_access, block_hash)` (LRU among expired blocks).
        2. If ALL candidate blocks are still pinned (`meta.pin_until > now`), fall back
           to evicting the block with the smallest `(meta.pin_until, meta.last_access, block_hash)`
           so high memory pressure never deadlocks.
        3. Return True if a block was evicted, False if no candidate was available.
        """
        raise NotImplementedError("TODO: implement TTL-aware eviction with graceful fallback")

    def insert_and_pin(
        self,
        tokens: Sequence[int],
        now: float,
        ttl_override: float | None = None,
    ) -> int:
        """Insert/refresh all full blocks of `tokens` and pin them until `now + ttl`.

        Requirements:
        - Effective `ttl = self.ttl_s if ttl_override is None else ttl_override`.
        - If a block already exists, update `last_access = now` and
          `pin_until = max(meta.pin_until, now + ttl)`.
        - Before inserting a new block when `len(self.blocks) >= self.capacity_blocks`,
          evict one block using `_evict_one(now, protected=current_request_hashes)`.
          If eviction cannot free space (e.g. single sequence exceeds capacity), stop
          inserting additional new blocks while staying `<= self.capacity_blocks`.
        - Return total number of evictions triggered by this call.
        """
        raise NotImplementedError("TODO: implement insert_and_pin with capacity eviction")


def simulate_agent_workload(
    events: Sequence[TurnEvent],
    capacity_blocks: int,
    block_size: int = 4,
    ttl_s: float = 0.0,
    prefill_ms_per_token: float = 0.5,
    decode_ms_per_turn: float = 20.0,
) -> SimulationMetrics:
    """Replay a multi-turn Agent workload and quantify KV reuse, evictions, and JCT.

    Requirements:
    - Sort events by `(ev.start_time, ev.session_id, ev.turn_idx)`.
    - For each event:
      1. `cached = cache.match_and_touch(ev.tokens, now=ev.start_time)`
      2. `recomputed = len(ev.tokens) - cached`
      3. `turn_ms = recomputed * prefill_ms_per_token + decode_ms_per_turn`
      4. `end_time_s = ev.start_time + turn_ms / 1000.0`
      5. Continuum TTL policy: apply `ttl_override = ttl_s if ev.tool_wait_s > 0.0 else 0.0`
         so only paused multi-turn Agent sessions awaiting tool results pin their KV blocks,
         while finished single-turn requests remain immediately evictable under memory pressure!
         Call `evictions += cache.insert_and_pin(ev.tokens, now=end_time_s, ttl_override=ev_ttl)`.
      6. Track each session's earliest `start_time` and latest `end_time_s`.
    - Compute:
      - `hit_rate = cached_tokens / total_prompt_tokens` (0.0 if empty)
      - `avg_jct_ms = mean((session_end_s - session_start_s) * 1000.0)` across sessions.
    """
    raise NotImplementedError("TODO: implement multi-turn agent KV workload simulator")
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
TurnEvent = TARGET.TurnEvent
PrefixKVCache = TARGET.PrefixKVCache
chunk_prefix_hashes = TARGET.chunk_prefix_hashes
simulate_agent_workload = TARGET.simulate_agent_workload


class TestAgenticPrefixKV(unittest.TestCase):
    def test_chained_prefix_hash_invalidates_downstream_on_token0_change(self):
        base = (10, 11, 12, 13, 20, 21, 22, 23, 30, 31)  # 2 full blocks + 2 tail tokens
        busted = (99, 11, 12, 13, 20, 21, 22, 23, 30, 31)
        h_base = chunk_prefix_hashes(base, block_size=4)
        h_busted = chunk_prefix_hashes(busted, block_size=4)
        self.assertEqual(len(h_base), 2)
        self.assertEqual(len(h_busted), 2)
        self.assertNotEqual(h_base[0], h_busted[0])
        # Chaining invariant: identical second block tokens still produce different hashes!
        self.assertNotEqual(h_base[1], h_busted[1])

    def test_prefix_match_stops_at_first_miss(self):
        cache = PrefixKVCache(capacity_blocks=8, block_size=4, ttl_s=5.0)
        seq = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
        cache.insert_and_pin(seq, now=1.0)
        # Same first block, different second block, same third block -> only block 0 matches!
        diverged = (1, 2, 3, 4, 99, 6, 7, 8, 9, 10, 11, 12)
        self.assertEqual(cache.match_and_touch(diverged, now=2.0), 4)
        self.assertEqual(cache.match_and_touch(seq, now=2.1), 12)

    def test_ttl_keepalive_beats_immediate_eviction_during_tool_wait(self):
        # Agent A has a 3-block (12 tokens) prefix and pauses 2.5s for a sandbox tool call.
        # Meanwhile short single-turn noise requests flood the 5-block cache!
        agent_t0 = tuple(range(100, 112))  # 3 blocks
        agent_t1 = agent_t0 + (200, 201, 202, 203)  # 4 blocks (reuses 3 blocks)
        events = [
            TurnEvent("agent-A", 0, 0.0, agent_t0, tool_wait_s=2.5),
            # Noise requests arrive during agent-A's 2.5s tool pause (each needs 2 blocks)
            TurnEvent("noise-1", 0, 0.5, (501, 502, 503, 504, 505, 506, 507, 508)),
            TurnEvent("noise-2", 0, 1.0, (601, 602, 603, 604, 605, 606, 607, 608)),
            TurnEvent("noise-3", 0, 1.5, (701, 702, 703, 704, 705, 706, 707, 708)),
            # Agent A resumes at t=2.5s
            TurnEvent("agent-A", 1, 2.5, agent_t1, tool_wait_s=0.0),
        ]
        # Immediate eviction (ttl_s=0.0): noise evicts agent-A's prefix before t=2.5s
        m_no_ttl = simulate_agent_workload(events, capacity_blocks=5, block_size=4, ttl_s=0.0)
        # Continuum TTL keepalive (ttl_s=3.5s): agent-A's 3 blocks stay pinned; noise evicts older noise
        m_ttl = simulate_agent_workload(events, capacity_blocks=5, block_size=4, ttl_s=3.5)

        self.assertEqual(m_no_ttl.cached_tokens, 0)
        self.assertEqual(m_ttl.cached_tokens, 12)
        self.assertGreater(m_ttl.hit_rate, m_no_ttl.hit_rate)
        self.assertLess(m_ttl.recomputed_tokens, m_no_ttl.recomputed_tokens)
        self.assertLess(m_ttl.avg_jct_ms, m_no_ttl.avg_jct_ms)

    def test_all_pinned_overflow_falls_back_gracefully_without_deadlock(self):
        cache = PrefixKVCache(capacity_blocks=2, block_size=4, ttl_s=100.0)
        cache.insert_and_pin((1, 2, 3, 4, 5, 6, 7, 8), now=0.0)  # pins until t=100
        evicted = cache.insert_and_pin((9, 10, 11, 12), now=1.0)  # must evict 1 pinned block
        self.assertEqual(evicted, 1)
        self.assertLessEqual(len(cache.blocks), 2)

    def test_conservation_and_multi_turn_jct_accounting(self):
        sys_prefix = tuple(range(1, 9))  # 2 blocks
        events = [
            TurnEvent("s1", 0, 0.0, sys_prefix + (10, 11, 12, 13)),
            TurnEvent("s1", 1, 1.0, sys_prefix + (10, 11, 12, 13, 14, 15, 16, 17)),
            TurnEvent("s2", 0, 0.2, sys_prefix + (20, 21, 22, 23)),
        ]
        m = simulate_agent_workload(events, capacity_blocks=16, block_size=4, ttl_s=5.0)
        self.assertEqual(m.cached_tokens + m.recomputed_tokens, m.total_prompt_tokens)
        # s2 reuses 8 tokens of sys_prefix; s1 turn 1 reuses 12 tokens -> total cached = 20
        self.assertEqual(m.cached_tokens, 20)
        self.assertAlmostEqual(m.hit_rate, 20 / 40, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`agentic-prefix-kv`).

Demonstrates 3 real production Prefix KV Cache bugs against `solution.py`:
  1. Dynamic timestamp at token 0 busts 100% of multi-turn prefix cache hits.
  2. Unchained per-block hashing causes silent KV corruption (false-positive cache hit).
  3. Immediate eviction (TTL=0) during sandbox tool waits causes recompute storm vs Continuum TTL.
"""

from __future__ import annotations

import hashlib
from solution import TurnEvent, chunk_prefix_hashes, simulate_agent_workload


def drill_1_timestamp_prefix_bust() -> None:
    base_sys = tuple(range(1, 17))  # 16-token system prompt (4 blocks)
    stable_events = [
        TurnEvent("a1", t, t * 1.0, base_sys + tuple(range(100, 100 + 4 * (t + 1))))
        for t in range(4)
    ]
    busted_events = [
        TurnEvent("a1", t, t * 1.0, (9000 + t,) + base_sys[1:] + tuple(range(100, 100 + 4 * (t + 1))))
        for t in range(4)
    ]
    m_stable = simulate_agent_workload(stable_events, capacity_blocks=32, block_size=4, ttl_s=5.0)
    m_busted = simulate_agent_workload(busted_events, capacity_blocks=32, block_size=4, ttl_s=5.0)
    assert m_stable.hit_rate > 0.60 and m_busted.hit_rate == 0.0
    print(
        f"[BUG 1 REPRODUCED] Dynamic timestamp at token 0: "
        f"stable_hit={m_stable.hit_rate:.1%} -> busted_hit={m_busted.hit_rate:.1%}"
    )


def drill_2_unchained_hash_collision() -> None:
    def buggy_unchained_hashes(tokens: tuple[int, ...], block_size: int = 4) -> list[str]:
        return [
            hashlib.sha256(str(tokens[i : i + block_size]).encode()).hexdigest()[:16]
            for i in range(0, len(tokens) - block_size + 1, block_size)
        ]

    seq_a = (1, 2, 3, 4, 50, 51, 52, 53)
    seq_b = (9, 9, 9, 9, 50, 51, 52, 53)  # Different block 0 -> KV of block 1 is DIFFERENT!
    bad_a, bad_b = buggy_unchained_hashes(seq_a), buggy_unchained_hashes(seq_b)
    good_a, good_b = chunk_prefix_hashes(seq_a), chunk_prefix_hashes(seq_b)
    assert bad_a[1] == bad_b[1], "Expected unchained hash to falsely collide on block 1"
    assert good_a[1] != good_b[1], "Chained hash must distinguish different prefix histories"
    print(
        f"[BUG 2 REPRODUCED] Unchained hash falsely collides block 1 ({bad_a[1]} == {bad_b[1]}); "
        f"chained hash separates them ({good_a[1]} != {good_b[1]})"
    )


def drill_3_zero_ttl_tool_wait_storm() -> None:
    agent_prefix = tuple(range(10, 22))
    events = [
        TurnEvent("coder", 0, 0.0, agent_prefix, tool_wait_s=2.0),
        TurnEvent("bg-1", 0, 0.4, (301, 302, 303, 304, 305, 306, 307, 308)),
        TurnEvent("bg-2", 0, 0.8, (401, 402, 403, 404, 405, 406, 407, 408)),
        TurnEvent("bg-3", 0, 1.2, (501, 502, 503, 504, 505, 506, 507, 508)),
        TurnEvent("coder", 1, 2.0, agent_prefix + (99, 98, 97, 96)),
    ]
    m0 = simulate_agent_workload(events, capacity_blocks=5, block_size=4, ttl_s=0.0)
    m_ttl = simulate_agent_workload(events, capacity_blocks=5, block_size=4, ttl_s=3.0)
    assert m0.cached_tokens == 0 and m_ttl.cached_tokens == 12
    print(
        f"[BUG 3 REPRODUCED] Tool-wait eviction storm: "
        f"TTL=0 cached={m0.cached_tokens} tok (recompute={m0.recomputed_tokens}) vs "
        f"TTL=3s cached={m_ttl.cached_tokens} tok (recompute={m_ttl.recomputed_tokens})"
    )


if __name__ == "__main__":
    drill_1_timestamp_prefix_bust()
    drill_2_unchained_hash_collision()
    drill_3_zero_ttl_tool_wait_storm()
    print("All 3 Prefix KV fault-injection drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): Multi-Turn Agent Prefix KV Cache with Continuum TTL Keepalive."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TurnEvent:
    """One LLM inference turn inside a multi-turn Agent session."""

    session_id: str
    turn_idx: int
    start_time: float  # seconds
    tokens: tuple[int, ...]
    tool_wait_s: float = 0.0


@dataclass
class CacheBlockMeta:
    """Metadata for a single cached KV prefix block."""

    block_hash: str
    last_access: float
    pin_until: float


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregate multi-turn serving metrics for comparing KV policies."""

    total_prompt_tokens: int
    cached_tokens: int
    recomputed_tokens: int
    hit_rate: float
    evictions: int
    avg_jct_ms: float


def chunk_prefix_hashes(tokens: Sequence[int], block_size: int = 4) -> list[str]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    n_blocks = len(tokens) // block_size
    hashes: list[str] = []
    prev = "GENESIS"
    for i in range(n_blocks):
        chunk = tokens[i * block_size : (i + 1) * block_size]
        payload = f"{prev}|" + ",".join(str(t) for t in chunk)
        h = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        hashes.append(h)
        prev = h
    return hashes


class PrefixKVCache:
    """Fixed-capacity Prefix KV Cache with Continuum-style TTL keepalive for tool waits."""

    def __init__(self, capacity_blocks: int, block_size: int = 4, ttl_s: float = 0.0) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self.ttl_s = ttl_s
        self.blocks: dict[str, CacheBlockMeta] = {}

    def match_and_touch(self, tokens: Sequence[int], now: float) -> int:
        hashes = chunk_prefix_hashes(tokens, self.block_size)
        matched = 0
        for h in hashes:
            meta = self.blocks.get(h)
            if meta is None:
                break
            meta.last_access = now
            matched += 1
        return matched * self.block_size

    def _evict_one(self, now: float, protected: set[str]) -> bool:
        candidates = [
            meta for h, meta in self.blocks.items() if h not in protected
        ]
        if not candidates:
            return False
        expired = [m for m in candidates if m.pin_until <= now]
        if expired:
            victim = min(expired, key=lambda m: (m.last_access, m.block_hash))
        else:
            victim = min(candidates, key=lambda m: (m.pin_until, m.last_access, m.block_hash))
        del self.blocks[victim.block_hash]
        return True

    def insert_and_pin(
        self,
        tokens: Sequence[int],
        now: float,
        ttl_override: float | None = None,
    ) -> int:
        ttl = self.ttl_s if ttl_override is None else ttl_override
        hashes = chunk_prefix_hashes(tokens, self.block_size)
        protected = set(hashes)
        evictions = 0
        for h in hashes:
            if h in self.blocks:
                meta = self.blocks[h]
                meta.last_access = now
                meta.pin_until = max(meta.pin_until, now + ttl)
                continue
            if len(self.blocks) >= self.capacity_blocks:
                if not self._evict_one(now, protected):
                    break
                evictions += 1
            self.blocks[h] = CacheBlockMeta(
                block_hash=h,
                last_access=now,
                pin_until=now + ttl,
            )
        return evictions


def simulate_agent_workload(
    events: Sequence[TurnEvent],
    capacity_blocks: int,
    block_size: int = 4,
    ttl_s: float = 0.0,
    prefill_ms_per_token: float = 0.5,
    decode_ms_per_turn: float = 20.0,
) -> SimulationMetrics:
    cache = PrefixKVCache(capacity_blocks=capacity_blocks, block_size=block_size, ttl_s=ttl_s)
    ordered = sorted(events, key=lambda ev: (ev.start_time, ev.session_id, ev.turn_idx))

    total_prompt = 0
    total_cached = 0
    total_recomputed = 0
    total_evictions = 0
    sess_start: dict[str, float] = {}
    sess_end: dict[str, float] = {}

    for ev in ordered:
        cached = cache.match_and_touch(ev.tokens, now=ev.start_time)
        recomputed = len(ev.tokens) - cached
        turn_ms = recomputed * prefill_ms_per_token + decode_ms_per_turn
        end_time_s = ev.start_time + turn_ms / 1000.0
        ev_ttl = ttl_s if ev.tool_wait_s > 0.0 else 0.0
        total_evictions += cache.insert_and_pin(ev.tokens, now=end_time_s, ttl_override=ev_ttl)

        total_prompt += len(ev.tokens)
        total_cached += cached
        total_recomputed += recomputed

        if ev.session_id not in sess_start:
            sess_start[ev.session_id] = ev.start_time
        sess_end[ev.session_id] = max(sess_end.get(ev.session_id, end_time_s), end_time_s)

    hit_rate = (total_cached / total_prompt) if total_prompt > 0 else 0.0
    if sess_start:
        avg_jct_ms = (
            sum((sess_end[sid] - sess_start[sid]) * 1000.0 for sid in sess_start)
            / len(sess_start)
        )
    else:
        avg_jct_ms = 0.0

    return SimulationMetrics(
        total_prompt_tokens=total_prompt,
        cached_tokens=total_cached,
        recomputed_tokens=total_recomputed,
        hit_rate=hit_rate,
        evictions=total_evictions,
        avg_jct_ms=avg_jct_ms,
    )
```

</details>
