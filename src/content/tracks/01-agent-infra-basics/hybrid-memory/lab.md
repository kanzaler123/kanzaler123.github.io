---
noteTitle: 动手实验代码
order: 1
---

# 混合检索与跨会话记忆 · 动手实验代码

## Lab · SQLite FTS5 + 纯 Python 余弦向量 + RRF 混合记忆引擎 (`hybrid-memory`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 内置 `sqlite3` FTS5，零第三方向量库、零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node hybrid-memory`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `cosine_similarity`、`rrf_fuse`、`evaluate_recall_at_k` 与 `HybridMemoryEngine` 方法
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node hybrid-memory --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node hybrid-memory --mode bugs`

## 实验目标
1. 实现 SQLite FTS5 `bm25()` 稀疏检索（含符号安全转义与中英文分词适配）与纯 Python 余弦稠密检索。
2. 实现无参倒数排名融合 `RRF` 与 `Recall@K` 评测指标，验证混合检索在精确符号 + 语义改写查询集上超越单路。
3. 实现冲突记忆软覆盖（`supersedes_id`），防止过时事实污染检索结果。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: SQLite FTS5 + Pure-Python Cosine Vector + RRF Hybrid Memory & Recall@K.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node hybrid-memory
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors (0.0 if either norm is 0; raise ValueError on mismatch)."""
    # TODO(Kata): Implement pure-Python cosine similarity without third-party libraries.
    raise NotImplementedError("TODO(Kata): implement cosine_similarity")


def default_embed(text: str, dim: int = 128) -> list[float]:
    """Deterministic zero-dependency hash embedding (already provided as baseline feature encoder)."""
    vec = [0.0] * dim
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    features: list[str] = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", norm)
    if len(norm) >= 3:
        features.extend(norm[i : i + 3] for i in range(len(norm) - 2))
    if not features:
        features = [norm]
    for feat in features:
        idx = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little") % dim
        vec[idx] += 1.0
    mag = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / mag for v in vec]


def rrf_fuse(
    bm25_ids: Sequence[str],
    dense_ids: Sequence[str],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse two ranked doc_id lists using Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d)).

    Return list of (doc_id, score) sorted descending by score (tie-break ascending by doc_id).
    """
    # TODO(Kata): Implement RRF fusion.
    raise NotImplementedError("TODO(Kata): implement rrf_fuse")


def evaluate_recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Return Recall@K = |retrieved[:k] ∩ relevant| / |relevant| (0.0 if k <= 0 or relevant is empty)."""
    # TODO(Kata): Implement Recall@K metric calculation.
    raise NotImplementedError("TODO(Kata): implement evaluate_recall_at_k")


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    text: str
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridMemoryEngine:
    """SQLite FTS5 (BM25) + Pure-Python Cosine Vector + RRF hybrid memory with superseding governance."""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        embed_fn: Callable[[str], list[float]] = default_embed,
        rrf_k: int = 60,
    ) -> None:
        self.conn = sqlite3.connect(db_path)
        self.embed_fn = embed_fn
        self.rrf_k = rrf_k
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                doc_id UNINDEXED,
                indexed_tokens,
                tokenize='unicode61'
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "HybridMemoryEngine":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def upsert(
        self,
        doc_id: str,
        text: str,
        *,
        title: str = "",
        supersedes_id: str | None = None,
    ) -> None:
        """Insert/replace document in both docs and docs_fts. If supersedes_id is given,
        mark the old doc inactive (active=0, superseded_by=doc_id) and delete it from docs_fts.
        """
        # TODO(Kata): Implement dual-index upsert with conflict superseding.
        raise NotImplementedError("TODO(Kata): implement HybridMemoryEngine.upsert")

    def bm25_search(self, query: str, limit: int = 10) -> list[str]:
        """Sanitize query tokens, search active docs via FTS5 MATCH ordered by bm25(docs_fts) ASC."""
        # TODO(Kata): Implement FTS5 BM25 sparse search.
        raise NotImplementedError("TODO(Kata): implement HybridMemoryEngine.bm25_search")

    def dense_search(self, query: str, limit: int = 10) -> list[str]:
        """Rank all active docs by cosine_similarity(embed(query), doc_embedding) descending."""
        # TODO(Kata): Implement pure-Python cosine dense search.
        raise NotImplementedError("TODO(Kata): implement HybridMemoryEngine.dense_search")

    def search(self, query: str, *, top_k: int = 5, candidate_k: int = 20) -> list[SearchHit]:
        """Run BM25 + Dense candidate retrieval, merge via rrf_fuse, and return top_k SearchHit items."""
        # TODO(Kata): Implement hybrid search combining bm25_search, dense_search, and rrf_fuse.
        raise NotImplementedError("TODO(Kata): implement HybridMemoryEngine.search")
```

## `test_correctness.py`

```python
"""Correctness test suite for hybrid-memory Kata."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
HybridMemoryEngine = MOD.HybridMemoryEngine
cosine_similarity = MOD.cosine_similarity
evaluate_recall_at_k = MOD.evaluate_recall_at_k
rrf_fuse = MOD.rrf_fuse


class TestHybridMemory(unittest.TestCase):
    def test_cosine_similarity_properties(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0, places=5)
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_rrf_fuse_promotes_consensus_document(self):
        # d_both ranks #2 in both lists -> 2/(60+2)=0.03226 > single-list #1 (1/61=0.01639)
        fused = rrf_fuse(["d_bm25_only", "d_both"], ["d_dense_only", "d_both"], k=60)
        self.assertEqual(fused[0][0], "d_both")
        self.assertAlmostEqual(fused[0][1], 2.0 / 62.0, places=6)

    def test_evaluate_recall_at_k(self):
        self.assertAlmostEqual(evaluate_recall_at_k(["a", "b", "c", "d"], {"b", "d"}, k=2), 0.5)
        self.assertAlmostEqual(evaluate_recall_at_k(["a", "b", "c", "d"], {"b", "d"}, k=4), 1.0)
        self.assertEqual(evaluate_recall_at_k(["a"], set(), k=3), 0.0)

    def test_hybrid_outperforms_single_mode_across_exact_and_semantic_queries(self):
        # Controlled semantic embedding where synonyms map to the same basis axis
        semantic_axes = {
            "gpu_mem": ["pagedattention", "显存碎片", "kv", "fragmentation", "block"],
            "auth": ["oauth", "token", "login", "认证"],
            "sandbox": ["docker", "seccomp", "isolation", "沙箱"],
        }

        def controlled_embed(text: str) -> list[float]:
            low = text.lower()
            return [
                float(sum(1 for kw in kws if kw in low))
                for kws in semantic_axes.values()
            ]

        with HybridMemoryEngine(":memory:", embed_fn=controlled_embed, rrf_k=60) as engine:
            engine.upsert("doc_err", "Check CUDA_ERROR_ILLEGAL_ADDRESS bounds in kernel.", title="GPU Error")
            engine.upsert("doc_kv", "Use PagedAttention block tables for KV cache allocation.", title="KV Cache")
            engine.upsert("doc_auth", "Rotate OAuth token every 15 minutes.", title="Auth")
            engine.upsert("doc_sbx", "Run untrusted code inside hardened Docker sandbox.", title="Sandbox")

            # Query 1: Exact symbol (BM25 nails doc_err; semantic vector is zero)
            q1_bm25 = engine.bm25_search("CUDA_ERROR_ILLEGAL_ADDRESS", limit=2)
            self.assertEqual(q1_bm25[0], "doc_err")

            # Query 2: Semantic paraphrase (zero lexical overlap with doc_kv, dense nails doc_kv)
            q2_dense = engine.dense_search("如何解决显存碎片问题", limit=2)
            self.assertEqual(q2_dense[0], "doc_kv")

            # Hybrid search achieves Recall@2 = 1.0 on BOTH queries!
            h1 = [h.doc_id for h in engine.search("CUDA_ERROR_ILLEGAL_ADDRESS", top_k=2)]
            h2 = [h.doc_id for h in engine.search("如何解决显存碎片问题", top_k=2)]
            avg_recall = (
                evaluate_recall_at_k(h1, {"doc_err"}, k=2)
                + evaluate_recall_at_k(h2, {"doc_kv"}, k=2)
            ) / 2.0
            self.assertEqual(avg_recall, 1.0)

    def test_superseding_deactivates_stale_memory(self):
        with HybridMemoryEngine(":memory:") as engine:
            engine.upsert("m_old", "Always manage Python with conda environments.", title="Pref")
            engine.upsert("m_new", "Migrated all Python projects to uv.", title="Pref", supersedes_id="m_old")
            hits = engine.search("conda Python environment", top_k=5)
            ids = [h.doc_id for h in hits]
            self.assertNotIn("m_old", ids)
            self.assertIn("m_new", ids)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for hybrid-memory.

Run with:
    python scripts/run-labs.py --node hybrid-memory --mode bugs
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_fts5_symbol_crash_and_single_mode_blindspot() -> None:
    print("=== Drill 1: Raw FTS5 Punctuation Crash & Single-Modal Recall Blind Spot ===")
    raw_conn = sqlite3.connect(":memory:")
    raw_conn.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
    raw_conn.execute("INSERT INTO t VALUES ('MCP error code -32602 invalid params')")
    try:
        # Unquoted '-32602' is parsed by FTS5 as NOT column 32602 -> OperationalError!
        raw_conn.execute("SELECT * FROM t WHERE t MATCH 'code: -32602'").fetchall()
    except sqlite3.OperationalError as exc:
        print(f"[BUG] Unsanitized FTS5 MATCH crashed on punctuation/minus sign: {exc}")
    finally:
        raw_conn.close()

    with solution.HybridMemoryEngine(":memory:") as eng:
        eng.upsert("d1", "MCP error code -32602 invalid params", title="MCP")
        eng.upsert("d2", "vLLM prefix cache uses 16-token blocks", title="KV")
        hits = eng.search("code: -32602", top_k=2)
        assert hits and hits[0].doc_id == "d1"
        print(f"[FIX] Sanitized FTS5 + RRF safely retrieved top hit={hits[0].doc_id} (rrf={hits[0].rrf_score})\n")


def drill_2_stale_memory_poisoning() -> None:
    print("=== Drill 2: Memory Poisoning When Outdated Facts Are Not Superseded ===")
    with solution.HybridMemoryEngine(":memory:") as eng_bad:
        eng_bad.upsert("pref_v1", "Team standard tool is conda for Python deps", title="Env")
        eng_bad.upsert("pref_v2", "Team migrated to uv for Python deps", title="Env")
        polluted = [h.doc_id for h in eng_bad.search("conda Python deps", top_k=2)]
        assert "pref_v1" in polluted
        print(f"[BUG] Without supersedes_id, stale fact pref_v1 still ranks top: {polluted}")

    with solution.HybridMemoryEngine(":memory:") as eng_good:
        eng_good.upsert("pref_v1", "Team standard tool is conda for Python deps", title="Env")
        eng_good.upsert("pref_v2", "Team migrated to uv for Python deps", title="Env", supersedes_id="pref_v1")
        clean = [h.doc_id for h in eng_good.search("conda Python deps", top_k=2)]
        assert "pref_v1" not in clean and "pref_v2" in clean
        print(f"[FIX] With supersedes_id tombstoning, only current truth is returned: {clean}")


if __name__ == "__main__":
    drill_1_fts5_symbol_crash_and_single_mode_blindspot()
    drill_2_stale_memory_poisoning()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: SQLite FTS5 + Pure-Python Cosine Vector + RRF Hybrid Memory & Recall@K."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors (0.0 if zero norm)."""
    if len(a) != len(b) or not a:
        raise ValueError("Vectors must be non-empty and have identical dimension")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def default_embed(text: str, dim: int = 128) -> list[float]:
    """Deterministic zero-dependency hash embedding combining word tokens and char trigrams."""
    vec = [0.0] * dim
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    features: list[str] = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", norm)
    if len(norm) >= 3:
        features.extend(norm[i : i + 3] for i in range(len(norm) - 2))
    if not features:
        features = [norm]
    for feat in features:
        idx = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little") % dim
        vec[idx] += 1.0
    mag = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / mag for v in vec]


def rrf_fuse(
    bm25_ids: Sequence[str],
    dense_ids: Sequence[str],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse ranked lists using Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d))."""
    scores: dict[str, float] = {}
    for rank, doc_id in enumerate(bm25_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def evaluate_recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Compute Recall@K = |retrieved[:k] ∩ relevant| / |relevant|."""
    if k <= 0 or not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / len(relevant)


def _tokenize_for_fts(text: str) -> str:
    """Split ASCII identifiers and individual CJK characters so FTS5 unicode61 indexes both."""
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text)
    return " ".join(tokens)


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    text: str
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridMemoryEngine:
    """SQLite FTS5 (BM25) + Pure-Python Cosine Vector + RRF hybrid memory with superseding governance."""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        embed_fn: Callable[[str], list[float]] = default_embed,
        rrf_k: int = 60,
    ) -> None:
        self.conn = sqlite3.connect(db_path)
        self.embed_fn = embed_fn
        self.rrf_k = rrf_k
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                doc_id UNINDEXED,
                indexed_tokens,
                tokenize='unicode61'
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "HybridMemoryEngine":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def upsert(
        self,
        doc_id: str,
        text: str,
        *,
        title: str = "",
        supersedes_id: str | None = None,
    ) -> None:
        combined = f"{title}\n{text}".strip()
        emb = self.embed_fn(combined)
        fts_tokens = _tokenize_for_fts(combined)
        with self.conn:
            if supersedes_id:
                self.conn.execute(
                    "UPDATE docs SET active = 0, superseded_by = ? WHERE doc_id = ?",
                    (doc_id, supersedes_id),
                )
                self.conn.execute("DELETE FROM docs_fts WHERE doc_id = ?", (supersedes_id,))
            self.conn.execute(
                """
                INSERT OR REPLACE INTO docs (doc_id, title, text, embedding_json, active, superseded_by)
                VALUES (?, ?, ?, ?, 1, NULL)
                """,
                (doc_id, title, text, json.dumps(emb)),
            )
            self.conn.execute("DELETE FROM docs_fts WHERE doc_id = ?", (doc_id,))
            self.conn.execute(
                "INSERT INTO docs_fts (doc_id, indexed_tokens) VALUES (?, ?)",
                (doc_id, fts_tokens),
            )

    def bm25_search(self, query: str, limit: int = 10) -> list[str]:
        tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        rows = self.conn.execute(
            """
            SELECT d.doc_id
            FROM docs_fts f
            JOIN docs d ON d.doc_id = f.doc_id
            WHERE docs_fts MATCH ? AND d.active = 1
            ORDER BY bm25(docs_fts) ASC, d.doc_id ASC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        return [r[0] for r in rows]

    def dense_search(self, query: str, limit: int = 10) -> list[str]:
        q_vec = self.embed_fn(query)
        rows = self.conn.execute("SELECT doc_id, embedding_json FROM docs WHERE active = 1").fetchall()
        scored = [
            (doc_id, cosine_similarity(q_vec, json.loads(emb_json)))
            for doc_id, emb_json in rows
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [doc_id for doc_id, _ in scored[:limit]]

    def search(self, query: str, *, top_k: int = 5, candidate_k: int = 20) -> list[SearchHit]:
        bm25_ids = self.bm25_search(query, limit=candidate_k)
        dense_ids = self.dense_search(query, limit=candidate_k)
        bm25_rank = {d: i for i, d in enumerate(bm25_ids, start=1)}
        dense_rank = {d: i for i, d in enumerate(dense_ids, start=1)}
        fused = rrf_fuse(bm25_ids, dense_ids, k=self.rrf_k)[:top_k]
        if not fused:
            return []
        top_ids = [d for d, _ in fused]
        ph = ",".join("?" for _ in top_ids)
        meta = {
            row[0]: (row[1], row[2])
            for row in self.conn.execute(f"SELECT doc_id, title, text FROM docs WHERE doc_id IN ({ph})", top_ids)
        }
        return [
            SearchHit(
                doc_id=doc_id,
                title=meta[doc_id][0],
                text=meta[doc_id][1],
                rrf_score=round(score, 6),
                bm25_rank=bm25_rank.get(doc_id),
                dense_rank=dense_rank.get(doc_id),
            )
            for doc_id, score in fused
        ]
```

</details>
