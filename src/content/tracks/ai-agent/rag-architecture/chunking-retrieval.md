---
title: 切片策略与混合召回
order: 1
---

# 文档切片策略与混合召回

## 切片粒度权衡

| 策略 | 检索精准度 | 上下文完整度 | 适用文档类型 |
| :--- | :--- | :--- | :--- |
| 固定长度滑动窗口 | 中 | 易截断表格/代码 | 纯散文、无格式日志 |
| 语义/标题树切分 | 高 | 保留章节完整性 | 技术文档、API 手册、Markdown |
| **Small-to-Big（子块检索父块回填）** | **高** | **高** | **知识库问答首选** |

## RRF（Reciprocal Rank Fusion）融合

将向量检索排名 $r_{\text{dense}}(d)$ 与 BM25 排名 $r_{\text{bm25}}(d)$ 无量纲融合：

$$
\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + r_m(d)}, \quad k = 60
$$

```python
def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked_list in rankings:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

> **为什么冷启动首选 RRF**：RRF 只依赖排名而非原始分数，无需校准余弦相似度与 BM25 分数的量纲差异，在没有标注集微调权重时非常稳健。
