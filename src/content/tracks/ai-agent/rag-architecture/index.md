---
id: rag-architecture
title: 上下文与检索增强 RAG
titleEn: Context & RAG Architecture
stage: 核心层
stageEn: Core
stageOrder: 2
order: 2
prereqs:
  - llm-basics
  - prompt-engineering
status: learning
deliverable: 搭建混合检索 + 重排管线并在 50 题评测集上达到 Recall@5 >= 0.88
---

# 上下文与检索增强（RAG）

RAG 的本质是在**有限上下文预算**与**外部动态知识库**之间构建高信噪比的信息通道。实践中 80% 的问答失败源于**检索漏召回**与**切片破坏语义完整度**，而非生成模型本身。

## 端到端检索管线

1. **文档解析与结构化切片**：保留标题层级、表格完整性与父文档指针（Parent-Child Chunking）。
2. **查询改写（Query Transformation）**：在多轮对话中先做指代消解，再按需拆分复合问题。
3. **多路召回（Hybrid Retrieval）**：稠密向量（语义泛化）+ BM25 稀疏检索（专有名词、错误码精确匹配）。
4. **融合与精排（RRF + Cross-Encoder Rerank）**：将 Top-50 候选精排压缩到 Top-5 高相关片段。
5. **可追溯引用生成**：要求每个结论绑定 `[chunk_id]`，便于人工核查与忠实度评测。

## 检索质量核心指标

$$
\text{Recall}@K = \frac{|\text{Relevant} \cap \text{Retrieved}@K|}{|\text{Relevant}|}, \qquad
\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}
$$

- **Recall@K** 决定系统上限（没召回到，生成模型不可能答对）；
- **MRR / NDCG** 决定关键证据是否排在上下文前列，直接缓解 **Lost in the Middle** 退化。
