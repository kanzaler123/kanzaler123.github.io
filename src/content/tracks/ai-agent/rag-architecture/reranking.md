---
title: Cross-Encoder 重排笔记
order: 2
---

# Cross-Encoder 精排与延迟预算

双塔（Bi-Encoder）Embedding 模型把 Query 和 Document 独立编码，适合毫秒级大规模初筛，但丢失了词元级的细粒度交叉注意力；**Cross-Encoder Reranker** 将 `[Query, Doc]` 拼接送入模型做全交互打分，精度显著更高。

## 两阶段漏斗配置建议

- **初筛阶段**：BM25 Top-30 + Dense Top-30 → RRF 去重取 Top-40；
- **精排阶段**：Cross-Encoder 对 40 条候选打分，筛选得分高于阈值 $\tau$ 的 Top-5；
- **空召回保护**：当最高精排分低于 $\tau$ 时直接走“知识库未命中”拒答分支，而非硬塞低相关片段诱导幻觉。

## 当前学习进度

- [x] 完成 RRF 融合实验，专业术语查询 Recall@10 提升 +11.4%
- [ ] 在 50 题评测集上对比 BGE-Reranker-v2-m3 与轻量 Listwise Rerank 的延迟/精度曲线
