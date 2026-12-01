---
id: agent-memory
title: 记忆、状态与多步规划
titleEn: Memory & Multi-Step Planning
stage: 工程层
stageEn: Engineering
stageOrder: 3
order: 2
prereqs:
  - rag-architecture
  - agent-loop
status: todo
deliverable: 构建支持跨会话状态持久化与上下文压缩的长程任务执行器
---

# 记忆、状态与多步规划

当 Agent 从单次问答走向跨小时/跨会话的长程任务时，仅靠线性追加对话历史必然遭遇**上下文膨胀、注意力稀释与目标漂移**。

## 三层记忆架构

1. **Working Memory（工作记忆）**：当前活跃上下文窗口，仅保留任务计划、近期关键观察与活跃工作区状态。
2. **Episodic Memory（情景记忆）**：按任务/会话结构化归档的执行轨迹与纠错教训，供相似任务检索复用。
3. **Semantic / Profile Memory（语义与偏好记忆）**：高置信度长期事实（用户约束、代码库约定），更新时必须做冲突合并而非无限追加。
