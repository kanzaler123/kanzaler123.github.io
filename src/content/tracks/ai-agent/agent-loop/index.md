---
id: agent-loop
title: Agent 执行循环与状态机
titleEn: Agent Loop & State Machine
stage: 工程层
stageEn: Engineering
stageOrder: 3
order: 1
prereqs:
  - prompt-engineering
status: todo
deliverable: 不依赖框架手写最小 ReAct 循环并跑通带超时与回退的工具调用
---

# Agent 执行循环与状态机

把 LLM 变成可靠系统组件的关键，在于**把非确定性的推理与确定性的状态机严格分层**：模型负责决策“下一步调用哪个工具”，宿主运行时负责权限校验、超时熔断、步数预算与错误恢复。

## 编排形态选型

| 形态 | 控制权归属 | 调试难度 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **Workflow（固定 DAG）** | 代码编排 | 低 | 流程清晰、合规要求高的固定产线 |
| **Router + Specialist** | 模型分类 + 代码路由 | 中低 | 多意图客服、工具域清晰的分发系统 |
| **ReAct / Autonomous Loop** | 模型自主多步循环 | 高 | 开放式代码排障、深度研究、动态检索 |

## 最小状态机骨架

```ts
type LoopState = 'PLANNING' | 'TOOL_CALL' | 'OBSERVING' | 'DONE' | 'FAILED';

export interface RunBudget {
  maxSteps: number;
  maxTokens: number;
  toolTimeoutMs: number;
}
```
