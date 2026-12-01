---
id: prompt-engineering
title: 提示工程与结构化输出
titleEn: Prompting & Structured Output
stage: 核心层
stageEn: Core
stageOrder: 2
order: 1
prereqs:
  - llm-basics
status: mastered
deliverable: 设计具备 Schema 校验与自动重试的稳定抽取管线
---

# 提示工程与结构化输出

在工程生产环境中，Prompt 不是“对话技巧”，而是**面向概率计算引擎的接口契约（Interface Contract）**。

## 分层 Prompt 契约结构

1. **Role & Scope（角色与边界）**：声明任务目标与明确拒答边界，防止模型在信息不足时编造。
2. **Input Contract（输入隔离）**：使用 XML 标签（如 `<context>`、`<user_query>`）显式隔离不可信用户输入，降低提示词注入风险。
3. **Decision Policy（判定规则）**：将模糊形容词替换为可验证的标准与优先级顺序。
4. **Boundary Few-shot（边界样例）**：优先放入易错的负样本与边界样例，而非千篇一律的常规正例。
5. **Output Schema（输出约束）**：优先采用原生 Structured Outputs / JSON Schema 约束解码。

## 常见稳定性对比

| 方式 | JSON 语法合规率 | 字段语义准确率 | 延迟开销 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| 纯文本提示要求 JSON | 88%~95% | 中 | 最低 | 快速原型 |
| JSON Mode + 后置校验 | ~99% | 中高 | 极低 | 一般抽取任务 |
| Constrained Decoding（严格 Schema） | **100%** | 高 | 首次编译略增 | 生产级工具调用与入库 |
