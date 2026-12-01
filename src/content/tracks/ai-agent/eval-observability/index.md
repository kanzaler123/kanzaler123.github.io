---
id: eval-observability
title: 评测体系与生产观测
titleEn: Evaluation & Observability
stage: 验证层
stageEn: Verification
stageOrder: 4
order: 1
prereqs:
  - agent-loop
  - agent-memory
status: todo
deliverable: 建立全链路 Trace 采集与自动化回归评测门禁（CI 阻断退化）
---

# 评测体系与生产观测

没有评测体系的 LLM 应用迭代等同于盲飞：改一句 Prompt 可能修好 1 个 bad case，却悄悄破坏另外 15 个原本通过的用例。

## 三层评测金字塔

| 层级 | 运行频率 | 评估方式 | 核心关注点 |
| :--- | :--- | :--- | :--- |
| **确定性单元测试** | 每次 PR（秒级） | Schema 校验、正则、代码执行断言 | 格式合规、工具参数合法性、安全边界 |
| **LLM-as-a-Judge 离线回归** | 每次模型/Prompt 变更 | 黄金数据集 + 细粒度 Rubric 打分 | 忠实度、相关性、推理步骤正确性 |
| **线上观测与人工抽检** | 持续运行 | OpenTelemetry Trace + 反馈闭环 | 延迟 P95、Token 成本、工具失败率 |
