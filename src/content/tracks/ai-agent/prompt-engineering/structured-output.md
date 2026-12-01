---
title: Schema 校验与重试模式
order: 1
---

# Schema 校验与确定性重试管线

即便启用了结构化输出，业务级不变量（例如引用 ID 必须来自输入原文、起止日期有序、互斥枚举约束）仍须由宿主代码校验兜底。

## TypeScript 校验与最小错误回灌

```ts
interface ExtractResult {
  summary: string;
  severity: 'low' | 'medium' | 'high';
  evidenceIds: string[];
}

export async function extractWithRepair(
  callModel: (messages: Array<{ role: string; content: string }>) => Promise<string>,
  validIds: Set<string>,
  userPrompt: string,
  maxRetries = 2
): Promise<ExtractResult> {
  const messages = [{ role: 'user', content: userPrompt }];

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const raw = await callModel(messages);
    try {
      const parsed = JSON.parse(raw) as ExtractResult;
      const invalidIds = parsed.evidenceIds.filter((id) => !validIds.has(id));
      if (invalidIds.length > 0) {
        throw new Error(`引用了不存在的 evidenceIds: ${invalidIds.join(', ')}`);
      }
      return parsed;
    } catch (err) {
      if (attempt === maxRetries) throw err;
      messages.push(
        { role: 'assistant', content: raw },
        {
          role: 'user',
          content: `上次输出校验失败：${(err as Error).message}。请仅修复该错误并返回合法 JSON。`,
        }
      );
    }
  }
  throw new Error('Unreachable');
}
```

## 设计原则

- **错误反馈最小化**：只把精确的校验失败原因回灌给模型，避免污染上下文窗口。
- **区分可重试与不可重试错误**：格式或语义幻觉可重试 1~2 次；配额耗尽或安全拦截应立即快速失败。
