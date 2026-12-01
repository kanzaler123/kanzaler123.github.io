# GEMINI.md — 个人学习路线与 DAG 笔记库维护规范

本仓库在 Astro 个人主页基础上内置了本地 Markdown 驱动的 **DAG 学习路线与笔记系统**（路线图 `/notes/`，独立单栏笔记页 `/notes/<track>/<node>/`）。所有学习路线内容以 `src/content/tracks/` 为唯一数据源，`src/data/dag-tracks.json` 由构建脚本自动生成，**严禁手工修改生成文件**。

---

## 一、目录与 Frontmatter 契约

```text
src/content/tracks/
└── <track-id>/
    ├── _track.json              # 路线元信息（中英双语 title/description、order）
    └── <node-id>/
        ├── index.md             # 节点主文档（必填，含下方 YAML Frontmatter）
        └── <sub-note>.md        # 该节点的扩展子笔记（可选，任意多个，自动生成顶部切换 Tab）
```

节点主文件 `index.md` 必须包含以下 YAML Frontmatter：

```yaml
---
id: agent-loop
title: Agent 执行循环与状态机
titleEn: Agent Loop & State Machine   # 可选，供英文模式展示
stage: 工程层
stageEn: Engineering                  # 可选
stageOrder: 3                         # 所在行（从上到下，正整数）
order: 1                              # 同行内从左到右排序（正整数）
prereqs: [prompt-engineering]         # 同路线内硬前置 id 数组，无前置写 []
status: todo                          # 仅允许：todo | learning | mastered
deliverable: 不依赖框架手写最小 ReAct 循环并跑通带超时与回退的工具调用
---
```

---

## 二、硬性维护规则

1. **先查重再建点，严禁环路与悬空依赖**
   - 新增或修改任何节点前，先核对同路线下已有 `id`，严禁重复、自环或任何循环依赖。
2. **禁止手动写死 `locked` / `unlocked`**
   - YAML 的 `status` 只允许 `todo`、`learning`、`mastered`；`locked` 与 `unlocked` 必须由 `scripts/build-dag.mjs` 按拓扑序自动推导。
3. **`mastered` 验收门禁**
   - 仅当用户明确确认完成了该节点的 `deliverable`（验收目标）后，才允许将 `status` 改为 `mastered`。
4. **每次改动后必须运行校验脚本**
   - 每次修改 `src/content/tracks/` 后必须执行 `npm run build:dag`，确认零悬空依赖、零环路并刷新 `src/data/dag-tracks.json`。

---

## 三、常用命令

```bash
npm run build:dag   # 校验 DAG 无环并生成 src/data/dag-tracks.json
npm run dev         # 启动本地 Astro 预览服务器（自动先跑 build:dag）
npm run check       # Astro + TypeScript 静态类型检查
npm run build       # 生产构建（自动先跑 build:dag）
```
