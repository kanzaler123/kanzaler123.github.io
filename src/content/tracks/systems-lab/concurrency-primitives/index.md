---
id: concurrency-primitives
title: 并发原语与内存序模型
titleEn: Concurrency & Memory Ordering
stage: 系统工程层
stageEn: Systems
stageOrder: 2
order: 1
prereqs:
  - memory-hierarchy
status: learning
deliverable: 实现单生产者单消费者（SPSC）无锁环形队列并通过 Acquire/Release 内存序验证
---

# 并发原语与内存序模型

理解锁与无锁数据结构的核心，在于分清**编译器重排**与**CPU 乱序执行 / Store Buffer**带来的可见性差异。

## 常用内存序速查

| 内存序 | 语义保障 | 典型用途 |
| :--- | :--- | :--- |
| `relaxed` | 仅保证单变量原子性，无同步顺序 | 统计计数器、监控指标 |
| `acquire` / `release` | 建立跨线程 happens-before 同步边 | SPSC 队列、指针发布、自旋锁 |
| `seq_cst` | 全局一致全序（开销最高） | 复杂多变量无锁算法兜底 |
