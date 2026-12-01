---
id: memory-hierarchy
title: CPU 缓存层次与局部性
titleEn: CPU Cache Hierarchy
stage: 硬件层
stageEn: Hardware
stageOrder: 1
order: 1
prereqs: []
status: mastered
deliverable: 复现矩阵行/列遍历与伪共享（False Sharing）基准实验并给出 L1d Miss 量化对比
---

# CPU 缓存层次与局部性

现代 CPU 执行一次浮点加法的耗时不到 $0.5\ \text{ns}$，而一次主存（DRAM）随机访问耗时高达 $60\sim 100\ \text{ns}$。写高性能代码的本质，是**让热点数据尽可能停留在 L1/L2 Cache 并保持顺序访存以命中硬件预取器**。

## 典型访问延迟量级

| 存储层级 | 典型容量 | 典型延迟 | 相对 L1 倍率 |
| :--- | :--- | :--- | :--- |
| **L1d Cache** | 32–48 KB / Core | ~1 ns | $1\times$ |
| **L2 Cache** | 256 KB–2 MB / Core | ~4 ns | $4\times$ |
| **L3 Cache (LLC)** | 16–96 MB Shared | ~15 ns | $15\times$ |
| **Main DRAM** | 64–512 GB | ~80 ns | $80\times$ |
