---
id: ebpf-observability
title: Linux Perf 与 eBPF 性能剖析
titleEn: Linux Perf & eBPF Profiling
stage: 系统工程层
stageEn: Systems
stageOrder: 2
order: 2
prereqs:
  - memory-hierarchy
status: todo
deliverable: 生成 CPU On/Off-CPU 火焰图并编写最小 eBPF 延迟直方图脚本定位尾延迟
---

# Linux Perf 与 eBPF 性能剖析

性能优化的第一原则是**先量化再动手（Measure, Don't Guess）**。CPU 火焰图只能看到正在占用 CPU 的热点（On-CPU），而线上大量 P99 尾延迟往往藏在锁等待、磁盘 I/O 与调度排队中（Off-CPU）。

```bash
# 99Hz 采样全系统调用栈并保留符号帧
perf record -F 99 -a -g -- sleep 30
perf script > out.perf
```
