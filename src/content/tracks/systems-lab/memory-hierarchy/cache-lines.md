---
title: Cache Line 与伪共享分析
order: 1
---

# Cache Line 与伪共享（False Sharing）

x86-64 与多数 ARM64 服务器的 Cache Line 大小均为 **64 Bytes**。当两个核心高频修改位于**同一 Cache Line 的不同变量**时，MESI 缓存一致性协议会在核心间来回抢占所有权，导致吞吐断崖式下跌。

```cpp
#include <atomic>

// 避免多线程计数器共享同一 64B 缓存行
struct alignas(64) PaddedCounter {
  std::atomic<uint64_t> value{0};
};
```
