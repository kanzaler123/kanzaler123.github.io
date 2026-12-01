---
id: llm-basics
title: 底层原理与推理机制
titleEn: LLM Inference Mechanics
stage: 基础层
stageEn: Foundations
stageOrder: 1
order: 1
prereqs: []
status: mastered
deliverable: 能定量估算显存占用与 KV Cache 瓶颈，并基于 Roofline 定位推理延迟瓶颈
---

# 底层原理与推理机制

大语言模型推理分为 **Prefill（预填充）** 与 **Decode（自回归解码）** 两个截然不同的阶段，二者分别受限于 **GPU 算力（Compute-bound）** 与 **HBM 显存带宽（Memory-bandwidth-bound）**。

## 两个核心阶段对比

| 阶段 | 计算形态 | 主要瓶颈 | 关键指标 | 典型优化手段 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill** | 整段 Prompt 并行 GEMM | GPU 算力（FLOPs） | TTFT（首字延迟） | FlashAttention、Chunked Prefill |
| **Decode** | 逐 Token 向量-矩阵乘 | HBM 显存带宽 | TPOT / ITL（单字耗时） | Continuous Batching、KV 量化、投机解码 |

## 缩放点积注意力

自注意力的核心计算定义如下：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

其中 $M$ 为因果掩码（Causal Mask），保证位置 $i$ 只能关注 $\le i$ 的历史 Token。若不使用缓存，每生成一个新 Token 都要重算历史所有 $K, V$，总复杂度为 $O(n^3)$；引入 KV Cache 后单步降为 $O(n)$。

## 推理吞吐的 Roofline 直觉

- **算术强度（Arithmetic Intensity）**：$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$
- Decode 阶段当 `batch_size = 1` 时，每个 Token 都要把整套权重从 HBM 读入片上 SRAM 一次，算术强度仅约 $1\sim 2\ \text{FLOP/Byte}$。因此提升 Decode 吞吐的第一性原理是**提高有效批大小（Batching）或压缩权重与 KV 的访存字节数**。
