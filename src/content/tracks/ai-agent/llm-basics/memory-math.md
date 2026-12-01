---
title: 显存与带宽速算清单
order: 2
---

# 显存预算与带宽速算清单

上线前可通过三步法快速评估某张 GPU 能否承载目标模型与并发 SLA。

## 1. 静态权重显存

$$
M_{\text{weights}} \approx P \times b_{\text{weight}}
$$

- 70B 参数模型在 BF16（2 Bytes）下约需 $140\ \text{GB}$；
- 量化至 INT4（AWQ/GPTQ，含缩放因子约 0.55 Bytes/Param）后约需 $38.5\ \text{GB}$，单张 80GB 显卡即可放下并留出 KV 空间。

## 2. Decode 理论吞吐上限（单流）

假设 H100 SXM HBM3 带宽为 $3.35\ \text{TB/s}$，运行 70B BF16（140 GB 权重）：

$$
\text{TPS}_{\max} \approx \frac{3350\ \text{GB/s}}{140\ \text{GB}} \approx 23.9\ \text{tokens/s}
$$

> **工程排障基线**：当实测单流速度低于理论带宽上限的 60% 时，应优先排查 Python 调度开销、未启用 CUDA Graph 或张量并行跨卡通信瓶颈。

## 3. 验收自检项

- [x] 能手算 8B / 70B 模型在不同上下文长度与并发下的 KV Cache 峰值
- [x] 能根据 GPU 带宽与权重大小估算单流 Decode 延迟下界
- [x] 明确 Prefill/Decode 分离调度（PD Disaggregation）的适用边界
