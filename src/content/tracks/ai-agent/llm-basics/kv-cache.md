---
title: KV Cache 显存推导
order: 1
---

# KV Cache 显存占用定量推导

在标准 Decoder-only Transformer（含 GQA 分组查询注意力）中，每层需要缓存 `Key` 和 `Value` 两个张量。

## 核心估算公式

单条请求在上下文长度为 $S$ 时的 KV Cache 字节数为：

$$
M_{\text{KV}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times S \times b_{\text{dtype}}
$$

其中：
- $2$ 表示 $K$ 和 $V$ 两份缓存；
- $L$ 为 Transformer 层数；
- $n_{\text{kv}}$ 为 KV Head 数（采用 GQA 时远小于 Query Head 数 $n_q$）；
- $d_{\text{head}}$ 为单头维度；
- $b_{\text{dtype}}$ 为数据类型字节数（FP16/BF16 为 $2$，FP8/INT8 为 $1$）。

## 快速估算脚本

```python
def estimate_kv_cache_gb(
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> float:
    total_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return total_bytes / (1024 ** 3)

# Llama-3-8B (L=32, n_kv=8, d_head=128) 在 32k 上下文、batch=8、BF16 下：
print(f"{estimate_kv_cache_gb(32, 8, 128, 32768, batch_size=8):.2f} GB")
# 输出: 32.00 GB
```

## 工程治理要点

1. **PagedAttention**：将 KV Cache 切分为固定大小的 Block（如 16 Tokens/Block），消除连续预分配导致的内部碎片。
2. **Prefix Caching（前缀复用）**：对共享相同 System Prompt 的请求按块哈希复用只读 KV Block，大幅降低 TTFT。
3. **GQA / MLA**：在架构侧压缩每个 Token 对应的 KV 维度，直接扩大并发上限。
