---
noteTitle: 动手实验代码
order: 1
---

# 推理两阶段与 KV 账本 · 动手实验代码

## Lab Kata · KV Cache 显存账本与增量解码对照 (`kv-cache-phases`)

- **硬件适配**：Tier 0 (CPU) 与 Tier 1 (单卡 NVIDIA GPU) 自动适配。

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node kv-cache-phases --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现 `kv_cache_bytes`、`decode_attention_step_reference` 与 `decode_attention_with_kv_cache`
3. **跑绿灯**：`python scripts/run-labs.py --node kv-cache-phases`（验证 Llama-3-8B / Qwen2.5-7B 精确字节账本，且增量解码与全量重算 `atol=1e-5` 数值等价）
4. **故障注入演练**：`python scripts/run-labs.py --node kv-cache-phases --mode bugs`（复现 GQA/MHA 头数混淆与越界读取脏 KV 槽位污染）
5. **参考答案 / 性能对比**：
   - `python scripts/run-labs.py --node kv-cache-phases --mode solution`
   - `python 03-ai-infra-basics/kv-cache-phases/labs/benchmark.py`

## `exercise.py`

```python
"""Stage 3 Lab (Kata Exercise): Exact KV Cache Memory Ledger & Incremental Cached Decoding.

运行验证：
  python scripts/run-labs.py --node kv-cache-phases --mode exercise
核对参考答案：
  python scripts/run-labs.py --node kv-cache-phases --mode solution
"""

from __future__ import annotations

import math
import torch


def kv_cache_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    elem_bytes: int = 2,
) -> int:
    """Exact byte footprint: 2 (K & V) * L * n_kv * d_head * S * B * b."""
    # TODO(Kata): 按 2 * L * n_kv * d_head * S * B * elem_bytes 精确计算 KV Cache 字节数
    raise NotImplementedError("TODO(Kata): implement kv_cache_bytes")


def decode_attention_step_reference(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
) -> torch.Tensor:
    """Full causal attention over [0..t] without KV reuse (recomputes every step).

    Args:
        q_all, k_all, v_all: Tensors of shape [S, D].
    Returns:
        Causal self-attention output tensor of shape [S, D].
    """
    # TODO(Kata): 计算缩放点积分数 (Q @ K^T) / sqrt(D)，加上三角 Causal Mask (-inf)，再做 Softmax @ V
    raise NotImplementedError("TODO(Kata): implement decode_attention_step_reference")


def decode_attention_with_kv_cache(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Incremental decoding using cached K/V; returns (outputs, cache_tensor_nbytes).

    Requirements:
      - Pre-allocate k_cache and v_cache of shape [S, D] with matching dtype/device.
      - At each step t in 0..S-1, append k_all[t], v_all[t] into cache, compute attention
        using only q_all[t:t+1] against k_cache[:t+1], v_cache[:t+1].
      - Return (concatenated outputs [S, D], k_cache.nbytes + v_cache.nbytes).
    """
    # TODO(Kata): 预分配 k_cache/v_cache，逐 step 写入并增量计算单步注意力，返回 (out, cache_bytes)
    raise NotImplementedError("TODO(Kata): implement decode_attention_with_kv_cache")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

decode_attention_step_reference = mod.decode_attention_step_reference
decode_attention_with_kv_cache = mod.decode_attention_with_kv_cache
kv_cache_bytes = mod.kv_cache_bytes


class TestKVCachePhases(unittest.TestCase):
    def test_llama3_8b_32k_kv_cache_exact_gib(self):
        # Llama-3-8B: L=32, n_kv=8, d_head=128, BF16 (2B), S=32768 => exact 4.00 GiB
        total_bytes = kv_cache_bytes(
            num_layers=32,
            num_kv_heads=8,
            head_dim=128,
            seq_len=32768,
            batch_size=1,
            elem_bytes=2,
        )
        self.assertEqual(total_bytes, 4 * (1024**3))

    def test_batch_and_dtype_scaling_invariants(self):
        b1_bf16 = kv_cache_bytes(
            num_layers=28,
            num_kv_heads=4,
            head_dim=128,
            seq_len=32768,
            batch_size=1,
            elem_bytes=2,
        )
        # Qwen2.5-7B 32K BF16 = 1.75 GiB
        self.assertEqual(b1_bf16, int(1.75 * (1024**3)))
        b8_fp8 = kv_cache_bytes(
            num_layers=28,
            num_kv_heads=4,
            head_dim=128,
            seq_len=32768,
            batch_size=8,
            elem_bytes=1,
        )
        self.assertEqual(b8_fp8, 4 * b1_bf16)

    def test_cached_decode_matches_full_recompute_numerically_and_nbytes(self):
        torch.manual_seed(0)
        seq_len, head_dim = 48, 32
        q = torch.randn(seq_len, head_dim)
        k = torch.randn(seq_len, head_dim)
        v = torch.randn(seq_len, head_dim)

        ref = decode_attention_step_reference(q, k, v)
        out, cache_bytes = decode_attention_with_kv_cache(q, k, v)

        self.assertTrue(torch.allclose(ref, out, atol=1e-5, rtol=1e-4))
        expected = kv_cache_bytes(
            num_layers=1,
            num_kv_heads=1,
            head_dim=head_dim,
            seq_len=seq_len,
            batch_size=1,
            elem_bytes=4,  # float32
        )
        self.assertEqual(cache_bytes, expected)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 3 Fault-Injection Drills: KV Cache Ledger & Causal Decode Bugs."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import decode_attention_step_reference, decode_attention_with_kv_cache, kv_cache_bytes


def drill_1_confusing_q_heads_with_kv_heads_oom() -> None:
    """Fault 1: Using num_q_heads instead of num_kv_heads (or forgetting factor 2) misestimates capacity."""
    print("=== Drill 1: 混淆 n_q 与 n_kv 或漏算因子 2 导致显存预算严重失真 ===")
    # Llama-3-8B: L=32, n_q=32, n_kv=8, d_head=128, BF16, S=32768
    exact_gqa = kv_cache_bytes(num_layers=32, num_kv_heads=8, head_dim=128, seq_len=32768, elem_bytes=2)
    wrong_mha = kv_cache_bytes(num_layers=32, num_kv_heads=32, head_dim=128, seq_len=32768, elem_bytes=2)
    wrong_missing_2 = exact_gqa // 2  # Forgot both K and V!

    gib = 1024**3
    print(f"  Llama-3-8B @ 32K 精确 GQA KV = {exact_gqa / gib:.2f} GiB")
    print(f"  [Bug A: 误代 n_q=32]          = {wrong_mha / gib:.2f} GiB (高估 4x，白白少开 4 倍并发!)")
    print(f"  [Bug B: 漏乘 K/V 因子 2]      = {wrong_missing_2 / gib:.2f} GiB (低估 50%，上线并发直接 OOM!)")
    assert exact_gqa == 4 * gib
    assert wrong_mha == 4 * exact_gqa
    assert wrong_missing_2 * 2 == exact_gqa
    print("  [根治] 永远核对 config.json 的 num_key_value_heads，并牢记标准 MHA/GQA 有 2x(K+V) 因子。\n")


def drill_2_off_by_one_kv_slice_or_future_leak() -> None:
    """Fault 2: Reading uninitialized future KV slots (k_cache[:t+2] or full k_cache) silently corrupts decode."""
    print("=== Drill 2: 增量解码 KV 切片越界 / 未清零缓存导致隐蔽精度崩塌 ===")
    torch.manual_seed(0)
    s, d = 16, 32
    q, k, v = torch.randn(s, d), torch.randn(s, d), torch.randn(s, d)

    ref = decode_attention_step_reference(q, k, v)
    good_out, _ = decode_attention_with_kv_cache(q, k, v)
    good_err = (ref - good_out).abs().max().item()

    # Buggy decode: accidentally omits causal slice boundary (reads garbage / future tokens in cache)
    scale = 1.0 / math.sqrt(d)
    k_cache = torch.full((s, d), 5.0)  # Simulates dirty uninitialized memory from previous request!
    v_cache = torch.full((s, d), 5.0)
    bad_outputs = []
    for t in range(s):
        k_cache[t] = k[t]
        v_cache[t] = v[t]
        # BUG: off-by-one reads t+2 instead of t+1 (leaking 1 dirty slot into softmax!)
        end = min(s, t + 2)
        probs = torch.softmax((q[t : t + 1] @ k_cache[:end].T) * scale, dim=-1)
        bad_outputs.append(probs @ v_cache[:end])
    bad_out = torch.cat(bad_outputs, dim=0)
    bad_err = (ref - bad_out).abs().max().item()

    print(f"  正确增量解码 max_err     = {good_err:.2e}")
    print(f"  越界读 1 个脏槽位 max_err = {bad_err:.2e} (输出被历史请求残留 KV 彻底污染!)")
    assert good_err < 1e-5
    assert bad_err > 1.0
    print("  [根治] 严格按 seq_len 边界切片 [:t+1]，在 Attention Kernel 中对越界 KV 位置填 -inf。\n")


if __name__ == "__main__":
    drill_1_confusing_q_heads_with_kv_heads_oom()
    drill_2_off_by_one_kv_slice_or_future_leak()
    print("All KV Cache fault drills completed cleanly.")
```

## `benchmark.py`

```python
"""Benchmark: O(N^2) no-cache recompute vs O(N) KV-cached incremental decoding (CPU or CUDA)."""

from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "solution")
mod = importlib.import_module(TARGET)
decode_attention_step_reference = mod.decode_attention_step_reference
decode_attention_with_kv_cache = mod.decode_attention_with_kv_cache


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = 64
    print(f"Target: {TARGET} | Device: {device} | head_dim={d}")
    for seq_len in (64, 128, 256):
        q = torch.randn(seq_len, d, device=device)
        k = torch.randn(seq_len, d, device=device)
        v = torch.randn(seq_len, d, device=device)

        t0 = time.perf_counter()
        for t in range(1, seq_len + 1):
            _ = decode_attention_step_reference(q[:t], k[:t], v[:t])[-1:]
        if device == "cuda":
            torch.cuda.synchronize()
        no_cache_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        _, nbytes = decode_attention_with_kv_cache(q, k, v)
        if device == "cuda":
            torch.cuda.synchronize()
        cached_ms = (time.perf_counter() - t1) * 1000

        print(
            f"S={seq_len:>3} | no_cache={no_cache_ms:>7.2f} ms | kv_cache={cached_ms:>6.2f} ms | "
            f"speedup={no_cache_ms / max(cached_ms, 1e-6):>5.2f}x | kv_nbytes={nbytes}"
        )


if __name__ == "__main__":
    main()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 3 Lab (Reference Solution): Exact KV Cache Memory Ledger & Causal Self-Attention With vs Without KV Cache."""

from __future__ import annotations

import math
import torch


def kv_cache_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    elem_bytes: int = 2,
) -> int:
    """Exact byte footprint: 2 (K & V) * L * n_kv * d_head * S * B * b."""
    return 2 * num_layers * num_kv_heads * head_dim * seq_len * batch_size * elem_bytes


def decode_attention_step_reference(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
) -> torch.Tensor:
    """Full causal attention over [0..t] without KV reuse (recomputes every step)."""
    s, d = q_all.shape
    scale = 1.0 / math.sqrt(d)
    scores = (q_all @ k_all.T) * scale
    mask = torch.triu(torch.ones(s, s, dtype=torch.bool, device=q_all.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs @ v_all


def decode_attention_with_kv_cache(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Incremental decoding using cached K/V; returns (outputs, cache_tensor_nbytes)."""
    s, d = q_all.shape
    scale = 1.0 / math.sqrt(d)
    k_cache = torch.empty((s, d), dtype=k_all.dtype, device=k_all.device)
    v_cache = torch.empty((s, d), dtype=v_all.dtype, device=v_all.device)
    outputs = []
    for t in range(s):
        k_cache[t] = k_all[t]
        v_cache[t] = v_all[t]
        q_t = q_all[t : t + 1]
        scores = (q_t @ k_cache[: t + 1].T) * scale
        probs = torch.softmax(scores, dim=-1)
        outputs.append(probs @ v_cache[: t + 1])
    out = torch.cat(outputs, dim=0)
    return out, k_cache.nbytes + v_cache.nbytes
```

</details>
