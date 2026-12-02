---
noteTitle: 动手实验代码
order: 1
---

# FlashAttention 实现 · 动手实验代码

## Lab Kata · Online Softmax 与分块 FlashAttention-2 Forward (`flash-attention`)

- **硬件适配**：
  - Tier 0 (CPU)：在非整除序列长度（如 `N=97`）下验证 Online Softmax 分块前向与朴素 Attention 的数值完全等价（`atol=1e-5`）、验证 `logsumexp` 精确对齐供反向重算，并断言中间打分缓冲不超过 `block_m × block_n`（零 $N\times N$ 落盘）。
  - Tier 1/2 (NVIDIA GPU)：跑通数值逻辑后，可对照讲义 `§3` 迁移到 Triton `@triton.jit` 内核实测 1K–8K 序列速度与显存曲线。

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node flash-attention --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现 `standard_attention` 与外 Q 内 KV 的 `flash_attention_tiled_forward`
3. **跑绿灯**：`python scripts/run-labs.py --node flash-attention`
4. **故障注入演练**：`python scripts/run-labs.py --node flash-attention --mode bugs`（复现漏乘 `alpha` 重缩放与 FP16 无减最大值 `NaN` 爆炸）
5. **参考答案 / 对比演练**：
   - `python scripts/run-labs.py --node flash-attention --mode solution`
   - `python 04-ai-infra-advanced/flash-attention/labs/benchmark.py`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Online Softmax & Tiled FlashAttention-2 Forward.

运行验证：
  python scripts/run-labs.py --node flash-attention --mode exercise
核对参考答案：
  python scripts/run-labs.py --node flash-attention --mode solution
"""

from __future__ import annotations

import math
import torch


def standard_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
) -> torch.Tensor:
    """Naive O(N^2) materialized attention baseline.

    Args:
        q, k, v: Tensors of shape [N, D].
        causal: Whether to apply upper-triangular causal mask.
    """
    # TODO(Kata): 实现标准 O(N^2) 注意力基线 (Q @ K^T)/sqrt(D) -> causal mask -> FP32 softmax -> @ V
    raise NotImplementedError("TODO(Kata): implement standard_attention")


def flash_attention_tiled_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_m: int = 32,
    block_n: int = 32,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """FA-2 outer-Q inner-KV tiled forward with Online Softmax (FP32 accumulators).

    Requirements:
      - Outer loop tiles Q by block_m; inner loop tiles K, V by block_n (skip j0 >= i1 when causal).
      - Maintain running FP32 m_i, l_i, acc per Q-block using rescaling factor alpha = exp(m_i - m_new).
      - Finalize out[i0:i1] = acc / l_i[:, None] and lse[i0:i1] = m_i + log(l_i) ONCE after inner loop.
      - Track and return max_tile_elems = max(s_ij.numel()) proving never materializing N x N.
    """
    # TODO(Kata): 实现外 Q 内 KV 的 FlashAttention-2 分块前向与 Online Softmax，返回 (O, LSE, max_tile_elems)
    raise NotImplementedError("TODO(Kata): implement flash_attention_tiled_forward")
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

flash_attention_tiled_forward = mod.flash_attention_tiled_forward
standard_attention = mod.standard_attention


class TestFlashAttentionTiled(unittest.TestCase):
    def test_causal_and_non_causal_exact_equivalence(self):
        torch.manual_seed(42)
        for causal in (True, False):
            # Intentionally test non-multiple sequence length (97) to verify boundary handling
            n, d = 97, 32
            q = torch.randn(n, d)
            k = torch.randn(n, d)
            v = torch.randn(n, d)

            ref = standard_attention(q, k, v, causal=causal)
            out, lse, max_tile = flash_attention_tiled_forward(q, k, v, block_m=16, block_n=24, causal=causal)

            self.assertTrue(torch.allclose(ref, out, atol=1e-5, rtol=1e-4))
            self.assertEqual(lse.shape, (n,))
            # Crucial IO-aware invariant: tile buffer never exceeds block_m * block_n (<< N^2)
            self.assertLessEqual(max_tile, 16 * 24)
            self.assertLess(max_tile, n * n // 10)

    def test_lse_matches_exact_logsumexp_for_backward_recompute(self):
        torch.manual_seed(123)
        n, d = 40, 16
        q = torch.randn(n, d) * 2.5
        k = torch.randn(n, d) * 2.5
        v = torch.randn(n, d)

        _, lse, _ = flash_attention_tiled_forward(q, k, v, block_m=12, block_n=10, causal=True)
        scores = (q @ k.T) / (d ** 0.5)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        expected_lse = torch.logsumexp(scores, dim=-1)
        self.assertTrue(torch.allclose(lse, expected_lse, atol=1e-5, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: FlashAttention Online Softmax Bugs."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import flash_attention_tiled_forward, standard_attention


def drill_1_missing_alpha_rescaling_corrupts_output() -> None:
    """Fault 1: Forgetting to rescale previous `acc` and `l_i` by exp(m_old - m_new) across KV tiles."""
    print("=== Drill 1: 跨 KV 块更新 m_new 时漏乘重缩放因子 alpha=exp(m_old-m_new) ===")
    torch.manual_seed(7)
    n, d = 64, 32
    q, k, v = torch.randn(n, d), torch.randn(n, d), torch.randn(n, d)
    ref = standard_attention(q, k, v, causal=False)
    good_out, _, _ = flash_attention_tiled_forward(q, k, v, block_m=16, block_n=16, causal=False)

    # Buggy tiled loop: forgets `alpha` when m_i increases on later KV tiles!
    scale = 1.0 / math.sqrt(d)
    bad_out = torch.empty_like(q)
    for i0 in range(0, n, 16):
        i1 = min(n, i0 + 16)
        qi = q[i0:i1]
        m_i = torch.full((i1 - i0,), float("-inf"))
        l_i = torch.zeros((i1 - i0,))
        acc = torch.zeros((i1 - i0, d))
        for j0 in range(0, n, 16):
            j1 = min(n, j0 + 16)
            s_ij = (qi @ k[j0:j1].T) * scale
            m_new = torch.maximum(m_i, s_ij.max(dim=-1).values)
            p_ij = torch.exp(s_ij - m_new[:, None])
            # BUG: missing `* torch.exp(m_i - m_new)` on old l_i and acc!
            l_i = l_i + p_ij.sum(dim=-1)
            acc = acc + (p_ij @ v[j0:j1])
            m_i = m_new
        bad_out[i0:i1] = acc / l_i[:, None]

    good_err = (ref - good_out).abs().max().item()
    bad_err = (ref - bad_out).abs().max().item()
    print(f"  正确 Online Softmax max_err = {good_err:.2e}")
    print(f"  漏乘 alpha 重缩放   max_err = {bad_err:.2e} (前后块指数基准错位，输出完全失真!)")
    assert good_err < 1e-5
    assert bad_err > 0.1
    print("  [根治] 每次 m_new 刷新，必须同步将旧 l_i 与 acc 乘以 exp(m_old - m_new) 对齐同一基准。\n")


def drill_2_fp16_overflow_without_safe_max_subtraction() -> None:
    """Fault 2: Computing exp(S) directly in FP16 without subtracting row max overflows to NaN."""
    print("=== Drill 2: FP16 下不做 Safe Softmax 减最大值直接 exp() 触发 inf/NaN 雪崩 ===")
    torch.manual_seed(0)
    # Scores around ~15 (common with large Q/K norms): exp(15) = 3.26e6 > FP16 max (65504)!
    scores = torch.tensor([[14.0, 15.0, 12.0, 13.0]], dtype=torch.float16)
    naive_exp = torch.exp(scores)
    naive_probs = naive_exp / naive_exp.sum(dim=-1, keepdim=True)

    safe_scores = scores.float() - scores.float().max(dim=-1, keepdim=True).values
    safe_probs = torch.exp(safe_scores) / torch.exp(safe_scores).sum(dim=-1, keepdim=True)

    print(f"  无减最大值 FP16 exp 概率 = {naive_probs.tolist()} (直接 inf/inf = NaN!)")
    print(f"  FP32 Safe Softmax 概率   = {[round(x, 4) for x in safe_probs[0].tolist()]}")
    assert torch.isnan(naive_probs).any()
    assert torch.isfinite(safe_probs).all()
    print("  [根治] 始终在 FP32 累加器内先减块内/在线最大值 m_new 再 exp()，且最后只做一次除 l_i。\n")


if __name__ == "__main__":
    drill_1_missing_alpha_rescaling_corrupts_output()
    drill_2_fp16_overflow_without_safe_max_subtraction()
    print("All FlashAttention fault drills completed cleanly.")
```

## `benchmark.py`

```python
"""Benchmark: Compare tile buffer footprint and numerical error across sequence lengths."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "solution")
mod = importlib.import_module(TARGET)
flash_attention_tiled_forward = mod.flash_attention_tiled_forward
standard_attention = mod.standard_attention


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = 64
    print(f"Target: {TARGET} | Device: {device} | head_dim={d} | block_m=32, block_n=32")
    for n in (128, 256, 512):
        q = torch.randn(n, d, device=device)
        k = torch.randn(n, d, device=device)
        v = torch.randn(n, d, device=device)
        ref = standard_attention(q, k, v, causal=True)
        out, _, max_tile = flash_attention_tiled_forward(q, k, v, block_m=32, block_n=32, causal=True)
        err = (ref - out).abs().max().item()
        print(f"N={n:>4} | naive S matrix={n*n:>7} elems | tiled scratchpad={max_tile:>4} elems ({(n*n)/max_tile:>5.1f}x smaller) | max_err={err:.2e}")


if __name__ == "__main__":
    main()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Online Softmax & Tiled FlashAttention-2 Forward (Exact Numerical Equivalence)."""

from __future__ import annotations

import math
import torch


def standard_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
) -> torch.Tensor:
    """Naive O(N^2) materialized attention baseline."""
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    scores = (q @ k.T) * scale
    if causal:
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
    return probs @ v


def flash_attention_tiled_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_m: int = 32,
    block_n: int = 32,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """FA-2 outer-Q inner-KV tiled forward with Online Softmax (FP32 accumulators).

    Returns (output O, logsumexp L, max_tile_elements) so tests can verify both
    numerical exactness and O(B_m * B_n) tile scratchpad bound (never N x N).
    """
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty((n,), dtype=torch.float32, device=q.device)
    max_tile_elems = 0

    for i0 in range(0, n, block_m):
        i1 = min(n, i0 + block_m)
        qi = q[i0:i1].float()
        bm = i1 - i0

        m_i = torch.full((bm,), float("-inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((bm,), dtype=torch.float32, device=q.device)
        acc = torch.zeros((bm, d), dtype=torch.float32, device=q.device)

        # Causal upper bound skips entire upper-right masked blocks!
        j_end = i1 if causal else n
        for j0 in range(0, j_end, block_n):
            j1 = min(j_end, j0 + block_n)
            kj = k[j0:j1].float()
            vj = v[j0:j1].float()

            s_ij = (qi @ kj.T) * scale
            max_tile_elems = max(max_tile_elems, s_ij.numel())

            if causal and j1 > i0:
                row_idx = torch.arange(i0, i1, device=q.device)[:, None]
                col_idx = torch.arange(j0, j1, device=q.device)[None, :]
                s_ij = s_ij.masked_fill(col_idx > row_idx, float("-inf"))

            m_ij = torch.max(s_ij, dim=-1).values
            m_new = torch.maximum(m_i, m_ij)
            alpha = torch.exp(m_i - m_new)
            p_ij = torch.exp(s_ij - m_new[:, None])

            l_i = l_i * alpha + p_ij.sum(dim=-1)
            acc = acc * alpha[:, None] + (p_ij @ vj)
            m_i = m_new

        out[i0:i1] = acc / l_i[:, None]
        lse[i0:i1] = m_i + torch.log(l_i)

    return out.to(q.dtype), lse, max_tile_elems
```

</details>
