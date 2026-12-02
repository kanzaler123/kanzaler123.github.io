---
noteTitle: 动手实验代码
order: 1
---

# 自注意力、掩码与 RoPE · 动手实验代码

## Lab · 自注意力、因果掩码与 RoPE (`self-attention-rope`)

- **硬件适配**：Tier 0（PyTorch CPU 运行，零外部数据集或权重下载）。
- **红灯驱动流程**：
  1. 先运行 `python scripts/run-labs.py --node self-attention-rope --no-record`，确认 5 项单测处于 `[TODO]` 红灯状态。
  2. 编辑 `./exercise.py`，实现 `precompute_rope_freqs`、`apply_rope`、`scaled_dot_product_attention` 与 `CausalSelfAttention`。
  3. 运行 `python scripts/run-labs.py --node self-attention-rope` 验收 5/5 绿灯。
  4. 运行故障注入演练 `python scripts/run-labs.py --node self-attention-rope --mode bugs --no-record`。

## Kata 任务清单

在 `exercise.py` 中实现：

1. `precompute_rope_freqs(seq_len, head_dim, theta=10000.0, device=None)`：
   - 校验 `head_dim > 0` 且为偶数、`seq_len > 0`（否则抛 `ValueError`）；
   - 按 $\theta_i = \text{theta}^{-2i / d}$ 与 $m \in [0, T-1]$ 返回 `(cos, sin)`，形状均为 `(seq_len, head_dim // 2)`。
2. `apply_rope(x, cos, sin)`：
   - 输入 `x` 形状为 `(..., T, D)`；取相邻偶奇维 `x[..., 0::2]` 与 `x[..., 1::2]` 执行 2D 正交旋转并交错拼回原形状。
3. `scaled_dot_product_attention(q, k, v, is_causal=True)`：
   - 计算 `(q @ k.transpose(-2, -1)) / math.sqrt(D)`；
   - `is_causal=True` 时对严格上三角（`diagonal=1`）填 `float("-inf")`；
   - Softmax 得到注意力权重 `attn`，返回 `(attn @ v, attn)`。
4. `CausalSelfAttention(nn.Module)`：
   - 无偏置线性投影 `q_proj`, `k_proj`, `v_proj`, `o_proj`；
   - 拆分多头 `(B, H, T, D)`，仅对 `q` 与 `k` 施加 RoPE（不旋转 `v`），调用 `scaled_dot_product_attention` 并还原 `(B, T, d_model)`。

## 渐进提示（卡壳时逐层展开）

<details>
<summary>提示 1：RoPE 偶奇交错旋转的 4 行 PyTorch 写法</summary>

```python
t = x.size(-2)
c = cos[:t].to(dtype=x.dtype, device=x.device)
s = sin[:t].to(dtype=x.dtype, device=x.device)
x_even, x_odd = x[..., 0::2], x[..., 1::2]
out_even = x_even * c - x_odd * s
out_odd = x_even * s + x_odd * c
return torch.stack((out_even, out_odd), dim=-1).flatten(-2)
```
由于 `(T, D/2)` 在末尾两维与 `(..., T, D/2)` 自动左广播对齐，支持任意批次/多头前缀维度。

</details>

<details>
<summary>提示 2：因果掩码与非方阵兼容写法</summary>

```python
tq, tk = q.size(-2), k.size(-2)
mask = torch.triu(torch.ones((tq, tk), device=q.device, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float("-inf"))
```
不要忘了 `device=q.device`，并确保在 `torch.softmax(scores, dim=-1)` **之前**施加掩码。

</details>

<details>
<summary>提示 3：多头拼接前为何要加 .contiguous()</summary>

`out.transpose(1, 2)` 交换了 `H` 和 `T` 维度，使底层步长不再连续；合并成 `(B, T, d_model)` 时应写成 `out.transpose(1, 2).contiguous().view(B, T, self.d_model)`。

</details>

## 故障演练 (`bugs.py`)

`bugs.py` 注入了两个自注意力实现中最致命的真实 Bug：
- **Bug 1（漏加因果掩码）**：篡改序列最后一个未来 Token 后，位置 0 的输出竟然跟着发生变化（严重未来泄露）。
- **Bug 2（漏除 $\sqrt{d_k}$ 缩放因子）**：在 `head_dim=256` 上未缩放的注意力分数方差暴涨，Softmax 熵坍缩至接近 `0`，导致梯度严重饱和消失。

## `exercise.py`

```python
"""Kata Exercise: Scaled Dot-Product Causal Self-Attention & RoPE.

Implement RoPE frequency tables, interleaved 2D rotation, causal scaled dot-product
attention, and multi-head CausalSelfAttention in PyTorch (CPU runnable, zero downloads).
Run verification from workspace root:
    python scripts/run-labs.py --node self-attention-rope
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def precompute_rope_freqs(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) RoPE tables of shape (seq_len, head_dim // 2).

    Frequencies: inv_freq[i] = theta ** (-2*i / head_dim), angles[m, i] = m * inv_freq[i].
    Raise ValueError if seq_len <= 0, head_dim <= 0, or head_dim is odd.
    """
    # TODO(Kata): Validate arguments and compute (cos, sin) tables
    raise NotImplementedError("Implement precompute_rope_freqs in exercise.py")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to `x` of shape (..., seq_len, head_dim).

    Uses adjacent even/odd pairs (x[..., 0::2], x[..., 1::2]):
        out_even = x_even * cos - x_odd * sin
        out_odd  = x_even * sin + x_odd * cos
    """
    # TODO(Kata): Apply 2D rotation to interleaved (even, odd) pairs and re-interleave
    raise NotImplementedError("Implement apply_rope in exercise.py")


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention returning (output, attn_weights).

    Args:
        q: (..., T_q, D)
        k: (..., T_k, D)
        v: (..., T_k, D_v)
        is_causal: if True, mask strictly upper-triangular scores (j > i) with -inf before softmax.
    """
    # TODO(Kata): Compute QK^T / sqrt(D), apply causal mask if requested, softmax, and @ V
    raise NotImplementedError("Implement scaled_dot_product_attention in exercise.py")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional RoPE on Q and K."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 256,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        # TODO(Kata): Initialize q/k/v/o linear projections (bias=False) and optional RoPE buffers
        raise NotImplementedError("Implement CausalSelfAttention.__init__ in exercise.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x of shape (B, T, d_model) -> output of shape (B, T, d_model)."""
        # TODO(Kata): Project Q/K/V, split heads, apply RoPE to Q & K, run causal SDPA, project O
        raise NotImplementedError("Implement CausalSelfAttention.forward in exercise.py")
```

## `test_correctness.py`

```python
"""Unit tests for Stage 0B Node 4: self-attention-rope."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
target = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestSelfAttentionRoPE(unittest.TestCase):
    def test_rope_preserves_vector_norm_and_validates_even_dim(self) -> None:
        torch.manual_seed(7)
        with self.assertRaises(ValueError):
            target.precompute_rope_freqs(16, 7)  # odd head_dim must fail

        cos, sin = target.precompute_rope_freqs(16, 12)
        self.assertEqual(tuple(cos.shape), (16, 6))
        self.assertEqual(tuple(sin.shape), (16, 6))

        x = torch.randn(2, 3, 16, 12)
        x_rot = target.apply_rope(x, cos, sin)
        self.assertEqual(x_rot.shape, x.shape)
        self.assertTrue(torch.allclose(x.norm(dim=-1), x_rot.norm(dim=-1), atol=1e-5))

    def test_rope_relative_position_invariance(self) -> None:
        torch.manual_seed(11)
        head_dim = 16
        cos, sin = target.precompute_rope_freqs(64, head_dim)
        q_vec = torch.randn(head_dim)
        k_vec = torch.randn(head_dim)

        # Place identical q_vec at positions m and m+delta, k_vec at n and n+delta
        q_seq = q_vec.view(1, 1, 1, head_dim).expand(1, 1, 64, head_dim).clone()
        k_seq = k_vec.view(1, 1, 1, head_dim).expand(1, 1, 64, head_dim).clone()
        q_rot = target.apply_rope(q_seq, cos, sin)[0, 0]
        k_rot = target.apply_rope(k_seq, cos, sin)[0, 0]

        m, n, delta = 9, 4, 23
        dot_orig = torch.dot(q_rot[m], k_rot[n])
        dot_shifted = torch.dot(q_rot[m + delta], k_rot[n + delta])
        self.assertAlmostEqual(dot_orig.item(), dot_shifted.item(), places=5)

        # Different relative distance must generally differ
        dot_diff_dist = torch.dot(q_rot[m + 2], k_rot[n])
        self.assertNotAlmostEqual(dot_orig.item(), dot_diff_dist.item(), places=3)

    def test_sdpa_matches_pytorch_and_has_zero_upper_triangle(self) -> None:
        torch.manual_seed(13)
        q = torch.randn(2, 4, 10, 16)
        k = torch.randn(2, 4, 10, 16)
        v = torch.randn(2, 4, 10, 16)

        out, attn = target.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        self.assertTrue(torch.allclose(out, ref, atol=1e-5))
        upper = torch.triu(attn, diagonal=1)
        self.assertEqual(upper.abs().max().item(), 0.0)
        self.assertTrue(torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 10), atol=1e-5))

    def test_causal_self_attention_zero_future_leakage(self) -> None:
        torch.manual_seed(19)
        attn_mod = target.CausalSelfAttention(d_model=32, n_heads=4, max_seq_len=32, use_rope=True)
        attn_mod.eval()

        x1 = torch.randn(2, 12, 32)
        x2 = x1.clone()
        x2[:, 7:, :] += 50.0  # drastically alter future tokens 7..11

        with torch.no_grad():
            y1 = attn_mod(x1)
            y2 = attn_mod(x2)

        self.assertEqual(tuple(y1.shape), (2, 12, 32))
        # Prefix positions 0..6 must be strictly identical!
        self.assertTrue(torch.allclose(y1[:, :7, :], y2[:, :7, :], atol=1e-5))
        # Positions >= 7 must reflect the perturbation
        self.assertGreater((y1[:, 7:, :] - y2[:, 7:, :]).abs().max().item(), 1e-2)

    def test_causal_self_attention_gradients_flow_cleanly(self) -> None:
        torch.manual_seed(23)
        attn_mod = target.CausalSelfAttention(d_model=24, n_heads=3, max_seq_len=32, use_rope=True)
        x = torch.randn(2, 8, 24, requires_grad=True)
        out = attn_mod(x)
        loss = out.pow(2).mean()
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, param in attn_mod.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient on {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad on {name}")


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for self-attention-rope.

Demonstrates two high-impact Attention bugs:
  1. Missing causal mask leaking future tokens into past positions.
  2. Omitting 1/sqrt(d_k) scaling on large head_dim causing softmax entropy collapse.
"""

from __future__ import annotations

import math
import torch
from solution import scaled_dot_product_attention


def main() -> int:
    torch.manual_seed(42)
    print("=== Bug 1: Missing Causal Mask Leaks Future Tokens ===")
    q = torch.randn(1, 2, 8, 16)
    k1 = torch.randn(1, 2, 8, 16)
    v1 = torch.randn(1, 2, 8, 16)

    k2, v2 = k1.clone(), v1.clone()
    k2[:, :, -1, :] += 25.0
    v2[:, :, -1, :] -= 25.0

    bug_out1, _ = scaled_dot_product_attention(q, k1, v1, is_causal=False)
    bug_out2, _ = scaled_dot_product_attention(q, k2, v2, is_causal=False)
    bug_leak = (bug_out1[:, :, 0, :] - bug_out2[:, :, 0, :]).abs().max().item()

    ok_out1, _ = scaled_dot_product_attention(q, k1, v1, is_causal=True)
    ok_out2, _ = scaled_dot_product_attention(q, k2, v2, is_causal=True)
    ok_leak = (ok_out1[:, :, 0, :] - ok_out2[:, :, 0, :]).abs().max().item()

    print(f"  [BUGGY] is_causal=False -> token[0] delta when token[7] changes: {bug_leak:.4f} (FUTURE LEAK!)")
    print(f"  [FIXED] is_causal=True  -> token[0] delta when token[7] changes: {ok_leak:.6f} (zero leak!)")

    print("\n=== Bug 2: Missing 1/sqrt(d_k) Scaling Causes Softmax Saturation ===")
    head_dim = 256
    q_big = torch.randn(1, 1, 16, head_dim)
    k_big = torch.randn(1, 1, 16, head_dim)

    raw_scores = q_big @ k_big.transpose(-2, -1)
    scaled_scores = raw_scores / math.sqrt(head_dim)

    p_bug = torch.softmax(raw_scores, dim=-1)
    p_ok = torch.softmax(scaled_scores, dim=-1)

    def mean_entropy(p: torch.Tensor) -> float:
        return (-(p * (p.clamp_min(1e-12)).log()).sum(dim=-1)).mean().item()

    print(
        f"  [BUGGY] unscaled (d_k={head_dim}): score std={raw_scores.std().item():.2f} | "
        f"mean max_prob={p_bug.max(dim=-1).values.mean().item():.4f} | entropy={mean_entropy(p_bug):.4f} (collapsed!)"
    )
    print(
        f"  [FIXED] /sqrt(d_k)            : score std={scaled_scores.std().item():.2f} | "
        f"mean max_prob={p_ok.max(dim=-1).values.mean().item():.4f} | entropy={mean_entropy(p_ok):.4f} (healthy!)"
    )

    print("\n[DRILL OK] Observed causal future leakage and unscaled softmax saturation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Scaled Dot-Product Causal Self-Attention & RoPE."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def precompute_rope_freqs(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) RoPE tables of shape (seq_len, head_dim // 2)."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}.")

    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding on adjacent even/odd feature pairs."""
    seq_len = x.size(-2)
    c = cos[:seq_len].to(dtype=x.dtype, device=x.device)
    s = sin[:seq_len].to(dtype=x.dtype, device=x.device)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention returning (output, attn_weights)."""
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if is_causal:
        t_q, t_k = q.size(-2), k.size(-2)
        mask = torch.triu(torch.ones((t_q, t_k), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    attn_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional RoPE on Q and K."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 256,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        if use_rope:
            cos, sin = precompute_rope_freqs(max_seq_len, self.head_dim, theta=rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)

        out, _ = scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)
```

</details>
