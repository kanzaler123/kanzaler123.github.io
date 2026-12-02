---
noteTitle: 动手实验代码
order: 1
---

# 组装现代 Transformer · 动手实验代码

## Lab · 组装现代 Transformer (`modern-transformer`)

- **硬件适配**：Tier 0（PyTorch CPU 运行，完全自包含，零外部下载）。
- **红灯驱动流程**：
  1. 先运行 `python scripts/run-labs.py --node modern-transformer --no-record`，确认 5 项单测处于 `[TODO]` 红灯状态。
  2. 编辑 `./exercise.py`，依次实现 `RMSNorm`、`SwiGLUFFN`、`GroupedQueryAttention`、`TransformerBlock` 与 `ModernTransformerLM`。
  3. 运行 `python scripts/run-labs.py --node modern-transformer` 验收 5/5 绿灯。
  4. 运行故障注入演练 `python scripts/run-labs.py --node modern-transformer --mode bugs --no-record`。

## Kata 任务清单

在 `exercise.py` 中实现：

1. `RMSNorm(d_model, eps=1e-6)`：在 `float32` 下计算均方根倒数并归一化，再还原 `x.dtype` 乘以可学习 `self.weight`（初始化全 1）。
2. `SwiGLUFFN(d_model, hidden_dim=None)`：无偏置三线性层 `w1` (gate)、`w3` (up)、`w2` (down)；当 `hidden_dim is None` 时取最接近 `int(8 * d_model / 3)` 的 8 的倍数（至少 8）；前向计算 `w2(F.silu(w1(x)) * w3(x))`。
3. `GroupedQueryAttention(d_model, n_heads, n_kv_heads, max_seq_len=256, rope_theta=10000.0)`：
   - 校验 `d_model % n_heads == 0`、`n_heads % n_kv_heads == 0`、`head_dim % 2 == 0`；
   - `k_proj` / `v_proj` 输出维度仅为 `n_kv_heads * head_dim`；
   - 对 Q、K 施加 RoPE，用 `repeat_interleave(n_heads // n_kv_heads, dim=1)` 扩展 KV 头并做因果缩放点积注意力。
4. `TransformerBlock`：Pre-Norm 残差块 `x = x + attn(norm1(x))` 与 `x = x + ffn(norm2(x))`。
5. `ModernTransformerLM`：`tok_emb` → $L$ 层 `TransformerBlock` → `norm_f` → `lm_head`；当 `tie_weights=True` 时共享 `lm_head.weight = tok_emb.weight`。

## 渐进提示（卡壳时逐层展开）

<details>
<summary>提示 1：RMSNorm 的 FP32 稳健实现</summary>

```python
x_fp32 = x.float()
inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
return (x_fp32 * inv_rms).to(x.dtype) * self.weight
```

</details>

<details>
<summary>提示 2：GQA 的 K/V 分组展开</summary>

```python
group_size = self.n_heads // self.n_kv_heads
if group_size > 1:
    k = k.repeat_interleave(group_size, dim=1)
    v = v.repeat_interleave(group_size, dim=1)
```
记住先对原始 `n_kv_heads` 维度的 `k` 施加 RoPE，再 `repeat_interleave`，这样连 RoPE 计算量也省了 `group_size` 倍！

</details>

<details>
<summary>提示 3：Weight Tying 的正确写法</summary>

```python
self.tok_emb = nn.Embedding(vocab_size, d_model)
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
if tie_weights:
    self.lm_head.weight = self.tok_emb.weight
```
PyTorch 的 `nn.Linear(in_features=d_model, out_features=vocab_size)` 权重形状恰好是 `(vocab_size, d_model)`，与 `nn.Embedding(vocab_size, d_model).weight` 完全一致，直接引用赋值即可共享同一块存储（`data_ptr()` 相同）。

</details>

## 故障演练 (`bugs.py`)

`bugs.py` 演示两个架构拼装中的真实陷阱：
- **Bug 1（GQA 错用 `repeat` 代替 `repeat_interleave`）**：交错重复虽然不报维度错，却把 Query 头和 KV 组彻底错配，导致输出误差巨大。
- **Bug 2（Post-Norm 堆叠深层导致浅层/深层梯度失衡）**：对比 16 层无 Warmup 堆叠下 Post-Norm 与 Pre-Norm 的梯度范数分布差异。

## `exercise.py`

```python
"""Kata Exercise: Modern Transformer Architecture (RMSNorm + SwiGLU + GQA + Pre-Norm LM).

Implement the modern LLM building blocks in PyTorch (CPU runnable, zero downloads).
Run verification from workspace root:
    python scripts/run-labs.py --node modern-transformer
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for stability)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        # TODO(Kata): Store eps and initialize learnable weight of ones (shape: d_model)
        raise NotImplementedError("Implement RMSNorm.__init__ in exercise.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(Kata): Normalize x in float32 by rsqrt(mean(x^2) + eps), cast back, multiply weight
        raise NotImplementedError("Implement RMSNorm.forward in exercise.py")


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network: W2(SiLU(W1(x)) * W3(x)) with bias=False."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        # TODO(Kata): Default hidden_dim to multiple of 8 near 8/3 * d_model; create w1, w3, w2 (bias=False)
        raise NotImplementedError("Implement SwiGLUFFN.__init__ in exercise.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(Kata): Return self.w2(F.silu(self.w1(x)) * self.w3(x))
        raise NotImplementedError("Implement SwiGLUFFN.forward in exercise.py")


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention (GQA) with RoPE on Q and K."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        # TODO(Kata): Validate head divisibility, create q/k/v/o projections (bias=False) & RoPE buffers
        raise NotImplementedError("Implement GroupedQueryAttention.__init__ in exercise.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(Kata): Project Q/K/V, apply RoPE to Q & K, repeat_interleave KV heads, run causal attention
        raise NotImplementedError("Implement GroupedQueryAttention.forward in exercise.py")


class TransformerBlock(nn.Module):
    """Modern Pre-Norm Transformer decoder block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
        ffn_hidden_dim: int | None = None,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        # TODO(Kata): Instantiate norm1, attn (GQA), norm2, ffn (SwiGLU)
        raise NotImplementedError("Implement TransformerBlock.__init__ in exercise.py")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(Kata): Pre-Norm residual updates: x = x + attn(norm1(x)); x = x + ffn(norm2(x))
        raise NotImplementedError("Implement TransformerBlock.forward in exercise.py")


class ModernTransformerLM(nn.Module):
    """Full decoder-only modern Transformer Language Model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        max_seq_len: int = 256,
        ffn_hidden_dim: int | None = None,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        # TODO(Kata): Build tok_emb, ModuleList of TransformerBlock, final RMSNorm, lm_head (+ optional weight tying)
        raise NotImplementedError("Implement ModernTransformerLM.__init__ in exercise.py")

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Map token IDs (B, T) -> next-token logits (B, T, vocab_size)."""
        # TODO(Kata): Embed -> pass through blocks -> final norm -> lm_head
        raise NotImplementedError("Implement ModernTransformerLM.forward in exercise.py")
```

## `test_correctness.py`

```python
"""Unit tests for Stage 0B Node 5: modern-transformer."""

from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
target = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestModernTransformer(unittest.TestCase):
    def test_rmsnorm_unit_rms_and_positive_scale_invariance(self) -> None:
        torch.manual_seed(1)
        norm = target.RMSNorm(d_model=32, eps=1e-6)
        x = torch.randn(2, 7, 32)
        y = norm(x)
        self.assertEqual(y.shape, x.shape)
        rms = y.pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))

        y_scaled = norm(7.5 * x)
        self.assertTrue(torch.allclose(y, y_scaled, atol=1e-4))

    def test_swiglu_shape_and_three_matrix_gradients(self) -> None:
        torch.manual_seed(2)
        ffn = target.SwiGLUFFN(d_model=32)
        x = torch.randn(2, 5, 32, requires_grad=True)
        y = ffn(x)
        self.assertEqual(y.shape, x.shape)
        y.pow(2).mean().backward()

        self.assertIsNotNone(x.grad)
        for attr in ("w1", "w2", "w3"):
            proj = getattr(ffn, attr)
            self.assertIsNone(proj.bias)
            self.assertIsNotNone(proj.weight.grad)
            self.assertGreater(proj.weight.grad.abs().sum().item(), 0.0)

    def test_gqa_kv_param_reduction_and_group_validation(self) -> None:
        with self.assertRaises(ValueError):
            target.GroupedQueryAttention(d_model=32, n_heads=8, n_kv_heads=3)

        mha = target.GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=8)
        gqa = target.GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=2)

        mha_kv = mha.k_proj.weight.numel() + mha.v_proj.weight.numel()
        gqa_kv = gqa.k_proj.weight.numel() + gqa.v_proj.weight.numel()
        self.assertEqual(mha_kv, 4 * gqa_kv)

        x = torch.randn(2, 9, 64)
        out = gqa(x)
        self.assertEqual(out.shape, (2, 9, 64))

    def test_modern_transformer_lm_causal_invariance_and_backprop(self) -> None:
        torch.manual_seed(5)
        model = target.ModernTransformerLM(
            vocab_size=64,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=32,
            tie_weights=False,
        )
        model.eval()
        idx1 = torch.randint(0, 64, (2, 10))
        idx2 = idx1.clone()
        idx2[:, -1] = (idx2[:, -1] + 7) % 64  # mutate final future token

        logits1 = model(idx1)
        logits2 = model(idx2)
        self.assertEqual(tuple(logits1.shape), (2, 10, 64))
        # Prefix logits 0..8 must be completely unaffected by mutating token 9
        self.assertTrue(torch.allclose(logits1[:, :-1, :], logits2[:, :-1, :], atol=1e-5))

        loss = logits1.pow(2).mean()
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")

    def test_weight_tying_shares_storage_and_cuts_unique_params(self) -> None:
        tied = target.ModernTransformerLM(
            vocab_size=128, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, tie_weights=True
        )
        untied = target.ModernTransformerLM(
            vocab_size=128, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, tie_weights=False
        )
        self.assertEqual(tied.tok_emb.weight.data_ptr(), tied.lm_head.weight.data_ptr())
        tied_params = sum(p.numel() for p in tied.parameters())
        untied_params = sum(p.numel() for p in untied.parameters())
        self.assertEqual(untied_params - tied_params, 128 * 32)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for modern-transformer.

Demonstrates two architectural pitfalls:
  1. Using tensor.repeat() instead of repeat_interleave() scrambles GQA KV-group alignment.
  2. Deep Post-Norm vs Pre-Norm gradient norm disparity across stacked blocks without warmup.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from solution import RMSNorm, SwiGLUFFN


class PostNormBlock(nn.Module):
    """Legacy Post-Norm block: x = Norm(x + FFN(x))."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ffn = SwiGLUFFN(d_model)
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.ffn(x))


class PreNormBlock(nn.Module):
    """Modern Pre-Norm block: x = x + FFN(Norm(x))."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


def main() -> int:
    torch.manual_seed(7)
    print("=== Bug 1: Wrong GQA KV Expansion (repeat vs repeat_interleave) ===")
    # 2 KV heads [K0, K1] expanded for 4 Query heads (group_size=2):
    # Correct grouped order:     [K0, K0, K1, K1]
    # Buggy interleaved repeat:  [K0, K1, K0, K1]
    k_kv = torch.tensor([[[[1.0]], [[9.0]]]])  # shape (1, 2, 1, 1)
    k_buggy = k_kv.repeat(1, 2, 1, 1).view(-1).tolist()
    k_fixed = k_kv.repeat_interleave(2, dim=1).view(-1).tolist()
    print(f"  [BUGGY] k.repeat(1, 2, 1, 1)       -> head keys = {k_buggy} (Q1/Q2 swapped KV groups!)")
    print(f"  [FIXED] k.repeat_interleave(2, 1)  -> head keys = {k_fixed} (Q0,Q1->K0; Q2,Q3->K1)")

    print("\n=== Bug 2: Deep Stack Gradient Balance (Post-Norm vs Pre-Norm, 16 layers) ===")
    d_model, depth = 32, 16
    x_post = torch.randn(4, 8, d_model)
    post_blocks = nn.ModuleList([PostNormBlock(d_model) for _ in range(depth)])
    h = x_post
    for blk in post_blocks:
        h = blk(h)
    h.pow(2).mean().backward()
    post_first = post_blocks[0].ffn.w1.weight.grad.norm().item()
    post_last = post_blocks[-1].ffn.w1.weight.grad.norm().item()

    torch.manual_seed(7)
    x_pre = torch.randn(4, 8, d_model)
    pre_blocks = nn.ModuleList([PreNormBlock(d_model) for _ in range(depth)])
    h = x_pre
    for blk in pre_blocks:
        h = blk(h)
    RMSNorm(d_model)(h).pow(2).mean().backward()
    pre_first = pre_blocks[0].ffn.w1.weight.grad.norm().item()
    pre_last = pre_blocks[-1].ffn.w1.weight.grad.norm().item()

    print(
        f"  [BUGGY/LEGACY] Post-Norm grad norm: layer0={post_first:.4f} vs layer15={post_last:.4f} "
        f"(ratio last/first = {post_last / max(post_first, 1e-12):.2f}x)"
    )
    print(
        f"  [FIXED/MODERN] Pre-Norm  grad norm: layer0={pre_first:.4f} vs layer15={pre_last:.4f} "
        f"(ratio last/first = {pre_last / max(pre_first, 1e-12):.2f}x)"
    )

    print("\n[DRILL OK] Observed GQA head misalignment and Post-Norm vs Pre-Norm gradient dynamics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Modern Transformer Architecture (RMSNorm + SwiGLU + GQA + Pre-Norm LM)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    seq_len = x.size(-2)
    c = cos[:seq_len].to(dtype=x.dtype, device=x.device)
    s = sin[:seq_len].to(dtype=x.dtype, device=x.device)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for stability)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network: W2(SiLU(W1(x)) * W3(x))."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        if hidden_dim is None:
            raw = int(8 * d_model / 3)
            hidden_dim = max(8, ((raw + 7) // 8) * 8)
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention (GQA) with RoPE on Q and K."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        cos, sin = _precompute_rope(max_seq_len, self.head_dim, theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, self.rope_cos, self.rope_sin)
        k = _apply_rope(k, self.rope_cos, self.rope_sin)

        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Modern Pre-Norm Transformer decoder block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
        ffn_hidden_dim: int | None = None,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model=d_model, hidden_dim=ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ModernTransformerLM(nn.Module):
    """Full decoder-only modern Transformer Language Model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        max_seq_len: int = 256,
        ffn_hidden_dim: int | None = None,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        if n_kv_heads is None:
            n_kv_heads = n_heads
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    max_seq_len=max_seq_len,
                    ffn_hidden_dim=ffn_hidden_dim,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x)
        x = self.norm_f(x)
        return self.lm_head(x)
```

</details>
