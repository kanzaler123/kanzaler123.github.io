---
noteTitle: 动手实验代码
order: 1
---

# 模型量化与投机解码 · 动手实验代码

## Lab Kata · 分组 INT4/AWQ 量化与严格无损投机解码 (`quant-spec-decode`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，离线即可验证 Per-Group INT4、AWQ 离群通道保护与 15 万次蒙特卡洛无损拒绝采样）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node quant-spec-decode --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `quantize_per_group_int4` & `dequantize_per_group_int4`：对称/非对称分组 INT4 量化反量化；
   - `awq_salient_channel_scale`：AWQ 激活感知逐通道等价缩放（验证变换前后零误差且量化 MSE 暴降）；
   - `speculative_modified_rejection_sample` & `speculative_expected_speedup`：修改版拒绝采样（TVD 趋近 0）与理论加速比公式。
3. **跑绿灯**：`python scripts/run-labs.py --node quant-spec-decode`
4. **故障注入演练**：`python scripts/run-labs.py --node quant-spec-decode --mode bugs`（复现拒绝后直接采原分布 `p` 导致有偏与离群通道炸穿朴素 INT4）
5. **参考答案**：`python scripts/run-labs.py --node quant-spec-decode --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Per-Group INT4 Quantization, AWQ Scaling & Lossless Speculative Decoding.

运行验证：
  python scripts/run-labs.py --node quant-spec-decode --mode exercise
核对参考答案：
  python scripts/run-labs.py --node quant-spec-decode --mode solution
"""

from __future__ import annotations

import torch


def quantize_per_group_int4(
    w: torch.Tensor,
    *,
    group_size: int = 32,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group INT4 quantization along the last dimension of a 2D weight tensor [out, in].

    - Reshape w to [out, in // group_size, group_size].
    - Symmetric INT4:  scales = max(|g|)/7 (clamped >= 1e-8), zeros = 0, q = clip(round(g/scales), -7, 7) (int8).
    - Asymmetric INT4: scales = (g_max - g_min)/15 (clamped >= 1e-8), zeros = -g_min / scales,
                       q = clip(round((g - g_min) / scales), 0, 15) (int8) so scales*(q - zeros) == scales*q + g_min.
    Return `(q, scales, zeros)`.
    """
    # TODO(Kata): 实现对称/非对称 Per-Group INT4 量化，返回 (q, scales, zeros)
    raise NotImplementedError("TODO(Kata): implement quantize_per_group_int4")


def dequantize_per_group_int4(
    q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct FP32 weight matrix [out, in] via `scales * (q.float() - zeros)`."""
    # TODO(Kata): 按 scales * (q - zeros) 反量化并还原二维矩阵形状 [out, in]
    raise NotImplementedError("TODO(Kata): implement dequantize_per_group_int4")


def awq_salient_channel_scale(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """AWQ activation-aware channel scaling: Y = X @ W = (X / s) @ (s * W).

    Compute `s = mean(|X|, dim=0).clamp_min(1e-6) ** alpha` and return `(x / s, w * s[:, None], s)`.
    """
    # TODO(Kata): 计算按激活幅值驱动的逐通道缩放因子 s，返回等价变换后的 (x_scaled, w_scaled, s)
    raise NotImplementedError("TODO(Kata): implement awq_salient_channel_scale")


def speculative_modified_rejection_sample(
    p: torch.Tensor,
    q: torch.Tensor,
    *,
    n_samples: int = 120_000,
    seed: int = 0,
) -> dict:
    """Monte-Carlo verification of Modified Rejection Sampling (Leviathan et al.).

    1. Sample proposals x ~ q (`torch.multinomial`).
    2. Accept with probability min(1, p[x] / q[x]).
    3. For rejected samples, resample from normalized residual `max(0, p - q)`.
    Return dict with: "empirical_p", "tvd" (0.5 * |emp_p - p|.sum()), "empirical_accept_rate", "theory_accept_rate".
    """
    # TODO(Kata): 实现投机解码修改版拒绝采样并验证经验分布与目标分布 p 的 TVD 趋近于 0
    raise NotImplementedError("TODO(Kata): implement speculative_modified_rejection_sample")


def speculative_expected_speedup(alpha: float, gamma: int, draft_cost_ratio: float) -> dict:
    """Exact expected tokens `(1 - alpha^(gamma+1)) / (1 - alpha)` and speedup `/ (1 + gamma * c)`."""
    # TODO(Kata): 计算投机解码每轮期望产出 Token 数与理论端到端加速比
    raise NotImplementedError("TODO(Kata): implement speculative_expected_speedup")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

quantize_per_group_int4 = mod.quantize_per_group_int4
dequantize_per_group_int4 = mod.dequantize_per_group_int4
awq_salient_channel_scale = mod.awq_salient_channel_scale
speculative_modified_rejection_sample = mod.speculative_modified_rejection_sample
speculative_expected_speedup = mod.speculative_expected_speedup


class TestQuantAndSpecDecode(unittest.TestCase):
    def test_per_group_symmetric_and_asymmetric_int4_quantization(self):
        torch.manual_seed(0)
        # Positive-shifted weight highlights asymmetric quantization advantage
        w = torch.randn(16, 128) * 0.5 + 2.0
        q_sym, s_sym, z_sym = quantize_per_group_int4(w, group_size=32, symmetric=True)
        q_asym, s_asym, z_asym = quantize_per_group_int4(w, group_size=32, symmetric=False)

        self.assertGreaterEqual(int(q_sym.min().item()), -7)
        self.assertLessEqual(int(q_sym.max().item()), 7)
        self.assertEqual(float(z_sym.abs().max().item()), 0.0)
        self.assertGreaterEqual(int(q_asym.min().item()), 0)
        self.assertLessEqual(int(q_asym.max().item()), 15)

        w_hat_sym = dequantize_per_group_int4(q_sym, s_sym, z_sym)
        w_hat_asym = dequantize_per_group_int4(q_asym, s_asym, z_asym)
        mse_sym = (w - w_hat_sym).pow(2).mean().item()
        mse_asym = (w - w_hat_asym).pow(2).mean().item()
        self.assertLess(mse_asym, mse_sym)
        self.assertLess(mse_asym, 0.02)

    def test_awq_channel_scaling_exact_equivalence_and_outlier_protection(self):
        torch.manual_seed(1)
        x = torch.randn(16, 64) * 0.3
        x[:, 0] *= 100.0  # Salient channel
        w = torch.randn(64, 32) * 0.2
        y_ref = x @ w

        x_s, w_s, s = awq_salient_channel_scale(x, w, alpha=0.5)
        # Exact mathematical invariance before quantization: (X/s)(s*W) == X@W
        self.assertTrue(torch.allclose(x_s @ w_s, y_ref, atol=1e-4, rtol=1e-4))
        self.assertGreater(s[0].item(), s[1:].mean().item() * 5.0)

        # Quantizing scaled weights dramatically lowers output MSE under outlier channel
        q0, s0, z0 = quantize_per_group_int4(w.T, group_size=64, symmetric=True)
        mse_plain = ((x @ dequantize_per_group_int4(q0, s0, z0).T) - y_ref).pow(2).mean().item()

        q1, s1, z1 = quantize_per_group_int4(w_s.T, group_size=64, symmetric=True)
        mse_awq = ((x_s @ dequantize_per_group_int4(q1, s1, z1).T) - y_ref).pow(2).mean().item()
        self.assertLess(mse_awq, mse_plain * 0.25)

    def test_speculative_decoding_lossless_and_speedup_formula(self):
        torch.manual_seed(7)
        logits_p = torch.randn(24) * 1.5
        logits_q = logits_p + torch.randn(24) * 0.6
        p = F.softmax(logits_p, dim=-1)
        q = F.softmax(logits_q, dim=-1)

        res = speculative_modified_rejection_sample(p, q, n_samples=150_000, seed=123)
        self.assertLess(res["tvd"], 0.01)
        self.assertAlmostEqual(res["empirical_accept_rate"], res["theory_accept_rate"], delta=0.01)

        # Typical textbook check: alpha=0.8, gamma=5, c=0.05 => E[tokens] ~= 3.689, speedup ~= 2.95x
        sp = speculative_expected_speedup(alpha=0.8, gamma=5, draft_cost_ratio=0.05)
        self.assertAlmostEqual(sp["expected_tokens"], (1.0 - 0.8**6) / 0.2, places=6)
        self.assertAlmostEqual(sp["speedup"], sp["expected_tokens"] / 1.25, places=6)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Naive Rejection Resampling Bias & Outlier Quantization Collapse."""

from __future__ import annotations

import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import (
    awq_salient_channel_scale,
    dequantize_per_group_int4,
    quantize_per_group_int4,
    speculative_modified_rejection_sample,
)


def drill_1_resampling_from_p_instead_of_residual_breaks_losslessness() -> None:
    """Fault 1: Resampling rejected tokens directly from `p` instead of `norm(max(0, p-q))` biases output!"""
    print("=== Drill 1: 拒绝后直接从原分布 p（而非残差 norm(max(0, p-q))）重采样破坏无损性 ===")
    torch.manual_seed(0)
    p = F.softmax(torch.tensor([2.0, 1.0, 0.2, -0.5, -1.0, -2.0]), dim=-1)
    q = F.softmax(torch.tensor([0.3, 2.2, 0.1, 0.4, -0.5, -1.0]), dim=-1)

    good = speculative_modified_rejection_sample(p, q, n_samples=150_000, seed=42)

    # Buggy: resample rejected tokens from raw p instead of norm(max(0, p - q))!
    gen = torch.Generator().manual_seed(42)
    x = torch.multinomial(q, num_samples=150_000, replacement=True, generator=gen)
    acc = torch.rand(150_000, generator=gen) < torch.clamp(p[x] / q[x], max=1.0)
    bad_out = x.clone()
    n_rej = int((~acc).sum().item())
    bad_out[~acc] = torch.multinomial(p, num_samples=n_rej, replacement=True, generator=gen)  # BUG!
    bad_emp = torch.bincount(bad_out, minlength=p.numel()).float() / 150_000
    bad_tvd = 0.5 * (bad_emp - p).abs().sum().item()

    print(f"  [正确残差分布 p'] TVD vs Target p = {good['tvd']:.5f} (严格无损!)")
    print(f"  [错误直接采原 p ] TVD vs Target p = {bad_tvd:.5f} (分布严重偏移，高频词被二次过采!)")
    assert good["tvd"] < 0.01
    assert bad_tvd > 0.08
    print("  [根治] 被拒绝后必须从残差分布 norm(max(0, p - q)) 补采，确保 min(p,q) + max(0,p-q) == p。\n")


def drill_2_activation_outlier_destroys_naive_int4_saved_by_awq() -> None:
    """Fault 2: A 100x activation outlier channel blows up output MSE under naive INT4 unless AWQ scales it."""
    print("=== Drill 2: 激活离群通道放大朴素 INT4 误差，AWQ 显著通道保护力挽狂澜 ===")
    torch.manual_seed(7)
    b, k, n = 16, 64, 64
    x = torch.randn(b, k) * 0.5
    x[:, 3] *= 80.0  # Salient outlier channel (Dettmers LLM.int8 phenomenon!)
    w = torch.randn(k, n) * 0.2
    y_ref = x @ w

    # Naive INT4 quantization on W^T (per-group across K=64)
    q_n, s_n, z_n = quantize_per_group_int4(w.T, group_size=64, symmetric=True)
    w_naive = dequantize_per_group_int4(q_n, s_n, z_n).T
    mse_naive = ((x @ w_naive) - y_ref).pow(2).mean().item()

    # AWQ salient-channel scaling before INT4 quantization
    x_s, w_s, _ = awq_salient_channel_scale(x, w, alpha=0.5)
    q_a, s_a, z_a = quantize_per_group_int4(w_s.T, group_size=64, symmetric=True)
    w_awq = dequantize_per_group_int4(q_a, s_a, z_a).T
    mse_awq = ((x_s @ w_awq) - y_ref).pow(2).mean().item()

    print(f"  [朴素 INT4 量化] 输出 MSE = {mse_naive:.5f} (离群通道权重舍入误差被 80x 激活放大!)")
    print(f"  [AWQ  通道缩放 ] 输出 MSE = {mse_awq:.5f} (误差骤降 {mse_naive / max(mse_awq, 1e-12):.1f}x!)")
    assert mse_awq < mse_naive * 0.25
    print("  [根治] 用少量校准集统计激活幅值，通过 diag(s) 放大显著通道权重，再将 diag(s)^-1 融入前层 LayerNorm。\n")


if __name__ == "__main__":
    drill_1_resampling_from_p_instead_of_residual_breaks_losslessness()
    drill_2_activation_outlier_destroys_naive_int4_saved_by_awq()
    print("All Quantization & Speculative Decoding fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Per-Group INT4 Quantization, AWQ Scaling & Lossless Speculative Decoding."""

from __future__ import annotations

import torch


def quantize_per_group_int4(
    w: torch.Tensor,
    *,
    group_size: int = 32,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group INT4 quantization along the last dimension of a 2D weight tensor [out, in].

    - Symmetric INT4:  q in [-7, 7], scale = max(|g|) / 7, zero = 0
    - Asymmetric INT4: q in [0, 15], scale = (g_max - g_min) / 15, zero = round(-g_min / scale)
    Returns `(q, scales, zeros)` where `q` has shape [out, num_groups, group_size] (int8)
    and `scales`, `zeros` have shape [out, num_groups, 1].
    """
    assert w.ndim == 2 and w.shape[1] % group_size == 0
    rows, cols = w.shape
    num_groups = cols // group_size
    g = w.float().reshape(rows, num_groups, group_size)

    if symmetric:
        max_abs = g.abs().amax(dim=-1, keepdim=True)
        scales = (max_abs / 7.0).clamp_min(1e-8)
        zeros = torch.zeros_like(scales)
        q = torch.clamp(torch.round(g / scales), -7, 7).to(torch.int8)
    else:
        g_min = g.amin(dim=-1, keepdim=True)
        g_max = g.amax(dim=-1, keepdim=True)
        scales = ((g_max - g_min) / 15.0).clamp_min(1e-8)
        zeros = -g_min / scales
        q = torch.clamp(torch.round((g - g_min) / scales), 0, 15).to(torch.int8)

    return q, scales, zeros


def dequantize_per_group_int4(
    q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct FP32 weight matrix [out, in] from per-group INT4 (q, scales, zeros)."""
    w_hat = scales * (q.float() - zeros)
    return w_hat.reshape(q.shape[0], -1)


def awq_salient_channel_scale(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """AWQ activation-aware channel scaling: Y = X @ W = (X * diag(s)^-1) @ (diag(s) * W).

    Args:
        x: Activation matrix [B, K]
        w: Weight matrix [K, N]
    Returns:
        `(x_scaled, w_scaled, s)` where `s = mean(|X|, dim=0)^alpha` (clamped >= 1e-6).
    """
    act_scale = x.float().abs().mean(dim=0).clamp_min(1e-6)
    s = act_scale.pow(alpha)
    x_scaled = x.float() / s[None, :]
    w_scaled = w.float() * s[:, None]
    return x_scaled, w_scaled, s


def speculative_modified_rejection_sample(
    p: torch.Tensor,
    q: torch.Tensor,
    *,
    n_samples: int = 120_000,
    seed: int = 0,
) -> dict:
    """Monte-Carlo verification of Leviathan et al. Modified Rejection Sampling.

    Propose x ~ q, accept with prob min(1, p(x)/q(x)), otherwise resample from norm(max(0, p - q)).
    """
    gen = torch.Generator(device=p.device).manual_seed(seed)
    p = p.float() / p.float().sum()
    q = q.float() / q.float().sum()

    x = torch.multinomial(q, num_samples=n_samples, replacement=True, generator=gen)
    accept_prob = torch.clamp(p[x] / q[x].clamp_min(1e-12), max=1.0)
    u = torch.rand(n_samples, device=p.device, generator=gen)
    accepted = u < accept_prob

    residual = torch.clamp(p - q, min=0.0)
    n_rej = int((~accepted).sum().item())
    out = x.clone()
    if n_rej > 0 and residual.sum().item() > 0.0:
        p_prime = residual / residual.sum()
        out[~accepted] = torch.multinomial(p_prime, num_samples=n_rej, replacement=True, generator=gen)

    emp_p = torch.bincount(out, minlength=p.numel()).float() / n_samples
    tvd = 0.5 * (emp_p - p).abs().sum().item()
    emp_acc = accepted.float().mean().item()
    theory_acc = torch.minimum(p, q).sum().item()
    return {
        "empirical_p": emp_p,
        "tvd": tvd,
        "empirical_accept_rate": emp_acc,
        "theory_accept_rate": theory_acc,
    }


def speculative_expected_speedup(alpha: float, gamma: int, draft_cost_ratio: float) -> dict:
    """Exact expected tokens per verification step and small-batch speedup."""
    if abs(1.0 - alpha) < 1e-9:
        exp_tokens = float(gamma + 1)
    else:
        exp_tokens = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
    speedup = exp_tokens / (1.0 + gamma * draft_cost_ratio)
    return {
        "expected_tokens": exp_tokens,
        "speedup": speedup,
    }
```

</details>
