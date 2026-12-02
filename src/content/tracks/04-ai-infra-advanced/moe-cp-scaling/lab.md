---
noteTitle: 动手实验代码
order: 1
---

# MoE 专家并行与长上下文 · 动手实验代码

## Lab Kata · ZigZag Ring Attention、Aux-Free 路由均衡与 MoE 带宽模型 (`moe-cp-scaling`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，离线精确复现 Ring CP 负载均衡、DeepSeek-V3 动态偏置均衡与优惠券收集者带宽稀释）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node moe-cp-scaling --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `simulate_ring_attention_cp`：对比 Contiguous（~7× 偏斜）与 ZigZag（1.00× 完美均衡）Causal Ring Attention，并与 `F.scaled_dot_product_attention` 精确数值对齐；
   - `aux_free_router_balance`：DeepSeek-V3 Auxiliary-Loss-Free 动态偏置路由均衡；
   - `moe_decode_expert_batch_model`：$B_{\text{expert}} = B_{\text{global}} K / E$ 与优惠券收集者 HBM 激活专家数模型。
3. **跑绿灯**：`python scripts/run-labs.py --node moe-cp-scaling`
4. **故障注入演练**：`python scripts/run-labs.py --node moe-cp-scaling --mode bugs`（复现 7× Causal 负载偏斜与 MoE 路由坍塌/小 Batch 稀释）
5. **参考答案**：`python scripts/run-labs.py --node moe-cp-scaling --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): ZigZag Ring Attention, Aux-Free MoE Balancing & MoE Decode Bandwidth Model.

运行验证：
  python scripts/run-labs.py --node moe-cp-scaling --mode exercise
核对参考答案：
  python scripts/run-labs.py --node moe-cp-scaling --mode solution
"""

from __future__ import annotations

import math
import torch


def simulate_ring_attention_cp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cp_size: int = 4,
    zigzag: bool = True,
) -> tuple[torch.Tensor, list[int], float]:
    """Simulate Causal Ring Attention across `cp_size` ranks with Contiguous vs ZigZag partitioning.

    Requirements:
      - `q, k, v` have shape `[B, H, N, D]`.
      - When `zigzag=True`: partition sequence into `2 * cp_size` chunks and pair symmetric chunks
        `{r, 2*cp_size - 1 - r}` for rank `r` -> achieves 1.0x causal load balance!
      - When `zigzag=False`: contiguous slice `r` -> severe causal imbalance (~7x for cp_size=4).
      - Perform Online Softmax over all KV blocks (skipping fully upper-triangular masked blocks),
        count valid unmasked `(q_pos >= k_pos)` attention pairs per rank in `work_per_rank`.
      - Return `(output, work_per_rank, max(work_per_rank) / min(work_per_rank))`.
    """
    # TODO(Kata): 实现 Contiguous vs ZigZag Ring Attention (Online Softmax + Causal 跳过 + 每卡计算量统计)
    raise NotImplementedError("TODO(Kata): implement simulate_ring_attention_cp")


def aux_free_router_balance(
    logits_steps: list[torch.Tensor],
    *,
    top_k: int,
    gamma: float = 0.02,
    use_aux_free: bool = True,
) -> dict:
    """DeepSeek-V3 Auxiliary-Loss-Free dynamic bias router balancer.

    At each step:
      - Compute `scores = torch.sigmoid(logits.float())`.
      - Pick Top-K experts using `scores + bias` (if `use_aux_free`) else `scores`.
      - Count tokens routed to each expert, compute `max_to_avg = counts.max() / avg_load`.
      - If `use_aux_free`: update `bias = bias - gamma * torch.sign(counts - avg_load)`.
    Return dict: {"initial_max_to_avg", "final_max_to_avg", "history", "final_bias", "last_counts"}.
    """
    # TODO(Kata): 实现 DeepSeek-V3 无辅助损失动态偏置路由均衡循环并记录初始/末尾 Max/Avg 负载比
    raise NotImplementedError("TODO(Kata): implement aux_free_router_balance")


def moe_decode_expert_batch_model(
    *,
    b_global: int,
    num_experts: int,
    top_k: int,
    expert_weight_bytes: int,
    hbm_bw_bytes_s: float,
) -> dict:
    """Analytical MoE Decode batch dilution & coupon-collector expert activation bandwidth model.

    Formulas:
      - `b_expert_expected = b_global * top_k / num_experts`
      - `prob_expert_active = 1 - (1 - top_k / num_experts) ** b_global`
      - `expected_active_experts = num_experts * prob_expert_active`
      - `total_weight_bytes_read = expected_active_experts * expert_weight_bytes`
      - `weight_read_ms = (total_weight_bytes_read / hbm_bw_bytes_s) * 1e3`
    """
    # TODO(Kata): 实现 MoE Decode 单专家有效 Batch 稀释公式与优惠券收集者 HBM 权重读取模型
    raise NotImplementedError("TODO(Kata): implement moe_decode_expert_batch_model")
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

simulate_ring_attention_cp = mod.simulate_ring_attention_cp
aux_free_router_balance = mod.aux_free_router_balance
moe_decode_expert_batch_model = mod.moe_decode_expert_batch_model


class TestMoEAndCPScaling(unittest.TestCase):
    def test_zigzag_vs_contiguous_ring_attention_exact_sdpa_and_balance(self):
        torch.manual_seed(0)
        q, k, v = [torch.randn(1, 4, 256, 32) for _ in range(3)]
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out_c, work_c, skew_c = simulate_ring_attention_cp(q, k, v, cp_size=4, zigzag=False)
        out_z, work_z, skew_z = simulate_ring_attention_cp(q, k, v, cp_size=4, zigzag=True)

        self.assertTrue(torch.allclose(out_c, ref, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(out_z, ref, atol=1e-5, rtol=1e-4))
        self.assertGreater(skew_c, 6.5)  # ~7x causal imbalance on cp_size=4
        self.assertAlmostEqual(skew_z, 1.0, places=5)
        self.assertEqual(len(set(work_z)), 1)

    def test_deepseek_v3_aux_free_router_reduces_hotspot_skew(self):
        torch.manual_seed(42)
        pop_bias = torch.linspace(-1.5, 1.5, 32)
        logits_steps = [torch.randn(2048, 32) * 0.5 + pop_bias for _ in range(180)]

        no_bal = aux_free_router_balance(logits_steps, top_k=4, gamma=0.005, use_aux_free=False)
        bal = aux_free_router_balance(logits_steps, top_k=4, gamma=0.005, use_aux_free=True)

        self.assertGreater(no_bal["final_max_to_avg"], 3.0)
        self.assertLess(bal["final_max_to_avg"], 1.30)
        self.assertLess(bal["final_max_to_avg"], bal["initial_max_to_avg"] * 0.35)

    def test_moe_decode_expert_batch_and_coupon_collector_bandwidth(self):
        # DeepSeek-V3-like: E=256, K=8, B_global=128 -> B_expert = 4.0
        rep = moe_decode_expert_batch_model(
            b_global=128,
            num_experts=256,
            top_k=8,
            expert_weight_bytes=40_000_000,
            hbm_bw_bytes_s=3.35e12,
        )
        self.assertAlmostEqual(rep["b_expert_expected"], 4.0, places=6)
        expected_p = 1.0 - (1.0 - 8 / 256) ** 128
        self.assertAlmostEqual(rep["prob_expert_active"], expected_p, places=6)
        self.assertAlmostEqual(rep["expected_active_experts"], 256 * expected_p, places=4)
        self.assertGreater(rep["expected_active_experts"], 250.0)  # Nearly all 256 experts touched!


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Causal Ring Load Imbalance & MoE Routing Collapse."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import aux_free_router_balance, moe_decode_expert_batch_model, simulate_ring_attention_cp


def drill_1_contiguous_causal_cp_7x_straggler() -> None:
    """Fault 1: Contiguous splitting under causal mask gives Rank 3 ~7x the compute of Rank 0!"""
    print("=== Drill 1: 朴素顺序切分在 Causal Ring Attention 下导致 7x 极端负载失衡 ===")
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 2, 256, 32) for _ in range(3)]
    _, work_contig, skew_contig = simulate_ring_attention_cp(q, k, v, cp_size=4, zigzag=False)
    _, work_zigzag, skew_zigzag = simulate_ring_attention_cp(q, k, v, cp_size=4, zigzag=True)

    print(f"  [Contiguous 顺序切片] 各 Rank 计算对={work_contig} -> 负载偏斜比 = {skew_contig:.2f}x (Rank 0 闲置 85%!)")
    print(f"  [ZigZag   首尾配对] 各 Rank 计算对={work_zigzag} -> 负载偏斜比 = {skew_zigzag:.2f}x (完美 1.00x 均衡!)")
    assert skew_contig > 6.5
    assert abs(skew_zigzag - 1.0) < 1e-6
    print("  [根治] Causal Context Parallel 必选 ZigZag 对称配对 {r, 2P-1-r} 消除木桶短板。\n")


def drill_2_moe_routing_collapse_and_small_batch_dilution() -> None:
    """Fault 2: Without Aux-Free balancing, hotspot experts overload 3x+, while low-batch MoE reads huge weights for tiny B_expert."""
    print("=== Drill 2: MoE 无均衡路由坍塌 + 小并发 Decode 单专家 Batch 稀释陷阱 ===")
    torch.manual_seed(7)
    pop_bias = torch.linspace(-1.5, 1.5, 64)
    steps = [torch.randn(2048, 64) * 0.5 + pop_bias for _ in range(180)]

    no_bal = aux_free_router_balance(steps, top_k=4, gamma=0.005, use_aux_free=False)
    aux_free = aux_free_router_balance(steps, top_k=4, gamma=0.005, use_aux_free=True)

    print(f"  [无均衡 Router]   热点过载 Max/Avg: {no_bal['initial_max_to_avg']:.2f}x -> {no_bal['final_max_to_avg']:.2f}x (持续热点 OOM!)")
    print(f"  [DeepSeek AuxFree] 热点过载 Max/Avg: {aux_free['initial_max_to_avg']:.2f}x -> {aux_free['final_max_to_avg']:.2f}x (压近 1.0x!)")
    assert no_bal["final_max_to_avg"] > 3.0
    assert aux_free["final_max_to_avg"] < 1.50

    # Coupon-collector bandwidth dilution on DeepSeek-V3-like MoE (E=256, K=8) at B_global=32
    m = moe_decode_expert_batch_model(
        b_global=32, num_experts=256, top_k=8, expert_weight_bytes=50_000_000, hbm_bw_bytes_s=3.35e12
    )
    print(f"  [MoE Decode B=32] 单专家期望仅 {m['b_expert_expected']:.1f} tok，却触发 {m['expected_active_experts']:.1f}/256 个专家 HBM 搬运!")
    assert m["b_expert_expected"] == 1.0 and m["expected_active_experts"] > 150.0
    print("  [根治] 训练用 Aux-Free 动态偏置稳负载；Decode 推理采用 PD 分离 + 超大 EP 聚拢大全局 Batch。\n")


if __name__ == "__main__":
    drill_1_contiguous_causal_cp_7x_straggler()
    drill_2_moe_routing_collapse_and_small_batch_dilution()
    print("All MoE & Context Parallelism fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): ZigZag Ring Attention, Aux-Free MoE Balancing & MoE Decode Bandwidth Model."""

from __future__ import annotations

import math
import torch


def _online_attn_block(
    qi: torch.Tensor,
    kj: torch.Tensor,
    vj: torch.Tensor,
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    m_i: torch.Tensor,
    l_i: torch.Tensor,
    o_i: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    scores = torch.matmul(qi, kj.transpose(-1, -2)) * scale
    mask = k_pos[None, None, None, :] > q_pos[None, None, :, None]
    if bool(mask.all().item()):
        return m_i, l_i, o_i, 0
    scores = scores.masked_fill(mask, float("-inf"))
    row_max = scores.max(dim=-1, keepdim=True).values
    valid = torch.isfinite(row_max)
    m_new = torch.where(valid, torch.maximum(m_i, row_max), m_i)
    alpha = torch.where(torch.isfinite(m_i), torch.exp(m_i - m_new), torch.zeros_like(m_i))
    p = torch.where(valid, torch.exp(scores - m_new), torch.zeros_like(scores))
    l_new = alpha * l_i + p.sum(dim=-1, keepdim=True)
    o_new = alpha * o_i + torch.matmul(p, vj)
    active_pairs = int((~mask).sum().item())
    return m_new, l_new, o_new, active_pairs


def simulate_ring_attention_cp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cp_size: int = 4,
    zigzag: bool = True,
) -> tuple[torch.Tensor, list[int], float]:
    """Simulate Causal Ring Attention across `cp_size` ranks with Contiguous vs ZigZag partitioning.

    Args:
        q, k, v: Tensors of shape [B, H, N, D], where N is divisible by `2 * cp_size`.
    Returns:
        `(output [B, H, N, D], work_per_rank, load_skew_ratio)` where `load_skew_ratio = max(work)/min(work)`.
    """
    b, h, n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    num_chunks = 2 * cp_size if zigzag else cp_size
    if n % num_chunks != 0:
        raise ValueError(f"Sequence length {n} must be divisible by {num_chunks}")
    c_len = n // num_chunks
    pos_all = torch.arange(n, device=q.device)

    rank_indices: list[torch.Tensor] = []
    for r in range(cp_size):
        if zigzag:
            c1, c2 = r, 2 * cp_size - 1 - r
            idx = torch.cat([pos_all[c1 * c_len : (c1 + 1) * c_len], pos_all[c2 * c_len : (c2 + 1) * c_len]])
        else:
            idx = pos_all[r * c_len : (r + 1) * c_len]
        rank_indices.append(idx)

    o_full = torch.empty_like(q)
    work_per_rank: list[int] = []
    for r in range(cp_size):
        q_idx = rank_indices[r]
        qr = q[:, :, q_idx, :].float()
        m_i = torch.full((b, h, q_idx.numel(), 1), float("-inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((b, h, q_idx.numel(), 1), dtype=torch.float32, device=q.device)
        o_i = torch.zeros_like(qr)
        rank_ops = 0

        for step in range(cp_size):
            src = (r - step) % cp_size
            k_idx = rank_indices[src]
            for s_idx in k_idx.split(c_len):
                m_i, l_i, o_i, ops = _online_attn_block(
                    qr,
                    k[:, :, s_idx, :].float(),
                    v[:, :, s_idx, :].float(),
                    q_idx,
                    s_idx,
                    m_i,
                    l_i,
                    o_i,
                    scale,
                )
                rank_ops += ops
        o_full[:, :, q_idx, :] = (o_i / l_i).to(q.dtype)
        work_per_rank.append(rank_ops)

    skew = max(work_per_rank) / max(1, min(work_per_rank))
    return o_full, work_per_rank, float(skew)


def aux_free_router_balance(
    logits_steps: list[torch.Tensor],
    *,
    top_k: int,
    gamma: float = 0.02,
    use_aux_free: bool = True,
) -> dict:
    """DeepSeek-V3 Auxiliary-Loss-Free dynamic bias router balancer.

    At each step:
      - `scores = sigmoid(logits)`
      - Select Top-K experts by `scores + bias` (if `use_aux_free`) else `scores`.
      - Compute `counts` per expert and `avg_load = (num_tokens * top_k) / num_experts`.
      - Update `bias = bias - gamma * sign(counts - avg_load)` (zero gradient interference!).
    """
    if not logits_steps:
        raise ValueError("logits_steps must be non-empty")
    num_experts = logits_steps[0].shape[-1]
    bias = torch.zeros(num_experts, dtype=torch.float32, device=logits_steps[0].device)
    max_to_avg_history: list[float] = []
    last_counts = torch.zeros(num_experts)

    for logits in logits_steps:
        scores = torch.sigmoid(logits.float())
        routing_scores = scores + bias if use_aux_free else scores
        topk_idx = torch.topk(routing_scores, k=top_k, dim=-1).indices
        counts = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).float()
        avg_load = (logits.shape[0] * top_k) / num_experts
        max_to_avg_history.append((counts.max() / avg_load).item())
        last_counts = counts
        if use_aux_free:
            bias = bias - gamma * torch.sign(counts - avg_load)

    return {
        "initial_max_to_avg": max_to_avg_history[0],
        "final_max_to_avg": max_to_avg_history[-1],
        "history": max_to_avg_history,
        "final_bias": bias,
        "last_counts": last_counts,
    }


def moe_decode_expert_batch_model(
    *,
    b_global: int,
    num_experts: int,
    top_k: int,
    expert_weight_bytes: int,
    hbm_bw_bytes_s: float,
) -> dict:
    """Analytical MoE Decode batch dilution & coupon-collector expert activation bandwidth model.

    - Expected tokens per expert: `b_expert = b_global * top_k / num_experts`.
    - Under uniform independent routing per token, probability an expert is touched at least once:
      `p_active = 1 - (1 - top_k / num_experts) ** b_global`.
    - Expected distinct experts loaded from HBM: `E_active = num_experts * p_active`.
    - Total expert weight bytes read from HBM: `E_active * expert_weight_bytes`.
    """
    b_expert = (b_global * top_k) / num_experts
    p_active = 1.0 - (1.0 - (top_k / num_experts)) ** b_global
    expected_active_experts = num_experts * p_active
    total_weight_bytes = expected_active_experts * expert_weight_bytes
    weight_read_ms = (total_weight_bytes / hbm_bw_bytes_s) * 1e3
    return {
        "b_expert_expected": b_expert,
        "prob_expert_active": p_active,
        "expected_active_experts": expected_active_experts,
        "total_weight_bytes_read": total_weight_bytes,
        "weight_read_ms": weight_read_ms,
    }
```

</details>
