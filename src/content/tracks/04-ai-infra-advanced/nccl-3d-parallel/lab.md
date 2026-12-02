---
noteTitle: 动手实验代码
order: 1
---

# 集合通信与 3D 并行 · 动手实验代码

## Lab Kata · Ring-AllReduce 步进仿真与 Megatron TP 精确等价 (`nccl-3d-parallel`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，进程内确定性仿真，无需多卡或 Gloo 端口即可精确验证前反向数值对齐）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node nccl-3d-parallel --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `ring_allreduce_simulate`：两阶段 Scatter-Reduce + AllGather 仿真，验证 N 卡精确求和与单卡发送字节 $2\frac{N-1}{N}\Psi$；
   - `ring_allreduce_time_s`：$\alpha$-$\beta$ 通信耗时公式；
   - `megatron_tp_mlp_forward`：列切 `w1` → 本地 `GeLU`（零通信）→ 行切 `w2` → 单次 Ring-AllReduce，前反向梯度与单卡完全等价。
3. **跑绿灯**：`python scripts/run-labs.py --node nccl-3d-parallel`
4. **故障注入演练**：`python scripts/run-labs.py --node nccl-3d-parallel --mode bugs`（复现先行切再过 GeLU 数学崩塌与 PCIe/大环延迟悬崖）
5. **参考答案**：`python scripts/run-labs.py --node nccl-3d-parallel --mode solution`

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Ring-AllReduce Simulator & Megatron-LM Column/Row Tensor Parallelism.

运行验证：
  python scripts/run-labs.py --node nccl-3d-parallel --mode exercise
核对参考答案：
  python scripts/run-labs.py --node nccl-3d-parallel --mode solution
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ring_allreduce_simulate(rank_tensors: list[torch.Tensor]) -> tuple[list[torch.Tensor], dict]:
    """Step-by-step Ring-AllReduce (Scatter-Reduce + AllGather) across N ranks.

    Requirements:
      - Split each rank's flattened tensor into `N = len(rank_tensors)` equal chunks.
      - Phase 1 (Scatter-Reduce, N-1 steps): rank r sends chunk `(r - step) % N` to `(r + 1) % N`,
        receives from `(r - 1) % N`, and accumulates into chunk `(r - step - 1) % N`.
      - Phase 2 (AllGather, N-1 steps): rank r forwards reduced chunk `(r - step + 1) % N`
        and overwrites chunk `(r - step) % N` with data received from `(r - 1) % N`.
      - Avoid in-place mutation so PyTorch autograd flows cleanly through the simulation!
      - Return `(reduced_tensors, stats)` with keys:
        "world_size", "total_steps", "bytes_sent_per_rank", "theory_bytes_per_rank".
    """
    # TODO(Kata): 实现两阶段 Ring-AllReduce（N-1 步 Scatter-Reduce + N-1 步 AllGather）并统计单卡发送字节数
    raise NotImplementedError("TODO(Kata): implement ring_allreduce_simulate")


def ring_allreduce_time_s(
    tensor_bytes: int,
    world_size: int,
    *,
    latency_s: float,
    link_bw_bytes_s: float,
) -> float:
    """Alpha-Beta Ring-AllReduce latency: T = 2*(N-1)*alpha + 2*((N-1)/N)*(Psi / B)."""
    # TODO(Kata): 按 alpha-beta 通信模型计算 Ring-AllReduce 耗时（秒）
    raise NotImplementedError("TODO(Kata): implement ring_allreduce_time_s")


def megatron_tp_mlp_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    tp_size: int = 2,
) -> tuple[torch.Tensor, dict]:
    """Megatron-LM ColumnParallel(w1) -> GeLU -> RowParallel(w2) -> 1 AllReduce exact equivalence.

    Requirements:
      - Slice w1 along column dim (dim=1) and w2 along row dim (dim=0) into `tp_size` shards.
      - Compute local partial outputs `F.gelu(x @ w1_r) @ w2_r` on each rank (zero mid-MLP comm!).
      - Combine partial outputs with a single `ring_allreduce_simulate` call.
      - Return `(output_tensor, {"tp_size": tp_size, "allreduce_count": 1, "comm_bytes_per_rank": ...})`.
    """
    # TODO(Kata): 实现 Megatron 列切 w1 -> 本地 GeLU -> 行切 w2 -> 单次 Ring-AllReduce 的 TP MLP
    raise NotImplementedError("TODO(Kata): implement megatron_tp_mlp_forward")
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

ring_allreduce_simulate = mod.ring_allreduce_simulate
ring_allreduce_time_s = mod.ring_allreduce_time_s
megatron_tp_mlp_forward = mod.megatron_tp_mlp_forward


class TestNCCLAnd3DParallel(unittest.TestCase):
    def test_ring_allreduce_exact_sum_and_bandwidth_volume(self):
        torch.manual_seed(0)
        world = 4
        rank_tensors = [torch.randn(128) for _ in range(world)]
        expected = sum(rank_tensors)

        out_list, stats = ring_allreduce_simulate(rank_tensors)
        self.assertEqual(len(out_list), world)
        for r, out in enumerate(out_list):
            self.assertTrue(torch.allclose(out, expected, atol=1e-5, rtol=1e-5), f"Rank {r} mismatch")

        self.assertEqual(stats["total_steps"], 2 * (world - 1))
        tensor_bytes = 128 * 4
        self.assertAlmostEqual(stats["bytes_sent_per_rank"], 2 * (world - 1) / world * tensor_bytes, places=4)
        self.assertAlmostEqual(stats["bytes_sent_per_rank"], stats["theory_bytes_per_rank"], places=4)

    def test_ring_alpha_beta_time_formula(self):
        t = ring_allreduce_time_s(tensor_bytes=100_000_000, world_size=8, latency_s=1e-6, link_bw_bytes_s=50e9)
        expected = 2 * 7 * 1e-6 + 2 * (7 / 8) * (100_000_000 / 50e9)
        self.assertAlmostEqual(t, expected, places=10)

    def test_megatron_tp_mlp_exact_forward_and_backward_equivalence(self):
        torch.manual_seed(42)
        b, d, h = 8, 32, 128
        x_ref = torch.randn(b, d, requires_grad=True)
        w1_ref = torch.randn(d, h, requires_grad=True)
        w2_ref = torch.randn(h, d, requires_grad=True)
        target = torch.randn(b, d)

        y_ref = F.gelu(x_ref @ w1_ref) @ w2_ref
        F.mse_loss(y_ref, target).backward()

        x_tp = x_ref.detach().clone().requires_grad_(True)
        w1_tp = w1_ref.detach().clone().requires_grad_(True)
        w2_tp = w2_ref.detach().clone().requires_grad_(True)
        y_tp, info = megatron_tp_mlp_forward(x_tp, w1_tp, w2_tp, tp_size=4)
        F.mse_loss(y_tp, target).backward()

        self.assertEqual(info["allreduce_count"], 1)
        self.assertTrue(torch.allclose(y_tp, y_ref, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(x_tp.grad, x_ref.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(w1_tp.grad, w1_ref.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(w2_tp.grad, w2_ref.grad, atol=1e-4, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Row-Before-Column Nonlinearity Bug & PCIe/IB Ring Latency Trap."""

from __future__ import annotations

import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import megatron_tp_mlp_forward, ring_allreduce_time_s


def drill_1_row_parallel_before_gelu_breaks_equivalence() -> None:
    """Fault 1: Applying GeLU to unreduced RowParallel partial sums breaks math because GeLU(a+b) != GeLU(a)+GeLU(b)."""
    print("=== Drill 1: 反序切分（先行切再过 GeLU 不做 AllReduce）彻底破坏数学等价性 ===")
    torch.manual_seed(0)
    x = torch.randn(4, 32)
    w1 = torch.randn(32, 64)
    w2 = torch.randn(64, 32)

    ref = F.gelu(x @ w1) @ w2
    good, _ = megatron_tp_mlp_forward(x, w1, w2, tp_size=2)

    # Buggy: split input dim of w1 (RowParallel first!) and skip AllReduce before GeLU
    x0, x1 = x.chunk(2, dim=1)
    w1_0, w1_1 = w1.chunk(2, dim=0)
    bad_mid = F.gelu(x0 @ w1_0) + F.gelu(x1 @ w1_1)  # BUG: GeLU(a) + GeLU(b) != GeLU(a + b)!
    bad = bad_mid @ w2

    good_err = (good - ref).abs().max().item()
    bad_err = (bad - ref).abs().max().item()
    print(f"  [Megatron 列切->GeLU->行切] max_err = {good_err:.2e} (严格等价，仅 1 次 AllReduce)")
    print(f"  [错误反序 行切->GeLU 无同步] max_err = {bad_err:.2f} (非线性函数不可分配，输出完全错误!)")
    assert good_err < 1e-4
    assert bad_err > 5.0
    print("  [根治] 永远先 ColumnParallel 过逐元素非线性（零通信），再 RowParallel 接 1 次 AllReduce。\n")


def drill_2_small_tensor_ring_latency_explosion_and_pcie_tp_cliff() -> None:
    """Fault 2: Running TP AllReduce over PCIe (25 GB/s) vs NVLink (450 GB/s), or Ring on huge N with tiny payload."""
    print("=== Drill 2: 跨 PCIe 跑重 TP 通信悬崖 + 大规模集群小张量 Ring 跳数延迟爆炸 ===")
    # 1) 16 MB TP activation AllReduce across 8 GPUs: NVLink 450 GB/s vs PCIe4 25 GB/s
    bytes_16m = 16 * 1024 * 1024
    t_nvlink_ms = ring_allreduce_time_s(bytes_16m, 8, latency_s=1e-6, link_bw_bytes_s=450e9) * 1e3
    t_pcie_ms = ring_allreduce_time_s(bytes_16m, 8, latency_s=2e-6, link_bw_bytes_s=25e9) * 1e3

    # 2) Tiny 4 KB scalar sync on N=1024 Ring: 2*(N-1)*alpha dominates completely!
    t_tiny_ring_ms = ring_allreduce_time_s(4096, 1024, latency_s=3e-6, link_bw_bytes_s=50e9) * 1e3

    print(f"  [TP=8 16MB] NVLink={t_nvlink_ms:.3f} ms vs PCIe={t_pcie_ms:.3f} ms (慢了 {t_pcie_ms/t_nvlink_ms:.1f}x!)")
    print(f"  [N=1024 4KB Ring] 跳数延迟项占主导 -> 耗时高达 {t_tiny_ring_ms:.2f} ms (带宽几乎闲置!)")
    assert t_pcie_ms > 15.0 * t_nvlink_ms
    assert t_tiny_ring_ms > 5.0
    print("  [根治] TP 锁死在单机 NVLink 域内；大集群小张量依靠 NCCL Tree AllReduce (O(log N) 跳数) + 梯度分桶。\n")


if __name__ == "__main__":
    drill_1_row_parallel_before_gelu_breaks_equivalence()
    drill_2_small_tensor_ring_latency_explosion_and_pcie_tp_cliff()
    print("All NCCL & 3D Parallelism fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Ring-AllReduce Simulator & Megatron-LM Column/Row Tensor Parallelism."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ring_allreduce_simulate(rank_tensors: list[torch.Tensor]) -> tuple[list[torch.Tensor], dict]:
    """Step-by-step differentiable Ring-AllReduce (Scatter-Reduce + AllGather) across N ranks.

    Returns `(reduced_tensors, stats)` where every rank holds the exact element-wise sum
    and `stats` verifies per-rank bytes sent == 2 * (N - 1) / N * tensor_bytes.
    """
    world = len(rank_tensors)
    if world < 1:
        raise ValueError("rank_tensors must be non-empty")
    orig_shape = rank_tensors[0].shape
    flat_len = rank_tensors[0].numel()
    if flat_len % world != 0:
        raise ValueError(f"Tensor numel ({flat_len}) must be divisible by world_size ({world})")

    # Split each rank's flattened tensor into `world` equal chunks
    chunks: list[list[torch.Tensor]] = [
        list(t.reshape(-1).chunk(world)) for t in rank_tensors
    ]
    chunk_bytes = chunks[0][0].numel() * chunks[0][0].element_size()
    bytes_sent_per_rank = 0
    total_steps = 0

    # Phase 1: Scatter-Reduce (N - 1 steps)
    for step in range(world - 1):
        sent = [chunks[r][(r - step) % world] for r in range(world)]
        for r in range(world):
            left = (r - 1) % world
            r_idx = (r - step - 1) % world
            chunks[r][r_idx] = chunks[r][r_idx] + sent[left]
        bytes_sent_per_rank += chunk_bytes
        total_steps += 1

    # Phase 2: AllGather (N - 1 steps)
    for step in range(world - 1):
        sent = [chunks[r][(r - step + 1) % world] for r in range(world)]
        for r in range(world):
            left = (r - 1) % world
            r_idx = (r - step) % world
            chunks[r][r_idx] = sent[left]
        bytes_sent_per_rank += chunk_bytes
        total_steps += 1

    out = [torch.cat(chunks[r], dim=0).reshape(orig_shape) for r in range(world)]
    tensor_bytes = flat_len * rank_tensors[0].element_size()
    stats = {
        "world_size": world,
        "total_steps": total_steps,
        "bytes_sent_per_rank": bytes_sent_per_rank,
        "theory_bytes_per_rank": 2.0 * (world - 1) / world * tensor_bytes,
    }
    return out, stats


def ring_allreduce_time_s(
    tensor_bytes: int,
    world_size: int,
    *,
    latency_s: float,
    link_bw_bytes_s: float,
) -> float:
    """Alpha-Beta Ring-AllReduce latency: T = 2*(N-1)*alpha + 2*((N-1)/N)*(Psi / B)."""
    n = world_size
    return 2.0 * (n - 1) * latency_s + 2.0 * ((n - 1) / n) * (tensor_bytes / link_bw_bytes_s)


def megatron_tp_mlp_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    tp_size: int = 2,
) -> tuple[torch.Tensor, dict]:
    """Megatron-LM ColumnParallel(w1) -> GeLU -> RowParallel(w2) -> 1 AllReduce exact equivalence.

    Args:
        x:  [B, D_in]
        w1: [D_in, D_hidden] (split by columns across tp_size ranks)
        w2: [D_hidden, D_out] (split by rows across tp_size ranks)
    """
    d_hidden = w1.shape[1]
    if d_hidden % tp_size != 0:
        raise ValueError("d_hidden must be divisible by tp_size")
    shard = d_hidden // tp_size

    partials: list[torch.Tensor] = []
    for r in range(tp_size):
        w1_r = w1[:, r * shard : (r + 1) * shard]  # ColumnParallel shard
        w2_r = w2[r * shard : (r + 1) * shard, :]  # RowParallel shard
        # Elementwise GeLU needs ZERO communication between ColumnParallel & RowParallel!
        z_r = F.gelu(x @ w1_r)
        partials.append(z_r @ w2_r)

    reduced_list, comm_stats = ring_allreduce_simulate(partials)
    return reduced_list[0], {
        "tp_size": tp_size,
        "allreduce_count": 1,
        "comm_bytes_per_rank": comm_stats["bytes_sent_per_rank"],
    }
```

</details>
