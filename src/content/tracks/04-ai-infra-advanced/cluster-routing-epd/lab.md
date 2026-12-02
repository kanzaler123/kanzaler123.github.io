---
noteTitle: 动手实验代码
order: 1
---

# 集群路由、LoRA 与 EPD · 动手实验代码

## Lab Kata · Bounded-Load 前缀路由、Multi-LoRA 批合并与多模态 EPD 规划 (`cluster-routing-epd`)

- **硬件要求**：Tier 0（纯 CPU + PyTorch，离线完整验证 Bounded-Load Prefix-Aware 集群路由、支持异构秩的 Multi-LoRA 共享基座批合并计算与多模态 EPD 三池独立扩缩容规划器）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node cluster-routing-epd --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `route_prefix_aware_bounded`：最长公共前缀匹配 + 硬负载水位过滤（`max_load_ratio`）+ 重算率/负载加权打分与全集群饱和兜底；
   - `batched_multi_lora_forward`：单次共享基座大 GEMM + 按 `adapter_id` 分组执行异构秩（含 `None` 纯基座混合）SGMV 低秩叠加；
   - `plan_epd_cluster_sizing`：按多模态流量特征独立核算 `E / P / D` 副本数、小时成本以及相对全昂贵卡共置基线的成本节省率。
3. **跑绿灯**：`python scripts/run-labs.py --node cluster-routing-epd`
4. **故障注入演练**：`python scripts/run-labs.py --node cluster-routing-epd --mode bugs`（复现无界前缀路由触发热点单机排队雪崩，以及 500 租户独立合并权重造成 70 TB 显存爆炸）
5. **参考答案**：`python scripts/run-labs.py --node cluster-routing-epd --mode solution`

## 渐进式提示（卡壳时逐级展开）

<details><summary>Hint 1：概念与数据结构提示</summary>

- `route_prefix_aware_bounded`：
  - 对每个 Worker `w`，遍历 `w["cached_prefixes"]`，计算每条缓存前缀与 `request_tokens` 从下标 0 开始的连续相等长度（Longest Common Prefix），取最大值作为 `matched_tokens`。
  - `load_ratio = active_load / capacity`；先筛出 `load_ratio < max_load_ratio` 的健康节点，若为空则 `overloaded_fallback = True` 并回退到全部节点集合。
- `batched_multi_lora_forward`：先一次性算出 `out = x @ base_weight.T`，切忌在循环内把 `base_weight` 拷贝成多份！

</details>

<details><summary>Hint 2：核心数学与算法思路</summary>

- `route_prefix_aware_bounded` 代价公式：
  - `match_ratio = matched_tokens / len(request_tokens)`（空请求时取 `0.0`）；
  - `cost = alpha * (1.0 - match_ratio) + (1.0 - alpha) * load_ratio`；
  - 选出 `(cost, load_ratio, worker_id)` 字典序最小的节点返回。
- `batched_multi_lora_forward` 分组更新：
  - 遍历 `enumerate(adapter_ids)`，跳过 `None`，收集 `groups[aid].append(i)`；
  - 对每组 `aid, idxs`：取切片 `x_sub = x[idxs]`，按两步低秩投影计算 `delta = (x_sub @ A.T) @ B.T`，就地加回 `out[idxs] = out[idxs] + scaling * delta`。因为按 `aid` 分组，不同 `aid` 可以拥有完全不同的秩 $r_k$！
- `plan_epd_cluster_sizing`：
  - `total_prefill_tokens_per_req = avg_text_tokens + avg_images_per_req * tokens_per_image`
  - `n_encode = math.ceil((req_per_sec * avg_images_per_req) / (target_util * e_img_per_sec))`（若 `avg_images_per_req <= 0` 则为 `0`）
  - `n_prefill = math.ceil((req_per_sec * total_prefill_tokens_per_req) / (target_util * p_tok_per_sec))`
  - `n_decode = math.ceil((req_per_sec * avg_output_tokens) / (target_util * d_tok_per_sec))`
  - 共置基线需在昂贵的 `p_cost_per_hr` 卡上承载全部三段时长之和：`colocated_replicas = math.ceil(req_per_sec * (avg_images_per_req / e_img_per_sec + total_prefill_tokens_per_req / p_tok_per_sec + avg_output_tokens / d_tok_per_sec) / target_util)`。

</details>

<details><summary>Hint 3：边界条件与排坑检查</summary>

- `route_prefix_aware_bounded`：注意前缀匹配必须是**从位置 0 开始的连续最长公共前缀**（不能统计中间断续相同的 Token），且若 `workers` 为空应抛出 `ValueError`。
- `batched_multi_lora_forward`：使用 `out = (x @ base_weight.T).clone()` 后再分组加回，如果输入支持 `requires_grad`，避免触发 PyTorch in-place autograd 报错（可用 `out[idxs] = out[idxs] + ...` 或累加器保持干净）。
- `plan_epd_cluster_sizing`：注意纯文本场景 `avg_images_per_req == 0` 时 `n_encode` 必须精确为 `0`；`cost_saving_ratio = (colocated_hourly_cost - epd_hourly_cost) / colocated_hourly_cost`。

</details>

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Bounded-Load Prefix-Aware Routing, Multi-LoRA Batched SGMV & Multimodal EPD Sizing.

运行验证：
  python scripts/run-labs.py --node cluster-routing-epd --mode exercise
核对参考答案：
  python scripts/run-labs.py --node cluster-routing-epd --mode solution
"""

from __future__ import annotations

import torch


def route_prefix_aware_bounded(
    request_tokens: list[int],
    workers: list[dict],
    *,
    alpha: float = 0.7,
    max_load_ratio: float = 0.85,
) -> dict:
    """Route a request across inference workers using Bounded-Load Prefix-Aware scoring (Dynamo / llm-d style).

    Each worker in `workers` has:
      {"worker_id": str, "cached_prefixes": list[list[int]], "active_load": float, "capacity": float}

    Rules:
      1. For each worker, compute `matched_tokens` = longest contiguous common prefix length starting
         at index 0 between `request_tokens` and any sequence in `cached_prefixes`.
         `match_ratio = matched_tokens / len(request_tokens)` (0.0 if `request_tokens` is empty).
         `load_ratio = active_load / capacity`.
      2. Bounded-Load Filter: prefer workers with `load_ratio < max_load_ratio`.
         If NO worker satisfies `load_ratio < max_load_ratio` (cluster saturated), set
         `overloaded_fallback = True` and fall back to evaluating all workers.
      3. Within the candidate pool, choose the worker minimizing:
         `cost = alpha * (1.0 - match_ratio) + (1.0 - alpha) * load_ratio`
         (tie-break by lower `load_ratio`, then lexicographical `worker_id`).

    Return dict:
      "worker_id", "matched_tokens", "match_ratio", "load_ratio", "overloaded_fallback", "cost".
    """
    # TODO(Kata): 实现带硬负载水位防雪崩保护的 Bounded-Load Prefix-Aware 集群路由器
    raise NotImplementedError("TODO(Kata): implement route_prefix_aware_bounded")


def batched_multi_lora_forward(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    adapter_ids: list[str | None],
    adapters: dict[str, dict],
) -> torch.Tensor:
    """Compute a mixed-tenant Multi-LoRA batch using 1 shared base GEMM + grouped heterogeneous-rank updates.

    - `x`: `[B, d_in]`, `base_weight`: `[d_out, d_in]`.
    - `adapter_ids`: length `B` list where each entry is either an adapter key in `adapters` or `None` (base-only).
    - `adapters[aid]`: `{"A": Tensor[r, d_in], "B": Tensor[d_out, r], "scaling": float}` (ranks `r` may vary across adapters!).
    - Compute shared base projection `out = x @ base_weight.T` once for the full batch.
    - Group batch rows by `adapter_id` (skipping `None`) and add `scaling * ((x[idx] @ A.T) @ B.T)` per adapter group.
    Return `[B, d_out]` output tensor.
    """
    # TODO(Kata): 实现共享基座一次 GEMM + 按适配器分组的异构秩 Multi-LoRA 前向计算
    raise NotImplementedError("TODO(Kata): implement batched_multi_lora_forward")


def plan_epd_cluster_sizing(
    *,
    req_per_sec: float,
    avg_images_per_req: float,
    avg_text_tokens: float,
    tokens_per_image: int,
    avg_output_tokens: float,
    e_img_per_sec: float,
    p_tok_per_sec: float,
    d_tok_per_sec: float,
    e_cost_per_hr: float,
    p_cost_per_hr: float,
    d_cost_per_hr: float,
    target_util: float = 0.8,
) -> dict:
    """Size independent Encode (E), Prefill (P), and Decode (D) replica pools and compare hourly cost vs colocated baseline.

    Formulas:
      - `total_prefill_tokens_per_req = avg_text_tokens + avg_images_per_req * tokens_per_image`
      - `n_encode = 0` if `avg_images_per_req <= 0` else `ceil((req_per_sec * avg_images_per_req) / (target_util * e_img_per_sec))`
      - `n_prefill = ceil((req_per_sec * total_prefill_tokens_per_req) / (target_util * p_tok_per_sec))`
      - `n_decode = ceil((req_per_sec * avg_output_tokens) / (target_util * d_tok_per_sec))`
      - `epd_hourly_cost = n_encode * e_cost_per_hr + n_prefill * p_cost_per_hr + n_decode * d_cost_per_hr`
      - Monolithic colocated baseline (all 3 stages share expensive `p_cost_per_hr` GPUs):
        `colocated_replicas = ceil(req_per_sec * (avg_images_per_req / e_img_per_sec + total_prefill_tokens_per_req / p_tok_per_sec + avg_output_tokens / d_tok_per_sec) / target_util)`
        `colocated_hourly_cost = colocated_replicas * p_cost_per_hr`
      - `cost_saving_ratio = (colocated_hourly_cost - epd_hourly_cost) / colocated_hourly_cost` (0.0 if colocated_hourly_cost == 0).

    Return dict:
      "n_encode", "n_prefill", "n_decode", "total_prefill_tokens_per_req",
      "epd_hourly_cost", "colocated_replicas", "colocated_hourly_cost", "cost_saving_ratio".
    """
    # TODO(Kata): 实现多模态 EPD 三阶段独立扩缩容副本与小时成本核算规划器
    raise NotImplementedError("TODO(Kata): implement plan_epd_cluster_sizing")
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

route_prefix_aware_bounded = mod.route_prefix_aware_bounded
batched_multi_lora_forward = mod.batched_multi_lora_forward
plan_epd_cluster_sizing = mod.plan_epd_cluster_sizing


class TestClusterRoutingEPD(unittest.TestCase):
    def test_prefix_aware_routing_prefers_cached_worker_when_healthy(self):
        req = [10, 20, 30, 40, 50, 60, 70, 80]
        workers = [
            {"worker_id": "w0", "cached_prefixes": [[10, 20]], "active_load": 1.0, "capacity": 10.0},
            {"worker_id": "w1", "cached_prefixes": [[10, 20, 30, 40, 50, 60]], "active_load": 4.0, "capacity": 10.0},
            {"worker_id": "w2", "cached_prefixes": [[99, 98, 97]], "active_load": 0.0, "capacity": 10.0},
        ]
        res = route_prefix_aware_bounded(req, workers, alpha=0.7, max_load_ratio=0.85)
        self.assertEqual(res["worker_id"], "w1")
        self.assertEqual(res["matched_tokens"], 6)
        self.assertAlmostEqual(res["match_ratio"], 0.75, places=6)
        self.assertFalse(res["overloaded_fallback"])

    def test_bounded_load_guardrail_sheds_hotspot_and_handles_saturation(self):
        req = [1, 2, 3, 4, 5, 6, 7, 8]
        workers = [
            {"worker_id": "hot-w0", "cached_prefixes": [req], "active_load": 9.0, "capacity": 10.0},  # 90% >= 85%!
            {"worker_id": "warm-w1", "cached_prefixes": [[1, 2, 3, 4]], "active_load": 5.0, "capacity": 10.0},
            {"worker_id": "cold-w2", "cached_prefixes": [], "active_load": 1.0, "capacity": 10.0},
        ]
        # Must reject overloaded hot-w0 and pick warm-w1 (0.7*0.5 + 0.3*0.5 = 0.50 < cold-w2 0.7*1.0 + 0.3*0.1 = 0.73)
        res = route_prefix_aware_bounded(req, workers, alpha=0.7, max_load_ratio=0.85)
        self.assertEqual(res["worker_id"], "warm-w1")
        self.assertFalse(res["overloaded_fallback"])

        # All workers saturated (>= 85%) -> graceful fallback without crashing!
        saturated = [
            {"worker_id": "s0", "cached_prefixes": [req], "active_load": 9.5, "capacity": 10.0},
            {"worker_id": "s1", "cached_prefixes": [], "active_load": 8.8, "capacity": 10.0},
        ]
        sat_res = route_prefix_aware_bounded(req, saturated, alpha=0.7, max_load_ratio=0.85)
        self.assertTrue(sat_res["overloaded_fallback"])
        self.assertEqual(sat_res["worker_id"], "s0")

    def test_multi_lora_batched_forward_exact_equivalence_with_heterogeneous_ranks(self):
        torch.manual_seed(11)
        B, d_in, d_out = 9, 48, 32
        x = torch.randn(B, d_in)
        w0 = torch.randn(d_out, d_in) * 0.2
        adapters = {
            "tenant_r4": {"A": torch.randn(4, d_in) * 0.15, "B": torch.randn(d_out, 4) * 0.15, "scaling": 2.0},
            "tenant_r16": {"A": torch.randn(16, d_in) * 0.15, "B": torch.randn(d_out, 16) * 0.15, "scaling": 0.5},
            "tenant_r8": {"A": torch.randn(8, d_in) * 0.15, "B": torch.randn(d_out, 8) * 0.15, "scaling": 1.25},
        }
        adapter_ids = ["tenant_r4", None, "tenant_r16", "tenant_r4", "tenant_r8", None, "tenant_r16", "tenant_r8", None]

        y_batched = batched_multi_lora_forward(x, w0, adapter_ids, adapters)

        # Reference: explicit merged weight per request
        y_ref_rows = []
        for i, aid in enumerate(adapter_ids):
            if aid is None:
                y_ref_rows.append(x[i] @ w0.T)
            else:
                ad = adapters[aid]
                w_merged = w0 + ad["scaling"] * (ad["B"] @ ad["A"])
                y_ref_rows.append(x[i] @ w_merged.T)
        y_ref = torch.stack(y_ref_rows, dim=0)

        self.assertEqual(tuple(y_batched.shape), (B, d_out))
        self.assertTrue(torch.allclose(y_batched, y_ref, atol=1e-5, rtol=1e-4))

    def test_epd_cluster_sizing_scales_independently_and_reduces_cost(self):
        # Image-heavy multimodal traffic: 20 req/s, 8 images/req (576 visual tokens/img), cheap L40S for Encode ($1.2/hr)
        # vs expensive H100 for Prefill ($4.0/hr) and Decode ($3.2/hr)
        mm = plan_epd_cluster_sizing(
            req_per_sec=20.0,
            avg_images_per_req=8.0,
            avg_text_tokens=512.0,
            tokens_per_image=576,
            avg_output_tokens=256.0,
            e_img_per_sec=20.0,
            p_tok_per_sec=20_000.0,
            d_tok_per_sec=2_500.0,
            e_cost_per_hr=1.2,
            p_cost_per_hr=4.0,
            d_cost_per_hr=3.2,
            target_util=0.8,
        )
        self.assertAlmostEqual(mm["total_prefill_tokens_per_req"], 512.0 + 8 * 576, places=5)
        self.assertEqual(mm["n_encode"], 10)   # ceil(160 / (0.8 * 20)) = 10 cheap E GPUs
        self.assertEqual(mm["n_prefill"], 7)   # ceil(20 * 5120 / 16000) = 7
        self.assertEqual(mm["n_decode"], 3)    # ceil(20 * 256 / 2000) = 3
        self.assertLess(mm["epd_hourly_cost"], mm["colocated_hourly_cost"])
        self.assertGreater(mm["cost_saving_ratio"], 0.30)

        # Text-only workload: n_encode MUST drop cleanly to 0!
        text_only = plan_epd_cluster_sizing(
            req_per_sec=20.0,
            avg_images_per_req=0.0,
            avg_text_tokens=1024.0,
            tokens_per_image=576,
            avg_output_tokens=256.0,
            e_img_per_sec=20.0,
            p_tok_per_sec=20_000.0,
            d_tok_per_sec=2_500.0,
            e_cost_per_hr=1.2,
            p_cost_per_hr=4.0,
            d_cost_per_hr=3.2,
            target_util=0.8,
        )
        self.assertEqual(text_only["n_encode"], 0)
        self.assertEqual(text_only["n_prefill"], 2)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: Unbounded Prefix Routing Hotspot Collapse & Naive Multi-Tenant Weight Duplication."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import route_prefix_aware_bounded


def drill_1_unbounded_prefix_routing_causes_hotspot_queue_avalanche() -> None:
    """Fault 1: Greedy prefix-only routing sends 20 hot-prefix requests to 1 worker while 3 peers sit idle."""
    print("=== Drill 1: 无界前缀路由引发热点单机排队雪崩 vs Bounded-Load 自动泄洪 ===")
    hot_prefix = list(range(100))

    # Simulation A: Unbounded greedy prefix routing (max_load_ratio = inf)
    w_unbounded = [
        {"worker_id": f"w{i}", "cached_prefixes": [hot_prefix] if i == 0 else [], "active_load": 0.0, "capacity": 10.0}
        for i in range(4)
    ]
    for _ in range(20):
        pick = route_prefix_aware_bounded(hot_prefix, w_unbounded, alpha=0.85, max_load_ratio=999.0)
        for w in w_unbounded:
            if w["worker_id"] == pick["worker_id"]:
                w["active_load"] += 1.0

    # Simulation B: Bounded-Load Prefix-Aware routing (cap at 80%, warm replicas automatically upon spill!)
    w_bounded = [
        {"worker_id": f"w{i}", "cached_prefixes": [hot_prefix] if i == 0 else [], "active_load": 0.0, "capacity": 10.0}
        for i in range(4)
    ]
    for _ in range(20):
        pick = route_prefix_aware_bounded(hot_prefix, w_bounded, alpha=0.85, max_load_ratio=0.80)
        for w in w_bounded:
            if w["worker_id"] == pick["worker_id"]:
                w["active_load"] += 1.0
                if hot_prefix not in w["cached_prefixes"]:
                    w["cached_prefixes"].append(hot_prefix)  # Automatic hot-prefix replication!

    loads_bad = [int(w["active_load"]) for w in w_unbounded]
    loads_ok = [int(w["active_load"]) for w in w_bounded]
    print(f"  [缺陷: 无界前缀路由] 各节点队列深度 = {loads_bad} -> w0 暴涨至 200% 过载雪崩, 其余节点完全闲置!")
    print(f"  [修复: Bounded-Load] 各节点队列深度 = {loads_ok} -> w0 封顶 80% 自动泄洪并热复制热点前缀!")
    assert max(loads_bad) >= 18 and max(loads_ok) <= 8
    print("  [根治] 集群路由必须设置负载水位上限警戒线（Dynamo / llm-d EPP），让热点前缀按压力自然水平复制。\n")


def drill_2_per_tenant_merged_models_vs_slora_shared_base_memory() -> None:
    """Fault 2: Merging 500 tenant LoRAs into separate 70B models explodes cluster VRAM by >300x."""
    print("=== Drill 2: 500 租户独立合并 70B 权重引发 70 TB 显存灾难 vs Multi-LoRA 共享基座 ===")
    n_tenants = 500
    base_70b_gb = 140.0
    lora_r16_gb = 0.165  # ~82M params in BF16 across all linear projections

    merged_total_gb = n_tenants * base_70b_gb
    slora_total_gb = base_70b_gb + n_tenants * lora_r16_gb
    gpu_80gb_merged = int(merged_total_gb / 80.0)
    gpu_80gb_slora = int((slora_total_gb + 79.9) / 80.0)

    print(f"  [缺陷: 逐租户合并独立部署] 总权重 = {merged_total_gb/1024:.1f} TB (仅装权重就需 {gpu_80gb_merged} 张 80GB H100!)")
    print(f"  [修复: S-LoRA 共享基座   ] 总权重 = {slora_total_gb:.1f} GB (仅需 {gpu_80gb_slora} 张卡 + Unified Paging, 节省 {merged_total_gb/slora_total_gb:.0f}x!)")
    assert merged_total_gb / slora_total_gb > 300.0
    print("  [根治] 共享基座一次大 GEMM + Punica SGMV 分组低秩计算 + (adapter_id, block_hash) 复合前缀缓存键。\n")


if __name__ == "__main__":
    drill_1_unbounded_prefix_routing_causes_hotspot_queue_avalanche()
    drill_2_per_tenant_merged_models_vs_slora_shared_base_memory()
    print("All Cluster Routing, Multi-LoRA & EPD fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Bounded-Load Prefix-Aware Routing, Multi-LoRA Batched SGMV & Multimodal EPD Sizing."""

from __future__ import annotations

import math

import torch


def _longest_common_prefix(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def route_prefix_aware_bounded(
    request_tokens: list[int],
    workers: list[dict],
    *,
    alpha: float = 0.7,
    max_load_ratio: float = 0.85,
) -> dict:
    if not workers:
        raise ValueError("workers list must not be empty")

    req_len = len(request_tokens)
    evaluated: list[dict] = []
    for w in workers:
        wid = str(w["worker_id"])
        cap = float(w["capacity"])
        if cap <= 0:
            raise ValueError(f"Worker {wid} capacity must be positive")
        load_ratio = float(w["active_load"]) / cap
        best_match = 0
        for pref in w.get("cached_prefixes", []):
            m = _longest_common_prefix(request_tokens, pref)
            if m > best_match:
                best_match = m
        match_ratio = (best_match / float(req_len)) if req_len > 0 else 0.0
        cost = alpha * (1.0 - match_ratio) + (1.0 - alpha) * load_ratio
        evaluated.append({
            "worker_id": wid,
            "matched_tokens": best_match,
            "match_ratio": match_ratio,
            "load_ratio": load_ratio,
            "cost": cost,
        })

    healthy = [e for e in evaluated if e["load_ratio"] < max_load_ratio]
    overloaded_fallback = len(healthy) == 0
    pool = evaluated if overloaded_fallback else healthy

    chosen = min(pool, key=lambda e: (e["cost"], e["load_ratio"], e["worker_id"]))
    return {
        "worker_id": chosen["worker_id"],
        "matched_tokens": chosen["matched_tokens"],
        "match_ratio": chosen["match_ratio"],
        "load_ratio": chosen["load_ratio"],
        "overloaded_fallback": overloaded_fallback,
        "cost": chosen["cost"],
    }


def batched_multi_lora_forward(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    adapter_ids: list[str | None],
    adapters: dict[str, dict],
) -> torch.Tensor:
    if x.shape[0] != len(adapter_ids):
        raise ValueError(f"Batch size {x.shape[0]} != len(adapter_ids) {len(adapter_ids)}")

    # 1. Single shared base GEMM across the entire heterogeneous batch
    out = x @ base_weight.T

    # 2. Grouped segmented low-rank updates (Punica SGMV semantics)
    groups: dict[str, list[int]] = {}
    for i, aid in enumerate(adapter_ids):
        if aid is not None:
            if aid not in adapters:
                raise KeyError(f"Unknown adapter_id: {aid!r}")
            groups.setdefault(aid, []).append(i)

    if not groups:
        return out

    delta_full = torch.zeros_like(out)
    for aid, idxs in groups.items():
        ad = adapters[aid]
        idx_t = torch.tensor(idxs, dtype=torch.long, device=x.device)
        x_sub = x.index_select(0, idx_t)
        a_mat = ad["A"]
        b_mat = ad["B"]
        scaling = float(ad["scaling"])
        delta = scaling * ((x_sub @ a_mat.T) @ b_mat.T)
        delta_full.index_add_(0, idx_t, delta)

    return out + delta_full


def plan_epd_cluster_sizing(
    *,
    req_per_sec: float,
    avg_images_per_req: float,
    avg_text_tokens: float,
    tokens_per_image: int,
    avg_output_tokens: float,
    e_img_per_sec: float,
    p_tok_per_sec: float,
    d_tok_per_sec: float,
    e_cost_per_hr: float,
    p_cost_per_hr: float,
    d_cost_per_hr: float,
    target_util: float = 0.8,
) -> dict:
    total_prefill_tokens = float(avg_text_tokens) + float(avg_images_per_req) * float(tokens_per_image)

    n_encode = (
        0
        if avg_images_per_req <= 0
        else math.ceil((req_per_sec * avg_images_per_req) / (target_util * e_img_per_sec))
    )
    n_prefill = (
        0
        if total_prefill_tokens <= 0
        else math.ceil((req_per_sec * total_prefill_tokens) / (target_util * p_tok_per_sec))
    )
    n_decode = (
        0
        if avg_output_tokens <= 0
        else math.ceil((req_per_sec * avg_output_tokens) / (target_util * d_tok_per_sec))
    )

    epd_hourly_cost = (
        n_encode * float(e_cost_per_hr)
        + n_prefill * float(p_cost_per_hr)
        + n_decode * float(d_cost_per_hr)
    )

    gpu_sec_per_req = (
        (avg_images_per_req / e_img_per_sec if avg_images_per_req > 0 else 0.0)
        + (total_prefill_tokens / p_tok_per_sec if total_prefill_tokens > 0 else 0.0)
        + (avg_output_tokens / d_tok_per_sec if avg_output_tokens > 0 else 0.0)
    )
    colocated_replicas = math.ceil((req_per_sec * gpu_sec_per_req) / target_util) if req_per_sec > 0 else 0
    colocated_hourly_cost = colocated_replicas * float(p_cost_per_hr)
    cost_saving_ratio = (
        (colocated_hourly_cost - epd_hourly_cost) / colocated_hourly_cost
        if colocated_hourly_cost > 0
        else 0.0
    )

    return {
        "n_encode": n_encode,
        "n_prefill": n_prefill,
        "n_decode": n_decode,
        "total_prefill_tokens_per_req": total_prefill_tokens,
        "epd_hourly_cost": epd_hourly_cost,
        "colocated_replicas": colocated_replicas,
        "colocated_hourly_cost": colocated_hourly_cost,
        "cost_saving_ratio": cost_saving_ratio,
    }
```

</details>
