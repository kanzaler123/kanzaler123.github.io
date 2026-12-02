---
noteTitle: 动手实验代码
order: 1
---

# 万卡网络、容错与调度 · 动手实验代码

## Lab Kata · Rail-Optimized 拓扑、SDC/NCCL 诊断、异步检查点与 K8s Gang 调度 (`cluster-net-fault-k8s`)

- **硬件要求**：Tier 0（纯 CPU Python 标准库，无需集群或 K8s 环境即可离线模拟万卡 Rail-Optimized 网络跳数、鲁棒 MAD GPU 故障诊断、Young-Daly 异步检查点 Goodput 建模与拓扑感知 K8s Gang 调度器）

## Red → Green TDD Kata 流程
1. **看红灯**：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode exercise`
2. **动手补全**：打开 `exercise.py`，独立实现：
   - `simulate_rail_topology_comm`：精准区分机内 NVLink（0 跳）、同 Pod 同 Rail Leaf（1 跳）、同 Pod 跨 Rail Spine（3 跳）与跨 Pod Core（5 跳）的通信带宽与延迟；
   - `diagnose_cluster_faults`：基于 XID/ECC、心跳超时、中位数步时比值与鲁棒 MAD 校验和的万卡四类故障自动定责器；
   - `evaluate_async_checkpointing`：联立集群 MTBF 与 Young-Daly 公式定量对比同步存盘 vs 两阶段异步检查点的 ETTR（Goodput）；
   - `schedule_k8s_gang_jobs`：带优先级排序、单 Rail Group 优先拓扑打包与 All-or-Nothing 原子防死锁的 K8s Gang 调度器。
3. **跑绿灯**：`python scripts/run-labs.py --node cluster-net-fault-k8s`
4. **故障注入演练**：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode bugs`（复现朴素逐 Pod 调度引发双 64 卡作业 100% 死锁，以及万卡同步存盘吞噬 20%+ 有效算力）
5. **参考答案**：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode solution`

## 渐进式提示（卡壳时逐级展开）

<details><summary>Hint 1：概念与数据结构提示</summary>

- `simulate_rail_topology_comm` 按 4 层逻辑判定：
  1. `src_node == dst_node` $\Rightarrow$ `"intra_node_nvlink"` (`hops = 0`, 带宽 `nvlink_bw_gbs`)；
  2. `src_node // nodes_per_pod == dst_node // nodes_per_pod` 且 `src_gpu == dst_gpu` $\Rightarrow$ `"same_rail_leaf"` (`hops = 1`, 带宽 `nic_bw_gbs`)；
  3. 同 Pod 但 `src_gpu != dst_gpu` $\Rightarrow$ `"cross_rail_spine"` (`hops = 3`, 带宽 `nic_bw_gbs / spine_oversub_factor`)；
  4. 跨 Pod $\Rightarrow$ `"cross_pod_core"` (`hops = 5`, 带宽 `nic_bw_gbs / spine_oversub_factor`)。
- `diagnose_cluster_faults` 计算步时中位数与梯度校验和中位数时，**先剔除已确认硬件故障或挂死的 Rank**，避免坏卡把正常中位数带偏。

</details>

<details><summary>Hint 2：核心数学与算法思路</summary>

- `diagnose_cluster_faults` 的鲁棒 MAD 判定：
  - `med = median(vals)`，`mad = median([abs(v - med) for v in vals])`，鲁棒标准差 `sigma = 1.4826 * mad`；
  - 凡满足 `abs(v - med) > sdc_mad_thresh * max(sigma, 1e-6)` 的 Rank 标记为 `sdc_suspect_ranks`（注意：即使全部健康卡校验和完全一致使 `mad == 0`，该公式依然能精准抓出任何偏离 `> sdc_mad_thresh * 1e-6` 的静默错误卡！）。
- `evaluate_async_checkpointing`：
  - `cluster_mtbf_hours = node_mtbf_hours / num_nodes`，`tf_min = cluster_mtbf_hours * 60.0`；
  - `stall_min = (ckpt_size_gb_per_node / (storage_bw_gbs if mode == "sync" else pcie_bw_gbs)) / 60.0`；
  - `optimal_interval_min = max(math.sqrt(2.0 * stall_min * tf_min), stall_min * 2.0)`；
  - `ettr = (1.0 - stall_min / optimal_interval_min) / (1.0 + (0.5 * optimal_interval_min + recovery_minutes) / tf_min)`。
- `schedule_k8s_gang_jobs`：按 `(-priority, orig_idx)` 排序；对每个作业，先尝试在某个**单一 `rail_group`** 内的节点上能否一次性放下全部 `num_pods` 个 Pod（按剩余 GPU 从小到大优先选能塞下且最紧凑的节点做 Bin-Packing）；若无单一 `rail_group` 装得下，再在全集群尝试一次性放下全部 `num_pods`；若凑齐则原子提交扣减，否则完全回滚并记入 `pending`！

</details>

<details><summary>Hint 3：边界条件与排坑检查</summary>

- `simulate_rail_topology_comm` 字节换算：`payload_gb = payload_mb / 1024.0`，传输时间 `(payload_gb / eff_bw_gbs) * 1000.0` ms，交换机跳数开销 `(hops * switch_hop_us) / 1000.0` ms，两者相加为 `latency_ms`。
- `schedule_k8s_gang_jobs` 切忌直接就地修改传入的 `nodes` 列表里的字典，应先拷贝维护 `free_map`；且单台 8-GPU 节点可以同时容纳同一作业的多个 2-GPU 或 4-GPU Pod（只要每塞 1 个 Pod 扣减 `gpus_per_pod` 后仍 $\ge 0$）。
- `diagnose_cluster_faults` 返回的各 Rank 列表和 `cordon_nodes` 请按升序排序去重，确保结果确定性。

</details>

## `exercise.py`

```python
"""Stage 4 Lab (Kata Exercise): Rail-Optimized Fat-Tree, GPU SDC/NCCL Diagnostics, Async Checkpointing & K8s Gang Scheduler.

运行验证：
  python scripts/run-labs.py --node cluster-net-fault-k8s --mode exercise
核对参考答案：
  python scripts/run-labs.py --node cluster-net-fault-k8s --mode solution
"""

from __future__ import annotations


def simulate_rail_topology_comm(
    src_node: int,
    src_gpu: int,
    dst_node: int,
    dst_gpu: int,
    payload_mb: float,
    *,
    nodes_per_pod: int = 32,
    nvlink_bw_gbs: float = 900.0,
    nic_bw_gbs: float = 50.0,
    switch_hop_us: float = 1.2,
    spine_oversub_factor: float = 1.0,
) -> dict:
    """Model point-to-point transfer tier, switch hops, effective BW, and latency on a Rail-Optimized Fat-Tree.

    Tiers:
      - `src_node == dst_node`:
          tier="intra_node_nvlink", hops=0, eff_bw_gbs=nvlink_bw_gbs
      - Different node, same pod (`src_node // nodes_per_pod == dst_node // nodes_per_pod`) & same rail (`src_gpu == dst_gpu`):
          tier="same_rail_leaf", hops=1, eff_bw_gbs=nic_bw_gbs
      - Different node, same pod, different rail (`src_gpu != dst_gpu`):
          tier="cross_rail_spine", hops=3, eff_bw_gbs=nic_bw_gbs / spine_oversub_factor
      - Cross pod (`src_node // nodes_per_pod != dst_node // nodes_per_pod`):
          tier="cross_pod_core", hops=5, eff_bw_gbs=nic_bw_gbs / spine_oversub_factor

    Latency formula (milliseconds):
      `latency_ms = ((payload_mb / 1024.0) / eff_bw_gbs) * 1000.0 + (hops * switch_hop_us) / 1000.0`.
    Return dict: `{"tier": str, "hops": int, "eff_bw_gbs": float, "latency_ms": float}`.
    """
    # TODO(Kata): 实现 Rail-Optimized Fat-Tree 四级通信路径判定、跳数与有效带宽延迟计算
    raise NotImplementedError("TODO(Kata): implement simulate_rail_topology_comm")


def diagnose_cluster_faults(
    rank_metrics: list[dict],
    *,
    straggler_ratio: float = 1.5,
    sdc_mad_thresh: float = 6.0,
) -> dict:
    """Classify large-scale training cluster faults across hardware ECC/XID, NCCL hangs, stragglers, and SDC.

    Each record in `rank_metrics` contains:
      {"rank": int, "node": str, "xid_errors": list[int], "ecc_dbe": int,
       "step_time_ms": float, "grad_checksum": float, "heartbeat_age_s": float}

    Classification rules:
      1. `hardware_fault_ranks`: `ecc_dbe > 0` or `len(xid_errors) > 0`.
      2. `nccl_hang_ranks`: `heartbeat_age_s > 60.0`.
      3. Consider baseline-eligible ranks (neither hardware-faulted nor hung):
         - `straggler_ranks`: `step_time_ms > median(step_times) * straggler_ratio`.
         - `sdc_suspect_ranks`: using median & MAD of `grad_checksum` over baseline-eligible ranks,
           flag ranks where `abs(val - med) > sdc_mad_thresh * max(1.4826 * mad, 1e-6)`.
      4. `cordon_nodes`: sorted unique list of node names hosting any rank in the 4 fault lists.

    Return dict with sorted lists:
      "hardware_fault_ranks", "nccl_hang_ranks", "straggler_ranks", "sdc_suspect_ranks", "cordon_nodes".
    """
    # TODO(Kata): 实现结合 XID/ECC、心跳超时、中位数慢卡与鲁棒 MAD 静默错误(SDC)的故障定责器
    raise NotImplementedError("TODO(Kata): implement diagnose_cluster_faults")


def evaluate_async_checkpointing(
    *,
    num_nodes: int,
    node_mtbf_hours: float,
    ckpt_size_gb_per_node: float,
    pcie_bw_gbs: float,
    storage_bw_gbs: float,
    recovery_minutes: float,
    mode: str = "async",
) -> dict:
    """Compute cluster MTBF, Young-Daly optimal checkpoint interval, and Goodput (ETTR) for sync vs async ckpt.

    - `cluster_mtbf_hours = node_mtbf_hours / num_nodes`; `tf_min = cluster_mtbf_hours * 60.0`.
    - `mode == "sync"`: GPU stalls while flushing to remote storage -> `stall_min = (ckpt_size_gb_per_node / storage_bw_gbs) / 60.0`.
    - `mode == "async"`: GPU stalls only for fast PCIe copy to Host RAM -> `stall_min = (ckpt_size_gb_per_node / pcie_bw_gbs) / 60.0`.
    - `optimal_interval_min = max(sqrt(2.0 * stall_min * tf_min), 2.0 * stall_min)`.
    - `ettr = (1.0 - stall_min / optimal_interval_min) / (1.0 + (0.5 * optimal_interval_min + recovery_minutes) / tf_min)`.

    Return dict:
      "mode", "cluster_mtbf_hours", "stall_minutes", "optimal_interval_min", "ettr".
    """
    # TODO(Kata): 实现万卡联合 MTBF、Young-Daly 最优周期与同步/两阶段异步检查点 ETTR 模型
    raise NotImplementedError("TODO(Kata): implement evaluate_async_checkpointing")


def schedule_k8s_gang_jobs(
    nodes: list[dict],
    jobs: list[dict],
) -> dict:
    """All-or-Nothing topology-aware Kubernetes Gang Scheduler (Volcano / Kueue style).

    Inputs:
      - `nodes`: `[{"name": str, "free_gpus": int, "rail_group": str}, ...]`
      - `jobs`: `[{"job_id": str, "priority": int, "num_pods": int, "gpus_per_pod": int}, ...]`

    Scheduling rules:
      1. Process jobs in descending `priority` order (tie-break by input order).
      2. A job is scheduled ONLY IF all `num_pods` pods can be placed atomically (each pod requires
         `gpus_per_pod` on a single node; a node may host multiple pods if it has enough free GPUs).
         If not all pods fit, roll back all tentative reservations and put `job_id` into `pending` (ZERO partial allocation!).
      3. Topology-aware preference: first try placing ALL pods of the job inside a single `rail_group`
         (checking rail groups with smallest sufficient total capacity first, bin-packing onto nodes with
         smallest fitting `free_gpus` first). If no single `rail_group` can fit the whole gang, fall back
         to cluster-wide bin-packing across all nodes.
      4. `allocated_gpu_util = total_allocated_gpus / total_initial_gpus` (0.0 if cluster has 0 GPUs).

    Return dict:
      "scheduled" (`dict[job_id, list[node_name]]`), "pending" (`list[job_id]`),
      "remaining_gpus" (`dict[node_name, int]`), "allocated_gpu_util" (`float`).
    """
    # TODO(Kata): 实现优先级 + Rail 拓扑亲和 + 原子 All-or-Nothing 的 K8s Gang 调度器
    raise NotImplementedError("TODO(Kata): implement schedule_k8s_gang_jobs")
```

## `test_correctness.py`

```python
import importlib
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET = os.environ.get("LAB_TARGET", "exercise")
mod = importlib.import_module(TARGET)

simulate_rail_topology_comm = mod.simulate_rail_topology_comm
diagnose_cluster_faults = mod.diagnose_cluster_faults
evaluate_async_checkpointing = mod.evaluate_async_checkpointing
schedule_k8s_gang_jobs = mod.schedule_k8s_gang_jobs


class TestClusterNetFaultK8s(unittest.TestCase):
    def test_rail_optimized_fat_tree_tiers_hops_and_latency_ordering(self):
        # 64 MB tensor transfer across all 4 topological tiers
        intra = simulate_rail_topology_comm(0, 0, 0, 3, 64.0, nodes_per_pod=32, spine_oversub_factor=2.0)
        rail = simulate_rail_topology_comm(0, 2, 15, 2, 64.0, nodes_per_pod=32, spine_oversub_factor=2.0)
        spine = simulate_rail_topology_comm(0, 2, 15, 5, 64.0, nodes_per_pod=32, spine_oversub_factor=2.0)
        core = simulate_rail_topology_comm(0, 2, 40, 2, 64.0, nodes_per_pod=32, spine_oversub_factor=2.0)

        self.assertEqual((intra["tier"], intra["hops"]), ("intra_node_nvlink", 0))
        self.assertEqual((rail["tier"], rail["hops"]), ("same_rail_leaf", 1))
        self.assertEqual((spine["tier"], spine["hops"]), ("cross_rail_spine", 3))
        self.assertEqual((core["tier"], core["hops"]), ("cross_pod_core", 5))

        # NVLink << Same-Rail Leaf < Cross-Rail Spine < Cross-Pod Core
        self.assertLess(intra["latency_ms"], rail["latency_ms"])
        self.assertLess(rail["latency_ms"], spine["latency_ms"])
        self.assertLess(spine["latency_ms"], core["latency_ms"])
        self.assertAlmostEqual(spine["eff_bw_gbs"], rail["eff_bw_gbs"] / 2.0, places=6)

    def test_cluster_fault_diagnostics_ecc_hang_straggler_and_sdc(self):
        # 16 ranks across 8 nodes: inject all 4 distinct production failure modes
        metrics = []
        for r in range(16):
            metrics.append({
                "rank": r,
                "node": f"node-{r // 2}",
                "xid_errors": [48] if r == 1 else [],
                "ecc_dbe": 2 if r == 1 else 0,
                "step_time_ms": 210.0 if r == 6 else (100.0 + (r % 3) * 0.5),
                "grad_checksum": 9.876 if r == 11 else (1.500 + (r % 2) * 0.001),
                "heartbeat_age_s": 125.0 if r == 14 else 1.2,
            })

        diag = diagnose_cluster_faults(metrics, straggler_ratio=1.5, sdc_mad_thresh=6.0)
        self.assertEqual(diag["hardware_fault_ranks"], [1])
        self.assertEqual(diag["straggler_ranks"], [6])
        self.assertEqual(diag["sdc_suspect_ranks"], [11])
        self.assertEqual(diag["nccl_hang_ranks"], [14])
        self.assertEqual(diag["cordon_nodes"], ["node-0", "node-3", "node-5", "node-7"])

    def test_async_checkpointing_beats_sync_on_16k_gpu_goodput(self):
        # 2,048 8-GPU nodes (16,384 GPUs), single-node MTBF 4320h -> cluster MTBF ~2.11h
        sync_res = evaluate_async_checkpointing(
            num_nodes=2048,
            node_mtbf_hours=4320.0,
            ckpt_size_gb_per_node=60.0,
            pcie_bw_gbs=25.0,
            storage_bw_gbs=0.25,
            recovery_minutes=5.0,
            mode="sync",
        )
        async_res = evaluate_async_checkpointing(
            num_nodes=2048,
            node_mtbf_hours=4320.0,
            ckpt_size_gb_per_node=60.0,
            pcie_bw_gbs=25.0,
            storage_bw_gbs=0.25,
            recovery_minutes=5.0,
            mode="async",
        )
        self.assertAlmostEqual(async_res["cluster_mtbf_hours"], 4320.0 / 2048.0, places=6)
        self.assertLess(async_res["stall_minutes"], 0.1)  # ~2.4 seconds
        self.assertGreater(sync_res["stall_minutes"], 3.5)  # 4 minutes
        self.assertLess(async_res["optimal_interval_min"], sync_res["optimal_interval_min"] * 0.2)
        self.assertGreater(async_res["ettr"], 0.92)
        self.assertGreater(async_res["ettr"] - sync_res["ettr"], 0.15)

    def test_k8s_gang_scheduler_prevents_deadlock_and_packs_by_rail_group(self):
        nodes = [
            {"name": "r0-n0", "free_gpus": 8, "rail_group": "rail-0"},
            {"name": "r0-n1", "free_gpus": 8, "rail_group": "rail-0"},
            {"name": "r1-n0", "free_gpus": 8, "rail_group": "rail-1"},
            {"name": "r1-n1", "free_gpus": 8, "rail_group": "rail-1"},
        ]
        jobs = [
            {"job_id": "train-small", "priority": 50, "num_pods": 2, "gpus_per_pod": 8},   # 16 GPUs -> single rail!
            {"job_id": "train-giant", "priority": 100, "num_pods": 3, "gpus_per_pod": 8},  # 24 GPUs -> top priority!
            {"job_id": "eval-tiny", "priority": 10, "num_pods": 1, "gpus_per_pod": 8},     # 8 GPUs -> fits remaining!
        ]
        res = schedule_k8s_gang_jobs(nodes, jobs)
        # Highest priority `train-giant` (24 GPUs) scheduled first; `train-small` (16 GPUs) cannot fit in remaining 8 GPUs -> pending (NO partial leak!); `eval-tiny` (8 GPUs) fills remaining 8 GPUs -> 100% util!
        self.assertIn("train-giant", res["scheduled"])
        self.assertEqual(len(res["scheduled"]["train-giant"]), 3)
        self.assertEqual(res["pending"], ["train-small"])
        self.assertIn("eval-tiny", res["scheduled"])
        self.assertAlmostEqual(res["allocated_gpu_util"], 1.0, places=6)

        # Verify single-rail locality preference when a 16-GPU job lands on empty 2-rail cluster
        res2 = schedule_k8s_gang_jobs(
            nodes, [{"job_id": "rail-local", "priority": 10, "num_pods": 2, "gpus_per_pod": 8}]
        )
        placed_nodes = res2["scheduled"]["rail-local"]
        node_to_rg = {n["name"]: n["rail_group"] for n in nodes}
        self.assertEqual(len({node_to_rg[n] for n in placed_nodes}), 1)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 4 Fault-Injection Drills: K8s Pod-by-Pod Deadlock & Synchronous Checkpoint Goodput Collapse."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import evaluate_async_checkpointing, schedule_k8s_gang_jobs


def drill_1_naive_pod_scheduler_deadlocks_two_distributed_jobs() -> None:
    """Fault 1: Without Gang Scheduling, two 32-GPU jobs split a 32-GPU cluster 16/16 and both deadlock."""
    print("=== Drill 1: 缺少 K8s Gang 调度导致两个 32 卡训练作业互相占卡 100% 死锁 ===")
    nodes = [{"name": f"gpu-node-{i}", "free_gpus": 8, "rail_group": "rail-0"} for i in range(4)]
    jobs = [
        {"job_id": "llama-pretrain-a", "priority": 10, "num_pods": 4, "gpus_per_pod": 8},
        {"job_id": "llama-pretrain-b", "priority": 10, "num_pods": 4, "gpus_per_pod": 8},
    ]

    # Buggy: round-robin pod-by-pod scheduler grants 2 nodes to A and 2 nodes to B -> neither reaches WORLD_SIZE=32!
    naive_a, naive_b = 2, 2
    effective_naive = 0.0  # Both jobs block forever inside ncclCommInitRank!

    # Fixed: Gang Scheduler atomically commits all 4 nodes to Job A and queues Job B cleanly
    gang = schedule_k8s_gang_jobs(nodes, jobs)
    print(f"  [缺陷: 逐 Pod 调度] A 占 {naive_a}/4 节点, B 占 {naive_b}/4 节点 -> 全部卡死在 NCCL 初始化, 有效算力 {effective_naive:.0%}!")
    print(f"  [修复: Gang 调度  ] scheduled={list(gang['scheduled'].keys())}, pending={gang['pending']} -> 有效利用率 {gang['allocated_gpu_util']:.0%}!")
    assert "llama-pretrain-a" in gang["scheduled"]
    assert gang["pending"] == ["llama-pretrain-b"]
    assert gang["allocated_gpu_util"] == 1.0
    print("  [根治] 分布式训练必须在 K8s 启用 Kueue/Volcano Gang Scheduling (All-or-Nothing) 并配合 Rail 拓扑亲和。\n")


def drill_2_sync_checkpointing_destroys_16k_gpu_goodput() -> None:
    """Fault 2: Synchronous checkpoint flushing to remote storage wastes >20% of a 16K-GPU cluster."""
    print("=== Drill 2: 万卡同步写远程存储导致 Goodput (ETTR) 断崖暴跌，两阶段异步检查点救回 18%+ 算力 ===")
    sync_r = evaluate_async_checkpointing(
        num_nodes=2048, node_mtbf_hours=4320.0, ckpt_size_gb_per_node=60.0,
        pcie_bw_gbs=25.0, storage_bw_gbs=0.25, recovery_minutes=5.0, mode="sync",
    )
    async_r = evaluate_async_checkpointing(
        num_nodes=2048, node_mtbf_hours=4320.0, ckpt_size_gb_per_node=60.0,
        pcie_bw_gbs=25.0, storage_bw_gbs=0.25, recovery_minutes=5.0, mode="async",
    )
    print(f"  [同步写对象存储  ] 停机={sync_r['stall_minutes']:.2f} min | 最优周期={sync_r['optimal_interval_min']:.1f} min | ETTR={sync_r['ettr']:.1%}")
    print(f"  [两阶段异步写RAM ] 停机={async_r['stall_minutes']*60:.1f} sec  | 最优周期={async_r['optimal_interval_min']:.1f} min | ETTR={async_r['ettr']:.1%}")
    assert async_r["ettr"] - sync_r["ettr"] > 0.15
    print("  [根治] 阶段一秒级拷入本机 Pinned RAM 立即续训，阶段二由 CPU 后台异步持久化（PyTorch DCP async_save / MegaScale）。\n")


if __name__ == "__main__":
    drill_1_naive_pod_scheduler_deadlocks_two_distributed_jobs()
    drill_2_sync_checkpointing_destroys_16k_gpu_goodput()
    print("All Cluster Network, Fault & K8s Scheduling fault drills completed cleanly.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 4 Lab (Reference Solution): Rail-Optimized Fat-Tree, GPU SDC/NCCL Diagnostics, Async Checkpointing & K8s Gang Scheduler."""

from __future__ import annotations

import math
import statistics


def simulate_rail_topology_comm(
    src_node: int,
    src_gpu: int,
    dst_node: int,
    dst_gpu: int,
    payload_mb: float,
    *,
    nodes_per_pod: int = 32,
    nvlink_bw_gbs: float = 900.0,
    nic_bw_gbs: float = 50.0,
    switch_hop_us: float = 1.2,
    spine_oversub_factor: float = 1.0,
) -> dict:
    if src_node == dst_node:
        tier = "intra_node_nvlink"
        hops = 0
        eff_bw_gbs = float(nvlink_bw_gbs)
    elif (src_node // nodes_per_pod) == (dst_node // nodes_per_pod) and src_gpu == dst_gpu:
        tier = "same_rail_leaf"
        hops = 1
        eff_bw_gbs = float(nic_bw_gbs)
    elif (src_node // nodes_per_pod) == (dst_node // nodes_per_pod):
        tier = "cross_rail_spine"
        hops = 3
        eff_bw_gbs = float(nic_bw_gbs) / float(spine_oversub_factor)
    else:
        tier = "cross_pod_core"
        hops = 5
        eff_bw_gbs = float(nic_bw_gbs) / float(spine_oversub_factor)

    payload_gb = float(payload_mb) / 1024.0
    latency_ms = (payload_gb / eff_bw_gbs) * 1000.0 + (hops * float(switch_hop_us)) / 1000.0
    return {
        "tier": tier,
        "hops": hops,
        "eff_bw_gbs": eff_bw_gbs,
        "latency_ms": latency_ms,
    }


def diagnose_cluster_faults(
    rank_metrics: list[dict],
    *,
    straggler_ratio: float = 1.5,
    sdc_mad_thresh: float = 6.0,
) -> dict:
    hw_faults: set[int] = set()
    nccl_hangs: set[int] = set()
    rank_to_node: dict[int, str] = {}

    for rec in rank_metrics:
        r = int(rec["rank"])
        rank_to_node[r] = str(rec["node"])
        if int(rec.get("ecc_dbe", 0)) > 0 or len(rec.get("xid_errors", [])) > 0:
            hw_faults.add(r)
        if float(rec.get("heartbeat_age_s", 0.0)) > 60.0:
            nccl_hangs.add(r)

    eligible = [
        rec
        for rec in rank_metrics
        if int(rec["rank"]) not in hw_faults and int(rec["rank"]) not in nccl_hangs
    ]

    stragglers: set[int] = set()
    sdc_suspects: set[int] = set()

    if eligible:
        step_times = [float(rec["step_time_ms"]) for rec in eligible]
        med_time = statistics.median(step_times)
        for rec in eligible:
            if float(rec["step_time_ms"]) > med_time * straggler_ratio:
                stragglers.add(int(rec["rank"]))

        checksums = [float(rec["grad_checksum"]) for rec in eligible]
        med_cs = statistics.median(checksums)
        mad_cs = statistics.median([abs(v - med_cs) for v in checksums])
        rob_sigma = max(1.4826 * mad_cs, 1e-6)
        for rec in eligible:
            if abs(float(rec["grad_checksum"]) - med_cs) > sdc_mad_thresh * rob_sigma:
                sdc_suspects.add(int(rec["rank"]))

    all_bad_ranks = hw_faults | nccl_hangs | stragglers | sdc_suspects
    cordon_nodes = sorted({rank_to_node[r] for r in all_bad_ranks})

    return {
        "hardware_fault_ranks": sorted(hw_faults),
        "nccl_hang_ranks": sorted(nccl_hangs),
        "straggler_ranks": sorted(stragglers),
        "sdc_suspect_ranks": sorted(sdc_suspects),
        "cordon_nodes": cordon_nodes,
    }


def evaluate_async_checkpointing(
    *,
    num_nodes: int,
    node_mtbf_hours: float,
    ckpt_size_gb_per_node: float,
    pcie_bw_gbs: float,
    storage_bw_gbs: float,
    recovery_minutes: float,
    mode: str = "async",
) -> dict:
    if mode not in ("sync", "async"):
        raise ValueError(f"Unsupported mode: {mode!r}; expected 'sync' or 'async'")
    cluster_mtbf_hours = float(node_mtbf_hours) / float(num_nodes)
    tf_min = cluster_mtbf_hours * 60.0
    bw = float(storage_bw_gbs) if mode == "sync" else float(pcie_bw_gbs)
    stall_min = (float(ckpt_size_gb_per_node) / bw) / 60.0
    optimal_interval_min = max(math.sqrt(2.0 * stall_min * tf_min), 2.0 * stall_min)
    ettr = (1.0 - stall_min / optimal_interval_min) / (
        1.0 + (0.5 * optimal_interval_min + float(recovery_minutes)) / tf_min
    )
    return {
        "mode": mode,
        "cluster_mtbf_hours": cluster_mtbf_hours,
        "stall_minutes": stall_min,
        "optimal_interval_min": optimal_interval_min,
        "ettr": ettr,
    }


def _try_pack_gang(
    candidate_nodes: list[str],
    free_map: dict[str, int],
    num_pods: int,
    gpus_per_pod: int,
) -> list[str] | None:
    tentative = {n: free_map[n] for n in candidate_nodes}
    assigned: list[str] = []
    for _ in range(num_pods):
        fitting = [n for n in candidate_nodes if tentative[n] >= gpus_per_pod]
        if not fitting:
            return None
        # Best-fit bin-packing: pick node with smallest remaining fitting free GPUs (tie-break by name)
        chosen = min(fitting, key=lambda n: (tentative[n], n))
        tentative[chosen] -= gpus_per_pod
        assigned.append(chosen)
    return assigned


def schedule_k8s_gang_jobs(
    nodes: list[dict],
    jobs: list[dict],
) -> dict:
    free_map: dict[str, int] = {str(n["name"]): int(n["free_gpus"]) for n in nodes}
    total_initial_gpus = sum(free_map.values())

    rail_groups: dict[str, list[str]] = {}
    for n in nodes:
        rg = str(n["rail_group"])
        rail_groups.setdefault(rg, []).append(str(n["name"]))
    all_node_names = [str(n["name"]) for n in nodes]

    ordered_jobs = sorted(
        enumerate(jobs),
        key=lambda item: (-int(item[1]["priority"]), item[0]),
    )

    scheduled: dict[str, list[str]] = {}
    pending: list[str] = []
    allocated_gpus = 0

    for _, job in ordered_jobs:
        jid = str(job["job_id"])
        num_pods = int(job["num_pods"])
        gpp = int(job["gpus_per_pod"])

        # Step 1: Try placing entire gang inside a single rail_group (smallest sufficient rail group first)
        placed: list[str] | None = None
        rg_candidates = sorted(
            rail_groups.items(),
            key=lambda kv: (sum(free_map[n] for n in kv[1]), kv[0]),
        )
        for _, rg_nodes in rg_candidates:
            res = _try_pack_gang(rg_nodes, free_map, num_pods, gpp)
            if res is not None:
                placed = res
                break

        # Step 2: Fall back to cluster-wide atomic gang placement
        if placed is None:
            placed = _try_pack_gang(all_node_names, free_map, num_pods, gpp)

        if placed is not None:
            for node_name in placed:
                free_map[node_name] -= gpp
            scheduled[jid] = placed
            allocated_gpus += num_pods * gpp
        else:
            pending.append(jid)

    util = (allocated_gpus / float(total_initial_gpus)) if total_initial_gpus > 0 else 0.0
    return {
        "scheduled": scheduled,
        "pending": pending,
        "remaining_gpus": free_map,
        "allocated_gpu_util": util,
    }
```

</details>
