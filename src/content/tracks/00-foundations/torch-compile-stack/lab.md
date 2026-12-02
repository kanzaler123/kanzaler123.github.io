---
noteTitle: 动手实验代码
order: 1
---

# torch.compile 编译栈 · 动手实验代码

## Lab Kata · torch.compile 图捕获、Graph Break 与算子融合 HBM 账本 (`torch-compile-stack`)

- **硬件适配**：
  - Tier 0 (纯 CPU，Windows/Linux/macOS 零 C++/Triton 编译链依赖)：使用真实 `torch._dynamo.explain`、`torch.fx.symbolic_trace` 以及确定性编译器分析器，完整验证 Graph Break 诊断、FX 算子抓取、融合 HBM 流量账本、0/1 特化重编译检测与 AOTAutograd Min-Cut 重计算规划。
- **文件清单**：
  - `exercise.py`：红→绿 TDD Kata 骨架（含 5 个 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 验证）
  - `test_correctness.py`：5 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `bugs.py`：生产故障注入演练（隐形 `.item()` Graph Break 碎图 + 未标记动态维度触发重编译风暴）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node torch-compile-stack

## 2. 编辑 ./labs/exercise.py，补全 5 个函数
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node torch-compile-stack

## 4. 演练 Graph Break 与动态 Shape 重编译风暴
python scripts/run-labs.py --node torch-compile-stack --mode bugs
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：使用 `torch._dynamo.explain` 与 `torch.fx.symbolic_trace` 提取图元数据</summary>

1. 每次调用 `torch._dynamo.explain(fn)(*args)` 前先调用 `torch._dynamo.reset()` 避免跨测试缓存干扰；返回的 `ExplainOutput` 对象直接暴露 `.graph_count`、`.graph_break_count`、`.op_count` 与 `.break_reasons`（每条取 `r.reason`）。
2. `torch.fx.symbolic_trace(module)` 返回 `GraphModule`，遍历 `gm.graph.nodes` 并跳过 `node.op in ("placeholder", "output")`，用 `len(node.all_input_nodes)` 统计算子前驱依赖数。

</details>

<details>
<summary>提示 2：按 `fusible` 切分融合块并精确计算 HBM 张量搬运次数</summary>

- **Eager 模式**：第 `i` 个算子读入 `(initial_inputs if i == 0 else 1) + extra_reads` 份张量，写出 `1` 份张量。
- **Fused 模式**：将 `chain_ops` 按连续 `fusible=True` 分组；每个 `fusible=False` 的算子单独成组（充当融合屏障，如 `MatMul`）。对于每个融合组（起始索引 `start`），全组只在入口读一次前驱（`initial_inputs` 若 `start == 0` 否则 `1`），加上组内所有算子的 `extra_reads` 之和，并在出口写一次最终输出（`+1`）。

</details>

<details>
<summary>提示 3：TorchDynamo 0/1 形状特化法则与 Min-Cut 贪心重计算</summary>

1. `detect_recompilation_thrash` 中构造 Guard 签名：若维度索引 `idx` 在 `dynamic_dims` 内且 `dim >= 2`，将该维抽象为 `"SymInt"`；若 `dim in (0, 1)` 或不在 `dynamic_dims` 内，保留原整数 `dim`。维护已见签名集合 `seen`，未见则记一次重编译并记录步号，已见则计入 `cache_hits`。
2. `plan_min_cut_rematerialization` 中，先把全部算子放入保留集并求和 `saved_bytes`。若超预算，仅从 `is_cheap_pointwise=True` 的算子中按单位字节重算代价 `recompute_cost / max(1, activation_bytes)` 从小到大依次移入重算集，直到 `saved_bytes <= memory_budget_bytes`。

</details>

## `exercise.py`

```python
"""Kata Exercise: torch.compile Stack Diagnostics & Fusion Analyzer (`torch-compile-stack`).

Run tests:
    python scripts/run-labs.py --node torch-compile-stack
"""

from __future__ import annotations

from typing import Any, Callable
import torch
import torch.nn as nn


def inspect_dynamo_graph_breaks(fn: Callable[..., Any], *args: Any) -> dict[str, Any]:
    """Run `torch._dynamo.explain` on `fn(*args)` and return graph-break diagnostics.

    Must reset dynamo cache before explaining (`torch._dynamo.reset()`).

    Returns:
        {
            "graph_count": int,
            "graph_break_count": int,
            "op_count": int,
            "break_reasons": list[str],   # extracted `r.reason` strings
            "is_fullgraph": bool,         # True iff graph_break_count == 0 and graph_count == 1
        }
    """
    # TODO(Kata): Reset dynamo, call torch._dynamo.explain(fn)(*args), and extract fields.
    raise NotImplementedError("TODO(Kata): implement inspect_dynamo_graph_breaks")


def capture_fx_op_sequence(module: nn.Module) -> list[dict[str, Any]]:
    """Symbolically trace `module` with `torch.fx.symbolic_trace` and list execution nodes.

    Skip `placeholder` and `output` nodes. Each returned dict must contain:
        {
            "name": str,
            "op": str,
            "target": str,          # str(node.target)
            "num_inputs": int,      # len(node.all_input_nodes)
        }
    """
    # TODO(Kata): Trace module with torch.fx.symbolic_trace and collect non-IO nodes.
    raise NotImplementedError("TODO(Kata): implement capture_fx_op_sequence")


def estimate_hbm_traffic(
    chain_ops: list[dict[str, Any]],
    num_elements: int,
    dtype_bytes: int = 2,
    initial_inputs: int = 1,
) -> dict[str, Any]:
    """Quantify Eager vs Inductor-fused HBM traffic for a sequential operator chain.

    Each op in `chain_ops` is a dict:
        {
            "name": str,
            "extra_reads": int,   # external tensors loaded from HBM (e.g. bias/residual), default 0
            "fusible": bool,      # True for pointwise/fusible ops, False for barriers like matmul
        }

    Model:
        - Each tensor transfer moves `tensor_bytes = num_elements * dtype_bytes` bytes.
        - Eager mode: op `i` reads `(initial_inputs if i == 0 else 1) + extra_reads` tensors
          and writes 1 output tensor to HBM.
        - Fused mode: maximal contiguous runs of `fusible=True` ops merge into 1 kernel;
          each `fusible=False` op forms its own standalone kernel (fusion barrier).
          A fused kernel starting at index `start` reads `(initial_inputs if start == 0 else 1)`
          plus the sum of `extra_reads` of all ops in that kernel, and writes 1 final output.

    Raises:
        ValueError: if `chain_ops` is empty or `num_elements <= 0` or `dtype_bytes <= 0`.

    Returns:
        {
            "eager_bytes": int,
            "fused_bytes": int,
            "saved_bytes": int,
            "traffic_reduction_ratio": float,   # eager_bytes / fused_bytes
            "fused_kernel_count": int,
        }
    """
    # TODO(Kata): Partition contiguous fusible runs and compute eager vs fused HBM bytes.
    raise NotImplementedError("TODO(Kata): implement estimate_hbm_traffic")


def detect_recompilation_thrash(
    shape_trace: list[tuple[int, ...]],
    dynamic_dims: set[int] | None = None,
) -> dict[str, Any]:
    """Simulate TorchDynamo shape guards (including PyTorch's 0/1 specialization rule).

    Guard key construction for each input shape tuple:
        - For each dimension `(idx, dim)`:
          - If `dynamic_dims` contains `idx` AND `dim >= 2`: normalize to `"SymInt"`.
          - Otherwise (static dim OR `dim in (0, 1)`): keep exact integer `dim`.
        - First time a guard key is seen -> cache miss (compile_count += 1, record step index).
        - Subsequent occurrences -> cache hit (cache_hits += 1).

    Returns:
        {
            "compile_count": int,
            "cache_hits": int,
            "unique_guard_keys": int,
            "recompiled_steps": list[int],
        }
    """
    # TODO(Kata): Build guard keys respecting 0/1 specialization and track cache hits/misses.
    raise NotImplementedError("TODO(Kata): implement detect_recompilation_thrash")


def plan_min_cut_rematerialization(
    ops: list[dict[str, Any]],
    memory_budget_bytes: int,
) -> dict[str, Any]:
    """Plan AOTAutograd-style min-cut activation saving vs cheap pointwise recomputation.

    Each op in `ops` is a dict:
        {
            "name": str,
            "activation_bytes": int,
            "recompute_cost": float,
            "is_cheap_pointwise": bool,
        }

    Policy:
        - Start by saving all activations (`saved_bytes = sum(activation_bytes)`).
        - Non-pointwise ops (`is_cheap_pointwise=False`) MUST always remain saved.
        - While `saved_bytes > memory_budget_bytes`, greedily move cheap pointwise ops
          to recomputation in ascending order of `recompute_cost / max(1, activation_bytes)`
          (tie-break by `name` ascending) until within budget or no cheap ops remain.

    Returns:
        {
            "saved_ops": list[str],         # preserving original order in `ops`
            "recomputed_ops": list[str],    # in order chosen for recomputation
            "saved_bytes": int,
            "recompute_cost_total": float,
            "within_budget": bool,
        }
    """
    # TODO(Kata): Greedily rematerialize cheapest pointwise ops per saved byte until <= budget.
    raise NotImplementedError("TODO(Kata): implement plan_min_cut_rematerialization")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

import torch
import torch.nn as nn

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
inspect_dynamo_graph_breaks = mod.inspect_dynamo_graph_breaks
capture_fx_op_sequence = mod.capture_fx_op_sequence
estimate_hbm_traffic = mod.estimate_hbm_traffic
detect_recompilation_thrash = mod.detect_recompilation_thrash
plan_min_cut_rematerialization = mod.plan_min_cut_rematerialization


class TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.fc(x) + 1.0)


class TestTorchCompileStack(unittest.TestCase):
    def test_dynamo_explain_detects_clean_vs_graph_break(self):
        def clean_fn(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.relu(x * 2.0 + b)

        def broken_fn(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            y = x * 2.0 + b
            if y.sum().item() > 0.0:
                return torch.relu(y)
            return y + 1.0

        x = torch.ones(2, 4)
        b = torch.ones(4)

        clean_res = inspect_dynamo_graph_breaks(clean_fn, x, b)
        self.assertTrue(clean_res["is_fullgraph"])
        self.assertEqual(clean_res["graph_count"], 1)
        self.assertEqual(clean_res["graph_break_count"], 0)
        self.assertEqual(clean_res["break_reasons"], [])
        self.assertGreaterEqual(clean_res["op_count"], 3)

        broken_res = inspect_dynamo_graph_breaks(broken_fn, x, b)
        self.assertFalse(broken_res["is_fullgraph"])
        self.assertGreaterEqual(broken_res["graph_break_count"], 1)
        self.assertGreaterEqual(broken_res["graph_count"], 2)
        self.assertTrue(any("item" in r.lower() for r in broken_res["break_reasons"]))

    def test_capture_fx_op_sequence(self):
        nodes = capture_fx_op_sequence(TinyBlock())
        self.assertEqual(len(nodes), 3)  # fc, add, relu
        self.assertEqual(nodes[0]["op"], "call_module")
        self.assertEqual(nodes[0]["target"], "fc")
        self.assertEqual(nodes[0]["num_inputs"], 1)
        self.assertEqual(nodes[1]["op"], "call_function")
        self.assertEqual(nodes[2]["op"], "call_function")

    def test_hbm_traffic_fusion_and_matmul_barrier(self):
        # 4 fusible pointwise ops: eager = 1 + 2*3 + 1 + (1+1+0+1) = 11 transfers
        # fused = 1 + 1 + 3 = 5 transfers -> ratio = 2.2
        pure_chain = [
            {"name": "add_bias", "extra_reads": 1, "fusible": True},
            {"name": "mul_scale", "extra_reads": 1, "fusible": True},
            {"name": "gelu", "extra_reads": 0, "fusible": True},
            {"name": "add_res", "extra_reads": 1, "fusible": True},
        ]
        res = estimate_hbm_traffic(pure_chain, num_elements=1024, dtype_bytes=2)
        self.assertEqual(res["fused_kernel_count"], 1)
        self.assertEqual(res["eager_bytes"], 11 * 2048)
        self.assertEqual(res["fused_bytes"], 5 * 2048)
        self.assertEqual(res["saved_bytes"], 6 * 2048)
        self.assertAlmostEqual(res["traffic_reduction_ratio"], 11 / 5, places=6)

        # Insert non-fusible matmul barrier in the middle -> 3 fused kernels
        with_barrier = [
            {"name": "pre_norm", "extra_reads": 1, "fusible": True},
            {"name": "pre_scale", "extra_reads": 0, "fusible": True},
            {"name": "gemm", "extra_reads": 1, "fusible": False},
            {"name": "post_bias", "extra_reads": 1, "fusible": True},
            {"name": "post_relu", "extra_reads": 0, "fusible": True},
        ]
        res_b = estimate_hbm_traffic(with_barrier, num_elements=512, dtype_bytes=2)
        self.assertEqual(res_b["fused_kernel_count"], 3)
        self.assertLess(res_b["fused_bytes"], res_b["eager_bytes"])

        with self.assertRaises(ValueError):
            estimate_hbm_traffic([], 1024, 2)

    def test_recompilation_thrash_and_zero_one_specialization(self):
        trace = [(1, 128), (4, 128), (4, 130), (8, 256), (1, 512), (16, 1024)]
        static_res = detect_recompilation_thrash(trace, dynamic_dims=None)
        self.assertEqual(static_res["compile_count"], 6)
        self.assertEqual(static_res["cache_hits"], 0)

        # Mark batch (0) and seq (1) dynamic:
        # (1, 128) -> (1, "SymInt") [compile step 0]
        # (4, 128) -> ("SymInt", "SymInt") [compile step 1]
        # (4, 130), (8, 256), (16, 1024) -> hit ("SymInt", "SymInt")
        # (1, 512) -> hit (1, "SymInt")
        dyn_res = detect_recompilation_thrash(trace, dynamic_dims={0, 1})
        self.assertEqual(dyn_res["compile_count"], 2)
        self.assertEqual(dyn_res["cache_hits"], 4)
        self.assertEqual(dyn_res["recompiled_steps"], [0, 1])

    def test_min_cut_rematerialization_prefers_cheap_pointwise(self):
        ops = [
            {"name": "gemm_qkv", "activation_bytes": 1000, "recompute_cost": 50.0, "is_cheap_pointwise": False},
            {"name": "gelu_act", "activation_bytes": 800, "recompute_cost": 1.6, "is_cheap_pointwise": True},
            {"name": "dropout_mask", "activation_bytes": 400, "recompute_cost": 0.4, "is_cheap_pointwise": True},
            {"name": "silu_gate", "activation_bytes": 600, "recompute_cost": 3.0, "is_cheap_pointwise": True},
        ]
        # Total = 2800. Budget = 1700 -> need to shed >= 1100 bytes.
        # Cost/byte: dropout_mask = 0.001, gelu_act = 0.002, silu_gate = 0.005.
        plan = plan_min_cut_rematerialization(ops, memory_budget_bytes=1700)
        self.assertTrue(plan["within_budget"])
        self.assertEqual(plan["recomputed_ops"], ["dropout_mask", "gelu_act"])
        self.assertEqual(plan["saved_ops"], ["gemm_qkv", "silu_gate"])
        self.assertEqual(plan["saved_bytes"], 1600)
        self.assertAlmostEqual(plan["recompute_cost_total"], 2.0, places=5)

        # Even if budget < gemm_qkv, non-pointwise gemm_qkv must never be recomputed
        tight = plan_min_cut_rematerialization(ops, memory_budget_bytes=500)
        self.assertFalse(tight["within_budget"])
        self.assertIn("gemm_qkv", tight["saved_ops"])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `torch-compile-stack`.

Demonstrates two real production `torch.compile` failure modes:
  1. Silent Graph Break via `.item()` data-dependent branching (fragments graph & destroys fusion).
  2. Static-shape recompilation thrash on variable-length LLM sequences vs symbolic `SymInt` + 0/1 rule.

Run directly:
    python scripts/run-labs.py --node torch-compile-stack --mode bugs
"""

from __future__ import annotations

import torch
from solution import detect_recompilation_thrash, inspect_dynamo_graph_breaks


def drill_silent_graph_break() -> None:
    print("=== [Bug 1] Silent Graph Break via `.item()` vs Branchless `torch.where` ===")

    def buggy_norm_gate(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        h = x * scale + 0.1
        # BUG: forces D2H sync & breaks TorchDynamo graph right in the middle of a fusible chain!
        if h.mean().item() > 0.0:
            return torch.nn.functional.gelu(h)
        return torch.relu(h)

    def fixed_norm_gate(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        h = x * scale + 0.1
        # FIX: keep predicate inside the FX graph using torch.where
        return torch.where(h.mean() > 0.0, torch.nn.functional.gelu(h), torch.relu(h))

    x = torch.randn(4, 16)
    s = torch.ones(16)
    bad = inspect_dynamo_graph_breaks(buggy_norm_gate, x, s)
    good = inspect_dynamo_graph_breaks(fixed_norm_gate, x, s)

    print(
        f"  BUGGY `.item()` branch : graphs={bad['graph_count']}, "
        f"breaks={bad['graph_break_count']} ({bad['break_reasons'][0].splitlines()[0]})"
    )
    print(
        f"  FIXED `torch.where`    : graphs={good['graph_count']}, "
        f"breaks={good['graph_break_count']}, fullgraph={good['is_fullgraph']}\n"
    )
    assert bad["graph_break_count"] >= 1 and good["is_fullgraph"]


def drill_recompilation_thrash() -> None:
    print("=== [Bug 2] Variable-Length Sequence Recompilation Thrash & 0/1 Specialization ===")
    # Typical online LLM decode/prefill trace with varying batch and seq_len
    trace = [
        (1, 128),
        (1, 131),
        (1, 145),
        (4, 128),
        (4, 192),
        (8, 256),
        (8, 512),
        (16, 768),
        (16, 1024),
        (1, 2048),
    ]
    static_stats = detect_recompilation_thrash(trace, dynamic_dims=None)
    dynamic_stats = detect_recompilation_thrash(trace, dynamic_dims={0, 1})

    print(
        f"  BUGGY static shapes (dynamic=False) : {static_stats['compile_count']} compiles / "
        f"{static_stats['cache_hits']} cache hits -> hits recompile_limit=8 & falls back to Eager!"
    )
    print(
        f"  FIXED dynamic SymInt (dims={{0, 1}}) : {dynamic_stats['compile_count']} compiles / "
        f"{dynamic_stats['cache_hits']} cache hits (only 2: batch=1 specialized + batch>=2 SymInt)\n"
    )
    assert static_stats["compile_count"] == len(trace)
    assert dynamic_stats["compile_count"] == 2 and dynamic_stats["cache_hits"] == len(trace) - 2


if __name__ == "__main__":
    drill_silent_graph_break()
    drill_recompilation_thrash()
    print("All torch-compile-stack fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: torch.compile Stack Diagnostics & Fusion Analyzer (`torch-compile-stack`)."""

from __future__ import annotations

from typing import Any, Callable
import torch
import torch.nn as nn


def inspect_dynamo_graph_breaks(fn: Callable[..., Any], *args: Any) -> dict[str, Any]:
    torch._dynamo.reset()
    exp = torch._dynamo.explain(fn)(*args)
    reasons = [getattr(r, "reason", str(r)) for r in exp.break_reasons]
    return {
        "graph_count": int(exp.graph_count),
        "graph_break_count": int(exp.graph_break_count),
        "op_count": int(exp.op_count),
        "break_reasons": reasons,
        "is_fullgraph": int(exp.graph_break_count) == 0 and int(exp.graph_count) == 1,
    }


def capture_fx_op_sequence(module: nn.Module) -> list[dict[str, Any]]:
    gm = torch.fx.symbolic_trace(module)
    nodes: list[dict[str, Any]] = []
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        nodes.append(
            {
                "name": str(node.name),
                "op": str(node.op),
                "target": str(node.target),
                "num_inputs": len(node.all_input_nodes),
            }
        )
    return nodes


def estimate_hbm_traffic(
    chain_ops: list[dict[str, Any]],
    num_elements: int,
    dtype_bytes: int = 2,
    initial_inputs: int = 1,
) -> dict[str, Any]:
    if not chain_ops or num_elements <= 0 or dtype_bytes <= 0:
        raise ValueError("chain_ops must be non-empty and num_elements/dtype_bytes must be > 0")

    tensor_bytes = num_elements * dtype_bytes

    eager_transfers = 0
    for idx, op in enumerate(chain_ops):
        in_reads = initial_inputs if idx == 0 else 1
        extra = int(op.get("extra_reads", 0))
        eager_transfers += in_reads + extra + 1

    # Partition into maximal contiguous fusible groups; non-fusible ops are standalone barriers
    groups: list[tuple[int, list[dict[str, Any]]]] = []
    idx = 0
    while idx < len(chain_ops):
        if not bool(chain_ops[idx].get("fusible", True)):
            groups.append((idx, [chain_ops[idx]]))
            idx += 1
        else:
            start = idx
            run: list[dict[str, Any]] = []
            while idx < len(chain_ops) and bool(chain_ops[idx].get("fusible", True)):
                run.append(chain_ops[idx])
                idx += 1
            groups.append((start, run))

    fused_transfers = 0
    for start, run in groups:
        in_reads = initial_inputs if start == 0 else 1
        extra_sum = sum(int(op.get("extra_reads", 0)) for op in run)
        fused_transfers += in_reads + extra_sum + 1

    eager_bytes = eager_transfers * tensor_bytes
    fused_bytes = fused_transfers * tensor_bytes
    return {
        "eager_bytes": eager_bytes,
        "fused_bytes": fused_bytes,
        "saved_bytes": eager_bytes - fused_bytes,
        "traffic_reduction_ratio": eager_bytes / fused_bytes,
        "fused_kernel_count": len(groups),
    }


def detect_recompilation_thrash(
    shape_trace: list[tuple[int, ...]],
    dynamic_dims: set[int] | None = None,
) -> dict[str, Any]:
    dyn = dynamic_dims or set()
    seen: set[tuple[Any, ...]] = set()
    recompiled_steps: list[int] = []
    cache_hits = 0

    for step, shape in enumerate(shape_trace):
        guard_key = tuple(
            "SymInt" if (dim_idx in dyn and dim >= 2) else dim
            for dim_idx, dim in enumerate(shape)
        )
        if guard_key in seen:
            cache_hits += 1
        else:
            seen.add(guard_key)
            recompiled_steps.append(step)

    return {
        "compile_count": len(recompiled_steps),
        "cache_hits": cache_hits,
        "unique_guard_keys": len(seen),
        "recompiled_steps": recompiled_steps,
    }


def plan_min_cut_rematerialization(
    ops: list[dict[str, Any]],
    memory_budget_bytes: int,
) -> dict[str, Any]:
    saved_bytes = sum(int(op["activation_bytes"]) for op in ops)
    cheap_candidates = [op for op in ops if bool(op.get("is_cheap_pointwise", False))]
    cheap_candidates.sort(
        key=lambda op: (float(op["recompute_cost"]) / max(1, int(op["activation_bytes"])), str(op["name"]))
    )

    recomputed_names: list[str] = []
    recomputed_set: set[str] = set()
    recompute_cost_total = 0.0

    for op in cheap_candidates:
        if saved_bytes <= memory_budget_bytes:
            break
        name = str(op["name"])
        saved_bytes -= int(op["activation_bytes"])
        recompute_cost_total += float(op["recompute_cost"])
        recomputed_names.append(name)
        recomputed_set.add(name)

    saved_ops = [str(op["name"]) for op in ops if str(op["name"]) not in recomputed_set]
    return {
        "saved_ops": saved_ops,
        "recomputed_ops": recomputed_names,
        "saved_bytes": saved_bytes,
        "recompute_cost_total": round(recompute_cost_total, 6),
        "within_budget": saved_bytes <= memory_budget_bytes,
    }
```

</details>
