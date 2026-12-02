---
noteTitle: 动手实验代码
order: 1
---

# PyTorch 底层与异步执行 · 动手实验代码

## Lab Kata · PyTorch Stride、精度单位与异步 CUDA 计时 (`pytorch-internals`)

- **硬件适配**：
  - Tier 0 (CPU)：运行 `run-labs.py` 完整验证 Stride 零拷贝、BF16/INT4 GiB 单位、Transformer FLOPs 拐点、张量字节地址公式与显式拷贝检测。
  - Tier 1 (单卡 NVIDIA GPU)：运行 `python benchmark.py` 与 `--mode bugs` 亲眼对比无同步 `perf_counter` 与真实 `CUDA Event` 计时偏差。
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（含 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：5 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `benchmark.py`：同步/异步计时微基准（同样支持 `LAB_TARGET` 环境变量）
  - `bugs.py`：真实故障注入演练（无同步异步假计时 + 非连续 `view()` 崩坏与 `expand()` 零步长写污染）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node pytorch-internals

## 2. 编辑 ./labs/exercise.py，补全 5 个函数
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node pytorch-internals

## 4. 演练异步假计时与非连续/零步长陷阱
python scripts/run-labs.py --node pytorch-internals --mode bugs

## 5. 运行性能微基准（可选指定 LAB_TARGET=exercise）
python 00-foundations/pytorch-internals/labs/benchmark.py
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：为什么 `transpose` 共享 Storage，而 `contiguous` 会换地址？</summary>

`base.transpose(0, 1)` 只交换了 `TensorImpl` 中的 `shape` 与 `stride`（从 `(16, 1)` 变为 `(1, 16)`），因此 `base.data_ptr() == transposed.data_ptr()` 且 `is_contiguous()` 变为 `False`；调用 `.contiguous()` 后会分配一块全新的行主序 `UntypedStorage`，`data_ptr()` 随之变化。

</details>

<details>
<summary>提示 2：精确还原任意视图元素的真实物理字节地址</summary>

PyTorch 视图的物理字节地址严格遵循：
```python
linear_elem_offset = storage_offset + sum(i * s for i, s in zip(indices, strides))
return base_ptr + linear_elem_offset * element_size
```
注意：`base_ptr` 是底层 `untyped_storage().data_ptr()`，而非视图自带偏移后的 `tensor.data_ptr()`。

</details>

<details>
<summary>提示 3：用 `view(-1)` 显式捕获隐式拷贝</summary>

在 `safe_flatten_view_or_copy(x)` 中，优先尝试 `return x.view(-1), False`；当 `x` 非连续导致 `view(-1)` 抛出 `RuntimeError` 时，在 `except RuntimeError:` 中返回 `x.contiguous().view(-1), True`。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: PyTorch Stride Zero-Copy Views, Precision Units & FLOPs.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node pytorch-internals
Compare with reference solution:
    python scripts/run-labs.py --node pytorch-internals --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node pytorch-internals --mode bugs
"""

from __future__ import annotations

import torch

DTYPE_BYTES = {
    "fp32": 4.0,
    "tf32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


def inspect_zero_copy_transpose(rows: int = 8, cols: int = 16) -> dict:
    """Create a `(rows, cols)` float32 tensor, transpose it, and return storage/stride facts.

    Expected keys in returned dict:
      - `"base_stride"`: tuple[int, int]
      - `"transposed_stride"`: tuple[int, int]
      - `"transposed_is_contiguous"`: bool
      - `"transpose_shares_storage"`: bool (compare `data_ptr()`)
      - `"contiguous_allocates_new_buffer"`: bool (compare `base.data_ptr() != transposed.contiguous().data_ptr()`)
    """
    # TODO(Kata): Construct base, transposed, and contiguous_copy tensors and report their metadata.
    raise NotImplementedError("TODO(Kata): implement inspect_zero_copy_transpose()")


def tensor_bytes_gib(num_elements: int, dtype_name: str) -> float:
    """Convert element count + precision into exact GiB (`1024**3` bytes).

    Raise `ValueError` if `dtype_name.lower()` is not in `DTYPE_BYTES`.
    """
    # TODO(Kata): Look up bytes per element in DTYPE_BYTES and divide by 1024**3.
    raise NotImplementedError("TODO(Kata): implement tensor_bytes_gib()")


def transformer_layer_forward_flops(batch: int, seq_len: int, hidden_dim: int) -> dict[str, int]:
    """First-order FLOPs breakdown for one standard Transformer block forward pass.

    Formulas:
      - `linear_flops = 24 * batch * seq_len * hidden_dim**2`
      - `attn_flops   = 4 * batch * seq_len**2 * hidden_dim`
      - `total_flops  = linear_flops + attn_flops`
    """
    # TODO(Kata): Return dict with keys 'linear_flops', 'attn_flops', 'total_flops'.
    raise NotImplementedError("TODO(Kata): implement transformer_layer_forward_flops()")


def compute_element_byte_address(
    base_ptr: int,
    indices: tuple[int, ...],
    strides: tuple[int, ...],
    storage_offset: int,
    element_size: int,
) -> int:
    """Compute exact byte address of a tensor element from Storage + TensorImpl metadata.

    Formula:
        addr = base_ptr + (storage_offset + sum(i_k * stride_k)) * element_size
    Raise `ValueError` if `len(indices) != len(strides)`.
    """
    # TODO(Kata): Implement the TensorImpl strided byte address formula.
    raise NotImplementedError("TODO(Kata): implement compute_element_byte_address()")


def safe_flatten_view_or_copy(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Flatten `x` to 1D while explicitly reporting whether a memory copy occurred.

    Hint: Try `x.view(-1)` first (returns `(flat, False)` if zero-copy succeeds);
    on `RuntimeError`, fall back to `x.contiguous().view(-1)` and return `(flat, True)`.
    """
    # TODO(Kata): Distinguish zero-copy view(-1) from implicit contiguous copy.
    raise NotImplementedError("TODO(Kata): implement safe_flatten_view_or_copy()")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

import torch

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
inspect_zero_copy_transpose = mod.inspect_zero_copy_transpose
tensor_bytes_gib = mod.tensor_bytes_gib
transformer_layer_forward_flops = mod.transformer_layer_forward_flops
compute_element_byte_address = mod.compute_element_byte_address
safe_flatten_view_or_copy = mod.safe_flatten_view_or_copy


class TestPyTorchInternals(unittest.TestCase):
    def test_stride_zero_copy_and_contiguous_copy(self):
        info = inspect_zero_copy_transpose(8, 16)
        self.assertEqual(info["base_stride"], (16, 1))
        self.assertEqual(info["transposed_stride"], (1, 16))
        self.assertFalse(info["transposed_is_contiguous"])
        self.assertTrue(info["transpose_shares_storage"])
        self.assertTrue(info["contiguous_allocates_new_buffer"])

    def test_precision_bytes_and_gib_units(self):
        # 8B params in BF16 = 16 * 10^9 bytes ~= 14.901 GiB
        gib_bf16 = tensor_bytes_gib(8_000_000_000, "bf16")
        self.assertAlmostEqual(gib_bf16, 16_000_000_000 / (1024**3), places=5)
        gib_int4 = tensor_bytes_gib(8_000_000_000, "INT4")
        self.assertAlmostEqual(gib_int4 * 4, gib_bf16, places=6)
        with self.assertRaises(ValueError):
            tensor_bytes_gib(1024, "fp64_unknown")

    def test_transformer_attention_crossover(self):
        # Crossover where 4*S^2*d == 24*S*d^2 => S == 6*d
        d = 4096
        short = transformer_layer_forward_flops(1, 2048, d)
        self.assertGreater(short["linear_flops"], short["attn_flops"])
        self.assertEqual(short["total_flops"], short["linear_flops"] + short["attn_flops"])
        crossover = transformer_layer_forward_flops(1, 6 * d, d)
        self.assertEqual(crossover["linear_flops"], crossover["attn_flops"])

    def test_element_byte_address_matches_real_pytorch_view(self):
        base = torch.arange(120, dtype=torch.float32).reshape(10, 12)
        view = base[2:8, 3:11].transpose(0, 1)  # shape (8, 6), non-zero storage_offset & swapped strides
        base_storage_ptr = view.untyped_storage().data_ptr()

        for i, j in [(0, 0), (3, 4), (7, 5)]:
            expected_ptr = view[i, j].data_ptr()
            computed_ptr = compute_element_byte_address(
                base_ptr=base_storage_ptr,
                indices=(i, j),
                strides=tuple(view.stride()),
                storage_offset=view.storage_offset(),
                element_size=view.element_size(),
            )
            self.assertEqual(computed_ptr, expected_ptr)

        with self.assertRaises(ValueError):
            compute_element_byte_address(base_storage_ptr, (0,), (1, 12), 0, 4)

    def test_safe_flatten_view_or_copy_detects_implicit_copy(self):
        x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        flat_contig, copied_contig = safe_flatten_view_or_copy(x)
        self.assertFalse(copied_contig)
        self.assertEqual(flat_contig.data_ptr(), x.data_ptr())
        self.assertTrue(torch.equal(flat_contig, x.reshape(-1)))

        x_t = x.transpose(0, 1)
        flat_t, copied_t = safe_flatten_view_or_copy(x_t)
        self.assertTrue(copied_t)
        self.assertNotEqual(flat_t.data_ptr(), x_t.data_ptr())
        self.assertTrue(torch.equal(flat_t, x_t.reshape(-1)))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `pytorch-internals`.

Demonstrates two classic PyTorch/CUDA traps:
  1. Un-synchronized CUDA timing (`time.perf_counter()` measures CPU kernel enqueue, not GPU execution).
     Runs on real NVIDIA GPU when available, or deterministic async-stream simulation on CPU.
  2. Non-contiguous `.transpose().view(-1)` RuntimeError + `expand()` zero-stride in-place aliasing bug.

Run directly:
    python scripts/run-labs.py --node pytorch-internals --mode bugs
"""

from __future__ import annotations

import threading
import time
import torch


def drill_unsynchronized_cuda_timing() -> None:
    print("=== [Bug 1] Un-synchronized CUDA timing (`perf_counter` vs `cuda.Event + synchronize`) ===")
    if torch.cuda.is_available():
        n = 2048
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        # Warmup GPU clock & cuBLAS handles
        for _ in range(3):
            _ = a @ b
        torch.cuda.synchronize()

        # BUG: measuring async CUDA stream enqueue without synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = a @ b
        naive_ms = (time.perf_counter() - t0) * 1000 / 5
        torch.cuda.synchronize()

        # FIX: record hardware events in CUDA stream + synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(5):
            _ = a @ b
        e.record()
        torch.cuda.synchronize()
        real_ms = s.elapsed_time(e) / 5
        tflops = (2.0 * n * n * n) / (real_ms * 1e-3) / 1e12
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  BUGGY naive perf_counter : {naive_ms:8.4f} ms/iter  <- CPU enqueue only (fake speedup!)")
        print(f"  FIXED CUDA Event + sync  : {real_ms:8.4f} ms/iter  | {tflops:.2f} TFLOPS\n")
        assert real_ms > 0.0
    else:
        # CPU-only fallback: simulate async GPU worker thread to illustrate exact enqueue vs execution gap
        done = threading.Event()

        def fake_gpu_kernel():
            time.sleep(0.03)
            done.set()

        t0 = time.perf_counter()
        worker = threading.Thread(target=fake_gpu_kernel)
        worker.start()
        naive_ms = (time.perf_counter() - t0) * 1000  # CPU enqueue only!
        done.wait()
        worker.join()
        real_ms = (time.perf_counter() - t0) * 1000
        print(f"  [CPU Async-Stream Simulation] BUGGY enqueue={naive_ms:.3f} ms vs FIXED sync={real_ms:.3f} ms\n")
        assert real_ms > naive_ms * 5


def drill_noncontiguous_view_and_zero_stride_aliasing() -> None:
    print("=== [Bug 2] Non-contiguous `.transpose().view(-1)` crash & `expand()` zero-stride aliasing ===")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    x_t = x.transpose(0, 1)  # stride=(1, 4), non-contiguous

    caught_runtime_error = False
    try:
        _ = x_t.view(-1)  # BUG: assumes transposed view is contiguous!
    except RuntimeError as exc:
        caught_runtime_error = True
        print(f"  BUGGY x.transpose(0,1).view(-1) raised RuntimeError: {str(exc).splitlines()[0]}")
    assert caught_runtime_error

    fixed_flat = x_t.contiguous().view(-1)
    print(f"  FIXED x.transpose(0,1).contiguous().view(-1): shape={tuple(fixed_flat.shape)}, new_ptr={fixed_flat.data_ptr() != x.data_ptr()}")

    # Bonus trap: expand() sets stride=0 -> multiple logical rows share ONE physical memory slot!
    row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    expanded = row.expand(3, 4)
    print(f"  TRAP  row.expand(3,4) stride={expanded.stride()} (stride[0]=0 -> zero extra bytes)")
    expanded[0, 0] = 999.0  # silently corrupts row 1 and row 2!
    print(f"  After expanded[0,0]=999 -> expanded[:,0] = {expanded[:, 0].tolist()} (ALL rows mutated!)")
    assert expanded[:, 0].tolist() == [999.0, 999.0, 999.0]

    safe_expanded = row.expand(3, 4).clone()
    safe_expanded[0, 0] = -1.0
    print(f"  FIXED row.expand(3,4).clone()[:,0]       = {safe_expanded[:, 0].tolist()} (isolated copy!)")
    assert safe_expanded[:, 0].tolist() == [-1.0, 999.0, 999.0]


if __name__ == "__main__":
    drill_unsynchronized_cuda_timing()
    drill_noncontiguous_view_and_zero_stride_aliasing()
    print("\nAll pytorch-internals fault-injection drills observed and verified.")
```

## `benchmark.py`

```python
"""Benchmark: Async CUDA launch timing vs synchronized CUDA Event timing (CPU fallback supported).

Respects `LAB_TARGET` (defaults to `solution`, or set `LAB_TARGET=exercise` to verify your Kata).
"""

from __future__ import annotations

import importlib
import os
import time
import torch


def main() -> None:
    target = os.environ.get("LAB_TARGET", "solution")
    mod = importlib.import_module(target)
    print(f"[Target module] {target}.py")
    print(f"[Zero-copy check] {mod.inspect_zero_copy_transpose(8, 16)}")
    flops_info = mod.transformer_layer_forward_flops(batch=1, seq_len=4096, hidden_dim=4096)
    print(f"[Transformer 1-layer FLOPs (B=1,S=4096,d=4096)] {flops_info['total_flops'] / 1e12:.3f} TFLOPs\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 2048 if device == "cuda" else 512
    dtype = torch.float16 if device == "cuda" else torch.float32
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)

    # Warmup
    for _ in range(5):
        _ = a @ b
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = a @ b
    naive_ms = (time.perf_counter() - t0) * 1000

    if device == "cuda":
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _ = a @ b
        end.record()
        torch.cuda.synchronize()
        real_ms = start.elapsed_time(end)
        tflops = (2.0 * n * n * n) / (real_ms * 1e-3) / 1e12
        print(
            f"[GPU {torch.cuda.get_device_name(0)}] naive perf_counter={naive_ms:.4f} ms "
            f"vs real CUDA Event={real_ms:.4f} ms ({tflops:.2f} TFLOPS)"
        )
    else:
        print(
            f"[CPU fallback] matmul {n}x{n} elapsed={naive_ms:.3f} ms "
            "(run on NVIDIA GPU to observe async CUDA launch bias)"
        )


if __name__ == "__main__":
    main()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: PyTorch Stride Zero-Copy Views, Precision Units & FLOPs."""

from __future__ import annotations

import torch

DTYPE_BYTES = {
    "fp32": 4.0,
    "tf32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


def inspect_zero_copy_transpose(rows: int = 8, cols: int = 16) -> dict:
    """Demonstrate that transpose shares underlying storage via Stride swap."""
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    transposed = base.transpose(0, 1)
    contiguous_copy = transposed.contiguous()
    return {
        "base_stride": tuple(base.stride()),
        "transposed_stride": tuple(transposed.stride()),
        "transposed_is_contiguous": transposed.is_contiguous(),
        "transpose_shares_storage": base.data_ptr() == transposed.data_ptr(),
        "contiguous_allocates_new_buffer": base.data_ptr() != contiguous_copy.data_ptr(),
    }


def tensor_bytes_gib(num_elements: int, dtype_name: str) -> float:
    """Convert element count + precision into exact GiB (1024^3 bytes)."""
    key = dtype_name.lower()
    if key not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return (num_elements * DTYPE_BYTES[key]) / (1024**3)


def transformer_layer_forward_flops(batch: int, seq_len: int, hidden_dim: int) -> dict[str, int]:
    """First-order FLOPs breakdown for one standard Transformer block forward pass.

    Linear projections (QKV + O = 4d^2, FFN = 8d^2) => ~24 * B * S * d^2 FLOPs.
    Self-attention (QK^T + PV) => 4 * B * S^2 * d FLOPs.
    """
    linear_flops = 24 * batch * seq_len * (hidden_dim**2)
    attn_flops = 4 * batch * (seq_len**2) * hidden_dim
    return {
        "linear_flops": linear_flops,
        "attn_flops": attn_flops,
        "total_flops": linear_flops + attn_flops,
    }


def compute_element_byte_address(
    base_ptr: int,
    indices: tuple[int, ...],
    strides: tuple[int, ...],
    storage_offset: int,
    element_size: int,
) -> int:
    """Exact byte address formula of PyTorch `TensorImpl` + `UntypedStorage`:

        addr = base_ptr + (storage_offset + sum(i_k * stride_k)) * element_size
    """
    if len(indices) != len(strides):
        raise ValueError("indices and strides must have identical rank")
    linear_elem_offset = storage_offset + sum(i * s for i, s in zip(indices, strides))
    return base_ptr + linear_elem_offset * element_size


def safe_flatten_view_or_copy(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Flatten `x` to 1D while explicitly reporting whether a memory copy occurred.

    Uses `view(-1)` first (zero-copy invariant); falls back to `.contiguous().view(-1)`
    only when strides are incompatible, returning `(flat_tensor, did_copy)`.
    """
    try:
        return x.view(-1), False
    except RuntimeError:
        return x.contiguous().view(-1), True
```

</details>
