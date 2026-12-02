---
noteTitle: 动手实验代码
order: 1
---

# CPU vs GPU 与进程线程 · 动手实验代码

## Lab · CPU vs GPU 与进程线程 Kata (`cpu-gpu-mental`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **红灯/绿灯验证**：`python scripts/run-labs.py --node cpu-gpu-mental`
- **参考答案自检**：`python scripts/run-labs.py --node cpu-gpu-mental --mode solution --no-record`
- **故障演练观察**：`python scripts/run-labs.py --node cpu-gpu-mental --mode bugs`

## Kata 动手步骤

1. 先运行 `python scripts/run-labs.py --node cpu-gpu-mental`，确认初始状态为 **`[TODO]` 红灯**。
2. 打开 `exercise.py`，依次实现 4 个硬件建模与并发隔离原语：
   - `recommend_device(...)`：综合计算量、PCIe 搬运量与 Kernel Launch 固定税，算出 `cpu_ms`、`gpu_ms`、`speedup` 与推荐设备（`"cpu"` 或 `"gpu"`）。
   - `ThreadSafeCounter`：基于 `threading.Lock` 的线程安全计数器，经受 10 线程高并发压测零丢数。
   - `parallel_map_io(fn, items, max_workers)`：基于 `ThreadPoolExecutor` 并发执行 IO 任务并严格保留输入顺序。
   - `run_isolated_python(code, timeout_s)`：用 `subprocess.run` 在独立子进程安全执行 Python 代码片段，捕获标准输出/错误/退出码，且超时后返回 `timed_out=True` 而不向外抛异常。
3. 运行测试，确认 5/5 单元测试全绿！

## 分级提示（卡壳时再展开）

<details>
<summary>提示 1：recommend_device 的单位换算千万别差 1000 倍！</summary>

- `cpu_gflops` 单位是 $10^9$ FLOPs/s，所以 `cpu_ms = (flops / (cpu_gflops * 1e9)) * 1000.0`。
- `pcie_gbps` 单位是 $10^9$ Bytes/s，所以 `pcie_ms = (transfer_bytes / (pcie_gbps * 1e9)) * 1000.0`。
- `kernel_launch_us` 单位是微秒（µs），换算毫秒需要除以 `1000.0`！
- `gpu_ms = (kernel_launch_us / 1000.0) + pcie_ms + (flops / (gpu_gflops * 1e9)) * 1000.0`。

</details>

<details>
<summary>提示 2：parallel_map_io 如何既并发提速又严格保序？</summary>

- `concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)` 内置的 `executor.map(fn, items)` 天然会**并发提交所有任务，并按原始输入顺序产出结果**！
- 只需在 `with ThreadPoolExecutor(max_workers=max_workers) as ex:` 内返回 `list(ex.map(fn, items))`（别忘了在进入前校验 `max_workers >= 1`）。

</details>

<details>
<summary>提示 3：run_isolated_python 超时时如何优雅拿到已捕获的输出？</summary>

- 使用 `subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)`。
- 在 `except subprocess.TimeoutExpired as exc:` 分支里，`exc.stdout` 和 `exc.stderr` 可能是 `None`、`str` 或 `bytes`（Windows 与 Linux 存在细微差异），写个小转换辅助把它统一转成 `str`，并返回 `{"returncode": -1, "stdout": ..., "stderr": ..., "timed_out": True}`。

</details>

## 故障演练 (`bugs.py`) 说明

运行 `python scripts/run-labs.py --node cpu-gpu-mental --mode bugs` 可亲眼看到两类高频底层事故：
1. **Bug 1（多线程无锁竞态丢更新）**：8 个线程并发执行非原子读-改-写，目标累加 `800` 次却惨丢大半更新；加上 `threading.Lock` 后精确等于 `800`。
2. **Bug 2（小矩阵盲目搬上 GPU 反而慢数十倍）**：从 `N=16` 扫描到 `N=2048`，直观展示 PCIe 搬运与 `20 µs` Kernel 启动开销如何淹没小规模 GPU 算力，以及拐点出现在哪里。

## `exercise.py`

```python
"""Stage 0A · cpu-gpu-mental 红灯驱动 Kata 练习模板。

运行测试（初始应全部红灯 [TODO]）：
    python scripts/run-labs.py --node cpu-gpu-mental
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def recommend_device(
    flops: float,
    transfer_bytes: int,
    cpu_gflops: float,
    gpu_gflops: float,
    pcie_gbps: float,
    kernel_launch_us: float = 20.0,
) -> dict[str, Any]:
    """估算 CPU vs GPU（含 PCIe 搬运与 Kernel Launch 开销）的执行耗时并给出分流建议。

    公式：
        cpu_ms = (flops / (cpu_gflops * 1e9)) * 1000.0
        gpu_ms = (kernel_launch_us / 1000.0)
               + (transfer_bytes / (pcie_gbps * 1e9)) * 1000.0
               + (flops / (gpu_gflops * 1e9)) * 1000.0
        speedup = cpu_ms / gpu_ms (若 gpu_ms == 0 则为 1.0)
        recommended = "gpu" if gpu_ms < cpu_ms else "cpu"

    参数校验：
        `flops >= 0`, `transfer_bytes >= 0`, `kernel_launch_us >= 0`,
        `cpu_gflops > 0`, `gpu_gflops > 0`, `pcie_gbps > 0`；任一不满足抛出 ValueError。

    返回字典：
        `{"cpu_ms": float, "gpu_ms": float, "speedup": float, "recommended": str}`。
    """
    # TODO(Kata): 校验参数并计算 CPU/GPU 耗时、加速比与推荐设备
    raise NotImplementedError("TODO(Kata): implement recommend_device")


class ThreadSafeCounter:
    """使用 threading.Lock 保护的线程安全计数器。

    要求：
    - `__init__(self, initial: int = 0)`: 初始化内部计数值与互斥锁。
    - `increment(self, delta: int = 1) -> int`: 在锁保护下原子增加 `delta` 并返回更新后的值。
    - `value` (property): 在锁保护下返回当前整数计数值。
    """

    def __init__(self, initial: int = 0) -> None:
        # TODO(Kata): 初始化计数值与 threading.Lock
        raise NotImplementedError("TODO(Kata): implement ThreadSafeCounter.__init__")

    def increment(self, delta: int = 1) -> int:
        # TODO(Kata): 在互斥锁临界区内递增并返回新值
        raise NotImplementedError("TODO(Kata): implement ThreadSafeCounter.increment")

    @property
    def value(self) -> int:
        # TODO(Kata): 在互斥锁保护下读取当前值
        raise NotImplementedError("TODO(Kata): implement ThreadSafeCounter.value")


def parallel_map_io(
    fn: Callable[[T], R],
    items: Iterable[T],
    max_workers: int = 4,
) -> list[R]:
    """使用 ThreadPoolExecutor 并发执行 IO 密集型函数，并严格保持输入顺序返回结果列表。

    若 `max_workers < 1`，抛出 ValueError。
    """
    # TODO(Kata): 使用 concurrent.futures.ThreadPoolExecutor 保序并发执行
    raise NotImplementedError("TODO(Kata): implement parallel_map_io")


def run_isolated_python(code: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """在独立子进程中执行一段 Python 代码并实施严格超时隔离。

    参数校验：若 `timeout_s <= 0`，抛出 ValueError。

    返回字典必须包含 4 个键：
    - `"returncode"`: int（正常退出为子进程退出码；超时强杀返回 `-1`）
    - `"stdout"`: str
    - `"stderr"`: str
    - `"timed_out"`: bool（是否触发超时强杀）

    注意：超时或子进程报错退出均不得抛出异常，而是如实写入返回字典。
    """
    # TODO(Kata): 调用 subprocess.run([sys.executable, "-c", code], ...) 并妥善处理 TimeoutExpired
    raise NotImplementedError("TODO(Kata): implement run_isolated_python")
```

## `test_correctness.py`

```python
"""Stage 0A · cpu-gpu-mental 自动化单元测试。"""

from __future__ import annotations

import importlib
import os
import threading
import time
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestCpuGpuMental(unittest.TestCase):
    def test_recommend_device_small_vs_large_matmul(self) -> None:
        # 小矩阵 32x32 FP32：计算量小，PCIe + 20us 启动税使 CPU 更快
        n_small = 32
        small = mod.recommend_device(
            flops=2.0 * (n_small**3),
            transfer_bytes=3 * 4 * (n_small**2),
            cpu_gflops=100.0,
            gpu_gflops=20_000.0,
            pcie_gbps=25.0,
            kernel_launch_us=20.0,
        )
        self.assertEqual(small["recommended"], "cpu")
        self.assertLess(small["cpu_ms"], small["gpu_ms"])
        self.assertLess(small["speedup"], 1.0)

        # 大矩阵 2048x2048 FP32：立方级算力远超平方级搬运，GPU 碾压
        n_large = 2048
        large = mod.recommend_device(
            flops=2.0 * (n_large**3),
            transfer_bytes=3 * 4 * (n_large**2),
            cpu_gflops=100.0,
            gpu_gflops=20_000.0,
            pcie_gbps=25.0,
            kernel_launch_us=20.0,
        )
        self.assertEqual(large["recommended"], "gpu")
        self.assertGreater(large["speedup"], 20.0)

    def test_thread_safe_counter_zero_lost_updates(self) -> None:
        counter = mod.ThreadSafeCounter(initial=10)
        num_threads = 8
        iters_per_thread = 1500

        def worker() -> None:
            for _ in range(iters_per_thread):
                counter.increment(1)

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(counter.value, 10 + num_threads * iters_per_thread)

    def test_parallel_map_io_preserves_order_and_speeds_up(self) -> None:
        delays = [0.08, 0.01, 0.05, 0.02]

        def io_task(idx_and_delay: tuple[int, float]) -> str:
            idx, d = idx_and_delay
            time.sleep(d)
            return f"item-{idx}"

        t0 = time.perf_counter()
        res = mod.parallel_map_io(io_task, list(enumerate(delays)), max_workers=4)
        elapsed = time.perf_counter() - t0

        self.assertEqual(res, ["item-0", "item-1", "item-2", "item-3"])
        # 串行总和 0.16s，4 并发应在 ~0.08s 左右完成（留充足余量给 CI 抖动）
        self.assertLess(elapsed, 0.145)

    def test_run_isolated_python_normal_crash_and_timeout(self) -> None:
        ok = mod.run_isolated_python("print('ok-42')", timeout_s=5.0)
        self.assertEqual(ok["returncode"], 0)
        self.assertEqual(ok["stdout"].strip(), "ok-42")
        self.assertFalse(ok["timed_out"])

        crash = mod.run_isolated_python("import sys; sys.stderr.write('boom'); sys.exit(7)", timeout_s=5.0)
        self.assertEqual(crash["returncode"], 7)
        self.assertIn("boom", crash["stderr"])
        self.assertFalse(crash["timed_out"])

        hung = mod.run_isolated_python("import time; time.sleep(10)", timeout_s=0.15)
        self.assertTrue(hung["timed_out"])
        self.assertEqual(hung["returncode"], -1)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            mod.recommend_device(-1.0, 0, 100.0, 1000.0, 25.0)
        with self.assertRaises(ValueError):
            mod.recommend_device(100.0, 0, 0.0, 1000.0, 25.0)
        with self.assertRaises(ValueError):
            mod.parallel_map_io(lambda x: x, [1, 2], max_workers=0)
        with self.assertRaises(ValueError):
            mod.run_isolated_python("print(1)", timeout_s=0.0)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 0A · cpu-gpu-mental 真实生产故障演练（Fault-Injection Drill）。

运行方式：
    python scripts/run-labs.py --node cpu-gpu-mental --mode bugs
"""

from __future__ import annotations

import threading
import time

from solution import recommend_device


def demo_bug_1_thread_race_condition() -> None:
    print("=" * 68)
    print("[Bug 1] 多线程非原子读-改-写竞态条件（Lost Updates）")
    print("=" * 68)

    num_threads = 8
    increments_per_thread = 100
    expected = num_threads * increments_per_thread

    # 错误写法：读取后发生调度切换再写回，大量更新凭空丢失
    unsafe = {"count": 0}

    def bad_worker() -> None:
        for _ in range(increments_per_thread):
            cur = unsafe["count"]
            time.sleep(0)  # 主动让出 GIL，复现真实线程交错窗口
            unsafe["count"] = cur + 1

    # 修复写法：使用 threading.Lock 保护整个读-改-写临界区
    safe = {"count": 0}
    lock = threading.Lock()

    def good_worker() -> None:
        for _ in range(increments_per_thread):
            with lock:
                cur = safe["count"]
                time.sleep(0)
                safe["count"] = cur + 1

    t_bad = [threading.Thread(target=bad_worker) for _ in range(num_threads)]
    for t in t_bad:
        t.start()
    for t in t_bad:
        t.join()

    t_good = [threading.Thread(target=good_worker) for _ in range(num_threads)]
    for t in t_good:
        t.start()
    for t in t_good:
        t.join()

    print(f"  预期总计数 = {expected} ({num_threads} 线程 × {increments_per_thread} 次)")
    print(f"  [错误前] 无锁并发结果 = {unsafe['count']} (丢失了 {expected - unsafe['count']} 次更新!)")
    print(f"  [修复后] 加锁并发结果 = {safe['count']} (零丢失，100% 精确!)\n")


def demo_bug_2_small_tensor_gpu_slowdown() -> None:
    print("=" * 68)
    print("[Bug 2] 小矩阵盲目搬上 GPU 反而变慢（PCIe + Kernel Launch 淹没算力）")
    print("=" * 68)
    print(f"  {'矩阵 N×N':<10} | {'CPU (ms)':>10} | {'GPU总耗时(ms)':>13} | {'GPU加速比':>9} | 建议")
    print("  " + "-" * 60)
    for n in [16, 64, 128, 256, 512, 1024, 2048]:
        r = recommend_device(
            flops=2.0 * (n**3),
            transfer_bytes=3 * 4 * (n**2),
            cpu_gflops=100.0,
            gpu_gflops=20_000.0,
            pcie_gbps=25.0,
            kernel_launch_us=20.0,
        )
        verdict = "留在 CPU (上GPU反慢!)" if r["recommended"] == "cpu" else "卸载 GPU (显著提速)"
        print(
            f"  N={n:<8d} | {r['cpu_ms']:10.5f} | {r['gpu_ms']:13.5f} | {r['speedup']:8.2f}x | {verdict}"
        )


if __name__ == "__main__":
    demo_bug_1_thread_race_condition()
    demo_bug_2_small_tensor_gpu_slowdown()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0A · cpu-gpu-mental 参考实现（纯 Python 标准库，零外部依赖）。"""

from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import threading
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def recommend_device(
    flops: float,
    transfer_bytes: int,
    cpu_gflops: float,
    gpu_gflops: float,
    pcie_gbps: float,
    kernel_launch_us: float = 20.0,
) -> dict[str, Any]:
    """估算 CPU vs GPU（含 PCIe 搬运与 Kernel Launch 开销）的执行耗时并给出分流建议。"""
    if flops < 0 or transfer_bytes < 0 or kernel_launch_us < 0:
        raise ValueError("flops, transfer_bytes, and kernel_launch_us must be >= 0")
    if cpu_gflops <= 0 or gpu_gflops <= 0 or pcie_gbps <= 0:
        raise ValueError("cpu_gflops, gpu_gflops, and pcie_gbps must be > 0")

    cpu_ms = (flops / (cpu_gflops * 1e9)) * 1000.0
    pcie_ms = (transfer_bytes / (pcie_gbps * 1e9)) * 1000.0
    gpu_compute_ms = (flops / (gpu_gflops * 1e9)) * 1000.0
    gpu_ms = (kernel_launch_us / 1000.0) + pcie_ms + gpu_compute_ms
    speedup = (cpu_ms / gpu_ms) if gpu_ms > 0.0 else 1.0
    recommended = "gpu" if gpu_ms < cpu_ms else "cpu"

    return {
        "cpu_ms": cpu_ms,
        "gpu_ms": gpu_ms,
        "speedup": speedup,
        "recommended": recommended,
    }


class ThreadSafeCounter:
    """使用 threading.Lock 保护的线程安全计数器。"""

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._value = int(initial)

    def increment(self, delta: int = 1) -> int:
        with self._lock:
            self._value += delta
            return self._value

    @property
    def value(self) -> int:
        with self._lock:
            return self._value


def parallel_map_io(
    fn: Callable[[T], R],
    items: Iterable[T],
    max_workers: int = 4,
) -> list[R]:
    """使用 ThreadPoolExecutor 并发执行 IO 密集型函数，并严格保持输入顺序返回结果列表。"""
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(fn, items))


def _coerce_text(stream_val: str | bytes | None) -> str:
    if stream_val is None:
        return ""
    if isinstance(stream_val, bytes):
        return stream_val.decode("utf-8", errors="replace")
    return stream_val


def run_isolated_python(code: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """在独立子进程中执行一段 Python 代码并实施严格超时隔离。"""
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")

    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": -1,
            "stdout": _coerce_text(exc.stdout),
            "stderr": _coerce_text(exc.stderr),
            "timed_out": True,
        }
```

</details>
