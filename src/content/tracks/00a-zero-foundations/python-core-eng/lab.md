---
noteTitle: 动手实验代码
order: 1
---

# Python 工程核心语法 · 动手实验代码

## Lab · Python 工程核心语法 Kata (`python-core-eng`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **红灯/绿灯验证**：`python scripts/run-labs.py --node python-core-eng`
- **参考答案自检**：`python scripts/run-labs.py --node python-core-eng --mode solution --no-record`
- **故障演练观察**：`python scripts/run-labs.py --node python-core-eng --mode bugs`

## Kata 动手步骤

1. 先运行 `python scripts/run-labs.py --node python-core-eng`，确认初始为 **`[TODO]` 红灯**。
2. 打开 `exercise.py`，依次实现 4 个高频工程组件：
   - `ModelConfig`：不可变 `@dataclass(frozen=True)`，带 `__post_init__` 参数边界校验与不污染输入字典的 `from_dict(raw)` 类方法。
   - `chunk_stream(items, chunk_size)`：惰性分块生成器，**禁止**先 `list(items)`，必须能在无限迭代器上 $O(\text{chunk\_size})$ 内存工作。
   - `ManagedTimer`：上下文管理器，用 `time.perf_counter()` 记录 `elapsed_ms` 与 `succeeded` 状态，且绝不吞掉代码块内抛出的异常。
   - `retry_on_exception(max_attempts, exceptions)`：带参数的重试装饰器工厂，用 `@functools.wraps` 保留函数元信息，仅重试指定异常类型。
3. 跑通 5/5 单元测试绿灯！

## 分级提示（卡壳时再展开）

<details>
<summary>提示 1：ModelConfig.from_dict 如何做到不可变且不修改原始 raw 字典？</summary>

- 读取 `raw["model"]`、`raw.get("temperature", 0.7)`、`raw.get("max_tokens", 1024)`、`raw.get("stop", ())`。
- 用 `tuple(raw_stop)` 把传入的 `list` 转成不可变 `tuple`，绝对不要调用 `raw.pop(...)`！
- 校验规则写在 `__post_init__` 中，这样无论直接 `ModelConfig(...)` 还是 `ModelConfig.from_dict(...)` 都会统一执行校验。

</details>

<details>
<summary>提示 2：为什么 chunk_stream 必须在迭代之前先检查 chunk_size <= 0？</summary>

- 注意 Python 生成器函数的“延迟执行陷阱”：如果直接把 `if chunk_size <= 0: raise ValueError` 写在含 `yield` 的函数体里，调用 `chunk_stream(items, 0)` 时**不会立刻抛错**，要等到第一次 `next()` 才会触发！
- 解法：把 `chunk_stream` 拆成一个外层校验函数（立刻检查 `chunk_size <= 0` 抛 `ValueError`），校验通过后返回内层生成器 `_gen()`。

</details>

<details>
<summary>提示 3：retry_on_exception 的三层嵌套结构怎么写？</summary>

- 外层：`def retry_on_exception(max_attempts=3, exceptions=(Exception,)):` —— 先校验 `max_attempts >= 1`（否则抛 `ValueError`）。
- 中层：`def decorator(fn):` —— 接收目标函数，用 `@functools.wraps(fn)` 修饰内层 `wrapper`。
- 内层：`def wrapper(*args, **kwargs):` —— 循环 `for attempt in range(1, max_attempts + 1): try: return fn(...) except exceptions: if attempt == max_attempts: raise`。非匹配异常会自动直接穿透，不触发重试。

</details>

## 故障演练 (`bugs.py`) 说明

运行 `python scripts/run-labs.py --node python-core-eng --mode bugs` 可直观看到两个高频 Python 工程坑点：
1. **Bug 1（可变默认参数串台）**：`def add_message(msg, history=[])` 导致 Alice 和 Bob 两位用户的聊天记录互相泄漏。
2. **Bug 2（浅拷贝篡改共享嵌套字典）**：`cfg2 = cfg1.copy()` 后修改 `cfg2["headers"]["X-User"]`，意外把 `cfg1` 的请求头也一起改坏。

## `exercise.py`

```python
"""Stage 0A · python-core-eng 红灯驱动 Kata 练习模板。

运行测试（初始应全部红灯 [TODO]）：
    python scripts/run-labs.py --node python-core-eng
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ModelConfig:
    """不可变大模型推理配置，构造时自动执行参数边界校验。

    校验规则（违反任意一条均抛出 ValueError）：
    - `model`: 去除空白后必须非空字符串
    - `temperature`: 必须满足 `0.0 <= temperature <= 2.0`
    - `max_tokens`: 必须为大于 0 的整数（注意 bool 在 Python 中是 int 子类，需排除或校验）
    """

    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # TODO(Kata): 校验 model / temperature / max_tokens 合法性
        raise NotImplementedError("TODO(Kata): implement ModelConfig.__post_init__")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        """从外部字典安全构建 ModelConfig，禁止修改调用方传入的 raw 字典。

        若 raw 缺少必填项 `model` 应抛出 ValueError 或 KeyError；
        若 `stop` 为 list 等可迭代对象，应转为不可变 tuple[str, ...]。
        """
        # TODO(Kata): 从字典构建不可变 ModelConfig
        raise NotImplementedError("TODO(Kata): implement ModelConfig.from_dict")


def chunk_stream(items: Iterable[T], chunk_size: int) -> Iterator[list[T]]:
    """惰性流式分块器：将任意可迭代对象按固定大小切分为列表块产出。

    要求：
    1. 若 `chunk_size <= 0`，在调用 `chunk_stream(...)` 时立刻抛出 ValueError（不要等到 next() 才抛）。
    2. 严禁先将 `items` 全量转成 list，必须支持无限迭代器（O(chunk_size) 额外内存）。
    3. 最后一块若不足 `chunk_size` 且非空，也应如实产出；空输入不产出任何块。
    """
    # TODO(Kata): 立即校验 chunk_size 并返回惰性分块生成器
    raise NotImplementedError("TODO(Kata): implement chunk_stream")


class ManagedTimer:
    """异常安全的上下文计时器。

    用法：
        with ManagedTimer() as timer:
            do_work()
        print(timer.elapsed_ms, timer.succeeded)

    要求：
    - `__enter__` 记录起点时间（`time.perf_counter()`）并返回 self。
    - `__exit__` 计算 `elapsed_ms >= 0.0`；若无异常则 `succeeded = True`，有异常则 `succeeded = False`。
    - `__exit__` 必须返回 False，绝不吞掉代码块内抛出的异常。
    """

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0
        self.succeeded: bool = False
        self._start: float = 0.0

    def __enter__(self) -> ManagedTimer:
        # TODO(Kata): 记录起始 perf_counter 并返回 self
        raise NotImplementedError("TODO(Kata): implement ManagedTimer.__enter__")

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        # TODO(Kata): 计算 elapsed_ms、设置 succeeded 并返回 False
        raise NotImplementedError("TODO(Kata): implement ManagedTimer.__exit__")


def retry_on_exception(
    max_attempts: int = 3,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """重试装饰器工厂。

    要求：
    1. 若 `max_attempts < 1`，立即抛出 ValueError。
    2. 仅捕获 `exceptions` 中指定的异常并重试，最多执行 `max_attempts` 次；若全部失败则重新抛出最后一次异常。
    3. 非 `exceptions` 类型的异常必须立即向外传播，不重试。
    4. 使用 `@functools.wraps(fn)` 保留被装饰函数的 `__name__` 和 `__doc__`。
    """
    # TODO(Kata): 实现带参数校验与 functools.wraps 的重试装饰器
    raise NotImplementedError("TODO(Kata): implement retry_on_exception")
```

## `test_correctness.py`

```python
"""Stage 0A · python-core-eng 自动化单元测试。"""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import os
import time
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestPythonCoreEng(unittest.TestCase):
    def test_model_config_validation_immutability_and_from_dict(self) -> None:
        raw = {"model": "qwen2.5-7b", "temperature": 0.2, "max_tokens": 256, "stop": ["\n\n", "END"]}
        raw_snapshot = dict(raw)
        cfg = mod.ModelConfig.from_dict(raw)

        self.assertEqual(raw, raw_snapshot)
        self.assertEqual(cfg.model, "qwen2.5-7b")
        self.assertEqual(cfg.stop, ("\n\n", "END"))

        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.temperature = 1.5  # type: ignore[misc]

        with self.assertRaises(ValueError):
            mod.ModelConfig(model="   ")
        with self.assertRaises(ValueError):
            mod.ModelConfig(model="gpt-4o", temperature=2.5)
        with self.assertRaises(ValueError):
            mod.ModelConfig(model="gpt-4o", max_tokens=0)

    def test_chunk_stream_is_truly_lazy_on_infinite_iterator(self) -> None:
        with self.assertRaises(ValueError):
            mod.chunk_stream([1, 2, 3], 0)

        # 无限流如果内部错误调用了 list(items)，这里会直接挂死或 OOM
        infinite = itertools.count(1)
        chunks = mod.chunk_stream(infinite, 3)
        self.assertEqual(next(chunks), [1, 2, 3])
        self.assertEqual(next(chunks), [4, 5, 6])

        # 有限非整除流与空流
        self.assertEqual(list(mod.chunk_stream([10, 20, 30, 40, 50], 2)), [[10, 20], [30, 40], [50]])
        self.assertEqual(list(mod.chunk_stream([], 4)), [])

    def test_managed_timer_success_and_exception_propagation(self) -> None:
        with mod.ManagedTimer() as ok_timer:
            time.sleep(0.01)
        self.assertTrue(ok_timer.succeeded)
        self.assertGreaterEqual(ok_timer.elapsed_ms, 5.0)

        err_timer = mod.ManagedTimer()
        with self.assertRaises(KeyError):
            with err_timer:
                raise KeyError("boom")
        self.assertFalse(err_timer.succeeded)
        self.assertGreaterEqual(err_timer.elapsed_ms, 0.0)

    def test_retry_on_exception_recovery_exhaustion_and_wraps(self) -> None:
        with self.assertRaises(ValueError):
            mod.retry_on_exception(max_attempts=0)

        calls = {"n": 0}

        @mod.retry_on_exception(max_attempts=3, exceptions=(RuntimeError,))
        def flaky_fetch(x: int) -> int:
            """Fetch helper docstring."""
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return x * 10

        self.assertEqual(flaky_fetch.__name__, "flaky_fetch")
        self.assertEqual(flaky_fetch.__doc__, "Fetch helper docstring.")
        self.assertEqual(flaky_fetch(7), 70)
        self.assertEqual(calls["n"], 3)

        # 不匹配的异常类型不得重试，应立刻传播
        bad_calls = {"n": 0}

        @mod.retry_on_exception(max_attempts=4, exceptions=(RuntimeError,))
        def type_mismatch() -> None:
            bad_calls["n"] += 1
            raise ValueError("fatal client error")

        with self.assertRaises(ValueError):
            type_mismatch()
        self.assertEqual(bad_calls["n"], 1)

    def test_pipeline_integration(self) -> None:
        cfg = mod.ModelConfig.from_dict({"model": "mini-llm", "max_tokens": 128})
        attempts = {"count": 0}

        @mod.retry_on_exception(max_attempts=2, exceptions=(ConnectionError,))
        def process_chunk(chunk: list[int]) -> int:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ConnectionError("blip")
            return sum(chunk)

        with mod.ManagedTimer() as t:
            out = [process_chunk(c) for c in mod.chunk_stream(range(1, 6), 2)]

        self.assertEqual(cfg.model, "mini-llm")
        self.assertTrue(t.succeeded)
        self.assertEqual(out, [3, 7, 5])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 0A · python-core-eng 真实生产故障演练（Fault-Injection Drill）。

运行方式：
    python scripts/run-labs.py --node python-core-eng --mode bugs
"""

from __future__ import annotations

import copy


def demo_bug_1_mutable_default_argument() -> None:
    print("=" * 68)
    print("[Bug 1] 可变默认参数 history=[] 引发跨用户对话历史隐私串台")
    print("=" * 68)

    def bad_add_message(msg: str, history: list[str] = []) -> list[str]:  # noqa: B006
        history.append(msg)
        return history

    def good_add_message(msg: str, history: list[str] | None = None) -> list[str]:
        out = [] if history is None else list(history)
        out.append(msg)
        return out

    alice_bad = bad_add_message("Alice 的银行卡号: 6222-XXXX")
    bob_bad = bad_add_message("Bob: 今天天气怎样？")
    print(f"  [错误前] Bob 竟然看到了 Alice 的记录: {bob_bad}")
    print(f"          alice_bad is bob_bad ? {alice_bad is bob_bad}")

    alice_good = good_add_message("Alice 的银行卡号: 6222-XXXX")
    bob_good = good_add_message("Bob: 今天天气怎样？")
    print(f"  [修复后] Alice 独立会话: {alice_good}")
    print(f"          Bob   独立会话: {bob_good}\n")


def demo_bug_2_shallow_copy_nested_mutation() -> None:
    print("=" * 68)
    print("[Bug 2] 浅拷贝 .copy() 导致嵌套请求头被暗中篡改")
    print("=" * 68)

    base_cfg = {"model": "gpt-4o", "headers": {"X-Tenant": "tenant-A"}}

    # 错误：只做浅拷贝，内层 headers 字典仍指向同一块内存！
    shallow_clone = base_cfg.copy()
    shallow_clone["headers"]["X-Tenant"] = "tenant-B"
    print(f"  [错误前] 改完浅拷贝后，原始 base_cfg 也被污染: {base_cfg}")

    # 修复：深拷贝或使用不可变结构
    base_clean = {"model": "gpt-4o", "headers": {"X-Tenant": "tenant-A"}}
    deep_clone = copy.deepcopy(base_clean)
    deep_clone["headers"]["X-Tenant"] = "tenant-B"
    print(f"  [修复后] 深拷贝后原始 base_clean 保持纯净:     {base_clean}")
    print(f"          新副本 deep_clone 独立生效:           {deep_clone}")


if __name__ == "__main__":
    demo_bug_1_mutable_default_argument()
    demo_bug_2_shallow_copy_nested_mutation()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0A · python-core-eng 参考实现（纯 Python 标准库，零外部依赖）。"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ModelConfig:
    """不可变大模型推理配置，构造时自动执行参数边界校验。"""

    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(self.temperature, bool) or not (0.0 <= float(self.temperature) <= 2.0):
            raise ValueError(f"temperature must be within [0.0, 2.0], got {self.temperature!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be a positive int, got {self.max_tokens!r}")
        if not isinstance(self.stop, tuple):
            raise ValueError("stop must be a tuple of strings")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        """从外部字典安全构建 ModelConfig，绝不修改输入字典。"""
        if "model" not in raw:
            raise ValueError("Missing required field: 'model'")
        stop_raw = raw.get("stop", ())
        if isinstance(stop_raw, str):
            stop_tuple = (stop_raw,)
        else:
            stop_tuple = tuple(stop_raw)
        return cls(
            model=raw["model"],
            temperature=raw.get("temperature", 0.7),
            max_tokens=raw.get("max_tokens", 1024),
            stop=stop_tuple,
        )


def chunk_stream(items: Iterable[T], chunk_size: int) -> Iterator[list[T]]:
    """惰性流式分块器：立即校验 chunk_size，按需 O(chunk_size) 内存产出块。"""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size!r}")

    def _generator() -> Iterator[list[T]]:
        buf: list[T] = []
        for item in items:
            buf.append(item)
            if len(buf) == chunk_size:
                yield buf
                buf = []
        if buf:
            yield buf

    return _generator()


class ManagedTimer:
    """异常安全的上下文计时器。"""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0
        self.succeeded: bool = False
        self._start: float = 0.0

    def __enter__(self) -> ManagedTimer:
        self._start = time.perf_counter()
        self.succeeded = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self.succeeded = exc_type is None
        return False


def retry_on_exception(
    max_attempts: int = 3,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """重试装饰器工厂。"""
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
            raise AssertionError("Unreachable")  # pragma: no cover

        return wrapper

    return decorator
```

</details>
