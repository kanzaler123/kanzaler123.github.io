---
noteTitle: 动手实验代码
order: 1
---

# 手写微梯度自动微分 · 动手实验代码

## Lab · 手写微梯度自动微分 (`micrograd-autograd`)

- **硬件适配**：Tier 0（纯 CPU，核心代码仅依赖 Python 标准库 `math`；单测会额外对照 PyTorch 梯度校验，零外部下载）。
- **红灯驱动流程**：
  1. 先运行 `python scripts/run-labs.py --node micrograd-autograd --no-record`，确认 5 项单测处于 `[TODO]` 红灯状态。
  2. 编辑 `./exercise.py`，完成 `Value` 类、`numerical_grad` 与 `train_tiny_mlp_step`。
  3. 运行 `python scripts/run-labs.py --node micrograd-autograd` 验收 5/5 绿灯。
  4. 运行故障演练 `python scripts/run-labs.py --node micrograd-autograd --mode bugs --no-record`。

## Kata 任务清单

在 `exercise.py` 中实现：

1. `Value` 类：
   - 属性：`data` (`float`)、`grad` (`float = 0.0`)、`_prev` (`set[Value]`)、`_op` (`str`)、`_backward` (`Callable`)。
   - 算子：`__add__`、`__radd__`、`__neg__`、`__sub__`、`__rsub__`、`__mul__`、`__rmul__`、`__pow__`（支持 `int`/`float` 常数指数）、`__truediv__`、`__rtruediv__`、`relu()`、`tanh()`、`exp()`。
   - `backward()`：后序 DFS 拓扑排序，令 `self.grad = 1.0`，倒序调用 `node._backward()`。
2. `numerical_grad(fn, xs, eps=1e-5)`：用中心有限差分计算多元标量函数 `fn(xs)` 在 `xs` 处的梯度列表。
3. `train_tiny_mlp_step(weights, bias, x, target, lr)`：计算单个神经元 `y_hat = tanh(sum(w_i * x_i) + b)` 与平方误差 `(y_hat - target) ** 2`，清零参数梯度，反向传播并执行一步 SGD 参数更新，返回该步 loss（`float`）。

## 渐进提示（卡壳时逐层展开）

<details>
<summary>提示 1：组合算子无需重复写 _backward</summary>

只要写好 `__add__`、`__mul__`、`__pow__` 三个基础原语，其余运算符都可以一行复用：
- `__neg__(self)`: `return self * -1`
- `__sub__(self, other)`: `return self + (-other)`
- `__rsub__(self, other)`: `return Value(other) + (-self)`
- `__truediv__(self, other)`: `return self * (other ** -1)`
- `__rtruediv__(self, other)`: `return Value(other) * (self ** -1)`

</details>

<details>
<summary>提示 2：幂函数与 tanh 的反向闭包公式</summary>

- `out = Value(self.data ** other, (self,), f"**{other}")`，反向：`self.grad += (other * (self.data ** (other - 1))) * out.grad`
- `t = math.tanh(self.data); out = Value(t, (self,), "tanh")`，反向：`self.grad += (1.0 - t * t) * out.grad`
- 切记：全部使用 `+=` 而不是 `=`！

</details>

<details>
<summary>提示 3：train_tiny_mlp_step 的正确顺序</summary>

1. 先前向算出 `loss`（注意不要在 `loss.backward()` 之前覆盖参数）。
2. 将所有参数 `p.grad = 0.0`（或先 `zero_grad` 再 `backward()`）。
3. 调用 `loss.backward()`。
4. 对每个参数执行 `p.data -= lr * p.grad`。
5. 返回 `loss.data`。

</details>

## 故障演练 (`bugs.py`)

`bugs.py` 演示两个新手在手写 Autograd 和 PyTorch 训练中最常踩的坑：
- **Bug 1（梯度覆盖 `=` 代替 `+=`）**：在菱形共享表达式 `y = x * x + x` 中，覆盖写会丢失其中一条路径的梯度，导致算出的 `dy/dx` 严重偏离真实值。
- **Bug 2（训练循环忘记清零 `.grad`）**：对比“每步清零梯度”与“漏写清零梯度”在 25 步 SGD 中的损失轨迹，直观看到历史梯度残留造成的剧烈震荡。

## `exercise.py`

```python
"""Kata Exercise: Scalar Autograd Engine (micrograd from scratch).

Implement the Value autograd engine, finite-difference checker, and one SGD step
using only Python standard library (`math`).
Run verification from workspace root:
    python scripts/run-labs.py --node micrograd-autograd
"""

from __future__ import annotations

import math
from typing import Callable


class Value:
    """Stores a single scalar value and its gradient inside a dynamic DAG."""

    def __init__(self, data: float, _children: tuple["Value", ...] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Value] = set(_children)
        self._op = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"

    def __add__(self, other: "Value | float | int") -> "Value":
        # TODO(Kata): Implement forward addition and += backward closure
        raise NotImplementedError("Implement Value.__add__ in exercise.py")

    def __radd__(self, other: "Value | float | int") -> "Value":
        return self + other

    def __mul__(self, other: "Value | float | int") -> "Value":
        # TODO(Kata): Implement forward multiplication and += backward closure
        raise NotImplementedError("Implement Value.__mul__ in exercise.py")

    def __rmul__(self, other: "Value | float | int") -> "Value":
        return self * other

    def __pow__(self, other: int | float) -> "Value":
        # TODO(Kata): Support int/float power with derivative other * self.data**(other - 1)
        raise NotImplementedError("Implement Value.__pow__ in exercise.py")

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: "Value | float | int") -> "Value":
        return self + (-other)

    def __rsub__(self, other: "Value | float | int") -> "Value":
        return Value(other) + (-self)

    def __truediv__(self, other: "Value | float | int") -> "Value":
        return self * (other ** -1)

    def __rtruediv__(self, other: "Value | float | int") -> "Value":
        return Value(other) * (self ** -1)

    def relu(self) -> "Value":
        # TODO(Kata): Implement ReLU forward and backward
        raise NotImplementedError("Implement Value.relu in exercise.py")

    def tanh(self) -> "Value":
        # TODO(Kata): Implement tanh forward and backward (1 - t**2)
        raise NotImplementedError("Implement Value.tanh in exercise.py")

    def exp(self) -> "Value":
        # TODO(Kata): Implement exp forward and backward
        raise NotImplementedError("Implement Value.exp in exercise.py")

    def backward(self) -> None:
        """Run reverse-mode autodiff via post-order DFS topological sort."""
        # TODO(Kata): Build topological order, set self.grad = 1.0, traverse reversed(topo)
        raise NotImplementedError("Implement Value.backward in exercise.py")


def numerical_grad(fn: Callable[[list[float]], float], xs: list[float], eps: float = 1e-5) -> list[float]:
    """Estimate partial derivatives of scalar function `fn(xs)` via central finite differences."""
    # TODO(Kata): Return [(fn(x+eps*e_i) - fn(x-eps*e_i)) / (2*eps) for each i]
    raise NotImplementedError("Implement numerical_grad in exercise.py")


def train_tiny_mlp_step(
    weights: list[Value],
    bias: Value,
    x: list[float],
    target: float,
    lr: float,
) -> float:
    """Perform one SGD step on y_hat = tanh(sum(w_i * x_i) + bias) with MSE loss (y_hat - target)**2.

    Must zero out gradients on `weights` and `bias` before calling `loss.backward()`,
    then update `p.data -= lr * p.grad`, and return the scalar float loss before the update.
    """
    # TODO(Kata): Forward -> zero_grad -> backward -> SGD update -> return loss.data
    raise NotImplementedError("Implement train_tiny_mlp_step in exercise.py")
```

## `test_correctness.py`

```python
"""Unit tests for Stage 0B Node 2: micrograd-autograd."""

from __future__ import annotations

import importlib
import math
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
target = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestMicrogradAutograd(unittest.TestCase):
    def test_shared_node_diamond_accumulation(self) -> None:
        a = target.Value(3.0)
        b = a * a + a + a  # f(a) = a^2 + 2a -> f'(a) = 2a + 2 = 8.0
        b.backward()
        self.assertAlmostEqual(b.data, 15.0, places=7)
        self.assertAlmostEqual(a.grad, 8.0, places=7)

    def test_complex_expression_matches_finite_diff(self) -> None:
        def build_expr(vals: list) -> object:
            x, y, z = vals
            return ((x * y + z.exp()) / (x + 2.5)).tanh() + (y - 1.2).relu() * z

        xs = [1.3, 2.1, -0.4]
        v_xs = [target.Value(v) for v in xs]
        out = build_expr(v_xs)
        out.backward()

        def float_fn(fs: list[float]) -> float:
            x, y, z = fs
            return math.tanh((x * y + math.exp(z)) / (x + 2.5)) + max(0.0, y - 1.2) * z

        num_grads = target.numerical_grad(float_fn, xs, eps=1e-6)
        for v, ng in zip(v_xs, num_grads):
            self.assertAlmostEqual(v.grad, ng, places=5)

    def test_matches_pytorch_autograd_reference(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        x1, x2, w1, w2, b = 2.0, 0.0, -3.0, 1.0, 6.881373587
        vx1, vx2 = target.Value(x1), target.Value(x2)
        vw1, vw2, vb = target.Value(w1), target.Value(w2), target.Value(b)
        vn = vx1 * vw1 + vx2 * vw2 + vb
        vo = vn.tanh() + (vw1 / (vw2 + 2.0)) ** 2
        vo.backward()

        tx1 = torch.tensor(x1, dtype=torch.float64, requires_grad=True)
        tx2 = torch.tensor(x2, dtype=torch.float64, requires_grad=True)
        tw1 = torch.tensor(w1, dtype=torch.float64, requires_grad=True)
        tw2 = torch.tensor(w2, dtype=torch.float64, requires_grad=True)
        tb = torch.tensor(b, dtype=torch.float64, requires_grad=True)
        tn = tx1 * tw1 + tx2 * tw2 + tb
        to = tn.tanh() + (tw1 / (tw2 + 2.0)) ** 2
        to.backward()

        self.assertAlmostEqual(vo.data, to.item(), places=6)
        for v, t in [(vx1, tx1), (vx2, tx2), (vw1, tw1), (vw2, tw2), (vb, tb)]:
            self.assertAlmostEqual(v.grad, t.grad.item(), places=6)

    def test_relu_branches_and_reverse_operators(self) -> None:
        a = target.Value(-2.5)
        b = target.Value(4.0)
        y = 10.0 - (a.relu() + 6.0 / b)  # a.relu() = 0 -> da = 0; d/db(-6/b) = 6/b^2 = 0.375
        y.backward()
        self.assertAlmostEqual(y.data, 8.5, places=7)
        self.assertAlmostEqual(a.grad, 0.0, places=7)
        self.assertAlmostEqual(b.grad, 6.0 / 16.0, places=7)

    def test_tiny_mlp_step_converges_and_zeros_grad(self) -> None:
        weights = [target.Value(0.4), target.Value(-0.7)]
        bias = target.Value(0.1)
        # Pre-seed stale garbage gradients to ensure train_tiny_mlp_step zeros them!
        weights[0].grad = 999.0
        bias.grad = -999.0

        losses = []
        for _ in range(50):
            loss = target.train_tiny_mlp_step(weights, bias, [1.0, -0.5], target=0.85, lr=0.2)
            losses.append(loss)

        self.assertLess(losses[-1], losses[0] * 0.05)
        self.assertLess(losses[-1], 1e-3)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for micrograd-autograd.

Demonstrates two classic Autograd bugs:
  1. Overwriting child.grad = ... instead of accumulating child.grad += ... on a diamond graph.
  2. Forgetting to zero out parameter gradients between SGD iterations.
"""

from __future__ import annotations

from solution import Value


class BuggyOverwriteValue(Value):
    """Intentionally broken Value that uses '=' instead of '+=' in __add__ and __mul__."""

    def __add__(self, other):
        other_val = other if isinstance(other, Value) else BuggyOverwriteValue(other)
        out = BuggyOverwriteValue(self.data + other_val.data, (self, other_val), "+")

        def _backward():
            self.grad = out.grad  # BUG: overwrites instead of +=
            other_val.grad = out.grad  # BUG: overwrites instead of +=

        out._backward = _backward
        return out

    def __mul__(self, other):
        other_val = other if isinstance(other, Value) else BuggyOverwriteValue(other)
        out = BuggyOverwriteValue(self.data * other_val.data, (self, other_val), "*")

        def _backward():
            self.grad = other_val.data * out.grad  # BUG: overwrites instead of +=
            other_val.grad = self.data * out.grad  # BUG: overwrites instead of +=

        out._backward = _backward
        return out


def main() -> int:
    print("=== Bug 1: Gradient Overwrite ('=') vs Accumulation ('+=') on y = x * x + x ===")
    x_bug = BuggyOverwriteValue(3.0)
    y_bug = x_bug * x_bug + x_bug  # True dy/dx = 2*3 + 1 = 7.0
    y_bug.backward()

    x_ok = Value(3.0)
    y_ok = x_ok * x_ok + x_ok
    y_ok.backward()
    print(f"  [BUGGY] overwrite grad dy/dx = {x_bug.grad:.2f} (lost branch gradient! true = 7.00)")
    print(f"  [FIXED] accum    grad dy/dx = {x_ok.grad:.2f} (exact!)")

    print("\n=== Bug 2: Missing zero_grad() Across Training Steps ===")
    w_bug = Value(0.0)
    bug_losses = []
    for _ in range(12):
        loss = (w_bug - 1.0) ** 2
        # BUG: forgot w_bug.grad = 0.0
        loss.backward()
        w_bug.data -= 0.15 * w_bug.grad
        bug_losses.append(round(loss.data, 4))

    w_ok = Value(0.0)
    ok_losses = []
    for _ in range(12):
        loss = (w_ok - 1.0) ** 2
        w_ok.grad = 0.0  # FIXED: clear stale gradient before backward
        loss.backward()
        w_ok.data -= 0.15 * w_ok.grad
        ok_losses.append(round(loss.data, 4))

    print(f"  [BUGGY] no zero_grad losses (oscillates): {bug_losses[:8]} ... final={bug_losses[-1]}")
    print(f"  [FIXED] w/ zero_grad losses (smooth)    : {ok_losses[:8]} ... final={ok_losses[-1]}")

    print("\n[DRILL OK] Observed diamond gradient overwrite and stale gradient accumulation bugs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Scalar Autograd Engine (micrograd from scratch)."""

from __future__ import annotations

import math
from typing import Callable


class Value:
    """Stores a single scalar value and its gradient inside a dynamic DAG."""

    def __init__(self, data: float, _children: tuple["Value", ...] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Value] = set(_children)
        self._op = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"

    def __add__(self, other: "Value | float | int") -> "Value":
        other_val = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other_val.data, (self, other_val), "+")

        def _backward() -> None:
            self.grad += out.grad
            other_val.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: "Value | float | int") -> "Value":
        return self + other

    def __mul__(self, other: "Value | float | int") -> "Value":
        other_val = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other_val.data, (self, other_val), "*")

        def _backward() -> None:
            self.grad += other_val.data * out.grad
            other_val.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: "Value | float | int") -> "Value":
        return self * other

    def __pow__(self, other: int | float) -> "Value":
        if not isinstance(other, (int, float)):
            raise TypeError("Only int/float exponents are supported.")
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward() -> None:
            self.grad += (other * (self.data ** (other - 1))) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: "Value | float | int") -> "Value":
        return self + (-other)

    def __rsub__(self, other: "Value | float | int") -> "Value":
        return Value(other) + (-self)

    def __truediv__(self, other: "Value | float | int") -> "Value":
        return self * (other**-1)

    def __rtruediv__(self, other: "Value | float | int") -> "Value":
        return Value(other) * (self**-1)

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> "Value":
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward() -> None:
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        """Run reverse-mode autodiff via post-order DFS topological sort."""
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(v: Value) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def numerical_grad(fn: Callable[[list[float]], float], xs: list[float], eps: float = 1e-5) -> list[float]:
    """Estimate partial derivatives via central finite differences."""
    grads: list[float] = []
    for i in range(len(xs)):
        x_plus = list(xs)
        x_minus = list(xs)
        x_plus[i] += eps
        x_minus[i] -= eps
        grads.append((fn(x_plus) - fn(x_minus)) / (2.0 * eps))
    return grads


def train_tiny_mlp_step(
    weights: list[Value],
    bias: Value,
    x: list[float],
    target: float,
    lr: float,
) -> float:
    """Perform one SGD step on a single tanh neuron with MSE loss."""
    if len(weights) != len(x):
        raise ValueError("weights and x must have the same length.")
    act = bias
    for w, xi in zip(weights, x):
        act = act + w * xi
    y_hat = act.tanh()
    loss = (y_hat - target) ** 2

    for w in weights:
        w.grad = 0.0
    bias.grad = 0.0

    loss.backward()

    for w in weights:
        w.data -= lr * w.grad
    bias.data -= lr * bias.grad
    return loss.data
```

</details>
