---
noteTitle: 动手实验代码
order: 1
---

# 矩阵、概率与交叉熵直觉 · 动手实验代码

## Lab · 矩阵、数值稳定 Softmax 与交叉熵 (`linalg-prob-intuition`)

- **硬件适配**：Tier 0（纯 CPU，仅依赖 Python 标准库 `math`，零外部下载）。
- **红灯驱动流程**：
  1. 先运行 `python scripts/run-labs.py --node linalg-prob-intuition --no-record`，观察 5 项单测初始为 `[TODO]` 红灯。
  2. 编辑 `./exercise.py`，完成全部 `# TODO(Kata)` 函数实现。
  3. 运行 `python scripts/run-labs.py --node linalg-prob-intuition` 验收 5/5 绿灯。
  4. 运行故障注入演练 `python scripts/run-labs.py --node linalg-prob-intuition --mode bugs --no-record`（或 `python bugs.py`）。

## Kata 任务清单

在 `exercise.py` 中实现以下 5 个函数：

1. `matmul(a, b)`：实现 `(M, K) @ (K, N) -> (M, N)` 矩阵乘；空矩阵或内维不匹配时抛出 `ValueError`。
2. `stable_softmax(logits)`：使用 `max(logits)` 平移防上溢，返回总和为 1.0 的概率列表；空列表抛 `ValueError`。
3. `log_softmax(logits)`：使用 Log-Sum-Exp 恒等式直接计算对数概率，避免先算 `softmax` 再取 `math.log` 导致的 `log(0)` 下溢。
4. `cross_entropy_loss(logits_batch, targets)`：基于 `log_softmax` 计算批次平均负对数似然；校验批次长度与目标索引越界。
5. `perplexity(loss)`：返回 `math.exp(loss)`。

## 渐进提示（卡壳时逐层展开）

<details>
<summary>提示 1：matmul 的维度检查</summary>

检查 `not a or not b or not a[0] or not b[0]`，以及 `len(a[0]) != len(b)`，同时确认每行长度一致；不合法时直接 `raise ValueError(...)`。

</details>

<details>
<summary>提示 2：Log-Sum-Exp 如何一行写对</summary>

```python
m = max(logits)
log_denom = math.log(sum(math.exp(z - m) for z in logits))
return [(z - m) - log_denom for z in logits]
```
这样即便某个 `z - m == -1000`，对应项依然是精确的 `-1000 - log_denom`，绝不会出现 `math.log(0.0)` 报错。

</details>

<details>
<summary>提示 3：验证交叉熵梯度直觉</summary>

如果你想知道自己实现的 `cross_entropy_loss` 是否数学无误，单测中会用有限差分验证 $\frac{\partial \mathcal{L}}{\partial z_j} = p_j - \mathbf{1}[j = y]$。只要 `log_softmax` 正确，这条恒等式会在 $10^{-5}$ 精度内自动成立。

</details>

## 故障演练 (`bugs.py`)

`bugs.py` 注入了两个真实训练中高频出现的数值故障：
- **Bug 1（朴素 Softmax 上溢）**：对 `[1000.0, 1001.0, 999.0]` 直接做 `math.exp(z)` 触发 `OverflowError`，对比 `stable_softmax` 的稳健输出。
- **Bug 2（先 Softmax 再取 `log` 下溢）**：当正确词 Logit 为 `-800.0`、干扰词为 `0.0` 时，`math.log(softmax(z)[target])` 因概率下溢成 `0.0` 而抛出 `ValueError`，对比 `log_softmax` 精确得出 `loss = 800.0`。

## `exercise.py`

```python
"""Kata Exercise: Matrix Multiplication, Numerically Stable Softmax & Cross-Entropy.

Implement the TODO functions using only Python standard library (`math`).
Run verification from workspace root:
    python scripts/run-labs.py --node linalg-prob-intuition
"""

from __future__ import annotations

import math


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply matrix A (M x K) by matrix B (K x N) -> C (M x N).

    Raise ValueError if either matrix is empty, ragged, or inner dimensions do not match.
    """
    # TODO(Kata): Validate matrix dimensions and compute C[i][j] = sum_k A[i][k] * B[k][j]
    raise NotImplementedError("Implement matmul(a, b) in exercise.py")


def stable_softmax(logits: list[float]) -> list[float]:
    """Compute numerically stable softmax using max-shift: exp(z_i - m) / sum_j exp(z_j - m).

    Raise ValueError if logits is empty.
    """
    # TODO(Kata): Subtract max(logits) before calling math.exp to prevent overflow
    raise NotImplementedError("Implement stable_softmax(logits) in exercise.py")


def log_softmax(logits: list[float]) -> list[float]:
    """Compute log(softmax(logits)) via fused Log-Sum-Exp without underflow.

    Formula: (z_i - m) - log(sum_j exp(z_j - m)), where m = max(logits).
    Raise ValueError if logits is empty.
    """
    # TODO(Kata): Implement fused log-sum-exp log_softmax
    raise NotImplementedError("Implement log_softmax(logits) in exercise.py")


def cross_entropy_loss(logits_batch: list[list[float]], targets: list[int]) -> float:
    """Compute mean cross-entropy loss over a batch of logit vectors and target class indices.

    Raise ValueError if batch is empty, lengths differ, or any target index is out of range.
    """
    # TODO(Kata): Use log_softmax to compute average -log_probs[target]
    raise NotImplementedError("Implement cross_entropy_loss(logits_batch, targets) in exercise.py")


def perplexity(loss: float) -> float:
    """Convert mean cross-entropy loss (in nats) to perplexity: exp(loss)."""
    # TODO(Kata): Return math.exp(loss)
    raise NotImplementedError("Implement perplexity(loss) in exercise.py")
```

## `test_correctness.py`

```python
"""Unit tests for Stage 0B Node 1: linalg-prob-intuition."""

from __future__ import annotations

import importlib
import math
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
target = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestLinalgProbIntuition(unittest.TestCase):
    def test_matmul_values_and_shape_validation(self) -> None:
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]  # 2x3
        b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]  # 3x2
        c = target.matmul(a, b)
        self.assertEqual(len(c), 2)
        self.assertEqual(len(c[0]), 2)
        self.assertAlmostEqual(c[0][0], 58.0, places=6)
        self.assertAlmostEqual(c[0][1], 64.0, places=6)
        self.assertAlmostEqual(c[1][0], 139.0, places=6)
        self.assertAlmostEqual(c[1][1], 154.0, places=6)

        with self.assertRaises(ValueError):
            target.matmul([[1.0, 2.0]], [[1.0, 2.0]])  # (1,2) @ (1,2) invalid

    def test_stable_softmax_extreme_logits_and_shift_invariance(self) -> None:
        base = [1.0, 2.0, 0.0]
        shifted_pos = [z + 1000.0 for z in base]
        shifted_neg = [z - 1000.0 for z in base]

        p_base = target.stable_softmax(base)
        p_pos = target.stable_softmax(shifted_pos)
        p_neg = target.stable_softmax(shifted_neg)

        self.assertAlmostEqual(sum(p_pos), 1.0, places=9)
        self.assertAlmostEqual(sum(p_neg), 1.0, places=9)
        for pb, pp, pn in zip(p_base, p_pos, p_neg):
            self.assertTrue(math.isfinite(pp) and math.isfinite(pn))
            self.assertAlmostEqual(pb, pp, places=9)
            self.assertAlmostEqual(pb, pn, places=9)

    def test_log_softmax_avoids_underflow(self) -> None:
        logits = [-1000.0, 0.0]
        lprobs = target.log_softmax(logits)
        self.assertTrue(all(math.isfinite(x) for x in lprobs))
        self.assertAlmostEqual(lprobs[0], -1000.0, places=6)
        self.assertAlmostEqual(lprobs[1], 0.0, places=6)

        moderate = [1.5, -0.5, 2.2]
        probs = target.stable_softmax(moderate)
        lprobs_mod = target.log_softmax(moderate)
        for p, lp in zip(probs, lprobs_mod):
            self.assertAlmostEqual(lp, math.log(p), places=9)

    def test_cross_entropy_and_perplexity_baselines(self) -> None:
        vocab_size = 10
        uniform = [[0.0] * vocab_size, [3.0] * vocab_size]
        loss_uniform = target.cross_entropy_loss(uniform, [0, 7])
        self.assertAlmostEqual(loss_uniform, math.log(vocab_size), places=9)
        self.assertAlmostEqual(target.perplexity(loss_uniform), float(vocab_size), places=7)

        confident = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0]]
        loss_conf = target.cross_entropy_loss(confident, [0, 1])
        self.assertLess(loss_conf, 1e-6)
        self.assertAlmostEqual(target.perplexity(loss_conf), 1.0, places=5)

    def test_cross_entropy_analytic_gradient_matches_finite_diff(self) -> None:
        logits = [1.2, -0.7, 2.5, 0.3]
        y = 2
        probs = target.stable_softmax(logits)
        eps = 1e-6
        for j in range(len(logits)):
            z_plus = logits[:j] + [logits[j] + eps] + logits[j + 1 :]
            z_minus = logits[:j] + [logits[j] - eps] + logits[j + 1 :]
            l_plus = target.cross_entropy_loss([z_plus], [y])
            l_minus = target.cross_entropy_loss([z_minus], [y])
            num_grad = (l_plus - l_minus) / (2.0 * eps)
            expected = probs[j] - (1.0 if j == y else 0.0)
            self.assertAlmostEqual(num_grad, expected, places=5)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for linalg-prob-intuition.

Demonstrates two real production numerical bugs and their clean fixes:
  1. Naive softmax overflow on large logits (exp(1000) -> OverflowError).
  2. Naive -log(softmax(z)[target]) underflow to log(0) on low-probability targets.
"""

from __future__ import annotations

import math
from solution import log_softmax, stable_softmax


def naive_softmax_buggy(logits: list[float]) -> list[float]:
    exps = [math.exp(z) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def naive_ce_from_softmax_buggy(logits: list[float], target: int) -> float:
    probs = stable_softmax(logits)
    return -math.log(probs[target])


def main() -> int:
    print("=== Bug 1: Naive Softmax Overflow (missing max-shift) ===")
    large_logits = [1000.0, 1001.0, 999.0]
    try:
        _ = naive_softmax_buggy(large_logits)
    except OverflowError as exc:
        print(f"  [BUGGY] naive_softmax({large_logits}) -> OverflowError: {exc}")
    fixed_probs = stable_softmax(large_logits)
    print(f"  [FIXED] stable_softmax({large_logits}) -> {[round(p, 4) for p in fixed_probs]}")

    print("\n=== Bug 2: Naive -log(softmax(z)[y]) Underflow to log(0) ===")
    extreme_logits = [-800.0, 0.0]
    target_idx = 0
    try:
        _ = naive_ce_from_softmax_buggy(extreme_logits, target_idx)
    except ValueError as exc:
        print(f"  [BUGGY] -log(softmax({extreme_logits})[0]) -> ValueError: {exc} (prob underflowed to 0.0)")
    fixed_loss = -log_softmax(extreme_logits)[target_idx]
    print(f"  [FIXED] -log_softmax({extreme_logits})[0] -> {fixed_loss:.4f} (exact, finite!)")

    print("\n[DRILL OK] Observed both overflow and underflow failure modes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Matrix Multiplication, Numerically Stable Softmax & Cross-Entropy."""

from __future__ import annotations

import math


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply matrix A (M x K) by matrix B (K x N) -> C (M x N)."""
    if not a or not b or not a[0] or not b[0]:
        raise ValueError("Input matrices must be non-empty.")
    m = len(a)
    k = len(a[0])
    if any(len(row) != k for row in a):
        raise ValueError("Matrix A has ragged rows.")
    k2 = len(b)
    n = len(b[0])
    if any(len(row) != n for row in b):
        raise ValueError("Matrix B has ragged rows.")
    if k != k2:
        raise ValueError(f"Incompatible shapes for matmul: ({m}, {k}) and ({k2}, {n}).")

    result: list[list[float]] = []
    for i in range(m):
        row_out: list[float] = []
        row_a = a[i]
        for j in range(n):
            acc = 0.0
            for t in range(k):
                acc += row_a[t] * b[t][j]
            row_out.append(acc)
        result.append(row_out)
    return result


def stable_softmax(logits: list[float]) -> list[float]:
    """Compute numerically stable softmax using max-shift."""
    if not logits:
        raise ValueError("logits must be non-empty.")
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def log_softmax(logits: list[float]) -> list[float]:
    """Compute log(softmax(logits)) via fused Log-Sum-Exp."""
    if not logits:
        raise ValueError("logits must be non-empty.")
    m = max(logits)
    log_denom = math.log(sum(math.exp(z - m) for z in logits))
    return [(z - m) - log_denom for z in logits]


def cross_entropy_loss(logits_batch: list[list[float]], targets: list[int]) -> float:
    """Compute mean cross-entropy loss across a batch."""
    if not logits_batch or len(logits_batch) != len(targets):
        raise ValueError("logits_batch and targets must be non-empty and have equal length.")
    total_loss = 0.0
    for logits, target in zip(logits_batch, targets):
        if not (0 <= target < len(logits)):
            raise ValueError(f"Target index {target} out of range for vocab size {len(logits)}.")
        lprobs = log_softmax(logits)
        total_loss += -lprobs[target]
    return total_loss / len(targets)


def perplexity(loss: float) -> float:
    """Return perplexity = exp(loss)."""
    return math.exp(loss)
```

</details>
