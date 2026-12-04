---
noteTitle: 动手实验代码
order: 1
---

# 最小 LLM 训练与采样 · 动手实验代码

## Lab · 最小 LLM 训练与采样闭环 (`mini-llm-train-gen`)

- **硬件适配**：Tier 0（PyTorch CPU 运行，完全自包含、零外部数据集或权重下载，含现代模型的集成验收）。
- **红灯驱动流程**：
  1. 先运行 `python scripts/run-labs.py --node mini-llm-train-gen --no-record`，确认 6 项单测处于 `[TODO]` 红灯状态。
  2. 编辑 `./exercise.py`（紧凑模型骨架 `TinyCausalLM` 已为你备好），实现 6 个训练与采样核心函数。
  3. 运行 `python scripts/run-labs.py --node mini-llm-train-gen` 验收 6/6 绿灯。
  4. 运行故障注入演练 `python scripts/run-labs.py --node mini-llm-train-gen --mode bugs --no-record`。

## Kata 任务清单

在 `exercise.py` 中实现以下 6 个函数：

1. `cosine_lr_schedule(step, max_lr, min_lr, warmup_steps, max_steps)`：
   - `warmup_steps > 0` 且 `step < warmup_steps`：`max_lr * (step / warmup_steps)`；
   - `step >= max_steps`：`min_lr`；
   - 其余区间：`min_lr + 0.5 * (1 + cos(pi * (step - warmup_steps) / (max_steps - warmup_steps))) * (max_lr - min_lr)`。
2. `clip_grad_norm_(parameters, max_norm, eps=1e-6)`：不调用 `torch.nn.utils.clip_grad_norm_`，手工计算所有非空梯度的全局 L2 范数 `total_norm`，超过 `max_norm` 时原地缩放 `g.mul_(max_norm / (total_norm + eps))`，返回裁剪前 `total_norm`。
3. `sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, generator=None)`：
   - 校验 `logits.ndim == 1`、`temperature >= 0.0`、`top_k >= 1`（若提供）、`0 < top_p <= 1.0`（若提供）；
   - `temperature == 0.0` 直接返回 `int(torch.argmax(logits).item())`（绝不除零！）；
   - 依次应用 `logits / temperature` → Top-k 过滤 → Top-p 核过滤 → `torch.multinomial(..., generator=generator)`。
4. `train_mini_lm(...)`：构建字符词表，构造右移 1 位的 `(x, y)` 批次，使用参数分组 AdamW + Cosine LR + `clip_grad_norm_` 训练 `TinyCausalLM`，返回包含 `model, stoi, itos, loss_history, initial_loss, final_loss` 的字典。
5. `generate_text(...)`：在 `torch.inference_mode()` 下自回归续写 `max_new_tokens` 个字符，每步自动将上下文裁剪到 `model.block_size` 以内。

6. `train_bpe_lm(...)`：用前两课组件完成按文档切分、仅在训练文本学习 BPE、训练、计算按词元加权的验证损失及贪心续写。接口和返回字段见[主讲义的收官练习](../index.md)。运行学习者模式前请先完成 BPE 和现代 Transformer 的练习。

## 渐进提示（卡壳时逐层展开）

<details>
<summary>提示 1：Top-p（核采样）如何安全保留“第一个跨过阈值”的词</summary>

```python
sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
sorted_probs = torch.softmax(sorted_logits, dim=-1)
cum_probs = torch.cumsum(sorted_probs, dim=-1)
## 若排在自己之前的累积概率已 >= top_p，则剔除（第 0 个词永远保留！）
remove = (cum_probs - sorted_probs) >= top_p
remove[0] = False
sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
probs = torch.softmax(sorted_logits, dim=-1)
sampled_sorted = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
return int(sorted_idx[sampled_sorted].item())
```
这种写法无需把排序后的张量 scatter 回原位置，既简洁又不会出现索引错位。

</details>

<details>
<summary>提示 2：全局 L2 梯度裁剪与参数分组 AdamW</summary>

```python
grads = [p.grad for p in parameters if p.grad is not None]
total_norm = math.sqrt(sum(g.detach().float().pow(2).sum().item() for g in grads))
if total_norm > max_norm:
    scale = max_norm / (total_norm + eps)
    for g in grads:
        g.mul_(scale)
return total_norm
```
AdamW 分组：`decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]`，`no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]`。

</details>

<details>
<summary>提示 3：右移 1 位采样与超窗口续写防越界</summary>

- 训练批次：`ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=g)`，
  `x = torch.stack([data[i : i + seq_len] for i in ix])`，
  `y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix])`。
- 续写防越界：每次前向只传 `ctx_cond = idx[:, -model.block_size:]`。

</details>

## 故障演练 (`bugs.py`)

`bugs.py` 注入了两个最经典的训推闭环事故：
- **Bug 1（`temperature = 0.0` 直接除零）**：演示不做贪心分支判断直接计算 `logits / 0.0` 引发的 `ZeroDivisionError` / `NaN`。
- **Bug 2（目标标签忘记右移 1 位 `y = x`）**：在真实微型语料上跑 60 步，亲眼目睹未右移模型 Loss 飞快跌至近 0、却在自回归生成时陷入无限单字复读的荒诞现象！

## `exercise.py`

```python
"""Kata Exercise: Mini-LLM Training Loop, LR Schedule, Grad Clipping & Sampling.

`TinyCausalLM` is pre-provided as a compact CPU-friendly causal Transformer.
Implement the 5 core training & sampling functions below (zero external downloads).
Run verification from workspace root:
    python scripts/run-labs.py --node mini-llm-train-gen
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TinyBlock(nn.Module):
    """Compact Pre-Norm causal Transformer block (pre-provided for CPU speed)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyCausalLM(nn.Module):
    """Self-contained tiny causal LM for fast Tier-0 CPU training & generation."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([_TinyBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.block_size}.")
        pos = torch.arange(seq_len, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def cosine_lr_schedule(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup [0, warmup_steps) -> cosine decay [warmup_steps, max_steps] -> min_lr."""
    # TODO(Kata): Implement 3-phase linear warmup + cosine annealing LR schedule
    raise NotImplementedError("Implement cosine_lr_schedule in exercise.py")


def clip_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    eps: float = 1e-6,
) -> float:
    """Clip global L2 norm of parameter gradients in-place and return the pre-clip L2 norm."""
    # TODO(Kata): Compute global L2 norm across non-None grads and scale in-place if > max_norm
    raise NotImplementedError("Implement clip_grad_norm_ in exercise.py")


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single token ID from 1D `logits` using temperature, top-k, and/or top-p.

    - Raise ValueError for non-1D logits, temperature < 0, top_k < 1, or top_p not in (0, 1].
    - If temperature == 0.0, return deterministic argmax without dividing by zero.
    """
    # TODO(Kata): Implement greedy (T=0), temperature scaling, top-k, top-p nucleus sampling
    raise NotImplementedError("Implement sample_next_token in exercise.py")


def train_mini_lm(
    corpus: str,
    steps: int = 120,
    seq_len: int = 16,
    batch_size: int = 12,
    d_model: int = 32,
    n_heads: int = 4,
    n_layers: int = 2,
    max_lr: float = 5e-3,
    seed: int = 42,
) -> dict:
    """Train TinyCausalLM on `corpus` with shifted next-token targets, AdamW, cosine LR, and grad clip.

    Returns dict with keys: 'model', 'stoi', 'itos', 'loss_history', 'initial_loss', 'final_loss'.
    """
    # TODO(Kata): Build char vocab, train loop with shifted targets (y = x[1:]), return results dict
    raise NotImplementedError("Implement train_mini_lm in exercise.py")


def generate_text(
    model: TinyCausalLM,
    stoi: dict[str, int],
    itos: dict[int, str],
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 42,
) -> str:
    """Autoregressively generate `max_new_tokens` characters from `prompt` under inference_mode.

    Must crop context to `model.block_size` before each forward pass so generation never overflows.
    """
    # TODO(Kata): Crop context to model.block_size, call sample_next_token iteratively, decode string
    raise NotImplementedError("Implement generate_text in exercise.py")


def train_bpe_lm(tokenizer, model_type, train_text, valid_text, prompt, *,
                 steps=30, seq_len=12, max_new_tokens=6):
    """Fit BPE on train_text, train model_type, score valid_text, then decode a continuation."""
    raise NotImplementedError("Complete the BPE and modern Transformer capstone")
```

## `test_correctness.py`

```python
"""Unit tests for Stage 0B Node 6: mini-llm-train-gen."""

from __future__ import annotations

import importlib
import math
import os
import sys
import unittest
from pathlib import Path

import torch

torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
target = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestMiniLLMTrainGen(unittest.TestCase):
    def test_cosine_lr_schedule_three_phases(self) -> None:
        max_lr, min_lr, warmup, max_steps = 1e-3, 1e-4, 10, 110
        self.assertAlmostEqual(target.cosine_lr_schedule(0, max_lr, min_lr, warmup, max_steps), 0.0, places=9)
        self.assertAlmostEqual(target.cosine_lr_schedule(5, max_lr, min_lr, warmup, max_steps), 0.5 * max_lr, places=9)
        self.assertAlmostEqual(target.cosine_lr_schedule(10, max_lr, min_lr, warmup, max_steps), max_lr, places=9)
        # Cosine midpoint at step = 60 -> exact average of max_lr and min_lr
        self.assertAlmostEqual(
            target.cosine_lr_schedule(60, max_lr, min_lr, warmup, max_steps),
            0.5 * (max_lr + min_lr),
            places=9,
        )
        self.assertAlmostEqual(target.cosine_lr_schedule(110, max_lr, min_lr, warmup, max_steps), min_lr, places=9)
        self.assertAlmostEqual(target.cosine_lr_schedule(200, max_lr, min_lr, warmup, max_steps), min_lr, places=9)

    def test_clip_grad_norm_from_scratch(self) -> None:
        p1 = torch.nn.Parameter(torch.zeros(3))
        p2 = torch.nn.Parameter(torch.zeros(2))
        p1.grad = torch.tensor([3.0, 4.0, 0.0])  # norm^2 = 25
        p2.grad = torch.tensor([0.0, 12.0])  # total norm = sqrt(25 + 144) = 13.0

        pre_norm = target.clip_grad_norm_([p1, p2], max_norm=2.6, eps=1e-6)
        self.assertAlmostEqual(pre_norm, 13.0, places=5)

        post_norm = math.sqrt(p1.grad.pow(2).sum().item() + p2.grad.pow(2).sum().item())
        self.assertAlmostEqual(post_norm, 2.6, places=4)

        # Should not scale when below max_norm
        p3 = torch.nn.Parameter(torch.zeros(2))
        p3.grad = torch.tensor([0.3, 0.4])
        norm3 = target.clip_grad_norm_([p3], max_norm=1.0)
        self.assertAlmostEqual(norm3, 0.5, places=5)
        self.assertTrue(torch.allclose(p3.grad, torch.tensor([0.3, 0.4])))

    def test_sampling_greedy_topk_topp_and_validation(self) -> None:
        logits = torch.tensor([4.0, 3.0, 0.5, -2.0, -5.0])
        with self.assertRaises(ValueError):
            target.sample_next_token(logits, temperature=-0.1)

        # Greedy (temperature=0.0) must never divide by zero and always return index 0
        for _ in range(5):
            self.assertEqual(target.sample_next_token(logits, temperature=0.0), 0)

        # Top-k=2 must only sample from {0, 1}
        gen = torch.Generator().manual_seed(123)
        topk_samples = {target.sample_next_token(logits, temperature=1.5, top_k=2, generator=gen) for _ in range(60)}
        self.assertTrue(topk_samples.issubset({0, 1}))
        self.assertEqual(topk_samples, {0, 1})

        # Top-p=0.55 on probs where p[0] > 0.70 must keep only token 0
        gen2 = torch.Generator().manual_seed(456)
        topp_samples = {target.sample_next_token(logits, temperature=1.0, top_p=0.55, generator=gen2) for _ in range(30)}
        self.assertEqual(topp_samples, {0})

    def test_mini_lm_training_converges_on_structured_corpus(self) -> None:
        corpus = "red blue green yellow. " * 25
        res = target.train_mini_lm(
            corpus,
            steps=100,
            seq_len=16,
            batch_size=12,
            d_model=32,
            n_heads=4,
            n_layers=2,
            max_lr=6e-3,
            seed=42,
        )
        self.assertEqual(len(res["loss_history"]), 100)
        self.assertLess(res["final_loss"], res["initial_loss"] * 0.35)
        self.assertLess(res["final_loss"], 0.6)

        # Greedy continuation should follow the learned pattern
        out = target.generate_text(
            res["model"], res["stoi"], res["itos"], prompt="red blue ", max_new_tokens=12, temperature=0.0
        )
        self.assertTrue(out.startswith("red blue green"))

    def test_bpe_and_modern_transformer_end_to_end(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        try:
            module = target.__name__
            stage = "00b-llm-from-scratch"
            bpe = importlib.import_module(f"{stage}.bpe-tokenizer.labs.{module}").ByteLevelBPE
            lm = importlib.import_module(f"{stage}.modern-transformer.labs.{module}").ModernTransformerLM
        finally:
            sys.path.pop(0)
        train = "red green blue red green blue. " * 12
        valid = "blue green red. 一个新句子"
        tok = bpe()
        torch.manual_seed(17)
        res = target.train_bpe_lm(tok, lm, train, valid, "red green blue. red green blue.",
                                  steps=40, seq_len=8, max_new_tokens=10)
        reference = bpe()
        reference.train(train, vocab_size=264)
        self.assertEqual(tok.merges, reference.merges)
        self.assertIsInstance(res["model"], lm)
        self.assertLess(sum(res["train_losses"][-5:]), sum(res["train_losses"][:5]))
        prefix = tok.encode("red green blue. red green blue.")
        self.assertEqual(res["generated_ids"][:len(prefix)], prefix)
        self.assertEqual(len(res["generated_ids"]), len(prefix) + 10)
        self.assertEqual(tok.decode(res["generated_ids"]), res["text"])
        ids = torch.tensor(tok.encode(valid))
        with torch.no_grad():
            nll = 0.0
            for i in range(len(ids) - 1):
                context = ids[i - i % 8:i + 1].unsqueeze(0)
                probs = res["model"](context)[0, -1].log_softmax(-1)
                nll -= probs[ids[i + 1]].item()
        self.assertAlmostEqual(res["validation_loss"], nll / (len(ids) - 1), places=4)

    def test_generate_text_crops_beyond_block_size(self) -> None:
        corpus = "abcde " * 20
        res = target.train_mini_lm(corpus, steps=20, seq_len=8, batch_size=8, d_model=16, n_heads=2, n_layers=1)
        # Prompt + max_new_tokens = 25 > block_size=8 -> must crop cleanly without error
        out = target.generate_text(
            res["model"],
            res["stoi"],
            res["itos"],
            prompt="abcde",
            max_new_tokens=20,
            temperature=0.8,
            top_k=3,
            top_p=0.9,
            seed=7,
        )
        self.assertEqual(len(out), 25)
        self.assertTrue(out.startswith("abcde"))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for mini-llm-train-gen.

Demonstrates two notorious LLM training & decoding bugs:
  1. Dividing logits / temperature when temperature == 0.0 causes ZeroDivisionError / NaN.
  2. Forgetting the +1 shift on targets (y = x identity leak) makes loss drop to ~0
     while autoregressive generation collapses into repeating the last prompt character.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
from solution import TinyCausalLM, generate_text, sample_next_token


def buggy_sample_divide_by_temp(logits: torch.Tensor, temperature: float) -> int:
    # BUG: no guard for temperature == 0.0
    scaled = logits / temperature
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def main() -> int:
    print("=== Bug 1: temperature=0.0 Division-by-Zero / NaN Crash ===")
    logits = torch.tensor([2.5, 1.0, -0.5])
    try:
        _ = buggy_sample_divide_by_temp(logits, temperature=0.0)
    except Exception as exc:
        print(f"  [BUGGY] logits / 0.0 -> {type(exc).__name__}: {exc}")
    ok_tok = sample_next_token(logits, temperature=0.0)
    print(f"  [FIXED] sample_next_token(temperature=0.0) -> deterministic argmax token={ok_tok}")

    print("\n=== Bug 2: Unshifted Targets (y = x Identity Leak) ===")
    torch.manual_seed(0)
    corpus = "alpha beta gamma. " * 20
    chars = sorted(set(corpus))
    stoi, itos = {c: i for i, c in enumerate(chars)}, {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)

    # Train a buggy model with y = x (NO +1 shift!)
    model_bug = TinyCausalLM(vocab_size=len(chars), d_model=24, n_heads=4, n_layers=1, block_size=12)
    opt = torch.optim.AdamW(model_bug.parameters(), lr=1e-2)
    for _ in range(60):
        ix = torch.randint(0, len(data) - 13, (12,))
        x = torch.stack([data[i : i + 12] for i in ix])
        y_bug = x  # BUG: forgot +1 shift!
        loss_bug = F.cross_entropy(model_bug(x).view(-1, len(chars)), y_bug.view(-1))
        opt.zero_grad(set_to_none=True)
        loss_bug.backward()
        opt.step()

    bug_gen = generate_text(model_bug, stoi, itos, prompt="alpha", max_new_tokens=12, temperature=0.0)
    print(
        f"  [BUGGY] y = x (no shift): final_loss={loss_bug.item():.4f} (looks great!) "
        f"| greedy generation={bug_gen!r} (repeats last char forever!)"
    )

    # Compare with properly shifted y = x[1:]
    torch.manual_seed(0)
    model_ok = TinyCausalLM(vocab_size=len(chars), d_model=24, n_heads=4, n_layers=1, block_size=12)
    opt_ok = torch.optim.AdamW(model_ok.parameters(), lr=1e-2)
    for _ in range(80):
        ix = torch.randint(0, len(data) - 13, (12,))
        x = torch.stack([data[i : i + 12] for i in ix])
        y_ok = torch.stack([data[i + 1 : i + 13] for i in ix])  # FIXED: +1 shift
        loss_ok = F.cross_entropy(model_ok(x).view(-1, len(chars)), y_ok.view(-1))
        opt_ok.zero_grad(set_to_none=True)
        loss_ok.backward()
        opt_ok.step()

    ok_gen = generate_text(model_ok, stoi, itos, prompt="alpha", max_new_tokens=12, temperature=0.0)
    print(
        f"  [FIXED] y = x[1:] shift : final_loss={loss_ok.item():.4f} "
        f"| greedy generation={ok_gen!r} (learns real continuation!)"
    )

    print("\n[DRILL OK] Observed temperature=0 division bug and identity-leak target shift bug.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Mini-LLM Training Loop, LR Schedule, Grad Clipping & Sampling."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TinyBlock(nn.Module):
    """Compact Pre-Norm causal Transformer block."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyCausalLM(nn.Module):
    """Self-contained tiny causal LM for fast Tier-0 CPU training & generation."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([_TinyBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.block_size}.")
        pos = torch.arange(seq_len, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def cosine_lr_schedule(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup -> cosine decay -> min_lr floor."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step / warmup_steps)
    if step >= max_steps or max_steps <= warmup_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def clip_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    eps: float = 1e-6,
) -> float:
    """Clip global L2 norm of gradients in-place and return pre-clip norm."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = sum(g.detach().float().pow(2).sum().item() for g in grads)
    total_norm = math.sqrt(total_sq)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)
    return total_norm


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single token ID using greedy (T=0), temperature, top-k, and/or top-p."""
    if logits.ndim != 1:
        raise ValueError(f"logits must be 1D, got shape {tuple(logits.shape)}.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}.")

    if temperature == 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits.detach().float() / temperature

    if top_k is not None and top_k < scaled.numel():
        kth_val = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < kth_val, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) >= top_p
        remove_mask[0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        sampled_sorted_pos = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        return int(sorted_indices[sampled_sorted_pos].item())

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def train_mini_lm(
    corpus: str,
    steps: int = 120,
    seq_len: int = 16,
    batch_size: int = 12,
    d_model: int = 32,
    n_heads: int = 4,
    n_layers: int = 2,
    max_lr: float = 5e-3,
    seed: int = 42,
) -> dict:
    """Train TinyCausalLM end-to-end on CPU with AdamW, cosine LR, and gradient clipping."""
    if len(corpus) <= seq_len + 1:
        raise ValueError("corpus must be longer than seq_len + 1.")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    chars = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

    model = TinyCausalLM(
        vocab_size=len(chars),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        block_size=seq_len,
    )

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=max_lr,
        betas=(0.9, 0.95),
    )

    warmup_steps = max(1, steps // 10)
    min_lr = max_lr * 0.1
    loss_history: list[float] = []

    model.train()
    for step in range(steps):
        lr = cosine_lr_schedule(step + 1, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup_steps, max_steps=steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=gen)
        x = torch.stack([data[i : i + seq_len] for i in ix])
        y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix])

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        loss_history.append(float(loss.item()))

    return {
        "model": model,
        "stoi": stoi,
        "itos": itos,
        "loss_history": loss_history,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
    }


def generate_text(
    model: TinyCausalLM,
    stoi: dict[str, int],
    itos: dict[int, str],
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 42,
) -> str:
    """Autoregressively generate text from `prompt`, cropping to `model.block_size`."""
    if not prompt:
        raise ValueError("prompt must be non-empty.")
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    tokens = [stoi[ch] for ch in prompt]

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            ctx = tokens[-model.block_size :]
            idx = torch.tensor([ctx], dtype=torch.long)
            logits = model(idx)[0, -1, :]
            next_id = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=gen,
            )
            tokens.append(next_id)

    return "".join(itos[i] for i in tokens)


def train_bpe_lm(tokenizer, model_type, train_text, valid_text, prompt, *,
                 steps=30, seq_len=12, max_new_tokens=6):
    """Train and evaluate a small causal LM using the preceding lessons' components."""
    if steps < 1 or seq_len < 1 or max_new_tokens < 0:
        raise ValueError("Invalid training or generation length")
    tokenizer.train(train_text, vocab_size=264)
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    valid_ids = torch.tensor(tokenizer.encode(valid_text), dtype=torch.long)
    generated = tokenizer.encode(prompt)
    if len(train_ids) <= seq_len or len(valid_ids) < 2 or not generated:
        raise ValueError("Need a training window, a validation target, and a prompt")
    model = model_type(vocab_size=len(tokenizer.vocab), d_model=24, n_layers=1,
                       n_heads=4, n_kv_heads=2, max_seq_len=seq_len)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    losses = []
    for _ in range(steps):
        starts = torch.randint(len(train_ids) - seq_len, (4,))
        indices = starts[:, None] + torch.arange(seq_len)
        logits = model(train_ids[indices])
        loss = F.cross_entropy(logits.flatten(0, 1), train_ids[indices + 1].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    with torch.inference_mode():
        total_nll = 0.0
        for start in range(0, len(valid_ids) - 1, seq_len):
            window = valid_ids[start:start + seq_len + 1]
            logits = model(window[:-1].unsqueeze(0))[0]
            total_nll += F.cross_entropy(logits, window[1:], reduction="sum").item()
        for _ in range(max_new_tokens):
            context = torch.tensor(generated[-seq_len:]).unsqueeze(0)
            generated.append(sample_next_token(model(context)[0, -1], temperature=0.0))
    return {"model": model, "train_losses": losses, "validation_loss": total_nll / (len(valid_ids) - 1),
            "generated_ids": generated, "text": tokenizer.decode(generated)}
```

</details>
