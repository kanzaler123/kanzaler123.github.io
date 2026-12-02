---
noteTitle: 动手实验代码
order: 1
---

# 语法受限解码引擎 · 动手实验代码

## Lab · 极简 JSON Grammar FSM 语法受限解码 + Jump-Forward (`constrained-decoding`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **Red→Green 练法**：
  1. 先运行 `python scripts/run-labs.py --node constrained-decoding` 确认红灯（`TODO`）；
  2. 打开 `exercise.py`，补全离线状态掩码预编译、`apply_logits_mask`、`step`、`jump_forward` 以及两种受限解码驱动函数；
  3. 反复运行 `python scripts/run-labs.py --node constrained-decoding` 直到全部测试转绿；
  4. 运行故障注入演练 `python scripts/run-labs.py --node constrained-decoding --mode bugs`，观察无掩码幻觉、用 `0.0` 误掩码负值 Logits 以及缺失 `<EOS>` 停机态的真实失效模式；
  5. 参考实现位于 `solution.py`。

## 实验目标
1. 离线预编译每个 FSM 状态对应的合法词表位图掩码（对应 XGrammar 词表预处理思路）。
2. 在对抗性测试（非法 Token `JUNK` 拥有全场最高 Logit = `99.0`）下，验证掩码精确置 `-inf` 并 100% 输出合法 JSON。
3. 实现 SGLang 风格的 `jump_forward()` 确定性快进，将 10 步逐 Token 解码压缩至仅需 **2 次**模型前向决策（`BOOL` 与 `DIGIT`）。

## `exercise.py`

```python
"""Stage 5 Lab (Exercise): Grammar-Constrained Decoding FSM + Jump-Forward.

Complete all TODO methods/functions below so `test_correctness.py` passes!
Run:
    python scripts/run-labs.py --node constrained-decoding
"""

from __future__ import annotations

import math


class TinyJsonObjectFSM:
    """Minimal deterministic FSM enforcing `{"ok": true|false, "code": <digit>}`."""

    TRANSITIONS: dict[str, dict[str, str]] = {
        "START": {"{": "KEY1"},
        "KEY1": {'"ok"': "COLON1"},
        "COLON1": {":": "BOOL"},
        "BOOL": {"true": "COMMA", "false": "COMMA"},
        "COMMA": {",": "KEY2"},
        "KEY2": {'"code"': "COLON2"},
        "COLON2": {":": "DIGIT"},
        "DIGIT": {"0": "END_BRACE", "1": "END_BRACE", "2": "END_BRACE"},
        "END_BRACE": {"}": "DONE"},
        "DONE": {"<EOS>": "DONE"},
    }

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = vocab
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.state = "START"
        # TODO: precompile `self.state_masks: dict[str, list[bool]]`
        # Mapping each state name in `self.TRANSITIONS` to a boolean list of length `len(vocab)`
        # where mask[i] is True iff `vocab[i]` is an allowed outgoing token from that state.
        self.state_masks: dict[str, list[bool]] = {}
        raise NotImplementedError("TODO: precompile per-state vocab bitmasks in __init__")

    def apply_logits_mask(self, logits: list[float]) -> list[float]:
        """Mask out illegal tokens for the current state by setting them strictly to `-math.inf`.

        Raise `ValueError` if `len(logits) != len(self.vocab)`.
        """
        raise NotImplementedError("TODO: implement apply_logits_mask")

    def step(self, token_id: int) -> str:
        """Validate `vocab[token_id]` is legal in `self.state`, transition, and return the token.

        Raise `ValueError` if `token_id` is out of range or illegal in the current state.
        """
        raise NotImplementedError("TODO: implement FSM state transition step")

    def jump_forward(self) -> list[str]:
        """Fast-forward along deterministic single-edge transitions (SGLang Compressed FSM).

        Requirements:
        - While `self.state != "DONE"` and `len(self.TRANSITIONS[self.state]) == 1`:
          - Check that the single legal token exists in `self.token_to_id`; if not, stop.
          - Advance `self.state` and append the emitted token to the jumped list.
        - Return the list of deterministically jumped tokens (without invoking the model).
        """
        raise NotImplementedError("TODO: implement deterministic jump_forward fast-forwarding")


def constrained_greedy_decode(vocab: list[str], step_logits: list[list[float]]) -> str:
    """Decode step-by-step using `TinyJsonObjectFSM`, selecting argmax after masking.

    Stop when `<EOS>` is emitted (do not append `<EOS>` to the output string).
    """
    raise NotImplementedError("TODO: implement constrained_greedy_decode")


def constrained_jump_forward_decode(
    vocab: list[str], step_logits: list[list[float]]
) -> tuple[str, int]:
    """Decode using `jump_forward()` before each branching model step.

    Requirements:
    - Maintain `emitted: list[str]`, `model_steps = 0`, and `logit_iter = iter(step_logits)`.
    - Loop until `fsm.state == "DONE"`:
      1. First call `emitted.extend(fsm.jump_forward())`.
      2. If `fsm.state == "DONE"`, break (no extra model step needed!).
      3. Pull the next raw logits row from `logit_iter`, mask with `fsm.apply_logits_mask`,
         pick argmax `best_id`, advance with `fsm.step(best_id)`, increment `model_steps`,
         and append token unless it is `<EOS>`.
    - Return `("".join(emitted), model_steps)`.
    """
    raise NotImplementedError("TODO: implement constrained_jump_forward_decode")
```

## `test_correctness.py`

```python
import importlib
import json
import math
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

TARGET = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
TinyJsonObjectFSM = TARGET.TinyJsonObjectFSM
constrained_greedy_decode = TARGET.constrained_greedy_decode
constrained_jump_forward_decode = TARGET.constrained_jump_forward_decode


class TestConstrainedDecodingFSM(unittest.TestCase):
    VOCAB = ["{", "}", ":", ",", '"ok"', '"code"', "true", "false", "0", "1", "2", "JUNK", "<EOS>"]

    def test_masks_invalid_high_logit_tokens_and_guarantees_valid_json(self):
        adversarial_logits = []
        for _ in range(10):
            row = [0.1] * len(self.VOCAB)
            row[11] = 99.0  # JUNK would win without grammar mask
            row[6] = 2.0    # prefer 'true'
            row[10] = 3.0   # prefer '2'
            adversarial_logits.append(row)

        out_str = constrained_greedy_decode(self.VOCAB, adversarial_logits)
        parsed = json.loads(out_str)
        self.assertEqual(parsed, {"ok": True, "code": 2})

    def test_mask_sets_disallowed_tokens_to_neg_inf(self):
        vocab = ["{", "JUNK"]
        fsm = TinyJsonObjectFSM(vocab)
        masked = fsm.apply_logits_mask([-5.0, 10.0])
        self.assertEqual(masked[0], -5.0)
        self.assertTrue(math.isinf(masked[1]) and masked[1] < 0)

    def test_illegal_step_raises_value_error(self):
        fsm = TinyJsonObjectFSM(self.VOCAB)
        with self.assertRaises(ValueError):
            fsm.step(self.VOCAB.index("JUNK"))

    def test_jump_forward_skips_deterministic_chains_to_two_model_steps(self):
        # Only 2 branching decisions exist: BOOL ('false') and DIGIT ('0')!
        branch_logits = []
        row_bool = [-2.0] * len(self.VOCAB)
        row_bool[11] = 99.0  # JUNK must still be masked out
        row_bool[7] = -0.5   # 'false' > 'true' even with negative logits!
        branch_logits.append(row_bool)

        row_digit = [-2.0] * len(self.VOCAB)
        row_digit[11] = 99.0
        row_digit[8] = -0.1  # '0' wins
        branch_logits.append(row_digit)

        out_str, model_steps = constrained_jump_forward_decode(self.VOCAB, branch_logits)
        self.assertEqual(json.loads(out_str), {"ok": False, "code": 0})
        self.assertEqual(model_steps, 2)

    def test_negative_logits_still_select_valid_token_not_masked(self):
        rows = []
        for _ in range(10):
            row = [-10.0] * len(self.VOCAB)
            row[11] = -0.1  # JUNK has less-negative logit, MUST still be masked to -inf
            row[7] = -3.0   # false
            row[9] = -4.0   # 1
            rows.append(row)
        out_str = constrained_greedy_decode(self.VOCAB, rows)
        self.assertEqual(json.loads(out_str), {"ok": False, "code": 1})


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 5 Fault-Injection Drills (`constrained-decoding`).

Demonstrates 3 real Constrained Decoding production failure modes against `solution.py`:
  1. Unconstrained greedy decoding under adversarial logit emits broken JSON (`JUNK...`).
  2. Masking illegal logits to `0.0` instead of `-math.inf` fails whenever all legal logits are negative!
  3. Step count comparison: normal decoding (10 GPU forwards) vs Jump-Forward (2 GPU forwards).
"""

from __future__ import annotations

import json
from solution import (
    TinyJsonObjectFSM,
    constrained_greedy_decode,
    constrained_jump_forward_decode,
)

VOCAB = ["{", "}", ":", ",", '"ok"', '"code"', "true", "false", "0", "1", "2", "JUNK", "<EOS>"]


def drill_1_unconstrained_hallucination() -> None:
    row = [0.1] * len(VOCAB)
    row[11] = 99.0  # JUNK
    row[6] = 2.0
    row[10] = 3.0
    unconstrained = "".join(VOCAB[max(range(len(row)), key=lambda i: row[i])] for _ in range(5))
    failed_parse = False
    try:
        json.loads(unconstrained)
    except json.JSONDecodeError:
        failed_parse = True
    assert failed_parse
    constrained = constrained_greedy_decode(VOCAB, [row] * 10)
    assert json.loads(constrained) == {"ok": True, "code": 2}
    print(f"[BUG 1 REPRODUCED] Unconstrained -> {unconstrained!r} (JSONDecodeError); Constrained -> {constrained}")


def drill_2_zero_mask_breaks_negative_logits() -> None:
    fsm = TinyJsonObjectFSM(VOCAB)
    logits = [-5.0] * len(VOCAB)
    logits[0] = -2.0  # legal '{' has negative logit
    # Buggy mask sets illegal tokens to 0.0 instead of -inf!
    buggy_masked = [val if ok else 0.0 for val, ok in zip(logits, fsm.state_masks["START"])]
    buggy_pick = VOCAB[max(range(len(buggy_masked)), key=lambda i: buggy_masked[i])]
    good_masked = fsm.apply_logits_mask(logits)
    good_pick = VOCAB[max(range(len(good_masked)), key=lambda i: good_masked[i])]
    assert buggy_pick != "{" and good_pick == "{"
    print(
        f"[BUG 2 REPRODUCED] Zero-mask bug on negative logits picked illegal {buggy_pick!r} (0.0 > -2.0); "
        f"-inf mask correctly picked {good_pick!r}"
    )


def drill_3_jump_forward_speedup() -> None:
    row = [-1.0] * len(VOCAB)
    row[11] = 50.0
    row[6] = 2.0
    row[10] = 3.0
    out_normal = constrained_greedy_decode(VOCAB, [row] * 10)
    out_jf, jf_steps = constrained_jump_forward_decode(VOCAB, [row, row])
    assert out_normal == out_jf and jf_steps == 2
    print(f"[INFO DRILL 3] Jump-Forward produced identical JSON {out_jf} in {jf_steps} GPU steps (vs 10 normal steps, 5.0x fewer forwards)")


if __name__ == "__main__":
    drill_1_unconstrained_hallucination()
    drill_2_zero_mask_breaks_negative_logits()
    drill_3_jump_forward_speedup()
    print("All 3 Constrained Decoding fault-injection drills verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 5 Lab (Solution): Grammar-Constrained Decoding FSM + Jump-Forward."""

from __future__ import annotations

import math


class TinyJsonObjectFSM:
    """Minimal deterministic FSM enforcing `{"ok": true|false, "code": <digit>}`."""

    TRANSITIONS: dict[str, dict[str, str]] = {
        "START": {"{": "KEY1"},
        "KEY1": {'"ok"': "COLON1"},
        "COLON1": {":": "BOOL"},
        "BOOL": {"true": "COMMA", "false": "COMMA"},
        "COMMA": {",": "KEY2"},
        "KEY2": {'"code"': "COLON2"},
        "COLON2": {":": "DIGIT"},
        "DIGIT": {"0": "END_BRACE", "1": "END_BRACE", "2": "END_BRACE"},
        "END_BRACE": {"}": "DONE"},
        "DONE": {"<EOS>": "DONE"},
    }

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = vocab
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.state = "START"
        self.state_masks: dict[str, list[bool]] = {}
        for st, edges in self.TRANSITIONS.items():
            allowed = set(edges.keys())
            self.state_masks[st] = [tok in allowed for tok in vocab]

    def apply_logits_mask(self, logits: list[float]) -> list[float]:
        if len(logits) != len(self.vocab):
            raise ValueError(f"Expected {len(self.vocab)} logits, got {len(logits)}")
        mask = self.state_masks[self.state]
        return [val if ok else -math.inf for val, ok in zip(logits, mask)]

    def step(self, token_id: int) -> str:
        if token_id < 0 or token_id >= len(self.vocab):
            raise ValueError(f"Token id {token_id} out of range")
        tok = self.vocab[token_id]
        edges = self.TRANSITIONS[self.state]
        if tok not in edges:
            raise ValueError(f"Illegal token {tok!r} in state {self.state}")
        self.state = edges[tok]
        return tok

    def jump_forward(self) -> list[str]:
        jumped: list[str] = []
        while self.state != "DONE":
            edges = self.TRANSITIONS[self.state]
            if len(edges) != 1:
                break
            tok, nxt = next(iter(edges.items()))
            if tok not in self.token_to_id:
                break
            jumped.append(tok)
            self.state = nxt
        return jumped


def constrained_greedy_decode(vocab: list[str], step_logits: list[list[float]]) -> str:
    fsm = TinyJsonObjectFSM(vocab)
    emitted: list[str] = []
    for raw_logits in step_logits:
        masked = fsm.apply_logits_mask(raw_logits)
        best_id = max(range(len(masked)), key=lambda i: masked[i])
        tok = fsm.step(best_id)
        if tok == "<EOS>":
            break
        emitted.append(tok)
    return "".join(emitted)


def constrained_jump_forward_decode(
    vocab: list[str], step_logits: list[list[float]]
) -> tuple[str, int]:
    fsm = TinyJsonObjectFSM(vocab)
    emitted: list[str] = []
    model_steps = 0
    logit_iter = iter(step_logits)
    while fsm.state != "DONE":
        emitted.extend(fsm.jump_forward())
        if fsm.state == "DONE":
            break
        raw_logits = next(logit_iter)
        masked = fsm.apply_logits_mask(raw_logits)
        best_id = max(range(len(masked)), key=lambda i: masked[i])
        tok = fsm.step(best_id)
        model_steps += 1
        if tok == "<EOS>":
            break
        emitted.append(tok)
    return "".join(emitted), model_steps
```

</details>
