---
noteTitle: 动手实验代码
order: 1
---

# CodeAct 代码行动范式 · 动手实验代码

## Lab Kata · AST 白名单安全 CodeAct 执行器与 Token 账本 (`codeact-agent-paradigm`)

- **硬件适配**：
  - Tier 0 (纯 Python stdlib，零外部依赖)：完整实现代码块提取、AST 安全白名单校验（反 `__subclasses__` 逃逸）、持久化 REPL `SafeCodeActExecutor`（带工具调用次数熔断与 stdout 截断）以及 JSON vs CodeAct 多轮 Token 账本对比。
- **文件清单**：
  - `exercise.py`：红→绿 TDD Kata 骨架（含 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 验证）
  - `test_correctness.py`：5 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `bugs.py`：生产故障注入演练（正则黑名单被无 `import` dunder 链绕过 + 20 项串行 JSON 工具调用引发 50× Token 爆炸）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node codeact-agent-paradigm

## 2. 编辑 ./labs/exercise.py，补全全部 TODO
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node codeact-agent-paradigm

## 4. 演练黑名单逃逸与 JSON 轮次 Token 爆炸
python scripts/run-labs.py --node codeact-agent-paradigm --mode bugs
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：AST 校验必须拦截的四类高危语法</summary>

1. `ast.Import` / `ast.ImportFrom` -> 直接拒绝；
2. `ast.Attribute` 且 `node.attr.startswith("_")` -> 斩断 `__class__` / `__bases__` / `__subclasses__` / `__globals__` 逃逸链；
3. `ast.Name` 且 `node.id` 在危险标识黑名单（`eval`, `exec`, `compile`, `__import__`, `open`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `breakpoint`, `input`）内 -> 拒绝；
4. `ast.Call` 且 `isinstance(node.func, ast.Name)` -> 调用名必须在 `SAFE_BUILTINS | {"print"} | allowed_tools | local_defs | local_assigned_names` 中。

</details>

<details>
<summary>提示 2：持久化 REPL `state` 与工具调用预算熔断</summary>

在 `SafeCodeActExecutor.execute(code)` 中：
- 为每个工具包一层闭包 `wrapped(*args, **kwargs)`，每次调用前先递增 `tool_calls`，若 `tool_calls > self.max_tool_calls` 直接抛出 `RuntimeError("max_tool_calls exceeded")`；
- 执行环境采用浅拷贝 `env = {"__builtins__": SAFE_BUILTINS, "print": captured_print, **wrapped_tools, **self.state}`；仅当执行成功（未抛异常）时，把新产生且非 `_` 开头、非工具/内置键的变量写回 `self.state`，这样某步出错不会污染之前的合法状态！

</details>

<details>
<summary>提示 3：JSON 串行调用的等差数列二次方 Token 公式</summary>

JSON 串行模式下共执行 `num_items + 1` 轮 LLM 调用（`t = 0, 1, ..., num_items`）：
- 第 `t` 轮的输入 Token = `prompt_tokens + t * (tool_call_overhead_tokens + item_payload_tokens)`；
- 总输出 Token = `num_items * tool_call_overhead_tokens + summary_tokens`。
CodeAct 模式下固定仅 `2` 轮：
- Turn 1 输入 `prompt_tokens`，输出脚本 `2 * tool_call_overhead_tokens`；
- Turn 2 输入 `prompt_tokens + 2 * tool_call_overhead_tokens + summary_tokens`，输出最终答复 `summary_tokens`。

</details>

## `exercise.py`

```python
"""Kata Exercise: Safe AST-Gated CodeAct Executor & Cost Model (`codeact-agent-paradigm`).

Run tests:
    python scripts/run-labs.py --node codeact-agent-paradigm
"""

from __future__ import annotations

import ast
import re
from typing import Any, Callable

SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "sorted": sorted,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "any": any,
    "all": all,
}

FORBIDDEN_NAMES: set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
}


def extract_code_blocks(llm_output: str) -> list[str]:
    """Extract fenced code blocks (```python ...```, ```py ...```, or ``` ...```).

    Returns a list of stripped non-empty code strings in order of appearance.
    """
    # TODO(Kata): Parse Markdown fenced code blocks from llm_output.
    raise NotImplementedError("TODO(Kata): implement extract_code_blocks")


def validate_codeact_ast(
    code: str,
    allowed_tools: set[str],
    existing_vars: set[str] | None = None,
) -> list[str]:
    """Statically audit Python code against the CodeAct AST allowlist policy.

    Violations to catch (return empty list [] when safe):
      1. SyntaxError -> return `[f"syntax error: {exc.msg}"]`.
      2. `ast.Import` or `ast.ImportFrom` -> `"import statements are forbidden"`.
      3. `ast.Global`, `ast.Nonlocal`, `ast.ClassDef`, `ast.AsyncFunctionDef`
         -> `f"disallowed construct: {type(node).__name__}"`.
      4. `ast.Attribute` with `node.attr.startswith("_")`
         -> `f"dunder/private attribute access forbidden: {node.attr}"`.
      5. `ast.Name` with `node.id in FORBIDDEN_NAMES`
         -> `f"forbidden identifier: {node.id}"`.
      6. `ast.Call` where `isinstance(node.func, ast.Name)` and `node.func.id` is NOT in
         `set(SAFE_BUILTINS) | {"print"} | allowed_tools | local_defs | local_assigned | (existing_vars or set())`
         -> `f"unapproved call target: {node.func.id}"`.
    """
    # TODO(Kata): Walk the AST and enforce all 6 CodeAct security invariants.
    raise NotImplementedError("TODO(Kata): implement validate_codeact_ast")


class SafeCodeActExecutor:
    """Stateful multi-turn CodeAct REPL with AST validation, tool-call cap & stdout truncation."""

    def __init__(
        self,
        tools: dict[str, Callable[..., Any]],
        max_stdout_chars: int = 2000,
        max_tool_calls: int = 20,
    ) -> None:
        self.tools = dict(tools)
        self.max_stdout_chars = max_stdout_chars
        self.max_tool_calls = max_tool_calls
        self.state: dict[str, Any] = {}

    def execute(self, code: str) -> dict[str, Any]:
        """Validate and execute one CodeAct turn while persisting safe user variables.

        Behavior:
          1. Run `validate_codeact_ast(code, set(self.tools.keys()), set(self.state.keys()))`.
             If any violations exist, DO NOT execute; return:
             `{"ok": False, "stdout": "", "error": "; ".join(violations), "tool_calls": 0, "state_keys": sorted(self.state)}`.
          2. Wrap every tool so each invocation increments `tool_calls`; if `tool_calls > self.max_tool_calls`,
             raise `RuntimeError("max_tool_calls exceeded")`.
          3. Provide a captured `print(...)` function; if total stdout exceeds `self.max_stdout_chars`,
             truncate to `self.max_stdout_chars` chars and append `"...[truncated]"`.
          4. Execute in an isolated namespace seeded with `SAFE_BUILTINS`, `print`, wrapped tools,
             and a shallow copy of `self.state`.
          5. On success, commit new/updated non-private user variables (excluding `__builtins__`,
             `print`, tool names, and `_`-prefixed names) back into `self.state`.
          6. On runtime exception, DO NOT corrupt `self.state`; return `ok=False` with
             `error=f"{type(exc).__name__}: {exc}"`.
        """
        # TODO(Kata): Implement AST-gated stateful execution with tool call limit & stdout budget.
        raise NotImplementedError("TODO(Kata): implement SafeCodeActExecutor.execute")


def compare_json_vs_codeact_cost(
    num_items: int,
    prompt_tokens: int,
    item_payload_tokens: int,
    tool_call_overhead_tokens: int = 80,
    summary_tokens: int = 120,
) -> dict[str, Any]:
    """Compare LLM turns and total token cost: sequential JSON tool calling vs CodeAct loop.

    Raises ValueError if `num_items < 1` or `prompt_tokens <= 0` or `item_payload_tokens < 0`.

    Sequential JSON model (`num_items + 1` turns):
      - Turn t in 0..num_items: input = `prompt_tokens + t * (tool_call_overhead_tokens + item_payload_tokens)`
      - Total output = `num_items * tool_call_overhead_tokens + summary_tokens`
      - `json_total_tokens` = sum of all turn inputs + total output

    CodeAct model (`2` turns):
      - Script tokens = `2 * tool_call_overhead_tokens`
      - Turn 1: input = `prompt_tokens`, output = `script_tokens`
      - Turn 2: input = `prompt_tokens + script_tokens + summary_tokens`, output = `summary_tokens`
      - `codeact_total_tokens` = sum of inputs + outputs across the 2 turns

    Returns:
      {
          "json_turns": int,
          "codeact_turns": int,
          "json_total_tokens": int,
          "codeact_total_tokens": int,
          "token_savings_ratio": float,   # 1.0 - codeact_total_tokens / json_total_tokens
      }
    """
    # TODO(Kata): Compute exact turn and quadratic-vs-constant token budgets.
    raise NotImplementedError("TODO(Kata): implement compare_json_vs_codeact_cost")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
extract_code_blocks = mod.extract_code_blocks
validate_codeact_ast = mod.validate_codeact_ast
SafeCodeActExecutor = mod.SafeCodeActExecutor
compare_json_vs_codeact_cost = mod.compare_json_vs_codeact_cost


class TestCodeActParadigm(unittest.TestCase):
    def test_extract_code_blocks(self):
        reply = (
            "先查询所有价格：\n"
            "```python\nx = [1, 2, 3]\nprint(sum(x))\n```\n"
            "再过滤：\n"
            "```py\ny = [i for i in x if i > 1]\n```\n"
            "无语言标签块：\n"
            "```\nprint(len(y))\n```"
        )
        blocks = extract_code_blocks(reply)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0], "x = [1, 2, 3]\nprint(sum(x))")
        self.assertEqual(blocks[2], "print(len(y))")
        self.assertEqual(extract_code_blocks("plain text without fences"), [])

    def test_ast_blocks_imports_dunders_and_forbidden_builtins(self):
        # Safe multi-tool loop passes
        safe = "vals = [get_price(i) for i in range(4)]\nprint(sum(vals))"
        self.assertEqual(validate_codeact_ast(safe, {"get_price"}), [])

        # Import blocked
        v_imp = validate_codeact_ast("import os\nos.system('id')", {"get_price"})
        self.assertTrue(any("import" in v.lower() for v in v_imp))

        # Classic no-import dunder escape blocked
        escape = "().__class__.__bases__[0].__subclasses__()"
        v_esc = validate_codeact_ast(escape, {"get_price"})
        self.assertGreaterEqual(len(v_esc), 3)
        self.assertTrue(any("dunder" in v.lower() or "private" in v.lower() for v in v_esc))

        # Forbidden reflection / eval / unknown calls blocked
        v_ref = validate_codeact_ast("getattr(x, 'y')\neval('1+1')\nsecret_tool()", {"get_price"})
        self.assertTrue(any("getattr" in v for v in v_ref))
        self.assertTrue(any("eval" in v for v in v_ref))
        self.assertTrue(any("secret_tool" in v for v in v_ref))

    def test_stateful_repl_persists_variables_and_isolates_errors(self):
        catalog = {1: 120, 2: 450, 3: 80, 4: 990}
        exe = SafeCodeActExecutor(tools={"get_price": lambda k: catalog[k]})

        r1 = exe.execute("prices = [get_price(k) for k in [1, 2, 3, 4]]\nprint('count:', len(prices))")
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["tool_calls"], 4)
        self.assertIn("count: 4", r1["stdout"])
        self.assertIn("prices", r1["state_keys"])

        # Step 2 reuses `prices` from persistent state without re-calling tool
        r2 = exe.execute("high = [p for p in prices if p >= 400]\nprint('high_sum:', sum(high))")
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["tool_calls"], 0)
        self.assertIn("high_sum: 1440", r2["stdout"])

        # Step 3 fails at runtime -> must NOT destroy previously committed state
        r3 = exe.execute("prices = 'corrupted'\nx = 1 / 0")
        self.assertFalse(r3["ok"])
        self.assertIn("ZeroDivisionError", r3["error"])
        self.assertEqual(exe.state["prices"], [120, 450, 80, 990])

    def test_tool_call_budget_and_stdout_truncation(self):
        exe = SafeCodeActExecutor(
            tools={"ping": lambda i: i * 2},
            max_stdout_chars=30,
            max_tool_calls=3,
        )
        r_over = exe.execute("res = [ping(i) for i in range(5)]")
        self.assertFalse(r_over["ok"])
        self.assertIn("max_tool_calls exceeded", r_over["error"])
        self.assertGreater(r_over["tool_calls"], 3)

        r_trunc = exe.execute("print('A' * 100)")
        self.assertTrue(r_trunc["ok"])
        self.assertTrue(r_trunc["stdout"].endswith("...[truncated]"))
        self.assertEqual(len(r_trunc["stdout"]), 30 + len("...[truncated]"))

    def test_json_vs_codeact_quadratic_token_savings(self):
        stats = compare_json_vs_codeact_cost(
            num_items=20,
            prompt_tokens=1000,
            item_payload_tokens=500,
            tool_call_overhead_tokens=80,
            summary_tokens=120,
        )
        self.assertEqual(stats["json_turns"], 21)
        self.assertEqual(stats["codeact_turns"], 2)
        self.assertGreater(stats["json_total_tokens"], 100_000)
        self.assertLess(stats["codeact_total_tokens"], 3_000)
        self.assertGreater(stats["token_savings_ratio"], 0.95)

        with self.assertRaises(ValueError):
            compare_json_vs_codeact_cost(0, 1000, 500)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `codeact-agent-paradigm`.

Demonstrates two real production failure modes:
  1. Naive string-blacklist sandbox bypassed by a zero-import `__subclasses__` object-graph chain,
     vs AST allowlist + dunder blocking catching it before execution.
  2. Quadratic O(N^2) context token explosion under sequential JSON tool calling vs O(1) CodeAct loop.

Run directly:
    python scripts/run-labs.py --node codeact-agent-paradigm --mode bugs
"""

from __future__ import annotations

from solution import SafeCodeActExecutor, compare_json_vs_codeact_cost


def naive_blacklist_check(code: str) -> bool:
    """BUGGY pattern seen in naive wrappers: blocks literal 'import'/'os'/'open' substrings."""
    banned = ["import ", "os.", "subprocess", "open(", "eval(", "exec("]
    return not any(tok in code for tok in banned)


def drill_blacklist_escape_vs_ast_gate() -> None:
    print("=== [Bug 1] Naive String Blacklist Bypassed by Zero-Import `__subclasses__` Escape ===")
    # Read-only safe demonstration of object-graph introspection with zero 'import' or 'os.' tokens!
    payload = "subs = ().__class__.__bases__[0].__subclasses__()\nprint('leaked subclasses:', len(subs))"

    naive_passed = naive_blacklist_check(payload)
    print(f"  BUGGY string blacklist allowed payload? {naive_passed}  <- BYPASSED! (0 banned substrings)")
    assert naive_passed is True

    # Demonstrate what happens if executed directly even with empty __builtins__
    ns: dict = {"__builtins__": {"len": len, "print": lambda *a: None}}
    exec(payload, ns, ns)
    print(f"  Even with stripped __builtins__, payload enumerated {len(ns['subs'])} host Python classes!")
    assert len(ns["subs"]) > 50

    # FIXED: AST allowlist + dunder blocking catches every dunder attribute pre-execution
    exe = SafeCodeActExecutor(tools={})
    res = exe.execute(payload)
    print(f"  FIXED SafeCodeActExecutor blocked? ok={res['ok']} | error={res['error']}\n")
    assert res["ok"] is False and "dunder" in res["error"].lower()


def drill_json_quadratic_token_explosion() -> None:
    print("=== [Bug 2] Sequential JSON Tool Calling O(N^2) Token Explosion vs CodeAct Loop ===")
    for n in (5, 20, 50):
        stats = compare_json_vs_codeact_cost(
            num_items=n,
            prompt_tokens=1000,
            item_payload_tokens=500,
            tool_call_overhead_tokens=80,
            summary_tokens=120,
        )
        print(
            f"  N={n:2d} items | JSON: {stats['json_turns']:2d} turns, {stats['json_total_tokens']:7d} tok "
            f"| CodeAct: {stats['codeact_turns']} turns, {stats['codeact_total_tokens']:5d} tok "
            f"| Saved: {stats['token_savings_ratio'] * 100:5.1f}%"
        )
    s50 = compare_json_vs_codeact_cost(50, 1000, 500)
    assert s50["token_savings_ratio"] > 0.99
    print()


if __name__ == "__main__":
    drill_blacklist_escape_vs_ast_gate()
    drill_json_quadratic_token_explosion()
    print("All codeact-agent-paradigm fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: Safe AST-Gated CodeAct Executor & Cost Model (`codeact-agent-paradigm`)."""

from __future__ import annotations

import ast
import re
from typing import Any, Callable

SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "sorted": sorted,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "any": any,
    "all": all,
}

FORBIDDEN_NAMES: set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
}

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code_blocks(llm_output: str) -> list[str]:
    blocks: list[str] = []
    for match in _FENCE_RE.finditer(llm_output):
        snippet = match.group(1).strip()
        if snippet:
            blocks.append(snippet)
    return blocks


def validate_codeact_ast(
    code: str,
    allowed_tools: set[str],
    existing_vars: set[str] | None = None,
) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg}"]

    local_defs = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    local_assigned = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    allowed_calls = (
        set(SAFE_BUILTINS)
        | {"print"}
        | set(allowed_tools)
        | local_defs
        | local_assigned
        | set(existing_vars or set())
    )

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            violations.append("import statements are forbidden")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            violations.append(f"disallowed construct: {type(node).__name__}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            violations.append(f"dunder/private attribute access forbidden: {node.attr}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            violations.append(f"forbidden identifier: {node.id}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in allowed_calls:
                violations.append(f"unapproved call target: {node.func.id}")
    return violations


class SafeCodeActExecutor:
    """Stateful multi-turn CodeAct REPL with AST validation, tool-call cap & stdout truncation."""

    def __init__(
        self,
        tools: dict[str, Callable[..., Any]],
        max_stdout_chars: int = 2000,
        max_tool_calls: int = 20,
    ) -> None:
        self.tools = dict(tools)
        self.max_stdout_chars = max_stdout_chars
        self.max_tool_calls = max_tool_calls
        self.state: dict[str, Any] = {}

    def execute(self, code: str) -> dict[str, Any]:
        violations = validate_codeact_ast(
            code,
            allowed_tools=set(self.tools.keys()),
            existing_vars=set(self.state.keys()),
        )
        if violations:
            return {
                "ok": False,
                "stdout": "",
                "error": "; ".join(violations),
                "tool_calls": 0,
                "state_keys": sorted(self.state.keys()),
            }

        tool_calls = 0

        def make_wrapped(fn: Callable[..., Any]) -> Callable[..., Any]:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                nonlocal tool_calls
                tool_calls += 1
                if tool_calls > self.max_tool_calls:
                    raise RuntimeError("max_tool_calls exceeded")
                return fn(*args, **kwargs)

            return wrapped

        wrapped_tools = {name: make_wrapped(fn) for name, fn in self.tools.items()}
        stdout_parts: list[str] = []

        def captured_print(*args: Any, sep: str = " ", end: str = "\n") -> None:
            stdout_parts.append(sep.join(str(a) for a in args) + end)

        env: dict[str, Any] = {
            "__builtins__": dict(SAFE_BUILTINS),
            "print": captured_print,
            **wrapped_tools,
            **self.state,
        }

        try:
            compiled = compile(code, "<codeact>", "exec")
            exec(compiled, env, env)
        except Exception as exc:
            raw_out = "".join(stdout_parts)
            if len(raw_out) > self.max_stdout_chars:
                raw_out = raw_out[: self.max_stdout_chars] + "...[truncated]"
            return {
                "ok": False,
                "stdout": raw_out,
                "error": f"{type(exc).__name__}: {exc}",
                "tool_calls": tool_calls,
                "state_keys": sorted(self.state.keys()),
            }

        reserved = {"__builtins__", "print"} | set(self.tools.keys())
        new_state: dict[str, Any] = {}
        for key, val in env.items():
            if key in reserved or key.startswith("_"):
                continue
            new_state[key] = val
        self.state = new_state

        raw_out = "".join(stdout_parts)
        if len(raw_out) > self.max_stdout_chars:
            raw_out = raw_out[: self.max_stdout_chars] + "...[truncated]"

        return {
            "ok": True,
            "stdout": raw_out,
            "error": None,
            "tool_calls": tool_calls,
            "state_keys": sorted(self.state.keys()),
        }


def compare_json_vs_codeact_cost(
    num_items: int,
    prompt_tokens: int,
    item_payload_tokens: int,
    tool_call_overhead_tokens: int = 80,
    summary_tokens: int = 120,
) -> dict[str, Any]:
    if num_items < 1 or prompt_tokens <= 0 or item_payload_tokens < 0:
        raise ValueError("num_items must be >= 1, prompt_tokens > 0, item_payload_tokens >= 0")

    json_turns = num_items + 1
    per_turn_growth = tool_call_overhead_tokens + item_payload_tokens
    json_input = sum(prompt_tokens + t * per_turn_growth for t in range(num_items + 1))
    json_output = num_items * tool_call_overhead_tokens + summary_tokens
    json_total = json_input + json_output

    codeact_turns = 2
    script_tokens = 2 * tool_call_overhead_tokens
    codeact_input = prompt_tokens + (prompt_tokens + script_tokens + summary_tokens)
    codeact_output = script_tokens + summary_tokens
    codeact_total = codeact_input + codeact_output

    return {
        "json_turns": json_turns,
        "codeact_turns": codeact_turns,
        "json_total_tokens": json_total,
        "codeact_total_tokens": codeact_total,
        "token_savings_ratio": 1.0 - (codeact_total / json_total),
    }
```

</details>
