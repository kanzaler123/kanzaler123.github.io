---
noteTitle: 动手实验代码
order: 1
---

# 工具调用与结构化输出 · 动手实验代码

## Lab · 并行 SSE 工具调用解析、Schema 强校验与限次自愈重试 (`structured-tool-call`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖、零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node structured-tool-call`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `SSEToolCallAssembler`、`validate_schema`、`ParallelToolDispatcher.dispatch` 与 `run_with_validation_retry`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node structured-tool-call --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node structured-tool-call --mode bugs`

## 实验目标
1. 按 `index` 槽位无损重组交错到达的流式并行 `tool_calls`，并通过 `finish_reason == "length"` 拦截输出截断。
2. 实现零依赖 JSON Schema 校验器（覆盖 `type` / 拒绝 `bool` 冒充 `int`、`enum`、数值与长度边界、`required`、`additionalProperties: false`）。
3. 严守 `tool_call_id` 1:1 回执协议不变量，实现带上限次数（`max_retries`）的校验错误回灌自愈循环。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: Schema Validator, Parallel SSE Tool Parser & Bounded Validation Retry.

Implement the TODO(Kata) methods/functions below, then verify with:
    python scripts/run-labs.py --node structured-tool-call
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    raw_arguments: str


@dataclass
class _PartialCall:
    id: str = ""
    name: str = ""
    arg_chunks: list[str] = field(default_factory=list)


class SSEToolCallAssembler:
    """Reassemble interleaved OpenAI-style SSE text deltas and multi-index tool_calls."""

    def __init__(self) -> None:
        self.text_chunks: list[str] = []
        self._slots: dict[int, _PartialCall] = {}
        self.finish_reason: str | None = None

    def feed_line(self, raw_line: str) -> str | None:
        """Consume one SSE line (e.g. 'data: {...}').

        Requirements:
        1. Ignore non-'data:' lines, '[DONE]', and usage chunks with empty 'choices'.
        2. Record finish_reason when present and append delta.content to text_chunks.
        3. Group delta.tool_calls by integer 'index', capturing 'id', concatenating 'function.name',
           and buffering 'function.arguments'.
        4. Return delta.content (or None).
        """
        # TODO(Kata): Parse SSE frame and accumulate interleaved multi-index tool calls.
        raise NotImplementedError("TODO(Kata): implement SSEToolCallAssembler.feed_line")

    def finalize(self) -> tuple[str, list[ToolCall]]:
        """Return (joined_text, sorted_tool_calls). Raise ValueError if finish_reason == 'length'."""
        # TODO(Kata): Enforce truncation guard and emit ToolCall list ordered by index.
        raise NotImplementedError("TODO(Kata): implement SSEToolCallAssembler.finalize")


def validate_schema(args: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-stdlib JSON Schema validator returning a list of concise error strings (empty if valid).

    Must support:
    - type ('object', 'array', 'string', 'integer' excluding bool, 'number' excluding bool, 'boolean')
    - enum, minimum/maximum, minLength/maxLength
    - required, properties (recursive), additionalProperties=False, array items
    """
    # TODO(Kata): Implement recursive pure-Python JSON Schema validation.
    raise NotImplementedError("TODO(Kata): implement validate_schema")


class ParallelToolDispatcher:
    """Validate and execute parallel tool calls while strictly maintaining 1:1 tool_call_id responses."""

    def __init__(self) -> None:
        self._registry: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any]]] = {}

    def register(self, name: str, schema: dict[str, Any], fn: Callable[[dict[str, Any]], Any]) -> None:
        self._registry[name] = (schema, fn)

    def dispatch(self, calls: list[ToolCall]) -> list[dict[str, Any]]:
        """Return one tool message dict per input ToolCall (same order, same tool_call_id).

        Each returned dict must contain:
        'role' ('tool'), 'tool_call_id', 'name', 'ok' (bool),
        'error_kind' (None | 'UNKNOWN_TOOL' | 'JSON_PARSE_ERROR' | 'SCHEMA_VALIDATION_ERROR' | 'TOOL_RUNTIME_ERROR'),
        and 'content' (str).
        """
        # TODO(Kata): Parse JSON, validate schema, execute handler, and guarantee 1:1 tool_call_id results.
        raise NotImplementedError("TODO(Kata): implement ParallelToolDispatcher.dispatch")


def run_with_validation_retry(
    llm_fn: Callable[[list[dict[str, Any]]], list[ToolCall]],
    dispatcher: ParallelToolDispatcher,
    user_prompt: str,
    *,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Run a bounded self-healing loop that feeds JSON/schema errors back to llm_fn up to max_retries.

    Returns {'ok': bool, 'retries': int, 'results': list[dict], 'messages': list[dict]}.
    """
    # TODO(Kata): Implement bounded validation-error feedback retry loop preserving tool_call_id messages.
    raise NotImplementedError("TODO(Kata): implement run_with_validation_retry")
```

## `test_correctness.py`

```python
"""Correctness test suite for structured-tool-call Kata."""

from __future__ import annotations

import importlib
import json
import os
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
ParallelToolDispatcher = MOD.ParallelToolDispatcher
SSEToolCallAssembler = MOD.SSEToolCallAssembler
ToolCall = MOD.ToolCall
run_with_validation_retry = MOD.run_with_validation_retry
validate_schema = MOD.validate_schema


LOG_SCHEMA = {
    "type": "object",
    "required": ["service", "limit"],
    "additionalProperties": False,
    "properties": {
        "service": {"type": "string", "enum": ["auth", "billing", "gateway"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
}


class TestStructuredToolCall(unittest.TestCase):
    def test_sse_assembler_merges_interleaved_parallel_calls_and_ignores_usage_chunk(self):
        frames = [
            'data: {"choices":[{"delta":{"content":"Fetching "},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"query","arguments":"{\\"service\\":\\"billing\\","}}]},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"logs..."},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"query","arguments":"{\\"service\\":\\"auth\\",\\"limit\\":10}"}}]},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\\"limit\\":20}"}}]},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
            'data: {"choices":[],"usage":{"total_tokens":42}}',
            "data: [DONE]",
        ]
        asm = SSEToolCallAssembler()
        for f in frames:
            asm.feed_line(f)
        text, calls = asm.finalize()
        self.assertEqual(text, "Fetching logs...")
        self.assertEqual([(c.id, c.name) for c in calls], [("c1", "query"), ("c2", "query")])
        self.assertEqual(json.loads(calls[0].raw_arguments), {"service": "auth", "limit": 10})
        self.assertEqual(json.loads(calls[1].raw_arguments), {"service": "billing", "limit": 20})

    def test_sse_assembler_rejects_length_truncation(self):
        asm = SSEToolCallAssembler()
        asm.feed_line('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"query","arguments":"{\\"service\\":\\"au"}}]},"finish_reason":"length"}]}')
        with self.assertRaises(ValueError):
            asm.finalize()

    def test_validate_schema_enforces_types_bool_guard_bounds_and_extra_keys(self):
        self.assertEqual(validate_schema({"service": "auth", "limit": 10}, LOG_SCHEMA), [])
        errs = validate_schema({"service": "unknown", "limit": True, "extra": 1}, LOG_SCHEMA)
        self.assertGreaterEqual(len(errs), 3)
        errs_bounds = validate_schema({"service": "auth", "limit": 500}, LOG_SCHEMA)
        self.assertEqual(len(errs_bounds), 1)
        self.assertIn("maximum", errs_bounds[0])

    def test_parallel_dispatcher_preserves_one_to_one_tool_call_id_on_mixed_failures(self):
        disp = ParallelToolDispatcher()
        disp.register("query", LOG_SCHEMA, lambda a: {"service": a["service"], "rows": a["limit"]})
        disp.register("boom", {"type": "object"}, lambda _: (_ for _ in ()).throw(RuntimeError("db down")))

        calls = [
            ToolCall("c1", "query", '{"service":"auth","limit":5}'),
            ToolCall("c2", "query", '{"service":"auth","limit":999}'),
            ToolCall("c3", "query", "{bad json"),
            ToolCall("c4", "missing", "{}"),
            ToolCall("c5", "boom", "{}"),
        ]
        results = disp.dispatch(calls)
        self.assertEqual([r["tool_call_id"] for r in results], ["c1", "c2", "c3", "c4", "c5"])
        self.assertEqual(
            [r["error_kind"] for r in results],
            [None, "SCHEMA_VALIDATION_ERROR", "JSON_PARSE_ERROR", "UNKNOWN_TOOL", "TOOL_RUNTIME_ERROR"],
        )
        self.assertTrue(results[0]["ok"])

    def test_validation_retry_self_heals_and_respects_max_retries_bound(self):
        disp = ParallelToolDispatcher()
        disp.register("query", LOG_SCHEMA, lambda a: f"ok:{a['service']}:{a['limit']}")

        # Case 1: Self-heals on retry #1
        turn = {"n": 0}

        def healing_llm(messages):
            turn["n"] += 1
            if turn["n"] == 1:
                return [ToolCall("c1", "query", '{"service":"payments","limit":10}')]
            self.assertIn("SCHEMA_VALIDATION_ERROR", messages[-1]["content"])
            return [ToolCall("c2", "query", '{"service":"billing","limit":10}')]

        out = run_with_validation_retry(healing_llm, disp, "fetch billing logs", max_retries=2)
        self.assertTrue(out["ok"])
        self.assertEqual(out["retries"], 1)
        self.assertEqual(out["results"][0]["content"], "ok:billing:10")

        # Case 2: Stubborn invalid model stops cleanly after max_retries
        out_fail = run_with_validation_retry(
            lambda _msgs: [ToolCall("cx", "query", '{"service":"bad","limit":0}')],
            disp,
            "always invalid",
            max_retries=2,
        )
        self.assertFalse(out_fail["ok"])
        self.assertEqual(out_fail["retries"], 2)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for structured-tool-call.

Run with:
    python scripts/run-labs.py --node structured-tool-call --mode bugs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_interleaved_sse_and_truncation() -> None:
    print("=== Drill 1: Interleaved Parallel SSE Chunks & Length Truncation ===")
    frames = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":"{\\"path\\":"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read","arguments":"{\\"path\\":\\"b.py\\"}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
    ]
    naive_concat = "".join(
        tc["function"]["arguments"]
        for line in frames
        for tc in (json.loads(line[5:])["choices"][0]["delta"].get("tool_calls") or [])
    )
    print(f"[BUG] Naive concat ignoring index produces corrupted JSON: {naive_concat}")

    asm = solution.SSEToolCallAssembler()
    for line in frames:
        asm.feed_line(line)
    _, calls = asm.finalize()
    assert [json.loads(c.raw_arguments)["path"] for c in calls] == ["a.py", "b.py"]
    print(f"[FIX] SSEToolCallAssembler cleanly separated index 0 & 1: {[c.raw_arguments for c in calls]}")

    trunc = solution.SSEToolCallAssembler()
    trunc.feed_line('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c9","function":{"name":"read","arguments":"{\\"path\\":\\"a"}}]},"finish_reason":"length"}]}')
    try:
        trunc.finalize()
        raise AssertionError("Should reject truncated output")
    except ValueError as exc:
        print(f"[FIX] Truncation sentinel blocked half-baked JSON: {exc}\n")


def drill_2_dropped_tool_call_id_and_retry_bound() -> None:
    print("=== Drill 2: 1:1 tool_call_id Invariant & Bounded Validation Retry ===")
    schema = {
        "type": "object",
        "required": ["limit"],
        "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 50}},
    }
    disp = solution.ParallelToolDispatcher()
    disp.register("list_logs", schema, lambda a: f"rows={a['limit']}")

    calls = [
        solution.ToolCall("call_ok", "list_logs", '{"limit": 10}'),
        solution.ToolCall("call_bad", "list_logs", '{"limit": true}'),  # Python bool trap!
    ]
    results = disp.dispatch(calls)
    assert [r["tool_call_id"] for r in results] == ["call_ok", "call_bad"]
    assert results[1]["error_kind"] == "SCHEMA_VALIDATION_ERROR"
    print("[FIX] Preserved 1:1 tool_call_id receipts (avoiding HTTP 400) and caught Python bool-as-int trap!")

    attempts = {"n": 0}

    def broken_llm(_msgs):
        attempts["n"] += 1
        return [solution.ToolCall(f"c{attempts['n']}", "list_logs", '{"limit": 999999}')]

    res = solution.run_with_validation_retry(broken_llm, disp, "dump all logs", max_retries=2)
    assert not res["ok"] and res["retries"] == 2 and attempts["n"] == 3
    print(f"[FIX] Bounded retry stopped stubborn hallucinating model after {res['retries']} retries (total calls={attempts['n']}).")


if __name__ == "__main__":
    drill_1_interleaved_sse_and_truncation()
    drill_2_dropped_tool_call_id_and_retry_bound()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: Schema Validator, Parallel SSE Tool Parser & Bounded Validation Retry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    raw_arguments: str


@dataclass
class _PartialCall:
    id: str = ""
    name: str = ""
    arg_chunks: list[str] = field(default_factory=list)


class SSEToolCallAssembler:
    """Reassemble interleaved OpenAI-style SSE text deltas and multi-index tool_calls."""

    def __init__(self) -> None:
        self.text_chunks: list[str] = []
        self._slots: dict[int, _PartialCall] = {}
        self.finish_reason: str | None = None

    def feed_line(self, raw_line: str) -> str | None:
        line = raw_line.strip()
        if not line.startswith("data:"):
            return None
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return None
        chunk = json.loads(payload)
        choices = chunk.get("choices") or []
        if not choices:
            return None
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            self.finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}
        text = delta.get("content")
        if text:
            self.text_chunks.append(text)
        for tc in delta.get("tool_calls") or []:
            idx = int(tc["index"])
            slot = self._slots.setdefault(idx, _PartialCall())
            if tc.get("id"):
                slot.id = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot.name += fn["name"]
            if fn.get("arguments"):
                slot.arg_chunks.append(fn["arguments"])
        return text

    def finalize(self) -> tuple[str, list[ToolCall]]:
        if self.finish_reason == "length":
            raise ValueError("Truncated LLM output (finish_reason=length); refusing to parse incomplete tool JSON.")
        calls = [
            ToolCall(id=slot.id, name=slot.name, raw_arguments="".join(slot.arg_chunks))
            for _, slot in sorted(self._slots.items())
        ]
        return "".join(self.text_chunks), calls


def _check_type(val: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(val, dict)
    if expected == "array":
        return isinstance(val, list)
    if expected == "string":
        return isinstance(val, str)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    return True


def validate_schema(args: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-stdlib JSON Schema validator returning a list of concise error descriptions."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type and not _check_type(args, expected_type):
        errors.append(f"{path}: expected type '{expected_type}', got '{type(args).__name__}'")
        return errors

    if "enum" in schema and args not in schema["enum"]:
        errors.append(f"{path}: value {args!r} not in enum {schema['enum']!r}")

    if isinstance(args, (int, float)) and not isinstance(args, bool):
        if "minimum" in schema and args < schema["minimum"]:
            errors.append(f"{path}: value {args} < minimum {schema['minimum']}")
        if "maximum" in schema and args > schema["maximum"]:
            errors.append(f"{path}: value {args} > maximum {schema['maximum']}")

    if isinstance(args, str):
        if "minLength" in schema and len(args) < schema["minLength"]:
            errors.append(f"{path}: length {len(args)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(args) > schema["maxLength"]:
            errors.append(f"{path}: length {len(args)} > maxLength {schema['maxLength']}")

    if isinstance(args, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required") or []:
            if req not in args:
                errors.append(f"{path}.{req}: missing required field")
        if schema.get("additionalProperties") is False:
            for key in sorted(args):
                if key not in props:
                    errors.append(f"{path}.{key}: unexpected additional property")
        for key, sub_schema in props.items():
            if key in args:
                errors.extend(validate_schema(args[key], sub_schema, f"{path}.{key}"))

    if isinstance(args, list) and "items" in schema:
        for i, item in enumerate(args):
            errors.extend(validate_schema(item, schema["items"], f"{path}[{i}]"))

    return errors


class ParallelToolDispatcher:
    """Validate and execute parallel tool calls while strictly maintaining 1:1 tool_call_id responses."""

    def __init__(self) -> None:
        self._registry: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any]]] = {}

    def register(self, name: str, schema: dict[str, Any], fn: Callable[[dict[str, Any]], Any]) -> None:
        self._registry[name] = (schema, fn)

    def dispatch(self, calls: list[ToolCall]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for call in calls:
            entry = self._registry.get(call.name)
            if entry is None:
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "ok": False,
                        "error_kind": "UNKNOWN_TOOL",
                        "content": json.dumps({"error": "UNKNOWN_TOOL", "tool": call.name}, ensure_ascii=False),
                    }
                )
                continue

            schema, fn = entry
            try:
                parsed = json.loads(call.raw_arguments)
            except json.JSONDecodeError as exc:
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "ok": False,
                        "error_kind": "JSON_PARSE_ERROR",
                        "content": json.dumps({"error": "JSON_PARSE_ERROR", "detail": str(exc)}, ensure_ascii=False),
                    }
                )
                continue

            schema_errors = validate_schema(parsed, schema)
            if schema_errors:
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "ok": False,
                        "error_kind": "SCHEMA_VALIDATION_ERROR",
                        "content": json.dumps(
                            {"error": "SCHEMA_VALIDATION_ERROR", "errors": schema_errors},
                            ensure_ascii=False,
                        ),
                    }
                )
                continue

            try:
                output = fn(parsed)
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "ok": True,
                        "error_kind": None,
                        "content": json.dumps(output, ensure_ascii=False) if not isinstance(output, str) else output,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "ok": False,
                        "error_kind": "TOOL_RUNTIME_ERROR",
                        "content": json.dumps(
                            {"error": "TOOL_RUNTIME_ERROR", "detail": f"{type(exc).__name__}: {exc}"},
                            ensure_ascii=False,
                        ),
                    }
                )
        return results


def run_with_validation_retry(
    llm_fn: Callable[[list[dict[str, Any]]], list[ToolCall]],
    dispatcher: ParallelToolDispatcher,
    user_prompt: str,
    *,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Run a bounded self-healing loop that feeds schema/JSON errors back to llm_fn up to max_retries."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    retries = 0
    last_results: list[dict[str, Any]] = []

    while True:
        calls = llm_fn(messages)
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.raw_arguments} for c in calls],
            }
        )
        last_results = dispatcher.dispatch(calls)
        for res in last_results:
            messages.append({"role": "tool", "tool_call_id": res["tool_call_id"], "content": res["content"]})

        has_validation_err = any(
            res["error_kind"] in {"JSON_PARSE_ERROR", "SCHEMA_VALIDATION_ERROR"} for res in last_results
        )
        if not has_validation_err:
            all_ok = all(res["ok"] for res in last_results)
            return {"ok": all_ok, "retries": retries, "results": last_results, "messages": messages}

        if retries >= max_retries:
            return {"ok": False, "retries": retries, "results": last_results, "messages": messages}
        retries += 1
```

</details>
