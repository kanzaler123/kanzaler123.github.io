---
noteTitle: 动手实验代码
order: 1
---

# HTTP/SSE 与 RPC 协议 · 动手实验代码

## Lab Kata · SSE 流式帧解析与 JSON-RPC 2.0 路由 (`network-sse-rpc`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（含 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：4 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `bugs.py`：线协议故障注入演练（SSE 拆包丢失多行载荷 + JSON-RPC 缺失 `id` 错位配对）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node network-sse-rpc

## 2. 编辑 ./labs/exercise.py，补全 SSEParser、JSON-RPC 编解码与 JsonRpcResponseRouter
## 3. 验证 4/4 PASS（GREEN）
python scripts/run-labs.py --node network-sse-rpc

## 4. 运行故障注入演练
python scripts/run-labs.py --node network-sse-rpc --mode bugs

## 5. 对照参考答案
python scripts/run-labs.py --node network-sse-rpc --mode solution --no-record
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：为什么必须在拼接后再替换 `\r\n`？</summary>

TCP 字节流可能在任意字节位置切包——如果上一包末尾是 `"\r"`、下一包开头是 `"\n"`，先对单个 chunk 做 `.replace("\r\n", "\n")` 会漏掉这个跨包换行！先 `self._buf = (self._buf + chunk).replace("\r\n", "\n")`，再循环 `while "\n\n" in self._buf:` 切帧即可根治。

</details>

<details>
<summary>提示 2：WHATWG SSE 规范里的“单空格剥离”规则</summary>

用 `field, sep, val = line.partition(":")` 拆分字段后，规范要求**最多只剥离冒号后的一个空格**（`if sep and val.startswith(" "): val = val[1:]`），千万不要用 `val.lstrip()`，否则 `data:  indented` 会丢掉原本合法的缩进空格。

</details>

<details>
<summary>提示 3：JSON-RPC 2.0 的 `Notification` 与乱序 `id` 路由</summary>

`Notification` 严禁携带 `"id"` 字段；在 `JsonRpcResponseRouter.feed_line()` 中，先检查 `"id" not in msg and "method" in msg` 归类为 `notification`，其余回包严格查 `msg.get("id") in self._pending` 并移入 `self._resolved[req_id]`，未知 ID 记入 `unknown_responses` 防止静默丢包。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: Incremental SSE Parser & JSON-RPC 2.0 Router.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node network-sse-rpc
Compare with reference solution:
    python scripts/run-labs.py --node network-sse-rpc --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node network-sse-rpc --mode bugs
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class SSEEvent:
    event: str
    data: str
    event_id: str | None = None


class SSEParser:
    """Streaming Server-Sent Events parser handling arbitrary TCP chunk splits.

    Requirements:
    - Buffer incoming chunks and normalize `\\r\\n` to `\\n` AFTER concatenation (handles split CRLF).
    - Split complete event blocks on blank lines (`\\n\\n`).
    - Ignore comment lines starting with `:` (e.g. `: keep-alive`) and empty lines.
    - Strip at most ONE leading space after `:` per WHATWG SSE spec (`data:  x` -> `' x'`).
    - Join multiple `data:` lines in the same block with `\\n`.
    - Default `event` name to `'message'`; skip blocks containing no `data:` lines.
    """

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> Iterator[SSEEvent]:
        # TODO(Kata): Incrementally buffer chunks and yield parsed SSEEvent objects.
        raise NotImplementedError("TODO(Kata): implement SSEParser.feed()")


def encode_jsonrpc_request(
    req_id: int | str,
    method: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Encode a JSON-RPC 2.0 request as a newline-delimited JSON string (`...\\n`)."""
    # TODO(Kata): Serialize {"jsonrpc": "2.0", "id": req_id, "method": method, ...} + "\n".
    raise NotImplementedError("TODO(Kata): implement encode_jsonrpc_request()")


def encode_jsonrpc_notification(
    method: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Encode a JSON-RPC 2.0 notification (MUST omit the 'id' field) ending in `\\n`."""
    # TODO(Kata): Serialize {"jsonrpc": "2.0", "method": method, ...} + "\n" WITHOUT 'id'.
    raise NotImplementedError("TODO(Kata): implement encode_jsonrpc_notification()")


def decode_jsonrpc_message(raw_line: str) -> dict[str, Any]:
    """Parse and validate a single JSON-RPC 2.0 frame.

    Requirements:
    - Raise `ValueError` on malformed JSON, non-dict payload, or `jsonrpc != "2.0"`.
    - Raise `ValueError` if a response contains BOTH `"result"` and `"error"`.
    """
    # TODO(Kata): Parse JSON and enforce JSON-RPC 2.0 structural invariants.
    raise NotImplementedError("TODO(Kata): implement decode_jsonrpc_message()")


class JsonRpcResponseRouter:
    """Correlates out-of-order JSON-RPC 2.0 responses by `id` and separates notifications."""

    def __init__(self) -> None:
        self._pending: set[int | str] = set()
        self._resolved: dict[int | str, dict[str, Any]] = {}
        self.notifications: list[dict[str, Any]] = []
        self.unknown_responses: list[dict[str, Any]] = []

    def register(self, req_id: int | str) -> None:
        """Register an in-flight request id; raise ValueError on duplicate id."""
        # TODO(Kata): Track in-flight request id.
        raise NotImplementedError("TODO(Kata): implement JsonRpcResponseRouter.register()")

    def feed_line(self, raw_line: str) -> str:
        """Decode and route one incoming NDJSON line.

        Returns:
        - `'notification'` if message has `'method'` and no `'id'` (append to `self.notifications`).
        - `'response'` if message `'id'` matches a pending request (move to resolved map).
        - `'unknown_id'` otherwise (append to `self.unknown_responses`).
        """
        # TODO(Kata): Decode frame and route by `id` or notification type.
        raise NotImplementedError("TODO(Kata): implement JsonRpcResponseRouter.feed_line()")

    def get_response(self, req_id: int | str) -> dict[str, Any]:
        """Return resolved response dict for `req_id`, or raise KeyError if unresolved."""
        # TODO(Kata): Return the correlated response.
        raise NotImplementedError("TODO(Kata): implement JsonRpcResponseRouter.get_response()")

    def pending_ids(self) -> set[int | str]:
        return set(self._pending)
```

## `test_correctness.py`

```python
import importlib
import json
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
SSEParser = mod.SSEParser
encode_jsonrpc_request = mod.encode_jsonrpc_request
encode_jsonrpc_notification = mod.encode_jsonrpc_notification
decode_jsonrpc_message = mod.decode_jsonrpc_message
JsonRpcResponseRouter = mod.JsonRpcResponseRouter


class TestSseAndJsonRpc(unittest.TestCase):
    def test_sse_split_chunks_crlf_and_multiline_data(self):
        parser = SSEParser()
        # Includes comment frame, mid-field split, split "\r" + "\n", double leading space, multiline data
        chunks = [
            ": keep-alive\r\n\r\nevent: token\r",
            "\nid: 1\r\nda",
            'ta: {"delta":"Hel"}\r\n\r\ndata: line1\ndata:  indented\n\n',
        ]
        events = []
        for ch in chunks:
            events.extend(parser.feed(ch))

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].event, "token")
        self.assertEqual(events[0].event_id, "1")
        self.assertEqual(events[0].data, '{"delta":"Hel"}')
        self.assertEqual(events[1].event, "message")
        # Single space stripped after ':', second space preserved!
        self.assertEqual(events[1].data, "line1\n indented")

    def test_sse_handles_tiny_tcp_fragments_and_done_sentinel(self):
        wire = (
            'data: {"t":1}\n\n'
            ': ping\n\n'
            'data: {"t":2}\n\n'
            'data: [DONE]\n\n'
        )
        parser = SSEParser()
        events = []
        for i in range(0, len(wire), 3):
            events.extend(parser.feed(wire[i : i + 3]))

        self.assertEqual([e.data for e in events], ['{"t":1}', '{"t":2}', "[DONE]"])

    def test_jsonrpc_request_notification_and_validation(self):
        req_wire = encode_jsonrpc_request(7, "tools/call", {"name": "calc", "arguments": {"x": 1}})
        self.assertTrue(req_wire.endswith("\n"))
        parsed = decode_jsonrpc_message(req_wire)
        self.assertEqual(parsed["id"], 7)
        self.assertEqual(parsed["method"], "tools/call")

        notif_wire = encode_jsonrpc_notification("notifications/initialized", {"client": "demo"})
        self.assertTrue(notif_wire.endswith("\n"))
        notif = decode_jsonrpc_message(notif_wire)
        self.assertNotIn("id", notif)
        self.assertEqual(notif["method"], "notifications/initialized")

        with self.assertRaises(ValueError):
            decode_jsonrpc_message('{"jsonrpc":"1.0","id":1}')
        with self.assertRaises(ValueError):
            decode_jsonrpc_message('{"jsonrpc":"2.0","id":1,"result":1,"error":{"code":-32603,"message":"x"}}')
        with self.assertRaises(ValueError):
            decode_jsonrpc_message("{broken json")

    def test_jsonrpc_out_of_order_id_routing(self):
        router = JsonRpcResponseRouter()
        for rid in (1, 2, 3):
            router.register(rid)

        frames = [
            json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"pct": 50}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "result": {"tool": "fast"}}),
            json.dumps({"jsonrpc": "2.0", "id": 99, "result": {"orphan": True}}),
            json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "Method not found"}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tool": "slow"}}),
        ]
        kinds = [router.feed_line(line + "\n") for line in frames]
        self.assertEqual(kinds, ["notification", "response", "unknown_id", "response", "response"])
        self.assertEqual(router.pending_ids(), set())
        self.assertEqual(router.get_response(3)["result"], {"tool": "fast"})
        self.assertEqual(router.get_response(2)["result"], {"tool": "slow"})
        self.assertEqual(router.get_response(1)["error"]["code"], -32601)
        self.assertEqual(len(router.notifications), 1)
        self.assertEqual(len(router.unknown_responses), 1)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `network-sse-rpc`.

Demonstrates two classic wire-protocol bugs in LLM/MCP stacks:
  1. Naive per-chunk SSE splitting breaking on cross-chunk boundaries & multiline `data:` frames.
  2. Missing JSON-RPC `id` routing (FIFO queue assumption) corrupting out-of-order tool results.

Run directly:
    python scripts/run-labs.py --node network-sse-rpc --mode bugs
"""

from __future__ import annotations

import json
from solution import JsonRpcResponseRouter, SSEParser


def drill_broken_sse_splitting() -> None:
    print("=== [Bug 1] Naive chunk.split('\\n\\n') breaks multiline & split SSE frames ===")
    chunks = [
        "event: delta\ndata: line_one\nda",
        "ta: line_two\n\ndata: final_token\n\n",
    ]

    # BUG: assuming every TCP recv() aligns with "\n\n" and only takes the first `data:` line
    naive_events: list[str] = []
    for ch in chunks:
        for block in ch.split("\n\n"):
            for line in block.split("\n"):
                if line.startswith("data: "):
                    naive_events.append(line[6:])
                    break  # drops subsequent `data:` lines & misses split "da"+"ta:"!

    parser = SSEParser()
    fixed_events = [ev.data for ch in chunks for ev in parser.feed(ch)]

    print(f"  BUGGY naive split : {naive_events!r}  <- lost 'line_two' due to TCP chunk split!")
    print(f"  FIXED SSEParser   : {fixed_events!r}  <- intact multiline payload!\n")
    assert naive_events != fixed_events
    assert fixed_events == ["line_one\nline_two", "final_token"]


def drill_missing_jsonrpc_id_routing() -> None:
    print("=== [Bug 2] Missing JSON-RPC `id` routing (FIFO queue corrupts out-of-order responses) ===")
    # Client sent: id=1 (slow DB query), id=2 (fast math), id=3 (medium search)
    # Server finishes out of order: id=2 -> id=3 -> id=1
    sent_order = [1, 2, 3]
    wire_responses = [
        json.dumps({"jsonrpc": "2.0", "id": 2, "result": "42 (math)"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "result": "docs (search)"}),
        json.dumps({"jsonrpc": "2.0", "id": 1, "result": "rows (slow_db)"}),
    ]

    # BUG: matching incoming lines positionally against FIFO sent_order without checking `id`
    buggy_map = {req_id: json.loads(line)["result"] for req_id, line in zip(sent_order, wire_responses)}

    # FIX: correlate strictly by `msg["id"]`
    router = JsonRpcResponseRouter()
    for rid in sent_order:
        router.register(rid)
    for line in wire_responses:
        router.feed_line(line + "\n")
    fixed_map = {rid: router.get_response(rid)["result"] for rid in sent_order}

    print(f"  BUGGY FIFO map : {buggy_map}  <- request #1 got #2's answer!")
    print(f"  FIXED ID router: {fixed_map}  <- exact 1:1 correlation!")
    assert buggy_map[1] != "rows (slow_db)"
    assert fixed_map[1] == "rows (slow_db)" and fixed_map[2] == "42 (math)"


if __name__ == "__main__":
    drill_broken_sse_splitting()
    drill_missing_jsonrpc_id_routing()
    print("\nAll network-sse-rpc fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: Incremental SSE Parser & JSON-RPC 2.0 Router."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class SSEEvent:
    event: str
    data: str
    event_id: str | None = None


class SSEParser:
    """Streaming Server-Sent Events parser handling arbitrary TCP chunk splits."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> Iterator[SSEEvent]:
        # Concatenate BEFORE normalizing CRLF so a "\r\n" split across chunks still merges.
        self._buf = (self._buf + chunk).replace("\r\n", "\n")
        while "\n\n" in self._buf:
            raw_block, self._buf = self._buf.split("\n\n", 1)
            ev = self._parse_block(raw_block)
            if ev is not None:
                yield ev

    def _parse_block(self, block: str) -> SSEEvent | None:
        event_name = "message"
        event_id: str | None = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue
            field, sep, val = line.partition(":")
            if sep and val.startswith(" "):
                # WHATWG SSE spec: strip at most ONE leading space after ':'
                val = val[1:]
            if field == "event":
                event_name = val
            elif field == "data":
                data_lines.append(val)
            elif field == "id":
                event_id = val
        if not data_lines:
            return None
        return SSEEvent(event=event_name, data="\n".join(data_lines), event_id=event_id)


def encode_jsonrpc_request(
    req_id: int | str,
    method: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Encode a JSON-RPC 2.0 request as a single NDJSON line."""
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def encode_jsonrpc_notification(
    method: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Encode a JSON-RPC 2.0 notification (MUST NOT include an 'id' field)."""
    payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        payload["params"] = params
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def decode_jsonrpc_message(raw_line: str) -> dict[str, Any]:
    """Parse and validate a single JSON-RPC 2.0 frame."""
    try:
        msg = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON-RPC frame: {exc}") from exc

    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        raise ValueError("Invalid JSON-RPC 2.0 message: missing jsonrpc='2.0'")
    if "result" in msg and "error" in msg:
        raise ValueError("Invalid JSON-RPC 2.0 response: both 'result' and 'error' present")
    return msg


class JsonRpcResponseRouter:
    """Correlates out-of-order JSON-RPC 2.0 responses by `id` and separates notifications."""

    def __init__(self) -> None:
        self._pending: set[int | str] = set()
        self._resolved: dict[int | str, dict[str, Any]] = {}
        self.notifications: list[dict[str, Any]] = []
        self.unknown_responses: list[dict[str, Any]] = []

    def register(self, req_id: int | str) -> None:
        if req_id in self._pending or req_id in self._resolved:
            raise ValueError(f"Duplicate JSON-RPC request id: {req_id!r}")
        self._pending.add(req_id)

    def feed_line(self, raw_line: str) -> str:
        """Route an incoming NDJSON frame.

        Returns one of: 'notification', 'response', 'unknown_id'.
        """
        msg = decode_jsonrpc_message(raw_line)
        if "id" not in msg and "method" in msg:
            self.notifications.append(msg)
            return "notification"
        req_id = msg.get("id")
        if req_id in self._pending:
            self._pending.remove(req_id)
            self._resolved[req_id] = msg
            return "response"
        self.unknown_responses.append(msg)
        return "unknown_id"

    def get_response(self, req_id: int | str) -> dict[str, Any]:
        if req_id not in self._resolved:
            raise KeyError(f"No response received yet for id={req_id!r}")
        return self._resolved[req_id]

    def pending_ids(self) -> set[int | str]:
        return set(self._pending)
```

</details>
