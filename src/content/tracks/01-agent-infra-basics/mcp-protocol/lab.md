---
noteTitle: 动手实验代码
order: 1
---

# MCP 协议与传输底层 · 动手实验代码

## Lab · 最小 MCP Client / Server 协议握手与工具路由 (`mcp-protocol`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零 API Key）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node mcp-protocol`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `MinimalMCPServer.handle_line` 与 `MinimalMCPClient` 协议方法
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node mcp-protocol --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node mcp-protocol --mode bugs`

## 实验目标
1. 基于 JSON-RPC 2.0 跑通 `initialize` 能力协商、`notifications/initialized` 静默通知、`tools/list` 确定性排序发现与 `tools/call` 执行。
2. 正确区分协议级错误（`-32700` / `-32601` / `-32602`）与工具业务级失败（`result.isError = True`）。
3. 识别并拦截 `stdio` 传输层 `stdout` 日志污染导致的 NDJSON 帧损毁。

## `exercise.py`

```python
"""Stage 1 Kata Exercise: Minimal JSON-RPC 2.0 MCP Server & Client.

Implement the TODO(Kata) methods below, then verify with:
    python scripts/run-labs.py --node mcp-protocol
"""

from __future__ import annotations

from typing import Any, Callable

PROTOCOL_VERSION = "2025-03-26"


class MinimalMCPServer:
    """Zero-SDK JSON-RPC 2.0 MCP Server supporting initialize, notifications, tools/list, and tools/call."""

    def __init__(self, name: str = "study-mcp", version: str = "0.1.0") -> None:
        self.name = name
        self.version = version
        self.initialized = False
        self._tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any]]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        schema: dict[str, Any],
        fn: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._tools[name] = ({"name": name, "description": description, "inputSchema": schema}, fn)

    def handle_line(self, raw_json_line: str) -> str | None:
        """Process one NDJSON JSON-RPC 2.0 line.

        Requirements:
        1. Invalid JSON -> JSON-RPC error frame with code -32700.
        2. Notification (missing 'id' or id is None) -> update self.initialized on
           'notifications/initialized' and return None (NEVER reply!).
        3. 'initialize' -> return protocolVersion, serverInfo, capabilities={'tools': {}}.
        4. 'tools/list' -> return {'tools': [...]} sorted deterministically by tool name.
        5. 'tools/call' -> unknown tool returns JSON-RPC error (-32602);
           business exception inside tool returns result {'content': [...], 'isError': True};
           success returns result {'content': [{'type': 'text', 'text': str(out)}], 'isError': False}.
        6. Unknown method -> JSON-RPC error frame with code -32601.
        """
        # TODO(Kata): Implement JSON-RPC 2.0 framing and MCP method dispatch.
        raise NotImplementedError("TODO(Kata): implement MinimalMCPServer.handle_line")


class MinimalMCPClient:
    """Zero-SDK JSON-RPC 2.0 MCP Client communicating over a line-oriented transport."""

    def __init__(self, transport: Callable[[str], str | None]) -> None:
        self._transport = transport
        self._seq = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a JSON-RPC 2.0 Request with incrementing integer id and return resp['result'].

        Raise RuntimeError if transport returns empty/non-JSON frame or a JSON-RPC 'error' object.
        """
        # TODO(Kata): Implement JSON-RPC 2.0 request/response handling.
        raise NotImplementedError("TODO(Kata): implement MinimalMCPClient.request")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC 2.0 Notification (MUST NOT contain 'id') and assert server returns None."""
        # TODO(Kata): Implement JSON-RPC 2.0 notification sending.
        raise NotImplementedError("TODO(Kata): implement MinimalMCPClient.notify")

    def initialize(self, client_name: str = "study-client") -> dict[str, Any]:
        """Perform the 2-step MCP handshake: request('initialize', ...) then notify('notifications/initialized')."""
        # TODO(Kata): Implement the MCP initialize handshake sequence.
        raise NotImplementedError("TODO(Kata): implement MinimalMCPClient.initialize")
```

## `test_correctness.py`

```python
"""Correctness test suite for mcp-protocol Kata."""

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
MinimalMCPClient = MOD.MinimalMCPClient
MinimalMCPServer = MOD.MinimalMCPServer


class TestMinimalMCP(unittest.TestCase):
    def test_initialize_handshake_list_and_call_tool(self):
        server = MinimalMCPServer()
        server.register_tool(
            "zeta_tool",
            "Zeta tool",
            {"type": "object", "properties": {}},
            lambda _: "z",
        )
        server.register_tool(
            "kv_bytes",
            "Compute single-token KV bytes",
            {"type": "object", "properties": {"layers": {"type": "integer"}}},
            lambda args: 2 * args["layers"] * 8 * 128 * 2,
        )
        client = MinimalMCPClient(server.handle_line)

        init = client.initialize("unit-test-host")
        self.assertIn("tools", init["capabilities"])
        self.assertTrue(server.initialized)

        tools = client.request("tools/list")["tools"]
        self.assertEqual([t["name"] for t in tools], ["kv_bytes", "zeta_tool"])

        res = client.request("tools/call", {"name": "kv_bytes", "arguments": {"layers": 32}})
        self.assertFalse(res["isError"])
        self.assertEqual(res["content"][0]["text"], "131072")

    def test_tool_business_exception_returns_is_error_true(self):
        server = MinimalMCPServer()
        server.register_tool(
            "safe_div",
            "Divide a by b",
            {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
            lambda args: args["a"] / args["b"],
        )
        client = MinimalMCPClient(server.handle_line)
        res = client.request("tools/call", {"name": "safe_div", "arguments": {"a": 10, "b": 0}})
        self.assertTrue(res["isError"])
        self.assertIn("ZeroDivisionError", res["content"][0]["text"])

    def test_unknown_tool_and_unknown_method_return_jsonrpc_errors(self):
        server = MinimalMCPServer()
        client = MinimalMCPClient(server.handle_line)
        with self.assertRaises(RuntimeError) as ctx1:
            client.request("tools/call", {"name": "nonexistent", "arguments": {}})
        self.assertIn("-32602", str(ctx1.exception))

        with self.assertRaises(RuntimeError) as ctx2:
            client.request("resources/nonexistent")
        self.assertIn("-32601", str(ctx2.exception))

    def test_malformed_json_and_notification_silence(self):
        server = MinimalMCPServer()
        parse_err = json.loads(server.handle_line("{bad json"))
        self.assertEqual(parse_err["error"]["code"], -32700)

        notif_reply = server.handle_line(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertIsNone(notif_reply)
        self.assertTrue(server.initialized)

    def test_client_detects_stdout_pollution(self):
        def polluted_transport(_wire: str) -> str:
            return 'DEBUG server ready\n{"jsonrpc":"2.0","id":1,"result":{}}'

        client = MinimalMCPClient(polluted_transport)
        with self.assertRaises(RuntimeError) as ctx:
            client.request("tools/list")
        self.assertNotIsInstance(ctx.exception, NotImplementedError)
        self.assertIn("non-JSON", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for mcp-protocol.

Run with:
    python scripts/run-labs.py --node mcp-protocol --mode bugs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_stdout_log_pollution() -> None:
    print("=== Drill 1: Stdio stdout Log Pollution Corrupting NDJSON Protocol ===")
    server = solution.MinimalMCPServer()
    server.register_tool("ping", "Ping", {"type": "object"}, lambda _: "pong")

    def buggy_transport(wire: str) -> str | None:
        # Classic stdio MCP production bug: print() writes plain text to stdout before JSON frame
        return "DEBUG: handling request\n" + (server.handle_line(wire) or "")

    bad_client = solution.MinimalMCPClient(buggy_transport)
    try:
        bad_client.request("tools/list")
        raise AssertionError("Should have failed on polluted stdout")
    except RuntimeError as exc:
        print(f"[BUG] Raw print() on stdout crashed framing -> {exc}")

    good_client = solution.MinimalMCPClient(server.handle_line)
    tools = good_client.request("tools/list")["tools"]
    assert [t["name"] for t in tools] == ["ping"]
    print(f"[FIX] Clean NDJSON stdout (logs isolated to stderr) -> tools={[t['name'] for t in tools]}\n")


def drill_2_notification_and_is_error_semantics() -> None:
    print("=== Drill 2: Notification Silence & Protocol-vs-Business Error Boundary ===")
    server = solution.MinimalMCPServer()
    server.register_tool("read_cfg", "Read config", {"type": "object"}, lambda _: (_ for _ in ()).throw(FileNotFoundError("app.toml missing")))
    client = solution.MinimalMCPClient(server.handle_line)

    # 1. Notification must produce zero reply frames
    reply = server.handle_line(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
    assert reply is None and server.initialized
    print("[FIX] notifications/initialized returned None (zero stray response frames).")

    # 2. Tool business error must return result.isError=True so LLM can self-heal, not RPC crash
    res = client.request("tools/call", {"name": "read_cfg", "arguments": {}})
    assert res["isError"] is True and "FileNotFoundError" in res["content"][0]["text"]
    print(f"[FIX] Tool business failure preserved as MCP result(isError=True): {res['content'][0]['text']}")


if __name__ == "__main__":
    drill_1_stdout_log_pollution()
    drill_2_notification_and_is_error_semantics()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 1 Lab Reference Solution: Minimal JSON-RPC 2.0 MCP Server & Client."""

from __future__ import annotations

import json
from typing import Any, Callable

PROTOCOL_VERSION = "2025-03-26"


class MinimalMCPServer:
    """Zero-SDK JSON-RPC 2.0 MCP Server supporting initialize, notifications, tools/list, and tools/call."""

    def __init__(self, name: str = "study-mcp", version: str = "0.1.0") -> None:
        self.name = name
        self.version = version
        self.initialized = False
        self._tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any]]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        schema: dict[str, Any],
        fn: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._tools[name] = ({"name": name, "description": description, "inputSchema": schema}, fn)

    def handle_line(self, raw_json_line: str) -> str | None:
        """Process a single NDJSON JSON-RPC 2.0 frame.

        - Returns None for notifications (requests with no 'id' field).
        - Returns JSON-RPC error frame (-32700 parse error, -32601 unknown method, -32602 unknown tool).
        - Wraps tool runtime exceptions as MCP CallToolResult(isError=True) per spec.
        """
        try:
            req = json.loads(raw_json_line)
        except json.JSONDecodeError as exc:
            return json.dumps(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                ensure_ascii=False,
            )

        if not isinstance(req, dict):
            return json.dumps(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
                ensure_ascii=False,
            )

        method = req.get("method")
        params = req.get("params") or {}

        # Notifications have no "id" (or id is None) and MUST NOT receive a response frame.
        if "id" not in req or req.get("id") is None:
            if method == "notifications/initialized":
                self.initialized = True
            return None

        req_id = req["id"]

        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "serverInfo": {"name": self.name, "version": self.version},
                "capabilities": {"tools": {}},
            }
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}, ensure_ascii=False)

        if method == "tools/list":
            tools = [meta for _, (meta, _) in sorted(self._tools.items())]
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}, ensure_ascii=False)

        if method == "tools/call":
            tool_name = params.get("name")
            if tool_name not in self._tools:
                return json.dumps(
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Tool not found: {tool_name}"}},
                    ensure_ascii=False,
                )
            _, fn = self._tools[tool_name]
            try:
                output = fn(params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": str(output)}], "isError": False}
            except Exception as exc:
                result = {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                }
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}, ensure_ascii=False)

        return json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}},
            ensure_ascii=False,
        )


class MinimalMCPClient:
    """Zero-SDK JSON-RPC 2.0 MCP Client communicating over a line-oriented transport."""

    def __init__(self, transport: Callable[[str], str | None]) -> None:
        self._transport = transport
        self._seq = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._seq += 1
        wire = json.dumps(
            {"jsonrpc": "2.0", "id": self._seq, "method": method, "params": params or {}},
            ensure_ascii=False,
        )
        raw_resp = self._transport(wire)
        if not raw_resp:
            raise RuntimeError(f"Empty transport response for method: {method}")
        try:
            resp = json.loads(raw_resp)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Corrupted stdout frame (non-JSON): {raw_resp!r}") from exc
        if "error" in resp:
            raise RuntimeError(f"MCP error {resp['error']['code']}: {resp['error']['message']}")
        return resp["result"]

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        wire = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}, ensure_ascii=False)
        reply = self._transport(wire)
        if reply is not None:
            raise RuntimeError(f"Server violated JSON-RPC 2.0 by replying to notification {method}")

    def initialize(self, client_name: str = "study-client") -> dict[str, Any]:
        info = self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": client_name}},
        )
        self.notify("notifications/initialized")
        return info
```

</details>
