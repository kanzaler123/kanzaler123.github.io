---
noteTitle: 动手实验代码
order: 1
---

# HTTP、JSON 与模型 API · 动手实验代码

## Lab · HTTP、JSON 与模型 API Kata (`http-json-api`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖，零外网访问）
- **红灯/绿灯验证**：`python scripts/run-labs.py --node http-json-api`
- **参考答案自检**：`python scripts/run-labs.py --node http-json-api --mode solution --no-record`
- **故障演练观察**：`python scripts/run-labs.py --node http-json-api --mode bugs`

## Kata 动手步骤

1. 先执行 `python scripts/run-labs.py --node http-json-api`，确认初始状态为 **`[TODO]` 红灯**。
2. 打开 `exercise.py`，依次实现 4 个无 SDK 协议核心函数：
   - `parse_http_response(raw)`：从原始 HTTP/1.1 响应字节中提取版本、整数状态码、原因短语、全小写 Header 字典与原始 `body` 字节。
   - `build_chat_request(...)`：校验参数并构造 OpenAI Chat Completions 兼容的请求头与 UTF-8 JSON 请求体字节。
   - `parse_sse_stream(chunks)`：具备跨分片缓冲能力的 W3C SSE 解析器，能正确处理任意拆包、注释心跳行、多行 `data:` 与 `data: [DONE]` 终止符。
   - `classify_http_retry(...)`：根据 HTTP 状态码、`Retry-After` 响应头（大小写不敏感）与带上限指数退避策略，返回 `(should_retry, delay_s)`。
3. 运行测试，确认包含本地回环真实 HTTP 交互在内的 5/5 测试全绿！

## 分级提示（卡壳时再展开）

<details>
<summary>提示 1：parse_http_response 如何安全拆分头部和二进制正文？</summary>

- 先检查 `b"\r\n\r\n" in raw`（没有就抛 `ValueError`），用 `head_bytes, body = raw.split(b"\r\n\r\n", 1)` 仅拆一次，确保正文里如果碰巧出现 `\r\n\r\n` 不被误切！
- 状态行用 `status_line.split(" ", 2)` 拆分：`parts[0]` 必须以 `"HTTP/"` 开头，`int(parts[1])` 必须是 100~599 整数，`reason` 为 `parts[2]`（若无则为空串 `""`）。
- 每行 Header 用 `line.split(":", 1)` 拆分，键做 `.strip().lower()`，值做 `.strip()`。

</details>

<details>
<summary>提示 2：parse_sse_stream 如何扛住“把一条 JSON 切成 3 个字节一片”的极端分片？</summary>

- 维护一个字符串缓冲区 `buf = ""`，逐个拼接 `chunk`，并把 `\r\n` 统一替换成 `\n`（注意处理一个 chunk 以 `\r` 结尾、下一个 chunk 以 `\n` 开头的边界，或者先把所有事件按 `\n\n` 切片）。
- 每当 `"\n\n" in buf` 时，循环 `raw_event, buf = buf.split("\n\n", 1)` 处理完整事件：
  - 跳过空行和以 `:` 开头的注释行；
  - 收集所有 `line.startswith("data:")` 的内容：截掉 `"data:"`，如果紧跟一个空格再剥掉 1 个空格；
  - 把该事件的所有 `data` 行用 `"\n"` 拼起来：若等于 `"[DONE]"` 立刻停止并返回已收集结果；否则 `json.loads(...)` 追加入结果列表。
- 迭代结束后，若 `buf.strip()` 仍有残留未加尾空行的事件，也按同样逻辑收尾处理。

</details>

<details>
<summary>提示 3：classify_http_retry 的优先级与退避公式</summary>

- 可重试状态码集合：`{408, 429, 500, 502, 503, 504}`；不在集合中直接返回 `(False, 0.0)`。
- 在集合中时，先把 `headers` 键转小写查找 `"retry-after"`：如果能解析成合法非负浮点数 `ra`，等待时间为 `min(max_delay_s, ra)`。
- 否则使用指数退避：`min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))`。

</details>

## 故障演练 (`bugs.py`) 说明

运行 `python scripts/run-labs.py --node http-json-api --mode bugs` 可直击两个真实线上 API 事故：
1. **Bug 1（盲目重试 401 + 无视 `429 Retry-After`）**：把不可恢复的密钥错硬重试 4 次浪费配额，且对限流只等 0.1 s 被上游持续拒流；对比规范状态分类后的优雅行为。
2. **Bug 2（直接对 TCP 分片 `json.loads` 导致 SSE 崩溃）**：当一条完整的 `data: {...}\n\n` 被网络拆成 3 段到达时，朴素实现直接 `JSONDecodeError` 崩溃，而带事件缓冲的解析器无损还原全部 Token。

## `exercise.py`

```python
"""Stage 0A · http-json-api 红灯驱动 Kata 练习模板。

运行测试（初始应全部红灯 [TODO]）：
    python scripts/run-labs.py --node http-json-api
"""

from __future__ import annotations

from typing import Any, Iterable


def parse_http_response(raw: bytes) -> dict[str, Any]:
    """解析原始 HTTP/1.1 响应报文字节。

    返回字典必须包含以下 5 个键：
    - `"version"`: str（例如 `"HTTP/1.1"`）
    - `"status_code"`: int（100~599 之间的整数，例如 `200`）
    - `"reason"`: str（例如 `"OK"` 或 `"Too Many Requests"`，可为空字符串）
    - `"headers"`: dict[str, str]（所有 Header 键统一转为小写并去除首尾空白）
    - `"body"`: bytes（`\\r\\n\\r\\n` 之后的原始字节正文，不做解码）

    若报文缺少 `\\r\\n\\r\\n` 分隔、状态行格式非法或 Header 缺少 `:`，抛出 ValueError。
    """
    # TODO(Kata): 拆分状态行、Header 与原始 Body 字节
    raise NotImplementedError("TODO(Kata): implement parse_http_response")


def build_chat_request(
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str,
    stream: bool = False,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[dict[str, str], bytes]:
    """构造 OpenAI Chat Completions 兼容的 HTTP 请求头与 UTF-8 JSON 字节体。

    校验规则（不满足均抛 ValueError）：
    - `model` 与 `api_key` 去除空白后非空；
    - `messages` 为非空列表，且每条消息为 dict，含合法 `role`
      （`{"system", "user", "assistant", "tool"}` 之一）与 `str` 类型 `content`。

    返回 `(headers, body_bytes)`：
    - `headers`: `{"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}`
    - `body_bytes`: UTF-8 编码的 JSON 字节串，包含 `model`、`messages`、`stream`，
      仅当 `temperature` / `max_tokens` 不为 None 时才包含对应字段。
    """
    # TODO(Kata): 校验参数并组装 headers 与 JSON body_bytes
    raise NotImplementedError("TODO(Kata): implement build_chat_request")


def parse_sse_stream(chunks: Iterable[str]) -> list[dict[str, Any]]:
    """流式解析被任意分片切割的 Server-Sent Events (SSE) 文本块序列。

    要求：
    1. 正确处理跨分片拆包（单条 JSON 或 `\\r\\n\\r\\n` 可能被拆到不同 chunk 中）。
    2. 忽略空事件与以 `:` 开头的 SSE 注释心跳行，以及非 `data:` 元数据行（如 `event:` / `id:`）。
    3. 同一事件内的多条 `data:` 行按规范剥离可选单个前导空格后以 `\\n` 拼接。
    4. 遇到 `data: [DONE]` 立即停止解析并返回此前已解析出的全部 JSON 字典列表。
    """
    # TODO(Kata): 维护缓冲区按事件边界解析 SSE JSON 帧
    raise NotImplementedError("TODO(Kata): implement parse_sse_stream")


def classify_http_retry(
    status_code: int,
    headers: dict[str, str] | None = None,
    attempt: int = 1,
    base_delay_s: float = 0.5,
    max_delay_s: float = 16.0,
) -> tuple[bool, float]:
    """根据 HTTP 状态码与响应头判定是否应当重试以及建议等待秒数。

    规则：
    1. 若 `attempt < 1`、`base_delay_s <= 0` 或 `max_delay_s < base_delay_s`，抛出 ValueError。
    2. 仅 `{408, 429, 500, 502, 503, 504}` 返回可重试；其余状态码（如 200, 400, 401, 403, 404）返回 `(False, 0.0)`。
    3. 当可重试时：优先大小写不敏感地读取 `Retry-After` 数值头（若合法非负则取 `min(max_delay_s, retry_after)`）；
       否则采用带上限指数退避 `min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))`。
    """
    # TODO(Kata): 实现状态码分治与 Retry-After / 指数退避策略
    raise NotImplementedError("TODO(Kata): implement classify_http_retry")
```

## `test_correctness.py`

```python
"""Stage 0A · http-json-api 自动化单元测试。"""

from __future__ import annotations

import importlib
import json
import os
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestHttpJsonApi(unittest.TestCase):
    def test_parse_http_response_valid_and_malformed(self) -> None:
        raw = (
            b"HTTP/1.1 429 Too Many Requests\r\n"
            b"Content-Type: application/json; charset=utf-8\r\n"
            b"Retry-After: 3\r\n"
            b"Date: Wed, 02 Dec 2026 08:00:00 GMT\r\n"
            b"\r\n"
            b'{"error":"rate_limit"}'
        )
        parsed = mod.parse_http_response(raw)
        self.assertEqual(parsed["version"], "HTTP/1.1")
        self.assertEqual(parsed["status_code"], 429)
        self.assertEqual(parsed["reason"], "Too Many Requests")
        self.assertEqual(parsed["headers"]["retry-after"], "3")
        self.assertEqual(parsed["headers"]["date"], "Wed, 02 Dec 2026 08:00:00 GMT")
        self.assertEqual(parsed["body"], b'{"error":"rate_limit"}')

        with self.assertRaises(ValueError):
            mod.parse_http_response(b"HTTP/1.1 200 OK\r\nNo-Separator")
        with self.assertRaises(ValueError):
            mod.parse_http_response(b"NOT_HTTP 200 OK\r\n\r\n")

    def test_build_chat_request_validation_and_utf8_payload(self) -> None:
        headers, body = mod.build_chat_request(
            "qwen2.5-7b",
            [{"role": "user", "content": "你好 AI Infra"}],
            api_key="sk-test-123",
            stream=True,
            temperature=0.3,
        )
        self.assertEqual(headers["Authorization"], "Bearer sk-test-123")
        self.assertEqual(headers["Content-Type"], "application/json")
        decoded = json.loads(body.decode("utf-8"))
        self.assertEqual(decoded["model"], "qwen2.5-7b")
        self.assertTrue(decoded["stream"])
        self.assertEqual(decoded["temperature"], 0.3)
        self.assertNotIn("max_tokens", decoded)
        self.assertEqual(decoded["messages"][0]["content"], "你好 AI Infra")

        with self.assertRaises(ValueError):
            mod.build_chat_request("", [{"role": "user", "content": "hi"}], api_key="sk-1")
        with self.assertRaises(ValueError):
            mod.build_chat_request("m", [{"role": "hacker", "content": "hi"}], api_key="sk-1")
        with self.assertRaises(ValueError):
            mod.build_chat_request("m", [{"role": "user", "content": "hi"}], api_key="   ")

    def test_parse_sse_stream_handles_arbitrary_tcp_splits_and_done(self) -> None:
        full_stream = (
            ": keep-alive heartbeat\r\n\r\n"
            "event: message\r\n"
            'data: {"delta": "你"}\r\n\r\n'
            'data: {"delta":\n'
            'data: "好"}\n\n'
            "data: [DONE]\n\n"
            'data: {"delta": "SHOULD_BE_IGNORED"}\n\n'
        )
        # 模拟极其恶劣的 5 字符随机网络拆包（切碎 JSON 与 \r\n\r\n）
        tiny_chunks = [full_stream[i : i + 5] for i in range(0, len(full_stream), 5)]
        events = mod.parse_sse_stream(tiny_chunks)
        self.assertEqual(events, [{"delta": "你"}, {"delta": "好"}])

    def test_classify_http_retry_status_and_retry_after(self) -> None:
        self.assertEqual(mod.classify_http_retry(200), (False, 0.0))
        self.assertEqual(mod.classify_http_retry(400), (False, 0.0))
        self.assertEqual(mod.classify_http_retry(401), (False, 0.0))
        self.assertEqual(mod.classify_http_retry(404), (False, 0.0))

        # 429 优先使用 Retry-After（大小写不敏感）
        self.assertEqual(mod.classify_http_retry(429, {"RETRY-AFTER": "3.5"}, attempt=1), (True, 3.5))
        # Retry-After 超过 max_delay_s 时按上限截断
        self.assertEqual(mod.classify_http_retry(429, {"Retry-After": "120"}, max_delay_s=10.0), (True, 10.0))
        # 503 无 Retry-After 走指数退避
        self.assertEqual(mod.classify_http_retry(503, None, attempt=1, base_delay_s=0.5), (True, 0.5))
        self.assertEqual(mod.classify_http_retry(503, None, attempt=3, base_delay_s=0.5), (True, 2.0))

    def test_loopback_http_sse_roundtrip(self) -> None:
        # 先构造请求（在 exercise.py 下会立刻触发 NotImplementedError，不启动任何端口）
        headers, body = mod.build_chat_request(
            "local-echo",
            [{"role": "user", "content": "ping"}],
            api_key="sk-local",
            stream=True,
        )

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:
                auth = self.headers.get("Authorization")
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200 if auth == "Bearer sk-local" else 401)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for part in [data["model"], ":", data["messages"][0]["content"]]:
                    self.wfile.write(f'data: {{"tok":"{part}"}}\n\n'.encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw_text = resp.read().decode("utf-8")
            events = mod.parse_sse_stream([raw_text[:11], raw_text[11:25], raw_text[25:]])
            self.assertEqual("".join(e["tok"] for e in events), "local-echo:ping")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 0A · http-json-api 真实生产故障演练（Fault-Injection Drill）。

运行方式：
    python scripts/run-labs.py --node http-json-api --mode bugs
"""

from __future__ import annotations

import json

from solution import classify_http_retry, parse_sse_stream


def demo_bug_1_blind_retry_and_ignore_retry_after() -> None:
    print("=" * 68)
    print("[Bug 1] 无脑重试 401 密钥错误 + 无视 429 Retry-After 引发限流风暴")
    print("=" * 68)

    scenarios = [
        ("401 密钥错误", 401, {}),
        ("429 触发限流", 429, {"Retry-After": "4"}),
        ("503 网关过载", 503, {}),
    ]
    for label, code, hdrs in scenarios:
        # 错误写法：不管什么错误一律立刻重试 3 次，每次硬等 0.1s
        naive_decision = (True, 0.1)
        fixed_decision = classify_http_retry(code, hdrs, attempt=2, base_delay_s=0.5)
        print(f"  场景 [{label}] HTTP {code} headers={hdrs}")
        print(f"    [错误前] 盲目重试 -> should_retry={naive_decision[0]}, wait={naive_decision[1]}s")
        print(f"    [修复后] 协议分治 -> should_retry={fixed_decision[0]}, wait={fixed_decision[1]}s")
    print()


def demo_bug_2_sse_tcp_half_packet_crash() -> None:
    print("=" * 68)
    print("[Bug 2] 直接对 TCP 网络分片 json.loads -> 半包 JSONDecodeError 崩溃")
    print("=" * 68)

    # 真实网络中一条 SSE 事件经常被拆成两段到达
    network_chunks = [
        'data: {"choices":[{"delta":{"con',
        'tent":"流式输出不能按块硬解"}}]}\n\n',
        "data: [DONE]\n\n",
    ]

    # 错误写法：假定每个 chunk 恰好是一条完整 data 行
    naive_error = None
    try:
        for ch in network_chunks:
            if ch.startswith("data: ") and "[DONE]" not in ch:
                json.loads(ch[6:])
    except json.JSONDecodeError as exc:
        naive_error = f"{type(exc).__name__}: {exc}"

    fixed_events = parse_sse_stream(network_chunks)
    print(f"  [错误前] 逐 chunk 直接 json.loads -> 崩溃: {naive_error}")
    print(f"  [修复后] 带事件缓冲 parse_sse_stream -> 无损解析: {fixed_events}")


if __name__ == "__main__":
    demo_bug_1_blind_retry_and_ignore_retry_after()
    demo_bug_2_sse_tcp_half_packet_crash()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0A · http-json-api 参考实现（纯 Python 标准库，零外部依赖）。"""

from __future__ import annotations

import json
from typing import Any, Iterable

_VALID_ROLES = {"system", "user", "assistant", "tool"}
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def parse_http_response(raw: bytes) -> dict[str, Any]:
    """解析原始 HTTP/1.1 响应报文字节。"""
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("raw HTTP response must be bytes")
    sep = b"\r\n\r\n"
    if sep not in raw:
        raise ValueError("Malformed HTTP response: missing CRLF header/body separator")

    head_bytes, body = bytes(raw).split(sep, 1)
    lines = head_bytes.decode("iso-8859-1").split("\r\n")
    if not lines or not lines[0]:
        raise ValueError("Malformed HTTP response: empty status line")

    parts = lines[0].split(" ", 2)
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        raise ValueError(f"Malformed HTTP status line: {lines[0]!r}")

    version = parts[0]
    try:
        status_code = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid HTTP status code: {parts[1]!r}") from exc
    if not (100 <= status_code <= 599):
        raise ValueError(f"HTTP status code out of range: {status_code}")
    reason = parts[2].strip() if len(parts) == 3 else ""

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Malformed HTTP header line: {line!r}")
        k, v = line.split(":", 1)
        key = k.strip().lower()
        if not key:
            raise ValueError(f"Empty HTTP header name in line: {line!r}")
        headers[key] = v.strip()

    return {
        "version": version,
        "status_code": status_code,
        "reason": reason,
        "headers": headers,
        "body": body,
    }


def build_chat_request(
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str,
    stream: bool = False,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[dict[str, str], bytes]:
    """构造 OpenAI Chat Completions 兼容的 HTTP 请求头与 UTF-8 JSON 字节体。"""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key must be a non-empty string")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    validated_messages: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{idx}] must be a dict")
        role = msg.get("role")
        content = msg.get("content")
        if role not in _VALID_ROLES:
            raise ValueError(f"messages[{idx}].role invalid: {role!r}")
        if not isinstance(content, str):
            raise ValueError(f"messages[{idx}].content must be a string")
        validated_messages.append({"role": role, "content": content})

    payload: dict[str, Any] = {
        "model": model.strip(),
        "messages": validated_messages,
        "stream": bool(stream),
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return headers, body_bytes


def _extract_event_data(block: str) -> str | None:
    data_lines: list[str] = []
    for line in block.split("\n"):
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
    if not data_lines:
        return None
    return "\n".join(data_lines)


def parse_sse_stream(chunks: Iterable[str]) -> list[dict[str, Any]]:
    """流式解析被任意分片切割的 Server-Sent Events (SSE) 文本块序列。"""
    events: list[dict[str, Any]] = []
    buf = ""

    for chunk in chunks:
        if not chunk:
            continue
        buf += chunk
        # 统一规范化 CRLF；若末尾恰以 \r 结束，暂留到下一块以防拆开 \r\n
        if buf.endswith("\r"):
            head = buf[:-1].replace("\r\n", "\n")
            buf = head + "\r"
        else:
            buf = buf.replace("\r\n", "\n")

        while "\n\n" in buf:
            block, buf = buf.split("\n\n", 1)
            payload_str = _extract_event_data(block)
            if payload_str is None:
                continue
            if payload_str.strip() == "[DONE]":
                return events
            events.append(json.loads(payload_str))

    # 处理流末尾未附带额外 \n\n 的残余事件
    trailing = buf.replace("\r\n", "\n").strip("\r\n")
    if trailing:
        payload_str = _extract_event_data(trailing)
        if payload_str is not None and payload_str.strip() != "[DONE]":
            events.append(json.loads(payload_str))

    return events


def classify_http_retry(
    status_code: int,
    headers: dict[str, str] | None = None,
    attempt: int = 1,
    base_delay_s: float = 0.5,
    max_delay_s: float = 16.0,
) -> tuple[bool, float]:
    """根据 HTTP 状态码与响应头判定是否应当重试以及建议等待秒数。"""
    if attempt < 1:
        raise ValueError(f"attempt must be >= 1, got {attempt}")
    if base_delay_s <= 0:
        raise ValueError(f"base_delay_s must be > 0, got {base_delay_s}")
    if max_delay_s < base_delay_s:
        raise ValueError("max_delay_s must be >= base_delay_s")

    if status_code not in _RETRYABLE_STATUS_CODES:
        return False, 0.0

    if headers:
        lowered = {k.lower(): v for k, v in headers.items()}
        ra_raw = lowered.get("retry-after")
        if ra_raw is not None:
            try:
                ra_val = float(str(ra_raw).strip())
                if ra_val >= 0.0:
                    return True, min(max_delay_s, ra_val)
            except ValueError:
                pass

    backoff = base_delay_s * (2 ** (attempt - 1))
    return True, min(max_delay_s, float(backoff))
```

</details>
