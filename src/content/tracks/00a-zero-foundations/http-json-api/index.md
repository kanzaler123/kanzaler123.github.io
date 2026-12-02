---
id: http-json-api
title: HTTP、JSON 与模型 API
titleEn: HTTP, JSON & LLM APIs
stage: 系统直觉层
stageEn: Systems Intuition
stageOrder: 2
order: 2
prereqs: [python-core-eng]
crossPrereqs: []
status: todo
deliverable: 不依赖第三方 SDK 解析 HTTP/1.1 报文、构造 OpenAI 请求、处理 SSE 拆包与 429 退避策略
---

# HTTP、JSON 与模型 API

> **章节定位**：无论是调用 OpenAI / DeepSeek / Claude 云端大模型，还是连接本地部署的 `vLLM` / `SGLang` 推理服务，或是构建 Agent 工具网关，底层跑的都不是什么神秘黑魔法——全都是 **HTTP 文本报文 + JSON 数据契约 + SSE（Server-Sent Events）流式推送**。剥开 SDK 的外壳看清这三层，以后遇到 `401`、`429`、`502` 或流式截断报错，你一眼就能定位真凶。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 生活类比：把调用大模型 API 想成“寄一封带回执的挂号快递”

- **HTTP 请求（Request）** 就像寄出去的快递单 + 纸箱：
  - **方法 + URL**（`POST /v1/chat/completions`）= 寄件方式和收件地址；
  - **Headers（请求头）** = 贴在箱子外面的面单（`Authorization: Bearer sk-...` 是你的门禁通行证，`Content-Type: application/json` 告诉收件人箱子里装的是 JSON）；
  - **Body（请求体）** = 箱子里真正装的内容（用 JSON 写清模型名、对话历史和参数）。
- **HTTP 状态码（Status Code）** 就像快递站回给你的三位数字暗号：**`2xx` 一切顺利、`4xx` 是你寄件人填错了（没带钥匙 `401`、格式错 `400`、寄太快限流 `429`）、`5xx` 是对面仓库着火了（`500`/`502`/`503`/`504`）**。
- **SSE 流式输出（`stream: true`）** 就像餐厅“**做好一道菜立刻上一道**”，而不是等 12 道菜全炒完才一起端上来——服务器保持同一条 HTTP 连接不断开，每生成一个 Token 就发一条 `data: {...}\n\n`，最后发一条 `data: [DONE]\n\n` 宣布上菜完毕！

### 极简可跑玩具（17 行纯 Python 构造 OpenAI 请求并解析 SSE 打字机流）

```python
import json

# 1. 所有 OpenAI SDK 底层发出去的，本质上就是这一段 JSON 字节串
payload = {
    "model": "gpt-4o-mini",
    "stream": True,
    "messages": [{"role": "user", "content": "用一句话解释 HTTP"}],
}
body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
print(f"1. 发送请求体 ({len(body_bytes)} bytes):", body_bytes.decode("utf-8"))

# 2. 模拟服务器返回的 SSE 流式响应（逐字吐出）
sse_lines = [
    'data: {"choices":[{"delta":{"content":"HTTP 是"}}]}',
    'data: {"choices":[{"delta":{"content":"客户端与服务器之间的"}}]}',
    'data: {"choices":[{"delta":{"content":"请求-响应协议。"}}]}',
    "data: [DONE]",
]
tokens = [json.loads(l[6:])["choices"][0]["delta"]["content"]
          for l in sse_lines if l.startswith("data: ") and l != "data: [DONE]"]
print("2. 拼接后的模型回复:", "".join(tokens))
```

### 记住这 3 个词

1. **无状态报文（Stateless Request/Response）**：HTTP 本身不记你的历史对话——所以多轮聊天时，客户端每次都得把完整 `messages` 历史数组重新塞进 JSON 发给模型！
2. **状态码分治（4xx vs 429 vs 5xx）**：`400/401/403/404` 是确定性错误，重试 100 次也会失败；只有 `429`（限流，优先看 `Retry-After`）和 `5xx/408` 才值得做指数退避重试。
3. **字节流拆包（TCP Stream Framing）**：网络底层 TCP 只保证字节有序到达，**不保证一次 `recv()` 恰好是一整条完整 JSON**——解析 SSE 必须按行/空行缓冲拼接，绝不能直接 `json.loads(chunk)`！

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

哪怕你以后用现成的 `openai`、`httpx` 或 `litellm` SDK，如果不懂底层的 HTTP/JSON/SSE 协议，线上立刻会踩中三个高频大坑：

1. **盲目重试引发“重试风暴”与封号**：捕获所有异常一律 `for _ in range(5): retry()`，把明明是参数拼错（`400`）或密钥无效（`401`）的请求狂重发 5 倍，或者在收到 `429 Too Many Requests` 时无视服务端返回的 `Retry-After` 头继续猛砸，直接触发风控封禁。
2. **流式半包崩溃（`JSONDecodeError: Unterminated string`）**：测试短回复时一个 TCP 包刚好装下整条 `data: {...}`，上线遇到长中文或高并发网络分片，单条 SSE 事件被拆成两半到达，朴素的逐块解析代码当场崩溃。
3. **编码与结构契约踩雷**：不理解 UTF-8 编码、`ensure_ascii=False`、大小写不敏感的 HTTP Header（`Retry-After` vs `retry-after`），或在多轮对话里把 `role` 写错/漏掉 `Content-Type: application/json`，调半天不知道服务端为什么报 `422 Unprocessable Entity`。

```mermaid
sequenceDiagram
    participant Client as Agent / Python 客户端
    participant Gateway as LLM API 网关 (vLLM / OpenAI)

    Client->>Gateway: POST /v1/chat/completions<br/>Headers: Authorization: Bearer sk-..., Content-Type: application/json<br/>Body: {"model":"...", "messages":[...], "stream": true}
    alt 密钥错 / 参数非法 (400 / 401)
        Gateway-->>Client: HTTP/1.1 401 Unauthorized (绝不重试，立刻报错)
    else 触发限流 (429)
        Gateway-->>Client: HTTP/1.1 429 Too Many Requests<br/>Retry-After: 2 (按退避策略等待后重试)
    else 正常流式返回 (200 OK)
        Gateway-->>Client: HTTP/1.1 200 OK, Content-Type: text/event-stream
        Gateway-->>Client: data: {"choices":[{"delta":{"content":"你"}}]}\n\n
        Gateway-->>Client: data: {"choices":[{"delta":{"content":"好"}}]}\n\n
        Gateway-->>Client: data: [DONE]\n\n
    end
```

---

## 2. 核心原理深挖

### 2.1 HTTP/1.1 原始报文解剖（拆开看其实只是纯文本 + 字节）

一条原始 HTTP/1.1 响应在 TCP 字节流里长这样（行尾强制是 `\r\n`，头部与正文之间由**一个空行 `\r\n\r\n`** 分隔）：

```http
HTTP/1.1 200 OK\r\n
Content-Type: application/json; charset=utf-8\r\n
X-Request-Id: req_9a8b7c\r\n
Content-Length: 42\r\n
\r\n
{"id":"chatcmpl-1","choices":[{"text":"hi"}]}
```

**四个关键规范细节（RFC 9110）**：
1. **状态行**：`<HTTP版本> <3位状态码> <可选原因短语>`，例如 `HTTP/1.1 429 Too Many Requests`（原因短语可能含空格，甚至在 HTTP/2 降级时为空）。
2. **Header 键大小写不敏感**：`Content-Type`、`content-type`、`CONTENT-TYPE` 完全等价，解析器工程惯例是统一 `.lower()` 归一化。
3. **Header 值可能包含冒号**：例如 `Date: Wed, 02 Dec 2026 06:00:00 GMT` 或自定义 URL，必须用 `line.split(":", 1)` 只按第一个冒号切分！
4. **Body 是原始字节（`bytes`）**：协议层不做假设，只有当 `Content-Type` 标明为 `application/json` 或文本时，上层才用 UTF-8 解码成字符串再反序列化。

### 2.2 AI 工程高频 HTTP 状态码决策矩阵

| 状态码 | 含义 | 归责方 | 是否应该重试？ | 生产级处置策略 |
| :---: | :--- | :---: | :---: | :--- |
| **`200`** | OK 请求成功 | — | 否 | 正常解析 JSON 或持续读取 SSE 流 |
| **`400` / `422`** | 请求体格式/字段非法 | 客户端 | **绝不重试** | 检查 `messages` 结构、JSON 语法、上下文是否超长 |
| **`401` / `403`** | 密钥无效或无权限 | 客户端 | **绝不重试** | 检查 `Authorization: Bearer ...`、`OPENAI_API_KEY` 与模型权限 |
| **`404`** | URL 路径或模型名不存在 | 客户端 | **绝不重试** | 检查是否漏写 `/v1` 前缀或拼错 `model` 名称 |
| **`408`** | 请求超时 | 网络/端到端 | **可重试** | 指数退避，同时检查是否需要适当调大读超时 |
| **`429`** | 触发速率/配额限流 | 双方流量 | **应该重试** | **优先遵循 `Retry-After` 响应头**；无此头则执行带上限的指数退避 + 随机抖动 |
| **`500/502/503/504`** | 服务端异常/网关超时 | 服务端 | **应该重试** | 指数退避重试（需注意非幂等写操作的去重/Idempotency Key） |

### 2.3 JSON 契约与 OpenAI Chat Completions 行业事实标准

如今几乎所有主流闭源与开源推理引擎（OpenAI、vLLM、SGLang、Ollama、DeepSeek、Qwen）都对齐了同一套 **OpenAI Chat Completions JSON 契约**：

- **核心请求字段**：
  - `model` (`str`)：目标模型 ID；
  - `messages` (`list[dict]`)：有序消息数组，每条含 `role`（`system` / `user` / `assistant` / `tool`）和 `content`；
  - `stream` (`bool`)：是否启用 SSE 流式返回；
  - `temperature` / `max_tokens`：可选生成控制参数（未指定时**不要传 `null` 字段**，直接省略最稳妥，避免某些严格兼容网关报错）。
- **JSON 与 Python 的细微差异**：JSON 只支持双引号字符串（单引号非法！）、不支持尾随逗号、`True/False/None` 对应 `true/false/null`，且严格规范（RFC 8259）不允许 `NaN`/`Infinity`。

### 2.4 SSE（Server-Sent Events）流式协议与拆包缓冲

当 `stream=True` 时，服务端返回 `Content-Type: text/event-stream`，每条事件由若干 `field: value` 行组成，以**空行 `\n\n`** 结束：

- `data: <payload>`：真正的数据载荷（`data:` 后若有 1 个空格按规范剥离，多行 `data:` 用 `\n` 拼接）；
- `: keep-alive`：以冒号开头的行是**注释心跳**，专门用于防止中间 Nginx/负载均衡断开空闲连接，解析器必须忽略；
- `data: [DONE]`：OpenAI 生态约定的流结束哨兵信号，收到后应立即停止解析并优雅关闭流。

---

## 3. 工程实战与最小可运行代码

下面这段完全零依赖（仅用标准库 `http.server` + `urllib.request` + `json`）的代码在本地临时端口启动一个迷你 OpenAI 兼容 Mock 服务端，并发出一条真实 HTTP POST 请求验证非流式与 SSE 流式端到端通信。保存为 `mini_llm_http_demo.py` 直接运行：

```python
"""零依赖本地 HTTP + SSE 迷你大模型网关端到端演示。"""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MiniLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass  # 保持演示输出整洁

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req_body = json.loads(self.rfile.read(length).decode("utf-8"))
        user_text = req_body["messages"][-1]["content"]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()

        for tok in ["收到：", user_text, " -> ", "HTTP+SSE 打通!"]:
            chunk = {"choices": [{"delta": {"content": tok}}]}
            frame = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), MiniLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        payload = json.dumps({
            "model": "demo-mini",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello Infra"}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Authorization": "Bearer sk-demo", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            print("Status:", resp.status, "| Content-Type:", resp.headers.get("Content-Type"))
            assembled = []
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line == "data: [DONE]":
                    break
                if line.startswith("data: "):
                    assembled.append(json.loads(line[6:])["choices"][0]["delta"]["content"])
            print("Streamed Reply:", "".join(assembled))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
```

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **RFC 9110（HTTP 语义规范）**、**RFC 8259（JSON 规范）**、**W3C Server-Sent Events 规范** 与 **`openai/openai-python` 官方 SDK 源码** 放在同一坐标系里，你会发现现代 LLM API 生态之所以如此简洁且通用，全靠**文本协议的可观测性 + 分层解耦**：

1. **RFC 9110 & MDN HTTP Guide（契约与幂等性）**：HTTP 之所以统治互联网 30 年，在于它把“传输元数据（Headers/Status）”与“业务载荷（Body）”清晰分离——网关、CDN、代理服务器（Nginx/Envoy）和负载均衡器无需解包加密的业务逻辑，光看状态码与 `Retry-After` / `Content-Type` 就能完成限流、熔断与路由。
2. **`openai/openai-python` 核心源码拆解**：
   - `src/openai/_base_client.py`：核心重试器 `_should_retry(response)` 严格执行本节的决策矩阵——仅重试 `408 / 409 / 429 / >=500`，并优先解析 `Retry-After`（或 `retry-after-ms`）响应头；若无该头则按指数退避 + 25% 随机抖动（Jitter）防止惊群效应。
   - `src/openai/_streaming.py`（`SSEDecoder`）：绝不对底层 TCP chunk 直接 `json.loads`，而是维护行缓冲与 `data` 列表，严格遵循 W3C SSE 状态机，遇到空行才派发一条完整 `ServerSentEvent`，遇到 `[DONE]` 终止迭代。
3. **为什么大模型选择 SSE 而不是 WebSocket？**：大模型文本生成绝大多数是<strong>“一次提问 → 单向持续推送 Token”</strong>的模式。SSE 直接跑在标准 HTTP 之上，天然兼容所有企业防火墙、HTTP/2 多路复用与标准鉴权头，无需像 WebSocket 那样维护复杂的双工连接升级协议（直到真正需要全双工实时语音打断时，才转向 WebSocket / WebRTC）。

### 4.2 跨阶段衔接

- **紧接同阶段下一层**：进入 [testing-debugging](/notes/00a-zero-foundations/testing-debugging/)，学会如何用依赖注入/Mock 测试 HTTP API 客户端而不消耗真实 Token 费用，并在日志里安全脱敏 `Bearer sk-...`；
- **直通阶段 0 协议层**：在 [network-sse-rpc](/notes/00-foundations/network-sse-rpc/) 中，本节的同步 HTTP+SSE 将升级为高并发异步连接池、客户端断连即时取消与 JSON-RPC 2.0；
- **直通阶段 1 Agent 核心**：在 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 中，你将直接在 OpenAI JSON Schema 上构建工具调用（Function Calling）与结构化输出自动纠错闭环。

### 4.3 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **国际标准** | RFC 9110 (HTTP Semantics) & RFC 8259 (JSON) | 报文格式、Header 大小写不敏感、状态码语义与 JSON 严格语法 | [rfc-editor.org/rfc/rfc9110](https://www.rfc-editor.org/rfc/rfc9110) |
| **权威手册** | MDN Web Docs — HTTP & Server-Sent Events | HTTP 头部、CORS、SSE 事件帧格式与注释保活机制 | [developer.mozilla.org/en-US/docs/Web/HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP) |
| **标杆源码** | `openai/openai-python` (`_base_client.py` & `_streaming.py`) | OpenAI Chat Completions JSON Schema、`SSEDecoder` 状态机与 `429 Retry-After` 退避 | [github.com/openai/openai-python](https://github.com/openai/openai-python) |
| **行业契约** | OpenAI API Reference — Chat Completions | 事实通用的大模型对话/流式/工具调用请求与响应 Schema | [platform.openai.com/docs/api-reference](https://platform.openai.com/docs/api-reference) |

---

## 5. 知识掌握清单
- [ ] 能徒手写出一条标准 HTTP/1.1 请求与响应报文，说清状态行、Header（大小写不敏感）、空行分隔与 Body 字节流
- [ ] 能背出 AI API 高频状态码（`200`/`400`/`401`/`403`/`404`/`429`/`500`/`502`/`503`/`504`）并正确区分哪些可重试、哪些绝不可重试
- [ ] 能脱离任何第三方 SDK，用纯 JSON 构造符合 OpenAI Chat Completions 契约的请求头与 UTF-8 字节体
- [ ] 理解为什么 HTTP 无状态导致多轮对话必须重传历史 `messages`（也是后续 Prefix KV Cache 存在意义的直接由来）
- [ ] 能用缓冲状态机解析被任意 TCP 分片切碎的 SSE 流（含注释心跳行与 `data: [DONE]` 终止符）
- [ ] 掌握 `429 Retry-After` 优先读取与带上限指数退避策略，杜绝盲目重试风暴

---

## 6. 红灯驱动动手 Kata
本节点提供一套 **Tier 0 纯 Python 标准库红灯驱动 Kata**，带你徒手实现 HTTP/1.1 报文解析器、OpenAI 请求构造器、抗任意拆包的 SSE 解析器以及 `429/5xx` 重试决策器：

1. **启动红灯（初始应为 `[TODO]`）**：
   ```bash
   python scripts/run-labs.py --node http-json-api
   ```
2. **先跑故障演练，亲眼目睹“盲目重试 401/无视 Retry-After”与“TCP 半包把 SSE 解析直接炸崩”**：
   ```bash
   python scripts/run-labs.py --node http-json-api --mode bugs
   ```
3. **编辑 [`labs/exercise.py`](./labs/exercise.py)**，对照 [`labs/README.md`](./labs/README.md) 里的分级提示完成全部 `# TODO(Kata)`，直到 5/5 单元测试（含本地回环 HTTP 端到端测试）全绿：
   ```bash
   python scripts/run-labs.py --node http-json-api
   ```
4. **对照参考实现验证**（不写入掌握记录）：
   ```bash
   python scripts/run-labs.py --node http-json-api --mode solution --no-record
   ```

---

## 7. 过关自检题（含折叠参考要点）

1. **既然大模型已经在上一轮回复了用户，为什么第 2 轮调用 `/v1/chat/completions` 时客户端还要把第 1 轮的 `user` 和 `assistant` 消息全部重新放进 `messages` 数组发过去？**

<details>
<summary>参考思路与关键要点</summary>

- HTTP 协议与 OpenAI Chat Completions 接口本身是 **无状态（Stateless）** 的——服务端（以及背后的多台分布式 GPU 推理节点）默认不持久化你的聊天上下文，每次请求都只根据当次传入的完整 `messages` 列表计算回复。
- 这也是为什么多轮长对话的输入 Token 成本会随轮次呈平方级增长，进而催生了后续阶段要学的 **Context 压缩（`context-compiler`）** 与推理引擎端的 **Prefix KV Cache 复用（`agentic-prefix-kv`）**。

</details>

2. **客户端收到 `HTTP 401 Unauthorized`、`HTTP 429 Too Many Requests`（带 `Retry-After: 5`）与 `HTTP 503 Service Unavailable` 时，重试器应分别如何处理？**

<details>
<summary>参考思路与关键要点</summary>

- **`401 Unauthorized`**：认证凭证错误，属于确定性客户端故障，**绝不重试**，立即向上抛出错误并提醒检查 `API_KEY`。
- **`429 Too Many Requests`（带 `Retry-After: 5`）**：属于可恢复限流，**应该重试**，且应优先遵守服务端告知的等待时长（`5 s`，受最大上限约束），而不是立刻重发或固定等 0.1 s。
- **`503 Service Unavailable`**：服务端过载或短暂重启，**应该重试**，采用带上限的指数退避（例如 `0.5s -> 1s -> 2s -> 4s` 并加随机抖动）逐步试探恢复。

</details>

3. **在流式读取 LLM 响应时，为什么不能对网络层每次 `read()` 返回的 `chunk` 直接做 `json.loads(chunk.removeprefix("data: "))`？**

<details>
<summary>参考思路与关键要点</summary>

- TCP 是<strong>面向字节流（Byte Stream）</strong>而非面向消息的协议：服务端一次性写入的 `data: {"content":"你好"}\n\n` 在经过内核缓冲区、MTU 分片和路由器后，客户端可能第一次只收到 `data: {"cont`，第二次才收到 `ent":"你好"}\n\n`（半包），或者一次收到两条连在一起的事件（粘包）。
- 直接对单个 `chunk` 做 JSON 解析必然在半包/粘包时抛出 `JSONDecodeError`。正确解法是在客户端维护字符串缓冲区，按 SSE 帧边界（空行 `\n\n`）切分出完整事件后再解析。

</details>

4. **为什么解析 HTTP 响应头时必须先把 Header 名统一转小写，且必须用 `split(":", 1)` 而不是 `split(":")`？**

<details>
<summary>参考思路与关键要点</summary>

- RFC 9110 规定 HTTP Header 字段名大小写不敏感，上游网关或代理随时可能把 `Retry-After` 改写成 `retry-after` 或 `RETRY-AFTER`；若不统一小写归一化，代码在测试环境正常、上线经过 Nginx/CDN 后就会突然读不到 Header。
- Header 的**值**中合法包含冒号（例如时间 `Date: Wed, 02 Dec 2026 08:00:00 GMT` 或回调 URL `Location: https://example.com:8443/cb`），若用不限次数的 `split(":")` 会直接解包报错或截断值，必须限定最大切分次数为 `1`。

</details>
