---
id: network-sse-rpc
title: HTTP/SSE 与 RPC 协议
titleEn: HTTP, SSE & JSON-RPC
stage: 协议隔离层
stageEn: Protocols & Isolation
stageOrder: 2
order: 1
prereqs: [python-asyncio]
crossPrereqs: [http-json-api]
status: todo
deliverable: 手写支持客户端断连即取消后台任务的 SSE 流式接口与最小 JSON-RPC 2.0 帧解析器
---

# HTTP/SSE 与 RPC 协议

> **章节定位**：LLM 流式输出底层是 **HTTP/1.1 Chunked + SSE**，MCP（Model Context Protocol）工具协议底层是 **JSON-RPC 2.0（over stdio / Streamable HTTP）**，高吞吐推理网关底层是 **连接池 Keep-Alive + 细粒度超时 + 断连取消传播**。看懂线上每一字节的线协议（Wire Protocol），才能真正掌控 SDK 黑盒之下的稳定性。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

大模型聊天时为什么字是一个个“蹦”出来的，而 Agent 调用多个工具时为什么不会把结果张冠李戴？只需两个生活画面：

- **SSE 流式输出（回转寿司传送带）**：普通 HTTP 就像点一桌满汉全席，厨房必须做完 20 道菜才端上来（等 25 秒）；SSE 则是做好一贯寿司（一个 Token）就顺着**同一条连接**推一盘出来，每盘用<strong>空行（`\n\n`）</strong>隔开。只要客人离座（点击“停止生成”），服务员必须立刻喊停后厨，别再浪费昂贵 GPU 算力！
- **JSON-RPC 2.0 多路复用（咖啡店取餐号 `id`）**：你同时点了 1 杯冰美式（30 秒）和 1 份现烤华夫饼（5 分钟），店员给你 `#1` 和 `#2` 两张号牌。尽管华夫饼慢、美式先出，但只要每个包裹都贴着号牌 `id`，谁先回来都不会发错人；而“WiFi 密码已更新”这类广播（**Notification**）没有号牌，也绝不需要回复。

运行下面 16 行代码，亲眼体验网络数据包被随机截断成碎片后，SSE 如何靠 `\n\n` 完美拼回完整消息：

```python
# 模拟网络把两条 SSE 消息在奇怪的字节位置切成了 3 段碎片
chunks = ["data: 你", "好\n\ndata: 世", "界\n\n"]
buf = ""
events = []

for piece in chunks:
    buf += piece
    while "\n\n" in buf:             # 只有见到空行才算收到一整帧！
        frame, buf = buf.split("\n\n", 1)
        if frame.startswith("data: "):
            events.append(frame[6:])

print("按空行重组出的完整 Token 帧:", events)  # ['你好', '世界']
```

**进入本节前记住这 3 个词**：
1. **帧定界（Framing）**：网络传输是没有边界的字节流，SSE 用空行 `\n\n` 切帧，MCP 本地管道用换行 `\n` 切 JSON 帧。
2. **请求号关联（JSON-RPC `id`）**：并发发出多条工具调用时，靠 `id` 把乱序返回的响应精准配回原来的等待者；没 `id` 的是通知（禁止回包）。
3. **断连止损（Disconnect Cancel）**：前端一旦断开连接，服务端必须毫秒级取消后台模型生成，立刻释放显存 KV-Cache。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在真实 LLM 服务与 Agent 网关线上，下面四类“隐蔽杀手”每天都在烧钱和引发 P0 故障：

1. **首字延迟（TTFT）与总延迟的 50× 体感差距**：推理引擎生成 1000 tokens（按 40 tok/s 计）需 `25 s`。传统一次性 JSON 响应会让用户盯着白屏干等 25 秒，极易撞穿 Nginx/CDN 默认 30–60 s 网关超时；使用 SSE 流式传输，首字在 `~300 ms` 即可落屏。
2. **客户端已断连，服务端 GPU 仍在“幽灵解码”**：用户在前端点击“停止生成”或关闭页面后，TCP `FIN` 已经发到网关，但如果服务端流式生成器没有监听 ASGI `http.disconnect` 并把取消信号向下游传播，vLLM/SGLang 还会继续白白占用 KV-Cache 槽位和算力跑完剩下 20 秒！
3. **只配连接超时不配读超时，协程池被“半死连接”慢慢耗干**：TCP 握手（`connect`）在 50 ms 内成功了，但上游推理节点卡死在超长 Prefill 或半途掉包不再吐字。如果客户端没设 `read timeout`（相邻两个字节块之间的最大静默间隔），协程和连接槽就会**永久挂死**。
4. **Nginx 缓冲吃掉流式体验**：忘记在 SSE 响应头设置 `X-Accel-Buffering: no` 与 `Cache-Control: no-cache`，反向代理默认攒满 `4 KB` 缓冲才向下游刷盘，流式打字机变成“每 5 秒憋出一大段”。

```mermaid
sequenceDiagram
    participant C as Client (httpx AsyncClient)
    participant S as API Server (FastAPI / ASGI)
    participant W as Inference Worker (GPU Task)

    C->>S: POST /v1/chat/completions (stream=true, Keep-Alive)
    S->>W: Spawn Decode Task (Reserve KV-Cache)
    S-->>C: HTTP/1.1 200 OK (text/event-stream, chunked)
    loop Token Streaming
        W-->>S: yield token delta
        S-->>C: SSE Frame (data delta + blank line)
    end
    C-xS: User Clicks Stop (TCP FIN / Close Stream)
    S->>W: ASGI http.disconnect → task.cancel()
    W->>W: finally Abort Decode & Free KV-Cache (under 100ms)
```

## 2. 核心原理深挖

### 2.1 HTTP/1.1 Keep-Alive、Chunked 编码与超时四件套

每次新建一条 HTTPS 短连接，都要经历 **TCP 三次握手（$1\text{ RTT}$）+ TLS 1.3 握手（$1\text{ RTT}$）**。在跨城/跨云 RTT 为 `30–80 ms` 的网络中，仅建连就会吃掉 `60–160 ms`。HTTP/1.1 默认开启 `Connection: keep-alive`：客户端连接池维护复用队列，后续请求直接跳过握手（建连耗时降为 `0 ms`）。

对于未知总长度的流式响应，HTTP/1.1 无法提前填写 `Content-Length`，必须启用 **分块传输编码（`Transfer-Encoding: chunked`）**，其线协议格式为若干 `<十六进制长度>\r\n<数据载荷>\r\n`，最后以 `0\r\n\r\n` 封尾。

面向 LLM/Agent 的 HTTP 客户端（以 `httpx.Timeout` 为例）必须精确区分四个超时维度，而非粗暴给一个总超时：

| 超时参数 | 精确含义 | 面向 LLM 流式场景的推荐配置与陷阱 |
| :--- | :--- | :--- |
| **`connect`** | TCP + TLS 建连上限 | 短超时（`3–5 s`），网络不通应快速失败切换备用节点 |
| **`read`** | **相邻两次读到字节的最大静默时间** | 中等超时（`15–60 s`，需覆盖最长 Prefill TTFT），既不误杀长文本流，又能抓出半途假死 |
| **`write`** | 单次向内核发送缓冲写数据的阻塞上限 | 短超时（`5–10 s`），大 Prompt / 图片上传超时保护 |
| **`pool`** | 等待本地连接池释放空闲连接槽的排队上限 | 短超时（`2–5 s`），及时暴露并发过载而非无限堆积 |

### 2.2 SSE（Server-Sent Events）线协议与断连取消机制

SSE 建立在标准 HTTP/1.1（或 HTTP/2）响应流之上，核心规范极其克制：

- **必选响应头**：`Content-Type: text/event-stream; charset=utf-8`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`。
- **帧语法**：纯 UTF-8 文本，每个事件由一个或多个 `field: value\n` 行组成，以<strong>空行（`\n\n` 或 `\r\n\r\n`）</strong>作为事件定界符。标准字段仅 4 个：`event`（事件类型，默认 `message`）、`data`（载荷，多行以 `\n` 拼接）、`id`（断线重连游标，重连时客户端自动带 `Last-Event-ID` 请求头）、`retry`（重连毫秒数）。以冒号 `:` 开头的行（如 `: keepalive\n\n`）是注释帧，专门用于防止负载均衡器关闭空闲连接。
- **TCP 流式拆包/粘包陷阱**：TCP 是**无消息边界的字节流**！客户端一次 `recv()` 可能拿到半个 JSON、或者粘在一起的 4 个 `data:` 事件，甚至截断一个 3 字节中文 UTF-8 字符。因此手写 SSE 解析器必须用增量 UTF-8 解码器 + 行缓冲，严格按 `\n\n` 切帧后再 `json.loads`。
- **服务端断连检测（ASGI 机制）**：在 Starlette/FastAPI 的 `StreamingResponse` 内部，框架并发启动两个协程——一个消费业务异步生成器，另一个阻塞等待 ASGI `receive()` 返回 `{"type": "http.disconnect"}`。一旦收到断连事件，立即取消生成协程，向生成器注入 `asyncio.CancelledError` / `GeneratorExit`。**前提**：如果业务生成器内部卡在同步阻塞调用（未 `await`），取消信号根本无法及时送达！

### 2.3 JSON-RPC 2.0 线协议与异步乱序多路复用

**JSON-RPC 2.0** 是传输层无关的轻量级 RPC 规范，也是 **MCP 协议** 的全部消息骨架（over stdio 时以换行分隔 NDJSON，over HTTP 时配合 POST + SSE）。它只有四种合法帧结构：

| 帧类型 | 必须字段 | 关键约束与 MCP 对应实例 |
| :--- | :--- | :--- |
| **Request（请求）** | `jsonrpc: "2.0"`, `id`, `method`, (`params`) | `id` 可为整数或字符串；服务端**必须**返回同 `id` 响应。如 `tools/list`、`tools/call` |
| **Notification（通知）** | `jsonrpc: "2.0"`, `method`, (`params`) | **严禁包含 `id`**；服务端**严禁**回复任何响应。如 `notifications/initialized`、`notifications/progress` |
| **Success Response** | `jsonrpc: "2.0"`, `id`, `result` | `result` 与 `error` 互斥，不可同时存在 |
| **Error Response** | `jsonrpc: "2.0"`, `id`, `error: {code, message, data?}` | 标准错误码：`-32700` Parse error、`-32600` Invalid Request、`-32601` Method not found、`-32602` Invalid params、`-32603` Internal error |

在单一管道（如 MCP `stdio`）上并发发送 5 个耗时不同的工具调用时，先发出的请求未必先返回。生产级客户端采用 **请求 ID 多路复用（Multiplexing）** 模式：维护一张在途映射表 `pending: dict[int, asyncio.Future]`，发送方为每个请求分配递增 `id` 并注册 `Future` 后立刻返回等待；单一后台读循环不断解析到达的 JSON 行，按 `msg["id"]` 精准找到对应 `Future` 调用 `set_result()` 或 `set_exception()`，彻底解耦收发顺序。

### 2.4 实时通信协议选型矩阵

| 维度 | HTTP Short/Long Polling | SSE (`text/event-stream`) | WebSocket (`ws://` / `wss://`) | gRPC (HTTP/2 + Protobuf) |
| :--- | :--- | :--- | :--- | :--- |
| **通信方向** | 半双工（客户端轮询） | **单向推送**（服务端 → 客户端） | **全双工**（双向实时帧） | 全双工流（Unary / Server / Client / Bidi） |
| **网关/CDN 穿透** | 极佳（纯 HTTP） | **极佳**（纯 HTTP，天然支持鉴权/限流） | 中等（需 `101 Upgrade`、长连接状态粘性） | 需 HTTP/2 代理支持 |
| **负载格式与开销** | JSON 文本，高频请求头浪费 | UTF-8 文本，单次建连开销极低 | 文本或二进制，帧头仅 2–14 字节 | 强类型二进制 Protobuf，序列化极快 |
| **内建断线续传** | 手动实现 | 原生 `id` + `Last-Event-ID` | 需业务层手写心跳与游标恢复 | 需业务层设计重试与游标 |
| **AI/Agent 最佳场景** | 长异步批处理任务轮询 | **LLM 文本流式输出、MCP 进度推送** | **实时语音/视频多模态打断（Live API）** | 集群内 Router ↔ 推理引擎 / 微服务间 RPC |

## 3. 工程实战与最小可运行代码

### 实战 1：最小异步 JSON-RPC 2.0 乱序多路复用器（纯标准库，直接运行）

保存为 `jsonrpc_mux_demo.py` 直接 `python jsonrpc_mux_demo.py`，演示 5 个并发请求按耗时倒序返回时按 `id` 精准匹配，以及 Notification 和 `-32601` 错误处理。

```python
import asyncio, json, time


async def rpc_server_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    write_lock = asyncio.Lock()

    async def send(obj: dict):
        async with write_lock:
            writer.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
            await writer.drain()

    async def dispatch(msg: dict):
        if "id" not in msg:  # 规范：Notification 严禁回包
            print(f"[Server] Notification: {msg.get('method')} {msg.get('params')}")
            return
        req_id, method, params = msg["id"], msg.get("method"), msg.get("params") or {}
        if method == "slow_echo":
            await asyncio.sleep(float(params.get("delay", 0.05)))
            await send({"jsonrpc": "2.0", "id": req_id, "result": params})
        else:
            await send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown: {method}"}})

    async with asyncio.TaskGroup() as tg:
        while line := await reader.readline():
            try:
                tg.create_task(dispatch(json.loads(line)))
            except json.JSONDecodeError:
                await send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
    writer.close()
    await writer.wait_closed()


class JsonRpcClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader, self._writer, self._next_id = reader, writer, 0
        self._pending: dict[int, asyncio.Future] = {}
        self._task = asyncio.create_task(self._read_loop())

    async def _read_loop(self):
        while line := await self._reader.readline():
            msg = json.loads(line)
            fut = self._pending.pop(msg.get("id"), None)
            if fut and not fut.done():
                fut.set_exception(RuntimeError(msg["error"])) if "error" in msg else fut.set_result(msg["result"])

    async def send_frame(self, frame: dict):
        self._writer.write((json.dumps(frame) + "\n").encode())
        await self._writer.drain()

    async def call(self, method: str, params: dict | None = None, timeout: float = 2.0):
        self._next_id += 1
        req_id = self._next_id
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        await self.send_frame({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError:
            self._pending.pop(req_id, None)
            raise

    async def close(self):
        self._writer.close()
        await self._writer.wait_closed()
        self._task.cancel()


async def main():
    srv = await asyncio.start_server(rpc_server_handler, "127.0.0.1", 0)
    reader, writer = await asyncio.open_connection("127.0.0.1", srv.sockets[0].getsockname()[1])
    cli = JsonRpcClient(reader, writer)
    await cli.send_frame({"jsonrpc": "2.0", "method": "notifications/initialized"})

    t0 = time.perf_counter()
    delays = [0.25, 0.20, 0.15, 0.10, 0.05]  # 故意倒序耗时，验证并发乱序精确还原
    res = await asyncio.gather(*[cli.call("slow_echo", {"msg": f"t-{i+1}", "delay": d}) for i, d in enumerate(delays)])
    print(f"[Client] 5 RPCs done in {(time.perf_counter()-t0)*1000:.1f}ms (serial=750ms) -> {res}")
    try:
        await cli.call("missing_tool")
    except RuntimeError as e:
        print(f"[Client] Expected RPC error: {e}")
    await cli.close()
    srv.close()
    await srv.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
```

### 实战 2：FastAPI SSE 断连即取消后台生成（`uvicorn sse_cancel_server:app --port 8000`）

```python
import asyncio, json, time
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()


@app.get("/stream")
async def stream_tokens(request: Request):
    async def token_generator():
        t0 = time.perf_counter()
        try:
            for idx in range(1, 50):
                if await request.is_disconnected():
                    break
                yield f"id: {idx}\nevent: delta\ndata: {json.dumps({'token_id': idx, 'text': f'tok_{idx} '})}\n\n"
                await asyncio.sleep(0.08)
            else:
                yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            print(f"[Server] Cancelled at {(time.perf_counter()-t0)*1000:.1f}ms -> releasing GPU KV slot!")
            raise
        finally:
            print("[Server] Generator cleanup completed (no zombie decode).")

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **JSON-RPC 2.0 规范**、**HTTP/1.1 Chunked & WHATWG SSE 规范**，以及 **`modelcontextprotocol/python-sdk`**、**`vllm` / `sglang`**、**`encode/starlette`**、**`encode/httpx`**、**`openai-python`** 贯通起来，你会发现 AI 与 Agent 基础设施的通信层并不复杂——它就是一张围绕<strong>“帧边界（Framing）× 并发关联（Correlation）× 全链路取消（Cancellation）× 连接池复用（Pooling）”</strong>四根支柱搭起来的协议栈：

1. **流式字节的帧定界（Framing over Byte Stream）**：TCP 与 Unix 管道（`stdio`）都是无边界的字节流。上层必须约定明确的帧定界符与增量解码状态机——MCP `stdio` 约定**单行换行分隔 JSON（NDJSON，`\n` 定界）**，因此严禁 JSON 内部出现未转义换行，更严禁服务端往 `stdout` 打任何调试日志；HTTP SSE 约定**空行（`\n\n` 或 `\r\n\r\n`）定界**，并配合 `X-Accel-Buffering: no` 击穿 Nginx 缓冲。
2. **全链路取消传播（End-to-End Cancellation Propagation）**：在推理与 Agent 系统中，网络协议层绝非单纯的“搬运管道”，而是**算力止损阀门**。从前端用户点击 Stop 发出 TCP `FIN`，到 Starlette 捕获 ASGI `http.disconnect`，再到 vLLM/SGLang 向 GPU 调度器投递 `abort(request_id)` 释放 KV-Cache 块，或者 MCP 客户端发送 `notifications/cancelled` 触发工具端 `CancelScope.cancel()`——任何一环断链，都会直接演变成白烧 GPU 显存与算力的“幽灵解码”或失控工具调用。
3. **两条核心传输路径的协议对照**：

| 维度 | LLM 推理流（vLLM / SGLang / OpenAI SSE） | Agent 工具协议（MCP `stdio` vs Streamable HTTP） |
| :--- | :--- | :--- |
| **底层传输与帧格式** | `POST /v1/chat/completions` + `Transfer-Encoding: chunked` + SSE `data: {...}\n\n` + `data: [DONE]\n\n` | `stdio`：NDJSON 行帧；Streamable HTTP：单一 `/mcp` 端点，`POST` 返回 JSON 或升级 SSE，`GET` 承接服务端主动推送 |
| **并发与乱序复用** | 一条 HTTP/1.1 连接同一时刻承载 1 个流（靠 `httpx` 连接池多连接并行）；HTTP/2 可单连多流 | 单条 `stdio` 管道或 HTTP 会话内靠 JSON-RPC `id`（整数/字符串）关联乱序响应 |
| **取消与止损语义** | 客户端关闭 TCP → ASGI `http.disconnect` → 触发生成器 `CancelledError` → 调引擎 `abort_request()` 释放 KV 槽位 | 客户端发无 `id` 的 JSON-RPC Notification `notifications/cancelled`（含目标 `requestId`）→ 服务端取消对应 `CancelScope` |
| **断线续传 / 会话关联** | 通常由上层应用基于已收 token 重发或截断 | Streamable HTTP 通过 `Mcp-Session-Id` 绑定会话，并通过 SSE `id:` + `Last-Event-ID` 恢复断线遗漏事件 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `modelcontextprotocol/python-sdk`：JSON-RPC 2.0 双传输与精准取消闭环
- **关键模块路径**：
  - `src/mcp/shared/session.py`（`BaseSession`、`send_request`、`_receive_loop`、`_in_flight`）
  - `src/mcp/client/stdio/__init__.py` 与 `src/mcp/server/stdio.py`（NDJSON `stdio` 传输层）
  - `src/mcp/client/streamable_http.py` 与 `src/mcp/server/streamable_http.py`（Streamable HTTP + SSE 传输层）
  - `src/mcp/types.py`（`JSONRPCRequest`、`JSONRPCNotification`、`CancelledNotification`）
- **核心机制与工程取舍**：
  1. **协议层与传输层彻底解耦**：`BaseSession` 完全不关心底层是 `stdio` 还是 Streamable HTTP，它只面向一对 AnyIO 内存流 `(read_stream, write_stream)` 读写 `SessionMessage`。发送请求时递增 `_request_id`，在 `_response_streams[request_id]` 挂好一对 `MemoryObjectStream` 后立即发包并等待结果；后台 `_receive_loop` 收到回包时按 `message.id` 精准唤醒对应调用方，实现单管道完全乱序多路复用。
  2. **从旧版双端点 SSE 到 Streamable HTTP（MCP 2025-03-26 演进）**：旧版 HTTP+SSE 强迫客户端先 `GET /sse` 维持长连接再另发 `POST /messages`，在无状态云网关/Serverless 上极难路由与扩缩容；`streamable_http.py` 统一收口到单一 `/mcp` 端点——简单请求直接 `POST` 回 `application/json`，需要流式进度推送（`notifications/progress`）的长工具调用则由服务端把同一 `POST` 响应无缝升级为 `text/event-stream` SSE，并支持 `Mcp-Session-Id` 与 `Last-Event-ID` 事件重放。
  3. **`notifications/cancelled` 取消契约**：当客户端取消或超时某次 `tools/call` 时，按协议发送 `{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":id,"reason":"..."}}`（无 `id`，属于 Notification）；服务端在 `_receive_loop` 中定位 `_in_flight[requestId]` 并调用其 `cancel_scope.cancel()`，且按规范**不得**再对已取消请求返回任何成功/错误响应，避免竞态污染客户端状态机。

#### 2. `vllm-project/vllm` & `sgl-project/sglang`：SSE 吐字与断连即刻释放 GPU 槽位
- **关键模块路径**：
  - `vllm`：`vllm/entrypoints/openai/serving_chat.py`（`chat_completion_stream_generator`）、`vllm/entrypoints/openai/api_server.py`（`with_cancellation` 断连监听装饰器）、`vllm/v1/engine/async_llm.py`（`AsyncLLM.generate` 与 `abort()`）
  - `sglang`：`python/sglang/srt/entrypoints/openai/serving_chat.py`（流式分片组装）、`python/sglang/srt/entrypoints/http_server.py`（`StreamingResponse`）、`python/sglang/srt/managers/tokenizer_manager.py`（`abort_request` 投递 ZMQ `AbortReq` 到 `Scheduler`）
  - 底层支撑：`encode/starlette` 的 `starlette/responses.py`（`StreamingResponse.__call__` 与 `listen_for_disconnect`）以及 `openai/openai-python` 的 `src/openai/_streaming.py`（`SSEDecoder`）
- **核心机制与工程取舍**：
  1. **线协议细节**：vLLM/SGLang 在每个新生成的增量 token 到达后，拼出 OpenAI `ChatCompletionStreamResponse` JSON，严格按 `f"data: {data}\n\n"` 输出，最后一个分片携带 `finish_reason`（以及可选的 `usage` 块），最终以哨兵帧 `"data: [DONE]\n\n"` 结束流；客户端 `openai/_streaming.py` 中的 `SSEDecoder` 用增量行状态机兼容 `\r\n`/`\n`、多行 `data:` 拼接、跳过 `:` 注释心跳行并识别 `[DONE]`。
  2. **毫秒级止损链路（为什么不能等下一次 `yield`）**：在 `starlette/responses.py` 中，`StreamingResponse` 通过 `anyio.create_task_group()` 并发运行 `stream_response` 与 `listen_for_disconnect`。当客户端断开 TCP，ASGI 服务器（uvicorn）立刻向 `receive()` 推送 `{"type": "http.disconnect"}`，`listen_for_disconnect` 随即取消整个 `TaskGroup`，将 `asyncio.CancelledError` 注入 vLLM/SGLang 的异步生成器；生成器在 `finally` 块里立刻调用 `engine.abort(request_id)`（或 SGLang 发送 `AbortReq`），GPU `Scheduler` 在下一个迭代步（`< 30 ms`）内就会把该请求踢出运行队列并回收其占用的全部 Paged KV-Cache 物理块，彻底杜绝长上下文幽灵解码浪费显存与算力。

#### 3. `encode/httpx` & `encode/httpcore`：流式连接池与 Keep-Alive 调优内幕
- **关键模块路径**：`httpx/_client.py`（`AsyncClient.stream`）、`httpx/_config.py`（`Limits`、`Timeout`）、`httpcore/_async/connection_pool.py`（`AsyncConnectionPool`）
- **核心工程取舍与高频线上陷阱**：
  1. **流式响应霸占连接直到关闭**：在 `AsyncConnectionPool` 中，一个流式 HTTP/1.1 响应从发出请求到读完最后一个 `[DONE]` 帧（或显式退出 `async with client.stream(...)`）期间，会**独占一条底层 TCP 连接**，无法归还给其他协程复用。若调用方拿到流对象却忘了关闭或在中途抛异常未清理，连接会永久钉死在 `_connections` 中，迅速把 `max_connections` 耗光引发全局 `httpx.PoolTimeout`。
  2. **Keep-Alive 池大小与过期时间对齐法则**：`httpx` 默认 `Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0)`。在稳态并发 $L = 80$ 的 Agent 网关中，`max_keepalive_connections=20` 会导致每轮请求结束后多余的 60 条空闲连接被直接关闭，下一秒突发流量又被迫重做 60 次 TCP+TLS 握手（每次损失 `60–150 ms`）！因此生产配置应令 `max_keepalive_connections` 贴近稳态并发 $L$，同时让 `keepalive_expiry` **严格小于**上游 Nginx/ALB 的 `keepalive_timeout`（例如上游 60 s、客户端设 30–45 s），避免客户端刚好复用到一条被服务端单方面发了 `FIN` 的半关闭连接而报 `RemoteProtocolError`。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点的核心权威依据是四大线协议规范（而非单一学术论文），掌握它们的边界条款比死记任何 SDK API 都更保值：

- **必须随时可查的四条线协议黄金准则**：
  1. **HTTP/1.1 Chunked & Keep-Alive（RFC 9112）**：分块传输体与 `Content-Length` 互斥；流式代理链路（Client → ALB → Nginx → Uvicorn）必须逐跳确认关闭响应缓冲（`X-Accel-Buffering: no`）且不对 `text/event-stream` 启用 Gzip 压缩。
  2. **WHATWG Server-Sent Events 规范**：字段名与值之间冒号后的**单个前导空格**会被规范剥离（`data: hello` 解析为 `"hello"`，而 `data:  hello` 解析为 `" hello"`）；空行前连续多条 `data:` 行必须以 `\n` 拼接为一个事件载荷。
  3. **JSON-RPC 2.0 规范**：`Notification` 严禁带 `id` 且服务端严禁回包；错误响应固定划分保留错误码（`-32700` 解析失败、`-32600` 无效请求、`-32601` 方法不存在、`-32602` 参数非法、`-32603` 内部错误）。
  4. **LLM 客户端超时四件套基线**：`httpx.Timeout(connect=5.0, read=45.0, write=10.0, pool=5.0)`——绝不用单一总超时一刀切，避免把正常持续吐字 2 分钟的长推理误杀，同时精准拦截 Prefill 卡死或半开连接假死。
- **跨阶段精准衔接**：
  - **承接上游并发地基**：本节所有异步流取消、背压队列与子进程管道防死锁直接建立在 [python-asyncio](/notes/00-foundations/python-asyncio/) 的结构化并发机制之上。
  - **直通阶段 1（结构化工具与 MCP 协议）**：在 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 中，你将直接手写原始 HTTP+SSE 流式解析器拼接分片化的 `tool_calls` JSON 增量；在 [mcp-protocol](/notes/01-agent-infra-basics/mcp-protocol/) 中，本节的 JSON-RPC 2.0 NDJSON 帧多路复用器将直接升级为完整的 MCP 握手（`initialize` / `notifications/initialized`）与工具发现调用协议栈。
  - **直通阶段 3（单卡推理服务压测）**：在 [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/) 中，你将用调优后的 `httpx.AsyncClient` 连接池对单卡 vLLM/SGLang 发起多并发 SSE 压测，精确测量 TTFT、TPOT 与断连取消释放 KV 显存的真实延迟。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **协议规范** | JSON-RPC 2.0 Spec & MDN SSE / HTTP Chunked | 四种消息帧、Notification 禁回包、标准错误码、SSE 字段与 Chunked 编码规范 | [jsonrpc.org/specification](https://www.jsonrpc.org/specification) / [MDN SSE](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) |
| **标杆源码** | `modelcontextprotocol/python-sdk` | `BaseSession` ID 乱序关联、`stdio` NDJSON vs Streamable HTTP SSE、`notifications/cancelled` | [src/mcp/shared/session.py](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/shared/session.py) / [streamable_http.py](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/streamable_http.py) |
| **标杆源码** | `vllm-project/vllm` & `sgl-project/sglang` | OpenAI 兼容 SSE 流式生成、ASGI 断连监听与 `abort()`/`AbortReq` 毫秒级释放 KV 槽位 | [vllm serving_chat.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/serving_chat.py) / [sglang http_server.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) |
| **标杆源码** | `encode/starlette` | `StreamingResponse` 用 AnyIO `TaskGroup` 并发监听 `http.disconnect` 注入取消信号 | [starlette/responses.py](https://github.com/encode/starlette/blob/master/starlette/responses.py) |
| **标杆源码** | `encode/httpx` & `encode/httpcore` | `AsyncConnectionPool` 流式连接独占行为、`max_keepalive_connections` 与 `keepalive_expiry` 调优 | [httpcore/_async/connection_pool.py](https://github.com/encode/httpcore/blob/master/httpcore/_async/connection_pool.py) |
| **标杆源码** | `openai/openai-python` | 工业级增量 `SSEDecoder`（兼容 `\r\n`、多行 `data:` 拼接、注释帧与 `[DONE]`） | [src/openai/_streaming.py](https://github.com/openai/openai-python/blob/main/src/openai/_streaming.py) |

## 5. 知识掌握清单
- [ ] 讲清 HTTP/1.1 Keep-Alive 连接复用省去了哪两阶段握手，以及 `Transfer-Encoding: chunked` 的线格式
- [ ] 能根据 LLM 场景合理配置 `httpx.Timeout` 的 `connect`、`read`、`write`、`pool` 四件套参数
- [ ] 熟背 SSE 响应头（含 `X-Accel-Buffering: no`）及 `id:` / `event:` / `data:` / `\n\n` 帧定界规则
- [ ] 理解 TCP 字节流粘包/半包成因，能手写带行缓冲的状态机 SSE 解析器而非假设一次 `recv` 等于一帧
- [ ] 能用 ASGI `http.disconnect` + `asyncio.CancelledError` 实现客户端断连 `< 100 ms` 取消后台生成任务
- [ ] 熟记 JSON-RPC 2.0 四种消息类型、标准错误码区间，以及 Notification 禁止回包的强制约束
- [ ] 掌握基于 `pending: dict[id, Future]` + 单一读循环的异步乱序多路复用客户端架构
- [ ] 能在面试中清晰对比 Polling、SSE、WebSocket、gRPC 并为不同 AI/Agent 场景给出选型理由

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 CPU 零依赖）**：先打开 [`./labs/exercise.py`](./labs/exercise.py) 补全增量 `SSEParser`、JSON-RPC 2.0 编解码与乱序响应路由，再运行 `python scripts/run-labs.py --node network-sse-rpc` 从 RED 跑成 GREEN；运行 `--mode bugs` 可复现多行 SSE 切帧断裂与丢失 `id` 错乱配对故障（详见 [`./labs/README.md`](./labs/README.md)）。

### Lab 1：端到端 SSE 断连取消延迟实测
- **目标文件**：`./labs/sse_cancel_server.py` 与 `./labs/sse_cancel_client.py`
- **操作步骤**：
  1. 启动 `uvicorn labs.sse_cancel_server:app --port 8000`；在服务端 `token_generator` 的 `finally` 块中打印毫秒级精确时间戳，并在 `token_generator` 内部启动一个独立的后台推理模拟协程（如 `worker_task = asyncio.create_task(...)`），验证主生成器取消时能否级联取消 `worker_task`。
  2. 编写 `sse_cancel_client.py`，用 `httpx.AsyncClient(timeout=httpx.Timeout(connect=3.0, read=5.0, write=5.0, pool=2.0))` 发起 `client.stream("GET", "http://127.0.0.1:8000/stream")`，手写按空行切帧的 SSE 解析逻辑，在收到第 5 个 Token 时立即 `break` 退出 `async with` 上下文并打印客户端断开时间戳。
  3. 对比客户端断连时间戳与服务端 `CancelledError` / `worker_task` 取消时间戳的差值。
- **预期观察**：客户端退出流后，服务端应在 `10–100 ms` 内触发取消并释放后台任务，绝不会继续生成第 6–49 个 Token。
- **常见踩坑**：如果在服务端生成循环里误用了 `time.sleep(0.08)`，服务端会迟钝甚至拖到下一轮才察觉断连；用 `curl` 测试时需加 `-N`（`--no-buffer`）关闭客户端缓冲。

### Lab 2：基于子进程 `stdio` 的 JSON-RPC 2.0 乱序帧解析器
- **目标文件**：`./labs/jsonrpc_stdio_server.py` 与 `./labs/jsonrpc_stdio_client.py`
- **操作步骤**：
  1. 将第 3 节的 TCP JSON-RPC 2.0 逻辑改造为基于 `asyncio.create_subprocess_exec` + `stdin`/`stdout` NDJSON 传输（与真实 MCP stdio Server 同构）。
  2. 客户端同时发送：1 条 `notifications/initialized` 通知 + 5 条延迟倒序的 `tools/call` 请求 + 1 条故意拼错方法名的请求 + 1 条制造畸形 JSON 的测试。
  3. 额外编写一个单元测试，把 3 条 JSON-RPC 响应故意随机切成 5 字节/7 字节的碎片喂给帧解析器，验证增量粘包/半包重组 100% 正确。
- **预期观察**：5 条请求并行总耗时等于最慢单条耗时（而非 5 条之和），每条返回与调用方 `id` 严格一致；畸形 JSON 返回 `-32700`，未知方法返回 `-32601`。
- **常见踩坑**：子进程中严禁向 `stdout` 打印 `print("debug...")` 调试日志！所有日志必须打向 `sys.stderr`，否则会直接污染 JSON-RPC 帧流导致客户端解析崩溃（MCP 开发最高频 Bug）。

## 7. 过关自检题（含折叠参考要点）

1. **为什么绝大多数 LLM 文本流式 API（OpenAI / Anthropic / vLLM）选择 SSE 而不是 WebSocket？哪些 Agent 场景反而必须用 WebSocket（或 WebRTC）？**

<details>
<summary>参考思路与关键要点</summary>

- **文本 LLM 选 SSE 的核心原因**：对话生成天然是“一次请求提交完整 Prompt → 服务端单向持续吐 Token”的非对称模式。SSE 复用标准 HTTP/1.1 或 HTTP/2，能无缝穿透企业防火墙、CDN、Nginx、API Gateway，天然支持标准 HTTP Header 鉴权、限流、无状态负载均衡与原生 `Last-Event-ID` 断点续传；服务端无需维护复杂的全双工帧状态与协议升级（`101 Switching Protocols`）。
- **必须用 WebSocket / WebRTC 的场景**：实时全双工语音/视频多模态交互（如 Gemini Live API / Realtime Voice Agent），用户需要在模型说话中途随时插话打断（Barge-in），且客户端要持续按 20 ms 切片流式上行音频帧，单向 SSE 无法高效承载双向低延迟流。

</details>

2. **如果 HTTP 客户端只配了 `connect_timeout=5s` 却没配 `read_timeout`（或设成 `None`），当上游推理引擎卡死在 Prefill 或半途断网丢包时，Agent 服务会发生什么？**

<details>
<summary>参考思路与关键要点</summary>

- TCP 三次握手成功后 `connect_timeout` 即失效。若服务端因 GPU 死锁、OOM 卡顿或中间路由器静默丢弃连接（Half-Open TCP，未发 RST/FIN），客户端 `read()` 会无限期阻塞等待下一个字节。
- 在高并发 Agent 网关中，这类僵尸协程会永久霸占 `Semaphore` 并发槽和 `httpx` 连接池名额，最终导致健康请求在 `pool` 上排队超时，引发整机服务假死雪崩。
- 正确做法是把 `read_timeout` 设为合理区间（覆盖预期最大 TTFT / Token 间隔），并配合服务端的 SSE 心跳注释帧（`: ping\n\n`）区分“正常长思考”与“真实假死”。

</details>

3. **JSON-RPC 2.0 中 `request` 与 `notification` 的协议区别是什么？MCP 协议里有哪些典型消息属于 `notification`？**

<details>
<summary>参考思路与关键要点</summary>

- **协议区别**：`request` 必须携带 `id` 字段，表示调用方期望并等待一个同 `id` 的 `response`（成功或错误）；`notification` **必须省略 `id` 字段**，是单向发后即忘的事件通知，规范强制要求接收方**不得**对 notification 返回任何响应。
- **MCP 中的典型 Notification**：客户端握手完成后的 `notifications/initialized`、取消在途请求的 `notifications/cancelled`、服务端汇报长耗时工具进度的 `notifications/progress`、以及工具列表动态变更时的 `notifications/tools/list_changed`。

</details>

4. **为什么在本地直连 FastAPI 时 SSE 打字机效果非常流畅，但上线套了一层 Nginx 反向代理后，Token 却每隔几秒才一大坨一大坨地蹦出来？**

<details>
<summary>参考思路与关键要点</summary>

- Nginx 默认对上游代理开启 `proxy_buffering on`，会先把上游返回的字节攒进默认 `4 KB / 8 KB` 的响应缓冲区，攒满或上游关闭连接后再统一转发给客户端。单个 LLM Token 仅几个字节，需要攒上百个 Token 才能冲破缓冲区。
- **解法**：服务端必须在 SSE 响应头里显式返回 `X-Accel-Buffering: no`（Nginx 原生识别该响应头并逐请求关闭代理缓冲），同时设置 `Cache-Control: no-cache` 并确保未对 `text/event-stream` 开启 Gzip 压缩（压缩算法同样会攒块缓冲）。

</details>

5. **通过 Nginx/网关反向代理转发 SSE 时，服务端为什么不能仅靠“下一次 `yield` 写 socket 报 `BrokenPipeError`”来感知客户端已断开？**

<details>
<summary>参考思路与关键要点</summary>

- 如果当前正处于耗时数秒的 Prefill 阶段或慢速推理思考阶段（期间没有任何 `yield` 输出），单靠写 socket 报错根本无法在等待期间感知断连，后台 GPU 任务会一直空跑完整个阶段！
- 更优机制是利用 ASGI 的并发 `http.disconnect` 事件监听（`StreamingResponse` 内置或主动监听 `request.is_disconnected()`），一旦内核收到对端 TCP FIN，事件循环立即唤醒并向后台生成 Task 发出 `cancel()`，即使在长静默期也能在毫秒级止损释放 KV-Cache。

</details>
