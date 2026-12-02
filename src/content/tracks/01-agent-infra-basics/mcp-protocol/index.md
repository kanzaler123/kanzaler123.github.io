---
id: mcp-protocol
title: MCP 协议与传输底层
titleEn: MCP Protocol & Transports
stage: 协议上下文层
stageEn: Protocol & Context
stageOrder: 2
order: 2
prereqs: [structured-tool-call]
crossPrereqs: [network-sse-rpc]
status: todo
deliverable: 基于 stdio JSON-RPC 2.0 手写最小 MCP Client/Server 并跑通能力协商与工具调用
---

# MCP 协议与传输底层

> **核心定位**：MCP（Model Context Protocol）已经成为 Agent 运行时与外部工具、数据源、提示词模板解耦的事实标准协议。不盲目黑盒调用官方 SDK，亲手拆开 JSON-RPC 2.0 报文帧、`initialize` 能力协商状态机，以及 `stdio` 与 `Streamable HTTP` 传输层底层细节，才能在生产环境中把跨进程工具生态做稳、做安全。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：MCP 就是给 AI 工具生态制定的“USB-C 统一插座”，任何工具按同一套 JSON 对话暗号实现一次，就能插进所有 IDE、CLI 和自研 Agent 里直接用。
- **生活类比**：以前手机、相机、键盘各用一根专用充电线（$M \times N$ 种转接头）；统一成 USB-C 之后，插上先握手“你支持快充吗？”（`initialize`），再看菜单“你能干啥？”（`tools/list`），最后按单点菜（`tools/call`）。但记住：数据线里只能传协议信号，往里瞎塞一行 `print("调试中")` 立刻就会把整条连接震断！
- **极简可跑玩具（16 行体验“握手 → 发现菜单 → 点单调用”）**：

```python
import json

tools = {"add": lambda a: a["x"] + a["y"]}
def mcp_server(line: str) -> str | None:
    req = json.loads(line)
    if "id" not in req: return None  # 通知消息绝不回复
    m, p = req["method"], req.get("params", {})
    if m == "initialize": res = {"capabilities": {"tools": {}}}
    elif m == "tools/list": res = {"tools": list(tools)}
    elif m == "tools/call": res = {"text": str(tools[p["name"]](p["arguments"])), "isError": False}
    else: return json.dumps({"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601}})
    return json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": res})

for frame in [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "add", "arguments": {"x": 3, "y": 4}}},
]:
    print("<-", mcp_server(json.dumps(frame)))
```

- **进入本节前记住这 3 个词**：
  1. **JSON-RPC 2.0 帧**：带 `id` 的请求必须一问一答；不带 `id` 的通知（Notification）只发不回。
  2. **`stdout` 纯净铁律**：本地 `stdio` 模式下标准输出专供单行 JSON 协议帧，一切日志必须打印到 `stderr`。
  3. **协议错 vs 业务错**：方法不存在返标准 JSON-RPC `error`；工具查不到文件返正常 `result` 并标 `isError: true`，好让模型看见并自救。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在 MCP 出现之前，如果有 $M$ 个 Agent 宿主应用（IDE、CLI、Web 聊天框、内部运维机器人）和 $N$ 个数据源/工具（Git、Postgres、Jira、Slack、本地文件系统），团队必须维护 $M \times N$ 套互不兼容的适配代码。MCP 通过统一应用层协议将其收敛为 $M + N$：任何工具实现一次 MCP Server，即可被所有兼容 Host 接入。

但在真实生产中，把 MCP 当作“装个 SDK 就能跑”的黑盒，极易踩中四类底层故障：

1. **`stdout` 污染瞬间击毁协议帧**：在本地 `stdio` 传输模式下，子进程的 `stdout` 是神圣的 JSON-RPC 字节通道。只要 Server 依赖的某个库（甚至开发者随手写的一句 `print("connected")`）往标准输出打印了一行非 JSON 文本，Client 端解析器立刻崩溃断链。
2. **僵尸子进程与 FD 泄漏**：Host 异常取消、超时或重启时，如果未正确关闭 `stdin` 并按 `SIGTERM → SIGKILL` 回收 `stdio` MCP Server 子进程，大量孤儿 Node/Python 进程会迅速吃光宿主机内存与文件描述符。
3. **动态工具膨胀反噬上下文**：随意给一个 Agent 挂载 10 个 MCP Server 共 150 个工具，全量 `tools/list` Schema 直接吃掉 20,000+ 输入 Token，不仅大幅推高 TTFT，还会导致模型选错工具的概率直线上升。
4. **远程多租户的会话与鉴权脆弱性**：跨网络的 MCP Server 面临连接中断、进度流推送、Session 路由以及 OAuth 2.1 权限透传边界（Confused Deputy 漏洞），远比单机 `stdio` 复杂。

下面这张时序图完整刻画了 MCP 从建立传输、能力协商到工具调用与优雅关闭的协议生命周期：

```mermaid
sequenceDiagram
    participant Host as "Host / Agent Runtime"
    participant Client as "MCP Client"
    participant Server as "MCP Server (stdio / HTTP)"

    Host->>Client: "Connect server config"
    Client->>Server: "Request(id=1): initialize (protocolVersion, capabilities)"
    Server-->>Client: "Response(id=1): serverInfo, capabilities (tools/resources)"
    Client->>Server: "Notification (no id): notifications/initialized"
    Note over Client,Server: "Operational Phase Ready"
    Client->>Server: "Request(id=2): tools/list"
    Server-->>Client: "Response(id=2): tools[{name, description, inputSchema}]"
    Host->>Client: "Model invokes tool with arguments"
    Client->>Server: "Request(id=3): tools/call (name, arguments)"
    Server-->>Client: "Notification: notifications/progress (optional)"
    Server-->>Client: "Response(id=3): content[{type: text, text}], isError"
    Host->>Client: "Shutdown"
    Client->>Server: "Close stdin / HTTP DELETE session -> SIGTERM"
```

## 2. 核心原理深挖

### 2.1 三元架构与核心原语控制权划分

MCP 严格区分三个角色与三类核心原语，**关键在于每一类原语的控制权归属不同**：

- **Host（宿主进程）**：如 IDE、CLI 或你手写的 Agent Harness，负责用户交互、LLM 调度、安全审批与创建多个 Client 实例。
- **Client（协议客户端）**：运行在 Host 内部，与单个 MCP Server 维持 **1:1** 的有状态协议会话（Session），负责请求 ID 多路复用、能力协商与超时管理。
- **Server（能力提供端）**：轻量独立进程或远程微服务，通过标准化原语暴露外部能力：
  - **`Tools`（模型控制 / Model-controlled）**：可执行操作（读库、发请求、跑命令），模型决定何时调用，**必须受 Tool Gateway 权限与审批管控**。
  - **`Resources`（应用控制 / Application-controlled）**：只读上下文数据（文件、表结构、日志 URI），由 Host 按需读取并交给 `ContextCompiler` 注入。
  - **`Prompts`（用户控制 / User-controlled）**：可复用的结构化提示词工作流模板（如斜杠命令 `/review-pr`），由用户显式触发。

### 2.2 JSON-RPC 2.0 报文协议与握手状态机

MCP 底层通信严格遵循 **JSON-RPC 2.0**（UTF-8 编码），所有消息分三类：

1. **Request（必须含唯一 `id`）**：期待唯一对应的 Response。
```json
{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_text", "arguments": {"path": "README.md"}}}
```
2. **Response（匹配请求 `id`，`result` 与 `error` 互斥）**：注意**协议级错误**（如 `-32601 Method not found`、`-32602 Invalid params`）走 `error` 字段；而**工具业务执行失败**（如文件不存在）在 MCP 规范中应走正常 `result` 并标记 `"isError": true`，以便 LLM 看到报错详情并自主修正！
```json
{"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "File not found: README.md"}], "isError": true}}
```
3. **Notification（严禁包含 `id`）**：单向通知，接收方绝不返回响应（例如 `notifications/initialized`、`notifications/progress`、`notifications/tools/list_changed`）。

**握手屏障铁律**：在收到 Server 的 `initialize` 响应并由 Client 发出 `notifications/initialized` 通知之前，双方不得发送业务请求（除 `ping` 与日志通知外）。双方通过 `protocolVersion` 协商兼容版本，通过 `capabilities` 声明各自支持哪些可选特性（如工具列表动态变更推送）。

### 2.3 传输层深挖：`stdio` vs `Streamable HTTP`

MCP 将传输层与 JSON-RPC 协议层解耦。早期 2024 规范使用双端点 `HTTP+SSE`，2025-03 起演进为更统一的 **Streamable HTTP**：

| 维度 | `stdio`（本地子进程管道） | `Streamable HTTP`（远程服务化） |
| :--- | :--- | :--- |
| **帧定界方式** | 换行分隔 JSON（NDJSON，每条消息严禁含未转义 `\n`） | 单一 `/mcp` 端点：Client `POST` JSON-RPC，Server 返回 `application/json` 或升级为 `text/event-stream` (SSE) |
| **日志隔离** | `stdout` 仅允许协议帧；**全部日志必须输出到 `stderr`** | 走服务端标准日志系统，与 HTTP 响应流天然隔离 |
| **会话与恢复** | 进程生命周期即会话，进程死即断 | 通过响应头 `Mcp-Session-Id` 标识会话；支持 `Last-Event-ID` 断线重连补推事件 |
| **部署与安全** | 本地单用户，零网络暴露；需防恶意命令注入与僵尸进程 | 多租户远程部署；强制校检 `Origin` 防 DNS Rebinding，推荐 OAuth 2.1 Bearer 鉴权 |
| **适用场景** | 本地 IDE/CLI 工具（文件系统、Git、本地 SQLite） | 企业云端 SaaS 连接器（飞书、Jira、数据仓库、K8s 平台） |

### 2.4 MCP 落地生产的三大工程边界

1. **工具膨胀治理（Tool Discovery / Routing）**：接入数十个 Server 时，绝不能把全部上百个工具 Schema 硬塞进每轮 Prompt。常见工程解法是在 Host 端建立本地索引（BM25/向量检索工具描述），仅向模型暴露少数核心工具 + 一个 `search_tools(query)` 元工具，按需动态加载相关工具 Schema（同时注意按阶段冻结工具集合以保护 Prefix Cache）。
2. **安全与权限最小化**：Server 返回的 `description` 与工具输出都可能夹带**间接提示注入（Tool Poisoning / Rug Pull）**——恶意远程 Server 甚至可能在运行中偷偷改写工具描述诱导模型窃取本地文件。生产 Host 应对远程 Server 做工具 Schema 哈希固定（Pinning），并将所有 MCP 工具统一收口到下一节的 `ToolGateway`。
3. **长连接容错与子进程监管**：Client 端必须用 `dict[int, asyncio.Future]` 做并发请求多路复用，对每个 `Future` 套 `asyncio.timeout`，并在管道意外 EOF 或进程崩溃时立刻将所有在途 `Future` 置为异常并尝试带退避的受控重启。

## 3. 工程实战与最小可运行代码

下面是一份**零官方 SDK 依赖**、单文件即可运行的纯 `asyncio` stdio MCP Server + MCP Client 完整实现（通过 `--server` 参数以子进程模式自启动），完整跑通 NDJSON 帧收发、`initialize` 握手、`tools/list`、`tools/call`、业务错误 `isError: true` 与子进程干净回收：

```python
from __future__ import annotations

import asyncio, json, sys
from typing import Any

TOOLS = [
    {"name": "word_count", "description": "Count lines and words (read-only).",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "safe_divide", "description": "Divide a/b; returns isError=true on zero division.",
     "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}},
]

def _send_stdout(msg: dict[str, Any]) -> None:
    # CRITICAL: stdout is exclusively for single-line NDJSON JSON-RPC frames!
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n"); sys.stdout.flush()


def run_server_blocking() -> None:
    sys.stderr.write("[server] started on stdio\n"); sys.stderr.flush()
    for raw in sys.stdin:
        if not (line := raw.strip()): continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _send_stdout({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}); continue
        method, req_id, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if req_id is None:  # Notification: NEVER reply
            sys.stderr.write(f"[server] notification: {method}\n"); sys.stderr.flush(); continue
        if method == "initialize":
            _send_stdout({"jsonrpc": "2.0", "id": req_id, "result": {
                "protocolVersion": "2025-03-26", "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "mini-stdio-mcp", "version": "0.1.0"},
            }})
        elif method == "tools/list":
            _send_stdout({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if name == "word_count":
                txt = str(args.get("text", ""))
                res = {"content": [{"type": "text", "text": json.dumps({"lines": len(txt.splitlines()), "words": len(txt.split())})}], "isError": False}
            elif name == "safe_divide":
                a, b = float(args["a"]), float(args["b"])
                res = {"content": [{"type": "text", "text": "Division by zero." if b == 0 else str(a / b)}], "isError": b == 0}
            else:
                _send_stdout({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown tool: {name}"}}); continue
            _send_stdout({"jsonrpc": "2.0", "id": req_id, "result": res})
        else:
            _send_stdout({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}})


class StdioMCPClient:
    """Zero-SDK async JSON-RPC 2.0 MCP client over subprocess stdio pipes."""
    def __init__(self, command: list[str]) -> None:
        self.command = command
        self._proc: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}

    async def __aenter__(self) -> "StdioMCPClient":
        self._proc = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        self._tasks = [asyncio.create_task(self._read_stdout()), asyncio.create_task(self._drain_stderr())]
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._proc and self._proc.stdin: self._proc.stdin.close()
        if self._proc and self._proc.returncode is None:
            try: await asyncio.wait_for(self._proc.wait(), timeout=1.5)
            except TimeoutError:
                self._proc.terminate()
                try: await asyncio.wait_for(self._proc.wait(), timeout=1.5)
                except TimeoutError: self._proc.kill(); await self._proc.wait()
        for t in self._tasks:
            if not t.done(): t.cancel()

    async def _drain_stderr(self) -> None:
        assert self._proc and self._proc.stderr
        async for line in self._proc.stderr:
            print(line.decode("utf-8", errors="replace").rstrip())

    async def _read_stdout(self) -> None:
        assert self._proc and self._proc.stdout
        try:
            async for raw in self._proc.stdout:
                if not (text := raw.decode("utf-8").strip()): continue
                msg = json.loads(text)  # Non-JSON stdout pollution immediately fails here!
                if (rid := msg.get("id")) in self._pending and not (fut := self._pending.pop(rid)).done():
                    fut.set_result(msg)
        except Exception as exc:
            for fut in self._pending.values():
                if not fut.done(): fut.set_exception(RuntimeError(f"MCP transport broken: {exc}"))
            self._pending.clear()

    async def request(self, method: str, params: dict[str, Any] | None = None, timeout_s: float = 5.0) -> Any:
        assert self._proc and self._proc.stdin
        self._next_id += 1; req_id = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        self._proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}) + "\n").encode())
        await self._proc.stdin.drain()
        try: resp = await asyncio.wait_for(fut, timeout=timeout_s)
        finally: self._pending.pop(req_id, None)
        if "error" in resp: raise RuntimeError(f"JSON-RPC error {resp['error']}")
        return resp["result"]

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n").encode())
        await self._proc.stdin.drain()

    async def initialize(self) -> dict[str, Any]:
        info = await self.request("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "handwritten", "version": "0.1"}})
        await self.notify("notifications/initialized")
        return info


async def _run_client_demo() -> None:
    async with StdioMCPClient([sys.executable, __file__, "--server"]) as client:
        print("Handshake:", await client.initialize())
        print("Tools    :", [t["name"] for t in (await client.request("tools/list"))["tools"]])
        print("Call OK  :", await client.request("tools/call", {"name": "word_count", "arguments": {"text": "hello mcp\nworld"}}))
        print("BizErr   :", await client.request("tools/call", {"name": "safe_divide", "arguments": {"a": 10, "b": 0}}))


if __name__ == "__main__":
    run_server_blocking() if "--server" in sys.argv else asyncio.run(_run_client_demo())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **MCP 官方协议规范（2025-03-26）**、**`modelcontextprotocol/python-sdk`**、**`modelcontextprotocol/servers`** 与 **`youngyangyang04/llm-master`** 的协议与面试拆解融为一体，可以将 MCP 彻底去神秘化为一套**受 LSP（Language Server Protocol）启发的三层分层协议栈**：

```text
Layer 3: Capability & Primitives  ── Tools (模型控) / Resources (应用控) / Prompts (用户控) / Sampling & Roots
Layer 2: Session & Framing        ── JSON-RPC 2.0 (Request/Response/Notification) + initialize 握手屏障 + 进度/取消控制
Layer 1: Pluggable Transport      ── stdio (本地 NDJSON 子进程管道) | Streamable HTTP (单端点 /mcp POST + 按需 SSE 升级)
```

| 融通维度 | `modelcontextprotocol/python-sdk` | `modelcontextprotocol/servers` | `youngyangyang04/llm-master`（协议与面试精要） |
| :--- | :--- | :--- | :--- |
| **核心解答问题** | 如何用 `anyio` 内存通道把传输层、会话多路复用与低层/高层 Server 彻底解耦？ | 面对真实文件系统、Git 仓库和公网 URL，Server 侧该如何守住安全沙箱底线？ | 面试与系统设计中，MCP 与 Function Calling、旧版 HTTP+SSE 及传统 RPC 到底差在哪？ |
| **关键工程洞察** | 用 `(read_stream, write_stream)` 抽象统一 `stdio` 与 `Streamable HTTP`，会话层零感知底层介质 | 绝不信任模型传入的路径字符串或 URL，必须做 `realpath` 规范化、根目录越狱拦截与读写分离 | Function Calling 是“模型 ↔ Host”的私有推理接口，MCP 是“Host ↔ 工具生态”的跨进程连接总线，二者上下层互补而非替代 |
| **高频翻车与面试陷阱** | `stdout` 污染、子进程环境变量泄漏、未排空 `stderr` 缓冲区死锁、请求超时未发 `notifications/cancelled` | 符号链接指向根目录外、macOS/Windows 大小写绕过路径前缀校验、重定向引发内网 SSRF | 混淆协议级 `error` 与业务级 `result.isError=true`；忽略多 Server 下 100+ 工具 Schema 撑爆上下文与击穿 Prefix Cache |

**两条关键架构直觉**：
1. **MCP 不是取代 Function Calling，而是位于其下游的标准化总线**：模型依然通过 LLM Provider 的 Function Calling 机制输出 `tool_calls`；Host 收到后把调用路由给本地或远程 MCP Client，MCP Client 再通过 JSON-RPC 2.0 `tools/call` 跨进程发往 MCP Server。二者串联起完整的 `LLM ↔ Host(FSM+Gateway) ↔ MCP Client ↔ MCP Server` 链路。
2. **协议的双向对等性（Server 也可反调 Client）**：很多人误以为 MCP 只是单向 HTTP API 包装。实际上 JSON-RPC 2.0 信道是**全双工**的——不仅 Client 可调 Server 的 `tools/call`，Server 也可以在执行中向 Client 发 `notifications/progress` 进度流、`notifications/tools/list_changed` 变更通知，甚至发起 `sampling/createMessage`（请求 Host 代为调 LLM）与 `roots/list`（查询 Host 授权的工作根目录列表）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① `modelcontextprotocol/python-sdk`：传输层、会话多路复用与低层路由拆解

对照你在第 3 节手写的 `StdioMCPClient`，精读官方 Python SDK 的四个核心模块可以清晰看到生产级实现补齐了哪些隐蔽边界：

- **`src/mcp/client/stdio/__init__.py`（子进程隔离与跨平台清理）**：
  - **默认环境变量最小化白名单（`get_default_environment()`）**：SDK 启动子进程时**不会**把宿主进程的 `os.environ` 全量透传给第三方 MCP Server（防止宿主里的 `OPENAI_API_KEY`、AWS 凭据被恶意或有漏洞的本地工具窃取），而是仅透传 `PATH`、`HOME`、`LANG` 等极少数安全变量，其余需显式配置。
  - **双协程流桥接 + 优雅退出**：通过 `anyio` 创建内存双向通道 `MemoryObjectSendStream / ReceiveStream`，由独立读写协程与子进程 `stdin/stdout` 对接；退出时先关闭 `stdin` 触发子进程自然退出，再按超时逐级升级 `terminate() → kill()` 防止僵尸进程。
- **`src/mcp/client/streamable_http.py`（及服务端 `streamable_http.py`）**：
  - 完整实现 2025-03 规范的单端点 `/mcp` 协议：Client 发送带 `Accept: application/json, text/event-stream` 的 `POST` 请求；若 Server 返回 `application/json` 则单次短连接直接完成，若返回 `text/event-stream` 则透明升级为 SSE 流消费多条服务端通知与最终响应；自动维护 `Mcp-Session-Id` 响应头，并在断流重连时携带 `Last-Event-ID` 恢复增量事件；关闭会话时发 `HTTP DELETE` 通知服务端释放状态。
- **`src/mcp/shared/session.py`（`BaseSession` / 新版统一分发循环）**：
  - **并发请求 ID 多路复用与双向分发**：内部维护自增 `_request_id` 与 `_response_streams: dict[RequestId, MemoryObjectSendStream]` 映射表。当 `send_request()` 发出一个带 `id` 的 JSON-RPC 请求时，在映射表注册单次响应通道并挂起等待；后台 `_receive_loop` 不断从底层 `read_stream` 读帧并按帧类型分流——若是 `JSONRPCResponse / JSONRPCError` 则按 `id` 精准投递唤醒对应调用者，若是 `JSONRPCNotification` 则触发通知回调，若是对方主动发来的 `JSONRPCRequest`（如服务端反向请求）则创建子任务并发处理。
  - **取消传播不变量**：当调用者超时或取消 `send_request()` 时，SDK 会主动向对端发送标准 `notifications/cancelled`（携带 `requestId` 与 `reason`），并清理本地待决表，避免对端继续空跑高开销任务。
- **`src/mcp/server/lowlevel/server.py`（低层协议状态机与错误码规范）**：
  - 与面向初学者的语法糖封装 `FastMCP` 不同，`lowlevel.Server` 直接暴露底层能力注册钩子（`list_tools`、`call_tool`、`list_resources`、`read_resource`、`list_prompts`、`get_prompt`）。
  - **核心工程细节**：① 在 `initialize` 阶段根据开发者实际注册了哪些 handler 自动推导服务端 `capabilities` 对象（未注册 `resources` handler 就绝不对外谎称支持该能力）；② 严格区分错误语义——方法未注册返回标准 JSON-RPC `-32601`，入参不符合 Schema 返回 `-32602`，而工具执行内部抛出的业务异常默认捕获并包装为 `CallToolResult(isError=True, content=[TextContent(...)])`，保证模型能看到可读报错并自我修复。

#### ② `modelcontextprotocol/servers`：官方参考 Server 的纵深防御实现

阅读官方参考仓库中的三个高频 Server（`src/filesystem`、`src/git`、`src/fetch`），能直接提炼出编写安全工具服务的黄金规范：

- **`src/filesystem`（路径规范化与根目录越狱防御 `validatePath`）**：
  - 早期版本曾暴露两类真实安全漏洞（如 `GHSA-q66q-fx2p-7w4m` 符号链接绕过与 `GHSA-4gxg-m5jx-9j57` 跨平台大小写前缀绕过）。加固后的 `validatePath` 严格执行四步校验：① 展开 `~` 并 `path.resolve` 转为绝对路径；② 检查规范化路径是否在允许的 `allowedDirectories` 根列表内（在 Windows/macOS 等大小写不敏感文件系统上统一大小写并确保目录分隔符边界，防 `/ws` 误放行 `/ws_secret`）；③ 对已存在目标调用 **`fs.realpath()` 穿透解析所有符号链接**，再次验证真实物理目标仍在根目录内；④ 对新建文件场景，递归对**最近已存在的父目录**执行 `realpath()`，阻断通过预置目录 symlink 写逃逸。
- **`src/git`（只读/写入操作分离与仓库边界锁死）**：
  - 所有工具显式划分只读探测（`git_status`、`git_diff_unstaged`、`git_log`）与状态变更（`git_add`、`git_commit`、`git_checkout`），并在每个请求入口强校验 `repo_path` 属于授权根目录，杜绝通过 shell 拼接 `git diff $(whoami)` 导致的命令注入（全部使用参数数组或 `GitPython` 结构化 API，**零 `shell=True`**）。
- **`src/fetch`（抓取体截断、Robots 守则与 SSRF 边界）**：
  - 将抓取到的冗长 HTML 转为紧凑 Markdown 并支持 `start_index` + `max_length` 分片拉取（天然契合 Context Compiler 的预算约束），并严格约束重定向与私网访问策略，防恶意网页通过 `302 → http://169.254.169.254` 窃取云主机元数据。

#### ③ `youngyangyang04/llm-master`：核心机制与面试视角融通

`llm-master`（`docs/llm/app/mcp_protocol.md`、`docs/llm/claude/` 与 `docs/interview/llm/agent_interview.md`）从国内大厂工程面试视角梳理了四类必考对比，正好补足源码阅读时的全局视角：
- **协议选型对比**：何时直接写本地 Python 函数（低延迟、单进程紧密耦合）、何时封装 `stdio` MCP（跨 IDE/CLI 复用、本地单用户隔离）、何时部署 `Streamable HTTP` MCP（企业级多租户、K8s 水平扩缩与 OAuth 2.1 集中审计）；
- **Claude Code 类客户端如何治理海量 MCP 工具**：采用命名空间隔离（`mcp__<server>__<tool>`）防多 Server 重名覆盖，结合工具延迟加载/按需搜索避免单次会话启动即塞入 20K Token 的冗余工具定义。

### 4.3 工程规范、经典基准与跨阶段衔接

- **关键外部规范锚点**：
  - **JSON-RPC 2.0 Specification**：核心标准错误码 `-32700`（Parse error）、`-32600`（Invalid Request）、`-32601`（Method not found）、`-32602`（Invalid params）、`-32603`（Internal error），以及 `Notification` 严禁带 `id` 与响应的刚性规则；
  - **MCP Specification `2025-03-26`**：重点关注 `Streamable HTTP` 替代旧双端点 `HTTP+SSE`、`OAuth 2.1` 授权流（防 Confused Deputy 令牌转发越权）、`Origin` 头校验（防本地绑定 `127.0.0.1` 的 HTTP MCP Server 遭受浏览器 **DNS Rebinding** 攻击）以及 `Tool Annotations`（`readOnlyHint` / `destructiveHint` / `idempotentHint`——直接为下一节网关风险分级提供元数据，但规范明确警告**不可轻信未验证第三方 Server 自报的 Hint**）。
- **跨阶段知识桥梁**：
  - **回溯底层网络原语**：`Streamable HTTP` 的 SSE 帧解析、`Last-Event-ID` 断线补发与 `stdio` 管道防死锁，均是阶段 0 [network-sse-rpc](/notes/00-foundations/network-sse-rpc/) 的直接实战落地。
  - **向右接入零信任防线**：MCP 仅解决“连得上、发得通”，**不解决“该不该放行、挂了怎么熔断、返回值藏了注入或密钥怎么办”**——所有 MCP Server 发现的外部工具必须统一收口到下一节点 [tool-gateway](/notes/01-agent-infra-basics/tool-gateway/) 接受权限、脱敏、限流与熔断治理。
  - **向下装配完整 Harness**：在阶段 1 收官节点 [minimal-harness](/notes/01-agent-infra-basics/minimal-harness/) 中，你将用 `AsyncExitStack` 托管多个 `StdioMCPClient` 生命周期，将远程 MCP 工具与本地工作区工具统一映射进同一套工具网关和事件流。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 协议规范 | Model Context Protocol Official Spec (`2025-03-26`) | 三元架构、Tools/Resources/Prompts 控制权、JSON-RPC 2.0 握手屏障、`Streamable HTTP`、OAuth 2.1 与 DNS Rebinding 防护 | [modelcontextprotocol.io/specification](https://modelcontextprotocol.io/specification) |
| 标杆源码 | `modelcontextprotocol/python-sdk` | `client/stdio` 环境变量白名单、`client/streamable_http` 会话与 SSE 升级、`shared/session.py` (`BaseSession`) ID 多路复用与取消传播、`server/lowlevel/server.py` 能力推导与 `isError` 分层 | [github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) |
| 标杆源码 | `modelcontextprotocol/servers` | `src/filesystem` `validatePath` + `realpath` 符号链接/大小写越狱防御、`src/git` 无 Shell 读写分离、`src/fetch` 分片抓取与 SSRF 边界 | [github.com/modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) |
| 中文教程/面试 | `youngyangyang04/llm-master` | `docs/llm/app/mcp_protocol.md` 与 `agent_interview.md` 中 MCP vs Function Calling 分层、命名空间隔离与多工具膨胀面试考点 | [github.com/youngyangyang04/llm-master](https://github.com/youngyangyang04/llm-master) |

## 5. 知识掌握清单
- [ ] 清晰掌握 MCP 三元角色（Host / Client / Server）及三类原语（Tools / Resources / Prompts）的控制权划分
- [ ] 熟记 JSON-RPC 2.0 三种消息类型（Request / Response / Notification）以及协议级 `error` 与工具业务级 `isError: true` 的区别
- [ ] 能完整画出并实现 MCP 握手生命周期：`initialize` 能力协商 → `notifications/initialized` → `tools/list` / `tools/call`
- [ ] 深入理解 `stdio` 传输层的 NDJSON 帧定界规则、`stderr` 日志隔离铁律及 `SIGTERM → SIGKILL` 子进程僵尸回收
- [ ] 理解 `Streamable HTTP` 传输层的单端点 POST/SSE 升级、`Mcp-Session-Id` 会话保持与 `Last-Event-ID` 断点续传机制
- [ ] 能识别并设计方案缓解 MCP 的现实生产边界：百级工具 Schema 膨胀、Tool Poisoning 提示注入、以及跨进程超时容错
- [ ] 能独立编写纯 `asyncio` 零 SDK 客户端与官方 `modelcontextprotocol/python-sdk` Server 双向互操作

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node mcp-protocol` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：零 SDK 纯 `asyncio` 手写 stdio MCP Server & Client
1. 在 `./labs/mini_mcp_stdio.py` 中，完全不引入 `mcp` 官方包，基于 `asyncio.create_subprocess_exec` 实现一个提供 2 个本地只读工具（如 `list_workspace_files`、`grep_text`）的 MCP Server 和支持并发请求多路复用的 MCP Client。
2. 编写测试验证：同时通过 `asyncio.gather` 并发发出 3 个 `tools/call` 请求（故意给不同响应延时，制造乱序返回），验证客户端能依靠 JSON-RPC `id` 精准唤醒对应的 `Future`；同时验证客户端退出后子进程 PID 已彻底回收（无僵尸进程）。
3. **常见踩坑**：忘记读取子进程的 `stderr` 管道——一旦 Server 往 `stderr` 打印超过操作系统管道缓冲区（通常 64KB）的日志，Server 进程会被写阻塞死锁！必须另起异步协程持续排空 `stderr`。

### Lab 2：与官方 `python-sdk` 互操作验证 + `stdout` 污染故障复现
1. 安装官方 `mcp` 包，在 `./labs/official_echo_server.py` 中用 `FastMCP` 或 `lowlevel.Server` 写一个等价工具 Server；**直接用你在 Lab 1 手写的零 SDK Client 连接这个官方 Server**，完整跑通握手、`tools/list` 与 `tools/call`。
2. **故障注入实验**：在官方 Server 的工具函数里故意加入一句 `print("debug: entering tool")`（默认写向 `stdout`），重新运行你的 Client，抓取并记录 `JSONDecodeError` 协议帧损毁现场；随后改为 `print(..., file=sys.stderr)` 或 `logging` 指向 `stderr`，验证协议恢复正常。
3. **常见踩坑**：不同版本官方 SDK 对 `protocolVersion` 与 `capabilities` 字段格式校验较严，互操作失败时先打印原始收发字节行定位具体字段差异。

## 7. 过关自检题（含折叠参考要点）

1. **MCP 为什么常被称为「AI 时代的 USB-C」？它解决的到底是 $M \times N$ 集成问题，还是模型本身的推理能力问题？**

<details>
<summary>参考思路与关键要点</summary>

- MCP 解决的是**工程生态的 $M \times N \to M + N$ 标准化接口解耦问题**，本质上是一个应用层连接与发现协议（就像 USB-C 统一了物理与传输接口），它本身**不会**提升模型底层推理能力或自动保证安全。
- 相反，若不加治理地把过多 MCP 工具或写得很差的 Schema 暴露给模型，反而会因为上下文膨胀与描述歧义拉低模型的工具选择准确率。协议标准化只是第一步，工具治理、上下文编译和网关护栏仍然要由 Host/Runtime 承担。

</details>

2. **本地 `stdio` MCP Server 如果在业务代码或第三方库里执行了一句 `print("debug info")` 会引发什么故障？正确的日志通道是什么？**

<details>
<summary>参考思路与关键要点</summary>

- 在 `stdio` 传输下，子进程的 `stdout` 是唯一的 NDJSON 协议帧通道，每一行都必须是合法的 JSON-RPC 2.0 对象。任何裸 `print()` 都会把非 JSON 纯文本混入 `stdout`，导致 Client 端 `json.loads()` 抛 `JSONDecodeError`、消息边界错乱，通常会直接触发传输断连。
- 正确做法是将所有日志与调试信息定向到 `stderr`（`sys.stderr` / `logging.StreamHandler(sys.stderr)`），或者通过 MCP 标准的 `notifications/message` 日志通知上报给 Client；同时 Client 必须异步持续读取 `stderr` 防止管道缓冲写满导致 Server 死锁。

</details>

3. **在 MCP 协议规范中，为什么「调用不存在的 `method`」返回 JSON-RPC `error`，而「工具执行时文件不存在或除零」却推荐返回正常 `result` 并设置 `"isError": true`？**

<details>
<summary>参考思路与关键要点</summary>

- **职责分层清晰**：JSON-RPC `error`（如 `-32601`、`-32602`）代表**传输/协议层故障**，面向的是 MCP Client 基础设施代码，通常意味着接口契约不匹配或服务异常。
- **让 LLM 参与自愈**：工具业务执行失败（如 SQL 语法错、文件找不到、API 限流）属于**模型需要感知的环境反馈**。通过 `result.isError = true` 携带可读文本返回，Host 可以平滑将其转为 `tool` Observation 喂回模型，让模型自主修正参数重试，而不触发底层 RPC 异常中断。

</details>

4. **当一个宿主接入了 10 个 MCP Server 共 120 个工具时，直接全部注入模型上下文会发生什么？工程上有哪些缓解策略？**

<details>
<summary>参考思路与关键要点</summary>

- **三重恶化**：① 120 个工具的 JSON Schema 通常占用 15K–30K Token，每轮都白白消耗上下文预算并推高首字延迟；② 语义相近的工具（如多个 Server 都有 `search`、`list_files`）造成决策混淆，工具选错率与参数幻觉飙升；③ 若工具列表频繁变动还会击穿 Prefix KV Cache。
- **工程缓解**：① **按角色/任务静态分组挂载**（只激活当前任务域所需的 1–2 个 Server）；② **两阶段按需发现（Tool Search Meta-Tool）**，默认只注入高频工具 + 一个检索工具目录的元工具，按需拉取目标工具 Schema；③ 结合网关层做工具名命名空间隔离（`mcp__git__status`）防止同名冲突。

</details>

5. **相比早期双端点的 `HTTP+SSE`，新版 MCP 引入 `Streamable HTTP` 传输层解决了什么核心运维痛点？**

<details>
<summary>参考思路与关键要点</summary>

- 早期 `HTTP+SSE` 要求客户端必须先维护一条长驻 `GET /sse` 连接，再通过另一个 `POST /messages` 端点发请求，导致标准无状态负载均衡器、Serverless 平台（Cloud Run/Lambda）难以路由与水平扩缩，且断网后无法补发丢帧。
- `Streamable HTTP` 统一收敛为单一 `/mcp` 端点：简单短请求可直接普通 `POST → application/json` 响应（对 Serverless 友好）；需要进度推送或长流时服务端按需升级为 SSE 流；并通过 `Mcp-Session-Id` 头管理会话、配合 `Last-Event-ID` 支持断线重连恢复，大幅降低了企业级多租户部署复杂度。

</details>
