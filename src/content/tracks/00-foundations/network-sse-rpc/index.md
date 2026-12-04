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

> **章节定位**：LLM 流式输出底层是 **TCP + HTTP/1.1 Chunked（或 HTTP/2）+ SSE**，MCP（Model Context Protocol）工具协议底层是 **JSON-RPC 2.0（over `stdio` NDJSON / Streamable HTTP）**，集群内部推理引擎与路由层之间广泛使用 **gRPC（HTTP/2 + Protobuf）**，而高吞吐推理网关的生死线在于 **连接池 Keep-Alive + 超时四件套 + 端到端断连止损传播**。真正看懂线上每一字节的线协议（Wire Protocol）与 TCP 分片状态机，才能彻底掌控 SDK 黑盒之下的稳定性与显卡成本。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

大模型聊天时为什么字是一个个“蹦”出来的，而 Agent 同时调用 5 个工具时为什么不会把结果张冠李戴？只需记住两个生活画面：

- **SSE 流式输出（回转寿司传送带）**：普通 HTTP 就像点一桌满汉全席，厨房必须做完 20 道菜才一次性端上来（让顾客干等 25 秒）；SSE 则是做好一贯寿司（一个 Token）就顺着**同一条 HTTP 长连接**推一盘出来，每盘之间用<strong>空行（`\n\n`）</strong>隔开。只要客人突然起身离座（前端点击“停止生成”），服务员必须立刻冲进后厨喊停（断连取消传播），绝不能继续浪费昂贵的 GPU 算力空做剩下的 19 道菜！
- **JSON-RPC 2.0 多路复用（咖啡店取餐号 `id`）**：你同时点了 1 杯冰美式（30 秒）和 1 份现烤华夫饼（5 分钟），店员给你 `#1` 和 `#2` 两张号牌。尽管华夫饼慢、美式先出，但只要每个包裹都贴着号牌 `id`，谁先回来都不会发错人；而“本店 10 分钟后打烊”这类广播（**Notification**）没有号牌，也**严禁**回复任何确认包裹。

运行下面 16 行代码，亲眼体验网络数据包被 TCP 随机截断成碎片后，SSE 如何靠空行 `\n\n` 完美拼回完整消息：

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
1. **帧定界（Framing）**：TCP 与管道都是没有消息边界的纯字节流；SSE 用空行 `\n\n`（或 `\r\n\r\n`）切事件帧，MCP 本地 `stdio` 管道用换行 `\n` 切 NDJSON 帧。
2. **请求号关联（JSON-RPC `id`）**：单条管道上并发发出多条工具调用时，靠 `id` 把乱序返回的响应精准配回原来的等待协程；没有 `id` 的是通知（严禁回包）。
3. **断连止损（Disconnect Cancel）**：前端一旦关闭连接，网关与服务端必须在 `< 100 ms` 内把取消信号透传至推理引擎，立刻中止 Decode 并释放显存 KV-Cache。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

工程实践中绝大多数流式抖动、乱码崩溃与 MCP 握手挂死，都源于以下 3 个错误的直觉假设：

| 认知误区（Myth） | 底层物理真相（Reality） | 典型线上灾难后果 |
| :--- | :--- | :--- |
| **误区 1**：“服务端 `yield` 一条 SSE 或发一行 JSON，客户端调用一次 `recv()` 就能刚好收到一整条” | TCP 是**无边界字节流**！受 MTU/MSS（`1460 B`）、Nagle 合并、Nginx 重分块影响，一次 `recv()` 可能粘着 4 个事件，也可能把一个 3 字节中文 UTF-8 字符或 `\r\n\r\n` 拦腰斩断成两半 | 偶尔出现 `UnicodeDecodeError` 崩溃、切帧漏掉 `\r\n` 造成两帧黏连 `JSONDecodeError`、流式工具调用参数断片 |
| **误区 2**：“用户在浏览器关闭标签页或点 Stop，后端 FastAPI 和 vLLM 自然会自动停止计算” | 关闭浏览器只向最外层负载均衡发出 TCP `FIN`。只要链路上 Nginx 配置了 `proxy_ignore_client_abort on`、或者 FastAPI 没监听 ASGI `http.disconnect`、或者生成器吞掉 `CancelledError`，GPU 就会继续空转几十秒 | <strong>“幽灵解码（Zombie Decode）”</strong>吞噬 15%+ 集群 GPU 算力，KV-Cache 槽位长期钉死导致正常用户排队超时 |
| **误区 3**：“在 MCP `stdio` Server 里顺手 `print('loaded model')` 打印几行调试信息没关系” | 在 MCP `stdio` 传输层，`fd 1`（`stdout`）被**独占**用作 JSON-RPC 2.0 线协议通道！任何混入 `stdout` 的普通文本都会破坏 NDJSON 语法，且非 TTY 管道下 Python 对 `stdout` 默认开启 `8 KB` 全缓冲导致响应卡在内存里发不出去 | 客户端报 `-32700 Parse error` 或初始化直接卡死超时；**所有日志必须严格打向 `sys.stderr`** |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在真实 LLM 推理服务与 Agent 网关线上，网络与协议层绝不是透明的“搬运管道”——它是决定 **首字体感、显存利用率与服务可用性** 的四大隐蔽杀手高发区：

1. **首字延迟（TTFT）与总生成耗时的 80× 体感差距**：推理引擎生成 `1,000 tokens`（按 `40 tok/s` 计）需要整整 `25 s`。如果采用一次性阻塞 JSON 返回，用户需对着白屏干等 25 秒，且极易撞穿 CDN / ALB / Nginx 默认的 `30–60 s` 空闲超时；而采用 HTTP Chunked + SSE 流式推送，首字在 `~300 ms` 即可落屏（体感延迟骤降 **80×**），并且只要持续有字节流动，代理层的空闲读超时定时器就会被不断重置。
2. **“幽灵解码”白烧数百万显卡算力（定量算账）**：假设一个 500 并发推理集群中，平均单次完整生成耗时 `20 s`（`800 tokens`），但有 **`15%`** 的用户在第 `1.25 s`（刚看到前 50 个字发现方向不对）就点击了“停止生成”。如果服务端没有做好断连取消传播，这 15% 的已废弃请求会继续在 GPU 上空跑剩下的 `18.75 s`——直接白白浪费 **`15% × (750/800) ≈ 14.1%`** 的总 H100 Decode 算力，同时每条幽灵请求还白白霸占几十至数百 MB Paged KV-Cache 显存近 19 秒，把健康请求挤出连续批处理队列！
3. **只配连接超时不配读超时，连接池被“半开连接”缓慢抽干**：TCP 三次握手（`connect`）通常在 `30–80 ms` 内就成功了；但如果上游推理节点卡死在超长 Prefill、或者中间 NAT 路由器静默丢弃会话表（形成无 FIN/RST 的 **Half-Open Socket**），未配置 `read timeout` 的客户端协程和 `httpx` 连接槽就会**永久僵死**，直到把全机连接池槽位耗尽引发级联 `PoolTimeout`。
4. **反向代理缓冲与 Gzip 彻底摧毁流式体验**：生产环境常见 `Client → CDN/ALB → Nginx → FastAPI → vLLM` 多跳架构。Nginx 默认开启 `proxy_buffering on`（攒满 `4 KB – 8 KB` 才向下游转发）且常默认开启 `gzip on`（压缩器必须攒够数据块才能刷新滑动窗口）。而单个 LLM SSE Token 帧仅 `~70–120 B`，需要硬攒 **40–80 个 Token（约 `2–5 秒`）** 才能冲破缓冲，流式打字机退化为卡顿的“大坨蹦字”，甚至在思考期静默超过 60 秒直接触发 `504 Gateway Timeout`！

```mermaid
sequenceDiagram
    participant C as "Client (Browser / httpx AsyncClient)"
    participant P as "Edge Proxy (Nginx: buffering off, ignore_abort off)"
    participant S as "API Gateway (FastAPI / Starlette ASGI)"
    participant W as "Inference Engine (vLLM / SGLang GPU Scheduler)"

    C->>P: "POST /v1/chat/completions (stream=true, Keep-Alive)"
    P->>S: "HTTP/1.1 Forward (Connection: keep-alive)"
    S->>W: "Enqueue Decode Request (Reserve KV-Cache Blocks)"
    S-->>P: "HTTP/1.1 200 OK (text/event-stream, X-Accel-Buffering: no, chunked)"
    P-->>C: "Flush Headers Immediately (No 4KB Buffer Wait)"
    loop "Token Streaming (Every ~25ms) + Heartbeat (Every 15s)"
        W-->>S: "yield incremental token delta"
        S-->>P: "SSE Frame: data: {...} + blank line"
        P-->>C: "Immediate TCP Flush (TCP_NODELAY)"
    end
    C-xP: "User Clicks Stop (TCP FIN / Close Stream)"
    P-xS: "Proxy Propagates Upstream TCP FIN (proxy_ignore_client_abort off)"
    S->>S: "uvicorn reads EOF (0B) -> ASGI http.disconnect"
    S->>W: "Starlette TaskGroup cancels generator -> finally: abort(req_id)"
    W->>W: "Evict Request & Free Paged KV-Cache Blocks (total < 100ms)"
```

## 2. 核心原理深挖

### 2.1 TCP 传输底座：无边界字节流、Nagle / `TCP_NODELAY` 与半开连接

在理解 HTTP/SSE/RPC 之前，必须先牢记底层 TCP（RFC 9293）给上层协议强加的三个物理约束：

1. **无消息边界的字节流（Stream, Not Datagram）**：应用层调用 3 次 `socket.send()` 写入 3 条 SSE 帧，内核协议栈会根据最大报文段长度（以太网 MTU `1500 B` 减去 IP/TCP 头后 **MSS = `1460 B`**）、拥塞窗口（cwnd）与接收通告窗口（rwnd）把字节任意合并（粘包）或切碎（半包）。客户端绝不能假设“1 次 `recv()` = 1 条消息”，必须由上层协议自行设计定界符（Delimiter）或长度前缀（Length-Prefix）状态机。
2. **Nagle 算法 + Delayed ACK 引发的 `40 ms` 周期性毛刺**：为了减少小包报文头开销，TCP 默认启用 **Nagle 算法**——只要连接上还有未收到对端 `ACK` 的在途数据，内核就会把后续小于 MSS 的小包攒在发送缓冲区里不立刻发出去。而不巧的是，LLM 流式输出每次 `yield` 的 SSE 帧只有 `80–150 B`（远小于 `1460 B`），同时对端 Linux 内核默认开启 **Delayed ACK（延迟 `40 ms` 确认，Windows 可达 `200 ms`）**。两者一旦撞车，就会形成经典的死等僵局：发送端等 `ACK` 才发下一个 Token，接收端等下一个包才捎带 `ACK`，导致每两个 Token 之间硬生生出现 **`40 ms` 周期性卡顿**！
   - **生产铁律**：所有流式服务端与客户端套接字必须显式开启 **`TCP_NODELAY`（`setsockopt(IPPROTO_TCP, TCP_NODELAY, 1)`）** 禁用 Nagle 算法（`uvicorn`、`nginx tcp_nodelay on;`、`httpx`/`httpcore` 均将其作为低延迟流式关键选项）。
3. **TCP Keep-Alive 救不了半开连接（Half-Open Socket）**：如果客户端断网、休眠或中间 NAT/防火墙映射表静默过期，双方都不会收到 `FIN` 或 `RST` 包，连接进入“半开假死”状态。Linux 默认内核参数 `net.ipv4.tcp_keepalive_time = 7200`（整整 **2 小时** 才发第一个探测包！），对秒级敏感的 AI 网关形同虚设。因此必须用**应用层心跳**（SSE 每 `15–30 s` 发送注释帧 `: keepalive\n\n`；HTTP/2 `PING` 帧；WebSocket `Ping/Pong`）配合客户端 `read timeout` 在秒级发现死连接。

### 2.2 HTTP/1.1 Chunked、连接池超时四件套与 HTTP/2 多路复用 / HOL 阻塞

#### 1. HTTP/1.1 Keep-Alive 与 `Transfer-Encoding: chunked`
每次新建一条 HTTPS 短连接，都要经历 **TCP 三次握手（$1\text{ RTT}$）+ TLS 1.3 握手（$1\text{ RTT}$，TLS 1.2 甚至需 $2\text{ RTT}$）**。在跨城/跨云 RTT 为 `40 ms` 的链路中，单次建连就要消耗 **`80–120 ms`**。HTTP/1.1 默认开启持久连接（`Connection: keep-alive`），客户端连接池复用空闲 TCP+TLS 连接可将建连耗时压至 **`0 ms`**。

对于生成长度未知的 LLM 流式响应，HTTP/1.1 无法预先填写 `Content-Length`（RFC 9112 规定两者严格互斥），必须使用 **分块传输编码（`Transfer-Encoding: chunked`）**，其严格 ABNF 线格式为：

```text
<十六进制字节数>\r\n
<恰好对应字节数的载荷>\r\n
...
0\r\n
\r\n
```

例如发送 17 字节的 `"data: hello world"`（UTF-8 编码），在网络线上呈现为 `11\r\ndata: hello world\r\n`，最后流结束时发送零长度块 `0\r\n\r\n`。注意这里的长度是**原始 UTF-8 字节数**而非 Unicode 字符数！

#### 2. `httpx.Timeout` 超时四件套与 Keep-Alive 竞态陷阱
面向 LLM/Agent 的 HTTP 客户端绝不能用单一总超时（比如 `timeout=30` 会误杀正常吐字 2 分钟的长代码生成！），必须精确拆分四个维度：

| 超时参数 | 精确物理含义 | 面向 LLM/Agent 流式的推荐配置与陷阱 |
| :--- | :--- | :--- |
| **`connect`** | TCP 三次握手 + TLS 握手建连上限 | 短超时（`3–5 s`），节点不可达时快速切换备用路由 |
| **`read`** | **相邻两次从 Socket 读到字节的最大静默间隔** | 中等超时（`30–60 s`，覆盖最长 Prefill TTFT），既允许总时长 5 分钟的持续吐字，又能立刻抓出半途假死 |
| **`write`** | 单次向内核发送缓冲区写数据的阻塞上限 | 短超时（`5–10 s`），大上下文 Prompt / 多模态图片上传防挂死 |
| **`pool`** | 等待本地连接池释放空闲槽位的排队上限 | 短超时（`2–5 s`），连接池枯竭时快速暴露过载而非无限堆积协程 |

> **高频线上陷阱：`keepalive_expiry` 竞态导致 `RemoteProtocolError`**
> `httpx` 默认 `Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0)`。在稳态并发 $L = 80$ 的网关里，`max_keepalive_connections=20` 会导致每波请求结束后立刻关闭 60 条刚建好的连接，下一秒流量到来被迫重做 60 次 TLS 握手；而如果把 `keepalive_expiry` 设得**大于**上游 Nginx/ALB 的 `keepalive_timeout`（如上游 60 s、客户端 75 s），就会在第 60.001 秒出现经典竞态——服务端刚发出 `FIN` 关连接，客户端恰好从池里复用它发送新请求，迎头撞上 `FIN/RST` 抛出 `httpx.RemoteProtocolError: Server disconnected without sending a response`。**黄金法则**：令 `max_keepalive_connections ≈ L`，且令 `client_keepalive_expiry < upstream_keepalive_timeout - 10s`。

#### 3. HTTP/2（RFC 9113）二进制分帧多路复用与两层队头阻塞（HOL）
HTTP/1.1 在流式场景存在一个硬伤：**应用层队头阻塞（HTTP-level HOL Blocking）**——同一时刻一条 TCP 连接只能承载 1 条请求/响应流。并发 100 路 SSE 必须开 100 条 TCP+TLS 连接（且浏览器对同一 HTTP/1.1 域名硬性限制最多 **6 条并发连接**，开 7 个聊天标签页直接全站卡死！）。

**HTTP/2（RFC 9113）** 在 TCP 之上引入了**二进制分帧层（Binary Framing Layer）**：所有请求与响应都被拆成携带 31-bit `Stream ID` 的二进制帧（`HEADERS`、`DATA`、`RST_STREAM`、`WINDOW_UPDATE`、`PING`），在**单条 TCP 连接**上并发交错多路复用（`SETTINGS_MAX_CONCURRENT_STREAMS` 通常为 `100–256`）：
- **显著优势**：① 100 路 SSE 仅需 1 次 TCP+TLS 握手，彻底击碎浏览器 6 连接限制；② HPACK 头部压缩省去重复 `Authorization` / `Cookie` 字节；③ **流级原生取消**：客户端只需发送一个 13 字节的 `RST_STREAM(stream_id, CANCEL)` 帧即可毫秒级取消某一条 LLM 生成，**无需拆毁整条 TCP 连接**，其余 99 路流零受影响！
- **两大隐藏工程陷阱**：
  1. **TCP 层队头阻塞（TCP-level HOL Blocking）**：底层毕竟只共享一条 TCP 字节流。在弱网下只要出现 1% 丢包，内核在等该序号包重传期间，会**同时冻住复用到这条连接上的全部 100 条逻辑流**（HTTP/3 基于 QUIC/UDP 才真正根除传输层 HOL）。
  2. **流控窗口与 L4 负载均衡粘性**：HTTP/2 默认单流初始窗口 `65,535 B`，若多路大载荷挤占连接级窗口且消费缓慢，会出现全连接背压卡顿；更关键的是，K8s 默认 `ClusterIP`（iptables/IPVS）是 **L4 连接级负载均衡**——如果网关只建了 1 条 HTTP/2 长连接，哪怕后端扩容到 32 台 vLLM Pod，所有 100% 流量依然会死死打在最初连上的那 **1 台 Pod** 上！因此集群内部走 HTTP/2 / gRPC 必须使用 **L7 代理（Envoy/Nginx）** 或 **客户端负载均衡（Headless Service DNS 轮询）**。

### 2.3 SSE（Server-Sent Events）线协议细节、`Last-Event-ID` 续传与断连取消

#### 1. 必选响应头与 WHATWG 规范解析细节
SSE 定义于 WHATWG HTML Living Standard §9.2，是专为单向流式文本设计的极简 HTTP 协议：

- **必选响应头**：
  - `Content-Type: text/event-stream; charset=utf-8`
  - `Cache-Control: no-cache, no-transform`（`no-transform` 额外禁止中间代理擅自做 Gzip 压缩缓冲！）
  - `X-Accel-Buffering: no`（直接指令 Nginx 逐请求关闭代理缓冲）
  - 注意：`Connection: keep-alive` 仅适用于 HTTP/1.1，在 **HTTP/2（RFC 9113 §8.2.2）中严禁出现逐跳头 `Connection`**，否则会被严格代理直接判定协议错误拒绝！
- **四条最容易写错的解析铁律**：
  1. **跨分片换行归一化**：合法行结束符为 `\r\n`、`\n` 或 `\r`。如果 TCP 恰好把 `\r\n` 切在两个包之间（包 1 末尾是 `\r`，包 2 开头是 `\n`），先对单包调 `.replace("\r\n", "\n")` 会漏掉这个跨包换行导致多出一个虚假空行！必须**先拼接进缓冲再统一归一化**。
  2. **冒号后单空格剥离规则**：按第一个冒号拆分 `field, sep, value = line.partition(":")`，规范明确规定：**仅当 `value` 以单个 ASCII 空格 `0x20` 开头时，剥离这唯一一个空格**。绝对不能用 `value.lstrip()`！否则当 LLM 输出带缩进的代码 Token `data:   def foo():`（冒号后 3 个空格，其中 1 个是协议分隔符、2 个是 Python 缩进！）时，`.lstrip()` 会把代码的合法缩进全部吃光，直接毁掉生成代码的语法！
  3. **多行 `data:` 拼接与空块跳过**：同一个事件块（两个空行之间）内若出现多条 `data:` 行，必须以 `\n` 依次拼接；如果整个块内不含任何 `data:` 行（例如纯注释心跳块 `: keepalive\n\n`），则**不得触发事件派发**。
  4. **注释心跳与四个标准字段**：以 `:` 开头的行是注释（用于每 `15 s` 发送 `: keepalive\n\n` 刷新代理超时与探测死连接）；标准字段为 `event`（默认 `"message"`）、`data`、`id`（更新客户端 `last_event_id` 游标，若值含 U+0000 NULL 则忽略）、`retry`（纯数字毫秒，控制浏览器 `EventSource` 自动重连间隔）。

#### 2. `Last-Event-ID` 原生断点续传架构
在移动端弱网或长周期 Agent 执行场景中，网络闪断极易发生。SSE 原生提供游标续传机制：服务端为每条关键事件赋予单调递增 `id: 42` 并同步写入短期环形缓冲 / Redis Stream（如 TTL 5 分钟）；客户端重连时在 HTTP 请求头带上 `Last-Event-ID: 42`（浏览器原生 `EventSource` 会自动携带），服务端直接跳过 `1..42`、从事件 `43` 无缝续发并衔接实时流，**彻底避免重发 `POST` 导致大模型重复计费或 Agent 工具重复执行副作用**。这同时也是 **MCP 2025-03-26 Streamable HTTP 规范** 实现事件重放的核心机制。

#### 3. 端到端断连检测与取消传播机制
服务端感知客户端断开存在两种模式，可靠性天差地别：

- **脆弱模式（写失败探测）**：等到下一次 `yield` 往 socket 写数据时才触发 `BrokenPipeError` / `ConnectionResetError`。致命缺陷：如果模型此时正在做长达 10 秒的 Prefill 或思维链深度思考（期间没有 `yield`），服务端将全程蒙在鼓里白跑 10 秒！
- **生产模式（ASGI `http.disconnect` 并发事件监听）**：在 Starlette/FastAPI `StreamingResponse` 内部，框架用 `anyio.create_task_group()` 并发运行业务生成器与 `listen_for_disconnect` 协程。一旦客户端 TCP `FIN` 经由反向代理（前提：Nginx 必须配置 `proxy_ignore_client_abort off;`！）抵达 `uvicorn`，内核 `epoll` 立刻触发可读事件且 `recv()` 返回 `0 bytes (EOF)`，`uvicorn` 立即往 ASGI `receive()` 推送 `{"type": "http.disconnect"}`，`listen_for_disconnect` 随即取消整个 `TaskGroup` 向业务生成器注入 `asyncio.CancelledError`——**即便模型正在长静默等待 Prefill，也能在 `< 20 ms` 内进入 `finally` 调用 `engine.abort(request_id)` 止损**！对于手动轮询场景，也可以在循环中显式检查 `await request.is_disconnected()` 作为双保险。

### 2.4 JSON-RPC 2.0 线协议、`stdio` NDJSON / `Content-Length` 与 gRPC 对比

#### 1. JSON-RPC 2.0 规范与四种核心帧
**JSON-RPC 2.0** 是一种传输层完全无关的极简 RPC 协议，构成了 **MCP（Model Context Protocol）** 与 **LSP（Language Server Protocol）** 的全部控制平面消息骨架：

| 帧类型 | 必须字段与互斥约束 | 语义与 MCP / Agent 典型实例 |
| :--- | :--- | :--- |
| **Request（请求）** | `"jsonrpc": "2.0"`, `"id"` (int/str), `"method"`, (`"params"`) | 调用方期待且必获一条同 `id` 响应。例：`initialize`、`tools/list`、`tools/call` |
| **Notification（通知）** | `"jsonrpc": "2.0"`, `"method"`, (`"params"`) | **严禁包含 `"id"`**；接收方**严禁**回复任何响应！例：`notifications/initialized`、`notifications/progress`、`notifications/cancelled` |
| **Success Response** | `"jsonrpc": "2.0"`, `"id"`, `"result"` | `"result"` 与 `"error"` **严格互斥**，绝不可同时出现 |
| **Error Response** | `"jsonrpc": "2.0"`, `"id"` (解析失败时可为 `null`), `"error": {"code", "message", "data"?}` | 标准保留错误码：`-32700` Parse error、`-32600` Invalid Request、`-32601` Method not found、`-32602` Invalid params、`-32603` Internal error；`-32000 ~ -32099` 供服务端自定义错误 |
| **Batch（批处理数组）** | JSON 数组 `[req1, notif1, req2]` | 一次投递多条消息，服务端并发执行后以数组返回所有非 Notification 响应（注意：MCP 2025-06 规范后续已精简弃用 Batch，但标准 JSON-RPC 2.0 引擎需理解其结构） |

#### 2. 两种主流流式帧定界方案：NDJSON（MCP `stdio`）vs `Content-Length`（LSP）
把 JSON-RPC 2.0 放到无边界的 `stdio` 管道或原始 TCP 套接字上跑，必须叠一层帧定界协议（Framing）：

- **NDJSON 行定界（Newline-Delimited JSON，MCP `stdio` 采用）**：每条 JSON 消息序列化为**不含未转义换行符的单行文本**，以 `\n` 结尾。优点是极简、易用 `jq` 调试、直接适配 `reader.readline()`；硬性要求是 `stdout` 零污染（严禁打印任何调试文本）且强制行缓冲或 `flush()`。
- **`Content-Length` 头部定界（LSP / 语言服务器协议采用）**：借鉴 HTTP 头格式，每帧前加 ASCII 头部 `Content-Length: <UTF-8字节数>\r\n\r\n<JSON字节体>`。优点是载荷内允许原生多行缩进 JSON、无需扫描换行即可一次性 `readexactly(n)`；注意点是长度必须按 `len(body.encode("utf-8"))` 精确按**字节数**计算而非 Python `len(str)` 字符数！

#### 3. 异步乱序多路复用与断连唤醒铁律
单条管道上并发发出 5 个耗时差异巨大的工具调用时，生产客户端采用 **`pending: dict[int | str, asyncio.Future]` + 单一后台读循环 + 写锁（`asyncio.Lock`）**：
- **为什么必须加 `write_lock`？**：多个并发协程同时往同一个 `StreamWriter` 写入长帧并 `await writer.drain()` 时，如果不加写锁，帧 A 与帧 B 的字节切片可能交错拼接在一起，彻底毁坏 JSON 帧边界！
- **最容易遗漏的防僵死细节（Transport EOF Fail-All）**：如果子进程突然崩溃退出（`stdout` 读到 EOF `b""`）或 TCP 断开，后台 `_read_loop` 退出前**必须在 `finally` 中遍历 `self._pending` 所有未决 `Future`，统一调用 `fut.set_exception(ConnectionError("transport closed"))`**！否则所有正在 `await fut` 的调用协程将会死等直到漫长的外部超时到期。

#### 4. gRPC（HTTP/2 + Protobuf）在 AI Infra 集群内部的不可替代性
虽然对外向开发者暴露的大模型 API 几乎清一色是 HTTP/SSE + JSON，但走进数据中心内部——例如 **NVIDIA Triton Inference Server、TensorRT-LLM、Temporal Core、Ray、Kubernetes Envoy Mesh 以及大规模推理 Router ↔ Worker 之间**——**gRPC** 是绝对主力：
- **二进制强类型序列化**：Protobuf 编码体积比 JSON 小 `30%–70%`，编解码 CPU 开销低 **`5× – 10×`**（高频传递大量 token ID 数组、embedding 向量或 KV-Cache 块元数据时优势巨大）。
- **原生四种流模式与 Deadline 传播**：基于 HTTP/2 支持 Unary、Server Streaming（等价二进制 SSE）、Client Streaming 与 Bidirectional Streaming（全双工实时音频/多轮控制面），并原生在 HTTP/2 头中携带 `grpc-timeout` 自动跨多跳微服务递减传播剩余预算时间，一跳超时自动沿调用树向下发 `RST_STREAM` 级联中止！

### 2.5 全过程手算 / 逐帧推演（Worked Wire-Byte Walkthrough）

纸上谈兵永远记不住字节边界。下面我们精确到**单个十六进制字节与毫秒时间戳**，手工完整走一遍真实生产中两条最硬核的线协议交互。

#### 推演 A：一条含中文 UTF-8 的 LLM SSE 流跨 3 个 TCP 分片传输 + 客户端 TCP `FIN` 触发 GPU 15 ms 止损

假设客户端向推理网关请求流式输出 `"中文"` 两个字（其中 `"中"` 的 UTF-8 编码为 3 字节 `0xE4 0xB8 0xAD`，`"文"` 为 `0xE6 0x96 0x87`）。网关返回 HTTP/1.1 Chunked 响应头后，正文被 TCP 协议栈在最刁钻的位置切成了 3 个分片：

```text
[响应头 @ t=300ms]
HTTP/1.1 200 OK\r\n
Content-Type: text/event-stream; charset=utf-8\r\n
Cache-Control: no-cache, no-transform\r\n
X-Accel-Buffering: no\r\n
Transfer-Encoding: chunked\r\n
\r\n
```

现在跟踪正文载荷（已剥离 HTTP Chunked 外壳后的原始 SSE 字节流）在客户端增量解码器与服务端之间的逐毫秒演变：

| 时刻 `t` (ms) | 方向 / TCP 分片原始字节（Hex + ASCII 可视化） | 增量 UTF-8 解码器 (`codecs`) 状态 | `SSEParser._buf` 状态与派发结果 |
| :--- | :--- | :--- | :--- |
| **`t = 310`** | **Segment 1 (`S -> C`, 32 Bytes)**：<br>`id: 1\r\nevent: delta\r\ndata: {"t":"` + **`\xe4\xb8`**（`"中"` 3 字节被拦腰劈断！） | 吐出 `id: 1\r\nevent: delta\r\ndata: {"t":"`；**安全暂存残缺字节 `\xe4\xb8`**（若直接调 `.decode("utf-8")` 此处当场抛 `UnicodeDecodeError` 崩盘！） | `_buf = 'id: 1\nevent: delta\ndata: {"t":"'`<br>无 `\n\n`，**派发 `0` 个事件** |
| **`t = 335`** | **Segment 2 (`S -> C`, 10 Bytes)**：<br>**`\xad`**（`"中"` 的最后 1 字节）+ `\xe6\x96\x87"}\r\n\r`（故意把事件结束空行 `\r\n\r\n` 劈在最后 `\n` 之前！） | 将暂存 `\xe4\xb8` 与新到 `\xad` 拼接 → 成功还原 **`"中"`**，继而解码 `"文"}\r\n\r` | 拼接后 `_buf` 末尾为 `"}\r\n\r` → 归一化为 `"}\n\r`（**切忌先丢弃孤立 `\r`！**）<br>尚未凑齐 `\n\n`，**派发 `0` 个事件** |
| **`t = 360`** | **Segment 3 (`S -> C`, 28 Bytes)**：<br>**`\n`**（补齐事件 1 结束符）+ `id: 2\r\ndata: {"t":"AI"}\r\n\r\n` | 完整解码 `\nid: 2\r\ndata: {"t":"AI"}\r\n\r\n` | 拼接后 `\r` + `\n` 合并为 `\n`，瞬间命中两个 `\n\n`！依次派发：<br>① `SSEEvent(event='delta', data='{"t":"中文"}', event_id='1')`<br>② `SSEEvent(event='message', data='{"t":"AI"}', event_id='2')`<br>`_buf = ""`（干净归零） |
| **`t = 370`** | **用户点击 Stop (`C -> S`)**：<br>客户端关闭流，发送 **`TCP FIN`**（Seq 结束标志） | 客户端释放本地 `httpx` 连接槽 | 反向代理收到 `FIN` 后立刻向上游网关发起 **`TCP FIN`**（`proxy_ignore_client_abort off`） |
| **`t = 372`** | **网关内核 → `uvicorn` → Starlette**：<br>内核 `epoll` 通知 Socket 可读 → `recv()` 返回 `b"" (EOF)` → `uvicorn` 投递 ASGI `{"type": "http.disconnect"}` | Starlette `listen_for_disconnect` 收到断连，立即执行 `task_group.cancel_scope.cancel()` | 业务异步生成器在 `await queue.get()` 处立刻被注入 **`asyncio.CancelledError`** |
| **`t = 373 → 385`** | **网关 `finally` → GPU 引擎止损**：<br>生成器在 `finally` 发送 ZMQ `AbortReq(req_id)` → vLLM/SGLang GPU `Scheduler` 在下一个 Decode 迭代步将该请求移出批处理队列 | 回收该请求占用的全部 Paged KV-Cache 物理显存块 | **端到端止损耗时 = `385 - 370 = 15 ms`！** 原本还要继续跑 20 秒的 950 个废 Token 全部免于计算 |

#### 推演 B：MCP JSON-RPC 2.0 单管道双工乱序帧精确交互（逐行线格式）

以下是真实 MCP 客户端与本地 `stdio` 工具子进程之间，在同一条管道上并发执行 2 个慢/快工具、中途取消慢工具、并触发方法不存在错误的 6 帧精确线协议流水（每行严格以 `\n` 结尾）：

```text
# 帧 1 (Client -> Server): 握手确认通知 —— 严禁带 "id"，服务端收到后严禁回包！
-> {"jsonrpc":"2.0","method":"notifications/initialized"}\n
   [Client pending = {}]

# 帧 2 (Client -> Server): 并发发出工具调用 #1 (慢工具 web_search，预计耗时 5000ms)
-> {"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_search","arguments":{"q":"vLLM"}}}\n
   [Client pending = {1: Future_1}]

# 帧 3 (Client -> Server): 不等 #1 返回，立即同管道发出工具调用 #2 (快工具 read_file，耗时 15ms)
-> {"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"app.py"}}}\n
   [Client pending = {1: Future_1, 2: Future_2}]

# 帧 4 (Server -> Client): 工具 #2 率先完成并乱序返回！客户端按 id=2 精准唤醒 Future_2
<- {"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"print('ok')"}]}}\n
   [Client pops id=2 -> Future_2.set_result(...); pending = {1: Future_1}]

# 帧 5 (Client -> Server): 工具 #1 超时，客户端发取消通知（无 id）；服务端取消 CancelScope[1] 且不得再回包
-> {"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1,"reason":"client_timeout"}}\n
   [Client pops id=1 on local TimeoutError; Server cancels in_flight[1] silently]

# 帧 6 (Client -> Server -> Client): 调用不存在方法，服务端按规范返回 -32601 标准错误响应
-> {"jsonrpc":"2.0","id":3,"method":"tools/nonexistent","params":{}}\n
<- {"jsonrpc":"2.0","id":3,"error":{"code":-32601,"message":"Method not found: tools/nonexistent"}}\n
   [Client pops id=3 -> Future_3.set_exception(RpcError(-32601, ...))]
```

### 2.6 生产架构选型决策树与定量对比

面对 AI 网关、多模态实时语音、本地 MCP 工具、集群内部推理引擎路由等不同场景，使用以下决策树与定量对比表一步选定最优协议：

```mermaid
flowchart TD
    START["Design AI / Agent Communication Channel"] --> Q1{"Local child process on same host (e.g. CLI / IDE MCP Server)?"}
    Q1 -->|"Yes"| OPT_STDIO["JSON-RPC 2.0 over stdio (NDJSON + stderr log isolation)"]
    Q1 -->|"No (Over Network)"| Q2{"Need real-time client-to-server streaming (Voice / Video / Barge-in)?"}

    Q2 -->|"Yes"| Q3{"Must traverse public browser / mobile networks?"}
    Q2 -->|"No (Single prompt -> Streaming response)"| Q4{"Internal cluster service-to-service high-QPS RPC?"}

    Q3 -->|"Yes (Web / Mobile Live API)"| OPT_WS["WebSocket (wss://) or WebRTC (Ultra-low latency media)"]
    Q3 -->|"No (Internal Bidi Control Plane)"| OPT_GRPC_BI["gRPC Bidirectional Streaming (HTTP/2 + Protobuf)"]

    Q4 -->|"Yes (Router <-> Engine / Microservices)"| OPT_GRPC["gRPC Server Streaming / Unary (HTTP/2 + Protobuf + L7 LB)"]
    Q4 -->|"No (External API / Browser / Gateway)"| Q5{"Need incremental token output or long tool progress?"}

    Q5 -->|"Yes"| OPT_SSE["HTTP/SSE (text/event-stream) or MCP Streamable HTTP (POST + SSE + Last-Event-ID)"]
    Q5 -->|"No (Short stateless CRUD / Batch poll)"| OPT_REST["Standard REST JSON (HTTP/1.1 or H2 + Keep-Alive)"]
```

| 维度 | REST Polling | **SSE (`text/event-stream`)** | **WebSocket (`wss://`)** | **JSON-RPC 2.0 (`stdio` / Streamable HTTP)** | **gRPC (HTTP/2 + Protobuf)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **通信方向** | 半双工（客户端反复拉取） | **单向长推**（Server → Client） | **全双工**（双向任意实时帧） | 单管道/会话全双工乱序 RPC + 通知 | 四模式全双工流（Unary/Server/Client/Bidi） |
| **线格式与帧开销** | 每次完整 HTTP 头（`400–1500 B`）+ JSON | 仅建连 1 次头，单帧开销 `~10 B` (`data: \n\n`) | 帧头仅 `2–14 B`，支持二进制/文本 | NDJSON 仅 `1 B` (`\n`)，JSON 文本语义清晰 | 二进制帧头 `9 B` + HPACK + Protobuf（极低） |
| **多路复用能力** | 每并发 1 连接（H2 可复用） | H1 每流 1 连接；**H2 单连多流 + `RST_STREAM`** | 单连接需业务层自定义消息 ID 复用 | **原生 `id` 乱序多路复用** | **原生 HTTP/2 Stream ID 多路复用** |
| **防火墙 / CDN / 代理穿透** | 极佳（纯 HTTP） | **极佳**（纯 HTTP，需关代理缓冲与 Gzip） | 中等（需 `101 Upgrade`、连接粘性难扩缩） | `stdio` 仅本机；Streamable HTTP 极佳 | 需 HTTP/2 代理与 L7 负载均衡支持 |
| **原生续传与取消** | 业务手工实现 | **原生 `id:` + `Last-Event-ID`**；TCP FIN/H2 `RST_STREAM` 取消 | 需全手工实现心跳、游标与取消协议 | `notifications/cancelled` + Streamable SSE `Last-Event-ID` | 原生 `grpc-timeout` Deadline 传播 + `RST_STREAM` |
| **AI/Agent 最佳场景** | 离线批处理作业状态查询 | **大模型文本流式生成、推理进度推送** | **实时语音/视频多模态打断（Live API）** | **MCP 本地/远程工具调用与 Agent 互操作** | **集群内 Router ↔ vLLM/TRT-LLM、Temporal、分布式调度** |

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

协议层的 Bug 最折磨人之处在于：**本地 `localhost` 单测 100% 完美，一上生产多跳代理立刻翻车**。以下是三个 AI Infra 团队高频踩中的真实生产故障复盘。

#### 事故 1：Nginx `proxy_buffering on` + Gzip 吞掉所有 SSE 分片，流式打字机退化为“静默 60 秒后 504 超时”

- **① 事故现象与日志特征**：
  - 本地直连 FastAPI (`uvicorn`) 时 Token 逐字流畅蹦出；发布到生产 Kubernetes Ingress（Nginx）后，前端用户反馈“提问后界面转圈卡死 8 秒，突然整段吐出 150 个字”；切换到深度思考推理模型后，思考超过 60 秒直接弹出 `504 Gateway Time-out`，Nginx 错误日志记录：`upstream timed out (110: Connection timed out) while reading response header from upstream`。
- **② 底层根因链**：
  - Nginx 反向代理存在四重默认配置对 SSE 极不友好：
    1. `proxy_buffering on`（默认开启）：Nginx 会把上游返回的小分片先攒进 `proxy_buffer_size`（默认 `4 KB` 或 `8 KB`），攒满之前绝不刷给浏览器！单个 Token 约 80 字节，要等 50–100 个 Token 才会发出一批。
    2. `gzip on`：开启压缩后，zlib 为了追求压缩率会强行缓存输入流，进一步把分片憋死在内存缓冲中。
    3. `proxy_http_version 1.0`（Nginx 默认上游版本竟然是 HTTP/1.0！）：不支持上游 `Transfer-Encoding: chunked` 与持久连接复用的最佳实践。
    4. `proxy_read_timeout 60s`：思维链模型在 65 秒深度思考期没有任何 Token 输出，也没有发 SSE 注释心跳，60 秒一到 Nginx 直接单方面掐断上游连接返回 `504`。
- **③ 一线诊断命令**：
  ```bash
  # 1. 用 curl -N (--no-buffer) -v 直击网关，实时肉眼观察每个 chunk 到达时间与关键响应头！
  # 重点检查: Transfer-Encoding: chunked, X-Accel-Buffering: no, Content-Encoding 是否误带 gzip
  curl -N -v -X POST https://api.example.com/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"deepseek-r1","stream":true,"messages":[{"role":"user","content":"hi"}]}'

  # 2. 用 tcpdump 对比 Nginx 上游(8000端口)与下游(443/80端口)发包时间戳，实锤谁在憋包
  tcpdump -i any -nn -tt -A 'tcp port 8000'
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **应用层修复**：所有 SSE 响应强制附加 `X-Accel-Buffering: no` 与 `Cache-Control: no-cache, no-transform`；同时在流式生成器中启动心跳定时器，每 `15 s` 无新 Token 时自动发送一条注释帧 `: keepalive\n\n` 重置全链路读超时。
  - **网关层（Nginx）标准 SSE 配置**：
    ```nginx
    location /v1/chat/completions {
        proxy_pass http://llm_gateway_upstream;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_cache off;
        gzip off;
        tcp_nodelay on;
        proxy_read_timeout 300s;
        proxy_ignore_client_abort off;
    }
    ```
  - **CI 门禁**：上线自动化网关 E2E 回归测试——通过 Ingress 请求测试 SSE 接口，断言**首分片到达时间 `< 500 ms`**、**响应头无 `Content-Encoding: gzip`** 且**独立接收到的分片数 $\ge 5$**（若被代理合并成 1 大坨立刻红灯拦截）。

#### 事故 2：前端关闭标签页后产生“幽灵 GPU Decode”，KV-Cache 持续顶满引发全集群排队雪崩

- **① 事故现象与日志特征**：
  - 业务上线“一键重新生成 / 刷屏切换问答”交互后，高峰期集群显存突然失控：网关 Nginx 日志里 `499 Client Closed Request` 占比高达 `22%`，但后端 vLLM 监控面板中 `vllm:num_requests_running` 却始终满载、`vllm:gpu_cache_usage_perc` 长期钉在 `98%`，而 `vllm:request_aborted_total` 居然为 **`0`**！新进用户排队 TTFT 从 `400 ms` 恶化至 `15 s`。
- **② 底层根因链**：
  - 端到端取消链条断在了两个隐蔽环节：
    1. **反向代理拦腰截断 FIN**：运维早前为了防止部分同步提交接口因客户端闪断中断事务，全局配置了 `proxy_ignore_client_abort on;`——导致浏览器关页发的 `TCP FIN` 到达 Nginx 就被静默吞掉了，Nginx 根本没关闭通往 FastAPI 网关的上游连接！
    2. **中间层网关生成器未透传取消**：网关在代理转发上游 vLLM 流时，把上游响应封装进了一个独立 `asyncio.create_task()` 写入无界 `Queue`，当下游 FastAPI `StreamingResponse` 收到 `http.disconnect` 取消主生成器时，却忘记在 `finally` 里同时取消上游拉流任务并 `await upstream_resp.aclose()`，导致上游 vLLM 认为客户端还在稳稳收字，兢兢业业跑完 2048 个废 Token！
- **③ 一线诊断命令**：
  ```bash
  # 1. 在网关与推理节点查看连接状态，揪出大量未关闭的 ESTABLISHED / CLOSE-WAIT 僵尸流
  ss -antp | grep -E '8000|8080' | awk '{print $1}' | sort | uniq -c

  # 2. 抓包精准追踪客户端 FIN 到达网关 vs 网关转发 FIN 给 vLLM 的时间差
  tcpdump -i any -nn -tt 'tcp[tcpflags] & (tcp-fin|tcp-rst) != 0 and (port 8080 or port 8000)'
  ```
  同时比对 Prometheus 指标 `rate(nginx_http_499_total[5m])` 与 `rate(vllm_request_aborted_total[5m])`——健康系统两者应接近 **1:1 匹配**；若 499 飙升而 aborted 为 0，必有取消断链！
- **④ 生产修复与 CI 防回归门禁**：
  - **配置与代码修复**：Nginx 流式 `location` 强制 `proxy_ignore_client_abort off;`；网关转发 SSE 时直接将上游 `async with client.stream(...) as up_resp:` 置于 `StreamingResponse` 生成器内部（或绑定至同一 `TaskGroup`），确保下游断连触发 `CancelledError` 时 `async with` 的 `__aexit__` 立即关闭上游 TCP 连接，触发 vLLM 毫秒级 `abort_request()`。
  - **CI 门禁**：端到端断连止损自动化测试（客户端收到第 3 个 Token 立刻关闭连接，断言后端模拟推理任务在 **`< 100 ms`** 内打印取消日志且剩余 Token 计数为 0）。

#### 事故 3：第三方库在 MCP `stdio` Server 偷偷 `print()` 污染 `stdout`，引发全线 JSON-RPC 协议崩溃

- **① 事故现象与日志特征**：
  - 开发团队用 Python 封装了一个本地 RAG MCP Server（通过 `stdio` 接入 Agent 客户端）。开发者直接在终端运行 `python rag_mcp_server.py` 时“看起来一切正常”，但一接入 Claude Desktop / 自研 Agent Harness 就立刻报错挂死：
    ```text
    ValueError: Invalid JSON-RPC 2.0 frame on stdout:
    "2026-03-10 14:22:01 [INFO] Loading sentence-transformers embedding model..."
    ```
  - 删掉自己代码里的 `print()` 后，依然在调用某次向量检索时偶发崩溃，或者发出 `initialize` 请求后客户端死等 30 秒毫无响应。
- **② 底层根因链**：
  - **双重致命根因**：
    1. **`stdout` 协议通道污染**：MCP `stdio` 协议把文件描述符 `fd 1`（`stdout`）作为**唯一且纯净的 NDJSON 线协议通道**。即使业务代码没写 `print()`，导入的第三方 C/Python 库（如 HuggingFace `tqdm` 进度条、老旧库默认 `logging.StreamHandler(sys.stdout)`、甚至底层 C++ 库的 `printf()`）只要往 `fd 1` 输出哪怕 1 字节普通文本，客户端 `readline()` 就会撞上非法 JSON 导致整个会话崩溃！
    2. **非 TTY 全缓冲卡死**：当 `stdout` 被重定向到匿名管道（非交互终端 TTY）时，C 标准库 `stdio` 与 Python 自动把 `stdout` 从行缓冲切换为 **`8 KB` 全缓冲**。一条 120 字节的 `initialize` 响应被死死闷在子进程内存缓冲里根本没刷进内核管道，父进程永远读不到第一行！
- **③ 一线诊断命令**：
  ```bash
  # 1. 黄金冒烟测试：把合法 JSON-RPC 握手行喂进 stdin，用 jq 严审 stdout 每一行是否 100% 为合法 JSON！
  echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
    | python -u rag_mcp_server.py 2>/tmp/mcp_err.log | jq .

  # 2. 如果怀疑底层 C 扩展绕过 sys.stdout 直接写系统调用 fd=1，用 strace 抓现行！
  strace -e trace=write -s 200 -f -p <SERVER_PID> 2>&1 | grep '^write(1,'
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **OS 文件描述符级“金钟罩”隔离（连 C++ `printf` 一并拦截！）**：在 MCP `stdio` Server 入口文件**导入任何第三方重型库之前**，直接把原始 `fd 1` 复制保存给专属协议通道，再把进程级 `fd 1` 与 `sys.stdout` 全部重定向到 `fd 2`（`stderr`）：
    ```python
    import os, sys

    # 1. 复制真实的 fd 1 作为纯净的 JSON-RPC 协议写通道（开启行缓冲 buffering=1）
    _proto_fd = os.dup(1)
    PROTOCOL_OUT = os.fdopen(_proto_fd, "w", encoding="utf-8", buffering=1)

    # 2. 将进程级 fd 1 指向 fd 2 (stderr) —— 从此无论是 Python print() 还是 C++ printf()
    #    都只能安全落进 stderr 日志流，永远不可能污染 JSON-RPC 协议线！
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    ```
  - **CI 门禁**：所有 MCP `stdio` Server 在 CI 中强制执行管道冒烟测试（带 `-u` 启动，发送 `initialize` + `tools/list` + `tools/call`，严格校验 `stdout` 的**每一行**均通过 `decode_jsonrpc_message()` 校验且零非 JSON 杂质）。

## 3. 工程实战与最小可运行代码

### 实战 1：Naive vs Production 增量 SSE 解析器 + 异步 JSON-RPC 2.0 乱序多路复用器（纯标准库，直接运行）

保存为 `wire_protocol_demo.py` 直接运行 `python wire_protocol_demo.py`。脚本自包含三项生产级验证：
1. **Part 1 — Naive vs Production SSE 字节流拆包压测**：将含中文多字节 UTF-8、代码缩进空格（`data:   def f():`）、多行 `data:`、注释心跳与 `\r\n\r\n` 的真实 SSE 流，按极端随机碎片（甚至劈开 3 字节中文与 `\r|\n`）喂给两种解析器，现场对比 Naive 崩溃 vs Production 100% 精准重组。
2. **Part 2 — 全双工 JSON-RPC 2.0 乱序多路复用**：5 个耗时倒序（`250 ms → 50 ms`）的并发工具请求在单条 TCP 流上乱序返回、按 `id` 精确归位，总耗时从串行 `750 ms` 压缩至 `~255 ms`，同时验证 Notification 零回包、`-32601` 方法不存在与 `-32700` 畸形 JSON 错误处理。
3. **Part 3 — 对端突然断连（EOF）全量唤醒防僵死校验**：模拟服务端进程突然崩溃断开，验证所有在途 `pending` Future 在 `< 10 ms` 内全部被 `ConnectionError` 唤醒而非干等超时。

```python
import asyncio
import codecs
import json
import time
from dataclasses import dataclass
from typing import Iterator


# ==============================================================================
# Part 1: Naive vs Production-Grade 增量字节级 SSE 状态机解析器
# ==============================================================================
@dataclass(frozen=True)
class SSEEvent:
    event: str
    data: str
    event_id: str | None = None


class IncrementalByteSSEParser:
    """严格遵循 WHATWG SSE 规范的字节级增量解析器：
    - 增量 UTF-8 解码（安全处理跨 TCP 分片的多字节中文字符）
    - 拼接后统一归一化 CRLF（安全处理跨分片 \\r | \\n 切分）
    - 严格剥离冒号后至多 1 个前导空格（保护代码缩进！）
    - 支持多行 data: 拼接、注释心跳跳过与事件 id 跟踪
    """

    def __init__(self) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buf = ""

    def feed_bytes(self, chunk: bytes, *, final: bool = False) -> Iterator[SSEEvent]:
        text = self._utf8.decode(chunk, final=final)
        self._buf += text

        # 关键防跨包陷阱：若缓冲恰好以 '\r' 结尾，暂留它等下一个包看是否紧跟 '\n'
        trailing_cr = ""
        if not final and self._buf.endswith("\r"):
            trailing_cr = "\r"
            self._buf = self._buf[:-1]

        self._buf = self._buf.replace("\r\n", "\n").replace("\r", "\n")

        while "\n\n" in self._buf:
            raw_block, self._buf = self._buf.split("\n\n", 1)
            event = self._parse_block(raw_block)
            if event is not None:
                yield event

        self._buf += trailing_cr

    @staticmethod
    def _parse_block(block: str) -> SSEEvent | None:
        event_name = "message"
        event_id: str | None = None
        data_lines: list[str] = []

        for line in block.split("\n"):
            if not line or line.startswith(":"):  # 空行或 : keepalive 注释心跳
                continue
            field, sep, value = line.partition(":")
            if sep and value.startswith(" "):     # WHATWG 铁律：最多剥离 1 个空格！
                value = value[1:]
            if field == "data":
                data_lines.append(value)
            elif field == "event":
                event_name = value
            elif field == "id" and "\x00" not in value:
                event_id = value

        if not data_lines:
            return None
        return SSEEvent(event=event_name, data="\n".join(data_lines), event_id=event_id)


def verify_sse_fragmentation() -> None:
    # 构造带中文多字节 UTF-8、2 空格 Python 缩进、多行 data、心跳注释与 CRLF 的真实线流
    raw_wire = (
        b": keepalive\r\n\r\n"
        b'id: 1\r\nevent: delta\r\ndata: {"t":"\xe4\xb8\xad\xe6\x96\x87"}\r\n\r\n'
        b"id: 2\r\nevent: code\r\ndata: def hi():\r\ndata:   return 1\r\n\r\n"
        b"data: [DONE]\r\n\r\n"
    )
    # 精准在最刁钻字节处切分：劈断 "中"(\xe4\xb8 | \xad) 以及事件结束空行(\r\n\r | \n)！
    mid_zhong = raw_wire.index(b"\xe4\xb8\xad") + 2
    mid_crlf = raw_wire.index(b"\r\n\r\n", mid_zhong) + 3
    cut_points = [17, mid_zhong, mid_crlf, mid_crlf + 1, mid_crlf + 22, mid_crlf + 38, len(raw_wire)]
    fragments: list[bytes] = []
    prev = 0
    for pt in cut_points:
        fragments.append(raw_wire[prev:pt])
        prev = pt

    # 1) Naive 做法：直接对每个分片 .decode("utf-8")
    naive_err = None
    try:
        for frag in fragments:
            _ = frag.decode("utf-8")
    except UnicodeDecodeError as exc:
        naive_err = f"UnicodeDecodeError: {exc.reason}"
    assert naive_err is not None, "Expected naive decode to fail on split UTF-8 byte"

    # 2) Production 增量解析器：完美免疫任意字节切分
    parser = IncrementalByteSSEParser()
    parsed: list[SSEEvent] = []
    for frag in fragments:
        parsed.extend(parser.feed_bytes(frag))
    parsed.extend(parser.feed_bytes(b"", final=True))

    print(f"[SSE Naive]      FAILED as expected -> {naive_err}")
    print(f"[SSE Production] Parsed {len(parsed)} events across {len(fragments)} hostile TCP fragments:")
    for ev in parsed:
        print(f"   id={ev.event_id!s:<4} event={ev.event:<7} data={ev.data!r}")
    # 验证代码缩进空格（冒号后 3 空格 -> 剥离 1 个保留 2 个缩进空格）完好无损！
    assert parsed[1].data == "def hi():\n  return 1", f"Indentation corrupted: {parsed[1].data!r}"


# ==============================================================================
# Part 2 & 3: 生产级异步 JSON-RPC 2.0 全双工乱序多路复用器
# ==============================================================================
async def rpc_server_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    write_lock = asyncio.Lock()

    async def send(obj: dict) -> None:
        payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        async with write_lock:  # 严防多并发协程交错写入撕裂帧边界！
            writer.write(payload)
            await writer.drain()

    async def dispatch(msg: dict) -> None:
        if "id" not in msg:  # JSON-RPC 2.0 铁律：Notification 严禁回包
            print(f"[RPC Server] Notification received (no reply): {msg.get('method')}")
            return
        req_id = msg["id"]
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "slow_echo":
            await asyncio.sleep(float(params.get("delay", 0.05)))
            await send({"jsonrpc": "2.0", "id": req_id, "result": params})
        elif method == "crash_transport":
            # 模拟子进程/远端突然宕机关闭连接
            writer.close()
        else:
            await send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })

    try:
        async with asyncio.TaskGroup() as tg:
            while line := await reader.readline():
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                        await send({
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request"},
                        })
                        continue
                    tg.create_task(dispatch(msg))
                except json.JSONDecodeError:
                    await send({
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    })
    finally:
        if not writer.is_closing():
            writer.close()
        await writer.wait_closed()


class JsonRpcClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._write_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._read_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            while line := await self._reader.readline():
                msg = json.loads(line)
                req_id = msg.get("id")
                fut = self._pending.pop(req_id, None)
                if fut and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(f"RPC Error {msg['error']}"))
                    else:
                        fut.set_result(msg.get("result"))
        finally:
            # 生产铁律：传输层 EOF/断开时立刻唤醒全部残留 pending Future，绝不让调用方干等超时！
            err = ConnectionError("JSON-RPC transport closed unexpectedly")
            for req_id, fut in list(self._pending.items()):
                if not fut.done():
                    fut.set_exception(err)
            self._pending.clear()

    async def send_raw(self, raw_bytes: bytes) -> None:
        async with self._write_lock:
            self._writer.write(raw_bytes)
            await self._writer.drain()

    async def notify(self, method: str, params: dict | None = None) -> None:
        frame: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        await self.send_raw((json.dumps(frame, separators=(",", ":")) + "\n").encode("utf-8"))

    async def call(self, method: str, params: dict | None = None, timeout: float = 2.0):
        self._next_id += 1
        req_id = self._next_id
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        frame = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        await self.send_raw((json.dumps(frame, separators=(",", ":")) + "\n").encode("utf-8"))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError:
            self._pending.pop(req_id, None)
            raise

    async def close(self) -> None:
        if not self._writer.is_closing():
            self._writer.close()
        await self._writer.wait_closed()
        self._read_task.cancel()
        try:
            await self._read_task
        except asyncio.CancelledError:
            pass


async def main() -> None:
    print("=== Part 1: Hostile TCP Fragmentation SSE Verification ===")
    verify_sse_fragmentation()

    print("\n=== Part 2: Async JSON-RPC 2.0 Out-of-Order Multiplexing ===")
    srv = await asyncio.start_server(rpc_server_handler, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    cli = JsonRpcClient(reader, writer)

    await cli.notify("notifications/initialized")
    t0 = time.perf_counter()
    delays = [0.25, 0.20, 0.15, 0.10, 0.05]  # 故意倒序耗时，验证单管道乱序精准归位
    res = await asyncio.gather(
        *(cli.call("slow_echo", {"msg": f"tool-{i+1}", "delay": d}) for i, d in enumerate(delays))
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[RPC Client] 5 out-of-order RPCs done in {elapsed_ms:.1f} ms (serial=750.0 ms, speedup={750/elapsed_ms:.2f}x)")
    assert [r["msg"] for r in res] == [f"tool-{i+1}" for i in range(5)]

    try:
        await cli.call("missing_tool")
    except RuntimeError as exc:
        print(f"[RPC Client] Expected -32601 error caught -> {exc}")

    print("\n=== Part 3: Transport Crash Fast-Fail Wakeup (No Hanging Futures) ===")
    t_crash = time.perf_counter()
    slow_fut = asyncio.create_task(cli.call("slow_echo", {"msg": "stuck", "delay": 10.0}, timeout=10.0))
    await asyncio.sleep(0.02)
    # 触发服务端意外断连，检验 10s 超时的调用是否立刻以 ConnectionError 唤醒！
    await cli.send_raw(b'{"jsonrpc":"2.0","id":999,"method":"crash_transport"}\n')
    try:
        await slow_fut
    except ConnectionError as exc:
        wakeup_ms = (time.perf_counter() - t_crash) * 1000.0
        print(f"[RPC Client] Pending 10s RPC woken in {wakeup_ms:.1f} ms on EOF -> {exc}")

    await cli.close()
    srv.close()
    await srv.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
```

### 实战 2：生产级 FastAPI SSE 服务端（支持 `Last-Event-ID` 断点续传 + 心跳注释 + 断连级联取消 GPU Worker）

保存为 `sse_cancel_server.py` 并运行 `uvicorn sse_cancel_server:app --port 8000`（配合 `curl -N -v http://127.0.0.1:8000/stream` 或带 `-H "Last-Event-ID: 10"` 实测续传与 `Ctrl+C` 秒级止损）：

```python
import asyncio
import json
import time
from fastapi import FastAPI, Header, Request
from fastapi.responses import StreamingResponse

app = FastAPI()

# 模拟短期事件历史缓冲（生产环境替换为 Redis Stream）
EVENT_HISTORY = [(idx, f"tok_{idx} ") for idx in range(1, 51)]


@app.get("/stream")
async def stream_tokens(
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
):
    start_after = int(last_event_id) if (last_event_id and last_event_id.isdigit()) else 0
    queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(maxsize=16)

    async def simulated_gpu_decode_worker() -> None:
        """模拟后端 GPU 推理引擎任务：把增量 Token 推入有界队列，收到取消立刻释放显存！"""
        try:
            for idx, text in EVENT_HISTORY:
                if idx <= start_after:
                    continue  # Last-Event-ID 断点续传：跳过客户端已收事件
                await asyncio.sleep(0.08)  # 模拟 12.5 tok/s 解码节拍
                await queue.put((idx, text))
            await queue.put(None)
        except asyncio.CancelledError:
            print("[GPU Worker] ABORTED -> Released Paged KV-Cache blocks immediately!")
            raise

    async def token_generator():
        t0 = time.perf_counter()
        worker_task = asyncio.create_task(simulated_gpu_decode_worker())
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    # 15s 无新 Token 自动发注释心跳，防止代理 60s 读超时掐线
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    yield "data: [DONE]\n\n"
                    break
                idx, text = item
                payload = json.dumps({"token_id": idx, "text": text}, ensure_ascii=False)
                yield f"id: {idx}\nevent: delta\ndata: {payload}\n\n"
        except asyncio.CancelledError:
            print(f"[SSE Server] Client disconnected at {(time.perf_counter()-t0)*1000:.1f} ms")
            raise
        finally:
            # 核心止损：无论正常结束还是客户端断连，必级联取消后台推理任务并等待回收！
            if not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass
            print("[SSE Server] Cleanup complete (zero zombie GPU decode).")

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
```

### 预期定量输出参考（实战 1 实测基线）

| 验证维度 | 预期输出指标 | 协议不变量验证 |
| :--- | :--- | :--- |
| **Part 1: Naive SSE 切包** | 立即抛出 `UnicodeDecodeError: unexpected end of data` | 证明直接对单次 `recv()` 调 `.decode("utf-8")` 必然在多字节中文跨包时崩溃 |
| **Part 1: Production SSE** | 跨 7 个极端碎片完整还原 `3` 条有效事件（自动过滤 `: keepalive`），代码缩进 `def hi():\n  return 1` 100% 保留 | 验证增量 UTF-8、跨包 `\r|\n` 归一化与单空格剥离铁律 |
| **Part 2: JSON-RPC 乱序复用** | 5 路倒序延迟请求总耗时 `~255–275 ms`（串行 `750 ms`，提速 **`~2.8×–3.0×`**），返回顺序与入参完全一致 | 验证单管道 `id` 精准配对、写锁防帧撕裂、Notification 静默与 `-32601` 标准错误 |
| **Part 3: 对端崩溃 EOF 唤醒** | 挂在 10 秒超时的在途 RPC 在 **`~22–35 ms`** 内立刻以 `ConnectionError` 快速失败 | 验证 `_read_loop` `finally` 全量唤醒机制，杜绝僵尸协程 |

### 生产调优检查清单（Production Tuning Checklist）

| 检查项 | 生产推荐基线 | 违背后果 |
| :--- | :--- | :--- |
| **TCP 小包低延迟** | 服务端与代理全部开启 `TCP_NODELAY`（`nginx: tcp_nodelay on;`） | 与 Delayed ACK 撞车产生 `40 ms / 200 ms` 周期性吐字卡顿 |
| **SSE 代理穿透头** | 响应头必带 `X-Accel-Buffering: no` 与 `Cache-Control: no-cache, no-transform`；Nginx 关 `proxy_buffering` 与 `gzip` | 4 KB 缓冲憋住流式打字机，退化为卡顿大块输出甚至 504 |
| **断连止损传播** | Nginx 设 `proxy_ignore_client_abort off;`；Starlette 生成器 `finally` 级联取消上游流 / 调 `engine.abort()` | 幽灵 GPU Decode 白烧 15%+ 集群算力并钉死 KV-Cache |
| **`httpx` 四件套超时** | `Timeout(connect=5.0, read=45.0, write=10.0, pool=5.0)` + 服务端 `15 s` `: keepalive\n\n` | 长思考误杀或半开死连接耗光全机连接池 |
| **Keep-Alive 池与过期对齐** | `max_keepalive_connections ≈ L`；`keepalive_expiry < upstream_keepalive_timeout - 10s` | 频繁 TLS 重握手（损 `80–150 ms`）或竞态触发 `RemoteProtocolError` |
| **MCP `stdio` 通道隔离** | 启动最顶部 `os.dup(1)` + `os.dup2(2, 1)`，进程带 `-u`，所有日志打向 `sys.stderr` | 第三方库 `print()` 污染 NDJSON 协议流，引发 `-32700` 全线崩溃 |
| **JSON-RPC 写锁与断连唤醒** | 共享流写入必加 `asyncio.Lock`；读循环 `finally` 必对所有残留 `pending` Future 抛 `ConnectionError` | 高并发下多帧交错粘连损坏，或子进程崩溃后调用方僵死超时 |
| **内部 HTTP/2 / gRPC 负载均衡** | K8s 内部使用 L7 代理（Envoy）或客户端多连接轮询，禁止裸 L4 `ClusterIP` 单连接打满单 Pod | 后端扩至 32 台推理节点但 100% 流量仍全砸在 1 台 Pod 上 |

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **RFC 9112 (HTTP/1.1)**、**RFC 9113 (HTTP/2)**、**WHATWG SSE 规范**、**JSON-RPC 2.0 规范**，以及 **`encode/starlette`**、**`modelcontextprotocol/python-sdk`**、**`vllm` / `sglang`**、**`encode/httpx`**、**`openai-python`** 贯通起来，你会发现 AI 与 Agent 基础设施的通信层并不复杂——它就是一张围绕 **“帧定界（Framing）× 并发关联（Correlation）× 全链路止损（Cancellation）× 连接池复用（Pooling）”** 四根支柱搭起来的协议栈：

1. **流式字节的帧定界（Framing over Byte Stream）**：TCP 与 Unix 管道（`stdio`）都是无边界字节流。上层必须用增量解码状态机锁定帧边界——MCP `stdio` 约定<strong>单行 NDJSON（`\n` 定界）</strong>并严格隔离 `fd 1`；LSP 采用 **`Content-Length` 字节头定界**；HTTP SSE 约定**空行（`\n\n` / `\r\n\r\n`）定界**并配合 `X-Accel-Buffering: no` 击穿反向代理缓冲。
2. **全链路取消传播（End-to-End Cancellation Propagation）**：在推理与 Agent 系统中，网络协议层绝非单纯的数据通道，而是**算力止损阀门**。从浏览器发 TCP `FIN`（或 HTTP/2 `RST_STREAM`），到 Nginx `proxy_ignore_client_abort off` 透传、Starlette 捕获 ASGI `http.disconnect`、再到 vLLM/SGLang 向 GPU 调度器投递 `abort(request_id)` 释放 KV-Cache 块，或者 MCP 客户端发 `notifications/cancelled` 取消服务端 `CancelScope`——任何一跳断链，都会演变为白烧 GPU 与 API 账单的失控事故。
3. **两大 AI 传输路径的协议全景对照**：

| 维度 | LLM 推理流（vLLM / SGLang / OpenAI SSE） | Agent 工具协议（MCP `stdio` vs Streamable HTTP） |
| :--- | :--- | :--- |
| **底层传输与帧格式** | `POST /v1/chat/completions` + `Transfer-Encoding: chunked` + SSE `data: {...}\n\n` + `data: [DONE]\n\n` | `stdio`：NDJSON 行帧；Streamable HTTP：单一 `/mcp` 端点，`POST` 回 JSON 或升级 SSE，`GET` 承接服务端主动推送 |
| **并发与乱序复用** | HTTP/1.1 单连接同刻 1 条流（靠 `httpx` 连接池多连接并行）；HTTP/2 / gRPC 可单连多流 | 单条 `stdio` 管道或 HTTP 会话内靠 JSON-RPC `id`（int/str）关联乱序响应 |
| **取消与止损语义** | 客户端关闭 TCP / 发 `RST_STREAM` → ASGI `http.disconnect` → 生成器 `CancelledError` → 调引擎 `abort()` 释放 KV 块 | 客户端发无 `id` 的 Notification `notifications/cancelled`（含 `requestId`）→ 服务端取消对应 `CancelScope` 且禁回包 |
| **断线续传 / 会话关联** | 上层应用基于已收 Token 续传，或带 `id:` 配合流缓存重放 | Streamable HTTP 通过 `Mcp-Session-Id` 绑定会话，并通过 SSE `id:` + `Last-Event-ID` 精准补发断线遗漏事件 |

### 4.2 标杆源码行级解剖（Line-Level Source Code Anatomy）

#### 1. `encode/starlette` (`starlette/responses.py`) & `anyio` CancelScope：毫秒级断连取消的真正引擎
- **源码路径**：`starlette/responses.py`（`StreamingResponse.__call__`、`listen_for_disconnect`、`stream_response`）。
- **核心骨架逐行解剖**：

```python
# === 精炼还原自 encode/starlette: starlette/responses.py (StreamingResponse) ===
async def listen_for_disconnect(self, receive: Receive) -> None:
    while True:
        message = await receive()            # 挂起在 ASGI receive 队列，等待 uvicorn 通知
        if message["type"] == "http.disconnect":
            break                            # 收到客户端 TCP FIN / EOF -> 立刻跳出循环！

async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
    async with anyio.create_task_group() as task_group:
        async def wrap(func) -> None:
            await func()
            # 关键设计：无论是流正常播完，还是 listen_for_disconnect 提前返回，
            # 都会第一时间调用 cancel_scope.cancel() 瞬间中止另一侧协程！
            task_group.cancel_scope.cancel()

        task_group.start_soon(wrap, partial(self.stream_response, send))
        await wrap(partial(self.listen_for_disconnect, receive))
```

- **直击本质的工程洞察**：
  - 正因为 `listen_for_disconnect` 与 `stream_response` 并发跑在同一个 **`anyio.TaskGroup`** 里，哪怕你的推理引擎此刻正在执行耗时 12 秒的 Prefill（`stream_response` 根本没有执行下一次 `yield`！），只要客户端 TCP `FIN` 到达 `uvicorn`，`listen_for_disconnect` 立刻返回并触发 `task_group.cancel_scope.cancel()`，强行往异步生成器当前挂起的 `await` 点注入 `asyncio.CancelledError`！
  - **唯一会破坏这套机制的写法**：在生成器内部执行了同步阻塞操作（如 `time.sleep` 或同步 `requests`），导致主循环无法进入 `listen_for_disconnect` 也无法向生成器注入取消异常。

#### 2. `modelcontextprotocol/python-sdk`：`stdio` / Streamable HTTP 双传输与精准取消闭环
- **源码路径**：
  - `src/mcp/shared/session.py`（`BaseSession`、`send_request`、`_receive_loop`、`_in_flight`）
  - `src/mcp/client/stdio/__init__.py` 与 `src/mcp/server/stdio.py`（NDJSON `stdio` 传输层）
  - `src/mcp/client/streamable_http.py` 与 `src/mcp/server/streamable_http.py`（Streamable HTTP + SSE 传输层）
- **核心机制与工程取舍**：
  1. **协议与传输彻底解耦**：`BaseSession` 不关心底层是本地 `stdio` 管道还是远程 HTTP+SSE，它仅面向一对 AnyIO 零缓冲内存流 `(read_stream, write_stream)` 交换 `SessionMessage`。发送请求时递增 `_request_id` 并在 `_response_streams[req_id]` 注册一次性响应通道；后台 `_receive_loop` 读到回包时按 `message.id` 精准派发，实现完全乱序多路复用。
  2. **MCP 2025-03-26 Streamable HTTP 演进**：旧版 HTTP+SSE 强迫客户端先维护一条 `GET /sse` 长连接再另开 `POST /messages` 发送请求，在无状态 Serverless 与多副本网关上极难维持路由粘性。`streamable_http.py` 将其统一收口至单一 `/mcp` 端点——简单请求直接 `POST` 回 `application/json`；需要流式进度推送（`notifications/progress`）的长工具调用则由服务端把同一条 `POST` 响应无缝升级为 `text/event-stream` SSE，并借助 `Mcp-Session-Id` 头与 `EventStore` 实现基于 `Last-Event-ID` 的断线事件重放。
  3. **`notifications/cancelled` 竞态隔离**：客户端超时取消某条工具调用时发出无 `id` 通知；服务端定位 `_in_flight[requestId]` 调用 `cancel_scope.cancel()`，且规范强制规定服务端**不得**再对已取消请求返回任何成功或错误帧，避免迟到回包污染客户端状态机。

#### 3. `vllm-project/vllm`、`sgl-project/sglang` 与 `openai/openai-python`：从网关到显存块的止损链路
- **源码路径**：
  - `vllm`：`vllm/entrypoints/openai/serving_chat.py`（`chat_completion_stream_generator`）、`vllm/entrypoints/openai/api_server.py`（`with_cancellation`）、`vllm/v1/engine/async_llm.py`（`AsyncLLM.generate` / `abort`）
  - `sglang`：`python/sglang/srt/entrypoints/openai/serving_chat.py`、`python/sglang/srt/managers/tokenizer_manager.py`（向 `Scheduler` 投递 ZMQ `AbortReq`）
  - `openai-python`：`src/openai/_streaming.py`（`SSEDecoder`）
- **核心机制与工程取舍**：
  1. **服务端全链路止损**：Starlette 注入 `CancelledError` 进入 `chat_completion_stream_generator` 的 `finally` 块后，vLLM 立即通过 `AsyncLLM.abort(request_id)`（SGLang 通过 `TokenizerManager.abort_request()` 发送 ZMQ `AbortReq`）通知独立进程里的 GPU `Scheduler`。调度器在下一个 Decode Step（`< 30 ms`）把该请求踢出运行批次，立刻回收其占用的 Paged KV-Cache 物理块。
  2. **工业级 `SSEDecoder`（`openai/_streaming.py`）**：严格按 WHATWG 规范实现行级状态机——先通过 `iter_lines()` 兼容 `\r\n` / `\n` / `\r`，逐行跳过 `:` 注释心跳，对字段值执行**单空格剥离**（`if value.startswith(" "): value = value[1:]`），收集多行 `data:` 并在空行统一拼接派发，识别 OpenAI 终止哨兵帧 `data: [DONE]` 后主动结束流。

#### 4. `encode/httpx` & `encode/httpcore`：流式连接独占与 Keep-Alive 池内幕
- **源码路径**：`httpx/_client.py`（`AsyncClient.stream`）、`httpx/_config.py`（`Limits`、`Timeout`）、`httpcore/_async/connection_pool.py`（`AsyncConnectionPool`）。
- **核心机制与工程取舍**：
  - 在 HTTP/1.1 模式下，`AsyncConnectionPool` 为每条在途流式响应**独占锁定一条底层 TCP 连接**，直至流读到 EOF 或调用方显式退出 `async with client.stream(...)` 执行 `aclose()` 才会归还空闲池（HTTP/2 模式下单条连接可同时分配给多个并发流直至达到 `max_concurrent_streams`）。
  - 如果未读完响应体便中途退出流（例如客户端收到第 5 个 Token 点击 Stop 主动取消），`httpcore` 无法把一条还有未读残余字节的 HTTP/1.1 连接直接放回 Keep-Alive 池复给下个请求（否则下个请求会读到上一个流的垃圾残余字节！），只能**直接关闭该 TCP 连接并释放槽位**——这也是 HTTP/2 `RST_STREAM` 相比 HTTP/1.1 在高频打断场景下的巨大结构优势。

### 4.3 经典协议规范与本地复现桥接（Classic Specs + Local Repro Bridge）

本节点直接建立在五大互联网与 AI 开放协议规范之上，吃透它们的边界条款远比死背某个 SDK 版本更保值：

| 权威协议规范 | 核心强制条文与线上红线 | 本地动手复现桥接（Local Repro Bridge） |
| :--- | :--- | :--- |
| **WHATWG HTML Living Standard — SSE (§9.2)** | 空行切帧、跨包 CRLF 归一化、冒号后最多剥离 1 个空格、多行 `data:` 以 `\n` 拼接、注释心跳跳过、`Last-Event-ID` 续传 | 补全 [`./labs/exercise.py`](./labs/exercise.py) 的 `SSEParser`，运行 `python scripts/run-labs.py --node network-sse-rpc --mode bugs` 亲眼复现多行切帧断裂故障！ |
| **JSON-RPC 2.0 Specification** | 四种帧结构、`result`/`error` 严格互斥、`Notification` 严禁带 `id` 且严禁回包、标准保留错误码 `-32700 ~ -32603` | 补全 `./labs/exercise.py` 的 `encode_jsonrpc_*`、`decode_jsonrpc_message` 与 `JsonRpcResponseRouter`，复现丢失 `id` 错乱配对故障 |
| **RFC 9112 (HTTP/1.1 Message Syntax)** | `Transfer-Encoding: chunked` 与 `Content-Length` 互斥、Keep-Alive 持久连接复用与半关闭竞态处理 | 运行第 3 节 `sse_cancel_server.py`，用 `curl -N -v` 实地抓看 `Transfer-Encoding: chunked` 与 `X-Accel-Buffering: no` |
| **RFC 9113 (HTTP/2)** | 二进制分帧（`HEADERS`/`DATA`/`RST_STREAM`/`WINDOW_UPDATE`）、单连接多路复用、严禁逐跳 `Connection` 头、TCP 层 HOL 权衡 | 结合进阶挑战 3 用 `httpx.AsyncClient(http2=True)` 对比 H1 vs H2 并发 SSE 连接数与取消表现 |
| **MCP Transport Spec (2025-03-26)** | `stdio` NDJSON + `fd 1` 纯净隔离；Streamable HTTP 单端点 `/mcp` + `Mcp-Session-Id` + SSE 升级与事件重放 | 运行第 3 节 `wire_protocol_demo.py` 及 Lab 2，为下一阶段完整 MCP 协议栈打通底座 |

- **跨阶段精准衔接**：
  - **承接上游并发与 HTTP 基础**：所有异步取消、背压与子进程管道防死锁直接建立在 [python-asyncio](/notes/00-foundations/python-asyncio/) 与 [http-json-api](/notes/00a-zero-foundations/http-json-api/) 之上。
  - **直通阶段 1（结构化工具、MCP 协议与工具网关）**：在 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 中你将基于 SSE 增量流拼接分片化 `tool_calls` JSON；在 [mcp-protocol](/notes/01-agent-infra-basics/mcp-protocol/) 与 [tool-gateway](/notes/01-agent-infra-basics/tool-gateway/) 中，本节的 JSON-RPC 2.0 多路复用器与 `httpx` 连接池将直接升格为完整企业级工具调用层。
  - **直通阶段 3 & 4（单卡压测与集群路由）**：在 [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/) 与 [cluster-routing-epd](/notes/04-ai-infra-advanced/cluster-routing-epd/) 中，你将用调优后的 SSE 客户端压测 TTFT/TPOT、验证断连止损释放 KV 显存，并处理跨机 HTTP/2 与 gRPC 路由均衡。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **协议规范** | WHATWG SSE Spec (§9.2) & JSON-RPC 2.0 Spec | SSE 帧定界/单空格剥离/`Last-Event-ID`；JSON-RPC 四帧、Notification 禁回包与标准错误码 | [WHATWG SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html) / [jsonrpc.org](https://www.jsonrpc.org/specification) |
| **IETF RFC** | RFC 9112 (HTTP/1.1) & RFC 9113 (HTTP/2) | Chunked 编码语法、Keep-Alive 复用、HTTP/2 二进制流多路复用、`RST_STREAM` 取消与流控 | [RFC 9112](https://httpwg.org/specs/rfc9112.html) / [RFC 9113](https://httpwg.org/specs/rfc9113.html) |
| **RPC 规范** | gRPC over HTTP/2 Protocol Spec | Protobuf 长度前缀帧、四种流式模式、`grpc-timeout` Deadline 传播与状态码 | [gRPC over HTTP2](https://github.com/grpc/grpc/blob/master/doc/PROTOCOL-HTTP2.md) |
| **标杆源码** | `encode/starlette` | `StreamingResponse` 用 AnyIO `TaskGroup` 并发监听 `http.disconnect` 注入取消信号 | [starlette/responses.py](https://github.com/encode/starlette/blob/master/starlette/responses.py) |
| **标杆源码** | `modelcontextprotocol/python-sdk` | `BaseSession` ID 乱序关联、`stdio` NDJSON vs Streamable HTTP SSE、`notifications/cancelled` | [src/mcp/shared/session.py](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/shared/session.py) / [streamable_http.py](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/streamable_http.py) |
| **标杆源码** | `vllm-project/vllm` & `sgl-project/sglang` | OpenAI 兼容 SSE 流式生成、ASGI 断连监听与 `abort()`/`AbortReq` 毫秒级释放 KV 槽位 | [vllm serving_chat.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/serving_chat.py) / [sglang http_server.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) |
| **标杆源码** | `encode/httpx` & `encode/httpcore` | `AsyncConnectionPool` 流式连接独占行为、`max_keepalive_connections` 与 `keepalive_expiry` 调优 | [httpcore/_async/connection_pool.py](https://github.com/encode/httpcore/blob/master/httpcore/_async/connection_pool.py) |
| **标杆源码** | `openai/openai-python` | 工业级增量 `SSEDecoder`（兼容 `\r\n`、多行 `data:` 拼接、注释帧与 `[DONE]`） | [src/openai/_streaming.py](https://github.com/openai/openai-python/blob/main/src/openai/_streaming.py) |

## 5. 知识掌握清单
**L1 基础建立（传输层与线协议语法）**
- [ ] 讲清 TCP 无边界字节流、Nagle + Delayed ACK（`40 ms` 毛刺）为何要求开启 `TCP_NODELAY`，以及默认 2 小时 TCP Keep-Alive 为何救不了半开连接
- [ ] 讲清 HTTP/1.1 Keep-Alive 连接复用省去的握手 RTT，以及 `Transfer-Encoding: chunked` 的十六进制分块线格式
- [ ] 熟背 SSE 必选响应头（含 `X-Accel-Buffering: no` 与 `no-transform`）及 `id:` / `event:` / `data:` / `retry:` / `: comment` 帧定界与单空格剥离规则
- [ ] 熟记 JSON-RPC 2.0 四种消息帧、标准保留错误码（`-32700` ~ `-32603`），以及 Notification 严禁带 `id` 且严禁回包的强制约束

**L2 工程熟练（解析状态机、多路复用与止损链路）**
- [ ] 能手写免疫跨包 UTF-8 多字节拆分与跨包 `\r|\n` 切分的字节级增量 SSE 状态机解析器
- [ ] 能合理配置 `httpx.Timeout` 四件套（`connect`/`read`/`write`/`pool`）并令客户端 `keepalive_expiry` 严格小于上游超时以消除 `RemoteProtocolError`
- [ ] 掌握基于 `pending: dict[id, Future]` + 写锁 + EOF 全量唤醒的异步 JSON-RPC 2.0 乱序多路复用架构，并对比 NDJSON（MCP）与 `Content-Length`（LSP）定界取舍
- [ ] 理解 Starlette `StreamingResponse` 并发监听 ASGI `http.disconnect` 注入 `CancelledError` 的源码机理，能实现客户端断连 `< 100 ms` 取消后台 GPU 任务

**L3 生产专家（多跳排障、续传与协议架构选型）**
- [ ] 熟练使用 `curl -N -v`、`tcpdump`、`ss`、`strace` 与 `jq` 排查 Nginx 缓冲憋包、幽灵 GPU Decode 与 MCP `stdout` 污染三大生产事故
- [ ] 能基于 SSE `Last-Event-ID` 与事件缓冲设计零重复工具执行的弱网断点续传（Resumable Streaming）
- [ ] 能定量权衡 REST、SSE、WebSocket、JSON-RPC 与 gRPC（HTTP/2 多路复用、TCP 层 HOL、L4 vs L7 负载均衡粘性）并给出生产级架构选型

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 CPU 零依赖）**：先打开 [`./labs/exercise.py`](./labs/exercise.py) 补全增量 `SSEParser`、JSON-RPC 2.0 编解码与乱序响应路由，再运行 `python scripts/run-labs.py --node network-sse-rpc` 从 RED 跑成 GREEN；运行 `python scripts/run-labs.py --node network-sse-rpc --mode bugs` 可复现多行 SSE 切帧断裂与丢失 `id` 错乱配对故障；运行 `python scripts/run-labs.py --node network-sse-rpc --mode solution` 对照参考实现（详见 [`./labs/README.md`](./labs/README.md)）。

### TDD Kata 接口契约与边界条件（对照 `./labs/exercise.py`）

你的实现必须严格满足以下 6 个核心类与函数契约（`test_correctness.py` 将逐项注入对抗性边界用例）：

- **`SSEEvent`**：`@dataclass`（`event: str`, `data: str`, `event_id: str | None = None`）。
- **`SSEParser.feed(chunk: str) -> Iterator[SSEEvent]`**：
  1. 先将 `chunk` 拼入 `self._buf` 后再执行 `\r\n` → `\n` 归一化，完美处理跨包 `\r` | `\n` 切分。
  2. 按空行 `\n\n` 切出完整事件块；忽略空行与 `:` 开头注释行（如 `: keep-alive`）。
  3. 严格执行 WHATWG 单空格剥离规则（`data:  x` → `' x'`，严禁 `.lstrip()`）；同块多行 `data:` 以 `\n` 拼接；默认 `event='message'`；无 `data:` 行的块必须跳过。
- **`encode_jsonrpc_request(req_id, method, params=None) -> str`**：返回单行 NDJSON（末尾必带 `\n`），包含 `"jsonrpc": "2.0"`, `"id": req_id`, `"method": method`（及可选 `"params"`）。
- **`encode_jsonrpc_notification(method, params=None) -> str`**：返回单行 NDJSON（末尾必带 `\n`），**严禁包含 `"id"` 键**！
- **`decode_jsonrpc_message(raw_line: str) -> dict[str, Any]`**：畸形 JSON、非 `dict` 顶层对象、`jsonrpc != "2.0"`、或响应中同时包含 `"result"` 与 `"error"` 时必须抛出 `ValueError`。
- **`JsonRpcResponseRouter`（`register()` / `feed_line()` / `get_response()` / `pending_ids()`）**：
  1. `register(req_id)` 遇重复在途 ID 必须抛出 `ValueError`。
  2. `feed_line(raw_line)` 解码后精确路由：有 `"method"` 且无 `"id"` → 记入 `self.notifications` 并返回 `'notification'`；`"id"` 命中 `_pending` → 移入 `_resolved` 并返回 `'response'`；其余情况记入 `self.unknown_responses` 并返回 `'unknown_id'`（杜绝静默丢包）。
  3. `get_response(req_id)` 返回已关联响应字典，未就绪或不存在时抛出 `KeyError`。

### Lab 1：端到端 SSE 断连取消延迟实测
- **目标文件**：`./labs/sse_cancel_server.py` 与 `./labs/sse_cancel_client.py`
- **操作步骤**：
  1. 启动第 3 节的 `uvicorn labs.sse_cancel_server:app --port 8000`；确保服务端 `token_generator` 内部启动了独立的后台推理模拟协程 `worker_task`，并在 `finally` 中级联取消它并打印精确毫秒时间戳。
  2. 编写 `sse_cancel_client.py`，用 `httpx.AsyncClient(timeout=httpx.Timeout(connect=3.0, read=5.0, write=5.0, pool=2.0))` 发起 `client.stream("GET", "http://127.0.0.1:8000/stream")`，接入增量 SSE 解析逻辑，在收到第 5 个 Token 时立即 `break` 退出 `async with` 上下文并打印客户端断开时间戳。
  3. 对比客户端断连时间戳与服务端 `CancelledError` / `worker_task` 取消时间戳的差值。
- **预期观察**：客户端退出流后，服务端应在 `10–100 ms` 内触发取消并释放后台推理任务，绝不会继续生成第 6–50 个 Token。
- **常见踩坑**：如果在服务端生成循环里误用了 `time.sleep(0.08)`，服务端会迟钝甚至拖到下一轮才察觉断连；用 `curl` 测试时需加 `-N`（`--no-buffer`）关闭客户端缓冲。

### Lab 2：基于子进程 `stdio` 的 JSON-RPC 2.0 乱序帧解析器
- **目标文件**：`./labs/jsonrpc_stdio_server.py` 与 `./labs/jsonrpc_stdio_client.py`
- **操作步骤**：
  1. 将第 3 节的 TCP JSON-RPC 2.0 逻辑改造为基于 `asyncio.create_subprocess_exec` + `stdin`/`stdout` NDJSON 传输（与真实 MCP `stdio` Server 同构），并在 Server 启动最顶部实现 `os.dup(1)` + `os.dup2(2, 1)` 的 `stdout` 防污染金钟罩。
  2. 客户端并发发送：1 条 `notifications/initialized` 通知 + 5 条延迟倒序的 `tools/call` 请求 + 1 条故意拼错方法名的请求 + 1 条畸形 JSON 测试。
  3. 额外编写单元测试，把 3 条 JSON-RPC 响应随机切成 5 字节/7 字节碎片喂给解析器，验证粘包/半包重组 100% 正确。
- **预期观察**：5 条请求并行总耗时等于最慢单条耗时（而非 5 条之和），每条返回与调用方 `id` 严格一致；畸形 JSON 返回 `-32700`，未知方法返回 `-32601`；Server 里故意调用 `print("debug")` 不会破坏协议流（安全落进 `stderr`）。
- **常见踩坑**：未加 `-u` 启动子进程时，非 TTY 管道全缓冲会导致响应被憋在子进程内存里引发客户端超时。

### 进阶挑战（Stretch Challenges）

1. **支持 `Last-Event-ID` 断点续传的带环形缓冲 SSE 服务**：扩展 Lab 1，在客户端收到第 10 个 Token 后人为断开连接，随即携 `Last-Event-ID: 10` 重新连接，验证端到端拼出的完整文本与无断线流 **100% 逐字一致**（零丢失、零重复）。
2. **MCP `notifications/cancelled` 双向精准取消与对端崩溃测试**：为 Lab 2 服务端维护 `_in_flight: dict[int | str, asyncio.Task]` 映射表，支持收到客户端发来的 `notifications/cancelled` 后毫秒级取消对应单条工具执行且严禁回包；同时验证杀掉子进程时所有残留 `pending` Future 在 `< 10 ms` 内全部抛出 `ConnectionError`。
3. **HTTP/1.1 vs HTTP/2 并发 SSE 连接复用实测**：使用支持 HTTP/2 的 ASGI 服务器（如 `hypercorn`）配合 `httpx.AsyncClient(http2=True)`，同时拉起 50 路并发 SSE 流，借助 `ss -antp` 实测对比 HTTP/1.1（50 条 TCP 连接）与 HTTP/2（仅 **1 条 TCP 连接**）的连接开销与单流取消行为差异。

## 7. 过关自检题（含折叠参考要点）

1. **【L1 基础】为什么绝大多数 LLM 文本流式 API（OpenAI / Anthropic / vLLM）选择 SSE 而不是 WebSocket？哪些 Agent 场景反而必须用 WebSocket 或 WebRTC？**

<details>
<summary>参考思路与关键要点</summary>

- **文本 LLM 选 SSE 的核心原因**：对话生成天然是“客户端一次提交完整 Prompt → 服务端单向持续吐 Token”的非对称通信模式。SSE 完全复用标准 HTTP/1.1 或 HTTP/2，能无缝穿透企业防火墙、CDN、Nginx、API Gateway，天然享受标准 HTTP Header 鉴权、限流、无状态负载均衡与原生 `Last-Event-ID` 断点续传；服务端无需维护复杂的全双工帧状态与 `101 Switching Protocols` 协议升级粘性。
- **必须用 WebSocket / WebRTC 的场景**：实时全双工语音/视频多模态交互（如 Gemini Live API / Realtime Voice Agent），用户需要在模型说话中途随时插话打断（Barge-in），且客户端必须持续按 `20 ms` 切片上行二进制音频帧，单向 SSE 无法承载双向超低延迟媒体流。

</details>

2. **【L1 基础】如果 HTTP 客户端只配了 `connect_timeout=5s` 却没配 `read_timeout`（或设为 `None`），当上游推理引擎卡死在 Prefill 或半途断网丢包时，Agent 服务会发生什么？为什么不能依赖操作系统默认的 TCP Keep-Alive？**

<details>
<summary>参考思路与关键要点</summary>

- TCP 三次握手成功后 `connect_timeout` 即失效。若上游因 GPU 死锁、超长 Prefill 卡顿或中间 NAT 路由器静默清除会话表（形成无 FIN/RST 的 **Half-Open Socket**），客户端 `read()` 会无限期阻塞等待下一字节。
- **为什么 OS 默认 TCP Keep-Alive 救不了场**：Linux 默认 `tcp_keepalive_time = 7200 s`（整整 2 小时才发首个探测包），等内核发现断连时，高并发网关里的 `Semaphore` 并发槽和 `httpx` 连接池名额早已被僵尸协程全部霸占耗干，引发整机 `PoolTimeout` 雪崩。
- **正确做法**：精确配置 `httpx.Timeout(connect=5.0, read=45.0, write=10.0, pool=5.0)`，并配合服务端每 `15 s` 发送 SSE 注释心跳帧（`: keepalive\n\n`），清晰区分“正常长思考”与“真假死连接”。

</details>

3. **【L2 协议规范】JSON-RPC 2.0 中 `request` 与 `notification` 的协议区别是什么？MCP 协议里有哪些典型消息属于 `notification`？**

<details>
<summary>参考思路与关键要点</summary>

- **协议区别**：`request` 必须携带 `"id"` 字段（整数或字符串），表示调用方期望并等待一条同 `id` 的成功或错误响应；`notification` **必须省略 `"id"` 字段**，属于单向发后即忘的事件通知，JSON-RPC 2.0 规范强制要求接收方**严禁**对 notification 返回任何响应。
- **MCP 中的典型 Notification**：客户端握手完成后的 `notifications/initialized`、取消在途工具调用的 `notifications/cancelled`、服务端汇报长耗时工具进度的 `notifications/progress`，以及工具/资源列表动态变更时的 `notifications/tools/list_changed`。

</details>

4. **【L2 定量计算】某推理网关维护稳态并发 $L = 200$ 路 LLM 流式请求，平均单次完整生成 `800 tokens`（速度 `40 tok/s`，总耗时 `20 s`）。已知有 $18\%$ 的用户在第 `2 s`（仅生成 `80 tokens`）时就点击了“停止生成”。此外，网关跨云调用推理集群的 RTT 为 `40 ms`，而 `httpx` 客户端错误保留了默认 `max_keepalive_connections = 20`。请定量计算：① 若未实现断连取消传播，浪费了多少比例的集群 Decode 算力、平均白占多少条 KV-Cache 槽位？② 默认连接池配置会让多少比例的新请求被迫重做 TCP+TLS 握手，单次额外增加多少 TTFT？**

<details>
<summary>参考思路与关键要点</summary>

1. **① 幽灵 GPU Decode 算力与 KV 槽位浪费计算**：
   - 若正确止损，单请求平均实际需要生成的 Token 数为：$0.82 \times 800 + 0.18 \times 80 = 656 + 14.4 = \mathbf{670.4\text{ tokens}}$（有效算力基准）。
   - 若无断连取消传播，所有 100% 请求全部跑满 `800 tokens`，其中白烧的废 Token 为：$0.18 \times (800 - 80) = \mathbf{129.6\text{ tokens/req}}$。
   - **浪费算力占实际总消耗的比例**：$129.6 / 800 = \mathbf{16.2\%}$（相当于每采购 6 张 H100 就有整整 **1 张卡 24 小时全天在算废字**！）。
   - **平均白占的 KV-Cache 槽位数**：按时间占比估算，无用驻留占总在途时间的 $16.2\%$，即在 $L = 200$ 并发下平均常年有 $200 \times 16.2\% \approx \mathbf{32.4}$ 条珍贵的 KV-Cache 显存槽位被死请求钉死！
2. **② Keep-Alive 池过小导致的握手惩罚计算**：
   - 稳态并发 $L = 200$，但 `max_keepalive_connections = 20` 意味着最多只有 `20` 条空闲连接能留在池中被复用，其余 `180` 条连接（**高达 $90\%$ 的请求**）在完成响应后都会被 `httpcore` 主动丢弃关闭。
   - 当后续突发请求抵达时，这 $90\%$ 的请求必须重做 TCP 三次握手（$1\text{ RTT}$）+ TLS 1.3 握手（$1\text{ RTT}$）= $2 \times 40\text{ ms} = \mathbf{80\text{ ms}}$（若是 TLS 1.2 则达 $3\text{ RTT} = \mathbf{120\text{ ms}}$），直接白白抬高几乎所有用户的首字 TTFT！将 `max_keepalive_connections` 调至 `200` 且 `keepalive_expiry < upstream_timeout` 即可几乎归零此损耗。

</details>

5. **【L2 工程】为什么本地直连 FastAPI 时 SSE 流畅且断连秒停，但上线套了一层 Nginx 后却出现“几秒憋出一坨”且“前端关页后端不停止”两大怪象？为什么服务端不能仅靠下一次 `yield` 报 `BrokenPipeError` 来感知断连？**

<details>
<summary>参考思路与关键要点</summary>

- **憋包根因**：Nginx 默认开启 `proxy_buffering on`（攒满 `4–8 KB` 缓冲区才刷盘）且常默认开启 `gzip on`（压缩窗口强缓冲），单 Token 仅几十字节，要攒上百个 Token 才发一次。修复：服务端响应头必加 `X-Accel-Buffering: no` 与 `Cache-Control: no-cache, no-transform`，Nginx 配置 `proxy_buffering off; gzip off; proxy_http_version 1.1; tcp_nodelay on;`。
- **断连不停止根因**：若 Nginx 配置了 `proxy_ignore_client_abort on`，前端 TCP `FIN` 到达代理即被吞掉，不会向下游关闭连接；必须显式设为 `proxy_ignore_client_abort off`。
- **为什么不能靠 `BrokenPipeError`**：当模型正处于长达数秒的 Prefill 或深度思考期时，期间根本没有 `yield` 写操作，写报错完全无法触发；只有依靠 Starlette `StreamingResponse` 并发监听 ASGI `http.disconnect` 主动向生成器注入 `CancelledError`，才能在静默期也做到 `< 100 ms` 毫秒级止损。

</details>

6. **【L3 Bug 诊断】下面是一段“在开发者本机测试通过”的 SSE 解析与 MCP `stdio` 工具转发桥接代码，内藏 4 个致命生产级协议 Bug。请逐一揪出、说明违反的规范条文及高并发/线上症状，并给出修复方式：**

```python
async def bridge_sse_and_mcp(tcp_reader, mcp_writer, pending: dict[int, asyncio.Future]):
    buf = ""
    while raw := await tcp_reader.read(512):
        text = raw.decode("utf-8")                       # Bug 1?
        buf += text.replace("\r\n", "\n")                # Bug 2?
        while "\n\n" in buf:
            block, buf = buf.split("\n\n", 1)
            for line in block.split("\n"):
                if line.startswith("data:"):
                    val = line[5:].lstrip()              # Bug 3?
                    print(f"[DEBUG] got sse: {val}")     # Bug 4? (若在 MCP stdio Server 进程内运行)
                    mcp_writer.write((val + "\n").encode())
                    await mcp_writer.drain()
    # 循环结束（对端断开 EOF）后直接返回...                # 隐藏 Bonus Bug 5!
```

<details>
<summary>参考思路与关键要点</summary>

这段 13 行桥接代码埋了 **5 颗真实线上高频地雷**：

- **Bug 1（对任意 512 字节分片直接 `.decode("utf-8")`）**：TCP 分片极可能把 3 字节中文或 4 字节 Emoji UTF-8 序列切在 512 字节边界上，直接抛出 `UnicodeDecodeError` 崩溃！**修复**：使用 `codecs.getincrementaldecoder("utf-8")()` 跨分片增量解码。
- **Bug 2（先单包 `.replace("\r\n", "\n")` 再拼进 `buf`）**：若前一个 512B 分片末尾是 `"\r"`、下一个分片开头是 `"\n"`，单包替换会漏掉这个跨包 CRLF，导致后续空行检测失灵或残留 `\r`。**修复**：先拼接进 `buf`、暂留尾部孤立 `\r`，再统一做 `\r\n` → `\n` 归一化。
- **Bug 3（`line[5:].lstrip()` 违背 WHATWG SSE 单空格规范）**：规范规定仅剥离冒号后的**至多 1 个**空格。`.lstrip()` 会把大模型输出的合法代码缩进空格（如 Python 缩进 `data:     return x`）全部吃光！**修复**：`val = val[1:] if val.startswith(" ") else val`，并且同一个事件块的多行 `data:` 应以 `\n` 拼接后再派发。
- **Bug 4（在 MCP `stdio` Server 内调用 `print(...)`）**：`print` 默认写入 `fd 1` (`stdout`)，直接污染 JSON-RPC 2.0 NDJSON 协议流，导致对端报 `-32700 Parse error` 断链！**修复**：启动入口用 `os.dup(1)` + `os.dup2(2, 1)` 物理隔离，并把全部日志显式写入 `sys.stderr`。
- **Bonus Bug 5（循环读到 EOF 退出后未唤醒 `pending` Futures，且并发写 `mcp_writer` 未加锁）**：对端崩溃断开时 `pending` 中所有调用协程会僵死干等超时；并发调用写管道时缺乏 `asyncio.Lock` 还会造成字节交错帧撕裂。**修复**：在 `finally` 中遍历 `pending` 统一 `set_exception(ConnectionError(...))`，并对所有写操作加 `asyncio.Lock`。

</details>

7. **【L3 资深工程师三轮连环追问 / Staff-Level Follow-up Chain】**
   - **Turn 1**：你们公司的 Agent 平台采用 `Browser -> CDN/ALB -> Nginx -> FastAPI Gateway -> vLLM` 五跳架构。上线推理模型（Reasoning Model，深度思考阶段长达 75 秒不输出正文）后，线上爆出两个故障：① 大量请求在思考到第 60 秒时直接 `504` 断链；② 用户中途点 Stop 后，vLLM 显存和 GPU 算力依然居高不下。请沿着五跳链路逐跳排查并给出修复清单。
   - **Turn 2（追问）**：修完后，移动弱网用户反馈在地铁切换 4G/5G 时 SSE 连接闪断，重连后之前已经吐出的 600 个字和工具调用进度全部丢光；更可怕的是前端自动重试发了一遍 `POST /agent/run`，导致 Agent **重复执行了一次扣款/下单工具**！如何结合 SSE 协议与幂等架构设计 **零重复执行的断点续传（Resumable Streaming）**？
   - **Turn 3（终极追问）**：随着 QPS 涨大 10 倍，FastAPI 网关与后端 32 台 vLLM Pod 之间开始偶发 `httpx.RemoteProtocolError` 以及每隔 40 ms 的周期性 TPOT 毛刺；团队决定将网关到 vLLM 的内部链路升级为 **HTTP/2 或 gRPC**。请分析那两个故障的 TCP/HTTP 根因，并全面指出升级到 HTTP/2 / gRPC 后必须提前防备的 3 个新陷阱！

<details>
<summary>参考思路与三轮满分拆解</summary>

- **Turn 1（五跳全链路排查与修复）**：
  1. **60 秒 504 根因与修复**：CDN/ALB 空闲超时与 Nginx `proxy_read_timeout` 默认均为 `60 s`。思考阶段 75 秒无字节流动导致中间层判定上游假死强制掐线。**双管齐下**：① FastAPI/vLLM 侧在思考期每 `15 s` 注入 SSE 注释心跳帧 `: keepalive\n\n`（客户端解析器自动忽略，但每跳代理的读超时计时器被完美刷新！）；② 沿 CDN → ALB → Nginx 逐跳关闭响应缓冲（`X-Accel-Buffering: no`, `proxy_buffering off`, `gzip off`）并将空闲超时放宽至 `300 s`。
  2. **幽灵 GPU Decode 根因与修复**：逐跳核查 `FIN` 传递链——确保 ALB/Nginx 开启客户端断连透传（Nginx `proxy_ignore_client_abort off;`）；FastAPI 侧借助 Starlette `StreamingResponse` 监听 ASGI `http.disconnect` 并将上游 `httpx` 流放在生成器同一 `async with` 生命周期内；确认 vLLM `vllm:request_aborted_total` 与网关 `499` 计数基本 1:1 对齐。

- **Turn 2（零重复执行的 Resumable Streaming 架构）**：
  1. **解耦“提交任务（Write）”与“订阅流（Read）”**：
     - 客户端发起任务时携带全局唯一 **`Idempotency-Key`（如 UUID）** 调用 `POST /agent/runs`。网关先以该 Key 在 Redis/DB 中原子落库创建 `run_id`（重复 `POST` 直接返回已存在的 `run_id`，**绝对不会重新拉起 Agent 与扣款工具！**）。
  2. **独立后台执行 + Redis Stream 事件持久化**：
     - Agent 编排器在后台独立推进，每产生一个 Token Delta 或工具进度事件，分配单调递增事件 ID（如 Redis Stream Entry ID 或递增序号 `id: 1, 2, ...`）写入带有短期 TTL（如 10 分钟）的 **Redis Stream**，再向订阅端推送标准 SSE 帧 `id: <seq>\ndata: {...}\n\n`。
  3. **`Last-Event-ID` 无缝续传**：
     - 地铁切网断连后，前端自动带着 `Last-Event-ID: 148` 重连 `GET /agent/runs/{run_id}/events`；网关先从 Redis Stream 读取 `> 148` 的全部历史遗漏事件毫秒级补发，再无缝切入实时订阅（`XREAD BLOCK`），彻底实现零丢字、零重跑工具副作用！

- **Turn 3（TCP/HTTP 故障根因 + 升级 HTTP/2 / gRPC 的三大新陷阱）**：
  1. **两个旧故障的底层根因**：
     - **`httpx.RemoteProtocolError`**：经典 Keep-Alive 过期竞态——网关客户端 `keepalive_expiry` 大于或接近 vLLM/uvicorn 默认 `--timeout-keep-alive 5` 秒，导致服务端刚发 `FIN` 关闭空闲连接的同时客户端恰好复用它发新请求。修复：调大后端 `--timeout-keep-alive 65`，令客户端 `keepalive_expiry = 30.0`（留足安全边际）。
     - **`40 ms` 周期性 TPOT 毛刺**：某跳连接未开启 `TCP_NODELAY`，Nagle 算法在发送 `~100 B` 小 SSE Token 包时撞上了 Linux 内核 `40 ms` Delayed ACK！修复：全链路套接字显式启用 `TCP_NODELAY`。
  2. **升级内部链路至 HTTP/2 或 gRPC 必须提前防备的 3 个新陷阱**：
     - **陷阱 1（K8s L4 负载均衡连接粘性）**：HTTP/2 与 gRPC 将数百路流复用到极少数长连接上，直接打向 K8s `ClusterIP`（L4 连接级转发）会导致 100% 流量钉死在最初连上的 1–2 台 vLLM Pod 上，扩容完全无效！**解法**：引入 **L7 代理（Envoy/Service Mesh）** 做请求级均衡，或使用 **K8s Headless Service + 客户端多通道轮询** + 周期性 `MAX_CONNECTION_AGE` 平滑重连。
     - **陷阱 2（TCP 层队头阻塞 / HOL）**：把 200 路流塞进单一 TCP 连接，一旦机房微突发丢包 0.5%，内核重传会瞬间冻住全部 200 路流。**解法**：在客户端显式维护 **多条分片 HTTP/2 连接（Subchannel Pool，如每个后端维持 4–8 条连接，限制单连接最大并发流数为 32–64）**，在连接复用收益与 HOL 爆炸半径间取最优平衡。
     - **陷阱 3（HTTP/2 流控窗口与大 Prompt 饥饿）**：默认 `64 KB` 流控窗口在传输 100K-Token 超长上下文 Prompt 或多模态图片字节时极易频繁阻塞等待 `WINDOW_UPDATE`，拖垮吞吐。**解法**：显式调大 HTTP/2 初始流窗口与连接窗口（如 `4–16 MB`）并监控 `grpc` / `h2` 窗口耗尽指标，同时严格透传 `grpc-timeout` Deadline 实现全链路超时与 `RST_STREAM` 取消闭环。

</details>
