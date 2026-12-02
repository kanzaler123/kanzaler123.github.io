---
id: python-asyncio
title: Python 异步并发模型
titleEn: Python Async Concurrency
stage: 系统并发层
stageEn: Systems & Async
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [python-core-eng, testing-debugging]
status: todo
deliverable: 手写带 Semaphore 限并发、单任务超时重试与优雅取消的 100 并发异步调度器
---

# Python 异步并发模型

> **章节定位**：现代 Agent 运行时（Harness / Tool Gateway / Multi-Agent Orchestrator）本质是一个高并发 IO 编排引擎——同时维持几十路 LLM 流式连接、并行调用多个外部工具与 MCP Server、实时处理超时重试与用户打断。如果不从事件循环与协作式调度的底层吃透 `asyncio`，极易写出“假异步”、连接泄漏或取消失控的脆弱系统。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

想象你独自开一家奶茶店（**单线程事件循环**），同时来了 5 位顾客点单，每杯茶都要等机器煮茶 2 秒：

- **同步做法（傻等）**：接第 1 单 → 盯着煮茶机发呆 2 秒 → 出杯再接第 2 单。5 杯总共干耗 **10 秒**。
- **异步做法（`asyncio`）**：接第 1 单按下煮茶键（`await` 交出双手）→ 立刻去接第 2、3、4、5 单 → 哪台机器“叮”响了（系统就绪通知）就先给谁封口。5 杯几乎并行完成，只需 **2 秒**！
- **唯一禁忌**：如果你在柜台里突然蹲下来手工剥 10 分钟核桃（`time.sleep` 或纯同步死算），所有煮茶机“叮”响了也没人管，全店直接卡死。

把下面 15 行代码直接保存运行，亲眼看看“1 个人同时盯 5 台煮茶机”：

```python
import asyncio, time

async def make_tea(order_id: int) -> str:
    print(f"订单 {order_id}: 下锅煮茶（交出双手去接下一单）")
    await asyncio.sleep(0.3)  # 模拟等网络/煮茶，不堵住其他人
    return f"订单 {order_id} 出杯"

async def main():
    t0 = time.perf_counter()
    # 5 单并发起跑，总耗时约 0.3s 而不是 1.5s！
    done = await asyncio.gather(*(make_tea(i) for i in range(1, 6)))
    print(f"全部完成: {done} | 总耗时 {time.perf_counter() - t0:.2f}s")

asyncio.run(main())
```

**进入本节前记住这 3 个词**：
1. **`await`（先忙别的）**：遇到网络/磁盘慢等待时主动让出 CPU，等结果好了再接着跑。
2. **信号量（`Semaphore` / 灶台上限）**：同时最多只煮 $K$ 杯，防止一口气接 2000 单把厨房炸穿。
3. **取消传播（`CancelledError`）**：顾客退单时必须一路通知后厨停火，绝不能吞掉取消信号继续白做。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在 Agent 系统中，一次 LLM 请求的 TTFT（首字延迟）通常在 `300 ms ~ 1.5 s`，完整输出耗时 `2 ~ 15 s`，外部 API/数据库/MCP 工具调用耗时 `20 ~ 500 ms`；而 CPU 在本地组装 JSON、维护状态机只需 `50 ~ 500 µs`（相差 3 到 5 个数量级）。这意味着运行时 **99% 以上的时间都在等待网络/管道 IO**。

如果沿用同步多线程模型处理 500 路并发 Agent 会话，每个 OS 线程默认占用 `1 ~ 8 MB` 栈空间（仅栈内存就达数百 MB~数 GB），线程上下文切换耗时 `1 ~ 5 µs` 且受 CPython GIL 竞争拖累。而基于 `epoll`/`kqueue`/`IOCP` 的 `asyncio` 协程每个帧仅占 `1 ~ 3 KB`，切换耗时 `< 1 µs`，单线程即可轻松支撑上千路并发 IO。

但在工程中，不理解单线程协作式调度会立刻触发三大真实故障：

1. **假异步卡死全局（Event Loop Starvation）**：在 `async def` 里误用 `requests.get()`、`time.sleep()` 或对 20 MB JSON 做同步正则/分词，会导致**唯一主线程被阻塞**——同进程内其余 99 路 Agent 流式输出全部冻住、健康检查超时、心跳断开。
2. **无界并发引发级联雪崩**：直接 `asyncio.gather(*[call_llm(x) for x in items])` 一次拉起 2000 个协程，瞬间耗尽进程文件描述符（`EMFILE`）、打爆下游 LLM 429 限流，并在内存中堆积巨量未释放的上下文对象。
3. **取消失控与资源泄漏**：用裸 `except BaseException:` 吞掉 `asyncio.CancelledError`，或未用 `try/finally` 与结构化并发清理后台任务，导致用户点击“停止生成”后，后台仍在疯狂扣费调用 LLM 或残留孤儿进程。

```mermaid
flowchart LR
    subgraph Loop["Single-Thread Event Loop (Main Thread)"]
        RQ["Ready Queue (Runnable Tasks)"]
        SEL["OS I/O Multiplexer (epoll / kqueue / IOCP)"]
        EXEC["Current Running Coroutine"]
    end

    RQ -->|"Pop & step()"| EXEC
    EXEC -->|"await non-blocking I/O (yield control)"| SEL
    SEL -->|"Socket / Pipe Ready Event"| RQ
    EXEC -.->|"Mistake: time.sleep / requests (FREEZES ALL)"| BLOCK["Event Loop Stalled!"]
```

## 2. 核心原理深挖

### 2.1 Reactor 事件循环与 Coroutine / Future / Task 三角关系

`asyncio` 的核心是一个单线程 **Reactor 模式**，由三个协作对象驱动：

- **Coroutine（协程对象）**：调用 `async def` 函数并不会立刻执行函数体，而是返回一个挂起在堆上的帧对象，内部通过 Python 字节码 `SEND` / `YIELD_VALUE` 保存局部变量与指令指针（IP）。
- **Future（未来结果占位符）**：持有 `_state`（`PENDING` / `FINISHED` / `CANCELLED`）、`_result` / `_exception` 与 `_callbacks` 列表。当底层 `Selector` 收到内核 `epoll_wait` 就绪通知时，调用 `fut.set_result(data)`，进而把 `_callbacks` 全部排入事件循环的 `Ready Queue`。
- **Task（Future 的子类）**：把一个 Coroutine 包装成可调度单元。`Task.__step()` 调用 `coro.send(None)` 推进协程直到遇到下一个 `await future`，然后将 `self.__wakeup` 注册到该 `future` 的回调列表中并主动交出控制权。

从排队论的 **Little 定律（Little's Law）** 可以精确估算系统并发度需求：

$$
L = \lambda \cdot W
$$

其中 $\lambda$ 为到达速率（req/s），$W$ 为平均驻留延迟（s），$L$ 为系统内平均在途并发数（In-Flight Concurrency）。假设一个 Agent 网关需要承接 $\lambda = 50\text{ req/s}$，平均单次多步工具与 LLM 总耗时 $W = 4\text{ s}$，则稳态在途并发数为 $L = 200$。下表对比了三种 Python 并发模型在 $L = 200\text{–}2000$ 下的核心权衡：

| 维度 | `asyncio`（单线程协程） | `threading`（OS 线程） | `multiprocessing`（多进程） |
| :--- | :--- | :--- | :--- |
| 调度方式 | 用户态协作式（遇 `await` 主动让出） | 内核态抢占式（时间片强制切换） | 内核态抢占式（独立地址空间） |
| 单并发内存开销 | ~1–3 KB（Python 协程帧） | ~1–8 MB（OS 线程栈 + TCB） | ~30–100+ MB（独立解释器进程） |
| 切换延迟量级 | ~0.2–1 µs（纯用户态函数调用） | ~1–5 µs（内核态切换 + GIL 争抢） | ~5–20 µs（页表/TLB 刷新 + IPC） |
| CPython GIL 影响 | 单线程无锁竞争，但单任务 CPU 密集会卡死全局 | CPU 密集型互相争抢 GIL，IO 密集可释放 GIL | 彻底绕开 GIL，真多核并行 |
| 最佳适用场景 | 高并发 LLM/HTTP/SSE/MCP 编排 | 少量阻塞式 C 库/驱动调用（如 `to_thread`） | 分词、向量计算、沙箱隔离等 CPU 重活 |

### 2.2 阻塞识别、事件循环抖动（Loop Lag）与 Offload 边界

判断一段异步代码是否健康，最关键的线上指标是 **Event Loop Lag（事件循环延迟抖动）**：

$$
\Delta t_{\text{lag}} = t_{\text{actual}} - (t_{\text{scheduled}} + \delta)
$$

若设置一个周期 $\delta = 50\text{ ms}$ 的探针协程，理想情况下 $\Delta t_{\text{lag}} < 2\text{ ms}$；一旦持续 $> 50\text{ ms}$，说明主线程正在执行未让出控制权的同步代码，会导致 SSE 心跳超时、限流令牌失真。工程上遵循严格的 **Offload 分流原则**：

1. **阻塞 IO（无异步驱动的 SDK、本地大文件读写、SQLite）**：用 `await asyncio.to_thread(fn, *args)` 丢给默认 `ThreadPoolExecutor`。底层 C/syscall 在阻塞时会释放 GIL，主事件循环保持丝滑。
2. **纯 Python 重 CPU（超大 JSON 校验、复杂 AST 解析、密集计算）**：丢给线程池依然会被 GIL 卡住主循环！必须使用 `await loop.run_in_executor(ProcessPoolExecutor(), fn, *args)` 卸载到独立进程。

### 2.3 结构化并发、取消传播与背压控制（Backpressure）

从 Python 3.8 起，`asyncio.CancelledError` 的基类从 `Exception` 改为 `BaseException`。这是极易踩坑的设计边界：

- `except Exception:` **不会**捕获 `CancelledError`，因此取消信号能自动向上传播，这是推荐写法。
- 若为了做清理而写了 `try ... except asyncio.CancelledError:`，执行完释放逻辑后**必须重新 `raise`**，否则任务会“假装取消失败”继续运行，破坏上游超时与 `TaskGroup` 语义。

Python 3.11 引入的 **结构化并发（Structured Concurrency）** 原语 `asyncio.TaskGroup` 彻底消除了“发后不管（fire-and-forget）”的孤儿任务：所有在 `async with asyncio.TaskGroup() as tg:` 中创建的 Task 都严格绑定在该作用域生命周期内；任一子任务抛出未捕获异常时，其余兄弟任务会自动收到取消信号，并在全部清理完毕后以 `ExceptionGroup` 统一抛出。

为了防止高并发雪崩，生产级 Agent 编排器必须同时配置 **三道背压防线**：

1. **并发闸门**：`asyncio.Semaphore(k)` 限制同时处于飞行状态的下游请求数，控制瞬时并发与 429 率。
2. **有界队列**：`asyncio.Queue(maxsize=N)` 替代无界列表，当消费者跟不上时自动反压阻塞生产者，锁死内存上界。
3. **连接池复用**：全局共享一个 `httpx.AsyncClient(limits=httpx.Limits(max_connections=100, max_keepalive_connections=20))`，复用 TCP + TLS 握手（每次省下 `50 ~ 150 ms`），切忌在每次请求里新建 `AsyncClient`。

### 2.4 异步子进程与 stdio 管道防死锁

MCP（Model Context Protocol）的本地传输层核心就是基于 `stdio` 的子进程通信。使用 `asyncio.create_subprocess_exec(*cmd, stdin=PIPE, stdout=PIPE, stderr=PIPE)`（绝不对不可信参数用 `shell=True`）可将子进程管道纳入事件循环。但有一个经典的 OS 级陷阱：**Linux 管道缓冲区默认仅 `64 KB`**。如果子进程往 `stderr` 狂打超过 64 KB 日志而父进程只 `await proc.wait()` 却不并发读取 `stderr`，子进程会在 `write(2)` 上永久阻塞，双方形成死锁。因此必须用并发任务持续消费 `stdout` 和 `stderr`，并在取消时按 `terminate()`（`SIGTERM`）→ 宽限等待 → `kill()`（`SIGKILL`）顺序清理。

## 3. 工程实战与最小可运行代码

下面这份完全自包含的 Python 3.11+ 脚本包含两部分对比验证：（1）量化演示 `time.sleep` 卡死事件循环 vs `asyncio.to_thread` 的 Loop Lag 差异；（2）实现带 `Semaphore` 限并发、单次 `asyncio.timeout`、指数退避+抖动重试、以及 `TaskGroup` 优雅取消的生产级调度器。保存为 `async_scheduler_demo.py` 直接 `python async_scheduler_demo.py` 运行即可。

```python
import asyncio
import random
import time
from dataclasses import dataclass


# === Part 1: 事件循环阻塞 vs Offload 对比 ===
async def measure_loop_lag(duration: float, label: str, blocker_coro) -> float:
    max_lag_ms = 0.0
    stop = asyncio.Event()

    async def probe():
        nonlocal max_lag_ms
        interval = 0.02
        while not stop.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            lag_ms = (time.perf_counter() - t0 - interval) * 1000
            max_lag_ms = max(max_lag_ms, lag_ms)

    probe_task = asyncio.create_task(probe())
    await asyncio.sleep(0.03)  # 让探针先进入定时循环，再触发阻塞
    await blocker_coro
    await asyncio.sleep(duration)
    stop.set()
    await probe_task
    print(f"[LoopLag] {label:<28} | max_lag = {max_lag_ms:6.2f} ms")
    return max_lag_ms


# === Part 2: 生产级有界并发 + 超时重试 + 结构化取消调度器 ===
@dataclass
class JobResult:
    job_id: int
    ok: bool
    attempts: int
    latency_ms: float
    error: str | None = None


async def flaky_tool_call(job_id: int) -> str:
    """模拟真实下游 LLM/工具：随机耗时、随机瞬态故障、偶尔挂死。"""
    roll = random.random()
    if roll < 0.12:
        await asyncio.sleep(2.5)  # 模拟上游挂死，将触发单次超时
    elif roll < 0.30:
        await asyncio.sleep(random.uniform(0.02, 0.08))
        raise ConnectionError("upstream 503 transient failure")
    await asyncio.sleep(random.uniform(0.03, 0.18))
    return f"ok-{job_id}"


async def run_with_retry(
    job_id: int,
    sem: asyncio.Semaphore,
    per_try_timeout: float = 0.35,
    max_attempts: int = 3,
) -> JobResult:
    t_start = time.perf_counter()
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            # 关键：在 Semaphore 内部施加超时，防止重试退避期间占着并发槽位！
            async with sem:
                async with asyncio.timeout(per_try_timeout):
                    await flaky_tool_call(job_id)
            return JobResult(job_id, True, attempt, (time.perf_counter() - t_start) * 1000)
        except asyncio.CancelledError:
            # 绝不吞掉取消信号：执行必要资源释放后立即向上传播
            raise
        except (TimeoutError, ConnectionError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                backoff = (0.05 * (2 ** (attempt - 1))) + random.uniform(0, 0.03)
                await asyncio.sleep(backoff)
    return JobResult(job_id, False, max_attempts, (time.perf_counter() - t_start) * 1000, last_err)


async def main():
    random.seed(42)

    async def bad_sync_block():
        time.sleep(0.18)  # 灾难：卡死整个单线程事件循环 180ms

    async def good_offload():
        await asyncio.to_thread(time.sleep, 0.18)  # 卸载到线程池释放主循环

    await measure_loop_lag(0.05, "BAD: time.sleep(0.18)", bad_sync_block())
    await measure_loop_lag(0.05, "GOOD: asyncio.to_thread", good_offload())

    # 调度 100 个并发任务，限制最大飞行数 = 10
    sem = asyncio.Semaphore(10)
    t0 = time.perf_counter()
    tasks: list[asyncio.Task[JobResult]] = []
    async with asyncio.TaskGroup() as tg:
        for i in range(100):
            tasks.append(tg.create_task(run_with_retry(i, sem)))

    results = [t.result() for t in tasks]
    ok_cnt = sum(r.ok for r in results)
    elapsed = time.perf_counter() - t0
    avg_attempts = sum(r.attempts for r in results) / len(results)
    print(f"[Scheduler] 100 jobs done in {elapsed:.2f}s | ok={ok_cnt}/100 | avg_attempts={avg_attempts:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
```

> **代码里的隐藏工程细节**：注意 `backoff = ...; await asyncio.sleep(backoff)` 写在 `async with sem:` **外面**！如果把退避等待写在信号量内部，失败任务在空等退避时会白白占着珍贵的并发槽位，导致整体吞吐量雪崩。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

把 *Fluent Python*（第 21 章）、Nathaniel J. Smith 的结构化并发奠基长文（*Notes on structured concurrency*），以及 CPython `asyncio`、`anyio`、`mcp-python-sdk`、`temporalio/sdk-python`、`vLLM/SGLang` 放在同一把标尺下看，它们都在围绕同一个核心物理约束做工程分层：**单线程协作式事件循环的“非阻塞契约”与“有界生命周期”**。

我们可以用三层统一心智模型贯通所有异步框架与运行时：

1. **调度引擎层（Reactor Tick 模型）**：无论是 CPython `BaseEventLoop._run_once()` 还是 `uvloop`（libuv），本质都是一个紧循环——先从最小堆 `_scheduled` 弹出到期定时器压入 `_ready`，再由操作系统多路复用器（`epoll`/`kqueue`/`IOCP`）等待就绪 I/O，最后逐个执行 `_ready` 中的 `Handle` 回调推进协程帧。**任意一个回调占用主线程超过 $\Delta t_{\text{budget}}$（线上通常盯住 $10\text{–}50\text{ ms}$），整条事件循环就会出现全员抖动（Event Loop Lag）**。
2. **生命周期与取消层（结构化并发 / Structured Concurrency）**：传统 `asyncio.create_task()` 如同并发世界的 `GOTO` 语句——父协程退出或异常时，子任务仍漂浮在后台成为“孤儿任务”，导致 socket、子进程管道或 LLM Token 计费泄漏。Nathaniel J. Smith 提出的 **Nursery 模型**（落地为 `anyio.create_task_group()` 与 Python 3.11 `asyncio.TaskGroup`）强制实施“因果边界”：**并发任务树必须严格嵌套在词法作用域内；作用域退出前，所有子任务必已完成或被级联取消并清理完毕**。
3. **进程边界层（GIL 与调度解耦法则）**：当系统同时包含高并发网络 I/O（HTTP/SSE/JSON-RPC）与重 CPU/确定性计算/GPU 调度时，单进程 `asyncio` 必然撞上 CPython GIL 墙。不同顶级基础设施给出的解法高度统一，却各有边界：

| 生产运行时 | 异步层核心职责 | 最致命的阻塞/破坏点 | 架构级隔离解法 |
| :--- | :--- | :--- | :--- |
| **`modelcontextprotocol/python-sdk`** | 并发驱动 `stdio` 管道读写、Streamable HTTP/SSE 帧复用与工具请求超时取消 | 子进程 `stderr` 写满 64 KB 管道卡死、孤儿 Server 泄漏、取消信号未向下传播 | `anyio.TaskGroup` + `MemoryObjectStream` 零拷贝队列 + `CancelScope` 级联清理 |
| **`temporalio/sdk-python`** | 基于事件溯源（Event History）重放长周期 Durable Workflow | 在 Workflow 中调 `time.sleep`/`requests` 冻住确定性事件循环或破坏重放一致性 | 自定义确定性 `AbstractEventLoop` + 沙箱拦截（2 s 死锁检测）+ 阻塞逻辑卸载至 Activity Worker |
| **`vllm` / `sglang` 前端网关** | 承接百路并发 OpenAI HTTP/SSE 连接、Pydantic 校验、分词与反分词 | 前端 JSON/Tokenize 争抢 GIL，拖慢 GPU 调度器每 `10–30 ms` 一次的 Decode Step | FastAPI/uvicorn 与 GPU `EngineCore`/`Scheduler` **彻底跨进程拆分**，中间以 `zmq.asyncio` IPC 异步解耦 |
| **`httpx` / `httpcore`** | 复用高并发上游 LLM/Tool TCP+TLS 长连接池 | 每次请求新建 Client 或流未读完未关闭导致连接池耗尽（`PoolTimeout`） | 全局共享 `AsyncConnectionPool` + 有界 FIFO 排队队列 + `keepalive_expiry` 回收 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. CPython `asyncio` 与 `anyio`：从单步推进到可组合取消域
- **CPython 核心路径**：`Lib/asyncio/base_events.py`（`_run_once`）、`Lib/asyncio/tasks.py`（`Task.__step` / `Task.__wakeup`）、`Lib/asyncio/taskgroups.py`（`TaskGroup`）。
  - `Task.__step(exc)` 是整套机制的心脏：若无外部异常则执行 `coro.send(None)`，若收到取消则 `coro.throw(CancelledError)`；当协程 `await` 一个未就绪的 `Future` 时，`__step` 将 `self.__wakeup` 挂进该 `Future._callbacks` 后直接返回，控制权立刻交回 `_run_once()`。
  - **弱引用陷阱**：`loop.create_task(coro)` 仅在事件循环内部持有任务集合的弱引用（`WeakSet`），如果不把返回的 `Task` 对象存进强引用集合或托管给 `TaskGroup`，任务可能在执行中途被 GC 销毁并抛出 `Task was destroyed but it is pending!`。
- **`agronholm/anyio` 核心路径**：`src/anyio/_backends/_asyncio.py`（`CancelScope`、`TaskGroup`）、`src/anyio/streams/memory.py`（`MemoryObjectSendStream` / `MemoryObjectReceiveStream`）。
  - 相比标准库 `asyncio.Task.cancel()` 需要手动管理计数与嵌套超时，`anyio` 引入**层级化 `CancelScope`**：每个 `CancelScope(deadline=..., shield=...)` 维护自己的取消标记并挂接在父级作用域下。当外层超时或父作用域取消时，所有未加 `shield=True` 的内层协程都会在同一边界被统一取消，且退出 `with CancelScope` 时自动吞掉该层自己发起的 `CancelledError`（绝不误伤外层任务），同时保留跨 `asyncio`/`trio` 后端的可移植性。

#### 2. `modelcontextprotocol/python-sdk`：AnyIO 结构化并发在协议栈中的教科书用法
- **关键模块路径**：
  - `src/mcp/client/stdio/__init__.py`（`stdio_client` 上下文管理器）
  - `src/mcp/shared/session.py`（`BaseSession`、`send_request`、`_receive_loop`）
- **核心数据流与工程取舍**：
  1. **Memory Object Streams 解耦传输与协议**：`stdio_client` 创建两对 `anyio.create_memory_object_stream(0)`（`read_stream` 与 `write_stream`）。缓冲区设为 `0` 意味着**天然零内存堆积的背压交接（Rendezvous）**——如果上层消费不过来，底层 `stdout_reader` 会自动暂停 `readline()`，防止恶意/高频 MCP Server 瞬间打爆客户端内存。
  2. **TaskGroup 绑定子进程与双工协程生命周期**：在 `async with anyio.create_task_group() as tg:` 内并发拉起 `stdout_reader` 与 `stdin_writer`，把 `(read_stream, write_stream)` 通过 `yield` 暴露给上层 `ClientSession`。一旦用户取消或发生异常退出 `async with`，`stdio_client` 的 `finally` 会按确定性顺序关闭子进程 `stdin` → 短暂等待优雅退出 → 升级 `terminate()` / `kill()`，同时 `TaskGroup` 保证读写协程全部回收，杜绝孤儿 MCP Server 进程与悬挂管道。
  3. **按请求粒度的取消域映射**：在 `BaseSession` 中，每个在途请求都在 `_in_flight: dict[RequestId, RequestResponder]` 注册独立的 `CancelScope`；当收到对端发来的 `notifications/cancelled` 通知时，服务端直接调用对应请求的 `cancel_scope.cancel()` 精准终止单条工具执行，而不影响同一连接上的其余并发请求。

#### 3. `temporalio/sdk-python`：确定性事件循环沙箱与死锁熔断
- **关键模块路径**：
  - `temporalio/worker/_workflow_instance.py`（`_WorkflowInstanceImpl`）
  - `temporalio/worker/workflow_sandbox/_runner.py` 与 `restrictions.py`
  - `temporalio/worker/_activity.py`（`_ActivityWorker`）
- **核心机制与启示**：
  - Temporal 为了实现“进程崩溃重启后通过回放 Event History 100% 还原挂起前的 Python 协程状态”，在 `_WorkflowInstanceImpl` 中**自己实现了一个不依赖 OS `epoll` 的确定性 `asyncio.AbstractEventLoop`**！它由底层 Rust Core SDK 逐批喂入 `WorkflowActivation` 事件来驱动协程步进，时间 `workflow.now()` 和定时器完全由历史事件推进。
  - **为什么阻塞调用会瞬间杀死 Worker**：如果开发者在 Workflow 协程里误调用同步 `time.sleep(5)` 或阻塞 HTTP 请求，不仅无法被确定性重放，还会把整个 Rust↔Python 激活循环卡死。因此 Python SDK 内置了**两道铁闸**：(1) 导入期沙箱代理拦截非确定性标准库调用；(2) 默认 `2 s` 死锁检测定时器——单次事件循环 Activation 超过 2 秒未让出 `await`，立刻中断并抛出 `ApplicationError/Deadlock`。所有真实网络、磁盘与 LLM 调用必须封装为 **Activity**，由 `_ActivityWorker` 在独立常规 `asyncio` 循环或 `ThreadPoolExecutor` 中执行。

#### 4. `vllm-project/vllm` 与 `sgl-project/sglang`：用 ZMQ IPC 为异步 API 网关与 GPU 调度器“拆墙”
- **关键模块路径**：
  - `vllm`：`vllm/entrypoints/openai/api_server.py`（FastAPI/uvicorn 前端）→ `vllm/v1/engine/async_llm.py`（`AsyncLLM`）→ `vllm/v1/engine/core_client.py`（`AsyncMPClient`）⇄ ZMQ IPC ⇄ `vllm/v1/engine/core.py`（`EngineCore` 独立调度进程）
  - `sglang`：`python/sglang/srt/entrypoints/http_server.py` → `python/sglang/srt/managers/tokenizer_manager.py`（`TokenizerManager` 内置 `asyncio` + `zmq.asyncio` 读写协程）⇄ ZMQ IPC ⇄ `python/sglang/srt/managers/scheduler.py`（独立 `Scheduler` 进程）→ `detokenizer_manager.py`
- **核心工程取舍**：
  - 早期单进程推理服务把 FastAPI 事件循环和 GPU Step 调度塞在同一个 Python 解释器里。一旦并发超过 100 路，FastAPI 解析长 Prompt JSON、执行 Tokenizer 与 Pydantic 校验以及 SSE 帧拼接会持续抢占 CPython GIL 并产生 `5–30 ms` 的主循环抖动——而单次 Decode Step 在 GPU 上可能只需要 `12 ms`，结果 GPU 反复空等 Python 调度！
  - vLLM V1 与 SGLang 不约而同地采用 **多进程异步流水线（Multi-Process Async Pipeline）**：API 前端进程专职用 `asyncio` + `uvicorn` 处理高并发 HTTP/SSE 连接与分词，通过非阻塞 **ZeroMQ IPC（Unix Domain Socket）** 向独立 OS 进程中的 GPU `EngineCore`/`Scheduler` 推送极轻量的 token ID 请求，再由后台 `output_handler` 协程异步接收增量 token ID 推回对应请求的 `asyncio.Queue` / `Future`。至此，前端 GIL 波动与底层 GPU 连续批处理彻底物理隔离。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点作为全路线图 `stageOrder: 1` 的第一块地基，不对应单一学术论文，但直接锚定 Python 异步生态的核心工程规范与下游四条演进主线：

- **必须内化的三项规范基线**：
  1. **PEP 492 / PEP 654（`ExceptionGroup` 与 `except*`）**：使用 `asyncio.TaskGroup` 时，子任务抛出的异常会被包装为 `ExceptionGroup`，排查和分类容错必须配合 `except*` 语法，而非传统 `except`。
  2. **事件循环健康度 SLO**：生产 Agent 网关与推理前端应持续暴露 `event_loop_lag_seconds`（P95/P99）指标；经验红线为 **P99 Loop Lag $< 20\text{ ms}$**，超过 `50 ms` 即表明存在同步 CPU/IO 污染或过度无界并发。
  3. **连接池与背压黄金参数**：基于 Little 定律 $L = \lambda W$ 设定 `asyncio.Semaphore(k)` 与 `httpx.Limits(max_connections, max_keepalive_connections)`，严禁在信号量临界区内执行指数退避 `asyncio.sleep`。
- **跨阶段精准衔接**：
  - **紧接下一跳（同阶段协议层）**：进入 [network-sse-rpc](/notes/00-foundations/network-sse-rpc/)，把本节的 `TaskGroup`、取消传播与 `httpx` 连接池直接落到 HTTP/1.1 Chunked、SSE 断连即时取消与 JSON-RPC 2.0 乱序多路复用上。
  - **直通阶段 1（Agent 闭环）**：在 [agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/) 中，本节的超时控制、取消传播与子进程管道防死锁直接决定 ReAct 状态机能否在用户打断或工具挂死时毫秒级干净退出。
  - **直通阶段 2（多 Agent 与持久化编排）**：在 [multi-agent-orch](/notes/02-agent-infra-advanced/multi-agent-orch/) 中，Supervisor-Worker 的扇出/扇入并发调度、全局配额 `Semaphore` 与单分支容错完全建立在结构化并发原语之上，而 Temporal 确定性事件循环则直接通向持久化执行与断点续跑。
  - **直通阶段 3（推理引擎调度）**：在 [continuous-batching](/notes/03-ai-infra-basics/continuous-batching/) 中，你将亲眼看到 vLLM/SGLang 为何把异步请求队列与 GPU 迭代级调度器跨进程解耦，从而在不卡顿事件循环的前提下榨干显卡吞吐。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **开源书 / 长文** | *Fluent Python*（2nd Ed）Ch. 21 & Nathaniel J. Smith *Structured Concurrency* | 协程帧模型、Nursery 结构化并发因果边界与消灭孤儿任务的第一性原理 | [Notes on structured concurrency](https://vorpus.org/blog/notes-on-structured-concurrency-or-go-statement-considered-harmful/) |
| **官方规范** | Python 3 `asyncio` Docs（Tasks / TaskGroup / Subprocesses） | `CancelledError` 继承自 `BaseException`、弱引用陷阱与异步子进程规范 | [asyncio-task.html](https://docs.python.org/3/library/asyncio-task.html) / [asyncio-subprocess.html](https://docs.python.org/3/library/asyncio-subprocess.html) |
| **标杆源码** | `python/cpython` (`Lib/asyncio`) | `_run_once()` Reactor 主循环、`Task.__step` / `__wakeup` 回调驱动机制 | [Lib/asyncio/tasks.py](https://github.com/python/cpython/blob/main/Lib/asyncio/tasks.py) / [base_events.py](https://github.com/python/cpython/blob/main/Lib/asyncio/base_events.py) |
| **标杆源码** | `agronholm/anyio` | 层级化 `CancelScope`、跨后端 `TaskGroup` 与零缓冲 `MemoryObjectStream` | [src/anyio/_backends/_asyncio.py](https://github.com/agronholm/anyio/blob/master/src/anyio/_backends/_asyncio.py) |
| **标杆源码** | `modelcontextprotocol/python-sdk` | `stdio_client` 双工任务组、背压内存流与 `notifications/cancelled` 精准取消 | [src/mcp/client/stdio/__init__.py](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/stdio/__init__.py) / [session.py](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/shared/session.py) |
| **标杆源码** | `temporalio/sdk-python` | 确定性 `AbstractEventLoop` 重放模型、2 s 死锁检测与 Workflow/Activity 阻塞隔离 | [temporalio/worker/_workflow_instance.py](https://github.com/temporalio/sdk-python/blob/main/temporalio/worker/_workflow_instance.py) |
| **标杆源码** | `vllm-project/vllm` & `sgl-project/sglang` | FastAPI 异步前端与 GPU 调度器经 ZMQ IPC 跨进程解耦，彻底规避 GIL 拖慢 Decode | [vllm/v1/engine/async_llm.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/async_llm.py) / [sglang tokenizer_manager.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/tokenizer_manager.py) |
| **标杆源码** | `encode/httpx` & `encode/httpcore` | `AsyncConnectionPool` 连接复用、Keep-Alive 回收与 `PoolTimeout` 背压排队 | [httpcore/_async/connection_pool.py](https://github.com/encode/httpcore/blob/master/httpcore/_async/connection_pool.py) |

## 5. 知识掌握清单
- [ ] 能画出 `Event Loop`、`Selector`、`Ready Queue`、`Future` 与 `Task.__step()` 的完整调度闭环
- [ ] 能用 Little 定律估算高并发 Agent 服务的在途并发数，并量化对比协程、线程与进程开销
- [ ] 能编写 Event Loop Lag 监控探针，快速区分并定位同步阻塞 IO 与 CPU 密集型阻塞
- [ ] 掌握 `asyncio.to_thread` 与 `ProcessPoolExecutor` 的分流边界及 CPython GIL 影响
- [ ] 熟练使用 `asyncio.TaskGroup` 与 `asyncio.timeout`，且绝不误吞 `asyncio.CancelledError`
- [ ] 掌握 `Semaphore`（并发上限）、有界 `Queue`（背压）与退避等待在信号量外执行的工程细节
- [ ] 掌握 `httpx.AsyncClient` 连接池生命周期管理，避免高频短连接带来的 TCP/TLS 抖动
- [ ] 能用 `asyncio.create_subprocess_exec` 双向流式读写子进程 `stdin`/`stdout`，并防止 64 KB 管道死锁

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 CPU 零依赖）**：先打开 [`./labs/exercise.py`](./labs/exercise.py) 补全 `# TODO(Kata)` 骨架，再运行 `python scripts/run-labs.py --node python-asyncio` 从 RED 跑成 GREEN；卡壳时可查看 [`./labs/README.md`](./labs/README.md) 的三阶渐进提示、用 `--mode bugs` 亲眼复现信号量内退避与吞掉取消信号故障，或用 `--mode solution` 校验参考实现。

### Lab 1：带压测统计与 `Ctrl+C` 优雅取消的 100 并发异步调度器
- **目标文件**：`./labs/async_scheduler.py`
- **操作步骤**：
  1. 基于第 3 节骨架扩展：接收命令行参数 `--jobs 100 --concurrency 10 --timeout 0.4`，实时打印当前在途任务数（`in_flight`）、已完成数、重试次数与 P50/P95 延迟。
  2. 注册 `SIGINT` 捕获（或在 `asyncio.run()` 外捕获 `KeyboardInterrupt`），在运行到第 1 秒时主动按 `Ctrl+C`，确保所有在途任务进入 `finally` 打印清理日志，且进程退出时**零** `Task was destroyed but it is pending!` 警告。
  3. 增加一个 `--mode broken` 开关，把 `asyncio.sleep` 换成 `time.sleep` 或去掉 `Semaphore`（并发 1000），对比总耗时与最大 Loop Lag。
- **预期观察**：`concurrency=10` 时最大 `in_flight` 严格 $\le 10$，100 个任务在 `~1.5–2.5 s` 内完成；`Ctrl+C` 后 `< 50 ms` 退出且无孤儿警告；`broken` 模式下 Loop Lag 飙升至 `> 150 ms`。
- **常见踩坑**：仅用 `asyncio.create_task()` 却不保存强引用会导致任务被 GC 提前销毁；把 `await asyncio.sleep(backoff)` 写进 `async with sem:` 会导致吞吐量腰斩。

### Lab 2：异步子进程 `stdio` 双向 JSON-Lines 通信（MCP 底层预演）
- **目标文件**：`./labs/stdio_worker.py`（子进程）与 `./labs/stdio_client.py`（父进程）
- **操作步骤**：
  1. 编写 `stdio_worker.py`：循环从 `sys.stdin` 逐行读取 JSON（`{"id": 1, "text": "hello"}`），休眠随机时间后向 `sys.stdout` 写回 JSON 响应并**显式 `flush=True`**；同时往 `sys.stderr` 输出诊断日志。
  2. 编写 `stdio_client.py`：用 `asyncio.create_subprocess_exec(sys.executable, "-u", "stdio_worker.py", ...)` 启动子进程，开启独立后台协程持续排空 `stderr` 和读取 `stdout`，并发写入 20 条请求并收集全部响应，最后关闭 `stdin` 并优雅 `wait()`（超时升级 `kill()`）。
- **预期观察**：父进程流畅收齐 20 条响应；若故意去掉 `flush=True` 或停止读取 `stderr` 并让子进程狂写 100 KB 日志，能清晰复现经典 stdio 缓冲卡死与 64 KB 管道死锁。
- **常见踩坑**：忘记给子进程 `stdout` 刷盘（非 TTY 环境下 Python 默认开启全缓冲而非行缓冲，可用 `-u` 或 `flush=True` 解决）；Windows 下换行符 `\r\n` 需 `.strip()` 清洗。

## 7. 过关自检题（含折叠参考要点）

1. **在 `async def` 中误用 `time.sleep(3)` 与 `await asyncio.sleep(3)`，对同进程内其他 99 个协程的具体影响机制有什么本质区别？**

<details>
<summary>参考思路与关键要点</summary>

- `time.sleep(3)` 直接调用操作系统阻塞睡眠系统调用（如 Linux `clock_nanosleep`），**不会产生 `yield` 让出事件循环控制权**。由于 `asyncio` 是单线程驱动，这 3 秒内事件循环无法进入下一轮 `_run_once()`，既无法 `epoll_wait` 读取就绪的 socket 数据，也无法调度其他 99 个就绪协程，导致全进程完全冻结、Event Loop Lag 飙升至 3000 ms。
- `await asyncio.sleep(3)` 仅在事件循环的最小堆定时器队列（`_scheduled`）中注册一个 `3 s` 后的 `TimerHandle` 回调并立即交出控制权；主循环立刻去执行其他 99 个协程，3 秒到期后再把该协程的唤醒回调放入 `_ready` 队列。

</details>

2. **为什么用 `except Exception:` 和 `except BaseException:` 捕获异常时，对 `asyncio.CancelledError` 的行为完全不同？工程中清理异步资源时应遵循什么铁律？**

<details>
<summary>参考思路与关键要点</summary>

- Python 3.8+ 将 `asyncio.CancelledError` 的继承层级改为 `BaseException -> CancelledError`（与 `KeyboardInterrupt`、`SystemExit` 平级，不再继承 `Exception`）。
- 业务重试逻辑通常写 `except Exception:`，这样既能捕获超时/网络错误，又**不会误吞**上游主动发起的取消信号；而如果写了裸 `except:` 或 `except BaseException:` 且未 `raise`，会直接吃掉取消异常，造成任务拒不退出、超时失效、`TaskGroup` 挂死。
- **工程铁律**：资源释放放在 `finally` 或 `async with` 上下文管理器中；若必须在 `except asyncio.CancelledError:` 中执行异步回滚，清理完成后**必须重新 `raise`**。

</details>

3. **如果不加限制地为每条请求创建 `Task` 且使用无界队列，高并发 Agent 服务会发生怎样的级联雪崩？该如何设计三道防线？**

<details>
<summary>参考思路与关键要点</summary>

- **雪崩链条**：下游 LLM 偶发延迟抖动（$W$ 变大）→ 根据 Little 定律 $L=\lambda W$ 在途协程数暴涨 → 无界并发同时打开数千条 socket 触发 `EMFILE` 或打爆上游 429 限流 → 大量重试进一步放大流量（重试风暴）→ 队列无限堆积对话历史/中间张量引发 OOM 崩溃。
- **三道防线**：(1) `asyncio.Semaphore(k)` 限流在途并发数（退避等待放信号量外）；(2) 有界 `asyncio.Queue(maxsize=N)` 实施背压，满载时快速失败（返回 429/503）保护自身；(3) 共享 `httpx.AsyncClient` 连接池并配齐 `connect / read / write / pool` 超时与带抖动（Jitter）的指数退避。

</details>

4. **为什么在 `asyncio` 里遇到 CPU 密集型计算（如解析 50 MB JSON 或本地正则清洗）时，仅仅套一层 `asyncio.to_thread()` 往往还是会卡顿主事件循环？**

<details>
<summary>参考思路与关键要点</summary>

- `asyncio.to_thread()` 底层使用的是多线程 `ThreadPoolExecutor`。对于阻塞式 C 扩展或内核系统调用（socket/file IO、`time.sleep`、NumPy/PyTorch 底层 C++ 算子），线程在执行期间会**释放 CPython GIL**，主事件循环不受阻塞。
- 但对于纯 Python 字节码的 CPU 密集型任务，工作线程会持续持有并高频争抢 GIL（默认切换间隔 `sys.getswitchinterval() = 5 ms`），导致主事件循环线程频繁被 GIL 抢占挂起，Event Loop Lag 显著恶化。正确解法是用 `loop.run_in_executor(ProcessPoolExecutor(), ...)` 将纯 Python 重算卸载到独立进程（或改用释放 GIL 的 Rust/C 扩展如 `orjson`）。

</details>

5. **使用 `asyncio.create_subprocess_exec` 启动 MCP 工具子进程时，为什么很容易发生父子进程双双卡死的死锁？**

<details>
<summary>参考思路与关键要点</summary>

- 当父进程将子进程的 `stdout=PIPE, stderr=PIPE` 重定向到匿名管道后，操作系统只为每个管道分配有限的内核缓冲区（Linux 默认 `64 KB`）。
- 如果父进程先 `await proc.wait()` 等子进程退出，或者只读 `stdout` 而忽略 `stderr`，一旦子进程写入超过 `64 KB` 数据就会在 `write(2)` 系统调用上阻塞等待内核缓冲区腾出空间；而父进程又在等子进程退出，形成典型死锁。
- 解法：使用并发任务（或 `proc.communicate()`）持续异步排空 `stdout` 和 `stderr`，并在子进程端确保行输出及时 `flush`。

</details>
