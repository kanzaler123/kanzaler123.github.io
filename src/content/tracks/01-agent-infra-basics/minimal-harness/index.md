---
id: minimal-harness
title: 最小 Harness 整合
titleEn: Minimal Agent Harness
stage: 记忆整合层
stageEn: Memory & Harness
stageOrder: 3
order: 2
prereqs: [hybrid-memory, mcp-protocol, tool-gateway]
crossPrereqs: []
status: todo
deliverable: 整合状态机、MCP 网关、Context 编译器与记忆库，跑通完整多轮任务端到端冒烟测试
---

# 最小 Harness 整合

> **核心定位**：这是阶段 1 的收官验收节点——把前面拆开深挖的 6 块积木（显式 FSM、流式工具解析、上下文编译器、MCP 协议、工具网关、混合记忆库）装配成一套属于你自己的 **Minimal Agent Harness（nano-Claude Code 级内核）**。整合的目的绝不是写一堆凑合能跑的胶水代码，而是通过严格的**依赖反转、ACI 反馈契约、预算切分、`AsyncExitStack` 零泄漏资源栈与统一事件流**，检验整个单机运行时的模块边界、离线可测性与性能瓶颈，并为阶段 2 的持久化断点续跑、容器沙箱、OTel 链路追踪与评测 CI 门禁打下无技术债的地基。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把前 6 节拆开造好的发动机、方向盘、油表和刹车，通过干净的接口插槽拼成一辆“想换引擎只换插座、踩油门全程有仪表盘记录”的最小整车（Minimal Harness）。
- **生活类比**：装一台台式机时，主板、CPU、显卡、电源各走标准插槽（Protocol 接口），而不是把电线焊死成一团浆糊。哪天你想把云端大模型换成单卡本地 vLLM，只需换插一块“模型卡”，状态机、预算表和工具安全门禁一行代码不用动！
- **极简可跑玩具（17 行体验“可替换组件 + 预算表 + 事件流整车装配”）**：

```python
tools = {"read_cfg": lambda a: f"{a['f']}:kv_block=16"}
events, tokens, max_tokens = [], 0, 500
def fake_llm(step: int, msgs: list[str]) -> tuple[str, dict | None, int]:
    return ("read_cfg", {"f": "vllm.yaml"}, 200) if step == 1 else ("done", {"ans": msgs[-1]}, 180)

msgs = ["审计 vllm 配置"]
for step in range(1, 6):
    action, arg, cost = fake_llm(step, msgs)
    tokens += cost
    events.append((step, action, tokens))
    if tokens > max_tokens:
        print("FAILED: budget_exceeded"); break
    if action == "done":
        print("COMPLETED:", arg["ans"], "| events:", events); break
    msgs.append(tools[action](arg))
```

- **进入本节前记住这 3 个词**：
  1. **依赖反转（Ports & Adapters）**：核心循环只认抽象接口不写死具体 SDK，零网络 Mock 就能毫秒级测全链路。
  2. **预算守卫（BudgetGuard）**：把最大步数、总 Token、总美元费用统一收口，超任意一项立刻熔断停机。
  3. **统一事件流与资源栈**：所有状态迁移通过回调事件对外广播，所有外部连接用 `AsyncExitStack` 后进先出零泄漏回收。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 真实工程后果 |
| :--- | :--- | :--- |
| **误区 1**：“把前 6 个模块直接 `import` 拼在一个 `Agent` 类里能跑通 Demo 就够了，引入 `Protocol` 依赖反转和事件流属于过度设计。” | 一旦核心状态机直接实例化 `OpenAI()`、`sqlite3.connect()` 或启动真实 MCP 子进程，你就彻底丧失了确定性单元测试能力：每次跑回归都要花真钱调云端 API，受模型采样波动与网络抖动干扰，根本分不清 Bug 在状态机还是模型。 | 单次 PR CI 并发跑 40 个集成用例烧掉 **\$50+** 且随机 15%–20% 假失败；想把云端 API 切成本地 vLLM 需要改动 15 处耦合代码。 |
| **误区 2**：“给 Agent 注册的专用工具越多（30–50 个细粒度工具），能力越全面，任务通过率自然越高。” | 每多挂一个工具就会在每轮固定吞噬 150–400 Token 静态前缀并抬高模型的工具选择熵；更致命的是粗制滥造的包装器常返回毫无信息的裸报错（如 `"Error: invalid"`），迫使模型盲目重试。SWE-agent 与 `mini-swe-agent` 实证表明，**精简正交的高信噪比 ACI** 远胜臃肿工具集。 | 工具定义白白吃掉 6K–10K 静态窗口，劣质错误提示触发 **3–5× 盲目重试**，单任务 Token 成本飙升且频繁撞击 `max_steps` 熔断。 |
| **误区 3**：“Python 进程退出时操作系统会自动回收资源，外部 HTTP 连接池和 MCP 子进程用 `__del__` 或局部 `try/finally` 随便关一下就行。” | 生产级 Harness 通常运行在长驻 Web Worker 或多任务评测进程中，不会随单次任务退出。`__del__` 是同步析构函数，根本无法 `await` 关闭 `httpx.AsyncClient` 与等待 `stdio` 子进程退出，遇到超时或 `CancelledError` 会直接遗留僵尸进程与打开的管道描述符。 | Worker 在 `ulimit -n = 1024` 默认限制下，仅泄漏 ~250 个 MCP 会话就会在数小时后全线雪崩报错 **`OSError: [Errno 24] Too many open files (EMFILE)`**。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

单独写好 6 个孤立脚本很容易，但一旦把它们装配成端到端运行的完整 Agent Runtime，缺乏系统架构边界的设计会瞬间退化为不可测、不可控、不可观测的“大泥球（Big Ball of Mud）”：

1. **上帝对象（God Class）与环形耦合锁死迭代速度**：把 `httpx` 流式解析、`sqlite3` 查询、文件路径权限检查、`print()` 终端着色和 `while` 循环全揉进一个 800 行的 `Agent` 类。结果换个本地 vLLM/SGLang 后端要改 15 处；单测一次预算熔断逻辑必须发真实联网请求，单次 CI 烧掉 **\$50** 且耗时长达数分钟。
2. **工具源分裂制造隐蔽安全旁路**：本地 Python 工具经由 `ToolGateway` 执行路径沙箱、脱敏与 HITL 审批，而外部 MCP Server 工具被 FSM 顺手直接调用 `mcp_client.call_tool()`。结果第三方 MCP 返回的 120 KB 原始日志直接撑爆上下文窗口，敏感令牌明文入库，高危操作彻底绕过人工审批门禁。
3. **恶劣的 ACI（Agent-Computer Interface）引发 5× 重试浪费**：工具返回 `"Error: match failed"` 或未截断的 50 KB 原始堆栈，既没有行号锚点，也没有下一步可操作修复建议。模型被迫反复猜测参数重试 4–5 轮，把本来 **\$0.01** 的简单任务拖成 **\$0.06+** 并耗尽步数预算。
4. **异步资源生命周期泄漏导致长驻服务 `EMFILE` 崩溃**：单个 Harness 实例同时持有 `httpx.AsyncClient` 连接池、多个 `stdio` MCP 子进程（每个占 `stdin/stdout/stderr` 3 个管道 FD）与 SQLite WAL 连接。任务超时、用户断开连接或触发 `SIGINT` 时，若不经由 `AsyncExitStack` 按 LIFO 顺序强制回收，几小时内便会耗尽文件描述符并堆积数百个 `<defunct>` 僵尸子进程。
5. **端到端延迟与成本黑盒**：一个 6 步多轮任务耗时 42 秒、花掉 \$0.18，但因为没有统一的事件流计时剖面，工程师根本不知道究竟是「第 3 轮动态注入破坏了 Prefix Cache 导致 TTFT 飙升 4×」「某 MCP 工具阻塞了 18 秒」还是「未外置的大日志让后 4 轮重复支付了 28K 输入 Token」，进入阶段 2/3 时彻底无从优化。

一套边界清爽的分层 Minimal Harness 架构应当呈现严格的**单向依赖、协议反转与统一生命周期托管**：

```mermaid
flowchart TD
    Entry["CLI / HTTP API Entry (Event Consumer & Profile Loader)"] --> Supervisor["AsyncExitStack Lifecycle Supervisor (LIFO Teardown)"]
    Supervisor --> Runtime["AgentRuntime (Explicit FSM + BudgetGuard + StuckDetector)"]
    Runtime --> LLM["LLMBackend Protocol (vLLM / SGLang / Ollama / Cloud SSE)"]
    Runtime --> Compiler["ContextCompiler Protocol (Token Budget + Prefix Stability)"]
    Runtime --> Gateway["ToolGateway Protocol (Risk / HITL / Breaker / Redact / ACI Errors)"]
    Runtime --> EventBus["EventBus / EventSink (Console Renderer + JSONL Trace)"]
    Compiler --> Memory["HybridMemoryPort (SQLite FTS5 + Dense + RRF + Write Gate)"]
    Compiler --> Artifacts["ArtifactExternalizer (.artifacts/ Handle Spill)"]
    Gateway --> LocalTools["Local Workspace Tools (local__read / slice / patch)"]
    Gateway --> MCP["MCP Client Pool (mcp__server__tool via stdio / HTTP)"]
```

## 2. 核心原理深挖

### 2.1 五大子系统端到端装配拓扑（Control / Projection / Execution / Observation 四面分离）

判断一套 Agent Harness 是否达到生产级工程水准，最直接的架构检验标准是：**核心控制面（`AgentRuntime` FSM）对一切外部基础设施（HTTP、SQLite、subprocess、具体模型 SDK、终端打印）保持零直接 `import`**。

通过四面分离与 Python `typing.Protocol` 极薄边界契约，五大子系统（**FSM + ContextCompiler + ToolGateway/MCP + HybridMemory + EventBus**）各司其职且严格单向依赖：

| 架构平面 | 核心子系统 | 单一职责（应该做什么） | 严禁越界（绝对不能做什么） | 边界抽象契约（Port） |
| :--- | :--- | :--- | :--- | :--- |
| **控制面（Control Plane）** | **`AgentRuntime`（FSM + `BudgetGuard`）** | 驱动状态迁移（`INIT -> PLANNING -> EXECUTING -> COMPLETED/FAILED`）、步数/Token/费用双门禁熔断、死循环签名检测、编排子系统调用顺序 | 严禁 `import httpx/openai/sqlite3/subprocess`、严禁 `print()`、严禁直接解析 JSON-RPC 或读写业务文件 | 仅依赖构造函数注入的 4–5 个 `Protocol` 端口 |
| **推理传输面（Model Plane）** | **`LLMBackend`** | HTTP/SSE 原始帧收发、流式 `tool_calls` 增量拼接、提取 `usage`（含 `cached_tokens`）与精准 `ttft_ms` / `total_ms` | 严禁内部持有可变多轮会话历史、严禁执行任何工具回调、严禁吞掉重试超限异常 | `async def complete(messages, tools) -> LLMTurnResult` |
| **投影与记忆面（Projection Plane）** | **`ContextCompiler` + `HybridMemoryStore`** | 纯函数将 Append-Only 事件流投影为确定性消息数组、维护静态前缀零漂移、按独立预算尾部注入混合检索记忆、超阈值大输出落盘换句柄 | 严禁原地篡改原始事件账本、严禁在 System Prompt 头部插入动态时间戳或每轮变化的检索片段 | `def compile(events, query) -> CompileResult`；`search() / commit_verified()` |
| **安全执行面（Execution Plane）** | **`ToolGateway` + `LocalTools` + `MCPClientPool`** | 统一收口本地与 MCP 外部工具（确定性字典序命名空间）、执行 Schema 校验、路径沙箱、风险分级与 HITL 审批、限流/熔断、输出脱敏与 ACI 报错封装 | 严禁绕过网关直连 MCP、严禁耦合具体模型格式、严禁吞掉 `asyncio.CancelledError`、严禁把裸 Python Traceback 直接抛崩主循环 | `list_tool_schemas()`；`async def execute(call, actor) -> ToolExecutionResult` |
| **观测面（Observation Plane）** | **`EventBus` / `EventSink`** | 广播强类型结构化 `HarnessEvent`（`run_started`、`state_changed`、`llm_turn`、`tool_executed`、`artifact_spilled`、`budget_exceeded`、`run_finished`），驱动终端渲染、JSONL 落盘与未来 OTel Span | 单个慢订阅者（如前端 WebSocket 拥塞）不得反向阻塞 FSM 主循环或篡改事件载荷 | `def emit(event: HarnessEvent) -> None` |

### 2.2 依赖反转（Dependency Injection & Protocol）与确定性离线测试金字塔

#### ① 为什么用 `typing.Protocol`（结构化子类型）而非抽象基类（ABC）？

在 Python 基础设施工程中，`typing.Protocol`（PEP 544）比传统 `abc.ABC` 继承树更契合轻量 Harness：
- **零侵入适配**：第三方库对象或测试里的极简 Stub 类无需显式 `class StubLLM(LLMBackend):` 继承，只要方法签名兼容即可通过 `mypy` / `pyright` 静态检查，彻底避免跨包环形导入（Circular Import）；
- **本地单卡 ↔ 云端 API 零代码热切换**：由于 vLLM、SGLang、Ollama、DeepSeek 与 OpenAI 均兼容 `/v1/chat/completions` 流式协议，将 `base_url`、`api_key_env`、`model`、`max_window_tokens`、`price_per_1m_in/cached/out` 收拢为不可变 `ModelProfile` 配置对象，一套 `OpenAICompatBackend` 即可通过 `--profile local-vllm` / `--profile cloud` 一键热切换，**核心代码 0 行改动**；即便切换至 Anthropic 原生 Messages API，也只需新增一个 `llm_anthropic.py` 适配器在入口装配处注入。
- **本地工具与 MCP 工具统一入网 + 字典序确定性**：Harness 启动时并发连接配置的 MCP Server，调用 `tools/list` 拿到远端工具 Schema，统一加命名空间前缀 `mcp__<server>__<tool>`（本地工具前缀 `local__<tool>`）并注册进**同一个 `ToolGateway`**。最关键的一条微细节：**`list_tool_schemas()` 与 `list_names()` 必须按工具名严格字典序排序（`sorted(...)`）**——若因并发发现顺序不同导致每次重启工具列表排列漂移，就会直接击穿推理引擎的 System + Tools Prefix KV Cache！

#### ② 分层确定性测试金字塔（告别 \$50 一次的脆弱 CI）

有了干净的 `Protocol` 边界，你可以建立四层毫秒级递增验证金字塔：

| 测试层级 | 注入实现 | 耗时与 API 费用 | 确定性 | 验证核心目标 |
| :--- | :--- | :---: | :---: | :--- |
| **L0 · 纯单元契约测试** | `BudgetGuard` / `ToolRegistry` / `ContextCompiler` 直接实例化 | `< 5 ms` / **\$0** | 100% 确定 | 步数/Token/美元边界、工具字典序、异常捕获转 `[ERROR]`、前缀哈希稳定性 |
| **L1 · Scripted-LLM 整车集成测试** | 真实 `MinimalAgentHarness` + 真实 `HybridMemoryStore(:memory:)` + `ScriptedLLM` + 受控故障 Stub | `< 50 ms` / **\$0** | 100% 确定 | 多轮并行工具、ACI 错误自愈、大输出外置句柄、HITL 拒绝回灌、预算熔断、`CancelledError` 零泄漏 |
| **L2 · 录制轨迹离线回放测试** | 从真实运行落盘的 JSONL Cassette 回放 LLM 响应（预告阶段 2 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/)） | `< 200 ms` / **\$0** | 100% 确定 | 复现线上真实故障轨迹、重构编译器或网关后的零回归校验 |
| **L3 · 端到端真实模型冒烟测试** | 本地单卡 vLLM / 云端 API + 真实本地工作区 + 真实 stdio MCP Server | `15–60 s` / 约 **\$0.05** | 统计验证 (`pass@k`) | 合并主干/发版前的 5 题真实闭环验收与 TTFT/Prefix 复用剖面采样 |

### 2.3 Agent-Computer Interface（ACI）设计第一性原理（从 SWE-agent 到 mini-swe-agent）

人需要好的 UI（图形界面）才能高效工作，而 LLM 需要好的 **ACI（Agent-Computer Interface，Yang et al., NeurIPS 2024）** 才能稳定完成长程任务。Harness 决定成败的一半不在 Prompt 辞藻，而在**工具接口与观测回灌的信息论设计**：

1. **低熵、正交的精简动作空间**：不要把 40 个功能重叠的 REST API 原封不动塞给模型。把常用高频动作收拢为 5–8 个正交原语（例如 `read_slice(path, start, end)`、`search_code(query)`、`edit_patch(path, old, new)`、`run_cmd(cmd)`、`memory_search(query)`），每个参数语义清晰、默认值合理、描述不超过 2–3 句。
2. **有界带锚点的结构化观测（Bounded Anchored Observations）**：
   - 读文件永远附带**显式行号与总行数**（`[File: compiler.py | Lines 40-90 of 312]`），避免模型靠数换行符猜行号；
   - 任何超过阈值（如 `4 KB`）的工具输出必须经由 Artifact Externalizer 自动落盘到 `.artifacts/<run_id>_<call_id>.log`，只向上下文回灌**头 15 行 + 尾 25 行 + 总字节/行数 + 句柄读取提示**（`[OFFLOADED: 28.4 KB -> .artifacts/t1_logs.txt | Use local__read_slice(path=..., start=..., end=...) to inspect]`）。
3. **可操作自愈错误契约（Actionable Error Contract）**：
   这是普通脚手架和生产级 Harness 最立竿见影的差距——**每条工具错误都必须回答三个问题：① 出了什么错；② 现场真实状态是什么；③ 模型下一步应该改什么参数**。对比以下两种返回：
   - **反例（劣质 ACI）**：`"Error: target snippet not found"` → 模型不知道是路径错了、缩进差 2 个空格还是行号变了，只能瞎猜重试 4–5 轮直至撞预算！
   - **正例（高信噪比 ACI）**：
     ```text
     [ERROR] PatchMatchError: target snippet not found in 'deploy/vllm.yaml'.
     Context: Closest match at lines 18-22:
       18:   args:
       19:     - "--gpu-memory-utilization=0.95"
       20:     - "--max-model-len=32768"
     Hint: Copy exact indentation from lines 18-22 or call local__read_slice('deploy/vllm.yaml', 1, 40) first.
     ```
     仅此一项改造，真实代码修复任务中的无效编辑重试率通常可直降 **60%–75%**！
4. **无状态执行与显式终态契约**：除非强依赖交互式调试器，命令执行尽量采用**无状态单次调用**（显式指定 `cwd`、非交互环境变量如 `GIT_PAGER=cat`、`CI=1`、明确超时与 `{exit_code, stdout, stderr}` 结构化返回），杜绝交互式 PTY 挂起等待 `y/n` 或前一步 `cd` 导致工作目录漂移的顽疾。
5. **随模型演进做减法（Harness Subtraction Discipline）**：前沿模型的原生工具使用与推理能力每隔 6 个月就会跨代跃升。昨天为弱模型编写的复杂多步规划器或死板模板，明天可能反而捆住强模型手脚——定期在固定评测集上做“脚手架消融实验”，删掉不再带来收益的复杂层！

### 2.4 异步资源生命周期栈（`AsyncExitStack`）与优雅停机协议（Graceful Shutdown）

一个真实运行的 Harness 实例至少同时持有 4 类异构底层资源：① SQLite WAL 数据库连接（混合记忆库）；② `httpx.AsyncClient` HTTP/2 连接池（LLM 后端与 Streamable HTTP MCP）；③ 1–N 个 `stdio` MCP 子进程及 stdin/stdout/stderr 管道 + `ClientSession`；④ JSONL 轨迹文件句柄。

如果散落使用多组 `try/finally` 或寄希望于 Python `__del__`：
- 一旦第 3 个 MCP Server 启动失败抛异常，前 2 个已启动的子进程与 HTTP 连接池就会被直接遗漏；
- `__del__` 无法 `await` 异步 `aclose()`，且 GC 时事件循环往往已关闭，必抛 `RuntimeError: Event loop is closed`；
- 收到 `Ctrl+C`（`SIGINT`）或父协程取消（`asyncio.CancelledError`）时，若某一步清理被中断，直接制造孤儿/僵尸进程。

**标准工业解法：`contextlib.AsyncExitStack` + 严格 LIFO 梯级停机协议**：

```mermaid
flowchart LR
    subgraph Acquire["Acquire Phase (FIFO Push onto AsyncExitStack)"]
        A1["1. Open Trace JSONL Writer"] --> A2["2. Open SQLite WAL Memory Store"]
        A2 --> A3["3. Enter httpx.AsyncClient Pool"]
        A3 --> A4["4. Spawn MCP stdio Subprocesses"]
        A4 --> A5["5. Initialize MCP ClientSessions"]
    end

    A5 --> Run["AgentRuntime.run() (Normal / Error / CancelledError)"]

    subgraph Teardown["Teardown Phase (Guaranteed LIFO Pop via stack.aclose())"]
        T5["5. Close MCP ClientSessions"] --> T4["4. Subprocess: close stdin -> wait(3s) -> terminate() -> kill()"]
        T4 --> T3["3. await httpx.AsyncClient.aclose()"]
        T3 --> T2["2. Checkpoint & Close SQLite WAL"]
        T2 --> T1["1. Emit run_finished & Flush/Close Trace File"]
    end

    Run --> Teardown
```

优雅停机四条硬纪律：
1. **绝不吞掉 `asyncio.CancelledError`**：在 Python 3.8+ 中 `CancelledError` 继承自 `BaseException` 而非 `Exception`，因此常规 `except Exception:` 不会误捕它；但任何兜底日志钩子若写了 `except BaseException:`，必须在记录完取消事件后**无条件 `raise`**，否则超时取消与 `Ctrl+C` 会彻底失效！
2. **子进程三段式梯级清理**：关闭 MCP `stdio` 子进程时，先关闭其 `stdin` 管道通知优雅退出并 `await asyncio.wait_for(proc.wait(), timeout=3.0)`；超时则发 `SIGTERM`（`proc.terminate()`）再等 `2.0 s`；仍僵死则发 `SIGKILL`（`proc.kill()`）并 `await proc.wait()` 回收进程表项（杜绝 `<defunct>` 僵尸进程）。
3. **停机保护盾（`asyncio.shield` / `finally` 无阻塞收尾）**：在 `run()` 的 `finally` 块中强制刷新落盘已收集的事件与 `run_finished(status="cancelled")` 标记，确保哪怕任务被强制中断，事后依然能从 JSONL 轨迹里看到它断在第几步、花了多少 Token。
4. **清理本身必须带超时与异常隔离**：`AsyncExitStack` 即使某个资源的 `__aexit__` 抛出异常，也会继续保证剩余全部已注册资源的 `__aexit__` 依次执行，不会因为一个坏掉的 MCP 连接导致 SQLite 与 HTTP 连接池集体泄漏。

### 2.5 端到端延迟解剖与 Token / 费用预算切分模型（Latency & Budget Slicing）

整合完成后的首要观测任务，是把一次多轮运行的墙钟时间（Wall-Clock Time）与账单成本彻底白盒化。一次包含 $N$ 轮交互、外部记忆读写与人工审批的任务，其完整端到端延迟分解为：

$$
T_{\text{wall}} = \underbrace{\sum_{s=1}^{N} \left( T_{\text{mem\_recall}, s} + T_{\text{compile}, s} + \underbrace{T_{\text{TTFT}, s} + T_{\text{decode}, s}}_{T_{\text{LLM}, s}} + T_{\text{gw\_policy}, s} + T_{\text{tool\_exec}, s} + T_{\text{offload}, s} \right) + T_{\text{mem\_write}} + T_{\text{teardown}}}_{T_{\text{compute}}\;(\text{纯系统计算与 I/O 耗时})} + \sum_{s=1}^{N} T_{\text{HITL}, s}
$$

**核心工程洞察：必须将人工审批等待 $T_{\text{HITL}}$ 与系统计算耗时 $T_{\text{compute}}$ 严格分离上报！** 否则用户喝杯咖啡 3 分钟再点“同意”，就会把 P95 服务延迟报表污染成 180 秒。

**Token 窗口切分与 `BudgetGuard` 双门禁机制**：

| 预算维度 | 推荐配额切分（以 32K 窗口为例） | 守卫检查点 | 越界动作与设计理由 |
| :--- | :--- | :--- | :--- |
| **静态前缀区（System + 排序后 Tools）** | $\le 15\%$（$\le 4,800\text{ tok}$） | 启动编译期一次性校验 | 超限说明工具集过度膨胀或 Prompt 冗余；全程只读冻结以锁死 Prefix Cache |
| **动态记忆尾注入区（Hybrid Memory）** | $\le 15\%$（$\le 4,800\text{ tok}$，典型 `1,500–2,500`） | 每轮 `ContextCompiler.compile()` | 按 RRF/Rerank 得分整块截断，绝不挤占活跃工作流 |
| **活跃工作轨迹与工具观测区** | $\approx 60\%$（$\approx 19,200\text{ tok}$） | 工具返回后外置中间件 + 压窗器 | 单条观测 $> 4\text{ KB}$ 强制落盘换句柄；水位超 75% 触发旧回合摘要折叠 |
| **模型生成预留区（Max Output Reserve）** | $\ge 10\%$（$\ge 3,200\text{ tok}$） | `LLMBackend` 请求参数校验 | 防止输入撑满窗口导致输出 JSON/补丁被截断在半截 |
| **`BudgetGuard` 三轴硬熔断** | `max_steps` / `max_tokens` / `max_cost_usd` | **双门禁**：① 调 LLM **前**查步数/累计余额；② 调 LLM **后**立刻记账并二次校验 | 前检防止已超步数仍白发一次昂贵 API 请求；后检防止单轮超长补全突破美元上限后继续执行副作用工具！ |

### 2.6 全过程逐帧推演（Worked 3-Turn End-to-End Trace Walkthrough）

为了把五大子系统之间的每一次数据交接、延迟消耗、Prefix Cache 命中与 Token 账单彻底看透，我们完整逐帧推演一个真实的 3 轮排障修复任务：

> **任务目标**：`"排查 vLLM 推理服务出现 OOM-137 重启的原因并生成修复补丁"`  
> **计费模型假定**：未命中缓存输入 `$2.00 / 1M tokens`、Prefix Cache 命中输入 `$0.50 / 1M tokens`（75% 折扣）、输出 `$8.00 / 1M tokens`；预算上限：`max_steps=8, max_tokens=15000, max_cost_usd=$0.10`。

```mermaid
sequenceDiagram
    participant U as User / CLI
    participant FSM as AgentRuntime (FSM + BudgetGuard)
    participant MEM as HybridMemory (FTS5 + Dense + RRF)
    participant CMP as ContextCompiler + Artifacts
    participant LLM as LLMBackend (vLLM / Cloud)
    participant GW as ToolGateway (Local + MCP + HITL)
    participant BUS as EventBus (JSONL Trace)

    U->>FSM: run("排查 vLLM OOM-137 并修复")
    FSM->>BUS: emit(run_started, tools=sorted[4])
    Note over FSM,GW: Turn 1: Recall -> Compile -> Parallel Read + MCP Log Offload
    FSM->>MEM: search("vLLM OOM-137", top_k=3) [14.0ms]
    MEM-->>FSM: Hit #1: OOM-137 Runbook (+420 tok)
    FSM->>CMP: compile(events, mem_hits) [3.0ms, 2350 tok, reuse=0.000]
    FSM->>LLM: complete(2350 tok) [TTFT 410ms + Dec 520ms]
    LLM-->>FSM: 2 parallel calls: local__read_file & mcp__k8s__get_logs
    FSM->>GW: execute parallel [policy 1.5ms + max(12ms, 265ms)]
    GW->>CMP: offload 28.4KB log -> .artifacts/t1_logs.txt [4.0ms, save ~6820 tok]
    GW-->>FSM: file(380B) + log_handle(280 tok)
    FSM->>BUS: emit(llm_turn, tool_executed x2, artifact_spilled)

    Note over FSM,GW: Turn 2: Prefix Cache HIT (80.8%) -> Propose Patch -> HITL Approve
    FSM->>CMP: compile(append T1 obs) [2.5ms, 2910 tok, reuse=0.808]
    FSM->>LLM: complete(2910 tok, 2350 cached) [TTFT 115ms + Dec 640ms]
    LLM-->>FSM: call local__apply_patch_and_test (risk=destructive)
    FSM->>GW: policy check [2.0ms] -> HITL pause [1800ms] -> patch+pytest [310ms]
    GW-->>FSM: PASS (4/4 tests green)
    FSM->>BUS: emit(hitl_approved, tool_executed)

    Note over FSM,MEM: Turn 3: Prefix Cache HIT (87.1%) -> Final Answer -> Verified Memory Write
    FSM->>CMP: compile(append T2 obs) [2.0ms, 3340 tok, reuse=0.871]
    FSM->>LLM: complete(3340 tok, 2910 cached) [TTFT 108ms + Dec 490ms]
    LLM-->>FSM: Final summary (no tool calls)
    FSM->>MEM: commit_verified(episodic fix, supersedes old cfg) [18.0ms]
    FSM->>BUS: emit(memory_committed, state_changed=COMPLETED, run_finished)
    FSM-->>U: Return answer + RunMetrics (AsyncExitStack teardown 22.0ms)
```

#### 逐轮精确延迟与 Token / 成本账本（每一行与总计均经精确验算）

| 阶段 / 回合 | 记忆检索 `ms` | 编译 `ms` | LLM `TTFT` / `Decode` `ms` | 网关策略 + 工具 + 外置 `ms` | `HITL` 等待 `ms` | 输入 Token（命中缓存 / 未命中） | Prefix 复用率 $\rho_s$ | 输出 Token | 本步美元费用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turn 1（冷启动 + 并行工具 + 28.4KB 日志外置）** | `14.0` | `3.0` | `410.0` / `520.0` | `1.5 + 265.0 + 4.0 = 270.5` | `0.0` | `2,350` (`0` / `2,350`) | `0.000` | `95` | `$0.005460` |
| **Turn 2（前缀命中 + 补丁生成 + HITL 审批执行）** | `0.0` | `2.5` | `115.0` / `640.0` | `2.0 + 310.0 + 0.0 = 312.0` | `1,800.0` | `2,910` (`2,350` / `560`) | **`0.808`** | `128` | `$0.003319` |
| **Turn 3（前缀命中 + 终态总结）** | `0.0` | `2.0` | `108.0` / `490.0` | `0.0` | `0.0` | `3,340` (`2,910` / `430`) | **`0.871`** | `112` | `$0.003211` |
| **收尾（验证记忆落盘 + `AsyncExitStack` 回收）** | `18.0`（写） | — | — | `22.0`（LIFO 停机） | `0.0` | — | — | — | `$0.000000` |
| **总计（Total）** | **`32.0`** | **`7.5`** | **`633.0` / `1,650.0`（LLM 共 `2,283.0`）** | **`604.5`** | **`1,800.0`** | **`8,600`（`5,260` 缓存 / `3,340` 未缓存）** | **均值 `0.839`（T2–T3）** | **`335`** | **`$0.011990`** |

#### 从逐帧账本读出 4 条核心量化结论

1. **计算耗时分布真相**：总计算耗时 `T_compute = 1,217.5 + 1,069.5 + 600.0 + 18.0 + 22.0 = 2,927.0 ms`（含人工审批的总墙钟 `T_wall = 4,727.0 ms`）。其中 **LLM 推理占纯计算耗时的 `2,283.0 / 2,927.0 = 78.0%`**，工具执行+策略+外置占 **`19.9%`**，记忆读写+编译+资源回收仅占 **`2.1%`**——说明只要没有架构退化，核心优化杠杆永远优先在 **Prefix Cache 命中率、并行工具调用与减少无效轮次**！
2. **Prefix Cache 的真实提速与省钱幅度**：因为 Turn 1 的静态前缀（System + 字典序排序后的 4 个工具 Schema = `1,850 tok`）与历史消息严禁原地篡改，Turn 2 和 Turn 3 的缓存复用率分别达到 **80.8%** 和 **87.1%**，TTFT 从冷启动的 `410 ms` 直接砸低至 **`115 ms` / `108 ms`（提速 3.6–3.8×）**！总费用从无缓存的 `$0.019880` 降至 **`$0.011990`（直省 39.7%）**。
3. **Artifact Handle 外置的乘数效应**：Turn 1 的 `mcp__k8s__get_logs` 返回了 `28.4 KB`（约 `7,100 tokens`）原始日志，外置中间件将其压缩为 `280 tokens` 的句柄与尾 20 行摘要，单次就省下 `6,820 tokens`。如果不做外置而直接塞进上下文，这 `6,820 tokens` 会被 Turn 2 和 Turn 3 连续携带重算：即使命中缓存总账单也会飙升至 **`$0.029040`（+142.2%）**；如果同时击穿 Prefix Cache，账单更将暴涨至 **`$0.047160`（3.93×）**！
4. **并行执行压平工具关键路径**：Turn 1 两个只读工具（`local__read_file` `12 ms` 与 `mcp__k8s__get_logs` `265 ms`）经由 `asyncio.gather` 并行触发，总耗时取 `max(12, 265) = 265 ms` 而非串行 `277 ms`；在真实代码库中当模型一次并行读 5 个文件+查 2 个 MCP 接口时，并行网关可将工具阶段延迟压低 **3–4×**。

### 2.7 生产架构选型决策树与定量对比

不是所有项目一上来都需要部署全套分布式容器事件流平台，也不是所有生产服务都能靠 100 行 Bash 脚本扛下来。按**任务时长、容错诉求、安全隔离边界与并发形态**做出清晰选型：

```mermaid
flowchart TD
    Start["Start: Choose Agent Harness Architecture"] --> Q1{"Workload Type & Reliability Requirement?"}
    Q1 -->|"Offline Benchmark / Trusted Local Single-User CLI"| S1["Minimal ~100-LoC Stateless Bash Harness (mini-swe-agent Style)"]
    Q1 -->|"Interactive Dev Tool / Single-Node Multi-Tool + MCP + Memory"| S2["Modular Event-Driven Harness (MinimalAgentHarness / learn-claude-code Style)"]
    Q1 -->|"Long-Running (>10 min) / Must Survive Worker Crash & Pause/Resume"| Q2{"Executes Untrusted Arbitrary Code or Multi-Tenant Web Platform?"}
    Q2 -->|"No (API / SaaS Workflow Orchestration)"| S3["Durable State-Graph Orchestrator (LangGraph / Temporal + Checkpoint DB)"]
    Q2 -->|"Yes (Untrusted Code / Multi-User Web IDE / Parallel Eval)"| S4["Distributed EventStream + Sandbox Runtime Platform (OpenHands Style)"]
```

| 对比维度 | 极简 ~100 行 Bash Harness (`mini-swe-agent`) | 模块化事件驱动 Harness (本节 `MinimalAgentHarness`) | 持久化编排引擎 (LangGraph / Temporal) | 全栈容器事件流平台 (`OpenHands`) |
| :--- | :--- | :--- | :--- | :--- |
| **核心代码体量** | **~100 行**纯 Python | **500–1,500 行**清晰分层包 | 引擎框架 + 业务图节点定义 | **数万行**平台 + 独立容器 Runtime SDK |
| **单步调度开销** | `< 1 ms` | `2–8 ms`（编译 + 网关 + 内存记录） | `15–50 ms`（每步 Checkpoint 持久化 I/O） | `30–120 ms`（跨容器 HTTP/WS 序列化 + 订阅广播） |
| **离线确定性可测性** | 中（依赖 subprocess/Docker） | **极高**（`Protocol` 注入 `ScriptedLLM` 毫秒级全测） | 高（支持时间旅行与节点 Mock） | 中（依赖模拟 Runtime 与 EventStream 重放） |
| **进程崩溃断点续跑** | 无（崩了从头重跑） | 仅保留 JSONL 轨迹（阶段 2.1 升级 Checkpoint） | **原生强支持**（步级精确幂等恢复） | 支持（事件流持久化 + 容器快照恢复） |
| **安全隔离与 HITL 门禁** | 弱（需外部容器包裹，缺原生 HITL） | **中强**（`ToolGateway` 路径沙箱 + HITL + 脱敏） | 强（原生 `interrupt()` 异步长时人工审批） | **极强**（控制面与不可信沙箱容器物理网络隔离） |
| **MCP 与多工具生态** | 无（刻意只保留裸 Shell） | **原生统一收口**（本地 + MCP 同走 `ToolGateway`） | 需适配器接入 ToolNode | 完整强类型多模态 Action（Cmd/Edit/Browser/Delegate） |
| **运维复杂度** | **极低** | **低**（单进程 + 单 SQLite 文件） | 中（需 Postgres/Redis 或 Temporal 集群） | **高**（Docker/K8s 暖池 + WebSocket 网关 + 监控） |
| **最佳生产切入点** | 强模型代码评测基准、极简研发原型 | **单机/桌面 Coding Agent、团队内部 CLI、阶段 1 底座** | 跨小时审批流、企业级有状态客服/数据分析任务 | 云端多租户自主软件开发平台、大规模并发安全评测 |

### 2.8 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：子系统环形耦合导致单测必须连线上 API，单次 PR CI 烧掉 `$50` 且随机飘红

- **① 事故现象与日志**：某团队完成 Agent 原型后把 40 个端到端功能用例直接塞进 GitHub Actions CI。因为核心类 `AgentRuntime.__init__` 里直接写死了 `self.client = AsyncOpenAI()` 与真实 MCP 启动逻辑，每次提 PR 都会在 CI 里狂打真实大模型接口：

```text
[CI RUN #4821] pytest tests/test_agent_e2e.py -n 8
  FAILED tests/test_agent_e2e.py::test_hitl_reject_recovery - AssertionError: model chose 'ls' instead of 'read_file'
  FAILED tests/test_agent_e2e.py::test_budget_abort - TimeoutError: ReadTimeout after 60.0s (429 RateLimit)
[BILLING ALERT] CI API key 'ci-agent-test' spent $52.40 in 18 minutes (11.8M tokens, 3 retries on flaky tests)!
```

- **② 底层根因链**：
  1. 架构违反依赖反转原则：`runtime.py` 直接 `import openai`、`import httpx`、`import sqlite3`，测试代码无法注入确定性 `ScriptedLLM`；
  2. 把“确定性运行时逻辑测试（FSM 迁移、预算熔断、审批拒签、大输出外置）”与“非确定性模型能力评测”混为一谈，导致既烧钱又因模型采样随机性不断假失败，最终开发者开始养成“无脑点 Re-run CI”的危险习惯。
- **③ 一线诊断脚本（AST 静态架构边界检查器，0.1 秒揪出非法耦合）**：

```python
import ast, sys
from pathlib import Path

FORBIDDEN_IN_CORE = {"httpx", "requests", "openai", "anthropic", "sqlite3", "subprocess", "mcp"}

def check_runtime_boundary(core_file: str) -> None:
    tree = ast.parse(Path(core_file).read_text(encoding="utf-8"))
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IN_CORE:
                    violations.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_IN_CORE:
                violations.append(f"L{node.lineno}: from {node.module} import ...")
    if violations:
        print(f"[BOUNDARY VIOLATION] {core_file}:\n  " + "\n  ".join(violations))
        sys.exit(1)
    print(f"[OK] {core_file} has zero concrete infra imports.")
```

- **④ 生产修复与防回归 CI 门禁**：
  - 将 `LLMBackend`、`ContextCompilerPort`、`ToolGatewayPort` 抽为独立 `protocols.py`，核心 FSM 仅通过构造函数接收接口；
  - PR CI 强制只跑 L0/L1 离线确定性单测（`ScriptedLLM`，40 个用例总耗时 `< 0.8 s`，账单 **`$0.00`**，通过率 100%），并把上面的 `check_runtime_boundary("mini_harness/runtime.py")` 设为 CI 必过门禁；真实模型评测单独走每日定时 Nightly 流水线。

#### 事故 2：工具错误字符串缺失可操作恢复提示（劣质 ACI），引发 5× 盲目重试与预算熔断

- **① 事故现象与日志**：上线代码修复 Agent 后，运维发现 22% 的任务都在 `edit_file` 步骤原地打转直至撞击 `max_steps=10` 失败，单任务耗费 24,000+ Token。抽查 `.traces/run_9102.jsonl`：

```text
{"step": 2, "tool": "local__edit_file", "ok": false, "obs": "Error: match failed", "tokens": 4120}
{"step": 3, "tool": "local__edit_file", "ok": false, "obs": "Error: match failed", "tokens": 6890}
{"step": 4, "tool": "local__edit_file", "ok": false, "obs": "Error: match failed", "tokens": 9740}
{"step": 5, "tool": "local__edit_file", "ok": false, "obs": "Error: match failed", "tokens": 12610}
{"step": 6, "tool": "local__edit_file", "ok": false, "obs": "Error: match failed", "tokens": 15540}
{"step": 7, "kind": "budget_exceeded", "reason": "max_tokens_exceeded (15540 > 15000)"}
```

- **② 底层根因链**：
  1. `edit_file` 匹配失败时只返回 3 个词的裸字符串 `"Error: match failed"`，未告诉模型当前文件的真实行号上下文（实际上原文件缩进是 4 空格而模型传了 2 空格，或原文件刚被前一步改过）；
  2. 运行时缺少连续重复失败签名检测（`StuckDetector`），纵容模型连续 5 轮带着同一错误假设空转烧钱。
- **③ 一线诊断脚本（从 JSONL 轨迹批量统计重试浪费率）**：

```python
import json
from pathlib import Path

def audit_retry_waste(trace_dir: str) -> None:
    total_calls = repeated_failures = 0
    for fp in Path(trace_dir).glob("*.jsonl"):
        prev_sig = None
        for line in fp.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("kind") != "tool_executed":
                continue
            total_calls += 1
            sig = (rec["tool"], rec.get("ok"), str(rec.get("error_prefix", ""))[:40])
            if not rec.get("ok") and sig == prev_sig:
                repeated_failures += 1
            prev_sig = sig
    ratio = repeated_failures / max(1, total_calls)
    print(f"total_tool_calls={total_calls}, consecutive_same_failures={repeated_failures} ({ratio:.1%})")
```

- **④ 生产修复与防回归 CI 门禁**：
  - 在 `ToolGateway` 层强制规范化全部工具错误输出为三段式 ACI 模板：`[ERROR] <ErrorType>: <Exact Cause> | Context: <Nearest Lines / Available Options> | Hint: <Exact Next Call>`；
  - 在 `AgentRuntime` 内置轻量 `StuckDetector`：当同一 `(tool_name, error_signature)` 连续出现 2 次时，主动注入一条系统级破局提示（强制要求先 `read_slice` 重读文件或更换策略）；
  - **CI 门禁**：在离线故障注入集上断言“参数错误/补丁失配场景下，模型首次报错后的恢复步数 $\le 2$”，并要求所有已注册工具的异常输出均包含 `[ERROR]` 与 `Hint:` 字段。

#### 事故 3：未托管 `AsyncExitStack` 泄漏 MCP `stdio` 子进程与管道，长驻 Worker 4 小时后触发 `EMFILE` 雪崩

- **① 事故现象与日志**：团队将单机 Harness 封装进 FastAPI 后台 Worker 对内提供 HTTP/SSE 服务。上线 4 小时、处理约 260 个多轮请求后，服务突然对所有新请求返回 500：

```text
[ERROR 14:22:09] uvicorn.error: OSError: [Errno 24] Too many open files
  File "mini_harness/mcp_client.py", line 47, in connect_stdio
    proc = await asyncio.create_subprocess_exec(*cmd, stdin=PIPE, stdout=PIPE, stderr=PIPE)
[OPS CHECK] ulimit -n -> 1024 | /proc/18421/fd count -> 1023 | zombie mcp-server procs -> 254 (<defunct>)!
```

- **② 底层根因链**：
  1. 每个请求都在路由函数里手动创建 `httpx.AsyncClient()`、打开 SQLite 连接并启动 1 个 `stdio` MCP 子进程（单次会话共占 `3 pipes + 1 socket + 1 sqlite db + 1 wal = 6 FDs`）；
  2. 当客户端浏览器提前关闭标签页触发 `asyncio.CancelledError`，或工具超时抛出 `TimeoutError` 时，函数提前跳出而跳过手工 `close()`，更糟的是子进程未调用 `await proc.wait()`，操作系统一直保留其退出状态槽与未关闭的管道 FD；
  3. 仅泄漏约 `170–250` 次取消/超时会话，就直接打满容器默认的 `ulimit -n = 1024` 上限！
- **③ 一线诊断命令（Linux 生产机 10 秒定责）**：

```bash
# 1. 实时监控 Worker 进程的打开文件描述符水位（正常处理完请求后应严格回落至基线）
PID=$(pgrep -f "mini_harness_worker" | head -n 1)
ls -l /proc/$PID/fd | wc -l
ls -l /proc/$PID/fd | awk '{print $NF}' | sort | uniq -c | sort -nr | head -n 10

# 2. 抓出所有残留的僵尸子进程（STAT 列为 Z / Z+）
ps -eo pid,ppid,stat,etime,cmd | awk '$3 ~ /^Z/'
```

- **④ 生产修复与防回归 CI 门禁**：
  - 将全部会话级异步资源（MCP `stdio` 子进程、`ClientSession`、`httpx.AsyncClient`、SQLite、Trace 文件）统一注册到 `MinimalAgentHarness` 的 `AsyncExitStack`，外层强制 `async with MinimalAgentHarness(...) as harness:`；对无状态只读 MCP Server 与 HTTP 连接池改为进程级共享单例复用，避免每次请求重复 `fork/exec`；
  - MCP 子进程清理器强制实现 `stdin.close() -> wait(3s) -> terminate() -> kill() -> wait()` 兜底；
  - **CI 门禁**：新增取消压测用例——循环启动 50 次 Harness 并在随机步骤注入 `asyncio.CancelledError`，校验运行前后进程活跃子进程数增量 `== 0` 且打开句柄/FD 差值 `== 0`（Windows/Linux 均可借助 `psutil.Process().num_fds()` / `num_handles()` 或计数器断言）。

## 3. 工程实战与最小可运行代码

下面是一份**零外部第三方依赖、开箱即可直接 `python` 运行**的生产级 `MinimalAgentHarness` 整车装配与三场景冒烟/故障注入验证脚本，完整演示：
1. **基于 `typing.Protocol` 的干净依赖反转**（核心 `MinimalAgentHarness` 零具体 I/O 依赖）；
2. **`AsyncExitStack` 严格 LIFO 资源生命周期托管**（注册模拟 SQLite、HTTP 连接池、MCP 子进程，在正常结束与强制 `CancelledError` 两条路径下验证 100% 逆序零泄漏关闭）；
3. **双门禁 `BudgetGuard`**（步数 / Token / 美元三轴硬熔断，LLM 调用前后双重拦截）；
4. **本地 + MCP 工具统一收口到 `ToolGateway`**（字典序工具名保 Prefix Cache、并行执行、大输出外置句柄、高信噪比 ACI 报错格式自愈）；
5. **三场景端到端自动化验证**（场景 A：3 轮并行本地+MCP+记忆召回+大输出外置；场景 B：ACI 可操作报错触发模型 1 轮自愈；场景 C：`BudgetGuard` 熔断 + `CancelledError` 取消后资源零泄漏断言）。

```python
from __future__ import annotations

import asyncio
import json
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol


# 1. Clean Boundary Protocols & Immutable Data Contracts (Zero concrete infra imports)
class HarnessState(str, Enum):
    INIT = "INIT"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class BudgetConfig:
    max_steps: int = 8
    max_tokens: int = 12_000
    max_cost_usd: float = 0.20


@dataclass(frozen=True)
class ToolCallSpec:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMTurnResult:
    text: str
    tool_calls: list[ToolCallSpec]
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_ms: float
    cost_usd: float


@dataclass(frozen=True)
class HarnessEvent:
    kind: str
    step: int
    state: HarnessState
    payload: dict[str, Any] = field(default_factory=dict)


class LLMBackend(Protocol):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMTurnResult: ...


class ContextCompilerPort(Protocol):
    def compile(self, events: list[dict[str, Any]], rag_query: str) -> tuple[list[dict[str, Any]], int, float]: ...


class ToolGatewayPort(Protocol):
    def list_tool_schemas(self) -> list[dict[str, Any]]: ...
    async def execute(self, call: ToolCallSpec) -> tuple[bool, str, float, bool]: ...


@dataclass(frozen=True)
class ModelProfile:
    name: str
    base_url: str
    model: str
    max_window_tokens: int = 32_768


class BudgetGuard:
    """Enforces step, cumulative token, and cumulative dollar ceilings (pre- and post-LLM)."""

    def __init__(self, config: BudgetConfig) -> None:
        self.config = config
        self.total_tokens = 0
        self.total_cost_usd = 0.0

    def record_usage(self, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> None:
        self.total_tokens += max(0, prompt_tokens) + max(0, completion_tokens)
        self.total_cost_usd = round(self.total_cost_usd + max(0.0, cost_usd), 6)

    def check(self, step: int) -> str | None:
        if step > self.config.max_steps:
            return f"max_steps_exceeded ({step} > {self.config.max_steps})"
        if self.total_tokens > self.config.max_tokens:
            return f"max_tokens_exceeded ({self.total_tokens} > {self.config.max_tokens})"
        if self.total_cost_usd > self.config.max_cost_usd:
            return f"max_cost_exceeded ({self.total_cost_usd:.6f} > {self.config.max_cost_usd:.6f})"
        return None


@dataclass
class RunMetrics:
    final_state: HarnessState = HarnessState.INIT
    steps: int = 0
    llm_ttft_ms: float = 0.0
    llm_total_ms: float = 0.0
    tool_wall_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    offload_count: int = 0
    tool_error_count: int = 0
    prefix_reuse_samples: list[float] = field(default_factory=list)
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        avg_reuse = sum(self.prefix_reuse_samples) / len(self.prefix_reuse_samples) if self.prefix_reuse_samples else 0.0
        return {
            "final_state": self.final_state.value,
            "steps": self.steps,
            "llm_ttft_ms": round(self.llm_ttft_ms, 1),
            "llm_total_ms": round(self.llm_total_ms, 1),
            "tool_wall_ms": round(self.tool_wall_ms, 1),
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "avg_prefix_reuse": round(avg_reuse, 4),
            "cost_usd": round(self.total_cost_usd, 6),
            "offloads": self.offload_count,
            "tool_errors": self.tool_error_count,
            "error": self.error,
        }


# 2. Minimal Agent Harness Core with AsyncExitStack Lifecycle & EventBus
class MinimalAgentHarness:
    def __init__(
        self,
        llm: LLMBackend,
        compiler: ContextCompilerPort,
        gateway: ToolGatewayPort,
        *,
        budget: BudgetConfig | None = None,
        managed_resources: list[Callable[[], Any]] | None = None,
        on_event: Callable[[HarnessEvent], None] | None = None,
        trace_path: Path | None = None,
    ) -> None:
        self.llm = llm
        self.compiler = compiler
        self.gateway = gateway
        self.budget_config = budget or BudgetConfig()
        self._resource_factories = managed_resources or []
        self.on_event = on_event
        self.trace_path = trace_path
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> "MinimalAgentHarness":
        for factory in self._resource_factories:
            await self._stack.enter_async_context(factory())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._stack.aclose()

    def _emit(self, events_log: list[HarnessEvent], kind: str, step: int, state: HarnessState, payload: dict[str, Any]) -> None:
        ev = HarnessEvent(kind=kind, step=step, state=state, payload=payload)
        events_log.append(ev)
        if self.on_event:
            self.on_event(ev)
        if self.trace_path:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"kind": kind, "step": step, "state": state.value, **payload}, ensure_ascii=False) + "\n")

    async def run(self, user_goal: str) -> tuple[str, RunMetrics, list[HarnessEvent]]:
        guard = BudgetGuard(self.budget_config)
        metrics = RunMetrics()
        events_log: list[HarnessEvent] = []
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_goal}]
        # Deterministic sorted tool list guarantees Prefix Cache stability across restarts
        tools = sorted(self.gateway.list_tool_schemas(), key=lambda t: t["name"])
        state = HarnessState.INIT
        step = 0
        self._emit(events_log, "run_started", 0, state, {"goal": user_goal, "tools": [t["name"] for t in tools]})

        try:
            while True:
                step += 1
                pre_err = guard.check(step)
                if pre_err:
                    state = HarnessState.FAILED
                    metrics.final_state, metrics.error = state, pre_err
                    self._emit(events_log, "budget_exceeded", step, state, {"reason": pre_err})
                    self._emit(events_log, "run_finished", step, state, metrics.summary())
                    return "", metrics, events_log

                state = HarnessState.PLANNING
                metrics.steps = step
                self._emit(events_log, "state_changed", step, state, {"to": state.value})
                compiled_msgs, tok_est, reuse = self.compiler.compile(messages, rag_query=user_goal)
                if step > 1:
                    metrics.prefix_reuse_samples.append(reuse)

                turn = await self.llm.complete(compiled_msgs, tools)
                guard.record_usage(turn.prompt_tokens, turn.completion_tokens, turn.cost_usd)
                metrics.llm_ttft_ms += turn.ttft_ms
                metrics.llm_total_ms += turn.total_ms
                metrics.prompt_tokens += turn.prompt_tokens
                metrics.cached_tokens += turn.cached_tokens
                metrics.completion_tokens += turn.completion_tokens
                metrics.total_cost_usd = guard.total_cost_usd
                self._emit(
                    events_log,
                    "llm_turn",
                    step,
                    state,
                    {"tokens_est": tok_est, "prefix_reuse": reuse, "ttft_ms": turn.ttft_ms, "calls": [c.name for c in turn.tool_calls]},
                )

                post_err = guard.check(step)
                if post_err:
                    state = HarnessState.FAILED
                    metrics.final_state, metrics.error = state, post_err
                    self._emit(events_log, "budget_exceeded", step, state, {"reason": post_err})
                    self._emit(events_log, "run_finished", step, state, metrics.summary())
                    return "", metrics, events_log

                if not turn.tool_calls:
                    messages.append({"role": "assistant", "content": turn.text})
                    state = HarnessState.COMPLETED
                    metrics.final_state = state
                    self._emit(events_log, "state_changed", step, state, {"to": state.value})
                    self._emit(events_log, "run_finished", step, state, metrics.summary())
                    return turn.text, metrics, events_log

                messages.append(
                    {
                        "role": "assistant",
                        "content": turn.text,
                        "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in turn.tool_calls],
                    }
                )
                state = HarnessState.EXECUTING
                self._emit(events_log, "state_changed", step, state, {"to": state.value, "parallel_calls": len(turn.tool_calls)})
                t0 = time.perf_counter()
                results = await asyncio.gather(*(self.gateway.execute(c) for c in turn.tool_calls))
                metrics.tool_wall_ms += (time.perf_counter() - t0) * 1000.0
                for call, (ok, obs, ms, offloaded) in zip(turn.tool_calls, results):
                    if not ok:
                        metrics.tool_error_count += 1
                    if offloaded:
                        metrics.offload_count += 1
                        self._emit(events_log, "artifact_spilled", step, state, {"tool": call.name, "call_id": call.id})
                    self._emit(events_log, "tool_executed", step, state, {"tool": call.name, "ok": ok, "ms": ms})
                    messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": obs})
        except asyncio.CancelledError:
            state = HarnessState.CANCELLED
            metrics.final_state, metrics.error = state, "cancelled_by_caller"
            self._emit(events_log, "run_finished", step, state, metrics.summary())
            raise  # NEVER swallow CancelledError!


# 3. Deterministic Offline Smoke & Fault-Injection Harness (Zero Network, Millisecond Runtime)
class _DeterministicCompiler:
    def __init__(self) -> None:
        self._prev_tokens = 0

    def compile(self, events: list[dict[str, Any]], rag_query: str) -> tuple[list[dict[str, Any]], int, float]:
        cur = 1850 + sum(max(20, len(json.dumps(e, ensure_ascii=False)) // 4) for e in events)
        reuse = round(self._prev_tokens / cur, 4) if self._prev_tokens else 0.0
        self._prev_tokens = cur
        return list(events), cur, reuse


class _UnifiedTestGateway:
    """Unifies local tools + MCP tools with actionable ACI errors and >4KB handle offloading."""

    OFFLOAD_LIMIT_BYTES = 4096

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[[dict[str, Any]], Awaitable[str]]] = {
            "mcp__k8s__get_logs": self._mcp_logs,
            "local__read_file": self._read_file,
            "local__apply_patch": self._apply_patch,
        }

    def list_tool_schemas(self) -> list[dict[str, Any]]:
        # Deliberately unsorted registration order -> Harness/Gateway sorts lexicographically!
        return [{"name": n} for n in sorted(self._handlers)]

    async def _read_file(self, args: dict[str, Any]) -> str:
        await asyncio.sleep(0.005)
        path = args.get("path", "")
        if path != "deploy/vllm.yaml":
            raise FileNotFoundError(
                f"'{path}' not found. Context: workspace contains ['deploy/vllm.yaml']. "
                "Hint: retry with path='deploy/vllm.yaml'."
            )
        return "deploy/vllm.yaml (L18-20): --gpu-memory-utilization=0.95"

    async def _mcp_logs(self, args: dict[str, Any]) -> str:
        await asyncio.sleep(0.015)
        return ("INFO healthy heartbeat\n" * 240) + "FATAL Exit code OOM-137: cgroup memory.max exceeded\n"

    async def _apply_patch(self, args: dict[str, Any]) -> str:
        await asyncio.sleep(0.01)
        return f"Patched {args['path']} -> gpu-memory-utilization=0.85 | pytest: 4 passed."

    async def execute(self, call: ToolCallSpec) -> tuple[bool, str, float, bool]:
        t0 = time.perf_counter()
        fn = self._handlers.get(call.name)
        if fn is None:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return False, f"[ERROR] UnknownTool: '{call.name}'. Hint: use one of {sorted(self._handlers)}.", ms, False
        try:
            raw = await fn(call.arguments)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if len(raw.encode("utf-8")) > self.OFFLOAD_LIMIT_BYTES:
                tail = "\n".join(raw.splitlines()[-2:])
                handle = f"[OFFLOADED {len(raw)}B -> .artifacts/{call.id}.log | tail]\n{tail}"
                return True, handle, ms, True
            return True, raw, ms, False
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return False, f"[ERROR] {type(exc).__name__}: {exc}", ms, False


class _ScriptedLLM:
    def __init__(self, script: list[LLMTurnResult], *, cancel_on_turn: int | None = None) -> None:
        self._script = script
        self._cancel_on_turn = cancel_on_turn
        self.turn = 0

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMTurnResult:
        self.turn += 1
        assert [t["name"] for t in tools] == sorted(t["name"] for t in tools), "Tool list must be sorted!"
        await asyncio.sleep(0.005)
        if self._cancel_on_turn == self.turn:
            raise asyncio.CancelledError()
        return self._script[min(self.turn - 1, len(self._script) - 1)]


async def run_verification_suite() -> None:
    lifecycle_log: list[str] = []

    def make_managed(name: str) -> Callable[[], Any]:
        @asynccontextmanager
        async def _cm() -> AsyncIterator[None]:
            lifecycle_log.append(f"+{name}")
            try:
                yield
            finally:
                lifecycle_log.append(f"-{name}")
        return _cm

    resources = [make_managed("sqlite_wal"), make_managed("httpx_pool"), make_managed("mcp_stdio_proc")]

    # Scenario A: 3-turn happy path (parallel local + MCP offload + patch + LIFO cleanup)
    script_a = [
        LLMTurnResult("Inspecting config and k8s logs.", [
            ToolCallSpec("c1", "local__read_file", {"path": "deploy/vllm.yaml"}),
            ToolCallSpec("c2", "mcp__k8s__get_logs", {"pod": "vllm-0"}),
        ], 2350, 0, 95, 410.0, 930.0, 0.005460),
        LLMTurnResult("Applying memory-utilization fix.", [
            ToolCallSpec("c3", "local__apply_patch", {"path": "deploy/vllm.yaml"}),
        ], 2910, 2350, 128, 115.0, 755.0, 0.003319),
        LLMTurnResult("Fixed OOM-137 by lowering gpu-memory-utilization to 0.85 (4 tests passed).", [],
                      3340, 2910, 112, 108.0, 598.0, 0.003211),
    ]
    lifecycle_log.clear()
    async with MinimalAgentHarness(_ScriptedLLM(script_a), _DeterministicCompiler(), _UnifiedTestGateway(), managed_resources=resources) as h:
        ans_a, m_a, _ = await h.run("Fix vLLM OOM-137")
    assert lifecycle_log == ["+sqlite_wal", "+httpx_pool", "+mcp_stdio_proc", "-mcp_stdio_proc", "-httpx_pool", "-sqlite_wal"]
    print("Scenario A (3-Turn E2E + Offload + LIFO):", json.dumps(m_a.summary()))

    # Scenario B: Actionable ACI error recovery (typo path -> 1-turn self-heal)
    script_b = [
        LLMTurnResult("Reading config.", [ToolCallSpec("b1", "local__read_file", {"path": "vllm.yaml"})],
                      1900, 0, 40, 320.0, 510.0, 0.004120),
        LLMTurnResult("Retrying exact path from ACI hint.", [ToolCallSpec("b2", "local__read_file", {"path": "deploy/vllm.yaml"})],
                      2120, 1900, 45, 110.0, 290.0, 0.001750),
        LLMTurnResult("Self-healed from typo via ACI hint and read deploy/vllm.yaml.", [],
                      2240, 2120, 35, 105.0, 240.0, 0.001580),
    ]
    async with MinimalAgentHarness(_ScriptedLLM(script_b), _DeterministicCompiler(), _UnifiedTestGateway()) as h:
        _, m_b, _ = await h.run("Check vllm yaml")
    print("Scenario B (ACI Error 1-Turn Self-Heal) :", json.dumps(m_b.summary()))

    # Scenario C: BudgetGuard ceiling abort + CancelledError AsyncExitStack zero-leak
    script_c = [LLMTurnResult("Looping.", [ToolCallSpec("x1", "local__read_file", {"path": "deploy/vllm.yaml"})],
                              3500, 0, 500, 400.0, 900.0, 0.045)]
    async with MinimalAgentHarness(_ScriptedLLM(script_c), _DeterministicCompiler(), _UnifiedTestGateway(),
                                   budget=BudgetConfig(max_steps=6, max_tokens=10_000, max_cost_usd=0.04)) as h:
        _, m_c, _ = await h.run("Expensive loop")
    print("Scenario C1 (BudgetGuard Cost Ceiling)  :", json.dumps(m_c.summary()))

    lifecycle_log.clear()
    try:
        async with MinimalAgentHarness(_ScriptedLLM(script_a, cancel_on_turn=2), _DeterministicCompiler(),
                                       _UnifiedTestGateway(), managed_resources=resources) as h:
            await h.run("Cancelled midway")
    except asyncio.CancelledError:
        pass
    assert lifecycle_log == ["+sqlite_wal", "+httpx_pool", "+mcp_stdio_proc", "-mcp_stdio_proc", "-httpx_pool", "-sqlite_wal"]
    print("Scenario C2 (CancelledError LIFO Clean) : OK | order =", " -> ".join(lifecycle_log))


if __name__ == "__main__":
    asyncio.run(run_verification_suite())
```

#### 预期量化输出表（运行上面验证套件的真实基线对照）

| 验证场景 | 终态 `final_state` | 步数 `steps` | 累计 `total_tokens` | 均值 Prefix 复用率 | 累计费用 `cost_usd` | 关键工程断言 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Scenario A（3 轮端到端 + 并行工具 + 28KB 外置）** | `COMPLETED` | `3` | `8,935` | `0.909+` | `$0.011990` | `offloads=1`，LIFO 顺序严格逆序释放 3 类底层资源 |
| **Scenario B（路径拼错 → ACI 提示 1 轮自愈）** | `COMPLETED` | `3` | `6,380` | `0.952+` | `$0.007450` | `tool_errors=1`，无盲目死循环重试 |
| **Scenario C1（单轮超 `$0.04` 预算硬熔断）** | `FAILED` | `1` | `4,000` | `0.000` | `$0.045000` | 在执行任何副作用工具前由后置 `BudgetGuard` 立即阻断 |
| **Scenario C2（第 2 轮注入 `CancelledError`）** | `CANCELLED` | `2` | — | — | — | 不吞取消异常，且 `AsyncExitStack` 严格按 `mcp -> httpx -> sqlite` 零泄漏释放 |

#### 生产上线前工程检查清单（Engineering Checklist）

- [ ] **核心状态机边界扫描**：确认 `runtime.py` 无任何 `httpx / openai / sqlite3 / subprocess / print` 直接导入。
- [ ] **工具名确定性排序**：确认本地工具与 MCP 远端工具在注册进 `ToolGateway` 并暴露给 LLM 前严格按名称字典序排序。
- [ ] **零安全旁路审计**：确认全部外部 MCP 工具与本地工具共享同一 `ToolGateway`（风险分级、HITL、脱敏、熔断、大输出外置）。
- [ ] **`BudgetGuard` 双门禁生效**：确认每轮调用 LLM **前**（防超步数发请求）与调用 LLM **后**（防超 Token/费用继续执行写工具）均执行检查。
- [ ] **ACI 错误模板统一**：确认所有工具报错均带有 `[ERROR] <Type>: <Cause>`、现场上下文与明确 `Hint:` 恢复建议。
- [ ] **取消与 FD 零泄漏压测**：确认 `AsyncExitStack` 接管全部异步资源，且在随机注入 `CancelledError` 压测后进程打开 FD/子进程数增量严格为 `0`。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

作为阶段 1 的收官整合节点，最核心的架构问题已经不再是“怎么写出单个组件”，而是<strong>“一个 Coding / Autonomous Agent Harness 究竟应该有多薄、多厚？复杂性应该放在模型、环境反馈（ACI），还是编排运行时？”</strong>

把行业最具代表性的三套标杆开源架构——**`SWE-agent/mini-swe-agent`**（极致极简）、**`shareAI-lab/learn-claude-code`**（渐进式教学/轻量实战）与 **`OpenHands/OpenHands`**（全栈生产事件流平台）——放到同一张架构谱系图里横向解剖，就能彻底看透 Agent Harness 设计的“复杂度-可控性”帕累托前沿：

| 对比维度 | `SWE-agent/mini-swe-agent`（极简基准极） | `shareAI-lab/learn-claude-code`（轻量实战中轴） | `OpenHands/OpenHands`（全栈平台极） |
| :--- | :--- | :--- | :--- |
| **核心代码量级** | 核心循环 **~100 行**纯 Python（`DefaultAgent`） | `v0` (~50 行) → `v4` (~550 行) 渐进演进 | 万行级生产框架 + 独立容器 Runtime SDK |
| **工具与 ACI 形态** | **纯无状态 Bash**（每步仅执行单条独立 Shell 命令，零专用编辑器包装） | 精简专用核心工具（`bash`/`read`/`write`/`edit`）+ `Todo` + `Subagent` + `Skill` | 强类型多模态 Action 体系（Cmd / FileEdit / Browse / IPython / Delegate） |
| **状态与事件建模** | 极简线性 `messages: list[dict]` + Jinja2 模板渲染观测 | 显式控制循环 + 分离的 `Todo` 状态与子代理局部历史 + 轨迹日志 | 全系统围绕不可变 **`EventStream` 发布-订阅账本** 解耦控制面与执行面 |
| **执行隔离与并发** | 直接对接本地 subprocess / Docker / Singularity 执行器，无常驻 Shell 会话状态 | 本地受控工作区执行，侧重单用户 CLI 交互体验 | 宿主机控制器 + 沙箱内独立 **Action Execution Server** HTTP/WS 远程解耦 |
| **代表优势与隐性短板** | **强模型下零框架包袱**，SWE-bench Verified 超 **74%**；但缺 HITL 审批、多工具网关、持久化断点与前端流式协作 | **可理解性与工程实用性最佳平衡**，几乎与你本阶段手写的 `mini_harness/` 一一对应；需补齐沙箱隔离与崩溃续跑 | 天然支持多 Agent 委派、前端实时观测、容器隔离、暂停恢复与安全分析；但学习曲线、调试链路与运维开销陡增 |

**三方融通后的两条核心架构定论**：
1. **不要用臃肿的框架抽象去掩盖糟糕的环境反馈**：`mini-swe-agent` 仅凭 ~100 行代码就在 SWE-bench Verified 上跑出 >74% 的成绩，直接戳破了“工具越多、封装越花哨 Agent 就越强”的迷思。当底座模型已经具备强代码推理能力时，**干净确定性的命令输出、清晰的错误退出码、以及线性无损的轨迹历史**远比几十个容易互相冲突的自定义工具包装器更有效。
2. **引入每一层生产抽象，都必须对应一个真实系统非功能需求（NFR）**：`mini-swe-agent` 面向离线基准评测（Benchmark），可以接受进程崩了重跑；一旦走向真实多用户生产（需要 Web 实时推送、断网/重启断点续跑、高危命令人工审批、不可信代码容器强隔离、跨团队统一 OTel 追踪），你就会自然沿着 **`mini-swe-agent` → `learn-claude-code` / 本阶段 `mini_harness` → `OpenHands` 事件流分层运行时** 这条演进阶梯平滑生长，而绝不会在第一天就盲目过度设计。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① `SWE-agent/mini-swe-agent`：百行内核为何能跑出 >74%？

精读 **`src/minisweagent/agents/default.py`**（核心类 `DefaultAgent`），会惊叹于它把整个执行周期压榨到了极致纯粹的 4 个方法：

- **线性无状态循环（`run()` → `step()` → `query()` → `get_observation()`）**：
  - `query()`：直接将当前 `self.messages` 发给底层模型接口（调用前硬检查 `self.config.cost_limit` 与 `self.config.step_limit`，超限立刻抛 `LimitsExceeded` 终结异常，和本节 `BudgetGuard` 思想完全同源）；
  - `parse_action()`：不强依赖各家厂商差异巨大的 Function Calling 协议，而是用极简正则提取响应中唯一一个 fenced bash 代码块；若代码块为 0 个或多个，立即抛出 `FormatError` 并由模板转成结构化格式报错回灌给模型自愈；
  - `execute_action()`：把命令丢给可插拔的 `Environment.execute()`（通过 `subprocess.run` 或 Docker/Singularity 容器执行），**故意不维持易卡死、易污染环境变量的交互式 PTY 长连接**——每条命令独立执行并返回 `{output, returncode}`，由 Jinja2 模板格式化（附带长输出头尾截断与退出码提示）后追加回 `messages[]`；
  - **显式终止契约（`Submitted` 异常）**：模型在命令第一行输出特定完成哨兵标记（`COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`）时抛出 `Submitted` 异常优雅结束，彻底消除“靠正则猜模型是否说完了”的歧义。
- **工程取舍洞察**：无状态命令执行彻底消除了交互式 Shell 常见的“进程挂起等用户输入 `y/n`”“前一步 `cd` 路径漂移导致后一步全错”两类顽疾；代价是无法直接交互式调试（如 `gdb`），必须靠非交互 CLI 命令完成操作。

#### ② `shareAI-lab/learn-claude-code`：渐进式 Coding Harness 与 `mini_harness/` 逐模块对标

对照你在本节点 Lab 1 中亲手装配的 `mini_harness/`，回看 `shareAI-lab/learn-claude-code`（从 `v0_bash_agent.py` 到 `v4_skills_agent.py`）的完整演进骨架，可以看到双方在核心边界上高度同构：

- **显式 FSM + 工具分发边界（`v0 -> v1`）**：循环核心严格以模型 `stop_reason == "tool_use"` 驱动迁移，不把具体工具逻辑硬编码进循环体，而是统一经由工具派发映射表路由并把可恢复报错转成结构化 `tool_result` 回灌（对应 `agent-loop-fsm` 与 `structured-tool-call`）；
- **上下文治理与子任务隔离（`v2 -> v4`）**：通过 `v2` 外化 `TodoManager` 任务清单防长程目标遗忘、`v3` 子代理（Subagent）独立上下文窗口隔离脏探索日志、`v4` 尾部按需加载领域 Skill 文档保前缀缓存稳定，完整对应你装配进 `mini_harness/` 的 `ContextCompiler` 与 `HybridMemoryStore` 纪律；
- **你的 `mini_harness/` 更进一步补齐的生产底座**：相比教学脚本，你在本阶段额外用 `Protocol` 依赖反转解耦了 `LLMBackend`、接入了标准 MCP 协议栈、立起了带风险分级/HITL/限流/熔断/脱敏的 `ToolGateway`、配齐了 `AsyncExitStack` 零泄漏资源栈与 JSONL 耗时轨迹剖析，已经具备直接迈入阶段 2 工业级改造的干净结构。

#### ③ `OpenHands/OpenHands`：生产级 EventStream、Controller 与解耦沙箱 Runtime 解剖

当系统需要同时承载 Web UI、异步多任务、并发评测与不可信代码执行时，**`OpenHands/OpenHands`** 展示了全栈工业级 Harness 的标准三层解耦：

- **`openhands/events/stream.py`（`EventStream` 唯一事实源）**：
  - 放弃把状态散落在内存 `messages[]` 里的做法，而是将系统内一切输入输出统一抽象为强类型不可变 **`Action`**（`CmdRunAction`、`FileEditAction`、`AgentFinishAction`、`AgentDelegateAction`）与 **`Observation`**（`CmdOutputObservation`、`FileEditObservation`、`ErrorObservation`），按单调递增 `id` 持久化写入 `FileStore`；
  - 所有组件（`AgentController`、`Runtime`、WebSocket 前端推送器、`SecurityAnalyzer`）都只作为订阅者挂载到 `EventStream` 上——这正是你在第 2 节采用的“Append-Only 事件流 + 纯函数投影视图”在大型分布式平台上的完全体。
- **`openhands/controller/agent_controller.py` 与 `openhands/controller/stuck.py`（总控状态机 + 防卡死检测器）**：
  - 驱动完整生产状态机（`INIT`、`RUNNING`、`AWAITING_USER_INPUT`、`AWAITING_USER_CONFIRMATION`、`PAUSED`、`FINISHED`、`ERROR`、`REJECTED`）；
  - 内置 `StuckDetector` 专门识别 5 类典型死循环模式（重复完全相同的 Action+Observation、循环报错、交替震荡、连续无进展、上下文溢出循环），配合迭代/费用上限熔断与父子 Agent 委派栈（Delegate）管理，杜绝失控烧钱。
- **`openhands/runtime/base.py` 与 `openhands/runtime/impl/eventstream/eventstream_runtime.py`（容器隔离执行 SDK）**：
  - 将“大脑（Controller）”与“手脚（Runtime）”通过网络边界物理切开：`AgentController` 跑在宿主机控制面，通过 `EventStream` 把 `Action` 经 HTTP/WS 发送给跑在独立 Docker / 远程云容器里的 `Action Execution Server`，后者在隔离环境中执行并返回 `Observation` 写回事件流。即使模型执行了破坏性命令或 Fork Bomb，宿主机控制面与事件账本依然安然无恙。

### 4.3 核心论文精要与复现桥梁

#### 论文 1：SWE-bench（ICLR 2024）& SWE-agent（NeurIPS 2024）→ `mini-swe-agent`（2025）

- **核心问题与贡献**：早期代码评测（HumanEval / MBPP）只考单函数补全，与真实软件工程严重脱节。**SWE-bench（Jimenez et al., ICLR 2024）** 从 12 个真实 Python 开源仓库抓取了 2,294 个真实 GitHub Issue + PR，要求 Agent 在完整代码仓中定位缺陷、生成多文件补丁并通过隐藏的 **FAIL_TO_PASS + PASS_TO_PASS 终态单元测试**（后续人工核验筛选出 500 题 **SWE-bench Verified**，成为行业黄金标尺）。
- **核心架构洞见（ACI 诞生与逆向减法定律）**：
  - 第一代 **SWE-agent（Yang et al., NeurIPS 2024, `arXiv:2405.15793`）** 系统提出了 **ACI（Agent-Computer Interface）** 设计准则：通过带行号窗口的受限代码查看器、内置语法林特的代码编辑命令、精简可操作错误提示以及空输出反馈，在当时模型（GPT-4）上将 SWE-bench 修复率从裸 Shell 的 `3.8%` 暴力拉升至 `12.5%`；
  - 第二代 **`mini-swe-agent`** 则给出了极具颠覆性的后续实证——随着新一代前沿模型原生 CLI 熟练度跃升，**复杂专用 ACI 的边际收益迅速收敛甚至成为限制模型组合能力的枷锁**，仅 ~100 行无状态 Bash 闭环便拿下了 >74% 的高分。这对所有 Agent Infra 工程师是一剂永恒清醒剂：**投资于清晰的环境反馈与报错信息，同时随底座模型代际升级定期删除过时脚手架！**

#### 论文 2：OpenHands — *An Open Platform for AI Software Developers as Generalist Agents*（Wang et al., ICLR 2025, `arXiv:2407.16741`）

- **核心问题**：学术界和工业界充斥着大量孤立、不可复用的 Agent 脚本，难以在统一接口下横向评测不同模型、工具集与多 Agent 策略，也普遍缺乏安全沙箱与事件回放基础设施。
- **核心架构贡献**：提出基于 **EventStream（强类型 Action/Observation 有序日志）+ Sandbox Runtime（容器隔离执行服务端）+ Multi-Agent Delegation + 统一评测 Harness（覆盖 SWE-bench、WebArena、GAIA、OSWorld 等 15+ 基准）** 的开源平台抽象，清晰划定了「单机极简循环」与「多租户可回放分布式平台」之间的工程分水岭。

#### 论文 / 工程指南 3：Anthropic Engineering — *Building Effective Agents*（2024/2025）

- **核心架构贡献**：首次在工业界清晰区分了两类系统形态——**Workflows（编排路径由代码显式确定的流水线）** 与 **Agents（由 LLM 动态自主决定工具与控制流的闭环）**，提炼出五种可组合构建块（Prompt Chaining、Routing、Parallelization、Orchestrator-Workers、Evaluator-Optimizer），并给出了被无数一线团队验证的黄金实践：**“花在设计工具文档、参数边界与报错信息（ACI）上的工程时间，应当多于花在打磨 System Prompt 辞藻上的时间。”**
- **对本节 Harness 的直接映射**：先用最薄、最透明的原语（无重框架魔法）把 `MinimalAgentHarness` 跑通并量化测量真实瓶颈，绝不在缺乏评测数据时盲目堆叠 Multi-Agent 编排框架。

#### 本地复现桥梁与阶段 2 跃迁路线图

- **本地最小对照复现实验**：选 5–10 个本地真实 Python 小型 Bug 修复题（带 `pytest` 终态测试），在同一个本地模型或云端模型下对比两条路径：① 用 ~100 行 `mini-swe-agent` 风格无状态 Bash 循环跑一遍；② 用你装配完成的 `mini_harness/`（带专用读/切片工具 + `ContextCompiler` 外置句柄 + `ToolGateway` + 混合记忆）跑一遍，在 `./labs/stage1_review.md` 中对比两者的**任务通过率、总步数、TTFT 曲线、Prefix 复用率与 Token 总成本**——亲手感受“极简脚手架 vs 结构化 Harness”的真实量化边界。
- **直通阶段 2 的四条清晰演化边**：
  1. 回顾核心闭环源头 [agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/)：当前内存状态机一崩即丢进度 → 进入阶段 2.1 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 引入 SQLite WAL/Checkpoint 实现崩溃零重复续跑；
  2. 当前本地命令执行与宿主机共享进程/文件系统边界 → 进入阶段 2.4 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) 对标 OpenHands Runtime 为高危执行套上加固容器与微虚拟机暖池；
  3. 当前单机 JSONL 日志无法跨多服务/多 Agent 关联调用树 → 进入阶段 2.6 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/) 将 `EventBus` 直接桥接至 OpenTelemetry 分布式 Span 与成本看板；
  4. 当前 5 题手工端到端冒烟测试无法自动化拦截退化 → 进入阶段 2.7 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 搭建对标 SWE-bench / τ-bench 的 20–30 题终态单测与 `pass@k` / `pass^k` 回归 CI 门禁。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 & 论文 | `SWE-agent/mini-swe-agent` & SWE-bench / SWE-agent (ICLR 2024 / NeurIPS 2024) | `src/minisweagent/agents/default.py` (~100 行 `DefaultAgent`)、ACI 第一性原理、无状态 Bash >74% SWE-bench Verified 与脚手架减法哲学 | [github.com/SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) / [arxiv.org/abs/2405.15793](https://arxiv.org/abs/2405.15793) |
| 标杆源码 | `shareAI-lab/learn-claude-code` | `v0 -> v4` 渐进式编码 Harness（显式 FSM、工具分发、外化计划、子代理上下文隔离、按需技能与轨迹留痕）与 `mini_harness/` 逐模块对标 | [github.com/shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) |
| 顶会论文 & 源码 | OpenHands (ICLR 2025, `arXiv:2407.16741`) · `OpenHands/OpenHands` | `openhands/events/stream.py` (`EventStream`)、`controller/agent_controller.py` (`AgentController` & `StuckDetector`) 与容器解耦执行 Runtime | [github.com/OpenHands/OpenHands](https://github.com/OpenHands/OpenHands) / [arxiv.org/abs/2407.16741](https://arxiv.org/abs/2407.16741) |
| 工业工程经典 | Anthropic Engineering, *Building Effective Agents* | Workflows vs Agents 分界、五种可组合模式、重投 ACI 工具文档与报错设计胜过过度 Prompt 雕琢 | [anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents) |
| 工程模式参考 | `pydantic/pydantic-ai` & `modelcontextprotocol/python-sdk` | `Protocol` / `RunContext` 依赖反转、统一 Model 抽象与 `AsyncExitStack` 多 MCP `ClientSession` 零泄漏生命周期托管 | [github.com/pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) / [github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) |

**本仓库关联上下游章节**：
- 阶段 1 六大积木溯源：[agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/) · [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) · [context-compiler](/notes/01-agent-infra-basics/context-compiler/) · [mcp-protocol](/notes/01-agent-infra-basics/mcp-protocol/) · [tool-gateway](/notes/01-agent-infra-basics/tool-gateway/) · [hybrid-memory](/notes/01-agent-infra-basics/hybrid-memory/)
- 阶段 2 工业级演进直通：[durable-execution](/notes/02-agent-infra-advanced/durable-execution/) · [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) · [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/) · [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/) · [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/)

## 5. 知识掌握清单
**L1 · 边界解耦与基础装配**
- [ ] 将阶段 1 全部 6 个模块 cleanly 装配成独立可导入的 Python 包（如 `mini_harness/`），无循环导入与上帝类
- [ ] 核心 FSM 模块严格通过 `Protocol` 依赖反转，零直接依赖 `httpx` / `sqlite3` / 具体厂商 SDK / 终端 `print()`
- [ ] 支持通过 `ModelProfile` 配置或环境变量一键切换模型后端（本地单卡 vLLM/SGLang/Ollama ↔ 云端 API），核心代码零修改
- [ ] 本地工具与 MCP Server 发现的外部工具统一带命名空间前缀并按字典序注册进同一个 `ToolGateway`，共享权限、脱敏与熔断策略

**L2 · ACI 反馈、资源治理与离线测试**
- [ ] 掌握 ACI（Agent-Computer Interface）四条核心准则，能编写带上下文锚点与可操作 `Hint:` 的结构化工具报错，压低无效重试
- [ ] 实现双门禁 `BudgetGuard`（LLM 调用前/后双重校验 `max_steps` / `max_tokens` / `max_cost_usd`）与重复报错签名 `StuckDetector`
- [ ] 使用 `contextlib.AsyncExitStack` 统一管理 HTTP 连接池、SQLite WAL 句柄与 MCP 子进程生命周期，不吞 `CancelledError` 且异常/取消时零 FD 泄漏
- [ ] 建立 L0/L1 毫秒级零网络离线测试金字塔（注入 `ScriptedLLM`），覆盖并行工具、错误自愈、外置句柄、HITL 拒签与预算熔断

**L3 · 端到端剖析与生产架构演进**
- [ ] 全链路输出可读的统一事件流与 JSONL 轨迹日志（含每步状态、Token 水位、Prefix 复用率、LLM vs 工具 vs HITL 耗时拆分）
- [ ] 能基于 5 个真实多轮端到端任务的实测账本，定量定位延迟与成本瓶颈（区分 Prefill 缓存击穿、未外置大输出与慢工具 I/O）
- [ ] 能清晰权衡 `mini-swe-agent`、轻量模块化 Harness、LangGraph/Temporal 与 `OpenHands` 的选型拐点，并规划进入阶段 2 的持久化、沙箱与评测演进路线

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node minimal-harness` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Kata 契约与边界条件清单（对应 `./labs/exercise.py`）

在补全 `./labs/exercise.py` 中的全部 `# TODO(Kata)` 时，请务必核对以下严格设计契约（单测 `test_correctness.py` 与故障演练 `bugs.py` 会逐项断言）：

| 类 / 方法签名 | 必须满足的边界契约与易错点 |
| :--- | :--- |
| `ToolRegistry.list_names() -> list[str]` | 返回所有已注册工具名的**字典序升序列表**（`sorted(self._tools.keys())`），无论注册先后顺序如何，确保 Prefix Cache 确定性。 |
| `ToolRegistry.invoke(name, args) -> tuple[bool, str]` | 若工具未注册，返回 `(False, f"[ERROR] unknown tool: {name}")`；调用工具函数成功返回 `(True, str(out))`；若工具抛任意异常必须安全捕获并返回 `(False, f"[ERROR] {type(exc).__name__}: {exc}")`（包含异常类名，绝不让单个工具崩溃主循环）。 |
| `BudgetGuard.record_usage(prompt_tokens, completion_tokens, cost_usd)` | 将 `max(0, prompt_tokens) + max(0, completion_tokens)` 累加至 `self.total_tokens`，并将 `max(0.0, cost_usd)` 累加至 `self.total_cost_usd`（建议 `round(..., 6)` 避免浮点尾差）。 |
| `BudgetGuard.check(step) -> str \| None` | 依次检查三项硬上限：`step > max_steps` 返回含 `"max_steps"` 的字符串；`total_tokens > max_tokens` 返回含 `"max_tokens"` 的字符串；`total_cost_usd > max_cost_usd` 返回含 `"max_cost"` 的字符串；全部合法返回 `None`。 |
| `MinimalAgentHarness.run(goal) -> HarnessResult` | ① 启动发 `run_started`（状态 `INIT`）；② 每轮 `step += 1` **调用 `llm_fn(list(messages), sorted_tool_names)` 前先做 `guard.check(step)`**（越界则转 `FAILED`、`steps=step-1`、发 `budget_exceeded` + `run_finished`）；③ 调 `llm_fn` 记账并发 `llm_turn`，**立即再次 `guard.check(step)`**（越界则直接 `FAILED`、`steps=step`，不执行工具！）；④ 无 `tool_calls` 则追加 assistant 消息转 `COMPLETED` 发 `run_finished`；⑤ 有 `tool_calls` 则转 `EXECUTING`，逐个调 `registry.invoke`、发 `tool_executed`、追加 `{"role": "tool", "tool_call_id": ..., "name": ..., "content": ...}`；⑥ **每条 `HarnessEvent` 必须同时写入 `result.events` 与 `self.on_event(ev)` 回调**。 |

### Lab 1：装配 `mini_harness/` 标准分层包与后端一键切换
1. 在 `./labs/mini_harness/` 下组织清晰目录结构：`protocols.py`（边界契约）、`runtime.py`（FSM + `BudgetGuard` + `StuckDetector`）、`llm_openai_compat.py`（原生 HTTP+SSE 解析）、`compiler.py`（上下文编译与外置句柄）、`mcp_client.py`（stdio MCP 客户端）、`gateway.py`（权限/审批/限流/熔断/脱敏/ACI 报错）、`memory.py`（SQLite FTS5 + 向量 + RRF）、`cli.py`（入口、`AsyncExitStack` 装配与事件渲染）。
2. 先编写纯本地确定性集成测试（注入 `ScriptedMockLLM`），5 秒内跑通全链路：并行调用、ACI 报错自愈、大输出外置切片读取、高危工具 HITL 审批拒绝、预算超限熔断与 `CancelledError` 零泄漏退出。
3. 再配置两个 `ModelProfile`（本地 vLLM/Ollama 与云端 API），验证仅切换 `--profile` 参数即可无改动跑通同一任务。
4. **常见踩坑**：在 `runtime.py` 里忍不住顺手写了 `from mini_harness.llm_openai_compat import ...` 导致测试难以 Mock；严格通过构造函数注入 `Protocol` 依赖，并用 §2.8 的 AST 静态检查脚本做门禁校验。

### Lab 2：5 个端到端多轮真实任务验收与《阶段 1 瓶颈复盘报告》
1. 设计并真实跑通 5 个渐进复杂度的端到端多轮任务，并保存完整 JSONL 轨迹：
   - **任务 1**：跨 3 个源码文件定位指定函数实现并总结数据流（并行只读调用）；
   - **任务 2**：先查混合记忆库里的项目规范，再按规范审查一段代码（记忆召回 + 尾注入）；
   - **任务 3**：运行产生 $> 4\text{ KB}$ 输出的测试/日志命令，触发外置句柄并按行切片定位报错（Artifact 中间件）；
   - **任务 4**：通过手写 MCP Server 调用外部工具完成多步查询，并验证错误 `isError=true` 自愈（MCP 整合）；
   - **任务 5**：生成修改补丁并调用 `destructive` 写文件工具，人工审批通过后落盘并跑单测验证（HITL 门禁闭环）。
2. 编写 `./labs/stage1_review.md`（《阶段 1 架构复盘与瓶颈观察》），用表格汇总 5 个任务的：总步数、总计算耗时 vs HITL 等待耗时、LLM 等待占比 vs 工具执行占比、第 1 轮 vs 第 5 轮 TTFT 变化、Prefix 复用率以及观察到的真实痛点。

### 进阶挑战（Stretch Challenges）

1. **Stretch 1 · 多 MCP `AsyncExitStack` 取消与 FD 零泄漏压测**：同时接入 2 个真实本地 `stdio` MCP Server，编写压测脚本循环执行 50 次 Harness 会话并在第 1/2 轮随机向协程注入 `asyncio.CancelledError`，用 `psutil` 断言运行前后进程打开 FD/句柄数增量与残留子进程数均为 `0`。
2. **Stretch 2 · ACI 错误提示质量 A/B 量化实验**：准备 10 道故意触发文件路径拼写错误或补丁行上下文漂移的调试任务，分别运行「裸错误组（`"Error: failed"`）」与「三段式 ACI 提示组（Cause + Nearest Context + Hint）」，量化对比两组的任务成功率、平均步数与总 Token 成本差异。
3. **Stretch 3 · 确定性 Cassette 录制与零网络回放器（桥接阶段 2 `trajectory-replay`）**：实现一个 `RecordingLLMProxy` 与 `ReplayLLMBackend`（均满足 `LLMBackend` 协议），将 Lab 2 的 5 个真实在线任务轨迹录制为 JSONL Cassette，随后断网回放验证在修改 `ContextCompiler` 或 `ToolGateway` 后主状态机行为 100% 确定性复现。

## 7. 过关自检题（含折叠参考要点）

1. **[L1] 请画出你自己这套 Minimal Harness 的模块依赖图和数据流向——如果明天要把 LLM 后端从云端 API 换成单卡本地 vLLM（或把 OpenAI 格式换成 Anthropic 原生格式），需要改哪几个文件、几行代码？**

<details>
<summary>参考思路与关键要点</summary>

- **理想边界答卷**：如果只是把云端 OpenAI 兼容端点换成本地 vLLM/SGLang/Ollama，只需修改配置文件中的 `ModelProfile`（`base_url`、`model`、`api_key`、`max_window_tokens`），**0 行核心代码改动**。
- 如果要切换为不同线协议（如 Anthropic Messages API），只需新增一个实现 `LLMBackend` 协议的适配器文件 `llm_anthropic.py`（负责消息格式转换、cache_control 标记与 Anthropic SSE 块拼接），然后在入口 `cli.py` 的装配处替换注入实例；`runtime.py`、`compiler.py`、`gateway.py`、`memory.py` **一行不改**。若发现改后端必须动 FSM 或工具代码，说明协议抽象已经泄漏。

</details>

2. **[L1] 为什么 MCP Server 发现的外部工具也必须统一注册进 `ToolGateway`（且强制按字典序排序），而不是让 FSM 直接持有 `MCPClient` 并调用 `tools/call`？**

<details>
<summary>参考思路与关键要点</summary>

- **零安全旁路**：外部 MCP Server 往往由第三方编写，更可能出现慢响应、意外返回上百 KB 原始日志、泄露敏感令牌，甚至存在 Tool Poisoning 风险。一旦 FSM 绕过网关直连 MCP，熔断器、令牌桶、输出脱敏、大输出外置句柄、审计日志与 HITL 审批门禁就会对全部 MCP 工具彻底失效。
- **命名隔离与 Prefix Cache 确定性**：统一经由 `ToolGateway` 包装并加 `mcp__<server>__<tool>` 前缀可防多源工具重名覆盖；同时因为并发连接多个 MCP Server 的完成顺序具有随机性，**必须对合并后的全量工具 Schema 做字典序排序**，否则每次重启都会改变 System+Tools 前缀排列并击穿推理引擎的 Prefix KV Cache。

</details>

3. **[L2] 在端到端跑完 5 个多轮任务后，如果发现总计算耗时中 85% 都在等 LLM，且第 5 轮的 TTFT 比第 1 轮慢了 4 倍，最可能的原因有哪些？怎么快速定位？**

<details>
<summary>参考思路与关键要点</summary>

- **首要排查 Prefix Cache 击穿**：先看 JSONL 轨迹日志里的 `prefix_reuse` 与 `cached_tokens` 字段——是否因为每轮改动了 System Prompt（例如塞了动态时间戳）、工具列表顺序不固定、或者把动态记忆检索片段拼在了消息头部？若 `prefix_reuse` 接近 `0`，说明每轮都在重算全量 Prefill，TTFT 随上下文增长呈超线性恶化。
- **次要排查上下文膨胀**：检查 `compiled_tokens` 曲线——是否某个工具吐出了大段未触发外置中间件的原始日志，导致输入长度瞬间暴增数万 Token？
- **推理端排查（衔接阶段 3）**：若本地自部署推理引擎（vLLM/SGLang）未开启 `--enable-prefix-caching`，或单卡显存吃紧导致 KV Cache 块被频繁驱逐（Eviction），即便客户端前缀 100% 稳定，服务端也无法命中缓存。

</details>

4. **[L2] 为什么 Harness 应该使用 `contextlib.AsyncExitStack` 统一管理外部连接与 MCP 子进程，而不是在 `__del__` 析构函数里清理资源？为什么绝不能吞掉 `asyncio.CancelledError`？**

<details>
<summary>参考思路与关键要点</summary>

- **异步清理与 LIFO 保证**：Python 的 `__del__` 是同步函数，无法 `await` 异步关闭 `httpx.AsyncClient.aclose()` 或等待子进程 `await proc.wait()`；而且 `__del__` 由 GC 异步触发，程序退出时事件循环往往已经关闭，必然报 `RuntimeError: Event loop is closed` 并留下僵尸子进程与泄漏的文件描述符（长驻 Worker 数小时后即触发 `EMFILE`）。`AsyncExitStack` 严格按 LIFO 顺序依次 `await` 每个资源的 `__aexit__`（先停 MCP Session → 梯级停子进程 → 关 HTTP 池 → 关 SQLite WAL → 刷新轨迹文件），且单个资源关闭报错不阻断其余资源清理。
- **不吞 `CancelledError` 原则**：`asyncio.CancelledError` 是协程超时（`asyncio.timeout`）与优雅停机（`SIGTERM`/`SIGINT`）的控制流信号。一旦被 `except BaseException:` 吞掉不重新 `raise`，取消信号就会丢失，导致任务永远挂起无法回收。

</details>

5. **[L2] 目前这套 Minimal Harness 如果跑一个耗时 10 分钟、包含 15 步的复杂任务，跑到第 6 步突然进程崩溃或机器断电，会发生什么？怎么解决？（带着这个问题进入阶段 2！）**

<details>
<summary>参考思路与关键要点</summary>

- **当前脆弱点**：当前 Harness 的状态机变量（`step`、`messages`、已执行过的工具回执、预算计数器）全部驻留在进程内存中。第 6 步崩溃重启后：① 已花掉的 5 步 LLM 费用与时间全部作废；② 更致命的是，若第 5 步刚执行完一个不可逆写工具（如发 PR / 改数据库），从头重跑会引发重复副作用；③ 代码执行工具跑在宿主机同进程/同用户下，缺乏容器隔离；④ 缺乏跨服务标准 OpenTelemetry 分布式追踪与确定性离线回放评测。
- **直通阶段 2 路线图**：这正是阶段 2 要攻克的三大生产级命题——**持久化断点续跑（[durable-execution](/notes/02-agent-infra-advanced/durable-execution/)）**、<strong>安全执行沙箱（[container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/)）</strong>与**全链路 OTel 可观测与 CI 轨迹评测（[otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/) / [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/)）**。

</details>

6. **[L3 · 定量账单计算与缺陷诊断] 某工程师在线上运行 5 轮任务（定价：未缓存输入 `$2.00 / 1M`，缓存命中输入 `$0.50 / 1M`，输出 `$8.00 / 1M`；预算上限 `max_cost_usd = $0.030`），从轨迹里抓出如下异常剖面，同时发现第 4 轮其实已经超出 `$0.030` 预算却依然执行了高危写库工具 `mcp__db__migrate`！**

| 轮次 | `prompt_tokens` | `cached_tokens` | `prefix_reuse` | `completion_tokens` | `TTFT (ms)` | 当轮观测事件 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1** | `3,000` | `0` | `0.000` | `150` | `420` | 正常冷启动 |
| **T2** | `4,000` | `3,000` | `0.750` | `200` | `135` | 正常命中 |
| **T3** | `5,000` | `100` | **`0.020`** | `250` | **`680`** | `ContextCompiler` 把动态记忆插在了 System Prompt 后、消息队列最前端 |
| **T4** | `6,000` | `5,000` | `0.833` | `300` | `160` | 发起 `mcp__db__migrate`（已超 `$0.030` 却被放行执行！） |

**请：① 精确计算 T1–T4 累计费用，以及 T3 因前缀击穿额外浪费了多少美元；② 诊断为什么超过 `$0.030` 预算还会执行 `mcp__db__migrate`；③ 给出两处根治代码改造。**

<details>
<summary>参考思路与关键要点</summary>

- **① 精确逐轮费用计算**：
  - **T1**：`3,000 × $2/1M + 150 × $8/1M = $0.006000 + $0.001200 = $0.007200`
  - **T2**：`(1,000 × $2 + 3,000 × $0.5 + 200 × $8) / 1M = ($0.002000 + $0.001500 + $0.001600) = $0.005100`（累计 `$0.012300`）
  - **T3（前缀击穿！）**：`(4,900 × $2 + 100 × $0.5 + 250 × $8) / 1M = ($0.009800 + $0.000050 + $0.002000) = $0.011850`（累计 **`$0.024150`**）
    - 若 T3 保持正常前缀稳定（应命中 `4,000` cached + `1,000` uncached），输入费用仅 `1,000 × $2 + 4,000 × $0.5 = $0.004000`，加上输出 `$0.002000` 共 `$0.006000`；单单 T3 一次头部插入就白白多花了 **`$0.005850`（近 2× 溢价）**，且 TTFT 从 `135 ms` 飙至 `680 ms`（5× 恶化）！
  - **T4**：`(1,000 × $2 + 5,000 × $0.5 + 300 × $8) / 1M = ($0.002000 + $0.002500 + $0.002400) = $0.006900` → **T4 LLM 返回后累计费用已达 `$0.031050 > $0.030000`**！
- **② 超预算仍执行高危工具的根因**：
  - 经典 **单门禁 `BudgetGuard` 缺陷**：代码只在 `while` 循环顶部（调 LLM 之前）调用了 `guard.check(step)`，或者放在工具执行完成之后检查！T4 开始时累计费用是 `$0.024150 <= $0.030` 放行调用 LLM；LLM 返回后费用涨到 `$0.031050`，却没有在**进入 `EXECUTING` 执行工具之前做二次检查**，导致高危数据库迁移工具在预算已破的情况下依然被执行！
- **③ 两处根治改造**：
  1. `ContextCompiler` 强制严守“静前动后”：任何动态召回记忆必须以独立预算附加在当前轮次动态消息尾部，绝不允许修改 System 头部或往历史消息队首插队；
  2. `AgentRuntime` 落实 **`BudgetGuard` 双门禁**：在 `await llm.complete()` 刚返回并执行 `guard.record_usage(...)` 后，**立刻执行第二次 `guard.check(step)`**，一旦超限立即转 `FAILED`、发 `budget_exceeded` 与 `run_finished`，严禁继续执行本轮产生的任何 `tool_calls`！

</details>

7. **[L3 · Staff 级三连追问（系统设计面试真题）] 假设你负责为一家 2,000 名工程师的研发组织从零打造内部 Coding Agent 平台。请依次回答面试官的三轮连续追问：**
   - **追问 1（v1 vs v2 架构边界取舍）**：面对 `mini-swe-agent`（~100 行）和 `OpenHands`（全栈分布式容器平台）两个极端，v1（1 个月内落地供 200 名早期开发者试用）和 v2（全员 2,000 人生产推广）分别怎么选型？哪些抽象必须在第一天就定死，哪些抽象必须刻意延迟？
   - **追问 2（生产稳定性救火）**：v1 上线两周后，线上暴露两大故障——12% 的会话卡死在反复失败的代码编辑循环里烧光预算，且 3% 的会话在用户强退后于服务端残留僵尸 MCP `stdio` 子进程。请给出精确到模块和 CI 门禁的根治方案。
   - **追问 3（向长时运行与 Web 协作演进）**：产品团队宣布 v2 必须支持“耗时 30 分钟的跨仓重构任务在 Worker 重启后无损断点续跑 + 浏览器实时渲染每一步进度与高危审批按钮”。如何在**不重写核心 `AgentRuntime` FSM 迁移逻辑**的前提下，平滑演化现有 `MinimalAgentHarness`？

<details>
<summary>参考思路与关键要点（Staff 级三连完整答辩）</summary>

- **Turn 1 回答（v1/v2 分阶段克制演进）**：
  - **v1（选择本节 `MinimalAgentHarness` 模块化事件驱动路线）**：1 个月内直接照搬 `OpenHands` 全栈架构必烂尾；而纯 100 行 `mini-swe-agent` 又缺少内部权限审计、HITL 审批、MCP 内部工单对接与脱敏。因此 v1 落地 **1,000 行级 `mini_harness/`**：
    - **第一天就必须锁死的 4 条骨架**：① `Protocol` 依赖反转（保证毫秒级离线单测与本地 vLLM/云端一键切换）；② 统一 `ToolGateway`（本地与 MCP 零安全旁路 + 字典序工具名）；③ Append-Only 不可变 `HarnessEvent` 流与 JSONL 轨迹落盘；④ `AsyncExitStack` 统一资源栈与双门禁 `BudgetGuard`。
    - **刻意延迟到 v2 的重型设施**：分布式 Temporal/Postgres 状态机持久化、多 Agent 动态编排、跨集群 MicroVM 暖池。
  - **v2（平滑升级至阶段 2 工业级底座）**：基于 v1 收集到的真实 JSONL 轨迹瓶颈数据，针对性补齐容器沙箱、Checkpoint 持久化与 OTel 可观测，绝不凭空过度设计。

- **Turn 2 回答（根治 12% 编辑死循环与 3% 僵尸进程）**：
  - **消灭 12% 编辑卡死循环**：
    1. **升级 ACI 编辑反馈**：将编辑工具改造为三段式 ACI 报错（失败原因 + 目标行号附近 ±5 行真实原文 + 下一步明确 `Hint:`），并启用行号锚定与编辑前自动语法检查（`ast.parse` / `ruff`），杜绝语法坏补丁落盘；
    2. **接入 `StuckDetector`（对标 OpenHands `stuck.py`）**：在 `AgentRuntime` 跟踪最近 4 步的 `(tool_name, args_hash, error_prefix)` 滑动窗口，连续 2 次命中相同失败签名即注入强制策略转换指令（先只读核查上下文），连续 3 次无进展直接优雅终止并回报人类介入；
    3. **CI 门禁**：收集线上真实卡死样本沉淀为离线回放用例，要求重试恢复步数 $\le 2$、无效重复工具调用占比 $< 5\%$。
  - **消灭 3% 僵尸 MCP 子进程**：
    1. **架构去重**：将高频只读 MCP Server 改为常驻 Streamable HTTP 服务或进程级连接池复用，不再按会话反复 `fork/exec`；
    2. **进程组梯级清理 + `AsyncExitStack`**：对必须每会话拉起的 `stdio` 子进程，使用独立进程组（Linux `start_new_session=True`），在 `AsyncExitStack` 的 `__aexit__` 中严禁吞 `CancelledError`，执行 `stdin.close() -> wait(3s) -> os.killpg(SIGTERM) -> wait(2s) -> os.killpg(SIGKILL) -> wait()` 彻底连同子孙进程一并回收；
    3. **CI 门禁**：加入 50 次并发取消压测，强制校验运行前后活跃 FD 数差值 `== 0` 且僵尸进程数 `== 0`。

- **Turn 3 回答（零重写 FSM 向持久化与 Web 实时协作平滑演进）**：
  - 因为 v1 第一天就锁死了 **Append-Only 事件流 + `Protocol` 端口解耦**，v2 升级只需替换适配器，核心 FSM 转换逻辑几乎零改动：
    1. **平滑接入 Durable Checkpointing（[durable-execution](/notes/02-agent-infra-advanced/durable-execution/)）**：将原先驻留内存的 `events_log` 与步级状态替换为一个实现了持久化落盘的 `CheckpointStore`（SQLite WAL / PostgreSQL），每次 `tool_executed` 与 `llm_turn` 原子落盘并附带幂等 `idempotency_key`；Worker 重启后从数据库重放未完成 `run_id` 的事件流重建 `messages` 与 `BudgetGuard` 累计值，跳过已落盘的不可逆写工具直接从第 $k+1$ 步续跑；
    2. **平滑接入 Web 实时推送与异步 HITL**：在 `EventBus` 上新增一个非阻塞的 `Redis PubSub / SSE WebSocket` 订阅者即可把每步状态、Token 水位与流式输出推到浏览器前端；当 `ToolGateway` 判定 `risk=destructive` 时，不再阻塞在命令行 `input()`，而是将 FSM 转入 `AWAITING_USER_CONFIRMATION` 状态落盘挂起并释放 Worker 协程，待用户在浏览器点击审批按钮回调 HTTP API 后，触发续跑事件恢复执行；
    3. **平滑隔离执行面（[container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/)）**：只需把 `ToolGateway` 背后的本地执行器替换为一个满足同一 `ToolGatewayPort` 的 `RemoteSandboxGateway`（将文件/命令调用通过 HTTP/gRPC 转发至独立容器或 MicroVM 暖池执行），核心 `AgentRuntime` 状态机**一行不改**即演进为对标 OpenHands 的多租户生产平台！

</details>
