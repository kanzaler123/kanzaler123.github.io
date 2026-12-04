---
id: agent-loop-fsm
title: Agent 循环与状态机
titleEn: Agent Loop & State Machine
stage: 核心闭环层
stageEn: Core Loop
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [python-asyncio]
status: todo
deliverable: 不依赖框架手写显式状态机 ReAct 循环，支持步数/超时/死循环熔断与流式事件回调
---

# Agent 循环与状态机

> **核心定位**：不同 Agent 框架的控制流实现各有取舍——既可以是极简的 `while` 工具循环（如 `mini-swe-agent`），也可以是消息驱动的 Actor 模型（如 OpenHands `EventStream`）或超步工作流图（如 LangGraph Pregel、`pydantic-graph`）。本节选择用<strong>显式有限状态机（Explicit FSM）</strong>作为工程建模范式来亲手实现控制内核，原因在于它能以最小抽象复杂度，把「上下文编译 → 推理决策 → 行动执行 → 观测归档 → 状态迁移」边界彻底显式化，从而用确定性系统工程驯服概率型大模型的超时、取消泄漏、死循环烧钱与后续断点续跑。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把大模型“边想边调工具”的过程，从容易失控烧钱的裸 `while True`，变成每个阶段都有明确路标、限速牌和紧急刹车闸的交通控制系统。
- **生活类比**：把实习生派去修电表却只说“修好为止”，他可能对着一把打不开的锁反复拧 50 次；显式状态机就像给他一张带打卡格与止损红线的工单（`接单 → 查表 → 拧螺丝 → 看读数 → 完工/上报`），同一把锁拧 3 次打不开、超时 10 分钟或领料费超预算就强制停手并上报，绝不原地死磕。
- **极简可跑玩具（16 行体验“为什么需要状态机 + 死循环刹车”）**：

```python
state, step, recent = "INIT", 0, []
fake_llm = lambda s: ("read", "missing.cfg") if s < 5 else ("done", "ok")

while step < 8:
    step += 1
    state = "THINKING"
    action, arg = fake_llm(step)
    if action == "done":
        state = "COMPLETED"; break
    state = "ACTING"
    recent.append(f"{action}:{arg}")
    if len(recent) >= 3 and len(set(recent[-3:])) == 1:
        state = "FAILED (spin_loop_breaker)"; break
    state = "OBSERVING"  # 模拟把工具报错回灌给下一轮
print(f"终态={state}, 实际步数={step}, 最近调用={recent}")
```

- **进入本节前记住这 3 个词**：
  1. **显式状态机（Explicit FSM）**：把“正在编译上下文 / 正在等模型 / 正在跑工具 / 正在写观测 / 已失败 / 已取消”变成明确枚举的状态变量与合法迁移表，而不是藏在多层 `if` 和递归调用栈里。
  2. **死循环熔断（Spin-Loop Breaker）**：对工具调用做规范化签名并在滑动窗口内统计重复次数，连续多次用等价参数撞同一个错时先警告、再果断刹车，止住二次方飙升的 Token 账单。
  3. **可恢复观测（Observation）**：普通工具报错（文件不存在、SQL 语法错、单次超时）不要直接让整个进程崩溃，而是打包成结构化文本喂回模型，让它下一轮自己改参数自愈。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 编号 | 常见认知误区（Myth） | 生产工程现实（Reality） |
| :--- | :--- | :--- |
| **误区 1** | **“Agent Loop 不就是一个 20 行 `while True` 调大模型嘛，挂个框架黑盒包起来就行。”** | 20 行 `while True` 只能跑通本地 Demo；一上生产，**流式 UI 渲染、SSE 断连取消、并发工具超时、账单熔断、OTel 链路追踪、进程重启断点续跑** 6 个正交需求会瞬间把隐式循环撕成意大利面。黑盒框架更危险——一旦出现死循环或前缀缓存失效，你连 Prompt 实际发了什么字节都看不到。 |
| **误区 2** | **“只要把 `max_steps` 设成 25 或 50 就绝对安全，不会烧钱。”** | `max_steps` 只是粗糙的步数兜底，**挡不住二次方 Token 爆炸**。每轮历史上下文都会被重新 Prefill，当 $L_0=4{,}000, \overline{\Delta L}=1{,}500$ 时，1 个跑满 25 步的死循环就会吃掉 **55 万输入 Token（单次浪费约 \$1.65）**；若线上 300 个并发用户同时撞上一个失效的 403 工具，一夜之间就能烧光 **\$500+**。必须叠加「Token/USD 硬预算 + 规范化死循环熔断 + 工具输出截断」。 |
| **误区 3** | **“工具报错要么直接 `raise` 中止省事，要么在最外层写 `except BaseException:` 兜底永不崩溃。”** | 两个极端都是生产灾难：直接 `raise` 会把「文件名拼错、SQL 少写引号」这类模型 1 轮就能自愈的可恢复错误变成 500 故障，端到端成功率暴跌 30%–50%；而写 `except BaseException:` 更致命——在 Python 3.11+ 中 `asyncio.CancelledError` 继承自 `BaseException`，吞掉它会导致用户点“停止”后后端依然空转烧钱、堆积数千条僵尸连接。 |

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

大语言模型本质上是一个**无状态的单步条件概率采样器** $y_t \sim P_\theta(\cdot \mid x_t)$——它既没有持久化程序计数器（PC），也没有操作系统意义上的资源配额和中断信号。把无状态模型塞进多轮环境交互闭环时，如果不构建确定性的 **Agent Runtime Control Plane（控制平面）**，生产环境会集中爆发五类系统级故障：

1. **二次方输入 Token 成本与 Prefill 延迟雪崩**：
   - 在多轮循环中，每一轮推理都必须把完整的历史对话与工具返回重新送入模型的 Prefill 阶段。设初始 System Prompt + Tool Schema + User Query 共占 $L_0$ 个 Token，每步新增净长度为 $\overline{\Delta L} = \overline{O_k} + \overline{R_k}$（模型输出 + 工具观测）。在未命中 Prefix Cache 时，跑满 $N$ 步的总输入 Token 为：

     $$
     T_{\text{in}}(N) = N L_0 + \frac{N(N-1)}{2}\overline{\Delta L}
     $$

   - 成本不仅随步数呈 $O(N^2)$ 扩张，Prefill 计算量（FLOPs）与 KV Cache 显存占用同样线性叠加，导致**第 15 步的首字延迟（TTFT）往往是第 1 步的 4×–8×**。一次无护栏的 25 步失控任务就能轻易消耗 **550K 输入 Token（仅输入账单就达 \$1.65）**；在高并发多租户场景下，一个下游 API 抖动即可触发账单雪崩。
2. **重复调用死循环（Spin Loop）与伪变化死循环**：
   - 当某个工具返回模糊文本（如 `"Error: request failed"`、`"File not found"`）或持久性鉴权错误（HTTP 403）时，模型缺乏「放弃策略」的先验，极易以完全相同的参数连续重试 10–30 轮。
   - 更隐蔽的是**伪变化死循环（Pseudo-Variation Spin Loop）**：模型第 1 轮传 `{"path": "a.yaml", "mode": "r"}`，第 2 轮传 `{"mode": "r", "path": "a.yaml"}`（JSON 键序互换），或微调无关的 `limit`/`offset` 参数却反复撞上同一个 `PermissionDenied`。如果循环检测只靠朴素的 `str(args)` 或只比对工具名，防护会彻底失效。
3. **孤儿协程、连接池枯竭与僵尸子进程泄漏**：
   - Web 应用中用户随时会点击「停止生成」或直接关闭浏览器标签页，网关层随即取消对应的请求协程。如果 Agent Loop 内部用裸 `asyncio.create_task()` 派发工具、未用 `asyncio.TaskGroup` 托管生命周期，或在 `try/except` 中错误捕获了 `BaseException`，正在读流式响应的 `httpx` TCP 连接和后台跑 `bash`/`pytest` 的子进程会继续空转，数小时内耗尽文件描述符（`EMFILE: too many open files`）和容器内存。
4. **错误语义混叠导致「脆弱崩溃」或「盲目重试」**：
   - 没有显式错误分流机制的系统，要么把 `FileNotFoundError` 当致命异常直接炸掉整个会话，要么把 `HTTP 401 Invalid API Key` 或 `ContextLengthExceeded` 当普通 Observation 喂回模型——结果模型在已经不可恢复的死胡同里继续空转消耗配额。
5. **隐式调用栈黑盒不可观测、无法审批与续跑**：
   - 把循环藏在多层递归或耦合 `print()` / WebSocket `send()` 的大函数里，一旦产品提出“在第 4 步执行危险工具前暂停等待人工点击 Approve”、“给每步打 OpenTelemetry Span”、“Pod 被 K8s 驱逐后从第 6 步断点续跑”，整个控制流只能推倒重写。

下面两张架构图分别给出了显式 FSM 的**完整状态迁移拓扑**与**Runtime 控制平面解耦流水线**：

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> COMPILING : "allocate run_id, budget & history"
    COMPILING --> THINKING : "compiled prompt & tool schema ready"
    THINKING --> COMPLETED : "stop_reason == end_turn"
    THINKING --> ACTING : "stop_reason == tool_calls"
    THINKING --> FAILED : "fatal API / token or USD budget exceeded"
    ACTING --> OBSERVING : "all TaskGroup tools done or timed out"
    ACTING --> FAILED : "spin-loop hard abort or fatal tool error"
    OBSERVING --> COMPILING : "step < max_steps & guardrails pass"
    OBSERVING --> FAILED : "max_steps exceeded or error-signature loop"
    INIT --> ABORTED : "CancelledError"
    COMPILING --> ABORTED : "CancelledError"
    THINKING --> ABORTED : "CancelledError"
    ACTING --> ABORTED : "CancelledError"
    OBSERVING --> ABORTED : "CancelledError"
    COMPLETED --> [*]
    FAILED --> [*]
    ABORTED --> [*]
```

```mermaid
flowchart LR
    U["User Request + Cancel Token"] --> FSM["Explicit FSM Engine (AsyncIterator Event Stream)"]
    subgraph ControlLoop ["Deterministic Harness Control Plane"]
        FSM --> C["1. Context Compiler (Budget & Wrap-up Hook)"]
        C --> T["2. LLM Step Caller (Step Timeout + USD Ledger)"]
        T --> G{"3. Pre-Act Guardrails (Spin-Loop & Policy)"}
        G -->|"Pass"| A["4. TaskGroup Tool Dispatcher (Tool Timeout)"]
        G -->|"Trip Breaker"| F["Terminal: FAILED"]
        A --> O["5. Observation Normalizer (Recoverable vs Fatal)"]
        O -->|"Next Step"| C
    end
    FSM -.->|"Immutable Event Stream"| S1["CLI Renderer"]
    FSM -.->|"Immutable Event Stream"| S2["FastAPI SSE / WS"]
    FSM -.->|"Immutable Event Stream"| S3["JSONL Trajectory Store"]
    FSM -.->|"Immutable Event Stream"| S4["OTel Span Exporter"]
```

---

## 2. 核心原理深挖

### 2.1 Workflow 与 Agent 的工程边界

Anthropic 在 *Building Effective Agents* 中给出了至今最具指导价值的架构分水岭：**Workflow（工作流）是由确定性代码编排 LLM 与工具；Agent（自主智能体）是由 LLM 在运行时动态决定下一步调用什么工具以及何时停止。**

从系统工程角度看，这本质上是<strong>确定性控制流（Deterministic Control Flow）</strong>与<strong>概率性控制流（Stochastic Control Flow）</strong>的权衡：如果任务的步骤图（DAG）在开发期已经完全可知，强行把控制权让渡给 LLM 自主循环，等价于把确定性 `if/for` 语句替换成单次延迟 1.5s、每次收费 \$0.01 且有 2% 概率走错分支的随机路由器。

| 编排形态 | 控制权归属 | 步数与成本上界 | 延迟方差（P99/P50） | 调试与确定性 | 典型生产场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prompt Chaining（串行链）** | 100% 确定性代码 | 严格固定 $K$ 步 | 极低（1.2×–1.5×） | 极高，每段可独立做黄金集单测 | 合同抽取 → 规则校验 → 结构化入库 |
| **Routing（路由分发）** | 轻量分类器 + 代码 | 固定 2 步 | 极低（1.3×） | 高，分支边界清晰可审计 | 客服意图分流、简单/复杂模型级联降本 |
| **Parallelization（并行扇出）** | 确定性代码扇出/归约 | 固定 $K$ 路并发 | 受最慢分支决定 | 高，各子任务互不干扰 | 多维度代码安全审计、多数投票评审 |
| **Orchestrator-Worker** | 规划模型拆解 + 代码并发调度 | 受限于子任务数上限 | 中等（2×–3×） | 中，规划层概率、执行层确定 | 已知边界的多文件代码重构、多源研报汇总 |
| **Evaluator-Optimizer** | 代码驱动“生成-评估”闭环 | 严格上限（如最多 3 轮） | 中等（2×–4×） | 中高，依赖明确验收标准 | SQL/代码生成 + 编译器/测试反馈自修正 |
| **Autonomous Agent FSM** | 模型自主决策循环 | **无天然上界，必须加五维护栏** | **极高（5×–15×）** | 低，强依赖事件轨迹回放与 Eval | 开放式故障根因排查、未知代码库 Debug、端到端编码 |

**三条判别准则**：只要满足以下任意两条——① 工具调用顺序无法提前枚举；② 下一步行动强依赖上一步环境的未知输出（如翻查报错日志才能决定下一步读哪个文件）；③ 业务容忍 3–10 倍的成本与延迟方差——才应启用 Autonomous Agent FSM；否则优先使用确定性 Workflow。

### 2.2 显式 FSM 合法迁移矩阵与事件流（Event Stream）解耦

将控制流抽象为显式 FSM 时，绝不能只把状态写成注释或散落的字符串，而必须在代码层维护<strong>强制校验的合法迁移矩阵（Legal Transition Matrix）</strong>与**单向不可变事件流（Immutable Event Stream）**。

#### 1. 八状态合法迁移矩阵与状态不变量

| 当前状态（From） | 允许迁移的目标状态（Allowed To） | 迁移触发条件（Guard） | 禁止非法跃迁示例与原因 |
| :--- | :--- | :--- | :--- |
| **`INIT`** | `COMPILING`, `FAILED`, `ABORTED` | 完成 `run_id`、预算账本、初始 `history` 装配 | 禁止直跳 `ACTING`（尚未推理）或 `COMPLETED` |
| **`COMPILING`** | `THINKING`, `FAILED`, `ABORTED` | `ContextCompiler` 完成裁剪、缓存锚点对齐与收尾提示注入 | 禁止直跳 `OBSERVING`（未发模型请求） |
| **`THINKING`** | `ACTING`, `COMPLETED`, `FAILED`, `ABORTED` | `stop_reason == "tool_calls"` → `ACTING`；`end_turn` → `COMPLETED` | 禁止直跳 `COMPILING`（遗漏终态或工具结果） |
| **`ACTING`** | `OBSERVING`, `FAILED`, `ABORTED` | 死循环检查通过且 `TaskGroup` 全部工具完成/超时 → `OBSERVING` | 禁止跳过 `OBSERVING` 直接 `THINKING`（会丢失 `tool` 消息导致下一轮 HTTP 400） |
| **`OBSERVING`** | `COMPILING`, `FAILED`, `ABORTED` | 观测归档完成、错误指纹未熔断且 `step < max_steps` → `COMPILING` | 禁止直接 `COMPLETED`（必须再经模型基于观测做最终归纳） |
| **`COMPLETED`** | `∅`（吸收终态） | 终态不可再迁移 | 任何后续迁移立即抛 `IllegalStateTransitionError` |
| **`FAILED`** | `∅`（吸收终态） | 终态不可再迁移 | 防止熔断后因异常捕获不当继续幽灵步进 |
| **`ABORTED`** | `∅`（吸收终态） | 终态不可再迁移 | 保证取消后绝对不再发起任何 LLM 或工具调用 |

在每次调用 `transition(new_phase)` 时强制校验 `new_phase in ALLOWED_TRANSITIONS[current_phase]`，能把「忘记追加 `tool` 观测就进入下一轮」、「失败后漏写 `return` 导致多跑一步」等隐蔽控制流 Bug 在第一时间暴露为确定性异常。

#### 2. 不可变事件流协议（`AsyncIterator[AgentEvent]`）与展示层彻底解耦

生产级 Runtime 严禁在状态机内部调用 `print()`、操作 `WebSocket` 或直接写数据库。控制内核的唯一对外输出契约应当是**强类型、单调递增序号的异步事件流 `AsyncIterator[AgentEvent]`**：

- **事件信封结构**：`AgentEvent(seq, kind, step, phase, payload, ts)`，全部声明为 `@dataclass(frozen=True)`（不可变值对象），确保多个下游消费者并发读取时零数据竞争。
- **核心事件类型**：`run_started`、`phase_changed`、`llm_delta` / `llm_response`、`tool_started` / `tool_finished`、`guardrail_triggered`、`run_finished`。
- **一源多汇的消费者解耦**：
  - **CLI 渲染器**：消费 `phase_changed` 和 `llm_delta` 打印终端进度条与流式文字；
  - **FastAPI SSE 网关**：将每个事件序列化为 `event: <kind>\ndata: <json>\n\n` 推送前端，并在客户端断连时立即取消上游迭代器；
  - **JSONL 离线轨迹落盘器**：逐事件追加写入对象存储/WAL，为后续离线回放（[trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/)）与 Eval 评测提供唯一真实数据源；
  - **OpenTelemetry 追踪器**：遇到 `THINKING` 开 LLM Span，遇到 `ACTING` 开子 Tool Span（衔接 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/)）。

### 2.3 五维生产护栏体系与二次方成本数学模型

#### 1. 精确成本方程：无缓存 vs Prefix Cache 命中 vs 缓存失效率

设初始 Prompt（System + Tool Schema + User Query）为 $L_0$ Tokens，第 $k$ 步模型输出 $O_k$ Tokens，工具返回观测 $R_k$ Tokens，记单步历史净增量 $\Delta L_k = O_k + R_k$。

- **情形 A：无 Prefix Cache（或动态修改 System Prompt 导致每步缓存全失效）**
  第 $t$ 步的输入 Token 长度为 $L_t = L_0 + \sum_{k=1}^{t-1} \Delta L_k$，跑满 $N$ 步的累计输入 Token 为：

  $$
  T_{\text{in}}^{\text{nocache}}(N) = \sum_{t=1}^{N} \left( L_0 + \sum_{k=1}^{t-1} \Delta L_k \right) = N L_0 + \sum_{k=1}^{N-1} (N - k)\Delta L_k \approx N L_0 + \frac{N(N-1)}{2}\overline{\Delta L}
  $$

  设输入单价为 $p_{\text{in}}$，输出单价为 $p_{\text{out}}$（典型生产模型输出单价是输入的 **3×–5×**，如 \$3.00/M vs \$15.00/M），总费用为：

  $$
  \text{Cost}^{\text{nocache}}(N) = p_{\text{in}} \cdot T_{\text{in}}^{\text{nocache}}(N) + p_{\text{out}} \sum_{t=1}^{N} O_t
  $$

- **情形 B：前缀严格稳定，命中 Prompt Prefix Cache（缓存读折扣率 $\alpha \in [0.10, 0.25]$）**
  第 1 步全价写入 $L_0$；第 $t \ge 2$ 步时，前 $t-1$ 步累计的历史前缀 $L_{t-1}$ 命中缓存（按 $\alpha p_{\text{in}}$ 计费），仅本轮新增增量 $\Delta L_{t-1}$ 按全价 $p_{\text{in}}$ 计费：

  $$
  \text{Cost}_{\text{in}}^{\text{cached}}(N) = p_{\text{in}} \left[ L_0 + \sum_{k=1}^{N-1}\Delta L_k \right] + \alpha p_{\text{in}} \sum_{t=2}^{N} \left( L_0 + \sum_{k=1}^{t-2} \Delta L_k \right)
  $$

  **关键工程洞察**：即便命中 90% 折扣的 Prefix Cache（$\alpha = 0.1$），**只要循环不收敛，缓存读项依然是 $O(N^2)$ 阶增长**！更糟的是，如果开发者顺手在 System Prompt 顶部写入了 `Current timestamp: 2026-12-04 19:25:01`，每一步前缀哈希都会变动，整条链路瞬间退化回情形 A（费用暴涨 5×–8×）——这也是下一阶段 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 严守「前缀不可变性」的核心原因。

#### 2. 生产级五维护栏设计

任何面向真实用户的自主 Agent FSM 必须**同时**部署以下五道正交护栏，缺一不可：

1. **步数硬上限（`max_steps`）+ 倒数第 1 步优雅收尾（Graceful Wrap-Up Prompt）**：
   - 传统硬熔断在 `step > max_steps` 时直接返回冷冰冰的 `FAILED`，白白丢弃前面 7 步已经查到的 90% 线索。
   - **生产最佳实践**：当 `step == max_steps`（最后一步）时，在 `COMPILING` 阶段向本次请求的临时上下文末尾注入一条高优先级系统指令（`"[SYSTEM BUDGET]: Final step reached. Do NOT call tools; synthesize your best partial answer and remaining gaps now."`）并在 API 参数中禁用工具（`tool_choice="none"`）。这样既严格守住步数上限，又把超时任务的“可用交付率”提升 40%–60%。
2. **三层嵌套超时模型（Three-Tier Timeout Hierarchy）**：
   - **L1 单次工具超时（`tool_timeout_s`，如 3–15s）**：仅约束单个外部工具执行，超时不杀主循环，转为可恢复 `TOOL_TIMEOUT` Observation 回灌模型（提示缩小查询范围或换工具）。
   - **L2 单步 LLM 超时（`step_ttft_timeout_s` + `step_timeout_s`，如首字 10s / 总计 45s）**：防推理服务卡死在长尾排队或僵尸 TCP 连接上；对瞬时超时可按指数退避重试 1–2 次，彻底失败则转 `FAILED`。
   - **L3 全局墙钟预算（`wall_clock_budget_s`，如 90–300s）**：使用外层 `async with asyncio.timeout(cfg.wall_clock_budget_s):` 兜底整个 Run，确保任何慢工具组合都无法拖垮网关连接 SLA。
3. **双轨 Token + 美元（USD）硬预算账本（`BudgetLedger`）**：
   - 绝不能只限制 `max_total_tokens`：因为推理模型（如 o3 / DeepSeek-R1 / Claude Extended Thinking）的输出 Token 单价通常是缓存输入 Token 的 **20×–50×**。必须在每步 `THINKING` 结束后分别累加 `uncached_prompt_tokens`、`cached_tokens`、`completion_tokens` 并实时折算 `cost_usd`，任一指标超阈值立刻迁移至 `FAILED`。
4. **滑动窗口规范化签名死循环熔断器（Sliding-Window Canonical-Signature Breaker）**：
   - **第一维度：调用签名（Call Signature）**：对每次工具调用的参数执行递归键排序 + 无多余空格的规范化 JSON 序列化，再取 SHA-256 前缀：`sig = f"{name}#{sha256(json.dumps(args, sort_keys=True, separators=(',', ':'))[:12]}"`。这样无论 LLM 把键序怎么颠倒（`{"a":1,"b":2}` vs `{"b":2,"a":1}`），都能 100% 精准碰撞。
   - **第二维度：错误签名（Error Signature）**：额外追踪滑动窗口内的 `(tool_name, error_class)` 频次。如果模型每次都换一个参数（如先后读 `/etc/a`、`/etc/b`、`/etc/c`）却连续 3 次撞上同一个 `PermissionError` 或 `HTTP 403`，调用签名虽不同，错误签名仍会果断熔断！
   - **分级干预（Tiered Warn → Abort）**：首次重复（`count == 2`）在 Observation 末尾追加 `[SYSTEM WARNING]: Identical tool call repeated; change parameters or stop.`，给模型一次“幡然醒悟”的机会；若再次撞线（`count >= 3`），**在真正派发工具之前**直接硬熔断迁移至 `FAILED`，绝不浪费第 3 次外部工具调用与第 4 轮 LLM 推理。
5. **可恢复观测 vs 致命错误分流矩阵**：

| 错误来源与典型案例 | 分类 | Runtime 正确动作 | 误判后果 |
| :--- | :--- | :--- | :--- |
| 文件不存在（`FileNotFoundError`）、SQL 语法错、工具参数 JSON 校验失败、工具单次超时（`TOOL_TIMEOUT`）、未知工具名 | **可恢复错误（Recoverable）** | 捕获 `Exception`，格式化为含错误类型 + 修复建议的 `[ERROR]` Observation 写入 `history` | 若直接中断，Agent 丧失多步探索与自愈能力 |
| API 鉴权失败（HTTP 401）、账号余额不足（402）、不可逆权限拒绝（持续 403）、模型上下文物理硬溢出且压缩失败 | **致命错误（Fatal）** | 立即迁移至 `FAILED` 并上报告警，**绝不回灌模型重试** | 回灌模型会导致在死胡同里空烧数十轮账单 |
| 步数上限 / Token 或 USD 预算超限 / 死循环硬熔断 | **护栏终止（Guardrail Fatal）** | 发射 `guardrail_triggered` 事件后迁移至 `FAILED` | 放任不管将触发成本雪崩与 SLA 崩盘 |
| 外部任务取消（`asyncio.CancelledError`）、进程 `SIGTERM` | **外部中断（Abort）** | 清理连接与子进程，发射 `ABORTED` 事件并 **`raise` 重新抛出** | 吞掉取消信号会造出大量孤儿协程与僵尸进程 |

### 2.4 Python 3.11+ 结构化并发、`TaskGroup` 与优雅取消传播

现代 Agent 单步经常同时输出多个并行的只读工具调用（如同时读取 3 个配置文件或并发检索 4 个文档）。在 Python 3.11+ 的 `asyncio` 生态中，并发工具派发与取消治理有三条不可违背的铁律：

1. **严守 `Exception` vs `BaseException` 继承边界**：
   ```text
   BaseException
    ├── SystemExit
    ├── KeyboardInterrupt
    ├── GeneratorExit          <-- 异步生成器被 aclose() 关闭时抛出
    ├── asyncio.CancelledError <-- Python 3.8+ 起不再继承自 Exception!
    └── Exception              <-- 所有业务/工具异常（ValueError, TimeoutError, OSError...）
   ```
   工具执行器的兜底异常捕获**只能写 `except Exception as exc:`**。绝对禁止写 `except BaseException:` 或裸 `except:`，否则当上游网关因用户断开 SSE 而调用 `task.cancel()` 时，`CancelledError` 会被误捕获并伪装成一条 `"TOOL_ERROR (CancelledError)"` 喂回大模型，导致一个本该死掉的任务继续发起下一轮 HTTP 请求！
2. **用 `asyncio.TaskGroup` 替代裸 `create_task()` 与 `gather()`**：
   - `asyncio.create_task()` 派发出的后台任务如果没有显式保存引用并在 `finally` 中逐个 `cancel() + await`，一旦外层超时或被取消，子任务就会变成无人看管的<strong>孤儿协程（Orphan Task）</strong>继续在事件循环里消耗句柄。
   - `asyncio.gather(..., return_exceptions=True)` 在外层取消或部分失败时默认不会自动等待兄弟任务清理干净。
   - Python 3.11+ 的 **`async with asyncio.TaskGroup() as tg:`** 实现了真正的**结构化并发（Structured Concurrency）**：所有子工具协程严格绑定在 `async with` 词法作用域内——当外层 `CancelledError` 抵达时，`TaskGroup` 自动向组内所有在途工具协程广播取消信号，并**阻塞等待每一个子协程执行完自己的 `finally` 资源释放块**（关闭 `httpx.AsyncClient` 流、向子进程发 `SIGKILL`），保证退出作用域那一刻**孤儿任务数量严格等于 0**。
3. **异步生成器清理与 `finally` 防坑**：
   - 当调用方提前 `break` 出 `async for ev in run_agent_fsm(...):` 时，Python 运行时会在生成器挂起处抛入 `GeneratorExit`（同样继承自 `BaseException`）。
   - **严禁在 `finally` 块中执行 `return` 语句**（Python 会静默吞掉正在传播的 `CancelledError`！）；若必须在 `except asyncio.CancelledError:` 中输出最终 `ABORTED` 事件或刷新审计日志，完成后**必须紧跟 `raise`** 将取消信号完整向上传递。

---

### 2.5 全过程手算 / 逐帧推演（Worked Numerical / Trace Walkthrough）

为了彻底建立对「二次方成本爆炸」和「规范化签名死循环熔断」的定量直觉，下面我们设定一组贴近真实生产环境的计费与负载基准，逐帧手算三种运行轨迹的完整状态迁移与美元账单。

#### 统一实验基准（Claude 3.5/3.7 Sonnet 生产档位）
- **模型单价**：未缓存输入 \$3.00 / 1M tokens；命中 Prefix Cache 输入 \$0.30 / 1M tokens（90% 折扣）；输出 \$15.00 / 1M tokens。
- **上下文参数**：初始 Prompt（System + 12 个 Tool Schema + User Query）$L_0 = 4{,}000$ tokens；每轮模型输出 $O_k = 300$ tokens，工具返回观测 $R_k = 1{,}200$ tokens，故单步历史净增量 $\Delta L = O_k + R_k = 1{,}500$ tokens。
- **第 $t$ 步输入长度公式**：$L_t = 4{,}000 + 1{,}500 \times (t - 1)$。

#### 逐帧 6 步推演：场景 A（健康 5 步根因排查）vs 场景 B（无护栏死循环）vs 场景 C（带 FSM 分级熔断）

| Step $t$ | 场景 C：带 FSM 熔断的死循环逐帧迁移与签名 | 本步输入 $L_t$ | 本步输出 $O_t$ | 累计输入 $\sum L_i$ | 本步费用（无缓存） | 累计费用（无缓存） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Step 1** | `INIT→COMPILING→THINKING→ACTING→OBSERVING`<br>调 `read_file({"path":"prod.yaml","mode":"r"})` → `sig = read_file#9a4f2c1b0e3d`（窗内计数 **1**）→ `FileNotFoundError` 转 Observation | 4,000 | 300 | 4,000 | \$0.0165 | **\$0.0165** |
| **Step 2** | `COMPILING→THINKING→ACTING→OBSERVING`<br>模型颠倒键序调 `read_file({"mode":"r","path":"prod.yaml"})` → **规范化哈希完全碰撞** `read_file#9a4f2c1b0e3d`（窗内计数 **2 == warn**）→ Observation 末尾追加 `[SYSTEM WARNING]` | 5,500 | 300 | 9,500 | \$0.0210 | **\$0.0375** |
| **Step 3** | `COMPILING→THINKING→ACTING→FAILED`<br>模型忽略警告第 3 次调用 `read_file#9a4f2c1b0e3d`（窗内计数 **3 >= abort**）→ **派发工具前硬熔断！**（场景 C 至此安全终止） | 7,000 | 300 | **16,500** | \$0.0255 | **\$0.0630** |
| **Step 4** | *(仅健康任务 A 或无护栏 B 继续)*<br>A 正常读取下一服务日志；B 继续原地撞墙重试 | 8,500 | 300 | 25,000 | \$0.0300 | \$0.0930 |
| **Step 5** | *(A 在本步 `stop_reason=end_turn → COMPLETED` 完工；B 继续空转)* | 10,000 | 300 | **35,000** | \$0.0345 | **\$0.1275** |
| **Step 6** | *(仅无护栏 B 继续雪崩式重试，每步输入单价继续爬坡)* | 11,500 | 300 | 46,500 | \$0.0390 | \$0.1665 |

#### 终局账单定量对比（手算验证）

1. **健康 5 步根因排查任务（$N = 5$）**：
   - 累计输入 Token：$T_{\text{in}}(5) = 5 \times 4{,}000 + \frac{5 \times 4}{2} \times 1{,}500 = 20{,}000 + 15{,}000 = \mathbf{35{,}000}$ tokens（\$0.1050）
   - 累计输出 Token：$T_{\text{out}}(5) = 5 \times 300 = 1{,}500$ tokens（\$0.0225）
   - 总费用：**\$0.1275**。
2. **无护栏 25 步死循环（$N = 25$，无缓存命中）**：
   - 累计输入 Token：$T_{\text{in}}(25) = 25 \times 4{,}000 + \frac{25 \times 24}{2} \times 1{,}500 = 100{,}000 + 450{,}000 = \mathbf{550{,}000}$ tokens → **仅输入 Token 就浪费 \$1.6500！**
   - 累计输出 Token：$T_{\text{out}}(25) = 25 \times 300 = 7{,}500$ tokens（\$0.1125）
   - 单次卡死请求总浪费：**\$1.7625**（是健康任务的 **13.8×**！注意历史重放部分 $450{,}000$ tokens 占了总输入的 **81.8%**）。
   - *即便开启 90% 折扣 Prefix Cache*：25 步仍有 40K 未缓存写入（\$0.1200）+ 510K 缓存读取（\$0.1530）+ 输出（\$0.1125）= **\$0.3855**，依然是带熔断 FSM 的 **6.1×**！
3. **带显式 FSM 分级熔断（Warn@2 → Abort@3）**：
   - 累计输入仅 **16,500 tokens**（\$0.0495），总费用仅 **\$0.0630**。
   - **相比 25 步无护栏死循环：直降 97.0% 输入 Token，节省 96.4% 总费用（单请求省下 \$1.6995）**！

---

### 2.6 生产架构选型决策树与定量对比

面对一个新业务需求，到底应该用最简 Prompt Chain、确定性 Router、Orchestrator-Worker，还是完整的 Autonomous FSM？请按以下决策树逐级晋升，**绝不越级引入不必要的自主性**：

```mermaid
flowchart TD
    Start["New LLM Task Requirement"] --> Q1{"Are execution steps fully known in advance?"}
    Q1 -->|"Yes"| Q2{"Do independent subtasks need parallel execution?"}
    Q2 -->|"Yes"| P["Parallelization Workflow (Fan-out / Reduce)"]
    Q2 -->|"No"| Q3{"Does input route to distinct specialized pipelines?"}
    Q3 -->|"Yes"| R["Routing Workflow (Classifier + Branch)"]
    Q3 -->|"No"| C["Prompt Chaining (Deterministic Linear Pipeline)"]
    Q1 -->|"No (Dynamic Exploration)"| Q4{"Can a planner enumerate subtasks up front?"}
    Q4 -->|"Yes"| OW["Orchestrator-Worker (Bounded Subtask Pool)"]
    Q4 -->|"No (Open-ended Debug / Multi-hop Env Feedback)"| Q5{"Need crash recovery or multi-hour HITL pause?"}
    Q5 -->|"No (Short Session < 5 min)"| FSM["In-Memory Explicit FSM (AsyncIterator + 5 Guardrails)"]
    Q5 -->|"Yes (Long-running / Enterprise SLA)"| DFSM["Durable Explicit FSM (Checkpointer / Temporal / LangGraph)"]
```

| 架构方案 | 典型 P50 / P99 延迟 | 单次任务成本方差 | 必须配置的护栏维度 | 工程落地与测试复杂度 | 典型推荐场景 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Prompt Chaining** | 2s / 3.5s | 极低（±15%） | 单步超时 + 输出 Schema 校验 | 低（1–2 天上线） | 票据抽取、文章翻译润色、合规审核流水线 |
| **Routing + Branch** | 1.8s / 3.2s | 低（±25%） | 路由兜底分支 + 单步超时 | 低（2–3 天上线） | 客服工单分流、模型大小路由降本 |
| **Orchestrator-Worker** | 8s / 22s | 中（2×–3×） | 最大子任务数 + `TaskGroup` 并发限流 | 中（1–2 周） | 多文件 PR 审查、并行竞品调研报告 |
| **In-Memory Explicit FSM** | 10s / 60s | 高（5×–15×） | **五维全套护栏（步数/三层超时/USD/死循环/取消）** | 中高（2–3 周） | 交互式编程助手、实时告警诊断、CLI 运维 Agent |
| **Durable Explicit FSM** | 30s / 数小时 | 高（需租户级配额） | 五维护栏 + WAL 持久化 + 幂等工具键 | 高（4+ 周） | 跨审批流财务对账、无人值守异步 SRE 修复 Agent |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：工具返回模糊 403 文本引发通宵重试死循环，单晚烧掉 \$480

- **① 事故现象与日志**：
  凌晨 02:14，财务侧 OpenAI/Anthropic 用量告警触发——日消费额度在 4 小时内暴涨 **\$480**，远超平时日均 \$35。排查网关日志发现总请求数仅上升 12%，但平均单次 Agent 会话耗时从 18s 飙升至 210s，且约 270 个离线巡检任务全部以 `max_steps=30` 失败收场：
  ```text
  [02:14:03] run_id=r_98f1 step=14 tool=fetch_billing_metrics status=ok content="Error: access failed, please verify request and try again."
  [02:14:11] run_id=r_98f1 step=15 tool=fetch_billing_metrics status=ok content="Error: access failed, please verify request and try again."
  [02:14:20] run_id=r_98f1 step=16 tool=fetch_billing_metrics status=ok content="Error: access failed, please verify request and try again."
  ```
- **② 底层根因链**：
  1. 凌晨 00:00 下游指标平台的内部 Service Token 过期，接口持续返回 `HTTP 403 Forbidden`；
  2. 工具封装层把 HTTP 403 吞掉并翻译成了一句极其模糊的 `"Error: access failed, please verify request and try again."` 返回给大模型，且标记为普通观测；
  3. 模型听从了 `"try again"` 的字面诱导，反复微调时间窗口参数（`window="1h"` → `"2h"` → `"3h"`）连续重试 30 轮，避开了只查完全相同参数的旧版循环检测，又因为系统未配置 `max_cost_usd` 硬预算，270 个定时巡检作业每条跑满 30 步、各自烧掉约 \$1.78！
- **③ 一线诊断命令 / 检测脚本**：
  快速扫描线上 JSONL 事件轨迹，定位高成本异常 Run 与重复工具错误热点：
  ```python
  import json
  from collections import Counter
  from pathlib import Path

  # 扫描轨迹目录，找出步数 >= 15 或同工具连续报错的异常 Run
  tool_err_hotspots = Counter()
  for p in Path("/var/log/agent-traces").glob("*.jsonl"):
      events = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
      steps = max((e.get("step", 0) for e in events), default=0)
      if steps >= 15:
          for e in events:
              if e.get("kind") == "tool_finished" and e["payload"].get("status") != "ok":
                  tool_err_hotspots[(e["payload"]["tool"], e["payload"]["status"])] += 1
  print("Top runaway tool error hotspots:", tool_err_hotspots.most_common(10))
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **错误语义分层**：工具网关层严格区分 `FatalToolError`（HTTP 401/403 鉴权失效、配额耗尽）与 `RecoverableToolError`，前者直接终结 FSM 至 `FAILED`；严禁在错误文本中写诱导模型死磕的 `"please try again"`。
  - **双维度熔断 + 美元硬顶**：`SpinLoopDetector` 新增 `(tool_name, error_class)` 错误指纹窗口，同时给每类定时作业配置 `max_cost_usd=0.30` 与租户级每小时熔断额度。
  - **CI 门禁**：在自动化测试集中加入「持续返回 403 且模型每轮微调参数」的对抗用例，断言 Run 必须在 3 步内以 `repeated_error_spin_loop` 或 `fatal_auth_error` 终止且费用 `< $0.08`。

#### 事故 2：裸 `except BaseException:` 吞掉取消信号 + 未关闭 `TaskGroup`，用户点击停止后泄漏 2,000 条僵尸 HTTP SSE 流

- **① 事故现象与日志**：
  某线上 Coding Agent 发布热修复 6 小时后，API 网关集群内存持续锯齿状攀升直至触发 OOM 重启，监控显示活跃 `asyncio` Task 数高达 **2,140**（正常峰值仅 120），宿主机报错 `OSError: [Errno 24] Too many open files`。同时大模型计费账单比前端「实际完成对话数」高出 35%。
- **② 底层根因链**：
  1. 研发在工具调度封装处为了“绝对不让工具把主循环搞崩”，将 `except Exception:` 改成了 `except BaseException as e:`；
  2. 同时在并发派发多工具时使用了裸 `asyncio.create_task()` 并未绑定 `TaskGroup`；
  3. 每当用户看到模型跑偏点击前端「Stop」按钮或刷新页面时，FastAPI 关闭 SSE 生成器并向协程注入 `asyncio.CancelledError`——结果该信号被内层 `except BaseException:` 一把吞掉，包装成 `"TOOL_ERROR (CancelledError)"` 回灌给大模型，让前端已经消失的幽灵会话在后台继续跑完剩下的 12 步，同时把上游 `httpx` 流式连接和子进程全部泄漏为僵尸任务！
- **③ 一线诊断命令 / 线上探针**：
  通过管理端点或调试信号转储当前事件循环存活协程栈，立即可见大量本应已结束的幽灵任务：
  ```python
  import asyncio
  from collections import Counter

  # 线上调试探针：按协程函数名统计未结束的 asyncio Task，定位孤儿泄漏点
  active = Counter(t.get_coro().__qualname__ for t in asyncio.all_tasks() if not t.done())
  for name, count in active.most_common(10):
      print(f"{count:5d} | {name}")
  ```
  配合 Linux 宿主机检查泄漏的 TCP 句柄与僵尸子进程：
  ```bash
  ss -tanp | grep python | awk '{print $1}' | sort | uniq -c
  lsof -p <worker_pid> | grep -E "TCP|PIPE" | wc -l
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - 全仓静态规则（Ruff `BLE001` / 自定义 AST Lint）**严禁业务代码捕获 `BaseException`**，除顶层取消埋点块外一律只捕 `except Exception:`，且顶层 `except asyncio.CancelledError:` 必须以 `raise` 结尾。
  - 所有并发工具派发强制迁移至 `async with asyncio.TaskGroup() as tg:`，所有 HTTP 客户端和子进程强制套用 `async with`。
  - **CI 门禁**：保留并强制运行「在 `ACTING` 中途 `task.cancel()`」测试，严格断言 `ABORTED` 事件发射、子协程 `finally` 清理标志为 `True`、且结束后剩余活跃非主任务数 `== 0`。

#### 事故 3：非确定性 `str(dict)` 指纹导致死循环检测形同虚设

- **① 事故现象与日志**：
  某数据库运维 Agent 线上出现多次 20 步死循环（触发 `max_steps` 才停），团队明明上线了 `spin_limit=3` 却一条 `spin_loop_detected` 告警都没打出来。翻看原始轨迹发现模型在相邻两轮交替输出：
  ```json
  // Step 4:
  {"name": "query_metrics", "arguments": {"cluster": "prod-us", "metric": "cpu_p99", "window": "5m"}}
  // Step 5:
  {"name": "query_metrics", "arguments": {"window": "5m", "cluster": "prod-us", "metric": "cpu_p99"}}
  // Step 6:
  {"name": "query_metrics", "arguments": {"cluster": "prod-us", "metric": "cpu_p99", "window": "5m"}}
  ```
- **② 底层根因链**：
  1. Python 3.7+ 字典保持**插入顺序**，因此 `str(args_step4)` 与 `str(args_step5)` 生成了两个完全不同的字符串！
  2. 旧版循环检测器直接把 `f"{call.name}:{str(call.arguments)}"` 放进连续判重变量 `last_sig` 里比对——模型只要每两步交替一下 JSON 键顺序（现代模型在非 0 temperature 下极常见！），连续判重计数就永远在 `1 → 1 → 1` 之间横跳，完美穿透防线。
- **③ 一线诊断脚本**：
  对历史轨迹批量回放规范化哈希，立刻量化有多少“漏网死循环”：
  ```python
  import json

  a = {"cluster": "prod-us", "metric": "cpu_p99", "window": "5m"}
  b = {"window": "5m", "cluster": "prod-us", "metric": "cpu_p99"}
  print("naive str equal:", str(a) == str(b))  # False!
  canon = lambda d: json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
  print("canonical equal:", canon(a) == canon(b))  # True!
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - 将「仅比对相邻上一步」升级为 **滑动窗口（`deque(maxlen=8)`）+ 递归 `sort_keys=True` 规范化 JSON SHA-256 签名**，同时顺手解决 `A → B → A → B` 双步乒乓死循环（Ping-Pong Loop）！
  - **CI 门禁**：将“深层嵌套字典键序互换”与“A-B-A-B 交替乒乓调用”写入 `test_fsm_guardrails.py` 必跑回归用例。

---

## 3. 工程实战与最小可运行代码

### 3.1 反面教材：生产中高频踩坑的 Naive Loop（4 处致命缺陷）

```python
# 反面教材（切勿用于生产）：演示裸 while True 循环的 4 类典型系统缺陷
async def naive_buggy_agent(query: str, llm_call, tool_runner) -> str:
    history = [{"role": "user", "content": query}]
    last_sig = ""
    while True:  # [缺陷 1] 无步数上限、无墙钟超时、无 USD/Token 硬预算
        resp = await llm_call(history)
        if not resp.tool_calls:
            print("FINAL:", resp.text)  # [缺陷 2] 展示 I/O 硬耦合进控制循环，无法做 SSE/OTel
            return resp.text
        history.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
        for c in resp.tool_calls:
            sig = f"{c.name}:{str(c.arguments)}"  # [缺陷 3] 未 sort_keys，键序变化与 A-B 乒乓直接绕过
            if sig == last_sig:
                raise RuntimeError("loop")
            last_sig = sig
            try:
                out = await tool_runner(c)
            except BaseException as exc:  # [缺陷 4] 致命！吞掉 asyncio.CancelledError 造出孤儿协程！
                out = f"err: {exc}"
            history.append({"role": "tool", "content": out})
```

### 3.2 生产级零依赖实现：显式 FSM + 五维护栏 + `TaskGroup` 并发 + 5 场景自验套件

下面这份代码仅依赖 Python 3.11+ 标准库（零第三方框架），完整实现了合法状态迁移矩阵、不可变事件流、双轨 Token+USD 账本、倒数第 1 步优雅收尾提示、调用+错误双维度规范化滑动窗口死循环检测、`asyncio.TaskGroup` 并发工具派发与零泄漏取消传播，并自带 5 组确定性验证场景（可直接保存为 `fsm_runtime.py` 运行）：

```python
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable


class AgentPhase(str, Enum):
    INIT = "INIT"
    COMPILING = "COMPILING"
    THINKING = "THINKING"
    ACTING = "ACTING"
    OBSERVING = "OBSERVING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"


ALLOWED_TRANSITIONS: dict[AgentPhase, set[AgentPhase]] = {
    AgentPhase.INIT: {AgentPhase.COMPILING, AgentPhase.FAILED, AgentPhase.ABORTED},
    AgentPhase.COMPILING: {AgentPhase.THINKING, AgentPhase.FAILED, AgentPhase.ABORTED},
    AgentPhase.THINKING: {AgentPhase.ACTING, AgentPhase.COMPLETED, AgentPhase.FAILED, AgentPhase.ABORTED},
    AgentPhase.ACTING: {AgentPhase.OBSERVING, AgentPhase.FAILED, AgentPhase.ABORTED},
    AgentPhase.OBSERVING: {AgentPhase.COMPILING, AgentPhase.FAILED, AgentPhase.ABORTED},
    AgentPhase.COMPLETED: set(),
    AgentPhase.FAILED: set(),
    AgentPhase.ABORTED: set(),
}


class IllegalStateTransitionError(RuntimeError):
    """Raised if code attempts a transition outside ALLOWED_TRANSITIONS."""


@dataclass(frozen=True)
class AgentEvent:
    seq: int
    kind: str
    step: int
    phase: AgentPhase
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0


@dataclass
class RunConfig:
    max_steps: int = 8
    step_timeout_s: float = 5.0
    tool_timeout_s: float = 0.25
    wall_clock_budget_s: float = 15.0
    max_total_tokens: int = 64_000
    max_cost_usd: float = 0.50
    input_price_per_m: float = 3.00
    cached_input_price_per_m: float = 0.30
    output_price_per_m: float = 15.00
    loop_window: int = 8
    loop_warn_threshold: int = 2
    loop_abort_threshold: int = 3
    graceful_wrapup_on_last_step: bool = True


@dataclass
class BudgetLedger:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def record(self, resp: LLMResponse, cfg: RunConfig) -> None:
        uncached = max(0, resp.prompt_tokens - resp.cached_tokens)
        self.prompt_tokens += resp.prompt_tokens
        self.cached_tokens += resp.cached_tokens
        self.completion_tokens += resp.completion_tokens
        self.cost_usd += (
            (uncached / 1_000_000) * cfg.input_price_per_m
            + (resp.cached_tokens / 1_000_000) * cfg.cached_input_price_per_m
            + (resp.completion_tokens / 1_000_000) * cfg.output_price_per_m
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def canonical_signature(call: ToolCall) -> str:
    payload = json.dumps(call.arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(f"{call.name}:{payload}".encode("utf-8")).hexdigest()[:12]
    return f"{call.name}#{digest}"


class SpinLoopDetector:
    """Sliding-window duplicate detector tracking both call signatures and error signatures."""

    def __init__(self, window: int = 8) -> None:
        self._call_sigs: deque[str] = deque(maxlen=window)
        self._err_sigs: deque[str] = deque(maxlen=window)

    def record_call(self, call: ToolCall) -> tuple[str, int]:
        sig = canonical_signature(call)
        self._call_sigs.append(sig)
        return sig, sum(1 for item in self._call_sigs if item == sig)

    def record_error(self, tool_name: str, err_kind: str) -> int:
        sig = f"{tool_name}:{err_kind}"
        self._err_sigs.append(sig)
        return sum(1 for item in self._err_sigs if item == sig)


LLMCallable = Callable[[list[dict[str, Any]], bool], Awaitable[LLMResponse]]
ToolRunner = Callable[[ToolCall], Awaitable[str]]


async def run_agent_fsm(
    user_query: str,
    llm_call: LLMCallable,
    tool_runner: ToolRunner,
    cfg: RunConfig | None = None,
) -> AsyncIterator[AgentEvent]:
    cfg = cfg or RunConfig()
    phase, step, seq = AgentPhase.INIT, 0, 0
    started_at = time.monotonic()
    ledger = BudgetLedger()
    detector = SpinLoopDetector(window=cfg.loop_window)
    history: list[dict[str, Any]] = [{"role": "user", "content": user_query}]

    def emit(kind: str, payload: dict[str, Any] | None = None) -> AgentEvent:
        nonlocal seq
        seq += 1
        return AgentEvent(seq=seq, kind=kind, step=step, phase=phase, payload=payload or {})

    def transition(new_phase: AgentPhase, **payload: Any) -> AgentEvent:
        nonlocal phase
        if new_phase not in ALLOWED_TRANSITIONS[phase]:
            raise IllegalStateTransitionError(f"Illegal transition: {phase.value} -> {new_phase.value}")
        prev = phase
        phase = new_phase
        return emit("phase_changed", {"from": prev.value, "to": phase.value, **payload})

    yield emit("run_started", {"query": user_query})
    try:
        async with asyncio.timeout(cfg.wall_clock_budget_s):
            while True:
                step += 1
                if step > cfg.max_steps:
                    yield transition(AgentPhase.FAILED, reason="max_steps_exceeded", cost_usd=round(ledger.cost_usd, 5))
                    return

                yield transition(AgentPhase.COMPILING)
                compiled = list(history)
                is_last_step = cfg.graceful_wrapup_on_last_step and (step == cfg.max_steps)
                if is_last_step:
                    compiled.append({
                        "role": "system",
                        "content": "[SYSTEM BUDGET]: Final step reached. Do NOT call tools; synthesize your best answer now.",
                    })

                yield transition(AgentPhase.THINKING, allow_tools=not is_last_step)
                async with asyncio.timeout(cfg.step_timeout_s):
                    resp = await llm_call(compiled, not is_last_step)

                ledger.record(resp, cfg)
                yield emit("llm_response", {
                    "tools": [c.name for c in resp.tool_calls],
                    "total_tokens": ledger.total_tokens,
                    "cost_usd": round(ledger.cost_usd, 5),
                })

                if ledger.total_tokens > cfg.max_total_tokens:
                    yield transition(AgentPhase.FAILED, reason="token_budget_exceeded", total_tokens=ledger.total_tokens)
                    return
                if ledger.cost_usd > cfg.max_cost_usd:
                    yield transition(AgentPhase.FAILED, reason="usd_budget_exceeded", cost_usd=round(ledger.cost_usd, 5))
                    return

                if not resp.tool_calls:
                    history.append({"role": "assistant", "content": resp.text})
                    yield transition(AgentPhase.COMPLETED, answer=resp.text, cost_usd=round(ledger.cost_usd, 5))
                    return

                history.append({
                    "role": "assistant",
                    "content": resp.text,
                    "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls],
                })
                yield transition(AgentPhase.ACTING, count=len(resp.tool_calls))

                # Pre-check spin-loop signatures before dispatching any side-effecting tool
                call_repeats: dict[str, int] = {}
                for call in resp.tool_calls:
                    sig, repeats = detector.record_call(call)
                    call_repeats[call.id] = repeats
                    if repeats >= cfg.loop_abort_threshold:
                        yield emit("guardrail_triggered", {"type": "spin_loop_call", "sig": sig, "repeats": repeats})
                        yield transition(AgentPhase.FAILED, reason="spin_loop_detected", sig=sig)
                        return

                # Structured concurrency with TaskGroup: cancel propagates cleanly with zero orphan tasks
                results: dict[str, tuple[str, str]] = {}

                async def _exec_one(call: ToolCall) -> None:
                    try:
                        async with asyncio.timeout(cfg.tool_timeout_s):
                            out = await tool_runner(call)
                        results[call.id] = (out, "ok")
                    except TimeoutError:
                        results[call.id] = (f"TOOL_TIMEOUT: `{call.name}` exceeded {cfg.tool_timeout_s}s.", "timeout")
                    except Exception as exc:  # Never catch BaseException / CancelledError!
                        results[call.id] = (f"TOOL_ERROR ({type(exc).__name__}): {exc}", type(exc).__name__)

                async with asyncio.TaskGroup() as tg:
                    for call in resp.tool_calls:
                        tg.create_task(_exec_one(call))

                observations: list[dict[str, Any]] = []
                for call in resp.tool_calls:
                    output, status = results[call.id]
                    if status != "ok":
                        err_count = detector.record_error(call.name, status)
                        if err_count >= cfg.loop_abort_threshold:
                            yield emit("guardrail_triggered", {"type": "spin_loop_error", "tool": call.name, "err": status})
                            yield transition(AgentPhase.FAILED, reason="repeated_error_spin_loop", err=status)
                            return
                    if call_repeats[call.id] == cfg.loop_warn_threshold:
                        output += "\n[SYSTEM WARNING]: Identical tool call repeated; change parameters or strategy."
                    observations.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": output})
                    yield emit("tool_finished", {"tool": call.name, "status": status})

                yield transition(AgentPhase.OBSERVING, observations=len(observations))
                history.extend(observations)

    except TimeoutError:
        yield transition(AgentPhase.FAILED, reason="timeout", elapsed_s=round(time.monotonic() - started_at, 3))
    except asyncio.CancelledError:
        yield transition(AgentPhase.ABORTED, reason="external_cancel", elapsed_s=round(time.monotonic() - started_at, 3))
        raise


async def run_verification_suite() -> None:
    print("=== Production FSM Verification Suite ===")

    # Case 1: Healthy 3-step multi-tool run (parallel tools on step 1)
    turn1 = 0
    async def healthy_llm(_msgs: list[dict[str, Any]], _allow: bool) -> LLMResponse:
        nonlocal turn1
        turn1 += 1
        if turn1 == 1:
            return LLMResponse("Read A and B.", [
                ToolCall("c1", "read_cfg", {"service": "auth"}),
                ToolCall("c2", "read_cfg", {"service": "gateway"}),
            ], 4000, 300)
        if turn1 == 2:
            return LLMResponse("Check port.", [ToolCall("c3", "ping", {"port": 8080})], 5500, 300)
        return LLMResponse("Auth->8080 healthy, rate limit=500 RPS.", [], 7000, 300)

    async def healthy_tool(call: ToolCall) -> str:
        await asyncio.sleep(0.01)
        return f"ok:{call.name}:{call.arguments}"

    events1 = [e async for e in run_agent_fsm("Diagnose auth", healthy_llm, healthy_tool)]
    last1 = events1[-1]
    print(f"Case 1 (Healthy 3-step)     | final={last1.phase.value:9s} | steps={last1.step} | cost=${last1.payload['cost_usd']:.5f}")

    # Case 2: Spin loop with reordered dict keys
    turn2 = 0
    async def spin_llm(_msgs: list[dict[str, Any]], _allow: bool) -> LLMResponse:
        nonlocal turn2
        turn2 += 1
        args = {"path": "missing.yaml", "mode": "r"} if turn2 % 2 else {"mode": "r", "path": "missing.yaml"}
        return LLMResponse("Retry read.", [ToolCall(f"s{turn2}", "read_file", args)], 4000 + 1500 * (turn2 - 1), 300)

    async def missing_tool(call: ToolCall) -> str:
        raise FileNotFoundError(f"{call.arguments['path']} not found")

    events2 = [e async for e in run_agent_fsm("Read missing", spin_llm, missing_tool)]
    last2 = events2[-1]
    warned = any(e.kind == "guardrail_triggered" for e in events2)
    print(f"Case 2 (Reordered SpinLoop) | final={last2.phase.value:9s} | steps={last2.step} | reason={last2.payload['reason']} | guardrail={warned}")

    # Case 3: Tool timeout -> recoverable Observation -> self-heal
    turn3 = 0
    async def timeout_llm(msgs: list[dict[str, Any]], _allow: bool) -> LLMResponse:
        nonlocal turn3
        turn3 += 1
        if turn3 == 1:
            return LLMResponse("Slow query.", [ToolCall("t1", "sql", {"limit": 100000})], 4000, 250)
        if turn3 == 2:
            assert "TOOL_TIMEOUT" in msgs[-1]["content"]
            return LLMResponse("Narrow query.", [ToolCall("t2", "sql", {"limit": 10})], 5200, 250)
        return LLMResponse("Recovered with limit=10: 10 rows.", [], 6400, 200)

    async def flaky_sql(call: ToolCall) -> str:
        if call.arguments["limit"] > 100:
            await asyncio.sleep(5.0)
        return "rows=10"

    events3 = [e async for e in run_agent_fsm("Run SQL", timeout_llm, flaky_sql, RunConfig(tool_timeout_s=0.05))]
    last3 = events3[-1]
    print(f"Case 3 (Timeout Self-Heal)  | final={last3.phase.value:9s} | steps={last3.step} | answer={last3.payload['answer']}")

    # Case 4: Graceful wrap-up on last step
    turn4 = 0
    async def endless_llm(_msgs: list[dict[str, Any]], allow_tools: bool) -> LLMResponse:
        nonlocal turn4
        turn4 += 1
        if not allow_tools:
            return LLMResponse(f"Partial synthesis after {turn4 - 1} tool steps.", [], 8000, 250)
        return LLMResponse("Explore more.", [ToolCall(f"e{turn4}", "search", {"page": turn4})], 4000 + 1000 * turn4, 200)

    events4 = [e async for e in run_agent_fsm("Deep research", endless_llm, healthy_tool, RunConfig(max_steps=4))]
    last4 = events4[-1]
    print(f"Case 4 (Graceful Wrap-Up)   | final={last4.phase.value:9s} | steps={last4.step} | answer={last4.payload['answer']}")

    # Case 5: External cancellation inside ACTING -> ABORTED + zero orphan tasks
    started_child = asyncio.Event()
    child_cleaned = False

    async def slow_tool(_call: ToolCall) -> str:
        nonlocal child_cleaned
        started_child.set()
        try:
            await asyncio.sleep(10.0)
            return "never"
        finally:
            child_cleaned = True

    async def one_tool_llm(_msgs: list[dict[str, Any]], _allow: bool) -> LLMResponse:
        return LLMResponse("Run slow tool.", [ToolCall("k1", "slow", {})], 4000, 100)

    captured5: list[AgentEvent] = []

    async def consumer() -> None:
        async for ev in run_agent_fsm("Cancel me", one_tool_llm, slow_tool, RunConfig(tool_timeout_s=5.0)):
            captured5.append(ev)

    task = asyncio.create_task(consumer())
    await started_child.wait()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    orphans = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
    last5 = captured5[-1]
    print(f"Case 5 (Structured Cancel)  | final={last5.phase.value:9s} | child_cleaned={child_cleaned} | orphan_tasks={len(orphans)}")


if __name__ == "__main__":
    asyncio.run(run_verification_suite())
```

### 3.3 实测预期定量输出与生产上线核对清单

运行上述脚本（Python 3.12）的确定性实测输出如下：

| 测试场景 | 终态（`final`） | 实际步数 | 关键定量指标 / 验收证据 |
| :--- | :---: | :---: | :--- |
| **Case 1：健康 3 步并行工具任务** | `COMPLETED` | 3 | 并行派发 2 工具 + 1 探活，总费用 \$0.06300，合法迁移零违规 |
| **Case 2：参数键序颠倒死循环** | `FAILED` | 3 | Step 2 触发警告，Step 3 触发 `spin_loop_detected`（`guardrail=True`），阻断后续空转 |
| **Case 3：工具超时自愈** | `COMPLETED` | 3 | Step 1 在 50ms 截断转为 `TOOL_TIMEOUT` Observation，Step 2 缩小 `limit=10` 成功恢复 |
| **Case 4：末步优雅收尾（Graceful Wrap-Up）** | `COMPLETED` | 4 | 第 4 步自动禁工具并注入收尾提示，交付 `"Partial synthesis after 3 tool steps."` |
| **Case 5：ACTING 中途外部取消** | `ABORTED` | 1 | `child_cleaned=True`，`orphan_tasks=0`，取消信号完整穿透 `TaskGroup` |

**生产上线前工程核对清单（Engineering Checklist）**：
- [ ] **状态迁移守卫**：是否用显式 `ALLOWED_TRANSITIONS` 拦截非法跃迁？所有吸收终态出度是否为 `0`？
- [ ] **消息协议不变量**：`assistant` 带 `tool_calls` 的消息是否总在对应 `tool` Observation 之前原子追加？
- [ ] **成本与步数双兜底**：是否同时配置 `max_steps`、`max_total_tokens`、`max_cost_usd` 与末步优雅收尾？
- [ ] **双维死循环指纹**：是否同时对规范化 `sort_keys` 参数签名与 `(tool, error_class)` 错误指纹实施分级拦截？
- [ ] **取消安全与零孤儿**：工具兜底是否严格使用 `except Exception:`？并发工具是否全部纳入 `asyncio.TaskGroup`？

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Anthropic *Building Effective Agents***、**`shareAI-lab/learn-claude-code`**、**`openai/openai-agents-python`**、**`langchain-ai/langgraph`**、**`pydantic/pydantic-ai`** 与 **ReAct（ICLR 2023）/ OpenHands（ICLR 2025）** 并置对照，会发现尽管工程形态横跨 50 行教学脚本到分布式持久化运行时，全部架构最终都收敛到同一个**显式控制迁移方程**：

$$
(s_{t+1}, e_t) = \delta\!\left(s_t,\; \pi_{\theta}(\text{Compile}(H_t)),\; \text{Env}(a_t)\right)
$$

其中 $s_t$ 是显式状态节点，$H_t$ 是不可变轨迹历史，$\pi_\theta$ 仅输出离散控制信号（`stop_reason`、`tool_calls` 或结构化终态），而所有**预算守卫、并发派发、重试、取消与持久化**均由外部确定性 Harness 承担。

| 融通维度 | Anthropic *Building Effective Agents* | `learn-claude-code` / `mini-swe-agent` | `openai-agents-python` / `pydantic-ai` | `langgraph` Pregel / OpenHands |
| :--- | :--- | :--- | :--- | :--- |
| **核心抽象单元** | Augmented LLM（检索 + 工具 + 记忆）作为最小原语 | 极简闭环脚本（50–100 行核心 `while` / `step()`） | 判别联合 `NextStep*` / 强类型 `GraphNode` | BSP 超步图（Channel + Checkpointer）/ 不可变 `EventStream` |
| **控制权与退出条件** | 先用确定性 Workflow，仅步数不可预知时启自主 Loop | `stop_reason == "tool_use"` 或 `Submitted` / `LimitsExceeded` 异常 | `NextStepFinalOutput` / `End[OutputT]` 或 `MaxTurnsExceeded` | 全部 Channel 无新写回或命中 `recursion_limit` / `AgentState.FINISHED` |
| **事件流与观测解耦** | 倡导透明日志与最小抽象 | 轻量打印或回调钩子 | `RunResultStreaming`（后台 Task + `Queue`）/ `agent.iter()` | 全异步 `astream_events` / 持久化 `EventStream` 发布订阅 |
| **死循环与预算防护** | 强调护栏与工具 ACI 清晰报错 | `step_limit` + `cost_limit` 硬阈值异常中断 | `max_turns` + `UsageLimits` + `ModelRetry` 限次 | `recursion_limit` / OpenHands 五模式 `StuckDetector` |

**三条跨来源统一工程法则**：
1. **复杂性必须由环境反馈证明，而非由框架预设**：不要先画一张 12 节点的复杂 DAG；先跑通显式 FSM 闭环，只在观测到真实失效模式（长程遗忘、上下文撑爆、多轮审批持久化）时，才逐层叠加下一原语。
2. **控制流与观测流分离是迈向生产的分水岭**：一旦进入生产，必须把每一步迁移提升为一等可迭代事件对象，才能无侵入挂载超时、流式前端、审计日志与人工审批。
3. **ACI（Agent-Computer Interface）与 HCI 同等重要**：在工具参数约束、结构化错误提示与截断摘要上投入的工程时间，回报率远高于反复微调 System Prompt——直接衔接下一章 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/)。

### 4.2 标杆源码行级拆解（Line-Level Source Code Anatomy）

#### ① `shareAI-lab/learn-claude-code`：`v0 → v4` 单变量递进式 Harness 拆解

该仓库把现代 Coding Agent 拆解为 5 个严格单变量递增的脚本，清晰展示“每一层抽象到底治什么病”：
- **`v0_bash_agent.py`（~50 行）**：仅暴露 1 个 `bash` 工具，围绕 `while True → llm() → if stop_reason != "tool_use": break → execute → append tool_result` 运行，证明 **“模型本身即策略引擎”**，Agency 并不依赖重型框架。
- **`v1_basic_agent.py`（~200 行）**：拆出 4 个专用工具（`bash`、`read_file`、`write_file`、`edit_file`），加入路径安全边界、输出截断与 `dispatch` 分发器——用低歧义专用工具替代脆弱的 `sed/awk` 命令。
- **`v2_todo_agent.py`（~300 行）**：引入 `TodoManager`（强制同时仅 1 项 `in_progress`），把长程计划外化到显式状态中对抗 10+ 步注意力漂移。
- **`v3_subagent.py`（~450 行）**：新增 `Task` 工具派发只读探索子代理，在独立干净的 `messages[]` 里做繁琐 `grep` 后只回传浓缩摘要，防止主循环上下文被中间噪声污染（衔接 [context-compiler](/notes/01-agent-infra-basics/context-compiler/)）。
- **`v4_skills_agent.py`（~550 行）**：将领域 SOP 拆为按需拉取的轻量 Skill 元数据目录，保持 System Prompt 前缀精简与高缓存命中率。

#### ② `SWE-agent/mini-swe-agent`：`minisweagent/agents/default.py` 极简 100 行“异常驱动终态”范式

`mini-swe-agent` 以仅 ~100 行核心 Python 代码在 SWE-bench Verified 上跑出极具竞争力的分数，其控制内核 `DefaultAgent` 展现了与“枚举 FSM”形成鲜明对照的**异常驱动控制流（Exception-Driven Termination）**：
- **极简四方法骨架**：
  - `run(task)`：主体就是一个干净的 `while True: try: self.step() except NonTerminatingException as e: self.add_message("user", str(e)) except TerminatingException as e: return type(e).__name__, str(e)`；
  - `step()`：严格三段式 `return self.get_observation(self.query())`；
  - `query()`：在发请求前立刻校验 `if 0 < step_limit <= n_calls or 0 < cost_limit <= cost: raise LimitsExceeded()`；
  - `get_observation()`：解析动作并执行，若格式解析错抛 `FormatError`（属于 `NonTerminatingException`，自动回灌模型自愈），若命令包含完成标记则抛 `Submitted`（属于 `TerminatingException`，优雅退出）。
- **与显式 FSM 的工程取舍**：`mini-swe-agent` 把「可恢复异常 vs 终态异常」编码进了 Python 异常类继承树，代码极短、非常适合离线批量评测；但若要扩展为支持 Web SSE 实时推送、人工审批暂停（Pause/Resume）和并发多工具取消的在线服务，仍需演进为本节的**显式枚举状态机 + `AsyncIterator` 事件流**。

#### ③ `openai/openai-agents-python`：`src/agents/run.py` 的 `Runner.run_streamed()` 事件泵与判别联合迁移

OpenAI 官方 Agents SDK 的核心引擎位于 `src/agents/run.py`，是工业界“异步后台循环 + Queue 流式解耦”的教科书实现：
- **核心流式泵架构（`Runner.run_streamed` → `_run_streamed_impl`）**：
  1. 创建强类型容器 `RunResultStreaming`，内部持有界/无界事件队列 `_event_queue: asyncio.Queue[StreamEvent | QueueCompleteSentinel]`；
  2. 通过 `asyncio.create_task(cls._start_streaming(...))` 在后台启动主状态循环，并把 `Task` 句柄绑定到 `streamed_result._run_impl_task` 以便 `cancel()` 时精准清理；
  3. 调用方通过 `async for event in result.stream_events():` 消费 `RawResponsesStreamEvent`（文本/工具增量）与 `RunItemStreamEvent`（工具调用完成、Handoff 移交），与内核执行彻底解耦。
- **显式下一步判别联合（`NextStep` Union）**：
  - 在 `while True:` 主循环里先递增 `current_turn += 1`，超过 `max_turns` 直接抛 `MaxTurnsExceeded`；
  - 每轮 `_run_single_turn()` 处理完模型响应与并发工具执行后，返回一个显式状态迁移指令对象：
    - `NextStepFinalOutput(output)` → 校验输出 Guardrail 后结束循环；
    - `NextStepHandoff(new_agent)` → 切换当前活跃 `Agent` 上下文与工具集；
    - `NextStepRunAgain()` → 写回新观测，进入下一轮推理。
- **工程亮点与代价**：用静态类型判别联合取代布尔标志位，杜绝了“既要 Handoff 又误判完成”的歧义状态；代价是后台 Task + Queue 模式必须在 `stream_events()` 提前退出时显式调用 `result.cancel()`，否则后台生产 Task 会继续空转直到队列满或任务结束。

#### ④ `langchain-ai/langgraph`：`langgraph/pregel/loop.py` 的 BSP 超步状态图

LangGraph 将 Agent Loop 抽象为受 Google Pregel 启发的 **Bulk Synchronous Parallel（BSP）超步状态机**（核心类位于 `langgraph/pregel/loop.py` 的 `PregelLoop` / `AsyncPregelLoop`）：
- **经典三阶段超步（`tick()` → Execute → `after_tick()`）**：
  1. **Plan（`tick()`）**：检查 `step > stop`（由 `recursion_limit` 控制，默认 25），比对各个状态 `Channel` 的版本号（`channel_versions` vs `versions_seen`），计算本超步有哪些下游 Node 被新写入的数据触发；若无待执行任务则自然收敛退出；
  2. **Execute**：并发运行本超步所有被触发的节点（如 `agent` 节点推理或 `tools` 节点执行），将返回值收集为待提交写入列表 `writes`；
  3. **Update（`after_tick()`）**：原子性地将全部 `writes` 应用到状态 `Channel`（通过 Reducer 合并消息列表），递增 `channel_versions`，并在每一步边界自动调用 `checkpointer.aput(checkpoint)` 落盘！
- **工程取舍**：BSP 超步模型天然赋予了「任意步断点续跑、Time-Travel 历史回溯、HITL `interrupt()` 挂起恢复」等企业级能力（直接衔接 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/)），代价是抽象层级深（Channel/Version/Task/Checkpoint），排查单步 Prompt 组装细节比手写 150 行显式 FSM 复杂得多。

#### ⑤ `pydantic/pydantic-ai`：`pydantic_ai/_agent_graph.py` 强类型可步进状态图

`pydantic-ai` 基于 `pydantic-graph` 把循环显式拆为 4 个强类型节点类：`UserPromptNode`（装配系统指令与泛型依赖 `RunContext[DepsT]`）→ `ModelRequestNode`（支持 `node.stream(ctx)` 细粒度吐增量）→ `CallToolsNode`（统一调度普通工具与终态结构化输出工具，校验失败抛 `ModelRetry` 转 `RetryPromptPart` 回灌并受 `max_retries` 保护）→ `End[OutputT]`。其独特亮点在于 `async with agent.iter(...) as run: async for node in run:`——把状态迁移本身变成可挂起的步进迭代器，无需修改内核即可在任意节点前后注入预算审计、权限拦截或 Temporal/DBOS Activity 包装。

### 4.3 经典与前沿论文精要 + 本地复现桥梁

#### 论文 1：ReAct — *Synergizing Reasoning and Acting in Language Models*（Yao et al., ICLR 2023）
- **核心问题**：纯 **Chain-of-Thought（CoT）** 仅靠静态参数闭门推理，在多跳知识任务（HotpotQA、FEVER）中因脱离外部事实锚定导致严重幻觉与误差级联；纯 **Act-Only** 缺乏显式子目标规划与报错反思，极易在交互环境里原地打转。
- **核心形式化**：将动作空间扩展为 $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$，其中 $\mathcal{L}$ 为自然语言思考空间（Thought）。思考动作 $\hat{a}_t \in \mathcal{L}$ 不改变外部世界，仅作为工作内存写入上下文轨迹 $c_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t)$，形成 **Reason → Act（拆目标、纠参数）** 与 **Act → Reason（以真实观测打断幻觉链）** 的双向闭环。
- **关键定量结论**：在 HotpotQA 基准上，纯 CoT 错误样本中有 **56%** 源于事实幻觉；ReAct 显著压低幻觉，并在与 CoT-SC 组合时大幅超越单一范式；在 ALFWorld 和 WebShop 决策任务上，仅凭极少 Few-Shot 示例即显著领先纯强化学习/模仿学习基线。
- **本地复现桥梁**：基于本节第 3 节代码构造 10 道需要跨 2–3 个本地配置文件核对参数的多跳诊断题（如“查服务 A 的上游端口并在配置 B 核对限流值”），对照测试三组配置：① 禁用工具的纯 CoT（测事实幻觉率）；② 禁思考直出工具调用的 Act-Only（测异常自愈率）；③ 完整 ReAct FSM（测端到端准确率、总 Token 与平均步数）。

#### 工程经典：Anthropic — *Building Effective Agents*（2024）
- **核心命题**：系统界定 Augmented LLM 原语与五类确定性 Workflow（Chaining / Routing / Parallelization / Orchestrator-Workers / Evaluator-Optimizer）同 Autonomous Agent 的边界，提出 **Minimal Abstraction**（警惕重型框架遮蔽 Prompt 与控制流）和 **ACI（Agent-Computer Interface）** 工程优先原则。
- **本地复现桥梁**：选取一个“读取工单 → 提取结构化字段 → 写入本地 SQLite”的确定性任务，分别用 3 步 Prompt Chaining 与自由 FSM Agent 跑 20 次，定量对比两者的 P50/P99 延迟、总 Token 均值/方差与格式合规率，亲手验证“确定性任务不要硬上自主 Agent”的工程铁律。

#### 前沿系统论文：OpenHands — *An Open Platform for AI Software Developers as Generalist Agents*（Wang et al., ICLR 2025）
- **核心系统架构**：OpenHands 展示了面向真实软件工程的生产级 Agent Runtime 如何将「控制平面、事件总线与执行沙箱」彻底解耦：
  1. **EventStream 中心总线**：所有用户输入、模型 `Action`（如 `CmdRunAction`、`IPythonRunCellAction`）与环境 `Observation` 全部作为不可变事件写入统一 `EventStream`，同时驱动控制器状态更新、前端 WebSocket 渲染与离线评测日志；
  2. **显式 `AgentState` 与 `State` 快照**：`AgentController` 严格维护 `INIT / RUNNING / PAUSED / AWAITING_USER_INPUT / FINISHED / ERROR / STOPPED` 等显式状态与 `Metrics`（实时累计 Token、缓存命中与美元成本）；
  3. **五模式 `StuckDetector`（工业级死循环检测参考）**：不只检测单步重复，还系统覆盖五类真实卡死模式——① 连续 4 次相同 Action+Observation 重复；② 连续 3 次相同 Action 触发错误；③ 独白循环（连续多轮只输出文本无动作且未结束）；④ A-B-A-B 交替乒乓循环（`action_t == action_{t-2}`）；⑤ 上下文压缩死循环。
- **本地复现桥梁**：在本地 `SpinLoopDetector` 中扩充「A-B-A-B 周期 2 乒乓模式」与「连续错误指纹」检测器，构造 4 类合成卡死轨迹回放验证检测召回率与误杀率（目标：正常多文件探索 0% 误杀，4 类卡死 100% 在 4 步内熔断）。

### 4.4 融通溯源速查与跨章节知识网络

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 工程范式 | Anthropic, *Building Effective Agents* (2024) | Augmented LLM、五类 Workflow vs Agent 决策边界、Minimal Abstraction 与 ACI 工具设计 | [anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents) |
| 标杆源码 | `shareAI-lab/learn-claude-code` | `v0_bash_agent.py` → `v4_skills_agent.py` 五阶段单变量演进与显式 `stop_reason` 闭环 | [github.com/shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) |
| 标杆源码 | `SWE-agent/mini-swe-agent` | `minisweagent/agents/default.py` 百行极简闭环与 `NonTerminating` / `Terminating` 异常分流 | [github.com/SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) |
| 标杆源码 | `openai/openai-agents-python` | `src/agents/run.py` `Runner.run_streamed()` 队列事件泵与 `NextStep*` 判别联合状态迁移 | [github.com/openai/openai-agents-python](https://github.com/openai/openai-agents-python) |
| 标杆源码 | `langchain-ai/langgraph` | `langgraph/pregel/loop.py` BSP 超步状态循环、Channel 版本追踪与每步 Checkpointer 持久化 | [github.com/langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) |
| 标杆源码 | `pydantic/pydantic-ai` | `pydantic_ai/_agent_graph.py` 强类型状态图、`agent.iter()` 单步步进钩子与 `ModelRetry` | [github.com/pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) |
| 经典论文 | Yao et al., *ReAct* (ICLR 2023) | 扩展动作空间 $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$、Thought-Action-Observation 互锚定抑制 CoT 56% 幻觉 | [arxiv.org/abs/2210.03629](https://arxiv.org/abs/2210.03629) |
| 前沿论文 | Wang et al., *OpenHands* (ICLR 2025) | 不可变 `EventStream`、显式 `AgentState` 控制器、`Metrics` 费用核算与五模式 `StuckDetector` | [arxiv.org/abs/2407.16741](https://arxiv.org/abs/2407.16741) |

**跨章节知识网络衔接**：
- **横向工具协议与代码行动**：进入 [structured-tool-call](/notes/01-agent-infra-basics/structured-tool-call/) 夯实函数 Schema 校验与错误回灌；进入 [codeact-agent-paradigm](/notes/01-agent-infra-basics/codeact-agent-paradigm/) 用单轮可执行代码消除多步循环的轮次爆炸；进入 [tool-gateway](/notes/01-agent-infra-basics/tool-gateway/) 为工具调用加上统一鉴权、幂等与限流边界。
- **横向成本压缩**：进入 [context-compiler](/notes/01-agent-infra-basics/context-compiler/) 解决多轮循环下的前缀缓存稳定性与长程历史压缩。
- **纵向生产级高可用与可观测**：进入 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 把内存 FSM 升级为抗崩溃的 WAL/Checkpoint 状态机；进入 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/) 与 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/) 将事件流接入全链路监控与离线确定性回放。

---

## 5. 知识掌握清单
- [ ] **[L1]** 能清晰界定五类确定性 Workflow 与自主 Agent Loop 的工程边界，避免对确定性流程强上自主循环
- [ ] **[L1]** 能画出显式 FSM 的 8 个核心状态与合法迁移矩阵，解释为何三个吸收终态出度必须为 `0`
- [ ] **[L1]** 能准确区分可恢复错误（封装为结构化 Observation 供模型自愈）与致命错误（立即迁移至 `FAILED`）
- [ ] **[L2]** 能推演多轮无缓存与 Prefix Cache 下的输入 Token 成本方程，手算出 $L_0=4{,}000, \overline{\Delta L}=1{,}500$ 在 25 步时的二次方账单
- [ ] **[L2]** 能将 Agent 控制内核抽象为纯 `AsyncIterator[AgentEvent]` 不可变事件流，实现 CLI / SSE / JSONL / OTel 零耦合消费
- [ ] **[L2]** 能实现基于 `sort_keys=True` 规范化 JSON 哈希 + 滑动窗口的死循环熔断器，覆盖键序变化、A-B 乒乓与错误指纹，并落地「先警告、后熔断」分级干预
- [ ] **[L2]** 能落地三层超时（工具 / 单步 LLM / 全局墙钟）、双轨 Token+USD 预算账本与末步优雅收尾提示注入
- [ ] **[L2]** 掌握 Python 3.11+ `BaseException` 与 `Exception` 的边界，能用 `asyncio.timeout` + `asyncio.TaskGroup` 实现零孤儿协程的优雅取消传播
- [ ] **[L3]** 能对比 `mini-swe-agent`（异常驱动）、`openai-agents-python`（队列泵 + `NextStep`）、`langgraph`（Pregel BSP）与 `pydantic-ai`（强类型步进图）的控制流架构取舍
- [ ] **[L3]** 面对线上通宵烧钱、僵尸 SSE 句柄泄漏或死循环漏检等真实故障，能快速写出 JSONL 轨迹探针与 `asyncio.all_tasks()` 诊断脚本并建立 CI 防回归门禁

---

## 6. 本地动手 Lab 与红灯驱动 Kata
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node agent-loop-fsm` 验证（查看参考实现：`python scripts/run-labs.py --node agent-loop-fsm --mode solution --no-record`；复现典型故障演练：`python scripts/run-labs.py --node agent-loop-fsm --mode bugs`）。

### 6.1 Kata 接口契约与边界用例（对照 `./labs/exercise.py`）

你在 `./labs/exercise.py` 中需要精确实现以下契约符号：
- 枚举与数据类（已提供）：`AgentState`（`INIT / THINKING / ACTING / OBSERVING / COMPLETED / FAILED`）、`AgentTurn`、`RunTrace`。
- 待补全函数与方法：**`canonical_tool_signature(tool_calls)`** 与 **`ExplicitFSMAgent.run(user_prompt)`**。

| 契约检查项 | 输入边界条件 | 必须满足的行为与断言 |
| :--- | :--- | :--- |
| **规范化签名键序无关** | `{"a":1,"b":{"y":2,"x":3}}` vs `{"b":{"x":3,"y":2},"a":1}` | 递归 `sort_keys=True` 序列化后 `canonical_tool_signature` 严格相等；批量多工具调用以 `\|` 拼接 |
| **正常多步流式事件** | Turn 1 调 `add(3,4)` → Turn 2 返回 `end_turn` | `final_state == COMPLETED`, `steps == 2`, `on_event` 回调序列与 `trace.events` 一致，状态轨迹精确为 `INIT → THINKING → ACTING → OBSERVING → THINKING → COMPLETED` |
| **键序颠倒死循环熔断** | 模型每轮交替颠倒 `{"path","mode"}` 键序，连续调用 `spin_limit=3` 次 | 第 3 步触发 `("breaker", {"reason": "spin_loop", ...})`，`final_state == FAILED`，`trace.error` 包含 `"Spin loop"` |
| **未知工具与异常自愈** | Turn 1 调不存在的 `ghost_tool`，Turn 2 触发 `ZeroDivisionError` | 均不崩溃，转成含 `"[ERROR]"` 与异常类名的 Observation 写入 `messages`，模型第 3 步成功 `COMPLETED` |
| **步数硬上限截断** | 模型每轮产出不同参数永不收敛，`max_steps=4` | 精确在 `steps == 4` 时熔断，`final_state == FAILED`，事件含 `("breaker", {"reason": "max_steps", ...})` |

### 6.2 扩展工程 Lab（进阶动手实战）

#### Lab 1：零框架手写显式 FSM Agent Loop（接入真实模型）
1. 在 `./labs/fsm_loop.py` 中，仅依赖 `asyncio` + `httpx`（不引入 LangChain / LangGraph / OpenAI SDK），将第 3 节骨架中的 `mock_llm` 替换为向本地 vLLM / Ollama 或云端 OpenAI 兼容接口发送真实请求的异步函数。
2. 注册 2 个本地只读工具（`list_dir`、`read_text`），并实现独立的终端事件渲染器（消费 `AsyncIterator[AgentEvent]` 实时打印阶段切换、耗时、累计 Token 与折算美元成本）。
3. **预期验证**：跑通一个需要 3 步工具调用的多步问答任务，确认核心状态机模块中不含任何 `print()` 或终端耦合代码。
4. **常见踩坑**：忘记把 `assistant` 带 `tool_calls` 的消息写入 `history` 就直接写 `tool` 消息，导致服务端返回 HTTP 400。

#### Lab 2：四场景自动化故障注入测试集
1. 在 `./labs/test_fsm_guardrails.py` 中用 `pytest-asyncio` 编写 4 个确定性测试：
   - **测试 A（步数熔断）**：模型永远返回新工具调用，验证准时触发 `max_steps_exceeded`（或开启末步优雅收尾正常交付摘要）。
   - **测试 B（工具卡死恢复）**：工具 `await asyncio.sleep(999)`，验证 `tool_timeout_s=0.2` 后转为 `TOOL_TIMEOUT` Observation 喂回模型，下一轮换参数后正常 `COMPLETED`。
   - **测试 C（键序颠倒死循环打断）**：模型连续 3 轮交替键序调用相同工具，验证第 2 轮注入系统警告、第 3 轮准时触发 `spin_loop_detected`。
   - **测试 D（优雅取消零泄漏）**：在 `ACTING` 中途外部调用 `task.cancel()`，断言收到 `ABORTED` 事件、工具 `finally` 块执行完毕且 `asyncio.all_tasks()` 无残留孤儿任务。

#### 进阶挑战（3 Stretch Challenges）
1. **挑战 1（OpenHands 级多模式死循环检测）**：扩展 `SpinLoopDetector`，在单签名重复之外新增「A-B-A-B 周期 2 乒乓检测」与「不同参数但连续 3 次撞同类型错误（如 403）」检测，并确保正常连续读取 10 个不同文件时 0 误杀。
2. **挑战 2（末步优雅收尾 + JSONL 审计落盘）**：为 `ExplicitFSMAgent` 增加独立事件订阅器，将每次运行的所有 `AgentEvent` 原子追加写入 `runs/<run_id>.jsonl`，并实现 `graceful_wrapup` 开关对比「硬截断报错率」与「末步收尾可用率」。
3. **挑战 3（同步 Kata 异步化并发升级）**：将 `./labs/exercise.py` 中的 `ExplicitFSMAgent` 改造为支持 `asyncio.TaskGroup` 并发派发批量工具与 `asyncio.timeout` 三层超时的异步版本，并用压力脚本同时跑 200 个并发会话中途随机取消 50%，验证结束后活跃协程数精确回落到 1。

---

## 7. 过关自检题（7 题分级：L1 原理 → L2 定量计算与排障 → L3 Staff 级深度追问）

1. **[L1 · 错误分流]** **为什么生产环境里把工具报错转化为结构化 Observation 喂回模型，通常比直接抛出异常中断更稳？哪些致命错误必须立刻中止循环？**

<details>
<summary>参考思路与关键要点</summary>

- **可自愈性**：绝大多数工具报错（文件路径拼错、SQL 语法错误、单次查询超时、参数类型越界）本身就是高价值环境反馈。将其格式化为包含错误类型、原因与修正提示的 `[ERROR]` Observation 回灌后，模型往往能在下一轮自动修正参数完成任务，端到端成功率提升 30%–50%。
- **必须立刻中止的致命错误**：持续性鉴权失效（HTTP 401/403 无法靠换参数自愈）、模型上下文物理硬溢出且压缩失败、步数/Token/USD/墙钟硬预算耗尽、触发不可收敛的死循环熔断（调用指纹或错误指纹超限）、以及外部取消信号（`CancelledError`）。把致命错误继续喂回模型只会空耗二次方账单。

</details>

2. **[L1 · 架构对比]** **显式有限状态机相比嵌套递归函数，在可观测性、超时治理和后续扩展断点续跑（Durable Execution）上有什么结构性优势？**

<details>
<summary>参考思路与关键要点</summary>

- **可观测性**：状态机将隐式的程序计数器（PC）提升为一等数据（`AgentPhase` + `step` + `seq`），每次迁移都通过 `ALLOWED_TRANSITIONS` 校验并输出不可变 `AgentEvent`，天然映射到日志与 OpenTelemetry Span，随时定位任务卡在 `THINKING` 还是 `ACTING`。
- **超时与预算治理**：迭代闭环天然适配集中式护栏（每轮在固定边界统一核对步数、Token/USD 账本与外层 `asyncio.timeout`），彻底杜绝深层递归引发的栈溢出或内外层超时相互覆盖。
- **断点续跑与人工审批**：递归函数的中间状态散落在不可序列化的 Python 调用栈帧里，进程一崩即彻底丢失；显式状态机的全部上下文收敛为可序列化的 State 快照（`phase`、`step`、`history`、`ledger`），只要在每次迁移边界持久化 Checkpoint，重启或人工审批通过后就能精确从断点恢复（直接衔接 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/)）。

</details>

3. **[L1 · 边界选型]** **面对一个步骤确定的业务流程（如「拉取工单 → 抽取字段 → 写数据库」），强行上自主 Agent Loop 会带来哪三类反效果？**

<details>
<summary>参考思路与关键要点</summary>

- **延迟与成本方差失控**：自主循环每一步决策都要额外承担一次完整 LLM 往返，且模型可能多执行冗余探索步骤，P99 延迟和 Token 费用显著劣于确定性 Prompt Chaining。
- **可靠性退化**：把原本 100% 确定性的代码分支交给概率采样，会引入跳步、参数漂移、重复写库（非幂等灾难）或过早停止等本不存在的故障面。
- **测试、回归与合规困难**：确定性 Workflow 可以对每个节点做输入/输出快照回归，而自主循环的轨迹空间呈指数级发散，难以向审计或风控部门证明流程必然严格遵守既定业务顺序。

</details>

4. **[L2 · 定量手算]** **某客服诊断 Agent 初始 Prompt $L_0 = 5{,}000$ tokens，每步净增量 $\overline{\Delta L} = 2{,}000$ tokens（含输出 $O_k = 400$ tokens）。假设输入单价 \$3.00/1M、输出单价 \$15.00/1M，且研发误在 System Prompt 首行拼入了实时时间戳 `now()`。请计算：跑满 20 步死循环的总输入 Token 和总美元费用是多少？如果修复前缀稳定性拿到 90% 缓存命中折扣（\$0.30/1M），费用能降到多少？如果加上 3 步死循环熔断又能省下多少？**

<details>
<summary>参考思路与关键要点</summary>

- **无缓存 20 步（时间戳破坏前缀缓存）**：
  - 总输入 Token：$T_{\text{in}}(20) = 20 \times 5{,}000 + \frac{20 \times 19}{2} \times 2{,}000 = 100{,}000 + 380{,}000 = \mathbf{480{,}000}$ tokens → 输入费用 \$1.4400。
  - 总输出 Token：$20 \times 400 = 8{,}000$ tokens → 输出费用 \$0.1200。
  - 总费用：**\$1.5600 / 单请求**。
- **移除时间戳后命中 90% 缓存的 20 步**：
  - 未缓存写入：$5{,}000 + 19 \times 2{,}000 = 43{,}000$ tokens → \$0.1290。
  - 缓存命中读取：$480{,}000 - 43{,}000 = 437{,}000$ tokens × \$0.30/1M → \$0.1311。
  - 加上输出 \$0.1200 → 总费用 **\$0.3801**（降幅 75.6%，但依然在空转烧钱）。
- **叠加 3 步死循环熔断（无缓存最坏情况）**：
  - 3 步输入：$5{,}000 + 7{,}000 + 9{,}000 = 21{,}000$ tokens（\$0.0630）；输出：$1{,}200$ tokens（\$0.0180）；总费用仅 **\$0.0810**——相比无缓存 20 步直省 **\$1.4790（94.8%）**！结论：**Prompt Cache 治标降倍率，FSM 熔断才治本止雪崩，两者必须叠加**。

</details>

5. **[L2 · 算法与安全]** **为什么死循环检测不能只比对 `tool_name` 或 `str(args)`？面对「模型交替调用工具 A 和工具 B（乒乓循环）」以及「每轮微调参数却连续撞上同一个 HTTP 403」，应如何升级检测器？**

<details>
<summary>参考思路与关键要点</summary>

- **为何不能只比 `tool_name`**：正常探索常连续调用同一工具（如连续读取 6 个不同源码文件、分页检索日志），仅比工具名会严重误杀。
- **为何不能只比 `str(args)`**：Python 字典保序，模型把 `{"a":1,"b":2}` 换序输出成 `{"b":2,"a":1}` 就会绕过 `str(args)`；必须用递归 `json.dumps(args, sort_keys=True, separators=(",", ":"))` 计算规范化哈希。
- **对抗乒乓循环与持续 403**：① 用滑动窗口 `deque(maxlen=8)` 统计签名频次而非只比对上一步，自动捕获 `A → B → A → B` 周期 2 乒乓；② 叠加第二维度**错误指纹窗口** `(tool_name, error_class)`，当同一工具连撞 3 次 `PermissionError`/`403` 时无论参数如何微调都果断熔断；③ 坚持「第 2 次注入警告、第 3 次硬熔断」的分级干预平衡成功率与成本。

</details>

6. **[L2 · 并发排障]** **在线上 Python 3.12 服务中，某工程师在工具调用处写了 `except BaseException:` 并用裸 `asyncio.create_task()` 并发派发多工具。当用户点击前端“停止生成”断开 SSE 后，系统会发生哪两类连锁并发 Bug？如何根治？**

<details>
<summary>参考思路与关键要点</summary>

- **Bug 1（幽灵会话继续烧钱）**：Python 3.8+ 中 `asyncio.CancelledError` 继承自 `BaseException` 而非 `Exception`。`except BaseException:` 会把前端断连触发的取消信号当普通异常吞掉并拼成错误观测回灌模型，导致幽灵会话在后台继续发起多轮 LLM 请求。
- **Bug 2（孤儿协程与 FD 泄漏）**：裸 `create_task()` 派发的子工具协程未与父作用域绑定生命周期，父任务异常或退出后，子协程内的 `httpx` 连接与子进程继续挂起运行，数小时内耗尽连接池与文件描述符。
- **根治方案**：① 工具兜底严格收窄为 `except Exception:`，仅在顶层做 `except asyncio.CancelledError:` 发 `ABORTED` 事件并**必须 `raise`**；② 用 `async with asyncio.TaskGroup() as tg:` 托管并发工具，确保取消自动向下广播并等待所有子协程 `finally` 释放资源完毕；③ CI 强制纳入「ACTING 中途 `task.cancel()` + 断言 `orphan_tasks == 0`」回归测试。

</details>

7. **[L3 · Staff 级三轮深度追问链]** **假设你正在负责一个日均 500 万次调用的多租户企业 Agent Runtime 平台。请依次回答下面三轮层层递进的架构拷问：**
   - **追问 A（单机控制平面）**：在当前显式 FSM 之上，如果同一批 `tool_calls` 中同时包含 2 个只读查询工具和 1 个不可逆写工具（如 `refund_payment`），直接全部塞进一个 `asyncio.TaskGroup` 并发执行会引发什么严重事故？你如何设计执行调度语义？
   - **追问 B（万级并发与背压治理）**：当平台上同时有 20,000 个流式 Agent 会话在跑，如果某个慢前端客户端卡死不读 SSE 缓冲区（类似 `openai-agents-python` 的队列事件泵），或者租户瞬时并发打爆下游 LLM RPM 配额，你的事件流与状态机应如何实现背压（Backpressure）与优雅降级？
   - **追问 C（跨进程崩溃与幂等续跑）**：当承载第 5 步 `ACTING` 状态的 K8s Pod 在 `refund_payment` 已经向支付网关发出请求、但尚未把 `OBSERVING` 写入 Checkpoint 的那一毫秒突然 OOM 崩溃时，新拉起的 Pod 重跑这一步会造成什么灾难？如何从状态机协议层彻底杜绝“重复扣款”？

<details>
<summary>Staff 级三轮追问参考架构解答</summary>

- **追问 A 解答（读写分类与屏障调度）**：
  - **风险**：① `TaskGroup` 中若只读工具 A 抛出未捕获致命异常（或被取消），正在并发执行的 `refund_payment` 可能已在远端落账却被本地取消丢失回执，引发**部分提交状态撕裂**；② 若写操作依赖读操作的最新结果，并发会造成语义竞态。
  - **调度设计**：在 Tool 元数据中强制声明 `side_effect: Literal["readonly", "idempotent_write", "non_idempotent_write"]` 与 `requires_approval: bool`。`ACTING` 阶段采用**分段屏障调度（Barrier Scheduling）**：同批只读工具归组进 `TaskGroup` 并发执行；所有写工具严格串行排队，且高风险写工具在进入 `ACTING` 前先将 FSM 迁移至 `AWAITING_APPROVAL` 暂停等待人工审批签名后再放行。

- **追问 B 解答（有界队列、流控背压与分层熔断）**：
  - **防慢消费者撑爆内存**：绝不使用无界 `asyncio.Queue()`（无界队列遇到慢前端会瞬间把数万个大事件堆爆 Worker 内存）。采用**有界队列 + 分级丢弃策略**：对可丢弃的细粒度 `llm_delta` 令牌事件启用合批（coalescing）或慢客户端超时断连；对关键状态迁移事件（`phase_changed` / `tool_finished`）始终先异步落盘到持久化事件日志，前端断线重连后凭 `Last-Event-ID (seq)` 补拉，彻底把“执行生命期”与“前端 TCP 连接生命期”解耦（可配置断连即取消 vs 后台继续完成）。
  - **租户级配额与并发整形**：在 `THINKING` 入口接入分布式令牌桶（按租户维度限制并发 Run 数、每分钟 RPM/TPM 及小时级 USD 硬顶）；遇到下游 429 时不占着工作协程死等，而是根据 `Retry-After` 抖动退避并在事件流发射 `rate_limited` 通知前端，超限直接降级至备用模型路由。

- **追问 C 解答（At-Least-Once 崩溃窗口与端到端幂等契约）**：
  - **灾难场景**：支付网关已扣款成功，但回执尚未写入 Agent Checkpoint 时 Pod 崩溃；重启恢复时状态机只看到停留在 `THINKING → ACTING` 之前，重放第 5 步就会发起第二次 `refund_payment` 造成**双倍退款资金损失**！
  - **三步架构根治（衔接 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/) 与 [tool-gateway](/notes/01-agent-infra-basics/tool-gateway/)）**：
    1. **预写意向日志（Write-Ahead Intent）**：在真正调用 `refund_payment` **之前**，FSM 先将 `(run_id, step=5, tool_call_id, canonical_args)` 原子落盘生成确定性幂等键 `idempotency_key = sha256(f"{run_id}:{step}:{tool_call_id}")`；
    2. **Tool Gateway 幂等表与下游透传**：所有写工具必须携带该 `idempotency_key` 经由 Tool Gateway 调用下游支付 API（如 Stripe `Idempotency-Key` Header）；重启重放时，网关或下游识别到相同键直接返回第一次已扣款的缓存结果，绝不二次执行；
    3. **人工对账兜底状态**：对于不支持幂等键的遗留外部写接口，一旦在“已发请求未落回执”窗口发生崩溃，恢复引擎严禁自动重试，必须将状态机置为 `SUSPENDED_NEEDS_RECONCILIATION` 交由人工/对账作业核查后决策。

</details>
