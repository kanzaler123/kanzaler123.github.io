---
id: multi-agent-orch
title: 多 Agent 异步编排
titleEn: Multi-Agent Orchestration
stage: 可靠编排层
stageEn: Reliability & Orchestration
stageOrder: 1
order: 2
prereqs: [durable-execution]
crossPrereqs: [python-asyncio]
status: todo
deliverable: 实现 Supervisor-Worker 扇出扇入并发编排，带全局配额背压、独立上下文与单分支容错
---

# 多 Agent 异步编排

> **先破除一个迷思**：多 Agent 架构的工程价值，**绝不是**给模型起几个“产品经理/架构师/测试工程师”的文学人设聊天——在同一个共享上下文里让多个角色互相寒暄，只会白烧 Token 且降低准确率。真正需要多 Agent 编排的核心动因只有三个：**并行降墙钟延迟（Wall-Clock Latency）**、**物理隔离上下文防注意力稀释**、以及**按子任务难度做模型与工具权限分层路由**。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把一件大调研拆给几个各自拥有干净笔记本的助手并行去查，同时用限流闸门控制最多几个人同时进机房，哪一个超时掉链子也不影响其余人把成果交上来汇总。
- **生活类比**：要在一小时内调研 5 个竞品仓库，让 1 个人挨个看既慢又容易把 5 份笔记混成一团乱麻；项目经理（Supervisor）把 5 个清晰任务单派给 5 个小组成员（Worker），每人用独立草稿纸查完只交 1 页总结，同时规定会议室只有 2 个座位（Semaphore 并发配额），且哪怕第 4 位同事网络卡死超时，只要凑齐 3 份以上报告（Quorum）项目照样按时交付。
- **极简可跑玩具（17 行体验“并发限流 + 单分支超时隔离 + Quorum 汇总”）**：

```python
import asyncio

sem = asyncio.Semaphore(2)  # 最多同时跑 2 个 Worker

async def run_worker(name: str, delay: float) -> tuple[str, bool]:
    try:
        async with asyncio.timeout(0.1):
            async with sem:
                await asyncio.sleep(delay)
                return name, True
    except TimeoutError:
        return name, False

async def main():
    jobs = [("repoA", 0.03), ("repoB", 0.03), ("repoC", 0.03), ("slowD", 0.5)]
    res = await asyncio.gather(*(run_worker(n, d) for n, d in jobs))
    ok = [n for n, s in res if s]
    print(f"成功={ok}, 降级交付={len(ok) >= 3}")

asyncio.run(main())
```

- **进入本节前记住这 3 个词**：
  1. **上下文隔离（Context Isolation）**：子 Worker 在自己的局部上下文里试错探索，只回传浓缩摘要 + Artifact 句柄，防污染主控窗口。
  2. **全局背压与预算池（Semaphore & Budget Pool）**：限制同时在飞请求数并原子扣减共享 Token 预算，防 429 限流与费用雪崩。
  3. **部分失败容错（Partial-Failure Quorum）**：单分支超时或抛错只标记该分支失败，绝不连坐作废其余健康分支。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

随着深度研究（Deep Research）与大型代码库重构任务普及，单 Agent 串行循环会撞上三堵硬墙：

1. **串行 IO 的墙钟延迟灾难**：调研 6 个开源仓库架构，每个仓库需执行 8 次搜索与代码读取（耗时 ~25s）。单 Agent 顺序执行需要 150 秒以上，而并发扇出到 6 个独立 Worker 可把总墙钟时间压到 ~35 秒。
2. **上下文窗口污染与注意力衰减（Context Rot）**：把 6 个仓库的 40 个源码文件全部塞进单个 Agent 的对话历史，输入很快冲破 120K Token——不仅 Prefill 费用和 TTFT 呈非线性暴涨，早期无关报错还会严重干扰后续综合推理。
3. **无治理并发引发的系统级雪崩**：一旦简单用 `asyncio.gather(*[run_worker(t) for t in tasks])` 放飞 20 个子 Agent，立刻会遭遇：上游 API 触发 `429 Too Many Requests` 连锁重试、单次请求烧穿单日费用预算、某个子 Worker 陷入死循环把整个 `gather` 永久卡死（木桶效应），或两个 Agent 互相推诿陷入 Ping-Pong 死循环。

```mermaid
flowchart TD
    U["用户复杂任务 (Research / Refactor)"] --> SUP["Supervisor 编排器 (规划 + 汇总)"]
    SUP -->|"下发结构化 TaskBrief"| GATE["全局背压网关 (Semaphore + 共享费用池)"]
    GATE --> W1["Worker-1 (独立上下文 + 局部工具)"]
    GATE --> W2["Worker-2 (独立上下文 + 局部工具)"]
    GATE --> W3["Worker-3 (独立上下文 + 局部超时)"]
    W1 -->|"ArtifactResult (摘要 + 引用句柄)"| FAN["Partial-Failure Fan-In 汇聚器"]
    W2 -->|"ArtifactResult (摘要 + 引用句柄)"| FAN
    W3 -. "超时/异常 (隔离降级)" .-> FAN
    FAN -->|"已成功子结果 + 缺失声明"| SUP
    SUP --> OUT["最终收敛输出 (带证据溯源)"]
```

## 2. 核心原理深挖

### 2.1 四种主流多 Agent 拓扑与选型权衡

| 编排拓扑 | 控制流特征 | 适用场景 | 核心风险与防线 |
| :--- | :--- | :--- | :--- |
| **Supervisor-Worker（集中调度）** | 主控拆解子任务、派发 Worker、统一汇总 | 深度调研、跨模块代码分析、并行核查 | 主控成为瓶颈；必须用结构化契约压缩回传 |
| **Fan-Out / Fan-In（Map-Reduce）** | 批量并行映射处理 + 归约聚合 | 批量文档审查、多仓库依赖排查 | 慢节点木桶效应；需设置单分支 Deadline 与最低法定数（Quorum） |
| **Pipeline（有向流水线）** | 固定阶段顺序流转（`Plan -> Code -> Verify`） | 确定性较强的工程研发与数据处理 | 前序误差放大；每阶段需强 Schema 与确定性校验门禁 |
| **Handoff / Swarm（去中心化交接）** | 当前 Agent 显式将控制权与最小状态移交给专家 Agent | 客服路由、多领域工单分诊 | 极易出现 A→B→A 乒乓死循环；必须维护全局 `hop_count` 上限 |

### 2.2 上下文隔离与 `TaskBrief -> ArtifactResult` 契约

Anthropic 在 *How we built our multi-agent research system* 中指出，多 Agent 的本质是**通过隔离上下文来扩展总有效 Token 预算**：

- **向下传参（`TaskBrief`）**：只下发清晰的子任务目标、预期输出 Schema、工具边界、步数上限（`max_steps`）和单分支截止时间，**绝不把主控几万 Token 的冗长对话原封不动复制给所有子 Agent**。
- **向上回传（`ArtifactResult`）**：Worker 在自己干净的局部上下文里翻阅 20 个网页、执行 10 次试错代码后，把原始大文档写入共享 Artifact Store（对象存储或本地磁盘路径），只向 Supervisor 返回精炼的结构化结论（如 `< 1500 tokens`）+ 引用 ID（`artifact_uri`）。
- **杜绝“传话筒失真（Telephone Game）”**：不要让 Worker-A 总结给 Worker-B 再总结给 Supervisor，每一跳自然语言转述都会丢失精确代码行号、数字与报错堆栈；关键原始证据应通过 Artifact 句柄直达最终引用层或直接校验。

### 2.3 并发背压、共享配额与部分失败容错

多 Agent 并发系统的稳定性由**全局资源治理层**决定，而非 Prompt：

1. **双层并发背压（Concurrency Backpressure）**：
   - 全局 `asyncio.Semaphore(N)` 限制同时飞在空中的 LLM 请求数（避免打爆 RPM/TPM 限额）；
   - 有界任务队列限制同时活跃的 Worker 数量，防止递归派发子 Agent（Sub-agent Fork Bomb）打穿内存，强制要求 `depth <= max_depth`（生产常设为 `1` 或 `2`）。
2. **原子共享费用/Token 预算池（Shared Budget Pool）**：
   - 单靠给每个 Worker 设限不够——10 个 Worker 各花 0.5 美元就会烧掉 5 美元。必须维护跨协程共享的 `BudgetGuard`：每次发起 LLM 调用前先**预扣预估上限（Reserve）**，返回后按实际 `usage` 结算退还差额；一旦触顶立刻向所有在途 Worker 广播取消信号。
3. **部分失败容错（Partial Failure Tolerance）与 Quorum 收敛**：
   - 严禁使用裸 `asyncio.gather(..., return_exceptions=False)`——1 个分支超时报错会导致其余 4 个已经花钱跑完的结果全部作废。
   - 正确做法：为每个 Worker 单独包裹 `asyncio.timeout(branch_ttl)` 与异常捕获，收集 `list[WorkerOutcome]`。只要成功分支达到最低阈值（如 `success >= ceil(0.6 * total)`），Supervisor 就基于已有结果继续收敛，并在最终输出中诚实标注缺失分支的降级说明。

### 2.4 多 Agent 典型反模式与经济学真相

- **Token 膨胀现实**：Anthropic 实测多 Agent 系统总 Token 消耗通常是单 Agent 的 **3~15 倍**（重复的系统提示词、工具定义、协调开销与探索冗余）。只有在**任务高度可并行拆解**、**单上下文装不下所需信息量**、或**终端用户对墙钟延迟/召回率极端敏感**时，多 Agent 才划算；对于紧密耦合的顺序推理（如修改强依赖的同一段核心算法），单 Agent 往往更便宜也更准确。
- **防御死循环的三道闸门**：全局最大跳数 `max_hops`、单分支 `max_steps`、以及相同工具参数的重复调用检测（Loop Breaker）。

## 3. 工程实战与最小可运行代码

下面实现一个完整的异步 **Supervisor-Worker 扇出扇入编排器**，内置全局并发 `Semaphore`、原子共享 Token 预算池、单分支超时隔离、上下文隔离契约与部分失败降级收敛：

```python
import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskBrief:
    subtask_id: str
    objective: str
    max_steps: int = 4
    timeout_s: float = 2.0


@dataclass
class ArtifactResult:
    subtask_id: str
    ok: bool
    summary: str = ""
    artifact_ref: str = ""
    tokens_used: int = 0
    error: str | None = None
    elapsed_s: float = 0.0


class BudgetExceededError(RuntimeError):
    pass


class SharedBudgetPool:
    """跨并发 Worker 共享的原子 Token 预算池（协程安全）。"""

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.used_tokens = 0
        self._lock = asyncio.Lock()

    async def charge(self, tokens: int) -> None:
        async with self._lock:
            if self.used_tokens + tokens > self.max_tokens:
                raise BudgetExceededError(
                    f"Budget exhausted: {self.used_tokens}+{tokens} > {self.max_tokens}"
                )
            self.used_tokens += tokens


class MultiAgentOrchestrator:
    def __init__(self, max_concurrency: int = 3, token_budget: int = 6000, min_quorum: float = 0.6):
        self.llm_sem = asyncio.Semaphore(max_concurrency)
        self.budget = SharedBudgetPool(token_budget)
        self.min_quorum = min_quorum
        self.artifact_store: dict[str, str] = {}

    async def _mock_llm_call(self, subtask_id: str, step: int) -> tuple[str, int]:
        """受全局 Semaphore 与预算池保护的底层模型调用。"""
        async with self.llm_sem:
            latency = random.uniform(0.15, 0.45)
            # 模拟特定子任务卡死或偶发失败，验证容错能力
            if subtask_id == "sub-slow" and step == 1:
                await asyncio.sleep(5.0)
            await asyncio.sleep(latency)
            if subtask_id == "sub-flaky" and step == 1:
                raise RuntimeError("Upstream 503 Service Unavailable")
            tokens = random.randint(250, 450)
            await self.budget.charge(tokens)
            return f"[{subtask_id}#step{step}] 抽取到关键代码证据与依赖链路", tokens

    async def _run_isolated_worker(self, brief: TaskBrief) -> ArtifactResult:
        """每个 Worker 拥有独立局部上下文，仅回传精炼摘要与 Artifact 引用。"""
        t0 = time.perf_counter()
        local_trace: list[str] = []  # 隔离的局部记忆，不污染 Supervisor
        worker_tokens = 0
        try:
            async with asyncio.timeout(brief.timeout_s):
                for step in range(1, brief.max_steps + 1):
                    obs, tok = await self._mock_llm_call(brief.subtask_id, step)
                    local_trace.append(obs)
                    worker_tokens += tok
            ref = f"artifact://{brief.subtask_id}.log"
            self.artifact_store[ref] = "\n".join(local_trace)
            return ArtifactResult(
                subtask_id=brief.subtask_id,
                ok=True,
                summary=f"完成「{brief.objective}」，共 {len(local_trace)} 步，核心结论已结构化。",
                artifact_ref=ref,
                tokens_used=worker_tokens,
                elapsed_s=round(time.perf_counter() - t0, 3),
            )
        except TimeoutError:
            return ArtifactResult(
                subtask_id=brief.subtask_id,
                ok=False,
                tokens_used=worker_tokens,
                error=f"Timeout after {brief.timeout_s}s",
                elapsed_s=round(time.perf_counter() - t0, 3),
            )
        except Exception as exc:
            return ArtifactResult(
                subtask_id=brief.subtask_id,
                ok=False,
                tokens_used=worker_tokens,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_s=round(time.perf_counter() - t0, 3),
            )

    async def run(self, briefs: list[TaskBrief]) -> dict[str, Any]:
        t0 = time.perf_counter()
        # 所有分支独立容错，不因单个 Worker 失败丢弃已完成分支
        outcomes = await asyncio.gather(*(self._run_isolated_worker(b) for b in briefs))
        succeeded = [o for o in outcomes if o.ok]
        failed = [o for o in outcomes if not o.ok]
        ratio = len(succeeded) / max(len(briefs), 1)
        degraded = len(failed) > 0
        status = "COMPLETED" if ratio >= self.min_quorum else "FAILED_BELOW_QUORUM"
        return {
            "status": status,
            "degraded": degraded,
            "wall_clock_s": round(time.perf_counter() - t0, 3),
            "total_tokens": self.budget.used_tokens,
            "succeeded": [o.subtask_id for o in succeeded],
            "failed": {o.subtask_id: o.error for o in failed},
            "supervisor_inputs": [
                {"id": o.subtask_id, "summary": o.summary, "ref": o.artifact_ref} for o in succeeded
            ],
        }


async def main() -> None:
    briefs = [
        TaskBrief("sub-repo-a", "分析仓库 A 的调度队列", max_steps=3, timeout_s=2.0),
        TaskBrief("sub-repo-b", "分析仓库 B 的存储 WAL", max_steps=3, timeout_s=2.0),
        TaskBrief("sub-repo-c", "分析仓库 C 的网络超时策略", max_steps=3, timeout_s=2.0),
        TaskBrief("sub-slow", "模拟慢查询分支触发超时降级", max_steps=3, timeout_s=1.0),
        TaskBrief("sub-flaky", "模拟下游 503 异常分支", max_steps=3, timeout_s=2.0),
    ]
    orch = MultiAgentOrchestrator(max_concurrency=3, token_budget=8000, min_quorum=0.6)
    report = await orch.run(briefs)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

把 **Anthropic 工程复盘（*How We Built Our Multi-Agent Research System*）**、**`langchain-ai/langgraph`**、**`OpenHands/OpenHands`** 以及 **Microsoft Research 论文 `microsoft/ParrotServe`（OSDI '24）** 融会贯通，可以提炼出多 Agent 异步编排的统一第一性原理模型：**多 Agent 并不是“角色扮演聊天室”，而是跨越「应用编排层」与「推理调度层」的分布式有向无环图（Agent DAG）压缩与并行计算系统。**

在这一统一框架下，不同来源恰好各自打通了一层关键瓶颈：

1. **经济学与扩展定律（Anthropic Research System 量化真相）**：
   - 在复杂的开放式深度研究基准（BrowseComp）中，Anthropic 回归分析显示**三大因素解释了 95% 的性能方差，其中仅总 Token 预算就独占 80%**（其余为工具调用次数与底座模型选择）。
   - 多 Agent 架构的本质是一种 **Test-Time Compute 并行扩容手段**：通过给每个 Subagent 分配独立的上下文窗口，系统能够突破单窗口的注意力容量天花板，同时并行探索多个正交子问题（在内部研究评测中，Claude Opus 4 Lead + Claude Sonnet 4 Subagents 比单 Claude Opus 4 提升 **90.2%**）。
   - **必须付出的算力代价**：相比普通单轮 Chat，多 Agent 研究系统的总 Token 消耗平均放大约 **15 倍**（相比单 Agent 循环放大约 **4 倍**）。因此，**多 Agent 只在任务价值高、信息面广、子任务松耦合可并行时成立**；遇到强顺序状态耦合任务（如改动同一个核心算法模块），单 Agent 不仅便宜数倍，准确率往往更高。
2. **上下文边界与抗“传话筒失真（Telephone Game）”法则**：
   - 对比 Anthropic 的 **Orchestrator-Worker 压缩回传**、LangGraph 的 **Subgraph 私有状态隔离** 与 OpenHands 的 **共享 EventStream 委托**，三者共同揭示了一条通信带宽定律：向上游汇总只能传 **精炼结构化摘要（Summary）+ 外部 Artifact 句柄（Pointer）**，绝不能把几十 KB 原始网页/报错日志原样塞回主控上下文；而需要精确代码/引用核验时，下游应通过 Artifact 文件/存储直接读取原始产物，绕过中间 Agent 的多次自然语言转述。
3. **跨层协同（从应用 DAG 到推理引擎 KV 调度）**：
   - 传统编排框架（LangGraph / OpenHands）把底层 LLM 当成孤立黑盒 API，导致并发扇出的 6 个 Subagent 被网关随机散射到不同 GPU 节点，重复 Prefill 相同的 System Prompt、Tool Schema 与背景文档；而 **`ParrotServe`（OSDI '24）** 揭示了打破隔离墙的方向——把多 Agent 的 **DAG 依赖拓扑与共享前缀结构** 显式暴露给推理引擎，解锁共享前缀 KV 复用与关键路径优先调度。

| 维度 | Anthropic Research System | `langchain-ai/langgraph` | `OpenHands/OpenHands` | `microsoft/ParrotServe` |
| :--- | :--- | :--- | :--- | :--- |
| **抽象层级** | 生产研究编排架构 | 应用层显式有向状态图 | 通用编码 Agent 事件流运行时 | 应用-推理协同调度引擎 |
| **并发扇出原语** | Lead Agent 并行工具调用派生 Subagents | `Send(node_name, sub_state)` 动态 Map-Reduce | `AgentDelegateAction` 层级委托（当前以层级切换为主） | `pfunc` + `SemanticVariable` 自动构建并发数据流 DAG |
| **状态与上下文策略** | 独立子上下文 + 外部 Memory 存计划 + 压缩摘要回传 | Subgraph 私有 Schema + `Annotated[list, reducer]` 归约 | 共享 `EventStream` + 按委托边界切分视图 | 保留 Prompt 模板与变量占位符，下沉至 KV Cache 共享 |
| **核心优化目标** | 召回覆盖度与墙钟加速 | 确定性编排、容错回放与无冲突汇聚 | 异构专家分工（如 `CodeActAgent` 委托 `BrowsingAgent`） | 跨多 Agent 请求的端到端延迟（JCT）与前缀重算消除 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `langchain-ai/langgraph`：`Send` API 动态扇出、子图状态隔离与 Reducer 归约

- **核心模块路径**：
  - `libs/langgraph/langgraph/types.py`：`Send` 对象定义（封装目标 `node` 名与注入的局部 `arg` 载荷）。
  - `libs/langgraph/langgraph/graph/state.py` & `libs/langgraph/langgraph/pregel/`：条件边解析 `list[Send]` 并行调度子任务，以及基于 `Annotated` 的 Channel Reducer 合并逻辑。
- **核心机制与数据流**：
  - **动态 Map-Reduce（`Send` API）**：传统静态图在编译时必须写死分支数量，但调研任务的拆解子主题数在运行时才由 Supervisor 决定。LangGraph 允许条件边函数在运行时返回任意长度的 `[Send("worker_node", {"topic": t}) for t in state["subtopics"]]`；Pregel 引擎在同一个 Superstep 中自动并行调度所有 `Send` 实例，且每个分支只接收自己专属的局部输入字典，天然实现**下游上下文物理隔离**。
  - **无锁安全 Fan-In（Reducer Annotations）**：多个并发 Worker 同时向主状态写入结果时，若字段使用默认 `LastValue` Channel 会直接抛出 `InvalidUpdateError`（并发写冲突）。正确解法是在主图 `TypedDict` 中声明归约器，如 `worker_results: Annotated[list[ArtifactResult], operator.add]`（对应底层 `BinaryOperatorAggregate` Channel），让引擎按确定性任务序无冲突地拼接所有分支产物。
  - **Subgraph 隔离取舍**：子图可定义独立于父图的私有 `SubgraphState`（包含 `scratchpad`、`raw_tool_logs` 等高频脏数据），仅在入口与出口显式映射极少量共享键，避免子 Agent 试错过程污染主图 Checkpoint 体积。

#### 2) `OpenHands/OpenHands`：`AgentDelegateAction` 层级委托与统一事件流

- **核心模块路径**：
  - `openhands/events/action/agent.py`：`AgentDelegateAction(agent: str, inputs: dict)` 定义。
  - `openhands/controller/agent_controller.py`：`AgentController` 维护子控制器 `self.delegate`，管理委派生命周期、全局步数/预算配额继承与 `AgentDelegateObservation` 回传。
  - `openhands/events/stream.py`：`EventStream` 统一事件总线，串联所有 Action 与 Observation。
- **工程机制与取舍**：
  - 当通用型 `CodeActAgent` 遇到复杂前端交互或长链路网页检索时，并不硬塞全部浏览器控制 Prompt 到自身上下文，而是发出 `AgentDelegateAction(agent="BrowsingAgent", inputs={"task": ...})`。
  - `AgentController` 拦截该 Action 后在当前控制器下挂载一个子 `AgentController`（`self.delegate`），共享底层同一个 Docker Sandbox Runtime 与全局迭代预算上限（防止递归委托突破成本防线），但给 `BrowsingAgent` 注入独立的专业系统提示词与受限动作空间；子 Agent 完成后发出 `AgentFinishAction`，父控制器将其精炼输出包装为 `AgentDelegateObservation` 写回父级历史并销毁子控制器。
  - **取舍洞察**：相比自由对话式 Swarm，OpenHands 的层级委托保证了**单一执行沙箱的一致性**（父子不会并发改坏同一个 Git 工作区），代价是当前默认以串行委派为主，若需大规模并行研究必须显式引入独立的只读沙箱副本。

#### 3) `microsoft/ParrotServe`：`SemanticVariable`、`ServeCore` 与推理层 DAG 感知调度

- **核心模块路径**：
  - `parrot/frontend/pfunc/`：`SemanticVariable` 与 `@pfunc` 语义函数装饰器前端，保留多 Agent 工作流的符号化变量依赖图，而非在客户端提前拼成不透明字符串。
  - `parrot/serve/core.py`（`ServeCore`）与 `parrot/serve/graph/`：实时数据流分析（JIT Data-Flow Analysis）、DAG 关键路径调度与请求聚合路由。
  - `parrot/engine/`：分布式推理 Worker，暴露上下文级 `Fill`（前缀预填充）与 `Gen`（解码生成）原语以及共享前缀 **Two-Phase Attention** 计算。
- **核心洞察**：在朴素 OpenAI API 模式下，5 个并发 Worker 发送给推理集群的请求彼此割裂，调度器只能按 FCFS（先来先服务）排队，经常出现“某个已完成 4/5 的 Workflow 的最后 1 个关键路径 Worker 被另一个刚启动的批量任务堵在队尾”的严重尾延迟问题。`ServeCore` 拿到整张 DAG 后，自动把共享同一 `SemanticVariable`（如公共背景文档/System Prompt）的 Worker 亲和调度到同一 GPU 节点复用 KV Cache，并按整条应用的端到端剩余关键路径动态提权，把吞吐和 JCT 同时推向帕累托前沿。

### 4.3 核心论文精要与复现桥梁

1. **Anthropic Engineering — *How We Built Our Multi-Agent Research System*（2025）**：
   - **核心问题**：单 Agent 在需要跨多源广度探索、不断动态调整检索方向的深度研究任务中，既受限于串行墙钟时间，又受限于单上下文窗口的注意力衰减与工具噪声污染。
   - **核心机制与工程经验**：采用 **Lead Researcher（Opus）+ Parallel Subagents（Sonnet）+ CitationAgent** 三层分工；Lead 先制定检索策略并将计划持久化到外部 Memory（防止上下文突破 200K 被截断），再按任务复杂度动态给出明确缩放启发式（简单查证 1 Agent / 3~10 次工具调用，深度对比 2~4 Subagents / 各 10~15 次，复杂研究 10+ Subagents 明确划定正交职责边界与输出格式，防止重复搜索）；最终由专门的 CitationAgent 基于原始文档核对引用，避免主控幻觉编造来源。
   - **关键量化结论**：多 Agent 系统在内部研究评测上较单 Agent 提升 **90.2%**，但总 Token 消耗约为普通对话的 **15 倍**（单 Agent 的 **4 倍**）；必须采用「先宽泛短查询、再聚焦深挖」的搜索 Prompt 策略，并用工具描述工程替代堆砌冗长规则。
2. **Parrot — *Efficient Serving of LLM-based Applications with Semantic Variable*（Lin et al., OSDI 2024）**：
   - **核心问题**：现有推理服务（vLLM / Orca）仅以单次孤立请求（Request-level）为单位调度，丢失了多 Agent 应用内部的**共享上下文结构**与**跨请求 DAG 依赖关系**，导致大量重复前缀计算与严重的队头阻塞（Head-of-Line Blocking）。
   - **核心机制与公式直觉**：引入 **Semantic Variable** 作为应用与推理引擎之间的共享中间表示，将多个请求间的公共前缀提取为共享 KV 节点，并在解码注意力中采用 **Two-Phase Attention**（先对共享前缀统一算一次，再与各分支私有上下文合并）：设共有 $B$ 个并发子 Agent 共享长度为 $L_{\text{shared}}$ 的背景前缀、各自拥有 $L_{\text{priv}}$ 私有上下文，朴素方式需重复计算 $B \cdot L_{\text{shared}}$ 的 Prefill 并加载 $B$ 份前缀 KV，而前缀共享将前缀 Prefill 降至 $1 \times L_{\text{shared}}$，有效 KV 显存占用从 $O(B(L_{\text{shared}} + L_{\text{priv}}))$ 压缩至 $O(L_{\text{shared}} + B \cdot L_{\text{priv}})$。
   - **单机 / 本地最小复现桥梁**：无需分布式集群，直接在本地结合本节 Lab 2 的 Supervisor + 3-Worker 基准与单卡 SGLang/vLLM（开启 Automatic Prefix Caching）：① 固定同一份 4K Token 背景文档与 System Prompt，比较「每个 Worker 头部插入不同随机 ID（破坏前缀）」vs「共享完全一致前缀 + 尾部追加子任务」的端到端墙钟时间与缓存命中率；② 在本地构造一个含 2 条串行依赖链与 6 条独立分支的并发模拟队列，对比 FCFS 调度 vs 关键路径优先（Critical-Path First）调度下的多 Agent 作业平均完成时间（JCT）。
3. **跨阶段衔接**：
   - 容错底座见 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/)（为每个并发 Worker 分支落盘增量写入，避免单分支失败拖累已完成的其余分支重跑）；
   - 并发诊断见 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/)（用 `contextvars` 隔离并发协程的父子 Span，在瀑布图中秒定位尾延迟木桶分支）；
   - 推理层前缀调度深挖见阶段 5 的 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/)（结合 RadixAttention、Parrot、Mooncake 与 Continuum 打通应用编排与 GPU KV 管理）。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 权威工程复盘 | Anthropic, *How We Built Our Multi-Agent Research System* | Orchestrator-Worker 拓扑、Token 预算解释 80% 方差、~15× Token 放大倍数、搜索规模启发式与抗传话筒失真 | [Anthropic Engineering Blog](https://www.anthropic.com/engineering/multi-agent-research-system) |
| 标杆源码 | `langchain-ai/langgraph` | `Send` API 动态 Map-Reduce 扇出、Subgraph 私有状态隔离、`Annotated` Reducer 无冲突 Fan-In | [`libs/langgraph/langgraph/types.py`](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/types.py) |
| 标杆源码 | `OpenHands/OpenHands` | `AgentDelegateAction` 层级委托、子 `AgentController` 生命周期与共享 `EventStream` 预算继承 | [`openhands/controller/agent_controller.py`](https://github.com/OpenHands/OpenHands/blob/main/openhands/controller/agent_controller.py) |
| 顶会论文 & 源码 | Parrot (OSDI 2024) · `microsoft/ParrotServe` | `SemanticVariable` / `pfunc`、`ServeCore` DAG 关键路径调度与 Two-Phase Attention 共享前缀优化 | [`microsoft/ParrotServe`](https://github.com/microsoft/ParrotServe) · [OSDI '24 Paper](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan) |

## 5. 知识掌握清单
- [ ] 清晰对比 Supervisor-Worker、Fan-Out/Fan-In、Pipeline、Handoff 四种拓扑的控制流与适用边界
- [ ] 能从注意力稀释与 Token 经济学出发，论证子 Agent 独立上下文 + `TaskBrief -> ArtifactResult` 契约的必要性
- [ ] 掌握全局 `asyncio.Semaphore` + 共享原子费用/Token 预算池的并发背压实现，防止 429 雪崩与费用失控
- [ ] 能设计单分支 Deadline、异常隔离与 Quorum 部分失败降级策略，避免同步扇入的木桶效应
- [ ] 识别并拦截多 Agent 反模式：无限递归派生（Sub-agent Fork Bomb）、A↔B 乒乓死循环、传话筒信息失真
- [ ] 能量化评估同一任务下「单 Agent 串行」与「多 Agent 并行」的墙钟延迟、总 Token 成本与质量收益比
- [ ] 理解如何将多 Agent 的每个子分支与第 1 节的 Durable Execution 结合，做到某分支失败后仅重跑失败分支

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node multi-agent-orch` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：带全局背压与部分失败容错的 Supervisor-Worker 编排器
1. 基于你的 `mini_harness` 与上文骨架，在 `./labs/supervisor_orch.py` 中接入真实本地/云端 LLM API 与文件搜索工具，完成一个复杂任务（例如同时剖析 4 个开源模块的设计并汇总对比报告）。
2. 强制配置 `Semaphore(3)`、全局费用上限（如 `max_usd=0.20` 或 `max_tokens=15000`）、单分支 `timeout=30s` 以及 `max_depth=1`。刻意给其中一个 Worker 注入错误路径或超长延迟，观察主控是否在超时后隔离该分支、回收并发槽位，并基于其余 3 个成功分支输出带“降级说明”的最终报告。
3. **常见坑点**：切记不要在持有 `Semaphore` 时等待子任务或进行长时间本地磁盘/审批阻塞（否则会出现并发死锁）；预算预扣必须在发起请求前原子检查，不能等全部请求返回后才事后算账。

### Lab 2：单 Agent 串行 vs 3-Worker 并行的量化对照实验
1. 设计同一组 5 个多源信息综合任务，分别用「单 Agent 串行执行」和「Supervisor + 3 并发 Worker」各跑 3 次，记录到 `./labs/orch_benchmark.md`。
2. **输出核心指标对照表**：端到端墙钟时间（P50/P95）、总 Input/Output Token 消耗、Peak 上下文长度（最大单次请求 Input Tokens）以及人工盲评输出完整性。
3. **验证预期**：验证 3-Worker 架构下墙钟时间显著缩短（通常 1.8x~2.8x 加速）、单次请求峰值上下文明显更低，同时定量观察总 Token 膨胀倍数并给出“何时该退回单 Agent”的工程判定阈值。

## 7. 过关自检题（含折叠参考要点）

1. **多 Agent 并行确实能缩短端到端墙钟延迟，但为什么总 Token 消耗往往反而比单 Agent 高出 2~5 倍？什么场景下这笔钱花得值？**

<details>
<summary>参考思路与关键要点</summary>

- **Token 膨胀根源**：每个 Worker 都要独立携带一份 System Prompt 与工具 Schema 定义（如果未做好跨 Worker 的 Prompt Prefix 复用则每次重算）；各分支之间缺乏实时共享记忆，容易对公共背景产生重复检索；此外还多了 Supervisor 规划拆解与最终汇总两段额外推理开销。
- **高价值场景**：① 任务需要覆盖的海量信息超过单个上下文窗口的有效注意力甜点区（如同时深度调研 5+ 独立来源）；② 业务对端到端响应延迟极其敏感，愿意用 Token 换取并发墙钟加速；③ 子任务可以路由给更便宜的小模型并发处理，主控用强模型汇总，反而能优化总成本。

</details>

2. **为什么要让子 Agent 把大段中间过程留在自己的局部上下文里，只向主控返回压缩后的结构化结论或 Artifact 句柄？**

<details>
<summary>参考思路与关键要点</summary>

- **防止主控上下文爆炸与污染**：子 Agent 在执行过程中通常伴随大量试错（报错堆栈、翻页日志、无关网页片段），如果全部回灌主控，会迅速撑爆上下文预算并引发“Lost in the Middle”注意力退化。
- **避免传话筒失真（Artifact 句柄的妙用）**：单纯只传自然语言摘要容易丢失精确证据；结合「短摘要 + 持久化 Artifact URI 句柄」，Supervisor 既保持极低的推理负担，又能在需要核查细节或生成最终引用时按需精准回查原文。

</details>

3. **扇出 5 个子 Agent 时，如果其中 1 个卡死或持续报错，编排层应该如何防止它拖垮整条任务？**

<details>
<summary>参考思路与关键要点</summary>

- **故障隔离**：绝不在主干用无异常处理的全量 `gather`，而是给每个分支包裹独立 `asyncio.timeout` 和 `try/except`，将失败转化为结构化 `ArtifactResult(ok=False, error=...)`。
- **防止尾延迟木桶效应**：设置分层的单分支超时与最大重试次数；当已完成分支达到法定比例（Quorum）且剩余慢分支超时，立即取消慢分支释放 `Semaphore` 槽位并推进 Fan-In 汇总。
- **优雅降级与可观测性**：Supervisor 显式获知缺失分支的原因，在最终交付物中标明覆盖盲区，或结合 Durable Execution 仅对失败分支发起定向补偿重跑。

</details>

4. **在多 Agent 系统中，如果允许 Worker 动态派生子 Worker，可能引发什么生产事故？如何在运行时层面彻底封死？**

<details>
<summary>参考思路与关键要点</summary>

- **生产事故（Sub-agent Fork Bomb）**：模型把一个模糊任务不断“拆小再委派”，呈指数级派生出几十上百个子 Agent，瞬间打穿 API 速率限制、内存与账单上限。
- **运行时硬约束**：① 在执行上下文中传递不可篡改的 `depth` 与全局 `remaining_subagents` 计数器，达到 `max_depth`（通常为 1~2）时从工具列表中**彻底移除**派生工具；② 所有层级的 Worker 强制共享同一个全局 `Semaphore`、总费用池和总任务 Deadline（由根 Context 向下传播）。

</details>
