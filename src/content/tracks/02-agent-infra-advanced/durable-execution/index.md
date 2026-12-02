---
id: durable-execution
title: 持久化执行与断点续跑
titleEn: Durable Execution & WAL
stage: 可靠编排层
stageEn: Reliability & Orchestration
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [agent-loop-fsm, minimal-harness]
status: todo
deliverable: 用 SQLite WAL/Checkpoint 实现崩溃续跑与挂起审批，强杀进程重启后零重复调用已完成步骤
---

# 持久化执行与断点续跑

> **为什么是生产 Agent 的分水岭**：单机 Demo 里的 `while True` 循环把全部状态放在 Python 内存里；一旦长程 Agent 任务跑到第 18 分钟（耗时 40 次工具调用、烧掉数万 Token）时遭遇容器 OOM、节点滚动发布、上游 504 或长达 4 小时的人工审批，内存态运行时会瞬间归零——要么任务丢失，要么从头重跑导致**双倍账单与重复扣款/发信**。持久化执行（Durable Execution）把易失的执行栈变成可恢复的状态机。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把 Agent 每做完一步的结果立刻记进硬盘账本，哪怕机器突然断电重启，也只从断掉的那一步接着跑，绝不重复扣款或重烧前面花过的 Token。
- **生活类比**：打单机 RPG 闯 10 关，如果不存档，第 9 关停电就得从第 1 关重打；更可怕的是，现实里第 2 关是“给客户打款 500 元”，从头重打一遍就会重复打款！**持久化执行**就是每过一关先写不可篡改的通关存档（WAL），重启时直接读档秒跳前 8 关，连等审批都能先关机释放内存、明天再读档接着打。
- **极简可跑玩具（16 行体验“写账本 → 模拟崩溃 → 重启跳过已完成步骤”）**：

```python
wal_disk, charge_count = {}, 0

def run_step(step_id: str, fn):
    if step_id in wal_disk:
        return wal_disk[step_id]  # 命中账本，零重复执行！
    res = fn()
    wal_disk[step_id] = res
    return res

def charge_card():
    global charge_count; charge_count += 1; return "tx_001"

# 第一次运行：扣款成功后崩溃
tx1 = run_step("step1_charge", charge_card)
# 重启重放：step1 命中 WAL 直接返回，不会二次扣款
tx2 = run_step("step1_charge", charge_card)
print(f"重启前后结果一致={tx1 == tx2}, 实际扣款次数={charge_count}")
```

- **进入本节前记住这 3 个词**：
  1. **预写日志（WAL / Checkpoint）**：先持久化落盘再推进状态，进程强杀或断电后按账本精准恢复。
  2. **记忆化重放（Memoized Replay）**：重启后已完成的步骤直接返回落盘结果，零真实 LLM/工具二次调用。
  3. **确定性幂等键（Idempotency Key）**：用 `(run_id, step_id)` 算固定编号传给外部写接口，堵住“远端已成功但本地未提交前崩溃”的临界窗口。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

把 PyTorch 训练类比到 Agent Infra：训练 70B 模型绝不可能不存 Checkpoint，因为单卡故障的期望间隔远小于总训练时长。长程 Agent 同理，且风险比训练更苛刻——**训练重算只是浪费算力，而 Agent 工具调用带有不可逆外部副作用（External Side Effects）**：

1. **崩溃重跑的成本与副作用爆炸**：一个 Coding Agent 已经完成了代码检索、修改 5 个文件、跑通单测并提交 PR，在第 12 步发 Slack 通知前 Pod 被驱逐。若无持久化，重启后重新推理 12 步，不仅白烧数美元 Token，还可能二次执行 `create_pr` 或 `refund_order`。
2. **长时等待拖垮工作进程（Human-in-the-Loop）**：生产高危操作（删库、转账、发生产公告）必须等待人工审批，耗时可能是 3 分钟也可能是 2 天。若用一个存活的 `asyncio.Task` 在内存中 `await approval_event.wait()`，发布重启一次所有审批中的任务全部丢失。
3. **排障黑盒**：仅覆盖保存“最新一份 `messages` JSON”只能看到死后现场，无法回答“第 6 步究竟是工具超时重试了，还是模型第一次输出了非法 JSON”。

```mermaid
flowchart TD
    S["启动/恢复 Run (run_id)"] --> L["加载 WAL 事件日志 (events)"]
    L --> R["重放已完成事件重建状态 (Memoized Replay)"]
    R --> D{"下一步 step_k 是否已落盘?"}
    D -- "是 (STEP_COMPLETED)" --> H["直接命中缓存结果 (零 LLM/工具调用)"]
    H --> D
    D -- "否 (需执行)" --> W1["预写 STEP_STARTED (含 idempotency_key)"]
    W1 --> T{"步骤类型"}
    T -- "自动步骤 (LLM / Tool)" --> EX["执行外部 Activity (透传幂等键)"]
    EX --> W2["事务写入 STEP_COMPLETED + Snapshot"]
    W2 --> D
    T -- "人工审批 (Human Gate)" --> W3["写入 RUN_SUSPENDED 并释放进程内存"]
    W3 --> EV["外部回调写入 APPROVAL_GRANTED"]
    EV --> S
```

> **前置基础速览（分布式容错与数据库事务最小直觉）**：持久化执行直接复用数据库与分布式系统的三大基石——
> 1. **WAL（Write-Ahead Logging，预写日志）**：先顺序追加不可变事件日志再更新内存/快照，崩溃后重放日志即可确定性还原状态；
> 2. **At-least-once 与幂等键（Idempotency Key）**：网络超时下你无法分辨“对方没收到请求”还是“对方执行完但回包丢了”，因此引擎默认提供至少一次投递，必须靠 `(run_id, step_id)` 幂等键让下游副作用工具实现业务级 Exactly-once；
> 3. **状态机确定性**：重放历史事件时，随机数、当前时间 `datetime.now()` 或外部 API 调用不能直接写在编排主逻辑里，必须封装为被日志记录的 Activity。

## 2. 核心原理深挖

### 2.1 Event Sourcing 与 SQLite WAL 表结构设计

持久化执行的核心不在于“存结果”，而在于用 **不可变追加日志（Append-Only Event Log）** 记录每一次状态跃迁，再辅以定期快照（Checkpoint）加速启动：

| 表名 | 核心字段 | 工程职责与约束 |
| :--- | :--- | :--- |
| `runs` | `run_id (PK)`, `status`, `current_step`, `input_json`, `updated_at` | 任务元信息与粗粒度生命周期（`RUNNING / SUSPENDED / COMPLETED / FAILED`） |
| `events` | `seq (PK)`, `run_id`, `step_idx`, `event_type`, `idempotency_key (UNIQUE)`, `payload_json`, `created_at` | **唯一事实来源（Source of Truth）**，严格单调递增，只 `INSERT` 不 `UPDATE` |
| `checkpoints` | `run_id`, `step_idx`, `state_json`, `event_seq`, `created_at` | 加速恢复的物化视图；重启时从最近 Checkpoint 起仅重放 `seq > event_seq` 的增量事件 |

在单机/边缘节点落地时，SQLite 必须开启 `PRAGMA journal_mode=WAL;` 与 `PRAGMA synchronous=FULL;`（或平衡性能的 `NORMAL`），前者允许并发读写不互锁，后者保证 `COMMIT` 返回前数据已通过 `fsync` 落入持久存储，抵抗 `SIGKILL` 与断电。

### 2.2 确定性重放（Deterministic Replay）与边界切分

Temporal 等工业级 Durable Execution 引擎有一条铁律：**编排逻辑（Workflow）必须 100% 确定性，一切非确定性 IO 必须封装为 Activity**。

- **为什么？** 崩溃恢复时，引擎会从头重新执行 Workflow 函数，按历史 `events` 顺序把已经完成过的 Activity 返回值直接“注入（Memoize）”给代码，直到追平崩溃点。如果 Workflow 里直接写了 `if random.random() > 0.5:` 或 `datetime.now()`，重放时走入了与崩溃前不同的分支，历史事件序号就会与当前调用的 Activity 错位，触发 **Non-Determinism Error**。
- **Agent 中的落地边界**：LLM 推理（哪怕 `temperature=0` 也可能因批处理浮点非结合性产生漂移）、外部 HTTP/MCP 工具、沙箱执行、UUID/时间戳生成，全部必须包在 `runner.step(name, fn)` 这一层 Activity 边界之内；外层状态机只做纯函数式决策。

### 2.3 副作用临界窗口与幂等键（Idempotency Window）

分布式系统里不存在“跨本地数据库与远程第三方 API 的两阶段原子提交”。最凶险的故障点叫 **Crash-After-Effect Window**：

1. Agent 本地写入 `STEP_STARTED`（记录确定性生成的 `idempotency_key = sha256(run_id:step_idx:tool_name)`）；
2. Agent 调用支付/发邮件 API，**远程服务端已经扣款或发信成功**；
3. 响应刚发回网络、本地 SQLite 尚未 `COMMIT STEP_COMPLETED` 前 1 毫秒，进程被 `SIGKILL` 杀掉；
4. 进程重启，看到 `STEP_STARTED` 但没有 `STEP_COMPLETED`，系统处于**不确定态（In-Doubt）**，只能重试该步骤。

**唯一可靠的工程解法是端到端幂等（End-to-End Idempotency）**：
- **可幂等下游**：把预写落盘的 `idempotency_key` 放进请求头（如 Stripe 的 `Idempotency-Key`）或业务唯一索引，下游检测到重复键直接返回第一次的成功结果，实现逻辑上的 **Exactly-Once Effect**。
- **不可幂等下游**（如未支持去重的老旧 SMTP/Webhook）：必须采用 **Read-Before-Write 对账探测**（重试前先查目标系统是否已有该 `run_id` 标记的记录），或在重启遇到未闭合的 `STEP_STARTED` 时直接挂起转人工确认（At-Most-Once 策略）。

### 2.4 长时挂起唤醒（Suspend / Resume）与 Saga 补偿

- **无状态挂起**：遇到高危工具审批或异步长任务（如提交训练作业等待 Webhook）时，引擎写入 `RUN_SUSPENDED(reason, resume_token)` 后**直接退出协程/释放内存**。数小时后外部审批接口仅需往 `events` 表追加一条 `APPROVAL_GRANTED` 并把 `run_id` 重新投递到 Worker 队列即可无缝续跑。
- **Saga 补偿（Compensating Transactions）**：多步写操作（如“建分支 → 改数据库 Schema → 触发部署”）在第 3 步永久失败时，无法用数据库 `ROLLBACK` 回滚外部系统。引擎需为每个有副作用的 `STEP_COMPLETED` 登记对应的逆向补偿动作（如“删分支 / 恢复 Schema”），失败时沿 `events` 逆序执行补偿，且补偿动作本身也必须支持幂等与持久化重试。

## 3. 工程实战与最小可运行代码

下面实现一个零第三方依赖、可直接运行的 **SQLite WAL Durable Runner**，支持崩溃重启零重复调用、确定性幂等键传递以及人工审批挂起唤醒：

```python
import hashlib
import json
import os
import sqlite3
import time
from typing import Any, Callable


class SuspendedRunError(Exception):
    """当步骤需要人工审批或外部异步回调时抛出，用于优雅释放内存。"""

    def __init__(self, step_id: str, prompt: str):
        self.step_id = step_id
        self.prompt = prompt
        super().__init__(f"Run suspended at {step_id}: {prompt}")


class DurableRunner:
    def __init__(self, db_path: str = "durable_agent.db"):
        self.conn = sqlite3.connect(db_path, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_events_done
                ON events(run_id, step_id, event_type)
                WHERE event_type IN ('STEP_COMPLETED', 'APPROVAL_GRANTED');
            """
        )

    def _make_key(self, run_id: str, step_id: str) -> str:
        return hashlib.sha256(f"{run_id}:{step_id}".encode()).hexdigest()[:24]

    def _load_completed(self, run_id: str) -> dict[str, Any]:
        rows = self.conn.execute(
            "SELECT step_id, payload_json FROM events "
            "WHERE run_id=? AND event_type='STEP_COMPLETED' ORDER BY seq ASC",
            (run_id,),
        ).fetchall()
        return {step_id: json.loads(payload) for step_id, payload in rows}

    def _append_event(
        self, run_id: str, step_id: str, event_type: str, payload: Any
    ) -> str:
        key = self._make_key(run_id, step_id)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                "INSERT INTO events(run_id, step_id, event_type, idempotency_key, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, step_id, event_type, key, json.dumps(payload, ensure_ascii=False), time.time()),
            )
            status = "SUSPENDED" if event_type == "RUN_SUSPENDED" else "RUNNING"
            self.conn.execute(
                "INSERT INTO runs(run_id, status, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at",
                (run_id, status, time.time()),
            )
            self.conn.execute("COMMIT")
            return key
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def step(self, run_id: str, step_id: str, fn: Callable[[str], Any]) -> Any:
        """执行可持久化步骤：若已落盘直接命中缓存，否则预写 STARTED 并透传幂等键执行。"""
        memo = self._load_completed(run_id)
        if step_id in memo:
            print(f"[REPLAY HIT] {step_id} -> 跳过真实执行")
            return memo[step_id]

        idem_key = self._append_event(run_id, step_id, "STEP_STARTED", {"attempt_ts": time.time()})
        result = fn(idem_key)  # 下游工具使用 idem_key 做去重
        self._append_event(run_id, step_id, "STEP_COMPLETED", result)
        return result

    def wait_approval(self, run_id: str, step_id: str, prompt: str) -> dict[str, Any]:
        """人工审批挂起节点：未批准前落盘 SUSPENDED 并立刻释放进程。"""
        row = self.conn.execute(
            "SELECT payload_json FROM events "
            "WHERE run_id=? AND step_id=? AND event_type='APPROVAL_GRANTED'",
            (run_id, step_id),
        ).fetchone()
        if row:
            return json.loads(row[0])
        self._append_event(run_id, step_id, "RUN_SUSPENDED", {"prompt": prompt})
        raise SuspendedRunError(step_id, prompt)

    def grant_approval(self, run_id: str, step_id: str, reviewer: str, approved: bool) -> None:
        self._append_event(
            run_id, step_id, "APPROVAL_GRANTED", {"reviewer": reviewer, "approved": approved}
        )

    def mark_completed(self, run_id: str) -> None:
        self.conn.execute(
            "UPDATE runs SET status='COMPLETED', updated_at=? WHERE run_id=?",
            (time.time(), run_id),
        )


def run_agent_workflow(runner: DurableRunner, run_id: str, crash_at: str | None = None) -> dict[str, Any]:
    plan = runner.step(run_id, "step_1_plan", lambda k: {"plan": "patch_auth_bug", "key": k})
    patch = runner.step(run_id, "step_2_edit", lambda k: {"diff_lines": 14, "plan": plan["plan"]})
    test = runner.step(run_id, "step_3_test", lambda k: {"pytest": "passed", "diff": patch["diff_lines"]})
    if crash_at == "after_step_3":
        print("模拟进程崩溃: 触发 os._exit(1) 强制强杀！")
        os._exit(1)
    decision = runner.wait_approval(run_id, "step_4_approve_deploy", "允许将 auth 补丁发布至生产？")
    if not decision["approved"]:
        return {"status": "aborted_by_human"}
    deploy = runner.step(run_id, "step_5_deploy", lambda k: {"deployed": True, "idem_key": k})
    runner.mark_completed(run_id)
    return {"test": test, "deploy": deploy}


if __name__ == "__main__":
    r = DurableRunner("demo_wal.db")
    try:
        out = run_agent_workflow(r, "run-001")
        print("Workflow Finished:", out)
    except SuspendedRunError as exc:
        print("已安全挂起并释放内存 ->", exc)
        # 模拟 2 小时后审批回调，然后重新拉起同一 run_id
        r.grant_approval("run-001", "step_4_approve_deploy", reviewer="alice", approved=True)
        out = run_agent_workflow(r, "run-001")
        print("唤醒后续跑完成:", out)
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Martin Kleppmann《Designing Data-Intensive Applications (DDIA)》** 的状态机复制与日志理论，与两大生产标杆——**`langchain-ai/langgraph`**（Agent 状态图框架）和 **`temporalio/sdk-python`**（工业级通用分布式工作流引擎）放在同一张坐标系里，就能彻底看透持久化执行的本质分歧：**所有持久化执行都在回答同一个问题——如何把易失的内存调用栈外化为可恢复的持久存储，但两大范式选择了完全不同的状态表示单位。**

- **DDIA 第 11 章与第 9/12 章的统一底层原语**：一切容错系统都可归约为「**不可变事实日志（Append-Only Log）+ 派生状态快照（Materialized Snapshot）**」以及「**端到端幂等键 / Fencing Token**」。日志保证历史因果可审计、崩溃不丢增量；快照保证恢复时间复杂度 $O(1)$ 而非随历史长度线性退化；Fencing Token 防止被 GC 暂停或网络分区卡住的僵尸 Worker 苏醒后把旧写入覆盖到新状态上。
- **核心架构分水岭：Superstep 快照范式（LangGraph）vs 事件溯源确定性重放范式（Temporal）**：

| 对比维度 | Superstep 快照派（`langchain-ai/langgraph`） | 事件溯源重放派（`temporalio/sdk-python`） |
| :--- | :--- | :--- |
| **持久化最小单元** | 每个 Pregel Superstep 结束后的**全量/通道级状态快照**（`checkpoints` + `checkpoint_writes`） | 每一次外部副作用/定时/信号的**不可变追加事件日志**（Event History） |
| **恢复执行方式** | 直接加载最近 `checkpoint_id` 对应的 State 字典与未提交增量，从下一个节点继续跑 | Worker 从头重新执行 Workflow 协程，按 History 序号逐条注入已完成的 Activity 结果（Memoized Replay） |
| **确定性约束范围** | **局部宽松**：仅要求在包含 `interrupt()` 的同一个 Node 内部，位于 `interrupt()` 之前的代码在恢复重跑时保持幂等 | **全局严格**：整个 Workflow 函数体必须 100% 确定性（受 Python Import Sandbox 强制拦截），一切 IO/LLM/时间/随机数必须下沉为 Activity |
| **人工审批与挂起** | Node 内抛 `GraphInterrupt`，落盘 pending writes 释放线程，外部传入 `Command(resume=...)` 原地注入返回值 | `workflow.wait_condition()` 挂起协程，Worker 卸载内存；外部发送 `Signal` / `Update` 追加历史事件触发重放唤醒 |
| **代码热升级与长程兼容** | 需管理 State TypedDict / Channel Schema 向后兼容，天然擅长**图内状态修改与 Time-Travel 分叉** | 必须用 `workflow.patched("v2")` 或 Worker Versioning (`build_id`) 严格隔离旧 History，否则立刻触发 `NonDeterminismError` |
| **副作用容错粒度** | 节点级（若单 Node 内连调 3 个 API 而在第 2 个崩溃，整节点重跑——需拆小节点或自己落幂等写） | 活动级（每个 Activity 独立配置重试策略、心跳超时与幂等 Token，天然适配跨天/跨周分布式长事务） |

**量化与选型黄金准则（何时谁胜出）**：
1. **选 Superstep 快照（LangGraph 范式）**：交互式、多轮迭代、需频繁人工干预修改中间 State 或做「从第 $k$ 步分叉重试」的 **Agent 应用编排层**；单次状态体积在数十 KB ~ 数 MB 之间、生命周期从分钟级到数天，团队希望以普通 Python 写图节点而不必承受严格 Sandbox 心智负担。
2. **选事件溯源重放（Temporal 范式）**：涉及**资金/账务/基础设施变更/跨微服务 Saga 补偿**的企业级关键链路、需要跨数周挂起等待、需要单节点崩溃后 1 秒内由集群其他 Worker 接管（Activity Heartbeat + 自动故障转移）、或单个流程内含成百上千个异构非 LLM 长耗时子任务的场景。
3. **混合最佳实践**：大型生产 Agent 平台往往用 **Temporal 管宏观任务生命周期与跨服务 Saga**（把一次 Agent Run 或子任务当成 Durable Workflow），内部再把 Agent 的上下文与工具调用封装为受幂等键保护的 Activity（或轻量嵌入式状态机）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `langchain-ai/langgraph`：Pregel 超步模型、双表 Checkpointer 与 `interrupt()` 机制

- **核心模块路径**：
  - `libs/checkpoint/langgraph/checkpoint/base/__init__.py`：`BaseCheckpointSaver` 抽象接口，定义 `put()`、`put_writes()`、`get_tuple()` 与 `list()` 四大核心原语。
  - `libs/checkpoint-sqlite/langgraph/checkpoint/sqlite/__init__.py`（`SqliteSaver`）与 `libs/checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py`（`PostgresSaver`）：生产级持久化实现。
  - `libs/langgraph/langgraph/pregel/__init__.py` & `libs/langgraph/langgraph/types.py`：Pregel 超步执行引擎、`interrupt()` 与 `Command(resume=..., goto=..., update=...)`。
- **核心数据结构与双表不变量**：
  - **三级定位主键 `(thread_id, checkpoint_ns, checkpoint_id)`**：`thread_id` 标识一条业务会话；`checkpoint_ns`（Namespace）用分层路径隔离主图与嵌套子图（Subgraph）的状态，防止同名节点键碰撞；`checkpoint_id` 采用单调递增的 UUIDv6，保证按字典序即可还原时间线，并记录 `parent_checkpoint_id` 形成可分叉的 DAG 历史树。
  - **`checkpoints` 表与 `checkpoint_writes`（SQLite 中称 `writes`）表的巧妙分离**：在一个 Pregel Superstep 中，可能有 3 个并发节点 `A / B / C` 同时执行。若 `A` 和 `B` 成功写入通道值，而 `C` 抛异常崩溃，引擎绝不能把半成品直接覆盖进下一个完整快照，也不能丢弃 `A / B` 已经花钱算出来的结果。LangGraph 通过 `put_writes(config, writes, task_id)` 先把每个成功子任务的增量写入落盘到 **`checkpoint_writes`** 表（主键含 `thread_id, checkpoint_ns, checkpoint_id, task_id, idx`）；崩溃重试同一个 Superstep 时，引擎读取 `checkpoint_writes` 直接跳过已完成子任务 `A / B`，只重跑失败节点 `C`，待全步收敛后才原子提交新的 `checkpoints` 行。
  - **`PostgresSaver` 额外拆出 `checkpoint_blobs` 表**：由于消息历史动辄膨胀到数百 KB，若每步全量复制所有未变化的 Channel 值会导致严重写放大；Postgres 后端按 `(thread_id, checkpoint_ns, channel, version)` 内容版本化去重存储大对象，仅在 `checkpoints.channel_versions` 里保存轻量版本号指针。
- **`interrupt()` / `Command(resume=...)` 的反直觉工程细节**：
  - 当节点代码执行到 `decision = interrupt({"action": "deploy"})` 时，LangGraph 在底层并非用操作系统线程挂起，而是**抛出特殊的 `GraphInterrupt` 异常**，由 Pregel 外层捕获后把中断载荷写入 `checkpoint_writes`（特殊 channel `__interrupt__`）并立刻结束进程返回给调用方。
  - 当人类数小时后提交 `graph.invoke(Command(resume={"approved": True}), config)` 时，LangGraph 会**从头重新执行触发中断的那个 Node 函数**！只是这一次执行到 `interrupt(...)` 时，引擎按调用序号（Resume Index）直接把 `{"approved": True}` 作为返回值注入，不再抛异常。**隐蔽陷阱**：绝不能把不可幂等的外部写操作（如发邮件、扣款）放在同一个 Node 内 `interrupt()` 调用的**前面**，否则审批唤醒时会再次执行该写操作；正确做法是将审批 `interrupt()` 单独置为一个独立节点或放在所有副作用之前。

#### 2) `temporalio/sdk-python`：Event History、Deterministic Sandbox 与 Worker 故障转移

- **核心模块路径**：
  - `temporalio/worker/_workflow_instance.py`：`WorkflowInstanceImpl` 管理单个 Workflow 实例的激活（Activation）、命令生成（Commands）与协程推进。
  - `temporalio/worker/workflow_sandbox/`（`_importer.py`、`_restrictions.py`、`SandboxedWorkflowRunner`）：Python 确定性沙箱实现。
  - `temporalio/worker/_replayer.py`（`Replayer`）与 `temporalio/worker/_activity.py`：离线历史重放验证器与 Activity 执行器。
- **执行流与 Determinism 强制机制**：
  - **Rust Core Bridge + Python Event Loop**：Temporal Python SDK 底层嵌套了 Rust 编写的 `sdk-core` 状态机。Server 并不把原始历史逐条发给 Python 自己解析，而是由 Rust Core 把原始 `HistoryEvent`（如 `WorkflowTaskStarted`、`ActivityTaskScheduled`、`ActivityTaskCompleted`）折叠成紧凑的 `WorkflowActivation` Job 批量推送给 `_workflow_instance.py`。
  - **Python Import Sandbox 如何防呆**：为了防止开发者在 Workflow 里误调 `datetime.now()`、`random.random()`、`uuid.uuid4()` 或修改模块级全局变量破坏重放一致性，`SandboxedWorkflowRunner` 为每个 Workflow 构造受限模块代理（Restricted Proxy），在运行时拦截对时间、随机源、文件 IO、网络 Socket 和非白名单 C 扩展的访问并直接抛出 `RestrictedWorkflowAccessError`；所有合法的时间/随机数必须通过 `workflow.now()`、`workflow.random()`、`workflow.uuid4()` 获取（其种子由 `WorkflowExecutionStarted` 事件持久化固定）。
  - **Crash Recovery 与长程版本演化**：当某个 Worker 进程被 `SIGKILL` 强杀时，Server 检测到该 Activity 的 `HeartbeatTimeout` 或 `StartToCloseTimeout` 超时，立刻把任务重投给集群内健康 Worker；新 Worker 拉取 Event History 在内存中毫秒级重放恢复全部局部变量栈，并仅重跑未完成的 Activity（透传由 `workflow_id + activity_id` 派生的确定性幂等 Token）。代码迭代修改流程时，使用 `if workflow.patched("add-human-review-v2"):` 在历史中写入 `MarkerRecorded` 事件——老任务重放未见该 Marker 走旧路径，新任务写入 Marker 走新路径，配合 `Replayer` 在 CI 中拉取线上真实 JSON History 跑零成本兼容性测试。
  - **极简替代参照（`restatedev/restate`）**：Restate 在 HTTP/RPC 网关层引入紧凑二进制 Journal，通过 `ctx.run("call_llm", ...)` 做到单文件轻量化 Durable Execution，免去了 Temporal 庞大的多服务集群部署成本，但生态工具链与多语言调度成熟度略逊于 Temporal。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点无独立学术论文（其理论基石直接来自分布式系统经典 **DDIA** 与 **Pregel** 超步计算模型），但在生产落地时必须严守三项工程基准与上下游契约：

1. **三项必测崩溃一致性基准（Chaos Invariants）**：
   - **Zero-Duplicate Side-Effect（零重复副作用）**：在 `STEP_STARTED` 写入后、`STEP_COMPLETED` 提交前的临界窗口注入 `os._exit(1)`，重启恢复后检查下游幂等台账记录数严格等于 `1`。
   - **Zero-Memory-Resident Suspension（零常驻内存挂起）**：挂起 1,000 个等待人工审批的 Run 时，Worker 进程常驻内存（RSS）与活跃 `asyncio.Task` 数量必须回落至基线水平（只占数据库磁盘行，不占协程内存）。
   - **Replay Compatibility Gate（历史重放兼容性门禁）**：在发版 CI 中用历史 WAL / Event History JSON 跑重放测试（类比 Temporal `Replayer`），确保代码变更不会导致在途长程任务恢复崩溃。
2. **上游衔接**：[agent-loop-fsm](/notes/01-agent-infra-basics/agent-loop-fsm/) 定义了单机内存态的显式有限状态机与终止条件；本节点将其每一次状态跃迁外化为 SQLite WAL / Event History，并把不可逆工具执行切分为带幂等键的 Activity 边界。
3. **下游衔接**：
   - 向上支撑 [multi-agent-orch](/notes/02-agent-infra-advanced/multi-agent-orch/)：当 Fan-Out 派生 5 个并发 Worker 而其中 1 个失败时，借助类似 LangGraph `checkpoint_writes` 的子任务级增量落盘，系统只需定点重跑失败的 1 个分支，其余 4 个已完成分支直接命中持久化缓存，避免整批重算；
   - 向后衔接 [trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/)：本节点记录的不可变 `events` 与 `(thread_id, checkpoint_id)` 树，正是离线 Mock 回放与 Time-Travel 分叉调试的直接数据源。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | Martin Kleppmann, *Designing Data-Intensive Applications (DDIA)* | Event Sourcing 追加日志、派生快照物化、Fencing Token 与端到端幂等性（Ch. 9/11/12） | [DDIA 官方网站](https://dataintensive.net/) |
| 标杆源码 | `langchain-ai/langgraph` | `BaseCheckpointSaver`、`SqliteSaver`/`PostgresSaver`（`checkpoints` + `checkpoint_writes` + `checkpoint_blobs`）、`(thread_id, checkpoint_ns, checkpoint_id)` 与 `interrupt()`/`Command(resume=...)` | [`libs/checkpoint-sqlite`](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-sqlite) · [`libs/checkpoint-postgres`](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-postgres) |
| 标杆源码 | `temporalio/sdk-python` | Rust Core Activation 模型、`_workflow_instance.py`、Python Import Sandbox 确定性拦截、`Replayer` 与 `workflow.patched()` 版本演进 | [`temporalio/worker/_workflow_instance.py`](https://github.com/temporalio/sdk-python/blob/main/temporalio/worker/_workflow_instance.py) · [`workflow_sandbox`](https://github.com/temporalio/sdk-python/tree/main/temporalio/worker/workflow_sandbox) |
| 轻量参照 | `restatedev/restate` | 基于轻量 Journaled State 与 `ctx.run()` 的 Serverless Durable Execution 取舍 | [`restatedev/restate`](https://github.com/restatedev/restate) |

## 5. 知识掌握清单
- [ ] 能用第一性原理区分「覆盖式最新状态快照」与「Event Sourcing + 定期 Checkpoint」的排障与恢复差异
- [ ] 掌握 SQLite `WAL` 模式、`synchronous=FULL` 与 `BEGIN IMMEDIATE` 在崩溃一致性中的具体作用
- [ ] 理解 Temporal 将逻辑切分为确定性 Workflow 与非确定性 Activity 的底层原因，能识别破坏确定性的代码模式
- [ ] 能清晰画出「工具已执行成功但 WAL 未提交前崩溃」的临界窗口，并设计基于 `idempotency_key` 的防重机制
- [ ] 能实现不占内存协程的长时人工审批挂起（`RUN_SUSPENDED`）与外部回调异步唤醒（`APPROVAL_GRANTED`）
- [ ] 理解 Saga 补偿模式在多步不可逆外部写操作失败时的逆序回滚设计与幂等要求
- [ ] 能处理 Workflow 代码版本升级与旧历史事件日志的兼容性问题（Patching / Versioning）

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node durable-execution` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：为 `mini_harness` 接入 SQLite WAL 持久化与强杀续跑验证
1. 在 `./labs/durable_harness.py` 中基于 `runs` / `events` / `checkpoints` 三张表改造阶段 1 的 `mini_harness`，把每次 LLM 调用和工具调用包装为带全局计数器 `call_counter` 的持久化步骤，每完成 2 步自动写一次 Checkpoint。
2. 编写一个主控测试脚本 `./labs/test_crash_recovery.py`：用 `subprocess.run` 启动子进程执行 5 步任务，配置环境变量 `INJECT_CRASH_STEP=3` 在第 3 步写入 `STEP_COMPLETED` 后立刻调用 `os._exit(1)` 强杀进程；随后再次启动子进程传入同一个 `run_id`（不注入崩溃）。
3. **验证指标**：第二次运行日志中，步骤 1~3 的真实 LLM/工具调用次数严格为 `0`（全部命中 `REPLAY HIT`），步骤 4~5 正常执行完成，且最终产物与无崩溃单次运行完全一致。
4. **常见坑点**：切勿用 `sys.exit(1)` 代替 `os._exit(1)`（前者会触发 `finally` 和缓冲刷新，测不出真正的突然断电/强杀）；SQLite 事务若处于 `DEFERRED` 模式，并发写时易报 `database is locked`，应显式使用 `BEGIN IMMEDIATE` 并配置 `busy_timeout`。

### Lab 2：崩溃临界窗口防重 + 人工审批挂起与 Saga 补偿演练
1. 构造一个模拟外部支付/发信服务（本地 SQLite 表 `external_ledger` 记录已执行业务，带 `idempotency_key UNIQUE` 约束），在工具返回后、本地写入 `STEP_COMPLETED` 前注入 `os._exit(1)`，验证重启重放时虽然重新请求了外部服务，但 `external_ledger` 最终只有 **1 条**记录。
2. 在第 4 步插入高危审批节点：第一次运行进程挂起退出（确认进程已彻底结束、内存占用归零）；运行独立 CLI 脚本写入 `APPROVAL_GRANTED`（或 `REJECTED` 触发前序步骤的 Saga 补偿回滚），再次拉起进程验证续跑或逆序补偿成功。

## 7. 过关自检题（含折叠参考要点）

1. **为什么说“只把最新 `messages` 列表覆盖写入数据库”无法满足生产级 Agent 的排障与回放需求？**

<details>
<summary>参考思路与关键要点</summary>

- **丢失因果与重试历史**：覆盖写只能看到最终崩溃时的切片，看不出某一步是否发生过 3 次超时重试、是否触发过上下文压缩或工具参数修正。
- **无法做 Time-Travel 与分叉调试**：追加式 Event Sourcing 保留了每一步的精确输入输出与时间戳，可以从任意 `step_k` 零成本重建现场并分叉测试新 Prompt，而覆盖写无法回溯到历史中间态。
- **并发与崩溃撕裂风险**：大 JSON 覆盖写更容易出现半写/覆盖冲突；不可变日志天然适合审计合规与增量物化 Checkpoint。

</details>

2. **如果某个步骤在本地记录了 `STEP_STARTED`，向外部发送邮件成功，但在写 `STEP_COMPLETED` 前 1ms 进程被 `SIGKILL`，重启后怎么避免发送重复邮件？**

<details>
<summary>参考思路与关键要点</summary>

- **首选方案（下游支持幂等）**：在写 `STEP_STARTED` 时先持久化一个确定性生成的 `idempotency_key`（如 `hash(run_id, step_id)`），调用外部接口时随请求携带该键；重启重放时使用同一个键重试，由邮件/支付服务端去重并直接返回首次响应。
- **次选方案（下游无幂等键但可查询）**：在真正执行写动作前先查一次外部系统（Read-Before-Write），核对是否已存在带相同追踪 ID 的记录。
- **兜底方案（纯非幂等高危写操作）**：检测到上次崩溃遗留了未闭合的 `STEP_STARTED`（In-Doubt 状态）时，禁止自动盲目重试，直接转入 `SUSPENDED` 挂起态等待人工核对或补偿。

</details>

3. **为什么 Temporal 等持久化引擎严禁在 Workflow 编排代码中直接调用 `datetime.now()`、`uuid.uuid4()` 或直接发起 HTTP 请求？**

<details>
<summary>参考思路与关键要点</summary>

- **重放驱动模型依赖确定性**：引擎通过重新从头执行 Workflow 代码并逐条比对历史 Event History 来恢复局部变量和调用栈；如果重放时 `datetime.now()` 或 `random` 改变了分支走向，代码请求执行的下一个 Activity 将与历史日志中记录的事件类型不匹配，导致恢复失败。
- **解决方式**：所有时间、随机值、外部网络 IO 都必须通过引擎提供的确定性封装（如 `workflow.now()`）或放进 Activity 内执行并把结果固化进 WAL，重放时直接返回历史记录值。

</details>

4. **当一个长程 Agent 任务正在等待人工审批（已挂起 2 天），期间你的代码仓库发布了一个新版本、修改了第 3 步之后的流程，唤醒旧任务时会出什么问题？如何防范？**

<details>
<summary>参考思路与关键要点</summary>

- **典型故障**：新代码在重放旧任务前 3 步的历史日志时，如果改变了前序步骤的 ID、顺序或删减了步骤，会直接引发 Replay Mismatch（历史事件与新代码状态机不匹配）。
- **工业级防线**：
  1. **逻辑版本化（Patching / `workflow.patched("v2")`）**：老 `run_id` 继续走旧分支，新启动的 `run_id` 走新分支；
  2. **按版本队列路由（Worker Versioning）**：为新旧代码维护不同的 `build_id` Worker 组，旧任务路由回老版本容器跑完再下线；
  3. **显式 State Schema Version**：在 Checkpoint 中记录 `schema_version` 并编写向后兼容的 Migration 适配器。

</details>
