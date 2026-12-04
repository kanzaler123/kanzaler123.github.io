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

> **为什么是生产 Agent 的分水岭**：单机 Demo 里的 `while True` 循环把全部状态放在 Python 内存里；一旦长程 Agent 任务跑到第 18 分钟（耗时 40 次工具调用、烧掉数万 Token、累计花费 `$4.50`）时遭遇容器 OOM、节点滚动发布、上游 504 或长达 4 小时的人工审批，内存态运行时会瞬间归零——要么任务丢失，要么从头重跑导致**双倍账单与重复扣款/发信**。本节从分布式数据库事务与状态机复制的第一性原理出发，将 [`agent-loop-fsm`](/notes/01-agent-infra-basics/agent-loop-fsm/) 与 [`minimal-harness`](/notes/01-agent-infra-basics/minimal-harness/) 的易失执行栈升级为基于 **Event Sourcing + SQLite WAL 原子提交 + 确定性重放 + 端到端幂等键 + 无状态 HITL 挂起 + Saga 补偿** 的工业级持久化执行引擎（Durable Execution Runtime）。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话大白话本质
把 Agent 每做完一步的结果立刻记进硬盘账本，哪怕机器突然断电重启，也只从断掉的那一步接着跑，绝不重复扣款或重烧前面花过的 Token。

### 0.2 生活类比：单机 RPG 闯关存档与跨天审批停机
打单机 RPG 闯 10 关，如果不存档，第 9 关停电就得从第 1 关重打；更可怕的是，现实里第 2 关是“给客户打款 500 元”，从头重打一遍就会**重复打款**！**持久化执行**就是每过一关先写不可篡改的通关存档（WAL），重启时直接读档秒跳前 8 关，连等老板审批都能直接关机释放全部内存、明天审批通过后再读档接着打第 9 关。

### 0.3 极简可跑玩具（16 行体验“写账本 → 模拟崩溃 → 重启跳过已完成步骤”）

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

**进入本节前记住这 3 个词**：
1. **预写日志（WAL / Checkpoint）**：先持久化落盘再推进状态，进程强杀或断电后按账本精准恢复。
2. **记忆化重放（Memoized Replay）**：重启后已完成的步骤直接返回落盘结果，零真实 LLM/工具二次调用。
3. **确定性幂等键（Idempotency Key）**：用 `(run_id, step_id, action_hash)` 算固定编号传给外部写接口，堵住“远端已成功但本地未提交前崩溃”的临界窗口。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） | 踩坑的真实代价 |
| :--- | :--- | :--- |
| **误区 1：“每轮循环结束把最新 `messages` 列表序列化成 JSON 覆盖写进 Redis 或数据库，就已经是持久化执行了。”** | **覆盖写快照既无法防重复副作用，也丢失完整因果历史！** 当进程在“调完外部支付 API”与“覆盖写 `messages`”之间崩溃时，覆盖写看不到“已发未结”的中间态，重启必然重复扣款；同时覆盖写抹掉了每一步重试次数、延迟与分支历史，无法做 Time-Travel 调试与增量回放。真正可靠的是 **Append-Only Event Log + 周期性物化 Checkpoint**。 | 线上出现幽灵双倍扣款时，数据库里只有最新一条 JSON，根本无法还原崩溃瞬间到底调用了几次下游接口，事后对账陷入盲区。 |
| **误区 2：“只要给工具调用套上 `try/except` 捕获异常并配个 `finally` 写日志，再把网络超时调长，就不会丢状态也不会双执行。”** | **`SIGKILL`、K8s OOMKilled、宿主机掉电根本不会触发 Python 的 `except` 或 `finally`！** 操作系统内核会直接回收进程页表与内存栈，一切尚未 `fsync` 落盘的缓冲数据瞬间蒸发；而调长超时更无法回答网络断联时“远端到底有没有执行成功”的两将军难题，唯一防线是 **WAL 预写 `STEP_STARTED` + 确定性 `Idempotency-Key` + Fencing Token**。 | 一次 K8s 节点驱逐或 OOM 直接让 30 分钟长程任务蒸发，或触发任务队列可见性超时重投导致同一工单被两个 Worker 并发创建两份。 |
| **误区 3：“人工审批（Human-in-the-Loop）很简单，在 FastAPI 协程里 `await approval_event.wait()` 等人类点同意按钮就行了。”** | **内存常驻等待在云原生环境中必然全军覆没！** 一次 CI/CD 滚动发布、HPA 缩容或容器重启就会清空全部在等审批的内存协程；且若线上同时挂起 10,000 个审批中任务（每个常驻上下文 + HTTP 连接池占 ~18 MB），就会白白锁死 **~180 GB RAM**！生产 HITL 必须**落盘 `RUN_SUSPENDED` 后立即彻底退出进程（零常驻内存）**，靠外部事件回调追加 `APPROVAL_GRANTED` 重新调度唤醒。 | 每次业务发版都要手动通知全员“请先把审批中的 Agent 全部点完”，否则发版重启瞬间几百条高危财务/部署审批链路集体失联卡死。 |

---

## 1. 为什么必须解决它？（第一性原理、定量故障账单与全景架构）

把 PyTorch 分布式训练类比到 Agent Infra：训练 70B 模型绝不可能不存 Checkpoint，因为单卡故障的期望间隔远小于总训练时长。长程 Agent 同理，且风险比训练更苛刻——**训练重算只是浪费算力，而 Agent 工具调用带有不可逆外部副作用（External Side Effects）**。

从概率第一性原理审视长程 Agent 的失败数学：假设一个深度研发/财务 Agent 任务包含 $N$ 个串行步骤（LLM 推理 + 外部 API/沙箱工具调用），每一步遭遇瞬时故障（上游 504/429、沙箱超时、Pod 被抢占或 OOM）的独立概率为 $p$，则单次运行零中断直达终点的概率为：

$$
P(\text{无中断跑完 } N \text{ 步}) = (1 - p)^N
$$

代入真实生产参数即可看清内存态运行时的灾难账单：
- **单步失效率 $p = 1.5\%$、步数 $N = 30$**：无中断完成概率仅为 $(0.985)^{30} \approx \mathbf{63.5\%}$——意味着超过 **36.5%** 的长程任务中途必然遭遇至少一次进程或链路中断！
- **单次重跑的算力与资金失血**：一个 30 分钟 Coding/Research Agent 跑到第 18 步时，通常已累计消费约 180K Input Token + 25K Output Token，按前沿模型定价单次已沉淀约 **`$4.50`** 算力成本。若无断点续跑，每次中断都从第 1 步重算，任务期望消耗将放大为无故障成本的 $1 / (1-p)^N \approx 1.57\times$ 以上；若在 $p = 3\%$ 的高峰限流时段，$(0.97)^{30} \approx 40.1\%$，近 60% 任务反复重跑形成**重算雪崩**。
- **不可逆副作用的百倍资损**：如果第 2 步已经执行了 `write_charge(amount=$500)`、`refund_order` 或 `create_pr`，第 18 步容器被驱逐后若从头重跑且缺乏持久化与幂等键，重启不仅白烧 **`$4.50`** Token，还会直接触发**二次扣款 `$500`**、重复建工单或重复发生产邮件！
- **长时等待拖垮工作进程（HITL 资源黑洞）**：高危写操作（删库、大额转账、生产发布）的人工审批往往耗时 15 分钟到 48 小时。若用存活的 `asyncio.Task` 常驻内存等待，1,000 个挂起任务就会霸占十余 GB 内存与数据库连接，并在下一次滚动发版时瞬间清零。
- **排障黑盒**：仅覆盖保存“最新一份 `messages` JSON”只能看到死后残骸，无法回答“第 6 步究竟是工具超时重试了 3 次，还是模型第一次吐了非法 JSON 后被重试修好”。

```mermaid
flowchart TD
    S["启动或恢复 Run (run_id)"] --> L["加载 SQLite WAL 事件日志 (events + latest checkpoint)"]
    L --> R["按序重放已完成事件重建内存状态 (Memoized Replay)"]
    R --> D{"下一步 step_k 是否已落盘?"}
    D -- "是 (STEP_COMPLETED)" --> H["直接命中持久化结果 (零 LLM/工具调用)"]
    H --> D
    D -- "否 (需真实执行)" --> W1["BEGIN IMMEDIATE 预写 STEP_STARTED (含 idempotency_key + lease_epoch)"]
    W1 --> T{"步骤类型判定"}
    T -- "自动步骤 (LLM / External Tool)" --> EX["执行外部 Activity (透传 Idempotency-Key)"]
    EX --> W2["原子事务 COMMIT STEP_COMPLETED + 定期 Snapshot"]
    W2 --> D
    T -- "人工审批 (HITL Gate)" --> W3["写入 RUN_SUSPENDED 并彻底退出进程 (0 内存驻留)"]
    W3 --> EV["外部审批回调追加 APPROVAL_GRANTED"]
    EV --> S
    T -- "不可恢复失败 (Rejected / Fatal)" --> SAGA["沿 events 逆序执行幂等 Saga 补偿动作"]
```

> **前置基础速览（分布式容错与数据库事务最小直觉）**：持久化执行直接复用数据库与分布式系统的三大基石——
> 1. **WAL（Write-Ahead Logging，预写日志）**：先顺序追加不可变事件日志并 `fsync` 落盘，再更新派生视图或推进执行；崩溃后重放日志即可确定性还原状态；
> 2. **At-least-once 与幂等键（Idempotency Key）**：网络超时下你永远无法分辨“对方没收到请求”还是“对方执行完但回包丢了”，因此引擎默认提供至少一次投递，必须靠 `(run_id, step_id, action_hash)` 幂等键让下游副作用工具实现业务级 Exactly-once；
> 3. **状态机确定性与 Fencing Token**：重放历史事件时，随机数、`datetime.now()` 或外部 API 调用绝不能直接写在编排主逻辑里，必须封装为被日志记录的 Activity；同时通过单调递增租约代次（Fencing Token）拦截僵尸 Worker 的过期覆写。

---

## 2. 核心原理深挖

### 2.1 Event Sourcing vs State Snapshot Checkpointing：存储双范式与表结构设计

持久化执行的核心不在于“存一份最新结果”，而在于如何在 **不可变追加日志（Event Sourcing）** 与 **状态快照（State Snapshot Checkpointing）** 之间建立最优平衡：

| 对比维度 | 纯状态覆盖快照（Mutable Snapshot） | 不可变追加事件日志（Event Sourcing） | 工业黄金组合（Event Log + 周期 Checkpoint） |
| :--- | :--- | :--- | :--- |
| **写路径特征** | 每步 `UPDATE` 整份大 JSON，存在严重写放大 | 每步仅 `INSERT` 几百字节增量事件，顺序追加极快 | 每步 `INSERT` 轻量事件，每 $K$ 步异步或同步物化 1 次快照 |
| **崩溃恢复复杂度** | $O(1)$ 读取最新行 | $O(T)$ 从第 1 条事件全量重放到第 $T$ 步 | **$O(T \bmod K)$**：读最近快照 + 仅重放尾部增量事件 |
| **因果审计与 Time-Travel** | 历史被覆盖，无法回溯第 $k$ 步发生了什么 | 保留 100% 精确因果、重试与时间戳，天然支持分叉 | 兼具完整审计能力与毫秒级恢复速度 |
| **写放大（WA）数学模型** | $\text{WA} \propto T \cdot S_{\text{state}}$（随轮次二次方膨胀！） | $\text{WA} = 1$（最优） | $\text{WA} = 1 + \dfrac{S_{\text{snap}}}{K \cdot S_{\text{event}}}$（可调 $K$ 控成本） |
| **大对象去重策略** | 每次全量复制历史长上下文 | 每步仅存新增 Observation | 配合独立 `checkpoint_blobs` 表按内容版本哈希去重 |

当每步状态大小 $S_{\text{state}}$ 随 Agent 步数线性增长（例如每轮对话追加 2 KB），若不做增量存储，50 步覆盖写全量 JSON 的累计落盘字节数高达 $\sum_{t=1}^{50} 2t \approx 2.55\text{ MB}$；而采用三表结构（`runs` + `events` + 定期 `checkpoints`）则能把每步落盘控制在单条增量事件级别：

| 表名 | 核心字段与主键/索引 | 工程职责与不变量约束 |
| :--- | :--- | :--- |
| `runs` | `run_id (PK)`, `status`, `lease_epoch`, `schema_version`, `current_step`, `input_json`, `updated_at` | 任务元信息、粗粒度生命周期（`RUNNING / SUSPENDED / COMPLETED / COMPENSATING / FAILED`）与租约防脑裂代次 |
| `events` | `seq (PK AUTOINCREMENT)`, `run_id`, `step_id`, `event_type`, `idempotency_key`, `payload_json`, `created_at` | **唯一事实来源（Source of Truth）**；严格单调递增，只 `INSERT` 绝不 `UPDATE`；在 `(run_id, step_id, event_type)` 上对终态事件建部分唯一索引防止并发双写 |
| `checkpoints` | `run_id`, `step_idx`, `event_seq`, `state_json`, `created_at`, `PK(run_id, step_idx)` | 加速恢复的物化快照；重启时先加载最大 `event_seq` 的快照，再仅重放 `events.seq > checkpoint.event_seq` 的增量日志 |
| `approvals` | `run_id`, `step_id`, `approved`, `reviewer`, `decided_at`, `PK(run_id, step_id)` | 人工审批决策表（也可作为 `APPROVAL_GRANTED` 事件统一写入 `events`），解耦外部回调与 Worker 进程生命周期 |

---

### 2.2 SQLite WAL 模式内核机理与崩溃原子性不变量

在单机、边缘节点或中小规模 Agent 平台（并发 Run 数 $< 50$）中，SQLite 是部署成本最低且可靠性极高的嵌入式持久化引擎——前提是你必须彻底理解它的内核事务机理，**切忌直接使用默认配置**！

#### 1. Rollback Journal（默认）vs WAL（Write-Ahead Log）的本质差异
- **默认 `DELETE` 模式（Rollback Journal）**：修改数据页前，SQLite 把旧页拷贝进 `-journal` 文件，再直接覆写主 `.db` 文件。致命缺陷在于**写事务持有排他锁期间会阻塞所有读事务，读事务也会阻塞写事务**，在多协程 Agent 并发查询历史并落盘 Checkpoint 时瞬间爆发 `database is locked`。
- **`PRAGMA journal_mode=WAL;`**：所有新写入不再直接改动主 `.db` 文件，而是顺序追加到独立的 **`xxx.db-wal`** 文件末尾，并在内存映射文件 **`xxx.db-shm`**（WAL-index）中维护页号到 `-wal` 帧偏移的哈希索引。
  - **并发快照隔离（MVCC）**：每个读事务开始时仅记录当前 `-wal` 文件末尾的 `end-mark` 帧号，随后并发读取互不阻塞写事务；写事务只是往 `end-mark` 之后继续追加新帧，彻底消灭读写互锁！

#### 2. 生产级 SQLite 四大黄金 PRAGMA 与事务原语
```sql
PRAGMA journal_mode = WAL;          -- 开启预写日志，实现读写并发不互锁
PRAGMA synchronous  = FULL;         -- 每次 COMMIT 对 -wal 执行 fsync，扛住 SIGKILL 与整机断电
PRAGMA busy_timeout = 5000;         -- 遇到写锁竞争时最多等待 5000ms，而非立刻抛出 OperationalError
PRAGMA wal_autocheckpoint = 1000;   -- -wal 累积达 1000 页(~4MB)自动触发 PASSIVE Checkpoint 回写主库
```

必须牢记两条在生产环境踩坑率最高的 SQLite 内核铁律：
1. **`synchronous=NORMAL` vs `synchronous=FULL` 的精确语义边界**：
   - 在 WAL 模式下，`NORMAL` 仅在 Checkpoint 回写主 `.db` 时调用 `fsync`，普通事务 `COMMIT` 只调用 `write()` 进操作系统页缓存（Page Cache）——因此 `NORMAL` 能扛住**进程 `SIGKILL` / OOMKilled**（因为内核页缓存仍存活），但在**宿主机突然断电或内核 Panic** 时可能丢失最近几笔已提交事务！
   - `FULL` 在**每一次 `COMMIT`** 时都对 `-wal` 触发硬件 `fsync`，确保提交返回即物理落盘，是对资金/工单副作用 Agent 的强一致标配。
2. **为什么必须显式写 `BEGIN IMMEDIATE`，绝不能用默认 `BEGIN DEFERRED`？**
   - Python `sqlite3` 默认开启 `DEFERRED` 事务：事务开始时只拿 `SHARED` 读锁；当你在同一事务内先 `SELECT` 再 `INSERT/UPDATE` 时，SQLite 需要把锁从 `SHARED` 升级为 `RESERVED/EXCLUSIVE` 写锁。
   - **反直觉内核陷阱**：如果此时另一个连接也正持有 `SHARED` 锁准备升级，SQLite 为防止经典双向升级死锁，会**无视 `busy_timeout` 设置，在 0 毫秒内直接向其中一个连接抛出 `sqlite3.OperationalError: database is locked`**！
   - **唯一根治方案**：开启 `isolation_level=None` 手动管理事务，所有写事务统一以 **`BEGIN IMMEDIATE`** 起手——在事务第一行就申请 `RESERVED` 写锁，此时若遇冲突会严格遵守 `busy_timeout=5000` 排队等待，彻底消灭升级死锁！
3. **WAL 饥饿（Checkpoint Starvation）防范**：若某个监控脚本或慢查询开启了一个长期不提交的只读连接（持有旧的 `end-mark`），自动 Checkpoint 永远无法越过该读标记回收 `-wal`，导致 `xxx.db-wal` 无限暴涨到数 GB 拖慢全库查询。因此生产读连接必须短平快并在查询结束后立即关闭或提交。

---

### 2.3 确定性重放（Deterministic Replay）与 Activity 副作用隔离边界

Temporal 等工业级 Durable Execution 引擎有一条铁律：**编排逻辑（Workflow）必须 100% 确定性，一切非确定性 IO 与外部副作用必须封装为 Activity**。

- **为什么重放模型要求 Workflow 确定性？** 崩溃恢复时，引擎从头重新执行 Workflow 函数，按历史 `events` 顺序把已经完成过的 Activity 返回值直接“注入（Memoize）”给代码，直到追平崩溃点。如果 Workflow 里直接写了 `if random.random() > 0.5:` 或 `if datetime.now().hour >= 18:`，重放时走入了与崩溃前不同的分支，历史事件序号就会与当前请求执行的 Activity 发生错位，立刻触发 **`NonDeterminismError`**。
- **为什么连 `temperature=0` 的 LLM 调用也必须放进 Activity？** 即便固定了 `temperature=0` 和 `seed=42`，现代 GPU 推理引擎（vLLM / SGLang）的动态连续批处理（Continuous Batching）会导致每次请求的 Batch Size 不同，矩阵乘法累加顺序改变引发 IEEE-754 浮点非结合性误差（$(a+b)+c \neq a+(b+c)$），在 MoE 稀疏路由模型上更会直接翻转 Top-K 专家选择，从而输出截然不同的工具调用！因此**每一次 LLM 推理本身都是高成本非确定性 Activity**。

| 编排逻辑中的高危操作（严禁直调） | 为何破坏重放确定性 | 持久化引擎的标准确定性封装 |
| :--- | :--- | :--- |
| `datetime.now()` / `time.time()` | 崩溃后几分钟或审批后两天重启，时间分支结果翻转 | `workflow.now()`（首次执行落盘时间戳，重放时返回同一历史时间） |
| `uuid.uuid4()` / `random.random()` | 重放生成全新随机 ID，导致下游幂等键漂移失配 | `workflow.uuid4()` / 基于 `run_id` 确定性派生的 `sha256` 哈希 |
| 直接发起 LLM / HTTP / MCP 调用 | 重放时重复烧 Token、二次扣款或返回漂移结果 | 封装为 `runner.step(step_id, activity_fn)`，落盘后重放直接 Memoize |
| 遍历无序 `set` 决定工具调用顺序 | Python 进程重启后 `PYTHONHASHSEED` 随机化，集合遍历序翻转 | 必须先 `sorted(items)` 固化确定性顺序后再逐项派发 |
| 读取外部环境变量或动态配置中心 | 挂起期间运维改了特性开关，重启重放走入全新代码分支 | 启动时将配置快照固化进 `RUN_STARTED` 初始输入，或用 `workflow.patched()` |

---

### 2.4 副作用临界窗口（Crash-After-Effect）、确定性幂等键与 Fencing Token

分布式系统里不存在“跨本地数据库与远程第三方 API（Stripe / Slack / GitHub / 工单系统）的两阶段原子提交”。最凶险的故障点叫 **Crash-After-Effect Window（副作用后崩溃临界窗口）**：

1. Agent 本地事务提交 `STEP_STARTED`，提前固化确定性生成的幂等键：

   $$
   \text{idempotency\_key} = \text{SHA256}(\texttt{run\_id} \parallel \texttt{":"} \parallel \texttt{step\_id} \parallel \texttt{":"} \parallel \text{SHA256}(\text{canonical\_args}))[0:24]
   $$

   （将规范化参数摘要 `action_hash` 纳入键中，能在重放参数发生意外漂移时让下游网关主动拒绝冲突请求，而不是静默返回旧参数的结果！）
2. Agent 携带该键调用远程支付/建单/发信 API，**远程服务端已经成功落库扣款**；
3. 远程 HTTP 200 响应刚发出、本地 SQLite 尚未 `COMMIT STEP_COMPLETED` 前 1 毫秒，Pod 遭遇 OOMKilled / `SIGKILL`；
4. 新进程重启恢复，查询本地账本看到 `STEP_STARTED` 却没有对应的 `STEP_COMPLETED`——系统进入分布式系统经典**不确定态（In-Doubt State）**，必须决定如何处理这一悬挂步骤。

#### 下游外部系统的三级幂等兜底矩阵
| 下游系统能力分级 | 典型代表 | 遇到 In-Doubt 悬挂步骤时的标准恢复策略 | 最终一致性语义 |
| :--- | :--- | :--- | :--- |
| **Tier A：原生支持 `Idempotency-Key`** | Stripe 支付、AWS EC2/SQS、自研带唯一索引业务库 | 用预写落盘的<strong>同一个 `idempotency_key`</strong>直接安全重试；下游唯一键冲突时直接读回首次成功结果 | **逻辑 Exactly-Once（最推荐）** |
| **Tier B：无幂等键，但支持按业务号查询** | GitHub PR/Issue、Jira 工单、部分企业 ERP | **Read-Before-Write 对账探测**：重试前先查询下游是否已存在携带 `run_id:step_id` 标记的记录；若存在则直接回填结果，不存在再写入 | **实用 Exactly-Once（依赖标签约定）** |
| **Tier C：不可幂等且不可查（纯粹发射即忘）** | 老旧 SMTP 邮件网关、短信推送、硬件触发器 | **严禁自动盲目重试！** 检测到未闭合 `STEP_STARTED` 时立刻转入 `SUSPENDED` 挂起态并触发人工核对告警 | **At-Most-Once + 人工对账兜底** |

#### Fencing Token（单调递增租约代次）：拦截僵尸 Worker 脑裂覆写
即使引入了幂等键，在分布式多 Worker 集群中还会出现另一个隐蔽杀手：**僵尸进程回马枪**。假设 Worker A 领取了 `run-42` 的执行权，随后因宿主机 GC 停顿或网络抖动卡住 40 秒，租约超时；调度器将 `run-42` 重新分配给 Worker B，B 顺利推进到第 5 步；此时 A 突然苏醒，继续把手里的旧第 3 步结果写回数据库，直接把 B 的新状态覆盖损毁！

**DDIA 第 9 章给出的标准解法是 Fencing Token（防护令牌）**：
- 每次调度器将任务租约分配给 Worker 时，从单调递增计数器签发新的 `lease_epoch`（如 Worker A 拿到 `epoch=1`，Worker B 接管时递增为 `epoch=2`）；
- 数据库与下游所有写操作必须携带条件原子校验：`UPDATE runs SET ... WHERE run_id = ? AND lease_epoch = ?`（或校验 `incoming_epoch >= stored_epoch`）；
- 当过期的 Worker A 带着 `epoch=1` 苏醒并试图提交时，受影响行数为 `0`，立刻触发 `StaleLeaseError` 自杀退出，物理封死脑裂覆写！

#### 经典边界剖析：工单建好了，队列还没收到确认

执行进程 A 领走「为订单 17 建售后工单」的消息。队列暂时对其他进程隐藏它。工单系统已写入工单 T83，A 却在确认消息之前掉线。可见性超时后 B 会再次收到这条消息。仅把队列超时调长，不能回答「T83 到底有没有建好」。

| 中断时刻 | B 接手时应做什么 |
| :--- | :--- |
| A 领取后、写入前 | 用原业务操作编号发起创建。编号要能区别同一订单上的两次合法申请。 |
| 工单已写入、确认前 | 对同一操作编号重试。工单系统在同一事务内用唯一约束保存该编号及工单，冲突时读回 T83。B 持久记录结果后确认消息。 |
| A 超时后恢复，试图覆盖 B 的状态 | 状态库在写入时核对领取代次（Fencing Token），拒绝过期写入。业务侧仍用同一个操作编号防重复创建。 |

**练习。** 在上述三个边界分别中断一次，列出消息投递次数、最终工单数和最后确认者。若工单服务不支持幂等也不能按操作编号查询，出现「可能成功、回包丢了」时，保留待核对状态并转人工对账。给持续失败的消息设置重试上限，记录操作编号、失败原因和最后状态，修复后重放时沿用原编号。提前确认消息会导致另一种结果：进程在确认后、写入前退出，用户的任务就消失了。[Celery 任务确认](https://docs.celeryq.dev/en/stable/userguide/tasks.html) · [队列可见性超时](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html)

---

### 2.5 无状态长时挂起（HITL Suspend/Resume）、Saga 补偿与在途版本演进（Patching）

#### 1. 零常驻内存的 HITL 挂起与唤醒状态机
遇到高危工具审批（如生产 DDL、大额退款、外发全员公告）或耗时数小时的外部异步作业（如提交训练任务等待 Webhook）时，引擎在写入 `RUN_SUSPENDED(step_id, prompt, resume_token)` 事务提交后，直接抛出受控异常 `SuspendedRunError` 退出当前协程/进程。无论等待 5 分钟还是 7 天，Worker 内存中不保留任何协程栈、数据库连接或模型上下文。

```mermaid
stateDiagram-v2
    [*] --> RUNNING : "创建或拉起 Run (lease_epoch++)"
    RUNNING --> RUNNING : "STEP_STARTED -> Activity -> STEP_COMPLETED"
    RUNNING --> SUSPENDED : "HITL 门禁落盘 RUN_SUSPENDED (释放全部内存)"
    SUSPENDED --> RUNNING : "外部回调写入 APPROVAL_GRANTED(approved=True)"
    SUSPENDED --> COMPENSATING : "外部回调写入 APPROVAL_GRANTED(approved=False)"
    RUNNING --> COMPENSATING : "不可重试终态异常触发 Saga 回滚"
    COMPENSATING --> COMPENSATED : "沿 events 逆序完成全部幂等补偿步骤"
    RUNNING --> COMPLETED : "全部步骤落盘并写入 RUN_COMPLETED"
    COMPLETED --> [*]
    COMPENSATED --> [*]
```

#### 2. Saga 补偿事务（Compensating Transactions）
多步外部写操作（例如：`Step 1 创建 Git 分支 → Step 2 预扣云资源配额 → Step 3 人工审批部署`）在人工拒绝或第 3 步永久失败时，无法用数据库 `ROLLBACK` 撤回已经发生的外部 API 副作用。工业级做法是 **Saga 模式**：
- 每个具备外部写副作用的 `STEP_COMPLETED` 在提交时同步登记一条对应的逆向补偿元数据（如 `delete_branch`、`release_quota`）；
- 一旦触发回滚，引擎进入 `COMPENSATING` 状态，<strong>严格沿正向成功序列的逆序（`Step 2 → Step 1`）</strong>逐一执行补偿动作；
- **关键工程约束**：补偿动作本身同样是外部网络调用，也面临崩溃和超时风险！因此每个补偿动作自身必须持久化记录 `COMPENSATION_STARTED / COMPENSATION_COMPLETED` 并携带确定性幂等键，保证“回滚到一半断电重启”后能够继续把剩余补偿彻底做完（Backward Recovery Until Complete）。

#### 3. 在途长程任务的代码热升级（Workflow Versioning / Patching）
当一个 Agent Run 挂起等待审批 48 小时期间，研发团队合入 PR 修改了 Workflow 编排代码（例如在第 2 步和第 3 步之间新增了一步风控校验），若直接部署新代码并唤醒老任务，新代码重放老历史时会立刻因步骤序列对不上而崩溃！生产系统有三大标准隔离防线：
1. **代码内条件补丁（`workflow.patched("add-risk-check-v2")`）**：首次执行到该行的新任务会在事件日志写入一条 `MarkerRecorded("add-risk-check-v2")` 并走新分支；老任务重放历史时发现该 Marker 不存在，自动走旧分支直至安全跑完；待全部老任务结束后再清理旧分支代码。
2. **Worker 版本队列路由（Worker Versioning / Build ID）**：新旧版本容器分别消费 `queue:v1` 与 `queue:v2`，在途老任务始终路由给老版本镜像直至自然清空。
3. **Checkpoint `schema_version` 迁移器**：对状态快照派（如 LangGraph），在 Checkpoint 元数据中写入 `schema_version`，加载旧快照时通过幂等 Upcaster 函数将字段结构升级为新 Schema。

---

### 2.6 全过程手算 / 逐帧推演（Worked Crash-Recovery & SQLite WAL Walkthrough）

为了把 WAL 落盘、幂等防重、无状态审批挂起与强杀重放彻底钉死在肌肉记忆里，下面我们对一个真实 **6 步生产退款与补丁发布 Agent（`run_id = "run-pay-042"`）** 做逐帧手算推演！

**任务剧本与故障注入设定**：
- `Step 1 (llm_analyze)`：LLM 分析客诉日志与订单状态（成本 `$0.45`，耗时 `6.0s`）；
- `Step 2 (write_charge)`：调用支付网关执行退款/调账 **`$500.00`**，携带确定性幂等键 `idem_2 = sha256("run-pay-042:step_2_write_charge:amt=500")[:24] = "9f4c2a8b1e70d315a4c28f09"`（耗时 `0.8s`）；
- `Step 3 (hitl_approve)`：触发高危发布审批门禁——**挂起 4 小时并彻底退出进程（0 RAM 占用）**；4 小时后值班主管 `alice` 通过回调批准；
- `Step 4 (llm_gen_patch)`：LLM 生成修复补丁并跑单测（成本 `$1.20`，耗时 `14.0s`）——**故障注入：在第 4 步写完 `STEP_STARTED`、LLM 推理跑到第 9 秒尚未提交 `STEP_COMPLETED` 时，宿主机突发 `SIGKILL` 强杀进程！**
- **进程重启恢复**：新进程拉起同一 `run_id = "run-pay-042"`，执行 Memoized Replay，跳过已完成步骤并继续跑完 `Step 4 → Step 5 (deploy_fix) → Step 6 (send_receipt)`！

#### 帧级执行轨迹与 SQLite WAL / Checkpoint 账本演变表

| 时刻与进程 PID | 执行动作与外部事件 | SQLite `events` 表新增行（`seq` / `event_type`） | `-wal` 刷盘与 `step_checkpoints` 状态 | 真实 LLM / 外部写调用计数 |
| :--- | :--- | :--- | :--- | :--- |
| **`T0` · PID 4102** | 启动 `run-pay-042` (`lease_epoch=1`)；进入 `Step 1` | `seq=1`: `(step_1, STEP_STARTED)`<br>`seq=2`: `(step_1, STEP_COMPLETED, {"root_cause": "tax_bug"})` | 2 次 `BEGIN IMMEDIATE` + `fsync(-wal)`；`step_1=COMPLETED` | `llm_calls=1` (`$0.45`), `charges=0` |
| **`T1` · PID 4102** | 进入 `Step 2 (write_charge)`，预写幂等键 `9f4c2a8b...` 后调用支付网关成功返回 `tx_8821` | `seq=3`: `(step_2, STEP_STARTED, key=9f4c2a8b...)`<br>`seq=4`: `(step_2, STEP_COMPLETED, {"tx": "tx_8821", "amt": 500})` | `fsync(-wal)` 固化；同时写入 `checkpoint(step_idx=2, event_seq=4)` | `llm_calls=1`, `charges=1` (**外部账本 1 笔 `$500`**) |
| **`T2` · PID 4102** | 进入 `Step 3 (hitl_approve)`，查 `approvals` 表为空，写挂起事件后抛 `SuspendedRunError` | `seq=5`: `(step_3, RUN_SUSPENDED, {"prompt": "Allow patch deploy?"})` | `runs.status='SUSPENDED'` 落盘；**PID 4102 优雅退出，常驻内存归零 (0 MB)** | `llm_calls=1`, `charges=1` |
| **`T2 + 4h` · API 回调** | 值班主管 `alice` 在审批后台点击通过（独立 Web 进程写入 DB） | `seq=6`: `(step_3, APPROVAL_GRANTED, {"approved": true, "reviewer": "alice"})` | `approvals` 表插入 `(run-pay-042, step_3, 1, 'alice')` 并 `fsync` | 无 Worker 存活，零算力开销 |
| **`T3` · PID 5819** | 调度器拉起全新进程 PID 5819（`lease_epoch=2`）恢复 `run-pay-042` | **零新写！** 加载 `checkpoint(event_seq=4)` + 增量 `seq=5,6` | **Memoized Replay 毫秒级命中**：`step_1` 跳过、`step_2` 跳过、`step_3` 命中 `approved=True` | **新增 `llm=0`, 新增 `charges=0`**（累计仍为 1 & 1） |
| **`T4` · PID 5819** | 推进到 `Step 4 (llm_gen_patch)`，先预写 `STEP_STARTED`，随即开始耗时 14s 的 LLM 推理 | `seq=7`: `(step_4, STEP_STARTED, key=3d91e7a0...)` | `seq=7` 已落盘 `fsync`；`step_4` 处于 `STARTED` 未闭合态 | `llm_calls` 发起第 2 次（中途未返回，按流式消耗计 `$0.75`） |
| **`T4 + 9s` · 崩溃!** | **宿主机内核发出 `SIGKILL` (OOMKilled)**，PID 5819 瞬间死亡！ | 无写入（内存栈与半截流式响应全部丢失） | `-wal` 中 `seq=1..7` 完整无损；`step_4` 无 `STEP_COMPLETED` | 进程死亡 |
| **`T5` · PID 6204** | 监控检测到心跳丢失，调度器拉起 PID 6204（`lease_epoch=3`）执行崩溃恢复 | **零重复写！** 从 `checkpoint(seq=4)` + 增量 `seq=5,6,7` 重建状态 | `step_1/2/3` 全部 **REPLAY HIT**；发现 `step_4` 仅有 `STARTED` 未闭合，精准定点续跑 `Step 4`！ | **`Step 1~3` 零重复调用！`write_charge` 绝对零重扣！** |
| **`T6` · PID 6204** | `Step 4` 执行成功，继续推进 `Step 5 (deploy_fix)` 与 `Step 6 (send_receipt)` | `seq=8`: `(step_4, STEP_COMPLETED)`<br>`seq=9..12`: `step_5` & `step_6` 的 `STARTED/COMPLETED` | `runs.status='COMPLETED'` 原子提交，触发 WAL 自动回写 | 累计 `Step 1~6` 有效步骤各完成 1 次，外部扣款严格 = **1 笔** |

#### 追问扩展：如果 `SIGKILL` 提前发生在 `T1` 的“支付已扣款但 `seq=4` 未落盘”临界窗口呢？
- PID 6204 重启后看到 `seq=3 (step_2, STEP_STARTED, key="9f4c2a8b1e70d315a4c28f09")` 却没有 `seq=4`；
- 引擎取出**完全相同的确定性幂等键 `9f4c2a8b1e70d315a4c28f09`** 重新请求支付网关；
- 支付网关在 `external_ledger(idempotency_key UNIQUE)` 命中已有记录 `tx_8821`，**不执行二次扣款**，直接返回原始凭证 `{"tx": "tx_8821", "amt": 500}`；
- PID 6204 补齐提交 `seq=4 (STEP_COMPLETED)` 后无缝推进到 `Step 3`，最终外部账本依然严格等于 **1 笔 `$500`**！

#### 账单与可靠性定量对比结算表（同一 6 步任务遭遇 1 次 HITL + 1 次 Step 4 SIGKILL）

| 量化指标 | 脆弱内存态运行时（无持久化重启） | SQLite WAL Durable Runner（本节方案） | 工程改善倍数 / 结论 |
| :--- | :--- | :--- | :--- |
| **`Step 1~3` 重复 LLM 调用次数** | `1` 次（从头重算 `Step 1`） | **`0` 次**（100% Memoized Replay 命中） | 彻底消除前序步骤重算浪费 |
| **`Step 2` 外部扣款执行次数** | **`2` 次（实损 `$500` 双倍扣款事故！）** | **`1` 次（严格零重复扣款）** | 外部资金副作用 100% 免疫 |
| **4 小时审批期常驻进程内存** | `~22 MB`（且发版即全量丢失） | **`0 MB`**（进程退出，仅占磁盘 ~2.4 KB WAL） | 支持万级并发长时挂起审批 |
| **故障恢复额外耗时（追平到 Step 4）** | `6.0s + 0.8s + 4h 重新找人审批!` | **`~1.8 ms`**（SQLite 本地加载快照与重放 3 条增量） | 恢复耗时压缩超过 **3,000×** |
| **重跑总 Token/算力浪费** | 全部前序步骤 + 崩溃中步骤重算 | 仅重算崩溃瞬间未完成的 `Step 4` 单个步骤 | 算力浪损收敛至单步边界 $O(1)$ |

---

### 2.7 生产架构选型决策树与定量对比

不同规模与可靠等级的 Agent 系统，切忌一上来就盲目搭建重量级分布式集群，也绝不能在核心资金链路上裸跑内存脚本。按并发量、挂起周期与高可用等级沿决策树精准选型：

```mermaid
flowchart TD
    Q1{"任务是否耗时小于 30s 且零不可逆写操作?"}
    Q1 -- "是 (纯只读短问答)" --> M1["方案 A: 内存态 FSM (agent-loop-fsm)<br/>零存储开销, 失败整次重试"]
    Q1 -- "否 (长程 / 含副作用 / 需审批)" --> Q2{"是否单机/边缘部署且并发活跃 Run 小于 50?"}
    Q2 -- "是" --> M2["方案 B: SQLite WAL 单机引擎<br/>(DurableRunner / LangGraph SqliteSaver)<br/>零外部依赖, 毫秒级本地恢复"]
    Q2 -- "否 (多 Pod 集群 / HA 故障转移)" --> Q3{"核心诉求是否为高频图状态修改、Time-Travel 调试与 Python 原生开发?"}
    Q3 -- "是 (应用级多轮 Agent 编排)" --> M3["方案 C: PostgreSQL Checkpointer<br/>(LangGraph PostgresSaver + 任务队列)<br/>支持分叉调试与百万级 Checkpoint"]
    Q3 -- "否 (跨微服务 Saga / 跨周长事务 / 强故障转移)" --> Q4{"团队能否承担独立 Temporal 集群运维成本?"}
    Q4 -- "是 (企业级关键任务平台)" --> M4["方案 D: Temporal Event-Sourced 集群<br/>Activity 心跳接管, 强确定性沙箱与版本演化"]
    Q4 -- "否 (追求轻量 Serverless 耐久执行)" --> M5["方案 E: Restate / DBOS 轻量引擎<br/>单二进制 Journaled State, 低运维门槛"]
```

| 选型维度 | 方案 A：内存态 FSM | 方案 B：SQLite WAL 单机 | 方案 C：Postgres Checkpointer（LangGraph） | 方案 D：Temporal 集群 |
| :--- | :--- | :--- | :--- | :--- |
| **最大并发活跃 Run** | 受单机 RAM 限制 | `< 50`（受单文件写锁序列化限制） | `1,000 ~ 50,000+`（行级锁 + 连接池） | `100,000 ~ 10,000,000+`（分片历史服务） |
| **进程崩溃恢复耗时** | 无法恢复（丢状态） | **`1 ~ 5 ms`**（本地磁盘直读） | `15 ~ 60 ms`（网络 RTT + SQL 读取） | `30 ~ 150 ms`（集群健康 Worker 自动接管） |
| **跨节点自动故障转移（HA）** | 无 | 无（强绑定本地卷；需 Litestream 备灾） | 需外配队列（Redis/SQS/PGMQ）重投任务 | **原生内置**（Heartbeat 超时 1 秒内异机接管） |
| **HITL 长时挂起支持** | 差（占内存、发版丢失） | 优（支持数天，0 内存） | 优（支持数周，支持原位改状态恢复） | **极优**（支持跨月/跨年休眠与 Signal 唤醒） |
| **代码确定性心智负担** | 无 | 低（步骤级 Memoization） | 低（仅 `interrupt()` 前半节点需幂等） | **高**（全 Workflow 强沙箱 + `patched()` 版本管理） |
| **运维复杂度与成本** | 极低 | 极低（零独立进程） | 中（复用企业现有 RDS PostgreSQL） | 高（需维护 Temporal Server + ES/Cassandra 或用 Cloud） |
| **最佳适用场景** | 原型 Demo、无状态短问答 | 本地 Coding Agent、CLI 工具、单机小团队服务 | 企业多轮对话 Agent、需 Time-Travel 调试与人工改状态的编排流 | 金融清结算 Agent、跨微服务基础设施变更、大规模后台长程编排底座 |

---

### 2.8 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：Temporal Workflow 主体误调 `datetime.now()` 与 `uuid.uuid4()`，发版后千条在途审批任务瞬间爆发 `NonDeterminismError`
- **① 事故现象与典型日志**：
  - 某金融 Agent 平台将 1,200 条等待风控主管审批的长程任务挂起在 Temporal 上；第二天业务发版顺手在 Workflow 主逻辑里加了一句 `trace_tag = f"{datetime.now().date()}-{uuid.uuid4().hex[:6]}"` 并用 `if datetime.now().hour >= 20:` 决定是否发夜间告警。发版 10 分钟后审批回调涌入，监控瞬间飙红，Worker 日志刷屏：
  ```text
  WARN  temporalio.worker._workflow_instance: Failed activation on workflow run_id=wf-90841
  temporalio.exceptions.NondeterminismError: History machine does not match command:
    Expected ActivityTaskScheduled(type="send_day_alert"), got ActivityTaskScheduled(type="send_night_alert")
    at workflow_replay_seq=14 (previous_event_id=37)
  ```
  - 更糟的是，在 Temporal 中 `NondeterminismError` 默认被视为**可恢复的 Workflow Task 失败而非直接终止 Workflow**，导致 Worker 不断拉取历史、不断重放失败、陷入死循环打满 CPU！
- **② 底层根因传导链**：
  - 昨天挂起前，Workflow 在下午 15:00 执行了 `send_day_alert` 并把事件写进了 Event History；今天 21:00 审批唤醒恢复时，代码直调宿主机的 `datetime.now()` 返回 21 点，重放执行流走进了 `else` 分支试图发出 `send_night_alert` 命令，Rust `sdk-core` 校验历史状态机时发现命令与 `event_id=37` 冲突，立即熔断重放！同时 `uuid.uuid4()` 每次重放产出不同字符串，也会污染下游参数一致性。
- **③ 一线诊断命令与复现核验**：
  ```bash
  # 1. 从 Temporal 导出卡住的 Workflow 原始 Event History JSON
  temporal workflow show --workflow-id wf-90841 --output json > stuck_history.json

  # 2. 用 Python SDK 内置 Replayer 在本地离线精准复现报错行号
  python -c "
  import asyncio, json
  from temporalio.worker import Replayer
  from my_workflows import RefundAgentWorkflow
  async def main():
      replayer = Replayer(workflows=[RefundAgentWorkflow])
      await replayer.replay_workflow(json.load(open('stuck_history.json')))
  asyncio.run(main())
  "
  ```
- **④ 生产修复与 CI 防回归门禁**：
  1. 紧急止血：立刻回滚 Worker 镜像或用 `workflow.patched("night-alert-routing-v2")` 包裹新分支逻辑，老任务重放未见 Marker 走旧路径安全跑完；
  2. 代码根治：强制开启 Temporal 默认 `SandboxedWorkflowRunner`（禁止随意配置 `UnsandboxedWorkflowRunner` 绕过拦截），将所有时间与随机源统一替换为 **`workflow.now()`** 与 **`workflow.uuid4()`**；
  3. **CI 防回归门禁**：每周从生产抽样 50 条代表性长程 Workflow History JSON 存入测试库，在每次 PR 合入前由 CI 自动运行 `Replayer.replay_workflows()`，凡出现 `NondeterminismError` 一律阻断合入！

#### 事故二：20 个并发 Agent Run 共享 SQLite 默认 Rollback Journal + `DEFERRED` 事务，高峰期疯狂报 `OperationalError: database is locked` 且 `-wal` 暴涨至 4.2 GB
- **① 事故现象与监控日志**：
  - 团队上线了一台单机 16 核的多租户 Agent 后台服务，用内置 `sqlite3.connect("agent_state.db")` 落盘检查点。平时 2–3 个测试任务相安无事，上线首日中午涌入 20 个并发 Agent 任务后，错误率飙升至 38%，大量任务中断丢失状态：
  ```text
  sqlite3.OperationalError: database is locked
    File "durable_runner.py", line 142, in save_step
      self.conn.execute("INSERT INTO events(...) VALUES (...)")
  ```
  - 值班同学临时加上 `PRAGMA journal_mode=WAL;` 后锁报错少了一半，但 6 小时后磁盘告警暴红：主库只有 80 MB，而 **`agent_state.db-wal` 竟然膨胀到了 4.2 GB**，所有查询延迟从 2 ms 恶化到 900 ms！
- **② 底层根因传导链**：
  - **第一重根因（读升写死锁绕过超时）**：默认 `isolation_level=""` 使用 `BEGIN DEFERRED`。协程 A 先 `SELECT` 拿了 `SHARED` 锁，协程 B 也 `SELECT` 拿了 `SHARED` 锁；随后两者都要执行 `INSERT` 升级写锁，SQLite 判定升级死锁，**直接无视 `busy_timeout` 在 0ms 内抛 `database is locked`**！
  - **第二重根因（长读事务触发 WAL Checkpoint 饥饿）**：后台一个审计看板脚本为了导出报表，打开 SQLite 连接执行了 `SELECT * FROM events` 后未及时 `fetchall()` / `close()`，一直挂着一个早期的快照读事务；该旧 `end-mark` 像一根钉子死死卡住 WAL Checkpoint 指针，导致后续几万笔写入只能不断追加在 `-wal` 末尾而永远无法截断回收！
- **③ 一线诊断 SQL 与系统命令**：
  ```bash
  # 1. 检查当前数据库实际 journal_mode、busy_timeout 与 WAL 文件物理大小
  ls -lh agent_state.db*
  sqlite3 agent_state.db "PRAGMA journal_mode; PRAGMA synchronous; PRAGMA busy_timeout; PRAGMA wal_checkpoint(PASSIVE);"
  # 若 wal_checkpoint 返回 (busy=1, log_frames=..., checkpointed_frames < log_frames)，说明存在长读事务卡死截断！

  # 2. 查找当前所有占用该 SQLite 文件句柄的进程（定位僵尸长读连接）
  lsof agent_state.db agent_state.db-wal 2>/dev/null || fuser -v agent_state.db
  ```
- **④ 生产修复与 CI 防回归门禁**：
  1. 连接初始化强制固化四件套：`isolation_level=None` + `PRAGMA journal_mode=WAL;` + `PRAGMA synchronous=FULL;` + `PRAGMA busy_timeout=5000;`，并且所有写事务一律显式 **`BEGIN IMMEDIATE ... COMMIT`**；
  2. 在进程内引入单写者协程队列（Writer Actor）或严格限制读连接存活周期（查询完毕立刻释放游标并提交），定期监控 `wal_size_mb > 128` 报警；一旦并发写入持续超过 50 活跃 Run，果断迁移至 PostgreSQL（`PostgresSaver`）；
  3. **CI 并发压测门禁**：单测必须包含 20 线程/协程并发高频读写同一 SQLite WAL 库 1,000 次事务的混沌测试，硬性断言 `OperationalError == 0` 且最终 `wal_checkpoint(TRUNCATE)` 成功归零！

#### 事故三：支付工具成功扣款后 2ms、本地 Checkpoint `COMMIT` 前 Pod 遭 OOMKilled，未传 `Idempotency-Key` 引发客户双倍扣款
- **① 事故现象与对账告警**：
  - 电商售后 Agent 负责自动审批并执行 `$200` 以内的小额赔付退款。某次大促高峰，Worker 容器在执行 `refund_payment(order_id="ORD-7712", amount=158.00)` 后发生突发内存尖刺触发 K8s `OOMKilled (Exit Code 137)`；30 秒后新 Pod 自动接管重启该 Run，次日财务对账报警：**订单 `ORD-7712` 被支付网关连续扣出两笔 `$158.00`！**
  ```text
  [AUDIT ALERT] Duplicate payout detected!
    order_id=ORD-7712 | tx_1=ch_99201 (14:02:11.104, $158.00) | tx_2=ch_99284 (14:02:44.819, $158.00)
    local_wal_events: seq=11 STEP_STARTED (14:02:10.912) -> [NO MATCHING COMPLETED] -> seq=12 STEP_STARTED (14:02:44.501) -> seq=13 STEP_COMPLETED
  ```
- **② 底层根因传导链**：
  - `14:02:11.104` 支付网关已成功扣款并返回 HTTP 200；`14:02:11.106`（仅隔 2ms）本地解析响应大 JSON 时触发容器内存上限被内核 `SIGKILL`，`STEP_COMPLETED` 未及写入 WAL。
  - 更致命的是，开发同学在调用支付接口时每次在函数内部临时生成 `request_id = str(uuid.uuid4())`，重启重跑时生成了一个**全新的随机 `request_id`**，导致支付网关的幂等校验形同虚设，把重试请求当成了一笔全新赔付放行！
- **③ 一线诊断 SQL 与查重核验**：
  ```sql
  -- 1. 扫描本地 WAL 中所有存在“多次 STEP_STARTED”或“未闭合悬挂 STARTED”的高危副作用步骤
  SELECT run_id, step_id, COUNT(*) AS start_attempts,
         SUM(CASE WHEN event_type = 'STEP_COMPLETED' THEN 1 ELSE 0 END) AS completed_cnt
  FROM events
  WHERE step_id LIKE '%pay%' OR step_id LIKE '%refund%' OR step_id LIKE '%charge%'
  GROUP BY run_id, step_id
  HAVING start_attempts > 1 OR completed_cnt = 0;
  ```
- **④ 生产修复与 CI 防回归门禁**：
  1. 彻底废除 Activity 内部随机 `uuid4()` 请求号！改为在写 `STEP_STARTED` 时即由引擎确定性生成并持久化 `idempotency_key = sha256(f"{run_id}:{step_id}:{canonical_args_hash}")[:24]`，通过函数签名强制透传给一切外部写工具（如 HTTP Header `Idempotency-Key`）；
  2. 对 Tier B/C 不支持幂等键的下游，在 `runner.step(..., side_effect_policy="at_most_once")` 检测到未闭合 `STEP_STARTED` 时，先执行 `reconcile_fn` 探测对账，无法对账则立刻挂起转人工核查；
  3. **CI Chaos 门禁**：保留 `scripts/run-labs.py --node durable-execution --mode bugs` 风格的临界窗口注入测试（在外部写成功之后、本地 `STEP_COMPLETED` 提交之前硬注入进程退出），强制断言恢复后 `external_ledger` 记录数严格 `== 1`！

---

## 3. 工程实战与渐进式生产代码（SQLite WAL + 幂等临界窗 + 无状态审批 + Saga 补偿 + 崩溃基准）

下面是一套零第三方依赖、纯 Python 标准库可直接运行的生产级 **SQLite WAL Durable Runner** 与 **自动化混沌崩溃对比基准**，完整演进并验证五大核心机制：
1. `PRAGMA journal_mode=WAL; synchronous=FULL; busy_timeout=5000;` + 显式 `BEGIN IMMEDIATE` 原子提交；
2. `lease_epoch` Fencing Token 校验（防僵尸 Worker 过期覆写）；
3. 带参数哈希的确定性幂等键 `sha256(run_id:step_id:args_hash)[:24]` 与外部模拟支付台账（验证 Crash-After-Effect 窗口零双扣）；
4. 无状态 HITL 审批挂起/唤醒（`RUN_SUSPENDED` → 释放全部对象 → `APPROVAL_GRANTED` → 恢复）与逆序 Saga 补偿；
5. 同场定量对比 **脆弱内存态运行时** vs **SQLite WAL Durable Runner** 的副作用次数、LLM 重复调用次数与恢复耗时。

```python
"""生产级 SQLite WAL Durable Execution Runner 与混沌崩溃基准（纯 Python stdlib）。"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Callable


class SuspendedRunError(Exception):
    """当步骤需要人工审批或外部异步回调时抛出，用于优雅退出并彻底释放内存。"""

    def __init__(self, run_id: str, step_id: str, prompt: str) -> None:
        self.run_id = run_id
        self.step_id = step_id
        self.prompt = prompt
        super().__init__(f"Run {run_id} suspended at {step_id}: {prompt}")


class StaleLeaseError(RuntimeError):
    """当僵尸 Worker 携带过期 lease_epoch 试图写入状态时抛出，阻断脑裂覆写。"""


def canonical_idempotency_key(run_id: str, step_id: str, args: dict[str, Any] | None = None) -> str:
    """确定性派生 24 位十六进制幂等键：纳入规范化参数哈希防重放漂移。"""
    args_canonical = json.dumps(args or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    args_hash = hashlib.sha256(args_canonical.encode("utf-8")).hexdigest()[:16]
    raw = f"{run_id}:{step_id}:{args_hash}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class DurableRunner:
    """支持 SQLite WAL、Fencing Token、幂等防重、周期 Checkpoint、HITL 挂起与 Saga 补偿的执行引擎。"""

    def __init__(self, db_path: str | Path, *, checkpoint_interval: int = 2) -> None:
        self.db_path = str(db_path)
        self.checkpoint_interval = checkpoint_interval
        # isolation_level=None 关闭隐式 DEFERRED 事务，全量改用显式 BEGIN IMMEDIATE 防读升写死锁
        self.conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=5.0)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.execute("PRAGMA wal_autocheckpoint=1000;")
        self._init_schema()
        self._compensations: dict[str, list[tuple[str, Callable[[str], Any]]]] = {}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DurableRunner":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                lease_epoch INTEGER NOT NULL DEFAULT 1,
                completed_steps INTEGER NOT NULL DEFAULT 0,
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
            CREATE UNIQUE INDEX IF NOT EXISTS idx_events_terminal
                ON events(run_id, step_id, event_type)
                WHERE event_type IN ('STEP_COMPLETED', 'APPROVAL_GRANTED', 'COMPENSATION_COMPLETED');
            CREATE TABLE IF NOT EXISTS checkpoints (
                run_id TEXT NOT NULL,
                step_count INTEGER NOT NULL,
                event_seq INTEGER NOT NULL,
                memo_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (run_id, step_count)
            );
            """
        )

    def acquire_lease(self, run_id: str) -> int:
        """为当前 Worker 签发单调递增 Fencing Token (lease_epoch)，自动作废旧僵尸进程。"""
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute("SELECT lease_epoch FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                epoch = 1
                self.conn.execute(
                    "INSERT INTO runs(run_id, status, lease_epoch, completed_steps, updated_at) VALUES (?, 'RUNNING', ?, 0, ?)",
                    (run_id, epoch, now),
                )
            else:
                epoch = int(row[0]) + 1
                self.conn.execute(
                    "UPDATE runs SET status='RUNNING', lease_epoch=?, updated_at=? WHERE run_id=?",
                    (epoch, now, run_id),
                )
            self.conn.execute("COMMIT")
            return epoch
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _load_memo_from_checkpoint_and_tail(self, run_id: str) -> tuple[dict[str, Any], int]:
        """O(T mod K) 增量恢复：先读最新 Checkpoint，再仅重放尾部增量事件。"""
        cp = self.conn.execute(
            "SELECT event_seq, memo_json FROM checkpoints WHERE run_id=? ORDER BY step_count DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if cp:
            last_seq, memo = int(cp[0]), json.loads(cp[1])
        else:
            last_seq, memo = 0, {}

        tail_rows = self.conn.execute(
            "SELECT seq, step_id, payload_json FROM events "
            "WHERE run_id=? AND seq>? AND event_type='STEP_COMPLETED' ORDER BY seq ASC",
            (run_id, last_seq),
        ).fetchall()
        for seq, step_id, payload in tail_rows:
            memo[step_id] = json.loads(payload)
            last_seq = int(seq)
        return memo, last_seq

    def _append_event(
        self,
        run_id: str,
        step_id: str,
        event_type: str,
        idem_key: str,
        payload: Any,
        *,
        lease_epoch: int | None = None,
        next_status: str | None = None,
    ) -> int:
        now = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if lease_epoch is not None:
                row = self.conn.execute("SELECT lease_epoch FROM runs WHERE run_id=?", (run_id,)).fetchone()
                if row is not None and int(row[0]) != lease_epoch:
                    raise StaleLeaseError(
                        f"Zombie worker blocked: run={run_id} local_epoch={lease_epoch} != db_epoch={row[0]}"
                    )

            cur = self.conn.execute(
                "INSERT INTO events(run_id, step_id, event_type, idempotency_key, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, step_id, event_type, idem_key, json.dumps(payload, ensure_ascii=False), now),
            )
            seq = int(cur.lastrowid)

            if next_status is not None:
                self.conn.execute(
                    "UPDATE runs SET status=?, updated_at=? WHERE run_id=?",
                    (next_status, now, run_id),
                )
            if event_type == "STEP_COMPLETED":
                self.conn.execute(
                    "UPDATE runs SET completed_steps = completed_steps + 1, updated_at=? WHERE run_id=?",
                    (now, run_id),
                )
                cnt = int(
                    self.conn.execute("SELECT completed_steps FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
                )
                if cnt % self.checkpoint_interval == 0:
                    rows = self.conn.execute(
                        "SELECT step_id, payload_json FROM events "
                        "WHERE run_id=? AND event_type='STEP_COMPLETED' ORDER BY seq ASC",
                        (run_id,),
                    ).fetchall()
                    memo = {s: json.loads(p) for s, p in rows}
                    self.conn.execute(
                        "INSERT OR REPLACE INTO checkpoints(run_id, step_count, event_seq, memo_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (run_id, cnt, seq, json.dumps(memo, ensure_ascii=False), now),
                    )
            self.conn.execute("COMMIT")
            return seq
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def step(
        self,
        run_id: str,
        step_id: str,
        fn: Callable[[str], Any],
        *,
        lease_epoch: int,
        args_for_hash: dict[str, Any] | None = None,
        compensate_fn: Callable[[str], Any] | None = None,
    ) -> Any:
        """持久化步骤执行：先查 Memoized Replay，未命中则预写 STARTED 并透传幂等键执行。"""
        memo, _ = self._load_memo_from_checkpoint_and_tail(run_id)
        if compensate_fn is not None:
            self._compensations.setdefault(run_id, []).append((step_id, compensate_fn))
        if step_id in memo:
            return memo[step_id]

        idem_key = canonical_idempotency_key(run_id, step_id, args_for_hash)
        self._append_event(
            run_id, step_id, "STEP_STARTED", idem_key, {"attempt_ts": time.time()}, lease_epoch=lease_epoch
        )
        result = fn(idem_key)  # 外部工具必须使用 idem_key 去重
        self._append_event(run_id, step_id, "STEP_COMPLETED", idem_key, result, lease_epoch=lease_epoch)
        return result

    def wait_approval(self, run_id: str, step_id: str, prompt: str, *, lease_epoch: int) -> dict[str, Any]:
        """无状态人工审批挂起：未决前落盘 RUN_SUSPENDED 并抛异常退出释放内存。"""
        row = self.conn.execute(
            "SELECT payload_json FROM events "
            "WHERE run_id=? AND step_id=? AND event_type='APPROVAL_GRANTED'",
            (run_id, step_id),
        ).fetchone()
        if row:
            return json.loads(row[0])
        idem_key = canonical_idempotency_key(run_id, step_id)
        self._append_event(
            run_id,
            step_id,
            "RUN_SUSPENDED",
            idem_key,
            {"prompt": prompt},
            lease_epoch=lease_epoch,
            next_status="SUSPENDED",
        )
        raise SuspendedRunError(run_id, step_id, prompt)

    def grant_approval(self, run_id: str, step_id: str, *, reviewer: str, approved: bool) -> None:
        """外部审批系统回调写入审批决策（无需 Worker 存活）。"""
        idem_key = canonical_idempotency_key(run_id, f"{step_id}:approval")
        self._append_event(
            run_id,
            step_id,
            "APPROVAL_GRANTED",
            idem_key,
            {"reviewer": reviewer, "approved": approved},
        )

    def compensate_saga(self, run_id: str, *, lease_epoch: int) -> list[str]:
        """按正向步骤严格逆序执行幂等 Saga 补偿，补偿进度同样持久化落盘。"""
        done_rows = self.conn.execute(
            "SELECT step_id FROM events WHERE run_id=? AND event_type='COMPENSATION_COMPLETED'",
            (run_id,),
        ).fetchall()
        already_done = {r[0] for r in done_rows}
        executed: list[str] = []
        for step_id, comp_fn in reversed(self._compensations.get(run_id, [])):
            if step_id in already_done:
                continue
            comp_key = canonical_idempotency_key(run_id, f"{step_id}:compensate")
            res = comp_fn(comp_key)
            self._append_event(
                run_id,
                step_id,
                "COMPENSATION_COMPLETED",
                comp_key,
                res,
                lease_epoch=lease_epoch,
                next_status="COMPENSATING",
            )
            executed.append(step_id)
        self.conn.execute(
            "UPDATE runs SET status='COMPENSATED', updated_at=? WHERE run_id=?", (time.time(), run_id)
        )
        return executed

    def mark_completed(self, run_id: str, *, lease_epoch: int) -> None:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute("SELECT lease_epoch FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is not None and int(row[0]) != lease_epoch:
                raise StaleLeaseError(f"Stale lease on mark_completed: {lease_epoch} != {row[0]}")
            self.conn.execute(
                "UPDATE runs SET status='COMPLETED', updated_at=? WHERE run_id=?", (time.time(), run_id)
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise


# ============================================================================
# 自动化混沌验证与定量对比基准（脆弱内存重启 vs SQLite WAL DurableRunner）
# ============================================================================
def run_chaos_benchmark() -> None:
    print("=== 混沌崩溃基准：脆弱内存重启 vs SQLite WAL DurableRunner ===\n")

    # 1) 脆弱内存态基线：Step 2 扣款成功，Step 4 遭遇崩溃从头重跑
    naive_llm_calls, naive_charges = 0, 0

    def naive_workflow(crash_at_step4: bool) -> str:
        nonlocal naive_llm_calls, naive_charges
        naive_llm_calls += 1  # Step 1 LLM
        naive_charges += 1    # Step 2 外部扣款 $500（无幂等键）
        if crash_at_step4:
            raise SystemExit("SIGKILL at Step 4")
        naive_llm_calls += 1  # Step 4 LLM
        return "deployed"

    try:
        naive_workflow(crash_at_step4=True)
    except SystemExit:
        naive_workflow(crash_at_step4=False)
    print(f"[脆弱内存重启] LLM调用={naive_llm_calls} (多烧1次), 外部扣款={naive_charges} (严重双倍扣款!)")

    # 2) SQLite WAL DurableRunner：覆盖 Crash-After-Effect 临界窗口 + HITL 挂起 + Step 4 强杀
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "durable_bench.db"
        external_ledger: dict[str, dict[str, Any]] = {}  # 模拟带 idempotency_key UNIQUE 约束的支付网关
        metrics = {"llm_calls": 0, "remote_pay_rpc": 0, "saga_refunds": 0}

        def remote_payment_api(idem_key: str, amount: int) -> dict[str, Any]:
            metrics["remote_pay_rpc"] += 1
            if idem_key not in external_ledger:
                external_ledger[idem_key] = {"tx_id": f"tx_{len(external_ledger)+1:04d}", "amount": amount}
            return external_ledger[idem_key]

        def execute_6step(
            runner: DurableRunner,
            run_id: str,
            *,
            crash_in_pay_window: bool = False,
            crash_at_step4: bool = False,
        ) -> dict[str, Any]:
            epoch = runner.acquire_lease(run_id)
            plan = runner.step(
                run_id,
                "step_1_llm_analyze",
                lambda _k: (metrics.__setitem__("llm_calls", metrics["llm_calls"] + 1) or {"bug": "tax"}),
                lease_epoch=epoch,
            )

            def do_pay(k: str) -> dict[str, Any]:
                tx = remote_payment_api(k, 500)
                if crash_in_pay_window:
                    raise SystemExit("SIGKILL 1ms AFTER remote pay succeeded & BEFORE local COMMIT!")
                return tx

            tx = runner.step(
                run_id,
                "step_2_write_charge",
                do_pay,
                lease_epoch=epoch,
                args_for_hash={"order": "ORD-042", "amount": 500},
                compensate_fn=lambda ck: (
                    metrics.__setitem__("saga_refunds", metrics["saga_refunds"] + 1) or {"refunded_key": ck}
                ),
            )
            decision = runner.wait_approval(run_id, "step_3_hitl_approve", "Deploy tax patch?", lease_epoch=epoch)
            if not decision["approved"]:
                reverted = runner.compensate_saga(run_id, lease_epoch=epoch)
                return {"status": "aborted_and_compensated", "reverted": reverted}

            def do_patch(_k: str) -> dict[str, Any]:
                metrics["llm_calls"] += 1
                if crash_at_step4:
                    raise SystemExit("SIGKILL mid-Step 4 before STEP_COMPLETED!")
                return {"patch": f"fix_{plan['bug']}", "tx": tx["tx_id"]}

            patch = runner.step(run_id, "step_4_llm_patch", do_patch, lease_epoch=epoch)
            deploy = runner.step(run_id, "step_5_deploy", lambda k: {"live": True, "k": k}, lease_epoch=epoch)
            runner.mark_completed(run_id, lease_epoch=epoch)
            return {"status": "completed", "patch": patch, "deploy": deploy}

        # 阶段 A: 模拟 Crash-After-Effect 窗口（扣款已成功但本地未 COMMIT）
        with DurableRunner(db_path) as r1:
            try:
                execute_6step(r1, "run-pay-042", crash_in_pay_window=True)
            except SystemExit:
                pass

        # 阶段 B: 重启恢复 -> 幂等重放扣款（零双扣！）-> 命中 Step 3 审批挂起退出（释放进程）
        with DurableRunner(db_path) as r2:
            try:
                execute_6step(r2, "run-pay-042")
            except SuspendedRunError:
                pass

        # 阶段 C: 4 小时后审批通过 -> 新进程拉起 -> Step 4 注入 SIGKILL 强杀
        with DurableRunner(db_path) as r3:
            r3.grant_approval("run-pay-042", "step_3_hitl_approve", reviewer="alice", approved=True)
            try:
                execute_6step(r3, "run-pay-042", crash_at_step4=True)
            except SystemExit:
                pass

        # 阶段 D: 最终恢复跑完，同时测试僵尸进程旧 lease_epoch 被物理拦截
        t0 = time.perf_counter()
        with DurableRunner(db_path) as r4:
            final_out = execute_6step(r4, "run-pay-042")
            replay_ms = (time.perf_counter() - t0) * 1000
            stale_blocked = False
            try:
                r4._append_event("run-pay-042", "step_fake", "STEP_STARTED", "k", {}, lease_epoch=1)
            except StaleLeaseError:
                stale_blocked = True

        print(
            f"[SQLite WAL 引擎] 最终状态={final_out['status']} | 外部支付真实扣款笔数={len(external_ledger)} "
            f"(RPC重试含去重={metrics['remote_pay_rpc']}) | 总LLM调用={metrics['llm_calls']} "
            f"(Step1仅1次!) | 恢复耗时={replay_ms:.2f}ms | 僵尸Epoch拦截={stale_blocked}"
        )
        assert len(external_ledger) == 1, "支付台账必须严格只有 1 笔！"
        assert stale_blocked, "过期 Fencing Token 必须被拦截！"

        # 阶段 E: 额外验证人工拒绝审批时触发逆序 Saga 补偿
        with DurableRunner(db_path) as r5:
            try:
                execute_6step(r5, "run-reject-099")
            except SuspendedRunError:
                r5.grant_approval("run-reject-099", "step_3_hitl_approve", reviewer="bob", approved=False)
                aborted = execute_6step(r5, "run-reject-099")
                print(f"[Saga 逆序补偿] 人工拒绝后自动回滚={aborted['reverted']} | 退款补偿调用={metrics['saga_refunds']}")
                assert aborted["reverted"] == ["step_2_write_charge"]


if __name__ == "__main__":
    run_chaos_benchmark()
```

### 预期定量验证输出对照表

| 运行场景与评测项 | 脆弱内存重启基线 | SQLite WAL Durable Runner | 达标判据（Invariant） |
| :--- | :--- | :--- | :--- |
| **Step 1 LLM 真实调用次数** | `2` 次（重复计费） | **`1` 次**（崩溃重启 100% Memoize 命中） | `step_1_calls == 1` |
| **外部支付台账真实扣款笔数（含临界窗崩溃）** | **`2` 笔（双倍扣款资损）** | **`1` 笔**（同 `idem_key` 下游去重） | `len(external_ledger) == 1` |
| **Step 3 HITL 审批等待期间驻留内存** | 常驻协程/对象（发版即丢） | **`0 MB`**（连接与对象彻底退出销毁） | `SuspendedRunError` 释放全部栈帧 |
| **旧代次僵尸 Worker 写入拦截** | 静默覆盖最新状态（数据损毁） | **抛出 `StaleLeaseError` 硬阻断** | `stale_blocked == True` |
| **人工拒绝审批触发 Saga 补偿** | 已扣款项永久滞留无法自动撤回 | **逆序自动补偿 `step_2_write_charge`** | `reverted == ["step_2_write_charge"]` |
| **单次重启 Checkpoint+增量重放耗时** | 重新执行全部前序步骤（秒~分钟级） | **`~1–4 ms`**（本地 WAL 毫秒级追平） | `< 20 ms`（千步以内） |

### 生产上线前工程检查清单（Engineering Checklist）
- [ ] **存储与事务四件套**：SQLite 生产库已强制开启 `WAL`、`synchronous=FULL`、`busy_timeout >= 5000`，所有写操作均使用显式 `BEGIN IMMEDIATE`（杜绝默认 `DEFERRED` 读升写死锁）。
- [ ] **端到端确定性幂等键**：所有外部写工具（支付、工单、邮件、建资源）均透传基于 `(run_id, step_id, canonical_args_hash)` 预写落盘的 `Idempotency-Key`，严禁在工具内部生成随机 `uuid4()`。
- [ ] **Fencing Token 租约校验**：多 Worker 抢占调度场景中，所有状态写入均带 `WHERE lease_epoch = ?` 原子校验，物理拦截 GC 停顿后苏醒的僵尸节点。
- [ ] **无状态审批零内存驻留**：任何超过 30 秒的人工审批或外部异步回调，一律落盘 `RUN_SUSPENDED` 退出执行栈，绝不用内存 `asyncio.Event` 挂起协程。
- [ ] **WAL 体积与悬挂步骤巡检**：配置 `-wal` 体积监控告警（防长读事务饥饿），并配置定时任务扫描超 10 分钟仍未闭合的 `STEP_STARTED`（In-Doubt）记录。
- [ ] **CI 历史重放与崩溃混沌门禁**：每次发版前同时跑通“临界窗口 `os._exit(1)` 防重测试”与“线上真实历史日志重放兼容性测试”。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Martin Kleppmann《Designing Data-Intensive Applications (DDIA)》** 的事务、线性化与事件日志理论，与两大生产标杆——**`langchain-ai/langgraph`**（Agent 状态图框架）和 **`temporalio/sdk-python`**（工业级通用分布式工作流引擎）放在同一张坐标系里，就能彻底看透持久化执行的本质分歧：**所有持久化执行都在回答同一个问题——如何把易失的内存调用栈外化为可恢复的持久存储，但两大范式选择了完全不同的状态表示单位。**

- **DDIA 第 7/9/11/12 章的统一底层原语**：一切容错系统都可归约为「**不可变事实日志（Append-Only Log）+ 派生状态快照（Materialized Snapshot）**」以及「**端到端幂等键 / Fencing Token**」。日志保证历史因果可审计、崩溃不丢增量；快照保证恢复时间复杂度 $O(1)$ 而非随历史长度线性退化；Fencing Token 防止被 GC 暂停或网络分区卡住的僵尸 Worker 苏醒后把旧写入覆盖到新状态上。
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

---

### 4.2 标杆源码深度拆解（模块路径、行级核心机制与工程取舍）

#### 1) `temporalio/sdk-python`：Rust Core Activation 重放引擎、Deterministic Sandbox 与 Activity 心跳重试

- **核心模块路径**：
  - `temporalio/worker/_workflow_instance.py`：`WorkflowInstanceImpl` 管理单个 Workflow 实例的激活（`activate()`）、命令生成（`Commands`）与 Python `asyncio` 自定义事件循环推进。
  - `temporalio/worker/workflow_sandbox/`（`_importer.py`、`_restrictions.py`、`SandboxedWorkflowRunner`）：Python 确定性沙箱实现。
  - `temporalio/worker/_replayer.py`（`Replayer`）与 `temporalio/worker/_activity.py`（`_ActivityWorker`）：离线历史重放验证器与 Activity 心跳/退避重试执行器。
- **行级执行流与 Determinism 强制机制**：
  - **Rust `sdk-core` 状态机桥接 + 确定性单线程事件循环**：Temporal Python SDK 底层通过 PyO3 嵌套了 Rust 编写的 `sdk-core`。Server 并不把成百上千条原始 Protobuf `HistoryEvent` 丢给 Python 自己解析，而是由 Rust Core 内部的事件状态机将 `WorkflowTaskStarted`、`ActivityTaskScheduled`、`ActivityTaskCompleted`、`SignalExternalWorkflow` 等历史折叠成紧凑的 **`WorkflowActivation`**（内含一批 `ActivationJob`）推送给 `_workflow_instance.py`；Python 侧的自定义单线程事件循环每推进一拍，把协程 `await workflow.execute_activity(...)` 产生的挂起意图收集为 `WorkflowActivationCompletion(commands=[ScheduleActivityTask, ...])` 交还 Rust Core 比对历史或提交 Server。若重放期间生成的 Command 序列与历史事件序列不符，Rust Core 立刻拒绝并抛出 `NondeterminismError`。
  - **Python Import Sandbox 如何做零逃逸防呆**：在 `_restrictions.py` 中，SDK 维护了一份详尽的受限模块清单（`datetime`、`time`、`random`、`uuid`、`os`、`socket`、`urllib` 等）。`SandboxedWorkflowRunner` 为每个 Workflow 类隔离模块全局字典并挂载 `RestrictedProxy`——一旦开发者在 Workflow 体里误调 `datetime.now()` 或修改模块全局变量，代理对象在运行时立刻拦截并抛出 `RestrictedWorkflowAccessError`。所有合法时间与随机数必须通过 `workflow.now()`、`workflow.random()`、`workflow.uuid4()` 获取（其 PRNG 种子由首条 `WorkflowExecutionStarted` 事件持久化锁定，重放一字不差）。
  - **Activity 心跳（Heartbeat）与毫秒级故障转移**：在 `_activity.py` 中，长耗时 Activity（如调用 90 秒的推理模型或沙箱编译测试）可通过 `activity.heartbeat(progress_cursor)` 周期性向 Server 上报进度（SDK 在本地自动做节流合并避免打爆 RPC）。一旦 Worker 被 `SIGKILL` 强杀，Server 检测到 `HeartbeatTimeout` 超时，立即将 Activity 重投给集群另一健康 Worker，并把上一次落盘的 `activity.info().heartbeat_details` 传给新 Worker，甚至能实现 **Activity 内部断点续传**！重试策略由 `RetryPolicy(initial_interval, backoff_coefficient, maximum_attempts, non_retryable_error_types)` 声明式托管。
  - **长程代码演化与离线 CI 重放**：版本升级时调用 `if workflow.patched("add-human-review-v2"):` 在 Event History 写入 `MarkerRecorded` 事件；配合 `_replayer.py` 的 `Replayer`，团队可在 CI 中直接加载生产导出的历史 JSON 零成本离线回放验证，100% 提前拦截破坏性改动。

#### 2) `langchain-ai/langgraph`：Pregel 超步模型、双表/三表 Checkpointer 与 `interrupt()` 重入陷阱

- **核心模块路径**：
  - `libs/checkpoint/langgraph/checkpoint/base/__init__.py`：`BaseCheckpointSaver` 抽象接口，定义 `put()`、`put_writes()`、`get_tuple()`、`list()` 与 `SerializerProtocol` 四大核心原语。
  - `libs/checkpoint-sqlite/langgraph/checkpoint/sqlite/__init__.py`（`SqliteSaver`）与 `libs/checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py`（`PostgresSaver`）：生产级持久化后端。
  - `libs/langgraph/langgraph/pregel/loop.py` & `libs/langgraph/langgraph/types.py`：Pregel 超步主循环（`PregelLoop.tick()`）、`interrupt()` 与 `Command(resume=..., goto=..., update=...)`。
- **行级数据结构与三表不变量**：
  - **三级定位主键 `(thread_id, checkpoint_ns, checkpoint_id)`**：`thread_id` 标识一条业务会话；`checkpoint_ns`（Namespace）用分层路径隔离主图与嵌套子图（Subgraph）的状态，防止同名节点键碰撞；`checkpoint_id` 采用单调递增的 **UUIDv6**，保证按字符串字典序即可还原时间线，并记录 `parent_checkpoint_id` 构成可任意分叉的 **Time-Travel DAG 历史树**。
  - **`checkpoints` 表与 `checkpoint_writes`（SQLite 中称 `writes`）表的精妙分离**：在一个 Pregel Superstep 中，可能有 3 个并发节点 `A / B / C` 同时执行。若 `A` 和 `B` 成功写入通道值，而 `C` 抛异常崩溃，引擎绝不能把半成品直接推进成下一个完整快照，也不能丢弃 `A / B` 已经花钱算出来的成果。LangGraph 在 `PregelLoop` 中通过 `put_writes(config, writes, task_id)` 先把每个成功子任务的增量写入单独落盘到 **`checkpoint_writes`** 表（主键含 `thread_id, checkpoint_ns, checkpoint_id, task_id, idx`）；崩溃重试同一个 Superstep 时，引擎读取 `checkpoint_writes` 直接跳过已完成子任务 `A / B`，只重跑失败节点 `C`，待全步收敛后才通过 `put()` 原子提交新的 `checkpoints` 行。
  - **`PostgresSaver` 额外拆出 `checkpoint_blobs` 表抗写放大**：由于消息历史动辄膨胀到数百 KB，若每步把所有未变化的 Channel 值全量复制进 `checkpoints` 会引发严重写放大；Postgres 后端按 `(thread_id, checkpoint_ns, channel, version)` 内容版本化去重存储大对象，仅在 `checkpoints.channel_versions` 里保存轻量版本号指针。
- **`interrupt()` / `Command(resume=...)` 的行级机制与经典陷阱**：
  - 当节点代码执行到 `decision = interrupt({"action": "deploy"})` 时，LangGraph 底层并非挂起操作系统线程，而是**直接抛出特殊异常 `GraphInterrupt`**，由 `PregelLoop` 捕获后把中断载荷写入 `checkpoint_writes`（特殊通道 `__interrupt__`）并立刻结束执行释放内存。
  - 当人类数小时后提交 `graph.invoke(Command(resume={"approved": True}), config)` 时，LangGraph 会**从头重新执行触发中断的那个 Node 函数**！只是这一次执行到第 $i$ 个 `interrupt(...)` 时，引擎按调用序号（Resume Index）直接从 `resume` 列表弹出 `{"approved": True}` 作为返回值注入，不再抛异常。
  - **高危生产陷阱**：绝不能把不可幂等的外部写操作（如 `charge_card()`、发邮件）放在同一个 Node 内 `interrupt()` 调用的**前面**，否则审批唤醒重跑该 Node 时会再次执行一次扣款！正确做法是将审批 `interrupt()` 拆为独立节点，或置于该节点所有副作用之前。

#### 3) `restatedev/restate`：轻量级单二进制 Journaled Durable Execution 参照
- **核心设计取舍**：Temporal 架构宏大（Frontend / History / Matching / Worker 多组件 + 数据库），中小团队自建运维门槛较高。Restate 在 HTTP/RPC 网关层引入紧凑二进制 Append-Only Journal，开发者只需在普通 Python/TypeScript/Go 函数里写 `await ctx.run("call_llm", lambda: ...)` 与 `await ctx.awakeable()`，由单一 Rust 二进制引擎完成日志记录、幂等重放与无状态挂起。代价是复杂多语言调度生态、可视化工具链与超大规模集群背书目前仍略逊于 Temporal。

---

### 4.3 经典著作、系统架构文献与本地复现桥梁

1. **Martin Kleppmann — *Designing Data-Intensive Applications (DDIA)*（Ch. 7 Transactions, Ch. 9 Consistency & Consensus, Ch. 11 Stream Processing）**：
   - **核心理论基石**：系统阐明了 WAL 预写日志、快照隔离（Snapshot Isolation）、Write Skew、Event Sourcing 不可变事实账本与物化视图分离，以及第 9 章著名的 **Fencing Token** 模型（彻底剖析为何锁租约本身防不住 GC 停顿引发的僵尸写覆写）。
   - **本地复现桥梁**：直接在本节 §3 代码中将 `lease_epoch` 校验故意注释掉，模拟 Worker A 在 `acquire_lease` 后睡 1 秒、Worker B 抢占完成写入，再让 A 恢复提交，亲眼观测数据被旧值静默覆写；恢复 `StaleLeaseError` 校验即可见证 Fencing Token 毫秒级阻断。
2. **Temporal / Cadence Event-Sourced Durable Execution Architecture（Maxim Fateev & Samar Abbas）与 Saga 经典论文（Hector Garcia-Molina & Kenneth Salem, *Sagas*, ACM SIGMOD 1987）**：
   - **核心贡献**：1987 年的 *Sagas* 论文奠定了将跨长时、跨系统的分布式事务拆分为一系列局部 ACID 子事务 $T_1, T_2, \dots, T_n$ 及对应逆向语义补偿事务 $C_n, \dots, C_1$ 的理论基石；Cadence/Temporal 将其工程化为“代码即持久状态机（Durable Execution as Code）”，用 Event History + Deterministic Replay 彻底解放了手写状态表与重试定时器的心智地狱。
   - **本地复现桥梁**：运行本节 §3 `run_chaos_benchmark()` 阶段 E，将人工审批改为 `approved=False`，观测引擎自动沿 `events` 逆序触发 `step_2_write_charge` 的持久化补偿并落盘 `COMPENSATION_COMPLETED`。
3. **Pregel — *A System for Large-Scale Graph Processing*（Malewicz et al., Google, ACM SIGMOD 2010）**：
   - **核心贡献**：提出 Bulk Synchronous Parallel（BSP）超步（Superstep）计算模型——每个超步内并发执行多个活跃节点、互不直接改共享内存，仅通过消息/通道缓冲在超步屏障（Barrier）处原子汇总提交。这正是 LangGraph 用 `checkpoints` + `checkpoint_writes` 支持多分支并发增量持久化与故障局部恢复的直接理论源头。
   - **跨阶段衔接与本地复现桥梁**：
     - 上游状态机基础见 [`agent-loop-fsm`](/notes/01-agent-infra-basics/agent-loop-fsm/) 与 [`minimal-harness`](/notes/01-agent-infra-basics/minimal-harness/)，副作用出口权限与限流门禁见 [`tool-gateway`](/notes/01-agent-infra-basics/tool-gateway/)；
     - 向上直接支撑 [`multi-agent-orch`](/notes/02-agent-infra-advanced/multi-agent-orch/)（多分支并行 Fan-Out 失败时，靠子任务级持久化增量仅定点重跑失败分支，零重算健康分支）；
     - 向后衔接 [`trajectory-replay`](/notes/02-agent-infra-advanced/trajectory-replay/)（本节落盘的不可变 `events` 与 Checkpoint 树，正是离线 Mock 零成本重放与 Time-Travel 分叉实验的唯一事实数据源）与 [`otel-tracing`](/notes/02-agent-infra-advanced/otel-tracing/)（关联 `run_id` / `lease_epoch` 与分布式 Trace Span）。

---

### 4.4 融通溯源速查与跨节点知识网

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 经典系统书 | Martin Kleppmann, *Designing Data-Intensive Applications (DDIA)* | 事务隔离（Ch. 7）、线性化与 Fencing Token（Ch. 9）、Event Sourcing 追加日志与物化快照（Ch. 11/12） | [DDIA 官方网站](https://dataintensive.net/) |
| 经典论文 | Garcia-Molina & Salem, *Sagas* (SIGMOD 1987) · Malewicz et al., *Pregel* (SIGMOD 2010) | 长事务逆向语义补偿（Saga）与超步屏障并发提交（BSP Superstep）理论基石 | [ACM SIGMOD Sagas](https://dl.acm.org/doi/10.1145/38713.38742) · [ACM SIGMOD Pregel](https://dl.acm.org/doi/10.1145/1807167.1807184) |
| 标杆源码 | `temporalio/sdk-python` | Rust `sdk-core` Activation 重放模型、`_workflow_instance.py`、Python Import Sandbox、`Replayer`、Activity 心跳与 `workflow.patched()` | [`temporalio/worker/_workflow_instance.py`](https://github.com/temporalio/sdk-python/blob/main/temporalio/worker/_workflow_instance.py) · [`workflow_sandbox`](https://github.com/temporalio/sdk-python/tree/main/temporalio/worker/workflow_sandbox) |
| 标杆源码 | `langchain-ai/langgraph` | `BaseCheckpointSaver`、`SqliteSaver`/`PostgresSaver`（`checkpoints` + `checkpoint_writes` + `checkpoint_blobs`）、`(thread_id, checkpoint_ns, checkpoint_id)` 与 `interrupt()`/`Command(resume=...)` | [`libs/checkpoint-sqlite`](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-sqlite) · [`libs/checkpoint-postgres`](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-postgres) |
| 轻量参照 | `restatedev/restate` | 基于轻量二进制 Journaled State 与 `ctx.run()` 的 Serverless Durable Execution 取舍 | [`restatedev/restate`](https://github.com/restatedev/restate) |
| 跨节点衔接 | 上下游可靠编排闭环 | 单机状态机原语、工具权限网关、并发多 Agent 分支持久化、离线轨迹重放与分布式链路追踪 | [`agent-loop-fsm`](/notes/01-agent-infra-basics/agent-loop-fsm/) · [`minimal-harness`](/notes/01-agent-infra-basics/minimal-harness/) · [`tool-gateway`](/notes/01-agent-infra-basics/tool-gateway/) · [`multi-agent-orch`](/notes/02-agent-infra-advanced/multi-agent-orch/) · [`trajectory-replay`](/notes/02-agent-infra-advanced/trajectory-replay/) · [`otel-tracing`](/notes/02-agent-infra-advanced/otel-tracing/) |

---

## 5. 知识掌握清单
**L1 · 持久化事务与确定性第一性原理**
- [ ] 能用 $(1-p)^N$ 失败概率与外部副作用资损模型，量化解释为何长程 Agent 不能停留在内存态循环
- [ ] 能从第一性原理对比「覆盖式最新状态快照」与「Append-Only Event Sourcing + 定期 Checkpoint」在写放大、恢复复杂度 $O(T \bmod K)$ 与 Time-Travel 排障上的本质差异
- [ ] 彻底掌握 SQLite `WAL` 模式、`synchronous=FULL` vs `NORMAL`、`busy_timeout` 以及 `BEGIN IMMEDIATE` 避免默认 `DEFERRED` 读升写死锁的内核原理
- [ ] 理解 Temporal 将代码切分为确定性 Workflow 与非确定性 Activity 的底层原因，能准确识别并改写破坏确定性的代码模式（`datetime.now()`、`uuid4()`、无序 `set`、直连 LLM）

**L2 · 幂等防重、无状态挂起与补偿实战**
- [ ] 能清晰画出「远端外部写已成功但本地 `STEP_COMPLETED` 尚未提交前崩溃（Crash-After-Effect）」临界窗口，并按 Tier A/B/C 下游能力设计 `idempotency_key`、Read-Before-Write 对账或人工兜底策略
- [ ] 理解并能实现单调递增 `lease_epoch`（Fencing Token），防止 GC 停顿或队列超时后的僵尸 Worker 苏醒覆盖最新状态
- [ ] 能实现不占内存协程的无状态人工审批挂起（`RUN_SUSPENDED`）与外部回调异步唤醒（`APPROVAL_GRANTED`），以及人工拒绝后的逆序幂等 Saga 补偿
- [ ] 独立完成 `./labs/exercise.py` 全部 4 项单测转绿，并通过 `--mode bugs` 亲手复现内存崩溃双倍扣款与临界窗口幂等防重演练

**L3 · 标杆源码剖析、版本演化与生产排障**
- [ ] 讲清 LangGraph `checkpoints` + `checkpoint_writes` + `checkpoint_blobs` 三表分工，以及 `interrupt()` 重跑当前 Node 时前置副作用引发双执行的经典陷阱
- [ ] 掌握在途长程任务的代码热升级方案（`workflow.patched()` Marker、Worker Build-ID 队列隔离、Checkpoint `schema_version` 迁移）与 CI 离线历史重放回归门禁
- [ ] 面对线上 `NonDeterminismError`、SQLite `database is locked` / `-wal` 暴涨饥饿与双倍扣款对账告警，能快速执行定位 SQL/命令完成止血与根治

---

## 6. 红灯驱动动手 Kata 与进阶挑战
### 6.1 内置 Red→Green Kata 操作与设计契约（Tier 0 纯 Python stdlib）

> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node durable-execution` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

1. **先看红灯**：运行 `python scripts/run-labs.py --node durable-execution`，确认 4 项单元测试初始处于 `[TODO]` 红灯状态。
2. **逐项实现 `./labs/exercise.py` 的核心符号与边界契约**（严格对齐 `./labs/test_correctness.py` 断言）：
   - `make_idempotency_key(run_id: str, step_id: str) -> str`：对 `f"{run_id}:{step_id}"` UTF-8 编码求 `hashlib.sha256(...).hexdigest()[:24]`；必须严格满足同输入确定性一致、不同 `run_id` 唯一且长度精确等于 `24`。
   - `DurableRunEngine.get_completed(run_id, step_id) -> tuple[bool, Any]`：查询 `step_checkpoints` 表，**仅当 `status == 'COMPLETED'` 时**返回 `(True, json.loads(result_json))`；若不存在、或处于 `STARTED` / `SUSPENDED` 状态，必须返回 `(False, None)`（绝不能把失败或悬挂的 `STARTED` 当成已完成缓存返回！）。
   - `DurableRunEngine.run_step(run_id, step_id, activity_fn) -> Any`：
     1. 先调 `get_completed`：若已 `COMPLETED`，立刻返回缓存值且**零次调用 `activity_fn`**；
     2. 否则先用 `INSERT OR REPLACE INTO step_checkpoints` 写入 `status='STARTED'` 与 `make_idempotency_key(run_id, step_id)` 并立即 `self.conn.commit()` 落盘；
     3. 再执行 `result = activity_fn()`——若 `activity_fn()` 抛出异常（如瞬时 503），**严禁写入 `COMPLETED`**，保持未完成态以便下次重试干净执行；
     4. 仅当 `activity_fn()` 成功返回后，更新为 `status='COMPLETED'` 与 `json.dumps(result)` 并 `commit()`，最后返回 `result`。
   - `DurableRunEngine.wait_approval(run_id, step_id, reason) -> dict[str, Any]`：先查 `approvals` 表；若已有记录，直接返回 `{"approved": bool(approved), "reviewer": reviewer}`；否则在 `step_checkpoints` 中持久化 `status='SUSPENDED'` 并 `commit()`，随后抛出 `SuspendedRunError(run_id, step_id, reason)` 释放执行栈。
   - `DurableRunEngine.grant_approval(run_id, step_id, *, approved: bool, reviewer: str = "human") -> None`：使用 `INSERT OR REPLACE INTO approvals` 写入 `int(approved)` 与 `reviewer` 并立即 `commit()`。
3. **转绿验收与故障注入演练**：
   - 运行 `python scripts/run-labs.py --node durable-execution` 直到 **4/4 PASS（GREEN）**；
   - 运行 `python scripts/run-labs.py --node durable-execution --mode bugs`，亲眼对比 **Drill 1（内存重启导致双倍扣款 vs WAL 零重放）** 与 **Drill 2（Crash-After-Effect 临界窗口靠同一确定性 `idempotency_key` 实现外部账本零双扣）**！

### 6.2 扩展工程 Lab：真进程 `os._exit(1)` 强杀续跑与 Saga 补偿演练

- **Lab 1（为 `mini_harness` 接入 SQLite WAL 持久化与真实子进程强杀验证）**：
  1. 在 `./labs/durable_harness.py` 中基于 `runs` / `events` / `checkpoints` 三张表改造阶段 1 的 `mini_harness`，把每次 LLM 调用和工具调用包装为带全局计数器 `call_counter` 的持久化步骤，每完成 2 步自动写一次 Checkpoint。
  2. 编写主控测试脚本 `./labs/test_crash_recovery.py`：用 `subprocess.run` 启动独立子进程执行 5 步任务，通过环境变量 `INJECT_CRASH_STEP=3` 在第 3 步提交 `STEP_COMPLETED` 后立刻调用 **`os._exit(1)`**（切勿用 `sys.exit(1)`，后者会执行 `finally` 和流刷新，无法模拟真实断电/OOM 强杀！）强杀子进程；随后再次启动新子进程传入同一个 `run_id`。
  3. **验收指标**：第二次运行日志中，步骤 1~3 的真实 LLM/工具调用次数严格为 `0`（全部命中 `REPLAY HIT`），步骤 4~5 正常完成，且最终产物与无崩溃单次运行逐字节一致。
- **Lab 2（临界窗口防重 + 跨进程 HITL 挂起唤醒）**：
  1. 构造带 `idempotency_key UNIQUE` 约束的本地 `external_ledger` 表模拟外部支付服务，在工具写成功之后、本地写 `STEP_COMPLETED` 之前注入 `os._exit(1)`，重启验证 `external_ledger` 最终严格只有 **1 条**记录。
  2. 在第 4 步插入高危审批节点：第一次运行子进程退出（确认 PID 已销毁、内存归零）；独立 CLI 脚本写入 `APPROVAL_GRANTED`（或拒绝触发逆序 Saga 补偿），再次拉起子进程验证无缝续跑或完整回滚。

### 6.3 生产级进阶改造挑战（Stretch Challenges）
1. **挑战 1（Fencing Token 脑裂拦截压测）**：为 `./labs/exercise.py` 的 `DurableRunEngine` 新增 `lease_epoch` 字段与 `acquire_lease(run_id)`，启动两个并发线程模拟“僵尸 Worker A 睡 0.2s 后试图写入、接管 Worker B 已拿到 `epoch+1` 完成写入”，断言 A 必须抛出 `StaleLeaseError` 且零污染数据库。
2. **挑战 2（断点可恢复的逆序 Saga 补偿引擎）**：实现 `register_compensation` + 持久化 `compensate()`，并在补偿第 2 步中途再次注入 `os._exit(1)` 崩溃，验证重启后能跳过已补偿成功的步骤、自动把剩余补偿动作彻底跑完！
3. **挑战 3（Workflow 版本补丁与 CI 离线重放门禁）**：实现类似 Temporal `patched(change_id)` 的 `MarkerRecorded` 机制，录制 v1 版本的事件日志 JSON 后将流程升级为 v2（在中间插入新步骤），编写离线 `ReplayVerifier` 验证老日志不崩、新任务走新路径！

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **【第一性原理】为什么说“只把最新 `messages` 列表覆盖写入数据库”无法满足生产级 Agent 的排障、防重与回放需求？**

<details>
<summary>参考思路与关键要点</summary>

- **丢失因果与重试历史**：覆盖写只能看到最终崩溃时的死后残骸，看不出某一步是否发生过 3 次超时重试、是否触发过上下文压缩或工具参数修正。
- **无法堵住 Crash-After-Effect 临界窗口**：覆盖写缺少“调用前先落盘 `STEP_STARTED(idempotency_key)`”的预写语义，进程在调完外部 API 后崩溃，重启时根本不知道该步是否曾处于 In-Doubt 状态，极易触发重复副作用。
- **写放大与 Time-Travel 缺失**：随着多轮对话膨胀，每步全量覆盖写大 JSON 会引发 $O(T^2)$ 级磁盘写放大；而 Append-Only Event Sourcing + 周期性 Checkpoint（及类似 `checkpoint_blobs` 的内容去重）不仅将每步写入压成小增量，还天然支持从任意 `step_k` 零成本 Time-Travel 分叉调试与审计合规。

</details>

2. **【临界窗口防重】如果某个步骤在本地记录了 `STEP_STARTED`，向外部发送邮件或扣款成功，但在写 `STEP_COMPLETED` 前 1ms 进程被 `SIGKILL`，重启后怎么避免发送重复邮件或双倍扣款？**

<details>
<summary>参考思路与关键要点</summary>

- **Tier A 首选方案（下游支持幂等）**：在写 `STEP_STARTED` 时即先持久化确定性生成的 `idempotency_key = sha256(run_id:step_id:canonical_args_hash)[:24]`，调用外部接口时随请求头或业务字段携带该键；重启重放时使用**完全相同的键**重试，由支付/工单服务端通过唯一索引去重并直接返回首次成功凭证。
- **Tier B 次选方案（下游无幂等键但可查询）**：在真正执行写动作前先查一次外部系统（Read-Before-Write 对账探测），核对是否已存在带相同 `run_id:step_id` 标记的记录；命中则直接回填结果，未命中再执行写入。
- **Tier C 兜底方案（纯非幂等且不可查高危写操作，如老旧 SMTP）**：引擎检测到上次崩溃遗留了未闭合的 `STEP_STARTED`（In-Doubt 状态）时，**严禁自动盲目重试**，必须立即转入 `SUSPENDED` 挂起态并触发告警交人工核对或走补偿链路（At-Most-Once 策略）。

</details>

3. **【确定性重放原理】为什么 Temporal 等持久化引擎严禁在 Workflow 编排代码中直接调用 `datetime.now()`、`uuid.uuid4()` 或直接发起 LLM/HTTP 请求？连 `temperature=0` 的 LLM 调用也不行吗？**

<details>
<summary>参考思路与关键要点</summary>

- **重放驱动模型依赖全局确定性**：引擎通过重新从头执行 Workflow 代码并逐条比对历史 Event History 来恢复全部局部变量和调用栈；如果重放时 `datetime.now()` 或 `random` 改变了 `if/else` 分支走向，代码请求执行的下一个 Activity 将与历史日志中记录的事件序号及类型不匹配，立刻触发 `NonDeterminismError` 导致恢复死循环。
- **为何 `temperature=0` 的 LLM 仍属非确定性 Activity**：现代推理框架的动态 Continuous Batching 会让同一次请求落入不同 Batch Size，GPU GEMM 矩阵乘累加顺序变化引发 IEEE-754 浮点非结合性微小误差，叠加 MoE 路由阈值翻转，哪怕 `temperature=0` 也无法保证跨时间 100% 逐 Token 一致；且重放时绝不应重烧昂贵 Token。
- **标准解**：一切时间与随机数使用 `workflow.now()` / `workflow.uuid4()`（首次落盘固定），一切 LLM 与外部 IO 下沉为 Activity 封装并由日志 Memoize 返回。

</details>

4. **【现场定量速算】一个 30 步长程 Coding Agent，平均每步执行耗时 `18s`、单步成本 `$0.18`（全流程无故障总成本 `$5.40`、总耗时 `540s`），线上高峰期单步遭遇进程被抢占或 504 中断的独立概率为 $p = 2\%$。① 计算无持久化时“一次零中断跑完”的概率，以及不断从头重跑直至成功的**期望重跑次数与期望总费用<strong>（近似下界）；② 若接入 SQLite WAL 断点续跑（每 `5` 步写 1 次 Checkpoint，单步恢复仅重算当前中断步，重放单条事件耗时 `0.2ms`），计算同等故障率下的</strong>期望总费用**与**最坏单次恢复重放延迟<strong>！</strong>

<details>
<summary>参考思路与定量推导</summary>

- **① 无持久化（整趟重跑）**：
  - 单次零中断成功概率：

    $$
    P_{\text{ok}} = (1 - 0.02)^{30} = 0.98^{30} \approx \mathbf{54.55\%}
    $$

    （即 **45.45%** 的任务中途必然崩溃！）
  - 几何分布下，直至成功所需的期望尝试次数为 $E[\text{tries}] = 1 / P_{\text{ok}} \approx \mathbf{1.833\text{ 次}}$（平均失败 `0.833` 次 + 成功 `1` 次）。
  - 每次失败平均发生在中段约第 `14.5` 步（消耗约 `14.5 × $0.18 ≈ $2.61`），因此期望总费用约为：

    $$
    \mathrm{USD}\,5.40 + 0.833 \times \mathrm{USD}\,2.61 \approx \mathbf{\mathrm{USD}\,7.57}\text{（额外浪费 }\mathbf{+40.2\%}\text{ 算力，且若含写操作必致重复副作用！）}
    $$

- **② 接入 SQLite WAL 断点续跑（每 5 步 Checkpoint）**：
  - 每一步独立重跑的期望尝试次数仅为 $1 / (1 - 0.02) \approx 1.0204$ 次，30 步总期望费用仅为：

    $$
    30 \times 1.0204 \times \mathrm{USD}\,0.18 \approx \mathbf{\mathrm{USD}\,5.51}\text{（额外损耗压低至仅 }\mathbf{+2.0\%}\text{，且前序步骤零重复副作用！）}
    $$

  - **最坏恢复重放延迟**：每 5 步存一次 Checkpoint，最多只需加载 1 次快照（`~1 ms`）+ 重放尾部 `4` 条增量事件（`4 × 0.2 ms = 0.8 ms`），总恢复延迟 **`< 2 ms`**（对比无持久化的分钟级重算快数万倍！）。

</details>

5. **【SQLite WAL 与事务排障】线上 16 个并发 Agent 协程写入同一本地 SQLite 数据库时，频繁抛出 `sqlite3.OperationalError: database is locked`（即使已经设置了 `PRAGMA busy_timeout=5000;`），并且观察到主库仅 60 MB 但 `agent.db-wal` 文件一路飙升到 4.2 GB 无法缩小。请精准诊断这两项症状各自的底层内核根因，并给出完整的生产修复代码与治理方案。**

<details>
<summary>参考思路与诊断要点</summary>

- **症状一根因（设了 `busy_timeout` 依然 0ms 报错）**：Python `sqlite3` 默认事务模式是 **`BEGIN DEFERRED`**。并发协程先执行 `SELECT` 各自拿到 `SHARED` 读锁，随后再执行 `INSERT/UPDATE` 尝试升级为写锁；SQLite 为避免经典读写升级死锁，会**直接跳过 `busy_timeout` 等待并在 0ms 内立刻抛出 `database is locked`**。
  - **修复**：建连时指定 `isolation_level=None`，所有写事务一律显式以 **`BEGIN IMMEDIATE`** 起手（直接在第一步拿 `RESERVED` 写锁，冲突时严格按 `busy_timeout` 排队等待），并在高写并发下引入单写协程队列或迁移至 PostgreSQL。
- **症状二根因（`-wal` 暴涨至 4.2 GB 无法回收）**：**WAL Checkpoint Starvation（检查点饥饿）**。WAL 模式下自动 Checkpoint 只能回写并截断“早于所有当前活跃读事务 `end-mark`”的旧帧。一旦某个报表/监控/泄漏游标长期持有未关闭的只读事务，Checkpoint 指针被永久钉死，新写入只能不断追加在 `-wal` 尾部。
  - **修复**：排查并关闭所有长生命周期只读连接（使用 `with` 上下文短平快读完即提交/释放），配置 `PRAGMA wal_autocheckpoint=1000;` 与定时监控 `wal_size_mb`，在低峰期或维护窗口执行 `PRAGMA wal_checkpoint(TRUNCATE);`。

</details>

6. **【源码与版本演化诊断】① 当一个长程 Agent 任务挂起等待人工审批 2 天期间，研发团队发版修改了第 3 步之后的流程，唤醒旧任务时会出什么问题？如何防范？② 某开发者在 LangGraph 单个 Node 中写了如下伪代码：`def approve_node(state): charge_card(state["order"]); decision = interrupt("OK?"); return {"ok": decision}`，请指出该代码隐藏的灾难性生产 Bug 及正确改法！**

<details>
<summary>参考思路与源码要点</summary>

- **① 长程审批跨版本发版问题与防线**：
  - **故障**：新代码重放旧任务前 3 步的历史日志时，若改变了前序步骤 ID、删减或重排了节点顺序，会立刻引发 Replay Mismatch（Temporal 中触发 `NonDeterminismError`）或 State Schema 反序列化崩溃。
  - **三大防线**：(1) 逻辑条件补丁（`workflow.patched("v2")` 写 `MarkerRecorded` 隔离新旧路径）；(2) Worker Build-ID 版本队列路由（旧任务留在旧镜像跑完）；(3) Checkpoint 显式 `schema_version` + 向前兼容 Upcaster 迁移函数，配合 CI 线上真实 History 重放门禁。
- **② LangGraph `interrupt()` 灾难性双扣 Bug**：
  - **根因**：LangGraph 的 `interrupt()` 底层靠抛出 `GraphInterrupt` 退出进程；当人类通过 `Command(resume=...)` 唤醒时，**引擎会从该 Node 函数的第一行重新执行整个 Node**，仅在再次执行到 `interrupt()` 时注入人工返回值！
  - **后果**：`charge_card(state["order"])` 写在 `interrupt()` 之前，第一次走到审批前扣了一次款，人类点击同意唤醒重跑该 Node 时**必然再次调用 `charge_card()` 造成双倍扣款**！
  - **标准修复**：将副作用与审批彻底拆分到两个独立节点（`node_charge -> node_wait_approval`），或确保任何位于 `interrupt()` 之前的代码 100% 纯只读无副作用（若必须在同节点内则受外部强幂等键保护）。

</details>

7. **【大厂 Staff 级连环追问链】主问：你受命为一家金融科技公司设计日均 10 万次长程运维与财务 Agent 任务的企业级 Durable Execution 底座（单任务含 20–80 步工具调用、跨天人工审批、涉及银行划账/生产变更等不可逆副作用、要求单节点宕机 5 秒内自动无感接管）。请给出完整的分层架构设计方案。**

<details>
<summary>完整 Staff 级主答 + 3 轮递进深挖追问</summary>

- **主问五层高可用持久化执行架构**：
  1. **宏观编排持久层（Event-Sourced Workflow Cluster）**：日均 10 万次 + 跨天审批 + 5 秒内异机自动故障转移，果断采用 **Temporal 集群**（或分片 PostgreSQL + 任务队列 + Fencing Token 租约调度）托管宏观 Run 生命周期，利用 Activity Heartbeat（如 3s 心跳、5s 超时）实现单 Pod OOM/宕机后的秒级跨机接管，挂起审批 0 常驻内存。
  2. **确定性与副作用分层（Workflow / Activity / Blob 分离）**：编排层 100% 确定性（开启 Sandbox 拦截），所有 LLM 推理与工具调用均下沉为独立 Activity；为避免几十 KB 对话历史撑爆 Event History（Temporal 单历史建议 `< 50 MB`），引入 **Claim-Check 模式**——大上下文与工具原文写入对象存储/Redis Blob，事件日志中仅存轻量的 `blob_uri` 与摘要哈希！
  3. **端到端防重与安全网关层（Idempotency + Fencing + Saga）**：所有写操作由引擎自动派生并预写 `idempotency_key = sha256(run_id:step_id:args_hash)` 强制透传至统一 Tool Gateway 与下游支付/变更接口；每步正向写操作在元数据里绑定幂等逆向补偿 Activity，遇终态失败或审批驳回自动触发持久化 Saga 回滚。
  4. **HITL 无状态审批与权限层**：审批门禁写入挂起事件并生成带过期时间与 RBAC 校验的 `resume_token`，接入企微/Slack/内部审批流回调发送 Signal 唤醒，全程不占 Worker 内存。
  5. **可观测与演进治理层**：全链路绑定 `run_id / step_id / lease_epoch / trace_id` 上报 OpenTelemetry；发版 CI 集成线上真实 History JSON 抽样重放门禁（`Replayer`）+ Crash-After-Effect 混沌注入门禁。

- **追问 1：银行老核心系统或某些第三方 SaaS 网关压根不支持 `Idempotency-Key`，也不允许修改对方接口。遇到 Crash-After-Effect 临界窗口你怎么保证绝对不双倍打款？**
  - **要点**：严格实施 **Tier B/C 分级隔离 + Outbox 对账状态机**：
    1. **优先 Read-Before-Write 对账探测**：在转账附言/业务参考号（`memo` / `client_ref`）里嵌入确定性生成的短标识 `run_id:step_id`；重试处于 In-Doubt 的步骤前，先调用银行的只读流水查询接口核对过去 24 小时是否存在匹配 `client_ref` 的成交记录——查到直接回填成功，未查到且超过银行处理窗口才重试；
    2. **彻底不可查接口强制 At-Most-Once + 人工核账挂起**：在工具元数据显式标注 `idempotent=False, reconcilable=False`。一旦本地 `STEP_STARTED` 无匹配 `STEP_COMPLETED`，引擎**物理禁止自动重试**，立即转入 `IN_DOUBT_SUSPENDED` 并向财务对账台推送告警单，由人工核验银行回单后显式注入 `confirm_succeeded` 或 `confirm_failed_retry` 信号！

- **追问 2：线上此刻正有 30,000 个老版本财务 Agent 在等待主管审批（可能 3 天后才点通过），但业务方今天必须紧急上线一个新版本流程（在审批前加了一道合规检查）。如何做到零停机平滑发布，且如何用工程门禁保证研发同学不会手滑弄坏旧任务？**
  - **要点**：双保险机制——
    1. **运行期隔离**：轻改动用 `if workflow.patched("compliance-check-v2"):` 让旧 History 跳过新分支、新 Run 走新分支；大重构启用 **Worker Versioning（Build ID）**，保留少量 `v1` 副本专门消费旧队列的 30,000 条存量唤醒任务，新流量全部路由至 `v2`，待 `v1` 活跃存量归零后自动下线；
    2. **防呆 CI 门禁**：把生产环境各业务线处于 `RUNNING/SUSPENDED` 状态的真实 Event History 每日脱敏归档到 Golden Replay Corpus，任何修改 Workflow 代码的 PR 必须在 CI 中用新代码对这批真实历史执行全量 `Replayer` 回放测试，只要触发 1 例 `NondeterminismError` 即硬性阻断合并！

- **追问 3：当这个底座往上承载“多 Agent 并行扇出 10 个子研究员（Fan-Out）”时，其中第 7 个子分支在第 90 秒崩溃、而其余 9 个分支已经花掉 `$3.20` 跑完了，如何避免整批 10 个分支一起重算，同时挡住僵尸 Worker 覆写？**
  - **要点**：将 **Branch-Level Child Durable Execution** 与 **Fencing Token** 结合（类似 LangGraph `checkpoint_writes` 或 Temporal Parallel Child Activities）：
    1. 每个并发分支分配独立确定性子键 `(run_id, f"fanout:{branch_id}")`，完成后立即独立提交子分支的 `STEP_COMPLETED`（结果大载荷走 Blob Claim-Check）；
    2. 父级 Fan-In 汇聚点汇总时，仅对缺失或失败的 `branch_7` 发起定向重试（前 9 个分支 100% 命中 Memoized Replay，零重算、零额外扣费！）；
    3. 所有分支写入均校验当前父 Run 或子任务的单调递增 `lease_epoch`，即使先前卡死的 `branch_7` 旧容器在 2 分钟后突然苏醒回传旧结果，也会因 `epoch` 过期被状态库原子拒写，保证聚合视图严格一致。

</details>
