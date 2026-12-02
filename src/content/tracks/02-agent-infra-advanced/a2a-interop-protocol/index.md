---
id: a2a-interop-protocol
title: A2A 跨智能体互操作
titleEn: A2A Interop Protocol
stage: 可靠编排层
stageEn: Reliable Orchestration
stageOrder: 1
order: 3
prereqs: [multi-agent-orch]
crossPrereqs: [mcp-protocol]
status: todo
deliverable: 手写兼容 A2A 协议的 Agent Card 发现、异步 Task 状态机与 Artifact 交换服务器
---

# A2A 跨智能体互操作

> **章节定位**：`mcp-protocol` 统一了 **Agent ↔ Tool/Data** 的纵向插座，而 `multi-agent-orch` 解决了同一代码库内的多智能体协作。但当你的“旅行规划 Agent”（Python / LangGraph）需要委托合作方的“机票预订 Agent”（Java / ADK）和“签证审核 Agent”（Go / 自研框架）共同完成一项长达数小时、甚至中途需要补交护照扫描件的任务时，进程内 Handoff 与同步 MCP Tool 瞬间捉襟见肘。本节系统拆解 **A2A（Agent2Agent）开放互操作协议**——从 **`/.well-known/agent-card.json` 能力发现**、**异步 `Task` 有限状态机**、**`input-required` 多轮澄清** 到 **多模态 `Artifact` 增量交付与不透明执行边界（Opaque Boundary）**。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

很多人第一次听到 A2A，都会问：“既然已经有了 MCP，为什么还要发明一个 A2A？”用建筑工地里的两个场景一秒分清：

- **MCP = 工人手里的标准电钻插座（Agent ↔ Tool）**：你把电钻、数据库查询器、日历 API 插在自己身上，它们都是**无自主决策的确定性工具**——你按一下开关（发 JSON 参数），它立刻返回结果。
- **A2A = 跨公司外包项目合同（Agent ↔ Agent）**：
  - **名片册（Agent Card）**：每家外包公司门口都贴着一张标准电子名片（`/.well-known/agent-card.json`），写明“我接哪些活（`skills`）、支不支持直播进度（`streaming`）、要什么鉴权”。
  - **工单状态机（Task FSM）**：你给乙方下单拿回一张工单号（`taskId`），状态从 `submitted` → `working`；干到一半乙方发现缺材料，把工单挂成 **`input-required`** 问你补件；你拿着**同一个工单号**补发资料，乙方继续干完把成品报告（**`Artifact`**）交给你并标记 `completed`。
  - **不透明边界（Opaque Agent）**：乙方绝不会把自家内部 Prompt、私密知识库和子工具列表交给你看——你们只通过标准工单和成品交付物对话！

运行下面 16 行纯 Python 玩具，亲眼走一遍 A2A 工单从“缺材料挂起”到“补件交付 Artifact”的完整状态流转：

```python
VALID_NEXT = {
    "submitted": {"working", "canceled"},
    "working": {"input-required", "completed", "failed", "canceled"},
    "input-required": {"working", "canceled"},
}

task = {"id": "t-42", "state": "submitted", "artifacts": []}

def move(new_state: str, note: str = "") -> None:
    if new_state not in VALID_NEXT.get(task["state"], set()):
        raise ValueError(f"非法状态跳转: {task['state']} -> {new_state}")
    task["state"] = new_state
    print(f"[{task['id']}] -> {new_state:<14} | {note}")

move("working", "开始检索航班")
move("input-required", "请补充出发日期与舱位预算")
move("working", "收到补件，继续锁座")
task["artifacts"].append({"kind": "data", "data": {"flight": "CA981", "price_usd": 820}})
move("completed", f"交付 {len(task['artifacts'])} 份 Artifact")
```

**进入本节前记住这 3 个词**：
1. **Agent Card（能力名片）**：托管在 `/.well-known/agent-card.json` 的机器可读元数据，实现跨框架、跨组织的动态发现与能力协商。
2. **异步 Task 状态机（Task FSM）**：用 `submitted / working / input-required / completed / canceled` 严格刻画长时、可追问、可取消的跨智能体协作生命周期。
3. **不透明边界与 Artifact（Opaque Boundary & Artifacts）**：远端 Agent 隐藏内部思维链、Prompt 与工具细节，仅以标准多模态 `Part`（文本/文件/结构化数据）交付最终产出。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

把多智能体协作从“单机单仓库”推向“跨团队、跨语言、跨企业边界”时，现有方案会连续撞上四堵墙：

1. **框架绑定孤岛**：A 团队用 `openai-agents-python`、B 团队用 `google/adk-python`、C 团队用 LangGraph 或 Go 微服务——进程内 Handoff 共享内存对象的方式根本无法跨进程、跨语言、跨组织边界传递。
2. **把远端 Agent 硬塞进同步 MCP Tool 的超时与状态坍塌**：MCP 天生面向毫秒~数秒级的工具调用；而一个远端 Deep Research 或审批 Agent 可能耗时 10 分钟、中途需要人类确认或补充参数。若硬包装成同步 MCP Tool，HTTP 连接必超时，且完全没有标准协议表达“暂停等待补充输入（`input-required`）”与“安全取消（`tasks/cancel`）”。
3. **信任域与商业机密泄漏**：跨组织协作时，乙方 Agent 不可能把自己的 System Prompt、内部私有工具或全量 Scratchpad Memory 暴露给甲方编排器；协议必须在“黑盒不透明执行”与“结构化进度/成品可观测”之间建立清晰契约。
4. **多模态大产物与断线续传缺失**：协作交付的常常不是一段纯文本，而是 PDF 合同、CSV 报表、流式分块生成的代码包或 JSON 结构化账单——需要统一的 `Part` 协议与增量 `Artifact` 拼装机制。

```mermaid
flowchart LR
    subgraph ClientDomain ["甲方信任域 (Client / Orchestrator Agent)"]
        CA["编排 Agent (如 LangGraph / OpenAI Agents)"]
        M1["自有 MCP Tools (日历 / 本地数据库)"]
        CA <-->|"MCP (Agent ↔ Tool)"| M1
    end

    subgraph RemoteDomain ["乙方信任域 (Remote Opaque Agent)"]
        CARD["GET /.well-known/agent-card.json (发现技能/鉴权/流式)"]
        RPC["A2A JSON-RPC 2.0 / SSE Gateway"]
        FSM["Task Store & FSM (submitted -> working <-> input-required -> completed)"]
        RA["内部私有推理 / 隐藏子工具 (不透明黑盒)"]
        M2["乙方私有 MCP Tools"]
        RPC --> FSM --> RA
        RA <-->|"MCP"| M2
    end

    CA -->|"1. 能力发现"| CARD
    CA <-->|"2. A2A: message/send, message/stream, tasks/get, tasks/cancel"| RPC
    FSM -.->|"3. 交付多模态 Artifacts (Text/File/DataPart)"| CA
```

## 2. 核心原理深挖

### 2.1 A2A vs MCP：正交互补而非竞争替代

面试与架构评审中最高频的问题就是“A2A 和 MCP 什么关系？”——一句话定调：**MCP 是纵向的“智能体连工具”，A2A 是横向的“智能体连智能体”**，二者在生产拓扑中天然正交共存：

| 维度 | MCP（Model Context Protocol） | A2A（Agent2Agent Protocol） |
| :--- | :--- | :--- |
| **连接双方** | **Agent ↔ 工具 / 数据源 / 提示模板** | **Client Agent ↔ Remote Agent（跨组织/跨框架）** |
| **执行语义** | 通常是短时、确定性、无状态或轻会话的函数调用 | 支持秒级到天级的**长时异步自主规划**，允许中途反问澄清 |
| **透明度模型** | Client 看到完整 Tool 名称与参数 Schema | **Opaque（不透明）**：仅暴露高层 `Skill` 与结果 `Artifact`，隐藏内部实现 |
| **发现机制** | `tools/list` / `resources/list` 枚举细粒度函数 | `GET /.well-known/agent-card.json` 发现高层技能、模式与鉴权方案 |
| **核心状态机** | 请求 → 响应（或单向通知） | 完备 **`Task` 状态机**（`submitted / working / input-required / auth-required / completed / failed / canceled / rejected`） |
| **典型协同** | 远端财务 Agent 内部用 **MCP** 查 ERP 数据库 | 你的总控 Agent 通过 **A2A** 把“出季度财报”委派给远端财务 Agent |

### 2.2 Agent Card 能力发现与安全协商契约

A2A 借鉴互联网成熟的 RFC 8615 `.well-known` 机制，要求每个兼容服务端在固定路径暴露 JSON 格式的 **Agent Card**（如 `https://finance-agent.example.com/.well-known/agent-card.json`）：

- **基础路由与版本**：`name`、`description`、`url`（JSON-RPC 入口）、`version`、`protocolVersion`。
- **传输与能力开关（`capabilities`）**：声明是否支持 `streaming`（SSE 流式更新）、`pushNotifications`（异步 Webhook 回调）与 `stateTransitionHistory`（保留完整状态转换轨迹）。
- **技能目录与模态协商（`skills` & `defaultInputModes` / `defaultOutputModes`）**：每个 `Skill` 包含唯一 `id`、`name`、`tags`（如 `["finance", "invoice-audit"]`）、示例 `examples` 以及支持的 MIME 类型（`text/plain`、`application/json`、`application/pdf`）。Client Agent 编排器可基于标签、流式需求与模态自动完成动态路由发现。
- **鉴权与扩展卡（`securitySchemes` + `agent/authenticatedExtendedCard`）**：公开 `.well-known` 卡片只暴露脱敏基础信息与 OAuth2/APIKey/mTLS 方案；客户端完成鉴权后可调用 `agent/authenticatedExtendedCard` 拉取面向当前租户的私有高阶技能清单。

### 2.3 异步 `Task` 有限状态机与不可变终态不变量

A2A 最核心的可靠性设计在于将一切跨智能体交互统一收口为带唯一 `taskId` 与会话标识 `contextId` 的 **`Task` 对象**，并强制执行严格的状态转移图：

| 当前状态 | 合法下一状态 | 语义说明与工程约束 |
| :--- | :--- | :--- |
| **`submitted`** | `working`, `canceled`, `rejected`, `failed` | 请求已落盘受理但尚未开始计算；非法请求直接转 `rejected` |
| **`working`** | `input-required`, `auth-required`, `completed`, `failed`, `canceled` | 远端 Agent 正在执行推理、调用私有 MCP 或等待外部子任务 |
| **`input-required`** | `working`, `canceled`, `failed` | 暂停挂起，等待客户端携带**同一 `taskId`** 补发缺失信息后恢复 `working` |
| **`auth-required`** | `working`, `canceled`, `failed` | 需要用户完成二次 OAuth/权限授予后继续 |
| **`completed` / `failed` / `canceled` / `rejected`** | **无（严格终态 Terminal State）** | **硬不变量**：进入终态后禁止任何二次状态跃迁或重复取消；防止并发重试产生状态“僵尸复活”！ |

### 2.4 三种传输模式与增量 `Artifact` 拼装

为了同时覆盖低延迟对话、实时流式生成与超长离线任务，A2A 基于 HTTP + JSON-RPC 2.0 定义了三种传输模式：

1. **请求/轮询模式**：客户端发 `message/send`，短任务直接返回 `completed` 的 `Task`；长任务立即返回 `submitted`/`working`，客户端按需调用 `tasks/get` 轮询或 `tasks/cancel` 取消。
2. **SSE 实时流式模式（`message/stream` & `tasks/resubscribe`）**：服务端通过 Server-Sent Events 持续推送 `TaskStatusUpdateEvent`（状态/进度变更）与 `TaskArtifactUpdateEvent`（带 `artifactId`、`append=True`、`lastChunk=True` 的增量产物分块）；客户端断网重连后可用 `tasks/resubscribe` 无缝续接，无需重跑任务。
3. **Webhook 异步回调（`tasks/pushNotificationConfig/set`）**：针对耗时数小时的跨企业工作流，客户端注册带验签令牌的回调 URL，服务端在进入 `input-required` 或终态时主动异步回调通知，彻底释放长连接句柄。

所有消息与产物均采用统一的 **多模态 `Part` 联合类型**：
- `TextPart`：`{"kind": "text", "text": "..."}`
- `DataPart`：`{"kind": "data", "data": {...}}`（结构化 JSON 表单/指标）
- `FilePart`：`{"kind": "file", "file": {"uri": "...", "mimeType": "application/pdf"}}`（引用 URI 或 Base64 字节）

## 3. 工程实战与最小可运行代码

下面这段纯 Python stdlib 脚本手写了一个最小可用的 A2A JSON-RPC 2.0 服务器：包含 Agent Card 校验、异步 Task 状态机、`input-required` 二次补全闭环、多模态 `Artifact` 分块追加以及终态防篡改拦截。

```python
"""最小 A2A 协议服务器：Agent Card + Task FSM + input-required 多轮续跑。"""
from __future__ import annotations

from typing import Any

TRANSITIONS = {
    "submitted": {"working", "canceled", "rejected", "failed"},
    "working": {"input-required", "auth-required", "completed", "failed", "canceled"},
    "input-required": {"working", "canceled", "failed"},
    "auth-required": {"working", "canceled", "failed"},
}


class MiniA2AServer:
    def __init__(self, card: dict[str, Any]) -> None:
        self.card = card
        self.tasks: dict[str, dict[str, Any]] = {}

    def _move(self, task: dict[str, Any], target: str, msg: str | None = None) -> None:
        cur = task["status"]["state"]
        if target not in TRANSITIONS.get(cur, set()):
            raise ValueError(f"illegal transition: {cur} -> {target}")
        task["status"] = {"state": target, "message": msg}

    def rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id, method, params = req.get("id"), req.get("method"), req.get("params", {})
        if method == "message/send":
            tid = params["taskId"]
            text = params["message"]["parts"][0]["text"]
            if tid not in self.tasks:
                self.tasks[tid] = {
                    "id": tid,
                    "contextId": params["contextId"],
                    "status": {"state": "submitted", "message": None},
                    "history": [params["message"]],
                    "artifacts": [],
                }
            else:
                if self.tasks[tid]["status"]["state"] != "input-required":
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": "task not awaiting input"}}
                self.tasks[tid]["history"].append(params["message"])
            task = self.tasks[tid]
            self._move(task, "working", "processing")
            # 模拟技能逻辑：若缺少 budget 关键词则挂起等待补件
            all_text = " ".join(m["parts"][0]["text"] for m in task["history"])
            if "budget=" not in all_text:
                self._move(task, "input-required", "please provide budget=<amount>")
            else:
                task["artifacts"].append({"artifactId": "quote-1", "parts": [{"kind": "data", "data": {"status": "booked", "raw": all_text}}]})
                self._move(task, "completed", "done")
            return {"jsonrpc": "2.0", "id": req_id, "result": task}
        if method == "tasks/get":
            return {"jsonrpc": "2.0", "id": req_id, "result": self.tasks[params["taskId"]]}
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "method not found"}}


if __name__ == "__main__":
    srv = MiniA2AServer({"name": "TravelBookingAgent", "url": "https://travel.example/a2a", "version": "1.0.0"})
    r1 = srv.rpc({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"taskId": "t-1", "contextId": "c-1", "message": {"role": "user", "parts": [{"kind": "text", "text": "book flight to Tokyo"}]}}})
    print("Turn 1 state:", r1["result"]["status"])
    r2 = srv.rpc({"jsonrpc": "2.0", "id": 2, "method": "message/send", "params": {"taskId": "t-1", "contextId": "c-1", "message": {"role": "user", "parts": [{"kind": "text", "text": "budget=1200"}]}}})
    print("Turn 2 state:", r2["result"]["status"], "| artifacts:", r2["result"]["artifacts"])
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`a2aproject/A2A`** 开放协议规范、**`google/adk-python`** 与 **`openai/openai-agents-python`** 的多智能体编排实现横向对照，能一眼看清**进程内编排**与**跨边界协议互操作**的分水岭：

| 标杆实现 | 核心源码模块路径 | 协作拓扑与耦合度 | 状态与长时能力 | 适用架构边界 |
| :--- | :--- | :--- | :--- | :--- |
| **`a2aproject/A2A` (`a2a-python`)** | `src/a2a/types.py`、`src/a2a/server/request_handlers/default_request_handler.py`、`src/a2a/server/tasks/task_store.py` | **跨进程 / 跨语言 / 跨组织松耦合**，JSON-RPC 2.0 + SSE + Webhook | 一等公民异步 `Task` FSM、`input-required` 恢复、`TaskArtifactUpdateEvent` 增量流 | 企业跨部门 Agent 网格、第三方 SaaS Agent 互联、长时异步外包协作 |
| **`google/adk-python`** | `src/google/adk/a2a/`（`to_a2a()`、`RemoteA2aAgent`）、`src/google/adk/agents/` | **同时支持进程内编排与一键 A2A 网关化** | 内部用 `Session`/`Event` 驱动，外部通过 `to_a2a()` 自动暴露 Agent Card 并映射为标准 A2A Task | 既要内部高速编排、又要对外标准暴露或消费异构远端 Agent 的混合系统 |
| **`openai/openai-agents-python`** | `src/agents/handoffs.py`、`src/agents/run.py`、`src/agents/agent.py`（`as_tool()`） | **单进程同信任域紧耦合**（共享 `RunContextWrapper` 与完整对话历史） | 同步/协程 `Runner.run()` 控制转移（Handoff）或把子 Agent 包装成 Function Tool | 同一团队、同一 Python 进程内延迟敏感的多角色分工（如客服分诊 → 退款专员） |

### 4.2 标杆源码工程细节拆解

1. **`a2aproject/A2A`（`default_request_handler.py` + `task_updater.py`）**：
   - 将网络传输层（Starlette/FastAPI HTTP + SSE）与业务逻辑（`AgentExecutor.execute(context, event_queue)`）彻底解耦。开发者编写 Agent 时只需向 `EventQueue` 推送 `TaskStatusUpdateEvent` 和 `TaskArtifactUpdateEvent`，框架自动持久化 `TaskStore`、在流式与非流式客户端之间无缝复用同一套逻辑，并强制执行终态保护与取消信号传播（`AgentExecutor.cancel()`）。
2. **`google/adk-python`（`RemoteA2aAgent` 透明代理）**：
   - 在父编排器眼里，`RemoteA2aAgent(agent_card="https://.../agent-card.json")` 与本地 `LlmAgent` 接口完全一致——拉取远端名片、协商模态、发 `message/send` 或订阅 SSE、再将远端返回的 `Artifact` 映射回父级会话事件。真正做到了**部署拓扑（本地子模块 vs 远端微服务）对上层编排逻辑透明**。
3. **`openai/openai-agents-python`（Handoff vs `as_tool()` vs A2A 选型取舍）**：
   - **Handoff** 把整段对话控制权完整移交给目标 Agent（零信息损失、低延迟，但要求共享同一信任域和内存对象）；
   - **`as_tool()`** 把子 Agent 封装成受控黑盒工具，父 Agent 保持控制权，但仍受限于单次同步调用语义；
   - **A2A** 则是跨越网络、语言与组织安全边界的最终解——牺牲了微秒级内存共享，换来了标准发现、鉴权隔离、异步状态机、`input-required` 反问与独立部署升级能力。

#### 跨阶段知识网络衔接

- **纵向协议互补**：衔接 [`mcp-protocol`](/notes/01-agent-infra-basics/mcp-protocol/)——彻底掌握 JSON-RPC 2.0、SSE 与 Tool Schema 后，再与 A2A 的 `Task` / `Artifact` 结合，才能画出一张无懈可击的企业级 **A2A + MCP 双协议架构图**。
- **可靠执行基座**：衔接 [`durable-execution`](/notes/02-agent-infra-advanced/durable-execution/) 与 [`multi-agent-orch`](/notes/02-agent-infra-advanced/multi-agent-orch/)——A2A 远端长时任务的 `TaskStore` 持久化与幂等重试，正是 Durable Execution 在跨智能体边界的直接落地。

## 5. 知识掌握清单
- [ ] 能清晰对比 A2A 与 MCP 的正交分工（横向 Agent↔Agent vs 纵向 Agent↔Tool），并画出二者共存的企业级架构图
- [ ] 熟悉 `/.well-known/agent-card.json` 的核心字段（`skills`、`capabilities`、输入输出模态、`securitySchemes`）及动态能力发现筛选逻辑
- [ ] 熟记 A2A `Task` 有限状态机的全部状态与合法转移边，理解为什么四大终态（`completed`/`failed`/`canceled`/`rejected`）必须严格不可逆
- [ ] 掌握 `input-required` 挂起与携带同一 `taskId` 多轮补全恢复的完整协议交互流程
- [ ] 理解多模态 `Part`（`text`/`file`/`data`）以及流式 `Artifact` 分块追加（`append=True`）的拼装语义
- [ ] 能按延迟、长时挂起与信任域边界，准确在进程内 Handoff（`openai-agents-python`）、MCP Tool 与 A2A 之间做出架构选型
- [ ] 能手写符合 JSON-RPC 2.0 错误码契约的 A2A 路由分发与任务存储引擎

## 6. 红灯驱动动手 Kata
> **内置 Red→Green Kata 速跑（Tier 0 纯 Python stdlib）**：
> 1. 先跑 `python scripts/run-labs.py --node a2a-interop-protocol` 确认初始红灯（`TODO`）；
> 2. 打开 `./labs/exercise.py`，依次实现 `validate_agent_card`、`discover_matching_agents`、`A2ATaskStore` 与 `A2AJsonRpcServer`；
> 3. 再次运行 `python scripts/run-labs.py --node a2a-interop-protocol` 直到 **5/5 PASS（GREEN）**；
> 4. 运行 `python scripts/run-labs.py --node a2a-interop-protocol --mode bugs` 亲眼复现 **终态 Task 并发“僵尸复活”事故** 与 **同步阻塞包装长时 Agent 导致超时与 `input-required` 语义丢失**（参考实现见 `./labs/solution.py`）。

## 7. 过关自检题（含折叠参考要点）

1. **既然 MCP 也能把一个远端 Agent 包装成一个 Tool（比如 `run_research_agent(query)`），为什么工业界还要额外推动 A2A 协议？请给出 3 个硬核工程理由。**

<details><summary>参考思路与关键要点</summary>

1. **长时异步生命周期与可取消性**：远端自主 Agent 任务可能跑数分钟到数小时，MCP 同步 `tools/call` 极易撞上网关/HTTP 超时；A2A 原生以有状态 `Task` 为中心，内置 `tasks/get` 轮询、`tasks/resubscribe` 断线重连、`tasks/cancel` 取消与 Webhook 回调。
2. **标准多轮澄清（`input-required` / `auth-required`）**：远端 Agent 执行中途往往需要向调用方补充缺失信息或申请权限；MCP 工具调用只有单次“请求-响应”，无法标准挂起并在同一 `taskId` 下续跑。
3. **动态能力发现与多模态成品解耦**：A2A 通过 `/.well-known/agent-card.json` 暴露高层技能、鉴权与流式支持，并以 `Artifact`（支持增量分块与多模态 `Part`）交付最终产物，同时严格维持远端 Agent 的不透明黑盒边界。

</details>

2. **如果客户端在 `taskId="t-99"` 已经进入 `completed` 终态后，因网络超时重试再次发送了 `tasks/cancel` 或一条新的 `message/send`，A2A 服务端应该如何响应？如果直接改写状态会带来什么事故？**

<details><summary>参考思路与关键要点</summary>

- **正确响应**：严格拒绝非法状态转换，返回标准 JSON-RPC 业务错误码（如 `-32002: Task not cancelable / already in terminal state`），同时保持原 `completed` 状态与已交付 `Artifact` 完整不变。
- **直接改写的灾难**：若允许 `completed -> canceled` 或 `completed -> working`，会导致下游计费、履约与审计系统陷入脑裂（钱已经扣了、订单已经发货，任务状态却被晚到的超时重试回滚成“已取消”或重新触发二次扣款），破坏分布式系统的终态单调性不变量。

</details>

3. **在跨企业 A2A 集成中，公开暴露在 `/.well-known/agent-card.json` 的名片与 `agent/authenticatedExtendedCard` 分别应该放什么信息？为什么不能把内部所有高敏技能直接写在公开名片里？**

<details><summary>参考思路与关键要点</summary>

- **公开 Agent Card**：只放最小必要元数据——服务名称、公开能力边界、入口 URL、`capabilities`（流式/Webhook 支持）以及 `securitySchemes`（告诉调用方用什么 OAuth2/mTLS 流程鉴权）。
- **鉴权后扩展卡（Extended Card）**：在验证调用方租户身份与角色后，才动态返回针对该客户开通的专属高敏技能、配额与私有输入输出模式——避免向公网攻击者免费泄露企业内部完整业务面与特权接口清单（信息侦察面最小化）。

</details>

4. **当上游编排器通过 A2A 同时向 3 个远端 Agent 派发子任务并订阅 SSE `TaskArtifactUpdateEvent` 时，客户端需要如何处理 `artifactId` + `append=True` 才能保证流式产物不乱序、不丢失？**

<details><summary>参考思路与关键要点</summary>

- 服务端为每份独立产物分配稳定的 `artifactId`，首块发 `append=False` 建立槽位，后续增量块发 `append=True` 并按同一 SSE 顺序流拼接 `parts`，最后一块标记 `lastChunk=True` 通知客户端产出封口。
- 客户端需按 `(taskId, artifactId)` 索引存储产物缓冲，同时结合单调递增的 `Event ID` / `Last-Event-ID` 配合 `tasks/resubscribe` 处理网络闪断重连，避免分块重复拼接或静默截断。

</details>
