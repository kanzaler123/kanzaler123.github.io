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

> **章节定位**：[`mcp-protocol`](/notes/01-agent-infra-basics/mcp-protocol/) 统一了 **Agent ↔ Tool / Data** 的纵向插座，而 [`multi-agent-orch`](/notes/02-agent-infra-advanced/multi-agent-orch/) 解决了同一代码仓与同一信任域内的多智能体分工。但当你的“企业差旅规划 Agent”（Python / LangGraph）需要委托外部合作方的“机票预订 Agent”（Java / ADK）和“签证合规审核 Agent”（Go / 自研框架）共同完成一项长达数小时、甚至中途需要补交护照扫描件与二次 OAuth 授权的任务时，进程内 Handoff 与同步 MCP Tool 瞬间全面坍塌。本节系统拆解 **A2A（Agent2Agent）开放互操作协议**——从 **MCP × A2A 正交双协议拓扑**、**`/.well-known/agent-card.json`（及 v0.2 `/.well-known/agent.json`）能力发现与 OAuth 2.0 / mTLS / OBO 零信任协商**、**异步 `Task` 有限状态机与 CAS 终态不变量**、**JSON-RPC 2.0 + SSE + HMAC/JWKS 安全 Webhook 回调** 到 **多模态 `Part` 与不可变 `Artifact` 增量交付**，建立跨团队、跨语言、跨企业边界的分布式智能体协作基础设施。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话白话本质
**MCP 是“一个大脑插上各种确定性工具”的纵向总线，而 A2A 是“两个独立大脑跨公司边界签电子工单、支持中途补件与异步交付成品、且互不窥探内部商业机密”的横向协作协议。**

### 0.2 生活类比：建筑工地的电钻插座（MCP） vs 跨公司外包项目合同（A2A）
很多人第一次听到 A2A，都会疑惑：“既然已经有了 MCP，为什么还要再发明一个 A2A？”用建筑工地里的两个场景一秒分清：

- **MCP = 工人手里的标准电钻插座（Agent ↔ Tool）**：你把电钻、数据库查询器、日历 API 插在自己身上，它们都是**无自主决策的确定性工具**——你按一下开关（传结构化 JSON 参数），它立刻返回确定性结果，且你知道它的全部参数细节。
- **A2A = 跨公司外包项目合同（Agent ↔ Agent）**：
  - **电子名片册（Agent Card）**：每家外包公司门口都贴着一张标准电子名片（`/.well-known/agent-card.json`），写明“我接哪些业务（`skills`）、收什么文件格式（`inputModes`）、支不支持直播进度（`streaming`）或完工短信通知（`pushNotifications`）、以及进门要验什么通行证（`securitySchemes`）”。
  - **有状态工单机（Task FSM）**：你给乙方下单拿回一张全局唯一工单号（`taskId`），状态从 `submitted` → `working`；干到一半乙方发现缺材料，把工单挂成 **`input-required`** 通知你补件；你拿着**同一个工单号**补发护照 PDF，乙方接着把活干完，把盖章成品报告（**`Artifact`**）交给你并永久封单标记为 `completed`（不可撤回、不可篡改）。
  - **不透明黑盒边界（Opaque Boundary）**：乙方绝不会把自家内部 System Prompt、专有风控规则、私密知识库和底层子工具列表交给你看——你们只通过**标准工单状态流**与**结构化成品交付物**对话！

### 0.3 极简可跑玩具（16 行纯 Python 亲眼看懂 A2A 工单状态机）
运行下面 16 行零依赖 Python 脚本，亲眼走一遍 A2A 工单从“受理 → 执行中 → 缺材料挂起（`input-required`） → 补件续跑 → 交付多模态 `Artifact` 封单”的完整状态流转：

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
move("input-required", "请补交出发日期与舱位预算")
move("working", "收到补件，继续锁座")
task["artifacts"].append({"kind": "data", "data": {"flight": "CA981", "price_usd": 820}})
move("completed", f"交付 {len(task['artifacts'])} 份 Artifact")
```

**进入本节前记住这 3 个核心词**：
1. **Agent Card（能力名片）**：托管在 `/.well-known/agent-card.json`（v0.2 路径为 `/.well-known/agent.json`）的机器可读元数据，实现跨框架、跨组织的动态发现、模态匹配与鉴权方案协商。
2. **异步 Task 状态机（Task FSM）**：以唯一 `taskId` 与 `contextId` 为主键，用 `submitted / working / input-required / auth-required / completed / failed / canceled / rejected` 严格刻画长时、可追问、可安全取消的分布式协作生命周期。
3. **不透明边界与 Artifact（Opaque Boundary & Artifacts）**：远端 Agent 严守内部思维链、Prompt 与私有工具不外泄，仅通过标准多模态 `Part`（`TextPart` / `FilePart` / `DataPart`）流式交付不可变最终产物。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） | 踩坑的真实代价 |
| :--- | :--- | :--- |
| **误区 1：“A2A 和 MCP 是竞争对手，选了 A2A 就可以把 MCP 全删掉，或者反过来用 MCP 包装远端 Agent 就够了。”** | **二者在架构拓扑上 100% 正交互补！** MCP 是纵向的 **Agent ↔ 确定性工具/数据源** 插座，暴露完整细粒度函数签名；A2A 是横向的 **Agent ↔ 不透明自主智能体** 协作网，解决跨信任域长时异步状态机与多轮反问。典型生产架构是“总控 Agent 用 **A2A** 委托远端财务 Agent，而财务 Agent 内部用 **MCP** 查 ERP 数据库”。 | 把耗时 5 分钟的自主 Agent 硬塞进同步 MCP `tools/call`，导致 API 网关 60 s 频繁 `504` 超时、无法挂起要补件、触发重试风暴把下游打崩。 |
| **误区 2：“异步 `Task` 状态机只是在内存字典里改一下 `state` 字段，客户端重发请求或晚到的取消直接覆盖状态就行。”** | **A2A `Task` 是跨网络、可重试、并发访问的分布式状态机！** 终态（`completed`/`failed`/`canceled`/`rejected`）必须满足**严格单调不可逆不变量**，且数据库落盘必须带乐观锁 CAS（`WHERE id=? AND version=? AND state NOT IN (...)`）与 `Idempotency-Key` 去重。 | 生产网络抖动时，迟到 10 秒的超时重试或 `tasks/cancel` 把已扣款发货的 `completed` 任务覆写成 `canceled` 或重新拉回 `working`，酿成账务脑裂与双倍扣费。 |
| **误区 3：“把企业所有内部 Agent 的高敏技能全部写进公网 `/.well-known/agent-card.json`，且 Webhook 回调只要能 HTTP POST 通就行。”** | **公开 Agent Card 是免鉴权侦察面，Webhook 是天然 SSRF 攻击跳板！** 公开名片只应放最小公共能力与 `securitySchemes`，租户私有技能必须放到鉴权后的 `agent/authenticatedExtendedCard`；Push Notification 回调 URL 必须经过 **DNS 固定 + 封锁内网/云元数据 IP + Challenge 验权 + HMAC/JWKS 验签**。 | 攻击者不仅能扫描出企业全部敏感内部接口，还能注册 `http://169.254.169.254/...` 让远端 A2A 服务器充当跳板窃取云 IAM 密钥，或伪造回调把未审批订单强行标记为 `completed`。 |

---

## 1. 为什么必须解决它？（第一性原理、定量痛点与全景架构）

把多智能体系统从“单机单仓库 Demo”推向“跨部门、跨语言、跨企业边界”的生产规模时，传统进程内编排与同步工具协议会连续撞上四堵可量化的硬墙：

1. **异构框架与跨组织信任孤岛（Framework & Org Silos）**：
   - 现实企业里，供应链团队用 Python + LangGraph，金融风控团队用 Java + Google ADK，合作方航司/签证机构用 Go 或封闭 SaaS 服务。进程内 Handoff 依赖共享 Python 内存对象（如 `RunContextWrapper` / `StateGraph` 字典）和同一套 LLM 凭证，**跨进程、跨语言、跨公司边界后直接归零**。
   - 若缺乏统一互操作协议，每对接 $N$ 个合作方 Agent 就必须写 $O(N^2)$ 套私有 REST 胶水接口、定制鉴权、私有轮询字段和错误码映射，集成周期动辄 `4–8 周/家`。
2. **长时异步任务的同步网关超时与连接池雪崩（Sync Timeout & Socket Exhaustion）**：
   - 公有云负载均衡器（AWS ALB / Envoy / Nginx / Cloudflare）默认 HTTP 空闲超时通常为 **`60 s`**，而跨企业深度调研、代码审计、合规签证审核等自主 Agent 任务真实 P95 耗时在 **`180 s – 2,400 s`（3–40 分钟）**，且有 **`30%–60%`** 的任务中途需要人类审批或客户端补交缺失材料（`input-required` / `auth-required`）。
   - **定量算账**：假设你的编排网关峰值并发 `800` 个耗时 `4 分钟（240 s）` 的跨企业审批任务，若硬包装成同步 HTTP / 同步 MCP Tool 阻塞等待：① 每 60 s 撞一次网关 `504 Gateway Timeout`；② 若客户端配置 3 次自动重试，等效流量瞬间放大 **4×**（3,200 次重复启动昂贵的 LLM 推理，每次浪费 `$0.15–$0.80` 算力！）；③ 即使把超时强行拉长到 300 s，网关也必须常驻 `800` 条活跃 TCP/TLS 连接与 Worker 协程/线程等待空闲响应，一旦发生滚动重启（Rolling Deploy）全部进行中任务瞬间清零。
   - 换成 A2A **异步 `Task` + SSE（短中时流式）/ Push Webhook（超长离线回调）** 后，初始提交在 **`< 50 ms`** 内持久化并返回 `taskId`，网关线程立即释放，滚动发版与断网重连均靠持久化 `TaskStore` 与 `tasks/resubscribe` 无损续跑！
3. **跨组织零信任边界与商业机密防泄露（Opaque Execution & Zero-Trust Auth）**：
   - 甲方旅行 Agent 调用乙方签证合规 Agent 时，乙方绝不可能把自己的**核心风控 System Prompt、内部法规 RAG 语料、中间 Chain-of-Thought 推理草稿、以及底层私有 MCP 工具清单**暴露给甲方。
   - 同时，跨企业请求严禁使用一把“万能超级合作方密钥”代表所有员工操作（典型 Confused Deputy 混淆代理人漏洞），必须通过 **OAuth 2.0 / mTLS / RFC 8693 On-Behalf-Of（OBO）短效委派令牌** 传递“调用方企业 + 终端用户主体 + 最小权限 Scope”。
4. **多模态大产物膨胀与断线续传缺失（Multimodal Payload Bloat & Fragile Streaming）**：
   - 企业级协作交付物往往不是几百字节文本，而是 `5 MB` PDF 合同、`20 MB` 审计 CSV、`JSON` 结构化保单或流式生成的代码仓压缩包。若直接把 `5 MB` 二进制文件 Base64 塞进 JSON-RPC 消息体，体积立刻膨胀 **33.3%**（变成 `6.67 MB`）且拖垮 JSON 解析器与 LLM 上下文；若流式生成到 90% 时遭遇 2 秒公网抖动而缺乏 `(taskId, artifactId)` 增量分块协议与 `Last-Event-ID` 断点续订，就只能全量重跑。

```mermaid
flowchart LR
    subgraph ClientOrg ["甲方信任域 (Enterprise Client / Orchestrator)"]
        CA["主控编排 Agent (Python / LangGraph)"]
        AUTH["OAuth 2.0 / OBO 令牌签发器 (RFC 8693)"]
        M1["甲方自有 MCP Tools (员工日历 / 内部差旅预算库)"]
        WH["甲方 Webhook 接收端点 (验 HMAC/JWKS + 幂等消费)"]
        CA <-->|"MCP 纵向协议 (Agent ↔ Tool)"| M1
        CA --> AUTH
    end

    subgraph RemoteOrg ["乙方信任域 (Partner Remote Opaque Agent)"]
        CARD["GET /.well-known/agent-card.json (公开名片: 技能/能力/鉴权)"]
        EXT["RPC agent/authenticatedExtendedCard (鉴权后租户私有技能)"]
        GW["A2A JSON-RPC 2.0 网关 (mTLS / JWT 验签 + Idempotency)"]
        FSM["持久化 TaskStore & CAS FSM (submitted -> working <-> input-required -> completed)"]
        EXEC["不透明私有推理引擎 (隐藏 Prompt / CoT / 子 Agent)"]
        M2["乙方私有 MCP Tools (领馆规则库 / OCR 引擎)"]
        PUSH["安全 Webhook 派发器 (DNS 固定防 SSRF + HMAC 签名)"]

        GW --> FSM --> EXEC
        EXEC <-->|"MCP 纵向协议 (私有黑盒)"| M2
        FSM --> PUSH
    end

    CA -->|"1. 能力与模态发现"| CARD
    CA -->|"2. 携带 OBO JWT 拉取专属扩展卡"| EXT
    CA <-->|"3. A2A 横向协议: message/send, message/stream, tasks/get, tasks/cancel"| GW
    FSM -.->|"4a. SSE 实时流 (TaskStatus / TaskArtifactUpdateEvent)"| CA
    PUSH -.->|"4b. 离线长任务回调 (HMAC-SHA256 / JWKS)"| WH
```

---

## 2. 核心原理深挖

### 2.1 MCP（纵向工具总线）× A2A（横向不透明智能体协作）正交互补架构

面试与系统架构评审中最高频的问题就是“A2A 和 MCP 究竟是什么关系？”——从计算机网络分层与抽象边界看，二者解决的是**完全正交的两个维度**：

- **MCP（Model Context Protocol）是纵向的“设备驱动总线”**：就像操作系统用 POSIX / PCIe 连接磁盘与网卡，MCP 让**单个 Agent** 标准化地发现并调用**无自主规划能力的确定性资源（Tools / Resources / Prompts）**。Client 必须看到工具的精确函数名和完整 JSON Schema 参数定义，才能由自己的大脑（LLM）编排调用。
- **A2A（Agent2Agent Protocol）是横向的“分布式自主协作网络”**：就像企业之间通过标准 EDI / 电子邮件 / 工单系统外包复杂项目，A2A 让**一个自主 Agent（Client Agent）** 把高层目标委派给**另一个自主 Agent（Remote Agent）**。远端 Agent 拥有自己的大模型、记忆、规划器与私密 MCP 工具，它像黑盒一样自主拆分步骤、必要时挂起向甲方追问澄清，最终把结构化成品（`Artifact`）交还。

| 对比维度 | MCP（Model Context Protocol） | A2A（Agent2Agent Protocol） |
| :--- | :--- | :--- |
| **抽象层级与方向** | **纵向（Agent ↔ Tool / Data / Prompt）** | **横向（Client Agent ↔ Remote Autonomous Agent）** |
| **被调用方自主性** | 无自主规划（确定性执行输入 → 输出） | **强自主规划**（内部自带 LLM 循环、反思与私有工具链） |
| **执行时长分布** | 毫秒 ~ 数十秒级（`10 ms – 30 s`） | **秒级 ~ 数天级**（`1 s – 72 h`），天然异步可挂起 |
| **透明度模型** | **白盒 Schema**：Client 掌握每个底层函数名、描述与入参约束 | **黑盒 Opaque**：仅暴露高层 `Skill` 与交付 `Artifact`，严守内部 Prompt/CoT/私有工具 |
| **动态发现机制** | `tools/list`、`resources/list` 枚举细粒度原子操作 | `GET /.well-known/agent-card.json`（及鉴权扩展卡）发现高层业务技能、MIME 模态与鉴权 |
| **核心状态机** | 请求 → 响应（辅以轻量进度通知/Sampling） | 完备 **`Task` FSM**（`submitted / working / input-required / auth-required / completed / failed / canceled / rejected`） |
| **多轮澄清语义** | 无原生跨连接任务挂起恢复语义 | 一等公民 **`input-required` / `auth-required`**，携带同一 `taskId` 跨小时无缝续跑 |
| **典型企业双协议协同** | 合作方签证 Agent 内部通过 **MCP** 查询领馆数据库、调用 OCR 服务 | 你的差旅总控 Agent 通过 **A2A** 把“办理日本商务签预审”整包委派给合作方签证 Agent |

> **工程金律**：永远不要把“需要自主多步推理、耗时超过 30 秒、跨团队独立发版、或中途可能需要向调用方追问补件”的远端 Agent 降维伪装成一个同步 MCP Tool；反过来，也不要给一个简单的确定性 SQL 查询或天气 API 强行套上一层沉重的 A2A Task 状态机！

---

### 2.2 Agent Card 能力发现、版本演进与双层零信任安全契约

A2A 复用互联网成熟的 **RFC 8615 `.well-known` 发现机制**，让任何兼容 Agent 无需人工填表配置即可在标准 HTTPS 路径暴露机器可读的 **Agent Card**。

#### 1. Agent Card 核心 Schema 与路由协商逻辑
一张生产级 Agent Card 包含五大必填/核心区块：
1. **身份与端点路由**：`name`、`description`、`url`（JSON-RPC / HTTP 协议入口，必须 `https://` 生产加密）、`version`（业务版本，如 `"2.3.1"`）、`protocolVersion`（如 `"0.3.0"`）、`provider`（`organization` 与 `url`）。
2. **传输能力声明（`capabilities`）**：
   - `streaming: bool`：是否支持 SSE 实时流式推送；
   - `pushNotifications: bool`：是否支持超长离线任务 Webhook 异步回调；
   - `stateTransitionHistory: bool`：是否在 `Task` 对象中保留完整状态变迁审计轨。
3. **输入/输出模态协商（`defaultInputModes` / `defaultOutputModes`）**：采用标准 IANA MIME 类型数组（如 `["text/plain", "application/json", "application/pdf"]`）。具体到某项 `Skill` 时可用 `skill.inputModes` 覆写全局默认值，允许编排器在派发前做静态模态兼容性校验（例如若当前任务必须传 PDF 扫描件，直接筛掉仅支持 `text/plain` 的候选 Agent）。
4. **高层技能目录（`skills`）**：每条技能含全局唯一 `id`、`name`、`description`、`tags`（用于编排器语义/标签路由，如 `["visa", "compliance", "schengen"]`）以及 `examples`（few-shot 路由提示样例）。
5. **安全方案声明（`securitySchemes` & `security`）**：直接对齐 OpenAPI 3.2 安全规范，声明支持 `oauth2`（Client Credentials / Auth Code + PKCE）、`openIdConnect`、`mutualTLS`（双向证书）或 `apiKey`（Header）。

> **协议版本演进速查（A2A v0.2 → v0.3 线级映射）**：由于工业界同时存在 v0.2 与 v0.3 服务端/SDK（如 2025 年早期草案与 Linux Foundation A2A v0.3.0 正式规范），工程师必须清楚二者的线级映射以避免联调踩坑：
> - **发现路径**：v0.2 为 `/.well-known/agent.json` → **v0.3 规范路径为 `/.well-known/agent-card.json`**（生产网关建议同时挂载并做 301/双路径兼容）。
> - **核心 RPC 方法名**：v0.2 的 `tasks/send` 与 `tasks/sendSubscribe` → **v0.3 统一语义为 `message/send` 与 `message/stream`**；查询与取消保持 `tasks/get`、`tasks/cancel`、`tasks/resubscribe`（任务标识字段为 `params.id`，部分早期客户端仍传 `taskId`，稳健网关可兼容回退读取）。
> - **会话与任务标识**：v0.3 引入一等公民 **`contextId`**（串联同一场长对话下的多个独立 `Task`）以及 `agent/authenticatedExtendedCard` 方法。

#### 2. 双层名片隔离与企业级零信任鉴权（OAuth 2.0 / mTLS / OBO）
跨企业调用绝不能用静态硬编码 API Key 裸奔，生产级 A2A 必须落地三层身份防线：
1. **公开名片 vs 鉴权后扩展名片（Public Card vs `agent/authenticatedExtendedCard`）**：
   - `GET /.well-known/agent-card.json`（免鉴权或仅需基础边缘访问）：只放最小公开能力、通信模式与 `securitySchemes` 指引，绝不暴露内部高敏业务（如 `bulk-wire-settlement`、`vip-kyc-override`）。
   - 客户端完成 OAuth 2.0 / mTLS 认证后，调用 RPC `agent/authenticatedExtendedCard`（或 `GET` 鉴权扩展端点），服务端依据 JWT 中的 `tenant_id` 与 `scope` 动态返回仅面向该合作方的私有技能与专属配额，**将公网侦察面压到最小**。
2. **双向身份与 OBO 令牌透传（RFC 8693 OAuth 2.0 Token Exchange）**：
   - 仅靠 `client_credentials`（企业级服务账号）只能证明“请求来自甲方公司”，无法区分“是实习生小王还是财务总监老李发起的差旅审批”——若乙方按甲方超级账号权限查数据，立刻触发 **Confused Deputy（混淆代理人）** 越权漏洞！
   - 标准解法是在甲方 Auth 网关使用 **RFC 8693 Token Exchange** 签发短效（`TTL = 5–15 min`）**On-Behalf-Of（OBO）JWT**：在声明中同时固化 `act.sub`（代理调用的 Client Agent 身份）、`sub`（原始发起的自然人用户 ID）、`aud`（严格限定为目标乙方 Agent URI，防令牌重放挪用给第三方）与最小 `scope`（如 `visa:precheck:read`）。
3. **动态二次授权挂起（`auth-required`）**：
   - 当远端 Agent 执行中途发现需要访问用户私有受保护资源（如读取用户个人航空里程或企业 HR 护照库）且当前 OBO 令牌缺少对应 Scope 时，将任务转入 **`auth-required`** 状态，在状态消息中返回标准 OAuth2 授权挑战信息；待终端用户完成 Consent 授权并刷新短效令牌后，客户端以同一 `taskId` 唤醒任务继续执行！

---

### 2.3 异步 `Task` 有限状态机（FSM）、严格单调终态不变量与幂等控制

A2A 协议工程可靠性的心脏，是把一切不可预测的 LLM 多步推理、外部系统等待、网络抖动与人类审批，全部收敛到一个<strong>确定性、可持久化、严格单调的有限状态机（`Task` FSM）</strong>中。

```mermaid
stateDiagram-v2
    [*] --> submitted : "message/send 或 message/stream (新建 taskId)"
    submitted --> working : "Worker 领取执行 (CAS)"
    submitted --> rejected : "Schema/鉴权/策略拒绝"
    submitted --> canceled : "排队期客户端取消"
    submitted --> failed : "调度器初始化异常"

    working --> input_required : "缺少必要信息/文件 (暂停等待补件)"
    working --> auth_required : "缺少下游 OAuth 授权 (暂停等待授信)"
    working --> completed : "产物交付完毕 (永久封单)"
    working --> failed : "不可恢复执行错误 (进入 DLQ)"
    working --> canceled : "收到 tasks/cancel 且成功中止"

    input_required --> working : "客户端携同一 taskId 补发 Message"
    input_required --> canceled : "客户端主动取消或超 TTL 放弃"
    input_required --> failed : "补件格式连续违规"

    auth_required --> working : "完成 OAuth 二次授权唤醒"
    auth_required --> canceled : "用户拒绝授权或超时取消"
    auth_required --> failed : "鉴权校验失败"

    completed --> [*]
    failed --> [*]
    canceled --> [*]
    rejected --> [*]
```

#### 1. 状态转移合法性矩阵与终态单调不变量
设状态集合分为非终态集合 $\mathcal{N} = \{\text{submitted}, \text{working}, \text{input-required}, \text{auth-required}\}$ 与四大<strong>严格终态（Terminal States）</strong>集合 $\mathcal{T} = \{\text{completed}, \text{failed}, \text{canceled}, \text{rejected}\}$。生产级 `TaskStore` 必须以数学硬不变量保证：

$$
\forall s \in \mathcal{T}, \quad \delta(s) = \emptyset \qquad \text{（终态出度严格为零，绝不允许任何二次跃迁！）}
$$

| 当前状态 | 允许跃迁目标集合 $\delta(s)$ | 工程语义与存储约束 |
| :--- | :--- | :--- |
| **`submitted`** | `{working, canceled, rejected, failed}` | 请求已通过基础校验并落盘 WAL/DB，尚未进入推理队列；禁止直接跳 `completed` 绕过执行审计（除非短任务内部显式经由 `working` 跃迁）。 |
| **`working`** | `{input-required, auth-required, completed, failed, canceled}` | 远端 Agent 正在自主执行推理或调用私有 MCP；应定期刷新心跳租约（`lease_expires_at`），防止 Worker 宕机产生永久卡死任务。 |
| **`input-required`** | `{working, canceled, failed}` | 挂起释放计算资源（零 GPU/Worker 占用！），仅持久化上下文快照；客户端携**同一 `taskId`** 发 `message/send` 后校验当前状态确为 `input-required` 方可恢复 `working`。 |
| **`auth-required`** | `{working, canceled, failed}` | 与 `input-required` 对偶，专用于 OAuth/权限二次升级等待；需配置挂起 TTL（如 24 小时超时自动转 `canceled`）。 |
| **`completed` / `failed` / `canceled` / `rejected`** | **`∅`（空集）** | **不可变封单**：收到迟到的 `tasks/cancel` 或重复 `message/send` 时，**严禁改写状态或追加新 `Artifact`**，必须返回 JSON-RPC 业务错误码 `-32002`（Task not cancelable / already in terminal state）。 |

#### 2. 并发下的 CAS 乐观锁与幂等提交（杜绝“僵尸复活”与重复扣费）
单机 Demo 的 `if task["state"] in VALID_TRANSITIONS:` 在多副本微服务部署下依然存在 **TOCTOU 竞态窗口**：假设 Worker A 刚刚把任务算完准备写 `completed`，同一毫秒网关线程 B 收到用户发来的 `tasks/cancel`，两方同时读到 `state == "working"`，结果 B 晚 2 毫秒落盘把 `completed` 覆写成了 `canceled`！

生产级持久化 `TaskStore`（PostgreSQL / Spanner / AlloyDB）必须同时上两把锁：
1. **原子 CAS 版本乐观锁（Optimistic Concurrency Control）**：
   ```sql
   UPDATE a2a_tasks
      SET state = $new_state,
          status_message = $msg,
          version = version + 1,
          updated_at = NOW()
    WHERE id = $task_id
      AND version = $expected_version
      AND state = $expected_state
      AND state NOT IN ('completed', 'failed', 'canceled', 'rejected');
   ```
   若返回 `ROW_COUNT == 0`，说明发生了并发状态竞态或任务已入终态——立即中止写入并返回 `-32002`，**在数据库内核层物理封死“终态僵尸复活”**！
2. **幂等任务提交与毒丸死信队列（Idempotency & DLQ）**：
   - 客户端每次新提交或补件必须携带确定性 **`Idempotency-Key`**（或唯一 `message.messageId`），服务端在 `(tenant_id, idempotency_key)` 建唯一索引并记录请求载荷 SHA-256 哈希：相同 Key 重试直接返回已有 `Task` 快照而不重复触发下游副作用；相同 Key 但载荷哈希不同则报 `409 Conflict / -32602`。
   - 对因下游合作方间歇性 `503` / `429` 失败的任务，Worker 执行带抖动指数退避（Exponential Backoff + Full Jitter，上限如 3 次）；超过最大重试预算或遇到不可恢复格式错误（毒丸消息）时，将 `Task` 终态置为 `failed` 并把脱敏现场转入 **Dead-Letter Queue（DLQ）** 供值班排障，绝不无限死循环烧光 Token！

---

### 2.4 JSON-RPC 2.0 传输模式、多模态 `Part`、增量 `Artifact` 与安全 Webhook

A2A 在传输层全面采用 **HTTP + JSON-RPC 2.0**（并支持 gRPC / HTTP+JSON REST 映射），按任务耗时与交互实时性提供三种互补传输模式：

| 传输模式 | 核心 RPC 方法（v0.3 / v0.2） | 适用任务耗时 | 连接模型 | 断线恢复机制 |
| :--- | :--- | :---: | :--- | :--- |
| **1. 请求 / 轮询** | `message/send`（v0.2: `tasks/send`）+ `tasks/get` + `tasks/cancel` | `< 10 s` 短任务或低频异步轮询 | 短连接 HTTP POST | 幂等重发或 `tasks/get` 查最新持久化快照 |
| **2. SSE 实时流式** | `message/stream`（v0.2: `tasks/sendSubscribe`）+ `tasks/resubscribe` | `5 s – 10 min` 交互式长任务 | HTTP 长连接 Server-Sent Events | 客户端记录单调 `Event ID`，断网后携 `Last-Event-ID` 调 `tasks/resubscribe` 无损续订 |
| **3. 异步 Webhook 回调** | `tasks/pushNotificationConfig/set` + 异步 POST 回调 | **`10 min – 数天` 超长批处理 / 人工审批流** | **零常驻连接**（发完即断，状态变更时远端主动推送） | 回调带重试退避 + 客户端收到通知后再调 `tasks/get` 拉取完整终态防丢包 |

#### 1. 统一多模态 `Part` 与流式 `Artifact` 拼装协议
A2A 中客户端消息（`Message.parts`）与远端交付物（`Artifact.parts`）共用一套强类型联合体 `Part`：
- **`TextPart`**：`{"kind": "text", "text": "..."}` —— 自然语言说明、Markdown 摘要或流式文本分块。
- **`DataPart`**：`{"kind": "data", "data": {...}}` —— 强结构化 JSON 表单、风控打分、机票报价或 Schema 校验载荷，**避免上游编排器再去用正则解析自然语言**！
- **`FilePart`**：`{"kind": "file", "file": {"name": "passport.pdf", "mimeType": "application/pdf", "uri": "https://..."}}` 或 inline `"bytes": "<base64>"`。
  - **生产容量工程边界**：inline Base64 会带来 **`33.3%`** 体积膨胀（$4/3$ 编码开销）并同步阻塞 JSON 反序列化；生产网关通常设定硬门槛——**`< 256 KB` 可 inline `bytes`，`>= 256 KB` 一律强制改用短效预签名对象存储 `uri`（如 S3/GCS Pre-signed URL，TTL 15 min）+ SHA-256 校验和**！

在 SSE 流式交付大产物时，服务端通过 **`TaskArtifactUpdateEvent`** 按块吐出：
- 同一份逻辑成品拥有固定 **`artifactId`**（如 `"visa-report-v1"`）；
- **首块**：`append=False, lastChunk=False` → 客户端按 `(taskId, artifactId)` 建槽位写入；
- **增量块**：`append=True, lastChunk=False` → 客户端按序把 `parts` 追加进同一产物；
- **封口块**：`append=True, lastChunk=True` → 标记该 `Artifact` 完整且**只读不可变（Immutable）**，可安全触发下游解析或落盘。

#### 2. Push Notification Webhook 的三重企业级安全铁律
一旦开放 `tasks/pushNotificationConfig/set` 允许外部客户端提交任意 `url` 让你的 A2A 服务端回调，你立刻引入了两大高危漏洞：**服务端请求伪造（SSRF）** 与 **伪造状态回调欺骗（Webhook Spoofing）**。生产级实现缺一不可的三道锁：
1. **注册期所有权校验（Challenge-Response Verification）**：服务端在保存回调 URL 前，先向该 URL 发起 `GET <webhook_url>?validationToken=<random_nonce>`，客户端必须原样回显该 `validationToken` 才允许激活配置，防止被恶意填成第三方受害网站发起反射放大攻击。
2. **发包期零信任防 SSRF（DNS Resolution Pinning + 出口隔离）**：
   - 严禁只检查字符串是不是 `"localhost"`！攻击者可注册域名 `evil-rebind.io` 解析到 `169.254.169.254` 或使用 DNS Rebinding 绕过初检。
   - 必须在专用无内网权限的 Egress Proxy 中**先解析目标域名全部 A/AAAA 记录 → 校验每一个 IP 均严格属于公网单播段（硬封锁 `127.0.0.0/8`、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`169.254.0.0/16`、`::1`、`fc00::/7`、`fe80::/10`）→ 锁定该校验后的 IP 直连且禁用 301/302 自动重定向**！
3. **收包期密码学验签与防重放（HMAC-SHA256 / JWT + JWKS）**：
   - 远端服务端推送回调时，通过 `X-A2A-Signature`（基于共享密钥或 `HMAC-SHA256(secret, f"{timestamp}.{raw_body}")`）或 **非对称 JWT（`RS256`/`ES256`，公钥托管在远端 `/.well-known/jwks.json`）** 签名，并携带单调时间戳 `ts` 与唯一 `jti`。
   - 甲方接收端强制校验：① 签名验证使用常数时间比较 `hmac.compare_digest`（防时序侧信道攻击）；② `abs(now - ts) <= 300 s`（5 分钟防重放窗口）；③ 对 `jti` 做 Redis 去重；④ 关键终态变更建议仅把 Webhook 当作“轻信号”，回查一次 `tasks/get` 核验终态与 Artifact 摘要！

---

### 2.5 全过程手算与逐帧推演（Worked 5-Frame JSON-RPC + SSE Wire Walkthrough）

下面以**真实跨企业生产场景**逐帧手算整条线级协议流：**甲方“企业差旅总控 Agent（`corp-travel.acme.com`）”** 委托 **乙方“合作方全球签证审核 Agent（`visa-agent.partner.io`）”** 为员工办理日本短期商务签预审。全过程涵盖能力发现、SSE 异步提交、`input-required` 暂停补交 `4.2 MB` 护照 PDF、`Artifact` 增量交付与终态不可逆封单！

#### Frame 1：能力与模态发现（`GET /.well-known/agent-card.json`）
甲方编排器首次发现合作方（兼顾 v0.2 `/.well-known/agent.json` 重定向）：
```http
GET /.well-known/agent-card.json HTTP/1.1
Host: visa-agent.partner.io
Accept: application/json
```
乙方返回 `200 OK`（耗时 `28 ms`，载荷 `1.4 KB`）：
```json
{
  "name": "PartnerGlobalVisaAgent",
  "protocolVersion": "0.3.0",
  "version": "2.4.0",
  "url": "https://visa-agent.partner.io/a2a/rpc",
  "capabilities": {"streaming": true, "pushNotifications": true, "stateTransitionHistory": true},
  "defaultInputModes": ["text/plain", "application/json"],
  "defaultOutputModes": ["application/json", "application/pdf"],
  "securitySchemes": {
    "partnerOAuth": {"type": "oauth2", "flows": {"clientCredentials": {"tokenUrl": "https://auth.partner.io/oauth/token", "scopes": {"visa:check": "Run visa pre-check"}}}}
  },
  "skills": [
    {
      "id": "jp-biz-visa-precheck",
      "name": "Japan Business Visa Pre-Check",
      "tags": ["visa", "japan", "compliance"],
      "inputModes": ["text/plain", "application/json", "application/pdf"]
    }
  ]
}
```
> **编排器本地决策**：校验必填字段通过；`streaming == true` 满足实时进度需求；技能 `jp-biz-visa-precheck` 命中标签 `visa` 且显式支持 `application/pdf`！随后甲方用 RFC 8693 OBO 换取短效 JWT（`sub="emp-8841"`, `act="corp-travel-agent"`, `scope="visa:check"`, `TTL=600 s`）。

#### Frame 2：异步流式提交（`POST /a2a/rpc` · `message/stream` / v0.2 `tasks/sendSubscribe`）
甲方发送初始任务请求（注意 `Idempotency-Key` 与 `DataPart` 结构化行程参数，绝不把所有信息糊成一段模糊纯文本）：
```json
{
  "jsonrpc": "2.0",
  "id": "req-101",
  "method": "message/stream",
  "params": {
    "taskId": "task-visa-2026-089",
    "contextId": "ctx-trip-tokyo-77",
    "idempotencyKey": "idem-acme-8841-089-t1",
    "message": {
      "role": "user",
      "parts": [
        {"kind": "text", "text": "Pre-check Japan 7-day business visa eligibility."},
        {"kind": "data", "data": {"citizenship": "CN", "destination": "JP", "days": 7, "purpose": "business_meeting"}}
      ]
    }
  }
}
```
乙方网关在 **`34 ms`** 内完成 JWT 验签与 `TaskStore` 落盘，立即返回 `Content-Type: text/event-stream` 并连续推送前 2 帧 SSE 事件：
- **SSE `id: 1`**（`t = 34 ms`）：`TaskStatusUpdateEvent` → `state = "submitted"`, `final = false`
- **SSE `id: 2`**（`t = 120 ms`）：`TaskStatusUpdateEvent` → `state = "working"`, `message = "Validating bilateral treaty & invitation rules via private MCP..."`, `final = false`
> 注意：此时乙方内部调用了 3 个私有领馆规则 MCP 工具，但甲方**完全看不到任何内部工具名与 Prompt 细节（严格 Opaque 边界）**！

#### Frame 3：缺件挂起（`working → input-required`）
`t = 2,450 ms` 时，乙方内部规则引擎判定：“中国大陆因私护照短期商务签必须核验护照首页有效期（需距返程日期 > 6 个月）及历史签证页”，遂暂停推理并推送第 3 帧 SSE：
```json
{
  "jsonrpc": "2.0",
  "id": "req-101",
  "result": {
    "kind": "status-update",
    "taskId": "task-visa-2026-089",
    "contextId": "ctx-trip-tokyo-77",
    "status": {
      "state": "input-required",
      "message": {
        "role": "agent",
        "parts": [
          {"kind": "text", "text": "Missing passport bio-page scan (PDF/JPEG) to verify 6-month validity."},
          {"kind": "data", "data": {"missingFields": ["passport_bio_scan"], "acceptedMime": ["application/pdf", "image/jpeg"], "maxBytes": 10485760}}
        ]
      }
    },
    "final": true
  }
}
```
> **资源瞬间释放**：本轮 SSE 流正常关闭（`final: true`），乙方**零 Worker / 零 GPU / 零 TCP 连接占用**，仅在持久化 `TaskStore` 中保留一条 `~2.1 KB` 的状态记录！哪怕员工 4 小时后才拍照上传护照，任务依然原封不动等待恢复！

#### Frame 4：携同一 `taskId` 补交 `FilePart` 与流式 `Artifact` 增量交付
`42 分钟` 后，员工上传了一张 `4.2 MB` 的护照扫描件 PDF。我们来手算**传内联 Base64 vs 预签名 URI** 的工程成本差：
- **反面做法（inline Base64）**：$4.2\text{ MB} \times \frac{4}{3} = \mathbf{5.60\text{ MB}}$ JSON 字符串，经由 API 网关反序列化与日志采集瞬间放大内存峰值 `~18–25 MB`，且易撞上网关 `4 MB` 请求体上限报错 `413 Payload Too Large`！
- **生产做法（Pre-signed URI `FilePart`）**：甲方将 PDF 加密上传至带 `15 min TTL` 的受限对象存储桶，JSON-RPC 请求体仅 **`0.62 KB`**（体量缩小 **9,000×**！）：

```json
{
  "jsonrpc": "2.0",
  "id": "req-102",
  "method": "message/stream",
  "params": {
    "taskId": "task-visa-2026-089",
    "contextId": "ctx-trip-tokyo-77",
    "idempotencyKey": "idem-acme-8841-089-t2",
    "message": {
      "role": "user",
      "parts": [
        {"kind": "file", "file": {"name": "passport_8841.pdf", "mimeType": "application/pdf", "uri": "https://vault.acme.com/tmp/p8841.pdf?sig=9a7f...&exp=1796385000"}}
      ]
    }
  }
}
```
乙方验证 `current_state == "input-required"` 后，通过 CAS 乐观锁将其跃迁回 `working`（`version: 3 → 4`），流式回传：
- **SSE `id: 4`**（`+45 ms`）：`status-update` → `state = "working"`, `message = "OCR scanning passport expiry & MRZ checksum..."`
- **SSE `id: 5`**（`+3,100 ms`）：`artifact-update`（Chunk 1，`artifactId="visa-assessment-v1"`, `append=false`, `lastChunk=false`）→ `DataPart`: `{"eligible": true, "passportValidUntil": "2031-08-19", "estimatedLeadDays": 5, "requiredDocs": ["invitation_letter", "flight_itinerary"]}`
- **SSE `id: 6`**（`+4,280 ms`）：`artifact-update`（Chunk 2，`artifactId="visa-assessment-v1"`, `append=true`, `lastChunk=true`）→ `FilePart`: 盖章预审材料清单 PDF 预签名下载链接（`sha256: "e3b0...c442"`）

#### Frame 5：终态封单与晚到冲突重试拦截
- **SSE `id: 7`**（`+4,310 ms`）：`status-update` → **`state = "completed"`, `final = true`**（数据库 `version = 5`，终态永久锁定）。
- **并发健壮性检验（`+4,350 ms`）**：假设甲方一个超时重试协程发来了迟到的 `tasks/cancel(id="task-visa-2026-089")` → 乙方 CAS 查询发现当前状态属于终态集合 $\mathcal{T}$，**原封不动保留 `completed` 与 `visa-assessment-v1` 成品**，直接返回标准错误 `{"code": -32002, "message": "illegal transition: completed -> canceled"}`！

#### 全链路 5 帧定量账单汇总

| 阶段 | RPC / HTTP 动作 | 状态跃迁 | 线级报文体量 | 乙方活跃连接耗时 | 关键工程不变量 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Frame 1 | `GET /.well-known/agent-card.json` | — | `1.4 KB` | `28 ms` | 静态能力/模态匹配 + OBO 鉴权发现 |
| Frame 2 | `POST message/stream` (Turn 1) | `∅ → submitted → working` | `0.5 KB` | `120 ms` | `Idempotency-Key` 去重 + Opaque 隔离 |
| Frame 3 | SSE `status-update` (`final=true`) | `working → input-required` | `0.6 KB` | `2.45 s` 后**释放连接** | **挂起期间 42 分钟零连接/零算力占用** |
| Frame 4 | `POST message/stream` (Turn 2) + Artifacts | `input-required → working` | `0.62 KB`（vs `5.6 MB` Base64） | `4.28 s` | URI 替代 Base64 + `append=True` 增量拼装 |
| Frame 5 | SSE `completed` + 晚到 `tasks/cancel` 拦截 | `working → completed`（锁定） | `0.4 KB` | `30 ms` | CAS 终态单调不变量（`-32002` 防僵尸复活） |

---

### 2.6 生产架构选型决策树与定量对比

在系统设计评审中，面对“多个服务/智能体要协作”，千万别把所有问题都套上 A2A！请按下方决策树做最克制的架构选型：

```mermaid
flowchart TD
    Q1{"被调用方是否需要自主 LLM 规划与多步推理?"} -->|"否 (确定性计算 / 查库 / CRUD)"| Q2{"是给 LLM 动态按需调用的原子工具,<br/>还是高吞吐微服务间内部调用?"}
    Q2 -->|"给 LLM 用的标准化工具/数据"| S1["选 MCP (Model Context Protocol)<br/>Agent ↔ Tool 纵向标准插座"]
    Q2 -->|"高并发确定性内部微服务 (P99 < 20ms)"| S2["选 gRPC / REST 微服务<br/>Protobuf 强类型 + 零 LLM 协议开销"]

    Q1 -->|"是 (双方均为自主智能体)"| Q3{"两个 Agent 是否属于同一团队、同一代码仓、<br/>且共享同一信任域与短时同步生命周期 (< 30s)?"}
    Q3 -->|"是 (同信任域 + 延迟极敏感)"| S3["选 进程内 Multi-Agent 编排<br/>(OpenAI Agents Handoff / LangGraph / ADK 本地子 Agent)"]
    Q3 -->|"否 (跨语言 / 跨组织 / 不透明黑盒 / 长时挂起)"| Q4{"任务 P95 执行时长与交互模式?"}
    Q4 -->|"秒级 ~ 10 分钟, 需实时进度与补件"| S4["选 A2A + SSE Streaming<br/>(message/stream + tasks/resubscribe)"]
    Q4 -->|"10 分钟 ~ 数天 / 需人类离线审批"| S5["选 A2A + Push Notification Webhook<br/>(异步持久 TaskStore + HMAC/JWKS 验签 + 防 SSRF)"]
```

#### 四类协作架构核心工程指标定量对比

| 维度 | 进程内 Multi-Agent（Handoff/Graph） | MCP（Model Context Protocol） | **A2A（Agent2Agent Protocol）** | 传统 gRPC / REST 微服务 |
| :--- | :---: | :---: | :---: | :---: |
| **典型调用延迟开销** | `< 0.1 ms`（内存指针传递） | `1–15 ms`（Stdio/HTTP JSON-RPC） | `15–80 ms`（HTTPS + JWT + TaskStore 落盘） | `0.5–5 ms`（HTTP/2 + Protobuf） |
| **跨语言 / 跨组织松耦合** | 差（绑定单一进程与框架） | 中（工具侧可跨语言，但紧耦合 Schema） | **极强**（RFC 8615 名片发现 + 协议级解耦） | 强（需提前同步 `.proto` / OpenAPI） |
| **黑盒不透明性（商业机密保护）** | 差（共享上下文与内存对象） | 低（向模型暴露细粒度底层操作） | **极强**（仅暴露高层 Skill 与最终 Artifact） | 强（仅暴露 API 契约） |
| **原生异步长任务（小时/天级）** | 需额外叠 Durable Execution | 弱（默认偏同步工具调用语义） | **原生一等公民**（持久 `Task` FSM + Webhook） | 需每团队自行手写 Job Queue 状态机 |
| **多轮澄清（`input-required`）** | 进程内中断/循环可控 | 无标准挂起补件状态 | **协议原生标准化**（同一 `taskId` 跨天续跑） | 无标准（全靠各业务定制轮询协议） |
| **运维与调试复杂度** | 低（单进程断点调试） | 低中（需治理 MCP 供应链安全） | **中高**（分布式 Trace、CAS 状态库、Webhook 安全） | 中（成熟 Service Mesh 体系） |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：将 4 分钟合作方合规 Agent 硬包成同步阻塞接口，引发 `504` 网关超时与 4× 重试雪崩
- **① 事故现象与典型日志**：
  - 某跨境电商将合作方的“海关商品归类与合规审核 Agent”通过同步 HTTP / 同步 MCP Tool 封装接入主编排器。灰度上线首日遭遇促销大促，错误率在 15 分钟内飙升至 **78%**，合作方直接发邮件紧急限流并产生 4 倍超额账单！
  - 入口 API Gateway（Envoy）与编排器日志刷屏：
    ```text
    [Envoy] upstream_reset_before_response_started{remote_reset} response_code=504 duration_ms=60004 upstream="partner-customs-agent:443"
    [Orchestrator] WARN attempt=1/3 method=tasks/send timeout=60s -> retrying with new request_id...
    [PartnerBilling] ALERT duplicate_sku_audit_burst client=acme_prod rate=4.1x expected_quota
    ```
- **② 底层根因传导链**：
  - 合作方海关合规 Agent 内部需做 5 轮法规检索与图像审核，P95 耗时 **`210–260 s`**；而云上 Envoy/ALB 默认 upstream 超时为 **`60 s`**。
  - 编排器在 `60 s` 收到 `504` 后误以为远端根本没收到请求，又没有携带 `Idempotency-Key`，于是立即换新请求重新触发 3 次重试——但其实合作方后台前 3 个推理作业全部仍在满载跑着！最终 1 笔业务白白烧掉 **4 份高昂推理费用** 并耗尽合作方并发配额。
- **③ 一线诊断命令与核验指标**：
  ```bash
  # 1. 统计网关 504 超时分布与上游实际耗时 P50/P95/P99
  jq -r 'select(.response_code==504) | [.upstream, .duration_ms, .path] | @tsv' envoy_access.jsonl | head -n 20
  # 2. 核查同一业务单号(contextId)是否被重复创建了多个 taskId（识别无幂等重试放大）
  jq -r '[.contextId, .taskId, .status.state] | @tsv' a2a_audit.jsonl | sort | uniq -c | sort -rn | head -n 15
  # 3. 本地复现同步阻塞超时与 input-required 语义丢失故障演练
  python scripts/run-labs.py --node a2a-interop-protocol --mode bugs --no-record
  ```
- **④ 生产级修复方案与 CI 防回归门禁**：
  1. **架构解耦为真正异步 A2A**：耗时 P95 `> 15 s` 的合作方全部切换至 `message/stream`（SSE 心跳保活每 15 s 发 `: keepalive`）或 `tasks/pushNotificationConfig/set`（超 5 分钟长任务彻底断开 HTTP 连接改走异步 Webhook）；
  2. **强制幂等键与非阻塞受理**：服务端收到 `message/send` 必须在 **`< 100 ms`** 内把 `Task(submitted)` 写入持久化队列并立即返回，且对 `(tenant_id, idempotency_key)` 建唯一约束，把重试放大倍数从 `4.1×` 压回 **`1.0×`**；
  3. **CI 门禁**：压测流水线强制注入 `upstream_latency = 120 s` 与 `gateway_timeout = 5 s` 混沌故障，断言客户端走异步 `taskId` 轮询/回调完成率为 `100%` 且无重复创建任务。

#### 事故二：`TaskStore` 缺少终态守卫与数据库 CAS 乐观锁，导致迟到重试引发 `completed → working / canceled` 账务脑裂
- **① 事故现象与典型日志**：
  - 某企业级差旅 A2A 机票出票服务上线两周后，财务对账发现 **14 笔订单** 在航司 GDS 系统已经真实出票并扣款 `$18,400`，但在 A2A 平台总控侧状态竟显示为 **`canceled`**，甚至有 3 笔被上游编排器重新派单**双倍出票**！
  - `TaskStore` 审计表惊现诡异状态轨迹：
    ```text
    14:02:11.102  task=t-8821  state=working    msg="GDS ticketing committed PNR=XY91K"
    14:02:11.418  task=t-8821  state=completed  msg="Delivered ticket Artifact art-pnr-1"
    14:02:11.429  task=t-8821  state=canceled   msg="canceled by client (late timeout request)"  <-- 终态被晚到 11ms 的请求覆写!
    ```
- **② 底层根因传导链**：
  - 研发在 `tasks/cancel` 处理器里偷懒写了无条件更新 `UPDATE tasks SET state='canceled' WHERE id=?`（既未校验 `VALID_TRANSITIONS` 终态不可逆规则，也没加乐观锁版本号 `version`）。
  - 用户在出票最后一秒失去耐心点击取消，取消请求刚好与出票完成写库并发到达，`11 ms` 的时间差让晚到的取消覆盖了终态 `completed`，彻底破坏了分布式系统的单调终态不变量！
- **③ 一线诊断命令与核验指标**：
  ```bash
  # 扫描状态变迁历史表，揪出任何从终态(completed/failed/canceled/rejected)跳出的非法记录
  python -c "import json; rows=[json.loads(l) for l in open('task_transitions.jsonl')]; T={'completed','failed','canceled','rejected'}; bad=[r for r in rows if r['from_state'] in T]; print('ILLEGAL_TERMINAL_EXITS:', len(bad), bad[:5])"
  ```
- **④ 生产级修复方案与 CI 防回归门禁**：
  1. 在领域层 `A2ATaskStore.transition()` 硬编码 `VALID_TRANSITIONS` 且对终态出度置空，所有非法跃迁一律映射为 JSON-RPC `-32002`；
  2. 在数据库层强制使用单条原子 SQL CAS（`WHERE id=$1 AND version=$2 AND state NOT IN ('completed','failed','canceled','rejected')`），零竞态窗口；
  3. **CI 防回归门禁**：在并发混沌测试中对同一即将 `completed` 的 `taskId` 启动 `20` 个并发协程同时发 `tasks/cancel` 与重复 `message/send`，硬断言最终状态仍为 `completed`、已交付 `Artifact` 数量不变、且数据库 `illegal_terminal_exit_count == 0`！

#### 事故三：Push Notification Webhook 未做 SSRF 防护与 HMAC/JWKS 验签，遭遇云元数据探测与伪造完成态欺骗
- **① 事故现象与典型日志**：
  - 某 SaaS 厂商开放了多租户 A2A 托管平台，支持外部合作方通过 `tasks/pushNotificationConfig/set` 自定义异步回调地址。安全运营中心（SOC）在夜间捕获到两条 P0 级告警：
    ```text
    [EgressFirewall] CRITICAL src=a2a-worker-07 dst=169.254.169.254:80 path=/latest/meta-data/iam/security-credentials/a2a-prod-role
    [ClientAudit]    ALERT    task=t-pay-9012 marked COMPLETED by webhook from ip=185.220.xx.xx (not in partner CIDR), upstream tasks/get still WORKING!
    ```
- **② 底层根因传导链**：
  - **漏洞 A（服务端 SSRF）**：平台保存回调 `url` 时仅用正则校验 `url.startswith("https://")` 或 `http://`，攻击者注册了一个自有域名 `hook.attacker.test`，将其 DNS A 记录指向 AWS 实例元数据地址 `169.254.169.254`（以及内网 Redis/Admin 端口），随后触发一个 A2A 任务，让平台 Worker 乖乖把云主机 IAM 临时密钥请求了一遍！
  - **漏洞 B（客户端伪造回调）**：甲方接入端暴露的 `/webhooks/a2a` 没验证远端 `X-A2A-Signature` / JWKS 签名，攻击者猜出或嗅探到 `taskId` 后直接伪造一条 `{"state": "completed", "artifacts": [{"eligible": true}]}` POST 过去，骗过下游自动放款！
- **③ 一线诊断命令与核验指标**：
  ```bash
  # 1. 审计已注册的全部 Push Notification URL 是否解析到 RFC1918/Link-Local/Loopback 私网段
  python -c "import socket, ipaddress, json; [print(u, ip) for u in json.load(open('webhooks.json')) for ip in {r[4][0] for r in socket.getaddrinfo(u['host'], None)} if not ipaddress.ip_address(ip).is_global]"
  # 2. 检查网关是否拦截了缺签名或时间戳超过 300s 的回调请求
  grep -E "webhook_sig_missing|webhook_replay_rejected" webhook_gateway.log | tail -n 20
  ```
- **④ 生产级修复方案与 CI 防回归门禁**：
  1. **出向防 SSRF 三件套**：注册时强制 Challenge-Response `validationToken` 验证；派发流量必须经独立无内网路由的 Egress Proxy，强制 **DNS 预解析校验 `ip.is_global == True`** 并锁定连接 IP、禁止 HTTP 重定向、关闭云主机 IMDSv1（强制 IMDSv2 hop-limit=1）；
  2. **入向防伪造三件套**：强制校验远端 **HMAC-SHA256 / JWKS 非对称 JWT 签名**（`hmac.compare_digest` 常数时间比对）+ `±300 s` 时间戳防重放 + `jti` 幂等去重；并且高价值终态动作一律回源调一次 `tasks/get` 二次核验！
  3. **CI 门禁**：红队安全测试注入 `http://169.254.169.254`、`http://127.0.0.1`、篡改 1 字节的伪造签名与过期 600 s 的重放包，要求 **100% 硬拦截（ASR == 0%）**！

---

## 3. 工程实战与渐进式生产代码（脆弱同步封装 vs 生产级 A2A 异步 FSM + SSE + 安全 Webhook）

下面是一套纯 Python stdlib、零外部依赖的生产级可运行代码，完整演示并量化对比 **脆弱同步封装（Naive Sync Wrapper）** 与 **生产级 A2A 异步引擎**，涵盖：
1. **Agent Card 校验与能力/模态动态路由发现**；
2. **带 CAS 乐观锁版本号、终态不可逆守卫、`Idempotency-Key` 去重与流式 `Artifact` 追加的持久化风格 `ProductionA2ATaskStore`**；
3. **支持多轮 `input-required` 恢复与 SSE 事件流生成的 `ProductionA2AServer`**；
4. **防 SSRF（IP 全局单播校验）+ HMAC-SHA256 常数时间防重放验签的 `SecureWebhookGuard`**；
5. **端到端对比基准测试**：同场实测长时任务网关存活率、重试幂等放大倍数、并发终态防僵尸复活率、以及 SSRF / 伪造 Webhook 拦截率！

```python
"""生产级 A2A 跨智能体互操作实战：
Agent Card 发现 + CAS 终态不可逆 TaskStore + SSE 流式引擎 + 防 SSRF/HMAC Webhook 对比基准。
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import ipaddress
import json
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

TERMINAL_STATES: frozenset[str] = frozenset({"completed", "failed", "canceled", "rejected"})

VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "submitted": frozenset({"working", "canceled", "rejected", "failed"}),
    "working": frozenset({"input-required", "auth-required", "completed", "failed", "canceled"}),
    "input-required": frozenset({"working", "canceled", "failed"}),
    "auth-required": frozenset({"working", "canceled", "failed"}),
}

VALID_PART_KINDS: frozenset[str] = frozenset({"text", "file", "data"})


# ============================================================================
# 1. Agent Card 规范校验与动态能力发现
# ============================================================================
def validate_agent_card(card: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in ("name", "url", "version"):
        if not isinstance(card.get(k), str) or not card[k].strip():
            errs.append(f"missing/invalid {k}")
    if isinstance(card.get("url"), str) and not card["url"].startswith(("http://", "https://")):
        errs.append("url must start with http:// or https://")
    skills = card.get("skills")
    if not isinstance(skills, list) or not skills:
        errs.append("skills must be non-empty list")
    else:
        for idx, s in enumerate(skills):
            if not isinstance(s, dict) or not s.get("id") or not s.get("name") or not s.get("tags"):
                errs.append(f"skills[{idx}] invalid")
    return errs


def discover_agents(
    cards: list[dict[str, Any]],
    tag: str,
    require_streaming: bool = True,
    required_input_mode: str | None = None,
) -> list[dict[str, Any]]:
    want = tag.strip().lower()
    out: list[dict[str, Any]] = []
    for c in cards:
        if validate_agent_card(c):
            continue
        if require_streaming and c.get("capabilities", {}).get("streaming") is not True:
            continue
        default_modes = c.get("defaultInputModes", [])
        for s in c["skills"]:
            tags = {str(t).strip().lower() for t in s["tags"]}
            modes = s.get("inputModes", default_modes)
            if want in tags and (required_input_mode is None or required_input_mode in modes):
                out.append(c)
                break
    return sorted(out, key=lambda x: x["name"])


# ============================================================================
# 2. 生产级 TaskStore（CAS 乐观锁 + 终态不可逆 + Idempotency + 流式 Artifact）
# ============================================================================
class ProductionA2ATaskStore:
    def __init__(self) -> None:
        self._tasks: dict[str, dict[str, Any]] = {}
        self._idem_cache: dict[str, tuple[str, str]] = {}  # idem_key -> (payload_hash, task_id)

    @staticmethod
    def _payload_digest(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def check_idempotency(self, idem_key: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        digest = self._payload_digest(payload)
        hit = self._idem_cache.get(idem_key)
        if hit is None:
            return None
        cached_digest, task_id = hit
        if cached_digest != digest:
            raise ValueError("idempotency_conflict: same key reused with different payload")
        return copy.deepcopy(self._tasks[task_id])

    def record_idempotency(self, idem_key: str, payload: dict[str, Any], task_id: str) -> None:
        self._idem_cache[idem_key] = (self._payload_digest(payload), task_id)

    def create_task(self, task_id: str, context_id: str, initial_msg: dict[str, Any]) -> dict[str, Any]:
        if task_id in self._tasks:
            raise ValueError(f"duplicate task_id: {task_id}")
        status = {"state": "submitted", "message": None}
        task = {
            "id": task_id,
            "contextId": context_id,
            "version": 1,
            "status": status,
            "history": [copy.deepcopy(initial_msg)],
            "state_history": [dict(status)],
            "artifacts": [],
        }
        self._tasks[task_id] = task
        return task

    def get_task(self, task_id: str) -> dict[str, Any]:
        if task_id not in self._tasks:
            raise KeyError(f"unknown task_id: {task_id}")
        return self._tasks[task_id]

    def transition_cas(
        self,
        task_id: str,
        new_state: str,
        expected_version: int,
        status_message: str | None = None,
    ) -> dict[str, Any]:
        task = self.get_task(task_id)
        cur = task["status"]["state"]
        if cur in TERMINAL_STATES:
            raise ValueError(f"terminal_immutable: cannot exit terminal state {cur}")
        if task["version"] != expected_version:
            raise ValueError(f"cas_version_conflict: expected v{expected_version}, actual v{task['version']}")
        if new_state not in VALID_TRANSITIONS.get(cur, frozenset()):
            raise ValueError(f"illegal_transition: {cur} -> {new_state}")
        task["version"] += 1
        status = {"state": new_state, "message": status_message}
        task["status"] = status
        task["state_history"].append(dict(status))
        return task

    def add_artifact(
        self,
        task_id: str,
        artifact_id: str,
        parts: list[dict[str, Any]],
        append: bool = False,
        last_chunk: bool = True,
    ) -> dict[str, Any]:
        task = self.get_task(task_id)
        if task["status"]["state"] in TERMINAL_STATES:
            raise ValueError(f"cannot mutate artifacts in terminal state {task['status']['state']}")
        if not parts or any(p.get("kind") not in VALID_PART_KINDS for p in parts):
            raise ValueError("invalid multimodal parts")
        if append:
            for art in task["artifacts"]:
                if art["artifactId"] == artifact_id:
                    art["parts"].extend(copy.deepcopy(parts))
                    art["lastChunk"] = last_chunk
                    return art
        art = {"artifactId": artifact_id, "parts": copy.deepcopy(parts), "lastChunk": last_chunk}
        task["artifacts"].append(art)
        return art


# ============================================================================
# 3. 安全 Webhook 派发与校验（防 SSRF + HMAC-SHA256 + 时间窗防重放）
# ============================================================================
class SecureWebhookGuard:
    def __init__(self, secret: str, max_skew_s: int = 300) -> None:
        self._secret = secret.encode("utf-8")
        self._max_skew_s = max_skew_s
        self._seen_jti: set[str] = set()

    @staticmethod
    def validate_webhook_url(url: str, resolved_ips: list[str]) -> tuple[bool, str]:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            return False, "webhook_requires_https"
        if not parsed.hostname or not resolved_ips:
            return False, "webhook_dns_missing"
        for ip_str in resolved_ips:
            ip = ipaddress.ip_address(ip_str)
            if not ip.is_global:
                return False, f"ssrf_blocked_non_global_ip:{ip_str}"
        return True, "ok"

    def sign(self, raw_body: bytes, ts: int, jti: str) -> str:
        msg = f"{ts}.{jti}.".encode("utf-8") + raw_body
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify(self, raw_body: bytes, ts: int, jti: str, signature: str, now: int) -> tuple[bool, str]:
        if abs(now - ts) > self._max_skew_s:
            return False, "replay_window_exceeded"
        if jti in self._seen_jti:
            return False, "duplicate_jti_replay"
        expected = self.sign(raw_body, ts, jti)
        if not hmac.compare_digest(expected, signature):
            return False, "invalid_hmac_signature"
        self._seen_jti.add(jti)
        return True, "verified"


# ============================================================================
# 4. 支持 SSE 事件流与多轮 input-required 续跑的 A2A 服务器
# ============================================================================
class ProductionA2AServer:
    def __init__(self, card: dict[str, Any], handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]) -> None:
        self.card = card
        self.handler = handler
        self.store = ProductionA2ATaskStore()
        self.exec_count = 0

    def stream_message(self, req: dict[str, Any]) -> Iterator[dict[str, Any]]:
        params = req["params"]
        tid, cid, msg = params["taskId"], params["contextId"], params["message"]
        idem_key = params.get("idempotencyKey")

        if idem_key:
            cached = self.store.check_idempotency(idem_key, params)
            if cached is not None:
                yield {"event": "status-update", "taskId": tid, "state": cached["status"]["state"], "deduped": True, "final": True}
                return

        try:
            task = self.store.get_task(tid)
            if task["status"]["state"] != "input-required":
                yield {"event": "error", "code": -32002, "message": f"cannot resume from {task['status']['state']}"}
                return
            task["history"].append(copy.deepcopy(msg))
        except KeyError:
            task = self.store.create_task(tid, cid, msg)
            yield {"event": "status-update", "taskId": tid, "state": "submitted", "final": False}

        task = self.store.transition_cas(tid, "working", expected_version=task["version"], status_message="processing")
        yield {"event": "status-update", "taskId": tid, "state": "working", "final": False}

        self.exec_count += 1
        outcome = self.handler(task, msg)
        for art in outcome.get("artifacts", []):
            self.store.add_artifact(
                tid,
                art["artifactId"],
                art["parts"],
                append=bool(art.get("append", False)),
                last_chunk=bool(art.get("lastChunk", True)),
            )
            yield {"event": "artifact-update", "taskId": tid, "artifactId": art["artifactId"], "append": bool(art.get("append", False)), "lastChunk": bool(art.get("lastChunk", True))}

        task = self.store.transition_cas(tid, outcome["state"], expected_version=task["version"], status_message=outcome.get("status_message"))
        if idem_key:
            self.store.record_idempotency(idem_key, params, tid)
        yield {"event": "status-update", "taskId": tid, "state": task["status"]["state"], "final": True}

    def cancel_task(self, task_id: str) -> dict[str, Any]:
        try:
            t = self.store.get_task(task_id)
            updated = self.store.transition_cas(task_id, "canceled", expected_version=t["version"], status_message="canceled by client")
            return {"ok": True, "state": updated["status"]["state"]}
        except KeyError:
            return {"ok": False, "code": -32001, "error": "task_not_found"}
        except ValueError as exc:
            return {"ok": False, "code": -32002, "error": str(exc)}


# ============================================================================
# 5. 端到端量化对比基准（脆弱同步基线 vs 生产级 A2A 协议栈）
# ============================================================================
def run_benchmark() -> None:
    visa_card = {
        "name": "PartnerGlobalVisaAgent",
        "url": "https://visa-agent.partner.io/a2a/rpc",
        "version": "2.4.0",
        "capabilities": {"streaming": True, "pushNotifications": True},
        "defaultInputModes": ["text/plain", "application/json"],
        "skills": [{"id": "jp-visa", "name": "Japan Visa", "tags": ["visa", "japan"], "inputModes": ["application/json", "application/pdf"]}],
    }
    plain_card = {
        "name": "LegacyTextOnlyAgent",
        "url": "https://legacy.partner.io/a2a",
        "version": "1.0.0",
        "capabilities": {"streaming": False},
        "defaultInputModes": ["text/plain"],
        "skills": [{"id": "jp-visa-old", "name": "Old Visa", "tags": ["visa"]}],
    }

    matched = discover_agents([visa_card, plain_card], tag="visa", require_streaming=True, required_input_mode="application/pdf")
    print(f"[Discovery] 候选={2} -> 命中支持流式+PDF={len(matched)} ({[c['name'] for c in matched]})")

    # 业务处理器：第 1 轮缺 passport 文件挂起 input-required；补交后分 2 块交付 Artifact 并 completed
    def visa_handler(task: dict[str, Any], _msg: dict[str, Any]) -> dict[str, Any]:
        has_pdf = any(p.get("kind") == "file" for m in task["history"] for p in m.get("parts", []))
        if not has_pdf:
            return {"state": "input-required", "status_message": "need passport PDF"}
        return {
            "state": "completed",
            "status_message": "approved",
            "artifacts": [
                {"artifactId": "visa-v1", "append": False, "lastChunk": False, "parts": [{"kind": "data", "data": {"eligible": True}}]},
                {"artifactId": "visa-v1", "append": True, "lastChunk": True, "parts": [{"kind": "file", "file": {"uri": "https://vault.partner.io/visa.pdf", "mimeType": "application/pdf"}}]},
            ],
        }

    # --- A. 模拟脆弱同步 MCP/HTTP 包装器（60s 网关超时 + 无幂等 3 次重试 + 无终态保护）---
    task_duration_s, gw_timeout_s = 240, 60
    naive_attempts = 4 if task_duration_s > gw_timeout_s else 1
    naive_success = 0 if task_duration_s > gw_timeout_s else 1
    naive_zombie_corrupted = True  # 晚到 cancel 直接覆写 completed

    # --- B. 生产级 A2A 服务器实战 ---
    srv = ProductionA2AServer(visa_card, visa_handler)
    req1 = {"params": {"taskId": "t-089", "contextId": "ctx-77", "idempotencyKey": "k-1", "message": {"role": "user", "parts": [{"kind": "data", "data": {"dest": "JP"}}]}}}
    turn1_events = list(srv.stream_message(req1))
    turn1_retry_events = list(srv.stream_message(req1))  # 模拟网络抖动重复提交相同 Idempotency-Key!

    req2 = {"params": {"taskId": "t-089", "contextId": "ctx-77", "idempotencyKey": "k-2", "message": {"role": "user", "parts": [{"kind": "file", "file": {"uri": "https://vault.acme.com/p.pdf", "mimeType": "application/pdf"}}]}}}
    turn2_events = list(srv.stream_message(req2))
    late_cancel = srv.cancel_task("t-089")  # 终态后迟到的 cancel 请求!

    # --- C. Webhook 防 SSRF 与 HMAC 防伪造验证 ---
    wh = SecureWebhookGuard(secret="prod-shared-secret-2026")
    now_ts = int(time.time())
    ssrf_ok, ssrf_reason = wh.validate_webhook_url("https://hook.evil.test/cb", ["169.254.169.254"])
    good_url_ok, _ = wh.validate_webhook_url("https://hooks.acme.com/a2a", ["93.184.216.34"])
    body = b'{"taskId":"t-089","state":"completed"}'
    sig = wh.sign(body, now_ts, "jti-001")
    sig_ok, _ = wh.verify(body, now_ts, "jti-001", sig, now_ts + 5)
    replay_ok, replay_reason = wh.verify(body, now_ts, "jti-001", sig, now_ts + 10)
    forged_ok, forged_reason = wh.verify(body, now_ts, "jti-002", "0" * 64, now_ts + 5)

    final_task = srv.store.get_task("t-089")
    print(f"[Naive Sync] 240s任务存活={naive_success}/1 | 重试放大={naive_attempts}x | 终态遭篡改={naive_zombie_corrupted}")
    print(
        f"[Prod  A2A ] Turn1={turn1_events[-1]['state']} | 重复提交去重={turn1_retry_events[0].get('deduped')} (实际执行={srv.exec_count}次) | "
        f"Turn2={turn2_events[-1]['state']} | Artifact块合并={len(final_task['artifacts'][0]['parts'])} parts | "
        f"终态迟到Cancel拦截={not late_cancel['ok']} ({late_cancel.get('code')})"
    )
    print(
        f"[WebhookSec] SSRF拦截={not ssrf_ok} ({ssrf_reason}) | 合法URL={good_url_ok} | "
        f"合法验签={sig_ok} | 重放拦截={not replay_ok} ({replay_reason}) | 伪造拦截={not forged_ok} ({forged_reason})"
    )


if __name__ == "__main__":
    run_benchmark()
```

#### 预期量化输出对照表

| 评测维度 | 脆弱同步封装（Naive Sync Wrapper） | 生产级 A2A 异步协议栈（本节代码） | 工程改善幅度 |
| :--- | :---: | :---: | :--- |
| **240 s 长任务在 60 s 网关下的存活率** | `0%`（必然触发 `504 Gateway Timeout`） | **`100%`**（`< 50 ms` 受理落盘 + SSE/Webhook 异步解耦） | 彻底消除网关超时 |
| **网络抖动重试的下游执行放大倍数** | `4.0×`（4 次重复烧算力/重复扣费） | **`1.0×`**（`Idempotency-Key` 精准命中 `deduped=True`） | 消除 `75%` 冗余成本与双写事故 |
| **缺件多轮澄清（`input-required`）支持** | 不支持（直接报错或丢上下文重来） | **原生支持**（同一 `taskId` 跨小时零占用挂起恢复） | 挂起期连接/算力占用归零 |
| **终态后晚到 `tasks/cancel` 防护** | 被覆写为 `canceled`（账务脑裂） | **硬拦截 `-32002`**（CAS 版本锁 + 终态不可逆） | `0` 僵尸状态复活 |
| **Webhook SSRF（`169.254.169.254`）与伪造签名** | 全部放行（云密钥泄露 + 伪造完成态） | **100% 拦截**（非公网 IP 阻断 + HMAC 常数时间 + `jti` 防重放） | `ASR == 0%` |

#### 生产上线前 8 项 A2A 工程硬核自检 Checklist
1. **双路径名片与脱敏**：公开暴露 `/.well-known/agent-card.json`（兼容 `.well-known/agent.json` 301），且高敏技能严格迁入 `agent/authenticatedExtendedCard`。
2. **身份与 OBO 透传**：跨组织入口启用 HTTPS/TLS 1.3 + OAuth 2.0 / mTLS；涉及终端用户资源访问时强制 RFC 8693 OBO 令牌透传并严格校验 `aud` 与最小 `scope`。
3. **CAS 持久化状态机**：禁止把 `TaskStore` 放在单机内存字典中；生产库使用乐观锁版本号 `version` 与 `state NOT IN TERMINAL_STATES` 原子防并发覆写。
4. **全链路幂等键**：所有 `message/send` 与 `message/stream` 强制要求 `Idempotency-Key`（或唯一 `messageId`），对同 Key 异载荷返回明确冲突错误。
5. **大文件 URI 强约束**：网关硬限制 inline Base64 `FilePart` 上限（如 `<= 256 KB`），超限一律走短效 Pre-signed URI + SHA-256 摘要校验。
6. **SSE 心跳与断线续订**：流式连接每 `15–25 s` 发 SSE 注释心跳防中间代理强断，且服务端保留有界事件回放环支持 `Last-Event-ID` + `tasks/resubscribe`。
7. **Webhook 零信任双向锁**：出向强制 Challenge 验证 + DNS 固定防 SSRF + 禁重定向；入向强制 HMAC-SHA256 / JWKS 签名 + `±300 s` 时间窗 + `jti` 去重。
8. **可观测性与 DLQ 兜底**：全链路透传 W3C `traceparent` 追踪跨企业 `taskId` 延迟；超过重试预算的毒丸任务入 DLQ 并推送值班告警。

---

## 4. 融通精讲：开放规范 × 标杆源码逐行解剖 × 论文合流

### 4.1 多源知识融通与跨智能体框架对比矩阵

将 **`a2aproject/A2A` (`a2a-python`)**、**`google/adk-python`**、**`openai/openai-agents-python`** 以及 **LangGraph Platform / Anthropic MCP** 横向对照，一眼看透**进程内编排**与**跨边界互操作协议**的架构分水岭：

| 标杆实现 | 核心源码模块路径 | 协作拓扑与耦合度 | 长时异步与多轮状态能力 | 适用架构边界 |
| :--- | :--- | :--- | :--- | :--- |
| **`a2aproject/A2A` (`a2a-python`)** | `src/a2a/types.py`、`src/a2a/server/request_handlers/default_request_handler.py`、`src/a2a/server/tasks/task_store.py` | **跨进程 / 跨语言 / 跨组织极松耦合**（JSON-RPC 2.0 + SSE + Webhook） | 一等公民异步 `Task` FSM、`input-required` / `auth-required`、增量 `Artifact` 分块与 `tasks/resubscribe` | 企业跨部门 Agent 网格、第三方合作方 SaaS Agent 互联、分钟~天级异步外包协作 |
| **`google/adk-python`** | `src/google/adk/a2a/utils/agent_to_a2a.py`（`to_a2a()`）、`src/google/adk/agents/remote_a2a_agent.py`（`RemoteA2aAgent`） | **双模混合：进程内高速编排 + 一键 A2A 网关化** | 内部用 `Session`/`Event` 驱动，对外通过 `to_a2a()` 自动生成 Agent Card 并将事件流映射为标准 A2A Task | 既需要团队内毫秒级编排，又需要对外标准发布或透明调用异构远端 Agent 的平台 |
| **`openai/openai-agents-python`** | `src/agents/handoffs.py`、`src/agents/run.py`、`src/agents/agent.py`（`as_tool()`） | **单进程同信任域紧耦合**（共享 `RunContextWrapper` 与完整对话历史） | 同步/协程 `Runner.run()` 控制权移交（Handoff）或把子 Agent 封装成 Function Tool | 同一团队、同一 Python 进程内延迟极敏感的多角色流水线（如客服分诊 → 退款专员） |
| **Anthropic MCP SDK** | `src/mcp/server/session.py`、`src/mcp/types.py` | **纵向解耦（Agent ↔ Tool/Data）** | 偏短时工具调用与资源读取，天然与 A2A 正交组合 | 为任意本地或远端 Agent 提供统一工具、数据库与知识库接入层 |

---

### 4.2 标杆开源项目源码逐行解剖（数据结构 + 核心逻辑批注）

#### 1. `a2aproject/a2a-python`（官方参考服务端内核解剖）
精读 `a2a-python` 的核心设计，最值得吸收的是**传输协议层、任务存储层与智能体业务层的三层彻底解耦**：
- **核心路径**：
  - `src/a2a/types.py`：Pydantic v2 定义的完整协议强类型契约（`AgentCard`、`AgentSkill`、`Task`、`TaskState`、`Message`、`TextPart`/`FilePart`/`DataPart`、`Artifact`、`TaskStatusUpdateEvent`、`TaskArtifactUpdateEvent`）；
  - `src/a2a/server/agent_execution/agent_executor.py`：极简抽象基类 `AgentExecutor`，仅暴露两个异步方法 `execute(context: RequestContext, event_queue: EventQueue)` 与 `cancel(context: RequestContext, event_queue: EventQueue)`；
  - `src/a2a/server/request_handlers/default_request_handler.py` & `src/a2a/server/tasks/result_aggregator.py` + `task_updater.py`：协议引擎真正的心脏！

```python
# a2aproject/a2a-python 核心执行管线逐行解剖（精简还原架构骨架）：
#
# 1. 业务开发者只需编写 AgentExecutor，完全不感知客户端是用同步 message/send 还是流式 message/stream!
class VisaAgentExecutor:
    async def execute(self, context, event_queue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.start_work()                             # 推入 EventQueue: TaskStatusUpdateEvent(working)
        if not context.has_passport_file():
            await updater.requires_input(message=...)          # 推入: input-required (final=True), 释放队列!
            return
        await updater.add_artifact(parts=[...], artifact_id="visa-v1", append=False, last_chunk=False)
        await updater.add_artifact(parts=[...], artifact_id="visa-v1", append=True,  last_chunk=True)
        await updater.complete()                               # 推入: completed (final=True)

# 2. DefaultRequestHandler + QueueManager + ResultAggregator 统一桥接流式与非流式客户端:
#    - 收到 message/send (非流式): 后台消费 EventQueue, 用 ResultAggregator 边聚合 TaskManager.process(event)
#      持久化到 TaskStore (PostgreSQL/SQLAlchemy), 直到遇到 final=True 或阻塞截止, 返回完整 Task 快照!
#    - 收到 message/stream (SSE): 同一条 EventQueue 被封装成 AsyncIterator, 每产生一条事件就同步落盘 TaskStore
#      并立即 yield 成 SSE 帧推给客户端; 客户端断线后 QueueManager 保留该 task_id 订阅点支持 tasks/resubscribe!
#    - 收到 tasks/cancel: 先检查 TaskStore 当前状态不在 TERMINAL_STATES, 再调用 agent_executor.cancel()
#      通知后台推理协程安全中止并持久化 canceled 终态!
```
- **架构神来之笔**：通过把 **`EventQueue`（事件队列）** 插在 `AgentExecutor` 与 `DefaultRequestHandler` 之间，同一份智能体业务逻辑**零改代码即可同时服务短连接轮询、SSE 实时流式订阅与 Webhook 离线推送三类异构客户端**，且 `TaskManager` 成为写入 `TaskStore` 的唯一有序通道，避免多协程乱写状态！

#### 2. `google/adk-python`（`RemoteA2aAgent` 透明代理与 `to_a2a()` 一键暴露）
- **核心路径**：`src/google/adk/agents/remote_a2a_agent.py`、`src/google/adk/a2a/executor/a2a_agent_executor.py`、`src/google/adk/a2a/converters/`（`event_converter.py`、`part_converter.py`）。
- **核心工程洞察**：
  1. **发布端（`to_a2a(root_agent, port=8001)`）**：自动扫描本地 ADK Agent 的名称、描述与子技能生成标准 `/.well-known/agent-card.json`，用 Starlette ASGI 挂起 JSON-RPC + SSE 端点，并用 `A2aAgentExecutor` 将 ADK 内部 `Runner.run_async()` 吐出的 `Event` 实时翻译成标准 `TaskStatusUpdateEvent` / `TaskArtifactUpdateEvent`。
  2. **消费端（`RemoteA2aAgent(name="partner_visa", agent_card="https://.../agent-card.json")`）**：在上层父编排器眼里，`RemoteA2aAgent` 与本地 `LlmAgent` 继承自同一个 `BaseAgent` 接口！调用时自动懒加载远端名片、把父级 `InvocationContext` 转译为标准 A2A `Message`（剥离本地私有内部状态，只传最小必要信息！）、发起 RPC/SSE，再把远端返回的 `Artifact` 映射回父级会话事件——**实现了“部署拓扑（本地子模块 vs 跨公司远端服务）对上层编排逻辑 100% 透明”**！

#### 3. `openai/openai-agents-python`（Handoff vs `as_tool()` vs A2A 选型边界）
- **核心路径**：`src/agents/handoffs.py`、`src/agents/agent.py`。
- **关键取舍对比**：
  - **`handoff(target_agent)`**：把整段完整对话历史与控制权整体移交，延迟 `< 0.1 ms`，但要求双方在同一 Python 进程、同一信任域且共享全量上下文；
  - **`agent.as_tool()`**：把子 Agent 包装成受控同步函数工具，父 Agent 保留控制权，适合单轮 `< 20 s` 的本地黑盒封装，但缺乏异步 `taskId`、无法中途 `input-required`；
  - **跨出进程/语言/公司安全边界后，A2A 是唯一标准化终极方案**。

---

### 4.3 经典与前沿规范/论文精要与本地复现桥梁

#### 规范一：*Agent2Agent (A2A) Open Protocol Specification*（Google & Linux Foundation A2A Project, 2025, v0.2 → v0.3）
- **核心贡献与设计哲学**：联合 50+ 企业级技术伙伴（Atlassian、Box、LangChain、MongoDB、PayPal、Salesforce、SAP、ServiceNow 等）并捐赠至 Linux Foundation 托管，确立了跨智能体互操作的五大设计原则：**① Embrace Agentic Capabilities**（尊重黑盒自主规划而非强行工具化）；**② Build on Existing Standards**（HTTP、JSON-RPC 2.0、SSE、RFC 8615 `.well-known`、OpenAPI `securitySchemes`、IANA MIME）；**③ Secure by Default**（默认支持企业级 OAuth 2.0 / OIDC / mTLS 与鉴权扩展卡）；**④ Support Long-Running Tasks**（异步 `Task` FSM + `input-required` + Push Webhooks）；**⑤ Modality Agnostic**（统一 `TextPart`/`FilePart`/`DataPart`）。
- **本地复现桥梁**：完成本节 `./labs/exercise.py` 的 `validate_agent_card`、`discover_matching_agents`、`A2ATaskStore` 与 `A2AJsonRpcServer` 并全部转绿后，把第 3 节的 `SecureWebhookGuard` 与 CAS 版本锁叠加进去，启动两个本地端口（8001/8002）实测跨进程 JSON-RPC 发现与多轮 `input-required` 恢复！

#### 架构范式二：*MCP × A2A Dual-Protocol Enterprise Interoperability Architecture*（Anthropic MCP + Linux Foundation A2A 协同实践, 2025）
- **核心洞察**：系统澄清了工业界早期关于“MCP vs A2A”的路线之争——在真实大型企业架构中，**单一协议无法同时满足纵向原子数据接入与横向跨组织自主协作**。采用 **MCP 管内（工具/数据库/向量检索）+ A2A 管外（跨团队/跨公司 Agent 网格）** 的正交双协议分层后，工具安全治理（参考 [`agent-security-redteam`](/notes/02-agent-infra-advanced/agent-security-redteam/) 的 SHA-256 Schema Pinning）与智能体协作治理（Agent Card 发现 + OBO 身份传播 + Task FSM 审计）各司其职、互不污染。
- **本地复现桥梁**：将你在 [`mcp-protocol`](/notes/01-agent-infra-basics/mcp-protocol/) 写好的最小 MCP Server 挂载到本节 `A2AJsonRpcServer` 的 `handler` 内部作为私有后端工具，亲手跑通一次 **“Client Agent —(A2A)→ Remote Agent —(私有 MCP)→ 本地数据库”** 的双协议闭环！

#### 论文三：*A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, and ANP*（Yang et al., `arXiv:2505.02279`, 2025） & *Designing Data-Intensive Applications*（Kleppmann, Ch. 8–9）
- **核心洞见**：该综述横向剖析了 2025 年四大智能体互操作协议（MCP 工具层、IBM ACP 本地 REST 通信、Google/LF A2A 企业级任务网格、ANP 去中心化 DID 开放网络）在发现机制、安全模型与状态管理上的演进路径，指出 A2A 在**有状态长时任务机与企业级安全互操作**维度具备最强工程落地性；而分布式经典 *DDIA* 第 8–9 章关于<strong>不可靠网络、时钟漂移、幂等键、线性化 CAS 状态跃迁与租约（Lease）</strong>的第一性原理，正是打造永不脑裂的 A2A `TaskStore` 的理论基石。
- **本地复现桥梁**：结合 [`durable-execution`](/notes/02-agent-infra-advanced/durable-execution/) 的持久化检查点思想，为本节 `A2ATaskStore` 接入 SQLite WAL 落盘与并发多进程 CAS 压力测试，验证进程 `SIGKILL` 强杀重启后 `input-required` 任务依然 100% 可续跑！

---

### 4.4 融通溯源速查与跨节点知识网

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开放协议规范 | **A2A Protocol Spec v0.3.0**（Linux Foundation / Google） | `/.well-known/agent-card.json`、异步 `Task` FSM、`message/send` & `message/stream`、多模态 `Part`/`Artifact`、Webhook 规范 | [a2a-protocol.org/v0.3.0/specification](https://a2a-protocol.org/v0.3.0/specification/) |
| 官方参考源码 | **`a2aproject/a2a-python`** | `AgentExecutor` × `EventQueue` × `DefaultRequestHandler` × `TaskStore` 三层解耦与终态取消传播 | [GitHub: a2aproject/a2a-python](https://github.com/a2aproject/a2a-python) |
| 混合编排框架 | **`google/adk-python`** & **`openai/openai-agents-python`** | `to_a2a()` / `RemoteA2aAgent` 透明代理 vs 进程内 `handoff()` / `as_tool()` 选型边界 | [GitHub: google/adk-python](https://github.com/google/adk-python) · [openai-agents-python](https://github.com/openai/openai-agents-python) |
| 协议综述论文 | **Survey of Agent Interoperability Protocols** (`arXiv:2505.02279`, 2025) | MCP / ACP / A2A / ANP 四维对比、企业安全发现与长时任务协议演进 | [arXiv:2505.02279](https://arxiv.org/abs/2505.02279) |
| 跨节点衔接 | 上下游分布式智能体基建闭环 | 纵向工具总线、进程内编排、持久化执行恢复、出口权限网关、全链路安全与分布式 OTel 追踪 | [`mcp-protocol`](/notes/01-agent-infra-basics/mcp-protocol/) · [`multi-agent-orch`](/notes/02-agent-infra-advanced/multi-agent-orch/) · [`durable-execution`](/notes/02-agent-infra-advanced/durable-execution/) · [`tool-gateway`](/notes/01-agent-infra-basics/tool-gateway/) · [`agent-security-redteam`](/notes/02-agent-infra-advanced/agent-security-redteam/) · [`otel-tracing`](/notes/02-agent-infra-advanced/otel-tracing/) |

---

## 5. 知识掌握清单
**L1 · 协议定位、能力发现与版本映射**
- [ ] 能从第一性原理清晰阐述 A2A（横向不透明 Agent↔Agent）与 MCP（纵向透明 Agent↔Tool）的正交分工，并画出双协议共存的企业拓扑图
- [ ] 熟悉 `/.well-known/agent-card.json`（及 v0.2 `/.well-known/agent.json`）的核心 Schema（`skills`、`capabilities`、`defaultInputModes`/`inputModes`、`securitySchemes`）及多条件动态发现筛选逻辑
- [ ] 讲清公开 Agent Card 与鉴权后扩展名片（`agent/authenticatedExtendedCard`）的职责隔离，以及 OAuth 2.0 / mTLS / RFC 8693 OBO 身份透传如何消除 Confused Deputy 越权

**L2 · 异步状态机、多模态传输与安全工程**
- [ ] 熟记 A2A `Task` 有限状态机的全部 8 个状态与合法转移边，理解为何四大终态（`completed`/`failed`/`canceled`/`rejected`）必须严格满足单调不可逆不变量
- [ ] 掌握通过 `Idempotency-Key` 幂等去重 + 数据库乐观锁 CAS（`version`）防止重试风暴与终态“僵尸复活”脑裂
- [ ] 熟练推导 `input-required` / `auth-required` 挂起与携同一 `taskId` 跨小时恢复的完整 5 帧线级协议流
- [ ] 掌握多模态 `Part`（`TextPart`/`FilePart`/`DataPart`）及 `FilePart` 预签名 URI vs inline Base64（+33% 膨胀）的选型边界，以及流式 `Artifact` 分块拼装（`artifactId` + `append=True` + `lastChunk=True`）
- [ ] 掌握 Push Notification Webhook 的双向安全铁律：出向 Challenge 校验 + DNS 固定防 SSRF；入向 HMAC-SHA256 / JWKS 验签 + 时间窗 + `jti` 去重
- [ ] 完成 `./labs/exercise.py` 全部 5 项单测转绿，并跑通 `--mode bugs` 亲眼复现终态僵尸复活与同步阻塞超时事故

**L3 · 源码架构、排障与 Staff 级系统设计**
- [ ] 能按延迟、长时挂起与信任域边界，在进程内 Handoff、MCP Tool、gRPC 微服务与 A2A（SSE vs Webhook）之间做出精准量化选型
- [ ] 深入理解 `a2a-python` 通过 `EventQueue` 解耦 `AgentExecutor` 与传输层，以及 `google/adk-python` `RemoteA2aAgent` 实现部署拓扑透明的设计精髓
- [ ] 具备独立定位 A2A 生产事故（504 重试放大、CAS 并发终态覆写、Webhook SSRF/伪造）并建立 CI 防回归门禁的能力

---

## 6. 红灯驱动动手 Kata 与进阶挑战
### 6.1 内置 Red→Green Kata 操作与设计契约（Tier 0 纯 Python stdlib）

1. **先看红灯**：运行 `python scripts/run-labs.py --node a2a-interop-protocol`，确认 5 项单元测试初始为 `[TODO]` 红灯状态。
2. **打开 `./labs/exercise.py`，严格按以下边界契约依次实现 4 大核心组件**：
   - **`validate_agent_card(card)`**：
     - 非 `dict` 直接返回错误列表；`name`、`url`、`version` 必须为非空去除空白字符串；`url` 必须以 `http://` 或 `https://` 开头；
     - `capabilities` 若存在必须是 `dict`；`skills` 必须为非空列表，且每条 skill 均含非空字符串 `id`、`name` 及由非空字符串组成的非空列表 `tags`；返回错误字符串列表（空列表代表合法）。
   - **`discover_matching_agents(cards, required_tag, require_streaming=False, required_input_mode=None)`**：
     - 自动跳过未通过 `validate_agent_card` 的脏名片；若 `require_streaming=True` 则硬要求 `card.get("capabilities", {}).get("streaming") is True`；
     - 至少有一项 skill 大小写不敏感命中 `required_tag`，且当指定 `required_input_mode` 时，该 skill 的 `inputModes`（缺省回退至 `card.get("defaultInputModes", [])`）包含该 MIME 类型；最终结果按 `card["name"]` 升序排列。
   - **`A2ATaskStore`（`create_task` / `get_task` / `transition` / `add_artifact`）**：
     - `create_task`：初始状态为 `submitted`，同步初始化 `history`、`state_history`（首条记录为初始状态快照）与空 `artifacts`；重复 `task_id` 必须抛 `ValueError`；
     - `get_task`：未知 `task_id` 抛 `KeyError`；
     - `transition`：严格按 `VALID_TRANSITIONS` 校验转移合法性（尤其是任何从 `TERMINAL_STATES` 跳出的请求一律抛 `ValueError`！），合法时更新 `status` 并追加至 `state_history`；
     - `add_artifact`：任务处于 `canceled` 或 `rejected` 时抛 `ValueError`；`parts` 为空或任一 part 的 `kind` 不在 `VALID_PART_KINDS`（`{"text", "file", "data"}`）时抛 `ValueError`；当 `append=True` 且已存在相同 `artifact_id` 时**原地扩展 `parts`**，否则追加新 Artifact 记录。
   - **`A2AJsonRpcServer.handle_request(payload)`**：
     - 精确落实 JSON-RPC 2.0 五大错误码：`-32600`（非 dict、`jsonrpc != "2.0"` 或缺失/非字符串 `method`）、`-32601`（未知方法）、`-32602`（缺少/非法参数）、`-32001`（任务不存在）、`-32002`（非法状态跃迁，如试图续跑或取消终态任务）；
     - 完整支持 4 个方法：`agent/authenticatedExtendedCard`、`tasks/get`（同时兼容 `params["id"]` 与旧别名 `taskId`）、`tasks/cancel`（兼容 `id`/`taskId`，跃迁至 `canceled`）、`message/send`（新建 `submitted → working`，或仅在现有任务为 `input-required` 时追加 `history` 并恢复 `working`，随后调用 `self.handler(task, message)`、挂载返回 `artifacts` 并跃迁至目标状态）。
3. **转绿验收**：再次运行 `python scripts/run-labs.py --node a2a-interop-protocol` 直到 **5/5 PASS（GREEN）**。
4. **生产故障注入演练**：运行 `python scripts/run-labs.py --node a2a-interop-protocol --mode bugs`，亲眼复现 **终态 Task 并发“僵尸复活”事故** 与 **同步阻塞包装长时 Agent 导致超时及 `input-required` 语义丢失**（参考实现见 `./labs/solution.py`）。

### 6.2 生产级进阶改造挑战（Stretch Challenges）
1. **挑战 1（SQLite WAL + CAS 乐观锁与幂等键持久化）**：将 `A2ATaskStore` 升级为基于 `sqlite3` WAL 模式的持久化引擎，为每条任务增加 `version` 字段实现单条 SQL 原子 CAS 状态跃迁，并增加 `(idempotency_key, payload_sha256)` 去重表，编写多线程并发 `tasks/cancel` + `completed` 压测脚本证明零状态覆写。
2. **挑战 2（SSE `message/stream` 与 `Last-Event-ID` 断线续订）**：为 `A2AJsonRpcServer` 增加有界事件环缓冲（按 `taskId` 维护单调递增 `event_seq`），实现 `message/stream` 与 `tasks/resubscribe(id, lastEventId)`——模拟客户端在第 2 块 `Artifact` 分块后断网重连，精准补发缺失分块而不重复拼接！
3. **挑战 3（抗 SSRF + HMAC-SHA256 + Challenge-Response Webhook 派发器）**：实现 `tasks/pushNotificationConfig/set`，在注册期校验 `validationToken` 回显，派发前用 `ipaddress.ip_address(ip).is_global` 封死全部内网与 `169.254.169.254` 云元数据段，并附上带时间戳与 `jti` 的 HMAC-SHA256 签名与接收端防重放校验器。

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **【第一性原理】既然 MCP 也能把一个远端 Agent 包装成一个 Tool（如 `run_visa_agent(query)`），为什么工业界还要额外推动 A2A 协议？请给出 3 个硬核工程理由。**

<details><summary>参考思路与关键要点</summary>

1. **长时异步生命周期与网关超时解耦**：远端自主 Agent 任务常持续数分钟到数天，同步 MCP `tools/call` 极易撞上 `60 s` 网关超时并引发重试风暴；A2A 以持久化 `Task` FSM 为中心，原生支持 `tasks/get` 轮询、`message/stream` + `tasks/resubscribe` 断线续订、`tasks/cancel` 安全取消与 Webhook 离线回调。
2. **标准多轮挂起澄清（`input-required` / `auth-required`）**：远端 Agent 自主规划中途经常发现缺少护照扫描件或用户 OAuth 授权，需要释放计算资源挂起并在几小时后由调用方携**同一 `taskId`** 补件续跑；确定性工具调用语义天然无法表达跨小时会话态挂起。
3. **不透明黑盒边界与多模态增量成品**：A2A 借助 `/.well-known/agent-card.json` 仅暴露高层 `Skill`、MIME 模态与 `securitySchemes`（严守内部 Prompt、私有知识库与子 MCP 工具机密），并以标准 `TextPart`/`FilePart`/`DataPart` 与可分块追加的不可变 `Artifact` 交付成品。

</details>

2. **【第一性原理】如果客户端在 `taskId="t-99"` 已经进入 `completed` 终态后，因网络抖动延迟再次发送了 `tasks/cancel` 或重复的 `message/send`，A2A 服务端必须如何处理？单靠应用层 `if` 判断是否足够？**

<details><summary>参考思路与关键要点</summary>

- **协议层响应**：四大终态（`completed` / `failed` / `canceled` / `rejected`）满足严格单调不可逆不变量（出度为 $\emptyset$）。服务端必须原封不动保留 `completed` 状态与已交付 `Artifact`，返回标准 JSON-RPC 业务错误码 **`-32002`**（Illegal state transition / Task not cancelable）。
- **单靠应用层 `if` 不够！**：在多实例高并发部署下，“先读状态 → `if` 判断 → 再写库”存在典型的 TOCTOU 竞态窗口（A 刚写 `completed`，B 拿着 10 ms 前读到的 `working` 直接覆写为 `canceled`，酿成已扣款却显示取消的账务脑裂）。
- **生产解法**：必须在存储层使用单条原子 **CAS 乐观锁**（`UPDATE tasks SET state=$new, version=version+1 WHERE id=$id AND version=$ver AND state NOT IN ('completed','failed','canceled','rejected')`），`ROW_COUNT == 0` 即拒绝并返回 `-32002`；同时对重复 `message/send` 配合 `Idempotency-Key` 直接返回缓存终态快照。

</details>

3. **【现场定量速算】你的企业编排器需要并发向合作方 A2A 审核 Agent 发起 `600` 个耗时 `4 分钟（240 s）` 的审批任务，每笔任务需附带一份 `4.5 MB` 的 PDF 合同。① 若错误采用同步 HTTP 封装且入口网关超时为 `60 s`、客户端遇 504 自动重试 3 次，对比异步 A2A（`< 50 ms` 受理落盘 + Webhook）在“网关峰值常驻连接数”和“下游重复算力成本（单次推理 `$0.25`）”上的差距；② 对比把 `4.5 MB` PDF 用 inline Base64 `FilePart` 传输 vs Pre-signed URI 的单次请求体大小。**

<details><summary>参考思路与定量推导</summary>

1. **同步阻塞 vs 异步 A2A 算账**：
   - **同步模式**：① 60 s 必触发 `504` 超时，每笔任务在 4 分钟窗口内被重试至多 $1 + 3 = 4$ 次 → `600` 笔业务被放大为 **`2,400` 次**合作方推理，单批白白多花 $(2400 - 600) \times \mathrm{USD}\,0.25 = \mathbf{\mathrm{USD}\,450}$ 冤枉钱（且业务成功率仍为 `0%`！）；② 即使把网关超时强行改大到 300 s，也必须整整 4 分钟同时钉死 **`600` 条活跃长连接与 600 个网关/Worker 协程**，滚动发版即全量断联。
   - **异步 A2A 模式**：`600` 笔受理仅需约 `600 × 0.05 s = 30` 连接·秒（峰值稳态活跃连接 `< 15` 条），受理完毕立刻释放；借助 `Idempotency-Key` 消除重复推理，总算力成本严格收敛为 $600 \times \mathrm{USD}\,0.25 = \mathbf{\mathrm{USD}\,150}$（**节省 75% 算力且成功率 100%**）。
2. **Base64 vs Pre-signed URI 体量**：
   - **inline Base64**：$4.5\text{ MB} \times \frac{4}{3} = \mathbf{6.00\text{ MB}}$（膨胀 `33.3%`），`600` 并发瞬时打满 **`3.6 GB`** JSON 文本反序列化带宽；
   - **Pre-signed URI `FilePart`**：单条 JSON-RPC 仅 **`~0.6 KB`**，报文体积缩小约 **`10,000×`**，PDF 字节直接经对象存储 CDN 按需流式拉取，彻底解放 API 网关内存！

</details>

4. **【现场定量速算】上游编排器同时向 3 个远端 A2A Agent 扇出（Fan-out）子任务并订阅 SSE `TaskArtifactUpdateEvent`，其中某份大型代码审计报告被切分为 120 个分块、每块 `16 KB`、推送间隔 `50 ms`。① 客户端需如何组织数据结构确保 3 路并发流式产物绝不串台、乱序或重复拼接？② 若服务端为 `tasks/resubscribe` 保留最近 `5 分钟` 的断线重连事件缓冲，且平台峰值同时存在 `2,000` 个活跃流式任务、平均每秒每任务吐出 `4 KB` 事件，估算服务端回放缓冲（Redis/内存）的稳态内存占用上限。**

<details><summary>参考思路与定量推导</summary>

1. **客户端流式拼装数据结构**：
   - 按复合主键 **`(taskId, artifactId)`** 建立有序槽位，并记录每条流的单调 **`last_event_id`（`event_seq`）**：
     - 收到 `event_seq <= last_event_id` 时直接幂等丢弃（防断线 `tasks/resubscribe` 边界重复拼接）；
     - 收到 `append=False` 初始化槽位、`append=True` 追加 `parts`、收到 `lastChunk=True` 后将该 `Artifact` 置为不可变只读状态并通知下游消费者。
2. **回放缓冲稳态内存定量估算**：
   - 单任务单秒产生 `4 KB`，保留 `5 分钟（300 s）` 最多占 $4\text{ KB/s} \times 300\text{ s} = 1.2\text{ MB}$（若受限于单任务总输出如本题 $120 \times 16\text{ KB} = 1.92\text{ MB}$，则按有界环形队列截断上限）。
   - `2,000` 个满负荷并发流式任务在最坏无截断情况下占用：$2,000 \times 1.2\text{ MB} = \mathbf{2.4\text{ GB}}$（加上 Redis 结构与 JSON 序列化元数据开销约 `1.4×`，即 **`~3.4 GB` RAM**）。
   - **工程优化**：对超 `64 KB` 的大块直接落对象存储仅在回放队列存元数据指针，同时为每任务设硬环形上限（如最近 500 条事件或 `1 MB`），断线超过缓冲窗口则降级调用 `tasks/get` 一次性拉全量快照，彻底封死回放缓冲 OOM！

</details>

5. **【安全与架构诊断】在跨企业 A2A 集成中，为什么不能把内部高敏技能全部写在公开 `/.well-known/agent-card.json` 里？另外，如果甲方用一把共享 `client_credentials` 服务账号去调乙方 A2A 薪酬查询 Agent，会触发什么经典安全漏洞？怎么修？**

<details><summary>参考思路与关键要点</summary>

- **公开名片最小化原则**：`/.well-known/agent-card.json` 通常面向广域网或未细粒度鉴权的扫描流量暴露，只应声明服务名称、通用能力开关（`streaming`/`pushNotifications`）与 `securitySchemes`；面向特定合作方租户开通的高敏技能、费率与专有数据模态必须迁移到鉴权后的 **`agent/authenticatedExtendedCard`**，按 JWT 身份动态下发，大幅缩小信息侦察面。
- **共享服务账号引发 Confused Deputy（混淆代理人越权）**：如果甲方所有员工（实习生、销售、高管）都借同一把拥有全公司查询权限的 `client_credentials` 令牌访问乙方 A2A Agent，实习生只需一句话就能借高权限服务账号套出高管机密数据！
- **标准修复（RFC 8693 OBO Token Exchange）**：甲方认证网关将当前终端员工的 OIDC 身份与 Client Agent 身份合成为短效（5–15 min）**On-Behalf-Of JWT**（含 `sub=employee_id`、`act.sub=agent_id`、严格受众 `aud=partner_agent_uri` 与最小 `scope`），乙方校验签名与 `aud` 后直接按 `sub` 执行行级 RBAC；若缺权限则将任务转入 **`auth-required`** 引导用户完成二次授权！

</details>

6. **【漏洞与源码诊断】某团队为自研 A2A 服务器实现了 Push Notification Webhook 回调，代码如下：**
```python
def register_and_notify(webhook_url: str, payload: dict):
    if not webhook_url.startswith(("http://", "https://")):
        raise ValueError("invalid url")
    requests.post(webhook_url, json=payload, timeout=5, allow_redirects=True)
```
**请一口气指出这段代码里潜藏的 4 个高危生产安全/可靠性漏洞，并给出完整修复方案。**

<details><summary>参考思路与关键要点</summary>

1. **高危 SSRF 漏洞（含云元数据窃密与 302 跳转绕过）**：允许明文 `http://`，既没对 DNS 解析出的真实 IP 做公网单播校验（攻击者可用域名指向 `169.254.169.254` 或内网 `10.x.x.x`），还开了 `allow_redirects=True`（攻击者公网服务器返回 `302 Location: http://127.0.0.1:6379/...` 一秒绕过域名白名单）！
2. **缺少注册期所有权 Challenge 验证**：攻击者可填任意第三方大流量目标地址，借你服务器发起反射放大骚扰。
3. **缺少密码学签名与防重放（Webhook Spoofing）**：接收端无法验证该 POST 确实来自合法 A2A 服务端而非互联网任意攻击者伪造的 `completed` 包。
4. **同步阻塞且无退避重试/幂等键**：在状态更新主路径同步 `requests.post`，下游接收端慢 5 秒就把你的 A2A 核心线程拖死，且单次抖动直接永久丢通知。
- **修复方案**：① 强制 `https://` + 注册期 `GET ?validationToken=` 所有权校验；② 回调走独立异步队列 + 无内网权限的 Egress Proxy，执行 **DNS 解析固定 + 校验 `ip.is_global` + `allow_redirects=False`**；③ 附带 `X-A2A-Timestamp`、`X-A2A-Event-Id(jti)` 与 **HMAC-SHA256 / JWKS JWT 签名**（接收端用 `hmac.compare_digest` + `±300 s` 时间窗校验，并按需回查 `tasks/get`）。

</details>

7. **【大厂 Staff 级连环追问链】主问：你负责为一家跨国企业设计“全球差旅与采购 A2A 智能体协作网格”，需要同时编排 3 家不同技术栈的外部合作方 Agent（航司出票 Java/ADK、酒店预订 Python/LangGraph、签证合规 Go 自研），支持最长 48 小时审批挂起、多模态合同/扫描件流转以及严格财务零误差审计。请给出完整端到端架构设计。**

<details><summary>完整 Staff 级主答 + 3 轮递进深挖追问</summary>

- **主问五层企业级 A2A 网格架构**：
  1. **能力注册与联邦发现层**：内部维护受管控的 Agent Registry（定期拉取合作方 `/.well-known/agent-card.json` 并经人工安全签发准入白名单），按 `skills.tags`、MIME 模态、`streaming`/`pushNotifications` 能力及租户扩展卡完成动态路由。
  2. **零信任身份与网关层**：跨企业通信强制 mTLS + OAuth 2.0 RFC 8693 OBO 短效令牌（绑定 `sub` / `act` / `aud` / 最小 `scope`）；所有回调走独立防 SSRF Egress Proxy + HMAC/JWKS 双向验签。
  3. **持久化编排与任务状态层**：甲方主控编排器基于 [`durable-execution`](/notes/02-agent-infra-advanced/durable-execution/) 持久化工作流维护全局父 `WorkflowID ↔ 子 (partner, taskId, contextId)` 映射表，每笔请求带确定性 `Idempotency-Key`；合作方服务端均强制 CAS 乐观锁与四大不可逆终态约束。
  4. **混合传输与大文件总线层**：`< 2 min` 交互查价走 `message/stream`（SSE + `Last-Event-ID` 续订）；`2 min – 48 h` 签证审批走异步 `Push Notification Webhook`（零常驻连接，超时自动催办/取消）；`>= 256 KB` 扫描件与合同统一走短效 Pre-signed URI `FilePart` + SHA-256 完整性校验。
  5. **可观测性与审计层**：全链路注入 W3C `traceparent` 串联分布式 Span，所有状态跃迁与不可变 `Artifact` 摘要写入 WORM 不可篡改审计库，毒丸任务进 DLQ 触发值班介入。

- **追问 1（分布式 Saga 与跨组织部分失败补偿）：如果航司 Agent 的机票已经 `completed` 扣款出票，酒店 Agent 也已锁房，但在 18 小时后合作方签证 Agent 最终返回了 `completed` 但结果是“拒签（`eligible: false`）”或 `failed`，你的 A2A 网格如何保证资金不损失、不留悬挂脏订单？**
  - **要点**：A2A 协议本身**不提供跨企业的 2PC 分布式事务**（且长时异步任务也不可能锁住航司数据库 18 小时），必须用 **编排式 Saga 模式 + 两阶段业务预订（Hold-then-Confirm）**：① 在编排顺序上强制<strong>“先可逆预占（Soft Hold / 免费退改舱位）+ 并行签证预审，后不可逆实扣（Hard Commit）”</strong>；② 若必须已出票后回滚，在持久化 Saga 日志中为每个已完成子任务登记显式补偿动作（向航司/酒店 Agent 发起新的**退票/取消预订 A2A 补偿 Task**，同样带幂等键与退避重试，直到补偿确认或升级人工财务工单）；③ 切记不可对已 `completed` 的原出票 Task 调 `tasks/cancel`（会被 `-32002` 合法拒绝！），**取消只用于中止进行中的任务，逆向冲正必须通过新的补偿任务完成**！

- **追问 2（黑盒不透明边界 vs 端到端全链路排障追踪）：A2A 强调合作方是 Opaque 黑盒（绝不暴露内部 Prompt 和子工具），但大促时整体 P99 延迟突然从 4 秒飙到 25 秒，甲方如何定责到底是自家编排器慢、公网慢、还是合作方内部 LLM/MCP 慢？**
  - **要点**：**黑盒隔离的是业务机密，不是网络与边界遥测！** 双方在 A2A 契约层面约定共享 **W3C Trace Context（`traceparent` / `tracestate` HTTP Header）** 以及脱敏边界时间戳：① 甲方记录 `t_send`、`t_first_sse_submitted`（网关受理延迟）、`t_working`（排队延迟）、`t_first_artifact` 与 `t_terminal`（合作方端到端 SLA）；② 乙方在不泄露内部 Prompt/工具名的前提下，在 `TaskStatusUpdateEvent.metadata` 中只回传脱敏分段耗时（如 `queue_ms`、`compute_ms`、`external_dep_ms`）及乙方内部 TraceID 句柄；发生 SLA 违约时，甲方只需把 `taskId + traceparent` 丢进联合工单，乙方即可秒级定位自家内部慢 Span，兼顾 **100% 机密不外泄与分钟级精准定责**！

- **追问 3（跨组织协议演进与零停机灰度）：合作方签证 Agent 要把协议从 A2A v0.2（`/.well-known/agent.json` + `tasks/send`）升级到 v0.3（`/.well-known/agent-card.json` + `message/stream`）同时修改 `DataPart` 结构化输出字段，如何在不停服的情况下做到零破坏平滑升级？**
  - **要点**：遵循 **Expand-and-Contract（先扩后缩）双轨契约演进**：① **协议传输层**：乙方网关在过渡期同时监听 `/.well-known/agent-card.json` 与 `/.well-known/agent.json`，RPC 路由器同时兼容 `message/send`/`tasks/send` 与 `params.id`/`params.taskId`，并在 Agent Card 显式声明 `protocolVersion` 与支持的扩展能力；② **数据载荷层**：`DataPart` 携带显式 `schemaVersion`（如 `"visa.assessment.v2"`），新增字段一律向后兼容可选（Additive-Only），绝不原地修改旧字段语义或删字段；甲方客户端基于 Agent Card 的 `version` 与 `protocolVersion` 做灰度流量切流（1% → 10% → 100%），并通过影子比对确认 `Artifact` 关键字段一致后，乙方再按 90 天弃用窗口下线 v0.2 端点！

</details>
