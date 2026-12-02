---
id: trajectory-replay
title: 确定性轨迹回放调试
titleEn: Deterministic Replay
stage: 回放评测层
stageEn: Replay & Evaluation
stageOrder: 3
order: 1
prereqs: [otel-tracing]
crossPrereqs: []
status: todo
deliverable: 实现工具录制与离线 Mock 回放引擎，能零副作用复现历史轨迹并完成失败根因分类统计
---

# 确定性轨迹回放调试

> **告别“玄学复现”的工程利器**：写普通后端 Bug 时，你只要构造一个固定入参跑单元测试就能 100% 稳定复现；但 Agent 线上一次跑偏往往依赖当时的外部网页内容、已经变化的数据库行、耗时 2 分钟的沙箱操作，外加模型采样本身的随机性——等你 10 分钟后手动重跑时，现场早已面目全非。<strong>确定性轨迹录制与离线回放（Record / Mock Replay）</strong>以及**第 $k$ 步分叉调试（Fork from Step $k$）**，把不可复现的概率型故障变成毫秒级、零成本、零副作用的本地单测。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：把 Agent 线上调用工具的输入输出录成“磁带（Cassette）”，修 Bug 或重构代码时直接断网播磁带毫秒级复现，零花钱、零重复发邮件、还能精准抓出参数漂移。
- **生活类比**：飞行员复盘一次着陆失误，不可能真的把价值数亿的客机再飞上天、按同样大风重摔一次；工程师把黑匣子（轨迹录像）导进地面模拟舱，不仅能 0 风险反复重放全过程，还能直接快进到“着陆前 30 秒（Fork from Step $k$）”换套新操作方案对比结果。
- **极简可跑玩具（16 行体验“录制磁带 → 断网零副作用回放 → 抓出参数漂移”）**：

```python
import json

cassette, live_calls = {}, 0
def record(step: int, tool: str, args: dict):
    global live_calls; live_calls += 1
    res = {"refunded": args["usd"]}
    cassette[step] = (tool, json.dumps(args, sort_keys=True), res)
    return res

def replay(step: int, tool: str, args: dict):
    rec_tool, rec_args, rec_res = cassette[step]
    if (tool, json.dumps(args, sort_keys=True)) != (rec_tool, rec_args):
        raise ValueError(f"检测到漂移！期望 {(rec_tool, rec_args)}")
    return rec_res  # 零真实调用！

record(1, "refund", {"usd": 50, "order": "A1"})
print("离线回放命中:", replay(1, "refund", {"order": "A1", "usd": 50}), "| 真实调用仍为:", live_calls)
```

- **进入本节前记住这 3 个词**：
  1. **规范化录像带（Canonical Cassette）**：剔除随机 `request_id`/`timestamp` 并按字典序哈希参数，确保离线回放稳定命中。
  2. **漂移检测（Drift Detection）**：重构代码后断网跑 `STRICT` 回放，只要多调一步、换错工具或改坏参数，立刻秒级报错拦截。
  3. **错误分类学（Failure Taxonomy）**：人工通读 20~30 条失败轨迹按根因归类排序，优先修帕累托榜首的工程底座 Bug，告别盲目贴 Prompt 补丁。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

没有轨迹回放系统时，Agent 工程师的日常开发循环会陷入三重泥潭：

1. **调试周期漫长且烧钱**：Bug 出现在第 11 步（比如上下文压缩误删了用户的关键约束），但每次改完两行代码想验证修复效果，都不得不重新执行第 1~10 步的网页搜索、代码克隆和 10 轮大模型推理——验证一次等 3 分钟、花 0.3 美元，一天根本迭代不了几次。
2. **不敢重放带副作用的真实工单**：线上一个客服或运维 Agent 在第 7 步调错了退款/发版接口，你绝对不敢在调试环境重新连真实下游把前 6 步再跑一遍。
3. **盲目调 Prompt 的“打地鼠效应”**：团队没有把失败轨迹结构化落盘做根因归类，遇到一次答错就在 System Prompt 末尾打一条补丁（“注意不要漏掉 XX”），三个月后 Prompt 膨胀到 8000 字且修东坏西。

```mermaid
flowchart TD
    subgraph REC["录制模式 (Record Mode · 线上/预发)"]
        R1["Agent Runtime"] -->|"真实调用"| GW1["Recorder Gateway"]
        GW1 -->|"透传真实 LLM / Tool / Sandbox"| EXT["外部世界 (有副作用/有延迟)"]
        GW1 -->|"落盘不可变 Cassette JSON"| CAS["Trajectory Cassette (步骤 1..N)"]
    end

    subgraph REP["离线回放与分叉调试 (Replay & Fork · 本地毫秒级)"]
        CAS --> M1{"调试模式选择"}
        M1 -- "全链路 Mock Replay (零成本/断网)" --> R2["新版 Runtime (测试状态机/解析/路由重构)"]
        R2 -->|"按规范化键命中录像"| GW2["MockReplayGateway (零外部调用)"]
        M1 -- "Fork from Step k (时间旅行 A/B)" --> FK["零成本快进重放 Step 1..k-1 恢复精确状态"]
        FK --> R3["从 Step k 切入新 Prompt / 新压缩策略 / 新模型"]
        R3 --> DIFF["对比原轨迹 vs 分叉轨迹终态差异"]
    end
```

## 2. 核心原理深挖

### 2.1 完整轨迹（Canonical Trajectory）数据结构

一条真正可回放的 Trajectory 绝不仅仅是“最终问答对”，而是足以在离线环境下**位级重建运行时现场**的不可变事件序列（Cassette）：

| 字段模块 | 必须固化的核心内容 | 为什么缺一不可 |
| :--- | :--- | :--- |
| `run_meta` | `run_id`、Agent 代码 `git_sha`、模型名、解码参数（`temperature`/`seed`）、工具 Schema 哈希 | 锁定版本基线，区分“代码改坏了”还是“上游模型悄悄更新了” |
| `step_context` | 第 $t$ 步编译后的 `messages` 列表（或其内容寻址哈希）、裁剪/压缩统计 | 排查“是不是上下文编译器把关键信息剪掉了” |
| `llm_turn` | 原始请求摘要、完整响应（含 `reasoning`/`content`/`tool_calls`）、`usage` 与 `finish_reason` | 支持离线纯状态机回放，无需再次向 LLM 付费 |
| `tool_invocations` | `tool_name`、**规范化后的参数**（`canonical_args`）、完整返回值、错误码与耗时 | 离线 Mock Gateway 的查找表核心数据源 |
| `outcome & labels` | 最终状态、自动断言结果、人工 Error Taxonomy 根因标签 | 直接无缝沉淀为下一节 Eval Harness 的黄金回归用例 |

### 2.2 Record & Mock Replay：键规范化与 Miss 策略

离线回放最核心的工程难点是 **Lookup Key 的稳定性**：

- **参数规范化（Canonicalization）**：JSON 字典键顺序不同、附带了非功能性易变字段（如 `request_id`、`timestamp`、`trace_id`）都会导致简单字符串比对失败。Mock Gateway 在录制和回放两端必须先剔除易变字段，再做 `json.dumps(args, sort_keys=True, ensure_ascii=False)` 计算 SHA-256 签名，以 `(step_idx, tool_name, args_hash)`（或按顺序消费的 FIFO 队列）作为查找键。
- **三种 Cassette Miss（未命中）策略**：
  1. **`STRICT`（严格失败）**：只要参数变了一丁点就立刻抛 `CassetteMissError`——最适合重构 Agent 底层代码（如改异步调度器、重写日志/解析层）时的**行为等价性回归测试**。
  2. **`FUZZY_TOOL`（语义/参数模糊匹配）**：针对只读查询工具，允许按工具名+核心字段回退匹配，但必须在报告中显式标黄提醒“非精确回放”。
  3. **`HYBRID_LIVE`（混合透传）**：对命中部分用缓存，对未命中的只读新调用放行到沙箱/测试环境并录制为新的分叉 Cassette——严禁对写操作工具开启透传！

### 2.3 分叉回放（Fork from Step $k$）：控制变量的时间旅行

当你改动了 Prompt、换了新模型或优化了上下文压缩算法时，LLM 的输出必然与历史录像不同，全量 `STRICT` 回放会立刻 Miss。此时正确武器是 **Fork from Step $k$**：

1. **零成本快进前缀（Steps $1 \dots k-1$）**：引擎从 Cassette 中直接无副作用重放前 $k-1$ 步，把对话历史、工作记忆、乃至沙箱/文件系统快照精确恢复到**出错前的那一瞬间**（耗时 < 10ms，花费 0 元）。
2. **从第 $k$ 步切入真实执行**：在第 $k$ 步替换你的候选修改（例如启用“大输出外置句柄”或更换候选模型），放行真实的 LLM 推理和隔离沙箱工具调用，向后跑完剩余步骤。
3. **严格控制变量**：由于前 $k-1$ 步的环境与输入 100% 一致，你能极其清晰地确认“新策略到底有没有修好第 $k$ 步的病根”，彻底剔除前序搜索波动带来的噪声。

### 2.4 系统化错误分析分类学（Error Analysis / Failure Taxonomy）

Hamel Husain 等一线工程实践者反复强调：**打开原始轨迹逐条读 20~30 个失败案例并归类，ROI 远高于盲改十版 Prompt**。建立团队标准的 Failure Taxonomy：

| 根因类别（Failure Mode） | 典型轨迹特征 | 对应 Infra 级根治方向（而非硬写 Prompt） |
| :--- | :--- | :--- |
| **检索漏召回（Retrieval Miss）** | 工具搜出的 Top-K 里根本没有目标文件/段落 | 改混合检索（BM25+向量）、重排器或分块策略 |
| **工具参数幻觉（Arg Schema Error）** | 模型传错字段名、类型或虚构文件路径 | 收紧 JSON Schema、加枚举校验与可自愈报错提示 |
| **上下文压缩丢约束（Compaction Loss）** | 第 1 步还记得格式要求，第 8 步压缩后忘光 | 将硬约束置顶为不可裁剪的 Pin 区块或结构化状态槽 |
| **规划死循环（Tool Loop）** | 连续 3 次用相同参数调用同一个报错工具 | 在运行时加 Loop Breaker 强制切换策略或熔断 |
| **沙箱/环境故障（Infra Error）** | 缺依赖、权限错、超时误杀导致工具空返回 | 修镜像依赖、放宽特定资源配额或加退避重试 |
| **模型推理上限（Reasoning Gap）** | 证据全在上下文里，但逻辑推演仍出错 | 换更强模型、拆分子任务或引入显式校验工具 |

## 3. 工程实战与最小可运行代码

下面实现一个零依赖、可直接运行的 **`TrajectoryRecorder` + `MockReplayGateway` + `fork_from_step` 分叉调试引擎**，演示“先录制 → 断网毫秒级确定性重放校验 → 从出错前的第 2 步分叉替换新策略修复”的完整工作流：

```python
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


VOLATILE_KEYS = {"request_id", "timestamp", "trace_id"}


def canonical_args_hash(args: dict[str, Any]) -> str:
    cleaned = {k: v for k, v in args.items() if k not in VOLATILE_KEYS}
    blob = json.dumps(cleaned, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class ToolInteraction:
    step_idx: int
    tool_name: str
    args: dict[str, Any]
    args_hash: str
    result: Any
    ok: bool = True


@dataclass
class StepRecord:
    step_idx: int
    messages_snapshot: list[dict[str, str]]
    llm_decision: dict[str, Any]
    tool_interaction: ToolInteraction | None = None


@dataclass
class TrajectoryCassette:
    run_id: str
    model: str
    recorded_at: float = field(default_factory=time.time)
    steps: list[StepRecord] = field(default_factory=list)
    final_answer: str = ""
    failure_tag: str | None = None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TrajectoryCassette":
        raw = json.loads(path.read_text(encoding="utf-8"))
        steps = [
            StepRecord(
                s["step_idx"],
                s["messages_snapshot"],
                s["llm_decision"],
                ToolInteraction(**s["tool_interaction"]) if s["tool_interaction"] else None,
            )
            for s in raw["steps"]
        ]
        return cls(raw["run_id"], raw["model"], raw["recorded_at"], steps, raw["final_answer"], raw.get("failure_tag"))


class CassetteMissError(KeyError):
    pass


class ToolGateway:
    """支持 LIVE_RECORD（录制落盘）与 STRICT_REPLAY（离线零副作用回放）双模式。"""

    def __init__(self, live_tools: dict[str, Callable[..., Any]] | None = None, cassette: TrajectoryCassette | None = None):
        self.live_tools = live_tools or {}
        self.replay_index = {
            (st.tool_interaction.step_idx, st.tool_interaction.tool_name, st.tool_interaction.args_hash): st.tool_interaction
            for st in (cassette.steps if cassette else [])
            if st.tool_interaction
        }

    def call(self, step_idx: int, tool_name: str, args: dict[str, Any], replay_mode: bool = False) -> ToolInteraction:
        ahash = canonical_args_hash(args)
        if replay_mode:
            key = (step_idx, tool_name, ahash)
            if key not in self.replay_index:
                raise CassetteMissError(f"Replay miss at step={step_idx}, tool={tool_name}, args={args}")
            return self.replay_index[key]
        res = self.live_tools[tool_name](**{k: v for k, v in args.items() if k not in VOLATILE_KEYS})
        return ToolInteraction(step_idx, tool_name, args, ahash, res, ok=True)


def run_agent_with_fork(
    prompt: str,
    gateway: ToolGateway,
    policy_fn: Callable[[int, list[dict[str, str]]], dict[str, Any]],
    cassette: TrajectoryCassette | None = None,
    fork_at_step: int | None = None,
) -> TrajectoryCassette:
    """支持全录制、全量离线回放以及 Step 1..k-1 快进重放 + Step k 起分叉执行。"""
    messages = [{"role": "user", "content": prompt}]
    out = TrajectoryCassette(run_id=f"run-{int(time.time()*1000)}", model="demo-llm")
    for step_idx in range(1, 5):
        use_replay = cassette is not None and (fork_at_step is None or step_idx < fork_at_step)
        decision = cassette.steps[step_idx - 1].llm_decision if (use_replay and step_idx <= len(cassette.steps)) else policy_fn(step_idx, messages)
        if decision["action"] == "tool":
            ti = gateway.call(step_idx, decision["tool"], decision["args"], replay_mode=use_replay)
            messages.append({"role": "tool", "content": json.dumps(ti.result, ensure_ascii=False)})
            out.steps.append(StepRecord(step_idx, list(messages), decision, ti))
        else:
            out.steps.append(StepRecord(step_idx, list(messages), decision, None))
            out.final_answer = decision["answer"]
            break
    return out


if __name__ == "__main__":
    live_calls = 0

    def search_repo(query: str) -> dict[str, Any]:
        global live_calls
        live_calls += 1
        return {"hits": [f"file_for_{query}.py:L42"], "constraint": "必须返回 JSON 格式"}

    # 有缺陷的旧策略：第 2 步丢失了约束
    def buggy_policy(step: int, msgs: list[dict[str, str]]) -> dict[str, Any]:
        if step == 1:
            return {"action": "tool", "tool": "search_repo", "args": {"query": "auth", "request_id": "req-1"}}
        return {"action": "final", "answer": "纯文本回答（违反了必须返回 JSON 的约束）"}

    # 修复后的新策略：从第 2 步切入读取上下文约束
    def fixed_policy(step: int, msgs: list[dict[str, str]]) -> dict[str, Any]:
        if step == 1:
            return {"action": "tool", "tool": "search_repo", "args": {"query": "auth", "request_id": "req-999"}}
        return {"action": "final", "answer": json.dumps({"hit": "file_for_auth.py:L42", "status": "ok"})}

    cas_path = Path("demo_cassette.json")
    # 1) 录制一次线上失败轨迹
    rec = run_agent_with_fork("排查 auth 漏洞", ToolGateway({"search_repo": search_repo}), buggy_policy)
    rec.failure_tag = "compaction_constraint_loss"
    rec.save(cas_path)
    print(f"[1. RECORD] live_calls={live_calls}, answer={rec.final_answer}")

    # 2) 离线断网全量重放（live_tools 为空字典，确认 0 次外部调用）
    loaded = TrajectoryCassette.load(cas_path)
    replayed = run_agent_with_fork("排查 auth 漏洞", ToolGateway(live_tools={}, cassette=loaded), buggy_policy, cassette=loaded)
    assert replayed.final_answer == loaded.final_answer
    print(f"[2. REPLAY] 断网零副作用重放通过！live_calls 仍为 {live_calls}")

    # 3) Fork from Step 2：零成本复用第 1 步搜索结果，仅从第 2 步切入 fixed_policy
    forked = run_agent_with_fork("排查 auth 漏洞", ToolGateway({"search_repo": search_repo}, cassette=loaded), fixed_policy, cassette=loaded, fork_at_step=2)
    print(f"[3. FORK@2] 新输出={forked.final_answer} | live_calls 仍为 {live_calls}（第1步已复用）")
    print("[4. TAXONOMY]", dict(Counter([loaded.failure_tag])))
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`temporalio/sdk-python`**（事件历史确定性重放）、**`langchain-ai/langgraph`**（检查点时间旅行分叉）、**`langfuse/langfuse` × `Arize-ai/phoenix`**（线上 Trace 固化黄金集与轨迹 Diff）、**`kevin1024/vcrpy`**（请求规范化与脱敏录像）以及 **Hamel Husain 错误分析方法论** 融汇到同一张工程视图中，可以得出确定性轨迹回放的**三层回放光谱（Replay Spectrum）**——不同研发改动必须选用匹配粒度的回放模式，绝不能“拿锤子看啥都像钉子”：

| 回放层级 | 代表标杆机制 | 冻结边界（Mock 什么） | 放行边界（真实跑什么） | 核心工程用途与成本 |
| :--- | :--- | :--- | :--- | :--- |
| **L1：全量确定性重放（Strict History Replay）** | `temporalio/sdk-python` (`Replayer`) / `vcrpy` (`record_mode="none"`) | 冻结全部 LLM 输出与外部 Tool 返回 | 仅重跑编排状态机、路由、解析器与版本兼容逻辑 | **零美元、< 50ms**；专抓代码重构引入的 `NonDeterminismError` 或状态机回归 |
| **L2：时间旅行分叉（Time-Travel Fork @ Step $k$）** | `langchain-ai/langgraph` (`update_state` + `checkpoint_id` 分叉) | 零成本复用前 $k-1$ 步状态快照（含工具结果/环境基线） | 从分叉点第 $k$ 步起切入新 Prompt / 新模型 / 新压缩策略跑真实推理 | **省去 70%~90% 前置开销**；严格控制前置变量，高信噪比验证单点修复是否根治病灶 |
| **L3：Trace 固化黄金集与跨版本轨迹 Diff** | `langfuse/langfuse` (Datasets) + `Arize-ai/phoenix` (Parquet Export + Evals) | 固化线上真实用户输入、失败场景与期望约束（JSONL/Parquet） | 在隔离沙箱或评测 Harness 上全量重跑多个候选版本并逐 Span Diff | 驱动 **Open/Axial Coding 错误分类学（Error Taxonomy）**，按帕累托分布沉淀 CI 永久回归集 |

- **来自 Hamel Husain *Field Guide to Rapidly Improving AI Products* 的高杠杆洞察**：把线上失败 Trace 拉出来人工逐条阅读 20~30 条并做 **Open Coding（自由标注具体病象）$\to$ Axial Coding（归并成 5~7 个正交 Failure Taxonomy 类别）**，是整个 Agent 质量飞轮的真正起点——在动手写任何一条新 Prompt 之前，必须先用数据回答“当前失败里究竟有多少是检索漏召回、工具 Schema 歧义、上下文压缩丢约束，还是模型推理上限”。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `temporalio/sdk-python`：`Replayer` 历史重放与非确定性缺陷自动拦截

- **核心模块路径**：
  - `temporalio/worker/_replayer.py`：`Replayer` 类与 `WorkflowReplayResult`；直接复用生产级 `SandboxedWorkflowRunner` 执行重放。
  - `temporalio/client.py`：`WorkflowHistory.from_json()`，支持把生产环境导出的 JSON Event History 直接喂进本地 `pytest` 单元测。
- **核心机制与工程取舍**：
  - **CI 里的零副作用非确定性探测器**：开发者在重构长程 Agent 编排逻辑（比如增删一个日志步骤、调整并发任务派发顺序）后，往往不知道改动是否会击穿线上已挂起 3 天的在途任务。通过 `await Replayer(workflows=[AgentWorkflow]).replay_workflow(history)`，SDK 无需连接 Temporal Server 也不调用任何真实 Activity/LLM，直接在本地用新代码重演历史事件流；一旦新代码生成的 Command 序列与历史 `HistoryEvent` 出现哪怕 1 步错位（如原本该调 `search_docs` 却发出了 `read_file`），立刻抛出 `WorkflowNondeterminismError` 并精准打印分叉事件编号（`event_id`）与命令 Diff。
  - **局限与互补**：Temporal `Replayer` 天生是“严格等价检查器”——它验证的是**编排代码没破坏旧轨迹**，而不是用来测“换了新 Prompt 后模型是否更聪明”；一旦改动影响模型输出，就必须切换到下文的 LangGraph Time-Travel Fork 或 Trace 黄金集重跑。

#### 2) `langchain-ai/langgraph`：Time-Travel 时间旅行分叉调试

- **核心模块路径**：
  - `libs/langgraph/langgraph/pregel/__init__.py`：`get_state_history(config)`、`update_state(config, values, as_node=...)` 与带 `checkpoint_id` 的 `invoke(None, config)`。
  - `libs/checkpoint/`：基于 `parent_checkpoint_id` 链表维护的不可变状态分支树（Branching Checkpoint DAG）。
- **核心执行流（精确控制变量的“外科手术式调试”）**：
  1. **回溯定位分叉点**：调用 `list(graph.get_state_history({"configurable": {"thread_id": "t-42"}}))` 遍历每一步的 `StateSnapshot`，找到故障爆发前最后一个健康节点的 `checkpoint_id`（设为 `ckpt_k_minus_1`）。
  2. **分叉派生而非覆盖历史**：调用 `fork_cfg = graph.update_state(ckpt_k_minus_1.config, values={"messages": patched_msgs}, as_node="context_compiler")`（或保持 State 不变，仅在内存中替换图里的 Prompt/模型配置）。关键设计在于 **`update_state` 永不篡改旧 `checkpoint_id` 行**，而是生成一个指向 `parent_checkpoint_id = ckpt_k_minus_1` 的新分支快照！
  3. **局部重跑验证**：传入 `graph.invoke(None, fork_cfg)`，引擎瞬间恢复第 $k-1$ 步的完整状态，直接从第 $k$ 步向后跑完剩余节点。前 $k-1$ 步耗费数分钟的检索、沙箱构建与推理成本全部归零，且开发者可以围绕同一个 `ckpt_k_minus_1` 派生 5 条分支横向对比不同模型或压缩策略。
  - **状态撕裂警示**：如果 Agent 在前 $k-1$ 步修改了外部数据库或容器 `/workspace` 文件，单靠 LangGraph Checkpoint 分叉只能回滚内存 `State`，必须同步恢复对应的 Git Commit / CoW 沙箱快照才能避免“记忆与外部环境脱节”。

#### 3) `langfuse/langfuse` & `Arize-ai/phoenix`：线上 Trace $\to$ 冻结 JSONL/Parquet 黄金集与轨迹 Diff

- **核心闭环机制**：
  - **`langfuse/langfuse`（Trace 沉淀 Dataset 与版本 Diff）**：在生产 Trace 详情页中，筛选出高延迟、低分或报错轨迹，按 Failure Taxonomy 打上结构化 `Score` / `Tag` 后一键写入 `Dataset`（固化脱敏后的 `input`、关键中间上下文与期望 `expected_output`）。后续通过 SDK `dataset.run_experiment(...)` 驱动新版 Agent 重跑全部黄金用例，自动在同一面板下按用例逐行对比基线与候选版本的 `pass/fail`、步数、Token 与 Span 级差异。
  - **`Arize-ai/phoenix`（本地 SQLite/Parquet 批量轨迹 Diff）**：利用 `px.Client().get_spans_dataframe()` 将两批实验的所有 Span 导出为冻结的 **JSONL / Parquet 文件**（可纳入 Git LFS 或制品库长期留档），用脚本按 `(task_id, step_idx)` 对齐两条轨迹的工具调用序列（如计算编辑距离、工具名集合对称差、首次分叉步数 `first_divergence_step`），毫秒级定位“新版本究竟是在哪一步走偏的”。
  - **脱敏与规范化借鉴（`kevin1024/vcrpy`）**：无论 Cassette 还是 JSONL 黄金集，在落盘前必须经过类似 `vcrpy/filters.py` 的清洗管道（剥离 `Authorization`、`api_key`、Cookie、随机 `request_id` 与绝对临时路径），确保录像既不泄密又不会因机器路径差异触发假性 Miss。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点无独立学术论文，而是将分布式系统的 Record/Replay 思想落地为 Agent 工程排障与回归标准，实践落地必须守住四条工程规范：

1. **Cassette / Golden JSONL 冻结规范**：每条落盘轨迹必须强制携带 `schema_version`、`agent_git_sha`、`model_snapshot_id`、`tool_schema_hash` 与脱敏标记 `scrubbed: true`；禁止把含明文密钥或未规范化随机路径的录像提交进仓库。
2. **双模回归速度基准**：
   - 全量离线 `STRICT` Mock Replay 套件（20~50 条代表性多轮轨迹）：在无外网环境（禁用 Socket）下总耗时 `< 1 秒`、成本 `0 USD`，作为每次 `git push` 的第一道 PR 单元测试；
   - `Fork from Step k` 单点修复验证：前置 $k-1$ 步快进耗时 `< 20 ms`，单次 A/B 对比只支付从第 $k$ 步起的新增推理成本。
3. **Failure Taxonomy 定期审计节奏**：每积累 20~30 条线上或评测失败轨迹做一次人工 Open/Axial Coding 归类，强制要求团队优先修复占比 Top-2 的**基础设施/工具/上下文根因**，禁止用堆砌 System Prompt 警告掩盖工程缺陷。
4. **跨阶段衔接**：
   - 底层数据源来自 [durable-execution](/notes/02-agent-infra-advanced/durable-execution/)（WAL 追加事件日志与 `(thread_id, checkpoint_id)` 不可变快照树是 Time-Travel Fork 的持久化基石）和 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/)（标准 GenAI Span 树提供跨进程全链路轨迹采集与 Trace→Dataset 入口）；
   - 向下直接喂养 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/)：每一类由 Error Taxonomy 定位并修复的高频失败轨迹，都必须固化为 Regression Suite 中的永久用例与自动化 L1/L2 断言，确保同类 Bug 永不复发。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `temporalio/sdk-python` | `Replayer` 离线 Event History JSON 重放、`WorkflowNondeterminismError` 精准定位与 CI 兼容性门禁 | [`temporalio/worker/_replayer.py`](https://github.com/temporalio/sdk-python/blob/main/temporalio/worker/_replayer.py) |
| 标杆源码 | `langchain-ai/langgraph` | `get_state_history()`、`update_state()` 不可变分支派生与从任意 `checkpoint_id` 发起 Time-Travel Fork | [LangGraph Time Travel Docs](https://langchain-ai.github.io/langgraph/concepts/time-travel/) |
| 标杆源码 | `langfuse/langfuse` & `Arize-ai/phoenix` | 线上 Trace 一键沉淀冻结黄金集（Dataset / JSONL / Parquet）、错误标签统计与跨版本轨迹 Diff | [`langfuse/langfuse`](https://github.com/langfuse/langfuse) · [`Arize-ai/phoenix`](https://github.com/Arize-ai/phoenix) |
| 工程指南 & 工具 | Hamel Husain (*Your AI Product Needs Evals*) · `kevin1024/vcrpy` | Open/Axial Coding 人工错误分析法、Failure Taxonomy 帕累托排障，以及 Cassette 规范化匹配与密钥过滤管道 | [Hamel's Eval Guide](https://hamel.dev/blog/posts/evals/) · [`kevin1024/vcrpy`](https://github.com/kevin1024/vcrpy) |

## 5. 知识掌握清单
- [ ] 能设计完整的不可变 Trajectory Cassette Schema（涵盖版本元数据、编译上下文、LLM 决策、规范化工具调用与终态）
- [ ] 掌握工具参数规范化（剔除易变字段 + 键排序哈希）与 `STRICT / FUZZY / HYBRID` 三种 Replay Miss 策略
- [ ] 能用离线 Mock Replay 在完全断网且零外部副作用的环境下，毫秒级回归验证状态机、解析器与工具路由改动
- [ ] 掌握 `Fork from Step k` 时间旅行调试原理，能低成本、控制变量地对比不同 Prompt/模型/压缩策略
- [ ] 能在录制落盘前对 Cassette 中的 API 密钥、Cookie 和隐私字段做脱敏处理，确保录像文件可安全进仓库或本地共享
- [ ] 掌握人工 Error Analysis（20~30 条轨迹归类）并能建立团队级 Failure Taxonomy，按帕累托优先级驱动架构改进
- [ ] 清楚离线 Mock Replay 的能力边界——知道哪些改动必须切到 Fork 模式或真实沙箱评测，不能只依赖纯 Mock

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node trajectory-replay` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：为 `mini_harness` 实现离线 Cassette 录制与零副作用回放测试
1. 在 `./labs/replay_engine.py` 中将 `TrajectoryRecorder` 与 `MockReplayGateway` 接入你的 `mini_harness`，录制 5 条涵盖不同场景（多轮搜索、报错重试、代码执行）的真实多轮轨迹保存至 `./labs/cassettes/`。
2. 编写 `pytest` 用例：把网络客户端和沙箱工具全部替换为抛出 `RuntimeError("Network disabled!")` 的哑对象，用 `STRICT` 模式重放全部 5 条 Cassette，断言总耗时 < 200ms 且每一步状态机跃迁、最终答案与原轨迹 **100% 一致**。
3. **常见坑点**：录制时务必在序列化前清洗 `Authorization` Header 与临时绝对路径（如随机 `/tmp/run_xxxx`），否则回放环境路径一变就会触发大面积 Cassette Miss。

### Lab 2：`Fork from Step k` 根因修复演练 + Error Taxonomy 统计表
1. 故意制造或从历史运行中收集 10~15 条失败轨迹（如上下文超长压缩丢了约束、工具返回空结果后陷入重复查询死循环），逐条人工阅读并打上 Failure Taxonomy 标签，用脚本输出按根因降序排列的帕累托统计表写入 `./notes/error-taxonomy.md`。
2. 针对占比最高的 1 类根因（例如压缩丢约束），使用 `fork_from_step(cassette, step_k)` 从出错前的最后一步切入替换修复后的策略，对比修复前后的输出与成本，并把该轨迹沉淀为下一节 `eval-harness-ci` 的首条回归测试用例。

## 7. 过关自检题（含折叠参考要点）

1. **离线 Mock Replay 能验证 Agent 系统哪几类改动？哪类改动会触发 Cassette 未命中（Miss），遇到未命中应该如何应对？**

<details>
<summary>参考思路与关键要点</summary>

- **极适合全量离线 Mock Replay 验证的改动**：状态机调度重构、日志/OTel 埋点升级、流式输出解析器改动、限流/重试框架重构、Token 计费统计逻辑——这些改动不改变向 LLM/工具发出的语义请求序列。
- **必然触发 Miss 的改动**：修改 System Prompt、更换底座模型、调整上下文压缩策略或修改工具 Schema——因为模型在第 $k$ 步生成的工具名或参数与历史录像不再一致。
- **应对策略**：基础设施重构保持 `STRICT` 报错以防意外回归；算法/Prompt 策略迭代则切到 `Fork from Step k`（前 $k-1$ 步严格回放复用，第 $k$ 步起放行真实模型与隔离只读/沙箱工具）或进入完整的自动化 Eval Harness 评测。

</details>

2. **为什么在做 Agent 质量迭代时，先通读 20~30 条失败轨迹做人工 Error Taxonomy，通常比一上来盲改 System Prompt 有效得多？**

<details>
<summary>参考思路与关键要点</summary>

- **避免治标不治本**：线上 60% 以上的 Agent 失败往往不是“模型不懂指令”，而是工程底座问题（如检索漏召回、工具返回被截断、上下文压缩扔掉了系统约束、JSON Schema 歧义或沙箱缺包）。对着这类故障狂加 Prompt 警告不仅无效，还会稀释模型注意力并引发新退化。
- **帕累托精准打击**：通过对真实轨迹归类排序，能一眼看出占比最大的 1~2 类系统性瓶颈，往往修好一个 Infra Bug 就能把整体成功率抬升 15%~30%，同时还能顺手产出一批高质量的针对性评测断言。

</details>

3. **`Fork from Step k` 调试模式相比每次从第 1 步重跑，在成本、速度和实验严谨性（控制变量）上有哪些不可替代的优势？**

<details>
<summary>参考思路与关键要点</summary>

- **成本与速度数量级下降**：跳过前面 $k-1$ 步昂贵的推理调用和耗时的外部检索/沙箱构建，直接以毫秒级、零 Token 成本把执行现场瞬移到故障触发点。
- **真正的控制变量（Controlled Experiment）**：如果每次从第 1 步重跑，第 2 步搜索结果轻微波动就可能导致整个路径漂移，根本无法判断第 10 步修好是因为“新策略生效”还是“碰巧前面抽到了更好的采样”；`Fork from Step k` 锁死了完全相同的前置历史与输入，让 A/B 对比具有极高信噪比。

</details>

4. **对于带有本地文件修改或数据库状态变化的 Coding Agent，仅仅录制 Tool 返回值 JSON 就能完美实现 `Fork from Step k` 吗？如果不能，还需要额外录制什么？**

<details>
<summary>参考思路与关键要点</summary>

- **不能**：Coding Agent 前 $k-1$ 步可能已经在 `/workspace` 里创建了 5 个文件、安装了一个 Python 包或修改了本地 SQLite。如果只重放了对话历史和工具返回的文本，从第 $k$ 步放行真实沙箱运行 `pytest` 时，工作区却是空的，导致环境状态与历史记忆撕裂。
- **完整解法**：必须同步做**环境状态快照**——例如每步记录 Git commit hash / 工作区 Diff 补丁（或结合上一节的 CoW 文件系统/MicroVM 快照），在 `Fork from Step k` 时同时把沙箱文件系统回滚恢复到第 $k-1$ 步结束时的精确快照。

</details>
