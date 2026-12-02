---
id: capstone-build
title: 端到端融合项目落地
titleEn: End-to-End Capstone Build
stage: 融合实战层
stageEn: Capstone Build
stageOrder: 2
order: 1
prereqs: [agentic-prefix-kv, constrained-decoding]
crossPrereqs: [minimal-harness, container-sandbox]
status: todo
deliverable: 选定 1 个 AI Infra × Agent Infra 融合项目完成架构设计、核心代码与自动化测试，可一键复现
---

# 端到端融合项目落地

> **定位**：简历上写“读过 vLLM 源码、用 LangGraph 搭过 Agent”几乎没有辨识度；但只要你拿出一个**打通上层 Agent 编排与底层推理/沙箱/RL 基础设施、代码整洁、有 2 轮以上实测消融提速与故障注入测试**的单卡可复现项目，面试就会从“被考八股”立刻反转成“你主导技术深挖”。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：单个零件再快（例如推理引擎快、沙箱快），如果接缝处各吹各的号，整台系统依然慢得要命；<strong>端到端融合项目（Capstone）</strong>的核心就是把前缀路由、格式守门员与并发限流器拧成一条有契约、可自证、扛得住故障的流水线。
- **生活类比（餐厅后厨的“接缝协定”）**：
  - **服务员（前缀路由）**：把老熟客带回刚才那位厨师窗口（命中前缀缓存），但发现该窗口排队太长就立刻分流到空闲窗口（防热点雪崩）；
  - **传菜质检（受限解码 Schema 守卫）**：端出去之前核对必填菜品是否齐备、盘子没碎（JSON 合法），不合规绝不放行给下游；
  - **门口限流员（并发准入控制）**：店里已经坐满最大接待量时，门口直接礼貌告知“客满请稍后再来”（Early Rejection 早拒保护），绝不把 500 人全塞进屋里导致谁都吃不上饭；并且无论客人在里面吃好还是中途掀桌报错，离桌时必须把空位还给排号机（`finally` 零泄漏）。
- **极简可跑玩具（14 行纯 Python 演示“字典排序防前缀破坏”最小契约）**：

```python
import hashlib, json
# 同一组工具如果每次序列化键顺序漂移，底层 Prefix Cache 命中率立刻跌到 0%
tools_a = {"read": "read file", "bash": "run shell"}
tools_b = {"bash": "run shell", "read": "read file"}
bad_h1 = hashlib.sha256(json.dumps(tools_a).encode()).hexdigest()[:12]
bad_h2 = hashlib.sha256(json.dumps(tools_b).encode()).hexdigest()[:12]
good_h1 = hashlib.sha256(json.dumps(tools_a, sort_keys=True).encode()).hexdigest()[:12]
good_h2 = hashlib.sha256(json.dumps(tools_b, sort_keys=True).encode()).hexdigest()[:12]
print(f"未排序哈希相等? {bad_h1 == bad_h2} ({bad_h1} vs {bad_h2})")
print(f"强排序哈希相等? {good_h1 == good_h2} ({good_h1} vs {good_h2})")
```

> 接下来进入 `§1` 与 `§2`，你将从 3 套单卡可落地的简历级融合项目 RFC 蓝图中选定 1 条主线，按工程规范做深做透。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

大厂 AI Infra / Agent Infra 实习面试筛选简历时，最核心的区分度只有一条：**你是“调包拼装侠”，还是解决过真实跨层系统瓶颈的工程师？**

- **纯应用 Demo 的硬伤**：只调云端 API 写几个 Prompt，不懂 KV Cache、受限解码、容器隔离与并发背压，遇到生产级延迟与稳定性问题完全无从下手。
- **纯理论复现的硬伤**：只写单个 Triton 算子或只刷公式，缺乏端到端负载驱动、可观测 Trace 与业务指标闭环，很难回答“你的优化在真实多轮 Agent 请求里收益多大”。
- **交叉融合项目的护城河**：把前 4 个阶段的硬能力收口到同一个真实仓库——**先写 RFC 定契约 → 跑通可测 MVP → 用 Profiler/Trace 找真瓶颈 → 做 2~3 轮有量化对照的优化 → 故障注入验收**。

```mermaid
flowchart LR
    A["Architecture RFC (目标 / 非目标 / SLO / 接口)"] --> B["最小闭环 MVP (单卡一键启动)"]
    B --> C["可观测探针 (OTel Trace + nsys / /metrics)"]
    C --> D["2-3 轮定量消融优化 (瓶颈驱动)"]
    D --> E["自动化测试与故障注入 CI (超时 / OOM / 重放)"]
    E --> F["交付给 capstone-bench (压测报告 + 展示站蒸馏)"]
```

## 2. 完整方法论：三大高辨识度融合项目 RFC 蓝图

下面给出 3 套均可在<strong>单张 NVIDIA GPU（12~24 GB）</strong>上完整落地的融合项目标准 RFC。**严禁贪多同时开两个**——任选 1 个最贴合你目标岗位的方向，做深、做稳、做成开源作品集。

### 2.1 方向 A：Agent-Aware 推理网关与 Durable Coding Harness（强烈推荐，单卡全栈出彩）

- **解决的核心跨层瓶颈**：多轮 Coding Agent 面临“前缀缓存被破坏 → 工具调用 JSON 失败重试 → Docker 沙箱冷启动慢 → 出错后无法断点重放”四重叠加延迟。
- **推荐模块树**：
  ```text
  agent-serving-stack/
  ├── gateway/            # 前缀哈希路由、并发限流、XGrammar Schema 注入、/metrics 采集
  ├── harness/            # Append-Only ContextCompiler、WAL Checkpoint 状态机、工具调度
  ├── sandbox/            # 预热 Docker Warm Pool、cgroup 限额、Egress 防护与僵尸清理
  ├── telemetry/          # 统一 OTel TraceContext（贯穿 Harness -> Gateway -> SGLang -> Docker）
  ├── eval/               # 30 题确定性代码修复评测集（pass@1 & pass^3 自动化回归）
  └── bench/              # 16 并发多轮压测脚本与消融报告生成
  ```
- **关键接口契约**：
  - `ContextCompiler.compile(state) -> CompiledPrompt`：保证静态前缀字节级稳定，输出 `prefix_hash` 供网关透传。
  - `AgentGateway.complete(prompt, json_schema, trace_ctx) -> CompletionResult`：按 `prefix_hash` 粘性路由至 SGLang/vLLM，开启 XGrammar 并在 Span 记录 `ttft_ms / tpot_ms / cached_tokens`。
  - `WarmSandboxPool.exec(cmd, timeout_s, idempotency_key) -> ExecResult`：从预热池 <50 ms 借出容器，支持基于幂等键防重放。
- **评测指标计划**：对比 Baseline（无前缀稳定 + Prompt 重试 + 每次冷启容器）与 Final Stack，验收 **P95 TTFT 下降 ≥ 60%、Tool Call 首跳合规率 100%、沙箱 P95 启动 < 60 ms、30 题 `pass^3` 不降反升**。

### 2.2 方向 B：从零手写带 Prefix Caching 与受限解码的极简推理引擎（偏 AI Infra 底层硬核）

- **解决的核心瓶颈**：打破对 vLLM/SGLang 的黑盒认知，用 ~1,500 行精炼 Python + Triton 证明你具备底层内存管理、连续批处理调度、算子融合与采样掩码全栈功底。
- **推荐模块树**：
  ```text
  mini-agent-engine/
  ├── engine/
  │   ├── kv_radix_pool.py    # 固定物理块池 + Radix Tree 前缀共享 + 引用计数 LRU 驱逐
  │   ├── scheduler.py        # Prefill/Decode Continuous Batching + LPM 最长前缀优先调度
  │   └── model_runner.py     # Qwen2.5 / Llama 权重加载、CUDA Graph Decode 捕获
  ├── kernels/
  │   ├── triton_rmsnorm_rope.py  # 融合 RMSNorm + RoPE Triton Kernel
  │   └── paged_attn_wrapper.py   # 对接 FlashInfer / Triton PagedAttention
  ├── constrained/
  │   └── fsm_masker.py       # 离线预编译词表位图掩码 + 后台线程重叠
  └── tests/                  # 精度对齐测试（vs HF Transformers 误差 < 1e-3）+ nsys 压测脚本
  ```
- **关键接口契约**：
  - `RadixKVPool.match_prefix(token_ids) -> (matched_blocks, remain_tokens)` 与 `evict_lru(num_blocks)`。
  - `Scheduler.schedule_step() -> BatchPlan`：支持 Chunked Prefill 预算切分与抢占恢复。
  - `FSMLogitsProcessor.prepare_mask_async(state_ids)`：与 GPU 模型前向并行。
- **评测指标计划**：记录 3 轮 `nsys` / `ncu` Profiling 演进曲线（① 朴素 HF `generate` → ② 自研 PagedKV + Continuous Batching → ③ 开启 RadixCache + Triton 融合算子 + CUDA Graph + FSM），在多轮 Agent 负载下实现吞吐提升 **≥ 4×** 且数值精度与原生 PyTorch 完全对齐。

### 2.3 方向 C：面向 Agentic RL 的高并发安全沙箱评测与 Rollout 底座（偏 Agent Infra × RL 交叉）

- **解决的核心瓶颈**：多轮 Coding RL 中 Rollout 与沙箱占据 80% 耗时，且极易出现容器风暴、长尾轨迹卡死和 Observation `loss_mask` 越界错位。
- **推荐模块树**：
  ```text
  agentic-rl-rollout/
  ├── rollout/            # 异步多轮 Rollout Worker、Oversampling 早停、Partial Rollout 队列
  ├── sandbox/            # 高并发 Warm Container Pool、Semaphore 背压、进程组强杀
  ├── verifier/           # 确定性单测打分器 + 奖励防作弊校验（禁止改写测试文件）
  ├── trajectory/         # 严格对齐的 Token-level loss_mask 构建器 + 边界单元测试
  └── trainer/            # 单卡 GRPO 更新闭环（LoRA + BF16）对接本地 vLLM/SGLang
  ```
- **关键接口契约**：
  - `AsyncRolloutPool.collect_groups(prompts, G=4, soft_timeout_s=30) -> list[TrajectoryGroup]`。
  - `TrajectoryBuilder.pack_with_mask(turns) -> (input_ids, loss_mask, reward)`：强断言所有 Observation Token 掩码为 0。
- **评测指标计划**：压测单机 64~128 并发 Rollout 吞吐（`trajectories/min`）、对比“无早停无暖池”与“暖池 + Oversampling 早停”的 P99 步长缩短比例（目标 **≥ 45%**），并在 0.5B/1.5B 模型上跑通 50 步 GRPO 奖励上升曲线。

### 2.4 三大方向选型决策矩阵

| 方向 | 最适配投递岗位 | 单卡落地风险 | 面试最具杀伤力的证据 |
| :--- | :--- | :--- | :--- |
| **方向 A（推荐）** | Agent Infra / AI 推理应用平台 / LLM Serving | **低**（依赖成熟引擎，易出完整端到端收益） | OTel 全链路瀑布图 + `pass^3` + TTFT 降 60%+ |
| **方向 B** | 推理引擎内核 / GPU 算子 / AI Infra 核心岗 | **中**（需严抠精度对齐与 CUDA Graph 边界） | `nsys` 3 轮演进火焰图 + 1,500 行干净自研引擎 |
| **方向 C** | 后训练 Infra / Agentic RL 平台 / 沙箱基础设施 | **中高**（高并发容器隔离与 RL 调参双向排错） | 高并发 `trajectories/min` 曲线 + `loss_mask` 消融 |

## 3. 工程实战与最小可运行模板

下面提供一个**跨层 Trace 贯通 + 前缀稳定编译 + 预热沙箱池 + 故障注入验收**的最小骨架（可直接运行，作为方向 A / C 的 MVP 启动模板）：

```python
"""Capstone 跨层骨架：统一 TraceContext + 稳定前缀编译 + 预热沙箱池 + 故障注入测试。"""
import asyncio
import hashlib
import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Span:
    name: str
    trace_id: str
    start_ms: float
    duration_ms: float = 0.0
    attrs: dict[str, str | int | float] = field(default_factory=dict)


class Tracer:
    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.spans: list[Span] = []

    def record(self, name: str, t0: float, **attrs: str | int | float) -> None:
        self.spans.append(Span(name, self.trace_id, t0 * 1000, (time.perf_counter() - t0) * 1000, attrs))


class StableContextCompiler:
    """保证静态区字节级不变、动态区严格尾置的上下文编译器。"""
    def __init__(self, system_prompt: str, tools: dict[str, str]) -> None:
        sorted_tools = "\n".join(f"{k}: {tools[k]}" for k in sorted(tools))
        self.static_prefix = f"[SYS]\n{system_prompt}\n[TOOLS]\n{sorted_tools}\n"
        self.prefix_hash = hashlib.sha256(self.static_prefix.encode()).hexdigest()[:16]

    def compile(self, history: list[tuple[str, str]], step_meta: str) -> tuple[str, str]:
        body = "".join(f"[{role}] {text}\n" for role, text in history)
        # 动态元信息仅放末尾，绝不污染静态前缀与已缓存历史
        return f"{self.static_prefix}{body}[META] {step_meta}\n", self.prefix_hash


class WarmSandboxPool:
    """带 Semaphore 背压、单次硬超时与异常自动回收的预热沙箱池骨架。"""
    def __init__(self, size: int = 4) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        for i in range(size):
            self._queue.put_nowait(f"warm-box-{i}")

    async def exec_isolated(self, cmd: str, timeout_s: float, tracer: Tracer) -> dict[str, str | bool]:
        t0 = time.perf_counter()
        box_id = await self._queue.get()
        healthy = True
        try:
            async def _fake_run() -> str:
                delay = 0.25 if "SLOW" in cmd else 0.02
                await asyncio.sleep(delay)
                return f"ok:{cmd}"

            out = await asyncio.wait_for(_fake_run(), timeout=timeout_s)
            return {"ok": True, "box": box_id, "stdout": out}
        except asyncio.TimeoutError:
            healthy = False  # 超时容器必须销毁重建，绝不带脏进程回池
            return {"ok": False, "box": box_id, "stdout": "TIMEOUT_KILLED"}
        finally:
            replacement = box_id if healthy else f"fresh-box-{uuid.uuid4().hex[:4]}"
            self._queue.put_nowait(replacement)
            tracer.record("sandbox.exec", t0, box=box_id, healthy=int(healthy))


async def run_smoke_and_fault_injection() -> None:
    compiler = StableContextCompiler("Be concise.", {"bash": "run cmd", "read": "read file"})
    pool = WarmSandboxPool(size=2)
    tracer = Tracer()

    # 1) 验证跨轮编译前缀哈希 100% 稳定
    p1, h1 = compiler.compile([("user", "fix bug")], "step=1 ts=100")
    p2, h2 = compiler.compile([("user", "fix bug"), ("obs", "fail")], "step=2 ts=105")
    assert h1 == h2 and p2.startswith(compiler.static_prefix)

    # 2) 故障注入：正常命令 + 故意超时命令并发执行，验证超时容器被替换且不泄漏槽位
    res_ok, res_timeout = await asyncio.gather(
        pool.exec_isolated("pytest -q", timeout_s=0.1, tracer=tracer),
        pool.exec_isolated("SLOW_INFINITE_LOOP", timeout_s=0.05, tracer=tracer),
    )
    assert res_ok["ok"] is True and res_timeout["ok"] is False
    assert pool._queue.qsize() == 2, "Sandbox slot leaked after timeout!"
    for sp in tracer.spans:
        print(f"trace={sp.trace_id} | span={sp.name:<13} | dur={sp.duration_ms:5.1f}ms | attrs={sp.attrs}")


if __name__ == "__main__":
    asyncio.run(run_smoke_and_fault_injection())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `HuaizhengZhang/AI-Infra-from-Zero-to-Hero` 沉淀的 MLSys 系统工程方法论（**负载画像 → 瓶颈定位 → 清晰抽象边界 → 可复现消融**）与 `adongwanai/AgentGuide` 总结的 Agent 工程栈演进规律（**可控 FSM 循环 → 上下文编译纪律 → 强隔离沙箱 → 全链路观测 → `pass^k` 回归门禁**）合流，能提炼出简历级融合项目（Capstone）的核心设计第一性原理：

> **高辨识度项目的护城河不在“调用了多少个热门框架”，而在于你在组件接缝处定义的跨层契约（Cross-Layer Contract）**——让上层 Agent 纪律真正解锁底层 Infra 极限性能，同时用底层确定性机制兜住上层随机生成风险。

结合本节点第 2 节的 RFC 落地框架，以下将 GitHub 上含金量最高的开源基础设施按**三大简历级融合蓝图**重新组装，帮助你在单张 12–24 GB GPU 上精准选型、只开一条主线做深做透：

| 融合蓝图 | 标杆开源栈合流配方 | 重点攻克的跨层接缝契约 | 必交量化验收证据 |
| :--- | :--- | :--- | :--- |
| **蓝图 A · Agentic Serving 与 Prefix/KV 协同栈**（对应第 2.1 节方向 A） | `learn-claude-code` / Append-Only `ContextCompiler` + `vllm` / `sglang`（RadixAttention）+ `LMCache` / `vllm-continuum` + `mlc-ai/xgrammar` | ① 静态前缀字节级幂等（解锁 85%+ 命中率）；② 工具等待期 `program_id` TTL 保活或 DRAM 异步卸载；③ Schema 绑定 `thought` 前置消除 JSON 重试风暴 | 16 并发 10 轮负载下 Warm P95 TTFT 降 $\ge 60\%$、显存超售削峰 $\ge 40\%$、Tool 首跳合规率 100%（ITL 损耗 $<3\%$） |
| **蓝图 B · 加固 MicroVM/容器评测与重放平台**（生产 Agent Infra 标杆） | `mini-swe-agent` / `OpenHands` 事件循环 + `OpenSandbox` / `Firecracker` 暖池快照 + `langfuse` / OTel 全链路 Trace + `inspect_ai` / `tau-bench` `pass^k` 门禁 | ① Reasoning 与 Execution 物理隔离（只读根镜 + Egress 代理 + cgroup）；② W3C `traceparent` 贯穿 LLM→沙箱；③ WAL 幂等键断点重放 + 线上 Trace 直转 `pass^3` CI 回归集 | 沙箱 P95 交付 $<60\text{ ms}$、3 类故障注入（死循环/OOM/进程崩溃）零槽位泄漏与零重复副作用、30 题 `pass^3` 自动回归报告 |
| **蓝图 C · 单卡多轮 Agentic RL 最小闭环**（对应第 2.3 节方向 C） | `verl` / `Agent-R1` GRPO 引擎 + 严格 Observation Loss Mask + `vllm` 多轮 Rollout + 沙箱化代码单测 Verifier | ① 沙箱确定性单测直接复用为防作弊 Verifier；② 多轮轨迹构造器强制断言所有 Observation 位 `loss_mask=0` 且移位零错位；③ 暖池 + Oversampling 早停削平长尾等待 | 单卡 0.5B/1.5B（LoRA+BF16）50 步验证集准确率显著上升、Mask 开/关消融清晰复现 KL 发散对照、Rollout 吞吐提升 $\ge 1.5\times$ |

*注：若目标岗位强偏向 GPU 算子与引擎内核（第 2.2 节方向 B），则以 `GeeeekExplorer/nano-vllm` + `sgl-project/mini-sglang` + `mlc-ai/xgrammar` 作为对照蓝本，用 ~1,500 行 Python/Triton 手写精简引擎并配 3 轮 `nsys` 火焰图演进。*

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

真正把多个开源仓库融成一台稳健系统时，90% 的硬核设计与面试深挖点都集中在**三个核心接缝源码路径**上：

#### 1) 蓝图 A 接缝：`learn-claude-code` × `sglang`/`vllm` × `LMCache`/`vllm-continuum` × `xgrammar`

- **上层前缀与受限解码契约**：借鉴 `shareAI-lab/learn-claude-code` 极简循环构建 `ContextCompiler`，在序列化 Tool Schema 时强制 `json.dumps(..., sort_keys=True)` 且仅在历史末尾追加 `[META]` 动态步数，将 `prefix_hash` 注入请求头；请求打向 SGLang（`python/sglang/srt/constrained/xgrammar_backend.py`）或 vLLM 时附带缓存后的 JSON Schema，确保**受限解码的首编缓存命中**且不因动态系统提示破坏 Radix Tree。
- **工具等待期 KV 保活与卸载接缝**：单卡显存吃紧时，可通过两条正交路线二选一或联调——① 挂载 `LMCache/LMCache` 的 vLLM Connector（`lmcache/integration/vllm/`），利用锁页 Host DRAM 异步接收等待期分块 KV（`chunk_size=256`）；② 借鉴 `Hanchenli/vllm-continuum` 在请求头透传会话 `program_id`，为预计短停顿（1–5 s）的沙箱调用赋予有界 KV TTL 保活。
- **核心工程取舍**：`ContextCompiler` 在上下文逼近窗口上限时**严禁每轮滑动丢弃最老 1 条消息**（滑窗会使前缀起点每轮左移，导致前缀缓存命中率归零），必须改为**离散 Compaction Checkpoint**，一次性折叠历史再稳定命中后续多轮。

#### 2) 蓝图 B 接缝：`mini-swe-agent`/`OpenHands` × `OpenSandbox`/`Firecracker` × `langfuse`/`OTel` × `inspect_ai`/`tau-bench`

- **Harness 极简主义 vs 事件流运行时**：对照精读 `SWE-agent/mini-swe-agent`（~100 行纯 Python + Bash 循环即在 SWE-bench Verified 拿高分，证明干净的观察反馈与状态闭环远胜花哨多角色 Prompt）与 `OpenHands/OpenHands`（完整 `EventStream` + `ActionExecutionServer` 远程沙箱协议，适合多租户审计与断点重放）。单人 Capstone 建议采取 **mini-swe-agent 的极简决策内核 + OpenHands 的显式 WAL 事件日志与隔离执行边界**。
- **沙箱暖池与观测/评测接缝**：参考 `opensandbox-group/OpenSandbox` 与 `firecracker-microvm/firecracker` 的快照预热模式（单机开发可用只读根镜 + cgroup + Docker Warm Pool 实现 $<50\text{ ms}$ 交付，架构 RFC 中明确无缝演进至 Firecracker Memory Snapshot 的接口抽象）。通过 OpenTelemetry Python SDK 注入统一 `trace_id`，把 Harness 决策、网关 TTFT/Cached Tokens、沙箱执行时长上报至 `langfuse/langfuse`；并建立一键导出脚本，将线上失败 Trace 转化为 `UKGovernmentBEIS/inspect_ai` 或 `sierra-research/tau-bench` 风格的 $k=3$ 自动化回归任务，在每次代码或 Prompt 改动后校验 `pass^3` 不回退。
- **核心工程取舍**：超时或触发 OOM 的容器绝对不能简单 `exec` 复用回池（残留僵尸子进程或脏文件系统会污染下一次评测），必须像第 3 节 `WarmSandboxPool` 那样标记 `healthy=False` 异步销毁并补发干净实例。

#### 3) 蓝图 C 接缝：`verl`/`Agent-R1` × `vllm` Rollout × 沙箱 Verifier

- **单卡显存不爆的最小闭环技巧**：生产级 `volcengine/verl` 的全参 3D-HybridEngine 通常跑在 8 卡以上，但单卡 12–24 GB 完全可以复现其完整算法与系统不变量：采用 `Qwen2.5-0.5B/1.5B` + BF16 + LoRA + Gradient Checkpointing，借鉴 `AgentR1/Agent-R1` 的多轮 `ToolEnv` 构造器将每轮生成的 `(token_ids, action_mask)` 打包，通过 `vllm`（按需睡眠/释放 KV 或轻量 LoRA 热切换）生成 $G=4\sim 8$ 组轨迹，送入带硬超时与防改测试文件校验的沙箱单测 Verifier 计算二值/格式组合奖励，再执行 GRPO 策略更新。
- **核心工程取舍**：在单卡闭环中不要盲目追求大 Batch 吞吐，而应把测试重点放在**高并发沙箱背压防崩溃**、<strong>长尾轨迹早停（Oversampling）</strong>以及**严格关闭/开启 Observation Loss Mask 的对照消融**——这三项正是后训练 Infra 面试最具区分度的真问题。

### 4.3 工程规范、经典基准与跨阶段衔接

结合 `AI-Infra-from-Zero-to-Hero` 与 `AgentGuide` 的生产级交付标准，一个能扛住资深面试官 30 分钟代码走读的 Capstone 仓库必须守住四条工程红线：

1. **RFC 先行（Design-Before-Code）**：动工前在 `docs/rfc.md` 写明背景痛点、**明确 Non-Goals（防范围失控）**、核心接口签名、4 个定量 SLO 指标以及预期故障模式。
2. **故障注入作为一等公民测试**：除正常路径单测外，必须在 `tests/test_fault_injection.py` 自动化注入至少 3 类混沌故障——工具死循环超时（验证进程组强杀与槽位归还）、下游推理 503/限流（验证退避与熔断快败）、Worker 进程崩溃重启（验证 WAL Checkpoint 与幂等键不重复扣费）。
3. **经典基准作为防回归护栏**：切忌“延迟降了 50%，准确率暗跌 20%”。必须将 30 题以上确定性回归集（参考 SWE-bench 轻量自建 Python 修复集或 `tau-bench` 多轮工具测试集）纳入评测管线，同步输出 `pass@1`、`pass^3` 与首跳合规率。
4. **Commit 级瓶颈演进史**：保留 `B0`（Baseline）→ `O1` → `O2` → `O3` 每一轮由 Profiler / OTel Trace 驱动的独立 Git Commit 与前后数据快照，让面试官亲眼看到你是如何一步步定位并拔掉瓶颈的。

#### 跨阶段衔接地图

- **上游三大交叉核心技术底座**：直接承接 [`agentic-prefix-kv`](/notes/05-capstone-and-internship/agentic-prefix-kv/)（前缀与分层 KV 协同）、[`constrained-decoding`](/notes/05-capstone-and-internship/constrained-decoding/)（XGrammar 受限解码）与 [`agentic-rl-infra`](/notes/05-capstone-and-internship/agentic-rl-infra/)（verl/AReaL/GRPO 多轮闭环）。
- **下游压测验收与作品集发布**：项目 MVP 与故障注入跑通后，立即进入 [`capstone-bench`](/notes/05-capstone-and-internship/capstone-bench/) 完成科学单变量消融压测、三层 Trace 证据采集与 `kanzaler123.github.io` 展示站蒸馏发布。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 系统工程指南 | **AI-Infra-from-Zero-to-Hero** | MLSys 系统设计方法论、负载刻画、瓶颈驱动优化与生产实践全景 | [`HuaizhengZhang/AI-Infra-from-Zero-to-Hero`](https://github.com/HuaizhengZhang/AI-Infra-from-Zero-to-Hero) |
| Agent 工程指南 | **AgentGuide** | Agent 工程栈演进、Context 纪律、沙箱隔离、观测与评测体系设计 | [`adongwanai/AgentGuide`](https://github.com/adongwanai/AgentGuide) |
| 蓝图 A 核心栈 | **learn-claude-code × SGLang/vLLM × LMCache/Continuum × XGrammar** | Append-Only 上下文编译、前缀路由、工具期 KV 保活/DRAM 卸载与零重试受限解码 | [`shareAI-lab/learn-claude-code`](https://github.com/shareAI-lab/learn-claude-code) · [`LMCache/LMCache`](https://github.com/LMCache/LMCache) · [`mlc-ai/xgrammar`](https://github.com/mlc-ai/xgrammar) |
| 蓝图 B 核心栈 | **mini-swe-agent/OpenHands × OpenSandbox/Firecracker × Langfuse × Inspect AI/τ-bench** | 极简循环 vs 事件流运行时、预热快照沙箱、全链路 OTel Trace 与 `pass^k` CI 门禁 | [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) · [`opensandbox-group/OpenSandbox`](https://github.com/opensandbox-group/OpenSandbox) · [`UKGovernmentBEIS/inspect_ai`](https://github.com/UKGovernmentBEIS/inspect_ai) |
| 蓝图 C 核心栈 | **verl × Agent-R1 × vLLM** | 单卡 LoRA 多轮 GRPO、严格 Observation Loss Mask、沙箱确定性 Verifier 与异步 Rollout | [`volcengine/verl`](https://github.com/volcengine/verl) · [`AgentR1/Agent-R1`](https://github.com/AgentR1/Agent-R1) |

## 5. 知识掌握清单
- [ ] 明确选定方向 A / B / C 之一，并写出清晰的 **2 页 Architecture RFC**（含背景、非目标、接口契约、SLO 目标与风险清单）
- [ ] 代码仓具备清晰分层目录结构、`pyproject.toml` 依赖锁与一条命令即可复现的 `README.md`
- [ ] 核心路径贯通统一可观测 Trace ID，可导出单请求端到端阶段耗时拆解
- [ ] 核心模块（前缀编译器、FSM 掩码器、沙箱池或 `loss_mask`）覆盖自动化单元测试
- [ ] 完成至少 3 类故障注入测试（工具超时、下游推理 503/限流、显存或槽位打满背压），确认零资源泄漏
- [ ] 完成至少 **2 轮由 Profiling/Trace 证据驱动的系统优化**，每次优化对应独立 Git Commit 与前后数据记录
- [ ] 准备 30 题以上确定性自动化 Eval 回归集，确保系统性能优化没有暗中牺牲任务准确率

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node capstone-build` 观察红灯（`TODO`），在 `labs/exercise.py` 串联前缀感知路由、JSON Schema 守卫与有界并发准入流水线直到全绿，再用 `--mode bugs` 复现热点雪崩与异常槽位泄漏（参考实现见 `labs/solution.py`）。

### Lab 1：完成 2 页 Architecture RFC 与可测 MVP 骨架
- **执行步骤**：在 `./notes/design-doc.md` 写完你选定方向的 RFC（必须包含 Mermaid 架构图、核心数据结构定义、4 个定量 SLO 指标以及“本期明确不做什么”的 Non-Goals），并在独立项目目录或 `./labs/capstone/` 跑通端到端最小闭环与 `pytest` 冒烟测试。
- **验收标准**：他人（或换一个干净虚拟环境）仅按 `README.md` 在 **10 分钟内**即可启动服务并跑通 1 条端到端请求与全部核心单测。

### Lab 2：完成 2 轮瓶颈优化与混沌故障注入闭环
- **执行步骤**：先在 MVP 上跑出 Baseline（`B0`）的性能与 Trace 数据，找出耗时占比最高的 Top-2 瓶颈，分别实施 2 轮针对性优化（`O1`、`O2`），并在 `tests/test_fault_injection.py` 中注入“工具死循环超时”“并发瞬时 3× 突增”“进程崩溃重放恢复”三种故障。
- **定量验收标准（基线透明 + 可复现消融）**：完整公开强基线 `B0` 的模型规格、硬件型号、并发配置与吞吐/延迟绝对值（避免靠“故意写慢的基线”刷出虚高的相对百分比）；2 轮优化 `O1/O2` 均需在相同确定性工作负载下重复测量并给出 P50/P95 延迟与吞吐的显著改善证据（附 Trace 瓶颈转移图）；全部故障注入用例通过且验证无僵尸容器、无重复扣费/非幂等副作用。

## 7. 过关自检题（含折叠参考要点）

1. **请用 3 分钟“电梯演讲”结构，讲清你的融合项目解决了什么跨层痛点、对比过哪些备选架构、最终方案的已知局限是什么？**

<details><summary>参考思路与定量要点</summary>

- **推荐 4 段式结构（总计 180 秒）**：
  1. **痛点量化（30s）**：给出具体负载（如 16 并发 10 轮 Coding Agent）下 Baseline 的数字（TTFT、失败重试率、沙箱冷启耗时）。
  2. **跨层协同解法（60s）**：强调上下层联动（如上层 `ContextCompiler` 稳定前缀 + 网关前缀哈希路由 + 底层 RadixAttention/XGrammar/暖池沙箱），说明为何单靠上层或底层解决不了。
  3. **实测收益与代价（60s）**：报出 2 轮消融前后数据及付出的工程代价（如预热池常驻内存、首编译时间）。
  4. **诚实的已知局限（30s）**：例如当前仅在单卡验证、跨机多实例还未引入 RDMA KV 迁移——主动暴露边界反而展现成熟工程判断力。

</details>

2. **如果面试官质疑“你这只是把 SGLang 和 Docker 拼在了一起”，你如何证明其中真实的系统设计深度？**

<details><summary>参考思路与定量要点</summary>

- 展示**组件边界之间的“契约设计”与“反直觉故障修复”**：
  - 例如：如何保证多轮工具输出截断幂等而不破坏 Radix 前缀；如何用统一 `trace_id` 串联 HTTP 网关、引擎 `/metrics` 与容器 cgroup 统计；如何处理超时强杀容器后的槽位泄漏与 WAL 幂等重放；以及你通过 `nsys`/OTel 发现并修掉的一个真实性能反直觉点（如 JSON 序列化阻塞事件循环或动态时间戳毁掉 85% 命中率）。

</details>

3. **为什么我们在落地融合项目时强制要求配套一个 30 题自动化 Eval 回归集，而不是只看吞吐和延迟？**

<details><summary>参考思路与定量要点</summary>

- 在 LLM/Agent 系统里，许多底层优化（如激进的上下文截断、不合理的受限解码 Schema、INT4/FP8 量化、或异步 RL 过高的 Off-Policy 滞后）极易造成<strong>“延迟降了 50%，但任务真实通过率跌了 20%”的静默质量回退</strong>。
- 只有把系统指标（TTFT/TPOT/QPS）与业务可靠性指标（`pass@1`、`pass^3`、格式首跳合规率）绑在同一份消融表里，才能向面试官证明你的优化是严格帕累托改进。

</details>

4. **你的项目如果从单卡 16 并发扩展到 8 机 64 卡、1000 并发生产环境，哪三个模块会最先撑不住？分别怎么演进？**

<details><summary>参考思路与定量要点</summary>

- ① **单机状态存储（SQLite/内存队列）**：演进为 Postgres/Redis Streams + 分布式 WAL（Temporal/DBOS 模式）支持多 Worker 故障接管。
- ② **单机前缀路由与 HBM KV 容量**：演进为分布式 Prefix-Aware Router（带 Bounded-Load 防热点）+ LMCache/Mooncake 分布式 DRAM/RDMA KV 池 + PD 分离。
- ③ **本地 Docker Daemon 沙箱池**：演进为独立无状态沙箱计算集群（Firecracker MicroVM / Kata / gVisor）+ 异步镜像快照预热与统一 Egress 代理审计。

</details>
