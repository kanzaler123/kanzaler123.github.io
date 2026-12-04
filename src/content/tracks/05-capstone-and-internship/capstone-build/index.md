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

### 0.4 初学者高频误区 vs 真实系统（Myth vs Reality）

| 常见直觉误区（Myth） | 真实生产系统物理现实（Reality） | 工程后果与反制铁律 |
| :--- | :--- | :--- |
| **误区 1**：“把 SGLang、LangGraph 和 Docker 拼成一个能跑的 Demo 仓库，就能在面试中证明 AI Infra 实力。” | 面试官 3 分钟就会问穿“接缝契约”——你是否保证了前缀字节级稳定？工具超时强杀会不会漏掉容器槽位？优化前后有没有 `nsys`/OTel 归因？没有量化证据的胶水 Demo 辨识度几乎为零。 | 严守 **RFC 先行 → 单卡 MVP → 全链路 Trace 找真瓶颈 → 2–3 轮独立 Commit 消融优化 → 3 类故障注入测试** 五步工程闭环。 |
| **误区 2**：“同时做三个方向（自研推理引擎 + 多租户沙箱 + Agentic RL）放在同一份简历里显得最全面。” | 单人有限时间同时开多条线的结果必然是全线停留在“Hello World 玩具态”，没有任何一项经得起 5 层源码与压测深挖。 | **严禁贪多！** 聚焦 1 个最匹配目标岗位的蓝图（A / B / C）做到生产级干净度、一键复现与完整瓶颈迁移曲线。 |
| **误区 3**：“工具超时了把容器从池里归还继续给下一条请求用，或者直接写个滑动窗口丢掉最老的对话消息省显存，很简单吧？” | ① 超时容器里往往残留僵尸进程与被写脏的临时文件，直接归还会引发跨任务数据污染与内存缓慢泄漏；② 每轮滑窗丢最老消息会让序列起点逐轮偏移，**直接把 Radix Prefix Cache 命中率打回 0%**！ | 超时/OOM 容器必须标记 `healthy=False` 销毁补新且在 `finally` 归还槽位；上下文超限必须用**离散 Compaction Checkpoint** 而非逐轮滑窗。 |
| **误区 4**：“系统吞吐和延迟优化了 70%，这轮迭代就可以直接合入主干发版。” | 激进截断上下文、不合理的 JSON Schema 强约束或过度量化，经常导致<strong>“快了一倍，但 30 题代码修复 `pass^3` 暗跌 18%”</strong>的静默质量回归！ | 必须把系统指标（P50/P95/P99、Cache Hit）与确定性业务 Eval（`pass@1`、`pass^3`、格式首跳合规率）绑在同一份消融报告里联合卡门禁。 |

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

### 2.5 手算演练（Worked Numerical Walkthrough）：16 并发 10 轮 Coding Agent 瀑布账本与 Amdahl 瓶颈迁移

以<strong>方向 A（Agent-Aware 推理网关 + Durable Coding Harness）</strong>在单张 RTX 4090（24 GB）部署 `Qwen2.5-7B-Instruct` 跑 16 并发、10 轮代码修复任务为例，用 **Amdahl 定律逐轮拆解墙钟时间**，亲眼看清为什么必须跨层联动、单改一层永远不够：

假设单条 10 轮任务初始 `B0 Baseline` 每轮平均耗时组成（单任务总墙钟 **26.70 s**）：

| 优化阶段 | 每轮 Prefill / TTFT | 每轮 Decode | 每轮 Sandbox 执行 | 格式失败重试浪费 | 单轮均值 | 10 轮整条任务墙钟 | 相对 `B0` 提速 | 当前头号瓶颈（占比） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0` Baseline**（无稳定前缀 + Prompt 重试 + 每次冷启容器） | 820 ms (30.7%) | 650 ms (24.3%) | 720 ms (27.0%) | 480 ms (18.0%) | 2,670 ms | **26.70 s** | `1.00×` | **Prefill 重复算（30.7%）** |
| **`O1` + 稳定前缀编译 & RadixCache**（缓存命中 `8% -> 89%`） | **210 ms** (-74%) | 640 ms | 710 ms | 450 ms | 2,010 ms | **20.10 s** | **`1.33×`** | 瓶颈迁移 → **冷启沙箱（35.3%）** |
| **`O2` + XGrammar 受限解码**（首跳合规 `84% -> 100%`） | 215 ms | 655 ms (+2.3% ITL 税) | 705 ms | **0 ms** (-100%) | 1,575 ms | **15.75 s** | **`1.70×`** | 瓶颈迁移 → **冷启沙箱（44.8%）** |
| **`O3` + Warm Sandbox Pool**（冷启 `625 ms -> 25 ms`） | 212 ms | 650 ms | **95 ms** (-87%) | 0 ms | 957 ms | **9.57 s** | **`2.79×`** | 终态主导 → **纯 GPU Decode（67.9%）** |

- **Amdahl 定律核心洞察**：
  1. 如果只做底层推理优化（`O1` 把 Prefill 砍掉 74%），整条 10 轮任务只提速 $26.70 / 20.10 = \mathbf{1.33\times}$，因为剩下的冷启沙箱与格式重试立刻膨胀成 58% 的新瓶颈；
  2. `O2` 虽然给纯 Decode 带来 `+15 ms/轮（+2.3%）` 的微观掩码税，却一刀切掉 `450 ms/轮` 的重试垃圾时间，净省 `435 ms/轮`，展现最地道的系统 Trade-off；
  3. 当完成跨层三连击 `O1 -> O2 -> O3` 后，端到端墙钟压降 **64.2%（提速 2.79×）**，且此时 **67.9% 的剩余时间已纯由 GPU 物理 Decode 带宽决定**——你可以坦然告诉面试官“继续优化网关或沙箱已触及 Amdahl 边际递减墙，下一代 2× 收益必须转向 FP8/Speculative Decoding”。

### 2.6 选型决策树与临界拐点矩阵（Decision Tree & Scaling Thresholds）

```mermaid
flowchart TD
    S0["单张 12-24 GB GPU 选定融合 Capstone 蓝图"] --> Q1{"目标岗位核心技术栈?"}
    Q1 -->|"Agent Infra / AI 推理应用平台 / 通用全栈"| A["选蓝图 A: Agent-Aware 推理网关 + Durable Coding Harness"]
    Q1 -->|"推理引擎内核 / GPU 算子 / 高性能 Serving"| B["选蓝图 B: 1,500 行自研 PagedKV + Radix + Triton + FSM 引擎"]
    Q1 -->|"后训练 Infra / Agentic RL / 评测沙箱平台"| C["选蓝图 C: 高并发 Warm Sandbox + TITO 多轮 GRPO 闭环"]
    A --> GATE["统一交付铁律: RFC + 1 条命令复现 + 3 类故障注入 + 30 题 Eval"]
    B --> GATE
    C --> GATE
    GATE --> NEXT["进入 capstone-bench 完成 B0->O3 消融与站点蒸馏"]
```

| 蓝图选型维度 | 蓝图 A（推理网关 + Harness） | 蓝图 B（自研迷你推理引擎） | 蓝图 C（RL Rollout + 沙箱） |
| :--- | :--- | :--- | :--- |
| **最小硬件门槛** | 1× 12–24 GB GPU + Docker | 1× 16–24 GB GPU（支持 Triton） | 1× 16–24 GB GPU + Docker |
| **核心自研代码量** | ~1,200–2,000 行 Python/Asyncio | ~1,200–1,800 行 Python/Triton | ~1,200–1,800 行 Python/PyTorch |
| **最怕踩的工程暗礁** | 静默破坏前缀缓存 / 沙箱槽位泄漏 | CUDA Graph 变长捕捉报错 / 精度漂移 | Observation `loss_mask` 越界 / 容器风暴 |
| **3 分钟面试王牌截图** | OTel 10 轮瀑布对比图 + `pass^3` 表 | 3 轮 `nsys` 火焰图 + 误差 `< 1e-3` 报告 | Mask 开/关 KL 消融曲线 + 并发 `traj/min` |

### 2.7 生产事故与排障手册（Production War Stories & Debugging Playbook）

#### 事故 1：工具列表无序序列化 + 动态时间戳置顶，悄无声息把前缀命中率砸成 0%
- **故障现象**：蓝图 A 接入 SGLang RadixAttention 后，理论上 10 轮对话共享 4,096 tokens 的 System Prompt + Tool Schema 应拿到 85%+ 命中率，但压测 `/metrics` 显示 `cache_hit_rate` 死死钉在 **0.0%**，P95 TTFT 纹丝未降。
- **第一性原理根因**：两个高频隐蔽写法合谋毁掉了字节级前缀稳定——① Python 从集合或动态插件注册表拼装工具 JSON 时未传 `sort_keys=True`，导致不同 Worker 顺序漂移；② 研发习惯性地在 System Prompt 第一行塞了 `Current time: 2026-05-01 14:23:08`，哪怕只变了 1 秒，Token 索引 `t=5` 即分叉，后续 4,090 个 Token 的 KV 缓存全部作废！
- **排障定位与永久修复**：
  1. 在 `ContextCompiler` 中落盘相邻两轮的原始 Prompt 文本与 `token_ids`，用 `difflib` 找出首个分叉 Token 索引 `first_diff_idx`；
  2. 强制规定：**静态区（System + 强排序 Tools）绝不含时间/随机 ID**，所有动态元数据（`step_id`、`timestamp`、剩余预算）一律尾置到最新一轮用户/观察消息末尾；并在 CI 单测中断言 `p2.startswith(compiler.static_prefix)` 与相邻两轮 `prefix_hash` 恒等。

#### 事故 2：沙箱超时未走 `finally` 归还重建，跑满 10 分钟后整个平台死锁归零
- **故障现象**：压测蓝图 A / C 的 16 并发多轮任务时，前 5 分钟吞吐丝滑，从第 6 分钟开始吞吐逐分钟台阶式下跌，第 10 分钟彻底归零，所有请求卡死在 `await pool._queue.get()` 永不返回，但 CPU 与 GPU 利用率都是 0%。
- **第一性原理根因**：代码在 `try:` 块里借出预热容器槽位执行 `asyncio.wait_for(...)`，遇到 `asyncio.TimeoutError` 或异常取消（`CancelledError`）时在 `except` 中直接 `return` 或重新抛出，**忘记把替代的新干净容器放回队列**！每死循环 1 个任务就永久蒸发 1 个槽位，8 次超时后 8 槽预热池彻底掏空、全网死锁！
- **排障定位与永久修复**：
  1. 暴露 Prometheus 指标 `sandbox_pool_available + sandbox_pool_in_use`，一眼发现两者之和小于初始化总量 `pool_size`（铁证槽位泄漏）；
  2. 严格按第 3 节 `WarmSandboxPool` 范式，把资源归还与脏容器销毁重建逻辑放进 **`finally:` 块（并屏蔽或妥善处理 `CancelledError`）**；在 `tests/test_fault_injection.py` 中连续注入 20 次超时与异常取消，强断言 `pool.qsize() == initial_size` 且宿主机零残留僵尸容器。

#### 事故 3：优化延迟后忘了挂 Eval 回归门禁，上线发现 `pass^3` 暴跌 19%
- **故障现象**：某同学为了把 10 轮 Coding Agent P95 总耗时再压 30%，做了两项改动：① 把超过 1,000 字符的 `pytest` 报错栈暴力截断只留前 200 字符；② 把 JSON Schema 的 `"thought"` 字段删掉直接输出 `"patch"`。延迟指标极其亮眼，结果面试前试跑 30 题回归集，`pass@1` 从 83% 跌到 67%，`pass^3` 更是从 57% 暴跌至 30%！
- **第一性原理根因**：`pytest` 最关键的 `AssertionError` 与具体行号几乎全在 Traceback 末尾（截断头 200 字符恰好把真正报错砍没了！）；删除 `"thought"` 字段又剥夺了模型的因果推理空间。
- **排障定位与永久修复**：
  1. 对照 `B0` 与最新 Commit 在 30 题确定性回归集上的失败 Trace，定位到全是“看不到报错尾部 + 盲目乱改代码”；
  2. 工具输出截断改为 **“头尾保留 + 全量落盘给文件句柄”**（保留头 20 行 + 尾 60 行报错关键帧），恢复 `"thought"` 首字段，并在 CI 中设立硬性帕累托门禁：任何性能优化若导致 `pass@1` 下降 $> 2\%$ 或 `pass^3` 回退，直接阻断合并。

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

### 本节实验预期定量输出对照表

| 运行脚本 / 实验环节 | 关键观察指标 | 健康参考值 | 异常信号与排查指向 |
| :--- | :--- | :--- | :--- |
| `0` 节字典排序玩具 | 未排序 vs 强排序工具集 SHA-256 前缀哈希 | 未排序 `False`（缓存归零）\| 强排序 `True`（100% 稳定） | 任何跨进程/跨轮次动态键顺序都会打穿 Radix Tree |
| 本节 `run_smoke_and_fault_injection()` | 前缀断言 + 故障注入后 `pool._queue.qsize()` + OTel Spans | 正常命令 `healthy=1`，超时命令 `healthy=0` 被替换，最终槽位数恒为 `2` | 若报 `Sandbox slot leaked`，检查 `finally` 归还与异步取消边界 |
| Tier 0 Kata (`capstone-build`) | 前缀路由 + Schema 守卫 + 有界并发准入全链路 | 红转绿全过；`--mode bugs` 清晰复现热点打穿与异常槽位泄漏 | 检查并发计数器在异常路径是否可靠递减 |
| 方向 A/B/C 完整 MVP | `B0 -> O1 -> O2 -> O3` 端到端消融 + 30 题 Eval | 透明披露强基线绝对值；至少 2 轮显著改善且 `pass^3` 不回退 | 仅报相对百分比不公开基线配置会被质疑造假 |

### Capstone 交付 8 项上线前核对清单（Checklist）

1. **2 页 RFC 先行**：`docs/rfc.md` 写清痛点、明确 Non-Goals、4 个定量 SLO 与接口契约；
2. **10 分钟一键复现**：干净虚拟环境下仅照 `README.md` 即可在 10 分钟内拉起服务、跑通 1 条 E2E 请求与全部 `pytest`；
3. **前缀稳定性单测**：强断言工具定义 `sort_keys=True`、动态元信息尾置、相邻多轮静态前缀字节 100% 重合；
4. **统一 `trace_id` 贯穿三层**：W3C `traceparent` / `trace_id` 打通 Harness → Gateway/推理引擎 → Sandbox，可一键打印五桶耗时瀑布；
5. **三类混沌故障注入全绿**：覆盖工具死循环超时（进程组强杀 + 槽位 0 泄漏）、下游推理 503/限流（早拒/熔断）、Worker 进程崩溃重启（WAL 幂等不重复扣费）；
6. **Commit 级瓶颈演进史**：`B0 -> O1 -> O2 -> O3` 每步有独立 Git Commit、优化前 Profiler 证据与优化后对照快照；
7. **30 题以上确定性质量门禁**：系统性能优化必须同步跑过回归集并展示 `pass@1` 与 `pass^3` 不降反升；
8. **仓库卫生与轻量化**：Git 中不含大体积模型权重、`.nsys-rep` 原始二进制或敏感密钥，仅保留精简汇总 JSONL 与图表。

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
- [ ] `[L1]` 明确选定方向 A / B / C 之一（不贪多），并写出清晰的 **2 页 Architecture RFC**（含背景、Non-Goals、接口契约、SLO 目标与风险清单）
- [ ] `[L1]` 代码仓具备清晰分层目录结构、`pyproject.toml` 依赖锁与 10 分钟可一键复现的 `README.md`
- [ ] `[L1]` 理解为什么跨层接缝契约（前缀字节稳定、Schema `thought` 前置、沙箱 `finally` 销毁补新）比堆砌框架名称更有区分度
- [ ] `[L2]` 核心路径贯通统一可观测 `trace_id`，可导出单请求五桶端到端阶段耗时拆解并按 Amdahl 定律定位头号瓶颈
- [ ] `[L2]` 核心模块（前缀编译器、FSM 掩码器、预热沙箱池或 `loss_mask`）覆盖自动化单元测试与边界不变量断言
- [ ] `[L2]` 完成至少 3 类混沌故障注入测试（工具死循环超时、下游推理 503/限流、Worker 崩溃重启与槽位打满背压），确认零槽位泄漏、零僵尸进程与零重复扣费
- [ ] `[L2]` 完成至少 **2–3 轮由 Profiling/Trace 证据驱动的系统优化**（`B0 -> O1 -> O2 -> O3`），每次优化对应独立 Git Commit 与前后量化快照
- [ ] `[L2]` 准备 30 题以上确定性自动化 Eval 回归集，同步验证 `pass@1` 与 `pass^3` 不因性能优化发生静默回退
- [ ] `[L3]` 能解释为何多轮上下文超限时必须采用“离散 Compaction Checkpoint”而非“每轮滑动丢弃最老消息”以保护 Radix Prefix Cache
- [ ] `[L3]` 能清晰规划将单卡 16 并发 Capstone 平滑演进到 8 机 64 卡、1,000 并发生产集群的三处最先瓶颈与改造路径

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node capstone-build` 观察红灯（`TODO`），在 `labs/exercise.py` 串联前缀感知路由、JSON Schema 守卫与有界并发准入流水线直到全绿，再用 `--mode bugs` 复现热点雪崩与异常槽位泄漏（参考实现见 `labs/solution.py`）。

### Kata 验收契约表（Contract Matrix）

| 验证环节 | 入口命令 / 文件 | 核心不变量与通过门槛 | 故障注入对照（`--mode bugs`） |
| :--- | :--- | :--- | :--- |
| Tier 0 Red→Green Kata | `python scripts/run-labs.py --node capstone-build` | 前缀路由带硬负载红线；Schema 守卫拦非法载荷；有界并发准入超限快拒且异常路径 0 槽位泄漏 | 无界热点雪崩 + 异常退出忘记释放并发信号量引发永久死锁 |
| Lab 1 RFC 与可测 MVP | `./notes/design-doc.md` + `./labs/capstone/` | 2 页 RFC 含 Non-Goals 与 4 项 SLO；干净环境 10 分钟跑通 E2E 与 `pytest` 冒烟 | 缺少明确边界导致范围失控或依赖漂移无法复现 |
| Lab 2 消融与混沌闭环 | `B0 -> O1 -> O2` + `tests/test_fault_injection.py` | 透明公开强基线 `B0`；Trace 证实瓶颈按 Amdahl 迁移；3 类混沌测试零僵尸/零重复副作用 | 靠故意写慢基线刷虚高倍数，或跳过 `pass^3` 暗中牺牲正确率 |

### Lab 1：完成 2 页 Architecture RFC 与可测 MVP 骨架
- **执行步骤**：在 `./notes/design-doc.md` 写完你选定方向的 RFC（必须包含 Mermaid 架构图、核心数据结构定义、4 个定量 SLO 指标以及“本期明确不做什么”的 Non-Goals），并在独立项目目录或 `./labs/capstone/` 跑通端到端最小闭环与 `pytest` 冒烟测试。
- **验收标准**：他人（或换一个干净虚拟环境）仅按 `README.md` 在 **10 分钟内**即可启动服务并跑通 1 条端到端请求与全部核心单测。

### Lab 2：完成 2 轮瓶颈优化与混沌故障注入闭环
- **执行步骤**：先在 MVP 上跑出 Baseline（`B0`）的性能与 Trace 数据，找出耗时占比最高的 Top-2 瓶颈，分别实施 2 轮针对性优化（`O1`、`O2`），并在 `tests/test_fault_injection.py` 中注入“工具死循环超时”“并发瞬时 3× 突增”“进程崩溃重放恢复”三种故障。
- **定量验收标准（基线透明 + 可复现消融）**：完整公开强基线 `B0` 的模型规格、硬件型号、并发配置与吞吐/延迟绝对值（避免靠“故意写慢的基线”刷出虚高的相对百分比）；2 轮优化 `O1/O2` 均需在相同确定性工作负载下重复测量并给出 P50/P95 延迟与吞吐的显著改善证据（附 Trace 瓶颈转移图）；全部故障注入用例通过且验证无僵尸容器、无重复扣费/非幂等副作用。

### 进阶挑战任务（Stretch Challenges）

- **`[S1]` WAL 崩溃重放 + 幂等工具端到端测试**：在方向 A 的 Harness 中为每个工具调用落盘 SQLite WAL 状态与 `idempotency_key`，在执行完第 3 轮工具写操作但尚未落盘回复前故意 `os._exit(9)` 杀掉进程，重启后验证自动从第 3 轮续跑且工具服务端去重计数严格为 `1`。
- **`[S2]` 离散 Compaction Checkpoint vs 滑动窗口缓存对比**：构造 20 轮超长对话流，分别用“每轮滑窗丢弃最老 1 轮”和“每满 8 轮触发一次离散摘要 Compaction”跑真实前缀匹配器，对比两者的累计 Prefix Cache Hit Rate 曲线。
- **`[S3]` 外部陌生人 10 分钟复现审校**：把你的仓库 `git clone` 到一个全新目录（或让同学按 `README.md` 实操），记录所有卡壳点（环境变量、模型缓存路径、Docker 权限），修补到真正一条命令冷启动零报错。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 请用 3 分钟“电梯演讲”结构，讲清你的融合项目解决了什么跨层痛点、对比过哪些备选架构、最终方案的已知局限是什么？**

<details><summary>参考思路与定量要点</summary>

- **推荐 4 段式结构（总计 180 秒）**：
  1. **痛点量化（30s）**：给出具体负载（如 16 并发 10 轮 Coding Agent）下 Baseline 的数字（TTFT 820 ms、失败重试占比 18%、沙箱冷启 625 ms）。
  2. **跨层协同解法（60s）**：强调上下层联动（如上层 `ContextCompiler` 稳定前缀 + 网关前缀哈希路由 + 底层 RadixAttention/XGrammar/暖池沙箱），说明为何单靠上层或底层解决不了 Amdahl 瓶颈。
  3. **实测收益与代价（60s）**：报出 `B0 -> O1 -> O2 -> O3` 消融前后数据（总耗时 26.7 s → 9.6 s，提速 2.79×）及付出的工程代价（预热池常驻内存、2.3% 纯 Decode 掩码税）。
  4. **诚实的已知局限（30s）**：例如当前仅在单卡验证、跨机多实例还未引入 RDMA KV 迁移——主动暴露边界反而展现成熟工程判断力。

</details>

2. **`[L1]` 如果面试官质疑“你这只是把 SGLang 和 Docker 拼在了一起”，你如何证明其中真实的系统设计深度？**

<details><summary>参考思路与定量要点</summary>

- 展示**组件边界之间的“契约设计”与“反直觉故障修复”**：
  - 例如：如何保证多轮工具字典排序与离散 Compaction 不破坏 Radix 前缀；如何用统一 `trace_id` 串联 HTTP 网关、引擎 `/metrics` 与容器 cgroup 统计；如何处理超时强杀容器后的槽位泄漏与 WAL 幂等重放；以及你通过 `nsys`/OTel 发现并修掉的一个真实性能反直觉点（如动态头部时间戳把命中率砸成 0%，或截断报错尾部导致 `pass^3` 暗跌）。

</details>

3. **`[L2]` 为什么我们在落地融合项目时强制要求配套一个 30 题自动化 Eval 回归集，而不是只看吞吐和延迟？**

<details><summary>参考思路与定量要点</summary>

- 在 LLM/Agent 系统里，许多底层优化（如激进的上下文截断、删掉 `"thought"` 的受限解码 Schema、INT4/FP8 量化、或异步 RL 过高的 Off-Policy 滞后）极易造成<strong>“延迟降了 50%，但任务真实通过率跌了 20%”的静默质量回退</strong>。
- 只有把系统指标（TTFT/TPOT/QPS）与业务可靠性指标（`pass@1`、`pass^3`、格式首跳合规率）绑在同一份消融表里，才能向面试官证明你的优化是严格帕累托改进。

</details>

4. **`[L2]` 为什么在多轮 Agent 的 `ContextCompiler` 中，遇到上下文长度逼近窗口上限时，严禁“每轮滑动丢弃最老 1 条消息”，而必须采用“离散 Compaction Checkpoint”？**

<details><summary>参考思路与定量要点</summary>

- **滑动窗口的缓存灾难**：Prefix Caching（RadixAttention / APC）要求待匹配序列从 Token 0 开始严格逐 Token 一致。如果每轮都在头部删掉最老 1 条消息，整条历史序列相对于前缀树根节点整体左移，**导致每一轮缓存命中率都是 0%**，每轮都要全量重算 16K–32K Prefill！
- **离散 Compaction 策略**：允许上下文平滑追加直到触及高水位（如 85% 窗口），此时一次性将旧历史压缩为固定摘要段生成新的稳定前缀锚点；虽然仅在压缩那一轮发生一次重算，但随后的 8–15 轮重新稳定享有 85%+ 前缀复用率。

</details>

5. **`[L2]` 在 `WarmSandboxPool` 的异步实现中，为什么超时的容器不能简单清一下目录就放回池里复用？如果并发取消（`CancelledError`）打断了 `exec_isolated`，如何确保绝不泄漏槽位？**

<details><summary>参考思路与定量要点</summary>

- **超时容器必毁不复用**：超时的不可信代码可能已经 `fork` 出一堆孤儿后台进程、修改了环境变量/局部文件系统权限或占满 `/tmp` 与内存，靠简单清空目录无法保证状态洁净，放回池里会污染后续任务甚至埋下安全漏洞；必须标记 `healthy=False`、`SIGKILL` 整组进程并异步销毁重建干净实例；
- **`finally` 抗取消防泄漏**：Python 中 `asyncio.CancelledError` 继承自 `BaseException`（不是 `Exception`），若只写 `except Exception:` 会漏掉取消路径导致永远不归还槽位；必须将替换补新槽位的逻辑放在 `finally:` 块中并用 `asyncio.shield` / 后台回收队列保障原子归还。

</details>

6. **`[L3]` 你的项目如果从单卡 16 并发扩展到 8 机 64 卡、1000 并发生产环境，哪三个模块会最先撑不住？分别怎么演进？**

<details><summary>参考思路与定量要点</summary>

- ① **单机状态存储（SQLite/内存队列）**：演进为 Postgres/Redis Streams + 分布式 WAL（Temporal/DBOS 模式）支持多 Worker 故障接管与全局幂等去重；
- ② **单机前缀路由与 HBM KV 容量**：演进为分布式 Bounded-Load Prefix-Aware Router（Dynamo / `llm-d` EPP 防热点）+ LMCache/Mooncake 分布式 DRAM/RDMA KV 池 + PD 分离 + 预测式 Early Rejection；
- ③ **本地 Docker Daemon 沙箱池**：演进为与 GPU 物理隔离的独立无状态沙箱计算集群（Firecracker MicroVM + CoW 内存快照预热）+ 全局 Semaphore 背压 + 唯一 Egress 白名单代理审计。

</details>

7. **`[L3 · Staff 系统架构追问]` 假设你是某大厂 AI Infra 团队面试官，面对一位带着“蓝图 A（Agent-Aware 推理网关 + Coding Harness）”来面试的候选人，或者你本人带着这个项目去接受 Staff 级拷打：如果线上突然出现“单轮耗时没变，但 10 轮总耗时 P99 突然翻倍、且 30 题 `pass^3` 无明显变化”的诡异退化，请分三轮给出你的排障假设树、证据采集顺序与根治方案。**

<details><summary>参考思路与 Staff 三轮深度回答要点</summary>

- **第 1 轮（分层假设树与 OTel 瀑布定位）**：
  - 既然“单轮平均耗时不变、仅 10 轮总耗时 P99 翻倍”，直觉立刻指向两类可能：① **总轮次膨胀**（尾部样本平均从 10 轮跑到了 18 轮才收敛，说明工具输出或模型决策在尾部陷入循环）；② **尾部某一轮触发了极端长尾毛刺**（如某轮跨过 HBM 水位触发 KV Preemption 重算，或沙箱池短暂枯竭排队 15 秒）；
  - 第一步拉出 P99 样本的 **L3 OTel Trace Waterfall**，立刻就能分清是“轮数变多”还是“单轮某桶（Queue / Prefill / Sandbox）出现异常长条”。
- **第 2 轮（L2 `/metrics` 与 L1 `nsys` 下钻核实）**：
  - 若瀑布指向 `Queue/Prefill` 突刺：核对推理引擎 `/metrics` 中的 `num_preemptions_total`、`gpu_cache_usage_perc` 与 `cache_hit_rate`——高频真凶是长会话走到第 7–9 轮时上下文膨胀触发显存抢占（Swapped/Recompute），把原本命中的前 6 轮 KV 全驱逐掉；
  - 若瀑布指向 `Sandbox` 排队突刺：检查 `sandbox_pool_available` 与宿主机 `iostat` / `dmesg`，核查是否偶发超时导致慢重建拖干了暖池；
  - 若瀑布显示单轮 GPU Forward 内部出现长空白 Gap：挂 `nsys` 检查是否大工具输出在主事件循环做同步 `json.dumps` / 正则清洗卡死了 Python 线程。
- **第 3 轮（结构化根治与防回归固化）**：
  - 针对第 7–9 轮 KV 抢占：挂载 LMCache Host DRAM 异步卸载池承接工具等待期溢出 KV，并设置离散 Compaction 阈值控制单任务最大上下文；
  - 针对暖池干涸：增加预热池安全水位（20% 余量 + 后台异步预补池）、将非必要日志序列化移出异步主循环；
  - 针对轮数膨胀：加循环检测器（连续 2 次相同报错参数强制注入反思提示或早停熔断），并将该尾部 Case 沉淀为常驻混沌压测用例，防止后续迭代复发。

</details>
