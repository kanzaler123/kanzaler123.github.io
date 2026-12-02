---
id: agentic-prefix-kv
title: Agent 前缀与 KV 协同
titleEn: Agentic Prefix & KV Cache
stage: 交叉专题层
stageEn: Cross-Stack Infra
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: [context-compiler, kv-cache-phases, paged-attention]
status: todo
deliverable: 单卡跑 SGLang/vLLM 压测多轮 Agent 负载，量化 Radix/Prefix Cache 命中与工具等待期 KV 成本
---

# Agent 前缀与 KV 协同

> **定位**：多轮 Coding / Research Agent 的推理负载与单轮对话有本质差异——单条任务往往持续 10~30 轮，前缀重叠率高达 **90%+**，且每轮之间存在 1~10 秒的沙箱或外部 API 等待空白期。打通**上层 Context 编译纪律**与**底层 KV Cache 分层缓存、前缀感知路由**，是 AI Infra × Agent Infra 交叉面收益最高、面试追问最密的实战方向。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：多轮 Agent 每一轮都会把“系统规则 + 工具说明书 + 历史对话”整段再发给模型一次；**Prefix KV Cache** 就是把前面已经算过的记忆草稿存下来直接复用，别让 GPU 像失忆一样每轮从第一页重读整本教材。
- **生活类比（餐厅翻台 vs 熟客留座）**：
  - 把 GPU 显存想象成一家只有 10 张桌子的小馆子，一位正在写代码的 Agent 客人先点了一桌大菜（4096 tokens 的 Prefill 计算），吃到一半出去接个 3 秒电话（去沙箱跑 `pytest`）。
  - 如果老板立刻把桌上的菜全倒掉（**立即驱逐 `TTL=0`**），客人 3 秒后回来就得重新炒一遍全套大菜；
  - 如果老板给他放一块“**留座 5 秒**”的小牌子（**Continuum KV Cache TTL**），或者人满时先帮他端到旁边备餐台保温（**LMCache CPU DRAM 卸载**），客人回来 0.04 秒就能接着吃；
  - 但要是客人每次坐下前都把菜单第一行改成“当前时间 14:03:01”（**头部注入动态时间戳**），厨师就会以为换了新菜谱，保温台里所有半成品瞬间全部作废！
- **极简可跑玩具（15 行纯 Python 看懂 20 轮重复计算黑洞）**：

```python
# 零依赖运行：对比 20 轮 Agent「无前缀复用」vs「开启前缀缓存」的总 Prefill 计算量
P0, delta, turns = 4096, 512, 20
no_cache_tokens = sum(P0 + t * delta for t in range(turns))   # 每轮从头重算
with_cache_tokens = P0 + (turns - 1) * delta                  # 只算每轮新增后缀
saved_pct = (1 - with_cache_tokens / no_cache_tokens) * 100
print(f"无缓存总 Prefill: {no_cache_tokens:,} tokens")
print(f"有缓存总 Prefill: {with_cache_tokens:,} tokens (省下 {saved_pct:.1f}% 重复算力!)")
```

> 接下来进入 `§1` 与 `§2`，你将看到工业界如何用 RadixAttention、Continuum TTL、LMCache 与前缀感知路由把这套“留座与保温台”机制做到毫秒级。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

设想一个 20 轮 Coding Agent：初始 System Prompt + Tool Schemas 占 $P_0 = 4096$ tokens，每轮新增推理与工具输出 $\Delta = 512$ tokens。若推理引擎每次都从头 Prefill，总 Prefill 计算量呈二次方增长：

$$
\text{Total Prefill Tokens} = \sum_{t=0}^{T-1} (P_0 + t \cdot \Delta) = T \cdot P_0 + \frac{T(T-1)}{2}\Delta
$$

代入 $T=20$，无前缀复用需计算 **179,200** 个 Prefill tokens，而真正新增的有效 token 仅有 $4096 + 19 \times 512 = \mathbf{13,824}$ 个——**超过 92% 的计算在做重复 Prefill**！更致命的是三大真实生产痛点：

1. **前缀破坏雪崩**：上层 Harness 随手在 System Prompt 头部塞入动态时间戳或乱序工具定义，导致底层 Prefix Cache 命中率从 92% 断崖跌至 0%，P95 TTFT 瞬间放大 5~10×。
2. **工具等待期显存两难**：第 8 轮发出 `run_pytest` 后，沙箱耗时 4 秒。此时 16K 上下文的 KV Cache 若死占 GPU HBM 会挤垮高并发吞吐；若直接丢弃，4 秒后恢复又要重算 16K Prefill。
3. **集群路由失配**：传统 Round-Robin 网关把同一个 Agent 的第 1、2、3 轮均匀打到 8 台推理节点，跨机前缀命中率直接退化为 $1/8$。

```mermaid
flowchart LR
    A["多轮 Agent Harness (Append-Only Context)"] --> B["Prefix-Aware Router (前缀哈希 + 负载防热点)"]
    B --> C["GPU Worker (RadixTree KV Cache)"]
    C -->|"工具等待期驱逐 / 卸载"| D["L2 Host DRAM (LMCache)"]
    D -->|"RDMA 跨节点复用"| E["L3 分布式 KV 池 (Mooncake)"]
    C -->|"发出 Tool Call"| F["Sandbox / External API (等待 1-10s)"]
    F -->|"追加 Observation"| A
```

## 2. 核心原理深挖

### 2.1 引擎内前缀复用：Block Hash vs RadixAttention

| 维度 | vLLM Automatic Prefix Caching (APC) | SGLang RadixAttention |
| :--- | :--- | :--- |
| **数据结构** | 固定长度物理块（如 16 tokens）的链式 Content Hash 表 | 压缩前缀树（Radix Tree），边存储可变长 token 序列 |
| **匹配粒度** | 仅对齐到 `block_size` 整数倍，尾块非整倍无法共享 | 任意 token 边界裂变节点，天然适配多分支 ToT / Best-of-N |
| **驱逐策略** | 物理块级别 LRU（零引用块进入空闲队列） | 树叶节点引用计数归零后按 LRU 自底向上剪枝 |
| **调度协同** | 常规 FCFS / 优先级排队 | **Cache-Aware Scheduling**：优先调度最长前缀匹配请求，最大化复用并抑制缓存抖动 |

SGLang 的关键洞察在于**调度器必须感知缓存状态**：若等待队列里有 32 个来自不同 Agent 会话的请求，FCFS 交替执行会把刚热起来的 KV 树反复刷出显存；而最长前缀优先调度（配合防饥饿超时阈值）能把同一会话树或共享系统提示词的请求聚类消化。

### 2.2 工具等待期 KV 生命周期定量决策

每 Token 的 KV Cache 字节数由 GQA 头数决定：

$$
b_{\text{kv}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot s_{\text{dtype}}
$$

以单卡常见模型 **Qwen2.5-7B-Instruct**（$L=28, n_{\text{kv}}=4, d_h=128$, FP16 $s=2$）为例，$b_{\text{kv}} = 56\text{ KB/token}$；当上下文达到 $S = 16\text{K}$ 时，单条轨迹 KV 占用 $M_{\text{kv}} \approx 0.90\text{ GB}$。若换成 70B 模型（$L=80, n_{\text{kv}}=8, d_h=128$, FP16），$b_{\text{kv}} = 320\text{ KB/token}$，16K 轨迹占 **$5.12\text{ GB}$**。

当工具预计执行 $T_{\text{wait}}$ 秒时，系统面临三种策略的定量权衡：

1. **Pin 在 GPU HBM**：恢复延迟 $T_{\text{restore}} = 0$，代价是占用 $M_{\text{kv}} \cdot T_{\text{wait}}$ 的显存-时间积，在 HBM 利用率 >80% 时直接引发其它请求排队或抢占。
2. **卸载至 CPU DRAM（LMCache）或分布式 KV 池（Mooncake）**：
   - PCIe Gen4 x16 有效单向带宽 $B_{\text{pcie}} \approx 22\text{ GB/s}$。卸载/回载 7B@16K（0.9 GB）耗时 $T_{\text{swap}} \approx 41\text{ ms}$；70B@16K（5.12 GB）耗时约 $233\text{ ms}$。
   - 若集群具备 400Gbps InfiniBand RDMA（有效 ~45 GB/s），Mooncake 可直接从远端空闲节点的 DRAM 池拉取 KV，单节点瓶颈转化为全集群内存池。
3. **直接丢弃并重算 Prefill**：
   - 重算耗时 $T_{\text{recomp}} \approx \frac{2 N_{\text{active}} \cdot S}{F_{\text{eff}}}$。在单张 RTX 4090（有效 FP16 算力 ~150 TFLOPS）上重算 7B@16K 约需 **1.5 秒**。

**工程决策准则**：只要满足 $T_{\text{swap}} \ll T_{\text{recomp}}$ 且 $T_{\text{wait}} > T_{\text{pin\_max}}$（典型阈值 0.5~1.5 s 且显存水位告警），**异步卸载到 CPU DRAM / 分布式 KV 池严格帕累托优于死占 HBM 与直接重算**。只有当上下文极短（$S < 1024$，重算只需几毫秒）时，直接丢弃重算才更划算。

### 2.3 Prefix-Aware Routing 与热点治理

在多副本推理集群中，网关不能再做无状态轮询，而应维护轻量级**全局前缀路由表**（如 SGLang Router 的近似 Radix Tree 或一致哈希环）：

- **命中优先**：提取请求前 $K$ 个 tokens（或由 Agent Harness 透传的稳定 `session_prefix_hash`）定位已缓存该前缀的 Worker。
- **反热点防雪崩（Bounded-Load）**：当同一批并发评测任务共享完全相同的 8K 系统提示词时，纯前缀亲和会把 100% 流量砸向单台机器！必须采用联合打分：

  $$
  \text{Score}(w) = \alpha \cdot \text{MatchedRatio}(w) - \beta \cdot \frac{\text{RunningTokens}(w) + \text{QueuedTokens}(w)}{\text{Capacity}(w)}
  $$

  当目标节点排队超过水位（如全局均值的 1.25×）时自动溢流至次闲节点，并在热点持续时触发该前缀副本扩散。

### 2.4 上层 `ContextCompiler` 与底层引擎的契约

上层 Agent 框架若不遵守缓存友好协议，再强的引擎也无能为力。生产级 `ContextCompiler` 必须固化四条硬纪律：
1. **静态置顶**：System Prompt、按名称字典序排序的 Tool Schemas、固定 Few-shot 永远位于索引 `0` 开始的不可变前缀区。
2. **动态尾置**：当前时间、步数计数器、临时工作目录状态只能追加在最新一条 User/Tool Message 末尾，绝不回改历史消息。
3. **严格 Append-Only**：禁止在每轮顺手删改中间旧轮次；上下文逼近窗口上限时，仅在显式 **Compaction Checkpoint** 一次性折叠历史，让后续多轮重新稳定命中新前缀。
4. **工具输出截断幂等**：超长 stdout 必须在入史前一次性截断落盘，避免前后两轮对同一条历史输出做不同截断。

## 3. 工程实战与最小可运行代码

下方脚本可直连单卡本地 SGLang / vLLM OpenAI 兼容服务（默认 `http://localhost:30000/v1`），模拟 **多并发 × 多轮工具等待** 的 Agent 负载，对比「稳定前缀」与「头部注入动态时间戳」的 TTFT 差距，并附带 KV 生命周期三策略耗时计算器。

```python
"""多轮 Agent Prefix Cache 压测与 KV 卸载临界点计算脚本。"""
import asyncio
import statistics
import time
from dataclasses import dataclass
from typing import Literal
import httpx

BASE_URL = "http://localhost:30000/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
STATIC_SYSTEM = ("You are a strict coding agent. Follow tool protocol.\n" + "RULE: verify tests.\n" * 180)


@dataclass
class TurnMetric:
    turn: int
    ttft_ms: float
    total_ms: float
    prompt_chars: int


async def run_agent_session(
    client: httpx.AsyncClient,
    agent_id: int,
    turns: int,
    tool_wait_s: float,
    mode: Literal["stable", "bust_timestamp"],
) -> list[TurnMetric]:
    messages = [{"role": "system", "content": STATIC_SYSTEM}]
    metrics: list[TurnMetric] = []
    for t in range(turns):
        if mode == "bust_timestamp":
            messages[0] = {"role": "system", "content": f"[ts={time.time():.3f}] " + STATIC_SYSTEM}
        messages.append({
            "role": "user",
            "content": f"[Agent {agent_id} Turn {t}] Tool stdout: " + ("passed=12 failed=1 " * 25),
        })
        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []
        async with client.stream(
            "POST",
            BASE_URL,
            json={"model": MODEL_NAME, "messages": messages, "max_tokens": 48, "temperature": 0.0, "stream": True},
            timeout=60.0,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000
                chunks.append(line)
        total_ms = (time.perf_counter() - t0) * 1000
        messages.append({"role": "assistant", "content": f"Action step {t}: run pytest -k test_{t}"})
        metrics.append(TurnMetric(t, ttft_ms, total_ms, sum(len(m["content"]) for m in messages)))
        if t + 1 < turns:
            await asyncio.sleep(tool_wait_s)  # 模拟沙箱执行等待期
    return metrics


def kv_lifecycle_advisor(seq_len: int, layers: int, n_kv: int, head_dim: int, params_b: float, gpu_tflops: float = 150.0, pcie_gbps: float = 22.0) -> None:
    kv_gb = (2 * layers * n_kv * head_dim * 2 * seq_len) / (1024**3)
    swap_ms = 12.0 + (kv_gb / pcie_gbps) * 1000  # 含 12ms 异步调度与元数据同步固定开销
    recomp_ms = ((2 * params_b * 1e9 * seq_len) / (gpu_tflops * 1e12)) * 1000
    print(f"[KV 决策] S={seq_len}, KV={kv_gb:.2f}GB | PCIe回载={swap_ms:.1f}ms vs 重算Prefill={recomp_ms:.1f}ms -> 建议: {'DRAM卸载' if swap_ms * 3 < recomp_ms else '丢弃重算'}")


async def benchmark(mode: Literal["stable", "bust_timestamp"], concurrency: int = 8, turns: int = 6, tool_wait_s: float = 1.5) -> None:
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency * 2)) as client:
        all_sessions = await asyncio.gather(*(run_agent_session(client, i, turns, tool_wait_s, mode) for i in range(concurrency)))
    # 剔除第 0 轮冷启动，单独统计第 1..T-1 轮多轮前缀命中表现
    warm_ttft = sorted(m.ttft_ms for sess in all_sessions for m in sess if m.turn > 0)
    p50 = statistics.median(warm_ttft)
    p95 = warm_ttft[int(0.95 * (len(warm_ttft) - 1))]
    print(f"Mode={mode:<15} | Warm Turns={len(warm_ttft)} | P50 TTFT={p50:6.1f} ms | P95 TTFT={p95:6.1f} ms")


if __name__ == "__main__":
    kv_lifecycle_advisor(seq_len=16384, layers=28, n_kv=4, head_dim=128, params_b=7.6)
    kv_lifecycle_advisor(seq_len=256, layers=28, n_kv=4, head_dim=128, params_b=7.6)
    # 启动本地 SGLang/vLLM 后取消注释运行压测：
    # asyncio.run(benchmark("stable"))
    # asyncio.run(benchmark("bust_timestamp"))
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

如果把 `TreeAI-Lab/Awesome-KV-Cache-Management` 收录的数百篇 KV 管理工作与 2024–2026 年最具影响力的 **6 大 Agentic Serving 标杆系统**（SGLang、Continuum、LMCache、CacheBlend、Mooncake、Parrot）放到同一个工程坐标系中，它们并非互相替代的竞争品，而是沿着**四条正交维度**逐层解决多轮 Agent 的 KV Cache 痛点：

1. **匹配拓扑维度（Prefix vs Non-Prefix）**：传统前缀缓存（vLLM APC / SGLang RadixAttention）要求 Token 序列从索引 `0` 开始严格前缀匹配；但在多轮 RAG / 混合记忆 Agent 中，每次动态检索拼装进 Prompt 的文档块顺序和组合都会变化，前缀匹配率骤降。**CacheBlend** 突破“连续前缀”枷锁，允许直接复用非前缀文档块的预计算 KV，仅重算交叉注意力偏差最大的 Top-15% Token。
2. **时间生命周期维度（Active Decode vs Tool-Call Gap）**：普通聊天请求生成结束即可释放显存，而 Agent 在每轮工具调用间存在 $T_{\text{wait}}\in[1,10]\text{ s}$ 的空白等待期。**Continuum** 将调度单元从无状态 Request 升维为有状态 Program，为等待工具返回的多轮会话引入有界 **KV Cache TTL（Time-to-Live）** 保活机制，用可控的显存滞留换取免重算收益。
3. **存储层级与集群域维度（HBM → Host DRAM → Cluster RDMA Pool）**：当并发会话总 KV 超出单卡 HBM 容量时，**LMCache** 在单机与多实例间架起 `GPU HBM → Host DRAM → NVMe / Redis` 异步分层卸载通道；**Mooncake** 则在集群层面将全网空闲 CPU DRAM/SSD 池化，结合 GPUDirect RDMA 构建以 KVCache 为中心的 PD 分离架构，把内存上限从单卡扩展到整集群。
4. **程序语义与调度协同维度（Request-Blind vs DAG-Aware）**：当多 Agent 系统执行并行子任务、Map-Reduce 或反思循环时，底层引擎若只看到零散 HTTP 请求就会发生缓存抖动与关键路径饥饿。**SGLang** 用 `LPM` 调度聚类共享前缀，**Parrot** 进一步把应用层的 **Semantic Variable（语义变量）DAG** 透传至推理集群，实现跨请求前缀聚合与关键路径优先调度。

#### 六大 Agentic KV 标杆系统全景对照矩阵

| 系统 / 论文 | 会议与年份 | 核心解决的 Agentic KV 痛点 | 所在系统层次 | 核心数据结构与机制 | 典型量化收益与边界 | 单卡 / 本地复现验证切入点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SGLang (RadixAttention)** | NeurIPS '24 | 多轮/多分支（ToT/Best-of-N）可变长前缀共享与缓存抖动 | 单机引擎内存池 + 调度层 | 压缩前缀树（Radix Tree）+ `lock_ref` 引用锁 + 叶节点 LRU + LPM 调度 | 多轮/分支负载吞吐提升 2×–6×；仅限严格前缀连续区 | 用 `mini-sglang` 或本页第 3 节脚本对照 `stable` vs `bust_timestamp` TTFT 与命中率 |
| **Continuum** | PVLDB '26 / arXiv '25 | 工具调用 1–10s 空闲间隙 KV 被提前驱逐导致全量重算 | 推理引擎调度器 + 块管理器（vLLM 扩展） | Program 级会话状态 + **KV Cache TTL** 定时钉驻 + 超时/高水位优先驱逐 | 高并发多轮工具 Agent 端到端 JCT 显著缩短，重算率大降；TTL 过长会抬高新请求排队 | 单卡 vLLM 构造 1–8s 工具停顿流，对比 `TTL=0`（立即驱逐）与动态 TTL 的重算率与 JCT |
| **LMCache** | 2025 | 单卡 HBM 超售时等待期 KV 无处可放、跨实例无法复用 | 推理引擎外挂 KV 分层传输层（vLLM Connector） | 分块内容哈希（默认 256 tok/chunk）+ Pinned DRAM 异步流 + 多级存储后端 | 显存超售下 DRAM 恢复耗时远低于长前缀重算；极短前缀（$<1\text{K}$）回载不如重算 | 单卡将 `LMCache` 挂到 vLLM，按 Lab 2 制造 1.5× 显存超售，实测 DRAM 换入 vs 重算拐点 |
| **CacheBlend** | EuroSys '25 Best Paper | RAG / 记忆检索多 Chunk 拼接打破前缀，传统 Prefix Cache 失效 | Attention 层与 KV 加载流水线 | 浅层（第 1–2 层）HKVD 偏差探测 + 仅重算 Top-15% 高偏差 Token + 层间加载/计算重叠 | RAG 场景 TTFT 降低 2.2×–3.3×，精度几乎无损；需存储每块预计算 KV 与浅层探测逻辑 | 单卡小模型分别缓存 3 段文档 KV，拼接后对比全量 Prefill 与 Top-15% 重算的 TTFT 与困惑度 |
| **Mooncake** | FAST '25 | 超长上下文高并发下 Prefill/Decode 互扰与单机内存墙 | 集群级 KVCache-centric PD 分离架构 | 全局 Conductor + 分布式 DRAM/SSD 池 + RDMA `Transfer Engine` + 早拒过载保护 | Kimi 生产负载有效 Goodput 提升 50%+–5×；依赖高速 RDMA 网络与准确 SLO 预测 | 单机复现 L1 HBM → L2 DRAM → L3 NVMe 三级耗时拐点 + 早拒准入控制仿真 |
| **Parrot** | OSDI '24 | 多 Agent 工作流共享提示词与子任务依赖对推理引擎不可见 | 应用 SDK × 集群调度中间层 | `SemanticVariable` DAG 图抽象 + 共享前缀聚类路由 + 关键路径优先级调度 | 多 Agent DAG 端到端任务延迟降低 1.5×–10×；需应用层声明变量依赖契约 | 本地构造 1 个共享文档触发 8 个子 Agent 并发分析 DAG，对比 FCFS 与 DAG 前缀聚合延迟 |

> **跨文献统一决策准则**：对于长度为 $S$、复用率为 $h$ 的多轮 Agent 请求，KV 复用策略的选择永远由三个时间量决定——**HBM 持有机会成本**（决定 Continuum 的 TTL 上限）、**分层回载时间** $T_{\text{load}} = M_{\text{kv}}/B_{\text{link}}$（PCIe / RDMA，决定 LMCache / Mooncake 收益下界）以及**有效重算时间** $T_{\text{recomp}}$（纯前缀重算为全量 $S$，非前缀 RAG 经 CacheBlend 可压至约 $0.15S$）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `sgl-project/sglang` 与 `sgl-project/mini-sglang`：Radix Tree 裂变与 LPM 调度闭环

初学者建议先通读 `sgl-project/mini-sglang`（~5,000 行教学级实现看清 `RadixCache` 与 `Scheduler` 的最小耦合面），再对照 `sgl-project/sglang` 生产代码精读三个核心文件：

- **`python/sglang/srt/mem_cache/radix_cache.py`**：
  - `TreeNode` 核心字段包括 `children: dict[int, TreeNode]`（按首 Token ID 索引）、`parent`、`key: list[int]`（压缩边上的变长 Token 切片）、`value: torch.Tensor`（对应的物理 KV Pool 槽位索引）、`lock_ref: int`（正在运行的请求持有的引用锁）以及 `last_access_time`。
  - **任意边界裂变（`_split_node`）**：当新请求的 Token 序列只匹配到某条压缩边的前 $k$ 个 Token 时，`_split_node` 在 $O(1)$ 指针重连内将该节点拆成“前 $k$ 个共享父节点 + 剩余后缀旧子节点”，彻底消除了 vLLM 固定 `block_size=16` 的尾块对齐碎片。
  - **自底向上安全驱逐（`evict`）**：维护所有 `lock_ref == 0` 的叶节点最小堆（按 `last_access_time` 排序）。弹出最久未用叶节点释放其 `value` 物理槽位后，若其父节点因此变成新叶节点且 `lock_ref == 0`，则将父节点入堆——这一不变量严格保证**公共前缀祖先节点绝不会比子分支更早被驱逐**。
- **`python/sglang/srt/managers/schedule_policy.py` & `scheduler.py`**：
  - `Policy.LPM`（Longest Prefix Match）先对等待队列调用 `radix_cache.match_prefix` 得到共享前缀长度，优先把命中同一热前缀子树的请求打包送入 Prefill Batch，抑制多会话交替运行引发的缓存抖动（Thrashing）。
  - **关键工程取舍**：纯 LPM 会导致“冷前缀/新会话”饥饿，生产调度器必须配合防饥饿超时或等待队列预算阈值，在命中率与尾延迟公平性之间取得平衡。

#### 2) `Hanchenli/vllm-continuum`：Program 级调度与工具等待期 KV TTL

- **核心改造路径**：在 vLLM 调度器与 `BlockSpaceManager` 之上引入 **Program（多轮 Agent 作业）** 抽象，将同一 Agent 的多次 HTTP 调用关联至同一个 `program_id`。
- **KV TTL 保活机制**：当某一轮 Decode 结束并发起外部工具调用时，普通 vLLM 会立即把该请求的 KV Block 引用计数归零并回收到可驱逐 LRU 队列；而在高并发下，这些热 KV 往往在 1–2 秒内就被其他新请求覆盖。Continuum 为暂停态 Program 的 KV 块打上 `pin_until = now + TTL` 租约标记：在 TTL 窗口内拒绝被常规 LRU 驱逐；工具结果返回即零重算无缝续跑；若工具超时未归（`now > pin_until`）或全局等待队列水位越界，则优先释放已过期的 TTL 块。
- **关键工程取舍**：TTL 太短退化为无保活（频繁重算），TTL 太长则演变为 HBM 死占导致新请求队头阻塞（HoL Blocking）。Continuum 通过在线追踪工具调用历史延迟分布与重算代价动态收紧 TTL 上限，并用 Program 级完成时间（JCT）而非单轮 TTFT 指导调度。

#### 3) `LMCache/LMCache`：分层 KV 卸载与 vLLM KVConnector 零侵入集成

- **核心模块路径**：`lmcache/v1/cache_engine.py`（`LMCacheEngine.store` / `retrieve` / `lookup`）、`lmcache/v1/storage_backend/`（`LocalCPUBackend`、`LocalDiskBackend`、`RemoteBackend`）以及 `lmcache/integration/vllm/`（`LMCacheConnectorV1`）。
- **核心机制**：沿序列维度将 KV 张量切分为固定 Chunk（默认 256 tokens），通过前缀链式哈希 `H_i = hash(H_{i-1} || chunk_i_tokens)` 保证前缀一致性；底层使用锁页内存（Pinned Host Memory）与独立非阻塞 CUDA Stream 做异步 D2H/H2D 搬运，并通过 vLLM 官方 `KVConnector` 接口挂接，无需重写 Attention Kernel 即可在单卡启用 Host DRAM 卸载与多实例共享。
- **关键工程取舍**：Chunk 过小（如 16 tokens）会放大哈希元数据与 PCIe 小包发射开销；Chunk 过大（如 2048 tokens）则会损失短尾复用率；同时支持按层（Layerwise）流水线预取，将第 $l+1$ 层 H2D 搬运藏在第 $l$ 层计算背后。

#### 4) `kvcache-ai/Mooncake`：KVCache 为中心的 PD 分离与 RDMA 池化

- **核心模块路径**：`mooncake-transfer-engine`（支持 GPUDirect RDMA / NVMe-oF / TCP 的零拷贝多网卡传输引擎）、`mooncake-store`（跨节点空闲 CPU DRAM/SSD 分布式对象存储池）以及全局调度器 **Conductor**。
- **核心机制**：将集群中所有节点闲置的 CPU DRAM 与 SSD 统一编址为共享 KVCache 池；Prefill 节点先从池中拉取命中的前缀块、仅计算增量后缀并写回新块，随后通过 `TransferEngine` 直接经 RDMA 将完整 KV 推送至目标 Decode 节点显存。面对突发洪峰，Conductor 引入**基于预测的早期拒绝（Early Rejection）**：在分配 Prefill 算力前先估算排队后的 TTFT，若注定违背 SLO 则直接快速拒绝，避免浪费大量 Prefill FLOPs 后才在客户端超时。
- **关键工程取舍**：在超大规模长文本集群中彻底解耦算力池与带宽池，但对 RDMA 网卡拓扑均衡与全局元数据一致性提出了极高运维门槛。

#### 5) `YaoJiayi/CacheBlend` 与 `microsoft/ParrotServe`：非前缀融合与语义变量 DAG

- **`YaoJiayi/CacheBlend`**：针对多个预计算文档 Chunk 拼接后缺少跨文档 Cross-Attention 的问题，源码在 Transformer 前 1–2 层对拼接后的完整 KV 执行轻量探测，找出与“独立缓存 KV”差异最大的 **HKVD（High KV Deviation）Top-15% Token** 集合，并在剩余所有深层中**仅对这 15% Token 重算 $Q,K,V$ 与更新 KV**，其余 85% 直接复用预加载的缓存 KV；同时将第 $l+1$ 层 KV 的 DRAM/SSD 加载与第 $l$ 层选择性重算异步流水线重叠，把 I/O 隐藏在计算之中。
- **`microsoft/ParrotServe`**：在应用层引入 `SemanticVariable`（输入变量 / 输出变量 / 中间共享上下文），由客户端显式构建多 Agent 任务的逻辑 DAG 并下发给 `Parrot Core` 调度器。引擎据此识别“多个并发请求其实共享同一个尚未计算完或已缓存的语义变量前缀”，将其路由至同一实例并在 Batch 内共享计算，同时按 DAG 关键路径深度分配调度优先级。

### 4.3 核心论文精要与复现桥梁

1. **SGLang（NeurIPS 2024）— *Efficient Execution of Structured Language Model Programs***（Zheng et al.）
   - **核心问题**：传统推理引擎对多轮对话、树搜索（ToT）、自洽采样（Self-Consistency）等结构化 LLM 程序缺乏跨调用前缀状态复用。
   - **核心机制**：提出 **RadixAttention**（用压缩前缀树统一管理活跃请求与历史缓存的 KV 映射 + 引用计数 LRU 驱逐 + LPM 缓存感知调度），并结合前端语言与压缩 FSM 加速结构化生成。
   - **关键洞察与复现桥梁**：单靠数据结构不够，**内存复用必须与调度策略（LPM）协同**才能在高并发下避免缓存抖动；利用本节点第 3 节压测脚本与 Lab 1 在单卡 24GB GPU 上即可完整复现 80%+ 命中率与 ≥60% TTFT 下降。
2. **Continuum（PVLDB 2026 / arXiv '25）— *Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live***（`Hanchenli/vllm-continuum`）
   - **核心问题**：多轮 Agent 在外部工具/沙箱调用期间暂停 1–10 秒，传统请求级调度器在空闲期驱逐 KV 导致恢复时大量重复 Prefill，显著拉长端到端作业完成时间（JCT）。
   - **核心机制**：提出 Program 级调度模型与 **KV Cache TTL** 机制，在工具调用停顿窗口内有界钉驻 KV，并结合工具时延分布自适应设置 TTL，防止过长保活造成队头阻塞。
   - **关键洞察与复现桥梁**：推理调度优化目标在 Agent 时代应从单轮 TTFT 转向 **端到端多轮 JCT**；在单卡上通过模拟 1–8 秒工具等待与显存受限并发流，即可复现“立即驱逐 vs TTL 保活”的重算比例与 JCT 对比曲线。
3. **LMCache（2025）— *An Efficient KV Cache Layer for Enterprise-Scale LLM Inference***（`LMCache/LMCache`）
   - **核心问题**：单卡 GPU HBM 容量远小于多轮长上下文并发需求，且多实例之间无法直接共享已算好的历史 KV。
   - **核心机制**：将 KV 抽象为可跨介质迁移的分块对象（GPU HBM ↔ CPU DRAM ↔ NVMe / 分布式存储），通过零侵入 `KVConnector` 与流水线异步传输掩盖 PCIe/网络延迟。
   - **关键洞察与复现桥梁**：只要 $T_{\text{swap}} = M_{\text{kv}}/B_{\text{pcie}} \ll T_{\text{recomp}}$，Host DRAM 就是性价比最高的 L2 KV 缓冲层；按本节点 Lab 2 在单卡挂接 `LMCache` + vLLM 即可亲测显存超售下的 P95 TTFT 削峰收益。
4. **CacheBlend（EuroSys 2025 Best Paper，`arXiv:2405.16444`）— *Fast LLM Serving for RAG with Cached Knowledge Fusion***（`YaoJiayi/CacheBlend`）
   - **核心问题**：RAG 与动态记忆系统将多个检索文档块任意组合拼接，除第 1 块外其余块的位置编码与跨块注意力上下文全变，常规 Prefix Cache 彻底失效。
   - **核心机制**：发现**高注意力偏差（HKVD）Token 在跨层间具有强一致性**——仅凭第 1–2 层的 KV 偏离度即可筛出 Top-$r$（$r\approx 15\%$）关键 Token，在后续所有层仅重算这 $r$ 比例 Token 的 KV（修复 RoPE 偏移与跨块语义依赖），并将 KV 载入与选择性重算在层间流水重叠。
   - **关键洞察与复现桥梁**：无需 100% 重算也能恢复跨块注意力精度，在 RAG 长文本上实现 2.2×–3.3× TTFT 加速；单卡用小模型将 3 段检索文本各自预计算 KV 后拼接，即可复现 `r=0% / 15% / 100%` 三档的 TTFT 与 PPL/准确率权衡曲线。
5. **Mooncake（FAST 2025）— *A KVCache-centric Disaggregated Architecture for LLM Serving***（`kvcache-ai/Mooncake`）
   - **核心问题**：超长上下文在线服务同时受 Prefill 算力争抢、Decode 显存容量不足以及突发流量引发的排队超时雪崩三重挤压。
   - **核心机制**：以全局分布式 KVCache 池为中心解耦 Prefill 与 Decode 集群，复用全网空闲 CPU 内存/SSD 与 RDMA `Transfer Engine` 实现跨机零重算迁移，并以 **Early Rejection** 在过载前止损保 Goodput。
   - **关键洞察与复现桥梁**：现代长上下文集群的稀缺资源首先是 **有效 KV 容量与跨介质传输带宽**；单机可通过分层卸载拐点测试 + 早拒准入仿真验证其核心收益边界。
6. **Parrot（OSDI 2024）— *Efficient Serving of LLM-based Applications with Semantic Variables***（`microsoft/ParrotServe`）
   - **核心问题**：复杂多 Agent 应用（如分支评审、多文档聚合）把完整任务拆成一堆孤立 API 请求，推理集群看不到它们共享同一中间语义变量及先后依赖关系。
   - **核心机制**：用 `SemanticVariable` 作为应用与底层推理集群的跨层契约，自动推导 DAG 拓扑、聚合共享前缀的请求至同一引擎节点，并按工作流关键路径动态提升优先级。
   - **关键洞察与复现桥梁**：打破“应用无感底层、底层盲视应用”的边界能释放数量级调度红利；在本地模拟 8 个子 Agent 共享 4K 规划前缀的 DAG，即可验证 DAG 聚合路由对比随机/轮询路由的延迟下降。

#### 跨阶段知识网络衔接

- **上层上下文与记忆契约**：结合 [`context-compiler`](/notes/01-agent-infra-basics/context-compiler/) 落地字节级 Append-Only 静态前缀纪律（这是 RadixAttention / LMCache / Continuum 生效的前提），并结合 [`hybrid-memory`](/notes/01-agent-infra-basics/hybrid-memory/) 理解动态 RAG 检索块如何自然引出 CacheBlend 非前缀融合需求。
- **底层调度与 PD 分离底座**：配合 [`chunked-pd-serving`](/notes/04-ai-infra-advanced/chunked-pd-serving/) 掌握 Chunked Prefill 与 DistServe/Mooncake PD 分离在 Goodput 上的临界选型。
- **下游融合项目集成**：在 [`capstone-build`](/notes/05-capstone-and-internship/capstone-build/) 的蓝图 A 中，将这些组件端到端打通为可压测、可展示的单卡融合系统。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 + 论文 | **SGLang (RadixAttention)** · NeurIPS '24 | 压缩前缀树任意裂变、引用锁与叶节点 LRU、LPM 缓存感知调度 | [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`radix_cache.py` / `schedule_policy.py`） |
| 教学级源码 | **mini-sglang**（LMSYS 官方） | ~5,000 行看透 RadixCache 与 Continuous Batching 最小耦合接口 | [`sgl-project/mini-sglang`](https://github.com/sgl-project/mini-sglang) |
| 前沿论文 + 源码 | **Continuum** · PVLDB '26 / arXiv '25 | Program 级多轮 Agent 调度、工具等待期 KV Cache TTL 保活与 JCT 优化 | [`Hanchenli/vllm-continuum`](https://github.com/Hanchenli/vllm-continuum) |
| 标杆源码 + 论文 | **LMCache** · 2025 | 分块链式哈希、HBM→DRAM→NVMe/Redis 异步分级卸载与 vLLM KVConnector | [`LMCache/LMCache`](https://github.com/LMCache/LMCache)（`lmcache/v1/cache_engine.py`） |
| 顶会最佳论文 + 源码 | **CacheBlend** · EuroSys '25 Best Paper | 非前缀 RAG Chunk KV 融合、浅层 HKVD 探测 Top-15% 重算与层间流水重叠 | [`YaoJiayi/CacheBlend`](https://github.com/YaoJiayi/CacheBlend)（`arXiv:2405.16444`） |
| 顶会论文 + 源码 | **Mooncake** · FAST '25 | KVCache-centric PD 分离、全局 DRAM/SSD 池、RDMA `Transfer Engine` 与早拒过载保护 | [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) |
| 顶会论文 + 源码 | **Parrot** · OSDI '24 | `SemanticVariable` 多 Agent DAG 抽象、共享前缀聚合与关键路径优先级调度 | [`microsoft/ParrotServe`](https://github.com/microsoft/ParrotServe) |
| 前沿论文总目 | **Awesome-KV-Cache-Management** | KV 驱逐、压缩、卸载、共享与 PD 分离全景分类追踪 | [`TreeAI-Lab/Awesome-KV-Cache-Management`](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management) |

## 5. 知识掌握清单
- [ ] 能定量推导 $T$ 轮 Agent 无前缀缓存时的 $O(T^2\Delta)$ Prefill 计算膨胀系数
- [ ] 能对比 vLLM APC（固定 Block Hash）与 SGLang RadixAttention（变长前缀树 + LPM 调度）的底层差异与边界场景
- [ ] 能手算任意 GQA 模型在给定上下文长度 $S$ 下的单条 KV 显存占用、PCIe 卸载耗时与 Prefill 重算耗时
- [ ] 理解工具等待期 HBM Pin、CPU DRAM 卸载（LMCache）、分布式 KV 池（Mooncake）与丢弃重算四者的适用边界
- [ ] 掌握多实例 Prefix-Aware Routing 的热点成因及 Bounded-Load / 队列长度联合打分防雪崩机制
- [ ] 掌握上层 `ContextCompiler` 四条缓存友好契约（静态置顶、动态尾置、Append-Only、幂等截断）
- [ ] 完整跑通单卡 SGLang/vLLM 并发压测并保留前后对比数据表与监控日志

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node agentic-prefix-kv` 观察红灯（`TODO`），在 `labs/exercise.py` 实现链式前缀块哈希与 Continuum TTL 保活缓存直到全绿，再用 `--mode bugs` 观察头部时间戳失效与立即驱逐风暴（参考实现见 `labs/solution.py`）。

### Lab 1：单卡多轮 Agent 前缀缓存消融实验
- **执行步骤**：在单张 NVIDIA GPU 上启动 SGLang（或 vLLM 开启 `--enable-prefix-caching`），使用第 3 节脚本配置 `concurrency=16, turns=10, tool_wait_s=2.0`，分别采集 3 组数据：① 关闭 Prefix Caching；② 开启 Prefix Caching + `stable` 模式；③ 开启 Prefix Caching + `bust_timestamp` 模式。同时从 `/metrics` 导出真实 `prefix_cache_hit_rate`。
- **定量验收标准**：② 相比 ① 与 ③ 的 Warm Turn P50/P95 TTFT 下降 **≥ 60%**，`prefix_cache_hit_rate` 稳定在 **≥ 80%**；在 `./labs/prefix_ablation.md` 中完整记录显卡型号、显存水位、三组对照表与因果分析。

### Lab 2：工具等待期 DRAM 卸载（LMCache）与显存超售压测
- **执行步骤**：将并发提升至 GPU KV Cache 显存容量的 **1.5×~2×**（拉长上下文或提高并发使纯 GPU 缓存发生频繁驱逐），对比「纯 GPU Radix/APC」与「挂载 `LMCache` 卸载等待期 KV 至 Host DRAM」两种配置下的 P95 TTFT、驱逐重算率与 PCIe 带宽利用率（`nvidia-smi dmon`）。
- **定量验收标准（口径透明）**：记录清晰硬件环境（GPU 型号、PCIe 代际带宽、并发度与上下文长度），对比「纯 GPU 驱逐重算」vs「LMCache Host DRAM 卸载恢复」下的 P50/P95 TTFT 与重算比例变化，并验证实测 PCIe 搬运耗时与第 2.2 节一阶理论模型的偏差归因（如非 Pinned 拷贝、调度队列等待等）。

## 7. 过关自检题（含折叠参考要点）

1. **为什么传统 Round-Robin 负载均衡在多实例 Agent 集群中会重创 TTFT？引入前缀感知路由后，如何防止“热点共享前缀”打爆单台机器？**

<details><summary>参考思路与定量要点</summary>

- **Round-Robin 危害**：$K$ 个推理副本轮询分发时，同一个 Agent 第 $t$ 轮命中第 $t-1$ 轮所在机器的概率仅 $1/K$，全局前缀命中率骤降 $K$ 倍，多轮任务退化为每轮全量重算 Prefill。
- **反热点治理**：不能只看最长前缀匹配，必须引入 **Bounded-Load（负载上界）+ 联合代价函数**。当命中节点的待处理 Prefill Tokens 或 KV 使用率超过阈值（例如全局均值的 1.25× 或 KV >85%）时，路由器强制将请求溢流到轻载节点，并让轻载节点热起第二份前缀副本，实现“冷前缀强亲和、热前缀多副本分摊”。

</details>

2. **当 Agent 等待代码沙箱执行 3 秒时，请用显存-时间积、PCIe 传输耗时、Prefill 重算耗时三个定量指标，说明何时留 GPU、何时卸 DRAM、何时直接丢弃？**

<details><summary>参考思路与定量要点</summary>

- 先算单条 KV 体积 $M_{\text{kv}} = 2 L n_{\text{kv}} d_h s S$（如 7B FP16 16K 约 0.9 GB）。
- **留 GPU（Pin）**：当集群显存充裕（如 KV 池利用率 <60%）或 $T_{\text{wait}} < 300\text{ ms}$ 时，原地保留零拷贝最优。
- **卸 DRAM（LMCache）**：当显存紧张且 $T_{\text{swap}} = M_{\text{kv}} / B_{\text{pcie}}$（约 40 ms）远小于 $T_{\text{recomp}} = 2 N S / F_{\text{eff}}$（约 1500 ms）时，异步落入 CPU 内存释放 GPU 坑位给其他解码请求，恢复时仅付几十毫秒 PCIe 拷贝成本。
- **丢弃重算**：仅当序列极短（如 $S < 1024$，$T_{\text{recomp}} < 50\text{ ms}$）或 PCIe 通道已被高频换入换出打满、传输排队超过重算时间时，直接丢弃反而降低总体延迟。

</details>

3. **SGLang 的 RadixAttention 相比 vLLM 基于固定 Block Hash 的 APC，在多分支探索与调度层有哪些结构性优势？**

<details><summary>参考思路与定量要点</summary>

- **变长共享与零碎片对齐**：Radix Tree 支持在任意 Token 位置裂变边节点，不受 `block_size=16` 边界对齐限制，面对 Tree-of-Thought / Best-of-N 频繁在句中分叉的场景利用率更高。
- **调度协同（Cache-Aware Scheduling）**：RadixAttention 配合最长前缀优先（LPM）调度与树结构 LRU 驱逐，能把共享前缀的批次聚合在相邻时间片连续执行，显著减少高并发下的缓存抖动（Thrashing）。

</details>

4. **线上监控发现 Prefix Cache Hit Rate 从 88% 突然掉到 12%，但推理引擎版本和并发量都没变，你会按什么顺序排查上层 Agent Harness？**

<details><summary>参考思路与定量要点</summary>

- ① 检查 **System Prompt 头部** 是否被注入了动态字段（当前时间、随机 Request ID、动态检索片段）。
- ② 检查 **Tool Schema 序列化顺序**：JSON 字典键顺序或动态加载的工具列表顺序是否每次请求发生变化。
- ③ 检查 **Tokenizer 边界与 Chat Template**：是否在多轮拼接时重新渲染历史消息导致特殊分隔符或空白字符微调，造成第 1 个变更 Token 之后的全部块哈希失效。
- ④ 检查 **滚动裁剪策略**：是否启用了“每轮滑窗丢弃最早 1 条消息”——滑窗会把前缀起点逐轮左移，导致整条历史 Prefix Hash 100% 失效！应改为固定锚点的周期性 Compaction。

</details>
