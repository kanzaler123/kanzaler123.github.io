---
id: coding-resume-mock
title: 手撕代码与实习模拟
titleEn: Coding Drills & Mock Prep
stage: 验收冲刺层
stageEn: Ship & Interview
stageOrder: 3
order: 2
prereqs: [capstone-bench, infra-sys-design]
crossPrereqs: [cuda-gemm-opt]
status: todo
deliverable: 完成高频手撕题清单（算子/并发/状态机）、简历量化重写与至少 2 轮完整项目深挖模拟面试
---

# 手撕代码与实习模拟

> **定位**：AI Infra / Agent Infra 实习面试的临门一脚只考三件事：**限时手撕硬核代码零卡壳**、**简历每一行数字都扛得住 5 层连环追问**、**结构化表达透出真实工程品味**。本节点将你前 5 个阶段的积累收口为可直接拿 Offer 的考前闭环。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：懂原理不等于 25 分钟在共享屏幕上能零 Bug 默写出来——AI/Agent Infra 面试最高频的不是偏门竞赛题，而是 4 个反复出现的底层原语（**数值稳定 Online Softmax、LRU 前缀缓存、令牌桶限流、有界异步重试**），加上**把简历每条数字练到经得起 5 层连环追问**。
- **生活类比（驾校科目三路考 vs 看交规书）**：
  - 看懂了 FlashAttention 和异步并发的原理，就像背熟了科目一交通法规；但面试官把空白 IDE 推到你面前，就像考官让你立刻上车变道入库——平时没闭卷敲过肌肉记忆，临场就会在 `exp(1000)` 溢出、把 `Semaphore` 锁错套在 `sleep()` 外面、或者忘了重抛 `CancelledError` 这些细节上直接熄火。
  - **数值稳定 Softmax 一秒直觉**：直接算 $e^{1000}$ 计算机立刻溢出报错；只要所有数先减去最大值 $1000$ 变成 $e^{0}=1$，数学结果**丝毫不变**，却永远不会溢出！
- **极简可跑玩具（10 行纯 Python 秒懂为什么面试必考 Safe / Online Softmax）**：

```python
import math
xs = [1000.0, 1001.0, 999.0]
try:
    naive = [math.exp(x) for x in xs]
except OverflowError as e:
    print("朴素 exp(x) 直接崩了:", e)
m = max(xs)
exps = [math.exp(x - m) for x in xs]
safe_probs = [e / sum(exps) for e in exps]
print("减去最大值后稳定概率:", [round(p, 4) for p in safe_probs])
```

> 接下来进入 `§1` 与 `§2`，你将拿到 AI Infra × Agent Infra 9 题手撕清单、简历量化重写对照表与 5 层项目深挖防线。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

很多实力不错的同学倒在终面，往往输在“懂原理但没练过临场输出”的三大断层：

1. **手撕断层**：懂 GQA 和 KV Cache 原理，但面试共享屏幕上让你 25 分钟写出无 bug 的 `repeat_kv` + causal mask + 增量解码，却在张量广播维度和缓存拼接处卡死；或写 `asyncio` 任务池忘记取消传播与信号量释放。
2. **简历断层**：满篇“熟悉 vLLM 原理、实现了基于 LangGraph 的多 Agent 系统”，既无痛点基线也无实测数据，一面直接被当成调包同学按八股速筛。
3. **深挖断层**：简历上好不容易写了“TTFT 降低 62%”，但面试官连续追问第 3 层（怎么排除了缓存预热偏差？显存换了什么代价？扩到 10 倍并发先崩哪？），瞬间词穷。

```mermaid
flowchart LR
    A["限时手撕闭卷刷题 (AI Infra 5 题 + Agent 并发 4 题)"] --> B["简历量化重构 (痛点 + 方案 + 消融数字 + 展示站直链)"]
    B --> C["5 层项目深挖防线卡 (选型 / 原理 / 归因 / 故障 / 10x)"]
    C --> D["2 轮全真模拟面试 (AI Infra 专场 + Agent Infra 专场)"]
    D --> E["录音复盘 + 薄弱点定向补丁 -> 投递拿 Offer"]
```

## 2. 完整方法论：手撕评分 Rubric、简历量化重写与 5 层项目深挖

### 2.1 高频手撕题限时清单与 4 维打分标准（单题 20~30 min）

- **AI Infra 硬核 5 题**：
  1. **GQA + 增量 KV Cache Forward**（PyTorch）：精准处理 Prefill 与 Decode 阶段不同的 Attention Mask 与 KV 拼接，数值对齐无 Cache 版本误差 $< 10^{-5}$。
  2. **Online Softmax / 简化版 FlashAttention Forward**（Python/Triton）：分块维护 running max $m_i$ 与归一化因子 $l_i$，不物化 $O(N^2)$ 注意力矩阵。
  3. **CUDA Warp Shuffle 归约 & Shared Memory Tiled GEMM**（CUDA C++ / Triton）：避免 Bank Conflict、处理非对齐边界条件。
  4. **极简 PagedAttention BlockManager 或 Ring-AllReduce 模拟**：物理块表分配/引用计数写时复制（CoW），或两阶段 Reduce-Scatter + AllGather 模拟。
  5. **Transformer 显存 / FLOPs / MFU 定量计算函数**（如 `infra-sys-design` 模板）。
- **Agent Infra & 系统并发 4 题**：
  1. **有界并发异步任务池（`asyncio`）**：`Semaphore` 限流 + 单任务 `wait_for` 超时 + 指数退避带抖动（Jitter）重试 + 取消传播。
  2. **令牌桶限流（Token Bucket）+ 三态熔断器（Closed / Open / Half-Open）**。
  3. **LRU / Prefix Radix Tree 缓存**：支持前缀匹配裂变与引用计数驱逐。
  4. **Checkpoint / Replay 状态机循环**：基于 WAL 恢复进度并跳过已落盘的幂等步骤。
- **通用算法底盘**：LeetCode Hot 100 高频图论（拓扑排序/最短路）、LRU/LFU、Trie、单调栈、并发队列，确保机试初筛稳过。
- **手撕自评 Rubric（满分 20 分，≥16 分达标）**：① 核心逻辑正确与单测通过（8 分）；② 边界条件/空输入/超时资源释放（4 分）；③ 时间与空间复杂度准确分析（4 分）；④ 边写边讲结构清晰、主动先沟通接口（4 分）。

### 2.2 简历量化重写（Before vs After 实战模板）

**重写铁律**：彻底删除“熟悉 / 了解 / 实现了”，强制采用 **`[跨层痛点] + [核心工程方案] + [含基线条件的量化收益] + [可验证链接]`**。

| 维度 | 修改前（典型筛选淘汰写法） | 修改后（高辨识度实习 Offer 写法） |
| :--- | :--- | :--- |
| **推理 × Agent 前缀与解码** | 熟悉 SGLang 和 XGrammar，用它们搭建了一个 Coding Agent 后端，提高了响应速度和 JSON 准确率。 | 针对 16 并发 10 轮 Coding Agent 重复 Prefill 占 90%+ 及 JSON 重试痛点，设计 Append-Only `ContextCompiler` + 前缀哈希路由网关并接入 SGLang RadixAttention 与 XGrammar；RTX 4090 单卡实测 Warm Turn **P95 TTFT 降低 68%**（820ms→260ms）、缓存命中率达 **89%**、工具调用首跳合规率 **100%**（Decode 吞吐损耗 <3%）。 |
| **沙箱与 Durable Harness** | 使用 Docker 实现了一个安全代码执行环境，支持多轮 Agent 任务运行和错误日志记录。 | 构建面向多轮代码执行的 **Docker Warm Pool + Durable WAL Harness**，实现只读根文件系统、cgroup 限额、Egress 域名白名单及幂等重放防重；沙箱 P95 交付延迟从 **680ms 压至 48ms**，在 30 题自动化回归集上 `pass^3` 提升 14%，通过死循环/进程崩溃故障注入零槽位泄漏验证。 |
| **Agentic RL 底座** | 学习了 verl 框架，在单卡上微调了 Qwen 0.5B 模型并做了 GRPO 实验。 | 拆解 `verl` 3D-HybridEngine 并自研单卡多轮 Coding GRPO 闭环（异步 Rollout + 暖池单测 Verifier + 严格 Observation `loss_mask` 移位对齐）；实测消除长尾等待后 Rollout 吞吐提升 **1.8×**，50 步训练验证集工具正确率提升 **+19%**，并附关闭 Observation Mask 导致 KL 发散的完整消融证据。 |

### 2.3 项目深挖 5 层连环追问卡片库（考前必写）

为简历上的融合项目提前备好这 5 层问答，面试官无论从哪切入都在你的火力网内：

1. **L1 架构选型层**：为什么选 SGLang RadixAttention / XGrammar / Docker Warm Pool，而不是纯 vLLM / Prompt 重试 / Firecracker？各自临界点在哪？
2. **L2 底层实现层**：你的 `ContextCompiler` 如何保证工具表顺序与截断幂等？FSM 掩码如何处理跨符号 BPE Token？多轮 GRPO `shift_mask` 移位细节怎么防止错位 1 个 Token？
3. **L3 压测归因层**：你报的“TTFT 降 68%”是如何排除 Warmup 和提示词长度差异的？单因素消融中每项优化分别贡献了多少？对应的显存或吞吐代价是多少？
4. **L4 故障与一致性层**：工具执行到一半 Worker 宕机重启，如何保证非幂等外部调用不被重复执行？并发瞬时打满沙箱池时怎么背压而不是 OOM？
5. **L5 10× 规模演进层**：现在是单卡 16 并发，若扩到 64 卡、1000 并发多租户生产集群，最先崩溃的三个模块是什么？你会如何切分成分布式路由、LMCache/Mooncake 与 Firecracker 集群？

## 3. 工程实战与最小可运行模板

下面是一份可直接运行的 **高频双核手撕自测包（`coding_drill_pack.py`）**：包含 **PyTorch GQA + 增量 KV Cache** 与 **`asyncio` 有界并发池 + 超时退避 + 三态熔断器** 两道高频真题参考实现及自动化验收单测——建议合上本页，自己新建文件限时 25 分钟默写后对比跑测！

```python
"""高频手撕双核自测包：1) PyTorch GQA+KV Cache  2) asyncio 并发池+退避+熔断器。"""
import asyncio
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class GQAAttentionWithKVCache(nn.Module):
    """面试高频 AI Infra 题：Grouped-Query Attention 支持增量 KV Cache。"""
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)
        # 按组复制 KV 头以匹配 Q 头数
        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)
        total_len = k_exp.size(2)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 构造严格因果掩码：当 seq_len > 1（Prefill 或 Chunked Prefill）屏蔽未来位
        if seq_len > 1:
            past_len = total_len - seq_len
            mask = torch.triu(torch.ones(seq_len, total_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
            scores = scores.masked_fill(mask, float("-inf"))
        out = torch.matmul(F.softmax(scores, dim=-1), v_exp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.wo(out), present_kv


class CircuitBreaker:
    """三态熔断器：CLOSED -> OPEN -> HALF_OPEN。"""
    def __init__(self, fail_threshold: int = 3, recovery_s: float = 0.2) -> None:
        self.fail_threshold, self.recovery_s = fail_threshold, recovery_s
        self.failures, self.opened_at = 0, 0.0
        self.state = "CLOSED"

    def allow(self) -> bool:
        if self.state == "OPEN":
            if time.monotonic() - self.opened_at >= self.recovery_s:
                self.state = "HALF_OPEN"
                return True
            return False
        return True

    def on_success(self) -> None:
        self.failures, self.state = 0, "CLOSED"

    def on_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.fail_threshold:
            self.state, self.opened_at = "OPEN", time.monotonic()


async def run_bounded_pool(coro_fns: list, max_conc: int, timeout_s: float, max_retries: int, breaker: CircuitBreaker) -> list:
    """面试高频 Agent Infra 题：限并发 + 单任务超时 + 指数退避 + 熔断保护。"""
    sem = asyncio.Semaphore(max_conc)

    async def _worker(fn):
        for attempt in range(max_retries + 1):
            try:
                async with sem:
                    if not breaker.allow():  # 拿到槽位后再检一次，避免排队协程绕过已打开熔断器
                        raise RuntimeError("CIRCUIT_OPEN")
                    res = await asyncio.wait_for(fn(), timeout=timeout_s)
                breaker.on_success()
                return res
            except asyncio.CancelledError:
                raise  # 严禁吞掉外部取消传播
            except RuntimeError as e:
                if str(e) == "CIRCUIT_OPEN":
                    raise
                breaker.on_failure()
                if attempt == max_retries:
                    raise
                await asyncio.sleep(0.01 * (2**attempt))
            except Exception:
                breaker.on_failure()
                if attempt == max_retries:
                    raise
                await asyncio.sleep(0.01 * (2**attempt))

    return await asyncio.gather(*(_worker(fn) for fn in coro_fns), return_exceptions=True)


async def run_self_tests() -> None:
    # 1) 验证 GQA 增量 KV Cache 与全量前向数值严格一致
    torch.manual_seed(0)
    attn = GQAAttentionWithKVCache(d_model=64, n_heads=8, n_kv_heads=2).eval()
    x = torch.randn(2, 10, 64)
    full_out, _ = attn(x)
    prefill_out, kv = attn(x[:, :6])
    step_outs = [prefill_out]
    for i in range(6, 10):
        o, kv = attn(x[:, i : i + 1], past_kv=kv)
        step_outs.append(o)
    inc_out = torch.cat(step_outs, dim=1)
    max_diff = (full_out - inc_out).abs().max().item()
    assert max_diff < 1e-5, f"KV Cache mismatch: {max_diff}"

    # 2) 验证并发池重试恢复与熔断快败
    state = {"flaky": 0}
    async def flaky_ok():
        state["flaky"] += 1
        if state["flaky"] == 1:
            raise ValueError("transient")
        return "ok"

    async def always_slow():
        await asyncio.sleep(0.5)

    cb = CircuitBreaker(fail_threshold=2, recovery_s=1.0)
    r1 = await run_bounded_pool([flaky_ok], max_conc=2, timeout_s=0.1, max_retries=2, breaker=cb)
    r2 = await run_bounded_pool([always_slow, always_slow, always_slow], max_conc=1, timeout_s=0.02, max_retries=0, breaker=cb)
    assert r1 == ["ok"] and any("CIRCUIT_OPEN" in str(e) for e in r2)
    print(f"[PASS] GQA KV Cache max_diff={max_diff:.2e} | Async Pool & CircuitBreaker verified!")


if __name__ == "__main__":
    asyncio.run(run_self_tests())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

市面上四个高星大模型/Agent 面试仓库（`Imironman123/llm-interview-notes`、`adongwanai/AgentGuide`、`youngyangyang04/llm-master`、`ChanChiChoi/llm-from-zero-to-interview`）与真机算子刷题平台（`LeetGPU`、`srush/triton-puzzles`）彼此有大量内容重叠——如果按仓库逐本死背，不仅低效还极易陷入“八股背得熟、现场敲不出、追问三层就卡壳”的误区。

把这 5 个来源去重合并后，AI Infra × Agent Infra 实习面试的真实考察面恰好收敛为**四条结构化冲刺赛道（4-Track Sprint Bank）**，每条赛道明确分工、绝不重复刷题：

| 冲刺赛道 | 融通后的核心来源 | 面试考察形式与限时 | 核心去重题库清单 | 达标通关标准 |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1 · 手撕 GPU / Triton 算子** | `LeetGPU`（主战真卡）+ `srush/triton-puzzles`（边界补强） | 共享屏手写 CUDA C++ / Triton（25–30 min） | Vector Add、Warp Shuffle Reduction、Fused Softmax、RMSNorm、Shared Memory Tiled MatMul、FlashAttention Forward | 零查文档写出正确指针/掩码逻辑，能口头算清 Shared Memory 占用、Bank Conflict 与合并访存 |
| **Track 2 · 手撕 Transformer / KV / 采样组件** | `ChanChiChoi/llm-from-zero-to-interview`（手撕主库）+ `Imironman123/llm-interview-notes`（定量校验） | 白板/在线 IDE 写纯 PyTorch（20–25 min） | BPE 分词合并、RoPE 旋转位置编码、GQA + 增量 KV Cache（含 Chunked Prefill Mask）、SwiGLU + RMSNorm、LoRA 线性层、Top-k / Top-p / Temperature 采样 | 现场构造 `torch.allclose` 数值对齐单测误差 $<10^{-5}$，精准处理 `past_len` 偏移与广播维度 |
| **Track 3 · 手撕异步并发 / 调度器 / 状态机** | `adongwanai/AgentGuide`（工程架构）+ `youngyangyang04/llm-master`（vLLM/MCP 机制） | Python `asyncio` / 数据结构手写（25 min） | 有界并发异步池（信号量+超时+指数退避+取消传播）、Token Bucket + 三态熔断器、PagedAttention BlockManager（CoW）或 Prefix Radix Tree、Durable WAL Checkpoint 重放 FSM | 并发与超时故障注入下**零槽位泄漏、零吞取消异常、零非幂等重放**，时间/空间复杂度一次报准 |
| **Track 4 · 简历量化与 5 层项目深挖防线** | `Imironman123/llm-interview-notes`（系统深挖）+ `adongwanai/AgentGuide`（Agent 防线）+ `youngyangyang04/llm-master`（源码级真题） | 20–30 min 简历项目 5 层连环追问 + 源码对照 | vLLM/SGLang 调度与 KV 内存源码深挖、DeepSpeed ZeRO 通信量、MCP/沙箱安全边界、融合项目 5 层防线（选型/实现/归因/故障/10× 演进） | 把一切抽象八股顺滑锚定回**自己写过的代码模块、实测消融数字与展示站图表** |

### 4.2 四大赛道高频失分点与源码级不变量拆解

#### 1) Track 1（GPU / Triton 算子：`LeetGPU` × `triton-puzzles`）必守不变量

- **越界掩码与归约哨兵值**：Triton 写 Fused Softmax 时，对越界列 `mask = cols < N` 做 `tl.load(..., other=-float("inf"))`（**绝不能填 `0.0`**，否则负数行求 `tl.max` 会被错误拉抬到 `0.0`）；RMSNorm / Softmax 在 BF16/FP16 输入下必须转 `tl.float32` 做平方和与指数归约后再转回低精度，避免下溢或方差精度崩塌。
- **CUDA Warp Shuffle 与 Tiled GEMM 边界**：Warp 级归约采用 `for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);`，跨 Warp 经 Shared Memory 二次归约；Tiled MatMul 加载 A/B 分块时必须做双重越界清零保护（`row < M && k_idx < K`），并在列共享内存布局中对易冲突步幅加 `+1` Padding 规避 32-way Bank Conflict。
- **FlashAttention Forward 核心递推**：分块遍历 $K_j, V_j$ 时在线维护行最大值 $m_i$ 与指数归一化分母 $l_i$：

  $$
  m_{\text{new}} = \max(m_i, m_{ij}), \qquad l_{\text{new}} = e^{m_i - m_{\text{new}}} l_i + e^{m_{ij} - m_{\text{new}}} l_{ij}
  $$

  $$
  O_{\text{new}} = e^{m_i - m_{\text{new}}} O_i + e^{m_{ij} - m_{\text{new}}} P_{ij} V_j
  $$

  **高频陷阱**：在遍历完所有 $K_j$ 分块前不要急着除以 $l_{\text{new}}$（循环末尾统一做一次 $O / l$ 即可减少除法并提升数值稳定），且 Causal Mask 仅需作用在主对角线分块内，上三角块直接 `continue` 跳过。

#### 2) Track 2（Transformer / KV / 采样：`llm-from-zero-to-interview`）必守不变量

- **RoPE 增量位置偏移（头号扣分点）**：旋转公式对相邻或前后半维 $(x_0, x_1)$ 施加 $(x_0\cos\theta - x_1\sin\theta,\; x_0\sin\theta + x_1\cos\theta)$；Decode 单步推理时**必须从 `position_id = past_len` 开始查表**，漏加 `past_len` 会让所有新生成 Token 永远被旋转到位置 `0`。
- **GQA + Chunked Prefill 因果掩码**：如本节点第 3 节代码所示，当 `past_kv` 非空且新输入 `seq_len > 1` 时，注意力矩阵是 `[seq_len, past_len + seq_len]` 的矩形，上三角因果掩码必须设 `diagonal = past_len + 1` 而非 `1`；KV 头复制必须用 `repeat_interleave(n_rep, dim=1)` 保持组内连续对应（而非整组 `repeat` 错乱配对）。
- **LoRA 初始化与 Top-p（Nucleus）边界截断**：
  - LoRA 必须初始化 $A \sim \mathcal{N}(0, \sigma^2)$、**$B = \mathbf{0}$**，保证训练第 0 步增量 $\Delta W = \frac{\alpha}{r}BA = \mathbf{0}$ 不破坏预训练权重起点。
  - Top-p 采样将概率降序排列并计算累积和 `cumsum` 后，屏蔽掩码必须**右移一位**：`remove_mask[..., 1:] = cumsum[..., :-1] > p` 且 `remove_mask[..., 0] = False`——保证刚好跨过阈值 $p$ 的那个边界 Token 以及概率最高的第 1 个 Token 绝不被误删！
- **BPE 合并优先级**：编码推理时必须按训练词表记录的 **Merge Rank 最小者优先**迭代合并相邻 Token 对，而非从左到右贪心匹配。

#### 3) Track 3（异步并发 / 调度 / 状态机：`AgentGuide` × `llm-master`）必守不变量

- **`asyncio` 并发池三条铁律**：① `async with sem:` **必须放在重试循环内部**（严禁包在 `backoff sleep` 外面占着茅坑休眠堵死健康请求）；② `except asyncio.CancelledError: raise` 必须在兜底异常前显式重抛；③ Token Bucket 与 Circuit Breaker 计时器必须使用单调时钟 `time.monotonic()`，防止 NTP 校时回拨引发永久熔断或令牌负数。
- **Paged KV BlockManager 与 Prefix Radix Tree**：块表支持写时复制（CoW）时，修改引用计数 `ref_count > 1` 的物理块前必须分配新块并递减原块计数；Radix Tree 驱逐仅允许从 `lock_ref == 0` 的叶节点自底向上回收。
- **Durable WAL 状态机**：任何非幂等工具调用前先落盘 `INTENT` 记录，执行完毕再写入 `COMMITTED` 与结果摘要；崩溃重放时命中已提交步骤直接返回缓存结果，杜绝重复扣费或重复执行。

#### 4) Track 4（源码深挖与项目 5 层反杀：`llm-interview-notes` × `AgentGuide` × `llm-master`）

`youngyangyang04/llm-master` 与 `Imironman123/llm-interview-notes` 汇总了大厂面试最爱深追的源码模块——**vLLM（`LLMEngine` / `Scheduler` / `BlockSpaceManager`）**、**DeepSpeed（ZeRO-1/2/3 分片与卸载通信）**、**SGLang（`RadixCache` / Overlap Scheduler）** 以及 **MCP（JSON-RPC 传输与工具网关权限隔离）**。回答这类问题的高分策略是<strong>“原理一句定调 → 核心数据结构点名 → 立刻锚定回自己的 Capstone 实测”</strong>：
- 例：当面试官按 `llm-master` 题库追问“vLLM 发生显存不足抢占（Preemption）时 Swap 和 Recompute 怎么选？”时，先报出两者的核心权衡（Swap 占 PCIe 带宽与 Host RAM、Recompute 吃 Prefill 算力），紧接着自然切回你在融合项目中做的单卡定量测算（如 Qwen2.5-7B@16K PCIe 回载 ~41 ms vs 重算 ~1,500 ms 的临界公式及 LMCache 消融数据），顺势把面试主动权拉回自己的 5 层防线内。

### 4.3 工程规范、经典基准与跨阶段衔接

#### 考前 14 天双栈闭卷冲刺排期（零重复、强输出）

1. **Day 1–4（底层手撕肌肉记忆）**：每天限时 2 题完成 Track 1（`LeetGPU` 6 道核心算子 + `triton-puzzles` 前 8 关）与 Track 2（`llm-from-zero-to-interview` 的 BPE / RoPE / GQA+KV / LoRA / Top-p 闭卷默写与单测验证）。
2. **Day 5–8（系统并发与定量查漏）**：闭卷限时刷通 Track 3 全部 4 道并发/调度/状态机真题，并用 `Imironman123/llm-interview-notes` 逐条过筛显存、带宽、ZeRO/3D 并行与推理调度公式盲点。
3. **Day 9–11（简历量化与 5 层防线定稿）**：对照 `AgentGuide` 与本节点 2.2 节完成 1 页简历量化改写（挂齐 GitHub 与 `kanzaler123.github.io` 直链），为每个主项目写出完整 5 层连环追问卡片并核对源码行号与消融表数字。
4. **Day 12–14（全真计时模拟与定向补丁）**：完成 1 场 45 分钟 **AI Infra 专场** + 1 场 45 分钟 **Agent Infra 专场**模拟面试，全程录音转写，针对暴露出的卡壳点当晚补齐代码单测与速算推导。

#### 跨阶段闭环衔接

- **系统设计与量化速算防线**：直接联动 [`infra-sys-design`](/notes/05-capstone-and-internship/infra-sys-design/) 的 1 页定量速算卡与 6 大高频白板模板，补齐面试中“非编程轮”的架构推演能力。
- **作品集与实测证据源头**：直接引用 [`capstone-bench`](/notes/05-capstone-and-internship/capstone-bench/) 产出的消融表、三层 Trace 截图与展示站直链，让简历上的每一个百分数都能当场亮出证据。
- **Triton 算子底层补强**：若 Track 1 手撕 Triton 指针算术或二维分块掩码卡顿，立即回查 [`triton-kernels`](/notes/03-ai-infra-basics/triton-kernels/) 复习 Block Pointer 与 Softmax/RMSNorm 内存布局。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| GPU 在线刷题平台 | **LeetGPU** & **triton-puzzles** | 真卡限时 CUDA/Triton 算子（Vector Add / Reduction / Softmax / RMSNorm / Tiled GEMM / FlashAttention） | [`leetgpu.com`](https://leetgpu.com) · [`srush/triton-puzzles`](https://github.com/srush/triton-puzzles) |
| 从零手撕题库 | **llm-from-zero-to-interview** | 纯 PyTorch 手撕 BPE、RoPE、GQA+KV Cache、SwiGLU、LoRA、Top-p 采样与高危边界不变量 | [`ChanChiChoi/llm-from-zero-to-interview`](https://github.com/ChanChiChoi/llm-from-zero-to-interview) |
| AI Infra 高频考点 | **llm-interview-notes** | 推理/训练显存与通信定量速算、PagedAttention/Chunked Prefill/PD 分离、ZeRO/3D 并行与量化高频深挖 | [`Imironman123/llm-interview-notes`](https://github.com/Imironman123/llm-interview-notes) |
| Agent 工程演进防线 | **AgentGuide** | AI Infra × Agent 工程栈演进、Context 纪律、MCP 安全、沙箱隔离与 `pass^k` 评测架构答辩 | [`adongwanai/AgentGuide`](https://github.com/adongwanai/AgentGuide) |
| 源码级大厂真题 | **llm-master** | vLLM / DeepSpeed / SGLang 源码级追问、Agent 编排与 MCP 协议大厂面试真题拆解 | [`youngyangyang04/llm-master`](https://github.com/youngyangyang04/llm-master) |

## 5. 知识掌握清单
- [ ] 闭卷 25 分钟内独立写出 GQA + KV Cache Forward，并现场通过全量 vs 增量数值一致性测试
- [ ] 闭卷写出 Online Softmax / 分块注意力核心递推公式与 Triton/Python 实现
- [ ] 在 LeetGPU 或本地完成 Warp Shuffle 归约与 Shared Memory Tiled GEMM 算子练习
- [ ] 闭卷 25 分钟内写出 `asyncio` 限并发+超时+退避重试+取消传播任务池与三态熔断器
- [ ] 闭卷写出 Prefix Radix Tree / LRU 缓存与支持 Checkpoint 重放的极简状态机
- [ ] 简历所有项目条目完成量化改写（零空泛“熟悉/了解”），附上 GitHub 仓库与 `kanzaler123.github.io` 链接
- [ ] 为融合项目写出完整的 **5 层深挖问答卡片**（选型、原理、归因、故障、10× 演进）
- [ ] 完成至少 **2 轮全真计时模拟面试**（AI Infra 专场 + Agent Infra 专场）并逐项补漏

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node coding-resume-mock` 观察红灯（`TODO`），在 `labs/exercise.py` 闭卷完成高频四件套（Online Softmax 1D/2D、LRU Prefix Block Cache、Token-Bucket 限流器、Async 有界重试池）直到全绿，再用 `--mode bugs` 复现 `exp` 溢出、锁内退避堵死与系统时钟回拨故障（参考实现见 `labs/solution.py`）。

### Lab 1：9 题双栈手撕代码闭卷计时通关
- **执行步骤**：在 `./labs/coding-drills/` 目录下，对 2.1 节列出的 5 道 AI Infra 题与 4 道 Agent Infra 并发题逐一开启 25 分钟倒计时闭卷敲完并编写 `pytest` 验证脚本；在 `./notes/drill-log.md` 记录每题耗时、首次卡点与二次重写耗时。
- **定量验收标准**：9 道题全部 **100% 通过单元测试**，二次复写单题耗时均压至 **≤ 20 分钟**，且能口头准确报出每题时间/空间复杂度。

### Lab 2：精修实习简历 + 2 轮全真模拟面试复盘
- **执行步骤**：按 2.2 节重写 1 页精炼实习简历（附 GitHub 融合项目链接 + `kanzaler123.github.io` 展示站链接）；分别进行 1 轮 **AI Infra 专场**（45 min：项目深挖 + 定量速算 + GQA/Triton 手撕）与 1 轮 **Agent Infra 专场**（45 min：项目深挖 + 沙箱/KV 系统设计 + `asyncio` 并发手撕），将逐题回答录音转写和改进项整理进 `./notes/mock-interviews.md`。
- **验收标准**：两轮模拟均能在 5 层连环追问下全程引用自己真实代码与实测数字作答，并将暴露出的薄弱点全部补齐对应笔记与代码测试。

## 7. 过关自检题（含折叠参考要点）

1. **手写 `asyncio` 并发任务池时，为什么 `except Exception:` 前必须单独显式 `except asyncio.CancelledError: raise`？以及 `asyncio.Semaphore` 应该放在重试循环外还是循环内？**

<details><summary>参考思路与定量要点</summary>

- **严禁吞掉取消异常**：虽然 Python 3.8+ 中 `CancelledError` 继承自 `BaseException`，但若有人手滑写了裸 `except:` 或不恰当拦截，会导致外层超时/停机信号失效，协程沦为僵尸任务。显式重抛是生产级 `asyncio` 的铁律。
- **Semaphore 必须放在单次尝试内部（重试循环内）**：若把 `async with sem:` 包在 `sleep(backoff)` 外面，失败任务在指数退避休眠的几秒里会死占并发坑位，把所有健康请求全堵死！放进内部才能在退避期间释放坑位给其他任务。

</details>

2. **在手写增量解码 GQA + KV Cache 时，为什么在 Chunked Prefill（`seq_len > 1` 且 `past_kv is not None`）场景下，直接套用 `torch.triu(..., diagonal=1)` 的方阵因果掩码会悄悄算错？**

<details><summary>参考思路与定量要点</summary>

- 当 `past_len > 0` 且当前新 chunk 长度为 `seq_len > 1` 时，注意力分数矩阵形状是 `[seq_len, past_len + seq_len]`（矩形而非方阵！）。
- 第 $i$ 个新 Token 可以看到全部 `past_len` 个历史 Token 以及当前 chunk 内的 $0\dots i$ 个 Token，即只应屏蔽列索引 $> \text{past\_len} + i$ 的位置，因此上三角掩码的对角偏移必须是 `diagonal=past_len + 1`，而不是 `1`。这是面试手撕 KV Cache 最经典的隐藏扣分点。

</details>

3. **当面试官对你简历上“P95 TTFT 降低 68%”发出灵魂追问：“如果你不能改上层 Prompt，也不能换引擎，怎么进一步把尾延迟再降一半？”你如何回答？**

<details><summary>参考思路与定量要点</summary>

- 展示多维度系统工具箱而非单一手段：
  - ① **调度层**：启用 **Chunked Prefill** 避免长请求阻塞队列，并按 LPM（最长前缀匹配）聚类调度减少 KV 抖动；
  - ② **存储与路由层**：工具等待期启用 **LMCache Host DRAM 异步卸载** 避免显存不足被迫驱逐重算，多实例侧引入 **Prefix-Aware + Bounded-Load 路由** 消热点；
  - ③ **精度与计算层**：开启 **FP8 KV Cache / FP8 GEMM** 翻倍有效显存容量与 Prefill 算力；超长高并发场景进一步拆分为 **PD 分离** 架构消除 Prefill 与 Decode 互相干扰。

</details>

4. **反问环节（面试最后 5 分钟），怎么问出既展现你 AI Infra × Agent Infra 专业度又能获取真实团队含金量信息的问题？**

<details><summary>参考思路与定量要点</summary>

- 避开泛泛的“团队做什么业务”，改问具体架构瓶颈与工程现实：
  - ① “团队目前线上多轮 Agent 负载里，推理侧（Prefix Cache/KV 分层/受限解码）和执行侧（沙箱隔离/长尾容错）哪一环目前是最痛的瓶颈？”
  - ② “如果我作为实习生加入，前 2~3 个月大概会切入哪一块可量化的系统指标（例如 TTFT、沙箱启动、或 Agentic RL Rollout 吞吐）？”
  - ③ “团队内部怎么平衡推理/后训练优化带来的速度收益与多轮任务准确率回归门禁？”

</details>
