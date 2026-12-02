---
id: continuous-batching
title: 连续批处理与引擎调度
titleEn: Continuous Batching
stage: 调度引擎层
stageEn: Scheduling & Engines
stageOrder: 3
order: 1
prereqs: [paged-attention]
crossPrereqs: [python-asyncio]
status: todo
deliverable: 精读 nano-vllm/mini-sglang 调度核心并手写支持动态入队、完成释放与抢占的迭代级调度器
---

# 连续批处理与引擎调度

> **定位**：PagedAttention 把显存利用率拉到了 96%+，但如果调度器依然按“整批同进同出”的**静态批处理**运行，GPU 仍会在短请求傻等长请求的木桶效应里大量空转。**连续批处理（Continuous / Iteration-level Batching）**、**分块预填充（Chunked Prefill）**、<strong>抢占（Preemption）</strong>与 **CPU-GPU 重叠调度**共同构成了现代 LLM 推理引擎的大脑。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：连续批处理（Continuous Batching）打破了“一车人必须等最慢那位办完才能全员下车”的僵化规矩，只要有人一回答完，空位下一毫秒就塞进新用户，让 GPU 永不空等。
- **生活类比**：**Static Batching（静态批）** 像 4 人一组的旅游大巴：哪怕 3 位游客 2 分钟就买完票上车，全车也得原地熄火干等第 4 位逛 20 分钟的游客回来才发车下一批；**Continuous Batching（连续批）** 像旋转寿司吧台（4 个座位）：谁吃完立刻结账离开，门口排队的下一位顾客马上落座开吃，吧台座无虚席，整天翻台率直接翻倍！
- **16 行零依赖可跑玩具**（4 条长短不一的请求在 2 槽位上跑静态批 vs 连续批的步数对比）：

```python
reqs = [2, 12, 2, 10]  # 4 位客人的生成步数（2 短 2 长）

# 静态批（每 2 人锁死一组，短的必须陪长的空等）
static_steps = max(reqs[0], reqs[1]) + max(reqs[2], reqs[3])
static_util  = sum(reqs) / (static_steps * 2)

# 连续批（谁归零立刻补下一位）
slots, queue, cont_steps = [reqs[0], reqs[1]], reqs[2:], 0
while any(s > 0 for s in slots) or queue:
    slots = [max(0, s - 1) for s in slots]
    for i in range(2):
        if slots[i] == 0 and queue:
            slots[i] = queue.pop(0)
    cont_steps += 1
print(f"Static Batching    : {static_steps:>2} 步 | 槽位利用率 {static_util*100:5.1f}%")
print(f"Continuous Batching: {cont_steps:>2} 步 | 槽位利用率 {sum(reqs)/(cont_steps*2)*100:5.1f}%")
```

- **进入本节前记住这 3 个词**：
  1. **Iteration-Level Scheduling（迭代级调度）**：按“每吐 1 个 Token”而非“整条请求结束”为单位重新组批；
  2. **Padding Bubble（木桶空泡）**：静态批中短请求早早结束却被迫陪长请求空转浪费的算力槽位；
  3. **Chunked Prefill（分块预填充）**：把巨长提问切片穿插进逐字生成，防止新来长请求卡死老用户。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在传统视觉或 BERT 推理中，输入输出尺寸固定，Static Batching 把 $B$ 个样本凑成一组一起跑完毫无问题。但 LLM 生成长度具有剧烈的**长尾随机性**（有的用户只问“是或否”吐 8 个 Token，隔壁用户在写 2,048 Token 的代码）。

在 **Static Batching（请求级调度）** 下，整批 $B$ 条请求必须等最长那条吐出 `<eos>` 才能一起释放并放进新请求。设一个 Batch 中各请求的生成长度为 $L_1, L_2, \dots, L_B$，则静态批处理的有效槽位利用率严格等于：

$$
\eta_{\text{static}} = \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}
$$

举个真实的线上切片：$B = 4$ 条请求分别生成 `[32, 64, 128, 1024]` 个 Token，则 $\eta_{\text{static}} = \frac{1248}{4096} = \mathbf{30.5\%}$！将近 **70%** 的有效 Decode 并发槽位与对应显存在白白空转！

Orca（OSDI 2022）提出的 **Iteration-level Scheduling（迭代级调度，即 Continuous Batching）** 彻底打破了请求级捆绑：把调度粒度从“整条请求完成”细化到**每一个 Transformer Forward Step（每次吐 1 个 Token）**——任何请求只要在当前步输出 `<eos>`，立刻在下一步踢出并归还物理 KV 块，同时从等待队列塞入新请求，让 GPU 始终维持高饱和有效 Batch！

```mermaid
flowchart TD
    In["New Request (Tokenized)"] --> W["Waiting Queue (Prompt / Recompute)"]
    W -->|"KV Blocks & Token Budget Ready"| R["Running Queue (Active Decode / Chunked Prefill)"]
    R -->|"Next Step"| R
    R -->|"EOS or max_tokens"| F["Finished (Free KV Blocks Immediately)"]
    R -->|"KV Pool Exhausted (LIFO Victim)"| P["Preemption Decision"]
    P -->|"Recomputation (Drop KV)"| W
    P -->|"CPU Swap (PCIe Offload)"| S["Swapped Queue (Host RAM)"]
    S -->|"Swap-In When Free Blocks Recover"| R
```

## 2. 核心原理深挖

### 2.1 迭代级调度预算与 Chunked Prefill 融合机制

现代引擎（vLLM V1、SGLang、nano-vllm）的 `Scheduler.schedule()` 在每个推理 Step 必须同时守护三条硬边界：
1. **`max_num_seqs`**：单步允许活跃的最大序列数（控制总并发和 CUDA Graph 桶上限）；
2. **`max_num_batched_tokens`**：单步送进 GPU Forward 的**总 Token 预算**（如 2,048 或 4,096）；
3. **物理 KV 块余量**：`BlockManager.num_free_blocks` 足以满足本步新增的所有 Token 槽位。

**为什么不直接让长 Prompt 独占一个 Step，而要引入 Chunked Prefill（分块预填充）？**
- 设一条 8,192 Token 的新 Prompt 到达，同时有 32 条老请求正在流畅 Decode。如果整段做 Prefill，GPU 算完 8K Prompt 需要 ~300 ms，导致那 32 条老用户的 ITL 瞬间卡死 300 ms！
- **Chunked Prefill**（Sarathi-Serve / vLLM V1 默认策略）将该 Prompt 切成每步 512 Tokens 的小块，与 32 条正在 Decode 的 32 个 Token 打包成 `512 + 32 = 544` 个 Token 的**混合 Batch** 送进同一个大 GEMM！
  - **线性层（QKV / O / MLP）**：根本不区分 Prefill 还是 Decode，544 个 Token 拼成 $(544, d)$ 一次性走 Compute-bound 大 GEMM——32 个 Decode Token 相当于**几乎免费搭便车**！
  - **注意力层**：使用 `flash_attn_varlen` / FlashInfer 变长分页接口，通过 `cu_seqlens_q` 和 `block_tables` 一次 Kernel 同时处理不同长度的 Prefill Chunk 与 Decode Query。

### 2.2 显存耗尽时的抢占（Preemption）：Swap vs Recomputation 定量权衡

由于每条 `Running` 序列在 Decode 时都在持续增长并申请新物理块，即便入队时有足够显存，运行中途仍可能出现 **`num_free_blocks == 0`**。此时调度器必须挑选牺牲者（Victim，通常按 **LIFO 原则**踢出最晚进入 `Running` 的请求，确保早到请求尽早跑完释放所有块，防止全员饿死/活锁）。

踢出牺牲者后，对其已有长度为 $S$ 的 KV Cache 有两种处理策略，工程选型完全取决于定量耗时比较：

1. **CPU Swap（换出到主机 pinned 内存，后续再换回）**：双向经过 PCIe 总线（PCIe Gen4 x16 有效带宽 $\beta_{\text{PCIe}} \approx 24\;\text{GB/s}$，Gen5 约 $48\;\text{GB/s}$）：

   $$
   T_{\text{swap}} = \frac{2 \cdot M_{\text{KV}}(S)}{\beta_{\text{PCIe}}}
   $$

2. **Recomputation（直接释放物理块，重新放回 `Waiting` 队列，稍后用当前 `prompt + 已生成 tokens` 重跑一次 Prefill）**：

   $$
   T_{\text{recompute}} \approx \frac{2 P S + 2 L S^2 d_{\text{model}}}{\pi_{\text{eff}}}
   $$

**代入真实数字算一笔账**（Llama-3-8B BF16：$P=8\text{B}, L=32, d=4096$, KV=$128\;\text{KiB/tok}$；A100 $\pi_{\text{eff}} \approx 220\;\text{TFLOPS}$，PCIe Gen4 $\beta_{\text{PCIe}} \approx 24\;\text{GB/s}$）：
- **长序列 $S = 4096$**：
  - $M_{\text{KV}} = 512\;\text{MiB} \approx 0.537\;\text{GB} \Rightarrow T_{\text{swap}} \approx \frac{2 \times 0.537}{24} \approx \mathbf{44.7\;\text{ms}}$；
  - $\text{FLOPs} \approx 65.5 + 4.4 = 70\;\text{TFLOPs} \Rightarrow T_{\text{recompute}} \approx \frac{70}{220} \approx \mathbf{318\;\text{ms}}$！此时 Swap 比全量重算快 **7×**！
- **为什么 vLLM V1 默认反而只启用 Recomputation（而不默认做 Swap）？**
  1. 在较短序列（$S \le 512$）或 H100 FP8（$\pi_{\text{eff}} \approx 1000\;\text{TFLOPS}$）下，$T_{\text{recompute}}$ 本身仅 5–15 ms，且可随 Chunked Prefill 与其他请求拼批重算；
  2. CPU Swap 必须在主机端预留巨量 Pinned Memory、管理异步 CUDA Copy Stream 且极易在多卡共抢同一条 PCIe Root Complex 时严重拥堵；
  3. 实际生产更倾向**避免触发抢占**（合理限制 `max_num_seqs` + 前缀缓存 + KV Offloading 专池）。

### 2.3 现代引擎全链路流水线与 Zero-Overhead Overlap Scheduling

一条请求在生产推理引擎中的完整生命周期经过七级流水线：
`API Server (HTTP/SSE) → Tokenizer → Scheduler → Block/Radix Manager → Model Runner (GPU Forward) → Sampler → Detokenizer`。

**为什么 CPU 调度与 GPU 计算必须异步重叠（Overlap Scheduling）？**
假设小模型或高带宽卡上单步 GPU Decode 只需 **4 ms**，而传统串行引擎每步都要：
1. GPU 算完并 `torch.cuda.synchronize()` 把采样出的 Token ID 拷回 CPU（0.5 ms）；
2. Python Scheduler 检查 `<eos>`、更新 Block Table、组装下一批 Input Tensor（1.5–2.5 ms）；
3. 才重新向 GPU 发射下一步 Forward。

结果 GPU 有 **35%–50%** 的时间彻底空转在等 Python CPU！**SGLang（Zero-Overhead Scheduler）与 vLLM V1** 做了两项杀手级改造：
- **进程解耦**：把繁重的 HTTP 路由、Tokenizer、Detokenizer 拆进独立前端进程，主 `EngineCore` 专注调度与 GPU 发射；
- **1-Step Lookahead Overlap（一步前瞻重叠）**：当 GPU 正在执行第 $t$ 步 Forward 时，CPU **不等第 $t$ 步采样结果回来**，直接乐观看待当前活跃序列全部未结束，提前准备好第 $t+1$ 步的元数据与 Block Table 并异步压入 CUDA Stream 队列！GPU 一做完第 $t$ 步无缝切入第 $t+1$ 步（几乎 0 µs 气泡）；仅在后台发现某序列其实在第 $t$ 步已吐出 `<eos>` 时，把第 $t+1$ 步多算的那 1 个无效 Token 丢弃并回收其块！

## 3. 工程实战与最小可运行代码

下面的 `mini_scheduler.py` 在 `BlockPool` 之上完整实现了一个支持 **Waiting/Running 队列、Chunked Prefill（`max_num_batched_tokens`）、即刻完成释放与 LIFO Recompute 抢占**的 `ContinuousBatchScheduler`，并用 60 条长尾混合请求定量对比 Static Batching 与 Continuous Batching 的步数、吞吐加速比与槽位利用率！

```python
from collections import deque
from dataclasses import dataclass, field
import random
from typing import Deque, List, Tuple

@dataclass
class Request:
    req_id: int
    prompt_len: int
    target_out_len: int
    computed_tokens: int = 0
    generated_tokens: int = 0
    allocated_blocks: List[int] = field(default_factory=list)
    finish_step: int = -1

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.generated_tokens

    @property
    def is_finished(self) -> bool:
        return self.generated_tokens >= self.target_out_len

class BlockPool:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))

    def allocate_to(self, req: Request, target_tokens: int) -> bool:
        need = (target_tokens + self.block_size - 1) // self.block_size - len(req.allocated_blocks)
        if need <= 0:
            return True
        if len(self.free_blocks) < need:
            return False
        req.allocated_blocks.extend(self.free_blocks.pop() for _ in range(need))
        return True

    def free(self, req: Request):
        self.free_blocks.extend(req.allocated_blocks)
        req.allocated_blocks.clear()

class ContinuousBatchScheduler:
    def __init__(self, num_blocks=256, block_size=16, max_num_seqs=16, max_batched_tokens=512):
        self.pool = BlockPool(num_blocks, block_size)
        self.max_num_seqs, self.max_batched_tokens = max_num_seqs, max_batched_tokens
        self.waiting: Deque[Request] = deque()
        self.running: List[Request] = []
        self.finished: List[Request] = []
        self.preemptions = 0

    def _preempt(self, victim: Request):
        """Recomputation 抢占：清空物理块，重置进度并放回 waiting 队首优先恢复。"""
        self.pool.free(victim)
        victim.computed_tokens = 0
        self.waiting.appendleft(victim)
        self.preemptions += 1

    def step(self, step_idx: int) -> int:
        token_budget, scheduled_tokens, preempted_this_step = self.max_batched_tokens, 0, False
        next_running: List[Request] = []

        # 1. 优先调度 Running 队列（Decode 或未完 Chunked Prefill），不足时 LIFO 抢占尾部
        idx = 0
        while idx < len(self.running) and token_budget > 0:
            req = self.running[idx]
            rem = max(0, req.total_len - req.computed_tokens)
            num_new = min(rem if rem > 0 else 1, token_budget)
            while not self.pool.allocate_to(req, req.computed_tokens + num_new):
                preempted_this_step = True
                if len(self.running) - 1 > idx:
                    self._preempt(self.running.pop())
                else:
                    self._preempt(req); req = None; break
            if req is not None:
                token_budget -= num_new; scheduled_tokens += num_new
                req.computed_tokens += num_new
                if req.computed_tokens >= req.total_len:
                    req.generated_tokens += 1
                next_running.append(req)
            idx += 1

        # 2. 若未发生抢占且有并发与 Token 预算，接纳 Waiting 队列新请求（支持 Chunked Prefill）
        while not preempted_this_step and self.waiting and len(next_running) < self.max_num_seqs and token_budget > 0:
            req = self.waiting[0]
            num_new = min(req.total_len - req.computed_tokens, token_budget)
            if not self.pool.allocate_to(req, req.computed_tokens + num_new):
                break
            self.waiting.popleft()
            token_budget -= num_new; scheduled_tokens += num_new
            req.computed_tokens += num_new
            if req.computed_tokens >= req.total_len:
                req.generated_tokens += 1
            next_running.append(req)

        # 3. 迭代结束即刻回收已完成请求的物理块
        self.running = []
        for req in next_running:
            if req.is_finished:
                req.finish_step = step_idx; self.pool.free(req); self.finished.append(req)
            else:
                self.running.append(req)
        return scheduled_tokens

def simulate_comparison():
    random.seed(7)
    specs = [(random.randint(32, 256), int(min(512, random.expovariate(1 / 90) + 16))) for _ in range(60)]
    total_out, B = sum(o for _, o in specs), 16
    static_steps = sum(max(o for _, o in specs[i : i + B]) + 1 for i in range(0, len(specs), B))
    static_slots = sum(len(specs[i : i + B]) * max(o for _, o in specs[i : i + B]) for i in range(0, len(specs), B))

    sched = ContinuousBatchScheduler(num_blocks=220, block_size=16, max_num_seqs=B, max_batched_tokens=512)
    for rid, (p, o) in enumerate(specs):
        sched.waiting.append(Request(rid, p, o))
    cb_steps = 0
    while sched.waiting or sched.running:
        cb_steps += 1; sched.step(cb_steps)

    print(f"测试集: {len(specs)} 条长尾请求 | 总生成 Tokens = {total_out}")
    print(f"[Static Batching]     总步数 = {static_steps:4d} | 平均有效槽位利用率 = {total_out/static_slots*100:.1f}%")
    print(f"[Continuous Batching] 总步数 = {cb_steps:4d} | 抢占次数 = {sched.preemptions} | 吞吐提速 = {static_steps/cb_steps:.2f}x")

if __name__ == "__main__":
    simulate_comparison()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

如果把 `GeeeekExplorer/nano-vllm`、`sgl-project/mini-sglang`、`vllm-project/vllm`（V1）与 `lishichengyan/awesome-ai-infra` 放在同一条演化轴上对比，就能彻底看穿现代 LLM 推理调度器的**三代架构演进逻辑**——它们解决的其实是逐层暴露出来的三大瓶颈：

1. **第一代痛点（GPU 槽位空转）$\to$ Iteration-level Scheduling**：用迭代级动态入队与即刻完成释放，把静态批处理的木桶填充浪费从 50%–70% 压缩至近 0%；
2. **第二代痛点（Prefill 阻塞 Decode 尾延迟）$\to$ 统一 Token 预算与 Chunked Prefill**：废除“整步纯 Prefill”或“整步纯 Decode”的硬切分，改为每步共享单一预算 `max_num_batched_tokens`，把长 Prompt 切成固定 Chunk 让 Decode 免费搭便车；
3. **第三代痛点（Python CPU 调度气泡反杀 GPU）$\to$ 进程解耦 + 1-Step Overlap Scheduling**：当单步 GPU 耗时降至 3–8 ms 时，传统“同步拿 Token $\to$ CPU 调度 $\to$ 发射下一步”会让 GPU 空等 35%–50%；现代引擎全部演化为“异步独立 `EngineCore` + 一步前瞻重叠调度”，实现 GPU 连续无缝满载。

**三大开源代码库调度器横向架构总览**：

| 核心机制 | `nano-vllm` (~1,200 行) | `mini-sglang` (~5,000 行) | `vLLM V1` (工业级重构) |
| :--- | :--- | :--- | :--- |
| **调度范式** | **Prefill-first 分离式**（有待 Prefill 就整步只跑 Prefill） | **Chunked Prefill + LPM 缓存优先调度** | **极简统一 Token 预算**（完全取消 `is_prefill` 标志） |
| **前缀复用结构** | 固定块链式 `xxhash` 映射表 | **RadixCache** 前缀树（任意粒度匹配 + LRU 叶子驱逐） | 固定块链式哈希 + O(1) 双向链表 LRU |
| **CPU-GPU 重叠** | 同步阻塞（每步等 `model_runner` 返回 Token ID） | **Zero-Overhead 1-Step Overlap**（GPU 跑 $t$ 时 CPU 备 $t+1$） | 独立 ZMQ `EngineCore` 进程 + 增量元数据 Diff + 异步采样重叠 |
| **抢占策略** | LIFO 丢弃回退 `waiting` 队首（Recomputation） | 基于 KV 池水位的回退重算 + 缓存优先淘汰 | 默认纯 Recomputation（取消 V0 复杂 CPU Swap 默认路径） |
| **CUDA Graph** | 仅 Decode 分桶静态录图回放 | Decode 离散分桶录图 + FlashInfer `plan/run` 联动 | **Piecewise CUDA Graph**（线性/Norm 全录图，仅挖出变长 Attention） |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

精读调度引擎源码的最佳路径是“**先 1 小时通读 `nano-vllm` 建骨架 $\to$ 再读 `mini-sglang` 吃透 RadixCache 与 Overlap $\to$ 最后对照 `vLLM V1` 看工业级极致解耦**”：

1. **`GeeeekExplorer/nano-vllm`（~1,200 行全景闭环）**：
   - **`nanovllm/engine/llm_engine.py`（`LLMEngine.step()`）**：整个引擎的主循环精炼到只有三步——`seqs, is_prefill = self.scheduler.schedule()` $\to$ `token_ids = self.model_runner.call("run", seqs, is_prefill)`（多卡 TP 下经由 `multiprocessing.shared_memory` 广播给子 Worker）$\to$ `self.scheduler.postprocess(seqs, token_ids)`（追加新 Token、检测 `<eos>` 或 `max_tokens` 并立即 `block_manager.deallocate(seq)` 归还物理块）。
   - **`nanovllm/engine/scheduler.py`（`Scheduler.schedule()`）**：不到 90 行代码写出清晰的两段式调度：
     - **Prefill 分支**：优先遍历 `waiting` 队列，只要同时满足 `num_seqs < max_num_seqs`、`num_batched_tokens + len(seq) - seq.num_cached_tokens <= max_num_batched_tokens` 且 `block_manager.can_allocate(seq)`，就调用 `block_manager.allocate(seq)` 并转入 `running`；只要本步接纳了至少 1 条新请求，就立刻 `return scheduled_seqs, True`；
     - **Decode 分支**：若无新请求可入队，则轮询 `running` 队列；一旦遇到 `not block_manager.can_append(seq)`（物理块耗尽），通过 `while` 循环不断执行 **LIFO 抢占**——从 `running` 尾部 `pop()` 踢出最晚加入的请求（若队尾就是自己则踢自己），释放其物理块并 `waiting.appendleft(victim)` 插回等待队首，保证早到老请求顺利跑完释放全局显存。
     - **工程取舍**：Prefill-first 代码极其干净，但线上遇到连续到达的 8K 长 Prompt 时，正在 `running` 里的老请求会被整步阻塞（P99 ITL 飙升）——这正是为什么要接着读 `mini-sglang` 和 `vLLM V1`。
   - **`nanovllm/engine/model_runner.py`（`capture_cudagraph()` 与 `run_model()`）**：初始化时按离散桶 `graph_bs = [1, 2, 4, 8, 16, ..., max_bs]` 倒序录制 Decode CUDA Graph，所有图共享同一套预分配最大尺寸的 `graph_vars` 显存缓冲（`input_ids`、`positions`、`slot_mapping`、`context_lens`、`block_tables`、`outputs`）；推理时若 `not is_prefill and bs <= 512`，直接查出大于等于 `bs` 的最小桶图 `graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]`，把真实元数据原地拷进前 `bs` 行（尾部 `slot_mapping` 保持 `-1` 空操作！）后一键 `graph.replay()`。

2. **`sgl-project/mini-sglang`（~5,000 行 LMSYS 官方教学标杆）**：
   - **`minisgl/kvcache/radix_manager.py`（`RadixCache`）**：以 `RadixTreeNode` 构建压缩前缀树，每条边存变长 `key`（Token ID 切片）与对应的物理 KV 索引 `value`，每个节点维护 `lock_ref`（活跃请求引用计数，$>0$ 不可驱逐）和 `last_access_time`。`match_prefix()` 沿树下探返回最长命中前缀并按需分裂边（Split Edge）；物理池紧缺时 `evict(num_tokens)` 用最小堆按 LRU 从 `lock_ref == 0` 的叶子节点逐层回收，**完整打通了多轮对话、System Prompt 与 Tree-of-Thought 的自动复用**。
   - **`minisgl/scheduler/scheduler.py`（Chunked Prefill + LPM + 1-Step Overlap）**：
     - **Chunked Prefill 与缓存感知排序**：每次构造新批前，先用 RadixCache 探测 `waiting` 队列每条请求的命中前缀长度，按 **LPM（Longest Prefix Match）** 重排入队顺序（防止不同前缀交替进出引发缓存抖动），并将超长 Prompt 按 `prefill_budget` 切块送入；
     - **Zero-Overhead 1-Step Overlap 核心时序**：传统循环里 `step t` 必须等 GPU 采样出 `next_tokens` 拷回 CPU 后才能组装 `step t+1`；`mini-sglang` 在独立的 CUDA Stream 上发起 `step t` 的 GPU 计算与异步 D2H 拷贝，**不阻塞等待 `step t` 结果**，CPU 立即乐观假设 `step t` 全部请求继续 Decode，用预留的物理块和虚拟占位 Token 索引提前调度、组装并向 GPU 队列发射 `step t+1` 的 Kernel（`step t+1` 的嵌入查表在 GPU 端直接读取 `step t` 刚写进显存的 `next_tokens_gpu` 缓冲！），随后才同步回读 `step t` 的结果判断哪些请求其实已经吐出 `<eos>` 并清理状态。由此把 1–3 ms 的 Python 调度时间 100% 藏在 GPU 执行流水线背后！

3. **`vllm-project/vllm` V1 架构与调优清单（`vllm/v1/` × `lishichengyan/awesome-ai-infra`）**：
   - **进程彻底隔离**（`vllm/v1/engine/async_llm.py` $\leftrightarrow$ `core.py`）：前端 API Server 与 Tokenizer/Detokenizer 跑在独立进程，通过零拷贝 ZMQ 通道与 `EngineCore` 通信，确保 JSON 解析、SSE 流推送和 Python GIL 绝不干扰 GPU 发射节拍。
   - **统一 Token 预算调度器**（`vllm/v1/core/sched/scheduler.py`）：不再区分 Prefill 与 Decode 队列！每条请求只用两个整数刻画——已算 Token 数 `num_computed_tokens` 和总需求 Token 数；每一步从统一的 `token_budget = max_num_batched_tokens` 里按序扣减：Running 老请求先扣（Decode 扣 1，未完 Chunked Prefill 扣剩余预算），有余量再接纳 Waiting 新请求（自动切块）。同时，Worker 端常驻 `PersistentBatch` 状态，Scheduler 每步只传<strong>增量 Diff（`CachedRequestData`）</strong>而非把全量 BlockTable 重新从 CPU 打包传给 GPU！
   - **一线线上诊断清单（`lishichengyan/awesome-ai-infra`）**：监控四项核心告警指标即可快速定位调度失衡——(1) `gpu_cache_usage_perc > 90%` 且 `num_preempted_reqs > 0`（显存触发抢占雪崩，需调小 `max_num_seqs` 或开量化/KV FP8）；(2) `Waiting` 队列积压但 GPU 利用率 < 60%（`max_num_batched_tokens` 设太小或 CPU Tokenizer 瓶颈）；(3) P99 ITL 突然出现 200+ ms 周期毛刺（未开 Chunked Prefill 或分块预算过大）；(4) 平均 Batch Size 长期小于临界值 $B_{\text{crit}}$（流量不足或 `max_num_seqs` 限死了并发）。

### 4.3 核心论文精要与复现桥梁

**Orca**（Gyeong-In Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, **OSDI 2022**）

- **解决的核心痛点**：揭示传统深度学习推理服务（FasterTransformer / Triton Inference Server）采用 **Request-level Static Batching** 在自回归生成下的双重结构性浪费——(1) 早完成请求无法提前退出（槽位利用率跌至 $\eta_{\text{static}} = \frac{\sum L_i}{B \max L_i} \approx 30\%$）；(2) 新到达请求必须干等整批结束才能进入，加剧排队 TTFT。
- **两大奠基机制**：
  1. **Iteration-level Scheduling（迭代级调度）**：把调度器与执行引擎的控制粒度从 `run_request()` 细化为单步 `run_iteration()`，每生成一个 Token 就回到调度器做一次准入/退出决策，新请求 1 步内即可入批，完成请求 1 步内立即释放显存；
  2. **Selective Batching（选择性批处理）**：破解了“同一 Batch 内各请求历史长度和阶段不同怎么打包？”的难题——将 Transformer 层切分为**逐 Token 独立的非 Attention 算子**（QKV/O/MLP/Norm/Residual，直接把所有活跃请求的新 Token 拍平拼成零 Padding 的 2D Ragged 张量 `[total_tokens, d]` 进大 GEMM）与**序列相关的 Attention 算子**（按序列边界拆分或交由变长融合 Attention 内核各自处理，现代引擎中演进为 `flash_attn_varlen` 与 FlashInfer）。
- **核心量化收益与历史局限**：在相同延迟约束下，Orca 相对 FasterTransformer 取得高达 **36.9×** 的吞吐提升；但原论文仍按最大长度连续预分配显存（由后续 vLLM PagedAttention 补齐），且未切分超长 Prompt（由后续 Sarathi-Serve / vLLM V1 的 Chunked Prefill 补齐）。
- **单卡本地复现桥梁**：直接改造本节点第 3 节的 `mini_scheduler.py`——(1) 扫描生成长度指数分布的均值/方差，画出 Static Batching 与 Orca Iteration-level Batching 的吞吐加速比随长度方差增大的曲线；(2) 把 `max_batched_tokens` 设为 `100000`（退化为无分块 Orca）对比 `512`（开启 Chunked Prefill），记录每步活跃 Decode 请求的 P99 单步延迟毛刺，直观复现从 Orca 到 Sarathi-Serve 的演进动机。

**跨阶段衔接**：本节紧承 [paged-attention](/notes/03-ai-infra-basics/paged-attention/) 提供的无碎片物理块池与抢占回收能力；下一节点 [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/) 将把这些调度策略落到单卡真实引擎上做并发压测与 CUDA Graph 量化验证；而多卡多机尺度下的 Chunked Prefill 深度剖析与 **Prefill–Decode 分离（DistServe / Mooncake PD Disaggregation）** 将在阶段 4 [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/) 彻底展开。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `GeeeekExplorer/nano-vllm` | `llm_engine.py`、`scheduler.py`（Prefill-first + LIFO 抢占）与 `model_runner.py`（CUDA Graph 分桶） | [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) |
| 标杆源码 | `sgl-project/mini-sglang` | `RadixCache` 前缀树、Chunked Prefill + LPM 排序与 Zero-Overhead 1-Step Overlap 调度 | [sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang) |
| 标杆源码 | `vllm-project/vllm` (V1) | 解耦 `AsyncLLM`/`EngineCore`、统一 Token 预算调度器与增量 `CachedRequestData` Diff | [vllm-project/vllm](https://github.com/vllm-project/vllm) |
| 工程指南 | `lishichengyan/awesome-ai-infra` | 线上 TTFT/ITL/抢占率/`max_num_batched_tokens` 实战排障与调优清单 | [lishichengyan/awesome-ai-infra](https://github.com/lishichengyan/awesome-ai-infra) |
| 经典论文 | Yu et al. (OSDI 2022) | **Orca**：Iteration-level Scheduling、Selective Batching 零 Padding 拍平与 36.9× 吞吐突破 | `papers/README.md` (`continuous-batching`) |

## 5. 知识掌握清单
- [ ] 能用公式定量计算 Static Batching 的槽位浪费率 $\eta_{\text{static}}$，讲清迭代级调度如何消除木桶效应
- [ ] 熟悉调度器的完整状态机流转（`Waiting → Running → Swapped / Preempted → Finished`）与三大调度预算
- [ ] 理解 **Chunked Prefill** 为什么既能消除长 Prompt 引发的 Decode 卡顿（Generation Stall），又能让 Decode 免费搭便车
- [ ] 掌握显存耗尽时按 LIFO 选择抢占牺牲者的原因，能定量对比 **CPU Swap** 与 **Recomputation** 的耗时公式
- [ ] 清楚推理引擎从 API Server 到 Detokenizer 的 7 级流水线及各模块职责边界
- [ ] 理解为什么需要把 Tokenizer/Detokenizer 拆出主进程并做 **CPU-GPU Overlap Scheduling**（一步前瞻消除 GPU 气泡）

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现静态批、迭代级连续批与 Chunked Prefill 调度器，再运行 `python scripts/run-labs.py --node continuous-batching`（`--mode bugs` 复现长短混排空泡与长 Prompt 尖刺）。

### Lab 1：精读 `nano-vllm` 调度闭环并手绘端到端时序图
1. Clone `GeeeekExplorer/nano-vllm`，逐行阅读 `llm_engine.py` → `scheduler.py` → `block_manager.py` → `model_runner.py`。
2. 在 `./notes/engine_sequence.md` 中画出一张 Mermaid `sequenceDiagram`，标注一次 `engine.step()` 里从 `scheduler.schedule()`、`model_runner.run()`（Prefill vs Decode 分支）、采样、到 `scheduler.postprocess()` 释放 `<eos>` 块的完整调用链。

### Lab 2：扩展迷你调度器并对比 Swap vs Recomputation 开销
1. 将第 3 节代码保存到 `./labs/mini_scheduler.py` 并运行，观察不同物理块池容量（`num_blocks = 120 / 180 / 300`）下抢占次数的变化曲线。
2. 进阶改造：在模拟器里引入真实的 GPU 耗时模型（用你在第 2 章测得的本机 $\pi_{\text{eff}}$、$\beta_{\text{HBM}}$ 与 PCIe 带宽 24 GB/s），同时实现 `CPU Swap` 分支与 `Recomputation` 分支，测算在平均上下文 $S = 512$ vs $S = 4096$ 两种负载下，哪种抢占策略的端到端 P99 延迟更低。
3. **常见坑点**：实现 `Recompute` 抢占时，务必把被踢出请求插回 `waiting` 的<strong>队首（`appendleft`）</strong>而非队尾，并且如果当前步已经发生过抢占，**本步绝不再从 `waiting` 放新请求进来**，否则会陷入“刚踢出又放进”的调度抖动（Thrashing）！

## 7. 过关自检题（含折叠参考要点）

1. **在 Continuous Batching 中，同一 Batch 里不同请求的上下文长度各不相同（有的 50 tokens，有的 3000 tokens），为什么 Transformer 的线性层和 Attention 层还能打包在一起并行算？**

<details><summary>参考思路与定量要点</summary>

这正是 Orca 提出的 **Selective Batching（选择性批处理）** 与现代变长算子的结合：
- **所有非 Attention 层（QKV/O 投影、MLP、RMSNorm、Residual）**：计算都是**逐 Token 独立**的，根本不关心每个 Token 属于哪条序列！引擎只需把本步所有活跃请求的新 Token 沿序列维拍平拼接成一个 2D 紧凑张量 `[total_num_tokens, hidden_dim]`（**Ragged / Flattened Tensor，零 Padding！**），直接扔进一个大 GEMM 算子；
- **Attention 层**：才需要区分序列边界与各自不同的历史 KV 长度。现代引擎通过 **`flash_attn_varlen_func`** 或 **FlashInfer / PagedAttention** 传入前缀和数组 `cu_seqlens_q`、`seq_lens_kv` 和二维 `block_tables`，在单个融合 GPU Kernel 内让不同 Thread Block 并行处理不同序列各自长度的注意力。

</details>

2. **显存被打满触发抢占时，决定选 CPU Swap 还是 Recomputation（重算 Prefill）的定量判据是什么？为什么选受害者通常用 LIFO（踢最新进来的）而不是 FIFO（踢最早进来的）？**

<details><summary>参考思路与定量要点</summary>

- **Swap vs Recomputation 定量判据**：直接比较双向 PCIe 搬运耗时 $T_{\text{swap}} = \frac{2 M_{\text{KV}}(S)}{\beta_{\text{PCIe}}}$ 与 GPU 重算 Prefill 耗时 $T_{\text{recompute}} \approx \frac{2 P S + 2 L S^2 d}{\pi_{\text{eff}}}$：
  - 当模型大、上下文 $S$ 很长（如 8B+ 模型且 $S \ge 2048$）且 PCIe 空闲时，Swap 往往快数倍；
  - 当序列短、或芯片算力极强（如 H100 FP8）、或用 GQA/MLA 且重算可拼入 Chunked Prefill Batch 时，Recomputation 更简单、延迟可接受且零主机 Pinned Memory 复杂性。
- **为什么按 LIFO 踢最新请求而非 FIFO？** 最早进入的请求已经生成了大量 Token、离 `<eos>` 最近，**优先保它立刻跑完**就能永久释放它的全部物理块，迅速解套整机显存危机；如果按 FIFO 踢掉快跑完的老请求，会导致所有请求都卡在半路反复互踢（活锁/Livelock）且极大恶化尾延迟。

</details>

3. **为什么 vLLM V1 和 SGLang 都费尽心思把 Tokenizer/Detokenizer 拆进独立进程，并实现 CPU-GPU Overlap Scheduling？请结合耗时量级说明。**

<details><summary>参考思路与定量要点</summary>

在高速 GPU（如 H100 / 4090）跑中小模型（1.5B–8B）或 FP8 量化模型时，**单步 GPU Decode 耗时往往只有 3–8 ms**。如果 Python 主进程在同一个循环里串行执行 HTTP 解析、Rust/Python Tokenizer、复杂调度逻辑与等待 `cudaStreamSynchronize` 拿回 Token ID，CPU 侧开销轻松达到 **2–4 ms**——意味着哪怕 GPU 算子优化到极致，整机吞吐依然白白损失 **30%–50%**！

通过进程隔离消除 GIL 抢占，再靠 **Overlap Scheduling**（GPU 跑 step $t$ 时，CPU 异步调度并预构建 step $t+1$ 的元数据与 Kernel 入队，仅滞后 1 步校验 `<eos>`），可以把 CPU 侧 2–4 ms 开销完全藏在 GPU 计算时间后面，实现 GPU 利用率趋近 100%。

</details>

4. **Chunked Prefill 把 `max_num_batched_tokens` 设得太小（如 128）和设得太大（如 16384）分别会对 TTFT 和 TPOT 产生什么影响？**

<details><summary>参考思路与定量要点</summary>

- **设得太小（如 128）**：虽然每步时间极短、Decode 的 TPOT/ITL 极其丝滑，但 128 个 Token 的 GEMM 甚至没跨过硬件 Roofline 拐点 $\text{AI}^*$（A100 约 153，H100 约 295），导致 Prefill 退化成 Memory-bound、算力利用率暴跌，长 Prompt 的 **TTFT 大幅恶化**；
- **设得太大（如 16384）**：单步 Prefill Chunk 耗时可能高达 300–500 ms，虽然吃满了 Tensor Core 算力（TTFT 极佳），但同一批次中正在 Decode 的请求必须干等这 500 ms 才能吐出下一个字，**P99 TPOT/ITL 瞬间违约**。
- **工程调优甜蜜点**：通常设为 **512–2048**（略大于 $\text{AI}^*$ 以确保进入 Compute-bound 屋顶，同时把单步耗时压在 20–50 ms 的人类 TPOT SLO 线以内）。

</details>
