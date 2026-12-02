---
id: vllm-sglang-lab
title: 单卡推理引擎部署压测
titleEn: Mini Engine & Serving Lab
stage: 调度引擎层
stageEn: Scheduling & Engines
stageOrder: 3
order: 2
prereqs: [continuous-batching, triton-kernels]
crossPrereqs: [network-sse-rpc, pytorch-profiler]
status: todo
deliverable: 在单卡部署 vLLM/SGLang 跑通多并发压测，绘制并发-TTFT-TPOT-吞吐曲线并分析 CUDA Graph 收益
---

# 单卡推理引擎部署压测

> **定位**：阶段 3 的终极收官——把前六章学到的 GPU 硬件上限、Roofline 拐点、KV Cache 账本、PagedAttention 与 Continuous Batching 全部映射回真实生产引擎（**vLLM** / **SGLang**），在你的单张 NVIDIA GPU 上亲手跑出压测曲线，摸清 **CUDA Graph** 与 **SLO Goodput 拐点**的真实手感。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：把模型真正跑上线时，光看“每秒最多能吐多少字”会骗死人——你必须同时盯住首字快不快（TTFT）、吐字卡不卡（TPOT），并用 **CUDA Graph** 把 CPU 一条条发号施令的空隙彻底压平。
- **生活类比**：
  - **CUDA Graph**：像餐厅大厨炒一道 250 个小动作的菜。Eager 模式是老板站在旁边每做完 1 个动作才喊一声“倒油！”“放盐！”（光喊口令就耽误一半时间）；CUDA Graph 则是提前把 250 个动作录成一张完整食谱贴在灶台前，老板只喊 **1 声“按 3 号套餐开炒！”**，大厨一气呵成零停顿！
  - **Goodput（有效吞吐）**：餐厅把 100 桌客人全放进大厅硬接单，虽然总上菜量看似最高，但每桌都要等 1 小时（全员差评退单）——真正赚钱的是“在客人耐心红线内准时上菜的有效单量”。
- **16 行零依赖可跑玩具**（一眼看穿低并发 CUDA Graph 提速 vs 过载 Goodput 归零）：

```python
# 1. CUDA Graph 摊销模型：单步 250 个小算子，每次 CPU 派发 20us (= 5.0ms 喊口令开销)
cpu_dispatch_ms = 250 * 0.020
for label, gpu_ms in [("低并发 B=1 ", 5.0), ("高并发 B=64", 60.0)]:
    eager_ms = gpu_ms + cpu_dispatch_ms * (0.8 if gpu_ms <= 10 else 0.05)
    graph_ms = gpu_ms + 0.015  # 1 次 cudaGraphLaunch
    print(f"{label} | Eager={eager_ms:5.2f}ms vs Graph={graph_ms:5.2f}ms -> 提速 {eager_ms/graph_ms:.2f}x")

# 2. Goodput vs 裸吞吐：SLO 要求 TTFT<=1000ms 且 TPOT<=50ms
reqs = [(180, 22), (240, 25), (1450, 35), (2100, 48)]  # (ttft_ms, tpot_ms)
good = sum(1 for ttft, tpot in reqs if ttft <= 1000 and tpot <= 50)
print(f"4 条请求总完成=100%，但满足双 SLO 的 Goodput 达标率仅 {100*good/len(reqs):.0f}%!")
```

- **进入本节前记住这 3 个词**：
  1. **CUDA Graph**：把几百个小算子预录成静态图，CPU 一键回放消除微秒级发射空泡；
  2. **Goodput（有效吞吐）**：同时守住 TTFT 与 TPOT 服务红线（SLO）的真实有效产能；
  3. **排队论膝点（Knee）**：并发接近饱和前延迟平缓，跨过临界点后等待时间指数爆炸。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

许多团队把模型权重塞进 HuggingFace `model.generate()` 搭个 FastAPI 就直接上线，结果一到真实多用户并发就全面雪崩：
- **低并发时慢得离谱（CPU Launch-bound）**：单步 32 层 Transformer Decode 需要依次发射 **200–300 个细碎 CUDA Kernel**（RMSNorm、QKV、RoPE、Attention、O、Residual、MLP、Sampler）。在 Python Eager 模式下，每次 Kernel 派发开销约 **15–25 µs**，累计高达 **4–6 ms**；而在 RTX 4090 上，3B BF16 模型（6 GB 权重）单步 HBM 读取物理耗时仅需 **~6.5 ms**！CPU 派发直接吃掉近一半耗时！
- **高并发时延迟雪崩（排队论膝点 + 抢占风暴）**：盲目堆大并发而不做科学压测，系统会跨越队列饱和点，TTFT 瞬间从 100 ms 指数飙升到 15 秒，陷入“总吞吐看似挺高，但 90% 用户早已超时断开（**Goodput 归零**）”的假象。

```mermaid
flowchart LR
    subgraph Eager["PyTorch Eager Decode (~250 Launches/Step)"]
        E1["CPU Launch K1 (20us)"] --> G1["GPU K1 (15us)"]
        G1 --> E2["CPU Bubble + Launch K2"]
        E2 --> G2["GPU K2 (15us)"]
        G2 --> E3["... x250 Kernels -> Huge CPU Bubbles"]
    end
    subgraph Graph["CUDA Graph Replay (1 Launch/Step)"]
        C1["Single cudaGraphLaunch (~15us)"] --> CG["GPU Executes Full DAG Back-to-Back (Zero Bubbles)"]
    end
```

## 2. 核心原理深挖

### 2.1 vLLM（V1）与 SGLang 核心架构横向对比

两者是目前开源界最主流的两大生产级 LLM 推理引擎，在核心设计上殊途同归又各有侧重：

| 架构维度 | vLLM (V1 架构) | SGLang (SRT 运行时) |
| :--- | :--- | :--- |
| **KV Cache 前缀复用** | **Automatic Prefix Caching (APC)**：固定块链式哈希 + LRU | **RadixAttention**：动态基数树（Radix Tree），天然支持任意粒度多轮/Tree-of-Thought 复用 |
| **调度器与重叠机制** | 独立 `EngineCore` 进程 + 统一 Chunked Prefill + 持久 Batch 增量更新 | `TokenizerManager` 解耦 + **Zero-Overhead Scheduler**（1 步前瞻重叠调度） |
| **结构化输出（JSON/Regex）** | 集成 `xgrammar` / `outlines` / `guidance` 掩码解码 | **Compressed FSM（压缩有限状态机）**，支持确定性 Token 跳跃（Jump-Forward Decoding） |
| **CUDA Graph 捕获** | **Piecewise CUDA Graph**（允许把变长 Attention 挖出图外，其余线性/Norm 全部录图） | 固定 Batch 桶 CUDA Graph + 与 FlashInfer 深度协同的 Decode Graph 捕获 |
| **生态与典型强项** | 模型覆盖最广、社区与云原生生态（Kubernetes/KServe）最成熟 | Agent 多轮共享前缀、DeepSeek MLA/DP Attention 与结构化输出吞吐极强 |

### 2.2 CUDA Graph 原理、收益边界与静态 Shape 桶限制

**CUDA Graph** 允许引擎在启动预热期执行一次虚拟 Forward，把期间发射的所有 200+ 个 CUDA Kernel 节点及其依赖边一次性**录制成一张常驻 GPU 驱动的静态有向无环图（DAG）**。在线上 Decode 时，CPU 只需调用 **1 次** `cudaGraphLaunch`（耗时仅 ~15 µs），GPU 硬件命令处理器自动背靠背连续执行全部算子，彻底消灭算子间的微秒级空泡！

**工程限制与“分桶填充（Bucket Padding）”技巧**：
- CUDA Graph 录制后，所有张量的**显存虚拟地址与 Shape 必须严格不变**，且图内不允许任何 CPU-GPU 同步（如 `if tensor.item() > 0:`）。
- 但线上每步 Decode 的动态 Batch Size $B$ 随时在变（如 3、7、13、29）。引擎的做法是：**启动时提前为一组离散 Batch 桶分别录制 CUDA Graph**（例如 `B in [1, 2, 4, 8, 16, 24, 32, 48, 64, ..., 512]`）；实际运行遇到 $B=13$ 时，只需将输入原地拷贝进 `B=16` 的静态缓冲张量（尾部 3 行填 Dummy Padding），直接回放 `B=16` 的图即可！
- **收益边界公式**：设单步纯 GPU 物理耗时为 $T_{\text{gpu}}$、Eager CPU 派发总开销为 $T_{\text{cpu}} \approx 4\text{–}6\;\text{ms}$，则 CUDA Graph 理论加速比为：

  $$
  \text{Speedup}_{\text{CG}} = \frac{\max(T_{\text{gpu}},\; T_{\text{cpu}}) + T_{\text{bubble}}}{T_{\text{gpu}}} \approx 1 + \frac{T_{\text{cpu}}}{T_{\text{gpu}}}
  $$

  当模型小、并发低（$T_{\text{gpu}} \approx 5\;\text{ms}$）时，加速比高达 **1.5×–2.2×**；当并发很高或处于长 Prefill（$T_{\text{gpu}} \approx 80\;\text{ms} \gg T_{\text{cpu}}$）时，CPU 发射早已被异步隐藏，CUDA Graph 收益自然收敛至 < 5%。

### 2.3 生产级关键参数解码（为什么一启动就占 90% 显存？）

启动 vLLM / SGLang 时，最容易困惑新人的现象是：**还没发任何请求，`nvidia-smi` 就显示显存直接飙到 90%！** 这并不是内存泄漏，而是 PagedAttention 启动初始化的精确三步曲：
1. 加载模型权重 $M_{\text{weights}}$；
2. 用 `max_num_batched_tokens` 跑一次 Dummy Forward 探针，精确量出最大激活显存峰值 $M_{\text{act\_peak}}$；
3. 计算剩余可用预算 $M_{\text{kv\_budget}} = \text{gpu\_memory\_utilization} \times M_{\text{total}} - M_{\text{weights}} - M_{\text{act\_peak}} - M_{\text{graph}}$，**一次性向 PyTorch 申请整块连续大显存切分成 $N$ 个物理 KV Block**，运行期彻底告别 `cudaMalloc` 抖动！

核心调优参数速查：
- `gpu_memory_utilization`（默认 `0.90`）：越大 KV 池越宽、并发越高；但若同卡还跑 Embedding/视觉模型或遇到 CUDA Graph 峰值 OOM，需下调至 `0.80–0.85`。
- `max_model_len`：限制单请求最大上下文（适当截断如 8192/16384 可显著减小激活与 BlockTable 预留）。
- `max_num_seqs` 与 `max_num_batched_tokens`：分别控制并发请求上限与每步总 Token 预算（见第 6 章 Chunked Prefill 权衡）。
- `enable_prefix_caching`：多轮对话与 Agent 场景强烈开启（SGLang 默认开启 RadixCache）。
- `enforce_eager`：关闭 CUDA Graph（仅在启动调试、Nsight 单算子定位或极度省显存时开启，生产切勿开启）。

### 2.4 排队论膝点与 SLO Goodput 拐点分析

由排队论（M/G/1 近似），当外部请求到达率 $\lambda$（QPS）逼近单卡最大服务率 $\mu$（系统利用率 $\rho = \lambda/\mu \to 1$）时，请求在 `Waiting` 队列中的等待时间呈双曲线爆炸：

$$
W_q \propto \frac{\rho}{1 - \rho} \cdot \mathbb{E}[T_{\text{service}}]
$$

因此压测曲线必然呈现经典的 **“平缓区 → 膝点（Knee） → 悬崖区”** 三段式形态：在膝点之前，增大并发使总吞吐近线性上升，TTFT 和 TPOT 仍稳在 SLO 线内；跨过膝点后，KV Block 耗尽叠加队列积压，TTFT 呈指数起飞。定义生产黄金优化目标 **Goodput**：

$$
\text{Goodput}(\lambda) = \lambda \cdot P\!\big(\text{TTFT} \le \text{SLO}_{\text{TTFT}}\;\land\;\text{TPOT} \le \text{SLO}_{\text{TPOT}}\big)
$$

真正的单卡容量评估不是盲目把并发打到 256 看最高 tokens/s，而是找出 **Goodput 达到峰值时的临界 QPS / 并发数**。

## 3. 工程实战与最小可运行代码

下面的 `bench_openai_serving.py` 是同时兼容 **vLLM** 与 **SGLang** OpenAI 接口的异步流式压测工具（依赖 `pip install openai numpy`），自动完成 Warmup、并发扫频 `[1, 4, 8, 16, 32]`，精确计算每档并发下的 **P50/P95 TTFT、P50/P95 TPOT、总吞吐与 SLO Goodput 达标率**。

```python
import argparse
import asyncio
import time
from typing import List, Tuple
import numpy as np
from openai import AsyncOpenAI

PROMPTS = [
    "Explain how GPU Shared Memory bank conflicts happen and how padding fixes them in 200 words.",
    "Derive the exact KV Cache memory formula for GQA and compare Llama-3-8B with DeepSeek MLA.",
    "Compare Static Batching and Continuous Batching with Chunked Prefill in LLM inference engines.",
    "Explain why CUDA Graph speeds up low-batch LLM decoding and what bucket padding means.",
]

async def send_one(client: AsyncOpenAI, model: str, prompt: str, max_tokens: int) -> Tuple[float, float, int]:
    t0 = time.perf_counter()
    first_tok_t = None
    out_chunks = 0
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            out_chunks += 1
    t_end = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
    tpot = ((t_end - first_tok_t) / max(1, out_chunks - 1)) if first_tok_t and out_chunks > 1 else 0.0
    return ttft, tpot, out_chunks

async def bench_concurrency(base_url: str, model: str, concurrency: int,
                            num_reqs: int, max_tokens: int,
                            slo_ttft: float = 1.0, slo_tpot: float = 0.05):
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(concurrency)

    async def worker(idx: int):
        async with sem:
            return await send_one(client, model, PROMPTS[idx % len(PROMPTS)], max_tokens)

    t_start = time.perf_counter()
    results = await asyncio.gather(*(worker(i) for i in range(num_reqs)))
    wall_s = time.perf_counter() - t_start

    ttfts = np.array([r[0] for r in results]) * 1000.0   # ms
    tpots = np.array([r[1] for r in results]) * 1000.0   # ms
    total_toks = sum(r[2] for r in results)
    throughput = total_toks / wall_s
    good = sum(1 for r in results if r[0] <= slo_ttft and r[1] <= slo_tpot)
    goodput_pct = 100.0 * good / num_reqs
    print(f"C={concurrency:2d} | Thr={throughput:7.1f} tok/s | "
          f"TTFT P50/P95={np.percentile(ttfts,50):6.1f}/{np.percentile(ttfts,95):6.1f} ms | "
          f"TPOT P50/P95={np.percentile(tpots,50):5.1f}/{np.percentile(tpots,95):5.1f} ms | "
          f"Goodput={goodput_pct:5.1f}%")
    await client.close()

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    args = p.parse_args()

    # Warmup（触发 JIT 编译与 CUDA Graph 首次热路径，不计入正式统计）
    print(f"Warmup -> {args.base_url} ({args.model}) ...")
    c = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    await send_one(c, args.model, PROMPTS[0], 32)
    await c.close()

    print("开始多并发扫频压测（SLO: TTFT <= 1000ms, TPOT <= 50ms）:")
    for conc in args.concurrencies:
        await bench_concurrency(args.base_url, args.model, conc, max(conc * 2, 16), args.max_tokens)

if __name__ == "__main__":
    asyncio.run(main())
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `0xA1M/tiny-inference`、`MIT 6.5940`、`HuaizhengZhang/AI-Infra-from-Zero-to-Hero`、`ai-infra-curriculum/ai-infra-engineer-learning` 与 `lishichengyan/awesome-ai-infra` 的部署经验收束到同一套工程坐标系，可以把单卡推理引擎调优归结为<strong>一条帕累托前沿曲线（Pareto Frontier）</strong>与**一张跨引擎旋钮映射表**：

1. **部署吞吐–交互性帕累托前沿与单位成本账本（`MIT 6.5940` × `ai-infra-curriculum` × `AI-Infra-from-Zero-to-Hero`）**：
   - 行业评估推理部署不再孤立汇报“最高吞吐”或“最低单流延迟”，而是画 **`Interactivity`（单用户阅读速率 $= 1000 / \text{TPOT}_{\text{ms}}$，单位 tok/s/user）vs `Throughput per GPU`（整卡输出吞吐，单位 tok/s/GPU）** 的帕累托前沿：
     - **沿曲线右移（增并发 / 大 Batch）**：总吞吐逼近 Roofline 屋顶，但单用户 `Interactivity` 因 HBM 读取权重+KV 变重而下降；
     - **整条曲线向外上方扩张（真技术红利）**：开启 CUDA Graph、切换 FlashInfer 后端、启用 RadixAttention/APC 共享前缀、或应用 AWQ/FP8 量化与投机解码，能在**不牺牲单用户交互速度的前提下同步抬高整卡吞吐**！
   - **把压测 Goodput 直接换算为业务百万 Token 成本**：

     $$
     \text{Cost}_{\text{1M output tokens}} = \frac{\text{GPU 单卡时租 (USD/h)}}{3600 \times \text{Goodput}_{\text{tok/s}} / 10^6}
     $$

     举例：单张租赁成本 `2.0 USD/h` 的 GPU 在严格满足 `TTFT <= 1s, TPOT <= 50ms` 下实测 Goodput 从 400 tok/s 优化到 1,200 tok/s，百万输出 Token 物理推理成本直接从 **1.39 USD 骤降至 0.46 USD**——这正是大厂 AI Infra 团队用量化压测向业务证明工程价值的通用语言。

2. **科学压测四步方法论（`0xA1M/tiny-inference` × `lishichengyan/awesome-ai-infra`）**：
   - **先算容量再开跑**：读模型 `config.json` 算清物理 KV 块数与最大 8K/32K 并发，确保不把 OOM 抢占误当成正常吞吐瓶颈；
   - **区分固定并发（Closed-loop）与泊松到达（Open-loop）**：固定并发测试适合探测稳态吞吐极限，但会掩盖排队雪崩（Coordinated Omission 问题）；线上 SLA 承压必须用 **Poisson 到达率（`--request-rate`）** 扫频找出 P95 TTFT 指数起飞的临界 QPS；
   - **拆分输入/输出长度敏感度**：分别固定 `(Prompt=256, Out=256)`、`(Prompt=4096, Out=128)`（重 Prefill）与 `(Prompt=512, Out=1024)`（重 Decode）三组画像，并用唯一前缀 ID 隔离 Prefix Cache 干扰（除非专门评测缓存命中收益）；
   - **单卡 Attention 后端选型指南（`flashinfer-ai/flashinfer` vs FlashAttention）**：
     - 优先选 **FlashInfer**（vLLM `VLLM_ATTENTION_BACKEND=FLASHINFER` / SGLang `--attention-backend flashinfer`）：RTX 4090/A100 等非 Hopper 架构（无 FA3）、存在高比例共享 System Prompt/文档（触发 Cascade Attention 省 $B\times$ 流量）、变长偏斜 Batch（`plan()` 负载均衡 KV-Split）或启用 FP8 KV Cache；
     - 优先选 **FlashAttention-3**（SGLang `--attention-backend fa3`）：H100/H800 上的超长无共享 Prefill（吃满 Hopper TMA + WGMMA 异步 FP8 流水线）。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

把 vLLM 与 SGLang 最关键的部署参数、CUDA Graph 实现与官方压测脚本并排拆解，做到调参知其所以然：

1. **vLLM vs SGLang 生产级核心部署旋钮一一对照表**：

| 调优目标 | `vllm-project/vllm` (V1 CLI / 源码位点) | `sgl-project/sglang` (SRT CLI / 源码位点) | 工程取舍与避坑指南 |
| :--- | :--- | :--- | :--- |
| **KV 显存池比例** | `--gpu-memory-utilization 0.90`（`v1/worker/gpu_worker.py`） | `--mem-fraction-static 0.88`（`srt/model_executor/model_runner.py`） | 同卡混跑或大 CUDA Graph 桶报 OOM 时降至 `0.80–0.85` |
| **Chunked Prefill 预算** | `--enable-chunked-prefill` + `--max-num-batched-tokens 2048`（V1 默认开启） | `--chunked-prefill-size 2048`（`srt/managers/scheduler.py`） | 低于硬件拐点 $\text{AI}^*$ 伤 TTFT，过高（如 16K）砸穿 TPOT P99；单卡甜点 **512–2048** |
| **前缀复用与缓存调度** | `--enable-prefix-caching`（固定块链式哈希 APC） | 默认开启 **RadixAttention** + `--schedule-policy lpm`（可用 `--disable-radix-cache` 消融） | Agent 多轮/分支树优先 SGLang LPM；无共享随机流量可关缓存省微弱哈希/树开销 |
| **CUDA Graph 控制** | `--enforce-eager`（关闭）；V1 默认 **Piecewise CUDA Graph**（`v1/worker/gpu_model_runner.py`） | `--disable-cuda-graph` / `--cuda-graph-max-bs 256`（`srt/model_executor/cuda_graph_runner.py`） | 录图桶上限越大占静态显存越多；小并发（$C \le 16$）关闭录图 TPOT 直接恶化 30%–55% |
| **Attention 后端** | `VLLM_ATTENTION_BACKEND=FLASHINFER` 或 `FLASH_ATTN` | `--attention-backend flashinfer` / `fa3` / `triton` | 单卡 4090/A100 跑共享前缀与 GQA 强烈建议实测对比 `flashinfer` 收益 |
| **官方压测入口** | `benchmarks/benchmark_serving.py` | `python/sglang/bench_serving.py` | 均支持 `--request-rate` 泊松到达、ShareGPT/Random 数据集与 TTFT/ITL/TPOT 分位数导出 |

2. **CUDA Graph 录图源码核心差异剖析**：
   - **`sglang` (`python/sglang/srt/model_executor/cuda_graph_runner.py`)**：典型的**全模型分桶静态录图**。启动时在预定义桶列表（如 `[1, 2, 4, 8, 12, 16, 24, 32, ..., max_bs]`）上依次做 Warmup $\to$ `torch.cuda.graph(g, pool=self.graph_memory_pool)` 录图，**所有桶共享同一份 `graph_memory_pool`** 避免激活显存成倍膨胀；同时与 FlashInfer 联动，在 Replay 前由 CPU 极速刷新 `forward_batch` 固定地址张量与 `plan()` 元数据缓冲，再一键 `replay()` 零气泡跑完 32 层。
   - **`vllm` V1 (`vllm/v1/worker/gpu_model_runner.py`)**：采用独创的 **Piecewise CUDA Graph（分段静态图）**——结合 `torch.compile` 将 Transformer 切分成“除 Attention 外的所有线性层/RMSNorm/MLP 子图”和“变长 Attention 算子”两部分；把占 Kernel 数量 90%+ 的线性与 Norm 子图全部录成 CUDA Graph，而把对变长 Chunked Prefill 极其敏感的 Attention 留在图外动态调度！这样**连混合了 Chunked Prefill 和 Decode 的 Batch 也能白嫖大部分 CUDA Graph 收益**，而不局限于纯 Decode 阶段。

### 4.3 核心论文精要与复现桥梁

**SGLang**（Lianmin Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, **NeurIPS 2024**）

- **解决的核心痛点**：传统推理引擎将每次 LLM 调用视为彼此孤立的独立文本请求；但真实 Agent 工作流、多轮对话、Tree-of-Thought 与 JSON 结构化抽取本质上是**多步互联的语言模型程序（LM Programs）**，存在两大浪费：(1) 跨调用的庞大共享前缀反复重算；(2) 结构化 JSON/Regex 生成中，大量固定键名和语法标点（如 `{"status": "ok", "items": [`）居然逐 Token 浪费完整的 GPU Forward。
- **三大核心机制**：
  1. **RadixAttention（基数树自动前缀复用）**：将离散 KV 显存槽位组织为带引用计数的 **Radix Tree（压缩前缀树）**，请求结束后不立刻销毁 KV，而是挂入 LRU 驱逐队列；后续任何共享任意长度前缀的调用（多轮对话、Few-shot、Agent 分支探索）自动沿树零重算命中，把缓存管理从“用户手工声明”升级为“运行时完全透明自动复用”；
  2. **Cache-Aware Scheduling（最长前缀匹配调度 LPM）**：证明在多前缀并发工作负载下，朴素 FCFS 会让不同前缀轮番互相踢出缓存（缓存命中率趋近 0%）；按 Radix Tree 已命中长度降序调度（LPM）可在理论上界内最大化前缀复用，同时辅以饥饿老化机制避免冷请求饿死；
  3. **Compressed FSM Jump-Forward Decoding（压缩有限状态机跳跃解码）**：将 JSON Schema / 正则表达式编译为确定性有限状态机（FSM），并把单出度线性链（无分支的固定语法字符串）压缩为单条跳转边；解码一旦进入确定性边，**完全跳过自回归逐字 Forward，直接把整段固定字符串一次性拼入上下文并用一次并行 Prefill 校验推进状态**，在复杂 JSON 提取任务上直接将 Decode 步数压缩 **2×–3×**！
- **单卡本地复现桥梁**：
  - 在你的单张 GPU 上分别启动 `vllm serve`（开启 `--enable-prefix-caching`）与 `python -m sglang.launch_server`（默认 RadixAttention + `--schedule-policy lpm`），运行两项对照压测：
    1. **多轮共享前缀压测**：构造 8 组不同 4K System Prompt，每组发起 5 轮随机交错请求，对比开启/关闭缓存与 FCFS vs LPM 调度下的 **P50/P95 TTFT 与缓存命中率**；
    2. **结构化 JSON 解码压测**：用 `response_format={"type": "json_schema", ...}` 强制输出嵌套工具调用 JSON，对比自由生成 vs 约束解码（XGrammar / SGLang Compressed FSM）的端到端吞吐与合规率。

**跨阶段衔接**：本节点把 [continuous-batching](/notes/03-ai-infra-basics/continuous-batching/) 的调度机制与前六章所有底座知识合成了一套真枪实弹的单卡引擎压测框架；向前迈入阶段 4 [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/) 将把单卡引擎扩展到多卡 TP 与 Prefill–Decode 物理分离集群；而面向多轮 Agent 长尾工具停顿的 KV TTL 保活（Continuum）、跨机分层卸载（Mooncake/LMCache）与非前缀检索融合（CacheBlend），则将在阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 与你的 Agent Harness 彻底合流！

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 实战实验库 | `0xA1M/tiny-inference` | 单卡 KV 容量测算、固定并发 vs 泊松扫频与分位数压测实验方法论 | [0xA1M/tiny-inference](https://github.com/0xA1M/tiny-inference) |
| 生产源码 | `vllm-project/vllm` | V1 核心 CLI 旋钮、`Piecewise CUDA Graph`（`gpu_model_runner.py`）与 `benchmark_serving.py` | [vllm-project/vllm](https://github.com/vllm-project/vllm) |
| 生产源码 | `sgl-project/sglang` | SRT 部署旋钮、`cuda_graph_runner.py` 共享池分桶录图与 `bench_serving.py` | [sgl-project/sglang](https://github.com/sgl-project/sglang) |
| 内核引擎 | `flashinfer-ai/flashinfer` | 单卡 FlashInfer vs FA2/FA3 Attention 后端选型边界与 Cascade 共享前缀收益 | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) |
| 公开课与指南 | MIT 6.5940 & 开源路线图合集 | 吞吐–交互性帕累托前沿、百万 Token 推理成本账本与线上压测排障清单 | [AI-Infra-from-Zero-to-Hero](https://github.com/HuaizhengZhang/AI-Infra-from-Zero-to-Hero) · [ai-infra-engineer-learning](https://github.com/ai-infra-curriculum/ai-infra-engineer-learning) · [awesome-ai-infra](https://github.com/lishichengyan/awesome-ai-infra) · [MIT 6.5940](https://efficientml.ai) |
| 经典论文 | Zheng et al. (NeurIPS 2024) | **SGLang**：RadixAttention 基数树、LPM 缓存感知调度与压缩 FSM 跳跃解码 | `papers/README.md` (`vllm-sglang-lab`) |

## 5. 知识掌握清单
- [ ] 讲清楚 vLLM（BlockTable APC + V1 统一调度）与 SGLang（RadixAttention + Zero-Overhead Overlap）的核心差异
- [ ] 能定量解释低并发 Decode 为何会严重 CPU Launch-bound，以及 CUDA Graph 的加速公式与收益边界
- [ ] 理解 CUDA Graph 的静态地址/Shape 约束，以及推理引擎采用“离散 Batch 桶 + Padding 回放”的工程机制
- [ ] 清晰解释 `gpu_memory_utilization`、`max_model_len`、`max_num_seqs`、`max_num_batched_tokens`、`enforce_eager` 的作用
- [ ] 理解启动 vLLM/SGLang 尚未收到请求就占满 90% 显存的底层原因（Dummy 激活探测 + 静态预分配 KV Pool）
- [ ] 掌握规范的 Serving 压测方法（Warmup、固定输入输出分布、P50/P95/P99 TTFT 与 TPOT、SLO Goodput 拐点识别）
- [ ] 能用排队论 $W_q \propto \frac{\rho}{1-\rho}$ 与 KV 抢占机制解释高并发下 TTFT 突然指数飙升的现象

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现压测遥测分位数/Goodput 分析器与 CUDA Graph 摊销模型，再运行 `python scripts/run-labs.py --node vllm-sglang-lab`（`--mode bugs` 复现过载零 Goodput 与 `--enforce-eager` 陷阱）。

### Lab 1：单卡对比 Eager 模式 vs CUDA Graph 真实收益
1. 选一个匹配你显存的模型（24G 卡推荐 `Qwen/Qwen2.5-3B-Instruct` 或 `Qwen/Qwen2.5-7B-Instruct` AWQ/BF16；8–12G 卡推荐 `Qwen/Qwen2.5-1.5B-Instruct`）。
2. 分别用两种模式启动 vLLM（或 SGLang 同理）：
   - **默认开启 CUDA Graph**：`vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --gpu-memory-utilization 0.85`
   - **强制关闭 CUDA Graph**：`vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --gpu-memory-utilization 0.85 --enforce-eager`
3. 分别运行 `./labs/bench_openai_serving.py --concurrencies 1 4 8 16 32` 并对比记录两组的 **TPOT P50/P95** 与 **Throughput**。
4. **预期测量范围**：
   - 在 `C=1` 与 `C=4` 时，开启 CUDA Graph 后 1.5B/3B 模型的 TPOT 通常直接降低 **25%–55%**（例如从 14 ms 降至 7.5 ms，单流速度直接从 ~70 tok/s 飙到 ~130 tok/s）；
   - 到 `C=32` 高并发时，两者吞吐差距迅速收窄至 **5%–15%**。
5. **常见坑点**：测试前缀缓存与真实吞吐时，如果 32 个并发请求发送**完全相同的 Prompt**，引擎会自动命中 Prefix Cache 跳过 Prefill 导致 TTFT 虚低；要测真实 Prefill 压力需给每条 Prompt 加上随机唯一前缀 ID（如 `f"[req-{idx}] "`）！

### Lab 2：绘制单卡并发-延迟-吞吐三维曲线并接入本地 Agent Harness
1. 使用你的压测数据（追加 `C=64` 直到触及明显延迟拐点）用 `matplotlib` 绘制双轴图：横轴为并发数 $C$，左轴为总吞吐（tokens/s），右轴为 P95 TTFT（ms）与 P95 TPOT（ms），在图上画一条虚线标出满足 `TTFT <= 1000 ms, TPOT <= 50 ms` 的**最大 Goodput 并发拐点**。
2. 对比单卡 **vLLM** 与 **SGLang**（`python -m sglang.launch_server --model-path Qwen/Qwen2.5-3B-Instruct --port 8000`）在同一压测脚本下的表现，并把这套本地 OpenAI 兼容服务端地址直接接入你前面阶段写的 Agent Harness，观察端到端多轮对话因 **Prefix Caching / RadixAttention** 带来的 TTFT 暴降！

## 7. 过关自检题（含折叠参考要点）

1. **为什么在低并发（$B=1\text{–}4$）时开启 CUDA Graph 对 Decode TPOT 提速极其显著，但在高并发大 Batch 或长 Prefill 阶段收益明显变小？**

<details><summary>参考思路与定量要点</summary>

CUDA Graph 消除的是 **CPU 侧逐个派发 ~250 个 CUDA Kernel 的固定发射开销 $T_{\text{cpu}}$（约 4–6 ms）**，并不减少 GPU 内部的 HBM 读取字节或 FLOPs 计算量：
- **低并发/小模型 Decode**：单步真实 GPU 执行时间 $T_{\text{gpu}}$ 本身只有 4–10 ms，与 $T_{\text{cpu}}$ 同量级，CPU Launch 气泡占比高达 35%–60%，录图消除气泡后立竿见影提速 1.4×–2×；
- **高并发 Decode 或长 Prefill**：单步 $T_{\text{gpu}}$ 涨至 30–200 ms，远大于 5 ms 的 CPU 派发总和；在异步 CUDA Stream 流水线下，CPU 早在 GPU 算完前几个大算子时就把后面几百个小算子全部提前入队完毕（完全被隐藏），因此 CUDA Graph 的边际收益骤降至 < 5%。

</details>

2. **随着压测并发数不断升高，为什么 TTFT 会先保持平缓，跨过某个临界点后突然呈指数级飙升？如何根据线上 SLO 反推单卡最大承载 QPS？**

<details><summary>参考思路与定量要点</summary>

这由**排队论奇点**与**显存抢占正反馈**双重叠加导致：
1. **队列拥塞效应**：当请求到达率 $\lambda$ 接近单卡服务上限 $\mu$（利用率 $\rho = \lambda/\mu \to 1$）时，根据排队论等待延迟 $W_q \propto \frac{\rho}{1-\rho}$ 呈双曲线飙升，新请求长时间卡在 `Waiting` 队列里进不了 Prefill，导致 TTFT 急剧暴涨；
2. **抢占雪崩**：一旦并发推高至物理 KV 块耗尽，引擎被迫反复踢出并重算（Recomputation）已生成了一半的请求，进一步吞噬宝贵的 Prefill 算力，使有效服务率 $\mu$ 不升反降！

**反推最大承载 QPS 方法**：用真实业务的 Prompt/Output 长度分布构造 **Poisson 泊松到达流**（而非死循环固定并发），从小到大扫 QPS（如 1, 2, 4, 6, 8 req/s），绘制 P95 TTFT 与 P95 TPOT 曲线，两条曲线首次触碰 SLO 红线（如 TTFT=1s, TPOT=50ms）的**较小 QPS 交点**，再留 15%–20% 峰值突发余量，即为线上单卡安全承载 QPS。

</details>

3. **以 `--gpu-memory-utilization 0.9` 启动 vLLM 时，为什么连一个请求都没发，`nvidia-smi` 就已经占满 90% 显存？这部分显存到底干嘛去了？**

<details><summary>参考思路与定量要点</summary>

这是引擎为了**彻底避免运行期 `cudaMalloc` 阻塞与外碎片**而主动做的**静态 KV Block 显存池预占**：
1. 加载完权重后，vLLM 先跑一次最坏情况的 Dummy Forward 测出激活显存峰值 + CUDA Graph 静态缓冲区占用；
2. 将 `0.90 × 总显存` 减掉上述占用后的全部剩余空间，**一次性预分配为几千个等大的物理 KV Cache Block**（即 PagedAttention 的物理页框池）；
3. 引擎日志中会明确打印类似 `# GPU blocks: 4820, Maximum concurrency for 8192 tokens: 9.4x` 的信息——`nvidia-smi` 看到的 90% 里绝大部分都是**空着待用的 KV 物理块池**，并非真的已经被请求填满！

</details>

4. **在多轮 Agent 工具调用场景（每轮对话把 8K System Prompt + 工具定义 + 历史对话完整重传，仅末尾新增 100 Token）中，对比 vLLM APC 与 SGLang RadixAttention，它们为什么能让多轮 TTFT 下降 5×–10×？如果客户端不小心在 System Prompt 开头放了一个动态时间戳 `Current time: 12:01:03`，会发生什么灾难？**

<details><summary>参考思路与定量要点</summary>

多轮 Agent 场景的 95%+ 输入 Token 与上一轮前缀逐字完全一致。开启 APC / RadixAttention 后，引擎通过链式块哈希或 Radix 前缀树直接命中这 8K 个只读历史 KV 物理块（**零重算跳过 Prefill**），只需对末尾新增的 100 个 Token 做极短的增量 Prefill，计算量从 $8100$ Token 暴跌至 $100$ Token，TTFT 直接骤降 5×–10×！

**时间戳放开头的灾难**：由于自回归 Attention 的因果依赖和链式哈希机制（第 4 章已推导），只要**第 1 个块里的任意 1 个 Token 改变**（如每秒跳动的 `Current time`），整条链后续所有 8K Token 的哈希值/前缀路径将 **100% 全部失效（Cache Hit Rate = 0%）**！工程最佳实践是：**把静态不变的 System Prompt、工具 Schema 和 Few-shot 永远放在最前面，把动态时间戳、用户当前提问永远追加到 Prompt 最末尾！**

</details>
