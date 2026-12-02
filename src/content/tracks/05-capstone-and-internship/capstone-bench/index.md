---
id: capstone-bench
title: 压测复盘与展示站蒸馏
titleEn: Benchmark & Site Distill
stage: 验收冲刺层
stageEn: Ship & Interview
stageOrder: 3
order: 1
prereqs: [capstone-build]
crossPrereqs: [nsys-ncu-cluster, eval-harness-ci]
status: todo
deliverable: 产出融合项目端到端压测报告、Bottleneck Trace 复盘，并蒸馏同步至 kanzaler123.github.io 展示站
---

# 压测复盘与展示站蒸馏

> **定位**：没有控制变量消融数据与 Profiling 证据链的工程项目只是“跑通的脚本”；而把本地厚重的实验日志**单向蒸馏**成几篇克制、硬核、带完整架构图与实测数据的文章发布到 `kanzaler123.github.io`，就是你实习投递时最直观的公开工程名片。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：宣称“我的优化提速了 2 倍”没有任何说服力，除非你能像做医学双盲对照实验一样——**每次只开一个优化开关（控制变量消融）、去掉刚开机预热噪声、用 P95/P99 和置信区间说话，并证明正确率没有偷偷暴跌**。
- **生活类比（百米跑步测速为什么不能只报“平均成绩”）**：
  - **别只看 Mean（平均值）**：100 趟快递里有 99 趟 10 分钟送到，但最慢 1 趟卡在路上 5 小时——平均耗时看起来只有 13 分钟，实际上最倒霉的那批用户已经炸锅了；所以系统压测永远看 **P50 / P95 / P99 分位数**！
  - **剔除 Warmup 预热**：短跑运动员第一脚起跑还在活动筋骨（GPU 首次编译 CUDA Graph / 磁盘冷缓存），把前 10% 预热样本混进成绩单会彻底扭曲 P99；
  - **质量护栏（别为了快而交白卷）**：如果为了把做题速度提快 2 倍而偷偷跳过一半检查导致正确率掉 15%，再高的提速比也必须被门禁一票否决（`BLOCK_QUALITY_REGRESSION`）。
- **极简可跑玩具（12 行纯 Python 看懂平均值如何掩盖 P99 长尾）**：

```python
# 98 个请求都是 20ms，但有 2 个长尾尖刺 2000ms
latencies = [20.0] * 98 + [1800.0, 2200.0]
latencies.sort()
mean_ms = sum(latencies) / len(latencies)
p50_ms = latencies[int(0.50 * (len(latencies) - 1))]
p95_ms = latencies[int(0.95 * (len(latencies) - 1))]
p99_ms = latencies[int(0.99 * (len(latencies) - 1))]
print(f"均值={mean_ms:.1f}ms (看起来还行?) | P50={p50_ms:.1f}ms | P95={p95_ms:.1f}ms | P99={p99_ms:.1f}ms (尾部已雪崩!)")
```

> 接下来进入 `§1` 与 `§2`，你将掌握可信压测报告四要素、三层 Bottleneck Trace 证据链与向 `kanzaler123.github.io` 单向蒸馏的完整工程契约。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

无数同学在简历上写“端到端延迟降低 65%，吞吐提升 3×”，但面试官只追问三句就会露馅：
1. **“你的 Baseline 具体配置是什么？是不是对比了一个故意调得很慢的基线？”**——缺乏软硬件清单、并发到达分布与单变量消融实验。
2. **“你怎么证明这 65% 是前缀缓存省下来的，而不是沙箱变快或者 Prompt 变短？”**——缺乏 GPU `nsys` / 引擎 `/metrics` / OTel Trace 瀑布图三层证据链。
3. **“简历上放了仓库链接，点进去全是零散草稿和 200 行无图 README”**——不懂把“学习过程（本地工作台）”和“对外作品集（展示站）”严格分层。

```mermaid
flowchart LR
    A["本地实验原始日志 (JSONL / nsys / OTel)"] --> B["科学消融对照 (B0 -> O1 -> O2 -> O3)"]
    B --> C["三层瓶颈证据链 (Kernel + Serving + Agent Waterfall)"]
    C --> D["单向蒸馏筛选 (去草稿 / 留公式、图表、Trade-off)"]
    D --> E["写入 kanzaler123.github.io/src/content/tracks/"]
    E --> F["CI 硬门禁 (build:dag + check + build)"]
    F --> G["首页代表作卡片 + 简历直链"]
```

## 2. 完整方法论：科学消融压测与展示站蒸馏

### 2.1 可信压测报告四要素与单变量消融纪律

一份经得起资深系统工程师挑刺的压测报告，必须完整披露以下四个模块：

1. **完全可复现的环境快照**：GPU 型号与显存（如 RTX 4090 24GB）、CPU/内存、OS 内核、NVIDIA Driver / CUDA / PyTorch / SGLang 或 vLLM 精确版本号、模型权重与量化精度（FP16/BF16/FP8）。
2. **明确的负载分布声明**：请求到达过程（固定并发闭合环 Closed-Loop vs 泊松到达 Open-Loop QPS）、输入/输出 Token 分布（均值/P95）、多轮轮次与工具等待分布，并**丢弃前 10% Warmup 请求**消除冷编译噪声。
3. **严格递进的消融矩阵（一次只开一个开关）**：

| 实验编号 | 增量开启的优化项 | 重点观察指标 | 必须同步披露的“代价指标” |
| :--- | :--- | :--- | :--- |
| **`B0` Baseline** | 无前缀缓存 + Prompt 重试 + 每次冷启容器 | 端到端 P50/P95、TTFT、失败率 | 基线参考 |
| **`O1` + 前缀稳定编译** | 固化静态前缀 + 引擎 Radix/APC | Warm Turn TTFT、`prefix_cache_hit_rate` | 首次 Prefill 耗时、KV 显存水位 |
| **`O2` + 受限解码** | 启用 XGrammar JSON Schema 掩码 | 首跳合规率、重试率下降 | 语法首次编译耗时、Decode ITL 增量 |
| **`O3` + 暖池沙箱** | 预热容器池 + 异步回收 | 沙箱获取/执行 P95、整条任务总耗时 | 宿主机常驻内存与容器池维护开销 |
| **`O4` + DRAM 卸载** | 显存超售下挂载 LMCache 卸载等待期 KV | 高并发 P95 TTFT 削峰幅度 | Host RAM 占用、PCIe 带宽开销 |

4. **统计显著性与质量护栏**：所有延迟报告必须含 **P50 / P95 / P99**（严禁只报平均值掩盖长尾），并给出重复运行（如 3 次独立 Seed）的方差或 95% 置信区间；同时附上 30 题 Eval 的 `pass@1` 与 `pass^3` 证明性能提升未以牺牲正确率为代价。

### 2.2 三层 Bottleneck Trace 证据链清单

每次宣称“定位并解决了某瓶颈”，都必须具备对应层级的硬证据截图或导出摘要：

- **L1 · GPU / Kernel 层（`nsys profile` & `torch.profiler`）**：
  - 核查 CUDA Stream 中是否存在大片空白 Gap（说明是 CPU Python 调度或同步 `item()` 阻塞而非 GPU 算力满载）；
  - 核查 H2D/D2H 拷贝是否与计算流重叠；核查 Attention、GEMM、Sampling Mask 各自的 Kernel 占比。
- **L2 · 推理引擎层（SGLang / vLLM `/metrics`）**：
  - 抓取压测区间内的 `cache_hit_rate`、`num_requests_waiting`、`gpu_cache_usage_perc`、Preemption/Swapped 次数；
  - 用数据证实“开启前缀稳定后缓存命中率从 11% 跳升至 89%”。
- **L3 · Agent 端到端层（OTel Trace Waterfall）**：
  - 把一条 10 轮任务的墙钟时间（如 24.6 s）100% 拆解进 5 个桶：`LLM Prefill` + `LLM Decode` + `Queue/Gateway` + `Sandbox Cold/Exec` + `Retry Waste`。对比优化前后瀑布图，一眼看清瓶颈是如何按 Amdahl 定律逐层迁移的。

### 2.3 从本地工作台向 `kanzaler123.github.io` 单向蒸馏指南

严格遵循本仓库 `templates/publish-to-site.md` 与展示站 `kanzaler123.github.io/GEMINI.md` 契约：

1. **单向精选，绝不搬运垃圾**：本地 `AI infra/` 保留全部踩坑笔记与原始日志；仅当节点完成 `deliverable` 并标记 `mastered` 后，才提炼最硬核的 **8~14 个核心节点**同步到 `kanzaler123.github.io/src/content/tracks/<track-id>/`。
2. **多 Tab 子笔记结构分工**（同目录下其他 `.md` 会自动渲染为展示站详情页顶部 Tab）：
   - `index.md`（主笔记）：精炼心智模型、架构对比表、核心结论——**必须删除本地导学、待办勾选清单与零碎报错**；
   - `math-*.md`（定量推导）：校验无误的显存/带宽/通信/KV 决策公式；
   - `arch-*.md`（源码拆解）：关键调用链、数据结构图与设计 Trade-off；
   - `lab-*.md`（实测复盘）：环境快照、消融对照表、Trace 瀑布图与反直觉发现。
3. **Frontmatter 与 DAG 硬门禁**：
   - `status` 只允许 `todo | learning | mastered`，**严禁手写 `locked` / `unlocked`**（由 `build:dag` 自动拓扑推导）；
   - 中文 `title` ≤ 12 汉字等效宽、`titleEn` ≤ 26 字符，避免卡片单行截断；同一 `stageOrder` 行内节点数 **≤ 4**，无环、无悬空依赖；
   - 严禁把大体积 `.nsys-rep`、模型权重或百万行 JSONL 塞进站点 Git 仓库。
4. **发布前 4 条必跑命令**（在 `kanzaler123.github.io/` 目录下）：
   ```bash
   npm run build:dag   # 校验无环/无悬空依赖并刷新 src/data/dag-tracks.json
   npm run check       # Astro + TypeScript 静态类型检查
   npm run build       # 生产构建零报错验证
   npm run dev         # 浏览器目视验收 DAG 走线与单栏排版无截断
   ```

## 3. 工程实战与最小可运行模板

下面是一份可直接运行的 **消融实验聚合与 Markdown 报告生成脚本**（自动计算 P50/P95/P99、Bootstrap 95% 置信区间、相对基线提速与阶段瀑布拆解，可直接粘贴进 `lab-ablation.md`）：

```python
"""消融压测统计分析与展示站 Markdown 报告生成器（可直接运行）。"""
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunRecord:
    exp_id: str
    ttft_ms: float
    decode_ms: float
    sandbox_ms: float
    retry_ms: float
    cache_hit_rate: float
    passed: bool

    @property
    def total_ms(self) -> float:
        return self.ttft_ms + self.decode_ms + self.sandbox_ms + self.retry_ms


def percentile(sorted_vals: list[float], p: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def bootstrap_ci95(vals: list[float], n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    medians = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(n_boot))
    return percentile(medians, 0.025), percentile(medians, 0.975)


def summarize_experiment(exp_id: str, records: list[RunRecord], warmup_ratio: float = 0.1) -> dict:
    # 自动剔除前 10% Warmup 样本
    trimmed = records[int(len(records) * warmup_ratio):]
    ttfts = sorted(r.ttft_ms for r in trimmed)
    totals = sorted(r.total_ms for r in trimmed)
    ci_lo, ci_hi = bootstrap_ci95(totals)
    n = len(trimmed)
    return {
        "exp_id": exp_id,
        "n": n,
        "ttft_p50": percentile(ttfts, 0.50),
        "ttft_p95": percentile(ttfts, 0.95),
        "total_p50": percentile(totals, 0.50),
        "total_p95": percentile(totals, 0.95),
        "total_ci95": (ci_lo, ci_hi),
        "cache_hit": sum(r.cache_hit_rate for r in trimmed) / n,
        "pass_rate": sum(1 for r in trimmed if r.passed) / n,
        "breakdown": {
            "prefill_ttft": sum(r.ttft_ms for r in trimmed) / n,
            "decode": sum(r.decode_ms for r in trimmed) / n,
            "sandbox": sum(r.sandbox_ms for r in trimmed) / n,
            "retry": sum(r.retry_ms for r in trimmed) / n,
        },
    }


def render_markdown_report(summaries: list[dict]) -> str:
    base = summaries[0]
    lines = [
        "| 实验阶段 | 有效样本 | P50 TTFT (ms) | P95 TTFT (ms) | P50 总耗时 (95% CI) | P95 总耗时 (ms) | Cache Hit | 通过率 | 相对 B0 提速 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        speedup = base["total_p50"] / s["total_p50"]
        lo, hi = s["total_ci95"]
        lines.append(
            f"| `{s['exp_id']}` | {s['n']} | {s['ttft_p50']:.1f} | {s['ttft_p95']:.1f} | "
            f"{s['total_p50']:.1f} [{lo:.0f}, {hi:.0f}] | {s['total_p95']:.1f} | "
            f"{s['cache_hit']*100:.1f}% | {s['pass_rate']*100:.1f}% | **{speedup:.2f}x** |"
        )
    lines.append("\n### 端到端阶段耗时拆解（均值 ms）")
    for s in summaries:
        b = s["breakdown"]
        tot = sum(b.values())
        parts = " | ".join(f"{k}={v:.0f}ms ({v/tot*100:.0f}%)" for k, v in b.items())
        lines.append(f"- `{s['exp_id']}` (合计 {tot:.0f}ms): {parts}")
    return "\n".join(lines)


def demo_generate() -> None:
    rng = random.Random(7)
    configs = [
        ("B0_baseline", 820, 650, 720, 480, 0.08, 0.84),
        ("O1_prefix_stable", 210, 640, 710, 450, 0.89, 0.85),
        ("O2_xgrammar", 215, 655, 705, 0, 0.89, 0.94),
        ("O3_warm_sandbox", 212, 650, 95, 0, 0.90, 0.95),
    ]
    summaries = []
    for name, ttft, dec, sbx, ret, hit, pr in configs:
        recs = [
            RunRecord(
                exp_id=name,
                ttft_ms=max(20.0, rng.gauss(ttft, ttft * 0.12)),
                decode_ms=max(50.0, rng.gauss(dec, dec * 0.08)),
                sandbox_ms=max(10.0, rng.gauss(sbx, sbx * 0.15)),
                retry_ms=max(0.0, rng.gauss(ret, ret * 0.3)) if ret > 0 else 0.0,
                cache_hit_rate=min(1.0, max(0.0, rng.gauss(hit, 0.03))),
                passed=(rng.random() < pr),
            )
            for _ in range(50)
        ]
        summaries.append(summarize_experiment(name, recs))
    print(render_markdown_report(summaries))


if __name__ == "__main__":
    demo_generate()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `0xA1M/tiny-inference` 的单机压测实验范式、`ai-infra-curriculum/ai-infra-engineer-learning` 的生产级 SLO/成本评估规范、`GPU MODE` 社区与 NVIDIA `nsys`/`ncu` 的微基准测量铁律，以及 `ChanChiChoi/llm-from-zero-to-interview` 的技术叙事与面试表达框架融合为一套**端到端证据工程标准**，核心要守住四大原则：

1. **三层解耦指标体系（Micro → Serving → Agent E2E）**：
   - **GPU/Kernel 微基准（`GPU MODE` 铁律）**：测算子或采样掩码绝不能用未同步的 `time.time()` 包裹异步 CUDA 启动——必须用 `torch.cuda.synchronize()` 或 CUDA Events（`start.record()` / `end.record()`），显式区分 L2 Cache 冷/热态与 Eager/CUDA Graph 模式，并附 `nsys` 时间线验证是否存在 CPU Python 发射空白（Launch Gaps）。
   - **推理服务层（`tiny-inference` × `ai-infra-engineer-learning`）**：永远联合披露 **TTFT（P50/P95/P99）**、**TPOT 与 ITL（P50/P95/P99）**、**Goodput（同时达标 TTFT & TPOT SLO 的有效 QPS）**、**GPU 显存/带宽利用率（MBU/MFU）** 与 **每百万 Token 成本（USD/1M tok）**——**只报平均延迟（Mean）在系统工程中被视为隐瞒长尾**。
   - **Agent 端到端层**：把多轮任务墙钟时间 100% 拆解为 `Prefill + Decode + Gateway/Queue + Sandbox + Retry Waste` 五桶瀑布，并强制挂接确定性回归集 `pass@1` 与 `pass^3` 证明速度提升未以静默掉点为代价。
2. **警惕五大经典压测失真陷阱**：

| 常见压测陷阱 | 典型错误表现 | 为什么会被资深工程师秒杀 | 标准修正规范 |
| :--- | :--- | :--- | :--- |
| **只报均值不报分位** | “TTFT 平均 180 ms” | 多轮长尾下 P99 可能高达 3,500 ms，线上 SLO 早已雪崩 | 必报 **P50 / P95 / P99** + 重复实验 **95% Bootstrap CI** |
| **协调遗漏（Coordinated Omission）** | 仅用固定并发 Closed-Loop 声称“无排队延迟” | 后端变慢自动拖慢客户端发压速率，掩盖真实线上洪峰排队 | 饱和吞吐测 Closed-Loop，**尾延迟与过载拐点必测 Open-Loop 泊松到达** |
| **未剔除 Warmup 噪声** | 前 3 条请求包含 CUDA Graph 捕获与首次编译 | 污染 Baseline 或造成方差巨大、结论不可复现 | 明确声明并丢弃前 **10% Warmup** 请求后再统计 |
| **TPOT 掩盖单步卡顿** | 只报整条请求平均 TPOT，忽略 ITL 分布 | 长 Prompt 抢占造成单步卡顿 800 ms，摊到 200 tokens 后 TPOT 仅增 4 ms | 流式压测**同时记录逐 Token 的 ITL P99** 捕捉 Chunked Prefill 毛刺 |
| **只改开关不报代价** | “开启 O1/O2/O3 延迟降 70%” | 隐瞒常驻内存、首编耗时或吞吐微损，缺乏工程诚实度 | 消融表每行必带**代价列**（Host RAM / 编译耗时 / Decode 损耗）与 **Eval 通过率列** |

3. **把实测数据转化为高信噪比技术叙事（`llm-from-zero-to-interview` 实战转化）**：对外 README、技术博客与简历项目描述严格按 **四幕式系统叙事** 组织——① **Baseline 病理画像**（精确硬件与负载下量化最痛瓶颈）；② **Profiler 归因证据**（用 `nsys` / `/metrics` / OTel 瀑布证明不是拍脑袋猜测）；③ **控制变量单步消融**（`B0 → O1 → O2 → O3` 逐项拆分贡献与代价）；④ **已知边界与 10× 演进路线**（主动交代单卡局限与扩到 64 卡时的演进设计）。

### 4.2 标杆源码深度拆解（压测脚手架与单向蒸馏契约）

#### 1) `vllm-project/vllm` 与 `sgl-project/sglang` 官方流式压测引擎

- **核心阅读路径**：`vllm/benchmarks/benchmark_serving.py` 与 `sglang/python/sglang/bench_serving.py`。
- **核心机制拆解**：
  - **Open-Loop 泊松发压器**：利用 `np.random.exponential(1.0 / request_rate)` 生成异步到达间隔，通过 `asyncio.create_task` 按设定 QPS 独立发射请求，真实复现线上队列堆积与临界雪崩拐点。
  - **SSE 流式精确打点**：在收到首个非空内容 Chunk 时记录 `ttft = t_first - t_send`，在后续每个 Chunk 到达时记录相邻间隔 `itl = t_cur - t_prev`，请求结束计算 `tpot = (t_end - t_first) / max(out_tokens - 1, 1)`，并按 `--goodput ttft:<ms> tpot:<ms>` 过滤计算严格 **Goodput**。
- **工程取舍**：直接复用成熟流式客户端打点口径，能确保你产出的报告与社区论文数字处于同一可比基准线上；若需评测多轮 Agent 负载，则在其外层封装会话状态机与可控 `tool_wait_s` 停顿。

#### 2) `0xA1M/tiny-inference` 与 `LMCache/LMCache` 多轮压测闭环

- **`0xA1M/tiny-inference`**：展示了单卡环境下如何把推理服务压测与 Prometheus `/metrics`（`prefix_cache_hit_rate`、`gpu_cache_usage_perc`、`num_requests_waiting`、`num_preemptions_total`）联动采集——当你看到 P99 延迟尖峰在时间轴上与 `num_preemptions_total` 跳升精确对齐，就拥有了最有力的系统归因证据。
- **`LMCache/LMCache`（`benchmarks/multi-round-qa/multi-round-qa.py`）**：原生面向多轮会话构建的并发基准测试器，支持显式配置并发用户数、单轮历史长度、生成长度以及 **`user_think_time`（直接对应多轮 Agent 的工具/沙箱等待窗口）**，是单卡对比纯 GPU Prefix Cache 与 Host DRAM 卸载曲线的现成标杆脚手架。

#### 3) 本仓库单向蒸馏契约（`templates/publish-to-site.md`）

- **本地实验室 vs 对外展示站的双仓分层架构**：本地 `AI infra/` 允许保留杂乱草稿、踩坑日志与大体积原始压测输出；对外站点 `kanzaler123.github.io/src/content/tracks/<track-id>/` 只接收已完成 `deliverable` 且具备个人实测数据的精选节点（每条 Track 8–14 卡）。
- **多 Tab 信息分层机制**：同一节点目录下，`index.md` 只留心智模型与核心结论（**必须剔除本地导学和待办勾选清单**），`math-*.md` 沉淀定量推导，`arch-*.md` 拆解源码调用链与 Trade-off，`lab-*.md` 呈现环境快照、消融对照表与 Trace 截图——让只有 3 分钟耐心的面试官直奔核心证据。
- **CI 拓扑门禁不变量**：Frontmatter 仅允许 `status: todo | learning | mastered`（严禁手写 `locked`/`unlocked`），同一 `stageOrder` ≤ 4 卡、零环、零悬空 `prereqs`，标题严控长度防单行截断，并由 `npm run build:dag && npm run check && npm run build` 强制拦截违规提交。

### 4.3 工程规范、经典基准与跨阶段衔接

打造一个可直接放在简历顶部、经得起开源同行与大厂面试官审视的工程作品集，必须逐项落实以下四条硬标准：

1. **一键可复现仓库基线**：项目根 `README.md` 顶部提供清晰的架构 Mermaid 图、核心消融总表、完整软硬件/驱动/引擎版本快照表，以及单条命令 `bash bench/run_ablation.sh` 复现全部消融实验；绝不向 Git 提交数百 MB 的 `.nsys-rep` 或模型权重（仅提交轻量化 JSONL 汇总与精简截图）。
2. **三层证据链互证**：报告中至少包含 1 组**反直觉瓶颈排查故事**（例如“开启异步日志反而因 JSON 序列化阻塞事件循环”或“头部时间戳导致缓存命中率从 89% 暴跌至 8%”），并用 `nsys` 时间线、引擎 `/metrics` 导出与 OTel 端到端瀑布图三方互证。
3. **质量-性能帕累托护栏**：把第 3 节脚本输出的统计消融表（P50/P95/P99 + 95% CI）与 30 题确定性 Eval 的 `pass@1` / `pass^3` 并排展示，用数据证明所有底层提速均为严格帕累托改进。
4. **单向蒸馏对外发声**：严格遵照 `templates/publish-to-site.md` 将融合项目蒸馏为多 Tab 专题同步至 `kanzaler123.github.io`，并在站点首页挂出代表作直链供简历一键跳转。

#### 跨阶段衔接地图

- **上游项目代码源头**：承接 [`capstone-build`](/notes/05-capstone-and-internship/capstone-build/) 产出的可运行融合项目与故障注入套件。
- **底层 Profiling 与评测工具箱**：调用 [`nsys-ncu-cluster`](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) 的 `nsys`/`ncu` 采集与读图技能获取 L1 硬件证据，调用 [`eval-harness-ci`](/notes/02-agent-infra-advanced/eval-harness-ci/) 的确定性回归评测体系获取 `pass^k` 质量护栏。
- **下游简历转化与模拟答辩**：将本节点产出的消融总表、反直觉排错案例与展示站链接直接转化为 [`coding-resume-mock`](/notes/05-capstone-and-internship/coding-resume-mock/) 中的简历量化条目与 5 层项目深挖防线。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 实战压测实验库 | **tiny-inference** | 单卡推理基准测试脚手架、Prometheus `/metrics` 与延迟尖峰关联归因 | [`0xA1M/tiny-inference`](https://github.com/0xA1M/tiny-inference) |
| 生产工程课程 | **ai-infra-engineer-learning** | 生产级 SLO（TTFT/TPOT/Goodput）、利用率监控与单位 Token 经济性核算 | [`ai-infra-curriculum/ai-infra-engineer-learning`](https://github.com/ai-infra-curriculum/ai-infra-engineer-learning) |
| 公开课与测量铁律 | **GPU MODE** & NVIDIA `nsys`/`ncu` | CUDA 同步计时、L2 冷热控制、消除 CPU Launch Gap 与火焰图证据规范 | [`gpu-mode/lectures`](https://github.com/gpu-mode/lectures) |
| 叙事与面试转化 | **llm-from-zero-to-interview** | 从基准数据到高信噪比技术文档、开源 README 与面试项目讲述的四幕结构 | [`ChanChiChoi/llm-from-zero-to-interview`](https://github.com/ChanChiChoi/llm-from-zero-to-interview) |
| 工业压测标杆 | **vLLM / SGLang / LMCache Benchmarks** | Open-Loop 泊松发压、流式 ITL/TTFT/Goodput 统计与多轮工具停顿压测 | [`vllm/benchmarks/benchmark_serving.py`](https://github.com/vllm-project/vllm) · [`sglang/bench_serving.py`](https://github.com/sgl-project/sglang) · [`LMCache/benchmarks/multi-round-qa`](https://github.com/LMCache/LMCache) |
| 本库官方发布契约 | **publish-to-site.md** | 本地工作台向 `kanzaler123.github.io` 单向蒸馏、多 Tab 划分与 DAG CI 门禁 | `templates/publish-to-site.md` |

## 5. 知识掌握清单
- [ ] 压测报告完整披露软硬件环境快照、负载分布、Warmup 剔除比例与多轮重复置信区间
- [ ] 完成至少 3 个递进阶段的严格单变量消融表（`B0 -> O1 -> O2 -> O3`），同步给出代价指标与 Eval 质量护栏
- [ ] 具备三层瓶颈证据链（`nsys`/`torch.profiler` 视图、推理引擎 `/metrics`、OTel 端到端耗时瀑布图）
- [ ] 精选 8~14 个已完成 `deliverable` 的高含金量节点规划好展示站 Track 拓扑（每层 ≤ 4 卡、零环）
- [ ] 按 `index.md` / `math-*.md` / `arch-*.md` / `lab-*.md` 完成单向蒸馏，剔除全部本地草稿与大体积二进制文件
- [ ] 在 `kanzaler123.github.io` 成功通过 `npm run build:dag`、`npm run check`、`npm run build` 零报错
- [ ] 在站点首页 `site.ts` 挂出融合项目代表作卡片，并目视检查中英文切换、公式与代码块无截断

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node capstone-bench` 观察红灯（`TODO`），在 `labs/exercise.py` 实现 P50/P95/P99 分位统计、Bootstrap 95% 置信区间、质量回归门禁与 Markdown 消融表生成器直到全绿，再用 `--mode bugs` 复现未剔除预热与隐瞒质量回退事故（参考实现见 `labs/solution.py`）。

### Lab 1：产出《融合项目端到端压测与瓶颈复盘报告》
- **执行步骤**：对你在 `capstone-build` 落地的项目跑完 4 组单变量消融（每组不少于 50 条有效请求，记录原始 JSONL），用第 3 节脚本生成统计汇总表，并结合 `nsys` / `/metrics` / OTel Trace 写出一份完整的复盘文档保存在 `./labs/benchmark-report.md`。
- **定量验收标准**：报告同时覆盖 **P50/P95/P99、95% CI、至少 1 处反直觉瓶颈发现（附优化前后证据对比）**，且附一键复现压测命令脚本。

### Lab 2：完成 `kanzaler123.github.io` 蒸馏同步与上线验收
- **执行步骤**：按 `templates/publish-to-site.md` 将融合项目及核心技术沉淀蒸馏写入 `kanzaler123.github.io/src/content/tracks/`，更新首页 `site.ts` 代表作链接；运行 `npm run build:dag && npm run check && npm run build`，随后 `npm run dev` 在浏览器逐页检查。
- **验收标准**：全部构建与类型检查零报错、零悬空依赖；任意打开一篇蒸馏后的文章，外部工程师在 **3 分钟内**能清晰看到“痛点 → 架构图 → 定量公式 → 实测消融表 → Trade-off”。

## 7. 过关自检题（含折叠参考要点）

1. **为什么压测只报平均延迟（Mean）在 AI Infra 面试中会被直接扣分？Open-Loop（泊松到达）与 Closed-Loop（固定并发）压测各适合测什么？**

<details><summary>参考思路与定量要点</summary>

- **平均值掩盖长尾**：推理与多轮 Agent 负载高度右偏（少量长上下文 Prefill 或慢沙箱就会拖垮尾部），SLA 考核永远看 **P95 / P99 TTFT 与 TPOT** 以及 **Goodput**（同时满足 TTFT 与 TPOT SLO 的有效 QPS）。
- **Closed-Loop（固定并发 N）**：适合摸清系统最大饱和吞吐（Saturation Throughput）和显存极限，但存在“协调遗漏（Coordinated Omission）”——后端变慢会自动压低发压速率，容易低估排队延迟。
- **Open-Loop（固定泊松到达率 $\lambda$ QPS）**：真实还原线上突发流量下的排队雪崩拐点，是评估尾延迟与过载保护的黄金标准。

</details>

2. **假设你的消融表显示开启 `O2`（XGrammar）后端到端 P50 总耗时降了 22%，但纯 Decode 吞吐降了 3%，你怎么向面试官合理解释这两个看似矛盾的数字？**

<details><summary>参考思路与定量要点</summary>

- 这正是最有工程说服力的 **局部代价换全局收益（Trade-off）**：
  - 在微观单 Token 解码层，受限解码引入了极小的位掩码拷贝与边界判断开销（Decode 吞吐微降 ~3%，ITL 增加 <1 ms）；
  - 但在宏观端到端任务层，它把工具调用 JSON 格式错误率从 12% 降到 0%，彻底消灭了“整轮失败 → 重新 Prefill + 重新 Decode”的重试长尾，因此全局总耗时反而大幅下降 22%、总 Token 成本同步降低。

</details>

3. **为什么从本地工作台同步到 `kanzaler123.github.io` 必须坚持“单向蒸馏”并拆成多 Tab 子笔记，而不是直接把本地目录 `cp -r` 过去？**

<details><summary>参考思路与定量要点</summary>

- **受众不同**：本地工作台面向“正在学习的自己”，允许有踩坑日志、待办勾选和实验脚本；展示站面向“只有 3 分钟浏览耐心的面试官和同行”，信息密度必须高、结论先行。
- **多 Tab 分层阅读体验**：主笔记 `index.md` 放核心脉络与结论，数学党点 `math-*.md`，源码党点 `arch-*.md`，挑数据的面试官直奔 `lab-*.md`，避免单页万字滚屏淹没重点，同时保持 Git 仓库轻量与 DAG 拓扑整洁。

</details>

4. **在 `kanzaler123.github.io` 同步节点后运行 `npm run build:dag` 报错，最常见的 3 类违约原因是什么？**

<details><summary>参考思路与定量要点</summary>

- ① **悬空依赖或循环依赖**：`prereqs` 中写了拼错的节点 `id`、跨 Track 的 `id`，或两个节点互相前置成环。
- ② **Frontmatter 契约违规**：手写了 `status: locked` / `unlocked`（只允许 `todo | learning | mastered`），或缺失 `stageOrder` / `order` / `deliverable` 必填字段。
- ③ **布局越界**：同一 `stageOrder` 行下塞了超过 4 个节点，或中英文标题过长导致卡片截断。

</details>
