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

### 0.4 初学者高频误区 vs 真实系统（Myth vs Reality）

| 常见直觉误区（Myth） | 真实生产系统物理现实（Reality） | 工程后果与反制铁律 |
| :--- | :--- | :--- |
| **误区 1**：“测 CUDA 算子或推理延迟，直接用 `t0 = time.time(); y = model(x); dt = time.time() - t0` 就很准。” | PyTorch GPU 算子是**异步发射**的！`time.time()` 测出来的只是 CPU 把指令塞进 CUDA Stream 队列的耗时（几百微秒），GPU 可能还在慢慢算；甚至未剔除前 10% Warmup 会混入 CUDA Graph 首次编译的秒级尖刺。 | GPU 微基准必须用 `torch.cuda.synchronize()` 或 CUDA Events 计时、显式区分 L2 冷热，并统一丢弃前 **10% Warmup** 样本。 |
| **误区 2**：“我用 16 并发固定线程循环压测（Closed-Loop）测出 P99 才 400 ms，说明线上扛得住高流量！” | 这犯了系统压测头号大忌——**协调遗漏（Coordinated Omission）**：固定并发下，后端一旦变慢客户端自动跟着变慢发压，完全不会产生真实线上泊松到达时的队列雪崩！ | 摸最大饱和吞吐用 Closed-Loop，**验尾延迟 SLA 与过载拐点必须用 Open-Loop 泊松发压器**（如 `vllm/benchmarks/benchmark_serving.py`）。 |
| **误区 3**：“流式输出只要报 TPOT（单 Token 平均生成时间）就够了，没必要额外记录 ITL。” | TPOT 是把整条 200-token 生成总时间除以 199 算出来的**均值**！哪怕中途被一条 8K 长 Prompt 抢占冻住 800 ms，摊平到 200 个词上 TPOT 只涨 4 ms，但前端用户已经明显感受到卡顿。 | 流式压测必须同时输出 **TPOT 与逐 Token 的 ITL P95/P99**，精准抓出 Chunked Prefill 抢占或 GC 停顿毛刺。 |
| **误区 4**：“把本地学习仓库里的整个目录直接 `cp -r` 到 `kanzaler123.github.io` 就能当作品集，省事又全面。” | 面试官最多只给你 3 分钟扫一眼展示站；夹杂本地踩坑草稿、未勾选 TODO、超长单页和数百 MB `.nsys-rep` 的仓库不仅会把 CI 拖崩，更会直接掩埋你最硬核的消融数据。 | 严格执行**单向精选蒸馏 + 多 Tab 分层**（`index.md` / `math-*.md` / `arch-*.md` / `lab-*.md`），每次发布前跑通 `build:dag`、`check`、`build` 三连 CI 门禁。 |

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

### 2.4 手算演练（Worked Numerical Walkthrough）：从原始样本到可信 P99、Bootstrap 95% CI 与质量门禁判定

用一组具体的 50 条压测原始样本，一步步手算清“为什么统计学纪律能拦住 90% 的虚假优化结论”：

1. **Step 1 · 10% Warmup 剔除对 P99 的决定性修正**：
   - 假设 `O1` 共发 50 条请求，前 5 条因首次 CUDA Graph 捕获 + 权重冷页缺页耗时 `[4200, 3100, 1800, 1100, 950] ms`，后 45 条稳态分布在 `180–260 ms`（仅 1 条长尾 340 ms）。
   - 若**不剔除 Warmup**：P95 落到第 48 名（`1,800 ms`）、P99 落到第 50 名（`4,200 ms`）——稳态系统被错判成尾延迟崩溃！
   - 按规范丢弃前 `int(50 * 0.10) = 5` 条后，有效样本 $n = 45$：稳态 P50 = `212 ms`、P95 = `254 ms`、P99 = `340 ms`，真实复现稳态服务水平。

2. **Step 2 · 均值掩盖长尾的定量差距**：
   - 取 0 节玩具分布（98 条 `20 ms` + 2 条长尾 `1800 ms`、`2200 ms`）：

     $$
     \text{Mean} = \frac{98 \times 20 + 1800 + 2200}{100} = \mathbf{59.6\text{ ms}}, \qquad \text{P50} = \mathbf{20.0\text{ ms}}, \qquad \text{P99} = \mathbf{2{,}200.0\text{ ms}}
     $$

   - **P99 是 Mean 的 $36.9\times$、P50 的 $110\times$**！如果 SLO 规定 `TTFT < 200 ms`，只看 Mean（59.6 ms）会以为大获全胜，而对 10 轮串联的 Agent 来说，每轮 2% 撞上长尾意味着整条任务撞上至少 1 次卡顿的概率高达 $1 - 0.98^{10} = \mathbf{18.3\%}$！

3. **Step 3 · Bootstrap 95% CI 判别“真提速 vs 随机噪声”**：
   - 假设 `O1` 的 P50 耗时为 `2,010 ms`（Bootstrap 500 次重采样得到 95% CI `[1,950, 2,075] ms`），微调参数得到候选版本 `O1b` P50 为 `1,975 ms`（95% CI `[1,910, 2,045] ms`）。
   - 两段置信区间 `[1950, 2075]` 与 `[1910, 2045]` 存在**大面积重叠**——说明所谓“快了 1.7%”在统计学上极可能只是随机波动，严禁写进简历吹嘘！而 `O2` 的 95% CI 为 `[1,520, 1,630] ms`，与 `O1` 完全零重叠，才构成确凿可信的显著收益。

4. **Step 4 · 质量护栏一票否决算账（`pass^k` 放大效应）**：
   - 若 `B0` 在 30 题确定性 Eval 上单次成功率 $p = 0.85$，则连续 3 次全部通过率 $\text{pass}^3 = 0.85^3 = \mathbf{61.4\%}$；
   - 若某激进优化 `O_bad` 把延迟砍半但把单次成功率拉低到 $p = 0.75$（看似仅掉 10%），实际 $\text{pass}^3 = 0.75^3 = \mathbf{42.2\%}$（**可靠性暴跌 19.2 个百分点！**），自动化门禁立即输出 `BLOCK_QUALITY_REGRESSION` 阻断发布。

### 2.5 选型决策树与临界拐点矩阵（Decision Tree & Scaling Thresholds）

```mermaid
flowchart TD
    S0["需要为融合项目产出硬核压测与展示站作品集"] --> Q1{"当前验证目标是哪一层?"}
    Q1 -->|"L1 算子 / 采样掩码微基准"| MICRO["CUDA Events + L2 冷热控制 + nsys 时间线"]
    Q1 -->|"L2 推理引擎饱和吞吐极限"| CLOSED["Closed-Loop 固定并发扫曲线 (B=1..64) + /metrics"]
    Q1 -->|"L2/L3 线上 SLA 尾延迟与过载拐点"| OPEN["Open-Loop 泊松发压 (固定 QPS) + ITL/TTFT P99 + Goodput"]
    MICRO --> AGG["统一聚合: 去 10% Warmup + P50/P95/P99 + 95% CI + Eval pass^3"]
    CLOSED --> AGG
    OPEN --> AGG
    AGG --> Q2{"所有 deliverable 达标且质量门禁通过?"}
    Q2 -->|"否"| FIX["回溯 Trace 瀑布定位退化并修复"]
    Q2 -->|"是"| DISTILL["单向蒸馏多 Tab 至 kanzaler123.github.io 并跑通 3 连 CI 门禁"]
```

| 评测范式 | 适用问题 | 必须同时采集指标 | 典型误用风险 |
| :--- | :--- | :--- | :--- |
| **L1 CUDA Microbench** | Triton 算子、Bitmask Kernel、量化核 | CUDA Event 中位数、有效带宽 `TB/s`、MBU/MFU、`nsys` Launch Gap | 用 `time.time()` 测异步发射或未清空 L2 Cache |
| **L2 Closed-Loop 压测** | 单卡最大并发、显存水位、饱和吞吐 | Output `tok/s`、`gpu_cache_usage`、`num_preemptions_total` | 误拿 Closed-Loop 延迟当线上真实排队 SLA |
| **L2 Open-Loop 泊松压测** | 生产尾延迟、洪峰拐点、Early Rejection | TTFT/ITL/TPOT P50/P95/P99、Goodput QPS、429 拒绝率 | 发压端单线程瓶颈导致发压速率不达标 |
| **L3 Agent E2E + 蒸馏** | 作品集展示、简历量化、面试 5 层深挖 | 5 桶瀑布、B0→O3 消融代价列、`pass@1` & `pass^3`、CI 零报错 | 搬运未蒸馏草稿或提交大体积 `.nsys-rep` 撑爆 Git |

### 2.6 生产事故与排障手册（Production War Stories & Debugging Playbook）

#### 事故 1：Closed-Loop“协调遗漏”造出虚假完美 P99，上线第一天即遭洪峰打穿
- **故障现象**：团队用 16 线程死循环压测脚本（Closed-Loop）测出“服务可扛 16 并发且 P99 TTFT 仅 380 ms”，自信按 20 QPS 切入线上真实流量，结果上线 3 分钟队列积压 400 条，P99 TTFT 飙升至 14 秒、上游大面积超时重试。
- **第一性原理根因**：典型的 **Coordinated Omission（协调遗漏）**！在 Closed-Loop 中，一旦某条长请求拖慢引擎 2 秒，对应发压线程会乖乖等这 2 秒才发下一条，自动“体贴地降速配合后端”；而线上真实用户的请求服从独立泊松过程，绝不会因为你慢了就暂停发请求，排队长度瞬间按 $M/M/1$ 在 $\rho \to 1$ 处发散！
- **排障定位与永久修复**：
  1. 改用 `vllm/benchmarks/benchmark_serving.py --request-rate <QPS>` 跑 Open-Loop 扫频曲线（如 4 / 8 / 12 / 16 / 20 QPS），清晰画出典型的“曲棍球棒（Hockey Stick）”拐点图——发现真实 SLO 拐点在 **11 QPS** 而非拍脑袋换算的 20 QPS；
  2. 所有对外报告的容量上限均以 **Open-Loop 下同时满足 TTFT & TPOT SLO 的最大 Goodput QPS 的 80%** 作为生产安全水位。

#### 事故 2：只盯平均 TPOT 错失 800 ms 流式冻屏卡顿
- **故障现象**：线上用户持续投诉“AI 打字经常突然卡住 1 秒再一口气蹦出来”，但监控大盘上的 `TPOT P95 = 24 ms` 一片绿灯（远优于 35 ms SLO），研发一度怀疑是前端浏览器渲染 Bug。
- **第一性原理根因**：每条回复平均 250 tokens，中途每次新到达一条 12K 长 Prompt 未开启合适粒度的 Chunked Prefill，直接霸占 GPU 800 ms；把这 800 ms 均摊进 250 tokens 的 TPOT 计算后，平均每词只增加 `800 / 249 = 3.2 ms`（从 21 ms 涨到 24.2 ms），完美躲过了 TPOT 告警！
- **排障定位与永久修复**：
  1. 在流式客户端压测器与线上网关同时埋点 **逐 Chunk 间隔 ITL（Inter-Token Latency）P95/P99**，立刻抓到 `ITL P99 = 815 ms` 与新进长请求时间戳 100% 重合；
  2. 开启并调优 `--enable-chunked-prefill --max-num-batched-tokens 2048`（或切换 PD 分离），将 `ITL P99` 从 `815 ms` 压回 **`< 45 ms`**，前端打字丝滑度彻底恢复。

#### 事故 3：蒸馏同步 `kanzaler123.github.io` 违背 DAG 契约触发 CI 集体红灯
- **故障现象**：辛辛苦苦写完融合项目复盘并同步到展示站目录后，执行 `npm run build:dag` 与 `npm run check` 连环报错退出，部署流水线阻断。
- **第一性原理根因**：高频三大踩坑点——① 顺手把某些未开始节点的 frontmatter 写成了 `status: locked`（展示站规范严禁手写 `locked`，必须由 `build:dag` 从 `todo` 自动拓扑推导）；② 为了把所有实验塞进同一层，在 `stageOrder: 2` 下放了 5 个节点（超出每行 ≤ 4 卡的网格上限）；③ 把 `180 MB` 的 `.nsys-rep` 原始文件直接提交进了 `public/` 目录触发 GitHub 100 MB 单文件硬拒。
- **排障定位与永久修复**：
  1. 严格对照 `templates/publish-to-site.md` 修正 `status` 仅用 `todo | learning | mastered`，精简并拆分超载行保证每行 `<= 4` 卡、标题不截断；
  2. 将 `.nsys-rep` 转为轻量 PNG 关键帧 + JSON 摘要统计表入库，本地依次跑通 `npm run build:dag`、`npm run check`、`npm run build` 全部零报错后再提交推送。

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

### 本节实验预期定量输出对照表

| 运行脚本 / 实验环节 | 关键观察指标 | 健康参考值 | 异常信号与排查指向 |
| :--- | :--- | :--- | :--- |
| `0` 节均值 vs 分位玩具 | 100 条右偏样本的 Mean / P50 / P95 / P99 | `Mean=59.6ms`, `P50=20.0ms`, `P99=2200.0ms`（尾差 37×） | 任何只报 Mean 不报 P95/P99 的报告一律判定不可信 |
| `demo_generate()`（本节代码） | `B0 -> O3` 剔除 10% 预热后的 P50/P95、95% CI、五桶拆解 | `n=45`（50 条去 5 条预热）；`B0 -> O3` 提速约 **2.6×–2.9×**；95% CI 零重叠且通过率从 `~84%` 升至 `~95%` | 若 `O2` 与 `O1` 置信区间重叠严重，说明样本量不足或噪声过大 |
| Tier 0 Kata (`capstone-bench`) | P50/P95/P99、Bootstrap 95% CI、质量回归门禁与报告渲染 | 红转绿全过；`--mode bugs` 复现未去 Warmup 污染与静默放行掉点 | 检查分位数索引边界与 `BLOCK_QUALITY_REGRESSION` 阈值 |
| `kanzaler123.github.io` 蒸馏 CI | `build:dag` + `check` + `build` 三连命令 | 0 error / 0 warning、无环、无悬空依赖、单行 ≤ 4 卡、零大文件 | 常见违约：手写 `status: locked` 或引用跨 Track 拼错的 `id` |

### 压测复盘与发布 8 项上线前核对清单（Checklist）

1. **环境版本完全锁定**：报告顶部完整记录 GPU/CPU/RAM、Driver、CUDA、PyTorch、vLLM/SGLang 精确版本与模型量化位数；
2. **双范式压测覆盖**：饱和吞吐走 Closed-Loop，尾延迟与过载拐点走 Open-Loop 泊松发压，杜绝协调遗漏；
3. **Warmup 与分位纪律**：显式剔除前 10% Warmup，同时披露 **TTFT + ITL + TPOT 的 P50 / P95 / P99** 与 **95% Bootstrap CI**；
4. **单变量消融带代价列**：`B0 -> O1 -> O2 -> O3` 每次只动一个开关，每行必须诚实列出资源代价与 Eval `pass@1 / pass^3`；
5. **三层证据链互证**：同时具备 L1 `nsys`/`torch.profiler`、L2 推理 `/metrics` 与 L3 OTel 五桶瀑布图，且含 ≥ 1 个反直觉瓶颈故事；
6. **单向精选与多 Tab 拆分**：对外站点仅同步已完成 `deliverable` 的高信噪比节点，按 `index.md` / `math-*.md` / `arch-*.md` / `lab-*.md` 分层，剔除全部本地草稿与待办框；
7. **DAG 与大文件门禁**：`status` 严格限于 `todo | learning | mastered`，同层 ≤ 4 卡、零悬空依赖，严禁提交 `.nsys-rep` / 模型权重；
8. **三连 CI + 目视验收**：在 `kanzaler123.github.io` 跑通 `npm run build:dag`、`npm run check`、`npm run build` 零报错，并在浏览器确认公式、表格、Mermaid 与中英文切换无截断。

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
- [ ] `[L1]` 理解为何压测只报 Mean 会严重掩盖长尾、为何 GPU 微基准必须显式同步并剔除前 10% Warmup
- [ ] `[L1]` 压测报告完整披露软硬件环境快照、负载分布（Closed-Loop vs Open-Loop）、Warmup 剔除比例与 P50/P95/P99 + 95% Bootstrap CI
- [ ] `[L1]` 能清晰区分 TPOT（整条均值）与 ITL（逐 Token 间隔），并解释为何必须用 ITL P99 抓出长 Prompt 抢占卡顿
- [ ] `[L2]` 完成至少 3 个递进阶段的严格单变量消融表（`B0 -> O1 -> O2 -> O3`），每行同步披露代价指标与 `pass@1` / `pass^3` 质量护栏
- [ ] `[L2]` 具备三层瓶颈证据链（L1 `nsys`/`torch.profiler` 视图、L2 推理引擎 `/metrics`、L3 OTel 端到端五桶瀑布图）并讲透至少 1 个反直觉排错案例
- [ ] `[L2]` 理解协调遗漏（Coordinated Omission）的物理成因，能使用 Open-Loop 泊松发压测出真实 Goodput 曲棍球棒拐点
- [ ] `[L2]` 精选 8~14 个已完成 `deliverable` 的高含金量节点规划好展示站 Track 拓扑（每层 ≤ 4 卡、零环、零悬空依赖）
- [ ] `[L2]` 按 `index.md` / `math-*.md` / `arch-*.md` / `lab-*.md` 完成单向蒸馏，剔除全部本地草稿、待办框与大体积二进制文件
- [ ] `[L3]` 在 `kanzaler123.github.io` 成功通过 `npm run build:dag`、`npm run check`、`npm run build` 零报错，并在首页 `site.ts` 挂出代表作卡片
- [ ] `[L3]` 能按“Baseline 病理 → Profiler 归因 → 控制变量消融 → 已知边界与 10× 演进”四幕式结构写出高信噪比技术复盘并从容应答面试深挖

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node capstone-bench` 观察红灯（`TODO`），在 `labs/exercise.py` 实现 P50/P95/P99 分位统计、Bootstrap 95% 置信区间、质量回归门禁与 Markdown 消融表生成器直到全绿，再用 `--mode bugs` 复现未剔除预热与隐瞒质量回退事故（参考实现见 `labs/solution.py`）。

### Kata 验收契约表（Contract Matrix）

| 验证环节 | 入口命令 / 文件 | 核心不变量与通过门槛 | 故障注入对照（`--mode bugs`） |
| :--- | :--- | :--- | :--- |
| Tier 0 Red→Green Kata | `python scripts/run-labs.py --node capstone-bench` | 自动剔除前 10% Warmup；精确输出 P50/P95/P99 与确定性 Seed Bootstrap 95% CI；质量下滑超阈值时触发 `BLOCK_QUALITY_REGRESSION` | 未剔除冷启动尖刺污染 P99；忽略通过率暴跌静默放行劣质优化 |
| Lab 1 端到端消融复盘 | `./labs/benchmark-report.md` | 4 组单变量消融（每组 $\ge 50$ 条有效请求）、95% CI、三层 Trace 证据、$\ge 1$ 处反直觉瓶颈与一键复现脚本 | 缺环境版本快照、只报 Mean、缺代价列 |
| Lab 2 展示站蒸馏验收 | `kanzaler123.github.io` CI 三连 | `build:dag` + `check` + `build` 全 0 报错；外部工程师 3 分钟内直击痛点/公式/消融/Trade-off | 手写 `status: locked`、同层 $> 4$ 卡或把本地草稿原样搬运 |

### Lab 1：产出《融合项目端到端压测与瓶颈复盘报告》
- **执行步骤**：对你在 `capstone-build` 落地的项目跑完 4 组单变量消融（每组不少于 50 条有效请求，记录原始 JSONL），用第 3 节脚本生成统计汇总表，并结合 `nsys` / `/metrics` / OTel Trace 写出一份完整的复盘文档保存在 `./labs/benchmark-report.md`。
- **定量验收标准**：报告同时覆盖 **P50/P95/P99、95% CI、至少 1 处反直觉瓶颈发现（附优化前后证据对比）**，且附一键复现压测命令脚本。

### Lab 2：完成 `kanzaler123.github.io` 蒸馏同步与上线验收
- **执行步骤**：按 `templates/publish-to-site.md` 将融合项目及核心技术沉淀蒸馏写入 `kanzaler123.github.io/src/content/tracks/`，更新首页 `site.ts` 代表作链接；运行 `npm run build:dag`、`npm run check`、`npm run build`，随后 `npm run dev` 在浏览器逐页检查。
- **验收标准**：全部构建与类型检查零报错、零悬空依赖；任意打开一篇蒸馏后的文章，外部工程师在 **3 分钟内**能清晰看到“痛点 → 架构图 → 定量公式 → 实测消融表 → Trade-off”。

### 进阶挑战任务（Stretch Challenges）

- **`[S1]` Open-Loop vs Closed-Loop 协调遗漏对照实验**：用纯 Python 写一个支持双模式的异步发压器向同一模拟服务发压（设定服务处理能力 10 QPS、每 20 条有 1 条 1.5 s 慢请求），对比 Closed-Loop（10 并发）与 Open-Loop（9.5 QPS 泊松到达）测出的 P99 延迟差距，亲眼见证协调遗漏如何把 2,000 ms 队列伪装成 400 ms。
- **`[S2]` 自动 Goodput 曲棍球棒拐点绘图脚本**：对 Open-Loop 扫频数据（4/8/12/16/20 QPS）自动标出 `TTFT P95 <= 500 ms` 与 `ITL P99 <= 50 ms` 的双达标红线，输出可直嵌展示站 `lab-ablation.md` 的 SVG/Mermaid 曲线与安全容量结论。
- **`[S3]` 蒸馏自动化预检脚本**：写一个本地 pre-flight 检查器，扫描待同步到展示站的目录，自动拦截含 `status: locked`、`- [ ]` 本地勾选清单、大于 5 MB 的二进制文件以及标题超长等常见 CI 违约项。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么压测只报平均延迟（Mean）在 AI Infra 面试中会被直接扣分？Open-Loop（泊松到达）与 Closed-Loop（固定并发）压测各适合测什么？**

<details><summary>参考思路与定量要点</summary>

- **平均值掩盖长尾**：推理与多轮 Agent 负载高度右偏（少量长上下文 Prefill 或慢沙箱就会拖垮尾部；98 条 20 ms + 2 条 2,000 ms 均值仅 59.6 ms 但 P99 达 2,200 ms），SLA 考核永远看 **P95 / P99 TTFT 与 ITL/TPOT** 以及 **Goodput**（同时满足 TTFT 与 TPOT SLO 的有效 QPS）。
- **Closed-Loop（固定并发 N）**：适合摸清系统最大饱和吞吐（Saturation Throughput）和显存极限，但存在“协调遗漏（Coordinated Omission）”——后端变慢会自动压低发压速率，严重低估真实排队延迟。
- **Open-Loop（固定泊松到达率 $\lambda$ QPS）**：真实还原线上突发流量下的排队雪崩拐点（Hockey Stick），是评估尾延迟与过载保护的黄金标准。

</details>

2. **`[L1]` 假设你的消融表显示开启 `O2`（XGrammar）后端到端 P50 总耗时降了 22%，但纯 Decode 吞吐降了 3%，你怎么向面试官合理解释这两个看似矛盾的数字？**

<details><summary>参考思路与定量要点</summary>

- 这正是最有工程说服力的 **局部代价换全局收益（Trade-off）**：
  - 在微观单 Token 解码层，受限解码引入了极小的位掩码拷贝与边界判断开销（Decode 吞吐微降 ~3%，ITL 增加 <1 ms）；
  - 但在宏观端到端任务层，它把工具调用 JSON 格式错误率从 12% 降到 0%，彻底消灭了“整轮失败 → 重新 Prefill + 重新 Decode”的重试长尾，因此全局总耗时反而大幅下降 22%、总 Token 成本同步降低。

</details>

3. **`[L2]` 为什么流式 LLM 推理压测中，单靠 TPOT（Time Per Output Token）可能会完全漏掉严重的卡顿事故？ITL（Inter-Token Latency）如何弥补这一盲区？**

<details><summary>参考思路与定量要点</summary>

- **TPOT 的摊平效应**：$\text{TPOT} = (t_{\text{end}} - t_{\text{first}}) / (N_{\text{out}} - 1)$ 是整条回复的平均单字耗时。若生成 250 个 Token 期间遭遇一次 800 ms 的长 Prompt 抢占或 GC 冻屏，均摊到 TPOT 上仅增加 `3.2 ms`，监控面板完全绿灯；
- **ITL 捕捉瞬时毛刺**：ITL 记录每相邻两个流式 Chunk 之间的瞬时时间差，其 **P99（815 ms）** 能立刻精准暴露 Chunked Prefill 粒度过大、KV 抢占或 Python 主循环卡顿，是流式用户体验与调度器健康的真实听诊器。

</details>

4. **`[L2]` 为什么从本地工作台同步到 `kanzaler123.github.io` 必须坚持“单向蒸馏”并拆成多 Tab 子笔记，而不是直接把本地目录 `cp -r` 过去？**

<details><summary>参考思路与定量要点</summary>

- **受众不同**：本地工作台面向“正在学习的自己”，允许有踩坑日志、待办勾选和实验脚本；展示站面向“只有 3 分钟浏览耐心的面试官和同行”，信息密度必须高、结论先行。
- **多 Tab 分层阅读体验**：主笔记 `index.md` 放核心脉络与结论，数学党点 `math-*.md`，源码党点 `arch-*.md`，挑数据的面试官直奔 `lab-*.md`，避免单页万字滚屏淹没重点，同时保持 Git 仓库轻量与 DAG 拓扑整洁。

</details>

5. **`[L2]` 在 `kanzaler123.github.io` 同步节点后运行 `npm run build:dag` 报错，最常见的 3 类违约原因是什么？**

<details><summary>参考思路与定量要点</summary>

- ① **悬空依赖或循环依赖**：`prereqs` 中写了拼错的节点 `id`、跨 Track 的 `id`，或两个节点互相前置成环。
- ② **Frontmatter 契约违规**：手写了 `status: locked` / `unlocked`（只允许 `todo | learning | mastered`），或缺失 `stageOrder` / `order` / `deliverable` 必填字段。
- ③ **布局越界**：同一 `stageOrder` 行下塞了超过 4 个节点，或中英文标题过长导致卡片截断。

</details>

6. **`[L3]` 在做单变量消融实验时，为什么不能只跑一次取 P50 对比就宣布“新版本快了 4%”？Bootstrap 95% 置信区间与质量回归门禁各自发挥什么不可替代的作用？**

<details><summary>参考思路与定量要点</summary>

- **Bootstrap 95% CI 区分信号与噪声**：GPU 频率微调、后台内核调度与并发到达随机性会天然引入 2%–5% 的单次波动；通过对有效稳态样本执行 500+ 次有放回重采样计算 95% CI，只有当新旧版本的置信区间无明显重叠（或独立多 Seed 成对差值置信区间严格大于 0）时，才能在统计上确信提速真实可复现；
- **质量回归门禁守住帕累托底线**：纯速度指标无法识别“通过截断上下文、削减思考步数或损坏采样分布换来的伪提速”；绑定确定性回归集的 `pass@1` 与 `pass^3`（对单次掉点呈立方级放大！）能在 CI 阶段第一时间阻断“变快却变蠢”的劣质改动。

</details>

7. **`[L3 · Staff 系统架构追问]` 假设团队花 3 周将线上 70B 多轮 Agent 集群从 `vLLM BF16` 迁移到 `SGLang FP8 + XGrammar + LMCache DRAM 卸载`，老板要求你在全量放量前提交一份无懈可击的《上线验收与压测评审报告》。请分三轮设计这套端到端验收实验（负载与指标设计、三层归因与反例排查、灰度放量与回滚护栏）。**

<details><summary>参考思路与 Staff 三轮深度回答要点</summary>

- **第 1 轮（科学对照实验与统计口径设计）**：
  - **强基线对齐**：锁定完全一致的物理机、驱动/CUDA 与真实线上采样脱敏回放的多轮流量（保留真实输入/输出长尾分布与 1–10 s 工具等待分布），剔除前 10% Warmup；
  - **分层递进消融**：拆分为 `B0 (BF16)` → `O1 (+FP8)` → `O2 (+XGrammar)` → `O3 (+LMCache DRAM)`，每档分别跑 Closed-Loop 摸饱和显存上限 + **Open-Loop 泊松扫频（0.5× / 1.0× / 1.5× 峰值 QPS）**，输出含 **TTFT/ITL/TPOT P50/P95/P99 + 95% Bootstrap CI + Goodput + USD/1M tok** 的总表；
  - **质量硬门槛**：在 200 题线上回放确定性 Eval 上联合核验 **首跳合规率（→ 100%）、`pass@1`（波动 $< 1\%$）与 `pass^3`（绝不允许显著下滑）**，专门检查 FP8 量化在复杂代码/长上下文针尖检索（NIAH）上是否引入静默掉点。
- **第 2 轮（三层证据链与潜在暗礁主动核查）**：
  - **L1 `nsys` 证据**：确认 XGrammar CPU 掩码线程完全藏进 GPU Forward 窗口、无同步停顿，且 LMCache PCIe 异步传输与计算流重叠；
  - **L2 `/metrics` 证据**：确认多轮 `prefix_cache_hit_rate` 与 DRAM 命中率按预期抬升、`num_preemptions_total` 在高并发下归零、无 Grammar 编译缓存雪崩；
  - **L3 OTel 瀑布证据**：给出 P50 与 P99 两条端到端 10 轮瀑布前后对比图，诚实披露所有代价项（如每台宿主机多占 180 GB Host RAM、XGrammar 首次编译 45 ms）。
- **第 3 轮（灰度放量、实时观测与一键回滚护栏）**：
  - 采用 **1% 影子流量（Shadow Compare）→ 5% → 25% → 100%** 四阶段灰度：影子阶段离线比对输出合法率、截断率与异常死循环比例；
  - 线上设置三条自动回滚红线（任一触发 2 分钟内自动切回 BF16 基线）：① `ITL P99 > 60 ms` 或 `TTFT P99` 劣化 $> 15\%$；② 工具调用异常/空回复率上升 $> 0.5\%$；③ 宿主机内存水位 $> 85\%$ 或 GPU 发生 OOM/Xid 告警；
  - 全量上线后将核心压测报告与架构权衡单向蒸馏沉淀为团队工程 RFC 与公开展示站案例。

</details>
