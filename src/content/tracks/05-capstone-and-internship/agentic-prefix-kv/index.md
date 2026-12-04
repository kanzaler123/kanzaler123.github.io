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

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：上下文快超长时，每轮滑窗扔掉最早的一条旧消息（FIFO Rolling Eviction）最省 Token 且不影响缓存。 | **缓存毁灭者！** 每轮把最早消息从前面踢掉会让第 `0` 个 Token 之后的所有下标集体左移，导致整条历史的链式 Block Hash 与 Radix Tree 路径 **100% 失效重算**！正确做法是保持严格 **Append-Only**，逼近上限时仅在显式 **Compaction Checkpoint** 一次性折叠历史。 |
| **误区 2**：工具执行期间（比如 `pytest` 跑 8 秒）把 Agent 的 KV 死锁在 GPU HBM 里，用户体验一定最好。 | 若高并发下几十条正在等外部 API/沙箱的 Agent 把 90% HBM 全钉死不放，新到达的活跃请求就会被迫排队数秒（队头阻塞 HoL Blocking）！必须通过 **Continuum 动态有界 TTL** + **LMCache 异步卸载至 Host DRAM** 在保活与并发间寻优。 |
| **误区 3**：既然 Host DRAM 便宜容量大，无论多短的上下文，卸载到内存肯定都比 GPU 重算更划算。 | 当序列很短（如 $S \le 512$）时，GPU 一次 Prefill 重算仅耗 `15–25 ms`，而 PCIe 卸载+回载元数据同步就花 `12–15 ms` 还会抢占 PCIe 通道——只有当 **$T_{\text{swap}} \ll T_{\text{recomp}}$（通常 $S \ge 2\text{K}$）** 时分层卸载才具备压倒性收益！ |
| **误区 4**：RAG 每次从向量库检索出 5 段文档拼进 Prompt，只要开了 SGLang RadixAttention 就能自动复用每段文档的 KV。 | 传统 Prefix Cache 要求从第 0 个 Token 起严格连续匹配；一旦检索组合或排序变化，第 2–5 段文档的前缀全部改变导致 0% 命中！非前缀文档块复用必须依赖 **CacheBlend**（浅层 HKVD 探测 + 仅重算 Top-15% 高偏差 Token）。 |
| **误区 5**：工具定义 JSON 的键顺序或动态发现的 MCP 工具列表顺序变化，语义完全一样所以不影响推理引擎性能。 | 底层 Prefix Cache 认的是 **严格逐字节一致的 Token ID 序列**，不理解 JSON 语义等价！工具列表乱序或动态时间戳置顶都会直接把 Prefix Cache 命中率从 90%+ 打归零。 |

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

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

以一个真实的 **20 轮 Coding Agent 任务（$P_0 = 4096$ 静态系统规则+工具 Schema，每轮新增 $\Delta = 512$ Tokens，每轮调用 `pytest` 沙箱耗时 $T_{\text{wait}} = 3.5\text{ s}$）** 运行在 **1×RTX 4090（150 TFLOPS FP16 有效算力、PCIe Gen4 x16 有效 $22\text{ GB/s}$）** 上的 **Qwen2.5-7B-Instruct（FP16，$L=28, n_{\text{kv}}=4, d_h=128 \Rightarrow b_{\text{kv}} = 56\text{ KB/tok}$）** 为例，逐轮算穿三笔硬账：

1. **手算一：20 轮 Prefill 算力黑洞对比**
   - **无缓存（或头部注入动态时间戳破坏缓存）**：

     $$
     \text{Tokens}_{\text{no-cache}} = 20 \times 4096 + \frac{20 \times 19}{2} \times 512 = 81{,}920 + 97{,}280 = \mathbf{179{,}200\text{ Tokens}}
     $$

   - **严格 Append-Only + Prefix Cache 命中**：仅首轮算 4096、后续 19 轮各算 512 新增后缀：

     $$
     \text{Tokens}_{\text{cached}} = 4096 + 19 \times 512 = \mathbf{13{,}824\text{ Tokens}}
     $$

   - **直接削减 $92.3\%$（$13.0\times$）的 Prefill 算力**！按单张 4090 算力折算，整条 20 轮任务累计纯 Prefill 时间从 **`18.1 秒`** 暴跌至 **`1.4 秒`**！

2. **手算二：第 15 轮工具等待期（$S = 4096 + 15 \times 512 = 11{,}776\text{ Tokens}$）三策略精确对比**
   - 单条 KV 体积：$M_{\text{kv}} = 11{,}776 \times 56\text{ KB} = \mathbf{0.644\text{ GB}}$；
   - **策略 A（HBM Pin 留座 3.5 s）**：恢复延迟 `0 ms`，占用 HBM 显存-时间积 $= 0.644 \times 3.5 = 2.25\text{ GB}\cdot\text{s}$（若显存水位 $< 65\%$ 最优；若 32 并发同时等待吃掉 `20.6 GB` 直接打爆 4090 显存！）；
   - **策略 B（LMCache 异步卸载至 Host DRAM）**：PCIe 回载耗时 $T_{\text{swap}} = 12\text{ (调度)} + \frac{0.644}{22} \times 1000 = \mathbf{41.3\text{ ms}}$，释放 100% HBM 坑位给其他活跃 Decode 请求；
   - **策略 C（直接驱逐并重算 11,776 Prefill）**：$T_{\text{recomp}} = \frac{2 \times 7.6\text{B} \times 11{,}776}{150\text{T}} \approx \mathbf{1{,}193\text{ ms}}$（比 DRAM 换入足足慢 **$28.9\times$**！）；
   - **反例拐点（短序列 $S = 256$）**：$M_{\text{kv}} = 14\text{ MB}$，$T_{\text{swap}} \approx 12.6\text{ ms}$ 而 $T_{\text{recomp}} \approx \mathbf{25.9\text{ ms}}$——此时为了省 13 ms 占用 DRAM 索引与 PCIe 队列反而不值，直接丢弃重算更干净！

### 2.6 Agentic KV 全栈协同决策树与权衡矩阵

```mermaid
flowchart TD
    START["多轮 Agent / RAG 推理 KV 协同设计"] --> C1["第 1 层 (上层契约): ContextCompiler 固化四纪律<br/>静态置顶 + 工具字典序 + 动态尾置 + 周期 Compaction"]
    C1 --> Q1{"跨请求复用形态是 严格前缀共享 还是 动态拼接 RAG Chunk?"}
    Q1 -->|"动态多文档块乱序拼接"| CB["启用 CacheBlend 非前缀融合<br/>浅层 HKVD 探测 + 仅重算 Top-15% 高偏差 Token"]
    Q1 -->|"多轮连续前缀 / 树形分支 (ToT)"| Q2{"工具等待期 T_wait 与 GPU HBM 水位情况?"}
    Q2 -->|"HBM 宽裕 (<65%) 且 T_wait <= 2s"| TTL["单机 RadixAttention + Continuum 有界 KV TTL 保活<br/>0ms 恢复, 显著压低端到端 JCT"]
    Q2 -->|"HBM 超售 (>=75%) 且长上下文 S >= 2K"| TIER["挂载 LMCache (HBM->DRAM) 或 Mooncake (集群 RDMA KV 池)<br/>PCIe/RDMA 回载比全量重算快 10x-30x"]
    Q2 -->|"超短上下文 S < 1K"| DROP["直接丢弃重算 (避免小块搬运与元数据开销)"]
    TTL --> RT["集群入口必配: Bounded-Load Prefix-Aware Router / Parrot DAG 聚合"]
    TIER --> RT
```

| 协同层次 | 关键瓶颈 | 标杆方案 | 失效边界 / 反面教材 |
| :--- | :--- | :--- | :--- |
| **上层 Context 编译** | 头部时间戳/滑窗导致缓存归零 | 静态置顶 + 锚点 Compaction | 每轮 FIFO 滑窗扔最早消息（0% 命中） |
| **引擎内缓存与调度** | 多会话交替引发 LRU 缓存抖动 | SGLang Radix + LPM + Continuum TTL | 纯 FCFS 或无界过长 TTL 引发 HoL 阻塞 |
| **分级卸载与跨机池** | 单卡 HBM 装不下高并发等待 KV | LMCache (DRAM) / Mooncake (RDMA) | 短上下文（$<1\text{K}$）或 PCIe 拥塞强卸 |
| **非前缀 RAG 融合** | 检索块顺序变化令 Prefix Cache 失效 | CacheBlend (HKVD Top-15% 重算) | 强行 0% 重算导致跨块注意力精度崩塌 |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：长程 Coding Agent 跑到第 12 轮后，TTFT 突然从 120 ms 暴涨到 1.4 秒，缓存命中率直线归零！
- **现场症状**：前 11 轮多轮对话极其丝滑，`prefix_cache_hit_rate` 稳定在 `92%`；但只要会话超过 12 轮，每一轮的缓存命中率骤降为 `0%`，GPU Prefill 利用率瞬间拉爆。
- **排查根因**：翻看 Agent 框架 `memory.py` 找到“聪明过头”的上下文截断代码：`while token_count(msgs) > 12000: msgs.pop(1)`！第 12 轮起触发了**滑窗逐轮丢弃最早对话**，导致第 12、13、14 轮的前缀起始点每轮都在往左滑动，把所有后继块哈希全部震碎！
- **根治方案**：废除每轮滑窗，改为 **双水位锚点 Compaction**——平时严格 Append-Only 涨到 `14K` 高水位，触发一次摘要压缩把中间历史折叠成固定摘要块回落到 `6K` 低水位，随后第 13–22 轮再次稳定保持 **90%+** 的高命中率！

#### 事故二：接入动态 MCP 工具市场后，同一用户的多轮对话缓存命中率从 88% 跌到 15%
- **现场症状**：Agent 没有任何时间戳放头部，也严格 Append-Only，但接完 MCP 动态工具发现后，生产 `prefix_cache_hit_rate` 从 88% 惨跌至 15%。
- **排查根因**：抓包比对同一会话连续两轮发给 vLLM 的原始 JSON 请求发现——MCP 服务端返回的工具字典列表每次按哈希表遍历顺序随机排列（第 1 轮 `[read_file, run_bash]`，第 2 轮变成 `[run_bash, read_file]`），且 `json.dumps` 未传 `sort_keys=True`！位置 `0` 附近的工具 Schema 每次字节顺序都在抖动，直接打碎整条前缀树！
- **根治方案**：在 `ContextCompiler` 中固化**规范化序列化契约**：所有 Tool Schemas 按 `tool.name` 字典序排序，所有 JSON 参数描述强制 `json.dumps(..., sort_keys=True, separators=(",", ":"))`，并在 CI 中对连续两轮序列化前缀做逐字节哈希断言，命中率立刻回升至 `91%`！

#### 事故三：盲目把 Continuum KV TTL 调到 30 秒，高并发压测时全集群排队 TTFT 飙升 6×！
- **现场症状**：团队为了彻底消灭长耗时代码构建（平均 12 秒）带来的 KV 重算，给等待工具的 Agent 设了固定 `TTL = 30s` 钉驻 GPU HBM；结果一上 64 并发压测，虽然重算率降到了 0%，新请求的排队 TTFT 却暴涨到 8 秒，端到端完成时间（JCT）反而更差。
- **排查根因**：64 个并发里有 45 个都在等沙箱，30 秒长 TTL 把 95% 的 GPU HBM 死死占成“闲置停尸房”，剩下 5% 显存连 2 个活跃请求的 Prefill 都塞不下，触发严重队头阻塞！
- **根治方案**：改用 **动态短 TTL（如 2–3 秒兜底微等待）+ 超过 3 秒自动通过 LMCache 异步卸载至 Host Pinned DRAM**，同时把 HBM 水位高于 80% 设为提前触发卸载硬阈值，既免去了重算又把端到端 JCT 压低 **44%**！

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

**预期定量输出对照表（`Qwen2.5-7B-Instruct` FP16 · 单卡 RTX 4090 · `concurrency=16, turns=10, tool_wait=2.0s`）**：

| 实验模式 | Prefix Cache 命中率 | Warm Turn P50 TTFT | Warm Turn P95 TTFT | 端到端多轮总耗时变化 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 关闭 Prefix Cache** | `0.0%` | `~420 ms` | `~680 ms` | 基线（92% 算力浪费在重复 Prefill） |
| **2. 开启缓存 + `bust_timestamp`** | **`0.0%`** (灾难!) | `~430 ms` | `~700 ms` | 头部 1 字节时间戳彻底打废全部缓存 |
| **3. 开启缓存 + `stable` (Append-Only)** | **`85% – 94%`** | **`~55 ms`** (**降 87%**) | **`~95 ms`** (**降 86%**) | Warm Turn 仅算末尾增量，单卡并发容量翻倍 |
| **`kv_lifecycle_advisor` (`S=16K` vs `S=256`)** | — | `16K`: Swap `53 ms` vs Recomp `1,659 ms` | `256`: Swap `12.6 ms` vs Recomp `25.9 ms` | 长上下文强推 DRAM 卸载，超短上下文直接丢弃重算 |

**Agentic Prefix & KV 协同上线前 8 项工程检查清单**：
1. 在 `ContextCompiler` 中写死静态前置、工具列表字典序、`json.dumps(sort_keys=True)` 与动态信息尾置四条铁律；
2. 禁止在长对话中使用每轮 FIFO 滑窗踢最早消息，统一改为高/低双水位锚点周期 Compaction；
3. 超长工具 stdout/stderr 在首次写入轨迹前一次性幂等截断落盘，绝不在后续轮次动态改写历史 Observation；
4. 多副本集群必须部署 Bounded-Load Prefix-Aware 路由（透传 `session_prefix_hash`），并监控全群 `prefix_cache_hit_rate >= 80%`；
5. 根据实测沙箱等待分布与 HBM 水位配置动态有界 **Continuum KV TTL**（防止长 TTL 把 HBM 锁死引发队头阻塞）；
6. 当并发等待 KV 超过单卡 HBM 预算且上下文 $S \ge 2\text{K}$ 时，接入 **LMCache（Pinned DRAM）** 或 **Mooncake（RDMA 池）** 分层卸载；
7. 面向多文档动态拼接 RAG 场景，评估引入 **CacheBlend（HKVD Top-15% 重算）** 替代传统失效的 Prefix Cache；
8. 在 CI 回归测试中固定加入“多轮连续前缀逐字节哈希稳定校验”与“头部篡改敏感度探针”，杜绝业务迭代无意破坏缓存。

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
- [ ] `[L1]` 能定量推导 $T$ 轮 Agent 无前缀缓存时的 $O(T^2\Delta)$ Prefill 计算膨胀系数（如 20 轮浪费 92%+ 算力）
- [ ] `[L1]` 掌握上层 `ContextCompiler` 四条缓存友好契约（静态置顶、工具字典序、动态尾置、Append-Only 与锚点 Compaction）
- [ ] `[L1]` 能说出为什么每轮 FIFO 滑窗裁剪或头部注入动态时间戳会把 Prefix Cache 命中率打成 0%
- [ ] `[L2]` 能对比 vLLM APC（固定 Block Hash）与 SGLang RadixAttention（变长前缀树 `_split_node` + 叶节点 LRU + LPM 调度）的底层差异
- [ ] `[L2]` 能手算任意 GQA 模型在给定上下文长度 $S$ 下的单条 KV 显存占用、PCIe 卸载耗时与 Prefill 重算耗时，准确判断卸 DRAM vs 丢弃重算拐点
- [ ] `[L2]` 理解工具等待期 Continuum Program 级调度与有界 KV Cache TTL 保活如何优化端到端多轮 JCT，以及长 TTL 的队头阻塞陷阱
- [ ] `[L2]` 掌握多实例 Prefix-Aware Routing 的热点成因及 Bounded-Load / 队列长度联合打分防雪崩机制
- [ ] `[L3]` 理解 CacheBlend 如何利用跨层高偏差一致性（浅层 HKVD 探测 + Top-15% 选择性重算 + 层间 I/O 重叠）破解非前缀 RAG 缓存难题
- [ ] `[L3]` 深入对比 LMCache（HBM→DRAM→NVMe 分块异步 Connector）、Mooncake（全局 RDMA KVCache 池 + Early Rejection）与 Parrot（SemanticVariable DAG）
- [ ] `[L3]` 能独立设计并压测集成了上层 `ContextCompiler`、底层 Radix/LMCache 与前缀路由的端到端高并发 Agent 推理架构

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node agentic-prefix-kv` 观察红灯（`TODO`），在 `labs/exercise.py` 实现链式前缀块哈希与 Continuum TTL 保活缓存直到全绿，再用 `--mode bugs` 观察头部时间戳失效与立即驱逐风暴（参考实现见 `labs/solution.py`）。

### Kata 输入/输出验证契约

| 核心验收模块 | 输入契约 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| **链式前缀块哈希匹配器** | Token 序列与固定 `block_size` | 严格依赖 `(parent_hash, block_tokens)`，第 0 块改动后所有后续块哈希 100% 变更失效 |
| **Continuum KV TTL 保活管理器** | 工具停顿会话、HBM 容量上限、`ttl_s` | TTL 窗口内拒绝被常规 LRU 驱逐；超时或高水位告警时按序淘汰释放，显著降低多轮重算率 |
| **故障注入对照（`--mode bugs`）** | 头部时间戳注入 / `TTL=0` 立即驱逐 | 清晰复现 0% 命中雪崩与高频重算退化 |

### Lab 1：单卡多轮 Agent 前缀缓存消融实验
- **执行步骤**：在单张 NVIDIA GPU 上启动 SGLang（或 vLLM 开启 `--enable-prefix-caching`），使用第 3 节脚本配置 `concurrency=16, turns=10, tool_wait_s=2.0`，分别采集 3 组数据：① 关闭 Prefix Caching；② 开启 Prefix Caching + `stable` 模式；③ 开启 Prefix Caching + `bust_timestamp` 模式。同时从 `/metrics` 导出真实 `prefix_cache_hit_rate`。
- **定量验收标准**：② 相比 ① 与 ③ 的 Warm Turn P50/P95 TTFT 下降 **≥ 60%**，`prefix_cache_hit_rate` 稳定在 **≥ 80%**；在 `./labs/prefix_ablation.md` 中完整记录显卡型号、显存水位、三组对照表与因果分析。

### Lab 2：工具等待期 DRAM 卸载（LMCache）与显存超售压测
- **执行步骤**：将并发提升至 GPU KV Cache 显存容量的 **1.5×~2×**（拉长上下文或提高并发使纯 GPU 缓存发生频繁驱逐），对比「纯 GPU Radix/APC」与「挂载 `LMCache` 卸载等待期 KV 至 Host DRAM」两种配置下的 P95 TTFT、驱逐重算率与 PCIe 带宽利用率（`nvidia-smi dmon`）。
- **定量验收标准（口径透明）**：记录清晰硬件环境（GPU 型号、PCIe 代际带宽、并发度与上下文长度），对比「纯 GPU 驱逐重算」vs「LMCache Host DRAM 卸载恢复」下的 P50/P95 TTFT 与重算比例变化，并验证实测 PCIe 搬运耗时与第 2.2 节一阶理论模型的偏差归因（如非 Pinned 拷贝、调度队列等待等）。

### 进阶挑战（Stretch Challenges）

- **`[S1]` 手写简化版 Radix Tree（含 `_split_node` 任意位置裂变与叶节点最小堆 LRU 驱逐）**：用 100 行纯 Python 实现 SGLang `radix_cache.py` 核心机制，插入 20 条共享多分支前缀的 ToT 轨迹，严格断言“任意父节点绝不早于子节点被驱逐”与 `lock_ref > 0` 不可驱逐不变量。
- **`[S2]` 复现 CacheBlend 非前缀融合精度-速度权衡**：在本地用 `Qwen2.5-0.5B` 分别独立预计算 3 段文档的 KV Cache 后拼接，对比 `r = 0%`（直接复用不重算）、`r = 15%`（仅重算第 1 层偏差 Top-15% Token）与 `r = 100%`（全量 Prefill）三档的 TTFT 与输出 Logit 余弦相似度。
- **`[S3]` 双水位锚点 Compaction vs FIFO 滑窗 30 轮缓存命中率仿真**：在本地模拟 30 轮长程 Coding Agent（窗口上限 16K），实测对比每轮 FIFO 滑窗与双水位 Compaction（14K→6K）的总 Prefill Token 消耗差额。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么传统 Round-Robin 负载均衡在多实例 Agent 集群中会重创 TTFT？引入前缀感知路由后，如何防止“热点共享前缀”打爆单台机器？**

<details><summary>参考思路与定量要点</summary>

- **Round-Robin 危害**：$K$ 个推理副本轮询分发时，同一个 Agent 第 $t$ 轮命中第 $t-1$ 轮所在机器的概率仅 $1/K$，全局前缀命中率骤降 $K$ 倍，多轮任务退化为每轮全量重算 Prefill。
- **反热点治理**：不能只看最长前缀匹配，必须引入 **Bounded-Load（负载上界）+ 联合代价函数**。当命中节点的待处理 Prefill Tokens 或 KV 使用率超过阈值（例如全局均值的 1.25× 或 KV >85%）时，路由器强制将请求溢流到轻载节点，并让轻载节点热起第二份前缀副本，实现“冷前缀强亲和、热前缀多副本分摊”。

</details>

2. **`[L1]` 当 Agent 等待代码沙箱执行 3 秒时，请用显存-时间积、PCIe 传输耗时、Prefill 重算耗时三个定量指标，说明何时留 GPU、何时卸 DRAM、何时直接丢弃？**

<details><summary>参考思路与定量要点</summary>

- 先算单条 KV 体积 $M_{\text{kv}} = 2 L n_{\text{kv}} d_h s S$（如 7B FP16 16K 约 0.9 GB）。
- **留 GPU（Pin）**：当集群显存充裕（如 KV 池利用率 <60%）或 $T_{\text{wait}} < 300\text{ ms}$ 时，原地保留零拷贝最优。
- **卸 DRAM（LMCache）**：当显存紧张且 $T_{\text{swap}} = M_{\text{kv}} / B_{\text{pcie}}$（约 40 ms）远小于 $T_{\text{recomp}} = 2 N S / F_{\text{eff}}$（约 1500 ms）时，异步落入 CPU 内存释放 GPU 坑位给其他解码请求，恢复时仅付几十毫秒 PCIe 拷贝成本。
- **丢弃重算**：仅当序列极短（如 $S < 1024$，$T_{\text{recomp}} < 50\text{ ms}$）或 PCIe 通道已被高频换入换出打满、传输排队超过重算时间时，直接丢弃反而降低总体延迟。

</details>

3. **`[L2]` SGLang 的 RadixAttention 相比 vLLM 基于固定 Block Hash 的 APC，在多分支探索与调度层有哪些结构性优势？**

<details><summary>参考思路与定量要点</summary>

- **变长共享与零碎片对齐**：Radix Tree 支持在任意 Token 位置裂变边节点（`_split_node`），不受 `block_size=16` 边界对齐限制，面对 Tree-of-Thought / Best-of-N 频繁在句中分叉的场景利用率更高；且叶节点最小堆 LRU 保证公共祖先前缀永不早于子分支被踢出。
- **调度协同（Cache-Aware Scheduling）**：RadixAttention 配合最长前缀优先（LPM）调度，能把共享前缀的批次聚合在相邻时间片连续执行，显著减少高并发下的缓存抖动（Thrashing），同时辅以防饥饿老化确保冷请求不被饿死。

</details>

4. **`[L2]` 线上监控发现 Prefix Cache Hit Rate 从 88% 突然掉到 12%，但推理引擎版本和并发量都没变，你会按什么顺序排查上层 Agent Harness？**

<details><summary>参考思路与定量要点</summary>

- ① 检查 **System Prompt 头部** 是否被注入了动态字段（当前时间、随机 Request ID、动态检索片段）。
- ② 检查 **Tool Schema 序列化顺序**：JSON 字典键顺序或动态加载的 MCP 工具列表顺序是否每次请求发生变化。
- ③ 检查 **Tokenizer 边界与 Chat Template**：是否在多轮拼接时重新渲染历史消息导致特殊分隔符或空白字符微调，造成第 1 个变更 Token 之后的全部块哈希失效。
- ④ 检查 **滚动裁剪策略**：是否启用了“每轮滑窗丢弃最早 1 条消息”——滑窗会把前缀起点逐轮左移，导致整条历史 Prefix Hash 100% 失效！应改为固定锚点的周期性 Compaction。

</details>

5. **`[L2]` 为什么传统 Prefix Cache 在多文档检索 RAG 场景几乎完全失效？CacheBlend（EuroSys '25 Best Paper）凭什么只重算 15% 的 Token 就能几乎无损恢复精度并提速 2.2×–3.3×？**

<details><summary>参考思路与定量要点</summary>

- **失效根因**：RAG 每次从知识库动态挑出不同组合与顺序的文档块 $[D_A, D_B, D_C]$ 拼接进 Prompt；即便每个文档独立预计算过 KV，拼接后第 2、3 块不仅 RoPE 绝对位置变了，而且它们缺失了对前面文档块的**跨块交叉注意力（Cross-Chunk Attention）**，因此无法直接拼接使用，传统 Prefix Cache 只能从第 2 块起 100% 重算；
- **CacheBlend 的两项核心洞见**：① 实证发现绝大部分 Token 的语义仅依赖块内局部上下文，只有约 **15% 的关键桥接 Token** 对跨块注意力高度敏感，且这批 **HKVD（High KV Deviation）Token 在各层高度重合**——只需在浅层（第 1–2 层）轻算一遍筛出偏差最大的 Top-15% Token，后续所有深层仅重算这 15% Token 并更新 KV；② 将第 $l+1$ 层预存 KV 从 DRAM/SSD 加载的 I/O 严格重叠在第 $l$ 层的 15% 选择性重算计算背后，实现精度近无损与 TTFT 暴降！

</details>

6. **`[L3]` 在多轮工具调用场景下，Continuum 为什么要把调度优化目标从传统的“单轮 TTFT”升维为“Program 级端到端 JCT（Job Completion Time）”？它与 Parrot 的 `SemanticVariable` DAG 调度有什么本质异同？**

<details><summary>参考思路与定量要点</summary>

- **Continuum 的 Program 视角**：多轮 Agent 用户真正关心的是“从下发编程任务到最终 15 轮做完出结果的总时长（JCT）”，而非某 1 轮孤立 TTFT。请求级调度器在工具停顿 3 秒时把热 KV 踢掉看似省了局部显存，却让整条 Program 反复重算、总 JCT 恶化数倍；Continuum 通过 `program_id` 追踪跨轮生命期并用自适应 **KV Cache TTL** 平衡留座收益与 HBM 排队成本；
- **与 Parrot 的异同**：两者都打破了“应用无感底层、底层盲视工作流”的隔墙，但侧重点正交互补——**Continuum** 聚焦于**单条 Agent 跨时间停顿间隙的 KV 生命周期管理（纵向时间轴）**；**Parrot** 聚焦于**多 Agent 并发任务间共享 `SemanticVariable` 前缀的 DAG 拓扑聚合与关键路径优先调度（横向并发图）**，在生产复杂多 Agent 平台中两者可无缝叠加！

</details>

7. **`[Staff]` 跨栈架构设计三连追问：你要为公司 1,000 并发的在线多轮 Coding & Research Agent 平台设计一套 **Agent Harness × 底层推理引擎（32×H100 + 400G IB）** 端到端 KV 协同架构：平均任务 15 轮、单轮上下文从 8K 涨至 32K、每轮含 1 次 1–8 秒的沙箱测试或动态检索 4 段代码文档，目标全任务 JCT 压降 50%+ 且不爆 HBM。请回答三连追问：**
   - **追问 A（上层 `ContextCompiler` 与下层接口契约）**：写出你强制上层所有 Agent 研发团队遵守的 5 条 Prompt 与工具编译硬规范，并说明如果业务方执意每次动态注入 4 段检索文档，如何划分“静态前缀区”与“动态 RAG 区”配合 CacheBlend / Prefix Cache？
   - **追问 B（三级 KV 存储与 Continuum TTL 协同参数）**：32×H100 跑 70B-FP8，单条 24K 上下文 FP8 KV 约 `3.8 GB`，1,000 并发总 KV 高达 `3.8 TB`（远超全群可用 HBM ~1.4 TB！）。设计 **HBM（短 TTL）→ 本机 DRAM（LMCache）→ 跨机 RDMA 池（Mooncake）** 的三级升降级流转与容量账本。
   - **追问 C（网关路由 + 压测验收与回归护栏）**：如何设计带 `program_id` 粘滞与 Bounded-Load 溢流的集群路由？在上线前你会构造哪 4 组自动化消融基准与 Prometheus 监控告警来确保这套复杂系统不会在上线一个月后静默退化？

<details><summary>Staff 级三连参考架构要点</summary>

- **追问 A（上层编译契约 + 动静分区）**：
  - 5 条硬契约：① 静态 System Prompt + 按名字典序且 `sort_keys=True` 序列化的 Tool Schemas 绝对置顶；② 禁止头部注入时间/TraceID/步数（全部追加至末尾最新 User 消息）；③ 严格 Append-Only + 双水位锚点 Compaction（严禁每轮 FIFO 滑窗）；④ 工具超长输出入史前幂等一次性截断；⑤ 客户端请求头透传 `program_id`、`prefix_hash` 与预估工具等待类型；
  - 动态 RAG 分区：将不变的静态仓库索引与多轮历史留在最前端吃满 100% Prefix Cache，将 4 段动态检索文档放在**历史之后、当前提问之前**（避免破坏前面 20K 历史缓存！），且对高频检索文档库启用 **CacheBlend 预计算块 KV + Top-15% 选择性融合**。
- **追问 B（3.8 TB 三级 KV 升降级账本）**：
  - 32×H100（4 机 × 8 卡）：总 HBM `2.56 TB`（扣模型/激活余 `~1.4 TB` 作 L1），每机配 `1–2 TB` 主机 DRAM（全群 `4–8 TB` 作 L2/L3 共享池，轻松装下 3.8 TB 且留 2× 余量！）；
  - **流转策略**：① 工具返回 $< 1.5\text{ s}$ 且本卡 HBM $< 75\%$：靠 **Continuum 短 TTL** 钉驻 L1 HBM 实现 0 ms 极速续跑；② 工具等待 $> 1.5\text{ s}$ 或 HBM 触及 $75\%$ 水位：由 **LMCache/Mooncake** 经异步 Pinned DMA 静默刷入本机 L2 DRAM（3.8 GB / 22 GB/s ≈ 170 ms，远快于 70B 重算 24K 的 ~1.8 s！）立即释放 HBM 坑位；③ 当目标节点满载需跨机调度时，直接借 400G IB RDMA 从原节点 L2 DRAM 池拉取至目标机显存（3.8 GB / 40 GB/s ≈ 95 ms）零重算无缝接管！
- **追问 C（路由 + 四组消融与防退化监控）**：
  - **路由策略**：`program_id` 优先亲和原节点命中 L1/L2；一旦原节点排队水位超 `0.85`，通过 Mooncake 全局元数据路由至同 Pod 最闲节点并触发单边 RDMA 拉取该 Program 的 DRAM KV；
  - **4 组上线消融与常驻告警**：① 关闭缓存基线；② 纯 Prefix Cache（无 TTL/无卸载）；③ Prefix + Continuum TTL + LMCache DRAM；④ 注入头部时间戳负面回归探针；线上紧盯 `prefix_cache_hit_rate (<75% 告警)`、`kv_recompute_ratio (>10% 告警)`、`dram_swap_vs_recomp_ms` 与端到端 `program_jct_p95`，彻底杜绝业务发版静默毁坏缓存！

</details>
