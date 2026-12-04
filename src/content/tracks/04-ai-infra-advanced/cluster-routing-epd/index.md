---
id: cluster-routing-epd
title: 集群路由、LoRA 与 EPD
titleEn: Cluster Routing, LoRA & EPD
stage: 扩展剖析层
stageEn: Scale & Profiling
stageOrder: 3
order: 4
prereqs: [quant-spec-decode]
crossPrereqs: [vllm-sglang-lab]
status: todo
deliverable: 实现 Bounded-Load Prefix-Aware 路由器、Multi-LoRA 批合并计算及多模态 EPD 分离扩缩容规划器
---

# 集群路由、LoRA 与 EPD

> **为什么要学**：单台 GPU 跑通 vLLM/SGLang 只是推理工程的起点；真正面向千万日活用户的生产推理集群，必须在网关与多机编排层攻克三大棘手难题：① **集群级前缀缓存路由**：普通随机轮询会把 80% 的 Prefix Cache 命中率打废成 3%，而盲目追求命中又会把热点机打穿；② **千租户 Multi-LoRA 共池**：不可能为 500 个客户起 500 份 70B 模型副本，必须让异构 LoRA 共享基座同批并行；③ **多模态 EPD 三阶段分离**：高分辨率图文/视频请求里，视觉编码（ViT）与语言 Prefill/Decode 硬件画像截然不同，必须拆成 **Encode / Prefill / Decode** 独立弹性池。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：大规模生产推理集群像一家巨型智能化中央厨房——**Bounded-Load KV 路由器** 优先把老熟客派给记得住他口味的厨师（省去重做前菜），但该厨师队列一满立刻分流防爆单；**Multi-LoRA（S-LoRA / Punica）** 用一锅共享汤底同时满足百位客人的定制口味调料包；**多模态 EPD 分离** 把“切配洗菜（ViT 图像编码）”、“猛火快炒（Prefill）”和“文火慢炖（Decode）”拆到各自最便宜趁手的专职灶台独立扩缩容！
- **生活类比**：
  - **Bounded-Load Prefix-Aware 路由**：Agent 连续问 10 轮且带着同一份 20K 字符系统提示词。如果网关随机派给 16 台机器，每轮都得重算 20K 前缀；把同一前缀导流到缓存命中的 3 号机就能秒出首字，但当全网流量都用同一个热门提示词时，3 号机负载一超过 **85% 警戒线** 就必须硬性切流到空闲机器，绝不把热点机挤崩！
  - **Multi-LoRA 批合并**：500 家企业各自微调了专属 70B 客服模型。为每家各买一套 70B 底座需要 875 张 H100；而把 500 个仅几十 MB 的 LoRA 补丁挂在同一份共享 70B 底座上，**一次大矩阵乘把全班请求一起算完基座**，再各自补加一丁点低秩增量，2 张卡就能轻松服务 500 家企业！
  - **多模态 EPD 三阶段分离**：给 10 张 4K 图做视觉理解时，昂贵的 H100 显存本该留给大模型 KV Cache，让它去跑仅占 2 GB 显存的 ViT 图像编码既杀鸡用牛刀，又会阻塞纯文本请求。把 ViT 拆到廉价显卡组成的 **E 池**，算完只传几 MB 视觉向量给 **P 池**，再把 KV Cache 传给 **D 池**，各自独立按需扩缩容！
- **16 行零依赖可跑玩具**（对比 500 租户独立合并 vs Multi-LoRA 共享显存账 + 演示 Bounded-Load 防热点雪崩）：

```python
# 1. 500 租户 70B-BF16 部署显存账: 独立合并 vs S-LoRA 共享基座 (rank=16, 80层, QKV+O+FFN 约 165 MB/LoRA)
n_tenants, base_gb, lora_gb = 500, 140.0, 0.165
naive_tb = (n_tenants * base_gb) / 1024.0
slora_tb = (base_gb + n_tenants * lora_gb) / 1024.0
print(f"500 租户总权重显存: 独立合并 = {naive_tb:.1f} TB -> Multi-LoRA 共享 = {slora_tb:.2f} TB (狂省 {naive_tb/slora_tb:.0f}x!)")

# 2. Bounded-Load Prefix-Aware 路由防热点过载: 4 台 Worker (容量 10), Worker 0 命中 100% 前缀但快满载
workers = [("w0", 1.0, 9), ("w1", 0.0, 2), ("w2", 0.0, 1), ("w3", 0.0, 3)]  # (id, hit_ratio, active_load)
unbounded = min(workers, key=lambda w: 0.7 * (1 - w[1]) + 0.3 * (w[2] / 10))
healthy = [w for w in workers if w[2] / 10 < 0.85]  # 85% 负载警戒线踢出过载热点机 w0!
bounded = min(healthy, key=lambda w: 0.7 * (1 - w[1]) + 0.3 * (w[2] / 10))
print(f"无界贪心路由 -> {unbounded[0]} (负载 90% 排队雪崩!) | Bounded-Load 路由 -> {bounded[0]} (安全泄洪, 负载 10%!)")
```

- **进入本节前记住这 3 个词**：
  1. **Bounded-Load KV 感知路由**：兼顾最长前缀缓存命中与硬负载上限警戒线，避免热点提示词打崩单节点；
  2. **基座批合并 + SGMV 分段低秩**：不同 LoRA 租户共享一次基座大 GEMM，再用分组低秩内核叠加各自 $\gamma_k (x A_k^\top) B_k^\top$；
  3. **多模态 EPD 三池分离**：将无 KV 的视觉编码（E）从语言 Prefill（P）与 Decode（D）中彻底剥离，异构选卡并独立弹性扩缩容。

### 0.4 初学者高频误区 vs 真实系统（Myth vs Reality）

| 常见直觉误区（Myth） | 真实生产系统物理现实（Reality） | 工程后果与反制铁律 |
| :--- | :--- | :--- |
| **误区 1**：“开启 vLLM/SGLang 单机 Prefix Caching 后，前面挂标准 K8s Service / Envoy Round-Robin 就能自动加速集群。” | 无状态轮询把同一多轮会话均匀打散到 $M$ 台副本，全局缓存命中率直接塌缩为 $\approx 1/M$（16 副本下从 80% 跌成 5%），绝大部分 Prefill 算力全在做无用重算。 | 必须在入口层部署 **KV-Aware Smart Router**（如 Dynamo Router / `llm-d` EPP），订阅各 Worker 轻量级 `BlockHash` 增删事件流，按最长前缀亲和分发。 |
| **误区 2**：“前缀感知路由直接按最长匹配前缀（或 Session Hash）固定粘性路由就行，最简单高效。” | 一旦出现全局爆款 System Prompt（如全网 Agent 共用同一 16K 工具定义），无界粘性路由会把 100% 流量砸向唯一缓存节点，导致队列无限拉长、KV 缓存频繁换出驱逐，引发尾延迟雪崩。 | 必须引入 **Bounded-Load 硬水位红线**（如 $\rho_w < 0.85$）：热点机逼近饱和即自动泄洪到次闲机并自然暖热出第 2、3 份热点前缀副本，实现流量驱动的自平衡水平复制。 |
| **误区 3**：“Multi-LoRA 服务只需在推理前动态 `W0 + scaling * B @ A` 合并权重即可，简单零开销。” | 若同 Batch 16 条请求分属 16 个租户，逐条合并既会瞬间复制 16 份完整大权重爆掉 HBM，又被迫拆成 16 次极低算术强度的 `batch=1` GEMV，吞吐腰斩甚至暴跌 10×。 | 严格使用 **代数分解 + Punica SGMV**：全 Batch 共享 1 次基座大 GEMM（$X W_0^\top$ 吃满 Tensor Core），再按适配器分组调用融合低秩内核叠加增量（额外 FLOPs $<1\%$）。 |
| **误区 4**：“多模态模型已经做了 PD 分离，ViT 顺便留在 P 节点算完就行了，拆出 E 池还要跨网传特征反而更慢。” | 高清图动态切块（AnyRes 10–20 tiles）或长视频帧的 ViT 耗时剧烈波动，绑在昂贵 H100 P 池既闲置 80 GB 大 HBM 又造成纯文本队头阻塞；而 1 张图编码后的视觉 Embedding 仅 ~4.7 MB，400 Gbps RDMA 传输仅需 **0.09 ms**。 | 对图文比例波动大或高分辨率/视频为主的业务，果断拆分 **E（廉价算力卡如 L40S）/ P（高算力卡）/ D（大显存高带宽卡）** 独立弹性伸缩，总集群美元成本直降 25%–45%。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

单机推理引擎（vLLM / SGLang / TensorRT-LLM）已经把单卡显存和带宽吃干抹净，但当你管理几十到上千台推理节点构成的线上集群时，三大全新的**集群级失配**立刻浮出水面：

1. **无状态负载均衡毁灭前缀复用（Stateless LB vs Stateful KV Cache）**：
   - 现代 Agent 与 RAG 请求通常带有 8K–64K 的共享前缀（System Prompt、工具 Schema、知识库段落与多轮对话历史）。
   - 如果入口网关仍用传统 HTTP Round-Robin 或随机负载分发到 $M$ 台副本，同一会话连续两轮命中同一台机器的概率只有 $1/M$——Prefix Caching 形同虚设，**80%+ 的 Prefill 算力全在做无意义重复计算**！
   - 反之，如果只按哈希或最长前缀死绑到单台 Worker，一旦出现爆款系统提示词（所有用户共享同一份 16K 前缀），全集群流量瞬间涌向同一台节点，队列飙高、KV Cache 频繁换出驱逐，引发**缓存抖动与尾延迟雪崩**！
2. **多租户定制化与单卡吞吐的尖锐矛盾**：
   - 行业落地中，金融、法律、代码、客服等成百上千个垂直场景普遍采用“同一基础大模型 + 各自 LoRA 微调权重”模式。
   - 若每个 LoRA 静态合并成独立模型，显存爆炸且长尾冷门租户白白占卡空转；若动态切换权重，同一 Batch 内不同租户被迫拆成串行小 Batch，瞬间跌回 Memory-bound 吞吐腰斩。
3. **多模态工作负载打破传统文本 PD 分离假设**：
   - 面对高分辨率图片（动态切 Tile 如 10–20 个子图）或长视频帧，**Vision Encoder（ViT / SigLIP）** 具有与 LLM 完全不同的物理画像：参数量极小（0.4B–6B）、**完全无 KV Cache**、计算纯密集且耗时随图像数剧烈波动。
   - 若把 Vision Encoder 硬绑在昂贵的 8×H100 Prefill 实例里，纯文本流量会被突发的视频编码任务拖死队头阻塞（Head-of-Line Blocking），同时大显存 HBM 严重闲置。

```mermaid
flowchart LR
    CLIENT["多租户多模态流量<br/>(文本 / 图文 / 视频 / 多 LoRA)"] --> ROUTER["集群智能网关<br/>Bounded-Load Prefix-Aware Router<br/>(全局 KV 索引 + 负载水位上限)"]
    ROUTER -->|"含图片/视频"| E_POOL["E 池: Encode Workers (ViT)<br/>高性价比算力卡, 无 KV, 独立扩缩"]
    E_POOL -->|"传输紧凑视觉 Embedding (MB 级)"| P_POOL["P 池: Prefill Workers<br/>共享基座 GEMM + Multi-LoRA SGMV"]
    ROUTER -->|"纯文本直达"| P_POOL
    P_POOL -->|"NIXL / RDMA 零拷贝传 KV Cache"| D_POOL["D 池: Decode Workers<br/>低抖动高并发 TPOT + Multi-LoRA"]
```

## 2. 核心原理深挖

### 2.1 Bounded-Load Prefix-Aware 路由算法（Dynamo / `llm-d` 核心）

为了同时拿下**高集群 KV 缓存命中率**与**无热点尾延迟稳定**，现代 AI 推理网关（如 NVIDIA Dynamo KV Router、`llm-d` Endpoint Picker `EPP`、SGLang Router）采用两阶段决策：

1. **实时前缀树近似追踪**：每个推理 Worker 在分配或驱逐 KV Block 时，向路由器异步推送轻量级 `BlockHash` 事件流（仅传 64-bit 哈希，几乎零网络开销）；路由器维护全局前缀哈希表，能在微秒级算出到达请求 $q$ 在每个 Worker $w$ 上的最长匹配前缀长度 $L_{\text{match}}(q, w)$。
2. **有界负载过滤 + 联合代价打分**：
   - **第一关 — 硬过载隔离（Bounded-Load Guardrail）**：计算每个 Worker 当前归一化负载水位 $\rho_w = \text{ActiveLoad}(w) / \text{Capacity}(w)$（综合在途队列 Token 数与 KV Cache 占用率）。优先筛选所有处于安全水位内的候选集合 $\mathcal{W}_{\text{ok}} = \{w \mid \rho_w < \theta_{\max}\}$（典型 $\theta_{\max} = 0.85$）；仅当全集群彻底饱和（$\mathcal{W}_{\text{ok}} = \emptyset$）时才降级回全集兜底。
   - **第二关 — 缓存重算与排队延迟联合打分**：在候选集内选择最小化以下目标函数的 Worker：

     $$
     w^* = \arg\min_{w \in \mathcal{W}_{\text{ok}}} \left[\alpha \cdot \left(1 - \frac{L_{\text{match}}(q, w)}{|T_q|}\right) + (1 - \alpha) \cdot \rho_w\right]
     $$

   - **自平衡涌现效应**：当爆款前缀涌入时，前几批请求全部命中并复用 `Worker 0` 的 KV Cache；一旦 `Worker 0` 负载顶到 $\theta_{\max}$，后续请求自动溢出到最闲的 `Worker 1` 并自然在 `Worker 1` 上暖热出第二份前缀副本——热点自动按流量规模水平复制，彻底终结热点雪崩！

### 2.2 Multi-LoRA 高并发服务数学（S-LoRA & Punica SGMV）

假设单个 Continuous Batch 包含 $B$ 条请求，第 $i$ 条请求绑定适配器 $a(i) \in \{1, \dots, K\} \cup \{\text{None}\}$，隐状态激活为 $x_i \in \mathbb{R}^{d_{\text{in}}}$，共享基座权重为 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，适配器 $k$ 的低秩参数为 $A_k \in \mathbb{R}^{r_k \times d_{\text{in}}}$、$B_k \in \mathbb{R}^{d_{\text{out}} \times r_k}$（支持**不同租户拥有不同秩 $r_k$**！），缩放系数 $\gamma_k = \alpha_k / r_k$。

将线性投影 $y_i = x_i \left(W_0 + \gamma_{a(i)} B_{a(i)} A_{a(i)}\right)^\top$ 按分配律拆为**共享主干 + 分段低秩残差**：

$$
Y_{\text{base}} = X W_0^\top \in \mathbb{R}^{B \times d_{\text{out}}}, \qquad y_i = Y_{\text{base}}[i] + \gamma_{a(i)} \cdot \Big(\big(x_i A_{a(i)}^\top\big) B_{a(i)}^\top\Big)
$$

**两项底层系统突破（*Punica* + *S-LoRA*）**：
1. **Punica SGMV（Segmented Gather Matrix-Vector）融合内核**：
   - 主干 $X W_0^\top$ 让全部 $B$ 条不同租户请求**合并为 1 次大矩阵乘**，直接吃满 Tensor Core 并均摊基座权重读取带宽！
   - 残差支路按适配器分组（重排或索引聚集），用单个融合 CUDA Kernel 一次发射完成全部异构秩 $(r_1, r_2, \dots, r_K)$ 的缩维 `shrink`（$x A_k^\top$）与扩维 `expand`（$\cdot B_k^\top$），把成百上千次小 Kernel Launch 开销压缩为 **2 次固定发射**；因为 $r_k \ll d$，残差支路总算力仅占基座的 **$< 1\%$**！
2. **S-LoRA Unified Paging（统一分页池）**：
   - 将 GPU 显存中除去基座权重后的全部剩余空间统一划成定长内存页，**同时服务 KV Cache 页与动态换入的活跃 LoRA 适配器页**，冷门 LoRA 常驻主机大内存按需毫秒级 PCIe 异步预取，单张 A100/H100 即可无缝并发托管 **2,000+ 个独立 LoRA 适配器**！

### 2.3 多模态 EPD（Encode-Prefill-Decode）三阶段分离与成本建模

| 服务阶段 | 核心计算负荷 | 显存画像 | 最优硬件选型 | 扩缩容驱动因子 |
| :--- | :--- | :--- | :--- | :--- |
| **E (Encode)** | ViT / SigLIP / Audio Encoder（纯密集视觉编码） | 极小（1–4 GB，**无 KV Cache**） | 高性价比算力卡（如 L40S / A10 / MIG） | $\lambda \cdot n_{\text{img}}$（每秒总图像/视频帧数） |
| **P (Prefill)** | LLM 首轮并行前向（Compute-bound） | 中等（基座 + 临时激活，产完即传） | 高算力 Tensor Core（H100 / B200） | $\lambda \cdot (L_{\text{text}} + n_{\text{img}} L_{\text{vis}})$ |
| **D (Decode)** | 自回归逐字解码（HBM Bandwidth-bound） | 极大（常驻海量长上下文 KV Cache） | 大显存高带宽（H200 / B200 / H20） | $\lambda \cdot L_{\text{out}}$ 与 TPOT SLA 并发上限 |

**EPD 独立扩缩容配比与省钱定量公式**：
给定目标流量 $\lambda$（req/s）、每请求平均图像数 $n_{\text{img}}$、文本长度 $L_{\text{text}}$、单图展开视觉 Token 数 $L_{\text{vis}}$、平均输出长度 $L_{\text{out}}$，目标安全利用率 $u_{\max}$（如 $0.80$），以及单卡各阶段吞吐能力 $(\mu_E, \mu_P, \mu_D)$ 与单卡小时成本 $(c_E, c_P, c_D)$：

$$
L_P = L_{\text{text}} + n_{\text{img}} L_{\text{vis}}, \qquad N_E = \left\lceil \frac{\lambda n_{\text{img}}}{u_{\max} \mu_E} \right\rceil, \qquad N_P = \left\lceil \frac{\lambda L_P}{u_{\max} \mu_P} \right\rceil, \qquad N_D = \left\lceil \frac{\lambda L_{\text{out}}}{u_{\max} \mu_D} \right\rceil
$$

$$
\text{Cost}_{\text{EPD}} = N_E c_E + N_P c_P + N_D c_D \quad \ll \quad \text{Cost}_{\text{colocated}} = N_{\text{mono}} \cdot c_P
$$

**跨池通信账本为什么“极划算”？**
- **E $\to$ P 传输视觉 Embedding**：1 张高清图编码后约 $256\text{–}576$ 个视觉 Token，BF16（$d=4096$）仅占 $576 \times 4096 \times 2\text{ B} \approx \mathbf{4.7\text{ MB}}$——在 400 Gbps RDMA（$50\text{ GB/s}$）下仅耗时 **$0.09\text{ ms}$**（甚至比传输原始 JPEG 再解码更快，远低于 P $\to$ D 的 KV Cache 传输量）！
- **P $\to$ D 传输 KV Cache**：通过 **NIXL / Mooncake** 异步 RDMA 零拷贝写进 D 节点已预留的 PagedAttention 物理块中，实现跨节点 Prefill 与 Decode 流水重叠。

### 2.4 手算演练（Worked Numerical Walkthrough）：从路由打分到千租户显存与 EPD 美元账本

下面用三组真实集群级数字，从第一性原理逐行算清 **Bounded-Load 路由切换拐点**、**Multi-LoRA 显存与算力税** 与 **多模态 EPD 异构成本账**：

#### 场景 A：Bounded-Load Prefix-Aware 路由逐笔打分推演（4 台 Worker，权重 $\alpha = 0.7$，硬红线 $\theta_{\max} = 0.85$）

假设新到达一条长度为 $|T_q| = 8{,}192$ tokens 的多轮 Agent 请求，集群 4 台节点当前实时状态如下：

| Worker | 当前负载水位 $\rho_w$ | 最长匹配前缀 $L_{\text{match}}$ | 缓存未命中率 $1 - L_{\text{match}}/|T_q|$ | 是否通过 $\rho_w < 0.85$ | 联合代价 $J(w) = 0.7(1-\text{hit}) + 0.3\rho_w$ | 路由命运 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `w0`（爆款热点机） | `0.90` | `8,192`（100% 命中） | `0.00` | **否（触发硬隔离）** | 若无界则为 $0.7\times 0 + 0.3\times 0.90 = \mathbf{0.27}$ | **被 Bounded-Load 踢出首选池**，阻止排队雪崩 |
| `w1`（次热点机） | `0.60` | `6,144`（75% 命中） | `0.25` | **是** | $0.7\times 0.25 + 0.3\times 0.60 = 0.175 + 0.180 = \mathbf{0.355}$ | **当选 $w^*$**（仅重算 2,048 tokens 且队列健康） |
| `w2`（完全冷机） | `0.15` | `0`（0% 命中） | `1.00` | **是** | $0.7\times 1.00 + 0.3\times 0.15 = 0.700 + 0.045 = 0.745$ | 落选（留给 `w1` 也顶到 0.85 后的下一波泄洪） |
| `w3`（半热机） | `0.75` | `4,096`（50% 命中） | `0.50` | **是** | $0.7\times 0.50 + 0.3\times 0.75 = 0.350 + 0.225 = 0.575$ | 落选 |

- **关键洞见**：若无硬阈值 $\theta_{\max}=0.85$，无界打分 $J(\text{w0}) = 0.27 < J(\text{w1}) = 0.355$ 会持续把全网请求灌向已 90% 过载的 `w0`；加入硬阈值后，请求先命中已有 75% 缓存的 `w1`，当 `w1` 也升至 85% 时自动溢流至最闲的 `w2` 并自然在 `w2` 上暖热出第三份热点前缀副本。

#### 场景 B：Multi-LoRA 共享基座的 FLOPs 税与显存账（Llama-3-70B BF16，500 租户，$r=16$）

1. **单层线性投影算力税**：取 `q_proj`（$d_{\text{in}} = d_{\text{out}} = 8{,}192$），单 Token 基座 GEMM 算力为 $2 \times d_{\text{in}} \times d_{\text{out}} = 2 \times 8192^2 = \mathbf{134.2\text{ MFLOPs}}$；LoRA 支路（`shrink` $8192\to 16$ + `expand` $16\to 8192$）算力为 $2 \times (8192 \times 16 + 16 \times 8192) = \mathbf{0.524\text{ MFLOPs}}$，**算力税仅占 $0.524 / 134.2 = \mathbf{0.39\%}$**！
2. **单租户 LoRA 显存大小**：70B 共 $L = 80$ 层，假设覆盖全部 7 个线性投影（Q/K/V/O + Gate/Up/Down，计及 GQA $8\times 128=1024$ 维度与 $d_{\text{ff}}=28{,}672$），单层 $r=16$ 参数量约 $16 \times [(8192+8192) + 2(8192+1024) + (8192+8192) + 3(8192+28672)] \approx 2.62\text{ M}$ 参数；80 层 BF16 总计 $80 \times 2.62\text{M} \times 2\text{ B} \approx \mathbf{419\text{ MB}}$（若仅挂 QKV+O 则约 **165 MB**）。
3. **500 租户集群显存对比**：
   - 独立合并副本：$500 \times 140\text{ GB} = \mathbf{70{,}000\text{ GB}}$（需 ~875 张 H100-80GB 仅存权重）；
   - S-LoRA 共享基座 + CPU 卸载池：GPU 常驻 1 份 70B 底座（140 GB，TP=4 每卡 35 GB）+ 每卡 Unified Paging 预留 8 GB 热 LoRA 槽位（常驻最热 ~80 个 LoRA，其余 420 个常驻 256 GB Host RAM 按 PCIe Gen5 $50\text{ GB/s}$ 毫秒级预取，单个 165 MB 适配器换入仅需 **$3.3\text{ ms}$**），整套集群权重显存需求压缩 **$300\times$ 以上**！

#### 场景 C：多模态 EPD 分离 vs 混部（Colocated）集群美元账本

假设某图文 Agent 平台峰值流量 $\lambda = 40\text{ req/s}$，每请求平均携带 $n_{\text{img}} = 4$ 张高清图（单图展开 $L_{\text{vis}} = 576$ 视觉 tokens）、纯文本提示 $L_{\text{text}} = 1{,}200$ tokens、输出 $L_{\text{out}} = 300$ tokens，安全水位 $u_{\max} = 0.80$：
- 已知异构硬件单卡吞吐与单卡云端小时成本：
  - **E 池（L40S，\$1.2/h）**：ViT 编码吞吐 $\mu_E = 25\text{ img/s}$；
  - **P 池（H100-SXM，\$3.5/h）**：Prefill 吞吐 $\mu_P = 35{,}000\text{ tok/s}$；
  - **D 池（H200/H20 高带宽大显存，\$2.6/h）**：满足 TPOT SLA 的 Decode 吞吐 $\mu_D = 2{,}500\text{ tok/s}$；
- **逐池精确算卡数**：
  1. $L_P = 1200 + 4 \times 576 = \mathbf{3{,}504\text{ tokens/req}}$；总 Prefill 速率 $= 40 \times 3504 = \mathbf{140{,}160\text{ tok/s}}$；
  2. $N_E = \lceil (40 \times 4) / (0.80 \times 25) \rceil = \lceil 160 / 20 \rceil = \mathbf{8\text{ 张 L40S}}$（\$9.6/h）；
  3. $N_P = \lceil 140{,}160 / (0.80 \times 35{,}000) \rceil = \lceil 5.006 \rceil = \mathbf{6\text{ 张 H100}}$（\$21.0/h）；
  4. $N_D = \lceil (40 \times 300) / (0.80 \times 2{,}500) \rceil = \lceil 12{,}000 / 2{,}000 \rceil = \mathbf{6\text{ 张 D 卡}}$（\$15.6/h）；
  5. **EPD 总小时成本** $= 9.6 + 21.0 + 15.6 = \mathbf{\mathrm{USD}\,46.2/\text{h}}$（共 20 张异构卡）；
- **对照组（全 H100 同卡混部）**：同卡既要算 ViT（占 30% 时间片）又要跑 P 与 D，在保证相同 TTFT/TPOT SLA 下单卡有效端到端吞吐折损为 $2.0\text{ req/s}$，需 $N_{\text{mono}} = \lceil 40 / (0.80 \times 2.0) \rceil = 25$ 张 H100，成本 $= 25 \times \mathrm{USD}\,3.5 = \mathbf{\mathrm{USD}\,87.5/\text{h}}$。**EPD 分离直接压降 47.2% 算力成本**，且纯文本突发流量完全不被视频帧阻塞！

### 2.5 选型决策树与临界拐点矩阵（Decision Tree & Scaling Thresholds）

```mermaid
flowchart TD
    START["评估生产推理集群瓶颈形态"] --> Q1{"集群副本数 M >= 4 且共享前缀占比 >= 30%?"}
    Q1 -->|"否 (单机/短单轮问答)"| BASE["普通 Least-Load / P2C 路由即可"]
    Q1 -->|"是 (多轮 Agent / RAG / System Prompt)"| R1["启用 Bounded-Load Prefix-Aware 路由 (Dynamo / llm-d EPP)"]
    R1 --> Q2{"是否服务 >= 10 个共享基座的垂直微调租户?"}
    Q2 -->|"是"| LORA["启用 Multi-LoRA (Punica SGMV + Unified Paging) + 复合键 (adapter_id, block_hash)"]
    Q2 -->|"否"| Q3{"多模态图像/视频请求占比 >= 20% 且分辨率波动大?"}
    LORA --> Q3
    Q3 -->|"是"| EPD["落地 E / P / D 三阶段异构分离 (NIXL 传 Embedding 与 KV)"]
    Q3 -->|"否"| PD{"长上下文 P/D 干扰严峻且节点 >= 8?"}
    PD -->|"是"| PD2["落地 P / D 双阶段分离 + 动态 SLA Planner"]
    PD -->|"否"| CHUNK["保持单实例 Chunked Prefill + Prefix Caching"]
```

| 架构决策维度 | 简单基线方案 | 工业级进阶方案 | 触发升级的定量临界拐点 | 常见翻车信号（告警指标） |
| :--- | :--- | :--- | :--- | :--- |
| **集群入口路由** | K8s Round-Robin / Random | Bounded-Load KV-Aware Router（$\theta_{\max}=0.85$） | 副本数 $M \ge 4$ 且前缀复用率潜力 $\ge 30\%$ | 集群平均 Prefix Hit Rate $< 20\%$ 或单节点 Queue Depth P99 超均值 $3\times$ |
| **多租户定制化** | 每租户独立模型部署或全量权重热切 | Multi-LoRA（SGMV + Unified Paging + Host 预取） | 同基座微调租户数 $K \ge 8$ 或长尾租户 QPS $< 1$ | GPU 显存 70%+ 被冷门模型权重空占，活跃利用率 $< 15\%$ |
| **多模态编排** | ViT + LLM 全部同卡混部（Colocated） | EPD 三阶段异构分离 + 独立 HPA | 多模态占比 $\ge 20\%$，或单请求图像 $\ge 4$ 张 / 视频流 | 纯文本请求 TTFT P99 因偶发大图请求毛刺飙升 $> 2\times$ |
| **前缀路由同步面** | 全量定期拉取各 Worker KV 树 | 异步增量 `BlockHash` 事件广播 + 周期对账 | 集群节点 $> 16$ 且每秒 Block 分配/驱逐 $> 10^4$ | 路由表视图过期导致“预测命中 90%、实际命中 15%”的幽灵未命中 |

### 2.6 生产事故与排障手册（Production War Stories & Debugging Playbook）

#### 事故 1：Multi-LoRA × Prefix Caching 跨租户“静默串味”（严重 P0 数据/质量事故）
- **故障现象**：某 SaaS 客服平台同时开启 vLLM Multi-LoRA 与 Automatic Prefix Caching 后，医疗租户的工单回答偶尔突然冒出法律租户的免责条款，且无任何报错日志、HTTP 200 一切正常。
- **第一性原理根因**：两家租户复用了同一份通用多轮对话外框模板（相同的前 2,048 个 System Prompt tokens）。由于自研旧版分支的 Prefix Cache Key 只按 `(parent_hash, token_block_ids)` 计算，**漏掉了 `adapter_id`（以及 LoRA 版本哈希）**！医疗租户直接命中并复用了法律 LoRA 刚刚算完的 K/V 矩阵（已被法律 LoRA 的 $A_k, B_k$ 扭转过空间），引发致命的跨租户隐状态污染。
- **排障定位与永久修复**：
  1. 在隔离测试环境用相同 Prompt 分别带 `adapter=A` 与 `adapter=B` 连续请求，抓取第 1 层 `K_cache` 张量做 Diff 或检查 `prefix_cache_hits` 计数器是否异常从 0 跳到 1；
  2. 强制将 Prefix Cache Key 升级为 **`(base_model_rev, adapter_id, adapter_sha256, parent_block_hash, token_ids)`**，同时将路由器全局前缀索引表的键也加上 `adapter_id` 前缀隔离；
  3. 纳入发布前自动化回归测试（Multi-Tenant Isolation Canary）：不同 `adapter_id` 发完全相同文本，断言跨租户缓存命中数必须严格为 `0`。

#### 事故 2：爆款 Agent 模板上线引发的无界 KV 路由“单机自杀雪崩”
- **故障现象**：大促上线一款全民使用的 24K 长前缀 Coding Agent 模板后，32 台 H100 推理集群中有 30 台 GPU 利用率仅 5%，而 `worker-07` 的 TTFT P99 从 180 ms 飙升到 19 秒并最终触发 KV Cache 抢占抖动（Preemption Storm）与健康检查超时重启，重启后流量瞬间砸穿 `worker-12` 形成多米诺骨牌雪崩。
- **第一性原理根因**：网关只配置了“最大化 Prefix Overlap Score”，未开启 Bounded-Load 硬水位上限。首条请求落在 `worker-07` 后，该节点成为全网唯一拥有 24K 前缀的节点，后续每秒 200 条请求全被无脑导流至 `worker-07`，排队超载后旧请求的 KV Block 又不断被新请求挤出（Cache Thrashing），导致不仅排队爆炸，连缓存命中率都跌回 0%！
- **排障定位与永久修复**：
  1. 监控大盘对比 `max(worker_kv_usage) / avg(worker_kv_usage)`（健康应 $< 1.3$，事故时高达 $12\times$）及 `num_preemptions_total` 突刺；
  2. 在网关启用双保险：① **硬水位过滤**（`kv_cache_usage < 0.85` 且 `waiting_queue_tokens < threshold`）；② **热点主动复制阈值**（当某前缀哈希 10 秒内 QPS 超过单节点饱和容量 60% 时，允许按一致性哈希环前 $k$ 个副本分流，主动把热点前缀暖热成多副本）；
  3. 在 Kata `cluster-routing-epd --mode bugs` 中复现并验证该保护机制。

#### 事故 3：E 池与 P 池跨网视觉 Embedding 序列化退化导致 TTFT 飙高 400 ms
- **故障现象**：上线多模态 EPD 三阶段分离后，GPU 成本如期下降 40%，但多图请求（8 张图）的 TTFT P99 反而比混部慢了 420 ms，且 E 池与 P 池 GPU 利用率双双偏低。
- **第一性原理根因**：研发用普通 HTTP/JSON + Base64（甚至 FP32 未压缩序列化）把 8 张图的视觉特征（$8 \times 576 \times 4096 \times 4\text{ B} \approx 75\text{ MB}$ 原始张量，经 Base64 膨胀至 100 MB+）经由中心网关中转再发给 P 池，光 CPU 序列化/反序列化 + 两次 TCP 拷贝就烧掉 400 ms，彻底抵消了 EPD 的物理红利。
- **排障定位与永久修复**：
  1. 用全链路 Trace（`e_infer_ms`、`e_serialize_ms`、`e2p_transfer_ms`、`p_prefill_ms`）一眼定位耗时全卡在传输与序列化阶段；
  2. 改为 **数据面旁路零拷贝（Control/Data Plane Split）**：控制面只传轻量化元数据句柄（RDMA 地址 / NIXL Memory Descriptor 或共享对象键），数据面直接由 E 节点 GPU 显存以 BF16 原始二进制（仅 37.7 MB）经 **NIXL / GPUDirect RDMA** 异步直写 P 节点预留缓冲区，传输耗时从 420 ms 压回 **< 1.2 ms**！

## 3. 工程实战与最小可运行代码

下面这段纯 CPU PyTorch 脚本展示了 **Multi-LoRA 异构批合并计算**（同一个 Batch 混合了 `r=4`、`r=16` 以及无 LoRA 的纯基座请求），并严格验证其与“为每条请求独立合并权重 $W_0 + \gamma B A$”在数学上逐位等价：

```python
# save as: multi_lora_sgmv_demo.py
import torch


def batched_multi_lora(x: torch.Tensor, w0: torch.Tensor, aids: list[str | None], adapters: dict) -> torch.Tensor:
    # 1. 全 Batch 一次性共享基座 GEMM (零权重合并拷贝!)
    out = x @ w0.T
    # 2. 按适配器分组执行低秩增量 (SGMV 语义: 支持异构 rank 与 None 混合!)
    groups: dict[str, list[int]] = {}
    for i, aid in enumerate(aids):
        if aid is not None:
            groups.setdefault(aid, []).append(i)
    for aid, idxs in groups.items():
        ad = adapters[aid]
        xi = x[idxs]  # [b_k, d_in]
        delta = (xi @ ad["A"].T) @ ad["B"].T
        out[idxs] = out[idxs] + ad["scaling"] * delta
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    B, d_in, d_out = 6, 64, 48
    x = torch.randn(B, d_in)
    w0 = torch.randn(d_out, d_in) * 0.1
    adapters = {
        "legal_r4":  {"A": torch.randn(4, d_in) * 0.1,  "B": torch.randn(d_out, 4) * 0.1,  "scaling": 2.0},
        "coder_r16": {"A": torch.randn(16, d_in) * 0.1, "B": torch.randn(d_out, 16) * 0.1, "scaling": 1.0},
    }
    aids = ["legal_r4", None, "coder_r16", "legal_r4", "coder_r16", None]

    y_batched = batched_multi_lora(x, w0, aids, adapters)

    # 对照组: 逐条请求显式合并权重 (W0 + scaling * B @ A)
    y_ref = []
    for i, aid in enumerate(aids):
        w_eff = w0 if aid is None else w0 + adapters[aid]["scaling"] * (adapters[aid]["B"] @ adapters[aid]["A"])
        y_ref.append(x[i] @ w_eff.T)
    y_ref = torch.stack(y_ref, dim=0)
    print(f"Multi-LoRA 异构批合并 vs 逐条合并最大误差 = {(y_batched - y_ref).abs().max().item():.2e} (严格等价!)")
```

### 从示范对话得到第一份 LoRA 权重

上面的服务假定每个租户已有一份适配器。现在从一条客服记录反推它的来历。用户说「查订单 17」，助手的目标回复是「查订单」。监督微调（SFT）定义模型要模仿的输出，LoRA 则把可训练的权重变化限制为两个小矩阵的乘积。对线性层，输出为 `Wx + (α/r) B(Ax)`。冻结原来的 W，随机初始化 A、把 B 初始化为零，第一步前模型行为与基座相同。

假设套用模板后的词元依次为「用户、查、订单、17、助手、查订单、结束」，并且这项任务只训练助手回复。交给会在内部右移标签的因果语言模型时，等长的 labels 为 `[-100,-100,-100,-100,-100,查订单,结束]`（实际传词元编号）。前五个位置保留在输入里，为预测提供条件；损失来自后两个目标。检查助手标记处的输出是否预测「查订单」，最后一个回答词是否预测「结束」。把输入也遮掉会丢失用户问题，把标签再移一次会错一位。

**动手训练与交付。** 选一份本地已有的对话基座，固定权重和 tokenizer 的版本。将历史工单分成训练、留出两组，保留原始工单号。每条训练记录写成包含 user 与 assistant 的 `messages`。用 TRL 的 `SFTTrainer` 配合 PEFT 的 `LoraConfig`，在有 `q_proj/v_proj` 的模型上先只训练这两个投影的适配器。使用 `assistant_only_loss=True` 时，模板须提供助手位置掩码。训练前打印一条样本的词元、标签和可训练参数名。若助手正文全被屏蔽，先修模板。

训练后用 `save_pretrained` 保存适配器，记录基座版本、模板、目标层和秩。用同版本基座单独重载适配器。在相同留出题上比较「原基座、微调后、重载后」三列的工具选择正确数。后两者用同一输入和解码配置核对首步候选概率。若训练题成绩上升而留出题下降，应报告这个结果；重载对齐只说明交付正确。参阅 [TRL 监督微调](https://huggingface.co/docs/trl/en/sft_trainer) 和 [PEFT LoRA](https://huggingface.co/docs/peft/en/developer_guides/lora)。

### CPU 实验 · 从样本训练到重载适配器

用「查订单」与「发起退款」两个工具当助手的全部输出词表，先用单步预测看清参数变化。这里的冻结基座是一层演示用线性映射，输入只保留「订单」「退款」两个特征。留出问法检验的是这个受控任务，不能据此推断真实客服效果。

```python
import io
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(7)
tools = ["查订单", "发起退款"]
def features(text):
    return [float(word in text) for word in ("订单", "退款")]

chats = [("看订单进度", "查订单"), ("这笔钱要退款", "发起退款")]
x = torch.tensor([features(question) for question, _ in chats])
labels = torch.tensor([tools.index(answer) for _, answer in chats])
held = torch.tensor([features("我的订单呢"), features("请帮我退款")])
base = nn.Linear(2, 2, bias=False).requires_grad_(False)
with torch.no_grad():
    base.weight.zero_()  # 基座给两个工具相同分数
adapter = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Linear(1, 2, bias=False))
nn.init.zeros_(adapter[1].weight)
opt = torch.optim.Adam(adapter.parameters(), lr=0.05)
for step in range(80):
    logits = base(x) + adapter(x)  # 秩为 1，α/r = 1
    loss = F.cross_entropy(logits, labels)
    opt.zero_grad()
    loss.backward()
    opt.step()

artifact = io.BytesIO()
torch.save(adapter.state_dict(), artifact)
artifact.seek(0)
restored = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Linear(1, 2, bias=False))
restored.load_state_dict(torch.load(artifact, weights_only=True))
with torch.no_grad():
    tuned = base(held) + adapter(held)
    loaded = base(held) + restored(held)
    torch.testing.assert_close(tuned, loaded)
    print("基座、微调、重载的正确数（共两题）",
          *[(scores.argmax(-1) == labels).sum().item() for scores in (base(held), tuned, loaded)])
```

把留出题「请帮我退款」换成「请帮我退钱」，重新预测。两个输入特征都为零时，模型收不到区分请求的信号。这个反例说明，成功重载权重、在熟悉措辞上答对、能处理新措辞，是三件需要分别验证的事。

### 本节实验预期定量输出对照表

| 运行脚本 / 实验环节 | 关键观察指标 | 健康参考值 | 异常信号与排查指向 |
| :--- | :--- | :--- | :--- |
| `0` 节玩具脚本 | 500 租户 70B 显存压缩倍数 + 泄洪目标节点 | `68.4 TB -> 0.22 TB (315x)`；Bounded-Load 路由选 `w2`（10% 负载） | 若无界路由选 `w0`（90% 负载）说明未加硬水位门槛 |
| `multi_lora_sgmv_demo.py` | 异构秩批合并 (`r=4`/`r=16`/`None`) vs 逐条合并最大误差 | `< 1e-6`（FP32 数值严格等价） | 若误差 $> 10^{-4}$，检查 `scaling = alpha / r` 或转置方向 `A.T / B.T` |
| CPU LoRA 微调与重载实验 | 基座 / 微调后 / 重载后留出集正确数 + `assert_close` | `0 2 2` 且 `tuned` 与 `loaded` 逐位一致 | 若微调正确但重载退化，说明状态字典键名或 `scaling` 未持久化 |
| 反例压力测试（「退钱」） | 未登录特征输入下的预测结果 | 暴露特征覆覆盖盲区（两个工具打分仍相等） | 提醒生产上线必须同步核对“权重交付对齐 + 分布外泛化”两条防线 |

### 工程落地 8 项上线前核对清单（Checklist）

1. **硬负载红线已激活**：网关路由配置了显式 `max_load_ratio`（建议 0.80–0.85）及全饱和兜底路径，杜绝 `candidates == []` 空指针崩溃；
2. **多租户前缀键隔离**：引擎与路由器双方均将 `(adapter_id, adapter_version)` 混入 Prefix Block Hash，并通过跨租户零串味单测；
3. **LoRA 秩异构与空适配器兼容**：验证同一 Batch 同时包含纯基座请求（`adapter=None`）与不同秩（`r=4/8/16/64`）时 SGMV 数值误差 $< 10^{-5}$；
4. **冷门 LoRA 异步预取水位**：配置 Unified Paging 热池容量与 Host RAM LRU 淘汰策略，监控 PCIe 换入延迟 P99 $< 10\text{ ms}$；
5. **E→P 旁路零拷贝传输**：多模态视觉 Embedding 走 BF16 裸张量 + NIXL/RDMA 传输，严禁经过 JSON/Base64 控制面网关中转；
6. **EPD 独立 HPA 指标解耦**：E 池按 `images_per_sec` 扩缩、P 池按 `prefill_tokens_per_sec / TTFT` 扩缩、D 池按 `kv_usage / ITL` 扩缩，互不干扰；
7. **路由状态对账与防过期**：Worker 重启或抢占驱逐大量 KV Block 时主动推送全量 Epoch 同步包，防止网关缓存视图漂移；
8. **交付契约固化**：每份上线 LoRA 工件绑定 `base_model_sha`、`chat_template_hash`、`target_modules`、`lora_alpha/r` 清单，防止静默错配。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`ai-dynamo/dynamo`**、**`llm-d/llm-d`**、**`NVIDIA/TensorRT-LLM`**、**`vLLM / SGLang`** 以及三大奠基系统论文（**Punica**、**S-LoRA**、**DistServe / EPD**）放进同一个“大规模生产推理集群”坐标系，可以看到三层解耦正沿同一条第一性原理合流：

1. **集群数据局部性 vs 负载均衡的帕累托前沿（Stateful Routing）**：传统 Web 网关假设后端完全无状态，而现代 LLM 推理后端是高度有状态的（TB 级分布式前缀 KV Cache + 活跃 LoRA 权重页）。将全局前缀树近似视图上移到路由层、并施加 **Bounded-Load 硬负载护栏**，才能在不牺牲尾延迟的前提下守住 70%–90% 的集群前缀复用率。
2. **计算共池与存储分页的多租户经济性（Multi-LoRA）**：通过线性代数分配律提取全 Batch 共享基座 GEMM（$X W_0^\top$）吃满 Tensor Core，再用 SGMV 分组内核叠加 $<1\%$ 算力的低秩残差，同时用 Unified Paging 抹平 KV Cache 与动态 LoRA 权重之间的显存墙——让 GPU 从“一机一模型”跃迁为“一池千租户”。
3. **物理瓶颈驱动的流水线拆池（PD → EPD）**：只要不同子阶段的**算术强度、显存容量需求与最优芯片性价比曲线**显著分离，强行同卡混部就会付出双倍队头阻塞与算力错配税。从文本 P/D 分离进一步拆出无 KV 的视觉编码 E 池，再用 NIXL/RDMA 零拷贝总线拼接，是万卡多模态推理数据中心的终局形态。

### 4.2 标杆开源推理编排栈深度拆解

1. **`ai-dynamo/dynamo`（NVIDIA Dynamo 分布式数据中心推理操作系统）**：
   - **核心组件架构**：
     - **KV-Aware Smart Router（Rust 高性能路由层）**：订阅全集群各推理 Worker 广播的 KV Block 增删事件，在内部维护近似全局前缀树，以微秒级延迟计算 `overlap_score` 与 Worker 排队负荷实现集群级前缀亲和与过载泄洪；
     - **NIXL（NVIDIA Inference Transfer Library）**：统一的异构零拷贝异步传输后端，屏蔽 InfiniBand GPUDirect RDMA、RoCEv2、NVLink、主机内存与 NVMe SSD 差异，成为 **E$\to$P 视觉特征传输入口** 与 **P$\to$D KV Cache 卸载/搬运** 的高速总线；
     - **SLA-Driven Planner**：基于实时监控的 TTFT / ITL 指标，自动动态增减 P 池与 D 池副本配比，应对白天短问答与夜间长文本 Agent 的流量潮汐切换！
   - **工程取舍**：强绑定高性能互联（IB/RoCE/NVLink）与 Rust 控制面以换取极致数据中心吞吐；在中小规模 K8s 集群落地时，往往与 `llm-d` 的云原生抽象互补或协同。

2. **`llm-d/llm-d`（云原生 Kubernetes 分布式 LLM 推理标准栈）**：
   - **核心路径与架构**：深度构建在 **Kubernetes Gateway API Inference Extension** 之上，以可插拔的 **EPP（Endpoint Picker）** 取代传统无状态负载均衡器——通过 `Filter`（硬水位/LoRA 驻留/健康过滤）+ `Scorer`（Prefix-Cache 亲和打分、KV 显存水位打分、队列深度打分、Multi-LoRA 局部性打分）管线，优雅地在 K8s 原生生态内落地前缀感知路由、Multi-LoRA 路由与基于 NIXL 的 PD/EPD 分离部署！
   - **工程取舍**：EPP 插件化设计极易融合企业内部多租户鉴权、QoS 优先级与 LoRA 亲和打分，但插件链路每增一跳都会影响网关侧微秒级决策延迟，需严控热路径内存分配与锁竞争。

3. **`NVIDIA/TensorRT-LLM` & `vLLM` / `SGLang`（底层多 LoRA 与分离执行引擎）**：
   - **TensorRT-LLM Disaggregated Serving & Multi-LoRA**：内置 `LoraManager` 动态页式缓存与高性能 `SGMV/BGMV` 分段 GEMM 核，并与 Blackwell FP4/FP8 引擎无缝衔接，支持跨节点 Context（Prefill）与 Generation（Decode）分离部署；
   - **vLLM (`vllm/lora/punica_wrapper/`)**：开源社区最成熟的 Multi-LoRA 实现，通过 `PunicaWrapperGPU` 封装 Triton/CUDA SGMV/BGMV 内核，并支持在 Continuous Batching 中与 Chunked Prefill、Prefix Caching 协同工作（注意：Prefix Cache Key 必须同时包含 **`(adapter_id, token_block_hash)`**，防止不同租户 LoRA 互相复用错误的 KV Cache！）。

### 4.3 核心论文精要与复现桥梁

1. ***S-LoRA: Serving Thousands of Concurrent LoRA Adapters*（Sheng et al., MLSys 2024，`arXiv:2311.03285`）**
   - **核心问题**：传统框架将 KV Cache 与动态 LoRA 权重各自划分固定显存池，造成严重外部碎片，单卡最多仅能常驻十余个适配器。
   - **核心机制**：提出 **Unified Paging**（将不同秩的 LoRA 权重矩阵按固定页宽切分，与 KV Cache 共享同一套 GPU 统一分页内存池）及定制的异构秩批处理 CUDA 内核（MBGMM / MBGMV），结合 Host RAM 异步预取实现千级并发适配器调度。
   - **定量洞察与本地复现桥梁**：单卡 A100/H100 可无缝托管 **2,000+ 并发 LoRA**，高并发吞吐较 HuggingFace PEFT 提升高达 **$30\times$**，较静态切池版 vLLM 提升 up to **$4\times$**。可结合本节 Kata 的 `batched_multi_lora_forward` 与显存账本脚本复现异构秩批合并等价性与千租户显存压缩收益。
2. ***Punica: Multi-Tenant LoRA Serving*（Chen et al., MLSys 2024，`arXiv:2310.18547`）**
   - **核心问题**：多租户请求混合在同一 Batch 中时，逐条合并权重会打碎基座 GEMM，导致计算效率跌回内存带宽受限态。
   - **核心机制**：设计 **SGMV（Segmented Gather Matrix-Vector）** 融合内核，使所有租户请求共享一次基座大 GEMM，再用 2 次固定内核发射完成全 Batch 分段低秩缩维/扩维叠加；并配套提出“将同租户请求向同一副本聚拢”的 LoRA-Aware 集群调度思想。
   - **定量洞察与本地复现桥梁**：在多租户混合流量下吞吐提升 **$12\times$** 且低秩支路延迟税 $<5\%$；直接对照本节 `multi_lora_sgmv_demo.py` 分组张量运算即可直观验证其代数分解。
3. ***DistServe*（Zhong et al., OSDI 2024，`arXiv:2401.09670`）与 *Multimodal EPD Disaggregation*（2025 前沿演进）**
   - **核心问题**：把计算画像迥异的阶段强行绑在同一套 GPU 副本里，导致高 TTFT 与低 ITL 目标相互掣肘、硬件性价比严重失配。
   - **核心机制**：按 Goodput（同时满足 TTFT 与 TPOT SLA 的有效请求率）最大化目标，将系统拆分为独立并行策略与独立扩缩容的 P/D 乃至多模态 E/P/D 池，以极低传输税的 RDMA 总线传递中间视觉特征与 KV Cache。
   - **定量洞察与本地复现桥梁**：同等成本下 Goodput 提升 **$2.0\times\text{–}4.5\times$**；在下方 Kata 中实现 `plan_epd_cluster_sizing` 即可精确推演不同图文比例下的 $N_E : N_P : N_D$ 配比与美元成本拐点。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `ai-dynamo/dynamo` | Rust KV-Aware Smart Router、NIXL 零拷贝 RDMA KV/Embedding 传输、SLA-Driven Planner | [GitHub: ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) |
| 标杆源码 | `llm-d/llm-d` | K8s Gateway Inference Extension `EPP` 插件打分路由、Multi-LoRA 亲和与分离编排 | [GitHub: llm-d/llm-d](https://github.com/llm-d/llm-d) |
| 标杆源码 | `NVIDIA/TensorRT-LLM` · `vllm-project/vllm` | Disaggregated Serving、Punica SGMV/BGMV 多 LoRA 批合并与带 `adapter_id` 的 Prefix Key | [GitHub: NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) |
| 核心论文 | **S-LoRA** (MLSys '24) · **Punica** (MLSys '24) · **DistServe** (OSDI '24) | Unified Paging、SGMV 异构低秩融合内核、解耦阶段与独立弹性扩缩容 | [arXiv:2311.03285](https://arxiv.org/abs/2311.03285) · [arXiv:2310.18547](https://arxiv.org/abs/2310.18547) · [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) |
| 跨节点衔接 | 上下游关联专题 | 单机 vLLM/SGLang 压测、Chunked Prefill/PD 分离与 Agentic Prefix 协同设计 | [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/) · [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/) · [quant-spec-decode](/notes/04-ai-infra-advanced/quant-spec-decode/) |

## 5. 知识掌握清单
- [ ] `[L1]` 能定量说明传统 Round-Robin 路由为何会让 $M$ 节点集群的 Prefix Cache 命中率跌至 $1/M$，而无界贪心路由为何会引发热点雪崩
- [ ] `[L1]` 能写出 Multi-LoRA 共享基座批合并公式 $X W_0^\top + \gamma_k (x A_k^\top) B_k^\top$，并核算 500 租户 70B 服务的显存压缩倍数与 $<1\%$ 算力税
- [ ] `[L1]` 能说清多模态推理从 PD 分离演进为 EPD 三阶段分离的物理原因，并列出 E/P/D 三池各自的硬件选型画像
- [ ] `[L2]` 能设计 Bounded-Load Prefix-Aware 路由器的双层逻辑（硬负载水位过滤 $\rho_w < \theta_{\max}$ + 前缀重算/负载加权打分 + 全饱和兜底）
- [ ] `[L2]` 能解释 Punica SGMV 内核如何支持异构秩（如 `r=4`、`r=16` 与 `None` 同批）以及 S-LoRA Unified Paging 如何消除显存碎片
- [ ] `[L2]` 能指出 Multi-LoRA 与 Prefix Caching 共存时，KV Block Hash 必须混入 `(adapter_id, adapter_version)` 以杜绝跨租户串味 Bug
- [ ] `[L2]` 能根据流量模型 $(\lambda, n_{\text{img}}, L_{\text{text}}, L_{\text{vis}}, L_{\text{out}})$ 精确核算 $N_E : N_P : N_D$ 独立副本配比与每小时美元成本降幅
- [ ] `[L2]` 能区分 LoRA 权重重载对齐、熟悉措辞准确率与未见措辞泛化三类独立验证目标，并在 SFT 中正确构造仅含助手回复的 `-100` 标签掩码
- [ ] `[L3]` 能对比 NVIDIA Dynamo（Rust Router + NIXL + SLA Planner）与 `llm-d`（K8s Gateway Inference Extension EPP）的架构分工与适用边界
- [ ] `[L3]` 能在生产中排查“热点前缀打穿单机引发 Preemption Storm”与“E→P 视觉特征经控制面序列化退化”两类典型集群事故

## 6. 红灯驱动动手 Kata
> **TDD Kata 快速入口**：
> 1. 先看红灯：`python scripts/run-labs.py --node cluster-routing-epd --mode exercise`
> 2. 补全 `./labs/exercise.py` 中的 3 个核心模块：`route_prefix_aware_bounded`、`batched_multi_lora_forward`、`plan_epd_cluster_sizing`
> 3. 验证绿灯：`python scripts/run-labs.py --node cluster-routing-epd`
> 4. 故障注入演练：`python scripts/run-labs.py --node cluster-routing-epd --mode bugs`（复现无界前缀路由把 20 条热点流量全砸向 1 台 Worker 导致雪崩，以及 500 租户独立合并权重引发 70 TB 显存灾难）
> 5. 核对参考答案：`python scripts/run-labs.py --node cluster-routing-epd --mode solution`

### Kata 验收契约表（Contract Matrix）

| 模块函数 | 核心输入契约 | 必须满足的不变量与验收指标 | 故障模式对照（`--mode bugs`） |
| :--- | :--- | :--- | :--- |
| `route_prefix_aware_bounded` | 请求前缀长度、各 Worker `(match_len, load_ratio)`、权重 $\alpha$、红线 $\theta_{\max}$ | 严格踢出 $\rho_w \ge \theta_{\max}$ 过载机；全集群饱和时自动回退全集不抛异常；按加权代价选最小节点 | 无界贪心把 20 笔热点全砸向满载热点机引发雪崩 |
| `batched_multi_lora_forward` | `x [B, d_in]`、共享 `w0`、混合 `adapter_ids`（含 `None` 与异构 rank） | 仅做 1 次基座大 GEMM + 分组低秩残差，与逐条合并权重最大绝对误差 `< 1e-5` | 逐条显式合并复制海量权重引发 OOM 与算术强度崩塌 |
| `plan_epd_cluster_sizing` | $(\lambda, n_{\text{img}}, L_{\text{text}}, L_{\text{vis}}, L_{\text{out}}, u_{\max})$ 与各池单卡吞吐/成本 | 精确向上取整算出 $N_E, N_P, N_D$ 及总成本，且无图像（$n_{\text{img}}=0$）时 $N_E = 0$ 零浪费 | 混部按峰值盲配昂贵同构卡导致成本飙升 40%+ |

### 进阶挑战任务（Stretch Challenges）

- **`[S1]` LoRA 亲和 × 前缀亲和双维路由器**：在 `route_prefix_aware_bounded` 中新增第三项代价 $\beta \cdot \mathbb{I}[\text{adapter}_q \notin \text{HotLoRA}(w)]$（本地无该 LoRA 需付 PCIe 换入税），仿真 200 租户 Zipf 分布流量下“纯前缀路由” vs “前缀+LoRA 联合路由”的 P99 首字延迟差异。
- **`[S2]` 动态潮汐流量下的 EPD 自动扩缩容仿真**：构造 24 小时潮汐曲线（白天短文本高并发、晚间多图视频审核高峰），模拟冷启动拉起延迟（E 池 15 s vs P/D 池 90 s 加载权重），设计滞回扩缩容策略防止副本震荡。
- **`[S3]` Multi-LoRA 跨租户缓存隔离 fuzz 审计**：写一套 50 组同前缀异 `adapter_id` 测试夹具，验证你的前缀哈希索引在热切换 LoRA 版本（`v1 -> v2`）瞬间能否实现 100% 零串味隔离。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 在多副本集群上部署 Prefix Caching 时，为什么既不能用普通 Round-Robin，也不能用纯粹的“永远选最长前缀匹配节点”？Bounded-Load 路由器怎样优雅化解这对矛盾？**

<details><summary>参考思路与关键要点</summary>

- **Round-Robin 的硬伤**：把同一多轮会话/系统提示词打散到 $M$ 台副本，全局缓存命中率暴跌为 $1/M$，白白重复计算海量长前缀 Prefill；
- **无界最长前缀匹配的硬伤**：热门共享前缀（如爆款 Agent 系统提示词）会把全集群流量集中砸向唯一缓存了该前缀的节点，造成该机队列无限拉长、KV Cache 被迫频繁换出，引发严重尾延迟雪崩甚至 OOM；
- **Bounded-Load 解法**：先用硬阈值（如 `load_ratio < 0.85`）把濒临过载的节点踢出首选池，再在健康节点中按 $\alpha(1 - \text{match\_ratio}) + (1-\alpha)\text{load\_ratio}$ 打分；热点机一旦满载，多余请求自动溢流到次闲节点并自然生成第二份缓存副本，兼得高命中与均衡尾延迟。

</details>

2. **`[L1]` 为什么 Multi-LoRA 宁愿多算两次小矩阵乘 $(x A_k^\top) B_k^\top$，也不愿意在每条请求到来前直接把 $W_0 + \gamma_k B_k A_k$ 合并成完整矩阵再算？**

<details><summary>参考思路与关键要点</summary>

- **动态合并会把全批打碎成串行小 Batch**：一旦同一 Batch 内有 16 个不同租户的请求，若各自合并成 16 份完整大权重矩阵 $W^{(k)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，既会瞬间爆掉显存（复制 16 份基座矩阵！），又被迫退化为 16 次极低算术强度的 `batch=1` 内存受限 GEMV；
- **代数分解的绝妙红利**：把基座算子提取公因式合并成 **1 次全 Batch 大 GEMM** $X W_0^\top$（吃满 Tensor Core、只读 1 遍基座权重），再按租户分组做极廉价的低秩补丁（$r \ll d$，FLOPs 仅增 $<1\%$），既省 $100\times$ 显存，又保住 Continuous Batching 的满血吞吐！

</details>

3. **`[L2]` 当线上推理引擎同时开启 Multi-LoRA 和 Automatic Prefix Caching（APC / RadixAttention）时，如果 KV Block 缓存键只按 Token ID 序列做哈希，会发生什么隐蔽却致命的生产事故？**

<details><summary>参考思路与关键要点</summary>

- 不同租户（如租户 A 的法律 LoRA 与租户 B 的医疗 LoRA）可能发送完全相同的公共前缀（例如相同的 JSON 系统指令模板）；
- 由于 LoRA 修改了每一层的 $W_Q, W_K, W_V$ 投影矩阵，**同一段文本在不同 LoRA 下产出的 KV Cache 数值完全不同**！
- 若 KV Block Hash 键未把 `adapter_id`（含 LoRA 版本号）纳入哈希输入，租户 B 会错误复用租户 A 的 KV Cache，导致输出质量静默崩塌甚至引发严重的多租户数据/风格跨租户污染！因此工业界（vLLM/SGLang）必须以 `(adapter_id, adapter_version, parent_hash, block_tokens)` 作为复合缓存键。

</details>

4. **`[L2]` 多模态大模型服务已经做了文本 PD 分离，为什么还要把视觉编码器（ViT）再单独拆出来做 EPD 三阶段分离？什么业务场景下 EPD 的性价比优势最明显？**

<details><summary>参考思路与关键要点</summary>

- **硬件画像错配**：ViT 参数小（~0.4B–6B）、无 KV Cache，纯算力密集且对高带宽 HBM 需求极低；将其绑在昂贵的 H100/H200 Prefill 节点上不仅浪费大显存，还会让图片/视频帧突发流量阻塞纯文本请求的 TTFT；
- **传输代价极低**：单张图编码后的视觉 Embedding 仅 ~4.7 MB（BF16），经 NIXL/RDMA 跨网传给 P 池耗时不足 0.1 ms；
- **最显著受益场景**：① **图文/纯文本混合流量且图文比例随时间大幅波动**（只需独立弹性伸缩廉价 E 池卡数，不扰动 P/D 池）；② **多图/长视频理解与高分辨率动态切块（AnyRes）**，视觉编码耗时占比高，拆到性价比算力卡（如 L40S）直接压降 30%–45% 单位请求美元成本。

</details>

5. **`[L2]` 在千租户 Multi-LoRA 集群里，S-LoRA 的 Unified Paging 相比“把 GPU 剩余显存固定切为 70% KV Cache + 30% LoRA 槽位”解决了哪两类核心瓶颈？**

<details><summary>参考思路与关键要点</summary>

- **消除跨池内部/外部碎片**：不同租户的 LoRA 秩 $r_k \in \{4, 8, 16, 64\}$ 异构，固定槽位既容易因大小不一产生大量内存空洞，又会在“长上下文少租户（极缺 KV 显存）”或“短文本多租户（极缺 LoRA 槽位）”的流量波峰下出现一池 OOM、另一池闲置的窘境；
- **弹性共享与异步换入**：Unified Paging 将所有非基座显存抽象为统一页宽的物理页池，KV Cache 与异构秩 LoRA 权重按页动态竞争与回收，并配合 Host RAM 异步 PCIe 预取，使单卡可同时承载 2,000+ 活跃适配器而无显存饥饿。

</details>

6. **`[L3]` 在分布式 KV-Aware 路由器（如 Dynamo Router 或 `llm-d` EPP）中，为什么路由器不能“每次收到请求就 RPC 询问所有 Worker 是否有某前缀”，而必须采用“异步增量事件流 + 近似前缀树”？如果发生网络丢包导致视图过期怎么办？**

<details><summary>参考思路与关键要点</summary>

- **热路径延迟灾难**：若每条请求都同步扇出 RPC 询问 64 台 Worker，路由延迟受最慢一台尾延迟（Tail-at-Scale）支配，轻易飙到 10–30 ms 且给推理引擎控制线程施加巨大锁竞争；
- **事件流驱动**：Worker 仅在 KV Block 真正分配或驱逐时批量异步推送 64-bit `BlockHash` 增量事件，路由器在纯内存里微秒级查表；
- **过期视图自愈**：① 为每台 Worker 维护递增序列号/Epoch，检测到跳号或 Worker 重启时触发异步全量快照对账；② 结合 TTL 衰减权重与 Worker 回传的实时“实际命中率反馈”，一旦某节点持续出现“预测命中但实际未命中”，短暂降低其前缀亲和权重直至对账完成。

</details>

7. **`[L3 · Staff 系统架构追问]` 假设你负责设计一个服务 800 家企业客户的多模态 Coding + 文档审阅推理平台（70B 共享基座 + 800 个异构秩 LoRA + 40% 请求携带 6 张高清文档截图，峰值 80 QPS，TTFT P99 < 800 ms、TPOT P99 < 35 ms）。请按三轮追问给出端到端架构、容量算账与故障兜底方案。**

<details><summary>参考思路与 Staff 三轮深度回答要点</summary>

- **第 1 轮（拓扑与数据面设计）**：
  - **入口控制面**：采用 `llm-d` EPP / Dynamo Smart Router，Filter 层施加硬红线（`kv_usage < 0.85`、`waiting_tokens < cap`），Scorer 层联合打分 **Prefix Overlap（复合键含 `adapter_id + version`）+ LoRA 驻留亲和（免 PCIe 换入）+ 负载水位**；
  - **三池异构拓扑**：**E 池**（廉价 L40S 算力卡，专注无状态 ViT 编码，按 `images/s` 独立扩缩容）→ **NIXL/RDMA 旁路直传 BF16 视觉 Embedding** → **P 池**（高算力 H100/B200 + Punica SGMV Multi-LoRA + Unified Paging）→ **NIXL 零拷贝 KV 搬运** → **D 池**（大显存高带宽 H200/B200 + Multi-LoRA）。
- **第 2 轮（定量容量与带宽核验）**：
  - E 池负载：$80 \times 0.40 \times 6 = 192\text{ img/s}$，按 $u_{\max}=0.80, \mu_E=25\text{ img/s}$ 需 $\lceil 192/20 \rceil = \mathbf{10\text{ 张 L40S}}$；
  - E→P 网络带宽：$192 \times 4.7\text{ MB/s} \approx \mathbf{0.90\text{ GB/s}}$（仅 7.2 Gbps，单 400G RoCE/IB 网卡连 2% 带宽都用不满，彻底打消“跨网传输瓶颈”疑虑）；
  - Multi-LoRA 显存治理：800 个 LoRA 总计 ~132 GB 常驻每台 P/D 宿主机 512 GB+ Host RAM，GPU Unified Paging 池动态留存最热 100 个 LoRA（覆盖 95% Zipf 流量），冷门租户利用路由预通知提前 5 ms 异步 PCIe 预取掩盖换入延迟。
- **第 3 轮（极端故障兜底与 SLA 护栏）**：
  - **突发爆款租户/前缀**：Bounded-Load 超过 85% 自动溢流并多副本复制前缀与 LoRA，防止单机 Preemption Storm；
  - **跨租户零污染审计**：引擎层与路由层强制绑定 `(adapter_id, sha256)` 复合键，CI 持续注入同前缀异租户探针；
  - **E 池或 RDMA 退化降级**：若某机架 RDMA 降级或 E 池扩容滞后，SLA Planner 自动把少量多图请求临时切回备用混部保底池并触发告警，确保纯文本 60% 主流量 TTFT P99 纹丝不动。

</details>
