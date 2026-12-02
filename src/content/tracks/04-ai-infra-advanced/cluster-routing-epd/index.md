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

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 标杆开源推理编排栈深度拆解

1. **`ai-dynamo/dynamo`（NVIDIA Dynamo 分布式数据中心推理操作系统）**：
   - **核心组件架构**：
     - **KV-Aware Smart Router（Rust 高性能路由层）**：订阅全集群各推理 Worker 广播的 KV Block 增删事件，在内部维护近似全局前缀树，以微秒级延迟计算 `overlap_score` 与 Worker 排队负荷实现集群级前缀亲和与过载泄洪；
     - **NIXL（NVIDIA Inference Transfer Library）**：统一的异构零拷贝异步传输后端，屏蔽 InfiniBand GPUDirect RDMA、RoCEv2、NVLink、主机内存与 NVMe SSD 差异，成为 **E$\to$P 视觉特征传输入口** 与 **P$\to$D KV Cache 卸载/搬运** 的高速总线；
     - **SLA-Driven Planner**：基于实时监控的 TTFT / ITL 指标，自动动态增减 P 池与 D 池副本配比，应对白天短问答与夜间长文本 Agent 的流量潮汐切换！

2. **`llm-d/llm-d`（云原生 Kubernetes 分布式 LLM 推理标准栈）**：
   - **核心路径与架构**：深度构建在 **Kubernetes Gateway API Inference Extension** 之上，以可插拔的 **EPP（Endpoint Picker）** 取代传统无状态负载均衡器——通过 `Filter`（硬水位/LoRA 驻留/健康过滤）+ `Scorer`（Prefix-Cache 亲和打分、KV 显存水位打分、队列深度打分、Multi-LoRA 局部性打分）管线，优雅地在 K8s 原生生态内落地前缀感知路由、Multi-LoRA 路由与基于 NIXL 的 PD/EPD 分离部署！

3. **`NVIDIA/TensorRT-LLM` & `vLLM` / `SGLang`（底层多 LoRA 与分离执行引擎）**：
   - **TensorRT-LLM Disaggregated Serving & Multi-LoRA**：内置 `LoraManager` 动态页式缓存与高性能 `SGMV/BGMV` 分段 GEMM 核，并与 Blackwell FP4/FP8 引擎无缝衔接，支持跨节点 Context（Prefill）与 Generation（Decode）分离部署；
   - **vLLM (`vllm/lora/punica_wrapper/`)**：开源社区最成熟的 Multi-LoRA 实现，通过 `PunicaWrapperGPU` 封装 Triton/CUDA SGMV/BGMV 内核，并支持在 Continuous Batching 中与 Chunked Prefill、Prefix Caching 协同工作（注意：Prefix Cache Key 必须同时包含 **`(adapter_id, token_block_hash)`**，防止不同租户 LoRA 互相复用错误的 KV Cache！）。

### 4.2 核心论文精要与溯源速查

- ***S-LoRA: Serving Thousands of Concurrent LoRA Adapters* (Sheng et al., MLSys 2024)**：提出 **Unified Paging**（将 KV Cache 与动态 LoRA 权重统一纳入同一套 GPU 分页池消除碎片）与异构秩并行批计算内核，在单卡上将千租户并发吞吐较 HuggingFace PEFT 提升 up to **$30\times$**。
- ***Punica: Multi-Tenant LoRA Serving* (Chen et al., MLSys 2024)**：首次提出 **SGMV（Segmented Gather Matrix-Vector）** CUDA 融合内核，通过将共享基座大 GEMM 与分组低秩增量解耦，在多租户混合请求下实现 **$12\times$** 吞吐跃升。
- ***DistServe* (Zhong et al., OSDI 2024) & *EPD Disaggregation* (2025 多模态前沿)**：奠定“按硬件瓶颈画像解耦执行阶段并独立扩缩容”的分布式推理范式，并从文本双阶段（P/D）自然演进到覆盖视觉/音频编码的多模态三阶段（**E/P/D**）。

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `ai-dynamo/dynamo` | Rust KV-Aware Smart Router、NIXL 零拷贝 RDMA KV/Embedding 传输、SLA-Driven Planner | [GitHub: ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) |
| 标杆源码 | `llm-d/llm-d` | K8s Gateway Inference Extension `EPP` 插件打分路由、Multi-LoRA 亲和与分离编排 | [GitHub: llm-d/llm-d](https://github.com/llm-d/llm-d) |
| 标杆源码 | `NVIDIA/TensorRT-LLM` · `vllm-project/vllm` | Disaggregated Serving、Punica SGMV/BGMV 多 LoRA 批合并与带 `adapter_id` 的 Prefix Key | [GitHub: NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) |
| 核心论文 | **S-LoRA** (MLSys '24) · **Punica** (MLSys '24) · **DistServe** (OSDI '24) | Unified Paging、SGMV 异构低秩融合内核、解耦阶段与独立弹性扩缩容 | [arXiv:2311.03285](https://arxiv.org/abs/2311.03285) · [arXiv:2310.18547](https://arxiv.org/abs/2310.18547) · [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) |
| 跨节点衔接 | 上下游关联专题 | 单机 vLLM/SGLang 压测、Chunked Prefill/PD 分离与 Agentic Prefix 协同设计 | [vllm-sglang-lab](/notes/03-ai-infra-basics/vllm-sglang-lab/) · [chunked-pd-serving](/notes/04-ai-infra-advanced/chunked-pd-serving/) · [quant-spec-decode](/notes/04-ai-infra-advanced/quant-spec-decode/) |

## 5. 知识掌握清单
- [ ] 能定量说明传统 Round-Robin 路由为何会让 $M$ 节点集群的 Prefix Cache 命中率跌至 $1/M$，而无界贪心路由为何会引发热点雪崩
- [ ] 能设计 Bounded-Load Prefix-Aware 路由器的双层逻辑（硬负载水位过滤 + 前缀重算/负载加权打分 + 饱和兜底）
- [ ] 能写出 Multi-LoRA 共享基座批合并公式 $X W_0^\top + \gamma_k (x A_k^\top) B_k^\top$，并核算 500 租户 70B 服务的显存压缩倍数
- [ ] 能解释 Punica SGMV 内核如何支持异构秩（如 `r=4` 与 `r=16` 同批）以及 S-LoRA Unified Paging 如何消除显存碎片
- [ ] 能指出 Multi-LoRA 与 Prefix Caching 共存时，KV Block Hash 必须混入 `adapter_id` 以杜绝跨租户串味 Bug
- [ ] 能说明多模态推理为何需要从 PD 分离进一步演进为 EPD 三阶段分离，并列出 E/P/D 三池各自的硬件选型画像
- [ ] 能根据流量模型 $(\lambda, n_{\text{img}}, L_{\text{text}}, L_{\text{vis}}, L_{\text{out}})$ 精确核算 $N_E : N_P : N_D$ 独立副本配比与成本降幅

## 6. 红灯驱动动手 Kata
> **TDD Kata 快速入口**：
> 1. 先看红灯：`python scripts/run-labs.py --node cluster-routing-epd --mode exercise`
> 2. 补全 `./labs/exercise.py` 中的 3 个核心模块：`route_prefix_aware_bounded`、`batched_multi_lora_forward`、`plan_epd_cluster_sizing`
> 3. 验证绿灯：`python scripts/run-labs.py --node cluster-routing-epd`
> 4. 故障注入演练：`python scripts/run-labs.py --node cluster-routing-epd --mode bugs`（复现无界前缀路由把 20 条热点流量全砸向 1 台 Worker 导致雪崩，以及 500 租户独立合并权重引发 70 TB 显存灾难）
> 5. 核对参考答案：`python scripts/run-labs.py --node cluster-routing-epd --mode solution`

## 7. 过关自检题（含折叠参考要点）

1. **在多副本集群上部署 Prefix Caching 时，为什么既不能用普通 Round-Robin，也不能用纯粹的“永远选最长前缀匹配节点”？Bounded-Load 路由器怎样优雅化解这对矛盾？**

<details><summary>参考思路与关键要点</summary>

- **Round-Robin 的硬伤**：把同一多轮会话/系统提示词打散到 $M$ 台副本，全局缓存命中率暴跌为 $1/M$，白白重复计算海量长前缀 Prefill；
- **无界最长前缀匹配的硬伤**：热门共享前缀（如爆款 Agent 系统提示词）会把全集群流量集中砸向唯一缓存了该前缀的节点，造成该机队列无限拉长、KV Cache 被迫频繁换出，引发严重尾延迟雪崩甚至 OOM；
- **Bounded-Load 解法**：先用硬阈值（如 `load_ratio < 0.85`）把濒临过载的节点踢出首选池，再在健康节点中按 $\alpha(1 - \text{match\_ratio}) + (1-\alpha)\text{load\_ratio}$ 打分；热点机一旦满载，多余请求自动溢流到次闲节点并自然生成第二份缓存副本，兼得高命中与均衡尾延迟。

</details>

2. **当线上推理引擎同时开启 Multi-LoRA 和 Automatic Prefix Caching（APC / RadixAttention）时，如果 KV Block 缓存键只按 Token ID 序列做哈希，会发生什么隐蔽却致命的生产事故？**

<details><summary>参考思路与关键要点</summary>

- 不同租户（如租户 A 的法律 LoRA 与租户 B 的医疗 LoRA）可能发送完全相同的公共前缀（例如相同的 JSON 系统指令模板）；
- 由于 LoRA 修改了每一层的 $W_Q, W_K, W_V$ 投影矩阵，**同一段文本在不同 LoRA 下产出的 KV Cache 数值完全不同**！
- 若 KV Block Hash 键未把 `adapter_id`（含 LoRA 版本号）纳入哈希输入，租户 B 会错误复用租户 A 的 KV Cache，导致输出质量静默崩塌甚至引发严重的多租户数据/风格跨租户污染！因此工业界（vLLM/SGLang）必须以 `(adapter_id, parent_hash, block_tokens)` 作为复合缓存键。

</details>

3. **为什么 Multi-LoRA 宁愿多算两次小矩阵乘 $(x A_k^\top) B_k^\top$，也不愿意在每条请求到来前直接把 $W_0 + \gamma_k B_k A_k$ 合并成完整矩阵再算？**

<details><summary>参考思路与关键要点</summary>

- **动态合并会把全批打碎成串行小 Batch**：一旦同一 Batch 内有 16 个不同租户的请求，若各自合并成 16 份完整大权重矩阵 $W^{(k)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，既会瞬间爆掉显存（复制 16 份基座矩阵！），又被迫退化为 16 次极低算术强度的 `batch=1` 内存受限 GEMV；
- **代数分解的绝妙红利**：把基座算子提取公因式合并成 **1 次全 Batch 大 GEMM** $X W_0^\top$（吃满 Tensor Core、只读 1 遍基座权重），再按租户分组做极廉价的低秩补丁（$r \ll d$，FLOPs 仅增 $<1\%$），既省 $100\times$ 显存，又保住 Continuous Batching 的满血吞吐！

</details>

4. **多模态大模型服务已经做了文本 PD 分离，为什么还要把视觉编码器（ViT）再单独拆出来做 EPD 三阶段分离？什么业务场景下 EPD 的性价比优势最明显？**

<details><summary>参考思路与关键要点</summary>

- **硬件画像错配**：ViT 参数小（~0.4B–6B）、无 KV Cache，纯算力密集且对高带宽 HBM 需求极低；将其绑在昂贵的 H100/H200 Prefill 节点上不仅浪费大显存，还会让图片/视频帧突发流量阻塞纯文本请求的 TTFT；
- **传输代价极低**：单张图编码后的视觉 Embedding 仅几 MB，跨网传给 P 池几乎零开销；
- **最显著受益场景**：① **图文/纯文本混合流量且图文比例随时间大幅波动**（只需独立弹性伸缩廉价 E 池卡数，不扰动 P/D 池）；② **多图/长视频理解与高分辨率动态切块（AnyRes）**，视觉编码耗时占比高，拆到性价比算力卡（如 L40S）直接大幅压低单位请求美元成本。

</details>
