---
id: infra-sys-design
title: 定量速算与系统设计
titleEn: Arithmetic & System Design
stage: 融合实战层
stageEn: Capstone Build
stageOrder: 2
order: 2
prereqs: [agentic-prefix-kv, agentic-rl-infra]
crossPrereqs: [otel-tracing, chunked-pd-serving, nccl-3d-parallel]
status: todo
deliverable: 沉淀 6 道高频系统设计（高并发推理网关/Agent 沙箱平台/多轮 KV 池化等）完整白板方案与速算卡
---

# 定量速算与系统设计

> **定位**：AI Infra / Agent Infra 实习面试最拉分的两道关，一是**现场口算显存、带宽与通信账本**，二是**30 分钟开放式系统设计白板推演**。把前 4 个阶段的底层机制压缩成随时脱口而出的**一页定量速算卡**与 **6 套高频系统设计模板**，临场就能从容控场。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：系统设计不是在白板上“凭感觉画几个方框”，而是像盖大楼前先算承重与造价——<strong>定量速算（Back-of-the-Envelope）</strong>让你在写第一行代码之前，用 4 个小学乘除法算出“要买几张显卡、显存装不装得下、每百万 Token 成本几毛钱”。
- **生活类比（开奶茶店算账：冰箱容量 × 柜台速度 × 排队人数）**：
  - **显存容量（HBM）= 店里冰柜大小**：冰柜先放完固定原料（模型权重），剩下的格子能摆多少杯半成品（KV Cache）决定了**最多同时服务多少并发客人**；
  - **Roofline 临界批大小 = 做 1 杯和同时做 10 杯时间差不多**：从冷库搬一桶奶出来（读权重带宽耗时）最费工夫，一次顺手打 10 杯奶茶（Batch Decode）比打 1 杯几乎不慢，直到摇杯机（算力）也满载为止；
  - **利特尔法则（Little's Law，$L=\lambda W$）**：如果每秒来 5 位客人（$\lambda=5\text{ QPS}$），每位客人平均等 4 秒取餐（$W=4\text{ s}$），店里长期平均有 $5 \times 4 = 20$ 位客人正在等（$L=20$ 平均并发，峰值另测）——算清这个数，冰柜和收银台就不会拍脑袋估错数量级！
- **极简可跑玩具（12 行纯 Python 30 秒口算 7B 模型单卡并发上限与 USD/1M Tokens）**：

```python
# Qwen2.5-7B (BF16) on 1x RTX 4090 (24 GB): 一眼看清显存能扛几条 8K 上下文并发
params_b, layers, n_kv, head_dim, seq_len = 7.6, 28, 4, 128, 8192
weight_gb = params_b * 2                                      # BF16 每参数 2 字节 ≈ 15.2 GB
kv_bytes_per_tok = 2 * layers * n_kv * head_dim * 2           # K 和 V 各一份 = 56 KB/tok
kv_gb_per_seq = (kv_bytes_per_tok * seq_len) / (1024 ** 3)    # 8K 上下文 ≈ 0.43 GB/条
usable_kv_gb = 24.0 * 0.85 - weight_gb                        # 留 15% 框架余量
max_conc = int(usable_kv_gb // kv_gb_per_seq)
usd_per_1m = (0.60 / (3600 * 300)) * 1e6                      # 假设 $0.60/hr 租卡、Goodput=300 tok/s
print(f"权重={weight_gb:.1f}GB | 单条8K KV={kv_gb_per_seq:.2f}GB | 最大并发≈{max_conc} | 成本≈${usd_per_1m:.3f}/1M tok")
```

> 接下来进入 `§1` 与 `§2`，你将掌握完整的 1 页定量速算卡与 6 道大厂高频系统设计 5 步白板模板。

### 0.4 初学者高频误区 vs 真实系统（Myth vs Reality）

| 常见直觉误区（Myth） | 真实生产系统物理现实（Reality） | 工程后果与反制铁律 |
| :--- | :--- | :--- |
| **误区 1**：“算 KV Cache 直接用 `2 * L * d_model * 2B`，不用区分 MHA 和 GQA。” | 现代大模型（Llama-3-70B、Qwen2.5-7B）几乎全面采用 **GQA（分组查询注意力）**，$n_{\text{kv}}$ 只有 $n_h$ 的 $1/7\text{–}1/8$！按 MHA 算会直接把 KV 显存高估 **$8\times$**（把 320 KB/tok 错算成 2.56 MB/tok），整个集群预算偏离一个数量级。 | 算 KV 必须先查清架构：**MHA 用 $n_h$，GQA 用 $n_{\text{kv}}$，DeepSeek MLA 用压缩潜向量维度 $(d_c + d_r)$**，并在 Kata `--mode bugs` 里亲手体验 $8\times$ 误算灾难。 |
| **误区 2**：“系统设计看集群能不能扛住，只要把峰值裸吞吐（Tokens/s）和 `nvidia-smi` GPU 利用率拉到 99% 就行。” | 过载排队时 `nvidia-smi` 照样显示 99%，而此时 P99 TTFT 已飙到 15 秒、100% 请求全部超时违约，真正有效 **Goodput = 0**！ | 所有容量规划与单位成本公式（USD/1M tok）必须严格基于 **Goodput（同时满足 TTFT & TPOT SLO 的有效吞吐）**，扩缩容信号用队列等待 Token 与 KV 水位斜率。 |
| **误区 3**：“面试系统设计只要画出一张包含 K8s、Redis、Kafka、vLLM 的豪华架构图就能拿高分。” | 没有显存/带宽/卡数数字支撑的框图在 AI Infra 面试中会被立刻判定为“背模板”。资深面试官会在第 10 分钟直接追问单卡能放几条 16K 并发、PCIe 换入要几百毫秒、5× 突增如何早拒保 Goodput。 | 坚持 **“四数上板 + 一选一备一拐点 + 三压兜底”**：先算清物理硬边界再画框图，每个选型报出备选方案与定量切换拐点。 |
| **误区 4**：“ZeRO-3 比 ZeRO-2 更省显存，所以任何多机训练无脑全开 ZeRO-3 / FSDP Full Shard 就最赚。” | ZeRO-3 前向多了一次全量权重 `AllGather`，通信量从 $2\Psi$ 涨到 $3\Psi$（多 50% 通信！）。若跨机互联只是普通以太网且 TP/PP + ZeRO-2 已经装得下模型，强开跨机 ZeRO-3 会让 GPU 沦为通信等活的摆设。 | 跨机互联偏弱时优先 **HSDP（机内 NVLink 做 Full Shard，跨机做 Replicate / ZeRO-1/2）**，永远用 $T_{\text{comm}} \le T_{\text{comp}}$ 校核并行拓扑。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

绝大多数候选人在系统设计面挂掉，不是因为没听过 vLLM 或 Docker，而是犯了三个低级系统错误：

1. **不算账就画框图**：一上来就开始堆 Redis、Kafka、K8s，却算不清 70B 模型 16K 上下文单条 KV 占多少 GB、单机 8 卡能扛多少 QPS、PCIe 和 HBM 差几个数量级。
2. **只讲正常路径不讲极端故障**：没主动问清 TTFT/TPOT SLO、多租户安全边界和并发峰值，被面试官一追问“流量翻 5 倍”“某个长请求堵死队列”“沙箱出现 fork 炸弹”立刻卡壳。
3. **只有方案没有 Trade-off**：选了 Chunked Prefill 却说不出相比 PD 分离的优劣，选了 Firecracker 却算不清比 Docker 多出的冷启代价。

```mermaid
flowchart LR
    A["1. 澄清需求与 SLO (5 min): QPS / 上下文 / TTFT & TPOT / 安全边界"] --> B["2. 定量速算资源账 (5 min): 显存 / 带宽 / 卡数 / 吞吐上界"]
    B --> C["3. 总体架构分层 (5 min): 控制面 vs 数据面 + 核心数据流"]
    C --> D["4. 核心子系统深挖 (10 min): 调度 / 缓存 / 隔离 / 通信掩盖"]
    D --> E["5. 瓶颈演进与故障兜底 (5 min): 单点 / 5x 突增 / 降级与 Trade-off"]
```

## 2. 完整方法论：一页定量速算卡与 6 大高频系统设计白板模板

### 2.1 一页定量速算卡（面试前必须背熟并能独立推导）

| 类别 | 核心公式（$\Psi$ 参数量，$L$ 层数，$s$ 字节数） | 典型数值 / 速算直觉 |
| :--- | :--- | :--- |
| **推理权重显存** | $M_w = \Psi \cdot s_{\text{w}}$（BF16 $s=2$，FP8 $s=1$，INT4 $s=0.5$） | 7B BF16 $\approx 14\text{ GB}$；70B BF16 $\approx 140\text{ GB}$ |
| **单 Token KV Cache** | MHA: $2 L n_h d_h s$；GQA: $2 L n_{\text{kv}} d_h s$；MLA: $L(d_c + d_r)s$ | Qwen2.5-7B FP16: $56\text{ KB/tok}$；Llama-3-70B: $320\text{ KB/tok}$ |
| **Decode 带宽极限** | $\text{TPOT}_{\min} \approx \frac{M_w + B \cdot S \cdot b_{\text{kv}}}{B_{\text{HBM}}}$ | 算术强度拐点 $I^* = \frac{F_{\text{peak}}}{B_{\text{HBM}}}$（H100 FP16 $\approx 295$） |
| **训练静态显存** | 混合精度 AdamW: $16\Psi$（2P FP16权重 + 2P 梯度 + 12P FP32优化器） | 7B 全参训练静态 $\approx 112\text{ GB}$；70B $\approx 1.12\text{ TB}$ |
| **ZeRO 显存与通信** | ZeRO-1/2 通信 $2\Psi$；ZeRO-3 通信 $3\Psi$（多一次前向 AllGather） | ZeRO-3 参数/梯度/优化器全按 DP 均分 |
| **Ring-AllReduce** | 每卡总收发量 $V = 2\frac{N-1}{N} M \approx 2M$（与卡数 $N$ 近似无关） | 单次梯度同步流量约 $2 \times \text{模型梯度体积}$ |
| **PP 气泡与 MFU** | 1F1B 气泡率 $\frac{p-1}{m+p-1}$；$\text{MFU} \approx \frac{6 \Psi D}{T_{\text{step}} \cdot F_{\text{peak}}}$ | 微批数 $m \ge 4p$ 才能把气泡压到 20% 以下 |
| **硬件带宽数量级** | **HBM3/3e**: 2~3.35 TB/s \| **NVLink4/5**: 450~900 GB/s | **PCIe 4/5 x16**: 32/64 GB/s \| **IB 400G**: ~50 GB/s/NIC |

### 2.2 六道高频 AI Infra × Agent Infra 系统设计 5 步白板模板

> **前 5 分钟破冰反问清单（6 题通用）**：开口画图前务必先确认 4 个硬边界——① **流量与规模**（峰值 QPS / 日活 / 并发会话数 / 卡数预算）；② **负载分布**（输入输出长度 P50/P95、单任务平均轮次与工具等待时长）；③ **SLO 硬指标**（TTFT、TPOT、沙箱冷启延迟或训练 MFU/MTBF 目标）；④ **安全与一致性边界**（多租户强隔离等级、非幂等工具是否允许重试、允许的 Off-Policy 滞后）。

每道题严格套用第 1 节的 **5 步法**，以下沉淀最关键的“定量估算 + 核心子系统 + 故障 Trade-off”骨架：

1. **题 1 · 高并发低延迟 LLM 推理服务平台**
   - **SLO & 算账**：先定 `TTFT < 500ms, TPOT < 30ms`；用显存扣除权重后余额算出单卡最大并发 KV Token 数，再反推所需副本数。
   - **架构核心**：API 网关（Prefix-Aware Routing + Bounded-Load）→ 引擎调度层（Continuous Batching + PagedAttention + Prefix Caching）。
   - **核心 Trade-off**：中小集群优先 **Chunked Prefill**（消除长 Prefill 阻塞 Decode，成本低）；超大规模且长输入/短输出并存时切 **PD 分离**（Prefill 算力池 + Decode 带宽池，通过 RDMA 传 KV）。
   - **故障与突增**：队列长度/TTFT 预测式准入控制（早拒保护 Goodput）、优先级队列、长尾降级短上下文或小模型。

2. **题 2 · 多租户安全 Coding Agent 执行沙箱平台**
   - **SLO & 算账**：目标冷启 <100ms、并发 500 沙箱；单沙箱配 1 vCPU + 1 GB RAM，需提前规划宿主机内存超售比与本地 NVMe IOPS。
   - **架构核心**：Reasoning 与 Execution 物理分离；沙箱调度器 + **Warm Pool 预热池** + 只读根镜像/CoW 快照 + 隔离执行层。
   - **隔离选型 Trade-off**：Docker + Seccomp/AppArmor（启动快、共享内核隔离弱）vs **gVisor**（用户态拦截 syscall，IO 有损耗）vs **Firecracker MicroVM**（独立内核强隔离，配合 Memory Snapshot 可压至 ~50ms 恢复）。
   - **安全兜底**：默认禁外网，所有出站走统一 **Egress Proxy** 域名白名单防 SSRF/内网元数据窃取；强挂 cgroup PIDs/CPU/Mem/Wall-time 限制与孤儿进程清道夫。

3. **题 3 · 长程多轮 Agent 生产运行时（Durable Harness）**
   - **SLO & 算账**：单任务持续 10 分钟~数小时（含 Human-in-the-loop 审批挂起），需保证 Worker 随时重启零状态丢失且工具不重复扣费。
   - **架构核心**：**Durable Execution（WAL 写前日志 + Step Checkpoint）** + Append-Only `ContextCompiler` + 工具注册表（Schema 校验 / XGrammar）+ 统一 OTel Trace。
   - **关键难点**：① 非幂等工具（发邮件、下单、写库）必须绑定 `step_id` 生成 **Idempotency Key** 并在服务端去重；② 大工具输出落对象存储仅向 Context 注入摘要与文件句柄；③ 上线前绑定自动化 Eval `pass^3` 回归门禁。

4. **题 4 · 面向多轮 Agent 的分布式 KV Cache 池化系统（对标 Mooncake / LMCache）**
   - **SLO & 算账**：多轮工具等待 1~10 秒；对比 `PCIe/RDMA 换回耗时` vs `Prefill 重算耗时` 确定分层卸载临界序列长度。
   - **架构核心**：L1 GPU HBM（RadixTree）→ L2 节点 Host DRAM → L3 跨机分布式 RDMA 内存池 / NVMe SSD；全局元数据目录维护 `PrefixHash -> Node/Offset`。
   - **关键 Trade-off**：异步流水线预取掩盖传输延迟；用热点副本扩散解决共享系统前缀单点打爆；显存/内存双向水位告警时按“前缀复用频次 × 重算代价”加权驱逐而非纯 LRU。

5. **题 5 · 百卡/千卡大模型分布式训练架构选型**
   - **SLO & 算账**：给定模型（如 70B Dense / 671B MoE）与 256×H100 集群，先算静态显存 $16\Psi$ 决定最小分片度，再看机内 NVLink（8 卡域）与跨机 IB 带宽决定并行维度。
   - **5D 并行黄金法则**：**TP=8 严锁单机 NVLink 内**（配 SP 切分 LayerNorm/Dropout 激活）；**PP 跨机**（点对点通信量小，用 Interleaved 1F1B / DualPipe 压气泡）；超长上下文开 **CP（Ring Attention）**；MoE 开 **EP（All-to-All 与计算重叠）**；外层套 **FSDP/ZeRO-1/2**。
   - **容错演进**：千卡级平均故障间隔（MTBF）仅数小时——必须具备自动健康巡检剔除慢卡（Straggler）、异步内存快照 **Async Checkpointing**（几秒落内存再后台刷共享存储）与自动弹性重启。

6. **题 6 · 高并发 Agentic RL 后训练系统**
   - **SLO & 算账**：Rollout + 沙箱占 75%+ 耗时，先定每步轨迹数 $B \times G$、单条最大轮次与平均生成 Token，估算 Rollout 与 Train 卡数配比。
   - **架构核心**：Single-Controller 编排全局步进 + vLLM/SGLang Rollout 集群 + 暖池沙箱 Verifier + FSDP2/Megatron Actor 训练 + 权重同步通道。
   - **核心 Trade-off**：中小规模用 **Colocated + `3D-HybridEngine`**（严格 On-Policy、显存零冗余）；超长多轮大集群切 **Disaggregated Async Rollout**（配 Oversampling/Partial Rollout 治长尾 + 版本滞后上限门控稳收敛 + 严格屏蔽 Observation `loss_mask`）。

### 2.3 手算演练（Worked Numerical Walkthrough）：100 QPS 70B-FP8 多轮 Agent 推理平台完整白板算账

模拟一场真实的 30 分钟 Staff/Senior 系统设计面试：**“请为 Llama-3-70B（FP8 权重 + FP8 KV，$L=80, n_{\text{kv}}=8, d_h=128$）设计一个承载峰值 $\lambda = 100\text{ QPS}$ 的多轮 Agent 推理平台：平均输入 $S_p = 8{,}192$ tokens（共享前缀命中率 $h = 75\%$）、平均输出 $S_d = 512$ tokens、SLO 要求 `TTFT P95 < 500 ms` 且 `TPOT P95 < 30 ms`，硬件可选 H100-SXM-80GB（单卡 FP8 峰值 $1{,}979\text{ TFLOPS}$，HBM 带宽 $3.35\text{ TB/s}$，租价 \$3.5/h）。”**

按 5 步白板法逐行算清全部关键数字：

1. **Step 1 · 单实例显存与最大 KV 并发校核（选用 TP=2，共 160 GB HBM）**：
   - 权重显存（FP8，$s_w = 1\text{ B}$）：$70.6\text{ GB}$，TP=2 每卡占 **$35.3\text{ GB}$**；
   - 单卡预留 15% 激活与框架空间（有效 $68\text{ GB}$），每卡净余 KV 空间 $= 68 - 35.3 = 32.7\text{ GB}$，单实例（2 卡）总可用 KV $= \mathbf{65.4\text{ GB}}$；
   - 单 Token FP8 KV 体积（GQA $n_{\text{kv}}=8, s_{\text{kv}}=1\text{ B}$）：

     $$
     b_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 1\text{ B} = \mathbf{160\text{ KB/tok}}
     $$

   - 单条全长序列（$8{,}192 + 512 = 8{,}704$ tokens）峰值 KV $= 8704 \times 160\text{ KB} \approx \mathbf{1.33\text{ GB/条}}$（注：若共享 75% 前缀在 RadixTree 中合并去重，实际每条独享增量仅 $\approx 0.37\text{ GB}$）；
   - 按保守无去重算，单台 TP=2 实例显存可稳扛 $\lfloor 65.4 / 1.33 \rfloor = \mathbf{49\text{ 条并发}}$；计及前缀去重与 80% 安全水位，实测可稳扛 **~120 条并发**。

2. **Step 2 · Little's Law 推算全集群活跃并发数**：
   - 满足 SLO 时单请求平均端到端驻留时间 $W \approx 0.4\text{ s (TTFT)} + 512 \times 0.025\text{ s (Decode)} = \mathbf{13.2\text{ s}}$；
   - 由利特尔法则 $L = \lambda W$，全集群长期平均活跃并发请求数为：

     $$
     L = 100\text{ req/s} \times 13.2\text{ s} = \mathbf{1{,}320\text{ 条并发活跃请求}}
     $$

3. **Step 3 · PD 分离双池精确卡数配比（$N_P : N_D$）**：
   - **Prefill 池（P 池）**：因共享前缀命中率 $h = 75\%$，每条请求真实需要重算的新 Token 仅 $(1 - 0.75) \times 8192 = \mathbf{2{,}048\text{ tokens}}$；全网有效 Prefill 负荷 $= 100 \times 2048 = \mathbf{204{,}800\text{ tok/s}}$。
     - 单条 2,048 Token Prefill 计算量 $\approx 2 \times 70.6\text{B} \times 2048 \approx 289\text{ TFLOPs}$；1 台 TP=2 实例在 50% MFU 下有效 FP8 算力 $= 2 \times 1979 \times 0.50 \approx 1{,}979\text{ TFLOPS}$，单实例可扛 $\approx 1979 / 289 \times 2048 \approx 14{,}020\text{ tok/s}$（单次 Prefill 仅 ~146 ms，远低于 500 ms TTFT SLO！）。
     - 按 80% 安全水位：$N_P^{\text{inst}} = \lceil 204{,}800 / (0.80 \times 14{,}020) \rceil = \lceil 18.26 \rceil = \mathbf{19\text{ 台 TP=2（38 张 H100）}}$。
   - **Decode 池（D 池）**：全网总输出吞吐需求 $= 100 \times 512 = \mathbf{51{,}200\text{ tok/s}}$，需同时承载 $L = 1{,}320$ 并发且守住 `TPOT < 30 ms`。
     - 校验单台 TP=2 实例在并发 $B = 48$ 时的带宽下限：每步读权重 $70.6\text{ GB}$ + 读 48 条活跃 KV（计前缀去重约 $48 \times 0.45\text{ GB} + 1.0\text{ GB} \approx 22.6\text{ GB}$），总读量 $93.2\text{ GB}$ 除以双卡总 HBM 带宽 $6.70\text{ TB/s}$ 得理论 $\text{TPOT} \approx 13.9\text{ ms}$（计入 TP AllReduce 与内核开销实测 ~22 ms，完美达标 `< 30 ms` SLO！）。
     - 单台 TP=2 D 实例有效输出 Goodput $= 48 / 0.022\text{ s} \approx \mathbf{2{,}182\text{ tok/s}}$。
     - 按 80% 安全水位：$N_D^{\text{inst}} = \lceil 51{,}200 / (0.80 \times 2{,}182) \rceil = \lceil 29.33 \rceil = \mathbf{30\text{ 台 TP=2（60 张 H100）}}$（总活跃槽位 $30 \times 48 = 1{,}440 > L = 1{,}320$，并发也同步闭环！）。

4. **Step 4 · 跨池 RDMA KV 传输带宽与单位经济核算**：
   - **P → D KV 迁移带宽**：仅传新算出的 2,048 tokens（或命中前整条 8,192 tokens 的增量），单请求增量 KV $= 2048 \times 160\text{ KB} \approx \mathbf{320\text{ MB}}$，全网 100 QPS 聚合迁移带宽 $= 32\text{ GB/s}$；分摊到 19 台 P 实例每台仅 **$1.68\text{ GB/s}$**（单张 400G IB NIC 带宽 50 GB/s 的 3.4%！），单条传输耗时仅 **$6.4\text{ ms}$**；
   - **总集群成本与每百万输出 Token 造价**：共 $38 + 60 = 98$ 张 H100（取整 13 台 8 卡机 = **104 卡**含 6 卡热备），小时成本 $= 104 \times \mathrm{USD}\,3.5 = \mathbf{\mathrm{USD}\,364/\text{h}}$；
   - **每百万输出 Token 算力成本**：

     $$
     \text{Cost}_{\text{1M out}} = \frac{\mathrm{USD}\,364/\text{h}}{3600\text{ s} \times 51{,}200\text{ tok/s}} \times 10^6 \approx \mathbf{\mathrm{USD}\,1.97 / 1\text{M output tokens}}
     $$

   - **反杀结论**：这一页干净闭合的显存 + Little's Law + $N_P:N_D$ + RDMA 带宽 + 美元造价账本，能在白板前 10 分钟直接奠定压倒性的 Staff 级工程可信度！

### 2.4 选型决策树与临界拐点矩阵（Decision Tree & Scaling Thresholds）

```mermaid
flowchart TD
    S0["拿到开放式 AI/Agent Infra 系统设计题"] --> Q1{"先判定系统主导物理约束?"}
    Q1 -->|"推理吞吐/延迟 (Serving)"| Q2{"集群规模 >= 16 卡 且输入输出比 S_p/S_d >= 4?"}
    Q2 -->|"否"| CP["单池 Chunked Prefill + Prefix Caching + Bounded-Load 路由"]
    Q2 -->|"是"| PD["PD 分离 + 分布式 DRAM/RDMA KV 池 (Mooncake) + Early Rejection"]
    Q1 -->|"多租户执行安全 (Sandbox)"| Q3{"是否执行不可信模型生成代码?"}
    Q3 -->|"否 (可信内部脚本)"| DOCK["Docker + Seccomp + cgroup + 只读根镜"]
    Q3 -->|"是 (不可信多租户)"| FCRK["Firecracker MicroVM + 内存快照 Warm Pool + Egress 代理"]
    Q1 -->|"大规模训练 / RL (Training)"| Q4{"是否多轮长尾工具 Rollout?"}
    Q4 -->|"否 (预训练/SFT)"| P5D["机内 TP<=8 + 跨机 PP(m>=4p) + HSDP/ZeRO + Async Checkpoint"]
    Q4 -->|"是 (Agentic RL)"| RL["中小集群 verl 共卡 / 大集群长尾 AReaL 异步 + TITO 零漂移"]
```

| 系统设计核心权衡点 | 方案 A（轻量/低门槛） | 方案 B（高扩展/强隔离） | 切换的定量临界拐点 |
| :--- | :--- | :--- | :--- |
| **Prefill vs Decode 调度** | 单池 Chunked Prefill | PD 分离（NIXL/RDMA 传 KV） | 副本 $\ge 16$ 卡、$S_p / S_d \ge 4$ 且 TTFT/TPOT 严格双达标 |
| **KV 卸载 vs 直接重算** | HBM 驱逐后重新 Prefill | 卸载至 Host DRAM / RDMA 池 | $T_{\text{load}} = \frac{S \cdot b_{\text{kv}}}{B_{\text{link}}} < 0.5 \cdot T_{\text{prefill}}(S)$（70B 在 PCIe4 下约 $S \ge 2\text{K}$） |
| **代码执行隔离层** | Docker + Seccomp/AppArmor | Firecracker MicroVM + Snapshot | 面对外部/不可信生成代码，必须杜绝共享宿主机内核 CVE 逃逸 |
| **分布式显存优化** | HSDP / ZeRO-2（$2\Psi$ 通信） | 全跨机 ZeRO-3（$3\Psi$ 通信） | 仅在机内分片仍装不下且具备高速 400G IB 时跨机全分片 |

### 2.5 生产事故与排障手册（Production War Stories & Debugging Playbook）

#### 事故 1：按 MHA 误算 GQA 显存导致大促扩容少买 4 倍卡还是多花 4 倍冤枉钱？
- **故障现象**：团队准备上线 Qwen2.5-72B（GQA $n_{\text{kv}}=8$），新同学套用旧博客里的 MHA 公式 $2 L d_{\text{model}} s$ 算出 16K 单条 KV 需 `20 GB`，向上汇报单机 8×H100 只能扛 12 条并发，险些多批 500 万预算；而另一组同学反之把 70B 误当成 DeepSeek MLA 轻量化 KV 估算，上线当天并发刚到 40 条整组集群瞬间触发大规模 KV Preemption 抖动与 OOM。
- **第一性原理根因**：没有从 `config.json` 读取真实的 `num_hidden_layers`、`num_key_value_heads`、`head_dim` 与量化精度 `kv_cache_dtype`，凭记忆拍脑袋估算显存。
- **排障定位与永久修复**：
  1. 将本节 `infra_calc.py` 集成进上线前容量评审脚本，直接解析模型真实 `config.json` 输出单 Token KV、最大并发与 TPOT 下限；
  2. 上线前必须在目标卡型上跑 15 分钟真实目标序列长度的显存水位摸底（实测可用 HBM 扣减 CUDA Context、NCCL Buffer 与 Activation 峰值后的精确剩余值）。

#### 事故 2：用 `nvidia-smi` GPU 利用率做 K8s HPA 引发的“永不扩容与过载雪崩”
- **故障现象**：推理服务配置了 `gpu_utilization > 75%` 触发自动扩容。早高峰突发 3× 流量时，P95 TTFT 从 300 ms 暴涨至 9 秒，但监控显示集群 GPU 利用率稳定在 68%–72%，HPA 纹丝不动，持续 12 分钟人工介入才止血。
- **第一性原理根因**：① Decode 阶段受限 HBM 带宽且夹杂 Python 调度/Tokenizer 开销，即使队列已排爆、`kv_cache_usage = 98%`，`nvidia-smi` 粗粒度利用率仍可能徘徊在 70%；② 反之，一旦进入满载排队态，`nvidia-smi` 瞬间锁死 99% 又完全无法区分“刚刚满载”还是“排队 10 倍即将雪崩”。
- **排障定位与永久修复**：
  1. 彻底弃用 `nvidia-smi` 利用率作为推理扩缩容指标；
  2. 切换为 **前置领先指标（Leading Indicators）**：① `num_waiting_prefill_tokens / cluster_prefill_capacity`（队列预测排队时长）；② `kv_cache_usage_perc`（超过 75% 即触发扩容）；③ 在入口网关挂载 **Mooncake 风格 Early Rejection**，预测排队超 SLO 立刻返回 `429` 保护在途 Goodput。

#### 事故 3：白板算对静态显存，却栽在“非幂等工具重试 + 无边界 Egress”生产双雷
- **故障现象**：某长程财务/运维 Agent 平台按高并发 SLA 算足了 GPU 卡数，但上线两周内连续爆发两次 P1 事故：① 第三方报销 API 偶发超时（实际已入账），Agent 重试循环连续扣款 3 次；② 某用户在提示词里注入 `curl http://169.254.169.254/latest/meta-data/`，代码沙箱直接把云厂商实例临时 IAM Token 打了出来。
- **第一性原理根因**：设计评审只算了 AI 侧显存和吞吐，把 Agent Infra 的<strong>一致性边界（非幂等副作用）</strong>与<strong>安全边界（云内网元数据 SSRF）</strong>当成了“小细节”。
- **排障定位与永久修复**：
  1. 所有有外部写副作用的工具强制要求传入确定性 `idempotency_key = hash(workflow_id, step_id, args)` 并在下游幂等表落库校验，结合 WAL Checkpoint 实现崩溃重放零重复扣费；
  2. 沙箱容器默认 `--network=none`；凡需外网访问的沙箱强制走唯一 **Egress Proxy**，在防火墙与代理层双封禁 `169.254.169.254`、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16` 等 RFC1918/Link-Local 网段。

## 3. 工程实战与最小可运行代码

下面是一份可直接运行的 **AI Infra 定量速算校验工具（`infra_calc.py`）**：面试复盘或写系统设计方案前，输入任意模型与硬件参数即可秒算推理显存、KV 并发上限、Decode 理论吞吐、训练 ZeRO 显存与 PP 气泡。

```python
"""AI Infra 定量速算与系统设计资源估算器（可直接运行）。"""
from dataclasses import dataclass


@dataclass
class ModelSpec:
    name: str
    params_b: float       # 参数量 (Billion)
    layers: int
    n_kv_heads: int
    head_dim: int


@dataclass
class GpuSpec:
    name: str
    hbm_gb: float
    hbm_bw_tbps: float    # TB/s
    bf16_tflops: float    # Dense BF16 TFLOPS


def estimate_serving(m: ModelSpec, g: GpuSpec, seq_len: int, tp: int = 1, w_bytes: int = 2, kv_bytes: int = 2) -> None:
    weight_gb_per_gpu = (m.params_b * w_bytes) / tp
    kv_kb_per_tok = (2 * m.layers * m.n_kv_heads * m.head_dim * kv_bytes) / 1024
    kv_gb_per_seq = (kv_kb_per_tok * seq_len) / (1024**2)
    usable_kv_gb = max(0.0, g.hbm_gb * 0.85 - weight_gb_per_gpu)  # 预留 15% 激活与框架开销
    max_conc = int((usable_kv_gb * tp) // kv_gb_per_seq) if kv_gb_per_seq > 0 else 0
    # 批大小 B=1 理论极限 TPOT (仅读权重主导, 受 HBM 带宽约束)
    min_tpot_ms = (weight_gb_per_gpu / (g.hbm_bw_tbps * 1000)) * 1000
    ridge_ai = (g.bf16_tflops * 1e12) / (g.hbm_bw_tbps * 1e12)
    print(f"=== [Serving] {m.name} on {tp}x {g.name} (S={seq_len}) ===")
    print(f"单卡权重={weight_gb_per_gpu:.1f}GB | 单tok KV={kv_kb_per_tok:.1f}KB | 单条KV={kv_gb_per_seq:.2f}GB | 最大并发≈{max_conc}")
    print(f"理论极限 TPOT(B=1)≈{min_tpot_ms:.2f}ms ({1000/min_tpot_ms:.0f} tok/s) | 硬件算术强度拐点={ridge_ai:.0f} FLOPs/B\n")


def estimate_training(m: ModelSpec, g: GpuSpec, num_gpus: int, dp: int, pp: int, micro_batches: int, tokens_per_step: int, step_sec: float) -> None:
    static_gb = 16.0 * m.params_b  # 混合精度 AdamW 16*Psi
    zero1_per_gpu = (4.0 * m.params_b + 12.0 * m.params_b / dp) / pp
    zero3_per_gpu = static_gb / (dp * pp)
    pp_bubble = (pp - 1) / (micro_batches + pp - 1)
    achieved_flops = 6.0 * (m.params_b * 1e9) * tokens_per_step / step_sec
    mfu = achieved_flops / (num_gpus * g.bf16_tflops * 1e12)
    ring_ar_gb = 2.0 * ((dp - 1) / dp) * (2.0 * m.params_b / pp)  # BF16 梯度 AllReduce 每卡流量
    print(f"=== [Training] {m.name} on {num_gpus}x {g.name} (DP={dp}, PP={pp}, m={micro_batches}) ===")
    print(f"总静态显存(16Ψ)={static_gb:.0f}GB | ZeRO-1/卡={zero1_per_gpu:.1f}GB | ZeRO-3/卡={zero3_per_gpu:.1f}GB")
    print(f"1F1B 气泡率={pp_bubble*100:.1f}% | 梯度Ring-AllReduce/卡≈{ring_ar_gb:.1f}GB | 估算 MFU={mfu*100:.1f}%\n")


if __name__ == "__main__":
    qwen7b = ModelSpec("Qwen2.5-7B", params_b=7.6, layers=28, n_kv_heads=4, head_dim=128)
    llama70b = ModelSpec("Llama-3-70B", params_b=70.6, layers=80, n_kv_heads=8, head_dim=128)
    rtx4090 = GpuSpec("RTX 4090", hbm_gb=24, hbm_bw_tbps=1.01, bf16_tflops=165)
    h100 = GpuSpec("H100 SXM", hbm_gb=80, hbm_bw_tbps=3.35, bf16_tflops=989)

    estimate_serving(qwen7b, rtx4090, seq_len=8192, tp=1)
    estimate_serving(llama70b, h100, seq_len=16384, tp=4)
    estimate_training(llama70b, h100, num_gpus=64, dp=8, pp=8, micro_batches=32, tokens_per_step=2_097_152, step_sec=31.0)
```

### 本节实验预期定量输出对照表

| 运行脚本 / 计算场景 | 关键输出数值 | 物理意义与交叉校核 | 常见误算红旗信号 |
| :--- | :--- | :--- | :--- |
| `0` 节 7B@4090 速算 | 权重 `15.2 GB` \| 单条 8K KV `0.43 GB` \| 最大并发 `≈ 12` \| 成本 `≈ $0.556/1M tok` | 85% 可用显存 $20.4 - 15.2 = 5.2\text{ GB}$，决定单卡极限并发 | 若未扣 15% 框架/激活余量，实测并发 15 条立刻 OOM |
| `infra_calc.py` — 70B@4×H100 (16K) | 单卡权重 `35.3 GB` \| `320 KB/tok` \| `5.00 GB/条` \| 并发 `≈ 26` \| TPOT 下限 `10.54 ms` | H100 BF16 Ridge Point `295 FLOPs/B`；单条 16K 占 5 GB 显存 | 若错按 MHA ($n_h=64$) 算，单条变成 `40 GB` 并发跌至 3 条（$8\times$ 误算！） |
| `infra_calc.py` — 70B@64×H100 训练 | 静态 `1,130 GB` \| ZeRO-1 `45.9 GB/卡` \| ZeRO-3 `17.7 GB/卡` \| 气泡 `17.9%` \| MFU `45.3%` | $m=32=4p$ 气泡压至 `< 20%`；Ring-AllReduce `30.9 GB/卡` | 若 `MFU > 85%` 或 `< 15%`，核对 $6\Psi D$ 系数或步长单位 |
| `2.3` 节 100 QPS 白板案 | $L = 1{,}320$ 并发 \| $N_P:N_D = 38:60$ 卡 \| 总配 104 卡 \| `$1.97/1M out` | 共享前缀 $h=75\%$ 让 P 池大减；P→D 仅占单 NIC 3.4% 带宽 | 忽略前缀命中率会把 P 池高估 $4\times$ |

### 系统设计白板 8 项交付前核对清单（Checklist）

1. **前 5 分钟四边界澄清**：动笔画图前已明确 QPS/并发、输入输出分布、TTFT/TPOT/冷启 SLO 与多租户安全一致性等级；
2. **四数上板闭环**：白板第 10 分钟前写齐显存账（GB）、瓶颈带宽（GB/s）、端到端延迟拆解（ms）与集群卡数/美元成本；
3. **GQA/MLA 精度核验**：明确区分权重字节 $s_w$ 与 KV 字节 $s_{\text{kv}}$（如 FP8 权重 + FP8 KV），绝不误用 MHA 代替 GQA；
4. **Little's Law 双向校验**：并发上限不仅满足吞吐 $N \cdot \mu \ge \lambda$，还要满足总显存槽位 $\ge \lambda W$；
5. **一选一备一拐点**：每个核心架构选择（Chunked vs PD、Docker vs Firecracker、ZeRO-2 vs ZeRO-3、Colocated vs Async RL）都给出备选方案与定量切换拐点；
6. **Goodput 优先而非裸吞吐**：所有弹性扩缩容与过载保护围绕 Goodput SLO 设计，配置预测式 Early Rejection；
7. **非幂等与隔离兜底**：Agent 架构明确标注 WAL Checkpoint、`(workflow_id, step_id)` 幂等键、Egress 防 SSRF 白名单与 cgroup 限额；
8. **三压终场自检**：主动推演“5× 突发流量”“单机宕机/慢卡 Straggler”“恶意代码/工具死循环”三种故障的自动自愈路径。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `bojieli/ai-infra-book`（《深入理解 AI Infra：量化分析与系统设计》）、`jax-ml/scaling-book`（Google DeepMind *How to Scale Your Model*）、`HuaizhengZhang/AI-Infra-from-Zero-to-Hero` 以及 `ai-infra-curriculum/ai-infra-engineer-learning` 四大体系合流为一页**第一性定量速算引擎**，任何 AI Infra × Agent Infra 系统设计白板题都只需沿着**四个物理守恒律**在 5 分钟内算清硬边界：

#### 1) Roofline 拐点与推理临界批大小（`scaling-book` × `ai-infra-book`）

硬件算力与带宽的比值决定了**算术强度拐点（Ridge Point）**：

$$
I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}}
$$

以单张 H100 SXM 为例：BF16 稠密峰值 $989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295\text{ FLOPs/B}$（FP8 翻倍至 $\approx 590\text{ FLOPs/B}$）。
在自回归 Decode 线性层中，读入权重字节数 $W\cdot s_w$ 并对批大小 $B$ 执行 $2 B W$ 次乘加，算术强度约 $I(B)\approx 2B/s_w$，由此立刻得到**临界批大小（Critical Batch Size）**：

$$
B^* \approx \frac{s_w \cdot I_{\text{ridge}}}{2}
$$

- **BF16（$s_w=2$）下 H100 临界批大小 $B^*\approx 295$**：当活跃 Decode 并发 $B \ll B^*$ 时，算子严格处于 **Memory-Bandwidth Bound**（增加 Batch 几乎不增单步延迟，总吞吐近似线性放大）；当 $B > B^*$ 或长上下文 KV 读取 $B\cdot S\cdot b_{\text{kv}}$ 超过权重读取后，系统逐步撞上算力墙或显存容量墙。
- **FP8 量化为何在低并发提速近 2× 而在高并发仍收益显著**：低并发下 $s_w$ 减半直接把权重读取耗时减半；高并发下 FP8 Tensor Core 峰值算力翻倍，同步抬高 Compute Bound 天花板。

#### 2) 四级互联传输速算与并行通信隐藏临界律（`scaling-book` 精髓）

判断某种并行策略或 KV 卸载能否“把通信藏进计算背后”，只需比较 $T_{\text{comp}}$ 与 $T_{\text{comm}}$：

| 互联介质 | 典型有效单向带宽 | 搬运 1 GB 耗时 | 搬运 Llama-3-70B 16K 单条 KV（5.0 GB） | 工程架构硬结论 |
| :--- | :--- | :---: | :---: | :--- |
| **HBM3 (H100)** | ~3.35 TB/s | **~0.30 ms** | ~1.5 ms | Decode 权重与 KV 读取主瓶颈 |
| **NVLink 4 (单卡双向/单向)** | ~450 GB/s | **~2.2 ms** | ~11 ms | **TP=8 严锁单机域**：机内每层 2 次 AllReduce 可控 |
| **InfiniBand 400G (单 NIC)** | ~45–50 GB/s | **~20–22 ms** | ~105 ms | 跨机适合 PP 点对点、FSDP/DP 异步梯度与 **Mooncake RDMA KV 池** |
| **PCIe Gen4 x16 (有效)** | ~22 GB/s | **~45 ms** | ~227 ms | **LMCache Host DRAM 卸载**：远快于 70B@16K 数秒级 Prefill 重算 |

对 Tensor Parallelism（TP），单层 MLP+Attention 计算量与每层 AllReduce 通信量之比给出高效通信隐藏上界 $N_{\text{tp}} \lesssim \frac{d_{\text{model}} \cdot B_{\text{link}}}{F_{\text{peak}} \cdot s}$：机内 NVLink 下 $N_{\text{tp}}\le 8$ 尚可压住通信占比，一旦跨机切到带宽低一个数量级的 InfiniBand，TP 通信耗时瞬间反超计算本身。

#### 3) 分布式训练集群规模与 MFU 速算（`ai-infra-book` × `scaling-book`）

给定参数量 $\Psi$ 与训练总 Token 数 $D$，标准反向传播训练总浮点量约 $C_{\text{train}} \approx 6\Psi D$（开启全量重计算约 $8\Psi D$）。在目标墙钟时间 $T_{\text{target}}$ 与实测生产 MFU（通常 $0.35\text{–}0.50$）下，所需 GPU 卡数为：

$$
N_{\text{gpu}} = \frac{6\Psi D}{T_{\text{target}} \cdot F_{\text{peak}} \cdot \text{MFU}}
$$

同时校核单卡静态显存硬约束：$\frac{16\Psi}{N_{\text{dp}} \cdot N_{\text{tp}} \cdot N_{\text{pp}}} + M_{\text{act}} < 0.85 \cdot M_{\text{HBM}}$，并用 PP 微批数 $m \ge 4 N_{\text{pp}}$ 保证 1F1B 气泡率 $\frac{N_{\text{pp}}-1}{m+N_{\text{pp}}-1} < 20\%$。

#### 4) 生产成本、Goodput SLO 与自动扩缩容架构（`AI-Infra-from-Zero-to-Hero` × `ai-infra-engineer-learning`）

- **永远按 Goodput 而非裸吞吐核算单位经济性**：定义 Goodput 为**同时满足 TTFT 与 TPOT SLO 的有效吞吐**（`tok/s`）。每百万输出 Token 的算力成本为：

  $$
  \text{Cost per 1M Output Tokens (USD)} = \frac{\text{GPU\_USD\_per\_hr}}{3600 \times \text{Goodput}_{\text{out}}} \times 10^6
  $$

- **扩缩容指标红线**：绝不能用滞后的 `nvidia-smi` GPU 利用率（满载排队时常恒定 99%，毫无预警能力）触发 K8s HPA；生产推理集群必须以 **等待队列 Prefill Token 总量 + KV Cache 显存水位斜率 + P95 TTFT 趋势** 作为前置弹性信号，并配合本地 NVMe 镜像预拉取与预热副本把扩容冷启从分钟级压至十秒级。

### 4.2 标杆源码与架构深度拆解（容量建模与高频面试陷阱）

#### 1) `kvcache-ai/Mooncake`：PD 分离容量配比与分布式 KV 池定量 sizing

面向长上下文与多轮 Agent 的生产推理集群（对标本节点 2.2 节题 1 与题 4），Mooncake 给出了最清晰的容量与过载建模范式：

- **Prefill 池与 Decode 池卡数配比（$N_P : N_D$）**：设平均输入长度 $S_p$、多轮前缀缓存命中率 $h$、平均输出长度 $S_d$。每请求真实需要计算的 Prefill Token 仅为 $(1-h)S_p$（命中部分经 RDMA 从全局 DRAM 池拉取，耗时 $T_{\text{rdma}} = \frac{h\cdot S_p\cdot b_{\text{kv}}}{B_{\text{RDMA}}}$）；Decode 池则需在 TPOT SLO 内承载所有活跃会话的权重与累计 KV 带宽读取。高前缀命中率（Agent 常见 $h\ge 80\%$）会**大幅降低 Prefill 卡占比 $N_P$**，同时将系统扩容重点转向 **L2/L3 Host DRAM KV 池总容量** $C_{\text{pool}} = \sum M_{\text{DRAM}}^{\text{free}}$ 与跨机 RDMA 聚合带宽。
- **Early Rejection（基于 SLO 预测的准入止损）**：Mooncake 的全局 Conductor 在分配 Prefill 算力前，依据目标节点当前队列未计算 Token 数预测该请求排队后的真实 TTFT；一旦预测值超标，**宁可前置返回 429 优雅拒绝，也不浪费宝贵的 Prefill FLOPs 去服务一条注定超时的请求**——在 5× 突发洪峰下可将有效 Goodput 保住数倍。

#### 2) `Imironman123/llm-interview-notes` × `adongwanai/AgentGuide`：白板系统设计 6 大高频深挖陷阱反杀手册

面试官听完常规架构图后，几乎一定会从以下 6 个深挖陷阱中抽 2–3 个连续施压：

| 高频面试追问陷阱 | 表面直觉（容易踩坑的答法） | 资深系统工程师定量反杀要点 |
| :--- | :--- | :--- |
| **1. “PD 分离一定全面优于 Chunked Prefill 吗？”** | “是的，PD 分离最先进，线上都该拆。” | **错！看集群规模与输入输出比**。中小集群（$<16$ 卡）或短输入场景下，PD 分离不仅引入跨机 KV 传输延迟，还会因 P/D 池静态配比失衡导致某侧闲置浪费；此时单池 **Chunked Prefill** 在 TCO 与弹性上完胜。 |
| **2. “Prefix Cache 命中率 90%，为何 P95 TTFT 还是爆了？”** | “可能是显卡性能不够，加机器。” | **根因常在热点倾斜或驱逐抖动**。纯前缀亲和路由会把共享同一 8K System Prompt 的所有 Agent 全部砸向单台 Worker；需上 **Bounded-Load 联合打分**与热点前缀多副本扩散，并查工具等待期是否发生 HBM 驱逐重算。 |
| **3. “GPU 利用率只有 55%，为什么 QPS 提不上去？”** | “说明还有 45% 算力余量，继续加并发。” | 区分 `nvidia-smi` 粗粒度忙时占比与真实瓶颈：Decode 期极易因 **HBM 带宽跑满（Memory Bound）** 或 **CPU Python 调度/Tokenizer 阻塞（nsys 见大量 Stream 空白 Gap）** 卡死，盲目加并发只会引爆排队与显存抢占。 |
| **4. “Coding 沙箱直接上 Docker + Seccomp 不够吗？”** | “够用，Docker 启动快又轻量。” | 面对不可信模型生成代码，Docker 共享宿主机 Linux 内核（任一内核提权 CVE 即可逃逸）。生产多租户必须权衡 **gVisor**（用户态拦截 syscall，强隔离但 I/O 降速）或 **Firecracker MicroVM + 内存快照暖池**（独立内核 + CoW 按需加载压至 ~50 ms 启动）。 |
| **5. “长程 Agent 调外部 API 超时，直接自动重试行吗？”** | “加指数退避重试 3 次就行。” | **致命一致性事故**！对非幂等工具（写库/发单/扣费/提 PR），超时可能意味远端已执行成功而仅回包丢失。必须采用 **Durable WAL Checkpoint + 基于 `(workflow_id, step_id)` 的确定性 Idempotency Key** 并在工具服务端去重。 |
| **6. “上线前跑通 `pass@1` 和 `pass@5` 还不够吗？”** | “准确率超过 85% 就能发版。” | `tau-bench` 证明生产工作流看的是连续多次全部成功的 **`pass^k`**（若单次成功率为 $p=0.8$，连续 3 次可靠交付仅 $0.8^3=51.2\%$）。压测与评测必须同时绑定 **`pass^3` 稳定性门禁**与系统延迟 SLO。 |

### 4.3 工程规范、经典基准与跨阶段衔接

在 30 分钟限时白板面试中，用三条可操作的**自检红线**确保你的方案瞬间拉开与普通候选人的代差：

1. **四数上板红线**：白板画完第 10 分钟前，架构图旁必须落齐 4 个算出来的真实数字——**显存账（GB）、瓶颈带宽（GB/s）、关键路径延迟（ms）与预估卡数/QPS**，严禁空口画框。
2. **一选一备一拐点**：每选择一个关键技术组件（Chunked Prefill vs PD、LMCache DRAM vs 丢弃重算、Docker vs Firecracker、Colocated vs Disaggregated RL），必须主动报出 **1 个备选方案**与**两者切换的定量拐点**。
3. **三压兜底闭环**：方案收尾主动抛出并回答三个极端压力测试——**5× 突发流量（早拒保 Goodput）**、**单节点宕机/慢卡 Straggler（WAL 接管 / 异步健康剔除）**、**恶意输入/非幂等工具故障（Egress 白名单 / 幂等键 / 进程组强杀）**。

#### 跨阶段知识串联

- **底层物理定律与算术源头**：回看 [`roofline-arithmetic`](/notes/03-ai-infra-basics/roofline-arithmetic/) 巩固算术强度拐点与带宽墙推导；回看 [`nccl-3d-parallel`](/notes/04-ai-infra-advanced/nccl-3d-parallel/) 核验 3D 并行与 Ring-AllReduce 通信量。
- **Agent 安全与强隔离底座**：回看 [`microvm-warmpool`](/notes/02-agent-infra-advanced/microvm-warmpool/) 深化 Firecracker 快照暖池、Egress 代理与 cgroup 限额设计细节。
- **下游实战与全真演练**：将本节点的 1 页定量速算卡与 6 套白板方案直接带入 [`coding-resume-mock`](/notes/05-capstone-and-internship/coding-resume-mock/)，在 45 分钟全真模拟面试中反复锤炼表达节奏。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源系统书 | **《深入理解 AI Infra》**（`ai-infra-book`） | 训练 $16\Psi$/$6\Psi D$ 账本、硬件四级互联带宽、推理 KV 与并行第一性量化推导 | [`bojieli/ai-infra-book`](https://github.com/bojieli/ai-infra-book) |
| 开源硬核圣经 | **How to Scale Your Model**（Google DeepMind） | Roofline 算术强度拐点、临界批大小 $B^*$、TP/FSDP/PP 通信隐藏临界推导 | [`jax-ml/scaling-book`](https://github.com/jax-ml/scaling-book) |
| 工程路线与架构 | **AI-Infra-from-Zero-to-Hero** & **ai-infra-engineer-learning** | Goodput 单位经济核算（USD/1M tok）、队列/KV 水位弹性扩缩容与生产 SLO 架构 | [`HuaizhengZhang/AI-Infra-from-Zero-to-Hero`](https://github.com/HuaizhengZhang/AI-Infra-from-Zero-to-Hero) · [`ai-infra-curriculum/ai-infra-engineer-learning`](https://github.com/ai-infra-curriculum/ai-infra-engineer-learning) |
| 集群容量标杆 | **Mooncake**（FAST '25） | PD 分离卡数配比、全局 DRAM/RDMA KV 池容量校核与 Early Rejection 过载保护 | [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) |
| 面试高频真题库 | **llm-interview-notes** & **AgentGuide** | AI Infra × Agent Infra 白板系统设计高频考题、6 大深挖陷阱与定量反杀框架 | [`Imironman123/llm-interview-notes`](https://github.com/Imironman123/llm-interview-notes) · [`adongwanai/AgentGuide`](https://github.com/adongwanai/AgentGuide) |

## 5. 知识掌握清单
- [ ] `[L1]` 能在 60 秒内脱口手算 MHA/GQA/MLA 单 Token KV 显存、单卡最大并发与 Decode 理论带宽极限
- [ ] `[L1]` 能不查表写出混合精度训练 $16\Psi$ 构成、ZeRO-1/2/3 通信差异（$2\Psi$ vs $3\Psi$）、Ring-AllReduce 流量与 MFU 公式
- [ ] `[L1]` 牢记 HBM（~3.35 TB/s）/ NVLink（~450–900 GB/s）/ IB 400G（~50 GB/s）/ PCIe Gen4-5（~22–50 GB/s）四级互联的数量级差异及工程意义
- [ ] `[L2]` 能用 Roofline 算术强度拐点 $I_{\text{ridge}} = F_{\text{peak}}/B_{\text{HBM}}$ 推导 Decode 临界批大小 $B^* \approx s_w I_{\text{ridge}}/2$ 并解释 FP8 双重提速机理
- [ ] `[L2]` 能用 Little's Law（$L = \lambda W$）与 Goodput 公式完成 100 QPS 级集群的 $N_P:N_D$ 卡数配比与每百万 Token 美元造价核算
- [ ] `[L2]` 能用 5 步白板法完整讲透高并发 LLM 推理平台（含 Chunked Prefill vs PD 分离、Early Rejection 与前置队列 HPA）
- [ ] `[L2]` 能设计多租户安全 Coding 沙箱平台（容器/gVisor/Firecracker 选型、内存快照暖池、Egress 防云元数据 SSRF）
- [ ] `[L2]` 能设计 Durable Agent 运行时（WAL + `Idempotency Key`）与多轮分布式 KV Cache 池化架构（分层卸载临界长度与防热点）
- [ ] `[L3]` 能为 70B/MoE 模型规划百卡训练 5D 并行策略（TP 锁单机、PP $m \ge 4p$、HSDP vs ZeRO-3、Async Checkpointing）与千卡 Agentic RL 训推解耦方案
- [ ] `[L3]` 能熟练应对 6 大高频面试追问陷阱（PD vs Chunked、高命中仍慢、`nvidia-smi` 伪利用率、Docker 逃逸、非幂等重试、`pass^k` 门禁）

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node infra-sys-design` 观察红灯（`TODO`），在 `labs/exercise.py` 实现 KV 显存并发、Roofline 临界批大小、Little's Law、ZeRO/TP 通信与集群成本估算器直到全绿，再用 `--mode bugs` 复现 MHA/GQA 8× 误算与 ZeRO-3 漏算故障（参考实现见 `labs/solution.py`）。

### Kata 验收契约表（Contract Matrix）

| 验证环节 | 入口命令 / 文件 | 核心不变量与通过门槛 | 故障注入对照（`--mode bugs`） |
| :--- | :--- | :--- | :--- |
| Tier 0 Red→Green Kata | `python scripts/run-labs.py --node infra-sys-design` | GQA 单 Token KV 精确匹配 `config.json` 维度；Roofline $B^*$、Little's Law $L=\lambda W$、ZeRO-2/3 通信（$2\Psi$ vs $3\Psi$）及 USD/1M tok 全绿 | MHA 误算 GQA 引发 $8\times$ 并发偏差；ZeRO-3 漏算前向 `AllGather` 少算 33% 通信 |
| Lab 1 一页定量速算卡 | `./notes/back-of-envelope-cheatsheet.md` | 闭卷手算 3 组模型×显卡组合与 `infra_calc.py` 误差 **< 10%**，单题口算 **< 2 分钟** | 漏扣 15% 激活余量或混淆单向/双向带宽单位 |
| Lab 2 六大白板限时演练 | `./notes/sys-design/*.md` | 6 套方案严格遵循 5 步法、全部含真实数值算账、Mermaid 架构图与 $\ge 2$ 组定量 Trade-off | 空口画框、无 SLO 澄清、无极端故障兜底 |

### Lab 1：亲手凝练 1 页《定量速算卡》并用脚本交叉核验
- **执行步骤**：闭卷在 `./notes/back-of-envelope-cheatsheet.md` 写出不超过 1 页纸的速算卡片（推理显存/KV/TPOT、训练 $16\Psi$/ZeRO/PP/MFU、四级硬件带宽），然后用第 3 节 `infra_calc.py` 任选 3 组真实模型+显卡组合做口算 vs 程序校验。
- **定量验收标准**：闭卷手算结果与脚本输出误差 **< 10%**，单题口算用时 **< 2 分钟**。

### Lab 2：6 道高频系统设计 30 分钟限时白板演练
- **执行步骤**：对 2.2 节的 6 道高频系统设计题，每题开启 30 分钟倒计时，独立在 `./notes/sys-design/` 写出完整白板案（严格按 5 步结构：需求与 SLO → 估算资源账 → Mermaid 架构图 → 2 个子系统深挖 → 3 个极端故障与 Trade-off 问答）。
- **验收标准**：6 份文档全部具备真实数值计算过程（无空泛定性）与至少 2 组明确架构权衡对比。

### 进阶挑战任务（Stretch Challenges）

- **`[S1]` DeepSeek-V3/R1 671B MLA × MoE 全栈算账器**：扩展 `infra_calc.py` 支持 MLA（压缩潜向量 $d_c=512, d_r=64$）与 MoE（总参数 671B vs 激活参数 37B），对比同规模 Dense 模型在 32K 上下文下的 KV 显存压缩倍数与 Decode 算力/带宽拐点。
- **`[S2]` Early Rejection 准入控制吞吐仿真**：用纯 Python 模拟 5× 泊松洪峰下的推理队列，对比“无准入全接（无限排队）”与“Mooncake 风格预测 TTFT > 500 ms 立即返回 429”两种策略的最终有效 Goodput（SLO 达标 QPS）。
- **`[S3]` 10 分钟口述压力录音复盘**：随机抽取 2.2 节 6 题中的 1 题，不看笔记对着计时器在 10 分钟内一口气完成“需求澄清 → 四数上板 → 架构分层 → 2 处定量 Trade-off”，回听录音剔除所有模糊定性词汇（“很快”“很大”“比较省”）。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 现场口算：4 张 H100（80GB, 3.35 TB/s）以 TP=4、BF16 部署 Llama-3-70B（$L=80, n_{\text{kv}}=8, d_h=128$），平均上下文 16K，最多能同时扛多少条并发请求？单请求理论最高吐字速度上限是多少？**

<details><summary>参考思路与定量要点</summary>

- **权重显存**：$70.6\text{B} \times 2\text{B} \approx 141\text{ GB}$，TP=4 每卡约 $35.3\text{ GB}$。
- **可用 KV 显存**：每卡留 15% 余量（有效 68 GB），剩 $68 - 35.3 = 32.7\text{ GB/卡}$，4 卡合计可用 KV $\approx 130.8\text{ GB}$。
- **单条 16K KV**：$2 \times 80 \times 8 \times 128 \times 2\text{B} = 320\text{ KB/tok}$，$16384 \times 320\text{ KB} \approx 5.0\text{ GB/条}$ → 最大并发 $\approx \lfloor 130.8 / 5.0 \rfloor \approx \mathbf{26}$ 条。
- **理论极限吐字**：Decode 受限于读完整模型权重（$35.3\text{ GB/卡}$），单步下限 $\approx 35.3 / 3350 \approx 10.5\text{ ms}$（加上 TP AllReduce 通信约 12~14 ms），上限约 **70~95 tok/s**。

</details>

2. **`[L1]` 在百卡训练 70B 模型时，为什么几乎所有团队都把 TP 严格限制在单机 8 卡以内，而宁愿把跨机留给 PP 或 DP/FSDP？**

<details><summary>参考思路与定量要点</summary>

- **通信频次与延迟敏感度天差地别**：TP 在每一层 Transformer 的 Attention 与 MLP 后都要做两次强同步 **AllReduce / ReduceScatter+AllGather**，紧贴在计算关键路径上无法完全掩盖，极度依赖机内 **450~900 GB/s NVLink** 的超高带宽与微秒级延迟。
- 一旦跨机走 InfiniBand（~50 GB/s/NIC，比 NVLink 慢一个数量级），TP 通信瞬间吞噬 50%+ 算力；而 PP 跨机只在 Stage 边界发极小的点对点激活张量，DP/FSDP 的梯度规约则可以完美异步重叠在反向计算窗口中。

</details>

3. **`[L2]` 同样是降低单卡显存占用，ZeRO-2 升级到 ZeRO-3（FSDP Full Shard）通信量为什么从 $2\Psi$ 涨到 $3\Psi$？实际多机训练时什么场景下宁可用 ZeRO-2 / HSDP 也不用全跨机 ZeRO-3？**

<details><summary>参考思路与定量要点</summary>

- **通信量推导**：
  - **ZeRO-2**（分片优化器 + 梯度，参数完整驻留）：反向传播做一次 **Reduce-Scatter（$\Psi$）** 聚合梯度，优化器更新完做一次 **AllGather（$\Psi$）** 广播新参数，总通信 **$2\Psi$**。
  - **ZeRO-3**（参数也按 DP 分片）：前向传播每层用完即释放，需要额外多一次 **AllGather（$\Psi$）** 拉取参数，反向再拉一次 **AllGather（$\Psi$）** 并做 **Reduce-Scatter（$\Psi$）** 规约梯度，总通信 **$3\Psi$**（若开启梯度累积且不释放，可摊薄部分通信）。
- **选型边界**：当节点内/跨机互联带宽较弱（如无高速 IB 只有普通以太网）且模型参数加激活通过 TP/PP + ZeRO-2 已经放得下时，坚持用 **ZeRO-2 / HSDP（机内 Full Shard + 机间 Replicate）**，避免跨机频繁 AllGather 权重把计算拖进通信瓶颈。

</details>

4. **`[L2]` 面试官追问：“你的高并发推理网关突然涌入 5 倍流量，怎么防止整组集群因为排队雪崩导致 100% 请求全部超时？”**

<details><summary>参考思路与定量要点</summary>

- **核心原则：宁可优雅拒绝超载流量，也要保住队列内请求的 Goodput（SLO 达标率）**。
- **四层防线**：① **预测式准入控制（Early Rejection）**：网关结合后端队列 Prefill Tokens 与 KV 水位预测新请求 TTFT，一旦超过 SLO 直接快速返回 `429` 或切降级小模型；② **分层限流与优先级**：交互式线上 Agent 走高优通道，离线批量 Eval 走低优队列可被抢占；③ **Chunked Prefill 削峰**：避免突发长 Prompt 冻住所有正在生成的 Decode 请求；④ **前置指标弹性扩缩容**：基于等待队列 Token 斜率与 KV 水位（而非滞后的 `nvidia-smi` GPU 利用率）提前拉起镜像预热副本。

</details>

5. **`[L2]` 设计多租户 Coding Agent 沙箱时，如果业务同时要求“50ms 级秒开”与“防内核提权逃逸强隔离”，你如何在架构上兼得？**

<details><summary>参考思路与定量要点</summary>

- **单靠冷启动绝对做不到兼得，必须用“强隔离底座 + 快照预热池”**：
  - 隔离层选 **Firecracker MicroVM**（或 Kata Containers），每个租户独享独立精简 Linux 内核，杜绝共享宿主机内核的容器逃逸风险；
  - 延迟层靠 **Warm Pool + 内存快照恢复（Snapshot Restore）**：后台提前启动已挂载 Python/Node 运行时的 MicroVM 并冻结内存页，请求到达时基于 CoW（Copy-on-Write）按需加载内存页，可在 **30~60 ms** 内完成隔离交付，执行完毕直接销毁实例绝不跨租户复用，并强制外网出站走防 SSRF 的 Egress 白名单代理。

</details>

6. **`[L3]` 用 Roofline 模型定量推导 H100（BF16 989 TFLOPS, FP8 1979 TFLOPS, HBM 3.35 TB/s）上线性层 Decode 的临界批大小 $B^*$。为什么在 $B = 16$ 低并发时把权重从 BF16 量化到 FP8 几乎立竿见影提速 2×，而在 $B = 512$ 极高并发时依然有接近 2× 收益？**

<details><summary>参考思路与定量要点</summary>

- **临界批大小推导**：算术强度拐点 $I_{\text{ridge}} = F_{\text{peak}} / B_{\text{HBM}}$，H100 BF16 为 $989/3.35 \approx \mathbf{295\text{ FLOPs/B}}$，FP8 为 $1979/3.35 \approx \mathbf{590\text{ FLOPs/B}}$；Decode 线性层读入 $W \cdot s_w$ 字节执行 $2BW$ FLOPs，算术强度 $I(B) \approx 2B/s_w$，令 $I(B) = I_{\text{ridge}}$ 得临界批大小 $B^* = \frac{s_w I_{\text{ridge}}}{2} \approx \mathbf{295}$（BF16 与 FP8 下恰巧均约 295，但 FP8 纵轴屋顶翻倍！）；
- **低并发（$B=16 \ll 295$）**：严格处于 Memory-Bandwidth Bound，耗时由读取权重字节数决定，FP8 权重体积减半直接把单步时间压半（~2× 提速）；
- **高并发（$B=512 > 295$）**：跨过拐点进入 Compute Bound，耗时由 Tensor Core 峰值算力决定，H100 FP8 峰值算力（1,979 TFLOPS）恰好是 BF16（989 TFLOPS）的 **2×**，因此高并发同样收获近 2× 吞吐跃升！

</details>

7. **`[L3 · Staff 系统架构追问]` 假设你要从零设计一个支撑 50,000 DAU 的企业级“长程自主研发 Coding Agent 云平台”（单任务 15–30 轮、含仓库级代码检索 + 安全执行 `pytest` + 人工审批挂起 + 峰值 60 QPS LLM 推理），预算有限。请分三轮完成：1) 总体分层架构与核心跨层契约；2) 关键容量/延迟硬账本；3) 三类致命故障（5× 流量、沙箱逃逸/死循环、中途 Worker 宕机）的闭环兜底。**

<details><summary>参考思路与 Staff 三轮深度回答要点</summary>

- **第 1 轮（控制面 / 推理面 / 执行面三分离架构）**：
  - **Durable Harness 控制面**：基于 WAL 事件日志 + Append-Only `ContextCompiler`（工具字典强排序、动态元数据尾置、离散 Compaction），将长程等待（含人工审批数小时挂起）与无状态计算 Worker 彻底解耦，所有写操作（提 PR/改库/发通知）绑定确定性 `idempotency_key`；
  - **Agent-Aware 推理面**：入口走 Bounded-Load Prefix-Aware 网关（`prefix_hash` 粘性路由 + $\rho < 0.85$ 防热点），后端部署 SGLang/vLLM（FP8 权重/KV + XGrammar 零重试结构化解码 + 两阶段 `</think>` 护质量），并挂载 LMCache Host DRAM 池承接 2–15 s 工具等待期的溢出 KV；
  - **强隔离执行面**：Reasoning 与 Execution 物理分离，采用 **Firecracker MicroVM 内存快照暖池**（30–60 ms 交付）+ 只读基础仓库层 CoW 叠加 + 唯一 Egress 白名单代理。
- **第 2 轮（定量容量与延迟账本）**：
  - 按 70B-FP8（TP=2，单条 16K 共享 75% 前缀增量 KV ~0.65 GB）、60 QPS、平均驻留 10 s（Little's Law 活跃并发 $L = 600$），估算推理层约需 **60–68 张 H100**（或高性价比 H20/B200 异构配比），P95 TTFT 压在 `< 400 ms`，TPOT `< 25 ms`，每百万输出 Token 成本控制在 `$2` 左右；
  - 沙箱侧峰值并发 500 个代码执行槽（每槽 1 vCPU + 2 GB RAM），约需 16–20 台 64 vCPU/128 GB 通用 CPU 宿主机（含 20% 预热冗余），相比把昂贵 GPU 闲置在工具等待上省下数倍 TCO。
- **第 3 轮（三大生产故障闭环兜底）**：
  - **5× 流量洪峰**：网关依据队列等待 Token 预测 TTFT 触发 **Early Rejection**（保护在途 95% Goodput），同时按优先级队列降级离线批量任务、对非核心检索自动路由轻量 8B/32B 模型；
  - **沙箱恶意代码/死循环/SSRF**：MicroVM 独立内核隔绝提权、cgroup 锁死 `pids/cpu/mem/wall-time=30s`、超时销毁绝不复用回池、Egress 层硬封所有云元数据（`169.254.169.254`）与内网段；
  - **Worker 崩溃或 API 超时**：另一台无状态 Worker 从最近 WAL Checkpoint 毫秒级接管续跑，已落库的幂等工具调用直接返回缓存结果，严防重复提 PR/重复扣费；所有线上异常 Trace 自动沉淀进离线 Eval Harness 持续守护 `pass^3` 不回退。

</details>
