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
  - **利特尔法则（Little's Law，$L=\lambda W$）**：如果每秒来 5 位客人（$\lambda=5\text{ QPS}$），每位客人平均等 4 秒取餐（$W=4\text{ s}$），店里同一时刻必然有 $5 \times 4 = 20$ 位客人正在等（$L=20$ 并发）——算清这个数，冰柜和收银台就不会拍脑袋估错数量级！
- **极简可跑玩具（12 行纯 Python 30 秒口算 7B 模型单卡并发上限与 $/1M Tokens）**：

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
- [ ] 能在 60 秒内脱口手算 MHA/GQA/MLA 单 Token KV 显存、单卡最大并发与 Decode 理论带宽极限
- [ ] 能不查表写出混合精度训练 $16\Psi$ 构成、ZeRO-1/2/3 通信差异（$2\Psi$ vs $3\Psi$）、Ring-AllReduce 流量与 MFU 公式
- [ ] 牢记 HBM / NVLink / PCIe Gen4-5 / IB 400G 四级互联的带宽数量级差异及工程意义
- [ ] 能用 5 步白板法完整讲透高并发 LLM 推理平台（含 Chunked Prefill vs PD 分离与过载保护）
- [ ] 能设计多租户安全 Coding 沙箱平台（容器/gVisor/Firecracker 选型、暖池快照、Egress 防护）
- [ ] 能设计 Durable Agent 运行时与多轮分布式 KV Cache 池化架构（工具等待期分级策略与防热点）
- [ ] 能为 70B/MoE 模型规划百卡训练 5D 并行策略，并给出千卡级 Agentic RL 训推解耦方案

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node infra-sys-design` 观察红灯（`TODO`），在 `labs/exercise.py` 实现 KV 显存并发、Roofline 临界批大小、Little's Law、ZeRO/TP 通信与集群成本估算器直到全绿，再用 `--mode bugs` 复现 MHA/GQA 8× 误算与 ZeRO-3 漏算故障（参考实现见 `labs/solution.py`）。

### Lab 1：亲手凝练 1 页《定量速算卡》并用脚本交叉核验
- **执行步骤**：闭卷在 `./notes/back-of-envelope-cheatsheet.md` 写出不超过 1 页纸的速算卡片（推理显存/KV/TPOT、训练 $16\Psi$/ZeRO/PP/MFU、四级硬件带宽），然后用第 3 节 `infra_calc.py` 任选 3 组真实模型+显卡组合做口算 vs 程序校验。
- **定量验收标准**：闭卷手算结果与脚本输出误差 **< 10%**，单题口算用时 **< 2 分钟**。

### Lab 2：6 道高频系统设计 30 分钟限时白板演练
- **执行步骤**：对 2.2 节的 6 道高频系统设计题，每题开启 30 分钟倒计时，独立在 `./notes/sys-design/` 写出完整白板案（严格按 5 步结构：需求与 SLO → 估算资源账 → Mermaid 架构图 → 2 个子系统深挖 → 3 个极端故障与 Trade-off 问答）。
- **验收标准**：6 份文档全部具备真实数值计算过程（无空泛定性）与至少 2 组明确架构权衡对比。

## 7. 过关自检题（含折叠参考要点）

1. **现场口算：4 张 H100（80GB, 3.35 TB/s）以 TP=4、BF16 部署 Llama-3-70B（$L=80, n_{\text{kv}}=8, d_h=128$），平均上下文 16K，最多能同时扛多少条并发请求？单请求理论最高吐字速度上限是多少？**

<details><summary>参考思路与定量要点</summary>

- **权重显存**：$70.6\text{B} \times 2\text{B} \approx 141\text{ GB}$，TP=4 每卡约 $35.3\text{ GB}$。
- **可用 KV 显存**：每卡留 15% 余量（有效 68 GB），剩 $68 - 35.3 = 32.7\text{ GB/卡}$，4 卡合计可用 KV $\approx 130.8\text{ GB}$。
- **单条 16K KV**：$2 \times 80 \times 8 \times 128 \times 2\text{B} = 320\text{ KB/tok}$，$16384 \times 320\text{ KB} \approx 5.0\text{ GB/条}$ → 最大并发 $\approx \lfloor 130.8 / 5.0 \rfloor \approx \mathbf{26}$ 条。
- **理论极限吐字**：Decode 受限于读完整模型权重（$35.3\text{ GB/卡}$），单步下限 $\approx 35.3 / 3350 \approx 10.5\text{ ms}$（加上 TP AllReduce 通信约 12~14 ms），上限约 **70~95 tok/s**。

</details>

2. **面试官追问：“你的高并发推理网关突然涌入 5 倍流量，怎么防止整组集群因为排队雪崩导致 100% 请求全部超时？”**

<details><summary>参考思路与定量要点</summary>

- **核心原则：宁可优雅拒绝超载流量，也要保住队列内请求的 Goodput（SLO 达标率）**。
- **四层防线**：① **准入控制（Admission Control）**：网关结合后端队列 Prefill Tokens 与 KV 水位预测新请求 TTFT，一旦超过 SLO 直接快速返回 `429` 或切降级小模型；② **分层限流与优先级**：交互式线上 Agent 走高优通道，离线批量 Eval 走低优队列可被抢占；③ **Chunked Prefill 削峰**：避免突发长 Prompt 冻住所有正在生成的 Decode 请求；④ **弹性扩缩容预热**：基于队列积压斜率（而非滞后的 CPU/GPU 利用率）提前拉起镜像预热副本。

</details>

3. **在百卡训练 70B 模型时，为什么几乎所有团队都把 TP 严格限制在单机 8 卡以内，而宁愿把跨机留给 PP 或 DP/FSDP？**

<details><summary>参考思路与定量要点</summary>

- **通信频次与延迟敏感度天差地别**：TP 在每一层 Transformer 的 Attention 与 MLP 后都要做两次强同步 **AllReduce / ReduceScatter+AllGather**，紧贴在计算关键路径上无法完全掩盖，极度依赖机内 **450~900 GB/s NVLink** 的超高带宽与微秒级延迟。
- 一旦跨机走 InfiniBand（~50 GB/s/NIC，比 NVLink 慢一个数量级），TP 通信瞬间吞噬 50%+ 算力；而 PP 跨机只在 Stage 边界发极小的点对点激活张量，DP/FSDP 的梯度规约则可以完美异步重叠在反向计算窗口中。

</details>

4. **设计多租户 Coding Agent 沙箱时，如果业务同时要求“50ms 级秒开”与“防内核提权逃逸强隔离”，你如何在架构上兼得？**

<details><summary>参考思路与定量要点</summary>

- **单靠冷启动绝对做不到兼得，必须用“强隔离底座 + 快照预热池”**：
  - 隔离层选 **Firecracker MicroVM**（或 Kata Containers），每个租户独享独立精简 Linux 内核，杜绝共享宿主机内核的容器逃逸风险；
  - 延迟层靠 **Warm Pool + 内存快照恢复（Snapshot Restore）**：后台提前启动已挂载 Python/Node 运行时的 MicroVM 并冻结内存页，请求到达时基于 CoW（Copy-on-Write）按需加载内存页，可在 **30~60 ms** 内完成隔离交付，执行完毕直接销毁实例绝不跨租户复用。

</details>

5. **同样是降低单卡显存占用，ZeRO-2 升级到 ZeRO-3（FSDP Full Shard）通信量为什么从 $2\Psi$ 涨到 $3\Psi$？实际多机训练时什么场景下宁可用 ZeRO-2 也不用 ZeRO-3？**

<details><summary>参考思路与定量要点</summary>

- **通信量推导**：
  - **ZeRO-2**（分片优化器 + 梯度，参数完整驻留）：反向传播做一次 **Reduce-Scatter（$\Psi$）** 聚合梯度，优化器更新完做一次 **AllGather（$\Psi$）** 广播新参数，总通信 **$2\Psi$**。
  - **ZeRO-3**（参数也按 DP 分片）：前向传播每层用完即释放，需要额外多一次 **AllGather（$\Psi$）** 拉取参数，反向再拉一次 **AllGather（$\Psi$）** 并做 **Reduce-Scatter（$\Psi$）** 规约梯度，总通信 **$3\Psi$**（若开启梯度累积且不释放，可摊薄部分通信）。
- **选型边界**：当节点内/跨机互联带宽较弱（如无高速 IB 只有普通以太网）且模型参数加激活通过 TP/PP + ZeRO-2 已经放得下时，坚持用 **ZeRO-2 / HSDP（机内 Full Shard + 机间 Replicate）**，避免跨机频繁 AllGather 权重把计算拖进通信瓶颈。

</details>
