---
id: cluster-net-fault-k8s
title: 万卡网络、容错与调度
titleEn: Cluster Net, Fault & K8s
stage: 扩展剖析层
stageEn: Scale & Profiling
stageOrder: 3
order: 3
prereqs: [nccl-3d-parallel, blackwell-cute-fp4]
crossPrereqs: [container-primitives]
status: todo
deliverable: 实现 Rail-Optimized Fat-Tree 拓扑延迟模拟、GPU SDC/NCCL 故障诊断、异步检查点与 K8s Gang 调度器
---

# 万卡网络、容错与调度

> **为什么要学**：在 8 卡单机上，GPU 一年坏不了一次，模型跑完直接落盘即可；但当你把 **16,384 张 GPU（2,048 台服务器）** 绑成一套同步训练巨阵，物理世界立刻变脸——平均每 **2–3 小时** 就会坏一张卡或闪断一根光模块、一颗“静默算错比特（SDC）”的幽灵卡就能悄无声息污染全集群梯度、一次同步存盘会让上万张显卡集体干等 5 分钟，而默认 Kubernetes 逐 Pod 调度更是会瞬间制造全集群 GPU 死锁！本节聚焦万卡级训练基础设施的四大硬核支柱：**轨道优化网络拓扑、全谱系故障容错、两阶段异步检查点与 K8s Gang 成组调度**。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：万卡集群不是“把单机复制两千遍”，而是用 **Rail-Optimized 专用高速网** 消灭跨机拥塞、用 **自动化体检与心跳隔离** 分钟级踢出坏卡与幽灵慢卡、用 **内存缓冲两阶段异步存盘** 把停机开销压到 2 秒，并用 **K8s 成组原子调度（Gang Scheduling）** 杜绝两个大作业互相抢半张门票卡死！
- **生活类比**：
  - **Rail-Optimized 轨道优化拓扑**：把 32 支 8 人划船队连在一起比赛；与其把每条船的 8 个人全挤进同一个中转站再四处换乘，不如给所有船的“1 号桨手、2 号桨手、…、8 号桨手”各自修一条直达专道（Rail Leaf）——同号桨手跨船对齐步调（DP AllReduce）只需 **1 跳直达**，完全不堵主干道！
  - **GPU SDC（静默数据损坏）**：交响乐团里坏了一把小提琴断弦（ECC/XID 报错）立刻能听见；最可怕的是某把琴音准偷偷偏了半度却不出声报错（SDC），整个乐团跟着合奏全部跑调！必须靠体检校验和跨声部中位数比对把跑调员精准请出场。
  - **两阶段异步检查点**：写长篇小说怕突然停电，同步存盘就像每写半小时就停笔等快递把原稿寄去异地金库（耽误 5 分钟）；两阶段异步存盘是先花 **2 秒** 把稿子复印塞进身边抽屉（主机 RAM），立刻继续写下一章，让助理后台慢慢寄金库！
  - **K8s Gang Scheduling（成组调度）**：餐厅只剩 8 张空桌，同时来了两桌 8 人聚餐团。如果服务员见人就往里领（逐 Pod 调度），A 团坐了 4 张、B 团坐了 4 张，谁都凑不齐人开不了席，两团人活活饿死；**Gang 调度** 坚持“要不一口气给 A 团全排满 8 张桌开席，B 团门口排队”，彻底消灭死锁！
- **16 行零依赖可跑玩具**（用 Young-Daly 公式直观感受万卡集群 MTBF 与同步 vs 异步检查点的 Goodput 天壤之别）：

```python
import math

# 16,384 GPU (2,048 台 8-GPU 节点), 单节点 MTBF = 4320 小时 (~6个月)
num_nodes, node_mtbf_h, recovery_min = 2048, 4320.0, 6.0
tf_min = (node_mtbf_h / num_nodes) * 60.0  # 全集群平均每 ~126.6 分钟必遇一次故障!

def eval_ettr(stall_min: float) -> tuple[float, float]:
    tau = math.sqrt(2.0 * stall_min * tf_min)  # Young-Daly 最优检查点周期 (分钟)
    ettr = (1.0 - stall_min / tau) / (1.0 + (0.5 * tau + recovery_min) / tf_min)
    return tau, ettr

tau_sync, ettr_sync = eval_ettr(stall_min=4.0)      # 同步写远程存储: 停机 4 分钟
tau_async, ettr_async = eval_ettr(stall_min=0.04)   # 两阶段异步写 RAM: 仅停顿 2.4 秒!
print(f"万卡集群联合 MTBF = {tf_min/60:.2f} 小时 (每 {tf_min:.0f} 分钟必坏一台!)")
print(f"同步存盘 (停4min)  : 最优间隔={tau_sync:.1f} min -> 有效算力 ETTR = {ettr_sync:.1%}")
print(f"异步存盘 (停2.4s)  : 最优间隔={tau_async:.1f} min -> 有效算力 ETTR = {ettr_async:.1%} (多救回 {(ettr_async-ettr_sync)*100:.1f}% 万卡算力!)")
```

- **进入本节前记住这 3 个词**：
  1. **Rail-Optimized 轨道优化拓扑**：同号 GPU 跨节点直连同一 Rail Leaf，让 DP AllReduce 仅 1 跳直达不争 Spine；
  2. **SDC 静默损坏与两阶段异步检查点**：识别不报错却污染梯度的幽灵坏卡，并用 GPU$\to$RAM 秒级快照 + 后台刷盘把万卡 ETTR 拉上 95%+；
  3. **K8s Gang Scheduling（成组原子调度）**：`All-or-Nothing` 配额锁定 + 拓扑感知放置，彻底根除分布式作业互相占卡死锁。

### 0.4 初学者常见误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） |
| :--- | :--- |
| **误区 1**：单台 GPU 服务器平均 6 个月才坏一次，所以 2,048 台服务器组成的万卡集群顶多一周才故障一次。 | 同步训练任意一台挂掉全集群就停摆，联合故障率呈线性叠加：$\text{MTBF}_{\text{cluster}} = 4320\text{ h} / 2048 = \mathbf{2.1\text{ 小时}}$！Meta Llama-3 16K 集群实测平均每 **3.1 小时** 必发生一次非计划中断，容错自动化不是锦上添花而是生死底线。 |
| **误区 2**：同步存盘到对象存储只花 4 分钟，每半小时存一次才占 13% 时间，没必要折腾异步检查点。 | 漏算了故障后的**平均回滚损失 $\tau/2$**！在 $T_f = 126\text{ min}$ 的万卡集群下，同步存盘 4 分钟会把 Young-Daly 有效算力 **ETTR 直接砸低到 74.5%**（相当于白烧 **4,100+ 张 H100**！）；换成 2.4 秒两阶段异步快照可立刻把 ETTR 救回 **93%–96%**！ |
| **误区 3**：检测 GPU 静默算错（SDC）只要算全部 Rank 梯度范数的“均值 + 3 倍标准差”报警就行。 | **致命统计陷阱（Masking Effect）！** 一旦某颗 SDC 坏卡爆出一个 $10\times$ 离群梯度，它会把全体样本的**均值和标准差同时撑爆**，导致它自己反而落回 $3\sigma$ 安全线以内漏报！工业检测必须使用抗离群值的 **中位数 + MAD（中位数绝对偏差）**。 |
| **误区 4**：默认 Kubernetes `kube-scheduler` 配合 PyTorchJob 就能稳定托管多团队大集群分布式训练。 | 原版 `kube-scheduler` 逐个独立调度 Pod，不仅会让两个大作业各抢走一半 GPU 陷入 **100% 互锁死锁**，还会把同一作业的节点随机撒到机房各个 Spine 机柜下引爆网络拥塞！生产必须上 **Volcano / Kueue（Gang + TAS 拓扑感知）**。 |
| **误区 5**：检查点重启后只要成功 `load_state_dict` 载入模型权重，训练就无缝接上了。 | 只载权重连第一关都过不了！漏存 **优化器动量 $m,v$、LR 调度器步数、每 Rank RNG 种子与 `StatefulDataLoader` 游标** 会造成恢复后学习率回跳预热期、数据重头复读污染分布与瞬时 Loss Spike！ |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

随着预训练规模从千卡迈向 **16K–100K+ GPU**，系统瓶颈从“单卡算子 MFU”剧烈转移到 **“集群级有效产出 Goodput = MFU × ETTR”**：

1. **故障频率随节点数线性爆炸（单点概率乘以 $M$）**：
   设单台 8 卡 GPU 节点的泊松故障率为 $\lambda_0 = 1 / \text{MTBF}_{\text{node}}$，对于由 $M$ 台节点组成的同步训练作业（任意一台节点挂掉，全部 $8M$ 张卡的 NCCL 集合通信立刻锁死停摆），联合故障间隔为：

   $$
   \text{MTBF}_{\text{cluster}} = \frac{\text{MTBF}_{\text{node}}}{M}
   $$

   Meta 在 *The Llama 3 Herd of Models* 中披露了极其震撼的真实生产账本：16,384 张 H100 连续 54 天训练共遭遇 **419 次非计划故障**（平均每 **3.1 小时** 一次），其中 **GPU HBM ECC/XID 故障占 58.7%**、网络光模块/交换机故障占 ~10%、主机内存/NVMe/电源等占其余部分。若每次重启与回滚白扔 30 分钟，光故障就会吃掉 **20%–35% 的千万美元算力**！
2. **网络大象流拥塞与 RoCEv2 PFC 死锁**：
   传统数据中心以太网面向微服务“老鼠流（短小随机包）”，但 LLM 训练的 AllReduce / All-to-All 是极度同步的 **周期性大象流（Elephant Flows）**。当多对 GPU 流量在 Spine 交换机上因 ECMP 五元组哈希碰撞挤进同一端口时，队列瞬间打满——在无损以太网 RoCEv2 上会向上游发射 **PFC（Priority Flow Control）PAUSE 暂停帧**，一旦形成环路或受害流扩散就会演变成整座机房的网络瘫痪（PFC Deadlock）！
3. **默认 K8s 调度器的分布式死锁与碎片陷阱**：
   原版 `kube-scheduler` 逐个独立调度 Pod，对分布式训练存在两大硬伤：① **成组死锁（Partial-Allocation Deadlock）**：多个大作业互相瓜分剩余 GPU 谁也凑不齐 `WORLD_SIZE`；② **拓扑盲视（Topology Blindness）**：把本应放进同一 32 节点 Rail Pod 的 16 台训练节点随机撒到机房 16 个不同 Spine 机柜下，白白把通信延迟拉高 $3\times$ 且引爆 Spine 拥塞。

```mermaid
flowchart TB
    K8S["K8s Gang 调度器 (Kueue / Volcano)<br/>All-or-Nothing 防死锁 + Rail 拓扑感知放置"] --> NET["Rail-Optimized Fat-Tree 网络<br/>机内 NVLink (0跳) | 同Rail DP (1跳) | 跨Rail Spine (3-5跳)"]
    NET --> RUN["万卡同步训练步进"]
    RUN -->|"每 5-15 min 仅停 2 秒"| CKPT["两阶段异步检查点<br/>1) GPU->本机 RAM 极速快照<br/>2) CPU 后台异步刷盘 S3/Lustre"]
    RUN --> MON["全谱系健康探针<br/>XID/ECC + NCCL 心跳 + MAD 慢卡/SDC 检测"]
    MON -->|"捕获异常卡/慢节点"| REC["节点隔离 (Cordon/Taint) + 热备节点替换<br/>从最新异步快照分钟级续训 (ETTR > 95%)"]
    REC --> K8S
```

## 2. 核心原理深挖

### 2.1 Rail-Optimized Fat-Tree 网络拓扑与 IB vs RoCEv2 权衡

在每台 8×GPU（配 8 张 400 Gbps NIC）的 AI 服务器集群中，**Rail-Optimized（轨道优化）** 打破了“一台服务器所有网口连同一台机柜顶 ToR 交换机”的传统布线：
- **拓扑构造**：以每 32 台服务器（256 GPU）为一个标准 SU（Scalable Unit / Pod），配置 **8 台独立的 Rail Leaf 交换机**（$R_0, R_1, \dots, R_7$）；每台服务器的第 $k$ 号 GPU 对应的第 $k$ 号 NIC **严格连往第 $k$ 号 Rail Leaf**；所有 8 台 Rail Leaf 上行再以 Fat-Tree 全互联方式连到 Spine 层。
- **三级通信跳数与带宽延迟账本**：
  1. **Tier 0 — 机内同节点（NVLink / NVSwitch）**：0 跳网络交换机，$900\text{ GB/s}$（H100）至 $1800\text{ GB/s}$（B200），承载最高频的 **TP AllReduce** 与单机内 **EP**；
  2. **Tier 1 — 跨节点同 Rail（同一 Pod 内 `src_gpu == dst_gpu`）**：仅 **1 跳 Leaf 交换机**，满血 $50\text{ GB/s}$ (400 Gbps) 无超售直达！这完美契合了 3D 并行中 **DP AllReduce 与 PP P2P 通信绝大部分都发生在同号 Rank 之间** 的物理规律！
  3. **Tier 2 — 跨 Rail 或跨 Pod（如全局 MoE All-to-All）**：必须上行经过 Spine 甚至 Core 层（同 Pod 跨 Rail 为 **3 跳**：Leaf $\to$ Spine $\to$ Leaf；跨 Pod 为 **5 跳**），若 Spine 存在超售比 $r_{\text{over}} > 1$ 或遭遇 ECMP 哈希极化碰撞，有效带宽会折损为 $B_{\text{nic}} / r_{\text{over}}$。

**InfiniBand vs RoCEv2（以太网 RDMA）核心架构对照**：

| 维度 | InfiniBand (NDR 400G / XDR 800G) | RoCEv2 (400G/800G 以太网, 如 Spectrum-X / Arista) |
| :--- | :--- | :--- |
| **流控与无损机制** | 原生链路级信用流控（Credit-based Flow Control，**天然不丢包**） | 依赖 **ECN + DCQCN** 拥塞控制 + **PFC** 兜底（参数误配易引发 PFC 暂停帧风暴） |
| **负载均衡抗哈希极化** | 硬件原生 **Adaptive Routing（逐包/逐流自适应绕路）** + SHARP 网内归约 | 传统 5 元组 ECMP 极易发生大象流碰撞；新一代依赖 **Packet Spraying + 网卡乱序重排** |
| **成本与供应链生态** | 性能标杆但厂商单一、采购与光模块成本高 | 开放多厂商生态，大规模自建集群（如 Meta Llama-3 RoCEv2 集群）性价比极优 |

### 2.2 全谱系硬件故障诊断：XID/ECC、NCCL 挂死、慢节点与静默数据损坏（SDC）

把万卡运维中最棘手的四类故障放到统一诊断框架下：

1. **显性硬件故障（XID / HBM ECC DBE）**：
   - 单比特错（SBE）可被 ECC 自动纠正，但高频率 SBE 往往是显存颗粒彻底报废的前兆；
   - 一旦发生双比特不可纠正错（**DBE > 0**，触发 XID 48/95）或 PCIe 掉卡（XID 79），该节点必须立刻标记 `Cordon/Taint` 退出训练并送修。
2. **NCCL 集合通信挂死（Hang & Flight Recorder）**：
   - 某个节点的 NIC 丢包卡死、进程死锁或 CPU 饥饿，会导致其余上万张卡全部死等在同一个 `AllReduce` 栅栏上，GPU 利用率掉到 0% 却仍满功耗烧电（GPU 空旋在 `ncclKernel` 轮询里！）。
   - 生产环境开启 `TORCH_NCCL_TRACE_BUFFER_SIZE`（PyTorch **Flight Recorder**）在环形内存缓冲中记录每步 Collective 序号与心跳时间：当某 Rank 心跳滞后超时（如 `heartbeat_age_s > 60s`），监控控制面对比各 Rank 滞留的最新 Collective ID，一秒精准锁死“唯一没进门的肇事卡”！
3. **慢节点拖尾（Straggler）**：
   - 同步训练的每步时间服从**木桶最慢律**：$T_{\text{step}} = \max_{r} T_{\text{step}}^{(r)}$。一颗因为散热降频（Thermal Throttling，时钟从 1.98 GHz 掉到 900 MHz）或 PCIe 降级（Gen5 掉到 Gen3）而变慢 $2\times$ 的单卡，就能让另外 16,383 张卡每步白等一倍时间！通过对比所有 Rank 步时与中位数比值（`step_time > 1.5 * median`）即可实时抓出慢卡。
4. **静默数据损坏（Silent Data Corruption, SDC）**：
   - 最危险的“幽灵故障”：计算单元在无任何硬件报错的情况下产出错误浮点结果。
   - **鲁棒检出方法**：① 离线/热身阶段对所有卡跑固定种子的确定性矩阵乘校验和对比；② 在线对同构校验步骤或各 DP 副本的本地梯度范数/校验和做 **中位数绝对偏差（MAD）** 异常检测（相比均值/标准差，中位数与 MAD 绝不会被单个飙出 $10^6$ 的 SDC 离群值拉偏！）：

     $$
     \text{MAD} = \operatorname{median}_i \left|x_i - \operatorname{median}(x)\right|, \qquad \left|x_i - \operatorname{median}(x)\right| > k \cdot \max(1.4826 \cdot \text{MAD},\; \epsilon)
     $$

### 2.3 Young-Daly 最优检查点周期与两阶段异步 Checkpointing 数学

设集群总节点数 $M$、单节点 $\text{MTBF}_{\text{node}}$，则集群平均故障间隔 $T_f = \text{MTBF}_{\text{node}} / M$。每次存盘导致 GPU 暂停的时间为 $C_{\text{stall}}$，每次故障恢复（发现+驱逐+热备拉起+载入快照）耗时为 $T_{\text{rec}}$。在检查点周期 $\tau$ 下：
- 单位时间花在存盘暂停的比例约为 $C_{\text{stall}} / \tau$；
- 每次故障发生时间在周期 $[0, \tau]$ 上均匀分布，平均回滚白干的工作量为 $\tau / 2$，加上重启恢复耗时 $T_{\text{rec}}$，总无效耗时占比为 $\frac{\tau/2 + T_{\text{rec}}}{T_f}$。

由此得到万卡集群的 **有效训练时间占比（ETTR / Goodput）** 与 **Young-Daly 最优检查点间隔 $\tau^*$**：

$$
\text{ETTR}(\tau) = \frac{1 - C_{\text{stall}} / \tau}{1 + \dfrac{\tau / 2 + T_{\text{rec}}}{T_f}}, \qquad \tau^* = \sqrt{2 \cdot C_{\text{stall}} \cdot T_f}
$$

**代入定量对比**（$M = 2048$ 节点，$T_f = 126.6\text{ min}$，$T_{\text{rec}} = 6\text{ min}$，每节点需保存优化器+权重切片 $60\text{ GB}$）：
- **传统同步写对象存储**（每节点分摊写带宽 $0.25\text{ GB/s}$ $\Rightarrow C_{\text{stall}} = 4.0\text{ min}$）：最优间隔 $\tau^* \approx 31.8\text{ min}$，每次坏机平均丢 16 分钟进度 + 4 分钟存盘停顿，**$\text{ETTR} \approx 74.5\%$**（1/4 集群算力直接打水漂！）；
- **两阶段异步检查点**（阶段一经 $25\text{ GB/s}$ PCIe 写本机 Pinned RAM $\Rightarrow C_{\text{stall}} = 2.4\text{ s} = 0.04\text{ min}$，阶段二 CPU 线程后台异步上传 S3/Lustre 零阻塞 GPU）：最优间隔 $\tau^* \approx \mathbf{3.2\text{ min}}$，每次坏机平均仅丢 1.6 分钟进度，**$\text{ETTR} \approx 93.0\%\text{–}95.5\%$**！在 16,384 卡规模下，仅此一项优化就能直接省出相当于 **3,000+ 张 H100** 的有效算力！

### 2.4 Kubernetes GPU 编排：Device Plugin / DRA 与 Gang Scheduling

| 机制 / 组件 | 解决的集群痛点 | 核心工作原理 |
| :--- | :--- | :--- |
| **GPU Operator / Device Plugin** | 容器安全挂载宿主机 CUDA 驱动、NVLink 与 GPU 设备节点 | 扩展 `kubelet` 上报 `nvidia.com/gpu` 整数资源并注入设备挂载 |
| **K8s DRA (Dynamic Resource Allocation)** | 旧 Device Plugin 无法表达 NVLink/NVSwitch 拓扑、MIG 与多网卡亲和 | 通过 `ResourceClaim` 与结构化参数按硬件拓扑精确申领异构设备组合 |
| **Gang Scheduling (Volcano / Kueue)** | 默认逐 Pod 调度引发多作业各占一半卡互相死锁 | 维护 `PodGroup(minAvailable)`，只有一次性凑齐全部 Pod 才原子放行，否则整组排队 |
| **TAS (Topology-Aware Scheduling)** | 分布式 Pod 被随机打散到不同 Spine/Pod 引发网络拥塞 | 按机柜/Rail Group/NVLink 域打分，优先把同一作业的所有节点紧密封装进同一 Rail Pod |

### 2.5 端到端手算案例（Worked Numerical Walkthrough）

让我们把一座真实的 **16,384×H100 超级集群（2,048 台 8-GPU 服务器，划为 64 个 32 节点 Rail Pod，单节点 $\text{MTBF}=4320\text{ h}$，每节点检查点切片 $60\text{ GB}$）** 的三笔生死硬账算透：

1. **手算一：Rail-Optimized 跳数与带宽账本（同 Pod vs 跨 Pod）**
   - 机内 `GPU 0 ↔ GPU 7`（TP=8）：走 NVSwitch，**0 跳网络交换机**，$900\text{ GB/s}$ 双向；
   - 同 Rail Pod 内 `Node 0 GPU 3 ↔ Node 15 GPU 3`（DP / PP 同号卡）：直连 `Rail Leaf #3`，仅 **1 跳交换机**，独享满血 **$50\text{ GB/s}$** 无 Spine 超售；
   - 跨 Pod 且跨 Rail `Node 0 GPU 3 ↔ Node 500 GPU 6`（全局 MoE All-to-All）：须穿越 `Leaf → Spine → Core → Spine → Leaf` 共 **5 跳**，若 Spine/Core 存在 `2:1` 超售，有效带宽被折半至 **$25\text{ GB/s}$** 且抖动剧增。

2. **手算二：Young-Daly 万卡集群 ETTR 账本（同步存盘 vs 两阶段异步存盘）**
   - 集群联合故障间隔：$T_f = \frac{4320\text{ h}}{2048} = 2.109\text{ h} = \mathbf{126.6\text{ min}}$；设故障探测 + 热备拉起恢复耗时 $T_{\text{rec}} = 6.0\text{ min}$：
   - **传统同步写对象存储**（分摊带宽 $0.25\text{ GB/s} \Rightarrow C_{\text{stall}} = 60 / 0.25 = 240\text{ s} = \mathbf{4.0\text{ min}}$）：

     $$
     \tau^*_{\text{sync}} = \sqrt{2 \times 4.0 \times 126.6} = \mathbf{31.8\text{ min}}, \qquad \text{ETTR}_{\text{sync}} = \frac{1 - 4.0/31.8}{1 + (15.9 + 6.0)/126.6} = \mathbf{74.5\%}
     $$

     （有效算力仅相当 12,206 张卡，**凭空白烧 4,178 张 H100**！）
   - **两阶段异步检查点**（阶段一经 $25\text{ GB/s}$ PCIe 拷进本机 Pinned RAM $\Rightarrow C_{\text{stall}} = 60/25 = 2.4\text{ s} = \mathbf{0.04\text{ min}}$）：

     $$
     \tau^*_{\text{async}} = \sqrt{2 \times 0.04 \times 126.6} = \mathbf{3.18\text{ min}}, \qquad \text{ETTR}_{\text{async}} = \frac{1 - 0.04/3.18}{1 + (1.59 + 6.0)/126.6} = \mathbf{93.1\%}
     $$

     （若配热备秒级容器拉起把 $T_{\text{rec}}$ 压到 $2\text{ min}$，ETTR 飙升至 **$96.1\%$**，一举救回 **3,500+ 张 H100** 的千万美元算力！）。

3. **手算三：为什么 MAD 能狙杀 SDC 而 Mean+Std 会惨遭致盲？**
   - 取第 3 节 16 个 DP Rank 的梯度范数（15 张健康卡在 `1.238–1.243`，唯有 `Rank 11` 发生 SDC 飙至 **`8.750`**）：
     - **传统 Mean / Std**：均值被拉偏至 `1.709`、标准差被撑爆至 `1.878` $\Rightarrow z_{11} = (8.750 - 1.709) / 1.878 = \mathbf{3.75\sigma}$（如果告警阈值设 $4\sigma$ 或 $6\sigma$，直接 **100% 漏报**！）；
     - **鲁棒 Median / MAD**：中位数纹丝不动 `1.2405`，$\text{MAD} = 0.0015$，折算标准差 $\sigma_{\text{rob}} = 1.4826 \times 0.0015 = 0.00222$ $\Rightarrow z_{\text{rob}, 11} = |8.750 - 1.2405| / 0.00222 = \mathbf{3,377\sigma}$——精准狙杀零误报！

### 2.6 万卡网络、容错与 K8s 编排决策树及权衡矩阵

```mermaid
flowchart TD
    START["万卡级 AI 集群架构设计与运行时自治"] --> NET["网络层决策: IB vs RoCEv2"]
    NET -->|"极致低抖动 / 预算充裕"| IB["InfiniBand NDR/XDR + Rail-Optimized<br/>硬件信用流控 + Adaptive Routing + SHARP"]
    NET -->|"超大规模自建 / 成本与供应链优先"| ROCE["RoCEv2 以太网 + Rail-Optimized<br/>必须严配 ECN < PFC 阈值 + Packet Spraying 防死锁"]
    START --> FAULT["运行时故障自治分类"]
    FAULT -->|"XID 48/79 或 DBE ECC > 0"| CORDON["Fail-Stop 显性故障: 秒级 Cordon/Taint + 热备顶替"]
    FAULT -->|"Watchdog 超时 Hang 死"| FLR["NCCL Flight Recorder 比对 Collective ID 锁肇事卡"]
    FAULT -->|"步时中位数偏差 > 1.5x 或 MAD 离群"| STRAG["Straggler 慢卡 / SDC 幽灵卡: 自动隔离 + 离线 GEMM 体检"]
    START --> SCHED["K8s 编排层决策"]
    SCHED --> GANG["Kueue / Volcano Gang (All-or-Nothing) + TAS 拓扑封装<br/>+ 两阶段 PyTorch DCP Async Save + StatefulDataLoader"]
```

| 集群治理维度 | 朴素单机思维（必翻车） | 万卡工业标准（95%+ ETTR） | 核心量化提升 |
| :--- | :--- | :--- | :--- |
| **网络布线** | 8 口全接本机柜单台 ToR | **Rail-Optimized Fat-Tree** | 同 Pod DP/PP 降为 **1 跳直达**，Spine 拥塞大降 |
| **检查点存盘** | 同步阻塞写 S3/Lustre（3–5 min） | **GPU→RAM 两阶段异步 DCP**（2–3 s） | 16K 卡 ETTR 从 **~75% 跃升至 95%+** |
| **故障定位** | 人工翻 16K 份日志猜谁挂了 | **DCGM + Flight Recorder + MAD 探针** | 定位耗时从小时级压到 **< 60 秒** |
| **K8s 多租调度** | 原生 `kube-scheduler` 逐 Pod | **Gang + TAS + DRA** | 彻底消灭互锁死锁与跨 Spine 碎片放置 |

### 2.7 生产级排障实录（Production War Stories & Debugging Playbook）

#### 事故一：RoCEv2 万卡集群突发 PFC 暂停帧风暴，512 张 GPU 网络瞬间全网假死！
- **现场症状**：一套新建 400G RoCEv2 集群跑 512 卡 AllReduce 时，每到梯度同步瞬间整个 Pod 吞吐跌到 `0 GB/s`，交换机告警疯狂刷屏 `PFC Pause Frame Storm`，甚至连带波及同 Leaf 下的无辜作业。
- **排查根因**：查交换机 QoS 配置发现低级致命误配——**ECN 拥塞标记水线（`K_min/K_max`）被设得比 PFC XOFF 暂停水线还高**！流量还没来得及触发 ECN 通知网卡降速（DCQCN），交换机缓存就已经爆仓疯狂向上游连发 PFC PAUSE 帧，多路大象流经由传统 5 元组 ECMP 哈希碰撞形成跨交换机死锁环路！
- **根治方案**：① 严格按 **`ECN K_min < ECN K_max < PFC XOFF < Buffer Limit`** 阶梯重配交换机水线，开启 PFC Watchdog（死锁超 100 ms 自动丢包破环）；② 在支持的新一代网卡/交换机上开启 **Packet Spraying / E-ECMP** 打散大象流哈希极化。

#### 事故二：周末把两个 128 卡训练作业同时提交到原版 K8s 集群，周一回来发现 128 张 H100 白烧了 48 小时 0 产出！
- **现场症状**：集群共 16 台 8-GPU 节点（128 卡），周五下班前两支团队各提交了一个需要 128 卡的 PyTorchJob；周一检查发现两个作业全处于 `Running` 状态，但训练步数全都卡在 `Step 0`，GPU 功耗低迷、算力产出为 0。
- **排查根因**：原版 `kube-scheduler` 按 Pod 创建时间交错放行——Job A 抢到 8 台机（64 卡），Job B 抢到另 8 台机（64 卡），两个作业都在 `ncclCommInitRank` 处苦等剩下的 64 个 `Pending` Pod 永远起不来，形成教科书级 **部分分配死锁**！
- **根治方案**：全面接入 **Kueue / Volcano Gang Scheduling**，为所有分布式训练强制绑定 `PodGroup(minAvailable = WORLD_SIZE)` 并叠加 **TAS（Topology-Aware Scheduling）**，确保一次性凑齐整组同 Rail Pod 才原子占卡。

#### 事故三：千卡 70B 训练故障恢复后，前 200 步 Loss 先莫名飙高 0.4 又诡异暴跌 0.6，最终评测全面退化！
- **现场症状**：作业在第 12,000 步遇 XID 79 自动从异步检查点拉起继续训练；值班人员看到权重成功加载、`step=12000` 接着跑就安心去睡了；第二天看曲线发现恢复后 Loss 先跳升又反常暴跌（远低于历史趋势）。
- **排查根因**：恢复审计揪出双重状态遗漏：① 异步保存时只存了模型与优化器权重，**漏存了 `LR Scheduler` 步数与 `StatefulDataLoader` 游标**！重启后学习率突然退回高值或重置 Warmup 引发尖峰，紧接着 DataLoader 从第 0 个分片重新读了一遍前 12,000 步已经背熟的旧数据导致 Loss 虚假暴跌过拟合！
- **根治方案**：强制执行检查点 **状态原子性契约**（权重 + 优化器 + LR 调度器 + RNG + `StatefulDataLoader` 游标同属同一 Optimizer Step 且全分片就绪后才原子落盘 `_SUCCESS` 标记），并用第 3 节的 100 步“连续跑 vs 第 50 步重启跑”逐位回归测试作为 CI 门禁！

## 3. 工程实战与最小可运行代码

下面这段纯 Python 脚本演示了万卡集群中最具冲击力的两项核心现象：① 传统逐 Pod 调度如何让两个 64 卡作业 **100% 死锁**，而 Gang 调度完美实现满载无死锁；② 用鲁棒 **MAD** 算法从 16 张卡中一秒抓出隐藏极深的 **SDC 幽灵算错卡**：

```python
# save as: gang_and_sdc_demo.py
import statistics


def demo_gang_vs_naive_deadlock():
    # 集群共 8 台 8-GPU 节点 = 64 张 GPU；同时来了两个各需 8 个 Pod (64 GPU) 的训练作业
    free_naive = [8] * 8
    # 朴素轮询逐 Pod 调度: Job A 与 Job B 交替各抢走 4 台节点 (32 GPU)
    alloc_a, alloc_b = 0, 0
    for i in range(8):
        if i % 2 == 0: alloc_a += free_naive[i]; free_naive[i] = 0
        else:          alloc_b += free_naive[i]; free_naive[i] = 0
    print(f"[朴素逐 Pod 调度] Job A 占 {alloc_a}/64 卡, Job B 占 {alloc_b}/64 卡 -> 双双卡死在 ncclInit, 有效利用率 0%!")

    # Gang Scheduling (All-or-Nothing): 先整组满足高优 Job A (64/64 卡满血起跑), Job B 零占用排队
    print(f"[K8s Gang 调度  ] Job A 原子获批 64/64 卡立刻开训, Job B Pending 排队 -> 有效利用率 100%, 零死锁!")


def demo_mad_sdc_detection():
    # 16 个 DP Rank 跑确定性校准步的梯度 L2 范数: Rank 11 发生静默比特翻转 (SDC)!
    norms = [1.241, 1.239, 1.242, 1.240, 1.238, 1.241, 1.243, 1.239,
             1.240, 1.242, 1.239, 8.750, 1.241, 1.240, 1.238, 1.242]
    med = statistics.median(norms)
    mad = statistics.median([abs(x - med) for x in norms])
    sigma_rob = max(1.4826 * mad, 1e-6)
    suspects = [r for r, x in enumerate(norms) if abs(x - med) > 6.0 * sigma_rob]
    print(f"[鲁棒 MAD SDC 检测] 中位数={med:.3f}, 鲁棒标准差={sigma_rob:.4f} -> 精准锁定 SDC 幽灵卡: Rank {suspects}!")


if __name__ == "__main__":
    demo_gang_vs_naive_deadlock()
    demo_mad_sdc_detection()
```

### 恢复后，下一步训练是否接得上

把检查点定义为「第 50 次优化器更新已完成，下一次要提交第 51 次更新」。此时一起保存权重、优化器动量、学习率调度器、已完成步数、各进程随机数状态、数据采样或加载器的进度；使用动态损失缩放时还要保存缩放器。若在梯度累积中途保存，还须保存未提交的梯度与微批位置。初次实现可以只选优化器更新结束的边界。异步保存的这一组状态须来自同一步，所有分片就绪后再将该版本标成可恢复。

**练习。** 固定种子、模型、数据顺序和卡数，做两次 100 步短训练。一次连续执行，一次在第 50 步保存并重新启动进程。从第 51 步开始并排记录样本编号、学习率、损失与一次更新后的参数。下一批样本重回第一批，先查采样器或预取进度；样本相同但学习率回到预热期，先查调度器；两者一致再查随机数与动量。能装载权重只能通过第一层检查。

更换卡数后，分片边界和浮点归约顺序都可能改变。先约定全局批大小和末批的填充或丢弃规则，核对恢复前后的全局样本序列与预期重复数，再按约定误差比较损失。留一张对照表说明哪些差异源于批次策略。[PyTorch 分布式检查点](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) · [TorchData 读取进度](https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html)

**预期定量输出对照表（`gang_and_sdc_demo.py` & 16K×H100 集群可靠性账本）**：

| 验证维度 | 朴素做法（缺陷） | 万卡标杆方案 | 预期定量结果 |
| :--- | :--- | :--- | :--- |
| **K8s 双 64 卡作业并发调度** | 默认逐 Pod 调度 | **K8s Gang Scheduling** | 有效利用率从 **`0%`（双双互锁）** 跃升至 **`100%`（零死锁）** |
| **16 Rank SDC 静默坏卡检出** | Mean + $4\sigma$ 阈值 | **Median + $6\times 1.4826\cdot\text{MAD}$** | 传统 $z=3.75\sigma$ 漏报 vs 鲁棒 $z=\mathbf{3,377\sigma}$ 精准锁定 `Rank 11` |
| **16K×H100 ($T_f=126.6\text{ min}$) ETTR** | 同步存盘 ($4\text{ min}$) | **两阶段异步存盘 ($2.4\text{ s}$)** | 最优周期 $31.8 \to 3.2\text{ min}$，ETTR 从 **`74.5%`** 飙升至 **`93.1%–96.1%`** |

**万卡训练基础设施上线前 8 项工程检查清单**：
1. 集群布线与 K8s `TAS` 拓扑标签严格对齐 Rail-Optimized 物理结构，确保同号 GPU 跨机 DP/PP 落入同一 Rail Leaf（1 跳直达）；
2. RoCEv2 集群逐台校验交换机 QoS 水线满足 `ECN K_min < ECN K_max < PFC XOFF` 并开启 PFC Watchdog 防全网死锁；
3. 所有分布式训练强制走 **Gang Scheduling（Kueue/Volcano `minAvailable`）**，禁止裸 Pod 提交引发集群死锁；
4. 节点入池前强制跑自动化硬件体检（DCGM Diag + 确定性 GEMM Checksum 排 SDC + `nccl-tests` BusBW 门禁）；
5. 训练容器默认开启 **PyTorch NCCL Flight Recorder**，并接入自动健康守护进程（遇 XID 48/79、DBE>0 或持续 Straggler 分钟级 Cordon + 热备替换）；
6. 全面切换至 **两阶段异步检查点（PyTorch DCP `async_save`）**，用 Young-Daly 公式设定存盘周期 $\tau^*$，同时保留热备节点内存广播加速重拉；
7. 严格验证检查点状态完备性（权重 + 优化器 + LR + RNG + `StatefulDataLoader` 游标原子提交），通过“100 步连续 vs 第 50 步重启”逐样本对齐 CI 测试；
8. 为线上 DP 副本部署基于 **Median + MAD** 的持续梯度/Loss 离群监控，将静默坏卡（SDC）拦截在数步之内。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **ByteDance *MegaScale*（NSDI 2024）**、**Meta *The Llama 3 Herd of Models*（§3.3）**、**PyTorch DCP / TorchTitan** 与 **Kubernetes `Kueue` / `Volcano`** 融汇在一起，可以提炼出万卡级集群工程的**一条总纲公式**：

$$
\text{Cluster Effective Goodput} = \text{Single-Step MFU} \times \text{ETTR}(\text{Network, Fault, AsyncCkpt, Gang})
$$

1. **在 16K–100K GPU 尺度下，硬件故障从“例外”变成了“每两小时必发的常态事件”**：优化单卡算子费尽九牛二虎之力把 MFU 抬高 3%，往往抵不过一次低效同步存盘或一次人工排障 2 小时吃掉的 20% ETTR；
2. **网络、容错与编排三层深度耦合**：Rail-Optimized 拓扑只有配上 K8s TAS 拓扑感知调度才能真正吃到 1 跳红利；两阶段异步检查点只有配上确定性 `StatefulDataLoader` 与热备秒级拉起才能兑现 95%+ ETTR；而全谱系探针（XID/ECC + Flight Recorder + MAD SDC）则是把人工救火变成全自动自愈的神经网络。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

1. **`pytorch/torchtitan` + PyTorch DCP & NCCL Flight Recorder**：
   - **PyTorch DCP Async Save（`torch/distributed/checkpoint/state_dict_saver.py` `async_save`）**：通过 `StagingOptions` 将 CUDA Tensor 异步拷贝至 Pinned CPU 内存并交由后台进程池并发写盘，与 `torchtitan/components/checkpoint.py` 无缝衔接；支持拓扑变更（故障剔除节点后临时降卡数续训）下的**弹性重分片加载（Resharding）**；
   - **`torchdata.stateful_dataloader`**：将多 Worker 预取队列中的精确分片游标纳入 `state_dict()` 统一随优化器步原子落盘，彻底杜绝重启复读或漏读；
   - **PyTorch NCCL Flight Recorder（`torch/csrc/distributed/c10d/FlightRecorder.hpp`）**：零开销在每个 Rank 环形记录最近 $N$ 次集合通信的起止时间戳、序列号与通信组哈希，一旦触发 `NCCL Watchdog Timeout` 自动 Dump 全部 Rank 轨迹，30 秒精准锁死唯一没进门的肇事卡。
2. **`kubernetes-sigs/kueue` & `volcano-sh/volcano`（云原生 AI 编排双标杆）**：
   - **Kueue（`pkg/controller/admissionchecks/` & `pkg/scheduler/`）**：引入 `ClusterQueue` / `LocalQueue` 实现跨团队 GPU 配额借还、高优抢占与原生 **All-or-Nothing Gang 准入**，并扩展 **TAS（Topology-Aware Scheduling）** 按机柜/NVLink/Rail 域标签紧密封装作业；
   - **Volcano & K8s DRA**：Volcano 通过 `PodGroup` + `minAvailable` 原生支撑超大规模批处理 Gang 调度；新一代 K8s **DRA（Dynamic Resource Allocation）** 则取代简陋的整型 `nvidia.com/gpu` 计数，以 `ResourceClaim` 精确表达 NVSwitch 域、MIG 切片与多网卡亲和需求。

### 4.3 核心论文精要与复现桥梁

- **ByteDance *MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs* (Jiang et al., NSDI 2024)**：
  - **核心痛点与机制**：在 12,288 卡规模下通过全自动诊断守护进程（1 分钟完成主机 Loopback / NVLink / RDMA 体检自动驱逐坏卡并拉起热备）+ **两阶段快速检查点**（先秒级写本机 DRAM，后台并发刷 HDFS，恢复时用“单机读盘 + 组内 RDMA 广播”把大检查点加载提速 $10\times$！），实现 55.2% MFU 与高稳连续训练。
- **Meta *The Llama 3 Herd of Models* (Grattafiori et al., 2024, §3.3 Infrastructure & Reliability)**：
  - **核心实证与网络突破**：首次公开 16,384×H100 连续 54 天 419 次真实故障完整谱系（58.7% 为 GPU/HBM 硬件故障），凭借 >90% 全自动自愈稳守 **95%+ ETTR**；同时证明在万卡规模下，经过 **Rail-Optimized + E-ECMP + 精细 DCQCN/PFC 调优**的自研 **RoCEv2 以太网集群**可以追平昂贵的 InfiniBand 通信效率！
- **本地复现桥梁**：无需万卡物理机房，在本地按第 3 节与 Lab 即可完整复现四大工业核心：① 用 100 步短训练跑通“连续训练 vs 第 50 步 `DCP async_save` + `StatefulDataLoader` 重启”逐样本/逐 Loss 精确对齐；② 用纯 Python 复现 Young-Daly 曲线（观察同步 vs 异步存盘在 64→16,384 卡下的 ETTR 剪刀差）、MAD 抗污染 SDC 狙杀以及 Gang vs 逐 Pod 死锁仿真。

### 4.4 融通溯源速查

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆论文 | **MegaScale** (ByteDance, NSDI 2024) | 12K 卡通信重叠、自动诊断探针、两阶段异步检查点与 RDMA 广播快速拉起 | [arXiv:2402.15627](https://arxiv.org/abs/2402.15627) |
| 标杆论文 | **Llama 3 Herd of Models** (Meta, 2024, §3.3) | 16K×H100 419 次故障完整谱系、Rail-Optimized RoCEv2/IB 拓扑与 95%+ ETTR | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) |
| 标杆源码 | `pytorch/torchtitan` · PyTorch DCP & Flight Recorder | `async_save` 两阶段存盘、弹性重分片加载、`StatefulDataLoader` 与 NCCL 挂死轨迹 | [GitHub: pytorch/torchtitan](https://github.com/pytorch/torchtitan) |
| 标杆源码 | `kubernetes-sigs/kueue` · `volcano-sh/volcano` | K8s Gang Scheduling 成组防死锁、配额抢占、DRA 与拓扑感知调度（TAS） | [GitHub: kubernetes-sigs/kueue](https://github.com/kubernetes-sigs/kueue) · [GitHub: volcano-sh/volcano](https://github.com/volcano-sh/volcano) |
| 跨节点衔接 | 上下游关联专题 | 容器/cgroup 底座、NCCL 集合通信与 3D 并行通信模式 | [container-primitives](/notes/00-foundations/container-primitives/) · [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) |

## 5. 知识掌握清单
- [ ] `[L1]` 能画出 Rail-Optimized Fat-Tree 拓扑结构，并准确区分机内 NVLink（0 跳）、同 Rail Leaf（1 跳）与跨 Rail/跨 Pod（3–5 跳）的通信路径
- [ ] `[L1]` 能用 $\text{MTBF}_{\text{cluster}} = \text{MTBF}_{\text{node}} / M$ 定量估算万卡集群的故障间隔，理解故障常态化与 Goodput = MFU × ETTR
- [ ] `[L1]` 能举例证明默认 K8s 逐 Pod 调度为何必然引发多分布式作业互锁，理解 Gang Scheduling 的 `All-or-Nothing` 语义
- [ ] `[L2]` 能对比 InfiniBand（信用流控 + 自适应路由）与 RoCEv2（DCQCN/ECN/PFC + Packet Spraying）在万卡大象流下的拥塞与 PFC 死锁机理
- [ ] `[L2]` 能区分 XID/HBM ECC、NCCL Hang（Flight Recorder）、Straggler 慢卡与 SDC 静默算错四类故障的定位与自愈链路
- [ ] `[L2]` 能用鲁棒中位数绝对偏差（MAD）区分真实 SDC 静默算错卡与正常噪声，并定量证明传统 Mean+Std 为何会遭离群值致盲
- [ ] `[L2]` 能推导 Young-Daly 最优检查点周期 $\tau^* = \sqrt{2 C_{\text{stall}} T_f}$ 与有效算力公式 ETTR，核算两阶段异步存盘带来的 ~20% 净增益
- [ ] `[L3]` 能完整定义检查点的状态原子性契约（权重 + 优化器 + LR + RNG + `StatefulDataLoader`）并设计 100 步续训回归验证
- [ ] `[L3]` 理解 K8s `Kueue/Volcano` Gang + TAS（拓扑封装）+ DRA（异构硬件拓扑声明）如何协同消除跨 Spine 拥塞
- [ ] `[L3]` 能结合 MegaScale（RDMA 广播拉起）与 Llama-3（自动诊断 + 热备池）架构出目标 ETTR > 95% 的千卡/万卡训练自治平台

## 6. 红灯驱动动手 Kata
> **TDD Kata 快速入口**：
> 1. 先看红灯：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode exercise`
> 2. 补全 `./labs/exercise.py` 中的 4 个核心函数：`simulate_rail_topology_comm`、`diagnose_cluster_faults`、`evaluate_async_checkpointing`、`schedule_k8s_gang_jobs`
> 3. 验证绿灯：`python scripts/run-labs.py --node cluster-net-fault-k8s`
> 4. 故障注入演练：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode bugs`（复现默认逐 Pod 调度导致双 64 卡作业 100% 死锁，以及万卡同步存盘导致 20%+ Goodput 崩塌）
> 5. 核对参考答案：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode solution`

### Kata 输入/输出验证契约

| 目标函数 | 核心输入 | 必须通过的关键不变量 |
| :--- | :--- | :--- |
| `simulate_rail_topology_comm` | 源/目标 `(pod, node, gpu)` 与超售比 | 准确判定 0 跳 NVLink / 1 跳同 Rail Leaf / 3–5 跳跨 Rail 跨 Pod 及对应有效带宽 |
| `diagnose_cluster_faults` | 各 Rank XID/ECC、心跳延迟、步时、梯度范数 | 精准识别显性硬件故障、NCCL Hang、Straggler 与用 MAD 狙杀的 SDC 幽灵卡 |
| `evaluate_async_checkpointing` | 节点数 $M$、单机 MTBF、$C_{\text{stall}}$、$T_{\text{rec}}$ | 按 Young-Daly 闭式公式精确输出 $\tau^*$ 与 ETTR，定量凸显同步 vs 异步差距 |
| `schedule_k8s_gang_jobs` | 集群节点/Rail Pod 拓扑 + 多作业需求队列 | 强制 `All-or-Nothing` 防互锁死锁，优先将作业紧密封装进同一 Rail Pod（TAS） |

### 进阶挑战（Stretch Challenges）

- **`[S1]` 100 步训练“连续跑 vs 第 50 步重启跑”原子性验证脚本**：用 PyTorch + `StatefulDataLoader`（或自定义游标）完整保存权重、AdamW、Cosine LR、CPU/CUDA RNG 与数据位置，严格断言重启后第 51–100 步的每个样本 ID、学习率与 Loss 与连续运行误差 `< 1e-6`。
- **`[S2]` 万卡集群故障与热备池蒙特卡洛离散事件仿真**：模拟 2,048 台节点按泊松分布随机发生硬件故障、热备池补充（分别设 1%、3%、5% 热备比例）与两阶段异步恢复，测算 30 天内全集群真实 ETTR 与热备耗尽概率。
- **`[S3]` 实现带高优抢占（Preemption）的 Kueue 风格 Gang+TAS 调度器**：在 Kata 调度器基础上增加 `priority` 与配额借还逻辑，当高优千卡作业到达且集群满载时，精确驱逐最少数量且同属同一 Rail Pod 的低优作业腾出无碎片连续拓扑。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么万卡 AI 集群普遍采用 Rail-Optimized Fat-Tree，而不是传统云数据中心“每台服务器 8 个网口全部接本机柜同一台 ToR 交换机”的接法？**

<details><summary>参考思路与关键要点</summary>

- **匹配 3D 并行通信局部性**：在张量并行（TP=8 走机内 NVLink）+ 数据/流水并行（DP/PP 跨机）格局下，跨节点通信绝大多数发生在**不同服务器的相同局部卡号之间**（如所有节点的 GPU 0 组成一个 DP AllReduce 环）；
- **大幅压缩跨 Spine 流量**：在 Rail-Optimized 下，同一个 32 节点 Pod 内全部同号 GPU 共挂同一台 Rail Leaf 交换机，DP AllReduce 与 PP 通信仅经 **1 跳 Leaf 无阻塞直达**，完全绕开昂贵且容易发生 ECMP 哈希极化的 Spine 上行层，同时极大降低了 Spine 层所需的端口数与超售拥塞风险。

</details>

2. **`[L1]` 什么是 GPU 静默数据损坏（SDC）？为什么它在万卡训练中比“GPU 直接报 XID 79 掉线”更具破坏力？工程上如何检测与防御？**

<details><summary>参考思路与关键要点</summary>

- **破坏力来源**：GPU 掉线或双比特 ECC 错（XID 48/79）属于显性 Fail-Stop 故障，监控系统几秒内即可发现并摘除；而 **SDC 不触发任何驱动报错或中断**，但某张坏卡算出的错误梯度会被 `AllReduce` 广播平均到全部上万张 GPU 的参数上，悄无声息地破坏权重，引发莫名其妙的 Loss Spike 甚至浪费数天算力后才发现模型基准评测异常。
- **防御三板斧**：① 节点上线前与每次重启后强制跑确定性多精度 GEMM 体检（对比标准 Checksum）；② 训练期高频采集各 DP 副本的本地 Loss 与梯度统计量，用抗离群干扰的 **中位数 + MAD** 自动定位持续漂移的坏卡；③ 对疑似卡自动 `Cordon` 隔离并离线复现验证。

</details>

3. **`[L2]` 结合 Young-Daly 公式，解释为什么在 2,048 节点（16,384 GPU）集群上，两阶段异步检查点能带来接近 20 个百分点的 Goodput（ETTR）净提升？**

<details><summary>参考思路与关键要点</summary>

- 万卡集群联合故障间隔 $T_f$ 缩短至仅 ~2 小时；
- 同步写远程存储耗时 $C_{\text{stall}}$ 长达 3–5 分钟，迫使最优检查点周期 $\tau^* = \sqrt{2 C_{\text{stall}} T_f}$ 拉长到 30–40 分钟——这意味着每次遇到故障平均要**白白回滚重算 15–20 分钟**，叠加周期性停机存盘，总浪费高达 20%–25%；
- 两阶段异步检查点把 GPU 停顿压缩到仅拷贝至本机 Pinned RAM 的 **2–3 秒**（$C_{\text{stall}}$ 降幅约 $100\times$），使 $\tau^*$ 同步缩短 $10\times$ 至约 3 分钟——既几乎消除了存盘暂停，又把每次故障的平均回滚损失压低到不到 2 分钟，将集群 ETTR 一举拉上 93%–96%。

</details>

4. **`[L2]` 在共享 Kubernetes GPU 集群上，Gang Scheduling 解决了什么问题？如果单纯引入 Gang Scheduling 却不做 Topology-Aware Scheduling（拓扑感知），大规模训练还会踩什么坑？**

<details><summary>参考思路与关键要点</summary>

- **Gang Scheduling 解决死锁**：以 `All-or-Nothing` 原子语义要求作业必须一次性拿到全部 `minAvailable` 个 Pod 才开始占卡，彻底消除多个大作业各占一部分 GPU 互等凑齐 `WORLD_SIZE` 引发的集群级资源死锁。
- **缺少拓扑感知（TAS）的新坑**：即使凑齐了 32 台节点的 256 张 GPU，如果这些节点零散分布在 8 个不同 Rail Pod / 跨机房 Spine 下，原本 1 跳直达的同 Rail AllReduce 会被迫跨 3–5 跳 Spine 交换机，与其他作业共享高拥塞主干链路，导致集合通信延迟暴涨、抖动剧烈，直接拉垮整套训练作业的 MFU。

</details>

5. **`[L2]` RoCEv2 以太网在万卡训练中为何极易爆发 PFC 暂停帧死锁风暴？应该如何通过水线配置与路由技术根治？**

<details><summary>参考思路与关键要点</summary>

- **死锁成因**：训练集合通信是高同步周期性大象流，传统 5 元组 ECMP 哈希极易把多条大象流撞进同一个交换机出端口瞬间打满队列；若 ECN 软降速来不及生效，交换机向所有上游发射无差别的链路级 **PFC PAUSE 暂停帧**，暂停帧逐级反向传播（Head-of-Line Blocking 甚至形成循环等待）直接锁死整片网络；
- **根治组合拳**：① 严配水线阶梯 **`ECN K_min < ECN K_max < PFC XOFF`** 让 DCQCN 提前主动降速，让 PFC 仅作极端兜底并配 PFC Watchdog 破环；② 结合 **Rail-Optimized** 减少跨 Spine 流量，并启用 **Packet Spraying（逐包喷洒 + 网卡乱序重排）或 E-ECMP** 彻底消灭 ECMP 哈希碰撞。

</details>

6. **`[L3]` 一次故障恢复后，如何确保万卡训练从第 $t$ 步无缝续跑且数学上与未中断训练对齐？如果故障导致可用节点数从 128 台临时缩水为 124 台，PyTorch DCP 如何支持弹性续训？**

<details><summary>参考思路与关键要点</summary>

- **严格检查点原子状态集**：必须在统一 Optimizer Step 边界原子保存 6 项状态——模型权重、优化器状态（Master + $m,v$）、LR 调度器、GradScaler（若用 FP16）、各 Rank CPU/CUDA RNG 状态以及 `StatefulDataLoader` 精确分片游标；只有全部 Rank 落盘完成才原子写入版本就绪标记，恢复前须保证样本零复读、零跳读；
- **弹性重分片（Resharding）**：传统按 Rank 编号存 `.pt` 文件在卡数从 128 变 124 时彻底失效；**PyTorch DCP（Distributed Checkpoint）** 记录每个逻辑张量在全局空间中的坐标切片元数据，重新加载到新 `world_size` 时动态计算新旧分片交集并直接按区间并发读入，配合固定 Global Batch Size 调整梯度累积步数即可实现无停顿弹性续训！

</details>

7. **`[Staff]` 平台架构三连追问：你要为一个拥有 4,096 张 H100（512 台 8-GPU 节点，16 个 32 节点 Rail Pod，400G RoCEv2）的多租户研发平台设计集群编排、容错与检查点系统，要求同时支撑 1 个 2,048 卡旗舰预训练主力任务（目标 ETTR $\ge 95\%$）和数十个中小微调/评测任务。请回答三连追问：**
   - **追问 A（K8s 拓扑编排与热备池设计）**：你会留多少比例的节点作为热备池（Hot Spares）？如何用 Kueue/Volcano 的 `ClusterQueue`、Gang + TAS 与低优抢占机制做到“主力 2,048 卡永远严丝合缝落在 8 个完整 Rail Pod 内，且热备节点平时不闲置烧钱”？
   - **追问 B（故障检测 → 隔离 → 恢复的 5 分钟闭环）**：2,048 卡（256 节点）平均每 ~16 小时挂一台。请设计从单卡 XID/SDC/Hang 触发到恢复出第一个新训练 Step 压缩在 **3–5 分钟内** 的全自动流水线（重点说明如何避免 256 台节点同时读对象存储把存储集群打爆！）。
   - **追问 C（弹性扩缩与异步检查点验证）**：如何量化设定检查点间隔 $\tau^*$，并在每次集群运维后用什么自动化冒烟测试保障续训零数据重复与零精度静默退化？

<details><summary>Staff 级三连参考架构要点</summary>

- **追问 A（零浪费热备池 + Gang/TAS 编排）**：
  - 预留约 **3%–4% 节点（~16–20 台）** 作为逻辑热备池，但**绝不让它们空转烧电**——将它们配置为 Kueue 中的可抢占低优先级队列，平时跑离线批量评测、合成数据生成或短周期微调任务；
  - 一旦 2,048 卡主力任务需要替换故障节点，Kueue 立刻按 **高优抢占 + TAS 同 Rail Pod 亲和**，秒级驱逐位于同一 Rail Pod 内（或同 Spine 域内）的低优任务并把健康节点注入主力作业，既保证主力 2,048 卡始终完整独占 8 个 Rail Pod（1 跳最优拓扑），又把全集群 GPU 物理利用率推上 95%+！
- **追问 B（3–5 分钟全自动自愈流水线 + 避开存储风暴）**：
  1. **秒级发现（< 30 s）**：节点侧轻量 Daemon 实时订阅 DCGM `XID/DBE` + NCCL Flight Recorder 心跳 + 在线 MAD 步时/梯度探针；
  2. **自动隔离体检（< 45 s）**：控制面立斩异常作业、对可疑节点打 `Taint` 踢出主池并挂起离线 DCGM + GEMM Checksum 复检，同时拉入热备节点；
  3. **消除存储读风暴（MegaScale 秘技，< 90 s）**：256 节点如果同时向 S3/Lustre 拉取 TB 级检查点会把存储网关打穿！采用 **本机内存热缓存优先（255 台未坏节点直接复用留在 Host DRAM 里的上一份两阶段异步快照！）+ 仅 1 台新顶替的热备节点从同 DP 组健康节点经 400G RDMA 点对点拉取分片**，实现几十秒极速恢复，全程几乎 0 对象存储读压力！
- **追问 C（Young-Daly 设定 + CI 回归门禁）**：
  - 按 256 节点 $T_f \approx 1,012\text{ min}$、两阶段异步存盘 $C_{\text{stall}} = 0.05\text{ min}$、快速恢复 $T_{\text{rec}} = 4\text{ min}$ 代入 Young-Daly 得 $\tau^* \approx \mathbf{10\text{ min}}$，理论 ETTR 高达 **$> 98.5\%$**（扣除偶发软件重启稳超 95% 红线）；
  - 每次发版或镜像更新强制运行自动化门禁：① 100 步“连续跑 vs 第 50 步重启”样本/Loss/权重全等测试；② 新入池节点强制通过 L1–L3 `nccl-tests` BusBW 与确定性多精度 GEMM Checksum（排 SDC）门禁方可去掉 `Taint` 接单。

</details>
