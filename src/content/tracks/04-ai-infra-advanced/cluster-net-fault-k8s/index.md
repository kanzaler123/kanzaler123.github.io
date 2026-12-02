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

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 标杆论文与工程体系深度拆解

1. **ByteDance *MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs* (Jiang et al., NSDI 2024)**：
   - **万卡容错闭环**：构建了全自动化的诊断守护进程（Daemon）与轻量化体检套件——一旦捕获训练停滞，在 1 分钟内自动对异常节点执行主机内 Loopback、机内 NVLink 带宽与跨机 RDMA 诊断，精准区分硬件坏卡与软件 Bug，自动驱逐病灶节点并拉起热备节点；
   - **两阶段快速检查点**：在 12,288 卡规模下，阶段一将全部模型与优化器分片瞬时拷贝到本机 Host DRAM（GPU 仅停顿几秒），阶段二由后台守护进程以分段并发方式异步落盘到 HDFS/对象存储，并将故障恢复时拉取大检查点的带宽瓶颈通过“单机读取后组内 RDMA 广播”加速 $10\times$！

2. **Meta *The Llama 3 Herd of Models* (Grattafiori et al., 2024, §3.3 Infrastructure & Reliability)**：
   - **16,384×H100 真实故障解剖**：首次公开 54 天万卡预训练的完整故障分布（419 次非计划中断：30.1% HBM3 显存故障、17.2% GPU 硬件异常、12.5% 软件/网络配置，其余分散在网卡、电源与主机内存），并实现 **> 90% 的全自动故障自愈**（仅 3 次需要人工深度介入），最终将有效训练时间占比（ETTR）稳稳保持在 **95%+**；
   - **双架构网络实战对比**：Meta 同时运营着 24K 卡 InfiniBand 集群与 24K 卡自研 **RoCEv2 以太网集群**，通过改良 **E-ECMP（增强哈希均衡）+ 精细调优 DCQCN/PFC 阈值 + Rail-Optimized 拓扑**，在万卡规模下让开放以太网追平了 InfiniBand 的通信效率！

3. **标杆源码模块：`pytorch/torchtitan` + PyTorch DCP & Kubernetes `kueue` / `volcano`**：
   - **PyTorch DCP Async Save（`torch.distributed.checkpoint.state_dict_saver.async_save`）**：通过 `StagingOptions` 将 CUDA Tensor 异步拷贝至 Pinned CPU 内存并交由后台进程池写盘，与 `torchtitan/components/checkpoint.py` 无缝衔接，支持拓扑变更（如故障后节点数微调）下的**弹性重分片恢复（Resharding）**；
   - **PyTorch NCCL Flight Recorder（`torch/csrc/distributed/c10d/FlightRecorder.hpp`）**：零开销在每个 Rank 记录最近 $N$ 次集合通信的起始/完成时间戳、序列号与通信组哈希，一旦触发 `NCCL Watchdog Timeout` 自动 Dump 全部 Rank 轨迹，一眼看穿“哪张卡卡在哪个 `AllReduce`”；
   - **`kubernetes-sigs/kueue` & `volcano-sh/volcano`**：工业界 K8s AI 集群调度两大标杆——提供 `ClusterQueue` 跨团队配额借还、**All-or-Nothing Gang 准入**、高优抢占低优（Preemption）以及 **Topology-Aware Scheduling（TAS）** 把训练 Pod 紧密打包进同一 Rail Pod。

### 4.2 融通溯源速查

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆论文 | **MegaScale** (ByteDance, NSDI 2024) | 12K 卡通信重叠、自动诊断探针、两阶段异步检查点与快速拉起 | [arXiv:2402.15627](https://arxiv.org/abs/2402.15627) |
| 标杆论文 | **Llama 3 Herd of Models** (Meta, 2024, §3.3) | 16K×H100 419 次故障完整谱系、Rail-Optimized RoCEv2/IB 拓扑与 95%+ ETTR | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) |
| 标杆源码 | `pytorch/torchtitan` · PyTorch DCP & Flight Recorder | `async_save` 两阶段存盘、弹性重分片加载与 NCCL 挂死根因轨迹记录 | [GitHub: pytorch/torchtitan](https://github.com/pytorch/torchtitan) |
| 标杆源码 | `kubernetes-sigs/kueue` · `volcano-sh/volcano` | K8s Gang Scheduling 成组防死锁、配额抢占与拓扑感知调度（TAS） | [GitHub: kubernetes-sigs/kueue](https://github.com/kubernetes-sigs/kueue) · [GitHub: volcano-sh/volcano](https://github.com/volcano-sh/volcano) |
| 跨节点衔接 | 上下游关联专题 | 容器/cgroup 底座、NCCL 集合通信与 3D 并行通信模式 | [container-primitives](/notes/00-foundations/container-primitives/) · [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) |

## 5. 知识掌握清单
- [ ] 能画出 Rail-Optimized Fat-Tree 拓扑结构，并准确区分机内 NVLink（0 跳）、同 Rail Leaf（1 跳）与跨 Rail/跨 Pod（3–5 跳）的通信路径
- [ ] 能对比 InfiniBand（信用流控 + 自适应路由）与 RoCEv2（DCQCN/ECN/PFC + Packet Spraying）在万卡大象流下的拥塞与死锁机理
- [ ] 能利用 $\text{MTBF}_{\text{cluster}} = \text{MTBF}_{\text{node}} / M$ 定量估算万卡集群的故障间隔，并说出常见硬件故障（HBM ECC/XID、光模块、慢节点、SDC）的定位手段
- [ ] 能用鲁棒中位数绝对偏差（MAD）区分真实 SDC 静默算错卡与正常噪声，并解释为何不能用普通均值/标准差
- [ ] 能推导 Young-Daly 最优检查点周期 $\tau^* = \sqrt{2 C_{\text{stall}} T_f}$ 与有效算力公式 ETTR
- [ ] 能讲清两阶段异步检查点（GPU$\to$Host RAM + 后台异步写对象存储）如何把万卡集群 ETTR 从 ~75% 拉升至 95%+
- [ ] 能举例证明默认 K8s 逐 Pod 调度为何必然引发多分布式作业互锁，并设计带拓扑亲和的 All-or-Nothing Gang 调度器

## 6. 红灯驱动动手 Kata
> **TDD Kata 快速入口**：
> 1. 先看红灯：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode exercise`
> 2. 补全 `./labs/exercise.py` 中的 4 个核心函数：`simulate_rail_topology_comm`、`diagnose_cluster_faults`、`evaluate_async_checkpointing`、`schedule_k8s_gang_jobs`
> 3. 验证绿灯：`python scripts/run-labs.py --node cluster-net-fault-k8s`
> 4. 故障注入演练：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode bugs`（复现默认逐 Pod 调度导致双 64 卡作业 100% 死锁，以及万卡同步存盘导致 20%+ Goodput 崩塌）
> 5. 核对参考答案：`python scripts/run-labs.py --node cluster-net-fault-k8s --mode solution`

## 7. 过关自检题（含折叠参考要点）

1. **为什么万卡 AI 集群普遍采用 Rail-Optimized Fat-Tree，而不是传统云数据中心“每台服务器 8 个网口全部接本机柜同一台 ToR 交换机”的接法？**

<details><summary>参考思路与关键要点</summary>

- **匹配 3D 并行通信局部性**：在张量并行（TP=8 走机内 NVLink）+ 数据/流水并行（DP/PP 跨机）格局下，跨节点通信绝大多数发生在**不同服务器的相同局部卡号之间**（如所有节点的 GPU 0 组成一个 DP AllReduce 环）；
- **大幅压缩跨 Spine 流量**：在 Rail-Optimized 下，同一个 32 节点 Pod 内全部同号 GPU 共挂同一台 Rail Leaf 交换机，DP AllReduce 与 PP 通信仅经 **1 跳 Leaf 无阻塞直达**，完全绕开昂贵且容易发生 ECMP 哈希极化的 Spine 上行层，同时极大降低了 Spine 层所需的端口数与超售拥塞风险。

</details>

2. **什么是 GPU 静默数据损坏（SDC）？为什么它在万卡训练中比“GPU 直接报 XID 79 掉线”更具破坏力？工程上如何检测与防御？**

<details><summary>参考思路与关键要点</summary>

- **破坏力来源**：GPU 掉线或双比特 ECC 错（XID 48/79）属于显性 Fail-Stop 故障，监控系统几秒内即可发现并摘除；而 **SDC 不触发任何驱动报错或中断**，但某张坏卡算出的错误梯度会被 `AllReduce` 广播平均到全部上万张 GPU 的参数上，悄无声息地破坏权重，引发莫名其妙的 Loss Spike 甚至浪费数天算力后才发现模型基准评测异常。
- **防御三板斧**：① 节点上线前与每次重启后强制跑确定性多精度 GEMM 体检（对比标准 Checksum）；② 训练期高频采集各 DP 副本的本地 Loss 与梯度统计量，用抗离群干扰的 **中位数 + MAD** 自动定位持续漂移的坏卡；③ 对疑似卡自动 `Cordon` 隔离并离线复现验证。

</details>

3. **结合 Young-Daly 公式，解释为什么在 2,048 节点（16,384 GPU）集群上，两阶段异步检查点能带来接近 20 个百分点的 Goodput（ETTR）净提升？**

<details><summary>参考思路与关键要点</summary>

- 万卡集群联合故障间隔 $T_f$ 缩短至仅 ~2 小时；
- 同步写远程存储耗时 $C_{\text{stall}}$ 长达 3–5 分钟，迫使最优检查点周期 $\tau^* = \sqrt{2 C_{\text{stall}} T_f}$ 拉长到 30–40 分钟——这意味着每次遇到故障平均要**白白回滚重算 15–20 分钟**，叠加周期性停机存盘，总浪费高达 20%–25%；
- 两阶段异步检查点把 GPU 停顿压缩到仅拷贝至本机 Pinned RAM 的 **2–3 秒**（$C_{\text{stall}}$ 降幅约 $100\times$），使 $\tau^*$ 同步缩短 $10\times$ 至约 3 分钟——既几乎消除了存盘暂停，又把每次故障的平均回滚损失压低到不到 2 分钟，将集群 ETTR 一举拉上 93%–96%。

</details>

4. **在共享 Kubernetes GPU 集群上，Gang Scheduling 解决了什么问题？如果单纯引入 Gang Scheduling 却不做 Topology-Aware Scheduling（拓扑感知），大规模训练还会踩什么坑？**

<details><summary>参考思路与关键要点</summary>

- **Gang Scheduling 解决死锁**：以 `All-or-Nothing` 原子语义要求作业必须一次性拿到全部 `minAvailable` 个 Pod 才开始占卡，彻底消除多个大作业各占一部分 GPU 互等凑齐 `WORLD_SIZE` 引发的集群级资源死锁。
- **缺少拓扑感知（TAS）的新坑**：即使凑齐了 32 台节点的 256 张 GPU，如果这些节点零散分布在 8 个不同 Rail Pod / 跨机房 Spine 下，原本 1 跳直达的同 Rail AllReduce 会被迫跨 3–5 跳 Spine 交换机，与其他作业共享高拥塞主干链路，导致集合通信延迟暴涨、抖动剧烈，直接拉垮整套训练作业的 MFU。

</details>
