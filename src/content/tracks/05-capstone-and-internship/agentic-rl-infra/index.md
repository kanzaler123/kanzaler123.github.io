---
id: agentic-rl-infra
title: Agentic RL 基础设施
titleEn: Agentic RL Rollout Infra
stage: 交叉专题层
stageEn: Cross-Stack Infra
stageOrder: 1
order: 3
prereqs: []
crossPrereqs: [eval-harness-ci, train-memory-zero, vllm-sglang-lab]
status: todo
deliverable: 精读 verl (HybridFlow) 架构与 3D-HybridEngine 权重重切分，单卡跑通极简多步 Rollout-更新闭环
---

# Agentic RL 基础设施

> **定位**：以 Coding / Deep Research / Tool-Use 为代表的多轮 **Agentic RL（GRPO / PPO）** 已经成为大厂 AI Infra 团队含金量最高的演进方向。它第一次把<strong>高吞吐推理引擎（vLLM/SGLang）+ 大规模隔离沙箱集群 + 分布式训练引擎（FSDP2/Megatron）</strong>三套异构系统拧进同一个训练步里。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话白话**：让大模型像写代码选手一样自己反复进沙箱做题、跑单测、按通过与否领奖惩（**GRPO**），并且严格只奖惩**模型自己说的话**，绝不能把终端报错当成模型的话去背诵（**Observation `loss_mask = 0`**）。
- **生活类比（编程集训队“组内比拼 + 红笔批改”）**：
  - **GRPO 组内相对优势**：教练把同一道编程题同时发给 4 个分身去写（采样 $G=4$ 条轨迹），不请昂贵的特级评审老师（省掉 Critic 网络），直接看谁的测试分高过组内平均分：高于均分的做法就记“正分鼓励”，低于均分的记“负分抑制”。
  - **严格 Observation `loss_mask`**：考试卷子上交替写着“学生写的代码（Assistant）”和“编译器弹出的报错日志（Observation）”。老师批改时只能给**学生自己写的行**打红钩/红叉（`mask=1`），绝对不能把编译器报错那几行也圈进赏罚里（`mask=0`）——否则学生拿高分后就会以为“自己手打一段报错日志也能加分”！
  - **长尾拖后腿（Straggler）**：4 个分身里 3 个 5 秒就交卷，第 4 个写了个死循环跑满 60 秒；同步训练时全队原地干等 55 秒，这就是为什么工业界要引入异步 Rollout 与早停。
- **极简可跑玩具（12 行纯 Python 看懂 GRPO 组内优势与 Observation 掩码）**：

```python
import math
rewards = [1.0, 0.0, 1.0, 0.2]  # 同一题采样 G=4 条多轮轨迹的沙箱单测得分
mean_r = sum(rewards) / len(rewards)
std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
adv = [(r - mean_r) / (std_r + 1e-8) for r in rewards]
# 一条多轮轨迹的角色序列：Prompt(0) -> Asst(1) -> ToolObs(0) -> Asst(1)
roles = ["prompt", "prompt", "assistant", "assistant", "observation", "observation", "assistant"]
raw_mask = [1 if role == "assistant" else 0 for role in roles]
print("GRPO 组内优势:", [round(a, 2) for a in adv])
print("移位对齐 shift_mask (预测下一词):", raw_mask[1:])
```

> 接下来进入 `§1` 与 `§2`，你将深入拆解 GRPO 裁剪损失、Schulman 非负 KL 估计器、`verl` 3D-HybridEngine 与 `AReaL` 全异步解耦架构。

### 0.4 初学者高频误区 vs 真实系统（Myth vs Reality）

| 常见直觉误区（Myth） | 真实生产系统物理现实（Reality） | 工程后果与反制铁律 |
| :--- | :--- | :--- |
| **误区 1**：“GRPO 省掉了 Critic 和 Reward Model，所以 RL 训练主要时间都花在 GPU 反向传播上。” | 恰恰相反！在多轮 Coding/Search Agentic RL 中，**Rollout 自回归解码 + 沙箱单测 I/O 吃掉 70%–85% 的墙钟时间**，真正 FSDP/Megatron 反向传播只占 15%–25%；且 10% 的慢轨迹会把 90% 的 GPU 卡死在同步屏障上。 | 优化重心必须先打 Rollout 与沙箱：启用 **SGLang/vLLM FP8 Rollout + Prefix Sharing**、**Warm Sandbox Pool + 令牌桶背压**，大集群切换 **AReaL / prime-rl 异步解耦或 Oversampling 早停**。 |
| **误区 2**：“把多轮对话拼成完整字符串再 `tokenizer.encode()` 送进训练器，跟直接保存 Rollout Token ID 没区别。” | 这会触发致命的 **Retokenization Drift（重分词漂移）**！BPE 合并边界对上下文敏感，重新编码后的 `token_ids` 经常在特殊标记或引号处与推理期产生偏差，导致重要性比值 $\rho_t = \pi_\theta/\pi_{\text{old}}$ 失真、梯度爆炸。 | 严格贯彻 **TITO（Token-In-Token-Out）契约**（`SkyRL` / `slime` 标配）：推理侧原样落盘采样得到的 `token_ids` 与 `rollout_logprobs`，仅对新到达的 Observation 单独编码拼接并置 `loss_mask = 0`。 |
| **误区 3**：“只要 Rollout 和 Trainer 加载同一份权重（$\Delta v = 0$），两者算出来的 `log_prob` 就完全相等。” | 由于推理引擎（vLLM/SGLang 使用 FP8/FlashInfer/PagedAttention）与训练引擎（FSDP2 使用 BF16/FlashAttention）底层 CUDA 核累加顺序与精度不同，哪怕权重同版，长轨迹上 `log_prob` 仍存在微小数值漂移，在多步 PPO/GRPO 里会被指数放大为策略崩塌！ | 必须在训练损失中接入 **Token 级重要性采样修正（TIS / MIS）**：用推理期真实 `rollout_logprobs` 作为行为策略分母并对异常比值截断或掩码（`prime-rl` 核心稳定性技巧）。 |
| **误区 4**：“做 Next-Token Loss 对齐时，直接拿与 `input_ids` 等长的 `loss_mask` 去乘就行，差 1 位无伤大雅。” | 差 1 位（Off-by-one）是灾难性的：`logits[:, t]` 预测的是 `input_ids[:, t+1]`，因此掩码必须是 `shift_mask = loss_mask[:, 1:]`。若未左移，Observation 第一个标签（如 `<tool_response>`）会被当作策略动作强行拟合，模型立刻学会**自己伪造工具输出**！ | 任何多轮轨迹打包器必须内置单元测试，逐位打印 `(input_ids[t], target=input_ids[t+1], shift_mask[t])` 并强断言所有 Observation 与 Prompt 目标位恒为 `0`。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

与传统单轮 RLHF 不同，多轮 Agentic RL 的核心系统瓶颈不在反向传播，而在**异构阶段耦合与长尾 Rollout**：

1. **Rollout + Sandbox 吃掉 70%~85% 墙钟时间**：单条轨迹往往包含 5~20 轮模型生成与代码执行，GPU 训练只占极小比例，大部分时间在等解码与沙箱单测返回。
2. **长尾木桶效应（Straggler Rollouts）**：同批 64 条并发轨迹中，63 条在 6 秒内结束，第 64 条陷入死循环或编译大项目耗时 60 秒——在同步 RL 里，全集群其余 GPU 只能原地空等 54 秒！
3. **训推并行切分失配与权重同步 OOM**：训练引擎为了省显存采用 FSDP / ZeRO-3 / Megatron 3D 并行，而 Rollout 引擎为了低延迟采用纯 Tensor Parallel（vLLM/SGLang）。如果朴素落盘再加载，或同卡保留两份权重副本，立刻触发 OOM 与巨额同步停顿。
4. **多轮轨迹梯度污染**：把环境/工具返回的 `Observation`（报错堆栈、网页正文、测试输出）错算进策略梯度，模型会开始“努力拟合报错文本”，直接练废！

```mermaid
flowchart LR
    A["Single-Controller (verl / Ray 调度器)"] --> B["Rollout 引擎 (vLLM / SGLang 多轮解码)"]
    B <-->|"并发 Tool Call / Stdout"| C["高并发安全沙箱池 (Warm Pool + 超时截断)"]
    B -->|"完整轨迹 + 严格 loss_mask"| D["Verifier / 规则奖励 + 组内优势计算 (GRPO)"]
    D --> E["Actor 训练引擎 (FSDP2 / Megatron 反向更新)"]
    E -->|"3D-HybridEngine 就地重切分 / NCCL 广播"| B
```

> **前置基础速览（强化学习最小直觉）**：如果你之前只做过预训练或 SFT，用 3 句话建立 LLM RL 心智即可顺畅读懂本节——
> 1. **策略（Policy $\pi_\theta$）与轨迹（Trajectory / Rollout）**：语言模型本身就是策略 $\pi_\theta(a_t \mid s_t)$，每生成一个 Token 是一步动作，整段推理与工具调用历史构成一条轨迹；
> 2. **奖励（Reward $r$）与优势（Advantage $\hat{A}$）**：SFT 只会模仿标准答案，而 RL 用外部 Verifier（如代码单测通过 = +1、失败 = 0）给整条轨迹打分；**优势 $\hat{A}$** 衡量“这条轨迹比同题平均表现好多少”，正优势放大生成概率，负优势抑制生成概率；
> 3. **PPO Clip vs GRPO**：为防止一次更新步子太大把模型训崩，PPO 引入旧策略概率比 $\rho_t = \pi_\theta / \pi_{\text{old}}$ 裁剪区间 $[1-\epsilon, 1+\epsilon]$，并额外训练一个 Critic 网络估计基线；**GRPO** 则对同一题并行采样 $G$ 条轨迹，直接用组内均值/标准差当基线，省掉整套 Critic 网络。

## 2. 核心原理深挖

### 2.1 GRPO vs PPO 的系统账本

经典 PPO 需要同时驻留 4 个大组件：**Actor（可训练）+ Critic（可训练）+ Reference（冻结）+ Reward Model（冻结）**，显存与通信开销巨大。面向可验证任务（代码单测、数学求解、工具正确性）的 **GRPO（Group Relative Policy Optimization）** 在系统层做了一次大瘦身：

- 对同一 Prompt $q$ 采样一组 $G$ 条轨迹 $\{o_1, \dots, o_G\}$，由确定性沙箱/规则 Verifier 给出标量奖励 $r_i$；
- 直接用组内标准化奖励作为优势估计，彻底删掉 Critic 与 Reward Model（集群显存直降 **~40%~50%**）：

  $$
  \hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \varepsilon}
  $$

- 目标函数仅对 **Assistant 生成且 `loss_mask = 1` 的 Token** 计算裁剪代理目标与参考策略 KL 惩罚：

  $$
  \mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t} m_{i,t} \left[ \min\big(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) \right]
  $$

  其中 $\rho_{i,t} = \frac{\pi_\theta(a_{i,t}\mid s_{i,t})}{\pi_{\text{old}}(a_{i,t}\mid s_{i,t})}$，且所有可训练状态只剩 Actor 一份（Ref 权重可按需 offload 或与 LoRA 基座共享）。

### 2.2 Colocated（verl 3D-HybridEngine）vs Disaggregated Async 架构

| 维度 | Colocated 共卡分时（`verl` 3D-HybridEngine） | Disaggregated 训推分离异步（`OpenRLHF` / `SkyRL`） |
| :--- | :--- | :--- |
| **硬件拓扑** | 同一组 GPU 交替跑 Rollout 与 Train | 独立 Rollout 卡池 + 独立 Training 卡池并行流水 |
| **权重同步** | **micro-DP 组内 AllGather 就地重切分**，无跨机落盘、零冗余副本，秒级切换 | NCCL Broadcast / RDMA 跨卡池推送最新权重（参数版本号递增） |
| **GPU 气泡** | 受组内最长尾轨迹拖累，存在阶段切换气泡 | 连续生产消费轨迹队列，彻底消除长尾同步等待气泡 |
| **算法语义** | 严格 **On-Policy**（$\pi_{\text{old}}$ 与当前权重零滞后），收敛最稳 | 存在可控 **Off-Policy 滞后（Staleness）**，需限制最大版本差 $\Delta v \le k$ 并辅以 IS 裁剪 |
| **适用规模** | 单卡 ~ 128 卡、追求极致显存利用率与稳定收敛 | 千卡集群、超长多轮 Coding/Search Agent（轨迹长度方差极大） |

**verl（HybridFlow, EuroSys '25）核心设计亮点**：将全局数据流编排（Single-Controller，用几十行 Python 描述谁先跑、谁后跑）与底层分布式计算（Multi-Controller，各自内部走 SPMD 通信）解耦；并在 Actor 结束梯度更新后，卸载优化器状态、通过 **3D-HybridEngine** 把训练切分就地重排成 vLLM/SGLang 所需的 TP 布局，把切换耗时从分钟级压到秒级。

### 2.3 长尾轨迹（Straggler）与沙箱背压治理

解决多轮 Agentic RL 长尾必须“推理侧 + 沙箱侧”联动：
1. **Partial Rollout（跨步续跑）**：单步设软时间预算，到点未跑完的少数长尾轨迹不强杀也不死等，保留其当前上下文进入下一轮权重继续滚完（标记混合策略版本）。
2. **Oversampling + Early Cutoff**：计划收集 64 组轨迹，实际并发发 80 组，前 64 组完成即刻送入训练，剩余极慢尾部取消或降级回收。
3. **沙箱暖池 + 令牌桶背压**：上千并发 Rollout 齐发 `pytest` 时，最先崩的往往不是 GPU 而是宿主机进程表、内核 cgroup 或磁盘 I/O；必须用阶段 2.2 的预热容器池、单任务硬超时（如 15 s）与全局并发上限做背压保护。

### 2.4 多轮轨迹的严格 `loss_mask` 契约

在多轮对话拼接序列中，每一段 Token 的掩码规则必须做到 **零错位（Off-by-one 必查）**：

| 轨迹区段 | 示例内容 | `loss_mask` | 原因说明 |
| :--- | :--- | :---: | :--- |
| `System + User Prompt` | 任务说明与初始代码库 | `0` | 外部输入，非策略动作 |
| `Turn 1 Assistant` | `<think>...</think><tool_call>...</tool_call>` | `1` | 策略产生的动作 Token，参与梯度更新 |
| `Turn 1 Observation` | `<tool_response>AssertionError...</tool_response>` | **`0`** | **环境返回，严禁求梯度！** |
| `Turn 2 Assistant` | `<think>修复边界...</think><final>42</final>` | `1` | 策略修正动作，接收最终奖励信用分配 |
| `Padding Tokens` | Batch 右填充对齐区 | `0` | 无效占位符 |

**漏掩码 Observation 的灾难后果**：正向奖励轨迹里的报错文本和工具输出会被强化（模型学会在回答里伪造 `<tool_response>` 幻觉），负向奖励轨迹里正确的环境输出会被惩罚，KL 散度迅速发散！

### 2.5 手算演练（Worked Numerical Walkthrough）：PPO vs GRPO 显存账、Straggler 气泡与 `shift_mask` 逐位追踪

用三笔真实物理账彻底看懂 Agentic RL 的显存、吞吐与梯度对齐边界：

#### 1) 32B 模型 PPO vs GRPO 静态显存账本（BF16 混合精度 AdamW）

对 $\Psi = 32\text{B}$ 稠密模型，每份可训练全参模型需 $16\Psi = 512\text{ GB}$（2B 权重 + 2B 梯度 + 12B FP32 优化器状态），每份冻结推理权重需 $2\Psi = 64\text{ GB}$：

| RL 算法 | 常驻大模型组件构成 | 静态显存公式 | 32B 总静态显存 | 8×H100 (640 GB) 处境 |
| :--- | :--- | :---: | :---: | :--- |
| **经典 PPO** | Actor(可训) + Critic(可训) + Ref(冻结) + RM(冻结) | $16\Psi + 16\Psi + 2\Psi + 2\Psi = \mathbf{36\Psi}$ | **1,152 GB** | 单机 8 卡直接 OOM，至少需要 24–32 张 H100 才留得出激活与 KV 空间 |
| **GRPO (规则/沙箱 Verifier)** | Actor(可训) + Ref(冻结，可 CPU Offload 或 LoRA 共享) | $16\Psi + 2\Psi = \mathbf{18\Psi}$（Offload 后仅 **$16\Psi$**） | **512–576 GB** | **显存直降 50%–55%**！配合 `verl` 3D-HybridEngine 卸载优化器给 Rollout，8–16 卡即可流畅跑通 |

- **隐形新峰值警告**：Critic 消失后，若对 32B（词表 $|V|=152\text{K}$）计算长序列 $S=8{,}192$、微批 $B=2$ 的 FP32 Logits 张量，仅单个张量即占 $2 \times 8192 \times 152{,}064 \times 4\text{ B} \approx \mathbf{9.97\text{ GB/卡}}$！因此生产框架必须启用 **Chunked Cross-Entropy / Liger-Kernel** 分块融合求 `log_prob`，避免实例化完整 `[B, S, V]` FP32 巨型张量。

#### 2) 同步 RL 长尾 Straggler 气泡率手算

假设单步需收集 $N = 64$ 条并发轨迹，耗时服从典型 Coding Agent 双峰分布：**90%（58 条）平均 3 秒完成，10%（6 条）触发大仓编译或死循环耗时 30 秒**，且随后的 Trainer 反向传播耗时固定为 $T_{\text{train}} = 6\text{ s}$：
- **所有轨迹的有效总工作时间**：$58 \times 3 + 6 \times 30 = 174 + 180 = \mathbf{354\text{ 槽·秒}}$；
- **纯同步共卡（Colocated）**：全组 64 槽必须死等最慢那条 30 秒结束，Rollout 阶段总占槽时间 $= 64 \times 30 = \mathbf{1{,}920\text{ 槽·秒}}$！
  - Rollout 有效利用率仅 $354 / 1920 = \mathbf{18.4\%}$，**气泡浪费率高达 81.6%**！
  - 单步总墙钟 $= 30 + 6 = \mathbf{36\text{ s}}$，系统吞吐 $= 64 / 36 = \mathbf{1.78\text{ traj/s}}$。
- **改用 Oversampling（并发发 80 条、收齐最快 64 条即早停）+ 软超时 8 秒**：
  - 80 条里预期有 72 条属于 3 秒短轨迹，最快 64 条在 $\approx \mathbf{4.5\text{ s}}$ 内即收齐，剩余慢轨迹转入 Partial Rollout 跨步续跑不丢弃进度！
  - 单步总墙钟降至 $4.5 + 6 = \mathbf{10.5\text{ s}}$，系统吞吐跃升至 $64 / 10.5 = \mathbf{6.10\text{ traj/s}}$（**实打实提速 $3.4\times$**，与 AReaL 论文 2.77× 实测区间高度吻合）。

#### 3) 多轮序列 `shift_mask` 零错位逐位置追踪表

以 7 个 Token 的玩具轨迹 `tokens = [<bos>, Q:, CALL, 3+4, OBS:, 7, ANS:7]` 为例，对应角色掩码 `raw_mask = [0, 0, 1, 1, 0, 0, 1]`：

| 预测步索引 $t$ | 输入给 `model(ids[:, :-1])` 的当前词 | 监督目标 `ids[:, 1:]`（被预测的下一词） | 正确 `shift_mask = raw_mask[1:]` | 若误用 `raw_mask[:-1]` 的灾难后果 |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `<bos>` | `Q:`（Prompt） | `0` | `0` |
| `1` | `Q:` | `CALL`（Assistant 首词） | **`1`**（训练模型在读完问题后发起调用） | 错置 `0`：**漏训工具调用触发决策！** |
| `2` | `CALL` | `3+4`（Assistant） | `1` | `1` |
| `3` | `3+4` | `OBS:`（Observation 起始！） | **`0`**（严禁拟合环境返回头！） | 错置 `1`：**教会模型自己伪造 `OBS:` 幻觉！** |
| `4` | `OBS:` | `7`（Observation 正文） | `0` | `0` |
| `5` | `7` | `ANS:7`（Assistant 最终答案） | **`1`**（训练模型读完沙箱结果输出答案） | 错置 `0`：**漏训最终答案生成！** |

### 2.6 选型决策树与临界拐点矩阵（Decision Tree & Scaling Thresholds）

```mermaid
flowchart TD
    S0["构建多轮 Agentic RL 训练基础设施"] --> Q1{"模型形态与集群规模?"}
    Q1 -->|"单卡至 128 卡稠密模型 (7B-72B)"| Q2{"轨迹耗时方差极大 (P99/P50 >= 5x)?"}
    Q2 -->|"否 (数学/短工具调用)"| VERL["首选 verl (Colocated 3D-HybridEngine, 严格 On-Policy)"]
    Q2 -->|"是 (长程 Coding/SWE/Browser)"| Q3{"偏向标准化 Gym 实验还是极简三体异步?"}
    Q3 -->|"标准多环境 Gym + TITO"| SKY["选 SkyRL (Async Generator + SkyRL-Gym)"]
    Q3 -->|"全异步高吞吐 / 去中心化"| PRIME["选 AReaL (可中断热更) 或 prime-rl (三体异步 + TIS)"]
    Q1 -->|"超大 MoE (100B-1T) 或百卡至千卡集群"| Q4{"是否重度绑定 Megatron + SGLang?"}
    Q4 -->|"是"| SLIME["首选 THUDM/slime (Megatron <-> SGLang 分桶同步 + FP8 Rollout)"]
    Q4 -->|"否 (PyTorch 原生 Monarch/TorchTitan 栈)"| FORGE["选 meta-pytorch/torchforge (Monarch + TorchStore RDMA)"]
```

| 决策维度 | Colocated 共卡分时（`verl`） | Disaggregated 全异步（`AReaL` / `prime-rl`） | 超大 MoE 专精（`slime`） | PyTorch 原生（`torchforge`） |
| :--- | :--- | :--- | :--- | :--- |
| **策略滞后（Staleness）** | 严格 $\Delta v = 0$（最稳收敛） | $1 \le \Delta v \le k$（需陈旧度门控 + IS 裁剪） | 可按任务在共卡与异步间切换 | 异步版本号校验 + ReplayBuffer 门控 |
| **核心切换瓶颈** | AllGather 瞬间显存尖峰与同步尾等 | P/D/Train 卡数静态配比失衡 | 跨 EP/PP/TP 的 MoE 专家参数重排 | RDMA / NVLink 与前沿 Monarch 依赖 |
| **沙箱与 Agent 接入方式** | 引擎内嵌 Async Agent Loop | 独立 Orchestrator / OpenAI 代理 | SGLang Router 透明代理外部 Harness | Monarch Async `Service` 组合 |
| **推荐起步团队画像** | 算法-系统混合团队快速出基线 | 拥有 64+ 卡且被长尾气泡严重拖累的团队 | 训练 100B+ MoE 模型的大厂后训练组 | 深度共建 TorchTitan / DTensor 底座团队 |

### 2.7 生产事故与排障手册（Production War Stories & Debugging Playbook）

#### 事故 1：Observation 掩码错位 1 位引发的“自问自答幻觉雪崩”
- **故障现象**：某 32B Coding Agent 在跑 GRPO 第 40 步时，训练集 Reward 突然在几步内离奇跳涨，但验证集真实通过率暴跌至 8%，抽查生成文本发现模型在发出 `<tool_call>` 后竟**自己紧接着伪造出 `<tool_response>All 12 tests passed!</tool_response>`**，且 KL 散度呈指数发散。
- **第一性原理根因**：数据打包脚本把 `loss_mask` 按字符切片对齐后忘记左移 1 位（直接拿 `mask[:, :-1]` 乘以 `logprobs`），导致每条正奖励轨迹里紧跟 Assistant 结尾的 `<tool_response>` 起始 Token 的 `shift_mask` 全变成了 `1`！模型梯度直接把“自己续写工具成功输出”当成了高回报捷径，彻底练废。
- **排障定位与永久修复**：
  1. 抽取 1 个微批打印所有 `shift_mask == 1` 位置对应的解码文本，一眼看到混入了 `<tool_response>` 标签；
  2. 强制落地 **Token-In-Token-Out（TITO）+ 逐位对齐单测断言**（覆盖多轮连续调用、空输出、截断末尾三种边界），并在训练前向里加运行期保护断言：一旦 `shift_mask == 1` 集合命中 `<tool_response>` 专属 Token ID 立即 `RuntimeError` 熔断停训。

#### 事故 2：重分词漂移（Retokenization Drift）与训推数值偏差叠加导致策略坍塌
- **故障现象**：团队上线全异步 FP8 vLLM Rollout + BF16 FSDP2 Trainer 后，前 80 步 Reward 稳步爬升，第 90 步起突然出现 `ratio_mean` 从 `1.00` 飘移到 `1.38`、`grad_norm` 频繁 NaN、输出退化为重复无意义感叹号。
- **第一性原理根因**：双因叠加——① Rollout 结束后把多轮对话还原为 Markdown 字符串送给 Trainer 重新分词，BPE 在代码块反引号与换行边界合并出错（重分词漂移），导致约 1.5% 的位置 `token_ids` 与 Rollout 采样时对不上；② 即使 Token 一致，FP8 推理核与 BF16 训练核在低概率探索 Token 上的 `log_prob` 差值可达 `0.5–2.0`，经指数 $\exp(\Delta \log p)$ 放大成极端重要性权重炸穿梯度！
- **排障定位与永久修复**：
  1. 在离线诊断脚本中把同一组权重与同一条 TITO `token_ids` 分别喂给 vLLM 与 FSDP2，画出 `|lp_infer - lp_train|` 的 P99 分布图（发现尾部 $> 1.5$）；
  2. 一是彻底切换到 **TITO 原始 Token IDs 直通**，消灭重分词漂移；二是引入 **`prime-rl` 风格 Token 级截断重要性采样（TIS/MIS）**，记录推理侧真实 `rollout_logprobs` 并在 `|lp_train - lp_infer| > threshold` 时截断比值或屏蔽异常高方差样本，彻底稳住千步长程收敛。

#### 事故 3：千并发 `pytest` 沙箱风暴击穿宿主机 PID 与 OverlayFS 引发集群假死
- **故障现象**：扩展到 64 卡并发跑 1,024 条 SWE-bench 多轮轨迹时，每跑 3 步 Rollout 吞吐就会骤降为 0，随后 Ray Worker 纷纷报 `Heartbeat timeout`，登录宿主机发现 `ssh` 都卡顿 20 秒且 `docker ps` 无响应。
- **第一性原理根因**：未对沙箱调用施加并发背压与预热池，1,024 条轨迹在同 1 秒内并发 `docker run` 触发 OverlayFS 挂载锁竞争，叠加部分模型生成的无限递归/多进程代码打满宿主机 `kernel.pid_max` 与磁盘 IOPS，连带把同机运行的 Raylet 与 vLLM 控制进程全部饿死！
- **排障定位与永久修复**：
  1. 宿主机查看 `dmesg`（满屏 `cgroup: fork rejected by pids controller` / `blocked for more than 120 seconds`）与 `iostat -xz 1`（磁盘 `%util = 100%`）；
  2. 将沙箱计算节点与 GPU 节点**物理分离**，在沙箱网关加 **固定容量 Warm Pool + 全局 Semaphore 背压**，单容器强制配置 `--pids-limit=64 --memory=2g --cpus=1 --network=none` + 独立 tmpfs 内存盘，并在超时后以进程组 `SIGKILL` + 强制销毁重建杜绝僵尸残留。

## 3. 工程实战与最小可运行代码

以下单卡 PyTorch 脚本完整跑通一个最小多轮 **Agentic GRPO 闭环**：内置确定性 Python 表达式工具环境、精确构造多轮 `loss_mask`（含断言检查 Observation 区域全为 0）、计算组内相对优势与裁剪 GRPO Loss，零外部下载即可在单卡或 CPU 3 秒跑通验证。

```python
"""单卡极简多轮 Agentic GRPO 闭环（严格 Observation loss_mask 验证）。"""
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = ["<pad>", "<bos>", "<eos>", "Q:", "CALL:", "OBS:", "ANS:", "+", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
STOI = {s: i for i, s in enumerate(VOCAB)}
ITOS = {i: s for i, s in enumerate(VOCAB)}


class TinyPolicyLM(nn.Module):
    def __init__(self, vocab_size: int = len(VOCAB), d_model: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, d_model))
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = (q @ k.transpose(-2, -1)) * (d**-0.5)
        causal = torch.triu(torch.ones(t, t, device=ids.device, dtype=torch.bool), diagonal=1)
        attn = F.softmax(scores.masked_fill(causal, float("-inf")), dim=-1) @ v
        x = x + self.proj(attn)
        return self.head(x + self.ffn(x))


def sandbox_calc(expr: str) -> str:
    """确定性工具沙箱：仅允许简单加减法并返回结果字符串。"""
    if not re.fullmatch(r"[0-9][+-][0-9]", expr):
        return "0"
    return str(eval(expr))  # 受严格正则白名单约束


@torch.no_grad()
def rollout_multi_turn(model: TinyPolicyLM, a: int, b: int, device: torch.device) -> tuple[list[int], list[int], float]:
    """执行 2 轮轨迹: Prompt -> Assistant(CALL) -> Sandbox(OBS, mask=0) -> Assistant(ANS)."""
    tokens = [STOI["<bos>"], STOI["Q:"], STOI[str(a)], STOI["+"], STOI[str(b)]]
    mask = [0] * len(tokens)  # Prompt 不算 Loss

    def sample_n(n: int) -> list[int]:
        gen: list[int] = []
        for _ in range(n):
            logits = model(torch.tensor([tokens], device=device))[0, -1]
            tid = int(torch.distributions.Categorical(logits=logits).sample())
            tokens.append(tid)
            mask.append(1)  # 仅 Assistant 生成位为 1
            gen.append(tid)
        return gen

    # Turn 1: Assistant 发出工具调用，格式期待 CALL: a + b
    call_ids = sample_n(4)
    call_str = "".join(ITOS[i] for i in call_ids).replace("CALL:", "")
    # Environment Observation: 严格置 loss_mask = 0
    obs_val = sandbox_calc(call_str)
    obs_ids = [STOI["OBS:"]] + [STOI[c] for c in obs_val if c in STOI]
    tokens.extend(obs_ids)
    mask.extend([0] * len(obs_ids))
    obs_slice = slice(len(tokens) - len(obs_ids), len(tokens))
    assert all(m == 0 for m in mask[obs_slice]), "FATAL: Observation token leaked into loss_mask!"

    # Turn 2: Assistant 结合 Observation 输出最终答案
    ans_ids = sample_n(2)
    ans_str = "".join(ITOS[i] for i in ans_ids)
    expected = str(a + b)
    reward = 1.0 if ans_str == f"ANS:{expected}" else (0.3 if obs_val == expected else 0.0)
    return tokens, mask, reward


def seq_logprobs(model: TinyPolicyLM, ids: torch.Tensor) -> torch.Tensor:
    logits = model(ids[:, :-1])
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def train_toy_grpo(steps: int = 12, group_size: int = 4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = TinyPolicyLM().to(device)
    ref = TinyPolicyLM().to(device)
    ref.load_state_dict(policy.state_dict())
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)

    for step in range(steps):
        trajs = [rollout_multi_turn(policy, 3, 4, device) for _ in range(group_size)]
        rewards = torch.tensor([r for _, _, r in trajs], device=device)
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        max_len = max(len(t) for t, _, _ in trajs)
        pad_ids = torch.zeros((group_size, max_len), dtype=torch.long, device=device)
        pad_mask = torch.zeros((group_size, max_len), dtype=torch.float32, device=device)
        for i, (tok, m, _) in enumerate(trajs):
            pad_ids[i, :len(tok)] = torch.tensor(tok, device=device)
            pad_mask[i, :len(m)] = torch.tensor(m, dtype=torch.float32, device=device)

        shift_mask = pad_mask[:, 1:]  # 对齐 next-token 预测位置
        with torch.no_grad():
            old_lp = seq_logprobs(policy, pad_ids)
            ref_lp = seq_logprobs(ref, pad_ids)

        for _ in range(2):  # 2 个 PPO/GRPO inner epochs
            new_lp = seq_logprobs(policy, pad_ids)
            ratio = torch.exp(new_lp - old_lp)
            surr = torch.minimum(ratio * adv.unsqueeze(1), torch.clamp(ratio, 0.8, 1.2) * adv.unsqueeze(1))
            kl = torch.exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1.0  # Schulman 非负 KL 近似
            loss = -((surr - 0.02 * kl) * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if step % 4 == 0 or step == steps - 1:
            mem_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            print(f"step={step:02d} | mean_reward={rewards.mean():.3f} | loss={loss.item():.4f} | peak_vram={mem_mb:.1f}MB")


if __name__ == "__main__":
    train_toy_grpo()
```

### 本节实验预期定量输出对照表

| 运行脚本 / 实验环节 | 关键观察指标 | 健康参考值 | 异常信号与排查指向 |
| :--- | :--- | :--- | :--- |
| `0` 节极简玩具 | GRPO 组内标准化优势 + `shift_mask` 对齐序列 | `adv = [0.97, -1.21, 0.97, -0.73]`；`shift_mask = [0, 1, 1, 0, 0, 1]` | 若 `shift_mask` 长度为 7 或与 `observation` 位重叠，说明忘记 `raw_mask[1:]` 移位 |
| `train_toy_grpo()`（本节代码） | 12 步奖励变化、Loss 稳定性与 Observation 断言 | `assert all(m == 0 ...)` 100% 通过；`mean_reward` 随步数抬升无 NaN | 若报 `FATAL: Observation token leaked`，说明工具输出切片越界 |
| Tier 0 Kata (`agentic-rl-infra`) | `build_trajectory_loss_mask`、GRPO Clip、Schulman KL | 全部单元测试绿灯；Schulman KL 恒 $\ge 0$；`--mode bugs` 复现幻觉污染 | 若 KL 出现负值说明错用了一阶近似 $\log \pi_\theta - \log \pi_{\text{ref}}$ |
| Lab 2（0.5B/1.5B 50 步消融） | 正确掩码组 vs 关闭掩码组准确率与 KL | 正确组验证准确率升 **$\ge 15\%$** 且 KL 平稳；关闭组 KL 飙升并自造 `<tool_response>` | 若正确组也不涨分，检查组内全 0 奖励（方差为 0 无学习信号）或学习率过小 |

### 工程落地 8 项上线前核对清单（Checklist）

1. **TITO 零重分词漂移**：多轮 Rollout 直接保存原始 `token_ids` 与 `rollout_logprobs` 送入训练器，绝不还原为字符串再重新分词；
2. **Observation 掩码运行时熔断**：训练步中持续断言所有环境特殊标签（`<tool_response>` 等）的 `shift_mask` 严格为 `0`；
3. **Schulman 非负 KL 校验**：采用二阶无偏非负估计器 $e^{\log \pi_{\text{ref}} - \log \pi_\theta} - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$，杜绝一阶近似产出负 KL 导致梯度反向；
4. **全同奖励组过滤（Zero-Variance Group）**：当同题 $G$ 条轨迹全部成功或全部失败（$\sigma_r = 0$）时，优势全 0 应标记跳过或触发动态重采样（DAPO 策略）提升有效梯度密度；
5. **训推数值偏差监控与 TIS 保护**：记录每步 `mean/p99(|lp_train - lp_rollout|)`，在开启 FP8 Rollout 或跨引擎异步时启用 Token 级截断重要性采样修正；
6. **显存峰值与 Chunked Loss 护栏**：大词表长上下文训练开启 Chunked Cross-Entropy / Liger-Kernel，防止 `[B, S, 152K]` FP32 Logits 触发 OOM；
7. **长尾 Straggler 隔离与陈旧度门控**：异步模式严格限制 `max_async_level`（如 $\le 2$），同步模式配置单轨迹软超时 + Oversampling 早停；
8. **沙箱与 Verifier 防作弊**：沙箱与 GPU 物理隔离、强制 `pids/mem/cpu/wall-time` 四限额，Verifier 在只读镜像挂载测试集防止模型 `rm -rf tests/` 或硬编码返回值作弊。

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 2025–2026 年最具代表性的 **八大 Agentic RL 基础设施体系**——**`volcengine/verl`（HybridFlow）**、**`inclusionAI/AReaL`**、**`THUDM/slime`**、**`NovaSky-AI/SkyRL`**、**`meta-pytorch/torchforge`**、**`PrimeIntellect-ai/prime-rl`** 以及 **`OpenRLHF` / `Agent-R1`**——放到同一坐标系下透视，现代多轮 Agentic RL Infra 的架构演进本质上围绕**五个正交的系统轴**展开：

1. **算法瘦身轴（DeepSeek-R1 / GRPO）**：经典 PPO 需要同驻 Actor + Critic + Reference + Reward 四个大模型，显存与同步成本高昂；GRPO 用组内 $G$ 条轨迹的相对归一化优势 $\hat{A}_i$ 与确定性规则/沙箱单测奖励彻底移除 Critic 与学习型 Reward Model，将静态显存直降 **40%–50%**，但也将系统的头号瓶颈彻底转移到了 **长上下文大组 Rollout 解码与高并发沙箱 I/O**。
2. **控制面与权重重排轴（`verl` / `slime` / `torchforge`）**：RLHF/GRPO 既有灵活多变的宏观算法控制流（谁先算、算几次、何时同步），又有底层极端重度的分布式张量重切分。`verl` 采用 **Single-Controller + Multi-Controller（Ray）+ 3D-HybridEngine** 实现共卡 FSDP2/Megatron 到 vLLM/SGLang 的零冗余秒级切换；`THUDM/slime` 深耕 **Megatron（超大 MoE EP/PP/TP）↔ SGLang** 的分桶 CUDA IPC / NCCL 同步与 FP8 Rollout；而 `meta-pytorch/torchforge` 则彻底跳出 Ray，用 **PyTorch Monarch Actor Mesh + TorchTitan + TorchStore（RDMA DTensor 存储）** 构建原生 PyTorch 异步权重分发底座。
3. **同步气泡消除与陈旧度治理轴（`AReaL` / `prime-rl` / `slime`）**：在长思维链推理与多轮 Coding Agent 场景中，同一 Batch 内轨迹长度呈重尾分布（90% 短轨迹在数秒结束，10% 超长编码调试耗时 10× 以上）。**AReaL** 提出<strong>可中断生成（Interruptible Generation）</strong>与**陈旧度感知（Staleness-Aware）解耦裁剪**；**`prime-rl`** 采用完全解耦的 `Trainer / Orchestrator / Inference` 三体异步架构，支持有界策略滞后（`max_async_level`）与针对“推理引擎（vLLM）vs 训练引擎（FSDP2）数值精度漂移”的 **Token 级重要性采样修正（TIS / MIS）**，把同步气泡转化为可持续扩展至集群乃至跨地域的流水线吞吐。
4. **多轮环境协议与 TITO 零漂移轴（`SkyRL` / `Agent-R1` / `prime-rl`）**：多轮工具轨迹交替穿插 `Assistant Action` 与 `Tool Observation`，除了必须保证 **Observation Loss Masking 严格置 0**，还面临生产级隐形杀手——**Retokenization Drift（重分词漂移）**：如果把推理生成的文本拼成字符串再重新用 Tokenizer 编码送入训练，往往因 BPE 边界合并差异导致 `token_ids` 与 Rollout 时不一致，进而令 `log_prob` 重要性比值失真。**`NovaSky-AI/SkyRL`**（`SkyRL-Gym` + `SkyRL-Train`）与 **`slime`** 将 **Token-In-Token-Out（TITO）** 轨迹直通与标准化多轮 `Gym` 接口确立为 2025–2026 的工业新范式。
5. **调度解耦与工程复用轴（`OpenRLHF` / `SkyRL` / `torchforge`）**：当 Agent Harness（如 SWE-agent、多步浏览器或深研工作流）复杂度暴增时，把 Agent 逻辑硬编码进 RL 训练循环已不可维护。2025–2026 的主流趋势是 **Router / Gateway 代理层解耦**（如 `slime` 的 SGLang Router、`SkyRL` 的 `Generator` 接口、`prime-rl` 面向 OpenAI 协议的 `Orchestrator`），让任意外部 Agent 框架只需替换推理 Base URL 即可零侵入接入大规模在线强化学习。

#### 2025–2026 八大 Agentic RL 基础设施架构全景对比

| 系统 / 框架 | 核心阵营与定位 | 硬件布局与调度底座 | 训推引擎组合 | 权重同步核心机制 | 长尾 Straggler 与异步治理 | 多轮 Agent / `loss_mask` 特色 | 最优适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`volcengine/verl`** | 字节 Seed · *HybridFlow* (EuroSys '25) | **Ray**；默认 **Colocated 共卡分时**，亦支持分离 | FSDP2 / Megatron + vLLM / SGLang | **3D-HybridEngine**：卸载优化器 + micro-DP 组内 AllGather 就地重切分 | 支持 Async Agent Loop、Partial Rollout 扩展；纯同步步仍受最长尾制约 | 完整多轮 Tool Agent Loop，Token 级 `response_mask` 严隔 Observation | 单机 8 卡 ~ 数百卡；生态最全、追求显存复用与 On-Policy 稳健收敛 |
| **`inclusionAI/AReaL`** | 蚂蚁 InclusionAI · *AReaL* (NeurIPS '25) | 独立控制器；**完全 Disaggregated 全异步** | FSDP / Megatron + SGLang / vLLM | 版本化异步广播 + 推理引擎**可中断就地热更**续跑 | **根治长尾**：无全局同步屏障，连续生产消费 Buffer + 并发限流控陈旧度 | 轨迹按版本分段绑定采样期 `log_prob`，天然适配超长 CoT/多轮调试 | 百卡 ~ 千卡大集群；轨迹长度方差极大的深度推理与 Coding Agent |
| **`THUDM/slime`** | 智谱 GLM 团队（GLM-4.5/5 后训练底座） | **Ray**；原生支持 **Colocated 与 Decoupled 异步切换** | **Megatron-LM (超大 MoE)** + **SGLang** | Megatron→SGLang 分桶 CUDA IPC / NCCL 直传，支持 **FP8 Rollout 同步** | **Data Buffer + SGLang Router** 异步采样、动态过滤与 Partial Rollout 续跑 | 可插拔自定义多轮 `generate` 钩子 + Router 透明代理外部 Agent 框架，支持 TITO | 超大规模 **MoE（如 100B–1T）** 模型的工业级多轮 Agentic RL 训练 |
| **`NovaSky-AI/SkyRL`** | UC Berkeley Sky Lab（模块化全栈） | **Ray**；支持 Colocated (Sleep/Wake) 与异步分离 | FSDP2 / Megatron + vLLM / SGLang | Colocated Sleep/Wake 显存复用 + 跨卡池 NCCL/CUDA IPC 同步 | **Async `SkyRLGymGenerator`** 轨迹级异步执行与长尾超时隔离 | 三层解耦（`SkyRL-Train` / `SkyRL-Gym` / `SkyRL-Agent`），严格 **TITO 零重分词漂移** | 多环境（Coding/SQL/Search）标准化实验对比与算法-系统协同创新 |
| **`meta-pytorch/torchforge`** | Meta / PyTorch 官方原生 RL 框架 | **PyTorch Monarch**（去 Ray，Actor Mesh 原生调度） | **TorchTitan (FSDP2/DTensor)** + **vLLM** | **TorchStore** 分布式 DTensor 内存库 + **RDMA / NVLink 直接重切分** | 全异步 `Service` 池化（`Generator` / `ReplayBuffer` / `Trainer`）+ 版本陈旧度门控 | 纯 Python 组合式 `Actor` / `Service` 编程模型，零 YAML 样板代码 | 深度绑定 PyTorch 2.x / TorchTitan / Monarch 原生栈与 RDMA 集群 |
| **`PrimeIntellect-ai/prime-rl`** | Prime Intellect（INTELLECT-2/3 底座） | **轻量三体解耦**（无重型调度器，支持集群与去中心化） | **FSDP2 (TorchTitan)** + **vLLM** | 异步权重广播 / 轻量参数文件热加载（支持跨机房去中心化同步） | **纯异步 Off-Policy + `max_async_level` 有界滞后** + Token 级 IS 抗训推数值漂移 | `Orchestrator` 通过 OpenAI 兼容接口驱动 **`verifiers`** 插件化多轮沙箱环境 | 高迭代效率异步 RL、异构/去中心化算力以及 `verifiers` 环境生态 |
| **`OpenRLHF/OpenRLHF`** | 工业级模块化开源常青标杆 | **Ray PlacementGroup** 异构卡池物理分离 | DeepSpeed / FSDP + vLLM | 跨卡池 **NCCL Broadcast** 直接推权重到 vLLM（零落盘） | 异步 vLLM Rollout Engine + Ray 并发多轮环境回调 | 模块化 `ExperienceMaker` 清晰易读，便于二次改写自定义环境与 Mask | 中小至大规模快速原型与架构教学对照 |
| **`AgentR1/Agent-R1`** | 基于 `verl` + DeepSeek-R1 范式的多轮模板 | 复用 `verl` 底座扩展多轮环境调度 | 继承 `verl` FSDP + vLLM/SGLang | 继承 `verl` 权重重切分通路 | 沙箱单步硬超时截断 + 多轮最大步数上限 | 明确定义 `BaseToolEnv` 协议与 **Step-level Observation Loss Masking** | 单卡 ~ 多机多轮搜索/代码 Tool-Use Agentic RL 入门与复现首选 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1) `volcengine/verl`（HybridFlow）：混合控制器与 3D-HybridEngine 就地重切分

精读 `verl` 源码务必盯住“控制流分派”与“显存切换瞬间”两条主线：

- **Single-Controller 数据流编排（`verl/trainer/ppo/ray_trainer.py` & `verl/single_controller/ray/base.py`）**：
  - `RayPPOTrainer.fit()` 用极其精炼的集中式 Python 循环描述完整 RL 步进：`actor_rollout_wg.generate_sequences(batch)` → `compute_ref_log_prob` → `compute_advantage`（支持 GRPO / GAE / RLOO 无缝切换）→ `actor_rollout_wg.update_actor(batch)`。
  - 底层通过 `@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)` 装饰器把中心控制器上的 `DataProto` 切片按数据并行维度分发给 `RayWorkerGroup`，各 Worker 内部仍以纯 SPMD（FSDP2 / Megatron）跑原生 NCCL 集合通信——既保留了单进程写算法的简洁性，又不引入中心节点数据面瓶颈。
- **3D-HybridEngine 零冗余重切分（`verl/workers/sharding_manager/fsdp_vllm.py` & `megatron_vllm.py`）**：
  - 核心在于 Python 上下文管理器 `with self.sharding_manager:` 的 `__enter__` / `__exit__` 生命周期：
    1. **进入 Rollout 前（`__enter__`）**：将训练态优化器状态与梯度卸载至 CPU 内存释放 HBM；仅在包含目标推理 TP 组的 **micro-DP 局部子组**内执行 `AllGather` 收集 FSDP2/Megatron 分片权重，逐层直接喂给同卡 vLLM/SGLang 引擎的 `load_weights()`，并唤醒推理 KV Cache（`wake_up`）。整个过程**不落盘、不维护双份常驻全量权重副本**。
    2. **退出 Rollout 后（`__exit__`）**：立刻挂起并释放 vLLM KV Cache 与临时推理权重视图（`sleep`），换回训练态分片与优化器进入 Actor 反向传播。
  - **关键工程取舍**：`verl` 把切换耗时压到数秒且保持严格 On-Policy（$\pi_{\text{old}} = \pi_\theta$ 零版本滞后），但显存峰值恰恰出现在 `AllGather` 正在装填推理权重的过渡窗口，必须靠逐层/分桶（bucketed）重切分与 `gpu_memory_utilization` 余量控制防止瞬间 OOM。

#### 2) `inclusionAI/AReaL`：全异步解耦、可中断生成与陈旧度门控

- **系统拓扑解耦**：集群显式划分为 **Generation Workers**（运行 SGLang/vLLM 持续从 Prompt 队列拉题解码）与 **Training Workers**（运行 FSDP/Megatron 持续从 Rollout Buffer 消费满批轨迹更新参数），中间由轻量 **Controller & Weight Sync Service** 协调版本演进。
- **可中断生成（Interruptible Generation）**：这是解决超长轨迹（如 32K 思考链或多轮调试）与权重热更新冲突的精髓。当 Trainer 产出新版本权重 $\theta^{(v+1)}$ 时，传统系统必须停接新请求并干等所有在途长请求跑完（Drain Bubble）；AReaL 允许直接中断正在生成的长轨迹，将其已生成的 Token 序列与对应阶段的行为策略 `log_prob` 暂存，秒级完成推理引擎权重热更新后，再带着已有前缀续跑剩余部分（同一条轨迹允许跨版本分段生成，每段精确绑定其采样时的行为分布）。
- **解耦 PPO/GRPO 与陈旧度控制（Staleness Control）**：
  - 全异步意味着 Trainer 消费到的轨迹可能来自 $\Delta v$ 步之前的旧权重 $\pi_{\text{behav}}$。若放任 $\Delta v$ 无界增长，重要性采样比 $\rho_t = \pi_\theta / \pi_{\text{behav}}$ 方差爆炸会导致训练崩塌。
  - AReaL 一方面在系统层通过**在途请求并发配额**硬限制平均版本滞后不超过阈值 $\eta$；另一方面在目标函数中解耦近端策略（Proximal Policy，由当前最新权重或刚更新窗口提供稳定锚点）与行为策略（Behavior Policy，用于重要性修正与裁剪），在消除同步气泡的同时稳住收敛精度。
- **关键工程取舍**：生成池与训练池的卡数配比必须随任务平均生成长度动态平衡——若训练池过快消费完 Buffer 会撞上陈旧度下限空等，若生成池过快则积压大量超龄废弃轨迹。

#### 3) `THUDM/slime`：超大 MoE 专精的 Megatron × SGLang 架构与 Router 解耦

- **核心模块路径**：`slime/ray/placement_group.py`（共卡/分离弹性编排）、`slime/backends/megatron_utils/update_weight/`（Megatron→SGLang 权重同步器）、`slime/rollout/sglang_rollout.py` 与 `slime/router/router.py`（高吞吐多轮 Agent 路由）。
- **MoE 权重分桶直传与 FP8 Rollout**：超大 MoE 模型（如数百 B 参数、Expert Parallel + Pipeline Parallel）在 Megatron 与 SGLang 之间的参数切分极其复杂。`slime` 通过分桶（Bucketed）参数收集 + 格式即时转换，经 **CUDA IPC（共卡）** 或 **NCCL Broadcast（分离）** 直接刷新 SGLang 显存；更关键的是支持将 BF16 训练权重在同步链路中实时量化为 **FP8** 喂给 SGLang 做高速 Rollout，同时在训练侧保留 BF16 计算与重要性校准，显著拉高长轨迹解码吞吐。
- **SGLang Router 驱动的透明多轮 Agentic RL**：`slime` 把 SGLang Router 置于推理前端，配合 **Data Buffer** 解耦数据生产与训练消费。外部任意多轮 Agent Harness（带复杂工具链、代码执行或浏览器交互）只需把推理请求指向 `slime` 的 Router，Router 自动拦截并记录完整的 Token IDs、采样 `log_prob` 与 `loss_mask`，同时原生利用 SGLang 的 **RadixAttention** 在多轮共享前缀上实现极高 KV Cache 命中率。
- **工程取舍**：强绑定 Megatron-LM 与 SGLang 以换取超大 MoE 规模下的极致吞吐与显存效率，对中小模型快速尝鲜的门槛略高于纯 FSDP 框架，但已成为 2025–2026 超大规模开源 MoE Agentic RL 的事实参考实现。

#### 4) `NovaSky-AI/SkyRL`：三层解耦、`SkyRL-Gym` 与 Token-In-Token-Out（TITO）契约

- **核心模块路径**：`skyrl-train/skyrl_train/trainer.py`（核心训练闭环）、`skyrl-train/skyrl_train/generators/skyrl_gym_generator.py`（异步多轮轨迹生成器）、`skyrl-gym/skyrl_gym/envs/`（标准化代码/SQL/搜索工具环境库）。
- **三层架构解耦**：`SkyRL` 清晰切分 **Train（分布式训练与权重同步）**、**Gym（统一 `init / step / close` 多轮工具沙箱环境协议）** 与 **Agent（上层任务编排）**。`SkyRLGymGenerator` 为每条轨迹启动独立异步协程，在同批内彼此隔离执行多轮 LLM 生成与工具调用，避免单个慢工具阻塞同一 Batch 其余样本的推进。
- **Token-In-Token-Out（TITO）零漂移保障**：多轮对话如果每一轮都“解码成文本 → 拼接工具输出 → 重新 `tokenizer.encode()`”，极易因为特殊控制符与 BPE 合并规则导致训练输入的 Token 序列偏离 Rollout 时的真实采样序列。`SkyRL` 在 Generator 内部直接维护 Token ID 列表，仅对新到达的 Observation 片段分词拼接并严格附加 `loss_mask = 0`，将 Rollout 侧的原始 Token IDs 与 `log_probs` 原封不动送入训练器，彻底消除重分词漂移。
- **工程取舍**：抽象层次极其清爽，适合学术界与工程团队快速接入新环境并横向对比 GRPO/PPO/异步变体；在大规模异构 MoE 极端调优上生态成熟度仍在追赶 `verl` 与 `slime`。

#### 5) `meta-pytorch/torchforge`：基于 PyTorch Monarch 与 TorchStore 的原生 Actor Mesh

- **核心模块路径**：`src/forge/controller/`（Monarch 服务网格与伸缩管理）、`src/forge/actors/`（`generator.py`、`trainer.py`、`replay_buffer.py`）、`apps/grpo/`（端到端 GRPO/多轮配方）。
- **去 Ray 的 PyTorch 原生控制面（Monarch）**：传统 RL 框架高度依赖 Ray 管理跨机对象与调度，但在 PyTorch 张量级细粒度通信和 RDMA 控制上存在一层额外抽象阻抗。`torchforge` 直接构建在 Meta 的 **PyTorch Monarch** 之上——提供类似 Single-Controller 的 Python 编程体验，底层却直接操作分布式 `ProcMesh` / `ActorMesh` 与 PyTorch 原生集合通信，把 `Generator`（vLLM）、`Trainer`（TorchTitan FSDP2/DTensor）、`ReplayBuffer` 与 `RewardActor` 全部表达为可独立扩缩容的异步 `Service`。
- **TorchStore 跨引擎 RDMA 权重重切分**：训练侧 TorchTitan 使用多维 DTensor 切分，推理侧 vLLM 使用纯 TP 切分。`torchforge` 引入分布式内存张量存储 **TorchStore**：Trainer 更新完毕后将参数以逻辑名写入 TorchStore，Generator 按自身 TP 分片视图直接通过 **RDMA / NVLink** 拉取所需切片，配合版本号校验天然支持全异步解耦流水。
- **工程取舍**：架构最面向未来且彻底贴合 PyTorch 官方技术栈（TorchTitan + DTensor + Monarch + vLLM），无臃肿配置胶水；但强依赖前沿 PyTorch/Monarch 版本与高性能互联硬件，早期社区插件数量尚不及 `verl`。

#### 6) `PrimeIntellect-ai/prime-rl`：极简三体全异步与抗训推数值漂移 IS 修正

- **核心模块路径**：`src/prime_rl/trainer/`（FSDP2/TorchTitan 训练器）、`src/prime_rl/orchestrator/`（异步采样、多轮环境与策略滞后编排）、`src/prime_rl/inference/`（vLLM 推理服务封装）。
- **三进程彻底解耦与 `verifiers` 环境生态**：`prime-rl` 拒绝重型分布式调度框架，直接拆分为 **Inference（无状态 vLLM 集群）**、**Orchestrator（纯 CPU/异步协程驱动 `verifiers` 多轮沙箱并流式打包 Batch）** 与 **Trainer（专注高 MFU 反向传播）** 三个独立角色。`Orchestrator` 通过标准 OpenAI 协议并发调用 Inference，借助 `max_async_level`（如允许落后 1–2 个权重版本）严格框定 Off-Policy 边界，既可用于单集群高吞吐异步训练，也可平滑扩展到 INTELLECT 系列跨地域去中心化算力协同。
- **直面生产隐痛：训推 Kernel 数值不一致（Train-Inference Mismatch）**：哪怕权重完全一致、策略版本差 $\Delta v = 0$，vLLM（FP8/PagedAttention/FlashInfer）与 PyTorch FSDP2（FlashAttention/BF16）计算出的同一 Token `log_prob` 仍存在微小数值偏差；在长轨迹多轮 RL 中，这种偏差会持续累积并引发梯度爆炸。`prime-rl` 在损失计算中显式引入 **Rollout 侧真实 `log_prob` 与 Trainer 侧重算 `log_prob` 的 Token 级重要性比率裁剪（Truncated Importance Sampling / Masking）**，成为 2025–2026 长程异步 RL 稳态收敛的关键秘诀之一。
- **工程取舍**：代码体量轻巧、异步吞吐极高且工程边界极度清晰；为了保持解耦简洁，它偏向原生异步 Off-Policy 范式，对追求单机极限显存共享的严格共卡（Colocated）场景并非首要设计目标。

#### 7) `OpenRLHF/OpenRLHF` 与 `AgentR1/Agent-R1`：Ray 异构卡池与多轮 Observation Masking 基线

- **`OpenRLHF`（`openrlhf/trainer/ray/ppo_actor.py`、`vllm_engine.py`、`experience_maker.py`）**：利用 Ray Placement Group 清晰隔离 Actor 训练卡组与 vLLM 推理卡组，训练步结束后经 **NCCL Broadcast** 直接把 Actor 参数推送至远端 vLLM Engine 显存（无磁盘中转），代码模块化程度极高，便于直观对照“分离卡池 NCCL 广播”与 `verl` “共卡 `3D-HybridEngine` 就地重排”的底层差异。
- **`Agent-R1` 多轮工具轨迹封装**：在多轮 Rollout 中显式抽象 `BaseToolEnv.step(action) -> (obs, reward, done)`，每次交互都将 `Assistant` 生成 Token 追加至序列并记 `action_mask = 1`，将沙箱/工具返回的 `Observation` Token 经 Chat Template 编码追加并强制记 **`action_mask = 0`**。在计算 GRPO 损失时严格执行 `shift_mask = action_mask[:, 1:]` 与 `logprobs[:, :-1]` 对齐，并校验 `shift_mask` 中所有环境位恒为 `0`——防止正奖励轨迹诱发模型“自己编造 `<tool_response>`”以及负奖励轨迹破坏语言先验。

### 4.3 核心论文精要与复现桥梁

1. **HybridFlow / verl（EuroSys 2025）— *HybridFlow: A Flexible and Efficient RLHF Framework***（Sheng et al.）
   - **核心问题**：既有 RLHF 框架要么采用纯单控制器导致底层大规模通信低效，要么采用纯多控制器把控制流硬编码进分布式通信代码难以扩展新算法，且训推权重布局失配带来巨额重切分开销。
   - **核心机制**：提出 **Single-Controller + Multi-Controller 混合编程模型**，以及支持微数据并行组内就地重排的 **3D-HybridEngine**，消除训练态（3D/FSDP）与生成态（TP）切换时的冗余显存与跨机拷贝。
   - **定量洞察与单卡复现桥梁**：在各类 RLHF/GRPO 负载上实现 **1.53×–20.57×** 端到端吞吐提升，权重重切分耗时最高降低约 **89%**。按本节点 Lab 1 精读 `ray_trainer.py` 与 `fsdp_vllm.py` 绘制完整显存峰值与切换时序图，即可彻底掌握共卡训推的工程本质。
2. **AReaL（NeurIPS 2025）— *AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning***（`inclusionAI/AReaL`）
   - **核心问题**：面向长思维链推理与多轮 Coding 的同步 RL 被长尾轨迹严重拖垮，单步内大部分 GPU 在同步屏障前空转等待。
   - **核心机制**：彻底解耦 Rollout 生成集群与 Trainer 训练集群，提出**可中断 Rollout 生成**、并发配额驱动的**陈旧度硬控**，以及将行为策略与近端参考锚点解耦的异步 PPO/GRPO 裁剪目标。
   - **定量洞察与单卡复现桥梁**：在长程数学与代码推理任务上取得高达 **2.77×** 的训练吞吐加速且最终准确率持平甚至反超同步基线。本地无需千卡集群——只需编写一个双峰耗时分布模拟器（90% 轨迹 3 秒完成 + 10% 长尾轨迹 30 秒完成），即可定量复现“同步屏障等待气泡率”与“异步缓冲 + Staleness 裁剪”的有效吞吐对比曲线。
3. **DeepSeek-R1（arXiv 2025.01，`arXiv:2501.12948`）& DeepSeekMath（GRPO）— *Incentivizing Reasoning Capability in LLMs via Reinforcement Learning***
   - **核心问题**：在不依赖昂贵人工过程标注（PRM）和重型 Critic 价值网络的前提下，如何靠纯强化学习在大规模可验证任务上激发长链推理与自我纠错能力。
   - **核心机制**：采用 **GRPO**（同一 Prompt 采样 $G$ 条轨迹，以组内标准化得分 $\hat{A}_i=(r_i-\mu_r)/(\sigma_r+\varepsilon)$ 替代 Critic，配合 Schulman 无偏非负 KL 估计器 $e^{\log\pi_{\text{ref}}-\log\pi_\theta}-(\log\pi_{\text{ref}}-\log\pi_\theta)-1$），仅用确定性规则奖励（数学终态正确性 / 代码单测通过 + 思维格式合规）驱动训练，并辅以少量冷启动 SFT 解决纯 RL 早期可读性问题。
   - **定量洞察与单卡复现桥梁**：去除 Critic 立即释放 **~40%–50%** RL 显存，且纯终态可验证奖励会自发涌现“自我反思校验”与响应长度随步数平滑增长的现象。利用本节点第 3 节代码升级为 Lab 2（单卡 12–24GB + `Qwen2.5-0.5B/1.5B` LoRA + BF16 跑 50 步多轮工具 GRPO，并做 **Observation Mask 开/关消融**），即可在本地完整验证策略收敛与梯度污染现象。
4. **2025–2026 异步与多轮系统合流洞察（SkyRL / slime / torchforge / prime-rl）**
   - **核心共识**：从单轮数学推理走向真实 SWE/Browser/Deep Research Agentic RL 后，工程成败取决于四个硬指标——**TITO 零重分词漂移**（`SkyRL` / `slime`）、**可中断/有界陈旧度异步解耦**（`AReaL` / `prime-rl` / `torchforge`）、**跨引擎低开销重切分（IPC / RDMA TorchStore / FP8 Rollout）** 以及 **训推数值不一致的 Token 级 IS 稳定修正**（`prime-rl`）。

#### 跨阶段知识网络衔接

- **确定性 Verifier 与沙箱评测**：衔接 [`eval-harness-ci`](/notes/02-agent-infra-advanced/eval-harness-ci/)——生产级 Agent 评测里的沙箱终态单测判定器，正是 Coding Agentic RL 中最防作弊（Reward Hacking）的确定性 Verifier 奖励源。
- **分布式训练并行底座**：衔接 [`nccl-3d-parallel`](/notes/04-ai-infra-advanced/nccl-3d-parallel/)——理解 Megatron TP/PP/DP 与 FSDP2 的真实张量切分布局，才能看懂 `3D-HybridEngine`、`slime` Megatron 权重同步与 `TorchStore` DTensor 重排究竟在搬运什么。
- **下游生产闭环与融合项目**：衔接 [`agent-prod-flywheel`](/notes/05-capstone-and-internship/agent-prod-flywheel/)（把线上失败轨迹聚类反哺回离线评测与后训练数据飞轮）与 [`capstone-build`](/notes/05-capstone-and-internship/capstone-build/) 蓝图 C。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 顶会论文 + 标杆源码 | **HybridFlow / verl** · EuroSys '25 | Single+Multi-Controller 混合编程模型、3D-HybridEngine 零冗余就地重切分、多轮 Tool Agent Loop | [`volcengine/verl`](https://github.com/volcengine/verl)（`ray_trainer.py` / `fsdp_vllm.py`） |
| 前沿顶会论文 + 源码 | **AReaL** · NeurIPS '25 | 全异步 Rollout/Trainer 物理分离、可中断生成热更权重、陈旧度门控与解耦 PPO/GRPO 裁剪 | [`inclusionAI/AReaL`](https://github.com/inclusionAI/AReaL) |
| 超大 MoE 工业底座 | **slime** · THUDM / GLM | Megatron-LM × SGLang 分桶权重直传、FP8 Rollout 同步、Data Buffer 与 SGLang Router 透明 Agent 代理 | [`THUDM/slime`](https://github.com/THUDM/slime)（`megatron_utils/update_weight/` / `sglang_rollout.py`） |
| 模块化多轮全栈 | **SkyRL** · UC Berkeley Sky Lab | `SkyRL-Train` / `SkyRL-Gym` / `SkyRL-Agent` 三层解耦、异步 Generator 与 TITO 零重分词漂移 | [`NovaSky-AI/SkyRL`](https://github.com/NovaSky-AI/SkyRL)（`skyrl_gym_generator.py`） |
| PyTorch 官方原生栈 | **torchforge** · Meta / PyTorch | PyTorch Monarch Actor Mesh（去 Ray）、TorchTitan + vLLM、TorchStore RDMA DTensor 权重重切分 | [`meta-pytorch/torchforge`](https://github.com/meta-pytorch/torchforge)（`src/forge/actors/` / `apps/grpo/`） |
| 异步三体 & 去中心化 | **prime-rl** · Prime Intellect | `Trainer / Orchestrator / Inference` 轻量解耦、`verifiers` 多轮环境、`max_async_level` 与抗训推数值漂移 IS 修正 | [`PrimeIntellect-ai/prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl)（`src/prime_rl/orchestrator/`） |
| 里程碑论文 + 仓库 | **DeepSeek-R1** · arXiv 2025.01 & **DeepSeekMath** | GRPO 去 Critic 显存减半、确定性规则/单测奖励、无偏非负 KL 估计与涌现长思维链 | [`deepseek-ai/DeepSeek-R1`](https://github.com/deepseek-ai/DeepSeek-R1)（`arXiv:2501.12948`） |
| 标杆对照源码 | **OpenRLHF** & **Agent-R1** | Ray PlacementGroup NCCL Broadcast 分离卡池对照、`BaseToolEnv` 步骤级 Observation Loss Masking | [`OpenRLHF/OpenRLHF`](https://github.com/OpenRLHF/OpenRLHF) · [`AgentR1/Agent-R1`](https://github.com/AgentR1/Agent-R1) |

## 5. 知识掌握清单
- [ ] `[L1]` 能画出完整 Agentic RL 单步数据流：Prompt 采样 → 多轮 Rollout + 沙箱交互 → Verifier 打分 → 优势估计 → Actor 更新 → Weight Sync
- [ ] `[L1]` 能从显存、模型副本数与通信量三方面定量对比 GRPO（$16\text{–}18\Psi$）与经典 PPO（$36\Psi$）
- [ ] `[L1]` 能精准写出多轮对话的 `loss_mask` 移位对齐代码（`shift_mask = pad_mask[:, 1:]`），零 Off-by-one 误差地屏蔽所有 Prompt 与 Observation Tokens
- [ ] `[L2]` 讲清 `verl`（HybridFlow）的 Single-Controller 与 Multi-Controller 分工，以及 `3D-HybridEngine` 的零冗余权重重切分机理与显存峰值瞬间
- [ ] `[L2]` 能对比 Colocated 共卡模式与 Disaggregated 异步分离模式（`AReaL` / `prime-rl`）在气泡率、显存和 Off-Policy 陈旧度上的权衡，并会手算 Straggler 气泡率
- [ ] `[L2]` 掌握治理长尾 Straggler 轨迹与沙箱雪崩的工程手段（Partial Rollout、Oversampling 早停、Warm Sandbox Pool、四维 cgroup 限额与 Semaphore 背压）
- [ ] `[L2]` 在单卡上独立跑通第 3 节 GRPO 闭环并观察奖励、Schulman 非负 KL 与显存峰值曲线
- [ ] `[L3]` 能解释 **TITO（Token-In-Token-Out）** 为何能根治多轮重分词漂移，并说明 `SkyRL` 与 `slime` SGLang Router 的零侵入接入范式
- [ ] `[L3]` 能分析“同版权重下推理引擎（vLLM/FP8）与训练引擎（FSDP2/BF16）的 `log_prob` 数值不一致”问题，并写出 Token 级截断重要性采样（TIS/MIS）稳定修复方案
- [ ] `[L3]` 能按模型形态（稠密 vs 超大 MoE）与集群规模，在 `verl`、`AReaL`、`slime`、`SkyRL`、`torchforge`、`prime-rl` 六大标杆框架中给出定量选型决策

## 6. 动手 Lab / 实战任务

> **内置 Red→Green Kata 速跑（Tier 0 纯 CPU）**：先跑 `python scripts/run-labs.py --node agentic-rl-infra` 观察红灯（`TODO`），在 `labs/exercise.py` 实现多轮 `build_trajectory_loss_mask`（含 next-token 移位对齐）、组内优势、GRPO 裁剪目标与 Schulman KL 直到全绿，再用 `--mode bugs` 复现 Observation 泄漏与 Off-by-one 错位事故（参考实现见 `labs/solution.py`）。

### Kata 验收契约表（Contract Matrix）

| 验证环节 | 入口命令 / 文件 | 核心不变量与通过门槛 | 故障注入对照（`--mode bugs`） |
| :--- | :--- | :--- | :--- |
| Tier 0 Red→Green Kata | `python scripts/run-labs.py --node agentic-rl-infra` | `shift_mask` 零 Off-by-one 且全 Observation 恒为 `0`；组内优势均值 0；GRPO Clip 正确处理正负优势；Schulman KL 严格非负 | 漏掩码 Observation 与未移位 `raw_mask[:-1]` 引发梯度污染 |
| Lab 1 `verl` 架构精读 | `./notes/verl-arch.md` | 标注源码行号绘制 `ray_trainer.py` + `fsdp_vllm.py` 权重重切分时序与显存峰值瞬间，对照 OpenRLHF 4 项差异 | 混淆“落盘加载”与“micro-DP AllGather 零冗余就地重排” |
| Lab 2 单卡多轮 GRPO | `Qwen2.5-0.5B/1.5B`（LoRA+BF16） | 正确掩码组 50 步验证准确率升 **$\ge 15\%$** 且 KL 平稳；关闭掩码组清晰复现 KL 飙升或自造 `<tool_response>` | 全 0 组方差坍塌或 Observation 泄漏导致模型练废 |

### Lab 1：`verl` 架构精读与全链路时序图绘制
- **执行步骤**：克隆并精读 `volcengine/verl` 的 `ray_trainer.py` 与 `fsdp_vllm.py`（权重同步逻辑），在 `./notes/verl-arch.md` 中绘制一张完整时序图，标注 FSDP2 训练态权重如何卸载优化器、经 `AllGather` 重排进 vLLM TP 推理权重，并列出与 OpenRLHF 异步卡池的 4 项工程差异。
- **验收标准**：能指着源码行号讲清“显存峰值出现在哪一瞬间”“权重同步如何避免双倍显存”。

### Lab 2：单卡 0.5B/1.5B 模型多轮工具 GRPO 实战与 Mask 消融
- **执行步骤**：将第 3 节脚本升级为接入 `Qwen/Qwen2.5-0.5B-Instruct`（LoRA + BF16 + Gradient Checkpointing，单卡 12~24GB 可跑），构造 200 道确定性 Python 计算/列表处理题，跑 50 步 GRPO（$G=4$）。额外做一组消融：**故意关闭 Observation 掩码（全置 1）** 对比训练稳定性。
- **定量验收标准**：正确掩码组在 50 步内验证集工具调用准确率上升 **≥ 15%** 且 KL 散度保持平稳；关闭掩码组清晰复现 KL 飙升或幻觉输出 `<tool_response>` 现象，附完整训练日志与显存峰值记录。

### 进阶挑战任务（Stretch Challenges）

- **`[S1]` 双峰 Straggler 异步气泡仿真器**：用纯 Python 仿真 64 并发轨迹（90% 耗时 3 s + 10% 耗时 30 s），定量对比“纯同步屏障”“Oversampling 早停”“AReaL 可中断全异步（限制 $\Delta v \le 2$）”三种策略的有效吞吐（`traj/s`）与 GPU 空转气泡率。
- **`[S2]` TITO vs Retokenization Drift 实测探针**：用真实 Qwen2.5 Tokenizer 对 50 条多轮工具调用对话分别执行“逐轮拼接原始 `token_ids`（TITO）”与“合并成完整字符串再 `encode()`”，统计发生 Token ID 错位的样本占比与错位边界特征。
- **`[S3]` 训推数值偏差 TIS 稳定性测试**：在 Lab 2 的 GRPO 循环中人为给 `old_lp` 注入均值为 0、尾部达 `1.5` 的模拟 FP8/BF16 数值扰动，对比无保护标准 GRPO 与加 Token 级截断重要性采样（TIS）的梯度范数 `grad_norm` 稳定性曲线。

## 7. 过关自检题（含折叠参考要点）

1. **`[L1]` 为什么多轮 Agentic RL 必须用 `loss_mask` 把所有 Observation Tokens 掩码为 0？如果在做 Next-Token 移位（`shift_mask = pad_mask[:, 1:]`）时错位了 1 个 Token 会发生什么？**

<details><summary>参考思路与定量要点</summary>

- **必须掩码的原因**：Observation 是外部环境转移函数 $P(o_t \mid s_t, a_t)$ 的输出，不受策略参数 $\theta$ 控制。若计入梯度，正奖励会鼓励模型自己凭空编造工具返回文本（幻觉），负奖励会惩罚合法报错格式，同时把环境文本的超大 KL 散度错误归咎于策略。
- **错位 1 个 Token 的危害**：`logits[:, t]` 预测的是 `input_ids[:, t+1]`。若未左移对齐，Assistant 最后一个有效动作 Token（或 `<eos>`）可能被误遮，而 Observation 的第 1 个起始标签（如 `<tool_response>`）会被错算成梯度，直接导致模型学会在不该结束时提前终止或自发吐出环境标签。

</details>

2. **`[L1]` 在 GRPO 相比 PPO 省掉 Critic 模型之后，32B 模型静态显存降幅有多大？整个系统的下一块显存与吞吐瓶颈又转移到了哪里？**

<details><summary>参考思路与定量要点</summary>

- **静态显存直降 50%–55%**：PPO 需常驻 Actor + Critic + Ref + RM 共 $36\Psi$（32B 达 1,152 GB）；GRPO 移除 Critic 与 RM 后仅剩 $16\text{–}18\Psi$（512–576 GB）。
- **显存新瓶颈**：Rollout 阶段的大组并发 KV Cache（$B \times G \times S$，尤其 $G=8\sim 16$ 且长思维链时）以及反向传播阶段的 Activations + 巨型 FP32 Logits 张量（`[B, S, 152K]` 动辄 10 GB+/卡，需 Chunked Cross-Entropy / Liger-Kernel 消除）。
- **吞吐新瓶颈**：彻底转移到 **Rollout 长尾解码（70%–85% 墙钟）+ 高并发沙箱执行 I/O**。

</details>

3. **`[L2]` 对比 Colocated（共卡分时 + 3D-HybridEngine）与 Disaggregated（独立 Rollout/Train 异步卡池），你如何根据集群规模和任务特征做选型？**

<details><summary>参考思路与定量要点</summary>

- **Colocated 选型条件**：中小规模集群（如 8~128 卡）、轨迹长度方差可控、追求严格 On-Policy 收敛与极高显存复用率。通过 `3D-HybridEngine` 消除额外副本，每张卡既服务吞吐又参与训练。
- **Disaggregated 异步选型条件**：百卡~千卡大集群 + 超长多轮 Coding/Research Agent（单条轨迹从 3 秒到数分钟不等）。此时同步等待的 Straggler 气泡可吃掉 60%–80% 算力，拆出独立 Rollout 卡池持续喂给缓冲队列，并限制最大策略滞后步数（如 $\Delta v \le 2$）配合可中断热更与重要性采样裁剪，能把有效吞吐拉高 **2.5×–3.5×**。

</details>

4. **`[L2]` 当 1000 个并发 Coding Rollout 同时触发 `pytest` 或 Docker 编译时，系统最先崩溃的往往是哪一环？怎么用 Agent Infra 手段兜底？**

<details><summary>参考思路与定量要点</summary>

- **最先崩溃点**：宿主机级联资源枯竭——冷启动大量容器打爆 Docker Daemon / OverlayFS inode、fork 炸弹耗尽内核 PID/内存、编译缓存并发写打满磁盘 IOPS，反过来阻塞 Rollout Worker 引发心跳超时雪崩。
- **兜底架构**：① 沙箱节点与 GPU 节点物理隔离；② 预热固定规模的 **Warm Sandbox Pool**，按需借用并在超时或异常后直接销毁补新；③ 沙箱网关加 **Semaphore 限流 + 有界排队背压**；④ 单容器强制 cgroup CPU/Memory/PIDs/Wall-time 硬上限 + 只读测试集挂载防 Verifier 作弊。

</details>

5. **`[L2]` 为什么在多轮 Agentic RL 中不能把 Rollout 生成的对话拼成纯文本再交给 Trainer 重新 `tokenizer.encode()`？工业界用什么契约根治这一问题？**

<details><summary>参考思路与定量要点</summary>

- **Retokenization Drift（重分词漂移）**：BPE 分词器的合并决策受相邻字符上下文影响，把多轮生成文本重新编码后，可能在特殊角色标记、标点或代码块边界产出与 Rollout 采样时不同的 `token_ids`；
- **训练危害**：`old_logprobs` 是按 Rollout 原始 Token 序列算出来的，重分词后送入 Trainer 重算的 `new_logprobs` 位置和 Token 都错位，导致重要性比值 $\rho_t = \pi_\theta / \pi_{\text{old}}$ 严重失真、KL 异常跳升甚至梯度爆炸；
- **根治契约（TITO）**：像 `SkyRL` 与 `slime` 那样贯彻 **Token-In-Token-Out**——Rollout 侧原样保留每轮生成的 `token_ids` 与 `rollout_logprobs`，仅对新到达的外部 Observation 片段单独分词追加并标 `loss_mask=0`。

</details>

6. **`[L3]` 为什么即便完全消除了策略滞后（$\Delta v = 0$）并做到了 TITO，在“FP8 vLLM Rollout + BF16 FSDP2 Trainer”组合下长程 RL 依然可能训练崩塌？如何定量诊断并修复？**

<details><summary>参考思路与定量要点</summary>

- **根因（Train-Inference Kernel Mismatch）**：推理引擎（FP8 量化权重/激活、PagedAttention、FlashInfer）与训练引擎（BF16、FlashAttention）底层数值精度与浮点归约顺序不同，对同一 Token 计算出的 `log_prob` 存在微小偏差；在长尾探索 Token（低概率区）这种偏差可达 `1.0+`，进入 $\exp(\log \pi_\theta - \log \pi_{\text{behav}})$ 后产生剧烈离群重要性权重，累积多轮后引爆梯度；
- **诊断方法**：固定同版权重，对同一批 TITO 轨迹计算推理侧 `lp_rollout` 与训练侧 `lp_train` 的逐 Token 差值分位数（盯 P99 偏差）；
- **工业修复**：在损失函数中保留推理侧真实采样概率 `lp_rollout` 作为行为策略分母，引入 **`prime-rl` 风格 Token 级截断重要性采样（TIS / MIS）** 对极端比值实施上界截断或掩码剔除，必要时将关键归一化层/输出头保持高精度同步。

</details>

7. **`[L3 · Staff 系统架构追问]` 假设你带队在 256×H100 集群上为一个 70B Coding Agent 做大规模多轮 GRPO 后训练（单条轨迹 5–20 轮，需在容器里跑真实 Git 仓库 `pytest`，90% 轨迹 15 秒完成、10% 长尾耗时 180 秒）。请分三轮给出整体拓扑设计、卡数配比与稳定性护栏。**

<details><summary>参考思路与 Staff 三轮深度回答要点</summary>

- **第 1 轮（拓扑选型与卡池切分）**：
  - 面对 **P99/P50 高达 12× 的极端长尾方差**，纯同步 Colocated 会把 75%+ GPU 烧在空等屏障上，因此果断采用 **Disaggregated 全异步架构**（参考 `AReaL` / `slime` / `prime-rl`）：按 Rollout 占 ~75% 耗时特征，初配 **192 卡 Rollout 池**（48 组 TP=4 SGLang/vLLM 实例开启 RadixAttention 多轮前缀复用 + FP8 Rollout）+ **64 卡 Trainer 池**（FSDP2/Megatron BF16），并配备完全独立物理隔离的 **CPU 沙箱集群**（数千预热容器 + 镜像本地 NVMe 缓存）；
  - 控制面采用 SGLang Router / OpenAI 兼容 Orchestrator 代理外部 Coding Agent Harness，原样透传 TITO `token_ids` 与 `rollout_logprobs`。
- **第 2 轮（权重热更、长尾治理与动态再平衡）**：
  - **可中断热更 + 有界陈旧度**：采用类似 `AReaL` 的可中断生成或 `max_async_level <= 2` 版本门控——Trainer 每产出新版本权重经跨机 IB RDMA（或 NCCL Broadcast）分桶推送到 Rollout 池，单次 70B 权重新版同步压至数秒内；超龄轨迹按版本号直接丢弃或由解耦近端锚点加 IS 裁剪吸收；
  - **动态配比闭环**：监控 Rollout Buffer 积压深度与平均策略滞后 $\overline{\Delta v}$——若 Buffer 枯竭说明 Rollout 不足，动态把部分节点切入生成池；若积压过深说明滞后风险抬升，降速限流防止算力浪费在超龄轨迹上。
- **第 3 轮（算法-系统联合稳定性与防作弊护栏）**：
  - **数据与梯度完整性**：强制 TITO 零重分词、运行时断言 `<tool_response>` 位 `shift_mask == 0`、启用 Schulman 非负 KL、过滤全 0 方差题组、接入 **TIS/MIS** 兜住 FP8 Rollout ↔ BF16 Train 数值漂移；
  - **沙箱防作弊与混沌容错**：测试脚本与 Git 基准提交以只读卷挂载并校验 SHA-256 杜绝 Agent 篡改单测骗分；沙箱执行超时 `SIGKILL` 整组进程并销毁重建；Rollout/Trainer 任一节点掉卡时，控制面自动摘除故障实例并从最新 Async Checkpoint 无缝续训。

</details>
