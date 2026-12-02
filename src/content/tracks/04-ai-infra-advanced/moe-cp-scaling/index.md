---
id: moe-cp-scaling
title: MoE 专家并行与长上下文
titleEn: MoE & Context Parallel
stage: 扩展剖析层
stageEn: Scale & Profiling
stageOrder: 3
order: 1
prereqs: [flash-attention, nccl-3d-parallel]
crossPrereqs: []
status: todo
deliverable: 拆解 Ring Attention/Ulysses CP 与 DeepSeek-V3 MoE EP/DualPipe 通信掩盖，完成量化成本分析笔记
---

# MoE 专家并行与长上下文

> **为什么要学**：2024–2026 年的旗舰大模型已全面转向 **超长上下文（128K–1M+）** 与 **稀疏混合专家 MoE（如 DeepSeek-V3 / Qwen3-MoE）**。仅懂传统的 Dense 3D 并行已不足以驾驭当代千卡训练与高并发部署，**Context Parallelism（CP）** 与 **Expert Parallelism（EP）+ 极端通信掩盖** 是现代 AI Infra 最前沿的核心护城河。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：超长上下文（Context Parallel）靠“首尾对称配对（ZigZag）”把下三角注意力切得四张卡干活一样多；稀疏大专家模型（MoE）靠“只叫 8 位对口专家干活”省 95% 算力，但必须防热点专家累死和低并发下每专家分不到足够活干。
- **生活类比**：
  - **ZigZag Ring Attention**：4 名老师要批改一本从简单（第 1 章只需看前 1 页）到极难（第 8 章要核对前 8 页）的作业。若按顺序分给 4 人（`{1,2}, {3,4}, {5,6}, {7,8}`），4 号老师工作量是 1 号的 **7 倍**！只要首尾配对分给 `{1,8}, {2,7}, {3,6}, {4,5}`，每人难度之和都是 **9**，瞬间绝对公平！
  - **MoE 专家并行**：一家 256 位专科医生的超级医院（DeepSeek-V3），每位病人只挂 8 个对口科室（省 95% 诊费）。但如果分诊台总把人往 3 号网红医生那儿塞就会大堵车，DeepSeek 给过载医生临时微调挂号优先级偏置（Aux-Free Balancing），不干扰医术就让全院诊室负荷拉平！
- **16 行零依赖可跑玩具**（1 秒看到顺序切分 7× 失衡 vs ZigZag 1.00× 绝对均衡 + MoE 单专家 Batch 稀释）：

```python
# 1. Causal 下三角计算量：8 个连续块的积分面积依次为 0.5, 1.5, ..., 7.5
blocks = [i + 0.5 for i in range(8)]
contig = [blocks[2*r] + blocks[2*r+1] for r in range(4)]           # {0,1}, {2,3}, {4,5}, {6,7}
zigzag = [blocks[r] + blocks[7-r] for r in range(4)]               # {0,7}, {1,6}, {2,5}, {3,4}
print(f"顺序切分各卡工作量: {contig} -> 最忙/最闲 = {max(contig)/min(contig):.2f}x (严重木桶!)")
print(f"ZigZag  各卡工作量: {zigzag} -> 最忙/最闲 = {max(zigzag)/min(zigzag):.2f}x (完美均衡!)")

# 2. MoE Decode 稀释：256 专家选 Top-8，全局并发 128 时每专家只分到多少 Token？
E, K, B_global = 256, 8, 128
b_expert = B_global * K / E
p_active = 1 - (1 - K / E) ** B_global
print(f"MoE B_global={B_global} -> 单专家期望仅 {b_expert:.1f} tok，但 {E*p_active:.0f}/{E} 个专家都要搬权重!")
```

- **进入本节前记住这 3 个词**：
  1. **ZigZag Ring CP**：将长序列切成 $2P$ 块首尾对称配对，把 Causal 注意力的多卡负载从 7× 偏斜拉平到 1.0×；
  2. **Aux-Free Load Balancing**：仅用动态偏置 $b_i$ 调节选专家排序而不碰加权权重，零梯度副作用解决路由坍塌；
  3. **单专家有效 Batch（$B_{\text{expert}} = B_{\text{global}} K / E$）**：解释了为何 MoE 推理必须靠超大并发 EP 把专家拉回计算受限区。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

当代大模型演进撞上了两堵传统 Dense 3D 并行无法解决的硬墙：

1. **超长上下文墙（128K–1M Tokens）**：哪怕开启 FlashAttention 与全量 Activation Checkpointing，仅保存每一层的输入激活（$2 b s h L$ Bytes）在 $s = 512\text{K}, L = 80, h = 8192$ 时仍需 $2 \times 524288 \times 8192 \times 80 \approx \mathbf{687\text{ GB}}$，即使 8 卡 TP+SP 仍彻底装不下！必须在序列维跨卡切分 Attention 计算——即 **Context Parallelism（CP）**。
2. **稠密算力扩展墙（MoE 稀疏破局）**：**DeepSeek-V3** 总参数高达 **671B**，但通过 Top-8 / 256 细粒度专家路由，每个 Token 仅激活 **37B** 参数（单 Token 训练 FLOPs 仅为同等 671B Dense 模型的 **~5.5%**，仅花 2.788M H800 GPU hours 完成 14.8T Tokens 训练！）。然而 MoE 把瓶颈从算力直接甩给了**跨节点 `All-to-All` 路由通信**、**热点专家负载失衡**以及**Decode 阶段每专家 Batch 过小掉回 Memory-bound**。

```mermaid
flowchart LR
    FRONTIER["前沿架构双引擎"] --> LONG["超长上下文 (128K-1M Tokens)"]
    FRONTIER --> MOE["稀疏 MoE (如 DeepSeek-V3 671B-A37B)"]

    LONG --> RING["ZigZag Ring Attention (P2P 环传 KV + 均衡 Causal 负载)"]
    LONG --> ULY["DeepSpeed Ulysses (All-to-All 转置为 Head 并行)"]
    RING --> USP["USP 混合并行 (机内 Ulysses + 机间 Ring)"]
    ULY --> USP

    MOE --> EP["Expert Parallelism (Dispatch All-to-All -> Grouped GEMM -> Combine)"]
    EP --> DUAL["训练掩盖: DualPipe 双向流水线 + 细粒度 FP8"]
    EP --> DEC["推理破局: PD 分离 + 超大 Decode EP 拉高单专家有效 Batch"]
```

## 2. 核心原理深挖

### 2.1 Context Parallelism：ZigZag Ring Attention vs DeepSpeed Ulysses

将长度为 $S$ 的超长序列分配给 $P_{\text{cp}}$ 张 GPU，两大主流范式的第一性原理对比如下：

1. **Ring Attention（ICLR 2024）与 ZigZag 负载均衡**：
   - 每卡常驻本段 $Q_r$（长度 $S/P_{\text{cp}}$），并沿逻辑环分 $P_{\text{cp}}$ 步异步 P2P 传递 $K_j, V_j$ 块：在计算第 $k$ 步局部 FlashAttention 的同时，后台流发送当前 KV 给下游并接收下一块 KV，各步输出通过 **Online Softmax**（精确维护 $m, l, \tilde{O}$）无损合并。
   - **通信-计算重叠临界点**：每步局部计算量 $F_{\text{step}} \propto (S/P_{\text{cp}})^2 h$，每步 KV 通信量 $V_{\text{step}} \propto (S/P_{\text{cp}}) h_{\text{kv}}$。计算按 $S^2$ 暴涨而通信仅按 $S$ 增长——**序列越长，Ring Attention 越容易把通信 100% 藏在计算背后！**
   - **Causal Mask 严重负载不均与 ZigZag 一行破局**：若对 4 张卡按朴素连续切片分配 `[0..N/4), [N/4..N/2), [N/2..3N/4), [3N/4..N)`，在下三角因果掩码下：Rank 0 的 Query 只需看前 $1/4$ 面积的 $1/2$（即总三角形的 **1/16**），而 Rank 3 要看整个底部梯形（总三角形的 **7/16**），**负载悬殊高达 7 倍**，Rank 0 算完 85% 时间都在干等 Rank 3！
   - **ZigZag Ring Attention 解法**：将序列切成 $2 P_{\text{cp}}$ 个块，把首尾对称块配对塞给每张卡——对 4 卡（8 块 $0 \dots 7$）：

     $$
     \text{Rank }0:\{0, 7\},\quad \text{Rank }1:\{1, 6\},\quad \text{Rank }2:\{2, 5\},\quad \text{Rank }3:\{3, 4\}
     $$

     每张卡两块有效计算面积之和恒为 $1+8 = 2+7 = 3+6 = 4+5 = 9$（单位子三角），**瞬间实现 100% 完美负载均衡！**

2. **DeepSpeed Ulysses（2023）与 USP 混合并行**：
   - 切分前后使用两次 **`All-to-All` 转置**：先从 `[B, S/P, H, D]` 转置为 `[B, S, H/P, D]`（每卡拿齐完整序列 $S$，只负责 $H/P$ 个注意力头），直接调零修改的标准 FlashAttention，算完再 `All-to-All` 转回序列切分。
   - **致命短板（GQA Head 天花板）**：Ulysses 并行度 $P_{\text{cp}}$ 严格受限于注意力头数——在现代 **GQA** 模型中（如 Llama-3 仅有 $n_{\text{kv}} = 8$ 个 KV Head），超过 8 卡后不得不复制 KV 造成带宽浪费！

| 维度 | ZigZag Ring Attention | DeepSpeed Ulysses | USP（机内 Ulysses + 机间 Ring） |
| :--- | :--- | :--- | :--- |
| 通信原语 | 异步点对点 P2P Send/Recv | 2 次同步 `All-to-All` | 机内 NVLink `All-to-All` + 机间 P2P |
| 总通信字节（单卡前向） | $4 (P_{\text{cp}}-1)\frac{S}{P_{\text{cp}}} b h_{\text{kv}}$（随 $P_{\text{cp}}$ 增） | $4 \frac{P_{\text{cp}}-1}{P_{\text{cp}}} S b (h + 2h_{\text{kv}}) / P_{\text{cp}}$（更低） | 兼得低通信量与长距离隐藏 |
| 计算-通信重叠度 | 极高（长序列可 100% 掩盖） | 难以与 Attention 内部重叠 | 机间通信可被完全掩盖 |
| 扩展上限 | **理论上无限（不受 Head 数限制）** | **卡死在 $P_{\text{cp}} \le n_{\text{kv}}$（GQA 仅 8 卡）** | 突破 GQA 上限，适配 1M+ 上下文 |

### 2.2 Expert Parallelism（EP）：Dispatch/Combine、负载均衡与 Grouped GEMM

在 MoE 层中，Router 计算门控分数 $g = \operatorname{Softmax}(x W_r)$ 并为每个 Token 选出 **Top-$K$** 个专家（如 DeepSeek-V3 从 $E=256$ 个路由专家选 $K=8$ 个，外加 1 个常驻 Shared Expert）。将 $E$ 个专家均匀放到 $P_{\text{ep}}$ 张卡上后，每层 MoE 经历三大工程核心步骤：

1. **Dispatch `All-to-All`**：根据路由表重排（Permute）Token，把每个 Token 的隐藏状态（BF16 为 $2h$ 字节，FP8 下直接减半为 $h$ 字节！）精准分发到目标专家所在 GPU。若路由均匀，每个 Token 平均产生约 $K \cdot \frac{P_{\text{ep}}-1}{P_{\text{ep}}}$ 份跨卡流量。
2. **本地 Grouped GEMM**：到达同一张卡的 Token 会按不同数量 $[m_1, m_2, \dots, m_{E_{\text{local}}}]$ 落入该卡的多个专家。如果用 Python `for` 循环逐专家调 `torch.matmul`，会触发大量碎小 Kernel 启动开销并打不满 SM；**Grouped GEMM（CUTLASS / DeepGEMM）** 在单个 Persistent Kernel 内通过动态 Tile 调度并行算完该卡所有变长专家矩阵乘！
3. **Combine `All-to-All`**：将专家输出按原路由逆映射发回原卡，乘以门控权重 $g_i$ 加权求和还原。

**热点专家灾难与 Auxiliary-Loss-Free 负载均衡**：
如果 Router 发生路由坍塌（例如 80% Token 涌向同一张卡上的 Expert 3），将同时引爆两大灾难：① **木桶长尾延迟**（所有其他卡算完原地干等热点卡）；② **动态激活 OOM**（该卡临时 Token 缓冲暴涨 $10\times$）。早期强制 `Token Dropping`（超出容量直接丢弃）会损害精度，传统的辅助均衡损失（Aux Loss）又会与主语言建模梯度打架；**DeepSeek-V3 首创 Auxiliary-Loss-Free Load Balancing**：为每个专家维护动态偏置 $b_i$，仅在 Top-$K$ 选专家时用 $s_{t,i} + b_i$ 排序（若某专家过载就微调降低 $b_i$，闲置就调高 $b_i$），而在最终加权输出时仍使用原始 $s_{t,i}$——**零梯度干扰、近乎完美的全局负载均衡！**

### 2.3 DeepSeek-V3 系统工程精读：细粒度 FP8、DualPipe 与大 EP 推理

1. **细粒度 FP8 混合精度训练（克服离群值 + 提升累加精度）**：
   - 激活采用 **$1 \times 128$（Tile-wise）缩放**、权重采用 **$128 \times 128$（Block-wise）缩放**，彻底隔离局部离群值；
   - 针对 Hopper Tensor Core `WGMMA` 内部 FP8 累加器实际精度仅约 14-bit（易在大 $K$ 维累积舍入误差）的硬件隐秘缺陷，DeepSeek 在 `DeepGEMM` 中每 4 次 MMA 间隔将累加结果主动提升到 CUDA Core 的 **FP32 寄存器**中高精度累加，将 FP8 训练与 BF16 的相对 Loss 误差锁死在 **$< 0.25\%$**！
2. **DualPipe（双向流水线，将跨节点 `All-to-All` 几乎彻底藏光）**：
   - 671B MoE 跨 8 节点（EP64）训练时，IB 跨机 `All-to-All` 原本占总耗时近 50%！
   - **核心破局**：DualPipe 从流水线**首尾两端同时双向喂入 Micro-batch**，并把每个前向/反向块拆分为 `Attention`、`All-to-All Dispatch`、`MLP`、`All-to-All Combine` 4 个子段，利用双向交错让 **Forward 流的跨机 `All-to-All` 通信** 严格重叠在 **Backward 流的本地 Attention/MLP 计算** 上（反之亦然），同时通过定制通信库 **DeepEP**（仅占 ~20 个 SM 跑 IB/NVLink 融合内核）实现零气泡异步传输！
   - **显存代偿**：因为正反双方向都在同时跑不同层段，每张卡需要保存 **2 份模型权重**（但由于大 EP 下单卡权重本身已极度摊薄，且采用 FP8 存储，这点额外显存完全可接受）；同时流水线气泡大幅降至 $(\frac{\text{PP}}{2} - 1)(T_F + T_B)$。
3. **超大 EP 推理部署的第一性原理（为什么 DeepSeek Decode 敢开到 EP320？）**：
   - 计算每个专家在 Decode 阶段的**期望有效 Batch Size**：

     $$
     B_{\text{expert}} = \frac{B_{\text{global}} \cdot K}{E}
     $$

   - 对 DeepSeek-V3（$E=256, K=8$），$B_{\text{expert}} = B_{\text{global}} / 32$！如果单机 8 卡只服务 $B_{\text{global}} = 128$ 条并发请求，平均到每个专家只有 **$4$ 个 Token**，专家 GEMM 彻底掉入极端 Memory-bound（读一遍权重只算 4 个 Token，算力浪费 97%！）。
   - 要把每个专家推回 FP8 Compute-bound 拐点（$B_{\text{expert}} \ge 128$），全局并发 $B_{\text{global}}$ 必须高达 **$4096+$**！于是生产部署必须结合 **PD 分离 + 超大 Decode EP（如 EP320 = 40 机 × 8 卡，每卡仅存 1 个专家 + 大量共享 KV 池，Attention 走 DP）**，一口气同时解决「大并发 KV 装得下」与「单专家 GEMM 吃得满」两大难题！

## 3. 工程实战与最小可运行代码

### 代码一：单卡验证 ZigZag vs 朴素 Ring Attention 负载均衡与数值精确对齐

```python
# save as: zigzag_ring_attn_demo.py
import math
import torch
import torch.nn.functional as F


def online_attn_block(Qi, Kj, Vj, q_pos, k_pos, m_i, l_i, O_i, scale):
    """通用 Online Softmax 块更新（支持任意非连续位置索引 q_pos, k_pos 的 Causal 掩码）"""
    S = torch.matmul(Qi, Kj.transpose(-1, -2)) * scale        # [B, H, bq, bk]
    mask = k_pos[None, None, None, :] > q_pos[None, None, :, None]
    if mask.all():
        return m_i, l_i, O_i, 0                               # 整块完全被遮罩，直接跳过 0 计算！
    S = S.masked_fill(mask, -float("inf"))
    # 处理部分行全被遮罩的边界安全
    row_max = S.max(dim=-1, keepdim=True).values
    valid = torch.isfinite(row_max)
    m_new = torch.where(valid, torch.maximum(m_i, row_max), m_i)
    alpha = torch.where(torch.isfinite(m_i), torch.exp(m_i - m_new), torch.zeros_like(m_i))
    P = torch.where(valid, torch.exp(S - m_new), torch.zeros_like(S))
    l_new = alpha * l_i + P.sum(dim=-1, keepdim=True)
    O_new = alpha * O_i + torch.matmul(P, Vj)
    active_pairs = int((~mask).sum().item())                  # 统计真实有效注意力计算对数
    return m_new, l_new, O_new, active_pairs


def simulate_ring_cp(Q, K, V, cp_size=4, zigzag=True):
    B, H, N, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    num_chunks = 2 * cp_size if zigzag else cp_size
    c_len = N // num_chunks
    pos_all = torch.arange(N, device=Q.device)

    # 分配每张卡持有的 token 位置索引
    rank_indices = []
    for r in range(cp_size):
        if zigzag:
            c1, c2 = r, 2 * cp_size - 1 - r                   # ZigZag 首尾对称配对: {0,7}, {1,6}...
            idx = torch.cat([pos_all[c1*c_len:(c1+1)*c_len], pos_all[c2*c_len:(c2+1)*c_len]])
        else:
            idx = pos_all[r*c_len:(r+1)*c_len]                # 朴素顺序切片
        rank_indices.append(idx)

    O_full = torch.empty_like(Q)
    work_per_rank = []
    for r in range(cp_size):
        q_idx = rank_indices[r]
        Qr = Q[:, :, q_idx, :]
        m_i = torch.full((B, H, q_idx.numel(), 1), -float("inf"), device=Q.device)
        l_i = torch.zeros((B, H, q_idx.numel(), 1), device=Q.device)
        O_i = torch.zeros_like(Qr)
        rank_ops = 0

        # Ring 的 cp_size 步：依次接收并处理每个 rank 的 KV 块
        for step in range(cp_size):
            src = (r - step) % cp_size
            k_idx = rank_indices[src]
            # 拆成子块处理以跳过纯上三角无效块
            for s_idx in k_idx.split(c_len):
                m_i, l_i, O_i, ops = online_attn_block(
                    Qr, K[:, :, s_idx, :], V[:, :, s_idx, :], q_idx, s_idx, m_i, l_i, O_i, scale
                )
                rank_ops += ops
        O_full[:, :, q_idx, :] = O_i / l_i
        work_per_rank.append(rank_ops)
    return O_full, work_per_rank


if __name__ == "__main__":
    torch.manual_seed(0)
    Q, K, V = [torch.randn(1, 4, 512, 64) for _ in range(3)]
    ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

    for mode, flag in [("Contiguous (朴素顺序)", False), ("ZigZag (首尾对称)", True)]:
        out, work = simulate_ring_cp(Q, K, V, cp_size=4, zigzag=flag)
        err = (out - ref).abs().max().item()
        skew = max(work) / min(work)
        print(f"[{mode:20s}] max_err={err:.2e} | 各Rank有效计算对={work} | 最大/最小负载比={skew:.2f}x")
```

### 代码二：MoE Top-K 路由 + Auxiliary-Loss-Free 动态偏置均衡验证

```python
# save as: moe_auxfree_balance_demo.py
import torch
import torch.nn.functional as F


def run_moe_balance_sim(num_experts=64, top_k=4, steps=120, tokens_per_step=4096, gamma=0.02):
    torch.manual_seed(7)
    # 故意构造有严重偏好偏斜的 logits（模拟自然训练产生的热点专家坍塌）
    expert_pop_bias = torch.linspace(-1.5, 1.5, num_experts)
    dyn_bias = torch.zeros(num_experts)

    def measure(use_auxfree: bool):
        b = dyn_bias.clone()
        max_ratios = []
        for _ in range(steps):
            scores = torch.sigmoid(torch.randn(tokens_per_step, num_experts) * 0.5 + expert_pop_bias)
            routing_scores = scores + b if use_auxfree else scores
            topk_idx = torch.topk(routing_scores, k=top_k, dim=-1).indices  # [T, K]
            counts = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).float()
            avg_load = (tokens_per_step * top_k) / num_experts
            max_ratios.append((counts.max() / avg_load).item())
            if use_auxfree:
                # DeepSeek-V3 核心一行：过载减偏置、欠载加偏置，完全不产生额外梯度干扰！
                b -= gamma * torch.sign(counts - avg_load)
        return max_ratios[0], max_ratios[-1]

    s0, s1 = measure(use_auxfree=False)
    a0, a1 = measure(use_auxfree=True)
    print(f"无均衡策略   | 热点专家过载倍数 (Max/Avg): 初始={s0:.2f}x -> 末尾={s1:.2f}x (严重木桶坍塌!)")
    print(f"Aux-Free均衡 | 热点专家过载倍数 (Max/Avg): 初始={a0:.2f}x -> 末尾={a1:.2f}x (趋近理想 1.0x!)")


if __name__ == "__main__":
    run_moe_balance_sim()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`bojieli/ai-infra-book`**（MoE 与长上下文系统架构剖析）、**`jax-ml/scaling-book`**（MoE 算术强度与网络拓扑定量推导）、**Hugging Face *The Ultra-Scale Playbook***（5D 并行 CP/EP 通信全景）以及 **DeepSeek Open Source Week** 开源基础设施栈合流，可以得到当代超大模型扩展的统一数学框架：**超长上下文（CP）与稀疏混合专家（MoE EP）的成败，均取决于单卡“局部计算量”与“跨卡数据重排量”的 Roofline 临界博弈。**

#### 统一视角一：MoE 算术强度断崖、优惠券陷阱与 EP `All-to-All` 流量公式

对比传统 Dense 3D 并行（参见 [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/)），MoE 用极低激活 FLOPs 换取超大参数容量的同时，在硬件算术强度与跨机网络上制造了三重硬约束（以 DeepSeek-V3 $E=256, K=8, h=7168$ 为基准）：

1. **单专家算术强度按 $K/E$ 暴跌**：稠密 FFN 中 $B_{\text{global}}$ 个 Token 全部复用同一份权重；而细粒度 MoE 中每个专家平均仅分到 $B_{\text{expert}} = B_{\text{global}} \cdot \frac{K}{E} = \frac{B_{\text{global}}}{32}$ 个 Token，算术强度骤降 **$32\times$**！
2. **优惠券收集者带宽陷阱（*Scaling Book* × 推理实战）**：在 Decode 阶段，若并发 $B_{\text{global}} = 1$，单卡仅读 8 个激活专家权重（~37B）；但只要 $B_{\text{global}} = 64$，每个专家至少命中 1 个 Token 的概率高达 $1 - (1 - 8/256)^{64} \approx \mathbf{87\%}$——**你几乎把全部 671B 权重从 HBM 读了一整遍，每个专家却平均只算 $2$ 个 Token！** 唯有通过 **PD 分离 + 超大 Decode EP（如 EP128–EP320）** 聚拢 $B_{\text{global}} \ge 4096$，才能让 $B_{\text{expert}} \ge 128$ 重新跃过 FP8 算力拐点。
3. **EP `All-to-All` 流量公式与节点受限路由（Node-Limited Routing）**：设单卡本地处理 $T_{\text{local}}$ 个 Token，Dispatch 采用 FP8（$b_{\text{disp}}=1\text{ B}$）、Combine 采用 BF16（$b_{\text{comb}}=2\text{ B}$），则未做拓扑限制时单卡每层 EP 通信量为：

   $$
   V_{\text{EP}} = T_{\text{local}} \cdot K \cdot \frac{P_{\text{ep}}-1}{P_{\text{ep}}} \cdot h \cdot (b_{\text{disp}} + b_{\text{comb}})
   $$

   **DeepSeek-V3 的拓扑协同绝技**：在 EP64（8 机 × 8 卡）训练时强制每个 Token 最多路由到 **$M = 4$ 个节点**（先选 Top-4 节点再选 Top-8 专家）。跨机 IB 只需把每个 Token 往目标节点发送 **1 份**（上限从 $8\times$ 砍半至 $4\times$），到达目标节点后再借高带宽机内 **NVLink（$900\text{ GB/s}$）** 扇出给该节点内的目标专家卡——精准匹配 H800 机内 NVLink 与跨机 IB 约 **$3.2\times$ 的带宽非对称比**！

#### 统一视角二：Context Parallelism（Ring Attention vs Ulysses vs USP）定量博弈

面对 128K–1M 超长序列，Ring Attention 与 DeepSpeed Ulysses 的核心差异不仅在原语，更在于**重叠临界点与头数上限**：

- **Ring Attention 全隐藏条件**：单步局部计算量 $\propto 4 \left(\frac{S}{P_{\text{cp}}}\right)^2 h$，单步 P2P 传 KV 量 $\propto 4 \left(\frac{S}{P_{\text{cp}}}\right) h_{\text{kv}}$（BF16）。通信被 100% 隐藏在 FlashAttention 背后的序列门槛为：

  $$
  \frac{S}{P_{\text{cp}}} \ge \frac{h_{\text{kv}}}{h} \cdot \frac{C_{\text{gpu}}}{W_{\text{link}}}
  $$

  得益于 GQA/MLA 压缩使 $\frac{h_{\text{kv}}}{h} \ll 1$（Llama-3 为 $1/8$），只要每卡分摊数千 Token 即可完全藏住机间低速 P2P 传输，且**不受注意力头数限制**！配合 **ZigZag 首尾配对**（Rank $r$ 持有 $\{r,\, 2P_{\text{cp}}-1-r\}$），瞬间将下三角 Causal 掩码下 $7\times$ 级负载倾斜压至严格 $1.0\times$。
- **DeepSpeed Ulysses 的带宽优势与 GQA 撞墙**：单卡前向 `All-to-All` 总量随 $P_{\text{cp}}$ 增大而**反比缩小**，通信总量在中等 $P_{\text{cp}}$ 下低于 Ring，但无法与 Attention 内核内部重叠，且卡死在 $P_{\text{cp}} \le n_{\text{kv}}$（GQA 仅 8 头）。因此工业界收敛到 **USP（机内 NVLink 跑 Ulysses + 机间 IB 跑 ZigZag Ring）**。

#### 统一视角三：DeepSeek-V3 端到端软硬协同总览表

| 系统层 | 核心创新 | 解决的硬件瓶颈 | 量化收益 / 代价 |
| :--- | :--- | :--- | :--- |
| **注意力层** | **MLA**（低秩潜向量 $c_t^{KV}$）+ **`FlashMLA`** | KV 显存墙与 Decode 算术强度过低 | KV 压至 **$70\text{ KB/tok}$**（同级 GQA 的 ~1/5）；矩阵吸收让 128 Q-Head 共享 1 份潜向量 |
| **路由与均衡** | 256 细粒度路由 + 1 共享专家 + **Aux-Loss-Free** | 热点专家木桶效应与 Aux Loss 梯度冲突 | 动态偏置 $b_i$ 零梯度干扰实现近 $1.0\times$ 负载均衡 |
| **算子精度** | $1\times 128$ / $128\times 128$ FP8 + **`DeepGEMM`** | 激活离群值与 Hopper FP22 累加漂移 | 相对 BF16 Loss 误差 $< 0.25\%$；Grouped GEMM 满血跑在 H800 上 |
| **通信与流水** | **`DualPipe`** + **`DeepEP`**（Normal + IBGDA LL） | EP64 跨机 `All-to-All` 占半壁江山与 PP 气泡 | 跨机通信近乎 100% 隐藏；PP 气泡骤减（代价：$2\times$ 参数显存） |

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `deepseek-ai/DeepEP`：首个开源 MoE EP 专用通信库（双模式内核 × IBGDA × SM 精细隔离）

- **核心模块路径**：
  - `deep_ep/buffer.py`：`Buffer` 类（封装 `dispatch`、`combine`、`low_latency_dispatch`、`low_latency_combine` 及 `EventOverlap` 钩子）
  - `csrc/kernels/intranode.cu` & `internode.cu`（高吞吐 **Normal Kernels**，专攻训练与 Prefill）
  - `csrc/kernels/internode_ll.cu`（超低延迟 **Low-Latency Kernels**，专攻大 EP Decode）
- **三大核心硬核设计**：
  1. **Normal Kernels — 非对称跨域转发（RDMA → NVLink 接力）+ 原生 FP8 Dispatch**：跨节点发送时，Token 按节点合并经由 InfiniBand RDMA 只发 1 次到达目标节点中转 GPU，再瞬间经机内 NVLink 扇出到对应专家 GPU；同时直接把 FP8 张量与 `1×128` Scale 打包传输，跨机网络流量直接腰斩！更关键的是支持**显式配置通信占用的 SM 数量**（如仅划出 20 个 SM 给 DeepEP 跑通信，剩余 112 个 SM 满血跑 Grouped GEMM，避免 NCCL 抢占全部 SM 饿死计算）。
  2. **Low-Latency Kernels — 纯 RDMA IBGDA 消灭 CPU Proxy 抖动**：在推理 Decode 阶段，微秒级延迟极怕 CPU 线程代理转发的上下文切换抖动。`internode_ll.cu` 基于 **NVSHMEM + IBGDA（InfiniBand GPUDirect Async）**，让 **GPU 线程直接写 InfiniBand 网卡 HCA Doorbell 寄存器触发 RDMA 传输**，全程零 CPU 介入！在 EP128–EP256 下将 Dispatch 压至 $\sim 163\text{ }\mu\text{s}$、Combine 压至 $\sim 318\text{ }\mu\text{s}$。
  3. **Hook-Based 零 SM 占用重叠**：Decode 侧接收采用异步 Hook 回调模式——GPU 发起 `low_latency_dispatch(..., return_recv_hook=True)` 后立刻去跑本卡无依赖的计算算子（如 Shared Expert / Attention），后台由 RDMA 网卡直接 DMA 写入目标显存，**接收等待期间消耗 0 个 GPU SM**！

#### 2. `deepseek-ai/FlashMLA`：Hopper SM90 潜空间矩阵吸收解码内核

- **核心模块路径**：`csrc/flash_api.cpp`、`csrc/sm90/flash_fwd_mla_fp16_sm90.cu`（含 Paged KV Block Size $= 64$ 与变长元数据调度 `get_mla_metadata`）。
- **核心数学-硬件合谋（Matrix Absorption 矩阵吸收）**：
  - 标准 MLA 将历史 KV 联合压缩成低秩潜向量 $c_t^{KV} \in \mathbb{R}^{512}$（加 64 维解耦 RoPE 键 $k_t^R$，每 Token 每层仅存 576 维）。若 Decode 时先用上投影矩阵 $W^{UK}, W^{UV}$ 解压回 128 个 Head，既吃爆临时显存又浪费带宽。
  - **矩阵吸收绝技**：利用矩阵乘法结合律，在算注意力前先把 $W^{UK}$ 吸收到当前 Query $q_t^C$ 中（$q_t^{\text{abs}} = q_t^C (W^{UK})^\top \in \mathbb{R}^{128 \times 512}$），把 $W^{UV}$ 推迟吸收到输出投影 $W^O$ 中！于是注意力核函数直接计算 $q_t^{\text{abs}} (c_j^{KV})^\top$ 与 $P \cdot c_j^{KV}$——**整个 Decode 注意力彻底化身为 $n_{\text{kv}}=1$、128 个 Query Head 共享同一份 576 维潜向量的超高算术强度 MQA**！单次读取 1 块 `64×576` Paged 潜向量即可同时喂满 128 行 Query 的 Hopper **WGMMA**，实测在 H800 上同时吃满 **$3000+\text{ GB/s}$ HBM 带宽** 与 **$580+\text{ TFLOPS}$ 算力**！

#### 3. `deepseek-ai/open-infra-index`（`DualPipe`）× `NVIDIA/Megatron-LM`（MoE Dispatcher & ZigZag CP）

- **`deepseek-ai/DualPipe`（`dualpipe/dualpipe.py`、`dualpipe/comm.py`）**：
  - 将流水线首尾两端（Rank $0$ 与 Rank $P-1$）镜像对称注入两股反向流动的 Micro-batch；核心调度方法 `overlapped_forward_backward()` 把单块拆细为 `Attention → Dispatch → MLP → Combine`，同时将反向计算进一步拆分为 **输入梯度 $B$** 与 **权重梯度 $W$**，使前向流的跨机 `All-to-All` 严丝合缝地重叠在反向流的本地 `Attention / MLP / W` 计算区间内，将 PP 气泡压至 $(\frac{P}{2}-1)(T_{F\&B}+T_B-3T_W)$（近乎零气泡！）。
  - **显式工程取舍**：双向对称运行要求每张卡同时常驻 **2 份不同阶段的模型参数**（权重显存翻倍），但得益于 FP8 权重存储与大 EP 极度摊薄了单卡参数量，这一代价完全可控。
- **`NVIDIA/Megatron-LM` 工业底座**：
  - `megatron/core/transformer/moe/token_dispatcher.py`（`MoEAlltoAllTokenDispatcher` 与对接 DeepEP 的 `MoEFlexTokenDispatcher`）负责路由 Permute/Unpermute 与通信排程；`grouped_gemm_util.py` 封装变长专家矩阵乘；而 Context Parallelism 在 `transformer_engine` 中原生实现了 **ZigZag Ring Attention**（首尾配对分块 + `isend/irecv` 异步重叠）。

---

### 4.3 核心论文精要与复现桥梁

#### 论文一：DeepSeek-V3 Technical Report & Open Source Week（DeepSeek-AI, arXiv 2025.01）
*《DeepSeek-V3 Technical Report》* (`arXiv:2412.19437`) × `deepseek-ai/open-infra-index`

- **核心问题**：如何在受限跨机互联（H800 阉割版 NVLink $400\text{ GB/s}$ + IB）与极低预算下，训练出比肩顶级闭源模型的 671B 参数 MoE 并实现超低成本高吞吐线上推理？
- **核心机制与实证结论**：通过算法与基础设施全栈协同——**MLA**（砍 80% KV 显存与传输）+ **细粒度 MoE + Aux-Loss-Free 偏置均衡**（零梯度冲突负载均衡）+ **细粒度 FP8 训练（`DeepGEMM` 两级 FP32 累加）** + **DualPipe 双向零气泡调度** + **`DeepEP` 非对称跨域/IBGDA 通信** + **`FlashMLA` 潜空间矩阵吸收**——仅用 **2.788M H800 GPU 小时**（约 557 万美元）便完成 14.8T Tokens 零回滚稳定预训练！
- **单卡 / 本地复现桥梁**：① 运行本节点第 3 节代码二，在单卡上复现 **Auxiliary-Loss-Free** 动态偏置 $b_i \leftarrow b_i - \gamma \operatorname{sign}(\text{count}_i - \bar{c})$ 将热点专家过载比从数倍平滑压回 $1.0\times$；② 精读 `deepseek-ai/DualPipe` 的 ~400 行 Python 调度源码，写一个纯 Python 甘特图模拟器复现 DualPipe 零气泡双向时间线，并衔接 Lab 2 对 `EP=8 / 32 / 128 / 320` 的显存、KV 池与 $B_{\text{expert}}$ 做定量建模。

#### 论文二：NSA — Native Sparse Attention（Yuan et al., arXiv 2025.02）
*《Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention》* (`arXiv:2502.11089`)

- **核心问题**：即便有了 Context Parallelism 分摊显存，64K–128K+ 稠密注意力的 $O(S^2)$ 算力与 Decode KV 读取依然昂贵；而传统零散稀疏注意力无法命中 GPU Tensor Core。
- **核心机制与长上下文协同**：设计“块压缩 + GQA 组共享连续块选择 + 局部滑窗”三分支硬件对齐原生可训练稀疏注意力（算法与内核细节见 [flash-attention](/notes/04-ai-infra-advanced/flash-attention/) 4.3 节），使 64K 序列 Decode 访存减少 **$11.6\times$**、前向/反向训练提速 **$9\times / 6\times$**，与 CP 形成“**稀疏降本 × 并行扩容**”的黄金互补。
- **单卡 / 本地复现桥梁**：在单卡上用 Triton 复现三分支精简 Forward，在 16K–32K 上下文下实测其显存读取量与时延随序列长度的近线性增长曲线。

#### 论文三：Ring Attention（Liu et al., ICLR 2024）
*《Ring Attention with Blockwise Transformers for Near-Infinite Context》*

- **核心问题**：单卡显存无法容纳 128K–1M 长序列的激活与 KV，直接切序列又会因 Attention 全局依赖引发严重跨卡同步等待。
- **核心机制与 ZigZag 补完**：将 $Q, K, V$ 沿序列维切分到 $P_{\text{cp}}$ 张卡上，每卡固定本地 $Q_r$，在 $P_{\text{cp}}$ 拍环形通信中用异步 `isend/irecv` 轮转 $K_j, V_j$ 块，并借助 Online Softmax 跨块无损累积局部输出，把 P2P 通信彻底藏在本地 FlashAttention 计算背后；后续工业实践引入 **ZigZag 首尾对称切片**消除因果掩码导致的 $7\times$ 计算偏斜。
- **单卡 / 本地复现桥梁**：运行本节点第 3 节代码一与 Lab 1，在单机 4 进程 `gloo` 环境下真实走通 `dist.irecv` + `dist.isend` 环形传递，实测对比 Contiguous 顺序切片（Rank 3 耗时达 Rank 0 的 $4\times \sim 7\times$）与 ZigZag 切片（各 Rank 方差 $< 5\%$，与单卡 SDPA 误差 $< 10^{-5}$），再用 [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) 验证通信与计算的重叠形态。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 开源书 | `bojieli/ai-infra-book` · `jax-ml/scaling-book` · HF *The Ultra-Scale Playbook* | MoE 单专家算术强度 $K/E$ 暴跌、优惠券带宽陷阱、EP `All-to-All` 流量与 CP（Ring vs Ulysses vs USP）临界点推导 | [Scaling Book: MoE](https://jax-ml.github.io/scaling-book/) · [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) · [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) |
| 标杆源码 | `deepseek-ai/DeepEP` | Normal Kernels（RDMA→NVLink 跨域转发 + FP8 + SM 隔离）与 Low-Latency Kernels（纯 RDMA IBGDA + 零 SM 占用 Hook 重叠） | [GitHub: deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) (`csrc/kernels/internode*.cu`) |
| 标杆源码 | `deepseek-ai/FlashMLA` | Hopper SM90 MLA 解码内核、潜空间 $c_t^{KV}$ 矩阵吸收转为 128 Q-Head MQA 吃满 WGMMA 与 3000+ GB/s 带宽 | [GitHub: deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) (`csrc/sm90/`) |
| 标杆源码 | `deepseek-ai/open-infra-index` (`DualPipe`) · `NVIDIA/Megatron-LM` | DualPipe 双向零气泡调度（$2\times$ 权重换隐藏跨机 `All-to-All`）、Megatron `MoEFlexTokenDispatcher` 与 ZigZag Ring CP | [open-infra-index](https://github.com/deepseek-ai/open-infra-index) · [DualPipe](https://github.com/deepseek-ai/DualPipe) · [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) |
| 前沿 / 奠基论文 | **DeepSeek-V3** (arXiv '25.01) · **NSA** (arXiv '25.02) · **Ring Attention** (ICLR '24) | 671B-A37B 全栈协同（MLA/Aux-Free/FP8/DualPipe）、64K+ 硬件对齐稀疏注意力、块级环传 KV + ZigZag 负载均衡 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) · [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) · [arXiv:2310.01889](https://arxiv.org/abs/2310.01889) |
| 跨节点衔接 | 上下游关联专题 | FlashAttention / NSA 算子底座、3D 并行通信原语与多节点集群 Trace 剖析 | [flash-attention](/notes/04-ai-infra-advanced/flash-attention/) · [nccl-3d-parallel](/notes/04-ai-infra-advanced/nccl-3d-parallel/) · [nsys-ncu-cluster](/notes/04-ai-infra-advanced/nsys-ncu-cluster/) |


## 5. 知识掌握清单
- [ ] 能定量说明超长上下文（128K–1M）为何即便有 FlashAttention + Checkpointing 仍必须引入 Context Parallelism
- [ ] 能画出 ZigZag Ring Attention 的首尾配对分块法，并定量解释为何比顺序切片消除 7× 级 Causal 负载不均
- [ ] 能从通信原语、通信量、计算重叠能力与 GQA Head 扩展上限 4 个维度对比 Ring Attention 与 DeepSpeed Ulysses
- [ ] 掌握 MoE 层 `Dispatch All-to-All` → `Grouped GEMM` → `Combine All-to-All` 的完整数据流与通信量估算
- [ ] 理解热点专家对集群吞吐与显存的双重杀伤，以及 DeepSeek-V3 Auxiliary-Loss-Free 偏置均衡的工作原理
- [ ] 掌握 DeepSeek-V3 细粒度 FP8 训练（$1\times 128$ / $128\times 128$ Scaling + 周期性 FP32 累加提升）的底层动机
- [ ] 理解 DualPipe 如何通过双向流水线将跨节点 `All-to-All` 藏在本地计算背后，以及其权重双份显存代偿
- [ ] 能用 $B_{\text{expert}} = B_{\text{global}} \cdot K / E$ 推导 MoE 推理为何需要 PD 分离 + 超大 EP 域来把专家 GEMM 拉回 Compute-bound

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现 ZigZag Ring Attention、DeepSeek-V3 Aux-Free 均衡与 MoE 优惠券带宽模型，再运行 `python scripts/run-labs.py --node moe-cp-scaling`（`--mode bugs` 复现 7× 偏斜与路由坍塌）。

### Lab 1：单机多进程 Causal ZigZag Ring Attention 验证（`./labs/lab1_zigzag_ring_cp.py`）
1. **实验步骤**：将第 3 节的模拟版升级为基于 `torch.distributed`（`gloo` 后端 4 进程，单机 CPU/GPU 均可跑）的真实多进程 Ring Attention：每步通过 `dist.irecv` + `dist.isend` 沿环真实传递 $K_j, V_j$ 块并累加 Online Softmax。对比顺序切分 vs ZigZag 切分在 `seq_len = 2048` 下 4 个进程的真实墙钟耗时、最大/最小负载比，并与单卡全序列 SDPA 对齐数值。
2. **预期量化验证**：ZigZag 模式下 4 个进程的有效计算对数与耗时方差应 **$< 5\%$**（朴素顺序切分下 Rank 3 耗时约为 Rank 0 的 $4\times \sim 7\times$），且全序列输出与参考值最大绝对误差 **$< 10^{-5}$**。
3. **常见踩坑点**：① **忽略全遮罩块导致 `NaN`**：在 Ring 传递中，Rank 0 的前段 `q_idx` 收到 Rank 3 的后段 `k_idx` 时，整个块的所有元素都满足 `k_pos > q_pos`（全被 Mask 为 $-\infty$）；务必按第 3 节代码那样直接 `if mask.all(): continue` 跳过该块，既防 `NaN` 又省一半算力！

### Lab 2：MoE 推理显存/通信/有效 Batch 定量建模笔记（`./labs/lab2_moe_ep_cost_model.py`）
1. **实验步骤**：以 **DeepSeek-V3（671B 总参 / 37B 激活，$E=256, K=8, L=61$，MLA KV $70\text{ KB/tok}$，FP8 权重 $\approx 671\text{ GB}$）** 或 **Qwen3-235B-A22B** 为例，编写定量分析脚本并在 `./notes/moe_ep_analysis.md` 输出完整推导报告：
   - 对比在 `EP=8`（1 机）、`EP=32`（4 机）、`EP=128`（16 机）三种部署规模下，每卡权重占用、剩余可存 KV Cache 并发 Token 总量、最大并发 Batch $B_{\text{global}}$、单专家有效 Batch $B_{\text{expert}}$；
   - 评估在 400G IB 下 `Dispatch + Combine` 两次 `All-to-All` 的通信耗时与单步 TPOT 占比。
2. **预期量化验证**：你会清晰看到：在 `EP=8`（单机 8×80GB H100，总显存 640GB）上连 FP8 权重（671GB）都装不下；到 `EP=32` 时勉强装下权重但 KV 池紧缺导致 $B_{\text{expert}} \approx 10 \sim 20$（严重 Memory-bound）；扩展到 `EP=128~320` 后，KV 池暴涨撑起数千并发，$B_{\text{expert}}$ 跃升至 $100+$，成功逼近 Compute-bound 高吞吐！
3. **常见踩坑点**：估算 MoE 推理吞吐时，切勿用总参数 671B 去算 Decode 读权重时间——若当前 Batch 极小（如 $B=1$），最多只激活 $K=8$ 个专家（仅读 ~37B 权重）；但一旦 $B \ge 64$，根据概率论优惠券收集问题（$1 - (1 - 8/256)^{64} \approx 87\%$），**几乎全部 256 个专家都会至少命中 1 个 Token，每步不得不把完整 671B 权重全读一遍！** 这正是 MoE 中等 Batch 下的隐形带宽陷阱。

## 7. 过关自检题（含折叠参考要点）

1. **在 Causal Attention 下做 4 卡 Ring Attention，如果按顺序切分 `[0..N/4), ..., [3N/4..N)` 会产生多严重的负载不均？ZigZag 切分怎么一行思想就彻底解决？**

<details><summary>参考思路与定量要点</summary>

- Causal Attention 的有效计算区是一个下三角矩阵（面积 $N^2/2$）。按顺序均分给 4 张卡后，各卡面积占比分别为：Rank 0 占 $\frac{1}{16}$、Rank 1 占 $\frac{3}{16}$、Rank 2 占 $\frac{5}{16}$、Rank 3 占 $\frac{7}{16}$——**最忙的 Rank 3 计算量是 Rank 0 的 7 倍**！同步环中前 3 张卡大量空等 Rank 3。
- **ZigZag 切分**：将序列切成 $2P = 8$ 段，让每张卡对称配对一头一尾两段：`Rank 0={0,7}, Rank 1={1,6}, Rank 2={2,5}, Rank 3={3,4}`。第 $k$ 段下三角计算量正比于 $(2k+1)$，头尾相加恒等于定值（$1+15 = 3+13 = 5+11 = 7+9 = 16$），**所有卡的计算量 100% 严格相等**，且不增加任何通信量。

</details>

2. **对比 Ring Attention 与 DeepSpeed Ulysses：两者的通信原语分别是什么？当模型使用 GQA 且 KV Head 数只有 8 时，为什么 Ulysses 扩展到 16 卡会撞墙？生产界怎么破局？**

<details><summary>参考思路与定量要点</summary>

- **通信原语**：Ring Attention 用异步 **P2P Send/Recv** 环传 KV 块，并与局部计算重叠；Ulysses 在 Attention 前后各做 1 次 **`All-to-All`**，将张量在序列切分与 Head 切分之间转置。
- **GQA 8 卡天花板**：Ulysses 要求每个 CP Rank 至少分配到 1 个完整的 KV Head 才能避免跨卡冗余同步。当 GQA 仅有 8 个 KV Head 时，并行度 $P_{\text{cp}} > 8$ 就必须把同一个 KV Head 复制发给多张卡，失去通信优势甚至导致算力/显存冗余。
- **工业破局（USP，Unified Sequence Parallelism）**：构建 2D 混合 CP 网格——**机内 8 卡 NVLink 跑 Ulysses**（低通信量且正好吃满 8 个 KV Head），**机间 IB 跑 ZigZag Ring Attention**（不受 Head 数限制，且长序列计算可完全藏住机间低速 P2P 传输）。

</details>

3. **MoE 训练和推理中，如果 Router 出现热点专家（例如 80% Token 涌向 Expert 3），会造成什么系统级灾难？DeepSeek-V3 的 Auxiliary-Loss-Free 策略有何高明之处？**

<details><summary>参考思路与定量要点</summary>

- **两大灾难**：① **全集群木桶降速**：所有卡必须在 Combine `All-to-All` 前同步等待，承载 Expert 3 的那张卡负载暴涨数倍，其余几十张卡全部空转；② **激活 OOM 与通信拥塞**：热点卡瞬间涌入数倍 Token，既打爆该卡 NIC 接收带宽（Incast 拥塞），又撑爆本地 Grouped GEMM 激活显存。
- **DeepSeek-V3 Aux-Free 巧思**：传统 Aux Loss 会迫使模型为迎合硬件均衡而牺牲语言建模质量（梯度冲突）；Aux-Free 仅在 Top-K 选择门控时加上一个动态调节偏置 $b_i$（过载减 $b_i$、欠载加 $b_i$），**不把 $b_i$ 放进梯度反传与最终输出权重里**，实现了负载均衡与模型质量的双赢。

</details>

4. **DeepSeek-V3 的 DualPipe 为什么能把原本占半壁江山的跨节点 MoE `All-to-All` 通信开销几乎藏光？它付出了什么核心代价？**

<details><summary>参考思路与定量要点</summary>

- **隐藏原理**：在单向 1F1B 中，同一时刻单卡要么在算前向、要么在算反向，很难把大块跨机 `All-to-All` 与独立重计算完美拆开交错；DualPipe 从流水线两端**双向同时注入 Micro-batch**，将前向和反向切细为 `Attention / Dispatch / MLP / Combine`，让**前向流的跨机 `All-to-All` 与反向流的本地 Attention/MLP 算子并发执行**（反之亦然），并借助 DeepEP 仅划出约 20 个 SM 专司异步通信，其余 112 个 SM 满血计算，实现近零通信暴露。
- **核心代价**：① **权重双份保存（2× 参数显存）**，因为双向流水线让每张卡同时处于两个对称阶段；② 对通信库定制（DeepEP SM 隔离）、双向调度编排复杂度要求极高，且需足够大 Micro-batch 数以保持双流稳态满载。

</details>
