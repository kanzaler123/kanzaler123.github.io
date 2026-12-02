---
id: flash-attention
title: FlashAttention 实现
titleEn: FlashAttention Tiling
stage: 核心算法层
stageEn: Core Systems
stageOrder: 2
order: 1
prereqs: [cuda-gemm-opt]
crossPrereqs: [triton-kernels, kv-cache-phases]
status: todo
deliverable: 推导 Online Softmax 并用 Triton 实现简化版 FlashAttention Forward，实测长序列显存与速度优势
---

# FlashAttention 实现

> **为什么要学**：FlashAttention 是整个大模型时代最具里程碑意义的 **IO-Aware 算法-硬件协同设计**——它一分 FLOPs 没省（反向传播甚至故意多算了一遍 $QK^\top$），却靠彻底消灭 $O(N^2)$ 级别中间矩阵的 HBM 读写，换来了 $2\times \sim 4\times$ 的实测加速与 $O(N)$ 线性显存占用。它是 AI Infra 面试必考、且必须亲手从公式推到 Triton 代码的皇冠明珠。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：FlashAttention 数学上一丝一毫都没近似，它只是靠 **Online Softmax** 边读小块边动态修正加权平均，彻底省掉了把巨大 $N \times N$ 注意力分数表写回慢速显存再读回来的愚蠢搬运。
- **生活类比**：你想算全校 10,000 名同学的加权平均分，但权重涉及“每个人分数减去全校最高分后的指数”（Softmax）。**朴素做法**是先抄一张 10,000×10,000 的巨型大表格贴满操场（爆显存 + 来回跑死人）；**FlashAttention（Online Softmax）** 则是每次只叫 **1 个班（32 人小块）** 进办公室，手里只拿 3 张小纸条记“目前见过最高分 $m$、目前权重总和 $l$、目前加权总分 $O$”——如果下个班来了个更高的学霸打破了 $m$，只需把旧总和乘以一个缩小系数 $e^{m_{\text{old}} - m_{\text{new}}}$ 立刻修正，全程办公室桌子只占巴掌大，算完结果和抄全校大表**一模一样**！
- **16 行零依赖可跑玩具**（10 行纯 Python 亲手跑通两块 Online Softmax 与全量 Softmax 零误差等价）：

```python
import math

xs = [1.2, 3.5, -0.4, 2.1, 4.8, 0.7]  # 6 个分数，切成两块 [0:3] 和 [3:6]

# 1. 标准全局 Softmax 分母与最大值
m_ref = max(xs)
l_ref = sum(math.exp(x - m_ref) for x in xs)

# 2. Online Softmax：分块扫描，绝不把整条 xs 同时放进内存
m, l = float("-inf"), 0.0
for block in (xs[:3], xs[3:]):
    m_new = max(m, max(block))
    alpha = math.exp(m - m_new) if m != float("-inf") else 0.0
    l = l * alpha + sum(math.exp(x - m_new) for x in block)
    m = m_new

print(f"标准全局: m={m_ref:.4f}, l={l_ref:.6f} | 分块在线: m={m:.4f}, l={l:.6f} | 误差={abs(l-l_ref):.2e}")
```

- **进入本节前记住这 3 个词**：
  1. **$O(N^2)$ HBM 瓶颈**：标准 Attention 把庞大的 $S = QK^\top$ 和 $P$ 矩阵写回慢速显存，拖垮速度又爆显存；
  2. **Online Softmax**：只维护运行最大值 $m$ 和分母 $l$，遇到新块更大值时用 $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ 无损重缩放；
  3. **反向重算（Recomputation）**：前向只存轻量标量 `LSE` 而不存 $N\times N$ 矩阵，反向在片上 SRAM 瞬时重算。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

标准 Scaled Dot-Product Attention 的计算流为：

$$
S = \frac{Q K^\top}{\sqrt{d}} \in \mathbb{R}^{N \times N}, \qquad P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}
$$

在朴素 PyTorch 实现中，这 3 步被拆成 3 个独立 Kernel，每次都必须把庞大的 $N \times N$ 矩阵写回 HBM、再由下一个 Kernel 读出：
- **显存爆炸**：设 $B=4, H=32, N=8192$（BF16 = 2B），仅单个注意力层实例化 $S$ 和 $P$ 两个矩阵就需要 $2 \times 4 \times 32 \times 8192^2 \times 2\text{ B} = \mathbf{34.4\text{ GB}}$，单层即可打爆 RTX 4090！
- **带宽卡死**：H100 的 HBM3 带宽仅 $3.35\text{ TB/s}$，而每个 SM 内部的片上 SRAM（Shared Memory）聚合带宽高达 **$19 \sim 33\text{ TB/s}$**（相差近一个数量级，但容量仅 $\sim 228\text{ KB/SM}$）。标准 Attention 产生了 $\Theta(Nd + N^2)$ 字节的 HBM 流量，绝大部分时间卡在读写 $S, P$ 上，Tensor Core 大量空转。

FlashAttention 通过 **Tiling（分块）+ Online Softmax + 反向重计算**，让 $S_{i,j}$ 和 $P_{i,j}$ 全程只存活在片上 SRAM/寄存器中、**永不落地到 HBM**，将 HBM 访存降至 $\Theta(N^2 d^2 M^{-1})$（$M$ 为 SRAM 容量），额外显存从 $O(N^2)$ 骤降至 **$O(N)$**！

```mermaid
flowchart TD
    subgraph STD["标准 Attention (3 次 HBM 往返, O(N^2) 显存)"]
        Q1["HBM: Q, K"] -->|"读 Q, K -> 写 S (N*N)"| S1["HBM: S (N*N)"]
        S1 -->|"读 S -> 写 P (N*N)"| P1["HBM: P (N*N)"]
        P1 -->|"读 P, V -> 写 O"| O1["HBM: O (N*d)"]
    end

    subgraph FA2["FlashAttention-2 (外 Q 内 KV, 仅写 1 次 O, O(N) 显存)"]
        Q2["外循环加载块 Q_i 到 SRAM"] --> LOOP["内循环流式加载块 K_j, V_j 到 SRAM"]
        LOOP --> COMP["SRAM 内完成: S_ij = Q_i K_j^T -> Online Softmax 修正 -> 累加 O_i"]
        COMP -->|"下一块 j+1"| LOOP
        COMP -->|"全部 KV 扫完后归一化"| OUT["单次写回 HBM: O_i 与 LogSumExp L_i"]
    end
```

## 2. 核心原理深挖

### 2.1 从 3-Pass Safe Softmax 到 1-Pass Online Softmax 严格推导

直接计算 $e^{x_k}$ 极易 FP16/FP32 上溢，工业界必须采用 **Safe Softmax**（减去行最大值 $m = \max_k x_k$）。标准 Safe Softmax 需扫描整行 3 趟（求 $m$ → 求分母 $l = \sum e^{x_k - m}$ → 算概率乘 $V$），这在块状流式读取 $K_j, V_j$ 时行不通——因为处理第 $j$ 块时你根本不知道后面块里有没有更大的值！

**核心思想（Milakov & Gimelshein 2018 + FlashAttention-2 未归一化累加技巧）**：
将 $K, V$ 沿序列维切为 $T_c = \lceil N / B_c \rceil$ 块，维护当前 $Q_i$ 块（大小 $B_r \times d$）对应的三个运行统计量：
- 运行行最大值 $m_i^{(j)} \in \mathbb{R}^{B_r}$（初始化为 $-\infty$）；
- 运行指数和分母 $l_i^{(j)} \in \mathbb{R}^{B_r}$（初始化为 $0$）；
- **未除以分母**的运行输出分子 $\tilde{O}_i^{(j)} \in \mathbb{R}^{B_r \times d}$（初始化为 $0$）。

当第 $j$ 块 $K_j, V_j \in \mathbb{R}^{B_c \times d}$ 到达片上 SRAM 时，计算局部打分矩阵 $S_{i,j} = \frac{Q_i K_j^\top}{\sqrt{d}} \in \mathbb{R}^{B_r \times B_c}$，并按如下 4 条递推式更新：

$$
m_i^{(j)} = \max\left(m_i^{(j-1)},\; \operatorname{rowmax}(S_{i,j})\right)
$$

$$
\tilde{P}_{i,j} = \exp\left(S_{i,j} - m_i^{(j)}\right)
$$

$$
l_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \cdot l_i^{(j-1)} + \operatorname{rowsum}(\tilde{P}_{i,j})
$$

$$
\tilde{O}_i^{(j)} = \operatorname{diag}\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \tilde{O}_i^{(j-1)} + \tilde{P}_{i,j} V_j
$$

**严格数学归纳证明无损等价性**：
假设扫描完前 $j-1$ 块后满足归纳假设：

$$
l_i^{(j-1)} = \sum_{t=1}^{j-1} \operatorname{rowsum}\!\left(e^{S_{i,t} - m_i^{(j-1)}}\right), \qquad \tilde{O}_i^{(j-1)} = \sum_{t=1}^{j-1} e^{S_{i,t} - m_i^{(j-1)}} V_t
$$

乘以修正因子 $\alpha = e^{m_i^{(j-1)} - m_i^{(j)}} \le 1$（恒保证指数 $\le 0$，绝不溢出！）后，历史基准自动无缝对齐到新最大值 $m_i^{(j)}$：

$$
e^{m_i^{(j-1)} - m_i^{(j)}} \cdot e^{S_{i,t} - m_i^{(j-1)}} = e^{S_{i,t} - m_i^{(j)}}
$$

因此遍历完全部 $T_c$ 个块后，仅在循环结束的 Epilogue **做唯一一次除法**，即得到与全矩阵精确相等的输出，同时顺手保存用于反向重计算的标量统计量 **LogSumExp** $L_i$：

$$
O_i = \operatorname{diag}\!\left(l_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}, \qquad L_i = m_i^{(T_c)} + \log\!\left(l_i^{(T_c)}\right)
$$

### 2.2 FlashAttention-1 → FlashAttention-2 的四大工程飞跃

尽管 FA-1 已在 HBM IO 上做到了渐近最优，但在 A100 上实测仅达到理论算力的 ~25%–40%；**FlashAttention-2（Dao, ICLR 2024）** 通过四大硬件微架构改造将其推至 **50%–73% 峰值算力**：

1. **交换内外循环（Outer $Q_i$ / Inner $K_j, V_j$）**：
   - FA-1 外循环遍历 $K, V$、内循环遍历 $Q$，导致每次切块都要把局部 $O_i$ 写回 HBM 再在下个 $K_j$ 迭代读出（$O(T_c)$ 次 $O_i$ HBM 读写！）；
   - FA-2 改为**外循环 $Q_i$、内循环 $K_j, V_j$**：每个 Thread Block 独占一个 $Q_i$ 块，累加器 $\tilde{O}_i$ 全程常驻高速寄存器，全序列扫完后**只写 1 次 HBM**！
2. **削减非矩阵乘（Non-Matmul）FLOPs**：
   - GPU Tensor Core（BF16 GEMM）算力是普通 FP32 向量单元的 $16\times$。FA-1 每轮内循环都维护归一化后的 $O_i$（反复乘除 $l_i^{(j-1)} / l_i^{(j)}$），FA-2 改为维护未归一化的 $\tilde{O}_i$（即 2.1 节公式），大幅减少非矩阵乘指令；且底层将 $e^x$ 换底为硬件单指令更快的 $2^{x \cdot \log_2 e}$（`exp2`）。
3. **增加序列维并行度（Sequence-Length Parallelism）**：
   - FA-1 仅在 `(Batch, Heads)` 维开 Thread Block，长序列小 Batch（如 $B=1, H=16, N=16384$）时只启动 16 个 Block，A100 上 108 个 SM 超过 85% 在睡觉；
   - FA-2 改为在 `(cdiv(N, B_r), B * H)` 二维 Grid 启动 Block，序列越长并行度越高，轻松打满全部 SM，且配合 Causal Mask 直接跳过上三角无效块（省去近一半计算）。
4. **Warp 切分策略（Split-Q 替代 Split-K）与反向重计算**：
   - 在 Block 内部，FA-1 把 $K, V$ 分给 4 个 Warp（Split-K），每个 Warp 算出局部 $O$ 后必须经由 Shared Memory 做跨 Warp 同步累加；FA-2 改为把 $Q_i$ 沿行切给 4 个 Warp（Split-Q），所有 Warp 共享读取同一份 $K_j, V_j$，各自独立写出互不重叠的 $O_i$ 行，**彻底消灭跨 Warp 同步与 SMEM 归约**！
   - 反向传播不存 $O(N^2)$ 的 $P$，仅凭保存的 $L_i$ 在片上即时重算 $P_{i,j} = \exp(Q_i K_j^\top / \sqrt{d} - L_i)$：虽多花约 25%–33% FLOPs，但消除了天价 $O(N^2)$ HBM 读写，端到端反向反而快 $2\times \sim 3\times$。

### 2.3 前沿视野：FlashAttention-3（Hopper）与 FlashDecoding（Split-K 推理）

- **FlashAttention-3（Hopper H100，达到 75%–85% 算力 / 740+ TFLOPS BF16 & 1.2 PFLOPS FP8）**：
  - **Warp Specialization + TMA 异步流水**：将 Warp 分为 Producer（用 Hopper 硬件 TMA 引擎异步搬运 $K, V$）与 Consumer（发射异步 `WGMMA` 矩阵指令）；
  - **Ping-Pong 调度**：将两批 Warp 错峰交错，当一组 Warp 跑高吞吐 WGMMA 时，另一组跑低吞吐的 Softmax SFU 指数运算，完美掩盖 Softmax 瓶颈；
  - **FP8 块级量化 + Incoherent Processing（Hadamard 旋转）**：打散离群值，在 FP8 下误差比朴素量化低 $2.6\times$。
- **FlashDecoding（解决 Decode 阶段 SM 饿死问题）**：
  - 推理 Decode 时每个请求只有 1 个新 Query Token（$N_q = 1$），哪怕按 FA-2 的 Grid `(1, B * H)` 发射，当 $B=1, H=32$、上下文 $N_{kv} = 32768$ 时，全卡仅启动 32 个 Block，H100 的 132 个 SM 有 **76% 处于彻底闲置**！
  - **Split-K 并行解法**：将长长的 KV 序列 $N_{kv}$ 沿序列维切成 $S_k$ 段（例如每段 512 Token，启动 $32 \times 64 = 2048$ 个 Block 打满全卡 SM），每个 Block 独立算出局部输出 $O_s$ 与局部 LogSumExp $L_s$；随后由一个极轻量的 Reduction Kernel 做精确合并：

$$
L = \log\!\left(\sum_{s=1}^{S_k} e^{L_s}\right), \qquad O = \sum_{s=1}^{S_k} e^{L_s - L}\, O_s
$$

## 3. 工程实战与最小可运行代码

### 代码一：30 行纯 PyTorch 分块 Online Softmax 验证器（把公式刻进肌肉记忆）

```python
# save as: online_softmax_verify.py
import math
import torch
import torch.nn.functional as F


def blockwise_flash_attention_ref(Q, K, V, Br=64, Bc=64, causal=True):
    """纯 PyTorch 教学版 FA-2（外 Q 内 KV），数值与官方 SDPA 精确对齐"""
    B, H, N, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    O = torch.zeros_like(Q, dtype=torch.float32)
    L = torch.zeros((B, H, N), device=Q.device, dtype=torch.float32)

    for i0 in range(0, N, Br):
        i1 = min(i0 + Br, N)
        Qi = Q[:, :, i0:i1, :].float()                           # [B, H, br, D]
        m_i = torch.full((B, H, i1 - i0, 1), -float("inf"), device=Q.device)
        l_i = torch.zeros((B, H, i1 - i0, 1), device=Q.device)
        O_i = torch.zeros((B, H, i1 - i0, D), device=Q.device)

        j_end = i1 if causal else N                              # Causal 跳过全遮罩上三角
        for j0 in range(0, j_end, Bc):
            j1 = min(j0 + Bc, N)
            Kj = K[:, :, j0:j1, :].float()
            Vj = V[:, :, j0:j1, :].float()
            S_ij = torch.matmul(Qi, Kj.transpose(-1, -2)) * scale
            if causal and j1 > i0:
                q_idx = torch.arange(i0, i1, device=Q.device)[:, None]
                k_idx = torch.arange(j0, j1, device=Q.device)[None, :]
                S_ij = S_ij.masked_fill(k_idx > q_idx, -float("inf"))

            m_new = torch.maximum(m_i, S_ij.max(dim=-1, keepdim=True).values)
            alpha = torch.exp(m_i - m_new)                       # 修正系数 <= 1
            P_tilde = torch.exp(S_ij - m_new)
            l_i = alpha * l_i + P_tilde.sum(dim=-1, keepdim=True)
            O_i = alpha * O_i + torch.matmul(P_tilde, Vj)
            m_i = m_new

        O[:, :, i0:i1, :] = O_i / l_i                            # 仅最后归一化 1 次
        L[:, :, i0:i1] = (m_i + torch.log(l_i)).squeeze(-1)
    return O.to(Q.dtype), L


if __name__ == "__main__":
    torch.manual_seed(0)
    Q, K, V = [torch.randn(2, 4, 256, 64, dtype=torch.float32) for _ in range(3)]
    out_fa, _ = blockwise_flash_attention_ref(Q, K, V, Br=32, Bc=64, causal=True)
    out_ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    print("Online Softmax vs SDPA max abs diff:", (out_fa - out_ref).abs().max().item())
```

### 代码二：单卡可运行 Triton FlashAttention-2 Forward（支持 Causal Mask + 通用多维 Stride）

```python
# save as: triton_flash_attn2.py
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flash_attn2_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    sqz, sqh, sqm, sqd, skz, skh, skn, skd, svz, svh, svn, svd, soz, soh, som, sod,
    H, N_CTX, sm_scale, IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    off_z, off_h = pid_bh // H, pid_bh % H
    q_base = Q_ptr + off_z * sqz + off_h * sqh
    k_base = K_ptr + off_z * skz + off_h * skh
    v_base = V_ptr + off_z * svz + off_h * svh
    o_base = O_ptr + off_z * soz + off_h * soh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d, offs_n = tl.arange(0, HEAD_DIM), tl.arange(0, BLOCK_N)
    # 1. 外循环一次性加载 Q_i 到片上 SRAM / 寄存器
    q = tl.load(q_base + offs_m[:, None] * sqm + offs_d[None, :] * sqd,
                mask=offs_m[:, None] < N_CTX, other=0.0)

    qk_scale = sm_scale * 1.4426950408889634  # 乘以 log2(e) 走更快的硬件 exp2
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX) if IS_CAUSAL else N_CTX
    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(k_base + cols[:, None] * skn + offs_d[None, :] * skd, mask=cols[:, None] < N_CTX, other=0.0)
        v = tl.load(v_base + cols[:, None] * svn + offs_d[None, :] * svd, mask=cols[:, None] < N_CTX, other=0.0)
        # 2. 片上完成 S_ij = Q_i @ K_j^T 与掩码
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        qk = tl.where((offs_m[:, None] >= cols[None, :]) if IS_CAUSAL else (cols[None, :] < N_CTX), qk, -1.0e9)
        # 3. Online Softmax 核心递推（全 FP32 累加）
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    # 4. Epilogue 唯一一次归一化 + 单次写回 HBM
    tl.store(o_base + offs_m[:, None] * som + offs_d[None, :] * sod,
             (acc / l_i[:, None]).to(Q_ptr.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def triton_flash_attn(Q, K, V, causal=True):
    B, H, N, D = Q.shape
    O = torch.empty_like(Q)
    grid = (triton.cdiv(N, 64), B * H)
    _flash_attn2_fwd_kernel[grid](
        Q, K, V, O, *Q.stride(), *K.stride(), *V.stride(), *O.stride(),
        H, N, 1.0 / math.sqrt(D), IS_CAUSAL=causal, BLOCK_M=64, BLOCK_N=64, HEAD_DIM=D,
        num_warps=4, num_stages=2,
    )
    return O


if __name__ == "__main__":
    Q, K, V = [torch.randn(2, 16, 2048, 64, device="cuda", dtype=torch.float16) for _ in range(3)]
    out_triton = triton_flash_attn(Q, K, V, causal=True)
    out_ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    print(f"Max abs diff vs PyTorch SDPA: {(out_triton - out_ref).abs().max().item():.5f}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **`Dao-AILab/flash-attention`**（FA-1 → FA-2 → FA-3 完整演进）、**`Stanford CS336` Assignment 2**（Triton 前反向重计算推导）、**`vukrosic/gpu-kernels-from-scratch` × `GPU MODE`**（Online Softmax 与 Triton 调试实战）、**`flashinfer-ai/flashinfer`**（面向 Paged/Ragged/Cascade 推理的内存布局统一）以及 **DeepSeek NSA**（硬件对齐原生稀疏注意力）融为一条技术主线，可以清晰看到注意力算子演进的三重统一规律：**① 压缩 HBM IO 至理论下界 $\Theta(N^2 d^2 M^{-1})$；② 贴合硬件异步流水（TMA/WGMMA/SFU 错峰）与 GQA 分组几何；③ 从“规整训练稠密张量”向“推理分页稀疏树形张量”泛化。**

#### 统一视角一：FA-1 → FA-2 → FA-3 → FlashInfer → NSA 全景演进矩阵

| 代际 / 体系 | 核心硬件靶点 | 循环与并行拓扑 | 关键微架构突破 | 实测算力 / 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **FA-1** (NeurIPS '22) | Ampere A100 | 外 $K_j,V_j$、内 $Q_i$；Grid $(B,H)$；Block 内 Split-K | 首创 IO-Aware 分块 + Online Softmax + 反向重计算，HBM IO 降至 $\Theta(N^2 d^2 M^{-1})$ | ~25–40% A100 峰值；内循环反复读写 $O_i$ 且长序列 SM 吃不满 |
| **FA-2** (ICLR '24) | Ampere / Ada | **外 $Q_i$、内 $K_j,V_j$**；Grid $(\lceil N/B_r\rceil, BH)$；Block 内 **Split-Q** | 消灭 $O_i$ 重复 HBM 写；未归一化 $\tilde{O}_i$ + `exp2` 砍非 Matmul FLOPs；Causal 上三角零计算跳过 | **50–73% A100 峰值**；仍受限于同步流水与低吞吐 SFU Softmax 阻塞 |
| **FA-3** (NeurIPS '24 Spotlight) | Hopper H100 (SM90) | **Warp Specialization**（Producer TMA + 2× Consumer WGMMA） | **Ping-Pong 调度**让一组 WG 跑 WGMMA、另一组跑 Softmax SFU；**块级 FP8 + Hadamard 不相干变换**降量化误差 $2.6\times$ | **75–85% H100 BF16 (740+ TFLOPS)**、**1.2 PFLOPS FP8** |
| **FlashInfer** (MLSys '25) | Ampere / Ada / Hopper | **Plan-Run 分离** + 统一 **Block-Sparse (BSR)** 抽象 | 统一承载 Paged KV + 变长 Ragged Batch + GQA Head 打包进 Tensor Core + **Cascade Attention** 共享前缀零重读 | 现代推理引擎（SGLang / vLLM）默认注意力底座 |
| **NSA** (arXiv '25.02) | Hopper / Ampere (64K+) | **GQA 组共享选块** + 三分支硬对齐稀疏内核 | 打破“稀疏注意力因访存不连续而在 GPU 上反慢”魔咒：块压缩 + 块选择 + 滑窗全对齐 Tensor Core Tile | 64K 序列 Decode 提速最高 **$11.6\times$**，训练反向提速 **$6\times$** |

#### 统一视角二：`Stanford CS336` Assignment 2 —— FlashAttention-2 反向重计算严格闭环

很多学习者只写了 Forward，面试一问 Backward 就卡壳。CS336 Assignment 2 完整打通了仅保存 $O(N)$ 标量 **LogSumExp** $L_i = m_i + \log l_i$ 即可在片上无损重算全部梯度 $(dQ, dK, dV)$ 的 5 步核心公式（推导要点：先用极轻量内核预算出标量行点积 $D_i = \operatorname{rowsum}(dO_i \odot O_i) \in \mathbb{R}^N$，把 Softmax 雅可比矩阵优雅解耦！）：

1. **片上瞬时重建注意力矩阵**（免存 $O(N^2)$ 的 $S, P$）：

   $$
   S_{i,j} = \frac{Q_i K_j^\top}{\sqrt{d}}, \qquad P_{i,j} = \exp\!\left(S_{i,j} - L_i\right)
   $$

2. **累加 $dV_j$ 与中间梯度 $dP_{i,j}$**：

   $$
   dV_j \mathrel{+}= P_{i,j}^\top dO_i, \qquad dP_{i,j} = dO_i V_j^\top
   $$

3. **利用 $D_i$ 一行求 Softmax 反向梯度 $dS_{i,j}$**（因为 $\frac{\partial \mathcal{L}}{\partial S_{i,j}} = P_{i,j}(dP_{i,j} - \sum_k P_{i,k} dP_{i,k})$，而 $\sum_k P_{i,k} dP_{i,k} = \operatorname{rowsum}(dO_i \odot (\sum_k P_{i,k} V_k)) = \operatorname{rowsum}(dO_i \odot O_i) = D_i$！）：

   $$
   dS_{i,j} = P_{i,j} \odot (dP_{i,j} - D_i)
   $$

4. **回推 $dQ_i$ 与 $dK_j$**：

   $$
   dQ_i \mathrel{+}= \frac{dS_{i,j} K_j}{\sqrt{d}}, \qquad dK_j \mathrel{+}= \frac{dS_{i,j}^\top Q_i}{\sqrt{d}}
   $$

5. **关键工程反直觉（循环方向再反转！）**：Forward 是 **外 $Q_i$ 内 $K_j,V_j$**；但 **FA-2 Backward 反而改回“外 $K_j,V_j$、内 $Q_i$”**！因为 Backward 要同时写出 3 个梯度张量，外循环固定 $K_j,V_j$ 可让 $dK_j, dV_j$ 两个重型累加器全程驻留寄存器且零冲突写回 1 次 HBM，仅对 $dQ_i$ 做原子加 `atomicAdd`（或单开一趟外 $Q$ 核函数彻底规避原子锁竞争）。

#### 统一视角三：`vukrosic/gpu-kernels-from-scratch` × `GPU MODE` 的 Triton 排障铁律

对照 [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/) 与 [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/)，写生产级 Triton FlashAttention 必过 4 道暗礁：
1. **全遮罩行 `NaN` 陷阱**：若某行全部被 Mask 为 $-\infty$，会出现 `(-inf) - (-inf) = NaN`；必须截断 Causal 上界 `hi = min((pid_m+1)*BM, N)` 或将 Mask 置为有限极小值 `-1e9`。
2. **拆循环去分支（+15–25% 提速）**：Causal Attention 中，对角线左侧所有块（`start_n + BLOCK_N <= pid_m * BLOCK_M`）**100% 无需做 `tl.where` 逐元素比较**！把内循环拆成“左侧全有效无分支快路径 + 对角块带 Mask 路径”可显著减少向量指令。
3. **精度与 Tensor Core 路由**：`m_i, l_i, acc` 与 `exp2` 必须全留 FP32 维持动态范围，但第二次矩阵乘前必须执行 `p.to(v.dtype)` 切回 FP16/BF16，才能命中 Tensor Core 而非退回慢 $5\times$ 的软件 FP32 乘法。
4. **`num_stages` 与 SMEM 平衡**：增加 `num_stages`（软件流水深度）能把下一块 $K,V$ 的异步加载藏在当前计算后，但过大直接撑爆 SMEM 容量把 Occupancy 压到 1 反而变慢，必须用 `@triton.autotune` 扫描 `(BLOCK_M, BLOCK_N, num_warps, num_stages)`。

---

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `Dao-AILab/flash-attention`：从 Ampere CuTe 到 Hopper SM90 异步流水线

- **核心模块路径**：
  - FA-2（SM80/SM89）：`csrc/flash_attn/src/flash_fwd_kernel.h`、`csrc/flash_attn/src/softmax.h`、`csrc/flash_attn/src/block_info.h`
  - FA-3（Hopper SM90）：`hopper/flash_fwd_kernel_sm90.h`、`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`、`hopper/epilogue_fwd_sm90_tma_ws.hpp`、`hopper/named_barrier.hpp`
- **关键机制与硬件级取舍**：
  1. **FA-2 的 CuTe 零冲突访存（`flash_fwd_kernel.h`）**：借助 CuTe `TiledCopy`（`cp.async` 128-bit 异步拷贝）与 `Swizzle` SMEM 布局，确保 `ldmatrix` 读取 $Q, K, V$ 块时 **0-way Bank Conflict**；并在 `compute_attn_1rowblock` 中先倒序处理最右边界的 Causal Masked Block，再进入全无分支的主循环，减少寄存器分支压力。
  2. **FA-3 的双层异步重叠（`mainloop_fwd_sm90_tma_gmma_ws.hpp`）**：
     - **块间 Producer-Consumer（Warp Specialization）**：将 3 个 WarpGroup 拆为 **1 个轻量 Producer WG**（调低寄存器上限 `setmaxnreg.dec` 腾出寄存器给 Consumer！仅专职驱动 TMA 硬件引擎向环形 SMEM 队列 `PipelineTmaAsync` 灌入 $K_j, V_j$）与 **2 个高寄存器 Consumer WG**（`setmaxnreg.inc` 独占大量累加寄存器跑 `WGMMA`）；
     - **跨 WG Ping-Pong 调度（`NamedBarrier`）**：两个 Consumer WG 处理不同 $Q_i$ 块，利用硬件命名屏障严格错峰——当 WG1 霸占 Tensor Core 跑高吞吐 `WGMMA` 时，WG2 正好在低吞吐的 **SFU（Special Function Unit，算力仅为 Tensor Core 的约 $1/16$）** 上算 `MUFU.EX2`（Softmax 指数），两拍交替把原本暴露在外的 Softmax 瓶颈藏得严严实实；
     - **WG 内 GEMM-Softmax 流水**：单个 Consumer WG 内部进一步把第 $j+1$ 块的 $S^{(j+1)} = Q_i K_{j+1}^\top$ 异步 `WGMMA` 与第 $j$ 块的 Softmax 及 $P^{(j)} V_j$ 交错发射，打破串行依赖链！

#### 2. `flashinfer-ai/flashinfer`：将 FlashAttention 全面推广至推理 Serving 复杂布局

- **核心模块路径**：
  - `include/flashinfer/attention/prefill.cuh`、`decode.cuh`、`cascade.cuh`、`variants.cuh`（JIT 模板注入点：可零额外内核开销熔合 AliBi、RoPE、Logit Soft-Capping 等自定义注意力变体）
  - `flashinfer/prefill.py` & `flashinfer/decode.py`：`BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper` 的 `.plan()` 与 `.run()` 分离接口
- **核心架构取舍（为什么 vLLM / SGLang 纷纷底层切换至 FlashInfer）**：
  1. **统一 Block-Sparse（BSR）存储抽象**：推理期同时面临 **Paged KV 非连续页表**（参见 [paged-attention](/notes/03-ai-infra-basics/paged-attention/)）、**Ragged 变长混合 Batch（Chunked Prefill + Decode 同批）** 与 **Prefix Tree 共享前缀**。FlashInfer 将它们全部统一映射为块稀疏矩阵（BSR）索引，只用一套核心内核骨架即可通吃所有推理形态。
  2. **Plan-Run 分离与负载均衡 Split-K**：每个推理 Step 在 CPU 端仅执行 1 次极轻量的 `.plan()`，把批次里长短悬殊的请求统一按 KV 块切分为工作量完全均等的 CTA Tile 任务清单（解决长请求拖尾与 Decode SM 饿死），GPU 侧 `.run()` 只需按清单跑零分支持久内核，且跨所有 $L$ 层复用同一份 `plan()` 结果！
  3. **GQA Head 打包进 Tensor Core + Cascade Attention**：在 GQA（如 8 个 Query Head 共享 1 个 KV Head）Decode 阶段，FlashInfer 把同一组的 8 个 $Q$ Head 与 Batch 拼成一个微矩阵喂进 Tensor Core（把原本走低效 CUDA Core 的 GEMV 变成高吞吐 MMA，并复用 1 次 KV 读取！）；遇到多请求共享长系统提示词时，**Cascade Attention** 按共享前缀层级独立算 1 次共享层 KV 注意力，再用与 FlashDecoding 相同的 LogSumExp 合并公式与各请求私有后缀注意力无损拼接，把共享前缀的 HBM 读取量直接砍掉 $B\times$！

---

### 4.3 核心论文精要与复现桥梁

#### 论文一：FlashAttention-1 & 2（Dao et al., NeurIPS 2022 / ICLR 2024）
*《FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness》* & *《FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning》*

- **核心问题与 IO 复杂度定理**：标准 Attention 因反复把 $N\times N$ 矩阵 $S, P$ 落盘 HBM 产生 $\Theta(Nd + N^2)$ 访存与 $O(N^2)$ 激活显存。论文严格证明：对片上 SRAM 容量为 $M$ 的硬件，任何精确 Attention 算法的 HBM IO 下界与 FA-1/2 上界均为：

  $$
  \text{HBM IO} = \Theta\!\left(\frac{N^2 d^2}{M}\right)
  $$

  当 $d=64, M=100\text{ KB}$（约 50K FP16 元素）时，$d^2 / M \approx 0.08 \ll 1$，HBM 读写骤降一个数量级！FA-2 通过交换外 $Q$ 内 $KV$、削减非 Matmul 指令、序列并行与 Split-Q 将实际算力利用率翻倍至 70%+。
- **单卡 / 本地复现桥梁**：完成本节点 Lab 2（Triton FA-2 Forward 复现 1K→8K 显存线性增长与 $2\times\sim 5\times$ 提速）后，按 CS336 Assignment 2 补齐 `D_i = rowsum(dO * O)` 与 Triton Backward 内核，在单卡上用 `torch.autograd.gradcheck` 对齐 `dQ, dK, dV` 精度至 `< 1e-3`。

#### 论文二：FlashAttention-3（Shah et al., NeurIPS 2024 Spotlight, arXiv:2407.08608）
*《FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision》*

- **核心问题**：FA-2 在 Hopper H100 上仅跑到约 35% 理论算力，受困于同步等待、Softmax SFU 低吞吐以及直接 FP8 量化被注意力激活离群值击穿的问题。
- **核心机制与数学洞察**：除 4.2 节拆解的 Warp Specialization + Ping-Pong 异步重叠外，在 FP8 精度上引入 **块级量化 + Incoherent Processing（随机正交 Hadamard 变换）**：在量化前令 $Q' = Q H,\; K' = K H$（$H$ 为随机符号翻转的归一化正交 Walsh-Hadamard 矩阵，满足 $H H^\top = I$），数学上注意力打分完全不变：

  $$
  Q' (K')^\top = Q H H^\top K^\top = Q K^\top
  $$

  但原本集中在少数维度的巨大离群值能量被均匀打散到全部 $d$ 个坐标，使 **FP8 E4M3 量化均方误差暴降 $2.6\times$**，逼近 BF16 精度！
- **单卡 / 本地复现桥梁**：在任意本地 GPU（即使非 H100）上 15 行 PyTorch 即可复现 Hadamard 降误差实验——构造带 1% 强离群值通道的 $Q, K$，直接对比“朴素 FP8 E4M3 模拟量化”与“乘以正交 Hadamard 矩阵后再量化”得到的 $QK^\top$ 与 Attention 输出相对误差。

#### 论文三：FlashInfer（Ye et al., MLSys 2025）
*《FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving》*

- **核心问题**：生产推理中的非连续分页 KV、变长混合批次与树形共享前缀让训练专用 FlashAttention 内核难以复用、负载严重不均。
- **核心机制与洞察**：提出统一 Block-Sparse KV 表示、Plan-Run 负载均衡调度、GQA 分组 Tensor Core 映射与 Cascade Attention 分层合并，并用轻量 JIT 模板支持用户自定义注意力变体，将端到端推理延迟大幅压低。
- **单卡 / 本地复现桥梁**：本地 `pip install flashinfer-python`，构造 16 条变长请求共享 4K 系统提示词 + 各自 512 私有后缀的 Paged KV 场景，单卡实测对比 `PyTorch SDPA`、`FlashInfer BatchPrefill` 与 `FlashInfer Cascade Attention` 的内核微秒耗时。

#### 论文四：NSA — Native Sparse Attention（Yuan et al. / DeepSeek-AI, arXiv 2025.02）
*《Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention》* (`arXiv:2502.11089`)

- **核心问题**：传统稀疏注意力（如推理期零散 Top-$k$ Token 驱逐）虽在纸面砍了 FLOPs，但零散的非连续内存索引彻底破坏了 GPU Tensor Core 的连续分块加载与 GQA 头共享，实际端到端往往不加速反减速；且缺少原生预训练支持导致长文本能力退化。
- **核心机制（硬件对齐三分支门控融合）**：NSA 将每个 Query $q_t$ 的注意力拆为三个**全部严格按硬件连续块对齐**的并行分支并由可学习门控 $g_t^c \in [0, 1]$ 加权求和：

  $$
  o_t^* = \sum_{c \in \{\text{cmp},\, \text{slc},\, \text{win}\}} g_t^c \cdot \operatorname{Attn}\!\left(q_t,\; \tilde{K}_t^c,\; \tilde{V}_t^c\right)
  $$

  1. **粗粒度块压缩分支（Compression, `cmp`）**：用轻量 MLP 将每 $l=32$ 个连续 Token（步长 $d=16$）压缩为 1 个块级摘要 KV，低成本捕获全局语义；
  2. **细粒度块选择分支（Selection, `slc`）**：直接复用压缩分支的注意力分数挑选最重要的 Top-$n$ 个连续大块（块长 $l'=64$，对齐 Tensor Core `BLOCK_N`！），且关键创新是 **强制同一 GQA 组内的所有 Query Head 共享相同的选块索引**——于是加载 1 次 $64\times d$ 连续 KV 块就能喂满整组 GQA Head 的 Tensor Core MMA，彻底把稀疏访问转回高算术强度！
  3. **局部滑窗分支（Sliding Window, `win`）**：保留最近 $w=512$ 个 Token 守护局部语法，且三分支使用独立投影防止局部梯度淹没远程路由学习。
- **单卡 / 本地复现桥梁**：用你在本节点已掌握的 Triton FA-2 模板，仅需改动内循环按 `selected_block_indices` 跳转读取连续 `BLOCK_N=64` KV 块并共享给整组 GQA Head，即可在单卡上复现 NSA 选择分支 Forward，实测 16K–32K 序列相比稠密 Triton FA-2 的加速比（进一步衔接 [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) 的超长上下文扩展）。

---

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 / 论文 | `Dao-AILab/flash-attention` · **FA-1 / FA-2 / FA-3** (NeurIPS '22 / ICLR '24 / NeurIPS '24) | $\Theta(N^2 d^2 M^{-1})$ IO 复杂度、外 $Q$ 内 $KV$ + Split-Q 演进、Hopper Warp Specialization / Ping-Pong 与 FP8 Hadamard 不相干量化 | [GitHub: Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (`csrc/flash_attn/src/` & `hopper/`) |
| 公开课 / 实战仓 | `Stanford CS336` (Assignment 2) · `vukrosic/gpu-kernels-from-scratch` · `GPU MODE` | 仅存 $L_i$ 与 $D_i=\operatorname{rowsum}(dO\odot O)$ 的 FA-2 Backward 推导、外 $KV$ 内 $Q$ 反向防锁、Triton Causal 拆循环与 `NaN` 排障 | [Stanford CS336](https://stanford-cs336.github.io/spring2025/) · [gpu-kernels-from-scratch](https://github.com/vukrosic/gpu-kernels-from-scratch) |
| 标杆源码 / 论文 | `flashinfer-ai/flashinfer` · **FlashInfer** (MLSys 2025) | 统一 Block-Sparse KV 表示、Plan-Run 负载均衡 Split-K、GQA Head 打包与 Cascade Attention 共享前缀分层合并 | [GitHub: flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) · [arXiv:2410.12643](https://arxiv.org/abs/2410.12643) |
| 前沿论文 | **NSA (Native Sparse Attention)** (arXiv 2025.02) | 块压缩 + GQA 组共享连续块选择 + 滑窗三分支门控融合，实现真正命中 Tensor Core 的原生可训练 64K+ 稀疏注意力 | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) |
| 跨节点衔接 | 上下游关联专题 | Triton 分块编程底座、CUDA 硬件访存极限、Paged KV 页表底座与超长序列 CP/MoE 扩展 | [triton-kernels](/notes/03-ai-infra-basics/triton-kernels/) · [cuda-gemm-opt](/notes/04-ai-infra-advanced/cuda-gemm-opt/) · [paged-attention](/notes/03-ai-infra-basics/paged-attention/) · [moe-cp-scaling](/notes/04-ai-infra-advanced/moe-cp-scaling/) |


## 5. 知识掌握清单
- [ ] 能定量计算标准 Attention 在长序列下中间矩阵 $S, P$ 造成的 $O(N^2)$ 显存与 HBM IO 爆炸
- [ ] 能不查资料独立写出 Online Softmax 的 $m_i^{(j)}, \tilde{P}_{i,j}, l_i^{(j)}, \tilde{O}_i^{(j)}$ 递推式并完成数学归纳证明
- [ ] 能清晰对比 FlashAttention-1 与 FlashAttention-2 的 4 项核心改进（循环顺序、非矩阵乘削减、序列并行、Split-Q）
- [ ] 理解反向传播为何只存 $O(N)$ 的 LogSumExp $L_i$ 重算 $S, P$ 反而能提速 $2\times \sim 4\times$
- [ ] 能独立用 Triton 写出支持 Causal Mask 且数值对齐 PyTorch SDPA 的 FlashAttention-2 Forward 内核
- [ ] 理解 FlashAttention-3 的 Warp Specialization（TMA + WGMMA）与 Ping-Pong 流水线重叠原理
- [ ] 能讲清 Decode 阶段为何传统 FlashAttention 会饿死大量 SM，并写出 FlashDecoding Split-K 合并公式

## 6. 单卡适配动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 实现外 Q 内 KV 的分块 FlashAttention-2 Forward 与 Online Softmax，再运行 `python scripts/run-labs.py --node flash-attention`（`--mode bugs` 复现漏乘 `alpha` 与 FP16 `NaN` 爆炸）。

### Lab 1：Online Softmax 与 FlashDecoding Split-K 精确对齐（`./labs/lab1_online_softmax_verify.py`）
1. **实验步骤**：先跑通第 3 节的纯 PyTorch 分块 Online Softmax 验证器（测试 `causal=True/False` 及非整除序列长度如 `N=250`）；接着模拟 Decode 阶段（$N_q = 1, N_{kv} = 4096$），手动把 KV 切成 $S_k = 8$ 段独立算出 $(O_s, L_s)$，再用合并公式 $L = \log\sum e^{L_s},\; O = \sum e^{L_s - L} O_s$ 汇总并与标准 Attention 比对。
2. **预期量化验证**：FP32 下分块 Online Softmax 与 FlashDecoding 两阶段合并的最大绝对误差均应 **$< 10^{-5}$**。
3. **常见踩坑点**：① **全被遮罩行产生 `NaN`**：如果 $S_{i,j}$ 某一行全部被填成了 $-\infty$，那么 `m_new = -inf`，紧接着计算 `S_ij - m_new = (-inf) - (-inf) = NaN`！正确做法是在 Causal 模式下只遍历到 `j_end = i1`（保证每行至少包含对角线自身），或者把 Mask 值设为 `-1e9` / 单独处理 `m_new == -inf`。

### Lab 2：Triton FlashAttention-2 显存与速度伸缩曲线（`./labs/lab2_triton_flash_attn.py`）
1. **实验步骤**：在单卡上对比 ① 朴素 PyTorch 手写 `softmax(Q @ K.T / sqrt(d)) @ V`；② 你手写的 Triton FA-2；③ PyTorch 内置 `F.scaled_dot_product_attention`，在 `B=2, H=16, D=64`，`seq_len = 512 / 1024 / 2048 / 4096 / 8192` 下，分别记录峰值显存（`torch.cuda.max_memory_allocated()`）和实测 TFLOPS（注意 Causal Attention 有效 FLOPs 按一半算：$2 \cdot B H N^2 D$）。
2. **预期量化验证**：
   - `seq_len = 8192` 时，朴素实现仅单层显存就会飙升超过 **4–8 GB**（若 `B=4` 则直接 OOM），而你的 Triton FA-2 额外显存增长几乎是一条平缓直线（仅增数 MB）；
   - 速度上 Triton FA-2 相比朴素实现应快 **$2\times \sim 5\times$**，达到官方 PyTorch SDPA 的 **60%–85%**（加上 `@triton.autotune` 搜索 `BLOCK_M/N, num_warps, num_stages` 后还能进一步逼近）。
3. **常见踩坑点**：① **把 `tl.dot(p, v)` 直接用 FP32 算**：`p` 是 `exp2` 出来的 `float32`，若不先 `.to(v.dtype)` 转回 `float16/bfloat16`，Triton 会报错或回退到极慢的 FP32 软件矩阵乘，吞吐暴跌 $5\times$；② 对角块以外的全有效块其实无需每步都做 `tl.where` Mask 比较，把循环拆成「对角线左侧完全无遮罩块 + 仅对角块做 Causal Mask」还能再提速 15%–25%！

## 7. 过关自检题（含折叠参考要点）

1. **请现场默写 FlashAttention-2（未归一化累加版）Online Softmax 更新 $m_i^{(j)}, l_i^{(j)}, \tilde{O}_i^{(j)}$ 的递推公式，并说明为什么修正系数 $e^{m_i^{(j-1)} - m_i^{(j)}}$ 绝不会发生数值上溢。**

<details><summary>参考思路与定量要点</summary>

- 核心递推公式（记局部打分 $S_{i,j} = Q_i K_j^\top / \sqrt{d}$）：

  $$
  m_i^{(j)} = \max(m_i^{(j-1)}, \operatorname{rowmax}(S_{i,j})), \quad \tilde{P}_{i,j} = e^{S_{i,j} - m_i^{(j)}}
  $$

  $$
  l_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} l_i^{(j-1)} + \operatorname{rowsum}(\tilde{P}_{i,j}), \quad \tilde{O}_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \tilde{O}_i^{(j-1)} + \tilde{P}_{i,j} V_j
  $$

  全部块结束后仅做 1 次归一化 $O_i = \tilde{O}_i^{(T_c)} / l_i^{(T_c)}$。
- 数值安全性：因为 $m_i^{(j)} = \max(m_i^{(j-1)}, \cdot) \ge m_i^{(j-1)}$，所以指数项 $m_i^{(j-1)} - m_i^{(j)} \le 0$ 恒成立，故修正系数 $\alpha \in (0, 1]$，绝不会上溢；同理 $S_{i,j} - m_i^{(j)} \le 0$，保证 $\tilde{P}_{i,j} \in (0, 1]$。

</details>

2. **为什么 FlashAttention 反向传播故意多算了一遍 $QK^\top$ 重计算，总训练耗时反而比把 $P$ 存进 HBM 的标准实现快 $2\times \sim 4\times$？**

<details><summary>参考思路与定量要点</summary>

- 现代 GPU 的计算/显存带宽比极端悬殊（H100 约 $295\text{ FLOPs/Byte}$），标准 Attention 在长序列下完全是 **HBM 带宽受限（Memory-bound）**，读写 $N \times N$ 矩阵 $S$ 和 $P$ 消耗了绝大部分挂钟时间。
- 反向传播时，FlashAttention 仅需从 HBM 读入 $O(Nd)$ 的 $Q, K, V, O, dO$ 和 $O(N)$ 的 $L$，在高速片上 SRAM 中用 Tensor Core 极快地重算局部 $S_{i,j}$ 和 $P_{i,j} = \exp(S_{i,j} - L_i)$。
- 省下 $O(N^2)$ 字节缓慢的 HBM 读写所赢得的时间，远超 Tensor Core 多算一遍矩阵乘的时间（用充裕的廉价算力换稀缺的昂贵显存带宽，正是 IO-Aware 的精髓）。

</details>

3. **FlashAttention-2 把内外循环从“外 KV 内 Q”改成“外 Q 内 KV”后，具体省掉了什么代价？又怎样配合提升了并行度？**

<details><summary>参考思路与定量要点</summary>

- **省掉的 HBM 读写**：在 FA-1（外 KV 内 Q）中，每处理一个 $K_j, V_j$ 块都要依次遍历所有 $Q_i$ 块，不得不把中间输出 $O_i$ 反复写回 HBM 再在下个 $K$ 块重新读回，造成 $O(T_c)$ 倍的 $O$ 矩阵 HBM 流量；改为外 Q 内 KV 后，每个 Block 绑定固定一块 $Q_i$，累加器 $\tilde{O}_i$ 全程驻留寄存器，扫完全部 KV 后**仅写回 1 次 HBM**。
- **并行度提升**：因为不同的 $Q_i$ 块之间完全没有写冲突，FA-2 可以直接将外循环 $Q$ 维度映射到 GPU 的 Thread Block Grid（`cdiv(N, B_r) × B × H`），彻底解决长序列小 Batch 下的 SM 闲置问题；同时 Block 内部也改为 Split-Q，消除 Warp 间共享内存同步。

</details>

4. **推理 Decode 阶段（Query 长度 $N_q = 1$，历史 KV 长度 $N_{kv} = 32768$，Batch $= 1$，32 Heads）为什么标准 FlashAttention-2 在 H100 上利用率极低？FlashDecoding 怎么打破这个瓶颈？**

<details><summary>参考思路与定量要点</summary>

- 当 $N_q = 1$ 时，`cdiv(1, B_r) = 1`，FA-2 的网格总数仅有 $1 \times B \times H = 32$ 个 Thread Block。H100 拥有 132 个 SM，这意味着超过 **75% 的 SM 彻底闲置**，且单个 Block 串行扫完 32K KV 无法打满 HBM3 的 3.35 TB/s 并发带宽！
- **FlashDecoding** 引入 **Split-K 并行**：将 $N_{kv}$ 沿序列维均匀切成 $S_k$ 份（如 64 份），发射 $B \times H \times S_k = 2048$ 个 Block 并行扫描各自 KV 片段，各自算出局部输出 $O_s$ 与局部 LogSumExp $L_s$ 写入临时缓冲；再由第 2 个轻量归约 Kernel 按 $L = \log\sum_s e^{L_s}$、$O = \sum_s e^{L_s - L} O_s$ 无损合并，瞬间把 HBM 带宽利用率推近硬件极限。

</details>
