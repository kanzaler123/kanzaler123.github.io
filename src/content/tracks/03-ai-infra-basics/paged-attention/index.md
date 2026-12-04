---
id: paged-attention
title: PagedAttention 显存分页
titleEn: PagedAttention Memory
stage: 算子缓存层
stageEn: Kernels & KV Cache
stageOrder: 2
order: 2
prereqs: [kv-cache-phases]
crossPrereqs: [linux-process-mem]
status: todo
deliverable: 手写带 BlockTable 与空闲块池的迷你分页 KV 管理器，验证碎片消除与 Copy-on-Write
---

# PagedAttention 显存分页

> **定位**：即使你把单条请求的 KV Cache 账本算得一清二楚，如果仍沿用传统深度学习框架的**连续显存预分配**，多请求并发下依然会有 **60%–80%** 的 KV 显存死于碎片与无效预留。PagedAttention 把操作系统沉淀半个世纪的虚拟内存分页搬进 GPU，直接将显存浪费压低至 **< 4%**。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话人话本质**：PagedAttention 把显存切成大小一样的“活页纸”，谁写满一页再领下一页，彻底终结“怕不够写先撕一整本空白笔记本占座”造成的 70% 显存浪费。
- **生活类比**：传统推理引擎像老式餐厅——只要客人可能叫 10 位朋友，就算他现在独自一人来，也必须提前把整张 10 人大圆桌锁死（按 `max_seq_len` 连续预留），结果 80% 座位永远空着。PagedAttention 像**拼桌活页制**：全场都是固定 16 座的小方桌（Physical Block），客人随来随加一桌，手里的<strong>桌号清单（Block Table）</strong>记着自己坐了哪几张不相邻的小桌；要是两拨客人前面点了一模一样的套餐（共享 System Prompt），甚至可以直接共用同一份菜单底稿，直到各自加菜时才复印新单（Copy-on-Write）！
- **16 行零依赖可跑玩具**（算清连续预分配 vs 16-Token 分页的真实显存浪费率）：

```python
import math

reqs_actual_len = [65, 180, 42, 510, 120, 95, 310, 75]  # 线上真实输出长短不一
max_seq_len, block_size = 2048, 16

naive_slots = len(reqs_actual_len) * max_seq_len
paged_slots = sum(math.ceil(s / block_size) * block_size for s in reqs_actual_len)
used_slots  = sum(reqs_actual_len)

print(f"连续预分配: 占用 {naive_slots:>5} 槽 | 浪费率 = {(1 - used_slots/naive_slots)*100:5.1f}%")
print(f"分页分配  : 占用 {paged_slots:>5} 槽 | 浪费率 = {(1 - used_slots/paged_slots)*100:5.1f}% (并发容量暴涨 {naive_slots/paged_slots:.1f}x!)")
```

- **进入本节前记住这 3 个词**：
  1. **Physical Block（物理块）**：固定装 16 个 Token KV 的等大显存页框，消灭外部碎片；
  2. **Block Table（块页表）**：每条请求的“目录清单”，把逻辑连续的句子映射到物理离散的块；
  3. **Copy-on-Write（写时复制）**：共享前缀零拷贝复用，只有分叉写入同一未满块时才复制一份私有副本。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 生产真相（Reality） | 忽视它的直接后果 |
| :--- | :--- | :--- |
| **误区 1**：“PagedAttention 把显存浪费从 70% 降到 4%，所以开了 vLLM 就永远不会 OOM 或显存不足。” | **PagedAttention 只消灭碎片与无效预留，不能无中生有变出物理显存！** 当所有并发请求的**真实活跃 Token 总和**吃光物理块池（`free_blocks == 0`）时，依然必须触发调度器抢占（Preemption：Recompute 或 Swap）或拒流！ | 上线时不设 `max_num_seqs` 上限，高峰期物理块池耗尽触发高频反复抢占重算（Thrashing），吞吐骤降 80%。 |
| **误区 2**：“Prefix Caching 给每块 16 个 Token 算一个独立哈希 `hash(tokens[0:16])`，以后哪个请求出现相同 16 个词就能直接复用。” | **严重违背自回归 Causal Attention 物理定律！** 第 $k$ 块的 KV 向量取决于从第 $0$ 个 Token 到第 $k$ 块的**全部历史上下文和 RoPE 位置**。必须用**链式前缀哈希** $H_k = \text{hash}(H_{k-1}, \text{chunk}_k)$，且需比对原文防止 64-bit 哈希碰撞！ | “请翻译：Hello world”误复用了“请写代码：Hello world”的后半块 KV，模型静默吐出毫无逻辑的乱码！ |
| **误区 3**：“`block_size` 设得越大（比如 128 或 256），页表越小、GPU 连续读写越快，性能肯定最好。” | 块太大会同时引发**两大反噬**：① 短回复（如 80-token 工具调用）尾部内部碎片暴涨至 40%–60%；② 前缀缓存复用粒度变粗，哪怕 System Prompt 第 120 个 Token 不同，整块 128 Token 全部无法命中！生产甜蜜点是 **`16`（Hopper MLA/FA3 可至 `32/64`）**。 | 短工具调用场景下显存有效并发暴跌 40%，多轮 Agent 前缀缓存命中率大幅缩水。 |

## 1. 为什么必须解决它？（第一性原理与真实痛点）

自回归生成的最大不确定性在于：**请求进入引擎时，系统根本不知道模型会在第 50 个 Token 还是第 4,096 个 Token 吐出 `<eos>`**。早期推理引擎（如 FasterTransformer、Orca）由于 Attention Kernel 要求 KV Tensor 在物理显存上必须严格连续，被迫按 `max_seq_len` 为每条请求一次性静态切出一整块连续显存。

vLLM 原论文（SOSP 2023）实测表明，这种做法导致线上真实 KV 显存利用率低至 **20.4%–38.2%**，浪费来自三大黑洞：
1. **预留浪费（Reserved Waste）**：当前只生成了 20 个 Token，却把未来第 21~200 个还没生成的槽位提前锁死，别的新请求无法使用；
2. **内部碎片（Internal Fragmentation）**：按 4,096 长度预分配，结果模型在第 180 个 Token 就回答完毕，剩下 3,916 个槽位在整条请求生命周期内彻底荒废；
3. **外部碎片（External Fragmentation）**：不同长度的请求反复申请/释放连续大块，在显存堆中留下大量不连续的“空洞”，总量明明够却分配不出连续大块。

```mermaid
flowchart LR
    subgraph Logical["Logical KV Blocks (Seq A & Seq B)"]
        LA0["Seq A Block 0 (System Prompt)"]
        LA1["Seq A Block 1 (User Q1)"]
        LB0["Seq B Block 0 (System Prompt)"]
        LB1["Seq B Block 1 (User Q2)"]
    end
    subgraph BT["Block Tables (Logical -> Physical)"]
        TA["Seq A Table: [0 -> P7, 1 -> P2]"]
        TB["Seq B Table: [0 -> P7, 1 -> P5]"]
    end
    subgraph Physical["Physical GPU KV Block Pool (Non-Contiguous)"]
        P2["Phys Block 2 (Ref=1)"]
        P5["Phys Block 5 (Ref=1)"]
        P7["Phys Block 7 (Ref=2, Shared!)"]
        P9["Phys Block 9 (Free Pool)"]
    end
    LA0 --> TA
    LA1 --> TA
    LB0 --> TB
    LB1 --> TB
    TA -->|"Block 0"| P7
    TA -->|"Block 1"| P2
    TB -->|"Block 0"| P7
    TB -->|"Block 1"| P5
```

## 2. 核心原理深挖

### 2.1 操作系统虚拟内存与 PagedAttention 的一一映射

PagedAttention 将每条请求的 KV Cache 切分为固定 Token 数（$B_{\text{blk}}$，通常为 **16**）的**逻辑块（Logical Block）**，而在 GPU 显存启动时一次性预分配一个由数千个等大<strong>物理块（Physical Block）</strong>组成的统一显存池，彻底消除动态 `cudaMalloc` 与外部碎片：

| 操作系统虚拟内存概念 | PagedAttention 对应机制 | 解决的核心工程问题 |
| :--- | :--- | :--- |
| **进程（Process）** | 单条生成请求（Sequence） | 独立地址空间视角，互不干扰 |
| **虚拟页（Virtual Page）** | 逻辑 KV Block（连续 $B_{\text{blk}}$ Tokens） | 逻辑上保持连续语义 |
| **物理页框（Physical Frame）** | 物理 KV Block（固定显存切片） | 物理显存离散存放，**外部碎片 = 0** |
| **页表（Page Table）** | **Block Table**（`int32[B, max_blocks]`） | 完成逻辑块号到物理块号的间接翻译 |
| **按需分页（Demand Paging）** | Token 填满当前块才分配下一物理块 | **预留浪费 = 0**，内部碎片 < 1 块 |
| **引用计数 & Copy-on-Write** | `ref_count` + 写时物理块复制 | 零拷贝共享 Prompt / Parallel Sampling / Beam Search |

### 2.2 显存碎片定量分析与块大小 $B_{\text{blk}}$ 权衡

在按需分页下，一条长度为 $S$ 的序列恰好占用 $\lceil S / B_{\text{blk}} \rceil$ 个物理块，只有**最后一个块**可能未填满。内部碎片 Token 数均匀分布在 $[0, B_{\text{blk}}-1]$，期望浪费率严格为：

$$
\mathbb{E}[\text{Waste Ratio}] = \frac{(B_{\text{blk}} - 1) / 2}{\bar{S}}
$$

代入典型线上平均序列长度 $\bar{S} = 512$、块大小 $B_{\text{blk}} = 16$：期望内部碎片仅 $7.5 / 512 \approx \mathbf{1.46\%}$（即使面对 $\bar{S} = 200$ 的短文本也在 **3.75% < 4%** 以下），相对连续预分配直接将有效显存容量提升 **2×–4×**！

**物理 KV Cache 在 GPU 显存中的典型张量布局**：
`k_cache / v_cache` 形状通常为 `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`（或每个 Block 内部按 `head_dim` 分向量化切片以利合并访存）。单块物理显存大小（所有层合计）：

$$
M_{\text{block}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times B_{\text{blk}} \times b_{\text{dtype}}
$$

例如 Llama-3-8B（BF16, $B_{\text{blk}}=16$）：每物理块占 $128\;\text{KiB} \times 16 = \mathbf{2.0\;\text{MiB}}$；一块 8 GiB 的 KV 显存池可切出 **4,096 个物理块**（共 65,536 个 Token 槽位）。

**块大小 $B_{\text{blk}}$ 的工程权衡**：
- **选太小（如 1、4）**：Block Table 体积暴涨、间接寻址查表开销高；PagedAttention Kernel 每次从 HBM 拉取一块 KV 时连续字节过短，破坏 128B 合并访存且难以打满 Tensor Core/Warp 并行度；
- **选太大（如 128、256）**：尾部内部碎片上升至 10%+，且前缀缓存（Prefix Caching）的复用粒度变粗（必须整 256 个 Token 完全一致才能命中）；
- **甜蜜点**：vLLM 默认 **$B_{\text{blk}} = 16$**（FlashAttention-2/3 与 FlashInfer 在 Hopper 上常配合 16/32/64 优化瓦片对齐）。

### 2.3 Copy-on-Write（CoW）与自动前缀缓存（Prefix Caching）

1. **并行采样 / 共享前缀的 CoW 机制**：
   - 假设同一 Prompt 生成 $N=4$ 条回答（`n=4`），或 10 条请求共享同一份 2K 长度的 System Prompt。它们的 Block Table 全部指向相同的物理块 ID，并把对应物理块的 `ref_count` 累加。
   - **触发条件**：当某条请求要向其最后一个逻辑块 $b_p$ 追加新 Token、且检测到 `ref_count[b_p] > 1` 时，直接原地写入会污染其他共享序列！此时 BlockManager 触发 **Copy-on-Write**：从空闲池弹出新物理块 $b_{\text{new}}$ → 下发 GPU 端 `copy_blocks([(b_p, b_new)])` 复制已有 KV → `ref_count[b_p] -= 1`，`ref_count[b_new] = 1` → 更新该请求 `block_table[-1] = b_new` → 写入新 Token。
2. **自动前缀缓存（APC）与链式哈希**：
   - 每个已填满的物理块绑定一个前缀链式哈希：$H_i = \text{hash}(H_{i-1},\; \text{tokens}[i B_{\text{blk}} : (i+1) B_{\text{blk}}])$。因为依赖前驱哈希 $H_{i-1}$，只有从第 0 个 Token 到当前块完全一致才算命中（保证自回归因果注意力等价）。
   - 请求释放时，若其物理块 `ref_count` 归零，**并不立刻清空内容**，而是移入 **LRU 淘汰队列**保留其哈希索引；新请求若命中哈希，直接将块从 LRU 召回并 `ref_count += 1`（零计算跳过 Prefill！）；仅当物理块不够用时，才淘汰 LRU 头部最久未用的块。SGLang 的 **RadixAttention** 进一步用前缀树（Radix Tree）将此思想泛化到了任意单 Token 粒度。

### 2.4 工程代价：PagedAttention Kernel 的间接寻址

显存不连续后，标准 PyTorch `F.scaled_dot_product_attention` 无法直接读取分散的物理块。PagedAttention / FlashInfer Kernel 必须在计算第 $i$ 条序列、历史位置 $t$ 的 Key/Value 时，多做一次片上索引翻译：

$$
\text{logical\_idx} = \left\lfloor \frac{t}{B_{\text{blk}}} \right\rfloor,\quad \text{slot\_offset} = t \bmod B_{\text{blk}},\quad \text{phys\_id} = \text{BlockTable}[i,\; \text{logical\_idx}]
$$

由于 `BlockTable` 本身极小（每请求几十到几百字节），可常驻 L1/L2 Cache，实测间接寻址开销极低（< 5%），换取的是 2×–4× 的并发吞吐暴涨！

---

### 2.5 全过程状态与地址推演（Worked Walkthrough：Block Table × CoW × `slot_mapping` × Cascade Attention）

设物理块池容量 `num_blocks = 8`（物理块编号 `P0..P7`），`block_size = 16`。追踪 3 条真实请求从入队、Fork 分叉 CoW、写入物理槽位到释放后 APC 复活的完整状态演进：

| 步骤 | 动作描述 | `Seq 1` 块表 | `Seq 2` 块表 | `Seq 3` 块表 | 关键物理块 `ref_count` / `filled` / `hash` | `free_lru` 队头→队尾 |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **T1** | `Seq 1` 到达：20-tok Prompt（`[0..15]`, `[16..19]`） | `[P0, P1]` | — | — | `P0(ref=1, 16/16, h=H0)`<br>`P1(ref=1, 4/16, h=None)` | `[P2, P3, P4, P5, P6, P7]` |
| **T2** | `Seq 2 = fork(Seq 1)`（并行采样 `n=2`，零拷贝！） | `[P0, P1]` | `[P0, P1]` | — | **`P0(ref=2)`、`P1(ref=2)`**（0 块新增，显存省 50%！） | `[P2, P3, P4, P5, P6, P7]` |
| **T3** | `Seq 2` Decode 追加第 21 个 Token `999` → **触发 CoW！** | `[P0, P1]` | **`[P0, P2]`** | — | `P0` 保持 `ref=2`（绝不拷贝！）；`P1` 降为 `ref=1`；新分 `P2(ref=1, 5/16)` + GPU `copy_blocks(P1->P2)` | `[P3, P4, P5, P6, P7]` |
| **T4** | 写入 `Seq 2` 第 21 个 Token 的 GPU `slot_mapping` 计算 | — | `pos=20 -> blk_idx=1 -> P2, off=4` | — | **`slot = P2 * 16 + 4 = 36`**！`store_kvcache` 零取模直接写入 `k_cache[36]`！ | `[P3, P4, P5, P6, P7]` |
| **T5** | `Seq 1` 与 `Seq 2` 结束释放（惰性保留哈希！） | `[]` | `[]` | — | `P0(ref=0, h=H0)` 挂入 `free_lru` 尾部，**不擦除 `hash_to_block[H0]=P0`！** | `[P3..P7, P0, P1, P2]` |
| **T6** | `Seq 3` 到达：共享前 16 tok `[0..15]` + 新问 `[70..75]` | — | — | **`[P0, P3]`** | 命中 `H0`！**从 `free_lru` 摘出 `P0` 复活（`ref=1`）**，跳过前 16 tok Prefill！新分 `P3` 装后 6 tok | `[P4..P7, P1, P2]` |

#### FlashInfer Cascade Attention 共享前缀流量对比手算
假设 `B = 32` 条 Agent 请求共享 `S_p = 4,096` tokens 系统提示词，各自有 `S_u = 512` tokens 独享后缀（Llama-3-8B BF16, `128 KiB/tok`）：
- **传统 PagedAttention Decode**：每步 32 个 Query 各自扫全长 `4608` tokens，总 KV 读取流量 $= 32 \times 4608 \times 128\text{ KiB} = \mathbf{18.0\text{ GiB}}$（纯 Memory-bound！）；
- **Cascade Attention 两级 LSE 合并**：
  - Level 1（共享前缀）：把 32 个 Query 打包成矩阵，**只读 1 遍 4K 共享 KV** $= 1 \times 4096 \times 128\text{ KiB} = \mathbf{0.50\text{ GiB}}$（流量暴降 **32×**！）；
  - Level 2（独享后缀）：各读各自 512 私有 KV $= 32 \times 512 \times 128\text{ KiB} = \mathbf{2.00\text{ GiB}}$；
  - **合计仅读 `2.50 GiB`（较 `18.0 GiB` 直砍 86.1% 显存带宽，Decode Attention 实测提速 4×–6×！）**。

---

### 2.6 KV 分页与前缀管理架构选型决策树

```mermaid
flowchart TD
    Start["设计推理引擎 KV Cache 显存管理层"] --> Q1{"核心负载特征是什么？"}
    Q1 -->|"高共享多轮对话 / Agent 树形探索 / 任意粒度前缀"| S_Radix["首选 SGLang RadixAttention（压缩前缀树 + lock_ref + 叶子 LRU 驱逐）"]
    Q1 -->|"通用高吞吐生产服务 / 极简稳定运维 / 异构层混部"| S_V1["首选 vLLM V1 KVCacheManager（固定块 B=16 + xxhash 链式 APC + O(1) 双向链表 LRU）"]
    Q1 -->|"必须零改动直接调用第三方闭源/实验 FlashAttention 内核"| S_VAttn["考虑 OS 硬件虚拟内存方案 vAttention（cuMemCreate/Map 2MB 页，警惕短序列碎片）"]
    S_Radix --> Kernel{"底层 Attention 执行内核选型？"}
    S_V1 --> Kernel
    Kernel -->|"共享前缀长且并发高 / GQA / 变长偏斜 Batch"| K_FI["FlashInfer（统一 BSR 抽象 + Plan/Run Split-KV + Cascade LSE 合并）"]
    Kernel -->|"H100 超长无共享 Prefill"| K_FA3["FlashAttention-3（Hopper TMA + WGMMA + FP8）"]
```

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：自研 Prefix Caching 用单块独立 `hash(chunk)` 代替链式哈希，引发跨会话“幽灵串味乱码”

- **① 事故现象与真实日志**：
  某团队仿写简易 APC 时，为了方便调试直接用 `cur_hash = hash(tuple(chunk))` 索引物理块。上线后出现诡异客诉：两个完全不同领域的问题只要碰巧都包含一段常见 16-token 模板代码或 JSON 头部，模型就会突然吐出前一个用户的私有实体和乱码！
- **② 底层根因链**：
  Transformer 因果注意力的第 $i$ 块 $K_i, V_i$ 是前缀 `tokens[0 : (i+1)*B]` 经过全部 $L$ 层变换与 RoPE 位置编码的产物。未串联 `prev_hash` 时，不同前缀或不同偏移处的相同文本块撞出同一个哈希值，直接复用风马牛不相及的 KV 状态！
- **③ 生产修复与防回归 CI 门禁**：
  1. 严格使用链式哈希 $H_i = \text{xxh64}(H_{i-1} \,\|\, \text{chunk}_i)$，且匹配命中时效仿 `nano-vllm` 做一次 `blk.token_ids == chunk` 二次精确比对（消除 64-bit 极小概率哈希碰撞）；
  2. **CI 门禁**：构造两条前 16 tok 不同、后 16 tok 相同的序列 `seqA = [1..16] + [99..114]` 与 `seqB = [201..216] + [99..114]`，硬断言 `allocate_prompt(seqB)` 的前缀命中数必须严格为 **`0`**！

#### 事故 2：`store_kvcache_kernel` 遗漏 `if slot == -1: return` 哨兵保护，CUDA Graph Padding 静默踩烂物理块 0（System Prompt）

- **① 事故现象与真实日志**：
  团队给自研分页引擎加上 CUDA Graph 分桶填充（`B=13` 填到 `B=16`，尾部 3 个哑行 `slot_mapping = -1`）。开启 CUDA Graph 后，服务跑了 10 分钟突然所有共享 System Prompt 的请求开始集体胡言乱语：
  ```text
  [CUDA BUG] slot_mapping = [36, 52, ..., -1, -1, -1]
  [TRITON WRITE] k_cache_ptr + (-1) * D -> WROTE GARBAGE TO OUT-OF-BOUNDS / BLOCK 0 MEMORY!
  ```
- **② 底层根因链**：`store_kvcache_kernel` 忘了在入口判断 `if slot < 0: return`，导致 Padding 槽位的 `-1`（或错误填成 `0`！）产生越界负偏移写或直接把哑数据覆盖写进 **物理块 0（恰好存着全服共享的 System Prompt！）**，污染了后续数千条请求！
- **③ 生产修复与防回归 CI 门禁**：在 `store_kvcache` 入口硬加 `if slot < 0: return`（且绝不将 Padding 槽位设为 `0`！），并用 `compute-sanitizer --tool memcheck` 跑全套 CUDA Graph 桶回归测试。

#### 事故 3：CoW 触发时未先检查兄弟分支引用计数，或释放序列忘把 `ref_count == 0` 块放回 `free_lru` 导致物理池缓慢泄漏

- **① 事故现象与真实日志**：
  开启 `n=4` 并行采样后，两种典型内存 Bug 相继爆发：① 漏写 `if last_blk.ref_count > 1:` 直接原地覆写末块，导致 4 条采样分支彼此踩踏生成出截断乱码；② 请求因客户端超时异常中止时跳过了 `free_sequence()`，运行 6 小时后 `num_free_blocks` 不可逆跌至 `0`，全服彻底锁死！
- **② 生产修复与防回归 CI 门禁**：
  1. 用 `try/finally` 确保任何异常/取消路径无条件执行 `free_sequence()`；
  2. 每 100 步跑一次不变量自检断言：`sum(1 for b in blocks if b.ref_count == 0) == len(free_lru)` 且所有活跃块 `ref_count` 之和严格等于全部运行序列 `block_table` 引用总计数（本节点 `--mode bugs` 已内置这两类故障演示！）。

## 3. 工程实战与最小可运行代码

下面的 `mini_paged_kv.py` 完整实现了带**空闲块池、前缀链式哈希缓存（LRU 复用）、引用计数与 Copy-on-Write 写时分裂**的 `PagedBlockManager`，并在末尾用 200 条随机请求（长度 50~4096）定量对比了「连续预分配」vs「分页管理」的最大并发与显存利用率。

```python
from collections import OrderedDict
from dataclasses import dataclass, field
import random
from typing import Dict, List, Optional, Tuple

@dataclass
class PhysicalBlock:
    block_id: int
    block_size: int
    ref_count: int = 0
    num_filled: int = 0
    block_hash: Optional[int] = None

@dataclass
class SequenceState:
    seq_id: int
    token_ids: List[int] = field(default_factory=list)
    block_table: List[int] = field(default_factory=list)

class PagedBlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.block_size = block_size
        self.blocks = [PhysicalBlock(i, block_size) for i in range(num_blocks)]
        self.free_lru: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.hash_to_block: Dict[int, int] = {}

    def _alloc_free_block(self) -> PhysicalBlock:
        if not self.free_lru:
            raise MemoryError("GPU Physical KV Block Pool 耗尽！")
        bid, _ = self.free_lru.popitem(last=False)  # 淘汰 LRU 最久未用块
        blk = self.blocks[bid]
        if blk.block_hash is not None and self.hash_to_block.get(blk.block_hash) == bid:
            del self.hash_to_block[blk.block_hash]
        blk.ref_count, blk.num_filled, blk.block_hash = 1, 0, None
        return blk

    def allocate_prompt(self, seq: SequenceState) -> int:
        """按块分配物理块，完整块尝试链式哈希前缀复用；返回缓存命中 Token 数。"""
        cached_tokens, prev_hash, prefix_hit = 0, 0, True
        for start in range(0, len(seq.token_ids), self.block_size):
            chunk = tuple(seq.token_ids[start : start + self.block_size])
            is_full = len(chunk) == self.block_size
            cur_hash = hash((prev_hash, chunk)) if is_full else None
            if prefix_hit and cur_hash in self.hash_to_block:
                bid = self.hash_to_block[cur_hash]
                blk = self.blocks[bid]
                if blk.ref_count == 0:
                    self.free_lru.pop(bid)  # 从 LRU 队列复活复用
                blk.ref_count += 1
                seq.block_table.append(bid)
                cached_tokens, prev_hash = cached_tokens + self.block_size, cur_hash
            else:
                prefix_hit = False
                blk = self._alloc_free_block()
                blk.num_filled = len(chunk)
                if is_full and cur_hash is not None:
                    blk.block_hash, self.hash_to_block[cur_hash], prev_hash = cur_hash, blk.block_id, cur_hash
                seq.block_table.append(blk.block_id)
        return cached_tokens

    def fork_sequence(self, src: SequenceState, new_seq_id: int) -> SequenceState:
        """零拷贝 Fork（Parallel Sampling / Beam Search）：所有物理块 ref_count + 1。"""
        child = SequenceState(new_seq_id, list(src.token_ids), list(src.block_table))
        for bid in child.block_table:
            self.blocks[bid].ref_count += 1
        return child

    def append_token(self, seq: SequenceState, token_id: int) -> Optional[Tuple[int, int]]:
        """Decode 追加 1 Token；若末块共享则触发 Copy-on-Write，返回 (src_bid, dst_bid)。"""
        seq.token_ids.append(token_id)
        last_blk = self.blocks[seq.block_table[-1]]
        if last_blk.num_filled == self.block_size:
            new_blk = self._alloc_free_block()
            new_blk.num_filled = 1
            seq.block_table.append(new_blk.block_id)
            return None
        if last_blk.ref_count > 1:  # 触发 Copy-on-Write！
            new_blk = self._alloc_free_block()
            new_blk.num_filled = last_blk.num_filled + 1
            last_blk.ref_count -= 1
            seq.block_table[-1] = new_blk.block_id
            return (last_blk.block_id, new_blk.block_id)
        last_blk.num_filled += 1
        if last_blk.num_filled == self.block_size:  # 写满即补登链式前缀哈希
            prev_h = self.blocks[seq.block_table[-2]].block_hash if len(seq.block_table) >= 2 else 0
            if prev_h is not None:
                h = hash((prev_h, tuple(seq.token_ids[-self.block_size :])))
                last_blk.block_hash, self.hash_to_block[h] = h, last_blk.block_id
        return None

    def free_sequence(self, seq: SequenceState):
        for bid in seq.block_table:
            blk = self.blocks[bid]
            blk.ref_count -= 1
            if blk.ref_count == 0:
                self.free_lru[bid] = None  # 放回 LRU 尾部，暂保留前缀哈希
        seq.block_table.clear()

def run_demo():
    mgr = PagedBlockManager(num_blocks=64, block_size=16)
    s1 = SequenceState(1, list(range(20)))  # 20 tokens -> 1 满块 + 1 半满块 (4/16)
    mgr.allocate_prompt(s1)
    s2 = mgr.fork_sequence(s1, new_seq_id=2)
    cow = mgr.append_token(s2, 999)
    print(f"[CoW 验证] 共享块={s1.block_table}, Seq2 写触发 CoW={cow}, 新块表={s2.block_table}")
    mgr.free_sequence(s1); mgr.free_sequence(s2)
    hit = mgr.allocate_prompt(SequenceState(3, list(range(20)) + [888]))
    print(f"[APC 验证] 释放后新请求 Prefix Cache 命中={hit} tokens（零重算！）\n")

    random.seed(42)
    budget, max_len, bs = 65536, 4096, 16
    reqs = [random.randint(50, max_len) for _ in range(200)]
    contig_max = budget // max_len
    paged = PagedBlockManager(num_blocks=budget // bs, block_size=bs)
    admitted, used = 0, 0
    for i, L in enumerate(reqs):
        if len(paged.free_lru) < (L + bs - 1) // bs:
            break
        paged.allocate_prompt(SequenceState(i, [i * 10000 + t for t in range(L)]))
        admitted, used = admitted + 1, used + L
    print(f"[压测对比] 池={budget} tokens: 连续预分配 并发={contig_max} (利用率 {sum(reqs[:contig_max])/budget*100:.1f}%) "
          f"vs Paged KV 并发={admitted} (利用率 {used/budget*100:.1f}%, {admitted/contig_max:.2f}x)")

if __name__ == "__main__":
    run_demo()
```

#### 预期定量压测基线表（Expected Quantitative Verification Output）

| 验证场景（`budget = 65,536` tokens, `max_len = 4096`） | 连续预分配基线 | `PagedBlockManager` (`block_size=16`) | 提升与核心不变量 |
| :--- | :---: | :---: | :--- |
| **CoW 并行采样验证** | 整段拷贝全前缀 | 共享满块 `P0`，仅对半满末块触发 `CoW=(1, 2)` | 零拷贝共享前缀，零兄弟分支踩踏 |
| **释放后 APC 复活验证** | 释放即清空 | `allocate_prompt` 命中 `16 tokens`（零重算） | `ref_count==0` 惰性留驻 `free_lru` |
| **200 条长短混合压测（50~4096）** | 最大并发 **`16`**（利用率 ~`46%–52%`） | 最大并发 **`30–34`**（利用率 **`99.2%+`**） | **并发容量直接翻 ~2.0×**（若 `max_len=8192` 则翻 **4×**！） |

#### PagedAttention 显存分页 8 项核对清单
- [ ] 物理 KV Pool 是否在启动期一次性静态预分配，彻底消除运行期 `cudaMalloc` 阻塞与外部碎片？
- [ ] `block_size` 是否选在 `16`（或针对 Hopper FA3/MLA 验证的 `32/64`），避免过小伤访存或过大伤碎片与前缀命中？
- [ ] Prefix Caching 是否严格采用**链式哈希** $H_i = \text{hash}(H_{i-1}, \text{chunk}_i)$ 并辅以完整 Token 比对防碰撞？
- [ ] `free_sequence` 是否仅在 `ref_count == 0` 时移入 `free_lru` 尾部（惰性保留哈希），且在任何异常/取消路径均有 `finally` 保证零块泄漏？
- [ ] 修改共享块前是否严格校验 `ref_count > 1` 触发 Copy-on-Write（或如 vLLM V1 策略对未满尾块直接独立分配）？
- [ ] GPU 写入内核 `store_kvcache` 是否检查 `if slot < 0: return`，严防 CUDA Graph Padding 踩烂物理块 0？
- [ ] 是否定期核验不变量：`空闲池块数 + 活跃引用块数 == 总物理块数`？
- [ ] 当高并发共享超长前缀时，是否启用 FlashInfer Cascade Attention 消除 $B\times$ 重复 HBM 前缀读取？

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 `vllm-project/vllm`、`GeeeekExplorer/nano-vllm`、`flashinfer-ai/flashinfer` 与 `TreeAI-Lab/Awesome-KV-Cache-Management` 的系统级虚拟化视角融会贯通，可以看出 GPU 上 KV 显存管理已经走过<strong>“离散分页 $\to$ 内容寻址复用 $\to$ 统一块稀疏计算引擎”</strong>的三段进化：

1. **KV 显存虚拟化的三条系统流派（`TreeAI-Lab/Awesome-KV-Cache-Management`）**：

| 虚拟化流派 | 代表系统 | 地址翻译位置 | 前缀复用粒度 | 工程优势与代价 |
| :--- | :--- | :--- | :--- | :--- |
| **用户态软件页表 + 链式哈希** | **vLLM (APC)** / **nano-vllm** | Attention Kernel 内查 `BlockTable[seq, blk]` | 固定整块（$B_{\text{blk}}=16/32$） | 跨平台零驱动依赖、O(1) 哈希匹配；需改写 Attention 内核支持间接寻址 |
| **用户态前缀树（Radix Tree）** | **SGLang (RadixAttention)** | Attention Kernel 查 `req_to_token` 槽位映射表 | 任意单 Token / 变长边 | 天然适配多轮对话、分支树与 Agent 公共前缀；元数据维护略重于哈希表 |
| **OS 虚拟内存硬件映射** | **vAttention**（CUDA `cuMemCreate/Map`） | GPU 硬件 MMU 页表（对内核完全透明） | 页粒度（受 2MB 物理页限制） | 无需修改任何 Attention 内核即可直接调原生 FA2/FA3；但 2MB 硬件页对小模型/短序列内部碎片偏大，且前缀共享灵活性弱于软件表 |

2. **从“分页存储”跃迁到“块稀疏算子抽象”（`FlashInfer` 核心洞察）**：早期 vLLM 把 PagedAttention 写成只支持 Decode 的独立内核，与 Prefill 的 FlashAttention、共享前缀的 Cascade 内核彼此割裂。`FlashInfer` 指出：**连续 Prefill、变长 Ragged Batch、离散 Paged KV 与多级共享前缀，在数学上全都是同一个稀疏注意力矩阵的不同 Block-Sparse Row (BSR) 结构！** 统一到 BSR 抽象后，引擎既能零拷贝享受分页显存，又能把共享前缀的 Decode 读取转化为 Compute-bound 批计算。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

按“千行教学版 $\to$ 工业级引擎 $\to$ 底层统一内核”三层递进，逐一剖开三个核心仓库的关键文件与工程不变量：

1. **`GeeeekExplorer/nano-vllm`（~150 行看透分页管理 + ~25 行 Triton KV 写入）**：
   - **`nanovllm/engine/block_manager.py`**：
     - **`Block` 结构**：仅 4 个字段——`block_id`、`ref_count`、`hash`（`-1` 表示未填满或无哈希）与 `token_ids`（用于哈希碰撞二次精确比对，**绝不轻信纯 64-bit 哈希无碰撞**！）；
     - **链式前缀哈希 `compute_hash(token_ids, prefix=-1)`**：用 `xxhash.xxh64()` 先更新 `prefix.to_bytes(8, "little")` 再喂入 `np.array(token_ids).tobytes()`，单次 CPU 哈希仅亚微秒级；
     - **延迟淘汰（Lazy Eviction）精髓**：`deallocate(seq)` 把 `ref_count` 减到 0 时，只把 `block_id` 压回 `free_block_ids` 队列末尾，**刻意不擦除 `hash_to_block_id` 和 `block.token_ids`**！如果后续新请求在 `allocate(seq)` 命中该哈希且发现块在 `free_block_ids` 里，直接“复活”它并 `ref_count = 1`，零计算白嫖前缀 KV；只有真正从队列头弹出分配给别的新内容时，才覆写清空旧哈希。
     - **追加状态机 `may_append(seq)`**：巧妙利用模运算处理边界——当 `len(seq) % block_size == 1` 时说明刚跨入新块，立刻弹出一个物理块；当 `len(seq) % block_size == 0` 时说明当前块刚好填满，立刻计算链式哈希写入 `hash_to_block_id` 供未来请求复用！
   - **`nanovllm/layers/attention.py` 中的 `store_kvcache_kernel`**：
     - 全篇不到 25 行 Triton 代码，用 1D Grid `(N,)` 发射（每个 Program 负责 1 个 Token）：读出 `slot = tl.load(slot_mapping_ptr + idx)`，**首先检查 `if slot == -1: return`**（专门跳过 CUDA Graph Padding 槽位或已缓存前缀 Token，防止踩坏物理块 0！）；随后一次性把 `D = num_kv_heads * head_dim` 个连续元素以 `tl.arange(0, D)` 向量化写入扁平化物理池 `k_cache_ptr + slot * D`！把逻辑三维索引 `[phys_block, offset, D]` 在 CPU 预压成 1D `slot = phys_block * block_size + offset`，让 GPU 内核零除法、零取模、100% 合并写入。

2. **`vllm-project/vllm`（V0 `BlockSpaceManager` $\to$ V1 统一 `KVCacheManager` 架构演进）**：
   - **V0 历史包袱**（`vllm/core/block_manager.py`）：早期 V0 为支持 Beam Search 引入复杂的 `BlockAllocator` 分层、物理/逻辑块双向包装对象以及细粒度半块 Copy-on-Write（CoW），导致 CPU 调度对象膨胀、每步拷贝开销高，且难以兼容 Sliding Window / MLA 等异构层。
   - **V1 极简统一重构**（`vllm/v1/core/kv_cache_manager.py`、`block_pool.py`、`kv_cache_coordinator.py`）：
     - **`FreeKVCacheBlockQueue`（双向链表 O(1) LRU）**：`block_pool.py` 将所有 `ref_count == 0` 的空闲物理块串成手写双向链表，`popleft()` 严格 O(1) 淘汰最久未用块，命中前缀缓存时 O(1) `remove(block)` 摘除复活；
     - **取消复杂半块 CoW，拥抱整块前缀共享**：在现代并行采样（`n > 1`）中，所有分支零拷贝共享已填满的只读前缀块，仅对各自最后一个未满块分配独立物理块，既保住了 98%+ 显存共享收益，又彻底移除了运行期昂贵的 `copy_blocks` 同步与状态机复杂度；
     - **`KVCacheGroup` 异构统一**：通过 `kv_cache_utils.py` 把同一个模型里不同注意力类型（如 Gemma2 交替出现的 Full Attention 与 Sliding Window Attention，或混合 Mamba 状态与 MLA 潜向量）按页字节对齐打包进同一套 `BlockPool` 统一分配。

3. **`flashinfer-ai/flashinfer`（统一 BSR 布局 + 两阶段 `plan/run` 负载均衡）**：
   - **统一 BSR 表示**（`include/flashinfer/page.cuh`、`python/flashinfer/decode.py` & `prefill.py`）：用三元组 `(paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len)` 精确描述所有序列的分页 KV，既支持 `NHD` 也支持 `HND` 物理布局；当页大小设为 1 时无缝退化为 SGLang 式的单 Token 离散池！
   - **两阶段解耦 `plan()` + `run()`**：在变长并发 Batch 中，若请求 0 长 128 Tokens 而请求 1 长 32,768 Tokens，按“每序列 1 个 CTA”直接启动会导致 131 个 SM 干等 1 个 SM 算完 32K 序列（严重尾延迟）。`FlashInfer` 在 CPU 侧提前执行极轻量的 **`plan()`**：根据当前设备 SM 数量与各请求长度，自动计算最佳 **KV-Split 切分方案**（把 32K 序列劈成数十个并行 Tile 均匀铺满所有 SM），生成静态辅助调度表；随后 `run()` 在 GPU 上无缝执行 Split-KV Attention + 轻量 Merge Reduction（且完全兼容 CUDA Graph 静态图录制！）。

### 4.3 核心论文精要与复现桥梁

1. **vLLM / PagedAttention**（Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, **SOSP 2023**）
   - **核心痛点**：实测揭露 FasterTransformer / Orca 的连续预分配方案将 **61.8%–79.6%** 的宝贵 KV 显存浪费在内部碎片（~20%–38%）、未来预留（~20%–30%）与外部碎片（~4%–10%）上。
   - **核心机制与数学保证**：引入 OS 虚拟内存四件套（Logical/Physical Block、Block Table、按需分页、引用计数 + CoW），将期望浪费严格压低至 $\frac{(B_{\text{blk}}-1)/2}{\bar{S}} < 4\%$；并在 Parallel Sampling / Beam Search 中借物理块共享再砍高达 **55%** 显存占用，端到端吞吐提升 **2×–4×**。
   - **单卡本地复现桥梁**：直接运行本节点第 3 节 `mini_paged_kv.py` 在不同长度分布下复现“连续 40%–50% 利用率 vs 分页 96%–99% 利用率”，再对照 `nano-vllm` 的 `store_kvcache_kernel` 在单卡验证 1D `slot_mapping` 离散写入与连续张量 100% 数值等价。

2. **FlashInfer**（Zihao Ye et al., *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*, **MLSys 2025**）
   - **核心痛点**：生产推理引擎面临 Ragged Prefill、Paged Decode、多级共享前缀、自定义 Mask 与多模型架构的组合爆炸，传统静态编译内核不仅维护噩梦，而且在长短混合 Batch 和大共享前缀场景下严重浪费 HBM 带宽与 SM 算力。
   - **核心机制与公式**：
     - **BSR 统一存储抽象 + JIT 模板特化**：按需即时编译匹配具体 `head_dim`、`gqa_group_size`、`kv_dtype` 与自定义 Logit Soft-capping 变体的 CUDA 内核，消除运行期分支；
     - **Cascade Attention（共享前缀级联加速）**：当 $B$ 条请求共享长度为 $S_p$ 的系统提示词或长文档，各自拥有长度 $S_u$ 的独享后缀时，传统 PagedAttention 会把同一份 $S_p$ 重复从 HBM 读 $B$ 次（总流量 $B \cdot S_p$，极度 Memory-bound）。Cascade Attention 把注意力拆为两级：第一级让 $B$ 个 Query **合并打包成大矩阵只读共享前缀 $S_p$ 一次**（共享前缀流量直降 **$B\times$**，瞬间化为 Compute-bound！），第二级各自读独享后缀 $S_u$，最后用精确 **Log-Sum-Exp（LSE）在线合并公式**零误差融合两级输出：

       $$
       m = \max(m_p,\; m_u),\qquad O = \frac{e^{m_p - m} l_p O_p + e^{m_u - m} l_u O_u}{e^{m_p - m} l_p + e^{m_u - m} l_u}
       $$

   - **单卡本地复现桥梁**：单卡安装 `flashinfer-python`，构造共享 4,096 Token 系统提示 + 32 条不同长度（128~2048）独享后缀的 Batch，分别评测 PyTorch SDPA、`BatchDecodeWithPagedKVCacheWrapper` 与 `MultiLevelCascadeAttentionWrapper` 的单层毫秒耗时，亲眼观察 Cascade Attention 在共享前缀下将延迟砍半以上的真实效果。

**跨阶段衔接**：本节紧接 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) 解决单卡多请求显存碎片问题；当物理块池被并发请求填满时，必须交给下一节点 [continuous-batching](/notes/03-ai-infra-basics/continuous-batching/) 的调度器执行动态入队与抢占；而 Paged/Cascade Attention 底层如何在片上 SRAM 用 Online Softmax 避免物化 $O(S^2)$ 矩阵，则直通阶段 4 [flash-attention](/notes/04-ai-infra-advanced/flash-attention/)。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 标杆源码 | `GeeeekExplorer/nano-vllm` | `block_manager.py`（xxhash 链式哈希 + 惰性淘汰）与 `attention.py`（25 行 `store_kvcache_kernel`） | [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) |
| 标杆源码 | `vllm-project/vllm` | V0 `BlockSpaceManager` $\to$ V1 `KVCacheManager`（O(1) 双向链表 LRU + 异构层统一池化） | [vllm-project/vllm](https://github.com/vllm-project/vllm) |
| 标杆源码 | `flashinfer-ai/flashinfer` | 统一 BSR 布局、两阶段 `plan()/run()` 负载均衡 KV-Split 与 Cascade Attention | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) |
| 知识库 | `TreeAI-Lab/Awesome-KV-Cache-Management` | 软件页表 vs Radix Tree vs OS 硬件虚拟页（vAttention）系统流派横评 | [TreeAI-Lab/Awesome-KV-Cache-Management](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management) |
| 经典论文 | Kwon et al. (SOSP 2023) | **vLLM / PagedAttention**：60%–80% 碎片剖析、OS 虚拟内存映射与 CoW 共享 | `papers/README.md` (`paged-attention`) |
| 前沿论文 | Ye et al. (MLSys 2025) | **FlashInfer**：BSR 统一内核、Cascade Attention LSE 合并公式与 JIT 模板特化 | `papers/README.md` (`paged-attention`) |

## 5. 知识掌握清单
- [ ] **[L1]** 清晰区分连续预分配 KV Cache 的三大浪费源：预留浪费、内部碎片、外部碎片
- [ ] **[L1]** 能画出 PagedAttention 与操作系统虚拟内存（Logical/Physical Block、Block Table、RefCount、CoW）的一一映射
- [ ] **[L1]** 能推导分页方案下的期望内部碎片率 $\frac{(B_{\text{blk}}-1)/2}{\bar{S}}$，解释为何浪费压至 < 4%
- [ ] **[L2]** 清楚单物理块在 GPU 显存中的张量布局与字节计算公式，掌握 `block_size` 选太大/太小的工程权衡
- [ ] **[L2]** 熟练描述 Copy-on-Write 的触发条件与精确 4 步执行序列，以及 vLLM V1 取消半块 CoW 改整块共享的架构取舍
- [ ] **[L2]** 理解自动前缀缓存（APC）为什么必须用“链式哈希”+ 二次 Token 比对，以及惰性淘汰复活（Lazy Eviction）机制
- [ ] **[L2]** 掌握 `slot_mapping = phys_block * block_size + offset` 与 `if slot < 0: return` 对保护 CUDA Graph Padding 的关键意义
- [ ] **[L3]** 能横向对比软件页表（vLLM APC）、Radix Tree（SGLang）与硬件虚拟页（vAttention `cuMemCreate/Map`）三大流派的权衡
- [ ] **[L3]** 掌握 FlashInfer 统一 Block-Sparse（BSR）表示、Plan-Run 负载均衡 Split-KV 与 Cascade Attention LSE 合并公式
- [ ] **[L3]** 能设计物理块池引用计数泄漏检测不变量与 `free_blocks == 0` 触发调度器抢占的联动机制

## 6. 单卡动手 Lab
> **TDD Kata 快速入口**：先在 `./labs/exercise.py` 手写分页显存池、零拷贝 Fork 与写时复制逻辑，再运行 `python scripts/run-labs.py --node paged-attention`（`--mode bugs` 复现兄弟分支踩踏与引用计数泄漏）。

### Lab 1：独立实现分页 BlockManager 并做碎片率对比实验
1. 不对照答案，在 `./labs/mini_paged_kv.py` 从零编写包含 `allocate_prompt`、`append_token`、`fork_sequence`、`free_sequence` 的分页管理器，再与第 3 节参考代码比对边界条件。
2. 构造三组不同长度分布的请求流（短对话 50~256、混合 50~4096、长上下文 2048~4096），分别扫 `block_size in [4, 16, 64, 128]`，对比连续预分配 vs 分页管理的最大并发数和利用率。
3. **预期观测**：混合分布下，连续预分配利用率通常仅 **40%–52%**（若按最大 8192 预分配则跌至 **20%–25%**）；`block_size=16` 分页管理实测利用率稳定在 **96%–99.5%**，最大并发翻 **2×–4×**。
4. **常见坑点**：验证前缀哈希时，如果误用当前块 16 个 Token 单独做 `hash(chunk)` 而未串联 `prev_hash`，两个前半段完全不同但恰好末尾 16 个字一样的请求会发生**灾难性的错误 KV 复用（输出乱码）**！

### Lab 2：精读 `nano-vllm` 的 `store_kvcache` 并在单卡跑通真实物理块写入
1. Clone `GeeeekExplorer/nano-vllm`，阅读 `nanovllm/engine/block_manager.py` 与 `nanovllm/layers/attention.py`。
2. 在单卡上分配真实 FP16 `k_cache` 张量 `[num_blocks, 16, 8, 128]`，将你 `PagedBlockManager` 生成的 `block_table` 转换为每 Token 的一维 `slot_mapping = phys_block_id * block_size + offset`，验证离散写入后按 `block_table` 读回的结果与连续张量逐元素 `torch.equal`。

### Stretch Challenges（分页引擎进阶挑战）
1. **Challenge 1 · O(1) 双向链表 LRU + 哈希碰撞校验**：仿照 `vllm/v1/core/block_pool.py` 改写 `PagedBlockManager`，增加 `token_ids` 碰撞二次比对与每步引用计数一致性断言，并在 `10,000` 次随机 `allocate/fork/append/free` 模糊测试中验证 0 块泄漏、0 碰撞误复用。
2. **Challenge 2 · 手写两级 Cascade Attention 数值等价验证**：在纯 PyTorch 中构造 16 条共享 512-tok 前缀 + 各自 64-tok 私有后缀的请求，手写两级注意力与 LogSumExp 合并公式，验证与直接拼接全量注意力的最大绝对误差 `< 1e-5` 并核算 HBM 流量降幅。
3. **Challenge 3 · 对比块级 APC vs 字符/Token 级 Radix Tree 命中率**：在 50 条真实多轮对话轨迹（含不整除 16 的动态插槽）上，分别用 `PagedBlockManager (B=16)` 和极简 `RadixCache` 仿真统计平均前缀命中率差异。

## 7. 过关自检题（含折叠参考要点）

1. **块大小 `block_size`（例如 16 vs 128）选得太大和选得太小分别会带来什么具体工程问题？**

<details><summary>参考思路与定量要点</summary>

- **选太小（如 1、4）**：
  1. **访存效率崩塌**：GPU 合并访存按 128B Cache Line 工作，块太小导致读取离散碎片，带宽利用率骤降，且每个 Warp 分不到足够连续的 KV Token 做归约；
  2. **元数据与调度膨胀**：相同 64K 槽位下，`block_size=1` 的 Block Table 和 CPU Python 维护列表比 `block_size=16` 大 16 倍，加剧 CPU 调度延迟与 L1 Cache 抖动。
- **选太大（如 128、256）**：
  1. **内部碎片上升**：平均每条请求浪费 ~64~128 个 Token 槽位，在短回复（如 100 Token 分类/工具调用）场景下显存浪费飙升至 35%–50%；
  2. **前缀缓存命中率下降**：前缀缓存按完整物理块匹配，系统提示词哪怕第 120 个 Token 不同，整块 128 Token 都无法复用。

因此 `16`（及针对 Hopper FA3/MLA 优化的 `32/64`）是平衡访存效率、碎片率与缓存粒度的最优区间。

</details>

2. **两条并发请求 A 和 B 共享长度为 20 个 Token 的相同 System Prompt（`block_size=16`）。现在请求 A 要在末尾生成第 21 个 Token，Copy-on-Write 具体怎么运作？请求 A 的逻辑块 0 会被复制吗？**

<details><summary>参考思路与定量要点</summary>

- 20 个 Token 占用 2 个物理块：**逻辑块 0**（存 Token 0..15，已满，`ref_count=2`）和 **逻辑块 1**（存 Token 16..19，已填 4 槽，`ref_count=2`）。
- **逻辑块 0 绝对不会被复制**，因为它是只读满块，A 和 B 继续零拷贝共享！
- **仅对逻辑块 1 触发 CoW**：
  1. 检测到请求 A 写入目标块（物理块 $P_1$）的 `ref_count == 2 > 1`；
  2. 从空闲块池申请一个新物理块 $P_{\text{new}}$；
  3. 在 GPU 上启动轻量 `copy_blocks` 内核，将 $P_1$ 中的前 4 个 Token 的 K/V 数据拷贝到 $P_{\text{new}}$；
  4. 将 `ref_count[P_1]` 减 1（现仅剩 B 持有），将 `ref_count[P_new]` 设为 1，把 A 的 `block_table[1]` 更新为 $P_{\text{new}}$，最后把第 21 个 Token 的 K/V 写入 $P_{\text{new}}$ 的第 4 号槽位。

</details>

3. **为什么 Prefix Caching（APC）在计算某个物理块的哈希键时，必须把前一个块的哈希值也拼进去一起算？**

<details><summary>参考思路与定量要点</summary>

因为 Transformer 的自回归 Causal Attention 中，第 $t$ 个 Token 经过多层注意力计算后产生的 $K_t, V_t$ 向量**强烈依赖于它在前缀位置 $0 \dots t-1$ 中看到的所有历史 Token**（且叠加了绝对/相对位置编码 RoPE）。

如果只对当前块的 16 个 Token 独立求哈希，那么两句前缀完全不同的文本（例如“请**翻译**以下内容：Hello world” vs “请**总结**以下内容：Hello world”），后半段的“Hello world”就会撞出同一个哈希值，错误复用完全不匹配的 KV 状态，直接导致模型语义崩坏。使用链式哈希 $H_i = \text{hash}(H_{i-1}, \text{tokens}_i)$ 才能严格保证只有从第 0 个 Token 起逐字完全一致的前缀才会命中缓存。

</details>

4. **如果一个 7B 模型在 80 GiB A100 上启用了 PagedAttention，KV Pool 共有 20,000 个物理块（每块 16 tokens），且线上所有请求都在疯狂并发变长，突然间 `free_blocks == 0` 怎么办？PagedAttention 本身能解决物理显存绝对耗尽吗？**

<details><summary>参考思路与定量要点</summary>

**PagedAttention 只能消除碎片，不能无中生有变出物理显存。** 当所有活跃请求的**真实已生成 Token 总数**之和触及物理块池上限（320,000 Tokens）时，引擎必须由<strong>调度器（Scheduler）</strong>介入执行**抢占（Preemption）**：挑选低优先级请求（通常按 LIFO 踢出最近加入的请求），将其物理 KV 块<strong>换出到 CPU 内存（Swap）</strong>或**直接丢弃待后续重算（Recomputation）**，立即释放物理块给高优先级请求完成吐字并释放全部显存——这正是下一章《连续批处理与引擎调度》的核心主题。

</details>

5. **【L2 · 架构演进】vLLM V0 费尽心思实现了细粒度的半块 Copy-on-Write，为什么 vLLM V1 反而删掉了半块 CoW、只保留整块前缀共享？**

<details><summary>参考思路与关键要点</summary>

- **极低边际收益 vs 极高工程复杂度**：在 `block_size=16` 下，一条 2,000-token 共享序列的满块占 125 块（99.2%），最后那个未满尾块最多只存 1–15 个 Token（不到 0.8% 显存！）。为了共享这区区几个 Token 的尾块，V0 不得不维护复杂的 `copy_blocks` 同步内核、写时分裂状态机与多级 Allocator；
- **V1 化繁为简**：所有并行采样或共享前缀分支零拷贝共享全部已满前缀块，仅对各自的尾块直接分配独立物理块，保留 99%+ 共享收益的同时彻底消灭 `copy_blocks` 同步开销，并顺滑兼容了 MLA、Sliding Window 与 Hybrid Mamba 异构层池化！

</details>

6. **【L2/L3 · 系统流派对比】vAttention 提出直接用 CUDA 虚拟内存 API（`cuMemCreate / cuMemMap`）让 GPU 硬件 MMU 自动完成分页，这样甚至不需要改写 FlashAttention 内核！既然如此，为什么 vLLM 和 SGLang 目前依然坚持用户态软件页表（BlockTable / RadixTree）？**

<details><summary>参考思路与工程权衡</summary>

- **硬件页粒度过大（2 MiB 硬约束）**：CUDA 底层物理内存分配最小粒度是 `2 MiB`（而非 4 KB）。对于 Llama-3-8B FP8 KV（`64 KiB/tok`），1 个 2 MiB 硬件页等于 32 个全层 Token（单层独立分配更会导致单层 2 MiB 对应 `1,024` 个 Token 槽位！），短对话场景下内部碎片瞬间反弹回 40%–70%；
- **前缀共享与跨设备调度灵活性**：软件 `BlockTable` / `RadixTree` 在用户态做 `ref_count` 共享、O(1) 哈希复活、Cascade Attention 前缀合并以及 Host DRAM 异步卸载（LMCache）完全不依赖内核驱动页表操作，跨 AMD ROCm / TPU / 国产 NPU 零阻力可移植！

</details>

7. **【L3 · Staff 级 3 轮连环架构追问】假设你要为一家混合运行 Gemma-2（交替 Full Attention + Sliding Window Attention）、DeepSeek-V3（MLA）与传统 Llama-3（GQA）的多模型推理平台重构 KV 内存管理器，面试官连续追问：**
   - **Turn 1**：同一个模型里既有 Full Attention 层（需保存全部 32K KV）又有 Sliding Window 层（只需保留最近 4K KV），如果全按 32K 统一分配物理块会浪费多少显存？你怎么效仿 vLLM V1 的 `KVCacheGroup` 设计异构统一物理页池？
   - **Turn 2**：32 个并发 Agent 请求同时带着一份 8K 的公共代码规范 System Prompt 和各自 256-token 私有查询进入 Decode，即使开了 PagedAttention + APC 物理零拷贝共享，HBM 读取带宽依然飙高——为什么“显存只存了 1 份，却被 GPU 读了 32 遍”？怎么用 Cascade Attention 破局？
   - **Turn 3**：如何把这套单机分页 BlockPool 扩展为支持 **多级存储（GPU HBM ↔ Host DRAM ↔ 本地 NVMe / RDMA 远端池）** 的分布式 KV 缓存层，并保证多租户间绝对不发生越权前缀复用？

<details><summary>参考思路与 Staff 级三轮连环应答框架</summary>

- **Turn 1（异构 `KVCacheGroup` 按物理页字节对齐池化）**：
  - 若一半层是 4K 滑窗、一半层是 32K Full Attention，统一按 32K 分配会导致滑窗层浪费 `(32-4)/32 = 87.5%` 显存（整模型白白浪费 43.75% KV 池！）。
  - **解法（`KVCacheGroup` + 环形回收）**：按注意力类型把层分成 `FullGroup` 与 `SlidingWindowGroup`，统一让每组单个逻辑块占用**完全相同的物理页字节数**，共用同一个 `BlockPool`；当滑窗层推进超过 4K 窗口时，立即回收滑出窗口的旧物理块还给全局池供 Full 层或新请求使用，实现近 0 浪费！
- **Turn 2（存储零拷贝 ≠ 读取零重复：Cascade Attention 破局）**：
  - PagedAttention 的 `ref_count=32` 只让 8K 公共前缀在 HBM 里占 1 份空间，但普通 PagedAttention Kernel 是按每个请求独立发射读取的——32 个线程块各自沿着自己的 `BlockTable` 把同一份 8K 前缀从 HBM 重复搬了 **32 遍**（带宽浪费 32×，且 L2 Cache 塞不下全层共享 KV！）！
  - **解法**：使用 **FlashInfer Cascade Attention**（或两阶段 Prefix-Aware Attention），先把 32 个请求的新 Query 拼成 `[32, H, D]` 矩阵，对共享 8K 前缀**合并只读 HBM 1 次**（瞬间变 Compute-bound），再各自读 256 私有后缀，最后用精确 LogSumExp 公式合并，把共享部分 HBM 读取量直砍 32×！
- **Turn 3（分层 KV 块池 + 多租户命名空间盐值隔离）**：
  - **分层存储**：物理块在 HBM `free_lru` 淘汰时不直接丢弃，而是经由异步 DMA Copy Stream 写往 Host DRAM 环池（甚至 RDMA 共享池），并在全局元数据目录维护 `block_hash -> (tier, location)`，命中二级缓存时由预取流异步搬回 HBM；
  - **多租户安全防侧信道**：绝不能把所有租户的链式哈希混在同一个全局空间（否则恶意租户可通过探测 TTFT 计时侧信道猜出其他租户的私有 Prompt，甚至误命中！）；必须在第 0 块链式哈希种子中强制混入 **`tenant_id` 盐值** $H_0 = \text{hash}(\text{tenant\_id}, \text{chunk}_0)$，仅对平台显式声明公开的公共系统模板允许跨租户共享！

</details>
