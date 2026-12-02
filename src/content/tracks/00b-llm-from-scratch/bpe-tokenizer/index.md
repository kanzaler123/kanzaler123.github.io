---
id: bpe-tokenizer
title: BPE 分词器与词表原理
titleEn: BPE Tokenizer Internals
stage: 词元注意力层
stageEn: Tokens & Attention
stageOrder: 2
order: 1
prereqs: [linalg-prob-intuition]
crossPrereqs: []
status: todo
deliverable: 用纯 Python 实现 UTF-8 字节级 BPE 训练、按合并优先级编码与无损解码，并通过压缩率与跨字节单测
---

# BPE 分词器与词表原理

> **章节定位**：大语言模型根本不认识“字母”或“汉字”，它只吞吐**整数 ID 序列（Token IDs）**。分词器（Tokenizer）就是人类文本世界与神经网络矩阵世界之间的第一道翻译官，而<strong>字节级 BPE（Byte-Level Byte Pair Encoding）</strong>正是 GPT-2/4、Llama 3、Qwen 与 DeepSeek 的统一底座。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

想象你要给朋友发电报，但电报机只能传编号，而且**每多传一个编号就要多花一份算力钱（注意力的开销按长度平方 $O(T^2)$ 增长！）**：

1. **按单个字节传太啰嗦**：英语 `"transformer"` 有 11 个字节，中文 `"人工智能"` 在 UTF-8 里有 12 个字节。如果每 1 个字节当 1 个 Token，一篇千字短文就会膨胀到 3000+ Token，上下文窗口瞬间撑爆。
2. **按整个词建词典又会爆炸**：世界上有无数生僻词、代码变量名、拼写错误和中英混排，词典塞不下就会出现大量 `<UNK>`（未知词）直接丢失信息。
3. **BPE 的绝妙折中 = 像打字“常用短语缩写”一样反复打包高频组合**：
   - 先把全部 **256 个原始字节（`0~255`）** 放进底座词表——保证**世界上任何文字、代码、中文、Emoji 都能无损拆解，永远不会出现 `<UNK>`**；
   - 然后反复扫描语料：谁俩最常挨在一起出现，就把这一对打包成一个新编号（`256`, `257`, ...），直到达到目标词表大小！高频词（如 `" the"`, `"def "`）被压成 1 个 ID，罕见词则自动退回拆成若干子词或字节。

把下面 17 行纯 Python 玩具放进终端跑一下，亲眼看看一串重复文本如何被“一键打包压缩”：

```python
text = "abracadabra abracadabra"
ids = list(text.encode("utf-8"))  # 先变成 0~255 的字节整数
print(f"原始字节长度={len(ids)}: {ids[:12]} ...")

# 做 3 轮最高频相邻字节对合并
vocab = {i: bytes([i]) for i in range(256)}
for step in range(3):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    best = max(counts, key=counts.get)
    new_id = 256 + step
    # 把 ids 中所有相邻的 best 替换成 new_id
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    ids = out
    vocab[new_id] = vocab[best[0]] + vocab[best[1]]
    print(f"第 {step+1} 轮合并 {best} -> {new_id} ({vocab[new_id]!r}) | 新长度={len(ids)}")
```

**本节只需先记住 3 个零门槛术语**：
- **Token（词元）与 Vocab Size（词表大小 $V$）**：文本切分后的最小整数单位及其总编号上限（常见范围 `32K` ~ `152K`）。
- **Byte-Level BPE（字节级 BPE）**：以 UTF-8 的 256 个字节作为底层字母表的 BPE 算法，天然做到全语种无损往返、零 `<UNK>`。
- **Merge Rank（合并优先级）**：训练时越早合并出来的高频组合优先级越高（ID 越小），推理编码时必须**严格按优先级从小到大合并**。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

Karpathy 在经典视频 *Let's build the GPT Tokenizer* 里一针见血：**LLM 一半以上的离奇翻车，锅都在 Tokenizer 身上**。不吃透分词底层，你在模型训练和 Agent 工程里会反复踩进四个大坑：

1. **为什么模型算不清 `"strawberry"` 有几个 `r`、做不好多位数加减法？** 因为 BPE 把 `"strawberry"` 切成 `["str", "aw", "berry"]`，把 `"123456"` 切成 `["123", "456"]` 或 `["12", "345", "6"]`——模型看到的是一整块“预打包积木”，根本没逐个看到单个字符！
2. **中英压缩率（Bytes / Token）直接决定你的推理账单与有效上下文**：如果一个词表中文语料极少，1 个汉字（3 字节 UTF-8）甚至会被拆成 2~3 个零散字节 Token！同一段中文在中文优化词表（如 Qwen/DeepSeek）下只需 500 Token，在老式英文词表下却要吃掉 1500 Token——**KV-Cache 显存翻 3 倍、Attention 算力翻 9 倍、TTFT 延迟暴涨**！
3. **跨 Token 边界解码炸出 `UnicodeDecodeError`**：一个汉字或 Emoji（如 `"🚀"` 占 4 字节 UTF-8）在词表不足时会被拆进 2 个甚至 4 个相邻 Token 中。如果做流式输出（SSE）时傻傻地对单个 Token 调用 `vocab[id].decode('utf-8')`，会当场崩溃！必须先拼接完整字节流或使用增量 UTF-8 解码器。
4. **编码顺序写错导致“压缩率腰斩”**：编码阶段如果偷懒从左到右遇到能合并的就立刻合并，而不是每次挑<strong>训练时最早学到的（Merge Rank 最小）</strong>相邻对，模型看到的 Token 切分就会与训练分布严重错位，直接拉垮生成质量！

```mermaid
flowchart LR
    RAW["原始 Unicode 字符串<br/>'LLM 从零实现 🚀'"] --> UTF8["UTF-8 编码<br/>原始字节序列 0..255"]
    UTF8 --> PRE["正则预分词 (生产级)<br/>防止跨标点/空格乱合并"]
    PRE --> MERGE["按 Merge Rank 迭代合并<br/>min_rank pair -> new_id"]
    MERGE --> IDS["Token IDs<br/>[1520, 409, 256, ...]"]
    IDS --> EMB["查表 Embedding 矩阵<br/>shape: (V, d_model)"]
    IDS -. "Decode: 先拼接全部 bytes<br/>再统一 UTF-8 解码" .-> OUT["无损还原原始字符串"]
```

## 2. 核心原理深挖

### 2.1 BPE 训练（Pair Merge）形式化算法

设基础字节字母表为 $\mathcal{V}_0 = \{0, 1, \dots, 255\}$（每个元素对应单字节 `bytes([b])`），目标词表大小为 $V \ge 256$。给定语料转换后的整数序列 $S^{(0)}$：

对于第 $t = 0, 1, \dots, V - 257$ 轮迭代：
1. **统计相邻对频次**：

$$
c^{(t)}(u, v) = \sum_{i=0}^{|S^{(t)}|-2} \mathbf{1}\!\left[S^{(t)}_i = u \;\wedge\; S^{(t)}_{i+1} = v\right]
$$

2. **选取最高频相邻对**（频次相同时按确定性规则破平局，例如词典序最小或最大字节对）：

$$
(u^*, v^*) = \arg\max_{(u, v)} c^{(t)}(u, v)
$$

3. **分配新词元并原地替换**：分配新 ID $w_t = 256 + t$，记录合并规则 $\text{merges}[(u^*, v^*)] = w_t$，词表字节映射拼接为：

$$
\text{vocab}[w_t] = \text{vocab}[u^*] \mathbin{\Vert} \text{vocab}[v^*]
$$

然后对序列 $S^{(t)}$ 从左到右做非重叠贪心替换（注意连续相同元素如 `[5, 5, 5]` 合并 `(5, 5)` 时只能产出 `[w_t, 5]`，而 `[5, 5, 5, 5]` 产出 `[w_t, w_t]`），得到更短的序列 $S^{(t+1)}$。

### 2.2 BPE 推理编码（Encode）的优先级铁律

推理时输入一段新文本，转为初始字节 ID 列表 $S$ 后，每一步扫描当前序列所有相邻对集合 $\mathcal{P}(S) = \{(S_i, S_{i+1})\}$，选出<strong>在 `merges` 字典中优先级数值最小（即训练时最早合并）</strong>的配对：

$$
p^* = \arg\min_{p \in \mathcal{P}(S)} \text{rank}(p), \qquad \text{rank}(p) = \begin{cases} \text{merges}[p] & p \in \text{merges} \\ +\infty & \text{otherwise} \end{cases}
$$

若 $\text{rank}(p^*) = +\infty$ 则终止返回 $S$；否则执行 `S = merge_pair(S, p^*, merges[p^*])` 并继续下一轮。

**为什么不能直接从左到右合并？** 假设训练学到顺序是：① `(b, c) -> 256`，② `(a, b) -> 257`，③ `(a, 256) -> 258`。输入 `"abc"` 时：
- 严格按最小 Rank：先合 `(b, c)` 得 `[a, 256]`，再合 `(a, 256)` 得 `[258]`（1 个完整 Token！）；
- 错误从左到右：先合了排名靠后的 `(a, b)` 得 `[257, c]`，卡死成 2 个碎片 Token！

### 2.3 词表大小 $V$ 的系统权衡公式

词表大小 $V$ 绝不是“越大越好”，它在**模型参数显存**与**序列长度压缩率**之间做精妙权衡：

- **压缩收益（Bytes/Token）**：记压缩比 $\rho = \frac{\text{UTF-8 总字节数}}{\text{编码后 Token 总数}}$。$\rho$ 越大，相同文本生成的 Token 数 $T$ 越少，Self-Attention 的 $O(T^2)$ 算力与 KV-Cache 的 $O(T)$ 显存同时骤降。
- **嵌入与输出头代价**：Token Embedding 矩阵 $E \in \mathbb{R}^{V \times d}$ 与输出投影头 $W_{\text{lm}} \in \mathbb{R}^{d \times V}$ 的参数量与 $V$ 成正比。当模型很小（如 $d = 512$）而词表极大（如 $V = 152000$）时，光是词表矩阵就占掉 78M 参数（可能超过整个 Transformer 主体！），且输出层 Softmax 计算量 $2 B T d V$ 会成为训练瓶颈。
- **工程共识**：小模型（100M–1B）常用 `32K–50K` 词表（如 GPT-2 `50257`、Llama 2 `32000`）；现代多语种大模型（7B–70B+）普遍扩至 `128K–152K`（如 Llama 3 `128256`、Qwen 2.5 `151936`）以大幅优化中文与代码压缩率，并特意将 $V$ 对齐为 `64` 或 `128` 的整数倍以吃满 GPU Tensor Core！

### 2.4 预分词（Pre-tokenization）与特殊词元（Special Tokens）

生产级 BPE（GPT-2/4、Llama 3、CS336）不会把整篇文章当一长串字节无脑合并，否则 `"dog."`、`"dog!"`、`"dog?"` 会把标点吃进词尾产生大量重复冗余 Token。工程上会先用正则（如 GPT-4 的 `cl100k_base` / `o200k_base` 模式）把文本切成单词/数字/标点片段，**禁止合并跨越预分词边界**；同时在词表末尾保留 `<|endoftext|>`、`<|im_start|>`、`<|im_end|>` 等特殊控制 Token，它们必须**先于普通 BPE 逻辑单独切分匹配**，绝不被拆碎。

## 3. 工程实战与最小可运行代码

下面是一段零依赖、纯 Python 可直接运行的完整字节级 BPE 演示，训练于中英混合语料，并验证对未见过的 Emoji 和汉字依然实现 100% 无损往返：

```python
from collections import Counter


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class MiniByteBPE:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        ids = list(text.encode("utf-8"))
        for new_id in range(256, vocab_size):
            if len(ids) < 2:
                break
            stats = Counter(zip(ids, ids[1:]))
            best = min(stats.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            ids = merge_pair(ids, best, new_id)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            ids = merge_pair(ids, best, self.merges[best])
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


if __name__ == "__main__":
    corpus = ("attention is all you need. 注意力机制从零实现。" * 20)
    tok = MiniByteBPE()
    tok.train(corpus, vocab_size=290)
    sample = "attention 注意力机制 🚀 未见汉字测试"
    encoded = tok.encode(sample)
    decoded = tok.decode(encoded)
    raw_bytes = len(sample.encode("utf-8"))
    print(f"raw_bytes={raw_bytes} -> tokens={len(encoded)} | ratio={raw_bytes/len(encoded):.2f} B/tok")
    print(f"roundtrip exact match: {decoded == sample} | decoded={decoded!r}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

| 标杆来源 | 核心实现与模块路径 | 你必须吸收的工程洞察 |
| :--- | :--- | :--- |
| **`stanford-cs336/assignment1-basics`** | 作业前半段全套要求从零实现 `train_bpe` 与 `Tokenizer`（含预分词、特殊 Token、增量索引加速） | 强调**训练性能瓶颈**：朴素 BPE 每轮全量重扫语料是 $O(N \cdot V)$；工程上先用预分词去重成 `{word_bytes: freq}` 计数表，并在合并时**局部增量更新受影响相邻对的堆/频次表**，训练速度提升数十倍！ |
| **`karpathy/nanochat` & `minbpe`** | `nanochat/tokenizer.py`（Rust `rustbpe` 训练 + `tiktoken` 极速推理）与教学仓库 `minbpe` | 清晰分离“离线训练（Rust/C++ 做全量统计）”与“在线推理（`tiktoken` 双数组/哈希快速编码）”，并展示了**对话模版特殊 Token**（`<|user_start|>`、`<|assistant_end|>`）如何无缝融入词表 |
| **`karpathy/nanoGPT`** | `data/*/prepare.py` 结合 `tiktoken` 离线编码成 `uint16` 内存映射文件 `train.bin` | 词表 `50257 < 65535` 恰好装进 `uint16`（每个 Token 仅占 2 字节而非 8 字节 `int64`），数据磁盘体积与 IO 带宽直接砍掉 4 倍；并主动将词表 padding 到 `50304`（64 的倍数）换取 Tensor Core 提速！ |
| **`rasbt/LLMs-from-scratch`** | 第 2 章从正则简单词表一路演进到 `<|unk|>`、`<|endoftext|>` 再到 `tiktoken` BPE 与滑动窗口 DataLoader | 直观说明为什么 `<|unk|>` 会破坏泛化能力，以及 Byte-Level BPE 如何让任意生僻组合词自动退化为子词拼接 |

## 5. 知识掌握清单
- [ ] 讲清字符级、词级、字节级 BPE 三种分词方案在词表大小、序列长度与 OOV（`<UNK>`）上的本质差异
- [ ] 能手工推演 BPE 训练的相邻对统计、非重叠替换（如 `[5,5,5]` 变 `[256,5]`）与词表字节拼接过程
- [ ] 理解为什么推理 `encode()` 必须按**最小 Merge Rank 优先**而不是从左到右贪心合并
- [ ] 理解为什么 `decode()` 必须先拼接全部 Token 字节再统一执行 UTF-8 解码，防止多字节中文/Emoji 跨边界报错
- [ ] 知道词表大小 $V$ 对 Embedding/LM-Head 参数量、中文压缩比（Bytes/Token）以及 GPU 64 倍数对齐的工程影响
- [ ] 了解生产级 BPE 为何引入正则预分词（Pre-tokenization）与特殊控制 Token（Special Tokens）
- [ ] 完成 `./labs/exercise.py` 中的 `ByteLevelBPE` 并通过全部 5 项单测及故障演练

## 6. 红灯驱动动手 Kata
本节点实验室位于 `./labs/`，纯 Python 标准库实现（**Tier 0 CPU，零外部下载**）：

1. **先看红灯**：运行 `python scripts/run-labs.py --node bpe-tokenizer --no-record`，确认 5 项单测处于 `[TODO]` 红灯状态。
2. **动手填空**：打开 `./labs/exercise.py`，实现：
   - `get_pair_stats(ids)`：统计所有相邻二元组 `(ids[i], ids[i+1])` 的出现频次
   - `merge_pair(ids, pair, new_id)`：从左到右非重叠替换相邻对
   - `ByteLevelBPE.train(text, vocab_size)`：从 256 基础字节出发执行确定性高频合并
   - `ByteLevelBPE.encode(text)`：按训练最小 Merge Rank 迭代合并
   - `ByteLevelBPE.decode(ids)`：先拼接字节再统一 UTF-8 解码
3. **转绿验收**：运行 `python scripts/run-labs.py --node bpe-tokenizer`，确认 5/5 测试全绿（覆盖重叠替换、压缩率、中英+Emoji 无损往返、严格合并优先级顺序）。
4. **故障注入演练**：运行 `python scripts/run-labs.py --node bpe-tokenizer --mode bugs --no-record`，直观对比错误合并顺序与逐 Token 解码 UTF-8 崩溃。

## 7. 过关自检题（含折叠参考要点）

1. **输入序列为 `[5, 5, 5]`，待合并配对是 `(5, 5) -> 256`，正确结果是 `[256, 5]` 还是 `[256, 256]`？如果实现时忘了 `i += 2` 会怎样？**

<details>
<summary>参考思路与关键要点</summary>

- 正确结果是 **`[256, 5]`**（左到右非重叠合并）：索引 0 和 1 合并成 `256` 后，游标必须跳 2 步到索引 2，剩下的单个 `5` 无法凑对原样保留。
- 如果误写成 `i += 1`，索引 1 会被重复消费两次产出错误的 `[256, 256]`，解码后原字节数量凭空多出一个，彻底破坏无损往返性！

</details>

2. **为什么很多开源模型（如 `nanoGPT`）宁愿把原本 `50257` 的 GPT-2 词表人为填充（pad）到 `50304`？这白白多出的 47 行参数不是浪费吗？**

<details>
<summary>参考思路与关键要点</summary>

- `50257` 是一个质数/非 2 的幂对齐数，而 GPU 的矩阵乘核心（Tensor Core）与 cuBLAS 核函数按 `64` 或 `128` 宽度分块计算。非对齐维度会触发慢速的边角处理内核（Tail Kernel），导致最后一层 `LM Head`（形状 `(B*T, d) @ (d, V)`）的算力利用率大幅下跌。
- 补齐到 `50304 = 786 * 64` 仅增加不到 `0.1%` 的显存，却往往能让整个训练端到端提速 **10%–25%**（Karpathy 在 nanoGPT 实测中的著名经典优化）。

</details>

3. **在 SSE 流式输出大语言模型回复时，服务端每生成一个 Token ID 就立刻推给前端，如果直接写 `vocab[token_id].decode("utf-8")` 为什么在输出中文或 Emoji 时会频频崩溃或出现 `` 乱码？应该怎么解决？**

<details>
<summary>参考思路与关键要点</summary>

- 一个汉字占 3 个 UTF-8 字节、一个 Emoji 占 4 个 UTF-8 字节。当该字符未整块进入词表时，模型会在连续 2~4 个 decode 步骤里分别吐出它的前半截和后半截字节。单独解码半个 UTF-8 字节序列必然触发 `UnicodeDecodeError`（或被 `errors="replace"` 替换成乱码 ``）。
- 正确工程做法：维护一个未完成字节缓冲区（或使用 Python 标准库 `codecs.getincrementaldecoder("utf-8")()`），仅当凑齐完整合法的 UTF-8 字符边界时才向上游推送文本增量。

</details>

4. **为什么同一个大语言模型在处理中文时的 API 费用和延迟，往往高度依赖于它分词器的训练语料配比？**

<details>
<summary>参考思路与关键要点</summary>

- BPE 只会优先把**分词器训练语料里高频出现的字节组合**合并进有限的词表槽位。如果语料中 95% 是英文，中文常见双字词甚至单字都抢不到词表名额，导致每个汉字需要 `2~3` 个 Token 表示（而在中文语料充分的词表里平均仅需 `0.6~0.8` 个 Token）。
- 这直接把同等语义的序列长度 $T$ 拉长了 `3×`：按 Token 计费的费用变为 `3×`，KV-Cache 显存变为 `3×`，长文本 Prefill 注意力计算量 $O(T^2)$ 更是飙升到 `9×`！

</details>
