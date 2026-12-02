---
id: computer-bits-mem
title: 二进制、浮点与存储延迟
titleEn: Bits, Floats & Latency
stage: 系统直觉层
stageEn: Systems Intuition
stageOrder: 2
order: 1
prereqs: [python-core-eng]
crossPrereqs: []
status: todo
deliverable: 拆解 IEEE-754 FP32/BF16 位布局，手算 7B 模型权重与 KV 显存，并建立 ns→ms 延迟直觉
---

# 二进制、浮点与存储延迟

> **章节定位**：为什么 7B 参数大模型用 BF16 要占 `14 GB` 显存，量化成 INT4 只要 `3.5 GB`？为什么 `0.1 + 0.2 != 0.3`？为什么现代大模型训练宁可用精度更低的 **BF16** 也不用 **FP16**？为什么 GPU 算得飞快却经常卡在“等数据搬过来”？这一节用最直白的位级账本和数量级直觉，帮你打通通往 AI Infra 的第一把物理标尺。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 生活类比：科学计数法的“有限小纸条” + 图书室取书耗时

- **浮点数（Float）就像一张字数固定上限的科学计数法小纸条**：纸条一共只有 32 个格（FP32）或 16 个格（FP16/BF16），其中 1 格写正负号，几格写“小数点往右/左挪几位”（指数，决定**能表示多大/多小的范围**），剩下格子写有效数字（尾数，决定**有多精确**）。纸条长度有限，所以像 $0.1 = 1/10$ 这种在二进制里无限循环的小数，只能被截断凑近——于是 `0.1 + 0.2` 露出了尾巴！
- **BF16 vs FP16 就像两把不同刻度的尺子**：FP16 把更多格子给了“毫米刻度”（尾数 10 位），但尺子总长度很短（最大只到 `65504`，一超过就爆成 `inf`）；BF16 牺牲了精细刻度（尾数只留 7 位），却保留了和 FP32 一样长的**量程**（高达 $3.4 \times 10^{38}$），大模型训练梯度再怎么飙升也不易爆掉。
- **存储延迟阶梯就像“拿书的物理距离”**：如果从 CPU 一级缓存（L1，`1 ns`）拿数据算 **1 秒**（伸手拿桌上的书），那去内存（RAM，`100 ns`）就像**走到隔壁房间（1 分 40 秒）**，去固态硬盘（NVMe SSD，`100 µs`）就像**飞到邻省取书（1 天多）**，而跨太平洋发一次网络请求（`100 ms`）就像**步行绕地球好几圈（3 年多）**！

### 极简可跑玩具（16 行纯 Python 亲手剖开 FP32 的 32 个比特）

```python
import struct

def show_fp32(x: float) -> None:
    bits = f"{struct.unpack('>I', struct.pack('>f', x))[0]:032b}"
    s, exp, mant = bits[0], bits[1:9], bits[9:]
    print(f"{x:>8} -> 符号={s} | 指数={exp} (2^{int(exp,2)-127:+d}) | 尾数=1.{mant[:10]}...")

for val in [1.0, -2.5, 0.1, 65504.0]:
    show_fp32(val)

print("0.1 + 0.2 == 0.3 ?", 0.1 + 0.2 == 0.3, "| 实际值:", repr(0.1 + 0.2))
# 一句话算清 7B 模型权重显存（GB）
for name, bytes_per_param in [("FP32", 4), ("BF16/FP16", 2), ("FP8/INT8", 1), ("INT4", 0.5)]:
    print(f"7B 参数 ({name:<9}) 仅权重占显存 ≈ {7e9 * bytes_per_param / 1e9:4.1f} GB")
```

### 记住这 3 个词

1. **位宽决定内存账本**：$1\text{ Byte} = 8\text{ bit}$；权重字节数 = $\text{参数量} \times \text{每参数字节数}$，这是估算显卡能不能塞下模型的第一公式。
2. **范围 vs 精度（Exponent vs Mantissa）**：指数位决定动态范围（防溢出 `inf`/下溢 `0`），尾数位决定有效数字精度；BF16 赢在**与 FP32 同指数位宽（8 bit）**。
3. **延迟（Latency）与带宽（Bandwidth）**：总传输耗时 = **首包延迟 + 数据量 / 带宽**；小数据怕延迟，大数据（如搬运 GB 级权重）怕带宽瓶颈。

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在 AI Infra 和 Agent Infra 中，几乎所有“显存爆了（OOM）”、“训练 Loss 变 `NaN`”、“推理卡成幻灯片”的底层根源，都直接归结为<strong>数据表示（Bits）与数据搬运（Memory Hierarchy）</strong>这两条物理定律：

1. **不会算字节账本，选卡与配参全凭猜**：不理解一个 BF16 参数占 `2 B`、一份 KV Cache 随序列长度线性暴涨，就会把 14 GB 的 7B 模型盲目塞进 12 GB 显卡，或者在开 32K 上下文时莫名其妙触发 `CUDA out of memory`。
2. **看不懂精度格式，训练直接发散或量化掉点**：用 FP16 训练时梯度动辄突破 `65504` 上限变成 `inf`/`NaN`；或者在累加百万个微小梯度时用低精度累加器，遭遇“大数吃小数（Swamping）”，模型训了一晚上 Loss 一动不动。
3. **没有数量级延迟直觉，优化全打在棉花上**：在内存/HBM 带宽（~1000 GB/s）和 PCIe 带宽（~32 GB/s）之间反复来回拷贝小张量，或在高频循环里每次读写磁盘/发同步 HTTP 请求，却还在一门心思优化几纳秒的 Python 算术表达式。

```mermaid
flowchart LR
    subgraph Hierarchy["存储层次：越近越快，越远越大（速度差 10^8 倍）"]
        REG["寄存器 / L1 Cache<br/>~0.5–1 ns · KB 级"]
        RAM["主存 DRAM / GPU HBM<br/>~50–100 ns · GB 级"]
        SSD["NVMe SSD 磁盘<br/>~50–150 µs · TB 级"]
        NET["跨机房网络 / API RTT<br/>~10–150 ms · 无限远端"]
    end

    REG <-->|"TB/s 级片上带宽"| RAM
    RAM <-->|"GB/s 级 PCIe/NVMe"| SSD
    SSD <-->|"MB/s–GB/s 级网络"| NET
```

---

## 2. 核心原理深挖

### 2.1 二进制、字节与字节序（Endianness）

- **比特（bit）与字节（Byte）**：1 Byte = 8 bits（可表示 `0 ~ 255` 共 256 种状态，常写成 2 位十六进制如 `0xFF`）。工程中要注意区分十进制 **GB**（$10^9$ B，硬盘/网络带宽常用）与二进制 **GiB**（$2^{30} = 1{,}073{,}741{,}824$ B，操作系统内存与 `nvidia-smi` 常用，两者相差约 `7.4%`）。
- **补码（Two's Complement）**：计算机用最高位带负权（$-2^{w-1}$）的方式表示有符号整数，使得加减法共用同一套硬件电路且只有唯一一个 `0`。8 位有符号整数 `INT8` 范围是 `[-128, 127]`。
- **字节序（Endianness）**：多字节整数在内存里的排列顺序。x86/ARM 绝大多数 CPU 与 NVIDIA GPU 默认采用 **小端序（Little-Endian，低位字节放低地址）**；而网络协议（TCP/IP）与本节示例的 `struct.pack(">I", ...)` 采用 **大端序（Big-Endian，高位在前，最方便人眼按位阅读）**。

### 2.2 AI 时代必背的 IEEE-754 与低比特浮点位布局

任意规范化 IEEE-754 浮点数的值由三段比特唯一决定：

$$
x = (-1)^S \times (1 + M) \times 2^{E - \text{Bias}}
$$

其中 $S$ 是符号位，$E$ 是无符号指数位（$\text{Bias} = 2^{e-1} - 1$），$M \in [0, 1)$ 是尾数小数部分。当 $E$ 全 `0` 时表示 `0` 或次正规数（Subnormal）；当 $E$ 全 `1` 时，尾数全 `0` 为 $\pm\infty$，尾数非 `0` 为 `NaN`。

| 格式 | 总位宽 | 符号 `S` | 指数 `E` (Bias) | 尾数 `M` | 最大有限值 | 机器精度 $\varepsilon$ | 典型 AI 用途 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FP32`** | 32 bit (4 B) | 1 | 8 (127) | 23 | $\approx 3.4 \times 10^{38}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ | 主权重（Master Weights）、累加器、Softmax/Norm |
| **`FP16`** | 16 bit (2 B) | 1 | 5 (15) | 10 | **`65,504`** | $2^{-10} \approx 9.77 \times 10^{-4}$ | 旧卡推理/需搭配 Loss Scaling 的混合精度训练 |
| **`BF16`** | 16 bit (2 B) | 1 | **8 (127)** | 7 | **$\approx 3.4 \times 10^{38}$** | $2^{-7} \approx 7.81 \times 10^{-3}$ | **现代大模型训练与推理默认标准**（直接截断/舍入 FP32 高 16 位） |
| **`FP8 (E4M3)`** | 8 bit (1 B) | 1 | 4 (7) | 3 | `448` | $2^{-3} = 0.125$ | H100/B200 前向推理与激活/权重矩阵乘 |
| **`FP8 (E5M2)`** | 8 bit (1 B) | 1 | 5 (15) | 2 | `57,344` | $2^{-2} = 0.25$ | 反向传播梯度（需更大动态范围） |
| **`INT8 / INT4`** | 8 / 4 bit | — | 分组 Scale | 8 / 4 | 依赖分组缩放因子 | — | 仅权重量化（W4A16/AWQ/GPTQ），大幅压缩显存与带宽 |

> **BF16 的优雅硬件巧思**：对比 `FP32 (1+8+23)` 与 `BF16 (1+8+7)`，前 16 位完全一致！把一个 FP32 转成 BF16，只需要对其低 16 位做一次 **最近偶数舍入（Round-to-Nearest-Even, RNE）** 后截断即可，硬件电路极简且零动态范围损失。

### 2.3 大模型显存第一性公式：权重 + KV Cache

刚接触大模型部署时，只要记住两条手算公式就能瞬间判断一张卡能不能跑：

$$
\text{Bytes}_{\text{weights}} = N_{\text{params}} \times b_{\text{elem}}, \qquad \text{Bytes}_{\text{KV}} = 2 \times L \times H_{\text{kv}} \times d_{\text{head}} \times T \times b_{\text{elem}}
$$

以一个常见 **Llama-3 / Qwen-2.5 8B** 级模型为例（$N \approx 8\times 10^9$，$L = 32$ 层，$H_{\text{kv}} = 8$ 个 GQA KV 头，$d_{\text{head}} = 128$，采用 `BF16` 即 $b_{\text{elem}} = 2\text{ B}$）：
- **静态权重显存**：$8 \times 10^9 \times 2\text{ B} = 16\text{ GB}$；
- **单条 4,096 Token 请求的 KV Cache**：$2 \times 32 \times 8 \times 128 \times 4096 \times 2\text{ B} = 536{,}870{,}912\text{ B} \approx 512\text{ MB}$；
- **如果同时并发 32 路 4K 请求**：KV Cache 本身就会吃掉 $32 \times 0.5\text{ GB} = 16\text{ GB}$，瞬间追平甚至超过模型权重本身！

### 2.4 每个工程师必背的延迟与带宽数量级（Latency Numbers）

记住下面这张“物理速度阶梯表”（改编自 Jeff Dean / Peter Norvig 经典数字并更新至现代 GPU 时代），能帮你一秒看穿性能瓶颈：

| 操作 / 硬件通道 | 典型延迟 (Latency) | 典型带宽 (Bandwidth) | 人类尺度类比（设 L1 = 1 秒） |
| :--- | :--- | :--- | :--- |
| CPU L1 Cache 命中 | `~1 ns` | `> 1 TB/s` | **1 秒**（拿手边笔） |
| CPU L2 Cache 命中 | `~4 ns` | `~500 GB/s` | **4 秒** |
| 主存 DRAM / GPU HBM 读取 | `~50–100 ns` | DDR5 `~80 GB/s` · HBM3 `~3.35 TB/s` | **~1.5 分钟** |
| CPU ↔ GPU PCIe 4.0 x16 拷贝 | `~10–20 µs` (Launch + 延迟) | `~25–32 GB/s` | **~5 小时** |
| NVMe SSD 随机读取 4 KB | `~50–150 µs` | `~5–7 GB/s` | **~1.5 天** |
| 同机房网络 RTT / 本地 API | `~0.5–2 ms` | `~1–100 Gbps` | **~1 周** |
| 跨地域 LLM API 首字延迟 (TTFT) | `~200–1500 ms` | 受网络与推理队列限制 | **~6 年 ~ 45 年** |

**传输总时间通用模型**：

$$
T_{\text{total}} = T_{\text{latency}} + \frac{\text{Size}_{\text{bytes}}}{\text{Bandwidth}_{\text{bytes/s}}}
$$

例如：把 `14 GB` 的 7B BF16 权重从内存经 `25 GB/s` PCIe 搬上显卡，仅传输就需要 $14 / 25 = 560\text{ ms}$；但在单卡 `900 GB/s` HBM 上每生成一个 Token 都要把全部 `14 GB` 权重读一遍，**理论单 Token 耗时下限**至少为 $14 / 900 \approx 15.6\text{ ms}$（即单路最高 $\approx 64\text{ tokens/s}$）——你看，哪怕还没写一行 CUDA，你已经算出大模型推理速度的物理天花板了！

---

## 3. 工程实战与最小可运行代码

下面这段零依赖脚本演示：（1）解剖任意浮点数的 IEEE-754 32 位比特结构；（2）模拟 BF16 最近偶数舍入并对比相对误差；（3）估算 8B 模型在不同精度下的显存占用与单 Token 带宽下限。保存为 `bits_and_mem_demo.py` 运行：

```python
"""零依赖比特解剖与大模型显存/带宽速算演示。"""
from __future__ import annotations

import struct


def fp32_to_bf16_rne(value: float) -> float:
    u32 = struct.unpack(">I", struct.pack(">f", float(value)))[0]
    if (u32 & 0x7FFFFFFF) >= 0x7F800000:  # Inf or NaN
        return float(value)
    lsb = (u32 >> 16) & 1
    rounded = (u32 + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", rounded))[0]


def main() -> None:
    print("=== 1. FP32 -> BF16 (RNE) 精度与范围对比 ===")
    for x in [1.0, 3.1415926, 65504.0, 1e20, 1.0001]:
        bf = fp32_to_bf16_rne(x)
        print(f"  orig={x:<12g} -> bf16={bf:<12g} | abs_err={abs(x - bf):.3e}")

    print("\n=== 2. 8B 模型单 Token HBM 读取下限估算 (RTX 4090 ~1008 GB/s) ===")
    params = 8_000_000_000
    hbm_gbps = 1008.0
    for dtype, bpe in [("fp32", 4.0), ("bf16", 2.0), ("fp8", 1.0), ("int4", 0.5)]:
        size_gb = params * bpe / 1e9
        min_tpot_ms = (size_gb / hbm_gbps) * 1000.0
        print(f"  {dtype:<4} | weights={size_gb:5.1f} GB | theoretical min TPOT={min_tpot_ms:5.2f} ms (~{1000/min_tpot_ms:5.1f} tok/s)")


if __name__ == "__main__":
    main()
```

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将经典教材 ***CS:APP*（第 1、2、6 章）**、**Jeff Dean 的系统延迟数字**、**Google Brain BF16 与 NVIDIA FP8 论文** 以及 **`huggingface/safetensors` 源码**放在同一视角下看，AI Infra 的全部性能优化都可以压缩为一句话：**“用最少且足够安全的比特表示信息，并尽量让它们待在离计算单元最近的存储层级里。”**

1. ***CS:APP* Ch. 1–2 & Ch. 6（信息的表示与存储器层次）**：
   - 第 2 章揭示了一切数值 Bug 的根源——计算机里的数都是**有限位宽的离散近似**（整数会模回绕、浮点数不满足结合律 `(a + b) + c != a + (b + c)`）；
   - 第 6 章（存储器山 / Memory Mountain）阐明了**空间局部性与时间局部性**：一次内存访问如果命中 L1 只要 `1 ns`，未命中掉进 DRAM 就是 `100 ns`——相差 100 倍。这直接奠定了后续 `cpp-memory-cache` 与 `roofline-arithmetic` 的基石。
2. **IEEE-754 → BF16（Kalamkar et al., 2019）→ FP8（Micikevicius et al., 2022）**：
   - 深度神经网络对单个权重的微小噪声高度鲁棒，却极度害怕梯度溢出或下溢归零。BF16 精准抓住了这一点：砍掉 16 位尾数省一半显存与带宽，保留全部 8 位指数，几乎做到 FP32 零成本平替；FP8 进一步拆分为 `E4M3`（保前向精度）和 `E5M2`（保反向范围）。
3. **标杆源码 `huggingface/safetensors`**：
   - 传统的 PyTorch `.pt` 文件底层依赖 `pickle`（不仅存在任意代码执行漏洞，而且必须整包反序列化拷贝到内存）。
   - `safetensors` 的文件格式极度克制而纯粹：`[8 字节小端无符号整数 N] + [N 字节 UTF-8 JSON 头（记录每个张量的 dtype、shape、字节偏移 offset）] + [紧致连续的原始二进制张量字节]`——完全是本节“字节序 + dtype 位宽 + 偏移量”的教科书级工业落地，支持 `mmap` 零拷贝秒级加载！

### 4.2 跨阶段衔接

- **紧接同阶段下一跳**：进入 [cpu-gpu-mental](/notes/00a-zero-foundations/cpu-gpu-mental/)，结合本节的传输延迟公式 $T = T_{\text{lat}} + \text{Size}/\text{BW}$，看懂为什么小矩阵搬上 GPU 反而更慢；
- **直通阶段 0 与阶段 3**：在 [cpp-memory-cache](/notes/00-foundations/cpp-memory-cache/) 和 [roofline-arithmetic](/notes/03-ai-infra-basics/roofline-arithmetic/) 中，本节的“算力 vs 带宽”直觉将正式升级为 Roofline 模型；
- **直通阶段 3/4 显存与量化**：在 [kv-cache-phases](/notes/03-ai-infra-basics/kv-cache-phases/) 和 [quant-spec-decode](/notes/04-ai-infra-advanced/quant-spec-decode/) 中，本节的 KV 显存公式与低比特布局将直接用于真机显存对账与 AWQ/FP8 实测。

### 4.3 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **经典教材** | Randal Bryant & David O'Hallaron *CS:APP* (3rd Ed) Ch. 1–2, 6 | 二进制补码、字节序、IEEE-754 浮点舍入与存储器层次结构 | [csapp.cs.cmu.edu](https://csapp.cs.cmu.edu/) |
| **系统速查** | Jeff Dean / Peter Norvig *Latency Numbers Every Programmer Should Know* | ns → µs → ms 跨数量级延迟直觉与 I/O 瓶颈速判 | [gist.github.com/jboner/2841832](https://gist.github.com/jboner/2841832) |
| **经典论文** | *A Study of BFLOAT16 for Deep Learning Training* & *FP8 Formats for Deep Learning* | BF16 8 位指数防溢出优势、RNE 舍入与 E4M3/E5M2 分工 | [arXiv:1905.12322](https://arxiv.org/abs/1905.12322) / [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) |
| **标杆源码** | `huggingface/safetensors` | 8 字节小端头 + JSON 偏移表 + 原始二进制字节的零拷贝张量格式 | [github.com/huggingface/safetensors](https://github.com/huggingface/safetensors) |

---

## 5. 知识掌握清单
- [ ] 能用 `struct` 拆出任意 FP32 的 1 位符号、8 位指数与 23 位尾数，并解释为何 `0.1 + 0.2 != 0.3`
- [ ] 能默背 `FP32 (1+8+23)`、`FP16 (1+5+10)`、`BF16 (1+8+7)` 的位布局差异，并说清为何大模型训练偏好 BF16
- [ ] 能不查表手算任意规模模型（如 7B/70B）在 FP32/BF16/FP8/INT4 下的静态权重显存占用
- [ ] 能根据层数 $L$、KV 头数 $H_{\text{kv}}$、头维度 $d_{\text{head}}$ 与 Token 长度 $T$ 精确估算 KV Cache 字节数
- [ ] 能说出 L1 Cache (`~1 ns`)、内存 (`~100 ns`)、NVMe SSD (`~100 µs`)、跨网 API (`~100 ms`) 的数量级差距
- [ ] 能用 $T = T_{\text{latency}} + \text{Size}/\text{Bandwidth}$ 快速判断小请求（延迟主导）与大张量搬运（带宽主导）的瓶颈

---

## 6. 红灯驱动动手 Kata
本节点提供一套 **Tier 0 纯 Python 标准库红灯驱动 Kata**，带你亲手实现 IEEE-754 位拆解器、BF16 最近偶数舍入模拟器、模型权重与 KV Cache 显存账本，以及延迟+带宽传输计时器：

1. **启动红灯（初始应为 `[TODO]`）**：
   ```bash
   python scripts/run-labs.py --node computer-bits-mem
   ```
2. **先跑故障演练，观察“BF16 大数吃小数梯度消失”与“FP16 超过 65504 上溢变 inf”**：
   ```bash
   python scripts/run-labs.py --node computer-bits-mem --mode bugs
   ```
3. **编辑 [`labs/exercise.py`](./labs/exercise.py)**，结合 [`labs/README.md`](./labs/README.md) 分级提示补全全部 `# TODO(Kata)`，直到 5/5 单元测试全绿：
   ```bash
   python scripts/run-labs.py --node computer-bits-mem
   ```
4. **对照参考实现验证**（不写入掌握记录）：
   ```bash
   python scripts/run-labs.py --node computer-bits-mem --mode solution --no-record
   ```

---

## 7. 过关自检题（含折叠参考要点）

1. **为什么在 Python 里判断两个浮点数是否相等时不能直接写 `if a + b == 0.3:`？工程上正确的做法是什么？**

<details>
<summary>参考思路与关键要点</summary>

- 十进制有限小数 `0.1` 和 `0.2` 在二进制里都是无限循环小数（`0.0001100110011...₂`），受限于 IEEE-754 尾数位宽必须舍入，导致 `0.1 + 0.2 = 0.30000000000000004`。
- **工程正确做法**：科学计算与断言比较使用 `math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)` 或 `unittest.assertAlmostEqual`；涉及金融货币计费（如精确到分的账单）则使用 `decimal.Decimal` 或以“分/微美元”为单位的整数 `int`。

</details>

2. **FP16 和 BF16 都是 16 bit（2 字节），为什么训练大语言模型时 FP16 经常突然出现 Loss = `NaN`，而换成 BF16 后往往不需要 GradScaler 就能稳定收敛？**

<details>
<summary>参考思路与关键要点</summary>

- FP16 只有 5 位指数，最大有限正数仅 `65,504`，最小正规正数仅约 $6.1 \times 10^{-5}$；大模型训练早期激活值或梯度很容易超过 `65,504` 上溢成 `inf`（后续 `inf - inf` 或 `inf * 0` 立刻变 `NaN`），或小梯度直接下溢归零。
- BF16 保留了与 FP32 完全相同的 **8 位指数**，动态范围达到 $\approx \pm 3.4 \times 10^{38}$，与 FP32 一样极难溢出；虽然尾数缩至 7 位，但配合 FP32 主权重（Master Weights）做优化器更新即可稳定收敛。

</details>

3. **一张 24 GB 显存的单卡（如 RTX 4090），能用 BF16 格式装下 14B（140 亿参数）的模型做推理吗？如果改用 INT4 量化呢？**

<details>
<summary>参考思路与关键要点</summary>

- **BF16（2 B/param）**：仅静态权重就需要 $14 \times 10^9 \times 2\text{ B} = 28\text{ GB} > 24\text{ GB}$，连权重本身都放不下，更别说还要预留 KV Cache、临时激活和 CUDA 上下文显存（约 1~2 GB），必然 OOM。
- **INT4（0.5 B/param）**：静态权重仅需约 $14 \times 10^9 \times 0.5\text{ B} = 7\text{ GB}$（加上分组量化 scale/zero-point 约 `~8 GB`），24 GB 显卡还剩余 `~14 GB` 充裕空间留给长上下文 KV Cache 和多路并发。

</details>

4. **假设有一块 `100 KB` 的小文件和一块 `10 GB` 的模型权重文件，分别通过“延迟 `10 ms`、带宽 `1 GB/s`”的通道传输，两者的主要耗时瓶颈分别是什么？**

<details>
<summary>参考思路与关键要点</summary>

- **100 KB 小文件**：带宽传输仅需 $10^5 / 10^9 = 0.1\text{ ms}$，而固定延迟高达 `10 ms`（占总时间 99%）——典型的 **延迟受限（Latency-bound）**，优化方向是把多次小请求合并打包（Batching）或使用长连接复用，提升带宽几乎无效。
- **10 GB 权重文件**：带宽传输需 $10^{10} / 10^9 = 10{,}000\text{ ms}$（10 秒），固定延迟 `10 ms` 仅占 0.1%——典型的 **带宽受限（Bandwidth-bound）**，优化方向是压缩数据量（低比特量化）或换用更高带宽互联（如 NVLink / RDMA）。

</details>
