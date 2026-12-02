---
id: cpu-gpu-mental
title: CPU vs GPU 与进程线程
titleEn: CPU vs GPU & Processes
stage: 硬件调试层
stageEn: Hardware & Testing
stageOrder: 3
order: 1
prereqs: [computer-bits-mem]
crossPrereqs: []
status: todo
deliverable: 建立 CPU 低延迟 vs GPU 高吞吐与 PCIe 搬运心智模型，掌握线程锁、并发池与子进程隔离
---

# CPU vs GPU 与进程线程

> **章节定位**：为什么一块消费级显卡跑大模型比顶级服务器 CPU 快几十倍，但把一个 `16×16` 的小矩阵搬到 GPU 上算反而更慢？为什么 Python 里开了 8 个线程去算数学题 CPU 利用率却卡在 100%（单核），而去同时调 8 个 HTTP API 却能提速 8 倍？为什么 Agent 执行不可信代码一定要放进**独立子进程/容器**而不是开个线程？这一节帮你把硬件计算与操作系统并发的两张底图彻底焊牢。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 生活类比：米其林主厨 vs 千人流水线；独立厨房 vs 合租厨房

- **CPU vs GPU 就像“4 位米其林全能主厨” vs “4000 名只会切土豆丝的流水线工人”**：
  - **CPU（低延迟优化）**：核心少（8~64 个），但每个核心极其聪明（超大缓存 + 分支预测），擅长做逻辑复杂、走一步看一步的任务（解析 JSON、跑 `if/else` 状态机、调度网络请求）。
  - **GPU（高吞吐优化）**：成千上万个简单计算核心，不擅长复杂分支判断，但极擅长把**完全相同的乘加运算同时铺在几百万个数字上**（矩阵乘法 `GEMM`）。但有个过路费：**食材必须先坐货车（PCIe 总线）从主厨厨房（内存）拉到工厂（显存）**——如果只切半颗土豆，光开车装卸就比主厨顺手切完慢十倍！
- **进程（Process）vs 线程（Thread）就像“独栋厨房” vs “共用一个厨房的多位厨师”**：
  - **进程**：各自拥有完全隔离的独立内存（厨房、食材、灶台）。一个子进程炸了（崩溃/死循环被强杀），主进程毫发无损！
  - **线程**：共享同一进程的内存空间，交流极快，但两位厨师如果**不锁门就同时去改同一张记账黑板（竞态条件）**，就会互相覆盖账目；此外 CPython 还有把著名的 **GIL（全局解释器锁）**——好比厨房里只有**一把菜刀**，大家切菜（纯 Python CPU 计算）必须轮流拿刀，但等烤箱烤面包（网络/磁盘 IO）时可以把刀放下来让别人切！

### 极简可跑玩具（16 行纯 Python 体验 CPU 多线程并发 IO vs 子进程崩溃隔离）

```python
import concurrent.futures, subprocess, sys, time

def fake_api_call(i: int) -> str:
    time.sleep(0.15)  # 模拟等待远程 LLM API（IO 等待期间会释放 GIL！）
    return f"resp-{i}"

t0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(fake_api_call, range(4)))
print(f"1. 4 路并发 IO 耗时 = {(time.perf_counter()-t0)*1000:.0f} ms (串行需 600 ms) -> {results}")

# 2. 子进程天然隔离崩溃：子进程报错退出，主程序依然安然无恙
proc = subprocess.run([sys.executable, "-c", "print('hello'); raise RuntimeError('crash')"],
                      capture_output=True, text=True)
print(f"2. 子进程退出码 = {proc.returncode} | stdout = {proc.stdout.strip()!r} | 主进程存活!")
```

### 记住这 3 个词

1. **吞吐 vs 延迟（GPU vs CPU）**：CPU 靠大缓存和分支预测把**单步延迟**做到极致；GPU 靠海量核心和超高显存带宽把**大批量吞吐**拉满，前提是计算量足以摊薄 PCIe 搬运与 Kernel 启动开销。
2. **共享内存与竞态（Thread + Lock + GIL）**：多线程共享内存，写共享变量必须加 `Lock`；在 CPython 里多线程加速 **IO 密集型**任务，却无法加速**纯 Python CPU 计算**（需用多进程或 C/CUDA 扩展）。
3. **故障域隔离（Subprocess）**：跨进程拥有独立虚拟地址空间，支持精确超时强杀与退出码观测，是 Agent 代码执行器与沙箱的第一道防线。

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

没有清晰的 CPU/GPU 与进程/线程心智模型，在 AI 与 Agent 工程里几乎必然撞上 4 类经典墙：

1. **盲目把一切塞进 GPU 反而降速**：在 PyTorch 里频繁调用 `.item()` / `.cpu()` 把小张量在 CPU 和 GPU 之间来回搬运，PCIe 传输和数十微秒的 Kernel Launch 瞬间吞光 GPU 算力红利，显卡利用率（`GPU-Util`）长期趴在 5%。
2. **用错并发工具（踩中 CPython GIL 或线程竞态）**：用 `threading` 跑纯 Python 分词/正则，开 16 个线程反而比单线程还慢；或者多个工作线程无锁并发修改共享统计字典/计数器，导致线上配额扣费少记、偶发数据错乱。
3. **在主进程直接 `exec()` 执行 LLM 生成代码**：一旦大模型写出 `while True: pass` 死循环、分配 30 GB 内存或调用 `os._exit(1)`，整个 Agent 网关进程当场连坐陪葬。
4. **分不清并发（Concurrency）与并行（Parallelism）**：以为 `asyncio` 或多线程就能利用多核 CPU 算满矩阵，不懂何时选 `asyncio`、何时选 `ThreadPoolExecutor`、何时选 `multiprocessing`/`subprocess`。

```mermaid
flowchart LR
    subgraph Host["CPU Host 侧（低延迟控制面）"]
        CPU["多核 CPU + 大容量 Cache<br/>擅长分支/调度/网络/JSON"]
        RAM["系统主存 DRAM<br/>(64–512 GB · ~80 GB/s)"]
        CPU <--> RAM
    end

    RAM <-->|"PCIe 4.0/5.0 瓶颈<br/>(~25–64 GB/s + ~20 µs Launch)"| HBM

    subgraph Device["GPU Device 侧（高吞吐数据面）"]
        HBM["GPU 显存 HBM / GDDR6X<br/>(24–80 GB · 1000–3350 GB/s)"]
        SM["数十~上百个 SM<br/>(数千计算核心 + Tensor Core)"]
        HBM <--> SM
    end
```

---

## 2. 核心原理深挖

### 2.1 CPU 与 GPU 的物理架构分工

把一块典型服务器 CPU 与一张主流 GPU（如 RTX 4090 / H100）摆在一起，它们的设计取舍截然相反：

| 对比维度 | 现代 CPU（如 16 核） | 现代 GPU（如 RTX 4090 / H100） | AI 工程直接推论 |
| :--- | :--- | :--- | :--- |
| **芯片面积分配** | 大量面积给 **控制单元、分支预测器与 L1/L2/L3 缓存** | 绝大部分面积给 **海量 ALU / Tensor Core 计算阵列** | CPU 擅长复杂逻辑与随机访问；GPU 擅长规则大矩阵并行 |
| **执行模型** | 每个核独立执行复杂指令流 | **SIMT（单指令多线程）**：32 个线程打包成一个 Warp 同步步进 | GPU 代码最怕 Warp 内不同线程走不同 `if/else`（分支发散） |
| **内存带宽** | DDR5 约 `50–100 GB/s` | RTX 4090 `~1 TB/s` · H100 `~3.35 TB/s` | 大模型 Decode 阶段拼的就是谁把十几 GB 权重读得更快 |
| **启动与搬运税** | 本地函数调用 `~1–5 ns`，零拷贝 | PCIe `~25–64 GB/s` + Kernel Launch `~10–30 µs` | **小计算绝不要来回搬上 GPU**；必须把数据留在显存里大批量算 |

**上卡盈亏平衡模型（什么时候 GPU 比 CPU 快？）**：

$$
T_{\text{CPU}} = \frac{\text{FLOPs}}{\text{CPU\_FLOPS}}, \qquad T_{\text{GPU}} = T_{\text{launch}} + \frac{\text{Bytes}_{\text{PCIe}}}{\text{BW}_{\text{PCIe}}} + \frac{\text{FLOPs}}{\text{GPU\_FLOPS}}
$$

当且仅当 $T_{\text{GPU}} < T_{\text{CPU}}$ 时卸载到 GPU 才划算。以方阵乘法 $C = A \times B$（$N \times N$，`FP32`）为例：计算量 $\approx 2N^3$ FLOPs，搬运量 $= 3 \times 4N^2 = 12N^2$ 字节——当 $N$ 从 `16` 增大到 `2048`，计算量按**立方增长**而搬运量只按**平方增长**，GPU 才会呈现压倒性加速！

### 2.2 进程、线程与 CPython GIL 选型决策表

| 并发模型 | 内存隔离 | 崩溃影响范围 | CPython GIL 限制 | 典型创建/内存开销 | AI / Agent 工程适用场景 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **单线程 `asyncio`** | 共享 | 全进程 | 单线程无锁争抢（但忌阻塞） | 极低（~2 KB/协程） | 百~千路并发 LLM HTTP/SSE、MCP 网关调度 |
| **多线程 `threading` / `ThreadPoolExecutor`** | 共享（需 `Lock`） | 全进程 | **纯 Python CPU 受限**；阻塞 IO / NumPy / PyTorch C++ 释放 GIL | 中（~1–8 MB 线程栈） | 少量阻塞式第三方 SDK、文件读写、并发调同步接口 |
| **多进程 `multiprocessing`** | **完全隔离** | 单进程独立 | **彻底绕开 GIL**，真多核并行 | 高（~30–100 MB/进程） | 多核纯 Python 数据清洗、分词、多卡 DDP（每卡 1 进程） |
| **子进程 `subprocess`** | **完全隔离** | 单进程独立，可精确超时强杀 | 独立解释器/任意二进制 | 高，可配合容器/沙箱 | 执行模型生成的 Python/Shell 代码、拉起本地 MCP 工具服务 |

### 2.3 线程竞态条件（Race Condition）与互斥锁（Mutex Lock）

哪怕只是一行看似原子的 `counter += 1`，在 Python 字节码与 CPU 指令层面都至少拆成 **3 步**：
1. `LOAD`：把共享变量 `counter` 当前值读到局部寄存器（例如 `10`）；
2. `ADD`：在寄存器里算 `10 + 1 = 11`；
3. `STORE`：把 `11` 写回内存。

如果线程 A 刚执行完第 1 步（读到 `10`）就被操作系统切换出去，线程 B 也读到 `10` 并写回 `11`，随后线程 A 醒来又把 `11` 写回内存——两次递增结果只加了 `1`，**一次更新凭空蒸发（Lost Update）**！使用 `with self._lock:` 把“读-改-写”包裹成**原子临界区（Critical Section）**，同一时刻最多只允许一个线程进入，即可彻底消灭竞态。

---

## 3. 工程实战与最小可运行代码

下面这段纯 Python 标准库代码同时演练了本节三大工程技能：（1）用物理公式测算矩阵规模从 `N=32` 到 `N=2048` 的 CPU vs GPU 盈亏拐点；（2）用 `ThreadPoolExecutor` 并发执行多路 IO 任务并保持输入顺序；（3）用 `subprocess.run(..., timeout=...)` 安全拦截一段死循环代码而主进程毫发无损。保存为 `hw_concurrency_demo.py` 直接运行：

```python
"""零依赖 CPU/GPU 拐点测算 + 保序线程池 + 子进程超时隔离演示。"""
from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import time


def sweep_matmul_crossover() -> None:
    print("=== 1. 方阵乘法 N×N (FP32) CPU vs GPU 耗时估算 ===")
    cpu_gflops, gpu_gflops, pcie_gbps, launch_ms = 100.0, 20_000.0, 25.0, 0.02
    for n in [32, 128, 512, 2048]:
        flops = 2.0 * (n**3)
        bytes_io = 3 * 4 * (n**2)  # A, B, C 三个 FP32 矩阵
        cpu_ms = flops / (cpu_gflops * 1e9) * 1000
        gpu_ms = launch_ms + (bytes_io / (pcie_gbps * 1e9) * 1000) + (flops / (gpu_gflops * 1e9) * 1000)
        winner = "GPU" if gpu_ms < cpu_ms else "CPU"
        print(f"  N={n:4d} | CPU={cpu_ms:8.4f} ms | GPU={gpu_ms:8.4f} ms | 推荐={winner} ({cpu_ms/gpu_ms:6.2f}x)")


def demo_threadpool_and_subprocess() -> None:
    print("\n=== 2. ThreadPoolExecutor 并发 IO（严格保序） ===")
    def mock_fetch(delay_tag: tuple[float, str]) -> str:
        delay, tag = delay_tag
        time.sleep(delay)
        return f"done:{tag}"

    jobs = [(0.08, "first-slow"), (0.01, "second-fast"), (0.04, "third-mid")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        ordered = list(pool.map(mock_fetch, jobs))
    print("  按提交顺序返回:", ordered)

    print("\n=== 3. Subprocess 隔离恶意死循环（超时自动强杀） ===")
    try:
        subprocess.run([sys.executable, "-c", "while True: pass"], timeout=0.2, capture_output=True)
    except subprocess.TimeoutExpired:
        print("  死循环子进程已在 0.2s 被强杀，主进程完全不受影响！")


if __name__ == "__main__":
    sweep_matmul_crossover()
    demo_threadpool_and_subprocess()
```

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 ***CS:APP*（Ch. 8 异常控制流 & Ch. 12 并发编程）**、***OSTEP*（虚拟化与并发卷）**、**NVIDIA *CUDA C++ Programming Guide*（Ch. 1–2）** 以及 **CPython GIL（`Python/ceval_gil.c` & PEP 703）** 合在一起看，计算机系统的一切性能与安全取舍都归结为两个正交维度：**计算并行粒度（Latency vs Throughput）** 与 **状态共享边界（Shared vs Isolated）**：

1. ***CS:APP* Ch. 8 & *OSTEP*（进程的幻觉与隔离）**：操作系统通过**虚拟内存页表 + 时分复用调度**，给每个进程营造出“独占整台机器 CPU 和内存”的错觉。这种隔离虽带来几十 MB 内存和 IPC 通信开销，却换来了无价的工程价值——<strong>故障遏制（Fault Containment）</strong>与多核无锁扩展。这也是为什么 vLLM V1 把 API 网关和 GPU Scheduler 拆成两个独立进程，而代码沙箱（E2B / Docker）更进一步叠加内核命名空间与 MicroVM。
2. **NVIDIA *CUDA Programming Guide* Ch. 1–2**：开篇第一张经典架构图直接对比 CPU（大 Cache + 控制逻辑）与 GPU（密密麻麻的绿色 ALU 阵列），点破 GPU 加速的核心哲学——**用海量并发线程隐藏内存访问延迟（Latency Hiding）**，而不是靠昂贵缓存消灭延迟。只有当算术强度（FLOPs / Byte）和问题规模足够大时，GPU 才能击败 CPU。
3. **CPython GIL (`Python/ceval_gil.c`) 与 PEP 703（Free-Threaded Python）**：CPython 历史设计用一把全局互斥锁保护对象引用计数（`Py_INCREF`/`Py_DECREF`），因此纯 Python 字节码同一时刻只能有一个线程在跑；但凡进入操作系统 `read/write/sleep` 或 `NumPy`/`PyTorch` C++ 算子前，都会显式调用 `Py_BEGIN_ALLOW_THREADS` 释放 GIL。Python 3.13+ 正通过 PEP 703 逐步探索实验性无 GIL 模式，但无论有无 GIL，<strong>写共享状态必须显式同步（加锁或消息队列）</strong>都是永恒的并发铁律。

### 4.2 跨阶段衔接

- **紧接同层收口节点**：进入 [testing-debugging](/notes/00a-zero-foundations/testing-debugging/)，学会如何写出不依赖脆弱时序的确定性测试与多并发请求追踪日志；
- **直通阶段 0 系统层**：在 [linux-process-mem](/notes/00-foundations/linux-process-mem/) 和 [pytorch-internals](/notes/00-foundations/pytorch-internals/) 中，本节的进程/子进程直觉将深入到 Linux 信号、虚拟内存 OOM 与 PyTorch CUDA 异步流执行；
- **直通阶段 3 AI Infra**：在 [gpu-architecture](/notes/03-ai-infra-basics/gpu-architecture/) 中，本节的 CPU vs GPU 宏观对比将正式细化到 SM、Warp、Shared Memory、Tensor Core 与真实带宽微基准测试。

### 4.3 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **经典教材** | *CS:APP* (3rd Ed) Ch. 8 & Ch. 12 | 进程控制/退出码、线程共享内存模型与竞态条件临界区 | [csapp.cs.cmu.edu](https://csapp.cs.cmu.edu/) |
| **开源教材** | Remzi & Andrea Arpaci-Dusseau *OSTEP* | 进程虚拟化、锁的实现原理与并发 Bug 分类学 | [pages.cs.wisc.edu/~remzi/OSTEP](https://pages.cs.wisc.edu/~remzi/OSTEP/) |
| **官方文档** | NVIDIA *CUDA C++ Programming Guide* Ch. 1–2 | CPU 低延迟 vs GPU 高吞吐芯片微架构与 Host↔Device 传输模型 | [docs.nvidia.com/cuda](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) |
| **源码/规范** | CPython `Python/ceval_gil.c` & PEP 703 | GIL 工作机制、IO/C 扩展释放 GIL 边界与自由线程演进 | [peps.python.org/pep-0703](https://peps.python.org/pep-0703/) |

---

## 5. 知识掌握清单
- [ ] 能用通俗语言与硬件架构对比解释“为什么 CPU 擅长低延迟控制流，GPU 擅长高吞吐矩阵并行”
- [ ] 能结合 PCIe 传输开销与 Kernel Launch 固定延迟，算清小张量上 GPU 为何反而比 CPU 慢
- [ ] 能清楚分辨进程（独立地址空间、故障隔离）与线程（共享内存、轻量通信）的本质差异
- [ ] 能解释 CPython GIL 为何让多线程能加速网络 IO 并发，却无法加速纯 Python CPU 密集循环
- [ ] 能用 `threading.Lock` 保护“读-改-写”临界区，彻底消除多线程竞态丢失更新
- [ ] 能熟练使用 `ThreadPoolExecutor` 做保序并发 IO，并用带 `timeout` 的 `subprocess.run` 隔离不可信代码执行

---

## 6. 红灯驱动动手 Kata
本节点配备一套 **Tier 0 纯 Python 标准库红灯驱动 Kata**，带你亲手实现 CPU/GPU 硬件分流估算器、高并发零丢数线程安全计数器、严格保序的 IO 并发映射器与带超时强杀的隔离 Python 执行器：

1. **启动红灯（初始应为 `[TODO]`）**：
   ```bash
   python scripts/run-labs.py --node cpu-gpu-mental
   ```
2. **先跑故障演练，亲眼见证“无锁多线程计数器丢失数百次更新”与“小矩阵上 GPU 反而慢 20 倍”**：
   ```bash
   python scripts/run-labs.py --node cpu-gpu-mental --mode bugs
   ```
3. **编辑 [`labs/exercise.py`](./labs/exercise.py)**，参考 [`labs/README.md`](./labs/README.md) 里的分级提示完成全部 `# TODO(Kata)`，直到 5/5 单元测试全绿：
   ```bash
   python scripts/run-labs.py --node cpu-gpu-mental
   ```
4. **对照参考实现验证**（不写入掌握记录）：
   ```bash
   python scripts/run-labs.py --node cpu-gpu-mental --mode solution --no-record
   ```

---

## 7. 过关自检题（含折叠参考要点）

1. **既然 GPU 的峰值算力（TFLOPS）是 CPU 的上百倍，为什么在深度学习代码里把一个 `16×16` 的小矩阵频繁搬到 GPU 上运算反而比直接留在 CPU 算更慢？**

<details>
<summary>参考思路与关键要点</summary>

- 在 GPU 上执行一次运算必须先支付两笔固定/搬运成本：**CPU 发起一次 CUDA Kernel Launch 的固定开销（约 `10–30 µs`）** + **经由 PCIe 总线把输入/输出张量在内存与显存之间来回搬运的时间**。
- `16×16` 矩阵乘只有 $2 \times 16^3 = 8{,}192$ 次浮点运算，CPU 借助 L1 缓存不到 `0.1 µs` 就算完了；搬上 GPU 光启动和搬运就要几十微秒，开销高出两个数量级。只有在大批量/大矩阵计算且数据常驻显存时，GPU 吞吐优势才能碾压 CPU。

</details>

2. **同样是在 Python 里开 8 个线程：场景 A 是同时发起 8 个大模型 HTTP API 请求，场景 B 是对 8 份大文本做纯 Python 字符循环统计。为什么场景 A 快了近 8 倍，而场景 B 甚至比单线程还慢？**

<details>
<summary>参考思路与关键要点</summary>

- **场景 A（IO 密集型）**：线程发出网络请求进入操作系统 socket 等待后，CPython 会**主动释放 GIL**，让其余 7 个线程立刻发出请求；8 路网络等待时间并行重叠，总耗时接近最慢那 1 路，提速接近 8 倍。
- **场景 B（纯 Python CPU 密集型）**：由于 CPython **GIL（全局解释器锁）** 同一时刻只允许 1 个线程执行 Python 字节码，8 个线程无法真正并行利用多核，反而因为反复抢锁与线程上下文切换增加了额外开销，往往比单线程更慢。纯 Python CPU 重活应改用 `multiprocessing` 多进程或释放 GIL 的 C/Rust/NumPy 扩展。

</details>

3. **为什么像 `counter += 1` 这么简短的一行代码，在多线程环境下不加锁依然会导致最终结果比预期偏小？**

<details>
<summary>参考思路与关键要点</summary>

- `counter += 1` 不是一条不可分割的原子操作，它在底层被拆为 **读取旧值 → 加 1 计算 → 写回新值** 三个独立步骤。
- 若线程 A 读完旧值后被调度器切走，线程 B 在此期间读取同一旧值并写回，随后线程 A 恢复执行把过期的计算结果写回内存，就会直接覆盖掉线程 B 的递增结果（Lost Update）。必须使用 `threading.Lock` 保证三步作为一个不可打断的临界区执行。

</details>

4. **在开发 Coding Agent 时，为什么绝对不能在 Agent 主进程里直接 `exec(llm_code)`，而至少要通过 `subprocess`（生产环境更要配合容器/MicroVM）隔离执行？**

<details>
<summary>参考思路与关键要点</summary>

- `exec()` 运行在 Agent 主进程相同的内存空间和解释器里：大模型生成的死循环无法被 Python 线程安全强杀；意外调用 `sys.exit()` / `os._exit()` 会直接杀掉整个 Agent 服务；而且还能直接读取主进程内存里的 `OPENAI_API_KEY` 与全局变量。
- 通过独立 `subprocess` 执行拥有**独立的操作系统进程边界**：既能设置硬性 `timeout` 在超时后由 OS 强制终止（`SIGKILL`），又能在子进程崩溃时仅捕获非零退出码与 `stderr`，保护主控 Agent 稳定在线（生产级进一步需要容器/MicroVM 限制文件系统与网络权限）。

</details>
