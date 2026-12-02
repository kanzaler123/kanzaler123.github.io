---
id: linux-process-mem
title: Linux 进程与虚拟内存
titleEn: Linux Process & Memory
stage: 系统并发层
stageEn: Systems & Async
stageOrder: 1
order: 2
prereqs: []
crossPrereqs: [cpu-gpu-mental]
status: todo
deliverable: 用 strace/vmstat/nvidia-smi 定位进程信号、内存增长与 OOM 行为并写出诊断记录
---

# Linux 进程与虚拟内存

> **章节定位**：无论是后续构建不可信代码执行沙箱，还是排查大模型训练/推理中的“显存明明还剩一半，进程却以退出码 `137` 暴毙”以及慢节点 IO 抖动，底层全部落在 Linux 进程模型、信号机制、虚拟内存页表与 `mmap` 零拷贝上。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

把操作系统想象成一栋超高层写字楼的**物业经理**，每个运行中的程序（进程）都是一家租户：

- **虚拟内存（画大饼合同 `VSZ`）vs 物理内存（真占到的工位 `RSS`）**：你跟物业签了一张“我要 100 间办公室”的意向单，物业根本不会立刻腾空 100 间房——而是等你员工**第一脚踩进去坐下**那一刻（按需分页），才临时给你批一间真工位。
- **写时复制（CoW / 共享白板）**：一家公司复制出 8 个分部（`fork`），一开始大家都共用同一块参考白板不占额外空间；但只要谁往白板上**写了一笔**，物业立刻把整块白板复印一份给他私用。
- **OOM Killer（物业断电清场，退出码 `137`）**：如果整栋楼工位全满了，物业会给每家公司按“占了多少真工位”打分，直接对分最高的那家拉闸强杀（`SIGKILL`，退出码 `128 + 9 = 137`）。

运行下面 16 行玩具代码，10 秒看懂“签合同（虚拟页）”与“真占工位（缺页分配）”的区别：

```python
PAGE_SIZE = 4096
page_table: dict[int, int] = {}  # 虚拟页号 -> 物理页帧号
next_frame = 0

def read_or_write(virtual_addr: int) -> str:
    global next_frame
    vpn, offset = divmod(virtual_addr, PAGE_SIZE)
    fault = vpn not in page_table
    if fault:  # 首次触碰：按需分配真实物理页（Minor Page Fault）
        page_table[vpn] = next_frame
        next_frame += 1
    phys_addr = page_table[vpn] * PAGE_SIZE + offset
    return f"VA={virtual_addr:#x} -> PA={phys_addr:#x} ({'缺页新分配' if fault else '命中已有页'})"

# 假装向系统预约了 100 MB（VSZ=100MB），但真正只摸了 2 个地址 -> RSS 只有 8 KB！
print(read_or_write(0x1004))  # 第 1 次摸第 1 页：触发缺页
print(read_or_write(0x1080))  # 同页内偏移：直接命中，不新占内存
print(f"真实占用物理内存 RSS = {len(page_table) * 4} KB")
```

**进入本节前记住这 3 个词**：
1. **页表与缺页（按需分页）**：程序拿到的地址全是“虚拟门牌号”，真正读写时才由 CPU/内核翻译并分配 `4 KB` 真实物理页。
2. **`VSZ` / `RSS` / `PSS`**：`VSZ` 是预约额度，`RSS` 是当前占的真内存（重复算共享页），`PSS` 才是多进程平摊后的真实账单。
3. **退出码 `137`（`SIGKILL`）**：GPU 显存没满进程却暴毙，十有八九是宿主机内存超限被 OOM Killer 强杀。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

做 AI Infra 的人几乎都撞过这三堵墙，且靠 PyTorch API 文档根本找不到答案：

1. **PyTorch DataLoader 的写时复制（CoW）内存爆炸**：在 Linux 上启动 `DataLoader(num_workers=8)` 默认采用 `fork()`。表面上子进程共享父进程内存，但 Python 对象每次被访问都会修改引用计数 `ob_refcnt`——哪怕只是**只读**一个大型 Python `list`/`dict` 索引，也会触发 Linux **Copy-on-Write 缺页异常**，把 4 KB 物理页整页复制 8 份，瞬间打爆宿主机 RAM，被内核 OOM Killer 以 `SIGKILL`（退出码 `137`）强杀，此时 `nvidia-smi` 显示显存完全正常！
2. **大模型权重加载慢与多卡内存翻倍**：一个 14 GB 的 7B/8B BF16 权重文件，如果用传统 `torch.load`（`pickle`），内核先读入 Page Cache，再拷贝到用户态缓冲区，再反序列化构造张量，宿主机峰值内存飙到 `28 ~ 42 GB` 且耗时数十秒；而 `safetensors` 配合 `mmap` 仅需 `< 1 s` 且多进程（TP=4/8）共享同一份物理 Page Cache。
3. **沙箱孤儿/僵尸进程与文件描述符泄漏**：Agent 运行时不断派生工具子进程，如果父进程既不按 `SIGTERM -> SIGKILL` 清理进程组，也不 `waitpid()` 回收子进程退出状态，僵尸进程（`Z` 状态）和未关闭的 FD 很快会把宿主机拖垮。

理解硬件与内核操作的数量级差异，是定位慢节点的第一步：CPU 访问 L1 Cache 仅需 `~1 ns`，访问主存 DRAM 约 `~80–100 ns`，触发一次软缺页（Minor Page Fault，建立页表映射）耗时 `~1–3 µs`，而硬缺页（Major Page Fault，从 NVMe 读盘）高达 `~50–200 µs`（慢 5 万倍）。

```mermaid
flowchart TD
    subgraph VA["User Virtual Address Space"]
        P1["Process A (TP Rank 0)"]
        P2["Process B (TP Rank 1)"]
    end

    subgraph MMU["CPU MMU & Kernel Paging"]
        TLB["TLB Cache (Hot VA to PA)"]
        PT["4-Level Page Table (PGD → PUD → PMD → PTE)"]
    end

    subgraph RAM["Physical DRAM"]
        ANON["Anonymous Pages (Heap / Stack / Private Buffers)"]
        PC["File-Backed Page Cache (Shared safetensors Pages)"]
    end

    DISK["NVMe SSD (model.safetensors)"]

    P1 -->|"VA Access"| TLB
    P2 -->|"mmap() Shared Mapping"| TLB
    TLB -->|"TLB Miss (~20-50ns)"| PT
    PT -->|"Private / CoW Dirty"| ANON
    PT -->|"Zero-Copy Shared PTE"| PC
    PC <-->|"Major Page Fault (DMA)"| DISK
```

## 2. 核心原理深挖

### 2.1 进程、线程、文件描述符与信号生命周期

在 Linux 内核视角中，进程与线程并没有本质割裂，它们都由 `task_struct` 表示并通过同一个系统调用 `clone(2)` 创建：

- **创建进程（`fork`）**：不传 `CLONE_VM`，拥有独立虚拟地址空间（页表按 CoW 共享物理页）和独立文件描述符表。
- **创建线程（`pthread_create`）**：传入 `CLONE_VM | CLONE_FILES | CLONE_SIGHAND`，共享同一份虚拟地址空间、堆和 FD 表，仅各自拥有独立内核栈与用户栈。

每个进程维护一张 **文件描述符表（FD Table）**，把整数 `0/1/2/3...` 指向内核的打开文件描述（保存读写偏移 `offset` 与标志位），再指向具体的 `inode`（普通文件、Socket、Pipe、`/dev/nvidia0`）。高并发推理网关常因默认 `ulimit -n 1024` 不够用而报 `Too many open files`。

<strong>信号（Signal）</strong>是内核或进程间最轻量的异步中断通知机制。进程异常终止时，Shell 观察到的退出码遵循 `128 + signum` 规则：

| 信号名 | 编号 | 可否捕获/忽略 | 默认行为 | 典型退出码 | AI Infra 常见触发场景 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `SIGINT` | `2` | 可捕获 | 终止进程 | `130` | 终端 `Ctrl+C` 中断训练或调试脚本 |
| `SIGKILL` | `9` | **不可捕获/不可阻塞** | 内核立刻强杀 | `137` | Linux OOM Killer / cgroup 内存超限 / `kill -9` |
| `SIGSEGV` | `11` | 可捕获（通常不恢复） | 终止 + Core Dump | `139` | C++/CUDA 扩展空指针解引用或越界访存 |
| `SIGTERM` | `15` | 可捕获 | 优雅终止 | `143` | `docker stop` / K8s Pod 驱逐 / 沙箱超时通知 |
| `SIGCHLD` | `17` | 可捕获 | 默认忽略 | — | 子进程退出，提醒父进程 `waitpid()` 回收僵尸 |

子进程退出后若父进程尚未调用 `waitpid()` 读取其退出码，内核必须保留其 `task_struct` 条目——这就是 **僵尸进程（Zombie，`Z` 状态）**。它几乎不占内存，却白占宝贵的 PID 号，且对僵尸进程发 `SIGKILL` 完全无效（它已经死了），只能通知或杀掉其父进程由 PID 1 收养回收。

### 2.2 虚拟内存、四级页表、TLB 与 `RSS`/`VSZ`/`PSS`

在 x86-64 架构下（48 位虚拟地址，4 KB 标准页），虚拟地址按 `9 + 9 + 9 + 9 + 12` 位切分，经由 **四级页表**（PGD → PUD → PMD → PTE）翻译为物理地址。为避免每次访存都做 4 次内存查表，CPU 内置了 **TLB（Translation Lookaside Buffer）**。其覆盖范围（TLB Reach）公式为：

$$
\text{TLB Reach} = N_{\text{TLB}} \times \text{PageSize}
$$

现代 CPU L2 TLB 约有 $1024\text{–}2048$ 项，若使用 `4 KB` 页，TLB 仅能覆盖 $4\text{–}8\text{ MB}$ 热内存；而开启 `2 MB` 透明大页（THP）后，TLB 覆盖范围瞬间放大 **512 倍** 至 `2–4 GB`，在大规模张量 CPU 预处理时能大幅减少 Page Walk 开销。

排查内存问题必须分清内核中两类物理页与四个观测指标：

- **匿名页（Anonymous Pages）**：堆、栈、`malloc` 分配的 PyTorch CPU 张量。没有对应磁盘文件，在关闭 Swap 的生产 GPU 节点上**无法被内核直接回收**。
- **文件页（File-Backed Pages / Page Cache）**：内核把读过的磁盘文件（数据集、`.safetensors` 权重）缓存在空闲内存中。未修改的干净文件页在内存紧张时可被内核瞬间丢弃回收（下次再从盘读）。

| 内存指标 | 全称与定义 | 工程解读与排查意义 |
| :--- | :--- | :--- |
| **`VSZ` (`VmSize`)** | Virtual Set Size（虚拟地址空间总量） | 含未分配物理页的 `mmap` 映射、共享库；很大并不代表真用了这么多物理内存 |
| **`RSS` (`VmRSS`)** | Resident Set Size（当前常驻物理内存） | 含独占页 + **完整计入的共享页**；把多进程 `RSS` 直接相加会严重高估总内存 |
| **`PSS`** | Proportional Set Size（按比例分摊常驻内存） | $\text{PSS} = \text{Private} + \sum \frac{\text{Shared}_i}{N_i}$，**全机多进程 PSS 之和才等于真实物理内存占用** |
| **`MemAvailable`** | `/proc/meminfo` 中真实可分配内存 | $\approx \text{MemFree} + \text{可回收 Page Cache} + \text{SReclaimable} - \text{水位线}$；判断是否濒临 OOM 看它而不是 `MemFree` |

当系统既无空闲物理页又无法回收足够的 Page Cache 时，内核唤醒 **OOM Killer**，根据进程内存占比和 `/proc/<pid>/oom_score_adj`（`-1000` 免死金牌到 `+1000` 优先处决）计算 `oom_score`，向得分最高者发送 `SIGKILL` 并在内核环形缓冲区（`dmesg`）留下完整的内存现场遗言。

### 2.3 `mmap` 零拷贝与 `safetensors` 极速权重加载

对比传统 `read()` 与 `mmap()` 加载 14 GB 模型权重的路径差异：

1. **传统 `read()` + `pickle`（`torch.load`）**：磁盘 → DMA 到内核 Page Cache → CPU 拷贝到用户态 `bytes` 缓冲区 → Python 反序列化拷贝到目标 Tensor 缓冲区。总内存拷贝 2 次，峰值 RAM 达 $2\times\text{–}3\times$ 文件大小，且 `pickle` 反序列化允许执行任意 `__reduce__` 代码，存在严重安全风险。
2. **`mmap()` + `safetensors`**：`safetensors` 的文件格式极简——前 `8 Bytes` 是小端序无符号整数 $H$（Header 长度），紧接着 $H$ 字节的 UTF-8 JSON 元数据（记录每个张量的 `dtype`、`shape`、`data_offsets`），后面直接拼接按字节对齐的原始张量二进制流。加载时调用 `mmap()` 将文件直接映射到虚拟地址空间：
   - **零拷贝**：无内核态到用户态的二次拷贝，直接按 `data_offsets` 构造指向同一内存地址的 Tensor 视图。
   - **按需分页（Demand Paging）**：`mmap` 调用本身几乎 `0 ms`，仅在真正访问或 `H2D` 拷向某张 GPU 时触发缺页加载所需切片（张量并行 TP 加载 1/8 分片时无需把另外 7/8 读入内存！）。
   - **多进程共享物理页**：多个 Worker `mmap` 同一个文件时，页表指向同一份物理 Page Cache，整体 PSS 仅为 1 份文件大小。

### 2.4 Linux 观测工具图谱与 USE 方法论

遵循 Brendan Gregg 的 **USE 方法**（对每项硬件/内核资源系统排查 **Utilization 利用率、Saturation 饱和度、Errors 错误数**）：

- **全局 CPU 与内存换页**：`vmstat 1`（重点盯 `r` 运行队列、`si/so` 换入换出、`us/sy/wa`）
- **磁盘 IO 延迟与队列**：`iostat -xz 1`（重点盯 `await`、`%util`、`rMB/s`）
- **进程级虚拟内存与信号**：`cat /proc/<pid>/status`、`cat /proc/<pid>/smaps_rollup`、`dmesg -T | grep -i -E "oom|killed"`
- **系统调用与 FD/网络透视**：`strace -f -e trace=process,file,mmap <cmd>`、`lsof -p <pid>`、`ss -tanp`
- **GPU 实时遥测**：`nvidia-smi dmon -s pucm -d 1`（Power / Util / Clocks / Mem）

## 3. 工程实战与最小可运行代码

下面这份 Linux/WSL2 实测脚本（`vm_mmap_signal_lab.py`）用不到 90 行代码直观验证三大内核机制：（1）`mmap` 申请 256 MB 匿名内存时 `VSZ` 立刻暴涨但 `RSS` 纹丝不动，真正写入后才触发 **按需分页（Demand Paging）** 与 `Minor Page Fault` 计数上升；（2）对比 `read()` 拷贝与 `mmap` 零拷贝读取 128 MB 权重模拟文件的耗时与 RSS 差异；（3）注册 `SIGTERM` 优雅退出处理器。

```python
import mmap
import os
import resource
import signal
import sys
import tempfile
import time


def read_proc_mem() -> dict[str, int]:
    """从 /proc/self/status 读取 VmSize / VmRSS / RssAnon / RssFile (单位 KB)。"""
    keys = {"VmSize", "VmRSS", "RssAnon", "RssFile"}
    out: dict[str, int] = {}
    if not os.path.exists("/proc/self/status"):
        return out
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            k = line.split(":", 1)[0]
            if k in keys:
                out[k] = int(line.split()[1])
    return out


def show_state(tag: str) -> None:
    m = read_proc_mem()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    print(
        f"[{tag:<24}] VSZ={m.get('VmSize', 0)/1024:7.1f}MB | "
        f"RSS={m.get('VmRSS', 0)/1024:6.1f}MB (Anon={m.get('RssAnon', 0)/1024:5.1f}, "
        f"File={m.get('RssFile', 0)/1024:5.1f}) | minflt={ru.ru_minflt} majflt={ru.ru_majflt}"
    )


def demo_demand_paging(size_mb: int = 256) -> None:
    size = size_mb * 1024 * 1024
    show_state("1. Baseline")
    # 申请 256MB 匿名虚拟地址映射，内核此时只建 VMA，不分配物理页帧！
    buf = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    show_state("2. After mmap(256MB)")

    # 每隔 4096 字节（1 个 Page）写 1 字节，强制触发全部 65536 次 Minor Page Fault
    mv = memoryview(buf)
    mv[::4096] = b"\x01" * (size // 4096)
    show_state("3. After touching pages")
    mv.release()
    buf.close()
    show_state("4. After munmap()")


def demo_file_read_vs_mmap(size_mb: int = 128) -> None:
    path = os.path.join(tempfile.gettempdir(), "fake_weights.bin")
    chunk = b"\xab" * (1024 * 1024)
    with open(path, "wb") as f:
        for _ in range(size_mb):
            f.write(chunk)

    # 方式 A：传统 read() 将内核 Page Cache 完整拷贝一份到用户态堆（RssAnon 暴涨）
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        raw = f.read()
        checksum_a = raw[0] + raw[-1]
    t_read = (time.perf_counter() - t0) * 1000
    show_state(f"5. read() {t_read:.1f}ms")
    del raw

    # 方式 B：mmap 零拷贝按需切片读取（只触发首尾 2 个 4KB 页映射，几乎不占 Anon 内存）
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            checksum_b = mm[0] + mm[-1]
            t_mmap = (time.perf_counter() - t0) * 1000
            show_state(f"6. mmap slice {t_mmap:.2f}ms")

    assert checksum_a == checksum_b
    os.remove(path)


if __name__ == "__main__":
    if sys.platform != "linux":
        print("请在 Linux 或 WSL2 环境中运行以观测 /proc/self/status 与 page faults。")
        sys.exit(0)

    signal.signal(signal.SIGTERM, lambda s, f: (print("Graceful SIGTERM caught!"), sys.exit(0)))
    demo_demand_paging(256)
    demo_file_read_vs_mmap(128)
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **OSTEP**（虚拟化与分页）、**CSAPP**（第 8 章信号/进程组与第 9 章虚拟内存）、**Brendan Gregg USE 方法论**，以及三大生产基础设施——**Firecracker（微虚机）**、**OpenHands（代码执行沙箱）**、**vLLM / LMCache（推理引擎 KV 卸载）**——合并到同一套 Linux 内核原语视图中，你会发现它们各自在压榨操作系统同一套核心机制的不同侧面：**进程树信号边界 + 虚拟内存按需分页（Page Table / Page Fault）+ 物理页钉住与回收（Pinned Memory / Ballooning / OOM Killer）**。

1. **按需分页（Demand Paging）与 CoW 的双刃剑本质**：
   - **正向威力（`safetensors` 与 Firecracker Snapshot）**：`mmap(..., MAP_PRIVATE)` 允许进程把 GB 级权重或 VM 内存快照瞬间映射到虚拟地址空间（`0` 字节预拷贝）；读操作共享同一份内核 Page Cache（多进程总 PSS 仅 1 份），写操作仅在触碰到的 4 KB 脏页上触发 Minor Page Fault 做写时复制。
   - **反向灾难（PyTorch `DataLoader` `fork`）**：Python 读取共享 `list`/`dict` 时高频改写 `ob_refcnt`，把原本只读的 Page Cache / 匿名页批量写脏触发 CoW 风暴，造成 8 Worker 内存翻 8 倍直至宿主机 OOM Killer 以退出码 `137` 强杀。
2. **页的可移动性契约（Pageable vs Host Pinned Memory）**：
   - 普通用户态堆内存（Pageable）随时可能被 Linux 内核迁移（NUMA/碎片整理）或换出到 Swap，GPU DMA 引擎**无法直接通过 PCIe 寻址**；调用 `cudaMemcpyAsync` 时驱动被迫在 CPU 端先同步拷贝进内部锁页暂存区（Staging Buffer），不仅吞吐减半，还会打断 CPU-GPU 异步重叠。
   - <strong>锁页内存（Host Pinned Memory，`cudaHostAlloc` / `mlock`）</strong>向内核立下契约：该物理页帧永不换出、永不迁移。GPU DMA 引擎可直接满速拉取 PCIe 带宽：

| Host 内存形态 | 内核可回收/换出 | PCIe Gen4 x16 实测 H2D/D2H 带宽 | 是否真正支持 `cudaMemcpyAsync` 异步重叠 | 生产核心风险 |
| :--- | :---: | :---: | :---: | :--- |
| **普通可分页内存（Pageable）** | 可换出/可迁移 | `~6–12 GB/s`（经 Staging 二次拷贝） | 否（CPU 端先同步拷贝到 Staging） | 延迟毛刺大、无法隐藏 PCIe 传输 |
| **锁页内存（Pinned / `cudaHostAlloc`）** | **不可换出（计入 `VmPin`）** | **`~24–27 GB/s`**（Gen5 x16 `~50–55 GB/s`） | **是**（GPU DMA 直传，与计算流重叠） | 过量锁页会挤死 Page Cache 诱发宿主机 OOM |
| **大页（THP `2 MB`）** | 视配置（`always` 会后台整理） | 提升 CPU 侧 TLB Reach 512× | 仅影响 CPU 页表遍历 | `always` 同步碎片整理可引发 `10–100 ms` 抖动 |

3. **进程组边界（Process Group）是沙箱防泄漏的最小单位**：CSAPP 第 8 章反复强调，Unix 信号既可以发给单个 `pid`，也可以发给整个进程组 `-pgid`。在 Coding Agent 沙箱里，命令经常以子 shell 启动后台守护进程或测试进程树，只杀单个 `pid` 必然产生孤儿泄漏；唯有 `setsid()` + `killpg()` 才能做到“整棵子树原子收割”。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `firecracker-microvm/firecracker`：按需分页快照恢复与 VirtIO 内存气球
- **关键模块路径**：
  - `src/vmm/src/persist.rs` 与 `src/vmm/src/vmm_config/snapshot.rs`（`MemBackendType::File` / `MemBackendType::Uffd`）
  - `src/vmm/src/vstate/memory.rs`（`GuestMemoryMmap`）
  - `src/vmm/src/devices/virtio/balloon/`（VirtIO Balloon 设备与 `madvise` 回收）
- **核心机制与工程取舍**：
  1. **毫秒级快照恢复（`mmap` Demand Paging vs `userfaultfd`）**：如果把一台 1 GB 内存的 MicroVM 快照从磁盘整块 `read()` 进 RAM，恢复耗时超过百毫秒。Firecracker 默认通过 `MemBackendType::File` 对内存快照文件执行 `mmap(MAP_PRIVATE)`——启动瞬间零字节读盘，Guest 真正访问到的代码页/数据页才触发缺页载入，且同一份模板快照派生出的 50 台 Agent MicroVM 在宿主机上**共享干净的 Page Cache**。在云端按需拉取远程快照场景下，则切换 `MemBackendType::Uffd` 将缺页事件通过 Linux `userfaultfd` 转发给用户态守护进程，实现跨网络按页懒加载（仅拉取热工作集即可在 `~5–20 ms` 内恢复执行）。
  2. **VirtIO Balloon 内存回收**：MicroVM 内的 Guest OS 释放内存后，宿主机并不知情（KVM 匿名页仍计入宿主机 RSS）。Firecracker 通过 VirtIO Balloon 驱动在 Guest 内膨胀“气球”分配并钉住空闲页，再把对应 Guest 物理页帧号告诉宿主机 VMM，由 VMM 对对应虚拟地址执行 `madvise(..., MADV_DONTNEED)` 将宿主机物理页帧立刻归还内核，大幅提高多租户超卖密度。

#### 2. `OpenHands/OpenHands`：代码沙箱中的进程组隔离与孤儿进程原子清理
- **关键模块路径**：
  - `openhands/runtime/utils/bash.py`（持久化 `BashSession` / PTY 与命令超时控制）
  - `openhands/runtime/action_execution_server.py`（沙箱内执行服务端与子进程清理）
- **核心机制与工程取舍**：
  - Coding Agent 在沙箱里经常执行 `npm run dev &`、`python -m http.server &` 或多线程 `pytest`。如果执行器只用 `subprocess.Popen(cmd)` 启动并在超时后调用 `proc.kill()`，内核只会向直接子进程（通常是 `/bin/sh`）发 `SIGKILL`，其派生的所有孙进程立刻变成孤儿被 PID 1 收养，继续占着监听端口、CPU 核与匿名内存，导致后续评测命令报 `Address already in use` 或超时连环崩。
  - **工业级铁律**：子进程启动时通过 `preexec_fn=os.setsid`（或 `start_new_session=True`）创建新会话与独立进程组（`PGID == child PID`）；一旦超时或会话关闭，先对**整个进程组**发送 `os.killpg(pgid, signal.SIGTERM)` 给宽限期刷新日志/锁，超时未退则立即 `os.killpg(pgid, signal.SIGKILL)`，并必须调用 `waitpid()` 回收退出码彻底消除僵尸进程（`Z` 状态）。

#### 3. `vllm-project/vllm` & `LMCache/LMCache`：Host Pinned Memory 池化与 PCIe KV 卸载
- **关键模块路径**：
  - `LMCache`：`lmcache/v1/memory_management.py`（`PinMemoryAllocator` / `MixedMemoryAllocator`）、`lmcache/v1/storage_backend/local_cpu_backend.py`（`LocalCPUBackend`）、`lmcache/v1/gpu_connector/`（批量异步 H2D/D2H 拷贝）
  - `vLLM`：`vllm/worker/cache_engine.py`（`swap_in` / `swap_out` 与 CPU `pin_memory=True` 交换空间）、`vllm/v1/kv_offload/` & `vllm/distributed/kv_transfer/`
  - `huggingface/safetensors`：`safetensors/src/tensor.rs`（零拷贝偏移解析）与 `bindings/python/py_src/safetensors/torch.py`
- **核心机制与工程取舍**：
  - **为什么 LMCache 要自研 `PinMemoryAllocator` 而不是随用随 `pin_memory=True`**：向 CUDA 驱动动态调用 `cudaHostAlloc` / `cudaFreeHost` 不仅涉及内核页表加锁（毫秒级开销），还会触发隐式设备同步。LMCache 在启动时一次性申请一块固定上限（如 `max_local_cpu_size = 32 GB`）的锁页内存大块并做内部 slab/chunk 切分复用：既把 PCIe KV 卸载/恢复吞吐拉满到硬件带宽上限（`~24+ GB/s`），又严格给 `VmPin` 封顶，防止把宿主机可回收内存挤干触发 OOM Killer。
  - **生产 GPU 节点的两大内核调优陷阱**：
    1. **必须关闭 Swap（`swapoff -a`）**：一旦推理节点的匿名页或卸载 KV 被换出到 SSD，一次 Major Page Fault 延迟飙升至 `50–200 µs`，TPOT 直接抖动上百倍；生产环境宁愿在 cgroup 内快速 OOM 重启也不允许 Swap 颠簸。
    2. **慎用全局 THP `always`**：建议设为 `madvise`（`/sys/kernel/mm/transparent_hugepage/enabled`），让真正需要大页的分配器按需申请，避免 `khugepaged` 同步内存紧缩在延迟敏感推理路径上制造几十毫秒的停顿毛刺。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点串联起操作系统课本（OSTEP/CSAPP）、生产可观测方法论（USE）与前沿系统论文（*Firecracker* NSDI 2020、*LMCache* 2025、*OpenHands* ICLR 2025）背后的共同内核基座：

- **可落地的排查基线（Brendan Gregg USE 清单）**：
  - 排查“显存正常但进程退出码 `137`”三连查：`dmesg -T | grep -i -E "oom|killed"`（确认是全局 OOM 还是 Memory cgroup OOM）→ `/proc/<pid>/smaps_rollup`（查 `Pss`、`Anonymous`、`Pss_File` 区分 CoW 膨胀与 Page Cache）→ `/proc/<pid>/status`（盯 `VmPin` 是否锁页过高、`Threads` 与 `FDSize` 是否泄漏）。
  - 排查“KV 卸载/数据加载慢”二连查：`vmstat 1`（确认 `si/so` 严格为 0，无 Swap 颠簸）→ `iostat -xz 1` 与 PCIe Pinned 带宽微基准（对比理论 PCIe 带宽与实测 H2D/D2H 吞吐）。
- **跨阶段精准衔接**：
  - **紧接下一跳（同阶段隔离层）**：进入 [container-primitives](/notes/00-foundations/container-primitives/)，把本节的 `clone()` 标志位、进程组与 OOM Killer 拓展为完整的 Namespaces、cgroups v2（`memory.max` / `memory.swap.max=0` / `pids.max`）与 seccomp 隔离体系。
  - **直通阶段 2（沙箱运行时）**：在 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) 中直接应用 `setsid`/`killpg` 孤儿进程收割与 cgroup OOM 围栏；在 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/) 中把 Firecracker 的 `mmap` 按需分页快照恢复与 `userfaultfd` 机制推进到毫秒级暖池调度。
  - **直通阶段 5（跨层 KV 卸载）**：在 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 中，本节的 Host Pinned Memory PCIe 传输带宽上限直接决定了“把多轮 Agent 等待期的 KV Cache 卸载到 CPU DRAM 再回传 vs 直接驱逐后重跑 Prefill”的精确耗时拐点！

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **开源教材** | *OSTEP*（Ch. 5–6, 13–20）& *CSAPP*（Ch. 8–9） | `clone()` 进程/线程模型、进程组信号、四级页表、TLB Reach、CoW 与 `mmap` | [OSTEP 免费全本](https://pages.cs.wisc.edu/~remzi/OSTEP/) |
| **工程指南** | Brendan Gregg *Linux Performance* & Linux Man-Pages | USE 性能排查方法论、`proc(5)` `smaps_rollup`/`VmPin`/`oom_score` 权威定义 | [brendangregg.com/linuxperf.html](https://www.brendangregg.com/linuxperf.html) |
| **标杆源码** | `huggingface/safetensors` | 8B Header + 原始二进制对齐格式与 `mmap` 零拷贝多进程共享物理页机制 | [safetensors/src/tensor.rs](https://github.com/huggingface/safetensors/blob/main/safetensors/src/tensor.rs) |
| **标杆源码 / 论文** | `firecracker-microvm/firecracker`（NSDI 2020） | `mmap(MAP_PRIVATE)` / `userfaultfd` 按需分页快照恢复与 VirtIO Balloon `MADV_DONTNEED` 回收 | [src/vmm/src/persist.rs](https://github.com/firecracker-microvm/firecracker/blob/main/src/vmm/src/persist.rs) / [balloon](https://github.com/firecracker-microvm/firecracker/tree/main/src/vmm/src/devices/virtio/balloon) |
| **标杆源码 / 论文** | `OpenHands/OpenHands`（ICLR 2025） | Coding Agent 沙箱内 `setsid` + `killpg` 进程组原子终止与防孤儿/端口泄漏设计 | [openhands/runtime/utils/bash.py](https://github.com/OpenHands/OpenHands/blob/main/openhands/runtime/utils/bash.py) |
| **标杆源码 / 论文** | `LMCache/LMCache`（2025）& `vllm-project/vllm` | 有界 `PinMemoryAllocator` 池化、Host Pinned vs Pageable PCIe DMA 带宽差异及 THP/Swap 治理 | [lmcache/v1/memory_management.py](https://github.com/LMCache/LMCache/blob/main/lmcache/v1/memory_management.py) / [vllm cache_engine.py](https://github.com/vllm-project/vllm/blob/main/vllm/worker/cache_engine.py) |

## 5. 知识掌握清单
- [ ] 讲清 Linux 中进程与线程通过 `clone()` 标志位共享/隔离哪些内核资源（VM、FD、信号、栈）
- [ ] 能根据退出码 `130`/`137`/`139`/`143` 立刻反推对应信号，并解释为何不能直接 `kill -9` 僵尸进程
- [ ] 能完整走通 x86-64 四级页表 + TLB 翻译流程，并用公式解释大页（THP）为何提升 TLB Reach
- [ ] 区分匿名页与文件页（Page Cache），能准确解读 `VSZ`、`RSS`、`PSS` 与 `MemAvailable` 的区别
- [ ] 理解 PyTorch `DataLoader` 使用 `fork()` 时为何因 Python 引用计数引发 CoW 内存翻倍
- [ ] 理解 Linux OOM Killer 的 `oom_score` 选杀机制，并能从 `dmesg` 读出被杀进程与内存现场
- [ ] 能画图对比 `read()`+`pickle` 与 `mmap`+`safetensors` 的内存拷贝次数与多进程共享物理页优势
- [ ] 熟练使用 `vmstat`、`iostat`、`strace`、`lsof`、`ss` 与 `nvidia-smi dmon` 组合排障

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 CPU 跨平台可跑，无需 root/Linux）**：打开 [`./labs/exercise.py`](./labs/exercise.py) 动手实现 `PageTableMMU` 虚拟页表/CoW 翻译器与 `diagnose_oom_candidates` OOM 选杀诊断器，运行 `python scripts/run-labs.py --node linux-process-mem` 验证通关；运行 `--mode bugs` 可复现多进程 RSS 误叠加与 `fork` CoW 爆炸陷阱（详见 [`./labs/README.md`](./labs/README.md)）。

### Lab 1：受控内存增长、CoW 放大与 OOM Killer 现场取证
- **目标文件**：`./labs/oom_observe.py` 与 `./labs/oom_report.md`
- **操作步骤（Linux / WSL2）**：
  1. 终端 A 运行监控：`vmstat 1`；终端 B 写一个脚本每秒追加分配 `32 MB` 字节数组并逐页写入（触发真实 `RssAnon` 增长），同时打印 `/proc/self/status` 中的 `VmRSS`。
  2. 为避免打垮整机桌面，使用 `systemd-run --user --scope -p MemoryMax=256M -p MemorySwapMax=0 python3 ./labs/oom_observe.py`（或 Docker `--memory=256m --memory-swap=256m`）将其关在 256 MB 笼子里运行。
  3. 记录脚本退出的精确退出码（`echo $?`），并用 `dmesg -T | tail -n 30` 摘录内核 OOM 日志写入 `./labs/oom_report.md`。
- **预期观察**：退出码精确为 `137`（`128 + 9`）；`dmesg` 中清晰出现 `Memory cgroup out of memory: Killed process <pid> (python3)` 以及当时的 `anon-rss` 数值；在触顶前 `vmstat` 的 `free` 下降但直至无页可回收才触发强杀。
- **常见踩坑**：在 Python 中只写 `bytearray(256 * 1024 * 1024)` 而不写入内容时，Linux 延迟分配（Overcommit）会让 `RSS` 几乎保持为 0，必须逐页触摸才会真正分配物理页帧。

### Lab 2：`strace` 透视 `import torch` 与 `safetensors` 权重加载的系统调用
- **目标文件**：`./labs/strace_weight_load.py` 与 `./labs/strace_notes.md`
- **操作步骤（Linux / WSL2）**：
  1. 用脚本生成一个包含 `500 MB` FP32 张量的 `model.pt`（`torch.save`）与 `model.safetensors`（`safetensors.torch.save_file`）。
  2. 分别执行：
     - `strace -c -f python3 -c "import torch; torch.load('model.pt', weights_only=True)"`
     - `strace -c -f python3 -c "from safetensors.torch import load_file; load_file('model.safetensors')"`
     - 再用 `strace -e trace=openat,mmap,read -f` 抓前 50 条关键调用，定位映射 `.safetensors` 的那一行 `mmap(...)` 系统调用。
  3. 额外运行 `strace -c python3 -c "import torch"`，观察单次导入 PyTorch 竟然触发了多少次 `openat`/`stat`/`mmap`。
- **预期观察**：`load_file('model.safetensors')` 几乎没有大块 `read()` 调用，核心是一次按文件大小执行的 `mmap(..., PROT_READ, MAP_PRIVATE, fd, 0)`；总耗时显著低于 `torch.load`。
- **常见踩坑**：在未清缓存时第二次测试受 Page Cache 命中加速，横向对比磁盘冷读性能需关注首次加载或区分热缓存（Page Cache 命中）下的内存拷贝开销。

## 7. 过关自检题（含折叠参考要点）

1. **为什么 `safetensors` 配合 `mmap` 加载大模型权重比传统 `pickle`（`torch.load`）快得多，且在多卡张量并行（TP）场景下能极大节省宿主机内存？**

<details>
<summary>参考思路与关键要点</summary>

- **零拷贝**：`safetensors` 把元数据 JSON 与对齐的原始张量二进制分开存放，通过 `mmap` 直接把文件页映射到进程虚拟地址空间，省去了“Page Cache → 用户缓冲 → Tensor 堆内存”的多次 CPU 拷贝和 Python 对象图反序列化。
- **按需切片加载（Demand Paging）**：在 4 卡/8 卡 TP 启动时，每个 Rank 只需要加载权重矩阵的 $1/N$ 分片，`mmap` 配合切片读取仅触发该分片对应磁盘页的缺页中断，完全不读其他分片。
- **物理页共享**：若多进程访问同一份未修改的只读权重页，操作系统页表将其指向同一份内核 Page Cache，总物理内存占用（PSS 之和）只有 1 份而非 $N$ 份，且彻底规避了 `pickle` 反序列化执行恶意代码的漏洞。

</details>

2. **`SIGTERM` 与 `SIGKILL` 有什么本质区别？为什么 Agent 沙箱和异步推理服务关闭时要优先发 `SIGTERM` 给宽限期，超时后再升级 `SIGKILL`？**

<details>
<summary>参考思路与关键要点</summary>

- `SIGTERM (15)` 是**可被用户态进程捕获、阻塞或忽略**的“礼貌终止”信号；`SIGKILL (9)` 由内核直接强制销毁进程，**无法被任何用户态信号处理器拦截**。
- 优先发送 `SIGTERM` 能让服务或沙箱有机会执行优雅停机（Graceful Shutdown）：排空正在进行的 SSE 流式响应、把 Checkpoint/SQLite WAL 刷盘、向注册中心摘流、释放锁和临时文件、终止自己的子进程组。
- 如果进程陷入死循环、死锁或处于不可中断阻塞，宽限期（如 5–10 秒）到期后必须升级 `SIGKILL` 兜底，确保资源必定被回收，避免僵尸/失控任务拖死宿主机。

</details>

3. **在 Linux GPU 服务器上敲 `free -h`，发现 `free` 只剩几百 MB 但服务跑得很稳也没触发 OOM，为什么排查内存压力必须看 `available` 而不是 `free`？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 内核的哲学是 **“空闲的 RAM 就是浪费的 RAM”**。只要系统有空闲内存，内核就会把读取过的数据集、权重文件、日志文件积极缓存进 **Page Cache（`buff/cache`）** 以加速后续 IO，因此运行一段时间的服务器 `MemFree` 往往很小。
- 这些干净的文件页（Clean Page Cache）和可回收内核对象（`SReclaimable`）在应用程序需要新内存时可被内核瞬间回收释放，并不会导致 OOM。
- `/proc/meminfo` 的 `MemAvailable`（即 `free -h` 的 `available` 列）已扣除了系统保留水位线并计入了可无痛回收的缓存，因此它才是衡量距离真正内存耗尽（OOM）的真实余量指标。

</details>

4. **为什么在 Linux 上跑 PyTorch `DataLoader(num_workers=8)` 时，即使所有 Worker 都只读一个共享的 Python 列表（如百万条样本路径），宿主机内存仍然会随着训练步数缓慢爬升直至 OOM？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 默认使用 `fork()` 启动 Worker，利用写时复制（Copy-on-Write）共享父进程物理页——只有某页发生**写操作**时，内核才复制该 4 KB 页。
- 然而 CPython 的内存管理基于引用计数（`PyObject->ob_refcnt`），每次在 Worker 中读取列表里的 Python 字符串或对象，解释器都会执行 `Py_INCREF` / `Py_DECREF`，**这在内存层面属于写操作**！于是原本只读的共享页被一个个“写脏”，触发 CoW 物理页复制，8 个 Worker 最终把父进程内存复制出近 8 份。
- **工程解法**：不要把巨型 Python `list`/`dict` 留给 `fork` 子进程读取，改为存储为连续内存的 `NumPy` 数组、`torch.Tensor`、内存映射文件（`mmap` / LMDB / Arrow），或使用 `multiprocessing_context="spawn"`。

</details>

5. **同样是调用 `malloc(1 GB)` 或 `mmap(1 GB)`，为什么进程 `VSZ` 立刻增加了 1 GB，但 `RSS` 几乎不变？这给容器/训练节点的内存监控带来了什么隐患？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 默认启用**按需分页（Demand Paging）与内存超发（Overcommit）**：`mmap` 仅在内核进程描述符里新增一段虚拟内存区域（`vm_area_struct`），并不立刻分配物理页帧（只涨 `VSZ`）。直到 CPU 首次读写具体虚拟地址触发缺页异常（Minor Page Fault），内核才按 4 KB（或 2 MB 大页）真正分配物理页并计入 `RSS`。
- **隐患**：如果服务在启动阶段只“预分配”了缓冲区但未触摸初始化，启动自检时 `RSS` 看似安全，等到线上高流量真正首次写入这些页面时，物理内存瞬间飙升并可能触发猝不及防的 OOM Killer 强杀。

</details>
