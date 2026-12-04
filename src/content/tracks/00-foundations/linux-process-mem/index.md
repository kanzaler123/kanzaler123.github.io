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

> **章节定位**：无论是后续构建不可信代码执行沙箱，还是排查大模型训练/推理中的“显存明明还剩一半，进程却以退出码 `137` 暴毙”、`DataLoader` 内存随 Epoch 线性膨胀以及多卡慢节点 IO 抖动，底层全部落在 Linux **进程模型与信号边界**、**四级虚拟内存页表与 TLB**、**写时复制（CoW）**、**`mmap` 按需零拷贝分页**以及 **OOM Killer 回收契约**这五根承重柱上。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话白话本质

Linux 内核对每个程序撒了两个善意且极其高效的“谎言”：**时间谎言**（每个进程以为自己独占 CPU，实际由调度器按微秒/毫秒切分）与**空间谎言**（每个进程以为自己独占从 `0x0` 到 `128 TB` 的连续大内存，实际全靠硬件 MMU 与内核页表按 `4 KB` 碎片偷偷拼装并在第一次触碰时临时分配）。

### 0.2 生活类比：超高层写字楼的物业经理

把操作系统想象成一栋超高层写字楼的**物业经理**，每个运行中的程序（进程）都是一家租户：

- **虚拟内存（画大饼合同 `VSZ`）vs 物理内存（真占到的工位 `RSS`）**：你跟物业签了一张“我要 100 间办公室”的意向单（`mmap` / `malloc`），物业根本不会立刻腾空 100 间房——而是等你员工**第一脚踩进去坐下**那一刻（按需分页 Demand Paging），才临时给你批一间真工位。
- **写时复制（CoW / 共享白板）**：一家公司复制出 8 个分部（`fork`），一开始大家都共用同一块参考白板不占额外空间；但只要谁往白板上**写了一笔**（哪怕只是 Python 解释器偷偷改了对象引用计数 `+1`），物业立刻把整块 `4 KB` 白板复印一份给他私用。
- **`mmap` 公共图书馆（零拷贝共享权重）**：传统 `read()` 相当于把 14 GB 百科全书复印一本搬回自己工位（多占一份 RAM 且拷贝极慢）；`mmap` 则直接给你发图书馆阅览室门禁卡，8 个进程共读同一排书架上的物理书页（Page Cache），读到哪一页才把那一页搬上架。
- **OOM Killer（物业断电清场，退出码 `137`）**：如果整栋楼工位全满了，物业会给每家公司按“占了多少真工位 + 保护权重”打分，直接对分最高的那家拉闸强杀（发送不可拦截的 `SIGKILL`，退出码 `128 + 9 = 137`）。

### 0.3 极简可跑玩具（16 行 Python 验证按需分页与缺页分配）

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

# 假装向系统预约了 100 MB（VSZ=100MB），但真正只摸了 2 个地址 -> RSS 只有 4 KB！
print(read_or_write(0x1004))  # 第 1 次摸第 1 页：触发缺页
print(read_or_write(0x1080))  # 同页内偏移：直接命中，不新占内存
print(f"真实占用物理内存 RSS = {len(page_table) * 4} KB")
```

**进入本节前记住这 3 个词**：
1. **页表与缺页（按需分页）**：程序拿到的地址全是“虚拟门牌号”，真正读写时才由 CPU/内核翻译并分配 `4 KB` 真实物理页。
2. **`VSZ` / `RSS` / `PSS`**：`VSZ` 是预约额度，`RSS` 是当前占的真内存（重复算共享页），`PSS` 才是多进程平摊后的真实账单。
3. **退出码 `137`（`SIGKILL`）**：GPU 显存没满进程却暴毙，十有八九是宿主机内存或 cgroup 限额超限被 OOM Killer 强杀。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 内核真相（Reality） | 生产排障第一反应 |
| :--- | :--- | :--- |
| **误区 1**：“GPU 显存还剩一半，训练/推理进程以退出码 `137` 突然崩了，一定是 CUDA OOM 或驱动 Bug。” | CUDA 显存耗尽会抛出 Python 异常 `torch.OutOfMemoryError`（进程通常返回退出码 `1`）；而 **`137 = 128 + 9`** 是 Linux 内核或容器 cgroup 向进程发送了不可捕获的 `SIGKILL`，属于**宿主机 Host RAM 耗尽**（常见于 DataLoader CoW 膨胀、锁页内存 `VmPin` 失控或 `/dev/shm` 打满）。 | 立刻执行 `dmesg -T \| grep -i -E "oom\|killed"`，不要只盯着 `nvidia-smi`。 |
| **误区 2**：“执行 `free -h` 看到 `free` 只剩几百 MB，机器马上要 OOM 挂掉了；排查多进程内存就把 `ps aux` 的 `RSS` 全部加起来。” | Linux 的内存哲学是“空闲 RAM 即浪费”，内核会把读过的数据集与模型权重塞进 **Page Cache**，这些干净文件页可瞬间无痛回收，真余量必须看 **`MemAvailable`**。同理，8 个进程共享 `mmap` 的 14 GB 权重时每个进程 `RSS` 都是 14 GB，直接相加会荒谬地算出 112 GB，真实总内存必须对 **`PSS`** 求和。 | 看整机余量看 `free -h` 的 **`available`** 列；算多进程总账看 `smem` 或 `/proc/<pid>/smaps_rollup` 的 **`Pss`**。 |
| **误区 3**：“Linux 上 `fork()` 启动多进程支持写时复制（CoW），只要子进程只读父进程的 Python `list`/`dict`，就不会增加一丁点物理内存。” | CoW 确实在硬件页表级按“写操作”触发，但 CPython 对象头里紧挨着对象数据存着引用计数 **`ob_refcnt`**！哪怕子进程仅仅执行 `x = my_list[i]` 读一次元素，CPython 字节码也会执行 `Py_INCREF` 改写 `ob_refcnt`——在 CPU 看来这就是一次**内存写操作**，立刻触发 CoW 整页拷贝，8 个 Worker 把共享列表复制出 8 份！ | 多进程只读元数据必须存入无 Python 对象头的扁平结构（`np.ndarray` / `torch.Tensor` / Apache Arrow / LMDB / `mmap`），或改用 `spawn`。 |

---

## 1. 为什么必须解决它？（第一性原理、硬件延迟账本与全景架构）

做 AI Infra 的工程师几乎都撞过这四堵墙，且翻遍 PyTorch 或 vLLM 上层 API 文档根本找不到根因：

1. **PyTorch `DataLoader` 的写时复制（CoW）内存爆炸**：在 Linux 上启动 `DataLoader(num_workers=8)` 默认采用 `fork()`。表面上子进程共享父进程内存，但 Python 对象每次被访问都会修改引用计数 `ob_refcnt`——哪怕只是**只读**一个 2.4 GB 的 Python `list`/`dict` 样本索引，也会触发近 500 万次 Linux **Copy-on-Write 缺页异常**，把 4 KB 物理页整页复制 8 份，总物理内存瞬间从 `2.4 GB` 飙升至 `21.6 GB` 打爆宿主机 RAM，被内核 OOM Killer 以 `SIGKILL`（退出码 `137`）强杀，此时 `nvidia-smi` 显示显存完全正常！
2. **大模型权重加载慢与多卡内存翻倍**：一个 14 GB 的 7B/8B BF16 权重文件，如果用传统 `torch.load`（`pickle`），内核先从 NVMe DMA 读入 Page Cache，再 CPU 拷贝到用户态缓冲区，再反序列化构造张量，宿主机峰值内存飙到 `28–42 GB`（TP=8 时甚至飙到 `112 GB+`）且冷启耗时数十秒；而 `safetensors` / GGUF 配合 `mmap` 仅需 `< 1 s` 完成映射，多卡张量并行（TP=4/8）只按需缺页读入各自 `1/N` 分片，且共享同一份物理 Page Cache。
3. **Agent 沙箱孤儿/僵尸进程与文件描述符泄漏**：Coding Agent 运行时不断派生 `bash` → `pytest` / `uvicorn` 多层子进程树。如果执行器只对直接子进程调用 `proc.kill()` 而不按进程组（`PGID`）走 `SIGTERM -> SIGKILL` 清理，也不 `waitpid()` 回收退出状态，孙进程会变成孤儿继续占满 GPU 显存和监听端口，僵尸进程（`Z` 状态）和未关闭的 FD 很快打满 `ulimit -n`（默认仅 `1024`）把宿主机拖垮。
4. **KV Cache 卸载与锁页内存（Pinned Memory）/ Swap 颠簸**：在长上下文推理（vLLM / LMCache）中，把 KV Cache 卸载到 CPU DRAM 时，普通可分页内存（Pageable）因驱动必须经 Staging Buffer 二次拷贝导致 PCIe 带宽腰斩（`6–12 GB/s` vs 锁页 `24–27 GB/s`）；但如果盲目 `cudaHostAlloc` 锁页不封顶，就会把宿主机可回收 Page Cache 挤干触发全局 OOM；而一旦节点没关 Swap，一次换出后的硬缺页延迟飙升至 `50–200 µs`，TPOT 尾延迟瞬间爆炸上百倍。

理解硬件与内核操作的数量级差异（延迟账本），是定位一切慢节点与抖动的第一性原理：

| 硬件 / 内核操作 | 典型耗时（延迟量级） | 相对 L1 Cache 倍率 | AI Infra 关键工程影响 |
| :--- | :---: | :---: | :--- |
| **L1 Data Cache 命中** | `~1 ns` | `1×` | 寄存器与热标量计算基线 |
| **L3 Cache 命中** | `~12–18 ns` | `~15×` | CPU Tokenizer / 轻量调度数据结构工作集 |
| **主存 DRAM 随机访问（TLB Hit）** | `~80–100 ns` | `~100×` | 常规 Host Tensor 访问基线 |
| **L2 TLB Miss（4 级硬件 Page Walk）** | `~20–50 ns`（额外惩罚） | `+30×` | 4 KB 页覆盖 14 GB 权重时高频触发，2 MB 大页可降 512× |
| **Linux 系统调用（Syscall 往返）** | `~150–400 ns` | `~300×` | 高频小块 `read()` / `stat()` / `clock_gettime` 吞吐杀手 |
| **软缺页（Minor Page Fault，建页表）** | `~1–3 µs` | `~2,000×` | `mmap` 首次触摸匿名页/命中 Page Cache 时发生 |
| **CoW 缺页（分配 + 拷贝 4 KB 页）** | `~2–5 µs` | `~4,000×` | DataLoader `fork` 触发 500 万次 CoW 可纯耗 15 秒 CPU |
| **硬缺页（Major Page Fault，NVMe 读盘）** | `~50–200 µs` | `~100,000×` | 冷读权重或 **Swap 换入颠簸**，直接击穿 TPOT SLO |
| **PCIe Gen4 x16 DMA（Host Pinned → GPU）** | `~24–27 GB/s`（1 MB 约 `38 µs`） | — | `cudaHostAlloc` 锁页才可满速异步重叠；Pageable 仅 `6–12 GB/s` |

```mermaid
flowchart TD
    subgraph VA["User Virtual Address Space (48-bit Canonical VA)"]
        P1["Process A (TP Rank 0 / Parent)"]
        P2["Process B (TP Rank 1 / fork Child)"]
    end

    subgraph MMU["CPU Hardware MMU & Kernel VMM"]
        TLB["L1/L2 TLB Cache (Hot VA -> PA)"]
        PT["4-Level Page Table (PGD -> P4D -> PUD -> PMD -> PTE)"]
        PF["Page Fault Handler (do_anonymous_page / do_wp_page / filemap_fault)"]
        OOM["OOM Killer (oom_badness -> SIGKILL Exit 137)"]
    end

    subgraph RAM["Physical Host DRAM"]
        ANON["Anonymous Pages (Heap / Stack / CoW Private Copies)"]
        PIN["Host Pinned Pages (VmPin / cudaHostAlloc Slab Pool)"]
        PC["File-Backed Page Cache (Shared safetensors / GGUF Pages)"]
    end

    DISK["NVMe SSD (model.safetensors / Dataset)"]
    GPU["GPU HBM (PCIe Gen4/Gen5 DMA Engine)"]

    P1 -->|"VA Access (Read/Write)"| TLB
    P2 -->|"mmap(MAP_PRIVATE) / fork() CoW"| TLB
    TLB -->|"TLB Miss (~20-50ns)"| PT
    PT -->|"Not Present or Write on CoW PTE"| PF
    PF -->|"Demand Page / CoW Copy (~2-5us)"| ANON
    PF -->|"Zero-Copy Shared PTE"| PC
    PF -->|"Reclaim Failed (No Free RAM)"| OOM
    PC <-->|"Major Page Fault DMA (~50-200us)"| DISK
    PIN <-->|"Async H2D/D2H (~25-55 GB/s)"| GPU
    ANON -.->|"Slow Staging Copy (~6-12 GB/s)"| GPU
```

---

## 2. 核心原理深挖

### 2.1 进程、线程、进程组、会话与 POSIX 信号生命周期

#### 1. `clone(2)` 统一视图：`fork()`、`vfork()`、`execve()` 与线程的内核真相

在 Linux 内核视角中，进程与线程并没有本质割裂，它们都由同一个调度实体结构体 `struct task_struct` 表示，且全部经由 **`clone(2)`**（现代 glibc 为 `clone3(2)`）系统调用创建，区别仅在于传递给内核的共享标志位掩码：

| 创建接口 | 关键 `clone()` 标志位 | 虚拟地址空间 (`mm_struct`) | 文件描述符表 (`files_struct`) | 信号处理器表 (`sighand_struct`) | 工程代价与典型陷阱 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`fork()`** | `SIGCHLD`（无 `CLONE_VM`） | **独立拷贝页表**（物理页标 CoW 共享） | 复制表项（共享底层 `struct file` 偏移） | 独立拷贝 | 64 GB 大进程仅复制页表 `VmPTE` 就需 `128 MB` 元数据，耗时数十毫秒且停顿父进程 |
| **`pthread_create()`** | `CLONE_VM \| CLONE_FILES \| CLONE_SIGHAND \| CLONE_THREAD \| CLONE_FS` | **完全共享** | **完全共享** | **完全共享** | 同进程内任一线程 `close(fd)` 或触发 `SIGSEGV` 会连累全进程；各自仅独立内核栈/用户栈 |
| **`vfork()` / `posix_spawn()`** | `CLONE_VM \| CLONE_VFORK \| SIGCHLD` | 暂借父进程 `mm` 直至 `execve()` | 独立/按 `O_CLOEXEC` 关闭 | 独立 | 启动外部命令的工业首选：完全绕过页表复制，64 GB 推理进程也能在 `< 0.5 ms` 内拉起子命令 |
| **`execve()`** | 原地替换当前进程镜像 | **销毁旧页表，重建新 ELF 映射** | 保留未标 `O_CLOEXEC` 的 FD！ | 自定义处理器重置为默认 | PID 不变，但代码段/堆/栈全换；Python `subprocess` 默认 `close_fds=True` 防 FD 泄漏 |

> **关键细节：为何在 100 GB 内存的推理服务里直接 `os.fork()` 会报 `ENOMEM` 甚至卡死？**
> 哪怕你开启了 CoW，`fork()` 依然必须把父进程所有**页表本身**（`VmPTE`）复制一份。一个常驻 64 GB 匿名页（4 KB 页）的进程，仅叶级 PTE 就高达 $64\text{ GB} / 4\text{ KB} \times 8\text{ B} = 128\text{ MB}$！同时在严格 Overcommit 模式（`vm.overcommit_memory=2`）下，内核认为子进程最坏可能写脏全部 64 GB，会直接拒绝 `fork()` 返回 `ENOMEM`。而且在**多线程进程**（PyTorch / CUDA / gRPC 都是多线程）中调用 `fork()` 是著名死锁温床：子进程只克隆了发起 `fork()` 的那一条线程，其他线程持有的 `malloc` 堆锁或 CUDA 驱动互斥锁在子进程里永远不会有人释放！因此 **CUDA 初始化后严禁 `fork()`**，必须用 `spawn` 或 `posix_spawn`。

#### 2. 文件描述符三层结构与 `ulimit -n` 泄漏模型

每个进程维护一张 **文件描述符表（FD Table）**，Linux 采用三层间接寻址：

```text
Process A FD Table            Kernel Open File Table (struct file)       Inode / Kernel Object
+-----+-----------+           +----------------------------------+       +-------------------------+
| fd 0| stdin  ---+---------> | flags=O_RDONLY, offset=0         | ----> | /dev/pts/0 (TTY)        |
| fd 3| weights --+---------> | flags=O_RDONLY, offset=4096      | ----> | inode #98211 (.st file) |
| fd 4| gpu_dev --+----+      +----------------------------------+       +-------------------------+
+-----+-----------+    |
                       +----> +----------------------------------+       +-------------------------+
Process B (forked)     |      | flags=O_RDWR, refcnt=2           | ----> | /dev/nvidia0 (Char Dev) |
+-----+-----------+    |      +----------------------------------+       +-------------------------+
| fd 4| gpu_dev --+----+  <-- 注意：fork 继承共享同一个 struct file，父子进程并发 read() 会互相推进 offset！
+-----+-----------+
```

高并发推理网关常因默认软限制 `ulimit -n 1024` 不够用而报 `OSError: [Errno 24] Too many open files`（每个 SSE 长连接、每个本地文件、每个 `epoll` 实例、每个管道 `pipe()` 都消耗 FD）。生产推理节点必须将 `LimitNOFILE=1048576` 写入 systemd unit 或容器配置。

#### 3. 进程组（PGID）、会话（SID）、孤儿收养与僵尸（Zombie）收割

Linux 用三级树状拓扑管理作业控制与信号广播边界：

- **Session（会话，`SID`）**：由 `setsid()` 创建，包含一个或多个进程组。终端关闭时内核向会话首进程发送 `SIGHUP`。
- **Process Group（进程组，`PGID`）**：一组协作进程的原子集合（例如 `bash -c "python worker.py & sleep 60"` 中的 `bash`、`python`、`sleep` 默认共享同一个 `PGID`）。通过 **`kill(-pgid, sig)`**（Python 中为 **`os.killpg(pgid, sig)`**）可由内核一次性向组内**所有**进程原子投递信号。
- **孤儿进程（Orphan）**：父进程先于子进程退出时，子进程并未死亡，而是立刻被其最近的 **Subreaper**（通过 `prctl(PR_SET_CHILD_SUBREAPER)` 注册）或当前 PID Namespace 的 **`PID 1`** 收养继续运行。如果该孤儿持有 GPU Context 或监听了 TCP 8000 端口，就会造成永久性资源泄漏。
- **僵尸进程（Zombie，`Z` 状态）**：子进程已执行 `exit()`，其全部用户态内存（RSS）、打开的 FD 均已被内核释放，但内核必须保留其 `task_struct` 骨架与退出码，等待父进程调用 `waitpid(2)` 取走尸检报告。它几乎不占 RAM，却死占宝贵的 PID 号（和 cgroup `pids.current` 配额！），且**对僵尸进程发 `kill -9` 完全无效**（它已经死了，无法再响应信号），唯一办法是让父进程 `waitpid()` 或杀掉失职的父进程交由 PID 1 回收。

#### 4. POSIX 信号、退出码 `128 + N` 铁律与不可中断睡眠（`D` 状态）

<strong>信号（Signal）</strong>是内核向进程投递的异步软件中断。当进程因未捕获的信号被内核终止时，POSIX Shell 约定将退出码编码为 **`128 + signum`**（内核 `waitpid` 的 `status` 低 7 位存放信号号）：

| 信号名 | 编号 `N` | 可否捕获/阻塞 | 默认行为 | Shell 退出码 (`128+N`) | AI Infra 常见触发场景与工程含义 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `SIGINT` | `2` | 可捕获 | 终止进程 | **`130`** | 终端 `Ctrl+C` 中断训练脚本，适合触发临时 Checkpoint 保存 |
| `SIGKILL` | `9` | **不可捕获/不可阻塞/不可忽略** | 内核立刻强杀 | **`137`** | **Linux OOM Killer** / cgroup `memory.max` 超限 / `kill -9` / K8s 宽限期满强杀 |
| `SIGSEGV` | `11` | 可捕获（极难恢复） | 终止 + Core Dump | **`139`** | C++/CUDA/Triton 扩展空指针解引用、非法越界访问或写只读页（非 CoW） |
| `SIGPIPE` | `13` | 可捕获/可忽略 | 终止进程 | **`141`** | 客户端提前断开 SSE/HTTP 流，服务端继续向已关闭 Socket 写数据（Python 默认忽略转 `BrokenPipeError`） |
| `SIGTERM` | `15` | 可捕获 | 优雅终止 | **`143`** | `docker stop` / K8s Pod 驱逐 / Agent 沙箱超时通知；必须在此排空请求并清理子进程组 |
| `SIGCHLD` | `17` | 可捕获 | 默认忽略 | — | 任一子进程终止或暂停，内核通知父进程立刻 `waitpid(-1, WNOHANG)` 回收僵尸 |
| `SIGSTOP` / `SIGCONT` | `19` / `18` | `SIGSTOP` 不可捕获 | 冻结 / 恢复调度 | — | 调试器暂停或容器冻结（现代生产用 cgroups v2 `cgroup.freeze` 替代） |

> **为什么有时连 `kill -9` 都杀不死一个进程？**
> 只有两种合法情况：（1）该进程已经是 **`Z`（Zombie）** 状态，早已死亡只等父进程收尸；（2）该进程处于 **`D`（Uninterruptible Sleep，不可中断内核睡眠）** 状态——常见于 NFS/Lustre 共享存储挂死、损坏的 NVMe 块设备 IO 或卡死的 GPU 内核驱动 `ioctl`。Linux 信号只在进程**从内核态返回用户态**（或被 `TASK_INTERRUPTIBLE` 唤醒）时才会被检查处理；处于 `TASK_UNINTERRUPTIBLE` 的进程正在等待底层硬件/锁完成，即使内核已把 `SIGKILL` 挂到它的 `pending` 队列里，也必须等到驱动返回才能死去！

---

### 2.2 虚拟内存、x86-64 四级页表（PGD→P4D→PUD→PMD→PTE）、TLB 与大页

#### 1. x86-64 虚拟地址空间与多级页表硬核架构

在 64 位 x86-64 处理器上，绝大多数服务器启用 **48 位虚拟地址**（总计 $2^{48} = 256\text{ TB}$：低 `128 TB` `0x0000_0000_0000_0000`–`0x0000_7FFF_FFFF_FFFF` 归用户态，高 `128 TB` `0xFFFF_8000_0000_0000`–`0xFFFF_FFFF_FFFF_FFFF` 归内核态；支持 LA57 的新一代 Xeon/EPYC 可扩展至 57 位 5 级页表，Linux 内核统一抽象为 5 级 **`PGD → P4D → PUD → PMD → PTE`**，在 48 位机器上将 `P4D` 编译期折叠为透明直通层）。

每一级页表恰好占用 **1 个 4 KB 物理页**，包含 `512` 条 `8 Bytes`（64 位）的页表项（$512 \times 8\text{ B} = 4096\text{ B}$，对应 $2^9 = 512$ 恰好消耗 9 位索引！）。CPU 硬件 MMU（Page Table Walker）根据控制寄存器 **`CR3`**（保存当前进程 `PGD` 顶级页表的物理基地址，进程上下文切换时内核刷新 `CR3`）自动完成翻译：

```text
64-bit x86-64 Canonical Virtual Address (48-bit active, 4 KB Page):
+------------------+-----------+-----------+-----------+-----------+--------------+
|  Sign-Extension  |  PGD Idx  |  PUD Idx  |  PMD Idx  |  PTE Idx  |  Page Offset |
|    Bits 63:48    | Bits 47:39| Bits 38:30| Bits 29:21| Bits 20:12|  Bits 11:0   |
|    (16 bits)     |  (9 bits) |  (9 bits) |  (9 bits) |  (9 bits) |  (12 bits)   |
+------------------+-----+-----+-----+-----+-----+-----+-----+-----+------+-------+
                         |           |           |           |            |
   CR3 (Phys Base)       |           |           |           |            |
      |                  v           |           |           |            |
      +------------> [ PGD Page ]    |           |           |            |
                     (512 x 8B)      |           |           |            |
                         | *(P4D folded on 48-bit VA)        |            |
                         +---------> [ PUD Page ]            |            |
                                     (512 x 8B)  |           |            |
                                                 +---------> [ PMD Page ] |
                                                             (512 x 8B)   | (若 PMD.PS=1, 此处直出 2MB 大页!)
                                                                 |        |
                                                                 +------> [ PTE Page ]
                                                                          (512 x 8B)
                                                                              |
       PTE 64-bit Layout:                                                     v
       [63: NX | 51:12 Physical Frame Number (PFN) | 6:D | 5:A | 2:U/S | 1:R/W | 0:P]
                                                                              |
       Final Physical Address (PA) = (PFN << 12) | Page_Offset[11:0]  <-------+
```

**PTE 权限标志位如何驱动整个现代操作系统黑魔法？**
- **`P`（Present，Bit 0）**：为 `0` 时访问即触发 CPU `#PF`（Page Fault）异常陷入内核。**按需分页（Demand Paging）** 与 **`mmap` 懒加载** 的全部秘密就是初始把 `P = 0`，等第一次读写再分配物理页帧并将 `P` 置 `1`！
- **`R/W`（Read/Write，Bit 1）**：为 `0` 时写操作触发 `#PF` 异常。**写时复制（CoW）** 的全部秘密就是 `fork()` 时把父子两方原本可写的 PTE 的 `R/W` 清零（标只读），但保留 VMA（`vm_area_struct`）上的 `VM_WRITE` 权限；一旦任一方写入，硬件触发 `#PF`，内核检查“VMA 允许写但 PTE 是只读”就立刻识别出这是 CoW，分配新物理页、拷贝 4 KB 内容、恢复 `R/W = 1` 并返回用户态继续执行！如果 VMA 本身也禁止写（如修改代码段或越界空指针），内核才向进程发 **`SIGSEGV`（退出码 `139`）**。
- **`A` / `D`（Accessed / Dirty，Bits 5/6）**：由 CPU 硬件自动置位，内核页面回收线程（`kswapd` / MGLRU）靠 `A` 位判断冷热页、靠 `D` 位判断文件页是否需要回写磁盘。
- **`NX`（No-Execute，Bit 63）**：标记堆和栈不可执行，阻断经典缓冲区溢出 Shellcode 注入。

#### 2. TLB（Translation Lookaside Buffer）与大页（HugePages / THP）

如果没有缓存，CPU 每执行一条访存指令就要先做 **4 次额外的 DRAM 内存读取**去查 4 级页表（访存变慢 5 倍！）。因此 CPU 核心内置了高速相联缓存 **TLB**（分 L1 dTLB/iTLB 和共享 L2 STLB），直接缓存近期热点 `VPN → PFN` 映射。TLB 一次能无惩罚覆盖的热内存上限称为 **TLB Reach**：

$$
\text{TLB Reach} = N_{\text{TLB}} \times \text{PageSize}
$$

- **标准 `4 KB` 页**：现代服务器 CPU（如 Intel Sapphire Rapids / AMD EPYC Genoa）L2 TLB 约有 $1024\text{–}2048$ 项，覆盖上限仅 **`4–8 MB`**。面对几十 GB 的 KV Cache、Embedding 表或 CPU 预处理大张量，TLB 命中率会雪崩式暴跌（TLB Thrashing），每步都触发 4 级硬件 Page Walk（额外 `+20–50 ns` 延迟）并污染宝贵的 L1/L2 数据缓存。
- **`2 MB` 大页（PMD 级直出，`PS=1`）**：只需走 3 级页表，且同样 `1024` 项 TLB 的覆盖范围瞬间放大 **512 倍** 至 **`2 GB`**，页表本身内存占用也骤降 **512 倍**！
- **`1 GB` 巨页（PUD 级直出，`PS=1`）**：仅需 2 级页表，适合超大规模固定内存池（如 DPDK、数据库缓冲池或大型静态权重驻留），需内核启动参数 `hugepagesz=1G` 预留。
- **透明大页（THP）生产陷阱**：Linux 默认透明大页开关位于 `/sys/kernel/mm/transparent_hugepage/enabled`。若设为 **`always`**，在内存碎片化时内核会同步阻塞应用线程执行内存紧缩（Compaction）来凑连续 2 MB 物理页，给低延迟推理服务（vLLM / Redis / 向量库）制造 `10–100 ms` 尾延迟毛刺；且 CoW 时一次写脏复制的不是 4 KB 而是整整 **2 MB**（写放大 **512×**！）。**生产黄金配置为 `madvise`**，让 jemalloc / PyTorch / JVM 按需通过 `madvise(MADV_HUGEPAGE)` 精准申请，兼顾高 TLB 命中与零长尾抖动。

#### 3. 物理页分类与内存观测指标全家桶（`VSZ` / `RSS` / `PSS` / `USS` / `MemAvailable`）

排查任何 Linux 内存疑难杂症，第一步必须区分物理页的**四大归属**：

1. **匿名页（Anonymous Pages，`RssAnon`）**：进程堆（`brk`/`mmap`）、栈、PyTorch CPU 张量。背后没有磁盘文件，在关闭 Swap 的生产 GPU 服务器上**绝不可被内核丢弃回收**，是触发 OOM Killer 的头号主角。
2. **文件页（File-Backed Pages / Page Cache，`RssFile`）**：内核把读过的磁盘文件（`.safetensors` 权重、数据集、共享库 `.so`）缓存在空闲 RAM 中。**干净文件页（Clean）** 内存紧张时可被内核瞬间丢弃（毫秒级回收），但**脏文件页（Dirty）** 必须刷回磁盘后才能回收。
3. **共享内存与临时内存盘（`RssShmem` / `tmpfs` / `/dev/shm`）**：注意最大盲区——Linux 内核在许多统计视图（如 `free` 的 `buff/cache` 和 cgroup `memory.stat` 的历史视角）会把 `tmpfs`/`shmem` 归类在缓存区，但因为它们**没有底层磁盘文件**，关闭 Swap 时**完全不可回收**！PyTorch 多卡 NCCL/DataLoader 写满 `/dev/shm` 会直接把容器送进 OOM `137`。
4. **锁页内存与内核不可回收对象（`VmPin` + `SUnreclaim` + `VmPTE`）**：`cudaHostAlloc` / `mlock()` 钉死的物理页帧（`VmPin`）以及内核 slab 元数据（如 `dentry`/`inode`、驱动页表），永不换出、永不迁移。

| 内存指标 | 读取路径 | 精确数学定义 | 工程解读与排查意义 |
| :--- | :--- | :--- | :--- |
| **`VSZ` (`VmSize`)** | `/proc/<pid>/status` | 所有 VMA 虚拟区间总和 | “画大饼”预约额度（含未触摸的 `mmap`、保留地址、线程栈虚空）；`VSZ = 500 GB` 极正常，**绝非内存泄漏证据** |
| **`RSS` (`VmRSS`)** | `/proc/<pid>/status` | $\text{RssAnon} + \text{RssFile} + \text{RssShmem}$ | 当前常驻物理内存，但**重复全额计入共享页**；8 卡 `mmap` 同一 14 GB 文件时 `sum(RSS) = 112 GB`，严重虚高 |
| **`PSS`** | `/proc/<pid>/smaps_rollup` | $\text{Private} + \sum_{i} \frac{\text{Shared}_i}{N_i}$ | 按共享进程数 $N_i$ 平摊后的公平账单；**全机所有进程 `PSS` 之和才精确等于真实用户态物理内存占用** |
| **`USS`** | `smem` / `Private_Clean + Private_Dirty` | 仅本进程独占的物理页 | **“杀掉这个单进程能立刻腾出多少真实物理内存”** 的精确答案；定位单进程内存泄漏看 `USS` 增速最准 |
| **`MemAvailable`** | `/proc/meminfo` | $\approx \text{MemFree} + \text{可回收 Page Cache} + \text{SReclaimable} - \text{水位线}$ | 距离真正触发 OOM Killer 的真实安全余量；监控告警务必配在 `MemAvailable` 而非 `MemFree` |

---

### 2.3 `mmap` 按需分页、零拷贝权重加载（GGUF / `safetensors`）与 OOM Killer 解剖

#### 1. `read()` + `pickle` vs `mmap()` + `safetensors` / GGUF

对比加载一个 14 GB 7B/8B BF16 模型权重在 Linux 内核中的精确数据流：

1. **传统 `read()` + `pickle`（`torch.load`）**：
   - 数据路径：`NVMe SSD` $\xrightarrow{\text{DMA}}$ `Kernel Page Cache (14 GB)` $\xrightarrow{\text{CPU memcpy}}$ `User Python bytes buffer (14 GB)` $\xrightarrow{\text{pickle 反序列化 + memcpy}}$ `PyTorch Tensor Heap (14 GB)`。
   - **三重硬伤**：① 2 次全量 CPU 内存拷贝，峰值 Host RAM 飙升至 **$2\times\text{–}3\times$ 文件大小（28–42 GB）**，TP=8 多进程并发加载直接把 256 GB 服务器瞬间拉爆；② 必须全文件顺序读完才能开始反序列化，耗时 `15–40 s`；③ `pickle` 虚拟机允许在 `__reduce__` 中执行任意系统命令（`os.system`），存在严重供应链 RCE 漏洞。
2. **`mmap(MAP_PRIVATE)` + `safetensors` / `llama.cpp` GGUF**：
   - **二进制布局**：`safetensors` 前 **`8 Bytes`** 为小端序 `uint64`（Header 长度 $H$），紧接着 $H$ 字节 UTF-8 JSON 元数据（记录每个 Tensor 的 `dtype`、`shape`、`[start, end]` 字节偏移），后面直接按字节对齐铺排原始张量二进制。GGUF（`llama.cpp`）采用同理的固定对齐头 + 原始量化块布局。
   - **内核零拷贝按需分页**：加载器执行一次 `mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)`，内核仅建立一条 `vm_area_struct` 区间（耗时 **`< 0.1 ms`**，读盘 **`0 Bytes`**！）。随后直接用偏移指针构造 `Tensor` 视图：
     - **零内核-用户拷贝**：CPU 或 CUDA `H2D` 直接从映射指向的内核 Page Cache 物理页读取数据，省去整份用户态匿名副本。
     - **按需切片加载（Demand Paging）**：8 卡张量并行（TP=8）每个 Rank 只需读自己负责的 `1/8` 权重分片，其余 `7/8` 虚拟页的 PTE 始终保持 `P=0`，根本不会触发磁盘读盘！
     - **多进程共享同一份物理 Page Cache**：多 Worker 映射同一文件时，页表指向同一组物理页帧，全机 `sum(PSS)` 恒等于 **1 份**文件大小。
   - **高阶内核提示 `madvise(2)` / `posix_fadvise(2)`**：顺序全量加载模型前调用 `madvise(addr, len, MADV_SEQUENTIAL)`（或 `MADV_WILLNEED`）触发内核激进预读（Readahead），避免单页 4 KB 同步缺页拖慢吞吐；加载进 GPU 显存完成后，调用 `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` 通知内核立即释放该文件对应的干净 Page Cache，把 Host RAM 迅速还给 KV Cache 卸载或数据集缓存！

#### 2. Linux OOM Killer 选杀机制与 `dmesg` 尸检报告逐行解剖

当系统（或 cgroup）既无空闲物理页，内核经直接回收（Direct Reclaim）仍无法腾出足够内存时，**OOM Killer** 被唤醒。其核心打分逻辑如下（详参 4.2 节 `mm/oom_kill.c` 源码逐行解剖）：

$$
\text{oom\_score} = \text{clamp}_{[0, 1000]}\!\left(\text{round}\!\left(\frac{\text{RSS}_{\text{process}} + \text{Swap}_{\text{process}} + \text{PageTables}}{\text{TotalRAM}} \times 1000\right) + \text{oom\_score\_adj}\right)
$$

- `/proc/<pid>/oom_score_adj` 取值范围 **`-1000` 到 `+1000`**：
  - **`-1000`（`OOM_SCORE_ADJ_MIN`）**：**免死金牌**，内核彻底跳过该进程（常用于 `sshd`、`kubelet`、`containerd` 等宿主机保命守护进程）。
  - **`+1000`（`OOM_SCORE_ADJ_MAX`）**：**头号替罪羊**，内存吃紧时必然优先处决（Kubernetes 给 `BestEffort` Pod 默认赋高分，给 `Guaranteed` Pod 赋 `-997`）。
- **学会看懂真实 `dmesg -T` OOM 尸检日志**（一线排障必考技能）：

```text
[Fri Dec 04 14:22:08 2026] python3 invoked oom-killer: gfp_mask=0x100cca(GFP_HIGHUSER_MOVABLE), order=0, oom_score_adj=0
[Fri Dec 04 14:22:08 2026] Memory cgroup stats for /kubepods.slice/pod-vllm-01:
                           anon:18245222400B  file:12884901888B  shmem:3221225472B  slab:214748364B
[Fri Dec 04 14:22:08 2026] memory: usage 33554432kB, limit 33554432kB, failcnt 4821
[Fri Dec 04 14:22:08 2026] Tasks state (memory values in pages):
[Fri Dec 04 14:22:08 2026] [  pid  ]   uid  tgid total_vm      rss pgtables_bytes swapents oom_score_adj name
[Fri Dec 04 14:22:08 2026] [  48210]  1000 48210  8912450  4454400       38240256        0             0 python3
[Fri Dec 04 14:22:08 2026] Memory cgroup out of memory: Killed process 48210 (python3) total-vm:35649800kB, anon-rss:17817600kB, file-rss:12800kB, shmem-rss:0kB, UID:1000 pgtables:37344kB oom_score_adj:0
```

**5 秒读出全部破案线索**：
1. **`Memory cgroup out of memory`**（而非 `Out of memory`）：说明宿主机整体可能还有大量空闲 RAM，是该容器自己的 **`memory.max`（`limit 33554432kB = 32 GiB`）** 撞墙！
2. **`order=0`**：申请单页（`4 KB`）都失败，不是大页碎片问题，是实打实的容量耗尽。
3. **`anon:18.2GB + shmem:3.2GB + file:12.8GB`**：注意 `shmem`（`/dev/shm` 或 `tmpfs`）虽然有时看似小，但它和 `anon` 一样**完全不可回收**；且 `pgtables:37344kB`（约 `37 MB`）显示进程维护着海量 4 KB 页表。
4. **`Killed process 48210 (python3) anon-rss:17817600kB`**：罪魁祸首是 PID `48210`，独吞 `17.8 GB` 不可回收匿名页，被内核以 `SIGKILL (9)` 处决，上层容器退出码必为 **`137`**。

#### 3. Linux 观测工具图谱与 Brendan Gregg USE 方法论

遵循 Brendan Gregg 的 **USE 方法论**（对 CPU、RAM、Disk、PCIe、Network 每项资源系统排查 **Utilization 利用率、Saturation 饱和度、Errors 错误数**）：

- **全局 CPU 与内存换页**：`vmstat 1`（盯 `r` 运行队列、`si/so` Swap 换入换出必须严格为 `0`、`us/sy/wa`）
- **磁盘 IO 延迟与队列**：`iostat -xz 1`（盯 `await`、`aqu-sz`、`%util`、`rMB/s`）
- **进程级真实内存账单与信号**：`cat /proc/<pid>/status`（`VmSize`/`VmRSS`/`RssAnon`/`RssFile`/`RssShmem`/`VmPin`/`VmPTE`/`FDSize`）、`cat /proc/<pid>/smaps_rollup`（`Pss`/`Pss_Anon`/`Pss_File`）、`smem -tk`、`pmap -X <pid>`
- **内核 OOM 遗言与系统调用透视**：`dmesg -T | grep -i -E "oom|killed"`、`strace -f -e trace=process,file,mmap,signal <cmd>`、`lsof -p <pid>`、`ss -tanp`
- **GPU 实时遥测**：`nvidia-smi dmon -s pucm -d 1`（Power / Util / Clocks / Mem）

---

### 2.4 全过程手算与逐帧推演（Worked Numerical & Kernel Walkthrough）

#### 演练 A：48 位虚拟地址 `0x00007F2A10004321` 的四级页表逐位手工翻译（VA → PA）

假设 x86-64 Linux 进程访问用户态虚拟地址 **`VA = 0x00007F2A10004321`**（64 位标准 4 KB 页），硬件寄存器 `CR3 = 0x0000000100200000`。我们将其按 **`[16 | 9 | 9 | 9 | 9 | 12]`** 位逐位拆解：

1. **十六进制展开为低 48 位二进制**：
   - `0x7F2A10004321` = `0111 1111 0010 1010 0001 0000 0000 0000 0100 0011 0010 0001`₂
   - 高 16 位 `[63:48] = 0x0000`，与 Bit 47 (`0`) 符号扩展一致，属于合法 Canonical 用户态地址。
2. **精确位移与掩码切分（每级 9 位掩码 `0x1FF`，页内偏移 12 位掩码 `0xFFF`）**：

| 页表层级 | 位段 | 移位与掩码运算 | 9/12 位二进制 | 十六进制 | 十进制索引 | 查表物理地址公式 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **L4: PGD** | `[47:39]` | `(VA >> 39) & 0x1FF` | `011111110`₂ | `0x0FE` | **`254`** | `CR3 + 254 × 8` |
| **P4D** | — | 48 位 VA 下编译期折叠 | — | — | 透明直通 | 直接复用 PGD 输出基址 |
| **L3: PUD** | `[38:30]` | `(VA >> 30) & 0x1FF` | `010101000`₂ | `0x0A8` | **`168`** | `PUD_Base + 168 × 8` |
| **L2: PMD** | `[29:21]` | `(VA >> 21) & 0x1FF` | `010000000`₂ | `0x080` | **`128`** | `PMD_Base + 128 × 8` |
| **L1: PTE** | `[20:12]` | `(VA >> 12) & 0x1FF` | `000000100`₂ | `0x004` | **`4`** | `PTE_Base + 4 × 8` |
| **Offset** | `[11:0]` | `VA & 0xFFF` | `001100100001`₂ | **`0x321`** | **`801` B** | 拼接至物理页帧低 12 位 |

3. **逐级硬件 Page Walk 与权限检查**：
   - **Step 1（PGD → PUD）**：MMU 读物理地址 `0x100200000 + 254 × 8 = 0x1002007F0`，取出 8B 表项，验证 `P=1`，得 `PUD_Base = 0x100450000`。
   - **Step 2（PUD → PMD）**：读 `0x100450000 + 168 × 8 = 0x100450540`，验证 `P=1, PS=0`（非 1 GB 巨页），得 `PMD_Base = 0x100890000`。
   - **Step 3（PMD → PTE）**：读 `0x100890000 + 128 × 8 = 0x100890400`，验证 `P=1`：
     - **分支 1（标准 4 KB 页，`PS=0`）**：得 `PTE_Base = 0x100C10000`，进入 Step 4。
     - **分支 2（2 MB HugePage，`PS=1`）**：**翻译在此提前终止！** 硬件不再查 L1 PTE，直接取该 PMD 中的 2 MB 对齐物理基址，拼上 21 位偏移 `VA & 0x1FFFFF = 0x004321`（`17,185` 字节），省去 1 次 DRAM 访存！
   - **Step 4（PTE → 最终物理地址 PA）**：读 `0x100C10000 + 4 × 8 = 0x100C10020`，取出 8B PTE：
     - 假设其中 `PFN = 0x12AB34`，`P=1`，`U/S=1`，`R/W=0`（刚 `fork()` 完的 CoW 只读页）。
     - 若本次是**读指令**：权限合法！拼接得物理地址：

       $$
       \text{PA} = (\text{0x12AB34} \ll 12) \mid \text{0x321} = \text{0x000000012AB34321}
       $$

       同时将该映射 `(VPN=0x7F2A10004 -> PFN=0x12AB34)` 写入 CPU L1/L2 TLB，下次访问同一页内的 `0x00007F2A10004800` 在 `~1 ns` 内直接命中！
     - 若本次是**写指令**：MMU 检测到 `R/W=0` 立刻抛出 `#PF (error_code=0x7: Present|Write|User)` → 内核 `do_wp_page()` 分配全新空闲物理页帧 `PFN_new = 0x19CD00` → 拷贝旧页 `4096 B` → 更新该 PTE 为 `PFN=0x19CD00, R/W=1` → 刷新单条 TLB（`invlpg`）→ 重试写指令成功！

#### 演练 B：14 GiB 大模型权重的 TLB Reach 与页表内存开销精确对比（4 KB vs 2 MB HugePages）

设推理服务在 CPU 端维护或扫描一个 **`14 GiB`（`14,336 MiB`）** 的 7B BF16 权重/KV 缓冲池，CPU 核 L2 TLB 共有 **$N_{\text{TLB}} = 1024$ 项**：

1. **采用默认 `4 KiB` 页**：
   - 所需页数：$14{,}336\text{ MiB} \times 1024 / 4\text{ KiB} = \mathbf{3{,}670{,}016}$ **个页**。
   - 仅叶级 PTE 页表自身占用 RAM：$3{,}670{,}016 \times 8\text{ B} = \mathbf{28.00\text{ MiB}}$（这正是 `dmesg` 里 `pgtables_bytes` 高居不下的来源）。
   - L2 TLB 覆盖范围：$\text{TLB Reach}_{4\text{K}} = 1024 \times 4\text{ KiB} = \mathbf{4\text{ MiB}}$，仅覆盖全量权重的 **$4 / 14{,}336 = 0.0279\%$**！
   - 若执行 $10^7$ 次跨张量随机访存，TLB Miss 率高达 $\approx 99.97\%$，每次 4 级 Page Walk 额外消耗 `30 ns`，纯页表遍历就浪费 **$10^7 \times 0.9997 \times 30\text{ ns} \approx 300\text{ ms}$**。
2. **启用 `2 MiB` 大页（`madvise(MADV_HUGEPAGE)` 或 `hugetlbfs`）**：
   - 所需页数：$14{,}336\text{ MiB} / 2\text{ MiB} = \mathbf{7{,}168}$ **个大页**（减少 **512 倍**）。
   - PMD 页表内存占用：$7{,}168 \times 8\text{ B} = \mathbf{56.0\text{ KiB}}$（页表元数据暴降 **512 倍**！）。
   - L2 TLB 覆盖范围：$\text{TLB Reach}_{2\text{M}} = 1024 \times 2\text{ MiB} = \mathbf{2{,}048\text{ MiB} = 2\text{ GiB}}$（放大 **512 倍**，单核 TLB 一口气吞下全模型的 **`14.29%`** 热工作集，对单层 Transformer 权重或热点 KV 块几乎实现 `100%` TLB Hit！）。

#### 演练 C：`fork()` CoW 内存翻倍精确账本推演（PyTorch `DataLoader(num_workers=8)`）

假设训练主进程（Parent）加载了 1000 万条样本路径存入一个 Python `list[str]`，占用 **`2,400 MiB`** 匿名页（精确等于 $2{,}400 \times 1024 / 4 = \mathbf{614{,}400}$ **个 4 KiB 物理页**），宿主机容器内存硬上限 `memory.max = 16 GiB`：

| 时间节点 | 活跃进程数 | 单进程 `VSZ` | 单进程 `RSS` | 全机伪账单 `sum(RSS)` | 全机真实账单 `sum(PSS)` | 累计 CoW 缺页次数与物理状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T0`: `fork()` 之前** | 1 (Parent) | `2,400 MiB` | `2,400 MiB` | `2,400 MiB` | **`2,400 MiB` (2.34 GiB)** | `0`（全部为 Parent 独占匿名页） |
| **`T1`: `fork()` 8 个 Worker 瞬间** | 9 (1+8) | `2,400 MiB` | `2,400 MiB` | `21,600 MiB` (**误报警!**) | **`2,400 MiB` (2.34 GiB)** | `0`（仅复制 8 份页表约 `38 MiB`，614,400 页全部共享，每进程 `PSS = 266.7 MiB`） |
| **`T2`: 遍历 25% 样本（Python `ob_refcnt++`）** | 9 | `2,400 MiB` | `2,400 MiB` | `21,600 MiB` | **`7,200 MiB` (7.03 GiB)** | `~1,228,800` 次 CoW（随机打乱后 1 个 4 KB 页塞了几十个 `PyObject`，摸 25% 样本实际可能已写脏 >60% 的页！） |
| **`T3`: 完整读完 1 个 Epoch** | 9 | `2,400 MiB` | `2,400 MiB` | `21,600 MiB` | **冲向 `21,600 MiB` (21.09 GiB)** | 理论达 **$8 \times 614{,}400 = 4{,}915{,}200$** 次 CoW（纯内核拷贝耗时 `~15 s`）；在爬升到 **`16 GiB`** 瞬间撞穿 `memory.max` → **内核 OOM Killer 强杀退出码 `137`！** |

> **为什么连 `gc.freeze()` 也救不了这个场景？**
> `gc.freeze()` 只能阻止 Python 循环垃圾回收器去扫描改写老年代对象的 GC 双向链表指针（`gc_refs`），但**无法阻止每次读取 Python 对象时解释器执行的 `Py_INCREF` / `Py_DECREF` 改写 `ob_refcnt`**！根治之道只有一条：把跨 `fork` 只读数据彻底搬离 Python 对象堆（转为零引用计数的连续 C 内存 `np.ndarray` / Apache Arrow / `mmap` 二进制索引文件），或者改用 `multiprocessing_context="spawn"`。

---

### 2.5 生产架构选型决策树与定量对比

在 AI Infra 工程中，面对“多 GB 权重加载、多进程数据共享、GPU 异步传输”三大需求，不能凭感觉选型，必须按以下内核原语决策树精确拍板：

```mermaid
flowchart TD
    START["AI Infra 宿主机内存 / 权重 / IPC 场景"] --> Q1{"是否需要多进程共享大体积只读权重或数据集?"}
    Q1 -->|"是 (TP=4/8 或 DataLoader)"| Q2{"数据是否有固定二进制布局 (safetensors / GGUF / Arrow)?"}
    Q1 -->|"否 (单进程或高频 CPU-GPU KV 卸载)"| Q3{"是否走 PCIe 高吞吐异步 H2D/D2H DMA?"}

    Q2 -->|"是"| A1["首选: mmap(MAP_PRIVATE) + safetensors/GGUF/Arrow (零拷贝 + 共享 Page Cache + 按需分片)"]
    Q2 -->|"否 (动态可变 Python 对象)"| A2["禁止 fork() 共享 Python list/dict! 改用 spawn 或共享内存 /dev/shm + 扁平 Tensor"]

    Q3 -->|"是 (vLLM / LMCache KV Offload)"| A3["首选: 有界 Host Pinned Slab Pool (cudaHostAlloc 预分配封顶 VmPin + 禁用 Swap)"]
    Q3 -->|"否 (普通一次性读小文件)"| A4["标准 read() 缓冲读 (简单无页表维护开销)"]

    A1 --> POST["加载进 GPU 后: posix_fadvise(DONTNEED) 释放冷 Page Cache 防 cgroup 误 OOM"]
    A3 --> THP["内核调优: swapoff -a + THP=madvise + 显式限制 max_local_cpu_size"]
```

| 内存与加载方案 | CPU 内存拷贝次数 | TP=8 峰值 Host RAM（14 GB 模型） | 冷启动映射/加载耗时 | GPU 异步 DMA 带宽（Gen4 x16） | 安全与生产风险 | 最佳适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`read()` + `pickle` (`torch.load`)** | **2 次** | `~112–224 GB`（每 Rank 独立反序列化） | `~15–45 s` | `~6–12 GB/s`（Pageable） | **`pickle` RCE 代码执行漏洞** + 极易 OOM-137 | 仅限历史遗留单卡小 Checkpoint（务必配 `weights_only=True`） |
| **`mmap` + `safetensors` / GGUF** | **0 次**（页表直指 Page Cache） | **`~14 GB`**（总 PSS 仅 1 份，且按需分片） | **`< 0.5 s` 映射**（受限于 NVMe 带宽） | 按需拷贝进 GPU | 计入 cgroup `file` 缓存；需防容器内低限额叠爆 | **现代大模型推理/训练权重加载绝对标准** |
| **`mmap` + `mlock`（GGUF 驻留）** | **0 次** | `~14 GB`（全部计入不可回收 **`VmPin`**） | `~2–4 s`（全量预热锁入内存） | 可防止权重被换出 | 过量锁页直接把宿主机可用内存锁死 | 边缘端/低延迟 CPU 推理（`llama.cpp --mlock`） |
| **Host Pinned Slab Pool（LMCache）** | **0 次**（预分配池直接 DMA） | 受限于配置上限（如 `32 GB` 固定封顶） | 启动一次性分配 `~50 ms` | **`~24–27 GB/s`**（Gen5 `~55 GB/s`） | 不可换出/不可回收，必须严控上限 | **多轮 Agent Prefix KV Cache 卸载与回传** |
| **POSIX 共享内存（`/dev/shm`）** | 进程间 **0 次** | `1×` 共享数据量（计入 **`RssShmem`**） | `< 1 ms` | 可配合 `pin_memory` | Docker 默认 `/dev/shm` 仅 **64 MB**，极易报 `SIGBUS` / `ENOMEM` | PyTorch DDP/DataLoader 跨进程共享 Tensor |

---

### 2.6 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：PyTorch `DataLoader(num_workers=8)` 训练到第 1 个 Epoch 中段退出码 `137` 暴毙，8 张 A100 显存还剩 45%

1. **事故现象与日志**：
   - 8 卡 A100-80GB 节点（宿主机 128 GB RAM，Pod 限额 64 GB）训练多模态模型，`nvidia-smi` 显存仅用 `44 GB / 80 GB`，训练平稳跑过前 400 步后突然崩溃退出，返回码 **`137`**。
   - 应用日志仅打印一行：`RuntimeError: DataLoader worker (pid 48291) is killed by signal: Killed.`，无任何 Python OOM Traceback。
   - 宿主机 `dmesg -T` 出现：`Memory cgroup out of memory: Killed process 48291 (python3) total-vm:14820412kB, anon-rss:7621400kB, file-rss:18400kB, oom_score_adj:0`。
2. **底层根因链**：
   - 研发工程师在 `Dataset.__init__()` 中一次性把 800 万条 JSONL 样本元信息解析成了 `self.samples: list[dict]`（占用父进程 `6.8 GB` 匿名页）。
   - Linux 下 `DataLoader(num_workers=8)` 默认采用 `fork()`。刚启动时 8 个 Worker 与父进程共享这 `6.8 GB` 物理页（总 PSS 仅 `6.8 GB`），健康检查全部绿灯。
   - 随着随机采样器（`shuffle=True`）遍历数据集，每个 Worker 每读取一个 `dict` 元素就触发 CPython `Py_INCREF` 写入 `ob_refcnt`，将原本共享的 4 KB 页全部写脏触发 CoW，8 个 Worker 各自私有化出 `6.8 GB` 副本，总 `anon-rss` 膨胀至 **`9 × 6.8 GB ≈ 61.2 GB`**，加上 CUDA Host 上下文瞬间击穿 `64 GB` cgroup 上限被 OOM Killer 强杀。
3. **一线诊断命令**：
   ```bash
   # 1. 铁证确认是宿主机/cgroup OOM 而非 CUDA OOM
   dmesg -T | grep -i -E "oom|killed" | tail -n 20

   # 2. 按真实 PSS 与 USS 排查多进程 Python 内存膨胀（不要只看 RSS！）
   smem -tk -P python3
   # 或直接查看单个 Worker 的匿名页与共享页拆分
   cat /proc/48291/smaps_rollup | grep -E "Rss|Pss|Private_Dirty|Shared_Clean"

   # 3. 动态观测缺页（minflt）爆发速率，验证 CoW 风暴
   pidstat -r -p 48291 1 10
   ```
4. **生产修复与 CI 防回归门禁**：
   - **架构根治**：将 `Dataset` 内的 `list[dict]` 彻底替换为**零 Python 对象头**的扁平字节数组（用两个 `np.ndarray` 存连续 UTF-8 字节流 + 偏移数组 `offsets`，或直接采用 Apache Arrow / Parquet / LMDB / WebDataset 流式读取），全进程 CoW 写入降至 `0`。
   - **快速止血**：在 `DataLoader` 中显式指定 `multiprocessing_context="spawn"`（代价是启动稍慢）或限制 `persistent_workers=False` 配合轻量索引。
   - **CI 防回归门禁**：在夜间集成测试跑 100 步 `num_workers=4` DataLoader，采样所有 Worker 的 `sum(Pss_Anon)`，断言其增长幅度不超过父进程基线的 **`1.3×`**，超标直接拦截合入。

#### 事故二：Agent 沙箱 `subprocess.run(..., timeout=10)` 超时后日志显示清理成功，2 小时后宿主机 GPU 显存打满、端口全报 `Address already in use`

1. **事故现象与日志**：
   - Coding Agent 评测平台在宿主机直接用 Python `subprocess.Popen(cmd, shell=True)` 执行生成脚本，超时 10 秒后捕获 `TimeoutExpired` 调用 `proc.kill()` 并向用户返回“任务超时已中止”。
   - 运行 2 小时后，大量新任务报错 `OSError: [Errno 98] Address already in use` 和 `CUDA out of memory`，但调度器台账显示当前活跃任务数为 `0`。
2. **底层根因链**：
   - `shell=True` 先启动了一个 `/bin/sh -c "python serve.py & sleep 30"` 作为直接子进程，再由 `/bin/sh` 派生出 `python serve.py`（孙进程）。
   - `proc.kill()` 底层仅调用 `kill(sh_pid, SIGKILL)`，**只杀死了 `/bin/sh` 壳进程**！孙进程 `python serve.py` 毫发无伤，立刻成为孤儿被 PID 1 收养，继续死死霸占 TCP 8000 端口与 16 GB GPU 显存。
   - 更糟的是，部分异常分支忘记调用 `proc.wait()`，导致宿主机堆积了上千个 `<defunct>` 僵尸进程（`Z` 状态），最终打满 PID 限额。
3. **一线诊断命令**：
   ```bash
   # 1. 拉出完整进程树、PGID、SID 与状态（一眼识别 PPID=1 的孤儿和 Z 状态僵尸）
   ps -eo pid,ppid,pgid,sid,stat,etime,cmd --forest | grep -E "python|defunct"

   # 2. 查是谁霸占了 8000 端口与 GPU 设备文件 FD
   ss -tlnp | grep :8000
   lsof -i :8000
   fuser -v /dev/nvidia*

   # 3. 抓系统调用验证信号到底发给了谁
   strace -f -e trace=clone,execve,kill,wait4 python3 runner.py
   ```
4. **生产修复与 CI 防回归门禁**：
   - **工业级铁律（双保险收割）**：① 启动子进程必须传 **`start_new_session=True`**（等价于 `setsid()`，令子进程成为新进程组长 `PGID == child.pid`）；② 超时清理时调用 **`os.killpg(proc.pid, signal.SIGTERM)`** 等待 2 秒，再调用 **`os.killpg(proc.pid, signal.SIGKILL)`**，且无论何种异常分支都在 `finally` 中调用 **`proc.wait()`** 回收僵尸；③ 在 Linux 5.14+ 生产沙箱中，把每次执行关进独立 cgroup v2 子目录，结束时直接写入 **`echo 1 > /sys/fs/cgroup/<job>/cgroup.kill`**，即便恶意孙进程自己再次调用 `setsid()` 逃离进程组也会被内核连根拔起！
   - **CI 防回归门禁**：编写自动化回归用例，执行 `bash -c "setsid python3 -m http.server 18999 & sleep 30"` 并在 1 秒后触发超时终止，断言退出后 `18999` 端口立即可重新 `bind()` 且无任何残留进程与僵尸。

#### 事故三：vLLM 多卡加载 14 GB `safetensors` 权重时在 20 GB 内存限额容器内神秘 OOM（退出码 `137`），所有进程 `RssAnon` 总和不到 4 GB

1. **事故现象与日志**：
   - Kubernetes GPU Pod 配置 `limits.memory: 20Gi`，加载 14 GB `safetensors` 权重并启动 4 卡 Tensor Parallelism（TP=4）。研发查看监控发现 4 个 Python 进程 `RssAnon` 加起来不到 `4 GB`，但加载到一半 Pod 突然被 **`OOMKilled (Exit Code 137)`**。
   - 查看宿主机 `dmesg -T` 与 cgroup 统计发现：`memory: usage 20971520kB, limit 20971520kB`，其中 `anon 3.8GB`、`shmem 2.5GB`、`file 14.1GB`、`file_dirty 1.2GB`、`slab 0.4GB`。
2. **底层根因链**：
   - 许多人误以为容器内存限额 `memory.max` 只统计 `RssAnon`——大错特错！Linux cgroup **`memory.current` 等于 `anon + file (Page Cache) + shmem (tmpfs & /dev/shm) + kernel slab + pagetables`**。
   - 正常情况下，14 GB 的**干净** `safetensors` Page Cache 触顶时内核会尝试同步回收（Reclaim）；但本事故同时叠加了三大致命因素：① NCCL/PyTorch 在 `/dev/shm` 申请了 `2.5 GB` 共享内存（`shmem` 不可回收！）；② LMCache/vLLM 预分配了 `4 GB` 锁页内存（`VmPin` 不可回收！）；③ 启动脚本往本地临时盘写量化缓存产生了 `1.2 GB` **脏页（`file_dirty`）**，高并发多卡同步 `mmap` 缺页期间，内核瞬间回收干净文件页的速度赶不上 4 个进程并发分配的速度（`Direct Reclaim` 失败），触发 cgroup OOM 强杀！
3. **一线诊断命令**：
   ```bash
   # 1. 拆解 cgroup v2 真实内存账本（盯紧 anon / shmem / file / file_dirty / unevictable）
   cat /sys/fs/cgroup/memory.stat | grep -E "^(anon|file|shmem|file_dirty|inactive_file|unevictable|slab) "

   # 2. 查单进程锁页内存 VmPin 与共享内存 RssShmem
   grep -E "VmRSS|RssAnon|RssFile|RssShmem|VmPin|VmPTE" /proc/<pid>/status

   # 3. 查具体哪些映射区占据物理内存与 /dev/shm 使用率
   pmap -X <pid> | tail -n 20
   df -h /dev/shm
   ```
4. **生产修复与 CI 防回归门禁**：
   - **精准容量预算公式**：容器 `limits.memory` 必须按 $\text{Memory Limit} \ge \text{Anon}_{\text{peak}} + \text{Shmem}_{\text{/dev/shm}} + \text{VmPin}_{\text{cap}} + \text{Active File Cache} + 25\%\text{ Headroom}$ 计算，严禁只按 `RssAnon` 估算。
   - **主动释放冷权重 Page Cache**：权重拷入 GPU HBM 后，对已读完的 `.safetensors` 文件描述符调用 `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` 通知内核立刻回收文件缓存，瞬间腾出 `14 GB` cgroup 额度。
   - **CI 防回归门禁**：在镜像上线压测流水线中，于真实 `MemoryMax` cgroup 笼内完整执行模型冷启动 + 60 秒推理流量，采集 `memory.peak` 与 `memory.events`（要求 `oom_kill == 0` 且 `memory.peak / memory.max < 0.80`）。

---

## 3. 工程实战与最小可运行代码

下面这份生产级诊断实验脚本（`vm_mmap_signal_lab.py`）覆盖本章全部四大核心内核机制：（1）`mmap` 申请 256 MB 匿名内存验证 **按需分页（Demand Paging）** 与 `VSZ`/`RSS`/`minflt` 分离；（2）对比传统 `read()` 与 `mmap` 零拷贝读取 128 MB 模拟权重文件的耗时与 `RssAnon`/`RssFile` 差异；（3）真实 `os.fork()` 复现 Python `list` 引用计数引发的 **CoW 内存爆炸** 与 `PSS` 实时对账；（4）演示 `start_new_session=True` + `os.killpg()` **进程组原子收割** 防止孙进程孤儿泄漏，并注册 `SIGTERM` 优雅退出处理器。

```python
import mmap
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time


def read_proc_mem(pid: int | str = "self") -> dict[str, int]:
    """从 /proc/<pid>/status 与 smaps_rollup 读取内存账本 (单位 KB)。"""
    keys = {"VmSize", "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmPin"}
    out: dict[str, int] = {}
    status_path = f"/proc/{pid}/status"
    if not os.path.exists(status_path):
        return out
    with open(status_path, "r", encoding="utf-8") as f:
        for line in f:
            k = line.split(":", 1)[0]
            if k in keys:
                out[k] = int(line.split()[1])

    rollup_path = f"/proc/{pid}/smaps_rollup"
    if os.path.exists(rollup_path):
        with open(rollup_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("Pss:", "Private_Dirty:", "Shared_Clean:")):
                    k = line.split(":", 1)[0]
                    out[k] = int(line.split()[1])
    return out


def show_state(tag: str, pid: int | str = "self") -> None:
    m = read_proc_mem(pid)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    print(
        f"[{tag:<26}] VSZ={m.get('VmSize', 0)/1024:7.1f}MB | "
        f"RSS={m.get('VmRSS', 0)/1024:6.1f}MB (Anon={m.get('RssAnon', 0)/1024:5.1f}, "
        f"File={m.get('RssFile', 0)/1024:5.1f}) | PSS={m.get('Pss', 0)/1024:6.1f}MB | "
        f"minflt={ru.ru_minflt} majflt={ru.ru_majflt}"
    )


def demo_demand_paging(size_mb: int = 256) -> None:
    """实验 1：验证 VSZ 与 RSS 分离及 4KB 按需分页触发精确 Minor Page Fault。"""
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
    """实验 2：对比传统 read() 拷贝与 mmap 零拷贝按需切片加载权重。"""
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
        # 提示内核及时释放文件 Page Cache（防止低内存容器内缓存累积）
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    assert checksum_a == checksum_b
    os.remove(path)


def demo_fork_cow_explosion(num_items: int = 500_000) -> None:
    """实验 3：真实 fork() 验证只读 Python list 如何因 ob_refcnt 写脏触发 CoW 翻倍。"""
    # 构造约 ~40 MB 的 Python 字符串列表
    py_list = [f"sample_path_{i:08d}_token_metadata_payload" for i in range(num_items)]
    before = read_proc_mem()
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        # 刚 fork 时观测子进程初始 Private_Dirty 与 PSS
        m0 = read_proc_mem()
        # 表面上“只读”遍历列表，实则疯狂 Py_INCREF/DECREF 改写对象头触发 CoW！
        acc = 0
        for s in py_list:
            acc += len(s)
        m1 = read_proc_mem()
        msg = (
            f"child_before_priv={m0.get('Private_Dirty', 0)/1024:.1f}MB "
            f"child_after_priv={m1.get('Private_Dirty', 0)/1024:.1f}MB "
            f"child_after_pss={m1.get('Pss', 0)/1024:.1f}MB acc={acc}"
        )
        os.write(w_fd, msg.encode())
        os.close(w_fd)
        os._exit(0)
    else:
        os.close(w_fd)
        report = os.read(r_fd, 1024).decode()
        os.close(r_fd)
        os.waitpid(pid, 0)  # 必须 waitpid 回收子进程，拒绝僵尸！
        print(
            f"[7. fork() CoW Demo        ] parent_rss={before.get('VmRSS', 0)/1024:.1f}MB | {report}"
        )


def demo_process_group_reaping() -> None:
    """实验 4：验证 start_new_session + killpg 原子收割父子孙整棵进程树。"""
    # 启动一个会派生后台孙进程 sleep 60 的子 shell
    proc = subprocess.Popen(
        ["/bin/sh", "-c", "sleep 60 & echo $!; wait"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,  # 创建独立会话与进程组（PGID == proc.pid）
    )
    grandchild_pid = int(proc.stdout.readline().strip())
    pgid = os.getpgid(proc.pid)
    assert pgid == proc.pid

    # 生产标准两段式整组收割：先 SIGTERM 给宽限期，再 SIGKILL 兜底，最后 wait() 防僵尸
    os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        os.killpg(pgid, signal.SIGKILL)
        proc.wait()

    # 验证孙进程也被彻底清理（不再残留孤儿！）
    time.sleep(0.05)
    grandchild_alive = True
    try:
        os.kill(grandchild_pid, 0)
    except ProcessLookupError:
        grandchild_alive = False
    print(
        f"[8. PGID Atomic Reap       ] pgid={pgid} grandchild={grandchild_pid} "
        f"alive_after_killpg={grandchild_alive} (rc={proc.returncode})"
    )


if __name__ == "__main__":
    if sys.platform != "linux":
        print("请在 Linux 或 WSL2 环境中运行以观测 /proc/self/status、fork CoW 与 killpg。")
        sys.exit(0)

    signal.signal(signal.SIGTERM, lambda s, f: (print("Graceful SIGTERM caught!"), sys.exit(0)))
    demo_demand_paging(256)
    demo_file_read_vs_mmap(128)
    demo_fork_cow_explosion(500_000)
    demo_process_group_reaping()
```

#### 预期量化输出对照表（运行后核对你的结果）

| 实验步骤 | `VSZ` 预期变化 | `RSS (Anon / File)` 预期变化 | `PSS` / `Private_Dirty` 预期特征 | 缺页与耗时关键指标 |
| :--- | :---: | :---: | :---: | :--- |
| **`2. After mmap(256MB)`** | **`+256.0 MB`** | **`+0.0 MB`**（纹丝不动！） | `+0.0 MB` | `minflt` 几乎不变（验证按需分页） |
| **`3. After touching pages`** | 保持不变 | **`Anon +256.0 MB`** | `PSS +256.0 MB` | `minflt` 精确暴涨 **`+65,536`** 次 |
| **`5. read()` 128 MB** | `+128.0 MB` | **`Anon +128.0 MB`**（整份进堆） | 全额计入本进程独占 | 耗时 **`~40–90 ms`**（含内核→用户拷贝） |
| **`6. mmap slice` 128 MB** | `+128.0 MB` | **`Anon +0.0 MB`**, `File +0.01 MB` | 仅触摸首尾 2 页（`8 KB`） | 耗时 **`< 0.20 ms`**（加速 **`200×+`**） |
| **`7. fork() CoW Demo`** | 子进程继承 | 子进程读完列表后独占页暴涨 | `child_before_priv ~1 MB` → **`child_after_priv ~35–45 MB`** | 证实“只读 Python list”也会写脏几乎全部页 |
| **`8. PGID Atomic Reap`** | — | — | — | `alive_after_killpg=False`，`rc=-15`（SIGTERM）且无僵尸 |

#### 生产 GPU 节点 Linux 内存与进程加固 Checklist

- [ ] **全局禁用 Swap**：宿主机执行 `swapoff -a` 并注释 `/etc/fstab` 中 swap 项（容器同时配 `memory.swap.max=0`），宁可快速 OOM 重启绝不允许 TPOT 陷入 Swap 颠簸。
- [ ] **透明大页设为 `madvise`**：将 `/sys/kernel/mm/transparent_hugepage/enabled` 设为 `madvise`（禁止全局 `always` 引发 `khugepaged` 同步紧缩停顿毛刺）。
- [ ] **拉高文件描述符与锁页上限**：`LimitNOFILE=1048576`、`LimitMEMLOCK=infinity`（同时在推理引擎应用层如 LMCache 硬封顶 `max_local_cpu_size` 防 `VmPin` 吃光整机内存）。
- [ ] **拉大容器 `/dev/shm`**：多卡 PyTorch / NCCL / vLLM 生产容器务必挂载 `--shm-size=16g` 以上（严禁保留 Docker 默认 64 MB 引发 `SIGBUS`）。
- [ ] **保护宿主机关键进程**：确认 `sshd`、`kubelet`、`containerd` 的 `/proc/<pid>/oom_score_adj` 为 `-999` 或 `-1000`，确保任务 OOM 时不会把运维通道拉黑。
- [ ] **强制进程组收割**：一切 Agent/推理外部子进程启动必须带 `start_new_session=True`，终止必走 `killpg(SIGTERM)` → 宽限期 → `killpg(SIGKILL)` → `waitpid()`。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码解剖 × 经典论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **OSTEP**（虚拟化与分页）、**CSAPP**（第 8 章信号/进程组与第 9 章虚拟内存）、**Michael Kerrisk《TLPI》**、**Brendan Gregg《Systems Performance》USE 方法论**，以及三大生产基础设施——**Firecracker（微虚机）**、**OpenHands（代码执行沙箱）**、**vLLM / LMCache（推理引擎 KV 卸载）**——合并到同一套 Linux 内核原语视图中，你会发现它们各自在压榨操作系统同一套核心机制的不同侧面：**进程树信号边界 + 虚拟内存按需分页（Page Table / Page Fault）+ 物理页钉住与回收（Pinned Memory / Ballooning / OOM Killer）**。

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

3. **进程组边界（Process Group）是沙箱防泄漏的最小单位**：CSAPP 第 8 章反复强调，Unix 信号既可以发给单个 `pid`，也可以发给整个进程组 `-pgid`。在 Coding Agent 沙箱里，命令经常以子 shell 启动后台守护进程或测试进程树，只杀单个 `pid` 必然产生孤儿泄漏；唯有 `setsid()` + `killpg()`（配合 cgroups v2 `cgroup.kill`）才能做到“整棵子树原子收割”。

### 4.2 标杆开源项目源码逐行解剖（内核原语与 AI Infra 基础设施）

#### 1. Linux Kernel 核心路径逐行解剖：`mm/oom_kill.c`、`kernel/fork.c` 与 `mm/memory.c`

要真正拥有穿透线上黑盒的底气，必须直读 Linux 内核三条黄金代码路径的真实逻辑：

- **① `mm/oom_kill.c` — `oom_badness()` 精确选杀打分算法**：
  ```c
  /* Linux kernel: mm/oom_kill.c (精简关键逻辑逐行批注) */
  long oom_badness(struct task_struct *p, unsigned long totalpages)
  {
      long points;
      long adj;

      /* 1. 读 /proc/<pid>/oom_score_adj；若等于 OOM_SCORE_ADJ_MIN (-1000) 直接免死返回 */
      adj = (long)p->signal->oom_score_adj;
      if (adj == OOM_SCORE_ADJ_MIN ||
          test_bit(MMF_OOM_SKIP, &p->mm->flags)) {
          return LONG_MIN;
      }

      /* 2. 基线分 = 常驻 RSS 页数 + 占用 Swap 页数 + 进程自身页表占用的页数！
       *    注意：海量 4KB 映射不仅涨 RSS，连页表本身也会抬高 oom_score！ */
      points = get_mm_rss(p->mm) +
               get_mm_counter(p->mm, MM_SWAPENTS) +
               mm_pgtables_bytes(p->mm) / PAGE_SIZE;

      /* 3. 把 oom_score_adj (-1000..+1000) 按千分比折算成总内存页数并叠加 */
      adj *= totalpages / 1000;
      points += adj;

      return points; /* 上层 select_bad_process() 遍历全部候选进程，处决得分最高者！ */
  }
  ```
  - **深度洞察**：注意 `oom_badness` 计分基准用的是 **`get_mm_rss(p->mm)`（即 RSS，而非 PSS！）** 加上 `MM_SWAPENTS` 和 `pgtables`。这意味着内核打分时追求的是 O(1) 原子计数速度，多进程共享大 `mmap` 时的总分可能虚高，而实际被杀后腾出的真实内存其实是该进程的 `USS`！

- **② `kernel/fork.c` & `mm/memory.c` — `fork()` 标记只读与 `do_wp_page()` CoW 写时分裂**：
  ```c
  /* 路径 A：kernel/fork.c -> copy_process() -> copy_mm() -> dup_mmap() -> copy_pte_range()
   * 在复制每个可写、私有映射的 PTE 时，内核绝不拷贝物理页内容，而是干两件事： */
  if (is_cow_mapping(vm_flags)) {
      ptep_set_wrprotect(src_mm, addr, src_pte);  /* 1. 把父进程 PTE 的 R/W 位清零（标只读） */
      pte = pte_wrprotect(pte);                   /* 2. 子进程 PTE 也标只读，并指向同一个 PFN！ */
  }
  /* 紧接着增加该物理页 struct page 的 _mapcount 引用计数，完成 O(PTE) 轻量 fork */

  /* 路径 B：mm/memory.c -> handle_mm_fault() -> handle_pte_fault() -> do_wp_page()
   * 当父或子进程执行写操作（包括 Python Py_INCREF！）触碰 R/W=0 的页时触发 #PF： */
  static vm_fault_t do_wp_page(struct vm_fault *vmf) {
      /* 若当前物理页只剩 1 个映射引用（另一个进程已退出或早先已 CoW 搬走）：
       * 内核走快路径 wp_page_reuse()——直接把 R/W 改回 1 复用原页，免拷贝！ */
      if (folio_ref_count(folio) == 1)
          return wp_page_reuse(vmf);

      /* 否则存在多方共享：走 wp_page_copy() 分配全新 4KB 物理页、memcpy 整页、
       * 更新当前进程 PTE 指向新 PFN 且置 R/W=1、刷新 TLB、旧页引用计数 -1！ */
      return wp_page_copy(vmf);
  }
  ```
  - **深度洞察**：如果一个页面被 8 个 Worker 共享，前 7 个 Worker 写入都会触发 `wp_page_copy()` 真实分配新页，第 8 个（最后留下来的那个进程，此时 `folio_ref_count == 1`）写入时会触发 `wp_page_reuse()` 原地解锁复用，省下 1 次拷贝！这就是为什么父进程 + 8 Worker 最终总物理页数是 **9 份**（父 1 + 8 个子副本，恰好 8 次拷贝）。

#### 2. `firecracker-microvm/firecracker`：按需分页快照恢复与 VirtIO 内存气球
- **关键模块路径**：
  - `src/vmm/src/persist.rs` 与 `src/vmm/src/vmm_config/snapshot.rs`（`MemBackendType::File` / `MemBackendType::Uffd`）
  - `src/vmm/src/vstate/memory.rs`（`GuestMemoryMmap`）
  - `src/vmm/src/devices/virtio/balloon/`（VirtIO Balloon 设备与 `madvise` 回收）
- **核心机制与工程取舍**：
  1. **毫秒级快照恢复（`mmap` Demand Paging vs `userfaultfd`）**：如果把一台 1 GB 内存的 MicroVM 快照从磁盘整块 `read()` 进 RAM，恢复耗时超过百毫秒。Firecracker 默认通过 `MemBackendType::File` 对内存快照文件执行 `mmap(MAP_PRIVATE)`——启动瞬间零字节读盘，Guest 真正访问到的代码页/数据页才触发缺页载入，且同一份模板快照派生出的 50 台 Agent MicroVM 在宿主机上**共享干净的 Page Cache**。在云端按需拉取远程快照场景下，则切换 `MemBackendType::Uffd` 将缺页事件通过 Linux `userfaultfd` 转发给用户态守护进程，实现跨网络按页懒加载（仅拉取热工作集即可在 `~5–20 ms` 内恢复执行）。
  2. **VirtIO Balloon 内存回收**：MicroVM 内的 Guest OS 释放内存后，宿主机并不知情（KVM 匿名页仍计入宿主机 RSS）。Firecracker 通过 VirtIO Balloon 驱动在 Guest 内膨胀“气球”分配并钉住空闲页，再把对应 Guest 物理页帧号告诉宿主机 VMM，由 VMM 对对应虚拟地址执行 `madvise(..., MADV_DONTNEED)` 将宿主机物理页帧立刻归还内核，大幅提高多租户超卖密度。

#### 3. `OpenHands/OpenHands`：代码沙箱中的进程组隔离与孤儿进程原子清理
- **关键模块路径**：
  - `openhands/runtime/utils/bash.py`（持久化 `BashSession` / PTY 与命令超时控制）
  - `openhands/runtime/action_execution_server.py`（沙箱内执行服务端与子进程清理）
- **核心机制与工程取舍**：
  - Coding Agent 在沙箱里经常执行 `npm run dev &`、`python -m http.server &` 或多线程 `pytest`。如果执行器只用 `subprocess.Popen(cmd)` 启动并在超时后调用 `proc.kill()`，内核只会向直接子进程（通常是 `/bin/sh`）发 `SIGKILL`，其派生的所有孙进程立刻变成孤儿被 PID 1 收养，继续占着监听端口、CPU 核与匿名内存，导致后续评测命令报 `Address already in use` 或超时连环崩。
  - **工业级铁律**：子进程启动时通过 `preexec_fn=os.setsid`（或 `start_new_session=True`）创建新会话与独立进程组（`PGID == child PID`）；一旦超时或会话关闭，先对**整个进程组**发送 `os.killpg(pgid, signal.SIGTERM)` 给宽限期刷新日志/锁，超时未退则立即 `os.killpg(pgid, signal.SIGKILL)`，并必须调用 `waitpid()` 回收退出码彻底消除僵尸进程（`Z` 状态）。

#### 4. `vllm-project/vllm` & `LMCache/LMCache` & `huggingface/safetensors`：Host Pinned 池化与零拷贝加载
- **关键模块路径**：
  - `LMCache`：`lmcache/v1/memory_management.py`（`PinMemoryAllocator` / `MixedMemoryAllocator`）、`lmcache/v1/storage_backend/local_cpu_backend.py`（`LocalCPUBackend`）、`lmcache/v1/gpu_connector/`（批量异步 H2D/D2H 拷贝）
  - `vLLM`：`vllm/worker/cache_engine.py`（`swap_in` / `swap_out` 与 CPU `pin_memory=True` 交换空间）、`vllm/v1/kv_offload/` & `vllm/distributed/kv_transfer/`
  - `huggingface/safetensors`：`safetensors/src/tensor.rs`（8B 头部校验 + 零拷贝偏移解析）与 `bindings/python/py_src/safetensors/torch.py`
- **核心机制与工程取舍**：
  - **为什么 LMCache 要自研 `PinMemoryAllocator` 而不是随用随 `pin_memory=True`**：向 CUDA 驱动动态调用 `cudaHostAlloc` / `cudaFreeHost` 不仅涉及内核页表加锁（毫秒级开销），还会触发隐式设备同步。LMCache 在启动时一次性申请一块固定上限（如 `max_local_cpu_size = 32 GB`）的锁页内存大块并做内部 slab/chunk 切分复用：既把 PCIe KV 卸载/恢复吞吐拉满到硬件带宽上限（`~24+ GB/s`），又严格给 `VmPin` 封顶，防止把宿主机可回收内存挤干触发 OOM Killer。

### 4.3 经典教材、权威论文精要与本地复现桥梁

1. **《Operating Systems: Three Easy Pieces (OSTEP)》（Remzi & Andrea Arpaci-Dusseau）**：
   - 重点精读 Ch. 5（Process API: `fork`/`exec`/`wait`）、Ch. 18–22（Paging, TLBs, Multi-Level Page Tables, Beyond Physical Memory）。本书将虚拟内存按“机制（Mechanism）与策略（Policy）分离”讲透，是理解页表、TLB Reach 与缺页替换算法的绝对圣经。
2. **《The Linux Programming Interface (TLPI)》（Michael Kerrisk）**：
   - 重点精读 Ch. 20–22（Signals）、Ch. 24–28（Process Creation/Termination/Monitoring）、Ch. 34（Process Groups & Sessions）、Ch. 49（Memory Mappings `mmap`）。每一条 Linux 系统调用的 POSIX 语义与边界错误码（`EINTR`/`EAGAIN`/`ENOMEM`）尽在于此。
3. **《Systems Performance: Enterprise and the Cloud》（Brendan Gregg, 2nd Ed.）**：
   - 建立 **USE（Utilization, Saturation, Errors）** 与 **RED** 排障心智模型，掌握 `vmstat`、`pidstat`、`smem`、`strace`、`perf` 与 `/proc` 内存统计的交叉验证纪律，拒绝盲猜调参。
4. **前沿系统论文与本地复现桥梁**：
   - *Firecracker*（NSDI 2020）、*LMCache*（2025）、*OpenHands*（ICLR 2025）均把上述 40 年历史沉淀的 Linux 原语发挥到极致。无需多卡集群，通过本章第 3 节的 `vm_mmap_signal_lab.py` 与第 6 节的纯 CPU TDD Kata（`PageTableMMU` + `diagnose_oom_candidates`），你在单台笔记本上就能完整复现 4 KB 按需分页、CoW 写放大、`PSS` 对账、OOM `137` 选杀和进程组收割。

- **跨阶段精准衔接**：
  - **前置底层硬件视角**：可回看 [cpp-memory-cache](/notes/00-foundations/cpp-memory-cache/) 深入理解 CPU Cache Line、伪共享与对齐，与本章虚拟页表和 TLB 形成完整的“寄存器 → Cache → TLB/页表 → DRAM → NVMe/GPU”全栈内存层次图景。
  - **紧接下一跳（同阶段隔离层）**：进入 [container-primitives](/notes/00-foundations/container-primitives/)，把本节的 `clone()` 标志位、进程组与 OOM Killer 拓展为完整的 Namespaces、cgroups v2（`memory.max` / `memory.swap.max=0` / `pids.max`）与 seccomp 隔离体系。
  - **直通阶段 2（沙箱运行时）**：在 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) 中直接应用 `setsid`/`killpg` 孤儿进程收割与 cgroup OOM 围栏；在 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/) 中把 Firecracker 的 `mmap` 按需分页快照恢复与 `userfaultfd` 机制推进到毫秒级暖池调度。
  - **直通阶段 5（跨层 KV 卸载）**：在 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 中，本节的 Host Pinned Memory PCIe 传输带宽上限直接决定了“把多轮 Agent 等待期的 KV Cache 卸载到 CPU DRAM 再回传 vs 直接驱逐后重跑 Prefill”的精确耗时拐点！

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **开源教材** | *OSTEP*（Ch. 5–6, 13–22）& *CSAPP*（Ch. 8–9） | `clone()` 进程/线程模型、进程组信号、四级页表、TLB Reach、CoW 与 `mmap` | [OSTEP 免费全本](https://pages.cs.wisc.edu/~remzi/OSTEP/) |
| **权威专著** | Michael Kerrisk *TLPI* & Brendan Gregg *Systems Performance* | POSIX 进程组/信号边界、USE 性能排查方法论、`proc(5)` `smaps_rollup`/`VmPin`/`oom_score` | [brendangregg.com/linuxperf.html](https://www.brendangregg.com/linuxperf.html) |
| **内核源码** | Linux Kernel `mm/oom_kill.c` & `kernel/fork.c` & `mm/memory.c` | `oom_badness()` 精确打分公式、`copy_pte_range()` 标只读与 `do_wp_page()` CoW 写时分裂 | [torvalds/linux mm/oom_kill.c](https://github.com/torvalds/linux/blob/master/mm/oom_kill.c) |
| **标杆源码** | `huggingface/safetensors` | 8B Header + 原始二进制对齐格式与 `mmap` 零拷贝多进程共享物理页机制 | [safetensors/src/tensor.rs](https://github.com/huggingface/safetensors/blob/main/safetensors/src/tensor.rs) |
| **标杆源码 / 论文** | `firecracker-microvm/firecracker`（NSDI 2020） | `mmap(MAP_PRIVATE)` / `userfaultfd` 按需分页快照恢复与 VirtIO Balloon `MADV_DONTNEED` 回收 | [src/vmm/src/persist.rs](https://github.com/firecracker-microvm/firecracker/blob/main/src/vmm/src/persist.rs) |
| **标杆源码 / 论文** | `OpenHands/OpenHands`（ICLR 2025） | Coding Agent 沙箱内 `setsid` + `killpg` 进程组原子终止与防孤儿/端口泄漏设计 | [openhands/runtime/utils/bash.py](https://github.com/OpenHands/OpenHands/blob/main/openhands/runtime/utils/bash.py) |
| **标杆源码 / 论文** | `LMCache/LMCache`（2025）& `vllm-project/vllm` | 有界 `PinMemoryAllocator` 池化、Host Pinned vs Pageable PCIe DMA 带宽差异及 THP/Swap 治理 | [lmcache/v1/memory_management.py](https://github.com/LMCache/LMCache/blob/main/lmcache/v1/memory_management.py) |
| **站内关联章节** | 同阶段 & 阶段 2 / 阶段 5 衔接节点 | 硬件缓存层级、容器 cgroups v2 隔离、沙箱工程化与 KV 卸载拐点 | [cpp-memory-cache](/notes/00-foundations/cpp-memory-cache/) / [container-primitives](/notes/00-foundations/container-primitives/) / [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) |

---

## 5. 知识掌握清单
**L1 · 基础模型与核心指标**
- [ ] 讲清 Linux 中进程与线程通过 `clone()` 标志位共享/隔离哪些内核资源（VM、FD、信号、栈），以及为何多线程/CUDA 进程中严禁 `fork()`
- [ ] 能根据退出码 `130`/`137`/`139`/`141`/`143` 立刻反推对应 POSIX 信号，并解释为何 `kill -9` 杀不死僵尸进程（`Z`）和不可中断睡眠进程（`D`）
- [ ] 区分匿名页、文件页（Page Cache）、`shmem`/`tmpfs` 与锁页内存（`VmPin`），准确解读 `VSZ`、`RSS`、`PSS`、`USS` 与 `MemAvailable` 的工程边界

**L2 · 内核机制与定量手算**
- [ ] 能对任意 48 位虚拟地址手工完成 `[9|9|9|9|12]` 四级页表（PGD→P4D→PUD→PMD→PTE）逐位翻译，并解释 PTE 的 `P` 与 `R/W` 位如何分别驱动按需分页与 CoW
- [ ] 能用公式 $\text{TLB Reach} = N_{\text{TLB}} \times \text{PageSize}$ 精确量化 14 GB 模型下 `4 KB` 页 vs `2 MB` 大页的 TLB 覆盖率与页表内存差异，并讲清为何生产推荐 THP=`madvise`
- [ ] 完整推演 PyTorch `DataLoader(num_workers=8)` 在 `fork()` 下因 CPython `ob_refcnt` 写入引发 CoW 内存 8× 爆炸的物理过程及无引用计数根治方案
- [ ] 能画图并定量对比 `read()`+`pickle` 与 `mmap`+`safetensors` 的内存拷贝次数、多进程物理页共享与 `posix_fadvise(DONTNEED)` 缓存回收机制

**L3 · 生产排障与架构治理**
- [ ] 掌握 Linux `mm/oom_kill.c` 的 `oom_badness()` 打分逻辑与 `oom_score_adj`（`-1000` 到 `+1000`），能逐行解剖真实 `dmesg -T` OOM 尸检日志区分全局 OOM 与 cgroup OOM
- [ ] 讲清 Pageable vs Host Pinned Memory（`cudaHostAlloc`）对 PCIe DMA 带宽与异步流重叠的影响，以及为何必须对锁页池封顶并 `swapoff -a`
- [ ] 能使用 `start_new_session=True` + `killpg(SIGTERM→SIGKILL)` + `waitpid()`（配合 cgroups v2 `cgroup.kill`）实现零孤儿、零僵尸的沙箱进程树清理
- [ ] 熟练运用 Brendan Gregg USE 清单（`vmstat`、`iostat`、`smem`、`smaps_rollup`、`pmap`、`strace`、`lsof`、`ss`、`nvidia-smi dmon`）在 3 分钟内定位内存与进程故障

---

## 6. 单卡 / 本地动手 Lab
### 6.1 内置 Red→Green Kata 操作与设计契约（Tier 0 纯 CPU，跨平台免 root）

> **快速上手 TDD Kata（纯 CPU 跨平台可跑，无需 root/Linux）**：打开 [`./labs/exercise.py`](./labs/exercise.py) 动手实现 `PageTableMMU` 虚拟页表/CoW 翻译器、`compute_pss_mb` 公平内存对账器与 `diagnose_oom_candidates` OOM 选杀诊断器，运行 `python scripts/run-labs.py --node linux-process-mem` 验证通关；运行 `--mode bugs` 可复现多进程 RSS 误叠加与 `fork` CoW 爆炸陷阱（详见 [`./labs/README.md`](./labs/README.md)）。

```bash
# 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node linux-process-mem

# 2. 补全 ./labs/exercise.py 后验证 5/5 PASS (GREEN)
python scripts/run-labs.py --node linux-process-mem

# 3. 运行故障注入演练（DataLoader fork CoW 放大 5x + 多卡 mmap RSS 误叠加）
python scripts/run-labs.py --node linux-process-mem --mode bugs

# 4. 对照参考实现
python scripts/run-labs.py --node linux-process-mem --mode solution --no-record
```

**核心类/函数与必须严守的设计契约（Design Contract & Edge Cases）**：

1. **`PageTableMMU`**（`mmap_anonymous`, `translate`, `fork_cow`, `memory_stats`）：
   - `mmap_anonymous(va_start, size_bytes, *, writable=True) -> int`：必须校验 `va_start` 与 `size_bytes` 按 `self.page_size` 对齐且不与已有 VMA 重叠；仅增长 `vsz_bytes`，**绝不预先分配物理页帧**（`rss_bytes` 保持不变）。
   - `translate(va, *, write=False) -> dict`：若 `va` 落在未映射区域，或对 `writable=False` 的只读 VMA 执行 `write=True`，必须抛出 **`PermissionError`**（模拟 `SIGSEGV`）。按 `vpn, offset = divmod(va, self.page_size)` 拆分：若 `vpn` 未常驻则分配新 `pfn` 并计 `minor_faults += 1`、`fault="minor_demand_page"`；若 `write=True` 且 PTE 标记 `cow=True`，则分配全新私有 `pfn` 并同时递增 `minor_faults += 1` 与 `cow_faults += 1`、`fault="cow"`；返回 `{"va", "pa", "vpn", "pfn", "offset", "fault"}`，其中 `pa = pfn * page_size + offset`。
   - `fork_cow() -> PageTableMMU`：父子进程共享同一个全局物理页帧分配器；将**父子双方**所有可写常驻页的 PTE 均标为 `cow=True` 并指向同一 `pfn`（`fork` 瞬间新增物理页为 `0`！）。
   - `memory_stats() -> dict[str, int]`：精确返回 `{"vsz_bytes", "rss_bytes", "resident_pages", "minor_faults", "cow_faults"}`。
2. **`ProcessMemInfo` & `compute_pss_mb(proc)`**：
   - 校验 `rss_mb >= shared_mb >= 0` 与 `num_sharers >= 1`，精确按 `(rss_mb - shared_mb) + shared_mb / num_sharers` 计算单进程公平物理内存占用。
3. **`diagnose_oom_candidates(processes, total_ram_mb, memory_limit_mb=None) -> dict`**：
   - **`oom_score_adj <= -1000` 的进程严格免疫**，绝不能进入可击杀候选榜；
   - 其余进程得分：`max(0, min(1000, round((rss_mb / total_ram_mb) * 1000) + oom_score_adj))`；
   - 候选榜排序键必须确定性为 **`(-oom_score, -rss_mb, pid)`**；
   - 是否超预算按全机真实 **`total_pss_mb > (memory_limit_mb or total_ram_mb)`** 判定（绝不能误用 `sum(rss_mb)`！）；超预算且存在可击杀进程时选中榜首并输出 Linux `SIGKILL` 退出码 **`137`**，否则 `0`。

### 6.2 真实 Linux / WSL2 现场取证 Lab

#### Lab 1：受控内存增长、CoW 放大与 OOM Killer 现场取证
- **目标文件**：`./labs/oom_observe.py` 与 `./labs/oom_report.md`
- **操作步骤（Linux / WSL2）**：
  1. 终端 A 运行监控：`vmstat 1`；终端 B 写一个脚本每秒追加分配 `32 MB` 字节数组并逐页写入（触发真实 `RssAnon` 增长），同时打印 `/proc/self/status` 中的 `VmRSS` 与 `smaps_rollup` 的 `Pss`。
  2. 为避免打垮整机桌面，使用 `systemd-run --user --scope -p MemoryMax=256M -p MemorySwapMax=0 python3 ./labs/oom_observe.py`（或 Docker `--memory=256m --memory-swap=256m`）将其关在 256 MB 笼子里运行。
  3. 记录脚本退出的精确退出码（`echo $?`），并用 `dmesg -T | tail -n 30` 摘录内核 OOM 日志写入 `./labs/oom_report.md`。
- **预期观察**：退出码精确为 **`137`**（`128 + 9`）；`dmesg` 中清晰出现 `Memory cgroup out of memory: Killed process <pid> (python3)` 以及当时的 `anon-rss` 数值；在触顶前 `vmstat` 的 `free` 下降但直至无页可回收才触发强杀。
- **常见踩坑**：在 Python 中只写 `bytearray(256 * 1024 * 1024)` 而不写入内容时，Linux 延迟分配（Overcommit）会让 `RSS` 几乎保持为 0，必须逐页触摸才会真正分配物理页帧。

#### Lab 2：`strace` 透视 `import torch` 与 `safetensors` 权重加载的系统调用
- **目标文件**：`./labs/strace_weight_load.py` 与 `./labs/strace_notes.md`
- **操作步骤（Linux / WSL2）**：
  1. 用脚本生成一个包含 `500 MB` FP32 张量的 `model.pt`（`torch.save`）与 `model.safetensors`（`safetensors.torch.save_file`）。
  2. 分别执行：
     - `strace -c -f python3 -c "import torch; torch.load('model.pt', weights_only=True)"`
     - `strace -c -f python3 -c "from safetensors.torch import load_file; load_file('model.safetensors')"`
     - 再用 `strace -e trace=openat,mmap,read -f` 抓前 50 条关键调用，定位映射 `.safetensors` 的那一行 `mmap(...)` 系统调用。
  3. 额外运行 `strace -c python3 -c "import torch"`，观察单次导入 PyTorch 竟然触发了多少次 `openat`/`stat`/`mmap`（通常达数千次）。
- **预期观察**：`load_file('model.safetensors')` 几乎没有大块 `read()` 调用，核心是一次按文件大小执行的 `mmap(..., PROT_READ, MAP_PRIVATE, fd, 0)`；总耗时与峰值 `RssAnon` 显著低于 `torch.load`。
- **常见踩坑**：在未清缓存时第二次测试受 Page Cache 命中加速，横向对比磁盘冷读性能需关注首次加载（或 root 下 `echo 3 > /proc/sys/vm/drop_caches` 清缓存）以区分冷盘 IO 与热缓存内存拷贝开销。

### 6.3 生产级进阶改造挑战（Stretch Challenges）

1. **Stretch 1：给 `PageTableMMU` 扩展 2 MB 大页与固定容量 LRU TLB 模拟器**：
   - 在 `./labs/exercise.py` 的副本中为 `PageTableMMU` 增加 `tlb_capacity=64`（LRU 淘汰策略）与 `hugepage=True`（`2 MiB` 页）支持，统计 `tlb_hits`、`tlb_misses` 与模拟 Page Walk 周期数（4 KB 走 4 级、2 MB 走 3 级）。在模拟随机遍历 `64 MiB` 权重张量时，画出 4 KB 与 2 MB 两种模式下的 TLB 命中率与总访存延迟对比曲线。
2. **Stretch 2：`userfaultfd` 远程按需分页快照加载器仿真**：
   - 扩展 `translate()` 支持第三类缺页 `major_remote_fault`（从模拟远程对象存储按 4 KB 页拉取，单页耗时 `150 µs`，支持 16 页批量预读 `MADV_WILLNEED`），模拟 Firecracker MicroVM 冷启仅访问 1 GB 快照中 `3%` 热工作集时的端到端恢复延迟，并与全量 `read()` 1 GB 对比。
3. **Stretch 3：生产级 `ProcessTreeReaper` 进程组与内存卫士**：
   - 编写一个支持 `start_new_session=True`、`os.killpg(SIGTERM → SIGKILL)`、`waitpid()` 与每 200 ms 轮询 `/proc/<pid>/smaps_rollup` 汇总整棵子进程树 `sum(PSS)` 的守护封装；构造恶意孙进程（`bash -c "python3 -m http.server 19999 & sleep 60"`）进行压力测试，验证超时后 `19999` 端口在 50 ms 内释放且 `ps` 零孤儿、零僵尸。

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **为什么 `safetensors` 配合 `mmap` 加载大模型权重比传统 `pickle`（`torch.load`）快得多，且在多卡张量并行（TP）场景下能极大节省宿主机内存？**

<details>
<summary>参考思路与关键要点</summary>

- **零拷贝**：`safetensors` 把 8B 头长 + 元数据 JSON 与对齐的原始张量二进制分开存放，通过 `mmap` 直接把文件页映射到进程虚拟地址空间，省去了“Page Cache → 用户态 bytes 缓冲 → Tensor 堆内存”的 2 次全量 CPU 拷贝和 Python 对象图反序列化。
- **按需切片加载（Demand Paging）**：在 4 卡/8 卡 TP 启动时，每个 Rank 只需要加载权重矩阵的 $1/N$ 分片，`mmap` 配合切片读取仅触发该分片对应磁盘页的缺页中断，完全不读其他分片。
- **物理页共享与安全**：多进程访问同一份未修改的只读权重页时，操作系统页表将其指向同一份内核 Page Cache，总物理内存占用（`sum(PSS)`）只有 1 份而非 $N$ 份，且彻底规避了 `pickle` 反序列化 `__reduce__` 执行任意代码的 RCE 漏洞。

</details>

2. **`SIGTERM` 与 `SIGKILL` 有什么本质区别？为什么 Agent 沙箱和异步推理服务关闭时要优先发 `SIGTERM` 给宽限期，超时后再升级 `SIGKILL`？**

<details>
<summary>参考思路与关键要点</summary>

- `SIGTERM (15)` 是**可被用户态进程捕获、阻塞或忽略**的“礼貌终止”信号（默认未捕获退出码 `143`）；`SIGKILL (9)` 由内核直接强制销毁进程，**无法被任何用户态信号处理器拦截**（退出码 `137`）。
- 优先发送 `SIGTERM` 能让服务或沙箱有机会执行优雅停机（Graceful Shutdown）：排空正在进行的 SSE 流式响应、把 Checkpoint/SQLite WAL 刷盘、向注册中心摘流、释放锁和临时文件、并向自己派生的子进程组传播终止信号。
- 如果进程陷入死循环、死锁或忽略了 `SIGTERM`，宽限期（如 5–10 秒）到期后必须升级 `SIGKILL` 兜底，且针对带子进程树的沙箱必须对**整个进程组 `os.killpg(pgid, sig)`** 发送信号并 `waitpid()`，防止孤儿与僵尸泄漏。

</details>

3. **在 Linux GPU 服务器上敲 `free -h`，发现 `free` 只剩几百 MB 但服务跑得很稳也没触发 OOM，为什么排查内存压力必须看 `available` 而不是 `free`？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 内核的哲学是 **“空闲的 RAM 就是浪费的 RAM”**。只要系统有空闲内存，内核就会把读取过的数据集、权重文件、日志文件积极缓存进 **Page Cache（`buff/cache`）** 以加速后续 IO，因此运行一段时间的服务器 `MemFree` 往往很小。
- 这些干净的文件页（Clean Page Cache）和可回收内核对象（`SReclaimable`）在应用程序需要新内存时可被内核瞬间回收释放，并不会导致 OOM。
- `/proc/meminfo` 的 `MemAvailable`（即 `free -h` 的 `available` 列）已扣除了系统保留水位线并计入了可无痛回收的缓存，同时扣除了不可回收的 `shmem`/`tmpfs`/`VmPin`，因此它才是衡量距离真正内存耗尽（OOM）的真实余量指标。

</details>

4. **为什么在 Linux 上跑 PyTorch `DataLoader(num_workers=8)` 时，即使所有 Worker 都只读一个共享的 Python 列表（如百万条样本路径），宿主机内存仍然会随着训练步数缓慢爬升直至 OOM？为什么 `gc.freeze()` 也不能彻底解决？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 默认使用 `fork()` 启动 Worker，内核通过 `ptep_set_wrprotect()` 将父子双方的可写页标为只读，仅在某页发生**写操作**时触发 `do_wp_page()` 复制该 4 KB 物理页。
- 然而 CPython 的内存管理基于引用计数（`PyObject->ob_refcnt`），每次在 Worker 中读取列表里的 Python 字符串或对象，解释器都会执行 `Py_INCREF` / `Py_DECREF`，**这在 CPU 与页表层面属于写操作**！于是原本只读的共享页被一个个“写脏”，触发 CoW 物理页复制，8 个 Worker 最终把父进程内存复制出近 8 份新副本（总计 `9×` 占用）。
- `gc.freeze()` 只冻结了循环垃圾回收链表头指针的改写，但无法消除 `ob_refcnt` 的常规增减。
- **工程根治**：不要把巨型 Python `list`/`dict` 留给 `fork` 子进程读取，改为无 Python 对象头的连续 C 内存结构（`NumPy` 字节+偏移数组、`torch.Tensor`、Apache Arrow、`mmap`/LMDB），或使用 `multiprocessing_context="spawn"`。

</details>

5. **同样是调用 `malloc(1 GB)` 或 `mmap(1 GB)`，为什么进程 `VSZ` 立刻增加了 1 GB，但 `RSS` 几乎不变？这给容器/训练节点的内存监控带来了什么隐患？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 默认启用**按需分页（Demand Paging）与内存超发（Overcommit）**：`mmap` 仅在内核进程描述符里新增一段虚拟内存区域（`vm_area_struct`），所有对应 PTE 保持 `P=0`，不立刻分配物理页帧（只涨 `VSZ`）。直到 CPU 首次读写具体虚拟地址触发缺页异常（Minor Page Fault），内核才按 4 KB（或 2 MB 大页）真正分配物理页并计入 `RSS`。
- **隐患**：如果推理服务在启动阶段只“预分配”了大缓冲区或 KV 卸载池但未逐页触摸初始化（Pre-touch），启动健康检查时 `RSS` 看似很低、Pod 调度超卖看似安全；等到线上流量高峰首次写入这些页面时，物理内存瞬间飙升，一方面引发大量 Minor Page Fault 毛刺，另一方面可能直接打爆 cgroup `memory.max` 触发猝不及防的退出码 `137` 强杀。

</details>

6. **【定量计算 + Bug 诊断】一台 64 GiB RAM 宿主机运行 4 个推理 Worker（PID 101–104），每个进程 `mmap` 共享同一份 `12 GiB` 权重（全部常驻）且各自持有 `4 GiB` 私有匿名堆，此外还有一个 `oom_score_adj = -1000` 的宿主机监控进程（PID 10，独占 `2 GiB`）和一个泄漏到 `18 GiB` 私有匿名页的日志采集器（PID 200，`oom_score_adj = +200`）。请问：（1）全机真实用户态 `sum(PSS)` 是多少，为何比 `sum(RSS)` 小那么多？（2）若容器/主机触发 OOM Killer，精确计算各候选进程的 `oom_score` 并指出谁会被强杀、退出码是多少、杀完后能释放多少真实物理内存（`USS`）？**

<details>
<summary>参考思路与关键要点</summary>

1. **真实 `PSS` vs 虚假 `RSS` 对账**：
   - 每个推理 Worker：`RSS = 4 + 12 = 16 GiB`，`PSS = 4 + 12/4 = 7 GiB`。4 个 Worker 合计：`sum(RSS) = 64 GiB`，而真实 **`sum(PSS) = 4 × 7 = 28 GiB`**（`sum(RSS)` 重复计算了 3 份 12 GiB 共享权重，凭空虚高了 `36 GiB`！）。
   - 加上 PID 10（`2 GiB`）与 PID 200（`18 GiB`）：全机 `sum(RSS) = 84 GiB`（超过 64 GiB 物理内存的荒谬幻觉），而真实用户态总内存 **`sum(PSS) = 28 + 2 + 18 = 48 GiB`**。
2. **Linux OOM Killer 选杀计算（`total_ram = 64 GiB`）**：
   - **PID 10**：`oom_score_adj = -1000` → **绝对免疫**，不进入候选榜。
   - **PID 101–104（每个推理 Worker）**：内核按 `RSS`（`16 GiB`）打分：$\text{round}(16 / 64 \times 1000) + 0 = \mathbf{250}$。
   - **PID 200（日志采集器）**：$\text{round}(18 / 64 \times 1000) + 200 = 281 + 200 = \mathbf{481}$。
   - **处决结果**：PID 200 得分最高（`481 > 250`），内核向其发送 `SIGKILL (9)`，退出码 **`137`**；由于 PID 200 的 18 GiB 全为独占匿名页（`USS = 18 GiB`），杀完后立刻归还整整 **`18 GiB`** 物理内存！
   - **延伸警示**：如果 PID 200 的 `oom_score_adj` 为 `0` 而某推理 Worker 共享了 24 GiB 文件页使 `RSS` 超过 PID 200，内核按 `RSS` 打分可能会误杀推理 Worker，且杀完后共享页仍被其他 3 个 Worker 持有，仅释放极少的 `USS`（4 GiB）！因此在生产环境中，应调高非核心采集器的 `oom_score_adj`（如 `+300`）并调低核心推理引擎的 `oom_score_adj`（如 `-500`）。

</details>

7. **【Staff-Level 系统设计 · 三连追问】请为一个承载 8 卡 H100（每台 1 TB Host RAM）的多模型 70B 推理与在线微调混合集群，设计一套完整的宿主机 Linux 进程与虚拟内存治理方案。**
   - **追问 1（架构设计）**：8 卡 TP=8 拉起 70B（140 GB BF16）模型，既要冷启动 `< 5 s` 又不能在容器内因 Page Cache 触发 OOM-137，同时还要跑多 Worker 数据加载，你的整体内存分层与加载架构怎么定？
   - **追问 2（深层权衡）**：上线后接入了 LMCache 把多轮 Agent KV Cache 卸载到 CPU DRAM（目标 PCIe 带宽打满 `50 GB/s`），但线上 P99 TPOT 却每隔几分钟出现一次 `80 ms` 毛刺，随后偶尔整机触发 OOM。请从内核原语层定位两大元凶并给出精确调优参数。
   - **追问 3（极端线上故障）**：凌晨 3 点报警称某节点上 4 个训练进程卡死，运维敲 `kill -9 <pid>` 居然毫无反应，紧接着同机其他健康容器陆续被 OOM-137 杀掉。你在 3 分钟内依次敲哪 4 条命令定性，并设计系统级防复发机制？

<details>
<summary>参考思路与关键要点（Staff 级完整答法）</summary>

- **Turn 1（权重零拷贝 + 内存分桶 + 进程模型）**：
  1. **权重加载**：统一转为 **`safetensors`** 格式，TP=8 各 Rank 并发 `mmap(MAP_PRIVATE)` + `madvise(MADV_SEQUENTIAL)` 按各自 `1/8` 分片按需缺页加载并直接异步流式 `H2D`；单分片仅 `17.5 GB`，全机 `sum(PSS)` 仅 `1×140 GB` 且免除二次 CPU 拷贝；加载完成后立即对权重文件 FD 执行 **`posix_fadvise(POSIX_FADV_DONTNEED)`** 主动释放已进 GPU 的冷 Page Cache，彻底避免容器内 `file` 缓存挤压 `memory.max`。
  2. **数据加载**：严禁 `fork()` 共享 Python `list`/`dict`；元数据采用 Apache Arrow / 扁平 NumPy mmap，多 Worker 采用 `spawn` 并在挂载时将 `/dev/shm` 显式调大至 `32–64 GB` 并计入容器 `memory.max` 预算。
  3. **容器预算与 `oom_score_adj` 分级**：严格按 `Anon + Shmem + VmPin + Active_File + 25% Headroom` 设定 cgroup `memory.max`，设 `memory.swap.max=0`；宿主机 `sshd`/`kubelet` 保持 `-999`，核心推理引擎 `-300`，离线微调/日志组件 `+200`。

- **Turn 2（P99 `80 ms` 毛刺与锁页 OOM 根因与治理）**：
  1. **`80 ms` 周期毛刺元凶**：两个典型内核元凶——（a）全局透明大页设为 **`THP = always`**，导致 `khugepaged` 与同步内存紧缩（Direct Compaction）在碎片化 RAM 上阻塞推理线程几十毫秒；（b）未关闭 Swap（`vm.swappiness > 0`），冷匿名页/KV 页被换出后再缺页触发 `50–200 µs` Major Page Fault 级联堵塞。**修复**：`swapoff -a`，`/sys/kernel/mm/transparent_hugepage/enabled` 切回 **`madvise`**，`/sys/kernel/mm/transparent_hugepage/defrag` 设为 `defer+madvise`。
  2. **锁页 OOM 元凶**：为了打满 PCIe Gen5 x16 `~50 GB/s` 异步 DMA，KV 卸载必须用 Host Pinned Memory（`cudaHostAlloc`），但若动态按需申请而不封顶，`VmPin` 会无限吞噬物理内存直到压垮内核不可回收水位线触发 OOM。**修复**：采用 LMCache 风格的**启动期固定容量 `PinMemoryAllocator` Slab 内存池**（例如每台 1 TB 机器硬封顶 `VmPin <= 384 GB`），内部 LRU/FIFO 淘汰复用，杜绝运行时 `cudaHostAlloc` 加锁与锁页失控。

- **Turn 3（`kill -9` 杀不死的故障定性与防复发）**：
  1. **3 分钟 4 条黄金定位命令**：
     - `ps -eo pid,ppid,stat,wchan:32,cmd | grep -E " D | Z "` —— 瞬间确认进程是否处于 **`D`（Uninterruptible Sleep）** 状态，并通过 **`wchan`** 看到卡死在哪个内核函数（如 `nfs_wait_bit_killable`、`blk_mq_get_tag` 或 `nvidia_ioctl`）。
     - `cat /proc/<pid>/stack` —— 直接拉出卡死线程的精确内核调用栈（无需猜测是共享存储挂死还是 NVMe/GPU 驱动死锁）。
     - `dmesg -T | tail -n 50` —— 交叉核验底层硬件/文件系统报错（如 NFS server not responding / PCIe AER / Xid GPU 错误）以及同机连环 OOM 的 `memory.stat`（往往因为 `D` 状态进程手里锁死着海量 `Dirty Page Cache` 或 `VmPin` 无法释放，连累宿主机可用内存耗尽触发 OOM-137 屠杀其他健康容器！）。
     - `iostat -xz 1 3` & `vmstat 1 3` —— 确认 `b`（阻塞队列）与磁盘 `await` 是否全盘雪崩。
  2. **系统级防复发机制**：
     - 共享存储挂载全部改用带超时中断语义的选项（如 NFS 使用 `soft,timeo=30,retrans=3` 或 `intr` 避免永久 `D` 态），并在节点健康检查 Daemon（Node Problem Detector）中持续监控持续超过 60 秒的 `D` 态进程 + PCIe Xid 错误，自动 Cordon 摘流并排空重启异常节点；所有业务容器独立 cgroups v2 隔离 + `memory.oom.group=1` 防止单故障连坐邻居。

</details>
