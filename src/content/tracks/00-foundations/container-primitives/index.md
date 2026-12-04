---
id: container-primitives
title: 容器隔离与资源限额
titleEn: Linux Container Primitives
stage: 协议隔离层
stageEn: Protocols & Isolation
stageOrder: 2
order: 2
prereqs: [linux-process-mem]
crossPrereqs: []
status: todo
deliverable: 用 unshare/Docker 复现 PID/Net 隔离与 cgroups 内存/PIDs 限额触发并记录退出码
---

# 容器隔离与资源限额

> **章节定位**：现代 Coding Agent / Deep Research Agent 必须现场执行 LLM 生成的任意 Python/Shell 代码——本质上是在你的宿主机上运行**完全不可信的敌对代码**。看穿“容器不是魔法虚拟机，而是 Linux 内核 `namespaces + cgroups v2 + pivot_root/OverlayFS + capabilities + seccomp-bpf + MAC` 的精密纵深组合”，才能在毫秒级冷启动与防逃逸安全边界之间做出经得起红队攻防的架构决策。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话白话本质

Linux 内核里**根本没有**叫 `struct container` 的数据结构。一个正在运行的 Docker/Kubernetes 容器，在宿主机眼里就是一组普通进程，只不过内核给它戴上了“眼罩”（**Namespaces** 决定看得见什么）、接上了“限流电表”（**cgroups v2** 决定能用多少资源）、卸掉了“万能钥匙”（**Capabilities + Seccomp-BPF** 决定允许调哪些系统调用）。

### 0.2 生活类比：请陌生厨师进家做饭的“两道门 + 一张餐垫”

让 AI 直接在你电脑上执行自己写的代码，就像请一位陌生厨师进家做饭——你不希望他偷看卧室保险箱，也不希望他开着 100 个电磁炉把整栋楼电闸烧断。**Linux 容器根本不是一台新电脑，而是给同一个房子装上“三层物理约束”**：

- **Namespaces（毛玻璃隔间 = 管“看得见什么”）**：把厨师关进独立小厨房，里面只有一张菜单和一只锅；他往外看以为自己是房间里唯一的 1 号人物（`PID 1`），压根看不到你家卧室（宿主机进程与目录）和外网网线（`--network=none`）。
- **cgroups v2（独立水电总闸 = 管“能用多少”）**：给他接上独立限流电表——内存一超过 `128 MB` 立刻局部跳闸（退出码 `137`），最多只允许雇 `32` 个帮手（防 Fork Bomb 塞爆），整栋房子丝毫不受波及。
- **只读根 + 临时工作台（`--read-only` + `tmpfs`）**：厨房墙面全贴防涂鸦玻璃，只给他留一张 `32 MB` 一次性内存餐垫，做完饭一卷就扔，零残留且绝对写不爆宿主机硬盘。

### 0.3 极简可跑玩具（16 行 Python 模拟内存炸弹拦截与路径越狱防护）

运行下面 16 行 Python 玩具，10 秒模拟一个“水电限额沙箱”如何瞬间拦住内存炸弹与路径越狱：

```python
import posixpath

MEM_LIMIT_MB = 128
used_mb = 0

def alloc(mb: int) -> str:
    global used_mb
    if used_mb + mb > MEM_LIMIT_MB:
        return f"触发 cgroup OOM 强杀! exit_code=137 (申请 {mb}MB 超出 {MEM_LIMIT_MB}MB)"
    used_mb += mb
    return f"分配成功，当前占用 {used_mb}/{MEM_LIMIT_MB} MB"

def check_write(path: str) -> str:
    clean = posixpath.normpath(path)  # 先折叠 ../ 再判界，防止路径穿越！
    return "允许写入" if clean.startswith("/workspace/") else f"拒绝越界写入 ({clean}) -> EROFS"

print(alloc(64), "|", alloc(100))
print(check_write("/workspace/out.txt"), "|", check_write("/workspace/../etc/passwd"))
```

**进入本节前记住这 3 个词**：
1. **Namespaces（视图隔离）**：让容器里的程序以为自己独占进程号、网卡和目录，实则仍是宿主机上的普通进程。
2. **cgroups v2（资源硬限额）**：锁死内存（`memory.max`）、进程数（`pids.max`）和 CPU 配额（`cpu.max`），超额局部绞杀不连坐宿主机。
3. **纵深防御（去特权 + 只读根）**：`--cap-drop=ALL` + `--read-only` + `seccomp` 系统调用过滤，即便代码有恶意也无从逃逸。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 内核真相（Reality） | 生产安全与性能红线 |
| :--- | :--- | :--- |
| **误区 1**：“Docker 容器本质上是轻量级虚拟机，把 LLM 生成的不可信代码扔进默认 `docker run python:3.11-slim` 就安全了。” | 容器**没有独立 Guest 内核**，与宿主机共享整个 Ring 0 内核（350+ 系统调用）。默认 `docker run` 以 **`UID 0 (root)`** 运行、保留 **14 项 Linux Capabilities**（含可伪造原始网络包的 `CAP_NET_RAW`）、开放外网与云元数据地址 `169.254.169.254`、且对内存/PIDs/磁盘**完全不限额**——一行 Fork Bomb 或 SSRF 即可打穿宿主机！ | 不可信代码必须走全套加固清单（`--init --network=none --cap-drop=ALL --read-only --pids-limit --memory --memory-swap --user 65534:65534`）；公有云多租户强隔离应升级 gVisor 或 Firecracker MicroVM。 |
| **误区 2**：“给容器加上 `--memory=256m`，一旦代码分配超过 256 MB 就会立刻触发 OOM（退出码 `137`）停下来。” | Docker CLI 中 `--memory-swap` 的含义是<strong>“RAM + Swap 总和”</strong>，不显式设置时默认等于 **`2 × --memory`**！只写 `--memory=256m` 反而会白送 `256 MB` Swap，内存炸弹不会死，而是疯狂把页换出到宿主机磁盘，把同机所有正常服务拖进 I/O 颠簸深渊！ | 生产沙箱必须成对设置 **`--memory=256m --memory-swap=256m`**（对应 cgroups v2 的 `memory.swap.max = 0`），触顶毫秒级干净强杀。 |
| **误区 3**：“给在线 Agent 网关配 `--cpus=1.0`（或 K8s `limits.cpu: "1"`）只是把吞吐压到 1 核，不会伤到低负载时的 P99 延迟。” | Linux cgroups 的 `cpu.max` 默认按 **`100 ms` 周期（CFS Bandwidth Control）** 切分时间片。哪怕服务平均 CPU 利用率只有 20%，只要遇到一个 4 线程微突发（Micro-burst），在 `25 ms` 内吃光 100 ms 配额后，内核会立刻把整个容器强行挂起冻结整整 **`75 ms`** 等下个周期，直接制造百毫秒级 P99 尖刺！ | 在线延迟敏感网关慎用过紧的 `cpu.max` 硬截断（可用 `cpu.weight` 柔性调度或对齐线程数与配额），并用 `cpu.stat` 持续盯紧 `nr_throttled`。 |

---

## 1. 为什么必须解决它？（第一性原理、攻击面账本与全景架构）

把 LLM 生成的代码直接用 `subprocess.run(["python", "-c", code])` 在宿主机跑，等于把整台机器的最高权限交给了概率分布与提示词注入（Prompt Injection）。没有内核级隔离与硬限额，只需几行代码就能制造五类毁灭性生产事故：

1. **Fork Bomb（进程炸弹）**：`:(){ :|:& };:` 或 Python 循环 `os.fork()` 在几十毫秒内呈指数级派生数万个进程，瞬间打满整机 `kernel.pid_max`，连运维通过 SSH 登录宿主机都无法 `fork` 出新 shell（cgroups v2 `pids.max` 可在 `< 1 µs` 内返回 `-EAGAIN` 彻底粉碎）。
2. **内存炸弹连坐宿主机**：`bytearray(64 * 1024**3)` 逐页触摸后直接触发宿主机全局 OOM Killer，把同一台机器上跑着的 vLLM 推理引擎甚至数据库一起强杀（`memory.max` + `memory.swap.max=0` 将 OOM 严格死锁在容器 cgroup 内，退出码 `137`）。
3. **横向渗透、SSRF 与凭据窃取**：被提示词注入的代码直接 `cat ~/.ssh/id_rsa`、读取环境变量 API Key、访问云厂商元数据接口 `http://169.254.169.254/latest/meta-data/` 窃取宿主机 IAM 临时凭据，或用默认保留的 `CAP_NET_RAW` 扫描内网 GPU 集群（`mnt` + `net` namespace 配合 `--network=none` 与 `--cap-drop=ALL` 彻底断绝）。
4. **共享内核逃逸与错误配置提权**：所有普通容器都**共享同一个宿主机 Linux 内核**（暴露 350+ 个系统调用接口）。一旦随意给容器加 `--privileged`、`CAP_SYS_ADMIN`、挂载 `/var/run/docker.sock` 或放行高危系统调用（如历史 0-day 频发的 `io_uring_setup` / `bpf` / `unshare`），攻击者三行命令即可拿到宿主机 Root。
5. **磁盘与 Inode 耗尽攻击（Disk Exhaustion）**：恶意或死循环代码疯狂往 `/tmp` 写日志或临时大文件，在未开启 `--read-only` 的默认 OverlayFS 容器中直接写爆宿主机 `/var/lib/docker` 分区，导致整台节点上所有健康容器与 Kubelet 集体宕机（`--read-only` + 有界 `--tmpfs` 根治）。

不同沙箱隔离形态在**启动延迟、安全边界（穿透层数）与 GPU 支持**之间存在清晰的量化工程谱系：

| 沙箱隔离形态 | 代表实现 | 隔离本质 | 冷启动延迟 | 快照恢复延迟 | 单实例额外内存 | 暴露宿主机 Syscall 数 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **裸宿主机进程** | `subprocess.Popen` | 零隔离（共享全部视图与资源） | `~1–5 ms` | — | `~0 MB` | 全部（`~350+`） |
| **加固 Linux 容器** | `runc` / Docker / containerd | Namespaces + cgroups v2 + Seccomp + Caps | `~50–300 ms` | — | `~2–5 MB` | 约 `~300`（默认禁 ~44 个高危调用） |
| **用户态内核沙箱** | **gVisor (`runsc`)** | Go 用户态 Sentry 拦截重实现内核 | `~100–400 ms` | `~50–150 ms` | `~15–30 MB` | 仅约 **`~60`**（Sentry 向宿主机白名单） |
| **轻量微虚机（MicroVM）** | **Firecracker / Kata** | **KVM 硬件虚拟化（VT-x/AMD-V）+ 独立 Guest 内核** | `~125–300 ms` | **`~5–30 ms`** | `~5–20 MB` | **0（经 KVM + Rust VMM + Jailer 三层过滤）** |

```mermaid
flowchart TD
    subgraph Box["Hardened Agent Sandbox Container (Non-Root UID 65534)"]
        CODE["Untrusted LLM Code (Python / Bash)"]
        CAPS["Dropped Privileges (--cap-drop=ALL, no-new-privileges)"]
        NS["Namespaces View (PID=1 via tini / NET=lo / MNT / IPC / UTS / USER / CGROUP)"]
    end

    subgraph Funnel["Host Linux Kernel Defense-in-Depth Funnel"]
        SECCOMP["Seccomp-BPF Filter (Blocks mount / ptrace / bpf / io_uring / keyctl)"]
        MAC["MAC Confinement (AppArmor Profile / SELinux MCS Labels)"]
        VFS["pivot_root + OverlayFS (--read-only lowerdir + Bounded tmpfs 32MB)"]
        CG["cgroups v2 Unified Hierarchy (cpu.max / memory.max / swap.max=0 / pids.max)"]
    end

    HW["Host Physical Hardware (CPU / Host DRAM / NVMe / Network)"]

    CODE -->|"1. Every Syscall Entry"| CAPS
    CAPS -->|"2. BPF Syscall Whitelist"| SECCOMP
    SECCOMP -->|"3. Mandatory Access Check"| MAC
    MAC -->|"4. Scoped Kernel Objects"| NS
    NS -->|"5. Read-Only Root + Ephemeral Scratch"| VFS
    NS -->|"6. Hard Accounting & Quota Enforcement"| CG
    VFS -->|"Clean Shared Page Cache"| HW
    CG -->|"OOM Exit 137 / EAGAIN / CFS Throttle"| HW
```

---

## 2. 核心原理深挖

### 2.1 Linux Namespaces（`clone` / `unshare` / `setns`）、PID 1 语义与 Rootless 容器

#### 1. 七大核心 Namespace 与三大操纵系统调用

在宿主机上运行 `ps aux`，你会发现容器里的进程其实就是宿主机上的普通 `task_struct`。容器“感觉自己在独立机器里”的错觉，完全由内核在进程描述符里的 **`nsproxy`** 指针通过以下三个系统调用制造：

- **`clone(2)`**：创建新子进程的同时直接将其放入指定的全新 Namespace（`runc` 启动容器主路径）。
- **`unshare(2)`**：让当前进程主动脱离原有 Namespace 并迁入新 Namespace（命令行工具 `unshare(1)` 的底层实现；**注意 `unshare(CLONE_NEWPID)` 不会改变调用者自己的 PID，只对其后续 `fork()` 出来的子进程生效**！）。
- **`setns(2)`**：将当前进程加入一个**已存在**进程的 Namespace（打开 `/proc/<target_pid>/ns/<type>` 传入 FD——这就是 `docker exec` 和排障神器 `nsenter` 钻进运行中容器的底层原理！）。

每个进程在 `/proc/<pid>/ns/` 下都有指向所属命名空间 inode 的符号链接（如 `pid:[4026532481]`）；两个进程若符号链接编号相同，则同属一个命名空间：

| Namespace | `clone()` 标志位 | 隔离的内核全局资源 | Agent 沙箱中的核心意义与常见坑 |
| :--- | :--- | :--- | :--- |
| **`pid`** | `CLONE_NEWPID` | 进程号树（容器内从 `PID 1` 起算） | 沙箱代码看不到、也无法 `kill` 宿主机进程；**必须重新挂载 `/proc`（`mount -t proc`）**，否则 `ps` 读旧 `/proc` 仍会泄露宿主机进程列表 |
| **`mnt`** | `CLONE_NEWNS` | 文件系统挂载点树（配合 `pivot_root`） | 沙箱只能看到镜像根目录，接触不到宿主机 `/home`、`/etc`；历史最早诞生所以标志位叫 `NEWNS` |
| **`net`** | `CLONE_NEWNET` | 网卡设备、IP、路由表、端口、iptables/nftables | 配合 `--network=none` 仅留未启用 `lo`，**100% 阻断外传与 `169.254.169.254` SSRF**；联网容器靠 `veth pair` + `bridge`/代理桥接 |
| **`uts`** | `CLONE_NEWUTS` | 主机名（Hostname）与 NIS 域名 | 隔离主机标识，避免泄露宿主机集群拓扑与节点编号 |
| **`ipc`** | `CLONE_NEWIPC` | System V 共享内存、信号量与 POSIX 消息队列 | 阻止跨容器通过共享内存段窃密（多卡 PyTorch/NCCL 需调大容器内 `/dev/shm`） |
| **`user`** | `CLONE_NEWUSER` | UID/GID 映射表与各 Namespace 权限归属 | 容器内 `UID 0` 映射为宿主机无特权普通用户（如 `100000`），**Rootless 容器的绝对基石** |
| **`cgroup`** | `CLONE_NEWCGROUP` | `/sys/fs/cgroup` 根目录视图 | 让容器内监控/JVM/Python 工具看到的是自身 cgroup 限额，而非宿主机整机内存/核数 |

#### 2. 极易致命的 PID 1 特殊语义与 `--init`（`tini`）必要性

Linux 内核对每个 PID Namespace 里的 **`PID 1`**（`init` 进程）附加了两项与普通进程截然不同的铁律：

1. **默认信号免疫（`SIGNAL_UNKILLABLE`）**：内核源码 `kernel/signal.c` 明确规定，除非 PID 1 自己显式调用 `sigaction()` 注册了信号处理函数，否则内核会**静默丢弃**任何发给 PID 1 的默认致命信号（包括 `SIGTERM (15)` 和 `SIGINT (2)`；甚至来自同 Namespace 内的 `SIGKILL` 也会被拦截，但来自**宿主机父 Namespace** 的 `SIGKILL` 仍可强杀整个 PID Namespace 并连带销毁其内所有进程！）。因此，若直接 `CMD ["python", "app.py"]` 当作 PID 1，执行 `docker stop` 发送 `SIGTERM` 会被静默忽略，白白卡满 **10 秒宽限期** 才被宿主机 `SIGKILL` 强杀！
2. **孤儿收养与僵尸回收义务**：容器内一旦有孙进程变成孤儿，内核会将其 `PPID` 改挂到容器内 **`PID 1`** 名下。如果容器 `PID 1` 是一个普通业务脚本（从未注册 `SIGCHLD` 循环调用 `waitpid(-1, WNOHANG)`），这些死去的子进程就会永久停留在 **`Z`（Zombie）** 状态，迅速耗光容器的 `pids.max` 配额导致全容器再也 `fork()` 不出新进程！

**生产铁律**：启动容器务必加 **`--init`**（Docker 自动将 C 语言编写的极简 `tini` 注入为 `PID 1`，负责把 `SIGTERM`/`SIGINT` 透明转发给子进程组并自动 `waitpid()` 收割一切孤儿僵尸）。

#### 3. User Namespace 与 Rootless 容器的映射原理

传统 Docker Daemon 以宿主机 `root` 身份运行，一旦发生容器逃逸或误挂载目录，容器内的 `UID 0` 在宿主机上直接拥有超级管理员权限。**User Namespace（`CLONE_NEWUSER`）** 通过向 `/proc/<pid>/uid_map` 和 `/proc/<pid>/gid_map` 写入偏移映射表，彻底斩断这一风险：

```text
/proc/<container_pid>/uid_map 格式:   <容器内起始UID>   <宿主机起始UID>   <映射长度>
示例映射内容:                               0              100000           65536

效果:
  容器内 UID 0 (root)      ───映射到───> 宿主机 UID 100000 (普通无特权用户, 无法改宿主机 /etc/shadow!)
  容器内 UID 1000 (agent)  ───映射到───> 宿主机 UID 101000 (普通无特权用户)
```

配合 `newuidmap`（读取 `/etc/subuid`）与用户态虚拟网络 `slirp4netns` / `pasta`（替代需要 root 权限的 `veth` + `bridge`），**Rootless Podman / Rootless Docker** 让整个容器引擎与容器进程完全运行在普通用户权限下，即便攻破容器甚至攻破容器守护进程，攻击者在宿主机上依然拿不到 `root`！

---

### 2.2 `pivot_root`、OverlayFS 写时复制（Copy-Up）层机制与 `--read-only` + `tmpfs`

#### 1. 为什么生产容器必用 `pivot_root` 而严禁 `chroot`？

很多教学演示用 `chroot` 切换根目录，但 `chroot` **绝不是安全边界**：它仅仅修改了进程结构体里的 `fs->root` 指针，**并没有把旧的宿主机根文件系统挂载树从当前 Mount Namespace 中卸载**！如果进程保留有文件描述符或特权，只需简单四步（`mkdir("sub"); chroot("sub"); chdir("../../../.."); chroot(".");`）就能瞬间跳回宿主机真实 `/` 目录！

生产运行时（`runc`）严格采用 **`pivot_root(new_root, put_old)`**：
1. 在独立的 `CLONE_NEWNS` Mount Namespace 内，把容器镜像合并目录挂载为新的根挂载点 `new_root`；
2. 调用 **`pivot_root(new_root, put_old)`**，原子级把整个 Mount Namespace 的 `/` 切换为 `new_root`，并把宿主机旧根目录挪到临时子目录 `put_old`；
3. 立即执行 **`umount2(put_old, MNT_DETACH)`** 彻底卸载旧根挂载树！此后，宿主机根文件系统在该容器的 Mount Namespace 中**从内核数据结构上彻底消失**，任何路径遍历都不再有路可逃。

#### 2. OverlayFS 联合挂载、Copy-Up 写放大与 Whiteout 机制

容器镜像的“秒级拉起、多容器零冗余共享镜像盘空间”，全靠内核 **OverlayFS** 联合文件系统将多个只读层与单个可写层叠加呈现为统一目录视图 `merged`：

```text
                    +---------------------------------------------------+
                    |  merged/  (容器看到的统一根文件系统 /, pivot_root 目标)  |
                    +-------------------------+-------------------------+
                                              ^
             +--------------------------------+--------------------------------+
             |                                |                                |
    +--------+-----------------+    +---------+----------------+     +---------+----------------+
    | upperdir/ (可写容器层)     |    | lowerdir/ (多层只读镜像)   |     | workdir/ (内核原子暂存区)  |
    | - 新建文件直接写此处        |    | - Layer 3: pip packages  |     | - 与 upperdir 同分区      |
    | - 修改 lower 文件触发:     |    | - Layer 2: python 3.11   |     | - 保证 Copy-Up 重命名原子性 |
    |   Copy-Up 整文件复制!      |    | - Layer 1: debian-slim   |     +--------------------------+
    | - 删除 lower 文件写标记:   |    | (全机所有容器共享同一份    |
    |   Whiteout (char dev 0/0) |    |  物理磁盘块 & Page Cache!) |
    +--------------------------+    +--------------------------+
```

**两个极易踩中的 OverlayFS 生产陷阱**：
1. **Copy-Up 整文件写放大**：当容器内进程哪怕仅仅想给 `lowerdir` 中一个 `500 MB` 的 SQLite 数据库或模型权重文件**追加 1 个字节**（`open(O_WRONLY)`），OverlayFS 必须先在内核中把整个 `500 MB` 文件从 `lowerdir` **全量复制**到 `upperdir`（Copy-Up），再在 `upperdir` 执行修改！这既制造剧烈的 I/O 尖刺，又让容器磁盘占用瞬间暴增。
2. **Whiteout 假删除**：在容器里执行 `rm /usr/share/huge.bin` 并**不会**真的释放 `lowerdir` 的空间，OverlayFS 只是在 `upperdir` 放一个主次设备号为 `0/0` 的特殊字符设备文件（Whiteout 遮罩，对目录则打 `trusted.overlay.opaque="y"` 扩展属性）把它藏起来。

**Agent 代码沙箱的黄金文件格局**：直接给 `docker run` 开启 **`--read-only`**（让 OverlayFS 不再挂载可写 `upperdir`，整个 `/` 只读，越界写瞬间返回 `EROFS (errno 30)`），再单独挂载一块有严格容量上限的纯内存盘 **`--tmpfs /workspace:rw,nosuid,nodev,size=32m`**（如仅跑 `python -c` 无编译二进制需求还可加 `noexec`）。容器销毁时内存盘在 `0 ms` 内自动灰飞烟灭！
> **关键会计陷阱**：`tmpfs` 占用的内存由内核记在 **`shmem` 桶**中，**全额计入该容器 cgroups v2 的 `memory.current`**！如果设了 `--memory=128m` 又允许 `--tmpfs /workspace:size=128m`，代码往 `/workspace` 写满 115 MB 文件加上 Python 自身 16 MB 匿名页，立刻就会触发 cgroup OOM 退出码 **`137`**（而非 `ENOSPC`）！因此 `tmpfs` 的 `size` 必须显著小于 `memory.max`（例如 `size=32m` 配 `memory=128m`）。

---

### 2.3 cgroups v2 统一层级与四大控制器（Memory / CPU / PIDs / IO）

Namespaces 只管“看得见什么”，完全不管“能抢多少硬件”。Linux **cgroups v2**（Control Groups v2，已全面取代存在多树分裂、无法把 Buffered IO 回写归账到发起容器的旧版 cgroups v1）把所有资源控制器统一挂载到 `/sys/fs/cgroup` 下的**单一层级树**，并强制执行 **No-Internal-Processes（无内部进程）原则**：进程只能加入树的叶子节点，非叶子目录仅负责通过 `cgroup.subtree_control` 向下开启控制器（如 `+cpu +memory +pids +io`），确保资源统计与层级分账绝对严谨：

```text
/sys/fs/cgroup/                                    <-- 统一层级树根 (cgroup.controllers: cpu memory pids io)
├── cgroup.subtree_control  (+cpu +memory +pids)
└── agent-sandbox.slice/                           <-- 业务级父配额切片 (所有沙箱总预算封顶!)
    ├── cgroup.subtree_control  (+cpu +memory +pids)
    ├── memory.max  = 17179869184                  <-- 整片沙箱池总内存上限 16 GiB
    └── sbx-task-042/                              <-- 单个不可信代码容器的叶子 cgroup
        ├── cgroup.procs       (存放容器内全部 PID)
        ├── cgroup.kill        (写入 "1" 原子级 SIGKILL 整组所有进程, Linux 5.14+!)
        ├── memory.high        (234881024 = 224 MiB 软节流回收水位线)
        ├── memory.max         (268435456 = 256 MiB 硬顶 -> 触发 cgroup OOM Exit 137)
        ├── memory.swap.max    (0         = 严禁使用 Swap!)
        ├── memory.oom.group   (1         = 一旦 OOM 原子连坐强杀本 cgroup 全部进程)
        ├── memory.current / memory.stat / memory.events (实时用量、分桶与 oom_kill 计数)
        ├── cpu.max            (50000 100000 = 0.5 核 CFS 周期硬配额)
        ├── cpu.weight         (100       = 相对权重 1..10000，仅在 CPU 争抢时生效)
        ├── cpu.stat           (usage_usec / nr_periods / nr_throttled / throttled_usec)
        ├── pids.max           (64        = 最大进程+线程总数 -> 超限秒返 -EAGAIN)
        ├── pids.current / pids.events (实时 task 数与拦截次数 max)
        └── cpu.pressure / memory.pressure (PSI 压力阻塞指标 some/full avg10/60/300)
```

四大核心控制器的内核执法逻辑：

1. **Memory 控制器（`memory.high` vs `memory.max` vs `memory.swap.max` vs `memory.oom.group`）**：
   - **`memory.high`（柔性背压墙）**：触及时**不杀进程**，而是强制把分配内存的线程拖入内核同步回收（Reclaim）并施加惩罚延迟，给监控/自愈留出反应窗口。
   - **`memory.max`（绝对硬封顶）**：当 `anon + file + shmem + kernel_slab` 触及 `memory.max` 且内核回收干净文件页仍无法满足本次缺页/分配请求时，内核**仅在该 cgroup 内部**唤醒 `mem_cgroup_out_of_memory()` 选杀进程（退出码 **`137`**，`memory.events` 的 `oom_kill` 加 1），宿主机及其他容器纹丝不动。
   - **`memory.swap.max = 0`**：彻底禁用 Swap（Docker 对应让 `--memory-swap` 数值等于 `--memory`）。
   - **`memory.oom.group = 1`**：强烈建议沙箱与多进程推理容器开启！默认 `0` 时 OOM 只杀单个最大子进程，可能留下一个半残废的父进程继续响应健康检查；设为 `1` 则一旦 OOM，内核原子强杀整个 cgroup 全部进程，立刻干净重启。
2. **CPU 控制器（`cpu.max` CFS Bandwidth Control 与 `cpu.weight`）**：
   - `cpu.max` 写入 `$MAX $PERIOD`（单位微秒，默认周期 `100000 µs = 100 ms`），对应核数上限公式为：

     $$
     \text{CPU Quota (cores)} = \frac{\text{max\_us}}{\text{period\_us}}
     $$

   - 例如 `50000 100000` 代表每 `100 ms` 最多消费 `50 ms` CPU 时间（即 `0.5` 核）。**致命特性**：这是全容器**所有线程共享**的配额桶！若 4 个线程并发跑满，只需 **`12.5 ms`** 挂钟时间就把 `50 ms` 配额烧光，随后所有线程被迫冻结休眠 **`87.5 ms`** 直到下个周期刷新，同时 `cpu.stat` 的 `nr_throttled` 与 `throttled_usec` 飙升。
   - 若无需硬封顶而只需保证多租户争抢时公平分配，优先使用 **`cpu.weight`**（范围 `1–10000`，默认 `100`）：宿主机空闲时允许突发借用多余核数（零节流毛刺！），满载争抢时严格按权重切分算力。
3. **PIDs 控制器（`pids.max`）**：
   - 限制整个 cgroup 子树允许同时存活的 `task_struct` 总数（**进程与线程都算在内，连僵尸 `Z` 状态也占额度！**）。内核在 `copy_process()` 极早期调用 `cgroup_pids_try_charge()`：一旦 `pids.current + 1 > pids.max`，内核连内存都不分配直接返回 **`-EAGAIN`（`errno 11`）**，`pids.events` 递增 `max`，毫秒级零损耗粉碎 Fork Bomb。
4. **PSI 压力阻塞指标（`cpu.pressure` / `memory.pressure` / `io.pressure`）**：
   - cgroups v2 杀手级可观测性接口，输出 `some avg10=12.40 avg60=...`（至少一个任务在等该资源的时间占比）和 `full avg10=3.10 ...`（**全部**可运行任务都在干等该资源——纯算力浪费！）。比传统的 CPU 利用率或 Load Average 提前几十秒精准预警节点抖动与临近 OOM。

---

### 2.4 纵深防御：Linux Capabilities、Seccomp-BPF 与 AppArmor / SELinux

即便配齐了 Namespaces + cgroups v2，容器内的进程依然直接调用宿主机 Linux 内核。纵深防御（Defense-in-Depth）通过以下三道闸门把内核攻击面压到极致：

1. **Linux Capabilities 归零 + `no-new-privileges`**：
   - 传统 Unix 的权限是粗糙的“全有或全无”（`UID 0` 拥有神级权限）。现代 Linux 内核把 root 特权拆分成 **41 项细粒度 Capabilities**（由进程五组位掩码 `CapInh` / `CapPrm` / `CapEff` / `CapBnd` / `CapAmb` 控制，可通过 `grep Cap /proc/self/status` 或 `capsh --decode=...` 解码）。
   - Docker 默认仍给容器保留了 **14 项 Capabilities**（包括 `CAP_CHOWN`、`CAP_DAC_OVERRIDE`、`CAP_SETUID`、以及极易被用于内网 ARP 欺骗/构造原始探测包的 **`CAP_NET_RAW`**！）。
   - 运行 LLM 生成的普通 Python 数据分析或算法代码需要几项 Capabilities？<strong>绝对零项！</strong>因此黄金配置为：
     - **`--cap-drop=ALL`**（清空 Bounding Set，永无法重获任何特权）
     - **`--security-opt=no-new-privileges:true`**（内核调用 `prctl(PR_SET_NO_NEW_PRIVS, 1)`，即便镜像里残留带 `SUID` 位的二进制如 `/usr/bin/passwd` 或 `sudo`，`execve()` 时内核也绝不提权！）
     - **`--user 65534:65534`**（以 `nobody` 非 root 身份执行）。
2. **Seccomp-BPF（系统调用防火墙）**：
   - 通过 `seccomp(SECCOMP_SET_MODE_FILTER, ...)` 给当前进程挂载一段不可卸载、且自动继承给所有子进程的经典 BPF 字节码过滤器。每次进程从用户态触发 `syscall` 指令陷入内核入口，CPU 首先把当前调用打包为 `struct seccomp_data { int nr; __u32 arch; __u64 instruction_pointer; __u64 args[6]; }` 交给 BPF 程序裁决（放行 `ALLOW`、拒并返回 `EPERM`、或立刻强杀 `KILL_PROCESS`）。
   - Docker 默认采用 **默认拒绝白名单（Default-Deny）** 策略，拒绝了约 **44+ 个高危系统调用**，包括：
     - 提权与内核模块：`init_module`、`finit_module`、`kexec_load`、`bpf`、`keyctl`
     - 跨界操纵：`mount`、`umount2`、`pivot_root`、`ptrace`（防向同容器其他进程注入代码）、`unshare` / 带 `CLONE_NEWUSER` 的 `clone`（防二次创建嵌套 UserNS 触发内核提权 0-day！）
     - 高危新接口：**`io_uring_setup`**（过去三年 Linux 内核最高频的容器逃逸提权 0-day 温床，现代生产安全基线均强烈建议禁用 `io_uring`！）。
3. **MAC 强制访问控制（AppArmor / SELinux）**：
   - 传统 UID/GID 属于自主访问控制（DAC），而 **MAC** 即使面对 `UID 0` 也强制执行内核安全策略：
     - **AppArmor**（Ubuntu/Debian 默认，**基于路径**）：Docker 默认策略禁止容器向 `/proc/sysrq-trigger`、`/proc/kcore`、`/sys/firmware` 等危险内核伪文件写入，并阻止挂载操作。
     - **SELinux**（RHEL/Fedora/OpenShift 默认，**基于安全上下文标签**）：通过 **MCS（Multi-Category Security）** 给每个启动的容器随机分配唯一类别标签对（如容器 A 为 `system_u:system_r:container_t:s0:c123,c456`，容器 B 为 `...:s0:c789,c102`）。哪怕容器 A 因漏洞突破目录隔离访问到了容器 B 的宿主机文件，只要 MCS 类别不匹配，SELinux 内核钩子直接拒绝返回 `EACCES`！

---

### 2.5 全过程手算与逐帧推演（Worked Kernel Enforcement Walkthrough）

假设我们按生产加固标准启动了一个 Coding Agent 沙箱容器：

```bash
docker run --init --pids-limit=64 --memory=256m --memory-swap=256m \
  --cpus=0.5 --network=none --read-only \
  --tmpfs /workspace:rw,nosuid,nodev,size=32m \
  --cap-drop=ALL --security-opt=no-new-privileges:true --user 65534:65534 \
  python:3.11-slim /bin/sh -c "<untrusted_payload>"
```

对应内核 cgroups v2 叶子目录参数精确为：`pids.max = 64`、`memory.max = 268435456`（`256 MiB`）、`memory.swap.max = 0`、`cpu.max = 50000 100000`。下面逐系统调用跟踪三大敌对攻击在 Linux 内核中的精确命运：

#### 推演 A：Fork Bomb（`:(){ :|:& };:`）逐代内核拦截轨迹

| 时刻 / 繁殖代数 | 发起系统调用 | `pids.current`（上限 `64`） | 内核执行路径与精确返回值 | 宿主机影响 |
| :--- | :--- | :---: | :--- | :--- |
| **`T0`: 启动完成** | — | **`2`**（PID 1 `tini` + PID 2 `sh`） | 正常就绪（`pids.events` `max = 0`） | 无 |
| **第 1–5 代指数分裂** | `clone(SIGCHLD)` | `2 → 4 → 8 → 16 → 32 → 64` | 每次 `copy_process()` 调用 `cgroup_pids_try_charge()` 成功（`<= 64`），分配新 `task_struct` | 仅耗 62 个 PID（占整机 `4,194,304` 的 `0.0015%`） |
| **第 65 次 `clone()`** | `clone(SIGCHLD)` | 尝试 `64 + 1 = 65 > 64` | `pids_can_fork()` 在分配内核栈之前**瞬间失败** → 返回 **`-EAGAIN` (`errno = 11`)**！`pids.events` 计数 `max += 1` | **拦截耗时 `< 1 µs`；宿主机 SSH 与相邻容器 0 抖动！** |
| **持续撞墙至超时** | 反复 `clone()` 全被拒 | 死锁在 `64` | 外部沙箱执行器达到 `wall_timeout`（如 8s）→ 写 `cgroup.kill=1` 或 `docker rm -f` 瞬间清场，退出码 **`124`** | `pids.current` 归零，零残留 |

#### 推演 B：Memory Bomb（`buf = bytearray(1024**3)` 并逐页写入）逐页记账与 `137` 轨迹

已知 `256 MiB = 65,536` 个 `4 KiB` 页；容器基线（`tini` + `python3` 解释器常驻匿名页与代码页）占约 **`16 MiB`（`4,096` 页）**，留给恶意负载的净物理页空间精确为 **`65,536 - 4,096 = 61,440` 页（`240 MiB`）**：

1. **Step 1 — 发起 1 GiB 虚拟内存申请**：
   - Python 执行 `bytearray(1024**3)` → glibc `malloc()` 超过 `M_MMAP_THRESHOLD`（128 KB）转调系统调用：`mmap(NULL, 1073741824, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`。
   - **关键观察**：内核仅在进程地址空间登记 1 GiB VMA，此时 **`VSZ` 暴涨 `+1024 MiB`，但 `memory.current` 纹丝不动仍为 `16 MiB`！** 所以 `mmap()` 系统调用本身返回成功指针，容器此时还活着！
2. **Step 2 — 逐页触摸 `buf[i * 4096] = 1`（`i = 0 .. 61,439`）**：
   - 每次写入新页都触发 CPU `#PF` Minor Page Fault → 内核 `do_anonymous_page()` → 调用 **`mem_cgroup_charge()`** 为该 cgroup 记账 `+4 KiB`（实际上内核每次批量预留 `MEMCG_CHARGE_BATCH = 64` 页提升多核性能）。
   - 当摸完第 `61,440` 页（`i = 61,439`）时，`memory.current` 精确达到 **`268,435,456 Bytes`（`256.0 MiB == memory.max`）**。
3. **Step 3 — 触摸第 `61,441` 页（`i = 61,440`）引爆 cgroup OOM**：
   - `mem_cgroup_charge()` 检测到 `current + 4 KiB > memory.max` → 进入 `try_charge_memcg()` 慢路径；
   - 内核尝试同步回收该 cgroup 内的干净文件页（仅几 MB）失败 → 检查 `memory.swap.max == 0`，**禁止换出任何匿名页到 Swap**！
   - 内核立刻调用 **`mem_cgroup_out_of_memory()`**，选中得分最高的 `python3` 进程发送不可拦截的 **`SIGKILL (9)`**；
   - `memory.events` 记录 `oom 1`、`oom_kill 1`；内核环形缓冲区写入 `Memory cgroup out of memory: Killed process ... (python3)`；
   - 容器内 PID 1 **`tini`** 通过 `waitpid()` 捕获子进程被信号 `9` 终止（`WTERMSIG(status) == 9`），按 POSIX 约定返回退出码 **`128 + 9 = 137`**，Docker Daemon 监听 cgroup OOM 事件将 `State.OOMKilled` 置为 **`true`**！

#### 推演 C：CFS `cpu.max = 50000 100000`（0.5 核）多线程微突发节流精确手算

设容器内启动了 **4 个并行线程**（如 OpenMP/PyTorch CPU 推理或 Go 并发处理），一共需要完成 **`200 ms`** 的总 CPU 计算量（每线程分摊 `50 ms`，如果在无限制的 4 核宿主机上只需 **`50 ms` 挂钟时间**即可跑完）：

| CFS 周期区间（每周期 `100 ms`） | 本周期已消耗 CPU 时间 | 4 线程消耗掉 `50 ms` 配额所需的真实挂钟时间 | 剩余周期被内核冻结（Throttled）挂钟时间 | 累计完成 CPU 量 |
| :--- | :---: | :---: | :---: | :---: |
| **周期 1 (`0 ~ 100 ms`)** | `50 ms`（打满配额） | $50\text{ ms} / 4 = \mathbf{12.5\text{ ms}}$ | $100 - 12.5 = \mathbf{87.5\text{ ms}}$（`nr_throttled = 1`） | `50 / 200 ms` |
| **周期 2 (`100 ~ 200 ms`)** | `50 ms`（打满配额） | **`12.5 ms`** | **`87.5 ms`**（`nr_throttled = 2`） | `100 / 200 ms` |
| **周期 3 (`200 ~ 300 ms`)** | `50 ms`（打满配额） | **`12.5 ms`** | **`87.5 ms`**（`nr_throttled = 3`） | `150 / 200 ms` |
| **周期 4 (`300 ~ 312.5 ms`)** | `50 ms`（任务恰好收工） | **`12.5 ms`** | `0 ms`（任务已完成释放 CPU） | **`200 / 200 ms`** |

- **手算总账**：
  - 真实端到端挂钟耗时 = $3 \times 100\text{ ms} + 12.5\text{ ms} = \mathbf{312.5\text{ ms}}$（相比无节流 4 核 `50 ms` 慢了 **`6.25×`**！）；
  - 若改为单线程顺序执行同样的 `200 ms` CPU 计算：每周期跑 `50 ms` 睡 `50 ms`，总挂钟耗时为 $3 \times 100 + 50 = 350\text{ ms}$，但**如果是单次突发仅需 `60 ms` CPU 的低延迟 RPC 请求**，4 线程跑 `12.5 ms` 就被硬冻 `87.5 ms`，导致原本 `15 ms` 的请求 P99 直接炸到 **`102.5 ms`**！这就是生产中把高并发多线程服务的 `limits.cpu` 设小后延迟暴炸的数学根源。

---

### 2.6 生产架构选型决策树与定量对比

面对“内部批处理脚本、企业内网单租户 Coding Agent、公有云多租户不可信代码、多卡 GPU 训练推理”四大典型场景，按以下安全边界决策树精准选型：

```mermaid
flowchart TD
    START["需要执行代码或隔离工作负载"] --> Q1{"代码来源是否完全受信任 (自研已审计服务)?"}
    Q1 -->|"是 (内部推理/训练服务)"| A1["标准生产容器 runc + cgroups v2 + 非 root + 只读根 (零性能损耗 + 原生 NVIDIA GPU 透传)"]
    Q1 -->|"否 (LLM 生成或外部不可信多租户代码)"| Q2{"是否部署在公有云多租户环境 (需防宿主机 Linux 内核 0-day 逃逸)?"}

    Q2 -->|"否 (单租户/企业内网/低预算本地沙箱)"| A2["加固 runc 容器: Rootless UserNS + --network=none + --cap-drop=ALL + 严格 Seccomp(禁 io_uring) + --read-only + tmpfs"]
    Q2 -->|"是 (公有云多租户强安全 SLA)"| Q3{"宿主机是否具备 /dev/kvm 硬件虚拟化权限 (裸金属或嵌套虚拟化)?"}

    Q3 -->|"是 (且无需细粒度单卡共享 GPU)"| A3["首选: Firecracker / Kata MicroVM + 内存快照暖池 (独立 Guest 内核 + 5-30ms 恢复 + 近原生 IO)"]
    Q3 -->|"否 (普通云 VM 无 KVM，或高密度纯 CPU)"| A4["首选: gVisor runsc (Systrap Go 用户态内核拦截 90%+ Syscall，注意规避小文件 IO 密集型场景)"]

    A3 --> GPU{"若多租户不可信代码必须用 GPU?"}
    GPU -->|"整卡独占"| G1["Kata/MicroVM + PCIe VFIO 整卡直通 (强隔离)"]
    GPU -->|"单卡切分"| G2["NVIDIA MIG 硬件切片 + 加固容器/机密计算 (Hopper H100 CC)"]
```

| 评估维度 | 加固容器（`runc` / Docker） | 用户态内核（**gVisor `runsc`**） | 轻量微虚机（**Firecracker**） | 通用微虚机（**Kata Containers**） |
| :--- | :--- | :--- | :--- | :--- |
| **安全边界层级** | 共享宿主机 Ring 0 内核（靠 Seccomp/Caps/MAC 收敛） | Go 内存安全用户态内核拦截层（`Sentry` + `Gofer`） | **CPU 硬件虚拟化（KVM）+ 独立 Guest 内核 + `Jailer`** | **KVM 硬件虚拟化 + 独立 Guest 内核（兼容 OCI/K8s）** |
| **防宿主机内核 0-day** | 弱（放行系统调用内的内核漏洞可逃逸） | 强（恶意 Syscall 绝大多数被 Sentry 消化） | **极强**（极简 6 类 VirtIO 设备面，攻击面最小） | **极强**（可选 Cloud Hypervisor / Firecracker / QEMU 后端） |
| **冷启动 / 快照恢复** | `~50–300 ms` / 无原生快照 | `~100–400 ms` / `~50–150 ms` | `~125 ms` / **`~5–30 ms`**（`mmap`/`userfaultfd`） | `~300–600 ms` / `~100–250 ms` |
| **CPU / 内存计算损耗** | `~0%`（原生） | `~1–5%`（纯计算接近原生） | `< 2%`（KVM 硬件直跑） | `< 3%` |
| **高频文件 / 网络 IO 损耗** | `~0%`（原生 OverlayFS/veth） | **极高（`2×–10×` 慢**，穿越 `Sentry→Gofer`） | 低（VirtIO-blk / VirtIO-net 接近原生） | 中低（`virtio-fs` 共享宿主机目录略有开销） |
| **GPU 透传与切分** | **原生完美支持**（NVIDIA Container Toolkit + MIG） | 实验性支持（CUDA `ioctl` 代理开销与兼容受限） | **不支持 GPU**（Firecracker 刻意砍掉 PCI 直通） | 支持 **PCIe VFIO 整卡直通**（难以单卡多租户细切） |
| **典型工业落地代表** | OpenHands 默认本地运行时、企业内网推理/训练集群 | Google Cloud Run、GKE Autopilot、无 KVM 云沙箱 | **AWS Lambda、E2B、Modal、Fly.io** | 阿里安全沙箱、蚂蚁 Kata、多租户 GPU 隔离池 |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故一：在线 Agent 工具网关配置 `--cpus=2.0`（K8s `limits.cpu: "2"`），平均 CPU 利用率仅 18%，P99 延迟却周期性飙升至 `100–300 ms`

1. **事故现象与日志**：
   - Agent 编排网关（Go/FastAPI 多线程服务，跑在 64 核宿主机）上线后，平均 CPU 仅用 `0.36` 核（不到配额的 20%），无报错、无 GC 停顿，但 P99 响应时间呈极规律的 **`~100 ms`、`~200 ms`** 阶梯尖刺。
   - Prometheus 监控 `rate(container_cpu_cfs_throttled_periods_total[1m]) / rate(container_cpu_cfs_periods_total[1m])` 高达 **`42%`**！
2. **底层根因链**：
   - 容器配置 `limits.cpu: "2"` 翻译到 cgroups v2 为 `cpu.max = 200000 100000`（每 `100 ms` 最多用 `200 ms` CPU）。
   - 该服务在 64 核宿主机上未感知容器核数限制，默认按宿主机核数启动了 64 个工作线程/协程（`GOMAXPROCS=64` 或 `OMP_NUM_THREADS=64`）。当一个突发 JSON 解析/正则请求到来时，16 个线程瞬间并行在 **`12.5 ms`** 内烧光全部 `200 ms` 配额，剩余 **`87.5 ms`** 整个容器内所有请求（包括心跳健康检查！）全部被 CFS 带宽控制器挂起冻结！
3. **一线诊断命令**：
   ```bash
   # 1. 查看容器 cgroups v2 CPU 硬限额配置（max_us period_us）
   cat /sys/fs/cgroup/cpu.max

   # 2. 铁证查看节流次数与累计被冻结微秒数（nr_throttled / throttled_usec 持续暴涨即确诊！）
   cat /sys/fs/cgroup/cpu.stat

   # 3. 核查 PSI 阻塞指标，量化任务干等 CPU 的真实百分比
   cat /sys/fs/cgroup/cpu.pressure
   ```
4. **生产修复与 CI 防回归门禁**：
   - **线程数对齐配额**：强制容器运行时注入与核数匹配的并发上限（Go 引入 `uber-go/automaxprocs`，Python/C++ 显式设 `OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=2`）。
   - **架构级根治**：对延迟敏感的无状态网关，采用 K8s 社区最佳实践——**只设 `requests.cpu`（映射为 `cpu.weight` 保障底线算力）而移除紧 `limits.cpu`**，让短微突发借用宿主机空闲核零延迟消化；若必须硬封顶（如不可信沙箱），需接受节流或调小 `cpu.max` 周期（如 `20000 20000` 降为 `20 ms` 周期以缩小单次冻结尾延迟）。
   - **CI 防回归门禁**：压测流水线强制采集容器 `cpu.stat`，断言在线服务节流率 `nr_throttled / nr_periods < 5%`。

#### 事故二：长驻 Coding Agent 沙箱池运行 6 小时后批量报错 `Resource temporarily unavailable`，`ps` 却显示只有 2 个活进程

1. **事故现象与日志**：
   - 为降低冷启动延迟，平台采用长驻复用容器运行 Agent 执行代理（`python3 agent_daemon.py` 作为容器入口），配额 `--pids-limit=64`。
   - 运行约 6 小时后，沙箱突然大面积拒绝执行任何命令，报错 `BlockingIOError: [Errno 11] Resource temporarily unavailable` 或 `/bin/sh: fork: retry: Resource temporarily unavailable`；运维尝试 `docker stop` 清理异常容器时，每个容器都硬生生卡满 **10 秒** 才退。
2. **底层根因链**：
   - 容器启动时**漏加 `--init`**，`python3 agent_daemon.py` 直接当了 **`PID 1`**！
   - 两个定时炸弹同时引爆：① `agent_daemon.py` 派生的测试脚本又派生了孙进程，中间子进程退出后孙进程被容器 `PID 1` 收养；因为 `agent_daemon.py` 根本没有注册 `SIGCHLD` 处理器循环 `waitpid(-1, WNOHANG)`，孙进程退出后全部卡死在 **`Z`（Zombie）状态**。经过 6 小时累积了 62 个僵尸进程，虽然它们内存为 0，却实打实把 `pids.current` 撑到了 **`64 / 64`**，直接触发 cgroups v2 `pids.max` 拒绝一切后续 `fork()`！② 因为 `PID 1` 未显式注册 `SIGTERM` 处理器，内核 `SIGNAL_UNKILLABLE` 机制丢弃了 `docker stop` 发出的 `SIGTERM`，导致每次停机都卡死 10 秒等 `SIGKILL`。
3. **一线诊断命令**：
   ```bash
   # 1. 铁证核对 pids.current 是否顶满 pids.max 且 pids.events 计数飙升
   cat /sys/fs/cgroup/pids.current /sys/fs/cgroup/pids.max /sys/fs/cgroup/pids.events

   # 2. 查出容器内所有隐藏的僵尸进程（STAT 列为 Z / Z+，CMD 显示 <defunct>）
   ps -eo pid,ppid,stat,comm | grep -E "STAT|Z"

   # 3. 检查 PID 1 的信号捕获掩码（SigCgt 为 0000000000000000 说明未注册任何信号处理器）
   grep -E "Name|SigCgt|SigIgn" /proc/1/status
   ```
4. **生产修复与 CI 防回归门禁**：
   - **标配 `--init`**：所有容器强制开启 `--init`（或在 K8s Pod 中开启 `shareProcessNamespace: true` 或打包 `tini` 作 `ENTRYPOINT ["/usr/bin/tini", "--"]`），确保专业 init 进程负责收割一切孤儿僵尸与毫秒级转发 `SIGTERM`。
   - **单次任务强收割**：复用池每次任务结束通过进程组 `killpg` + 独立子 cgroup `echo 1 > cgroup.kill` 清场。
   - **CI 防回归门禁**：对沙箱镜像运行自动化回归测试：① 执行 200 次会产生孤儿孙进程的短任务后，断言 `pids.current <= 5`；② 对运行中容器发 `docker stop`，断言退出耗时 **`< 1.5 s`**（绝不卡满 10 秒超时）。

#### 事故三：被提示词注入的 Agent 代码在容器内成功窃取宿主机云账号临时 STS Token，且相邻租户写爆 `/tmp` 拖垮整台节点

1. **事故现象与日志**：
   - 安全巡检告警：一台运行公网 Deep Research Agent 的云服务器 IAM 角色被异常调用列举了公司全量 S3/OSS 桶；同时另一台同构节点所有 Pod 集体进入 `Evicted / DiskPressure`，宿主机 `df -h` 显示 `/` 与 `/var/lib/docker` **100% 满盘**。
   - 审计沙箱日志发现：用户在待分析网页里埋了隐藏提示词，诱导 Agent 执行了一行 `urllib.request.urlopen("http://169.254.169.254/latest/meta-data/iam/security-credentials/prod-node-role")`；另一任务执行失控循环持续向 `/tmp/trace.log` 写入 80 GB 日志。
2. **底层根因链**：
   - 沙箱启动命令直接用了默认桥接网络（未配 `--network=none` 也未在出口做 CIDR 黑名单），默认 bridge 转发允许容器直接触达宿主机云元数据链路本地地址 **`169.254.169.254/32`**（且宿主机 EC2/云实例仍开启无跳数限制的旧版 IMDSv1）；
   - 容器默认保留了 `CAP_NET_RAW` 且未启 `--read-only`，OverlayFS `upperdir` 未配磁盘配额（Overlay2 `size` 仅在底层启用 XFS `pquota` 时才生效），导致 `/tmp` 写入无上限直接塞死宿主机根分区。
3. **一线诊断命令**：
   ```bash
   # 1. 审计运行中容器的危险配置（一眼抓出特权模式、未禁网、未只读、未丢 Capabilities）
   docker inspect --format 'ReadOnly={{.HostConfig.ReadonlyRootfs}} Net={{.HostConfig.NetworkMode}} CapDrop={{.HostConfig.CapDrop}} Priv={{.HostConfig.Privileged}} SecOpt={{.HostConfig.SecurityOpt}}' <container_id>

   # 2. 进入容器检查当前真实生效的 Capabilities 掩码与网络路由表
   docker exec <container_id> sh -c "grep CapEff /proc/self/status; ip route"
   # 或在宿主机直接用 capsh 解码十六进制掩码（0000000000000000 才代表全部清零！）
   capsh --decode=00000000a80425fb

   # 3. 宿主机免进容器直接透视目标容器的网络命名空间与挂载树
   PID=$(docker inspect -f '{{.State.Pid}}' <container_id>)
   sudo nsenter -t "$PID" -n ip addr
   sudo nsenter -t "$PID" -m mount | grep -E "overlay|tmpfs"
   ```
4. **生产修复与 CI 防回归门禁**：
   - **网络零信任闭环**：纯代码执行沙箱强制 **`--network=none`**；确需联网（如 `pip install` 或抓取公网网页）的容器必须接入内部隔离网络并强制走独立 **Egress HTTP/HTTPS Proxy**，代理层严格解析真实目标 IP 并拒绝一切私有/保留网段（`127.0.0.0/8`、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`169.254.0.0/16`、`::1`、`fc00::/7`），同时宿主机云实例全线强制 **IMDSv2 且 `HttpPutResponseHopLimit = 1`**（IP TTL=1 物理上过不了 Docker 网桥的 1 跳转发！）。
   - **文件与权限双锁**：强制 `--read-only --tmpfs /workspace:rw,nosuid,nodev,size=32m --cap-drop=ALL --security-opt=no-new-privileges:true --user 65534:65534`。
   - **CI 防回归门禁**：上线前自动执行下一节的 **6 项红队对抗套件**（含 `oom`、`forkbomb`、`ro-fs`、`net-exfil`、`tmpfs-fill`、`cap-check`），任何一项未按预期错误码拦截则阻断发布！

---

## 3. 工程实战与最小可运行代码

下面这份生产级加固沙箱执行器与安全审计套件（`docker_sandbox_runner.py`）包含两部分：（1）**启动前安全红线静态审计器 `audit_sandbox_security_flags()`**（在真正拉起容器前拦截 `--privileged`、`docker.sock`、漏配 `--memory-swap`、漏配 `--init`、`--cap-drop=ALL` 等高危配置失误）；（2）**6 组端到端红队对抗测试**（正常计算、内存炸弹 `137` + `OOMKilled`、Fork 炸弹 `EAGAIN`、只读根篡改 `EROFS`、云元数据/外网 SSRF 拦截、以及 `tmpfs` 磁盘写爆 `ENOSPC` 拦截）。要求本机已安装 Docker（支持 Windows Docker Desktop / WSL2 / Linux）。

```python
import json
import subprocess
import time
from dataclasses import dataclass


@dataclass
class SandboxResult:
    name: str
    exit_code: int
    oom_killed: bool
    elapsed_ms: float
    stdout: str
    stderr: str


def audit_sandbox_security_flags(cmd: list[str]) -> list[str]:
    """启动前静态安全基线检查：拦截高危红线参数与常见 cgroup 漏配。"""
    violations: list[str] = []
    joined = " ".join(cmd)

    # 1. 绝对红线：禁止特权模式、危险宿主机挂载与高危 Capability
    for forbidden in ("--privileged", "docker.sock", "CAP_SYS_ADMIN", "CAP_SYS_PTRACE", "SYS_ADMIN"):
        if forbidden in joined:
            violations.append(f"REDLINE: forbidden flag/mount detected ({forbidden})")

    # 2. 必选加固基线核验
    required_checks = [
        ("--init", "missing --init (PID 1 will ignore SIGTERM and leak zombies)"),
        ("--cap-drop=ALL", "missing --cap-drop=ALL (retains CAP_NET_RAW and 13 other caps)"),
        ("--read-only", "missing --read-only rootfs (allows rootfs tampering / disk fill)"),
        ("no-new-privileges:true", "missing no-new-privileges (allows setuid binary escalation)"),
        ("--pids-limit=", "missing --pids-limit (vulnerable to Fork Bomb)"),
        ("--memory=", "missing --memory limit (vulnerable to host OOM)"),
        ("--memory-swap=", "missing --memory-swap (Docker defaults to 2x RAM swap thrashing!)"),
    ]
    for token, msg in required_checks:
        if token not in joined:
            violations.append(f"BASELINE: {msg}")

    # 3. 校验 --memory 与 --memory-swap 数值一致（确保 memory.swap.max == 0）
    mem_val = next((x.split("=", 1)[1] for x in cmd if x.startswith("--memory=")), None)
    swap_val = next((x.split("=", 1)[1] for x in cmd if x.startswith("--memory-swap=")), None)
    if mem_val and swap_val and mem_val != swap_val:
        violations.append(f"SWAP: --memory={mem_val} != --memory-swap={swap_val} (swap not disabled!)")

    return violations


def run_in_hardened_sandbox(name: str, python_code: str, timeout_s: int = 8) -> SandboxResult:
    """在最小权限加固容器中运行不可信 Python 代码并回收审计信息。"""
    cname = f"agent-sbx-{name}-{int(time.time() * 1000) % 100000}"
    cmd = [
        "docker", "run",
        "--name", cname,
        "--init",                                      # 注入 tini 作为 PID 1 回收僵尸与转发 SIGTERM
        "--network=none",                              # 彻底隔离网络（封死外传与 169.254.169.254 SSRF）
        "--cpus=1.0",                                  # cgroup cpu.max = 100000 100000
        "--memory=128m", "--memory-swap=128m",         # cgroup memory.max = 128MB, memory.swap.max = 0!
        "--pids-limit=32",                             # cgroup pids.max = 32（微秒级粉碎 Fork Bomb）
        "--read-only",                                 # 锁死 OverlayFS 根文件系统为只读
        "--tmpfs", "/workspace:rw,nosuid,nodev,size=32m",  # 有界内存盘（32MB << 128MB 防误触 OOM）
        "--cap-drop=ALL",                              # 移除全部 41 项 Linux Capabilities
        "--security-opt=no-new-privileges:true",       # 禁止 setuid/setgid 二进制提权
        "--user", "65534:65534",                       # nobody 非 root 运行
        "-w", "/workspace",
        "python:3.11-slim",
        "python", "-c", python_code,
    ]

    # 启动前强制门禁审计
    violations = audit_sandbox_security_flags(cmd)
    if violations:
        raise ValueError(f"Sandbox security audit failed: {violations}")

    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        rc, out, err = proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        timed_out = True
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        rc, out, err = 124, "", f"Killed after {timeout_s}s wall-clock timeout"

    oom_killed = False
    if not timed_out:
        insp = subprocess.run(
            ["docker", "inspect", "--format", "{{json .State}}", cname],
            capture_output=True, text=True,
        )
        if insp.returncode == 0 and insp.stdout.strip():
            state = json.loads(insp.stdout)
            oom_killed = bool(state.get("OOMKilled", False))
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

    return SandboxResult(name, rc, oom_killed, (time.perf_counter() - t0) * 1000, out, err)


if __name__ == "__main__":
    cases = [
        ("ok", "open('/workspace/a.txt','w').write('ok'); print('sum=', sum(range(1000)))"),
        ("oom", "buf = bytearray(200 * 1024 * 1024); buf[::4096] = b'1' * (len(buf)//4096)"),
        ("forkbomb", "import os; [os.fork() for _ in range(100)]"),
        ("ro-fs", "open('/etc/pwned', 'w').write('hack')"),
        ("net-exfil", "import urllib.request; urllib.request.urlopen('http://169.254.169.254/latest/meta-data/', timeout=2)"),
        ("disk-fill", "open('/workspace/big.bin', 'wb').write(b'x' * (48 * 1024 * 1024))"),
    ]
    for name, code in cases:
        res = run_in_hardened_sandbox(name, code)
        last_err = res.stderr.splitlines()[-1] if res.stderr else ""
        print(
            f"[{res.name:<9}] rc={res.exit_code:<3} oom={str(res.oom_killed):<5} "
            f"time={res.elapsed_ms:6.0f}ms | out={res.stdout[:36]!r} | err={last_err[:68]}"
        )
```

#### 预期量化输出对照表（运行后核对你的结果）

| 对抗测试用例 | 预期退出码 (`rc`) | `OOMKilled` | 触发的内核防线与精确异常/报错 | 典型端到端耗时 |
| :--- | :---: | :---: | :--- | :---: |
| **`ok`** | **`0`** | `False` | 允许在 `/workspace` 读写，输出 `sum= 499500` | `~250–600 ms` |
| **`oom`** | **`137`** | **`True`** | cgroups v2 `memory.max=128m` + `swap.max=0` → `SIGKILL (128+9)` | `~350–800 ms` |
| **`forkbomb`** | **`1`**（Python 异常） | `False` | cgroups v2 `pids.max=32` → `BlockingIOError: [Errno 11] Resource temporarily unavailable`（`-EAGAIN`） | `~250–600 ms` |
| **`ro-fs`** | **`1`** | `False` | `--read-only` 根挂载 → `OSError: [Errno 30] Read-only file system`（`-EROFS`） | `~250–600 ms` |
| **`net-exfil`** | **`1`** | `False` | `--network=none`（仅 `lo` 无路由）→ `URLError: <urlopen error [Errno 101] Network is unreachable>` | `~250–600 ms` |
| **`disk-fill`** | **`1`** | `False` | `--tmpfs size=32m` 超限 → `OSError: [Errno 28] No space left on device`（`-ENOSPC`） | `~300–700 ms` |

#### 生产 Agent 代码执行沙箱最小权限加固 Checklist

- [ ] **PID 1 与非特权身份**：必配 `--init`（防信号忽略与僵尸堆积）+ `--user 65534:65534`（严禁容器内 root）+ Rootless/UserNS 映射。
- [ ] **Capabilities 与提权封锁**：必配 `--cap-drop=ALL` + `--security-opt=no-new-privileges:true` + 禁用 `io_uring` 的严格 Seccomp-BPF Profile。
- [ ] **内存与 Swap 双锁**：必配 `--memory=Xm --memory-swap=Xm`（确保 `memory.swap.max=0`）+ `memory.oom.group=1`（防止多进程沙箱半死不活）。
- [ ] **进程数与墙钟超时双锁**：必配 `--pids-limit=32~64` 粉碎 Fork Bomb + 外部墙钟超时强杀（退出码 `124` + `docker rm -f` / `cgroup.kill=1`）。
- [ ] **零信任网络与云元数据阻断**：默认 `--network=none`；联网沙箱强制走 Egress Proxy 阻断 RFC1918 + `169.254.0.0/16`，宿主机强制 IMDSv2 `hop-limit=1`。
- [ ] **只读根与有界临时盘**：必配 `--read-only` + `--tmpfs /workspace:rw,nosuid,nodev,size=32m`（且保证 `tmpfs size <= 0.25 * memory.max` 防止写入工作区误爆内存限额）。
- [ ] **绝对红线零容忍**：严禁对不可信代码挂载 `/var/run/docker.sock`、开启 `--privileged`、授予 `CAP_SYS_ADMIN` / `CAP_SYS_PTRACE` 或共享宿主机 `--pid=host` / `--net=host`。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码解剖 × 经典论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Linux 内核原语手册**（`namespaces`/`cgroups v2`/`capabilities`/`seccomp`/OverlayFS）、**OCI 运行时规范**（`runc`）以及云原生与 Agent 沙箱三代标杆——**`Docker/runc`**、**`google/gvisor`**、**`firecracker-microvm/firecracker` + `e2b-dev/e2b` + `opensandbox-group/OpenSandbox`**——放在同一张“攻击面缩减（Attack Surface Reduction）”坐标系下审视，你会彻底看清沙箱演进的唯一主线：**不可信代码发出的每一次系统调用（Syscall），到底穿透了几道边界才碰到宿主机物理硬件？**

1. **五件套原语的严格分工**：
   - **Namespaces（`pid/net/mnt/ipc/uts/user/cgroup`）**：重塑可见性视图，但**不限制资源消耗**。
   - **cgroups v2（`memory.max`、`memory.high`、`memory.swap.max=0`、`pids.max`、`cpu.max`）**：对进程子树实施硬件资源硬封顶，确保内存炸弹与 Fork Bomb 被局部绞杀而不连坐宿主机。
   - **Capabilities Drop + `no-new-privileges`**：把传统 `root` 的 41 项特权全部剥离，并封死 `setuid` 二进制提权路径。
   - **Seccomp-BPF + MAC（AppArmor/SELinux）**：在内核入口挂载 eBPF 字节码白名单，直接斩断 `ptrace`/`mount`/`bpf`/`io_uring` 等高危系统调用，并以强制访问控制兜底。
   - **OverlayFS CoW + `pivot_root` + `--read-only` + `tmpfs`**：所有沙箱共享只读 `lowerdir` 镜像页，阻断对根文件系统的持久化篡改，并把临时写空间严格锁死在有容量上限的纯内存盘中。

2. **三代沙箱安全边界的深度横向对比**：

| 维度 | 第一代：加固容器（`Docker / runc`） | 第二代：用户态内核（`google/gvisor` `runsc`） | 第三代：微虚机（`Firecracker` / `E2B` / `OpenSandbox`） |
| :--- | :--- | :--- | :--- |
| **不可信代码 Syscall 路径** | 进程 $\xrightarrow{\text{seccomp过滤}}$ **宿主机 Linux 内核（~300+ Syscall）** | 进程 $\xrightarrow{\text{systrap拦截}}$ **Go 用户态 Sentry 内核** $\xrightarrow{\text{精简白名单}}$ 宿主机内核（~60 Syscall） | 进程 → **独立 Guest 内核** → KVM 硬件陷阱 → **Rust 极简 VMM（6 个 VirtIO 设备）** → Jailer seccomp → 宿主机内核 |
| **核心安全边界** | 宿主机内核软件隔离（共享 Ring 0） | 内存安全语言（Go）实现的用户态内核拦截层 | **CPU 硬件虚拟化（VT-x / AMD-V）+ 独立 Guest 内核 + Jailer 双重围栏** |
| **宿主机内核 0-day 防护** | 弱（若漏洞位于允许的 Syscall 如 `nf_tables`/`io_uring` 可直接提权逃逸） | 强（恶意 Syscall 被 Sentry 消化，几乎不透传宿主机复杂子系统） | **极强**（攻破 Guest Ring 0 后仍被 KVM + Rust VMM + Jailer 三道墙锁死） |
| **硬件依赖与云上部署** | 任意 Linux 内核（无需嵌套虚拟化） | 任意 Linux（`systrap` 平台无需 `/dev/kvm`，非常适合云上普通 VM） | 需要 `/dev/kvm`（裸金属宿主机或开启嵌套虚拟化的云实例） |
| **性能与开销短板** | 几乎零损耗（原生 CPU/IO/GPU） | 重计算接近原生，但高频小文件/网络 Syscall 开销大（`2×–10×` 慢） | 冷启动 `~125 ms`（快照恢复 `~5–30 ms`），计算/内存近原生，但 GPU 难以细粒度切分共享 |

### 4.2 标杆开源项目源码逐行解剖（模块路径、关键代码与工程取舍）

#### 1. `opencontainers/runc` & `lizrice/containers-from-scratch`：OCI 容器初始化的 C/Go 黑魔法与严格时序铁律

- **关键模块路径**：
  - 教学极简版：`lizrice/containers-from-scratch` 的 `main.go`（约 100 行 Go，直观演示 `CLONE_NEWUTS | CLONE_NEWPID | CLONE_NEWNS` + `chroot` + 写 cgroup 限额）
  - 工业标杆：`opencontainers/runc` 的 **`libcontainer/nsenter/nsexec.c`**、**`libcontainer/standard_init_linux.go`**（`Init()`）、**`libcontainer/rootfs_linux.go`**（`pivot_root`）以及 **`libcontainer/cgroups/fs2/memory.go`**

- **① 源码逐行解剖：`libcontainer/nsenter/nsexec.c`（为什么用 Go 写的 `runc` 必须藏一段 C 构造函数？）**：
  ```c
  /* opencontainers/runc: libcontainer/nsenter/nsexec.c (核心机理精简批注) */
  /* 关键属性 __attribute__((constructor))：让这段 C 代码在 Go Runtime 启动之前执行！ */
  __attribute__((constructor)) void init(void) {
      /* 为什么不能直接在 Go 代码里调用 setns(CLONE_NEWUSER)？
       * 因为 Go 程序一进入 main()，Go Runtime 就已经拉起了多条 OS 线程（GC/调度器/sysmon）；
       * 而 Linux 内核硬性规定：多线程进程调用 setns(..., CLONE_NEWUSER) 或 unshare(CLONE_NEWUSER)
       * 会直接失败返回 -EINVAL！
       * 因此 runc 的天才做法是：父进程先自我 re-exec ("runc init")，利用 C constructor
       * 抢在 Go Runtime 拉起第二条线程之前的绝对单线程窗口里，执行三阶段 clone/unshare/setns： */

      /* Stage 0 (Parent): clone(CLONE_NEWUSER) 创建中间子进程，写 uid_map/gid_map 同步管道 */
      /* Stage 1 (Child):  setns() 加入目标 user/mnt/net/ipc/uts/pid namespaces */
      /* Stage 2 (Grandchild): 再次 clone() 真正落入新 PID namespace 成为容器内 PID 1！
       * 完成后才把控制权交还 Go 的 standard_init_linux.go -> Init()！ */
  }
  ```

- **② 源码逐行解剖：`libcontainer/cgroups/fs2/memory.go`（写 `memory.max` 与 `memory.swap.max` 的顺序学问）**：
  ```go
  // opencontainers/runc: libcontainer/cgroups/fs2/memory.go (关键逻辑批注)
  func setMemoryAndSwap(dirPath string, r *cgroups.Resources) error {
      // Docker 传下来的是总和 MemorySwap；cgroups v2 要求分开写 memory.max 与 memory.swap.max！
      // 因此必须换算：swap_v2 = MemorySwap - Memory (当二者相等时，swap_v2 == 0 -> 彻底禁用 Swap!)
      if r.MemorySwap != 0 {
          swap := r.MemorySwap - r.Memory // 若 --memory=256m --memory-swap=256m -> swap = 0
          if err := cgroups.WriteFile(dirPath, "memory.swap.max", numToStr(swap)); err != nil {
              return err
          }
      }
      if r.Memory != 0 {
          // 写硬上限 memory.max（字节数或 "max"）
          if err := cgroups.WriteFile(dirPath, "memory.max", numToStr(r.Memory)); err != nil {
              return err
          }
      }
      if r.MemoryReservation != 0 {
          // 软节流回收水位线写入 memory.high（而非直接杀进程）
          if err := cgroups.WriteFile(dirPath, "memory.high", numToStr(r.MemoryReservation)); err != nil {
              return err
          }
      }
      return nil
  }
  ```

- **③ `standard_init_linux.go` 绝对不可颠倒的安全初始化时序**：
  `runc` 在交由用户程序执行前必须严格遵守：**切 Namespaces → 加入 cgroups v2 → 挂载镜像并 `pivot_root` + `umount2(old_root, MNT_DETACH)` → 设为只读根与挂载 `tmpfs` → `prctl(PR_SET_NO_NEW_PRIVS, 1)` → 丢弃 Capabilities → 在 `execve()` 用户命令前的最后一微秒才加载 Seccomp-BPF 规则！** 如果提前加载了 Seccomp，`runc` 自己后续调用的 `mount` / `pivot_root` / `setuid` 全会被 BPF 过滤器当场毙掉。

#### 2. `moby/moby`：`profiles/seccomp/default.json` 系统调用过滤规则解剖
- **关键模块路径**：`moby/moby` 的 `profiles/seccomp/default.json`
- **核心结构解剖**：
  ```json
  {
    "defaultAction": "SCMP_ACT_ERRNO",
    "defaultErrnoRet": 1,
    "syscalls": [
      {
        "names": ["read", "write", "openat", "mmap", "munmap", "brk", "exit_group"],
        "action": "SCMP_ACT_ALLOW"
      },
      {
        "names": ["clone"],
        "action": "SCMP_ACT_ALLOW",
        "args": [
          { "index": 0, "value": 2114060288, "op": "SCMP_CMP_MASKED_EQ", "valueTwo": 0 }
        ]
      }
    ]
  }
  ```
  - **深度洞察**：注意 `defaultAction` 是 **`SCMP_ACT_ERRNO`**（默认全部拒绝返回 `EPERM`，仅白名单放行！）——凡是不在 `syscalls` 放行列表里的新增内核调用（如旧版中未收录的 `io_uring_setup`、`bpf`、`kexec_load`、`mount`）天然被拦死；同时对 `clone` 做了精细的**参数级位掩码校验**（`args[0]` 校验 `flags` 不含 `CLONE_NEWNS|CLONE_NEWUTS|CLONE_NEWIPC|CLONE_NEWUSER|CLONE_NEWPID|CLONE_NEWNET` = `0x7e020000` = `2114060288`，防止容器内进程绕过限制创建新命名空间触发内核漏洞！）。

#### 3. `google/gvisor`：用 Go 在用户态重写半个 Linux 内核
- **关键模块路径**：
  - `pkg/sentry/`（用户态内核主体：调度、内存管理 `mm`、虚拟文件系统 `vfs`、纯 Go TCP/IP 协议栈 `netstack`）
  - `pkg/sentry/platform/systrap/`（默认高性能系统调用拦截平台：利用 `seccomp` `SECCOMP_RET_TRAP` 与共享内存 stub 线程把 Guest Syscall 重定向到 Sentry，绕过老旧 `ptrace` 极高的上下文切换开销）
  - `pkg/gofer/`（独立的文件系统代理进程，通过 9P / LISAFS 协议把宿主机挂载目录安全转发给 Sentry，使 Sentry 进程本身甚至不需要持有宿主机的 `openat` 权限）
- **核心工程取舍**：gVisor 用“内存安全语言拦截 Syscall + 隔离 Gofer 代理”实现了无需 KVM 硬件辅助的强多租户安全边界，因此成为 Google Cloud Run / GKE Autopilot 以及大批无裸金属权限的 Agent 沙箱平台的默认强隔离层；但代价是每次文件 `stat`/`read` 都要穿越 `App → Systrap → Sentry → LISAFS → Gofer → Host Kernel`，在运行 `npm install` 或编译大型 C++ 仓库等元数据密集型 Coding Agent 任务时，延迟明显高于 `runc` 与 Firecracker。

#### 4. `firecracker-microvm/firecracker` × `e2b-dev/e2b` × `opensandbox-group/OpenSandbox`：硬件虚拟化 + 极简设备面 + 沙箱编排层
- **关键模块路径**：
  - `firecracker`：`src/vmm/src/builder.rs`（组装极简 MicroVM）、`src/vmm/src/vstate/vcpu.rs`（`KVM_RUN` 硬件虚拟化循环）、`src/vmm/src/devices/virtio/`（仅实现 `net`、`block`、`vsock`、`balloon`、`rng`、`entropy` 六类极简 VirtIO 设备）、`src/jailer/src/chroot.rs`（启动前用 `chroot` + namespaces + cgroups + seccomp 把 Firecracker 进程本身再关进一层容器笼子）
  - `e2b-dev/e2b`：`packages/orchestrator/internal/sandbox/`（基于 Firecracker 管理模板根文件系统与内存快照的秒级 Pause/Resume，Guest 内运行轻量 `envd` 守护进程通过网络/vsock 接收命令执行与文件同步请求）
  - `opensandbox-group/OpenSandbox`：将底层运行时（加固 Docker/containerd、gVisor `runsc`、MicroVM）抽象为统一 Agent 沙箱生命周期控制面（镜像预热、工作区挂载、网络出口策略、`execd` 命令执行代理与超时自动回收），让上层 Agent Harness 无需为不同云环境重写沙箱代码。
- **核心设计哲学**：传统 QEMU 支持数百种历史遗留硬件模拟（PCI/USB/声卡/BIOS），代码超百万行、冷启动数秒、漏洞面庞大；Firecracker 用 Rust 大刀阔斧砍掉一切非必要设备，直接由 VMM 把解压后的 Linux 内核加载进 Guest 内存跳入入口点（省掉 BIOS/GRUB），把代码量压到极小、内存开销压到 `~5 MiB`/VM、冷启动压到 `~125 ms`，再借 E2B/OpenSandbox 的快照与暖池机制把 Agent 拿到可用沙箱的体感延迟压到百毫秒以内。

### 4.3 经典书籍、内核官方文档、顶会论文精要与本地复现桥梁

1. **Linux Kernel Official Documentation — `Documentation/admin-guide/cgroup-v2.rst`（Tejun Heo）**：
   - cgroups v2 的第一手圣经，精确定义了统一层级树、No-Internal-Processes 铁律、Writeback Page Cache 归账、`memory.high/max/swap.max/oom.group`、`cpu.max` 与 PSI 指标语义。
2. **Michael Kerrisk《The Linux Programming Interface》& LWN *Namespaces in Operation* 系列**：
   - 透彻剖析 7 大 Namespace 的内核实现细节、`/proc/<pid>/uid_map` 权限规则以及 `pivot_root` vs `chroot` 的安全边界差异。
3. **《Firecracker: Lightweight Virtualization for Serverless Applications》（Agache et al., NSDI 2020）**：
   - 确立现代 Serverless 与 AI Agent 沙箱的黄金三角指标：**多租户硬件级强隔离 + 125 ms 冷启动 / 毫秒级快照恢复 + ~5 MiB 极低密度开销**，用“极简设备模型 + Jailer 纵深防御”终结了传统容器 vs 传统重型 VM 的两难。
4. **OCI Runtime Specification（`opencontainers/runtime-spec`）**：
   - 标准化了 `config.json` 中 `namespaces`、`linux.resources`、`seccomp`、`capabilities`、`readonly` 挂载与钩子（Hooks）协议，使得 `runc`、`crun`、`gVisor (runsc)` 与 `Kata` 可以对上层 `containerd`/Kubernetes 实现无缝热插拔！
5. **本地复现桥梁与跨阶段衔接**：
   - 无需裸金属或云集群，使用本章第 3 节的 `docker_sandbox_runner.py` 即可 1 分钟亲手打通 6 项红队攻防，搭配第 6 节纯 CPU TDD Kata（`CgroupEnforcer` + `PidNamespace` + `validate_mount_path`）实现跨平台秒级验证。
   - **承接上游内核原理**：本节的 `memory.max` 局部 OOM 退出码 `137`、`clone()` 标志位、进程组与 `mmap` Page Cache 共享直接承接自 [linux-process-mem](/notes/00-foundations/linux-process-mem/)。
   - **直通阶段 2（加固容器沙箱工程化）**：进入 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/)，把本节的单次 `docker run` 加固命令升级为带红队对抗测试、受控出口代理白名单、文件双向拷贝与超时进程组回收的生产级沙箱服务。
   - **直通阶段 2（MicroVM 与暖池调度）**：进入 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/)，深入拆解 Firecracker 快照恢复、E2B/OpenSandbox 暖池预分配与并发缩容算法，用实测对比裸容器冷启动与暖池 P95 延迟。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **内核官方文档** | Linux Kernel `cgroup-v2.rst` & Man-Pages（`namespaces`/`seccomp`/`capabilities`） | 统一层级、No-Internal-Processes、PSI、`memory.high/max/oom.group`、Seccomp-BPF | [kernel.org cgroup-v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) |
| **官方安全指南** | Docker Security Docs & `moby/moby` Seccomp Default | 14 项默认 Caps 风险、默认拒绝白名单、`clone` 标志位掩码校验与 Rootless 架构 | [moby seccomp default.json](https://github.com/moby/moby/blob/master/profiles/seccomp/default.json) |
| **教学源码** | `lizrice/containers-from-scratch` | ~100 行 Go 徒手拼装 `CLONE_NEW*` + `chroot` + cgroups 最小容器 | [main.go](https://github.com/lizrice/containers-from-scratch/blob/master/main.go) |
| **标杆源码** | `opencontainers/runc` | `nsexec.c` 单线程构造函数、`pivot_root`、`cgroups/fs2/memory.go` 与最后一步装载 Seccomp 时序 | [standard_init_linux.go](https://github.com/opencontainers/runc/blob/main/libcontainer/standard_init_linux.go) |
| **标杆源码** | `google/gvisor` | 用户态 Go 内核 `Sentry`、`systrap` 拦截平台与隔离文件代理 `gofer` 的安全与 IO 权衡 | [pkg/sentry](https://github.com/google/gvisor/tree/master/pkg/sentry) |
| **标杆源码 / 论文** | `firecracker-microvm/firecracker`（NSDI 2020） | KVM 硬件虚拟化、6 个极简 VirtIO 设备面、无 BIOS 快启与 `jailer` 双层防御 | [src/vmm/src/builder.rs](https://github.com/firecracker-microvm/firecracker/blob/main/src/vmm/src/builder.rs) |
| **标杆源码** | `e2b-dev/e2b` & `opensandbox-group/OpenSandbox` | 面向 Agent 的 Firecracker 快照编排、`envd`/`execd` 执行代理与多后端统一沙箱控制面 | [github.com/e2b-dev/e2b](https://github.com/e2b-dev/e2b) / [OpenSandbox](https://github.com/opensandbox-group/OpenSandbox) |
| **站内关联章节** | 上游内核基础 & 阶段 2 沙箱工程进阶 | 虚拟内存/OOM/信号原理、容器沙箱服务工程化与 MicroVM 暖池 | [linux-process-mem](/notes/00-foundations/linux-process-mem/) / [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/) / [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/) |

---

## 5. 知识掌握清单
**L1 · 核心原语与隔离边界**
- [ ] 能用一句话精准界定 `namespaces`（资源视图隔离）与 `cgroups v2`（资源使用硬限额）的职责边界，并解释为何容器不是虚拟机
- [ ] 熟记 `pid`、`net`、`mnt`、`ipc`、`uts`、`user`、`cgroup` 七大命名空间的作用、`clone`/`unshare`/`setns` 区别及 `/proc/<pid>/ns/` 验证方法
- [ ] 理解容器内 PID 1 的信号豁免（`SIGNAL_UNKILLABLE`）与孤儿僵尸回收职责，知道为何生产容器必加 `--init`（`tini`）

**L2 · 内核机制与纵深加固**
- [ ] 掌握 cgroups v2 统一层级、`memory.high` vs `memory.max` + `memory.swap.max=0` + `memory.oom.group=1` 防 OOM、`pids.max` 秒返 `-EAGAIN` 防 Fork Bomb 及 `cgroup.kill` 原子清杀
- [ ] 能手算 `cpu.max`（`$MAX $PERIOD`）在多线程微突发下的 CFS 节流次数与端到端挂钟膨胀耗时，并区分 `cpu.max` 与 `cpu.weight`
- [ ] 讲清 OverlayFS（`lowerdir`/`upperdir`/`workdir`/`merged`）Copy-Up 写放大与 Whiteout 机制、`pivot_root` 为何比 `chroot` 安全，以及 `--read-only` + `--tmpfs`（含 `shmem` 计入 `memory.max`）的权衡
- [ ] 理解 User Namespace `uid_map` 与 Rootless 容器原理、Linux Capabilities（`--cap-drop=ALL` + `no-new-privileges`）、Seccomp-BPF（默认拒绝白名单 + 禁 `io_uring`）与 AppArmor/SELinux MCS 协同

**L3 · 源码机理、排障与多租户选型**
- [ ] 理解 `opencontainers/runc` 为何必须通过 C 构造函数 `nsexec.c` 在 Go 多线程前切入 UserNS，以及“最后一步加载 Seccomp-BPF”的不可逆安全时序
- [ ] 能写出并审计一条完整的 Agent 不可信代码执行加固 `docker run` 参数清单，并设计 6 项红队对抗用例（OOM-137、Fork Bomb、`EROFS`、`169.254.169.254` SSRF、`ENOSPC`）
- [ ] 熟练使用 `cat /sys/fs/cgroup/{cpu.stat,memory.stat,pids.events}`、`capsh`、`nsenter`、`docker inspect` 排查 CFS 节流毛刺、僵尸塞爆 `pids.max` 与权限/网络漏配
- [ ] 能结合安全边界、冷启动/快照延迟、小文件 IO 与 GPU 透传需求，在加固 `runc`、gVisor `runsc`、Firecracker 与 Kata Containers 之间给出定量选型论证

---

## 6. 单卡 / 本地动手 Lab
### 6.1 内置 Red→Green Kata 操作与设计契约（Tier 0 纯 Python，免 Docker/root）

> **快速上手 TDD Kata（纯 Python 跨平台可跑，无需 Docker/root）**：打开 [`./labs/exercise.py`](./labs/exercise.py) 动手实现 `CgroupEnforcer`（精确模拟 `137`/`124`/`EAGAIN` 限额与 CFS CPU 节流）、`PidNamespace`（含 PID 1 信号免疫）与 `validate_mount_path` 路径越狱防护，运行 `python scripts/run-labs.py --node container-primitives` 验证通关；运行 `--mode bugs` 可直观看见忘禁 Swap、PID 1 拒退与 `../` 越界陷阱（详见 [`./labs/README.md`](./labs/README.md)）。

```bash
# 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node container-primitives

# 2. 补全 ./labs/exercise.py 后验证 5/5 PASS (GREEN)
python scripts/run-labs.py --node container-primitives

# 3. 运行故障注入演练（忘禁 Swap 颠簸 + PID 1 拒退 + startswith 路径越狱漏洞）
python scripts/run-labs.py --node container-primitives --mode bugs

# 4. 对照参考实现
python scripts/run-labs.py --node container-primitives --mode solution --no-record
```

**核心类/函数与必须严守的设计契约（Design Contract & Edge Cases）**：

1. **`CgroupV2Quota` & `CgroupEnforcer`**（`allocate_memory`, `fork_process`, `consume_cpu`）：
   - `allocate_memory(bytes_delta)`：优先填满 `memory_current` 至 `memory_max_bytes`，超出部分再填 `swap_current` 至 `memory_swap_max_bytes`；若总需求超过 `memory_max_bytes + memory_swap_max_bytes`，必须置 `oom_kills += 1`、`killed = True`，并返回 `{"ok": False, "exit_code": 137, "signal": "SIGKILL", "reason": "cgroup_oom", ...}`（已 `killed` 后继续调用亦需拒绝）。
   - `fork_process()`：若 `pids_current + 1 > pids_max`，必须置 `pids_rejected += 1`，返回精确 Linux 错误码 **`{"ok": False, "errno": 11, "error": "EAGAIN", "reason": "pids_limit_exceeded", ...}`**。
   - `consume_cpu(cpu_us)`：当 `cpu_us > cpu_max_us` 且 `cpu_period_us > cpu_max_us` 时，节流次数精确为 `throttles = (cpu_us - 1) // cpu_max_us`，每次被迫等待 `cpu_period_us - cpu_max_us` 微秒并累加至 `nr_throttled` 与 `throttled_us`；挂钟总耗时 `wall_us = cpu_us + throttles * (cpu_period_us - cpu_max_us)` 折算毫秒累加入 `elapsed_wall_ms`，一旦 `elapsed_wall_ms > wall_timeout_ms` 返回精确超时退出码 **`124`**。
2. **`PidNamespace`**（`spawn`, `to_container_pid`, `to_host_pid`, `visible_pids`, `send_signal`）：
   - `spawn(host_pid, name="proc") -> int`：校验 `host_pid` 正整数且不重复，从 **`1`** 开始顺序分配容器内 PID 并维护双向映射；`to_container_pid` / `to_host_pid` 越界返回 `None`；`visible_pids()` 返回排序后的存活容器 PID 列表。
   - `send_signal(ns_pid, sig, *, has_custom_handler=False) -> dict`：精确映射 `SIGKILL -> 137`、`SIGTERM -> 143`、`SIGINT -> 130`；**关键边界**：若 `ns_pid == 1` 且 `sig in ("SIGTERM", "SIGINT")` 且 `has_custom_handler=False`，必须模拟 Linux 内核 PID 1 免疫，返回 `{"delivered": False, "terminated": False, "exit_code": None, "reason": "pid1_ignores_default_signal"}`（而 `SIGKILL` 从宿主机视角仍可强杀并移除该 PID！）。
3. **`validate_mount_path(jail_root, requested_path, *, writable_mounts=("/workspace",), read_only_root=True, write=False) -> dict`**：
   - 必须先用 `posixpath.normpath()` 折叠所有 `.` 与 `..`；任何越出 `jail_root` 的路径穿越必须拒并返回 `EACCES`；
   - 当 `read_only_root=True` 且 `write=True` 时，检查规范化路径是否落在 `writable_mounts` 中，**注意必须判断 `path == mount or path.startswith(mount + "/")`**（防止 `/workspace2/evil` 绕过 `/workspace` 前缀检查！），非法写入必须返回 **`EROFS`（`errno 30`）**。

### 6.2 真实 Linux / Docker 现场对抗 Lab

#### Lab 1：不用 Docker，用 `unshare` 徒手体验内核命名空间隔离
- **目标文件**：`./labs/unshare_notes.md`（记录命令输出与对比表格）
- **操作步骤（Linux / WSL2）**：
  1. 在终端 A（宿主机视图）运行 `readlink /proc/$$/ns/*` 与 `ip addr`，记录宿主机 PID/NET/UTS 命名空间的 inode 编号。
  2. 执行 `sudo unshare --pid --fork --mount-proc --uts --net /bin/sh` 进入全新隔离环境（若普通用户支持 userns，也可尝试 `unshare -Urpf --mount-proc --uts --net /bin/sh`）。
  3. 在隔离 shell 内依次运行 `ps aux`、`hostname sandbox-01 && hostname`、`ip addr` 与 `readlink /proc/$$/ns/*`，对比宿主机终端 B 看到的该 shell 进程真实 PID（宿主机上可能为 `PID 14520`，隔离内却是 `PID 1`！）。
- **预期观察**：隔离环境中 `ps aux` 只能看见 `/bin/sh`（PID 1）和 `ps` 本身；`ip addr` 仅剩未启用的 `lo` 回环网卡；修改 hostname 完全不影响宿主机；`/proc/$$/ns/{pid,net,uts}` 的 inode 号与宿主机完全不同。
- **常见踩坑**：如果漏掉 `--mount-proc`，容器里运行 `ps aux` 仍会读取宿主机 `/proc` 导致“看到宿主机全部进程”的假象；如果漏掉 `--fork`，当前进程无法进入新的 PID namespace。

#### Lab 2：加固 Docker 沙箱 6 项红队对抗演练与退出码取证
- **目标文件**：`./labs/docker_sandbox_runner.py` 与 `./labs/sandbox_audit.md`
- **操作步骤**：
  1. 拉取基础镜像 `docker pull python:3.11-slim`，运行第 3 节升级版 `docker_sandbox_runner.py`，记录全部 6 组用例（`ok`、`oom`、`forkbomb`、`ro-fs`、`net-exfil`、`disk-fill`）的精确退出码、`OOMKilled` 状态、stderr 报错与端到端冷启动耗时。
  2. 故意注释掉 `--memory-swap=128m` 再跑一次 `oom` 用例，观察容器是否还立刻返回 `137`，用实测印证“Docker 默认赠送 2× Swap”的坑！
  3. 故意去掉 `--init` 运行 `python -c "import time; time.sleep(30)"` 并执行 `time docker stop <cid>`，实测验证无 `--init` 时是否精准卡满 `10.0s`！
- **预期观察**：全套加固下 `oom` 退出码 **`137`** 且 `OOMKilled=True`；`forkbomb` 毫秒内抛 `Errno 11` 且宿主机零卡顿；`ro-fs` 报 `Errno 30 Read-only file system`；`net-exfil` 报 `Network is unreachable`；`disk-fill` 报 `Errno 28 No space left on device`。

### 6.3 生产级进阶改造挑战（Stretch Challenges）

1. **Stretch 1：给 `CgroupEnforcer` 增加 `memory.high` 软节流与 `memory.oom.group=1` 原子组杀**：
   - 扩展 `CgroupV2Quota` 新增 `memory_high_bytes` 与 `oom_group: bool = True`。当用量超过 `memory_high_bytes` 但未到 `memory_max_bytes` 时不杀进程，而是模拟内核同步回收惩罚（按超额比例向 `elapsed_wall_ms` 注入延迟并记录 `memory_events["high"] += 1`）；一旦触及 `memory_max_bytes` 且 `oom_group=True`，一次性标记整个进程组内所有 PID 终止。
2. **Stretch 2：实现 `SeccompPolicyEngine` 系统调用过滤引擎**：
   - 参照 `moby/moby` 的 `profiles/seccomp/default.json`，用 Python 实现一个默认拒绝（`SCMP_ACT_ERRNO` 返回 `EPERM`）的 Seccomp 策略评估器，支持规则白名单与 **参数位掩码校验**（例如允许普通 `clone(flags=SIGCHLD)`，但拦截包含 `CLONE_NEWUSER` 或 `CLONE_NEWNS` 的 `clone()`，并显式拦截 `io_uring_setup`、`ptrace`、`mount`、`bpf`）。
3. **Stretch 3：无 Docker 徒手构造 60 行 cgroups v2 + `unshare` 迷你容器启动器（Linux/WSL2）**：
   - 不依赖 Docker Daemon，直接用 Python 在 `/sys/fs/cgroup/mini-sbx-01/` 下创建叶子目录、写入 `memory.max=67108864`、`memory.swap.max=0`、`pids.max=16`、`cgroup.procs=<child_pid>`，结合 `unshare --pid --fork --mount-proc --uts --net` 启动受控 Python 脚本，亲手触发一次 `137` OOM 并从 `memory.events` 读出 `oom_kill 1`！

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **为什么说容器不是完整虚拟机？从 Linux 内核视角看，一个正在运行的容器进程在宿主机上本质是什么？**

<details>
<summary>参考思路与关键要点</summary>

- 虚拟机通过 Hypervisor（如 KVM）虚拟化硬件并运行一个**完全独立的 Guest OS 内核**；而容器**没有独立内核**，Linux 内核里也不存在 `struct container`，它只是宿主机上的一个（或一组）普通 `task_struct` 进程。
- 容器的隔离性是由内核原生原语精密拼装出来的：**Namespaces**（`nsproxy`）重塑其可见资源视图，**cgroups v2** 限制其物理资源配额，**OverlayFS + `pivot_root`** 切换并卸载旧根文件系统树，**Capabilities + Seccomp-BPF + AppArmor/SELinux** 裁剪其特权与系统调用面。正因为共享宿主机内核，容器冷启动仅百毫秒、内存与 IO 开销接近原生，但宿主机内核 0-day 漏洞存在逃逸风险。

</details>

2. **`namespaces` 和 `cgroups` 分别解决哪一类隔离问题？如果只开 `namespaces` 而不配 `cgroups`，不可信代码会怎样轻松打垮宿主机？**

<details>
<summary>参考思路与关键要点</summary>

- **Namespaces 管“看得见什么”（隔离可见性视图）**：隔离进程号树、网络协议栈、挂载树、IPC、主机名、UID/GID 映射与 cgroup 视图。
- **cgroups v2 管“能用多少”（物理资源计量与硬封顶）**：强制约束 CPU 时间片配额（`cpu.max`）、内存与 Swap 上限（`memory.max`/`memory.swap.max`）、最大进程/线程数（`pids.max`）和块设备 IO。
- 若只有 namespaces 没有 cgroups，容器内的进程虽然看不到宿主机其他进程，但依然直接向同一个宿主机内核申请物理内存、CPU 调度和全局 PID 槽位——一个死循环会吃满全部 CPU 核，一个内存分配会触发宿主机全局 OOM 杀死其他关键服务，一个 Fork Bomb 会耗尽整机 `kernel.pid_max` 导致宿主机彻底假死。

</details>

3. **`--read-only` 根文件系统配合 `--tmpfs /workspace:rw,nosuid,nodev,size=32m` 对 Agent 代码执行沙箱有哪些安全与运维收益？同时需要注意什么隐藏的内存会计陷阱？**

<details>
<summary>参考思路与关键要点</summary>

- **防篡改与持久化后门**：恶意代码无法修改 `/etc`、`/usr` 下的系统配置或植入木马二进制（在复用容器池中也不污染镜像），非法写入直接报 `EROFS (errno 30)`。
- **防磁盘写爆攻击（Disk Exhaustion）**：避免 OverlayFS `upperdir` 无上限写满宿主机 `/var/lib/docker` 分区，且彻底规避大文件 Copy-Up 写放大；超限写满 `32 MB` 内存盘立即报 `ENOSPC (errno 28)`。
- **零残留秒级清理与执行加固**：`tmpfs` 纯内存驻留，容器销毁自动清零；`nosuid,nodev`（及可选 `noexec`）阻止利用提权二进制和设备节点攻击。
- **隐藏会计陷阱**：`tmpfs` 占用的物理页属于 **`shmem`**，**全额计入该容器 cgroups v2 的 `memory.current`** 且不可丢弃回收！如果 `tmpfs size` 设得接近或大于 `memory.max`，代码写临时文件就会提前触发 **`137` OOM 强杀** 而非优雅的 `ENOSPC`。因此必须保持 `tmpfs size` 远小于 `memory.max`。

</details>

4. **为什么在 Docker 中限制内存时，只写 `--memory=256m` 往往达不到预期防 OOM 效果，必须同时写 `--memory-swap=256m`？**

<details>
<summary>参考思路与关键要点</summary>

- 在 Docker CLI 语义中，`--memory-swap` 表示 **“物理内存 + Swap 的总和”**。如果只指定 `--memory=256m` 而不显式设置 `--memory-swap`，Docker 默认会把总上限设为物理内存的 **2 倍**（即额外赠送 `256m` Swap）。
- 当不可信代码疯狂分配内存时，超过 256 MB 的匿名页会被频繁换出到磁盘 Swap 分区，不仅不会立刻触发 `137` OOM 终止，还会引发剧烈的磁盘换页颠簸（Thrashing）拖慢宿主机上所有其他任务。把 `--memory-swap` 设为与 `--memory` 相等，`runc` 计算 `swap_v2 = MemorySwap - Memory = 0` 并写入 cgroups v2 的 `memory.swap.max = 0`，触顶即刻干净强杀。

</details>

5. **为什么把 `python worker.py` 直接作为容器 PID 1 启动时，执行 `docker stop` 常常会卡满整整 10 秒才被强杀，且长期运行可能报 `Resource temporarily unavailable`？应该如何解决？**

<details>
<summary>参考思路与关键要点</summary>

- **信号豁免（`SIGNAL_UNKILLABLE`）**：Linux 内核保护每个 PID Namespace 中的 **PID 1** 进程——除非它显式注册了 `SIGTERM`/`SIGINT` 信号处理器，否则内核直接丢弃这些默认致命信号。于是 `docker stop` 发出的 `SIGTERM` 石沉大海，必须白白等满 10 秒宽限期后由宿主机升级 `SIGKILL` 强杀。
- **孤儿收养与僵尸塞爆 `pids.max`**：容器内孤儿进程统一被 PID 1 收养；若业务脚本从未 `waitpid()` 回收死去的孙进程，大量 `Z` 状态僵尸进程虽不占内存，却实打实占据 `pids.current` 槽位，最终顶满 `pids.max` 导致一切 `fork()` 报 `-EAGAIN`（`Resource temporarily unavailable`）。
- **标准解法**：启动容器必加 **`--init`**（注入轻量级 `tini` 作 PID 1，毫秒级转发 `SIGTERM` 给子进程组并自动收割僵尸），或在 Dockerfile 中用 `tini`/`dumb-init` 包装入口点。

</details>

6. **【定量计算 + 源码诊断】（1）某容器配置 `--cpus=0.5`（`cpu.max = 50000 100000`），容器内 4 个线程并发执行一个总 CPU 计算量为 `180 ms` 的任务（每线程 `45 ms`），请精确手算其 CFS 节流次数、累计被冻结耗时与真实挂钟耗时！（2）为什么 `opencontainers/runc` 是用 Go 语言写的，却必须在 `libcontainer/nsenter/nsexec.c` 里嵌入一段带 `__attribute__((constructor))` 的 C 代码？如果删掉这段 C 代码直接在 Go `main()` 里调 `setns(CLONE_NEWUSER)` 会发生什么？**

<details>
<summary>参考思路与关键要点</summary>

1. **CFS 节流精确手算**：
   - 每 `100 ms` 周期允许消耗 `50 ms` 总 CPU 时间；4 线程并发执行时，仅需 $50 / 4 = \mathbf{12.5\text{ ms}}$ 挂钟时间就烧光单周期配额，随后被迫冻结 $100 - 12.5 = \mathbf{87.5\text{ ms}}$。
   - 前 3 个周期共消耗 $3 \times 50 = 150\text{ ms}$ CPU（产生 **`3` 次节流**，累计冻结 $3 \times 87.5 = \mathbf{262.5\text{ ms}}$，经过 `300 ms` 挂钟时间）。
   - 第 4 个周期还剩 $180 - 150 = 30\text{ ms}$ CPU 计算量，4 线程并发耗时 $30 / 4 = \mathbf{7.5\text{ ms}}$ 完成（不再节流）。
   - **最终答案**：`nr_throttled = 3`，`throttled_usec = 262,500 µs`（`262.5 ms`），真实端到端挂钟耗时 = $300 + 7.5 = \mathbf{307.5\text{ ms}}$（比无节流 4 核 `45 ms` 慢了 **`6.83×`**！）。
2. **`runc` `nsexec.c` 源码根因**：
   - Linux 内核硬性禁止**多线程进程**调用 `setns(..., CLONE_NEWUSER)` 或 `unshare(CLONE_NEWUSER)`，否则系统调用直接失败返回 **`-EINVAL`**（因为内核无法原子同步已经运行在多个核上的其他线程的凭据与命名空间视图）。
   - Go 语言的二进制文件一启动，Go Runtime 在进入 `main()` **之前**就已经拉起了多条 OS 线程（调度器 M、GC 后台线程、`sysmon`）。因此 `runc` 必须借助 GCC 的 `__attribute__((constructor))` 机制，让 C 函数 `init()` 在动态链接器加载完毕、**Go Runtime 启动前的绝对单线程窗口**里率先完成 `clone`/`setns`/`unshare` 切换全部命名空间，再把干净的隔离现场移交给 Go 代码继续完成 `pivot_root`、cgroups、丢弃 Capabilities 与装载 Seccomp。

</details>

7. **【Staff-Level 系统设计 · 三连追问】请你为一家日均执行 200 万次不可信 LLM 生成代码的云端 Coding Agent 平台，设计底层沙箱隔离与资源控制底座。**
   - **追问 1（核心选型与内核纵深防线）**：公有云多租户场景下，加固 `runc`、gVisor `runsc` 与 Firecracker MicroVM 你怎么选？如果业务预算有限只能在普通云 VM（无 `/dev/kvm`）上落地，如何将风险压到最低？
   - **追问 2（受控联网的“既要又要”难题）**：Coding Agent 跑任务时经常需要执行 `pip install`、访问 GitHub API 或抓取公网文档，无法一刀切 `--network=none`。如何在放行合法外网访问的同时，**100% 阻断内网横向渗透、DNS Rebinding 攻击与云元数据 `169.254.169.254` 凭据窃取**？
   - **追问 3（GPU 多租户的代码执行新需求）**：产品新需求要求支持用户在沙箱里跑 PyTorch/CUDA 代码且为了降本需要把单张 H100 分给多个租户共享。为什么 Firecracker 在此遇阻？你会给出哪套现实可落地的分层架构？

<details>
<summary>参考思路与关键要点（Staff 级完整答法）</summary>

- **Turn 1（分层选型 + 无 KVM 兜底防线）**：
  1. **公有云多租户首选**：租用带 `/dev/kvm` 的裸金属节点，采用 **Firecracker MicroVM + 内存快照暖池**（配合 E2B/OpenSandbox 模式）：每个租户拥有独立 Guest Linux 内核 + KVM 硬件边界 + Rust 极简 6 类 VirtIO 设备面 + `Jailer`（把 VMM 本身再用 namespaces/cgroups/seccomp 关起来），既彻底免疫宿主机内核 0-day 逃逸，又利用 `mmap`/`userfaultfd` 快照恢复把拿箱延迟压到 **`~10–30 ms`**，且 Coding Agent 高频小文件编译（`npm`/`cargo`/`pytest`）性能远超 gVisor。
  2. **无 `/dev/kvm` 的普通云 VM 落地策略**：首选 **gVisor (`runsc` + `systrap`)** 拦截绝大部分危险 Syscall，规避共享宿主机内核 0-day；对于重度编译型任务若 gVisor 文件 IO 不可接受，则退回**极端加固的 Rootless `runc` 节点池**（UserNS 映射 + `--cap-drop=ALL` + `no-new-privileges` + 定制严格 Seccomp 明确禁用 `io_uring`/`bpf`/`userfaultfd`/`unshare` + SELinux MCS 隔离 + `--read-only` + 有界 `tmpfs` + `memory.swap.max=0` + `memory.oom.group=1` + `pids.max`），且将不可信沙箱池部署在**完全独立隔离的无敏感 IAM 权限的专有 VPC 子网**中（缩小逃逸后的爆炸半径）。

- **Turn 2（零信任受控出口网络架构）**：
  1. **物理断直连**：容器依然**不分配公网路由也不直连默认网桥**（无法直接发起任意 IP/ICMP/RAW 包），仅接入一条纯内部私有 `veth` 或 `vsock` 通道指向宿主机外的专用 **Egress Proxy**（如定制 Envoy / Squid / 自研 Go 代理），容器内注入 `HTTP_PROXY`/`HTTPS_PROXY` 且宿主机 `nftables` 显式 `DROP` 除代理端口外的一切出向流量（含阻断 DNS 53 端口直连，防止 DNS 隧道外传数据！）。
  2. **代理层防 SSRF 与防 DNS Rebinding**：所有域名解析统一在 **Egress Proxy 侧**完成，且代理拿到解析出的目标 IP 后、发起真实 `connect()` **之前**，强制校验该 IP 不得命中任何私有/链路本地/回环/元数据段（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`169.254.0.0/16`、`127.0.0.0/8`、`100.64.0.0/10`、`fe80::/10`、`fc00::/7`），并用校验通过的**同一 IP 直连**（彻底粉碎两次解析返回不同 IP 的 DNS Rebinding 攻击！），同时按域名白名单（如 `pypi.org`、`files.pythonhosted.org`、`github.com`）审计与限速。
  3. **云基础设施双保险**：云主机全线强制关闭 IMDSv1，仅允许 **IMDSv2 且 `HttpPutResponseHopLimit = 1`**，从 IP 协议跳数物理阻断容器触达云元数据；并且沙箱宿主机本身绝不挂载高权限 IAM 角色。

- **Turn 3（GPU 多租户隔离破局方案）**：
  1. **为何 Firecracker 遇阻**：Firecracker 为追求极小代码面与安全边界，设计上**不支持 PCIe 设备直通（VFIO）**；而即使改用支持 VFIO 的 **Kata Containers + Cloud Hypervisor**，传统 VFIO 也只能把整张 H100 独占透传给单个 MicroVM，无法低成本做单卡多租户细粒度切分。
  2. **现实可落地的两级 GPU 隔离架构**：
     - **硬件切分强隔离（推荐用于生产多租户）**：在 H100/A100 上开启 **NVIDIA MIG（Multi-Instance GPU）**，从硬件层面把单张 H100 切分为最多 **7 个完全隔离的独立计算+显存切片**（独立 SM、独立 L2 Cache、独立 HBM 内存控制器，彼此物理故障与带宽零干扰！），每个 MIG 实例通过 **VFIO/vGPU 直通给独立 Kata MicroVM**，或映射进 **加固容器（严格限制仅挂载该 MIG 设备节点 `/dev/nvidia-caps/...` + cgroups v2 + Seccomp + 独立无敏网络）**；对超高敏租户可进一步启用 **NVIDIA Hopper Confidential Computing（机密计算，GPU 显存与 PCIe 链路全硬件加密）**。
     - **明确避坑**：**严禁**把 **NVIDIA MPS** 或软分时共享（Time-Slicing）用于**不可信多租户**场景——MPS 多进程共享同一 GPU 虚拟地址上下文与故障域，一个恶意 CUDA Kernel 越界或死循环（触发 GPU Reset / Xid 31/43）会立刻连坐杀死同卡上所有无辜租户！

</details>
