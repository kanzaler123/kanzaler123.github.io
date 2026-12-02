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

> **章节定位**：现代 Coding Agent / Deep Research Agent 必须现场执行 LLM 生成的任意 Python/Shell 代码——本质上是在你的机器上运行**完全不可信的敌对代码**。看穿“容器不是魔法虚拟机，而是 Linux 内核 `namespaces + cgroups v2 + capabilities + seccomp + OverlayFS` 的精密组合”，才能真正守住沙箱安全边界。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

让 AI 直接在你电脑上执行自己写的代码，就像请一位陌生厨师进家做饭——你不希望他偷看卧室保险箱，也不希望他开着 100 个电磁炉把整栋楼电闸烧断。**Linux 容器根本不是一台新电脑，而是给同一个房子装上“两道门”**：

- **Namespaces（毛玻璃隔间 = 管“看得见什么”）**：把厨师关进独立小厨房，里面只有一张菜单和一只锅；他往外看以为自己是房间里唯一的 1 号人物（`PID 1`），压根看不到你家卧室（宿主机文件/进程）和网线（`--network=none`）。
- **cgroups v2（独立水电总闸 = 管“能用多少”）**：给他接上独立限流电表——内存一超过 `128 MB` 立刻局部跳闸（退出码 `137`），最多只允许雇 `32` 个帮手（防 Fork Bomb 塞爆），整栋房子丝毫不受波及。
- **只读根 + 临时工作台（`--read-only` + `tmpfs`）**：厨房墙面全贴防涂鸦玻璃，只给他留一张 64 MB 一次性餐垫，做完饭一卷就扔。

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

## 1. 为什么必须解决它？（第一性原理与真实痛点）

把 LLM 生成的代码直接用 `subprocess.run(["python", "-c", code])` 在宿主机跑，等于把整台机器的钥匙交给了随机概率分布。没有内核级隔离与限额，只需几行代码就能制造四类毁灭性事故：

1. **Fork Bomb（进程炸弹）**：`:(){ :|:& };:` 或 Python 循环 `os.fork()` 在几十毫秒内派生数万个进程，瞬间打满内核 `kernel.pid_max`，连宿主机 SSH 登录都无法新建进程（`pids.max` 可 1 ms 根治）。
2. **内存炸弹连坐宿主机**：`bytearray(64 * 1024**3)` 触发宿主机全局 OOM Killer，把同一台机器上跑着的 vLLM 推理引擎甚至数据库一起强杀（`memory.max` 将 OOM 死锁在容器 cgroup 内）。
3. **横向渗透与凭据窃取**：恶意或被提示词注入的代码直接 `cat ~/.ssh/id_rsa`、读取环境变量里的 API Key、访问云元数据接口 `169.254.169.254` 或扫描内网 GPU 集群（`mnt` + `net` namespace 配合 `--network=none` 彻底断绝）。
4. **共享内核逃逸风险**：所有普通容器都**共享同一个宿主机 Linux 内核**（暴露 350+ 个系统调用接口）。如果随意给容器加 `--privileged`、`CAP_SYS_ADMIN` 或挂载 `/var/run/docker.sock`，攻击者三行命令即可拿走宿主机 Root。

不同沙箱形态在启动延迟与安全边界之间存在清晰的工程谱系：普通宿主机进程启动 `~1 ms`（零隔离）；Linux 容器 `runc` 冷启动 `~50–300 ms`（内核命名空间隔离）；用户态拦截内核 gVisor `runsc` 约 `~100–400 ms`（拦截系统调用但 IO 损耗高）；硬件虚拟化微虚机 Firecracker 仅需 `~125 ms`（独立 Guest 内核，强硬件隔离）。

```mermaid
flowchart TD
    subgraph Host["Host Linux Kernel (Shared Syscall Table + Hardware)"]
        SECCOMP["seccomp-bpf Filter (Blocks ~44 Dangerous Syscalls)"]
        CG["cgroups v2 Hierarchy (cpu.max / memory.max / pids.max)"]
        OVL["OverlayFS (Read-Only lowerdir + Ephemeral tmpfs)"]
    end

    subgraph Box["Hardened Agent Container Process"]
        NS["Namespaces View (PID=1 / NET=lo / MNT / IPC / UTS / USER)"]
        CAPS["Dropped Privs (--cap-drop=ALL, no-new-privileges)"]
        CODE["Untrusted LLM Code (Python / Bash)"]
    end

    CODE -->|"Every Syscall"| CAPS
    CAPS -->|"Filtered by BPF"| SECCOMP
    CODE -->|"Scoped Visibility"| NS
    NS -->|"Accounting & Hard Quota"| CG
    CODE -->|"Read-Only Root + 64MB Scratch"| OVL
```

## 2. 核心原理深挖

### 2.1 Namespaces：重构进程的“世界视图”（看得见什么）

在宿主机上运行 `ps aux`，你会发现容器里的进程其实就是宿主机上的普通进程。容器“感觉自己在独立机器里”的错觉，完全由内核的 **Namespaces** 通过 `clone(2)`、`unshare(2)`、`setns(2)` 三个系统调用制造。每个进程在 `/proc/<pid>/ns/` 下都有指向所属命名空间 inode 的符号链接：

| Namespace | 标志位 | 隔离对象 | Agent 沙箱中的核心意义 |
| :--- | :--- | :--- | :--- |
| **`pid`** | `CLONE_NEWPID` | 进程号树（容器内从 PID 1 起算） | 沙箱代码看不到、也无法 `kill` 宿主机及其他租户进程 |
| **`net`** | `CLONE_NEWNET` | 网卡、IP、路由表、端口、iptables | 配合 `--network=none` 仅保留 `lo`，彻底封死外传与内网 SSRF |
| **`mnt`** | `CLONE_NEWNS` | 文件系统挂载点树（配合 `pivot_root`） | 沙箱只能看到镜像根目录，完全接触不到宿主机 `/home`、`/etc` |
| **`ipc`** | `CLONE_NEWIPC` | System V IPC 与 POSIX 消息队列 | 防止通过共享内存段跨容器窃取数据（注意多卡 PyTorch 需调大 `/dev/shm`） |
| **`uts`** | `CLONE_NEWUTS` | 主机名（Hostname）与域名 | 隔离主机标识，避免泄露宿主机拓扑信息 |
| **`user`** | `CLONE_NEWUSER` | UID/GID 映射表 | 容器内 UID `0` 映射为宿主机无特权普通用户（如 `100000`），Rootless 基石 |
| **`cgroup`** | `CLONE_NEWCGROUP` | `/sys/fs/cgroup` 视图 | 让容器内工具看到的是自己的限额而非宿主机整机配额 |

> **极易忽略的 PID 1 陷阱**：Linux 内核对 PID 1 进程有特殊豁免——**忽略所有未显式注册处理函数的 `SIGTERM`/`SIGINT`**，且 PID 1 必须承担回收孤儿僵尸进程的职责。如果直接把 `python script.py` 当作容器 PID 1，执行 `docker stop` 会傻等 10 秒超时才被 `SIGKILL` 强杀！生产容器务必加 `--init`（注入轻量级 `tini` 作为 PID 1 转发信号与回收僵尸）。

### 2.2 cgroups v2：统一层级与资源硬限额（能用多少）

Namespaces 只管“看不看得见”，完全不管“能抢多少资源”。如果只开 Namespaces 不配 cgroups，容器里一个死循环仍能吃光宿主机 100% CPU 和内存。现代 Linux 发行版均已全面采用 **cgroups v2**（挂载在 `/sys/fs/cgroup` 的单一统一层级树），沙箱最关键的四个控制文件如下：

1. **CPU 硬限额（`cpu.max`）**：格式为 `$MAX $PERIOD`（单位微秒），内核通过 CFS 带宽控制器按周期截断 CPU 时间配额：

   $$
   \text{CPU Quota (cores)} = \frac{\text{max\_us}}{\text{period\_us}}
   $$

   例如写入 `50000 100000` 表示每 `100 ms` 周期最多用 `50 ms` CPU（即精确限制 `0.5` 核）；超额后在 `cpu.stat` 的 `nr_throttled` 计数器中记录节流次数。
2. **内存硬限额（`memory.max` 与 `memory.swap.max`）**：当该 cgroup 内的匿名页 + 不可回收页 + 缓存触及 `memory.max` 且回收失败时，内核**仅在该 cgroup 内部**触发 OOM Killer 强杀违规进程（退出码 `137`，`memory.events` 中 `oom_kill` 加 1），**宿主机毫发无伤**。务必同时设 `memory.swap.max=0`（Docker 中让 `--memory-swap` 等于 `--memory`），否则恶意代码会疯狂写 Swap 把磁盘 IO 打死。
3. **进程/线程数硬限额（`pids.max`）**：限制整个 cgroup 子树允许存在的最大 `task_struct` 总数（含进程与线程）。触顶后任何 `fork()`/`clone()` 立刻在内核返回 `-EAGAIN`，零延迟粉碎 Fork Bomb。
4. **压力阻塞指标（PSI：`cpu.pressure` / `memory.pressure`）**：cgroups v2 独有，精确量化过去 10s/60s/300s 内任务因缺资源被迫等待的时间百分比，是调度器判断节点过载的黄金指标。

### 2.3 纵深防御：Capabilities、Seccomp-BPF 与 OverlayFS / `tmpfs`

即便加了 Namespaces + cgroups，仍需三层加固把攻击面压到极限：

- **Linux Capabilities 归零**：内核把传统超级用户 `root` 的特权拆分为约 41 项细粒度能力（如 `CAP_NET_RAW` 发原始包、`CAP_SYS_PTRACE` 附加调试、`CAP_SYS_ADMIN` 挂载文件系统）。执行普通 Python 数据分析代码需要几项特权？<strong>零项！</strong>因此黄金法则是 `--cap-drop=ALL --security-opt=no-new-privileges:true`（后者防止利用镜像里带 `setuid` 位的二进制提权）。
- **Seccomp-BPF 系统调用过滤**：通过内核 eBPF 过滤器拦截进程的每一次 `syscall`。Docker 默认 seccomp 策略会直接拒绝约 44 个高危系统调用（如 `mount`、`ptrace`、`kexec_load`、`bpf`、`keyctl`），返回 `EPERM`，显著压缩内核提权漏洞利用面。
- **OverlayFS 联合文件系统 + 只读根 + `tmpfs`**：容器镜像由多层只读 `lowerdir` 叠加而成；启动容器时挂载一层专属可写 `upperdir`，修改只读层文件时触发 **Copy-on-Write（Copy-up）**。在 Agent 代码沙箱中，最佳实践是直接开启 **`--read-only`** 锁死整个根文件系统（既防篡改系统文件，又防写爆宿主机磁盘），仅挂载一块有大小上限的内存盘 **`--tmpfs /workspace:rw,nosuid,nodev,size=64m`** 作为代码临时工作区——容器一销毁，内存盘痕迹瞬间归零，清理成本为 `0 ms`。

### 2.4 隔离边界谱系：面向 Stage 2 沙箱架构选型

| 隔离方案 | 代表实现 | 内核边界 | 冷启动延迟 | 额外内存开销 | GPU 透传支持 | 适用场景 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **加固 Linux 容器** | `runc` / Docker | 共享宿主机内核（靠 seccomp/userns 收敛） | ~50–300 ms | ~2–5 MB | 原生支持（NVIDIA Container Toolkit） | 单机/受控企业内网 Agent 沙箱、GPU 推理容器 |
| **用户态内核沙箱** | **gVisor (`runsc`)** | Go 实现的用户态内核拦截 90%+ syscall | ~100–400 ms | ~15–30 MB | 实验性支持（高 IO/CUDA 开销） | 多租户纯 CPU 不可信代码执行（防内核漏洞） |
| **微虚机（MicroVM）** | **Firecracker / Kata** | **KVM 硬件虚拟化 + 独立 Guest 内核** | ~125–300 ms | ~5–20 MB | 需 VFIO 整卡直通（难切分） | 公有云多租户强隔离 Agent Sandbox（如 E2B / Modal） |

## 3. 工程实战与最小可运行代码

下面这份 Python 沙箱执行器（`docker_sandbox_runner.py`）封装了生产级加固 Docker 参数，并自带 4 组自动化对抗测试：正常代码执行、内存炸弹（验证退出码 `137` + `OOMKilled`）、Fork/线程炸弹（验证 `pids.max` 拦截）以及只读根文件系统篡改拦截。要求本机已安装 Docker（支持 Windows Docker Desktop / WSL2 / Linux）。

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


def run_in_hardened_sandbox(name: str, python_code: str, timeout_s: int = 8) -> SandboxResult:
    """在最小权限加固容器中运行不可信 Python 代码并回收审计信息。"""
    cname = f"agent-sbx-{name}-{int(time.time() * 1000) % 100000}"
    cmd = [
        "docker", "run",
        "--name", cname,
        "--init",                                      # 注入 tini 作为 PID 1 回收僵尸与响应信号
        "--network=none",                              # 彻底隔离网络（防外传 / SSRF）
        "--cpus=1.0",                                  # cgroup cpu.max = 100000 100000
        "--memory=128m", "--memory-swap=128m",         # cgroup memory.max = 128MB, 禁用 Swap!
        "--pids-limit=32",                             # cgroup pids.max = 32（粉碎 Fork Bomb）
        "--read-only",                                 # 根文件系统只读
        "--tmpfs", "/workspace:rw,nosuid,nodev,size=32m",
        "--cap-drop=ALL",                              # 移除全部 Linux Capabilities
        "--security-opt=no-new-privileges:true",       # 禁止 setuid 提权
        "--user", "65534:65534",                       # nobody 非 root 运行
        "-w", "/workspace",
        "python:3.11-slim",
        "python", "-c", python_code,
    ]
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
    ]
    for name, code in cases:
        res = run_in_hardened_sandbox(name, code)
        print(f"[{res.name:<8}] rc={res.exit_code:<3} oom={str(res.oom_killed):<5} "
              f"time={res.elapsed_ms:6.0f}ms | out={res.stdout[:50]!r} | err={res.stderr.splitlines()[-1:]}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Linux 内核原语手册**（`namespaces`/`cgroups v2`/`capabilities`/`seccomp`/OverlayFS）、**OCI 运行时规范**（`runc`）以及云原生与 Agent 沙箱三代标杆——**`Docker/runc`**、**`google/gvisor`**、**`firecracker-microvm/firecracker` + `e2b-dev/e2b` + `opensandbox-group/OpenSandbox`**——放在同一张“攻击面缩减（Attack Surface Reduction）”坐标系下审视，你会彻底看清沙箱演进的唯一主线：**不信任代码发出的每一次系统调用（Syscall），到底穿透了几道边界才碰到宿主机物理硬件？**

1. **五件套原语的严格分工**：
   - **Namespaces（`pid/net/mnt/ipc/uts/user`）**：重塑可见性视图，但**不限制资源消耗**。
   - **cgroups v2（`memory.max`、`memory.swap.max=0`、`pids.max`、`cpu.max`）**：对进程子树实施硬件资源硬封顶，确保内存炸弹与 Fork Bomb 被局部绞杀而不连坐宿主机。
   - **Capabilities Drop + `no-new-privileges`**：把传统 `root` 的 41 项特权全部剥离，并封死 `setuid` 二进制提权路径。
   - **Seccomp-BPF**：在内核入口挂载 eBPF 字节码白名单/黑名单，直接斩断 `ptrace`/`mount`/`bpf`/`io_uring` 等高危系统调用。
   - **OverlayFS CoW + `--read-only` + `tmpfs`**：所有沙箱共享只读 `lowerdir` 镜像页，阻断对根文件系统的持久化篡改，并把临时写空间严格锁死在有容量上限的纯内存盘中。
2. **三代沙箱安全边界的深度横向对比**：

| 维度 | 第一代：加固容器（`Docker / runc`） | 第二代：用户态内核（`google/gvisor` `runsc`） | 第三代：微虚机（`Firecracker` / `E2B` / `OpenSandbox`） |
| :--- | :--- | :--- | :--- |
| **不可信代码 Syscall 路径** | 进程 $\xrightarrow{\text{seccomp过滤}}$ **宿主机 Linux 内核（~300+ Syscall）** | 进程 $\xrightarrow{\text{systrap拦截}}$ **Go 用户态 Sentry 内核** $\xrightarrow{\text{精简白名单}}$ 宿主机内核（~60 Syscall） | 进程 → **独立 Guest 内核** → KVM 硬件陷阱 → **Rust 极简 VMM（6 个 VirtIO 设备）** → Jailer seccomp → 宿主机内核 |
| **核心安全边界** | 宿主机内核软件隔离（共享 Ring 0） | 内存安全语言（Go）实现的用户态内核拦截层 | **CPU 硬件虚拟化（VT-x / AMD-V）+ 独立 Guest 内核 + Jailer 双重围栏** |
| **宿主机内核 0-day 防护** | 弱（若漏洞位于允许的 Syscall 如 `nf_tables`/`io_uring` 可直接提权逃逸） | 强（恶意 Syscall 被 Sentry 消化，几乎不透传宿主机复杂子系统） | **极强**（攻破 Guest Ring 0 后仍被 KVM + Rust VMM + Jailer 三道墙锁死） |
| **硬件依赖与云上部署** | 任意 Linux 内核（无需嵌套虚拟化） | 任意 Linux（`systrap` 平台无需 `/dev/kvm`，非常适合云上普通 VM） | 需要 `/dev/kvm`（裸金属宿主机或开启嵌套虚拟化的云实例） |
| **性能与开销短板** | 几乎零损耗（原生 CPU/IO/GPU） | 重计算接近原生，但高频小文件/网络 Syscall 开销大（`2×–10×` 慢） | 冷启动 `~125 ms`（快照恢复 `~5–30 ms`），计算/内存近原生，但 GPU 难以细粒度切分共享 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### 1. `lizrice/containers-from-scratch` & `opencontainers/runc`：OCI 容器初始化的严格时序不变量
- **关键模块路径**：
  - 教学极简版：`lizrice/containers-from-scratch` 的 `main.go`（约 100 行 Go，直观演示 `CLONE_NEWUTS | CLONE_NEWPID | CLONE_NEWNS` + `chroot` + 写 cgroup 限额）
  - 工业标杆：`opencontainers/runc` 的 `libcontainer/standard_init_linux.go`（`Init()`）、`libcontainer/rootfs_linux.go`（`pivot_root`）、`libcontainer/cgroups/fs2/`、`libcontainer/seccomp/`
- **为什么 `runc` 的初始化顺序绝对不能颠倒**：
  - 细读 `standard_init_linux.go` 会发现一条精妙的安全时序铁律：`runc` 必须先完成 Namespace 切换、加入 cgroups v2、执行 `pivot_root`（注意生产容器用 **`pivot_root`** 而非 `chroot`，因为 `chroot` 可被有特权进程逃逸且不卸载旧根挂载树）、挂载只读根与 `tmpfs`、再执行 `prctl(PR_SET_NO_NEW_PRIVS)` 与丢弃 Capabilities，**直到 `execve` 用户进程前的最后一微秒才加载 Seccomp-BPF 规则**！因为一旦提前装载 Seccomp 过滤器，`runc` 自己后续需要的 `mount`/`pivot_root`/`setuid` 系统调用都会被直接拦截失败。

#### 2. `google/gvisor`：用 Go 在用户态重写半个 Linux 内核
- **关键模块路径**：
  - `pkg/sentry/`（用户态内核主体：调度、内存管理 `mm`、虚拟文件系统 `vfs`、纯 Go TCP/IP 协议栈 `netstack`）
  - `pkg/sentry/platform/systrap/`（默认高性能系统调用拦截平台：利用 `seccomp` `SECCOMP_RET_TRAP` 与共享内存 stub 线程把 Guest Syscall 重定向到 Sentry，绕过老旧 `ptrace` 极高的上下文切换开销）
  - `pkg/gofer/`（独立的文件系统代理进程，通过 9P / LISAFS 协议把宿主机挂载目录安全转发给 Sentry，使 Sentry 进程本身甚至不需要持有宿主机的 `openat` 权限）
- **核心工程取舍**：gVisor 用“内存安全语言拦截 Syscall + 隔离 Gofer 代理”实现了无需 KVM 硬件辅助的强多租户安全边界，因此成为 Google Cloud Run / GKE Autopilot 以及大批无裸金属权限的 Agent 沙箱平台的默认强隔离层；但代价是每次文件 `stat`/`read` 都要穿越 `App → Systrap → Sentry → LISAFS → Gofer → Host Kernel`，在运行 `npm install` 或编译大型 C++ 仓库等元数据密集型 Coding Agent 任务时，延迟明显高于 `runc` 与 Firecracker。

#### 3. `firecracker-microvm/firecracker` × `e2b-dev/e2b` × `opensandbox-group/OpenSandbox`：硬件虚拟化 + 极简设备面 + 沙箱编排层
- **关键模块路径**：
  - `firecracker`：`src/vmm/src/builder.rs`（组装极简 MicroVM）、`src/vmm/src/vstate/vcpu.rs`（`KVM_RUN` 硬件虚拟化循环）、`src/vmm/src/devices/virtio/`（仅实现 `net`、`block`、`vsock`、`balloon`、`rng`、`entropy` 六类极简 VirtIO 设备）、`src/jailer/src/chroot.rs`（启动前用 `chroot` + namespaces + cgroups + seccomp 把 Firecracker 进程本身再关进一层容器笼子）
  - `e2b-dev/e2b`：`packages/orchestrator/internal/sandbox/`（基于 Firecracker 管理模板根文件系统与内存快照的秒级 Pause/Resume，Guest 内运行轻量 `envd` 守护进程通过网络/vsock 接收命令执行与文件同步请求）
  - `opensandbox-group/OpenSandbox`：将底层运行时（加固 Docker/containerd、gVisor `runsc`、MicroVM）抽象为统一 Agent 沙箱生命周期控制面（镜像预热、工作区挂载、网络出口策略、`execd` 命令执行代理与超时自动回收），让上层 Agent Harness 无需为不同云环境重写沙箱代码。
- **核心设计哲学**：传统 QEMU 支持数百种历史遗留硬件模拟（PCI/USB/声卡/BIOS），代码超百万行、冷启动数秒、漏洞面庞大；Firecracker 用 Rust 大刀阔斧砍掉一切非必要设备，直接由 VMM 把解压后的 Linux 内核加载进 Guest 内存跳入入口点（省掉 BIOS/GRUB），把代码量压到极小、内存开销压到 `~5 MiB`/VM、冷启动压到 `~125 ms`，再借 E2B/OpenSandbox 的快照与暖池机制把 Agent 拿到可用沙箱的体感延迟压到百毫秒以内。

### 4.3 工程规范、经典基准与跨阶段衔接

本节点上承操作系统进程内存机制，下接 *Firecracker*（NSDI 2020, *Lightweight Virtualization for Serverless Applications*）与 OCI Runtime Spec 确立的生产安全基线：

- **必须逐项勾选的容器沙箱最小权限基线（Hardening Checklist）**：
  1. 进程与身份：`--init`（注入 `tini` 当 PID 1 防止信号忽略与僵尸堆积）+ `--user 65534:65534`（非 root 运行）+ `--cap-drop=ALL --security-opt=no-new-privileges:true`。
  2. 资源硬封顶：`--memory=256m --memory-swap=256m`（强制 `memory.swap.max=0`，杜绝 Swap 拖垮宿主机 IO）+ `--pids-limit=64`（零延迟粉碎 Fork Bomb）+ `--cpus=1.0`。
  3. 网络与文件系统：`--network=none`（若需受控联网则通过独立出口代理审计域名与阻断内网段/`169.254.169.254` 元数据 IP）+ `--read-only` + `--tmpfs /workspace:rw,nosuid,nodev,size=64m`。
  4. **绝对红线**：永远禁止对不可信 Agent 沙箱挂载 `/var/run/docker.sock`、开启 `--privileged` 或授予 `CAP_SYS_ADMIN` / `CAP_SYS_PTRACE`。
- **跨阶段精准衔接**：
  - **承接上游内核原理**：本节的 `memory.max` 局部 OOM 退出码 `137`、`clone()` 标志位与 `mmap` Page Cache 共享直接承接自 [linux-process-mem](/notes/00-foundations/linux-process-mem/)。
  - **直通阶段 2（加固容器沙箱工程化）**：进入 [container-sandbox](/notes/02-agent-infra-advanced/container-sandbox/)，把本节的单次 `docker run` 加固命令升级为带红队对抗测试、受控代理白名单、文件双向拷贝与超时进程组回收的生产级沙箱服务。
  - **直通阶段 2（MicroVM 与暖池调度）**：进入 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/)，深入拆解 Firecracker 快照恢复、E2B/OpenSandbox 暖池预分配与并发缩容算法，用实测对比裸容器冷启动与暖池 P95 延迟。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **官方手册 / 规范** | Linux Man-Pages（`namespaces`/`cgroups`/`seccomp`）& Docker Security Docs | 六大命名空间、cgroups v2 控制文件语义、默认 seccomp 禁用列表与 Rootless 架构 | [Docker Security Docs](https://docs.docker.com/engine/security/) |
| **教学源码** | `lizrice/containers-from-scratch` | ~100 行 Go 徒手拼装 `CLONE_NEW*` + `chroot` + cgroups 最小容器 | [main.go](https://github.com/lizrice/containers-from-scratch/blob/master/main.go) |
| **标杆源码** | `opencontainers/runc` | `pivot_root`、cgroups v2 写入与“最后一步挂载 Seccomp-BPF”的初始化安全时序 | [standard_init_linux.go](https://github.com/opencontainers/runc/blob/main/libcontainer/standard_init_linux.go) |
| **标杆源码** | `google/gvisor` | 用户态 Go 内核 `Sentry`、`systrap` 拦截平台与隔离文件代理 `gofer` 的安全与 IO 权衡 | [pkg/sentry](https://github.com/google/gvisor/tree/master/pkg/sentry) |
| **标杆源码 / 论文** | `firecracker-microvm/firecracker`（NSDI 2020） | KVM 硬件虚拟化、6 个极简 VirtIO 设备面、无 BIOS 快启与 `jailer` 双层防御 | [src/vmm/src/builder.rs](https://github.com/firecracker-microvm/firecracker/blob/main/src/vmm/src/builder.rs) / [src/jailer](https://github.com/firecracker-microvm/firecracker/tree/master/src/jailer) |
| **标杆源码** | `e2b-dev/e2b` & `opensandbox-group/OpenSandbox` | 面向 Agent 的 Firecracker 快照编排、`envd`/`execd` 执行代理与多后端统一沙箱控制面 | [github.com/e2b-dev/e2b](https://github.com/e2b-dev/e2b) / [github.com/opensandbox-group/OpenSandbox](https://github.com/opensandbox-group/OpenSandbox) |

## 5. 知识掌握清单
- [ ] 能用一句话精准界定 `namespaces`（资源视图隔离）与 `cgroups v2`（资源使用硬限额）的职责边界
- [ ] 熟记 `pid`、`net`、`mnt`、`ipc`、`uts`、`user` 六大命名空间的作用及 `/proc/<pid>/ns/` 验证方法
- [ ] 理解容器内 PID 1 的信号豁免与孤儿进程回收职责，知道为何生产容器需要 `--init`（`tini`）
- [ ] 掌握 cgroups v2 的 `cpu.max` 配额公式、`memory.max` + `memory.swap.max=0` 防 OOM 及 `pids.max` 防 Fork Bomb
- [ ] 理解 Linux Capabilities（`--cap-drop=ALL`）、`no-new-privileges` 与 `seccomp-bpf` 的纵深防御协同机制
- [ ] 讲清 OverlayFS（`lowerdir`/`upperdir`/`merged`）写时复制直觉，以及 `--read-only` + `--tmpfs` 对沙箱的价值
- [ ] 能写出并解释一条完整的 Agent 不可信代码执行加固 `docker run` 参数清单
- [ ] 能清晰对比加固容器、gVisor 与 Firecracker MicroVM 的隔离强度、启动延迟与 GPU 支持权衡

## 6. 单卡 / 本地动手 Lab
> **快速上手 TDD Kata（纯 Python 跨平台可跑，无需 Docker/root）**：打开 [`./labs/exercise.py`](./labs/exercise.py) 动手实现 `CgroupEnforcer`（精确模拟 `137`/`124`/`EAGAIN` 限额与 CFS CPU 节流）、`PidNamespace`（含 PID 1 信号免疫）与 `validate_mount_path` 路径越狱防护，运行 `python scripts/run-labs.py --node container-primitives` 验证通关；运行 `--mode bugs` 可直观看见忘禁 Swap、PID 1 拒退与 `../` 越界陷阱（详见 [`./labs/README.md`](./labs/README.md)）。

### Lab 1：不用 Docker，用 `unshare` 徒手体验内核命名空间隔离
- **目标文件**：`./labs/unshare_notes.md`（记录命令输出与对比表格）
- **操作步骤（Linux / WSL2）**：
  1. 在终端 A（宿主机视图）运行 `readlink /proc/$$/ns/*` 与 `ip addr`，记录宿主机 PID/NET/UTS 命名空间的 inode 编号。
  2. 执行 `sudo unshare --pid --fork --mount-proc --uts --net /bin/sh` 进入全新隔离环境（若普通用户支持 userns，也可尝试 `unshare -Urpf --mount-proc --uts --net /bin/sh`）。
  3. 在隔离 shell 内依次运行 `ps aux`、`hostname sandbox-01 && hostname`、`ip addr` 与 `readlink /proc/$$/ns/*`，对比宿主机终端 B 看到的该 shell 进程真实 PID（宿主机上可能为 `PID 14520`，隔离内却是 `PID 1`！）。
- **预期观察**：隔离环境中 `ps aux` 只能看见 `/bin/sh`（PID 1）和 `ps` 本身；`ip addr` 仅剩未启用的 `lo` 回环网卡；修改 hostname 完全不影响宿主机；`/proc/$$/ns/{pid,net,uts}` 的 inode 号与宿主机完全不同。
- **常见踩坑**：如果漏掉 `--mount-proc`，容器里运行 `ps aux` 仍会读取宿主机 `/proc` 导致“看到宿主机全部进程”的假象；如果漏掉 `--fork`，当前进程无法进入新的 PID namespace。

### Lab 2：加固 Docker 沙箱对抗演练与退出码取证
- **目标文件**：`./labs/docker_sandbox_runner.py` 与 `./labs/sandbox_audit.md`
- **操作步骤**：
  1. 拉取基础镜像 `docker pull python:3.11-slim`，运行第 3 节的 `docker_sandbox_runner.py`，记录 4 组用例的精确退出码、`OOMKilled` 状态、stderr 报错与端到端冷启动耗时。
  2. 新增第 5 组用例 `net-exfil`：尝试用 `urllib.request.urlopen("https://example.com")` 访问外网，验证 `--network=none` 立即报错 `Temporary failure in name resolution` / `Network is unreachable`。
  3. 新增第 6 组用例 `disk-fill`：尝试往 `/workspace/big.bin` 写入 64 MB 数据（超过 `size=32m` 限额），记录精确 `OSError: [Errno 28] No space left on device`。
- **预期观察**：`oom` 退出码 `137` 且 `OOMKilled=True`；`forkbomb` 在毫秒内抛 `BlockingIOError: [Errno 11] Resource temporarily unavailable` 且宿主机零卡顿；`ro-fs` 报 `Read-only file system`。
- **常见踩坑**：若仅设 `--memory=128m` 却未设 `--memory-swap=128m`，Docker 默认额外赠送等量 Swap（共 256 MB），导致 200 MB 分配测试不会立刻触发 OOM！

## 7. 过关自检题（含折叠参考要点）

1. **为什么说容器不是完整虚拟机？从 Linux 内核视角看，一个正在运行的容器进程在宿主机上本质是什么？**

<details>
<summary>参考思路与关键要点</summary>

- 虚拟机通过 Hypervisor（如 KVM）虚拟化硬件并运行一个**完全独立的 Guest OS 内核**；而容器**没有独立内核**，它只是宿主机上的一个（或一组）普通 Linux 进程。
- 容器的隔离性是通过对这组进程附加内核原生特性拼装出来的：**Namespaces** 限制其可见资源视图，**cgroups v2** 限制其物理资源配额，**OverlayFS / `pivot_root`** 切换其根文件系统视图，**Capabilities + Seccomp-BPF** 裁剪其可调用的系统调用与特权。正因为共享宿主机内核，容器冷启动仅百毫秒、内存开销极低，但内核级漏洞存在逃逸风险。

</details>

2. **`namespaces` 和 `cgroups` 分别解决哪一类隔离问题？如果只开 `namespaces` 而不配 `cgroups`，不可信代码会怎样轻松打垮宿主机？**

<details>
<summary>参考思路与关键要点</summary>

- **Namespaces 管“看得见什么”（隔离可见性）**：隔离进程树、网络栈、文件系统、主机名和用户 ID。
- **cgroups 管“能用多少”（计量与限额）**：强制约束 CPU 时间片配额、内存+Swap 上限、最大进程/线程数和磁盘 IOPS。
- 若只有 namespaces 没有 cgroups，容器内的进程虽然看不见宿主机进程，但依然直接向同一个宿主机内核申请物理内存、CPU 调度和内核 PID 槽位——一个死循环会占满全部 CPU 核，一个内存分配会触发宿主机 OOM 杀死其他关键服务，一个 Fork Bomb 会耗尽整机 PID 表导致宿主机彻底假死。

</details>

3. **`--read-only` 根文件系统配合 `--tmpfs /workspace:rw,nosuid,nodev,size=64m` 对 Agent 代码执行沙箱有哪些安全与运维收益？**

<details>
<summary>参考思路与关键要点</summary>

- **防篡改与持久化后门**：恶意代码无法修改 `/etc`、`/usr` 下的系统配置或替换二进制文件（哪怕在容器复用池中也不会污染根镜像）。
- **防磁盘写爆攻击（Disk Exhaustion）**：将可写区域严格限制在 `64 MB` 的 `tmpfs` 内存盘中，超额直接报 `ENOSPC`，不会把宿主机 OverlayFS 磁盘写满导致整机故障。
- **零残留秒级清理与执行加固**：`tmpfs` 纯内存驻留，容器销毁时数据自动清零，无需清理磁盘垃圾文件；挂载选项 `nosuid,nodev`（甚至 `noexec`）可进一步阻止攻击者在工作区释放并运行恶意提权二进制。

</details>

4. **为什么在 Docker 中限制内存时，只写 `--memory=256m` 往往达不到预期防 OOM 效果，必须同时写 `--memory-swap=256m`？**

<details>
<summary>参考思路与关键要点</summary>

- 在 Docker CLI 语义中，`--memory-swap` 表示 **“物理内存 + Swap 的总和”**。如果只指定 `--memory=256m` 而不显式设置 `--memory-swap`，Docker 默认会把总上限设为物理内存的 **2 倍**（即允许额外使用 `256m` Swap）。
- 当不可信代码疯狂分配内存时，超过 256 MB 的部分会被频繁换出到磁盘 Swap 分区，不仅不会立刻触发 `137` OOM 终止，还会引发剧烈的磁盘换页颠簸（Thrashing）拖慢宿主机上所有其他任务。把 `--memory-swap` 设为与 `--memory` 相等，等价于在 cgroups v2 中设置 `memory.swap.max = 0`，触顶即刻干净强杀。

</details>

5. **为什么把 `python worker.py` 直接作为容器 PID 1 启动时，执行 `docker stop` 常常会卡满整整 10 秒才被强杀？应该如何解决？**

<details>
<summary>参考思路与关键要点</summary>

- Linux 内核会保护每个 PID Namespace 中的 **PID 1** 进程：除非该进程自己显式调用 `signal()` 注册了 `SIGTERM` 处理器，否则内核会直接丢弃发给 PID 1 的默认致命信号（避免误杀 init 导致系统崩溃）。
- `docker stop` 先发 `SIGTERM` 等待宽限期（默认 10 秒），无视信号后才发 `SIGKILL`。此外，如果该 Python 脚本派生了子进程且没回收，PID 1 缺位会导致僵尸进程堆积。
- **标准解法**：启动容器时添加 `--init` 参数（Docker 自动挂载轻量级 `tini` 作为 PID 1，负责正确转发 `SIGTERM` 给子进程并自动 `waitpid` 收割僵尸），或在应用代码中显式注册 `SIGTERM` 优雅退出处理器。

</details>
