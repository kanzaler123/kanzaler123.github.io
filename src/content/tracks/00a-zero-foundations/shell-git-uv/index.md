---
id: shell-git-uv
title: 终端、Git 与 Python 环境
titleEn: Shell, Git & uv Env
stage: 工程工具层
stageEn: Dev Toolchain
stageOrder: 1
order: 1
prereqs: []
crossPrereqs: []
status: todo
deliverable: 独立配置 uv 隔离环境，用 Git 完成分支提交回滚，并通过 .env/PATH/锁文件诊断 Kata
---

# 终端、Git 与 Python 环境

> **章节定位**：AI Infra 与 Agent Infra 90% 的开发、排障、压测与部署都在终端（Shell）中完成，依赖 Git 管理代码快照，并靠现代 Python 环境工具（`uv`）保证“在我机器上能跑，在 GPU 服务器和队友电脑上也能一字不差复现”。本节帮你彻底告别“装包冲突、代码改崩找不回、命令找不到”的新手三大噩梦。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 生活类比：把开发机器想成一间“标准化实验室”

- **Shell（终端）** 就像实验台上的**语音对讲机 + 流水线传送带**：图形界面点鼠标一次只能搬一个烧杯；终端里敲一行命令，可以用管道（`|`）把“找日志 → 过滤报错 → 统计次数”串成自动流水线。而 `PATH` 环境变量就是你贴在墙上的**工具箱翻找顺序清单**——喊一声 `python`，系统就按清单从左到右找第一把同名工具。
- **Git（版本控制）** 就像电子游戏的**手动多档位存档系统**：每次改代码前建一个新分支（开一个平行存档），每完成一小步就 `commit` 打一个带编号的快照；改砸了随时读档（`git restore` / `git revert`），绝不再出现 `train_final_v2_最终版_真的最终版.py`。
- **虚拟环境与 `uv`（依赖隔离与锁文件）** 就像给每个项目配一个**独立密封试剂盒** + **精确到克数的配方清单（`uv.lock`）**：项目 A 用 PyTorch 2.2，项目 B 用 PyTorch 2.6，彼此互不污染；把配方清单发给同事或云服务器，`uv sync` 几秒就能复刻出一模一样的环境。

### 极简可跑玩具（16 行纯 Python 体验 PATH 查找与环境变量）

直接把下面 16 行代码粘贴到终端或保存运行，亲眼看看“当你敲 `python` 时操作系统究竟做了什么”：

```python
import os, sys

print("1. 当前正在运行哪个 Python:", sys.executable)
print("2. 系统工具箱查找顺序 (前 4 条 PATH):")
for idx, folder in enumerate(os.environ.get("PATH", "").split(os.pathsep)[:4], 1):
    print(f"   [{idx}] {folder}")

# 模拟两套隔离环境：哪个排在 PATH 前面，系统就先找到谁！
fake_env = {"/proj/.venv/bin/python", "/usr/bin/python"}
for label, path_str in [("未激活虚拟环境", "/usr/bin:/proj/.venv/bin"),
                        ("已激活 .venv ", "/proj/.venv/bin:/usr/bin")]:
    hit = next((f"{d}/python" for d in path_str.split(":") if f"{d}/python" in fake_env), None)
    print(f"3. {label} -> 实际命中的 python = {hit}")
```

### 记住这 3 个词

1. **`PATH` 与退出码（Exit Code）**：`PATH` 决定命令从哪儿找；程序跑完返回 `0` 代表成功、非 `0` 代表失败，这是所有自动化脚本和 CI 的通用语言。
2. **快照图（Commit DAG）**：Git 存的不是“文件改了几行”，而是每次提交的完整目录快照以及指向父快照的指针。
3. **隔离 + 锁文件（`.venv` + `uv.lock`）**：`pyproject.toml` 写“我要什么范围的版本”，`uv.lock` 锁死“所有直接和间接依赖的精确版本号与哈希”。

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

刚入门 AI/Agent 工程时，最浪费时间的往往不是算法，而是三个反复吞噬一整天精力的真实痛点：

1. **“在我电脑上好好的”——依赖漂移与环境污染**：把 `openai`、`torch`、`pydantic` 全装进系统全局 Python 后，装新项目把旧项目的 `pydantic` 从 v1 升成 v2，结果两个项目一起炸；或者只写了 `requirements.txt` 里的 `httpx>=0.25` 没锁次级依赖，昨天能跑的 Agent 今天重新部署突然报错。
2. **“刚才还能跑，改完不知道动了哪儿”——缺乏原子化提交**：没有习惯用 `git status` / `git diff` / 小步 `commit` 保护现场，一口气改 8 个文件后程序挂了，既回不去也看不清差异；更糟的是不小心把含真实 `OPENAI_API_KEY` 的 `.env` 提交并 `git push` 到了公开仓库，5 分钟内额度被盗刷一空。
3. **“命令报错 `not found` 或进了错误环境”——不懂 Shell 进程与流**：看不懂 `stdin` / `stdout` / `stderr` 分离，在重定向日志时漏掉错误输出；或者终端里装了包，IDE 里却在用另一份系统 Python，反复报 `ModuleNotFoundError`。

```mermaid
flowchart LR
    subgraph Dev["本地开发与环境隔离"]
        TOML["pyproject.toml<br/>声明版本范围"] -->|"uv lock"| LOCK["uv.lock<br/>精确锁定全部依赖树"]
        LOCK -->|"uv sync"| VENV[".venv/<br/>项目独立解释器与包"]
        ENV[".env (写入 .gitignore)<br/>本地密钥，绝不提交"] -.->|"运行时注入"| VENV
    end

    subgraph GitFlow["Git 三区与安全流转"]
        WT["Working Tree<br/>工作区修改"] -->|"git add"| IDX["Staging Index<br/>暂存区审查"]
        IDX -->|"git commit"| REPO["Local Repo<br/>不可变 Commit DAG"]
        REPO -->|"git push"| REM["Remote (GitHub)<br/>协作与 CI 复现"]
    end

    VENV -->|"uv run pytest 验证通过"| WT
```

---

## 2. 核心原理深挖

### 2.1 Shell 的四个底层原语：路径、三流、退出码与环境变量

无论你在 Linux/macOS 的 `bash`/`zsh`，还是 Windows 的 `PowerShell` / Git Bash，现代 CLI 都围绕 4 个简单而强大的契约工作：

| 原语 | 核心机制 | 常见写法 / 排障命令 | AI / Agent 工程中的真实场景 |
| :--- | :--- | :--- | :--- |
| **标准三流 (`0/1/2`)** | `stdin(0)` 输入、`stdout(1)` 正常输出、`stderr(2)` 错误/诊断日志 | `cmd > out.log 2>&1`、`cmd1 \| cmd2` | MCP 协议通过 `stdout` 传 JSON-RPC 帧，**任何普通 `print()` 污染 `stdout` 都会立刻炸掉协议**，日志必须走 `stderr` |
| **退出码 (`$?`)** | `0` = 成功；`1~255` = 各类错误（如 `127` 命令未找到，`137` = `128+9` 被 `SIGKILL`/OOM 强杀） | `cmd1 && cmd2`（前成功才跑后） | 跑训练/评测流水线或 Docker 容器被 OOM Killer 干掉时，第一时间看退出码 `137` |
| **`PATH` 查找链** | 敲裸命令名时，Shell 按分隔符（Linux `:` / Windows `;`）从左到右扫描目录，**命中第一个即停止** | `which python`（POSIX） / `where python`（Win） | 排查“`pip install` 了但 `python` 仍报 `ModuleNotFoundError`”——99% 是 `pip` 和 `python` 指向不同环境 |
| **环境变量** | 子进程默认继承父 Shell 的环境变量（单向拷贝，子改不影响父） | `export K=V` / `$env:K="V"` / `.env` | 注入 `OPENAI_API_KEY`、`CUDA_VISIBLE_DEVICES=0`、`HF_ENDPOINT` 等敏感或机器相关配置 |

> **关键习惯**：永远通过 `python -m pip ...` 或直接 `uv run ...` 执行命令，而不是裸敲 `pip`——这样能 100% 保证包管理器与解释器来自同一个 `.venv`。

### 2.2 Git 的本质：内容寻址快照与有向无环图（Commit DAG）

不要把 Git 当成“一堆神奇咒语的背诵表”，记住它的底层数据结构就全通了：

- **四个区域**：`Working Tree`（硬盘上的当前文件）→ `Staging Area / Index`（准备打包进下次快照的清单）→ `Local Repository`（`.git/` 里的完整历史快照库）→ `Remote`（远端仓库如 GitHub）。
- **每个 Commit 是一个不可变节点**：它记录了“当前目录树哈希 + 作者/时间/说明 + 0 个、1 个或 2 个父 Commit SHA”。所有 Commit 构成一张 **有向无环图（DAG）**；合并提交（Merge Commit）就是同时指向两个父节点的节点。
- **Branch（分支）和 `HEAD` 只是极轻量的指针**：创建一个新分支 `git switch -c feat/rag` 只不过是写入一个 41 字节的文本文件指向当前 Commit；`HEAD` 指向你当前所在的分支。

| 场景 | 推荐命令 | 底层发生了什么 | 危险度提醒 |
| :--- | :--- | :--- | :--- |
| 每日改动前检查现场 | `git status` / `git diff` | 对比 Working Tree vs Index vs `HEAD` | 零风险，养成每次操作前必看的习惯 |
| 原子化提交 | `git add <files>` → `git commit -m "..."` | 写入新树对象与新 Commit，并前移当前分支指针 | 严禁无脑 `git add .` 把 `.env` 或大权重 `.pt` 提交进去 |
| 安全撤销已推送的错误提交 | `git revert <sha>` | 生成一个**反向补丁新 Commit**，保留完整历史 | 安全，适合协作分支 |
| 丢弃本地未提交的脏改动 | `git restore <file>` | 用 Index/HEAD 覆盖工作区文件 | **不可逆**（未提交改动会永久丢失） |
| 硬回退本地历史 | `git reset --hard <sha>` | 移动分支指针并强行覆盖 Index 和工作区 | **高危**：绝不对已 push 到共享 `main` 的历史做 hard reset + force push |

### 2.3 Python 环境演进：为什么现代 AI 工程全面转向 `uv`？

过去 Python 新手常被 `pip`、`venv`、`pyenv`、`poetry`、`conda` 五六个工具绕晕。由 Astral 团队用 Rust 编写的 **`uv`** 把解释器管理、虚拟环境、依赖解析与锁文件统一到了一个单文件二进制工具里，速度比传统 `pip` 快 `10x ~ 100x`：

| 维度 | 传统 `pip + venv` | `conda` | **`uv`（当前推荐标准）** |
| :--- | :--- | :--- | :--- |
| 创建隔离环境 | `python -m venv .venv`（几秒） | `conda create -n ...`（数十秒~分钟） | `uv venv`（`< 50 ms`） |
| 依赖声明与锁文件 | 手写 `requirements.txt`（易漏锁次级依赖） | `environment.yml`（跨平台复现慢） | 标准 `pyproject.toml` + 跨平台精确锁 `uv.lock` |
| 依赖解析与安装 | Python 串行解析，常遇版本地狱 | 求解较慢，但擅长非 Python C/CUDA 系统库 | Rust PubGrub 求解器 + 全局硬链接缓存，秒级复现 |
| 日常运行方式 | 必须先手动 `activate`（易忘切环境） | `conda activate ...` | 直接 `uv run python app.py`，自动对齐 `.venv` 与 `uv.lock` |

**最小标准 `uv` 项目工作流（4 条命令走天下）**：
```bash
uv init my-agent-lab        # 生成 pyproject.toml + .python-version + README
cd my-agent-lab
uv add httpx pydantic       # 写入 pyproject.toml + 解析并更新 uv.lock + 安装进 .venv
uv run python main.py       # 自动使用本项目的 .venv 执行，绝不串环境
```

---

## 3. 工程实战与最小可运行代码

下面这段零外部依赖的 Python 脚本把本节最容易踩坑的 3 个底层机制——**`.env` 配置解析、`PATH` 查找顺序模拟、以及 `pyproject.toml` 与 `uv.lock` 版本漂移检测**——做成了可直接运行的迷你诊断器。保存为 `env_doctor.py` 运行即可：

```python
"""零依赖开发环境体检器：演示 .env 解析、PATH 优先级与依赖版本漂移校验。"""
from __future__ import annotations


def parse_env_lines(text: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            raise ValueError(f"Line {lineno} missing '=': {raw!r}")
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        env[key] = val
    return env


def which_sim(cmd: str, path_env: str, fs: set[str], sep: str = ":") -> str | None:
    for d in path_env.split(sep):
        if not d:
            continue
        candidate = f"{d.rstrip('/')}/{cmd}"
        if candidate in fs:
            return candidate
    return None


def main() -> None:
    sample_dotenv = """
    # 本地开发配置（绝不提交到 Git）
    export OPENAI_API_KEY="sk-demo-12345678"
    MODEL_NAME=gpt-4o-mini # 行尾注释应被剔除
    """
    parsed = parse_env_lines(sample_dotenv)
    print("Parsed .env:", {k: (v[:7] + "..." if "KEY" in k else v) for k, v in parsed.items()})

    fs = {"/usr/bin/python", "/work/agent/.venv/bin/python"}
    print("Without venv active:", which_sim("python", "/usr/bin:/work/agent/.venv/bin", fs))
    print("With    venv active:", which_sim("python", "/work/agent/.venv/bin:/usr/bin", fs))


if __name__ == "__main__":
    main()
```

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

把 MIT 经典公开课 *The Missing Semester of Your CS Education*、Scott Chacon 的 *Pro Git*，以及现代 Python 标杆工具 `astral-sh/uv` 放在一起看，它们解决的是同一个软件工程第一性原理：**可复现性（Reproducibility）与显式状态边界（Explicit State Boundaries）**。

1. **MIT *Missing Semester*（Shell Tools + Version Control）**：把操作系统当作可编程组合的文本与字节流管道——每个小工具只做好一件事（Unix 哲学），通过 `stdin`/`stdout`/`stderr` 与退出码组合；环境状态不是“魔法”，而是可检查、可打印的环境变量表与文件系统路径。
2. ***Pro Git*（第 1~3 章 & 第 10 章 Git Internals）**：把 Git 还原成一套极简的**内容寻址文件系统（Content-Addressable Key-Value Store）**——文件是 `blob`，目录是 `tree`，提交是指向 `tree` 和父提交的 `commit`。一旦看懂对象图，你就再也不会害怕 `merge`、`rebase`、`cherry-pick` 或 `reflog` 救砖。
3. **`astral-sh/uv` 与 PEP 517/518/621**：Python 打包生态曾碎片化严重；PEP 621 把项目元数据统一收口到 `pyproject.toml`，而 `uv` 用 Rust 实现了基于 **PubGrub 算法** 的 SAT 依赖求解器（报错时能给出人类可读的版本冲突因果链），配合全局内容缓存 + OS 硬链接（hardlink/reflink），让“每个项目独立 `.venv`”几乎零磁盘浪费且秒级创建。

### 4.2 工程基线与跨阶段衔接

- **安全底线（必须刻进肌肉记忆）**：
  1. 新建仓库第一件事：配置 `.gitignore` 屏蔽 `.venv/`、`__pycache__/`、`.env`、`*.pt`、`*.safetensors`；
  2. 提交前必看 `git diff --staged`，绝不把 API Key 或数百 MB 权重文件塞进 Git 历史；
  3. 任何自动化脚本/实验项目都必须提供 `pyproject.toml` + `uv.lock`，杜绝“口头告知装什么包”。
- **跨阶段精准衔接**：
  - 紧接同层下一节点：[python-core-eng](/notes/00a-zero-foundations/python-core-eng/) —— 在干净的 `uv` 隔离环境中写出规范、可维护的现代 Python 工程代码；
  - 直通阶段 0 系统层：[linux-process-mem](/notes/00-foundations/linux-process-mem/) —— 本节的环境变量继承、退出码与进程观念将在那里深入到虚拟内存、`fork/exec` 与信号机制；
  - 直通阶段 1 协议层：[mcp-protocol](/notes/01-agent-infra-basics/mcp-protocol/) —— 本节的 `stdin`/`stdout`/`stderr` 三流分离正是本地 stdio MCP Server 通信的生命线。

### 4.3 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **公开课** | MIT *The Missing Semester of Your CS Education* | Shell 管道、PATH/环境变量、退出码、Git 数据模型与命令行效率 | [missing.csail.mit.edu](https://missing.csail.mit.edu/) |
| **开源书** | Scott Chacon & Ben Straub *Pro Git* (2nd Ed) | 工作区/暂存区/版本库三区模型、分支指针与第 10 章底层对象图 | [git-scm.com/book](https://git-scm.com/book/zh/v2) |
| **标杆源码** | `astral-sh/uv` | Rust PubGrub 依赖求解器、跨平台 `uv.lock`、全局硬链接缓存与 `uv run` | [github.com/astral-sh/uv](https://github.com/astral-sh/uv) |
| **官方规范** | PEP 518 / PEP 621 (`pyproject.toml`) | 现代 Python 项目的声明式依赖与构建元数据统一标准 | [packaging.python.org](https://packaging.python.org/en/latest/specifications/pyproject-toml/) |

---

## 5. 知识掌握清单
- [ ] 能清楚区分 `stdin`、`stdout`、`stderr` 三条流，并解释为何 MCP stdio 服务严禁向 `stdout` 打印调试日志
- [ ] 能用 `which`/`where` 和 `sys.executable` 在 30 秒内排查“明明装了包却报 `ModuleNotFoundError`”的环境错乱
- [ ] 能解释常见退出码含义（`0` 成功、`1` 一般错误、`127` 找不到命令、`137` 疑似 OOM 被强杀）
- [ ] 能用三区模型（Working Tree / Index / Repo）与 Commit DAG 解释 `git add`、`commit`、`switch`、`revert` 与 `reset` 的区别
- [ ] 养成在 `.gitignore` 中屏蔽 `.env` 与 `.venv/` 的习惯，绝不把 API 密钥提交进 Git 历史
- [ ] 能说明 `pyproject.toml`（声明范围）与 `uv.lock`（精确锁版本）的分工，并熟练使用 `uv add` / `uv sync` / `uv run`

---

## 6. 红灯驱动动手 Kata
本节点配备了一套 **Tier 0 纯 Python 标准库红灯驱动 Kata**，带你亲手实现环境体检工具的 4 个核心函数（`.env` 解析器、`PATH` 命令查找器、锁文件版本漂移校验器、Git Commit DAG 祖先遍历器）：

1. **查看红灯（起始状态应为 `[TODO]`）**：
   ```bash
   python scripts/run-labs.py --node shell-git-uv
   ```
2. **先跑故障演练，亲眼看两种真实生产事故（PATH 遮蔽 & 朴素 `.env` 解析毁掉 API Key）**：
   ```bash
   python scripts/run-labs.py --node shell-git-uv --mode bugs
   ```
3. **打开 [`labs/exercise.py`](./labs/exercise.py)**，阅读详细文档字符串与 [`labs/README.md`](./labs/README.md) 里的分级提示，逐个补全 `# TODO(Kata)` 直到单元测试全绿：
   ```bash
   python scripts/run-labs.py --node shell-git-uv
   ```
4. **卡壳时对照参考实现验证**（不写入掌握记录）：
   ```bash
   python scripts/run-labs.py --node shell-git-uv --mode solution --no-record
   ```

---

## 7. 过关自检题（含折叠参考要点）

1. **你在终端里执行了 `pip install httpx` 显示成功，但下一秒运行 `python app.py` 却报 `ModuleNotFoundError: No module named 'httpx'`。最可能的原因是什么？如何 10 秒定位并根治？**

<details>
<summary>参考思路与关键要点</summary>

- **根因**：`PATH` 查找链中，`pip` 命中的是环境 A（例如系统全局 Python 或另一个 conda 环境），而 `python` 命中的是环境 B（例如项目的 `.venv`），两者指向的 `site-packages` 完全不同。
- **10 秒定位**：运行 `which pip`、`which python`（Windows 用 `where`），或在 Python 中打印 `sys.executable`，对比 `pip --version` 括号里显示的 Python 路径。
- **根治**：始终使用 `uv run python app.py`（由 `uv` 自动锁定项目 `.venv`）或显式 `python -m pip install ...`。

</details>

2. **为什么 `.env` 里已经填了 `OPENAI_API_KEY`，我们绝不能把它提交到 Git？如果不小心 `git commit` 且 `git push` 到了公开仓库，仅仅再提交一次删除该文件够不够？**

<details>
<summary>参考思路与关键要点</summary>

- **不够！** Git 是不可变快照有向无环图（Commit DAG）：新提交删除了 `.env` 只是在最新的快照里移除该文件，**历史 Commit 对象里依然完整保留着明文密钥**，任何人执行 `git log -p` 或自动化爬虫秒级就能扫出来。
- **正确止损顺序**：(1) **第一步永远是立刻去服务商控制台吊销（Revoke/Rotate）泄露的密钥**（假设密钥在 push 瞬间已泄露）；(2) 再把 `.env` 加入 `.gitignore`，必要时用 `git filter-repo` 清洗历史并强制覆盖远端；(3) 仓库中只提交不含真值的 `.env.example` 模板文件。

</details>

3. **既然 `pyproject.toml` 里已经写了 `httpx>=0.27.0`，为什么 `uv` 还要额外生成一个几千行的 `uv.lock` 并且官方建议把 `uv.lock` 提交进 Git？**

<details>
<summary>参考思路与关键要点</summary>

- `pyproject.toml` 只声明**直接依赖的宽松版本范围**，并未锁定直接依赖的具体小版本，更没有锁定它们背后的几十个**传递/次级依赖**（如 `httpcore`、`anyio`、`certifi`）。
- 如果不提交 `uv.lock`，队友或线上 CI 隔一周再安装时，次级依赖可能自动升级并引入破坏性变更，导致“同一份代码昨天能跑今天崩溃”。
- `uv.lock` 记录了整棵依赖树的精确版本号、平台标记与文件哈希，确保团队成员与生产容器执行 `uv sync` 时获得 **100% 确定性一致**的运行环境。

</details>

4. **在自动化部署脚本里写 `cmd1 ; cmd2` 与 `cmd1 && cmd2` 有什么本质区别？它们依赖操作系统的什么信号？**

<details>
<summary>参考思路与关键要点</summary>

- 它们依赖前一条命令进程的 **退出码（Exit Code）**（`0` 为成功，非 `0` 为失败）。
- `cmd1 ; cmd2` 会无视 `cmd1` 是否失败，强行继续执行 `cmd2`（危险：例如编译或测试失败后仍把坏版本发布上线）。
- `cmd1 && cmd2` 是逻辑短路“与”：仅当 `cmd1` 返回退出码 `0` 时才执行 `cmd2`，只要前一步报错就立刻中止流水线，避免错误级联放大。

</details>
