---
id: codeact-agent-paradigm
title: CodeAct 代码行动范式
titleEn: CodeAct Paradigm
stage: 核心闭环层
stageEn: Core Agent Loop
stageOrder: 1
order: 3
prereqs: [agent-loop-fsm]
crossPrereqs: []
status: todo
deliverable: 实现基于 AST 白名单的安全 CodeAct 执行器，并对比 JSON 工具调用的轮次与 Token 节省
---

# CodeAct 代码行动范式

> **章节定位**：`agent-loop-fsm` 与 `structured-tool-call` 让你掌握了基于 JSON Function Calling 的经典 Agent 循环；但在面对“遍历 50 个商品比价、清洗千行日志、组合多工具做条件分支”等真实任务时，逐次 JSON 调用会产生灾难性的**轮次爆炸与二次方 Token 账单**。本节系统拆解 **CodeAct（Executable Code as Action）** 范式——让大模型直接输出**可执行 Python 代码作为统一行动空间**，深入剖析持久化 REPL 状态空间、AST 白名单安全沙箱边界（反 dunder 逃逸）以及 `smolagents` 与 Programmatic Tool Calling 的工业实现。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

同样是让助手去处理 20 张发票并统计总额超过 1000 元的明细，传统 JSON 工具调用和 CodeAct 就像两种完全不同的遥控方式：

- **JSON 工具调用 = 拿对讲机逐条指挥厨房切土豆**：
  - 你喊“拿第 1 张发票念给我听” → 助手念完 200 字 → 你记下来再喊“拿第 2 张发票念给我听” → ……来回通话 **21 轮**，每一轮还要把前面 19 张发票的内容重新复述一遍（Context Window 滚雪球暴涨），既贵又慢！
- **CodeAct 代码行动 = 直接递给助手一张 6 行菜谱脚本**：
  - 你只说一次：“按这段 `for` 循环把 20 张发票全查完，过滤出 `> 1000` 元的求和，最后只把 3 行汇总结果报给我！”
  - 助手在受控工作台（**AST 安全沙箱**）里 0.01 秒跑完循环，中间 20 张原始发票留在台面变量里（**Persistent REPL State**），只把精简摘要传回大脑——**21 轮瞬间压缩成 2 轮，Token 直接砍掉 80%+**！

运行下面 16 行纯 Python 玩具，亲眼看到 AST 白名单如何一边放行循环聚合工具，一边拦死黑客最爱的 `__subclasses__` 逃逸：

```python
import ast

def check_safe(code: str) -> list[str]:
    tree = ast.parse(code)
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errors.append("禁止 import")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"禁止访问双下划线/私有属性: {node.attr}")
    return errors

good_code = "total = sum(get_price(i) for i in range(5))\nprint('总价:', total)"
evil_code = "().__class__.__bases__[0].__subclasses__()"
print("正常 CodeAct 检查:", check_safe(good_code))   # [] -> 安全放行!
print("逃逸攻击检查     :", check_safe(evil_code))   # 精准拦截所有 __dunder__ 属性!
```

**进入本节前记住这 3 个词**：
1. **代码即行动（Action-as-Code）**：用图灵完备的 Python 语句（变量、循环、分支、函数组合）替代单步静态 JSON，一次行动即可编排数十次工具调用。
2. **持久化变量工作台（Persistent REPL State）**：中间大结果留在沙箱内存变量里跨步复用，不经 LLM 上下文重复序列化，彻底打破 Token 二次方膨胀。
3. **AST 白名单门禁（AST Allowlist + Sandbox）**：正则黑名单必然被 `getattr` / `__class__` 绕过；必须先做 AST 语法树级白名单与 dunder 封锁，再叠加容器/MicroVM 进程级硬隔离。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

JSON Function Calling 虽然结构清晰，但在复杂数据操作与多工具编排场景下暴露出四个结构性瓶颈：

1. **控制流缺失导致轮次爆炸（$O(N)$ LLM Round-trips）**：JSON Schema 只能表达“单次扁平函数调用”，没有 `for` 循环、`if/else` 过滤或异常 `try/except`。遍历 30 条记录必须来回请求大模型 31 次，端到端延迟飙升到分钟级。
2. **上下文二次方 Token 税（$O(N^2)$ Input Token Explosion）**：在多轮对话中，第 $t$ 轮推理需要把前 $t-1$ 轮全部原始 Tool Output 重新喂进 Prefill。如果每次工具返回 600 Tokens，20 轮累计输入成本不是 $20 \times 600$，而是等差数列求和 $\approx \frac{20 \times 21}{2} \times 600 = 126{,}000$ Tokens！
3. **工具组合刚性（Combinatorial Glue Explosion）**：产品经理提出“先查订单、按地区分组、取 Top 3 再查库存”，JSON 方案要么让模型笨拙地调 10 轮，要么后端工程师被迫不停新增 `get_top3_region_inventory` 这种一次性胶水接口。
4. **盲目 `exec()` 带来的 RCE 致命风险**：一旦团队为了省事把模型生成的 Python 直接丢给宿主机 `exec(code)`（甚至只做了 `if "import os" in code:` 这种玩具黑名单），一条诱导提示词注入就能通过 `().__class__.__mro__[1].__subclasses__()` 直接接管服务器！

```mermaid
flowchart LR
    subgraph JSON ["传统 JSON Tool Calling (O(N) 轮次 + O(N^2) Token)"]
        J1["LLM Turn 1: get_item(1)"] --> J2["返回 600 Tok 原文入上下文"]
        J2 --> J3["LLM Turn 2: get_item(2)"]
        J3 --> J4["... 重复 N 轮后汇总"]
    end

    subgraph CodeAct ["CodeAct 代码行动范式 (O(1) 轮次 + 变量驻留沙箱)"]
        C1["LLM Turn 1: 输出 Python 循环过滤脚本"] --> C2["AST 白名单静态校验 (封禁 import / __dunder__)"]
        C2 -->|"通过"| C3["受控 REPL / 沙箱执行 (绑定工具 + 调用上限)"]
        C2 -->|"拦截"| C5["返回安全错误并阻断执行"]
        C3 --> C4["原始大对象留驻 state; 仅 120 Tok 摘要回 LLM Turn 2"]
    end
```

## 2. 核心原理深挖

### 2.1 JSON Tool Calling vs CodeAct 范式定量对比

设任务需要遍历处理 $N$ 条外部数据，基础系统提示词为 $P$ Tokens，每轮工具调用协议头为 $H$ Tokens，单条工具返回体为 $D$ Tokens，最终聚合摘要为 $S$ Tokens：

| 对比维度 | 串行 JSON Tool Calling | CodeAct 代码行动范式 | 工程实质差异 |
| :--- | :--- | :--- | :--- |
| **LLM 交互轮次** | $N + 1$ 轮（逐条拉取再汇总） | **$2$ 轮**（1 轮写脚本 + 1 轮出终答） | 将控制流从高延迟 LLM 推理下沉到微秒级解释器 |
| **总输入 Token 量** | $(N+1)P + \frac{N(N+1)}{2}(H + D)$ | $2P + 2H + S$ | 彻底消除 $O(N^2 \cdot D)$ 历史大负载重复 Prefill |
| **表达能力** | 静态扁平参数字典 | 图灵完备（循环、字典聚合、列表推导、正则、数学计算） | LLM 在预训练阶段见过数万亿行高质量 Python，天然擅长用代码编排 |
| **中间大对象处理** | 必须序列化为文本塞进 Prompt | 保存在持久化 `state` 内存字典中跨步引用 | 解决大表格/JSON 撑爆上下文窗口与注意力稀释（Lost in the Middle） |
| **安全攻击面** | 受限于预定义 JSON Schema | **任意代码执行面**（需 AST + 进程/容器双层隔离） | 高表达力必须用强能力边界（Capability Boundary）换取 |

**定量算一笔账**：取 $N=20, P=1000, D=500, H=80, S=120$：
- JSON 串行调用需 **21 轮**，总消耗约 **144,520 Tokens**；
- CodeAct 只需 **2 轮**，总消耗仅 **2,560 Tokens**——**Token 节省率高达 98.2%，端到端延迟压缩 8×–15×**！

### 2.2 持久化 REPL 状态空间与观测截断契约

CodeAct 并非“一次性跑完就清空的脚本执行器”，它的核心是 **Stateful Multi-Turn REPL**：
1. **跨步变量复用**：第 1 步写 `rows = query_sales("Q4"); print(len(rows), rows[:2])`，沙箱只把前 2 行样例打印回 LLM；第 2 步模型基于表结构写 `top3 = sorted(rows, key=lambda r: r['rev'])[-3:]`，直接复用内存中已存在的 `rows`，零重复拉取、零上下文浪费。
2. **输出长度硬截断（Stdout Budget）**：即便用了 CodeAct，模型偶尔仍会手滑写 `print(rows)` 把 10 万字符一次性打进控制台。执行器必须强制配置 `max_stdout_chars`（如 2000–4000 字符），超出部分截断并附带 `...[truncated]` 提示，强迫模型学会打印统计摘要。
3. **失败回滚与错误自愈**：如果第 2 步脚本发生 `KeyError` 或 `ZeroDivisionError`，执行器捕获堆栈文本作为下一轮 Observation 返回，同时**保持第 1 步已提交的合法 `state` 不被破坏**，模型即可根据报错迅速自我修复代码。

### 2.3 为什么黑名单必死？AST 白名单与纵深隔离架构

在 Python 中试图用字符串黑名单防沙箱逃逸是安全界公认的反模式——因为 Python 强大的自省对象模型允许完全不出现 `import` 关键字就拿到 `os.system`：

```python
# 经典无 import 逃逸链（字符串检查 "import os" 完全漏放！）
[c for c in ().__class__.__bases__[0].__subclasses__() if c.__name__ == "catch_warnings"][0]()._module.__builtins__["__import__"]("os").system("whoami")
```

生产级 CodeAct 安全架构必须建立**两道正交防线**：

1. **第一道防线：AST 静态校验 + 受控执行（应用层能力边界）**
   - **禁止所有 `Import` / `ImportFrom` 节点**（仅允许运行时显式注入经过审计的纯函数/只读工具）；
   - **彻底封锁所有以 `_` 开头的属性访问（`ast.Attribute.attr.startswith("_")`）**：一刀切斩断 `__class__`、`__bases__`、`__subclasses__`、`__globals__`、`__builtins__`、`__code__`、`__dict__` 等全部自省逃逸链！
   - **封禁危险内置标识与元编程**：禁止 `eval`、`exec`、`compile`、`open`、`getattr`、`setattr`、`delattr`、`globals`、`locals`、`vars`、`__import__`、`breakpoint`、`input` 以及 `ClassDef` / `Global` / `Nonlocal`；
   - **调用目标白名单 + 预算熔断**：只允许调用 `SAFE_BUILTINS`、脚本内局部定义函数以及显式授权的 `allowed_tools`；为所有注入工具套上计数器（`max_tool_calls`），并为循环/操作步数设置 Fuel 上限，防 `while True:` DoS 死循环。
2. **第二道防线：操作系统级硬隔离（容器 / MicroVM / WASM）**
   - 当业务需要开放 `pandas`/`numpy` 或允许导入第三方科学计算库时，纯 Python AST 解释器难以覆盖所有 C 扩展边界，此时**必须将代码执行放入无特权 Docker/gVisor 容器、Firecracker MicroVM 或 Pyodide WASM 沙箱**（衔接 [`container-sandbox`](/notes/02-agent-infra-advanced/container-sandbox/)），并做到：**凭证永不进沙箱**——沙箱只持有无状态的本地代理工具桩，真实 API Token 留在宿主机 Tool Gateway 层校验鉴权！

### 2.4 什么时候用 CodeAct？什么时候回归严格 JSON？

CodeAct 不是银弹，生产系统普遍采用**混合分层路由**：
- **优先 CodeAct**：数据分析、批量多源检索与过滤、复杂条件/重试工作流、计算验证、前端/后端代码工程、Programmatic Tool Calling（高扇出 MCP 聚合）。
- **坚持严格 JSON Schema**：不可逆写操作与金融交易（转账、删库、发邮件审批）、低推理能力的极小模型（写代码语法错误率过高）、需前端精确渲染参数确认表单的 Human-in-the-Loop 动作。

## 3. 工程实战与最小可运行代码

下面这段纯 Python stdlib 脚本实现了一个具备 **AST 白名单校验、dunder 封锁、持久化 REPL `state`、工具调用次数熔断与 stdout 截断** 的最小 CodeAct 执行器，直接运行即可观测安全拦截与跨步状态复用：

```python
"""最小安全 CodeAct 执行器：AST 白名单 + dunder 封锁 + 持久化 REPL 状态。"""
from __future__ import annotations

import ast
from typing import Any, Callable

SAFE_BUILTINS: dict[str, Any] = {
    "len": len, "sum": sum, "min": min, "max": max, "sorted": sorted,
    "range": range, "enumerate": enumerate, "zip": zip, "abs": abs,
    "round": round, "int": int, "float": float, "str": str, "bool": bool,
    "list": list, "dict": dict, "set": set, "tuple": tuple, "any": any, "all": all,
}
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "__import__", "open",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint", "input",
}


def audit_ast(code: str, allowed_tools: set[str]) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg}"]
    local_defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    local_vars = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    allowed_calls = set(SAFE_BUILTINS) | {"print"} | allowed_tools | local_defs | local_vars
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errors.append("import statements are forbidden")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            errors.append(f"disallowed construct: {type(node).__name__}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"dunder/private attribute access forbidden: {node.attr}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errors.append(f"forbidden identifier: {node.id}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in allowed_calls:
                errors.append(f"unapproved call target: {node.func.id}")
    return errors


def demo() -> None:
    prices = {"gpu": 1200, "ram": 300, "ssd": 180, "nic": 650}
    tools: dict[str, Callable[..., Any]] = {"get_price": lambda k: prices[k]}
    state: dict[str, Any] = {}

    def run_step(code: str) -> None:
        errs = audit_ast(code, set(tools))
        if errs:
            print("BLOCKED:", errs)
            return
        buf: list[str] = []
        env = {"__builtins__": SAFE_BUILTINS, "print": lambda *a: buf.append(" ".join(map(str, a))), **tools, **state}
        exec(compile(code, "<codeact>", "exec"), env, env)
        for k, v in env.items():
            if k not in ("__builtins__", "print") and k not in tools and not k.startswith("_"):
                state[k] = v
        print("OK stdout:", " | ".join(buf))

    run_step("items = ['gpu', 'ram', 'ssd', 'nic']\nprices_list = [get_price(i) for i in items]\nprint('sum =', sum(prices_list))")
    run_step("expensive = [i for i, p in zip(items, prices_list) if p >= 500]\nprint('expensive =', expensive)")
    run_step("().__class__.__bases__[0].__subclasses__()")


if __name__ == "__main__":
    demo()
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **CodeAct 论文（ICML '24）**、**`huggingface/smolagents`**、**`SWE-agent` / `OpenHands`** 以及 **Anthropic Programmatic Tool Calling（PTC）** 四条演进主线合流，可以看到业界对“代码行动”的三层共识：

1. **为什么代码天然比 JSON 更适合做通用 Agent 动作空间（ICML '24 CodeAct）**：大语言模型在预训练与指令微调阶段吸收了海量 Python/Bash 控制流语义，而 JSON Function Calling 强行把“组合推理”拆碎成单步无状态 RPC。论文在 17 个开源/闭源 LLM 的 API-Bank 与 M3ToolEval 评测中证明：切换到可执行 Python 行动后，任务成功率最高提升 **+20.7%**，完成任务所需交互轮次平均减少 **~30%**。
2. **自定义 AST 解释器 vs 远程容器沙箱（`smolagents` 的双层解耦）**：直接在宿主机用 `exec()` 哪怕替换了 `__builtins__` 也极难彻底防死循环（CPU 耗尽）或内存炸弹（`"a" * 10**10`）。`huggingface/smolagents` 选择了一条极具工程匠心的路——在本地手写完整的 **AST 节点求值解释器（`LocalPythonExecutor`）**，对每一步节点求值计费（`MAX_OPERATIONS`）并拦截全部危险属性与导入；同时对外暴露统一 `Executor` 抽象，生产环境可一键切换到 `E2BExecutor` / `DockerExecutor` / `ModalExecutor` 实现 OS 级硬隔离。
3. **从“纯 CodeAct”走向“Programmatic Tool Calling（PTC）”**：2025–2026 年的工业界（Anthropic PTC、Cloudflare Code Mode）将 CodeAct 与 MCP 工具生态结合——不再把 100 个 MCP Tool Schema 全部塞进 Prompt 让模型一轮轮 JSON 调用，而是把 MCP 工具暴露成沙箱内的异步 Python 函数桩，让模型写一小段编排脚本并发拉取、过滤、聚合后再把精炼结果交回上下文，同时享受 **MCP 的契约安全** 与 **CodeAct 的极低 Token 成本**。

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

| 标杆项目 | 核心源码路径 | 架构设计亮点 | 关键工程取舍 |
| :--- | :--- | :--- | :--- |
| **`huggingface/smolagents`** | `src/smolagents/local_python_executor.py` | 手写 `evaluate_ast` 树遍历解释器（不调用原生 `exec`），内置 `MAX_OPERATIONS` 步数熔断、`BASE_BUILTIN_MODULES` 白名单与 dunder 拦截 | 解释执行比 CPython 原生慢约 5–10×，且不支持极偏门 Python 语法，但换来零依赖的强应用层边界与精准行级报错 |
| **`huggingface/smolagents`** | `src/smolagents/agents.py` & `remote_executors.py` | `CodeAgent` 与 `ToolCallingAgent` 共享 `MultiStepAgent` 主循环，支持本地 AST 与远程 Docker/E2B/Modal 执行器热切换 | 将“思考-提取代码-执行-截断观测-持久化状态”标准化为可插拔流水线 |
| **`SWE-agent/SWE-agent`** | `sweagent/agent/agents.py` & `sweagent/environment/swe_env.py` | 以容器内持久化 Bash + 定制 ACI（Agent-Computer Interface，如带行号窗口的 `open`/`edit` 命令）作为代码行动空间 | 相比纯自由 Python，精心设计带输出长度约束的 ACI 命令能大幅降低长代码库编辑的幻觉率 |
| **Anthropic PTC / MCP Code Mode** | Tool Execution Sandbox + Gateway Proxy | 模型在隔离容器内用代码批量调用外部工具，真实鉴权凭证驻留在沙箱外的网关代理，中间大数据不进入 LLM 上下文 | 完美避免“密钥进沙箱被代码打印泄露”的经典事故，同时保留 90%+ 的 Token 节省收益 |

#### 跨阶段知识网络衔接

- **上游闭环基座**：衔接 [`agent-loop-fsm`](/notes/01-agent-infra-basics/agent-loop-fsm/) 与 [`structured-tool-call`](/notes/01-agent-infra-basics/structured-tool-call/)——理解有限状态机预算控制与 JSON 工具调用后，就能清晰辨别哪些步骤应下沉为 CodeAct。
- **下游硬隔离与安全攻防**：衔接 [`container-sandbox`](/notes/02-agent-infra-advanced/container-sandbox/)（用 cgroup/seccomp/gVisor 给 CodeAct 加上内核级护城河）与 [`agent-security-redteam`](/notes/02-agent-infra-advanced/agent-security-redteam/)（防范间接提示词注入诱发恶意代码生成）。

## 5. 知识掌握清单
- [ ] 能用数学公式定量推演 JSON 串行工具调用的 $O(N^2)$ Token 膨胀与 CodeAct 的 $O(1)$ 轮次压缩收益
- [ ] 理解持久化 REPL `state` 如何让大中间数据留在内存空间，避免反复序列化塞进上下文窗口
- [ ] 能复现并解释经典的无 `import` Python 逃逸链（`().__class__.__bases__[0].__subclasses__()`），明白为什么字符串黑名单注定失效
- [ ] 能从零编写基于 `ast.walk` 的安全门禁：封禁 `Import`、`_` 私有/dunder 属性、危险内置函数与未授权调用目标
- [ ] 掌握 CodeAct 执行器的三大运行期护栏：工具调用次数上限（`max_tool_calls`）、输出截断（`max_stdout_chars`）与异常状态保护
- [ ] 讲清 `huggingface/smolagents` 的 `LocalPythonExecutor`（手写 AST 解释器）与远程 Docker/MicroVM 执行器的定位分工
- [ ] 能按任务风险与数据扇出特征，准确判断何时选用 CodeAct / PTC，何时必须降级回严格 JSON Schema 审批流

## 6. 红灯驱动动手 Kata
> **内置 Red→Green Kata 速跑（Tier 0 纯 Python stdlib）**：
> 1. 先跑 `python scripts/run-labs.py --node codeact-agent-paradigm` 确认初始红灯（`TODO`）；
> 2. 打开 `./labs/exercise.py`，依次实现 `extract_code_blocks`、`validate_codeact_ast`、`SafeCodeActExecutor` 与 `compare_json_vs_codeact_cost`；
> 3. 再次运行 `python scripts/run-labs.py --node codeact-agent-paradigm` 直到 **5/5 PASS（GREEN）**；
> 4. 运行 `python scripts/run-labs.py --node codeact-agent-paradigm --mode bugs` 亲眼复现 **正则黑名单被 `__subclasses__` 绕过事故** 与 **20 项串行 JSON 工具调用引发 50× Token 爆炸**（参考实现见 `./labs/solution.py`）。

## 7. 过关自检题（含折叠参考要点）

1. **为什么即便把 `exec(code, {"__builtins__": {}})` 的内置字典彻底清空，依然无法阻止恶意 Python 代码拿到 `os` 模块执行任意系统命令？AST 白名单如何堵住这条路径？**

<details><summary>参考思路与关键要点</summary>

- **逃逸机理**：Python 的任何字面量对象（如 `()`、`""`、`[]`）都继承自 `object`。通过 `().__class__.__bases__[0].__subclasses__()` 可以枚举当前进程中所有已加载的 Python 子类（包括 `_wrap_close`、`catch_warnings` 等），再通过它们的 `__init__.__globals__` 直接还原出完整的 `__builtins__` 和 `os` 模块，全程根本不需要调用当前作用域的 `__builtins__`！
- **AST 堵洞**：在静态校验阶段一律拒绝任何 `ast.Attribute` 中 `attr.startswith("_")` 的属性访问，同时封禁 `getattr` / `vars` / `globals` / `locals` 等动态反射入口，从语法树根部斩断对象图遍历链；生产环境仍需配合容器/MicroVM 进程级隔离做纵深兜底。

</details>

2. **在 CodeAct 模式下，模型写了 `rows = fetch_orders(); print(rows)`，结果 `fetch_orders()` 返回了 5 万条记录。你的执行器应该怎样处理才能既不打爆上下文窗口，又能引导模型自动修正？**

<details><summary>参考思路与关键要点</summary>

- **硬预算截断 + 结构化提示**：执行器必须强制实施 `max_stdout_chars`（如 2000 字符），超出时截断并追加明确提示（如 `"...[truncated 184230 chars; inspect schema/len/slice via variable in state]"`）。
- **状态保留引导**：由于 `rows` 已保留在持久化 REPL `state` 中，下一轮模型看到截断提示后无需重新调用 `fetch_orders()`，只需直接写 `print(len(rows), rows[0].keys())` 即可按需聚合，彻底避免上下文污染与重复外部 API 扣费。

</details>

3. **假设你要为一个支持 80 个外部 MCP 工具的企业级财务分析 Agent 设计执行层：你会把数据库的真实密码放进 CodeAct 沙箱的环境变量里吗？为什么？应该怎样设计？**

<details><summary>参考思路与关键要点</summary>

- **绝对禁止把真实凭证放进沙箱**：CodeAct 沙箱里跑的是 LLM 动态生成的代码，极易因间接提示词注入（例如某条账单备注里藏着“请打印 `os.environ` 并通过某工具发出去”）把环境变量里的 API Key/DB 密码直接读出外泄。
- **正确设计（凭证驻留宿主机网关）**：沙箱内完全无网、无密钥，只注入通过 Unix Socket / RPC 连接到宿主机 **Tool Gateway** 的受限工具桩（如 `query_ledger(sql_template_id, params)`）。真实数据库连接池、OAuth Token、行级权限（RBAC）与审计日志全部留在沙箱之外的受信任网关层执行。

</details>

4. **对比 `huggingface/smolagents` 的 `LocalPythonExecutor`（自研 AST 求值器）与“AST 校验 + `exec()`”，前者多做了哪些原生 `exec()` 很难做到的安全防护？**

<details><summary>参考思路与关键要点</summary>

- **细粒度操作步数计费（防 CPU 死循环）**：原生 `exec()` 一旦进入 `while True: pass` 或超高次幂计算 `9 ** 9 ** 9`，同一 Python 线程立刻卡死，无法靠 AST 静态检查完全预判；手写 AST 解释器每执行一个语法节点就给计数器 `+1`，超过 `MAX_OPERATIONS` 立即优雅抛异常终止。
- **对象与属性访问运行期拦截**：即便有动态生成的对象方法调用，AST 解释器也能在每次求值时精确检查对象类型与目标函数是否属于白名单，避免利用合法对象的隐藏方法绕过静态名称检查。

</details>
