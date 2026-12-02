---
id: testing-debugging
title: 单元测试、日志与排错
titleEn: Testing, Logging & Debug
stage: 硬件调试层
stageEn: Hardware & Testing
stageOrder: 3
order: 2
prereqs: [http-json-api, cpu-gpu-mental]
crossPrereqs: []
status: todo
deliverable: 实现密钥脱敏结构化 JSON 日志、Traceback 根因解析器与基于依赖注入的零网络单元测试
---

# 单元测试、日志与排错

> **章节定位**：新手与资深 AI/Agent 基础设施工程师之间最明显的分水岭，不是谁写代码更快，而是<strong>“出 Bug 之后谁能在 2 分钟内精准定位并保证永不复发”</strong>。本节带你彻底告别到处插 `print("here 1")`、裸 `except: pass` 吞报错以及把密钥明文打进日志的坏习惯，建立 **TDD 红绿重构 + 结构化脱敏日志 + Traceback 根因解剖** 的现代工程调试闭环。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

### 生活类比：汽车防撞试验、飞机黑匣子与事故现场勘查

- **单元测试 + 依赖注入（Unit Test + DI）就像“汽车碰撞测试台”**：你不需要每次改完刹车片都真开上高速公路撞一辆真车（调真实付费大模型 API 跑测试）；把“真实发动机/网络请求”抽成一个可插拔接口，测试时插上**模拟假件（Fake/Mock）**，0.01 秒就能免费、可复现地验证上百种边界故障（超时、限流、乱码 JSON）！
- **结构化日志（JSONL Logging）就像“飞机黑匣子”**：散落在终端里的 `print("出错了", x)` 就像几张被风吹散的草稿纸——没时间、没级别、分不清哪条请求；结构化 JSON 日志每行自带 `ts`（时间戳）、`level`（级别）、`request_id`（追踪号），还自动把 `sk-xxx` 密钥打码成 `[REDACTED]`，方便机器检索与排障。
- **读 Traceback（异常堆栈）要“从下往上看”**：Python 报错吐出一长串红字时，新手常被顶部吓懵；其实**最底下一行**写着“犯了什么罪（异常类型 + 原因）”，**最靠近底部的那条自己写的代码文件与行号（Root Frame）** 才是案发第一现场！

### 极简可跑玩具（17 行纯 Python 体验依赖注入零网测 + 从下往上读堆栈）

```python
import json, traceback

# 1. 可测试设计：把外部网络请求作为参数注入，测试时传入假函数（零网络、零费用、100% 确定性）
def load_model_name(fetcher, url: str) -> str:
    return json.loads(fetcher(url))["model"]

fake_http = lambda url: '{"model": "qwen2.5-7b"}'
assert load_model_name(fake_http, "https://api.example/meta") == "qwen2.5-7b"
print("1. 依赖注入测试 PASS（零网络，毫秒级复现）!")

# 2. 故意触发一个嵌套调用异常，演示如何定位根因（最底行）
def inner(): return 1 / 0
def outer(): return inner()
try:
    outer()
except ZeroDivisionError:
    lines = [l for l in traceback.format_exc().strip().splitlines()]
    print("2. 报错根因行（倒数第 1 行）:", lines[-1])
    print("   案发帧位置（倒数第 3 行）:", lines[-3].strip())
```

### 记住这 3 个词

1. **AAA 与红绿重构（Arrange-Act-Assert / TDD）**：先写一个会失败的测试（红灯）锁定预期行为，再写最小实现跑通（绿灯），最后安心重构——这正是本学习系统所有 `labs/` 遵循的铁律。
2. **结构化与脱敏（Structured & Redacted Logs）**：生产代码禁用裸 `print()`，一律使用 `logging` 输出带 `request_id` 的 JSONL 日志，并在格式化器统一脱敏密钥。
3. **自底向上排错（Bottom-Up Traceback + 最小复现）**：先看异常类型与最内层帧，切忌靠“猜”乱改 5 个地方；用**二分法隔离**构造 10 行最小复现脚本（MRE），Bug 无处遁形。

---

## 1. 为什么必须解决它？（第一性原理与真实痛点）

在 Agent 与推理系统逐渐变复杂之后，缺乏测试、日志和排错方法论会立刻引发 4 类灾难：

1. **改一处坏三处，全靠人工肉眼点一遍**：每次修改上下文拼接或工具解析逻辑后，没有自动化单元测试兜底，直到上线后用户反馈“流式输出漏最后一个字”或“空消息崩溃”才发现回归（Regression）。
2. **脆弱测试（Flaky Tests）拖垮开发信心**：测试里直接请求真实 OpenAI API 或强依赖当前系统时间/随机数，今天网络抖动挂一次、明天 API 限流挂一次，久而久之团队直接无视红灯。
3. **黑盒“静默吞错”与密钥泄漏**：为了“不让程序报错退出”写出 `except Exception: pass`，结果 Agent 默默返回空答案却找不到任何痕迹；或者用 `print(headers)` 调试完忘记删，把 `Authorization: Bearer sk-...` 原封不动打进了日志采集平台，造成高危安全事故。
4. **面对长堆栈盲目改代码（Shotgun Debugging）**：看到 30 行 Traceback 不读最底部的根因帧和局部状态，复制粘贴报错到处乱试，不仅修不好 Bug，反而引入更多新 Bug。

```mermaid
flowchart LR
    BUG["发现需求 / 线上故障"] -->|"1. 写最小复现用例 (红灯)"| TEST["确定性单元测试<br/>(依赖注入 Fake/Mock)"]
    TEST -->|"2. 定位根因 (自底向上读 Traceback / pdb)"| FIX["最小化精准修复"]
    FIX -->|"3. 复跑全量测试 (绿灯)"| GREEN["防回归安全网"]
    GREEN -->|"4. 线上可观测性"| LOG["脱敏 JSONL 结构化日志<br/>(ts / level / request_id / error_type)"]
    LOG -.->|"异常告警与链路关联"| BUG
```

---

## 2. 核心原理深挖

### 2.1 单元测试第一性原理：AAA 模式、测试金字塔与依赖注入

好的单元测试必须同时满足 **F.I.R.S.T** 原则：Fast（毫秒级）、Isolated（互不干扰）、Repeatable（跑一万次结果一致）、Self-Validating（自动红绿，不靠人眼看 `print`）、Timely（与实现同步编写）。

每个测试函数都遵循清晰的 **AAA 三段式结构**：
1. **Arrange（准备）**：构造输入数据与确定性假依赖（Fake/Stub）；
2. **Act（执行）**：调用被测目标函数或类方法；
3. **Assert（断言）**：验证返回值、状态变更或是否精确抛出预期异常（`assertRaises`）。

**如何让“调用网络/大模型/磁盘/时钟”的代码变得 100% 可测？**
答案是 **依赖注入（Dependency Injection, DI）**——不要把 `urllib.request.urlopen` 或 `openai.OpenAI()` 写死在函数体内，而是把它作为参数（或协议对象 `Callable[[str], str]`）传进来：
- 生产环境传入真实 HTTP 客户端；
- 单元测试传入一行 `lambda url: '{"ok": true}'` 或专门模拟 429/乱码/超时的假函数，彻底消灭网络抖动与 Token 账单！

### 2.2 生产级日志规范：为什么必须用 `logging` + JSONL + 密钥脱敏？

| 日志级别 | 数值 | 使用边界（什么时候打？） | 典型 AI / Agent 例子 |
| :--- | :---: | :--- | :--- |
| **`DEBUG`** | 10 | 详细内部状态（仅排查时开启） | 单条 SSE 原始分片内容、缓存 Key 命中详情 |
| **`INFO`** | 20 | 关键业务生命周期里程碑 | 请求入队、模型首字返回（TTFT）、单轮 Agent 完成及 Token 用量 |
| **`WARNING`** | 30 | 异常但已自动降级/重试恢复 | 触发 `429` 准备第 2 次退避重试、上下文接近上限触发摘要压缩 |
| **`ERROR`** | 40 | 单条请求/工具失败，但进程继续运行 | 重试耗尽仍 503、工具返回非法 JSON 无法解析（**必附 `exc_info=True`**） |
| **`CRITICAL`** | 50 | 进程级不可恢复故障，即将退出 | 配置文件完全损坏、GPU 显存初始化失败 |

**三条线上日志铁律**：
1. **默认走 `stderr`，绝不污染 `stdout`**（尤其是 CLI 管道工具与 MCP Server）；
2. **结构化 JSON Lines（每条日志一行合法 JSON）**：字段统一包含 `ts`（UTC ISO-8601）、`level`、`logger`、`message`、`request_id`（串联同一请求的跨模块全链路）、`error_type`；
3. **统一脱敏拦截（Redaction at Formatter）**：绝不指望每个开发者手工给密钥打码，而是在 `logging.Formatter` 出口层用正则统一把 `sk-...`、`Bearer ...`、`api_key=...`、`token=...` 替换为 `[REDACTED]`！

### 2.3 Traceback 堆栈解剖与系统化 4 步排错法

一段标准 Python Traceback 的结构永远是固定的（从外层调用者到内层案发点）：

```text
Traceback (most recent call last):
  File "app.py", line 42, in handle_request      <-- 入口帧（外层调用者）
    result = parse_llm_output(raw_text)
  File "parser.py", line 18, in parse_llm_output <-- 中间调用帧
    return json.loads(raw_text)
  File ".../json/decoder.py", line 354, in raw_decode  <-- 标准库内部帧
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)  <-- 根因异常 + 详细消息
```

**高效排错 4 步法**：
1. **读懂症状（自底向上）**：先看最后一行异常类型与消息（这里是 `JSONDecodeError` 且位置在 `char 0` → 输入大概率是空字符串或 HTML 错误页），再往上找**最后一条属于你自己项目代码的文件与行号**（`parser.py:18`）。
2. **提出可证伪假设**：不要瞎改代码！写下假设：“我怀疑上游返回了空 body 或 502 HTML 而非 JSON”。
3. **断点/观测验证**：用 `breakpoint()`（内置 `pdb` 交互调试器：常用 `n` 单步、`s` 步入、`p expr` 打印变量、`bt` 看调用栈、`c` 继续）或临时日志验证变量真值。
4. **写回归测试再修复**：先把能稳定复现该 Bug 的输入固化成一条新单元测试（红灯），再修代码变绿，保证同一个坑全团队永远只踩一次！

---

## 3. 工程实战与最小可运行代码

下面这段零外部依赖的 Python 脚本把本节三大核心能力——**自动脱敏的 JSONL 结构化日志器 + `request_id` 关联 + Traceback 根因自动提取**——整合成一个可直接拷贝进自己项目的微缩可观测性模块。保存为 `logging_debug_demo.py` 运行：

```python
"""零依赖结构化脱敏 JSONL 日志与 Traceback 根因解析演示。"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import sys
import traceback

_BEARER_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


def redact(text: str) -> str:
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    return _SK_RE.sub("[REDACTED]", text)


class SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": dt.datetime.fromtimestamp(record.created, tz=dt.timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        if hasattr(record, "request_id"):
            payload["request_id"] = record.request_id
        if record.exc_info and record.exc_info[0]:
            payload["error_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False)


def main() -> None:
    logger = logging.getLogger("agent.gateway")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(SafeJsonFormatter())
    logger.handlers = [handler]

    logger.info("Calling upstream with header Authorization: Bearer sk-prod-supersecret999",
                extra={"request_id": "req-001"})
    try:
        json.loads("<html>502 Bad Gateway</html>")
    except Exception:
        logger.error("Failed to decode model JSON response", exc_info=True, extra={"request_id": "req-001"})
        tb_lines = traceback.format_exc().strip().splitlines()
        print("Root cause line:", tb_lines[-1])


if __name__ == "__main__":
    main()
```

---

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 ***Python Testing with pytest***（Brian Okken）、**`pytest-dev/pytest` 核心源码**、**Python 官方 `logging` 设计（PEP 282）** 以及 **Google SRE Book（Monitoring & Postmortem）** 放在同一坐标系里看，高可靠软件系统的根基是 **“把隐式假设变成自动化断言，把黑盒运行变成结构化可检索证据”**：

1. **`pytest-dev/pytest` 为什么比原生 `unittest` 更受现代 Python 工程喜爱？**：
   - 虽然本仓库 Tier 0 Lab 为保持零外部依赖使用标准库 `unittest`，但在实际工程中 `pytest` 已成事实标准。其核心魔法在 `_pytest/assertion/rewrite.py`——它在导入测试文件时通过 **AST 字节码重写**，把普通的 `assert a == b` 自动改写为带详尽左右值 Diff 展示的诊断报告，让你零样板代码就能享受极致失败可读性。
   - `@pytest.fixture` 与 `monkeypatch` 则是依赖注入的声明式升级：把临时目录（`tmp_path`）、假环境变量（`monkeypatch.setenv`）、Mock 服务优雅注入测试函数，并在 `yield` 之后自动回收清理。
2. **PEP 282 (`Lib/logging`) 的职责解耦架构**：
   - Python 标准库日志把整个链路拆成 4 个正交组件：**`Logger`（记录入口与层级树）→ `Filter`（过滤/注入上下文）→ `Handler`（决定写到 `stderr`、轮转文件还是远端采集）→ `Formatter`（决定输出纯文本还是脱敏 JSON）**。
   - 记住一个常见陷阱：库代码只应调用 `logging.getLogger(__name__)` 而不应随意调用 `logging.basicConfig()` 或强加 Handler，把输出去向的配置权留给最顶层的应用入口。
3. **Google SRE Book（可观测性与无指责复盘）**：
   - 日志只是三支柱（Logs / Metrics / Traces）之一；给每条日志带上贯穿全链路的 `request_id`（在分布式系统里演化为 OpenTelemetry `trace_id` + `span_id`），正是把本地调试能力无缝延伸到分布式 Agent 与推理集群的桥梁。

### 4.2 Stage 0A 收官与下游总衔接

恭喜你走到 Stage 0A 的最后一个节点！打通这里之后，你已经集齐了进入 AI Infra × Agent Infra 主干世界的全套工程地基：
- **想要手写大模型原理（推荐零算法基础同学先走）**：进入 `00b-llm-from-scratch`，用你刚练熟的 Python 工程语法、浮点显存账本与单元测试思维，从零写通分词、Attention 与微型 GPT！
- **进入 `00-foundations` 系统共同基础**：本节的日志、测试与并发隔离将在 [python-asyncio](/notes/00-foundations/python-asyncio/) 和 [network-sse-rpc](/notes/00-foundations/network-sse-rpc/) 实战落地；
- **直通阶段 2 可观测与评测门禁**：本节的 JSONL 结构化日志 + `request_id` + 确定性依赖注入测试，正是 [otel-tracing](/notes/02-agent-infra-advanced/otel-tracing/)、[trajectory-replay](/notes/02-agent-infra-advanced/trajectory-replay/) 与 [eval-harness-ci](/notes/02-agent-infra-advanced/eval-harness-ci/) 的直接原型！

### 4.3 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| **实战经典** | Brian Okken *Python Testing with pytest* (2nd Ed) | AAA 模式、Fixture 依赖注入、`monkeypatch` 与参数化边界测试 | [pythontest.com](https://pythontest.com/) |
| **标杆源码** | `pytest-dev/pytest` (`_pytest/assertion/rewrite.py`) | AST 断言重写、Fixture 作用域生命周期与插件钩子 | [github.com/pytest-dev/pytest](https://github.com/pytest-dev/pytest) |
| **官方指南** | Python Logging HOWTO & PEP 282 | Logger/Handler/Formatter/Filter 四层解耦与 `exc_info` 堆栈记录 | [docs.python.org/3/howto/logging.html](https://docs.python.org/3/howto/logging.html) |
| **工程圣经** | *Site Reliability Engineering* (Google SRE Book) | 结构化日志、关联追踪 ID、最小复现排错与防回归文化 | [sre.google/sre-book](https://sre.google/sre-book/table-of-contents/) |

---

## 5. 知识掌握清单
- [ ] 掌握红灯驱动（TDD）与 AAA（Arrange-Act-Assert）结构，能为关键逻辑与异常边界写出毫秒级确定性单元测试
- [ ] 能用依赖注入（传入 Fake/Mock 函数或对象）解耦网络/时间/大模型 API，彻底消除 Flaky Test 与测试 Token 费用
- [ ] 能说清 `DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL` 五个日志级别的使用边界，并坚持日志走 `stderr` 而非裸 `print()`
- [ ] 能编写自定义 `logging.Formatter` 输出单行 JSONL 结构化日志，并关联 `request_id` 与 `error_type`
- [ ] 养成在日志出口统一脱敏 `sk-...`、`Bearer ...`、`api_key=...` 等敏感凭证的安全习惯
- [ ] 能熟练自底向上拆解 Python Traceback，快速定位 `root_frame`（最内层案发帧）并配合 `breakpoint()` / `pdb` 验证假设

---

## 6. 红灯驱动动手 Kata
本节点配备一套 **Tier 0 纯 Python 标准库红灯驱动 Kata**，带你亲手打造 4 个可直接复用于生产工程的调试与测试核心组件（密钥脱敏器、JSONL 日志格式化器、Traceback 根因解析器、依赖注入式 JSON 拉取器）：

1. **启动红灯（初始应为 `[TODO]`）**：
   ```bash
   python scripts/run-labs.py --node testing-debugging
   ```
2. **先跑故障演练，观察“裸 `except: pass` 静默吞错 + 明文泄密”与“硬编码外部依赖导致测试不可复现”**：
   ```bash
   python scripts/run-labs.py --node testing-debugging --mode bugs
   ```
3. **编辑 [`labs/exercise.py`](./labs/exercise.py)**，对照 [`labs/README.md`](./labs/README.md) 里的分级提示逐一补全 `# TODO(Kata)`，直到 5/5 单元测试全绿：
   ```bash
   python scripts/run-labs.py --node testing-debugging
   ```
4. **整阶段一键终检（验证 Stage 0A 全部 6 个节点通关）**：
   ```bash
   python scripts/run-labs.py --stage 00a-zero-foundations --mode solution --no-record
   ```

---

## 7. 过关自检题（含折叠参考要点）

1. **为什么工程规范强烈禁止在业务和基础设施代码里写 `except Exception: pass` 或用 `print()` 代替 `logging`？**

<details>
<summary>参考思路与关键要点</summary>

- `except Exception: pass` 会把本该立刻暴露的 Bug 变成**静默错误（Silent Failure）**——上游继续拿着残缺或空数据往下算，导致问题在十层调用之后才以毫不相干的症状爆发，排障成本暴涨 10 倍。即使决定降级忽略，也必须至少记录带 `exc_info=True` 的 `WARNING`/`ERROR` 日志。
- `print()` 没有严重级别过滤、没有时间戳和模块名、默认写往 `stdout`（会直接破坏 CLI 管道和 MCP stdio 协议），也无法按配置自动重定向到文件或结构化 JSONL 采集系统。

</details>

2. **假设你写了一个函数要调用大模型 API 并解析返回的 JSON。直接写单元测试去请求真实云端 API 有哪三大致命缺点？如何用依赖注入解决？**

<details>
<summary>参考思路与关键要点</summary>

- **三大缺点**：(1) **慢且贵**（每次跑 CI 都要花真实网络等待时间与 API Token 账单）；(2) **不确定（Flaky）**（网络抖动、429 限流或模型输出微调都会让测试随机红灯）；(3) **无法覆盖故障分支**（你很难随时命令 OpenAI 服务器给你返回一个 502 乱码 HTML 或半截断 JSON）。
- **依赖注入解法**：将底层网络请求封装为可传入参数（如 `fetcher: Callable[[str], str]`）；生产调用传入真实 HTTP 客户端，单元测试传入内存中的假函数（Fake），1 毫秒内即可确定性演练正常响应、空串、乱码 JSON、类型错误与网络超时等所有分支。

</details>

3. **为什么密钥脱敏（Redaction）应该做在 `logging.Formatter`（日志格式化出口）层，而不是靠程序员在每次写 `logger.info(...)` 时手动拼接脱敏？**

<details>
<summary>参考思路与关键要点</summary>

- 靠人工自觉在数百处 `logger.info(...)` 调用点逐一手工脱敏**必然有漏网之鱼**——尤其是第三方库抛出的异常消息（如带 `?api_key=...` 的 URL 或完整请求头字典）会经由 `logger.error(..., exc_info=True)` 意外进入日志流。
- 在统一的 `Formatter` 出口层执行正则脱敏相当于设立了一道**强制安全闸门（Defense-in-Depth）**，无论哪条日志、哪个子模块或哪条异常消息，只要经过该 Handler 都会在落盘/上报前被自动打码。

</details>

4. **拿到一段 25 行的 Python Traceback 报错信息时，正确的阅读顺序是什么？其中最关键的两处信息在哪里？**

<details>
<summary>参考思路与关键要点</summary>

- 正确顺序是 **自底向上（Bottom-Up）**：
  1. **最底部的最后一行**：直接给出根因的**异常类型（如 `KeyError`、`JSONDecodeError`）与具体报错消息**；
  2. **从下往上数第一条属于你自己项目源码的 `File "...", line N, in func`（Root Frame）**：它指明了直接触发异常的业务代码现场（再往上的帧则是调用链上下文，帮你弄清“是谁以什么参数走到这里的”）。

</details>
