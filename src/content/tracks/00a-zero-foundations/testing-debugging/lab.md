---
noteTitle: 动手实验代码
order: 1
---

# 单元测试、日志与排错 · 动手实验代码

## Lab · 单元测试、日志与排错 Kata (`testing-debugging`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **红灯/绿灯验证**：`python scripts/run-labs.py --node testing-debugging`
- **参考答案自检**：`python scripts/run-labs.py --node testing-debugging --mode solution --no-record`
- **故障演练观察**：`python scripts/run-labs.py --node testing-debugging --mode bugs`

## Kata 动手步骤

1. 先运行 `python scripts/run-labs.py --node testing-debugging`，确认初始状态为 **`[TODO]` 红灯**。
2. 打开 `exercise.py`，依次完成 4 个工程可观测性与可测试性核心组件：
   - `redact_secrets(text)`：用正则精准脱敏 `Bearer <token>`、`sk-<key>` 以及 `api_key=...`/`token=...`/`secret=...` 敏感凭证，保持正常日志字段不受误伤且多次调用幂等。
   - `JsonLogFormatter(logging.Formatter)`：输出紧凑单行 JSONL 日志（含 `ts`、`level`、`logger`、经脱敏的 `message`，以及可选 `request_id` 与 `error_type`）。
   - `parse_traceback_summary(tb_text)`：解析标准 Python `traceback.format_exc()` 文本，提取 `exception_type`、`exception_message`、外层到内层的全部 `frames` 列表以及最内层案发现场 `root_frame`。
   - `fetch_and_parse_json(fetcher, url)`：通过依赖注入接收 `fetcher` 回调，完成参数校验、JSON 反序列化与根对象为 `dict` 的契约校验，便于零网络确定性单元测试。
3. 运行测试直到 5/5 单元测试全绿！

## 分级提示（卡壳时再展开）

<details>
<summary>提示 1：redact_secrets 如何避免误伤正常文本且保证幂等？</summary>

- 用三条清晰正则顺序替换即可：
  1. `Bearer` 头：`re.compile(r"(?i)(Bearer\s+)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{6,}")` → `r"\1[REDACTED]"`
  2. `sk-` 风格密钥：`re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")` → `"[REDACTED]"`
  3. 键值对/URL 查询参数：`re.compile(r"(?i)\b(api_key|token|secret)(\s*[=:]\s*)(?!\[REDACTED\])([^\s,&\"';]+)")` → `r"\1\2[REDACTED]"`
- 加入负向前瞻 `(?!\[REDACTED\])` 可以确保对同一段文本调用两次 `redact_secrets` 结果完全一致！

</details>

<details>
<summary>提示 2：JsonLogFormatter 如何读取 extra 里的 request_id 与异常类型？</summary>

- 通过 `logging.Logger.info("...", extra={"request_id": "req-1"})` 传入的字段会直接挂在 `record` 属性上，用 `getattr(record, "request_id", None)` 安全读取；仅当非 `None` 时才写入 JSON 字典。
- 当调用 `logger.error("...", exc_info=True)` 时，`record.exc_info` 是一个三元组 `(exc_type, exc_val, exc_tb)`，若 `record.exc_info and record.exc_info[0]` 存在，则 `entry["error_type"] = record.exc_info[0].__name__`。
- `ts` 用 `datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()` 生成标准 UTC 时间戳。

</details>

<details>
<summary>提示 3：parse_traceback_summary 如何匹配堆栈帧与最后一行异常？</summary>

- 匹配每一帧的正则：`re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')`，将每个匹配转为 `{"file": m.group(1), "line": int(m.group(2)), "function": m.group(3).strip()}`。
- 过滤掉尾部空行后，最后一行就是异常摘要行（如 `ValueError: bad input` 或无冒号的 `RuntimeError`）：
  - 若包含 `:`，按第一个 `:` 拆出 `exception_type` 和 `exception_message`（去首尾空白）；
  - 否则整行为 `exception_type`，`exception_message = ""`。
- `root_frame` 即 `frames[-1] if frames else None`（最内层案发帧）。

</details>

## 故障演练 (`bugs.py`) 说明

运行 `python scripts/run-labs.py --node testing-debugging --mode bugs` 可直观对比两类经典调试灾难：
1. **Bug 1（静默吞异常 + 日志明文泄密）**：演示 `except Exception: pass` 与 `print(headers)` 如何掩盖故障并泄漏 `sk-...` 密钥，对比 `JsonLogFormatter` 自动脱敏 + 记录 `error_type` 与堆栈。
2. **Bug 2（硬编码外部状态导致 Flaky Test vs 依赖注入确定性测试）**：演示将时间/外部调用写死在函数里导致的随机红灯，对比通过注入确定性 `fetcher` 实现 100% 稳定单测。

## `exercise.py`

```python
"""Stage 0A · testing-debugging 红灯驱动 Kata 练习模板。

运行测试（初始应全部红灯 [TODO]）：
    python scripts/run-labs.py --node testing-debugging
"""

from __future__ import annotations

import logging
from typing import Any, Callable


def redact_secrets(text: str) -> str:
    """将日志文本中的敏感凭证统一脱敏为 `[REDACTED]`。

    至少需覆盖以下三类常见泄露模式（且多次调用应幂等、不误伤普通日志）：
    1. `Bearer <token>` -> `Bearer [REDACTED]`（不区分 Bearer 大小写）
    2. `sk-<8位及以上字母/数字/下划线/短横>` -> `[REDACTED]`
    3. `api_key=<val>` / `token=<val>` / `secret=<val>`（分隔符支持 `=` 或 `:`，不区分键名大小写）
       -> 保留键名与分隔符，仅将值替换为 `[REDACTED]`
    """
    # TODO(Kata): 用正则实现三类敏感凭证脱敏
    raise NotImplementedError("TODO(Kata): implement redact_secrets")


class JsonLogFormatter(logging.Formatter):
    """输出紧凑单行 JSON（JSONL）并自动执行密钥脱敏的日志格式化器。

    格式化结果必须是单行合法 JSON 字符串（不含换行符），包含以下键：
    - `"ts"`: str，UTC ISO-8601 时间戳
    - `"level"`: str（如 `"INFO"`, `"ERROR"`）
    - `"logger"`: str（`record.name`）
    - `"message"`: str（`record.getMessage()` 经过 `redact_secrets` 脱敏后的结果）
    - 可选 `"request_id"`: 若 `record` 带有非空 `request_id` 属性（通过 `extra={"request_id": ...}`），写入字符串
    - 可选 `"error_type"`: 若 `record.exc_info` 附带异常类型，写入其类名（如 `"ZeroDivisionError"`）
    """

    def format(self, record: logging.LogRecord) -> str:
        # TODO(Kata): 构造单行 JSON 日志并应用 redact_secrets 脱敏
        raise NotImplementedError("TODO(Kata): implement JsonLogFormatter.format")


def parse_traceback_summary(tb_text: str) -> dict[str, Any]:
    """解析标准 Python Traceback 字符串，提取异常摘要与从外到内的堆栈帧。

    返回字典必须包含以下 4 个键：
    - `"exception_type"`: str（如 `"ValueError"` 或 `"json.decoder.JSONDecodeError"`）
    - `"exception_message"`: str（冒号后的原因说明，若无则为空字符串）
    - `"frames"`: list[dict]，每帧格式 `{"file": str, "line": int, "function": str}`，按外层到内层排序
    - `"root_frame"`: dict | None，即最内层案发帧 `frames[-1]`（若无帧则为 None）

    若输入为空白文本或不含有效异常行，抛出 ValueError。
    """
    # TODO(Kata): 用正则解析 Traceback 中的 File/line/in 帧与最底行异常类型/消息
    raise NotImplementedError("TODO(Kata): implement parse_traceback_summary")


def fetch_and_parse_json(fetcher: Callable[[str], str], url: str) -> dict[str, Any]:
    """通过依赖注入调用 `fetcher(url)` 获取文本并校验解析为 JSON 字典对象。

    要求：
    1. 若 `url` 去除空白后为空字符串，抛出 ValueError。
    2. 调用 `raw = fetcher(url)`（若 `fetcher` 抛出网络等异常，直接向外传播）。
    3. 若返回内容非字符串、为空、不是合法 JSON，或解析结果不是 `dict`（例如是 JSON 数组 `[1, 2]`），
       均抛出 ValueError。
    4. 校验通过后返回解析得到的 `dict`。
    """
    # TODO(Kata): 实现参数校验、依赖注入调用与严格 JSON 字典解析
    raise NotImplementedError("TODO(Kata): implement fetch_and_parse_json")
```

## `test_correctness.py`

```python
"""Stage 0A · testing-debugging 自动化单元测试。"""

from __future__ import annotations

import importlib
import io
import json
import logging
import os
import traceback
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestTestingDebugging(unittest.TestCase):
    def test_redact_secrets_masks_all_patterns_and_is_idempotent(self) -> None:
        raw = (
            "POST /v1/chat?api_key=my_secret_999&model=qwen "
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
            "fallback=sk-proj-AbCdEf1234567890 token=tok_xyz789"
        )
        masked = mod.redact_secrets(raw)
        self.assertNotIn("my_secret_999", masked)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", masked)
        self.assertNotIn("sk-proj-AbCdEf1234567890", masked)
        self.assertNotIn("tok_xyz789", masked)
        self.assertIn("api_key=[REDACTED]", masked)
        self.assertIn("Bearer [REDACTED]", masked)
        self.assertIn("token=[REDACTED]", masked)
        self.assertIn("model=qwen", masked)
        # 幂等性：再次脱敏结果不变
        self.assertEqual(mod.redact_secrets(masked), masked)

        safe = "INFO latency_ms=14.2 tokens=256 status=200"
        self.assertEqual(mod.redact_secrets(safe), safe)

    def test_json_log_formatter_emits_redacted_jsonl_with_metadata(self) -> None:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(mod.JsonLogFormatter())

        logger = logging.getLogger("test.stage0a.jsonfmt")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.handlers = [handler]

        logger.info("Sending key sk-live-9988776655", extra={"request_id": "req-abc"})
        try:
            _ = 1 / 0
        except ZeroDivisionError:
            logger.error("Compute failed for Bearer supersecret_token_123", exc_info=True, extra={"request_id": "req-err"})

        lines = stream.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)

        first = json.loads(lines[0])
        self.assertEqual(first["level"], "INFO")
        self.assertEqual(first["logger"], "test.stage0a.jsonfmt")
        self.assertEqual(first["request_id"], "req-abc")
        self.assertNotIn("sk-live-9988776655", first["message"])
        self.assertIn("[REDACTED]", first["message"])
        self.assertNotIn("error_type", first)
        self.assertIn("T", first["ts"])

        second = json.loads(lines[1])
        self.assertEqual(second["level"], "ERROR")
        self.assertEqual(second["request_id"], "req-err")
        self.assertEqual(second["error_type"], "ZeroDivisionError")
        self.assertNotIn("supersecret_token_123", second["message"])

    def test_parse_traceback_summary_extracts_frames_and_root_cause(self) -> None:
        def level_two() -> None:
            raise KeyError("missing_model")

        def level_one() -> None:
            level_two()

        captured = ""
        try:
            level_one()
        except KeyError:
            captured = traceback.format_exc()

        summary = mod.parse_traceback_summary(captured)
        self.assertEqual(summary["exception_type"], "KeyError")
        self.assertIn("missing_model", summary["exception_message"])
        func_names = [f["function"] for f in summary["frames"]]
        self.assertIn("level_one", func_names)
        self.assertEqual(summary["root_frame"]["function"], "level_two")
        self.assertIsInstance(summary["root_frame"]["line"], int)

        with self.assertRaises(ValueError):
            mod.parse_traceback_summary("   ")

    def test_fetch_and_parse_json_with_dependency_injection(self) -> None:
        # 正常 dict 响应
        res = mod.fetch_and_parse_json(lambda u: f'{{"url": "{u}", "ok": true}}', "https://local/health")
        self.assertEqual(res, {"url": "https://local/health", "ok": True})

        # 非法 JSON 与非 dict JSON（列表）应抛 ValueError
        with self.assertRaises(ValueError):
            mod.fetch_and_parse_json(lambda _: "<html>502</html>", "https://local/api")
        with self.assertRaises(ValueError):
            mod.fetch_and_parse_json(lambda _: "[1, 2, 3]", "https://local/api")
        with self.assertRaises(ValueError):
            mod.fetch_and_parse_json(lambda _: "{}", "   ")

        # 上游网络异常必须原样向外传播，不能被静默吞掉
        def broken_network(_: str) -> str:
            raise TimeoutError("upstream timed out")

        with self.assertRaises(TimeoutError):
            mod.fetch_and_parse_json(broken_network, "https://local/timeout")

    def test_end_to_end_observable_error_pipeline(self) -> None:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(mod.JsonLogFormatter())
        logger = logging.getLogger("test.stage0a.e2e")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers = [handler]

        tb_text = ""
        try:
            mod.fetch_and_parse_json(lambda _: "not-json", "https://api.test/v1?api_key=topsecret123")
        except ValueError:
            tb_text = traceback.format_exc()
            logger.error("Request failed for url https://api.test/v1?api_key=topsecret123", exc_info=True)

        log_obj = json.loads(stream.getvalue().strip())
        self.assertEqual(log_obj["error_type"], "ValueError")
        self.assertNotIn("topsecret123", log_obj["message"])
        tb_summary = mod.parse_traceback_summary(tb_text)
        self.assertEqual(tb_summary["exception_type"], "ValueError")
        self.assertIsNotNone(tb_summary["root_frame"])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 0A · testing-debugging 真实生产故障演练（Fault-Injection Drill）。

运行方式：
    python scripts/run-labs.py --node testing-debugging --mode bugs
"""

from __future__ import annotations

import io
import json
import logging
import traceback

from solution import JsonLogFormatter, fetch_and_parse_json, parse_traceback_summary


def demo_bug_1_silent_swallow_and_secret_leak() -> None:
    print("=" * 68)
    print("[Bug 1] 裸 except: pass 静默吞错 + 明文打印 sk-... 密钥进日志")
    print("=" * 68)

    secret_url = "https://api.example.com/v1/chat?api_key=sk-prod-9988776655"
    bad_payload = "<html>502 Bad Gateway</html>"

    # 错误写法：直接明文打印 URL，并且 except Exception: pass 静默吞掉根因！
    leaked_line = f"[PRINT] requesting {secret_url}"
    bad_result = None
    try:
        bad_result = json.loads(bad_payload)
    except Exception:
        pass  # 灾难：线上静默返回 None，无任何告警线索！

    print(f"  [错误前] 明文日志泄露密钥: {leaked_line}")
    print(f"          静默吞错返回值:   {bad_result!r} (调用方完全不知道哪里炸了!)")

    # 修复写法：脱敏 JSONL 结构化日志 + 显式抛出并解析根因堆栈
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonLogFormatter())
    logger = logging.getLogger("demo.safe")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers = [handler]

    tb_summary = {}
    try:
        fetch_and_parse_json(lambda _: bad_payload, secret_url)
    except ValueError:
        logger.error(f"Upstream decode error for {secret_url}", exc_info=True, extra={"request_id": "req-502"})
        tb_summary = parse_traceback_summary(traceback.format_exc())

    print(f"  [修复后] 脱敏结构化 JSONL: {buf.getvalue().strip()}")
    print(
        f"          自动定位根因:     {tb_summary['exception_type']} @ "
        f"{tb_summary['root_frame']['function']}():L{tb_summary['root_frame']['line']}\n"
    )


def demo_bug_2_coupled_flaky_vs_dependency_injection() -> None:
    print("=" * 68)
    print("[Bug 2] 写死外部脆弱状态导致 Flaky Test vs 依赖注入 100% 确定性单测")
    print("=" * 68)

    # 模拟一个写死外部不稳定数据源的逻辑（偶发失败导致 CI 随机红灯）
    flaky_counter = {"n": 0}

    def unstable_external_source(_: str) -> str:
        flaky_counter["n"] += 1
        return '{"status":"ok"}' if flaky_counter["n"] % 2 == 1 else "503 Service Unavailable"

    flaky_outcomes = []
    for _ in range(4):
        try:
            fetch_and_parse_json(unstable_external_source, "https://flaky.upstream/status")
            flaky_outcomes.append("PASS")
        except ValueError:
            flaky_outcomes.append("FAIL")

    # 修复：测试时注入确定性 Fake，正常与异常分支各自 100% 稳定复现
    deterministic_ok = [
        fetch_and_parse_json(lambda _: '{"status":"ok"}', "https://mock/status")["status"]
        for _ in range(4)
    ]

    print(f"  [错误前] 强耦合不稳定上游 4 次运行结果: {flaky_outcomes} (随机红绿 Flaky!)")
    print(f"  [修复后] 依赖注入确定性 Fake 4 次结果:  {deterministic_ok} (毫秒级、零网络、100% 可复现!)")


if __name__ == "__main__":
    demo_bug_1_silent_swallow_and_secret_leak()
    demo_bug_2_coupled_flaky_vs_dependency_injection()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0A · testing-debugging 参考实现（纯 Python 标准库，零外部依赖）。"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from typing import Any, Callable

_BEARER_RE = re.compile(r"(?i)(Bearer\s+)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{6,}")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_KV_SECRET_RE = re.compile(r"(?i)\b(api_key|token|secret)(\s*[=:]\s*)(?!\[REDACTED\])([^\s,&\"';]+)")
_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')


def redact_secrets(text: str) -> str:
    """将日志文本中的敏感凭证统一脱敏为 `[REDACTED]`。"""
    masked = _BEARER_RE.sub(r"\1[REDACTED]", text)
    masked = _SK_KEY_RE.sub("[REDACTED]", masked)
    masked = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", masked)
    return masked


class JsonLogFormatter(logging.Formatter):
    """输出紧凑单行 JSON（JSONL）并自动执行密钥脱敏的日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        ts = dt.datetime.fromtimestamp(record.created, tz=dt.timezone.utc).isoformat()
        entry: dict[str, Any] = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        request_id = getattr(record, "request_id", None)
        if request_id is not None and str(request_id).strip():
            entry["request_id"] = str(request_id)
        if record.exc_info and record.exc_info[0] is not None:
            entry["error_type"] = record.exc_info[0].__name__
        return json.dumps(entry, ensure_ascii=False)


def parse_traceback_summary(tb_text: str) -> dict[str, Any]:
    """解析标准 Python Traceback 字符串，提取异常摘要与从外到内的堆栈帧。"""
    if not isinstance(tb_text, str) or not tb_text.strip():
        raise ValueError("Traceback text must be a non-empty string")

    lines = [line.rstrip("\r\n") for line in tb_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Traceback text contains no lines")

    frames: list[dict[str, Any]] = []
    for line in lines:
        match = _FRAME_RE.match(line)
        if match:
            frames.append(
                {
                    "file": match.group(1),
                    "line": int(match.group(2)),
                    "function": match.group(3).strip(),
                }
            )

    last_line = lines[-1].strip()
    if last_line.startswith("Traceback (most recent call last):") or _FRAME_RE.match(last_line):
        raise ValueError(f"Malformed traceback missing exception line: {last_line!r}")

    if ":" in last_line:
        exc_type, exc_msg = last_line.split(":", 1)
        exc_type = exc_type.strip()
        exc_msg = exc_msg.strip()
    else:
        exc_type = last_line
        exc_msg = ""

    if not exc_type or any(ch.isspace() for ch in exc_type):
        raise ValueError(f"Invalid exception type line: {last_line!r}")

    return {
        "exception_type": exc_type,
        "exception_message": exc_msg,
        "frames": frames,
        "root_frame": frames[-1] if frames else None,
    }


def fetch_and_parse_json(fetcher: Callable[[str], str], url: str) -> dict[str, Any]:
    """通过依赖注入调用 `fetcher(url)` 获取文本并校验解析为 JSON 字典对象。"""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")

    raw = fetcher(url)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Fetched response body must be a non-empty JSON string")

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON payload from {url}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object (dict), got {type(parsed).__name__}")
    return parsed
```

</details>
