---
noteTitle: 动手实验代码
order: 1
---

# 终端、Git 与 Python 环境 · 动手实验代码

## Lab · 终端、Git 与 Python 环境诊断 Kata (`shell-git-uv`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，零外部依赖）
- **红灯/绿灯验证**：`python scripts/run-labs.py --node shell-git-uv`
- **参考答案自检**：`python scripts/run-labs.py --node shell-git-uv --mode solution --no-record`
- **故障演练观察**：`python scripts/run-labs.py --node shell-git-uv --mode bugs`

## Kata 动手步骤

1. 先执行 `python scripts/run-labs.py --node shell-git-uv`，确认当前为 **`[TODO]` 红灯**（`NotImplementedError`）。
2. 打开 `exercise.py`，依次实现以下 4 个零依赖工程函数：
   - `parse_dotenv(text)`：安全解析 `.env` 配置文件（支持注释、`export ` 前缀、引号包裹与行尾注释，拒绝缺 `=` 的非法行）。
   - `resolve_executable(cmd, path_env, existing_files, sep=":")`：模拟 Shell 的 `$PATH` 从左到右查找与路径遮蔽机制。
   - `check_lockfile_drift(declared, locked)`：对比 `pyproject.toml` 声明的版本约束（`==`, `>=`, `<`, `~=`）与 `uv.lock` 锁定版本，识别缺失、冗余与冲突依赖。
   - `build_commit_graph_ancestry(commits, head)`：在 Git Commit DAG 中从 `HEAD` 出发做去重 BFS 祖先遍历，正确处理 Merge Commit 与菱形分叉。
3. 每完成一个函数就运行一次 `python scripts/run-labs.py --node shell-git-uv`，直到 5/5 测试全绿！

## 分级提示（卡壳时再展开）

<details>
<summary>提示 1：parse_dotenv 如何区分引号内的 # 和行尾注释 #？</summary>

- 先去掉整行首尾空白，跳过空行和以 `#` 开头的整行注释；若有 `export ` 前缀则剥掉。
- 用 `line.split("=", 1)` 只按**第一个 `=`** 拆分（因为 API Token 或 Base64 值里本身可能包含 `=`！）。
- 如果值以单引号 `'` 或双引号 `"` 开头，找到对应的结束引号即可，引号内部的 `#` 属于值本身，绝不能截断；未加引号的值遇到 `#`（通常是空白后的 `#` 或首个 `#`）才截断注释。

</details>

<details>
<summary>提示 2：check_lockfile_drift 如何比较语义化版本号？</summary>

- 切忌直接拿字符串比大小！因为字符串比较里 `"1.10.0" < "1.2.0"` 是错的。
- 写一个小辅助函数 `_parse_ver(v: str) -> tuple[int, ...]`，按 `.` 切分转成整型元组 `(1, 10, 0)` 再比较；对于兼容发布符 `~=1.4.2`，按 PEP 440 规则等价于 `>= (1, 4, 2)` 且 `< (1, 5, 0)`（若是两位 `~=1.4` 则等价于 `>= (1, 4)` 且 `< (2, 0)`）。

</details>

<details>
<summary>提示 3：build_commit_graph_ancestry 如何处理合并提交带来的重复祖先？</summary>

- 使用 `collections.deque([head])` 与 `visited: set[str] = {head}`。
- 每次 `popleft()` 加入结果列表 `order`，遍历 `commits.get(curr, [])` 中的每个父节点 `parent`：如果 `parent not in visited`，立刻标记 `visited.add(parent)` 并 `append` 到队列尾部。
- 如果 `head` 不在 `commits` 字典中，应显式抛出 `KeyError`。

</details>

## 故障演练 (`bugs.py`) 说明

运行 `python scripts/run-labs.py --node shell-git-uv --mode bugs` 可观察两个真实新手/生产事故的修复前后对比：
1. **Bug 1（PATH 遮蔽陷阱）**：系统全局 `/usr/bin/python` 排在 `.venv/bin` 前面导致安装好的包全部 `ModuleNotFoundError`。
2. **Bug 2（朴素 `.env` 解析吞掉引号与注释）**：直接 `line.split("=")` 导致发往 OpenAI 的 `Authorization` Header 携带多余双引号和注释字符，稳定触发 `401 Unauthorized`。

## `exercise.py`

```python
"""Stage 0A · shell-git-uv 红灯驱动 Kata 练习模板。

运行测试（初始应全部红灯 [TODO]）：
    python scripts/run-labs.py --node shell-git-uv
"""

from __future__ import annotations


def parse_dotenv(text: str) -> dict[str, str]:
    """解析标准 .env 配置文本为字典。

    规则：
    1. 忽略空行与以 `#` 开头的注释行。
    2. 支持可选的 `export ` 前缀（例如 `export API_KEY=abc`）。
    3. 仅按第一个 `=` 拆分键值（值中可包含 `=`）；若非空非注释行缺少 `=` 或键为空，抛出 ValueError。
    4. 若值被成对单引号 `'...'` 或双引号 `"..."` 包裹，剥离外层引号，且保留引号内部的 `#`（引号后的 `# ...` 视为行尾注释忽略）。
    5. 若值未被引号包裹，剔除 `#` 及之后的行尾注释并去除首尾空白。
    """
    # TODO(Kata): 实现健壮的 .env 解析逻辑
    raise NotImplementedError("TODO(Kata): implement parse_dotenv")


def resolve_executable(
    cmd: str,
    path_env: str,
    existing_files: set[str],
    sep: str = ":",
) -> str | None:
    """模拟操作系统 Shell 按 PATH 环境变量查找可执行文件。

    规则：
    1. 所有路径统一以 `/` 规范化比较（去除目录末尾多余 `/`）。
    2. 如果 `cmd` 本身包含 `/`（已是显式路径），直接检查规范化后的 `cmd` 是否在 `existing_files` 中。
    3. 否则按 `sep` 拆分 `path_env`，跳过空段，依次检查 `<dir>/<cmd>`，返回第一个命中的路径。
    4. 全部未命中则返回 None。
    """
    # TODO(Kata): 按 PATH 从左到右查找首个存在的可执行文件路径
    raise NotImplementedError("TODO(Kata): implement resolve_executable")


def check_lockfile_drift(
    declared: dict[str, str],
    locked: dict[str, str],
) -> dict[str, list[str]]:
    """对比 pyproject.toml 声明的依赖约束与 uv.lock 锁定的精确版本。

    参数：
        declared: 形如 `{"httpx": ">=0.27.0", "pydantic": "~=2.6.0", "uvicorn": "==0.30.1"}`。
                  支持逗号组合约束（如 `">=1.2.0,<2.0.0"`），支持运算符 `==`, `>=`, `<=`, `>`, `<`, `~=`。
        locked:   形如 `{"httpx": "0.27.2", "pydantic": "2.7.0", "anyio": "4.3.0"}`。

    返回：
        包含三个已按字母排序的列表的字典：
        - `"missing"`: declared 中存在但 locked 中缺失的包名
        - `"extra"`: locked 中存在但 declared 中未声明的包名（如传递依赖或残留包）
        - `"incompatible"`: 两边都存在，但 locked 版本不满足 declared 约束的包名
    """
    # TODO(Kata): 实现语义化版本号解析与约束校验，注意 "1.10.0" > "1.2.0"
    raise NotImplementedError("TODO(Kata): implement check_lockfile_drift")


def build_commit_graph_ancestry(
    commits: dict[str, list[str]],
    head: str,
) -> list[str]:
    """从 HEAD 出发遍历 Git Commit DAG，返回所有可达提交的去重 BFS 序列。

    参数：
        commits: `{commit_sha: [parent_sha, ...]}`，合并提交有 2 个父节点，根提交为 `[]`。
        head:    起始 Commit SHA；若 `head` 不在 `commits` 中，抛出 KeyError。

    返回：
        以 `head` 为首元素、按广度优先（BFS）顺序发现且不重复的可达 Commit SHA 列表。
    """
    # TODO(Kata): 使用队列与 visited 集合实现 Git Commit DAG 祖先遍历
    raise NotImplementedError("TODO(Kata): implement build_commit_graph_ancestry")
```

## `test_correctness.py`

```python
"""Stage 0A · shell-git-uv 自动化单元测试。"""

from __future__ import annotations

import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))


class TestShellGitUv(unittest.TestCase):
    def test_parse_dotenv_handles_quotes_comments_and_export(self) -> None:
        raw = """
        # Top comment
        export OPENAI_API_KEY="sk-test-abc=123#notcomment" # inline comment after quote
        MODEL_NAME = gpt-4o-mini   # trailing comment
        RAW_SINGLE='hello # world'
        BASE_URL=https://api.example.com/v1?a=1&b=2
        """
        parsed = mod.parse_dotenv(raw)
        self.assertEqual(parsed["OPENAI_API_KEY"], "sk-test-abc=123#notcomment")
        self.assertEqual(parsed["MODEL_NAME"], "gpt-4o-mini")
        self.assertEqual(parsed["RAW_SINGLE"], "hello # world")
        self.assertEqual(parsed["BASE_URL"], "https://api.example.com/v1?a=1&b=2")

    def test_parse_dotenv_rejects_malformed_lines(self) -> None:
        with self.assertRaises(ValueError):
            mod.parse_dotenv("INVALID_LINE_NO_EQUALS")
        with self.assertRaises(ValueError):
            mod.parse_dotenv("=missing_key")

    def test_resolve_executable_respects_path_order_and_shadowing(self) -> None:
        fs = {
            "/usr/bin/python",
            "/project/.venv/bin/python",
            "/usr/local/bin/uv",
        }
        # System path first -> shadowed by system python
        self.assertEqual(
            mod.resolve_executable("python", "/usr/bin:/project/.venv/bin", fs),
            "/usr/bin/python",
        )
        # Venv path first -> resolves to project venv
        self.assertEqual(
            mod.resolve_executable("python", ":/project/.venv/bin/:/usr/bin", fs),
            "/project/.venv/bin/python",
        )
        # Direct explicit path & missing binary
        self.assertEqual(
            mod.resolve_executable("/usr/local/bin/uv", "/usr/bin", fs),
            "/usr/local/bin/uv",
        )
        self.assertIsNone(mod.resolve_executable("nonexistent", "/usr/bin:/usr/local/bin", fs))

    def test_check_lockfile_drift_semver_and_constraints(self) -> None:
        declared = {
            "httpx": ">=0.27.0,<1.0.0",
            "pydantic": "~=2.6.0",
            "numpy": ">=1.2.0",
            "uvicorn": "==0.30.1",
            "pytest": ">=8.0.0",
        }
        locked = {
            "httpx": "0.28.1",      # ok
            "pydantic": "2.7.0",    # incompatible with ~=2.6.0 (needs <2.7.0)
            "numpy": "1.10.0",      # ok (1.10.0 > 1.2.0; string compare bug fails here!)
            "uvicorn": "0.30.0",    # incompatible with ==0.30.1
            "anyio": "4.4.0",       # extra transitive dep
        }
        report = mod.check_lockfile_drift(declared, locked)
        self.assertEqual(report["missing"], ["pytest"])
        self.assertEqual(report["extra"], ["anyio"])
        self.assertEqual(report["incompatible"], ["pydantic", "uvicorn"])

    def test_build_commit_graph_ancestry_with_merge_and_diamond(self) -> None:
        #   c0
        #  /  \
        # c1  c2
        #  \  /
        #   c3 (merge) -> c4 (HEAD), plus unreachable branch c9
        commits = {
            "c0": [],
            "c1": ["c0"],
            "c2": ["c0"],
            "c3": ["c1", "c2"],
            "c4": ["c3"],
            "c9": ["c0"],
        }
        ancestry = mod.build_commit_graph_ancestry(commits, "c4")
        self.assertEqual(ancestry, ["c4", "c3", "c1", "c2", "c0"])
        self.assertNotIn("c9", ancestry)

        with self.assertRaises(KeyError):
            mod.build_commit_graph_ancestry(commits, "deadbeef")


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Stage 0A · shell-git-uv 真实生产故障演练（Fault-Injection Drill）。

运行方式：
    python scripts/run-labs.py --node shell-git-uv --mode bugs
"""

from __future__ import annotations

from solution import parse_dotenv, resolve_executable


def demo_bug_1_path_shadowing() -> None:
    print("=" * 68)
    print("[Bug 1] PATH 顺序遮蔽：装了包却始终 ModuleNotFoundError")
    print("=" * 68)
    fs = {"/usr/bin/python", "/work/agent/.venv/bin/python"}
    installed_packages = {
        "/usr/bin/python": {"pip"},
        "/work/agent/.venv/bin/python": {"pip", "httpx", "pydantic"},
    }

    bad_path = "/usr/bin:/work/agent/.venv/bin"
    good_path = "/work/agent/.venv/bin:/usr/bin"

    bad_py = resolve_executable("python", bad_path, fs)
    good_py = resolve_executable("python", good_path, fs)

    print(f"  [错误前] 未激活 .venv，PATH={bad_path}")
    print(f"          命中解释器: {bad_py} -> 已安装包={sorted(installed_packages[bad_py])}")
    print("          结果: import httpx -> ModuleNotFoundError!")
    print(f"  [修复后] 激活 .venv 或用 uv run，PATH={good_path}")
    print(f"          命中解释器: {good_py} -> 已安装包={sorted(installed_packages[good_py])}")
    print("          结果: import httpx -> OK!\n")


def demo_bug_2_naive_dotenv_parsing() -> None:
    print("=" * 68)
    print("[Bug 2] 朴素 .env 解析把引号与行尾注释吞进 API Key -> 401 鉴权失败")
    print("=" * 68)
    dotenv_text = 'export OPENAI_API_KEY="sk-live-987654321" # production key\n'
    expected_key = "sk-live-987654321"

    # 错误写法：直接 split("=") 既没剥 export 也没剥引号和注释
    naive_env: dict[str, str] = {}
    for line in dotenv_text.splitlines():
        k, v = line.split("=", 1)
        naive_env[k.strip()] = v.strip()

    fixed_env = parse_dotenv(dotenv_text)

    print(f"  [错误前] 朴素 split('=') 解析结果: {naive_env}")
    print(f"          拿 OPENAI_API_KEY 校验: {naive_env.get('OPENAI_API_KEY') == expected_key} -> 鉴权 401!")
    print(f"  [修复后] 规范 parse_dotenv 结果:   {fixed_env}")
    print(f"          拿 OPENAI_API_KEY 校验: {fixed_env.get('OPENAI_API_KEY') == expected_key} -> 鉴权 200 OK!")


if __name__ == "__main__":
    demo_bug_1_path_shadowing()
    demo_bug_2_naive_dotenv_parsing()
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0A · shell-git-uv 参考实现（纯 Python 标准库，零外部依赖）。"""

from __future__ import annotations

from collections import deque


def parse_dotenv(text: str) -> dict[str, str]:
    """解析标准 .env 配置文本为字典。"""
    result: dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            raise ValueError(f"Line {lineno} is missing '=': {raw_line!r}")

        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Line {lineno} has empty key: {raw_line!r}")

        val = raw_val.strip()
        if val and val[0] in ("'", '"'):
            quote = val[0]
            end_idx = val.find(quote, 1)
            if end_idx == -1:
                raise ValueError(f"Line {lineno} has unclosed quote {quote}: {raw_line!r}")
            trailing = val[end_idx + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise ValueError(f"Line {lineno} has unexpected trailing characters: {trailing!r}")
            parsed_val = val[1:end_idx]
        else:
            if "#" in val:
                val = val.split("#", 1)[0].rstrip()
            parsed_val = val

        result[key] = parsed_val
    return result


def resolve_executable(
    cmd: str,
    path_env: str,
    existing_files: set[str],
    sep: str = ":",
) -> str | None:
    """模拟操作系统 Shell 按 PATH 环境变量查找可执行文件。"""
    if not cmd:
        return None
    normalized_files = {f.replace("\\", "/") for f in existing_files}
    norm_cmd = cmd.replace("\\", "/")
    if "/" in norm_cmd:
        return norm_cmd if norm_cmd in normalized_files else None

    for segment in path_env.split(sep):
        directory = segment.strip().replace("\\", "/").rstrip("/")
        if not directory:
            continue
        candidate = f"{directory}/{norm_cmd}"
        if candidate in normalized_files:
            return candidate
    return None


def _parse_version(ver: str) -> tuple[int, ...]:
    parts = [p.strip() for p in ver.strip().split(".")]
    if not parts or any(not p.isdigit() for p in parts):
        raise ValueError(f"Invalid semantic version: {ver!r}")
    return tuple(int(p) for p in parts)


def _pad_versions(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)), b + (0,) * (n - len(b))


def _satisfies_single(locked_ver: tuple[int, ...], clause: str) -> bool:
    clause = clause.strip()
    if not clause:
        return True
    for op in ("==", ">=", "<=", "~=", ">", "<"):
        if clause.startswith(op):
            target = _parse_version(clause[len(op) :])
            lv, tv = _pad_versions(locked_ver, target)
            if op == "==":
                return lv == tv
            if op == ">=":
                return lv >= tv
            if op == "<=":
                return lv <= tv
            if op == ">":
                return lv > tv
            if op == "<":
                return lv < tv
            if op == "~=":
                if len(target) < 2:
                    raise ValueError(f"Compatible release '~=' requires at least major.minor: {clause!r}")
                upper = target[:-2] + (target[-2] + 1,) + (0,)
                lv_u, uv = _pad_versions(locked_ver, upper)
                return lv >= tv and lv_u < uv
    raise ValueError(f"Unsupported version constraint: {clause!r}")


def check_lockfile_drift(
    declared: dict[str, str],
    locked: dict[str, str],
) -> dict[str, list[str]]:
    """对比 pyproject.toml 声明的依赖约束与 uv.lock 锁定的精确版本。"""
    missing: list[str] = []
    extra: list[str] = []
    incompatible: list[str] = []

    for pkg, spec in declared.items():
        if pkg not in locked:
            missing.append(pkg)
            continue
        locked_ver = _parse_version(locked[pkg])
        clauses = [c.strip() for c in spec.split(",") if c.strip()]
        if not all(_satisfies_single(locked_ver, c) for c in clauses):
            incompatible.append(pkg)

    for pkg in locked:
        if pkg not in declared:
            extra.append(pkg)

    return {
        "missing": sorted(missing),
        "extra": sorted(extra),
        "incompatible": sorted(incompatible),
    }


def build_commit_graph_ancestry(
    commits: dict[str, list[str]],
    head: str,
) -> list[str]:
    """从 HEAD 出发遍历 Git Commit DAG，返回所有可达提交的去重 BFS 序列。"""
    if head not in commits:
        raise KeyError(f"HEAD commit not found in graph: {head!r}")

    visited: set[str] = {head}
    queue: deque[str] = deque([head])
    order: list[str] = []

    while queue:
        curr = queue.popleft()
        order.append(curr)
        for parent in commits.get(curr, []):
            if parent not in visited:
                visited.add(parent)
                queue.append(parent)

    return order
```

</details>
