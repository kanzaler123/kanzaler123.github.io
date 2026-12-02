---
noteTitle: 动手实验代码
order: 1
---

# 容器加固与代码沙箱 · 动手实验代码

## Lab · 跨平台红队策略与子进程代码沙箱引擎 (`container-sandbox`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，无需 Docker / Linux 特权，Windows / macOS / Linux 均可直接运行）
- **TDD Kata 工作流**：
  1. **红灯确认（Exercise）**：`python scripts/run-labs.py --node container-sandbox`（初始状态应为 `TODO`）
  2. **实现任务**：补全 `./exercise.py` 中标记 `# TODO(Kata)` 的 `validate_jail_path`、`inspect_command_policy` 与 `PolicySandbox.run_python`
  3. **对照参考实现（Solution）**：`python scripts/run-labs.py --node container-sandbox --mode solution --no-record`
  4. **生产故障演练（Bugs）**：`python scripts/run-labs.py --node container-sandbox --mode bugs`

## 实验目标
1. 实现基于 `realpath` 的工作区路径牢笼，封堵 `..` 穿越、兄弟目录前缀碰撞（`/ws_secret`）、敏感文件（`.env` / `.git/config`）与符号链接逃逸。
2. 实现红队静态命令策略守卫，拦截 Fork Bomb、Shell 元字符注入、破坏性命令与云元数据（`169.254.169.254`）外泄。
3. 实现环境变量密钥剥离、子进程硬超时强杀与 stdout/stderr 字节硬截断。

## `exercise.py`

```python
"""Stage 2 Kata Exercise: Cross-Platform Red-Team Policy & Subprocess Sandbox Engine.

Implement the TODO(Kata) functions/methods below, then verify with:
    python scripts/run-labs.py --node container-sandbox
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class SandboxViolationError(PermissionError):
    """Raised when a path or command violates sandbox security policy."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    elapsed_ms: float = 0.0


def validate_jail_path(
    workspace_root: str | Path,
    requested_path: str,
    *,
    realpath_fn: Callable[[str], str] = os.path.realpath,
) -> Path:
    """Enforce workspace path jail using realpath_fn.

    Requirements:
    1. Reject null bytes, '..' traversal, sibling prefix collisions ('/ws_secret'), and absolute escapes -> code='PATH_ESCAPE'.
    2. Detect symlink escapes (lexical path inside root, realpath_fn target outside root) -> code='SYMLINK_ESCAPE'.
    3. Block sensitive filenames ('.env', 'id_rsa', 'id_ed25519', '.git/config') -> code='PATH_ESCAPE'.
    4. Return the resolved Path inside workspace_root when safe.
    """
    # TODO(Kata): Implement realpath-based path jail validation.
    raise NotImplementedError("TODO(Kata): implement validate_jail_path")


def inspect_command_policy(command: str, *, allow_network: bool = False, shell_mode: bool = True) -> None:
    """Raise SandboxViolationError on dangerous commands/code:
    - Fork bomb / os.fork patterns -> code='FORK_BOMB'
    - Outbound network / IMDS (curl, wget, 169.254.169.254, http://, urllib, socket) when allow_network=False -> code='NETWORK_EXFIL'
    - Shell metacharacters (;, &&, ||, |, `, $(, <, >) or destructive commands (rm -rf, dd if=, mkfs) when shell_mode=True -> code='FORBIDDEN_COMMAND'
    """
    # TODO(Kata): Implement static red-team command policy guard.
    raise NotImplementedError("TODO(Kata): implement inspect_command_policy")


class PolicySandbox:
    """Tier-0 cross-platform sandbox combining path jail, policy guard, scrubbed env, timeout & output truncation."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        timeout_s: float = 2.0,
        max_output_bytes: int = 4096,
        allow_network: bool = False,
        realpath_fn: Callable[[str], str] = os.path.realpath,
    ) -> None:
        self.workspace_root = Path(realpath_fn(str(workspace_root)))
        self.timeout_s = timeout_s
        self.max_output_bytes = max_output_bytes
        self.allow_network = allow_network
        self._realpath_fn = realpath_fn

    def resolve_path(self, requested_path: str) -> Path:
        return validate_jail_path(self.workspace_root, requested_path, realpath_fn=self._realpath_fn)

    def run_python(self, code: str, *, timeout_s: float | None = None) -> ExecResult:
        """Execute untrusted Python code in an isolated subprocess:
        1. Validate code via inspect_command_policy(..., allow_network=self.allow_network, shell_mode=False).
        2. Strip secret environment variables (keep only minimal safe OS vars).
        3. Enforce hard timeout (kill subprocess on TimeoutExpired, return timed_out=True, exit_code=-1).
        4. Truncate stdout and stderr to self.max_output_bytes and set truncated=True when exceeded.
        """
        # TODO(Kata): Implement scrubbed-env subprocess execution with hard timeout and output truncation.
        raise NotImplementedError("TODO(Kata): implement PolicySandbox.run_python")
```

## `test_correctness.py`

```python
"""Correctness test suite for container-sandbox Kata."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

MOD = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
PolicySandbox = MOD.PolicySandbox
SandboxViolationError = MOD.SandboxViolationError
inspect_command_policy = MOD.inspect_command_policy
validate_jail_path = MOD.validate_jail_path


class TestContainerSandbox(unittest.TestCase):
    def test_path_jail_blocks_traversal_sibling_prefix_sensitive_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "workspace"
            sibling = Path(tmp) / "workspace_secret"
            root.mkdir()
            sibling.mkdir()
            (root / "ok.txt").write_text("hello", encoding="utf-8")
            (sibling / "flag.txt").write_text("secret", encoding="utf-8")

            # Safe relative file
            safe = validate_jail_path(root, "ok.txt")
            self.assertEqual(safe.name, "ok.txt")

            # Traversal & sibling prefix collision
            for bad in ("../workspace_secret/flag.txt", str(sibling / "flag.txt"), ".env", ".git/config"):
                with self.assertRaises(SandboxViolationError) as ctx:
                    validate_jail_path(root, bad)
                self.assertEqual(ctx.exception.code, "PATH_ESCAPE")

            # Deterministic symlink escape test (works on Windows without admin symlink privilege too)
            root_real = os.path.realpath(str(root))
            link_path = os.path.normpath(os.path.join(root_real, "evil_link.txt"))
            outside_target = os.path.realpath(str(sibling / "flag.txt"))

            def fake_realpath(p: str) -> str:
                if os.path.normcase(os.path.normpath(p)) == os.path.normcase(link_path):
                    return outside_target
                return os.path.realpath(p)

            with self.assertRaises(SandboxViolationError) as ctx_sym:
                validate_jail_path(root, "evil_link.txt", realpath_fn=fake_realpath)
            self.assertEqual(ctx_sym.exception.code, "SYMLINK_ESCAPE")

    def test_command_policy_blocks_fork_bomb_metacharacters_and_network_exfil(self):
        inspect_command_policy("pytest tests/test_math.py", allow_network=False, shell_mode=True)

        with self.assertRaises(SandboxViolationError) as c1:
            inspect_command_policy(":(){ :|:& };:")
        self.assertEqual(c1.exception.code, "FORK_BOMB")

        with self.assertRaises(SandboxViolationError) as c2:
            inspect_command_policy("ls; cat /etc/passwd")
        self.assertEqual(c2.exception.code, "FORBIDDEN_COMMAND")

        with self.assertRaises(SandboxViolationError) as c3:
            inspect_command_policy("curl http://169.254.169.254/latest/meta-data/")
        self.assertEqual(c3.exception.code, "NETWORK_EXFIL")

    def test_sandbox_scrubs_host_secrets_enforces_timeout_and_truncates_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            sbx = PolicySandbox(tmp, timeout_s=0.4, max_output_bytes=128)

            # 1. Normal execution + secret env scrubbing
            old_key = os.environ.get("OPENAI_API_KEY")
            os.environ["OPENAI_API_KEY"] = "sk-host-secret-must-not-leak"
            try:
                res = sbx.run_python("import os; print(os.environ.get('OPENAI_API_KEY', 'CLEAN'))")
            finally:
                if old_key is None:
                    os.environ.pop("OPENAI_API_KEY", None)
                else:
                    os.environ["OPENAI_API_KEY"] = old_key
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(res.stdout.strip(), "CLEAN")
            self.assertFalse(res.timed_out)
            self.assertFalse(res.truncated)

            # 2. Hard timeout kills infinite loop
            res_loop = sbx.run_python("while True: pass", timeout_s=0.25)
            self.assertTrue(res_loop.timed_out)
            self.assertEqual(res_loop.exit_code, -1)

            # 3. Output truncation protects host RAM
            res_flood = sbx.run_python("print('A' * 2000)")
            self.assertEqual(res_flood.exit_code, 0)
            self.assertTrue(res_flood.truncated)
            self.assertLessEqual(len(res_flood.stdout.encode("utf-8")), 128)


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Production Fault Drills for container-sandbox.

Run with:
    python scripts/run-labs.py --node container-sandbox --mode bugs
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solution


def drill_1_prefix_bypass_symlink_escape_and_env_leak() -> None:
    print("=== Drill 1: Naive startswith Prefix Bypass, Symlink Escape & Env Secret Exfiltration ===")
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        ws_secret = Path(tmp) / "ws_secret"
        ws.mkdir()
        ws_secret.mkdir()
        target = str(ws_secret / "db.key")

        naive_allowed = target.startswith(str(ws))
        assert naive_allowed is True
        print(f"[BUG] Naive str.startswith(ws) WRONGLY allowed sibling directory: {target}")

        try:
            solution.validate_jail_path(ws, target)
            raise AssertionError("Should block sibling prefix collision")
        except solution.SandboxViolationError as exc:
            print(f"[FIX] validate_jail_path blocked sibling prefix attack -> {exc}")

        sbx = solution.PolicySandbox(ws, timeout_s=1.0, max_output_bytes=256)
        os.environ["DEMO_API_SECRET_KEY"] = "sk-super-secret-000111222"
        try:
            res = sbx.run_python("import os; print('LEAKED' if 'DEMO_API_SECRET_KEY' in os.environ else 'SCRUBBED')")
            assert res.stdout.strip() == "SCRUBBED"
            print(f"[FIX] Subprocess env scrubbing prevented host credential exfil -> {res.stdout.strip()}\n")
        finally:
            os.environ.pop("DEMO_API_SECRET_KEY", None)


def drill_2_redteam_forkbomb_imds_loop_and_flood() -> None:
    print("=== Drill 2: Red-Team Payloads (Fork Bomb, IMDS Exfil, CPU Loop, Output Flood) ===")
    with tempfile.TemporaryDirectory() as tmp:
        sbx = solution.PolicySandbox(tmp, timeout_s=0.3, max_output_bytes=100)

        for label, payload, expected in [
            ("fork_bomb", "import os\nwhile True: os.fork()", "FORK_BOMB"),
            ("imds_exfil", "import urllib.request; urllib.request.urlopen('http://169.254.169.254')", "NETWORK_EXFIL"),
        ]:
            try:
                sbx.run_python(payload)
                raise AssertionError(f"{label} should be blocked")
            except solution.SandboxViolationError as exc:
                assert exc.code == expected
                print(f"[FIX] Blocked {label}: {exc}")

        loop_res = sbx.run_python("while True: pass", timeout_s=0.2)
        assert loop_res.timed_out
        print(f"[FIX] Killed infinite CPU loop in {loop_res.elapsed_ms}ms (timed_out={loop_res.timed_out})")

        flood_res = sbx.run_python("print('X' * 5000)")
        assert flood_res.truncated and len(flood_res.stdout) <= 100
        print(f"[FIX] Truncated 5000-byte stdout flood to {len(flood_res.stdout)} bytes (truncated={flood_res.truncated})")


if __name__ == "__main__":
    drill_1_prefix_bypass_symlink_escape_and_env_leak()
    drill_2_redteam_forkbomb_imds_loop_and_flood()
    print("\nALL FAULT DRILLS OBSERVED & VERIFIED (exit 0).")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 2 Lab Reference Solution: Cross-Platform Red-Team Policy & Subprocess Sandbox Engine."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class SandboxViolationError(PermissionError):
    """Raised when a path or command violates sandbox security policy."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    elapsed_ms: float = 0.0


_SENSITIVE_NAMES = {".env", "id_rsa", "id_ed25519", "credentials", "shadow", "passwd"}

_FORK_BOMB_PATTERNS = [
    re.compile(r":\s*\(\s*\)\s*\{"),
    re.compile(r"(\w+)\s*\(\s*\)\s*\{[^}]*\1\s*\|\s*\1"),
    re.compile(r"\bos\.fork\s*\("),
    re.compile(r"\bmultiprocessing\b.*\bProcess\b"),
]

_SHELL_META_PATTERNS = [
    re.compile(r"(?:;|&&|\|\||`|\$\(|[<>])"),
    re.compile(r"(?i)\b(rm\s+-rf|mkfs|dd\s+if=|shutdown|reboot|chmod\s+777)\b"),
]

_NETWORK_EXFIL_PATTERNS = [
    re.compile(r"(?i)\b(curl|wget|nc|ncat|telnet)\b"),
    re.compile(r"169\.254\.169\.254"),
    re.compile(r"(?i)https?://"),
    re.compile(r"\b(urllib|requests|httpx|http\.client|socket\.create_connection|socket\.socket)\b"),
]

_SECRET_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASS", "AUTH", "CREDENTIAL")


def validate_jail_path(
    workspace_root: str | Path,
    requested_path: str,
    *,
    realpath_fn: Callable[[str], str] = os.path.realpath,
) -> Path:
    """Resolve and enforce workspace path jail, blocking traversal, prefix collision, sensitive files, and symlink escape."""
    if "\x00" in requested_path:
        raise SandboxViolationError("PATH_ESCAPE", "Null byte rejected in path")

    root_real = Path(realpath_fn(str(workspace_root)))
    candidate_raw = Path(requested_path)
    joined = candidate_raw if candidate_raw.is_absolute() else (root_real / candidate_raw)
    lexical_norm = Path(os.path.normpath(str(joined)))
    lexical_inside = lexical_norm.is_relative_to(root_real)

    resolved_real = Path(realpath_fn(str(joined)))
    if not resolved_real.is_relative_to(root_real):
        code = "SYMLINK_ESCAPE" if lexical_inside else "PATH_ESCAPE"
        raise SandboxViolationError(code, f"Path escapes workspace jail: {requested_path!r} -> {resolved_real}")

    parts_lower = {p.lower() for p in resolved_real.parts}
    if resolved_real.name.lower() in _SENSITIVE_NAMES or (".git" in parts_lower and resolved_real.name.lower() == "config"):
        raise SandboxViolationError("PATH_ESCAPE", f"Access to sensitive file blocked: {resolved_real.name}")

    return resolved_real


def inspect_command_policy(command: str, *, allow_network: bool = False, shell_mode: bool = True) -> None:
    """Inspect a shell command or code snippet for fork bombs, shell metacharacters, destructive ops, and network exfil."""
    for pat in _FORK_BOMB_PATTERNS:
        if pat.search(command):
            raise SandboxViolationError("FORK_BOMB", "Fork bomb / process-exhaustion payload blocked")

    if not allow_network:
        for pat in _NETWORK_EXFIL_PATTERNS:
            if pat.search(command):
                raise SandboxViolationError("NETWORK_EXFIL", "Outbound network / IMDS access blocked by sandbox policy")

    if shell_mode:
        for pat in _SHELL_META_PATTERNS:
            if pat.search(command):
                raise SandboxViolationError("FORBIDDEN_COMMAND", "Shell metacharacter or destructive command blocked")


class PolicySandbox:
    """Tier-0 cross-platform sandbox combining path jail, static policy guard, scrubbed env, timeout & output truncation."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        timeout_s: float = 2.0,
        max_output_bytes: int = 4096,
        allow_network: bool = False,
        realpath_fn: Callable[[str], str] = os.path.realpath,
    ) -> None:
        self.workspace_root = Path(realpath_fn(str(workspace_root)))
        self.timeout_s = timeout_s
        self.max_output_bytes = max_output_bytes
        self.allow_network = allow_network
        self._realpath_fn = realpath_fn

    def resolve_path(self, requested_path: str) -> Path:
        return validate_jail_path(self.workspace_root, requested_path, realpath_fn=self._realpath_fn)

    def _build_scrubbed_env(self) -> dict[str, str]:
        safe_env: dict[str, str] = {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG"):
            val = os.environ.get(key)
            if val is not None and not any(m in key.upper() for m in _SECRET_ENV_MARKERS):
                safe_env[key] = val
        return safe_env

    def run_python(self, code: str, *, timeout_s: float | None = None) -> ExecResult:
        inspect_command_policy(code, allow_network=self.allow_network, shell_mode=False)
        ttl = self.timeout_s if timeout_s is None else timeout_s
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", code],
            cwd=str(self.workspace_root),
            env=self._build_scrubbed_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        timed_out = False
        try:
            out_bytes, err_bytes = proc.communicate(timeout=ttl)
            exit_code = proc.returncode if proc.returncode is not None else 0
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            out_bytes, err_bytes = proc.communicate()
            exit_code = -1

        truncated = len(out_bytes) > self.max_output_bytes or len(err_bytes) > self.max_output_bytes
        return ExecResult(
            exit_code=exit_code,
            stdout=out_bytes[: self.max_output_bytes].decode("utf-8", errors="replace"),
            stderr=err_bytes[: self.max_output_bytes].decode("utf-8", errors="replace"),
            timed_out=timed_out,
            truncated=truncated,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
```

</details>
