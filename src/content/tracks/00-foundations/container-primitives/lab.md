---
noteTitle: 动手实验代码
order: 1
---

# 容器隔离与资源限额 · 动手实验代码

## Lab Kata · cgroups v2 限额执行器、PID 命名空间与挂载越狱防护 (`container-primitives`)

- **硬件要求**：Tier 0（纯 Python，无需 Docker / root / Linux，Windows / macOS / Linux 全平台秒跑）
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（`CgroupEnforcer`、`PidNamespace`、`validate_mount_path`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：5 项自动化正确性测试（`137` OOM、`EAGAIN` 进程上限、`124` 超时与 CFS 节流、PID 1 信号免疫、路径穿越拦截）
  - `bugs.py`：故障注入演练（忘禁 Swap 引发磁盘颠簸、无 `--init` PID 1 挂起、`startswith` 路径越狱漏洞）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node container-primitives

## 2. 编辑 ./labs/exercise.py，补全 cgroups v2、PID Namespace 与挂载路径校验
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node container-primitives

## 4. 运行故障注入演练
python scripts/run-labs.py --node container-primitives --mode bugs

## 5. 对照参考答案
python scripts/run-labs.py --node container-primitives --mode solution --no-record
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：cgroups v2 的精确 Linux 退出码与错误码映射</summary>

- 内存超 `memory.max + memory.swap.max`：局部 OOM Killer 发送 `SIGKILL (9)` → 退出码 **`137`**（`128 + 9`）。
- 进程数超 `pids.max`：内核直接拒绝 `fork()` → 返回 `errno=11`（**`EAGAIN`**）。
- 挂钟总耗时超 `wall_timeout_ms`：外部执行器强杀超时 → 约定退出码 **`124`**（同 Linux `timeout(1)`）。

</details>

<details>
<summary>提示 2：CFS `cpu.max` 节流周期计算</summary>

当单次 `cpu_us > cpu_max_us` 且 `cpu_period_us > cpu_max_us` 时，需要跨越 `throttles = (cpu_us - 1) // cpu_max_us` 个节流边界，每次被迫等待 `wait_per_period = cpu_period_us - cpu_max_us` 微秒。真实经过的挂钟时间为 `wall_us = cpu_us + throttles * wait_per_period`。

</details>

<details>
<summary>提示 3：用 `posixpath.normpath` 彻底根治 `../` 路径穿越</summary>

绝不能用 `requested_path.startswith("/workspace")` 判断路径是否合法！必须先用 `posixpath.normpath()` 折叠所有 `.` 和 `..`，再检查规范化后的路径是否满足 `path == mount or path.startswith(mount + "/")`（注意末尾加 `"/"`，避免 `/workspace2` 绕过 `/workspace` 前缀检查）。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: cgroups v2 Quota Enforcer, PID Namespace & Mount Jail.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node container-primitives
Compare with reference solution:
    python scripts/run-labs.py --node container-primitives --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node container-primitives --mode bugs
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass


@dataclass
class CgroupV2Quota:
    memory_max_bytes: int
    memory_swap_max_bytes: int = 0
    pids_max: int = 32
    cpu_max_us: int = 50_000
    cpu_period_us: int = 100_000
    wall_timeout_ms: int = 5000


class CgroupEnforcer:
    """Simulates Linux cgroups v2 memory/swap, pids.max, and CFS cpu.max enforcement.

    Requirements:
    - `allocate_memory(bytes_delta)`:
      Fill `memory_current` up to `memory_max_bytes`, then `swap_current` up to `memory_swap_max_bytes`.
      If total exceeds limit -> `oom_kills += 1`, `killed = True`, return `{"ok": False, "exit_code": 137, "signal": "SIGKILL", "reason": "cgroup_oom", ...}`.
    - `fork_process()`:
      If `pids_current + 1 > pids_max` -> `pids_rejected += 1`, return `{"ok": False, "errno": 11, "error": "EAGAIN", "reason": "pids_limit_exceeded", ...}`.
    - `consume_cpu(cpu_us)`:
      If `cpu_us > cpu_max_us` and `cpu_period_us > cpu_max_us`, throttle `(cpu_us - 1) // cpu_max_us` times,
      each adding `cpu_period_us - cpu_max_us` microseconds of wait.
      Add `wall_us / 1000.0` to `elapsed_wall_ms`; if `elapsed_wall_ms > wall_timeout_ms` -> `exit_code = 124`.
    """

    def __init__(self, quota: CgroupV2Quota) -> None:
        self.quota = quota
        self.memory_current = 0
        self.swap_current = 0
        self.pids_current = 1
        self.oom_kills = 0
        self.pids_rejected = 0
        self.nr_throttled = 0
        self.throttled_us = 0
        self.elapsed_wall_ms = 0.0
        self.killed = False

    def allocate_memory(self, bytes_delta: int) -> dict:
        # TODO(Kata): Enforce memory.max + memory.swap.max with exact exit code 137 on OOM.
        raise NotImplementedError("TODO(Kata): implement CgroupEnforcer.allocate_memory()")

    def fork_process(self) -> dict:
        # TODO(Kata): Enforce pids.max with Linux EAGAIN (errno 11) rejection.
        raise NotImplementedError("TODO(Kata): implement CgroupEnforcer.fork_process()")

    def consume_cpu(self, cpu_us: int) -> dict:
        # TODO(Kata): Compute CFS throttling and enforce wall_timeout_ms with exit code 124.
        raise NotImplementedError("TODO(Kata): implement CgroupEnforcer.consume_cpu()")


class PidNamespace:
    """Isolated PID namespace remapping host PIDs to container-local PIDs (1, 2, 3...)."""

    def __init__(self) -> None:
        self._next_ns_pid = 1
        self._host_to_ns: dict[int, int] = {}
        self._ns_to_host: dict[int, int] = {}

    def spawn(self, host_pid: int, name: str = "proc") -> int:
        """Assign sequential container PID starting from 1 and map host_pid <-> ns_pid."""
        # TODO(Kata): Validate host_pid and record bidirectional mapping.
        raise NotImplementedError("TODO(Kata): implement PidNamespace.spawn()")

    def to_container_pid(self, host_pid: int) -> int | None:
        # TODO(Kata): Translate host PID to container PID (None if outside namespace).
        raise NotImplementedError("TODO(Kata): implement PidNamespace.to_container_pid()")

    def to_host_pid(self, ns_pid: int) -> int | None:
        # TODO(Kata): Translate container PID to host PID.
        raise NotImplementedError("TODO(Kata): implement PidNamespace.to_host_pid()")

    def visible_pids(self) -> list[int]:
        # TODO(Kata): Return sorted alive container-local PIDs.
        raise NotImplementedError("TODO(Kata): implement PidNamespace.visible_pids()")

    def send_signal(self, ns_pid: int, sig: str, *, has_custom_handler: bool = False) -> dict:
        """Deliver `SIGKILL` (137), `SIGTERM` (143), or `SIGINT` (130), honoring PID 1 immunity.

        If `ns_pid == 1` and `sig` is `SIGTERM`/`SIGINT` without `has_custom_handler`:
          return `{"delivered": False, "terminated": False, "exit_code": None, "reason": "pid1_ignores_default_signal"}`.
        """
        # TODO(Kata): Enforce Linux PID 1 signal semantics and exit codes 130/137/143.
        raise NotImplementedError("TODO(Kata): implement PidNamespace.send_signal()")


def validate_mount_path(
    jail_root: str,
    requested_path: str,
    *,
    writable_mounts: tuple[str, ...] = ("/workspace",),
    read_only_root: bool = True,
    write: bool = False,
) -> dict:
    """Canonicalize POSIX paths with `posixpath.normpath`, block jail escapes (EACCES),
    and reject writes outside `writable_mounts` when `read_only_root=True` (EROFS, errno 30).
    """
    # TODO(Kata): Block '../' path traversal and enforce read-only rootfs vs writable tmpfs mounts.
    raise NotImplementedError("TODO(Kata): implement validate_mount_path()")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
CgroupV2Quota = mod.CgroupV2Quota
CgroupEnforcer = mod.CgroupEnforcer
PidNamespace = mod.PidNamespace
validate_mount_path = mod.validate_mount_path


class TestContainerPrimitives(unittest.TestCase):
    def test_cgroup_memory_oom_137_and_swap_disable(self):
        # Hardened config: memory.max=128MB, memory.swap.max=0
        cg = CgroupEnforcer(CgroupV2Quota(memory_max_bytes=128, memory_swap_max_bytes=0))
        r1 = cg.allocate_memory(100)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["exit_code"], 0)

        r2 = cg.allocate_memory(40)  # 140 > 128 -> immediate OOM kill 137
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["exit_code"], 137)
        self.assertEqual(r2["signal"], "SIGKILL")
        self.assertEqual(cg.oom_kills, 1)

        # Unhardened config with swap allowed spills to swap instead of clean OOM
        cg_swap = CgroupEnforcer(CgroupV2Quota(memory_max_bytes=128, memory_swap_max_bytes=128))
        rs = cg_swap.allocate_memory(200)
        self.assertTrue(rs["ok"])
        self.assertTrue(rs["swapped"])
        self.assertEqual(cg_swap.swap_current, 72)

    def test_cgroup_pids_max_blocks_fork_bomb_with_eagain(self):
        cg = CgroupEnforcer(CgroupV2Quota(memory_max_bytes=1024, pids_max=4))
        # Starts with pids_current=1 (init), so 3 forks succeed and the 4th hits EAGAIN
        for _ in range(3):
            self.assertTrue(cg.fork_process()["ok"])
        res = cg.fork_process()
        self.assertFalse(res["ok"])
        self.assertEqual(res["errno"], 11)
        self.assertEqual(res["error"], "EAGAIN")
        self.assertEqual(cg.pids_rejected, 1)

    def test_cgroup_cpu_cfs_throttling_and_wall_timeout_124(self):
        # 0.5 core quota: 50ms per 100ms period; wall timeout = 200ms
        cg = CgroupEnforcer(
            CgroupV2Quota(
                memory_max_bytes=1024,
                cpu_max_us=50_000,
                cpu_period_us=100_000,
                wall_timeout_ms=200,
            )
        )
        # 100ms CPU burst under 0.5 core takes 100ms CPU + 50ms throttle wait = 150ms wall
        r1 = cg.consume_cpu(100_000)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["nr_throttled"], 1)
        self.assertEqual(r1["throttled_us"], 50_000)
        self.assertAlmostEqual(r1["elapsed_wall_ms"], 150.0, places=2)
        self.assertAlmostEqual(r1["cpu_quota_cores"], 0.5, places=3)

        # Another 60ms CPU burst pushes elapsed wall past 200ms -> exit_code 124!
        r2 = cg.consume_cpu(60_000)
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["exit_code"], 124)

    def test_pid_namespace_remapping_and_pid1_signal_immunity(self):
        ns = PidNamespace()
        init_pid = ns.spawn(14520, "python-app")
        worker_pid = ns.spawn(14521, "worker")
        self.assertEqual(init_pid, 1)
        self.assertEqual(worker_pid, 2)
        self.assertEqual(ns.to_container_pid(14520), 1)
        self.assertEqual(ns.to_host_pid(2), 14521)
        self.assertIsNone(ns.to_container_pid(99999))  # host process invisible!

        # PID 1 without custom handler ignores SIGTERM!
        sig1 = ns.send_signal(1, "SIGTERM", has_custom_handler=False)
        self.assertFalse(sig1["terminated"])
        self.assertEqual(sig1["reason"], "pid1_ignores_default_signal")
        self.assertIn(1, ns.visible_pids())

        # Normal PID 2 exits with 143 on SIGTERM; PID 1 dies with 137 on SIGKILL
        sig2 = ns.send_signal(2, "SIGTERM")
        self.assertTrue(sig2["terminated"])
        self.assertEqual(sig2["exit_code"], 143)
        sig1_kill = ns.send_signal(1, "SIGKILL")
        self.assertTrue(sig1_kill["terminated"])
        self.assertEqual(sig1_kill["exit_code"], 137)
        self.assertEqual(ns.visible_pids(), [])

    def test_mount_path_jail_blocks_traversal_and_readonly_writes(self):
        # Allowed write inside /workspace tmpfs
        ok_w = validate_mount_path("/srv/sbx/c1", "/workspace/script.py", write=True)
        self.assertTrue(ok_w["allowed"])
        self.assertEqual(ok_w["resolved_path"], "/workspace/script.py")

        # Traversal from /workspace into /etc blocked by read-only rootfs (EROFS = 30)
        ro_escape = validate_mount_path("/srv/sbx/c1", "/workspace/../etc/passwd", write=True)
        self.assertFalse(ro_escape["allowed"])
        self.assertEqual(ro_escape["errno"], 30)
        self.assertEqual(ro_escape["resolved_path"], "/etc/passwd")

        # Host jail escape via relative ../ or prefixed host path blocked (EACCES = 13)
        host_escape1 = validate_mount_path("/srv/sbx/c1", "../../etc/shadow", write=False)
        host_escape2 = validate_mount_path("/srv/sbx/c1", "/srv/sbx/c1/../../etc/shadow", write=False)
        self.assertFalse(host_escape1["allowed"])
        self.assertEqual(host_escape1["errno"], 13)
        self.assertFalse(host_escape2["allowed"])
        self.assertEqual(host_escape2["errno"], 13)

        # Reading system file inside read-only rootfs is permitted
        ok_r = validate_mount_path("/srv/sbx/c1", "/etc/hostname", write=False)
        self.assertTrue(ok_r["allowed"])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `container-primitives`.

Demonstrates two classic container sandbox misconfigurations without requiring Docker/root:
  1. Setting `--memory=128m` WITHOUT `--memory-swap=128m` (silent Swap thrashing instead of crisp 137 OOM).
  2. Running Python directly as PID 1 (ignoring SIGTERM for 10s) + naive `startswith('/workspace')` path-traversal bypass.

Run directly:
    python scripts/run-labs.py --node container-primitives --mode bugs
"""

from __future__ import annotations

from solution import CgroupEnforcer, CgroupV2Quota, PidNamespace, validate_mount_path


def drill_missing_swap_disable_and_fork_bomb() -> None:
    print("=== [Bug 1] `--memory=128m` without `--memory-swap=128m` (Swap thrashing vs clean 137) ===")
    # BUG: Docker default grants equal extra Swap when --memory-swap is omitted!
    buggy_cg = CgroupEnforcer(CgroupV2Quota(memory_max_bytes=128, memory_swap_max_bytes=128))
    res_bug = buggy_cg.allocate_memory(200)

    # FIX: memory.swap.max = 0 (--memory-swap == --memory) -> immediate clean OOM kill (137)
    fixed_cg = CgroupEnforcer(CgroupV2Quota(memory_max_bytes=128, memory_swap_max_bytes=0))
    res_fix = fixed_cg.allocate_memory(200)

    print(f"  BUGGY (swap enabled) : ok={res_bug['ok']} swapped={res_bug['swapped']} swap={buggy_cg.swap_current}MB <- host disk IO thrashed!")
    print(f"  FIXED (swap.max = 0) : ok={res_fix['ok']} exit_code={res_fix['exit_code']} ({res_fix['reason']}) <- instant local containment!\n")
    assert res_bug["ok"] and res_bug["swapped"]
    assert not res_fix["ok"] and res_fix["exit_code"] == 137


def drill_pid1_hang_and_path_traversal_bypass() -> None:
    print("=== [Bug 2] PID 1 ignoring `docker stop` SIGTERM + naive `startswith('/workspace')` bypass ===")
    ns = PidNamespace()
    ns.spawn(30001, "python-worker-as-pid1")
    buggy_stop = ns.send_signal(1, "SIGTERM", has_custom_handler=False)
    fixed_stop = ns.send_signal(1, "SIGTERM", has_custom_handler=True)  # e.g. `--init` (tini) forwards signal
    print(f"  BUGGY (no --init)    : terminated={buggy_stop['terminated']} ({buggy_stop['reason']}) -> hangs 10s until SIGKILL!")
    print(f"  FIXED (with --init)  : terminated={fixed_stop['terminated']} exit_code={fixed_stop['exit_code']} -> clean shutdown!")
    assert not buggy_stop["terminated"]
    assert fixed_stop["terminated"] and fixed_stop["exit_code"] == 143

    evil_path = "/workspace/../etc/pwned"
    naive_allowed = evil_path.startswith("/workspace")  # BUG: forgot normpath!
    fixed_check = validate_mount_path("/srv/sbx/c1", evil_path, write=True)
    print(f"  BUGGY startswith('/workspace') on {evil_path!r} -> allowed={naive_allowed} (ESCAPE!)")
    print(f"  FIXED validate_mount_path      on {evil_path!r} -> allowed={fixed_check['allowed']} ({fixed_check['error']})")
    assert naive_allowed is True
    assert fixed_check["allowed"] is False and fixed_check["errno"] == 30


if __name__ == "__main__":
    drill_missing_swap_disable_and_fork_bomb()
    drill_pid1_hang_and_path_traversal_bypass()
    print("\nAll container-primitives fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: cgroups v2 Quota Enforcer, PID Namespace & Mount Jail."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass


@dataclass
class CgroupV2Quota:
    memory_max_bytes: int
    memory_swap_max_bytes: int = 0
    pids_max: int = 32
    cpu_max_us: int = 50_000
    cpu_period_us: int = 100_000
    wall_timeout_ms: int = 5000


class CgroupEnforcer:
    """Simulates Linux cgroups v2 memory/swap, pids.max, and CFS cpu.max enforcement."""

    def __init__(self, quota: CgroupV2Quota) -> None:
        if quota.memory_max_bytes <= 0 or quota.memory_swap_max_bytes < 0:
            raise ValueError("Invalid memory/swap quota")
        if quota.pids_max < 1:
            raise ValueError("pids_max must be >= 1")
        if quota.cpu_max_us <= 0 or quota.cpu_period_us <= 0:
            raise ValueError("cpu_max_us and cpu_period_us must be > 0")
        self.quota = quota
        self.memory_current: int = 0
        self.swap_current: int = 0
        self.pids_current: int = 1  # container init process
        self.oom_kills: int = 0
        self.pids_rejected: int = 0
        self.nr_throttled: int = 0
        self.throttled_us: int = 0
        self.elapsed_wall_ms: float = 0.0
        self.killed: bool = False

    def allocate_memory(self, bytes_delta: int) -> dict:
        """Account anonymous memory allocation/release against memory.max + memory.swap.max."""
        if bytes_delta < 0:
            release = -bytes_delta
            from_swap = min(self.swap_current, release)
            self.swap_current -= from_swap
            self.memory_current = max(0, self.memory_current - (release - from_swap))
            return {
                "ok": True,
                "exit_code": 0,
                "swapped": False,
                "memory_current": self.memory_current,
                "swap_current": self.swap_current,
            }

        projected = self.memory_current + bytes_delta
        if projected <= self.quota.memory_max_bytes:
            self.memory_current = projected
            return {
                "ok": True,
                "exit_code": 0,
                "swapped": False,
                "memory_current": self.memory_current,
                "swap_current": self.swap_current,
            }

        overflow = projected - self.quota.memory_max_bytes
        if self.swap_current + overflow <= self.quota.memory_swap_max_bytes:
            self.memory_current = self.quota.memory_max_bytes
            self.swap_current += overflow
            return {
                "ok": True,
                "exit_code": 0,
                "swapped": True,
                "memory_current": self.memory_current,
                "swap_current": self.swap_current,
            }

        # Exceeded memory.max + memory.swap.max -> cgroup-local OOM Killer (SIGKILL -> 137)
        self.oom_kills += 1
        self.killed = True
        return {
            "ok": False,
            "exit_code": 137,
            "signal": "SIGKILL",
            "reason": "cgroup_oom",
            "oom_kills": self.oom_kills,
        }

    def fork_process(self) -> dict:
        """Enforce `pids.max`; return Linux EAGAIN (errno 11) immediately when saturated."""
        if self.pids_current + 1 > self.quota.pids_max:
            self.pids_rejected += 1
            return {
                "ok": False,
                "errno": 11,
                "error": "EAGAIN",
                "reason": "pids_limit_exceeded",
                "pids_current": self.pids_current,
            }
        self.pids_current += 1
        return {"ok": True, "errno": 0, "error": None, "pids_current": self.pids_current}

    def consume_cpu(self, cpu_us: int) -> dict:
        """Account CPU burst against CFS `cpu.max` (`max_us / period_us`) and wall-clock timeout (124)."""
        if cpu_us < 0:
            raise ValueError("cpu_us must be >= 0")

        wait_per_period = max(0, self.quota.cpu_period_us - self.quota.cpu_max_us)
        if cpu_us > self.quota.cpu_max_us and wait_per_period > 0:
            throttles = (cpu_us - 1) // self.quota.cpu_max_us
        else:
            throttles = 0

        wait_us = throttles * wait_per_period
        wall_us = cpu_us + wait_us
        self.nr_throttled += throttles
        self.throttled_us += wait_us
        self.elapsed_wall_ms += wall_us / 1000.0

        if self.elapsed_wall_ms > self.quota.wall_timeout_ms:
            self.killed = True
            return {
                "ok": False,
                "exit_code": 124,
                "reason": "wall_clock_timeout",
                "wall_us": wall_us,
                "elapsed_wall_ms": round(self.elapsed_wall_ms, 3),
                "nr_throttled": self.nr_throttled,
                "throttled_us": self.throttled_us,
            }

        return {
            "ok": True,
            "exit_code": 0,
            "wall_us": wall_us,
            "elapsed_wall_ms": round(self.elapsed_wall_ms, 3),
            "nr_throttled": self.nr_throttled,
            "throttled_us": self.throttled_us,
            "cpu_quota_cores": self.quota.cpu_max_us / self.quota.cpu_period_us,
        }


class PidNamespace:
    """Isolated PID namespace remapping host PIDs to container-local PIDs (1, 2, 3...)."""

    def __init__(self) -> None:
        self._next_ns_pid = 1
        self._host_to_ns: dict[int, int] = {}
        self._ns_to_host: dict[int, int] = {}
        self._names: dict[int, str] = {}

    def spawn(self, host_pid: int, name: str = "proc") -> int:
        if host_pid <= 0:
            raise ValueError("host_pid must be positive")
        if host_pid in self._host_to_ns:
            raise ValueError(f"host_pid {host_pid} already exists in namespace")
        ns_pid = self._next_ns_pid
        self._next_ns_pid += 1
        self._host_to_ns[host_pid] = ns_pid
        self._ns_to_host[ns_pid] = host_pid
        self._names[ns_pid] = name
        return ns_pid

    def to_container_pid(self, host_pid: int) -> int | None:
        return self._host_to_ns.get(host_pid)

    def to_host_pid(self, ns_pid: int) -> int | None:
        return self._ns_to_host.get(ns_pid)

    def visible_pids(self) -> list[int]:
        return sorted(self._ns_to_host.keys())

    def send_signal(self, ns_pid: int, sig: str, *, has_custom_handler: bool = False) -> dict:
        """Model Linux PID 1 signal immunity (ignores default SIGTERM/SIGINT) vs SIGKILL (137)."""
        if ns_pid not in self._ns_to_host:
            raise ProcessLookupError(f"ESRCH: process {ns_pid} not found in namespace")
        sig_u = sig.upper()
        if sig_u not in ("SIGKILL", "SIGTERM", "SIGINT"):
            raise ValueError(f"Unsupported signal: {sig}")

        if sig_u == "SIGKILL":
            host_pid = self._ns_to_host.pop(ns_pid)
            self._host_to_ns.pop(host_pid, None)
            self._names.pop(ns_pid, None)
            return {"delivered": True, "terminated": True, "exit_code": 137, "reason": "killed_by_sigkill"}

        # Linux kernel protects PID 1 from default fatal SIGTERM / SIGINT unless custom handler is registered
        if ns_pid == 1 and not has_custom_handler:
            return {
                "delivered": False,
                "terminated": False,
                "exit_code": None,
                "reason": "pid1_ignores_default_signal",
            }

        host_pid = self._ns_to_host.pop(ns_pid)
        self._host_to_ns.pop(host_pid, None)
        self._names.pop(ns_pid, None)
        exit_code = 143 if sig_u == "SIGTERM" else 130
        return {
            "delivered": True,
            "terminated": True,
            "exit_code": exit_code,
            "reason": f"terminated_by_{sig_u.lower()}",
        }


def validate_mount_path(
    jail_root: str,
    requested_path: str,
    *,
    writable_mounts: tuple[str, ...] = ("/workspace",),
    read_only_root: bool = True,
    write: bool = False,
) -> dict:
    """Validate path containment inside `jail_root` and enforce `--read-only` rootfs + writable `tmpfs`."""
    if not jail_root.startswith("/"):
        raise ValueError("jail_root must be an absolute POSIX path")
    jail_norm = posixpath.normpath(jail_root)

    if requested_path.startswith("/"):
        if jail_norm != "/" and (requested_path == jail_norm or requested_path.startswith(jail_norm + "/")):
            full_norm = posixpath.normpath(requested_path)
            if not (full_norm == jail_norm or full_norm.startswith(jail_norm + "/")):
                return {
                    "allowed": False,
                    "resolved_path": full_norm,
                    "host_path": full_norm,
                    "errno": 13,
                    "error": "EACCES: path escapes jail_root",
                }
            rel = posixpath.relpath(full_norm, jail_norm)
            container_norm = "/" if rel == "." else "/" + rel
        else:
            container_norm = posixpath.normpath(requested_path)
            full_norm = posixpath.normpath(posixpath.join(jail_norm, container_norm.lstrip("/")))
    else:
        full_norm = posixpath.normpath(posixpath.join(jail_norm, requested_path))
        if jail_norm != "/" and not (full_norm == jail_norm or full_norm.startswith(jail_norm + "/")):
            return {
                "allowed": False,
                "resolved_path": full_norm,
                "host_path": full_norm,
                "errno": 13,
                "error": "EACCES: path escapes jail_root",
            }
        rel = posixpath.relpath(full_norm, jail_norm)
        container_norm = "/" if rel == "." else "/" + rel

    if write and read_only_root:
        in_writable = False
        for mount in writable_mounts:
            m_norm = posixpath.normpath(mount)
            if container_norm == m_norm or container_norm.startswith(m_norm + "/"):
                in_writable = True
                break
        if not in_writable:
            return {
                "allowed": False,
                "resolved_path": container_norm,
                "host_path": full_norm,
                "errno": 30,
                "error": "EROFS: Read-only file system",
            }

    return {
        "allowed": True,
        "resolved_path": container_norm,
        "host_path": full_norm,
        "errno": 0,
        "error": None,
    }
```

</details>
