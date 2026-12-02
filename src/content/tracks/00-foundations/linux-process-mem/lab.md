---
noteTitle: 动手实验代码
order: 1
---

# Linux 进程与虚拟内存 · 动手实验代码

## Lab Kata · 虚拟内存页表、CoW 与 OOM 诊断器 (`linux-process-mem`)

- **硬件要求**：Tier 0（纯 CPU，Python 3.10+ 标准库，Windows / Linux / macOS 全平台免 root 可跑）
- **文件清单**：
  - `exercise.py`：你的红→绿 TDD Kata 骨架（`PageTableMMU`、`compute_pss_mb`、`diagnose_oom_candidates`）
  - `solution.py`：参考实现（供 `--mode solution` 对照）
  - `test_correctness.py`：5 项自动化正确性测试（按需分页、SIGSEGV 拦截、fork CoW、PSS 对账、OOM 137 选杀）
  - `bugs.py`：故障注入演练（`DataLoader fork()` CoW 内存爆炸 + 多卡 `mmap` 误把 RSS 直接相加）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node linux-process-mem

## 2. 编辑 ./labs/exercise.py，补全 PageTableMMU 与 OOM 诊断逻辑
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node linux-process-mem

## 4. 运行故障注入演练，观察 CoW 放大 5x 与 RSS/PSS 差异
python scripts/run-labs.py --node linux-process-mem --mode bugs

## 5. 对照参考答案
python scripts/run-labs.py --node linux-process-mem --mode solution --no-record
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：Demand Paging 与页表地址拆分</summary>

`mmap_anonymous` 只登记虚拟地址区间（`vsz_bytes` 增长），不往页表字典 `_pte` 里插记录（`rss_bytes` 保持 0）。直到 `translate(va)` 时才做 `vpn, offset = divmod(va, self.page_size)`：若 `vpn` 不在 `_pte` 中，分配一个新的物理页帧号 `pfn`，`minor_faults += 1`，物理地址为 `pfn * self.page_size + offset`。

</details>

<details>
<summary>提示 2：`fork_cow()` 如何保证父子进程共享再分裂？</summary>

父子进程需要共用同一个物理页帧号分配器（如递增计数器对象）。`fork_cow()` 时把父进程已有可写 PTE 标记 `cow = True`，子进程复制相同 `pfn` 且同样标 `cow = True`；后续读操作直接命中共享 `pfn`，首次写操作发现 `pte.cow` 时才分配全新的 `new_pfn`，并递增 `minor_faults` 与 `cow_faults`。

</details>

<details>
<summary>提示 3：Linux OOM Score 与 PSS 预算公式</summary>

- `PSS = (rss_mb - shared_mb) + shared_mb / num_sharers`；全机真实物理内存占用看 `sum(PSS)` 而非 `sum(RSS)`。
- `oom_score_adj <= -1000` 的进程免疫 OOM Killer，不应进入候选击杀榜；其余进程得分 `max(0, min(1000, round((rss_mb / total_ram_mb) * 1000) + oom_score_adj))`，超预算时杀得分最高者并返回 Linux `SIGKILL` 退出码 `137`。

</details>

## `exercise.py`

```python
"""Stage 0C Kata Exercise: Virtual-to-Physical Page Table MMU, CoW & OOM Diagnostics.

Run tests (starts RED until you implement the TODOs):
    python scripts/run-labs.py --node linux-process-mem
Compare with reference solution:
    python scripts/run-labs.py --node linux-process-mem --mode solution
Run fault-injection drill:
    python scripts/run-labs.py --node linux-process-mem --mode bugs
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProcessMemInfo:
    pid: int
    name: str
    rss_mb: float
    shared_mb: float = 0.0
    oom_score_adj: int = 0
    num_sharers: int = 1


class PageTableMMU:
    """Software simulator of Linux demand paging, virtual-to-physical translation, and fork() CoW.

    Requirements:
    - `mmap_anonymous(va_start, size_bytes, *, writable=True) -> int`:
      Validate page alignment & non-overlap, reserve VMA (`vsz_bytes` grows), do NOT allocate physical pages yet.
    - `translate(va, *, write=False) -> dict`:
      Raise `PermissionError` if `va` is unmapped or writing to read-only VMA.
      Split `vpn, offset = divmod(va, self.page_size)`.
      If `vpn` not resident: allocate physical frame (`minor_faults += 1`, `fault="minor_demand_page"`).
      If `write` and PTE has `cow=True`: allocate private frame (`minor_faults += 1`, `cow_faults += 1`, `fault="cow"`).
      Return `{"va", "pa", "vpn", "pfn", "offset", "fault"}` where `pa = pfn * page_size + offset`.
    - `fork_cow() -> PageTableMMU`:
      Return a child MMU sharing VMAs and physical frames (`pfn`) with writable resident pages marked `cow=True`
      on BOTH parent and child (zero new physical frames allocated until either side writes!).
    - `memory_stats() -> dict[str, int]`:
      Return `{"vsz_bytes", "rss_bytes", "resident_pages", "minor_faults", "cow_faults"}`.
    """

    def __init__(self, page_size: int = 4096) -> None:
        self.page_size = page_size
        self.minor_faults = 0
        self.cow_faults = 0

    def mmap_anonymous(self, va_start: int, size_bytes: int, *, writable: bool = True) -> int:
        # TODO(Kata): Reserve aligned VMA without allocating physical page frames.
        raise NotImplementedError("TODO(Kata): implement PageTableMMU.mmap_anonymous()")

    def translate(self, va: int, *, write: bool = False) -> dict:
        # TODO(Kata): Implement VA->PA translation with demand paging and CoW fault handling.
        raise NotImplementedError("TODO(Kata): implement PageTableMMU.translate()")

    def fork_cow(self) -> "PageTableMMU":
        # TODO(Kata): Clone page table entries with CoW sharing of physical frames.
        raise NotImplementedError("TODO(Kata): implement PageTableMMU.fork_cow()")

    def memory_stats(self) -> dict[str, int]:
        # TODO(Kata): Return VSZ, RSS, resident_pages, minor_faults, and cow_faults.
        raise NotImplementedError("TODO(Kata): implement PageTableMMU.memory_stats()")


def compute_pss_mb(proc: ProcessMemInfo) -> float:
    """Compute Proportional Set Size: `(rss_mb - shared_mb) + shared_mb / num_sharers`."""
    # TODO(Kata): Validate inputs and compute proportional shared memory footprint.
    raise NotImplementedError("TODO(Kata): implement compute_pss_mb()")


def diagnose_oom_candidates(
    processes: list[ProcessMemInfo],
    total_ram_mb: float,
    memory_limit_mb: float | None = None,
) -> dict:
    """Evaluate process PSS memory budget and rank Linux OOM Killer candidates.

    Rules:
    - `oom_score_adj <= -1000` => immune (excluded from killable candidates).
    - Otherwise `oom_score = max(0, min(1000, round((rss_mb / total_ram_mb) * 1000) + oom_score_adj))`.
    - Sort killable candidates by `(-oom_score, -rss_mb, pid)`.
    - `over_budget = total_pss_mb > (memory_limit_mb or total_ram_mb)`.
    - If `over_budget` and a killable candidate exists, select top candidate with `exit_code = 137`; else `0`.
    """
    # TODO(Kata): Compute total RSS/PSS, OOM scores, victim selection, and exit code 137.
    raise NotImplementedError("TODO(Kata): implement diagnose_oom_candidates()")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
PageTableMMU = mod.PageTableMMU
ProcessMemInfo = mod.ProcessMemInfo
compute_pss_mb = mod.compute_pss_mb
diagnose_oom_candidates = mod.diagnose_oom_candidates


class TestLinuxProcessMem(unittest.TestCase):
    def test_demand_paging_vsz_vs_rss_and_translation(self):
        mmu = PageTableMMU(page_size=4096)
        aligned = mmu.mmap_anonymous(0x10000, 1024 * 1024)  # 1 MiB VMA
        self.assertEqual(aligned, 1024 * 1024)

        stats0 = mmu.memory_stats()
        self.assertEqual(stats0["vsz_bytes"], 1024 * 1024)
        self.assertEqual(stats0["rss_bytes"], 0)
        self.assertEqual(stats0["minor_faults"], 0)

        # First touch inside page 0 -> minor demand-page fault
        r1 = mmu.translate(0x10042, write=True)
        self.assertEqual(r1["fault"], "minor_demand_page")
        self.assertEqual(r1["offset"], 0x42)
        self.assertEqual(r1["pa"], r1["pfn"] * 4096 + 0x42)

        # Second touch inside the SAME page -> hit, no new page allocated
        r2 = mmu.translate(0x10FFF, write=False)
        self.assertIsNone(r2["fault"])
        self.assertEqual(r2["pfn"], r1["pfn"])

        stats1 = mmu.memory_stats()
        self.assertEqual(stats1["rss_bytes"], 4096)
        self.assertEqual(stats1["minor_faults"], 1)

    def test_segfault_on_unmapped_or_readonly_write(self):
        mmu = PageTableMMU(page_size=4096)
        mmu.mmap_anonymous(0x20000, 4096, writable=False)

        # Reading read-only page succeeds
        r = mmu.translate(0x20010, write=False)
        self.assertEqual(r["fault"], "minor_demand_page")

        # Writing read-only page triggers SIGSEGV (PermissionError)
        with self.assertRaises(PermissionError):
            mmu.translate(0x20010, write=True)

        # Accessing unmapped VA triggers SIGSEGV
        with self.assertRaises(PermissionError):
            mmu.translate(0x90000, write=False)

    def test_fork_cow_shares_frames_until_write(self):
        parent = PageTableMMU(page_size=4096)
        parent.mmap_anonymous(0x10000, 8192, writable=True)
        p0 = parent.translate(0x10000, write=True)
        p1 = parent.translate(0x11000, write=True)

        child = parent.fork_cow()
        # Read in child shares exact physical frame with zero CoW fault
        c0_read = child.translate(0x10008, write=False)
        self.assertEqual(c0_read["pfn"], p0["pfn"])
        self.assertIsNone(c0_read["fault"])

        # Write in child breaks CoW only on page 0; page 1 stays shared!
        c0_write = child.translate(0x10008, write=True)
        self.assertEqual(c0_write["fault"], "cow")
        self.assertNotEqual(c0_write["pfn"], p0["pfn"])
        self.assertEqual(child.memory_stats()["cow_faults"], 1)

        c1_read = child.translate(0x11004, write=False)
        self.assertEqual(c1_read["pfn"], p1["pfn"])

    def test_pss_accounting_and_oom_killer_selection(self):
        # 4 workers mmap-sharing a 12,000 MB safetensors model + small private heaps
        workers = [
            ProcessMemInfo(pid=101, name="sshd", rss_mb=500.0, shared_mb=0.0, oom_score_adj=-1000),
            ProcessMemInfo(pid=201, name="tp-rank-0", rss_mb=13000.0, shared_mb=12000.0, oom_score_adj=0, num_sharers=4),
            ProcessMemInfo(pid=202, name="tp-rank-1", rss_mb=13000.0, shared_mb=12000.0, oom_score_adj=0, num_sharers=4),
            ProcessMemInfo(pid=203, name="tp-rank-2", rss_mb=13000.0, shared_mb=12000.0, oom_score_adj=0, num_sharers=4),
            ProcessMemInfo(pid=204, name="tp-rank-3", rss_mb=13000.0, shared_mb=12000.0, oom_score_adj=0, num_sharers=4),
        ]
        # True PSS per worker = 1000 private + 12000/4 shared = 4000 MB; total PSS = 16500 MB (vs RSS sum 52500 MB!)
        self.assertAlmostEqual(compute_pss_mb(workers[1]), 4000.0, places=3)

        ok_report = diagnose_oom_candidates(workers, total_ram_mb=32000.0, memory_limit_mb=20000.0)
        self.assertFalse(ok_report["over_budget"])
        self.assertEqual(ok_report["exit_code"], 0)
        self.assertIsNone(ok_report["victim_pid"])
        self.assertAlmostEqual(ok_report["total_pss_mb"], 16500.0, places=2)
        self.assertAlmostEqual(ok_report["total_rss_mb"], 52500.0, places=2)

    def test_oom_score_adj_immunity_and_victim_exit_137(self):
        procs = [
            ProcessMemInfo(pid=1, name="critical-db", rss_mb=20000.0, oom_score_adj=-1000),  # immune!
            ProcessMemInfo(pid=42, name="vllm-engine", rss_mb=8000.0, oom_score_adj=-200),
            ProcessMemInfo(pid=99, name="rogue-loader", rss_mb=6000.0, oom_score_adj=300),
        ]
        report = diagnose_oom_candidates(procs, total_ram_mb=32000.0, memory_limit_mb=24000.0)
        self.assertTrue(report["over_budget"])
        self.assertEqual(report["exit_code"], 137)
        self.assertEqual(report["victim_pid"], 99)
        self.assertEqual(report["victim_name"], "rogue-loader")
        # Ensure oom_score_adj=-1000 process is never in ranked_candidates
        self.assertNotIn(1, [c["pid"] for c in report["ranked_candidates"]])


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `linux-process-mem`.

Demonstrates two real Linux memory pitfalls in AI training/inference:
  1. PyTorch DataLoader `fork()` CoW memory explosion (modifying Python refcounts dirties shared pages).
  2. Summing `RSS` instead of `PSS` across TP workers sharing `mmap` weights -> false OOM panic,
     plus ignoring `oom_score_adj=-1000` protection.

Run directly:
    python scripts/run-labs.py --node linux-process-mem --mode bugs
"""

from __future__ import annotations

from solution import PageTableMMU, ProcessMemInfo, diagnose_oom_candidates


def drill_dataloader_fork_cow_explosion() -> None:
    print("=== [Bug 1] DataLoader `fork()` Copy-on-Write explosion when touching shared Python objects ===")
    parent = PageTableMMU(page_size=4096)
    num_pages = 32
    parent.mmap_anonymous(0x100000, num_pages * 4096, writable=True)
    for p in range(num_pages):
        parent.translate(0x100000 + p * 4096, write=True)

    # Fork 4 DataLoader workers
    workers = [parent.fork_cow() for _ in range(4)]

    # Case A (GOOD - NumPy/mmap read-only): zero writes -> all 5 processes share the exact same 32 frames
    unique_frames_readonly = {
        parent.translate(0x100000 + p * 4096, write=False)["pfn"] for p in range(num_pages)
    }
    for w in workers:
        for p in range(num_pages):
            unique_frames_readonly.add(w.translate(0x100000 + p * 4096, write=False)["pfn"])

    # Case B (BUG - Python list/dict ob_refcnt increments = writes on EVERY accessed page!)
    unique_frames_cow_storm = {
        parent.translate(0x100000 + p * 4096, write=False)["pfn"] for p in range(num_pages)
    }
    total_cow_faults = 0
    for w in workers:
        for p in range(num_pages):
            res = w.translate(0x100000 + p * 4096, write=True)
            unique_frames_cow_storm.add(res["pfn"])
        total_cow_faults += w.memory_stats()["cow_faults"]

    print(f"  GOOD (read-only mmap/NumPy): physical frames used = {len(unique_frames_readonly)} (1.0x)")
    print(
        f"  BUG  (fork + Python refcnt): physical frames used = {len(unique_frames_cow_storm)} "
        f"({len(unique_frames_cow_storm)/num_pages:.1f}x, {total_cow_faults} CoW faults -> host OOM 137!)\n"
    )
    assert len(unique_frames_readonly) == num_pages
    assert len(unique_frames_cow_storm) == num_pages * 5


def drill_rss_sum_illusion_and_oom_score() -> None:
    print("=== [Bug 2] Summing RSS across 8 TP workers sharing 14 GB safetensors mmap ===")
    # 8 TP ranks each mmap the SAME 14,000 MB safetensors file + 1,000 MB private heap
    workers = [
        ProcessMemInfo(pid=1000 + i, name=f"tp-rank-{i}", rss_mb=15000.0, shared_mb=14000.0, num_sharers=8)
        for i in range(8)
    ]
    report = diagnose_oom_candidates(workers, total_ram_mb=64000.0, memory_limit_mb=48000.0)
    print(f"  BUGGY naive sum(RSS) = {report['total_rss_mb']:8.1f} MB  <- looks like 120 GB OOM on 64 GB host!")
    print(f"  FIXED true  sum(PSS) = {report['total_pss_mb']:8.1f} MB  <- actual physical RAM is only 22 GB (safe!)")
    assert report["total_rss_mb"] > 64000.0
    assert report["total_pss_mb"] == 22000.0
    assert not report["over_budget"]


if __name__ == "__main__":
    drill_dataloader_fork_cow_explosion()
    drill_rss_sum_illusion_and_oom_score()
    print("\nAll linux-process-mem fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Stage 0C Reference Solution: Virtual-to-Physical Page Table MMU, CoW & OOM Diagnostics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _VMA:
    start: int
    end: int
    writable: bool = True


@dataclass
class _PTE:
    pfn: int
    writable: bool = True
    cow: bool = False


class _FrameAllocator:
    """Shared physical page frame allocator across parent/child processes."""

    def __init__(self) -> None:
        self._next_pfn = 0

    def alloc(self) -> int:
        pfn = self._next_pfn
        self._next_pfn += 1
        return pfn


class PageTableMMU:
    """Software simulator of Linux demand paging, virtual-to-physical translation, and fork() CoW."""

    def __init__(self, page_size: int = 4096, _allocator: _FrameAllocator | None = None) -> None:
        if page_size <= 0 or (page_size & (page_size - 1)) != 0:
            raise ValueError("page_size must be a positive power of two")
        self.page_size = page_size
        self._allocator = _allocator if _allocator is not None else _FrameAllocator()
        self._vmas: list[_VMA] = []
        self._pte: dict[int, _PTE] = {}
        self.minor_faults: int = 0
        self.cow_faults: int = 0

    def mmap_anonymous(self, va_start: int, size_bytes: int, *, writable: bool = True) -> int:
        """Reserve a virtual memory area (VMA) without allocating physical frames (Demand Paging)."""
        if va_start < 0 or va_start % self.page_size != 0:
            raise ValueError("va_start must be non-negative and page-aligned")
        if size_bytes <= 0:
            raise ValueError("size_bytes must be > 0")

        num_pages = (size_bytes + self.page_size - 1) // self.page_size
        aligned_size = num_pages * self.page_size
        va_end = va_start + aligned_size

        for existing in self._vmas:
            if not (va_end <= existing.start or va_start >= existing.end):
                raise ValueError(f"VMA overlap with existing range [{existing.start:#x}, {existing.end:#x})")

        self._vmas.append(_VMA(start=va_start, end=va_end, writable=writable))
        return aligned_size

    def _find_vma(self, va: int) -> _VMA | None:
        for vma in self._vmas:
            if vma.start <= va < vma.end:
                return vma
        return None

    def translate(self, va: int, *, write: bool = False) -> dict:
        """Translate virtual address `va` to physical address, triggering demand paging or CoW."""
        vma = self._find_vma(va)
        if vma is None:
            raise PermissionError(f"SIGSEGV: unmapped virtual address {va:#x}")
        if write and not vma.writable:
            raise PermissionError(f"SIGSEGV: write to read-only mapping at {va:#x}")

        vpn, offset = divmod(va, self.page_size)
        fault_type: str | None = None

        if vpn not in self._pte:
            pfn = self._allocator.alloc()
            self._pte[vpn] = _PTE(pfn=pfn, writable=vma.writable, cow=False)
            self.minor_faults += 1
            fault_type = "minor_demand_page"
        elif write and self._pte[vpn].cow:
            # Copy-on-Write: break sharing and allocate a private physical frame
            new_pfn = self._allocator.alloc()
            self._pte[vpn] = _PTE(pfn=new_pfn, writable=True, cow=False)
            self.minor_faults += 1
            self.cow_faults += 1
            fault_type = "cow"

        pte = self._pte[vpn]
        pa = pte.pfn * self.page_size + offset
        return {
            "va": va,
            "pa": pa,
            "vpn": vpn,
            "pfn": pte.pfn,
            "offset": offset,
            "fault": fault_type,
        }

    def fork_cow(self) -> "PageTableMMU":
        """Clone address space with Linux Copy-on-Write semantics (zero new physical frames initially)."""
        child = PageTableMMU(page_size=self.page_size, _allocator=self._allocator)
        child._vmas = [_VMA(v.start, v.end, v.writable) for v in self._vmas]
        for vpn, pte in self._pte.items():
            if pte.writable:
                pte.cow = True
            child._pte[vpn] = _PTE(pfn=pte.pfn, writable=pte.writable, cow=pte.cow)
        return child

    def memory_stats(self) -> dict[str, int]:
        """Return VSZ, RSS, resident page count, and fault counters."""
        vsz = sum(v.end - v.start for v in self._vmas)
        rss = len(self._pte) * self.page_size
        return {
            "vsz_bytes": vsz,
            "rss_bytes": rss,
            "resident_pages": len(self._pte),
            "minor_faults": self.minor_faults,
            "cow_faults": self.cow_faults,
        }


@dataclass
class ProcessMemInfo:
    pid: int
    name: str
    rss_mb: float
    shared_mb: float = 0.0
    oom_score_adj: int = 0
    num_sharers: int = 1


def compute_pss_mb(proc: ProcessMemInfo) -> float:
    """Proportional Set Size: Private + Shared / num_sharers."""
    if proc.rss_mb < 0 or proc.shared_mb < 0 or proc.shared_mb > proc.rss_mb:
        raise ValueError("Invalid rss_mb / shared_mb values")
    if proc.num_sharers < 1:
        raise ValueError("num_sharers must be >= 1")
    private_mb = proc.rss_mb - proc.shared_mb
    return private_mb + (proc.shared_mb / proc.num_sharers)


def diagnose_oom_candidates(
    processes: list[ProcessMemInfo],
    total_ram_mb: float,
    memory_limit_mb: float | None = None,
) -> dict:
    """Evaluate process PSS memory budget and rank Linux OOM Killer candidates.

    Linux OOM score model:
      - If `oom_score_adj <= -1000`: process is immune (`unkillable=True`, `oom_score=0`).
      - Otherwise: `oom_score = clamp(0, 1000, round((rss_mb / total_ram_mb) * 1000) + oom_score_adj)`.
      - Budget check compares `total_pss_mb` (true physical footprint!) against `limit_mb`.
      - If `over_budget` and killable candidates exist, highest-score candidate is killed with exit code 137.
    """
    if total_ram_mb <= 0:
        raise ValueError("total_ram_mb must be > 0")
    limit_mb = total_ram_mb if memory_limit_mb is None else memory_limit_mb
    if limit_mb <= 0:
        raise ValueError("memory_limit_mb must be > 0")

    total_rss = 0.0
    total_pss = 0.0
    candidates: list[dict] = []

    for proc in processes:
        pss = compute_pss_mb(proc)
        total_rss += proc.rss_mb
        total_pss += pss

        if proc.oom_score_adj <= -1000:
            score = 0
            unkillable = True
        else:
            base = round((proc.rss_mb / total_ram_mb) * 1000)
            score = max(0, min(1000, base + proc.oom_score_adj))
            unkillable = False

        if not unkillable:
            candidates.append(
                {
                    "pid": proc.pid,
                    "name": proc.name,
                    "rss_mb": proc.rss_mb,
                    "pss_mb": round(pss, 3),
                    "oom_score": score,
                }
            )

    candidates.sort(key=lambda item: (-item["oom_score"], -item["rss_mb"], item["pid"]))
    over_budget = total_pss > limit_mb
    victim = candidates[0] if (over_budget and candidates) else None

    return {
        "total_rss_mb": round(total_rss, 3),
        "total_pss_mb": round(total_pss, 3),
        "limit_mb": limit_mb,
        "over_budget": over_budget,
        "victim_pid": victim["pid"] if victim else None,
        "victim_name": victim["name"] if victim else None,
        "exit_code": 137 if victim else 0,
        "ranked_candidates": candidates,
    }
```

</details>
