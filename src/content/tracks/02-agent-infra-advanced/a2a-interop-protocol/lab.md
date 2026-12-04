---
noteTitle: 动手实验代码
order: 1
---

# A2A 跨智能体互操作 · 动手实验代码

## Lab Kata · A2A Agent Card 发现、异步 Task 状态机与 JSON-RPC 服务器 (`a2a-interop-protocol`)

- **硬件适配**：
  - Tier 0 (纯 Python stdlib，零外部依赖)：手写兼容 A2A 核心协议的 Agent Card 校验器、按技能/流式/模态筛选的发现引擎、严格终态保护的 `A2ATaskStore`（含 `Artifact` 分块拼装）与 `A2AJsonRpcServer`（支持 `message/send`、`input-required` 多轮续跑、`tasks/get`、`tasks/cancel`）。
- **文件清单**：
  - `exercise.py`：红→绿 TDD Kata 骨架（含 `# TODO(Kata)`）
  - `solution.py`：参考实现（供 `--mode solution` 验证）
  - `test_correctness.py`：5 项自动化正确性测试（通过 `LAB_TARGET` 切换目标）
  - `bugs.py`：生产故障注入演练（终态 Task 晚到重试触发“僵尸复活”事故 + 同步黑盒包装丢失 `input-required` 多轮协商）

## Red → Green → Refactor 通关流程

```bash
## 1. 确认初始 RED [TODO]
python scripts/run-labs.py --node a2a-interop-protocol

## 2. 编辑 ./labs/exercise.py，补全全部 TODO
## 3. 再次运行直到 5/5 PASS（GREEN）
python scripts/run-labs.py --node a2a-interop-protocol

## 4. 演练终态覆盖与同步封装失效事故
python scripts/run-labs.py --node a2a-interop-protocol --mode bugs
```

## 三阶渐进提示（卡壳再点开）

<details>
<summary>提示 1：Agent Card 校验与多条件发现排序</summary>

1. `validate_agent_card` 需检查 `name`/`url`/`version` 均为非空字符串且 `url` 以 `http://` 或 `https://` 开头；`skills` 为非空列表且每个 skill 具备非空字符串 `id`、`name` 与非空字符串列表 `tags`。
2. `discover_matching_agents` 先跳过未通过 `validate_agent_card` 的非法名片；检查 `require_streaming` 时核对 `card.get("capabilities", {}).get("streaming") is True`；检查 `required_input_mode` 时优先看 skill 自身的 `inputModes`，缺失时回退到 `card.get("defaultInputModes", [])`。最后按 `card["name"]` 升序稳定排序返回。

</details>

<details>
<summary>提示 2：`A2ATaskStore` 严格状态转换表与 Artifact 增量拼装</summary>

- 定义合法转换表：
  - `submitted` -> `{"working", "canceled", "rejected", "failed"}`
  - `working` -> `{"input-required", "auth-required", "completed", "failed", "canceled"}`
  - `input-required` / `auth-required` -> `{"working", "canceled", "failed"}`
  - 四大终态（`completed` / `failed` / `canceled` / `rejected`）允许的下一状态为空集 `set()`！
- `add_artifact` 校验每个 part 的 `kind` 必在 `{"text", "file", "data"}` 中；当 `append=True` 且已有同 `artifactId` 时，将新 `parts` 直接追加到该 Artifact 的 `parts` 列表中。

</details>

<details>
<summary>提示 3：`A2AJsonRpcServer.handle_request` 的多轮 `input-required` 续跑与错误码</summary>

- `jsonrpc != "2.0"` 或缺少 `method` -> 返回错误码 `-32600`；未知方法 -> `-32601`；缺必要参数 -> `-32602`；任务不存在 -> `-32001`；非法状态迁移（如向已 `completed` 任务发 `message/send` 或 `tasks/cancel`） -> `-32002`。
- 处理 `message/send` 时：若 `taskId` 不存在则新建并 `submitted -> working`；若已存在且处于 `input-required` 则追加消息到 `history` 并 `input-required -> working`；再调用 `self.handler(task, message)` 依据返回的 `state`、`status_message`、`artifacts` 写入产物并完成本次状态跃迁。

</details>

## `exercise.py`

```python
"""Kata Exercise: A2A Agent Card Discovery, Async Task FSM & JSON-RPC Server (`a2a-interop-protocol`).

Run tests:
    python scripts/run-labs.py --node a2a-interop-protocol
"""

from __future__ import annotations

from typing import Any, Callable

TERMINAL_STATES: set[str] = {"completed", "failed", "canceled", "rejected"}

VALID_TRANSITIONS: dict[str, set[str]] = {
    "submitted": {"working", "canceled", "rejected", "failed"},
    "working": {"input-required", "auth-required", "completed", "failed", "canceled"},
    "input-required": {"working", "canceled", "failed"},
    "auth-required": {"working", "canceled", "failed"},
}

VALID_PART_KINDS: set[str] = {"text", "file", "data"}


def validate_agent_card(card: dict[str, Any]) -> list[str]:
    """Validate an A2A Agent Card (`/.well-known/agent-card.json`).

    Rules (return list of error strings; empty list means valid):
      - `name`, `url`, `version` must be non-empty strings.
      - `url` must start with `http://` or `https://`.
      - `capabilities` (if present) must be a dict.
      - `skills` must be a non-empty list of dicts, each having non-empty string `id`,
        non-empty string `name`, and a non-empty list of non-empty string `tags`.
    """
    # TODO(Kata): Validate required A2A Agent Card metadata and skills schema.
    raise NotImplementedError("TODO(Kata): implement validate_agent_card")


def discover_matching_agents(
    cards: list[dict[str, Any]],
    required_tag: str,
    require_streaming: bool = False,
    required_input_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Filter valid Agent Cards matching tag, streaming capability, and input MIME mode.

    - Skip any card that fails `validate_agent_card(card)`.
    - If `require_streaming` is True, require `card.get("capabilities", {}).get("streaming") is True`.
    - A card matches if at least one skill contains `required_tag` (case-insensitive) AND,
      when `required_input_mode` is given, that skill's `inputModes` (falling back to
      `card.get("defaultInputModes", [])`) contains `required_input_mode`.
    - Return matched cards sorted ascending by `card["name"]`.
    """
    # TODO(Kata): Implement A2A capability & modality discovery across Agent Cards.
    raise NotImplementedError("TODO(Kata): implement discover_matching_agents")


class A2ATaskStore:
    """In-memory A2A Task store enforcing strict FSM transitions and Artifact reassembly."""

    def __init__(self) -> None:
        self._tasks: dict[str, dict[str, Any]] = {}

    def create_task(
        self,
        task_id: str,
        context_id: str,
        initial_message: dict[str, Any],
    ) -> dict[str, Any]:
        """Create a new task in `submitted` state. Raise ValueError on duplicate `task_id`."""
        # TODO(Kata): Initialize task record with status, history, state_history, and artifacts.
        raise NotImplementedError("TODO(Kata): implement A2ATaskStore.create_task")

    def get_task(self, task_id: str) -> dict[str, Any]:
        """Return task dict by `task_id` or raise KeyError if unknown."""
        # TODO(Kata): Retrieve task by id.
        raise NotImplementedError("TODO(Kata): implement A2ATaskStore.get_task")

    def transition(
        self,
        task_id: str,
        new_state: str,
        status_message: str | None = None,
    ) -> dict[str, Any]:
        """Transition task to `new_state` iff allowed by `VALID_TRANSITIONS`.

        Raise KeyError if `task_id` is missing, and ValueError on illegal transitions
        (especially any transition out of `TERMINAL_STATES`).
        Append `{"state": new_state, "message": status_message}` to `task["state_history"]`.
        """
        # TODO(Kata): Enforce strict FSM transition rules and record state history.
        raise NotImplementedError("TODO(Kata): implement A2ATaskStore.transition")

    def add_artifact(
        self,
        task_id: str,
        artifact_id: str,
        parts: list[dict[str, Any]],
        append: bool = False,
    ) -> dict[str, Any]:
        """Attach or stream-append an Artifact to a task.

        Rules:
          - Raise KeyError if `task_id` is missing.
          - Raise ValueError if task is in `canceled` or `rejected` state.
          - Raise ValueError if `parts` is empty or any part lacks valid `kind` in `VALID_PART_KINDS`.
          - If `append=True` and an artifact with `artifact_id` already exists on this task,
            extend its `parts` list in place; otherwise append a new artifact
            `{"artifactId": artifact_id, "parts": list(parts)}`.
        """
        # TODO(Kata): Validate multimodal Parts and support streaming artifact chunk append.
        raise NotImplementedError("TODO(Kata): implement A2ATaskStore.add_artifact")


class A2AJsonRpcServer:
    """Minimal A2A-compatible JSON-RPC 2.0 dispatcher with multi-turn `input-required` support."""

    def __init__(
        self,
        agent_card: dict[str, Any],
        handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        store: A2ATaskStore | None = None,
    ) -> None:
        self.agent_card = agent_card
        self.handler = handler
        self.store = store if store is not None else A2ATaskStore()

    def handle_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a JSON-RPC 2.0 request.

        Error codes:
          - `-32600`: invalid request (`jsonrpc != "2.0"` or missing/non-str `method`)
          - `-32601`: unknown method
          - `-32602`: missing/invalid params
          - `-32001`: task not found
          - `-32002`: illegal task state transition (e.g., terminal task cannot be resumed/canceled)

        Supported methods:
          - `agent/authenticatedExtendedCard` -> returns `self.agent_card`
          - `message/send` -> params `{taskId, contextId, message}`:
              * New `taskId`: create task (`submitted`) -> transition `working`
              * Existing `taskId` in `input-required`: append `message` to `history` -> transition `working`
              * Existing `taskId` in any other state: return error `-32002`
              * Invoke `result = self.handler(task, message)` returning:
                `{"state": str, "status_message": str | None, "artifacts": list[dict] (optional)}`
                Attach any returned artifacts (`artifactId`, `parts`, optional `append`),
                then transition task to `result["state"]` and return updated task.
          - `tasks/get` -> params `{id}` (legacy alias: taskId) -> returns task
          - `tasks/cancel` -> params `{id}` (legacy alias: taskId) -> transitions task to `canceled` and returns task
        """
        # TODO(Kata): Implement A2A JSON-RPC 2.0 routing, multi-turn resume, and error mapping.
        raise NotImplementedError("TODO(Kata): implement A2AJsonRpcServer.handle_request")
```

## `test_correctness.py`

```python
import importlib
import os
import unittest

mod = importlib.import_module(os.environ.get("LAB_TARGET", "exercise"))
validate_agent_card = mod.validate_agent_card
discover_matching_agents = mod.discover_matching_agents
A2ATaskStore = mod.A2ATaskStore
A2AJsonRpcServer = mod.A2AJsonRpcServer


def sample_cards():
    return [
        {
            "name": "ZetaInvoiceAgent",
            "url": "https://zeta.example.com/a2a",
            "version": "1.2.0",
            "capabilities": {"streaming": True, "pushNotifications": True},
            "defaultInputModes": ["text/plain", "application/pdf"],
            "skills": [
                {"id": "inv-audit", "name": "Invoice Audit", "tags": ["finance", "invoice"]},
            ],
        },
        {
            "name": "AlphaFinanceAgent",
            "url": "https://alpha.example.com/a2a",
            "version": "2.0.0",
            "capabilities": {"streaming": False},
            "defaultInputModes": ["text/plain", "application/json"],
            "skills": [
                {
                    "id": "tax-check",
                    "name": "Tax Check",
                    "tags": ["Finance", "tax"],
                    "inputModes": ["application/pdf", "application/json"],
                },
            ],
        },
        {
            "name": "BrokenCard",
            "url": "ftp://invalid.example.com",
            "version": "",
            "skills": [],
        },
    ]


class TestA2AInteropProtocol(unittest.TestCase):
    def test_agent_card_validation_and_discovery(self):
        cards = sample_cards()
        self.assertEqual(validate_agent_card(cards[0]), [])
        self.assertEqual(validate_agent_card(cards[1]), [])
        self.assertGreaterEqual(len(validate_agent_card(cards[2])), 3)

        # Tag match (case-insensitive) + alphabetical sort
        all_fin = discover_matching_agents(cards, required_tag="finance")
        self.assertEqual([c["name"] for c in all_fin], ["AlphaFinanceAgent", "ZetaInvoiceAgent"])

        # Require streaming + application/pdf
        stream_pdf = discover_matching_agents(
            cards,
            required_tag="FINANCE",
            require_streaming=True,
            required_input_mode="application/pdf",
        )
        self.assertEqual([c["name"] for c in stream_pdf], ["ZetaInvoiceAgent"])

    def test_task_fsm_rejects_illegal_and_terminal_transitions(self):
        store = A2ATaskStore()
        t = store.create_task("t-1", "ctx-1", {"role": "user", "parts": [{"kind": "text", "text": "hi"}]})
        self.assertEqual(t["status"]["state"], "submitted")

        # Duplicate task_id rejected
        with self.assertRaises(ValueError):
            store.create_task("t-1", "ctx-1", {"role": "user", "parts": []})

        # Cannot jump submitted -> completed directly
        with self.assertRaises(ValueError):
            store.transition("t-1", "completed")

        store.transition("t-1", "working")
        store.transition("t-1", "completed", "finished")
        self.assertEqual(len(t["state_history"]), 3)

        # Terminal state must reject all further transitions (including cancel!)
        with self.assertRaises(ValueError):
            store.transition("t-1", "canceled")
        with self.assertRaises(ValueError):
            store.transition("t-1", "working")

    def test_artifact_multimodal_validation_and_streaming_append(self):
        store = A2ATaskStore()
        store.create_task("t-art", "ctx-2", {"role": "user", "parts": [{"kind": "text", "text": "gen report"}]})
        store.transition("t-art", "working")

        store.add_artifact("t-art", "report-1", [{"kind": "text", "text": "Part 1: "}], append=False)
        art = store.add_artifact(
            "t-art",
            "report-1",
            [{"kind": "text", "text": "Part 2"}, {"kind": "data", "data": {"total": 42}}],
            append=True,
        )
        self.assertEqual(len(art["parts"]), 3)
        self.assertEqual(len(store.get_task("t-art")["artifacts"]), 1)

        with self.assertRaises(ValueError):
            store.add_artifact("t-art", "bad", [{"kind": "executable_binary", "blob": "xxx"}])

        store.transition("t-art", "canceled")
        with self.assertRaises(ValueError):
            store.add_artifact("t-art", "late", [{"kind": "text", "text": "too late"}])

    def test_jsonrpc_multi_turn_input_required_and_completion(self):
        card = sample_cards()[0]

        def booking_handler(task, _msg):
            corpus = " ".join(p.get("text", "") for m in task["history"] for p in m.get("parts", []))
            if "date=" not in corpus:
                return {"state": "input-required", "status_message": "need date=YYYY-MM-DD", "artifacts": []}
            return {
                "state": "completed",
                "status_message": "booked",
                "artifacts": [
                    {
                        "artifactId": "ticket-01",
                        "parts": [{"kind": "data", "data": {"confirmed": True, "notes": corpus}}],
                    }
                ],
            }

        srv = A2AJsonRpcServer(card, booking_handler)

        # Turn 1: incomplete input -> pauses in input-required
        r1 = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "message/send",
                "params": {
                    "taskId": "job-100",
                    "contextId": "sess-9",
                    "message": {"role": "user", "parts": [{"kind": "text", "text": "book flight SFO->NRT"}]},
                },
            }
        )
        self.assertEqual(r1["result"]["status"]["state"], "input-required")

        # Turn 2: supply missing info on same taskId -> resumes and completes with Artifact
        r2 = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "message/send",
                "params": {
                    "taskId": "job-100",
                    "contextId": "sess-9",
                    "message": {"role": "user", "parts": [{"kind": "text", "text": "date=2026-08-10"}]},
                },
            }
        )
        self.assertEqual(r2["result"]["status"]["state"], "completed")
        self.assertEqual(len(r2["result"]["artifacts"]), 1)
        self.assertTrue(r2["result"]["artifacts"][0]["parts"][0]["data"]["confirmed"])

        # Turn 3: late retry or cancel against completed task -> JSON-RPC -32002 error
        r_late = srv.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": {"id": "job-100"}}
        )
        self.assertEqual(r_late["error"]["code"], -32002)

    def test_jsonrpc_cancel_and_error_codes(self):
        srv = A2AJsonRpcServer(sample_cards()[0], lambda t, m: {"state": "input-required"})
        self.assertEqual(srv.handle_request({"jsonrpc": "1.0", "id": 1, "method": "tasks/get"})["error"]["code"], -32600)
        self.assertEqual(srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "unknown/op"})["error"]["code"], -32601)
        self.assertEqual(
            srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tasks/get", "params": {"id": "missing"}})[
                "error"
            ]["code"],
            -32001,
        )

        # Create an input-required task and cleanly cancel it
        srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "message/send",
                "params": {"taskId": "job-c", "contextId": "c", "message": {"role": "user", "parts": []}},
            }
        )
        rc = srv.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tasks/cancel", "params": {"id": "job-c"}})
        self.assertEqual(rc["result"]["status"]["state"], "canceled")
        ext = srv.handle_request({"jsonrpc": "2.0", "id": 6, "method": "agent/authenticatedExtendedCard"})
        self.assertEqual(ext["result"]["name"], "ZetaInvoiceAgent")


if __name__ == "__main__":
    unittest.main()
```

## `bugs.py`

```python
"""Fault-Injection Drill for `a2a-interop-protocol`.

Demonstrates two real cross-agent protocol failure modes:
  1. Terminal-state "zombie resurrection" when a naive store allows a late timeout-retry
     `tasks/cancel` to overwrite an already-`completed` billing task.
  2. Loss of `input-required` negotiation & task identity when wrapping an autonomous
     remote agent as a stateless one-shot RPC instead of an A2A Task FSM.

Run directly:
    python scripts/run-labs.py --node a2a-interop-protocol --mode bugs
"""

from __future__ import annotations

from solution import A2AJsonRpcServer


def drill_terminal_state_zombie_resurrection() -> None:
    print("=== [Bug 1] Terminal-State Zombie Resurrection on Late Retry `tasks/cancel` ===")
    # BUGGY naive dict store without FSM guard
    naive_task = {"id": "pay-77", "state": "completed", "charged_usd": 500}
    # Late cancel packet arrives after payment already completed!
    naive_task["state"] = "canceled"
    print(
        f"  BUGGY naive store overwrote completed billing task -> state={naive_task['state']} "
        f"while charged_usd={naive_task['charged_usd']} (split-brain billing bug!)"
    )
    assert naive_task["state"] == "canceled"

    # FIXED A2AJsonRpcServer rejects cancel on terminal task with -32002
    card = {
        "name": "BillingAgent",
        "url": "https://billing.example/a2a",
        "version": "1.0.0",
        "skills": [{"id": "pay", "name": "Pay", "tags": ["billing"]}],
    }
    srv = A2AJsonRpcServer(
        card,
        lambda t, m: {
            "state": "completed",
            "status_message": "charged 500 USD",
            "artifacts": [{"artifactId": "rcpt-1", "parts": [{"kind": "data", "data": {"charged_usd": 500}}]}],
        },
    )
    srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "message/send",
            "params": {"taskId": "pay-77", "contextId": "c1", "message": {"role": "user", "parts": []}},
        }
    )
    late_cancel = srv.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tasks/cancel", "params": {"id": "pay-77"}}
    )
    final_state = srv.store.get_task("pay-77")["status"]["state"]
    print(
        f"  FIXED A2A server rejected late cancel: error={late_cancel['error']} | "
        f"preserved state={final_state}\n"
    )
    assert late_cancel["error"]["code"] == -32002 and final_state == "completed"


def drill_stateless_wrapper_loses_input_required() -> None:
    print("=== [Bug 2] Stateless One-Shot Wrapper Fails on `input-required` vs A2A Task Resume ===")

    def stateless_tool_call(prompt: str) -> str:
        # BUG: no taskId/history -> each turn forgets previous constraints!
        if "passport=" in prompt and "destination=" in prompt:
            return "APPROVED"
        return "ERROR: missing required field"

    r_turn1 = stateless_tool_call("destination=Japan")
    r_turn2 = stateless_tool_call("passport=E1234567")  # forgot destination=Japan!
    print(f"  BUGGY stateless wrapper: turn1='{r_turn1}' | turn2='{r_turn2}' (lost prior turn context!)")
    assert r_turn2.startswith("ERROR")

    card = {
        "name": "VisaAgent",
        "url": "https://visa.example/a2a",
        "version": "1.0.0",
        "skills": [{"id": "visa", "name": "Visa", "tags": ["travel"]}],
    }

    def visa_handler(task, _msg):
        merged = " ".join(p["text"] for m in task["history"] for p in m["parts"])
        if "passport=" not in merged:
            return {"state": "input-required", "status_message": "need passport=<id>"}
        return {
            "state": "completed",
            "status_message": "visa issued",
            "artifacts": [{"artifactId": "visa-pdf", "parts": [{"kind": "text", "text": f"APPROVED ({merged})"}]}],
        }

    srv = A2AJsonRpcServer(card, visa_handler)
    a1 = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "message/send",
            "params": {
                "taskId": "visa-1",
                "contextId": "trip-9",
                "message": {"role": "user", "parts": [{"kind": "text", "text": "destination=Japan"}]},
            },
        }
    )
    a2 = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "message/send",
            "params": {
                "taskId": "visa-1",
                "contextId": "trip-9",
                "message": {"role": "user", "parts": [{"kind": "text", "text": "passport=E1234567"}]},
            },
        }
    )
    print(
        f"  FIXED A2A stateful task: turn1={a1['result']['status']['state']} -> "
        f"turn2={a2['result']['status']['state']} | artifact={a2['result']['artifacts'][0]['parts'][0]['text']}\n"
    )
    assert a1["result"]["status"]["state"] == "input-required"
    assert a2["result"]["status"]["state"] == "completed"


if __name__ == "__main__":
    drill_terminal_state_zombie_resurrection()
    drill_stateless_wrapper_loses_input_required()
    print("All a2a-interop-protocol fault-injection drills observed and verified.")
```

## `solution.py`（参考实现，建议先独立完成 `exercise.py`）

<details><summary>点击展开完整参考实现</summary>

```python
"""Reference Solution: A2A Agent Card Discovery, Async Task FSM & JSON-RPC Server (`a2a-interop-protocol`)."""

from __future__ import annotations

import copy
from typing import Any, Callable

TERMINAL_STATES: set[str] = {"completed", "failed", "canceled", "rejected"}

VALID_TRANSITIONS: dict[str, set[str]] = {
    "submitted": {"working", "canceled", "rejected", "failed"},
    "working": {"input-required", "auth-required", "completed", "failed", "canceled"},
    "input-required": {"working", "canceled", "failed"},
    "auth-required": {"working", "canceled", "failed"},
}

VALID_PART_KINDS: set[str] = {"text", "file", "data"}


def validate_agent_card(card: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(card, dict):
        return ["card must be a dict"]

    for field in ("name", "url", "version"):
        val = card.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing or invalid string field: {field}")

    url = card.get("url")
    if isinstance(url, str) and url.strip() and not (url.startswith("http://") or url.startswith("https://")):
        errors.append("url must start with http:// or https://")

    if "capabilities" in card and not isinstance(card["capabilities"], dict):
        errors.append("capabilities must be a dict")

    skills = card.get("skills")
    if not isinstance(skills, list) or len(skills) == 0:
        errors.append("skills must be a non-empty list")
    else:
        for idx, skill in enumerate(skills):
            if not isinstance(skill, dict):
                errors.append(f"skills[{idx}] must be a dict")
                continue
            for sf in ("id", "name"):
                sv = skill.get(sf)
                if not isinstance(sv, str) or not sv.strip():
                    errors.append(f"skills[{idx}] missing valid {sf}")
            tags = skill.get("tags")
            if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
                errors.append(f"skills[{idx}] must have non-empty string tags")

    return errors


def discover_matching_agents(
    cards: list[dict[str, Any]],
    required_tag: str,
    require_streaming: bool = False,
    required_input_mode: str | None = None,
) -> list[dict[str, Any]]:
    target_tag = required_tag.strip().lower()
    matched: list[dict[str, Any]] = []

    for card in cards:
        if validate_agent_card(card):
            continue
        if require_streaming and card.get("capabilities", {}).get("streaming") is not True:
            continue

        default_modes = card.get("defaultInputModes", [])
        skill_ok = False
        for skill in card["skills"]:
            tags_lower = {t.strip().lower() for t in skill["tags"]}
            if target_tag not in tags_lower:
                continue
            if required_input_mode is not None:
                modes = skill.get("inputModes", default_modes)
                if required_input_mode not in modes:
                    continue
            skill_ok = True
            break

        if skill_ok:
            matched.append(card)

    matched.sort(key=lambda c: str(c["name"]))
    return matched


class A2ATaskStore:
    """In-memory A2A Task store enforcing strict FSM transitions and Artifact reassembly."""

    def __init__(self) -> None:
        self._tasks: dict[str, dict[str, Any]] = {}

    def create_task(
        self,
        task_id: str,
        context_id: str,
        initial_message: dict[str, Any],
    ) -> dict[str, Any]:
        if task_id in self._tasks:
            raise ValueError(f"duplicate task_id: {task_id}")
        status = {"state": "submitted", "message": None}
        task: dict[str, Any] = {
            "id": task_id,
            "contextId": context_id,
            "status": status,
            "history": [initial_message],
            "state_history": [dict(status)],
            "artifacts": [],
        }
        self._tasks[task_id] = task
        return task

    def get_task(self, task_id: str) -> dict[str, Any]:
        if task_id not in self._tasks:
            raise KeyError(f"unknown task_id: {task_id}")
        return self._tasks[task_id]

    def transition(
        self,
        task_id: str,
        new_state: str,
        status_message: str | None = None,
    ) -> dict[str, Any]:
        task = self.get_task(task_id)
        cur = task["status"]["state"]
        allowed = VALID_TRANSITIONS.get(cur, set())
        if new_state not in allowed:
            raise ValueError(f"illegal transition: {cur} -> {new_state}")
        status = {"state": new_state, "message": status_message}
        task["status"] = status
        task["state_history"].append(dict(status))
        return task

    def add_artifact(
        self,
        task_id: str,
        artifact_id: str,
        parts: list[dict[str, Any]],
        append: bool = False,
    ) -> dict[str, Any]:
        task = self.get_task(task_id)
        if task["status"]["state"] in {"canceled", "rejected"}:
            raise ValueError(f"cannot attach artifact to task in state {task['status']['state']}")
        if not parts:
            raise ValueError("artifact parts must be non-empty")
        for part in parts:
            if not isinstance(part, dict) or part.get("kind") not in VALID_PART_KINDS:
                raise ValueError(f"invalid part kind: {part}")

        if append:
            for existing in task["artifacts"]:
                if existing["artifactId"] == artifact_id:
                    existing["parts"].extend(parts)
                    return existing

        artifact = {"artifactId": artifact_id, "parts": list(parts)}
        task["artifacts"].append(artifact)
        return artifact


class A2AJsonRpcServer:
    """Minimal A2A-compatible JSON-RPC 2.0 dispatcher with multi-turn `input-required` support."""

    def __init__(
        self,
        agent_card: dict[str, Any],
        handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        store: A2ATaskStore | None = None,
    ) -> None:
        self.agent_card = agent_card
        self.handler = handler
        self.store = store if store is not None else A2ATaskStore()

    @staticmethod
    def _ok(req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": copy.deepcopy(result)}

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def handle_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        req_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            return self._err(req_id, -32600, "Invalid Request: jsonrpc must be '2.0'")
        method = payload.get("method")
        if not isinstance(method, str) or not method:
            return self._err(req_id, -32600, "Invalid Request: missing method")
        params = payload.get("params") or {}
        if not isinstance(params, dict):
            return self._err(req_id, -32602, "Invalid params: expected dict")

        if method == "agent/authenticatedExtendedCard":
            return self._ok(req_id, self.agent_card)

        if method == "tasks/get":
            tid = params.get("id", params.get("taskId"))
            if not isinstance(tid, str) or not tid:
                return self._err(req_id, -32602, "Missing id")
            try:
                return self._ok(req_id, self.store.get_task(tid))
            except KeyError as exc:
                return self._err(req_id, -32001, str(exc))

        if method == "tasks/cancel":
            tid = params.get("id", params.get("taskId"))
            if not isinstance(tid, str) or not tid:
                return self._err(req_id, -32602, "Missing id")
            try:
                task = self.store.transition(tid, "canceled", "canceled by client")
                return self._ok(req_id, task)
            except KeyError as exc:
                return self._err(req_id, -32001, str(exc))
            except ValueError as exc:
                return self._err(req_id, -32002, str(exc))

        if method == "message/send":
            tid = params.get("taskId")
            cid = params.get("contextId")
            msg = params.get("message")
            if not (isinstance(tid, str) and tid and isinstance(cid, str) and cid and isinstance(msg, dict)):
                return self._err(req_id, -32602, "message/send requires taskId, contextId, and message")

            try:
                existing = self.store.get_task(tid)
            except KeyError:
                existing = None

            if existing is None:
                task = self.store.create_task(tid, cid, msg)
                self.store.transition(tid, "working", "started")
            else:
                if existing["status"]["state"] != "input-required":
                    return self._err(
                        req_id,
                        -32002,
                        f"task {tid} in state {existing['status']['state']} cannot accept message",
                    )
                existing["history"].append(msg)
                task = self.store.transition(tid, "working", "resumed with client input")

            outcome = self.handler(task, msg)
            for art in outcome.get("artifacts", []):
                self.store.add_artifact(
                    tid,
                    artifact_id=art["artifactId"],
                    parts=art["parts"],
                    append=bool(art.get("append", False)),
                )
            try:
                updated = self.store.transition(
                    tid,
                    outcome["state"],
                    outcome.get("status_message"),
                )
            except ValueError as exc:
                return self._err(req_id, -32002, str(exc))
            return self._ok(req_id, updated)

        return self._err(req_id, -32601, f"Method not found: {method}")
```

</details>
