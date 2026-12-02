---
id: context-compiler
title: 上下文编译与预算治理
titleEn: Context Window Compiler
stage: 协议上下文层
stageEn: Protocol & Context
stageOrder: 2
order: 1
prereqs: [agent-loop-fsm]
crossPrereqs: []
status: todo
deliverable: 实现可控 Token 预算的 ContextCompiler，支持大输出外置句柄、摘要压缩并保前缀稳定
---

# 上下文编译与预算治理

> **核心定位**：Context Window 不是廉价无限的硬盘，而是 Agent 最昂贵、最稀缺的<strong>「L1 工作内存」</strong>。多轮工具调用极易诱发上下文膨胀、注意力退化（Context Rot）和 KV Cache 雪崩。将原始事件日志与每次发给 LLM 的 `messages` 彻底拆分为<strong>「存储层 vs 编译视图层」</strong>，并用编译器思维精确治理 Token 预算与前缀稳定性，是把 Agent 延迟、成本与准确率同时拉上正轨的核心工程。

## 0. 5 分钟零基础直觉（生活类比 + 极简可跑玩具）

- **一句话大白话本质**：大模型的上下文窗口就像一张很贵的小书桌，不能把 3000 行日志和每轮废话全堆上去，而是要像整理桌面一样“固定手册放最左、大厚资料存抽屉留编号、易变便签放最右”。
- **生活类比**：你去窗口办业务，如果每次补交 1 页材料都要把前面 20 页封面重写一遍（比如首页印了每秒变化的钟表时间），审核员就得从第 1 页重新逐字审一遍（缓存全失效）；如果前面 20 页纹丝不动、只把新便签贴在最后，审核员扫一眼最后 1 页就能秒过！
- **极简可跑玩具（16 行体验“大日志外置句柄 + 静态前缀不失效”）**：

```python
import hashlib

artifacts = {}
def externalize(text: str, limit: int = 40) -> str:
    if len(text) <= limit:
        return text
    h = "art_" + hashlib.sha256(text.encode()).hexdigest()[:8]
    artifacts[h] = text
    return f"[已外置 {h}, 共{len(text)}字, 预览='{text[:20]}...']"

sys_rule = "你是严谨的排障助手（绝不放动态时间戳）"
h1 = hashlib.sha256(sys_rule.encode()).hexdigest()[:10]
big_log = "ERROR: OOM at line 180\n" * 50
compact = externalize(big_log)
h2 = hashlib.sha256(sys_rule.encode()).hexdigest()[:10]
print(f"前缀稳定={h1 == h2}, 压缩后={compact}, 可找回原长={len(artifacts[list(artifacts)[0]])}")
```

- **进入本节前记住这 3 个词**：
  1. **存储与视图分离**：完整历史只追加存盘，每次发给模型的是按预算现算的裁剪投影，绝不原地删改原始记录。
  2. **前缀缓存稳定（Prefix Stability）**：把不变的系统规则放最前、动态时间或检索片段放最后，推理引擎就能直接复用 80%+ 历史算力。
  3. **大输出外置句柄（Artifact Handle）**：超长日志先落盘只留“编号 + 预览”，需要看哪几行再让模型按编号切片来翻。

## 1. 为什么必须解决它？（第一性原理与真实痛点）

把所有对话与工具返回值无脑 `messages.append(...)` 塞进模型，在线上很快会撞上四堵墙：

1. **单次大输出直接撑爆工作内存**：一次 `pytest` 失败输出 3000 行日志、一次数据库查询吐出 80KB JSON，单轮就能吃掉 25,000+ Token，把原本重要的系统指令与早期关键约束挤出有效注意力区。
2. **上下文腐烂（Context Rot）**：即使现代模型标称 128K–1M 窗口，随着无关噪音与过时尝试堆积，Self-Attention 权重被严重稀释（Lost-in-the-Middle），模型开始遗忘最初约束、反复修改已修复的代码，准确率随 Token 长度非单调下降。
3. **无意击穿 Prefix Cache（KV Cache 失活）**：在多轮 Agent 循环里，推理引擎（vLLM APC / SGLang RadixAttention / 云端 Prompt Caching）高度依赖相邻两轮的**公共 Token 前缀**跳过重复 Prefill。如果在 System Prompt 开头注入 `Current time: 14:23:05` 或随机 `request_id`，第 1 个 KV Block 就发生哈希失配，整段数万 Token 的历史 KV Cache 瞬间 0% 命中，TTFT 和 Prefill 费用立刻暴涨 5–10 倍。
4. **原地删改历史导致调试灾难**：直接在内存里 `messages.pop(1)` 或覆写旧轮次内容，一旦线上任务出错，你再也无法还原模型第 4 步到底看到了什么，更无法做离线回放与 A/B 评估。

核心解法是引入确定性的 `ContextCompiler`，将不可变事件流编译为严格受预算约束、前缀高度稳定的消息视图：

```mermaid
flowchart LR
    Log["Append-Only Event Store (Source of Truth)"] --> Ext["Artifact Externalizer (>4KB Spill to Disk)"]
    Ext --> Comp["ContextCompiler (Budget & Prefix Policy)"]
    Mem["Retrieved Memory (Top-K Snippets)"] --> Comp
    Static["Static Prefix (System + Sorted Tool Schemas)"] --> Comp
    Comp --> View["Compiled messages[] (Stable Prefix Layout)"]
    View --> Cache["LLM Engine Prefix KV Cache (High Hit Rate)"]
```

## 2. 核心原理深挖

### 2.1 状态存储层 vs 上下文视图层分离

生产级 Agent 必须坚持一条类似数据库的架构分离原则：

- **Event Store（真理层，Append-Only）**：以不可变事件流持久化记录用户原始输入、每轮模型推理、完整未截断工具输出、报错与人工审批记录。**永远不删除、不原地篡改。**
- **Context View（编译投影层，Pure Function）**：每次进入 `COMPILING` 阶段时，由 `ContextCompiler.compile(events, budget, policy)` 纯函数式地投影出本次发给 LLM 的 `messages[]`。摘要压缩（Compaction）、大输出替换为句柄、检索片段注入，全部发生在视图层（或作为显式追加的 Checkpoint 事件），不破坏原始审计轨迹。

### 2.2 Token 预算切分与装箱数学模型

设模型硬上下文窗口为 $W_{\max}$，为生成回复与思考过程预留的输出预算为 $B_{\text{out}}$，Tokenizer 误差与消息封装开销的安全余量为 $B_{\text{safety}}$（通常取 256–512 tokens），则单轮可用的输入 Token 总额为：

$$
B_{\text{usable}} = W_{\max} - B_{\text{out}} - B_{\text{safety}}
$$

将固定槽位（系统提示词 $T_{\text{sys}}$、工具定义 $T_{\text{tools}}$、结构化工作状态 $T_{\text{state}}$、本轮检索片段 $T_{\text{rag}}$）扣除后，留给历史交互轨迹的预算为：

$$
B_{\text{hist}} = B_{\text{usable}} - \left(T_{\text{sys}} + T_{\text{tools}} + T_{\text{state}} + T_{\text{rag}}\right)
$$

| 上下文槽位 | 典型占比 | 变更频率 | 缓存策略 | 溢出处置原则 |
| :--- | :--- | :--- | :--- | :--- |
| **System Prompt** | 5%–10% | 极低（跨会话固定） | 必须置于最前，长驻 KV Cache | 严禁动态变量；精简规则 |
| **Tool Schemas** | 5%–15% | 低（按名称字典序固定） | 紧跟 System，严禁随机重排 | 工具超 30 个时改按需路由 |
| **Compacted State / Working Summary** | 5%–10% | 低（仅跨压缩阈值更新） | 置于静态区之后、热历史之前 | 结构化字段覆盖，禁丢约束 |
| **Recent Turns（Append-Only）** | 50%–65% | 每轮尾追加 | **只追加不回改**，保护前缀 | 超 $B_{\text{hist}}$ 时触发一次批量压缩 |
| **Dynamic Turn Footer（时间/检索）** | 5%–10% | 每轮变化 | **必须放在尾部**，避免污染前缀 | 按 RRF 分数截断 Top-$K$ |
| **Output Reserve（`max_tokens`）** | 10%–15% | 固定预留 | — | 绝不挪用，防 JSON 截断 |

### 2.3 Prefix Cache（KV Cache）友好编译纪律

在 Transformer 自回归架构中，第 $i$ 个 Token 的 Key/Value 向量仅依赖位置 $\le i$ 的所有前缀 Token（Causal Mask）。vLLM 的 Automatic Prefix Caching（APC）与 SGLang 的 RadixAttention 将历史 KV 按固定块大小（如 $B = 16$ tokens）哈希索引。设相邻两轮输入 Token 序列分别为 $P_{t-1}$ 与 $P_t$，其最长公共前缀长度为 $\text{LCP}(P_{t-1}, P_t)$，则本轮的**前缀缓存复用率**为：

$$
\rho_t = \frac{\lfloor \text{LCP}(P_{t-1}, P_t) / B \rfloor \cdot B}{|P_t|}
$$

要让多轮循环中 $\rho_t \ge 80\%$，编译器必须恪守四条铁律：
1. **静前动后**：System Prompt 与工具 Schema 绝不包含实时时间戳、UUID、随机采样顺序；时间或会话元信息若确需告知模型，放在**最新一条 User/Tool 消息末尾**。
2. **确定性序列化**：Tool Schema 数组按工具名排序，JSON 参数键用 `sort_keys=True` 固定顺序，避免 Python 字典迭代或动态注册顺序波动导致前缀哈希失效。
3. **只追加、批量压缩**：绝不在每轮都用滑动窗口从头部弹掉 1 条旧消息（那会导致每轮 `index 0` 偏移，缓存命中率降为 0%！）。正确做法是让历史单调追加直到触及高水位（如 $85\%$ 预算），再一次性压缩到低水位（如 $40\%$），这样在两次压缩之间的连续多轮均享有极高缓存命中率。
4. **不在旧历史里原地回填/删改**：大输出截断必须在结果**首次进入历史时**完成，而不是 3 轮后再回头裁剪第 1 轮的工具返回。

### 2.4 大工具输出外置句柄与结构化压缩（Compaction）

面对超长日志、源码文件或大 JSON 返回，粗暴截断会丢失关键报错堆栈。生产级 Harness 普遍采用**外置 Artifact 句柄模式**：
- 当单个工具输出超过阈值（如 `> 4096 bytes` 或 `> 120 lines`）时，中间件自动将其原样落盘到 `.artifacts/<run_id>/<call_id>.txt`。
- 注入上下文的仅是一段紧凑预览：**总字节数/总行数 + 前 20 行 + 后 20 行 + 文件句柄路径**，同时向模型暴露只读切片工具 `read_artifact_slice(artifact_id, start_line, end_line)`，让模型像工程师翻日志一样按需精读。

当多轮交互终于触及高水位需要压缩（Compaction）时，对比两种策略：

| 压缩策略 | 优点 | 典型失效模式 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **朴素滑动窗口（Sliding Window）** | 零 LLM 调用成本、实现简单 | 丢弃早期用户硬约束与已试错路径；每轮前移彻底破坏 KV Cache | 极短无状态客服对话 |
| **高/低水位结构化摘要（Structured Compaction）** | 强制保留关键锚点，批处理保前缀缓存 | 摘要质量依赖模板设计，可能遗漏具体行号/报错码 | 编程、排障、多步研究型 Agent |

做结构化 Compaction 时，摘要 Schema **必须显式设槽位**保留四类“绝不可丢失的高熵事实”：① 用户硬性约束与验收标准；② 已修改/已定位的精确文件路径与行号；③ 精确报错码与已验证无效的方案（防止重复踩坑）；④ 当前已完成里程碑与下一步计划。

## 3. 工程实战与最小可运行代码

下面是一份可直接运行的 `ContextCompiler` + `ArtifactExternalizer` 生产骨架，包含：精确 Token 预算统计、高/低水位批量压缩、前缀确定性排序、相邻两轮 LCP 公共前缀复用率测算，以及 `> 4KB` 工具输出自动外置与按行号切片读取：

```python
from __future__ import annotations

import json, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class Event:
    role: str; content: str; tool_call_id: str | None = None


class ArtifactExternalizer:
    """Spills oversized tool outputs to disk and injects a compact head/tail handle."""
    def __init__(self, artifact_dir: Path, byte_threshold: int = 4096, head: int = 15, tail: int = 15) -> None:
        self.artifact_dir = artifact_dir.resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.byte_threshold, self.head, self.tail = byte_threshold, head, tail

    def process_output(self, call_id: str, raw_output: str) -> str:
        raw_bytes = raw_output.encode("utf-8")
        if len(raw_bytes) <= self.byte_threshold:
            return raw_output
        path = self.artifact_dir / f"{call_id}.log"
        path.write_text(raw_output, encoding="utf-8")
        lines = raw_output.splitlines()
        head_txt = "\n".join(lines[: self.head])
        tail_txt = "\n".join(lines[-self.tail :]) if len(lines) > self.head else ""
        omitted = max(0, len(lines) - self.head - self.tail)
        return (
            f"[ARTIFACT EXTERNALIZED] handle={path.name} bytes={len(raw_bytes)} lines={len(lines)}\n"
            f"Call `read_artifact_slice(handle='{path.name}', start_line, end_line)` to inspect.\n"
            f"--- HEAD ---\n{head_txt}\n--- ... {omitted} lines omitted ... ---\n--- TAIL ---\n{tail_txt}"
        )

    def read_slice(self, handle: str, start_line: int, end_line: int) -> str:
        target = (self.artifact_dir / handle).resolve()
        if not target.is_relative_to(self.artifact_dir):
            raise PermissionError("Path traversal blocked.")
        lines = target.read_text(encoding="utf-8").splitlines()
        s, e = max(1, start_line), min(len(lines), end_line)
        return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


@dataclass
class BudgetPolicy:
    max_window_tokens: int = 4096; output_reserve: int = 512; safety_margin: int = 128
    high_watermark_ratio: float = 0.85; keep_recent: int = 4; kv_block_size: int = 16


@dataclass
class CompileResult:
    messages: list[dict[str, Any]]; total_tokens: int; prefix_reuse_ratio: float; compacted: bool


class ContextCompiler:
    """Compiles immutable Event Store into prefix-cache-friendly budgeted messages."""
    def __init__(
        self, system_prompt: str, tool_schemas: list[dict[str, Any]],
        policy: BudgetPolicy | None = None, tokenize: Callable[[str], list[str]] = str.split,
    ) -> None:
        self.system_prompt = system_prompt
        self.tool_schemas = sorted(tool_schemas, key=lambda s: s["name"])  # Deterministic order
        self.policy, self.tokenize = policy or BudgetPolicy(), tokenize
        self._summary: str | None = None
        self._compacted_upto = 0
        self._prev_tokens: list[str] = []

    def _prefix_reuse(self, curr: list[str]) -> float:
        if not self._prev_tokens or not curr:
            return 0.0
        lcp = 0
        for a, b in zip(self._prev_tokens, curr):
            if a != b: break
            lcp += 1
        aligned = (lcp // self.policy.kv_block_size) * self.policy.kv_block_size
        return round(aligned / len(curr), 4)

    def compile(self, events: list[Event], dynamic_rag_context: str = "") -> CompileResult:
        usable = self.policy.max_window_tokens - self.policy.output_reserve - self.policy.safety_margin
        high_watermark = int(usable * self.policy.high_watermark_ratio)

        def assemble() -> tuple[list[dict[str, Any]], list[str]]:
            tools_blob = json.dumps(self.tool_schemas, sort_keys=True, ensure_ascii=False)
            msgs: list[dict[str, Any]] = [{"role": "system", "content": f"{self.system_prompt}\n[TOOLS]\n{tools_blob}"}]
            if self._summary:
                msgs.append({"role": "system", "content": f"[WORKING_SUMMARY]\n{self._summary}"})
            for ev in events[self._compacted_upto :]:
                m: dict[str, Any] = {"role": ev.role, "content": ev.content}
                if ev.tool_call_id: m["tool_call_id"] = ev.tool_call_id
                msgs.append(m)
            if dynamic_rag_context:  # Volatile per-turn context MUST go at the tail!
                msgs.append({"role": "user", "content": f"[DYNAMIC_CONTEXT]\n{dynamic_rag_context}"})
            toks = [t for m in msgs for t in self.tokenize(json.dumps(m, sort_keys=True, ensure_ascii=False))]
            return msgs, toks

        msgs, toks = assemble()
        compacted = False
        if len(toks) > high_watermark and (len(events) - self._compacted_upto) > self.policy.keep_recent:
            cut = len(events) - self.policy.keep_recent
            self._summary = "\n".join(f"- [{e.role}] {e.content[:90]}" for e in events[:cut][-6:])
            self._compacted_upto = cut
            msgs, toks = assemble()
            compacted = True

        reuse = self._prefix_reuse(toks)
        self._prev_tokens = toks
        return CompileResult(msgs, len(toks), reuse, compacted)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        ext = ArtifactExternalizer(Path(tmp), byte_threshold=500, head=3, tail=3)
        big_log = "\n".join(f"line {i}: ERROR NullPtr" if i == 180 else f"line {i}: ok" for i in range(1, 201))
        obs = ext.process_output("call_pytest_1", big_log)
        print(obs, "\n--- Slice 179..181 ---\n" + ext.read_slice("call_pytest_1.log", 179, 181))
        comp = ContextCompiler("Systems debugging agent.", [{"name": "run_tests"}, {"name": "read_file"}], BudgetPolicy(600, 100, 20))
        log = [Event("user", "Debug failing pytest suite.")]
        for t in range(1, 5):
            log += [Event("assistant", f"Step {t}: inspect module_{t}.py"), Event("tool", obs if t == 1 else f"ok {t}", f"c{t}")]
            r = comp.compile(log)
            print(f"Turn {t}: tokens={r.total_tokens}, prefix_reuse={r.prefix_reuse_ratio:.2%}, compacted={r.compacted}")
```

## 4. 融通精讲：开源书 × 公开课 × 标杆源码 × 论文合流

### 4.1 多源知识融通（统一视角与关键洞察）

将 **Anthropic *Effective Context Engineering for AI Agents***、**`shareAI-lab/learn-claude-code`**、**`letta-ai/letta`（原 MemGPT）** 与 **推理引擎 Prefix KV Cache 架构** 放在同一套计算机存储层次视角下融通，可以建立一条贯穿全栈的统一心智模型——**上下文窗口就是受注意力预算与前缀哈希双重约束的「L1 Cache」**：

- **信息论维度（信号密度最大、Token 数最小）**：Anthropic 将“Prompt Engineering”升级为“Context Engineering”，其核心判据不是“把窗口塞满”，而是寻找**在当前步能最大化正确输出概率的最小高信号 Token 集合**。由于 Transformer 的全连接注意力对长度呈 $O(L^2)$ 竞争关系，窗口里的每一个无关历史日志都在直接稀释关键约束的注意力权重（**Context Rot**）。
- **操作系统内存维度（Working Context vs External/Archival Store）**：`letta-ai/letta` 把 LLM 视作带受限 RAM 的 CPU——核心工作块（Core Memory）+ 近期对话队列构成 L1 物理内存，而全量历史与知识库构成外部磁盘（Recall / Archival Memory）；`ContextCompiler` 的本质正是**页表映射器与换入/换出调度器**。
- **推理系统硬件维度（Causal Prefix KV Cache 复用）**：任何对前缀位置 $i$ 的修改都会通过 Causal Attention 级联污染所有位置 $\ge i$ 的 Key/Value 状态。因此，应用层编译器的排布纪律直接决定底层 GPU 推理引擎（vLLM APC / SGLang RadixAttention / 云端 Prompt Caching）是享受 85%+ 的 Prefill 豁免，还是每轮全量重算。

| 工程杠杆 | Anthropic *Effective Context Engineering* | `shareAI-lab/learn-claude-code` | `letta-ai/letta` (MemGPT) | 对 Prefix KV Cache 的影响 |
| :--- | :--- | :--- | :--- | :--- |
| **静态骨架治理** | 系统指令“恰到好处”——既不脆性硬编码也不空泛；工具集无功能重叠 | 固定核心 4 工具 + `v4` 按需加载 `SkillLoader`，保持初始前缀极简且确定 | 固定系统指令 + 显式声明工具集 + 固定位置的 Core Memory Block 模板 | **高度友好**：保证最前 2K–5K Token 跨会话 100% 命中 |
| **大输出与长上下文** | **Just-in-Time Retrieval**：仅存轻量化标识符（路径/查询/句柄），运行时按需拉取 | 长 `bash` 输出硬截断（头尾保留或溢出落盘提示），防单次命令撑爆窗口 | 外部大文档全入 Archival Store，通过分页检索工具按页换入 | **高度友好**：首次入历史即定型，绝不事后回改旧消息 |
| **长程窗口溢出** | **Compaction + Tool Result Clearing + Structured Note-Taking**（`NOTES.md` / `TODO`） | `v2` 外化 `TodoManager` + `v3` 用独立上下文 Subagent 隔离脏探索过程 | 内存压力达高水位时触发系统警告中断，由模型摘要刷出并截断 FIFO 队列 | **需滞回批处理**：只在跨高水位（如 85%）时批量压缩一次，保护区间内连续多轮缓存 |

### 4.2 标杆源码深度拆解（模块路径、核心机制与工程取舍）

#### ① `shareAI-lab/learn-claude-code`：极简 Coding Agent 的确定性前缀与长输出治理

在 `learn-claude-code` 的 `v1_basic_agent.py` → `v4_skills_agent.py` 演进中，可以看到一线 Coding Agent 如何在几百行代码内落实上下文编译的核心纪律：

- **确定性前缀与按需注入（`v1` / `v4_skills_agent.py`）**：系统提示词与核心工具列表在会话初始化时完全固定，绝不把易变的运行态计数器或动态时间塞入 System Prompt 头部；当需要加载某项专业领域规范（如 PDF 处理、代码审查清单）时，`v4` 的 `SkillLoader` **不改写 System Prompt**，而是作为工具调用的 `tool_result` **追加在对话尾部**。这一微小设计选择让历史前缀哈希保持完好无损。
- **工具输出边界与截断策略（`v1_basic_agent.py`）**：`run_bash` 与 `read_file` 执行器在返回前即对 `stdout/stderr` 施加上限截断（并附带截断提示或行号范围参数 `offset/limit`），配合外置文件句柄（`.artifacts/` 或工作区临时文件），确保大输出不会在第一次进入 `messages[]` 时就造成不可逆的 Token 污染。
- **子代理上下文隔离（`v3_subagent.py`）**：将“遍历 20 个文件找调用链”这类高噪音只读探索封装进子代理 `run_subagent()`——子代理独占全新局部 `sub_messages = [...]`，跑完 8 步消耗 30K Token 后全部丢弃，只把最终 500 Token 的结构化结论作为单条 `tool_result` 返回主循环。这是对抗 Context Rot 性价比最高的架构模式之一。

#### ② `letta-ai/letta`（原 MemGPT）：工作上下文与外部记忆的分界实现

在 **`letta/memory.py`** 与 **`letta/services/archive_manager.py`**（及核心工具执行器 `letta/services/tool_executor/core_tool_executor.py`）中，Letta 将上下文编译做成了显式的「内存页管理」：

- **固定结构的三区编译布局**：每次组装发往 LLM 的窗口时，编译器严格按固定顺序拼装：① `System Instructions`（不可变）→ ② `Core Memory`（带字符上限的命名块，如 `human`、`persona`、`project_state`，通过专用 `core_memory_replace` / `core_memory_append` 工具显式编辑）→ ③ `Message Buffer`（近期对话滑动队列，溢出的旧消息自动落盘到 `Recall Memory` 数据库）。
- **核心工程取舍——“修改 Core Memory 即刷新前缀”的代价**：Letta 允许 Agent 在运行中直接覆写放在窗口靠前位置的 Core Memory 块，优点是模型始终在最显著的注意力区域看到最新工作状态；**隐蔽代价是每次调用 `core_memory_replace` 都会改变靠前区间的 Token 序列，导致紧随其后的对话历史 Prefix Cache 全部失配**。因此生产调优时必须克制 Core Memory 的写频率（仅在阶段里程碑或 Compaction 边界更新），而把高频变化的检索片段和工作草稿放到消息尾部，这与下一节点 [hybrid-memory](/notes/01-agent-infra-basics/hybrid-memory/) 的尾注入原则形成精准互补。

### 4.3 核心论文精要与复现桥梁

#### 权威工程论文/长文：Anthropic — *Effective Context Engineering for AI Agents*（2025）

- **核心问题诊断**：为什么明明标称 200K 窗口的模型，在长程自主任务跑到 60K–100K Token 时依然频繁失智？Anthropic 指出根源在于**有限注意力预算（Attention Budget）引发的 Context Rot**——随着上下文增长，$n$ 个 Token 之间要维系 $n^2$ 对两两注意力关系，位置编码插值与训练分布偏移（长轨迹样本稀缺）共同导致有效召回率随长度平滑退化。
- **四大核心设计机制**：
  1. **Just-in-Time（JIT）轻量化句柄加载**：放弃启动时预加载整个代码库或 RAG 全量切片；只在上下文中保留轻量化指针（文件路径、SQL 表名、URL、Artifact 句柄），由模型借助 `grep`/`head`/`read_slice` 按需渐进式探索——本质是把“一次性粗召”替换为**受控的多步按需缺页中断**。
  2. **滞回批量压缩（Compaction）与工具输出清理（Tool Result Clearing）**：最轻量的上下文清理不是立刻召唤大模型写摘要，而是优先清除**早已消化完毕的陈旧大工具返回体**（仅保留工具调用骨架与占位标记）；当总 Token 逼近高水位时，再执行结构化 Compaction，强约束保留架构决策、未解决 Bug 与精确文件路径，丢弃冗余试错细节。
  3. **结构化外部笔记（Structured Note-Taking）**：让 Agent 在工作区外置维护持久化状态文件（如 `NOTES.md`、`progress.json`、`TODO`），即使触发上下文清空重置（Context Reset），下一阶段也能通过读回几百 Token 的笔记瞬间恢复长程记忆与决策脉络。
  4. **子代理分治架构（Sub-Agent Architectures）**：主控 Agent 只负责高层规划与最终综合，高噪音的细粒度检索/排障下放给独立窗口的子代理，每个子代理仅回吐 1,000–2,000 Token 的高密度蒸馏报告。

- **向上下游与底层 Prefix Cache 的直接桥梁**：
  - **为什么应用层编译纪律直接决定底层 GPU 吞吐？** 在阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 中，你将深入 vLLM Automatic Prefix Caching（基于 16-token KV Block 链式内容哈希）与 SGLang RadixAttention（基于基数树匹配与 LRU 驱逐）。设单个 Block 大小为 $B = 16$，块 $m$ 的哈希定义为 $h_m = \text{Hash}(h_{m-1},\, \text{tokens}[mB : (m+1)B])$：
    - 只要**第 0 个 Block 变动 1 个字节**（如时间戳或工具乱序），$h_0$ 改变将级联导致 $h_1, h_2, \dots, h_M$ 全部失效；
    - 而在多轮工具调用停顿期（工具执行 2–10 秒），若服务端未做 KV 保活/卸载（如 *Continuum* / *Mooncake* / *LMCache*），即便前端编译出的前缀 100% 稳定，显存中的 KV Block 也可能被高并发请求驱逐。
  - **本地单卡/双对照复现路径**：在本节点 Lab 1 测出 `ContextCompiler` 的块对齐前缀复用率 $\rho_t$ 后，直接将同一套 10 轮轨迹打向开启 `--enable-prefix-caching` 的本地单卡 vLLM / SGLang，记录「反模式（头部加时间戳 / 逐轮 pop 滑窗）」vs「规范编译（静前动后 + 85%→40% 滞回批压缩 + 外置句柄）」的真实 TTFT 曲线与 `cached_tokens` 命中率——这就是从阶段 1 通往阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/) 的第一座实测桥梁，同时也为下一节点 [hybrid-memory](/notes/01-agent-infra-basics/hybrid-memory/) 设定了检索片段「尾注入 + 独立 Token 预算」的硬边界。

### 4.4 融通溯源速查（按需深挖）

| 类型 | 来源 | 已融通的核心要点 | 按需深挖入口 |
| :--- | :--- | :--- | :--- |
| 核心论文/工程文 | Anthropic, *Effective Context Engineering for AI Agents* (2025) | Context Rot 与有限注意力预算、JIT 轻量化句柄加载、Tool Clearing + Compaction、结构化外部笔记与 Sub-Agent 隔离 | [anthropic.com/engineering/effective-context-engineering-for-ai-agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) |
| 标杆源码 | `shareAI-lab/learn-claude-code` | 静态 System + 固定核心工具、`v3_subagent.py` 脏上下文隔离、`v4_skills_agent.py` 尾部按需技能注入与长输出截断 | [github.com/shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) |
| 标杆源码 | `letta-ai/letta` (原 MemGPT) | `letta/memory.py` 与 `archive_manager.py` 的 Core/Recall/Archival 分层抽象，以及原地修改 Core Memory 与 Prefix Cache 失效的权衡 | [github.com/letta-ai/letta](https://github.com/letta-ai/letta) |
| 引擎文档 | vLLM APC & SGLang RadixAttention | 16-token KV Block 链式前缀哈希、Radix Tree 最长公共前缀匹配与 LRU 驱逐（衔接阶段 5 [agentic-prefix-kv](/notes/05-capstone-and-internship/agentic-prefix-kv/)） | [docs.vllm.ai/en/latest/features/automatic_prefix_caching.html](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html) |

## 5. 知识掌握清单
- [ ] 彻底落实「不可变 Append-Only 事件存储层」与「按预算投影的编译视图层」架构分离
- [ ] 能写出精确的上下文预算分配模型（System / Tools / Working State / Recent Turns / RAG / Output Reserve）并用真实 Tokenizer 计量
- [ ] 深刻理解 Causal Mask 下的 Prefix KV Cache 复用机制与块对齐前缀复用率 $\rho_t$ 的计算方法
- [ ] 遵守四条 Prefix Cache 友好纪律：静态前缀置顶、工具定义按名排序、动态信息后置、高/低水位批量压缩而非逐轮滑动窗口
- [ ] 掌握大工具输出治理方案：超阈值自动落盘 `.artifacts/` + 头尾预览句柄 + 按行号切片读取工具
- [ ] 掌握结构化 Compaction 模板设计，能明确保留文件路径、精确报错码、用户硬约束和已排除错误方案
- [ ] 能通过量化指标（公共前缀复用率、压缩前后任务通过率）验证上下文编译器的有效性
- [ ] 理解 Context Rot（注意力稀释）与上下文长度之间的非单调关系，知道何时该外置或重置上下文

## 6. 本地动手 Lab
> **Kata 快速开练（红→绿 TDD）**：打开 `./labs/exercise.py` 补全 `# TODO(Kata)`，运行 `python scripts/run-labs.py --node context-compiler` 验证（参考实现 `--mode solution --no-record`，故障演练 `--mode bugs`）。

### Lab 1：真实 Tokenizer 预算编译器与 Prefix Cache 复用率实测
1. 在 `./labs/test_context_compiler.py` 中接入 `tiktoken`（或你本地模型对应的 HuggingFace `AutoTokenizer`），实现支持 16-token 块对齐统计的 `ContextCompiler`。
2. 模拟一个 10 轮 Agent 轨迹，跑两组对照实验：
   - **对照组 A（反模式）**：每轮在 System Prompt 顶部注入 `Current timestamp: {time.time()}`，或每轮用滑动窗口从头部弹掉最旧 1 条消息；
   - **实验组 B（规范编译）**：严格静前动后 + 只追加 + 高低水位（85% → 40%）批量压缩。
3. **预期指标**：输出 10 轮平均前缀复用率 $\bar{\rho}$：对照组 A 应接近 `0%`，实验组 B 在非压缩轮次应稳定 $\ge 80\%$，且没有任何一轮的总 Token 超出 `usable_budget`。
4. **常见踩坑**：仅用字符数 `len(text) // 4` 估算中文或代码 Token 误差高达 2–3 倍，极易触发服务端 `context_length_exceeded`；务必接入真实 Tokenizer 并保留安全余量。

### Lab 2：大工具输出外置句柄中间件与分段读取闭环
1. 在 `./labs/artifact_middleware.py` 中封装大输出外置中间件：拦截任何 `> 4096 bytes` 的工具返回（构造一份 3000 行含 2 处隐蔽报错的模拟 `pytest` 日志），自动落盘到 `./labs/.artifacts/`，上下文仅保留前 20 行 + 后 20 行 + 句柄元数据。
2. 配套注册 `read_artifact_slice(handle, start_line, end_line)` 与 `grep_artifact(handle, pattern)` 两个只读工具，接入你的 FSM 循环让模型自行定位 3000 行日志第 1842 行的真实报错根因。
3. **预期验证**：全过程单轮 Prompt Token 保持在 4000 以内（对比裸灌日志节省 $> 80\%$ Token），且模型能精准读出第 1842 行报错并拒绝 `../` 路径穿越请求。
4. **常见踩坑**：未对 `handle` 做路径规范化校验导致 `read_artifact_slice("../../.env", 1, 20)` 泄密；必须用 `Path.resolve().is_relative_to(artifact_dir)` 硬拦截。

## 7. 过关自检题（含折叠参考要点）

1. **为什么在多轮 Agent 循环里，给 System Prompt 开头加上 `Current time: 11:32:05` 会让多轮推理的 TTFT 和成本成倍上升？**

<details>
<summary>参考思路与关键要点</summary>

- Transformer 的 Causal Self-Attention 决定了位置 $i$ 的 Key/Value 依赖所有前缀 $0 \dots i-1$ 的隐藏状态。推理引擎（vLLM APC / SGLang RadixAttention / 云端 Prompt Cache）按固定长度的 Token Block 从索引 0 开始做前缀哈希匹配。
- 在索引 0 附近放入每秒变化的时间戳，会导致**第 1 个 Block 哈希即发生失配**，引发后续全部数万 Token（包括庞大的工具定义与多轮历史）KV Cache 级联失效，每轮都被迫重新跑完整 Prefill。云端不仅失去 50%–90% 的 Cached Input 折扣，本地自部署集群也会因为 Prefill 算力打满导致 TTFT 飙升。
- 正确做法：把动态时间戳、实时状态放到最新一轮 User/Tool 消息尾部，或将时间精度粗化到日期级（如仅保留 `YYYY-MM-DD`）。

</details>

2. **为什么「每轮从历史头部 pop 掉最旧 1 条消息」的滑动窗口策略，在多轮 Agent 里反而比「等到 85% 水位一次性压缩到 40%」更慢更贵？**

<details>
<summary>参考思路与关键要点</summary>

- 逐轮头部淘汰会导致每一轮历史消息的起始偏移量全部前移，紧跟在 System Prompt 后面的整段对话前缀在每一轮都完全不同，导致对话历史的 Prefix KV Cache 命中率归零（每轮只能命中 System + Tools）。
- 采用高/低水位滞回（Hysteresis）批量压缩后，只有在跨过 85% 阈值那一轮会刷新摘要前缀；在压缩后的连续 5–10 轮里，历史保持纯 Append-Only，前缀缓存复用率维持在 80%–95%，显著降低平均 Prefill 成本与 TTFT。

</details>

3. **为什么要坚持「原始事件历史只追加，发给模型的上下文是编译投影」？如果直接原地删改 `messages` 数组会带来什么调试灾难？**

<details>
<summary>参考思路与关键要点</summary>

- **事后归因盲区**：原地截断或覆盖后，日志里不再保留当时真实的完整工具输出和早期轮次，当 Agent 做出错误决策时，你无法判断是「模型推理错误」还是「编译器把关键报错行截没了」。
- **无法离线回归与重放**：后续评估不同摘要策略、不同预算阈值或不同模型时，必须基于同一份完整原始事件轨迹重新 `compile()` 做对比实验；一旦原始数据被原地破坏，所有历史轨迹均失去评估价值。
- **破坏断点续跑与审计合规**：无法满足可审计日志与确定性状态重建要求。

</details>

4. **做上下文摘要压缩（Compaction）时，最容易丢掉哪类信息导致 Agent 陷入重复犯错？怎么防？**

<details>
<summary>参考思路与关键要点</summary>

- **最易丢失的高熵锚点**：① 精确标识（文件路径、函数名、报错行号、HTTP 状态码、Commit Hash）；② **负样本经验**（已经尝试过且失败的方案与失败原因）；③ 用户的隐性硬约束（例如「不要改公开接口签名」「兼容 Python 3.10」）。
- **防范手段**：绝不使用泛泛的“请总结以上对话”自由摘要，而应强制使用**结构化摘要 Schema**，为 `user_constraints`、`touched_files_and_lines`、`exact_errors`、`failed_attempts_do_not_repeat`、`completed_steps` 分别设置必填字段；同时保留最近 $K$ 轮原始精细对话不被压缩。

</details>

5. **当工具输出 5000 行日志被外置到 `.artifacts/` 句柄后，除了提供按行号切片读取工具，为什么通常还要配一个 `grep_artifact` 工具？**

<details>
<summary>参考思路与关键要点</summary>

- 面对 5000 行日志，如果模型只有按行号翻页的 `read_artifact_slice(start, end)`，每次读 100 行最坏需要 50 轮线性扫描才能找到报错位置，反而浪费更多步数和 Token。
- 配合 `grep_artifact(handle, pattern, context_lines=5)` 后，模型可以先用正则/关键词（如 `ERROR|Traceback|FAIL`）一轮定位到精确行号，再针对该行号前后调用 `read_artifact_slice` 精读上下文，将查找步数从 $O(L)$ 压缩到 $O(1)$。

</details>
