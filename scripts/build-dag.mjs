import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import matter from 'gray-matter';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_ROOT = path.resolve(__dirname, '..');

const VALID_RAW_STATUSES = new Set(['todo', 'learning', 'mastered']);
const FORBIDDEN_MANUAL_STATUSES = new Set(['locked', 'unlocked']);
const ID_PATTERN = /^[a-z0-9][a-z0-9-_]*$/;

const WIDGET_REGISTRY = {
  'computer-bits-mem': {
    id: 'float-bit-explorer',
    title: 'FP32 / BF16 / FP16 / FP8 / MXFP4 浮点位拆解器',
    subtitle: '点击翻转符号/指数/尾数位，直观观察精度截断、FP16 65504 上溢与微缩放块量化误差',
  },
  'micrograd-autograd': {
    id: 'autograd-dag-sim',
    title: 'Micrograd 计算图前反向自动微分步进器',
    subtitle: '逐步演练菱形图链式法则反向传播，对比正确 += 梯度累加与经典 = 覆写 Bug',
  },
  'self-attention-rope': {
    id: 'attention-heatmap-sim',
    title: 'Self-Attention 因果掩码、温度与 RoPE 旋转可视化器',
    subtitle: '实时拖动温度与因果掩码开关观察注意力热力图，直观验证 RoPE 相对距离不变性',
  },
  'modern-transformer': {
    id: 'attention-heatmap-sim',
    title: '现代 Transformer 注意力权重与 RoPE 几何交互实验室',
    subtitle: '验证因果掩码、缩放点积与旋转位置编码如何协同支撑自回归语言建模',
  },
  'python-asyncio': {
    id: 'event-loop-lag-sim',
    title: 'Event Loop 单线程调度与 Loop Lag 阻塞波形仪',
    subtitle: '实时注入 time.sleep 阻塞与 asyncio.to_thread 卸载，观察并发吞吐与抖动变化',
  },
  'cpp-memory-cache': {
    id: 'cpu-cache-line-sim',
    title: '64B Cache Line 命中热力图与伪共享 MESI 模拟器',
    subtitle: '对比行主序/列主序/分块 Tiling 缓存命中率，交互观察双核伪共享乒乓失效',
  },
  'linux-process-mem': {
    id: 'virtual-mem-mmu-sim',
    title: '虚拟内存页表 MMU / TLB 与 cgroups v2 限额模拟器',
    subtitle: '交互查表演练 VA→PA 地址翻译、TLB 命中与缺页中断，触发 OOM 137 退出码',
  },
  'container-primitives': {
    id: 'virtual-mem-mmu-sim',
    title: 'Linux 内存隔离与 cgroups v2 资源限额沙盘',
    subtitle: '演练 memory.max OOM(137) 与 pids.max(EAGAIN) 拦截 Fork Bomb 的内核机制',
  },
  'torch-compile-stack': {
    id: 'torch-compile-graph-sim',
    title: 'TorchDynamo FX 图捕获、Graph Break 与 Inductor 融合可视化',
    subtitle: '插拔 print() / .item() 触发 Graph Break，实时查看融合内核数与 HBM 流量节省',
  },
  'pytorch-profiler': {
    id: 'torch-compile-graph-sim',
    title: '算子融合与 Graph Break 对 HBM 访存的量化影响',
    subtitle: '模拟 Eager 碎核发射 vs torch.compile 融合内核的显存带宽与启动开销对比',
  },
  'agent-loop-fsm': {
    id: 'agent-runtime-sim',
    title: 'Agent Runtime 状态机与容错步进模拟器',
    subtitle: '逐步演练状态迁移、工具故障重试、上下文预算治理与 Checkpoint 恢复',
  },
  'durable-execution': {
    id: 'agent-runtime-sim',
    title: 'Durable Execution 崩溃恢复与零重复调用模拟器',
    subtitle: '注入进程强杀故障，实时观察 WAL Checkpoint 如何跳过已完成步骤实现幂等续跑',
  },
  'context-compiler': {
    id: 'context-budget-sim',
    title: 'Context Token 预算编译、前缀保活与 RRF 融合模拟器',
    subtitle: '拖动各段 Token 预算，观察前缀缓存命中、大输出外置句柄与 RRF 混合检索排序',
  },
  'hybrid-memory': {
    id: 'context-budget-sim',
    title: '混合检索 RRF 倒数排名融合与上下文注入预算器',
    subtitle: '调节 BM25 与向量检索排名，直观理解 RRF 平滑融合与记忆窗口配额管理',
  },
  'mcp-protocol': {
    id: 'mcp-a2a-inspector',
    title: 'MCP & A2A 双协议 JSON-RPC 2.0 报文帧步进检查器',
    subtitle: '逐帧拆解 MCP 握手/工具调用 isError 与 A2A Agent Card/异步 Task 协作协议',
  },
  'a2a-interop-protocol': {
    id: 'mcp-a2a-inspector',
    title: 'A2A 跨智能体互操作与 MCP 纵向总线双协议检查器',
    subtitle: '切换对比 A2A Agent Card + Task 状态机与 MCP JSON-RPC 2.0 真实报文载荷',
  },
  'gpu-architecture': {
    id: 'gpu-memory-hierarchy',
    title: 'GPU 存储层次与 Tiling 访存模拟器',
    subtitle: '探索 Register / Shared Memory / L2 / HBM 带宽延迟差异与分块复用收益',
  },
  'roofline-arithmetic': {
    id: 'roofline-calculator',
    title: 'Roofline 交互式性能边界计算器',
    subtitle: '实时调整算力、显存带宽与算术强度，观察理想屋顶、经验屋顶与拐点变化',
  },
  'paged-attention': {
    id: 'kv-paged-simulator',
    title: 'KV Cache 分页与 Prefix Cache 复用模拟器',
    subtitle: '动态演练 BlockTable 映射、物理块分配回收、Copy-on-Write 与碎片率对比',
  },
  'agentic-prefix-kv': {
    id: 'kv-paged-simulator',
    title: 'Prefix Cache 多轮前缀复用模拟器',
    subtitle: '动态演练多轮 Agent 共享系统提示词下的 KV 物理块引用计数与命中节省',
  },
  'continuous-batching': {
    id: 'continuous-batching-sim',
    title: 'Continuous Batching & Chunked Prefill 调度模拟器',
    subtitle: '对比 Static Batching 与迭代级调度下的气泡浪费、TTFT 与 TPOT 表现',
  },
  'triton-kernels': {
    id: 'online-softmax-tiler',
    title: '片上 SRAM 分块归约与 Online Softmax 步进可视化',
    subtitle: '逐块观察最大值动态重缩放与单遍 HBM 读写如何把带宽利用率推至物理上限',
  },
  'flash-attention': {
    id: 'online-softmax-tiler',
    title: 'FlashAttention Online Softmax 逐 Tile 重缩放模拟器',
    subtitle: '在 Tile 3 注入极大离群值，亲眼见证 Online Softmax 零误差重缩放且零 O(N²) 显存',
  },
  'train-memory-zero': {
    id: 'zero-4d-parallel-sim',
    title: 'ZeRO-1/2/3 与 4D 并行单卡显存/通信交互沙盘',
    subtitle: '自由组合 7B/70B/671B 模型与 ZeRO/TP/PP/CP，实时核对 80GB HBM 红线与通信开销',
  },
  'nccl-3d-parallel': {
    id: 'zero-4d-parallel-sim',
    title: '3D / 4D 分布式并行显存切分与集合通信计算沙盘',
    subtitle: '量化对比 DP/ZeRO、TP AllReduce 与 PP 气泡在多机多卡规模下的真实权衡',
  },
  'moe-cp-scaling': {
    id: 'dualpipe-moe-sim',
    title: 'DualPipe 零气泡甘特图与 MoE 优惠券陷阱/Aux-Free 模拟器',
    subtitle: '对比 1F1B 与 DualPipe 双向通信重叠，实时计算单专家有效 Batch 与动态偏置收敛',
  },
  'quant-spec-decode': {
    id: 'quant-spec-curve-sim',
    title: 'W4A16/FP8 量化收益拐点与投机解码加速比双实验室',
    subtitle: '绘制不同 Batch 下的量化 Roofline 交叉拐点，并动态调节 (α, γ, c) 测投机解码收益',
  },
  'chunked-pd-serving': {
    id: 'pd-disagg-router-sim',
    title: 'Chunked Prefill、PD 分离与集群 Prefix-Aware 路由沙盘',
    subtitle: '对比共卡、分块预填充与 PD 分离下的 P99 TTFT/TPOT，以及多实例 KV 命中路由',
  },
  'cluster-routing-epd': {
    id: 'pd-disagg-router-sim',
    title: 'Dynamo / llm-d 集群前缀感知路由与 PD/EPD 分离模拟器',
    subtitle: '模拟 4 副本集群下轮询 vs Prefix-Aware Radix 路由的 KV 命中率与尾延迟差距',
  },
  'agentic-rl-infra': {
    id: 'grpo-loss-mask-sim',
    title: 'Agentic GRPO 多轮轨迹与 Observation loss_mask 诊断器',
    subtitle: '一键注入 Off-by-1 移位错位与漏掩码 Bug，直观定位策略梯度污染 Token',
  },
  'agent-security-redteam': {
    id: 'camel-security-sim',
    title: 'CaMeL 能力污点传播与 MCP Schema Pinning 攻防沙盘',
    subtitle: '实时演练间接提示词注入、能力交集传播、Markdown 泄密阻断与 MCP Rug Pull SHA-256 验签',
  },
  'tool-gateway': {
    id: 'camel-security-sim',
    title: 'Tool Gateway 确定性策略门禁与污点拦截沙盘',
    subtitle: '验证控制面污点拦截、读者白名单机密性校验与工具 Schema 漂移熔断机制',
  },
  'blackwell-cute-fp4': {
    id: 'nvfp4-quant-sim',
    title: 'Blackwell CuTe Swizzle 与 NVFP4 / MXFP4 微缩放量化实验室',
    subtitle: '交互切换 XOR Swizzle 消灭 Bank Conflict，注入离群值实测 Per-Tensor/MXFP4/NVFP4 信噪比',
  },
  'edge-llamacpp-gguf': {
    id: 'nvfp4-quant-sim',
    title: '4-bit 块级微缩放量化误差与显存位宽实验室',
    subtitle: '直观对比不同块大小与缩放格式对离群值量化误差（SQNR）及模型显存账本的影响',
  },
  'data-pipeline-stability': {
    id: 'seq-packing-sim',
    title: 'Sequence Packing 块对角因果掩码与 MFU 吞吐仿真器',
    subtitle: '对比朴素 Padding 与 FFD Packing 利用率，直观揭示全局掩码跨文档泄露 vs 块对角隔离',
  },
  'microvm-warmpool': {
    id: 'warmpool-sandbox-sim',
    title: 'Firecracker / 容器沙箱预热暖池与多租户隔离架构仿真器',
    subtitle: '调节到达 QPS 与暖池水位，实时权衡 P95 获取延迟、冷启回退率、闲置内存与隔离纵深',
  },
  'container-sandbox': {
    id: 'warmpool-sandbox-sim',
    title: '容器加固、gVisor 与 Firecracker 隔离纵深与暖池仿真器',
    subtitle: '横向演练 Fork Bomb / OOM / 内核 CVE / SSRF 攻击面与不同沙箱冷启动性能边界',
  },
  'codeact-agent-paradigm': {
    id: 'codeact-vs-json-sim',
    title: 'CodeAct 代码行动 vs 多轮 JSON Tool Calling 轮次与账本模拟器',
    subtitle: '对比复杂数据清洗任务下的 LLM 往返轮次、二次方 Token 成本、墙钟延迟与 AST 白名单拦截',
  },
  'structured-tool-call': {
    id: 'codeact-vs-json-sim',
    title: '多轮 JSON 工具调用二次方成本与 CodeAct 范式对比器',
    subtitle: '定量拆解工具调用轮次膨胀对输入 Token 账本与延迟的冲击，定位范式切换拐点',
  },
  'kv-cache-phases': {
    id: 'cascade-gqa-sim',
    title: 'MHA / GQA / MLA 显存压缩与 FlashInfer Cascade 带宽模拟器',
    subtitle: '自由切换主流模型、并发与共享前缀，核对显存红线并观测 Cascade Attention 的 B× 带宽节省',
  },
  'vllm-sglang-lab': {
    id: 'cascade-gqa-sim',
    title: '推理引擎 KV 容量规划与共享前缀带宽节省模拟器',
    subtitle: '结合单卡 HBM 容量与 GQA/MLA 压缩比，定量测算最大并发上限与共享前缀收益',
  },
};

function extractFirstHeading(markdown) {
  const match = markdown.match(/^#\s+(.+?)\s*$/m);
  return match ? match[1].replace(/[*_`]/g, '').trim() : null;
}

function deriveNoteTitle(fileName, frontmatter, body) {
  if (typeof frontmatter.noteTitle === 'string' && frontmatter.noteTitle.trim()) {
    return frontmatter.noteTitle.trim();
  }
  if (fileName === 'index.md') {
    return '主笔记';
  }
  if (typeof frontmatter.title === 'string' && frontmatter.title.trim()) {
    return frontmatter.title.trim();
  }
  const heading = extractFirstHeading(body);
  if (heading) return heading;
  return fileName.replace(/\.md$/i, '');
}

function findCyclePath(nodesById) {
  const state = new Map();
  const stack = [];
  const stackIndex = new Map();
  const adjacency = new Map();

  for (const id of nodesById.keys()) {
    state.set(id, 0);
    adjacency.set(id, []);
  }
  for (const node of nodesById.values()) {
    for (const prereqId of node.prereqs) {
      if (adjacency.has(prereqId)) {
        adjacency.get(prereqId).push(node.id);
      }
    }
  }

  function dfs(currentId) {
    state.set(currentId, 1);
    stackIndex.set(currentId, stack.length);
    stack.push(currentId);

    for (const nextId of adjacency.get(currentId) ?? []) {
      const nextState = state.get(nextId) ?? 0;
      if (nextState === 1) {
        return [...stack.slice(stackIndex.get(nextId)), nextId];
      }
      if (nextState === 0) {
        const cycle = dfs(nextId);
        if (cycle) return cycle;
      }
    }

    stack.pop();
    stackIndex.delete(currentId);
    state.set(currentId, 2);
    return null;
  }

  for (const id of nodesById.keys()) {
    if (state.get(id) === 0) {
      const cycle = dfs(id);
      if (cycle) return cycle;
    }
  }
  return [];
}

function readLocalized(value, fallback) {
  if (value && typeof value === 'object' && 'en' in value && 'zhCN' in value) {
    return {
      en: String(value.en).trim(),
      zhCN: String(value.zhCN).trim(),
    };
  }
  const str = typeof value === 'string' && value.trim() ? value.trim() : fallback;
  return { en: str, zhCN: str };
}

function buildTrack(trackDirPath, trackId) {
  const metaPath = path.join(trackDirPath, '_track.json');
  let trackMeta = {};
  if (fs.existsSync(metaPath)) {
    trackMeta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  }

  const title = readLocalized(trackMeta.title, trackId);
  const shortTitle = trackMeta.shortTitle ? readLocalized(trackMeta.shortTitle, title.en) : title;
  const description = readLocalized(trackMeta.description, '');
  const group = typeof trackMeta.group === 'string' ? trackMeta.group : undefined;
  const groupLabel = trackMeta.groupLabel ? readLocalized(trackMeta.groupLabel, '') : undefined;
  const order = typeof trackMeta.order === 'number' ? trackMeta.order : 999;

  const nodeDirs = fs
    .readdirSync(trackDirPath, { withFileTypes: true })
    .filter((e) => e.isDirectory() && !e.name.startsWith('.') && !e.name.startsWith('_'))
    .sort((a, b) => a.name.localeCompare(b.name));

  const errors = [];
  const rawNodes = [];
  const nodesById = new Map();

  for (const dirEntry of nodeDirs) {
    const dirName = dirEntry.name;
    const nodeDirPath = path.join(trackDirPath, dirName);
    const indexPath = path.join(nodeDirPath, 'index.md');

    if (!fs.existsSync(indexPath)) {
      errors.push(`[${trackId}] 目录 "${dirName}" 缺少主文件 index.md`);
      continue;
    }

    let indexParsed;
    try {
      indexParsed = matter(fs.readFileSync(indexPath, 'utf8'));
    } catch (err) {
      errors.push(`[${trackId}] 解析 "${dirName}/index.md" Frontmatter 失败: ${err.message}`);
      continue;
    }

    const fm = indexParsed.data ?? {};
    const nodeErrors = [];

    if (typeof fm.id !== 'string' || !fm.id.trim()) {
      nodeErrors.push('缺少必填字段 id');
    } else if (!ID_PATTERN.test(fm.id.trim())) {
      nodeErrors.push(`id "${fm.id}" 仅允许小写字母、数字、连字符和下划线`);
    }

    if (typeof fm.title !== 'string' || !fm.title.trim()) {
      nodeErrors.push('缺少必填字段 title');
    }
    if (typeof fm.stage !== 'string' || !fm.stage.trim()) {
      nodeErrors.push('缺少必填字段 stage');
    }
    if (typeof fm.stageOrder !== 'number' || !Number.isInteger(fm.stageOrder) || fm.stageOrder < 1) {
      nodeErrors.push('stageOrder 必须为正整数');
    }
    if (typeof fm.order !== 'number' || !Number.isInteger(fm.order) || fm.order < 1) {
      nodeErrors.push('order 必须为正整数');
    }
    if (fm.prereqs !== undefined && !Array.isArray(fm.prereqs)) {
      nodeErrors.push('prereqs 必须为字符串数组');
    }
    if (fm.crossPrereqs !== undefined && !Array.isArray(fm.crossPrereqs)) {
      nodeErrors.push('crossPrereqs 必须为字符串数组');
    }

    const statusStr = typeof fm.status === 'string' ? fm.status.trim() : '';
    if (FORBIDDEN_MANUAL_STATUSES.has(statusStr)) {
      nodeErrors.push(`禁止手动填写 status: "${statusStr}"，请使用 todo | learning | mastered`);
    } else if (!VALID_RAW_STATUSES.has(statusStr)) {
      nodeErrors.push(`status 必须为 todo | learning | mastered（当前: "${fm.status}"）`);
    }

    if (typeof fm.deliverable !== 'string' || !fm.deliverable.trim()) {
      nodeErrors.push('缺少必填字段 deliverable');
    }

    if (nodeErrors.length > 0) {
      errors.push(`[${trackId}] 节点 "${dirName}/index.md" 校验失败:\n  - ${nodeErrors.join('\n  - ')}`);
      continue;
    }

    const id = fm.id.trim();
    if (nodesById.has(id)) {
      errors.push(`[${trackId}] 检测到重复节点 id "${id}"`);
      continue;
    }

    const prereqs = [...new Set((fm.prereqs ?? []).map((p) => String(p).trim()).filter(Boolean))];
    if (prereqs.includes(id)) {
      errors.push(`[${trackId}] 节点 "${id}" 不能依赖自身（自环）`);
      continue;
    }

    const crossPrereqs = [
      ...new Set((fm.crossPrereqs ?? []).map((p) => String(p).trim()).filter(Boolean)),
    ];

    const mdFiles = fs
      .readdirSync(nodeDirPath, { withFileTypes: true })
      .filter((f) => f.isFile() && f.name.toLowerCase().endsWith('.md'))
      .map((f) => f.name);

    const notes = mdFiles.map((fileName) => {
      const fullPath = path.join(nodeDirPath, fileName);
      const parsed =
        fileName === 'index.md' ? indexParsed : matter(fs.readFileSync(fullPath, 'utf8'));
      const body = parsed.content.trim();
      const stem = fileName.replace(/\.md$/i, '');
      const noteOrder =
        fileName === 'index.md'
          ? -Infinity
          : typeof parsed.data?.order === 'number'
            ? parsed.data.order
            : Number.MAX_SAFE_INTEGER;

      return {
        fileName,
        slug: stem,
        title: deriveNoteTitle(fileName, parsed.data ?? {}, body),
        isIndex: fileName === 'index.md',
        href:
          fileName === 'index.md'
            ? `/notes/${trackId}/${dirName}/`
            : `/notes/${trackId}/${dirName}/${stem}/`,
        entryId:
          fileName === 'index.md'
            ? `${trackId}/${dirName}`
            : `${trackId}/${dirName}/${stem}`,
        _order: noteOrder,
      };
    });

    notes.sort((a, b) => {
      if (a.isIndex !== b.isIndex) return a.isIndex ? -1 : 1;
      if (a._order !== b._order) return a._order - b._order;
      return a.fileName.localeCompare(b.fileName);
    });

    const cleanedNotes = notes.map(({ _order, ...rest }) => rest);
    const widget = WIDGET_REGISTRY[id];

    const nodeRecord = {
      id,
      trackId,
      dirName,
      indexLabel: '00',
      title: fm.title.trim(),
      titleEn: typeof fm.titleEn === 'string' && fm.titleEn.trim() ? fm.titleEn.trim() : fm.title.trim(),
      stage: fm.stage.trim(),
      stageEn: typeof fm.stageEn === 'string' && fm.stageEn.trim() ? fm.stageEn.trim() : fm.stage.trim(),
      stageOrder: fm.stageOrder,
      order: fm.order,
      prereqs,
      dependents: [],
      crossPrereqs,
      crossPrereqRefs: [],
      crossDependents: [],
      rawStatus: statusStr,
      computedStatus: 'locked',
      deliverable: fm.deliverable.trim(),
      href: `/notes/${trackId}/${dirName}/`,
      noteCount: cleanedNotes.length,
      hasLab: cleanedNotes.some((n) => n.slug === 'lab'),
      ...(widget ? { widget } : {}),
      notes: cleanedNotes,
    };

    rawNodes.push(nodeRecord);
    nodesById.set(id, nodeRecord);
  }

  for (const node of rawNodes) {
    for (const prereqId of node.prereqs) {
      if (!nodesById.has(prereqId)) {
        errors.push(`[${trackId}] 节点 "${node.id}" 引用了不存在的前置 id: "${prereqId}"`);
      }
    }
  }

  if (errors.length > 0) {
    throw new Error(`DAG 校验失败（共 ${errors.length} 处错误）:\n\n${errors.join('\n\n')}`);
  }

  // Kahn topological sort for cycle detection
  const inDegree = new Map();
  const childrenMap = new Map();
  for (const node of rawNodes) {
    inDegree.set(node.id, node.prereqs.length);
    childrenMap.set(node.id, []);
  }
  for (const node of rawNodes) {
    for (const prereqId of node.prereqs) {
      childrenMap.get(prereqId).push(node.id);
    }
  }

  const queue = [];
  for (const node of rawNodes) {
    if (inDegree.get(node.id) === 0) queue.push(node.id);
  }

  const topoOrder = [];
  while (queue.length > 0) {
    const curr = queue.shift();
    topoOrder.push(curr);
    for (const childId of childrenMap.get(curr) ?? []) {
      const next = inDegree.get(childId) - 1;
      inDegree.set(childId, next);
      if (next === 0) queue.push(childId);
    }
  }

  if (topoOrder.length !== rawNodes.length) {
    const cycle = findCyclePath(nodesById);
    throw new Error(
      `[${trackId}] DAG 检测到依赖环路（严禁循环依赖）: ${cycle.join(' -> ') || '未知环路'}`
    );
  }

  // Auto-derive computedStatus in topological order
  for (const id of topoOrder) {
    const node = nodesById.get(id);
    const allMastered = node.prereqs.every(
      (prereqId) => nodesById.get(prereqId).computedStatus === 'mastered'
    );
    if (!allMastered) {
      node.computedStatus = 'locked';
    } else if (node.rawStatus === 'todo') {
      node.computedStatus = 'unlocked';
    } else {
      node.computedStatus = node.rawStatus;
    }
  }

  const sortedNodes = [...rawNodes].sort((a, b) => {
    if (a.stageOrder !== b.stageOrder) return a.stageOrder - b.stageOrder;
    if (a.order !== b.order) return a.order - b.order;
    return a.id.localeCompare(b.id);
  });

  const sortIdx = new Map();
  sortedNodes.forEach((node, idx) => {
    node.indexLabel = String(idx + 1).padStart(2, '0');
    sortIdx.set(node.id, idx);
  });

  for (const node of sortedNodes) {
    node.prereqs.sort((a, b) => (sortIdx.get(a) ?? 0) - (sortIdx.get(b) ?? 0));
    const deps = childrenMap.get(node.id) ?? [];
    deps.sort((a, b) => (sortIdx.get(a) ?? 0) - (sortIdx.get(b) ?? 0));
    node.dependents = deps;
  }

  const edges = [];
  for (const node of sortedNodes) {
    for (const prereqId of node.prereqs) {
      const fromNode = nodesById.get(prereqId);
      edges.push({
        id: `${prereqId}->${node.id}`,
        from: prereqId,
        to: node.id,
        kind: fromNode.stageOrder === node.stageOrder ? 'same-row' : 'cross-row',
      });
    }
  }

  const stageMap = new Map();
  for (const node of sortedNodes) {
    if (!stageMap.has(node.stageOrder)) {
      stageMap.set(node.stageOrder, {
        stageOrder: node.stageOrder,
        stage: node.stage,
        stageEn: node.stageEn,
        nodeIds: [],
      });
    }
    stageMap.get(node.stageOrder).nodeIds.push(node.id);
  }
  const stages = [...stageMap.values()].sort((a, b) => a.stageOrder - b.stageOrder);

  const counts = {
    mastered: sortedNodes.filter((n) => n.computedStatus === 'mastered').length,
    learning: sortedNodes.filter((n) => n.computedStatus === 'learning').length,
    unlocked: sortedNodes.filter((n) => n.computedStatus === 'unlocked').length,
    locked: sortedNodes.filter((n) => n.computedStatus === 'locked').length,
  };

  return {
    id: trackId,
    title,
    shortTitle,
    description,
    ...(group ? { group } : {}),
    ...(groupLabel ? { groupLabel } : {}),
    order,
    href: `/notes/${trackId}/`,
    topoOrder,
    stages,
    nodes: sortedNodes,
    edges,
    summary: {
      totalNodes: sortedNodes.length,
      totalEdges: edges.length,
      totalNotes: sortedNodes.reduce((sum, n) => sum + n.noteCount, 0),
      totalLabs: sortedNodes.filter((n) => n.hasLab).length,
      totalWidgets: sortedNodes.filter((n) => Boolean(n.widget)).length,
      hasPersonalProgress: counts.mastered > 0 || counts.learning > 0,
      counts,
    },
  };
}

function linkCrossStageDependencies(tracks) {
  const byFullKey = new Map();
  const byNodeId = new Map();
  const trackById = new Map();

  for (const track of tracks) {
    trackById.set(track.id, track);
    for (const node of track.nodes) {
      byFullKey.set(`${track.id}/${node.id}`, node);
      if (!byNodeId.has(node.id)) {
        byNodeId.set(node.id, node);
      }
    }
  }

  const errors = [];
  for (const track of tracks) {
    for (const node of track.nodes) {
      for (const ref of node.crossPrereqs) {
        const target = ref.includes('/') ? byFullKey.get(ref) : byNodeId.get(ref);
        if (!target) {
          errors.push(`[${track.id}] 节点 "${node.id}" 引用了不存在的跨阶段前置: "${ref}"`);
          continue;
        }
        const targetTrack = trackById.get(target.trackId);
        node.crossPrereqRefs.push({
          trackId: target.trackId,
          nodeId: target.id,
          title: target.title,
          titleEn: target.titleEn,
          trackShortTitle: targetTrack.shortTitle,
          href: target.href,
        });
        target.crossDependents.push({
          trackId: track.id,
          nodeId: node.id,
          title: node.title,
          titleEn: node.titleEn,
          trackShortTitle: track.shortTitle,
          href: node.href,
        });
      }
    }
  }

  if (errors.length > 0) {
    throw new Error(`跨阶段依赖校验失败:\n\n${errors.join('\n')}`);
  }
}

export function buildDag(options = {}) {
  const rootDir = options.rootDir ?? DEFAULT_ROOT;
  const tracksDir = path.join(rootDir, 'src', 'content', 'tracks');
  const outputPath = path.join(rootDir, 'src', 'data', 'dag-tracks.json');
  const writeOutput = options.writeOutput ?? true;

  if (!fs.existsSync(tracksDir)) {
    throw new Error(`未找到路线内容目录: ${tracksDir}`);
  }

  const trackDirs = fs
    .readdirSync(tracksDir, { withFileTypes: true })
    .filter((e) => e.isDirectory() && !e.name.startsWith('.') && !e.name.startsWith('_'))
    .sort((a, b) => a.name.localeCompare(b.name));

  const tracks = trackDirs
    .map((entry) => buildTrack(path.join(tracksDir, entry.name), entry.name))
    .sort((a, b) => {
      if (a.order !== b.order) return a.order - b.order;
      return a.id.localeCompare(b.id);
    });

  linkCrossStageDependencies(tracks);

  const payload = {
    schemaVersion: 2,
    tracks,
  };

  if (writeOutput) {
    const serialized = `${JSON.stringify(payload, null, 2)}\n`;
    fs.mkdirSync(path.dirname(outputPath), { recursive: true });
    const existing = fs.existsSync(outputPath) ? fs.readFileSync(outputPath, 'utf8') : null;
    if (existing !== serialized) {
      fs.writeFileSync(outputPath, serialized, 'utf8');
    }
  }

  return payload;
}

const isDirectExecution =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectExecution) {
  try {
    const data = buildDag({ rootDir: DEFAULT_ROOT, writeOutput: true });
    console.log('✓ DAG 校验通过，已生成 src/data/dag-tracks.json');
    for (const track of data.tracks) {
      const { totalNodes, totalEdges, totalNotes, totalLabs, totalWidgets } = track.summary;
      console.log(
        `  - [${track.id}] ${track.title.zhCN}: ${totalNodes} 节点 / ${totalEdges} 边 / ${totalNotes} 篇文档 (Lab ${totalLabs} · 模拟器 ${totalWidgets})`
      );
    }
  } catch (err) {
    console.error(`\n✗ ${err.message}\n`);
    process.exit(1);
  }
}
