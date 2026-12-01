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
  const description = readLocalized(trackMeta.description, '');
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
      rawStatus: statusStr,
      computedStatus: 'locked',
      deliverable: fm.deliverable.trim(),
      href: `/notes/${trackId}/${dirName}/`,
      noteCount: cleanedNotes.length,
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

  return {
    id: trackId,
    title,
    description,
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
      counts: {
        mastered: sortedNodes.filter((n) => n.computedStatus === 'mastered').length,
        learning: sortedNodes.filter((n) => n.computedStatus === 'learning').length,
        unlocked: sortedNodes.filter((n) => n.computedStatus === 'unlocked').length,
        locked: sortedNodes.filter((n) => n.computedStatus === 'locked').length,
      },
    },
  };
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

  const payload = {
    schemaVersion: 1,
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
      const { counts, totalNodes, totalEdges, totalNotes } = track.summary;
      console.log(
        `  - [${track.id}] ${track.title.zhCN}: ${totalNodes} 节点 / ${totalEdges} 边 / ${totalNotes} 笔记 (已掌握 ${counts.mastered} · 学习中 ${counts.learning} · 已解锁 ${counts.unlocked} · 未解锁 ${counts.locked})`
      );
    }
  } catch (err) {
    console.error(`\n✗ ${err.message}\n`);
    process.exit(1);
  }
}
