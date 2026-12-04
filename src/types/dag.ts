import type { LocalizedText } from '../content/site';

export type RawStatus = 'todo' | 'learning' | 'mastered';
export type ComputedStatus = 'mastered' | 'learning' | 'unlocked' | 'locked';
export type TrackGroup = 'foundation' | 'agent' | 'ai' | 'convergence';

export interface DagNoteRef {
  fileName: string;
  slug: string;
  title: string;
  isIndex: boolean;
  href: string;
  entryId: string;
}

export interface DagWidgetMeta {
  id:
    | 'gpu-memory-hierarchy'
    | 'roofline-calculator'
    | 'kv-paged-simulator'
    | 'continuous-batching-sim'
    | 'agent-runtime-sim'
    | 'float-bit-explorer'
    | 'autograd-dag-sim'
    | 'attention-heatmap-sim'
    | 'event-loop-lag-sim'
    | 'cpu-cache-line-sim'
    | 'virtual-mem-mmu-sim'
    | 'torch-compile-graph-sim'
    | 'online-softmax-tiler'
    | 'zero-4d-parallel-sim'
    | 'dualpipe-moe-sim'
    | 'quant-spec-curve-sim'
    | 'pd-disagg-router-sim'
    | 'mcp-a2a-inspector'
    | 'context-budget-sim'
    | 'grpo-loss-mask-sim'
    | 'camel-security-sim'
    | 'nvfp4-quant-sim'
    | 'seq-packing-sim'
    | 'warmpool-sandbox-sim'
    | 'codeact-vs-json-sim'
    | 'cascade-gqa-sim';
  title: string;
  subtitle: string;
}

export interface DagCrossRef {
  trackId: string;
  nodeId: string;
  title: string;
  titleEn: string;
  trackShortTitle: LocalizedText;
  href: string;
}

export interface DagNode {
  id: string;
  trackId: string;
  dirName: string;
  indexLabel: string;
  title: string;
  titleEn: string;
  stage: string;
  stageEn: string;
  stageOrder: number;
  order: number;
  prereqs: string[];
  dependents: string[];
  crossPrereqs: string[];
  crossPrereqRefs: DagCrossRef[];
  crossDependents: DagCrossRef[];
  rawStatus: RawStatus;
  computedStatus: ComputedStatus;
  deliverable: string;
  href: string;
  noteCount: number;
  hasLab: boolean;
  widget?: DagWidgetMeta;
  notes: DagNoteRef[];
}

export interface DagEdge {
  id: string;
  from: string;
  to: string;
  kind: 'same-row' | 'cross-row';
}

export interface DagStageGroup {
  stageOrder: number;
  stage: string;
  stageEn: string;
  nodeIds: string[];
}

export interface DagTrack {
  id: string;
  title: LocalizedText;
  shortTitle: LocalizedText;
  description: LocalizedText;
  group?: TrackGroup;
  groupLabel?: LocalizedText;
  order: number;
  href: string;
  topoOrder: string[];
  stages: DagStageGroup[];
  nodes: DagNode[];
  edges: DagEdge[];
  summary: {
    totalNodes: number;
    totalEdges: number;
    totalNotes: number;
    totalLabs: number;
    totalWidgets: number;
    hasPersonalProgress: boolean;
    counts: Record<ComputedStatus, number>;
  };
}

export interface DagTracksSnapshot {
  schemaVersion: number;
  tracks: DagTrack[];
}

export const STATUS_ORDER: ComputedStatus[] = ['mastered', 'learning', 'unlocked', 'locked'];

export const STATUS_LABELS: Record<ComputedStatus, LocalizedText> = {
  mastered: { en: 'Mastered', zhCN: '已掌握' },
  learning: { en: 'Learning', zhCN: '学习中' },
  unlocked: { en: 'Unlocked', zhCN: '已解锁' },
  locked: { en: 'Locked', zhCN: '未解锁' },
};
