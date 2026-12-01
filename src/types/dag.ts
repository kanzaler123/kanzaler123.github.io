import type { LocalizedText } from '../content/site';

export type RawStatus = 'todo' | 'learning' | 'mastered';
export type ComputedStatus = 'mastered' | 'learning' | 'unlocked' | 'locked';

export interface DagNoteRef {
  fileName: string;
  slug: string;
  title: string;
  isIndex: boolean;
  href: string;
  entryId: string;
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
  rawStatus: RawStatus;
  computedStatus: ComputedStatus;
  deliverable: string;
  href: string;
  noteCount: number;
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
  description: LocalizedText;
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
