interface EdgeSpec {
  id: string;
  from: string;
  to: string;
}

interface NodeBox {
  id: string;
  stageOrder: number;
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
  cx: number;
  cy: number;
}

function buildRoundedOrthogonalPath(
  points: Array<{ x: number; y: number }>,
  maxRadius = 6
): string {
  if (points.length < 2) return '';

  const deduped: Array<{ x: number; y: number }> = [points[0]];
  for (let i = 1; i < points.length; i += 1) {
    const prev = deduped[deduped.length - 1];
    const curr = points[i];
    if (Math.hypot(curr.x - prev.x, curr.y - prev.y) > 0.5) {
      deduped.push(curr);
    }
  }

  const simplified: Array<{ x: number; y: number }> = [deduped[0]];
  for (let i = 1; i < deduped.length - 1; i += 1) {
    const a = simplified[simplified.length - 1];
    const b = deduped[i];
    const c = deduped[i + 1];
    const colX = Math.abs(a.x - b.x) < 0.5 && Math.abs(b.x - c.x) < 0.5;
    const colY = Math.abs(a.y - b.y) < 0.5 && Math.abs(b.y - c.y) < 0.5;
    if (!colX && !colY) simplified.push(b);
  }
  if (deduped.length > 1) simplified.push(deduped[deduped.length - 1]);

  if (simplified.length === 2) {
    const [p0, p1] = simplified;
    return `M ${p0.x.toFixed(1)} ${p0.y.toFixed(1)} L ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`;
  }

  let d = `M ${simplified[0].x.toFixed(1)} ${simplified[0].y.toFixed(1)}`;
  for (let i = 1; i < simplified.length - 1; i += 1) {
    const prev = simplified[i - 1];
    const curr = simplified[i];
    const next = simplified[i + 1];

    const v1x = curr.x - prev.x;
    const v1y = curr.y - prev.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;

    const len1 = Math.hypot(v1x, v1y);
    const len2 = Math.hypot(v2x, v2y);
    const r = Math.min(maxRadius, len1 / 2, len2 / 2);

    if (r < 0.5) {
      d += ` L ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
      continue;
    }

    const inX = curr.x - (v1x / len1) * r;
    const inY = curr.y - (v1y / len1) * r;
    const outX = curr.x + (v2x / len2) * r;
    const outY = curr.y + (v2y / len2) * r;

    d += ` L ${inX.toFixed(1)} ${inY.toFixed(1)}`;
    d += ` Q ${curr.x.toFixed(1)} ${curr.y.toFixed(1)} ${outX.toFixed(1)} ${outY.toFixed(1)}`;
  }

  const last = simplified[simplified.length - 1];
  return `${d} L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
}

function routeEdges(
  edges: EdgeSpec[],
  boxes: Map<string, NodeBox>,
  canvasWidth: number
): Map<string, string> {
  const allBoxes = [...boxes.values()];
  const GAP = 4;

  const isSameVisualRow = (a: NodeBox, b: NodeBox) =>
    Math.abs(a.cy - b.cy) < Math.min(a.height, b.height) * 0.5;

  const incomingCross = new Map<string, EdgeSpec[]>();
  for (const edge of edges) {
    const f = boxes.get(edge.from);
    const t = boxes.get(edge.to);
    if (!f || !t || isSameVisualRow(f, t)) continue;
    const list = incomingCross.get(edge.to) ?? [];
    list.push(edge);
    incomingCross.set(edge.to, list);
  }

  const targetAnchorX = new Map<string, number>();
  for (const [targetId, list] of incomingCross.entries()) {
    const t = boxes.get(targetId)!;
    const sorted = [...list].sort(
      (a, b) => (boxes.get(a.from)?.cx ?? 0) - (boxes.get(b.from)?.cx ?? 0)
    );
    if (sorted.length === 1) {
      targetAnchorX.set(sorted[0].id, t.cx);
    } else {
      const spread = Math.min(26, (t.width * 0.34) / (sorted.length - 1));
      sorted.forEach((edge, idx) => {
        targetAnchorX.set(edge.id, t.cx + (idx - (sorted.length - 1) / 2) * spread);
      });
    }
  }

  const gapSpans = new Map<string, Map<string, { sourceId: string; minX: number; maxX: number }>>();
  for (const edge of edges) {
    const f = boxes.get(edge.from);
    const t = boxes.get(edge.to);
    if (!f || !t || isSameVisualRow(f, t)) continue;
    const ex = targetAnchorX.get(edge.id) ?? t.cx;
    if (Math.abs(ex - f.cx) < 2) continue;

    const gapKey = `${f.stageOrder}->${t.stageOrder}`;
    if (!gapSpans.has(gapKey)) gapSpans.set(gapKey, new Map());
    const perSource = gapSpans.get(gapKey)!;
    const minX = Math.min(f.cx, ex);
    const maxX = Math.max(f.cx, ex);
    const prev = perSource.get(edge.from);
    if (prev) {
      prev.minX = Math.min(prev.minX, minX);
      prev.maxX = Math.max(prev.maxX, maxX);
    } else {
      perSource.set(edge.from, { sourceId: edge.from, minX, maxX });
    }
  }

  const gapLanes = new Map<string, { lanes: Map<string, number>; laneCount: number }>();
  for (const [gapKey, perSource] of gapSpans.entries()) {
    const spans = [...perSource.values()].sort((a, b) => a.minX - b.minX);
    const laneEnds: number[] = [];
    const lanes = new Map<string, number>();
    for (const span of spans) {
      let idx = laneEnds.findIndex((end) => end + 8 <= span.minX);
      if (idx === -1) {
        idx = laneEnds.length;
        laneEnds.push(span.maxX);
      } else {
        laneEnds[idx] = span.maxX;
      }
      lanes.set(span.sourceId, idx);
    }
    gapLanes.set(gapKey, { lanes, laneCount: laneEnds.length });
  }

  const out = new Map<string, string>();
  for (const edge of edges) {
    const f = boxes.get(edge.from);
    const t = boxes.get(edge.to);
    if (!f || !t) continue;

    if (isSameVisualRow(f, t)) {
      const l2r = f.cx <= t.cx;
      const minX = Math.min(f.right, t.right);
      const maxX = Math.max(f.left, t.left);
      const blocked = allBoxes.some(
        (b) => b.id !== f.id && b.id !== t.id && isSameVisualRow(b, f) && b.cx > minX && b.cx < maxX
      );
      if (!blocked) {
        const sx = l2r ? f.right + GAP : f.left - GAP;
        const ex = l2r ? t.left - GAP : t.right + GAP;
        const y = (f.cy + t.cy) / 2;
        out.set(edge.id, buildRoundedOrthogonalPath([{ x: sx, y }, { x: ex, y }]));
      } else {
        const hopY = Math.max(8, Math.min(f.top, t.top) - 18);
        out.set(
          edge.id,
          buildRoundedOrthogonalPath([
            { x: f.cx, y: f.top - GAP },
            { x: f.cx, y: hopY },
            { x: t.cx, y: hopY },
            { x: t.cx, y: t.top - GAP },
          ])
        );
      }
      continue;
    }

    const sx = f.cx;
    const sy = f.bottom + GAP;
    const ex = targetAnchorX.get(edge.id) ?? t.cx;
    const ey = t.top - GAP;

    const intermediate = allBoxes.filter(
      (b) =>
        b.id !== f.id &&
        b.id !== t.id &&
        b.stageOrder > Math.min(f.stageOrder, t.stageOrder) &&
        b.stageOrder < Math.max(f.stageOrder, t.stageOrder)
    );

    if (intermediate.length === 0) {
      if (Math.abs(ex - sx) < 2) {
        out.set(edge.id, buildRoundedOrthogonalPath([{ x: sx, y: sy }, { x: sx, y: ey }]));
      } else {
        const gapKey = `${f.stageOrder}->${t.stageOrder}`;
        const assign = gapLanes.get(gapKey);
        const laneIdx = assign?.lanes.get(edge.from) ?? 0;
        const laneCount = assign?.laneCount ?? 1;
        const step = Math.min(8, Math.max(0, (ey - sy - 16) / Math.max(1, laneCount)));
        const offset = laneCount > 1 ? (laneIdx - (laneCount - 1) / 2) * step : 0;
        const midY = (sy + ey) / 2 + offset;
        out.set(
          edge.id,
          buildRoundedOrthogonalPath([
            { x: sx, y: sy },
            { x: sx, y: midY },
            { x: ex, y: midY },
            { x: ex, y: ey },
          ])
        );
      }
    } else {
      const clear = (x: number) => intermediate.every((b) => x < b.left - 12 || x > b.right + 12);
      let routeX = (sx + ex) / 2;
      if (!clear(routeX)) {
        const leftGutter = Math.max(16, Math.min(...intermediate.map((b) => b.left)) - 24);
        const rightGutter = Math.min(canvasWidth - 16, Math.max(...intermediate.map((b) => b.right)) + 24);
        routeX =
          Math.abs(sx - leftGutter) + Math.abs(ex - leftGutter) <=
          Math.abs(sx - rightGutter) + Math.abs(ex - rightGutter)
            ? leftGutter
            : rightGutter;
      }
      out.set(
        edge.id,
        buildRoundedOrthogonalPath([
          { x: sx, y: sy },
          { x: sx, y: sy + 16 },
          { x: routeX, y: sy + 16 },
          { x: routeX, y: ey - 16 },
          { x: ex, y: ey - 16 },
          { x: ex, y: ey },
        ])
      );
    }
  }
  return out;
}

document.querySelectorAll<HTMLElement>('[data-dag-roadmap]').forEach((root) => {
  const stageEl = root.querySelector<HTMLElement>('[data-dag-stage]');
  const svgEl = root.querySelector<SVGSVGElement>('[data-dag-svg]');
  const edgeGroup = root.querySelector<SVGGElement>('[data-dag-edge-group]');
  const emptyEl = root.querySelector<HTMLElement>('[data-dag-empty]');
  const filterButtons = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-dag-filter]'));
  const slots = Array.from(root.querySelectorAll<HTMLElement>('[data-dag-slot]'));
  const rows = Array.from(root.querySelectorAll<HTMLElement>('[data-dag-row]'));

  if (!stageEl || !svgEl || !edgeGroup) return;

  const isPublicMode = root.dataset.publicMode === 'true';
  const edges: EdgeSpec[] = JSON.parse(root.dataset.dagEdges ?? '[]');
  const prereqsMap = new Map<string, string[]>();
  const dependentsMap = new Map<string, string[]>();
  const statusMap = new Map<string, string>();

  slots.forEach((slot) => {
    const id = slot.dataset.nodeId!;
    prereqsMap.set(id, (slot.dataset.prereqs ?? '').split(',').filter(Boolean));
    dependentsMap.set(id, (slot.dataset.dependents ?? '').split(',').filter(Boolean));
    statusMap.set(id, slot.dataset.status ?? 'locked');
  });

  const edgePaths = new Map<string, SVGPathElement>();
  const svgNs = 'http://www.w3.org/2000/svg';
  for (const edge of edges) {
    const path = document.createElementNS(svgNs, 'path');
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('stroke-linejoin', 'round');
    path.dataset.edgeId = edge.id;
    path.classList.add('dag-edge');
    edgeGroup.appendChild(path);
    edgePaths.set(edge.id, path);
  }

  let hoveredId: string | null = null;
  let rafId = 0;

  function visibleIds(): Set<string> {
    const set = new Set<string>();
    for (const slot of slots) {
      if (!slot.hidden) set.add(slot.dataset.nodeId!);
    }
    return set;
  }

  function applySpotlight() {
    const visible = visibleIds();
    const activeId = hoveredId && visible.has(hoveredId) ? hoveredId : null;

    const ancestors = new Set<string>();
    const directDeps = new Set<string>();
    if (activeId) {
      const stack = [...(prereqsMap.get(activeId) ?? [])];
      while (stack.length > 0) {
        const curr = stack.pop()!;
        if (!ancestors.has(curr) && prereqsMap.has(curr)) {
          ancestors.add(curr);
          for (const p of prereqsMap.get(curr) ?? []) {
            if (!ancestors.has(p)) stack.push(p);
          }
        }
      }
      for (const d of dependentsMap.get(activeId) ?? []) directDeps.add(d);
    }

    for (const slot of slots) {
      const id = slot.dataset.nodeId!;
      const status = statusMap.get(id);
      let tier: 'focus' | 'normal' | 'muted' = !isPublicMode && status === 'locked' ? 'muted' : 'normal';
      if (activeId) {
        if (id === activeId || ancestors.has(id)) tier = 'focus';
        else if (directDeps.has(id)) tier = 'normal';
        else tier = 'muted';
      }
      slot.dataset.tier = tier;
    }

    const tierRank = { muted: 0, primary: 1, upstream: 2 } as const;
    const ordered: Array<{ el: SVGPathElement; rank: number }> = [];

    for (const edge of edges) {
      const el = edgePaths.get(edge.id)!;
      const bothVisible = visible.has(edge.from) && visible.has(edge.to);
      el.style.display = bothVisible ? '' : 'none';
      if (!bothVisible) continue;

      let tier: 'muted' | 'primary' | 'upstream';
      if (activeId) {
        if (edge.to === activeId || ancestors.has(edge.to)) tier = 'upstream';
        else if (edge.from === activeId) tier = 'primary';
        else tier = 'muted';
      } else {
        tier = !isPublicMode && statusMap.get(edge.to) === 'locked' ? 'muted' : 'primary';
      }

      el.dataset.edgeTier = tier;
      if (tier === 'upstream') {
        el.setAttribute('marker-end', 'url(#star-arrow-upstream)');
      } else if (tier === 'primary') {
        el.setAttribute('marker-end', 'url(#star-arrow-primary)');
      } else {
        el.setAttribute('marker-end', 'url(#star-arrow-muted)');
      }
      ordered.push({ el, rank: tierRank[tier] });
    }

    // Layer muted -> primary -> upstream so highlighted starlight arrows draw on top
    ordered.sort((a, b) => a.rank - b.rank).forEach(({ el }) => edgeGroup!.appendChild(el));
  }

  function measureAndRoute() {
    rafId = 0;
    const stageRect = stageEl!.getBoundingClientRect();
    const width = stageEl!.scrollWidth || stageRect.width;
    const height = stageEl!.scrollHeight || stageRect.height;

    svgEl!.setAttribute('width', String(width));
    svgEl!.setAttribute('height', String(height));

    const boxes = new Map<string, NodeBox>();
    for (const slot of slots) {
      if (slot.hidden) continue;
      const r = slot.getBoundingClientRect();
      const left = r.left - stageRect.left;
      const top = r.top - stageRect.top;
      boxes.set(slot.dataset.nodeId!, {
        id: slot.dataset.nodeId!,
        stageOrder: Number(slot.dataset.stageOrder ?? '1'),
        left,
        top,
        right: left + r.width,
        bottom: top + r.height,
        width: r.width,
        height: r.height,
        cx: left + r.width / 2,
        cy: top + r.height / 2,
      });
    }

    const visibleEdges = edges.filter((e) => boxes.has(e.from) && boxes.has(e.to));
    const routed = routeEdges(visibleEdges, boxes, width);
    for (const edge of edges) {
      const pathEl = edgePaths.get(edge.id)!;
      const d = routed.get(edge.id);
      if (d) {
        pathEl.setAttribute('d', d);
      } else {
        pathEl.removeAttribute('d');
      }
    }
    applySpotlight();
  }

  function scheduleMeasure() {
    if (!rafId) rafId = requestAnimationFrame(measureAndRoute);
  }

  function applyFilter(next: 'all' | 'active') {
    hoveredId = null;
    filterButtons.forEach((btn) => {
      const isSelected = btn.dataset.dagFilter === next;
      btn.setAttribute('aria-pressed', String(isSelected));
      btn.classList.toggle('is-active', isSelected);
    });

    let visibleCount = 0;
    for (const slot of slots) {
      const status = slot.dataset.status;
      const show = next === 'all' || status === 'learning' || status === 'unlocked';
      slot.hidden = !show;
      if (show) visibleCount += 1;
    }

    for (const row of rows) {
      const hasVisible = Array.from(row.querySelectorAll<HTMLElement>('[data-dag-slot]')).some(
        (s) => !s.hidden
      );
      row.hidden = !hasVisible;
    }

    if (emptyEl) emptyEl.hidden = visibleCount > 0;
    scheduleMeasure();
  }

  filterButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      applyFilter(btn.dataset.dagFilter === 'active' ? 'active' : 'all');
    });
  });

  root.querySelector<HTMLButtonElement>('[data-dag-reset]')?.addEventListener('click', () => {
    applyFilter('all');
  });

  slots.forEach((slot) => {
    const id = slot.dataset.nodeId!;
    const card = slot.querySelector('a');
    card?.addEventListener('mouseenter', () => {
      hoveredId = id;
      applySpotlight();
    });
    card?.addEventListener('mouseleave', () => {
      hoveredId = null;
      applySpotlight();
    });
    card?.addEventListener('focus', () => {
      hoveredId = id;
      applySpotlight();
    });
    card?.addEventListener('blur', () => {
      hoveredId = null;
      applySpotlight();
    });
  });

  const observer = new ResizeObserver(scheduleMeasure);
  observer.observe(stageEl);
  slots.forEach((s) => observer.observe(s));
  window.addEventListener('resize', scheduleMeasure, { passive: true });
  if (document.fonts?.ready) {
    document.fonts.ready.then(scheduleMeasure);
  }

  // Re-measure when locale toggles (title width/wrapping can change between EN/zh-CN)
  const localeObserver = new MutationObserver(scheduleMeasure);
  localeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-locale'],
  });

  measureAndRoute();
});

export {};
