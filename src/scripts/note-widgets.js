/* Zero-dependency Interactive Teaching Simulators for AI x Agent Infra Study Studio */
let extraWidgetModPromise = null;
function loadExtraWidgetMod() {
  if (!extraWidgetModPromise) extraWidgetModPromise = import('./widgets-extra.js');
  return extraWidgetModPromise;
}

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function mountNodeWidget(container, widgetMeta, nodeId) {
  if (!container || !widgetMeta) return;
  const { id } = widgetMeta;
  if (id === 'roofline-calculator') return mountRooflineWidget(container, widgetMeta);
  if (id === 'gpu-memory-hierarchy') return mountGpuMemoryWidget(container, widgetMeta);
  if (id === 'kv-paged-simulator') return mountKvPagedWidget(container, widgetMeta, nodeId);
  if (id === 'continuous-batching-sim') return mountContinuousBatchingWidget(container, widgetMeta);
  if (id === 'agent-runtime-sim') return mountAgentRuntimeWidget(container, widgetMeta, nodeId);
  return loadExtraWidgetMod().then((mod) => {
    if (!container.isConnected) return;
    return mod.mountExtraWidget(container, widgetMeta, nodeId);
  });
}

/* ============================================================================
 * 1. Roofline Interactive Calculator & Log-Log SVG Chart
 * ========================================================================== */
function mountRooflineWidget(container, meta) {
  const PRESETS = {
    rtx4090: { label: 'RTX 4090 (FP16)', peak: 165, bw: 1.01 },
    a100: { label: 'A100-80G SXM (BF16)', peak: 312, bw: 2.04 },
    h100_bf16: { label: 'H100 SXM (BF16)', peak: 989, bw: 3.35 },
    h100_fp8: { label: 'H100 SXM (FP8)', peak: 1979, bw: 3.35 },
  };
  const OPS = [
    { label: 'VectorAdd', ai: 0.25 },
    { label: 'Decode MatVec (B=1)', ai: 1.0 },
    { label: 'Fused RMSNorm', ai: 1.5 },
    { label: 'Decode GQA (g=8)', ai: 8 },
    { label: 'Decode Batch=32', ai: 32 },
    { label: 'Prefill GEMM (M=512)', ai: 220 },
  ];

  const st = {
    preset: 'a100',
    peak: 312,
    bw: 2.04,
    aiLog2: 5, // 2^5 = 32 FLOPs/Byte
    empirical: false,
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · ROOFLINE MODEL</span>
          <h3 class="widget-title">${esc(meta.title)}</h3>
          <p class="widget-sub">${esc(meta.subtitle)}</p>
        </div>
        <div class="widget-presets" data-rf-presets>
          ${Object.entries(PRESETS)
            .map(
              ([k, v]) =>
                `<button type="button" class="widget-chip ${k === st.preset ? 'is-active' : ''}" data-preset="${k}">${esc(v.label)}</button>`
            )
            .join('')}
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="widget-controls">
          <label class="widget-slider">
            <div class="widget-slider__row">
              <span>GPU 峰值算力 π</span>
              <strong data-out="peak">312 TFLOPS</strong>
            </div>
            <input type="range" min="40" max="2200" step="10" value="${st.peak}" data-in="peak" />
          </label>

          <label class="widget-slider">
            <div class="widget-slider__row">
              <span>HBM 显存带宽 β</span>
              <strong data-out="bw">2.04 TB/s</strong>
            </div>
            <input type="range" min="0.4" max="8.0" step="0.05" value="${st.bw}" data-in="bw" />
          </label>

          <label class="widget-slider">
            <div class="widget-slider__row">
              <span>算子算术强度 (AI)</span>
              <strong data-out="ai">32.0 FLOPs/Byte</strong>
            </div>
            <input type="range" min="-2" max="10" step="0.1" value="${st.aiLog2}" data-in="aiLog2" />
          </label>

          <div class="widget-ops">
            <span class="widget-ops__label">典型算子打点：</span>
            ${OPS.map(
              (o) =>
                `<button type="button" class="widget-chip widget-chip--sm" data-op-ai="${o.ai}">${esc(o.label)} (${o.ai})</button>`
            ).join('')}
          </div>

          <label class="widget-toggle">
            <input type="checkbox" data-in="empirical" />
            <span>启用生产经验屋顶折扣（算力 ×80%，带宽 ×85%，贴近真实实测天花板）</span>
          </label>

          <div class="widget-kpi-grid">
            <div class="widget-kpi">
              <span>性能上限</span>
              <strong data-out="attain">—</strong>
            </div>
            <div class="widget-kpi">
              <span>算术强度拐点 AI*</span>
              <strong data-out="ridge">—</strong>
            </div>
            <div class="widget-kpi widget-kpi--wide">
              <span>理论模型下的主导瓶颈</span>
              <strong data-out="bound">—</strong>
            </div>
          </div>
        </div>

        <div class="widget-viz">
          <svg class="rf-svg" viewBox="0 0 460 270" data-rf-svg></svg>
          <div class="widget-note">
            严谨提示：Roofline 给出的是<strong>理想/经验性能上界</strong>；实际算子还可能受 Kernel Launch 开销、小尺寸 Wave Quantization、L2 缓存命中或同步等待影响而落在屋顶下方。
          </div>
        </div>
      </div>
    </div>
  `;

  const peakIn = container.querySelector('[data-in="peak"]');
  const bwIn = container.querySelector('[data-in="bw"]');
  const aiIn = container.querySelector('[data-in="aiLog2"]');
  const empIn = container.querySelector('[data-in="empirical"]');
  const svg = container.querySelector('[data-rf-svg]');

  function render() {
    const effPeak = st.empirical ? st.peak * 0.8 : st.peak;
    const effBw = st.empirical ? st.bw * 0.85 : st.bw;
    const ai = Math.pow(2, st.aiLog2);
    const ridge = effPeak / effBw; // TFLOPS / (TB/s) = FLOPs/Byte
    const memCap = effBw * ai;
    const attain = Math.min(effPeak, memCap);

    let boundText = 'Memory-bound · 显存带宽受限（优先融合算子 / 增大 Batch / 权重量化）';
    let boundColor = 'var(--learning)';
    if (ai >= ridge * 1.15) {
      boundText = 'Compute-bound · 算力受限（优先 Tensor Core / FP8 / 减少冗余 FLOPs）';
      boundColor = 'var(--mastered)';
    } else if (ai >= ridge * 0.85) {
      boundText = '拐点平衡区 · 带宽与算力接近均衡（微调分块与流水线重叠）';
      boundColor = 'var(--accent)';
    }

    container.querySelector('[data-out="peak"]').textContent = `${st.peak.toFixed(0)} TFLOPS${st.empirical ? ` (经验 ${effPeak.toFixed(0)})` : ''}`;
    container.querySelector('[data-out="bw"]').textContent = `${st.bw.toFixed(2)} TB/s${st.empirical ? ` (经验 ${effBw.toFixed(2)})` : ''}`;
    container.querySelector('[data-out="ai"]').textContent = `${ai < 10 ? ai.toFixed(2) : ai.toFixed(1)} FLOPs/Byte`;
    container.querySelector('[data-out="attain"]').textContent = `${attain < 10 ? attain.toFixed(2) : attain.toFixed(1)} TFLOPS`;
    container.querySelector('[data-out="ridge"]').textContent = `${ridge.toFixed(1)} FLOPs/B`;
    const boundEl = container.querySelector('[data-out="bound"]');
    boundEl.textContent = boundText;
    boundEl.style.color = boundColor;

    // Draw log-log Roofline SVG: x in [0.25, 1024] (log2 -2..10), y in [0.25, 4096] (log2 -2..12)
    const padL = 50;
    const padR = 18;
    const padT = 18;
    const padB = 38;
    const W = 460;
    const H = 270;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const minX = -2;
    const maxX = 10;
    const minY = -2;
    const maxY = 12;

    const mapX = (val) => padL + ((Math.log2(Math.max(0.25, Math.min(1024, val))) - minX) / (maxX - minX)) * plotW;
    const mapY = (val) => padT + plotH - ((Math.log2(Math.max(0.25, Math.min(4096, val))) - minY) / (maxY - minY)) * plotH;

    const xTicks = [0.25, 1, 4, 16, 64, 256, 1024];
    const yTicks = [1, 4, 16, 64, 256, 1024, 4096];

    const gridX = xTicks
      .map((t) => {
        const x = mapX(t);
        return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="2 3" />
                <text x="${x}" y="${padT + plotH + 15}" text-anchor="middle" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">${t}</text>`;
      })
      .join('');

    const gridY = yTicks
      .map((t) => {
        const y = mapY(t);
        return `<line x1="${padL}" y1="${y}" x2="${padL + plotW}" y2="${y}" stroke="var(--border)" stroke-dasharray="2 3" />
                <text x="${padL - 7}" y="${y + 3}" text-anchor="end" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">${t}</text>`;
      })
      .join('');

    // Build ideal curve (dashed if empirical is on) and active curve
    const buildCurve = (pVal, bVal) => {
      const r = pVal / bVal;
      const pts = [0.25, r, 1024].map((x) => {
        const y = Math.min(pVal, bVal * x);
        return `${mapX(x).toFixed(1)},${mapY(y).toFixed(1)}`;
      });
      return pts.join(' ');
    };

    const ridgeX = mapX(ridge);
    const ridgeY = mapY(effPeak);
    const curX = mapX(ai);
    const curY = mapY(attain);

    svg.innerHTML = `
      <rect x="${padL}" y="${padT}" width="${Math.max(0, ridgeX - padL)}" height="${plotH}" fill="var(--learning-bg)" opacity="0.45" />
      <rect x="${ridgeX}" y="${padT}" width="${Math.max(0, padL + plotW - ridgeX)}" height="${plotH}" fill="var(--mastered-bg)" opacity="0.45" />
      ${gridX}
      ${gridY}
      <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--border-strong)" />
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--border-strong)" />
      ${
        st.empirical
          ? `<polyline points="${buildCurve(st.peak, st.bw)}" fill="none" stroke="var(--ink-muted)" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.7" />`
          : ''
      }
      <polyline points="${buildCurve(effPeak, effBw)}" fill="none" stroke="var(--accent)" stroke-width="2.6" stroke-linejoin="round" />
      <line x1="${ridgeX}" y1="${ridgeY}" x2="${ridgeX}" y2="${padT + plotH}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="3 3" />
      <circle cx="${ridgeX}" cy="${ridgeY}" r="4" fill="var(--surface)" stroke="var(--accent)" stroke-width="2" />
      <text x="${Math.min(padL + plotW - 60, ridgeX + 6)}" y="${Math.max(padT + 14, ridgeY - 6)}" font-size="10.5" fill="var(--accent)" font-family="var(--mono)">AI*=${ridge.toFixed(0)}</text>

      <line x1="${curX}" y1="${curY}" x2="${curX}" y2="${padT + plotH}" stroke="${boundColor}" stroke-width="1.4" stroke-dasharray="2 2" />
      <line x1="${padL}" y1="${curY}" x2="${curX}" y2="${curY}" stroke="${boundColor}" stroke-width="1.4" stroke-dasharray="2 2" />
      <circle cx="${curX}" cy="${curY}" r="6" fill="${boundColor}" stroke="var(--surface)" stroke-width="2" />

      <text x="${padL + 8}" y="${padT + 14}" font-size="10.5" font-weight="600" fill="var(--learning)">Memory-bound 斜坡</text>
      <text x="${padL + plotW - 8}" y="${padT + 14}" text-anchor="end" font-size="10.5" font-weight="600" fill="var(--mastered)">Compute-bound 屋顶</text>
      <text x="${padL + plotW / 2}" y="${H - 5}" text-anchor="middle" font-size="11" fill="var(--ink-secondary)">算术强度 AI (FLOPs / Byte, 对数轴)</text>
      <text x="14" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" fill="var(--ink-secondary)" transform="rotate(-90 14 ${padT + plotH / 2})">吞吐 TFLOPS (对数轴)</text>
    `;
  }

  container.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.preset;
      const p = PRESETS[key];
      if (!p) return;
      st.preset = key;
      st.peak = p.peak;
      st.bw = p.bw;
      peakIn.value = String(st.peak);
      bwIn.value = String(st.bw);
      container.querySelectorAll('[data-preset]').forEach((b) => b.classList.toggle('is-active', b.dataset.preset === key));
      render();
    });
  });

  peakIn.addEventListener('input', () => {
    st.peak = Number(peakIn.value);
    render();
  });
  bwIn.addEventListener('input', () => {
    st.bw = Number(bwIn.value);
    render();
  });
  aiIn.addEventListener('input', () => {
    st.aiLog2 = Number(aiIn.value);
    render();
  });
  empIn.addEventListener('change', () => {
    st.empirical = empIn.checked;
    render();
  });
  container.querySelectorAll('[data-op-ai]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.aiLog2 = Math.log2(Number(btn.dataset.opAi));
      aiIn.value = String(st.aiLog2.toFixed(2));
      render();
    });
  });

  render();
}

/* ============================================================================
 * 2. GPU Memory Hierarchy & Tiling Traffic Visualizer
 * ========================================================================== */
function mountGpuMemoryWidget(container, meta) {
  const GPUS = {
    h100: {
      name: 'NVIDIA H100 SXM5 (Hopper)',
      sms: 132,
      tiers: [
        { id: 'reg', name: 'Registers 寄存器文件', scope: 'Thread 私有', cap: '256 KB / SM (~33 MB 全卡)', bw: '~33 TB/s (片上聚合极高)', lat: 1, latLabel: '~1 cycle', color: '#059669', tip: '存放累加器与局部标量；寄存器溢出 (Register Spilling) 会跌落到 Local Memory (HBM) 造成性能雪崩。' },
        { id: 'smem', name: 'Shared Memory / L1', scope: 'Thread Block (CTA) 共享', cap: '最高 228 KB / SM', bw: '~19–33 TB/s 片上', lat: 25, latLabel: '~20–30 cycles', color: '#2563eb', tip: '软件可控片上缓存，是 Tiled GEMM 与 FlashAttention 消除 HBM 往返的核心战场；需避免 32-Bank Conflict。' },
        { id: 'l2', name: 'L2 Cache', scope: '全 GPU 所有 SM 共享', cap: '50 MB', bw: '~12 TB/s', lat: 200, latLabel: '~200 cycles', color: '#7c3aed', tip: '硬件自动管理；通过 L2 Swizzling / Persistent Kernel 提高 Tile 命中率可显著降 HBM 压力。' },
        { id: 'hbm', name: 'HBM3 显存 (Global)', scope: '全 GPU 全局显存', cap: '80 GB', bw: '3.35 TB/s', lat: 500, latLabel: '~400–600 cycles', color: '#d97706', tip: 'LLM 推理 Decode 阶段最主要的瓶颈墙；务必保证 Warp 内 32 线程合并访存 (Memory Coalescing)。' },
        { id: 'pcie', name: 'Host DRAM (PCIe Gen5)', scope: 'CPU 主机内存', cap: '512 GB – 2 TB', bw: '~64 GB/s (双向 128)', lat: 10000, latLabel: '~10,000+ cycles', color: '#dc2626', tip: '比 HBM 慢 ~50×；KV Cache Offload 或激活卸载必须配合 Pinned Memory + 异步 DMA Stream 掩盖传输。' },
      ],
    },
    rtx4090: {
      name: 'NVIDIA RTX 4090 (Ada)',
      sms: 128,
      tiers: [
        { id: 'reg', name: 'Registers 寄存器文件', scope: 'Thread 私有', cap: '256 KB / SM (~32 MB 全卡)', bw: '~30+ TB/s 片上', lat: 1, latLabel: '~1 cycle', color: '#059669', tip: '单线程最快存储；每线程最多 255 个 32-bit 寄存器，用太多会压低 SM Active Warps (Occupancy)。' },
        { id: 'smem', name: 'Shared Memory / L1', scope: 'Thread Block 共享', cap: '最高 100 KB / SM (128KB 共享池)', bw: '~15–20 TB/s 片上', lat: 25, latLabel: '~20–30 cycles', color: '#2563eb', tip: '手写 CUDA/Triton 分块算子的关键片上空间，容量小于 H100，选 Tile Size 时需更克制。' },
        { id: 'l2', name: 'L2 Cache (超大 L2)', scope: '全 GPU 共享', cap: '72 MB', bw: '~5–6 TB/s', lat: 200, latLabel: '~200 cycles', color: '#7c3aed', tip: 'Ada 架构拥有超大 72MB L2，小模型权重或短上下文 KV 在 L2 命中时可短暂突破 HBM/GDDR 带宽墙。' },
        { id: 'hbm', name: 'GDDR6X 显存 (Global)', scope: '全 GPU 全局显存', cap: '24 GB', bw: '1.01 TB/s', lat: 500, latLabel: '~450–600 cycles', color: '#d97706', tip: '单卡自测最常撞上的带宽墙；W4A16 量化能把 7B 模型权重读取量砍到 1/4，立竿见影提升 Decode TPS。' },
        { id: 'pcie', name: 'Host DRAM (PCIe Gen4)', scope: 'CPU 主机内存', cap: '32 – 256 GB', bw: '~32 GB/s', lat: 12000, latLabel: '~12,000+ cycles', color: '#dc2626', tip: '比 GDDR6X 慢 ~30×，尽量避免训练/推理主循环里频繁 `.cpu()` 或 `.item()` 同步拷回。' },
      ],
    },
  };

  const st = { gpu: 'h100', activeTier: 'smem', tile: 64 };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · GPU MEMORY HIERARCHY</span>
          <h3 class="widget-title">${esc(meta.title)}</h3>
          <p class="widget-sub">${esc(meta.subtitle)}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip is-active" data-gpu="h100">H100 SXM5</button>
          <button type="button" class="widget-chip" data-gpu="rtx4090">RTX 4090 (单卡)</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="mem-stack" data-mem-stack></div>
        <div class="mem-detail">
          <div class="mem-detail-card" data-mem-detail></div>
          <div class="tiling-box">
            <div class="tiling-box__head">
              <strong>分块 Tiling 访存缩减实验（BF16 GEMM 4096×4096）</strong>
              <div class="widget-presets" data-tile-btns>
                ${[1, 16, 32, 64, 128]
                  .map(
                    (b) =>
                      `<button type="button" class="widget-chip widget-chip--sm ${b === st.tile ? 'is-active' : ''}" data-tile="${b}">${b === 1 ? '无分块' : `B=${b}`}</button>`
                  )
                  .join('')}
              </div>
            </div>
            <div class="tiling-stats" data-tile-stats></div>
          </div>
        </div>
      </div>
    </div>
  `;

  function render() {
    const spec = GPUS[st.gpu];
    const stackEl = container.querySelector('[data-mem-stack]');
    stackEl.innerHTML = spec.tiers
      .map((t, idx) => {
        const logWidth = Math.min(100, Math.round((Math.log10(t.lat + 1) / 4.2) * 100));
        return `
          <button type="button" class="mem-tier-btn ${t.id === st.activeTier ? 'is-active' : ''}" data-tier-id="${t.id}" style="--tier-c:${t.color}">
            <div class="mem-tier-btn__top">
              <strong>L${idx} · ${esc(t.name)}</strong>
              <span class="mem-badge">${esc(t.latLabel)}</span>
            </div>
            <div class="mem-tier-btn__meta">
              <span>容量: ${esc(t.cap)}</span>
              <span>带宽: ${esc(t.bw)}</span>
            </div>
            <div class="mem-lat-bar"><span style="width:${Math.max(6, logWidth)}%;background:${t.color}"></span></div>
          </button>`;
      })
      .join('');

    stackEl.querySelectorAll('[data-tier-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        st.activeTier = btn.dataset.tierId;
        render();
      });
    });

    const cur = spec.tiers.find((t) => t.id === st.activeTier) || spec.tiers[0];
    container.querySelector('[data-mem-detail]').innerHTML = `
      <div class="mem-detail__title" style="color:${cur.color}">${esc(cur.name)} · <small>${esc(spec.name)}</small></div>
      <div class="widget-kpi-grid" style="margin:10px 0">
        <div class="widget-kpi"><span>可见作用域</span><strong>${esc(cur.scope)}</strong></div>
        <div class="widget-kpi"><span>典型延迟</span><strong>${esc(cur.latLabel)}</strong></div>
        <div class="widget-kpi"><span>容量规格</span><strong>${esc(cur.cap)}</strong></div>
        <div class="widget-kpi"><span>峰值带宽</span><strong>${esc(cur.bw)}</strong></div>
      </div>
      <div class="widget-note" style="margin-top:6px"><strong>工程关键点：</strong>${esc(cur.tip)}</div>
    `;

    // Tiling math: Naive C[i,j] loads 2*K elements from HBM per output element => 2 * N^3 * 2 bytes
    const N = 4096;
    const B = st.tile;
    const naiveBytesGB = (2 * N * N * N * 2) / 1e9; // ~274.9 GB
    const tiledBytesGB = naiveBytesGB / B;
    const smemKB = B === 1 ? 0 : (2 * B * B * 2) / 1024; // A_tile + B_tile in BF16 (double-buffered would be 2x)
    const smemLimitKB = st.gpu === 'h100' ? 228 : 100;
    const warn = smemKB * 2 > smemLimitKB
      ? `⚠ 双缓冲需 ${(smemKB * 2).toFixed(0)} KB > ${smemLimitKB} KB/SM，将导致块无法驻留或 SM Occupancy 暴跌！`
      : B === 1
        ? '⚠ 无片上复用：每个元素重复从显存读 4096 次，严重撞上显存带宽墙。'
        : `✓ HBM 访存量降至 1/${B}；双缓冲片上占 ${(smemKB * 2).toFixed(1)} KB / ${smemLimitKB} KB SM 上限。`;

    container.querySelector('[data-tile-stats]').innerHTML = `
      <div class="widget-kpi-grid">
        <div class="widget-kpi"><span>单次 GEMM HBM 读取量</span><strong>${tiledBytesGB.toFixed(2)} GB</strong></div>
        <div class="widget-kpi"><span>相比无分块流量缩减</span><strong style="color:var(--mastered)">${B}× 减少</strong></div>
        <div class="widget-kpi"><span>单 Block Shared Mem (单缓冲)</span><strong>${smemKB.toFixed(1)} KB</strong></div>
        <div class="widget-kpi"><span>Tile 算术强度</span><strong>${(B / 2).toFixed(1)} FLOPs/B</strong></div>
      </div>
      <div class="widget-note" style="margin-top:8px">${esc(warn)}</div>
    `;
  }

  container.querySelectorAll('[data-gpu]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.gpu = btn.dataset.gpu;
      container.querySelectorAll('[data-gpu]').forEach((b) => b.classList.toggle('is-active', b.dataset.gpu === st.gpu));
      render();
    });
  });

  container.querySelectorAll('[data-tile]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.tile = Number(btn.dataset.tile);
      container.querySelectorAll('[data-tile]').forEach((b) => b.classList.toggle('is-active', Number(b.dataset.tile) === st.tile));
      render();
    });
  });

  render();
}

/* ============================================================================
 * 3. PagedAttention KV Cache & Prefix Sharing Simulator
 * ========================================================================== */
function mountKvPagedWidget(container, meta) {
  const BLOCK_SIZE = 4;
  const TOTAL_BLOCKS = 16;
  const MAX_CONTIG_LEN = 16; // 4 blocks reserved per request in legacy contiguous allocator
  const COLORS = ['#4338ca', '#059669', '#d97706', '#db2777', '#0891b2'];

  let state = null;

  function reset() {
    // Physical blocks: { id, refCount, tokensUsed, ownerLabel, sharedPrefix, color }
    const blocks = Array.from({ length: TOTAL_BLOCKS }, (_, i) => ({
      id: i,
      refCount: 0,
      tokensUsed: 0,
      sharedPrefix: false,
      label: '',
      color: '',
    }));
    state = {
      nextReqId: 1,
      blocks,
      prefixBlockIds: [],
      requests: [],
      log: '初始化完成：16 个物理 KV 块（每块 4 tokens，总容量 64 tokens）。点击上方按钮体验动态分页与 Prefix 复用。',
    };
    addRequest(true);
    addRequest(true);
  }

  function allocBlock({ tokensUsed, sharedPrefix = false, label = '', color = '' }) {
    const free = state.blocks.find((b) => b.refCount === 0);
    if (!free) return null;
    free.refCount = 1;
    free.tokensUsed = tokensUsed;
    free.sharedPrefix = sharedPrefix;
    free.label = label;
    free.color = color;
    return free.id;
  }

  function addRequest(useSharedPrefix = true) {
    const id = state.nextReqId;
    const color = COLORS[(id - 1) % COLORS.length];
    const table = [];
    if (useSharedPrefix) {
      if (state.prefixBlockIds.length === 0) {
        const b0 = allocBlock({ tokensUsed: 4, sharedPrefix: true, label: 'SysPrefix-0', color: '#6366f1' });
        const b1 = allocBlock({ tokensUsed: 4, sharedPrefix: true, label: 'SysPrefix-1', color: '#6366f1' });
        if (b0 === null || b1 === null) {
          state.log = '⚠ 物理显存块不足，无法分配 System Prefix！请先完成并释放部分请求。';
          return;
        }
        state.prefixBlockIds = [b0, b1];
        table.push(b0, b1);
      } else {
        for (const bid of state.prefixBlockIds) {
          state.blocks[bid].refCount += 1;
          table.push(bid);
        }
      }
    }
    const tail = allocBlock({ tokensUsed: 2, sharedPrefix: false, label: `R${id}`, color });
    if (tail === null) {
      // rollback prefix ref
      if (useSharedPrefix) {
        for (const bid of state.prefixBlockIds) state.blocks[bid].refCount -= 1;
      }
      state.log = '⚠ 物理显存块已耗尽（KV OOM / 触发 Preemption），请释放已完成请求。';
      return;
    }
    table.push(tail);
    state.nextReqId += 1;
    state.requests.push({
      id,
      color,
      tokens: (useSharedPrefix ? 8 : 0) + 2,
      blockTable: table,
    });
    state.log = useSharedPrefix
      ? `Req #${id} 进入：直接零拷贝复用 ${state.prefixBlockIds.length} 个 System Prefix 物理块（refCount+1），仅新分配 1 块 P${tail}。`
      : `Req #${id} 进入：独立分配物理块 P${tail}。`;
  }

  function stepDecode() {
    if (!state.requests.length) {
      state.log = '当前无活跃请求，请先新建请求。';
      return;
    }
    let cowCount = 0;
    let allocCount = 0;
    let oom = false;
    for (const req of state.requests) {
      const lastId = req.blockTable[req.blockTable.length - 1];
      const lastBlock = state.blocks[lastId];
      // Copy-on-Write if writing into a shared block
      if (lastBlock.refCount > 1 && lastBlock.tokensUsed < BLOCK_SIZE) {
        const cloned = allocBlock({
          tokensUsed: lastBlock.tokensUsed + 1,
          sharedPrefix: false,
          label: `R${req.id} (CoW)`,
          color: req.color,
        });
        if (cloned === null) {
          oom = true;
          break;
        }
        lastBlock.refCount -= 1;
        req.blockTable[req.blockTable.length - 1] = cloned;
        req.tokens += 1;
        cowCount += 1;
        continue;
      }
      if (lastBlock.tokensUsed < BLOCK_SIZE && lastBlock.refCount === 1) {
        lastBlock.tokensUsed += 1;
        req.tokens += 1;
      } else {
        const nb = allocBlock({ tokensUsed: 1, sharedPrefix: false, label: `R${req.id}`, color: req.color });
        if (nb === null) {
          oom = true;
          break;
        }
        req.blockTable.push(nb);
        req.tokens += 1;
        allocCount += 1;
      }
    }
    state.log = oom
      ? '⚠ Decode 步进触发物理块耗尽！引擎此时需执行 Swap-out 或 Recomputation 抢占。'
      : `Decode +1 token：按需新申请 ${allocCount} 块${cowCount ? `，触发 ${cowCount} 次 Copy-on-Write 写时复制` : ''}，零外部碎片。`;
  }

  function forkRequest() {
    const src = state.requests[0];
    if (!src) {
      state.log = '无可 Fork 请求，请先新建请求。';
      return;
    }
    const id = state.nextReqId;
    const color = COLORS[(id - 1) % COLORS.length];
    const clonedTable = [...src.blockTable];
    for (const bid of clonedTable) state.blocks[bid].refCount += 1;
    state.nextReqId += 1;
    state.requests.push({ id, color, tokens: src.tokens, blockTable: clonedTable });
    state.log = `⑂ Fork Req #${src.id} → Req #${id}（Parallel Sampling / Tree Search）：零显存拷贝，全部 ${clonedTable.length} 块 refCount+1，下次写入末尾块自动触发 CoW！`;
  }

  function finishOldest() {
    if (!state.requests.length) {
      state.log = '当前无活跃请求可释放。';
      return;
    }
    const done = state.requests.shift();
    let freed = 0;
    for (const bid of done.blockTable) {
      state.blocks[bid].refCount = Math.max(0, state.blocks[bid].refCount - 1);
      if (state.blocks[bid].refCount === 0) {
        state.blocks[bid].tokensUsed = 0;
        state.blocks[bid].sharedPrefix = false;
        state.blocks[bid].label = '';
        state.blocks[bid].color = '';
        freed += 1;
      }
    }
    state.prefixBlockIds = state.prefixBlockIds.filter((bid) => state.blocks[bid].refCount > 0);
    state.log = `✓ Req #${done.id} 完成退出：释放 ${freed} 个独占物理块（共享块因仍有其他引用而安全保留）。`;
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · PAGEDATTENTION & PREFIX CACHE</span>
          <h3 class="widget-title">${esc(meta.title)}</h3>
          <p class="widget-sub">${esc(meta.subtitle)}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip" data-kv-act="add">+ 新建共享前缀请求</button>
          <button type="button" class="widget-chip" data-kv-act="decode">▶ Decode +1 Token</button>
          <button type="button" class="widget-chip" data-kv-act="fork">⑂ Fork (CoW)</button>
          <button type="button" class="widget-chip" data-kv-act="finish">✓ 释放最早请求</button>
          <button type="button" class="widget-chip" data-kv-act="reset">↺ 重置</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div>
          <div class="widget-subhead">逻辑块表（Logical BlockTable → 物理块 ID）</div>
          <div class="kv-req-list" data-kv-reqs></div>
          <div class="widget-kpi-grid" style="margin-top:12px" data-kv-kpis></div>
        </div>
        <div>
          <div class="widget-subhead">物理显存块池（16 Blocks × 4 Tokens/Block）</div>
          <div class="kv-phys-grid" data-kv-phys></div>
        </div>
      </div>
      <div class="widget-log" data-kv-log></div>
    </div>
  `;

  function render() {
    const usedBlocks = state.blocks.filter((b) => b.refCount > 0);
    const logicalBlocks = state.requests.reduce((s, r) => s + r.blockTable.length, 0);
    const savedBySharing = Math.max(0, logicalBlocks - usedBlocks.length);
    const internalWasteTokens = usedBlocks.reduce((s, b) => s + (BLOCK_SIZE - b.tokensUsed), 0);
    const totalAllocatedTokens = usedBlocks.length * BLOCK_SIZE;
    const pagedFragPct = totalAllocatedTokens ? ((internalWasteTokens / totalAllocatedTokens) * 100).toFixed(1) : '0.0';
    const contigReservedTokens = state.requests.length * MAX_CONTIG_LEN;
    const actualTokensSum = state.requests.reduce((s, r) => s + r.tokens, 0);
    const contigFragPct = contigReservedTokens
      ? (Math.max(0, (contigReservedTokens - actualTokensSum) / contigReservedTokens) * 100).toFixed(1)
      : '0.0';

    container.querySelector('[data-kv-reqs]').innerHTML = state.requests.length
      ? state.requests
          .map(
            (r) => `
            <div class="kv-req-row" style="border-left:3px solid ${r.color}">
              <div class="kv-req-row__head">
                <strong>Req #${r.id}</strong>
                <span>${r.tokens} tokens · ${r.blockTable.length} 逻辑块</span>
              </div>
              <div class="kv-bt-pills">
                ${r.blockTable
                  .map((bid, li) => {
                    const blk = state.blocks[bid];
                    return `<span class="kv-bt-pill ${blk.refCount > 1 ? 'is-shared' : ''}">L${li}→P${bid}${blk.refCount > 1 ? ` (ref=${blk.refCount})` : ''}</span>`;
                  })
                  .join('')}
              </div>
            </div>`
          )
          .join('')
      : '<div class="widget-note">暂无活跃请求，点击「+ 新建共享前缀请求」开始演示。</div>';

    container.querySelector('[data-kv-phys]').innerHTML = state.blocks
      .map((b) => {
        const fillPct = (b.tokensUsed / BLOCK_SIZE) * 100;
        const isUsed = b.refCount > 0;
        return `
          <div class="kv-phys-cell ${isUsed ? 'is-used' : ''} ${b.refCount > 1 ? 'is-shared' : ''}" style="${isUsed ? `--blk-c:${b.color}` : ''}">
            <div class="kv-phys-cell__top">
              <span>P${b.id}</span>
              ${b.refCount > 1 ? `<span class="kv-ref-badge">ref=${b.refCount}</span>` : ''}
            </div>
            <div class="kv-phys-cell__label">${isUsed ? esc(b.label) : 'FREE'}</div>
            <div class="kv-phys-bar"><span style="width:${fillPct}%"></span></div>
            <div class="kv-phys-cell__slots">${b.tokensUsed}/${BLOCK_SIZE} tok</div>
          </div>`;
      })
      .join('');

    container.querySelector('[data-kv-kpis]').innerHTML = `
      <div class="widget-kpi"><span>已用物理块</span><strong>${usedBlocks.length} / ${TOTAL_BLOCKS}</strong></div>
      <div class="widget-kpi"><span>共享节省物理块</span><strong style="color:var(--mastered)">${savedBySharing} 块</strong></div>
      <div class="widget-kpi"><span>Paged 内部碎片</span><strong style="color:var(--accent)">${pagedFragPct}%</strong></div>
      <div class="widget-kpi"><span>传统连续预留浪费</span><strong style="color:var(--danger)">${contigFragPct}%</strong></div>
    `;
    container.querySelector('[data-kv-log]').textContent = state.log;
  }

  container.querySelectorAll('[data-kv-act]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const act = btn.dataset.kvAct;
      if (act === 'add') addRequest(true);
      else if (act === 'decode') stepDecode();
      else if (act === 'fork') forkRequest();
      else if (act === 'finish') finishOldest();
      else if (act === 'reset') reset();
      render();
    });
  });

  reset();
  render();
}

/* ============================================================================
 * 4. Continuous Batching & Chunked Prefill Scheduler Simulator
 * ========================================================================== */
function mountContinuousBatchingWidget(container, meta) {
  const BASE_REQS = [
    { id: 'R1', arrive: 0, prefill: 6, decode: 3, color: '#4338ca' },
    { id: 'R2', arrive: 0, prefill: 2, decode: 7, color: '#059669' },
    { id: 'R3', arrive: 1, prefill: 8, decode: 2, color: '#d97706' },
    { id: 'R4', arrive: 3, prefill: 2, decode: 4, color: '#db2777' },
  ];

  const st = {
    maxBatch: 2,
    chunked: true,
    chunkBudget: 4,
    stepCursor: 99,
  };

  function simulateStatic() {
    // Process in rigid batches of maxBatch; every slot waits until longest finishes
    const reqs = BASE_REQS.map((r) => ({ ...r }));
    const timeline = []; // array of steps: array of { reqId, kind: 'P'|'D'|'PAD', cost }
    let idx = 0;
    while (idx < reqs.length) {
      const batch = reqs.slice(idx, idx + st.maxBatch);
      idx += st.maxBatch;
      const maxSteps = Math.max(...batch.map((r) => 1 + r.decode));
      for (let s = 0; s < maxSteps; s += 1) {
        const slots = batch.map((r) => {
          if (s === 0) return { reqId: r.id, kind: 'P', color: r.color, tokens: r.prefill };
          if (s <= r.decode) return { reqId: r.id, kind: 'D', color: r.color, tokens: 1 };
          return { reqId: r.id, kind: 'PAD', color: 'transparent', tokens: 0 };
        });
        timeline.push({ slots, stepCost: Math.max(...slots.map((x) => (x.kind === 'P' ? x.tokens : 1))) });
      }
    }
    return timeline;
  }

  function simulateContinuous() {
    const pending = BASE_REQS.map((r) => ({
      ...r,
      remPrefill: r.prefill,
      remDecode: r.decode,
      done: false,
    }));
    const active = [];
    const timeline = [];
    let tick = 0;

    while (pending.some((r) => !r.done) && tick < 40) {
      // Admit arrived requests into free slots immediately
      for (const r of pending) {
        if (!r.done && r.arrive <= tick && !active.includes(r) && active.length < st.maxBatch) {
          active.push(r);
        }
      }
      if (!active.length) {
        tick += 1;
        continue;
      }

      let budgetLeft = st.chunked ? st.chunkBudget : 999;
      const slots = [];
      let stepTokens = 0;
      for (const r of active) {
        if (r.remPrefill > 0) {
          const take = st.chunked ? Math.max(1, Math.min(r.remPrefill, budgetLeft)) : r.remPrefill;
          r.remPrefill -= take;
          budgetLeft = Math.max(0, budgetLeft - take);
          stepTokens += take;
          slots.push({ reqId: r.id, kind: 'P', color: r.color, tokens: take });
        } else if (r.remDecode > 0) {
          r.remDecode -= 1;
          stepTokens += 1;
          slots.push({ reqId: r.id, kind: 'D', color: r.color, tokens: 1 });
        }
      }

      // Free finished slots IMMEDIATELY at end of iteration!
      for (let i = active.length - 1; i >= 0; i -= 1) {
        if (active[i].remPrefill === 0 && active[i].remDecode === 0) {
          active[i].done = true;
          active.splice(i, 1);
        }
      }

      timeline.push({ slots, stepCost: stepTokens });
      tick += 1;
    }
    return timeline;
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · CONTINUOUS BATCHING</span>
          <h3 class="widget-title">${esc(meta.title)}</h3>
          <p class="widget-sub">${esc(meta.subtitle)}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip is-active" data-cb-batch="2">并发槽位 = 2</button>
          <button type="button" class="widget-chip" data-cb-batch="3">并发槽位 = 3</button>
          <button type="button" class="widget-chip is-active" data-cb-chunk>Chunked Prefill: 开</button>
          <button type="button" class="widget-chip" data-cb-step="reset">↺ 从 Step 1 步进</button>
          <button type="button" class="widget-chip" data-cb-step="next">▶ +1 迭代</button>
          <button type="button" class="widget-chip" data-cb-step="all">⏭ 全部展开</button>
        </div>
      </div>

      <div class="cb-req-pills">
        ${BASE_REQS.map(
          (r) =>
            `<span class="cb-req-pill" style="border-color:${r.color}"><i style="background:${r.color}"></i>${r.id} · 到达 t=${r.arrive} · Prefill ${r.prefill} tok · Decode ${r.decode} tok</span>`
        ).join('')}
      </div>

      <div class="widget-grid widget-grid--2" style="margin-top:12px">
        <div class="cb-lane">
          <div class="widget-subhead">① 传统 Static Batching（短请求干等长请求形成气泡）</div>
          <div class="cb-grid" data-cb-static></div>
        </div>
        <div class="cb-lane">
          <div class="widget-subhead">② Continuous Batching <span data-cb-mode-tag></span></div>
          <div class="cb-grid" data-cb-cont></div>
        </div>
      </div>
      <div class="widget-kpi-grid" style="margin-top:12px" data-cb-kpis></div>
    </div>
  `;

  function renderTimeline(el, timeline, limit) {
    const shown = timeline.slice(0, limit);
    const rows = Array.from({ length: st.maxBatch }, (_, slotIdx) => {
      const cells = shown
        .map((step, t) => {
          const item = step.slots[slotIdx];
          if (!item) return `<div class="cb-cell cb-cell--empty" title="Step ${t + 1}: 空闲">·</div>`;
          if (item.kind === 'PAD') {
            return `<div class="cb-cell cb-cell--pad" title="Step ${t + 1}: ${item.reqId} 已完成，被迫空转等待同批长请求">气泡</div>`;
          }
          return `<div class="cb-cell" style="background:${item.color}" title="Step ${t + 1}: ${item.reqId} ${item.kind === 'P' ? `Prefill(${item.tokens})` : 'Decode(1)'}">${item.reqId}:${item.kind}${item.kind === 'P' ? item.tokens : ''}</div>`;
        })
        .join('');
      return `<div class="cb-row"><span class="cb-row__label">Slot ${slotIdx + 1}</span><div class="cb-cells">${cells}</div></div>`;
    });
    el.innerHTML = rows.join('');
  }

  function render() {
    const statTL = simulateStatic();
    const contTL = simulateContinuous();
    const maxLen = Math.max(statTL.length, contTL.length);
    const cursor = Math.min(st.stepCursor, maxLen);

    container.querySelector('[data-cb-mode-tag]').textContent = st.chunked ? '+ Chunked Prefill (预算≤4 tok/步)' : '（未分块 Prefill）';
    renderTimeline(container.querySelector('[data-cb-static]'), statTL, cursor);
    renderTimeline(container.querySelector('[data-cb-cont]'), contTL, cursor);

    const calcUtil = (tl) => {
      let busy = 0;
      const total = tl.length * st.maxBatch;
      for (const s of tl) {
        for (const sl of s.slots) if (sl.kind !== 'PAD') busy += 1;
      }
      return total ? Math.round((busy / total) * 100) : 0;
    };

    const statUtil = calcUtil(statTL);
    const contUtil = calcUtil(contTL);
    const maxSpike = Math.max(...contTL.map((s) => s.stepCost));
    const speedup = (statTL.length / Math.max(1, contTL.length)).toFixed(2);

    container.querySelector('[data-cb-kpis]').innerHTML = `
      <div class="widget-kpi"><span>Static 总迭代 / 利用率</span><strong>${statTL.length} 步 · ${statUtil}%</strong></div>
      <div class="widget-kpi"><span>Continuous 总迭代 / 利用率</span><strong style="color:var(--mastered)">${contTL.length} 步 · ${contUtil}%</strong></div>
      <div class="widget-kpi"><span>吞吐提升（迭代缩减）</span><strong style="color:var(--accent)">${speedup}×</strong></div>
      <div class="widget-kpi"><span>单步最大 Token 毛刺</span><strong style="color:${maxSpike > 5 ? 'var(--learning)' : 'var(--mastered)'}">${maxSpike} tok/步</strong></div>
    `;
  }

  container.querySelectorAll('[data-cb-batch]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.maxBatch = Number(btn.dataset.cbBatch);
      container.querySelectorAll('[data-cb-batch]').forEach((b) => b.classList.toggle('is-active', Number(b.dataset.cbBatch) === st.maxBatch));
      render();
    });
  });

  const chunkBtn = container.querySelector('[data-cb-chunk]');
  chunkBtn.addEventListener('click', () => {
    st.chunked = !st.chunked;
    chunkBtn.classList.toggle('is-active', st.chunked);
    chunkBtn.textContent = `Chunked Prefill: ${st.chunked ? '开' : '关'}`;
    render();
  });

  container.querySelectorAll('[data-cb-step]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const a = btn.dataset.cbStep;
      if (a === 'reset') st.stepCursor = 1;
      else if (a === 'next') st.stepCursor += 1;
      else st.stepCursor = 99;
      render();
    });
  });

  render();
}

/* ============================================================================
 * 5. Agent Runtime FSM & Durable Checkpoint Recovery Stepper
 * ========================================================================== */
function mountAgentRuntimeWidget(container, meta) {
  const STEPS = [
    { name: 'read_error_log', tokens: 650, summary: '读取 OOM 崩溃日志（外置大输出句柄）' },
    { name: 'apply_code_patch', tokens: 920, summary: '修改 Batch 调度器内存释放逻辑（副作用工具）' },
    { name: 'run_unit_tests', tokens: 540, summary: '在隔离沙箱执行 pytest 回归校验' },
  ];

  const STATES = ['INIT', 'PLAN', 'TOOL_CALL', 'OBSERVE', 'CHECKPOINT', 'RETRY', 'CRASHED', 'DONE'];
  let st = null;

  function reset() {
    st = {
      fsm: 'INIT',
      stepIdx: 0,
      retries: 0,
      injectFault: false,
      contextTokens: 1200,
      budgetTokens: 4096,
      toolExecCounts: { read_error_log: 0, apply_code_patch: 0, run_unit_tests: 0 },
      checkpoint: { runId: 'run_84f2', completedSteps: [], lastState: 'INIT', contextTokens: 1200 },
      logs: ['[INIT] 任务启动：修复推理引擎内存泄漏并验证测试通过。'],
    };
  }

  function stepOnce() {
    if (st.fsm === 'DONE') {
      st.logs.unshift('[DONE] 任务已完成，点击重置可重新演练。');
      return;
    }
    if (st.fsm === 'CRASHED') {
      st.logs.unshift('[CRASHED] 进程已死！请点击「♻ 从 Checkpoint 恢复」验证零重复工具调用。');
      return;
    }
    const curTask = STEPS[st.stepIdx];

    if (st.fsm === 'INIT' || st.fsm === 'CHECKPOINT') {
      if (st.stepIdx >= STEPS.length) {
        st.fsm = 'DONE';
        st.logs.unshift('[DONE] 所有计划步骤均已落盘校验，输出最终答案！');
        return;
      }
      st.fsm = 'PLAN';
      st.logs.unshift(`[PLAN] 规划第 ${st.stepIdx + 1}/${STEPS.length} 步：准备调用 ${curTask.name}`);
    } else if (st.fsm === 'PLAN' || st.fsm === 'RETRY') {
      st.fsm = 'TOOL_CALL';
      if (st.injectFault) {
        st.injectFault = false;
        st.retries += 1;
        if (st.retries >= 3) {
          st.fsm = 'CRASHED';
          st.logs.unshift(`[CIRCUIT_OPEN] ${curTask.name} 连续失败 3 次触发熔断挂起，等待人工介入或恢复。`);
        } else {
          st.fsm = 'RETRY';
          st.logs.unshift(`[RETRY] 注入故障命中：${curTask.name} 返回 503/超时，执行第 ${st.retries} 次指数退避重试 (2^${st.retries}s)。`);
        }
        return;
      }
      st.retries = 0;
      st.toolExecCounts[curTask.name] += 1;
      st.logs.unshift(`[TOOL_CALL] 执行工具 ${curTask.name}（累计真实调用次数：${st.toolExecCounts[curTask.name]}）`);
    } else if (st.fsm === 'TOOL_CALL') {
      st.fsm = 'OBSERVE';
      st.contextTokens = Math.min(st.budgetTokens, st.contextTokens + curTask.tokens);
      st.logs.unshift(`[OBSERVE] ${curTask.summary}（Context 增长至 ${st.contextTokens}/${st.budgetTokens} tok）`);
    } else if (st.fsm === 'OBSERVE') {
      st.fsm = 'CHECKPOINT';
      st.checkpoint = {
        runId: 'run_84f2',
        completedSteps: [...st.checkpoint.completedSteps, curTask.name],
        lastState: 'CHECKPOINT',
        contextTokens: st.contextTokens,
      };
      st.stepIdx += 1;
      st.logs.unshift(`[CHECKPOINT] WAL 落盘成功：已固化步骤 [${st.checkpoint.completedSteps.join(', ')}]`);
    }
  }

  function crashProcess() {
    if (st.fsm === 'DONE') return;
    st.fsm = 'CRASHED';
    st.retries = 0;
    st.logs.unshift('💥 [SIGKILL] 模拟进程被宿主机强杀！内存状态全部丢失，仅磁盘 SQLite WAL Checkpoint 存活。');
  }

  function recoverFromCheckpoint() {
    if (st.fsm !== 'CRASHED') {
      st.logs.unshift('[INFO] 当前进程未崩溃，可先点击「💥 模拟强杀崩溃」再体验断点续跑。');
      return;
    }
    st.stepIdx = st.checkpoint.completedSteps.length;
    st.contextTokens = st.checkpoint.contextTokens;
    st.fsm = st.stepIdx >= STEPS.length ? 'DONE' : 'CHECKPOINT';
    st.logs.unshift(
      `♻ [RECOVER] 读取 WAL Checkpoint 恢复到步骤 #${st.stepIdx + 1}：已跳过 [${st.checkpoint.completedSteps.join(', ') || '无'}]，零重复执行副作用工具！`
    );
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · AGENT FSM & DURABLE RECOVERY</span>
          <h3 class="widget-title">${esc(meta.title)}</h3>
          <p class="widget-sub">${esc(meta.subtitle)}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip is-active" data-ag-act="step">▶ 单步推进</button>
          <button type="button" class="widget-chip" data-ag-act="fault">⚡ 注入下次工具故障</button>
          <button type="button" class="widget-chip" data-ag-act="crash">💥 模拟强杀崩溃</button>
          <button type="button" class="widget-chip" data-ag-act="recover">♻ Checkpoint 恢复</button>
          <button type="button" class="widget-chip" data-ag-act="reset">↺ 重置</button>
        </div>
      </div>

      <div class="ag-fsm-strip" data-ag-fsm></div>

      <div class="widget-grid widget-grid--2" style="margin-top:12px">
        <div>
          <div class="widget-subhead">执行事件时间线（幂等调用次数监控）</div>
          <div class="ag-counts" data-ag-counts></div>
          <div class="ag-log-box" data-ag-logs></div>
        </div>
        <div>
          <div class="widget-subhead">Context Token 预算 & 持久化 Checkpoint 快照</div>
          <div class="ag-budget" data-ag-budget></div>
          <pre class="ag-json" data-ag-cp></pre>
        </div>
      </div>
    </div>
  `;

  function render() {
    container.querySelector('[data-ag-fsm]').innerHTML = STATES.map(
      (s) =>
        `<span class="ag-state-node ${st.fsm === s ? 'is-active' : ''} ${s === 'CRASHED' || s === 'RETRY' ? 'is-warn' : ''}">${s}</span>`
    ).join('<span class="ag-arrow">→</span>');

    container.querySelector('[data-ag-counts]').innerHTML = Object.entries(st.toolExecCounts)
      .map(
        ([k, v]) =>
          `<span class="widget-chip widget-chip--sm">${esc(k)}: <strong>${v}×</strong></span>`
      )
      .join('');

    container.querySelector('[data-ag-logs]').innerHTML = st.logs
      .slice(0, 7)
      .map((l, i) => `<div class="ag-log-line ${i === 0 ? 'is-latest' : ''}">${esc(l)}</div>`)
      .join('');

    const pct = Math.round((st.contextTokens / st.budgetTokens) * 100);
    container.querySelector('[data-ag-budget]').innerHTML = `
      <div class="prog-row"><span>Context 预算使用</span><strong>${st.contextTokens} / ${st.budgetTokens} tok (${pct}%)</strong></div>
      <div class="prog-bar"><div class="prog-bar__fill" style="width:${pct}%"></div></div>
    `;

    container.querySelector('[data-ag-cp]').textContent = JSON.stringify(st.checkpoint, null, 2);

    const faultBtn = container.querySelector('[data-ag-act="fault"]');
    faultBtn.classList.toggle('is-active', st.injectFault);
    faultBtn.textContent = st.injectFault ? '⚡ 已武装故障（下次调用触发）' : '⚡ 注入下次工具故障';
  }

  container.querySelectorAll('[data-ag-act]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const a = btn.dataset.agAct;
      if (a === 'step') stepOnce();
      else if (a === 'fault') st.injectFault = !st.injectFault;
      else if (a === 'crash') crashProcess();
      else if (a === 'recover') recoverFromCheckpoint();
      else if (a === 'reset') reset();
      render();
    });
  });

  reset();
  render();
}
