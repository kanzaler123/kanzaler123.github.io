/* Zero-dependency Interactive Teaching Simulators (Extra Pack: Widgets 6-20)
 * Exports mountExtraWidget(container, widgetMeta, nodeId) & EXTRA_WIDGET_IDS */

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function fmt(v, digits = 3) {
  if (!Number.isFinite(v)) return String(v);
  if (Math.abs(v) === 0) return '0';
  if (Math.abs(v) >= 1e6 || (Math.abs(v) < 1e-4 && Math.abs(v) > 0)) {
    return v.toExponential(digits);
  }
  return Number(v.toFixed(digits)).toString();
}

function ensureExtraStyles() {
  if (typeof document === 'undefined') return;
  if (document.querySelector('link[href*="widgets-extra.css"]')) return;
  try {
    if (getComputedStyle(document.documentElement).getPropertyValue('--wex-loaded').trim()) return;
  } catch {
    // ignore in non-browser/JSDOM environments
  }
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = './widgets-extra.css';
  document.head.appendChild(link);
}

const EXTRA_WIDGET_REGISTRY = {
  'float-bit-explorer': mountFloatBitExplorer,
  'autograd-dag-sim': mountAutogradDagSim,
  'attention-heatmap-sim': mountAttentionHeatmapSim,
  'event-loop-lag-sim': mountEventLoopLagSim,
  'cpu-cache-line-sim': mountCpuCacheLineSim,
  'virtual-mem-mmu-sim': mountVirtualMemMmuSim,
  'torch-compile-graph-sim': mountTorchCompileGraphSim,
  'online-softmax-tiler': mountOnlineSoftmaxTiler,
  'zero-4d-parallel-sim': mountZero4dParallelSim,
  'dualpipe-moe-sim': mountDualpipeMoeSim,
  'quant-spec-curve-sim': mountQuantSpecCurveSim,
  'pd-disagg-router-sim': mountPdDisaggRouterSim,
  'mcp-a2a-inspector': mountMcpA2aInspector,
  'context-budget-sim': mountContextBudgetSim,
  'grpo-loss-mask-sim': mountGrpoLossMaskSim,
};

export const EXTRA_WIDGET_IDS = Object.keys(EXTRA_WIDGET_REGISTRY);

export function mountExtraWidget(container, widgetMeta, nodeId) {
  if (!container || !widgetMeta) return false;
  const fn = EXTRA_WIDGET_REGISTRY[widgetMeta.id];
  if (!fn) return false;
  ensureExtraStyles();
  fn(container, widgetMeta, nodeId);
  return true;
}

/* ============================================================================
 * 1. Float Bit Explorer (FP32 / BF16 / FP16 / FP8 E4M3 / MXFP4)
 * ========================================================================== */
function mountFloatBitExplorer(container, meta) {
  const f32Buf = new ArrayBuffer(4);
  const f32View = new Float32Array(f32Buf);
  const u32View = new Uint32Array(f32Buf);

  function decodeIeee(bits, expBits, mantBits, bias, hasInf = true) {
    const total = 1 + expBits + mantBits;
    const sign = (bits >>> (total - 1)) & 1;
    const expMask = (1 << expBits) - 1;
    const mantMask = (1 << mantBits) - 1;
    const exp = (bits >>> mantBits) & expMask;
    const mant = bits & mantMask;
    const s = sign ? -1 : 1;

    if (!hasInf) {
      // OCP FP8 E4M3FN: exp=all-1 & mant=all-1 is NaN; no Inf
      if (exp === expMask && mant === mantMask) return { val: NaN, kind: 'NaN', sign, exp, mant };
      if (exp === 0) {
        const val = s * (mant / Math.pow(2, mantBits)) * Math.pow(2, 1 - bias);
        return { val, kind: mant === 0 ? 'Zero' : 'Subnormal', sign, exp, mant };
      }
      const val = s * (1 + mant / Math.pow(2, mantBits)) * Math.pow(2, exp - bias);
      return { val, kind: 'Normal', sign, exp, mant };
    }

    if (exp === expMask) {
      if (mant === 0) return { val: s * Infinity, kind: 'Infinity', sign, exp, mant };
      return { val: NaN, kind: 'NaN', sign, exp, mant };
    }
    if (exp === 0) {
      const val = s * (mant / Math.pow(2, mantBits)) * Math.pow(2, 1 - bias);
      return { val, kind: mant === 0 ? 'Zero' : 'Subnormal', sign, exp, mant };
    }
    const val = s * (1 + mant / Math.pow(2, mantBits)) * Math.pow(2, exp - bias);
    return { val, kind: 'Normal', sign, exp, mant };
  }

  // Exact lookup encoders for FP8 E4M3FN and E2M1 (4-bit)
  const FP8_LUT = [];
  for (let b = 0; b < 256; b += 1) {
    const d = decodeIeee(b, 4, 3, 7, false);
    if (!Number.isNaN(d.val)) FP8_LUT.push({ bits: b, val: d.val });
  }
  const E2M1_LUT = [];
  for (let b = 0; b < 16; b += 1) {
    // E2M1 has no Inf/NaN: exp=3,mant=1 is 6.0!
    const sign = (b >>> 3) & 1;
    const exp = (b >>> 1) & 3;
    const mant = b & 1;
    const s = sign ? -1 : 1;
    const val = exp === 0 ? s * (mant * 0.5) : s * (1 + mant * 0.5) * Math.pow(2, exp - 1);
    E2M1_LUT.push({ bits: b, val });
  }

  function encodeFP32(x) {
    f32View[0] = x;
    return u32View[0] >>> 0;
  }

  function encodeBF16(x) {
    if (Number.isNaN(x)) return 0x7fc0;
    f32View[0] = x;
    const u = u32View[0] >>> 0;
    const exp = (u >>> 23) & 0xff;
    if (exp === 0xff) return (u >>> 16) & 0xffff;
    const lsb = (u >>> 16) & 1;
    const rounded = (u + 0x7fff + lsb) >>> 16;
    return rounded & 0xffff;
  }

  function encodeFP16(x) {
    if (Number.isNaN(x)) return 0x7e00;
    const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
    const ax = Math.abs(x);
    if (!Number.isFinite(ax) || ax >= 65520) return (sign << 15) | (31 << 10);
    if (ax === 0) return sign << 15;
    if (ax < Math.pow(2, -14)) {
      const m = Math.round(ax / Math.pow(2, -24));
      if (m >= 1024) return (sign << 15) | (1 << 10);
      return (sign << 15) | m;
    }
    const eUnbiased = Math.floor(Math.log2(ax));
    const scale = Math.pow(2, eUnbiased);
    const mantExact = (ax / scale - 1) * 1024;
    let m = Math.floor(mantExact);
    const frac = mantExact - m;
    if (frac > 0.5 || (frac === 0.5 && (m & 1))) m += 1;
    let exp = eUnbiased + 15;
    if (m >= 1024) {
      m = 0;
      exp += 1;
    }
    if (exp >= 31) return (sign << 15) | (31 << 10);
    return (sign << 15) | (exp << 10) | m;
  }

  function encodeFP8E4M3(x) {
    if (Number.isNaN(x)) return 0x7f;
    const clamped = clamp(x, -448, 448);
    let best = FP8_LUT[0];
    let bestDiff = Infinity;
    for (const item of FP8_LUT) {
      const diff = Math.abs(item.val - clamped);
      if (diff < bestDiff || (diff === bestDiff && (item.bits & 1) === 0)) {
        bestDiff = diff;
        best = item;
      }
    }
    if (clamped === 0 && (x < 0 || Object.is(x, -0))) return 0x80;
    return best.bits;
  }

  function encodeMXFP4(x, scaleExp) {
    const scale = Math.pow(2, scaleExp);
    const scaled = x / scale;
    const clamped = clamp(scaled, -6, 6);
    let best = E2M1_LUT[0];
    let bestDiff = Infinity;
    for (const item of E2M1_LUT) {
      const diff = Math.abs(item.val - clamped);
      if (diff < bestDiff || (diff === bestDiff && (item.bits & 1) === 0)) {
        bestDiff = diff;
        best = item;
      }
    }
    if (clamped === 0 && (x < 0 || Object.is(x, -0))) return 0x8;
    return best.bits;
  }

  const FORMATS = {
    fp32: {
      name: 'FP32 (IEEE 754)',
      short: 'FP32',
      bits: 32,
      expBits: 8,
      mantBits: 23,
      bias: 127,
      maxVal: 3.4028235e38,
      minNormal: 1.1754944e-38,
      encode: (x) => encodeFP32(x),
      decode: (b) => {
        u32View[0] = b >>> 0;
        const d = decodeIeee(b >>> 0, 8, 23, 127, true);
        return { ...d, val: f32View[0] };
      },
    },
    bf16: {
      name: 'BF16 (Brain Float)',
      short: 'BF16',
      bits: 16,
      expBits: 8,
      mantBits: 7,
      bias: 127,
      maxVal: 3.3895314e38,
      minNormal: 1.1754944e-38,
      encode: (x) => encodeBF16(x),
      decode: (b) => decodeIeee(b & 0xffff, 8, 7, 127, true),
    },
    fp16: {
      name: 'FP16 (IEEE Half)',
      short: 'FP16',
      bits: 16,
      expBits: 5,
      mantBits: 10,
      bias: 15,
      maxVal: 65504,
      minNormal: 6.103515625e-5,
      encode: (x) => encodeFP16(x),
      decode: (b) => decodeIeee(b & 0xffff, 5, 10, 15, true),
    },
    fp8: {
      name: 'FP8 (OCP E4M3FN)',
      short: 'FP8-E4M3',
      bits: 8,
      expBits: 4,
      mantBits: 3,
      bias: 7,
      maxVal: 448,
      minNormal: 0.015625,
      encode: (x) => encodeFP8E4M3(x),
      decode: (b) => decodeIeee(b & 0xff, 4, 3, 7, false),
    },
    mxfp4: {
      name: 'MXFP4 (E2M1 + E8M0)',
      short: 'MXFP4',
      bits: 4,
      expBits: 2,
      mantBits: 1,
      bias: 1,
      maxVal: 6,
      minNormal: 1.0,
      encode: (x, scaleExp) => encodeMXFP4(x, scaleExp),
      decode: (b, scaleExp) => {
        const sign = (b >>> 3) & 1;
        const exp = (b >>> 1) & 3;
        const mant = b & 1;
        const s = sign ? -1 : 1;
        const raw = exp === 0 ? s * (mant * 0.5) : s * (1 + mant * 0.5) * Math.pow(2, exp - 1);
        const val = raw * Math.pow(2, scaleExp);
        return { val, raw, kind: exp === 0 ? (mant === 0 ? 'Zero' : 'Subnormal') : 'Normal', sign, exp, mant };
      },
    },
  };

  const PRESETS = [
    { label: 'π (3.14159)', val: 3.1415926 },
    { label: '0.1 (循环小数)', val: 0.1 },
    { label: '65504 (FP16上限)', val: 65504 },
    { label: '70000 (FP16溢出!)', val: 70000 },
    { label: '500 (FP8饱和!)', val: 500 },
    { label: '5e-5 (FP16次正规)', val: 0.00005 },
    { label: '-1.75', val: -1.75 },
  ];

  const st = {
    fmtKey: 'fp16',
    inputVal: 70000,
    scaleExp: 0,
    autoMxScale: false,
    manualBits: null,
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · FLOATING POINT & MICROSCALING</span>
          <h3 class="widget-title">${esc(meta.title || '浮点位域与量化溢出剖析器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '点击任意 Sign / Exponent / Mantissa 比特位翻转，直观观察 FP32/BF16/FP16/FP8/MXFP4 舍入误差与溢出边界')}</p>
        </div>
        <div class="widget-presets" data-fb-fmts>
          ${Object.entries(FORMATS)
            .map(([k, f]) => `<button type="button" class="widget-chip ${k === st.fmtKey ? 'is-active' : ''}" data-fb-fmt="${k}">${esc(f.short)}</button>`)
            .join('')}
        </div>
      </div>

      <div class="wx-stack">
        <div class="wx-row wx-row--between">
          <div class="wx-row">
            <label style="font-size:12.5px;color:var(--ink-secondary)">输入实数 x =</label>
            <input type="number" step="any" class="wx-input wx-input--md" data-fb-num value="${st.inputVal}" />
            <span class="wx-badge wx-badge--accent" data-fb-hex>0x0000</span>
          </div>
          <div class="widget-presets" data-fb-presets>
            ${PRESETS.map((p) => `<button type="button" class="widget-chip widget-chip--sm" data-fb-preset="${p.val}">${esc(p.label)}</button>`).join('')}
          </div>
        </div>

        <div class="wx-row" data-fb-mxrow style="display:none">
          <label class="widget-toggle">
            <input type="checkbox" data-fb-autoscale />
            <span>MXFP4 启用共享块缩放 E8M0 自动适配（每 32 元素共享 2^k，避免溢出）</span>
          </label>
          <label class="wx-row" style="font-size:12px">
            <span>共享指数 k = <strong data-fb-kout style="font-family:var(--mono);color:var(--accent)">0</strong></span>
            <input type="range" min="-8" max="16" step="1" value="0" data-fb-k style="width:130px;accent-color:var(--accent)" />
          </label>
        </div>

        <div>
          <div class="widget-subhead">位域布局（点击单个 Bit 翻转 · 红=Sign 符号 / 橙=Exponent 指数 / 蓝=Mantissa 尾数）</div>
          <div class="wx-bit-strip" data-fb-bits></div>
        </div>

        <div data-fb-warn></div>

        <div class="widget-kpi-grid" data-fb-kpis></div>

        <div>
          <div class="widget-subhead">五种精度对当前输入 x 的同屏量化对照表</div>
          <div class="wx-table-wrap">
            <table class="wx-mini-table">
              <thead>
                <tr><th>格式</th><th>位宽 (S/E/M)</th><th>最大有限值</th><th>量化结果</th><th>绝对误差</th><th>相对误差</th><th>状态</th></tr>
              </thead>
              <tbody data-fb-cmp></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  `;

  function effectiveMxScale(x) {
    if (!st.autoMxScale) return st.scaleExp;
    const ax = Math.abs(x);
    if (ax === 0 || !Number.isFinite(ax)) return 0;
    return clamp(Math.ceil(Math.log2(ax / 6)), -126, 127);
  }

  function render() {
    const f = FORMATS[st.fmtKey];
    const kEff = effectiveMxScale(st.inputVal);
    const bits = st.manualBits !== null ? st.manualBits : f.encode(st.inputVal, kEff);
    const dec = f.decode(bits, kEff);
    const qVal = dec.val;
    const absErr = Number.isFinite(qVal) && Number.isFinite(st.inputVal) ? Math.abs(st.inputVal - qVal) : Infinity;
    const relErr = Number.isFinite(absErr) && Math.abs(st.inputVal) > 0 ? (absErr / Math.abs(st.inputVal)) * 100 : 0;

    container.querySelectorAll('[data-fb-fmt]').forEach((b) => b.classList.toggle('is-active', b.dataset.fbFmt === st.fmtKey));
    const mxRow = container.querySelector('[data-fb-mxrow]');
    mxRow.style.display = st.fmtKey === 'mxfp4' ? 'flex' : 'none';
    container.querySelector('[data-fb-kout]').textContent = `${kEff} (×${fmt(Math.pow(2, kEff), 3)})`;
    container.querySelector('[data-fb-k]').disabled = st.autoMxScale;

    const hexDigits = Math.ceil(f.bits / 4);
    container.querySelector('[data-fb-hex]').textContent = `0x${(bits >>> 0).toString(16).toUpperCase().padStart(hexDigits, '0')}`;

    // Render bit groups
    const bitStr = (bits >>> 0).toString(2).padStart(f.bits, '0');
    const sBit = bitStr.slice(0, 1);
    const eBits = bitStr.slice(1, 1 + f.expBits);
    const mBits = bitStr.slice(1 + f.expBits);

    const mkGroup = (label, colorVar, str, startIdx, cls) => `
      <div class="wx-bit-group">
        <span class="wx-bit-group__label" style="color:var(${colorVar})">${label} (${str.length}b)</span>
        <div class="wx-bit-group__cells">
          ${str
            .split('')
            .map((ch, i) => {
              const bitPos = f.bits - 1 - (startIdx + i);
              return `<button type="button" class="wx-bit ${cls} ${ch === '0' ? 'wx-bit--zero' : ''}" data-fb-flip="${bitPos}" title="Bit ${bitPos} — 点击翻转">${ch}</button>`;
            })
            .join('')}
        </div>
      </div>
    `;

    container.querySelector('[data-fb-bits]').innerHTML =
      mkGroup('Sign', '--danger', sBit, 0, 'wx-bit--sign') +
      mkGroup(`Exponent (bias=${f.bias})`, '--learning', eBits, 1, 'wx-bit--exp') +
      mkGroup('Mantissa', '--accent', mBits, 1 + f.expBits, 'wx-bit--mant') +
      (st.fmtKey === 'mxfp4'
        ? `<div class="wx-bit-group"><span class="wx-bit-group__label" style="color:var(--mastered)">Block E8M0</span><span class="wx-badge wx-badge--ok">× 2^${kEff}</span></div>`
        : '');

    // Warnings
    const warnEl = container.querySelector('[data-fb-warn]');
    const maxCap = st.fmtKey === 'mxfp4' ? 6 * Math.pow(2, kEff) : f.maxVal;
    if (dec.kind === 'Infinity' || (st.fmtKey === 'fp16' && Math.abs(st.inputVal) > 65504)) {
      warnEl.innerHTML = `<div class="wx-alert wx-alert--danger">⚠ 溢出警报 (OVERFLOW)：输入 |x| = ${fmt(Math.abs(st.inputVal), 2)} 超过 ${f.short} 最大有限值 ${fmt(maxCap, 2)}！${
        st.fmtKey === 'fp16'
          ? 'FP16 仅 5 位指数，> 65504 极易上溢为 ±Inf（导致训练 Loss NaN，这正是 FP16 必须配 Loss Scaling 而 BF16 不需要的原因）。'
          : '结果已变为无穷大 ±Inf。'
      }</div>`;
    } else if ((st.fmtKey === 'fp8' && Math.abs(st.inputVal) > 448) || (st.fmtKey === 'mxfp4' && Math.abs(st.inputVal) > maxCap)) {
      warnEl.innerHTML = `<div class="wx-alert wx-alert--warn">⚠ 动态范围饱和 (SATURATION)：${f.short} 最大可表示有限值为 ±${fmt(maxCap, 2)}，超出部分已被截断饱和！${
        st.fmtKey === 'mxfp4' ? '勾选上方「E8M0 共享块缩放」可动态调整 2^k 恢复精度。' : '生产 FP8 训练必须依赖 Per-Tensor / Per-Block 动态缩放因子 (amax scaling)。'
      }</div>`;
    } else if (dec.kind === 'Subnormal') {
      warnEl.innerHTML = `<div class="wx-alert wx-alert--warn">ℹ 次正规数区间 (Subnormal)：指数全 0，隐含前导位从 1 退化为 0，有效精度逐位流失，即将下溢归零。</div>`;
    } else if (dec.kind === 'NaN') {
      warnEl.innerHTML = `<div class="wx-alert wx-alert--danger">⚠ NaN (Not a Number)：当前比特组合解码为非数值！</div>`;
    } else {
      warnEl.innerHTML = `<div class="wx-alert wx-alert--ok">✓ 处于 ${f.short} 正规数安全区间（${dec.kind}）：有效指数 e = ${dec.exp - f.bias}，解码值 = ${fmt(qVal, 6)}。</div>`;
    }

    // KPIs
    container.querySelector('[data-fb-kpis]').innerHTML = `
      <div class="widget-kpi"><span>${esc(f.short)} 量化解码值</span><strong style="color:${Number.isFinite(qVal) ? 'var(--accent)' : 'var(--danger)'}">${Number.isFinite(qVal) ? fmt(qVal, 6) : String(qVal)}</strong></div>
      <div class="widget-kpi"><span>绝对误差 / 相对误差</span><strong>${Number.isFinite(absErr) ? `${fmt(absErr, 5)} (${relErr.toFixed(3)}%)` : '∞ (Overflow)'}</strong></div>
      <div class="widget-kpi"><span>动态范围 (±Max)</span><strong>±${fmt(maxCap, 3)}</strong></div>
      <div class="widget-kpi"><span>解码公式</span><strong>${dec.sign ? '-' : '+'} ${dec.kind === 'Normal' ? `(1 + ${dec.mant}/${1 << f.mantBits})·2^${dec.exp - f.bias}` : dec.kind}</strong></div>
    `;

    // Comparison table across all 5 formats
    container.querySelector('[data-fb-cmp]').innerHTML = Object.entries(FORMATS)
      .map(([k, fm]) => {
        const kk = k === 'mxfp4' ? effectiveMxScale(st.inputVal) : 0;
        const b = fm.encode(st.inputVal, kk);
        const d = fm.decode(b, kk);
        const cap = k === 'mxfp4' ? 6 * Math.pow(2, kk) : fm.maxVal;
        const ae = Number.isFinite(d.val) ? Math.abs(st.inputVal - d.val) : Infinity;
        const re = Number.isFinite(ae) && Math.abs(st.inputVal) > 0 ? (ae / Math.abs(st.inputVal)) * 100 : 0;
        const isOv = !Number.isFinite(d.val) || Math.abs(st.inputVal) > cap;
        const rowCls = k === st.fmtKey ? 'is-active' : isOv ? 'is-danger' : '';
        return `<tr class="${rowCls}">
          <td>${esc(fm.short)}</td>
          <td>1/${fm.expBits}/${fm.mantBits}</td>
          <td>±${fmt(cap, 2)}</td>
          <td>${Number.isFinite(d.val) ? fmt(d.val, 5) : String(d.val)}</td>
          <td>${Number.isFinite(ae) ? fmt(ae, 4) : '∞'}</td>
          <td>${Number.isFinite(ae) ? `${re.toFixed(2)}%` : '∞'}</td>
          <td>${isOv ? (Number.isFinite(d.val) ? '饱和截断' : '溢出 ±Inf') : d.kind}</td>
        </tr>`;
      })
      .join('');

    container.querySelectorAll('[data-fb-flip]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const pos = Number(btn.dataset.fbFlip);
        const curBits = st.manualBits !== null ? st.manualBits : f.encode(st.inputVal, kEff);
        const nextBits = (curBits ^ (1 << pos)) >>> 0;
        st.manualBits = nextBits;
        const nextDec = f.decode(nextBits, kEff);
        if (Number.isFinite(nextDec.val)) {
          st.inputVal = nextDec.val;
          container.querySelector('[data-fb-num]').value = nextDec.val;
        }
        render();
      });
    });
  }

  container.querySelectorAll('[data-fb-fmt]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.fmtKey = btn.dataset.fbFmt;
      st.manualBits = null;
      render();
    });
  });

  container.querySelectorAll('[data-fb-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.inputVal = Number(btn.dataset.fbPreset);
      st.manualBits = null;
      container.querySelector('[data-fb-num]').value = st.inputVal;
      render();
    });
  });

  container.querySelector('[data-fb-num]').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    if (!Number.isNaN(v)) {
      st.inputVal = v;
      st.manualBits = null;
      render();
    }
  });

  container.querySelector('[data-fb-autoscale]').addEventListener('change', (e) => {
    st.autoMxScale = e.target.checked;
    st.manualBits = null;
    render();
  });

  container.querySelector('[data-fb-k]').addEventListener('input', (e) => {
    st.scaleExp = Number(e.target.value);
    st.manualBits = null;
    render();
  });

  render();
}

/* ============================================================================
 * 2. Autograd Diamond DAG Simulator (y = a*b + a*c, += vs = overwrite bug)
 * ========================================================================== */
function mountAutogradDagSim(container, meta) {
  const STEPS = [
    { id: 0, label: '0. 初始输入', desc: '设置叶子节点 a, b, c；注意节点 a 同时流向 u = a*b 和 v = a*c（扇出=2 的菱形分叉）。' },
    { id: 1, label: '1. Forward: u, v', desc: '前向计算分支乘积：u = a * b，v = a * c，并在 Tape 上缓存中间张量供反向求导。' },
    { id: 2, label: '2. Forward: y', desc: '前向汇合求输出：y = u + v。前向计算图构建完成。' },
    { id: 3, label: '3. Backward: dy→du,dv', desc: '种子梯度 ∂y/∂y = 1.0；加法节点将梯度原样分发到两条分支：du = 1.0, dv = 1.0。' },
    { id: 4, label: '4. Backward: 分支1 (u)', desc: '乘法节点 u=a*b 反向传播：局部偏导 ∂u/∂a = b，∂u/∂b = a；写入 a.grad = b，b.grad = a。' },
    { id: 5, label: '5. Backward: 分支2 (v)', desc: '乘法节点 v=a*c 反向传播：局部偏导 ∂v/∂a = c，∂v/∂c = a；汇聚到共享叶子 a！' },
  ];

  const st = {
    a: 2,
    b: 3,
    c: 4,
    step: 5,
    overwriteBug: false,
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · AUTOGRAD & COMPUTATION GRAPH</span>
          <h3 class="widget-title">${esc(meta.title || '菱形计算图反向传播与梯度累加 (+=) 模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '步进追踪 y = (a·b) + (a·c) 前向/反向局部偏导，切换复现经典 "=" 覆盖 Bug')}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip" data-ag-act="reset">↺ Reset</button>
          <button type="button" class="widget-chip" data-ag-act="prev">◀ 上一步</button>
          <button type="button" class="widget-chip is-active" data-ag-act="next">▶ 下一步</button>
          <button type="button" class="widget-chip" data-ag-act="all">⏭ 全部完成</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="widget-controls">
          <div class="wx-panel wx-stack">
            <div class="widget-subhead">叶子输入参数（实时驱动计算图与梯度数值）</div>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>共享叶子 a（扇出 = 2）</span><strong data-ag-out="a">2</strong></div>
              <input type="range" min="-5" max="5" step="0.5" value="${st.a}" data-ag-in="a" />
            </label>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>分支权重 b（u = a · b）</span><strong data-ag-out="b">3</strong></div>
              <input type="range" min="-5" max="5" step="0.5" value="${st.b}" data-ag-in="b" />
            </label>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>分支权重 c（v = a · c）</span><strong data-ag-out="c">4</strong></div>
              <input type="range" min="-5" max="5" step="0.5" value="${st.c}" data-ag-in="c" />
            </label>
          </div>

          <label class="widget-toggle wx-panel" style="border-color:color-mix(in srgb, var(--danger) 40%, var(--border))">
            <input type="checkbox" data-ag-bug />
            <span><strong>🐛 注入经典 "=" 覆盖 Bug</strong>（用 <code>a.grad = dv * c</code> 替代 <code>a.grad += dv * c</code>，观察梯度丢失！）</span>
          </label>

          <div class="wx-step-rail" data-ag-steps></div>
          <div class="widget-kpi-grid" data-ag-kpis></div>
          <div data-ag-alert></div>
        </div>

        <div class="widget-viz">
          <div class="wx-svg-box" data-ag-svg></div>
          <div class="widget-note" data-ag-note></div>
        </div>
      </div>
    </div>
  `;

  function compute() {
    const { a, b, c, step, overwriteBug } = st;
    const u = a * b;
    const v = a * c;
    const y = u + v;
    const dy = step >= 3 ? 1 : null;
    const du = step >= 3 ? 1 : null;
    const dv = step >= 3 ? 1 : null;
    const db = step >= 4 ? du * a : null;
    const dc = step >= 5 ? dv * a : null;
    let da = null;
    if (step === 4) da = du * b;
    if (step >= 5) da = overwriteBug ? dv * c : du * b + dv * c;

    // Numerical finite-difference ground truth
    const eps = 1e-4;
    const f = (x) => x * b + x * c;
    const numDa = (f(a + eps) - f(a - eps)) / (2 * eps);

    return { u, v, y, dy, du, dv, da, db, dc, numDa };
  }

  function render() {
    const r = compute();
    const { a, b, c, step, overwriteBug } = st;
    container.querySelector('[data-ag-out="a"]').textContent = fmt(a, 2);
    container.querySelector('[data-ag-out="b"]').textContent = fmt(b, 2);
    container.querySelector('[data-ag-out="c"]').textContent = fmt(c, 2);

    container.querySelector('[data-ag-steps]').innerHTML = STEPS.map(
      (s) => `<button type="button" class="wx-step-btn ${s.id === step ? 'is-active' : ''}" data-ag-jump="${s.id}">${esc(s.label)}</button>`
    ).join('');

    const hasBugErr = step >= 5 && overwriteBug && Math.abs(r.da - r.numDa) > 1e-6;

    // Build SVG Diamond DAG
    const fwdActive = (minStep) => (step >= minStep ? 'var(--accent)' : 'var(--border-strong)');
    const bwdActive = (minStep, isBugEdge = false) => {
      if (step < minStep) return 'transparent';
      if (isBugEdge && hasBugErr) return 'var(--danger)';
      return 'var(--mastered)';
    };

    const nodeFill = (activeStep, isBugNode = false) => {
      if (isBugNode && hasBugErr) return 'var(--danger-bg)';
      if (step === activeStep) return 'var(--accent-soft)';
      return 'var(--surface-subtle)';
    };
    const nodeStroke = (activeStep, isBugNode = false) => {
      if (isBugNode && hasBugErr) return 'var(--danger)';
      if (step >= activeStep) return 'var(--accent)';
      return 'var(--border-strong)';
    };

    const svg = `
      <svg class="wx-svg" viewBox="0 0 520 300" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="ag-arr-f" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,1 L7,4 L0,7 Z" fill="var(--accent)" />
          </marker>
          <marker id="ag-arr-b" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,1 L7,4 L0,7 Z" fill="var(--mastered)" />
          </marker>
          <marker id="ag-arr-err" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,1 L7,4 L0,7 Z" fill="var(--danger)" />
          </marker>
        </defs>

        <!-- Forward edges -->
        <line x1="92" y1="138" x2="200" y2="84" stroke="${fwdActive(1)}" stroke-width="2" ${step >= 1 ? 'marker-end="url(#ag-arr-f)"' : ''} />
        <line x1="92" y1="62" x2="200" y2="74" stroke="${fwdActive(1)}" stroke-width="2" ${step >= 1 ? 'marker-end="url(#ag-arr-f)"' : ''} />
        <line x1="92" y1="162" x2="200" y2="216" stroke="${fwdActive(1)}" stroke-width="2" ${step >= 1 ? 'marker-end="url(#ag-arr-f)"' : ''} />
        <line x1="92" y1="238" x2="200" y2="226" stroke="${fwdActive(1)}" stroke-width="2" ${step >= 1 ? 'marker-end="url(#ag-arr-f)"' : ''} />
        <line x1="292" y1="86" x2="404" y2="140" stroke="${fwdActive(2)}" stroke-width="2" ${step >= 2 ? 'marker-end="url(#ag-arr-f)"' : ''} />
        <line x1="292" y1="214" x2="404" y2="160" stroke="${fwdActive(2)}" stroke-width="2" ${step >= 2 ? 'marker-end="url(#ag-arr-f)"' : ''} />

        <!-- Backward edges (offset curves) -->
        ${step >= 3 ? `
          <path d="M402,148 Q350,126 294,95" fill="none" stroke="var(--mastered)" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ag-arr-b)" />
          <text x="348" y="108" fill="var(--mastered)" font-size="10.5" font-family="var(--mono)" text-anchor="middle">du=1</text>
          <path d="M402,154 Q350,174 294,205" fill="none" stroke="var(--mastered)" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ag-arr-b)" />
          <text x="348" y="202" fill="var(--mastered)" font-size="10.5" font-family="var(--mono)" text-anchor="middle">dv=1</text>
        ` : ''}

        ${step >= 4 ? `
          <path d="M200,92 Q150,125 94,145" fill="none" stroke="${hasBugErr ? 'var(--ink-muted)' : 'var(--mastered)'}" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ag-arr-b)" />
          <text x="150" y="130" fill="${hasBugErr ? 'var(--danger)' : 'var(--mastered)'}" font-size="10" font-family="var(--mono)" text-anchor="middle">${hasBugErr ? `被覆盖! (-${fmt(b, 1)})` : `+=${fmt(b, 1)}`}</text>
          <path d="M200,66 Q146,44 94,54" fill="none" stroke="var(--mastered)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-arr-b)" />
          <text x="148" y="42" fill="var(--mastered)" font-size="10" font-family="var(--mono)" text-anchor="middle">db=${fmt(r.db, 1)}</text>
        ` : ''}

        ${step >= 5 ? `
          <path d="M200,208 Q150,175 94,156" fill="none" stroke="${bwdActive(5, true)}" stroke-width="2.2" stroke-dasharray="5 3" marker-end="url(#${hasBugErr ? 'ag-arr-err' : 'ag-arr-b'})" />
          <text x="150" y="182" fill="${hasBugErr ? 'var(--danger)' : 'var(--mastered)'}" font-size="10" font-family="var(--mono)" text-anchor="middle">${overwriteBug ? `= ${fmt(c, 1)} (覆盖!)` : `+= ${fmt(c, 1)}`}</text>
          <path d="M200,234 Q146,256 94,246" fill="none" stroke="var(--mastered)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-arr-b)" />
          <text x="148" y="268" fill="var(--mastered)" font-size="10" font-family="var(--mono)" text-anchor="middle">dc=${fmt(r.dc, 1)}</text>
        ` : ''}

        <!-- Nodes: b, a, c -->
        <g transform="translate(22,38)">
          <rect width="70" height="44" rx="10" fill="${nodeFill(0)}" stroke="${nodeStroke(0)}" stroke-width="1.6" />
          <text x="35" y="18" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ink)" font-family="var(--mono)">b = ${fmt(b, 1)}</text>
          <text x="35" y="34" text-anchor="middle" font-size="10.5" fill="var(--mastered)" font-family="var(--mono)">grad: ${r.db === null ? '—' : fmt(r.db, 1)}</text>
        </g>

        <g transform="translate(16,124)">
          <rect width="78" height="52" rx="11" fill="${nodeFill(5, true)}" stroke="${nodeStroke(4, true)}" stroke-width="${hasBugErr ? '2.4' : '1.8'}" />
          <text x="39" y="18" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ink)" font-family="var(--mono)">a = ${fmt(a, 1)}</text>
          <text x="39" y="33" text-anchor="middle" font-size="10.5" font-weight="700" fill="${hasBugErr ? 'var(--danger)' : 'var(--mastered)'}" font-family="var(--mono)">da: ${r.da === null ? '—' : fmt(r.da, 1)}</text>
          <text x="39" y="46" text-anchor="middle" font-size="9" fill="var(--ink-muted)" font-family="var(--mono)">fan-out = 2</text>
        </g>

        <g transform="translate(22,218)">
          <rect width="70" height="44" rx="10" fill="${nodeFill(0)}" stroke="${nodeStroke(0)}" stroke-width="1.6" />
          <text x="35" y="18" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ink)" font-family="var(--mono)">c = ${fmt(c, 1)}</text>
          <text x="35" y="34" text-anchor="middle" font-size="10.5" fill="var(--mastered)" font-family="var(--mono)">grad: ${r.dc === null ? '—' : fmt(r.dc, 1)}</text>
        </g>

        <!-- Nodes: u = a*b, v = a*c -->
        <g transform="translate(202,54)">
          <rect width="90" height="52" rx="10" fill="${nodeFill(1)}" stroke="${nodeStroke(1)}" stroke-width="1.6" />
          <text x="45" y="17" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)" font-family="var(--mono)">u = a × b</text>
          <text x="45" y="32" text-anchor="middle" font-size="10.5" fill="var(--accent)" font-family="var(--mono)">val: ${step >= 1 ? fmt(r.u, 2) : '—'}</text>
          <text x="45" y="45" text-anchor="middle" font-size="10" fill="var(--mastered)" font-family="var(--mono)">du: ${r.du === null ? '—' : '1.0'}</text>
        </g>

        <g transform="translate(202,194)">
          <rect width="90" height="52" rx="10" fill="${nodeFill(1)}" stroke="${nodeStroke(1)}" stroke-width="1.6" />
          <text x="45" y="17" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)" font-family="var(--mono)">v = a × c</text>
          <text x="45" y="32" text-anchor="middle" font-size="10.5" fill="var(--accent)" font-family="var(--mono)">val: ${step >= 1 ? fmt(r.v, 2) : '—'}</text>
          <text x="45" y="45" text-anchor="middle" font-size="10" fill="var(--mastered)" font-family="var(--mono)">dv: ${r.dv === null ? '—' : '1.0'}</text>
        </g>

        <!-- Node: y = u + v -->
        <g transform="translate(406,124)">
          <rect width="94" height="52" rx="10" fill="${nodeFill(2)}" stroke="${nodeStroke(2)}" stroke-width="1.8" />
          <text x="47" y="17" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)" font-family="var(--mono)">y = u + v</text>
          <text x="47" y="32" text-anchor="middle" font-size="10.5" fill="var(--accent)" font-family="var(--mono)">val: ${step >= 2 ? fmt(r.y, 2) : '—'}</text>
          <text x="47" y="45" text-anchor="middle" font-size="10" fill="var(--mastered)" font-family="var(--mono)">dy: ${r.dy === null ? '—' : '1.0'}</text>
        </g>
      </svg>
    `;

    container.querySelector('[data-ag-svg]').innerHTML = svg;
    container.querySelector('[data-ag-note]').textContent = STEPS[step].desc;

    container.querySelector('[data-ag-kpis]').innerHTML = `
      <div class="widget-kpi"><span>前向输出 y = a·b + a·c</span><strong>${step >= 2 ? fmt(r.y, 2) : '待计算'}</strong></div>
      <div class="widget-kpi"><span>有限差分真值 ∂y/∂a</span><strong style="color:var(--accent)">${fmt(r.numDa, 2)} (= b + c)</strong></div>
      <div class="widget-kpi"><span>计算图当前 a.grad</span><strong style="color:${hasBugErr ? 'var(--danger)' : 'var(--mastered)'}">${r.da === null ? '—' : fmt(r.da, 2)}</strong></div>
      <div class="widget-kpi"><span>梯度校验</span><strong style="color:${hasBugErr ? 'var(--danger)' : 'var(--mastered)'}">${step < 5 ? '步进中…' : hasBugErr ? `✗ 丢失 ${fmt(b, 2)}!` : '✓ 精确一致'}</strong></div>
    `;

    container.querySelector('[data-ag-alert]').innerHTML = hasBugErr
      ? `<div class="wx-alert wx-alert--danger">🐛 梯度覆盖 Bug 触发！分支 2 用 <code>a.grad = dv * c = ${fmt(c, 2)}</code> 覆盖了分支 1 的 <code>b = ${fmt(b, 2)}</code>，导致数值梯度检验失败（误差 ${fmt(Math.abs(r.da - r.numDa), 2)}）。这正是 PyTorch 底层坚持 <code>+=</code> 累加并要求用户手动调用 <code>optimizer.zero_grad()</code> 的根本原因！</div>`
      : step >= 5
      ? `<div class="wx-alert wx-alert--ok">✓ 多变量链式法则正确累加：<code>∂y/∂a = (∂y/∂u)(∂u/∂a) + (∂y/∂v)(∂v/∂a) = ${fmt(b, 2)} + ${fmt(c, 2)} = ${fmt(r.da, 2)}</code>，与数值差分完全一致。</div>`
      : '';

    container.querySelectorAll('[data-ag-jump]').forEach((btn) => {
      btn.addEventListener('click', () => {
        st.step = Number(btn.dataset.agJump);
        render();
      });
    });
  }

  container.querySelectorAll('[data-ag-in]').forEach((inp) => {
    inp.addEventListener('input', () => {
      st[inp.dataset.agIn] = Number(inp.value);
      render();
    });
  });

  container.querySelector('[data-ag-bug]').addEventListener('change', (e) => {
    st.overwriteBug = e.target.checked;
    render();
  });

  container.querySelectorAll('[data-ag-act]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const a = btn.dataset.agAct;
      if (a === 'reset') st.step = 0;
      else if (a === 'prev') st.step = Math.max(0, st.step - 1);
      else if (a === 'next') st.step = Math.min(STEPS.length - 1, st.step + 1);
      else if (a === 'all') st.step = STEPS.length - 1;
      render();
    });
  });

  render();
}

/* ============================================================================
 * 3. Self-Attention Heatmap + Causal Mask + Temperature + RoPE Visualizer
 * ========================================================================== */
function mountAttentionHeatmapSim(container, meta) {
  const PRESETS = {
    agent: {
      label: 'Agent 工具调用序列',
      tokens: ['The', 'agent', 'called', 'tool', 'now'],
      Q: [
        [0.9, 0.2, 0.4, 0.1],
        [0.3, 1.1, 0.8, 0.2],
        [0.2, 0.9, 1.2, 0.5],
        [0.1, 0.8, 1.0, 1.1],
        [0.4, 0.5, 0.7, 1.3],
      ],
      K: [
        [1.0, 0.1, 0.2, 0.1],
        [0.4, 1.2, 0.7, 0.2],
        [0.2, 0.8, 1.1, 0.6],
        [0.1, 0.7, 1.3, 1.0],
        [0.3, 0.4, 0.5, 1.2],
      ],
    },
    react: {
      label: 'Multi-Turn ReAct 序列',
      tokens: ['Sys', 'User', 'Think', 'Call', 'Obs'],
      Q: [
        [1.2, 0.1, 0.1, 0.1],
        [0.8, 1.0, 0.2, 0.2],
        [0.7, 1.1, 0.9, 0.3],
        [0.4, 0.6, 1.2, 0.8],
        [0.2, 0.5, 0.9, 1.3],
      ],
      K: [
        [1.3, 0.2, 0.1, 0.0],
        [0.6, 1.2, 0.3, 0.1],
        [0.3, 0.8, 1.1, 0.4],
        [0.2, 0.5, 1.0, 1.1],
        [0.1, 0.4, 0.8, 1.4],
      ],
    },
  };

  const st = {
    preset: 'agent',
    causal: true,
    temp: 1.0,
    useRope: true,
    ropeBase: 10000,
    posShift: 0,
    selRow: 3,
    selCol: 2,
  };

  function applyRope(vec, pos, base) {
    const out = vec.slice();
    const d = vec.length;
    for (let k = 0; k < d; k += 2) {
      const freq = Math.pow(base, -k / d);
      const theta = pos * freq * 0.55; // scaled rad for clear 5-token visual separation
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      out[k] = vec[k] * c - vec[k + 1] * s;
      out[k + 1] = vec[k] * s + vec[k + 1] * c;
    }
    return out;
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · SELF-ATTENTION & ROPE</span>
          <h3 class="widget-title">${esc(meta.title || 'Self-Attention 权重热力图、因果掩码与 RoPE 旋转模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '点击热力图单元格检验 QK^T/√d_k、Temperature 锐化、Causal Mask 与 RoPE 相对位置旋转不变性')}</p>
        </div>
        <div class="widget-presets" data-at-presets>
          ${Object.entries(PRESETS)
            .map(([k, p]) => `<button type="button" class="widget-chip ${k === st.preset ? 'is-active' : ''}" data-at-preset="${k}">${esc(p.label)}</button>`)
            .join('')}
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="widget-controls">
          <div class="wx-row">
            <label class="widget-toggle">
              <input type="checkbox" data-at-causal checked />
              <span>启用 Causal Mask（上三角 j &gt; i 置 -∞）</span>
            </label>
            <label class="widget-toggle">
              <input type="checkbox" data-at-rope checked />
              <span>启用 RoPE 旋转位置编码</span>
            </label>
          </div>

          <label class="widget-slider">
            <div class="widget-slider__row"><span>Temperature 温度系数 τ</span><strong data-at-out="temp">1.00</strong></div>
            <input type="range" min="0.2" max="2.5" step="0.05" value="${st.temp}" data-at-in="temp" />
          </label>

          <label class="widget-slider">
            <div class="widget-slider__row"><span>全局位置平移 +Δpos（验证 RoPE 相对位置不变性）</span><strong data-at-out="shift">+0</strong></div>
            <input type="range" min="0" max="20" step="1" value="${st.posShift}" data-at-in="posShift" />
          </label>

          <div class="wx-panel">
            <div class="widget-subhead">Softmax(QK<sup>T</sup> / (τ·√d<sub>k</sub>)) 5×5 注意力权重矩阵（点击任意格子剖析）</div>
            <table class="wx-heatmap" data-at-hm></table>
          </div>

          <div class="widget-kpi-grid" data-at-kpis></div>
        </div>

        <div class="widget-viz">
          <div class="widget-subhead">RoPE 二维子空间旋转平面 (Pair 0: 位置 i vs 位置 j)</div>
          <div class="wx-svg-box" data-at-rope-svg></div>
          <div class="wx-math-box" data-at-detail></div>
          <div class="widget-note">
            💡 拖动「全局位置平移 +Δpos」观察右侧向量整体旋转，但夹角差 <code>(i - j)·ω</code> 严格不变，左侧 5×5 Attention 热力图完全不变！这就是 RoPE 具备相对位置泛化的几何本质。
          </div>
        </div>
      </div>
    </div>
  `;

  function render() {
    const p = PRESETS[st.preset];
    const n = p.tokens.length;
    const d = 4;
    const sqrtD = Math.sqrt(d);

    const Qr = p.Q.map((q, i) => (st.useRope ? applyRope(q, i + st.posShift, st.ropeBase) : q));
    const Kr = p.K.map((k, j) => (st.useRope ? applyRope(k, j + st.posShift, st.ropeBase) : k));

    const logits = [];
    const probs = [];
    for (let i = 0; i < n; i += 1) {
      const rowLogits = [];
      let maxL = -Infinity;
      for (let j = 0; j < n; j += 1) {
        let dot = 0;
        for (let t = 0; t < d; t += 1) dot += Qr[i][t] * Kr[j][t];
        const raw = dot / (sqrtD * st.temp);
        const masked = st.causal && j > i ? -Infinity : raw;
        rowLogits.push({ raw, masked });
        if (masked > maxL) maxL = masked;
      }
      const exps = rowLogits.map((x) => (x.masked === -Infinity ? 0 : Math.exp(x.masked - maxL)));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      logits.push(rowLogits);
      probs.push(exps.map((e) => e / sum));
    }

    // Heatmap
    const headCols = p.tokens.map((t, j) => `<th>K:${esc(t)}<br><span style="font-size:9.5px;color:var(--ink-muted)">p=${j + st.posShift}</span></th>`).join('');
    const bodyRows = p.tokens
      .map((t, i) => {
        const cells = p.tokens
          .map((_, j) => {
            const isMasked = st.causal && j > i;
            const w = probs[i][j];
            const isSel = i === st.selRow && j === st.selCol;
            if (isMasked) {
              return `<td class="wx-hm-cell wx-hm-cell--masked" data-at-cell="${i},${j}" title="因果掩码屏蔽 j>i">-∞</td>`;
            }
            const alpha = clamp(w * 0.85 + 0.08, 0.08, 0.92);
            const textColor = w > 0.48 ? '#fff' : 'var(--ink)';
            return `<td class="wx-hm-cell" data-at-cell="${i},${j}" style="background:rgba(67,56,202,${alpha.toFixed(2)});color:${textColor};${isSel ? 'outline:2px solid var(--learning);outline-offset:-1px;' : ''}">${w.toFixed(2)}</td>`;
          })
          .join('');
        return `<tr><td class="wx-hm-rowhead ${i === st.selRow ? 'is-selected' : ''}" data-at-row="${i}">Q:${esc(t)}</td>${cells}</tr>`;
      })
      .join('');
    container.querySelector('[data-at-hm]').innerHTML = `<thead><tr><th>Q \\ K</th>${headCols}</tr></thead><tbody>${bodyRows}</tbody>`;

    // Entropy of selected query row
    const rowP = probs[st.selRow];
    const entropy = -rowP.reduce((acc, v) => (v > 1e-9 ? acc + v * Math.log2(v) : acc), 0);
    const maxEnt = Math.log2(st.causal ? st.selRow + 1 : n);

    container.querySelector('[data-at-out="temp"]').textContent = st.temp.toFixed(2);
    container.querySelector('[data-at-out="shift"]').textContent = `+${st.posShift}`;

    const cellInfo = logits[st.selRow][st.selCol];
    const cellW = probs[st.selRow][st.selCol];
    const relDist = st.selRow - st.selCol;
    const relDeg = ((relDist * 0.55 * 180) / Math.PI).toFixed(1);

    container.querySelector('[data-at-kpis]').innerHTML = `
      <div class="widget-kpi"><span>选中对 (Q[${p.tokens[st.selRow]}] → K[${p.tokens[st.selCol]}])</span><strong style="color:var(--accent)">权重 ${cellW.toFixed(3)}</strong></div>
      <div class="widget-kpi"><span>行注意力熵 H(p)</span><strong>${entropy.toFixed(2)} / ${maxEnt.toFixed(2)} bits</strong></div>
      <div class="widget-kpi"><span>相对距离 (i - j)</span><strong>${relDist} (${st.useRope ? `${relDeg}°` : '无 RoPE'})</strong></div>
      <div class="widget-kpi"><span>缩放前/后 Logit</span><strong>${cellInfo.raw.toFixed(2)} ${cellInfo.masked === -Infinity ? '→ -∞' : ''}</strong></div>
    `;

    // RoPE 2D Polar Vector SVG
    const qv = Qr[st.selRow];
    const kv = Kr[st.selCol];
    const qNorm = Math.hypot(qv[0], qv[1]) || 1;
    const kNorm = Math.hypot(kv[0], kv[1]) || 1;
    const cx = 160;
    const cy = 115;
    const R = 78;
    const qx = cx + (qv[0] / qNorm) * R;
    const qy = cy - (qv[1] / qNorm) * R;
    const kx = cx + (kv[0] / kNorm) * R;
    const ky = cy - (kv[1] / kNorm) * R;

    const qAng = Math.atan2(qv[1], qv[0]);
    const kAng = Math.atan2(kv[1], kv[0]);
    let dAng = ((qAng - kAng) * 180) / Math.PI;
    while (dAng > 180) dAng -= 360;
    while (dAng < -180) dAng += 360;

    container.querySelector('[data-at-rope-svg]').innerHTML = `
      <svg class="wx-svg" viewBox="0 0 320 230" xmlns="http://www.w3.org/2000/svg">
        <circle cx="${cx}" cy="${cy}" r="${R}" fill="none" stroke="var(--border-strong)" stroke-dasharray="4 4" />
        <line x1="${cx - R - 16}" y1="${cy}" x2="${cx + R + 16}" y2="${cy}" stroke="var(--border)" />
        <line x1="${cx}" y1="${cy - R - 16}" x2="${cx}" y2="${cy + R + 16}" stroke="var(--border)" />
        <text x="${cx + R + 18}" y="${cy + 4}" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">d₀</text>
        <text x="${cx + 5}" y="${cy - R - 12}" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">d₁</text>

        <line x1="${cx}" y1="${cy}" x2="${qx.toFixed(1)}" y2="${qy.toFixed(1)}" stroke="var(--accent)" stroke-width="2.6" />
        <circle cx="${qx.toFixed(1)}" cy="${qy.toFixed(1)}" r="5" fill="var(--accent)" />
        <text x="${(qx + (qx >= cx ? 8 : -54)).toFixed(1)}" y="${(qy - 6).toFixed(1)}" font-size="11" font-weight="700" fill="var(--accent)" font-family="var(--mono)">q[${st.selRow + st.posShift}]</text>

        <line x1="${cx}" y1="${cy}" x2="${kx.toFixed(1)}" y2="${ky.toFixed(1)}" stroke="var(--mastered)" stroke-width="2.6" />
        <circle cx="${kx.toFixed(1)}" cy="${ky.toFixed(1)}" r="5" fill="var(--mastered)" />
        <text x="${(kx + (kx >= cx ? 8 : -54)).toFixed(1)}" y="${(ky + 14).toFixed(1)}" font-size="11" font-weight="700" fill="var(--mastered)" font-family="var(--mono)">k[${st.selCol + st.posShift}]</text>

        <text x="12" y="20" font-size="11" fill="var(--ink-secondary)" font-family="var(--mono)">Δθ(q, k) = ${dAng.toFixed(1)}°</text>
        <text x="12" y="216" font-size="10.5" fill="var(--ink-muted)" font-family="var(--mono)">pos_q=${st.selRow + st.posShift}, pos_k=${st.selCol + st.posShift}, Δpos=${relDist}</text>
      </svg>
    `;

    container.querySelector('[data-at-detail]').innerHTML = `
      <div><strong>选中行 Q[${esc(p.tokens[st.selRow])}] 的完整分布：</strong></div>
      <div>${p.tokens.map((t, j) => `${esc(t)}:${(probs[st.selRow][j] * 100).toFixed(1)}%`).join(' · ')}</div>
      <div style="color:var(--ink-secondary);margin-top:4px">
        ${st.temp < 0.5 ? '低温 τ < 0.5 使分布趋近 Argmax（尖峰聚焦）；' : st.temp > 1.6 ? '高温 τ > 1.6 使分布趋近均匀分布（熵增大）；' : '标准缩放 1/√d_k 避免点积方差过大导致 Softmax 梯度消失。'}
      </div>
    `;

    container.querySelectorAll('[data-at-cell]').forEach((td) => {
      td.addEventListener('click', () => {
        const [r, c] = td.dataset.atCell.split(',').map(Number);
        st.selRow = r;
        st.selCol = c;
        render();
      });
    });
    container.querySelectorAll('[data-at-row]').forEach((td) => {
      td.addEventListener('click', () => {
        st.selRow = Number(td.dataset.atRow);
        render();
      });
    });
  }

  container.querySelectorAll('[data-at-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.preset = btn.dataset.atPreset;
      container.querySelectorAll('[data-at-preset]').forEach((b) => b.classList.toggle('is-active', b.dataset.atPreset === st.preset));
      render();
    });
  });

  container.querySelector('[data-at-causal]').addEventListener('change', (e) => {
    st.causal = e.target.checked;
    render();
  });
  container.querySelector('[data-at-rope]').addEventListener('change', (e) => {
    st.useRope = e.target.checked;
    render();
  });
  container.querySelector('[data-at-in="temp"]').addEventListener('input', (e) => {
    st.temp = Number(e.target.value);
    render();
  });
  container.querySelector('[data-at-in="posShift"]').addEventListener('input', (e) => {
    st.posShift = Number(e.target.value);
    render();
  });

  render();
}

/* ============================================================================
 * 4. Event Loop Lag & Semaphore Concurrency Simulator
 * ========================================================================== */
function mountEventLoopLagSim(container, meta) {
  const st = {
    mode: 'async', // 'async' | 'blocking' | 'to_thread'
    semK: 4,
    arrivalRate: 16, // req/s
    running: true,
    tick: 0,
    nextId: 1,
    waiting: [], // { id, enqueuedAt }
    active: [], // { id, remMs, onThread, isBlocking }
    completed: 0,
    blockedTicksLeft: 0,
    lagHistory: Array(36).fill(2),
    completedWindow: [],
  };

  let timer = null;

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · ASYNCIO EVENT LOOP & BACKPRESSURE</span>
          <h3 class="widget-title">${esc(meta.title || '单线程 Event Loop 阻塞毛刺与 Semaphore 限流模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '对比纯异步 await、注入同步 time.sleep(180ms) 卡死主循环、以及 asyncio.to_thread() 卸载线程池的 Loop Lag 差异')}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip is-active" data-el-mode="async">纯异步 await I/O</button>
          <button type="button" class="widget-chip" data-el-mode="blocking">💥 注入 time.sleep(180ms)</button>
          <button type="button" class="widget-chip" data-el-mode="to_thread">✓ asyncio.to_thread()</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="widget-controls">
          <label class="widget-slider">
            <div class="widget-slider__row"><span>asyncio.Semaphore(k) 并发上限</span><strong data-el-out="semK">4</strong></div>
            <input type="range" min="1" max="8" step="1" value="${st.semK}" data-el-in="semK" />
          </label>

          <label class="widget-slider">
            <div class="widget-slider__row"><span>请求到达速率 (req/s)</span><strong data-el-out="rate">16 req/s</strong></div>
            <input type="range" min="4" max="36" step="2" value="${st.arrivalRate}" data-el-in="rate" />
          </label>

          <div class="wx-row">
            <button type="button" class="widget-chip is-active" data-el-act="toggle">⏸ 暂停仿真</button>
            <button type="button" class="widget-chip" data-el-act="burst">⚡ 注入 10 并发突发</button>
            <button type="button" class="widget-chip" data-el-act="reset">↺ 重置</button>
          </div>

          <div class="wx-queue-grid" data-el-queues></div>
          <div class="widget-kpi-grid" data-el-kpis></div>
        </div>

        <div class="widget-viz">
          <div class="widget-subhead">实时 Event Loop Lag 监控曲线 (ms · 虚线=50ms 健康 SLO 红线)</div>
          <div class="wx-svg-box" data-el-svg></div>
          <div data-el-alert></div>
        </div>
      </div>
    </div>
  `;

  function stepSim() {
    if (!container.isConnected) {
      if (timer) clearInterval(timer);
      return;
    }
    const DT = 25; // 25ms virtual tick
    st.tick += 1;

    // Arrivals (deterministic fractional accumulator via Poisson-like cadence)
    const expected = (st.arrivalRate * DT) / 1000;
    const whole = Math.floor(expected);
    const frac = expected - whole;
    const arrivals = whole + ((st.tick * 7) % 10 < frac * 10 ? 1 : 0);
    for (let i = 0; i < arrivals; i += 1) {
      if (st.waiting.length < 36) st.waiting.push({ id: st.nextId++, enqueuedAt: st.tick });
    }

    let lagMs = 2 + ((st.tick * 3) % 4);
    let doneThisTick = 0;

    if (st.blockedTicksLeft > 0) {
      // Main loop frozen by synchronous time.sleep(180ms)!
      st.blockedTicksLeft -= 1;
      lagMs = 180 + st.waiting.length * 4;
      if (st.blockedTicksLeft === 0) {
        // Blocking task finally finishes
        const idx = st.active.findIndex((t) => t.isBlocking);
        if (idx >= 0) {
          st.active.splice(idx, 1);
          st.completed += 1;
          doneThisTick += 1;
        }
      }
    } else {
      // Admit from Semaphore waiting queue
      while (st.active.length < st.semK && st.waiting.length > 0) {
        const task = st.waiting.shift();
        if (st.mode === 'blocking') {
          st.active.push({ id: task.id, remMs: 180, onThread: false, isBlocking: true });
          st.blockedTicksLeft = 7; // 7 * 25ms ≈ 180ms freeze!
          lagMs = 185;
          break; // Freezes loop immediately; cannot even admit remaining semaphore slots!
        } else if (st.mode === 'to_thread') {
          st.active.push({ id: task.id, remMs: 180, onThread: true, isBlocking: false });
        } else {
          st.active.push({ id: task.id, remMs: 125, onThread: false, isBlocking: false });
        }
      }

      // Advance non-blocking active tasks
      if (st.blockedTicksLeft === 0) {
        for (let i = st.active.length - 1; i >= 0; i -= 1) {
          st.active[i].remMs -= DT;
          if (st.active[i].remMs <= 0) {
            st.active.splice(i, 1);
            st.completed += 1;
            doneThisTick += 1;
          }
        }
        if (st.mode === 'to_thread') lagMs += Math.min(8, st.active.length);
      }
    }

    st.lagHistory.push(lagMs);
    if (st.lagHistory.length > 36) st.lagHistory.shift();
    st.completedWindow.push(doneThisTick);
    if (st.completedWindow.length > 40) st.completedWindow.shift(); // 1 second window (40 * 25ms)
    render();
  }

  function render() {
    container.querySelector('[data-el-out="semK"]').textContent = String(st.semK);
    container.querySelector('[data-el-out="rate"]').textContent = `${st.arrivalRate} req/s`;

    const curLag = st.lagHistory[st.lagHistory.length - 1] || 0;
    const sortedLag = [...st.lagHistory].sort((a, b) => a - b);
    const p95Lag = sortedLag[Math.floor(sortedLag.length * 0.95)] || 0;
    const throughput = st.completedWindow.reduce((a, b) => a + b, 0); // completed in last 1.0s

    // Queue columns
    const activeTitle = st.mode === 'to_thread' ? 'ThreadPool 执行中' : st.mode === 'blocking' ? '主循环阻塞中' : 'Async I/O 并发中';
    container.querySelector('[data-el-queues]').innerHTML = `
      <div class="wx-queue-col">
        <div class="wx-queue-col__head"><span>Semaphore 等待队列</span><span>${st.waiting.length}</span></div>
        <div class="wx-task-pills">${st.waiting.slice(0, 10).map((t) => `<span class="wx-task-pill wx-task-pill--wait">#${t.id}</span>`).join('') || '<span style="font-size:11px;color:var(--ink-muted)">空闲</span>'}</div>
      </div>
      <div class="wx-queue-col">
        <div class="wx-queue-col__head"><span>${activeTitle}</span><span>${st.active.length}/${st.semK}</span></div>
        <div class="wx-task-pills">${st.active.map((t) => `<span class="wx-task-pill ${t.isBlocking ? 'wx-task-pill--blocked' : t.onThread ? 'wx-task-pill--thread' : ''}">#${t.id}${t.isBlocking ? ' 🔒' : ''}</span>`).join('') || '<span style="font-size:11px;color:var(--ink-muted)">空闲</span>'}</div>
      </div>
      <div class="wx-queue-col">
        <div class="wx-queue-col__head"><span>累计完成</span><span>${st.completed}</span></div>
        <div style="font-family:var(--mono);font-size:20px;font-weight:700;color:var(--mastered);margin-top:8px">${throughput} <span style="font-size:11px;color:var(--ink-muted)">req/s</span></div>
      </div>
    `;

    container.querySelector('[data-el-kpis]').innerHTML = `
      <div class="widget-kpi"><span>当前 / P95 Loop Lag</span><strong style="color:${p95Lag > 50 ? 'var(--danger)' : 'var(--mastered)'}">${curLag} / ${p95Lag} ms</strong></div>
      <div class="widget-kpi"><span>有效吞吐量</span><strong style="color:var(--accent)">${throughput} req/s</strong></div>
      <div class="widget-kpi"><span>Semaphore 利用</span><strong>${st.active.length} / ${st.semK} 槽位</strong></div>
      <div class="widget-kpi"><span>队列积压背压</span><strong style="color:${st.waiting.length > 10 ? 'var(--danger)' : 'var(--ink)'}">${st.waiting.length} 请求</strong></div>
    `;

    // Lag SVG chart
    const W = 460;
    const H = 180;
    const padL = 38;
    const padR = 14;
    const padT = 16;
    const padB = 24;
    const maxY = 260;
    const pts = st.lagHistory.map((v, i) => {
      const x = padL + (i / (st.lagHistory.length - 1)) * (W - padL - padR);
      const y = padT + (1 - clamp(v, 0, maxY) / maxY) * (H - padT - padB);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const sloY = padT + (1 - 50 / maxY) * (H - padT - padB);
    const strokeC = p95Lag > 50 ? 'var(--danger)' : 'var(--mastered)';

    container.querySelector('[data-el-svg]').innerHTML = `
      <svg class="wx-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
        <line x1="${padL}" y1="${sloY.toFixed(1)}" x2="${W - padR}" y2="${sloY.toFixed(1)}" stroke="var(--learning)" stroke-dasharray="5 4" stroke-width="1.4" />
        <text x="${W - padR}" y="${(sloY - 4).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--learning)" font-family="var(--mono)">50ms Loop Lag 告警线</text>
        <text x="6" y="${padT + 8}" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">260ms</text>
        <text x="14" y="${H - padB}" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">0ms</text>
        <polyline fill="none" stroke="${strokeC}" stroke-width="2.4" points="${pts.join(' ')}" />
        <text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="var(--ink-muted)" font-family="var(--mono)">Event Loop 采样窗口 (最近 36 ticks)</text>
      </svg>
    `;

    container.querySelector('[data-el-alert]').innerHTML =
      st.mode === 'blocking'
        ? `<div class="wx-alert wx-alert--danger">💥 主线程冻结！<code>time.sleep(180ms)</code> 霸占单线程 Event Loop，心跳、SSE 流式推流、其它协程全部卡死，Semaphore(${st.semK}) 也沦为串行（≈5.5 req/s）！</div>`
        : st.mode === 'to_thread'
        ? `<div class="wx-alert wx-alert--ok">✓ 已通过 <code>asyncio.to_thread()</code> 将同步耗时操作卸载到线程池，Event Loop 保持低延迟响应（&lt;15ms），并发吞吐按 Semaphore(${st.semK}) 线性扩展！</div>`
        : `<div class="wx-alert wx-alert--info">ℹ 纯非阻塞 <code>await</code> 模式：单线程高效多路复用 I/O，Loop Lag 稳定在个位数毫秒，<code>Semaphore(${st.semK})</code> 负责保护下游服务防止雪崩。</div>`;
  }

  container.querySelectorAll('[data-el-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.mode = btn.dataset.elMode;
      st.blockedTicksLeft = 0;
      container.querySelectorAll('[data-el-mode]').forEach((b) => b.classList.toggle('is-active', b.dataset.elMode === st.mode));
      render();
    });
  });

  container.querySelector('[data-el-in="semK"]').addEventListener('input', (e) => {
    st.semK = Number(e.target.value);
    render();
  });
  container.querySelector('[data-el-in="rate"]').addEventListener('input', (e) => {
    st.arrivalRate = Number(e.target.value);
    render();
  });

  container.querySelectorAll('[data-el-act]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const a = btn.dataset.elAct;
      if (a === 'toggle') {
        st.running = !st.running;
        btn.classList.toggle('is-active', st.running);
        btn.textContent = st.running ? '⏸ 暂停仿真' : '▶ 继续仿真';
        if (st.running && !timer) timer = setInterval(stepSim, 180);
        if (!st.running && timer) {
          clearInterval(timer);
          timer = null;
        }
      } else if (a === 'burst') {
        for (let i = 0; i < 10; i += 1) {
          if (st.waiting.length < 36) st.waiting.push({ id: st.nextId++, enqueuedAt: st.tick });
        }
        render();
      } else if (a === 'reset') {
        st.waiting = [];
        st.active = [];
        st.completed = 0;
        st.blockedTicksLeft = 0;
        st.lagHistory = Array(36).fill(2);
        st.completedWindow = [];
        render();
      }
    });
  });

  render();
  timer = setInterval(stepSim, 180);
}

/* ============================================================================
 * 5. CPU Cache Line (64B) 8x8 Matrix & False Sharing MESI Simulator
 * ========================================================================== */
function mountCpuCacheLineSim(container, meta) {
  const N = 8; // 8x8 float64 => 1 row (8 * 8B = 64B) = 1 Cache Line!
  const L1_SLOTS = 4; // 4-line LRU cache

  function buildOrder(mode) {
    const seq = [];
    if (mode === 'row') {
      for (let r = 0; r < N; r += 1) for (let c = 0; c < N; c += 1) seq.push([r, c]);
    } else if (mode === 'col') {
      for (let c = 0; c < N; c += 1) for (let r = 0; r < N; r += 1) seq.push([r, c]);
    } else {
      // 4x4 tiled column-major scan: fits 4 rows in 4-slot L1 cache!
      for (let br = 0; br < N; br += 4) {
        for (let bc = 0; bc < N; bc += 4) {
          for (let c = bc; c < bc + 4; c += 1) {
            for (let r = br; r < br + 4; r += 1) seq.push([r, c]);
          }
        }
      }
    }
    return seq;
  }

  const st = {
    view: 'matrix', // 'matrix' | 'false-sharing'
    mode: 'row', // 'row' | 'col' | 'tiled'
    stepIdx: 0,
    order: buildOrder('row'),
    lru: [], // array of cache line IDs (row indices 0..7), end = MRU
    hits: 0,
    misses: 0,
    lastHit: null,
    lastCell: null,
    visited: new Set(),
    autoRunning: false,
    // False sharing MESI state
    padded: false,
    c0State: 'I',
    c1State: 'I',
    bounces: 0,
    fsWrites: 0,
    fsCycles: 0,
    lastCore: null,
  };

  let timer = null;

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · CPU 64B CACHE LINE & MESI COHERENCE</span>
          <h3 class="widget-title">${esc(meta.title || '64B Cache Line 矩阵局部性与 False Sharing 模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '对比 8×8 float64 矩阵 Row-Major / Col-Major / 4×4 Tiled 缓存命中率，或切换双核 False Sharing 伪共享乒乓效应')}</p>
        </div>
        <div class="wx-tabs" data-cc-views>
          <button type="button" class="wx-tab is-active" data-cc-view="matrix">① 8×8 Cache Line 遍历</button>
          <button type="button" class="wx-tab" data-cc-view="false-sharing">② 双核 False Sharing (MESI)</button>
        </div>
      </div>

      <div data-cc-body></div>
    </div>
  `;

  function stopAuto() {
    st.autoRunning = false;
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  function resetMatrix(newMode = st.mode) {
    stopAuto();
    st.mode = newMode;
    st.order = buildOrder(newMode);
    st.stepIdx = 0;
    st.lru = [];
    st.hits = 0;
    st.misses = 0;
    st.lastHit = null;
    st.lastCell = null;
    st.visited = new Set();
  }

  function accessCell(r, c) {
    const lineId = r; // each row of 8 float64s = 64B cache line
    const idx = st.lru.indexOf(lineId);
    if (idx >= 0) {
      st.lru.splice(idx, 1);
      st.lru.push(lineId);
      st.hits += 1;
      st.lastHit = true;
    } else {
      if (st.lru.length >= L1_SLOTS) st.lru.shift();
      st.lru.push(lineId);
      st.misses += 1;
      st.lastHit = false;
    }
    st.lastCell = [r, c];
    st.visited.add(`${r},${c}`);
  }

  function stepMatrix(count = 1) {
    for (let i = 0; i < count; i += 1) {
      if (st.stepIdx >= st.order.length) {
        stopAuto();
        break;
      }
      const [r, c] = st.order[st.stepIdx];
      st.stepIdx += 1;
      accessCell(r, c);
    }
  }

  function doFsWrite(core) {
    st.fsWrites += 1;
    st.lastCore = core;
    if (st.padded) {
      // Independent 64B cache lines: both stay Modified with zero invalidations!
      if (core === 0) st.c0State = 'M';
      else st.c1State = 'M';
      st.fsCycles += 4;
    } else {
      // Shared 64B cache line: RFO invalidates the other core!
      if (core === 0) {
        if (st.c1State === 'M') {
          st.bounces += 1;
          st.fsCycles += 65;
        } else {
          st.fsCycles += 12;
        }
        st.c0State = 'M';
        st.c1State = 'I';
      } else {
        if (st.c0State === 'M') {
          st.bounces += 1;
          st.fsCycles += 65;
        } else {
          st.fsCycles += 12;
        }
        st.c1State = 'M';
        st.c0State = 'I';
      }
    }
  }

  function render() {
    container.querySelectorAll('[data-cc-view]').forEach((b) => b.classList.toggle('is-active', b.dataset.ccView === st.view));
    const body = container.querySelector('[data-cc-body]');

    if (st.view === 'matrix') {
      const total = st.hits + st.misses;
      const hitRate = total ? ((st.hits / total) * 100).toFixed(1) : '0.0';
      const memBytes = st.misses * 64;

      let cellsHtml = '<div class="wx-cache-rowlbl">Line</div>';
      for (let c = 0; c < N; c += 1) cellsHtml += `<div class="wx-cache-rowlbl">C${c}</div>`;
      for (let r = 0; r < N; r += 1) {
        const isCached = st.lru.includes(r);
        cellsHtml += `<div class="wx-cache-rowlbl" style="color:${isCached ? 'var(--mastered)' : 'var(--ink-muted)'}">CL${r}</div>`;
        for (let c = 0; c < N; c += 1) {
          const isCur = st.lastCell && st.lastCell[0] === r && st.lastCell[1] === c;
          const cls = [
            'wx-cache-cell',
            isCached ? 'is-cached' : '',
            st.visited.has(`${r},${c}`) ? 'is-visited' : '',
            isCur ? (st.lastHit ? 'is-current-hit' : 'is-current-miss') : '',
          ]
            .filter(Boolean)
            .join(' ');
          cellsHtml += `<button type="button" class="${cls}" data-cc-cell="${r},${c}" title="A[${r}][${c}] 位于 64B Cache Line CL${r} (偏移 ${c * 8}B)">${r},${c}</button>`;
        }
      }

      const slotHtml = Array.from({ length: L1_SLOTS }, (_, i) => {
        const line = st.lru[i];
        const isMru = line !== undefined && i === st.lru.length - 1;
        return `<div class="wx-cache-slot ${isMru ? 'is-hot' : ''}">Slot ${i}: ${line !== undefined ? `CL${line}${isMru ? ' (MRU)' : ''}` : 'EMPTY'}</div>`;
      }).join('');

      body.innerHTML = `
        <div class="widget-grid widget-grid--2">
          <div class="widget-controls">
            <div class="widget-presets">
              <button type="button" class="widget-chip ${st.mode === 'row' ? 'is-active' : ''}" data-cc-mode="row">Row-Major 行优先</button>
              <button type="button" class="widget-chip ${st.mode === 'col' ? 'is-active' : ''}" data-cc-mode="col">Col-Major 列优先</button>
              <button type="button" class="widget-chip ${st.mode === 'tiled' ? 'is-active' : ''}" data-cc-mode="tiled">4×4 Tiled 分块列扫</button>
            </div>
            <div class="wx-row">
              <button type="button" class="widget-chip is-active" data-cc-act="step1">▶ +1 访问</button>
              <button type="button" class="widget-chip" data-cc-act="step8">⏩ +8 访问</button>
              <button type="button" class="widget-chip" data-cc-act="auto">${st.autoRunning ? '⏸ 暂停' : '▶ 自动运行'}</button>
              <button type="button" class="widget-chip" data-cc-act="finish">⏭ 跑完 64 次</button>
              <button type="button" class="widget-chip" data-cc-act="reset">↺ 重置</button>
            </div>

            <div>
              <div class="widget-subhead">4-Slot LRU L1 Cache 状态（每条 Cache Line = 64B = 1 整行 8 个 float64）</div>
              <div class="wx-cache-slots">${slotHtml}</div>
            </div>

            <div class="widget-kpi-grid">
              <div class="widget-kpi"><span>已访问进度</span><strong>${st.stepIdx} / 64</strong></div>
              <div class="widget-kpi"><span>Cache 命中率</span><strong style="color:${Number(hitRate) >= 70 ? 'var(--mastered)' : 'var(--danger)'}">${hitRate}%</strong></div>
              <div class="widget-kpi"><span>L1 Hit / Miss 次数</span><strong>${st.hits} Hit / ${st.misses} Miss</strong></div>
              <div class="widget-kpi"><span>DRAM 拉取总流量</span><strong>${memBytes} Bytes (${st.misses} 行)</strong></div>
            </div>

            <div class="widget-note">
              ${
                st.mode === 'col'
                  ? '⚠ 列优先跨步 64B 跳跃访问 8 行，超过 4-Slot L1 容量导致每一行都在下一次复用前被 LRU 逐出（0% 复用率，DRAM 流量暴涨 8×）！'
                  : st.mode === 'tiled'
                  ? '✓ 4×4 分块（Loop Tiling）把工作集压缩进 4 条 Cache Line 内：即使块内按列扫，CL0..CL3 常驻 L1，总 Miss 从 64 次骤降至 8 次（87.5% 命中率）！'
                  : '✓ 行优先顺着 64B Cache Line 连续读取：每行仅首次访问 Miss，同 Line 其余 7 个元素全部 L1 Hit（87.5% 命中率）。'
              }
            </div>
          </div>

          <div class="wx-panel">
            <div class="widget-subhead">8×8 矩阵内存视图（绿底=常驻 L1 · 绿高亮=Hit · 红高亮=Miss · 点击任意格手动探测）</div>
            <div class="wx-cache-grid">${cellsHtml}</div>
          </div>
        </div>
      `;

      body.querySelectorAll('[data-cc-mode]').forEach((b) => {
        b.addEventListener('click', () => {
          resetMatrix(b.dataset.ccMode);
          render();
        });
      });
      body.querySelectorAll('[data-cc-act]').forEach((b) => {
        b.addEventListener('click', () => {
          const a = b.dataset.ccAct;
          if (a === 'step1') {
            stopAuto();
            stepMatrix(1);
          } else if (a === 'step8') {
            stopAuto();
            stepMatrix(8);
          } else if (a === 'finish') {
            stopAuto();
            stepMatrix(64);
          } else if (a === 'reset') {
            resetMatrix(st.mode);
          } else if (a === 'auto') {
            if (st.autoRunning) {
              stopAuto();
            } else {
              if (st.stepIdx >= 64) resetMatrix(st.mode);
              st.autoRunning = true;
              timer = setInterval(() => {
                if (!container.isConnected) {
                  stopAuto();
                  return;
                }
                stepMatrix(1);
                render();
              }, 110);
            }
          }
          render();
        });
      });
      body.querySelectorAll('[data-cc-cell]').forEach((btn) => {
        btn.addEventListener('click', () => {
          stopAuto();
          const [r, c] = btn.dataset.ccCell.split(',').map(Number);
          accessCell(r, c);
          render();
        });
      });
    } else {
      // False Sharing MESI view
      const avgCycles = st.fsWrites ? (st.fsCycles / st.fsWrites).toFixed(1) : '0.0';
      const stateColor = (s) => (s === 'M' ? 'var(--mastered)' : 'var(--danger)');
      const pingPong = !st.padded && st.bounces > 0;

      body.innerHTML = `
        <div class="widget-grid widget-grid--2">
          <div class="widget-controls">
            <label class="widget-toggle wx-panel">
              <input type="checkbox" data-cc-pad ${st.padded ? 'checked' : ''} />
              <span><strong>启用 <code>alignas(64)</code> 填充对齐</strong>（将 Core 0 / Core 1 计数器隔离到不同 64B Cache Line）</span>
            </label>

            <div class="wx-row">
              <button type="button" class="widget-chip is-active" data-cc-fs="c0">Core 0 写 counter[0]++</button>
              <button type="button" class="widget-chip is-active" data-cc-fs="c1">Core 1 写 counter[1]++</button>
              <button type="button" class="widget-chip" data-cc-fs="alt">⚡ 双核交替写 10 次</button>
              <button type="button" class="widget-chip" data-cc-fs="reset">↺ 重置</button>
            </div>

            <div class="widget-kpi-grid">
              <div class="widget-kpi"><span>累计写入次数</span><strong>${st.fsWrites} ops</strong></div>
              <div class="widget-kpi"><span>MESI 无效化乒乓次数</span><strong style="color:${st.bounces > 0 ? 'var(--danger)' : 'var(--mastered)'}">${st.bounces} Bounces</strong></div>
              <div class="widget-kpi"><span>平均写延迟</span><strong style="color:${Number(avgCycles) > 20 ? 'var(--danger)' : 'var(--mastered)'}">${avgCycles} cycles</strong></div>
              <div class="widget-kpi"><span>内存布局</span><strong>${st.padded ? 'CL0 (0B) & CL1 (64B)' : '共享 CL0 (0B & 8B)'}</strong></div>
            </div>

            <div class="wx-alert ${st.padded ? 'wx-alert--ok' : 'wx-alert--danger'}">
              ${
                st.padded
                  ? '✓ 无伪共享！两个核心各自持有独立 64B Cache Line 的 Modified 权限，每次写入仅需 ~4 cycles（L1 本地命中），零跨核失效流量。'
                  : '💥 False Sharing 伪共享！虽然 Core 0 只写 counter[0]、Core 1 只写 counter[1]（逻辑独立），但硬件一致性协议以 64B 为粒度：每次切换核心写入都触发 RFO 无效化另一核整行（M→I 乒乓），延迟飙升 16×！'
              }
            </div>
          </div>

          <div class="wx-svg-box">
            <svg class="wx-svg" viewBox="0 0 460 225" xmlns="http://www.w3.org/2000/svg">
              <!-- Core 0 -->
              <rect x="20" y="18" width="165" height="92" rx="11" fill="var(--surface-subtle)" stroke="${st.lastCore === 0 ? 'var(--accent)' : 'var(--border-strong)'}" stroke-width="2" />
              <text x="102" y="40" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ink)" font-family="var(--mono)">CPU Core 0 · L1d</text>
              <rect x="34" y="52" width="137" height="44" rx="7" fill="var(--surface)" stroke="${stateColor(st.c0State)}" stroke-width="1.6" />
              <text x="102" y="70" text-anchor="middle" font-size="11" fill="var(--ink-secondary)" font-family="var(--mono)">${st.padded ? 'CL0: [cnt0 | pad...]' : 'CL0: [cnt0 | cnt1 | ...]'}</text>
              <text x="102" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="${stateColor(st.c0State)}" font-family="var(--mono)">MESI: ${st.c0State === 'M' ? 'Modified (M)' : 'Invalid (I)'}</text>

              <!-- Core 1 -->
              <rect x="275" y="18" width="165" height="92" rx="11" fill="var(--surface-subtle)" stroke="${st.lastCore === 1 ? 'var(--accent)' : 'var(--border-strong)'}" stroke-width="2" />
              <text x="357" y="40" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ink)" font-family="var(--mono)">CPU Core 1 · L1d</text>
              <rect x="289" y="52" width="137" height="44" rx="7" fill="var(--surface)" stroke="${stateColor(st.c1State)}" stroke-width="1.6" />
              <text x="357" y="70" text-anchor="middle" font-size="11" fill="var(--ink-secondary)" font-family="var(--mono)">${st.padded ? 'CL1: [cnt1 | pad...]' : 'CL0: [cnt0 | cnt1 | ...]'}</text>
              <text x="357" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="${stateColor(st.c1State)}" font-family="var(--mono)">MESI: ${st.c1State === 'M' ? 'Modified (M)' : 'Invalid (I)'}</text>

              <!-- Coherence Interconnect -->
              <rect x="60" y="154" width="340" height="48" rx="10" fill="${pingPong ? 'var(--danger-bg)' : 'var(--surface-subtle)'}" stroke="${pingPong ? 'var(--danger)' : 'var(--border-strong)'}" stroke-width="1.6" />
              <text x="230" y="176" text-anchor="middle" font-size="12" font-weight="700" fill="${pingPong ? 'var(--danger)' : 'var(--ink)'}" font-family="var(--mono)">${
                st.padded ? 'L3 / Mesh 互连总线（无跨核失效流量）' : pingPong ? `⚡ RFO Invalidate 乒乓风暴 (${st.bounces} 次驱逐!)` : 'L3 / Mesh 一致性互连（点击交替写入触发）'
              }</text>
              <text x="230" y="193" text-anchor="middle" font-size="10.5" fill="var(--ink-muted)" font-family="var(--mono)">64-Byte Cache Line Coherence Protocol (MESI)</text>

              <line x1="102" y1="110" x2="140" y2="154" stroke="${pingPong ? 'var(--danger)' : 'var(--border-strong)'}" stroke-width="2" stroke-dasharray="${pingPong ? '5 3' : ''}" />
              <line x1="357" y1="110" x2="320" y2="154" stroke="${pingPong ? 'var(--danger)' : 'var(--border-strong)'}" stroke-width="2" stroke-dasharray="${pingPong ? '5 3' : ''}" />
            </svg>
          </div>
        </div>
      `;

      body.querySelector('[data-cc-pad]').addEventListener('change', (e) => {
        st.padded = e.target.checked;
        st.c0State = 'I';
        st.c1State = 'I';
        st.bounces = 0;
        st.fsWrites = 0;
        st.fsCycles = 0;
        st.lastCore = null;
        render();
      });
      body.querySelectorAll('[data-cc-fs]').forEach((b) => {
        b.addEventListener('click', () => {
          const a = b.dataset.ccFs;
          if (a === 'c0') doFsWrite(0);
          else if (a === 'c1') doFsWrite(1);
          else if (a === 'alt') {
            for (let i = 0; i < 10; i += 1) doFsWrite(i % 2);
          } else if (a === 'reset') {
            st.c0State = 'I';
            st.c1State = 'I';
            st.bounces = 0;
            st.fsWrites = 0;
            st.fsCycles = 0;
            st.lastCore = null;
          }
          render();
        });
      });
    }
  }

  container.querySelectorAll('[data-cc-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      stopAuto();
      st.view = btn.dataset.ccView;
      render();
    });
  });

  render();
}

/* ============================================================================
 * 6. Virtual Memory MMU (Page Table + TLB) & cgroups v2 Sandbox Simulator
 * ========================================================================== */
function mountVirtualMemMmuSim(container, meta) {
  const ADDR_PRESETS = [
    { hex: '0x2A10', note: 'VPN 2 (已在页表)' },
    { hex: '0x2B44', note: 'VPN 2 (再次访问→TLB Hit!)' },
    { hex: '0x5018', note: 'VPN 5 (未映射→Page Fault!)' },
    { hex: '0x9FF0', note: 'VPN 9 (已在页表)' },
    { hex: '0xC100', note: 'VPN C (未映射→Page Fault!)' },
    { hex: '0x3120', note: 'VPN 3 (已在页表)' },
  ];

  function initPageTable() {
    // 16 virtual pages (4-bit VPN), initial 5 valid mappings -> PFNs 0..4
    const pt = Array.from({ length: 16 }, (_, vpn) => ({ vpn, valid: false, pfn: null }));
    [
      [0, 0],
      [2, 1],
      [3, 2],
      [7, 3],
      [9, 4],
    ].forEach(([v, p]) => {
      pt[v].valid = true;
      pt[v].pfn = p;
    });
    return pt;
  }

  const st = {
    pt: initPageTable(),
    nextPfn: 5,
    tlb: [], // up to 4 entries: { vpn, pfn }, LRU at index 0
    lastLookup: null,
    tlbHits: 0,
    tlbMisses: 0,
    pageFaults: 0,
    // cgroups v2 state
    memLimitMb: 512,
    memUsedMb: 128,
    pidsLimit: 12,
    pidsUsed: 3,
    cgroupStatus: 'RUNNING', // 'RUNNING' | 'OOM_137' | 'EAGAIN'
    cgroupMsg: '容器健康运行中：memory.current 与 pids.current 均在 cgroups v2 配额内。',
  };

  function translate(addrNum) {
    const addr = addrNum & 0xffff;
    const vpn = (addr >>> 12) & 0xf;
    const offset = addr & 0xfff;
    const tlbIdx = st.tlb.findIndex((e) => e.vpn === vpn);
    let outcome = '';
    let latencyNs = 1;
    let pfn = null;

    if (tlbIdx >= 0) {
      const entry = st.tlb.splice(tlbIdx, 1)[0];
      st.tlb.push(entry);
      pfn = entry.pfn;
      st.tlbHits += 1;
      outcome = 'TLB_HIT';
      latencyNs = 1;
    } else {
      st.tlbMisses += 1;
      const pte = st.pt[vpn];
      if (pte.valid) {
        pfn = pte.pfn;
        outcome = 'PT_WALK';
        latencyNs = 25;
      } else {
        // Page Fault: allocate physical frame
        pfn = st.nextPfn;
        st.nextPfn = (st.nextPfn + 1) % 16;
        pte.valid = true;
        pte.pfn = pfn;
        st.pageFaults += 1;
        outcome = 'PAGE_FAULT';
        latencyNs = 50000;
      }
      if (st.tlb.length >= 4) st.tlb.shift();
      st.tlb.push({ vpn, pfn });
    }

    const physAddr = ((pfn & 0xf) << 12) | offset;
    st.lastLookup = { addr, vpn, offset, pfn, physAddr, outcome, latencyNs };
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · MMU PAGE TABLE, TLB & CGROUPS V2</span>
          <h3 class="widget-title">${esc(meta.title || '虚拟内存 MMU 地址翻译与 cgroups v2 沙箱限流模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '点击虚拟地址观察 VPN/Offset 切分、TLB 命中、缺页中断分配；右侧演练 cgroups v2 触顶触发 Exit 137 / EAGAIN')}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip" data-vm-act="flush-tlb">🧹 Flush TLB (上下文切换)</button>
          <button type="button" class="widget-chip" data-vm-act="reset-all">↺ 全部重置</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="wx-panel wx-stack">
          <div class="widget-subhead">① MMU 虚拟地址翻译（16-bit VA = 4b VPN + 12b 4KB Offset）</div>
          <div class="widget-presets">
            ${ADDR_PRESETS.map((p) => `<button type="button" class="widget-chip widget-chip--sm" data-vm-addr="${p.hex}" title="${esc(p.note)}">${p.hex}</button>`).join('')}
          </div>
          <div class="wx-row">
            <input type="text" class="wx-input wx-input--sm" data-vm-hex value="0x2A10" placeholder="0x2A10" />
            <button type="button" class="widget-chip is-active" data-vm-act="go">翻译 VA → PA</button>
          </div>
          <div data-vm-trace></div>
          <div class="widget-kpi-grid" data-vm-kpis></div>
          <div>
            <div class="widget-subhead">4-Entry LRU TLB 缓存（命中仅 1 ns）</div>
            <div class="wx-cache-slots" data-vm-tlb></div>
          </div>
        </div>

        <div class="wx-panel wx-stack">
          <div class="widget-subhead">② Agent 沙箱 Linux cgroups v2 资源隔离（OOM 137 & Fork Bomb 防护）</div>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>memory.max 内存上限</span><strong data-vm-out="memMax">512 MB</strong></div>
            <input type="range" min="256" max="1024" step="64" value="${st.memLimitMb}" data-vm-in="memMax" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>pids.max 进程/线程上限</span><strong data-vm-out="pidsMax">12 PIDs</strong></div>
            <input type="range" min="4" max="32" step="2" value="${st.pidsLimit}" data-vm-in="pidsMax" />
          </label>

          <div class="wx-row">
            <button type="button" class="widget-chip" data-vm-cg="alloc64">+64MB 分配</button>
            <button type="button" class="widget-chip" data-vm-cg="alloc256">+256MB 大张量</button>
            <button type="button" class="widget-chip" data-vm-cg="fork1">fork() +1 PID</button>
            <button type="button" class="widget-chip" data-vm-cg="bomb">💣 Fork Bomb (+12)</button>
            <button type="button" class="widget-chip" data-vm-cg="reset">♻ 重启容器</button>
          </div>

          <div data-vm-gauges class="wx-stack"></div>
          <div data-vm-cg-alert></div>
        </div>
      </div>
    </div>
  `;

  function render() {
    const lk = st.lastLookup;
    const hex4 = (v) => `0x${v.toString(16).toUpperCase().padStart(4, '0')}`;

    if (lk) {
      const badgeCls = lk.outcome === 'TLB_HIT' ? 'wx-badge--ok' : lk.outcome === 'PT_WALK' ? 'wx-badge--warn' : 'wx-badge--danger';
      const outcomeTxt =
        lk.outcome === 'TLB_HIT'
          ? 'TLB HIT (1 ns)'
          : lk.outcome === 'PT_WALK'
          ? 'TLB MISS → Page Table Walk (25 ns)'
          : 'PAGE FAULT → 内核分配物理帧 + 写回页表 (50,000 ns)';
      container.querySelector('[data-vm-trace]').innerHTML = `
        <div class="wx-stack" style="gap:6px">
          <div class="wx-vaddr-split">
            <div class="wx-vaddr-vpn">VPN = 0x${lk.vpn.toString(16).toUpperCase()} (${lk.vpn.toString(2).padStart(4, '0')}b)</div>
            <div class="wx-vaddr-off">Page Offset = 0x${lk.offset.toString(16).toUpperCase().padStart(3, '0')} (不变)</div>
          </div>
          <div class="wx-row wx-row--between">
            <span class="wx-badge ${badgeCls}">${outcomeTxt}</span>
            <span style="font-family:var(--mono);font-size:12.5px">PA = <strong>${hex4(lk.physAddr)}</strong> (PFN 0x${lk.pfn.toString(16).toUpperCase()})</span>
          </div>
        </div>
      `;
    }

    const total = st.tlbHits + st.tlbMisses;
    const hitPct = total ? ((st.tlbHits / total) * 100).toFixed(0) : '0';
    container.querySelector('[data-vm-kpis]').innerHTML = `
      <div class="widget-kpi"><span>TLB 命中率</span><strong style="color:var(--mastered)">${hitPct}% (${st.tlbHits}/${total})</strong></div>
      <div class="widget-kpi"><span>累计缺页中断 (Page Fault)</span><strong style="color:${st.pageFaults > 0 ? 'var(--learning)' : 'var(--ink)'}">${st.pageFaults} 次</strong></div>
    `;

    container.querySelector('[data-vm-tlb]').innerHTML = Array.from({ length: 4 }, (_, i) => {
      const e = st.tlb[i];
      const hot = e && lk && lk.vpn === e.vpn;
      return `<div class="wx-cache-slot ${hot ? 'is-hot' : ''}">${e ? `V:${e.vpn.toString(16).toUpperCase()}→P:${e.pfn.toString(16).toUpperCase()}` : 'EMPTY'}</div>`;
    }).join('');

    // cgroups v2
    container.querySelector('[data-vm-out="memMax"]').textContent = `${st.memLimitMb} MB`;
    container.querySelector('[data-vm-out="pidsMax"]').textContent = `${st.pidsLimit} PIDs`;

    const memPct = clamp((st.memUsedMb / st.memLimitMb) * 100, 0, 100);
    const pidPct = clamp((st.pidsUsed / st.pidsLimit) * 100, 0, 100);
    const memCls = st.cgroupStatus === 'OOM_137' || memPct >= 95 ? 'is-danger' : memPct >= 75 ? 'is-warn' : '';
    const pidCls = st.cgroupStatus === 'EAGAIN' || pidPct >= 95 ? 'is-danger' : pidPct >= 75 ? 'is-warn' : '';

    container.querySelector('[data-vm-gauges]').innerHTML = `
      <div class="wx-gauge">
        <div class="wx-row wx-row--between" style="font-size:12px;font-family:var(--mono)">
          <span>memory.current / memory.max</span>
          <strong>${st.memUsedMb} / ${st.memLimitMb} MB (${Math.round(memPct)}%)</strong>
        </div>
        <div class="wx-gauge__bar"><div class="wx-gauge__fill ${memCls}" style="width:${memPct}%"></div></div>
      </div>
      <div class="wx-gauge">
        <div class="wx-row wx-row--between" style="font-size:12px;font-family:var(--mono)">
          <span>pids.current / pids.max</span>
          <strong>${st.pidsUsed} / ${st.pidsLimit} PIDs (${Math.round(pidPct)}%)</strong>
        </div>
        <div class="wx-gauge__bar"><div class="wx-gauge__fill ${pidCls}" style="width:${pidPct}%"></div></div>
      </div>
    `;

    const cgCls = st.cgroupStatus === 'RUNNING' ? 'wx-alert--ok' : 'wx-alert--danger';
    container.querySelector('[data-vm-cg-alert]').innerHTML = `<div class="wx-alert ${cgCls}">${esc(st.cgroupMsg)}</div>`;
  }

  container.querySelectorAll('[data-vm-addr]').forEach((b) => {
    b.addEventListener('click', () => {
      const hex = b.dataset.vmAddr;
      container.querySelector('[data-vm-hex]').value = hex;
      translate(parseInt(hex, 16));
      render();
    });
  });

  container.querySelectorAll('[data-vm-act]').forEach((b) => {
    b.addEventListener('click', () => {
      const a = b.dataset.vmAct;
      if (a === 'go') {
        const raw = container.querySelector('[data-vm-hex]').value.trim();
        const val = Number.parseInt(raw, 16);
        if (!Number.isNaN(val)) translate(val);
      } else if (a === 'flush-tlb') {
        st.tlb = [];
      } else if (a === 'reset-all') {
        st.pt = initPageTable();
        st.nextPfn = 5;
        st.tlb = [];
        st.tlbHits = 0;
        st.tlbMisses = 0;
        st.pageFaults = 0;
        translate(0x2a10);
      }
      render();
    });
  });

  container.querySelector('[data-vm-in="memMax"]').addEventListener('input', (e) => {
    st.memLimitMb = Number(e.target.value);
    if (st.memUsedMb > st.memLimitMb) {
      st.cgroupStatus = 'OOM_137';
      st.cgroupMsg = '💥 内核 OOM Killer 触发 SIGKILL (Exit Code 137)：memory.current 突破 memory.max，恶意/泄露代码沙箱已被强杀！';
    }
    render();
  });
  container.querySelector('[data-vm-in="pidsMax"]').addEventListener('input', (e) => {
    st.pidsLimit = Number(e.target.value);
    render();
  });

  container.querySelectorAll('[data-vm-cg]').forEach((b) => {
    b.addEventListener('click', () => {
      const a = b.dataset.vmCg;
      if (a === 'reset') {
        st.memUsedMb = 128;
        st.pidsUsed = 3;
        st.cgroupStatus = 'RUNNING';
        st.cgroupMsg = '容器已重启并清空 cgroup 计数：memory.current = 128MB, pids.current = 3。';
        render();
        return;
      }
      if (st.cgroupStatus === 'OOM_137') {
        st.cgroupMsg = '容器已因 Exit Code 137 终止，请先点击「♻ 重启容器」。';
        render();
        return;
      }
      if (a === 'alloc64' || a === 'alloc256') {
        const delta = a === 'alloc64' ? 64 : 256;
        if (st.memUsedMb + delta > st.memLimitMb) {
          st.memUsedMb = st.memLimitMb;
          st.cgroupStatus = 'OOM_137';
          st.cgroupMsg = `💥 OOM Killer 触发 SIGKILL → Exit Code 137！尝试分配 +${delta}MB 超出 memory.max (${st.memLimitMb}MB)，宿主机安全未受影响。`;
        } else {
          st.memUsedMb += delta;
          st.cgroupStatus = 'RUNNING';
          st.cgroupMsg = `✓ 成功分配 +${delta}MB（当前 ${st.memUsedMb}/${st.memLimitMb} MB）。`;
        }
      } else if (a === 'fork1' || a === 'bomb') {
        const delta = a === 'fork1' ? 1 : 12;
        if (st.pidsUsed + delta > st.pidsLimit) {
          st.pidsUsed = st.pidsLimit;
          st.cgroupStatus = 'EAGAIN';
          st.cgroupMsg = `🛑 fork() 失败返回 EAGAIN (Resource temporarily unavailable)！pids.max=${st.pidsLimit} 成功拦截 Fork Bomb，保护宿主机 PID 表不被打满！`;
        } else {
          st.pidsUsed += delta;
          st.cgroupStatus = 'RUNNING';
          st.cgroupMsg = `✓ fork() 创建 +${delta} 个进程（当前 ${st.pidsUsed}/${st.pidsLimit} PIDs）。`;
        }
      }
      render();
    });
  });

  translate(0x2a10);
  render();
}

/* ============================================================================
 * 7. TorchDynamo FX Graph Builder & Triton Kernel Fusion Simulator
 * ========================================================================== */
function mountTorchCompileGraphSim(container, meta) {
  const OPS = [
    { id: 'add1', code: 'x = x + bias', kind: 'op', ioReads: 2, ioWrites: 1, extraIn: 1, enabled: true, desc: 'Elementwise Add' },
    { id: 'mul1', code: 'x = x * scale', kind: 'op', ioReads: 2, ioWrites: 1, extraIn: 1, enabled: true, desc: 'Elementwise Mul' },
    { id: 'print', code: 'print("debug:", x.shape)', kind: 'break', syncUs: 120, enabled: true, desc: 'Python 副作用 → Graph Break!' },
    { id: 'gelu', code: 'x = F.gelu(x)', kind: 'op', ioReads: 1, ioWrites: 1, extraIn: 0, enabled: true, desc: 'Unary Activation' },
    { id: 'item', code: 'if x.sum().item() > 0:', kind: 'break', syncUs: 850, enabled: false, desc: '.item() 强制 CPU-GPU 同步 + Graph Break!' },
    { id: 'gate', code: 'x = x * gate', kind: 'op', ioReads: 2, ioWrites: 1, extraIn: 1, enabled: true, desc: 'Elementwise Gate' },
    { id: 'sig', code: 'x = torch.sigmoid(x)', kind: 'op', ioReads: 1, ioWrites: 1, extraIn: 0, enabled: true, desc: 'Unary Sigmoid' },
    { id: 'skip', code: 'x = x + residual', kind: 'op', ioReads: 2, ioWrites: 1, extraIn: 1, enabled: true, desc: 'Residual Add' },
  ];

  const st = {
    ops: OPS.map((o) => ({ ...o })),
    tensorMb: 64,
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · TORCHDYNAMO FX & TRITON FUSION</span>
          <h3 class="widget-title">${esc(meta.title || 'torch.compile FX 算子融合与 Graph Break 诊断器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '开关 print() 与 .item() 陷阱，观察 TorchDynamo 子图分裂、Triton 融合 Kernel 数与 HBM 读写流量倍率变化')}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip" data-tc-preset="clean">✓ 无 Break 完美融合</button>
          <button type="button" class="widget-chip is-active" data-tc-preset="one">⚠ 含 print() 断图</button>
          <button type="button" class="widget-chip" data-tc-preset="sync">💥 含 .item() 同步卡顿</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="widget-controls">
          <label class="widget-slider">
            <div class="widget-slider__row"><span>单张量显存大小 (MB)</span><strong data-tc-out="mb">64 MB</strong></div>
            <input type="range" min="16" max="256" step="16" value="${st.tensorMb}" data-tc-in="mb" />
          </label>
          <div class="widget-subhead">点击勾选/取消算子，实时重构 Python → FX Graph</div>
          <div class="wx-op-list" data-tc-ops></div>
        </div>

        <div class="widget-viz">
          <div class="widget-subhead">Eager 逐算子发射 vs torch.compile (Inductor → Triton) 融合拓扑</div>
          <div class="wx-svg-box" data-tc-svg></div>
          <div class="widget-kpi-grid" data-tc-kpis></div>
          <div data-tc-alert></div>
        </div>
      </div>
    </div>
  `;

  function analyze() {
    const activeOps = st.ops.filter((o) => o.enabled);
    const subgraphs = [];
    let current = [];
    let breaks = 0;
    let syncUs = 0;
    let eagerKernels = 0;
    let eagerHbmMult = 0;

    for (const op of activeOps) {
      if (op.kind === 'break') {
        if (current.length) {
          subgraphs.push(current);
          current = [];
        }
        subgraphs.push([op]);
        breaks += 1;
        syncUs += op.syncUs;
      } else {
        current.push(op);
        eagerKernels += 1;
        eagerHbmMult += op.ioReads + op.ioWrites;
      }
    }
    if (current.length) subgraphs.push(current);

    let tritonKernels = 0;
    let fusedHbmMult = 0;
    for (const sg of subgraphs) {
      if (sg[0].kind === 'break') continue;
      tritonKernels += 1;
      // 1 read of x + each extra external tensor read + 1 final write of x!
      const extraReads = sg.reduce((a, o) => a + o.extraIn, 0);
      fusedHbmMult += 1 + extraReads + 1;
    }

    const eagerMb = eagerHbmMult * st.tensorMb;
    const fusedMb = fusedHbmMult * st.tensorMb;
    const reduction = fusedMb > 0 ? eagerMb / fusedMb : 1;
    return { subgraphs, breaks, syncUs, eagerKernels, tritonKernels, eagerMb, fusedMb, reduction };
  }

  function render() {
    container.querySelector('[data-tc-out="mb"]').textContent = `${st.tensorMb} MB`;
    const r = analyze();

    container.querySelector('[data-tc-ops]').innerHTML = st.ops
      .map(
        (o) => `
        <div class="wx-op-row ${o.kind === 'break' ? 'wx-op-row--break' : ''} ${o.enabled ? '' : 'is-off'}" data-tc-toggle="${o.id}">
          <div class="wx-row">
            <input type="checkbox" ${o.enabled ? 'checked' : ''} style="pointer-events:none" />
            <code class="wx-op-code">${esc(o.code)}</code>
          </div>
          <span class="wx-badge ${o.kind === 'break' ? 'wx-badge--danger' : 'wx-badge--accent'}">${esc(o.desc)}</span>
        </div>`
      )
      .join('');

    // Build SVG of fused subgraphs
    const blocks = r.subgraphs;
    const rowH = 38;
    const svgH = Math.max(150, 28 + blocks.length * (rowH + 10));
    let y = 18;
    const svgItems = blocks
      .map((sg, idx) => {
        const isBreak = sg[0].kind === 'break';
        const curY = y;
        y += rowH + 10;
        if (isBreak) {
          return `
            <g transform="translate(14, ${curY})">
              <rect width="432" height="${rowH}" rx="8" fill="var(--danger-bg)" stroke="var(--danger)" stroke-dasharray="5 3" stroke-width="1.6" />
              <text x="14" y="23" font-size="11.5" font-weight="700" fill="var(--danger)" font-family="var(--mono)">✂ GRAPH BREAK · ${esc(sg[0].code)} (+${sg[0].syncUs} µs 回退 Python)</text>
            </g>`;
        }
        const names = sg.map((x) => x.id).join(' → ');
        const extraReads = sg.reduce((a, o) => a + o.extraIn, 0);
        const sgHbm = (2 + extraReads) * st.tensorMb;
        return `
          <g transform="translate(14, ${curY})">
            <rect width="432" height="${rowH}" rx="9" fill="var(--mastered-bg)" stroke="var(--mastered)" stroke-width="1.6" />
            <text x="14" y="16" font-size="11" font-weight="700" fill="var(--mastered)" font-family="var(--mono)">Fused Triton Kernel #${idx + 1} (${sg.length} ops 融合成 1 次发射)</text>
            <text x="14" y="31" font-size="10.5" fill="var(--ink-secondary)" font-family="var(--mono)">${esc(names)} · HBM 流量 ${sgHbm} MB (寄存器内复用中间 x)</text>
          </g>`;
      })
      .join('');

    container.querySelector('[data-tc-svg]').innerHTML = `
      <svg class="wx-svg" viewBox="0 0 460 ${svgH}" xmlns="http://www.w3.org/2000/svg">
        ${svgItems || '<text x="230" y="75" text-anchor="middle" font-size="12" fill="var(--ink-muted)">请至少勾选 1 个算子</text>'}
      </svg>
    `;

    container.querySelector('[data-tc-kpis]').innerHTML = `
      <div class="widget-kpi"><span>CUDA Kernel 发射数</span><strong style="color:var(--mastered)">Eager ${r.eagerKernels} → Triton ${r.tritonKernels}</strong></div>
      <div class="widget-kpi"><span>Graph Breaks 分裂数</span><strong style="color:${r.breaks > 0 ? 'var(--danger)' : 'var(--mastered)'}">${r.breaks} 次</strong></div>
      <div class="widget-kpi"><span>总 HBM 读写流量</span><strong>${r.eagerMb} → ${r.fusedMb} MB</strong></div>
      <div class="widget-kpi"><span>HBM 带宽流量削减</span><strong style="color:var(--accent)">${r.reduction.toFixed(2)}× 节省</strong></div>
    `;

    container.querySelector('[data-tc-alert]').innerHTML =
      r.breaks === 0
        ? `<div class="wx-alert wx-alert--ok">✓ 零 Graph Break！全部 ${r.eagerKernels} 个算子被 Inductor 编译为 1 个单一 Triton Kernel，中间结果全程驻留 GPU 寄存器/SRAM，HBM 流量压缩 ${r.reduction.toFixed(2)}×（可配合 <code>fullgraph=True</code> 强校验）。</div>`
        : `<div class="wx-alert wx-alert--danger">⚠ 检测到 ${r.breaks} 处 Graph Break（额外引入 ~${r.syncUs} µs Python 回退/同步开销），图被切分为 ${r.tritonKernels} 个碎裂子图，子图边界被迫将中间张量落回 HBM 再重新读出！移除 <code>print()</code> / <code>.item()</code> 即可恢复全图融合。</div>`;

    container.querySelectorAll('[data-tc-toggle]').forEach((row) => {
      row.addEventListener('click', () => {
        const op = st.ops.find((x) => x.id === row.dataset.tcToggle);
        if (op) op.enabled = !op.enabled;
        render();
      });
    });
  }

  container.querySelector('[data-tc-in="mb"]').addEventListener('input', (e) => {
    st.tensorMb = Number(e.target.value);
    render();
  });

  container.querySelectorAll('[data-tc-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = btn.dataset.tcPreset;
      container.querySelectorAll('[data-tc-preset]').forEach((b) => b.classList.toggle('is-active', b.dataset.tcPreset === p));
      st.ops.forEach((o) => {
        if (o.kind === 'op') o.enabled = true;
        else if (p === 'clean') o.enabled = false;
        else if (p === 'one') o.enabled = o.id === 'print';
        else if (p === 'sync') o.enabled = true;
      });
      render();
    });
  });

  render();
}

/* ============================================================================
 * 8. FlashAttention Online Softmax Tiler (Q row vs K/V tiles j=0..3)
 * ========================================================================== */
function mountOnlineSoftmaxTiler(container, meta) {
  // 4 K/V tiles (j = 0..3), each tile has 4 tokens with scalar score s and value v
  const BASE_TILES = [
    { scores: [1.1, 0.4, 1.5, 0.8], vals: [0.2, 0.6, 0.9, 0.3] },
    { scores: [0.7, 2.2, 1.3, 0.5], vals: [0.5, 1.4, 0.8, 0.1] },
    { scores: [1.8, 1.0, 0.6, 1.4], vals: [1.1, 0.4, 0.2, 0.7] },
    { scores: [0.9, 1.2, 1.6, 0.7], vals: [0.3, 0.8, 2.5, 0.4] },
  ];

  const st = {
    tileIdx: 3, // processed up to tile j (0..3)
    spikeBoost: 5.0, // boosts tile 3 token 2 to dramatically showcase m_new rescaling!
    seqLenK: 32, // 32K tokens for SRAM vs HBM comparison
  };

  function runOnlineSoftmax() {
    const tiles = BASE_TILES.map((t, j) => ({
      scores: t.scores.map((s, idx) => (j === 3 && idx === 2 ? s + st.spikeBoost : s)),
      vals: t.vals,
    }));

    // Exact full-sequence reference Softmax
    const allS = tiles.flatMap((t) => t.scores);
    const allV = tiles.flatMap((t) => t.vals);
    const gMax = Math.max(...allS);
    const gExp = allS.map((s) => Math.exp(s - gMax));
    const gSum = gExp.reduce((a, b) => a + b, 0);
    const exactO = gExp.reduce((acc, e, i) => acc + (e / gSum) * allV[i], 0);

    // Online Softmax recurrence step by step
    let m = -Infinity;
    let l = 0;
    let o = 0;
    const history = [];
    for (let j = 0; j < 4; j += 1) {
      const mOld = m;
      const lOld = l;
      const oOld = o;
      const mTile = Math.max(...tiles[j].scores);
      const mNew = Math.max(mOld, mTile);
      const alpha = j === 0 ? 0 : Math.exp(mOld - mNew);
      const pTilde = tiles[j].scores.map((s) => Math.exp(s - mNew));
      const pSum = pTilde.reduce((a, b) => a + b, 0);
      const pvSum = pTilde.reduce((acc, p, i) => acc + p * tiles[j].vals[i], 0);
      const lNew = alpha * lOld + pSum;
      const oNew = (alpha * lOld * oOld + pvSum) / lNew;
      m = mNew;
      l = lNew;
      o = oNew;
      history.push({ j, scores: tiles[j].scores, mOld, mTile, mNew, alpha, pSum, lOld, lNew, oOld, oNew });
    }
    return { history, exactO, finalO: o, err: Math.abs(o - exactO) };
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · FLASHATTENTION ONLINE SOFTMAX</span>
          <h3 class="widget-title">${esc(meta.title || 'FlashAttention Online Softmax 分块重缩放步进器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '逐块扫描 K/V Tile j=0..3，观察极大值突变时 α = exp(m_old - m_new) 如何在线修正历史输出 O，彻底消除 O(N²) HBM 矩阵')}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip" data-fa-act="reset">↺ 回到 Tile 0</button>
          <button type="button" class="widget-chip is-active" data-fa-act="next">▶ 下一块 Tile (j++)</button>
          <button type="button" class="widget-chip" data-fa-act="all">⏭ 跑完 j=3</button>
        </div>
      </div>

      <div class="wx-stack">
        <div class="wx-tile-grid" data-fa-tiles></div>

        <div class="widget-grid widget-grid--2">
          <div class="widget-controls">
            <label class="widget-slider">
              <div class="widget-slider__row"><span>Tile 3 注入极大值峰值 (+Outlier)</span><strong data-fa-out="spike">+5.0</strong></div>
              <input type="range" min="0" max="8" step="0.5" value="${st.spikeBoost}" data-fa-in="spike" />
            </label>

            <div class="wx-math-box" data-fa-math></div>
            <div class="widget-kpi-grid" data-fa-kpis></div>
          </div>

          <div class="wx-panel wx-stack">
            <div class="widget-subhead">显存墙对比：Standard Attention O(N²) HBM vs FlashAttention SRAM Tile</div>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>序列长度 N（H=32 Heads, FP16）</span><strong data-fa-out="seq">32K tokens</strong></div>
              <input type="range" min="1" max="128" step="1" value="${st.seqLenK}" data-fa-in="seq" />
            </label>
            <div data-fa-mem></div>
            <div class="widget-note">
              💡 <strong>为什么 Online Softmax 零精度损失？</strong> 每当新块出现更大最大值 <code>m_new &gt; m_old</code>，历史分子 <code>O_old·l_old</code> 与分母 <code>l_old</code> 同步乘以收缩因子 <code>α = exp(m_old - m_new)</code>，扫描完最后一块后数学上与全矩阵 Softmax 完全等价（误差 &lt; 10⁻¹⁵）！
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  function render() {
    const res = runOnlineSoftmax();
    const cur = res.history[st.tileIdx];

    container.querySelector('[data-fa-out="spike"]').textContent = `+${st.spikeBoost.toFixed(1)}`;
    container.querySelector('[data-fa-out="seq"]').textContent = `${st.seqLenK}K tokens`;

    container.querySelector('[data-fa-tiles]').innerHTML = res.history
      .map((h) => {
        const isDone = h.j <= st.tileIdx;
        const isAct = h.j === st.tileIdx;
        return `
          <div class="wx-tile-card ${isDone ? 'is-done' : ''} ${isAct ? 'is-active' : ''}" data-fa-jump="${h.j}">
            <div class="wx-tile-card__head">
              <span>K/V Tile j=${h.j}</span>
              <span style="color:${isAct ? 'var(--accent)' : 'var(--ink-muted)'}">${isDone ? (isAct ? 'ACTIVE' : 'DONE') : 'WAIT'}</span>
            </div>
            <div>max(S<sub>j</sub>) = <strong>${h.mTile.toFixed(2)}</strong></div>
            <div>α = <strong>${h.j === 0 ? '—' : h.alpha.toFixed(4)}</strong></div>
            <div>O<sub>${h.j}</sub> = <strong>${isDone ? h.oNew.toFixed(4) : '—'}</strong></div>
          </div>`;
      })
      .join('');

    container.querySelector('[data-fa-math]').innerHTML = `
      <div><strong>当前步骤 Tile j = ${cur.j}（片上 SRAM 块计算）：</strong></div>
      <div>• S<sub>${cur.j}</sub> = [${cur.scores.map((x) => x.toFixed(1)).join(', ')}] → m_tile = <strong>${cur.mTile.toFixed(2)}</strong></div>
      <div>• m_new = max(${cur.j === 0 ? '-∞' : cur.mOld.toFixed(2)}, ${cur.mTile.toFixed(2)}) = <strong style="color:var(--accent)">${cur.mNew.toFixed(2)}</strong></div>
      <div>• 重缩放因子 α = exp(m_old - m_new) = <strong style="color:${cur.alpha < 0.2 && cur.j > 0 ? 'var(--danger)' : 'var(--mastered)'}">${cur.j === 0 ? '0 (首块初始化)' : cur.alpha.toFixed(5)}</strong></div>
      <div>• l_new = α·l_old + Σexp(S<sub>j</sub> - m_new) = <strong>${cur.lNew.toFixed(3)}</strong></div>
      <div>• O_new = (α·l_old·O_old + P̃<sub>j</sub>·V<sub>j</sub>) / l_new = <strong style="color:var(--mastered)">${cur.oNew.toFixed(5)}</strong></div>
    `;

    container.querySelector('[data-fa-kpis]').innerHTML = `
      <div class="widget-kpi"><span>当前在线输出 O<sub>${cur.j}</sub></span><strong style="color:var(--accent)">${cur.oNew.toFixed(5)}</strong></div>
      <div class="widget-kpi"><span>全序列精确 Softmax 真值</span><strong>${res.exactO.toFixed(5)}</strong></div>
      <div class="widget-kpi widget-kpi--wide"><span>最终数值偏差 |O_flash - O_exact|</span><strong style="color:var(--mastered)">${st.tileIdx === 3 ? `${res.err.toExponential(2)} (✓ 数学完全等价!)` : '扫描至 Tile j=3 后完全收敛至真值'}</strong></div>
    `;

    // Memory footprint: N_tokens * N_tokens * 32 heads * 2 bytes (FP16)
    const N = st.seqLenK * 1024;
    const stdBytes = N * N * 32 * 2;
    const stdGb = stdBytes / (1024 ** 3);
    // SRAM tile footprint: Br=128, Bc=64, d=128 => Q(128*128) + K(64*128) + V(64*128) + S(128*64) * 2B = 80 KB!
    const sramKb = 80;
    const ratio = stdBytes / (sramKb * 1024);

    container.querySelector('[data-fa-mem]').innerHTML = `
      <div class="wx-hbar-list">
        <div class="wx-hbar-row">
          <span>标准 HBM</span>
          <div class="wx-hbar"><div class="wx-hbar__fill" style="width:${clamp((stdGb / 128) * 100, 6, 100)}%;background:${stdGb > 80 ? 'var(--danger)' : 'var(--learning)'}"></div></div>
          <strong style="color:${stdGb > 80 ? 'var(--danger)' : 'var(--ink)'}">${stdGb >= 1 ? `${stdGb.toFixed(1)} GB` : `${(stdGb * 1024).toFixed(0)} MB`}</strong>
        </div>
        <div class="wx-hbar-row">
          <span>Flash SRAM</span>
          <div class="wx-hbar"><div class="wx-hbar__fill" style="width:3%;background:var(--mastered)"></div></div>
          <strong style="color:var(--mastered)">${sramKb} KB</strong>
        </div>
      </div>
      <div class="wx-alert ${stdGb > 80 ? 'wx-alert--danger' : 'wx-alert--ok'}" style="margin-top:8px">
        ${
          stdGb > 80
            ? `💥 标准 Attention 仅 N×N 权重矩阵即需 ${stdGb.toFixed(1)} GB（单卡 80GB H100 直接 OOM!），FlashAttention 始终只占 ${sramKb} KB 片上 SRAM，显存压缩 ${Math.round(ratio).toLocaleString()}×！`
            : `✓ 当前 N=${st.seqLenK}K：标准 Attention 需在 HBM 反复读写 ${stdGb >= 1 ? `${stdGb.toFixed(2)} GB` : `${(stdGb * 1024).toFixed(0)} MB`}，FlashAttention 仅需 ${sramKb} KB SRAM（压缩 ${Math.round(ratio).toLocaleString()}×）。`
        }
      </div>
    `;

    container.querySelectorAll('[data-fa-jump]').forEach((card) => {
      card.addEventListener('click', () => {
        st.tileIdx = Number(card.dataset.faJump);
        render();
      });
    });
  }

  container.querySelector('[data-fa-in="spike"]').addEventListener('input', (e) => {
    st.spikeBoost = Number(e.target.value);
    render();
  });
  container.querySelector('[data-fa-in="seq"]').addEventListener('input', (e) => {
    st.seqLenK = Number(e.target.value);
    render();
  });
  container.querySelectorAll('[data-fa-act]').forEach((b) => {
    b.addEventListener('click', () => {
      const a = b.dataset.faAct;
      if (a === 'reset') st.tileIdx = 0;
      else if (a === 'next') st.tileIdx = (st.tileIdx + 1) % 4;
      else if (a === 'all') st.tileIdx = 3;
      render();
    });
  });

  render();
}

/* ============================================================================
 * 9. 4D Parallelism (TP/PP/CP/DP) & ZeRO-0/1/2/3 VRAM + Comm Simulator
 * ========================================================================== */
function mountZero4dParallelSim(container, meta) {
  const MODELS = {
    '7b': { label: '7B Dense', paramsB: 7, layers: 32, hidden: 4096 },
    '70b': { label: '70B Llama-3', paramsB: 70, layers: 80, hidden: 8192 },
    '671b': { label: '671B DeepSeek-V3 MoE', paramsB: 671, layers: 61, hidden: 7168 },
  };
  const POW2_TP = [1, 2, 4, 8];
  const POW2_PP = [1, 2, 4, 8, 16];
  const POW2_CP = [1, 2, 4, 8];
  const GPU_COUNTS = [8, 16, 64, 256, 1024];

  const st = {
    modelKey: '70b',
    gpus: 64,
    zero: 2,
    tp: 8,
    pp: 2,
    cp: 1,
    seqK: 8,
    recompute: true,
    vramCapGb: 80,
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · 4D PARALLELISM & ZERO SHARDING</span>
          <h3 class="widget-title">${esc(meta.title || '4D 并行 (TP/PP/CP/DP) 与 ZeRO-0/1/2/3 显存/通信模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '调节模型规模、集群 GPU 数、ZeRO 阶段与 TP/PP/CP 切分，实时观测单卡 80GB HBM 红线与集合通信量')}</p>
        </div>
        <div class="widget-presets" data-z4-models>
          ${Object.entries(MODELS)
            .map(([k, m]) => `<button type="button" class="widget-chip ${k === st.modelKey ? 'is-active' : ''}" data-z4-model="${k}">${esc(m.label)}</button>`)
            .join('')}
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="widget-controls">
          <div class="wx-row wx-row--between">
            <span style="font-size:12px;color:var(--ink-secondary)">总 GPU 规模 (N_gpu)</span>
            <div class="widget-presets">
              ${GPU_COUNTS.map((g) => `<button type="button" class="widget-chip widget-chip--sm ${g === st.gpus ? 'is-active' : ''}" data-z4-gpus="${g}">${g}</button>`).join('')}
            </div>
          </div>

          <div class="wx-row wx-row--between">
            <span style="font-size:12px;color:var(--ink-secondary)">ZeRO / FSDP 分片阶段</span>
            <div class="widget-presets">
              ${[0, 1, 2, 3]
                .map((z) => `<button type="button" class="widget-chip widget-chip--sm ${z === st.zero ? 'is-active' : ''}" data-z4-zero="${z}">ZeRO-${z}</button>`)
                .join('')}
            </div>
          </div>

          <label class="widget-slider">
            <div class="widget-slider__row"><span>TP (张量并行 · 机内 NVLink)</span><strong data-z4-out="tp">8</strong></div>
            <input type="range" min="0" max="3" step="1" value="3" data-z4-in="tp" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>PP (流水线并行 · 跨机 P2P)</span><strong data-z4-out="pp">2</strong></div>
            <input type="range" min="0" max="4" step="1" value="1" data-z4-in="pp" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>CP (上下文并行 · Ring Attention)</span><strong data-z4-out="cp">1</strong></div>
            <input type="range" min="0" max="3" step="1" value="0" data-z4-in="cp" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>训练序列长度 S</span><strong data-z4-out="seq">8K tokens</strong></div>
            <input type="range" min="2" max="64" step="2" value="${st.seqK}" data-z4-in="seq" />
          </label>

          <label class="widget-toggle">
            <input type="checkbox" data-z4-ckpt checked />
            <span>启用 Activation Checkpointing 重计算（激活显存降低 ~5×）</span>
          </label>
        </div>

        <div class="widget-viz">
          <div class="wx-panel wx-stack">
            <div class="wx-row wx-row--between">
              <span class="widget-subhead" style="margin:0">单卡显存堆叠分布 vs ${st.vramCapGb}GB HBM 红线</span>
              <span class="wx-badge wx-badge--accent" data-z4-topo>DP=4 · TP=8 · PP=2 · CP=1</span>
            </div>
            <div class="wx-stack-bar-wrap" data-z4-bar></div>
            <div class="wx-legend">
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#4338ca"></i>Weights (2B)</span>
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#059669"></i>Grads (2B)</span>
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#d97706"></i>AdamW Opt (12B)</span>
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#db2777"></i>Activations</span>
            </div>
          </div>

          <div class="widget-kpi-grid" data-z4-kpis></div>
          <div data-z4-alert></div>
        </div>
      </div>
    </div>
  `;

  function render() {
    const m = MODELS[st.modelKey];
    const prod = st.tp * st.pp * st.cp;
    const validTopo = prod <= st.gpus && st.gpus % prod === 0;
    const dp = validTopo ? st.gpus / prod : 1;

    container.querySelector('[data-z4-out="tp"]').textContent = String(st.tp);
    container.querySelector('[data-z4-out="pp"]').textContent = String(st.pp);
    container.querySelector('[data-z4-out="cp"]').textContent = String(st.cp);
    container.querySelector('[data-z4-out="seq"]').textContent = `${st.seqK}K tokens`;
    container.querySelector('[data-z4-topo]').textContent = validTopo
      ? `DP=${dp} · TP=${st.tp} · PP=${st.pp} · CP=${st.cp} (共 ${st.gpus} 卡)`
      : `⚠ TP×PP×CP=${prod} > ${st.gpus} 卡!`;

    // Mixed-precision AdamW memory accounting (GB)
    const modelShard = st.tp * st.pp;
    const wGb = (2 * m.paramsB) / (modelShard * (st.zero >= 3 ? dp : 1));
    const gGb = (2 * m.paramsB) / (modelShard * (st.zero >= 2 ? dp : 1));
    const oGb = (12 * m.paramsB) / (modelShard * (st.zero >= 1 ? dp : 1));
    // Activations per GPU (GB): Megatron-LM selective recompute vs full storage (micro-batch=2)
    const S = st.seqK * 1024;
    const actMult = st.recompute ? 3.2 : 17.0;
    const actGb = ((m.layers / st.pp) * 2 * S * m.hidden * 2 * actMult) / (st.tp * st.cp * 1e9);
    const totalGb = wGb + gGb + oGb + actGb;

    // Stacked bar scaling: max scale at least 100GB or 1.15 * totalGb so redline is always crisp
    const scaleMax = Math.max(st.vramCapGb * 1.25, totalGb * 1.08);
    const pct = (v) => (v / scaleMax) * 100;
    const redLeft = (st.vramCapGb / scaleMax) * 100;

    const seg = (val, color, label) =>
      val > 0.05
        ? `<div class="wx-stack-seg" style="width:${pct(val).toFixed(2)}%;background:${color}" title="${label}: ${val.toFixed(1)} GB">${pct(val) > 9 ? `${val.toFixed(0)}G` : ''}</div>`
        : '';

    container.querySelector('[data-z4-bar]').innerHTML = `
      <div class="wx-stack-bar">
        ${seg(wGb, '#4338ca', 'Weights')}
        ${seg(gGb, '#059669', 'Gradients')}
        ${seg(oGb, '#d97706', 'Optimizer States')}
        ${seg(actGb, '#db2777', 'Activations')}
      </div>
      <div class="wx-redline" style="left:${redLeft.toFixed(2)}%">
        <span class="wx-redline__tag">${st.vramCapGb}GB HBM 红线</span>
      </div>
    `;

    // Communication volume per step (GB per rank)
    // TP AllReduce: 4 * layers/pp * (S/cp) * hidden * 2B * 2*(tp-1)/tp
    const tpCommGb = st.tp > 1 ? ((4 * (m.layers / st.pp) * (S / st.cp) * m.hidden * 2 * 2 * (st.tp - 1)) / (st.tp * 1e9)) : 0;
    // DP / ZeRO AllReduce (2Ψ) vs ZeRO-3 (3Ψ = fwd AG + bwd AG + RS)
    const zeroCoeff = st.zero === 3 ? 3 : 2;
    const dpCommGb = dp > 1 ? ((zeroCoeff * (2 * m.paramsB) / modelShard) * ((dp - 1) / dp)) : 0;
    const ppBubblePct = st.pp > 1 ? (((st.pp - 1) / (st.pp - 1 + 32)) * 100).toFixed(1) : '0.0';

    const isOom = totalGb > st.vramCapGb;
    container.querySelector('[data-z4-kpis]').innerHTML = `
      <div class="widget-kpi"><span>单卡总显存需求</span><strong style="color:${isOom ? 'var(--danger)' : 'var(--mastered)'}">${totalGb.toFixed(1)} / ${st.vramCapGb} GB ${isOom ? '(OOM!)' : '(安全)'}</strong></div>
      <div class="widget-kpi"><span>静态状态 (W+G+Opt)</span><strong>${(wGb + gGb + oGb).toFixed(1)} GB</strong></div>
      <div class="widget-kpi"><span>DP / ZeRO 通信量/步</span><strong style="color:${st.zero === 3 ? 'var(--learning)' : 'var(--accent)'}">${dpCommGb.toFixed(1)} GB (${zeroCoeff}Ψ)</strong></div>
      <div class="widget-kpi"><span>TP AllReduce / PP 气泡</span><strong>${tpCommGb.toFixed(1)} GB · ${ppBubblePct}%</strong></div>
    `;

    let alertHtml = '';
    if (!validTopo) {
      alertHtml = `<div class="wx-alert wx-alert--danger">⚠ 拓扑不合法：TP(${st.tp}) × PP(${st.pp}) × CP(${st.cp}) = ${prod} 超过集群总卡数 ${st.gpus}（或不能整除）！请增大总 GPU 数或减小维度。</div>`;
    } else if (isOom) {
      alertHtml = `<div class="wx-alert wx-alert--danger">💥 单卡显存超标 (${totalGb.toFixed(1)} GB &gt; ${st.vramCapGb} GB)！建议：${
        st.zero < 3 && dp > 1 ? '提升 ZeRO 阶段切分优化器/梯度/权重；' : ''
      }${actGb > 20 ? '开启 Checkpointing 或增大 CP 切分长上下文激活；' : ''}增大 PP/TP 或集群 GPU 数。</div>`;
    } else {
      alertHtml = `<div class="wx-alert wx-alert--ok">✓ 可在 ${st.gpus}×${st.vramCapGb}GB 集群稳定训练！留余 ${(st.vramCapGb - totalGb).toFixed(1)} GB 给 NCCL 通信缓冲与 CUDA 碎片。${
        st.zero === 3 ? '注意 ZeRO-3 通信量从 2Ψ 增至 3Ψ（需用 Prefetch 重叠 AllGather）。' : ''
      }</div>`;
    }
    container.querySelector('[data-z4-alert]').innerHTML = alertHtml;
  }

  container.querySelectorAll('[data-z4-model]').forEach((b) => {
    b.addEventListener('click', () => {
      st.modelKey = b.dataset.z4Model;
      container.querySelectorAll('[data-z4-model]').forEach((x) => x.classList.toggle('is-active', x.dataset.z4Model === st.modelKey));
      render();
    });
  });
  container.querySelectorAll('[data-z4-gpus]').forEach((b) => {
    b.addEventListener('click', () => {
      st.gpus = Number(b.dataset.z4Gpus);
      container.querySelectorAll('[data-z4-gpus]').forEach((x) => x.classList.toggle('is-active', Number(x.dataset.z4Gpus) === st.gpus));
      render();
    });
  });
  container.querySelectorAll('[data-z4-zero]').forEach((b) => {
    b.addEventListener('click', () => {
      st.zero = Number(b.dataset.z4Zero);
      container.querySelectorAll('[data-z4-zero]').forEach((x) => x.classList.toggle('is-active', Number(x.dataset.z4Zero) === st.zero));
      render();
    });
  });
  container.querySelector('[data-z4-in="tp"]').addEventListener('input', (e) => {
    st.tp = POW2_TP[Number(e.target.value)];
    render();
  });
  container.querySelector('[data-z4-in="pp"]').addEventListener('input', (e) => {
    st.pp = POW2_PP[Number(e.target.value)];
    render();
  });
  container.querySelector('[data-z4-in="cp"]').addEventListener('input', (e) => {
    st.cp = POW2_CP[Number(e.target.value)];
    render();
  });
  container.querySelector('[data-z4-in="seq"]').addEventListener('input', (e) => {
    st.seqK = Number(e.target.value);
    render();
  });
  container.querySelector('[data-z4-ckpt]').addEventListener('change', (e) => {
    st.recompute = e.target.checked;
    render();
  });

  render();
}

/* ============================================================================
 * 10. DualPipe Bidirectional Gantt & MoE Expert Load / Aux-Free Bias Simulator
 * ========================================================================== */
function mountDualpipeMoeSim(container, meta) {
  const BASE_AFFINITY = [2.4, 1.85, 1.3, 0.9, 0.55, 0.3, 0.1, -0.15];

  const st = {
    pp: 4,
    microBatches: 10,
    E: 256,
    K: 8,
    Bglobal: 64,
    // Aux-free bias simulation (8 representative experts)
    biases: Array(8).fill(0),
    biasSteps: 0,
    gamma: 0.28,
  };

  function computeExpertLoads() {
    const logits = BASE_AFFINITY.map((a, i) => a + st.biases[i]);
    const maxL = Math.max(...logits);
    const exps = logits.map((x) => Math.exp(x - maxL));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }

  function stepAuxFree(count = 1) {
    const target = 1 / 8;
    for (let s = 0; s < count; s += 1) {
      const loads = computeExpertLoads();
      for (let i = 0; i < 8; i += 1) {
        const diff = loads[i] - target;
        if (Math.abs(diff) > 0.004) {
          st.biases[i] -= st.gamma * Math.sign(diff) * Math.min(1, Math.abs(diff) * 6);
        }
      }
      st.biasSteps += 1;
    }
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · DUALPIPE & MOE LOAD BALANCING</span>
          <h3 class="widget-title">${esc(meta.title || 'DualPipe 双向流水线气泡与 MoE 专家负载模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '对比 1F1B 与 DualPipe 双向重叠 Gantt 时间线，并计算 MoE 专家激活概率 1-(1-K/E)^B 与 Aux-Free Bias 均衡收敛')}</p>
        </div>
        <div class="widget-presets">
          <button type="button" class="widget-chip is-active" data-dm-moe="dsv3">DeepSeek-V3 (E=256, K=8)</button>
          <button type="button" class="widget-chip" data-dm-moe="mixtral">Mixtral (E=8, K=2)</button>
          <button type="button" class="widget-chip" data-dm-moe="qwen">Qwen3-MoE (E=128, K=8)</button>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="wx-panel wx-stack">
          <div class="widget-subhead">① 流水线气泡对比：1F1B vs DualPipe 双向流水线 Gantt</div>
          <div class="wx-row wx-row--between">
            <label class="widget-slider" style="flex:1;min-width:130px">
              <div class="widget-slider__row"><span>PP 流水线级数</span><strong data-dm-out="pp">4</strong></div>
              <input type="range" min="4" max="8" step="2" value="${st.pp}" data-dm-in="pp" />
            </label>
            <label class="widget-slider" style="flex:1;min-width:130px">
              <div class="widget-slider__row"><span>Micro-batches M</span><strong data-dm-out="m">10</strong></div>
              <input type="range" min="6" max="20" step="2" value="${st.microBatches}" data-dm-in="m" />
            </label>
          </div>
          <div class="wx-svg-box" data-dm-gantt></div>
          <div class="widget-kpi-grid" data-dm-pipe-kpis></div>
        </div>

        <div class="wx-panel wx-stack">
          <div class="widget-subhead">② MoE 路由计算器 & Aux-Loss-Free Bias 均衡收敛</div>
          <div class="wx-row">
            <label class="widget-slider" style="flex:1;min-width:100px">
              <div class="widget-slider__row"><span>专家总数 E</span><strong data-dm-out="E">256</strong></div>
              <input type="range" min="8" max="256" step="8" value="${st.E}" data-dm-in="E" />
            </label>
            <label class="widget-slider" style="flex:1;min-width:100px">
              <div class="widget-slider__row"><span>Top-K 激活</span><strong data-dm-out="K">8</strong></div>
              <input type="range" min="1" max="8" step="1" value="${st.K}" data-dm-in="K" />
            </label>
          </div>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>全局 Token Batch B_global</span><strong data-dm-out="B">64</strong></div>
            <input type="range" min="1" max="512" step="1" value="${st.Bglobal}" data-dm-in="B" />
          </label>

          <div class="widget-kpi-grid" data-dm-moe-kpis></div>

          <div class="wx-row wx-row--between" style="margin-top:4px">
            <span class="widget-subhead" style="margin:0">Aux-Free 动态偏置 b<sub>i</sub> 均衡演进（Step <strong data-dm-bstep>0</strong>）</span>
            <div class="wx-row">
              <button type="button" class="widget-chip widget-chip--sm is-active" data-dm-bias="step1">▶ +1 步</button>
              <button type="button" class="widget-chip widget-chip--sm" data-dm-bias="step5">⏩ +5 步</button>
              <button type="button" class="widget-chip widget-chip--sm" data-dm-bias="reset">⚡ 注入偏斜</button>
            </div>
          </div>
          <div class="wx-hbar-list" data-dm-bars></div>
        </div>
      </div>
    </div>
  `;

  function buildGanttSvg() {
    const pp = st.pp;
    const M = st.microBatches;
    // Visualize normalized timeline (T_F=1, T_B=2 -> 1F1B span = 3M + 3(PP-1); DualPipe span ≈ 3M + 1.5*(PP-2))
    const total1f1b = 3 * M + 3 * (pp - 1);
    const bubble1f1b = 3 * (pp - 1);
    const bubbleDual = Math.max(1.5, 1.5 * (pp - 2)); // DualPipe halves pipeline bubble!
    const totalDual = 3 * M + bubbleDual;

    const W = 450;
    const padL = 44;
    const drawW = W - padL - 12;
    const rowH = pp <= 4 ? 15 : 11;
    const gap = 3;
    const sec1H = pp * (rowH + gap);
    const sec2Y = 24 + sec1H + 26;
    const H = sec2Y + sec1H + 18;
    const pxPerUnit = drawW / total1f1b;

    let g1 = '';
    for (let s = 0; s < pp; s += 1) {
      const y = 20 + s * (rowH + gap);
      const warmOff = s * 1;
      const coolEnd = total1f1b - s * 2;
      g1 += `<text x="6" y="${y + rowH - 3}" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">PP${s}</text>`;
      // Leading bubble
      if (warmOff > 0) {
        g1 += `<rect x="${padL}" y="${y}" width="${(warmOff * pxPerUnit).toFixed(1)}" height="${rowH}" rx="2" fill="var(--danger-bg)" stroke="var(--danger)" stroke-dasharray="2 2" stroke-width="0.8" />`;
      }
      // Active F/B blocks across steady 1F1B
      const activeStart = warmOff;
      // Split into alternating F (1) and B (2) visual tiles
      let cursor = activeStart;
      const wWarm = Math.min(M, pp - 1 - s);
      for (let i = 0; i < wWarm; i += 1) {
        g1 += `<rect x="${(padL + cursor * pxPerUnit).toFixed(1)}" y="${y}" width="${Math.max(2, pxPerUnit - 1).toFixed(1)}" height="${rowH}" rx="2" fill="#4338ca" />`;
        cursor += 1;
      }
      // Mid bubble gap before first B arrives
      const midGap = 2 * (pp - 1 - s);
      if (midGap > 0) {
        g1 += `<rect x="${(padL + cursor * pxPerUnit).toFixed(1)}" y="${y}" width="${(midGap * pxPerUnit).toFixed(1)}" height="${rowH}" rx="2" fill="var(--danger-bg)" stroke="var(--danger)" stroke-dasharray="2 2" stroke-width="0.8" />`;
        cursor += midGap;
      }
      const remF = M - wWarm;
      for (let i = 0; i < remF; i += 1) {
        g1 += `<rect x="${(padL + cursor * pxPerUnit).toFixed(1)}" y="${y}" width="${Math.max(2, 2 * pxPerUnit - 1).toFixed(1)}" height="${rowH}" rx="2" fill="#059669" />`;
        cursor += 2;
        g1 += `<rect x="${(padL + cursor * pxPerUnit).toFixed(1)}" y="${y}" width="${Math.max(2, pxPerUnit - 1).toFixed(1)}" height="${rowH}" rx="2" fill="#4338ca" />`;
        cursor += 1;
      }
      for (let i = 0; i < wWarm; i += 1) {
        g1 += `<rect x="${(padL + cursor * pxPerUnit).toFixed(1)}" y="${y}" width="${Math.max(2, 2 * pxPerUnit - 1).toFixed(1)}" height="${rowH}" rx="2" fill="#059669" />`;
        cursor += 2;
      }
      if (coolEnd < total1f1b) {
        g1 += `<rect x="${(padL + coolEnd * pxPerUnit).toFixed(1)}" y="${y}" width="${((total1f1b - coolEnd) * pxPerUnit).toFixed(1)}" height="${rowH}" rx="2" fill="var(--danger-bg)" stroke="var(--danger)" stroke-dasharray="2 2" stroke-width="0.8" />`;
      }
    }

    let g2 = '';
    for (let s = 0; s < pp; s += 1) {
      const y = sec2Y + s * (rowH + gap);
      const distEdge = Math.min(s, pp - 1 - s);
      const leadB = distEdge * 0.75;
      const activeSpan = 3 * M;
      g2 += `<text x="6" y="${y + rowH - 3}" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">PP${s}</text>`;
      if (leadB > 0) {
        g2 += `<rect x="${padL}" y="${y}" width="${(leadB * pxPerUnit).toFixed(1)}" height="${rowH}" rx="2" fill="var(--danger-bg)" stroke="var(--danger)" stroke-dasharray="2 2" stroke-width="0.8" />`;
      }
      // DualPipe overlapped F&B steady blocks
      const chunks = M;
      const chunkU = activeSpan / chunks;
      for (let i = 0; i < chunks; i += 1) {
        const cx = padL + (leadB + i * chunkU) * pxPerUnit;
        const isOverlap = i >= 1 && i < chunks - 1;
        const fill = isOverlap ? '#7c3aed' : i === 0 ? '#4338ca' : '#059669';
        g2 += `<rect x="${cx.toFixed(1)}" y="${y}" width="${Math.max(2, chunkU * pxPerUnit - 1).toFixed(1)}" height="${rowH}" rx="2" fill="${fill}" />`;
      }
      const tailStart = leadB + activeSpan;
      if (tailStart < totalDual) {
        g2 += `<rect x="${(padL + tailStart * pxPerUnit).toFixed(1)}" y="${y}" width="${((totalDual - tailStart) * pxPerUnit).toFixed(1)}" height="${rowH}" rx="2" fill="var(--danger-bg)" stroke="var(--danger)" stroke-dasharray="2 2" stroke-width="0.8" />`;
      }
    }

    return {
      bubble1Pct: (bubble1f1b / total1f1b) * 100,
      bubbleDualPct: (bubbleDual / totalDual) * 100,
      svg: `
        <svg class="wx-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
          <text x="${padL}" y="13" font-size="10.5" font-weight="700" fill="var(--ink)" font-family="var(--mono)">1F1B 单向流水线 (蓝=F · 绿=B · 红虚框=Bubble)</text>
          ${g1}
          <text x="${padL}" y="${sec2Y - 7}" font-size="10.5" font-weight="700" fill="var(--accent)" font-family="var(--mono)">DualPipe 双向流水线 (紫=F&amp;B 重叠隐藏 All-to-All 通信!)</text>
          ${g2}
        </svg>
      `,
    };
  }

  function render() {
    const K = Math.min(st.K, st.E);
    container.querySelector('[data-dm-out="pp"]').textContent = String(st.pp);
    container.querySelector('[data-dm-out="m"]').textContent = String(st.microBatches);
    container.querySelector('[data-dm-out="E"]').textContent = String(st.E);
    container.querySelector('[data-dm-out="K"]').textContent = String(K);
    container.querySelector('[data-dm-out="B"]').textContent = String(st.Bglobal);

    const g = buildGanttSvg();
    container.querySelector('[data-dm-gantt]').innerHTML = g.svg;
    container.querySelector('[data-dm-pipe-kpis]').innerHTML = `
      <div class="widget-kpi"><span>1F1B 气泡占比</span><strong style="color:var(--danger)">${g.bubble1Pct.toFixed(1)}%</strong></div>
      <div class="widget-kpi"><span>DualPipe 气泡占比</span><strong style="color:var(--mastered)">${g.bubbleDualPct.toFixed(1)}% (≈省 ${(g.bubble1Pct - g.bubbleDualPct).toFixed(1)}%)</strong></div>
    `;

    // MoE Coupon-collector probability & expert batch
    const bExpert = (st.Bglobal * K) / st.E;
    const pHit = 1 - Math.pow(1 - K / st.E, st.Bglobal);
    const activeExperts = st.E * pHit;

    container.querySelector('[data-dm-moe-kpis]').innerHTML = `
      <div class="widget-kpi"><span>单专家期望批大小 B_expert</span><strong style="color:${bExpert < 8 ? 'var(--danger)' : 'var(--mastered)'}">${bExpert.toFixed(2)} tok</strong></div>
      <div class="widget-kpi"><span>单专家权重命中概率 P(hit)</span><strong style="color:${pHit > 0.7 && bExpert < 8 ? 'var(--learning)' : 'var(--accent)'}">${(pHit * 100).toFixed(1)}%</strong></div>
      <div class="widget-kpi widget-kpi--wide"><span>本步 HBM 需加载专家数（优惠券收集效应）</span><strong>${activeExperts.toFixed(1)} / ${st.E} 专家 ${pHit > 0.7 && bExpert < 8 ? '⚠ 算术强度极低：加载几乎全量权重却只算极少 token!' : '✓ 批大小足以摊薄专家权重读取'}</strong></div>
    `;

    // Aux-free load bars
    const loads = computeExpertLoads();
    const maxLoad = Math.max(...loads);
    const minLoad = Math.min(...loads);
    const ratio = maxLoad / Math.max(1e-6, minLoad);
    container.querySelector('[data-dm-bstep]').textContent = `${st.biasSteps} (极差 ${ratio.toFixed(2)}×)`;

    container.querySelector('[data-dm-bars]').innerHTML = loads
      .map((ld, i) => {
        const pct = ld * 100;
        const barW = clamp((pct / 38) * 100, 3, 100);
        const col = Math.abs(pct - 12.5) < 2.2 ? 'var(--mastered)' : pct > 18 ? 'var(--danger)' : 'var(--learning)';
        return `
          <div class="wx-hbar-row">
            <span>Exp #${i}</span>
            <div class="wx-hbar"><div class="wx-hbar__fill" style="width:${barW.toFixed(1)}%;background:${col}"></div></div>
            <span>${pct.toFixed(1)}% (b=${st.biases[i].toFixed(2)})</span>
          </div>`;
      })
      .join('');
  }

  container.querySelectorAll('[data-dm-moe]').forEach((b) => {
    b.addEventListener('click', () => {
      const m = b.dataset.dmMoe;
      container.querySelectorAll('[data-dm-moe]').forEach((x) => x.classList.toggle('is-active', x.dataset.dmMoe === m));
      if (m === 'dsv3') {
        st.E = 256;
        st.K = 8;
      } else if (m === 'mixtral') {
        st.E = 8;
        st.K = 2;
      } else {
        st.E = 128;
        st.K = 8;
      }
      container.querySelector('[data-dm-in="E"]').value = st.E;
      container.querySelector('[data-dm-in="K"]').value = st.K;
      render();
    });
  });

  container.querySelector('[data-dm-in="pp"]').addEventListener('input', (e) => {
    st.pp = Number(e.target.value);
    render();
  });
  container.querySelector('[data-dm-in="m"]').addEventListener('input', (e) => {
    st.microBatches = Number(e.target.value);
    render();
  });
  container.querySelector('[data-dm-in="E"]').addEventListener('input', (e) => {
    st.E = Number(e.target.value);
    render();
  });
  container.querySelector('[data-dm-in="K"]').addEventListener('input', (e) => {
    st.K = Number(e.target.value);
    render();
  });
  container.querySelector('[data-dm-in="B"]').addEventListener('input', (e) => {
    st.Bglobal = Number(e.target.value);
    render();
  });
  container.querySelectorAll('[data-dm-bias]').forEach((b) => {
    b.addEventListener('click', () => {
      const a = b.dataset.dmBias;
      if (a === 'step1') stepAuxFree(1);
      else if (a === 'step5') stepAuxFree(5);
      else {
        st.biases = Array(8).fill(0);
        st.biasSteps = 0;
      }
      render();
    });
  });

  render();
}

/* ============================================================================
 * 11. Dual-Tab: (A) W4A16 vs FP8 vs BF16 Crossover Curve B* | (B) Speculative Decoding
 * ========================================================================== */
function mountQuantSpecCurveSim(container, meta) {
  const GPUS = {
    h100: { label: 'H100 SXM', bw: 3.35, fp16: 989, fp8: 1979 },
    a100: { label: 'A100 80G', bw: 2.04, fp16: 312, fp8: 312 },
    rtx4090: { label: 'RTX 4090', bw: 1.01, fp16: 165, fp8: 330 },
  };

  const st = {
    tab: 'quant', // 'quant' | 'spec'
    gpuKey: 'h100',
    paramsB: 70,
    batchLog2: 5, // 2^5 = 32
    // Speculative decoding
    alpha: 0.78,
    gamma: 5,
    costRatio: 0.1,
    sampleSeed: 1,
  };

  function calcThroughput(gpu, paramsB, B) {
    // 2 * P GFLOPs per token; bw in TB/s = 1000 GB/s; peak in TFLOPS = 1000 GFLOP/s
    const flopsPerTok = 2 * paramsB;
    const bf16 = Math.min((B * gpu.bw * 1000) / (2.0 * paramsB), (gpu.fp16 * 1000) / flopsPerTok);
    const fp8 = Math.min((B * gpu.bw * 1000) / (1.0 * paramsB), (gpu.fp8 * 1000) / flopsPerTok);
    // W4A16 AWQ: ~0.55 B/param incl. group scales, dequant overhead ~12% on FP16 Tensor Core peak
    const w4 = Math.min((B * gpu.bw * 1000) / (0.55 * paramsB), (0.88 * gpu.fp16 * 1000) / flopsPerTok);
    return { bf16, fp8, w4 };
  }

  function specSpeedup(alpha, gamma, c) {
    const expTok = Math.abs(1 - alpha) < 1e-6 ? gamma + 1 : (1 - Math.pow(alpha, gamma + 1)) / (1 - alpha);
    return { expTok, speedup: expTok / (gamma * c + 1) };
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · QUANTIZATION ROOFLINE & SPECULATIVE DECODING</span>
          <h3 class="widget-title">${esc(meta.title || '量化吞吐拐点 (B*) 与投机解码加速双页模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || 'Tab A 探索 W4A16 (AWQ) 与 FP8/BF16 的精确算力拐点 B*；Tab B 调优投机解码接受率 α、步长 γ 与草稿代价 c')}</p>
        </div>
        <div class="wx-tabs" data-qs-tabs>
          <button type="button" class="wx-tab is-active" data-qs-tab="quant">Tab A · 量化吞吐拐点 B*</button>
          <button type="button" class="wx-tab" data-qs-tab="spec">Tab B · 投机解码 (α, γ, c)</button>
        </div>
      </div>
      <div data-qs-body></div>
    </div>
  `;

  function render() {
    container.querySelectorAll('[data-qs-tab]').forEach((b) => b.classList.toggle('is-active', b.dataset.qsTab === st.tab));
    const body = container.querySelector('[data-qs-body]');

    if (st.tab === 'quant') {
      const gpu = GPUS[st.gpuKey];
      const B = Math.round(Math.pow(2, st.batchLog2));
      const cur = calcThroughput(gpu, st.paramsB, B);
      // Exact crossover B* where FP8 overtakes W4A16 (when FP8 mem-bound slope hits W4A16 compute roof!)
      const bStar = (0.88 * gpu.fp16) / (2 * gpu.bw);
      const bKneeW4 = (0.88 * gpu.fp16 * 0.55) / (2 * gpu.bw);

      // Build SVG Log-X curve for B in [1..512]
      const W = 460;
      const H = 225;
      const padL = 50;
      const padR = 16;
      const padT = 18;
      const padB = 30;
      const maxY = calcThroughput(gpu, st.paramsB, 512).fp8 * 1.12;
      const toX = (b) => padL + (Math.log2(b) / 9) * (W - padL - padR);
      const toY = (v) => padT + (1 - clamp(v, 0, maxY) / maxY) * (H - padT - padB);

      const sampleBs = [];
      for (let i = 0; i <= 45; i += 1) sampleBs.push(Math.pow(2, (i / 45) * 9));
      const mkPath = (fn) =>
        sampleBs
          .map((b, i) => `${i === 0 ? 'M' : 'L'}${toX(b).toFixed(1)},${toY(fn(b)).toFixed(1)}`)
          .join(' ');

      const pBf16 = mkPath((b) => calcThroughput(gpu, st.paramsB, b).bf16);
      const pFp8 = mkPath((b) => calcThroughput(gpu, st.paramsB, b).fp8);
      const pW4 = mkPath((b) => calcThroughput(gpu, st.paramsB, b).w4);
      const bxStar = bStar >= 1 && bStar <= 512 ? toX(bStar) : null;
      const bxCur = toX(B);
      const winner = cur.w4 >= cur.fp8 && cur.w4 >= cur.bf16 ? 'W4A16 (AWQ)' : cur.fp8 >= cur.bf16 ? 'FP8 (W8A8)' : 'BF16';

      body.innerHTML = `
        <div class="widget-grid widget-grid--2">
          <div class="widget-controls">
            <div class="wx-row wx-row--between">
              <span style="font-size:12px;color:var(--ink-secondary)">目标 GPU</span>
              <div class="widget-presets">
                ${Object.entries(GPUS)
                  .map(([k, g]) => `<button type="button" class="widget-chip widget-chip--sm ${k === st.gpuKey ? 'is-active' : ''}" data-qs-gpu="${k}">${esc(g.label)}</button>`)
                  .join('')}
              </div>
            </div>
            <div class="wx-row wx-row--between">
              <span style="font-size:12px;color:var(--ink-secondary)">模型规模</span>
              <div class="widget-presets">
                ${[7, 70]
                  .map((p) => `<button type="button" class="widget-chip widget-chip--sm ${p === st.paramsB ? 'is-active' : ''}" data-qs-p="${p}">${p}B</button>`)
                  .join('')}
              </div>
            </div>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>Decode Batch Size B (对数滑块)</span><strong>B = ${B}</strong></div>
              <input type="range" min="0" max="9" step="0.1" value="${st.batchLog2}" data-qs-b />
            </label>

            <div class="widget-kpi-grid">
              <div class="widget-kpi"><span>W4A16 (AWQ) 吞吐</span><strong style="color:#d97706">${Math.round(cur.w4).toLocaleString()} tok/s</strong></div>
              <div class="widget-kpi"><span>FP8 (W8A8) 吞吐</span><strong style="color:#059669">${Math.round(cur.fp8).toLocaleString()} tok/s</strong></div>
              <div class="widget-kpi"><span>BF16 基准吞吐</span><strong style="color:#4338ca">${Math.round(cur.bf16).toLocaleString()} tok/s</strong></div>
              <div class="widget-kpi"><span>FP8 反超 W4A16 拐点 B*</span><strong style="color:var(--accent)">B* ≈ ${Math.round(bStar)}</strong></div>
            </div>

            <div class="wx-alert ${B > bStar ? 'wx-alert--ok' : 'wx-alert--info'}">
              当前 <strong>B = ${B}</strong> 最优精度：<strong>${winner}</strong>。${
                B < bKneeW4
                  ? `此时处于 Memory-Bound 区间，W4A16 凭借 0.55B/参数 权重压缩大幅领先（比 BF16 快 ${(cur.w4 / cur.bf16).toFixed(2)}×）。`
                  : B < bStar
                  ? `W4A16 已在 B≈${Math.round(bKneeW4)} 撞上 FP16 Tensor Core 算力屋顶（且有反量化开销），FP8 正在快速追近！`
                  : `已突破拐点 B*≈${Math.round(bStar)}！W4A16 锁死在 FP16 算力天花板，而 FP8 凭借硬件 2× FP8 Tensor Core 全面反超！`
              }
            </div>
          </div>

          <div class="widget-viz">
            <div class="wx-svg-box">
              <svg class="wx-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
                <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
                <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
                ${[1, 4, 16, 64, 256, 512]
                  .map(
                    (b) =>
                      `<line x1="${toX(b).toFixed(1)}" y1="${padT}" x2="${toX(b).toFixed(1)}" y2="${H - padB}" stroke="var(--border)" stroke-dasharray="3 3" /><text x="${toX(b).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">${b}</text>`
                  )
                  .join('')}
                <text x="4" y="${padT + 8}" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">${Math.round(maxY)}</text>
                <text x="16" y="${H - padB}" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">0</text>

                ${bxStar ? `<line x1="${bxStar.toFixed(1)}" y1="${padT}" x2="${bxStar.toFixed(1)}" y2="${H - padB}" stroke="var(--danger)" stroke-dasharray="5 3" stroke-width="1.5" /><text x="${(bxStar + 4).toFixed(1)}" y="${padT + 12}" font-size="10" font-weight="700" fill="var(--danger)" font-family="var(--mono)">B*≈${Math.round(bStar)}</text>` : ''}

                <path d="${pBf16}" fill="none" stroke="#4338ca" stroke-width="2.2" />
                <path d="${pW4}" fill="none" stroke="#d97706" stroke-width="2.4" />
                <path d="${pFp8}" fill="none" stroke="#059669" stroke-width="2.4" />

                <line x1="${bxCur.toFixed(1)}" y1="${padT}" x2="${bxCur.toFixed(1)}" y2="${H - padB}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="2 2" />
                <circle cx="${bxCur.toFixed(1)}" cy="${toY(cur.w4).toFixed(1)}" r="4" fill="#d97706" />
                <circle cx="${bxCur.toFixed(1)}" cy="${toY(cur.fp8).toFixed(1)}" r="4" fill="#059669" />
                <circle cx="${bxCur.toFixed(1)}" cy="${toY(cur.bf16).toFixed(1)}" r="4" fill="#4338ca" />
              </svg>
            </div>
            <div class="wx-legend">
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#059669"></i>FP8 (W8A8)</span>
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#d97706"></i>W4A16 (AWQ)</span>
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#4338ca"></i>BF16 (W16A16)</span>
              <span class="wx-legend-item"><i class="wx-legend-dot" style="background:var(--danger)"></i>算力反超拐点 B*</span>
            </div>
          </div>
        </div>
      `;

      body.querySelectorAll('[data-qs-gpu]').forEach((b) => {
        b.addEventListener('click', () => {
          st.gpuKey = b.dataset.qsGpu;
          render();
        });
      });
      body.querySelectorAll('[data-qs-p]').forEach((b) => {
        b.addEventListener('click', () => {
          st.paramsB = Number(b.dataset.qsP);
          render();
        });
      });
      body.querySelector('[data-qs-b]').addEventListener('input', (e) => {
        st.batchLog2 = Number(e.target.value);
        render();
      });
    } else {
      // Tab B: Speculative Decoding
      const cur = specSpeedup(st.alpha, st.gamma, st.costRatio);
      let bestG = 1;
      let bestS = 0;
      const curvePts = [];
      for (let g = 1; g <= 12; g += 1) {
        const r = specSpeedup(st.alpha, g, st.costRatio);
        curvePts.push({ g, s: r.speedup });
        if (r.speedup > bestS) {
          bestS = r.speedup;
          bestG = g;
        }
      }

      // Deterministic pseudo-random sample strip for visual clarity
      const toks = [];
      let rejected = false;
      for (let i = 1; i <= st.gamma; i += 1) {
        const u = Math.abs(Math.sin(st.sampleSeed * 37.7 + i * 19.3)) % 1;
        if (!rejected && u < st.alpha) {
          toks.push({ label: `d${i} ✓`, cls: 'wx-tok-pill--acc' });
        } else if (!rejected) {
          rejected = true;
          toks.push({ label: `d${i} ✗`, cls: 'wx-tok-pill--rej' });
          toks.push({ label: `Target 修正词 +1`, cls: 'wx-tok-pill--bonus' });
        } else {
          toks.push({ label: `d${i} 丢弃`, cls: 'wx-tok-pill--drop' });
        }
      }
      if (!rejected) toks.push({ label: `Target Bonus +1`, cls: 'wx-tok-pill--bonus' });

      // SVG Speedup vs gamma
      const W = 450;
      const H = 195;
      const padL = 40;
      const padR = 14;
      const padT = 18;
      const padB = 26;
      const maxS = Math.max(4, bestS * 1.18);
      const toX = (g) => padL + ((g - 1) / 11) * (W - padL - padR);
      const toY = (s) => padT + (1 - clamp(s, 0, maxS) / maxS) * (H - padT - padB);
      const linePts = curvePts.map((p) => `${toX(p.g).toFixed(1)},${toY(p.s).toFixed(1)}`).join(' ');
      const y1 = toY(1);

      body.innerHTML = `
        <div class="widget-grid widget-grid--2">
          <div class="widget-controls">
            <label class="widget-slider">
              <div class="widget-slider__row"><span>草稿 Token 接受率 α</span><strong>${st.alpha.toFixed(2)}</strong></div>
              <input type="range" min="0.1" max="0.95" step="0.01" value="${st.alpha}" data-qs-sp="alpha" />
            </label>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>草稿前瞻步长 γ (lookahead tokens)</span><strong>γ = ${st.gamma}</strong></div>
              <input type="range" min="1" max="12" step="1" value="${st.gamma}" data-qs-sp="gamma" />
            </label>
            <label class="widget-slider">
              <div class="widget-slider__row"><span>草稿/目标步耗时比 c = T_draft / T_target</span><strong>${st.costRatio.toFixed(2)}</strong></div>
              <input type="range" min="0.02" max="0.35" step="0.01" value="${st.costRatio}" data-qs-sp="costRatio" />
            </label>

            <div class="widget-kpi-grid">
              <div class="widget-kpi"><span>期望生成 Token E[τ]</span><strong style="color:var(--accent)">${cur.expTok.toFixed(2)} tok/步</strong></div>
              <div class="widget-kpi"><span>理论加速比 S(α,γ,c)</span><strong style="color:${cur.speedup >= 1 ? 'var(--mastered)' : 'var(--danger)'}">${cur.speedup.toFixed(2)}×</strong></div>
              <div class="widget-kpi"><span>最优步长 γ*</span><strong>γ* = ${bestG} (${bestS.toFixed(2)}×)</strong></div>
              <div class="widget-kpi"><span>无损性保证</span><strong style="color:var(--mastered)">100% 同分布</strong></div>
            </div>

            <div class="wx-row wx-row--between">
              <span class="widget-subhead" style="margin:0">单次并行校验模拟 (Target 1 次前向校验 γ 个草稿)</span>
              <button type="button" class="widget-chip widget-chip--sm is-active" data-qs-resample>🎲 重新采样校验</button>
            </div>
            <div class="wx-tok-strip">${toks.map((t) => `<span class="wx-tok-pill ${t.cls}">${t.label}</span>`).join('')}</div>
          </div>

          <div class="widget-viz">
            <div class="widget-subhead">加速比 S(γ) = (1 - α^(γ+1)) / ((1 - α)(γ·c + 1)) 曲线</div>
            <div class="wx-svg-box">
              <svg class="wx-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
                <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
                <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
                <line x1="${padL}" y1="${y1.toFixed(1)}" x2="${W - padR}" y2="${y1.toFixed(1)}" stroke="var(--danger)" stroke-dasharray="4 3" />
                <text x="${W - padR}" y="${(y1 - 4).toFixed(1)}" text-anchor="end" font-size="9.5" fill="var(--danger)" font-family="var(--mono)">1.0× 基准线 (低于此线为负加速!)</text>
                <polyline fill="none" stroke="var(--accent)" stroke-width="2.5" points="${linePts}" />
                ${curvePts
                  .map(
                    (p) =>
                      `<circle cx="${toX(p.g).toFixed(1)}" cy="${toY(p.s).toFixed(1)}" r="${p.g === st.gamma ? 5.5 : p.g === bestG ? 4.5 : 3}" fill="${p.g === st.gamma ? 'var(--mastered)' : p.g === bestG ? 'var(--learning)' : 'var(--accent)'}" /><text x="${toX(p.g).toFixed(1)}" y="${H - 9}" text-anchor="middle" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">${p.g}</text>`
                  )
                  .join('')}
                <text x="6" y="${padT + 8}" font-size="9.5" fill="var(--ink-muted)" font-family="var(--mono)">${maxS.toFixed(1)}×</text>
              </svg>
            </div>
            <div class="widget-note">
              💡 <strong>为什么 γ 不是越大越好？</strong> 分子 <code>E[τ]</code> 随 γ 指数饱和于 <code>1/(1-α)</code>，而分母草稿串行开销 <code>γ·c</code> 线性增长！当 <code>α</code> 较低或草稿模型太重 (<code>c</code> 偏大) 时，过大的 γ 会拉低速度甚至跌破 <code>1.0×</code>。
            </div>
          </div>
        </div>
      `;

      body.querySelectorAll('[data-qs-sp]').forEach((inp) => {
        inp.addEventListener('input', () => {
          st[inp.dataset.qsSp] = Number(inp.value);
          render();
        });
      });
      body.querySelector('[data-qs-resample]').addEventListener('click', () => {
        st.sampleSeed += 1;
        render();
      });
    }
  }

  container.querySelectorAll('[data-qs-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      st.tab = btn.dataset.qsTab;
      render();
    });
  });

  render();
}

/* ============================================================================
 * 12. PD-Disaggregated SLO & 4-Replica Prefix-Aware Router Simulator
 * ========================================================================== */
function mountPdDisaggRouterSim(container, meta) {
  const SESSIONS = [
    { id: 'S1', name: 'Repo-A 编码 Agent', prefixTokens: 8000, color: '#4338ca' },
    { id: 'S2', name: 'SQL 分析 Agent', prefixTokens: 6000, color: '#059669' },
    { id: 'S3', name: 'RAG 文档 Agent', prefixTokens: 10000, color: '#d97706' },
  ];

  const st = {
    promptLen: 8192,
    qps: 12,
    burstPct: 30,
    // 4-replica cluster state
    policy: 'prefix', // 'rr' | 'prefix'
    rrCursor: 0,
    replicas: Array.from({ length: 4 }, (_, i) => ({ id: i, cache: [], reqs: 0, lastStatus: '' })),
    totalReqs: 0,
    hits: 0,
    savedTokens: 0,
    lastLog: '点击下方按钮向 4 副本集群派发多轮 Agent 请求，对比 Round-Robin 与 Prefix-Aware 命中率。',
  };

  function dispatchReq(sessionIdx) {
    const sess = SESSIONS[sessionIdx];
    let targetIdx = 0;
    if (st.policy === 'rr') {
      targetIdx = st.rrCursor % 4;
      st.rrCursor += 1;
    } else {
      // Prefix-Aware: find replica holding this session prefix; else pick least-loaded replica
      const hitIdx = st.replicas.findIndex((r) => r.cache.includes(sess.id));
      if (hitIdx >= 0) {
        targetIdx = hitIdx;
      } else {
        targetIdx = st.replicas.reduce((best, r, i) => (r.reqs < st.replicas[best].reqs ? i : best), 0);
      }
    }

    st.replicas.forEach((r) => {
      r.lastStatus = '';
    });
    const rep = st.replicas[targetIdx];
    rep.reqs += 1;
    st.totalReqs += 1;

    const isHit = rep.cache.includes(sess.id);
    if (isHit) {
      st.hits += 1;
      st.savedTokens += sess.prefixTokens;
      rep.lastStatus = 'hit';
      // Refresh LRU
      rep.cache = rep.cache.filter((x) => x !== sess.id).concat(sess.id);
      st.lastLog = `✓ [${st.policy === 'prefix' ? 'Prefix-Aware' : 'Round-Robin'}] ${sess.id} → Replica #${rep.id}：KV Prefix 命中！省去 ${sess.prefixTokens.toLocaleString()} tok Prefill 计算。`;
    } else {
      rep.lastStatus = 'miss';
      if (rep.cache.length >= 2) rep.cache.shift();
      rep.cache.push(sess.id);
      st.lastLog = `⚠ [${st.policy === 'prefix' ? 'Prefix-Aware' : 'Round-Robin'}] ${sess.id} → Replica #${rep.id}：Prefix 未命中！被迫重新 Prefill ${sess.prefixTokens.toLocaleString()} tokens。`;
    }
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · PD DISAGGREGATION & PREFIX-AWARE ROUTING</span>
          <h3 class="widget-title">${esc(meta.title || 'Prefill-Decode 分离 SLO 与集群 Prefix-Aware 路由模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '左侧对比 Colocated / Chunked Prefill / PD 分离的 TTFT & TPOT 尾延迟；右侧实时派发请求对比 4 副本 Prefix Cache 命中率')}</p>
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="wx-panel wx-stack">
          <div class="widget-subhead">① Colocated vs Chunked Prefill vs PD 分离（TTFT≤500ms · TPOT≤40ms）</div>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>平均输入 Prompt 长度 L_in</span><strong data-pd-out="len">8192 tok</strong></div>
            <input type="range" min="1024" max="16384" step="1024" value="${st.promptLen}" data-pd-in="len" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>集群并发负载 QPS</span><strong data-pd-out="qps">12 req/s</strong></div>
            <input type="range" min="2" max="24" step="2" value="${st.qps}" data-pd-in="qps" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>长上下文突发比例</span><strong data-pd-out="burst">30%</strong></div>
            <input type="range" min="0" max="60" step="10" value="${st.burstPct}" data-pd-in="burst" />
          </label>
          <div class="wx-table-wrap">
            <table class="wx-mini-table">
              <thead><tr><th>服务架构</th><th>P99 TTFT</th><th>P99 TPOT (ITL)</th><th>SLO 达标</th></tr></thead>
              <tbody data-pd-table></tbody>
            </table>
          </div>
          <div class="widget-note" data-pd-note></div>
        </div>

        <div class="wx-panel wx-stack">
          <div class="wx-row wx-row--between">
            <span class="widget-subhead" style="margin:0">② 4-Replica 集群路由策略对比</span>
            <div class="wx-tabs">
              <button type="button" class="wx-tab" data-pd-pol="rr">Round-Robin</button>
              <button type="button" class="wx-tab is-active" data-pd-pol="prefix">Prefix-Aware</button>
            </div>
          </div>

          <div class="wx-row">
            <button type="button" class="widget-chip widget-chip--sm" data-pd-send="0">+发 S1 (8K)</button>
            <button type="button" class="widget-chip widget-chip--sm" data-pd-send="1">+发 S2 (6K)</button>
            <button type="button" class="widget-chip widget-chip--sm" data-pd-send="2">+发 S3 (10K)</button>
            <button type="button" class="widget-chip widget-chip--sm is-active" data-pd-burst>⚡ 突发 12 请求</button>
            <button type="button" class="widget-chip widget-chip--sm" data-pd-reset>↺ 重置</button>
          </div>

          <div class="wx-replica-grid" data-pd-replicas></div>
          <div class="widget-kpi-grid" data-pd-rkpis></div>
          <div class="widget-log" style="margin-top:0" data-pd-log></div>
        </div>
      </div>
    </div>
  `;

  function render() {
    container.querySelector('[data-pd-out="len"]').textContent = `${st.promptLen} tok`;
    container.querySelector('[data-pd-out="qps"]').textContent = `${st.qps} req/s`;
    container.querySelector('[data-pd-out="burst"]').textContent = `${st.burstPct}%`;

    // Analytical P99 TTFT & TPOT models (4xH100 equivalent)
    const prefillBaseMs = (st.promptLen / 1024) * 38; // ~38ms per 1K tokens
    const loadFactor = 1 + (st.qps / 22) * (1 + st.burstPct / 80);
    // Colocated: long prefill directly freezes active decode batches!
    const colTtft = prefillBaseMs * loadFactor;
    const colTpot = 22 + prefillBaseMs * (0.45 + st.burstPct / 100);
    // Chunked Prefill: bounds ITL interference, slight TTFT overhead from chunk scheduling
    const chkTtft = prefillBaseMs * loadFactor * 1.18;
    const chkTpot = 24 + 12 * (st.qps / 24) + (st.burstPct / 60) * 14;
    // PD-Disagg: isolated Prefill & Decode pools + RDMA KV transfer (~1.6ms per 1K tokens on 400Gbps IB)
    const kvXferMs = (st.promptLen / 1024) * 1.8;
    const disTtft = prefillBaseMs * (0.85 + st.qps / 35) + kvXferMs;
    const disTpot = 18 + 9 * (st.qps / 24);

    const rows = [
      { name: 'Colocated (传统混部)', ttft: colTtft, tpot: colTpot },
      { name: 'Chunked Prefill', ttft: chkTtft, tpot: chkTpot },
      { name: 'PD-Disaggregated (2P2D)', ttft: disTtft, tpot: disTpot },
    ];

    container.querySelector('[data-pd-table]').innerHTML = rows
      .map((r) => {
        const okT = r.ttft <= 500;
        const okI = r.tpot <= 40;
        const okAll = okT && okI;
        return `<tr class="${okAll ? 'is-ok' : 'is-danger'}">
          <td>${esc(r.name)}</td>
          <td style="color:${okT ? 'var(--mastered)' : 'var(--danger)'}">${Math.round(r.ttft)} ms</td>
          <td style="color:${okI ? 'var(--mastered)' : 'var(--danger)'}">${Math.round(r.tpot)} ms</td>
          <td>${okAll ? '✓ 双达标' : !okI ? '✗ Decode 卡顿' : '✗ TTFT 超标'}</td>
        </tr>`;
      })
      .join('');

    container.querySelector('[data-pd-note]').textContent = `当前 L_in=${st.promptLen} tok：PD 分离仅额外引入 ~${kvXferMs.toFixed(1)} ms RDMA KV 传输开销，即可彻底消除 Colocated 混部下长 Prefill 阻塞 Decode 引起的 ${Math.round(colTpot)} ms ITL 尖刺。`;

    // 4-Replica UI
    container.querySelectorAll('[data-pd-pol]').forEach((b) => b.classList.toggle('is-active', b.dataset.pdPol === st.policy));
    container.querySelector('[data-pd-replicas]').innerHTML = st.replicas
      .map(
        (r) => `
        <div class="wx-replica-card ${r.lastStatus === 'hit' ? 'is-hit' : r.lastStatus === 'miss' ? 'is-miss' : ''}">
          <div class="wx-row wx-row--between" style="font-size:12px;font-family:var(--mono)">
            <strong>Replica #${r.id}</strong>
            <span class="wx-badge ${r.lastStatus === 'hit' ? 'wx-badge--ok' : r.lastStatus === 'miss' ? 'wx-badge--warn' : ''}">${r.lastStatus ? r.lastStatus.toUpperCase() : `${r.reqs} reqs`}</span>
          </div>
          <div class="wx-prefix-tags">
            ${
              r.cache.length
                ? r.cache
                    .map((sid) => {
                      const s = SESSIONS.find((x) => x.id === sid);
                      return `<span class="wx-badge" style="border-color:${s.color};color:${s.color}">KV:${sid}</span>`;
                    })
                    .join('')
                : '<span style="font-size:11px;color:var(--ink-muted)">KV Cache 空</span>'
            }
          </div>
        </div>`
      )
      .join('');

    const hitRate = st.totalReqs ? ((st.hits / st.totalReqs) * 100).toFixed(1) : '0.0';
    container.querySelector('[data-pd-rkpis]').innerHTML = `
      <div class="widget-kpi"><span>集群 Prefix 命中率</span><strong style="color:${Number(hitRate) >= 50 ? 'var(--mastered)' : 'var(--danger)'}">${hitRate}% (${st.hits}/${st.totalReqs})</strong></div>
      <div class="widget-kpi"><span>省去重复 Prefill</span><strong style="color:var(--accent)">${(st.savedTokens / 1000).toFixed(1)}K tokens</strong></div>
    `;
    container.querySelector('[data-pd-log]').textContent = st.lastLog;
  }

  container.querySelector('[data-pd-in="len"]').addEventListener('input', (e) => {
    st.promptLen = Number(e.target.value);
    render();
  });
  container.querySelector('[data-pd-in="qps"]').addEventListener('input', (e) => {
    st.qps = Number(e.target.value);
    render();
  });
  container.querySelector('[data-pd-in="burst"]').addEventListener('input', (e) => {
    st.burstPct = Number(e.target.value);
    render();
  });
  container.querySelectorAll('[data-pd-pol]').forEach((b) => {
    b.addEventListener('click', () => {
      st.policy = b.dataset.pdPol;
      st.rrCursor = 0;
      st.replicas.forEach((r) => {
        r.cache = [];
        r.reqs = 0;
        r.lastStatus = '';
      });
      st.totalReqs = 0;
      st.hits = 0;
      st.savedTokens = 0;
      st.lastLog = `已切换至 ${st.policy === 'prefix' ? 'Prefix-Aware 智能路由' : 'Round-Robin 轮询路由'}，请派发突发请求对比命中率！`;
      render();
    });
  });
  container.querySelectorAll('[data-pd-send]').forEach((b) => {
    b.addEventListener('click', () => {
      dispatchReq(Number(b.dataset.pdSend));
      render();
    });
  });
  container.querySelector('[data-pd-burst]').addEventListener('click', () => {
    const pattern = [0, 1, 2, 0, 1, 2, 0, 0, 1, 2, 1, 0];
    pattern.forEach((idx) => dispatchReq(idx));
    render();
  });
  container.querySelector('[data-pd-reset]').addEventListener('click', () => {
    st.rrCursor = 0;
    st.replicas.forEach((r) => {
      r.cache = [];
      r.reqs = 0;
      r.lastStatus = '';
    });
    st.totalReqs = 0;
    st.hits = 0;
    st.savedTokens = 0;
    st.lastLog = '已清空全部 4 个副本的 Prefix KV Cache。';
    render();
  });

  render();
}

/* ============================================================================
 * 13. MCP & A2A Dual-Protocol JSON-RPC 2.0 Wire-Frame Stepper
 * ========================================================================== */
function mountMcpA2aInspector(container, meta) {
  const st = {
    proto: 'mcp', // 'mcp' | 'a2a'
    step: 0,
    mcpToolErr: false,
    a2aInputReq: false,
  };

  function getSteps() {
    if (st.proto === 'mcp') {
      return [
        {
          short: '1. initialize',
          dir: 'C → S',
          title: '能力协商握手 (initialize)',
          note: 'Host/Client 建立连接后首先发送 JSON-RPC 2.0 initialize 请求，声明协议版本与客户端能力。',
          req: {
            jsonrpc: '2.0',
            id: 1,
            method: 'initialize',
            params: {
              protocolVersion: '2025-03-26',
              capabilities: { sampling: {}, roots: { listChanged: true } },
              clientInfo: { name: 'agent-host', version: '2.1.0' },
            },
          },
          res: {
            jsonrpc: '2.0',
            id: 1,
            result: {
              protocolVersion: '2025-03-26',
              capabilities: { tools: { listChanged: true }, resources: {} },
              serverInfo: { name: 'postgres-mcp', version: '1.4.0' },
            },
          },
        },
        {
          short: '2. notifications/initialized',
          dir: 'C → S (单向)',
          title: '完成握手确认通知 (无 id 字段)',
          note: 'JSON-RPC Notification 不含 id 字段，服务端严禁回复 Response；至此 MCP Session 进入就绪态。',
          req: {
            jsonrpc: '2.0',
            method: 'notifications/initialized',
          },
          res: {
            _transport: 'No response expected (JSON-RPC 2.0 Notification)',
          },
        },
        {
          short: '3. tools/list',
          dir: 'C ↔ S',
          title: '动态发现工具契约 (tools/list)',
          note: '服务端返回所有可用工具的强类型 JSON Schema，供 Host 注入模型 Context（注意保持顺序稳定以命中 Prefix Cache）。',
          req: { jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} },
          res: {
            jsonrpc: '2.0',
            id: 2,
            result: {
              tools: [
                {
                  name: 'query_sql',
                  description: 'Execute read-only SQL query against analytics DB',
                  inputSchema: {
                    type: 'object',
                    properties: { sql: { type: 'string' }, limit: { type: 'integer', default: 50 } },
                    required: ['sql'],
                  },
                },
              ],
            },
          },
        },
        {
          short: '4. tools/call',
          dir: 'C ↔ S',
          title: st.mcpToolErr ? '工具执行失败 (isError: true 自愈语义!)' : '结构化工具执行 (tools/call)',
          note: st.mcpToolErr
            ? '关键协议规范：SQL 业务报错仍返回 JSON-RPC result（而非顶层 error），通过 isError: true 让 LLM 读懂报错并自我修正 SQL！'
            : 'Host 校验参数符合 JSON Schema 后发往 MCP Server，返回多模态 content 数组与 isError: false。',
          req: {
            jsonrpc: '2.0',
            id: 3,
            method: 'tools/call',
            params: {
              name: 'query_sql',
              arguments: {
                sql: st.mcpToolErr
                  ? 'SELECT count(*) FROM orders WHERE ord_date > NOW()'
                  : 'SELECT count(*) FROM orders WHERE created_at > NOW() - INTERVAL \'7 days\'',
              },
            },
          },
          res: st.mcpToolErr
            ? {
                jsonrpc: '2.0',
                id: 3,
                result: {
                  isError: true,
                  content: [
                    {
                      type: 'text',
                      text: "PGError: column 'ord_date' does not exist. Hint: did you mean 'created_at'?",
                    },
                  ],
                },
              }
            : {
                jsonrpc: '2.0',
                id: 3,
                result: {
                  isError: false,
                  content: [{ type: 'text', text: '{"count": 14208, "latency_ms": 18}' }],
                },
              },
        },
      ];
    }

    // A2A Protocol
    return [
      {
        short: '1. /.well-known/agent.json',
        dir: 'HTTP GET',
        title: '发现远端 Agent Card (/.well-known/agent.json)',
        note: '水平跨 Agent 发现机制：Orchestrator 拉取标准 Agent Card，获知技能列表、流式支持与鉴权方式，无需暴露内部 Prompt/Tools。',
        req: {
          http: 'GET /.well-known/agent.json HTTP/1.1',
          host: 'profiler-agent.internal',
          accept: 'application/json',
        },
        res: {
          name: 'GPU-Kernel-Profiler-Agent',
          url: 'https://profiler-agent.internal/a2a',
          version: '1.0.0',
          capabilities: { streaming: true, pushNotifications: false },
          skills: [{ id: 'nsight-triage', name: 'CUDA Roofline & Kernel Triage' }],
        },
      },
      {
        short: '2. tasks/send',
        dir: 'C → A',
        title: '委派长时异步任务 (tasks/send)',
        note: '基于 JSON-RPC 2.0 创建带唯一 id 的 Task，支持异步长时执行与上下文 sessionId 绑定。',
        req: {
          jsonrpc: '2.0',
          id: 'req-101',
          method: 'tasks/send',
          params: {
            id: 'task-891',
            sessionId: 'sess-42',
            message: {
              role: 'user',
              parts: [{ type: 'text', text: 'Analyze Nsight trace trace_h100.qdrep for decode bottlenecks.' }],
            },
          },
        },
        res: {
          jsonrpc: '2.0',
          id: 'req-101',
          result: {
            id: 'task-891',
            status: { state: 'submitted', timestamp: '2026-12-02T08:10:01Z' },
          },
        },
      },
      {
        short: '3. state: working',
        dir: 'A → C (SSE)',
        title: '任务状态机推进 → working',
        note: '远端 Agent 内部自主调用自己的私有 MCP 工具剖析 Trace，仅对外同步标准化状态流转事件。',
        req: { jsonrpc: '2.0', id: 'req-102', method: 'tasks/get', params: { id: 'task-891' } },
        res: {
          jsonrpc: '2.0',
          id: 'req-102',
          result: {
            id: 'task-891',
            status: {
              state: 'working',
              message: { role: 'agent', parts: [{ type: 'text', text: 'Inspecting FlashDecoding kernel occupancy (68%)...' }] },
            },
          },
        },
      },
      {
        short: '4. artifact',
        dir: 'A → C',
        title: '产出结构化交付物 (Artifact)',
        note: 'A2A 将中间思考与最终可消费交付物解耦，通过 Artifact 传递结构化 JSON/图表/代码补丁。',
        req: { _event: 'SSE TaskArtifactUpdateEvent (task-891)' },
        res: {
          id: 'task-891',
          artifact: {
            name: 'bottleneck-report.json',
            parts: [
              {
                type: 'data',
                data: { primary_bound: 'HBM_BANDWIDTH', achieved_bw_tbs: 2.81, recommendation: 'Enable FP8 KV cache + Split-K' },
              },
            ],
          },
        },
      },
      {
        short: st.a2aInputReq ? '5. input-required' : '5. completed',
        dir: 'A → C',
        title: st.a2aInputReq ? '挂起等待补充信息 (input-required)' : '任务终态收敛 (completed)',
        note: st.a2aInputReq
          ? '若需人类审批或缺少参数，任务进入 input-required 暂停态，主 Orchestrator 可携带同 taskId 续传！'
          : 'Task 进入终态 completed，主 Agent 合并 Artifact 继续顶层编排。MCP 管「纵向接工具」，A2A 管「横向协同 Agent」。',
        req: { jsonrpc: '2.0', id: 'req-103', method: 'tasks/get', params: { id: 'task-891' } },
        res: {
          jsonrpc: '2.0',
          id: 'req-103',
          result: {
            id: 'task-891',
            status: {
              state: st.a2aInputReq ? 'input-required' : 'completed',
              message: {
                role: 'agent',
                parts: [
                  {
                    type: 'text',
                    text: st.a2aInputReq
                      ? 'Confirm whether FP8 KV quantization accuracy drop (<0.2%) is approved for production rollout?'
                      : 'Root-cause analysis finished; see attached bottleneck-report.json artifact.',
                  },
                ],
              },
            },
          },
        },
      },
    ];
  }

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · MCP & A2A WIRE PROTOCOL</span>
          <h3 class="widget-title">${esc(meta.title || 'MCP 与 A2A 双协议 JSON-RPC 2.0 报文步进剖析器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '单步检验 MCP 纵向工具调用与 A2A 横向 Agent 协作生命周期，实时查看真实 JSON-RPC 2.0 线缆帧与错误/挂起分支')}</p>
        </div>
        <div class="wx-tabs" data-ma-protos>
          <button type="button" class="wx-tab is-active" data-ma-proto="mcp">MCP (Agent ↔ Tool)</button>
          <button type="button" class="wx-tab" data-ma-proto="a2a">A2A (Agent ↔ Agent)</button>
        </div>
      </div>

      <div class="wx-stack">
        <div class="wx-row wx-row--between">
          <div class="wx-step-rail" style="margin:0" data-ma-rail></div>
          <div class="wx-row">
            <button type="button" class="widget-chip widget-chip--sm" data-ma-nav="prev">◀ 上一步</button>
            <button type="button" class="widget-chip widget-chip--sm is-active" data-ma-nav="next">▶ 下一步</button>
          </div>
        </div>

        <div class="wx-row" data-ma-toggles></div>

        <div class="wx-svg-box" data-ma-seq></div>

        <div class="widget-grid widget-grid--2">
          <div>
            <div class="widget-subhead" data-ma-req-lbl>Request Wire Frame</div>
            <pre class="wx-json-pre" data-ma-req></pre>
          </div>
          <div>
            <div class="widget-subhead" data-ma-res-lbl>Response / Event Wire Frame</div>
            <pre class="wx-json-pre" data-ma-res></pre>
          </div>
        </div>

        <div class="wx-alert wx-alert--info" style="margin-top:0" data-ma-note></div>
      </div>
    </div>
  `;

  function render() {
    const steps = getSteps();
    if (st.step >= steps.length) st.step = steps.length - 1;
    const cur = steps[st.step];

    container.querySelectorAll('[data-ma-proto]').forEach((b) => b.classList.toggle('is-active', b.dataset.maProto === st.proto));

    container.querySelector('[data-ma-rail]').innerHTML = steps
      .map((s, idx) => `<button type="button" class="wx-step-btn ${idx === st.step ? 'is-active' : ''}" data-ma-jump="${idx}">${esc(s.short)}</button>`)
      .join('');

    container.querySelector('[data-ma-toggles]').innerHTML =
      st.proto === 'mcp'
        ? `<label class="widget-toggle"><input type="checkbox" data-ma-err ${st.mcpToolErr ? 'checked' : ''} /><span>模拟 <code>tools/call</code> 业务报错（触发 <code>result.isError: true</code> 而非 RPC 崩溃）</span></label>`
        : `<label class="widget-toggle"><input type="checkbox" data-ma-inreq ${st.a2aInputReq ? 'checked' : ''} /><span>切换 Step 5 为 <code>input-required</code> 人工审批挂起态</span></label>`;

    // Sequence Diagram SVG
    const leftLbl = st.proto === 'mcp' ? 'Agent Host (MCP Client)' : 'Orchestrator Agent';
    const rightLbl = st.proto === 'mcp' ? 'Tool Server (MCP Server)' : 'Remote Specialist Agent';
    const rowH = 26;
    const svgH = 44 + steps.length * rowH;
    const arrows = steps
      .map((s, idx) => {
        const y = 44 + idx * rowH;
        const isAct = idx === st.step;
        const rev = s.dir.startsWith('A →');
        const col = isAct ? (st.mcpToolErr && idx === 3 && st.proto === 'mcp' ? 'var(--danger)' : 'var(--accent)') : 'var(--border-strong)';
        const sw = isAct ? 2.4 : 1.3;
        return `
          <line x1="${rev ? 390 : 110}" y1="${y}" x2="${rev ? 116 : 384}" y2="${y}" stroke="${col}" stroke-width="${sw}" />
          <polygon points="${rev ? `110,${y} 120,${y - 4} 120,${y + 4}` : `390,${y} 380,${y - 4} 380,${y + 4}`}" fill="${col}" />
          <text x="250" y="${y - 6}" text-anchor="middle" font-size="10.5" font-weight="${isAct ? 700 : 500}" fill="${isAct ? col : 'var(--ink-secondary)'}" font-family="var(--mono)">${esc(s.short)} (${esc(s.dir)})</text>
        `;
      })
      .join('');

    container.querySelector('[data-ma-seq]').innerHTML = `
      <svg class="wx-svg" viewBox="0 0 500 ${svgH}" xmlns="http://www.w3.org/2000/svg">
        <rect x="20" y="6" width="180" height="24" rx="6" fill="var(--accent-soft)" stroke="var(--accent-border)" />
        <text x="110" y="22" text-anchor="middle" font-size="11" font-weight="700" fill="var(--accent)" font-family="var(--mono)">${leftLbl}</text>
        <rect x="300" y="6" width="180" height="24" rx="6" fill="var(--mastered-bg)" stroke="var(--mastered)" />
        <text x="390" y="22" text-anchor="middle" font-size="11" font-weight="700" fill="var(--mastered)" font-family="var(--mono)">${rightLbl}</text>
        <line x1="110" y1="30" x2="110" y2="${svgH - 6}" stroke="var(--border-strong)" stroke-dasharray="4 3" />
        <line x1="390" y1="30" x2="390" y2="${svgH - 6}" stroke="var(--border-strong)" stroke-dasharray="4 3" />
        ${arrows}
      </svg>
    `;

    container.querySelector('[data-ma-req-lbl]').textContent = `▶ ${cur.title} · Request (${cur.dir})`;
    container.querySelector('[data-ma-res-lbl]').textContent = `◀ Response / Event Frame`;
    container.querySelector('[data-ma-req]').textContent = JSON.stringify(cur.req, null, 2);
    container.querySelector('[data-ma-res]').textContent = JSON.stringify(cur.res, null, 2);
    container.querySelector('[data-ma-note]').textContent = cur.note;

    container.querySelectorAll('[data-ma-jump]').forEach((b) => {
      b.addEventListener('click', () => {
        st.step = Number(b.dataset.maJump);
        render();
      });
    });

    const errCb = container.querySelector('[data-ma-err]');
    if (errCb) {
      errCb.addEventListener('change', (e) => {
        st.mcpToolErr = e.target.checked;
        st.step = 3;
        render();
      });
    }
    const inReqCb = container.querySelector('[data-ma-inreq]');
    if (inReqCb) {
      inReqCb.addEventListener('change', (e) => {
        st.a2aInputReq = e.target.checked;
        st.step = 4;
        render();
      });
    }
  }

  container.querySelectorAll('[data-ma-proto]').forEach((b) => {
    b.addEventListener('click', () => {
      st.proto = b.dataset.maProto;
      st.step = 0;
      render();
    });
  });

  container.querySelectorAll('[data-ma-nav]').forEach((b) => {
    b.addEventListener('click', () => {
      const steps = getSteps();
      if (b.dataset.maNav === 'prev') st.step = (st.step - 1 + steps.length) % steps.length;
      else st.step = (st.step + 1) % steps.length;
      render();
    });
  });

  render();
}

/* ============================================================================
 * 14. Context Token Budget Compiler & RRF Hybrid Rank Fusion Simulator
 * ========================================================================== */
function mountContextBudgetSim(container, meta) {
  const WINDOWS = [8192, 32768, 131072];

  const st = {
    windowTok: 32768,
    sysTok: 2500,
    toolTok: 5500,
    histTok: 14000,
    ragTok: 6500,
    outTok: 4096,
    dynamicPrefix: false, // true => breaks KV Prefix Cache!
    externalizeObs: false, // true => offloads large tool outputs (>2K tok) -> saves ~45% history!
    // RRF Hybrid Search Calculator
    rrfK: 60,
    docs: [
      { id: 'D1', title: 'PagedAttention 块表源码', rVec: 1, rBm25: 5 },
      { id: 'D2', title: 'vLLM --enable-prefix-caching 参数', rVec: 4, rBm25: 1 },
      { id: 'D3', title: 'RadixAttention 前缀树论文', rVec: 2, rBm25: 2 },
      { id: 'D4', title: 'FlashAttention SRAM 分块推导', rVec: 3, rBm25: 8 },
      { id: 'D5', title: 'ErrorCode: KV_CACHE_OOM_503', rVec: 9, rBm25: 3 },
    ],
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · CONTEXT COMPILER & RRF HYBRID SEARCH</span>
          <h3 class="widget-title">${esc(meta.title || 'Agent 上下文 Token 预算编译器与 RRF 混合检索模拟器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '左侧编排 5 段 Token 预算、Prefix Cache 稳定性与大输出外置化；右侧动态调秩演练 RRF = 1/(k+r_vec) + 1/(k+r_bm25)')}</p>
        </div>
        <div class="widget-presets">
          ${WINDOWS.map((w) => `<button type="button" class="widget-chip ${w === st.windowTok ? 'is-active' : ''}" data-cb-win="${w}">${w / 1024}K 窗口</button>`).join('')}
        </div>
      </div>

      <div class="widget-grid widget-grid--2">
        <div class="wx-panel wx-stack">
          <div class="widget-subhead">① Context Token Budget Compiler（总预算与前缀缓存保护）</div>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>System Prompt (固定前缀)</span><strong data-cb-out="sysTok">2500</strong></div>
            <input type="range" min="500" max="8000" step="250" value="${st.sysTok}" data-cb-in="sysTok" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>Tool Schemas (MCP 工具定义)</span><strong data-cb-out="toolTok">5500</strong></div>
            <input type="range" min="0" max="16000" step="500" value="${st.toolTok}" data-cb-in="toolTok" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>History Turns (对话与工具输出)</span><strong data-cb-out="histTok">14000</strong></div>
            <input type="range" min="0" max="48000" step="1000" value="${st.histTok}" data-cb-in="histTok" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>RAG Chunks (动态检索上下文)</span><strong data-cb-out="ragTok">6500</strong></div>
            <input type="range" min="0" max="24000" step="500" value="${st.ragTok}" data-cb-in="ragTok" />
          </label>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>Max Output Reserve (输出预留)</span><strong data-cb-out="outTok">4096</strong></div>
            <input type="range" min="1024" max="16384" step="512" value="${st.outTok}" data-cb-in="outTok" />
          </label>

          <label class="widget-toggle">
            <input type="checkbox" data-cb-ext />
            <span><strong>启用大工具输出外置化</strong>（&gt;2K tok 落盘为 Artifact 引用，History 压缩 -45%）</span>
          </label>
          <label class="widget-toggle">
            <input type="checkbox" data-cb-dyn />
            <span><strong>⚠ 在头部动态插入当前时间戳 / 乱序工具</strong>（演示破坏 KV Prefix Cache！）</span>
          </label>

          <div class="wx-stack-bar-wrap" data-cb-bar></div>
          <div class="wx-legend">
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#4338ca"></i>System</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#7c3aed"></i>Tools</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#059669"></i>History</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#d97706"></i>RAG</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:#64748b"></i>Out Reserve</span>
          </div>
          <div class="widget-kpi-grid" data-cb-kpis></div>
          <div data-cb-alert></div>
        </div>

        <div class="wx-panel wx-stack">
          <div class="widget-subhead">② RRF 倒数排名融合 (Dense Vector + Sparse BM25)</div>
          <label class="widget-slider">
            <div class="widget-slider__row"><span>平滑常数 k（越大越平滑，默认 60）</span><strong data-cb-out="k">60</strong></div>
            <input type="range" min="1" max="100" step="1" value="${st.rrfK}" data-cb-in="rrfK" />
          </label>
          <div class="wx-table-wrap">
            <table class="wx-mini-table">
              <thead><tr><th>最终名次</th><th>候选文档</th><th>向量秩 r_v</th><th>BM25秩 r_b</th><th>RRF 得分</th></tr></thead>
              <tbody data-cb-rrf></tbody>
            </table>
          </div>
          <div class="widget-note">
            💡 <strong>为什么工业级 RAG 普遍首选 RRF 而非线性加权分数？</strong> Dense 余弦相似度与 BM25 无界得分量纲不同、难以校准；RRF 仅依赖排名 <code>1/(k + r)</code>，天生免疫异常分值，同时把「语义匹配 (D3)」与「精确错误码字面匹配 (D5)」优雅融合！
          </div>
        </div>
      </div>
    </div>
  `;

  function render() {
    const effHist = st.externalizeObs ? Math.round(st.histTok * 0.55) : st.histTok;
    const total = st.sysTok + st.toolTok + effHist + st.ragTok + st.outTok;
    const overflow = total - st.windowTok;
    const prefixTok = st.sysTok + st.toolTok;
    const prefixHitPct = st.dynamicPrefix ? 0 : Math.round((prefixTok / Math.max(1, total - st.outTok)) * 100);

    container.querySelector('[data-cb-out="sysTok"]').textContent = `${st.sysTok.toLocaleString()} tok`;
    container.querySelector('[data-cb-out="toolTok"]').textContent = `${st.toolTok.toLocaleString()} tok`;
    container.querySelector('[data-cb-out="histTok"]').textContent = st.externalizeObs
      ? `${effHist.toLocaleString()} (已外置省 ${(st.histTok - effHist).toLocaleString()})`
      : `${st.histTok.toLocaleString()} tok`;
    container.querySelector('[data-cb-out="ragTok"]').textContent = `${st.ragTok.toLocaleString()} tok`;
    container.querySelector('[data-cb-out="outTok"]').textContent = `${st.outTok.toLocaleString()} tok`;
    container.querySelector('[data-cb-out="k"]').textContent = `k = ${st.rrfK}`;

    const scaleMax = Math.max(st.windowTok * 1.1, total * 1.05);
    const pct = (v) => (v / scaleMax) * 100;
    const redLeft = (st.windowTok / scaleMax) * 100;
    const mkSeg = (v, col, lbl) =>
      v > 0
        ? `<div class="wx-stack-seg" style="width:${pct(v).toFixed(2)}%;background:${col}" title="${lbl}: ${v} tok">${pct(v) > 9 ? `${(v / 1000).toFixed(1)}K` : ''}</div>`
        : '';

    container.querySelector('[data-cb-bar]').innerHTML = `
      <div class="wx-stack-bar">
        ${mkSeg(st.sysTok, '#4338ca', 'System')}
        ${mkSeg(st.toolTok, '#7c3aed', 'Tool Schemas')}
        ${mkSeg(effHist, '#059669', 'History')}
        ${mkSeg(st.ragTok, '#d97706', 'RAG')}
        ${mkSeg(st.outTok, '#64748b', 'Output Reserve')}
      </div>
      <div class="wx-redline" style="left:${redLeft.toFixed(2)}%"><span class="wx-redline__tag">${st.windowTok / 1024}K 上限</span></div>
    `;

    container.querySelector('[data-cb-kpis]').innerHTML = `
      <div class="widget-kpi"><span>总编排 Token 占用</span><strong style="color:${overflow > 0 ? 'var(--danger)' : 'var(--mastered)'}">${total.toLocaleString()} / ${st.windowTok.toLocaleString()}</strong></div>
      <div class="widget-kpi"><span>KV Prefix Cache 保护</span><strong style="color:${st.dynamicPrefix ? 'var(--danger)' : 'var(--mastered)'}">${st.dynamicPrefix ? '0% (前缀已击穿!)' : `${prefixHitPct}% (${prefixTok.toLocaleString()} tok 复用)`}</strong></div>
    `;

    container.querySelector('[data-cb-alert]').innerHTML =
      overflow > 0
        ? `<div class="wx-alert wx-alert--danger">⚠ 超出上下文窗口 +${overflow.toLocaleString()} tokens！编译器建议：${
            !st.externalizeObs ? '① 开启大工具输出外置化；' : ''
          }② 滑动摘要裁剪最旧 History 轮次；③ 绝不删改头部 System+Tools 以防击穿 KV Prefix Cache！</div>`
        : st.dynamicPrefix
        ? `<div class="wx-alert wx-alert--warn">⚠ KV Prefix Cache 失效！在 Prompt 头部插入动态时间戳或乱序工具定义，导致每次请求首字节全量重算 ${prefixTok.toLocaleString()} tokens，TTFT 与 API 成本暴涨！</div>`
        : `<div class="wx-alert wx-alert--ok">✓ 预算健康（余量 ${(-overflow).toLocaleString()} tok），且固定头部 ${prefixTok.toLocaleString()} tokens 稳定命中 Prefix Cache。</div>`;

    // RRF Table sorted by score descending
    const scored = st.docs
      .map((d) => ({
        ...d,
        score: 1 / (st.rrfK + d.rVec) + 1 / (st.rrfK + d.rBm25),
      }))
      .sort((a, b) => b.score - a.score);

    container.querySelector('[data-cb-rrf]').innerHTML = scored
      .map(
        (d, idx) => `
        <tr class="${idx === 0 ? 'is-ok' : ''}">
          <td><strong>#${idx + 1}</strong></td>
          <td style="font-family:var(--sans)">${esc(d.title)}</td>
          <td>
            <button type="button" class="widget-chip widget-chip--sm" data-rrf-adj="${d.id},rVec,-1">▲</button>
            <strong style="margin:0 3px">${d.rVec}</strong>
            <button type="button" class="widget-chip widget-chip--sm" data-rrf-adj="${d.id},rVec,1">▼</button>
          </td>
          <td>
            <button type="button" class="widget-chip widget-chip--sm" data-rrf-adj="${d.id},rBm25,-1">▲</button>
            <strong style="margin:0 3px">${d.rBm25}</strong>
            <button type="button" class="widget-chip widget-chip--sm" data-rrf-adj="${d.id},rBm25,1">▼</button>
          </td>
          <td><strong style="color:var(--accent)">${d.score.toFixed(4)}</strong></td>
        </tr>`
      )
      .join('');

    container.querySelectorAll('[data-rrf-adj]').forEach((b) => {
      b.addEventListener('click', () => {
        const [id, field, deltaStr] = b.dataset.rrfAdj.split(',');
        const doc = st.docs.find((x) => x.id === id);
        if (doc) doc[field] = clamp(doc[field] + Number(deltaStr), 1, 20);
        render();
      });
    });
  }

  container.querySelectorAll('[data-cb-win]').forEach((b) => {
    b.addEventListener('click', () => {
      st.windowTok = Number(b.dataset.cbWin);
      container.querySelectorAll('[data-cb-win]').forEach((x) => x.classList.toggle('is-active', Number(x.dataset.cbWin) === st.windowTok));
      render();
    });
  });

  ['sysTok', 'toolTok', 'histTok', 'ragTok', 'outTok', 'rrfK'].forEach((k) => {
    container.querySelector(`[data-cb-in="${k}"]`).addEventListener('input', (e) => {
      st[k] = Number(e.target.value);
      render();
    });
  });
  container.querySelector('[data-cb-ext]').addEventListener('change', (e) => {
    st.externalizeObs = e.target.checked;
    render();
  });
  container.querySelector('[data-cb-dyn]').addEventListener('change', (e) => {
    st.dynamicPrefix = e.target.checked;
    render();
  });

  render();
}

/* ============================================================================
 * 15. Multi-Turn Agentic GRPO Trajectory Loss-Mask & Bug Inspector
 * ========================================================================== */
function mountGrpoLossMaskSim(container, meta) {
  const TOKENS = [
    // Prompt (mask=0)
    { t: '<sys>', role: 'prompt', logp: -0.4 },
    { t: 'Solve', role: 'prompt', logp: -1.1 },
    { t: 'GPU', role: 'prompt', logp: -0.9 },
    { t: 'price', role: 'prompt', logp: -0.8 },
    { t: 'via', role: 'prompt', logp: -0.5 },
    { t: 'API', role: 'prompt', logp: -0.7 },
    // Assistant Turn 1 (mask=1)
    { t: '<think>', role: 'asst1', logp: -0.32 },
    { t: 'query', role: 'asst1', logp: -0.64 },
    { t: 'db', role: 'asst1', logp: -0.51 },
    { t: '<call>', role: 'asst1', logp: -0.18 },
    { t: 'get_sku()', role: 'asst1', logp: -0.45 },
    { t: '</call>', role: 'asst1', logp: -0.12 },
    // Tool Observation (mask=0 - Environment Feedback!)
    { t: '<obs>', role: 'obs', logp: -3.2 },
    { t: '{"usd":', role: 'obs', logp: -2.8 },
    { t: '42,', role: 'obs', logp: -4.1 },
    { t: '"err":', role: 'obs', logp: -2.5 },
    { t: 'null}', role: 'obs', logp: -1.9 },
    { t: '</obs>', role: 'obs', logp: -2.1 },
    // Assistant Turn 2 (mask=1)
    { t: '<think>', role: 'asst2', logp: -0.25 },
    { t: 'found', role: 'asst2', logp: -0.48 },
    { t: 'Final:', role: 'asst2', logp: -0.22 },
    { t: '$42', role: 'asst2', logp: -0.35 },
    { t: 'USD', role: 'asst2', logp: -0.29 },
    { t: '<eos>', role: 'asst2', logp: -0.14 },
  ];

  const st = {
    rewards: [1, 0, 1, 0], // G = 4 group rollouts
    selRollout: 0,
    bugShift: false, // Off-by-1 shift bug!
    bugObs: false, // Forgot to mask tool observation tokens!
    selTok: 12, // <obs> boundary token
  };

  container.innerHTML = `
    <div class="widget-card">
      <div class="widget-head">
        <div>
          <span class="widget-kicker">INTERACTIVE LAB · AGENTIC GRPO LOSS MASK DEBUGGER</span>
          <h3 class="widget-title">${esc(meta.title || 'Multi-Turn Agentic GRPO 轨迹 Token Loss Mask 调试器')}</h3>
          <p class="widget-sub">${esc(meta.subtitle || '检验 Prompt / Assistant Turn 1 / Tool Obs / Turn 2 的精确梯度掩码，开关复现 Off-by-1 移位 Bug 与漏掩码环境输出 Bug')}</p>
        </div>
        <div class="widget-presets" data-gr-rollouts></div>
      </div>

      <div class="wx-stack">
        <div class="wx-row wx-row--between">
          <div class="wx-row">
            <label class="widget-toggle wx-panel" style="padding:7px 11px;border-color:color-mix(in srgb, var(--danger) 42%, var(--border))">
              <input type="checkbox" data-gr-bug="shift" />
              <span><strong>🐛 Off-by-1 Shift Bug</strong>（<code>labels[:, 1:]</code> 与 mask 错位 1 格！）</span>
            </label>
            <label class="widget-toggle wx-panel" style="padding:7px 11px;border-color:color-mix(in srgb, var(--danger) 42%, var(--border))">
              <input type="checkbox" data-gr-bug="obs" />
              <span><strong>🐛 Forgot Obs Mask Bug</strong>（忘记将 <code>&lt;obs&gt;</code> 工具返回置 mask=0！）</span>
            </label>
          </div>
          <div class="wx-legend" style="margin:0">
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:var(--ink-muted)"></i>Prompt (m=0)</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:var(--mastered)"></i>Asst Turn (m=1)</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:var(--learning)"></i>Tool Obs (m=0)</span>
            <span class="wx-legend-item"><i class="wx-legend-dot" style="background:var(--danger)"></i>梯度泄露 / 误丢!</span>
          </div>
        </div>

        <div>
          <div class="widget-subhead" data-gr-rtitle>Multi-Turn Rollout #1 Token 序列（点击任意 Token 检查真实 mask 与梯度贡献）</div>
          <div class="wx-grpo-tokens" data-gr-tokens></div>
        </div>

        <div class="widget-grid widget-grid--2">
          <div class="widget-kpi-grid" data-gr-kpis></div>
          <div class="wx-math-box" data-gr-detail></div>
        </div>

        <div data-gr-alert></div>
      </div>
    </div>
  `;

  function computeMasks() {
    const trueMasks = TOKENS.map((tk) => (tk.role === 'asst1' || tk.role === 'asst2' ? 1 : 0));
    let applied = trueMasks.slice();
    if (st.bugObs) {
      applied = TOKENS.map((tk, i) => (tk.role === 'obs' ? 1 : applied[i]));
    }
    if (st.bugShift) {
      // Simulate classic causal LM shift misalignment: mask shifted right by 1 index!
      applied = [0, ...applied.slice(0, -1)];
    }
    return { trueMasks, applied };
  }

  function render() {
    const G = st.rewards.length;
    const mean = st.rewards.reduce((a, b) => a + b, 0) / G;
    const variance = st.rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / G;
    const std = Math.sqrt(variance);
    const adv = std > 1e-6 ? (st.rewards[st.selRollout] - mean) / (std + 1e-6) : 0;

    // Group rollout chips (click to select; click badge to flip reward 0/1)
    container.querySelector('[data-gr-rtitle]').textContent = `Multi-Turn Rollout #${st.selRollout + 1} Token 序列（点击任意 Token 检查真实 mask 与梯度贡献）`;
    container.querySelector('[data-gr-rollouts]').innerHTML = st.rewards
      .map(
        (r, i) =>
          `<button type="button" class="widget-chip ${i === st.selRollout ? 'is-active' : ''}" data-gr-sel="${i}" title="选中 Rollout #${i + 1}；再次点击切换奖励 0/1">R${i + 1}: r=${r}</button>`
      )
      .join('');

    const { trueMasks, applied } = computeMasks();
    let trainCnt = 0;
    let leakCnt = 0;
    let dropCnt = 0;
    let leakedLoss = 0;

    const tokHtml = TOKENS.map((tk, i) => {
      const tm = trueMasks[i];
      const am = applied[i];
      if (am === 1) trainCnt += 1;
      const isLeak = tm === 0 && am === 1;
      const isDrop = tm === 1 && am === 0;
      if (isLeak) {
        leakCnt += 1;
        leakedLoss += Math.abs(-adv * tk.logp);
      }
      if (isDrop) dropCnt += 1;

      const roleCls = tk.role === 'prompt' ? 'wx-grpo-tok--prompt' : tk.role === 'obs' ? 'wx-grpo-tok--obs' : 'wx-grpo-tok--asst';
      const bugCls = isLeak ? 'wx-grpo-tok--leak' : isDrop ? 'wx-grpo-tok--dropped' : '';
      const badge = isLeak ? 'LEAK m=1!' : isDrop ? 'DROP m=0!' : `m=${am}`;

      return `
        <button type="button" class="wx-grpo-tok ${roleCls} ${bugCls} ${i === st.selTok ? 'is-selected' : ''}" data-gr-tok="${i}">
          <span class="wx-grpo-tok__txt">${esc(tk.t)}</span>
          <span class="wx-grpo-tok__meta">#${i} · ${badge}</span>
        </button>`;
    }).join('');

    container.querySelector('[data-gr-tokens]').innerHTML = tokHtml;

    const sel = TOKENS[st.selTok];
    const selTm = trueMasks[st.selTok];
    const selAm = applied[st.selTok];
    const selLoss = -adv * selAm * sel.logp;

    container.querySelector('[data-gr-kpis]').innerHTML = `
      <div class="widget-kpi"><span>组相对优势 A<sub>${st.selRollout + 1}</sub> (无 Critic)</span><strong style="color:${adv >= 0 ? 'var(--mastered)' : 'var(--learning)'}">${adv >= 0 ? '+' : ''}${adv.toFixed(2)} (μ=${mean.toFixed(2)}, σ=${std.toFixed(2)})</strong></div>
      <div class="widget-kpi"><span>实际反传 Token 数</span><strong>${trainCnt} / ${TOKENS.length} (正确=12)</strong></div>
      <div class="widget-kpi"><span>泄露梯度 Token (m=0→1)</span><strong style="color:${leakCnt > 0 ? 'var(--danger)' : 'var(--mastered)'}">${leakCnt} 个</strong></div>
      <div class="widget-kpi"><span>误丢助手 Token (m=1→0)</span><strong style="color:${dropCnt > 0 ? 'var(--danger)' : 'var(--mastered)'}">${dropCnt} 个</strong></div>
    `;

    container.querySelector('[data-gr-detail]').innerHTML = `
      <div><strong>Token #${st.selTok}: <code>${esc(sel.t)}</code></strong> (${esc(sel.role)})</div>
      <div>• 正确掩码 true_mask = <strong>${selTm}</strong> · 实际掩码 applied_mask = <strong style="color:${selTm !== selAm ? 'var(--danger)' : 'var(--mastered)'}">${selAm}</strong></div>
      <div>• log π<sub>θ</sub>(a<sub>${st.selTok}</sub>|s) = <strong>${sel.logp.toFixed(2)}</strong></div>
      <div>• 单 Token GRPO 损失项 -A<sub>i</sub>·m<sub>t</sub>·log π<sub>θ</sub> = <strong style="color:${selTm !== selAm ? 'var(--danger)' : 'var(--accent)'}">${selLoss.toFixed(3)}</strong></div>
    `;

    container.querySelector('[data-gr-alert]').innerHTML =
      leakCnt > 0 || dropCnt > 0
        ? `<div class="wx-alert wx-alert--danger">🚨 检测到严重 RL 梯度污染！泄露 <strong>${leakCnt}</strong> 个非策略 Token（非法损失量 ${leakedLoss.toFixed(2)}）、丢失 <strong>${dropCnt}</strong> 个策略 Token！${
            st.bugObs ? '未屏蔽 &lt;obs&gt; 会强迫模型去拟合工具返回的随机 JSON/报错内容，诱发严重幻觉与 Reward Hacking；' : ''
          }${st.bugShift ? 'Off-by-1 移位会让模型把 &lt;obs&gt; 起始符当成自己生成、同时丢失 &lt;eos&gt; 停止符导致死循环输出！' : ''}</div>`
        : std < 1e-6
        ? `<div class="wx-alert wx-alert--warn">⚠ 组内所有 Rollout 奖励完全相同（σ = 0），导致组相对优势 A_i = 0、梯度消失！这是 GRPO 需确保组内样本有区分度（或过滤全 0/全 1 组）的原因。点击上方 R1..R4 按钮可翻转单个样本奖励。</div>`
        : `<div class="wx-alert wx-alert--ok">✓ Loss Mask 严格对齐！仅 Assistant Turn 1 & Turn 2 的 12 个自生成 Token 参与梯度反传，Prompt 与 &lt;obs&gt; 环境反馈零梯度泄露。（提示：再次点击已选中的 R1..R4 按钮可切换 0/1 奖励观察 A_i 变化）</div>`;

    container.querySelectorAll('[data-gr-sel]').forEach((b) => {
      b.addEventListener('click', () => {
        const idx = Number(b.dataset.grSel);
        if (st.selRollout === idx) {
          st.rewards[idx] = st.rewards[idx] ? 0 : 1;
        } else {
          st.selRollout = idx;
        }
        render();
      });
    });

    container.querySelectorAll('[data-gr-tok]').forEach((b) => {
      b.addEventListener('click', () => {
        st.selTok = Number(b.dataset.grTok);
        render();
      });
    });
  }

  container.querySelector('[data-gr-bug="shift"]').addEventListener('change', (e) => {
    st.bugShift = e.target.checked;
    render();
  });
  container.querySelector('[data-gr-bug="obs"]').addEventListener('change', (e) => {
    st.bugObs = e.target.checked;
    render();
  });

  render();
}
