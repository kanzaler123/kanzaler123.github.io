import type { DagWidgetMeta } from '../types/dag';

interface MermaidApi {
  initialize: (config: Record<string, unknown>) => void;
  render: (
    id: string,
    text: string
  ) => Promise<{ svg: string; bindFunctions?: (element: Element) => void }>;
}

declare global {
  interface Window {
    mermaid?: MermaidApi;
  }
}

let mermaidLoader: Promise<MermaidApi | null> | null = null;

function loadMermaid(): Promise<MermaidApi | null> {
  if (window.mermaid) return Promise.resolve(window.mermaid);
  if (mermaidLoader) return mermaidLoader;

  mermaidLoader = new Promise((resolve) => {
    const script = document.createElement('script');
    script.src = '/vendor/mermaid.min.js';
    script.async = true;
    script.onload = () => resolve(window.mermaid ?? null);
    script.onerror = () => resolve(null);
    document.head.appendChild(script);
  });

  return mermaidLoader;
}

async function renderMermaidDiagrams() {
  const blocks = Array.from(
    document.querySelectorAll<HTMLPreElement>(
      '.note-prose pre[data-language="mermaid"], .note-prose pre:has(> code.language-mermaid)'
    )
  );
  if (blocks.length === 0) return;

  const mermaid = await loadMermaid();
  if (!mermaid) return;

  mermaid.initialize({
    startOnLoad: false,
    theme: 'base',
    securityLevel: 'loose',
    themeVariables: {
      darkMode: true,
      background: 'transparent',
      primaryColor: '#131966',
      primaryTextColor: '#f4f4ff',
      primaryBorderColor: '#927dff',
      secondaryColor: '#0c104c',
      secondaryTextColor: '#e6e7ff',
      secondaryBorderColor: '#6f65cc',
      tertiaryColor: '#1b227d',
      tertiaryTextColor: '#f4f4ff',
      lineColor: '#b8adff',
      textColor: '#f0f1ff',
      clusterBkg: 'rgba(13, 16, 79, 0.42)',
      clusterBorder: 'rgba(184, 173, 255, 0.34)',
      edgeLabelBackground: '#090d4d',
      nodeTextColor: '#f4f4ff',
      fontFamily: "'Ysabeau Variable', 'Noto Sans SC', system-ui, sans-serif",
      fontSize: '13.5px',
    },
    flowchart: {
      curve: 'basis',
      padding: 14,
      useMaxWidth: true,
    },
    sequence: {
      useMaxWidth: true,
      actorBkg: '#131966',
      actorBorder: '#927dff',
      actorTextColor: '#f4f4ff',
      signalColor: '#b8adff',
      signalTextColor: '#f0f1ff',
      labelBoxBkgColor: '#0c104c',
      labelBoxBorderColor: '#6f65cc',
      labelTextColor: '#f0f1ff',
      noteBkgColor: '#1a2078',
      noteBorderColor: '#927dff',
      noteTextColor: '#f4f4ff',
    },
  });

  for (let idx = 0; idx < blocks.length; idx += 1) {
    const pre = blocks[idx];
    const code = pre.querySelector('code');
    const source = (code?.textContent ?? pre.textContent ?? '').trim();
    if (!source) continue;

    try {
      const renderId = `starfield-mermaid-${idx}-${Math.random().toString(36).slice(2, 7)}`;
      const { svg, bindFunctions } = await mermaid.render(renderId, source);
      const frame = document.createElement('figure');
      frame.className = 'mermaid-frame';
      frame.innerHTML = svg;
      pre.replaceWith(frame);
      bindFunctions?.(frame);
    } catch {
      // Keep original code block visible if diagram syntax fails
    }
  }
}

function wrapWideTables() {
  const tables = Array.from(document.querySelectorAll<HTMLTableElement>('.note-prose > table'));
  for (const table of tables) {
    if (table.parentElement?.classList.contains('table-scroll')) continue;
    const wrapper = document.createElement('div');
    wrapper.className = 'table-scroll';
    table.parentNode?.insertBefore(wrapper, table);
    wrapper.appendChild(table);
  }
}

async function mountInteractiveWidget() {
  const slot = document.querySelector<HTMLElement>('[data-note-widget]');
  if (!slot) return;

  const rawMeta = slot.dataset.noteWidget;
  const nodeId = slot.dataset.nodeId ?? '';
  if (!rawMeta) return;

  let widgetMeta: DagWidgetMeta;
  try {
    widgetMeta = JSON.parse(rawMeta) as DagWidgetMeta;
  } catch {
    return;
  }

  const prose = document.querySelector<HTMLElement>('.note-prose');
  if (prose) {
    const h2s = Array.from(prose.querySelectorAll<HTMLHeadingElement>(':scope > h2'));
    if (h2s.length >= 2) {
      prose.insertBefore(slot, h2s[1]);
    } else if (h2s.length === 1) {
      prose.insertBefore(slot, h2s[0]);
    } else {
      prose.prepend(slot);
    }
  }

  const { mountNodeWidget } = await import('./note-widgets.js');
  slot.hidden = false;
  mountNodeWidget(slot, widgetMeta, nodeId);
}

wrapWideTables();
void renderMermaidDiagrams();
void mountInteractiveWidget();

export {};
