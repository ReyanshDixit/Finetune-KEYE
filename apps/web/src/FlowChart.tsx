import './flowChart.css';

export type FlowNode = { id: string; label: string };
export type FlowEdge = { from: string; to: string; label?: string };
export type Flow = { nodes: FlowNode[]; edges: FlowEdge[] };

const id = /^[A-Za-z][A-Za-z0-9_-]{0,23}$/;
const unsafe = /[<>\[\]{}*_\x60~\\]|[\p{Cc}\p{Cf}]|(?:[a-z][a-z0-9+.-]*:\/\/|(?:https?|mailto|javascript|data):|www\.|\b[a-z0-9-]+\.[a-z]{2,}(?:\b|\/))/iu;
const record = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value);
const keys = (value: Record<string, unknown>, expected: string[]) => Object.keys(value).length === expected.length && expected.every(key => Object.hasOwn(value, key));
const plain = (value: unknown, max: number): value is string => typeof value === 'string' && value.length <= max && Boolean(value.trim()) && !unsafe.test(value);

export function parseFlow(fence: string): Flow | undefined {
  if (fence.length > 6144) return undefined;
  const match = /^ {0,3}```keye-flow[ \t]*\r?\n([\s\S]*?)\r?\n {0,3}```[ \t]*$/.exec(fence);
  if (!match) return undefined;
  try {
    const value: unknown = JSON.parse(match[1]!);
    if (!record(value) || !keys(value, ['nodes', 'edges']) || !Array.isArray(value.nodes) || !Array.isArray(value.edges)
      || value.nodes.length < 2 || value.nodes.length > 12 || value.edges.length < 1 || value.edges.length > 24) return undefined;
    const nodes: FlowNode[] = [], edges: FlowEdge[] = [];
    const ids = new Set<string>(), pairs = new Set<string>();
    for (const candidate of value.nodes) {
      if (!record(candidate) || !keys(candidate, ['id', 'label']) || typeof candidate.id !== 'string' || !id.test(candidate.id)
        || ids.has(candidate.id) || !plain(candidate.label, 72)) return undefined;
      ids.add(candidate.id);
      nodes.push({ id: candidate.id, label: candidate.label.trim() });
    }
    for (const candidate of value.edges) {
      if (!record(candidate) || !(keys(candidate, ['from', 'to']) || keys(candidate, ['from', 'to', 'label']))
        || typeof candidate.from !== 'string' || typeof candidate.to !== 'string' || !ids.has(candidate.from) || !ids.has(candidate.to)
        || candidate.from === candidate.to || (Object.hasOwn(candidate, 'label') && !plain(candidate.label, 30))) return undefined;
      const pair = candidate.from + ':' + candidate.to;
      if (pairs.has(pair)) return undefined;
      pairs.add(pair);
      edges.push({ from: candidate.from, to: candidate.to, ...(typeof candidate.label === 'string' ? { label: candidate.label.trim() } : {}) });
    }
    return { nodes, edges };
  } catch { return undefined; }
}

function wrap(label: string, units: number): string[] {
  const lines: string[] = [];
  let current = '', width = 0;
  for (const char of label) {
    const size = (char.codePointAt(0) ?? 0) >= 0x2e80 ? 2 : 1;
    if (width + size > units) {
      const space = current.lastIndexOf(' ');
      if (space > 0 && space >= current.length / 2) {
        lines.push(current.slice(0, space).trim());
        current = current.slice(space + 1);
        width = Array.from(current).reduce((sum, c) => sum + ((c.codePointAt(0) ?? 0) >= 0x2e80 ? 2 : 1), 0);
      } else { lines.push(current.trim()); current = ''; width = 0; }
    }
    current += char;
    width += size;
  }
  if (current.trim()) lines.push(current.trim());
  return lines;
}

const nodeWidth = 220, gap = 38, margin = 18, rowGap = 96;

function layout(flow: Flow) {
  const pending = new Set(flow.nodes.map(node => node.id));
  const rows: FlowNode[][] = [];
  while (pending.size) {
    const ready = flow.nodes.filter(node => pending.has(node.id) && !flow.edges.some(edge => edge.to === node.id && pending.has(edge.from)));
    const next = ready.length ? ready : flow.nodes.filter(node => pending.has(node.id)).slice(0, 1);
    for (let start = 0; start < next.length; start += 3) rows.push(next.slice(start, start + 3));
    next.forEach(node => pending.delete(node.id));
  }
  const columns = Math.max(...rows.map(row => row.length));
  const bodyWidth = margin * 2 + columns * nodeWidth + (columns - 1) * gap;
  const boxHeight = Math.max(56, ...flow.nodes.map(node => wrap(node.label, 24).length * 17 + 22));
  const positions = new Map<string, { x: number; y: number; row: number }>();
  rows.forEach((row, index) => {
    const full = row.length * nodeWidth + (row.length - 1) * gap;
    row.forEach((node, column) => positions.set(node.id, { x: (bodyWidth - full) / 2 + column * (nodeWidth + gap), y: margin + index * (boxHeight + rowGap), row: index }));
  });
  const extra = flow.edges.filter(edge => positions.get(edge.to)!.row !== positions.get(edge.from)!.row + 1).length;
  return { positions, boxHeight, bodyWidth, width: bodyWidth + (extra ? 28 + extra * 16 : 0), height: margin * 2 + (extra ? 42 : 0) + rows.length * boxHeight + (rows.length - 1) * rowGap };
}

export function FlowChart({ flow }: { flow: Flow }) {
  const plan = layout(flow);
  const nodeLabel = (id: string) => flow.nodes.find(node => node.id === id)!.label;
  let lane = 0;
  return <figure className="keye-flowchart" aria-label="Flowchart">
    <div className="keye-flowchart-scroll" role="region" aria-label="Visual flowchart" tabIndex={0}>
      <svg width={plan.width} height={plan.height} viewBox={`0 0 ${plan.width} ${plan.height}`} role="img" aria-label="Directed flowchart. See diagram description for each connection.">
        {flow.edges.map((edge, index) => {
          const a = plan.positions.get(edge.from)!, b = plan.positions.get(edge.to)!;
          const outgoing = flow.edges.filter(item => item.from === edge.from), incoming = flow.edges.filter(item => item.to === edge.to);
          const spread = (items: FlowEdge[], width: number) => width * (items.indexOf(edge) + 1) / (items.length + 1);
          const x1 = a.x + 40 + spread(outgoing, nodeWidth - 80), y1 = a.y + plan.boxHeight;
          const x2 = b.x + 40 + spread(incoming, nodeWidth - 80), y2 = b.y;
          const adjacent = b.row === a.row + 1;
          const route = adjacent ? 0 : plan.bodyWidth + 10 + 16 * lane++;
          const mid = (y1 + y2) / 2;
          const labelX = adjacent ? (x1 + x2) / 2 : route;
          const labelY = adjacent ? mid : y1 + 26;
          const path = adjacent ? `M ${x1} ${y1} C ${x1} ${mid}, ${x2} ${mid}, ${x2} ${y2 - 8}`
            : `M ${x1} ${y1} V ${y1 + 14} H ${route} V ${y2 - 14} H ${x2} V ${y2 - 8}`;
          return <g key={index} className="keye-flowchart-edge">
            <title>{nodeLabel(edge.from)} to {nodeLabel(edge.to)}{edge.label ? `: ${edge.label}` : ''}</title>
            <path d={path} fill="none" />
            <path d={`M ${x2 - 5} ${y2 - 9} L ${x2} ${y2} L ${x2 + 5} ${y2 - 9} Z`} className="keye-flowchart-arrow" />
            {edge.label && <text x={labelX} y={labelY} textAnchor={adjacent ? 'middle' : 'end'} className="keye-flowchart-edge-label">
              {wrap(edge.label, 20).map((line, lineIndex) => <tspan key={lineIndex} x={labelX} dy={lineIndex ? 15 : 0}>{line}</tspan>)}
            </text>}
          </g>;
        })}
        {flow.nodes.map(node => {
          const { x, y } = plan.positions.get(node.id)!;
          const lines = wrap(node.label, 24);
          return <g key={node.id} className="keye-flowchart-node">
            <rect x={x} y={y} width={nodeWidth} height={plan.boxHeight} rx={28} />
            <text x={x + nodeWidth / 2} y={y + plan.boxHeight / 2 - (lines.length - 1) * 8.5 + 5} textAnchor="middle">
              {lines.map((line, index) => <tspan key={index} x={x + nodeWidth / 2} dy={index ? 17 : 0}>{line}</tspan>)}
            </text>
          </g>;
        })}
      </svg>
    </div>
    <details className="keye-flowchart-details">
      <summary>Diagram description</summary>
      <ol aria-label="Node labels">{flow.nodes.map(node => <li key={node.id}>{node.label}</li>)}</ol>
      <ul aria-label="Connections">{flow.edges.map(edge => <li key={edge.from + ':' + edge.to}>{nodeLabel(edge.from)} → {nodeLabel(edge.to)}{edge.label ? ` (${edge.label})` : ''}</li>)}</ul>
    </details>
  </figure>;
}
