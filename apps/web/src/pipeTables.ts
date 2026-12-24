import type { Root, Table, TableCell } from 'mdast';

// Parse only complete, pipe-delimited paragraph tables. Keep ambiguous input as Markdown.
function cells(line: string): string[] | undefined {
  const row = line.trim();
  if (!row.startsWith('|') || !row.endsWith('|') || row.endsWith('\\|')) return;
  const result: string[] = [];
  let cell = '';
  for (let i = 1; i < row.length - 1; i++) {
    const char = row[i]!;
    if (char === '\\' && row[i + 1] === '|') { cell += '|'; i++; }
    else if (char === '|') { result.push(cell.trim()); cell = ''; }
    else cell += char;
  }
  result.push(cell.trim());
  return result;
}

export function pipeTables(this: { parse: (value: string) => unknown }, source: string) {
  const parser = this;
  const makeCell = (value: string): TableCell => {
    const parsed = parser.parse(value) as Root;
    const first = parsed.children[0];
    return { type: 'tableCell', children: parsed.children.length === 1 && first?.type === 'paragraph'
      ? first.children : [{ type: 'text', value }] };
  };
  return (tree: Root) => {
    tree.children = tree.children.map(node => {
      if (node.type !== 'paragraph') return node;
      const start = node.position?.start.offset, end = node.position?.end.offset;
      if (start === undefined || end === undefined) return node;
      const lines = source.slice(start, end).split(/\r?\n/);
      if (lines.length < 2) return node;
      const rows = lines.map(cells);
      const header = rows[0], separator = rows[1];
      if (!header || !separator || !rows.every(row => row?.length === header.length)
        || !separator.every(value => /^:?-{3,}:?$/.test(value))) return node;
      const table: Table = {
        type: 'table',
        align: separator.map(value => value.startsWith(':') && value.endsWith(':') ? 'center'
          : value.endsWith(':') ? 'right' : value.startsWith(':') ? 'left' : null),
        children: [header, ...rows.slice(2).filter((row): row is string[] => row !== undefined)]
          .map(row => ({ type: 'tableRow', children: row.map(makeCell) })),
      };
      return table;
    });
  };
}
