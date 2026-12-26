export type Source = { url: string; title: string; retrievedAt?: string };

export function webSource(url: string, title?: string): Source | undefined {
  if (!/^https?:\/\//i.test(url) || /[\u0000-\u0020\u007f\\]/.test(url)) return;
  try {
    const parsed = new URL(url);
    if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password) return;
    if (/^(?:localhost|.*\.localhost|.*\.local|.*\.internal|127\..*|10\..*|0\..*|192\.168\..*|169\.254\..*|172\.(?:1[6-9]|2\d|3[01])\..*|\[.*\])$/i.test(parsed.hostname)) return;
    return { url, title: title || parsed.hostname };
  } catch { return; }
}

// Prefer preserving a literal example to promoting an ambiguous source marker into a link.
function isProseMarker(text: string, offset: number): boolean {
  const lines = text.slice(0, offset).split(/\r?\n/);
  let fence: { char: string; size: number } | undefined;
  for (const line of lines.slice(0, -1)) {
    const match = /^\s*(?:>\s*)*(?:[-+*]\s+|\d+[.)]\s+)?(`{3,}|~{3,})(.*)$/.exec(line);
    if (!match) continue;
    const delimiter = match[1]!, rest = match[2]!;
    if (!fence) fence = { char: delimiter[0]!, size: delimiter.length };
    else if (delimiter[0] === fence.char && delimiter.length >= fence.size && !rest.trim()) fence = undefined;
  }
  const lead = lines.at(-1) ?? '';
  if (fence || /^(?: {4}|\t| {0,3}>)/.test(lead)) return false;
  let open = 0;
  for (const run of lead.matchAll(/`+/g)) {
    if (!open) open = run[0].length;
    else if (run[0].length === open) open = 0;
  }
  return open === 0;
}

// The runtime appends this textual suffix to message.delta. No new SSE fields are assumed.
export function extractRuntimeSources(text: string): { body: string; sources: Source[] } {
  const original = { body: text, sources: [] };
  const marker = [...text.matchAll(/(?:^|\s)Sources:\s*/g)].at(-1);
  if (!marker || marker.index === undefined || !isProseMarker(text, text.indexOf('Sources:', marker.index))) return original;
  const suffix = text.slice(marker.index + marker[0].length).trim().replace(/\.$/, '');
  const sources: Source[] = [];
  // A separator is valid only after a complete retrieved timestamp, not within a URL.
  const entry = /(https?:\/\/[^\s<>()]+)\s*\(retrieved\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\)/y;
  let cursor = 0;
  while (cursor < suffix.length) {
    entry.lastIndex = cursor;
    const match = entry.exec(suffix);
    if (!match || !Number.isFinite(Date.parse(match[2]!)) || Date.parse(match[2]!) > Date.now() + 60_000) return original;
    const quoted = /^ ("(?:[^"\\]|\\.){1,400}")/.exec(suffix.slice(entry.lastIndex));
    let title: string | undefined;
    if (quoted) {
      try { title = JSON.parse(quoted[1]!) as string; } catch { return original; }
      entry.lastIndex += quoted[0].length;
    }
    const source = webSource(match[1]!, title);
    if (!source) return original;
    if (!sources.some(existing => existing.url === source.url)) sources.push({ ...source, retrievedAt: match[2]! });
    cursor = entry.lastIndex;
    if (cursor === suffix.length) break;
    const separator = /^;\s*/.exec(suffix.slice(cursor));
    if (!separator) return original;
    cursor += separator[0].length;
    if (cursor === suffix.length) return original;
  }
  return sources.length ? { body: text.slice(0, marker.index).trimEnd(), sources } : original;
}
