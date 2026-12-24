export type Source = { url: string; title: string; retrievedAt?: string };

export function webSource(url: string, title?: string): Source | undefined {
  try {
    const parsed = new URL(url);
    if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password) return;
    return { url, title: title || parsed.hostname };
  } catch { return; }
}

// The runtime appends this textual suffix to message.delta. No new SSE fields are assumed.
export function extractRuntimeSources(text: string): { body: string; sources: Source[] } {
  const markers = [...text.matchAll(/(?:^|\s)Sources:\s*/g)];
  const marker = markers.at(-1);
  if (!marker || marker.index === undefined) return { body: text, sources: [] };
  const entries = text.slice(marker.index + marker[0].length).trim().replace(/\.$/, '').split(/;\s*/);
  const sources: Source[] = [];
  for (const entry of entries) {
    // Allow the omitted separators observed at runtime delta boundaries.
    const match = /^(https?:\/\/[^\s<>()]+)\s*\(retrieved\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\)$/.exec(entry);
    const source = match ? webSource(match[1]!) : undefined;
    if (!source || !match) return { body: text, sources: [] };
    if (!sources.some(existing => existing.url === source.url)) sources.push({ ...source, retrievedAt: match[2]! });
  }
  return { body: text.slice(0, marker.index).trimEnd(), sources };
}
