import successFixture from '../e2e/fixtures/chat-success.sse?raw';
import errorFixture from '../e2e/fixtures/chat-error.sse?raw';

export type Usage = { prompt_tokens: number; completion_tokens: number; cached_tokens: number; retrieval_tokens: number; compression_ratio: number };
export type Frame =
  | { event: 'message.start'; data: { request_id: string; message_id: string; role: string; model: string } }
  | { event: 'message.delta'; data: { message_id: string; delta: string } }
  | { event: 'message.usage'; data: { message_id: string; usage: Usage } }
  | { event: 'message.completed'; data: { message_id: string; finish_reason: string } }
  | { event: 'error'; data: { code: string; message: string; retryable: boolean } }
  | { event: 'tool.status'; data: { name: string; state: string } };
export type Scenario = 'success' | 'error' | 'partial';
const record = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const exact = (v: Record<string, unknown>, keys: string[]) => Object.keys(v).length === keys.length && keys.every(k => Object.hasOwn(v, k));
const strings = (v: Record<string, unknown>, keys: string[]) => exact(v, keys) && keys.every(k => typeof v[k] === 'string');

export function validate(event: string, data: unknown): Frame {
  if (!record(data)) throw new Error('Invalid stream payload');
  let valid = false;
  switch (event) {
    case 'message.start': valid = strings(data, ['request_id', 'message_id', 'role', 'model']); break;
    case 'message.delta': valid = strings(data, ['message_id', 'delta']); break;
    case 'message.completed': valid = strings(data, ['message_id', 'finish_reason']); break;
    case 'tool.status': valid = strings(data, ['name', 'state']); break;
    case 'error': valid = exact(data, ['code', 'message', 'retryable']) && typeof data.code === 'string' && typeof data.message === 'string' && typeof data.retryable === 'boolean'; break;
    case 'message.usage': {
      const usage = data.usage;
      const counters = ['prompt_tokens', 'completion_tokens', 'cached_tokens', 'retrieval_tokens'];
      valid = exact(data, ['message_id', 'usage']) && typeof data.message_id === 'string' && record(usage) &&
        exact(usage, [...counters, 'compression_ratio']) && counters.every(k => typeof usage[k] === 'number' && Number.isInteger(usage[k]) && Number(usage[k]) >= 0) &&
        typeof usage.compression_ratio === 'number' && usage.compression_ratio >= 0 && usage.compression_ratio <= 1;
      break;
    }
  }
  if (!valid) throw new Error('Stream event does not match chat contract');
  return { event, data } as Frame;
}

const eventKeys: Record<string, readonly string[]> = {
  'message.start': ['request_id', 'message_id', 'role', 'model'],
  'message.delta': ['message_id', 'delta'],
  'message.usage': ['message_id', 'usage'],
  'message.completed': ['message_id', 'finish_reason'],
  error: ['code', 'message', 'retryable'],
  'tool.status': ['name', 'state'],
};
const usageKeys = ['prompt_tokens', 'completion_tokens', 'cached_tokens', 'retrieval_tokens', 'compression_ratio'];

// Only declared fields reach the UI. Warn once per response without logging payload data.
export class Decoder {
  private pending = '';
  private warned = false;
  private failed = false;
  get damaged() { return this.failed; }
  private fail() { this.failed = true; this.pending = ''; this.warn(); }
  private warn() { if (!this.warned) { this.warned = true; console.warn('Ignored undeclared or invalid chat stream data.'); } }
  private project(value: Record<string, unknown>, keys: readonly string[]) {
    if (Object.keys(value).some(key => !keys.includes(key))) this.warn();
    return Object.fromEntries(keys.filter(key => Object.hasOwn(value, key)).map(key => [key, value[key]]));
  }
  push(chunk: string): Frame[] {
    if (this.failed) return [];
    this.pending += chunk;
    const result: Frame[] = [];
    for (;;) {
      const boundary = /\r?\n\r?\n/.exec(this.pending);
      if (!boundary) break;
      const raw = this.pending.slice(0, boundary.index);
      this.pending = this.pending.slice(boundary.index + boundary[0].length);
      if (!raw) continue;
      if (raw.length > 65_536) { this.fail(); break; }
      let event = ''; const data: string[] = []; let duplicate = false;
      for (const line of raw.split(/\r?\n/)) {
        if (line.startsWith(':')) continue;
        if (line.startsWith('event:')) { if (event) duplicate = true; else event = line.slice(6).replace(/^ /, ''); }
        else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
        else this.warn();
      }
      if (!event && !data.length && raw.split(/\r?\n/).every(line => line.startsWith(':'))) continue;
      if (duplicate || !event) { this.fail(); break; }
      if (!Object.hasOwn(eventKeys, event)) { this.warn(); continue; }
      if (!data.length) { this.fail(); break; }
      try {
        const rawData: unknown = JSON.parse(data.join('\n'));
        if (!record(rawData)) { this.fail(); break; }
        const projected = this.project(rawData, eventKeys[event]!);
        if (event === 'message.usage' && record(projected.usage)) projected.usage = this.project(projected.usage, usageKeys);
        result.push(validate(event, projected));
      } catch { this.fail(); break; }
    }
    if (this.pending.length > 65_536) this.fail();
    return result;
  }
  finish() { if (this.pending.trim()) this.fail(); }
}

export function frameBatch(emit: (text: string) => void, schedule = requestAnimationFrame, cancel = cancelAnimationFrame, immediateFirst = false) {
  let pending = ''; let handle: number | null = null; let started = false;
  const flush = () => { if (handle !== null) cancel(handle); handle = null; if (pending) { const text = pending; pending = ''; emit(text); } };
  return { push(delta: string) {
    if (!delta) return;
    if (!started && immediateFirst) { started = true; emit(delta); return; }
    started = true; pending += delta; if (handle === null) handle = schedule(flush);
  }, flush, discard() { if (handle !== null) cancel(handle); handle = null; pending = ''; } };
}

function delay(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal.aborted) { reject(signal.reason); return; }
    const abort = () => { clearTimeout(timer); signal.removeEventListener('abort', abort); reject(signal.reason); };
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve(); }, ms);
    signal.addEventListener('abort', abort, { once: true });
  });
}

// Replay only the checked-in fixture; partial mode simulates EOF before the error frame.
export async function* mockFrames(scenario: Scenario, signal: AbortSignal, interval = 160): AsyncGenerator<Frame> {
  const source = scenario === 'success' ? successFixture : errorFixture;
  const blocks = source.trim().split(/\r?\n\r?\n/);
  const decoder = new Decoder();
  for (const block of scenario === 'partial' ? blocks.slice(0, -1) : blocks) {
    await delay(interval, signal);
    signal.throwIfAborted();
    for (const frame of decoder.push(`${block}\n\n`)) yield frame;
  }
  decoder.finish();
}
