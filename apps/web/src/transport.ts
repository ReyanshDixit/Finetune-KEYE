import { Decoder, mockFrames, type Frame, type Scenario } from './stream';

export type ChatMessage = { role: 'user' | 'assistant'; content: string };
export type VisualObservation = { kind: 'unverified_visual_observation'; text: string; verified: false };
export type ChatRetrieval = boolean | { visual_observation: VisualObservation };
export function visualObservation(text: unknown): VisualObservation | null {
  if (typeof text !== 'string' || !text.trim() || text.length > 2048
      || new TextEncoder().encode(text).length > 2048 || /data\s*:\s*image|[A-Za-z0-9+/]{128,}={0,2}/i.test(text)
      || Array.from(text).some(character => {
        const code = character.codePointAt(0)!;
        return (code >= 0xD800 && code <= 0xDFFF) || (code < 32 && !'\r\n\t'.includes(character));
      })) return null;
  return { kind: 'unverified_visual_observation', text, verified: false };
}
export interface ChatTransport {
  readonly label: string;
  stream(messages: readonly ChatMessage[], signal: AbortSignal, retrieval?: ChatRetrieval): AsyncIterable<Frame>;
}
export class TransportError extends Error {
  constructor(message: string, readonly retryable: boolean) { super(message); this.name = 'TransportError'; }
}

// A 120s inactivity window leaves headroom beyond the local runtime's default 60s model timeout.
const DEFAULT_IDLE_MS = 120_000;

// Use a same-origin path; the development server proxies only this route to loopback.
export function createRuntimeTransport(endpoint = '/v1/chat/stream', label = 'Runtime · local endpoint', idleMs = DEFAULT_IDLE_MS): ChatTransport {
  return { label, async *stream(messages, signal, retrieval) {
    let retrievalPayload = retrieval;
    if (typeof retrieval === 'object') {
      const supplied = retrieval?.visual_observation;
      const checked = visualObservation(supplied?.text);
      if (endpoint !== '/v1/chat/stream' || !checked || supplied?.kind !== checked.kind || supplied.verified !== false)
        throw new TransportError('Invalid local visual attachment.', false);
      retrievalPayload = { visual_observation: checked };
    }
    const controller = new AbortController();
    const abortFromUser = () => controller.abort(signal.reason);
    if (signal.aborted) abortFromUser();
    else signal.addEventListener('abort', abortFromUser, { once: true });
    let timer: ReturnType<typeof setTimeout> | undefined;
    let timedOut = false;
    const arm = () => {
      clearTimeout(timer);
      if (!controller.signal.aborted) timer = setTimeout(() => {
        timedOut = true; controller.abort(new DOMException('Runtime idle timeout', 'TimeoutError'));
      }, idleMs);
    };
    try {
      arm();
      let response: Response;
      try {
        response = await fetch(endpoint, {
          method: 'POST', signal: controller.signal, cache: 'no-store', credentials: 'omit', redirect: 'error',
          headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
          body: JSON.stringify({ retrieval: retrievalPayload, messages: messages.map(({ role, content }) => ({ role, content })) }),
        });
      } catch (error) {
        if (controller.signal.aborted) throw error;
        throw new TransportError('Could not reach the local runtime. Check that it is running.', true);
      }
      arm();
      const mediaType = response.headers.get('content-type')?.split(';')[0]?.trim().toLowerCase();
      if (!response.ok || mediaType !== 'text/event-stream' || !response.body) {
        await response.body?.cancel().catch(() => undefined);
        throw new TransportError(`Runtime did not return an SSE stream (HTTP ${response.status}).`, response.status >= 500 || response.status === 408 || response.status === 429);
      }
      const reader = response.body.getReader();
      const utf8 = new TextDecoder('utf-8', { fatal: true }); const decoder = new Decoder();
      const assertIntact = () => { if (decoder.damaged) throw new TransportError('The runtime returned an invalid stream.', true); };
      const decode = (value?: Uint8Array) => {
        try { return utf8.decode(value, { stream: value !== undefined }); }
        catch { throw new TransportError('The runtime returned invalid text encoding.', true); }
      };
      try {
        for (;;) {
          controller.signal.throwIfAborted();
          const { done, value } = await reader.read();
          controller.signal.throwIfAborted();
          if (done) break;
          if (value.length) arm();
          for (const frame of decoder.push(decode(value))) {
            controller.signal.throwIfAborted(); yield frame;
          }
          assertIntact();
        }
        for (const frame of decoder.push(decode())) { controller.signal.throwIfAborted(); yield frame; }
        decoder.finish(); assertIntact();
      } finally {
        clearTimeout(timer);
        // Client cancellation releases the reader; it is not a guarantee of server-side cancellation.
        await reader.cancel().catch(() => undefined); reader.releaseLock();
      }
    } catch (error) {
      if (timedOut && !signal.aborted) throw new TransportError('The local runtime stopped sending data.', true);
      throw error;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', abortFromUser);
    }
  } };
}

export function createMockTransport(scenario: Scenario | (() => Scenario) = 'success', interval = 160): ChatTransport {
  return { label: 'Mock fixture · no model calls', stream(_messages, signal) {
    return mockFrames(typeof scenario === 'function' ? scenario() : scenario, signal, interval);
  } };
}
const fixtureMode = import.meta.env.DEV && import.meta.env.MODE === 'fixture';
const fixtureIdleMs = fixtureMode ? Number(import.meta.env.VITE_FIXTURE_IDLE_MS) : NaN;
export const runtimeTransport = createRuntimeTransport('/v1/chat/stream',
  fixtureMode ? 'Fixture preview · no model calls' : 'Runtime · local endpoint',
  Number.isFinite(fixtureIdleMs) && fixtureIdleMs > 0 ? fixtureIdleMs : DEFAULT_IDLE_MS);
