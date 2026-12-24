import { Decoder, mockFrames, type Frame, type Scenario } from './stream';

export type ChatMessage = { role: 'user' | 'assistant'; content: string };
export interface ChatTransport {
  readonly label: string;
  stream(messages: readonly ChatMessage[], signal: AbortSignal): AsyncIterable<Frame>;
}
export class TransportError extends Error {
  constructor(message: string, readonly retryable: boolean) { super(message); this.name = 'TransportError'; }
}

// Use a same-origin path; the development server proxies only this route to loopback.
export function createRuntimeTransport(endpoint = '/v1/chat/stream', label = 'Runtime · local endpoint'): ChatTransport {
  return { label, async *stream(messages, signal) {
    let response: Response;
    try {
      response = await fetch(endpoint, {
        method: 'POST', signal, cache: 'no-store', credentials: 'omit', redirect: 'error',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify({ messages: messages.map(({ role, content }) => ({ role, content })) }),
      });
    } catch (error) {
      if (signal.aborted) throw error;
      throw new TransportError('Could not reach the local runtime. Check that it is running.', true);
    }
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
        signal.throwIfAborted();
        const { done, value } = await reader.read();
        if (done) break;
        for (const frame of decoder.push(decode(value))) {
          signal.throwIfAborted(); yield frame;
        }
        assertIntact();
      }
      for (const frame of decoder.push(decode())) { signal.throwIfAborted(); yield frame; }
      decoder.finish(); assertIntact();
    } finally {
      // Client cancellation releases the reader; it is not a guarantee of server-side cancellation.
      await reader.cancel().catch(() => undefined); reader.releaseLock();
    }
  } };
}

export function createMockTransport(scenario: Scenario | (() => Scenario) = 'success', interval = 160): ChatTransport {
  return { label: 'Mock fixture · no model calls', stream(_messages, signal) {
    return mockFrames(typeof scenario === 'function' ? scenario() : scenario, signal, interval);
  } };
}
export const runtimeTransport = createRuntimeTransport('/v1/chat/stream',
  import.meta.env.DEV && import.meta.env.MODE === 'fixture' ? 'Fixture preview · no model calls' : 'Runtime · local endpoint');
