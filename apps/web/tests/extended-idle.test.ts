import { afterEach, expect, it, vi } from 'vitest';
import { createRuntimeTransport, documentAttachment, type ChatMessage, type ChatRetrieval } from '../src/transport';

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

function stalled(prompt: string, options: { idle?: number; retrieval?: ChatRetrieval; endpoint?: string; prior?: ChatMessage[] } = {}) {
  const aborter = new AbortController();
  let signal: AbortSignal | undefined;
  vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => new Promise<Response>((_resolve, reject) => {
    signal = init.signal!;
    signal.addEventListener('abort', () => reject(signal!.reason), { once: true });
  })));
  const stream = createRuntimeTransport(options.endpoint, undefined, options.idle)
    .stream([...(options.prior ?? []), { role: 'user', content: prompt }], aborter.signal, options.retrieval);
  let result: unknown;
  const finished = stream[Symbol.asyncIterator]().next().catch(error => { result = error; });
  return { finished, cancel: () => aborter.abort(), signal: () => signal, result: () => result };
}

it.each([
  'Write a complete C++ program',
  'Provide a detailed analysis',
  'LIKHO Python code',
])('allows a bounded 330-second idle window for %s', async prompt => {
  vi.useFakeTimers();
  const request = stalled(prompt);
  await vi.advanceTimersByTimeAsync(120_000);
  expect(request.signal()?.aborted).toBe(false);
  await vi.advanceTimersByTimeAsync(209_999);
  expect(request.signal()?.aborted).toBe(false);
  await vi.advanceTimersByTimeAsync(1);
  await request.finished;
  expect(request.signal()?.aborted).toBe(true);
  expect(request.result()).toMatchObject({ retryable: true, message: 'The local runtime stopped sending data.' });
});

it.each([
  'What is Python?',
  'Write a program briefly',
  'Give a complete answer in one sentence',
  'Is creative code useful?',
  'préwrite code',
])('keeps ordinary and short requests at 120 seconds: %s', async prompt => {
  vi.useFakeTimers();
  const request = stalled(prompt, { prior: [{ role: 'user', content: 'Write a long program' }, { role: 'assistant', content: 'Result' }] });
  await vi.advanceTimersByTimeAsync(120_000);
  await request.finished;
  expect(request.signal()?.aborted).toBe(true);
  expect(request.result()).toMatchObject({ retryable: true });
});

it('keeps attachments, custom endpoints, and explicit timeout overrides at their existing deadline', async () => {
  vi.useFakeTimers();
  const prompt = 'Provide a complete program';
  const attachment = stalled(prompt, { retrieval: { document_attachment: documentAttachment('local text', 'txt')! } });
  await vi.advanceTimersByTimeAsync(120_000);
  await attachment.finished;
  expect(attachment.signal()?.aborted).toBe(true);
  const external = stalled(prompt, { endpoint: 'http://127.0.0.1:8080/v1/chat/stream' });
  await vi.advanceTimersByTimeAsync(120_000);
  await external.finished;
  expect(external.signal()?.aborted).toBe(true);
  const explicit = stalled(prompt, { idle: 20 });
  await vi.advanceTimersByTimeAsync(20);
  await explicit.finished;
  expect(explicit.signal()?.aborted).toBe(true);
});

it('cancels an extended request immediately without relabeling it as a timeout', async () => {
  vi.useFakeTimers();
  const request = stalled('Write a complete program');
  request.cancel();
  await request.finished;
  expect(request.signal()?.aborted).toBe(true);
  expect(request.result()).toMatchObject({ name: 'AbortError' });
  expect(vi.getTimerCount()).toBe(0);
});
