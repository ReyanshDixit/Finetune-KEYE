import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { HISTORY_KEY, readHistory } from '../src/history';
import { CHAT_BODY_MAX_BYTES, createRuntimeTransport, documentAttachment, encodeChatRequest, visualObservation, type ChatMessage } from '../src/transport';
import success from '../e2e/fixtures/chat-success.sse?raw';

const bytes = (value: string) => new TextEncoder().encode(value).length;
const user = (content: string): ChatMessage => ({ role: 'user', content });
const assistant = (content: string): ChatMessage => ({ role: 'assistant', content });
const signal = () => new AbortController().signal;
const fetchResponse = () => new Response(success, { headers: { 'Content-Type': 'text/event-stream' } });
async function consume(stream: AsyncIterable<unknown>) { for await (const frame of stream) void frame; }
afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.removeItem(HISTORY_KEY); });

it('counts the exact UTF-8 JSON boundary, including escaping and retrieval', () => {
  const prefix = '中文🌱"\\\n';
  const blank = JSON.stringify({ retrieval: false, messages: [user(prefix)] });
  const current = prefix + 'x'.repeat(CHAT_BODY_MAX_BYTES - bytes(blank));
  const exact = encodeChatRequest([user(current)], false);
  expect(bytes(exact.body)).toBe(CHAT_BODY_MAX_BYTES);
  expect(JSON.parse(exact.body)).toEqual({ retrieval: false, messages: [user(current)] });
  expect(exact.omittedTurns).toBe(0);
  expect(() => encodeChatRequest([user(current + 'é')], false)).toThrow(/32 KiB/);
});

it('keeps the newest contiguous complete pairs, never splits a turn or mutates history', () => {
  const messages = [user('old'), assistant('old answer'), user('中'.repeat(11_000)), assistant('large answer'),
    user('recent'), assistant('recent answer'), user('current')];
  const original = JSON.stringify(messages);
  const encoded = encodeChatRequest(messages);
  expect(encoded.omittedTurns).toBe(2);
  expect(JSON.parse(encoded.body).messages).toEqual(messages.slice(4));
  expect(bytes(encoded.body)).toBeLessThanOrEqual(CHAT_BODY_MAX_BYTES);
  expect(JSON.stringify(messages)).toBe(original);
  expect(encodeChatRequest(messages.slice(4))).toEqual({ body: JSON.stringify({ messages: messages.slice(4) }), omittedTurns: 0 });
  const exactPair = 'a'.repeat(CHAT_BODY_MAX_BYTES - bytes(JSON.stringify({ messages: [user(''), assistant('answer'), user('current')] })));
  expect(bytes(encodeChatRequest([user(exactPair), assistant('answer'), user('current')]).body)).toBe(CHAT_BODY_MAX_BYTES);
  expect(encodeChatRequest([user(exactPair + 'x'), assistant('answer'), user('current')]).omittedTurns).toBe(1);
});

it('keeps a byte-bounded contiguous window after 120 complete multilingual turns', () => {
  const messages = Array.from({ length: 120 }, (_, index) => [
    user(`Question ${index} 中文 ` + 'नमस्ते '.repeat(20)),
    assistant(`Answer ${index} 🌱 ` + 'déjà '.repeat(25)),
  ]).flat();
  messages.push(user('Question 121 — continue'));
  const { body, omittedTurns } = encodeChatRequest(messages, false);
  expect(omittedTurns).toBeGreaterThan(0);
  expect(omittedTurns).toBeLessThan(120);
  expect(bytes(body)).toBeLessThanOrEqual(CHAT_BODY_MAX_BYTES);
  expect(JSON.parse(body).messages).toEqual(messages.slice(omittedTurns * 2));
  expect(bytes(JSON.stringify({ retrieval: false, messages: messages.slice(omittedTurns * 2 - 2) }))).toBeGreaterThan(CHAT_BODY_MAX_BYTES);
});

it('includes the full validated attachment in the size limit and preserves it on a trimmed request', async () => {
  const attachment = documentAttachment('local text '.repeat(140), 'txt')!;
  const observation = visualObservation('Synthetic local observation.')!;
  const messages = [user('z'.repeat(31_000)), assistant('old answer'), user('current')];
  const calls: Record<string, unknown>[] = [];
  const fetcher = vi.fn(async (_url: string, init?: RequestInit) => { calls.push(JSON.parse(String(init?.body))); expect(bytes(String(init?.body))).toBeLessThanOrEqual(CHAT_BODY_MAX_BYTES); return fetchResponse(); });
  vi.stubGlobal('fetch', fetcher);
  const notice = vi.fn();
  await consume(createRuntimeTransport().stream(messages, signal(), { document_attachment: attachment }, notice));
  expect(calls[0]).toEqual({ retrieval: { document_attachment: attachment }, messages: [user('current')] });
  expect(notice).toHaveBeenCalledExactlyOnceWith(1);
  await consume(createRuntimeTransport().stream([user('current')], signal(), { visual_observation: observation }, notice));
  expect(calls[1]).toEqual({ retrieval: { visual_observation: observation }, messages: [user('current')] });
  expect(notice).toHaveBeenCalledTimes(1);
  const maximum = 'a'.repeat(CHAT_BODY_MAX_BYTES - bytes(JSON.stringify({ messages: [user('')] })));
  await expect(consume(createRuntimeTransport().stream([user(maximum)], signal(), { document_attachment: attachment }))).rejects.toMatchObject({ retryable: false, message: expect.stringContaining('32 KiB') });
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it('rejects oversized current messages and incomplete or nonalternating transport lists before network', async () => {
  const fetcher = vi.fn();
  vi.stubGlobal('fetch', fetcher);
  for (const malformed of [[], [assistant('orphan')], [user('old'), user('current')], [user('old'), assistant(''), user('current')], [user('🌱'.repeat(CHAT_BODY_MAX_BYTES))]]) {
    await expect(consume(createRuntimeTransport().stream(malformed, signal()))).rejects.toMatchObject({ retryable: false });
  }
  expect(fetcher).not.toHaveBeenCalled();
});

it('keeps complete visible and saved history, excludes partial replies and shows omission only when needed', async () => {
  const former = 'old '.repeat(5_000);
  const recent = 'new '.repeat(5_000);
  const historyMessages = [
    { id: 'u1', role: 'user', text: former, status: 'complete' },
    { id: 'a1', role: 'assistant', text: 'older result', status: 'complete' },
    { id: 'u2', role: 'user', text: 'unfinished question', status: 'complete' },
    { id: 'a2', role: 'assistant', text: 'unfinished result', status: 'partial' },
    { id: 'u3', role: 'user', text: recent, status: 'complete' },
    { id: 'a3', role: 'assistant', text: 'newer result', status: 'complete' },
  ];
  localStorage.setItem(HISTORY_KEY, JSON.stringify({ version: 1, active: 'test', conversations: [{ id: 'test', title: 'Long chat', draft: '', editing: false, fullHistory: true, messages: historyMessages }] }));
  const calls: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: RequestInit) => { calls.push(String(init?.body)); return fetchResponse(); }));
  render(<App transport={createRuntimeTransport()} />);
  expect(screen.queryByText(/omitted from this request/)).toBeNull();
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Continue' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await screen.findByText('1 earlier turn was omitted from this request; your chat history is unchanged.');
  expect(JSON.parse(calls[0]!).messages).toEqual([user(recent), assistant('newer result'), user('Continue')]);
  expect(bytes(calls[0]!)).toBeLessThanOrEqual(CHAT_BODY_MAX_BYTES);
  expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(4);
  await waitFor(() => expect(readHistory().history?.conversations[0]?.messages.at(-1)?.contextOmittedTurns).toBe(1));
  const stored = readHistory().history!.conversations[0]!.messages;
  expect(stored).toHaveLength(8);
  expect(stored[0]?.text).toBe(former);
  expect(stored[3]?.text).toBe('unfinished result');
});

it('displays a separate server-side context pruning notice without changing the conversation', async () => {
  const event = 'event: tool.status\ndata: {"name":"context_history_trimmed","state":"completed"}\n\n';
  const checkpoint = success.indexOf('event: message.delta');
  const response = success.slice(0, checkpoint) + event + success.slice(checkpoint);
  vi.stubGlobal('fetch', vi.fn(async () => new Response(response, { headers: { 'Content-Type': 'text/event-stream' } })));
  render(<App transport={createRuntimeTransport()} />);
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Continue our discussion' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await screen.findByText(/local model's token budget excluded additional earlier history/);
  expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(1);
});
