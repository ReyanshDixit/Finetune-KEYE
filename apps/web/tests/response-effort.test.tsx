import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';
import { CHAT_BODY_MAX_BYTES, createRuntimeTransport, encodeChatRequest, documentAttachment, visualObservation, type ChatMessage, type ChatRetrieval, type ResponseEffort } from '../src/transport';
import success from '../e2e/fixtures/chat-success.sse?raw';

const user = (content: string): ChatMessage => ({ role: 'user', content });
const signal = () => new AbortController().signal;
const consume = async (stream: AsyncIterable<unknown>) => { for await (const frame of stream) void frame; };
const response = () => new Response(success, { headers: { 'Content-Type': 'text/event-stream' } });
const trigger = (label: string) => screen.getByRole('button', { name: `Response effort: ${label}` }) as HTMLButtonElement;
const disabled = (label: string) => trigger(label).disabled;
function choose(label: string, choice: string) {
  fireEvent.click(trigger(label));
  fireEvent.click(within(screen.getByRole('group', { name: 'Response effort options' })).getByRole('button', { name: choice }));
}
function send(prompt: string) {
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: prompt } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
}
function setup(initialLevels: unknown = ['low','medium','high']) {
  const requests: Record<string, unknown>[] = [];
  let levels = initialLevels;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/healthz') return new Response(JSON.stringify({ status: 'ok', mode: 'ollama', effort_levels: levels, document_chat_enabled: true, vision_enabled: true, visual_chat_enabled: true }));
    if (url === '/v1/chat/stream') { requests.push(JSON.parse(String(init?.body))); return response(); }
    throw Error('Unexpected endpoint');
  }));
  render(<App />);
  return { requests, setLevels(value: unknown) { levels = value; fireEvent(window, new Event('focus')); } };
}

afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); localStorage.clear(); });

it('only includes a valid explicit effort and counts it toward the exact UTF-8 body cap', () => {
  expect(JSON.parse(encodeChatRequest([user('hello')]).body)).not.toHaveProperty('effort');
  const size = (value: string) => new TextEncoder().encode(value).length;
  const prefix = '中文🌱';
  const exact = prefix + 'a'.repeat(CHAT_BODY_MAX_BYTES - size(JSON.stringify({ messages: [user(prefix)], effort: 'high' })));
  const encoded = encodeChatRequest([user(exact)], undefined, 'high');
  expect(size(encoded.body)).toBe(CHAT_BODY_MAX_BYTES);
  expect(JSON.parse(encoded.body)).toEqual({ effort: 'high', messages: [user(exact)] });
  expect(() => encodeChatRequest([user(exact + 'x')], undefined, 'high')).toThrow(/32 KiB/);
  expect(() => encodeChatRequest([user('hello')], undefined, 'maximum' as ResponseEffort)).toThrow(/Response effort/);
});

it('rejects explicit effort with visual or document attachments and custom endpoints before fetch', async () => {
  const fetcher = vi.fn(); vi.stubGlobal('fetch', fetcher);
  const attachments: ChatRetrieval[] = [
    { visual_observation: visualObservation('Synthetic image.')! },
    { document_attachment: documentAttachment('Synthetic text.', 'txt')! },
  ];
  for (const attachment of attachments) {
    await expect(consume(createRuntimeTransport().stream([user('hello')], signal(), attachment, undefined, 'high'))).rejects.toMatchObject({ retryable: false });
  }
  await expect(consume(createRuntimeTransport('http://127.0.0.1:8080/v1/chat/stream').stream([user('hello')], signal(), undefined, undefined, 'high'))).rejects.toMatchObject({ retryable: false });
  expect(fetcher).not.toHaveBeenCalled();
});

it.each([['low', 120_000, 'Write long code'], ['medium', 330_000, 'Hello'], ['high', 330_000, 'Hello']] as const)(
  'sets the bounded idle window for explicit %s independently of prompt intent', async (effort, milliseconds, prompt) => {
    vi.useFakeTimers();
    let inner: AbortSignal | undefined;
    let body!: Record<string, unknown>;
    vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => new Promise<Response>((_resolve, reject) => {
      inner = init.signal!; body = JSON.parse(String(init.body));
      inner.addEventListener('abort', () => reject(inner!.reason), { once: true });
    })));
    const finished = createRuntimeTransport().stream([user(prompt)], signal(), undefined, undefined, effort)[Symbol.asyncIterator]().next().catch(error => error);
    expect(body.effort).toBe(effort);
    await vi.advanceTimersByTimeAsync(milliseconds - 1);
    expect(inner?.aborted).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    await expect(finished).resolves.toMatchObject({ retryable: true, message: 'The local runtime stopped sending data.' });
    expect(inner?.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

it('negotiates supported modes, exposes simple labels and accessible budgets, and sends only explicit selections', async () => {
  const { requests } = setup();
  await screen.findByRole('button', { name: 'Response effort: Auto' });
  fireEvent.click(trigger('Auto'));
  const menu = screen.getByRole('group', { name: 'Response effort options' });
  expect(menu.querySelector('.response-effort-description')?.textContent).not.toMatch(/\d/);
  expect(menu.querySelectorAll('.response-effort-description')).toHaveLength(4);
  expect(menu.querySelectorAll('.sr-only')[3]?.textContent).toContain('1024 output tokens');
  expect(menu.textContent).toContain('do not guarantee accuracy');
  expect(document.activeElement).toBe(within(menu).getByRole('button', { name: 'Auto' }));
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' });
  expect(screen.queryByRole('group', { name: 'Response effort options' })).toBeNull();
  expect(document.activeElement).toBe(trigger('Auto'));
  send('Automatic');
  await screen.findByText('Complete');
  expect(requests[0]).not.toHaveProperty('effort');
  choose('Auto','High');
  expect(trigger('High').getAttribute('aria-expanded')).toBe('false');
  send('Complex problem');
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]!.effort).toBe('high');
  await waitFor(() => expect(disabled('High')).toBe(false));
  choose('High','Low');
  send('Simple question');
  await waitFor(() => expect(requests).toHaveLength(3));
  expect(requests[2]!.effort).toBe('low');
  await waitFor(() => expect(disabled('Low')).toBe(false));
  choose('Low','Auto');
  send('Back to automatic');
  await waitFor(() => expect(requests).toHaveLength(4));
  expect(requests[3]).not.toHaveProperty('effort');
});

it('does not offer unadvertised tiers and clears invalid preferences when the runtime capability changes', async () => {
  const { setLevels, requests } = setup(['low', 'unknown']);
  await screen.findByRole('button', { name: 'Response effort: Auto' });
  fireEvent.click(trigger('Auto'));
  const menu = screen.getByRole('group', { name: 'Response effort options' });
  expect(within(menu).queryByRole('button', { name: 'Medium' })).toBeNull();
  expect(within(menu).queryByRole('button', { name: 'High' })).toBeNull();
  fireEvent.click(within(menu).getByRole('button', { name: 'Low' }));
  setLevels(undefined);
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Response effort: Low' })).toBeNull());
  send('Automatic because server has no effort capability');
  await screen.findByText('Complete');
  expect(requests[0]).not.toHaveProperty('effort');
  setLevels(['low','medium','high']);
  await screen.findByRole('button', { name: 'Response effort: Auto' });
});

it('uses visibly disabled Auto for document attachment turns and resumes the explicit text effort afterwards', async () => {
  const { requests } = setup();
  await screen.findByRole('button', { name: 'Response effort: Auto' });
  choose('Auto','Medium');
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  fireEvent.click(screen.getByRole('button', { name: 'Attach text file' }));
  fireEvent.change(screen.getByLabelText('Choose local text file'), { target: { files: [new File(['A synthetic note.'], 'sample.txt', { type: 'text/plain' })] } });
  await screen.findByText('sample.txt');
  expect(disabled('Auto')).toBe(true);
  expect(screen.getByRole('status', { name: 'Pending document attachment' }).textContent).toContain('Attachments use Auto effort.');
  send('Summarize');
  await screen.findByText('Complete');
  expect(requests[0]).not.toHaveProperty('effort');
  expect(requests[0]).toHaveProperty('retrieval.document_attachment');
  await waitFor(() => expect(disabled('Medium')).toBe(false));
  send('Continue without attachments');
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]!.effort).toBe('medium');
});
