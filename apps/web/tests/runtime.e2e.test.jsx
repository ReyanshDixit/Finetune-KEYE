import { createServer } from 'node:http';
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';
import { createRuntimeTransport } from '../src/transport';

const start = { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'fake-runtime' } };
const delta = { event: 'message.delta', data: { message_id: 'm', delta: 'Hello 世界' } };
const usage = { event: 'message.usage', data: { message_id: 'm', usage: { prompt_tokens: 10, completion_tokens: 3, cached_tokens: 0, retrieval_tokens: 0, compression_ratio: 1 } } };
const completed = { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } };
const wire = (frame) => `event: ${frame.event}\ndata: ${JSON.stringify(frame.data)}\n\n`;
const requests = [];
let reply;
let server;
async function setup(handler, idleMs) {
  requests.length = 0; reply = handler;
  server = createServer((req, res) => {
    if (req.method !== 'POST' || req.url !== '/v1/chat/stream') { res.writeHead(404).end(); return; }
    let raw = ''; req.on('data', (chunk) => { raw += chunk.toString(); });
    req.on('end', () => { requests.push(JSON.parse(raw)); res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store' }); reply(res); });
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const address = server.address(); if (!address || typeof address === 'string') throw new Error('Missing test server address');
  render(<App transport={createRuntimeTransport(`http://127.0.0.1:${address.port}/v1/chat/stream`, undefined, idleMs)} />);
}
afterEach(async () => {
  cleanup(); if (server) { const closing = new Promise(resolve => server.close(() => resolve())); server.closeAllConnections(); await closing; server = undefined; } vi.restoreAllMocks();
});
function send(text) { const box = screen.getByRole('textbox', { name: 'Message' }); fireEvent.change(box, { target: { value: text } }); fireEvent.keyDown(box, { key: 'Enter' }); }
function response() { return within(screen.getAllByRole('article', { name: 'Rey message' }).at(-1)); }
function complete(res) { res.end([start, delta, usage, completed].map(wire).join('')); }

it('receives actual progressive frames and usage, sends only verified conversation fields', async () => {
  let release;
  await setup(res => {
    const bytes = Buffer.from(wire(start) + wire(delta)); const split = bytes.indexOf(Buffer.from('世')) + 1;
    res.write(bytes.subarray(0, split)); res.write(bytes.subarray(split));
    release = () => res.end(wire(usage) + wire(completed));
  });
  send('First question'); await screen.findByText('Hello 世界'); expect(response().getByText('Streaming')).toBeTruthy(); expect(screen.queryByText('Complete', { exact: true })).toBeNull();
  release(); await response().findByText('Complete'); expect(screen.getByText('10 input · 3 output')).toBeTruthy(); expect(screen.getByRole('article', { name: 'Rey message' }).getAttribute('data-model')).toBe('fake-runtime');
  reply = complete; send('Follow-up'); await waitFor(() => expect(screen.getAllByText('Complete', { exact: true })).toHaveLength(2));
  expect(requests).toEqual([{ messages: [{ role: 'user', content: 'First question' }] }, { messages: [{ role: 'user', content: 'First question' }, { role: 'assistant', content: 'Hello 世界' }, { role: 'user', content: 'Follow-up' }] }]);
});

it('keeps a cut-off response and retries in place without duplicate content', async () => {
  await setup(res => res.end(wire(start) + wire(delta)));
  send('Interrupted'); await response().findByText('Response cut off'); expect(response().getByText('Hello 世界')).toBeTruthy();
  reply = complete; fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await response().findByText('Complete');
  expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(1); expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1); expect(response().getByText('Hello 世界')).toBeTruthy();
  expect(requests[0]).toEqual(requests[1]);
});

it('aborts the actual HTTP reader, preserving earlier text and rejecting stale output', async () => {
  let closed = false; let pending;
  await setup(res => { pending = res; res.on('close', () => { closed = true; }); res.write(wire(start) + wire(delta)); });
  send('Stop'); await response().findByText('Hello 世界'); fireEvent.click(within(screen.getByRole('region', { name: 'Message composer' })).getByRole('button', { name: 'Stop' })); await response().findByText('Stopped'); expect(response().getByText('Hello 世界')).toBeTruthy();
  await waitFor(() => expect(closed).toBe(true)); expect(pending?.destroyed).toBe(true);
  reply = complete; fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await response().findByText('Complete'); expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1);
});

it('shows retryable and non-retryable errors and warns once for malformed frames', async () => {
  const warning = vi.spyOn(console, 'warn').mockImplementation(() => {});
  await setup(res => res.end(wire(start) + 'event: future\ndata: {"unknown":true}\n\nevent: message.delta\ndata: {"message_id":"m","delta":"safe","extra":"discard"}\n\n' + wire({ event: 'error', data: { code: 'temporary', message: 'Temporary failure', retryable: true } })));
  send('Error'); await screen.findByRole('alert'); expect(screen.getByRole('alert').textContent).toContain('Retry is available.'); expect(response().getByText('safe')).toBeTruthy(); expect(warning).toHaveBeenCalledTimes(1);
  reply = res => res.end(wire({ event: 'error', data: { code: 'invalid_request', message: 'Invalid request', retryable: false } })); fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('cannot be retried')); expect(screen.getByRole('button', { name: 'Retry' }).disabled).toBe(true);
});

it('does not present empty or non-stop completion as a successful blank bubble', async () => {
  await setup(res => res.end(wire(start) + wire(completed)));
  send('Empty'); await response().findByText('Response cut off'); expect(response().getByText(/response was cut off/i)).toBeTruthy();
  reply = res => res.end(wire(start) + wire(delta) + wire({ event: 'message.completed', data: { message_id: 'm', finish_reason: 'interrupted' } }));
  fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await response().findByText('Response cut off'); expect(response().getByText('Hello 世界')).toBeTruthy();
});

const tool = (name, state) => ({ event: 'tool.status', data: { name, state } });

it('shows active contracted tool states, keeps inline citations but hides the appended source panel, and releases a terminal stream', async () => {
  let pending, closed = false;
  await setup(res => {
    pending = res; res.on('close', () => { closed = true; });
    res.write(wire(start) + wire(tool('retrieval', 'started')) + wire(tool('web_search', 'started')));
  });
  send('Search for sources');
  await response().findByText('Searching the web…');
  expect(screen.getByRole('status', { name: 'Chat announcements' }).textContent).toContain('Searching the web');
  pending.write(wire(tool('web_fetch', 'started')));
  await response().findByText('Reading source…');
  pending.write(wire(tool('web_fetch', 'completed')) + wire(tool('web_search', 'completed')));
  await response().findByText('Reading sources…');
  pending.write(wire(tool('retrieval', 'completed')) + wire(tool('unknown_tool', 'started')) +
    wire({ event: 'message.delta', data: { message_id: 'm', delta: 'A result [Source: Python](https://docs.python.org/). Sources:' } }));
  await response().findByText(/A result/);
  expect(response().queryByText(/Reading source|Searching the web/)).toBeNull();
  pending.write(wire({ event: 'message.delta', data: { message_id: 'm', delta: 'https://example.com/reference(retrieved2026-12-24T00:00:00Z).' } }) +
    wire(usage) + wire(completed));
  await response().findByRole('link', { name: /Source: Python https:\/\/docs.python.org\// });
  expect(response().queryByRole('region', { name: 'Response sources' })).toBeNull();
  expect(response().queryByText(/example.com\/reference/)).toBeNull();
  expect(response().getByText('10 input · 3 output')).toBeTruthy();
  await waitFor(() => expect(closed).toBe(true));
  expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull();
  expect(screen.getByRole('button', { name: 'Retry' }).disabled).toBe(false);
});

it('clears tool status on abort and a cut-off stream; retry replaces the same turn', async () => {
  let pending;
  await setup(res => { pending = res; res.write(wire(start) + wire(tool('web_search', 'started')) + wire(delta)); });
  send('Search'); await response().findByText('Searching the web…');
  await response().findByText('Hello 世界');
  pending.end(); await response().findByText('Response cut off');
  expect(response().queryByText('Searching the web…')).toBeNull();
  reply = res => { pending = res; res.write(wire(start) + wire(tool('web_fetch', 'started')) + wire(delta)); };
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await response().findByText('Reading source…'); await response().findByText('Hello 世界');
  fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await response().findByText('Stopped');
  expect(response().queryByText('Reading source…')).toBeNull();
  expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1);
  expect(response().getAllByText('Hello 世界')).toHaveLength(1);
});

it('does not mark text complete when a known delta is malformed before completion', async () => {
  const warning = vi.spyOn(console, 'warn').mockImplementation(() => {});
  await setup(res => res.end(wire(start) + wire(delta) +
    wire({ event: 'message.delta', data: { message_id: 'm', delta: 9 } }) +
    wire({ event: 'message.delta', data: { message_id: 'm', delta: 'untrusted tail' } }) + wire(completed)));
  send('Validate response');
  await response().findByText('Response cut off');
  expect(response().getByText('Hello 世界')).toBeTruthy();
  expect(response().queryByText(/untrusted tail/)).toBeNull();
  expect(response().queryByText('Complete')).toBeNull();
  expect(screen.getByRole('button', { name: 'Retry' }).disabled).toBe(false);
  expect(warning).toHaveBeenCalledTimes(1);
});

it('keeps an active response in its own conversation when creating another chat', async () => {
  let pending, closed = false;
  await setup(res => { pending = res; res.on('close', () => { closed = true; }); res.write(wire(start) + wire(delta)); });
  send('Original conversation'); await response().findByText('Hello 世界');
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  expect(screen.getByRole('button', { name: 'Stop other response' })).toBeTruthy();
  const box = screen.getByRole('textbox', { name: 'Message' });
  fireEvent.change(box, { target: { value: 'Unsent draft in new chat' } });
  expect(screen.getByRole('button', { name: 'Send' }).disabled).toBe(true);
  expect(closed).toBe(false);
  fireEvent.click(screen.getByRole('button', { name: /^Original conversation/ }));
  expect(response().getByText('Hello 世界')).toBeTruthy();
  pending.end(wire(usage) + wire(completed));
  await response().findByText('Complete');
  fireEvent.click(screen.getByRole('button', { name: 'New conversation' }));
  expect(box.value).toBe('Unsent draft in new chat');
  expect(screen.getByRole('button', { name: 'Send' }).disabled).toBe(false);
});

it('preserves independent unsent and edit-mode drafts across conversation switches', async () => {
  await setup(complete);
  send('Original prompt'); await response().findByText('Complete');
  fireEvent.click(screen.getByRole('button', { name: 'Edit last' }));
  const box = screen.getByRole('textbox', { name: 'Message' });
  fireEvent.change(box, { target: { value: 'Revised prompt' } });
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  fireEvent.change(box, { target: { value: 'Another draft' } });
  fireEvent.click(screen.getByRole('button', { name: 'Original prompt' }));
  expect(box.value).toBe('Revised prompt');
  expect(screen.getByText('Editing last message')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'New conversation' }));
  expect(box.value).toBe('Another draft');
  expect(screen.queryByText('Editing last message')).toBeNull();
});

it('times out a silent response before headers, enabling retry', async () => {
  let closed = false;
  await setup(res => { res.on('close', () => { closed = true; }); }, 120);
  send('No response headers');
  await response().findByText('Response failed');
  expect(screen.getByRole('alert').textContent).toContain('stopped sending data');
  expect(screen.getByRole('button', { name: 'Retry' }).disabled).toBe(false);
  await waitFor(() => expect(closed).toBe(true));
});

it('preserves a stalled response prefix, releases the reader and retries without duplication', async () => {
  let closed = false;
  await setup(res => { res.on('close', () => { closed = true; }); res.write(wire(start) + wire(delta)); }, 180);
  send('Stalled response'); await response().findByText('Hello 世界');
  await response().findByText('Response cut off');
  expect(response().getByText('Hello 世界')).toBeTruthy();
  expect(screen.getByRole('alert').textContent).toContain('stopped sending data');
  await waitFor(() => expect(closed).toBe(true));
  reply = complete; fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await response().findByText('Complete');
  expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1);
  expect(response().getAllByText('Hello 世界')).toHaveLength(1);
});

it('resets the inactivity clock when successive chunks arrive', async () => {
  await setup(res => {
    res.write(wire(start));
    setTimeout(() => { if (!res.destroyed) res.write(wire(delta)); }, 100);
    setTimeout(() => { if (!res.destroyed) res.end(wire(usage) + wire(completed)); }, 200);
  }, 160);
  send('Slow but progressing'); await response().findByText('Complete');
  expect(response().getByText('Hello 世界')).toBeTruthy();
  expect(screen.queryByRole('alert')).toBeNull();
});

it('defaults to automatic web and retains an explicit off setting for retries', async () => {
  await setup(complete);
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  const mode = screen.getByRole('button', { name: 'Web search' });
  expect(mode.getAttribute('aria-pressed')).toBe('true');
  send('Europa');
  await response().findByText('Complete');
  expect(requests[0]).not.toHaveProperty('retrieval');
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  fireEvent.click(mode);
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await response().findByText('Complete');
  expect(requests[1].retrieval).toBe(false);
  expect(requests[1].messages).toEqual(requests[0].messages);
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  fireEvent.click(mode);
  send('A new message'); await response().findByText('Complete');
  expect(requests[2]).not.toHaveProperty('retrieval');
});
