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
async function setup(handler) {
  requests.length = 0; reply = handler;
  server = createServer((req, res) => {
    if (req.method !== 'POST' || req.url !== '/v1/chat/stream') { res.writeHead(404).end(); return; }
    let raw = ''; req.on('data', (chunk) => { raw += chunk.toString(); });
    req.on('end', () => { requests.push(JSON.parse(raw)); res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store' }); reply(res); });
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const address = server.address(); if (!address || typeof address === 'string') throw new Error('Missing test server address');
  render(<App transport={createRuntimeTransport(`http://127.0.0.1:${address.port}/v1/chat/stream`)} />);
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
  release(); await response().findByText('Complete'); expect(screen.getByText('10 input · 3 output')).toBeTruthy(); expect(screen.getByText('Model One · 0.1').getAttribute('title')).toBe('Runtime model identifier: fake-runtime');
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
