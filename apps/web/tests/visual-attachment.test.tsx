import { afterEach, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { useLayoutEffect, type ReactElement } from 'react';
import { App } from '../src/App';
import { visualObservation, createRuntimeTransport, runtimeTransport, type ChatTransport } from '../src/transport';
import { HISTORY_KEY } from '../src/history';

const observation = 'Synthetic red square on a blue background.';
const attached = { kind: 'unverified_visual_observation', text: observation, verified: false };
const wire = [
  { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'fake' } },
  { event: 'message.delta', data: { message_id: 'm', delta: 'Local answer.' } },
  { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } },
].map(frame => `event: ${frame.event}\ndata: ${JSON.stringify(frame.data)}\n\n`).join('');

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); });

function runtime(enabled = true, element: ReactElement = <App />) {
  let visual = enabled;
  const calls: Record<string, unknown>[] = [];
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/healthz') return { ok: true, json: async () => ({ status: 'ok', mode: 'ollama', vision_enabled: true, visual_chat_enabled: visual }) };
    if (url === '/v1/vision/analyze') return new Response(JSON.stringify({ observation, verified: false }));
    if (url === '/v1/chat/stream') {
      calls.push(JSON.parse(String(init?.body)));
      return new Response(wire, { headers: { 'Content-Type': 'text/event-stream' } });
    }
    throw Error('Unexpected request');
  });
  vi.stubGlobal('fetch', fetcher);
  const view = render(element);
  return { view, fetcher, calls, disable: () => { visual = false; fireEvent(window, new Event('focus')); } };
}

function openTools() {
  const button = screen.getByRole('button', { name: 'Composer tools' });
  if (button.getAttribute('aria-expanded') === 'false') fireEvent.click(button);
}

async function observe() {
  if (!screen.queryByRole('region', { name: 'Local image analysis' })) {
    openTools();
    fireEvent.click(await screen.findByRole('button', { name: 'Describe image' }));
  }
  const file = new File(['synthetic'], 'raw-local-name.png', { type: 'image/png' });
  fireEvent.change(screen.getByLabelText(/PNG image/), { target: { files: [file] } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
  await screen.findByText(observation);
}

function attach() { fireEvent.click(screen.getByRole('button', { name: 'Attach observation' })); }
function send(text: string) {
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: text } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
}
const pending = () => screen.queryByRole('status', { name: 'Pending visual attachment' });

it('validates UTF-8 size, rejects raw data and unsafe controls before transport', async () => {
  expect(visualObservation('中'.repeat(682))).not.toBeNull();
  for (const value of ['', '中'.repeat(683), 'x'.repeat(128), 'data:image/png;base64,abc', '\u0000', '\ud800'])
    expect(visualObservation(value)).toBeNull();
  expect(visualObservation('🌱')).not.toBeNull();
  const fetcher = vi.fn(); vi.stubGlobal('fetch', fetcher);
  const stream = createRuntimeTransport().stream([{role:'user',content:'x'}], new AbortController().signal,
    {visual_observation:{kind:'unverified_visual_observation',text:'data:image/png;base64,abc',verified:false}});
  await expect(stream[Symbol.asyncIterator]().next()).rejects.toThrow(/Invalid local visual attachment/);
  const remote = createRuntimeTransport('https://example.invalid/chat').stream([{role:'user',content:'x'}], new AbortController().signal,
    {visual_observation:{kind:'unverified_visual_observation',text:'synthetic color',verified:false}});
  await expect(remote[Symbol.asyncIterator]().next()).rejects.toThrow(/Invalid local visual attachment/);
  expect(fetcher).not.toHaveBeenCalled();
});

it('attaches only after explicit action, sends exact local one-shot context, restores prior web mode and does not persist attachment', async () => {
  const { calls } = runtime();
  await observe();
  fireEvent.click(screen.getByText('Save chats locally'));
  openTools();
  const mode = screen.getByRole('button', { name: 'Web search' }) as HTMLButtonElement;
  expect(mode.getAttribute('aria-pressed')).toBe('true');
  attach(); expect(pending()).toBeTruthy(); expect(calls).toHaveLength(0);
  expect(mode.getAttribute('aria-pressed')).toBe('false'); expect(mode.disabled).toBe(true);
  expect(localStorage.getItem(HISTORY_KEY)).not.toContain(observation);
  send('What is visible?');
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(calls[0]).toEqual({ messages: [{ role: 'user', content: 'What is visible?' }], retrieval: { visual_observation: attached } });
  expect(JSON.stringify(calls[0])).not.toContain('raw-local-name');
  expect(pending()).toBeNull();
  await screen.findByText('Complete');
  await waitFor(() => expect(mode.getAttribute('aria-pressed')).toBe('true'));
  send('Follow-up');
  await waitFor(() => expect(calls).toHaveLength(2));
  expect(calls[1]).not.toHaveProperty('retrieval');
  expect(JSON.stringify(calls[1])).not.toContain(observation);
  expect(localStorage.getItem(HISTORY_KEY)).not.toContain(observation);
});

it('clears pending observation on remove, new session, capability loss and does not send automatically', async () => {
  const { calls, disable } = runtime();
  await observe(); attach();
  fireEvent.click(screen.getByRole('button', { name: 'Remove attachment' })); expect(pending()).toBeNull();
  attach(); fireEvent.click(screen.getByRole('button', { name: 'New session' })); expect(pending()).toBeNull();
  attach(); disable();
  await waitFor(() => expect(pending()).toBeNull());
  expect(screen.queryByRole('button', { name: 'Attach observation' })).toBeNull();
  expect(calls).toHaveLength(0);
  send('Ordinary local message');
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(calls[0]).not.toHaveProperty('retrieval');
});

it('clears on edit or retry, and never adds an attachment to either request', async () => {
  const { calls } = runtime();
  await observe(); send('First prompt'); await screen.findByText('Complete');
  attach(); fireEvent.click(screen.getByRole('button', { name: 'Edit last' }));
  expect(pending()).toBeNull();
  send('Edited prompt'); await waitFor(() => expect(calls).toHaveLength(2));
  expect(calls[1]).not.toHaveProperty('retrieval');
  await screen.findByText('Complete');
  attach(); fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await waitFor(() => expect(calls).toHaveLength(3)); expect(calls[2]).not.toHaveProperty('retrieval');
  expect(pending()).toBeNull();
});

it('does not show attachment control if the backend capability is disabled', async () => {
  const { calls } = runtime(false); await observe();
  expect(screen.queryByRole('button', { name: 'Attach observation' })).toBeNull();
  expect(calls).toHaveLength(0);
});


it('clears pending attachment when saved history is explicitly cleared and sends no attachment', async () => {
  const { calls } = runtime();
  await observe(); fireEvent.click(screen.getByText('Save chats locally'));
  attach(); expect(pending()).toBeTruthy();
  fireEvent.click(screen.getByText('Save chats locally'));
  expect(pending()).toBeNull();
  send('Unattached prompt');
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(calls[0]).not.toHaveProperty('retrieval');
});


it('blocks a transport switch before passive capability cleanup can forward observation to a custom stream', async () => {
  const customStream = vi.fn(async function* () {});
  const custom: ChatTransport = { label: 'Custom mock', stream: customStream };
  function Harness({ switched }: { switched: boolean }) {
    useLayoutEffect(() => {
      if (switched) (document.querySelector('button[aria-label="Send"]') as HTMLButtonElement).click();
    }, [switched]);
    return <App transport={switched ? custom : runtimeTransport} />;
  }
  const { view, calls } = runtime(true, <Harness switched={false} />);
  await observe(); attach();
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Do not forward' } });
  view.rerender(<Harness switched />);
  expect(customStream).not.toHaveBeenCalled(); expect(calls).toHaveLength(0);
  expect(pending()).toBeNull();
  expect(screen.queryByRole('button', { name: 'Attach observation' })).toBeNull();
  expect(screen.getByText(/No message was sent/)).toBeTruthy();
});

it('blocks a send with stale pending UI after capability loss invalidates its reference', async () => {
  const { calls, disable } = runtime();
  await observe(); attach();
  openTools();
  expect((screen.getByRole('button', { name: 'Web search' }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Do not send without context' } });
  const button = screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement;
  await act(async () => {
    disable();
    for (let step = 0; step < 5; step++) await Promise.resolve();
    expect(pending()).toBeTruthy();
    button.click();
  });
  expect(calls).toHaveLength(0); expect(pending()).toBeNull();
  expect(screen.getByText(/No message was sent/)).toBeTruthy();
  expect((screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement).value).toBe('Do not send without context');
});


it('keeps selected image analysis, draft, and result visible when popup dismisses', async () => {
  const { calls } = runtime();
  openTools();
  fireEvent.click(await screen.findByRole('button', { name: 'Describe image' }));
  const panel = screen.getByRole('region', { name: 'Local image analysis' });
  expect(screen.getByRole('button', { name: 'Composer tools' }).getAttribute('aria-expanded')).toBe('false');
  const input = screen.getByLabelText(/PNG image/);
  expect(document.activeElement).toBe(input);
  fireEvent.change(input, { target: { files: [new File(['synthetic'], 'fixture.png', { type: 'image/png' })] } });
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Keep my draft' } });
  openTools(); fireEvent.pointerDown(panel);
  expect(screen.getByRole('button', { name: 'Composer tools' }).getAttribute('aria-expanded')).toBe('false');
  fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
  await screen.findByText(observation);
  expect(calls).toHaveLength(0);
  attach();
  expect(pending()).toBeTruthy();
  expect((screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement).value).toBe('Keep my draft');
  fireEvent.click(screen.getByRole('button', { name: 'Close image tool' }));
  expect(screen.queryByRole('region', { name: 'Local image analysis' })).toBeNull();
  expect(pending()).toBeTruthy();
});
