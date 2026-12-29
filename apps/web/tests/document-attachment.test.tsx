import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { useLayoutEffect } from 'react';
import { App } from '../src/App';
import { runtimeTransport, type ChatTransport } from '../src/transport';
import { HISTORY_KEY } from '../src/history';

const text = 'Synthetic note: the local fixture has two sections.';
const filename = 'private-fixture.txt';
const document = { kind: 'untrusted_local_document', text, format: 'txt', verified: false };
const wire = [
  { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'fake' } },
  { event: 'message.delta', data: { message_id: 'm', delta: 'A local response.' } },
  { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } },
].map(frame => `event: ${frame.event}\ndata: ${JSON.stringify(frame.data)}\n\n`).join('');

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); });

function setup(enabled = true, element = <App />) {
  let capability = enabled;
  const requests: Record<string, unknown>[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/healthz') return { ok: true, json: async () => ({ status: 'ok', mode: 'ollama', document_chat_enabled: capability, vision_enabled: true, visual_chat_enabled: true }) };
    if (url === '/v1/vision/analyze') return new Response(JSON.stringify({ observation: 'A synthetic blue square.', verified: false }));
    if (url === '/v1/chat/stream') {
      requests.push(JSON.parse(String(init?.body)));
      return new Response(wire, { headers: { 'Content-Type': 'text/event-stream' } });
    }
    throw Error('Unexpected request');
  }));
  return { view: render(element), requests, disable: () => { capability = false; fireEvent(window, new Event('focus')); } };
}
function openTools() {
  const button = screen.getByRole('button', { name: 'Composer tools' });
  if (button.getAttribute('aria-expanded') === 'false') fireEvent.click(button);
}
async function choose(file = new File([text], filename, { type: 'text/plain' })) {
  openTools();
  const attachButton = await screen.findByRole('button', { name: 'Attach text file' });
  fireEvent.click(attachButton);
  expect(screen.getByRole('button', { name: 'Composer tools' }).getAttribute('aria-expanded')).toBe('false');
  fireEvent.change(screen.getByLabelText('Choose local text file'), { target: { files: [file] } });
}
function send(prompt: string) {
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: prompt } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
}
const pending = () => screen.queryByRole('status', { name: 'Pending document attachment' });

it('shows document upload only with an enabled capability and never sends selection automatically', async () => {
  const { requests } = setup(false);
  openTools();
  await screen.findByText('Describe image');
  expect(screen.queryByRole('button', { name: 'Attach text file' })).toBeNull();
  expect(requests).toHaveLength(0);
});

it('uses one explicit local document only on the next new message and never stores the raw file or filename', async () => {
  const { requests } = setup();
  openTools();
  const mode = screen.getByRole('button', { name: 'Web search' }) as HTMLButtonElement;
  expect(mode.getAttribute('aria-pressed')).toBe('true');
  fireEvent.click(screen.getByText('Save chats locally'));
  await choose();
  await screen.findByText(filename);
  expect(pending()).toBeTruthy(); expect(mode.getAttribute('aria-pressed')).toBe('false'); expect(mode.disabled).toBe(true);
  expect(requests).toHaveLength(0);
  expect(localStorage.getItem(HISTORY_KEY)).not.toContain(filename);
  expect(localStorage.getItem(HISTORY_KEY)).not.toContain(text);
  send('Summarize this attachment');
  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0]).toEqual({ messages: [{ role: 'user', content: 'Summarize this attachment' }], retrieval: { document_attachment: document } });
  expect(JSON.stringify(requests[0])).not.toContain(filename);
  expect(pending()).toBeNull();
  await screen.findByText('Complete');
  await waitFor(() => expect(mode.getAttribute('aria-pressed')).toBe('true'));
  send('Follow-up');
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]).not.toHaveProperty('retrieval');
  expect(JSON.stringify(requests[1])).not.toContain(text);
  expect(localStorage.getItem(HISTORY_KEY)).not.toContain(filename);
  expect(localStorage.getItem(HISTORY_KEY)).not.toContain(text);
});

it('rejects unsupported input, clears on explicit removal and session change, and loses capability safely', async () => {
  const { requests, disable } = setup();
  await choose(new File(['PDF'], 'invalid.pdf', { type: 'application/pdf' }));
  await screen.findByText(/supported plain-text file/);
  expect(pending()).toBeNull(); expect(requests).toHaveLength(0);
  await choose(); await screen.findByText(filename);
  fireEvent.click(screen.getByRole('button', { name: 'Remove text file' }));
  expect(pending()).toBeNull();
  await choose(); await screen.findByText(filename);
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  expect(pending()).toBeNull();
  await choose(); await screen.findByText(filename);
  disable();
  await waitFor(() => expect(pending()).toBeNull());
  expect(screen.queryByRole('button', { name: 'Attach text file' })).toBeNull();
  expect(requests).toHaveLength(0);
});

it('cannot combine a document with a visual observation and never attaches on retry or edit', async () => {
  const { requests } = setup();
  send('Initial prompt'); await screen.findByText('Complete');
  await choose(); await screen.findByText(filename);
  fireEvent.click(screen.getByRole('button', { name: 'Edit last' }));
  expect(pending()).toBeNull();
  send('Edited'); await screen.findByText('Complete');
  await choose(); await screen.findByText(filename);
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await waitFor(() => expect(requests).toHaveLength(3)); await screen.findByText('Complete');
  expect(requests[1]).not.toHaveProperty('retrieval'); expect(requests[2]).not.toHaveProperty('retrieval');
  await choose(); await screen.findByText(filename);
  openTools(); fireEvent.click(screen.getByRole('button', { name: 'Describe image' }));
  fireEvent.change(screen.getByLabelText(/PNG image/), { target: { files: [new File(['synthetic'], 'fixture.png', { type: 'image/png' })] } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
  await screen.findByText('A synthetic blue square.');
  expect(screen.queryByRole('button', { name: 'Attach observation' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Remove text file' }));
  fireEvent.click(screen.getByRole('button', { name: 'Attach observation' }));
  openTools(); expect((screen.getByRole('button', { name: 'Attach text file' }) as HTMLButtonElement).disabled).toBe(true);
});

it('blocks a transport switch before capability cleanup can forward selected local text', async () => {
  const customStream = vi.fn(async function* () {});
  const custom: ChatTransport = { label: 'Custom mock', stream: customStream };
  function Harness({ switched }: { switched: boolean }) {
    useLayoutEffect(() => {
      if (switched) window.document.querySelector<HTMLButtonElement>('button[aria-label="Send"]')?.click();
    }, [switched]);
    return <App transport={switched ? custom : runtimeTransport} />;
  }
  const { view, requests } = setup(true, <Harness switched={false} />);
  await choose(); await screen.findByText(filename);
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Do not forward' } });
  view.rerender(<Harness switched />);
  expect(customStream).not.toHaveBeenCalled(); expect(requests).toHaveLength(0);
  expect(pending()).toBeNull(); expect(screen.getByText(/No message was sent/)).toBeTruthy();
});


it('uses the actual file chooser and keeps the selected attachment and draft after popup dismissal', async () => {
  const { requests } = setup();
  const field = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
  fireEvent.change(field, { target: { value: 'Do not lose this draft' } });
  openTools();
  const control = await screen.findByRole('button', { name: 'Attach text file' });
  const input = screen.getByLabelText('Choose local text file') as HTMLInputElement;
  const click = vi.spyOn(input, 'click');
  fireEvent.click(control);
  expect(click).toHaveBeenCalledOnce();
  expect(screen.getByRole('button', { name: 'Composer tools' }).getAttribute('aria-expanded')).toBe('false');
  fireEvent.change(input, { target: { files: [new File([text], filename, { type: 'text/plain' })] } });
  await screen.findByText(filename);
  expect(pending()).toBeTruthy();
  expect(field.value).toBe('Do not lose this draft');
  expect(requests).toHaveLength(0);
  openTools();
  expect((screen.getByRole('button', { name: 'Web search' }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.pointerDown(field);
  expect(pending()).toBeTruthy();
  expect(field.value).toBe('Do not lose this draft');
  click.mockRestore();
});
