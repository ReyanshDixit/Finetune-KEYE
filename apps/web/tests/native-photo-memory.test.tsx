import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { encodeChatRequest, type ChatMessage } from '../src/transport';
import { normalizePhoto } from '../src/photoAttachment';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks(); localStorage.clear(); });
const user = (content: string): ChatMessage => ({ role: 'user', content });
const assistant = (content: string): ChatMessage => ({ role: 'assistant', content });

it('recalls a matching older pair from a 500k-character transcript and retains the secure 16-message history bound', () => {
  const history: ChatMessage[] = [user('The Atlas project uses the orange storage service.'), assistant('Atlas uses orange storage.')];
  for (let i = 0; i < 100; i++) history.push(user(`Other topic ${i} ` + 'notes '.repeat(840)), assistant('Acknowledged.'));
  history.push(user('What storage service did Atlas use?'));
  expect(history.map(m => m.content).join('').length).toBeGreaterThan(500000);
  const request = encodeChatRequest(history, false, undefined, 'full-q4', 2048);
  const selected = JSON.parse(request.body).messages as ChatMessage[];
  expect(selected.some(m => m.content.includes('Atlas project'))).toBe(true);
  expect(selected.length).toBeLessThanOrEqual(17);
  expect(new TextEncoder().encode(request.body).length).toBeLessThanOrEqual(32768);
  expect(selected.at(-1)).toEqual(history.at(-1));
  expect(request.omittedTurns).toBeGreaterThan(0);
});

it('extends the wire budget only for an advertised native tuning window and retains per-message security limit', () => {
  const history = Array.from({ length: 8 }, (_, i) => [user(`${i} ` + 'x'.repeat(9000)), assistant('answer')]).flat();
  history.push(user('Follow up'));
  const extended = encodeChatRequest(history, false, undefined, 'full-q4', 32768);
  expect(new TextEncoder().encode(extended.body).length).toBeGreaterThan(32768);
  expect(new TextEncoder().encode(extended.body).length).toBeLessThanOrEqual(131072);
  expect(() => encodeChatRequest([user('x'.repeat(32769))], false, undefined, 'full-q4', 65536)).toThrow(/security limit/);
  expect(encodeChatRequest(history, false, undefined, 'full-q4', 500000).omittedTurns).toBeGreaterThan(0);
});

it('rejects non-photo and oversized files before opening a decoder', async () => {
  await expect(normalizePhoto(new File(['<svg/>'], 'test.svg', { type: 'image/svg+xml' }), new AbortController().signal)).rejects.toThrow(/Choose a photo/);
  await expect(normalizePhoto(new File(['x'], 'photo.jpg', { type: 'image/jpeg' }), AbortSignal.abort())).rejects.toThrow(/cancelled/);
});

it('native plus invokes the file chooser synchronously, then opens a selected photo without uploading it', async () => {
  const fetcher = vi.fn(async (_url: string) => new Response(JSON.stringify({ status: 'ok', mode: 'gemma-native', vision_enabled: true, vision_mode: 'local-categories-and-ocr', visual_chat_enabled: true, model_context_window: 2048 })));
  vi.stubGlobal('fetch', fetcher);
  const click = vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(() => {});
  render(<App />);
  fireEvent.click(await screen.findByRole('button', { name: 'Attach photo' }));
  expect(click).toHaveBeenCalled();
  const picker = screen.getByLabelText('Choose photo from gallery');
  expect(picker.getAttribute('accept')).toContain('image/jpeg');
  expect(picker.getAttribute('capture')).toBeNull();
  fireEvent.change(picker, { target: { files: [new File(['fixture'], 'test.jpg', { type: 'image/jpeg' })] } });
  await waitFor(() => expect(screen.getByRole('region', { name: 'Local image analysis' })).toBeTruthy());
  expect(screen.getByRole('button', { name: 'Analyze image' })).toBeTruthy();
  expect(fetcher.mock.calls.every(args => String(args[0]) === '/healthz')).toBe(true);
});

it('preserves the initial project facts in a long explicit recall request, despite repeated project references', () => {
  const first = user('CedarAtlas uses PostgreSQL and Redis. Launch city Pune, deadline 18 March, reference CA-4719.');
  const history: ChatMessage[] = [first, assistant('Acknowledged.')];
  for (let i = 0; i < 8; i++) history.push(user('CedarAtlas details and project architecture. ' + 'notes '.repeat(400)), assistant('Related technical discussion. ' + 'text '.repeat(400)));
  const current = user('Recall the exact CedarAtlas project facts from the beginning of this conversation and the internal reference.');
  history.push(current);
  const { body, omittedTurns } = encodeChatRequest(history, false, undefined, 'full-q4', 2048);
  const selected = JSON.parse(body).messages as ChatMessage[];
  expect(selected[0]).toEqual(first);
  expect(selected.at(-1)).toEqual(current);
  expect(selected.length).toBeLessThanOrEqual(17);
  expect(omittedTurns).toBeGreaterThan(0);
  expect(new TextEncoder().encode(body).length).toBeLessThanOrEqual(32768);
});

it('keeps an older matching pair under wire pressure within the first eight complete turns', () => {
  const first = user('Project Ledger uses Quartz storage.');
  const history = [first, assistant('Acknowledged.'), user('x'.repeat(31000)), assistant('z'.repeat(4000)), user('What storage did Ledger use?')];
  const { body, omittedTurns } = encodeChatRequest(history, false, undefined, 'full-q4', 2048);
  expect(JSON.parse(body).messages).toEqual([first, history[1], history.at(-1)]);
  expect(omittedTurns).toBe(1);
});

it('recognizes a verified 4096-token native runtime without widening the wire or message security limit', () => {
  const history = Array.from({ length: 9 }, (_, i) => [user(`Question ${i}`), assistant(`Answer ${i}`)]).flat();
  history.push(user('Current question'));
  const request = encodeChatRequest(history, false, undefined, undefined, 4096);
  expect(JSON.parse(request.body).messages.length).toBeLessThanOrEqual(17);
  expect(request.omittedTurns).toBeGreaterThan(0);
  expect(() => encodeChatRequest([user('x'.repeat(32769))], false, undefined, undefined, 4096)).toThrow(/security limit/);
});
