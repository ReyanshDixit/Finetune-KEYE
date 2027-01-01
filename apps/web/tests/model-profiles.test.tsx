import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { nativeProfileState, PROFILE_ADAPTERS, type NativeProfile } from '../src/modelProfiles';
import { encodeChatRequest } from '../src/transport';
import success from '../e2e/fixtures/chat-success.sse?raw';

const digests = { 'full-q4': '1'.repeat(64), 'full-q5': '2'.repeat(64) };
const profiles = Object.entries(digests).map(([profile, digest]) => ({ profile, digest }));
const health = (profile: NativeProfile | null, phase = profile ? 'ready' : 'unavailable') => ({ mode: 'gemma-native', status: profile ? 'ok' : 'unavailable', model_profile: profile, model_digest: profile ? digests[profile] : undefined, model_profiles: profiles, switch_state: phase, web_search_configured: true });
const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status });
const selector = () => screen.getByRole('combobox', { name: 'KeyE model' }) as HTMLSelectElement;
const send = () => screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement;
const composer = () => screen.getByRole('textbox', { name: 'Message' });

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); });

it('requires two known unique profile declarations and matching ready digest', () => {
  expect(nativeProfileState(health('full-q4'))).toEqual({ active: 'full-q4', digest: digests['full-q4'], phase: 'ready' });
  expect(nativeProfileState({ ...health('full-q4'), model_digest: digests['full-q5'] })?.active).toBeNull();
  expect(nativeProfileState({ ...health('full-q4'), model_profiles: [profiles[0], profiles[0]] })).toBeNull();
  expect(nativeProfileState({ ...health('full-q4'), mode: 'ollama' })).toBeNull();
  expect(nativeProfileState(health(null, 'switching'))?.phase).toBe('switching');
  expect(JSON.parse(encodeChatRequest([{ role: 'user', content: 'hello' }], undefined, undefined, 'full-q5').body).adapter).toBe(PROFILE_ADAPTERS['full-q5']);
});

it('switches only after confirmation and preserves draft and prior turns, binding each request', async () => {
  let active: NativeProfile = 'full-q4';
  let completeSwitch!: () => void;
  const requested: Record<string, unknown>[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, request?: RequestInit) => {
    if (url === '/healthz') return json(health(active));
    if (url === '/v1/model-profile') {
      expect(JSON.parse(String(request?.body))).toEqual({ profile: 'full-q5' });
      await new Promise<void>(resolve => { completeSwitch = resolve; });
      active = 'full-q5';
      return json(health(active));
    }
    requested.push(JSON.parse(String(request?.body)));
    return new Response(success, { headers: { 'Content-Type': 'text/event-stream' } });
  }));
  render(<App />);
  await screen.findByRole('combobox', { name: 'KeyE model' });
  expect(selector().value).toBe('full-q4');
  expect(selector().title).toContain(digests['full-q4']);
  fireEvent.change(composer(), { target: { value: 'First question' } });
  fireEvent.click(send());
  await screen.findByText('Complete');
  expect(requested[0]?.adapter).toBe(PROFILE_ADAPTERS['full-q4']);
  fireEvent.change(composer(), { target: { value: 'Draft survives' } });
  fireEvent.change(selector(), { target: { value: 'full-q5' } });
  await waitFor(() => expect(selector().value).toBe(''));
  expect(selector().disabled).toBe(true);
  expect(send().disabled).toBe(true);
  completeSwitch();
  await waitFor(() => expect(selector().value).toBe('full-q5'));
  expect((composer() as HTMLTextAreaElement).value).toBe('Draft survives');
  expect(selector().title).toContain(digests['full-q5']);
  expect(screen.getByText('First question', { selector: '.user-text' })).not.toBeNull();
  fireEvent.click(send());
  await waitFor(() => expect(requested).toHaveLength(2));
  expect(requested[1]?.adapter).toBe(PROFILE_ADAPTERS['full-q5']);
  expect(requested[1]?.messages).toHaveLength(3);
});

it('keeps send disabled after failed switch, lets the user retry without fallback', async () => {
  let attempts = 0;
  let status = health('full-q4');
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    if (url === '/healthz') return json(status);
    if (url === '/v1/model-profile') {
      attempts++;
      status = attempts === 1 ? health(null) : health('full-q5');
      return json(status, attempts === 1 ? 503 : 200);
    }
    throw Error('unexpected chat request');
  }));
  render(<App />);
  await screen.findByRole('combobox', { name: 'KeyE model' });
  fireEvent.change(composer(), { target: { value: 'Do not lose this draft' } });
  fireEvent.change(selector(), { target: { value: 'full-q5' } });
  await screen.findByText(/selected model could not start/i);
  await waitFor(() => expect(selector().disabled).toBe(false));
  expect(selector().value).toBe('');
  expect(send().disabled).toBe(true);
  fireEvent.change(selector(), { target: { value: 'full-q5' } });
  await waitFor(() => expect(selector().value).toBe('full-q5'));
  expect(send().disabled).toBe(false);
  expect((composer() as HTMLTextAreaElement).value).toBe('Do not lose this draft');
});


it('blocks sending on malformed declared profile health and recovers only after valid confirmation', async () => {
  let status: unknown = { ...health('full-q4'), model_profiles: [profiles[0], profiles[0]] };
  vi.stubGlobal('fetch', vi.fn(async () => json(status)));
  render(<App />);
  await screen.findByRole('combobox', { name: 'KeyE model' });
  fireEvent.change(composer(), { target: { value: 'A question' } });
  expect(selector().disabled).toBe(true);
  expect(send().disabled).toBe(true);
  expect(selector().value).toBe('');
  status = health('full-q5');
  fireEvent(window, new Event('focus'));
  await waitFor(() => expect(selector().value).toBe('full-q5'));
  expect(send().disabled).toBe(false);
  status = { mode: 'gemma-native', status: 'ok' };
  fireEvent(window, new Event('focus'));
  await waitFor(() => expect(send().disabled).toBe(true));
  expect(selector().value).toBe('');
});
