import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';
import { GREETING_NAME_KEY, GREETING_ONBOARDING_KEY, greetingAt, HomeGreeting, normalizeGreetingName } from '../src/Greeting';
import { createMockTransport } from '../src/transport';

beforeEach(() => { localStorage.removeItem(GREETING_NAME_KEY); localStorage.removeItem(GREETING_ONBOARDING_KEY); });
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); localStorage.removeItem(GREETING_NAME_KEY); localStorage.removeItem(GREETING_ONBOARDING_KEY); });

it('uses the device local time at exact morning, afternoon and evening boundaries', () => {
  expect(greetingAt(new Date(2026, 11, 30, 0, 0))).toBe('Good morning');
  expect(greetingAt(new Date(2026, 11, 30, 11, 59))).toBe('Good morning');
  expect(greetingAt(new Date(2026, 11, 30, 12, 0), ' Ada ')).toBe('Good afternoon, Ada');
  expect(greetingAt(new Date(2026, 11, 30, 17, 59))).toBe('Good afternoon');
  expect(greetingAt(new Date(2026, 11, 30, 18, 0))).toBe('Good evening');
  expect(greetingAt(new Date(2026, 11, 30, 23, 59))).toBe('Good evening');
});

it('updates a greeting across a time boundary without a network request', () => {
  vi.useFakeTimers(); vi.setSystemTime(new Date(2026, 11, 30, 11, 59, 30));
  const view = render(<HomeGreeting name="Ada" />);
  expect(screen.getByRole('heading', { name: 'Good morning, Ada' })).toBeTruthy();
  act(() => { vi.advanceTimersByTime(60_000); });
  expect(screen.getByRole('heading', { name: 'Good afternoon, Ada' })).toBeTruthy();
  view.unmount(); expect(vi.getTimerCount()).toBe(0);
});

it('normalizes spacing and controls, preserves multilingual names and caps by Unicode code points', () => {
  expect(normalizeGreetingName('  Ada   Lovelace \u202e')).toBe('Ada Lovelace');
  expect(normalizeGreetingName('अदिति')).toBe('अदिति');
  expect(Array.from(normalizeGreetingName('𐐷'.repeat(41))).length).toBe(40);
});

function setName(name: string) {
  const edit = screen.queryByRole('button', { name: /Change greeting name|Personalize greeting/ });
  if (edit) fireEvent.click(edit);
  fireEvent.change(screen.getByRole('textbox', { name: 'What should we call you?' }), { target: { value: name } });
  fireEvent.click(screen.getByRole('button', { name: name.trim() ? 'Continue' : 'Clear name' }));
}

it('uses the polished K mark and saves only an explicitly configured local greeting name; never transmits it', async () => {
  const transport = createMockTransport('success', 0);
  const stream = vi.spyOn(transport, 'stream');
  const view = render(<App transport={transport} />);
  expect(view.container.querySelector('.home-mark')?.getAttribute('src')).toBe('/icons/k-mark.svg');
  expect(localStorage.getItem(GREETING_NAME_KEY)).toBeNull();
  expect(screen.getByRole('textbox', { name: 'What should we call you?' })).toBeTruthy();
  expect(within(screen.getByLabelText('History settings').parentElement!).queryByRole('textbox', { name: 'What should we call you?' })).toBeNull();
  setName('Ada Example');
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening), Ada Example$/ })).toBeTruthy();
  expect(localStorage.getItem(GREETING_NAME_KEY)).toBe('Ada Example');
  expect(localStorage.getItem('rey.chat.history.v1')).toBeNull();
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'A test message' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(stream).toHaveBeenCalledTimes(1));
  expect(stream.mock.calls[0]?.[0]).toEqual([{ role: 'user', content: 'A test message' }]);
  expect(JSON.stringify(stream.mock.calls[0]?.[0])).not.toContain('Ada Example');
  view.unmount(); render(<App transport={transport} />);
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening), Ada Example$/ })).toBeTruthy();
  setName(''); expect(localStorage.getItem(GREETING_NAME_KEY)).toBeNull();
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy();
});

it('keeps a name session-only when local browser storage is blocked', () => {
  render(<App transport={createMockTransport('success', 0)} />);
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new DOMException('Blocked', 'SecurityError'); });
  setName('Ada');
  expect(screen.getByText('Updated for this session. Browser storage unavailable.')).toBeTruthy();
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening), Ada$/ })).toBeTruthy();
  expect(localStorage.getItem(GREETING_NAME_KEY)).toBeNull();
});

it('supports optional first-run skip and retains the choice across reloads; existing names migrate without prompting', () => {
  const transport = createMockTransport('success', 0);
  const first = render(<App transport={transport} />);
  expect(screen.getByRole('button', { name: 'Continue' })).toHaveProperty('disabled', true);
  fireEvent.click(screen.getByRole('button', { name: 'Skip' }));
  expect(localStorage.getItem(GREETING_ONBOARDING_KEY)).toBe('done');
  expect(localStorage.getItem(GREETING_NAME_KEY)).toBeNull();
  first.unmount(); const next = render(<App transport={transport} />);
  expect(screen.queryByRole('textbox', { name: 'What should we call you?' })).toBeNull();
  expect(screen.getByRole('button', { name: 'Personalize greeting' })).toBeTruthy();
  next.unmount(); localStorage.removeItem(GREETING_ONBOARDING_KEY); localStorage.setItem(GREETING_NAME_KEY, 'Existing');
  render(<App transport={transport} />);
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening), Existing$/ })).toBeTruthy();
  expect(screen.queryByRole('textbox', { name: 'What should we call you?' })).toBeNull();
});
