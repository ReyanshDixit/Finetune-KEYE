import { afterEach, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';
import { HomeGreeting, WELCOME_LINES } from '../src/Greeting';
import { createMockTransport } from '../src/transport';

const greetingNameKey = 'keye.greeting-name.v1';
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); localStorage.removeItem(greetingNameKey); });

it('rotates one natural sentence every ten seconds through eight variants and cleans up', () => {
  vi.useFakeTimers();
  vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() }));
  const view = render(<HomeGreeting />);
  expect(WELCOME_LINES).toHaveLength(8);
  expect(new Set(WELCOME_LINES).size).toBe(8);
  for (const line of WELCOME_LINES) {
    expect(screen.getAllByRole('heading')).toHaveLength(1);
    expect(screen.getByRole('heading', { name: line })).toBeTruthy();
    act(() => { vi.advanceTimersByTime(10_000); });
  }
  expect(screen.getByRole('heading', { name: WELCOME_LINES[0] })).toBeTruthy();
  view.unmount();
  expect(vi.getTimerCount()).toBe(0);
});

it('does not rotate or announce unsolicited changes when reduced motion is enabled', () => {
  vi.useFakeTimers();
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() }));
  render(<HomeGreeting />);
  act(() => { vi.advanceTimersByTime(90_000); });
  const heading = screen.getByRole('heading', { name: WELCOME_LINES[0] });
  expect(heading.closest('[aria-live]')).toBeNull();
  expect(vi.getTimerCount()).toBe(0);
});

it('shows a single sentence and no welcome logo, personal greeting, subline, or shortcut controls; chat still works', async () => {
  localStorage.setItem(greetingNameKey, 'Previously Saved');
  const transport = createMockTransport('success', 0);
  const stream = vi.spyOn(transport, 'stream');
  const view = render(<App transport={transport} />);
  const welcome = within(view.container.querySelector('.empty')! as HTMLElement);
  expect(welcome.getByRole('heading', { name: WELCOME_LINES[0] })).toBeTruthy();
  expect(welcome.queryAllByRole('button')).toHaveLength(0);
  expect(view.container.querySelector('img[src="/icons/k-mark.svg"]')).toBeNull();
  expect(welcome.queryByText(/Good (morning|afternoon|evening)|Previously Saved|How can I help/)).toBeNull();
  expect(screen.queryByRole('textbox', { name: 'What should we call you?' })).toBeNull();
  expect(view.container.querySelector('.empty')?.children).toHaveLength(1);
  fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'A test message' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(stream).toHaveBeenCalledTimes(1));
  expect(stream.mock.calls[0]?.[0]).toEqual([{ role: 'user', content: 'A test message' }]);
  expect(view.container.querySelector('.empty')).toBeNull();
  expect(localStorage.getItem(greetingNameKey)).toBe('Previously Saved');
});
