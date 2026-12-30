import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { createMockTransport } from '../src/transport';

const key = 'rey.chat.history.v1';
beforeEach(() => localStorage.removeItem(key));
afterEach(() => { cleanup(); vi.restoreAllMocks(); localStorage.removeItem(key); });
function openHistory() { const summary = screen.getByLabelText('History settings'); if (!(summary.parentElement as HTMLDetailsElement).open) fireEvent.click(summary); }
function send(text: string) {
  const composer = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
  fireEvent.change(composer, { target: { value: text } }); fireEvent.keyDown(composer, { key: 'Enter' });
  return composer;
}

it('keeps sessions private by default, restores explicitly saved chats and drafts, and clears only its local history on opt-out', async () => {
  const view = render(<App transport={createMockTransport('success', 0)} />);
  const box = send('Keep this conversation'); await screen.findByText('Complete');
  expect(localStorage.getItem(key)).toBeNull();
  localStorage.setItem('unrelated-setting', 'keep');
  try {
    openHistory(); const toggle = screen.getByRole('button', { name: 'Save chats locally' });
    expect(toggle.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(toggle); fireEvent.change(box, { target: { value: 'Draft survives reload' } });
    await waitFor(() => expect(localStorage.getItem(key)).toContain('Draft survives reload'));
    view.unmount();
    const restored = render(<App transport={createMockTransport('success', 0)} />);
    expect(screen.getByRole('button', { name: 'Keep this conversation' })).toBeTruthy();
    expect(screen.getByText('Complete')).toBeTruthy();
    expect((screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement).value).toBe('Draft survives reload');
    openHistory(); fireEvent.click(screen.getByRole('button', { name: 'Save chats locally' }));
    expect(localStorage.getItem(key)).toBeNull();
    expect(localStorage.getItem('unrelated-setting')).toBe('keep');
    restored.unmount(); render(<App />);
    expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy();
  } finally { localStorage.removeItem('unrelated-setting'); }
});

it('restores a previously active response as partial without restarting it', async () => {
  const view = render(<App transport={createMockTransport('success', 90)} />);
  send('Interrupted locally'); await screen.findByText('Hello');
  openHistory(); fireEvent.click(screen.getByRole('button', { name: 'Save chats locally' }));
  view.unmount(); render(<App transport={createMockTransport('error', 0)} />);
  expect(screen.getByText('Response cut off')).toBeTruthy();
  expect(screen.getByText('Hello')).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull();
  expect((screen.getByRole('button', { name: 'Retry' }) as HTMLButtonElement).disabled).toBe(false);
});

it('handles corrupt or unavailable storage without discarding the current session', async () => {
  localStorage.setItem(key, '{"version":99}');
  render(<App transport={createMockTransport('success', 0)} />);
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy();
  expect(screen.getByText(/Saved history could not be read/)).toBeTruthy();
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new DOMException('Quota exceeded', 'QuotaExceededError'); });
  const box = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
  fireEvent.change(box, { target: { value: 'Retain current draft' } });
  openHistory(); fireEvent.click(screen.getByRole('button', { name: 'Save chats locally' }));
  expect(screen.getByText(/Local history could not be saved/)).toBeTruthy();
  expect(box.value).toBe('Retain current draft');
  expect(screen.getByRole('button', { name: 'Save chats locally' }).getAttribute('aria-pressed')).toBe('false');
});

it('does not overwrite another tab’s newer local snapshot', async () => {
  render(<App transport={createMockTransport('success', 0)} />);
  const box = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
  fireEvent.change(box, { target: { value: 'Original draft' } });
  openHistory(); fireEvent.click(screen.getByRole('button', { name: 'Save chats locally' }));
  const other = '{"version":1,"active":"other-tab"}';
  localStorage.setItem(key, other);
  fireEvent(window, new StorageEvent('storage', { key, newValue: other }));
  fireEvent.change(box, { target: { value: 'New unsaved draft' } });
  await screen.findByText(/Saved history changed in another tab/);
  expect(localStorage.getItem(key)).toBe(other);
  expect(box.value).toBe('New unsaved draft');
  expect(screen.getByRole('button', { name: 'Save chats locally' }).getAttribute('aria-pressed')).toBe('false');
});
