import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';
import { createMockTransport } from '../src/transport';
import type { Scenario } from '../src/stream';

afterEach(cleanup);
const composer = () => screen.getByRole('textbox', { name: 'Message' });
function send(text: string) { fireEvent.change(composer(), { target: { value: text } }); fireEvent.click(screen.getByRole('button', { name: 'Send' })); }
let selected: Scenario = 'success';
function scenario(value: Scenario) { selected = value; }
function renderMock() { selected = 'success'; return render(<App transport={createMockTransport(() => selected)} />); }

it('shows accessible empty state, sends with focus, displays code and usage', async () => {
  renderMock(); expect(screen.getByRole('heading', { name: 'How can I help?' })).toBeTruthy(); expect(screen.queryByText('Model One · 0.1')).toBeNull();
  send('Explain code'); expect(document.activeElement).toBe(composer());
  await screen.findByText('Complete', {}, { timeout: 3000 }); expect(screen.getByText('12 input · 8 output')).toBeTruthy();
  const writeText = vi.fn().mockResolvedValue(undefined); Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  fireEvent.click(await screen.findByRole('button', { name: 'Copy python code' })); await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining('print(42)')));
  expect(screen.queryByText('Adapter: not provided')).toBeNull();
});

it('preserves partial response, retries without duplicate bubbles, and edits the last prompt', async () => {
  renderMock(); scenario('partial'); send('First request'); await screen.findByText('Response cut off', {}, { timeout: 2500 }); expect(screen.getByText('Partial response')).toBeTruthy();
  scenario('success'); fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await screen.findByText('Complete', {}, { timeout: 3000 });
  expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(1); expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1); expect(screen.queryByText('Partial response')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Edit last' })); expect((composer() as HTMLTextAreaElement).value).toBe('First request'); fireEvent.change(composer(), { target: { value: 'Revised request' } }); fireEvent.keyDown(composer(), { key: 'Enter' }); await screen.findByText('Complete', {}, { timeout: 3000 }); expect(within(screen.getByRole('article', { name: 'You message' })).getByText('Revised request')).toBeTruthy(); expect(screen.queryByText('First request')).toBeNull();
});

it('stops via Escape, shows errors, and creates a new conversation by keyboard', async () => {
  renderMock(); send('Stop me'); await screen.findByText('Streaming'); fireEvent.keyDown(composer(), { key: 'Escape' }); await screen.findByText('Stopped');
  scenario('error'); fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await screen.findByRole('alert', {}, { timeout: 2500 }); expect(screen.getByRole('alert').textContent).toContain('Mock stream interrupted');
  fireEvent.keyDown(composer(), { key: 'n', ctrlKey: true, altKey: true }); expect(screen.getByRole('heading', { name: 'How can I help?' })).toBeTruthy(); expect(document.activeElement).toBe(composer());
});


it('shows KEYE V1 and searches local sessions without changing the active contract', async () => {
  renderMock(); expect(screen.getByText('KEYE V1')).toBeTruthy();
  send('Searchable weather topic'); await screen.findByText('Complete', {}, { timeout: 3000 });
  expect(within(screen.getByRole('article', { name: 'You message' })).queryByText('You', { exact: true })).toBeNull();
  expect(within(screen.getByRole('article', { name: 'Rey message' })).queryByText('Rey', { exact: true })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Home' }));
  fireEvent.click(screen.getByRole('button', { name: 'Search sessions' }));
  const search = screen.getByRole('textbox', { name: 'Search sessions' });
  expect(document.activeElement).toBe(search);
  fireEvent.change(search, { target: { value: 'weather' } });
  const list = screen.getByRole('navigation', { name: 'Conversation list' });
  expect(within(list).queryByRole('button', { name: 'New conversation' })).toBeNull();
  fireEvent.click(within(list).getByRole('button', { name: 'Searchable weather topic' }));
  expect(screen.getByRole('article', { name: 'You message' })).toBeTruthy();
});

it('copies an answer, renames a session and deletes the last session safely', async () => {
  const copy = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: copy } });
  renderMock();
  send('alpha');
  fireEvent.click(await screen.findByRole('button', { name: 'Copy answer' }, { timeout: 3000 }));
  await waitFor(() => expect(copy).toHaveBeenCalledWith(expect.stringContaining('print(42)')));
  const prompt = vi.spyOn(window, 'prompt').mockReturnValue('renamed');
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
  try {
    fireEvent.click(screen.getByText('Rename session'));
    expect(screen.getByRole('heading', { name: 'renamed' })).toBeTruthy();
    fireEvent.click(screen.getByText('Delete session'));
    expect(screen.queryByText('renamed')).toBeNull();
    expect(screen.getByRole('heading', { name: 'How can I help?' })).toBeTruthy();
  } finally { prompt.mockRestore(); confirm.mockRestore(); }
});
