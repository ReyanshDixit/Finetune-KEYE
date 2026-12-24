import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';

afterEach(cleanup);
const composer = () => screen.getByRole('textbox', { name: 'Message' });
function send(text: string) { fireEvent.change(composer(), { target: { value: text } }); fireEvent.click(screen.getByRole('button', { name: 'Send' })); }
function scenario(value: string) { fireEvent.change(screen.getByLabelText('Mock scenario'), { target: { value } }); }

it('shows accessible empty state, sends with focus, displays code and usage', async () => {
  render(<App />); expect(screen.getByRole('heading', { name: 'How can I help?' })).toBeTruthy();
  send('Explain code'); expect(document.activeElement).toBe(composer());
  await screen.findByText('Complete', {}, { timeout: 3000 }); expect(screen.getByText('12 input · 8 output')).toBeTruthy();
  const writeText = vi.fn().mockResolvedValue(undefined); Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  fireEvent.click(screen.getByRole('button', { name: 'Copy code' })); await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining('print(42)')));
  expect(screen.getByText('Adapter: not provided')).toBeTruthy();
});

it('preserves partial response, retries without duplicate bubbles, and edits the last prompt', async () => {
  render(<App />); scenario('partial'); send('First request'); await screen.findByText('Incomplete response', {}, { timeout: 2500 }); expect(screen.getByText('Partial response')).toBeTruthy();
  scenario('success'); fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await screen.findByText('Complete', {}, { timeout: 3000 });
  expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(1); expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1); expect(screen.queryByText('Partial response')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Edit last' })); expect((composer() as HTMLTextAreaElement).value).toBe('First request'); fireEvent.change(composer(), { target: { value: 'Revised request' } }); fireEvent.keyDown(composer(), { key: 'Enter' }); await screen.findByText('Complete', {}, { timeout: 3000 }); expect(within(screen.getByRole('article', { name: 'You message' })).getByText('Revised request')).toBeTruthy(); expect(screen.queryByText('First request')).toBeNull();
});

it('stops via Escape, shows errors, and creates a new conversation by keyboard', async () => {
  render(<App />); send('Stop me'); await screen.findByText('Streaming'); fireEvent.keyDown(composer(), { key: 'Escape' }); await screen.findByText('Stopped');
  scenario('error'); fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await screen.findByRole('alert', {}, { timeout: 2500 }); expect(screen.getByText('Mock stream interrupted')).toBeTruthy();
  fireEvent.keyDown(composer(), { key: 'n', ctrlKey: true, altKey: true }); expect(screen.getByRole('heading', { name: 'How can I help?' })).toBeTruthy(); expect(document.activeElement).toBe(composer());
});
