import { afterEach, expect, it } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { App } from '../src/App';
import { createMockTransport } from '../src/transport';

afterEach(cleanup);
function send() {
  const input = screen.getByRole('textbox', { name: 'Message' });
  fireEvent.change(input, { target: { value: 'Show code' } });
  fireEvent.keyDown(input, { key: 'Enter' });
  return input;
}

it('has keyboard-scrollable regions, an accessible skip link, and language-aware code', async () => {
  render(<App transport={createMockTransport('success', 0)} />);
  const transcript = screen.getByRole('region', { name: 'Chat transcript' });
  expect(transcript.tabIndex).toBe(0);
  const input = screen.getByRole('textbox', { name: 'Message' });
  fireEvent.click(screen.getByRole('link', { name: 'Skip to message composer' }));
  expect(document.activeElement).toBe(input);
  send();
  const code = await screen.findByRole('region', { name: 'python code block' });
  expect(code.tabIndex).toBe(0);
  expect(code.getAttribute('data-language')).toBe('python');
  expect(code.querySelector('code')?.getAttribute('lang')).toBe('zxx');
  expect(code.querySelector('code')?.className).toContain('language-python');
  expect(screen.getByRole('button', { name: 'Copy python code' })).toBeTruthy();
});

it('announces lifecycle changes instead of every delta and restores keyboard focus on Stop', async () => {
  render(<App transport={createMockTransport('success', 60)} />);
  const input = send();
  const status = screen.getByRole('status', { name: 'Chat announcements' });
  expect(status.textContent).toBe('Preparing a response.');
  await screen.findByText('Streaming');
  expect(status.textContent).toBe('Response streaming.');
  await screen.findByText('Hello');
  expect(status.textContent).toBe('Response streaming.');
  expect(within(screen.getByRole('article', { name: 'Rey message' })).getByText('Hello').closest('[aria-live]')).toBeNull();
  const stop = screen.getByRole('button', { name: 'Stop' }); stop.focus();
  fireEvent.click(stop);
  await screen.findByText('Stopped');
  expect(status.textContent).toBe('Response stopped.');
  expect(document.activeElement).toBe(input);
});
