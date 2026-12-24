import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { createMockTransport } from '../src/transport';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });
it('virtualizes a long transcript and does not force a reader back to the bottom', async () => {
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('transcript') ? 480 : 110; });
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(700);
  vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(480);
  vi.spyOn(Element.prototype, 'scrollHeight', 'get').mockImplementation(function (this: Element) { return this.querySelector('.virtual-list') ? 2630 : 480; });
  const { container } = render(<App transport={createMockTransport('success', 0)} />);
  const composer = screen.getByRole('textbox', { name: 'Message' });
  const transcript = screen.getByLabelText('Chat transcript');
  for (let i = 0; i < 12; i++) {
    fireEvent.change(composer, { target: { value: `Mock turn ${i}` } }); fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    if (i === 11) { transcript.scrollTop = 0; fireEvent.scroll(transcript); }
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull());
  }
  expect(container.querySelector('.virtual-list')).toBeTruthy();
  const count = container.querySelectorAll('.virtual-row').length;
  expect(count).toBeGreaterThan(0); expect(count).toBeLessThan(24); expect(transcript.scrollTop).toBe(0);
});

it('keeps an accessible full transcript available and restores an older reading position across chats', async () => {
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('transcript') ? 480 : 110; });
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(700);
  vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(480);
  vi.spyOn(Element.prototype, 'scrollHeight', 'get').mockImplementation(function (this: Element) { return this.querySelector('.virtual-list') || this.querySelectorAll('.message-row').length > 20 ? 2640 : 480; });
  const { container } = render(<App transport={createMockTransport('success', 0)} />);
  const composer = screen.getByRole('textbox', { name: 'Message' });
  const transcript = screen.getByRole('region', { name: 'Chat transcript' });
  for (let i = 0; i < 12; i++) {
    fireEvent.change(composer, { target: { value: `History turn ${i}` } }); fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull());
  }
  expect(container.querySelector('.virtual-list')).toBeTruthy();
  transcript.scrollTop = 120; fireEvent.scroll(transcript);
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  fireEvent.click(screen.getByRole('button', { name: 'History turn 0' }));
  expect(transcript.scrollTop).toBe(120);
  const toggle = screen.getByRole('button', { name: 'Show all messages' });
  expect(toggle.getAttribute('aria-pressed')).toBe('false');
  toggle.focus(); fireEvent.click(toggle);
  expect(toggle.getAttribute('aria-pressed')).toBe('true');
  expect(document.activeElement).toBe(toggle);
  expect(container.querySelector('.virtual-list')).toBeNull();
  expect(screen.getAllByRole('article')).toHaveLength(24);
  expect(transcript.textContent).toContain('History turn 0');
  expect(transcript.textContent).toContain('History turn 11');
  fireEvent.click(screen.getByRole('button', { name: 'Jump to latest' }));
  expect(document.activeElement).toBe(transcript);
  expect(transcript.scrollTop).toBe(2640);
  fireEvent.click(toggle);
  expect(container.querySelector('.virtual-list')).toBeTruthy();
});
