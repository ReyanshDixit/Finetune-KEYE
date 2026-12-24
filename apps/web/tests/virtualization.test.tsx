import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';

vi.mock('../src/stream', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/stream')>();
  return { ...actual, mockFrames: (scenario: import('../src/stream').Scenario, signal: AbortSignal) => actual.mockFrames(scenario, signal, 0) };
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });
it('virtualizes a long transcript and does not force a reader back to the bottom', async () => {
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('transcript') ? 480 : 110; });
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(700);
  vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(480);
  vi.spyOn(Element.prototype, 'scrollHeight', 'get').mockImplementation(function (this: Element) { return this.querySelector('.virtual-list') ? 2630 : 480; });
  const { container } = render(<App />);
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
