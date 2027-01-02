import { afterEach, expect, it, vi } from 'vitest';
import { act, cleanup, renderHook } from '@testing-library/react';
import { canTypewrite, graphemes, useTypewriter } from '../src/typewriter';

afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

function setup(reduced = false) {
  vi.useFakeTimers();
  vi.stubGlobal('matchMedia', () => ({ matches: reduced, addEventListener: vi.fn(), removeEventListener: vi.fn() }));
  const frames = new Map<number, FrameRequestCallback>();
  let next = 0;
  vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => { frames.set(++next, fn); return next; });
  vi.stubGlobal('cancelAnimationFrame', (id: number) => { frames.delete(id); });
  const tick = (now: number) => act(() => { const callbacks = [...frames.values()]; frames.clear(); callbacks.forEach(fn => fn(now)); });
  return { tick, frames };
}

const answer = 'This answer includes a complete sentence and some extra text to demonstrate a fast typewriter response.';

it('reveals a first character immediately and finishes a buffered answer within 650ms', () => {
  const { tick, frames } = setup();
  const { result, rerender } = renderHook(({ text, status }: { text: string; status: 'loading' | 'streaming' | 'complete' }) => useTypewriter(text, status, true),
    { initialProps: { text: '', status: 'loading' } });
  rerender({ text: answer, status: 'complete' });
  expect(result.current.text).toBe('T');
  expect(result.current.pending).toBe(true);
  tick(0); tick(250);
  expect(result.current.text.length).toBeGreaterThan(1);
  expect(result.current.text.length).toBeLessThan(answer.length);
  tick(650);
  expect(result.current).toEqual({ text: answer, pending: false, caret: false });
  expect(frames.size).toBe(0);
});

it('keeps complete history, source links, code and reduced motion instantaneous', () => {
  setup();
  const history = renderHook(() => useTypewriter(answer, 'complete', true));
  expect(history.result.current.text).toBe(answer);
  expect(canTypewrite('Some text.\n```python\nprint(1)\n```')).toBe(false);
  expect(canTypewrite('A result [Source: Python](https://docs.python.org/).')).toBe(false);
  cleanup();
  setup(true);
  const { result, rerender } = renderHook(({ text, status }: { text: string; status: 'loading' | 'complete' }) => useTypewriter(text, status, true),
    { initialProps: { text: '', status: 'loading' } });
  rerender({ text: answer, status: 'complete' });
  expect(result.current).toEqual({ text: answer, pending: false, caret: false });
});

it('continues from the revealed prefix, preserves graphemes, and flushes on interruption', () => {
  const { tick, frames } = setup();
  expect(graphemes('A👩‍💻é')).toEqual(['A', '👩‍💻', 'é']);
  const { result, rerender, unmount } = renderHook(({ text, status }: { text: string; status: 'loading' | 'streaming' | 'aborted' }) => useTypewriter(text, status, true),
    { initialProps: { text: '', status: 'loading' } });
  rerender({ text: answer, status: 'streaming' }); tick(0); tick(180);
  const prefix = result.current.text;
  rerender({ text: answer + ' More received data.', status: 'streaming' });
  expect(result.current.text.startsWith(prefix)).toBe(true);
  rerender({ text: answer + ' More received data.', status: 'aborted' });
  expect(result.current.text).toBe(answer + ' More received data.');
  expect(result.current.pending).toBe(false);
  unmount();
  expect(frames.size).toBe(0);
});
