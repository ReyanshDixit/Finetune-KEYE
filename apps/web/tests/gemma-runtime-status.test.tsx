import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { App } from '../src/App';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); });

it('shows the native Gemma candidate without implying production verification', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ status: 'ok', mode: 'gemma-native', vision_enabled: false, effort_levels: [] }))));
  render(<App />);
  const label = await screen.findByText('Local · Gemma candidate');
  expect(label.classList.contains('sr-only')).toBe(false);
  expect(screen.queryByText('Local · KEYE export verified at launch')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Response effort: Auto' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  const web = screen.getByRole('button', { name: 'Web search' });
  expect(web.textContent).toContain('unavailable');
  expect((web as HTMLButtonElement).disabled).toBe(true);
});

it('keeps automatic public search selectable when the candidate reports config', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ status: 'ok', mode: 'gemma-native', web_search_configured: true }))));
  render(<App />);
  await screen.findByText('Local · Gemma candidate');
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  const web = screen.getByRole('button', { name: 'Web search' });
  expect(web.textContent).toContain('on');
  expect((web as HTMLButtonElement).disabled).toBe(false);
});
