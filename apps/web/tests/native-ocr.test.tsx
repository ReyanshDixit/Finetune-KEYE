import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../src/App';
import { mobileRequestAllowed } from '../vite.config';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear(); });

it('shows OCR only after the runtime advertises it, and keeps description distinct', async () => {
  let enabled = true;
  const fetcher = vi.fn(async () => ({ ok: true, json: async () => ({ status: 'ok', mode: 'ollama', ocr_enabled: enabled }) }));
  vi.stubGlobal('fetch', fetcher);
  render(<App />);
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  await screen.findByRole('button', { name: 'Read image text' });
  expect(screen.queryByRole('button', { name: 'Describe image' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Read image text' }));
  expect(screen.getByRole('region', { name: 'Local image text recognition' })).toBeTruthy();
  enabled = false; fireEvent(window, new Event('focus'));
  await waitFor(() => expect(screen.queryByRole('region', { name: 'Local image text recognition' })).toBeNull());
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  expect(screen.queryByRole('button', { name: 'Read image text' })).toBeNull();
});

it('keeps private mobile endpoint denied regardless of the exposed health capability', () => {
  expect(mobileRequestAllowed('keye.example.ts.net','keye.example.ts.net','https://keye.example.ts.net','POST','/v1/vision/ocr')).toBe(false);
});
