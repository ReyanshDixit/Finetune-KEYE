import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { VisionPanel } from '../src/VisionPanel';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it('sends only PNG bytes to the same-origin route, never persists the image, and renders an unverified plain observation', async () => {
  const mocked = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ observation: '<img src="https://example.invalid/"> A red square.', verified: false }) });
  vi.stubGlobal('fetch', mocked);
  const busy = vi.fn();
  const { container } = render(<VisionPanel onBusy={busy} />);
  fireEvent.click(screen.getByText('Describe image'));
  const before = localStorage.length;
  const file = new File(['synthetic'], 'not-persisted.png', { type: 'image/png' });
  fireEvent.change(screen.getByLabelText(/PNG image/), { target: { files: [file] } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
  await screen.findByText(/A red square/);
  const [url, request] = mocked.mock.calls[0]!;
  expect(url).toBe('/v1/vision/analyze');
  expect(request.credentials).toBe('omit'); expect(request.redirect).toBe('error');
  expect(JSON.parse(request.body)).toEqual({ image: btoa('synthetic'), question: 'What is visible in this image?' });
  expect(container.querySelector('img')).toBeNull(); expect(localStorage.length).toBe(before);
  expect(screen.getByText(/Unverified visual observation/)).toBeTruthy();
  await waitFor(() => expect(busy.mock.calls).toEqual([[true],[false]]));
});

it('rejects an unsupported file before calling the endpoint', async () => {
  const mocked = vi.fn(); vi.stubGlobal('fetch', mocked);
  render(<VisionPanel />); fireEvent.click(screen.getByText('Describe image'));
  fireEvent.change(screen.getByLabelText(/PNG image/), { target: { files: [new File(['bad'], 'bad.jpg', { type: 'image/jpeg' })] } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze image' }));
  expect(await screen.findByRole('alert')).toBeTruthy(); expect(mocked).not.toHaveBeenCalled();
});
