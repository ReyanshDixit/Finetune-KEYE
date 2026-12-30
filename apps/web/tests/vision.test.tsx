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


it('previews only a selected local PNG and revokes the URL when removed', async () => {
  const create = vi.fn().mockReturnValue('blob:local-preview');
  const revoke = vi.fn();
  const oldCreate = Object.getOwnPropertyDescriptor(URL, 'createObjectURL');
  const oldRevoke = Object.getOwnPropertyDescriptor(URL, 'revokeObjectURL');
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: create });
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: revoke });
  const fetcher = vi.fn(); vi.stubGlobal('fetch', fetcher);
  try {
    render(<VisionPanel />);
    fireEvent.click(screen.getByText('Describe image'));
    const image = new File(['synthetic'], 'preview.png', { type: 'image/png' });
    fireEvent.change(screen.getByLabelText(/PNG image/), { target: { files: [image] } });
    const preview = await screen.findByRole('img', { name: 'Selected local image preview' });
    expect(preview.getAttribute('src')).toBe('blob:local-preview');
    expect(create).toHaveBeenCalledExactlyOnceWith(image);
    expect(fetcher).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Remove image' }));
    expect(screen.queryByRole('img')).toBeNull();
    expect(revoke).toHaveBeenCalledExactlyOnceWith('blob:local-preview');
    expect(fetcher).not.toHaveBeenCalled();
  } finally {
    if (oldCreate) Object.defineProperty(URL, 'createObjectURL', oldCreate); else Reflect.deleteProperty(URL, 'createObjectURL');
    if (oldRevoke) Object.defineProperty(URL, 'revokeObjectURL', oldRevoke); else Reflect.deleteProperty(URL, 'revokeObjectURL');
  }
});

it('uses explicit local OCR mode with no semantic question, displays only unverified text, and never persists the image', async () => {
  const mocked = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ observation: 'ORANGE 314\nSecond line', verified: false }) });
  vi.stubGlobal('fetch', mocked);
  render(<VisionPanel mode="ocr" onDismiss={() => {}} />);
  expect(screen.queryByLabelText('Question')).toBeNull();
  expect(screen.getByText(/OCR may miss or misread text/)).toBeTruthy();
  const before = localStorage.length;
  fireEvent.change(screen.getByLabelText(/PNG image/), { target: { files: [new File(['synthetic'], 'local.png', { type: 'image/png' })] } });
  fireEvent.click(screen.getByRole('button', { name: 'Read image text' }));
  await screen.findByText(/ORANGE 314/);
  const [url, request] = mocked.mock.calls[0]!;
  expect(url).toBe('/v1/vision/ocr');
  expect(JSON.parse(request.body)).toEqual({ image: btoa('synthetic'), question: 'Read visible text.' });
  expect(request.credentials).toBe('omit'); expect(request.redirect).toBe('error');
  expect(localStorage.length).toBe(before);
});
