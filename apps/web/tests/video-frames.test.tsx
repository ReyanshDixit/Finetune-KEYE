import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { VideoFramesPanel } from '../src/VideoFramesPanel';
import { sampleVideoFrames, type SampledFrames } from '../src/videoFrames';
import { App } from '../src/App';

vi.mock('../src/videoFrames', () => ({ sampleVideoFrames: vi.fn() }));
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks(); });
const frames: SampledFrames = [
  { encoded: 'Zmlyc3Q=', width: 128, height: 128, targetSeconds: 1 },
  { encoded: 'c2Vjb25k', width: 128, height: 128, targetSeconds: 3 },
];
function selectVideo() {
  const file = new File(['synthetic video only'], 'private-name.mp4', { type: 'video/mp4' });
  fireEvent.change(screen.getByLabelText(/MP4 or WebM/), { target: { files: [file] } });
  return file;
}
const goodResponse = { ok: true, json: async () => ({
  observation: '<img src="https://example.invalid/"> first and second', verified: false,
  model: 'qwen3-vl:2b-instruct-q4_K_M',
  frames: [{ index: 1, width: 128, height: 128 }, { index: 2, width: 128, height: 128 }],
}) };

it('requires two separate user actions, previews local frames, and sends only ordered PNGs', async () => {
  const fetcher = vi.fn().mockResolvedValue(goodResponse); vi.stubGlobal('fetch', fetcher);
  vi.mocked(sampleVideoFrames).mockResolvedValue(frames);
  const busy = vi.fn();
  const before = localStorage.length;
  const { container } = render(<VideoFramesPanel onBusy={busy} />);
  fireEvent.click(screen.getByText('Describe video frames'));
  const file = selectVideo();
  expect(sampleVideoFrames).not.toHaveBeenCalled(); expect(fetcher).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  await screen.findByRole('img', { name: 'Sampled frame 1' });
  expect(sampleVideoFrames).toHaveBeenCalledWith(file, expect.any(AbortSignal));
  expect(fetcher).not.toHaveBeenCalled();
  expect(screen.getByRole('img', { name: 'Sampled frame 2' }).getAttribute('src')).toBe('data:image/png;base64,c2Vjb25k');
  fireEvent.click(screen.getByRole('button', { name: 'Analyze sampled frames' }));
  await screen.findByText(/first and second/);
  const [route, req] = fetcher.mock.calls[0]!;
  expect(route).toBe('/v1/vision/frames'); expect(req.credentials).toBe('omit'); expect(req.redirect).toBe('error');
  expect(JSON.parse(req.body)).toEqual({ frames: ['Zmlyc3Q=', 'c2Vjb25k'], question: 'Describe the visible differences between the first and second frame.' });
  expect(req.body).not.toContain('private-name'); expect(req.body).not.toContain('synthetic video');
  await waitFor(() => expect(container.querySelectorAll('img')).toHaveLength(0));
  expect(localStorage.length).toBe(before);
  expect(busy.mock.calls).toEqual([[true], [false], [true], [false]]);
});

it('discard clears previews and never sends', async () => {
  const fetcher = vi.fn(); vi.stubGlobal('fetch', fetcher);
  vi.mocked(sampleVideoFrames).mockResolvedValue(frames);
  render(<VideoFramesPanel />);
  fireEvent.click(screen.getByText('Describe video frames')); selectVideo();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  await screen.findByRole('img', { name: 'Sampled frame 2' });
  fireEvent.click(screen.getByRole('button', { name: 'Discard frames' }));
  expect(screen.queryByRole('img')).toBeNull();
  expect(fetcher).not.toHaveBeenCalled();
});

it('stopping preparation aborts the sampler without sending', async () => {
  const fetcher = vi.fn(); vi.stubGlobal('fetch', fetcher);
  vi.mocked(sampleVideoFrames).mockImplementation((_file, signal) => new Promise((_resolve, reject) =>
    signal.addEventListener('abort', () => reject(new Error('cancelled')), { once: true })));
  render(<VideoFramesPanel />);
  fireEvent.click(screen.getByText('Describe video frames')); selectVideo();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
  await screen.findByRole('alert');
  expect(fetcher).not.toHaveBeenCalled(); expect(screen.queryByRole('img')).toBeNull();
});

it('shows the video panel only when runtime advertises the additional frame opt-in', async () => {
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ status: 'ok', mode: 'fake', vision_enabled: true, vision_frames_enabled: false }) });
  vi.stubGlobal('fetch', fetcher);
  render(<App />);
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  await screen.findByText('Describe image');
  expect(screen.queryByText('Describe video frames')).toBeNull();
  fetcher.mockResolvedValue({ ok: true, json: async () => ({ status: 'ok', mode: 'fake', vision_enabled: true, vision_frames_enabled: true }) });
  fireEvent(window, new Event('focus'));
  await screen.findByText('Describe video frames');
});


it('rejects a response with inconsistent frame metadata and does not retain previews', async () => {
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({
    observation: 'wrong metadata', verified: false, model: 'qwen3-vl:2b-instruct-q4_K_M',
    frames: [{ index: 2, width: 128, height: 128 }, { index: 1, width: 128, height: 128 }],
  }) });
  vi.stubGlobal('fetch', fetcher);
  vi.mocked(sampleVideoFrames).mockResolvedValue(frames);
  render(<VideoFramesPanel />);
  fireEvent.click(screen.getByText('Describe video frames')); selectVideo();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  await screen.findByRole('img', { name: 'Sampled frame 2' });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze sampled frames' }));
  await screen.findByRole('alert');
  expect(screen.queryByText('wrong metadata')).toBeNull();
  expect(screen.queryByRole('img')).toBeNull();
});

it('unmount aborts pending sampling, releases shared busy state, and never sends', async () => {
  const fetcher = vi.fn(); vi.stubGlobal('fetch', fetcher);
  let observed: AbortSignal | undefined;
  vi.mocked(sampleVideoFrames).mockImplementation((_file, signal) => new Promise((_resolve, reject) => {
    observed = signal; signal.addEventListener('abort', () => reject(new Error('cancelled')), { once: true });
  }));
  const busy = vi.fn();
  const { unmount } = render(<VideoFramesPanel onBusy={busy} />);
  fireEvent.click(screen.getByText('Describe video frames')); selectVideo();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  unmount();
  expect(observed?.aborted).toBe(true); expect(busy.mock.calls).toEqual([[true], [false]]);
  expect(fetcher).not.toHaveBeenCalled();
});

it('video observation requires a separate explicit attach action and does not submit chat', async () => {
  const fetcher = vi.fn().mockResolvedValue(goodResponse); vi.stubGlobal('fetch', fetcher);
  vi.mocked(sampleVideoFrames).mockResolvedValue(frames);
  const attach = vi.fn();
  render(<VideoFramesPanel onAttachObservation={attach} />);
  fireEvent.click(screen.getByText('Describe video frames')); selectVideo();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  await screen.findByRole('img', { name: 'Sampled frame 1' });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze sampled frames' }));
  await screen.findByRole('button', { name: 'Attach observation' });
  expect(attach).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Attach observation' }));
  expect(attach).toHaveBeenCalledExactlyOnceWith('<img src="https://example.invalid/"> first and second');
  expect(fetcher).toHaveBeenCalledTimes(1);
});

it('shows a provider-neutral error when the local frame capability rejects a request', async () => {
  const fetcher = vi.fn().mockResolvedValue({ ok: false, status: 404 });
  vi.stubGlobal('fetch', fetcher);
  vi.mocked(sampleVideoFrames).mockResolvedValue(frames);
  render(<VideoFramesPanel />);
  fireEvent.click(screen.getByText('Describe video frames')); selectVideo();
  fireEvent.click(screen.getByRole('button', { name: 'Sample two frames' }));
  await screen.findByRole('img', { name: 'Sampled frame 2' });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze sampled frames' }));
  const alert = await screen.findByRole('alert');
  expect(alert.textContent).toBe('Local frame analysis unavailable or rejected. Check the enabled local vision profile.');
  expect(screen.queryByRole('img')).toBeNull();
});
