import { afterEach, expect, it, vi } from 'vitest';
import { MAX_VIDEO_BYTES, VIDEO_DECODE_MS, sampleVideoFrames } from '../src/videoFrames';

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); vi.useRealTimers(); });

function file(type = 'video/mp4', signature = true, size = 32) {
  const value = new File([new Uint8Array(32)], 'synthetic.mp4', { type });
  Object.defineProperty(value, 'size', { value: size });
  const bytes = new Uint8Array(12);
  if (signature) bytes.set(type === 'video/webm' ? [0x1a, 0x45, 0xdf, 0xa3] : [102, 116, 121, 112], type === 'video/webm' ? 0 : 4);
  vi.spyOn(value, 'slice').mockReturnValue({ arrayBuffer: async () => bytes.buffer } as Blob);
  return value;
}

function fakeBrowser({ duration = 4, metadata = true, width = 1920, height = 1080, badPng = false, changedWidth, changedHeight, changedDuration }: { duration?: number; metadata?: boolean; width?: number; height?: number; badPng?: boolean; changedWidth?: number; changedHeight?: number; changedDuration?: number } = {}) {
  const video = document.createElement('video'), canvas = document.createElement('canvas');
  const seekTimes: number[] = [];
  Object.defineProperties(video, {
    duration: { get: () => seekTimes.length > 1 ? changedDuration ?? duration : duration },
    videoWidth: { get: () => seekTimes.length > 1 ? changedWidth ?? width : width },
    videoHeight: { get: () => seekTimes.length > 1 ? changedHeight ?? height : height },
    readyState: { get: () => 2 },
    src: { set: () => { if (metadata) queueMicrotask(() => video.dispatchEvent(new Event('loadedmetadata'))); } },
    currentTime: { set: (time: number) => { seekTimes.push(time); queueMicrotask(() => video.dispatchEvent(new Event('seeked'))); } },
  });
  const pause = vi.spyOn(video, 'pause').mockImplementation(() => undefined);
  const load = vi.spyOn(video, 'load').mockImplementation(() => undefined);
  const drawImage = vi.fn();
  vi.spyOn(canvas, 'getContext').mockReturnValue({ drawImage } as unknown as CanvasRenderingContext2D);
  vi.spyOn(canvas, 'toBlob').mockImplementation(callback => {
    const bytes = new Uint8Array(33);
    bytes.set([137,80,78,71,13,10,26,10], 0);
    const header = new DataView(bytes.buffer);
    header.setUint32(8, 13); bytes.set([73,72,68,82], 12);
    header.setUint32(16, canvas.width); header.setUint32(20, canvas.height);
    bytes.set([8, badPng ? 3 : 6, 0, 0, 0], 24);
    callback({ type: 'image/png', size: bytes.length, arrayBuffer: async () => bytes.buffer } as Blob);
  });
  const original = document.createElement.bind(document);
  vi.spyOn(document, 'createElement').mockImplementation(((tag: string, options?: ElementCreationOptions) =>
    tag === 'video' ? video : tag === 'canvas' ? canvas : original(tag, options)) as typeof document.createElement);
  const createObjectURL = vi.fn(() => 'blob:synthetic'), revokeObjectURL = vi.fn();
  vi.stubGlobal('URL', { createObjectURL, revokeObjectURL });
  return { seekTimes, drawImage, pause, load, createObjectURL, revokeObjectURL, canvas };
}

it('samples exactly two ordered, scaled, type-checked PNGs and releases decoder resources', async () => {
  const browser = fakeBrowser();
  const frames = await sampleVideoFrames(file(), new AbortController().signal);
  expect(browser.seekTimes).toEqual([1, 3]);
  expect(frames.map(({ width, height, targetSeconds }) => ({ width, height, targetSeconds })))
    .toEqual([{ width: 256, height: 144, targetSeconds: 1 }, { width: 256, height: 144, targetSeconds: 3 }]);
  expect(frames.every(frame => atob(frame.encoded).charCodeAt(0) === 137)).toBe(true);
  expect(browser.drawImage).toHaveBeenCalledTimes(2);
  expect(browser.revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:synthetic');
  expect(browser.pause).toHaveBeenCalledOnce(); expect(browser.load).toHaveBeenCalledOnce();
  expect(browser.canvas.width).toBe(0);
});

it('rejects unsupported, oversize or forged container before making an object URL', async () => {
  const browser = fakeBrowser();
  for (const value of [file('video/quicktime'), file('video/mp4', true, MAX_VIDEO_BYTES + 1), file('video/mp4', false)]) {
    await expect(sampleVideoFrames(value, new AbortController().signal)).rejects.toThrow();
  }
  expect(browser.createObjectURL).not.toHaveBeenCalled();
});

it('rejects too-long or unbounded media metadata and cleans up', async () => {
  const browser = fakeBrowser({ duration: Infinity });
  await expect(sampleVideoFrames(file(), new AbortController().signal)).rejects.toThrow(/finite video/);
  expect(browser.revokeObjectURL).toHaveBeenCalledOnce();
  expect(browser.drawImage).not.toHaveBeenCalled();
});

it('rejects unsupported PNG output and cleans resources', async () => {
  const browser = fakeBrowser({ badPng: true });
  await expect(sampleVideoFrames(file('video/webm'), new AbortController().signal)).rejects.toThrow(/unsupported PNG/);
  expect(browser.drawImage).toHaveBeenCalledOnce();
  expect(browser.revokeObjectURL).toHaveBeenCalledOnce();
});

it('times out the entire stalled metadata decode and revokes URL', async () => {
  vi.useFakeTimers();
  const browser = fakeBrowser({ metadata: false });
  const work = sampleVideoFrames(file(), new AbortController().signal);
  const rejected = expect(work).rejects.toThrow(/timed out/);
  await vi.advanceTimersByTimeAsync(VIDEO_DECODE_MS);
  await rejected;
  expect(browser.revokeObjectURL).toHaveBeenCalledOnce();
  expect(browser.drawImage).not.toHaveBeenCalled();
});

it('aborts a pending decoder and revokes URL without sending or drawing', async () => {
  const browser = fakeBrowser({ metadata: false });
  const controller = new AbortController();
  const work = sampleVideoFrames(file(), controller.signal);
  await vi.waitFor(() => expect(browser.createObjectURL).toHaveBeenCalledOnce());
  controller.abort();
  await expect(work).rejects.toThrow(/cancelled/);
  expect(browser.revokeObjectURL).toHaveBeenCalledOnce();
  expect(browser.drawImage).not.toHaveBeenCalled();
});


it.each([{ changedWidth: 3840 }, { changedHeight: 2160 }, { changedWidth: 1280 }, { changedDuration: Infinity }, { changedDuration: 31 }, { changedDuration: 3.5 }])(
  'rejects changed metadata after seek before drawing the second frame: %j',
  async change => {
    const browser = fakeBrowser(change);
    await expect(sampleVideoFrames(file(), new AbortController().signal)).rejects.toThrow(/changed during decoding/);
    expect(browser.seekTimes).toEqual([1, 3]);
    expect(browser.drawImage).toHaveBeenCalledOnce();
    expect(browser.revokeObjectURL).toHaveBeenCalledExactlyOnceWith('blob:synthetic');
    expect(browser.pause).toHaveBeenCalledOnce();
    expect(browser.load).toHaveBeenCalledOnce();
    expect(browser.canvas.width).toBe(0);
  }
);
