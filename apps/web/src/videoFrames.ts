export const MAX_VIDEO_BYTES = 20 * 1024 * 1024;
export const MAX_VIDEO_SECONDS = 30;
export const MAX_FRAME_BYTES = 512 * 1024;
export const MAX_FRAME_DIM = 256;
export const VIDEO_DECODE_MS = 15_000;
const VIDEO_MAX_EDGE = 1920;
const VIDEO_MAX_PIXELS = 1920 * 1080;
export type SampledFrame = { encoded: string; width: number; height: number; targetSeconds: number };
export type SampledFrames = readonly [SampledFrame, SampledFrame];

function active(signal: AbortSignal) {
  if (signal.aborted) throw signal.reason instanceof Error ? signal.reason : new Error('Video sampling cancelled.');
}

function bounded<T>(operation: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const clean = () => signal.removeEventListener('abort', abort);
    const abort = () => { clean(); reject(signal.reason instanceof Error ? signal.reason : new Error('Video sampling cancelled.')); };
    if (signal.aborted) { abort(); operation.catch(() => undefined); return; }
    signal.addEventListener('abort', abort, { once: true });
    operation.then(value => { clean(); resolve(value); }, error => { clean(); reject(error); });
  });
}

function mediaEvent(video: HTMLVideoElement, events: readonly string[], signal: AbortSignal, action: () => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const clean = () => {
      for (const event of events) video.removeEventListener(event, done);
      video.removeEventListener('error', fail);
      signal.removeEventListener('abort', abort);
    };
    const done = () => { clean(); resolve(); };
    const fail = () => { clean(); reject(new Error('The browser could not decode this video.')); };
    const abort = () => { clean(); reject(signal.reason instanceof Error ? signal.reason : new Error('Video sampling cancelled.')); };
    if (signal.aborted) { abort(); return; }
    for (const event of events) video.addEventListener(event, done, { once: true });
    video.addEventListener('error', fail, { once: true });
    signal.addEventListener('abort', abort, { once: true });
    try { action(); } catch (error) { clean(); reject(error); }
  });
}

function asBase64(bytes: Uint8Array) {
  let binary = '';
  for (let offset = 0; offset < bytes.length; offset += 8192) binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192));
  return btoa(binary);
}

function assertVideoFile(file: File) {
  if (!['video/mp4', 'video/webm'].includes(file.type) || file.size < 12 || file.size > MAX_VIDEO_BYTES)
    throw new Error('Choose an MP4 or WebM video no larger than 20 MiB.');
}

function videoHeader(type: string, bytes: Uint8Array) {
  return type === 'video/mp4' ? bytes.length >= 12 && String.fromCharCode(...bytes.subarray(4, 8)) === 'ftyp'
    : bytes.length >= 4 && bytes[0] === 0x1a && bytes[1] === 0x45 && bytes[2] === 0xdf && bytes[3] === 0xa3;
}

function pngFrame(bytes: Uint8Array, width: number, height: number) {
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (bytes.length < 33 || bytes.length > MAX_FRAME_BYTES || signature.some((value, i) => bytes[i] !== value)
      || String.fromCharCode(...bytes.subarray(12, 16)) !== 'IHDR')
    throw new Error('The browser did not produce a bounded PNG frame.');
  const header = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (header.getUint32(8) !== 13 || header.getUint32(16) !== width || header.getUint32(20) !== height
      || bytes[24] !== 8 || (bytes[25] !== 2 && bytes[25] !== 6) || bytes[26] !== 0 || bytes[27] !== 0 || bytes[28] !== 0)
    throw new Error('The browser produced an unsupported PNG frame.');
}

export async function sampleVideoFrames(file: File, externalSignal: AbortSignal): Promise<SampledFrames> {
  active(externalSignal); assertVideoFile(file);
  const controller = new AbortController();
  const signal = controller.signal;
  const cancel = () => controller.abort(new Error('Video sampling cancelled.'));
  externalSignal.addEventListener('abort', cancel, { once: true });
  const deadline = setTimeout(() => controller.abort(new Error('Video decoding timed out. Try a shorter supported video.')), VIDEO_DECODE_MS);
  let video: HTMLVideoElement | undefined;
  let canvas: HTMLCanvasElement | undefined;
  let url: string | undefined;
  try {
    const header = new Uint8Array(await bounded(file.slice(0, 12).arrayBuffer(), signal));
    active(signal);
    if (!videoHeader(file.type, header)) throw new Error('The selected file does not match its MP4 or WebM format.');
    video = document.createElement('video');
    canvas = document.createElement('canvas');
    video.preload = 'metadata'; video.muted = true; video.playsInline = true;
    url = URL.createObjectURL(file);
    const source = url;
    const decoder = video;
    await mediaEvent(decoder, ['loadedmetadata'], signal, () => { decoder.src = source; });
    active(signal);
    const duration = decoder.duration, sourceWidth = decoder.videoWidth, sourceHeight = decoder.videoHeight;
    if (!Number.isFinite(duration) || duration < 0.25 || duration > MAX_VIDEO_SECONDS
        || !Number.isSafeInteger(sourceWidth) || !Number.isSafeInteger(sourceHeight)
        || sourceWidth < 1 || sourceHeight < 1 || Math.max(sourceWidth, sourceHeight) > VIDEO_MAX_EDGE
        || sourceWidth * sourceHeight > VIDEO_MAX_PIXELS)
      throw new Error('Use a finite video 0.25–30 seconds long, at most 1920 pixels per edge and 1080p total pixels.');
    decoder.preload = 'auto';
    const scale = Math.min(1, MAX_FRAME_DIM / Math.max(sourceWidth, sourceHeight));
    const width = Math.max(1, Math.floor(sourceWidth * scale)), height = Math.max(1, Math.floor(sourceHeight * scale));
    canvas.width = width; canvas.height = height;
    const target = canvas;
    const context = target.getContext('2d', { alpha: false });
    if (!context) throw new Error('Canvas frame extraction is unavailable in this browser.');
    async function capture(targetSeconds: number): Promise<SampledFrame> {
      active(signal);
      await mediaEvent(decoder, ['seeked'], signal, () => { decoder.currentTime = targetSeconds; });
      if (decoder.readyState < 2) await mediaEvent(decoder, ['loadeddata', 'canplay'], signal, () => undefined);
      active(signal);
      if (decoder.readyState < 2) throw new Error('The requested video frame is unavailable.');
      if (decoder.videoWidth !== sourceWidth || decoder.videoHeight !== sourceHeight || decoder.duration !== duration)
        throw new Error('Video dimensions or duration changed during decoding. Use a fixed-resolution video with a stable duration.');
      context!.drawImage(decoder, 0, 0, width, height);
      const blob = await bounded(new Promise<Blob | null>(resolve => target.toBlob(resolve, 'image/png')), signal);
      if (!blob || blob.type !== 'image/png' || blob.size < 1 || blob.size > MAX_FRAME_BYTES)
        throw new Error('The sampled PNG exceeds the 512 KiB frame limit.');
      const bytes = new Uint8Array(await bounded(blob.arrayBuffer(), signal));
      active(signal); pngFrame(bytes, width, height);
      return { encoded: asBase64(bytes), width, height, targetSeconds };
    }
    const first = await capture(duration * 0.25);
    const second = await capture(duration * 0.75);
    active(signal);
    return [first, second];
  } finally {
    clearTimeout(deadline);
    externalSignal.removeEventListener('abort', cancel);
    try { if (video) { video.pause(); video.removeAttribute('src'); video.load(); } }
    finally { if (url) URL.revokeObjectURL(url); if (canvas) { canvas.width = 0; canvas.height = 0; } }
  }
}
