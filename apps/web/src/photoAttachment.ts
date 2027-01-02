const MAX_INPUT_BYTES = 12 * 1024 * 1024;
const MAX_OUTPUT_BYTES = 2 * 1024 * 1024;
const MAX_PIXELS = 24_000_000;
const TYPES = /^(?:image\/(?:png|jpeg|webp|heic|heif|avif))$/i;
export const PHOTO_ACCEPT = 'image/png,image/jpeg,image/webp,image/heic,image/heif,image/avif';

export async function normalizePhoto(file: File, signal: AbortSignal): Promise<File> {
  if (!TYPES.test(file.type) || file.size < 1 || file.size > MAX_INPUT_BYTES) throw new Error('Choose a photo no larger than 12 MiB (PNG, JPEG, WebP, AVIF or supported HEIC).');
  if (signal.aborted) throw new Error('Photo selection cancelled.');
  if (file.type === 'image/png' && file.size <= MAX_OUTPUT_BYTES) {
    const header = new Uint8Array(await file.slice(0, 33).arrayBuffer());
    if (header.length === 33 && [137,80,78,71,13,10,26,10].every((byte, index) => header[index] === byte)) {
      const view = new DataView(header.buffer);
      const width = view.getUint32(16), height = view.getUint32(20);
      if (width > 0 && height > 0 && width <= 1024 && height <= 1024 && header[24] === 8 && [2, 6].includes(header[25]!) && header[28] === 0) return file;
    }
  }
  const url = URL.createObjectURL(file);
  try {
    const image = await new Promise<HTMLImageElement>((resolve, reject) => {
      const element = new Image();
      const stop = () => { element.src = ''; cleanup(); reject(new Error('Photo selection cancelled.')); };
      const cleanup = () => { signal.removeEventListener('abort', stop); element.onload = element.onerror = null; };
      element.onload = () => { cleanup(); resolve(element); };
      element.onerror = () => { cleanup(); reject(new Error('This browser could not decode the photo. Try JPEG or PNG.')); };
      signal.addEventListener('abort', stop, { once: true });
      if (signal.aborted) stop(); else element.src = url;
    });
    if (!image.naturalWidth || !image.naturalHeight || image.naturalWidth * image.naturalHeight > MAX_PIXELS) throw new Error('Photo dimensions exceed the safe decode limit.');
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Photo conversion unavailable in this browser.');
    let scale = Math.min(1, 1024 / Math.max(image.naturalWidth, image.naturalHeight));
    for (let attempt = 0; attempt < 4; attempt++) {
      if (signal.aborted) throw new Error('Photo selection cancelled.');
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('Could not convert photo.');
      if (blob.size <= MAX_OUTPUT_BYTES && !signal.aborted) return new File([blob], 'photo.png', { type: 'image/png' });
      scale *= .75;
    }
    throw new Error('Converted photo exceeds the local 2 MiB bound.');
  } finally { URL.revokeObjectURL(url); }
}
