import { useEffect, useRef, useState, type FormEvent } from 'react';
import { visualObservation } from './transport';
import { normalizePhoto, PHOTO_ACCEPT } from './photoAttachment';

const MAX_IMAGE_BYTES = 2 * 1024 * 1024;
const OCR_LIMITATION = 'Unverified local text recognition. OCR may miss or misread text; it cannot describe objects or establish identity, authenticity, origin, or factual truth.';
const LIMITATION = 'Unverified visual observation. Image content alone cannot establish authenticity, identity, origin, or factual truth.';

function encode(file: File, signal: AbortSignal): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    const stop = () => reader.abort();
    const clean = () => signal.removeEventListener('abort', stop);
    reader.onload = () => {
      clean();
      const result = reader.result;
      if (signal.aborted || typeof result !== 'string' || !result.startsWith('data:image/png;base64,')) reject(new Error('Could not read PNG'));
      else resolve(result.slice('data:image/png;base64,'.length));
    };
    reader.onerror = reader.onabort = () => { clean(); reject(new Error('Could not read PNG')); };
    if (signal.aborted) { reject(new Error('Request cancelled')); return; }
    signal.addEventListener('abort', stop, { once: true });
    reader.readAsDataURL(file);
  });
}

export function VisionPanel({ mode = 'describe', disabled = false, onBusy, onAttachObservation, onDismiss, initialFile, nativePhoto = false }: { initialFile?: File; nativePhoto?: boolean; mode?: 'describe' | 'ocr'; disabled?: boolean; onBusy?: (busy: boolean) => void; onAttachObservation?: (text: string) => void; onDismiss?: () => void }) {
  const ocr = mode === 'ocr';
  const [file, setFile] = useState<File | null>(initialFile ?? null);
  const [preview, setPreview] = useState<{ file: File; url: string } | null>(null);
  const [question, setQuestion] = useState('What is visible in this image?');
  const [answer, setAnswer] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const run = useRef<AbortController | null>(null);
  useEffect(() => () => run.current?.abort(), []);
  useEffect(() => {
    if (!file || (nativePhoto ? !PHOTO_ACCEPT.split(",").includes(file.type) : (file.type !== 'image/png' || file.size > MAX_IMAGE_BYTES)) || file.size < 1 || file.size > 12 * 1024 * 1024 || typeof URL.createObjectURL !== 'function') {
      setPreview(null); return;
    }
    let url: string;
    try { url = URL.createObjectURL(file); } catch { setPreview(null); return; }
    setPreview({ file, url });
    return () => URL.revokeObjectURL(url);
  }, [file, nativePhoto]);
  function removeImage() {
    if (run.current || disabled) return;
    setFile(null); setAnswer(''); setError('');
    if (input.current) input.current.value = '';
  }
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file || (!ocr && !question.trim()) || run.current || disabled) return;
    if (!nativePhoto && (file.type !== 'image/png' || file.size < 1 || file.size > MAX_IMAGE_BYTES)) { setError('Choose a PNG no larger than 2 MiB.'); return; }
    const controller = new AbortController(); run.current = controller;
    setError(''); setAnswer(''); setBusy(true); onBusy?.(true);
    const timer = setTimeout(() => controller.abort(), ocr ? 40_000 : 110_000);
    try {
      const prepared = nativePhoto ? await normalizePhoto(file, controller.signal) : file;
      const image = await encode(prepared, controller.signal);
      const response = await fetch(ocr ? '/v1/vision/ocr' : '/v1/vision/analyze', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, cache: 'no-store', redirect: 'error', credentials: 'omit',
        body: JSON.stringify({ image, question: ocr ? 'Read visible text.' : question }), signal: controller.signal,
      });
      const payload: unknown = await response.json();
      if (typeof payload !== 'object' || payload === null) throw new Error('Invalid local vision response');
      const data = payload as Record<string, unknown>;
      if (!response.ok) throw new Error(ocr ? 'Local OCR unavailable or image rejected. Check PNG size/type and macOS Vision setup.' : nativePhoto ? 'Local image observer unavailable or photo rejected. Check the macOS Vision configuration.' : 'Local vision unavailable or image rejected. Check PNG size/type and local model setup.');
      if (data.verified !== false || typeof data.observation !== 'string' || !data.observation.trim() || data.observation.length > 8192) throw new Error('Invalid local vision response');
      if (!controller.signal.aborted) setAnswer(data.observation);
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Local vision failed');
      else setError('Stopped or timed out. Local inference may finish separately.');
    } finally {
      clearTimeout(timer);
      if (run.current === controller) { run.current = null; setBusy(false); onBusy?.(false); setFile(null); if (input.current) input.current.value = ''; }
    }
  }
  const content = <form onSubmit={submit} aria-label={ocr ? 'Local image text recognition' : 'Local image observation'}>
      <label>{nativePhoto ? "Choose photo" : "PNG image (≤2 MiB, ≤1024×1024)"}<input ref={input} type="file" accept={nativePhoto ? PHOTO_ACCEPT : "image/png"} disabled={busy || disabled} onChange={e => { setFile(e.target.files?.[0] ?? null); setError(''); setAnswer(''); }} /></label>
      {file && <div className="image-preview">{preview?.file === file && <img src={preview.url} alt="Selected local image preview" />}<button type="button" disabled={busy || disabled} onClick={removeImage}>Remove image</button></div>}
      {!ocr && <label>Question<input value={question} maxLength={500} disabled={busy || disabled} onChange={e => setQuestion(e.target.value)} /></label>}
      <div className="vision-actions"><button type="submit" disabled={!file || (!ocr && !question.trim()) || busy || disabled}>{ocr ? 'Read image text' : 'Analyze image'}</button>{busy && <button type="button" onClick={() => run.current?.abort()}>Stop</button>}</div>
      <p className="vision-note">{nativePhoto ? 'Local macOS category predictions and recognized text may be inaccurate. The text model receives the observation, not pixels.' : ocr ? OCR_LIMITATION : LIMITATION} {nativePhoto ? 'Processed on this device only.' : ocr ? 'Image processed only using macOS Vision on this device.' : 'Image sent only to the configured local model.'} This tool does not save the image or add it to chat history.</p>
      {busy && <p role="status">{ocr ? 'Reading image text locally…' : 'Analyzing image locally…'}</p>}{error && <p role="alert">{error}</p>}{answer && <div aria-live="polite"><h3>{ocr ? 'Recognized text' : 'Local observation'}</h3><p className="vision-result">{answer}</p>{onAttachObservation && <button type="button" disabled={disabled || Boolean(busy) || !visualObservation(answer)} onClick={() => onAttachObservation(answer)} title={visualObservation(answer) ? "Attach to next new local chat message" : "Observation is too large or not eligible for attachment"}>Attach observation</button>}</div>}
    </form>;
  if (onDismiss) return <section className="vision-panel embedded-vision" aria-label={ocr ? 'Local image text recognition' : 'Local image analysis'}><div className="analysis-heading"><h3>{ocr ? 'Read image text' : 'Local image analysis'}</h3><button type="button" disabled={Boolean(busy) || disabled} onClick={onDismiss}>Close image tool</button></div>{content}</section>;
  return <details className="vision-panel"><summary><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8" cy="9" r="1.5"/><path d="m4 17 5-5 4 4 3-3 4 4"/></svg><span>{ocr ? 'Read image text' : 'Describe image'}</span></summary>{content}</details>;
}
