import { useEffect, useRef, useState, type FormEvent } from 'react';
import { visualObservation } from './transport';
import { sampleVideoFrames, type SampledFrames } from './videoFrames';

const LIMITATION = 'Unverified visual observation. Two ordered still frames are not continuous video or proof of timing, motion, identity, authenticity, or events between them.';
const MODEL = 'qwen3-vl:2b-instruct-q4_K_M';

export function VideoFramesPanel({ disabled = false, onBusy, onAttachObservation, onDismiss }: { disabled?: boolean; onBusy?: (busy: boolean) => void; onAttachObservation?: (text: string) => void; onDismiss?: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [samples, setSamples] = useState<SampledFrames | null>(null);
  const [question, setQuestion] = useState('Describe the visible differences between the first and second frame.');
  const [answer, setAnswer] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState<'sampling' | 'analyzing' | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const run = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; if (run.current) { run.current.abort(); run.current = null; onBusy?.(false); } };
  }, [onBusy]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (run.current || disabled || (!samples && !file) || (samples && !question.trim())) return;
    const controller = new AbortController(); run.current = controller;
    const prepared = samples;
    setBusy(prepared ? 'analyzing' : 'sampling'); setError(''); setAnswer(''); onBusy?.(true);
    const timer = prepared ? setTimeout(() => controller.abort(), 145_000) : undefined;
    try {
      if (!prepared) {
        const extracted = await sampleVideoFrames(file!, controller.signal);
        if (!controller.signal.aborted && mounted.current) setSamples(extracted);
      } else {
        const response = await fetch('/v1/vision/frames', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, cache: 'no-store', redirect: 'error', credentials: 'omit',
          body: JSON.stringify({ frames: prepared.map(frame => frame.encoded), question }), signal: controller.signal,
        });
        if (!response.ok) throw new Error('Local frame analysis unavailable or rejected. Check the enabled local vision profile.');
        const payload: unknown = await response.json();
        if (typeof payload !== 'object' || payload === null) throw new Error('Invalid local frame response');
        const data = payload as Record<string, unknown>;
        const frameMetadata = data.frames;
        if (data.verified !== false || data.model !== MODEL || typeof data.observation !== 'string' || !data.observation.trim()
            || data.observation.length > 8192 || !Array.isArray(frameMetadata) || frameMetadata.length !== 2
            || frameMetadata.some((frame, index) => !frame || frame.index !== index + 1
                 || frame.width !== prepared[index]!.width || frame.height !== prepared[index]!.height))
          throw new Error('Invalid local frame response');
        if (!controller.signal.aborted && mounted.current) setAnswer(data.observation);
      }
    } catch (reason) {
      if (!mounted.current) return;
      if (controller.signal.aborted) setError(prepared ? 'Stopped or timed out. Local inference may finish separately.' : 'Video sampling stopped.');
      else setError(reason instanceof Error ? reason.message : 'Local frame processing failed.');
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      if (run.current === controller) {
        run.current = null; onBusy?.(false);
        if (mounted.current) {
          setBusy(null); setFile(null);
          if (input.current) input.current.value = '';
          if (prepared || controller.signal.aborted) setSamples(null);
        }
      }
    }
  }

  const content = <form onSubmit={submit} aria-label="Local ordered video frame observation">
      <label>MP4 or WebM (≤20 MiB, 0.25–30 seconds)<input ref={input} type="file" accept="video/mp4,video/webm" disabled={Boolean(busy) || disabled}
        onChange={event => { setFile(event.target.files?.[0] ?? null); setSamples(null); setError(''); setAnswer(''); }} /></label>
      {samples && <div className="vision-actions" aria-label="Locally sampled frames">
        {samples.map((frame, index) => <div key={index} style={{ minWidth: 0, flex: "1 1 0" }}><img src={`data:image/png;base64,${frame.encoded}`} alt={`Sampled frame ${index + 1}`} width={frame.width} height={frame.height} style={{ maxWidth: '100%', height: 'auto', maxHeight: 112, objectFit: 'contain' }} />
          <p className="vision-note">Frame {index + 1} · seek target {frame.targetSeconds.toFixed(2)} s</p></div>)}
      </div>}
      <label>Question<input value={question} maxLength={500} disabled={Boolean(busy) || disabled} onChange={event => setQuestion(event.target.value)} /></label>
      <div className="vision-actions"><button type="submit" disabled={Boolean(busy) || disabled || (!samples && !file) || Boolean(samples && !question.trim())}>{samples ? 'Analyze sampled frames' : 'Sample two frames'}</button>
        {busy && <button type="button" onClick={() => run.current?.abort()}>Stop</button>}
        {!busy && samples && <button type="button" onClick={() => { setSamples(null); setAnswer(''); setError(''); }}>Discard frames</button>}
      </div>
      <p className="vision-note">{LIMITATION} The video and audio stay in this browser. Only two sampled PNGs are sent after you choose Analyze sampled frames. Nothing is added to chat history.</p>
      {busy && <p role="status">{busy === 'sampling' ? 'Sampling two frames locally…' : 'Local model analyzing two frames…'}</p>}
      {error && <p role="alert">{error}</p>}
      {answer && <div aria-live="polite"><h3>Local frame observation</h3><p className="vision-result">{answer}</p>{onAttachObservation && <button type="button" disabled={disabled || Boolean(busy) || !visualObservation(answer)} onClick={() => onAttachObservation(answer)} title={visualObservation(answer) ? "Attach to next new local chat message" : "Observation is too large or not eligible for attachment"}>Attach observation</button>}</div>}
    </form>;
  if (onDismiss) return <section className="vision-panel embedded-vision" aria-label="Local video frame analysis"><div className="analysis-heading"><h3>Local video frame analysis</h3><button type="button" disabled={Boolean(busy) || disabled} onClick={onDismiss}>Close video tool</button></div>{content}</section>;
  return <details className="vision-panel"><summary><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9 5 3-5 3z"/></svg><span>Describe video frames</span></summary>{content}</details>;
}
