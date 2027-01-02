import { useLayoutEffect, useRef, useState } from 'react';

type RevealStatus = 'loading' | 'streaming' | 'complete' | 'error' | 'aborted' | 'partial';

const isLive = (status: RevealStatus) => status === 'loading' || status === 'streaming';

export function canTypewrite(text: string) {
  return text.length >= 24 && text.length <= 16000
    && !/(?:```|~~~|https?:\/\/|\[.*\]\(|^\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s)|\*\*|\r)/m.test(text);
}

export function graphemes(text: string) {
  const segmenter = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter(undefined, { granularity: 'grapheme' }) : null;
  return segmenter ? Array.from(segmenter.segment(text), part => part.segment) : Array.from(text);
}

export function useTypewriter(text: string, status: RevealStatus, enabled: boolean) {
  const live = useRef(enabled && isLive(status));
  const shown = useRef(text);
  const [visible, setVisible] = useState(text);
  const [motionOff, setMotionOff] = useState(() => Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches));

  useLayoutEffect(() => {
    if (enabled && isLive(status)) live.current = true;
    const motion = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    const publish = (next: string) => {
      if (shown.current === next) return;
      shown.current = next;
      setVisible(next);
    };
    const stop = () => {
      publish(text);
      if (status === 'complete') live.current = false;
    };
    if (!enabled || !live.current || (!isLive(status) && status !== 'complete') || !canTypewrite(text)
        || motion?.matches || document.hidden || !text.startsWith(shown.current)) {
      stop();
      setMotionOff(Boolean(motion?.matches));
      return;
    }
    if (shown.current === text) { if (status === 'complete') live.current = false; return; }

    const remaining = graphemes(text.slice(shown.current.length));
    const prefix = shown.current;
    let frame = 0;
    let start: number | null = null;
    let finished = false;
    const duration = Math.max(120, Math.min(650, remaining.length * 5));
    const complete = () => {
      if (finished) return;
      finished = true;
      cancelAnimationFrame(frame);
      stop();
    };
    const update = (now: number) => {
      if (finished) return;
      if (start === null) start = now;
      const fraction = Math.min(1, (now - start) / duration);
      const count = Math.max(1, Math.ceil(fraction * remaining.length));
      publish(prefix + remaining.slice(0, count).join(''));
      if (fraction < 1) frame = requestAnimationFrame(update);
      else complete();
    };
    const preference = () => {
      setMotionOff(Boolean(motion?.matches));
      if (motion?.matches || document.hidden) complete();
    };
    publish(prefix + remaining.slice(0, 1).join(''));
    motion?.addEventListener?.('change', preference);
    document.addEventListener('visibilitychange', preference);
    frame = requestAnimationFrame(update);
    return () => {
      finished = true;
      cancelAnimationFrame(frame);
      motion?.removeEventListener?.('change', preference);
      document.removeEventListener('visibilitychange', preference);
    };
  }, [text, status, enabled]);

  const animate = enabled && live.current && !motionOff && canTypewrite(text) && (isLive(status) || status === 'complete')
    && text.startsWith(visible);
  return { text: animate ? visible : text, pending: animate && visible !== text, caret: animate && (isLive(status) || visible !== text) };
}
