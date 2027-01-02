import { useEffect, useState } from 'react';

export const WELCOME_LINES = [
  'What are you doing?',
  'How’s your day going?',
  'What are you working on?',
  'What’s on your mind?',
  'What would you like to explore?',
  'Where should we begin?',
  'What are we building today?',
  'How can I help?',
] as const;

export function HomeGreeting() {
  const [index, setIndex] = useState(0);
  useEffect(() => {
    const motion = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    let timer: number | undefined;
    const configure = () => {
      window.clearInterval(timer);
      if (!motion?.matches) timer = window.setInterval(() => setIndex(value => (value + 1) % WELCOME_LINES.length), 10_000);
    };
    configure();
    motion?.addEventListener?.('change', configure);
    return () => {
      window.clearInterval(timer);
      motion?.removeEventListener?.('change', configure);
    };
  }, []);
  return <h2 key={index} className="home-greeting">{WELCOME_LINES[index]}</h2>;
}
