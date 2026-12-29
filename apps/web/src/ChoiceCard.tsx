import { useId, useState } from 'react';

type Choice = { question: string; options: string[] };
const unsafe = /[<>\[\]{}*_`~\\]|[\p{Cc}\p{Cf}]|(?:[a-z][a-z0-9+.-]*:\/\/|(?:https?|mailto|javascript|data):|www\.|\b[a-z0-9-]+\.[a-z]{2,}(?:\b|\/))/iu;
function plain(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length <= max && Boolean(value.trim()) && !unsafe.test(value);
}

export function parseChoice(fence: string): Choice | undefined {
  if (fence.length > 2048) return undefined;
  const match = /^ {0,3}```keye-choice[ \t]*\r?\n([\s\S]*?)\r?\n {0,3}```[ \t]*$/.exec(fence);
  if (!match) return undefined;
  try {
    const value: unknown = JSON.parse(match[1]!);
    if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
    const { question, options } = value as Record<string, unknown>;
    if (Object.keys(value).length !== 2 || !plain(question, 240) || !Array.isArray(options)
      || options.length < 2 || options.length > 5 || !options.every(option => plain(option, 120))) return undefined;
    const trimmed = options.map(option => option.trim());
    if (new Set(trimmed.map(option => option.normalize('NFKC').replace(/\s+/g, ' ').toLowerCase())).size !== trimmed.length) return undefined;
    return { question: question.trim(), options: trimmed };
  } catch { return undefined; }
}

export function ChoiceCard({ choice, onChoice }: { choice: Choice; onChoice: (answer: string) => void }) {
  const label = useId();
  const [custom, setCustom] = useState(false);
  const [answer, setAnswer] = useState('');
  const [selected, setSelected] = useState('');
  const choose = (value: string) => {
    onChoice(value);
    setSelected(value);
    setCustom(false);
    setAnswer('');
  };
  return <section className="choice-card" aria-label="Choose an answer">
    <h3 className="choice-question" id={label}>{choice.question}</h3>
    <div className="choice-options" role="group" aria-labelledby={label}>
      {choice.options.map((option, index) => <button className="choice-option" key={option} type="button" aria-label={`${String.fromCharCode(65 + index)}. ${option}`} aria-pressed={selected === option} onClick={() => choose(option)}><span className="choice-letter" aria-hidden="true">{String.fromCharCode(65 + index)}</span><span>{option}</span></button>)}
    </div>
    {custom ? <form className="choice-custom" onSubmit={event => { event.preventDefault(); if (answer.trim()) choose(answer.trim()); }}>
      <label htmlFor={`${label}-custom`}>Custom answer</label><input id={`${label}-custom`} value={answer} maxLength={240} onChange={event => setAnswer(event.target.value)} />
      <button type="submit" disabled={!answer.trim()}>Use answer</button><button type="button" onClick={() => { setCustom(false); setAnswer(''); }}>Cancel</button>
    </form> : <button className="choice-custom" type="button" onClick={() => setCustom(true)}>Write my own answer</button>}
    <p className="choice-status" role="status">{selected ? 'Answer selected. Review your draft before sending.' : ''}</p>
  </section>;
}
