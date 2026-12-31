import { useId, useRef, useState } from 'react';

type Choice = { question: string; options: string[] };
export type ChoiceSelection = { offset: number; answer: string };
export type ChoiceHandler = (answer: string, offset: number, custom: boolean) => boolean | void;
const unsafe = /[<>\[\]{}*_`~\\]|[\p{Cc}\p{Cf}\p{Cs}]|(?:[a-z][a-z0-9+.-]*:\/\/|(?:https?|mailto|javascript|data):|www\.|\b[a-z0-9-]+\.[a-z]{2,}(?:\b|\/))/iu;
const indexLiteral = /(?<![\p{L}\p{N}_])[A-Za-z_][A-Za-z0-9_]{0,31}\[-?[0-9]{1,6}\](?![\p{L}\p{N}_(])/gu;
function plain(value: unknown, max: number, allowIndex = false): value is string {
  return typeof value === 'string' && value.length <= max && Boolean(value.trim()) && !unsafe.test(allowIndex ? value.replace(indexLiteral, 'indexitem') : value);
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
      || options.length < 2 || options.length > 5 || !options.every(option => plain(option, 120, true))) return undefined;
    const trimmed = options.map(option => option.trim());
    if (new Set(trimmed.map(option => option.normalize('NFKC').replace(/\s+/g, ' ').toLowerCase())).size !== trimmed.length) return undefined;
    return { question: question.trim(), options: trimmed };
  } catch { return undefined; }
}

export function ChoiceCard({ choice, selected, onChoice }: { choice: Choice; selected?: string; onChoice?: (answer: string, custom: boolean) => boolean | void }) {
  const label = useId();
  const [custom, setCustom] = useState(false);
  const [answer, setAnswer] = useState('');
  const [chosen, setChosen] = useState('');
  const locked = useRef(false);
  const selection = selected || chosen;
  const disabled = !onChoice || Boolean(selection);
  const choose = (value: string, isCustom: boolean) => {
    if (disabled || locked.current || !onChoice) return;
    locked.current = true;
    if (onChoice(value, isCustom) === false) { locked.current = false; return; }
    if (isCustom) locked.current = false;
    else setChosen(value);
    setCustom(false);
    setAnswer('');
  };
  return <section className="choice-card" aria-label="Choose an answer">
    <h3 className="choice-question" id={label}>{choice.question}</h3>
    <div className="choice-options" role="group" aria-labelledby={label}>
      {choice.options.map((option, index) => <button className="choice-option" key={option} type="button" aria-label={`${String.fromCharCode(65 + index)}. ${option}`} aria-pressed={selection === option} disabled={disabled} onClick={() => choose(option, false)}><span className="choice-letter" aria-hidden="true">{String.fromCharCode(65 + index)}</span><span>{option}</span></button>)}
    </div>
    {!disabled && (custom ? <form className="choice-custom" onSubmit={event => { event.preventDefault(); if (answer.trim()) choose(answer.trim(), true); }}>
      <label htmlFor={`${label}-custom`}>Custom answer</label><input id={`${label}-custom`} value={answer} maxLength={240} onChange={event => setAnswer(event.target.value)} />
      <button type="submit" disabled={!answer.trim()}>Use answer</button><button type="button" onClick={() => { setCustom(false); setAnswer(''); }}>Cancel</button>
    </form> : <button className="choice-custom" type="button" onClick={() => setCustom(true)}>Write my own answer</button>)}
    <p className="choice-status" role="status">{selection ? 'Answer selected.' : ''}</p>
  </section>;
}
