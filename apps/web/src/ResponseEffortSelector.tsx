import { useEffect, useId, useRef, useState } from 'react';
import type { ResponseEffort } from './transport';
import './responseEffort.css';

export type EffortChoice = 'auto' | ResponseEffort;
const choices: Record<EffortChoice, { label: string; description: string }> = {
  auto: { label: 'Auto', description: 'Choose the response budget automatically.' },
  low: { label: 'Low', description: 'Quicker, concise responses.' },
  medium: { label: 'Medium', description: 'More room for detailed responses.' },
  high: { label: 'High', description: 'Most room for a detailed answer.' },
};
const budgets: Record<EffortChoice, string> = { auto: 'Automatic generation budget.', low: '256 output tokens maximum; 2048 context tokens.', medium: '512 output tokens maximum; 4096 context tokens.', high: '1024 output tokens maximum; 4096 context tokens.' };
const orderedChoices: EffortChoice[] = ['auto', 'low', 'medium', 'high'];

export function ResponseEffortSelector({ value, levels, attachment, disabled, onChange }: {
  value: EffortChoice;
  levels: readonly ResponseEffort[];
  attachment: boolean;
  disabled: boolean;
  onChange: (value: EffortChoice) => void;
}) {
  const [open, setOpen] = useState(false);
  const region = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popup = useRef<HTMLDivElement>(null);
  const id = useId();
  const inactive = attachment || disabled;
  const selected = attachment || (value !== 'auto' && !levels.includes(value)) ? 'auto' : value;
  function close(focus: boolean) {
    setOpen(false);
    if (focus) trigger.current?.focus();
  }
  useEffect(() => {
    if (inactive) setOpen(false);
  }, [inactive]);
  useEffect(() => {
    if (!open || inactive) return;
    popup.current?.querySelector<HTMLButtonElement>('button[aria-pressed="true"]')?.focus();
    const outside = (event: PointerEvent) => {
      if (event.target instanceof Node && !region.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener('pointerdown', outside);
    return () => document.removeEventListener('pointerdown', outside);
  }, [open, inactive]);
  return <div ref={region} className="response-effort" onBlur={event => {
    if (!(event.relatedTarget instanceof Node) || !region.current?.contains(event.relatedTarget)) setOpen(false);
  }} onKeyDown={event => {
    if (event.key === 'Escape' && open) { event.preventDefault(); event.stopPropagation(); close(true); }
  }}>
    <button ref={trigger} type="button" className="response-effort-trigger" disabled={inactive}
      aria-label={`Response effort: ${choices[selected].label}`} aria-expanded={open && !inactive} aria-controls={id}
      title={attachment ? 'Attachments use Auto effort.' : 'Response effort changes the local generation budget.'}
      onClick={() => setOpen(current => !current)}>
      <span>{choices[selected].label}</span>
      <svg aria-hidden="true" width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round"><path d="m3 4.5 3 3 3-3"/></svg>
    </button>
    <div ref={popup} id={id} hidden={!open || inactive} role="group" aria-label="Response effort options" className="response-effort-menu">
      {orderedChoices.filter(choice => choice === 'auto' || levels.includes(choice)).map(choice => <button key={choice} type="button" aria-pressed={selected === choice} aria-label={choices[choice].label} aria-describedby={`${id}-${choice} ${id}-${choice}-budget`}
        onClick={() => { onChange(choice); close(true); }}>
        <span className="response-effort-choice"><strong>{choices[choice].label}</strong>{selected === choice && <span aria-hidden="true">✓</span>}</span>
        <span className="response-effort-description" id={`${id}-${choice}`}>{choices[choice].description}</span><span className="sr-only" id={`${id}-${choice}-budget`}>{budgets[choice]}</span>
      </button>)}
      <p>Higher effort may take longer. More tokens do not guarantee accuracy.</p>
    </div>
  </div>;
}
