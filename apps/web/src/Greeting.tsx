import { useEffect, useState, type FormEvent } from 'react';

export const GREETING_NAME_KEY = 'keye.greeting-name.v1';
export const GREETING_ONBOARDING_KEY = 'keye.greeting-onboarding.v1';

export function normalizeGreetingName(value: string): string {
  return Array.from(value.replace(/[\p{Cc}\p{Bidi_Control}]/gu, '').replace(/\s+/gu, ' ').trim()).slice(0, 40).join('');
}

export function greetingAt(date: Date, name = ''): string {
  const hour = date.getHours();
  const period = hour < 12 ? 'morning' : hour < 18 ? 'afternoon' : 'evening';
  const displayName = normalizeGreetingName(name);
  return `Good ${period}${displayName ? `, ${displayName}` : ''}`;
}

function readGreetingName(): string {
  try { return normalizeGreetingName(localStorage.getItem(GREETING_NAME_KEY) ?? ''); }
  catch { return ''; }
}

function readOnboardingDone(): boolean {
  try { return Boolean(readGreetingName()) || localStorage.getItem(GREETING_ONBOARDING_KEY) === 'done'; }
  catch { return false; }
}

export function useGreetingName() {
  const [name, setName] = useState(readGreetingName);
  const [onboardingDone, setOnboardingDone] = useState(readOnboardingDone);
  useEffect(() => {
    const update = (event: StorageEvent) => {
      if (event.key === GREETING_NAME_KEY || event.key === null) setName(readGreetingName());
      if (event.key === GREETING_NAME_KEY || event.key === GREETING_ONBOARDING_KEY || event.key === null) setOnboardingDone(readOnboardingDone());
    };
    window.addEventListener('storage', update);
    return () => window.removeEventListener('storage', update);
  }, []);
  function saveName(value: string): boolean {
    const normalized = normalizeGreetingName(value);
    setName(normalized);
    setOnboardingDone(true);
    try {
      if (normalized) localStorage.setItem(GREETING_NAME_KEY, normalized);
      else localStorage.removeItem(GREETING_NAME_KEY);
      localStorage.setItem(GREETING_ONBOARDING_KEY, 'done');
      return true;
    } catch { return false; }
  }
  return { name, saveName, onboardingDone };
}

export function GreetingOnboarding({ name, onboardingDone, onSave }: { name: string; onboardingDone: boolean; onSave: (value: string) => boolean }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(name);
  const [notice, setNotice] = useState('');
  const open = editing || !onboardingDone;
  useEffect(() => { setDraft(name); }, [name]);
  function save(value: string) {
    const normalized = normalizeGreetingName(value);
    setDraft(normalized);
    setNotice(onSave(normalized) ? '' : 'Updated for this session. Browser storage unavailable.');
    setEditing(false);
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); save(draft);
  }
  return <div className="greeting-onboarding">
    {open ? <form className="greeting-setting" onSubmit={submit}>
      <label htmlFor="greeting-name">What should we call you?</label>
      <input id="greeting-name" value={draft} onChange={event => { setDraft(event.currentTarget.value); setNotice(''); }} maxLength={80} autoComplete="off" placeholder="Your name (optional)" />
      <p className="greeting-setting-note">Only saved in this browser for your greeting.</p>
      <div className="greeting-actions"><button type="submit" disabled={!draft.trim()}>Continue</button><button type="button" onClick={() => save('')}>{editing ? 'Clear name' : 'Skip'}</button>{editing && <button type="button" onClick={() => { setDraft(name); setEditing(false); }}>Cancel</button>}</div>
    </form> : <button className="greeting-edit" type="button" onClick={() => { setDraft(name); setEditing(true); }}>{name ? 'Change greeting name' : 'Personalize greeting'}</button>}
    {notice && <p className="greeting-setting-note" role="status">{notice}</p>}
  </div>;
}

export function HomeGreeting({ name }: { name: string }) {
  const [date, setDate] = useState(() => new Date());
  useEffect(() => {
    const update = () => setDate(new Date());
    const timer = window.setInterval(update, 60_000);
    window.addEventListener('focus', update);
    document.addEventListener('visibilitychange', update);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('focus', update);
      document.removeEventListener('visibilitychange', update);
    };
  }, []);
  return <div className="home-greeting">
    <h2><img className="home-mark" src="/icons/k-mark.svg" width="52" height="52" alt="" /><span>{greetingAt(date, name)}</span></h2>
    <p>How can I help?</p>
  </div>;
}
