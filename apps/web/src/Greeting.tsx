import { useEffect, useState, type FormEvent } from 'react';

export const GREETING_NAME_KEY = 'keye.greeting-name.v1';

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

export function useGreetingName() {
  const [name, setName] = useState(readGreetingName);
  useEffect(() => {
    const update = (event: StorageEvent) => {
      if (event.key === GREETING_NAME_KEY || event.key === null) setName(readGreetingName());
    };
    window.addEventListener('storage', update);
    return () => window.removeEventListener('storage', update);
  }, []);
  function saveName(value: string): boolean {
    const normalized = normalizeGreetingName(value);
    setName(normalized);
    try {
      if (normalized) localStorage.setItem(GREETING_NAME_KEY, normalized);
      else localStorage.removeItem(GREETING_NAME_KEY);
      return true;
    } catch { return false; }
  }
  return { name, saveName };
}

export function GreetingNameSetting({ name, onSave }: { name: string; onSave: (value: string) => boolean }) {
  const [draft, setDraft] = useState(name);
  const [notice, setNotice] = useState('');
  useEffect(() => { setDraft(name); }, [name]);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const normalized = normalizeGreetingName(draft);
    setDraft(normalized);
    setNotice(onSave(normalized) ? (normalized ? 'Name saved in this browser.' : 'Greeting name cleared.') : 'Updated for this session. Browser storage unavailable.');
  }
  return <form className="greeting-setting" onSubmit={submit}>
    <label htmlFor="greeting-name">Greeting name (optional)</label>
    <input id="greeting-name" value={draft} onChange={event => { setDraft(event.currentTarget.value); setNotice(''); }} maxLength={80} autoComplete="off" placeholder="Your display name" />
    <p className="greeting-setting-note">Only for the greeting. Never sent to the model.</p>
    <button type="submit">{draft.trim() ? 'Save greeting name' : 'Clear greeting name'}</button>
    {notice && <p className="greeting-setting-note" role="status">{notice}</p>}
  </form>;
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
    <h2><img className="home-mark" src="/icons/k-192.png" width="52" height="52" alt="" /><span>{greetingAt(date, name)}</span></h2>
    <p>How can I help?</p>
  </div>;
}
