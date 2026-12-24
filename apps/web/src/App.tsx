import { useCallback, useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from 'react';
import Markdown from 'react-markdown';
import { useVirtualizer } from '@tanstack/react-virtual';
import { frameBatch, type Usage } from './stream';
import { runtimeTransport, TransportError, type ChatMessage, type ChatTransport } from './transport';

type Status = 'loading' | 'streaming' | 'complete' | 'error' | 'aborted' | 'partial';
type Message = { id: string; role: 'user' | 'assistant'; text: string; status: Status; model?: string; usage?: Usage; error?: string; retryable?: boolean };
type Conversation = { id: string; title: string; messages: Message[] };
const uid = () => crypto.randomUUID();
const blank = (): Conversation => ({ id: uid(), title: 'New conversation', messages: [] });
const statusLabels: Record<Status, string> = { loading: 'Preparing response', streaming: 'Streaming', complete: 'Complete', error: 'Response failed', aborted: 'Stopped', partial: 'Response cut off' };

function CodeBlock({ children }: { children?: ReactNode }) {
  const pre = useRef<HTMLPreElement>(null); const [label, setLabel] = useState('Copy');
  async function copy() {
    try { await navigator.clipboard.writeText(pre.current?.textContent ?? ''); setLabel('Copied'); }
    catch { setLabel('Copy unavailable'); }
  }
  return <div className="code-block"><div className="code-head"><span>Code</span><button onClick={copy} type="button" aria-label="Copy code">{label}</button></div><pre ref={pre}>{children}</pre><span className="sr-only" aria-live="polite">{label}</span></div>;
}

function Bubble({ message: m }: { message: Message }) {
  const assistant = m.role === 'assistant';
  return <article className={`message ${m.role}`} aria-label={`${assistant ? 'Rey' : 'You'} message`}>
    <div className="message-meta"><span>{assistant ? 'Rey' : 'You'}</span>{assistant && <span className={`status ${m.status}`}>{statusLabels[m.status]}</span>}</div>
    <div className="message-content" aria-live={assistant && (m.status === 'streaming' || m.status === 'loading') ? 'polite' : undefined}>
      {m.status === 'loading' && <div className="skeleton" aria-label="Preparing response"><i /><i /><i /></div>}
      {m.text && (assistant ? <Markdown skipHtml components={{ pre: ({ children }) => <CodeBlock>{children}</CodeBlock>, img: ({ alt }) => <span>[Image: {alt || 'unavailable'}]</span> }}>{m.text}</Markdown> : <p className="user-text">{m.text}</p>)}
      {m.status === 'streaming' && <span className="cursor" aria-hidden="true" />}
    </div>
    {m.error && <p className="error" role="alert">{m.error}{m.retryable === false ? ' This request cannot be retried; edit the last message.' : ' Retry is available.'}</p>}
    {m.status === 'partial' && <p className="notice">The response was cut off. Any received text is preserved; retry to start again.</p>}
    {m.status === 'aborted' && <p className="notice">Generation stopped. Retry to start a fresh response.</p>}
    {m.usage && <span className="usage" title={`${m.usage.cached_tokens} cached; ${m.usage.retrieval_tokens} retrieved; compression ${m.usage.compression_ratio}`} aria-label={`Usage: ${m.usage.prompt_tokens} prompt and ${m.usage.completion_tokens} completion tokens`}>{m.usage.prompt_tokens} input · {m.usage.completion_tokens} output</span>}
  </article>;
}

export function App({ transport = runtimeTransport }: { transport?: ChatTransport } = {}) {
  const [conversations, setConversations] = useState<Conversation[]>(() => [blank()]);
  const [active, setActive] = useState(() => conversations[0]!.id);
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false); const [editing, setEditing] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null), list = useRef<HTMLDivElement>(null), pinned = useRef(true);
  const run = useRef<AbortController | null>(null);
  const current = conversations.find(c => c.id === active)!;
  const messages = current.messages;
  const lastAssistant = messages.findLast(m => m.role === 'assistant');
  const lastUser = messages.findLast(m => m.role === 'user');
  const virtualized = messages.length > 20;
  const virtual = useVirtualizer({ enabled: virtualized, count: messages.length, getScrollElement: () => list.current, estimateSize: () => 110, overscan: 5, getItemKey: index => messages[index]!.id, initialRect: { width: 700, height: 500 } });
  const update = (conversation: string, id: string, apply: (m: Message) => Message) => setConversations(cs => cs.map(c => c.id === conversation ? { ...c, messages: c.messages.map(m => m.id === id ? apply(m) : m) } : c));
  const scrollEnd = useCallback(() => { const e = list.current; if (pinned.current && e) e.scrollTop = e.scrollHeight; }, []);
  useLayoutEffect(() => { scrollEnd(); }, [messages, scrollEnd]);
  useEffect(() => { const element = list.current; if (!element || typeof ResizeObserver === 'undefined') return; const observer = new ResizeObserver(scrollEnd); observer.observe(element); if (element.firstElementChild) observer.observe(element.firstElementChild); return () => observer.disconnect(); }, [active, messages.length, scrollEnd]);
  useEffect(() => () => run.current?.abort(), []);

  async function start(prompt: string, kind: 'send' | 'retry' | 'edit') {
    if (!prompt.trim() || run.current) return;
    const conversation = active; const assistantId = kind === 'send' ? uid() : lastAssistant?.id ?? uid();
    const userId = kind === 'send' ? uid() : lastUser?.id ?? uid();
    const previous = kind === 'send' ? messages : messages.slice(0, Math.max(0, messages.findIndex(m => m.id === userId)));
    const request: ChatMessage[] = [];
    for (let i = 0; i < previous.length - 1; i++) {
      const user = previous[i], assistant = previous[i + 1];
      if (user?.role === 'user' && assistant?.role === 'assistant' && assistant.status === 'complete' && assistant.text.trim()) {
        request.push({ role: 'user', content: user.text }, { role: 'assistant', content: assistant.text }); i++;
      }
    }
    request.push({ role: 'user', content: prompt });
    const controller = new AbortController(); run.current = controller; setBusy(true); setEditing(false); setDraft(''); pinned.current = true; input.current?.focus();
    setConversations(cs => cs.map(c => {
      if (c.id !== conversation) return c;
      const prefix = kind === 'send' ? c.messages : c.messages.slice(0, Math.max(0, c.messages.findIndex(m => m.id === userId)));
      return { ...c, title: c.messages.length && kind !== 'edit' ? c.title : prompt.slice(0, 38), messages: [...prefix, { id: userId, role: 'user', text: prompt, status: 'complete' }, { id: assistantId, role: 'assistant', text: '', status: 'loading' }] };
    }));
    let wireId: string | undefined; let terminal = false; let received = false;
    const apply = (fn: (m: Message) => Message) => { if (run.current === controller) update(conversation, assistantId, fn); };
    const batch = frameBatch(text => apply(m => ({ ...m, text: m.text + text, status: 'streaming' })));
    try {
      for await (const frame of transport.stream(request, controller.signal)) {
        if (controller.signal.aborted || run.current !== controller) break;
        if (terminal) throw new Error('Unexpected event after terminal frame');
        if (frame.event === 'message.start') {
          if (wireId !== undefined || frame.data.role !== 'assistant') throw new Error('Unexpected message start');
          wireId = frame.data.message_id; apply(m => ({ ...m, model: frame.data.model, status: 'streaming' }));
        } else if (frame.event === 'error') {
          batch.flush(); terminal = true; apply(m => ({ ...m, status: 'error', error: frame.data.message, retryable: frame.data.retryable }));
        } else if (frame.event === 'tool.status') {
          if (wireId === undefined) throw new Error('Tool state before message start');
        } else {
          if (wireId === undefined || frame.data.message_id !== wireId) throw new Error('Mismatched stream message');
          if (frame.event === 'message.delta') { received ||= Boolean(frame.data.delta.trim()); batch.push(frame.data.delta); }
          else if (frame.event === 'message.usage') apply(m => ({ ...m, usage: frame.data.usage }));
          else if (frame.event === 'message.completed') { batch.flush(); terminal = true; apply(m => ({ ...m, status: frame.data.finish_reason === 'stop' && received ? 'complete' : 'partial' })); }
        }
      }
      batch.flush();
      if (!terminal) apply(m => ({ ...m, status: controller.signal.aborted ? 'aborted' : 'partial' }));
    } catch (error) {
      batch.flush(); apply(m => ({ ...m, status: controller.signal.aborted ? 'aborted' : received || wireId !== undefined ? 'partial' : 'error', ...(controller.signal.aborted ? {} : { error: error instanceof TransportError ? error.message : 'The stream ended unexpectedly.', retryable: error instanceof TransportError ? error.retryable : true }) }));
    } finally { batch.discard(); if (run.current === controller) { run.current = null; setBusy(false); } }
  }
  const stop = () => run.current?.abort();
  function newChat() { stop(); const c = blank(); setConversations(cs => [c, ...cs]); setActive(c.id); setEditing(false); setDraft(''); pinned.current = true; input.current?.focus(); }
  function select(id: string) { setActive(id); setDraft(''); setEditing(false); pinned.current = true; }
  function submit(event: FormEvent) { event.preventDefault(); void start(draft, editing ? 'edit' : 'send'); }
  function composerKey(event: KeyboardEvent<HTMLTextAreaElement>) { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void start(draft, editing ? 'edit' : 'send'); } }
  function keyboard(event: KeyboardEvent<HTMLDivElement>) { if (event.key === 'Escape' && busy) { event.preventDefault(); stop(); } if ((event.metaKey || event.ctrlKey) && event.altKey && event.key.toLowerCase() === 'n') { event.preventDefault(); newChat(); } }
  return <div className="shell" onKeyDown={keyboard}>
    <aside className="sidebar" aria-label="Conversations"><div className="brand"><span className="mark">R</span><div>Rey <small>LOCAL WORKSPACE</small></div></div><button className="new-chat" onClick={newChat}>+ New chat</button><h2>Conversations</h2><nav>{conversations.map(c => <button className={c.id === active ? 'selected' : ''} aria-current={c.id === active ? 'page' : undefined} onClick={() => select(c.id)} key={c.id}>{c.title}</button>)}</nav><div className="sidebar-footer">Research preview<br /><span>{transport.label}</span></div></aside>
    <main className="main"><header><div><span className="eyebrow">CHAT WORKSPACE</span><h1>{current.title}</h1></div><div className="badges"><span>Model: {lastAssistant?.model ?? 'Awaiting stream'}</span><span>Adapter: not provided</span></div></header>
      <div className="transcript" ref={list} onScroll={() => { const e = list.current; if (e) pinned.current = e.scrollHeight - e.scrollTop - e.clientHeight < 32; }} aria-label="Chat transcript">
        {!messages.length ? <div className="empty"><div className="empty-icon">R</div><h2>How can I help?</h2><p>Send a message to the configured local chat transport. Responses are experimental and may be incomplete.</p><button onClick={() => { setDraft('Show me a short code example.'); input.current?.focus(); }}>Try a code example</button></div> : !virtualized ? <div className="message-list">{messages.map(m => <div className="message-row" key={m.id}><Bubble message={m} /></div>)}</div> : <div className="virtual-list" style={{ height: virtual.getTotalSize() }}>{virtual.getVirtualItems().map(item => { const m = messages[item.index]; return m ? <div className="virtual-row" key={item.key} data-index={item.index} ref={virtual.measureElement} style={{ transform: `translateY(${item.start}px)` }}><Bubble message={m} /></div> : null; })}</div>}
      </div>
      <section className="compose-area" aria-label="Message composer"><div className="action-row"><span>{transport.label}</span><div>{lastUser && <><button disabled={busy || lastAssistant?.retryable === false} onClick={() => void start(lastUser.text, 'retry')}>Retry</button><button disabled={busy} onClick={() => { setDraft(lastUser.text); setEditing(true); input.current?.focus(); }}>Edit last</button></>}</div></div>
        <form onSubmit={submit}><label className="sr-only" htmlFor="composer">Message</label><textarea id="composer" ref={input} value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={composerKey} rows={2} placeholder={editing ? 'Edit your last message…' : 'Message Rey…'} /><div className="composer-actions"><span>{editing ? 'Editing last message' : 'Enter to send · Shift+Enter for new line'}</span>{busy ? <button className="primary stop" type="button" onClick={stop}>Stop</button> : <button className="primary" type="submit" disabled={!draft.trim()}>Send</button>}</div></form>
        <p className="disclaimer">Local research preview. Esc to stop · Ctrl/⌘+Alt+N for new chat.</p>
      </section>
    </main></div>;
}
