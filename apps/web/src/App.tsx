import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState, type ComponentType, type FormEvent, type KeyboardEvent } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { frameBatch, type Usage } from './stream';
import { runtimeTransport, TransportError, visualObservation, readDocumentAttachment, DOCUMENT_ACCEPT, DOCUMENT_MAX_BYTES, type DocumentAttachment, type VisualObservation, type ChatMessage, type ChatTransport, type ResponseEffort, isResponseEffort } from './transport';
import { ResponseEffortSelector, type EffortChoice } from './ResponseEffortSelector';
import { VisionPanel } from './VisionPanel';
import { PHOTO_ACCEPT } from './photoAttachment';
import { StreamingMessage } from './CodeBlock';
import { useTypewriter } from './typewriter';
import type { ChoiceHandler, ChoiceSelection } from './ChoiceCard';
import { VideoFramesPanel } from './VideoFramesPanel';
import { clearHistory, HISTORY_KEY, HistoryConflict, readHistory, writeHistory } from './history';
import { HomeGreeting } from './Greeting';
import { repositoryTreeRequested } from './codeLanguages';
import { isNativeProfile, nativeProfileState, NATIVE_PROFILES, PROFILE_LABELS, type NativeProfile, type ProfileState } from './modelProfiles';

type Tool = 'retrieval' | 'web_search' | 'web_fetch';
const toolLabels: Record<Tool, string> = { retrieval: 'Reading sources', web_search: 'Searching the web', web_fetch: 'Reading source' };
function activeTool(tools: readonly Tool[] = []) {
  const tool = (['web_fetch', 'web_search', 'retrieval'] as const).find(name => tools.includes(name));
  return tool && toolLabels[tool];
}
export type Status = 'loading' | 'streaming' | 'complete' | 'error' | 'aborted' | 'partial';
export type Message = { id: string; role: 'user' | 'assistant'; text: string; status: Status; model?: string; usage?: Usage; error?: string; retryable?: boolean; tools?: Tool[]; allowSources?: boolean; choiceSelection?: ChoiceSelection; contextOmittedTurns?: number; contextBudgetTrimmed?: boolean };
export type Conversation = { id: string; title: string; messages: Message[]; draft: string; editing: boolean; fullHistory: boolean };
const uid = () => crypto.randomUUID();
const blank = (): Conversation => ({ id: uid(), title: 'New conversation', messages: [], draft: '', editing: false, fullHistory: false });
const statusLabels: Record<Status, string> = { loading: 'Preparing response', streaming: 'Streaming', complete: 'Complete', error: 'Response failed', aborted: 'Stopped', partial: 'Response cut off' };

type PendingDocument = { attachment: DocumentAttachment; name: string };
type MarkdownRenderer = ComponentType<{ text: string; allowSources?: boolean; showSourcePanel?: boolean; showChoices?: boolean; showFlows?: boolean; repositoryTree?: boolean; choiceSelection?: ChoiceSelection; onChoice?: ChoiceHandler }>;
type AppChoiceHandler = (messageId: string, ...args: Parameters<ChoiceHandler>) => ReturnType<ChoiceHandler>;
const loadMarkdown = () => import('./MarkdownMessage');
const announcements: Record<Status, string> = { loading: 'Preparing a response.', streaming: 'Response streaming.', complete: 'Response complete.', error: 'Response failed.', aborted: 'Response stopped.', partial: 'Response cut off.' };

function PlainMessage({ text }: { text: string }) { return <p className="stream-text">{text}</p>; }

const Bubble = memo(function Bubble({ message: m, formatter: Formatter, onChoice, userPrompt }: { message: Message; formatter: MarkdownRenderer | null; onChoice?: AppChoiceHandler; userPrompt?: string }) {
  const choose = useCallback<ChoiceHandler>((answer, offset, custom) => onChoice?.(m.id, answer, offset, custom) ?? false, [m.id, onChoice]);
  const [copy, setCopy] = useState('');
  async function copyAnswer() {
    try { await navigator.clipboard.writeText(m.text); setCopy('Copied'); }
    catch { setCopy('Copy unavailable'); }
  }
  useEffect(() => { setCopy(''); }, [m.text]);
  const assistant = m.role === 'assistant';
  const repositoryTree = assistant && repositoryTreeRequested(userPrompt);
  const streaming = m.status === 'streaming' || m.status === 'loading';
  const reveal = useTypewriter(m.text, m.status, assistant);
  const activity = streaming && activeTool(m.tools);
  const waiting = assistant && streaming && !m.text;
  return <article data-model={m.model} className={`message ${m.role}`} aria-label={`${assistant ? 'Rey' : 'You'} message`} aria-busy={assistant && streaming}>
    {assistant && <div className={m.status === 'complete' || (streaming && !waiting) ? 'message-meta sr-only' : 'message-meta'}>{waiting && <span className="loading-dots" aria-hidden="true"><i /><i /><i /></span>}<span className={`status ${m.status}`}>{statusLabels[m.status]}</span></div>}
    {m.contextBudgetTrimmed ? <p className="notice" role="status">The local model's token budget excluded additional earlier history; your chat history is unchanged.</p> : null}
    {m.contextOmittedTurns ? <p className="notice" role="status">{m.contextOmittedTurns} earlier {m.contextOmittedTurns === 1 ? 'turn was' : 'turns were'} omitted from this request; your chat history is unchanged.</p> : null}
    <div className="message-content">
      {activity && <p className="tool-status">{activity}…</p>}
      {m.text && (assistant ? reveal.pending || reveal.caret ? <><span className="sr-only">{m.text}</span><p className="stream-text typewriter-text" data-slot="text-animate" aria-hidden="true">{reveal.text}<span className="text-caret" /></p></> : streaming ? <StreamingMessage text={m.text} repositoryTree={repositoryTree} /> : Formatter ? <Formatter text={m.text} repositoryTree={repositoryTree} allowSources={m.allowSources !== false} showSourcePanel={false} showChoices={m.status === 'complete'} showFlows={m.status === 'complete'} choiceSelection={m.choiceSelection} onChoice={m.status === 'complete' && onChoice ? choose : undefined} /> : <PlainMessage text={m.text} /> : <p className="user-text">{m.text}</p>)}
    </div>
    {m.error && <p className="error" role="alert">{m.error}{m.retryable === false ? ' This request cannot be retried; edit the last message.' : ' Retry is available.'}</p>}
    {m.status === 'partial' && <p className="notice">The response was cut off. Any received text is preserved. {m.retryable === false ? 'Edit the last message to continue.' : 'Retry to start again.'}</p>}
    {m.status === 'aborted' && <p className="notice">Generation stopped. Retry to start a fresh response.</p>}
    {assistant && m.text && !streaming && <button type="button" className="copy-answer" onClick={copyAnswer} aria-live="polite" title={copy || 'Copy answer'}><svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg><span className="sr-only">{copy || 'Copy answer'}</span></button>}
    {m.usage && <span className="usage sr-only" role="group" title={`${m.usage.cached_tokens} cached; ${m.usage.retrieval_tokens} retrieved; compression ${m.usage.compression_ratio}`} aria-label={`Usage: ${m.usage.prompt_tokens} prompt and ${m.usage.completion_tokens} completion tokens`}>{m.usage.prompt_tokens} input · {m.usage.completion_tokens} output</span>}
  </article>;
});

function RenameField({ title, onSave, onCancel }: { title: string; onSave: (title: string) => void; onCancel: () => void }) {
  const [draft, setDraft] = useState(title);
  const field = useRef<HTMLInputElement>(null);
  useLayoutEffect(() => { field.current?.focus(); field.current?.select(); }, []);
  const normalized = draft.replace(/[\p{Cc}\p{Bidi_Control}]/gu, '').trim().slice(0, 80);
  return <form className="rename-field" onSubmit={event => { event.preventDefault(); event.stopPropagation(); if (normalized) onSave(normalized); }} onKeyDown={event => {
    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); onCancel(); }
  }}>
    <input ref={field} aria-label="Session name" maxLength={80} value={draft} onChange={event => setDraft(event.currentTarget.value)} />
    <button type="submit" aria-label="Save session name" title="Save name" disabled={!normalized}><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="m5 12 4 4 10-10"/></svg></button>
    <button type="button" onClick={onCancel} aria-label="Cancel session rename" title="Cancel rename"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round"><path d="m6 6 12 12M18 6 6 18"/></svg></button>
  </form>;
}

export function App({ transport = runtimeTransport }: { transport?: ChatTransport } = {}) {
  const [initial] = useState(readHistory);
  const [conversations, setConversations] = useState<Conversation[]>(() => initial.history?.conversations ?? [blank()]);
  const [active, setActive] = useState(() => initial.history?.active ?? conversations[0]!.id);
  const [drawer, setDrawer] = useState(false);
  const [web, setWeb] = useState<'auto' | 'off'>('auto');
  const [searchConfigured, setSearchConfigured] = useState(true);
  const [profileState, setProfileState] = useState<ProfileState | null>(null);
  const [profileChanging, setProfileChanging] = useState(false);
  const [profileNotice, setProfileNotice] = useState('');
  const [profileRefresh, setProfileRefresh] = useState(0);
  const profileRequest = useRef<AbortController | null>(null);
  const profilesSeen = useRef(false);
  const profileBlocked = profileChanging || (profileState !== null && profileState.active === null);
  const [effort, setEffort] = useState<EffortChoice>('auto');
  const [effortLevels, setEffortLevels] = useState<ResponseEffort[]>([]);
  const updateEffortLevels = useCallback((value: unknown) => {
    const levels = Array.isArray(value) ? [...new Set(value.filter(isResponseEffort))] : [];
    setEffortLevels(levels);
    setEffort(current => current === 'auto' || levels.includes(current) ? current : 'auto');
  }, []);
  const [toolsOpen, setToolsOpen] = useState(false);
  const toolsButton = useRef<HTMLButtonElement>(null);
  const toolsRegion = useRef<HTMLDivElement>(null);
  const [imageToolOpen, setImageToolOpen] = useState(false);
  const [nativePhoto, setNativePhoto] = useState(false);
  const [nativeContext, setNativeContext] = useState<number>();
  const [galleryFile, setGalleryFile] = useState<File>();
  const photoPicker = useRef<HTMLInputElement>(null);
  const [imageMode, setImageMode] = useState<'describe' | 'ocr'>('describe');
  const [videoToolOpen, setVideoToolOpen] = useState(false);
  const imageTool = useRef<HTMLDivElement>(null);
  const videoTool = useRef<HTMLDivElement>(null);
  const closeTools = useCallback((focus = true) => {
    setToolsOpen(false);
    if (focus) toolsButton.current?.focus();
  }, []);
  useEffect(() => {
    if (!toolsOpen) return;
    toolsRegion.current?.querySelector<HTMLElement>('button:not(:disabled)')?.focus();
    const outside = (event: PointerEvent) => {
      if (event.target instanceof Node && !toolsRegion.current?.contains(event.target) && !toolsButton.current?.contains(event.target)) closeTools(false);
    };
    document.addEventListener('pointerdown', outside);
    return () => document.removeEventListener('pointerdown', outside);
  }, [toolsOpen, closeTools]);
  useEffect(() => { if (imageToolOpen) imageTool.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus(); }, [imageToolOpen, imageMode]);
  useEffect(() => { if (videoToolOpen) videoTool.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus(); }, [videoToolOpen]);
  const [connection, setConnection] = useState(transport === runtimeTransport ? 'Checking runtime' : transport.label);
  const [visionEnabled, setVisionEnabled] = useState(false);
  const [ocrEnabled, setOCREnabled] = useState(false);
  const [visionBusy, setVisionBusy] = useState(false);
  const [framesEnabled, setFramesEnabled] = useState(false);
  const [framesBusy, setFramesBusy] = useState(false);
  const visualBusy = visionBusy || framesBusy;
  const [visualChatEnabled, setVisualChatEnabled] = useState(false);
  const visualChatAvailable = useRef(false);
  const [pendingVisual, setPendingVisual] = useState<VisualObservation | null>(null);
  const [attachmentTurnLocal, setAttachmentTurnLocal] = useState(false);
  const [documentChatEnabled, setDocumentChatEnabled] = useState(false);
  const documentChatAvailable = useRef(false);
  const [pendingDocument, setPendingDocument] = useState<PendingDocument | null>(null);
  const pendingDocumentRef = useRef<PendingDocument | null>(null);
  const [documentNotice, setDocumentNotice] = useState('');
  const [documentBusy, setDocumentBusy] = useState(false);
  const documentBusyRef = useRef(false);
  const documentVersion = useRef(0);
  const documentPicker = useRef<HTMLInputElement>(null);
  const attachmentBusy = visualBusy || documentBusy;
  const [visualNotice, setVisualNotice] = useState("");
  const pendingVisualRef = useRef<VisualObservation | null>(null);
  const clearVisual = useCallback(() => { pendingVisualRef.current = null; setPendingVisual(null); setVisualNotice(""); }, []);
  const invalidateVisual = useCallback(() => {
    if (pendingVisualRef.current === null) return;
    clearVisual();
    setVisualNotice("Local visual attachment cleared because the runtime is unavailable. Review your message before sending without it.");
  }, [clearVisual]);
  const updateVisualCapability = useCallback((enabled: boolean) => {
    visualChatAvailable.current = enabled;
    setVisualChatEnabled(enabled);
    if (!enabled) invalidateVisual();
  }, [invalidateVisual]);
  const clearDocument = useCallback(() => {
    documentVersion.current++;
    pendingDocumentRef.current = null; setPendingDocument(null);
    documentBusyRef.current = false; setDocumentBusy(false); setDocumentNotice('');
    if (documentPicker.current) documentPicker.current.value = '';
  }, []);
  const updateDocumentCapability = useCallback((enabled: boolean) => {
    documentChatAvailable.current = enabled;
    setDocumentChatEnabled(enabled);
    if (!enabled && (pendingDocumentRef.current || documentBusyRef.current)) {
      clearDocument();
      setDocumentNotice('Local document attachment cleared because the runtime is unavailable. Review your message before sending without it.');
    }
  }, [clearDocument]);
  const clearAttachments = useCallback(() => { clearVisual(); clearDocument(); setGalleryFile(undefined); if (nativePhoto) setImageToolOpen(false); }, [clearVisual, clearDocument, nativePhoto]);
  useEffect(() => () => {
    pendingVisualRef.current = null; visualChatAvailable.current = false;
    pendingDocumentRef.current = null; documentChatAvailable.current = false;
    documentVersion.current++; documentBusyRef.current = false;
  }, []);
  const settings = useRef<HTMLDetailsElement>(null);
  const [renameTarget, setRenameTarget] = useState<{ id: string; placement: 'sidebar' | 'header' } | null>(null);
  const renameRestore = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    if (!renameTarget && renameRestore.current) { const node = renameRestore.current; renameRestore.current = null; if (node.isConnected) node.focus(); }
  }, [renameTarget]);
  function beginRename(id: string, placement: 'sidebar' | 'header', origin: HTMLElement | null) {
    renameRestore.current = origin; setRenameTarget({ id, placement });
    if (settings.current) settings.current.open = false;
  }
  function finishRename(id: string, title?: string) {
    if (title) setConversations(cs => cs.map(c => c.id === id ? { ...c, title } : c));
    setRenameTarget(null);
  }
  const menuButton = useRef<HTMLButtonElement>(null);
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    if (transport !== runtimeTransport) { profilesSeen.current = false; setProfileState(null); setOCREnabled(false); updateVisualCapability(false); updateDocumentCapability(false); updateEffortLevels(undefined); return; }
    const controller = new AbortController();
    let version = 0;
    let poll: ReturnType<typeof setInterval> | undefined;
    const check = async () => {
      if (profileRequest.current) return;
      const requestVersion = ++version;
      try {
        const response = await fetch('/healthz', { cache: 'no-store', credentials: 'omit', redirect: 'error', signal: controller.signal });
        if (!response.ok) throw Error();
        const status = await response.json() as { status?: string; mode?: string; model_digest?: string; vision_enabled?: boolean; vision_mode?: string; model_context_window?: number; ocr_enabled?: boolean; vision_frames_enabled?: boolean; visual_chat_enabled?: boolean; document_chat_enabled?: boolean; effort_levels?: unknown; web_search_configured?: boolean };
        if (controller.signal.aborted || requestVersion !== version || profileRequest.current) return;
        const profiles = nativeProfileState(status);
        if (profiles) {
          profilesSeen.current = true;
          setProfileState(profiles);
          if (poll === undefined) poll = setInterval(check, 5000);
        } else if (profilesSeen.current || Object.hasOwn(status, 'model_profiles') || Object.hasOwn(status, 'switch_state')) {
          profilesSeen.current = true;
          setProfileState({ active: null, digest: null, phase: 'blocked' });
          if (poll === undefined) poll = setInterval(check, 5000);
          throw Error();
        } else if (status.status === 'ok') setProfileState(null);
        if (status.status !== 'ok') throw Error();
        setNativeContext(status.mode === "gemma-native" ? ([2048, 4096, 32768, 65536].includes(status.model_context_window ?? 0) ? status.model_context_window : 2048) : undefined);
        setSearchConfigured(status.mode !== 'gemma-native' || status.web_search_configured === true);
        updateEffortLevels(status.mode === 'ollama' ? status.effort_levels : undefined);
        const localAttachments = import.meta.env.MODE !== 'keye-mobile';
        setVisionEnabled(localAttachments && status.vision_enabled === true);
        setNativePhoto(localAttachments && status.mode === "gemma-native" && status.vision_mode === "local-categories-and-ocr" && status.vision_enabled === true);
        setOCREnabled(localAttachments && status.ocr_enabled === true);
        setFramesEnabled(localAttachments && status.vision_enabled === true && status.vision_frames_enabled === true);
        updateVisualCapability(localAttachments && (status.vision_enabled === true || status.ocr_enabled === true) && status.visual_chat_enabled === true);
        updateDocumentCapability(localAttachments && status.document_chat_enabled === true);
        setConnection(status.mode === 'fake' ? 'Fixture runtime' : status.mode === 'gemma-native' ? 'Local · Gemma candidate' : status.mode === 'ollama' ? 'Offline transport fixture' : 'Runtime connected');
      } catch { if (!controller.signal.aborted && requestVersion === version && !profileRequest.current) { setProfileState(previous => previous && { ...previous, active: null, digest: null, phase: previous.phase === 'switching' || previous.phase === 'blocked' ? previous.phase : 'unavailable' }); setConnection('Runtime unavailable'); setNativeContext(undefined); setSearchConfigured(false); setVisionEnabled(false); setNativePhoto(false); setGalleryFile(undefined); setOCREnabled(false); setFramesEnabled(false); updateVisualCapability(false); updateDocumentCapability(false); updateEffortLevels(undefined); } }
    };
    void check();
    window.addEventListener('focus', check);
    return () => { controller.abort(); clearInterval(poll); visualChatAvailable.current = false; documentChatAvailable.current = false; window.removeEventListener('focus', check); };
  }, [transport, updateVisualCapability, updateDocumentCapability, updateEffortLevels, profileRefresh]);
  useEffect(() => () => profileRequest.current?.abort(), []);
  useEffect(() => {
    if (!drawer) return;
    nav.current?.querySelector('button')?.focus();
    const desktop = window.matchMedia('(min-width:701px)');
    const close = () => setDrawer(false);
    desktop.addEventListener('change', close);
    return () => desktop.removeEventListener('change', close);
  }, [drawer]);
  const [saveLocal, setSaveLocal] = useState(Boolean(initial.history));
  const saving = useRef(saveLocal);
  const savedRevision = useRef(initial.revision ?? null);
  const [storageIssue, setStorageIssue] = useState(initial.issue ?? '');
  const latestHistory = useRef({ conversations, active });
  const [formatter, setFormatter] = useState<MarkdownRenderer | null>(null);
  const formatterLoading = useRef(false);
  const warmFormatter = useCallback(() => {
    if (!formatter && !formatterLoading.current) {
      formatterLoading.current = true;
      void loadMarkdown().then(({ default: Renderer }) => setFormatter(() => Renderer), () => undefined).finally(() => { formatterLoading.current = false; });
    }
  }, [formatter]);
  useEffect(() => { if (initial.history?.conversations.some(c => c.messages.some(m => m.role === 'assistant' && m.text))) warmFormatter(); }, [initial, warmFormatter]);
  useLayoutEffect(() => { latestHistory.current = { conversations, active }; }, [conversations, active]);
  useEffect(() => {
    if (!saveLocal) return;
    const conflict = () => {
      saving.current = false; setSaveLocal(false); clearAttachments();
      setStorageIssue('Saved history changed in another tab. Reload to use saved chats; current chats remain in memory.');
    };
    const persist = () => {
      if (!saving.current) return;
      try { savedRevision.current = writeHistory(latestHistory.current, savedRevision.current); setStorageIssue(''); }
      catch (error) { if (error instanceof HistoryConflict) conflict(); else setStorageIssue('Local history could not be saved. Current chats remain in memory.'); }
    };
    const storageChanged = (event: StorageEvent) => {
      if ((event.key === HISTORY_KEY || event.key === null) && event.newValue !== savedRevision.current) conflict();
    };
    window.addEventListener('storage', storageChanged);
    const timer = setTimeout(persist, 250);
    window.addEventListener('pagehide', persist);
    return () => { clearTimeout(timer); window.removeEventListener('pagehide', persist); window.removeEventListener('storage', storageChanged); };
  }, [saveLocal, conversations, active, clearAttachments]);
  function toggleLocalHistory() {
    if (saving.current) {
      clearAttachments();
      saving.current = false; setSaveLocal(false);
      try { clearHistory(savedRevision.current); savedRevision.current = null; setStorageIssue(''); }
      catch { setStorageIssue('Could not clear saved chats. Clear this site’s browser data to remove them.'); }
    } else {
      try { savedRevision.current = writeHistory(latestHistory.current, savedRevision.current); saving.current = true; setSaveLocal(true); setStorageIssue(''); }
      catch (error) { setStorageIssue(error instanceof HistoryConflict ? 'Saved history changed in another tab. Reload to use saved chats; current chats remain in memory.' : 'Local history could not be saved. Current chats remain in memory.'); }
    }
  }
  const [runningConversation, setRunningConversation] = useState<string | null>(null);
  const busy = runningConversation !== null;
  const busyHere = runningConversation === active;
  const stopControl = useRef<HTMLButtonElement>(null);
  const input = useRef<HTMLTextAreaElement>(null), list = useRef<HTMLDivElement>(null), pinned = useRef(true);
  const run = useRef<AbortController | null>(null);
  const readingPositions = useRef(new Map<string, { top: number; pinned: boolean }>());
  const resetToStart = useRef(false);
  const [atBottom, setAtBottom] = useState(true);
  const [keyboardFocus, setKeyboardFocus] = useState(true);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const searchInput = useRef<HTMLInputElement>(null);
  useEffect(() => { if (searchOpen) searchInput.current?.focus(); }, [searchOpen]);
  const query = searchOpen ? searchQuery.trim().toLowerCase() : '';
  const recentConversations = conversations.filter(c => c.messages.length > 0 || c.draft.trim() || c.title !== 'New conversation');
  const visibleConversations = query ? recentConversations.filter(c => c.title.toLowerCase().includes(query) || c.messages.some(m => m.text.toLowerCase().includes(query))) : recentConversations;
  const current = conversations.find(c => c.id === active)!;
  const messages = current.messages;
  const { draft, editing } = current;
  useLayoutEffect(() => {
    const resizeComposer = () => {
      const field = input.current;
      if (!field) return;
      field.style.height = 'auto';
      field.style.height = `${field.scrollHeight}px`;
    };
    resizeComposer();
    window.addEventListener('resize', resizeComposer);
    return () => window.removeEventListener('resize', resizeComposer);
  }, [draft, messages.length]);
  const background = busy && !busyHere ? conversations.find(c => c.id === runningConversation) : undefined;
  const setDraft = (text: string, edit = editing) => setConversations(cs => cs.map(c => c.id === active ? { ...c, draft: text, editing: edit } : c));
  const lastAssistant = messages.findLast(m => m.role === 'assistant');
  const lastUser = messages.findLast(m => m.role === 'user');
  const longHistory = messages.length > 20;
  const virtualized = longHistory && !current.fullHistory;
  const virtual = useVirtualizer({ enabled: virtualized, count: messages.length, getScrollElement: () => list.current, estimateSize: () => 110, overscan: 5, getItemKey: index => messages[index]!.id, initialRect: { width: 700, height: 500 } });
  const update = (conversation: string, id: string, apply: (m: Message) => Message) => setConversations(cs => cs.map(c => c.id === conversation ? { ...c, messages: c.messages.map(m => m.id === id ? apply(m) : m) } : c));
  const scrollEnd = useCallback(() => { const e = list.current; if (pinned.current && e) e.scrollTop = e.scrollHeight; }, []);
  useLayoutEffect(() => {
    if (resetToStart.current && list.current) { list.current.scrollTop = 0; resetToStart.current = false; }
    else scrollEnd();
  }, [messages, virtualized, scrollEnd]);
  useLayoutEffect(() => {
    const e = list.current; const previous = readingPositions.current.get(active);
    if (e && previous && !previous.pinned) e.scrollTop = previous.top;
    else scrollEnd();
  }, [active, scrollEnd]);
  useEffect(() => { const element = list.current; if (!element || typeof ResizeObserver === 'undefined') return; const observer = new ResizeObserver(scrollEnd); observer.observe(element); if (element.firstElementChild) observer.observe(element.firstElementChild); return () => observer.disconnect(); }, [active, messages.length, scrollEnd]);
  useEffect(() => () => run.current?.abort(), []);

  function attachObservation(text: string) {
    const observation = visualObservation(text);
    if (transport !== runtimeTransport || !visualChatEnabled || !visualChatAvailable.current || run.current || visualBusy || documentBusyRef.current || pendingDocumentRef.current || !observation) return;
    pendingVisualRef.current = observation; setPendingVisual(observation); setVisualNotice("");
  }

  async function chooseDocument(file: File) {
    if (transport !== runtimeTransport || !documentChatEnabled || !documentChatAvailable.current || run.current
        || visualBusy || pendingVisualRef.current || documentBusyRef.current) return;
    const version = ++documentVersion.current;
    documentBusyRef.current = true; setDocumentBusy(true); setDocumentNotice('');
    pendingDocumentRef.current = null; setPendingDocument(null);
    try {
      const attachment = await readDocumentAttachment(file);
      if (version !== documentVersion.current || !documentChatAvailable.current || pendingVisualRef.current || run.current) return;
      const selected = { attachment, name: file.name.slice(0, 160) };
      pendingDocumentRef.current = selected; setPendingDocument(selected);
    } catch (reason) {
      if (version === documentVersion.current) setDocumentNotice(reason instanceof Error ? reason.message : 'Could not read plain-text file.');
    } finally {
      if (version === documentVersion.current) { documentBusyRef.current = false; setDocumentBusy(false); }
    }
  }

  async function switchModel(target: NativeProfile) {
    if (!profileState || profileState.phase === 'blocked' || profileState.phase === 'switching'
        || target === profileState.active || profileRequest.current || run.current || attachmentBusy) return;
    const controller = new AbortController(); profileRequest.current = controller;
    setProfileChanging(true); setProfileNotice('');
    setProfileState(previous => previous && { ...previous, active: null, digest: null, phase: 'switching' });
    const timeout = setTimeout(() => controller.abort(), 180_000);
    try {
      const response = await fetch('/v1/model-profile', { method: 'POST', cache: 'no-store', credentials: 'omit', redirect: 'error', signal: controller.signal,
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ profile: target }) });
      const result = nativeProfileState(await response.json());
      if (result) setProfileState(result);
      if (!response.ok || !result || result.active !== target) {
        setProfileNotice(response.status === 429 ? 'KeyE is busy. Try switching again after the current request finishes.'
          : result?.phase === 'blocked' ? 'Model cleanup could not be confirmed. Restart KeyE before switching.'
          : 'The selected model could not start. Check the local runtime and retry.');
      }
    } catch {
      setProfileNotice('Model switch could not be confirmed. Checking the runtime before allowing another message.');
      setProfileState(previous => previous && { ...previous, active: null, digest: null, phase: 'unavailable' });
    } finally {
      clearTimeout(timeout);
      if (profileRequest.current === controller) {
        profileRequest.current = null; setProfileChanging(false); setProfileRefresh(value => value + 1);
      }
    }
  }

  async function start(prompt: string, kind: 'send' | 'retry' | 'edit', choice?: ChoiceSelection & { messageId: string }) {
    if (!prompt.trim() || run.current || visualBusy || documentBusyRef.current || profileRequest.current || profileBlocked) return;
    if (choice && (kind !== 'send' || editing || pendingVisual || pendingVisualRef.current || pendingDocument || pendingDocumentRef.current
        || lastAssistant?.id !== choice.messageId || lastAssistant.status !== 'complete' || lastAssistant.choiceSelection)) return;
    const attached = kind === 'send' ? pendingVisualRef.current : null;
    const attachedDocument = kind === 'send' ? pendingDocumentRef.current : null;
    if (kind === 'send' && (pendingVisual !== pendingVisualRef.current
        || (attached && (transport !== runtimeTransport || !visualChatAvailable.current || !visualChatEnabled)))) {
      clearAttachments();
      setVisualNotice("Local visual attachment changed or became unavailable. No message was sent. Review your message and send again if intended.");
      return;
    }
    if (kind === 'send' && (pendingDocument !== pendingDocumentRef.current || (attachedDocument && (attached
        || transport !== runtimeTransport || !documentChatAvailable.current || !documentChatEnabled)))) {
      clearAttachments();
      setDocumentNotice('Local document attachment changed or became unavailable. No message was sent. Review your message and send again if intended.');
      return;
    }
    const requestProfile = transport === runtimeTransport ? profileState?.active ?? undefined : undefined;
    const requestEffort = transport === runtimeTransport && effort !== 'auto' && effortLevels.includes(effort)
      && !pendingVisualRef.current && !pendingDocumentRef.current ? effort : undefined;
    clearAttachments();
    setToolsOpen(false);
    // Warm the formatter while generating; saved completed messages also request it on restore.
    warmFormatter();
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
    const controller = new AbortController(); run.current = controller; setAttachmentTurnLocal(Boolean(attached || attachedDocument)); setRunningConversation(conversation); pinned.current = true; setAtBottom(true); input.current?.focus();
    setConversations(cs => cs.map(c => {
      if (c.id !== conversation) return c;
      const prefix = (kind === 'send' ? c.messages : c.messages.slice(0, Math.max(0, c.messages.findIndex(m => m.id === userId)))).map((m, index, earlier) => {
        if (choice && m.id === choice.messageId) return { ...m, choiceSelection: { offset: choice.offset, answer: choice.answer } };
        if (kind === 'edit' && index === earlier.length - 1 && m.choiceSelection && m.choiceSelection.answer !== prompt) return { ...m, choiceSelection: undefined };
        return m;
      });
      return { ...c, ...(kind === 'retry' || choice ? {} : { draft: '', editing: false }), title: c.title !== 'New conversation' && (kind !== 'edit' || c.title !== lastUser?.text.slice(0, 38)) ? c.title : prompt.slice(0, 38), messages: [...prefix, { id: userId, role: 'user', text: prompt, status: 'complete' }, { id: assistantId, role: 'assistant', text: '', status: 'loading', allowSources: transport !== runtimeTransport }] };
    }));
    let wireId: string | undefined; let terminal = false; let received = false;
    const apply = (fn: (m: Message) => Message) => { if (run.current === controller) update(conversation, assistantId, fn); };
    const batch = frameBatch(text => apply(m => ({ ...m, text: m.text + text, status: 'streaming' })), requestAnimationFrame, cancelAnimationFrame, true);
    try {
      for await (const frame of transport.stream(request, controller.signal, attached ? { visual_observation: attached } : attachedDocument ? { document_attachment: attachedDocument.attachment } : web === 'auto' && searchConfigured ? undefined : false, omittedTurns => apply(m => ({ ...m, contextOmittedTurns: omittedTurns })), requestEffort, requestProfile, nativeContext)) {
        if (controller.signal.aborted || run.current !== controller) break;
        if (terminal) break;
        if (frame.event === 'message.start') {
          if (wireId !== undefined || frame.data.role !== 'assistant') throw new Error('Unexpected message start');
          wireId = frame.data.message_id; apply(m => ({ ...m, model: requestProfile ? PROFILE_LABELS[requestProfile] : frame.data.model, status: 'streaming' }));
        } else if (frame.event === 'error') {
          batch.flush(); terminal = true; apply(m => ({ ...m, status: 'error', error: frame.data.message, retryable: frame.data.retryable, tools: [] })); if (requestProfile) setProfileRefresh(value => value + 1); break;
        } else if (frame.event === 'tool.status') {
          if (wireId === undefined) throw new Error('Tool state before message start');
          const { name, state } = frame.data;
          if (name === 'context_history_trimmed' && state === 'completed') apply(m => ({ ...m, contextBudgetTrimmed: true }));
          if (name === 'citations' && state === 'completed') apply(m => ({ ...m, allowSources: true }));
          if (Object.hasOwn(toolLabels, name) && (state === 'started' || state === 'completed')) {
            const tool = name as Tool;
            apply(m => ({ ...m, tools: state === 'started'
              ? [...new Set([...(m.tools ?? []), tool])]
              : (m.tools ?? []).filter(active => active !== tool) }));
          }
        } else {
          if (wireId === undefined || frame.data.message_id !== wireId) throw new Error('Mismatched stream message');
          if (frame.event === 'message.delta') { received ||= Boolean(frame.data.delta.trim()); batch.push(frame.data.delta); }
          else if (frame.event === 'message.usage') apply(m => ({ ...m, usage: frame.data.usage }));
          else if (frame.event === 'message.completed') { batch.flush(); terminal = true; apply(m => ({ ...m, status: frame.data.finish_reason === 'stop' && received ? 'complete' : 'partial', tools: [] })); break; }
        }
      }
      batch.flush();
      if (!terminal) apply(m => ({ ...m, status: controller.signal.aborted ? 'aborted' : 'partial', tools: [] }));
    } catch (error) {
      batch.flush(); apply(m => ({ ...m, status: controller.signal.aborted ? 'aborted' : received || wireId !== undefined ? 'partial' : 'error', tools: [], ...(controller.signal.aborted ? {} : { error: error instanceof TransportError ? error.message : 'The stream ended unexpectedly.', retryable: error instanceof TransportError ? error.retryable : true }) }));
    } finally { batch.discard(); if (run.current === controller) {
      if (document.activeElement === stopControl.current) input.current?.focus();
      run.current = null; setAttachmentTurnLocal(false); setRunningConversation(null);
    } }
  }
  const stop = () => run.current?.abort();
  function select(id: string) {
    clearAttachments();
    setRenameTarget(null); renameRestore.current = null;
    setDrawer(false);
    if (id === active) return;
    if (settings.current) settings.current.open = false;
    const e = list.current;
    if (e) readingPositions.current.set(active, { top: e.scrollTop, pinned: pinned.current });
    pinned.current = readingPositions.current.get(id)?.pinned ?? true;
    setAtBottom(pinned.current); setActive(id);
  }
  function newChat() { const c = blank(); setSearchOpen(false); setSearchQuery(''); setConversations(cs => [c, ...cs]); select(c.id); input.current?.focus(); }
  function home() {
    setSearchOpen(false); setSearchQuery('');
    const empty = conversations.find(c => !c.messages.length && !c.draft.trim());
    if (empty) { select(empty.id); input.current?.focus(); } else newChat();
  }
  function openSession(id: string) { select(id); setSearchOpen(false); setSearchQuery(''); }

  function rename() { beginRename(active, 'header', settings.current?.querySelector('summary') ?? null); }
  function remove() {
    if (busyHere || !window.confirm('Delete this session and its draft?')) return;
    const remaining = conversations.filter(c => c.id !== active);
    if (!remaining.length) remaining.push(blank());
    setConversations(remaining);
    select(remaining[0]!.id);
    readingPositions.current.delete(active);
    input.current?.focus();
  }
  function closeDrawer() { setDrawer(false); menuButton.current?.focus(); }
  function onScroll() {
    const e = list.current;
    if (e) { pinned.current = e.scrollHeight - e.scrollTop - e.clientHeight < 32; setAtBottom(pinned.current); }
  }
  function jumpLatest() { pinned.current = true; setAtBottom(true); scrollEnd(); list.current?.focus({ preventScroll: true }); }
  function toggleHistory() {
    const showAll = !current.fullHistory;
    resetToStart.current = showAll; pinned.current = !showAll; setAtBottom(!showAll);
    setConversations(cs => cs.map(c => c.id === active ? { ...c, fullHistory: showAll } : c));
  }
  const choiceAction = useRef<AppChoiceHandler>(() => false);
  useLayoutEffect(() => {
    choiceAction.current = (messageId, answer, offset, custom) => {
      if (run.current || attachmentBusy || documentBusyRef.current || editing || !lastAssistant || lastAssistant.id !== messageId
          || lastAssistant.status !== 'complete' || lastAssistant.choiceSelection
          || pendingVisual || pendingVisualRef.current || pendingDocument || pendingDocumentRef.current) return false;
      if (custom) {
        setConversations(cs => cs.map(c => c.id === active ? { ...c, draft: c.draft ? c.draft + '\n' + answer : answer } : c));
        input.current?.focus();
      } else void start(answer, 'send', { messageId, offset, answer });
      return true;
    };
  });
  const chooseAnswer = useCallback<AppChoiceHandler>((...args) => choiceAction.current(...args), []);
  function submit(event: FormEvent) { event.preventDefault(); void start(draft, editing ? 'edit' : 'send'); }
  function composerKey(event: KeyboardEvent<HTMLTextAreaElement>) { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void start(draft, editing ? 'edit' : 'send'); } }
  function keyboard(event: KeyboardEvent<HTMLDivElement>) { if (event.key === 'Escape' && drawer) { event.preventDefault(); closeDrawer(); return; } if (event.key === 'Escape' && toolsOpen) { event.preventDefault(); closeTools(); return; } if (event.key === 'Escape' && busyHere) { event.preventDefault(); stop(); return; } if ((event.metaKey || event.ctrlKey) && event.altKey && event.key.toLowerCase() === 'n') { event.preventDefault(); newChat(); } }
  return <div className="shell" data-keyboard={keyboardFocus} onPointerDownCapture={() => setKeyboardFocus(false)} onKeyDownCapture={e => { if (e.key === 'Tab') setKeyboardFocus(true); }} onKeyDown={keyboard}>
    <a className="skip-link" href="#composer" onClick={e => { e.preventDefault(); input.current?.focus(); }}>Skip to message composer</a>
    {drawer && <button className="scrim" aria-label="Close sessions" onClick={closeDrawer} />}
    <aside ref={nav} className="sidebar" data-drawer={drawer} aria-label="Conversations" data-search-open={searchOpen}>
      <section className="sidebar-profile" aria-label="Workspace">
        <div className="brand"><span>Keye 0.1</span></div>
        <button className="new-chat" onClick={newChat} aria-label="New session" title="New session"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M12 20h8M16.5 3.5l4 4L10 18l-5 1 1-5Z"/></svg><span>New session</span></button>
        <button className="nav-action" onClick={home} aria-label="Home" title="Home"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="m3 11 9-8 9 8M5 10v10h14V10M10 20v-6h4v6"/></svg><span>Home</span></button>
        <button className="nav-action" onClick={() => { setSearchOpen(open => !open); setSearchQuery(''); }} aria-label="Search sessions" aria-expanded={searchOpen} title="Search sessions"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/></svg><span>Search sessions</span></button>
      </section>
      <section className="sidebar-conversations" aria-labelledby="conversation-list-heading">
        <h2 id="conversation-list-heading" className={!visibleConversations.length && !searchOpen ? "sr-only" : undefined}>Recent</h2>
        {searchOpen && <input className="session-search" ref={searchInput} aria-label="Search sessions" placeholder="Search sessions…" value={searchQuery} onChange={e => setSearchQuery(e.target.value)} onKeyDown={e => { if (e.key === 'Escape') { e.stopPropagation(); setSearchOpen(false); setSearchQuery(''); } }} />}
        <nav aria-label="Conversation list">{visibleConversations.map(c => {
          const renaming = renameTarget?.placement === 'sidebar' && renameTarget.id === c.id;
          return <div className={`conversation-row${c.id === active ? ' selected' : ''}`} key={c.id}>
            <button className="conversation-open" hidden={renaming} aria-current={c.id === active ? 'page' : undefined} onClick={() => openSession(c.id)}><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H5l1.8-3.6A7.5 7.5 0 1 1 20 11.5Z"/></svg><span className="conversation-title">{c.title}</span>{runningConversation === c.id && <><span className="conversation-running" aria-hidden="true"/><span className="sr-only"> · Response running</span></>}</button>
            <button className="conversation-rename" hidden={renaming} type="button" aria-label={`Rename ${c.title}`} title="Rename conversation" onClick={event => beginRename(c.id, 'sidebar', event.currentTarget)}><svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M12 20h8M16.5 3.5l4 4L10 18l-5 1 1-5Z"/></svg></button>
            {renaming && <RenameField key={c.id} title={c.title} onSave={title => finishRename(c.id, title)} onCancel={() => finishRename(c.id)} />}
          </div>;
        })}</nav>
        {query && !visibleConversations.length && <p className="search-empty">No matching sessions.</p>}
      </section>
    </aside>
    <main inert={drawer} className="main" data-transport={transport.label} aria-labelledby="chat-title"><div className="sr-only" role="status" aria-label="Chat announcements" aria-live="polite" aria-atomic="true">{lastAssistant ? [announcements[lastAssistant.status], activeTool(lastAssistant.tools), background && 'A response is running in another conversation.'].filter(Boolean).join(' ') : background ? 'A response is running in another conversation.' : ''}</div><header><button className="open-drawer" ref={menuButton} onClick={() => setDrawer(true)} aria-label="Open sessions" aria-expanded={drawer}><svg width="18" height="18" aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor"><path strokeWidth="1.6" strokeLinecap="round" d="M3 7h14M3 13h10"/></svg></button><div><h1 id="chat-title" className={messages.length && renameTarget?.placement !== 'header' ? undefined : "sr-only"}>{current.title}</h1>{renameTarget?.placement === 'header' && renameTarget.id === active && <RenameField key={active} title={current.title} onSave={title => finishRename(active, title)} onCancel={() => finishRename(active)} />}</div><span className={connection === 'Runtime unavailable' || connection.includes('unverified model') || connection === 'Checking runtime' || connection === 'Fixture runtime' ? "connection" : "connection sr-only"} title={connection}>{connection}</span><details ref={settings} className="history-settings"><summary aria-label="History settings" title="History settings"><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><circle cx="5" cy="12" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/></svg></summary><div className="history-menu"><button type="button" onClick={rename}>Rename session</button><button type="button" disabled={busyHere} onClick={remove}>Delete session</button><button type="button" aria-pressed={saveLocal} onClick={toggleLocalHistory}>Save chats locally</button><span role="status" aria-label="Local history status">{storageIssue || (saveLocal ? 'Local history on · this browser only' : 'Session only · refresh clears chats')}</span></div></details></header>
      {(longHistory || (!atBottom && messages.length > 0)) && <div className="transcript-controls" aria-label="Transcript controls">{longHistory && <button type="button" aria-pressed={current.fullHistory} onClick={toggleHistory}>Show all messages</button>}{!atBottom && <button type="button" onClick={jumpLatest}>Jump to latest</button>}</div>}
      <div className="transcript" ref={list} onScroll={onScroll} role="region" tabIndex={0} aria-label="Chat transcript">
        {!messages.length ? <div className="empty"><HomeGreeting /></div> : !virtualized ? <div className="message-list">{messages.map((m, index) => <div className="message-row" key={m.id}><Bubble message={m} formatter={formatter} userPrompt={messages[index - 1]?.role === 'user' ? messages[index - 1]?.text : undefined} onChoice={!busy && !attachmentBusy && !editing && !pendingVisual && !pendingDocument && !m.choiceSelection && m.id === lastAssistant?.id ? chooseAnswer : undefined} /></div>)}</div> : <div className="virtual-list" style={{ height: virtual.getTotalSize() }}>{virtual.getVirtualItems().map(item => { const m = messages[item.index]; return m ? <div className="virtual-row" key={item.key} data-index={item.index} ref={virtual.measureElement} style={{ transform: `translateY(${item.start}px)` }}><Bubble message={m} formatter={formatter} userPrompt={messages[item.index - 1]?.role === 'user' ? messages[item.index - 1]?.text : undefined} onChoice={!busy && !attachmentBusy && !editing && !pendingVisual && !pendingDocument && !m.choiceSelection && m.id === lastAssistant?.id ? chooseAnswer : undefined} /></div> : null; })}</div>}
      </div>
      <section className="compose-area" aria-label="Message composer"><div className="composer-accessories">
        {(imageMode === 'ocr' ? ocrEnabled : visionEnabled) && imageToolOpen && <div className="visual-analysis-panel" ref={imageTool}><VisionPanel key={`${imageMode}:${galleryFile?.name ?? ""}:${galleryFile?.lastModified ?? ""}`} mode={imageMode} initialFile={galleryFile} nativePhoto={nativePhoto && imageMode === "describe"} onDismiss={() => { setGalleryFile(undefined); setImageToolOpen(false); toolsButton.current?.focus(); }} disabled={busy || framesBusy || documentBusy} onBusy={setVisionBusy} onAttachObservation={transport === runtimeTransport && visualChatEnabled && !pendingDocument && !documentBusy ? (nativePhoto ? text => { attachObservation(text); setGalleryFile(undefined); setImageToolOpen(false); } : attachObservation) : undefined} /></div>}
        {framesEnabled && videoToolOpen && <div className="visual-analysis-panel" ref={videoTool}><VideoFramesPanel onDismiss={() => { setVideoToolOpen(false); toolsButton.current?.focus(); }} disabled={busy || visionBusy || documentBusy} onBusy={setFramesBusy} onAttachObservation={transport === runtimeTransport && visualChatEnabled && !pendingDocument && !documentBusy ? attachObservation : undefined} /></div>}
        <div className={lastUser ? "action-row" : "action-row empty-actions"}><span className="sr-only">{transport.label}</span><div>{lastUser && <><button disabled={busy || attachmentBusy || profileBlocked || lastAssistant?.retryable === false} onClick={() => void start(lastUser.text, 'retry')} title="Retry"><svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M20 10a8 8 0 1 0-1.7 7M20 5v5h-5"/></svg><span className="sr-only">Retry</span></button><button disabled={busy} onClick={() => { clearAttachments(); setDraft(lastUser.text, true); input.current?.focus(); }} title="Edit last"><svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M12 20h8M16.5 3.5l4 4L10 18l-5 1 1-5Z"/></svg><span className="sr-only">Edit last</span></button></>}</div></div>
        {background && <div className="background-run"><span>Response running in {background.title}.</span><button type="button" ref={stopControl} onClick={stop}>Stop other response</button></div>}
        {visualNotice && <p className="vision-note" role="status">{visualNotice}</p>}
        {documentBusy && <p className="vision-note" role="status">Reading text file locally…</p>}
        {documentNotice && <p className="vision-note" role="status">{documentNotice}</p>}
        {pendingDocument && <div className="vision-note" role="status" aria-label="Pending document attachment"><strong className="attachment-name">{pendingDocument.name}</strong><br />Untrusted text attached to the next new local message only. Web search is off for that turn. {effortLevels.length > 0 && 'Attachments use Auto effort. '}The attachment is not saved; the answer can contain its contents and follows chat history settings. <button type="button" onClick={clearDocument}>Remove text file</button></div>}
        {pendingVisual && <div className="vision-note" role="status" aria-label="Pending visual attachment"><strong className="attachment-name">Local visual observation</strong><br />Unverified observation attached to the next new message only. Web search is off for that turn. {effortLevels.length > 0 && 'Attachments use Auto effort. '}The attachment itself is not saved; the answer can contain its contents and follows chat history settings. <button type="button" onClick={clearVisual}>Remove attachment</button></div>}</div>
        <div className="composer-dock">
          {nativePhoto && <input ref={photoPicker} type="file" hidden accept={PHOTO_ACCEPT} aria-label="Choose photo from gallery" onChange={event => { const file = event.currentTarget.files?.[0]; event.currentTarget.value = ''; if (file && !busy && !attachmentBusy) { setGalleryFile(file); setImageMode('describe'); setImageToolOpen(true); } }} />}
          {documentChatEnabled && transport === runtimeTransport && <input ref={documentPicker} type="file" hidden aria-label="Choose local text file" accept={DOCUMENT_ACCEPT} onChange={event => { const file = event.currentTarget.files?.[0]; event.currentTarget.value = ''; if (file) void chooseDocument(file); }} />}
          <div id="composer-tools" className="composer-tools" ref={toolsRegion} role="region" aria-label="Composer tools" hidden={!toolsOpen}>
            {documentChatEnabled && transport === runtimeTransport && <button className="composer-tool-row" type="button" disabled={busy || attachmentBusy || Boolean(pendingVisual)} title={`UTF-8 plain text, maximum ${DOCUMENT_MAX_BYTES / 1024} KiB. Local only; no PDF or binary files.`} onClick={() => { documentPicker.current?.click(); closeTools(); }}><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9zM14 3v6h6M8 13h8M8 17h6"/></svg><span>Attach text file</span></button>}
            {visionEnabled && <button className="composer-tool-row" type="button" disabled={busy || attachmentBusy} onClick={() => { setGalleryFile(undefined); setImageMode('describe'); setImageToolOpen(true); closeTools(false); if (imageToolOpen) imageTool.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus(); }}><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8" cy="9" r="1.5"/><path d="m4 17 5-5 4 4 3-3 4 4"/></svg><span>Describe image</span></button>}
            {ocrEnabled && <button className="composer-tool-row" type="button" disabled={busy || attachmentBusy} onClick={() => { setGalleryFile(undefined); setImageMode('ocr'); setImageToolOpen(true); closeTools(false); if (imageToolOpen) imageTool.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus(); }}><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M7 9h10M7 12h10M7 15h6"/></svg><span>Read image text</span></button>}
            {framesEnabled && <button className="composer-tool-row" type="button" disabled={busy || attachmentBusy} onClick={() => { setVideoToolOpen(true); closeTools(false); if (videoToolOpen) videoTool.current?.querySelector<HTMLInputElement>('input[type="file"]')?.focus(); }}><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9 5 3-5 3z"/></svg><span>Describe video frames</span></button>}
            <button className="composer-tool-row web-mode" type="button" aria-label="Web search" aria-pressed={web === 'auto' && searchConfigured && !pendingVisual && !pendingDocument && !attachmentTurnLocal} disabled={!searchConfigured || busyHere || Boolean(pendingVisual || pendingDocument) || attachmentTurnLocal} title={searchConfigured ? 'On searches automatically when needed. Off keeps the message local.' : 'No configured public search provider.'} onClick={() => { setWeb(mode => mode === 'auto' ? 'off' : 'auto'); closeTools(); }}><svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18-3-3-3-15 0-18"/></svg><span>Web search {!searchConfigured ? 'unavailable' : web === 'auto' && !pendingVisual && !pendingDocument && !attachmentTurnLocal ? 'on' : 'off'}</span><span className="web-switch" aria-hidden="true" /></button>
          </div>
          {(profileNotice || profileState?.phase === 'blocked') && <p className="notice" role="status">{profileNotice || 'The active model could not be verified. Check the local runtime.'}</p>}<form className="composer-form" onSubmit={submit}><label className="sr-only" htmlFor="composer">Message</label><textarea id="composer" ref={input} value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={composerKey} rows={1} placeholder={editing ? 'Edit your last message…' : 'Ask anything…'} /><div className="composer-direct-tools">{nativePhoto && <button className="composer-plus" type="button" aria-label="Attach photo" title="Choose photo" disabled={busy || attachmentBusy || Boolean(pendingDocument)} onClick={() => photoPicker.current?.click()}><svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M12 5v14M5 12h14"/></svg></button>}<button className={nativePhoto ? "composer-secondary" : "composer-plus"} ref={toolsButton} type="button" aria-label="Composer tools" aria-expanded={toolsOpen} aria-controls="composer-tools" title={toolsOpen ? "Close composer tools" : "Open composer tools"} disabled={attachmentBusy} onClick={() => setToolsOpen(open => !open)}><svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d={nativePhoto ? "M5 8h14M5 16h14M9 5v6M15 13v6" : "M12 5v14M5 12h14"}/></svg></button></div><div className="composer-model">{profileState ? <select aria-label="KeyE model" title={profileState.digest ? `${PROFILE_LABELS[profileState.active!]} · SHA-256 ${profileState.digest}` : 'Select a verified local KeyE model'} value={profileState.active ?? ''} disabled={busy || attachmentBusy || profileChanging || profileState.phase === 'switching' || profileState.phase === 'blocked'} onChange={event => { if (isNativeProfile(event.target.value)) void switchModel(event.target.value); }}><option value="" disabled>{profileChanging || profileState.phase === 'switching' ? 'Switching model…' : profileState.phase === 'blocked' ? 'Model unavailable' : 'Select model'}</option>{NATIVE_PROFILES.map(profile => <option key={profile} value={profile}>{PROFILE_LABELS[profile]}</option>)}</select> : <span aria-label="Model Keye 0.1" title={connection}>Keye 0.1</span>}{transport === runtimeTransport && effortLevels.length > 0 && <ResponseEffortSelector value={effort} levels={effortLevels} attachment={Boolean(pendingVisual || pendingDocument || attachmentTurnLocal)} disabled={busy || attachmentBusy} onChange={setEffort} />}</div><div className="composer-actions">{editing && <span className="sr-only">Editing last message</span>}{busyHere ? <button className="primary stop" ref={stopControl} type="button" aria-label="Stop" title="Stop" onClick={stop}><svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg></button> : <button className="primary" type="submit" aria-label="Send" title="Send" disabled={busy || attachmentBusy || profileBlocked || !draft.trim()}><svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 19V5m-6 6 6-6 6 6"/></svg></button>}</div></form></div>

      </section>
    </main></div>;
}
