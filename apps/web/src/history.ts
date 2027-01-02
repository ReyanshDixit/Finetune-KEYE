import type { Conversation, Message, Status } from './App';
import { validate } from './stream';

export const HISTORY_KEY = 'rey.chat.history.v1';
export class HistoryConflict extends Error {}
const LIMIT = 2_000_000;
const statuses: ReadonlySet<string> = new Set(['loading', 'streaming', 'complete', 'error', 'aborted', 'partial']);
const record = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);
const stableStatus = (status: Status): Status => status === 'loading' || status === 'streaming' ? 'partial' : status;

type History = { conversations: Conversation[]; active: string };
type InitialHistory = { history?: History; issue?: string; revision?: string | null };

function parseMessage(value: unknown): Message | undefined {
  if (!record(value) || typeof value.id !== 'string' || !value.id ||
      (value.role !== 'user' && value.role !== 'assistant') || typeof value.text !== 'string' ||
      typeof value.status !== 'string' || !statuses.has(value.status) ||
      (value.role === 'user' && value.status !== 'complete')) return;
  const message: Message = { id: value.id, role: value.role, text: value.text, status: stableStatus(value.status as Status) };
  message.allowSources = value.allowSources === true;
  if (value.choiceSelection !== undefined) {
    const selection = value.choiceSelection;
    if (message.role !== 'assistant' || message.status !== 'complete' || !record(selection)
      || typeof selection.offset !== 'number' || !Number.isSafeInteger(selection.offset) || selection.offset < 0 || selection.offset >= message.text.length
      || typeof selection.answer !== 'string' || !selection.answer.trim() || selection.answer.length > 120) return;
    message.choiceSelection = { offset: selection.offset, answer: selection.answer };
  }
  if (value.contextOmittedTurns !== undefined) {
    if (message.role !== 'assistant' || typeof value.contextOmittedTurns !== 'number' || !Number.isSafeInteger(value.contextOmittedTurns) || value.contextOmittedTurns < 1) return;
    message.contextOmittedTurns = value.contextOmittedTurns;
  }
  if (value.contextBudgetTrimmed !== undefined) {
    if (message.role !== 'assistant' || typeof value.contextBudgetTrimmed !== 'boolean') return;
    message.contextBudgetTrimmed = value.contextBudgetTrimmed;
  }
  if (value.model !== undefined) { if (typeof value.model !== 'string') return; message.model = value.model; }
  if (value.error !== undefined) { if (typeof value.error !== 'string') return; message.error = value.error; }
  if (value.retryable !== undefined) { if (typeof value.retryable !== 'boolean') return; message.retryable = value.retryable; }
  if (value.usage !== undefined) {
    try { const frame = validate('message.usage', { message_id: value.id, usage: value.usage }); if (frame.event === 'message.usage') message.usage = frame.data.usage; }
    catch { return; }
  }
  return message;
}

function parseConversation(value: unknown): Conversation | undefined {
  if (!record(value) || typeof value.id !== 'string' || !value.id || typeof value.title !== 'string' ||
      typeof value.draft !== 'string' || typeof value.editing !== 'boolean' || typeof value.fullHistory !== 'boolean' ||
      !Array.isArray(value.messages) || value.messages.length % 2 !== 0) return;
  const messages: Message[] = [];
  const ids = new Set<string>();
  for (const [index, item] of value.messages.entries()) {
    const message = parseMessage(item);
    if (!message || ids.has(message.id) || message.role !== (index % 2 === 0 ? 'user' : 'assistant')) return;
    ids.add(message.id); messages.push(message);
  }
  return { id: value.id, title: value.title, draft: value.draft, editing: value.editing && messages.length > 0, fullHistory: value.fullHistory, messages };
}

export function readHistory(): InitialHistory {
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(HISTORY_KEY);
    if (raw === null) return {};
    if (raw.length > LIMIT) throw new Error('History too large');
    const saved: unknown = JSON.parse(raw);
    if (!record(saved) || saved.version !== 1 || typeof saved.active !== 'string' || !Array.isArray(saved.conversations) || !saved.conversations.length) throw new Error('Invalid history');
    const conversations: Conversation[] = []; const ids = new Set<string>();
    for (const item of saved.conversations) {
      const conversation = parseConversation(item);
      if (!conversation || ids.has(conversation.id)) throw new Error('Invalid conversation');
      ids.add(conversation.id); conversations.push(conversation);
    }
    if (!ids.has(saved.active)) throw new Error('Invalid active chat');
    return { history: { active: saved.active, conversations }, revision: raw };
  } catch { return { issue: 'Saved history could not be read. Chats are session only.', revision: raw }; }
}

export function writeHistory(history: History, expected: string | null) {
  const saved = { version: 1, active: history.active, conversations: history.conversations.map(c => ({
    ...c, messages: c.messages.map(m => ({ ...m, status: stableStatus(m.status), tools: undefined })),
  })) };
  const raw = JSON.stringify(saved);
  if (raw.length > LIMIT) throw new Error('History too large');
  if (localStorage.getItem(HISTORY_KEY) !== expected) throw new HistoryConflict();
  localStorage.setItem(HISTORY_KEY, raw); return raw;
}

export function clearHistory(expected: string | null) {
  if (localStorage.getItem(HISTORY_KEY) !== expected) throw new HistoryConflict();
  localStorage.removeItem(HISTORY_KEY);
}
