import type { ChatMessage } from './transport';

const STOP = new Set(['about', 'again', 'answer', 'could', 'explain', 'from', 'have', 'help', 'many', 'more', 'please', 'should', 'tell', 'that', 'there', 'these', 'this', 'what', 'when', 'where', 'which', 'with', 'would', 'your']);
const MAX_SCAN_PAIRS = 5000;
const MAX_PAIR_CHARS = 8000;
const RECENT_PAIRS = 4;
const MAX_SELECTED_PAIRS = 8;
const terms = (text: string) => new Set((text.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? []).filter(word => !STOP.has(word)).slice(0, 128));

export function selectConversationMemory(messages: readonly ChatMessage[], byteBudget: number, measure: (message: ChatMessage) => number): number[] {
  const current = messages.length - 1;
  const query = terms(messages[current]!.content.slice(0, 4096));
  const selected = new Set<number>();
  let remaining = byteBudget;
  const cost = (i: number) => measure(messages[i]!) + measure(messages[i + 1]!) + 2;
  const add = (i: number) => {
    const size = cost(i);
    if (selected.size >= MAX_SELECTED_PAIRS || size > remaining || selected.has(i) || messages[i]!.content.length > 32768 || messages[i+1]!.content.length > 32768) return false;
    selected.add(i); remaining -= size; return true;
  };
  for (let i = current - 2; i >= Math.max(0, current - RECENT_PAIRS * 2); i -= 2) if (!add(i)) break;
  const candidates: { i: number; score: number }[] = [];
  const floor = Math.max(0, current - MAX_SCAN_PAIRS * 2);
  for (let i = current - RECENT_PAIRS * 2 - 2; i >= floor; i -= 2) {
    if (selected.size >= MAX_SELECTED_PAIRS || !query.size) break;
    const a = messages[i]!, b = messages[i + 1]!;
    if (a.content.length + b.content.length > MAX_PAIR_CHARS) continue;
    const words = terms(a.content + ' ' + b.content);
    let score = 0;
    for (const term of query) if (words.has(term)) score++;
    if (score > 0) candidates.push({ i, score });
  }
  candidates.sort((a, b) => b.score - a.score || b.i - a.i);
  for (const candidate of candidates) if (selected.size < MAX_SELECTED_PAIRS) add(candidate.i);
  for (let i = current - 2; i >= floor && selected.size < MAX_SELECTED_PAIRS; i -= 2) {
    if (!selected.has(i) && !add(i)) break;
  }
  return [...selected].sort((a, b) => a - b);
}
