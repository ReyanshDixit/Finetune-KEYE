import { selectConversationMemory } from './conversationMemory';
import { Decoder, mockFrames, type Frame, type Scenario } from './stream';
import { isNativeProfile, PROFILE_ADAPTERS, type NativeProfile } from './modelProfiles';

export const RESPONSE_EFFORTS = ['low', 'medium', 'high'] as const;
export type ResponseEffort = typeof RESPONSE_EFFORTS[number];
export function isResponseEffort(value: unknown): value is ResponseEffort {
  return RESPONSE_EFFORTS.some(effort => effort === value);
}

export type ChatMessage = { role: 'user' | 'assistant'; content: string };
export type VisualObservation = { kind: 'unverified_visual_observation'; text: string; verified: false };
const DOCUMENT_FORMATS = ['txt','md','csv','json','py','js','ts','jsx','tsx','rs','go','java','c','cpp','h','hpp','sh','bash','sql','html','css','yaml','yml','toml'] as const;
export type DocumentFormat = typeof DOCUMENT_FORMATS[number];
export type DocumentAttachment = { kind: 'untrusted_local_document'; text: string; format: DocumentFormat; verified: false };
export const DOCUMENT_MAX_BYTES = 2048;
export const DOCUMENT_ACCEPT = DOCUMENT_FORMATS.map(format => `.${format}`).join(',');
export type ChatRetrieval = boolean | { visual_observation: VisualObservation } | { document_attachment: DocumentAttachment };
const documentFormats = new Set<string>(DOCUMENT_FORMATS);
const documentMimes = new Set(['', 'text/plain', 'text/markdown', 'text/csv', 'application/json', 'application/javascript', 'text/javascript', 'application/typescript', 'text/typescript', 'text/html', 'text/css', 'text/x-python', 'text/x-c', 'text/x-c++', 'text/x-java-source', 'text/x-go', 'text/x-rust', 'text/x-shellscript', 'application/x-sh', 'application/sql', 'text/x-sql', 'application/yaml', 'application/x-yaml', 'text/yaml', 'text/x-yaml', 'application/toml', 'text/x-toml']);
export function documentAttachment(text: unknown, format: unknown): DocumentAttachment | null {
  if (typeof format !== 'string' || !documentFormats.has(format) || typeof text !== 'string' || !text.trim()
      || text.length > DOCUMENT_MAX_BYTES || new TextEncoder().encode(text).length > DOCUMENT_MAX_BYTES
      || /data\s*:\s*[^,]{0,100};base64,|[A-Za-z0-9+/]{128,}={0,2}/i.test(text)
      || /[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]/.test(text)
      || Array.from(text).some(character => {
        const code = character.codePointAt(0)!;
        return (code >= 0xD800 && code <= 0xDFFF) || (code < 32 && !'\r\n\t'.includes(character)) || (code >= 0x7f && code <= 0x9f);
      })) return null;
  return { kind: 'untrusted_local_document', text, format: format as DocumentFormat, verified: false };
}
export async function readDocumentAttachment(file: File): Promise<DocumentAttachment> {
  const format = file.name.split('.').at(-1)?.toLowerCase();
  if (!file.name.includes('.') || !format || !documentFormats.has(format) || !documentMimes.has(file.type.toLowerCase())
      || file.size < 1 || file.size > DOCUMENT_MAX_BYTES) throw new Error('Choose a supported plain-text file no larger than 2 KiB.');
  const raw = await new Promise<ArrayBuffer>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => reader.result instanceof ArrayBuffer ? resolve(reader.result) : reject(new Error('Could not read plain-text file.'));
    reader.onerror = reader.onabort = () => reject(new Error('Could not read plain-text file.'));
    reader.readAsArrayBuffer(file);
  });
  let text: string;
  try { text = new TextDecoder('utf-8', { fatal: true }).decode(raw); }
  catch { throw new Error('The document must contain valid UTF-8 plain text.'); }
  const attachment = documentAttachment(text, format);
  if (!attachment) throw new Error('Invalid or oversized document text.');
  return attachment;
}
export function visualObservation(text: unknown): VisualObservation | null {
  if (typeof text !== 'string' || !text.trim() || text.length > 2048
      || new TextEncoder().encode(text).length > 2048 || /data\s*:\s*image|[A-Za-z0-9+/]{128,}={0,2}/i.test(text)
      || Array.from(text).some(character => {
        const code = character.codePointAt(0)!;
        return (code >= 0xD800 && code <= 0xDFFF) || (code < 32 && !'\r\n\t'.includes(character));
      })) return null;
  return { kind: 'unverified_visual_observation', text, verified: false };
}
export interface ChatTransport {
  readonly label: string;
  stream(messages: readonly ChatMessage[], signal: AbortSignal, retrieval?: ChatRetrieval, onContextTrim?: (omittedTurns: number) => void, effort?: ResponseEffort, profile?: NativeProfile, nativeContext?: number): AsyncIterable<Frame>;
}
export class TransportError extends Error {
  constructor(message: string, readonly retryable: boolean) { super(message); this.name = 'TransportError'; }
}

export const CHAT_BODY_MAX_BYTES = 32 * 1024;

export function encodeChatRequest(messages: readonly ChatMessage[], retrieval?: ChatRetrieval, effort?: ResponseEffort, profile?: NativeProfile, nativeContext?: number): { body: string; omittedTurns: number } {
  if (messages.length % 2 !== 1 || messages.some((message, index) =>
      message.role !== (index % 2 === 0 ? 'user' : 'assistant') || typeof message.content !== 'string' || !message.content.trim())) {
    throw new TransportError('Expected complete conversation turns followed by your current message.', false);
  }
  if (effort !== undefined && (!isResponseEffort(effort) || typeof retrieval === 'object')) {
    throw new TransportError('Response effort must be Low, Medium or High, and is available only for text messages without attachments.', false);
  }
  if (profile !== undefined && !isNativeProfile(profile)) throw new TransportError('Invalid local KeyE profile.', false);
  const native = nativeContext === 2048 || nativeContext === 4096 || nativeContext === 32768 || nativeContext === 65536 || profile !== undefined;
  const bodyLimit = nativeContext === 32768 || nativeContext === 65536 ? nativeContext * 4 : CHAT_BODY_MAX_BYTES;
  if (native && messages.at(-1)!.content.length > 32768) throw new TransportError('The current message exceeds the 32,768-character security limit. Split it into separate messages.', false);
  const adapter = profile === undefined ? undefined : PROFILE_ADAPTERS[profile];
  const encoder = new TextEncoder();
  const project = ({ role, content }: ChatMessage): ChatMessage => ({ role, content });
  const serialize = (start: number) => JSON.stringify({ retrieval, messages: messages.slice(start).map(project), effort, adapter });
  let start = messages.length - 1;
  let bytes = encoder.encode(serialize(start)).length;
  if (bytes > bodyLimit) {
    throw new TransportError(`Your current message and any attachment exceed the ${bodyLimit / 1024} KiB request limit. Shorten the message or remove the attachment before sending again.`, false);
  }
  if (native && (messages.length > 17 || encoder.encode(serialize(0)).length > bodyLimit || messages.slice(0, -1).some(m => m.content.length > 32768))) {
    const indices = selectConversationMemory(messages, bodyLimit - bytes,
      message => encoder.encode(JSON.stringify(project(message))).length);
    const selected = indices.flatMap(index => [project(messages[index]!), project(messages[index + 1]!)]);
    selected.push(project(messages.at(-1)!));
    return { body: JSON.stringify({ retrieval, messages: selected, effort, adapter }), omittedTurns: (messages.length - selected.length) / 2 };
  }
  while (start >= 2) {
    const user = JSON.stringify(project(messages[start - 2]!));
    const assistant = JSON.stringify(project(messages[start - 1]!));
    const pairBytes = encoder.encode(user).length + encoder.encode(assistant).length + 2;
    if (bytes + pairBytes > bodyLimit) break;
    if (native && (messages[start - 2]!.content.length > 32768 || messages[start - 1]!.content.length > 32768)) break;
    bytes += pairBytes;
    start -= 2;
  }
  return { body: serialize(start), omittedTurns: start / 2 };
}

// A 120s inactivity window leaves headroom beyond the local runtime's default 60s model timeout.
const DEFAULT_IDLE_MS = 120_000;
const EXTENDED_IDLE_MS = 330_000;
const wordPattern = (terms: string) => new RegExp(`(?:^|[^\\p{L}\\p{N}_])(?:${terms})(?![\\p{L}\\p{N}_])`, 'iu');
const longAction = wordPattern('write|implement|generate|create|build|design|provide|show|give|produce|develop|rewrite|fix|complete|continue|likho|banao');
const longArtifact = wordPattern('code|program|script|function|class|module|implementation|query|algorithm|endpoint|worker pool|code block');
const explicitLong = wordPattern('(?:full|complete|detailed|long|comprehensive|extended)[\\p{White_Space}\\u001c-\\u001f]+(?:answer|response|explanation|analysis|code|program)');
const shortAnswer = wordPattern('one[- ]line|one sentence|short answer|briefly|in a few words|yes or no');

function requestsExtendedIdle(prompt: string): boolean {
  const text = prompt.replace(/[\u0130\u0131]/g, 'i');
  return !shortAnswer.test(text) && (explicitLong.test(text) || (longAction.test(text) && longArtifact.test(text)));
}

// Use a same-origin path; the development server proxies only this route to loopback.
export function createRuntimeTransport(endpoint = '/v1/chat/stream', label = 'Runtime · local endpoint', idleMs?: number): ChatTransport {
  return { label, async *stream(messages, signal, retrieval, onContextTrim, effort, profile, nativeContext) {
    let retrievalPayload = retrieval;
    if (typeof retrieval === 'object') {
      if (retrieval && 'document_attachment' in retrieval) {
        const supplied = retrieval.document_attachment;
        const checked = documentAttachment(supplied?.text, supplied?.format);
        if (endpoint !== '/v1/chat/stream' || Object.keys(retrieval).length !== 1 || !checked
            || !supplied || Object.keys(supplied).length !== 4 || supplied.kind !== checked.kind || supplied.verified !== false)
          throw new TransportError('Invalid local document attachment.', false);
        retrievalPayload = { document_attachment: checked };
      } else {
        const supplied = retrieval?.visual_observation;
        const checked = visualObservation(supplied?.text);
        if (endpoint !== '/v1/chat/stream' || !checked || supplied?.kind !== checked.kind || supplied.verified !== false)
          throw new TransportError('Invalid local visual attachment.', false);
        retrievalPayload = { visual_observation: checked };
      }
    }
    if (effort !== undefined && endpoint !== '/v1/chat/stream') throw new TransportError('Response effort is available only on the local chat endpoint.', false);
    if (profile !== undefined && endpoint !== '/v1/chat/stream') throw new TransportError('KeyE model selection requires the local chat endpoint.', false);
    const { body, omittedTurns } = encodeChatRequest(messages, retrievalPayload, effort, profile, nativeContext);
    if (omittedTurns) onContextTrim?.(omittedTurns);
    const requestIdleMs = idleMs ?? (endpoint === '/v1/chat/stream' && typeof retrievalPayload !== 'object'
      && (effort ? effort !== 'low' : requestsExtendedIdle(messages.at(-1)!.content)) ? EXTENDED_IDLE_MS : DEFAULT_IDLE_MS);
    const controller = new AbortController();
    const abortFromUser = () => controller.abort(signal.reason);
    if (signal.aborted) abortFromUser();
    else signal.addEventListener('abort', abortFromUser, { once: true });
    let timer: ReturnType<typeof setTimeout> | undefined;
    let timedOut = false;
    const arm = () => {
      clearTimeout(timer);
      if (!controller.signal.aborted) timer = setTimeout(() => {
        timedOut = true; controller.abort(new DOMException('Runtime idle timeout', 'TimeoutError'));
      }, requestIdleMs);
    };
    try {
      arm();
      let response: Response;
      try {
        response = await fetch(endpoint, {
          method: 'POST', signal: controller.signal, cache: 'no-store', credentials: 'omit', redirect: 'error',
          headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
          body,
        });
      } catch (error) {
        if (controller.signal.aborted) throw error;
        throw new TransportError('Could not reach the local runtime. Check that it is running.', true);
      }
      arm();
      const mediaType = response.headers.get('content-type')?.split(';')[0]?.trim().toLowerCase();
      if (!response.ok || mediaType !== 'text/event-stream' || !response.body) {
        await response.body?.cancel().catch(() => undefined);
        throw new TransportError(`Runtime did not return an SSE stream (HTTP ${response.status}).`, response.status >= 500 || response.status === 408 || response.status === 429);
      }
      const reader = response.body.getReader();
      const utf8 = new TextDecoder('utf-8', { fatal: true }); const decoder = new Decoder();
      const assertIntact = () => { if (decoder.damaged) throw new TransportError('The runtime returned an invalid stream.', true); };
      const decode = (value?: Uint8Array) => {
        try { return utf8.decode(value, { stream: value !== undefined }); }
        catch { throw new TransportError('The runtime returned invalid text encoding.', true); }
      };
      try {
        for (;;) {
          controller.signal.throwIfAborted();
          const { done, value } = await reader.read();
          controller.signal.throwIfAborted();
          if (done) break;
          if (value.length) arm();
          for (const frame of decoder.push(decode(value))) {
            controller.signal.throwIfAborted(); yield frame;
          }
          assertIntact();
        }
        for (const frame of decoder.push(decode())) { controller.signal.throwIfAborted(); yield frame; }
        decoder.finish(); assertIntact();
      } finally {
        clearTimeout(timer);
        // Client cancellation releases the reader; it is not a guarantee of server-side cancellation.
        await reader.cancel().catch(() => undefined); reader.releaseLock();
      }
    } catch (error) {
      if (timedOut && !signal.aborted) throw new TransportError('The local runtime stopped sending data.', true);
      throw error;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', abortFromUser);
    }
  } };
}

export function createMockTransport(scenario: Scenario | (() => Scenario) = 'success', interval = 160): ChatTransport {
  return { label: 'Mock fixture · no model calls', stream(_messages, signal) {
    return mockFrames(typeof scenario === 'function' ? scenario() : scenario, signal, interval);
  } };
}
const fixtureMode = import.meta.env.DEV && import.meta.env.MODE === 'fixture';
const fixtureIdleMs = fixtureMode ? Number(import.meta.env.VITE_FIXTURE_IDLE_MS) : NaN;
export const runtimeTransport = createRuntimeTransport('/v1/chat/stream',
  fixtureMode ? 'Fixture preview · no model calls' : 'Runtime · local endpoint',
  fixtureMode ? (Number.isFinite(fixtureIdleMs) && fixtureIdleMs > 0 ? fixtureIdleMs : DEFAULT_IDLE_MS) : undefined);
