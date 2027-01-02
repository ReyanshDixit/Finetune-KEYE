import { describe, expect, it, vi } from 'vitest';
import { Decoder, frameBatch, mockFrames, validate } from '../src/stream';
import success from '../e2e/fixtures/chat-success.sse?raw';

describe('merged stream contract', () => {
  it('decodes arbitrary chunk boundaries and all six fixture events', () => {
    const parser = new Decoder(); const frames = Array.from(success.replaceAll('\n', '\r\n')).flatMap(c => parser.push(c)); parser.finish();
    expect(frames.map(f => f.event)).toEqual(['message.start', 'message.delta', 'message.delta', 'tool.status', 'message.usage', 'message.completed']);
  });
  it('rejects undeclared events/fields and invalid usage', () => {
    expect(() => validate('unexpected', {})).toThrow();
    expect(() => validate('message.delta', { message_id: 'x', delta: 1 })).toThrow();
    expect(() => validate('message.delta', { message_id: 'x', delta: 'x', offset: 5 })).toThrow();
    expect(() => validate('message.usage', { message_id: 'x', usage: { prompt_tokens: -1, completion_tokens: 2, cached_tokens: 0, retrieval_tokens: 0, compression_ratio: 1 } })).toThrow();
    const warning = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try { const decoder = new Decoder(); decoder.push('event: message.start'); decoder.finish(); expect(warning).toHaveBeenCalledTimes(1); } finally { warning.mockRestore(); }
  });
  it('warns once, discards unknown events and projects only declared fields', () => {
    const warning = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const parser = new Decoder();
      const frames = parser.push('event: future\ndata: {"secret":"not logged"}\n\nevent: message.delta\ndata: {"message_id":"m","delta":"ok","undeclared":"ignored"}\n\nevent: message.usage\ndata: {"message_id":"m","usage":{"prompt_tokens":1,"completion_tokens":2,"cached_tokens":0,"retrieval_tokens":0,"compression_ratio":1,"extra":123}}\n\n');
      expect(frames).toEqual([{ event: 'message.delta', data: { message_id: 'm', delta: 'ok' } }, { event: 'message.usage', data: { message_id: 'm', usage: { prompt_tokens: 1, completion_tokens: 2, cached_tokens: 0, retrieval_tokens: 0, compression_ratio: 1 } } }]);
      expect(warning).toHaveBeenCalledTimes(1); expect(warning.mock.calls[0]?.[0]).not.toContain('secret');
    } finally { warning.mockRestore(); }
  });
  it('keeps a valid prefix but permanently rejects a malformed known frame and its tail', () => {
    const warning = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const parser = new Decoder();
      expect(parser.push(': heartbeat\n\nevent: message.delta\ndata: {"message_id":"m","delta":"safe"}\n\nevent: message.delta\ndata: {"message_id":"m","delta":9}\n\nevent: message.completed\ndata: {"message_id":"m","finish_reason":"stop"}\n\n')).toEqual([{ event: 'message.delta', data: { message_id: 'm', delta: 'safe' } }]);
      expect(parser.damaged).toBe(true);
      expect(parser.push('event: message.delta\ndata: {"message_id":"m","delta":"ignored"}\n\n')).toEqual([]);
      expect(warning).toHaveBeenCalledTimes(1);
    } finally { warning.mockRestore(); }
  });
  it('batches all deltas in one animation frame and safely flushes on termination', () => {
    let callback: FrameRequestCallback | undefined; const emit = vi.fn(); const cancel = vi.fn();
    const schedule = vi.fn((cb: FrameRequestCallback) => { callback = cb; return 9; });
    const batch = frameBatch(emit, schedule, cancel); batch.push('a'); batch.push('b'); batch.push('c');
    expect(schedule).toHaveBeenCalledTimes(1); expect(emit).not.toHaveBeenCalled(); callback!(0); expect(emit).toHaveBeenCalledWith('abc');
    batch.push('d'); batch.flush(); expect(emit).toHaveBeenCalledWith('d'); batch.push('gone'); batch.discard(); expect(emit).toHaveBeenCalledTimes(2);
  });
  it('renders the first real delta immediately, then batches subsequent text without changing order', () => {
    let callback: FrameRequestCallback | undefined; const emit = vi.fn(); const cancel = vi.fn();
    const schedule = vi.fn((cb: FrameRequestCallback) => { callback = cb; return 7; });
    const batch = frameBatch(emit, schedule, cancel, true);
    batch.push(''); expect(emit).not.toHaveBeenCalled();
    batch.push('first'); expect(emit).toHaveBeenCalledExactlyOnceWith('first'); expect(schedule).not.toHaveBeenCalled();
    batch.push(' second'); batch.push(' third'); expect(schedule).toHaveBeenCalledTimes(1);
    callback!(0); expect(emit).toHaveBeenLastCalledWith(' second third');
    batch.push(' final'); batch.flush(); expect(emit.mock.calls.flat().join('')).toBe('first second third final');
    batch.push(' discarded'); batch.discard(); expect(emit.mock.calls.flat().join('')).toBe('first second third final');
  });
  it('replays a partial fixture and aborts promptly without a terminal frame', async () => {
    const c = new AbortController(); const frames = []; for await (const f of mockFrames('partial', c.signal, 0)) frames.push(f.event);
    expect(frames).toEqual(['message.start', 'message.delta']); const iterator = mockFrames('success', c.signal, 500); const next = iterator.next(); c.abort(); await expect(next).rejects.toMatchObject({ name: 'AbortError' });
  });
});
