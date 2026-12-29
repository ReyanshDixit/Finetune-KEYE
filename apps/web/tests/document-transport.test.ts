import { afterEach, expect, it, vi } from 'vitest';
import { createRuntimeTransport, documentAttachment, DOCUMENT_MAX_BYTES, readDocumentAttachment } from '../src/transport';

afterEach(() => { vi.unstubAllGlobals(); });

it('validates local document bytes and never accepts binary or unsupported formats', async () => {
  expect(await readDocumentAttachment(new File(['a,b\n1,2'], 'synthetic.csv', { type:'text/csv' }))).toEqual({kind:'untrusted_local_document',format:'csv',text:'a,b\n1,2',verified:false});
  for (const file of [new File(['synthetic'],'unsupported.pdf'),new File(['synthetic'],'wrong.txt',{type:'application/pdf'}),new File([new Uint8Array([255,255])],'invalid.txt'),new File(['x'.repeat(DOCUMENT_MAX_BYTES+1)],'huge.txt'),new File(['a\x00b'],'binary.txt')]) {
    await expect(readDocumentAttachment(file)).rejects.toThrow();
  }
  expect(documentAttachment('中'.repeat(683),'txt')).toBeNull();
  expect(documentAttachment('a'.repeat(129),'txt')).toBeNull();
});

it('revalidates document attachment and prohibits remote or mixed context before fetch', async () => {
  const attachment=documentAttachment('Synthetic local text.','txt')!;
  const fetcher=vi.fn(); vi.stubGlobal('fetch',fetcher);
  const message=[{role:'user' as const,content:'Summarize document'}];
  await expect(createRuntimeTransport('https://outside.example/chat').stream(message,new AbortController().signal,{document_attachment:attachment})[Symbol.asyncIterator]().next()).rejects.toThrow(/Invalid local document attachment/);
  await expect(createRuntimeTransport().stream(message,new AbortController().signal,{document_attachment:{...attachment,verified:true as false}})[Symbol.asyncIterator]().next()).rejects.toThrow(/Invalid local document attachment/);
  const mixed={document_attachment:attachment,visual_observation:{kind:'unverified_visual_observation' as const,text:'x',verified:false as const}};
  await expect(createRuntimeTransport().stream(message,new AbortController().signal,mixed)[Symbol.asyncIterator]().next()).rejects.toThrow(/Invalid local document attachment/);
  expect(fetcher).not.toHaveBeenCalled();
});
