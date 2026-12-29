import { Children, cloneElement, isValidElement, memo, useRef, useState, type ReactNode } from 'react';

function highlighted(text: string, language?: string) {
  if (!language || text.length > 32000 || !/^(?:py|python|js|javascript|ts|typescript|jsx|tsx|json|java|go|rust|rs|c|cpp|c\+\+|sql|sh|bash|shell|ruby|rb|yaml|yml)$/i.test(language)) return text;
  const tokens = /("(?:\\[^\r\n]|[^"\\\r\n])*"|'(?:\\[^\r\n]|[^'\\\r\n])*'|`(?:\\[^\r\n]|[^`\\\r\n])*`)|(\/\/[^\r\n]*|#[^\r\n]*)|\b(import|from|export|const|let|var|def|class|function|async|await|return|if|else|elif|then|for|while|in|try|except|catch|finally|throw|new|true|false|null|None|True|False|pass|break|continue|fn|pub|use|struct|enum|impl|select|where|join|as)\b|\b(\d+(?:\.\d+)?)\b/gi;
  const parts: ReactNode[] = [];
  let previous = 0;
  for (const match of text.matchAll(tokens)) {
    const index = match.index;
    if (index > previous) parts.push(text.slice(previous, index));
    const kind = match[1] ? 'string' : match[2] ? 'comment' : match[3] ? 'keyword' : 'number';
    parts.push(<span className={`code-${kind}`} key={index}>{match[0]}</span>);
    previous = index + match[0].length;
  }
  if (previous < text.length) parts.push(text.slice(previous));
  return parts;
}

export function CodeBlock({ children, pending = false }: { children?: ReactNode; pending?: boolean }) {
  const pre = useRef<HTMLPreElement>(null);
  const [result, setResult] = useState('');
  const code = Children.toArray(children).find(isValidElement<{ className?: string; lang?: string }>);
  const language = code?.props.className?.match(/(?:^|\s)language-([a-z0-9_+.-]{1,32})(?:\s|$)/i)?.[1];
  async function copy() {
    if (pending) return;
    try { await navigator.clipboard.writeText(pre.current?.textContent ?? ''); setResult('Copied'); }
    catch { setResult('Copy unavailable'); }
  }
  const blockLabel = language ? language + ' code block' : 'Code block';
  return <div className="code-block">
    <div className="code-head">
      <button onClick={copy} type="button" disabled={pending} aria-label={language ? 'Copy ' + language + ' code' : 'Copy code'} title={pending ? 'Code is still arriving' : result || 'Copy code'}>
        {result === 'Copied' ? <svg className="code-copy-icon" aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="m5 12 4 4L19 6"/></svg>
          : result === 'Copy unavailable' ? <svg className="code-copy-icon" aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M12 7v6m0 4h.01"/><circle cx="12" cy="12" r="9"/></svg>
          : <svg className="code-copy-icon" aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>}
      </button>
    </div>
    <pre ref={pre} role="region" aria-label={blockLabel} tabIndex={0} data-language={language}>
      {Children.map(children, child => isValidElement<{ lang?: string; children?: ReactNode }>(child) ? cloneElement(child, { lang: 'zxx' }, typeof child.props.children === 'string' ? highlighted(child.props.children, language) : child.props.children) : child)}
    </pre>
    <span className="sr-only" aria-live="polite" aria-atomic="true">{result}</span>
  </div>;
}


const StreamingCodeBlock = memo(function StreamingCodeBlock({ language, text }: { language?: string; text: string }) {
  return <CodeBlock pending><code className={language ? `language-${language}` : undefined}>{text}</code></CodeBlock>;
});

export function StreamingMessage({ text }: { text: string }) {
  const parts: ReactNode[] = [];
  const opener = /^ {0,3}(`{3,}|~{3,})([^\r\n]*)\r?\n/gm;
  let offset = 0;
  let match: RegExpExecArray | null;
  while ((match = opener.exec(text)) !== null) {
    const marker = match[1]!;
    const info = match[2]!.trim();
    if (marker.length > 64 || (marker[0] === '`' && info.includes('`'))) continue;
    if (match.index > offset) parts.push(<p className="stream-text" key={`text-${offset}`}>{text.slice(offset, match.index)}</p>);
    const language = /^(?:[a-z0-9_+.-]{1,32})(?:\s|$)/i.exec(info)?.[0].trim();
    const start = opener.lastIndex;
    const close = new RegExp(`^ {0,3}${marker[0]}{${marker.length},}[ \\t]*(?:\\r?\\n|$)`, 'gm');
    close.lastIndex = start;
    const end = close.exec(text);
    parts.push(<StreamingCodeBlock key={`code-${match.index}`} language={language} text={text.slice(start, end?.index ?? text.length)} />);
    offset = end ? close.lastIndex : text.length;
    if (!end) break;
    opener.lastIndex = offset;
  }
  if (offset < text.length) parts.push(<p className="stream-text" key={`text-${offset}`}>{text.slice(offset)}</p>);
  return <>{parts}</>;
}
