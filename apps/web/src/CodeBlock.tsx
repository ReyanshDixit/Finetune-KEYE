import { Children, cloneElement, isValidElement, memo, useRef, useState, type ReactNode } from 'react';
import { codeLanguage, presentationLanguage } from './codeLanguages';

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

export function CodeBlock({ children, pending = false, repositoryTree = false }: { children?: ReactNode; pending?: boolean; repositoryTree?: boolean }) {
  const pre = useRef<HTMLPreElement>(null);
  const [result, setResult] = useState('');
  const code = Children.toArray(children).find(isValidElement<{ className?: string; lang?: string; children?: ReactNode }>);
  const language = code?.props.className?.match(/(?:^|\s)language-([a-z0-9_+.#-]{1,32})(?:\s|$)/i)?.[1];
  const presentation = codeLanguage(presentationLanguage(language, code?.props.children, repositoryTree));
  async function copy() {
    if (pending) return;
    try { await navigator.clipboard.writeText(pre.current?.textContent ?? ''); setResult('Copied'); }
    catch { setResult('Copy unavailable'); }
  }
  const blockLabel = language ? language + ' code block' : 'Code block';
  return <div className="code-block">
    <div className="code-head">
      <span className="code-language">
        {presentation.icon ? <img className={`code-language-icon${presentation.lightPlate ? ' code-language-icon-light' : ''}`} src={`${import.meta.env.BASE_URL}icons/lang-${presentation.icon}.svg`} alt="" aria-hidden="true" />
          : <svg className="code-language-icon" aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{presentation.database ? <><ellipse cx="12" cy="5" rx="7" ry="3"/><path d="M5 5v14c0 1.7 3.1 3 7 3s7-1.3 7-3V5M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/></> : <path d="m8 6-6 6 6 6m8-12 6 6-6 6m-3-14-2 16"/>}</svg>}
        <span>{presentation.name}</span>
      </span>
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


const StreamingCodeBlock = memo(function StreamingCodeBlock({ language, text, repositoryTree }: { language?: string; text: string; repositoryTree?: boolean }) {
  return <CodeBlock pending repositoryTree={repositoryTree}><code className={language ? `language-${language}` : undefined}>{text}</code></CodeBlock>;
});

function fenceLanguage(info: string) {
  return /^([a-z0-9_+.#-]{1,32})(?:\s|$)/i.exec(info.trim())?.[1];
}

function validOpeningFence(marker: string, info: string) {
  return marker.length <= 64 && (marker[0] !== '`' || !info.includes('`'));
}

export function StreamingMessage({ text, repositoryTree = false }: { text: string; repositoryTree?: boolean }) {
  const parts: ReactNode[] = [];
  const opener = /^ {0,3}(`{3,}|~{3,})([^\r\n]*)\r?\n/gm;
  let offset = 0;
  let match: RegExpExecArray | null;
  while ((match = opener.exec(text)) !== null) {
    const marker = match[1]!;
    const info = match[2]!.trim();
    if (!validOpeningFence(marker, info)) continue;
    if (match.index > offset) parts.push(<p className="stream-text" key={`text-${offset}`}>{text.slice(offset, match.index)}</p>);
    const language = fenceLanguage(info);
    const start = opener.lastIndex;
    const close = new RegExp(`^ {0,3}${marker[0]}{${marker.length},}[ \\t]*(?:\\r?\\n|$)`, 'gm');
    close.lastIndex = start;
    const end = close.exec(text);
    parts.push(<StreamingCodeBlock key={`code-${match.index}`} language={language} text={text.slice(start, end?.index ?? text.length)} repositoryTree={repositoryTree} />);
    offset = end ? close.lastIndex : text.length;
    if (!end) break;
    opener.lastIndex = offset;
  }
  if (offset < text.length) {
    const tail = text.slice(offset);
    const lineStart = tail.lastIndexOf('\n') + 1;
    const partial = /^ {0,3}(`{3,}|~{3,})([^\r\n]*)\r?$/.exec(tail.slice(lineStart));
    if (partial && validOpeningFence(partial[1]!, partial[2]!)) {
      if (lineStart > 0) parts.push(<p className="stream-text" key={`text-${offset}`}>{tail.slice(0, lineStart)}</p>);
      parts.push(<StreamingCodeBlock key={`code-${offset + lineStart}`} language={fenceLanguage(partial[2]!)} text="" repositoryTree={repositoryTree} />);
    } else parts.push(<p className="stream-text" key={`text-${offset}`}>{tail}</p>);
  }
  return <>{parts}</>;
}
