import { Children, cloneElement, isValidElement, useRef, useState, type ReactNode } from 'react';
import Markdown from 'react-markdown';

function CodeBlock({ children }: { children?: ReactNode }) {
  const pre = useRef<HTMLPreElement>(null);
  const [result, setResult] = useState('');
  const code = Children.toArray(children).find(isValidElement<{ className?: string; lang?: string }>);
  const language = code?.props.className?.match(/(?:^|\s)language-([a-z0-9_+.-]{1,32})(?:\s|$)/i)?.[1];
  async function copy() {
    try { await navigator.clipboard.writeText(pre.current?.textContent ?? ''); setResult('Copied'); }
    catch { setResult('Copy unavailable'); }
  }
  const blockLabel = language ? language + ' code block' : 'Code block';
  return <div className="code-block">
    <div className="code-head"><span>{language ? 'Code · ' + language : 'Code'}</span>
      <button onClick={copy} type="button" aria-label={language ? 'Copy ' + language + ' code' : 'Copy code'}>{result || 'Copy'}</button>
    </div>
    <pre ref={pre} role="region" aria-label={blockLabel} tabIndex={0} data-language={language}>
      {Children.map(children, child => isValidElement<{ lang?: string }>(child) ? cloneElement(child, { lang: 'zxx' }) : child)}
    </pre>
    <span className="sr-only" aria-live="polite" aria-atomic="true">{result}</span>
  </div>;
}

export default function MarkdownMessage({ text }: { text: string }) {
  return <Markdown skipHtml components={{
    pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
    img: ({ alt }) => <span>[Image: {alt || 'unavailable'}]</span>,
  }}>{text}</Markdown>;
}
