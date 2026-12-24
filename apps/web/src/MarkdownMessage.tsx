import { Children, cloneElement, isValidElement, useRef, useState, type ReactNode } from 'react';
import Markdown from 'react-markdown';
import { pipeTables } from './pipeTables';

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
  return <Markdown skipHtml remarkPlugins={[[pipeTables, text]]} components={{
    pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
    table: ({ children }) => <div className="table-scroll" role="region" aria-label="Response table" tabIndex={0}><table>{children}</table></div>,
    th: ({ children, align }) => <th scope="col" style={{ textAlign: align === 'left' || align === 'right' || align === 'center' ? align : undefined }}>{children}</th>,
    td: ({ children, align }) => <td style={{ textAlign: align === 'left' || align === 'right' || align === 'center' ? align : undefined }}>{children}</td>,
    a: ({ href, children }) => {
      const cited = typeof children === 'string' && /^(?:\[?\d+\]?|source:\s*.+)$/i.test(children.trim());
      const external = typeof href === 'string' && /^https?:\/\//i.test(href);
      return <a href={href || undefined} className={cited && external ? 'citation' : undefined}>{children}</a>;
    },
    img: ({ alt }) => <span>[Image: {alt || 'unavailable'}]</span>,
  }}>{text}</Markdown>;
}
