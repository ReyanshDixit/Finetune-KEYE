import { Children, cloneElement, isValidElement, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import Markdown from 'react-markdown';
import { pipeTables } from './pipeTables';
import { extractRuntimeSources, webSource, type Source } from './sources';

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

function SourceChip({ source }: { source: Source }) {
  return <a className="citation" href={source.url} target="_blank" rel="noopener noreferrer"
    aria-label={`${source.title} ${source.url}`}
    title={source.retrievedAt ? `Retrieved ${source.retrievedAt}` : undefined}>
    <span className="citation-title">{source.title}</span><span className="citation-url">{source.url}</span>
    {source.retrievedAt && <time dateTime={source.retrievedAt}>Retrieved {source.retrievedAt}</time>}
  </a>;
}

export default function MarkdownMessage({ text, allowSources = true }: { text: string; allowSources?: boolean }) {
  const { body, sources } = allowSources ? extractRuntimeSources(text) : { body: text, sources: [] };
  const rendered = useRef<HTMLDivElement>(null);
  const [emptyBody, setEmptyBody] = useState<string>();
  useLayoutEffect(() => {
    if (rendered.current && body.trim() && !rendered.current.textContent?.trim()) setEmptyBody(body);
  }, [body]);
  return <>{emptyBody === body ? <p className="stream-text">{body}</p> : <div ref={rendered}><Markdown skipHtml remarkPlugins={[[pipeTables, body]]} components={{
    pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
    table: ({ children }) => <div className="table-scroll" role="region" aria-label="Response table" tabIndex={0}><table>{children}</table></div>,
    th: ({ children, align }) => <th scope="col" style={{ textAlign: align === 'left' || align === 'right' || align === 'center' ? align : undefined }}>{children}</th>,
    td: ({ children, align }) => <td style={{ textAlign: align === 'left' || align === 'right' || align === 'center' ? align : undefined }}>{children}</td>,
    a: ({ href, children }) => {
      const cited = typeof children === 'string' && /^(?:\[?\d+\]?|source:\s*.+)$/i.test(children.trim());
      const source = allowSources && cited && typeof href === 'string' ? webSource(href, String(children)) : undefined;
      return source ? <SourceChip source={source} /> : <a href={cited ? undefined : href || undefined}>{children}</a>;
    },
    img: ({ alt }) => <span>[Image: {alt || 'unavailable'}]</span>,
  }}>{body}</Markdown></div>}{sources.length > 0 && <section className="sources" aria-label="Response sources"><h3>Sources</h3><div className="source-list">{sources.map(source => <SourceChip key={source.url} source={source} />)}</div></section>}</>;
}
