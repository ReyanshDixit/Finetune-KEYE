import { Children, cloneElement, isValidElement, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import Markdown from 'react-markdown';
import { ChoiceCard, parseChoice } from './ChoiceCard';
import { pipeTables } from './pipeTables';
import { extractRuntimeSources, webSource, type Source } from './sources';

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
    <div className="code-head"><span>{language || 'Code'}</span>
      <button onClick={copy} type="button" aria-label={language ? 'Copy ' + language + ' code' : 'Copy code'}>{result || <><svg className="code-copy-icon" aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg><span>Copy</span></>}</button>
    </div>
    <pre ref={pre} role="region" aria-label={blockLabel} tabIndex={0} data-language={language}>
      {Children.map(children, child => isValidElement<{ lang?: string; children?: ReactNode }>(child) ? cloneElement(child, { lang: 'zxx' }, typeof child.props.children === 'string' ? highlighted(child.props.children, language) : child.props.children) : child)}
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

export default function MarkdownMessage({ text, allowSources = true, showSourcePanel = true, onChoice }: { text: string; allowSources?: boolean; showSourcePanel?: boolean; onChoice?: (answer: string) => void }) {
  const { body, sources } = allowSources ? extractRuntimeSources(text) : { body: text, sources: [] };
  const rendered = useRef<HTMLDivElement>(null);
  const [emptyBody, setEmptyBody] = useState<string>();
  useLayoutEffect(() => {
    if (rendered.current && body.trim() && !rendered.current.textContent?.trim()) setEmptyBody(body);
  }, [body]);
  return <>{emptyBody === body ? <p className="stream-text">{body}</p> : <div ref={rendered}><Markdown skipHtml remarkPlugins={[[pipeTables, body]]} components={{
    pre: ({ children, node }) => {
      const start = node?.position?.start.offset, end = node?.position?.end.offset;
      const choice = onChoice && start !== undefined && end !== undefined ? parseChoice(body.slice(start, end)) : undefined;
      return choice && onChoice ? <ChoiceCard choice={choice} onChoice={onChoice} /> : <CodeBlock>{children}</CodeBlock>;
    },
    table: ({ children }) => <div className="table-scroll" role="region" aria-label="Response table" tabIndex={0}><table>{children}</table></div>,
    th: ({ children, align }) => <th scope="col" style={{ textAlign: align === 'left' || align === 'right' || align === 'center' ? align : undefined }}>{children}</th>,
    td: ({ children, align }) => <td style={{ textAlign: align === 'left' || align === 'right' || align === 'center' ? align : undefined }}>{children}</td>,
    a: ({ href, children }) => {
      const cited = typeof children === 'string' && /^(?:\[?\d+\]?|source:\s*.+)$/i.test(children.trim());
      const source = allowSources && cited && typeof href === 'string' ? webSource(href, String(children)) : undefined;
      return source ? <SourceChip source={source} /> : <a href={cited ? undefined : href || undefined}>{children}</a>;
    },
    img: ({ alt }) => <span>[Image: {alt || 'unavailable'}]</span>,
  }}>{body}</Markdown></div>}{showSourcePanel && sources.length > 0 && <section className="sources" aria-label="Response sources"><h3>Sources</h3><div className="source-list">{sources.map(source => <SourceChip key={source.url} source={source} />)}</div></section>}</>;
}
