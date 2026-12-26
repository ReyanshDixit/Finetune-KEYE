import { afterEach, expect, it } from 'vitest';
import { cleanup, render, screen, within } from '@testing-library/react';
import MarkdownMessage from '../src/MarkdownMessage';

afterEach(cleanup);

it('renders a pipe table with accessible headers, inline formatting and escaped pipes', () => {
  render(<MarkdownMessage text={'| Item | Value |\n| --- | ---: |\n| **Code** | `a` |\n| Pipe | a\\|b |'} />);
  const region = screen.getByRole('region', { name: 'Response table' });
  expect(region.tabIndex).toBe(0);
  const table = within(region).getByRole('table');
  expect(within(table).getByRole('columnheader', { name: 'Item' }).getAttribute('scope')).toBe('col');
  expect(within(table).getByRole('cell', { name: 'Code' }).querySelector('strong')).toBeTruthy();
  expect(within(table).getByRole('cell', { name: 'a' }).querySelector('code')).toBeTruthy();
  expect(within(table).getByRole('cell', { name: 'a|b' })).toBeTruthy();
});

it('keeps code fences and ragged table-like text intact', () => {
  render(<MarkdownMessage text={'```text\n| A | B |\n| --- | --- |\n```\n\n| A | B |\n| --- | --- |\n| one |'} />);
  expect(screen.queryByRole('table')).toBeNull();
  expect(screen.getByRole('region', { name: 'text code block' })).toBeTruthy();
  expect(screen.getByText(/\| one \|/)).toBeTruthy();
});

it('styles only explicit safe source links and never fabricates a citation', () => {
  render(<MarkdownMessage text={'[Source: Python](https://docs.python.org/) [1](https://example.com/) [ordinary](https://example.org/) [2](javascript:alert%281%29)'} />);
  expect(screen.getByRole('link', { name: 'Source: Python https://docs.python.org/' }).className).toBe('citation');
  expect(screen.getByRole('link', { name: '1 https://example.com/' }).className).toBe('citation');
  expect(screen.getByRole('link', { name: 'ordinary' }).className).not.toContain('citation');
  expect(screen.getByText('2').getAttribute('href')).toBeNull();
});

it('renders actual runtime source suffixes, including missing boundary whitespace, without inventing titles', () => {
  render(<MarkdownMessage text={'Answer. Sources:https://example.com/one (retrieved 2026-12-24T00:00:00Z); https://example.com/two(retrieved2026-12-24T00:00:00Z).'} />);
  expect(screen.getByText('Answer.')).toBeTruthy();
  const sources = screen.getByRole('region', { name: 'Response sources' });
  const links = within(sources).getAllByRole('link');
  expect(links.map(link => link.getAttribute('href'))).toEqual(['https://example.com/one', 'https://example.com/two']);
  expect(links[0]?.textContent).toContain('example.com');
  expect(links[0]?.getAttribute('title')).toBe('Retrieved 2026-12-24T00:00:00Z');
  expect(links[0]?.getAttribute('rel')).toBe('noopener noreferrer');
});

it('does not strip ambiguous, malformed, or unsafe source text', () => {
  render(<MarkdownMessage text={'Answer. Sources: https://user:secret@example.com/one (retrieved 2026-12-24T00:00:00Z).'} />);
  expect(screen.queryByRole('region', { name: 'Response sources' })).toBeNull();
  expect(screen.getByText(/Answer.*Sources:/)).toBeTruthy();
});

it('preserves a source-looking literal inside an unfinished code fence without creating a citation', () => {
  render(<MarkdownMessage text={'```text\nSources: https://example.com/code (retrieved 2026-12-24T00:00:00Z).'} />);
  const code = screen.getByRole('region', { name: 'text code block' });
  expect(code.textContent).toContain('Sources: https://example.com/code (retrieved 2026-12-24T00:00:00Z).');
  expect(screen.queryByRole('region', { name: 'Response sources' })).toBeNull();
});

it('keeps semicolons inside real source URLs and recognizes a suffix outside a closed fence', () => {
  render(<MarkdownMessage text={'```text\nexample\n```\n\nSources: https://example.com/path;parameter (retrieved 2026-12-24T00:00:00Z); https://example.com/two (retrieved 2026-12-24T00:00:00Z).'} />);
  expect(screen.getByRole('region', { name: 'text code block' }).textContent).toContain('example');
  const sources = screen.getByRole('region', { name: 'Response sources' });
  expect(within(sources).getAllByRole('link').map(link => link.getAttribute('href'))).toEqual(['https://example.com/path;parameter', 'https://example.com/two']);
});

it('keeps indented code and quoted source-looking text literal', () => {
  const { rerender } = render(<MarkdownMessage text={'    Sources: https://example.com/code (retrieved 2026-12-24T00:00:00Z).'} />);
  expect(screen.getByRole('region', { name: 'Code block' }).textContent).toContain('Sources: https://example.com/code');
  expect(screen.queryByRole('region', { name: 'Response sources' })).toBeNull();
  rerender(<MarkdownMessage text={'> Sources: https://example.com/quoted (retrieved 2026-12-24T00:00:00Z).'} />);
  expect(screen.getByText(/Sources: https:\/\/example.com\/quoted/)).toBeTruthy();
  expect(screen.queryByRole('region', { name: 'Response sources' })).toBeNull();
});

it('keeps a readable text fallback for HTML blocks and syntax-only answers without executing markup', () => {
  for (const text of ['<div>Canberra</div>', '<script>example()</script>', '---', '[id]: /demo']) {
    const { container, unmount } = render(<MarkdownMessage text={text} />);
    expect(container.textContent).toContain(text);
    expect(container.querySelector('script')).toBeNull();
    unmount();
  }
});

it('displays provider titles and timestamps only in permitted source suffixes', () => {
  const text = 'See this. Sources: https://en.wikipedia.org/wiki/Europa (retrieved 2025-01-01T10:00:00Z) "Europa".';
  const { rerender } = render(<MarkdownMessage text={text} allowSources={false} />);
  expect(screen.queryByRole('region', { name: 'Response sources' })).toBeNull();
  rerender(<MarkdownMessage text={text} allowSources />);
  expect(screen.getByText('Europa')).toBeTruthy();
  expect(screen.getByText('Retrieved 2025-01-01T10:00:00Z')).toBeTruthy();
  rerender(<MarkdownMessage text={text.replace('en.wikipedia.org', '127.0.0.1')} />);
  expect(screen.queryByRole('region', { name: 'Response sources' })).toBeNull();
});

it('keeps a retrieved citation out of a fenced code block', () => {
  const answer = '```ts\ntype X = number\n```\n\nSources: https://example.org/types (retrieved 2025-10-12T06:00:00Z).';
  render(<MarkdownMessage text={answer} />);
  expect(screen.getByRole('region', { name: 'ts code block' }).textContent?.trim()).toBe('type X = number');
  expect(screen.getByRole('region', { name: 'Response sources' })).toBeTruthy();
});
