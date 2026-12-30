import { afterEach, expect, it } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { StreamingMessage } from '../src/CodeBlock';
import MarkdownMessage from '../src/MarkdownMessage';
import { repositoryTreeRequested } from '../src/codeLanguages';

afterEach(cleanup);

it.each([
  ['py', 'Python', 'python'], ['java', 'Java', 'java'], ['rs', 'Rust', 'rust'],
  ['golang', 'Go', 'go'], ['js', 'JavaScript', 'javascript'], ['ts', 'TypeScript', 'typescript'],
  ['c', 'C', 'c'], ['c++', 'C++', 'cplusplus'], ['csharp', 'C#', 'csharp'],
  ['kotlin', 'Kotlin', 'kotlin'], ['swift', 'Swift', 'swift'], ['json', 'JSON', 'json'],
  ['jsx', 'JavaScript (JSX)', 'javascript'], ['tsx', 'TypeScript (TSX)', 'typescript'],
  ['github-tree', 'GitHub repository', 'github'],
] as const)('shows the local logo and friendly header for %s', (alias, label, icon) => {
  const { container } = render(<MarkdownMessage text={`\`\`\`${alias}\nexample\n\`\`\``} />);
  const head = container.querySelector('.code-head');
  expect(head?.textContent).toBe(label);
  const image = head?.querySelector('img');
  expect(image?.getAttribute('src')).toBe(`/icons/lang-${icon}.svg`);
  expect(image?.getAttribute('alt')).toBe('');
  expect(image?.getAttribute('aria-hidden')).toBe('true');
  expect(screen.getByRole('region', { name: `${alias} code block` }).textContent).toBe('example\n');
  expect(screen.getByRole('button', { name: `Copy ${alias} code` })).toBeTruthy();
});

it('uses a generic local glyph and safe label for unrecognized or absent languages', () => {
  const { container } = render(<MarkdownMessage text={'```__proto__\nfirst\n```\n\n```sql\nselect 1\n```\n\n```\nlast\n```'} />);
  const heads = Array.from(container.querySelectorAll('.code-head'));
  expect(heads.map(head => head.textContent)).toEqual(['Code', 'SQL', 'Code']);
  expect(heads.every(head => !head.querySelector('img') && Boolean(head.querySelector('svg[aria-hidden="true"]')))).toBe(true);
  expect(screen.getByRole('region', { name: '__proto__ code block' }).textContent).toBe('first\n');
  expect(screen.getByRole('region', { name: 'Code block' }).textContent).toBe('last\n');
});

it('never emits the opening language fence as visible prose while streaming', () => {
  const { container, rerender } = render(<StreamingMessage text={'Intro\n\n```python'} />);
  const region = screen.getByRole('region', { name: 'python code block' });
  expect(region.textContent).toBe('');
  expect(container.querySelector('.code-head')?.textContent).toBe('Python');
  expect(container.textContent).not.toContain('```');
  expect(screen.getByRole('button', { name: 'Copy python code' })).toHaveProperty('disabled', true);
  rerender(<StreamingMessage text={'Intro\n\n```python\nprint(42)'} />);
  expect(screen.getByRole('region', { name: 'python code block' })).toBe(region);
  expect(region.textContent).toBe('print(42)');
  expect(container.querySelector('.code-head img')?.getAttribute('src')).toBe('/icons/lang-python.svg');
});


it.each([
  ['python linenums', 'Python', 'python code block', '/icons/lang-python.svg'],
  ['python data-src=https://example.invalid/logo.svg', 'Python', 'python code block', '/icons/lang-python.svg'],
  ['https://example.invalid/logo.svg', 'Code', 'Code block', undefined],
  ['<img src=x onerror=alert(1)>', 'Code', 'Code block', undefined],
] as const)('ignores fence info metadata before and after the newline: %s', (info, name, regionName, src) => {
  const opener = 'Intro\n\n```' + info;
  const { container, rerender } = render(<StreamingMessage text={opener} />);
  const region = screen.getByRole('region', { name: regionName });
  expect(region.textContent).toBe('');
  expect(container.querySelector('.code-head')?.textContent).toBe(name);
  expect(container.querySelector('.code-head img')?.getAttribute('src')).toBe(src);
  expect(container.textContent).not.toContain(info);
  expect(screen.getByRole('button', { name: /Copy.*code/ })).toHaveProperty('disabled', true);
  rerender(<StreamingMessage text={opener + '\nexample'} />);
  expect(screen.getByRole('region', { name: regionName })).toBe(region);
  expect(region.textContent).toBe('example');
  expect(container.querySelector('.code-head img')?.getAttribute('src')).toBe(src);
  expect(container.textContent).not.toContain(info);
});

it('gives actual repository trees a GitHub header only in a requested repository-tree context, preserving code and copy semantics', () => {
  const tree = 'project/\n├── src/\n└── README.md\n';
  const text = '```text\n' + tree + '```';
  const { container, rerender } = render(<MarkdownMessage text={text} repositoryTree />);
  expect(container.querySelector('.code-head img')?.getAttribute('src')).toBe('/icons/lang-github.svg');
  expect(container.querySelector('.code-head')?.textContent).toBe('GitHub repository');
  expect(screen.getByRole('region', { name: 'text code block' }).textContent).toBe(tree);
  rerender(<MarkdownMessage text={text} />);
  expect(container.querySelector('.code-head')?.textContent).toBe('Plain text');
  rerender(<MarkdownMessage text={'```python\n' + tree + '```'} repositoryTree />);
  expect(container.querySelector('.code-head')?.textContent).toBe('Python');
  rerender(<MarkdownMessage text={'```text\nordinary sentence\n```'} repositoryTree />);
  expect(container.querySelector('.code-head')?.textContent).toBe('Plain text');
});

it('updates a real tree header during streaming without altering the content', () => {
  const { container, rerender } = render(<StreamingMessage text={'```text\nproject/\n├── src/'} repositoryTree />);
  expect(container.querySelector('.code-head')?.textContent).toBe('Plain text');
  rerender(<StreamingMessage text={'```text\nproject/\n├── src/\n└── README.md'} repositoryTree />);
  expect(container.querySelector('.code-head')?.textContent).toBe('GitHub repository');
  expect(screen.getByRole('region', { name: 'text code block' }).textContent).toBe('project/\n├── src/\n└── README.md');
});

it('detects explicit GitHub repository layout requests but not unrelated code', () => {
  expect(repositoryTreeRequested('Send the proper GitHub repo structure for building an AI agent')).toBe(true);
  expect(repositoryTreeRequested('Write Python code for GitHub API')).toBe(false);
  expect(repositoryTreeRequested('Why does GitHub store repo files?')).toBe(false);
  expect(repositoryTreeRequested('Give folder structure for my local project')).toBe(false);
});
