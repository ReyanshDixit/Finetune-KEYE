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
  expect(screen.getByRole('link', { name: 'Source: Python' }).className).toBe('citation');
  expect(screen.getByRole('link', { name: '1' }).className).toBe('citation');
  expect(screen.getByRole('link', { name: 'ordinary' }).className).not.toContain('citation');
  expect(screen.getByText('2').getAttribute('href')).toBeNull();
});
