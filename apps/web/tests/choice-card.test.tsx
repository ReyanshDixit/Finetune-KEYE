import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import MarkdownMessage from '../src/MarkdownMessage';
import { StreamingMessage } from '../src/CodeBlock';
import { parseChoice } from '../src/ChoiceCard';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });
const fence = (value: unknown) => `\`\`\`keye-choice\n${JSON.stringify(value)}\n\`\`\``;
const valid = fence({ question: 'Which language?', options: ['Python', 'Rust', 'Go'] });

describe('explicit choice fence', () => {
  it('displays accessible options and supplies only the selected plain text after clicking', () => {
    const onChoice = vi.fn();
    render(<MarkdownMessage text={valid} onChoice={onChoice} />);
    const card = screen.getByRole('region', { name: 'Choose an answer' });
    expect(within(card).getByRole('heading', { name: 'Which language?' })).toBeTruthy();
    expect(onChoice).not.toHaveBeenCalled();
    fireEvent.click(within(card).getByRole('button', { name: 'B. Rust' }));
    expect(onChoice).toHaveBeenCalledExactlyOnceWith('Rust', 0, false);
    fireEvent.click(within(card).getByRole('button', { name: 'A. Python' }));
    expect(onChoice).toHaveBeenCalledTimes(1);
    expect(within(card).getAllByRole('button').every(button => (button as HTMLButtonElement).disabled)).toBe(true);
    expect(within(card).getByRole('button', { name: 'B. Rust' }).getAttribute('aria-pressed')).toBe('true');
    expect(within(card).getByRole('status').textContent).toContain('Answer selected');
  });

  it('renders bounded indexing expressions as literal selectable options', () => {
    const value = fence({ question: 'How do you index a list?', options: ['list[0]', 'list[1]', 'my_list[-1]', 'list[3]'] });
    const onChoice = vi.fn();
    render(<MarkdownMessage text={value} onChoice={onChoice} />);
    const card = screen.getByRole('region', { name: 'Choose an answer' });
    expect(within(card).queryByRole('link')).toBeNull();
    fireEvent.click(within(card).getByRole('button', { name: 'A. list[0]' }));
    expect(onChoice).toHaveBeenCalledExactlyOnceWith('list[0]', 0, false);
    expect(within(card).getByRole('button', { name: 'A. list[0]' }).getAttribute('aria-pressed')).toBe('true');
  });

  it('allows a custom answer with explicit confirmation and cancels without a callback', () => {
    const onChoice = vi.fn();
    render(<MarkdownMessage text={valid} onChoice={onChoice} />);
    fireEvent.click(screen.getByRole('button', { name: 'Write my own answer' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Custom answer' }), { target: { value: ' Clojure ' } });
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(onChoice).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Write my own answer' }));
    expect((screen.getByRole('textbox', { name: 'Custom answer' }) as HTMLInputElement).value).toBe('');
    fireEvent.change(screen.getByRole('textbox', { name: 'Custom answer' }), { target: { value: ' Kotlin ' } });
    fireEvent.click(screen.getByRole('button', { name: 'Use answer' }));
    expect(onChoice).toHaveBeenCalledExactlyOnceWith('Kotlin', 0, true);
    expect(screen.getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', false);
  });

  it('keeps completed historical cards visible but inert and restores only the matching selected card', () => {
    const text = valid + '\n\n' + valid;
    const { rerender } = render(<MarkdownMessage text={text} showChoices />);
    const cards = screen.getAllByRole('region', { name: 'Choose an answer' });
    expect(cards).toHaveLength(2);
    expect(cards.every(card => within(card).getAllByRole('button').every(button => (button as HTMLButtonElement).disabled))).toBe(true);
    expect(screen.queryByRole('region', { name: 'keye-choice code block' })).toBeNull();
    rerender(<MarkdownMessage text={text} showChoices choiceSelection={{ offset: valid.length + 2, answer: 'Rust' }} />);
    const selected = screen.getAllByRole('button', { name: 'B. Rust' });
    expect(selected[0]?.getAttribute('aria-pressed')).toBe('false');
    expect(selected[1]?.getAttribute('aria-pressed')).toBe('true');
  });

  it('allows another choice if a callback rejects a stale click', () => {
    const onChoice = vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true);
    render(<MarkdownMessage text={valid} onChoice={onChoice} />);
    fireEvent.click(screen.getByRole('button', { name: 'A. Python' }));
    expect(screen.getByRole('button', { name: 'A. Python' }).getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(screen.getByRole('button', { name: 'C. Go' }));
    expect(onChoice).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('button', { name: 'C. Go' }).getAttribute('aria-pressed')).toBe('true');
  });

  it('keeps streaming, incomplete and ordinary look-alike fences as code', () => {
    const onChoice = vi.fn();
    const { rerender } = render(<MarkdownMessage text={valid} />);
    expect(screen.getByRole('region', { name: 'keye-choice code block' })).toBeTruthy();
    rerender(<MarkdownMessage text={valid.slice(0, -3)} onChoice={onChoice} />);
    expect(screen.getByRole('region', { name: 'keye-choice code block' })).toBeTruthy();
    rerender(<MarkdownMessage text={valid.replace('keye-choice', 'json')} onChoice={onChoice} />);
    expect(screen.getByRole('region', { name: 'json code block' })).toBeTruthy();
    expect(screen.queryByRole('region', { name: 'Choose an answer' })).toBeNull();
    expect(onChoice).not.toHaveBeenCalled();
  });

  it.each([
    { question: 'Q', options: ['one'] },
    { question: 'Q', options: ['one', ' ONE '] },
    { question: 'Q', options: ['one', ''] },
    { question: 'Q', options: ['one', 'two', 'three', 'four', 'five', 'six'] },
    { question: 'Q', options: ['one', 2] },
    { question: 'Q', options: ['one', 'two'], callback: 'send' },
    { question: '<img src=x>', options: ['one', 'two'] },
    { question: 'Q', options: ['one', '[click](https://example.com)'] },
    { question: 'Q', options: ['one', 'list[0](relative)'] },
    { question: 'Q', options: ['one', 'list[0].com'] },
    { question: 'Q', options: ['one', 'list[0]<script>'] },
    { question: 'Q', options: ['one', 'list[0]\u202e'] },
    { question: 'Q', options: ['one', 'example.com'] },
    { question: 'Q', options: ['one', 'https://example.com'] },
    { question: 'Q', options: ['one', '**two**'] },
    { question: 'Q', options: ['one', 'x'.repeat(121)] },
    { question: 'Q'.repeat(241), options: ['one', 'two'] },
    { question: 'Q', options: ['one', 'two\nthree'] },
  ])('rejects invalid payloads as non-interactive code (%j)', value => {
    const text = fence(value);
    expect(parseChoice(text)).toBeUndefined();
    const onChoice = vi.fn();
    render(<MarkdownMessage text={text} onChoice={onChoice} />);
    expect(screen.getByRole('region', { name: 'keye-choice code block' })).toBeTruthy();
    expect(screen.queryByRole('region', { name: 'Choose an answer' })).toBeNull();
    expect(onChoice).not.toHaveBeenCalled();
  });

  it('preserves ordinary code text with presentation-only token spans and copy', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    const assignment = 'const x = "hello"; // note';
    const { container } = render(<MarkdownMessage text={`\`\`\`js\n${assignment}\n\`\`\``} />);
    const region = screen.getByRole('region', { name: 'js code block' });
    expect(region.textContent).toBe(`${assignment}\n`);
    expect(region.getAttribute('data-language')).toBe('js');
    expect(screen.queryByText('js', { exact: true })).toBeNull();
    expect(container.querySelector('.code-head')?.textContent).toBe('JavaScript');
    expect(container.querySelector('.code-string')?.textContent).toBe('"hello"');
    expect(container.querySelector('.code-keyword')?.textContent).toBe('const');
    fireEvent.click(screen.getByRole('button', { name: 'Copy js code' }));
    expect(writeText).toHaveBeenCalledExactlyOnceWith(`${assignment}\n`);
    await screen.findByText('Copied', { selector: '.sr-only' });
    expect(screen.getByRole('button', { name: 'Copy js code' }).getAttribute('title')).toBe('Copied');
  });
  it('labels unlabeled code generically and reports clipboard refusal accessibly', async () => {
    const writeText = vi.fn().mockRejectedValue(new Error('Clipboard blocked'));
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    const { container } = render(<MarkdownMessage text={'```\nhello\n```'} />);
    const code = screen.getByRole('region', { name: 'Code block' });
    expect(code.textContent).toBe('hello\n');
    expect(screen.getByText('Code', { exact: true })).toBeTruthy();
    expect(container.querySelector('.code-head')?.textContent).toBe('Code');
    fireEvent.click(screen.getByRole('button', { name: 'Copy code' }));
    await screen.findByText('Copy unavailable', { selector: '.sr-only' });
    expect(screen.getByRole('button', { name: 'Copy code' }).getAttribute('title')).toBe('Copy unavailable');
    expect(writeText).toHaveBeenCalledExactlyOnceWith('hello\n');
  });
  it('preserves closed streaming code while later partial code changes', () => {
    const closed = '```python\nprint(1)\n```\n\n';
    const { rerender } = render(<StreamingMessage text={closed + '~~~js\nconst x'} />);
    const first = screen.getByRole('region', { name: 'python code block' });
    expect(first.textContent).toBe('print(1)\n');
    rerender(<StreamingMessage text={closed + '~~~js\nconst x = 2;\n~~~\nDone.'} />);
    expect(screen.getByRole('region', { name: 'python code block' })).toBe(first);
    expect(screen.getByRole('region', { name: 'js code block' }).textContent).toBe('const x = 2;\n');
    expect(screen.getByRole('button', { name: 'Copy python code' })).toHaveProperty('disabled', true);
    expect(screen.getByText('Done.')).toBeTruthy();
    rerender(<StreamingMessage text={'```python\nprint(3)\n```'} />);
    expect(screen.getByRole('region', { name: 'python code block' }).textContent).toBe('print(3)\n');
  });

  it('streams closed and unfinished fences while leaving links and choices inert until final Markdown', () => {
    const partial = '[link](https://example.invalid)\n\n' + valid + '\n\n~~~js\nconst x = 1;';
    const { container } = render(<StreamingMessage text={partial} />);
    expect(screen.queryByRole('link')).toBeNull();
    expect(screen.queryByRole('region', { name: 'Choose an answer' })).toBeNull();
    expect(screen.getByRole('region', { name: 'keye-choice code block' }).textContent).toContain('Which language?');
    expect(screen.getByRole('region', { name: 'js code block' }).textContent).toBe('const x = 1;');
    expect(container.querySelector('.code-keyword')?.textContent).toBe('const');
    expect(screen.getAllByRole('button').every(button => (button as HTMLButtonElement).disabled)).toBe(true);
  });

});
