import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import MarkdownMessage from '../src/MarkdownMessage';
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
    expect(onChoice).toHaveBeenCalledExactlyOnceWith('Rust');
    expect(within(card).getByRole('button', { name: 'B. Rust' }).getAttribute('aria-pressed')).toBe('true');
    expect(within(card).getByRole('status').textContent).toContain('Review your draft');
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
    expect(onChoice).toHaveBeenCalledExactlyOnceWith('Kotlin');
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
    expect(screen.getByRole('region', { name: 'js code block' }).textContent).toBe(`${assignment}\n`);
    expect(container.querySelector('.code-string')?.textContent).toBe('"hello"');
    expect(container.querySelector('.code-keyword')?.textContent).toBe('const');
    fireEvent.click(screen.getByRole('button', { name: 'Copy js code' }));
    expect(writeText).toHaveBeenCalledExactlyOnceWith(`${assignment}\n`);
    await screen.findByText('Copied', { selector: 'button' });
  });
});
