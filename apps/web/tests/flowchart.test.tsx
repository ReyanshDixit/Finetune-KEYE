import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import MarkdownMessage from '../src/MarkdownMessage';
import { StreamingMessage } from '../src/CodeBlock';
import { parseFlow } from '../src/FlowChart';
import { App } from '../src/App';
import type { ChatTransport } from '../src/transport';

afterEach(cleanup);
const fence = (value: unknown) => `\`\`\`keye-flow\n${JSON.stringify(value)}\n\`\`\``;
const nodes = [{ id: 'start', label: 'Receive request' }, { id: 'check', label: 'Validate input' }, { id: 'stop', label: 'Stop' }, { id: 'fetch', label: 'Retrieve policy' }, { id: 'answer', label: 'Answer with evidence' }];
const edges = [{ from: 'start', to: 'check' }, { from: 'check', to: 'stop', label: 'Invalid' }, { from: 'check', to: 'fetch', label: 'Valid' }, { from: 'fetch', to: 'answer', label: 'Found evidence' }];
const valid = fence({ nodes, edges });

describe('native flowchart', () => {
  it('renders bounded directed graph with accessible equivalent and no links, scripts, code or images', () => {
    const { container } = render(<MarkdownMessage showFlows text={'## Policy flow\n\n' + valid} />);
    const figure = screen.getByRole('figure', { name: 'Flowchart' });
    const graph = within(figure).getByRole('region', { name: 'Visual flowchart' });
    expect(graph.tabIndex).toBe(0);
    expect(within(graph).getByRole('img')).toBeTruthy();
    expect(graph.querySelectorAll('rect')).toHaveLength(5);
    expect(graph.querySelectorAll('g.keye-flowchart-edge')).toHaveLength(4);
    expect(within(figure).getByRole('list', { name: 'Node labels', hidden: true }).children).toHaveLength(5);
    expect(container.querySelector('details summary')?.textContent).toBe('Diagram description');
    expect(container.querySelector('details ul')?.textContent).toContain('Validate input → Stop (Invalid)');
    expect(container.querySelector('details ul')?.textContent).toContain('Validate input → Retrieve policy (Valid)');
    expect(container.querySelector('details ul')?.textContent).toContain('Retrieve policy → Answer with evidence (Found evidence)');
    expect(container.querySelector('script, iframe, image, a, pre, foreignObject')).toBeNull();
    expect(screen.getByRole('heading', { name: 'Policy flow' })).toBeTruthy();
  });

  it('renders a cycle deterministically without unbounded traversal', () => {
    const cycle = fence({ nodes: nodes.slice(0, 2), edges: [{ from: 'start', to: 'check' }, { from: 'check', to: 'start', label: 'Retry' }] });
    const { container } = render(<MarkdownMessage showFlows text={cycle} />);
    expect(screen.getByRole('figure', { name: 'Flowchart' })).toBeTruthy();
    expect(container.querySelector('svg')?.getAttribute('height')).toMatch(/^\d+$/);
    expect(container.querySelectorAll('g.keye-flowchart-edge')).toHaveLength(2);
    expect(container.querySelector('details ul')?.textContent).toContain('Validate input → Receive request (Retry)');
  });

  it('renders a multilingual label without dropping code points', () => {
    const label = 'प्राप्त निर्देशを検証する 처리 결과';
    const chart = fence({ nodes: [{ id: 'a', label }, { id: 'b', label: 'Stop' }], edges: [{ from: 'a', to: 'b' }] });
    const { container } = render(<MarkdownMessage showFlows text={chart} />);
    expect(container.querySelectorAll('rect')).toHaveLength(2);
    expect(container.querySelector('details ol')?.textContent).toContain(label);
  });

  it('never upgrades incomplete/streaming or ordinary JSON fences into a visual graph', () => {
    const { rerender } = render(<StreamingMessage text={valid} />);
    expect(screen.queryByRole('figure', { name: 'Flowchart' })).toBeNull();
    expect(screen.getByRole('region', { name: 'keye-flow code block' })).toBeTruthy();
    rerender(<MarkdownMessage showFlows text={valid.slice(0, -3)} />);
    expect(screen.queryByRole('figure', { name: 'Flowchart' })).toBeNull();
    expect(screen.getByRole('region', { name: 'keye-flow code block' })).toBeTruthy();
    rerender(<MarkdownMessage showFlows text={valid.replace('keye-flow', 'json')} />);
    expect(screen.queryByRole('figure', { name: 'Flowchart' })).toBeNull();
    expect(screen.getByRole('region', { name: 'json code block' })).toBeTruthy();
  });


  it.each(['stop', 'length', 'error', 'aborted'] as const)('only renders a native graph after a successful live finish (%s)', async terminal => {
    const transport: ChatTransport = {
      label: 'Flowchart fixture',
      async *stream(_messages, signal) {
        yield { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'fixture' } };
        yield { event: 'message.delta', data: { message_id: 'm', delta: valid } };
        if (terminal === 'aborted') {
          if (!signal.aborted) await new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true }));
          return;
        }
        if (terminal === 'error') yield { event: 'error', data: { code: 'fixture', message: 'Fixture failure', retryable: true } };
        else yield { event: 'message.completed', data: { message_id: 'm', finish_reason: terminal } };
      },
    };
    render(<App transport={transport} />);
    fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Draw a flowchart' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    if (terminal === 'stop') {
      expect(await screen.findByRole('figure', { name: 'Flowchart' })).toBeTruthy();
    } else {
      if (terminal === 'aborted') {
        await screen.findByRole('region', { name: 'keye-flow code block' });
        fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
        await screen.findByText('Stopped');
      } else if (terminal === 'length') await screen.findByText('Response cut off');
      else await screen.findByRole('alert');
      expect(await screen.findByRole('region', { name: 'keye-flow code block' })).toBeTruthy();
      expect(screen.queryByRole('figure', { name: 'Flowchart' })).toBeNull();
    }
  });

  it('preserves a neighboring choice card and code block', () => {
    render(<MarkdownMessage showFlows text={valid + '\n\n```keye-choice\n{"question":"Next?","options":["RAG","Fine-tuning"]}\n```\n\n```python\nprint(42)\n```'} showChoices />);
    expect(screen.getByRole('figure', { name: 'Flowchart' })).toBeTruthy();
    expect(screen.getByRole('region', { name: 'Choose an answer' })).toBeTruthy();
    expect(screen.getByRole('region', { name: 'python code block' }).textContent).toBe('print(42)\n');
  });

  it.each([
    { nodes: [], edges },
    { nodes: Array.from({ length: 13 }, (_, i) => ({ id: 'a' + i, label: 'Node' })), edges },
    { nodes, edges: Array.from({ length: 25 }, () => edges[0]) },
    { nodes, edges: [] },
    { nodes: [...nodes, nodes[0]], edges },
    { nodes: [{ id: 'bad id', label: 'Bad id' }, ...nodes], edges },
    { nodes: [{ id: 'a', label: '<script>bad</script>' }, ...nodes], edges },
    { nodes: [{ id: 'a', label: 'https://example.com' }, ...nodes], edges },
    { nodes: [{ id: 'a', label: 'bad\u202E' }, ...nodes], edges },
    { nodes: [{ id: 'a', label: 'bad\nline' }, ...nodes], edges },
    { nodes: [{ id: 'a', label: 'x'.repeat(73) }, ...nodes], edges },
    { nodes: [{ id: 'a', label: 'text', href: 'https://example.com' }, ...nodes], edges },
    { nodes, edges: [...edges, { from: 'missing', to: 'start' }] },
    { nodes, edges: [...edges, { from: 'start', to: 'start' }] },
    { nodes, edges: [...edges, edges[0]] },
    { nodes, edges: [...edges, { from: 'start', to: 'stop', label: 'x'.repeat(31) }] },
    { nodes, edges: [...edges, { from: 'start', to: 'stop', label: null }] },
    { nodes, edges: [...edges, { from: 'start', to: 'stop', onclick: 'open' }] },
    { nodes, edges, script: 'alert(1)' },
  ])('keeps malformed and over-limit objects as code (%j)', value => {
    const text = fence(value);
    expect(parseFlow(text)).toBeUndefined();
    render(<MarkdownMessage showFlows text={text} />);
    expect(screen.queryByRole('figure', { name: 'Flowchart' })).toBeNull();
    expect(screen.getByRole('region', { name: 'keye-flow code block' })).toBeTruthy();
  });

  it('rejects oversized input and malformed JSON before rendering', () => {
    expect(parseFlow(valid + ' '.repeat(6144))).toBeUndefined();
    expect(parseFlow('```keye-flow\n{\n```')).toBeUndefined();
  });
});
