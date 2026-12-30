import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '../src/App';
import { createMockTransport, type ChatTransport, type ChatMessage } from '../src/transport';
import type { Scenario } from '../src/stream';

afterEach(cleanup);
const composer = () => screen.getByRole('textbox', { name: 'Message' });
function send(text: string) { fireEvent.change(composer(), { target: { value: text } }); fireEvent.click(screen.getByRole('button', { name: 'Send' })); }
let selected: Scenario = 'success';
function scenario(value: Scenario) { selected = value; }
function renderMock() { selected = 'success'; return render(<App transport={createMockTransport(() => selected)} />); }

it('shows accessible empty state, sends with focus, displays code and usage', async () => {
  renderMock(); expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy(); expect(screen.queryByText('Model One · 0.1')).toBeNull();
  send('Explain code'); expect(document.activeElement).toBe(composer());
  await screen.findByText('Complete', {}, { timeout: 3000 }); expect(screen.getByText('12 input · 8 output')).toBeTruthy();
  const writeText = vi.fn().mockResolvedValue(undefined); Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  fireEvent.click(await screen.findByRole('button', { name: 'Copy python code' })); await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining('print(42)')));
  expect(screen.queryByText('Adapter: not provided')).toBeNull();
});

it('preserves partial response, retries without duplicate bubbles, and edits the last prompt', async () => {
  renderMock(); scenario('partial'); send('First request'); await screen.findByText('Response cut off', {}, { timeout: 2500 }); expect(screen.getByText('Partial response')).toBeTruthy();
  scenario('success'); fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await screen.findByText('Complete', {}, { timeout: 3000 });
  expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(1); expect(screen.getAllByRole('article', { name: 'Rey message' })).toHaveLength(1); expect(screen.queryByText('Partial response')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Edit last' })); expect((composer() as HTMLTextAreaElement).value).toBe('First request'); fireEvent.change(composer(), { target: { value: 'Revised request' } }); fireEvent.keyDown(composer(), { key: 'Enter' }); await screen.findByText('Complete', {}, { timeout: 3000 }); expect(within(screen.getByRole('article', { name: 'You message' })).getByText('Revised request')).toBeTruthy(); expect(screen.queryByText('First request')).toBeNull();
});

it('stops via Escape, shows errors, and creates a new conversation by keyboard', async () => {
  renderMock(); send('Stop me'); await screen.findByText('Streaming'); fireEvent.keyDown(composer(), { key: 'Escape' }); await screen.findByText('Stopped');
  scenario('error'); fireEvent.click(screen.getByRole('button', { name: 'Retry' })); await screen.findByRole('alert', {}, { timeout: 2500 }); expect(screen.getByRole('alert').textContent).toContain('Mock stream interrupted');
  fireEvent.keyDown(composer(), { key: 'n', ctrlKey: true, altKey: true }); expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy(); expect(document.activeElement).toBe(composer());
});


it('shows Keye 0.1 and searches local sessions without changing the active contract', async () => {
  renderMock(); expect(screen.getAllByText('Keye 0.1')).toHaveLength(2); expect(screen.getByLabelText('Model Keye 0.1')).toBeTruthy();
  send('Searchable weather topic'); await screen.findByText('Complete', {}, { timeout: 3000 });
  expect(within(screen.getByRole('article', { name: 'You message' })).queryByText('You', { exact: true })).toBeNull();
  expect(within(screen.getByRole('article', { name: 'Rey message' })).queryByText('Rey', { exact: true })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Home' }));
  fireEvent.click(screen.getByRole('button', { name: 'Search sessions' }));
  const search = screen.getByRole('textbox', { name: 'Search sessions' });
  expect(document.activeElement).toBe(search);
  fireEvent.change(search, { target: { value: 'weather' } });
  const list = screen.getByRole('navigation', { name: 'Conversation list' });
  expect(within(list).queryByRole('button', { name: 'New conversation' })).toBeNull();
  fireEvent.click(within(list).getByRole('button', { name: 'Searchable weather topic' }));
  expect(screen.getByRole('article', { name: 'You message' })).toBeTruthy();
});

it('copies an answer, renames a session and deletes the last session safely', async () => {
  const copy = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: copy } });
  renderMock();
  send('alpha');
  fireEvent.click(await screen.findByRole('button', { name: 'Copy answer' }, { timeout: 3000 }));
  await waitFor(() => expect(copy).toHaveBeenCalledWith(expect.stringContaining('print(42)')));
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
  try {
    fireEvent.click(screen.getByText('Rename session'));
    const name = screen.getByRole('textbox', { name: 'Session name' });
    expect(document.activeElement).toBe(name);
    fireEvent.change(name, { target: { value: 'renamed' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save session name' }));
    expect(screen.getByRole('heading', { name: 'renamed' })).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByLabelText('History settings'));
    fireEvent.click(screen.getByText('Delete session'));
    expect(screen.queryByText('renamed')).toBeNull();
    expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy();
  } finally { confirm.mockRestore(); }
});


it('opens compact composer tools, defaults to automatic web, and dismisses on toggle, Escape or outside click', () => {
  renderMock();
  const button = screen.getByRole('button', { name: 'Composer tools' });
  expect(button.getAttribute('aria-expanded')).toBe('false');
  expect(screen.queryByRole('button', { name: 'Web search' })).toBeNull();
  fireEvent.change(composer(), { target: { value: 'Draft' } });
  fireEvent.click(button);
  let mode = screen.getByRole('button', { name: 'Web search' });
  expect(document.activeElement).toBe(mode);
  expect(mode.textContent).toContain('Web search on');
  expect(mode.getAttribute('aria-pressed')).toBe('true');
  fireEvent.click(mode);
  expect(button.getAttribute('aria-expanded')).toBe('false');
  expect(document.activeElement).toBe(button);
  fireEvent.click(button);
  mode = screen.getByRole('button', { name: 'Web search' });
  expect(mode.textContent).toContain('Web search off');
  expect(mode.getAttribute('aria-pressed')).toBe('false');
  fireEvent.keyDown(mode, { key: 'Escape' });
  expect(button.getAttribute('aria-expanded')).toBe('false');
  expect(document.activeElement).toBe(button);
  fireEvent.click(button);
  fireEvent.pointerDown(composer());
  expect(button.getAttribute('aria-expanded')).toBe('false');
  expect((composer() as HTMLTextAreaElement).value).toBe('Draft');
  fireEvent.click(button);
  fireEvent.click(screen.getByRole('button', { name: 'Web search' }));
  expect(button.getAttribute('aria-expanded')).toBe('false');
  fireEvent.click(button);
  expect(screen.getByRole('button', { name: 'Web search' }).textContent).toContain('Web search on');
  expect(screen.queryByRole('button', { name: 'Attach text file' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Describe image' })).toBeNull();
});

it('shows decorative waiting dots only until response text arrives and closes the plus panel on send', async () => {
  const { container } = renderMock();
  fireEvent.click(screen.getByRole('button', { name: 'Composer tools' }));
  send('Waiting indicator');
  expect(screen.getByRole('button', { name: 'Composer tools' }).getAttribute('aria-expanded')).toBe('false');
  expect(container.querySelector('.loading-dots')?.getAttribute('aria-hidden')).toBe('true');
  expect(container.querySelectorAll('.loading-dots i')).toHaveLength(3);
  expect(container.querySelector('.cursor')).toBeNull();
  await screen.findByText('Complete', {}, { timeout: 3000 });
  expect(container.querySelector('.loading-dots')).toBeNull();
  expect(container.querySelector('.cursor')).toBeNull();
});


const poll = '```keye-choice\n{"question":"Which language?","options":["Python","Rust","Go"]}\n```';
function choiceTransport(gate: Promise<void> = Promise.resolve()) {
  const stream = vi.fn(async function* (request: readonly ChatMessage[]) {
    yield { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'choice-fixture' } } as const;
    if (request.length > 1) await gate;
    yield { event: 'message.delta', data: { message_id: 'm', delta: request.length === 1 ? poll : 'Acknowledged' } } as const;
    yield { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } } as const;
  });
  return { label: 'Choice fixture', stream } satisfies ChatTransport;
}

it('auto-sends one selected option, preserves unrelated draft, and keeps the selected card during and after streaming', async () => {
  let finish!: () => void;
  const gate = new Promise<void>(resolve => { finish = resolve; });
  const transport = choiceTransport(gate);
  render(<App transport={transport} />);
  send('Ask for a choice');
  await screen.findByRole('button', { name: 'B. Rust' });
  fireEvent.change(composer(), { target: { value: 'Keep my draft' } });
  const choice = screen.getByRole('button', { name: 'B. Rust' });
  fireEvent.click(choice);
  fireEvent.click(choice);
  try {
    const card = screen.getByRole('region', { name: 'Choose an answer' });
    expect(within(card).getByRole('button', { name: 'B. Rust' }).getAttribute('aria-pressed')).toBe('true');
    expect(within(card).getAllByRole('button').every(button => (button as HTMLButtonElement).disabled)).toBe(true);
    expect(screen.queryByRole('region', { name: 'keye-choice code block' })).toBeNull();
    expect(transport.stream).toHaveBeenCalledTimes(2);
    expect(transport.stream.mock.calls[1]?.[0].at(-1)).toEqual({ role: 'user', content: 'Rust' });
    expect((composer() as HTMLTextAreaElement).value).toBe('Keep my draft');
    expect(screen.getAllByRole('article', { name: 'You message' })).toHaveLength(2);
    expect(document.activeElement).toBe(composer());
  } finally { finish(); }
  await screen.findByText('Acknowledged');
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull());
  expect(screen.getByRole('button', { name: 'B. Rust' }).getAttribute('aria-pressed')).toBe('true');
  expect(screen.getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', true);
  expect(screen.queryByRole('region', { name: 'keye-choice code block' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Edit last' }));
  expect(screen.getByRole('region', { name: 'Choose an answer' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', true);
  fireEvent.change(composer(), { target: { value: 'Go instead' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull());
  expect(screen.getByRole('button', { name: 'B. Rust' }).getAttribute('aria-pressed')).toBe('false');
  expect(screen.getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', true);
});

it('leaves a custom poll response editable in the draft without auto-sending it', async () => {
  const transport = choiceTransport();
  render(<App transport={transport} />);
  send('Ask for a choice');
  await screen.findByRole('button', { name: 'B. Rust' });
  fireEvent.change(composer(), { target: { value: 'Keep my draft' } });
  fireEvent.click(screen.getByRole('button', { name: 'Write my own answer' }));
  fireEvent.change(screen.getByRole('textbox', { name: 'Custom answer' }), { target: { value: 'Kotlin' } });
  fireEvent.click(screen.getByRole('button', { name: 'Use answer' }));
  expect((composer() as HTMLTextAreaElement).value).toBe('Keep my draft\nKotlin');
  expect(document.activeElement).toBe(composer());
  expect(transport.stream).toHaveBeenCalledTimes(1);
  expect(screen.getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', false);
});

it('keeps an unselected historic poll disabled while another conversation streams', async () => {
  let finish!: () => void;
  const gate = new Promise<void>(resolve => { finish = resolve; });
  const stream = vi.fn(async function* (request: readonly ChatMessage[]) {
    yield { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'choice-fixture' } } as const;
    if (request.at(-1)?.content === 'Hold response') await gate;
    yield { event: 'message.delta', data: { message_id: 'm', delta: poll } } as const;
    yield { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } } as const;
  });
  render(<App transport={{ label: 'Choice fixture', stream }} />);
  send('First poll');
  await screen.findByRole('button', { name: 'B. Rust' });
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  send('Hold response');
  fireEvent.click(screen.getByRole('button', { name: 'First poll' }));
  try {
    const card = screen.getByRole('region', { name: 'Choose an answer' });
    expect(within(card).getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', true);
    expect(screen.queryByRole('region', { name: 'keye-choice code block' })).toBeNull();
    fireEvent.click(within(card).getByRole('button', { name: 'B. Rust' }));
    expect(stream).toHaveBeenCalledTimes(2);
  } finally { finish(); }
  await waitFor(() => expect(screen.getByRole('button', { name: 'B. Rust' })).toHaveProperty('disabled', false));
});

it('keeps the selected option after explicitly saved history reload without sending again', async () => {
  const key = 'rey.chat.history.v1';
  localStorage.removeItem(key);
  const transport = choiceTransport();
  try {
    const view = render(<App transport={transport} />);
    send('Ask for a choice');
    fireEvent.click(await screen.findByRole('button', { name: 'B. Rust' }));
    await screen.findByText('Acknowledged');
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull());
    fireEvent.click(screen.getByLabelText('History settings'));
    fireEvent.click(screen.getByRole('button', { name: 'Save chats locally' }));
    await waitFor(() => expect(localStorage.getItem(key)).toContain('"choiceSelection":{"offset":0,"answer":"Rust"}'));
    view.unmount();
    render(<App transport={transport} />);
    const button = await screen.findByRole('button', { name: 'B. Rust' });
    expect(button.getAttribute('aria-pressed')).toBe('true');
    expect(button).toHaveProperty('disabled', true);
    expect(transport.stream).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole('region', { name: 'keye-choice code block' })).toBeNull();
  } finally { localStorage.removeItem(key); }
});


it('omits only blank placeholder sessions while keeping an unsent draft reachable', () => {
  renderMock();
  const list = screen.getByRole('navigation', { name: 'Conversation list' });
  expect(within(list).queryByRole('button', { name: 'New conversation' })).toBeNull();
  fireEvent.change(composer(), { target: { value: 'Draft remains reachable' } });
  expect(within(list).getByRole('button', { name: 'New conversation' })).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  expect(within(list).getAllByRole('button', { name: 'New conversation' })).toHaveLength(1);
  fireEvent.click(within(list).getByRole('button', { name: 'New conversation' }));
  expect((composer() as HTMLTextAreaElement).value).toBe('Draft remains reachable');
});


it('renders a partial fenced code box before completion with language header and inactive copy', async () => {
  let finish!: () => void;
  const gate = new Promise<void>(resolve => { finish = resolve; });
  const stream = vi.fn(async function* () {
    yield { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'stream-fixture' } } as const;
    yield { event: 'message.delta', data: { message_id: 'm', delta: 'Here is a snippet.\n\n```python\nprint("hello")' } } as const;
    await gate;
    yield { event: 'message.delta', data: { message_id: 'm', delta: '\n```\nDone.' } } as const;
    yield { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } } as const;
  });
  const transport: ChatTransport = { label: 'Streaming code fixture', stream };
  const { container } = render(<App transport={transport} />);
  send('Show code while streaming');
  try {
    const region = await screen.findByRole('region', { name: 'python code block' });
    expect(region.textContent).toBe('print("hello")');
    expect(screen.getByText('Here is a snippet.')).toBeTruthy();
    expect(screen.queryByText('python', { exact: true })).toBeNull();
    expect(container.querySelector('.code-head')?.textContent).toBe('Python');
    expect((screen.getByRole('button', { name: 'Copy python code' }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.queryByText('Complete')).toBeNull();
  } finally { finish(); }
  await screen.findByText('Complete');
  await waitFor(() => expect((screen.getByRole('button', { name: 'Copy python code' }) as HTMLButtonElement).disabled).toBe(false));
  expect(screen.getByRole('region', { name: 'python code block' }).textContent).toBe('print("hello")\n');
});

it('renames an inactive conversation in its sidebar row without switching, and cancels safely', async () => {
  renderMock(); send('Original title'); await screen.findByText('Complete', {}, { timeout: 3000 });
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  fireEvent.change(composer(), { target: { value: 'Preserve this draft' } });
  const rename = screen.getByRole('button', { name: 'Rename Original title' });
  fireEvent.click(rename);
  const name = screen.getByRole('textbox', { name: 'Session name' });
  expect(document.activeElement).toBe(name); expect((name as HTMLInputElement).value).toBe('Original title');
  fireEvent.change(name, { target: { value: '   ' } });
  expect(screen.getByRole('button', { name: 'Save session name' })).toHaveProperty('disabled', true);
  fireEvent.change(name, { target: { value: 'Not saved' } });
  fireEvent.keyDown(name, { key: 'Escape' });
  expect(document.activeElement).toBe(rename);
  expect(screen.getByRole('button', { name: 'Original title' })).toBeTruthy();
  fireEvent.click(rename); fireEvent.change(screen.getByRole('textbox', { name: 'Session name' }), { target: { value: 'Renamed in place' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save session name' }));
  expect(screen.getByRole('button', { name: 'Renamed in place' })).toBeTruthy();
  expect((composer() as HTMLTextAreaElement).value).toBe('Preserve this draft');
  expect(screen.getByRole('heading', { name: /^Good (morning|afternoon|evening)$/ })).toBeTruthy();
});

it('uses a circular running indicator with accessible state and clears it on stop', async () => {
  const { container } = render(<App transport={createMockTransport('success', 120)} />);
  send('Working now');
  expect(container.querySelector('.conversation-running')?.getAttribute('aria-hidden')).toBe('true');
  expect(screen.getByRole('button', { name: /Working now.*Response running/ })).toBeTruthy();
  expect(container.querySelector('.conversation-running')?.textContent).toBe('');
  fireEvent.click(screen.getByRole('button', { name: 'Stop' })); await screen.findByText('Stopped');
  expect(container.querySelector('.conversation-running')).toBeNull();
  expect(screen.getByRole('button', { name: 'Working now' })).toBeTruthy();
});

it('renders a GitHub repository tree header from explicit current-user intent without changing the model response', async () => {
  const tree = 'project/\n├── src/\n└── README.md\n';
  const reply = '```text\n' + tree + '```';
  const stream = vi.fn(async function* () {
    yield { event: 'message.start', data: { request_id: 'r', message_id: 'm', role: 'assistant', model: 'fixture' } } as const;
    yield { event: 'message.delta', data: { message_id: 'm', delta: reply } } as const;
    yield { event: 'message.completed', data: { message_id: 'm', finish_reason: 'stop' } } as const;
  });
  const { container } = render(<App transport={{ label: 'Repo tree fixture', stream }} />);
  send('Send me a GitHub repo structure for a Python project.');
  const region = await screen.findByRole('region', { name: 'text code block' });
  await waitFor(() => expect(container.querySelector('.code-head')?.textContent).toBe('GitHub repository'));
  expect(region.textContent).toBe(tree);
  expect(container.querySelector('.code-head img')?.getAttribute('src')).toBe('/icons/lang-github.svg');
  fireEvent.click(screen.getByRole('button', { name: 'New session' }));
  send('Show me a tree in plain text.');
  await screen.findByRole('region', { name: 'text code block' });
  await waitFor(() => expect(container.querySelector('.code-head')?.textContent).toBe('Plain text'));
});
