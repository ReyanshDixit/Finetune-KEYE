# Chat workspace (Phase 1)

I implemented a mock-only chat surface against the merged chat-stream v1 and usage contracts. I have not connected a production runtime or model.

## Development

```sh
cd apps/web
npm ci
npm run typecheck
npm run lint
npm test
npm run build
npm run dev
```

`lint` runs the compiler's unused-variable/parameter checks; there is no separate ESLint configuration. The package and generated lockfile are scoped to `apps/web/`. The browser UI replays the checked-in `.sse` fixtures using a cancellable delay and SSE decoder, so it neither sends user prompts to a service nor calls a model. Use the **Mock scenario** selector for success, error, and interrupted EOF. The existing Python loopback fixture server and its contract tests remain independent.

## Interaction and boundaries

- Conversations are in memory. Enter sends, Shift+Enter adds a line, Esc stops, and Ctrl/Command+Alt+N starts a new conversation. Focus returns to the composer after send, edit, and new chat.
- Empty, preparing, streaming, complete, error, stopped and incomplete states have visible labels. Assistant streaming content uses a polite live region. Code blocks have explicit copy controls; raw HTML and remote Markdown images are disabled.
- Deltas accumulate in an animation-frame queue. Terminal events flush pending text. Lists larger than 20 messages use measured dynamic-height virtualization; shorter lists render directly for accessibility. Bottom anchoring follows only while pinned; a reader scrolling upward is not pulled back during generation.
- Abort preserves partial text. Retry/reconnect restarts the same logical assistant slot without appending a duplicate prompt or response. The contract lacks replay offsets, so mid-stream resume is not claimed. Edit last replaces the final prompt and response rather than duplicating them.
- Model comes from `message.start`; usage from `message.usage`. UNKNOWN: adapter identity is not declared in chat-stream v1, so the badge says “not provided.” No invented stream fields. Optional tool status is validated and does not grant tools.
- Animation uses opacity and transform only, including an overshooting spring-like entrance, loading skeletons and a streaming cursor. Reduced-motion preferences disable all transitions and animations.

## Verification

The frontend tests exercise the actual decoder with arbitrary chunks, rejected fields, usage bounds, frame batching, abort, partial/error/retry/edit, keyboard focus, copy controls, and virtualization with simulated element geometry. The DOM test is not a real browser accessibility audit. A production browser screenshot and real-layout smoke remain unverified: the attached browser could not connect to the local Vite port; the installed Chromium wrapper resolved to a missing binary, and the official headless-shell download failed. No screenshot is presented as evidence. Phase 2 requires a verified runtime PR and separate real browser E2E evidence.

Run the existing contract tests with the pinned `jsonschema==4.25.1` dependency:

```sh
python3 -m unittest discover -s apps/web/e2e -p 'test_chat_stream_contract.py' -v
```
