# Chat UI

The web client renders only the versioned [chat stream contract](../../contracts/chat-stream.schema.json). See [handoff](HANDOFF.md) for review history and evidence.

## Visual system

The chat uses a Google Sans-first stack (`"Google Sans", "Google Sans Text", "Product Sans", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`). No licensed self-hosted Google Sans regular/medium WOFF2 or accompanying license was found in the repository or the checked local font directories. The stack resolves to an installed font or system fallback; no third-party font request is made.

Neutral white and off-white surfaces, one-pixel borders, compact sentence-case headings, right-aligned user messages and left-aligned assistant messages preserve the existing lifecycle and keyboard behavior. Model One · 0.1 is the workspace product label; the confirmed wire model identifier remains available in its tooltip. The adapter is not inferred.

The final Markdown renderer supports complete pipe-delimited tables with header separators (including escaped pipes and inline cell Markdown). Tables are keyboard-scrollable and bounded by the transcript; malformed or ambiguous table syntax stays ordinary Markdown. Explicit HTTP(S) Markdown source links with a numeric or `Source:` label use title-and-URL chips. The current runtime can append a textual `Sources: URL (retrieved ISO-time)` suffix; the renderer recognizes a complete suffix and uses the hostname when no title was supplied. No source fields, page titles or citations are invented; the current contract does not have structured citations.

Visual evidence and verification: [Phase 1 visual refresh](../../reports/ui/google-sans-chat.md).

## Model One runtime integration

From the repository root run `MODEL_ONE_BACKEND=fake python3 -m api` for the deterministic offline mode, or use the documented local Ollama backend with an already installed model tag (see [runtime docs](../runtime/model-one.md)); from `apps/web` run `npm run dev -- --port 4176 --strictPort`. The local UI is http://127.0.0.1:4176/ and uses same-origin `POST /v1/chat/stream` proxied to 127.0.0.1:8091. The default transport never silently falls back to a simulation. The transport interface preserves the mock adapter for tests.

The optional tool event only carries `name` and `state`. For the runtime's observed `started` / `completed` states, `retrieval`, `web_search`, and `web_fetch` display quiet reading/searching activity. Concurrent known tools are tracked separately; terminal, aborted and interrupted streams clear them. The polite live region announces lifecycle and activity changes, not individual tokens. Terminal frames release the HTTP reader; retry restarts the same turn with a fresh request because v1 has no resume cursor. The client times out after 120 seconds of no received bytes (including waiting for response headers), preserving partial text and enabling retry. User Stop remains distinct. Partial text is preserved until the user retries.

At the initial baseline the runtime buffered the complete response before writing SSE (#60), so progressive tool/error screenshot states were captured through a separate explicit development mode (`npm run dev -- --mode fixture --port 4177 --strictPort`), which proxies to port 8092 and is labelled fixture preview. The browser evidence harness starts and stops its own fixture endpoint. The actual runtime was tested in its documented offline mode and rendered source chips. After the runtime update merged, the same UI was verified streaming and completing real local Ollama output, without a model download or training. See [Phase 2 report](../../reports/ui/model-one-integration.md).

## Local chat history

Chats and drafts are session-only by default. Save chats locally is an explicit opt-in to browser-local, unencrypted storage (bounded to two million serialized characters); it restores conversation and draft state after reload, and in-progress messages become partial rather than triggering a new request. Turning it off removes only the saved chat key. Failed writes preserve the current in-memory chat and display an error; an observed external tab change disables stale saves rather than replacing that snapshot. Use a trusted device. No server history or automatic synchronization is introduced.

## Streaming UX

| State | What the user sees |
| --- | --- |
| Empty | A prompt invitation and a code-example shortcut; the runtime is experimental. |
| Loading | Preparing response, a skeleton, and Stop. |
| Streaming | Frame-batched, pre-wrapped plain text and a cursor; the transcript stays pinned only when already near the bottom. |
| Complete | Final Markdown and labelled, keyboard-scrollable code blocks with Copy; compact usage pill when the usage event is received. |
| Error | Visible error and a retry action only when eligible; edit remains available. |
| Aborted | Stopped, received text preserved; Retry starts fresh. |
| Partial | Response cut off, received text preserved; Retry starts fresh rather than duplicating content. |

The lazy Markdown formatter is warmed after sending, not on initial startup. If loading it fails, received text remains readable. Raw HTML and external Markdown images are not rendered. The status region is atomic and polite; it announces lifecycle transitions, not individual deltas. Bubbles indicate busy state without making the full transcript a live region. Code uses `lang="zxx"` for nonlinguistic content and a descriptive language label/class for the programming language.

## Keyboard and motion

- Tab / Shift+Tab: navigate the skip link, conversation list, transcript, code controls and composer. The transcript and code blocks can be scrolled with the keyboard.
- In a long chat, Show all messages exposes the entire transcript, starting at the beginning. Jump to latest deliberately anchors and focuses the transcript. Switching chats restores the previous reading position.
- Enter: send (unless composing with an input method); Shift+Enter: insert a line break.
- Escape: stop an active response. Focus returns to the composer if Stop had focus.
- Ctrl+Alt+N / Cmd+Alt+N: new conversation.
- Enter on the skip link: focus the composer. The composer also retains focus after send.

CSS tokens in [styles.css](../../apps/web/src/styles.css): `--motion-fast: 160ms`, `--motion-enter: 280ms`, `--motion-pulse: 1200ms`, `--motion-cursor: 800ms`, `--spring-ease: cubic-bezier(.2,.8,.2,1.18)`. Transitions and keyframes animate transform/opacity only. The reduced-motion media query suppresses animation and transition; states and focus remain visible. Focus uses a 3px outline, with a contrasting light outline over dark code surfaces.

## Measured performance and accessibility

Same Mac, macOS 26.7.3, Brave 159.1.101.68 headless, Node v24.21.0, 1200 × 780, reduced motion enabled, cold cache, loopback fake SSE server. Three runs per build; 13,857 characters, 139 deltas at 12ms spacing, 75 Python fences. Baseline commit `4af76fe5bc7b28f98c9a55599c5b05fbd879c99e`.

| Metric | Before | After |
| --- | ---: | ---: |
| Initial JS, bytes | 394,246 | 279,455 |
| Initial JS, gzip bytes | 119,039 | 85,766 |
| Total JS, bytes | 394,246 | 397,120 |
| Total JS, gzip bytes | 119,039 | 120,715 |
| CSS, bytes (gzip) | 7,010 (2,293) | 7,687 (2,467) |
| Median interaction-ready proxy | 95.0 ms | 92.4 ms |
| Median Enter-to-final formatting | 1,844.8 ms | 1,874.6 ms |
| p95 rAF interval, median of runs | 16.7 ms | 16.7 ms |
| Estimated missed frames (three runs) | 1 / 328 samples | 4 / 328 samples |
| Median live-region mutation records | 7,595 | 3 |
| Dark code Copy focus contrast | 2.27:1 | 8.25:1 |

Initial JS decreased 29.1% (gzip 28.0%); total JS increased 0.73% because the formatter is deferred. Interaction-ready is navigation to accepted composer input and enabled Send, not Lighthouse TTI; the 2.6ms difference is within likely run-to-run noise. Final formatting was 29.8ms slower. Frame samples use requestAnimationFrame intervals, gaps >25ms and estimated missed frames from a 16.667ms reference; they are not compositor telemetry. The small frame sample does not show an improvement. No more speculative tuning is justified. Mutation records measure DOM changes, not spoken announcements.

The browser audit verified keyboard control order, 3px visible focus, skip-link activation, code labels/language, scrollable regions, reduced motion, no page errors, and at most six status mutations per run. This is not exhaustive WCAG or manual screen-reader certification.

Raw evidence: [before](evidence/phase3-before.json), [after](evidence/phase3-after.json), [browser harness](evidence/phase3-browser.cjs), [keyboard-focused screenshot](evidence/phase3-accessibility.png). The browser harness uses Node's built-in HTTP server and WebSocket, Vite preview, and the installed Brave browser. To reproduce in separate scratch checkouts, place each version under `$BASE/repo`, run `npm ci --ignore-scripts --no-fund` and `npm run build` in `$BASE/repo/apps/web`, copy the harness to `$BASE/chat-browser.cjs`, and run `node "$BASE/chat-browser.cjs" "$BASE" before` on the baseline and the same command with `after` on the new version. Ports 4174 and 8091 must be free.

## Known limitations

- The long chat defaults to a virtualized window after 20 messages and offers an opt-in full transcript; manual assistive-technology navigation and broader device profiling are tracked in [#66](https://github.com/ReyanshDixit/assistant-finetune/issues/66).
- Baseline runtime frame buffering and whitespace loss are tracked separately in [#60](https://github.com/ReyanshDixit/assistant-finetune/issues/60). The benchmark uses fake SSE; no inference latency or model-quality claim is made.
- The adapter identity is not declared in the contract; the UI displays “not provided” rather than guessing.
- Markdown formatting occurs at the terminal state. A failed lazy chunk leaves the plain-text response available.

- The runtime cache-hit path can omit a source suffix even when retrieval tokens are present; tracked in [#74](https://github.com/ReyanshDixit/assistant-finetune/issues/74). The UI will not invent absent citations.
