# Model One runtime integration — Phase 2

Baseline: `74da9b070e655e36ad1c2f40f51869234b283d91` (merged #70). I kept the v1 contract and usage schema unchanged, retained the default same-origin runtime transport and mock adapter, and added tool lifecycle, source chips and terminal reader release. No runtime, dependency, lockfile or workflow changes.

## Integration and scope

- Default `POST /v1/chat/stream` proxies to the documented loopback API. `python3 -m api` started successfully; `GET /healthz` reported `{"status":"ok","mode":"fake"}` and `GET /v1/models` identified selectable `model-one`. The UI used the actual API, not a live inference provider.
- The decoder consumes only the six declared event types. Known `retrieval`, `web_search`, `web_fetch` with `started` / `completed` are rendered as quiet activity, including overlap and lifecycle cleanup. Undeclared payload fields remain ignored with one warning; tool names not recognized by the UI do not produce invented messages.
- Explicit Markdown source links have title and URL. For the actual runtime's textual `Sources: URL (retrieved ISO-time)` suffix, a complete valid suffix forms compact link chips; URL hostname is the label when an actual title is absent. The tokenizer can omit whitespace at frame boundaries, so the suffix recognizer tolerates only the observed missing separators in that presentation. Raw text and history are not rewritten. Incomplete or unsafe suffixes remain plain text. No page fetch, new event, or source metadata is invented.
- The client releases the stream reader after a terminal event and ignores trailing frames. Abort and cutoff preserve received text; Retry starts a fresh request in the same turn without duplicate bubbles or text. Non-retryable errors retain Edit last. There is no v1 resume cursor and no claim of server-side cancellation.

## Exact verification

Baseline from `apps/web`: `npm ci --ignore-scripts --no-fund --cache /tmp/rey-phase3.k1fh0b/npm-cache`, `npm run typecheck`, `npm run test`, `npm run build` exit 0 (19 tests / six files).

Candidate:

| Command | Exit | Result |
| --- | ---: | --- |
| `npm run typecheck` | 0 | Passed |
| `npm run test` | 0 | 23 tests / six files |
| `npm run test -- tests/runtime.e2e.test.jsx` | 0 | Seven HTTP e2e tests |
| `npm run build` | 0 | Production assets |
| `npm run lint` | 0 | Passed |
| `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s apps/web/e2e -p 'test_chat_stream_contract.py' -v` (root) | 0 | Five contract tests |
| `python3 -m api` (root, with PYTHONDONTWRITEBYTECODE=1) | Running | Actual offline endpoint :8091 |
| `npm run dev -- --port 4176 --strictPort` | Running | Real API UI |
| `npm run dev -- --mode fixture --port 4177 --strictPort` | Running during evidence | Explicit fixture UI using :8092 |
| `node apps/web/e2e/integration-preview.cjs "$PWD" http://127.0.0.1:4177/ http://127.0.0.1:4176/` (root) | 0 | Seven real browser captures and assertions |
| `git diff --check` | 0 | No whitespace errors |

The first candidate test run exited 1 for two accessible-link-name assertions (title and URL concatenated). I gave each chip an explicit accessible label and reran all checks. The first browser run exited 1 when the chosen prompt did not trigger the runtime's freshness planner. I repeated it using a unique current-information query and captured all states. The actual contract probe used Python urllib, the installed jsonschema validator and the sibling usage schema registry; all first-response/cache-hit events validated (13 and 10 frames). See the recorded frames below. No new dependency was added.

## Timestamped evidence (2026-12-24 13:38:11 UTC)

Brave headless, desktop 1200 × 900 and mobile 390 × 844, reduced motion. Tool and error states use the explicit progressive fixture because the actual runtime buffers its SSE response. The final actual-runtime screenshot verifies Model One identifier, three URLs received from its offline fake retrieval, and usage. Browser assertions: two fixture source chips, exact URLs, 12 input / 34 output usage, no horizontal overflow (390px viewport; 366px source region), zero exceptions.

- [Searching the web](evidence/20261224T133811Z-model-one-tool-search.png)
- [Reading source](evidence/20261224T133811Z-model-one-tool-reading.png)
- [Streaming](evidence/20261224T133811Z-model-one-streaming.png)
- [Citations and usage](evidence/20261224T133811Z-model-one-sources.png)
- [Mobile](evidence/20261224T133811Z-model-one-mobile.png)
- [Retryable error](evidence/20261224T133811Z-model-one-error.png)
- [Actual offline runtime](evidence/20261224T133811Z-model-one-offline-runtime.png)
- [Actual contract-valid first and cached responses](evidence/20261224T133826Z-offline-runtime-contract.json)

## Runtime limitations and follow-ups

- [#60](https://github.com/ReyanshDixit/assistant-finetune/issues/60): `api/server.py:271-275` joins buffered frames; original whitespace is lost at some delta boundaries. The frontend cannot make the actual server progressively deliver and does not guess missing content.
- [#74](https://github.com/ReyanshDixit/assistant-finetune/issues/74): the identical freshness request returned a source suffix initially and omitted it on the full cache hit (227 cached tokens, 88 retrieval tokens on both). `services/orchestrator/runtime.py:345,397-402,413-430` explains this order; no missing citations are fabricated.
- `packages/tools/planner.py:26-32` chooses freshness/factual/forced retrieval. An explicit “search the web” query without those triggers did not search; the frontend leaves routing to the runtime. Live inference, source truth, provider latency and streaming timing are not verified.

Rollback: revert the scoped UI PR. The contract and server behavior are untouched.
