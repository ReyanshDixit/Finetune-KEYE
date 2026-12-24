# Runtime chat integration (Phase 2)

I connected the chat workspace to the existing runtime without adding fields to either merged schema. `apps/web/src/transport.ts` defines the interface and the runtime implementation. The default POST is to the same-origin `/v1/chat/stream`; Vite forwards this exact path to the verified loopback runtime address from `api/server.py:237-238`. A deployed static build would need a same-origin reverse proxy configured by its operator. The app does not send requests to third-party services.

## Run locally

In one terminal at repository root, start the existing runtime (its current default is offline fake mode, `api/server.py:129`):

```sh
python3 -m api
```

In a second terminal:

```sh
cd apps/web
npm ci
npm run dev
```

The fixture adapter is still available through `createMockTransport` for explicit test injection; no silent fallback masks a runtime failure. Only `messages` with verified `role` and `content` are sent. Completed prior turns are included; incomplete prior assistant turns are not replayed as facts. There are no extra request fields for tool or adapter state.

## Stream behavior

- The reader decodes streaming UTF-8 and SSE frames, validates the declared event shape and nested usage object, and passes only the contracted properties to the renderer. Unknown event names or malformed data are skipped. Extra keys are discarded; valid declared data still renders. One generic console warning per decoder does not log prompt text or unknown values.
- Existing frame batching, long-list virtualization and scroll anchoring stay in place. The usage pill uses the real `message.usage` fields. Model identity comes from `message.start`; adapter identity remains UNKNOWN because the stream does not declare it.
- `error.retryable` controls the retry action. Retry starts the same logical slot again; it cannot duplicate the final prompt or append duplicate response content. Editing replaces the last request. Stop passes an AbortSignal to fetch and releases the reader, preserving text received so far. Client abort is not proof that server generation has stopped.
- Only a nonempty response with verified normal `finish_reason: "stop"` is treated as complete. EOF without completion, a different finish reason, or empty completion shows **Response cut off** (including when nothing arrived). There is no invented offset or resume ID.

## Verification and known limitation

The merged runtime responded HTTP 200 with `text/event-stream` and a four-event response that validated using the actual JSON Schemas. A second probe through the Vite same-origin proxy also passed. The current server buffers SSE before writing it, and its word chunking may omit whitespace at boundaries; these runtime defects are recorded in issue #60. I do not insert separators or fabricate progressive generation on the client. The fake HTTP server E2E test independently verifies actual incremental delivery and client disconnect behavior.

```sh
cd apps/web
npm run typecheck
npm run lint
npm test
npm test -- tests/runtime.e2e.test.jsx
npm run build
```

The E2E test uses the existing test packages and Node's built-in HTTP module in JavaScript, avoiding a new Node type dependency. It exercises React rendering from real HTTP responses: delayed completion, UTF-8, usage, request history, partial/empty completion, retry, error, unknown fields, and abort. The earlier loopback Python contract tests also remain unchanged.

## Actual browser evidence

[Phase 2 captured screenshot and reproducible harness](evidence/README.md). The isolated browser rendered the fixture over the runtime transport; model quality and true server-side cancellation are not claimed.

### Recorded results

| Command (from `apps/web/`) | Result |
| --- | --- |
| `npm ci --ignore-scripts --no-fund` | Exit 0 |
| `npm run typecheck` | Exit 0 |
| `npm run lint` | Exit 0 |
| `npm test` | Exit 0; 14 tests across four files |
| `npm test -- tests/runtime.e2e.test.jsx` | Exit 0; five real HTTP UI cases |
| `npm run build` | Exit 0; JS 394.24 kB / 120.18 kB gzip |

The actual browser screenshot under `docs/ui/evidence/phase2-runtime.png` was captured on the isolated fake server with a successful completion, code block and usage pill. The screenshot does not represent live model output. The Phase 2 baseline runtime unit suite passed 247 tests, and the existing runtime-contract suite passed six HTTP tests.
