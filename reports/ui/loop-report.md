# UI improvement loop

I re-scan main after each gated merge. Each cycle addresses a reproduced correctness or accessibility problem, not cosmetic churn.

## Cycle 1 — malformed stream integrity (P1)

Baseline `4a807d3f35fb4ed6248eca2f04cebcc9a759f7f9`: the decoder could skip a malformed known delta, consume a later terminal frame and present silently truncated text as Complete. I reproduced it with the new HTTP regression (exit 1, expected cut-off absent). I preserve valid preceding frames, reject damaged known events and invalid UTF-8, stop consuming the tail, and show a retryable partial/error state. Unknown event types and extra fields still receive a single harmless warning; extra fields are projected away. No contract or dependencies changed.

Checks from `apps/web`: `npm run typecheck` (0), `npm run test` (0, 25 tests), `npm run build` (0), `npm run test -- tests/runtime.e2e.test.jsx` (0, 8), `npm run test -- tests/accessibility.test.tsx` (0, 2), `npm run lint` (0). Baseline typecheck/test/build passed (23 tests). Root browser check: `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/` (0), with `npm run dev -- --mode fixture --port 4180 --strictPort`. Valid prefix retained; Retry enabled; polite cut-off status; keyboard skip focuses composer, 3px focus ring, transcript focusable, reduced motion none, zero browser exceptions. [2026-12-24 14:00:56 UTC screenshot](evidence/20261224T140056Z-ui-loop-1-partial.png).

Rollback: revert the scoped stream integrity change. No resume cursor is invented.

Merged [PR #85](https://github.com/ReyanshDixit/assistant-finetune/pull/85); exact merge `10ae60617289b776157a87dcf65ad137769fc752`, push/PR and main CI passed.

## Cycle 2 — conversation isolation (P1)

Re-scan of merged main: creating a new chat during generation implicitly stopped the old response; switching discarded unsent and edit-mode drafts. Both targeted HTTP regressions failed first (exit 1). I keep draft/edit state per conversation and bind the active request to its originating conversation. New chat no longer aborts it. A background-running notice makes the workspace's single-request limit explicit, permits a deliberate Stop other response, and enables Send again on completion. Retry does not clear an unrelated unsent draft.

Checks from `apps/web`: `npm run typecheck` (0); `npm run test` (0, 27); `npm run build` (0); `npm run test -- tests/runtime.e2e.test.jsx` (0, 10); `npm run test -- tests/accessibility.test.tsx` (0, 2); `npm run lint` (0). Root `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/ 2` (0). Browser verified background notice and disabled Send, explicit status announcement, keyboard skip focus with 3px ring and independently restored draft with enabled Send; zero exceptions. [Background](evidence/20261224T140557Z-ui-loop-2-background.png) and [restored draft](evidence/20261224T140557Z-ui-loop-2-draft-restored.png) at 14:05:57 UTC.

Rollback: revert the conversation-isolation PR. No contracts, backend, dependencies or cross-owner changes.

Merged [PR #87](https://github.com/ReyanshDixit/assistant-finetune/pull/87); merge `91509f7eba168e676de140b44d774971da5c6232`; push/PR/main CI passed.

## Cycle 3 — long transcript access and reading position (P1)

Re-scan of merged main: returning to a conversation reset the reader to the latest message even when they had scrolled up. Virtualized rows outside the viewport were unavailable to the accessibility tree. The regression failed before the fix (exit 1, expected scroll 120, received 2640). I restore per-conversation scroll position, retain compact virtualization by default, provide Show all messages (starts at the beginning), and Jump to latest (focuses the transcript).

Checks from `apps/web`: `npm run typecheck` (0); `npm run test` (0, 28); `npm run build` (0); `npm run test -- tests/runtime.e2e.test.jsx` (0, 10); `npm run test -- tests/accessibility.test.tsx tests/virtualization.test.tsx` (0, 4); `npm run lint` (0). Root `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/ 3` (0), twelve synthetic turns, 11 mounted compact rows vs 24 full messages, reading offset 120px restored exactly, toggle focus/pressed state/3px ring, transcript focus after jump and 0px distance from bottom; no browser exceptions. [Full transcript](evidence/20261224T141016Z-ui-loop-3-full-transcript.png), [latest](evidence/20261224T141016Z-ui-loop-3-latest.png) at 14:10:16 UTC.

Full view is opt-in because rendering the entire conversation costs more DOM work; manual assistive-technology checks remain #66. Rollback: revert the scoped transcript UI PR.

Merged [PR #88](https://github.com/ReyanshDixit/assistant-finetune/pull/88); merge `a99208de5925f7587319a647f5c0514c68c3a46b`; push/PR/main CI passed.

## Cycle 4 — preserve literal code and actual source URLs (P1)

Re-scan of merged main: the textual source suffix parser could strip a source-looking literal in an incomplete code fence, and splitting by semicolon lost valid URLs with path parameters. Both targeted regressions failed first (exit 1). I preserve source-like code, indented and quoted text, conservatively avoid extraction in fence/inline contexts, validate explicit web URLs, and split only after complete retrieval timestamps. The valid prefix and URL are never fabricated; ambiguous text stays Markdown.

Checks from `apps/web`: `npm run typecheck` (0); `npm run test` (0, 31); `npm run build` (0); `npm run test -- tests/runtime.e2e.test.jsx` (0, 10); `npm run test -- tests/accessibility.test.tsx tests/formatting.test.tsx` (0, 10); `npm run lint` (0). Root `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/ 4` (0): exact partial code preserved, zero false links, Tab from Copy to code region with 3px focus outline, both source URLs and accessible names intact; zero browser exceptions. [Literal code](evidence/20261224T141559Z-ui-loop-4-code-literal.png) and [sources](evidence/20261224T141559Z-ui-loop-4-sources.png) at 14:15:59 UTC.

Rollback: revert the source parsing PR. Structured citations are still absent from v1; live web/provider verification remains outside the fixture evidence.

Merged [PR #89](https://github.com/ReyanshDixit/assistant-finetune/pull/89); merge `3f0dceaa94c12965e0ba449de7e4ca67deb935dc`; push/PR/main CI passed.

## Cycle 5 — stalled HTTP stream recovery (P1)

Re-scan of merged main: an upstream that never sends headers or stops sending bytes can leave the interface indefinitely loading/streaming. New targeted HTTP regressions failed first (exit 1). I added a 120-second inactivity window from request initiation (headroom over the runtime's default 60-second Ollama timeout), resetting on received bytes. A timeout cancels the client reader, reports retryable failure/partial state, and preserves received text. User Stop remains a distinct abort, and timers/listeners are cleared on termination. No automatic retry or server-side cancellation guarantee.

Checks from `apps/web`: `npm run typecheck` (0); `npm run test` (0, 34); `npm run build` (0); `npm run test -- tests/runtime.e2e.test.jsx` (0, 13, including progressing stream); `npm run test -- tests/accessibility.test.tsx` (0, 2); `npm run lint` (0). Dev server `VITE_FIXTURE_IDLE_MS=500 npm run dev -- --mode fixture --port 4180 --strictPort`; a second port initially failed due to the project's Vite lock (exit 1), so I stopped the owned process and restarted without bypass. Root `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/ 5` (0; first screenshot run exited 1 because the harness's simulated Enter did not activate Retry; corrected by focusing and activating the rendered button). Browser verified exact prefix, cut-off announcement, Retry enabled and focus outline 3px, recovery with one assistant bubble and completion announcement, zero browser exceptions. [Idle partial](evidence/20261224T142126Z-ui-loop-5-idle-partial.png) and [recovered](evidence/20261224T142126Z-ui-loop-5-recovered.png) at 14:21:26 UTC.

The short deadline is explicit fixture development mode only. Rollback: revert the transport PR; contract and runtime unchanged.

Merged [PR #90](https://github.com/ReyanshDixit/assistant-finetune/pull/90); merge `337d3c871ad22d9771ec903939889f50ab1289c3`; push/PR/main CI passed.

## Cycle 6 — opt-in local reload recovery (P1)

Re-scan of merged main: the existing in-memory conversations and drafts were lost on refresh. Three targeted history regressions failed first (exit 1). I keep session-only privacy as the default, add an explicit Save chats locally control, validate versioned and bounded browser-local history, restore draft/active conversation state, restore in-flight responses as partial without restarting, and remove only the app's storage key on opt-out. Storage errors preserve current memory; changed history from another tab disables stale saving and leaves the other snapshot intact. No server storage, encryption claim, or external requests are added.

Checks from `apps/web`: `npm run typecheck` (0); `npm run test` (0, 38 across seven files); `npm run build` (0); `npm run test -- tests/runtime.e2e.test.jsx` (0, 13); `npm run test -- tests/accessibility.test.tsx tests/history.test.tsx` (0, 6); `npm run lint` (0). Root `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/ 6` (0) on the explicit local fixture server. First browser run exited 1 because the harness checked the old document during reload; corrected to await a new document via navigation time origin, then re-captured final conflict-guarded code. Browser verified default no storage, a restored completed reply and draft, keyboard skip focus and 3px ring, a previously interrupted prefix restored as partial with Retry enabled and Stop absent, clearing the app key on opt-out and empty chat after refresh; zero exceptions. [Restored draft](evidence/20261224T142823Z-ui-loop-6-restored.png), [restored partial](evidence/20261224T142823Z-ui-loop-6-restored-partial.png), [opt-out](evidence/20261224T142823Z-ui-loop-6-opt-out.png) at 14:28:23 UTC.

Rollback: revert this scoped history PR. Local storage is unencrypted and browser-specific, so save only on a trusted device. The size cap and conflict guard avoid silent truncation/overwrite; simultaneous cross-tab transactions are not atomic. No contract, dependency or backend changes.

Final cycle: [PR #91](https://github.com/ReyanshDixit/assistant-finetune/pull/91); its check and merge metadata records the final gated outcome.

## Final scan and remaining ideas

I stop at the requested six-cycle cap. The scoped regressions are covered by 38 web tests, 13 HTTP e2e tests and six accessibility/history tests, plus actual browser fixture checks in every cycle. I did not assert model-quality improvements or run training. I kept compact virtualization by default, guarded source presentation, isolated drafts/active responses, bounded silent requests and made local persistence opt-in.

- Manual VoiceOver/NVDA and broader mobile/keyboard matrix remain [#66](https://github.com/ReyanshDixit/assistant-finetune/issues/66); the full-transcript control helps but is not a manual AT certification.
- Licensed Google Sans WOFF2 remains unavailable; the established fallback stack is intentional.
- Broader performance sampling, structured citation metadata after contract review, opt-in history export and richer cross-tab synchronization are follow-up ideas. No claims are made about live web source quality. Runtime-specific follow-ups are separately tracked in #60/#74.
