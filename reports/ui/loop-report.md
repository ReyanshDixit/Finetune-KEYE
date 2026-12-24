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
