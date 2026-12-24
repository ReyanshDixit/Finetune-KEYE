# UI improvement loop

I re-scan main after each gated merge. Each cycle addresses a reproduced correctness or accessibility problem, not cosmetic churn.

## Cycle 1 — malformed stream integrity (P1)

Baseline `4a807d3f35fb4ed6248eca2f04cebcc9a759f7f9`: the decoder could skip a malformed known delta, consume a later terminal frame and present silently truncated text as Complete. I reproduced it with the new HTTP regression (exit 1, expected cut-off absent). I preserve valid preceding frames, reject damaged known events and invalid UTF-8, stop consuming the tail, and show a retryable partial/error state. Unknown event types and extra fields still receive a single harmless warning; extra fields are projected away. No contract or dependencies changed.

Checks from `apps/web`: `npm run typecheck` (0), `npm run test` (0, 25 tests), `npm run build` (0), `npm run test -- tests/runtime.e2e.test.jsx` (0, 8), `npm run test -- tests/accessibility.test.tsx` (0, 2), `npm run lint` (0). Baseline typecheck/test/build passed (23 tests). Root browser check: `node apps/web/e2e/loop-preview.cjs "$PWD" http://127.0.0.1:4180/` (0), with `npm run dev -- --mode fixture --port 4180 --strictPort`. Valid prefix retained; Retry enabled; polite cut-off status; keyboard skip focuses composer, 3px focus ring, transcript focusable, reduced motion none, zero browser exceptions. [2026-12-24 14:00:56 UTC screenshot](evidence/20261224T140056Z-ui-loop-1-partial.png).

Rollback: revert the scoped stream integrity change. No resume cursor is invented.
