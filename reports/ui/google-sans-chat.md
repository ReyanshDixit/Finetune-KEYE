# Classic chat visual system — Phase 1

Baseline: `c74d8ded6ce3c16ad388b50cacb3c2af4d3027e4` (merged #67). I updated the ownership rules with the repository owner's explicit one-time authorization and kept the contract, runtime, lockfile and dependencies unchanged.

## Design and implementation

- Google Sans-first typography with Google Sans Text, Product Sans and system fallbacks. Missing asset: licensed Google Sans regular/medium WOFF2 files and the redistribution license. I did not find them in tracked files or the checked local font directories, and did not download a proprietary font or claim the browser used an unavailable font.
- Compact, neutral chat layout with plain conversation controls, right/left message alignment, one-pixel borders, quiet cursor, code-copy actions, accessible usage counters and the Model One · 0.1 product label. Wire model identifier remains in the tooltip, not represented as a model/version assertion.
- Safe, dependency-free pipe-delimited table parsing uses the existing Markdown processor. Header cells, keyboard-scrollable containers and explicit HTTP(S) source links are supported. Unsupported table syntax stays plain Markdown. The contract contains no structured citation field; links are styled only when present in the response.
- Existing frame batching, stop/retry/edit, accessibility lifecycle announcements, focus, virtualization and reduced-motion behavior remain.

## Verification

Baseline `npm ci --ignore-scripts --no-fund --cache /tmp/rey-phase3.k1fh0b/npm-cache`, `npm run typecheck`, `npm run test`, `npm run build`: exit 0; 16 tests across five files.

Candidate commands from `apps/web`:

| Command | Exit | Result |
| --- | ---: | --- |
| `npm run typecheck` | 0 | Passed after narrowing the table alignment type |
| `npm run test` | 0 | 19 tests / 6 files |
| `npm run build` | 0 | Production assets |
| `npm run lint` | 0 | Passed |
| `npm run dev -- --port 4175 --strictPort` | Running | http://127.0.0.1:4175/ |
| `node apps/web/e2e/visual-preview.cjs "$PWD" http://127.0.0.1:4175/` (repository root) | 0 | Four timestamped screenshots, no browser errors |

The first candidate typecheck exited 2 for the deprecated alignment union; the narrowed type passed. An initial screenshot capture exited 130 after cancellation; two browser-harness invocations exited 1 because terminal predicates returned DOM elements instead of boolean values. Corrected predicates passed, and the final capture additionally waited for the Send control to be restored. The live browser remains on the development URL. Visual capture runs against a local fake SSE endpoint on port 8091, not a live model, and stops its own server afterward.

## Evidence — 2026-12-24 13:26:17 UTC

Brave headless, desktop 1200 × 900 and mobile 390 × 844, reduced motion. The computed font stack starts with Google Sans, but the actual installed font may be a fallback. Browser assertions: three table rows, explicit source citation, copyable Python block, usage 12 input / 76 output, no horizontal document overflow at 390px (table width 366px, message width 366px), zero browser exceptions.

- [Empty](evidence/20261224T132617Z-classic-empty.png)
- [Streaming](evidence/20261224T132617Z-classic-streaming.png)
- [Completed](evidence/20261224T132617Z-classic-complete.png)
- [Mobile](evidence/20261224T132617Z-classic-mobile.png)

The screenshot content is deliberately labelled as a fixture. Actual model quality or latency is not measured. No structured sources are supplied by the v1 contract; a later contract review is needed for richer source metadata. Rollback: revert this scoped PR; the stream contract and backend remain unchanged.
