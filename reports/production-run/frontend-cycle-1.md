# Frontend performance cycle 1

Baseline lock: `2c68ff8c49f3f00fb680e6ece3dbf2b88e5d61f6`. I measured an isolated Vite production build on the Intel MacBook Pro using Node 24.21.0, npm 11.19.0, Vite 8.4.6 and Brave 159.1.101.68 headless with a fresh temporary profile, 1200×780 viewport, reduced motion, disabled HTTP cache and a dynamically allocated loopback-only fixture endpoint. I did not use the active browser, live inference, a real search provider, private prompts, paid resources or user accounts. The fixture reproduces the existing `docs/ui/evidence/phase3-browser.cjs` long Markdown workload: 13,857 characters, 75 fenced code blocks, 139 synthetic message deltas, 12 ms requested inter-frame spacing. Actual spacing includes scheduler overhead. All completed rendered answers had 75 code blocks, no horizontal overflow, and no browser runtime exceptions. There is no model-speed or response-quality claim.

## Evidence and decision

I first measured five baseline runs and five isolated candidate runs in separate browser processes. This exploratory run found improved script duration (294.97 → 222.45 ms median), but worse first-contentful-paint (112 → 184 ms) and formatting completion (1897.2 → 1932.1 ms); machine load and process startup were not controlled. I then ran a same-browser balanced ABBA × 3 comparison (six requests per variant, 12 total) instead of treating those noisy initial runs as proof. The candidate only memoizes the streaming code-block subtree on stable language and code string props. Each append previously rebuilt every completed fence subtree and re-highlighted immutable code; a partially changed code string still triggers an update, and final Markdown/copy behavior is unchanged.

| Browser metric (median of six samples each, ms unless specified) | Baseline | Candidate |
|---|---:|---:|
| First contentful paint (FCP) | 158.00 | 132.00 |
| Composer mounted | 144.30 | 104.50 |
| Composer input accepted / send enabled, readiness proxy | 205.10 | 141.65 |
| Click to first visible delta | 32.95 | 35.90 |
| Click to first rAF after visible delta, paint proxy | 45.45 | 49.50 |
| Fixture first write to DOM delta, approximate wall-clock | 16.05 | 14.80 |
| Click to final formatting | 1904.30 | 1901.40 |
| Median per-run p95 rAF interval | 16.80 | 16.80 |
| Maximum rAF interval, median of runs | 49.95 | 58.30 |
| Browser script duration | 290.94 | 225.28 |
| Layout duration | 85.47 | 93.69 |
| Style recalculation duration | 28.93 | 34.03 |
| Total browser task duration | 724.49 | 728.20 |
| Long-task total duration | 56.00 | 66.00 |
| Initial JS bytes (gzip) | 322090 (97690) | 322174 (97739) |
| Deferred Markdown JS bytes (gzip) | 123321 (37069) | 123321 (37069) |
| CSS bytes (gzip) | 22011 (5406) | 22011 (5406) |

Totals across six streams per arm: gaps over 25 ms, 12 → 10; estimated missed frame intervals, 17 → 20; long tasks, 5 → 5; rAF intervals sampled, 672 → 680. Each of six adjacent baseline/candidate comparisons reduced script duration (delta range 0.26–131.21 ms); median script usage was 22.6% lower. **This does not demonstrate a faster overall response, first paint, or higher frame rate.** Full formatting differed by 2.9 ms and per-run p95 frames were unchanged; first-delta and some layout/max-frame metrics worsened slightly. The memoization targets the evidenced script cost without altering behavior. Small samples, shared-machine load, JIT state and the synthetic workload limit generalization. FCP is browser Paint Timing; input readiness is not Lighthouse TTI. rAF is a scheduling observation, not compositor telemetry. The observed fixture write-to-DOM latency uses two same-host wall clocks and is approximate; it is not model TTFT.

The candidate was verified in a separate scratch build, then applied to the shared checkout after the first 60 live browser QA cases completed; source integration was authorized without interfering with that baseline. The patch touches `apps/web/src/CodeBlock.tsx`, `apps/web/tests/choice-card.test.tsx` and `apps/web/e2e/performance-preview.cjs`. No production promotion; if integrated, rollback is reverting the single frontend commit. I did not change model defaults, security checks, contracts, thresholds, or dependencies.

## Reproduction and checks

- `npm run build -- --outDir /tmp/keye-webperf-baseline-2c68ff8` (baseline): exit 0.
- `git archive 2c68ff8 apps/web | tar -x -C /tmp/keye-webperf-candidate-src` (scratch checkout; symlink existing approved `node_modules`): exit 0.
- `npm run build -- --outDir /tmp/keye-webperf-candidate-build` (candidate): exit 0.
- `node --check /tmp/keye-webperf.cjs` and `node /tmp/keye-webperf.cjs /tmp/keye-webperf-baseline-2c68ff8 /tmp/keye-webperf-before.json 5`: exit 0.
- `node /tmp/keye-webperf.cjs /tmp/keye-webperf-candidate-build /tmp/keye-webperf-after.json 5`: exit 0.
- `node --check /tmp/keye-webperf-paired.cjs` and `node /tmp/keye-webperf-paired.cjs /tmp/keye-webperf-baseline-2c68ff8 /tmp/keye-webperf-candidate-build /tmp/keye-webperf-paired.json 3`: exit 0. The reproducible paired script, when integrated, will be `apps/web/e2e/performance-preview.cjs` (dynamic browser version, Node version and ordinary median reporting added to the runner; measured raw values unchanged).
- Candidate scratch `npm run typecheck`, `npm run lint`, and `npm test -- --maxWorkers=1`: exit 0; **109/109 tests**, 14 test files, 49.38s. New regression verifies a closed streaming code block retained while later incomplete code and text update, existing accessible disabled Copy while streaming, and fresh updates to replaced code. Existing code formatting, source links, accessibility, history, document and visual fixtures remain green.

Raw data: [initial baseline](frontend-evidence/initial-baseline.json), [initial candidate](frontend-evidence/initial-candidate.json), [paired ABBA](frontend-evidence/paired.json). Paired data SHA-256 `af88097b59ef4e741529e99c2ef4db82fdaed109f83c13c7c51d35db58aadbd8`. Browser and server processes were owned temporary processes and terminated at the end of each benchmark. No external search, model inference, live user browser or paid service was invoked.

Shared-checkout post-integration checks after cycle-one baseline: `git diff --check` exit 0; `npm test -- --maxWorkers=1 tests/choice-card.test.tsx` exit 0 (21/21, 2.40s); `npm run typecheck` exit 0; `npm run lint` exit 0; `node --check e2e/performance-preview.cjs` exit 0. No commit or push made by this workstream.
