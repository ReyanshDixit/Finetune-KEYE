# Output formats and latency

I merged [#108](https://github.com/ReyanshDixit/Finetune-KEYE/pull/108) at `b821c3435745f4bfe5e8d0af24ec6d72ef5a66e2` and compared the pulled tree with tested head `75ed9c326652b5c0def3584349c20f2791f771f8`. I recorded this result separately after the merge so I could include the actual SHA.

## Verification

| Command | Exit | What I verified |
| --- | ---: | --- |
| `python3 -m unittest discover -s tests -v` | 0 | 394 passed on the final run, 393 before adding the inline fence case |
| `python3 -m unittest discover -s tests -p test_output_format.py -v` | 0 | 15 passed, including 11/11 developer-reviewed fixtures, 3/3 valid JSON formats and fixed-ID byte equality |
| `python3 -m unittest discover -s tests -p test_chat_stream_contract.py -v` | 0 | 8 passed, including split markers and no delta for HTML |
| `python3 -m unittest discover -s apps/web/e2e -p test_chat_stream_contract.py -v` | 0 | 5 passed |
| `python3 -m compileall -q src tests` | 0 | Compiled |
| `python3 -m compileall -q src tests deploy scripts` | 0 | Compiled |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | 0 | Syntax checks passed |
| `python3 scripts/benchmark_latency.py --mode fake` | 0 | 600 attempts, 598 successful |
| `python3 src/release_gate.py` | 1 | Promotion blocked |
| `npm ci --offline` in `apps/web` | 0 | Installed from cache |
| `npm run typecheck` in `apps/web` | 0 | Passed |
| `npm run lint` in `apps/web` | 0 | Passed |
| `npm test` in `apps/web` | 0 | 44 passed |
| `npm run build` in `apps/web` | 0 | Built |
| `git diff --check main HEAD` | 0 | Clean before merge |
| `git diff --cached --check` and `git diff --check` | 0 | Clean |
| `python3 src/pr_report_check.py` with `PR_REPORT_BODY` | 0 | Required sections present |
| `git pull --ff-only origin main` and `git diff --exit-code 75ed9c326652b5c0def3584349c20f2791f771f8 HEAD` | 0 | Matched |

I verified [push](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52468387512) and [PR](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52468407202) validation before merging. I used the repository API to verify the earlier PRs because the local CLI lacked authentication.

## Offline measurements

I measured the default Markdown route at `05153c4a1b9c4188cf88d52e8a6b897010693d28`. The [recorded distributions](../runtime/latency-benchmark.json) include prompt and output counts, characters and rates. Each row covers 100 attempts per endpoint. I calculated percentiles on successful requests only.

| Workload | First SSE delta p50 / p95 (ms) | JSON total p50 / p95 (ms) | Errors | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| General | 2.7943 / 5.7857 | 1.3552 / 4.0666 | 0/200 | 0 |
| Coding | 2.9071 / 9.4742 | 1.3493 / 3.1294 | 0/200 | 0 |
| Four workers | 12.4740 / 20.9172 | 6.7922 / 13.2181 | 2/200 | 0 |

I observed two HTTP 503 responses on concurrent JSON calls. I did not attribute them to a specific failure from status alone. These short synthetic replies measure fixture overhead. Millisecond timings for live systems are plausible for cached paths and warm TTFT. I have no full-answer inference timing.

## Remaining blockers

I found no local `artifacts/base/model.safetensors` or installed Ollama executable. I could not verify live latency. The promotion check passed authenticated smoke and audited dependency evidence only. It blocked the general heuristic floor, CPU latency, independent semantic, security and format reviews, multilingual functional evidence, and deployment load and rollback evidence. I made no promotion or readiness claim.
