# Step 1 baseline audit

## Commit and environment

I ran `git pull --ff-only origin main` and `git rev-parse HEAD` on a clean main checkout. I audited `9eaafa626da357131cc95228ef69ea5a3fb80730` on 2026-12-29. I changed only this report.

I recorded Linux x86_64, Python 3.12.16, Node v24.24.0 and npm 11.21.3 with `uname -sm`, `python3 -V`, `node -v` and `npm -v`. I activated `source .venv/bin/activate` and set `export PYTHONPATH="$PWD/.cache/v3/qa/lib/python3.12/site-packages"` for the existing test dependencies. I used the workspace certificate bundle and local npm cache. I installed no new project dependencies.

## Command results

I ran the checks from the repository root except for npm commands in `apps/web`. I used README.md:215-231,486-491, AGENTS.md:59-88 and apps/web/package.json:8-11. Each grouped command has the indicated exit code.

| Command | Exit | Result or first error |
| --- | ---: | --- |
| `python3 -m compileall -q src tests deploy scripts` and `python3 -m compileall -q src tests` | 0 | Clean |
| `bash -n run.sh` and `bash -n scripts/smoke-api.sh` | 0 | Syntax passed |
| `python3 -m unittest discover -s tests -v` | 0 | 358 OK |
| `python3 -m compileall -q eval datasets` | 0 | Clean |
| `python3 -m unittest discover -s eval -v` | 0 | 89 OK |
| `python3 -m unittest discover -s apps/web/e2e -p test_chat_stream_contract.py -v` | 0 | 5 OK |
| `python3 apps/web/e2e/mock_sse.py --port 8080` | 143 | I deliberately sent SIGTERM after the fixture matched. Startup printed `Mock SSE fixture server: http://127.0.0.1:8080`. No application error. |
| `curl -fsS http://127.0.0.1:8080/success \| cmp - apps/web/e2e/fixtures/chat-success.sse` | 0 | Exact match, apps/web/e2e/mock_sse.py:7-18 |
| `npm ci --prefer-offline` and `npm ci` | 0 | Both installed successfully. I repeated the following four checks after each install. |
| `npm run typecheck` | 0 | Passed |
| `npm run lint` | 0 | Compiler unused variable and parameter checks |
| `npm test` | 0 | 44 passed in 7 files |
| `npm run build` | 0 | Production bundle built |
| `npm audit --audit=true` | 0 | Found 0 vulnerabilities |
| `.cache/security/bin/pip-audit --no-deps --disable-pip -r scripts/tech-research-requirements.txt` | 0 | No known vulnerabilities found for direct research pins only |
| `python3 src/export_deployment.py /tmp/tmp.dFHtS9Kx2k/bundle` | 0 | I used a fresh private temporary destination. Manifest created locally. |
| `python3 src/web_search.py "OpenTelemetry"` | 1 | `Search provider unavailable`. I retried the same query through the Python function and observed the underlying DNS error below. |
| `python3 src/release_gate.py` | 1 | `BLOCKED general_heuristic_floor`. Final line `NOT READY FOR PRODUCTION`. |
| `python3 -c "import sys; sys.path.insert(0,'src'); import prompt_system; print('ok')"` | 0 | `ok` |
| `PYTHONPATH=src python3 -c 'import hashlib,prompt_system,keye_identity; p=prompt_system.SYSTEM_PROMPT.encode();print(len(p),hashlib.sha256(p).hexdigest());print(keye_identity.identity_reply("Who created you?"))'` | 0 | 1,636 bytes. I verified the digest and identity below. |

## Confirmed findings

I use P0 for a runtime blocker, P1 for security or correctness, P2 for quality and P3 for documentation.

### Identity and prompts

- **P0 hypothesis ruled out.** I reproduced a successful import. src/prompt_system.py:6,63 imports and calls `reserved_markers`. src/prompt_guard.py:11,65-69 defines `ROLE_MARKERS` and exposes that wrapper over normalized text. I found no missing symbol.
- **Creator check passed.** I received “I am KEYE V1, an assistant built and fine-tuned by Reyansh Dixit.” The deterministic path is src/keye_identity.py:6,32-37 and src/prompt_system.py:34. tests/test_keye_conversation.py:48 checks the creator. I did not infer learned attribution from this result.
- **P3.** I matched the legacy SHA-256 `5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a` in docs/CRITICAL_ANALYST_PROMPT.md:5-11. Its claim of one shared role across all paths is stale. api/keye_chat.py:32 loads services/orchestrator/prompts/keye_v3.md:1, which distinguishes the pretrained base from the adaptation. config/models.yaml:6-8 displays Model One · 0.1 while apps/web/src/App.tsx:300 displays KEYE V1.
- **P2.** I found a colloquial “Abey bhai” example in src/prompt_system.py:20 that conflicts with its neutral professional instruction at line 28 and the classical tone in services/orchestrator/prompts/keye_v3.md:1. The latter omits that example.

### Search and trust boundaries

- **P1.** I found different outbound destinations by entry point. src/api.py:66-86,207-214,310-314 defaults search off and wires Wikipedia when `ASSISTANT_WEB_SEARCH=1` and chat requests `use_search`. The enabled search endpoint defaults to Wikipedia but also accepts `provider=web` (src/api.py:239-264). src/retrieval.py:404-424,514-521 queries Wikipedia, Wiby and Marginalia even when Wikipedia succeeds. tests/test_retrieval.py:76-107,121-143 exercises ranking and fallback. A Wikipedia-only privacy description would understate where queries can go.
- I verified the separate runtime provider registry and `WEB_SEARCH_PROVIDER` selection in packages/tools/web_search.py:294-306,411-434. It supports MediaWiki, DuckDuckGo and keyed providers. Missing configuration can return unavailable. src/retrieval.py:609-614 also exposes a fixture mode. I did not treat fixture responses as live evidence.
- I checked src/web_search.py:19-42,47-61,69-99. It restricts editions to a fixed Wikipedia HTTPS host map, screens normalized queries for control characters, probable secrets and email, limits input to 200 characters and caps reads at 128 KiB with an eight-second timeout. Calling `validate_query` on a synthetic email, a synthetic password assignment and 201 characters raised ValueError in all three cases. See tests/test_web_search.py:60-71,86-103. General fetching instead validates public HTTPS destinations, DNS and redirects (src/retrieval.py:35-44,178-256). The provider client screens requests and uses a six-second timeout (packages/tools/web_search.py:89-119,181).
- **P1 residual risk.** I traced normalization and request patterns in src/prompt_guard.py:11-31,65-74 and redaction plus sentence filtering in src/untrusted.py:10-30. docs/SECURITY_AUDIT.md:42-46 explicitly warns about adaptive attacks, new secret formats and poisoned pages. tests/test_prompt_guard.py:8-35 covers direct overrides, Unicode, role markers, multilingual extraction and benign security questions. tests/test_retrieval.py:52-61,107-120 checks sanitization and evidence boundaries. I found no dedicated split-across-turns or translated extraction assertions in those two files. I limit this gap to those suites.

### Tracked artifacts and release state

I ran `git ls-tree -rl HEAD artifacts datasets` and `sha256sum artifacts/*/*.safetensors datasets/model-one-v1/{train,holdout}.jsonl`. I list every tracked safetensors file and every other file of at least 1 MiB below. The two large dataset files are text.

| Path | Bytes | SHA-256 evidence |
| --- | ---: | --- |
| artifacts/adapter/adapter_model.safetensors | 1858776 | reports/training.json:133 matched |
| artifacts/baselines/cnn.safetensors | 80688 | No prior digest found |
| artifacts/baselines/rnn.safetensors | 94520 | No prior digest found |
| artifacts/coder-adapter/adapter_model.safetensors | 3557696 | reports/coder-training.json:87 matched |
| artifacts/multilingual-adapter/adapter_model.safetensors | 4602248 | reports/multilingual-training.json:8 matched |
| artifacts/multilingual-dpo-adapter/adapter_model.safetensors | 4602248 | reports/multilingual-dpo-training.json:5 matched |
| artifacts/multilingual-dpo-v2-adapter/adapter_model.safetensors | 4602248 | reports/multilingual-dpo-v2-training.json:6 matched |
| artifacts/quality-v2-adapter/adapter_model.safetensors | 1858776 | reports/quality-v2-training.json:187 matched |
| datasets/model-one-v1/holdout.jsonl | 1786651 | datasets/model-one-v1/manifest.json:43 matched |
| datasets/model-one-v1/train.jsonl | 7144474 | datasets/model-one-v1/manifest.json:86 matched |

- **P2.** README.md:434 explicitly describes selected adapter weights as committed. I verified six distributed checksums. src/export_deployment.py:9-16,22-35,51 generates a deployment manifest covering general and coding weights only. I found no consolidated eight-file manifest. src/baselines.py:95,121-125 writes both baseline files. Searching tracked JSON and Markdown with `git grep -l "$(sha256sum "$f" | cut -d' ' -f1)" -- '*.json' '*.md'` returned no matches for either baseline. I cannot establish original integrity from newly computed hashes.
- **P3.** README.md:34,68,284,321-323 names v3 as current while the table and setup still point to pending v2. Both are untrained candidates. The verified private Qwen pilot predates them (reports/runtime/keye-v3-stabilization.md:52). I found no contradiction in the promotion block. The tracked adapters above do not establish a v3 run.
- **P1 release blocker.** I observed seven blocked checks covering the general heuristic floor, 100-sample CPU latency, human semantic and security cases, formatting, multilingual functional evidence and deployment load and rollback evidence. Authenticated API smoke and dependency evidence passed. README.md:451 and src/release_gate.py:28-36,65 separate this decision from PR validation.

### Formats, latency and CI

- **P2.** I found JSON and SSE responses (src/api.py:66,144 and api/server.py:315,336), text deltas (contracts/chat-stream.schema.json:20) and Markdown with HTML skipped (apps/web/src/MarkdownMessage.tsx:43). src/retrieval.py:40,264 accepts HTML as input. I found no selectable HTML or raw chat response mode. src/benchmark.py:31,49-50 records elapsed latency, p50, p95 and throughput. I found no TTFT benchmark. My `git grep -inE 'ttft|time[ _-]?to[ _-]?first[ _-]?token|response_format|first_token_ms' -- src services apps/web/src api contracts eval reports/runtime` returned 1 with no matches.
- **P1 coverage gap.** I inspected both workflows. .github/workflows/data.yml:3-4,15-31 checks PR sections, regenerates data, compiles Python, validates shell syntax, runs backend tests and checks data drift. .github/workflows/eval-gate.yml:3-21,45-73,99-104 limits PR smoke to selected paths, tests splits, training, datasets and evaluation, and reserves full evaluation for release tags or explicit dispatch. This report path falls outside the smoke filters. I found no frontend build, tests, standalone stream contract suite, dependency audit, secret scanning or SAST job. `git grep -inE 'npm |pip-audit|codeql|gitleaks|semgrep|bandit|secret' -- .github/workflows` returned 1 with no matches.

## Suspected findings — verify first

- **P1, verify first.** I cannot infer an actual injection bypass from the test gap above. I would verify cross-turn reconstruction and translation with synthetic canaries across both guard paths.
- **P2, verify first.** I cannot infer that the baseline binaries were accidentally committed. The writer exists and `git log -1 --format='%h %s' -- artifacts/baselines` returned `4744ce4 Improve Indentity of KEYE`. I found no explicit retention policy for these two files.

## Proposed next steps

- Step 2 — I would use the successful import and identity checks as the baseline for the assigned scope.
- Later — I would reconcile version labels, prompt ownership and outbound destination disclosures.
- Later — I would review guard coverage, binary provenance, first-token timing and missing CI controls independently.

## What I could not verify

- I could not obtain live Wikipedia results through src/web_search.py. Inspecting the exception cause of `web_search.search("OpenTelemetry")` gave `gaierror(-3, 'Temporary failure in name resolution')` in the direct HTTPS path at src/web_search.py:69-74,97-98. A separate proxied HEAD request returned HTTP 200. I cannot infer an upstream outage.
- I did not run private inference, training, keyed retrieval, human evaluations or production load tests. This audit covers the checkout and existing evidence only. No new weights, grades or deployment approval follow from it.
- I cannot establish repository-level scanning settings from workflow files or infer transitive dependency safety from the direct-pin audit.
