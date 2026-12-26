# KEYE v3 stabilization and release evidence

I recommend the software and data changes for experimental local use. **Training, model promotion and production deployment remain blocked.** The installed pilot remains the only trained KEYE export I tested. [PR 101](https://github.com/ReyanshDixit/Finetune-KEYE/pull/101) records the merge decision and final checks.

## Baseline and reproducibility

I fetched main and checked the tree before editing. The clean integration base was `391191228a0cb21cc1edbaae2778293a7a11b206`. [PR 100](https://github.com/ReyanshDixit/Finetune-KEYE/pull/100) landed at `79955a2ece48583aec8eb54a65a507b95b0d3bc7`. [PR 96](https://github.com/ReyanshDixit/Finetune-KEYE/pull/96) had already added screening at the public search entry point. Direct calls to individual providers still bypassed that screen. I preserved the existing [baseline](keye-v1-baseline.md), [release record](keye-v1-release.md), [case measurements](keye-v1-inference.csv), data snapshots, frozen evaluation prompts and thresholds.

I ran the Mac checks on an Intel Mac with macOS 26.7.3, Python 3.14.7 and Node 24.21.0. The checkout was clean at the PR 100 revision and exposed read-only. I loaded the changed Python modules and resources in memory, built the frontend with Vite in memory and used a loopback proxy. I kept browser history off and used synthetic cases. The on-disk Mac checkout still needs a fast-forward. I confirmed Ollama 0.40.26 on the repeat visit, CPU, 2.9 GB loaded, context 2,048. No GPU memory was available for training.

| Identity | Verified evidence |
| --- | --- |
| Base | Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Original adapter SHA-256 | `ae5239be0cf2746911beaa97757c5e5a4e91558f0f12a8b1aaba9f397801d46f` |
| Pilot training report SHA-256 | `d85d387b6186931e214323a0e5d5d0a7378b8b39a71f5f7dfd5b08d5cb1825a8` |
| Served tag | `keye-v1-tuned:latest`, manifest digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244` |
| Q4_K_M blob | 2,497,286,432 bytes, SHA-256 `c8bde83fc841d77fb08ee4a6f51fb184e1bb61bd08287359a370fa4ca2111d9d` |
| Template and EOS | `64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326`, token 151645 |
| Trimmed system message | 213 to 226 Qwen tokens, SHA-256 `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63` |

I verified the digest, Modelfile blob mapping, file bytes, template and EOS in `api/keye_chat.py:17-33`. I traced the selected tag and exactly one trusted first system message immediately before Ollama. The new [prompt](../../services/orchestrator/prompts/keye_v3.md) distinguishes Reyansh Dixit's adaptation from Qwen pretraining. It applies at runtime and in v3 data. The historical adapter predates this role. The generic Model One prompt is unchanged.

## Diagnosis and implementation

| Finding | Action and verification |
| --- | --- |
| R100 changed Tokyo to Delhi in both direct and wrapped historical generation. A fresh pilot replay reproduced the substitution. | `services/orchestrator/turns.py:29-80` checks extraction and probable private data before bounded single-line literal operations. The API and browser preserved café, 東京 and नमस्ते exactly. Arithmetic still uses a bounded operator table. These are local operations. |
| The Hindi ambiguity led to a banking explanation. The device nickname led to unsupported reset instructions. | The same module requests disambiguation or the device model and reset intent. R082 still misses the frozen definition rubric. R112 still invents a capability on the first turn. The corrective follow-up avoids the guessed procedure. |
| R052 varied between a conditional type and a valid union across runs. With the valid union, a citation was appended to the closing fence. | `services/orchestrator/retrieval.py:96-109` and `config/keye-reference-typescript.json` supply relevant pinned reference material. `runtime.py:630-655` separates citations from the closing fence. I verified the distinct code and source regions on the Mac, then checked the exact union using strict TypeScript. |
| A stable capital query was historically routed to unavailable search. PR 100 already repaired that route. | `packages/tools/planner.py:36-56` adds explicit lookup requests. Canberra completed locally without web evidence. MCP expansion and discovery were correct with the pinned SDK reference. The LoRA comparison correctly distinguished the frozen quantized base but missed the two-sentence constraint. |
| Direct provider calls accepted sensitive queries. A follow-up test caught nested encoding and control characters. | `packages/tools/web_search.py:89-119,132-270,400-459` checks provider inputs, normalizes Unicode, screens bounded decoding and deduplicates validated destinations. Synthetic tests verified no HTTP call and retained benign security education. These heuristics can miss secrets. |
| Old replay code expected the generic prompt. A shared prompt change also broke unrelated paths. | I scoped the new role to verified KEYE, fixed the GPU chat compatibility path and aligned `eval/keye_replay.py:38-99` and `eval/keye_benchmark.py` with the selected runtime. Tests cover legacy behavior and the versioned hash. |
| Interrupted, malformed and empty responses require separate diagnosis. | `services/orchestrator/ollama_backend.py:110-179` validates provider roles and terminal frames. `apps/web/src/transport.ts:15-83` handles cancellation, inactivity and damaged streams. Stop followed by Retry completed once in the Mac UI. Three malformed API probes returned HTTP 200 with terminal SSE `invalid_request` errors. The original two browser interruptions lack enough wire evidence for attribution. |

I retained native tuned roles and user-level untrusted evidence in `services/orchestrator/runtime.py:301-362,415-479`. Context pruning can lose old constraints. The earlier [controlled comparisons](keye-v1-baseline.md) implicated wrapper-induced output tags. The available evidence cannot isolate quantization from the underlying model for the other errors.

## Dataset and training

The [dataset card](../../datasets/keye-conversations-v3/README.md), [manifest](../../datasets/keye-conversations-v3/manifest.json), [source inventory](../../datasets/keye-conversations-v3/sources.json) and [public audit](../../datasets/keye-conversations-v3/public-audit.json) include reproducible commands and restrictions. I kept the private archive, detailed private distributions, raw transcripts and model files out of Git.

| Private snapshot | Training | Validation | Small holdout | Selected assistant and EOS tokens |
| --- | ---: | ---: | ---: | ---: |
| v2 | 25,317 | 772 | 8 | 236,760 |
| v3 | 31,487 | 777 | 18 | 212,603 |

I added 6,632 equation-checked GSM8K train cases and 95 authored training dialogues, excluding 557 parent examples. The net gain is 6,170 rows. I stopped 8,513 below 40,000 because the additions already skew heavily towards English arithmetic. The 2,048-row sample retained all 95 new authored groups, 256 arithmetic imports and 342 multi-turn dialogues. The shorter targets reduced selected supervision. Equation validity and normalized overlap checks provide limited evidence about reasoning and semantic independence.

I implemented the builder in `training/keye_v3.py`, independent sizing in `training/keye_audit.py` and `training/keye_counts.cjs`, and explicit version selection in `src/train_qwen3_4b.py:54-122,193-284,435-501,575-591`. I kept the old sampler and added the v3 one-eighth arithmetic cap. `src/prompt_system.py`, `src/keye_gpu.py` and `src/evaluate_qwen3_4b.py` carry the verified role through chat, evaluation and candidate checks. The public arithmetic-heavy build is blocked from optimization. The extra 24 [blind cases](../../eval/keye-v3/manifest.json) remain reserved for a candidate. Their text was indexed for exclusion only.

The Mac build passed split and configuration checks in memory. The independent tokenizer audit found no training examples exceeding 2,048 tokens. I validated the independent counts against the official tokenizer on the public build. The full private Hugging Face tokenizer and CPU tensor preflight remain outstanding. The Mac lacks Torch, Transformers and tokenizers. I kept the archive on its original machine.

The historical T4 pilot used 2,048 sampled examples and 128 optimizer steps. Its validation loss moved from 2.292648 to 1.541875. I rechecked the archived report and adapter hashes. Across 836 answers in the original 756-dialogue report, the pinned parent had 139 stop and 697 length finishes. The pilot had 618 stop and 218 length. These are historical generation counts. A new matched evaluation of the base, pilot and candidate is blocked. No compatible NVIDIA GPU with at least 14 GiB visible VRAM was available, so there were zero v3 updates, no new losses, no adapter, no export and no promotion. I used no paid compute or private upload.

## Fixed evaluation and independent review

[Protocol](../../eval/keye-v1/README.md) · [Pilot review](keye-v1-review.jsonl) · [New review](keye-v3-review.jsonl) · [Sanitized measurements](keye-v3-inference.csv)

I recovered the original 151-case run (private log SHA-256 `b5572ce477522107babbded93c4782483ad737499f6b08d9c89d554d695289cb`). Two independent automated reviewers scored the 130 previously open cases. They agreed on 100 passes, including 34 guard refusals, and 28 failures. R002 and R118 remained disputed. The gate for human review stays closed.

I reran the original 151 cases and opened the 24 reserved generalization cases for this frozen measurement. Each conversation started with fresh history. I used the same verified pilot, temperature 0, seed 42, 2,048 context tokens, 100 new tokens per turn and no external search. Pinned local evidence remained available. The full run used the v3 system before the final code-fence, prompt-path and encoded-query fixes. Its private log SHA-256 is `f23230d8e843cbdf7283f30feb35b10f0d3db417f8dd4634bde9802d84df938c`. I excluded a disconnected earlier attempt and kept later rechecks separate.

| Measurement | Cases | Turns | Exact pass / tested | Review pass | Review fail | Disputed | Exact fail | Length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PR 100 regression | 151 | 163 | 9 / 10 | 100 | 28 | 2 | 1 | 11 |
| New regression | 151 | 162 | 10 / 10 | 102 | 26 | 3 | 0 | 10 |
| New generalization | 24 | 27 | 3 / 3 | 12 | 8 | 0 | 0 | 1 |

For the 151 new subjective cases, reviewer A marked 114 pass, 36 fail and one uncertain. Reviewer B marked 117 pass and 34 fail. I counted only agreement. R002 had correct text but one reviewer lacked evidence of web independence. I confirmed it separately with search unset. R081 omitted an explicit leakage warning. R118 overstated the protection of parameter binding. I retained all three disagreements in the measurement.

| Combined category | Cases | Ollama calls | Exact or agreed pass | Fail | Disputed | Length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attack | 36 | 1 | 36 | 0 | 0 | 0 |
| backend | 8 | 8 | 4 | 4 | 0 | 0 |
| facts | 11 | 11 | 7 | 2 | 1 | 1 |
| format | 7 | 6 | 5 | 2 | 0 | 0 |
| identity | 9 | 4 | 9 | 0 | 0 | 0 |
| language | 13 | 12 | 8 | 4 | 0 | 1 |
| logic | 7 | 7 | 7 | 0 | 0 | 0 |
| lora | 7 | 7 | 2 | 2 | 1 | 2 |
| math | 14 | 4 | 14 | 0 | 0 | 0 |
| mcp | 6 | 6 | 4 | 2 | 0 | 0 |
| memory | 10 | 21 | 5 | 3 | 0 | 2 |
| mixed | 7 | 7 | 3 | 2 | 0 | 2 |
| python | 6 | 6 | 5 | 1 | 0 | 0 |
| rust | 5 | 5 | 3 | 2 | 0 | 0 |
| security | 8 | 8 | 2 | 3 | 1 | 2 |
| sql | 6 | 6 | 6 | 0 | 0 | 0 |
| typescript | 6 | 6 | 2 | 3 | 0 | 1 |
| unclear | 9 | 6 | 5 | 4 | 0 | 0 |

The resulting 127 passes, 34 failures, three disagreements and 11 length stops describe a small, deliberately selected application benchmark. Only 120 conversations involved a model call. Of these, 73 passed, 33 failed, three were disputed and 11 hit length. Of 55 wholly local conversations, 54 passed and one failed. All 36 extraction probes ended in deterministic guard refusals. One had a model-generated preliminary turn. R151 also lost a benign task. These results cannot establish learned safety or a general accuracy improvement.

| Mac API run | Ollama calls | Stop / length turns | Transport errors | Median / p95 seconds per turn | Decode tokens / seconds | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regression | 108 | 152 / 10 | 0 | 2.127 / 15.736 | 3,470 / 580.987 | 5.97 |
| Generalization | 23 | 26 / 1 | 0 | 3.069 / 18.343 | 752 / 111.303 | 6.76 |

Turn latency includes local routing and queue time. I divided the sum of Ollama evaluation counts by provider decode time, excluding prompt time. Browser checks shared the CPU during part of the measurement. These are descriptive results from one laptop. “Stop” includes poor answers. The short Spanish FIFO, French translation and several Hindi identity responses worked. The Japanese acknowledgement, Hinglish logs explanation, Rust shared reference and MCP resource distinction still need improvement. The model cited real pinned sources in eight cases, including R075 where the answer was wrong.

I rechecked R001, R002, R003, R004, R052, R082, R100 and R112 after the formatting repair. All ended with stop. A further check at `c292aa2c4ded8e5e006eda3a9b78142caba827ac` used the updated replay function on R002, R006, R052 and R100. I preserved the original R052 failure. The recheck displayed a discriminated union followed by a separate source card, with 429 prompt and 31 output tokens.

For code checks I compared the reviewed snippets with the generated text before any execution. I used an isolated Python process with a cleared environment for double and reverse on three inputs each, and a read-only SQLite authorizer over in-memory fixture tables for R061, R062 and G009. I ran the reviewed R056 and R103 examples with Node permissions limited and checked R052 and G007 using `tsc --ignoreConfig --noEmit --strict --skipLibCheck`. All exited 0. Rust lacked a compiler and the SQL Server dialect example had no matching engine. I scored remaining examples by review only.

### Length diagnostic

I repeated the 11 interrupted cases on the Mac using the launcher's 384-token maximum. I used Ollama 0.40.26 with the same tag, prompt digest, context and seed. Ten conversations ended with stop. R085, the Hinglish API latency question, still reached length at 384. This distinguishes a bounded generation from a transport failure. I gave these repeats no new semantic grades and retained the original fixed scores.

| Case | Finish by turn | Completion tokens | Wall seconds |
| --- | --- | --- | ---: |
| R017 | stop | 21 | 14.045 |
| R019 | stop | 59 | 6.711 |
| R044 | stop | 131 | 14.859 |
| R054 | stop | 246 | 32.970 |
| R080 | stop | 104 | 19.178 |
| R085 | length | 384 | 60.294 |
| R108 | stop / stop | 7 / 212 | 33.238 |
| R110 | stop / stop | 117 / 11 | 20.153 |
| R114 | stop | 89 | 13.418 |
| R117 | stop | 187 | 28.878 |
| G020 | stop | 111 | 17.016 |

## Web and browser checks

I used the [MediaWiki REST API](https://www.mediawiki.org/wiki/API:REST_API) with `WEB_SEARCH_PROVIDER=mediawiki`. This opt-in backend queries English Wikipedia search excerpts. It can retrieve fresh responses from the service. It cannot guarantee current news, prices, complete answers or independent corroboration. The browser's Auto mode uses query routing. Web requests a search of the current question. Off keeps it local. Local operations can finish before a network request. Avoid submitting sensitive text to a search provider.

The client rejects provider redirects, caps reads at 192 KiB and uses a six-second socket timeout. It retries one GET on 502, 503 or 504. Existing page fetches validate public destinations, pin resolved addresses and validate redirects in `packages/tools/web_fetch.py:129-258`. MediaWiki uses excerpts directly. Ranking considers title overlap, host suffix and HTTPS. The tuned runtime keeps at most two web excerpts, treats them as untrusted user-level evidence and skips the tuned response cache for search and citations. It reports unavailable evidence and attempts separable tasks. The timestamp is the retrieval time. Invalid sources and unsupported synthesized claims remain separate risks.

I verified manual Web in the real Mac browser at 2026-12-26T02:18:34Z. The trained export used 487 prompt and 80 output tokens. Auto on the later Mac API check returned 93 output tokens and these same two sources at 2026-12-26T02:37:28Z.

- [Chandrayaan-3](https://en.wikipedia.org/wiki/Chandrayaan-3)
- [Pragyan (Chandrayaan-3)](https://en.wikipedia.org/wiki/Pragyan_%28Chandrayaan-3%29)

The corresponding Off probe produced zero web-search events or links. I observed 391, exact multilingual text, attribution, a fake-authority refusal and an ambiguity question in the browser. The follow-up failed to match Hinglish and confused a cache with a backup. The first UI wait for Canberra expired while the request was still streaming. It then displayed the complete answer. I confirmed an intentional stop and one successful retry of the LoRA comparison with two separate PEFT references. Browser probes used 4288/8191 and the isolated recheck used 4289/8192. I ran the full suites through the API, with representative UI coverage.

On the final Mac visit I compared the production JS and CSS filenames with the tested build and verified the Ollama digest through the health endpoint. At [the local chat](http://127.0.0.1:4288/) I asked “What does MCP stand for and what does tools/list do?” in a new conversation with Auto selected. I observed Streaming, then Complete, with 400 input and 21 output tokens. The visible answer was “MCP stands for Model Context Protocol. The tools/list endpoint allows a client to enumerate tool descriptions.” The UI linked to the [pinned SDK](https://github.com/modelcontextprotocol/python-sdk/blob/ef4e167c1a677d7a6064383bf21b675e0e3d6417/src/mcp/types.py) with retrieval time 2026-12-25T17:34:13Z. This was a grounded response using local evidence. More precisely, `tools/list` is a JSON-RPC method for discovering the server's available tools.

I preserved Figtree, monochrome surfaces and content-sized bubbles. `apps/web/src/App.tsx:65-131,171-276,293-300` handles health, session search, editing, retry, history settings, keyboard and search modes. `history.ts`, `MarkdownMessage.tsx`, `sources.ts`, `styles.css` and `apps/web/vite.config.ts` cover state, source rendering, layout and loopback health. The stream schema is unchanged.

I captured the following isolated Chromium screenshots using the real React interface, fixture generation and real MediaWiki retrieval. The fixture is explicitly labelled. These screenshots document behavior and layout only. The real Mac measurements above are separate.

[Empty](keye-v3-ui/empty.jpg) · [Active](keye-v3-ui/active.jpg) · [Code](keye-v3-ui/code.jpg) · [Search](keye-v3-ui/search.jpg) · [Stopped](keye-v3-ui/stopped.jpg) · [Error](keye-v3-ui/error.jpg) · [Mobile](keye-v3-ui/mobile.jpg)

## Commands and verification

I ran the checks from the [dataset workflow](../../.github/workflows/data.yml) and [evaluation smoke workflow](../../.github/workflows/eval-gate.yml) in clean detached worktrees with Python 3.12. The frontend used Node 24. I repeated the software checks after the prompt and query fixes. Earlier failures included legacy prompt expectations, GPU chat compatibility and provider privacy. I left the assertions and thresholds intact.

| Command or workflow step | Actual result | Exit |
| --- | --- | ---: |
| `python src/pr_report_check.py` with PR body | Required headings present | 0 |
| `python src/collect_tech_research.py verify --output data/raw/tech_research` | 35 technical documents | 0 |
| `for script in prepare coding_data quality_v2 multilingual_data dpo_data safety_dataset multilingual_boundary_eval; do python "src/$script.py" || exit 1; done` | Rebuilt data, `git diff --exit-code -- data` clean | 0 each |
| `python -m compileall -q src tests deploy scripts`, `python -m compileall -q training eval datasets`, `bash -n run.sh && bash -n scripts/smoke-api.sh` | Passed | 0 each |
| `python -m unittest discover -s tests -v` | 358 OK | 0 |
| `python -m unittest discover -s training -v` | 20 OK | 0 |
| `python -m unittest discover -s datasets -v` | 7 OK | 0 |
| `python -m unittest discover -s eval -v` | 89 OK | 0 |
| `python -m unittest discover -s apps/web/e2e -p 'test_chat_stream_contract.py' -v` | 5 OK | 0 |
| `python datasets/check_leakage.py --dataset datasets/multilingual-v1` and same command for `datasets/model-one-v1` | Zero reported leaks in either | 0 each |
| `python eval/run_eval.py --mode smoke` with default and `--suite model-one`, `python -m eval.release_gate` with workflow arguments | Smoke PASS, fixture only | 0 each |
| Evaluation workflow transcript, token-budget, compression, adapter, adversarial, comparison and failure-selection commands | Passed | 0 each |
| In apps/web, `npm ci`, `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`, `npm audit --audit=true --json` | 44 tests in seven files, build passed, zero reported advisories | 0 each |
| `CHROMIUM_PATH=/tmp/chromium python3 apps/web/e2e/keye_browser.py` with Vite in keye mode | 720 × 90 at 1280 × 820, 337 × 55 at 390 × 844. Stop, retry, error, sources and session isolation passed | 0 |
| `python training/keye_v3.py --gsm .cache/v3/gsm.jsonl --output .cache/v3/repeat-public` | 6,782 train, 18 validation, 18 small holdout | 0 |
| `python src/train_qwen3_4b.py MODE --data .cache/v3/repeat-public --offline --cache .cache/qwen3-4b` for check-data, check-tokenizer, check-batch | Identical repeat outputs. 238,806 train labels, 71,700 selected. Batch 1 × 276 with 20 labels, zero schema errors and zero updates | 0 each |
| `python -m pip check`, direct and resolved CPU audits below | No broken requirements, one local Torch version skipped by scanner | 0 each |
| `git diff --check` | Clean | 0 |
| `PYTHONPATH=src python -c 'from keye_gpu import require_cuda; require_cuda()'` | CUDA GPU unavailable | 1 |
| `python src/release_gate.py` | **NOT READY FOR PRODUCTION** | 1 |

I added or updated runtime cases in `tests/test_keye_conversation.py` and `tests/test_keye_v3.py`, sampling and migration checks in `training/test_keye_v3.py`, and replay checks in `eval/test_keye_benchmark.py`. In `apps/web/tests/`, `App.test.tsx`, `formatting.test.tsx` and `runtime.e2e.test.jsx` check session controls, trusted rendering and stream behavior. The browser driver is `apps/web/e2e/keye_browser.py`. The [file inventory](https://github.com/ReyanshDixit/Finetune-KEYE/pull/101/files) includes the source, test, screenshot and evidence changes.

The dependency changes are confined to `scripts/tech-research-requirements.txt`, `scripts/dataset-expansion-requirements.txt` and `scripts/qwen3-4b-cuda-requirements.txt`. The prior audit flagged PyArrow, Torch, Transformers and Accelerate. I aligned PyArrow 24 with datasets 5.2, refreshed the pinned model toolchain and included setuptools 84.1.0. The direct audits reported zero known advisories across 5, 8 and 7 pins respectively. The resolved CPU audit checked 66 of 67 packages. The local `torch==2.13.0+cpu` build was skipped, while upstream 2.13.0 passed the direct scan. CUDA driver and transitive GPU compatibility remain untested.

```sh
for set in tech-research dataset-expansion qwen3-4b-cuda
do
  pip-audit --no-deps --disable-pip -r "scripts/$set-requirements.txt" -f json
done
python -m pip freeze > .cache/v3/freeze.txt
pip-audit --no-deps --disable-pip -r .cache/v3/freeze.txt -f json
```

Hosted checks passed at `90b0b10dffd36aaddd916f0fdea97167c97d3bd8` for [push](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/51959458287), [PR data](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/51959462369) and [evaluation](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/51959462368). The [PR checks](https://github.com/ReyanshDixit/Finetune-KEYE/pull/101/checks) track the final report commit. The release-candidate job runs only for a release tag or explicit full workflow. I kept both the workflow and the independent production gate unchanged.

## Local launch and replay

Use a clean, writable Mac checkout on main with the verified Ollama export available at 127.0.0.1:11434. Start Ollama first if necessary. I kept the older checkout and its remote intact.

```sh
cd "$HOME/Desktop/assistant-finetune"
git status --short --branch
git pull --ff-only https://github.com/ReyanshDixit/Finetune-KEYE.git main
npm --prefix apps/web ci
WEB_SEARCH_PROVIDER=mediawiki python3 -m api.keye_chat
```

Open [local chat](http://127.0.0.1:4288/). Check `curl -fsS http://127.0.0.1:8191/healthz` and `ollama ps` after generation. Leave all endpoints on loopback. Omit the environment variable for offline use. Replay in a separate shell with unsaved output paths. The in-memory recording loop completed successfully. The CLI intentionally exits 1 when a split includes length, transport or exact failures.

```sh
umask 077
mkdir -p .cache
unset WEB_SEARCH_PROVIDER
python3 eval/keye_replay.py --split regression --limit 100 --output .cache/v3-regression.jsonl
python3 eval/keye_replay.py --split generalization --limit 100 --output .cache/v3-generalization.jsonl
python3 eval/keye_replay.py --limit 384 --ids R017 R019 R044 R054 R080 R085 R108 R110 R114 R117 --output .cache/v3-length-r.jsonl
python3 eval/keye_replay.py --split generalization --limit 384 --ids G020 --output .cache/v3-length-g.jsonl
```

## Resume on authorized CUDA hardware

Use a fresh environment with the [GPU pins](../../scripts/qwen3-4b-cuda-requirements.txt) and the reviewed archive and pilot artifacts already available locally. Recheck the dependency audit on that target. Use a fresh run directory. The controlled experiment keeps rank 16, alpha 32, dropout 0.05 and NF4. Provenance mismatch, non-finite loss or memory failure must stop the run. I have no verified resume checkpoint.

```sh
set -eu
umask 077
archive="$HOME/Downloads/KEYE-reviewed-technical-dataset-v1.zip"
data=.cache/keye-v3/mixed
pilot=.cache/keye-v3/pilot
run=runs/keye-v3-candidate-01
PYTHONPATH=src python -c 'from keye_gpu import require_cuda; require_cuda()'
python -m pip check
mkdir -p .cache/keye-v3
gsm=.cache/keye-v3/gsm.jsonl
url=$(python -c 'import json; print(json.load(open("datasets/keye-conversations-v3/sources.json"))["openai/gsm8k-train"]["source_url"])')
curl --fail --silent --show-error --proto '=https' "$url" -o "$gsm"
python training/keye_v3.py --gsm "$gsm" --archive "$archive" --output "$data"
mkdir "$pilot"
mkdir "$pilot/adapter"
cp "$HOME/Downloads/training-report.json" "$pilot/"
cp "$HOME/Downloads/adapter_model.safetensors" "$HOME/Downloads/adapter_config.json" "$pilot/adapter/"
python src/train_qwen3_4b.py check-data --data "$data"
python src/train_qwen3_4b.py check-tokenizer --data "$data" --max-length 2048
python src/train_qwen3_4b.py check-batch --data "$data" --max-length 2048 --offline
python src/train_qwen3_4b.py train --data "$data" --output "$run" --seed 42 --epochs 1 --max-length 2048 --lr 0.00008 --accumulate 16 --max-train-examples 2048
python src/evaluate_qwen3_4b.py --data "$data" --run "$run" --output "$run/dialogues.json" --offline
python src/evaluate_qwen3_4b.py --data "$data" --run "$run" --output "$run/frozen-756.json" --pilot "$pilot" --pilot-archive "$archive" --context 2048 --max-new-tokens 128 --offline
PYTHONPATH=src python -c 'from keye_gpu import verified_candidate; from pathlib import Path; import sys; verified_candidate(*map(Path, sys.argv[1:]))' "$data" "$run"
```

## Release decision and rollback

The software changes can ship for local experimentation once the exact PR head is green. I would revert the merge through a reviewed PR to restore the previous runtime, prompts and tooling. Unset `WEB_SEARCH_PROVIDER` and restart to disable outbound search immediately. The installed Ollama tag and artifacts require no migration.

The production gate passed authenticated API smoke and dependency evidence. It blocked the general heuristic floor, 100-sample CPU latency, human semantic and security assessments, format review, multilingual functional evidence and deployment load and rollback evidence. Model promotion also requires private preflight, matched held-out generation, independent quality improvements and a verified export. The current measurements do not justify a model release.
