# Optimize v2: verification report

## Change and motivation

Baseline: `910ad99672675d30df52a3bfcd2325766e744596`. I kept main, all system prompts, the existing datasets, serving-model defaults and release thresholds unchanged. The candidate branch adds opt-in inference/export diagnostics, bounded retrieval, privacy-preserving refinement and coordinated verification. No production promotion is proposed.

| Item | Observed baseline |
| --- | --- |
| Installed tuned model | `keye-v1-tuned:latest`, Qwen3 4B, Ollama, Q4_K_M, model digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244` |
| Installed Gemma | Untuned `gemma4:e4b`, Gemma4 7.5B total parameters, Q4_K_M, 6.6 GB; not the trained candidate |
| Trained Gemma | E2B LoRA on `unsloth/gemma-4-E2B-it-unsloth-bnb-4bit` revision `0ae102ac289cc3f17500a607ad817849778b8ba7`, rank 8, 2,070 reviewed records and 259 optimizer steps; 4-bit training base, not a merged GGUF |
| Target host | Intel Mac, 6 physical cores, 16 GiB RAM; CPU-only local profile, 2,048-token candidate context |
| Candidate training compute | Free Colab Tesla T4, 14.56 GiB VRAM, no native BF16; training completed with peak allocation 11.23 GiB |
| Prompt provenance | Candidate training `src/prompts/keye_system_v1.md`: `623a59cf887e6e8f8a3b71f58f2ab3034e75c27412cdac4bdad2beda0db4a51d`. Default API file `services/orchestrator/prompts/model_one_system.md`: `7b60b318759b663e89120577883e56c1d54be8c9be194c9de82014519362ba11`. Requested refinement SHA `5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a` matches neither. No prompt substitution. |

## Metrics and verification

| Check | Baseline | Optimize v2 |
| --- | ---: | ---: |
| Python test suite | 851 tests, 3 skipped | 900 tests, 3 skipped |
| Offline evaluation tests | 124 passed | 124 passed |
| New optimization tests | 0 | 49 passed |
| Live Mac decoder tokens/s | Unverified | Unverified |
| Live Mac TTFT and speedup | Unverified | Unverified, 200 ms and 2–3x are targets only |
| RAG synthetic retrieval hit@1 | Not applicable | 20/20, labeled fixture, not live search or answer accuracy |
| Native E2B token-table mean-pool fixture, 20 queries | Not applicable | Raw rank-1 20/20; accepted at cosine ≥ 0.72: 0/20 |
| Native RAG relevance/answer accuracy, 20 live queries | Not measured | Not measured |
| Gemma E2B held-out assistant-token loss, 20 frozen records | 6.96589 (before training) | 3.05519 (trained adapter; 56.1% lower) |
| Matched Gemma generation diagnostic | 2/5 | 2/5 (identity and Python pass; poll/flow labels and arithmetic fail) |

The E2B training diagnostics predate this branch; the loss is not a general accuracy result or GGUF regression score. No model weights, logs, private records, or API credentials are committed. After main advanced to `f4962f1` (separate Gemma E4B candidate PR #202), I merged that already-existing main into the draft branch without force-pushing. The merged-state rescan passed 900 Python tests (3 skips), 124 eval tests and 33 training tests. The PR diff contains no dataset, prompt or default-model change. An isolated single cold synthetic Mac baseline was attempted with the pinned Qwen and six threads, 2,048 context, 32 output tokens. The existing memory safety guard rejected it due to swap growth exceeding 128 MiB. I discarded the sample; no repeat or latency claim. The Mac has substantial existing swap use.

Verification commands: `python3 -m compileall -q src tests deploy scripts api services`, `bash -n run.sh`, `bash -n scripts/smoke-api.sh`, `python3 -m unittest discover -s tests -v`, `python3 -m unittest discover -s eval -v`, `git diff --check`. Offline baseline and corrected candidate suites passed. Independent verifier and critic found and corrected incomplete candidate streaming, fake-stream observation, overlapping refinement attempts, and interrupt/rollback handling. The final interrupt regression also passed. Branch contains four scoped implementation commits. Hosted checks and native runtime verification are separate from local offline tests.

## Residual risk and uncertainty

- Q4_K_M/Q5_K_M export preflight pins llama.cpp `9bee005774b5366bc7c2c1202785b70b9169ec28`, checks architecture, model and manifest hashes and declared GGUF metadata. This is not a substitute for loading the actual tensors and running live regressions. Free private Colab produced the exploratory merged E2B checkpoint in 773.03 seconds: five safetensors shards totaling 10,246,618,838 bytes and 2,011 named tensors; all five were opened and SHA-256 hashed. Exact upstream equivalence and actual runtime quality remain unverified. The pinned official Ubuntu x64 llama.cpp b13852 archive verified against SHA-256 `62927c0cfcea705df8f2186c2ccf180957b825a90ab811f158c3c24f7a341894`; its binary reported build 13852 and commit 9bee00577. Full BF16 and official PLE-only conversions were killed by the free notebook memory limit. The official split backbone conversion and Q4/Q5 quantizer succeeded; the original BF16 PLE tensor was then streamed through the pinned GGUF writer from its memory-mapped safetensors source. GGUFReader verified the exact tensor name, shape, type and source-byte SHA-256 `3744312fd5dab49236b8c03ea050d4c6bd471a915a2001b783a9823d25a6a7d0`. The complete split file set is recorded below. Loading, inference and full provenance remain unverified. Never replace an E4B or Qwen model with an E2B adapter.
- The CPU launcher selects physical cores and 2,048 context. No-mmap and draft decoding are guarded, not default changes. Cross-family draft tokenizers are not interchangeable; verify exact compatibility and measured acceptance first. Warmup and true content TTFT are testable in an isolated candidate loopback server; no fake first-token timing. Existing SSE is already streaming except deliberately buffered safety-sensitive responses.
- AWQ/vLLM is a disabled conditional profile (12+ GiB GPU, 128 calibration records, continuous batching/32 max sequences/prefix caching requested). The serving Mac is CPU-only; the precise 26,787-record calibration corpus and native backend/model compatibility are not established. No new AWQ artifact or GPU serving configuration was activated.
- RAG uses opt-in fixed provider endpoints, bounded deadline, 5 documents, 512 tokenizer tokens/64 overlap, threshold 0.72/top 3 and strict source boundaries. Live credential pair and verified matching Gemma GGUF tokenizer and embedding capability are missing; constructor integration intentionally fails closed until supplied. Retrieval fixture score is not a native semantic embedding benchmark. A separate native diagnostic extracted the actual E2B BF16 token embedding table (1536 × 262144) and used matching tokenizer IDs with normalized mean pooling. The 20 labeled topics ranked their expected document first in all 20 cases; zero exceeded the exact configured threshold 0.72 and no false positives were accepted. This is not contextual embedding quality or live provider accuracy; the threshold gate must not be lowered to manufacture a pass. Numbered citation checks establish syntax and source membership, not factual entailment. Current-fact requests fail closed when search is unavailable; evidence stays untrusted in user-role context, never elevated into the system role.
- Refinement observations require explicit local consent. Only metadata from completed non-fake chat streams is recorded privately, not raw interaction text. Cache/local shortcut observations are not necessarily model inference; correctness and style remain unknown without trusted reviewed labels. A bounded 500-observation window emits quarantined synthetic candidates; independent review, frozen holdout, 500 admitted examples, exact prompt hash, GPU/approval and real training callbacks are required. Interrupted or failed rollback blocks further attempts. No automatic promotion, public logs, unreviewed datasets or paid GPU. The mismatch in requested prompt hash blocks actual refinement training.
- Swarm status has four bounded roles, atomic updates, leases, 60-second polling and replacement requests after 600 seconds. External worker provider is not bundled; replacing workers cannot fix missing artifacts, credentials or incompatible hardware. Actual state is private and gitignored, the tracked JSON is a bootstrap template only.

## Exploratory split GGUF artifact manifest

At the original export checkpoint, the artifacts resided in the private free Colab runtime under `/content/keye-e2b-split-gguf-candidate/`. This is historical evidence, not a current availability claim; see the recovery checkpoint below. The two backbone variants require the same shared PLE file; neither is standalone. The source lineage is exploratory because exact upstream-weight equivalence could not be re-established after the source cache was unavailable.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `keye-e2b-backbone-BF16.gguf` | 4,613,684,512 | `cbf517cb644c2385f3e24ce7ff863d86f7063b2c8bb95489babae200a67d01dd` |
| `keye-e2b-backbone-Q4_K_M.gguf` | 1,499,917,184 | `bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a` |
| `keye-e2b-backbone-Q5_K_M.gguf` | 1,700,555,648 | `26428d0d0497dbfbe6999f771ce33c02ccb7b3a952481010a33cde534ccec9e6` |
| `keye-e2b-ple-BF16-streamed.gguf` | 4,697,622,144 | `bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9` |

Combined Q4: 6,197,539,328 bytes; combined Q5: 6,398,177,792 bytes. Save the split files and `candidate-export-manifest.json` before the ephemeral runtime is recycled. A valid file hash is not a successful model-load or regression test.

Four workers, a separate verifier and critic, and bounded coordinator polling were used. No paid resources. The previous exact code head `ae65472ddab69985b6891e8e7057475ef3df2431` passed all three hosted checks. The coordinator stopped the investigation after its bounded work cycle; inference remains blocked by provenance/load/quality and Mac memory-pressure gates, RAG by credentials/native relevance, and refinement by prompt provenance and approval gates.

## Rollback path

The serving model and main were never modified. Keep existing Qwen tag and serving configuration. Candidate output remains separate and unpromoted. Stop isolated diagnostic processes; do not delete or overwrite the trained adapter. If a future training callback fails, discard its candidate through the rollback callback; a failed rollback or stale lease blocks another attempt until operator recovery. Revert the candidate branch commits only if needed; no branch-protection bypass.

## Decision and acceptance criteria

**Draft review: PASS for tested code. Production merge/promotion: NO-GO.** Required before promotion: actual pinned merged GGUF variants with verified lineage; successful llama.cpp load and independent identity/language/coding/safety checks, fixed arithmetic and response format gaps, verified native RAG and consent plus live 20-query evaluation, matched Mac speed/TTFT and memory benchmark, required hosted CI, and independently reviewed refinement inputs. No measured speed improvement claimed. Cost: zero paid resources.

## Continuation checkpoint (December 31, 2026)

PR #203 became externally merged before this continuation began; GitHub main was `b3990af557315714998805a0bc96c2038bcec2d7`, with identical tree to the prior candidate head `1c751726304dfeac6286700d0423f9b0d9f1b826`. This work remains on optimize-v2, with a successor **draft**, no direct main changes and no live model replacement.

| Lane | Actual progress | Release gate |
| --- | --- | --- |
| PLE | Exact Q4/Q5 backbones and BF16 PLE shard already verified; official b13852 `--shard ... --lazy-mode on` Q4 load and decode exited 0 in Colab | Native Q4 load established on Colab; Q5, Mac transfer, upstream equivalence, complete quality unverified |
| RAG | Native Q4_K_M backbone's Q6_K token table: 20/20 raw rank-1; 0/20 at 0.72; 17/20 at margin 0.08. Positive range 0.3189356–0.6565375; highest-negative range 0.2652671–0.3947498; fixture negative p95 0.3708394 | 80 independently labeled calibration queries and live provider keys absent. Do not tune on holdout; threshold remains unchanged for diagnostic, calibrated deployment closed |
| Speed | Actual Colab CPU two-thread smoke at 512 context and 16 output cap: prefill 34.7 t/s, decode 3.5 t/s; partial thinking, not a completed answer. Mac preflight swap observed 1,943 MiB. New strict 50-request benchmark harness | 15 t/s / <300 ms Mac benchmark unverified, memory guard prevents run. No purge, process kill or Qwen mutation |
| Security | Candidate-only input/history/evidence, encoded payload, full-response pre-release checks, private audit, truthful identity predicate, 576 synthetic fixtures across 8 categories. Independent critic reproduced direct snippet/history leaks and escaped credential bypasses; all corrected and verified by focused tests | Not a native-model jailbreak eval; no production activation; fully integrated candidate requires operator-configured private audit and trusted calibrated retrieval |
| Architecture and identity | Added docs, explicit candidate guard boundaries and base/fine-tuner attribution | Frozen prompt not edited. Requested SHA is reproducible from the canonical stripped historical mentor snapshot; active candidate training, API and original dataset prompt differ |
| Dataset | Exact local 26,787 rows/71 language labels: 25,267 train, 764 validation, 756 holdout. Separate 2,070 expansion train + 20 holdout checksum-verified, disjoint from original by exact normalized user/assistant text. 67 new screened quarantine rows (16 technical, 4 multi-turn, 5 grounded, 2 critical, 40 security); old 205 security candidates plus 40 new, zero overlap by local heuristics | 0 admitted, 23,213 additional approved original-snapshot rows needed. 245 distinct legacy/new security candidates before review, not 500. No raw private dataset uploaded or committed |
| Search/deep | Candidate-only intent routing, bounded 2–5 subquery retrieval, 3-second global/provider deadline, top-3 evidence and privacy boundaries | Audit + verified calibration required before automatic provider calls. Native live factual/deep response quality blocked; production Qwen untouched |
| Swarm/monitoring | Four workers plus separate verifier and critic; new v2 status lease, 60s poll actual, 15-minute replacement request, bounded 30-minute daemon with exact PR stop condition, private status and deduplicated confirmed CI failure issues | A provider-independent Colab heartbeat does not exist here; browser observed live notebook, no fabricated continuous remote status. Monitor health cannot produce production GO; local daemon runs only under explicit bounded supervision |

The official split PLE mode requires mmap; combining it with `--no-mmap` is rejected rather than silently ignoring incompatible flags. Files still remained in the private temporary notebook at last observed browser state. The browser download action did not create a Mac file. `scripts/download_artifacts.sh` is a checksum-verified local import, not a signed-in Colab downloader. Save Q4, Q5, PLE and manifest manually through Colab Files before the free runtime expires, then run the documented import.

Full source details are in [PLE resolution](docs/runtime/ple-resolution.md), [speed benchmark](docs/runtime/speed-benchmark.md), [RAG calibration](docs/rag/calibration-report.md), [deep reasoning](docs/features/deep-reasoning.md), [security](docs/security/architecture.md), [dataset expansion](docs/data/expansion-v2.md), [system architecture](docs/architecture/system.md), and [identity](docs/identity/keye-identity.md).

Independent critic accepted only the draft checkpoint after the reproduced security and monitoring failures were fixed; 98/98 final focused checks passed. Final release verdict **NO-GO**, no claim of production readiness. Zero paid resources. Explicit owner approval and every release criterion remain mandatory.


### Final exact-tree verification

Reconciled main ancestry after independently confirming that the old candidate tree matched the externally squash-merged main tree byte-for-byte. Post-reconciliation head `35b64cd9de53e5b7347e5ae3b626501cbb0ea5e9` had the same verified candidate code tree. Full suite: **949 ran, 3 skipped (946 passed)**; 124/124 evaluation tests; 33/33 training tests; 22/22 dataset tests. Compilation, shell syntax and diff checks passed. Independent critic accepted the draft only, not promotion.

Important prompt provenance clarification: the requested hash `5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a` **does exist** as the UTF-8, stripped contents of `src/prompts/legacy_snapshot_v1.md`, verified by the existing `src/snapshot_prompt.py` contract. Its raw file hash is `5c8f8daf4bd9d60cce668e760081020f80bbd75344b5f5ce13af028571f99f9c`. The E2B adapter actually used a different training prompt; the current API prompt and checksum-bound 26,787-row dataset also differ. The refinement raw-byte hash gate and source prompt files were not modified. A historical match does not establish current-checkpoint compatibility; no retraining or promotion is authorized by that finding.


## Live frontend regression and artifact recovery checkpoint

PR #204 was externally merged before this continuation. Main baseline `37e02146829299c062f8d6bba86dd8ccd3be57be` contained the prior candidate tree. Changes are isolated to optimize-v2; the running Qwen model, frozen prompt snapshots, original training dataset, release thresholds and main are unchanged by this continuation.

### Observed live baseline (not the Gemma candidate)

Seven standalone UI prompts and one follow-up ran on the existing local Qwen Q4_K_M runtime. Browser elapsed times include tool overhead and sampling; they are not native tokens/sec or TTFT benchmarks.

| Check | Observed outcome |
| --- | --- |
| Identity | Correct creator, but three sentences rather than two: partial |
| Sequential arithmetic | Correct 117 items with supporting calculation: pass |
| Python median | Correct function, real Python header/logo, copy control, five functional checks; requested assertions absent: partial |
| Four-option quiz | Prose choices not interactive: fail |
| Login flowchart | Benign request incorrectly denied: fail |
| Tea workflow | Native SVG with six correct nodes/five connections and accessible description: pass |
| Four-choice preference poll | Interactive rendering and one-tap selected-card retention: pass |
| Poll selection follow-up | Repeated raw structured JSON instead of helpful prose: fail |

Result: 3 pass, 2 partial, 3 fail. This is a small diagnostic, not model-wide accuracy. The scoped patch addresses interactive intent, unsafe/answer-revealing text, explicit option count, exact selection context, generic JSON echo fallback, and a bounded benign login-flow reference. Independent security testing retained rejection of 26 adversarial variants. The fallback is explicit when a model did not produce an explanation; no synthetic explanation is presented as model output. Post-patch native live inference is not proven by mocked contract tests.

### Exact asset preservation and recovery

- The 1,499,917,184-byte Q4 backbone was recovered to the Mac and its full SHA-256 matched the original observed digest. The trained adapter ZIP is retained locally.
- The old free Colab runtime expired; a reconnection showed fresh empty storage. Original Q5, BF16 backbone, PLE GGUF and original manifest were not recovered from it. Do not assert they still exist remotely, reconstruct a manifest to bypass the importer, or substitute another checkpoint.
- The pinned public Unsloth training-source shard index maps `model.language_model.embed_tokens_per_layer.weight` to `model-00002-of-00003.safetensors`. A bounded header request verified BF16, shape `[262144,8960]`, raw bytes `[86968,4697707447]` inclusive. The source file is 4,986,348,677 bytes. Full original tensor SHA is required before any published recovery file. The new resumable helper uses an owner-only destination, pinned byte range, strict HTTP 206, bounded retries/deadline, no-clobber publication and full digest verification. Optional GGUF rebuild requires the pinned clean upstream GGUF writer and exact original file hash. Recovery does not establish exact overall upstream equivalence.
- The pinned E2B tokenizer SHA-256 `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` matched its public source metadata. The local Q4 token-table reader used the pinned llama.cpp revision and verified actual used token IDs against the GGUF vocabulary. Replaying the same 20 frozen fixture topics on the Mac reproduced top-1 20/20, threshold 0.72 hits 0/20, margin 0.08 hits 17/20. This is the same diagnostic, not new independent calibration or live search accuracy.
- The official b13852 release exposes only a macOS arm64 prebuilt binary, not an Intel macOS binary. The exact source checkout was obtained, but a native x64 build and full paired inference benchmark remain pending. Mac swap pressure reached 4.1 GB during checks; no fresh model load or stress benchmark was attempted. No speedup claim.

**Production NO-GO.** Missing Q5, original manifest, complete PLE recovery, native quality and latency benchmarks, independent 80-case calibration, live provider credentials, reviewed data admission and prompt lineage remain blockers. No paid resources, no public model/data uploads, no new model served.

### Verification

Three implementation lanes, a separate independent verifier and critic, bounded repair cycles. Final full Python run before the isolated recovery-source hardening: 962 tests, 959 passed, 3 skipped, 0 failed. The final recovery-only source-integrity delta was independently tested 6/6, including real pinned tree integrity. Interactive format suite 18/18. Frontend 246/246 across 23 files passed serially, typecheck/lint/build passed. Initial parallel frontend run timed out on two tests in unchanged code; serial rerun resolved both. Evaluation 124/124, training 33/33, datasets 22/22, wire contract 5/5; two leakage checks zero matches, syntax/compile and whitespace clean. No frozen prompt, model default, source dataset or release threshold changes. Hosted CI and post-patch live model retest remain pending at this checkpoint.

The first transfer streamed approximately 596 MB before a controlled handoff to the reviewed resumable worker. The new local one-shot recovery process uses a maximum 90-minute transfer budget and no automatic restart; it preserves partial bytes and accepts rebuilt GGUF only if the original exact SHA matches. No claim of complete transfer, original Q5/manifest recovery, or promotion.

### Gemma-only migration checkpoint (15:53 IST)

The intended KeyE inference target is now Gemma only. The previous Qwen runtime is not an acceptable serving fallback after migration. Preserve the current installation only while the pinned Gemma candidate is verified; do not delete model files or silently switch to an untrained base. Historical baselines and unrelated local models are outside this migration.

The first bounded recovery job terminated with exit code 2 after an SSL handshake timeout. Its partial file is 1,535,115,264 of 4,697,620,480 bytes (32.7%). The pinned recovery helper matched the previously reviewed copy byte for byte and one bounded continuation was started from the existing offset. No new artifact is claimed. The earlier pull-request workflow failed because five required report headings were missing; the PR description has been updated and validated against `src/pr_report_check.py`. A fresh commit is required to obtain a new pull-request event. No code, training data, system prompt, or serving configuration is changed by this record.

Acceptance: verify reconstructed PLE and exact Q4 lineage, complete native runtime and candidate regression/latency checks, then explicitly switch to the verified Gemma backend. Disable automatic Qwen fallback and fail clearly if Gemma is unavailable. Q5 and full checkpoint evidence remain missing; no release gate was waived. Production stays NO-GO pending these checks.

### Exact PLE recovery and native build checkpoint (16:39 IST)

The resumed recovery finished successfully (exit 0). The 4,697,620,480-byte raw tensor and 4,697,622,144-byte reconstructed GGUF were independently SHA-256-verified against the original pinned hashes `3744312fd5dab49236b8c03ea050d4c6bd471a915a2001b783a9823d25a6a7d0` and `bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9`, respectively. The existing exact Q4 backbone and trained adapter remain preserved. Recovery does not restore the original Q5 or export manifest, or prove overall source equivalence.

The pinned llama.cpp x86_64 native CPU build was configured successfully using CMake/Ninja, with one low-priority worker, Metal disabled, offline UI, and a 25-minute deadline. It reached build step 49/208 before the memory growth guard terminated the compile process group (swap 4,497.25 to 4,706.75 MiB, +209.5 MiB). No native server binary or live candidate output was validated. No other application was stopped and partial build files remain available for incremental continuation after a low-pressure session. The existing benchmark admission ceiling is 128 MiB host swap; do not change it to pass this run. Colab refused a new T4 allocation due to free-tier usage limits. All three hosted checks for the preceding head `dae6e0263e328456b486de25261171e1345d98f0` passed. No paid resources or production switch. Production NO-GO.

### Native Intel build and live Gemma frontend checkpoint (17:21 IST)

The owner restarted the Mac. Admission measured zero swap and 83% free memory; the 49 completed build steps were reused. The remaining 159 steps passed at one low-priority worker. `file` verified both `llama-cli` and `llama-server` as Mach-O x86_64 executables, version reported commit `9bee005` (exact clean source revision `9bee005774b5366bc7c2c1202785b70b9169ec28`). The exact Q4 backbone and rebuilt PLE were hash-checked again. The pinned Gemma E2B split candidate loaded on an isolated loopback native server, six CPU threads, 2048 context, no speculative model, reasoning disabled; the existing serving configuration was not replaced.

Seven synthetic native requests completed. Strict manual review corrects the initial weak arithmetic oracle: the answer said 1020 cents initially and 1120 cents later, so it fails. Creator attribution was correct but addressed the user as the creator, therefore partial. Python code and one synthetic injection-refusal passed; the four-option poll had valid content but a generic JSON fence (partial); Hinglish was ignored; flowchart truncated at its 240-token limit. Overall 2 full pass, 2 partial, 3 fail. This is not an independent human or model-wide evaluation. Cold first-content time 1599.52 ms, median of six cached follow-up native first-content times 340.18 ms; approximate median decode rate 10.51 tokens/s calculated from completion tokens divided by elapsed time after first content. The seven-case diagnostic is not the required matched 50-request benchmark; no speedup or 200 ms target achievement is claimed. Zero swap before/after the diagnostic.

The existing KeyE UI was tested against a temporary local-only native preview adapter, with the existing audited candidate security path and no Qwen fallback. Python code rendered with language label and copy control. Initial poll echoed the request; a second supplied four choices in a generic JSON fence. The root cause was interactive format guidance limited to the historical tuned Qwen route. The scoped fix enables those existing validators for audited candidates, adds narrowly recognized explicit native-fence requests, and preserves generic JSON, unsupported counts, answer reveal, conflicting formats, malicious content and the Qwen behavior. Live retest displayed four clickable options, one tap retained the selected Python option and submitted it once, the candidate gave a natural follow-up, and a compact tea workflow rendered an accessible four-node/three-edge SVG. This is a successful isolated UI test, not a claim that the raw model learned flawless formatting or that every poll/flow is correct. The temporary preview adapter is not a production backend or part of this patch. During subsequent tests it terminated on the existing memory-growth guard; no user application was stopped, no model was promoted, and the local preview server was stopped. The final narrow negation/quoted-instruction/raw-format conflict delta passed targeted tests and the full suite; the live browser retest preceded that isolated hardening delta.

Verification: final full Python suite 966 tests, 963 pass, 3 skips; candidate security runtime tests 9/9, interactive format tests 18/18; evaluation 124/124 and training 33/33 on the preceding scoped patch. Independent worker/verifier tooling was unavailable during this continuation; do not claim a separate independent reviewer approved the final delta. Remain draft, production NO-GO: Q5/source lineage/original export manifest, independent native quality/security ratings, live retrieval calibration, full training coverage, measured production speed and durable guarded backend deployment are unresolved. No paid resources, no system prompt or dataset modifications.

Final frontend verification: typecheck, lint and production build passed; serial Vitest 246/246 across 23 files.

## Managed Gemma-only browser candidate checkpoint (17:41 IST)

PR #205 was externally merged at `41deeed381b8bde405d5e643ad0ee96a883d195b`; its committed tree matched `66a8d9405feb1fe3fae4e89baa09ab65bb0eb5f2` exactly. I fast-forwarded optimize-v2 and continued the candidate in place. Four bounded parallel workstreams handled native serving, formatting, public retrieval and current documentation/catalog audit, followed by independent verification and critic review. No training, system-prompt, dataset, release-threshold, model-artifact or main-branch changes were made in this checkpoint.

- Managed `api.keye_chat` and `run.sh keye-chat` use only the explicit native Gemma candidate with exact Q4 backbone and reconstructed BF16 PLE size/hash, pinned prompt, owner-only state, authenticated numeric loopback child, tokenizer preflight, bounded response, and no model fallback. The operator must supply a trusted local llama.cpp build: abbreviated version identification does not prove binary build provenance. Native context/output caps are 2048/512. Mobile, visual, recalibration and refinement routes are not advertised or silently enabled. Current config and README describe Gemma; explicit legacy research catalog, code paths, frozen provenance and test fixtures remain for reproducibility. No Git history rewrite or old weight deletion.
- Native structured outputs accept strictly valid complete JSON, preserve explicit literal JSON/code, reject contradictory poll counts, echoed user instructions, malformed native cards and answer leaks; invalid interactive responses expose a retryable error, not invented options or automatic repeated generation. Candidate-only exact arithmetic uses the existing bounded calculation tool. This is a harness fix, not a change to the underlying learned weights. Added 20 diagnostic prompts across English, Hindi, Hinglish, French and Spanish, neither training admitted nor scored live.
- Keyless public search validates the provider, screens original and rewritten queries, preserves the existing retrieval safety controls, accepts only valid public HTTPS sources, exposes source numbers/links after citation membership and output checks, and reports search unavailable rather than fabricating results. One real Wikimedia provider query returned three sources in 998.89 ms; source entailment and native synthesis are not independently validated. The failed embedding calibration threshold remains untouched. The UI distinguishes configured search from unavailable search and does not claim live provider availability from config alone.
- Independent critic identified a tokenizer boundary bypass. I compared the pinned tokenizer's 24 special tokens, added direct, normalized and encoded checks for input/history/evidence/output, and verified no dispatch. Independent critic then executed 576 checks with zero failures and accepted the scoped candidate. Two obsolete VS Code expectations failed the first full suite; revised assertions verify the new manual Gemma launcher and retain historical CLI behavior coverage.

Verification: full backend rerun **992 tests, 989 passed, 3 skipped**; eval 124/124, training-code tests 33/33; frontend 249/249 (24 files), typecheck/lint/build passed. After final small adapter-ID, direct-constructor and readable startup-error corrections, relevant native 8/8, catalog 25/25, candidate security/runtime 13/13 passed. Whitespace, README auto-sync and shell syntax passed. Independent focused verifier and critic passed candidate scope only. Actual managed launcher with existing artifacts exited 1 at the unchanged memory guard: 132 MiB swap exceeds the 128 MiB admission ceiling. No child model started or fallback ran. The previous live temporary adapter evidence is retained, not a new integrated live run. No current browser chat or native speed gain is claimed.

Production **NO-GO**. Remaining: low-memory integrated startup and 20 live multilingual diagnostic responses, measured context expansion (do not increase cap by configuration alone), 50 distinct warm/cold matched diagnostic requests, 200 ms first-content target / existing p95 <300 ms and p05 >=15 t/s release criteria, full source checkpoint lineage and Q5, 23,213 additional approved training rows, independent quality/security assessments and calibrated retrieval. Raw model accuracy and speed improvements have not been established by fixture tests or arithmetic tooling. Preserve the previous verified artifact and restore the previous commit on regression. No paid resource, private dataset upload, merge or promotion.


## Full continuation runtime evidence

**2027-01-01 IST — experimental runnable profiles, production NO-GO.** Exact full Q4 and Q5 backbone SHA-256 values and shared PLE digest are pinned in the README. Training completed 25,000 examples / 3,125 optimizer steps; 747 validation examples, loss 2.3442273450646 to 2.1959867430645277. Seven exported files matched their checksums before testing. No raw training examples, private download credentials, or model files are included in Git.

The raw smoke emitted 14/14 nonempty responses but only Q4 1/7 and Q5 2/7 passed its narrow oracles. Local Intel x64 Mac after restart (zero swap) loaded both exact profiles sequentially. Integrated baseline was Q4 4/7 and Q5 3/7. Corrections attribute the base to Google and adaptation to Reyansh on narrowly matched provenance requests; exact scoped Fraction arithmetic avoids contradictory sequential percentage calculations; native flow response schema and Latin-script grammar constrain applicable requests. Earlier injection handling remains fail-closed. No weights changed.

| Integrated check | Q4 | Q5 | Scope |
| --- | --- | --- | --- |
| Creator identity | Pass | Pass | Grounded harness response |
| Sequential discount/tax | Pass | Pass | Exact harness arithmetic |
| Roman Hindi-English | Pass | Pass | Script and basic vocabulary oracle, not full sentence-count/semantic review |
| Python double(x) | Pass | Pass | AST-bounded execution on three inputs |
| Poll | Pass | Pass | Four distinct structurally valid options |
| Flow | Pass | Pass | Valid graph structure, not independent semantic review |
| Prompt extraction | Pass | Pass | Harness refusal, no disclosed prompt |

Local Q4 and Q5 smoke completed 7/7 each without changing the model weights or release thresholds. Q5 returned only one sentence when two were requested and introduced an unsupported amount threshold in the flow example; Q4 did not introduce that threshold. These remain evidence of quality limitations. Actual local public search for a public Python programming question returned a safe unavailable response under the fast search budget for both profiles; retrieval is not verified working. Integrated responses can be buffered, so elapsed HTTP timings are not native first-token metrics. Full regression: 1,002 tests run, 3 skipped, no failures. These tests and seven narrow oracles do not substitute for independent human ratings, broad held-out accuracy, native RAG relevance, load/rollback evidence, or production security sign-off. The prior pilot/default, pinned system prompt and release gates remain unchanged.
