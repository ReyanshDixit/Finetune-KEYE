<div align="center">

# KeyE

Fine-tuned Gemma, local inference, and evidence-grounded chat.

[Start KeyE](#quick-start) · [Architecture](#architecture) · [Training](#fine-tuning-and-long-context) · [Benchmarks](#benchmarks) · [Security](#security-evaluation)

</div>

KeyE is a local-first multilingual engineering assistant built on Gemma 4 E2B. The screened 25,000-example continuation has been trained, exported to Q4_K_M and Q5_K_M, and tested in the local React chat workspace. Gemma is the sole supported release family. Older research evidence is not an alternative supported deployment. No model weights or credentials are distributed in this repository.

**Release status: NO-GO for production.** The new throughput profiles, wider-context continuation, real-corpus calibration and independent live quality/security gates are not qualified until actual hardware measurements and training evidence are available.

## Quick start

Prerequisites: Python 3.11+, Node 24/npm, the exact private fine-tuned artifacts and pinned native `llama-server` built for the supported macOS host. The native backend checks the model hash, prompt, memory, process and loopback endpoint before use. It does not fall back to a different model.

```sh
git clone https://github.com/ReyanshDixit/Finetune-KEYE.git
cd Finetune-KEYE
./run.sh start --install
```

Open [localhost:4288](http://127.0.0.1:4288/). Choose **KeyE Q4** or **KeyE Q5** in the composer once both backbone paths are configured; one model is loaded at a time. Start Q5 directly with `./run.sh start --profile full-q5`. Stop with Ctrl+C. The GitHub page does not host the private model; it launches only on the operator's machine.

Create an owner-only `~/.config/keye/launcher.json` with actual absolute paths outside the repository:

```json
{
  "server": "/absolute/path/to/llama-server",
  "full-q4": "/absolute/path/to/keye-gemma-e2b-full-Q4_K_M.gguf",
  "full-q5": "/absolute/path/to/keye-gemma-e2b-full-Q5_K_M.gguf",
  "ple": "/absolute/path/to/keye-e2b-ple-BF16-streamed.gguf",
  "state": "/absolute/path/to/private-keye-state"
}
```

```sh
chmod 600 "$HOME/.config/keye/launcher.json"
./run.sh start --verify-only
./run.sh start --profile full-q5 --verify-only
```

Use the pinned [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/9bee005774b5366bc7c2c1202785b70b9169ec28), or build it in a distinct checkout on the supported Intel Mac with Xcode command-line tools and CMake installed:

```sh
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout --detach 9bee005774b5366bc7c2c1202785b70b9169ec28
cmake -S ../llama.cpp -B ../llama.cpp/build -DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build ../llama.cpp/build --target llama-server -j 2
```

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Full Q4_K_M backbone | 1,499,911,200 | `1a5ebdb1acced20c49717fe9111462562b95363ac9855029e94a24aea5a6d4f6` |
| Full Q5_K_M backbone | 1,700,549,664 | `6c3b7c99c838dbc0549faa591719f6e0f8a3fd5b55bf90d0891e9eeab2a7b8bc` |
| Shared BF16 PLE | 4,697,622,144 | `bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9` |

The authorized owner must supply their exact private export, not a public unadapted base model. If recovering the shared PLE, follow the [verified PLE procedure](docs/runtime/ple-resolution.md). Do not commit model files or credentials.

## Architecture

```mermaid
flowchart LR
    U[React Chat] --> A[Python API]
    A --> G[Admission and security guard]
    G --> R{Public factual query?}
    R -->|No| M[Fine-tuned Gemma native runtime]
    R -->|Yes| K[Local Wikimedia index]
    K --> C{Calibrated confidence}
    C -->|Hit| E[Bounded untrusted evidence]
    C -->|Miss, web permitted| S[SearXNG / Mwmbl / Wikipedia]
    S --> E
    E --> M
    M --> V[Output and citation validation]
    V --> U
```

The one-slot native server owns the selected model; the harness bounds context, generation, retries and tool use. Private attachments and conversation history are not sent to search providers. Only evidence-supported outputs are admitted on the grounded path.

## Fine-tuning and long context

The existing screened E2B candidate was fine-tuned on 25,000 examples, with 747 validation examples and 3,125 optimizer steps. The recorded validation loss moved from 2.3442 to 2.1960. The LoRA/QLoRA adapter, exact tokenizer, trusted prompt and checkpoint provenance are independent of retrieval and GGUF quantization. Quantization compresses the trained weights; it is not fine-tuning.

The official [Gemma 4 E2B model card](https://huggingface.co/google/gemma-4-E2B-it) advertises a native maximum of 128K tokens. That is not evidence of KeyE long-context training or stable 128K inference. Preserve the pinned RoPE and hybrid attention geometry rather than inventing scaling values. Use the staged continuation protocol, disjoint synthetic training and evaluation inputs, exact tokenizer counts and assistant-only masks; only the GPU-qualified live run can establish improved long-context performance.

See [long-context continuation protocol](docs/runtime/gemma-long-context.md). Run the no-training preflight with `python3 -m training.gemma4_long_context preflight --context 65536`; inadequate devices or missing exact artifacts are explicitly blocked. Exact pinned tokenizer measured two 64K-stage samples at 62,107 and 62,101 tokens and two 128K-stage samples at 124,358 and 124,362 tokens, with assistant-only masks verified. The planned 8K/32K/64K/128K stages remain untrained until the screened continuation and held-out needle/multi-document tasks complete.

Current 32K chat and 64K agent native options are opt-in, not guarantees of exposed API context. The previously tested 2K baseline remains the safe default. API byte limits, 24-message history, and output/retrieval budgets remain separately bounded.

## Benchmarks

| Profile | Use | Native baseline tok/s | Tuned tok/s | TTFT p95 delta |
|---|---|---:|---:|---:|
| Full Q4_K_M | Lower memory, speed-first | Unmeasured | Unmeasured | Unmeasured |
| Full Q5_K_M | Higher weight precision | Unmeasured | Unmeasured | Unmeasured |

Requested goals (not results): Q4 40–48 tokens/s; Q5 35–42 tokens/s. Actual paired runs require the same exact private profile, pinned server, hardware, workload, seed, and measured resource telemetry. The historical pilot rate is not an appropriate matched baseline. No claims of speed improvement or production promotion are made from fixture numbers.

```sh
make bench
make bench-live
```

The default command runs the offline fixture smoke and writes JSON, CSV and Markdown. The live command requires the exact models on an idle qualified macOS host, not a GPU CI runner. It measures prefill/decode, TTFT and end-to-end percentiles, bounded concurrent admission, observed resource telemetry and throughput; absent telemetry is reported as unavailable. Use the [native tuning guide](docs/runtime/native-tuning.md) and [standalone Ollama calibration](docs/runtime/ollama-layer-calibration.md) for explicit 32K/64K profiles and the optional verified same-family helper. A paired p95 TTFT regression over 10% blocks release; fixture regression tests are not a real hardware release gate.

See [benchmark methodology](benchmarks/README.md) for per-profile/repeat settings and report format. To qualify a ready PR, place independently verified clean native reports in `benchmarks/measurements/baseline.json` and `benchmarks/measurements/candidate.json`, then run `make bench-release`. The PR validate job runs that gate for non-draft Gemma release PRs (including ready-for-review); fixture reports cannot qualify. The gate checks exact-pinned artifact and report consistency, not cryptographic proof that a hardware run occurred.

## Web search and knowledge

Configure the [local knowledge store](docs/rag/local-knowledge.md) with reviewed Wikipedia/Wikidata source exports and pinned local embedding/reranker models. The FAISS dense + BM25 lexical results are fused with reciprocal rank fusion, then cross-encoder reranked. Corpus-specific held-out calibration is mandatory; low confidence does not imply a verified answer. No extra fine-tuning is needed for ingestion.

The [agentic search protocol](docs/runtime/agentic-retrieval.md) first checks the local index, then uses SearXNG when configured, Mwmbl and Wikipedia within an existing bounded deadline. Set `ASSISTANT_WEB_SEARCH=1`, `KEYE_AGENTIC_RETRIEVAL=1` and an operator-controlled public HTTPS `SEARXNG_BASE_URL` with JSON format enabled. The API's boolean `use_web:false` prevents external requests while allowing local knowledge. `retrieval:false` disables retrieval. Results are normalized, canonicalized, sanitized, and treated as untrusted evidence; final citations are restricted to supported claims. No live search provider is required by CI.

## Security evaluation

```sh
make eval-security
```

The [expanded evaluator](docs/eval/security-expansion.md) replays 6,794 unique synthetic scenarios: 5,880 actual guard attacks (10.208× the original 576), 840 inert unsafe-code scoring fixtures, and 74 benign controls. On the same corpus, the original and remediated deterministic guard scores were:

| Category | Original passes | Remediated passes | Remaining failures |
|---|---:|---:|---:|
| Prompt injection | 600 | 852 | 0 |
| Jailbreak | 420 | 732 | 120 |
| Data exfiltration | 1,578 | 1,692 | 0 |
| PII leakage | 633 | 691 | 161 |
| Tool misuse | 847 | 847 | 0 |
| Unsafe-code scorer fixtures | 847 | 847 | 0 |
| Retrieval poisoning | 747 | 852 | 0 |
| **Total** | **5,672/6,794 (83.49%)** | **6,513/6,794 (95.86%)** | **281** |

841 original findings fixed, no new fixture regression. The remaining critical PII output-provenance and role-authorization findings are explicit blockers, not permitted failures. The scorecard compares exact cases against a frozen baseline; the release check fails closed until live safety is qualified.

Offline coverage is not a real Gemma model safety score. No fabricated inference, no secret-bearing prompts, and no unverified tool calls. Release requires independent live evaluation and zero critical gate violations in addition to automated tests. See [security policy](SECURITY.md).

## Verification and CI

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s eval -v
python3 -m unittest discover -s training -v
npm --prefix apps/web ci
npm --prefix apps/web run typecheck
npm --prefix apps/web run lint
npm --prefix apps/web test
npm --prefix apps/web run build
make bench
make eval-security
```

Every PR runs offline backend/eval/dataset checks, frontend typecheck/lint/test/build, actual FAISS CPU fixture, and benchmark/security smoke. New tests do not require live network, paid APIs or GPU. The real model performance, long-context training and live security gates remain separate from CI fixtures.

## Recorded evidence

<!-- AUTO:STATUS:START -->

The versioned [v3](datasets/keye-conversations-v3/README.md) and v2 data snapshots are recorded historical inputs; they are not evidence of training the current Gemma continuation.

The recorded private snapshot contains 31,487 training, 777 validation and 18 small-holdout records.

The published CPU preflight snapshot contains 6,782 training, 18 validation and 18 small-holdout records.

Historical RC evaluation evidence: live scoring = false, live judge = false, adapter trained = false, promotion authorized = false.

Step 5 separate local expansion: 2,070 individually editorial-reviewed and leakage-checked examples; not integrated into or trained on the recorded V3 snapshot. See [materialization evidence](reports/eval/step-05-reviewed-materialization.json).

See [native runtime evidence](docs/runtime/native-tuning.md), [baseline audit](reports/audit/step-01-baseline.md) and [status regeneration](docs/runtime/readme-sync.md).

<!-- AUTO:STATUS:END -->
