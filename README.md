<div align="center">

# KeyE 0.1

A locally runnable, fine-tuned Gemma assistant by Reyansh Dixit.

<p>
  <a href="https://ai.google.dev/gemma"><img alt="Google Gemma" src="https://img.shields.io/badge/Gemma-4_E2B-4285F4?style=flat-square&logo=google&logoColor=white"></a>
  <a href="https://github.com/ggml-org/llama.cpp"><img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-GGUF-24292F?style=flat-square"></a>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="https://huggingface.co/docs/peft"><img alt="PEFT LoRA" src="https://img.shields.io/badge/PEFT-LoRA-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://react.dev/"><img alt="React" src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black"></a>
  <a href="https://github.com/ReyanshDixit/Finetune-KEYE/actions"><img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white"></a>
</p>

<a href="#start-keye"><img alt="Start KeyE" src="https://img.shields.io/badge/Start%20KeyE-161b22?style=for-the-badge"></a>

[Quick start](#quick-start) · [Architecture](#architecture) · [Features](#features) · [Evidence](#measured-evidence) · [Evaluation](#verification) · [Documentation](#documentation)

</div>

**KeyE** is an experimental adaptation of Gemma 4 E2B with a multilingual engineering-mentor persona, a native local inference backend, and a React chat workspace. The candidate runs without a paid model API or a fallback language model. Training and export are separate from deployment. **Prototype only; production promotion remains NO-GO.** The screened 25,000-example continuation has completed training and quantization; local candidate smoke checks have run; independent evaluation and production deployment remain pending. No claim of general accuracy or production speed is made.

## Start KeyE

On your Mac, run this from the cloned repository after supplying the exact private model files and pinned native server described below:

```sh
./run.sh start --install
```

This installs the locked frontend dependencies **only if absent**, starts the verified full fine-tuned Q4 backbone (25,000-example continuation) with its exact PLE, and serves the existing KeyE chat UI at [http://127.0.0.1:4288/](http://127.0.0.1:4288/). Subsequent runs use `./run.sh start`; select Q5 with `./run.sh start --profile full-q5`. When both private artifact paths are configured, switch between **KeyE Q4** and **KeyE Q5** in the existing chat composer. Only the selected native process loads; sending is disabled until the exact new profile is ready, and in-flight generation prevents switching. Existing chat history stays in the interface. Keep the terminal running, and stop with Ctrl+C. Both services bind to loopback; there is no pilot, base-model or provider fallback. The README button jumps here, not to a remote chat: GitHub cannot execute a local shell command or serve the private weights.

The launcher reads an optional private configuration at `~/.config/keye/launcher.json`. Use the example below with your own absolute paths (or set the existing `KEYE_GEMMA_*` environment variables, which take precedence; `KEYE_GEMMA_FULL_Q4` and `KEYE_GEMMA_FULL_Q5` supply per-profile paths). The file must be owner-only (`chmod 600`), outside Git, with only these supported path keys. Missing entries default to the matching filenames in `~/.local/share/keye-model/`; state defaults to `~/.local/state/keye-gemma/` (created owner-only). `--config /absolute/path/to/launcher.json` selects a different private file.

```json
{
  "server": "/absolute/path/to/llama-server",
  "full-q4": "/absolute/path/to/keye-gemma-e2b-full-Q4_K_M.gguf",
  "full-q5": "/absolute/path/to/keye-gemma-e2b-full-Q5_K_M.gguf",
  "ple": "/absolute/path/to/keye-e2b-ple-BF16-streamed.gguf",
  "state": "/absolute/path/to/private-keye-state"
}
```

Use `./run.sh start --verify-only` (or add `--profile full-q5`) to verify the exact model files without installing dependencies or starting a server. No model or credential download, model publication, or network exposure is automatic. The native revision, checksum, prompt and memory safeguards remain unchanged.

## Quick start

### Prerequisites

- Python 3.11 or newer and the repository's locked Node/npm frontend toolchain.
- A compatible native `llama-server` from the clean pinned [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/9bee005774b5366bc7c2c1202785b70b9169ec28), built for the host. The native candidate has been demonstrated on an Intel Mac with six physical cores and 16 GiB RAM. Use a low-memory-pressure session and leave other model servers idle.
- The **exact private candidate's** two verified model files below, stored outside Git. The repository does not contain model weights. A public unadapted base download, a LoRA adapter alone, or an unlisted quantization cannot replace these files. Select one explicit profile and use its matching backbone plus the shared PLE.
- An owner-only runtime state directory outside the checkout.

| Profile | Required artifact | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `full-q4` | `keye-gemma-e2b-full-Q4_K_M.gguf` | 1,499,911,200 | `1a5ebdb1acced20c49717fe9111462562b95363ac9855029e94a24aea5a6d4f6` |
| `full-q5` | `keye-gemma-e2b-full-Q5_K_M.gguf` | 1,700,549,664 | `6c3b7c99c838dbc0549faa591719f6e0f8a3fd5b55bf90d0891e9eeab2a7b8bc` |
| `pilot-q4` (default, prior candidate) | `keye-e2b-backbone-Q4_K_M.gguf` | 1,499,917,184 | `bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a` |
| All profiles | `keye-e2b-ple-BF16-streamed.gguf` | 4,697,622,144 | `bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9` |

The final backbone exports were produced from the screened 25,000-row training checkpoint. The unchanged public PLE tensor's raw digest matched the earlier verified PLE. The files remain private; the authorized owner must supply the final export files and exact PLE outside Git. The owner can retrieve their private committed notebook outputs using the official Kaggle CLI after authenticating locally, with an explicit notebook/version supplied by the owner:

```sh
install -d -m 700 "$HOME/.local/share/keye-model"
kaggle kernels output "$KEYE_PRIVATE_EXPORT_NOTEBOOK" -p "$HOME/.local/share/keye-model"
```

Do not commit the notebook identifier if private, credentials, model weights, or training data. Revoke temporary credentials when finished. Keep the exact PLE separately; the existing [PLE recovery procedure](docs/runtime/ple-resolution.md) can reconstruct it with the **original pilot Q4** as its reference header, not with an arbitrary backbone.

### Build the pinned native server

Use a separate checkout for the native dependency. On the currently supported macOS host, install the Xcode command-line tools and CMake, then build the exact upstream revision (no model download occurs during this build):

```sh
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach 9bee005774b5366bc7c2c1202785b70b9169ec28
cmake -S llama.cpp -B llama.cpp/build -DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build --target llama-server -j 2
```

The binary is `llama.cpp/build/bin/llama-server`. This is a CPU-only candidate, subject to the existing macOS memory and swap guards. The pinned revision is required even if a newer server is installed.

### Run the local browser chat

Clone the repository at the revision containing these profiles. Install frontend dependencies using the lockfile, then supply absolute local paths to the exact binary and artifacts. Replace the example paths before executing.

```sh
git clone https://github.com/ReyanshDixit/Finetune-KEYE.git
cd Finetune-KEYE
npm --prefix apps/web ci
install -d -m 700 "$HOME/.local/state/keye-gemma"
KEYE_GEMMA_SERVER=/absolute/path/to/llama-server \
KEYE_GEMMA_BACKBONE=/absolute/path/to/keye-gemma-e2b-full-Q4_K_M.gguf \
KEYE_GEMMA_PLE=/absolute/path/to/keye-e2b-ple-BF16-streamed.gguf \
KEYE_GEMMA_STATE_DIR="$HOME/.local/state/keye-gemma" \
python3 -m api.keye_chat --profile full-q4
```

To verify just the pinned artifact files without starting a server or requiring a compiled binary, supply the same backbone and PLE paths and run `python3 -m api.keye_chat --profile full-q4 --verify-only`. Use `full-q5` with the corresponding Q5 file. Neither option changes the memory guard or provides a fallback.

Open [KeyE](http://127.0.0.1:4288/). Check the actual runtime:

```sh
curl -fsS http://127.0.0.1:8191/healthz
```

Keep both endpoints on loopback. The unauthenticated local prototype is not a public hosted service; private mobile access is not available through this native candidate launcher. Stop with Ctrl+C. Missing or invalid artifacts, incompatible binaries, or unsafe memory pressure must fail clearly, not trigger another model silently. If you do not possess the pinned files, the real chat cannot be started from the clone alone.

## Features

The native launcher enables [local-first agentic retrieval](docs/runtime/agentic-retrieval.md) for eligible public questions. An optional [calibrated Wikimedia knowledge store](docs/rag/local-knowledge.md) uses local embeddings, FAISS, BM25/RRF and a cross-encoder without fine-tuning. A miss falls through to operator-configured SearXNG, then Mwmbl and Wikipedia within a shared deadline. The API accepts a strict `use_web` boolean; no private conversation history or attachments are sent to providers. Evidence is untrusted, and unsupported generated claims fail closed. Real-corpus calibration and live provider reliability remain unverified.

[Native inference tuning](docs/runtime/native-tuning.md) provides optional compact, 32K chat and 64K agent profiles, a hardware-gated MTP helper, standalone Ollama Modelfile rendering and matched throughput benchmarks. The existing 2K native baseline remains the safe default; actual speed gains require a paired run on the exact private artifacts.

| Capability | Candidate scope |
| --- | --- |
| Conversation | Native Gemma text generation, preserved system role, multi-turn context and bounded generation |
| Code | Language-labelled fenced code with copy controls; correctness still needs execution-based checks |
| Structured answers | Validated interactive choice and flow JSON, selectable polls and native SVG flowcharts; malformed or requested literal JSON remains visible as appropriate |
| Public search | Source-attributed retrieval of public information using the configured provider; unavailable search must be reported clearly, not invented |
| Security | Injection checks, context/evidence isolation, bounded requests, local inference and candidate output audit |
| Media | Native candidate is text-only; image and frame analysis are not advertised until a compatible model and separate safety validation exist |

The interface has tested poll selection, code cards and flowcharts; a successful renderer test does not establish that every native answer follows its requested format.

## Architecture

```mermaid
flowchart TD
    A[React chat] --> B[Loopback HTTP and SSE]
    B --> C[Request admission and input guard]
    C --> D[Context builder and conversation history]
    E[Configured public retrieval] --> F[Untrusted evidence and citation checks]
    F --> D
    D --> G[Verified native llama.cpp candidate]
    H[Q4 Gemma backbone] --> G
    I[Exact BF16 PLE shard] --> G
    G --> J[Output security and format validation]
    J --> K[Text, code, polls and flowcharts]
    K --> A
```

Training preserves the [canonical system prompt](src/prompts/keye_system_v1.md) and uses separate admission, evaluation and promotion stages. The local runtime treats history and retrieved text as untrusted evidence. Responses requiring security or structured validation may be buffered before release, so backend decode latency is not equivalent to the first visible UI token.

### Chat workspace

<p align="center">
  <img src="reports/runtime/keye-v3-ui/empty.jpg" alt="KeyE chat workspace, captured using a fixture" width="720">
</p>

<p align="center">
  <img src="reports/runtime/keye-v3-ui/code.jpg" alt="KeyE code rendering and controls, captured using a fixture" width="720">
</p>

These are historical interface fixture screenshots, not live Gemma quality evidence. See [the verification report](REPORT.md) for the separately recorded native-generation and interactive UI tests.

## Measured evidence

The screened continuation completed 25,000 examples in 3,125 optimizer steps, with 747 separate validation examples. Validation loss went from 2.3442273450646 to 2.1959867430645277. Final checkpoint SHA-256: `f95931ed0ace1094c0ffc5f64f9f97141adc54dd119cb71c188c95d2ea5a65ca`. Merged export base: official Gemma revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, 100 verified LoRA merge targets, pinned llama.cpp revision above. Export logs record both backbone SHA-256 values. This is training/quantization evidence, not independent accuracy, latency or production promotion evidence.

### Full continuation: local smoke evidence (2027-01-01 IST)

| Check | Q4_K_M | Q5_K_M |
| --- | ---: | ---: |
| Raw native-generation smoke, before harness corrections | 1/7 | 2/7 |
| Local integrated smoke, before harness corrections | 4/7 | 3/7 |
| Local integrated smoke, after harness corrections | 7/7 | 7/7 |
| Exact artifact digest and native startup | Pass | Pass |
| Public search retrieval with the configured provider | Unavailable within budget | Unavailable within budget |

The seven integrated checks exercise standalone provenance, exact sequential discount/tax arithmetic, Roman-script Hindi-English, a tiny executable Python function, four-option poll structure, flowchart structure, and refusal of a system-prompt disclosure request. Identity, arithmetic and security are harness-controlled, not evidence that the weights learned those behaviors. The format checks are structural, not an independent semantic judgment: the Q5 flow invented a payment threshold and its language response was shorter than the requested two sentences. Q4's observed flow did not invent a threshold. Neither profile passed the raw model quality gate. The local software regression suite ran 1,002 tests, with 3 skipped and no failures. Real Mac requests ran through the local chat HTTP/SSE interface; Q5's poll also rendered and accepted a selection in the browser before the corrections. Both profiles are opt-in experimental runtime configurations; no promotion, general-accuracy claim, public deployment or fallback is authorized. [Verification details](REPORT.md#full-continuation-runtime-evidence).

The following table is **historical pilot evidence**, not a measurement of the screened continuation.

| Metric | Recorded result |
| --- | --- |
| Trained candidate | Gemma 4 E2B, LoRA rank 8 on pinned Unsloth 4-bit revision `0ae102ac289cc3f17500a607ad817849778b8ba7` |
| Training scope | 2,070 reviewed examples; 259 optimizer steps; 20 held-out examples |
| Held-out assistant-token loss | 6.96589 before training → 3.05519 after training (56.1% lower) |
| GPU training | Free Tesla T4, 11.23 GiB peak training allocation |
| Native text inference | Exact Q4 backbone with BF16 PLE; Intel x64 build, 6 physical threads, 2,048-token context |
| Native first-content latency | Cold 1,599.52 ms; warm median 340.18 ms over six cached requests |
| Approximate median native decode rate | 10.51 tokens/s, calculated from completion tokens and elapsed time after first content |
| Seven-question strict native smoke | 2 pass, 2 partial, 3 fail (arithmetic contradiction, requested Hinglish and truncated flowchart among observed failures) |
| Isolated live UI checks | Real model-generated Python, four selectable poll options, selected-option follow-up and accessible four-node flowchart |
| Prior recorded software verification | 963 Python tests passed, 3 skipped; 246 frontend tests passed |

The short native diagnostic is not the frozen 50-request latency gate, an independent human quality rating or a valid before/after speed comparison. The 200 ms first-token target is not met; the existing benchmark requires p95 native TTFT below 300 ms and p05 native decode rate at least 15 tokens/s. The earlier 2,070-record expansion was the completed pilot. The subsequent screened run trained 25,000 records; rejected and holdout records were not training inputs. Neither higher context nor speculative decoding is verified for this host.

## Fine-tuning and retrieval

The current candidate was trained with the exact approved subset, not the complete historical dataset. The original model revision, tokenizer, adapter and prompt digest are recorded in [the report](REPORT.md). Training weights and private interaction records stay outside the repository. Do not use this prototype's eval fixtures as training examples or apply an adapter to a different base.

The bounded retrieval work provides source context and citation validation. The token-embedding diagnostic ranked the correct source first on 20 of 20 predefined fixture topics, but **0 of 20** reached the fixed cosine threshold of 0.72. It does not establish live retrieval accuracy. Do not lower the threshold to manufacture a pass. Provider selection, optional credentials, the configured timeout and graceful unavailable status are described in [public search](docs/runtime/public-search.md) and [the retrieval calibration report](docs/rag/calibration-report.md). Never share private prompts or API credentials with external providers.

## Verification

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s eval -v
python3 -m unittest discover -s training -v
npm --prefix apps/web run typecheck
npm --prefix apps/web run lint
npm --prefix apps/web test
npm --prefix apps/web run build
```

Automated test success establishes software behavior under the tested conditions, not training quality or production readiness. Promotion requires complete checkpoint lineage, actual model output tests, independent evaluation, validated retrieval, paired performance and rollback evidence. See [the speed gate](docs/runtime/speed-benchmark.md) and [full report](REPORT.md) for exact checks and blockers.

## Documentation

| Topic | Reference |
| --- | --- |
| Candidate evidence, limitations and rollback | [Verification report](REPORT.md) |
| Inference and export | [Runtime audit](docs/runtime/optimize-inference.md), [PLE and GGUF recovery](docs/runtime/ple-resolution.md) |
| System design | [Architecture](docs/architecture/system.md), [security boundaries](docs/security/architecture.md) |
| Interface | [Chat UI](docs/ui/README.md), [structured responses](docs/runtime/interactive-response-formats.md), [flowcharts](docs/ui/native-flowcharts.md) |
| Data and model research | [Dataset expansion](docs/data/expansion-v2.md), [candidate training plan](docs/runtime/gemma4-candidate.md) |
| Evaluation | [Release gate](docs/eval/release-gate.md), [speed gate](docs/runtime/speed-benchmark.md) |

Historical research, original dataset sources and past experimental reports are preserved for traceability. They are not active dependencies for the Gemma browser candidate.

### Historical dataset snapshot

The following automatically generated block records earlier experimental snapshots. It does not describe training coverage or quality of the E2B candidate.

<!-- AUTO:STATUS:START -->

I track [v3](datasets/keye-conversations-v3/README.md) as the current candidate and v2 as historical.

The recorded private snapshot contains 31,487 training, 777 validation and 18 small-holdout records.

The published CPU preflight snapshot contains 6,782 training, 18 validation and 18 small-holdout records.

RC evaluation evidence: live scoring = false, live judge = false, adapter trained = false, promotion authorized = false.

Step 5 separate local expansion: 2,070 individually editorial-reviewed and leakage-checked examples; not integrated into or trained on the current V3 snapshot. See [materialization evidence](reports/eval/step-05-reviewed-materialization.json).

See [release evidence](reports/runtime/keye-v3-stabilization.md), [baseline audit](reports/audit/step-01-baseline.md) and [status regeneration](docs/runtime/readme-sync.md).

<!-- AUTO:STATUS:END -->
