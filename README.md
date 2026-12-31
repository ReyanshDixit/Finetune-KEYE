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

[Quick start](#quick-start) · [Architecture](#architecture) · [Features](#features) · [Evidence](#measured-evidence) · [Evaluation](#verification) · [Documentation](#documentation)

</div>

**KeyE** is an experimental adaptation of Gemma 4 E2B with a multilingual engineering-mentor persona, a native local inference backend, and a React chat workspace. The candidate runs without a paid model API or a fallback language model. Training and export are separate from deployment. **Prototype only; production promotion remains NO-GO.** No claim of general accuracy, production speed, or full-corpus training is made.

## Quick start

### Prerequisites

- Python 3.11 or newer and the repository's locked Node/npm frontend toolchain.
- A compatible native `llama-server` from the clean pinned [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/9bee005774b5366bc7c2c1202785b70b9169ec28), built for the host. The native candidate has been demonstrated on an Intel Mac with six physical cores and 16 GiB RAM. Use a low-memory-pressure session and leave other model servers idle.
- The **exact private candidate's** two verified model files below, stored outside Git. The repository does not contain model weights. A public unadapted base download, a LoRA adapter alone, or any other quantization cannot replace these files.
- An owner-only runtime state directory outside the checkout.

| Required artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `keye-e2b-backbone-Q4_K_M.gguf` | 1,499,917,184 | `bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a` |
| `keye-e2b-ple-BF16-streamed.gguf` | 4,697,622,144 | `bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9` |

The original Q5 artifact and complete original export manifest were not recovered after the free training session expired. The exact Q4 backbone and reconstructed PLE were hash-verified and loaded together. Their recovery does not establish independent end-to-end checkpoint lineage.

### Run the local browser chat

Clone the repository and select the candidate revision under review. Install frontend dependencies using the lockfile, then supply absolute local paths to the exact binary and artifacts. Replace the example paths before executing.

```sh
git clone https://github.com/ReyanshDixit/Finetune-KEYE.git
cd Finetune-KEYE
git switch optimize-v2
npm --prefix apps/web ci
install -d -m 700 "$HOME/.local/state/keye-gemma"
KEYE_GEMMA_SERVER=/absolute/path/to/llama-server \
KEYE_GEMMA_BACKBONE=/absolute/path/to/keye-e2b-backbone-Q4_K_M.gguf \
KEYE_GEMMA_PLE=/absolute/path/to/keye-e2b-ple-BF16-streamed.gguf \
KEYE_GEMMA_STATE_DIR="$HOME/.local/state/keye-gemma" \
python3 -m api.keye_chat
```

Open [KeyE](http://127.0.0.1:4288/). Check the actual runtime:

```sh
curl -fsS http://127.0.0.1:8191/healthz
```

Keep both endpoints on loopback. The unauthenticated local prototype is not a public hosted service; private mobile access is not available through this native candidate launcher. Stop with Ctrl+C. Missing or invalid artifacts, incompatible binaries, or unsafe memory pressure must fail clearly, not trigger another model silently. If you do not possess the pinned files, the real chat cannot be started from the clone alone.

## Features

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

The short native diagnostic is not the frozen 50-request latency gate, an independent human quality rating or a valid before/after speed comparison. The 200 ms first-token target is not met; the existing benchmark requires p95 native TTFT below 300 ms and p05 native decode rate at least 15 tokens/s. The 26,787-record dataset has not all been trained; the reviewed 2,070-record expansion is the completed pilot. Neither higher context nor speculative decoding is verified for this host.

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
