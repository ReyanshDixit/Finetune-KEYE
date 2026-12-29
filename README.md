<div align="center">

<img src="docs/banner.svg" alt="Finetune-KEYE animated banner" width="920">

# Finetune-KEYE

Local fine-tuning, held-out evaluation, and loopback inference for a small multilingual assistant.

<p>
  <a href="https://www.python.org/"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="https://huggingface.co/docs/transformers"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://huggingface.co/docs/peft"><img alt="PEFT LoRA" src="https://img.shields.io/badge/PEFT-LoRA-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://github.com/TimDettmers/bitsandbytes"><img alt="QLoRA with bitsandbytes" src="https://img.shields.io/badge/QLoRA-bitsandbytes-4B8BBE?style=flat-square"></a>
  <a href="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507"><img alt="Qwen3-4B" src="https://img.shields.io/badge/Qwen3--4B-615EFF?style=flat-square&logo=qwen&logoColor=white"></a>
  <a href="https://www.docker.com/"><img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white"></a>
  <a href="https://ollama.com/"><img alt="Ollama" src="https://img.shields.io/badge/Ollama-111111?style=flat-square&logo=ollama&logoColor=white"></a>
  <a href="https://react.dev/"><img alt="React 19" src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black"></a>
  <a href="docs/WEB_SEARCH.md"><img alt="Optional retrieval" src="https://img.shields.io/badge/Retrieval-opt--in-0A7EA4?style=flat-square"></a>
  <a href="https://github.com/ReyanshDixit/Finetune-KEYE/actions"><img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white"></a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#fine-tuning">Fine-Tuning</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#docs">Docs</a>
</p>

</div>

**KEYE V1** is Reyansh Dixit's experimental adaptation of [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). The [verified pilot](reports/runtime/keye-v1-baseline.md) used 2,048 examples and 128 optimizer steps. The mentor persona is applied at runtime.

### KEYE release status

<!-- AUTO:STATUS:START -->

I track [v3](datasets/keye-conversations-v3/README.md) as the current candidate and v2 as historical.

The recorded private snapshot contains 31,487 training, 777 validation and 18 small-holdout records.

The published CPU preflight snapshot contains 6,782 training, 18 validation and 18 small-holdout records.

RC evaluation evidence: live scoring = false, live judge = false, adapter trained = false, promotion authorized = false.

Step 5 separate local expansion: 2,070 individually editorial-reviewed and leakage-checked examples; not integrated into or trained on the current V3 snapshot. See [materialization evidence](reports/eval/step-05-reviewed-materialization.json).

See [release evidence](reports/runtime/keye-v3-stabilization.md), [baseline audit](reports/audit/step-01-baseline.md) and [status regeneration](docs/runtime/readme-sync.md).

<!-- AUTO:STATUS:END -->

## Overview

This repository is a local research workspace for building and inspecting small assistants. It keeps training, evaluation, and serving as separate stages, records hashes for models and datasets, and treats generated text as untrusted.

- **Fine-tuning:** supervised LoRA on small language models, plus a CUDA QLoRA path for Qwen3-4B.
- **Data engineering:** source-pinned multilingual instruction and dialogue datasets, deduplication, privacy screening, structured technical QA, and checksum-verified splits.
- **Evaluation:** matched base-versus-adapter comparisons, independent holdout prompts, functional coding checks, latency measurements, and documented failures.
- **Local inference:** an interactive terminal, VS Code tasks, a React chat workspace, and bounded HTTP APIs for supported local models.
- **Optional retrieval:** source-attributed public web and Wikipedia search, disabled by default.
- **Reproducibility:** versioned prompts, configuration files, Docker isolation, and automated repository checks.

### Technology stack

| Layer | Technologies |
| --- | --- |
| Language | Python 3.11, Bash, TypeScript |
| Deep learning | PyTorch, Hugging Face Transformers, PEFT |
| Adaptation | LoRA; QLoRA with bitsandbytes, Accelerate, and NF4 quantization |
| Model artifacts | Safetensors; pinned Hugging Face checkpoint revisions |
| Data | JSONL chat records, Parquet, PyArrow, DuckDB |
| Local runtime | Docker, Ollama quantized Qwen3-4B, VS Code |
| Interfaces | Python HTTP APIs, React 19 chat workspace, optional Gradio export bundle |
| Verification | Python unittest, Vitest, GitHub Actions, pip-audit, SHA-256 manifests |

CPU and CUDA environments are pinned separately in the [Dockerfile](Dockerfile) and [CUDA requirements](scripts/qwen3-4b-cuda-requirements.txt). The web workspace pins React 19.3.1 in [apps/web/package.json](apps/web/package.json).

### Models

| Model | Purpose | Status |
| --- | --- | --- |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | General assistant LoRA | CPU experiment completed |
| [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) | Coding, critique, and repair | CPU experiment completed |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Multilingual, multi-turn assistant | [KEYE release status](#keye-release-status) |

The CNN and GRU/RNN experiments are independent intent classifiers used for comparison. They are not components of the Transformer assistant. See [deep learning experiments](docs/DEEP_LEARNING.md).

I use **KEYE V1** for both the assistant identity and the display name in the [catalog](config/models.yaml) and [system role](src/prompts/keye_system_v1.md). I kept the API ID `model-one`, version `0.1` and existing aliases for compatibility. **Model Two** is reserved and not selectable.

## Architecture

```mermaid
flowchart TD
    A[Licensed sources and authored examples] --> B[Clean, screen and deduplicate]
    B --> C[Versioned train and validation splits]
    B --> D[Frozen holdout]
    P[Canonical system prompt] --> C
    C --> E[Tokenizer and assistant-only loss masks]
    M[Pinned pretrained checkpoint] --> F[LoRA or QLoRA adaptation]
    E --> F
    F --> G[Adapter and training report]
    M --> H[Independent base vs tuned evaluation]
    G --> H
    D --> H
    H --> I[Quality, safety and latency gates]
    M --> J[Local experimental inference]
    G -. Optional adapter .-> J
    P --> J
    K[Opt-in public retrieval] -. Untrusted evidence .-> J
    J --> L[Terminal, HTTP API or React chat]
```

Training keeps system and user tokens out of the supervised loss and trains on assistant answers and closing tokens. Evaluation and promotion stay separate from training. New adapters never automatically replace the runtime default.

The KEYE browser path is a verified local loop: `python3 -m api.keye_chat` checks the installed `keye-v1-tuned:latest` digest, served GGUF bytes, and Qwen template, starts the API on `127.0.0.1:8191`, and serves the Vite workspace on `127.0.0.1:4288`.

See the [system architecture](docs/SYSTEM_ARCHITECTURE.md), [runtime design](docs/runtime/design.md), and [canonical system prompt](docs/CRITICAL_ANALYST_PROMPT.md).

### Chat workspace evidence

The screenshots below are real repository captures of the local chat workspace. They record UI layout and fixture rendering. They are not live KEYE quality evidence.

<p align="center">
  <img src="reports/runtime/keye-v3-ui/empty.jpg" alt="KEYE V1 empty chat workspace with Auto search mode" width="720">
</p>

The empty-state capture uses the current React interface with fixture runtime labelling. See the [v3 stabilization report](reports/runtime/keye-v3-stabilization.md).

<p align="center">
  <img src="reports/runtime/keye-v3-ui/code.jpg" alt="KEYE V1 fixture reply showing a Python duplicate-removal example" width="720">
</p>

The code capture shows a completed fixture reply with a fenced Python example. Fixture generation is labelled in the interface.

<p align="center">
  <img src="reports/ui/evidence/20261224T143628Z-figtree-desktop.png" alt="Figtree desktop chat fixture with a completed Python example" width="720">
</p>

The earlier Figtree desktop capture is a fixture preview with no model calls. See the [Figtree theme report](reports/ui/figtree-theme.md).

## Quick Start

### KEYE V1 browser chat

Requires Python 3.11+, Node, npm, and the existing local Ollama export on loopback. Run from the updated project root.

```sh
npm --prefix apps/web ci
python3 -m api.keye_chat
```

Open [KEYE](http://127.0.0.1:4288/). The launcher stops if the private pilot is missing or mismatched. No weights ship in this repository. Use a fresh session and synthetic prompts. Keep the unauthenticated development servers on loopback.

Health checks after the launcher is running:

```sh
curl -fsS http://127.0.0.1:8191/healthz
curl -fsS http://127.0.0.1:11434/api/ps
```

### Original CPU experiment

Install Python 3 and Docker, then clone the repository. The pinned CPU wheel in the Docker build targets Linux x86-64. Other architectures need an independently verified compatible environment.

```bash
git clone https://github.com/ReyanshDixit/Finetune-KEYE.git
cd Finetune-KEYE

./run.sh prepare
./run.sh build
./run.sh download
./run.sh versions
./run.sh train 2
./run.sh evaluate
./run.sh audit
```

The first download retrieves a pinned public checkpoint. Training and evaluation then run offline in the container. The original small-model workflow does not require a GPU or a commercial model API.

### Interactive chat

```bash
./run.sh interactive
./run.sh chat "Explain a Git commit in one sentence."
```

With the pinned local Ollama model already prepared:

```bash
./run.sh interactive --model qwen3-4b
./run.sh interactive --model qwen3-4b --rey-beta
./run.sh interactive --model qwen3-4b --rey-beta --skill coding
```

Rey beta supports explicit skills for chat, coding, learning, writing, planning, and research. Skills change response guidance. They do not grant tools or network access. In VS Code, use **Rey: Beta Chat (Built by Reyansh)**. See [Rey beta](docs/REY_BETA.md) and [runtime prompt boundaries](docs/RUNTIME_PROMPT_SYSTEM.md).

<details>
<summary>CLI command reference</summary>

`run.sh` accepts the following commands:

```text
build
prepare
download
train [epochs]
evaluate
golden
baselines [epochs]
benchmark
dpo-train [epochs]
dpo-evaluate
generation-sweep
diagnose-multilingual
dpo-v2-train
dpo-v2-evaluate
coder-train [epochs]
coder-evaluate
coder-repair
keye-gpu [--batch]
keye-chat [--prompt PROMPT]
serve
interactive [--model auto|general|candidate|coding|multilingual-base|multilingual|qwen3-4b] [--title TITLE] [--rey-beta --skill SKILL]
chat PROMPT
audit
versions
```

Additional verified entry points:

```sh
python3 src/release_gate.py
ASSISTANT_WEB_SEARCH=1 WEB_SEARCH_PROVIDER=fake python3 src/web_search.py "OpenTelemetry"
python3 src/export_deployment.py runs/private-space-bundle
python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests deploy scripts
bash -n run.sh && bash -n scripts/smoke-api.sh
```

From `apps/web`:

```sh
npm ci
npm run typecheck
npm run lint
npm test
npm run build
```

</details>

<details>
<summary>Configuration options</summary>

| File | Role |
| --- | --- |
| [config/qwen3-4b-training.json](config/qwen3-4b-training.json) | Pilot sampler, 2,048-token context, seed 42, source weights Aya 1 / OASST1 2 / OASST2 2, prompt version `keye-mentor-v1` |
| [config/models.yaml](config/models.yaml) | Streaming runtime catalog for KEYE V1 and reserved Model Two |
| [config/keye-references.json](config/keye-references.json) | Licensed technical reference index used by KEYE retrieval excerpts |
| [training/qwen3_4b_qlora.json](training/qwen3_4b_qlora.json) | Historical QLoRA hyperparameters: NF4, rank 16, alpha 32, dropout 0.05 |
| [scripts/qwen3-4b-cuda-requirements.txt](scripts/qwen3-4b-cuda-requirements.txt) | Direct CUDA pins: Torch 2.13.0, Transformers 5.27.1, PEFT 0.22.0, bitsandbytes 0.51.0 |
| [Dockerfile](Dockerfile) | CPU image with Transformers 5.27.1, PEFT 0.22.0, and a checksum-pinned Torch 2.16.0+cpu wheel |

Environment variables used by documented local servers:

| Variable | Purpose |
| --- | --- |
| `ASSISTANT_API_KEY` | Required bearer key for `./run.sh serve` |
| `ASSISTANT_WEB_SEARCH` | Disabled unless set to `1` with a configured provider. Use public queries only. |
| `WEB_SEARCH_PROVIDER` | `wikipedia` by default (36 editions), `searxng` for general search, or `fake` for offline tests |
| `SEARXNG_BASE_URL` | Public HTTP(S) instance root with JSON enabled. I recommend HTTPS. Required for `searxng` only. |
| `OLLAMA_MODELS` | Optional override for the local Ollama blob directory used by the KEYE launcher |

</details>

## Fine-Tuning

### Original CPU LoRA

The first general experiment trains a LoRA adapter on SmolLM2-135M-Instruct inside the offline Docker image. The coding specialist uses the same CPU container path with Qwen2.5-Coder-0.5B-Instruct.

```bash
./run.sh train 2
./run.sh evaluate
./run.sh coder-train 1
./run.sh coder-evaluate
```

Preference-optimization experiments remain separate from supervised adapters:

```bash
./run.sh dpo-train
./run.sh dpo-evaluate
./run.sh dpo-v2-train
./run.sh dpo-v2-evaluate
```

See [DPO notes](docs/DPO.md), [DPO results](docs/DPO_RESULTS.md), and [DPO v2 results](docs/DPO_V2_RESULTS.md).

### Qwen3-4B QLoRA

The CUDA experiment requires a compatible NVIDIA GPU with at least 14 GiB visible VRAM. `src/train_qwen3_4b.py` and `src/keye_gpu.py` both refuse to start below that threshold. I keep the [current preparation and comparison commands](reports/runtime/keye-v3-stabilization.md#resume-on-authorized-cuda-hardware) with the release evidence. The historical merged archive uses an earlier system role.

#### History

I retain the [v2 build](datasets/keye-conversations-v2/README.md) and [earlier comparison procedure](reports/runtime/keye-v1-release.md#resume-on-cuda) for reproducibility. The following commands describe that earlier workflow on an authorized host with the pinned environment and reviewed data.

```bash
./run.sh keye-gpu
./run.sh keye-chat
```

Tokenizer and batch checks can run on CPU before any optimizer step:

```bash
python training/keye_snapshot.py --output .cache/keye-v2-seed
python src/train_qwen3_4b.py check-data --data .cache/keye-v2-seed
python src/train_qwen3_4b.py check-tokenizer --data .cache/keye-v2-seed --max-length 2048
python src/train_qwen3_4b.py check-batch --data .cache/keye-v2-seed --max-length 2048 --offline
```

The current KEYE candidate procedure keeps NF4, rank 16, alpha 32, dropout 0.05, and the pilot sampling weights. A failed run stays failed. Promotion remains a separate manual decision. See [QLoRA runbook](docs/QWEN3_4B_QLORA.md) and [GPU pilot notes](docs/KEYE_GPU.md).

### Training data

The original pilot snapshot merged reviewed multilingual records and technical QA. The historical v2 snapshot keeps the same 756-dialogue holdout in its source archive.

| Split | Records |
| --- | ---: |
| Training | 25,267 |
| Validation | 764 |
| Frozen holdout | 756 |
| Total | 26,787 |

- All 26,787 records use the exact versioned canonical system prompt.
- The dataset preserves 71 language labels. The preceding reviewed corpus contained 319 multi-turn training dialogues across 34 language labels. Coverage is not a claim of fluency.
- All training and validation records fit the 2,048-token context.
- Input tokens: 9,666,714 training and 292,078 validation. The holdout was integrity-checked, not tokenized during preparation.
- The pilot sampler retains all 19 new technical training examples and uses relative sampling weights: Aya (1), OASST1 (2), OASST2 (2).

The later v2 public seed contains 54 training, 8 validation, and 8 smoke-holdout dialogues. The optional private v2 build records 25,317 training and 772 validation rows after privacy quarantine.

The current [v3 snapshot](datasets/keye-conversations-v3/README.md) records 31,487 private training rows, 777 validation rows, and 18 small-holdout rows. The public CPU preflight build records 6,782 training, 18 validation, and 18 small-holdout rows. See [KEYE release status](#keye-release-status).

#### Sources and cleaning

The multilingual dataset combines [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1), [OpenAssistant OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2), and locally authored or reviewed dialogue examples.

The technical collection includes 35 licensed engineering documents and 3 reusable CC BY arXiv papers, plus 45 arXiv and 9 OpenAlex bibliographic metadata records. Sources include Transformers, TRL, PEFT, PyTorch, vLLM, llama.cpp, SGLang, OpenAI Cookbook, and Anthropic Cookbooks.

| Technical cleaning step | Count |
| --- | ---: |
| Source chunks screened | 6,617 |
| Filtered | 5,441 |
| Exact / near duplicates removed | 3 / 9 |
| Unique chunks retained | 1,164 |
| Reviewed QA pairs admitted | 30 (19 train, 11 validation) |

Only reviewed, source-grounded QA pairs are imported into training. Raw documents, provenance, quarantine data, and evaluation records remain separate. Pattern-based screening is not a guarantee that all private information or problematic content has been removed.

The full generated dataset and base weights are excluded from Git. The separately staged [dataset expansion](docs/DATASET_EXPANSION.md) is quarantine-only and not part of the active training snapshot. See [dataset provenance](docs/PRODUCTION_DATA.md), [merge and sampling details](docs/TECHNICAL_MERGED_DATASET.md), and the [machine-readable preflight](reports/technical-merged-preflight.json).

## Evaluation

### Original general assistant (SmolLM2-135M)

| Measurement | Base | LoRA |
| --- | ---: | ---: |
| Validation cross-entropy | 3.5643 | 2.8551 |
| Holdout heuristic passes | 7/15 | 8/15 |
| Golden-candidate heuristic passes | 9/20 | 12/20 |
| Median generation latency (5 prompts) | 4.390 s | 2.447 s |

### Coding specialist (Qwen2.5-Coder-0.5B)

| Measurement | Base | LoRA |
| --- | ---: | ---: |
| Validation cross-entropy | 1.68288 | 1.06912 |
| Strict code-block format | 3/8 | 8/8 |
| Python functional passes (draft) | 0/3 | 1/3 |
| Python functional passes (revised) | 0/3 | 2/3 |

Both experiments ran on an Intel Mac via CPU Docker containers. The small test sets and heuristic checks do not establish general accuracy, fluency, or production readiness. Reduced latency partly reflects shorter generated outputs, not increased throughput.

### Historical Qwen3-4B preflight

The merged data passed the real pinned tokenizer and PyTorch CPU collator check: input batch shape `[1, 260]`, 25 supervised tokens, zero schema errors, no model weights loaded, and zero optimizer steps. This establishes data-loader compatibility. It does not establish model quality or CUDA memory fit.

### KEYE V1 pilot and regression evidence

The historical T4 pilot reported validation loss moving from 2.292648 to 1.541875 after 128 updates. On the frozen 756-dialogue comparison, the parent produced 139 stop and 697 length finishes across 836 turns; the pilot adapter produced 618 stop and 218 length finishes. Completion rate is not a semantic grade.

The later v3 measurement reran the original 151 regression cases and opened 24 reserved generalization cases on the frozen pilot. The new regression run recorded 10/10 exact passes, 102 agreed review passes, 26 review fails, 3 disputed cases, and 10 length stops. The generalization run recorded 3/3 exact passes, 12 agreed review passes, 8 review fails, and 1 length stop. These are small application-benchmark results, not a general accuracy claim. Human review remains closed.

Detailed evidence: [general results](docs/RESULTS.md), [coding results](docs/CODER_RESULTS.md), [dialogue baseline failures](docs/PRODUCTION_DIALOGUE_BASELINE_RESULTS.md), [technical preflight](reports/technical-merged-preflight.json), [KEYE V1 baseline](reports/runtime/keye-v1-baseline.md), [KEYE V1 release evidence](reports/runtime/keye-v1-release.md), [KEYE v3 stabilization](reports/runtime/keye-v3-stabilization.md).

## Local API

Two local HTTP surfaces exist. They are experimental and must stay on loopback.

### Authenticated CPU assistant API

The original Python service binds to host loopback and uses bearer authentication for completion and search requests. It serves the original verified general adapter.

```bash
export ASSISTANT_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
./run.sh serve
```

In a second terminal, set the same key and call:

```bash
curl -fsS http://127.0.0.1:8089/healthz
curl -fsS http://127.0.0.1:8089/v1/chat/completions \
  -H "Authorization: Bearer $ASSISTANT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"candid-assistant","messages":[{"role":"user","content":"Explain a Git commit."}],"max_tokens":64}'
```

This API implements a bounded, non-streaming subset of the OpenAI-style chat interface. I use Wikipedia by default for enabled retrieval. SearXNG returns attributed snippets without fetching result pages. Both providers return up to three sources with fixed socket timeouts of eight and five seconds respectively. Search stays disabled unless explicitly enabled. See [API documentation](docs/API.md) and [web retrieval](docs/WEB_SEARCH.md).

### KEYE streaming API

`python3 -m api.keye_chat` starts an unauthenticated development server on `127.0.0.1:8191` after verifying the local Ollama export. The React workspace proxies `POST /v1/chat/stream` to that port. Keep both processes on loopback.

## Repository structure

```text
Finetune-KEYE/
├── api/            # KEYE chat launcher and streaming server
├── apps/web/       # React chat workspace
├── artifacts/      # Versioned adapters and verified artifact metadata
├── config/         # Training configuration, model catalog, prompt identity
├── contracts/      # Chat stream, usage, and evaluation schemas
├── data/           # Source examples, licensed research, and reviewed QA
├── datasets/       # Versioned KEYE and model-one dataset cards
├── deploy/space/   # Optional Gradio export runtime
├── docs/           # Architecture, research, runbooks, and evaluation
├── eval/           # Offline evaluation harness and KEYE regression cases
├── packages/       # Context, cache, and tool helpers
├── reports/        # Measured results, audit, and provenance manifests
├── scripts/        # Verification and environment helpers
├── services/       # Local orchestrator runtime
├── src/            # Data, training, evaluation, retrieval, and inference
├── tests/          # Data, API, security, and runtime tests
├── training/       # Snapshot builders and QLoRA helpers
├── Dockerfile
└── run.sh
```

<details>
<summary>Project structure notes</summary>

- `artifacts/` stores committed adapter metadata and selected adapter weights. Base checkpoints are downloaded separately and verified by hash.
- `data/raw/tech_research/` holds the licensed research corpus. Those files remain training-ineligible until reviewed QA is admitted.
- `datasets/keye-conversations-v2/` documents the public seed and the private reviewed build. Generated private snapshots stay in ignored cache directories.
- `eval/keye-v1/` holds the 151 regression cases and 24 generalization cases. Those prompts are excluded from training.
- `reports/runtime/` holds KEYE V1 baseline, inference, and release evidence.
- `.cache/`, `runs/`, and downloaded weights are local working directories and are not part of the published source tree.

</details>

## Security and limitations

- Model downloads use pinned revisions, verified hashes, safetensors, and disabled remote code execution.
- The CPU training and evaluation containers run non-root, without elevated capabilities, with network access disabled after downloads.
- The application validates message roles, controls prompt boundaries, limits payloads, and treats external retrieval as untrusted evidence.
- Credentials, personal conversations, and sensitive data must not be committed or submitted to public retrieval or hosting.
- Generated text can be false, unsafe, incomplete, or susceptible to prompt injection. Do not automatically execute generated code or expose the development HTTP servers to the Internet.

The [production readiness gates](docs/PRODUCTION_READINESS.md) require independent semantic, security, coding, latency, and operational evaluation before promotion. To inspect the current gate, run `python3 src/release_gate.py`. A failing gate is an expected blocker.

For vulnerability reporting, see [SECURITY.md](SECURITY.md) and the [privacy rules](docs/PRIVACY.md).

<details>
<summary>Troubleshooting</summary>

| Symptom | What to check |
| --- | --- |
| `python3 -m api.keye_chat` exits before serving | Confirm Ollama is on `127.0.0.1:11434`, the tag is `keye-v1-tuned:latest`, and the installed digest, GGUF hash, and Qwen template match the launcher checks in `api/keye_chat.py`. |
| Browser opens but chat fails | Confirm the API is on port 8191 and the Vite workspace is on port 4288. The KEYE Vite mode proxies `/v1/chat/stream` to 8191. |
| `./run.sh serve` refuses to start | Export `ASSISTANT_API_KEY` first. The serve path requires that variable. |
| Completion request returns 401 | Send `Authorization: Bearer $ASSISTANT_API_KEY` with the same key used to start the server. |
| CUDA training refuses to start | The Qwen3-4B path requires a visible NVIDIA GPU with at least 14 GiB memory. CPU fallback is not provided. |
| Docker CPU build fails on architecture | The pinned Torch wheel is Linux x86-64. Other hosts need a separately verified environment. |
| `python3 src/release_gate.py` exits 1 | This is the current expected production status: `NOT READY FOR PRODUCTION`. |
| Search returns no evidence | Retrieval is opt-in. Set `ASSISTANT_WEB_SEARCH=1` only for intentional public queries, and treat returned text as untrusted. |
| Dataset commands cannot find `.cache/...` | Full generated snapshots and base weights are excluded from Git. Rebuild or restore the reviewed local archive before training checks. |

</details>

## Docs

| Topic | Reference |
| --- | --- |
| Architecture and research | [System architecture](docs/SYSTEM_ARCHITECTURE.md), [research decisions](docs/RESEARCH.md), [project flow](docs/PROJECT_FLOW.md) |
| Data provenance and preparation | [Dataset card](docs/DATASET_CARD.md), [multilingual dataset](docs/PRODUCTION_DATA.md), [OASST1](docs/OASST1_MULTITURN_EXTENSION.md), [OASST2](docs/OASST2_MULTITURN_EXTENSION.md) |
| Current dataset and training | [Prompt migration](docs/CRITICAL_ANALYST_PROMPT.md), [merged data](docs/TECHNICAL_MERGED_DATASET.md), [QLoRA runbook](docs/QWEN3_4B_QLORA.md), [KEYE conversations v2](datasets/keye-conversations-v2/README.md), [KEYE conversations v3](datasets/keye-conversations-v3/README.md) |
| Evaluation and comparisons | [General model](docs/RESULTS.md), [coding workflow](docs/CODING_MODEL.md), [eval contract](docs/eval/eval-contract.md), [pre-training audit](docs/PRETRAINING_AUDIT_2026_12_24.md), [KEYE v3 stabilization](reports/runtime/keye-v3-stabilization.md), [VS Code data comparison](docs/DATASET_COMPARISON.md) |
| Runtime and retrieval | [Rey beta](docs/REY_BETA.md), [KEYE GPU chat](docs/KEYE_GPU.md), [local API](docs/API.md), [public retrieval](docs/WEB_SEARCH.md), [chat UI](docs/ui/README.md) |
| Security and deployment | [Security audit](docs/SECURITY_AUDIT.md), [iteration audit](docs/AUDIT_ITERATION.md), [safety dataset](docs/SAFETY_DATASET.md), [deployment preparation](docs/DEPLOYMENT.md) |

## Development

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests
bash -n run.sh
```

CI also runs dataset regeneration checks, `python -m compileall -q src tests deploy scripts`, and `bash -n scripts/smoke-api.sh`. See [.github/workflows/data.yml](.github/workflows/data.yml).

Changes should preserve frozen evaluation data, pinned artifact identities, reproducible reports, and security boundaries. Keep contributions focused and include test evidence. Never publish credentials or unreviewed private data.

Maintained by [Reyansh Dixit](https://github.com/ReyanshDixit).
