# Assistant Fine-Tune

<p>
  <a href="https://www.python.org/"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white"></a>
  <a href="https://huggingface.co/docs/transformers"><img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black"></a>
  <a href="https://www.docker.com/"><img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white"></a>
  <a href="https://ollama.com/"><img alt="Ollama" src="https://img.shields.io/badge/Ollama-222222?style=flat&logo=ollama&logoColor=white"></a>
  <a href="https://github.com/ReyanshDixit/assistant-finetune/actions"><img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat&logo=githubactions&logoColor=white"></a>
</p>

A local fine-tuning and evaluation framework for building small, multilingual AI assistants. It brings together curated training data, reproducible LoRA and QLoRA experiments, held-out evaluation, and local inference with explicit privacy and security boundaries.

**Rey** is the experimental assistant interface built on this framework. It uses existing pretrained models rather than a model trained from scratch.

> **Research status:** The CPU-based general and coding adapters have been trained and evaluated. The current Qwen3-4B multilingual candidate has passed dataset and tokenizer validation, but its GPU fine-tuning and independent quality evaluation are pending. It is not a production-ready assistant.

[Quick start](#quick-start) · [Architecture](#architecture) · [Dataset](#training-data) · [Results](#measured-results) · [Local API](#local-api) · [Documentation](#documentation)

## What the project does

- **Fine-tuning:** supervised LoRA on small language models, with a separate CUDA QLoRA training path for Qwen3-4B.
- **Data engineering:** source-pinned multilingual instruction and dialogue datasets, deduplication, privacy screening, structured technical QA, and checksum-verified splits.
- **Evaluation:** matched base-versus-adapter comparisons, independent holdout prompts, functional coding checks, latency measurements, and documented failures.
- **Local inference:** an interactive terminal, VS Code tasks, and a bounded, authenticated HTTP API for supported local models.
- **Optional retrieval:** source-attributed public web and Wikipedia search; disabled by default.
- **Reproducibility:** versioned prompts, model and dataset hashes, configuration files, Docker isolation, and automated repository checks.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Language | Python 3.11, Bash |
| Deep learning | PyTorch, Hugging Face Transformers, PEFT |
| Adaptation | LoRA; QLoRA with bitsandbytes, Accelerate and NF4 quantization |
| Model artifacts | Safetensors; pinned Hugging Face checkpoint revisions |
| Data | JSONL (structured chat messages), Parquet, PyArrow, DuckDB |
| Local runtime | Docker, Ollama (quantized Qwen3-4B), VS Code |
| Interfaces | Python HTTP API, optional Gradio demo bundle |
| Verification | Python unittest, GitHub Actions, pip-audit, SHA-256 manifests |

Dependency versions for the CPU and planned CUDA environments are separately pinned in the [Dockerfile](Dockerfile) and [CUDA requirements](scripts/qwen3-4b-cuda-requirements.txt).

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
```

The training pipeline keeps system and user tokens out of the supervised loss and trains on assistant answers and closing tokens. Evaluation and promotion remain separate from training, and new adapters never automatically replace the runtime default.

See the [system architecture](docs/SYSTEM_ARCHITECTURE.md) and [canonical system prompt](docs/CRITICAL_ANALYST_PROMPT.md).

## Models

| Model | Purpose | Status |
| --- | --- | --- |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | General assistant LoRA | CPU experiment completed |
| [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) | Coding, critique and repair | CPU experiment completed |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Multilingual, multi-turn assistant | Local baseline available; QLoRA training pending |

The CNN and GRU/RNN experiments are independent intent classifiers used for comparison, not components of the Transformer assistant. See [deep learning experiments](docs/DEEP_LEARNING.md).

## Quick start

For the original CPU experiment, install Python 3 and Docker, then clone the repository. The pinned CPU wheel in the Docker build targets Linux x86-64; other architectures need an independently verified compatible environment.

```bash
git clone https://github.com/ReyanshDixit/assistant-finetune.git
cd assistant-finetune

./run.sh prepare
./run.sh build
./run.sh download
./run.sh versions
./run.sh train 2
./run.sh evaluate
./run.sh audit
```

The first download retrieves a pinned public checkpoint; training and evaluation run offline in the container. The original small-model workflow does not require a GPU or a commercial model API.

### Interactive chat

```bash
./run.sh interactive
./run.sh chat "Explain a Git commit in one sentence."
```

With the pinned local Ollama model already prepared, try Qwen3-4B or the Rey beta interface:

```bash
./run.sh interactive --model qwen3-4b
./run.sh interactive --model qwen3-4b --rey-beta
./run.sh interactive --model qwen3-4b --rey-beta --skill coding
```

Rey beta supports explicit skills for chat, coding, learning, writing, planning, and research. Skills change response guidance rather than granting tools or network access. In VS Code, use **Rey: Beta Chat (Built by Reyansh)**. See [Rey beta](docs/REY_BETA.md) and [runtime prompt boundaries](docs/RUNTIME_PROMPT_SYSTEM.md).

### Qwen3-4B training preparation

The QLoRA path requires a compatible NVIDIA CUDA environment; at least 14 GiB of visible VRAM is recommended by the current experiment plan. GPU compatibility, memory use and end-to-end training are not yet verified.

First reproduce the [reviewed source snapshot and system-role migration](docs/CRITICAL_ANALYST_PROMPT.md) or use an existing checksum-verified local snapshot. The pinned tokenizer dependencies, environment and data commands are documented in [technical dataset merge](docs/TECHNICAL_MERGED_DATASET.md).

```bash
python src/merge_technical_dataset.py
python src/train_qwen3_4b.py check-data
python src/train_qwen3_4b.py check-batch --cache .cache/analyst-tokenizer --offline
```

This checks the dataset and a real CPU trainer batch without loading model weights or taking optimizer steps. For the separate GPU pilot and independent dialogue evaluation, follow the [QLoRA runbook](docs/QWEN3_4B_QLORA.md).

## Training data

The latest prepared snapshot merges reviewed multilingual records and technical QA without changing the frozen holdout.

| Split | Records |
| --- | ---: |
| Training | 25,267 |
| Validation | 764 |
| Frozen holdout | 756 |
| Total | 26,787 |

- All 26,787 records use the exact versioned canonical system prompt.
- The dataset preserves 71 language labels; the preceding reviewed corpus contained 319 multi-turn training dialogues across 34 language labels. Coverage is not a claim of fluency.
- All training and validation records fit the 2,048-token context.
- Input tokens: 9,666,714 training and 292,078 validation. The holdout was integrity-checked, not tokenized during preparation.
- The pilot sampler retains all 19 new technical training examples and uses relative sampling weights: Aya (1), OASST1 (2), OASST2 (2).

### Sources and cleaning

The multilingual dataset combines [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1), [OpenAssistant OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2), and locally authored or reviewed dialogue examples.

The technical collection includes 35 licensed engineering documents and 3 reusable CC BY arXiv papers, plus 45 arXiv and 9 OpenAlex bibliographic metadata records. Sources include Transformers, TRL, PEFT, PyTorch, vLLM, llama.cpp, SGLang, OpenAI Cookbook and Anthropic Cookbooks.

| Technical cleaning step | Count |
| --- | ---: |
| Source chunks screened | 6,617 |
| Filtered | 5,441 |
| Exact / near duplicates removed | 3 / 9 |
| Unique chunks retained | 1,164 |
| Reviewed QA pairs admitted | 30 (19 train, 11 validation) |

Only reviewed, source-grounded QA pairs are imported into training. Raw documents, provenance, quarantine data, and evaluation records remain separate. Pattern-based screening is not a guarantee that all private information or problematic content has been removed.

The full generated dataset and base weights are excluded from Git. The separately staged [dataset expansion](docs/DATASET_EXPANSION.md) is quarantine-only and not part of the active training snapshot. See [dataset provenance](docs/PRODUCTION_DATA.md), [merge and sampling details](docs/TECHNICAL_MERGED_DATASET.md), and the [machine-readable preflight](reports/technical-merged-preflight.json).

## Measured results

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

### Latest Qwen3-4B preflight

The merged data passed the real pinned tokenizer and PyTorch CPU collator check: input batch shape `[1, 260]`, 25 supervised tokens, zero schema errors, no model weights loaded, and zero optimizer steps. This establishes data-loader compatibility, **not** model quality or CUDA memory fit.

Detailed evidence: [general results](docs/RESULTS.md), [coding results](docs/CODER_RESULTS.md), [dialogue baseline failures](docs/PRODUCTION_DIALOGUE_BASELINE_RESULTS.md), [technical preflight](reports/technical-merged-preflight.json).

## Local API

The experimental Python HTTP service binds to host loopback and uses bearer authentication for completion and search requests. It serves the original verified general adapter; it is not a hosted service.

```bash
export ASSISTANT_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
./run.sh serve
```

In a second terminal, securely set the same key and call:

```bash
curl -fsS http://127.0.0.1:8089/healthz
curl -fsS http://127.0.0.1:8089/v1/chat/completions \
  -H "Authorization: Bearer $ASSISTANT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"candid-assistant","messages":[{"role":"user","content":"Explain a Git commit."}],"max_tokens":64}'
```

The API implements a bounded, non-streaming subset of the OpenAI-style chat interface, not full API compatibility. Optional retrieval supports source-attributed excerpts from public search and 36 selectable Wikipedia editions. Search is disabled unless explicitly enabled. See [API documentation](docs/API.md) and [web retrieval](docs/WEB_SEARCH.md).

## Repository structure

```text
assistant-finetune/
├── artifacts/     # Versioned adapters and verified artifact metadata
├── config/        # Training configuration and prompt identity
├── data/          # Source examples, licensed research and reviewed QA
├── deploy/space/  # Optional Gradio export runtime
├── docs/          # Architecture, research, runbooks and evaluation
├── reports/       # Measured results, audit and provenance manifests
├── scripts/       # Verification and environment helpers
├── src/           # Data, training, evaluation, retrieval and inference
├── tests/         # Data, API, security and runtime tests
├── Dockerfile
└── run.sh
```

## Security and limitations

- Model downloads use pinned revisions, verified hashes, safetensors and disabled remote code execution.
- The CPU training and evaluation containers run non-root, without elevated capabilities, with network access disabled after downloads.
- The application validates message roles, controls prompt boundaries, limits payloads and treats external retrieval as untrusted evidence.
- Credentials, personal conversations and sensitive data must not be committed or submitted to public retrieval or hosting.
- Generated text can be false, unsafe, incomplete or susceptible to prompt injection. Do not automatically execute generated code or expose the development HTTP server to the Internet.

The [production readiness gates](docs/PRODUCTION_READINESS.md) require independent semantic, security, coding, latency and operational evaluation before promotion. To inspect the current gate, run `python3 src/release_gate.py`. A failing gate is an expected blocker, not a reason to weaken the evaluation.

For vulnerability reporting, see [SECURITY.md](SECURITY.md) and the [privacy rules](docs/PRIVACY.md).

## Documentation

| Topic | Reference |
| --- | --- |
| Architecture and research | [System architecture](docs/SYSTEM_ARCHITECTURE.md), [research decisions](docs/RESEARCH.md) |
| Data provenance and preparation | [Dataset card](docs/DATASET_CARD.md), [multilingual dataset](docs/PRODUCTION_DATA.md), [OASST1](docs/OASST1_MULTITURN_EXTENSION.md), [OASST2](docs/OASST2_MULTITURN_EXTENSION.md) |
| Current dataset and training | [Prompt migration](docs/CRITICAL_ANALYST_PROMPT.md), [merged data](docs/TECHNICAL_MERGED_DATASET.md), [QLoRA runbook](docs/QWEN3_4B_QLORA.md) |
| Evaluation and comparisons | [General model](docs/RESULTS.md), [coding workflow](docs/CODING_MODEL.md), [pre-training audit](docs/PRETRAINING_AUDIT_2026_12_24.md), [multilingual boundary holdout](data/multilingual/safety-holdout.jsonl), [VS Code data comparison](docs/DATASET_COMPARISON.md) |
| Runtime and retrieval | [Rey beta](docs/REY_BETA.md), [local API](docs/API.md), [public retrieval](docs/WEB_SEARCH.md) |
| Security and deployment | [Security audit](docs/SECURITY_AUDIT.md), [iteration audit](docs/AUDIT_ITERATION.md), [safety dataset](docs/SAFETY_DATASET.md), [deployment preparation](docs/DEPLOYMENT.md) |

## Development

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests
bash -n run.sh
```

Changes should preserve frozen evaluation data, pinned artifact identities, reproducible reports, and security boundaries. Keep contributions focused and include test evidence; never publish credentials or unreviewed private data.

Maintained by [Reyansh Dixit](https://github.com/ReyanshDixit).
