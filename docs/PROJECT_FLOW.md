# Project flow

This diagram separates the implemented first-run pipeline from the experimental multilingual candidate.

## Implemented first-run pipeline

```mermaid
flowchart TD
I["Original synthetic JSONL examples"] --> P["prepare.py: clean and validate"]
P --> S["Clean train, validation and test splits + SHA-256 manifest"]
S --> T["Train split"]
S --> H["Held-out validation and test / golden prompts"]
F["Pinned public model and CPU PyTorch wheel"] --> V["Fetch and verify hashes"]
V --> B["Frozen HuggingFaceTB/SmolLM2-135M-Instruct base"]
T --> L["train.py: LoRA SFT; rank 8, alpha 16; query/value; assistant-only loss"]
B --> L
L --> A["Safetensors adapter + training metrics"]
B --> E["evaluate.py: compare base and adapted model"]
A --> E
H --> E
E --> R["Held-out outputs, loss and heuristic reports"]
T --> C["CNN and GRU intent baselines"]
H --> C
C --> R
B --> LO["Verified local load: base + adapter"]
A --> LO
U["User request"] --> API["Authenticated loopback HTTP API"]
LO --> API
API --> OUT["/healthz and /v1/chat/completions"]
CHECK["Unit, integration and API smoke tests"] -. verify .-> API
R --> G{"Ready for production?"}
G -->|"No: factual and safety failures observed"| N["Experimental prototype; further evaluation required"]
```

Training and evaluation run offline after pinned downloads. The application is not a security boundary or a trusted source of facts; see [results](RESULTS.md), [API](API.md), and [architecture](SYSTEM_ARCHITECTURE.md).

## Experimental multilingual candidate

```mermaid
flowchart TD
Y["Pinned Aya train data"] --> P["production_data.py: filter, deduplicate and partition"]
D["Curated multi-turn dialogues, including reviewed OASST1 row"] --> P
P --> M["71-label train, validation and holdout + manifest"]
M -->|"optional"| X["Reviewed OASST1 multi-turn extension"]
O["OASST1 train source"] --> X
X --> F["Checksum-verified expanded dataset"]
F --> PF["1,024-token retention preflight"]
PF --> TR["Planned QLoRA training: not yet run"]
Q["Qwen3-4B-Instruct-2507 candidate"] --> TR
GPU["Compatible free CUDA GPU required"] --> TR
TR -. planned .-> EV["Independent held-out, per-language quality and safety evaluation"]
EV -. required .-> G["Review gates before any promotion"]
Q --> LOCAL["Existing quantized 4B package for local interactive tests"]
RP["Language-neutral prompt + bounded history"] --> LOCAL
```

Data coverage and preflight counts are not evidence of model fluency. No 4B QLoRA run or production promotion is claimed. See [production data](PRODUCTION_DATA.md), [OASST1 extension](OASST1_MULTITURN_EXTENSION.md), [preflight](QWEN3_4B_PREFLIGHT.md), and [training plan](QWEN3_4B_QLORA.md).
