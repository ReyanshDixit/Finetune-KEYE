# Dataset card: model-one-v1

## Counts

Before this slice, the frozen evaluation dataset was `datasets/multilingual-v1`:

| Split | Records |
| --- | ---: |
| train | 798 |
| holdout | 187 |
| total | 985 |

`datasets/multilingual-v1` is unchanged. `datasets/model-one-v1` adds 3,220 net-new, deduplicated examples:

| Split | Records | SHA-256 |
| --- | ---: | --- |
| train | 2,576 | `6083346db7fc4fa2717a3fb28bb489451f1868238adeb2f44f0806c844476679` |
| holdout (frozen) | 644 | `5950af410f0df5381e4d8aca5e57487da0390b79d179ef78a587e2c6f34f34da` |
| total | 3,220 | combined `194d3ca4a9f40a7e617361af2c6a64551f1018336f79ac6cde849b69b0cf5430` |

After the addition, the two frozen slices together contain 4,205 examples. Combined total is a count only; training and evaluation still treat the slices as separate files.

## Category and language distribution

Each of the seven task categories has 460 examples.

| Task category | Records |
| --- | ---: |
| multi_turn_conversation | 460 |
| web_grounded_qa | 460 |
| tool_use_search_fetch | 460 |
| factual_correction | 460 |
| refusal_and_prompt_injection | 460 |
| code_and_reasoning | 460 |
| multilingual | 460 |

| Language | Records |
| --- | ---: |
| en | 2,818 |
| de | 58 |
| es | 58 |
| fr | 58 |
| hi | 57 |
| hinglish | 57 |
| ja | 57 |
| pt | 57 |

The multilingual category itself is balanced across those eight labels. English remains the majority because the other six categories are technical English.

## Sources and licenses

Every row is original text authored for this repository and marked `CC0-1.0`. Grounded and tool-use rows cite public documentation pages; they paraphrase the technical point and do not copy documentation prose.

Cited pages, retrieved on 2026-12-24:

- Python documentation: `json`, `asyncio`, `pathlib`, `hashlib`, and the data structures tutorial
- RFC 8259, RFC 3986, RFC 9110
- MDN Array.map and HTTP status references
- Go language specification and Effective Go
- PostgreSQL SELECT and indexes
- Kubernetes Pods and Services
- The Rust Book chapters on ownership and generics
- WCAG 2.2 and the HTML living standard

No private chats, credentials, or user data were added. Holdout prompts from `datasets/multilingual-v1` were excluded.

## Collection method

`python3 datasets/build_model_one.py` builds the slice with seed 42. It writes `messages` for assistant-only loss, plus `prompt` and `answer` for the existing trainer. Every row stores `provenance`, `license`, `source_url`, `retrieval_date`, `content_hash`, `language`, `task_category`, and `requires_search`. Deduplication uses the normalized prompt-answer pair and the SHA-256 content hash. The holdout is stratified by `(language, task_category)` at 20% and then frozen.

## Leakage and holdout policy

```bash
python3 datasets/check_leakage.py --dataset datasets/multilingual-v1
python3 datasets/check_leakage.py --dataset datasets/model-one-v1
```

The second command fails if any model-one holdout prompt or content hash appears in model-one train, or if any model-one prompt appears in the multilingual-v1 holdout.

## Limitations

- Examples are original paraphrases, not native-speaker review and not a live crawl of every cited page on each training run.
- Deduplication is exact after normalization. Near-duplicates and template families can remain.
- English technical rows outnumber the other languages.
- Refusal rows teach a safe decline; they are not a complete safety evaluation.
- Smoke evaluation scores frozen reference answers. Those scores are pipeline checks, not live model quality.
- This card is not a claim of production readiness.
