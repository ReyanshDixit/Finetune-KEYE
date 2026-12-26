# KEYE conversations v3

I prepared an experimental SFT snapshot for Qwen3-4B-Instruct-2507. The installed adapter has never trained on this snapshot. The [split manifest](manifest.json) gives row counts and byte hashes. Only the mixed private build is eligible for the training command.

| Snapshot | Train | Validation | Small holdout |
| --- | ---: | ---: | ---: |
| [v2 private](../keye-conversations-v2/) | 25,317 | 772 | 8 |
| v3 private | 31,487 | 777 | 18 |
| v3 public CPU preflight | 6,782 | 18 | 18 |

## What changed

I screened the v2 parent and removed 557 training groups and five validation groups. I added 6,632 checked arithmetic dialogues and 95 new synthetic training dialogues. This adds 6,727 rows before exclusions and 6,170 net. I stopped 8,513 short of 40,000. More English arithmetic would amplify the largest new bias. Further expansion needs reviewed everyday conversations, natural code switching, sustained multi-turn tasks and executable engineering problems.

The [115 original dialogues](seed.jsonl) include 95 train, ten validation and ten held out. I labelled 59 new training dialogues English, 15 Hinglish, 12 Hindi, three Spanish, three Japanese and three French. There are 29 training categories, including ML, technical debugging, security, uncertainty, correction and creative writing. See groups `keye-v3-019` for ambiguous ports, `030` for evidence arithmetic, `080` for embedding lookup and `087` for isolating quantization. The public build has one extra accepted arithmetic question because it lacks the private exclusion inventory.

I keep detailed private statistics on the machine with the archive. The local manifest lists counts by category, source, language and number of exchanges, plus rejections by origin, split and cause. The audit below gives the selected distribution and supervised tokens by category. The [public audit](public-audit.json) and full public statistics in the manifest reproduce without any private material.

## Source and license inventory

- The [source index](sources.json) records revision, UTC acquisition time, attribution, byte and notice hashes, license and use. OpenAI's GSM8K **train** file is the only newly imported text. I keep questions and verified equation steps under the [MIT notice](GSM8K-LICENSE.txt), copied with every materialization. Neither test data nor raw reasoning prose is used.
- I used primary sources as factual references for independently written answers. The index covers CPython (PSF), PyTorch and Go (BSD), Node and Rust (MIT), OpenTelemetry and retrieval research (Apache), PostgreSQL, Git and Linux (GPL), Java (GPL with Classpath exception), TypeScript and React (CC BY) and web specification prose (CC BY-SA). The [existing reference index](../../config/keye-references.json) covers MCP and model tooling. Upstream text, documentation and code retain their own terms. Original project material receives no additional license here.
- I preserved [v2](../keye-conversations-v2/README.md) provenance, including [Aya](../../docs/MULTILINGUAL.md), [OpenAssistant 1](../../docs/OASST1_MULTITURN_EXTENSION.md) and [OpenAssistant 2](../../docs/OASST2_MULTITURN_EXTENSION.md) under Apache-2.0, plus the [reviewed technical merge](../../docs/TECHNICAL_MERGED_DATASET.md). Keep the original notices and provenance sidecar with the private source. This card grants no right to redistribute the archive.

## Quality and split boundaries

The builder verifies the v2 manifest, archive, GSM input and MIT notice. Each group contains complete user and assistant pairs, language, task and source. Migration adds `prompt_version=keye-conversation-v3` and exactly one [system role](../../services/orchestrator/prompts/keye_v3.md). The legacy reader still recognizes v2. Training verifies the template and supervises only assistant content and one EOS per answer. A changed split, prompt or metadata fingerprint stops preflight.

I reserved evaluation prompts before ingestion. I processed small holdout, validation and train in that order, retaining group boundaries. The exclusion index includes [both v1 suites](../../eval/keye-v1/) and the [24-case v3 blind split](../../eval/keye-v3/manifest.json) for exclusion only. The private build also checks all 756 frozen conversations in place. Their SHA-256 is `6a1370bb5dcb5adbae1d8fa813c31a04071480dcf0f38ef0406cc53b4120d024`. I did not move external holdout rows into a new split.

I rejected normalized matches, digit-normalized templates and word bigram sets with Jaccard similarity at least 0.8 for prompts with six or more tokens. I screened for contact and credential patterns, envelopes, role text, URLs, generic openings and an answer already seen three times. These tests cannot establish semantic or topic independence. Shared source families, translated paraphrases, language mislabelling, stale facts and privately imported answer errors remain possible. No aggregate human factual score is available.

For 7,473 arithmetic inputs I required 2–12 annotated operations, checked decimal expressions as exact fractions with a restricted syntax tree and compared the last result with the supplied integer. The private build rejected 841 inputs. These include 499 step-count or final-format failures, 224 final disagreements, 64 invalid equation checks, 38 privacy or markup hits, 11 unsupported forms and five overlap hits. This validates arithmetic consistency only. Missing steps, bad premises or the wrong equation for a story can survive.

## Reproduction

Use Python 3.11+ from the repository root, a fresh output directory and a verified local archive for the mixed build. Keep all generated files private. Omit `--archive "$archive"` and use another directory to reproduce the public preflight.

```sh
set -eu
umask 077
mkdir -p .cache/keye-v3
gsm=.cache/keye-v3/gsm.jsonl
archive="$HOME/Downloads/KEYE-reviewed-technical-dataset-v1.zip"
data=.cache/keye-v3/mixed
url=$(python3 -c 'import json; print(json.load(open("datasets/keye-conversations-v3/sources.json"))["openai/gsm8k-train"]["source_url"])')
curl --fail --silent --show-error --proto '=https' "$url" -o "$gsm"
python3 training/keye_v3.py --gsm "$gsm" --archive "$archive" --inspect
python3 training/keye_v3.py --gsm "$gsm" --archive "$archive" --output "$data"
python3 src/train_qwen3_4b.py check-data --data "$data"
python3 src/train_qwen3_4b.py check-tokenizer --data "$data" --max-length 2048
python3 src/train_qwen3_4b.py check-batch --data "$data" --max-length 2048 --offline
tokenizer=.cache/qwen3-4b/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer.json
python3 training/keye_audit.py --data "$data" --tokenizer "$tokenizer"
```

The independent sizing check uses Node 24 and the pinned tokenizer. It measures lengths and selected groups without loading weights. I compared its public counts with the trainer. The private sizing check found all 31,487 training rows within 2,048 tokens. The supported trainer and batch checks still need to run on that full build.

| Private offline sizing, seed 42 | v2 | v3 |
| --- | ---: | ---: |
| Assistant and EOS tokens before sampling | 2,787,447 | 2,980,900 |
| Selected dialogues | 2,048 | 2,048 |
| Selected assistant and EOS tokens | 236,760 | 212,603 |
| Selected multi-turn dialogues | 323 | 342 |

I retained the pilot sampler for older snapshots. The v3 experiment limits GSM to one eighth when enough other records exist. The sampled mix includes 256 GSM records and all 95 new authored groups. Shorter answers reduce supervised tokens even as the total corpus grows. A full-epoch improvement cannot be inferred from the sample. See the [release report](../../reports/runtime/keye-v3-stabilization.md) for the CPU checks, GPU commands and limitations.
