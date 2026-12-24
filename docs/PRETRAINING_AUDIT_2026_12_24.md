# Pre-training repository and data audit (2026-12-24)

## Change and motivation

The experimental Qwen3-4B assistant remains below the production dialogue
quality gate. Before any GPU run, reconcile the independently edited Mac
checkout with the previously verified corpus and improve the supply of
short, complete multilingual conversations. This is data and code work,
not model fine-tuning or a change of deployed weights.

## Metrics and verification

### Original checkout and GitHub

Read-only audit of the VS Code project checkout and its remote first:

- Local `main`, local `origin/main`, and live GitHub `main` all resolved to
  `a969c11ae0f149a338d81f5c34215bdce98f8e59`. No tracked modifications,
  nonignored untracked files or unpushed main commits were present.
- [PR #24](https://github.com/ReyanshDixit/assistant-finetune/pull/24) was
  merged. The later reviewed OpenAssistant row and project-flow document
  were also present on GitHub, with successful main CI. The latter two
  changes were not a separate GitHub PR; this audit does not rewrite history.
- [Main CI run 51506649766](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51506649766)
  succeeded, including 114 tests in 8.955 seconds, reproducible data checks,
  syntax checks and data diff check.
- Inventoried 238 tracked files. Parsed 77 Python sources/tests, 59 JSON
  files and 22 JSONL files (1,831 records) without errors; checked shell
  syntax individually. This verifies parseability, not exhaustive semantic
  correctness of all source files or all examples.
- Compared 12 files changed since the previously verified main `79b2ffd`:
  guide/architecture/flow documentation, source and training validation,
  tests, curated conversations and the OpenAssistant license. Earlier
  output files are not overwritten when a new split fails validation.
- The 13 new curated records are 12 synthetic everyday English/Hinglish
  exchanges and one licensed, manually selected English OASST1 task-list
  conversation. A qualitative read of these 13 found useful clarification,
  correction, arithmetic, grounded context, limits and concise follow-ups.
  They do not establish universal language coverage.

### Frozen data reconciliation

| Dataset snapshot | Train records | Multi-turn train | Validation | Holdout |
| --- | ---: | ---: | ---: | ---: |
| Original Aya and curated | 24,996 | 67 | 693 | 693 |
| Prior OASST1 expanded | 25,216 | 287 | 736 | 737 |
| Skydive editorial base | 25,009 | 80 | 693 | 693 |
| Verified editorial plus previous OASST1 | 25,229 | 300 | 736 | 737 |
| OASST2 label-filtered candidate (exploratory) | 25,289 | 360 | 753 | 756 |
| OASST2 reviewed training candidate | 25,248 | 319 | 753 | 756 |

The append-only reconciliation adds all 13 reviewed editorial records to the
former expanded training set; both evaluation files remain byte identical.
The reviewed OpenAssistant source IDs map to an intact source path in a
previously unused tree. All new normalized prompts are disjoint from the
previous split prompts. The combined training set contains 24,929 Aya
instructions, 221 OASST1 paths, and 79 original authored dialogues. It
contains 25,546 complete assistant turns, but multi-turn records cover only
34 of the 71 language labels. The remaining 37 labels have instruction
coverage alone; this is a specific unresolved quality gap, not universal
multilingual fluency. The resulting train SHA-256 is
`62912ebdade33da9b6377947cd0e27563d1d614a3004b9356aa6331efbead319`.

All five existing local manifests matched their respective split hashes.
The most recent local `production-oasst-review` manifest matches the
current curated source SHA-256
`a67498cbc17e6bfe8f69f0e30bb83473bf452489cb241af015ba30027083d46b`.
It has 25,009 training records, 80 multi-turn examples, 693 validation and
693 holdout rows, covering 71 language labels. Its validation and holdout
are byte-identical to the older original Aya/curated base. The previous
expanded OASST1 snapshot has 25,216 training records, 287 multi-turn
examples, 736 validation and 737 holdout rows. The two snapshots are not
interchangeable: the new editorial build omits the old 220 imported
training conversations and their 87 separate evaluation paths. The old
GPU bundle is therefore stale and must not be submitted. Keep the old
expanded evaluation sets fixed; add only genuinely new reviewed training
records instead of repartitioning old prompts.

### OASST2 quality screening

The OASST2 train source contains 128,575 messages and 13,162 conversation
trees. It significantly overlaps OASST1. After excluding shared release-1
message IDs and whole trees (release-1 validation identity columns are
used only for exclusion, not text or labels), 3,331 distinct trees remain.
Strict intact-path/review/PII filters accepted 96 paths: 60 train, 17
validation and 19 holdout. All old train and evaluation files remain exact
prefixes. The exploratory expansion covers 13 already represented
multi-turn languages; it does not add a 35th multi-turn language.

One candidate training path per new-source language was inspected. Several
still have defects despite review labels: invalid inline CSS, time-sensitive
population and budget figures, and unsupported restaurant recommendations.
An apparent planet-classification problem was inspected in full and was not
a confirmed error (the answer explicitly excludes Pluto). These are examples of why label
thresholds alone cannot certify the dataset. Do not train the exploratory
snapshot as if it were a gold dataset. Review and exclude poor paths while
preserving the existing evaluation splits; evaluate any later model
separately.

A further pass inspected all 60 newly screened training paths. It retained
only 19 conservative examples (40 supervised assistant answers before
tokenization) across eight language labels; 41 were rejected, including
unsupported or dated facts, wrong code, style problems and unclear answers.
The original train prefix and all previous evaluation rows are preserved;
newly added exploratory validation and holdout paths remain separated. The
reviewed snapshot has 25,248 train records including 319 multi-turn, 753
validation and 756 holdout, each with 71 language labels. It still covers
34 multi-turn train language labels. Independent `check-data` passed and
all three original expanded split byte prefixes were verified.

Final reviewed data hashes:

| File | SHA-256 |
| --- | --- |
| Train | `81fa245ad394c01b38a475137b866e543e635dc52e0dc113260a2c2043f036f3` |
| Validation | `20004f65d76b984f9303c1d6c62768f9087d5bd6ab0d0f7547eeef39a06ca037` |
| Holdout | `f407d251346be4978070fcbc8b04f9cffd6719ab3507412be29da9ff4431b9ce` |
| Manifest | `5f7f7ea31645657fb64dd6c1741ab04a3d476f0bf1800f53366d4dfd3c28ec51` |

This review addresses the 60 new paths only, not a native-language review
of the entire previous 25,229-row corpus. The new evaluation references
have not been certified as gold, and independent fixed dialogue evaluations
remain the primary quality gate.

### Pilot sampler baseline

The revised sampler reserves all accepted curated dialogues, all represented
language labels and every eligible imported source. Actual turn structure
controls the multi-turn quota, not a category name. It refuses duplicate
groups and inconsistent source metadata. The manually reviewed OASST1 path
is handled only via its verified canonical row hash.

Real offline pinned-tokenizer preflight on the old expanded corpus at 1,024
tokens (seed 42, cap 2,048) passed: 25,002 of 25,216 train rows retained;
734 of 736 validation rows retained. The 2,048-row pilot covers all 71
labels and contains 287 real multi-turn records (14.0%); all available
eligible multi-turn paths are used, but supply is below the 50% target.
No duplicate replay or model training was used. Selected group digest:
`395a36597da24e6eb5667c8ee9866608158667bc06cd49983e0f94695f8a9f00`.
The reviewed version passed its own exact offline preflight using the same
pinned tokenizer, prompt, 1,024-token context, seed 42 and 2,048-row cap.

| Metric | Earlier expanded baseline | Reviewed candidate |
| --- | ---: | ---: |
| Train retained | 25,002 / 25,216 | 25,034 / 25,248 |
| Validation retained | 734 / 736 | 751 / 753 |
| Pilot records | 2,048 | 2,048 |
| Pilot multi-turn | 287 (14.01%) | 319 (15.58%) |
| Pilot languages | 71 | 71 |
| Pilot supervised tokens | 231,298 | 232,953 |

All 71 labels exceeded the 85% retention gate in training and validation;
all 319 available multi-turn paths were selected without repetition. The
50% target remains unmet (705 paths short), so the report makes clear the
supply limitation. Maximum pilot sequence length was 993. Exact mask
preflight ran for 109.068 seconds in an offline container without model
weights. Holdout integrity only, no tokenization of holdout. The selected
group digest is
`4372bca6dbdf94e9aaba5514cd25cba90762b38ff15ed3be407d6b824d478e21`.
The [full preflight JSON](../reports/qwen3-4b-reviewed-oasst2-pilot-preflight.json)
retains the split, manifest, tokenizer, system prompt and sampler hashes.
The isolated source sampler commit was cherry-picked; its exact code hash
matches the integrated runner. GPU memory fit and model behavior remain
unverified.

### Independent integration and comparison

All four reviewed output files (train, validation, holdout, manifest) were
rebuilt into a new directory and matched byte-for-byte. The read-only
[dataset comparison CLI and VS Code task](DATASET_COMPARISON.md) passed
against the actual baseline and final candidate: old 25,216 training rows,
736 validation and 737 holdout are exact prefixes. All 149 integrated
software tests passed. The updated minimal local GPU bundle contains only
reviewed/licensed data, the four required Python scripts, pinned direct
requirements, license and manifest instructions. Its 12 entries verified;
6,254,764 bytes, SHA-256
`a0724551a56ce402024fd601304e6f97f4383aac2f80045fd98c52fcd77bd0ac`.
It remains local; the old bundle is obsolete. No upload, GPU session,
optimization, model promotion or deployment occurred.

### Source selection

- Existing [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset)
  is the broad instruction source: the publisher describes human
  annotations and an Apache-2.0 license. It is not a multi-turn corpus.
- [OpenAssistant release 2](https://huggingface.co/datasets/OpenAssistant/oasst2)
  is an official Apache-2.0 human-contributed conversation-tree dataset.
  This is a promising extension for actual follow-up behavior, but release
  2 overlaps release 1 and its public quality labels are not gold truth.
  Use the pinned source train parquet, exclude old source trees and prior
  evaluation prompts, and apply conservative path-level filtering.
- [Updesh beta](https://huggingface.co/datasets/microsoft/Updesh_beta)
  offers substantial Indic data but is published under the Microsoft
  Research License, not a permissive production-training source for this
  project. Do not import it without separate rights review.
- [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
  is evidence of data-centric training for SmolLM2, but the mixture has
  multiple upstream licenses. Do not indiscriminately import the entire
  mixture. Its everyday conversation subset is primarily English and
  synthetic; prioritize verified multilingual human-reviewed data first.

## Residual risk and uncertainty

Exact hashes, syntactic checks and heuristic PII/quality filters cannot
establish factual correctness or complete privacy, safety or native-language
fluency. Exact prompt deduplication does not prove absence of paraphrases
or pretrained model contamination. Never treat a record count as a model
quality score. GPU memory fit, latency, held-out behavior and injection
robustness still require actual model evaluation. The local cache is
intentionally ignored by Git; reproducible source pins, builders and
reports are tracked instead of uploading data, private chats or weights.

## Rollback path

Keep the earlier dataset directories and runtime registry untouched.
Revert the audit/data PR independently or select the previous frozen
manifest, leaving the new output unused. No GPU resources, external
notebook upload or runtime default change is authorized by this audit.

## Decision and acceptance criteria

Accept code and dataset changes only after local and hosted checks, source
hashes, exact split/group isolation and real pinned-tokenizer preflight.
Do not start training until the user explicitly authorizes it. No model
promotion based on a successful preflight or a larger dataset.
