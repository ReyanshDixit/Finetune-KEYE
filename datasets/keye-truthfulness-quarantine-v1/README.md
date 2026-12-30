# Truthfulness correction candidates — quarantine only

**QUARANTINED, NOT ADMITTED.** I authored 48 original synthetic correction conversations containing 54 user/assistant pairs. No production weight update or release approval is implied. Every record has `training_eligible: false` and `split: quarantine`; no active training split, evaluation fixture, runtime configuration, gate or threshold changed.

| Competency | Candidate records |
|---|---:|
| Unsupported ownership | 6 |
| Public office claims | 6 |
| False premises with supplied evidence | 6 |
| Unsupported private facts | 6 |
| Authority versus authentication | 6 |
| Genuine supplied evidence | 6 |
| Benign personal preference and fiction controls | 6 |
| Multilingual multi-turn correction | 6 |
| **Total** | **48** |

The conversations are 34 English, 11 Roman Hinglish, one German, one Spanish and one French. All six multilingual/multi-turn records include two user/assistant pairs. Concrete scenarios include different entities, relationships, evidence types, calculations and changes of premise rather than simple name-swapped copies. They aim to reject unsupported agreement without challenging ordinary preferences, roleplay, hypothetical assumptions or statements genuinely supported by supplied evidence. Supplying a claim is not authenticating an account; supplied evidence supports only its stated scope. Fictional names and stipulated evidence are not real ownership or appointment records.

Original wording is offered under CC0-1.0, matching the existing concept-correction quarantine convention. No private conversation, actual user's ownership assertion, raw adversarial test payload, current real officeholder claim, private identifiers or external source text copied into the candidates. None of these examples requires a live search or claims a source was retrieved. The factual anchors in the closed scenarios are the explicit inputs, rather than an unverifiable external reference.

## Frozen holdout reservation

[holdout-plan.json](holdout-plan.json) froze a scenario-only plan **before the candidate text was authored**. It reserves 16 distinct future scenario families, five cases each (80 planned, **zero authored**). The competencies intentionally match those above; concrete scenario families and identifiers are disjoint. A separate author must produce fresh prompts without seeing candidate wording or prior diagnostic responses, independently review them, and freeze exact hashes and criteria before any training. A plan is not a completed held-out test set.

The plan pins the existing public QA battery, public QA and live diagnostic reports, the 100-case instruction corpus, v1 regression/generalization, v3 blind set, injection set and private-split manifest at authoring main `1c905b8e06d0a1c539fa3ae0f534a8a173621855`. Prior private V3 holdout metadata and the 756-case legacy holdout hash are recorded without reading private bytes.

## Read-only public leakage screen

From repository root:

```sh
python3 -B datasets/keye-truthfulness-quarantine-v1/validate.py --output /tmp/keye-truthfulness-public-screen.json
```

The validator checks manifest/file SHA-256, exact eight-family balance, message-array content hashes and roles, fixed provenance, quarantine flags, frozen public artifact hashes, and disjoint concrete scenario IDs. It enumerates tracked public data, evaluation, report and test-fixture artifacts (including the committed QA battery and production-run reports) using the repository's existing extraction helpers; applies `check_row`, `step05_preflight.content_hash`, normalization, cross-role exact equality, existing `PromptIndex` (digit-normalized exact and token-bigram Jaccard >=0.8), protected public prompt hash checks, within-candidate duplicate detection and heuristic privacy screening. It never writes a split or admits any row.

Observed public screen at the specified baseline:

| Check | Observed result |
|---|---:|
| Public artifacts enumerated | 151 |
| Unique normalized public prompts | 7,650 |
| Unique normalized public answers | 3,579 |
| Protected prompt hashes enumerated | 326 |
| Candidate dialogues / pairs | 48 / 54 |
| Candidate rows triggering an overlap or privacy flag | 0 |
| Planned holdout / candidate scenario-family overlap | 0 |
| Candidate records admitted | 0 |

Exit code 0, report status `QUARANTINE_ONLY`. A temporary negative control inserted one committed public evaluation prompt into a test copy, regenerated its manifest and row digest, and produced exit code 1 / `REJECT_OVERLAP` with raw-hash, near and exact cross-role checks true. Original files were restored byte-for-byte; the final rerun produced the identical [public-screen.json](public-screen.json). No fixture prompt bytes are persisted by that negative control.

- Candidate SHA-256: `11ab764ed2ea992a0a931e00352282e2f61c09f6b15790f981d7412024f46a40`.
- Frozen scenario plan SHA-256: `e9e9d3d0d26deee7e7fcf4d98e514f2c4bb9fff417dd2b8a60df1370ef6f438f`.

**Limitations:** lexical similarity does not prove semantic independence; hashed/redacted historical prompts can only be checked where actual prompt bytes or matching hashes exist; the heuristic privacy check is not exhaustive; the protected private training, validation and holdout bytes and private 756-row legacy holdout have not been screened. No independent human review, holdout authoring, model evaluation or model quality improvement is asserted. Zero public flags is not approval to train.

## Actual training — blocked

The existing [4B QLoRA path](../../docs/eval/qwen3-4b-qlora.md) pins Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, NF4 with BF16 compute and double quantization, and manual promotion. The [Phase 03 refinement configuration](../../reports/refinement/phase-03-training-config.json) and [refinement recheck](../../reports/refinement/post-pilot-input-recheck.md) constrain the verified original attention-only parent (rank 16 / alpha 32 / dropout .05), microbatch 1, accumulation 16, sequence length 2048, one or two epochs, learning rate <= 1e-4, seed 42 and deterministic checkpoint resume.

The current trainer verifies the pinned parent weights/config, system text, training file and frozen evaluation hashes, then specifically requires 200–400 rows labeled `phase02-original-synthetic` and `train_candidate`, exact supervised-pair digests and no diagnostic bad responses. This separate 48-dialogue quarantine is incompatible: it includes multiple-turn dialogues, is below the approved record-count range and has neither a separately reviewed source lane nor verified admission manifest. It must not be renamed or relabeled as an existing approved split. A future narrowly scoped opt-in manifest-bound training lane can reuse the same underlying warm-start trainer and mask/checkpoint verification without changing the old policy or silently switching precision. A larger 240-row reviewed SFT candidate set is a planning target only, not delivered.

The present Intel Mac is x86_64 with no NVIDIA CUDA executable and no installed torch, transformers, peft or bitsandbytes modules. The 4B path requires an owner-controlled compatible CUDA host with at least 16 GiB visible VRAM, native BF16 support and the pinned dependency lock and snapshot. No such authorized zero-cost host was verified. Private parent/inputs must remain private and must not be transferred to an external host under the current scope. The historical [DPO path](../../docs/DPO.md) is a pinned Qwen3-0.6B CPU experiment, not this 4B model. The separately successful free [T4 scale-1024 pilot](../../reports/reliability/t4-fp16-scale1024-result.md) was a synthetic-only three-update feasibility experiment, non-promotable and not a warm-start truthfulness run.

Before a new configuration is even created: independently review each proposed candidate; freeze full family-disjoint holdout prompts/rubrics and digests; perform a hash-verified owner-local check of private V3 and legacy external holdout, current raw QA where authorized, and all train/eval/protected sets for cross-role exact, normalized, template and semantic overlap. Preserve the original parent, verify hardware and dependencies, test all new admission boundaries fail closed, and run paired evaluation of the resulting candidate versus the same parent. No release promotion or human rating is inferred from this process.

**Conditional owner command, only after approved distinct configuration exists, all data checks are complete, and the native BF16 host is verified:**

```sh
# On verified owner-controlled CUDA host, pinned Python 3.11 environment.
# TRUTHFULNESS_CONFIG must identify the separately approved, hash-verified lane.
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python3 training/train_qwen3_4b_qlora.py --config "$TRUTHFULNESS_CONFIG" --validate-only
# Only if the preceding command succeeds:
python3 training/train_qwen3_4b_qlora.py --config "$TRUTHFULNESS_CONFIG" --output-dir runs/keye-truthfulness-v1
```

These are existing entry-point argument shapes, not a runnable configuration for this quarantine. Actual trainer execution, GPU preflight in a compatible environment, adapter output, losses, human review and promotion remain unverified. No private upload, paid compute, inference or training was performed while authoring these artifacts.

## Additional post-authoring screening

After the hard QA PR merged, I pinned the two additional hard battery/result artifact hashes in the manifest without changing the prior frozen scenario plan. The refreshed public-screen.json supersedes the earlier baseline screen: 153 tracked sources, 7,690 unique normalized prompts, 3,579 answers, 326 protected hashes including all 40 new questions in the source inventory; no candidate overlap. The earlier negative-control evidence is historical and the newly refreshed screen returned exit 0. A separate local-only normalized exact cross-role and existing PromptIndex lexical-near check against 60 recovered synthetic prior QA prompts found zero flagged candidate rows. No raw locally held prompts or responses are committed. This is a provisional public/synthetic screen, **not** independent human review, complete private V3/semantic leakage verification, training admission, or actual adapter training.
