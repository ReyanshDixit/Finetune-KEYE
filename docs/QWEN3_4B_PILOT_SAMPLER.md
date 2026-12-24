# Source-balanced multi-turn pilot audit

## Change and motivation

The previous bounded Qwen3-4B sampler recognized Aya and OASST1 but not OASST2.
It treated every non-listed category as authored and counted the OASST1 label
rather than actual complete multi-turn conversations. A large OASST2 import
could therefore be incorrectly made mandatory, exceed the pilot cap, or dilute
the intended conversation mix.

Policy `authored-language-source-balanced-multi-turn-v2` recognizes the exact
source/category pairs for Aya (`CohereLabs/aya_dataset train`,
`aya_instruction`), OASST1 (`OpenAssistant/oasst1 train`, `oasst1_dialogue`),
and OASST2 (`OpenAssistant/oasst2 train`, `oasst2_dialogue`). A known imported
source/category mismatch fails closed at data intake, except the independently
source-verified manual OASST1 path `oasst1-tasklist-en-01` from the tracked
corpus. This is classified as curated only on exact canonical generated-row
SHA-256 `18e1c07c908b958bff6588dc65d70defb19eb34554dea953a31a45d941833266`
(includes all metadata and messages, excludes tracked split marker). Merely
claiming an OASST1 revision, license or plausible message UUIDs does not grant
the exception. Duplicate group IDs
within or across the three splits and duplicate normalized user histories fail
closed. Authored categories remain mandatory.

The default training cap stays 2,048. The selection keeps all retained authored
rows, every eligible language, and at least one row from every eligible import
family. A deterministic maximum matching between missing languages and import
families ensures the mandatory coverage does not unnecessarily consume slots.
Extra picks prefer the least represented eligible source and language, using
seed-shuffled per-family language queues without replacement. The intended
composition is at least half **actual multi-turn conversations**, defined by
more than one complete user/assistant pair, regardless of category. Scarce
dialogue supply or mandatory coverage may make that target infeasible. In that
case the sampler reports the achieved fraction and shortfall, rather than
repeating examples, inventing dialogues or dropping languages.

## Metrics and verification

Acceptance before optimization:

- With enough eligible rows, select exactly the requested cap.
- Retain every authored row, every eligible language and every eligible
  approved import family, or reject an infeasible cap.
- No duplicate selected groups or repeated normalized user histories; no
  mutation of the original list.
- Identical eligible input and seed produce identical ordered groups;
  changing the seed can alter the sampled nonmandatory rows.
- The multi-turn target counts actual messages rather than source names,
  includes authored multi-turn examples, and preserves available real dialogue
  paths when supply is too small.
- Data intake rejects inconsistent known source/category pairs, duplicate
  groups and cross-split leakage before any optimization. Holdout is never
  tokenized for training.

Unit tests cover Aya, OASST1, OASST2, authored paths, multi-turn instruction
rows, single-turn dialogue-labelled rows, source imbalance, scarce dialogue
supply, duplicate groups, source/category mismatch, negative and unbounded
limits, feasible tight-cap matching, deterministic sampling and preflight
statistics. Preflight now reports available multi-turn counts by source,
selected categories/sources/languages, actual multi-turn fraction and target
shortfall, and the ordered group SHA-256 necessary to identify the exact
sample. The prior OASST1-only corpus passed checksum and intake validation
(25,216 train / 736 validation / 737 holdout); the expanded OASST2 dataset
requires a separate exact tokenizer preflight.

## Residual risk and uncertainty

Source metadata consistency is a structural check, not a license or semantic
quality guarantee. The 50% conversational target describes composition only,
not fluency, safety, context retention or evaluation accuracy. Real dialogue
supply and the per-language context-budget retention gate determine the
eligible rows. If the selected data or policy changes, old selection digests
and historical results no longer identify this run. Source groups with multiple
rows are deliberately rejected rather than over-represented. No model weights
were loaded, no training or generation was run, and no data was uploaded.

## Rollback path

Revert this sampler-only change through a reviewed PR; the previous bounded
selector remains available at its original code revision. For any later
experiment preserve the exact training-data and selected-group hashes,
candidate adapter and prior selection policy, and rerun CPU preflight after
the revert. No runtime model or deployment changed, so operational rollback
is not needed.

## Decision and acceptance criteria

The change improves reproducible pilot composition and fail-closed integrity.
A passed software or tokenizer test does not establish a quality gain. No
optimization, upload, promotion or deployment is authorized by this audit.
The model remains **NOT PROMOTED** and its quality remains unverified until
a separately authorized training and held-out evaluation cycle.
