# Optional OpenAssistant multi-turn extension

## Change and motivation

The production dataset has broad multilingual single-turn coverage and a
small curated multi-turn component. To improve the *data coverage* of actual
conversation structure without fabricating chat logs or weakening the base
dataset, this independent adapter reconstructs real reviewed alternating
message paths from a second licensed corpus. No model was trained or promoted.

Source: [OpenAssistant/oasst1 dataset card](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b),
[Apache-2.0 license](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/fdf72ae0827c1cda404aff25b6603abec9e3399b/LICENSE),
immutable revision `fdf72ae0827c1cda404aff25b6603abec9e3399b`.
Only its official train parquet is read (39,516,251 bytes, SHA-256
`bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e`).
No official validation file is downloaded. The card describes 35 languages
in the complete corpus; the actual train file contains 24 source language
tags, 84,437 messages, and 9,846 message trees. The implementation reads no
contributor user IDs and exports only hashed tree/path identifiers needed
for provenance and deduplication.

One intact root-to-assistant conversation path per tree, at least two and
at most four complete turns. All nodes must belong to one language and one
tree, be reviewed and export-ready, not deleted or synthetic. Assistant
rank must be 0–2, and quality/helpfulness at least 0.5. Spam, language
mismatch, PII, inappropriate content, hate, sexual content, violence and
assistant task-failure labels must be zero; human toxicity may be at most
0.25. Available Detoxify scores must be at most 0.3. The implementation
rejects known contact/secret/harm patterns, reserved markers, injection
patterns, emoji and overly long responses. Bounds: 480 user characters,
800 assistant characters, 1,800 total. It neither slices messages nor
stitches across broken ancestors. These are conservative heuristic filters
not semantic safety guarantees.

Known benchmark and all parent-split prompt keys are blocked.
The cap is 250 trees per language, with language eligibility restricted to
the intersection of the parent train/validation/holdout labels. Paths are
selected deterministically; source language variants pt-BR and uk-UA are
mapped to pt and uk. A hash-based tree partition reserves up to ten
independent validation and ten holdout paths per language if possible.
The original three split files remain exact prefixes in the new dataset;
this does not overwrite the baseline.

## Metrics and verification

At the exact pinned source and finalized parent corpus, 307 independent
trees passed filtering. Their partition is:

| Split | Added real multi-turn paths | Assistant turns | Represented language labels |
|---|---:|---:|---:|
| Train | 220 | 442 | 13 |
| Validation | 43 | 87 | 8 |
| Holdout | 44 | 89 | 9 |

The training additions cover German (15), English (97), Spanish (40),
Finnish (1), French (13), Italian (1), Japanese (1), Polish (1),
Portuguese (4), Russian (26), Thai (7), Ukrainian (13), Chinese (1).
This is not representative of every language. The 220 new training
paths increase the 67 original authored training dialogues to **287**
real/authored multi-turn training records. 9,305 trees had no eligible
path; 234 had an unrepresented language. Earlier stricter rank-0 pilot
accepted 76 paths; the final design allows top-three candidates with the
same mandatory label checks and bounded character lengths. No model
quality was measured in this extraction iteration.

Reproduction commands (run in the existing isolated local environment
with DuckDB installed according to the Aya builder's requirements):

```bash
curl --fail --location \
  'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/train-00000-of-00001-b42a775f407cee45.parquet' \
  -o .cache/datasets/oasst1-train.parquet
python src/oasst_multiturn.py \
  --base .cache/datasets/production-multilingual \
  --oasst-train .cache/datasets/oasst1-train.parquet \
  --output .cache/datasets/production-multilingual-oasst1
python -m unittest discover -s tests -p test_oasst_multiturn.py -v
```

The builder rejects changed source bytes, an existing output path, duplicate
source message IDs, invalid base checksums and a missing usable train
extension. 8 focused tests passed, including incomplete ancestry, wrong
roles/language, exact dedup, review/PII/Detoxify/rank filtering, tree
partitioning, one path per tree and parent integrity. Independent measured
checks confirmed all three output checksums, byte-identical parent prefixes,
and zero exact normalized prompt collisions against the base or across
added paths. Output data and raw parquet remain ignored local artifacts; the
committed manifest records counts and checksums only.

## Residual risk and uncertainty

OASST1 is human-contributed open data, not a gold correctness benchmark.
Human labels are noisy, sometimes incomplete, and not all languages have
Detoxify scores. Pattern filters can miss names, multilingual threats,
misinformation, harmful instructions, or subtle PII. Reviewed answers
can still be wrong, biased or inappropriately verbose. Exact normalized
dedup is not semantic contamination detection. Sparse language coverage
and message-tree selection bias remain. Native-language review, tokenizer
preflight with the exact model, independent held-out evaluation and
operational/security gates are still required. Single-turn factual
capability and universal language fluency are not established by this data.

## Rollback path

The extension is opt-in. Reuse the unchanged parent data directory and
manifest, leave the new output directory unused, and re-run the original
training selection only if separately authorized. No model file, checkpoint,
registry, or runtime changes are made. Revert this code PR if required.

## Decision and acceptance criteria

The corpus expansion is a reproducible data-preparation result only.
Require a verified source hash, zero exact prompt overlap and disjoint
tree groups, unchanged original prefixes, separate new dataset digest,
and tests passing before code merge. Training requires a separate
tokenizer/retention preflight and explicit evidence-based GPU selection.
Do not claim a quality improvement or promote a checkpoint based on
corpus count.
