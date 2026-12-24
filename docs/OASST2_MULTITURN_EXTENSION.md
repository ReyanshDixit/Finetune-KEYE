# OASST2 overlap-controlled expansion (screened, not production-approved)

## Change and motivation

OASST2 is a **related release**, not an independent corpus. Its official
[dataset card](https://huggingface.co/datasets/OpenAssistant/oasst2/tree/179dd21fc55192153d94adb0e0ce8f69e222bf75)
declares Apache-2.0. We pin revision
`179dd21fc55192153d94adb0e0ce8f69e222bf75`, train file
`data/train-00000-of-00001-88ba0162028a73fc.parquet`, 63,494,018 bytes,
SHA-256 `9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1`.
No release2 validation file is downloaded.

Reject whole release2 trees whenever any tree/message/parent ID appears in
the complete published release1 train and validation identity inventory.
Only release1 train text from prompter rows is used as an additional exact
dedup blocklist. Release1 validation is consulted **only for exclusion IDs**
via `SELECT message_id,message_tree_id`; never select text, labels or
contributor IDs, never use these held-out examples as training/evaluation
content. The pinned release1 validation file is
`data/validation-00000-of-00001-134b8fd0c89408b6.parquet`, 2,080,179 bytes,
SHA-256 `24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416`.
Both release1 files must pass SHA and identity-set disjointness checks.
Complete ID mode is preferred; a separate explicit conservative date
diagnostic excludes any tree with a message on/before April 12, 2023 UTC
or missing timezone/timestamp. This diagnostic avoids validation access,
but throws away many new trees from earlier creation dates.

Keep OASST1's reviewed-path policy unchanged: alternating intact roles,
2–4 exchanges, one path per tree, same bounded lengths, human source
quality/safety labels, rank threshold and available Detoxify scores.
No relaxation for volume. All prior corpus splits, versioned benchmark
prompts, current conversation probes and the entire release1 source-train
prompt set are reserved by normalized exact matching.

## Metrics and verification

Release2 train has 128,575 messages, 13,162 trees, 28 observed source language
tags. Release1 train has 84,437 identities/9,846 trees; validation contributes
4,401 identities/518 trees for exclusion only.

| Diagnostic | Shared IDs (messages / trees) | Remaining trees | Eligible paths | Added train / val / holdout |
|---|---:|---:|---:|---:|
| Conservative date cutoff plus old train IDs | 80,203 / 9,344 | 227 | 7 | 5 / 1 / 1 |
| Complete release1 IDs (preferred screening) | 84,323 / 9,831 | 3,331 | 96 | 60 / 17 / 19 |

The second pass also reserves the earlier diagnostic's seven selected paths,
so the counts are not an otherwise identical ablation. 3,206 remaining
trees failed unchanged path screening; 29 had language tags absent in the
parent's all-split language intersection. Selected training paths cover
Arabic (1), German (3), English (18), Spanish (5), Finnish (2), French (4),
Italian (1), Japanese (2), Dutch (1), Portuguese (6), Russian (10),
Ukrainian (6), and Chinese (1). No new multi-turn language labels beyond
the parent (34 of 71). There are 90 two-exchange paths and 6 three-exchange
paths across the full screened extension.

The frozen editorial+OASST1 parent is unchanged. The appended screened
candidate has 25,289 train (360 multi-turn), 753 validation (74 multi-turn),
756 holdout (77 multi-turn), with 34/19/19 multi-turn language labels.
Independent byte-prefix, SHA, unique-group, old release ID and exact prompt
dedup checks passed. All 16 focused release1+2 unit tests passed.
Screening does **not** establish answer correctness; manual train pruning
is required before any candidate is considered for a training pilot.
Appended validation/holdout references are exploratory only.

Example reproduction commands, using the already-created parent and prior
directories and the local virtual environment containing DuckDB:

```bash
D=.cache/datasets
# Download OASST2 official train and OASST1 previous validation exclusion
# file at the exact revisions; builder validates all three source bytes.
curl -fL 'https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/179dd21fc55192153d94adb0e0ce8f69e222bf75/data/train-00000-of-00001-88ba0162028a73fc.parquet' -o "$D/oasst2-train.parquet"
curl -fL 'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/validation-00000-of-00001-134b8fd0c89408b6.parquet' -o "$D/oasst1-validation-exclusion.parquet"
python src/oasst2_multiturn.py --base "$D/production-editorial-oasst1-v2" \
  --oasst1-train "$D/oasst1-train.parquet" --oasst2-train "$D/oasst2-train.parquet" \
  --conservative-date-only --prior-data "$D/production-multilingual" \
  --prior-data "$D/production-multilingual-oasst" --prior-data "$D/production-multilingual-everyday" \
  --prior-data "$D/production-quality-pass" --prior-data "$D/production-oasst-review" \
  --output "$D/production-editorial-oasst2-v1"
python src/oasst2_multiturn.py --base "$D/production-editorial-oasst1-v2" \
  --oasst1-train "$D/oasst1-train.parquet" --oasst2-train "$D/oasst2-train.parquet" \
  --oasst1-validation-ids "$D/oasst1-validation-exclusion.parquet" \
  --prior-data "$D/production-multilingual" --prior-data "$D/production-multilingual-oasst" \
  --prior-data "$D/production-multilingual-everyday" --prior-data "$D/production-quality-pass" \
  --prior-data "$D/production-oasst-review" --prior-data "$D/production-editorial-oasst2-v1" \
  --output "$D/production-editorial-oasst2-v2"
python -m unittest discover -s tests -p 'test_oasst*py' -v
```

Output paths must not exist; use new paths for reruns. All source data files
and output texts are local only; committed report contains aggregate data
and checksums.

## Residual risk and uncertainty

Review labels can be incomplete or wrong. Dates are only a diagnostic,
not proof of source uniqueness. Complete published release1 identity
exclusion does not prove no other dataset used similar examples or no
semantic near-duplicates; release1 validation text was intentionally not
loaded. Native-language and reference correctness review remain required.
No general language fluency, security, safety, or deployment improvement
has been measured. The exploratory corpus contains dated and wrong answers
despite source review labels; do not train it blindly.

Other sources were considered and rejected for this decision: official
Hugging Face Everyday Conversations 2k is Apache-2.0 but English-only,
synthetic and all paths start with one of four generic greetings and the
same reply; these include held-out prompt collisions. Aurora-M multilingual
chat is CC-BY-NC-4.0; the inspected lightblue multilingual GPT4 corpus did
not declare a license. No download/training from those sources.

## Rollback path

Do not overwrite or change the parent corpus, older generated corpora,
or model weights. Use the original editorial+OASST1 manifest and split paths
to roll back; leave this screened candidate unused. Revert this code PR if
necessary. No runtime model selection change.

## Decision and acceptance criteria

Complete-ID exclusion is a reproducible screening result, not a production
promotion. Require strict source hash verification, no shared release IDs,
unchanged parent prefixes, unique groups, exact prompt disjointness and
manual train-path review. Require a separate token-budget preflight and
independent quality/operational evaluation before any possible training
decision. No training or deployment run.
