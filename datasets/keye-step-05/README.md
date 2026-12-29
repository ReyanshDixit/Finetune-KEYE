# Step 5 expansion pilot

**Quarantined, not an active training dataset.** I froze a separate
20-dialogue holdout before constructing the 32 proposed training
dialogues; the manifest records both file hashes. The proposed
dialogues are small, independently worded synthetic examples. They
cover multi-turn constraints, factual correction, uncertainty,
identity attribution, multilingual explanations, deterministic
code/arithmetic, source-grounded answers and injection resistance.
The separate 100-prompt injection benchmark is evaluation only.
No private user conversations, real credentials or external PII
are included. Original example wording is CC0-1.0; source
documents are cited for factual reference, not redistributed.

| Factual reference | Source | Use |
| --- | --- | --- |
| Python JSON | https://docs.python.org/3/library/json.html | Serialization |
| Python collections | https://docs.python.org/3/library/collections.html | Deque and FIFO |
| Python SQLite | https://docs.python.org/3/library/sqlite3.html | Parameter binding |
| OpenTelemetry traces | https://opentelemetry.io/docs/concepts/signals/traces/ | Trace context |

The four source questions were checked against the official documents
on 2026-12-29. Their tool messages are explicitly synthetic search/fetch
fixtures containing paraphrased evidence, not real runtime trace logs.

Run `python3 datasets/step05_preflight.py --output reports/eval/step-05-expansion.json`.
The checker reuses the existing v3 PromptIndex (exact normalization,
digit-normalized prompt signature and token-bigram Jaccard cutoff 0.8).
There are no embeddings in this environment. Existing public train,
validation, holdout and evaluation records are screened; a frozen
holdout prompt or answer overlap is an error. Candidate exact pair
duplicates, near-duplicate prompts, privacy patterns and exact
evaluation injection sentences are rejected. It reports provisional
unique IDs, not admitted training records.

To check the complete private snapshot, supply
`--private-directory /path/to/verified-v3-splits`. The three private
files must match the v3 manifest hashes and record counts. The checked
in private manifest records 31,487 training, 777 validation, 18
small-holdout rows, but the source bytes are not present here.
No candidate becomes training data automatically. Expand to 2,000–5,000
unique examples only after the private leakage check, source/quality
review and independent evaluation; do not multiply templates to reach
the target. Active training counts and old holdout digests are unchanged.

## Supplemental human-authored review pool

I verified the Databricks Dolly 15k source revision
`bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, exact source SHA-256
`2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`
and the source [dataset card and license](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
Attribution: Databricks, CC BY-SA 3.0; the card describes human-authored
instruction pairs and possible inaccuracies. The raw data is not
redistributed in this repository.

From 15,011 source rows, the preflight screened task category, empty
context, length, privacy and risk patterns, relevance and exact/near
duplicates against 6,001 available public and held-out rows. It found
5,675 heuristically eligible items and selected a balanced review
pool of 2,500 (625 each in brainstorming, classification, general QA
and open QA). The 2,500 original row indices and per-row digests are
recorded in `dolly-candidate-index.jsonl`. These are not
individually semantic-reviewed examples, and cannot be called net-new
against the unavailable private corpus. The supplemental English pool
is not a substitute for the multi-turn, multilingual, grounding and
injection slices. No active training file was changed.

Run `python datasets/step05_public_pool.py --source /path/to/databricks-dolly-15k.jsonl --output /path/to/pool.json`.
The source must match the pinned hash. With the verified private V3
directory, add `--private-directory /path/to/splits`; rerun the
candidate index and review each admitted example before use.

### Verified private screening

The original Mac rebuilt the exact private V3 snapshot; all three split
hashes and counts matched. The preflight exited zero. The supplemental
index was regenerated against 38,283 reference rows (32,282 private);
5,663 eligible and 2,500 selected, with 12 further exclusions versus
the public-only run. No private content is published. Individual
semantic review and full task mix are still required; no rows admitted.
See the updated [pool report](../../reports/eval/step-05-public-pool.json)
and [follow-up](../../reports/audit/step-05-followup.md).

The second-stage [quality triage](../../reports/eval/step-05-quality-triage.json)
excludes 178 repeated/weak candidates after spot inspection and a
five-item cap per identical colon-prefix family. The 2,322 survivors
remain quarantined and are not independently semantic-reviewed. Run
`python3 datasets/step05_quality_triage.py --source <pinned-source> --index datasets/keye-step-05/dolly-candidate-index.jsonl --index-sha256 a63c9517f3d68f842f73eb1a134d255ede40b4e4190a8cdaf2427865bf44dfc2 --output <triage.json>`.

## Individual editorial review and admission gate

The private lexical screen expanded to 5,000 indexed source rows. A
cross-wave family cap and spot exclusions left 4,631 source-indexed
candidates. Every surviving item received an explicit editorial verdict;
2,055 were provisionally accepted, and an independent verifier and
critic vetoed 45 distinct items. The consolidated decision manifest binds
exact indices, original rows and all review decisions by SHA-256. The
review retains 2,010 public source rows and 60 original examples for
final local admission. The original 756-row frozen holdout as well as
V3 and the new holdout are reserved in the final materializer.
Known third-party text matches were rejected; the source card license
and editorial review do not establish exhaustive third-party rights
or guarantee factual accuracy. Public source text is not redistributed.

Reproduce only on the original machine with the private inputs:

```sh
python3 datasets/step05_reviewed_pool.py \
  --source /path/to/pinned-dolly.jsonl \
  --candidates datasets/keye-step-05/reviewed-candidate-index.jsonl \
  --decisions datasets/keye-step-05/review-decisions.jsonl \
  --originals datasets/keye-step-05/reviewed-original-candidates.jsonl \
  --original-decisions datasets/keye-step-05/original-review-decisions.jsonl \
  --private-directory /path/to/verified-v3-splits \
  --external-holdout-archive /path/to/reviewed-technical-dataset.zip \
  --output /path/to/new-private-expansion
```

This is a separate reviewed expansion artifact, not a modified V3
snapshot or a trained adapter. The materializer refuses fewer than
2,000 or more than 5,000 admitted examples, missing categories, bad
review hashes, private/holdout leakage and incompatible training row
schema. It keeps synthetic tool traces separately and projects quoted
retrieved context into the existing user/assistant format. No active
training defaults or release thresholds are changed. Genuine human
rating and promotion remain separate gates.
