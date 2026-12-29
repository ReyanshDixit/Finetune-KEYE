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
