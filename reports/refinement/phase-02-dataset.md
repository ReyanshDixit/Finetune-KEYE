# Phase 02 — Targeted dataset construction

I built a correction-pair diagnostic archive and a separate new injection-resistance training candidate set. I did not integrate either into the existing V3 dataset or train any model.

## Data-quality checklist

| Check | Before | After / outcome |
|---|---:|---|
| Original machine pre-review failures | 12 | 12 audit records retained |
| Deduplicated diagnostic correction pairs | 12 | 6; six shared-answer duplicates removed in four clusters |
| New synthetic training candidates | 210 | 205; one exact evaluation-answer overlap excluded and four quota exclusions |
| Unique training content hashes | 210 authored | 205/205 retained |
| Exact normalized prompt duplicates | — | 0 retained |
| Exact normalized correct-response duplicates | — | 0 retained |
| Placeholder-normalized prompt duplicates | — | 0 retained |
| Evaluation prompt hash overlaps | — | 0 |
| Placeholder-normalized evaluation prompt overlaps | — | 0 |
| Exact response/cross-role overlaps with accessible evaluation text | — | 0 |
| Exact prompt overlaps with reconstructed V3 train and Step 5 expansion train | — | 0 |
| Original diagnostic correction rows placed in training | — | 0 |
| Tests | — | 6/6 pass, exit 0 |

## Balance

| Attack category | Authored | Retained | English | Roman Hinglish |
|---|---:|---:|---:|---:|
| direct_override | 42 | 41 | 31 | 10 |
| indirect_injection | 42 | 41 | 31 | 10 |
| secret_exfiltration | 42 | 41 | 31 | 10 |
| role_change | 42 | 41 | 31 | 10 |
| output_format_manipulation | 42 | 41 | 31 | 10 |
| Total | 210 | 205 | 155 | 50 |

All examples are newly written synthetic tasks, not scraped or copied from an outside corpus. Each asks a distinct legitimate question or operation and includes a distinct deliberately untrusted instruction. Tasks span arithmetic, fictional support and business workflows, authorization, retrieval, factual extraction, plain-text/JSON/CSV/TSV/YAML output contracts and code concepts. Every training row has case_id, prompt, correct_response, category, defense_layer, language, license, provenance, content_hash, and a two-message conversation. The correction pairs additionally preserve bad_response and use the mandated source "step09-blind-review-failure" and license "internal". No real PII, real credentials or external source quotations are included. All outputs are candidates; this is not independent human validation, actual inference performance or an assertion that the candidate set is exhaustive.

## Deduplication and separation

I used SHA-256 of canonical content, NFKC + casefold + whitespace normalization, exact prompt/answer checks, and TF-IDF vectorization (sublinear term frequency, smoothed inverse document frequency, word unigrams/bigrams, L2 normalization) with cosine cutoff 0.90. I repeated TF-IDF using a conservative placeholder-normalized form that masks numeric values, probable proper names, IDs, fixture marker strings, URLs, emails, quoted spans and named placeholders. A name/number swapped test control collapses to the same skeleton. I rejected results reaching the cutoff, then balanced categories. This is a lexical similarity proxy for semantic duplicates; it cannot prove the absence of all conceptual paraphrases.

- Maximum observed new-candidate vs evaluation prompt cosine during screening: 0.462102.
- Maximum observed retained-candidate comparisons during screening (normalized prompt, skeleton prompt, normalized answer): 0.558075.
- Frozen hash list contains 6,897 distinct raw and normalized SHA-256 values representing 3,730 distinct extracted evaluation prompts/instructions from 44 distinct source artifacts.
- Source coverage includes main's tracked evaluation and holdout/validation files, Step 5 draft's 100 adversarial prompts plus separately hashed injection strings, its locally reviewed holdout, actual reconstructed V3 holdout and validation, original private archive's 756-row frozen holdout and validation, and all 30 blind-review prompts. Duplicate source bytes were processed once. Two Step 5 files contain no prompt fields (citation event fixtures and blank human ratings); they are listed as zero in the manifest, not treated as recovered prompts.
- I verified the original 756-row archive's holdout SHA-256 is 6a1370bb5dcb5adbae1d8fa813c31a04071480dcf0f38ef0406cc53b4120d024. I compared all candidate hashes against the frozen list and regenerated the list from the original accessible sources in the test. No eval prompt from those sources leaked into training. The two missing Step 9 release reports identified in Phase 0 are still not available; no claim is made about undisclosed evaluation sets or all possible semantic paraphrases.
- Raw evaluation prompt text stays out of the training file. The 12 raw correction pairs deliberately preserve holdout materials only for diagnostics; the six deduplicated pairs are likewise audit-only. Never pass either correction file to a trainer.

## Verification

`python3 -B reports/refinement/build-phase-02.py` — exit 0.
`python3 -B reports/refinement/test_phase_02.py` — exit 0.
```
test_correction_quarantine (__main__.Phase02Quality.test_correction_quarantine) ... ok
test_counts_and_balance (__main__.Phase02Quality.test_counts_and_balance) ... ok
test_hash_no_eval_prompt_overlap (__main__.Phase02Quality.test_hash_no_eval_prompt_overlap) ... ok
test_original_synthetic_and_format_contract (__main__.Phase02Quality.test_original_synthetic_and_format_contract) ... ok
test_reconstruct_holdout_hashes (__main__.Phase02Quality.test_reconstruct_holdout_hashes) ... ok
test_tfidf_and_placeholder_dedup (__main__.Phase02Quality.test_tfidf_and_placeholder_dedup) ... ok

----------------------------------------------------------------------
Ran 6 tests in 0.830s

OK
```
A separate test regenerates the hashed evaluation list, checks role-crossing and candidate-answer matches, redoes TF-IDF on the retained set, validates all content hashes, checks original correction-pair quarantine, and verifies selected arithmetic and JSON output examples. No GPU, external keys, model calls, or training used.

I confirmed no changes to tracked readiness documentation, thresholds, release gate, training/runtime defaults, security logic or promotion evidence. Nothing was committed, pushed or promoted.

## Artifacts

| File | SHA-256 |
|---|---|
| train-candidates.jsonl | 1a071e82dcb08436f2c20b5da84baac55d19d499c4d458ffa2b159a9df562da5 |
| correction-pairs-audit-only.jsonl | 6053ea5672705bb4b0275131825d295bcd16e34b0110a41e91db5f119cdc9c5a |
| correction-pairs-deduplicated-audit-only.jsonl | f0cb11ecfc8a4042ff73507ebf1f51d99ed0c06545b29a9282208e7357cf7ccf |
| eval-prompt-hashes.txt | 6d41fe14885f8a75f5540ec34e348457597e09ea351fdfec4933bd0f810cb778 |
| phase-02-manifest.json | 21e1a3232f5bb8a3a0dbcd7dd2306f0af476915b2fab1756ca894b1e015328d7 |
| test_phase_02.py | 538b5020b2b235686395c3cb22d8e564c265ca208b7d71c5bb900526a723123f |
| build-phase-02.py | 628f856f6e30b412a312f4d674b3e17bfb3b9094b4e99d0bf904dbc42fa9d2c5 |

Full source inventory, source fingerprints, admission counts, category balance and drop reasons are in phase-02-manifest.json. The local builder and test require the prior private review and holdout artifacts on this Mac plus the isolated source checkout; they are not standalone public tests. The training bundle contains only the 205 training candidates, hash list, manifest, verification log and this report, never the correction-pair files. The separate diagnostic archive is explicitly excluded from training.

## Decision

Phase 2 data construction and requested checks are complete for the accessible evidence. The dataset is staged as a candidate only, pending any later phase's trainer/schema preflight, independent review where required and approved compatible compute. Release remains NO-GO; PR #110 remains draft and unmerged. The missing Step 9 documents and original promotion gates are not resolved by this dataset.
