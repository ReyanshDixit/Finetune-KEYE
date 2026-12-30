# Coding correctness candidates

## Change and motivation

I prepared six original synthetic candidate pairs to target three observed error families: unintended mutation, confusion between Unicode code points and byte offsets, and incomplete transport/error handling. These are different tasks, not copies of previous diagnostic questions. Every row is `split: quarantine`, `training_eligible: false`, and CC0-1.0. There are five English and one Roman Hinglish pairs, two per error family. The six reference functions are local, deterministic and contain no credentials or actual network calls. This is a small quality-first slice, not a language/functionality coverage claim.

I tied each candidate's single Python code fence to the exact corresponding reference function. The public validator parses the authored reference source but never imports or executes dataset content. Separate unit tests run the reviewed repository reference functions with synthetic inputs and injected fake clients, covering sort stability and copy independence, non-ASCII/supplementary/combining code points, UTF-8 prefix boundaries, fixed per-attempt timeouts, HTTP and JSON errors, retry limits and unrelated exceptions.

## Metrics and verification

Starting SHA: `45513d3abe3d117316d4e6557d59eaceee990258`.

```sh
python3 -B datasets/keye-coding-correctness-quarantine-v1/validate.py --output /tmp/keye-coding-candidate-public-screen.json
python3 -B -m unittest discover -s tests -p test_coding_correctness_quarantine.py -v
```

| Check | Result |
| --- | --- |
| Candidate pairs | 6 |
| Tracked public corpus sources screened | 161 |
| Normalized public prompts / answers | 7,821 / 3,710 |
| Protected prompt hashes | 326 |
| Candidate overlap/privacy flags | 0 |
| Synthetic reference and negative-boundary tests | 10/10 passed, exit 0 |
| Full unit discovery | 840 tests, 837 passed, 3 skipped, exit 0 |
| Full offline eval discovery | 124/124 passed, exit 0 |
| Admitted records | 0 |

The lexical screen reuses the existing normalized exact cross-role comparison, digit-normalized prompt signature and token-bigram Jaccard >=0.8, known protected prompt hash checks, within-candidate duplicates and privacy heuristics. It includes both prior truthfulness and natural-conversation quarantines, the concept corrections, and tracked diagnostic/held-out corpora. Negative controls regenerate the row/file hashes after altering candidate code, admission metadata or adding a public held-out prompt; each is rejected. The first combined discovery exposed import-path pollution from loading the validator. The corrected validator restores the original path after loading dependencies and helpers. Import-path preservation is checked after loading and screening so test discovery cannot resolve a same-named test from the training directory. Reference tests are not model execution or human ratings.

## Residual risk and uncertainty

The lexical screen does not establish semantic or private independence; prior live captures outside tracked artifacts are not screened. No private corpus was opened. The six reserved scenario families in `holdout-plan.json` preceded candidate authoring and include zero authored holdout cases. An independent author must prepare and freeze the actual holdout, screen semantic/template overlap, owner-local private splits and all prior diagnostic prompts, then obtain human review before any admission. This does not address Java correctness or establish network integration with live services. No training, adapter, runtime default, release gate or threshold changes occurred, and no improvement to model answers is claimed.

## Rollback path

Revert the candidate files and their reference tests. No active training/eval input or runtime configuration changes to roll back.

## Decision and acceptance criteria

All six rows remain quarantined. Accept only exact reference-linked candidates with a clean public screen and passing synthetic reference tests. The existing release gate and independent review requirement remain unchanged.
