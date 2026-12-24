# Local candidate dataset comparison

## Change and motivation

Inspect the original multilingual OpenAssistant-expanded dataset and the
reviewed candidate directly from the Mac, without exporting dialogue text,
running a model, or starting another training job. In VS Code, open this
repository and choose **Terminal > Run Task > Local Assistant: Compare Reviewed
Datasets (Read-only)**. The dedicated terminal displays the comparison and
integrity verdict; rerun the task after preparing a new candidate. No task
runs automatically.

The equivalent command is:

```bash
python3 src/compare_datasets.py \
  --baseline .cache/datasets/production-multilingual-oasst \
  --candidate .cache/datasets/production-editorial-oasst2-reviewed-v1 \
  --baseline-reference reports/oasst1-extension-manifest.json
```

These are the defaults. Explicit paths allow comparing different candidates
and a deliberately chosen trusted baseline manifest. Do not replace the
reference merely to suppress a checksum failure.

## Metrics and verification

For each split the CLI recomputes records, multi-turn dialogues (strictly more
than two messages), assistant turns, distinct language labels, and language
labels represented by actual multi-turn dialogue. It displays per-split
source counts, manifest hashes, and full split SHA-256 hashes. These are
metadata counts, not tokenized training or accuracy results.

The baseline manifest must exactly match the pinned repository reference.
The existing training reader verifies both datasets' declared hashes/counts,
role boundaries, cross-split groups and duplicate normalized user-history
signatures. Existing baseline bytes must be exact candidate prefixes in
all three splits, and parsed rows must match in order. Hashes are rechecked
for concurrent changes before printing success. Any failure exits nonzero
without a success table.

```bash
python3 -m unittest discover -s tests -p test_compare_datasets.py -v
```

## Residual risk and uncertainty

Successful integrity and coverage counts do not establish factual accuracy,
language proficiency, data review quality, or absence of semantic
near-duplicates. A deliberate, coordinated attacker with access to the
trusted reference and local files is outside this tool's threat model.
Files are rehashed but not locked. Only old eval rows are identical;
appended validation and holdout examples are evaluation-only and must never
enter training. Keep the old evaluation subset for direct comparisons.

## Rollback path

Stop the manual task or run no comparison. No dataset writes or model changes
occur; reverting the comparison code removes only the inspection feature.

## Decision and acceptance criteria

All software checks must pass. The CLI fails closed if the known baseline,
current candidate checksums, split structure or old row prefixes differ.
A passing comparison authorizes no new training, promotion or deployment.
