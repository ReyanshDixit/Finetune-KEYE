# Follow-up verification

The manually dispatched [full evaluation workflow](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52494151486)
ran at `3b32f5ab9d6ce423640d1ad4265e9d595b6e9ad1`. Both frozen
holdout leakage checks passed. The live phase failed with exit 1:
no live judge credentials, no PyTorch, no multilingual base weights.
The subsequent full job steps were skipped by CI, not by a
manual override. I executed the remaining two commands locally:
Model One offline full fixture evaluation returned exit 0 (644 reference
rows); the release gate returned exit 1 (the live phase report is
missing). The existing release gate thresholds remain unchanged.
I also found and guarded against the legacy full mode incorrectly
marking gold reference answers as live generation results.

## Portfolio

I resolved the authenticated complete-tree dry run. The private
portfolio main commit `d9706319ad3173e54e4935066272f95b4ef66b09`
was downloaded through the signed-in repository UI; 310/310 blob
hashes matched and the reconstructed Git tree matched
`4312adf5511cff45ef6af528127b2160b2f180cf`. Full-tree dry-run exit
0: five edited paths, two asset moves, three redirect proposals.
No actual portfolio edits, remote push, or repository rename.

## Data

[Public pool report](../eval/step-05-public-pool.json) and
[candidate index](../../datasets/keye-step-05/dolly-candidate-index.jsonl)
record 2,500 screened human-authored candidates from a pinned
CC BY-SA 3.0 source, not 2,500 individually reviewed training additions.
Private V3 bytes remain unavailable: the original Mac was offline
when attachment was attempted; the known archive is documented as
`~/Downloads/KEYE-reviewed-technical-dataset-v1.zip`, and no matching
archive could be found in the cloud workspace. This pool is quarantined
and zero rows have been admitted. Repeat with the hash-verified
private V3 splits before materializing reviewed training data.

## Live judgment

[SmolLM2 live control results](../eval/step-05-live-judge-control.json)
record 60 local inference calls, 50% control agreement. Pinned
model and runtime artifact checksums verified. I reject this judge
for scoring release quality. No human ratings or KEYE adapter
generations were available; no live calibration claim is made.
