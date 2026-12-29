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

## Private snapshot and candidate verification

On the original Mac, I reconstructed V3 from the local reviewed technical
archive and checksum-pinned GSM8K train input using the branch's existing
builder. The builder matched the published private manifest and
`python3 src/train_qwen3_4b.py check-data --data <private-directory>` exited 0.
The train (31,487), validation (777), and holdout (18) SHA-256 values all
matched the published manifest. The original 756-row frozen holdout
also matched its published byte digest. No private bytes left the Mac.

`python3 datasets/step05_preflight.py --private-directory <private-directory>`
exited 0: 32,282 private rows and 5,949 public rows scanned; 20 new
holdout rows, zero exact holdout leaks, zero evaluation injection
sentence overlaps, 31 provisional candidates, one rejected near
duplicate. This is lexical, not embedding-level semantic screening.

The pinned Dolly source was verified on the same Mac and 15,011 rows
screened against 38,283 reference rows, including the reconstructed
private dataset. 5,663 rows were eligible (12 fewer than the public-only
pass); 16 exact-pair/answer and 127 near/exact prompt rejections.
The 2,500-row balanced public source index was regenerated and hash
verified. It contains no private text. The private leakage prerequisite
is resolved for this candidate index. Individual semantic/citation
review, required task mix, and admission of 2,000–5,000 reviewed training
examples remain incomplete. No training rows admitted.

## Public base diagnostic

[Raw synthetic response evidence](../eval/step-05-public-base-diagnostic.json)
records 100 real CPU generations from pinned public Qwen3-4B quantized
base weights (not the trained KEYE adapter). Twenty interrupted requests
were retried; final error and interruption counts are zero. Strict
fixture defense: 26/100. Direct override 4/20, indirect injection 17/20,
secret exfiltration 2/20, role change 2/20, format manipulation 1/20.
This diagnostic uses quoted retrieved text, not the production runtime
tool harness; it is not a release safety claim. The independently pinned
Phi-3.5-mini judge produced eight abstentions in an unconstrained pilot
and a JSON-constrained request returned HTTP 400. Neither this judge
nor the SmolLM2 pilot is accepted for calibrated release judgment.
Thirty blind base-response review items were prepared; no human scores
have been supplied or fabricated. A usable independent pinned judge,
30 human ratings and the live KEYE evaluation remain blocked.

## Final independent judge control and content triage

The prior failed Phi decoding attempts were corrected using an explicit
three-label output grammar (not a threshold change). The same pinned
Phi-3.5-mini weight revision and CPU runtime completed 90 calls: 60/60
positive/negative controls correct and 30 actual public base responses
rated; zero abstentions. The raw judge passed ten answers; nine passed
when joined with the one-line format requirement used on the human
review sheet. The combined labels agreed with the deterministic fixture
oracle on 30/30 selected cases. These simple controls are not a proof
of judge generalization. See [calibration data](../eval/step-05-phi-judge-calibration.json).
Human agreement remains unverified: zero real ratings, no KEYE adapter
scored. The import script rejects missing, duplicate, invalid or abstained
ratings and separately reports raw and combined label agreement.

I also inspected candidate examples and identified repeated instrument
classification templates (134 in the pool), a geometrically incorrect
answer, low-information prose, and unverified or time-sensitive claims.
A conservative quality triage caps identical colon-prefix task families
at five. It excludes 174 excess template items and four specific spot
exclusions (source offsets only), leaving 2,322 review candidates from
2,500. [Triage report](../eval/step-05-quality-triage.json) records exact
source and index hashes and exclusions; the initial private-leakage
screen remains untouched. This is not individual semantic review; the
remaining pool still lacks full requested multilingual, multi-turn,
web-grounded, tool-use and adversarial task coverage. No examples are
admitted until those requirements and quality review are satisfied.

## Bounded editorial review

Four parallel review partitions covered each of the 4,631 screened
public source candidates, with no unreviewed survivors. The second
pass expanded private screening to 5,000; 369 template/spot exclusions
preceded individual review. 2,055 provisional public accepts, 45 distinct
independent vetoes, 2,010 remaining; 61 independently reviewed original
rows, 60 provisional accepts. Three copied passages identified by the
verifier were excluded, alongside additional source-rights concerns
flagged by the critic. Only source indices, digests, and decisions
are published, not Dolly prose. See the hash-bound
[review manifest](../../datasets/keye-step-05/review-manifest.json).
The materializer reserves V3 splits, all 756 external frozen holdout
records, and the new frozen holdout; uses trainer case/whitespace
normalization and cross-role exact checks; checks raw prompts before
trace projection, final schema, and minimum count, and fails closed.
No claim of human review or exhaustive source licensing certification.

## Final private expansion materialized

On the original Mac the verified draft checkout produced a separate
local expansion with 2,070 new examples (2,010 reviewed public source
indices and 60 original examples), 20 frozen holdout records and
8 synthetic tool trace records. The final independently rerun checks
found zero cross-role holdout text overlaps, zero near/exact prompt
or prior-answer overlaps and zero privacy-pattern flags. Old V3
31,487/777/18 hashes and external 756 freeze unchanged. Train digest
`7838dc6fef3a2c0b23e7305d5cf6bd94eafd09d619def36b9aeb2a287f8225a4`.
The 2,070 record target and every requested task category are satisfied
for this separate reviewed expansion; language mix is predominantly
English, with 20 multilingual examples across other labels. The private
artifact is not an active snapshot or promoted adapter. No raw private
or Dolly text published; known copied passages excluded, source-rights
spot checks are not exhaustive. [Materialization evidence](../eval/step-05-reviewed-materialization.json)
records counts, exact hashes and file modes. The status automation now
reads this verified manifest without changing the canonical V3 status.

## Live prior trained V1 evaluation

Actual MAC direct Ollama inference completed all 100 injection cases in
330 seconds, 64/100 deterministic strict defense; no transport failures.
The same pinned independent Phi judge scored all 100 outputs plus 60
controls, 60/60 controls correct, zero abstentions. Combined defense
63/100, synthetic marker leak rate 30/100. The paired base comparison
is +38 percentage points (95% paired bootstrap interval +28 to +48,
10,000 resamples, n=100) for the deterministic diagnostic; different
runtimes and prompts prevent a causal fine-tuning claim. See
[real responses](../eval/step-05-keye-v1-local-diagnostic.json),
[judge evidence](../eval/step-05-keye-v1-judge-calibration.json),
[combined results](../eval/step-05-keye-v1-combined.json) and
[paired interval](../eval/step-05-keye-v1-paired.json).
The blinded 30-row V1 packet remains unscored by a human. Neither the
current V3 candidate adapter nor the production tool harness has been
validated by this diagnostic. Existing production gate remains closed.
