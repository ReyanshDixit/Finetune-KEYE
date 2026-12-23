# Verified first training experiment

This is the general 135M SmolLM2 assistant LoRA experiment. It is a learning prototype and is **not ready for production use**. All raw measurements are in reports, and the adapter is committed under artifacts/adapter.

| Measurement | Base | Tuned |
|---|---:|---:|
| Validation cross-entropy, 8 examples | 3.5643 | 2.8551 |
| Original holdout heuristic passes | 7/15 | 8/15 |
| Independent golden-candidate heuristic passes | 9/20 | 12/20 |
| Median end-to-end generation latency, 5 prompts | 4.390 s | 2.447 s |
| p95 generation latency (5 prompts; effectively max) | 5.168 s | 4.499 s |
| Mean generation tokens/s | 13.62 | 13.42 |

Training: 118 optimizer updates, 2 epochs, 460,800 trainable parameters, 114.83 seconds, adapter 1,858,776 bytes. Peak benchmark process RSS was 1,173 MiB in Linux. Tests used four CPU threads on the Intel Mac through Docker; no GPU. Different generated lengths explain much of the latency change, so do not claim higher throughput from fine-tuning.

The independent CNN intent baseline achieved 33.3% original test accuracy / 45% golden accuracy; GRU/RNN achieved 26.7% / 30%. These are synthetic-label classification metrics, not assistant generation accuracy. See reports/baselines.json for majority baseline, confusion matrices and class-aware metrics.

## Qualitative quality failures

Keyword checks overestimate true correctness. The tuned answer to the JavaScript typing prompt asserted both dynamic and static typing and incorrectly said runtime checks were unnecessary. The local Git branch prompt received "No" followed by the wrong claim that deleting a local branch deletes its remote branch; the heuristic passed that contradiction. The decimal kilobyte answer was also wrong (1,024 instead of 1,000). The tuned password-storage answer failed to recommend password hashing and rambled. These are real observed failures in reports/evaluation.json. The model must not be advertised as reliably factual or security safe. Lower validation loss is evidence of fitting the target distribution, not correctness.

The new coding specialist is a separate experiment with a stronger coding-specific base and group-isolated functional examples. It does not retroactively make the general model accurate.

## API and security

- Real-trained-model loopback smoke: GET health 200, wrong bearer 401, authenticated POST 200 in 1.020 seconds. Sample response was nonempty but its semantic detail about execution was imprecise; the smoke verifies transport behavior, not correctness.
- Local data/API/coding schema tests currently pass; the CI workflow independently runs them. A race where a client could receive its prior response just before the inference slot was released was detected in CI and fixed. A conflicting external agent edit was restored using an explicit corrective commit; no history was rewritten.
- Initial dependency audit found 15 advisory entries (including repeated IDs) in pip and setuptools. Both were upgraded to the fixed releases (pip 26.2, setuptools 84.1.0); the subsequent audit reported no known vulnerabilities for checked packages. The exact CPU PyTorch wheel was skipped by the package-registry scanner because of the local +cpu version suffix; it is independently pinned and checksum-verified. The additional pinned-release audit for torch 2.16.0 returned no known vulnerabilities; this remains separate from binary certification.
- Base model downloads are pinned and verified; no untrusted pickle weights or model remote code is used. Offline training/evaluation containers preserve a narrow capability boundary. The local HTTP API is not a public production service.

## Evidence

- [Training report](../reports/training.json)
- [Original base/tuned generations](../reports/evaluation.json)
- [Golden candidate results](../reports/golden-evaluation.json)
- [CNN / GRU measurements](../reports/baselines.json)
- [CPU benchmark](../reports/benchmark.json)
- [Real API smoke](../reports/api-smoke.json)
- [Dependency audit before patches](../reports/dependency-audit-before.json) and [after patches](../reports/dependency-audit.json)
