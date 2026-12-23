# Measured first coding-specialist experiment

Qwen2.5-Coder-0.5B-Instruct was trained locally with LoRA on the Intel Mac in a four-thread CPU Docker container, using a pinned, verified safetensors checkpoint. No GPU or paid API was used.

| Training measurement | Value |
|---|---:|
| Training records / validation records | 74 / 15 |
| Optimizer steps | 74 |
| Trainable parameters | 884,736 |
| Validation cross-entropy before / after | 1.68288 / 1.06912 |
| Training interval (including post-training validation) | 273.11 s |
| Adapter bytes | 3,557,696 |

Eight held-out groups were evaluated with the same prompts and greedy decoding, not added to training. Three Python groups also underwent draft, critique, revision and execution; the other five groups have only generated output and formatting evidence.

| Measurement | Base | Tuned |
|---|---:|---:|
| Strict code-block draft format | 3/8 | 8/8 |
| Strict revised code-block format (Python) | 1/3 | 3/3 |
| Python draft functional passes | 0/3 | 1/3 |
| Python revised functional passes | 0/3 | 2/3 |
| Draft generation p50 | 29.69 s | 7.80 s |
| Draft generation p95 | 36.43 s | 11.29 s |
| Draft mean generated tokens | 117.63 | 37.63 |
| Draft generation tokens/s (aggregate) | 4.96 | 4.77 |

The additional test-verdict-guided repair for TP3 failed. The improvement in latency reflects shorter output, not improved token throughput. The tiny sample and unverified non-Python outputs rule out general claims of accuracy or production readiness. For instance, one tuned JSON parsing answer failed to enforce object-only output, and the dictionary merge answer could not be repaired. A self-review can misdiagnose a defect; independently evaluated behavior must take precedence. The 20 general golden responses each passed the coarse formatting checks in both variants, but this does not establish semantic correctness.

Evidence: [training](../reports/coder-training.json), [generations](../reports/coder-generations.json), [functional checks](../reports/coder-functional.json), [repair](../reports/coder-test-guided-repair.json), [repair verification](../reports/coder-repair-verification.json), [format and latency](../reports/output-quality.json). See [production gates](PRODUCTION_READINESS.md) and the [verified independent review](CODING_REVIEW.md).

The adapter is versioned in artifacts/coder-adapter. Its base is not committed. Keep it as a supervised learning experiment; no automated production code changes.
