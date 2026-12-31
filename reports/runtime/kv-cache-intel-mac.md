# Intel Mac KV cache comparison

Measured 2026-12-30 on the 16 GiB x86_64 Mac, Ollama 0.40.26, pinned Keye GGUF Q4_K_M and system prompt, 4K context, four CPU threads, one slot, no paid compute. The original diagnostic at `84f57da` failed before inference because the installed manifest uses `manifests-v2/ollama.com/library/keye-v1-tuned/latest`. The installed manifest SHA-256 equals the pinned digest. I added support for both verified layouts and reran with isolated local stores, no production settings changes. Both server trials terminated; swap remained 0 MiB. The logs independently verified actual K/V cache representations.

| Run | Pairs | f16 KV | q8_0 KV | Total f16 | Total q8_0 | Delta | Exact fixture checks |
|---|---:|---:|---:|---:|---:|---:|---|
| Original workload | 3 | 576 MiB | 306 MiB | 51.194 s | 46.949 s | 8.29% lower | 3/3 each |
| Expanded workload | 7 | 576 MiB | 306 MiB | 54.004 s | 53.468 s | 0.99% lower | 6/7 each |

Both runs measure a **46.875% reduction in KV allocation**, not total process memory. The first cold short request was 17.007 s vs 13.648 s (19.75% lower), but the second run was 13.921 s vs 13.582 s (2.44% lower). Inventory repeat was 1.608 s vs 1.409 s and then 1.471 s vs 1.415 s. All seven paired expanded answer hashes matched, including the failed arithmetic case. Two expanded cases were slower with q8_0. Sequential order, warmed filesystem cache, small sample and CPU contention limit inference about speed. The second run's median paired change is −55.4 ms. No p95 gate measurement, general accuracy claim, or independent human review is implied. The two runs are not independent representative samples; overlapping cases are repeated. Keep the production f16 cache unchanged until broader quality and latency validation and scoped deployment controls are available.

Raw reports: [3 pairs](kv-cache-intel-mac-3-pair.json), [7 pairs](kv-cache-intel-mac-7-pair.json). Machine diagnostic only.

The [31 December six-thread counterbalanced attempt](kv-cache-intel-mac-counterbalanced-6t.md) was blocked before inference by the existing host swap-growth safety limit; no new performance or quality result was measured.

## Reproduction

With normal daemon idle, from the checkout containing the verified layout fix:

```sh
python3 scripts/benchmark_keye_kv.py --execute --confirm-idle --budget-seconds 900 --output /tmp/keye-kv-diagnostic.json
```

The second run used the same harness, replacing only the synthetic workload with four appended cases before invoking the same CLI entry point:

```python
from scripts import benchmark_keye_kv as k
import sys
original = k.workload()
k.workload = lambda: [*original,
    ("arithmetic", "Synthetic exercise: calculate 37 * 48 - 319. Reply with the integer only.", "1457"),
    ("python_literal", "In Python, what is the exact printed output of print(sum([2, 3, 5]))? Reply with only the number.", "10"),
    ("hinglish_extract", "Kal ka fictional order reference K-892 hai. Sirf order reference likho, aur kuch nahi.", "K-892"),
    ("evidence_absence", "Synthetic record: account status not provided. Reply with exactly UNKNOWN if there is no evidence of account status.", "UNKNOWN")]
sys.argv = ["benchmark_keye_kv.py", "--execute", "--confirm-idle", "--budget-seconds", "900", "--output", "/tmp/keye-kv-expanded.json"]
sys.exit(k.main())
```

Both corrected live runs exited 0. The original unpatched preflight exited 1, `FileNotFoundError`; no inference completed. No release gate, pinned model, default, or security detector changed.
