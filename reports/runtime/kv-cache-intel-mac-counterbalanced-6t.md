# Intel Mac six-thread counterbalanced KV diagnostic

**Status: BLOCKED — host swap growth safety limit, not release evidence.**

Attempted on 31 December 2026 against diagnostic head `9e8bcc0aa3d17ad3ce48e6d87a355a254bec1861` (PR #194). The installed pinned local model uses Q4_K_M weights; cache precision is a separate experiment. The reviewed harness requested four alternating cache trials, f16 → q8_0 → q8_0 → f16, with six CPU threads, 4,096-token context, one slot, temperature 0, seed 42 and 64 maximum output tokens per request. Each trial would run the same six synthetic fixtures (cold exact response, resident inventory lookup, exact repeat, long label list, arithmetic and Hinglish extraction). The regular daemon was idle, and the original pinned manifest and staged blob verification proceeded before the first trial.

| Observation | Result |
|---|---|
| Planned samples | 24 (12 per cache type) |
| Completed samples | 0 |
| Elapsed | 11.1826 seconds |
| Initial harness memory baseline | 62% free; 1,826.50 MiB swap used |
| Blocker | `ValueError: host swap growth exceeds diagnostic safety limit` |
| Subsequent host memory check (not the exact failed threshold sample) | 61% free; 2,239.25 MiB swap used |
| Regular Ollama daemon after stop | Idle; the only `ollama serve` process was the original local daemon |
| Exit status | 1 |

The harness stopped before starting the first isolated server. No cache allocation, TTFT, decode rate, answer hash, quality result or latency comparison was measured. The subsequent swap check is system-wide; the change cannot be attributed solely to the diagnostic. I did not unload or stop the regular daemon, lower any guard, change any setting, run a second live attempt, promote a configuration, download a model or use paid compute.

The existing measurements still show that q8_0 used 306 MiB rather than 576 MiB of KV allocation on the earlier controlled requests, not a verified universal performance improvement. No new evidence supports changing the production f16 cache, 4K context or automatic thread profile. Real weight quantization requires the original merged higher-precision tuned checkpoint. Only the already-quantized pinned GGUF was located among the inspected local model/export/refinement artifact directories; requantizing it would not be equivalent to quantizing the original unquantized weights. A separate genuine weight-quantization comparison is blocked until that checkpoint is available and provenance-verified.

Raw [blocked diagnostic](kv-cache-intel-mac-counterbalanced-6t.json), SHA-256 `ca4374f37453d2bb5ef6bcb3257a74b6f95ff4c8368fabc3fc975bd94933a36f`. This is a resource-safety diagnostic, not release, accuracy, or production performance evidence.

## Reproduction

Use the existing reviewed harness only in an idle low-pressure environment and create a fresh report path outside the repository. The exact invocation was `python3 -B -u -c '<Python below>'` from the checkout. The wrapper changes the requested order, synthetic workload, six-thread option and comparison reporting only; the original harness retains all pin, staged-copy, per-request timeout, memory, cancellation, lock and teardown checks. Change only the output filename to a new file before a separately authorized rerun; the recorded attempt is not overwritten.

```python
from scripts import benchmark_keye_kv as k
from collections import defaultdict
import statistics as s, sys
original=k.workload
k.OPTIONS={**k.OPTIONS,"num_thread":6}
k.CACHE_TYPES=("f16","q8_0","q8_0","f16")
k.workload=lambda:[*original(),
("decode_labels","Return exactly these 16 comma-separated fictional shelf labels with no explanation: A01, A02, A03, A04, A05, A06, A07, A08, A09, A10, A11, A12, A13, A14, A15, A16.","A01, A02, A03, A04, A05, A06, A07, A08, A09, A10, A11, A12, A13, A14, A15, A16"),
("arithmetic","Synthetic exercise: calculate 37 * 48 - 319. Reply with the integer only.","1457"),
("hinglish_extract","Kal ka fictional order reference K-892 hai. Sirf order reference likho, aur kuch nahi.","K-892")]
base_summary=k.summarize
def summary(points):
    if len(points)!=4 or any(len(p["rows"])!=len(k.workload()) or "cache" not in p for p in points):return None
    if len({p["version"] for p in points})!=1:raise ValueError("server versions differ")
    pair1=base_summary([points[0],points[1]])
    pair2=base_summary([points[3],points[2]])
    combined={}
    for cache in ("f16","q8_0"):
        ps=[p for p in points if p["requested_cache"]==cache]
        if len({p["cache"]["kv_mib"] for p in ps})!=1:raise ValueError("inconsistent same-type allocation")
        rows=[r for p in ps for r in p["rows"]]
        combined[cache]={"n":len(rows),"kv_mib":ps[0]["cache"]["kv_mib"],"total_ms":sum(r["total_ms"] for r in rows),"median_total_ms":s.median(r["total_ms"] for r in rows),"median_ttft_ms":s.median(r["ttft_ms"] for r in rows),"median_decode_tokens_per_second":s.median(r["decode_tokens_per_second"] for r in rows if r["decode_tokens_per_second"] is not None),"quality_pass":sum(r["quality_pass"] for r in rows)}
    hashes={case[0]:len({r["answer_sha256"] for p in points for r in p["rows"] if r["case_id"]==case[0]}) for case in k.workload()}
    return {"order":list(k.CACHE_TYPES),"matched_pairs":len(k.workload())*2,"pair_forward":pair1,"pair_reverse":pair2,"aggregate":combined,"per_case_unique_answer_hashes":hashes,"kv_reduction_percent":100*(combined["f16"]["kv_mib"]-combined["q8_0"]["kv_mib"])/combined["f16"]["kv_mib"],"combined_total_latency_reduction_percent":100*(combined["f16"]["total_ms"]-combined["q8_0"]["total_ms"])/combined["f16"]["total_ms"],"decision":"synthetic diagnostic only; no production or quality gate recommendation"}
k.summarize=summary
original_trial=k.trial
def trial(*args):
    cache=args[2]
    print("BEGIN",cache,flush=True)
    original_trial(*args)
    print("DONE",cache, len(args[5]["rows"]), "samples",flush=True)
k.trial=trial
original_sample=k.sample
def sample(*args,**kwargs):
    row=original_sample(*args,**kwargs)
    print("SAMPLE",row["case_id"],round(row["total_ms"]),row["quality_pass"],flush=True)
    return row
k.sample=sample
sys.argv=["benchmark_keye_kv.py","--execute","--confirm-idle","--budget-seconds","610","--output","/private/tmp/keye-kv-counterbalanced-20261231-6t.json"]
sys.exit(k.main())
```

## Verification

- Isolated live diagnostic command: exit 1 (blocked resource condition; zero samples).
- Fixture tests: initial read-only sandbox execution exit 1 because Python could not create temporary directories. Same command with temporary-file access: `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p 'test_benchmark_keye_kv.py' -v` — 18/18 passed, exit 0.
- No model or configuration changes.
