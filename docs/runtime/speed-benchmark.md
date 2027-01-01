# Intel Mac candidate speed gate

**Status: BLOCKED.** No valid 50-request sample, speedup, latency percentage or PASS claimed.

A read-only host check observed macOS system-wide memory free 59% and 1943 MiB used swap, exceeding the candidate admission ceiling of 128 MiB. Earlier benchmark evidence was discarded when swap grew by more than 128 MiB. At the preflight snapshot, the exact split artifacts were not present on the Mac, and a native llama.cpp executable was not on PATH. The root coordinator's separate free Colab CPU smoke loaded Q4 with lazy PLE, but only produced partial thinking at 3.5 tokens/s; its two threads, 512-token context and 16-token limit are not the Mac protocol. Do not automatically quit apps, purge the OS file cache with elevated privileges, unload another running model or force-clear swap.

The pinned llama.cpp backend's lazy PLE requires mmap. The actual Q4 file set is 6,197,539,328 bytes on disk including the shared BF16 PLE. Lazy loading may reduce resident pages, but no measured RAM/KV/OS total or guaranteed 3 GB footprint exists.

After the owner establishes an idle, low-swap machine and imports private checksum-verified artifacts, the guarded native benchmark command is:

```sh
python3 scripts/optimize_speed_gate.py --llama /path/to/pinned/llama.cpp --artifacts ~/keye-artifacts --output ~/keye-speed-q4.json --execute --confirm-idle
```

The script uses a loopback-only candidate process, physical threads = 6, context = 2048, no GPU, one slot, no speculation, lazy PLE on. It generates 50 distinct exact 256-token synthetic raw prompts with the native tokenizer, requests up to 512 output tokens each, rejects any run with fewer than 128 actual decoded tokens, counts actual first nonempty streamed content and terminal model decode rate, and records per-request memory, load average, CPU activity counts and output hash without storing user text. The low-tail p05 decode rate must be at least 15 tokens/s and the p95 TTFT must be strictly below 300 ms; medians and p95 decode rate also reported. Any incomplete, malformed, repeated or memory-invalid run fails closed. A bounded 2700-second total request budget applies; the independent startup/request deadline and existing ownership/swap guard remain active.

This is a **backend** diagnostic, excluding the production prompt, safety buffering, chat API transport and browser/rendering latency. It cannot establish first token to the end user in 300 ms. The existing paired warmup probe uses native chat template and system prefix; its result must be evaluated independently with the actual frozen prompt. A speculative decode comparison requires independent tokenizer compatibility, artifact and load proof; it is neither activated nor claimed.

The raw report is owner-private and excluded from the repository; do not commit private process information. Native regression and actual application end-to-end latency remain separate release gates. The production verdict stays NO-GO.
