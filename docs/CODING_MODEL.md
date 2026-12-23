# Coding specialist and functional review loop

The 135M general assistant had important factual failures; a separate small 0.5B Qwen2.5-Coder-Instruct checkpoint is pinned rather than overstating the pilot. It is an Apache-2.0 code-specialized starting point. We do not claim that this small pilot masters all languages.

Data: 31 hand-authored scenario groups (18 train / 5 validation / 8 test), each containing a real task, flawed draft, critique, and corrected solution. 20 sanitized Google MBPP training-only references passed isolated execution and are added to training. Total: **74 train, 15 validation, 24 test** records. The 11 language/style targets are Python, JS, TS, Rust, Go, Java, C, C++, SQL, Bash, and HTML; scenario families are separated before turning them into write/review/revise examples.

Flow: draft -> critique specific defects -> revise with original requirements and feedback -> independently execute Python checks in a new no-host-mount container -> optionally one bounded test-verdict-guided repair -> retest. Non-Python spot-checks remain manual, not functional passes. No generated code is automatically written into production checkouts or executed with host privileges.

Important: the static AST filter is defense-in-depth, not a sandbox. The execution harness uses disposable containers, non-root identity, no networking, readonly root, no host mounts, bounded pids/memory/CPU/time, and ignores arbitrary generated stdout/stderr. Docker itself is not a complete hostile-code security boundary; this is an experimental evaluation on a maintainer-owned machine. Do not execute arbitrary third-party code in sensitive infrastructure.

Run:
    python3 src/fetch_coder.py
    python3 src/coding_data.py
    ./run.sh coder-train 1
    ./run.sh coder-evaluate
    python3 src/verify_coder.py
    ./run.sh coder-repair
    python3 src/verify_coder.py --repair

See [research decisions](RESEARCH.md) for T5, mBERT, Dolma/OLMo, Tulu, Qwen, Self-Refine and CodeRL. Test-guided refinement is implemented; neither DPO nor RLVR is claimed. The coding model is not embedded into the general HTTP API until quality and performance have been established.
