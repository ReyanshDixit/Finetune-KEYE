# Coding specialist and functional review loop

The 135M general assistant had important factual failures; a separate small 0.5B Qwen2.5-Coder-Instruct checkpoint is pinned rather than overstating the pilot. It is an Apache-2.0 code-specialized starting point. We do not claim that this small pilot masters all languages.

Data: 31 hand-authored scenario groups (18 train / 5 validation / 8 test), each containing a real task, flawed draft, critique, and corrected solution. 20 sanitized Google MBPP training-only references passed isolated execution and are added to training. Total: **74 train, 15 validation, 24 test** records. The 11 language/style targets are Python, JS, TS, Rust, Go, Java, C, C++, SQL, Bash, and HTML; scenario families are separated before turning them into write/review/revise examples.

Flow: draft -> critique specific defects -> revise with original requirements and feedback -> independently execute Python checks in a new no-host-mount container -> optionally one bounded test-verdict-guided repair -> retest. Non-Python spot-checks remain manual, not functional passes. No generated code is automatically written into production checkouts or executed with host privileges.

Important: the static AST filter is defense-in-depth, not a sandbox. The execution harness uses disposable containers, non-root identity, no networking, readonly root, no host mounts, bounded pids/memory/CPU/time, and ignores arbitrary generated stdout/stderr. Docker itself is not a complete hostile-code security boundary; this is an experimental evaluation on a maintainer-owned machine. Do not execute arbitrary third-party code in sensitive infrastructure.

Before execution, use an operator-reviewed, locally available image and record its immutable content ID. The sandbox does not pull an image, use the default Docker context, or inherit Docker client credentials. The local Unix socket defaults to `/var/run/docker.sock`; for a trusted rootless/Desktop daemon, set `KEYE_CODER_DOCKER_SOCKET` to its absolute local socket path. Obtain the ID only after reviewing the image build/contents against the pinned Dockerfile; an ID is an identity pin, not provenance or security attestation. Do not use a remote daemon or an image that contains secrets.

    export KEYE_CODER_IMAGE_ID="sha256:<reviewed-local-image-id>"
    python3 src/code_sandbox.py --preflight

Preflight validates the local configuration and image metadata but does not exercise runtime isolation. A nonzero result blocks execution. Check the daemon, reviewed image, and isolation on a disposable, non-sensitive evaluation machine first. Do not enable a privileged daemon or loosen host permissions just to make the preflight pass.

Run:
    python3 src/fetch_coder.py
    python3 src/coding_data.py
    ./run.sh coder-train 1
    ./run.sh coder-evaluate
    python3 src/verify_coder.py
    ./run.sh coder-repair
    python3 src/verify_coder.py --repair

See [research decisions](RESEARCH.md) for T5, mBERT, Dolma/OLMo, Tulu, Qwen, Self-Refine and CodeRL. Test-guided refinement is implemented; neither DPO nor RLVR is claimed. The coding model is not embedded into the general HTTP API until quality and performance have been established.

The execution boundary uses the explicit pinned ID with `--pull never`, an empty temporary Docker client configuration and a minimal child environment. It rejects image-declared volumes and unrecognized image environment names, overrides the entrypoint, disables image health checks and container logging, and keeps the existing no-network/read-only/non-root/bounded resource controls. The static filter rejects private attributes/import names in addition to the previous restrictions. A zero process exit alone cannot pass: the outer runner must complete the tests and emit its exact nonce marker after suppressing candidate stdout/stderr. The host reads at most 129 bytes with a bounded deadline; unexpected or missing markers fail. Timeout, output-limit, or launch failures attempt cleanup of the same container; unconfirmed cleanup is an infrastructure error, not a coding verdict. The marker runs in the same process as the candidate, so this is defense-in-depth, not cryptographic or adversarial execution attestation. Image contents, environment values, the operator-controlled Unix socket (which could itself proxy elsewhere), daemon, host kernel and default security profile remain trusted dependencies. See [Docker run options](https://docs.docker.com/reference/cli/docker/container/run/), [Docker CLI configuration](https://docs.docker.com/reference/cli/docker/) and [image inspection](https://docs.docker.com/reference/cli/docker/image/inspect/). Multilingual stdio/SQL/HTML tasks require their own digest-pinned, isolated compile/run or validated static-query contract; do not send them to this Python function/assertion runner.
