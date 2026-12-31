# Optimize v2 coordination

The owner-directed branch is `optimize-v2`. Main, existing system prompt, dataset, deployed model defaults and safety/release thresholds remain unchanged. Never commit private weights, conversation logs, secrets or unreviewed training records.

## Ownership and lease protocol

| Agent ID | Inputs and owned outputs | Acceptance |
|---|---|---|
| inference | Exact checkpoint and tokenizer provenance, platform preflight; isolated optimization configs and scripts | Export/serving only for compatible verified artifacts; measured TTFT, tokens/s, memory, quality |
| rag | Existing retrieval contracts; isolated retrieval module and tests | Bounded provider calls, native tokenizer, retrieval provenance, privacy and trust checks, offline 20-query fixture |
| refinement | Opt-in reviewed evidence and current prompt hash; isolated refinement module and tests | No raw interaction data committed; bounded review, training and validation gates; fail closed |
| workflow | Branch, candidate reports, independent test evidence; this protocol and status tooling | Atomic state, bounded replacements, no CI or release gate bypass |

One owner writes each lane's code; each worker updates only its assigned status. The main coordinator resolves conflicts and assigns separate verifier and critic reviews. Do not self-approve. Worker output is integrated only after review; rescan the joined tree against the original baseline before opening a PR.

The tracked `swarm_status.json` is a bootstrap template, not proof of work. Copy it into the gitignored `runs/` directory for mutable state. A per-file lock serializes writers, and atomic replacement prevents partial JSON visibility. Use only allowlisted role and blocker codes; record exact evidence in the local verification report, not in status fields. Workers use the lease generation given by the coordinator. Completion requires real evidence, not elapsed time. A terminal worker cannot update its status again. Progress is monotonic across replacement leases.

```sh
mkdir -p runs
python3 scripts/optimize_swarm.py --file runs/swarm_status.json init
python3 scripts/optimize_swarm.py --file runs/swarm_status.json update inference 1 running 10
python3 scripts/optimize_swarm.py --file runs/swarm_status.json update inference 1 blocked 10 --blocker artifact_missing
python3 scripts/optimize_swarm.py --file runs/swarm_status.json poll --duration 720
python3 scripts/optimize_swarm.py --file runs/swarm_status.json show
```

Polling reports status every 60 seconds (or sooner at the deadline), stops at terminal state or the 720-second budget, and emits a replacement request once per lease after 600 seconds of continuous blocking. The persisted replacement flag is visible even if a process exits before delivering the event. It does not launch processes automatically because no authenticated worker-control provider is part of this repository. The coordinator reviews the blocker, ends the old worker's write authority, and explicitly issues the next lease before starting a replacement. The old generation cannot write status after replacement. Filesystem status is cooperative coordination, not a sandbox; the coordinator must cancel stale workers before handing off code ownership.

```sh
python3 scripts/optimize_swarm.py --file runs/swarm_status.json replace inference 1
```

Never replace an agent merely to circumvent a quota, approval, unsupported hardware, or missing credentials. The cap is four simultaneous workers, three generations per role (including initial assignment), 720 seconds per polling invocation, one replacement notification per generation, and zero paid resources. Wall-clock and token caps also belong to the external coordinator. Stop on failure, budget exhaustion, or no meaningful progress in one cycle. No automatic model promotion.

## Verification and PR

Review the exact joined diff and rerun existing repository-required tests in AGENTS.md, lane tests, synthetic and real benchmark gates as applicable, and security checks. Record a test as unavailable when its model, dataset, tool or provider cannot run; do not fabricate throughput, embedding scores or quality. Keep external live queries disabled unless the user authorizes the exact provider and data. The candidate must not bypass identity, language, coding, safety, release or branch protection gates. If a required gate fails, preserve the previous model and serving configuration and block promotion.

Only the main coordinator opens the draft PR to main. Include verified baseline and candidate metrics, exact artifact hashes, evidence scope, residual risk, rollback command/path and acceptance criteria. Record every missing live check as unverified. Tag the owner for review. Do not merge this phase.

## Continuation protocol (v2)

The existing v1 bootstrap and CLI remain compatible. `swarm_status_v2.json` defines the four continuation workers: inference, RAG, security and dataset. Run `python3 -m scripts.optimize_swarm_v2 --file runs/swarm_status_v2.json init` and use its update command every five minutes, including count-only evidence, allowlisted next action and lease generation. The coordinator polls every 60 seconds for up to 1,200 seconds per invocation; after 900 seconds a blocked lease emits one replacement request. A replacement is not a remedy for unavailable credentials, hardware or artifacts. Separate verifier and critic must validate the joined candidate; status percentages are not release evidence.

The bounded monitor (`python3 -m monitoring.daemon --cycles 1`) uses GitHub checks for the exact open candidate head and local, timestamped evidence receipts. Unavailable or stale evidence is UNKNOWN, not PASS. Run with `--pr <open-candidate-number> --cycles 48` for up to one day at 30-minute intervals; the monitor stops when that exact PR is merged or closed. The health status is not a production release decision; `go` remains false pending an independent release verifier. Supply `--audit-file` only for the private owner-only candidate audit path. An external supervisor may restart it after reviewing the budget. `--create-issues` explicitly enables deduplicated, public-safe issues for confirmed hosted CI failures only. No raw security logs, private queries, credentials or external notebook tokens appear in public issues. A privately authenticated Colab heartbeat API is not available to this process; do not scrape private browser cookies. A browser-observed receipt is time-limited and never proves ongoing availability. The daemon does not merge or promote models.
