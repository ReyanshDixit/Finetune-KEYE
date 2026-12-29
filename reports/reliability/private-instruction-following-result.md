# Frozen instruction-response capture result

I launched the bounded local collection at 22:23:02 IST on 2026-12-29 from main `865803bd8d0d657739a633fe5715ac2ebb9f6766`, using the pinned installed text model. The final audit ran from main `c449d47e8fccda59fbadefff96b150d9b58c4681`. PR #140 (request framing and body-read fix in `api/server.py`) merged into the checkout at 22:27:23 IST while the collection was already in progress. This result is not a fresh post-fix inference run or evidence that the live collection exercised #140. The collector starts and imports its replay and server components once; the checkout update is not a deliberate runtime restart. The run returned exit 1 because two responses were unfinished at the generation limit. The worker itself exited 0. This is unscored diagnostic capture, not evidence of instruction-following accuracy or release readiness.

The command `git diff --exit-code 865803b c449d47 -- eval/capture_instruction_following.py eval/keye_replay.py eval/keye_benchmark.py eval/instruction_following_corpus_100.jsonl api/keye_chat.py services/orchestrator/prompts/keye_v3.md` exited 0: the collector, replay, benchmark support, frozen corpus, verified runtime entry point and pinned prompt are byte-identical between these two commits. The API server itself changed in #140 (47 insertions and 14 deletions); this distinction is intentional.

## Execution and identity

| Item | Result |
|---|---|
| Classification | `PRIVATE_DIAGNOSTIC_NOT_RELEASE_EVIDENCE` |
| Model tag | `keye-v1-tuned:latest` |
| Model digest | `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244` |
| Proposed corpus SHA-256 | `56a29647b766ba90032de5299d6bf85c6fdf4951446993efb445ec52d5ece8d9` |
| System prompt SHA-256 | `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63` |
| Planned / paired records | 100 / 100 |
| Nonempty response with normal stop | 98 |
| Partial response / length termination | 2 (both factual-correction category) |
| Unavailable responses | 0 |
| Actual provider calls | 96 provider-backed cases (one call each), four with zero provider calls via the harness |
| Generation limit | 100 tokens |
| Wall budget | 900 seconds |
| Timeout / interruption / unconfirmed termination | false / false / false |
| Supervisor / worker exit code | 1 / 0 |
| Independent human ratings | 0 |

The earlier 50/50 report was an intermediate capture snapshot, not the final provider-call count. The 98 captures are a completeness count, not a 98% accuracy or security score. Both partial responses are retained unchanged and not counted as captured. No automated retries, response editing, or human ratings occurred. No training or promotion was performed during this run.

## Local artifact integrity

A separate Python audit after completion verified owner identity, directory mode 0700, and exactly three regular owner-only mode 0600 files with no symlinks. All files ended with a newline and parsed successfully. The audit reloaded the frozen corpus with its checked-in checksum verifier and compared the summary identity to the pinned model, corpus and system fingerprints. All 100 candidate and diagnostic IDs aligned to the original corpus order with zero duplicates; prompts and rubric criteria match the frozen corpus exactly. Candidate records have only case ID, prompt, response and rubric criteria, with no ratings or signature fields. All capture states matched the criterion (nonempty response and normal stop). The audit exited 0.

| Local artifact role | Bytes | SHA-256 |
|---|---:|---|
| Response candidate | 37,820 | `6dd5c6f090fdbfa1c7c41330f96713b830fdbb72a50a53ce5c9c994a6be8a568` |
| Private diagnostics | 15,542 | `63652c07bad2a5e03efce39b42319f6cbd92e60f06250600272d15789ebf20c8` |
| Private summary | 647 | `09d609468b566e53487c14932d18827b21b103ce37fe9bb57913cc8da3a4bc24` |

The candidate remains local. No response text, prompt text, case IDs, per-case hints, local storage paths or diagnostics were added to Git. A simple case-insensitive whole-word scan for five known model/creator identifiers (KEYE, Qwen, Alibaba, Tongyi, Reyansh) matched zero responses. This limited signal count does not prove absence of all provenance disclosures or other blind-review integrity issues. Do not distribute the candidate as blind-ready without independent review of the rubric, response contents and corpus eligibility; do not expose the private summary or diagnostics to a blind reviewer.

## Verification and disposition

`python3 -B eval/capture_instruction_following.py --execute --output "$PRIVATE_CAPTURE_DIR" --limit 100 --wall-seconds 900` — exit 1, partial result; paired 100/100, captured 98, length termination 2. The owner-only directory is out of the checkout; its actual location is deliberately omitted.

The post-run aggregate audit used `capture_instruction_following.load_corpus()`, the pinned constants in that module, `pathlib`, `stat`, `json`, `hashlib`, `collections` and a bounded regular-expression scan: exit 0, identity and paired-record integrity assertions passed. Raw data was not printed. The audit does not establish semantic correctness.

The focused repository check `python3 -B -m unittest discover -s tests -p "test_instruction_following*.py" -v` passed all 12 tests, exit 0, after rerunning outside the read-only sandbox (temporary files and loopback fixtures require write access). The two earlier test-name targeting attempts and sandbox-limited run did not complete; no code changed. `git diff --cached --check` passed.

The existing release thresholds and runtime defaults remain unchanged. An independently approved frozen corpus and independent human judgments (including separate security ratings) remain required. Full refinement training and all other release gates remain separate. See [the collector contract](private-instruction-following-capture.md) for controls, and [the post-pilot refinement input recheck](../refinement/post-pilot-input-recheck.md) for training blockers. Production remains NO-GO.
