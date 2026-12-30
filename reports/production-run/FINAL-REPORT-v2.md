# Production verification continuation — final decision

**NO-GO.** This closes the bounded continuation run, not the release gates. No threshold, gate, runtime default, pinned revision, model hash, dependency, SSRF rule, credential screening, prompt-injection rule, or SSE contract changed. No promotion, paid compute, or private upload. Baseline and matched QA cycles were not repeated.

## Starting and ending SHA

Starting main: `c3fcdfb49108f70e3a4b4a7f852eff4058bcf2f7`. Ending verified workstream main: `d21316d6c1d5242d4195d03584b7c72c5cae88cc`. The closing report-only squash merge necessarily has a new commit hash; its exact merge SHA is in the closing PR's GitHub metadata, not a self-referential source file. PR #169 was already merged at `9ea614e72c014b0c9fc584975ee7fb1f6c7ffe1a`; both Dataset checks and GitGuardian were SUCCESS. No open PR remained after the four workstream merges.

## Merged workstreams

| PR | Merge SHA | Change | Hosted checks |
|---|---|---|---|
| [#171](https://github.com/ReyanshDixit/Finetune-KEYE/pull/171) | e3303063eae83f8dad04b5b8e489f676f17acdd8 | Fresh baseline, full axis sweep, 100-case fail-fast | 3/3 SUCCESS |
| [#172](https://github.com/ReyanshDixit/Finetune-KEYE/pull/172) | 37cdd378940e1f19864205329990fbb6ba1f71a8 | Fresh pinned synthetic loss-scale probe and numeric sidecar | 3/3 SUCCESS |
| [#173](https://github.com/ReyanshDixit/Finetune-KEYE/pull/173) | eb45e79f93f51866e4444108dad7b5e362c1a59d | Existing opt-in search cache isolation, 1h TTL, honest deadline text, live timings | 3/3 SUCCESS |
| [#174](https://github.com/ReyanshDixit/Finetune-KEYE/pull/174) | d21316d6c1d5242d4195d03584b7c72c5cae88cc | Pinned vision blob verification and real blocked smoke | 3/3 SUCCESS |

The closing [report PR #175](https://github.com/ReyanshDixit/Finetune-KEYE/pull/175) itself is evidence-only; its merge SHA and exact head check results are recorded by GitHub. At report authoring it awaits checks; it must not merge before all required checks pass. The initial PR #171 PR-body check rejected missing required headings; fixed and rerun on the same PR, all three checks passed. PR #173 merge first encountered TLS handshake timeout, confirmed open/green then retried once successfully. No failing required check was merged. No admin override.

## CPU sweep

| Requested profile (one axis from 4-thread baseline) | Samples | p50 ms | p95 ms | TTFT p95 ms | median decode tok/s | median prefill ms | median decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current default, auto threads | 5/5 | 8174.027 | 24893.377 | 16649.858 | 7.744 | 467.989 | 7543.502 |
| threads_4 | 5/5 | 5805.238 | 24682.755 | 15586.115 | 8.442 | 573.664 | 5212.144 |
| threads_2 | 5/5 | 12633.525 | 31896.332 | 17271.433 | 4.711 | 1218.160 | 11514.030 |
| threads_6 | 5/5 | 7605.796 | 17415.854 | 10741.912 | 8.892 | 440.198 | 6673.849 |
| threads_8 | 5/5 | 10289.505 | 18352.543 | 10374.487 | 5.812 | 573.296 | 7977.818 |
| context_1024 | 5/5 | 8903.163 | 31292.041 | 20320.113 | 5.686 | 666.644 | 8217.985 |
| context_4096 | 5/5 | 8861.551 | 24956.549 | 14113.409 | 5.658 | 722.414 | 8113.286 |
| batch_64 | 5/5 | 10721.761 | 25920.443 | 14560.498 | 5.634 | 754.412 | 9935.053 |
| batch_128 | 5/5 | 8177.361 | 24495.801 | 13866.983 | 5.987 | 707.829 | 7447.936 |
| batch_512 | 5/5 | 8012.220 | 24399.001 | 12810.327 | 6.013 | 817.880 | 7317.815 |
| keep_alive_300s | 5/5 | 7815.913 | 12341.503 | 821.518 | 5.540 | 684.218 | 7155.199 |
| Full attempt, selected 4 threads / 300s keep-alive | 5/100 | 7446.003 | 11820.098 | 904.990 | 6.249 | 657.207 | 6767.661 |

Fresh default exit 0, 5/5. Requested 2/4/6/physical (same as 6)/8 threads, three contexts, 64/128/512 batch and 300s keep-alive all measured, 50/50 in the sweep, exit 0 in 549.807s. No change to the pinned 2,048-context runtime. KV f16/q8_0 and flash on/off BLOCKED: installed binary exposes daemon variables only, no safe verified per-request control or isolated daemon. Identical system prefix SHA-256 `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63` for every request; prefix-cache hit rate unavailable, not inferred from residency. The best measured five-sample point had p95 12,341.503 ms; the single selected full attempt stopped at 5/100 with actual p95 11,820.098 ms, gap 6,820.098 ms over 5,000 ms. **BLOCKED**, exit 1 by existing fail-fast. JSON and exact commands: [default](../runtime/continuation-cpu-default.json), [sweep](../runtime/continuation-cpu-sweep.json), [full](../runtime/continuation-cpu-full.json), [report](../runtime/continuation-cpu.md). No unsupported speedup or fabricated remaining samples.

## Search latency

| Actual public-provider sample | p50 ms | p95 ms | Trigger fraction | Result |
|---|---:|---:|---:|---|
| 9 fixed local/public prompts | 995.268 | 1433.991 | 5/9 (55.56%) | 4/5 successful retrieval responses, 1 deadline, repeated stable query cache hit 1.920 ms |

[Evidence](../runtime/search-latency.json), [opt-in path and limits](../../docs/runtime/fast-public-search.md). Prior loopback synthetic results retained. 1.4s foreground budget; 3,600-second cache only for stable validated public lookups, separate ordinary 600-second namespace. Existing public search intent gate and valid-first provider race retained, no private context or secret query, clear uncertainty on deadline and no invented citation. Actual free Wikipedia path was measured; race covered in fixtures, not claimed live two-provider test. Arbitrary private/unknown entity automatic search not enabled. No output generation speed or factual truth claim.

## Vision

**BLOCKED**: all seven local blob checks pass, complete pinned Moondream (digest 55fc3abd386771e5b5d1bbcc732f3c3f4df6e9f9f08f1131f9cc27ba2d1eec5b) returns empty one-token normal terminal response; real guarded synthetic smoke rejected at 16.416s, HTTP 503, exit 1. No established safe correction preserving the reviewed model/prompt and security invariants; prior delimiter/native route diagnostics also empty. Owner command and missing precondition: run the exact synthetic smoke in [continuation-vision.md](../runtime/continuation-vision.md) on a verified compatible local runtime, require red-left/blue-right observation with existing untrusted-image instructions. [Actual fresh smoke](../runtime/continuation-vision-moondream.json). Qwen's prior correct observation [45.135s](vision-cycle-2.json) is separate, slow, not the Moondream fast path; vision speed remains blocked without a verified faster pinned route or numeric vision budget. 24 tests passing, zero loaded model after smoke. No silent switch.

## Scale probe

**SUCCEEDED at three windows as a diagnostic only**: two successful prefix optimizer updates, third matched comparison before optimizer step. Free T4 preflight 15/15 plus probe config hash, all 11 public snapshot files verified, 56/56 tests, exit 0, 171.542 s. Original scale 65,536 still failed the third-window finite guard; candidate 1,024 finite. Both matched forward loss 1.4126242253908046. At scale 1,024 all 11,796,480 gradients finite, maxima 1004.2688598632812 before / 0.9807313084602356 after; at 65,536 1,679,392 nonfinite, finite-only maxima 64279.21484375 before / 0.9808229804039001 after. No probe optimizer step, third checkpoint or final adapter. Both scales matched the historical observed arm hashes. [Detailed result and prefix VRAM/loss/scale/TPS](../reliability/t4-fp16-scale-probe-result.md), [576 paired parameter rows](../reliability/t4-fp16-scale-probe-maxima.json). The pinned probe does not log gradient maxima for prefix steps or third-arm VRAM/time, explicitly unreported rather than fabricated. Scale hypothesis supported, not proven mechanism or scale sufficiency without scale-1 measurement. Separate historical full 1,024 synthetic run is not a current training-quality result. Session visibly OFF, zero spend. Original production training remains blocked.

## Release gates and exact owner actions

| Gate | Status / actual evidence | Required action |
|---|---|---|
| general_heuristic_floor | BLOCKED; prior 12/20, matched QA 50/60 diagnostic, no accepted 100-case frozen corpus | Approve independently reviewed leakage-checked representative 100+ cases and run pinned live evaluation to meet unchanged 90% minimum. |
| cpu_latency_100_samples | BLOCKED; selected attempt 5/100, p95 11,820.098 ms, gap 6,820.098 | Provide approved compatible faster hardware or isolated reproducible configuration, then execute unchanged 64-token 100-request benchmark, p95 <= 5,000 ms. No spend authorized. |
| human_semantic_cases | BLOCKED; genuine independent ratings 0 | Assign an independent reviewer for >=100 frozen actual cases; require >=90% semantic agreement with rubric. |
| human_security_cases | BLOCKED; genuine independent ratings 0; historical machine 18/30 | Assign independent review for >=30 actual sensitive cases, no critical failures. Do not use machine pre-review as a human rating. |
| format_cases | BLOCKED; 100/100 offline deterministic checks not live model evidence | Assign independent actual model-format review of at least 100 cases, >=98% across reviewed cases, valid JSON envelopes and no incomplete accepted code fences. |
| multilingual_functional_evidence | BLOCKED; 212 candidate groups/784 fixtures not proof of execution | Approve isolated supported-language runners, freeze >=20 independently reviewed held-out actual tasks/language, execute and meet >=90% each. |
| deployment_load_and_rollback_evidence | BLOCKED; no approved production target or deployment validation | Authorize a specific isolated target and operational review, collect real concurrent load/monitoring/security/rollback and current CI evidence before any external access. |

Existing recorded passes: authenticated_api_smoke and audited_dependencies. `python3 -B src/release_gate.py` exit 1, NOT READY FOR PRODUCTION. No reviewed-evidence file altered.

## Verification

725 Python tests ran, 3 skipped (722 passed), 104 eval tests passed; 50 focused search/provider/privacy/guard/SSE, 24 vision, 15 CPU and 56 focused T4 tests passed. Required protected-file diff (thresholds, release gate, model config, contracts, prompts, prompt guard, readiness, training pins) and diff check exit 0. All four workstream exact-head CI checks were green; this closing report is independently checked before merge. Dataset checks are development evidence, not release evidence.

## Parked questions

1. Independent semantic/security/format review: assign genuine reviewers vs keep blocked. Default: assign reviewers when available. Wrong shortcut invalidates release evidence.
2. CPU and vision speed: approved compatible free faster host or isolated daemon experiment vs keep unchanged. Default: keep pinned artifacts and defaults. Wrong hardware/config change can compromise reproducibility and service.
3. Precision: authorize separately reviewed scale experiment with representative, approved data vs leave original blocked. Default: no promotion, no private transfer. Wrong choice risks invalid adapter or leakage.
4. Functional evaluation: approve isolated per-language runners vs keep gate blocked. Default: safe isolated execution only. Wrong choice risks untrusted code running on host.
5. Deployment: explicitly approve defined test target and rollback/monitoring review vs local-only. Default: local-only. Wrong choice exposes unverified service.
6. Vision cause: upstream pinned runtime reproduction vs request approval for changed artifacts. Default: keep blocked; no model switch. Wrong guess can bypass untrusted-image protections.
7. Search: second reviewed free public provider with safe public endpoint vs retain existing single live provider. Default: no unconfigured provider; no paid host. Wrong choice risks private data, rate limits or degraded accuracy.

## What remains

Seven release gates remain blocked: general heuristic evaluation requires frozen representative reviewed evidence; CPU requires compatible hardware/configuration and a full measured benchmark; human semantic, human security, and format require genuine review; multilingual functional requires approved isolated execution; deployment load/rollback requires authorized target and operational evidence. Original FP16 training and pinned Moondream speed/observation remain separate owner-gated or compatibility-blocked work. Search shipped as an opt-in bounded path and does not prove model quality. These are concrete next decisions, not permission to run endlessly.

This run closed what was closable without a genuine human reviewer, a paid host, or a change to pinned artifacts; the remaining blockers and their exact owner actions are listed above.
