# Cycle 1 — baseline, fixes, evidence

Plan: baseline lock, real local browser QA, independent unit/gate audit, frontend benchmark, serialized CPU and vision diagnostics, free pinned synthetic GPU pilot, targeted quarantine. Concurrency cap 4; root plus three independent workers; no shared GPU, no spend.

| Track | Result | PR |
|---|---|---|
| Live baseline and gate boundaries | 60: 42 PASS, 17 FAIL, 1 UNCLEAR; eight gate tests | [#165](https://github.com/ReyanshDixit/Finetune-KEYE/pull/165) merged |
| Response integrity | 33 independently verified focused tests; Python 722 run/3 skipped; eval 104; Q52 and Q54 live retests pass | [#166](https://github.com/ReyanshDixit/Finetune-KEYE/pull/166) merged |
| Frontend | 109 tests, typecheck, lint; 22.6% lower median script time, not model speed | [#167](https://github.com/ReyanshDixit/Finetune-KEYE/pull/167) merged |
| Dataset | 10 corrections, 0 admitted, independent quarantine review, 22 dataset tests | [#168](https://github.com/ReyanshDixit/Finetune-KEYE/pull/168) merged |
| CPU | 5/100 each; auto p95 24.141s, selected 23.759s; both fail unchanged 5s gate | #166 evidence |
| Vision | Pinned Moondream local synthetic observation rejected as invalid after 19.183s; not a pass. Qwen prior smoke separate. | Final report evidence |
| Training | 15/15 preflight, 56 tests, 2 updates, third-window nonfinite gradient stops lane; no final adapter | #165 evidence |

Targeted retest: 17 earlier failures and one unclear case. Eight failed cases recovered; nine still fail; unclear search follow-up passed. [Retest matrix](qa-retests-cycle-1.json). These targeted reruns are not a matched generalization estimate. Independent review rejected broader Markdown literal exemption and accepted fail-closed narrow patch; rejected false-action matching on distinct named objects and accepted the narrower corrected route. Existing guard/gate and model pins intact. No raw QA prompts were committed.
