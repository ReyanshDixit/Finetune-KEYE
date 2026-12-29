# KEYE prompt release record

Step 1 PR: https://github.com/ReyanshDixit/Finetune-KEYE/pull/103

Step 2 PR: https://github.com/ReyanshDixit/Finetune-KEYE/pull/104

I started from `6414c923e976f680cc9cc5d621b2824e4a16b8e2`. I found the previous audit branch both locally and remotely after fetching all refs and listing branches. The CLI listing returned exit 4 because the shell lacked authentication. I verified the merged PR through the connected repository and read reports/audit/step-01-baseline.md on main. I did not recreate the earlier PR.

I used a report-only follow-up so I could record the actual implementation merge SHA `6f22baba53b7111377950cdadd0136e74d338a02`. After `git pull --ff-only origin main` (0), I compared main against the reviewed head `8db694f6fb30d97765a6502e9e177e423897af6f` with `git diff --exit-code 8db694f6fb30d97765a6502e9e177e423897af6f HEAD` (0). Both resolved to tree `97f0b13622f2e40acc72d5a33cbb14392decf920`. The direct import still printed `ok`.

## Changes and branding

- B1. I confirmed the import already worked. Before, src/prompt_system.py:6,63 imported and called reserved_markers. After, lines 7,65 retain it. src/prompt_guard.py:68-69 wraps ROLE_MARKERS at line 11. I added an isolated import regression at tests/test_prompt_system.py:31.
- B2. I load src/prompts/keye_system_v1.md:1-7 once, reject missing or empty content (src/prompt_system.py:14-27), and package it in src/export_deployment.py:47-48.
- B3. I chose KEYE V1 for identity and display in README.md:76 and config/models.yaml:6. I aligned scripts/model_one_benchmark.py:55,278 and preserved the model-one ID, version 0.1, aliases and contracts.
- B4. I removed the informal example and made the untrusted evidence boundary explicit. I pinned the original 1,636-byte role in src/snapshot_prompt.py:5-8 for historical builds. I measured 337 historical and 328 current tokens without special tokens using the cached Qwen tokenizer at revision cdbee75f17c01a7cc42f958dc650907174af0554. The new role is 1,654 bytes. I kept the separate v3 role in api/keye_chat.py:32 intact.
- B5. I covered file loading, branding, tone, attribution, trust and emoji exclusion at tests/test_prompt_system.py:38-75.
- B6. I centralized status at README.md:36-38, retained historical instructions at line 290 and documented the versions in docs/CRITICAL_ANALYST_PROMPT.md:1-9. I preserved the existing pilot and governance rules.

I changed these implementation, documentation and test files.

`README.md`, `config/models.yaml`, `datasets/build_model_one.py`, `docs/CRITICAL_ANALYST_PROMPT.md`, `scripts/model_one_benchmark.py`, `src/clean_tech_research.py`, `src/coding_data.py`, `src/expand_dataset.py`, `src/export_deployment.py`, `src/keye_gpu.py`, `src/merge_technical_dataset.py`, `src/migrate_system_prompt.py`, `src/multilingual_data.py`, `src/prepare.py`, `src/production_data.py`, `src/prompt_system.py`, `src/prompts/keye_system_v1.md`, `src/prompts/legacy_snapshot_v1.md`, `src/quality_v2.py`, `src/safety_dataset.py`, `src/snapshot_prompt.py`, `src/train_qwen3_4b.py`, `tests/test_chat_dataset_contract.py`, `tests/test_editorial_overlay.py`, `tests/test_expand_dataset.py`, `tests/test_export_deployment.py`, `tests/test_keye_gpu.py`, `tests/test_migrate_system_prompt.py`, `tests/test_model_one_runtime.py`, `tests/test_prompt_system.py`, `tests/test_safety_dataset.py`, `training/keye_snapshot.py`

## Checks

I recorded exit 0 for each command below.

- `python3 -c "import sys; sys.path.insert(0,'src'); import prompt_system; print('ok')"` printed `ok` before and after.
- `python3 -m unittest discover -s tests -p test_prompt_system.py -k test_prompt_system_imports -v` printed `test_prompt_system_imports (test_prompt_system.PromptSystemTests.test_prompt_system_imports) ... ok`, one test OK.
- `python3 -m unittest discover -s tests -v` returned 363 OK twice, including standalone export verification on the last run.
- `python3 -m compileall -q src tests` twice, `python3 -m compileall -q src tests deploy scripts training eval datasets`, `bash -n run.sh` and `bash -n scripts/smoke-api.sh`.
- `python3 -m unittest discover -s training -v` (20), `python3 -m unittest discover -s datasets -v` (7) and `python3 -m unittest discover -s eval -v` (89) passed twice.
- `python3 -m unittest discover -s apps/web/e2e -p test_chat_stream_contract.py -v` passed 5 cases.
- In apps/web, `npm ci`, `npm run typecheck`, `npm run lint`, `npm test` (44 passed), `npm run build` and `npm audit --audit=true` (zero reported vulnerabilities).
- `git diff --check main...HEAD`, `git diff --exit-code main -- data contracts eval .github/workflows src/prompt_guard.py` and `python3 src/pr_report_check.py` with PR_REPORT_BODY.

I verified [push validation](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52462993972), [PR validation](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52463081488) and [evaluation smoke](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52463081512) on the exact head. All three succeeded. The full release job only applies to release tags or explicit dispatch (.github/workflows/eval-gate.yml:73). I kept those conditions intact. [Main validation](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52463269799) tracks the implementation merge.

## Risks and rollback

I verified software behavior without retraining or measuring new model quality. I preserved the historical prompt hash in src/snapshot_prompt.py:5-8 and the v3 selection in src/train_qwen3_4b.py:63-71. The import change alters the trainer file digest. I kept the strict source check in src/keye_gpu.py:92-94. Historical runs require their matching source revision. I would revert the implementation merge through review and rebuild the private bundle to roll back.

## Remaining items for Step 3

I have no outstanding prompt changes to carry forward. I have not started the next assignment. The production blockers in the [baseline audit](step-01-baseline.md) remain outside this change.
