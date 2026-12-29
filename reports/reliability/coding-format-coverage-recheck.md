# Coding and format evidence coverage

I rechecked main `be7757fa19f8c49d8edc4127b600ceeeeb4b9e26` without running any generated code or contacting an inference provider. The unchanged release gate requires at least 20 independently verified functional results per supported language and a 90% pass rate, plus 100 reviewed format cases at 98% or better. Neither requirement is satisfied by historical pilot results or deterministic formatter tests alone.

## Functional coverage

The checked-in `data/coding/scenarios.jsonl` (SHA-256 `a3de871594a45e0fb4185d5d4a4a0d7ca4e8381c3c3846c20d8f6ca571da6498`) has 8 independent held-out scenario groups; each group has draft/review/revise stages, not three independent cases. The 20 training-only MBPP tasks are not held-out evidence.

| Language | Held-out groups | Minimum | More independent groups required |
|---|---:|---:|---:|
| Python | 3 | 20 | 17 |
| JavaScript | 1 | 20 | 19 |
| TypeScript | 1 | 20 | 19 |
| Rust | 1 | 20 | 19 |
| Go | 1 | 20 | 19 |
| Java | 0 | 20 | 20 |
| C | 0 | 20 | 20 |
| C++ | 0 | 20 | 20 |
| SQL | 1 | 20 | 19 |
| Bash | 0 | 20 | 20 |
| HTML | 0 | 20 | 20 |
| Total | 8 | 220 | 212 |

The historical `reports/coder-functional.json` contains 12 verdicts across 3 Python scenarios (2 variants × 2 stages); two of three tuned revisions passed, one failed. It is from the separate Qwen2.5 coding specialist documented in `docs/CODING_MODEL.md`, not the current KEYE model. The five non-Python scenarios lack a configured language-specific execution harness, and the zero-coverage languages lack test scenarios. There are zero new current-model execution-verified results and zero new human ratings in this change.

The existing evaluator silently skipped generation records outside its Python scenario subset, accepted duplicate IDs, and could produce a report claiming the number of available Python groups even when no generation records were executed. I added mandatory structural checks for the full held-out generation set, exact group/language/task/reference identity, required generation content, and prior repair verdict coverage. The existing executor remains Python-only. Reports produced by future verified runs explicitly separate executed Python group count from unsupported group IDs. The archived report files were not rewritten. A reference fixture must pass before evaluating a candidate, including the repair path; infrastructure errors cannot become functional verdicts.

Run structural preflight only:

```bash
python3 -B src/verify_coder.py --validate-only
python3 -B src/verify_coder.py --repair --validate-only
```

Both exited 0 against the historical files: 8 matched generation groups, 3 Python, 5 unsupported, one exact repair group in the repair report. These are structural observations, not execution results. The Docker command is installed, but `docker info --format '{{.ServerVersion}}'` exited 1 due to daemon socket permission in this environment. I did not attempt to execute model-generated code or bypass the isolation requirement. The current Python executor uses an independent bounded container with no network or host mounts; the other ten languages need separately reviewed isolated execution implementations. A future 220-group corpus must be source-reviewed, diverse, independently checked for train/validation/holdout leakage, and tested against its reference solutions before comparing current-model generations. Do not count duplicate stages or generic template variants as independent examples.

## Format evidence

The frozen 100-case deterministic format corpus (`tests/fixtures/format_cases_v1.jsonl`, SHA-256 `278241fc979ebe9b50be69807d05be0d2a1a9053e755d7393f37d923fbe745f3`) passed 100/100 on this checkout, including 15/15 valid JSON envelopes and 15/15 complete-or-rejected fences; zero findings in its limited HTML allowlist/escaping checks. `python3 -B tests/test_format_cases_corpus.py` exited 0, including 14 unittest methods. This is deterministic contract evidence, not live-model format adherence or independent review. The original historical golden report still covers just 20 cases (12 tuned heuristic passes); it does not meet the 100-case general heuristic floor.

`python3 -B src/release_gate.py` exited 1: authenticated API smoke and dependency audit passed; seven release criteria remained blocked, including both functional and format gates. I did not write promotion evidence, change thresholds, promote any adapter, or claim a quality improvement. The next concrete prerequisites are a reviewed independent 220-group functional corpus, provisioned isolated runners per language, current pinned-model capture and execution, then independent assessment of all results; separately collect and review 100 fresh live-model format cases.
