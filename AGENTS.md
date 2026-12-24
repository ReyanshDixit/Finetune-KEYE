# Agent collaboration rules

These rules apply to Dots, REY, and Bro. The repository, assigned issue,
merged contracts, and this file are the sources of truth. An unassigned
path is not permission to edit it.

## Ownership

| Agent | Confirmed owned paths |
| --- | --- |
| Dots | `apps/web/**`, `packages/ui/**`, `contracts/chat-stream.schema.json`, `docs/ui/**`, `reports/ui/**`. |
| REY | `services/orchestrator/**`, `api/**`, `packages/context/**`, `packages/cache/**`, `packages/tools/**`, `src/retrieval/**`, `config/models.yaml`, `contracts/usage.schema.json`, `docs/runtime/**`, `reports/runtime/**`. |
| Bro | `training/**`, `eval/**`, `datasets/**`, `reports/eval/**`, `contracts/eval-report.schema.json`, `.github/workflows/eval-gate.yml`. |

The repository owner explicitly authorized Dots to update this file once for
this run. Never modify another owner's paths, shared lockfiles, or workflows
without an explicit assignment. Unassigned paths remain unowned.

## Branches, PRs, and verification

- One assigned issue equals one PR. Branch from current main using
  `agent/<dots|rey|bro>/<issue-number>-<short-slug>`. For an owner-directed
  task without an issue, use `0` in place of the issue number.
- Never commit directly to main or force-push shared branches. Make only
  small, scoped commits (approximately 400 changed lines or fewer unless
  the issue explicitly allows more).
- Verify existing symbols, paths and commands with `rg` or `git grep`;
  cite file and line. Do not fabricate test results, event fields, APIs,
  screenshots, or performance numbers.
- Baseline failures, missing services/credentials, ambiguous contracts,
  or ownership conflicts block the assignment. Stop and report the exact
  blocker. A repeated failure after one corrective attempt requires human
  input. New dependencies require an ADR and owner approval.
- Run the relevant checks below plus issue-specific checks. Record exact
  commands, exit codes and evidence. Typecheck/build commands are required
  when the relevant project has an approved toolchain; do not present syntax
  checks as typechecking or invent a frontend command.
- Write every commit message, PR title, PR body, and comment in Reyansh's
  first person, without mentioning an AI, bot, agent, Dots, REY, GrokBot,
  ChatGPT, or automation.
- Push the branch and open a draft PR. Include `Closes #<issue>` when assigned, scope,
  paths touched, contract version or none, tests, evidence artifacts, token
  impact, risk/rollback, and open questions. Use the repository's required
  report headings: Change and motivation; Metrics and verification;
  Residual risk and uncertainty; Rollback path; Decision and acceptance criteria.
- Mark ready only after all required checks and contract gates pass. The
  repository owner authorizes each contributor in this run to create a PR
  against main and merge that PR after required CI checks pass. This
  overrides the earlier restriction on merging one’s own PR. No contributor
  may bypass failing checks or branch protection.

## Current repository checks

From repository root, use the Python environment pinned by existing
repository documentation. These are the baseline CI commands in
`.github/workflows/data.yml:28-30`:

```sh
python -m compileall -q src tests deploy scripts
bash -n run.sh && bash -n scripts/smoke-api.sh
python -m unittest discover -s tests -v
```

Bro's existing offline eval checks (`.github/workflows/eval-gate.yml:20-21`):

```sh
python -m compileall -q eval datasets
python -m unittest discover -s eval -v
```

Dots' contract checks (`docs/ui/chat-stream-v1.md:19-20`), with the existing
`jsonschema==4.25.1` pin from `scripts/dataset-expansion-requirements.txt:8`:

```sh
python3 -m unittest discover -s apps/web/e2e -p 'test_chat_stream_contract.py' -v
python3 apps/web/e2e/mock_sse.py --port 8080
```

The mock server is loopback-only and has no model calls. Stop it after
verification. The scoped web package in Phase 1 PR #53 defines the following exact commands;
run from `apps/web/` once that package is merged:

```sh
npm ci
npm run typecheck
npm run lint
npm test
npm run build
```

The lint script uses compiler unused-variable/parameter checks, not ESLint.
Never invent a pass for an unavailable command. Phase 1 mock UI requires merged stream and
usage contracts; Phase 2 integration also requires REY's merged runtime.
