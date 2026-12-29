## Summary

I added opt-in SearXNG snippets alongside 36 Wikipedia editions and an offline fixture. I kept Wikipedia as the default for enabled search, bounded outbound requests, attached citation metadata and kept retrieved text in the user role.

## Modified files

| Path and line | What I changed | Requirement |
| --- | --- | --- |
| `src/search_providers.py:34,59,88,118,159,185,216` | I screen queries, cache bounded results, limit misses, validate and pin destinations and normalize citations. | B1–B6 |
| `src/web_search.py:138` | I route the command through provider selection and reuse the edition client. | B1, B3 |
| `src/api.py:213,239,263,318` | I check the full query and restrict provider overrides. | B1, B2, B5 |
| `src/retrieval.py:39,170,527,551,595,619,678` | I cap existing fetches, attach source metadata and connect streaming and legacy retrieval. | B1, B4–B6 |
| `packages/tools/web_fetch.py:16,118,271` | I limit existing page reads and reject the platform address. | B4 |
| `packages/tools/web_search.py:182` | I cap existing upstream reads at 128 KiB. | B4 |
| `run.sh:38` | I forward provider settings into the service container. | B7 |
| `deploy/space/app.py:15` | I use the shared retrieval entry point. | B1 |
| `src/export_deployment.py:45` | I include the provider module in exports. | B1 |
| `tests/test_export_deployment.py:16` | I check exported files. | B8 |
| `tests/test_api.py:104` | I check that offline mode rejects network overrides. | B8 |
| `tests/test_search_providers.py:39–168` | I cover selection, pinned transport, limits, secrets, citations, caching and role boundaries offline. | B8 |
| `README.md:221,257–259,408` | I show the fixture and configuration. | B7 |
| `docs/WEB_SEARCH.md:3,10` | I document activation, destination checks, privacy and fixed limits. | B7 |
| `docs/API.md:41` | I describe the additive response fields and provider selection. | B7 |
| `reports/audit/step-03-change-note.md:1` | I record the scope and evidence. | B1–B8, C1 |

## Unchanged files

| Path | Why I left it untouched |
| --- | --- |
| `src/prompt_system.py`, `src/prompts/keye_system_v1.md` | I preserved prompt assembly and persona. |
| `data/`, `datasets/`, `training/` | I kept search results out of training. |
| `eval/thresholds.yaml` | I preserved evaluation thresholds. |
| `eval/release_gate.py`, `src/release_gate.py`, `.github/workflows/eval-gate.yml` | I preserved promotion rules. |
| `contracts/chat-stream.schema.json` | I kept the stream contract unchanged. |
| `apps/web/` | I ran frontend checks without UI edits. |

## Scope compliance check

I compared the changed paths with `42b55f90f1c24f2f6860777d9c7d3a49ccba8ccf` using `git diff --name-only`. I found no changes outside search, its deployment wiring, tests and documentation. I preserved authentication and existing request limits.

At that baseline, I found opt-in Wikipedia defaults in `src/api.py:250,311–314` and the edition client in `src/web_search.py:15–42,102–135`. The explicit web route already queried Wiby and Marginalia (`src/retrieval.py:404–424,514–571`). I found a streaming provider registry without SearXNG in `packages/tools/web_search.py:294–306,411–451`. The flags in `config/models.yaml:15,25` describe capability. I reused the existing page readers and added no page fetching to SearXNG.

## Remaining risks and follow-ups for Step 4

I verified mocked DNS and transport, synthetic citations and message roles offline. I did not measure live availability, ranking or model resistance to hostile evidence. I would review the chosen upstream's logging policy and JSON support before enabling it. Plain HTTP exposes queries, filtering can miss sensitive content, and process-local limits do not coordinate across workers.
