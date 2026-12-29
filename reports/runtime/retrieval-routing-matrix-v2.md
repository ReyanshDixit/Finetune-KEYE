# Localized lookup intent

## Baseline

At `58004c052db80a5d666d4bc43f264acd4a651982`, the frozen v1 report recorded two missed localized current-information queries, one local algorithm instruction over-triggering web lookup, and one uncertain-entity probe. I preserved the original v1 fixture and report byte-for-byte. The evaluator now pins both the historical v1 checksum and a new v2 fixture checksum.

The v2 fixture retains the 28 original cases and adds 13 focused cases. Before changing the planner, all 41 cases ran through the existing synthetic offline stream evaluator: 31 observations matched and 10 differed from the target. No external search or model calls occurred.

## Targeted change

I changed only the routing planner in `packages/tools/planner.py`:

- Anchored Roman Hinglish current-price questions with a small public commodity vocabulary (petrol, diesel, gold, silver, sona, chandi) and an explicit price-question form.
- Anchored Spanish direct weather questions of the form `¿Qué tiempo hace en …?`, without matching an embedded quoted translation.
- Bare imperative searches of an array/list/tree/graph/string with a named binary, linear, depth-first or breadth-first search operation are treated as local unless an explicit web cue, existing factual/freshness cue or forced retrieval applies.

This does not implement general multilingual routing or estimate a model's knowledge. Existing private-query detection, provider opt-in, explicit `retrieval: false`, source validation, query sanitation and context handling are unchanged. No edits to `src/web_search.py`, `src/search_providers.py`, `src/privacy.py`, `services/orchestrator/runtime.py`, model defaults or release/eval/security thresholds.

## Frozen v2 comparison

Fixture: `tests/fixtures/retrieval-routing-v2.json`, SHA-256 `2ef6152e78a6e10ab0a32a3127ce1a526c8b99a83c8b767ae5bae4b7fd47d757`.

| Case group | Before | After |
| --- | --- | --- |
| Original missed Hinglish price and Spanish weather | Local | Synthetic source attached |
| Original algorithm over-trigger | Synthetic source attached | Local |
| New localized price/weather forms | Local | Synthetic source attached |
| Localized explicit no-search | Local model stub | Unavailable, zero gateway/model calls |
| Localized provider disabled | Local model stub | Unavailable, zero provider/model calls |
| Spanish current query with synthetic private contact | Local model stub | Privacy rejection, zero gateway/model calls |
| Localized supplied context | Local model stub | Synthetic source attached; only public query passed to gateway |
| New linear-search algorithm instruction | Synthetic source attached | Local |
| Uncertain organization probe | Local | Local; known limitation |

The v2 evaluator matched all 41 observations: 40 supported expectations and one retained uncertain-entity limitation, not a policy or quality pass. It measured 22 gateway invocations and 28 model-stub invocations; actual provider, model, DNS and socket calls were zero. Source attachment occurred in 17 cases, local response in 11, unavailable in nine, privacy error in four. The tests cover a Spanish quoted weather translation, ordinary Spanish and Hinglish requests, explicit web override and forced algorithm lookup. Private localized Spanish/forced Hinglish cases and existing private cases made zero gateway calls. The client-snippet contact fixture never entered the gateway query.

A broad uncertainty-triggered retrieval policy remains separate: this does not infer knowledge from confidence, prove factual correctness or distinguish every ambiguous prompt. No actual provider availability, model quality, multilingual coverage, production performance or deployment claim follows from the synthetic matrix. Revert this scoped planner/test/report change to restore baseline behavior.

## Verification

| Command | Observed |
| --- | --- |
| Baseline v2 evaluator before edit | 31/41 observations matched; exit 1 |
| `python3 -B tests/test_retrieval_routing_matrix.py` | 41/41 observations matched, including 40 supported cases and one retained limitation; exit 0 |
| `python3 -B -m unittest discover -s tests -p test_retrieval_routing_matrix.py -v` | exit 0 |
| `python3 -B -m unittest discover -s tests -v` | 578 total, 575 passed, 3 skipped; exit 0 |
| `python3 -B -m unittest discover -s eval -v` | 104 passed; exit 0 |
| `python3 -m compileall -q src tests deploy scripts packages/tools` | exit 0 |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | exit 0 |
| `git diff --check` | exit 0 |
| Protected provider/privacy/runtime and v1 evidence diff against `58004c0` | exit 0 |
