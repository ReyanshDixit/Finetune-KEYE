# Localized lookup intent

## Baseline

At `58004c052db80a5d666d4bc43f264acd4a651982`, the frozen v1 report recorded two missed localized current-information queries, one local algorithm instruction over-triggering web lookup, and one uncertain-entity probe. I preserved the original v1 fixture and report byte-for-byte. The evaluator now pins both the historical v1 checksum and a new v2 fixture checksum.

The corrected v2 fixture retains the 28 original cases and adds 20 focused cases. All 48 cases ran through the synthetic offline stream evaluator: the original baseline matched 38 observations, the initially held candidate matched 44, and the corrected candidate matched all 48. The initial Spanish free-form location pattern was rejected because it accepted a synthetic private address and appended translation instruction. I replaced it with a finite city allowlist and added negative cases before re-running both baselines. No external search or model calls occurred.

## Targeted change

I changed only the routing planner in `packages/tools/planner.py`:

- Anchored Roman Hinglish current-price questions with a small public commodity vocabulary (petrol, diesel, gold, silver, sona, chandi) and an explicit price-question form.
- Anchored Spanish direct weather questions of the form `¿Qué tiempo hace en …?` with the entire location limited to exactly one of Madrid, Sevilla, Barcelona, Valencia, Bilbao, Málaga, Bogotá, Lima, Buenos Aires, or Ciudad de México. Arbitrary locations, addresses, digits, punctuation within the location and appended translation clauses are excluded. Other cities require explicit lookup; this finite allowlist deliberately does not claim general Spanish coverage.
- Bare imperative searches of an array/list/tree/graph/string with a named binary, linear, depth-first or breadth-first search operation are treated as local unless an explicit web cue, existing factual/freshness cue or forced retrieval applies.

This does not implement general multilingual routing or estimate a model's knowledge. Existing private-query detection, provider opt-in, explicit `retrieval: false`, source validation, query sanitation and context handling are unchanged. No edits to `src/web_search.py`, `src/search_providers.py`, `src/privacy.py`, `services/orchestrator/runtime.py`, model defaults or release/eval/security thresholds.

## Frozen v2 comparison

Fixture: `tests/fixtures/retrieval-routing-v2.json`, SHA-256 `8f09b470c9a9f765c302ef3dab46f9b7a140f78904b1fd7188176157c1b16832`.

| Case group | Before | After |
| --- | --- | --- |
| Original missed Hinglish price and Spanish weather | Local | Synthetic source attached |
| Original algorithm over-trigger | Synthetic source attached | Local |
| New localized price/weather forms | Local | Synthetic source attached |
| Localized explicit no-search | Local model stub | Unavailable, zero gateway/model calls |
| Localized provider disabled | Local model stub | Unavailable, zero provider/model calls |
| Explicitly forced Spanish current query with synthetic private contact | Privacy rejection | Privacy rejection, zero gateway/model calls |
| Localized supplied context | Local model stub | Synthetic source attached; only public query passed to gateway |
| New linear-search algorithm instruction | Synthetic source attached | Local |
| Uncertain organization probe | Local | Local; known limitation |
| Spanish private address, unforced contact and translation suffix | Local; held candidate incorrectly planned search | Local, zero gateway calls |
| Hinglish price-question private/translation suffix | Local | Local, zero gateway calls |
| Public Spanish city outside allowlist | Local | Local; intentional coverage limitation |

The corrected v2 evaluator matched all 48 observations: 46 supported expectations and two limitations (uncertain entity and unlisted public city), not policy or quality passes. It measured 23 gateway invocations and 35 model-stub invocations; actual provider, model, DNS and socket calls were zero. Source attachment occurred in 18 cases, local response in 17, unavailable in nine, privacy error in four. Quoted/embedded/weather-translation and Hinglish private/translation suffix cases stayed local. The synthetic private home address and unforced contact stayed local without entering the gateway; forced contact requests still hit existing rejection checks. This is a routing protection, not a claim that the general private-data detector recognizes every address. The client-snippet contact fixture never entered the gateway query.

A broad uncertainty-triggered retrieval policy remains separate: this does not infer knowledge from confidence, prove factual correctness or distinguish every ambiguous prompt. No actual provider availability, model quality, multilingual coverage, production performance or deployment claim follows from the synthetic matrix. Revert this scoped planner/test/report change to restore baseline behavior.

## Verification

| Command | Observed |
| --- | --- |
| Original baseline v2 evaluator before edit | 38/48 observations matched; exit 1 |
| Held candidate before city allowlist correction | 44/48 observations matched; exit 1 |
| `python3 -B tests/test_retrieval_routing_matrix.py` | 48/48 observations matched, including 46 supported cases and two limitations; exit 0 |
| `python3 -B -m unittest discover -s tests -p test_retrieval_routing_matrix.py -v` | exit 0 |
| `python3 -B -m unittest discover -s tests -v` | 578 total, 575 passed, 3 skipped; exit 0 |
| `python3 -B -m unittest discover -s eval -v` | 104 passed; exit 0 |
| `python3 -m compileall -q src tests deploy scripts packages/tools` | exit 0 |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | exit 0 |
| `git diff --check` | exit 0 |
| Protected provider/privacy/runtime and v1 evidence diff against `58004c0` | exit 0 |
