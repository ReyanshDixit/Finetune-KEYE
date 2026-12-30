# Context token counting

## Change and motivation

The existing whitespace token estimator used a regular-expression match list for every count. Context assembly invokes it repeatedly during sentence-aligned compression and hard-budget enforcement. The replacement uses the standard string split operation with the same whitespace semantics. This is still a whitespace estimator, not the model tokenizer. No model, context window, output limit, gate, cache, or retrieval policy changes.

## Metrics and verification

Baseline: `84f57daa43ae61b0670995dbc847a076287ebaee`. Measured before deployment on an Intel Mac with Python 3.14.7. All data below are synthetic; no model inference or network requests were made.

| Measurement | Regex baseline | String split |
|---|---:|---:|
| 32 tokens, median count kernel | 8.207 µs | 1.898 µs |
| 512 tokens, median count kernel | 126.570 µs | 27.762 µs |
| 4,096 tokens, median count kernel | 1,019.042 µs | 205.261 µs |
| 16,000 tokens, median count kernel | 4,067.368 µs | 841.145 µs |
| Four-K context assembly, median | 774.267 ms | 200.669 ms |
| Four-K context assembly, 36 runs total | 27,896.315 ms | 7,260.029 ms |

The context-assembly median fell by 74.08% (573.598 ms) on this deliberately pressure-heavy synthetic fixture. All assembled context fields matched (3,006 estimated tokens out of 3,008 hard budget; 255 reduction decisions; 2 turns dropped). This does not measure live first-token latency, decode speed, throughput, or the release CPU gate. Actual application latency may differ significantly; model inference remains the major cost.

The first four rows time the matching/splitting kernels directly (150 iterations × 5 repeat groups, median group duration divided by 150); they omit the unchanged type and blank-text checks. Reproduce with:

```python
import re
import statistics
import timeit

findall = re.compile(r"\S+").findall
for count in (32, 512, 4096, 16000):
    sample = " ".join(f"token{i}" for i in range(count))
    old = timeit.repeat(lambda: len(findall(sample)), number=150, repeat=5)
    new = timeit.repeat(lambda: len(str.split(sample)), number=150, repeat=5)
    print(count, statistics.median(old) / 150, statistics.median(new) / 150)
```

Context assembly reproduction from the repository root (CPython, no dependencies):

```python
import logging
import re
import statistics
import sys
import time
from unittest.mock import patch

sys.path.insert(0, "packages")
from context.builder import ContextBuilder
from context.tokens import count_tokens

pattern = re.compile(r"\S+")

def baseline(text):
    if text is None:
        return 0
    if not isinstance(text, str):
        raise TypeError("token text must be a string")
    if not text.strip():
        return 0
    return len(pattern.findall(text))

builder = ContextBuilder(last_n_turns=6, retrieval_token_cap=256,
                         logger=logging.Logger("context-bench", level=logging.CRITICAL))
args = dict(
    system_prompt=" ".join(f"Systems policy {i}." for i in range(70)),
    current_user="Which synthetic item is available?",
    history=[{"role": "user" if i % 2 == 0 else "assistant",
              "content": " ".join(f"Example {i} synthetic item {j} is available."
                                  for j in range(100))} for i in range(20)],
    summary="Previous examples discuss synthetic items.",
    snippets=[{"id": str(i), "score": 1 / (i + 1),
               "text": " ".join(f"Synthetic item {i}.{j} is available."
                                for j in range(100))} for i in range(4)],
    query="synthetic item", model_context_window=4096,
    max_output_tokens=1024, safety_margin=64,
)
actual = builder.build(**args)
with patch("context.builder.count_tokens", baseline), patch("context.compress.count_tokens", baseline):
    assert vars(builder.build(**args)) == vars(actual)
results = {"regex": [], "split": []}
for name in ("regex", "split", "split", "regex", "regex", "split"):
    counter = baseline if name == "regex" else count_tokens
    with patch("context.builder.count_tokens", counter), patch("context.compress.count_tokens", counter):
        for _ in range(12):
            start = time.perf_counter_ns()
            builder.build(**args)
            results[name].append((time.perf_counter_ns() - start) / 1e6)
for name, values in results.items():
    print(name, len(values), statistics.median(values), sum(values))
print("median reduction", 100 * (1 - statistics.median(results["split"]) /
                                 statistics.median(results["regex"])))
```

Checks:

- `python3 -B -m unittest discover -s tests -p test_context_token_count.py -v`: 3 passed, exit 0. Includes all 1,114,112 Unicode codepoints, multilingual mixed text, type failures, and differential 2K/4K/8K assembled results.
- `python3 -B -m unittest discover -s tests -p test_runtime_core.py -v`: 14 passed, exit 0.
- `python3 -B -m unittest discover -s tests -p test_phase2_verification.py -v`: 7 passed, exit 0.
- `python3 -B -m unittest discover -s tests -v`: 830 tests run, OK (3 skipped), exit 0; 69.270 s.
- `python3 -m compileall -q src tests deploy scripts packages/context`: exit 0.
- `bash -n run.sh && bash -n scripts/smoke-api.sh`: exit 0.
- `python3 -B -m unittest discover -s eval -q`: 104 passed, exit 0; 2.827 s. The deliberate invalid-transcript fixture emits rejected-field diagnostics as expected.
- `git diff --check`: exit 0.

## Residual risk and uncertainty

This is one bounded local measurement under synthetic budget pressure. It does not establish improvement for short chats or model generation; no production runtime was changed or benchmarked. The exhaustive whitespace test checks the installed interpreter and runs in the normal test suite.

## Rollback path

Revert the token counting change. No migration or stored-data change is required.

## Decision and acceptance criteria

Approve this as a context-preparation optimization only when the independent checks pass. Preserve the complete existing ContextResult and the fail-closed pinned content overflow checks. Do not use these measurements as release latency evidence.
