# Live Python response diagnostics

I use this non-executing check to distinguish a complete coding response from an interrupted or structurally incomplete stream, even if the fragment happens to parse as Python. It reads a local JSON capture containing a list of decoded stream event objects (contract `event/data` envelopes, flat typed or legacy payloads), or an object with an `events` or `frames` list.

```sh
python3 -B eval/live_python_diagnostic.py capture.json --max-lines 199 --network-python --require-call MessageHandler
python3 -B -m unittest discover -s eval -p test_live_python_diagnostic.py -v
```

The line budget and call name are optional, task-specific checks, not release thresholds. The network option flags absent observed environment lookups, direct known synchronous HTTP calls in async functions, missing explicit positive literal HTTP timeouts, and missing observed surrounding exception handlers. These are narrow AST cues: aliases, dynamic dispatch, wrappers, nested exception handling, client-wide timeouts and dead code can obscure behavior. The flags require review, not an automatic inference of program failure. A matching call name proves only that an AST call exists.

The canonical envelope checks exact event payload fields and types against the current chat-stream and usage contracts; legacy flat payloads use partial shape checks, not schema validation. The classifier requires a normal stop, a consistent message ID, exactly one terminal event, one closed Python fence (or raw Python), and parse/compile success. It never imports or executes the candidate, loads dependencies, sends a network request, or includes raw code in the diagnostic JSON. Input size is bounded. Exit 0 means a complete static diagnostic without observed review flags; exit 1 means a structural failure, review flag, or malformed event stream; exit 2 means unreadable or oversized input.

A clean diagnostic is **not** functional correctness, independent human evidence, security verification, or promotion evidence. A dedicated reviewed network-isolated runner and task-specific synthetic fixtures are necessary before running model-generated programs. I do not change any gate, pinned model, training data or runtime default through this tool.

## Local synthetic capture

The three live requests on the existing local model all stopped normally. I reviewed the captured responses without executing their code.

| Case | Requested behavior | Observed defect | Total time |
| --- | --- | --- | ---: |
| P1 | Python interval merge, nonmutating, with three assertions | Structurally valid but sorts its input in place; returned tuples conflict with a supplied list assertion. | 31.51 s |
| P2 | Java first non-repeating Unicode code point, example | Uses a 128-slot array indexed by UTF-16 character, not general Unicode code points. Outside this Python diagnostic. | 9.80 s |
| P3 | Standard-library HTTP GET, 3-second timeout, JSON and network error handling, no live example calls | Timeout and JSON error handling are present, but the exception branch checks an incompatible exception type and rethrows network errors; no example observed. | 12.80 s |

P1 and P3 passed only the structural diagnostic. This is machine diagnostic evidence, not functional execution, human ratings or evidence of model improvement.
