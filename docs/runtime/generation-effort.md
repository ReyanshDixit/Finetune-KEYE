# Optional generation effort

The existing pinned local Qwen3-4B-Instruct-2507 model is not a native thinking model. I expose bounded output/context budgets rather than claiming a different reasoning model, hidden reasoning trace, or guaranteed accuracy. The default (Auto) remains unchanged, including the existing automatic coding profile.

| Request field | Context window | Output ceiling | Behavior |
|---|---:|---:|---|
| No effort field (Auto) | 2,048 normally; 4,096 for eligible long coding | 384 normally; 1,024 for eligible long coding | Existing behavior and cache rules |
| `"effort":"low"` | 2,048 | 256 | Shorter generation budget, including for code |
| `"effort":"medium"` | 4,096 | 512 | Extended local profile with larger history candidate set |
| `"effort":"high"` | 4,096 | 1,024 | Extended local profile with the largest answer budget |

Output budgets are ceilings, not token targets; actual model stop events may end sooner. Medium and High share the extended context window, but High reserves more of it for output. Lower budgets may truncate long programs. Longer output does not prove more accurate reasoning. No model weights, pinned digest, default settings, release gates, inference admission, security guard or threshold change.

`GET /healthz` advertises `effort_levels`, an array of available explicit levels. It is configuration capability, not real-time model readiness or a performance guarantee. The exact pinned loopback model and no custom CPU profile are required. Medium and High additionally require the verified launcher and its native context and RAM checks (see [the extended local coding profile](long-code-profile.md)). Other deployments may report only Low or no options.

Send the optional enum on `POST /v1/chat/stream`, for example:

```json
{"messages":[{"role":"user","content":"Explain a bounded worker pool."}],"effort":"high","retrieval":false}
```

Explicit effort is rejected with an explicit output/context budget, image or document attachment, unsupported host or invalid value. Auto is represented by omitting the field. All existing prompt guards, source verification and runtime routes remain active; deterministic safety or verified local answers need no unnecessary model generation. Every model request keeps native thinking disabled, and the runtime continues rejecting unexpected reasoning output. Explicit effort requests do not read or populate the automatic response cache. Medium and High use the existing capped, pinned numeric-loopback transport, including its 300-second total deadline and token/byte/frame checks. Low uses the existing ordinary local transport.

Verify with:

```sh
python3 -m unittest discover -s tests -p 'test_generation_effort.py' -v
python3 -m unittest discover -s tests -p 'test_long_code_profile.py' -v
```

The tests inspect the actual outgoing Ollama options on the streaming entry point, completion-path isolation, unsupported configurations, validation, and guard precedence using controlled fixtures. Live per-tier accuracy and timing must be measured separately on the actual local model; no fixture timings or scores establish performance.
