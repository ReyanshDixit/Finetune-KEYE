# Runtime

The streaming runtime serves loopback HTTP for health, adapter status, aggregate metrics, and `POST /v1/chat/stream`. The default process uses the offline fake model. It does not open provider sockets.

## Run locally

From the repository root:

```bash
python3 -m api
```

That starts `api/server.py` on `http://127.0.0.1:8091`. Useful routes:

| Route | Purpose |
| --- | --- |
| `GET /healthz` | Liveness. Fake-model mode returns `{"status":"ok","mode":"fake"}`. |
| `GET /v1/models` | Public Model One identity plus the reserved `model-two` placeholder. |
| `GET /v1/adapters` | Read-only adapter id, checksum, and approval status. |
| `GET /v1/metrics` | Aggregate counts only. |
| `POST /v1/chat/stream` | Contracted SSE chat stream. |

`src/api.py` is a separate authenticated completions service. It is not this streaming runtime.

## Fake-model mode

Fake-model mode is the default. `api/server.py` builds `Runtime(..., fake_mode=True)` and loads the checksum-verified fixture adapter `runtime-default`. No extra flag is required.

```bash
python3 -m api
curl -s http://127.0.0.1:8091/healthz
```

A chat request looks like:

```bash
curl -sN http://127.0.0.1:8091/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a cache hit in one sentence."}],"max_output_tokens":16}'
```

## Benchmark

```bash
python3 scripts/runtime_benchmark.py
python3 scripts/model_one_benchmark.py
```

The script runs the offline fake model, checks the 55-turn hard budget, and writes `reports/runtime-benchmark.json`. Token counts use the runtime whitespace splitter.

## Adapter promotion

`AdapterRegistry.hot_swap_from_manifest` reads a promotion manifest and refuses the swap when the file is missing or malformed, a checksum does not match, or `approval_status` is not `"approved"`. A refusal keeps the previous adapter and logs `adapter_promotion_refused` with a structured reason. The runtime default adapter is never changed by a swap.

The eval release gate currently writes a decision object with `decision`, `promotion_mode: "manual"`, and an optional `adapter_manifest` path. It does not write `approval_status: "approved"`. The runtime therefore still requires an explicit approved status before it will hot-swap.

## Environment variables

`rg` over `api/` and `services/orchestrator/` finds no `os.environ` or `getenv` reads. The streaming runtime needs no environment variables.

Safe defaults baked into the process:

| Setting | Default |
| --- | --- |
| Bind host | `127.0.0.1` |
| Bind port | `8091` |
| Model mode | fake / offline |
| Default adapter | `runtime-default` |
| Context window | `512` |
| Max output tokens | `32` |
| Safety margin | `16` |

Do not put API keys, bearer tokens, or other secrets in this process environment for the streaming runtime. It does not read them.
