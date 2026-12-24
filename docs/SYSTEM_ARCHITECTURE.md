# System architecture

The first-run pipeline validates the data and pinned inputs, trains an adapter and classifier baselines, evaluates them, and loads the adapter for a local API.

```
Original inputs (JSONL)       Public pinned model + CPU wheel
          |                              |
          v                              v
 clean / validate                verify upstream hashes
          |                              |
  +-------+--------+                     |
  |       |        |                     v
 train validation test+golden       frozen Transformer
  |       |        |                     |
  |       |        +---------------------+--- compare base/tuned
  |       +--------------------------+   |
  +----------------------> LoRA SFT -+---+--> safetensors adapter
  |                                          |
  +--> CNN + GRU classifiers                 |  verified load
         |                                   v
      report                         local auth HTTP API
         |                               /healthz
         |                         /v1/chat/completions
         +----------------------------> measured reports
```

## Components and boundaries

| Component | Inputs | Outputs | Executable |
|---|---|---|---|
| Data preparation | Original synthetic prompts/answers | Normalized splits, manifest | src/prepare.py |
| Supply-chain retrieval | Pinned HF revision, official PyTorch wheel | Verified local files | src/fetch.py, src/fetch_torch.py |
| Generative training | Clean training records, frozen base | LoRA safetensors, metrics | src/train.py |
| Evaluation | Original holdout / candidate golden | Base/tuned outputs, checks | src/evaluate.py |
| Other neural architectures | Train-only vocabulary, categories | CNN and GRU weights, metrics | src/baselines.py |
| Resource benchmark | Same five prompts per variant | Latency, token rate, peak RSS | src/benchmark.py |
| Serving | Verified adapter/base, bearer key in environment | Bounded local JSON responses | src/api.py |
| Verification | Data and API unit/integration tests, actual adapter | Test status and smoke evidence | tests/, scripts/smoke-api.sh |

## Security and operational boundaries

- No user data or credentials are used in training; source splits and expected outputs are committed, caches are not.
- For download, HTTPS, pinned revision and upstream artifact hashes are checked. The Docker base is pinned to a digest. The PyTorch wheel is checked against its official package index digest. Transitive environment versions are recorded.
- Training, classifier training, evaluation and benchmarks run inside CPU/memory-limited non-root containers with network disabled and no host-home mount.
- Inference serves only on a host-loopback port and is token-authenticated with a bounded body/prompt/output and one active generation, no command execution and no body/secret logging. Serving uses bridge networking for host access. It is an experimental HTTP interface, not hardened public infrastructure.
- Never claim loss improvement is equivalent to accuracy. Report held-out outputs, heuristic metrics, actual test pass/fail and resource measurements independently.
- Actual API smoke starts only a short-lived local container, checks health, wrong-key rejection and real generation, then stops that container. See [API instructions](API.md).
