# Pinned vision continuation

**BLOCKED: the complete, digest-verified Moondream model returns an empty terminal observation.** The new smoke exited 1 after 16.416 s, HTTP 503 from the existing fail-closed adapter. Ollama returned the pinned model, done=true, done_reason=stop, eval_count=1, content_length=0. No observation accepted. Evidence: [real smoke JSON](continuation-vision-moondream.json).

## Integrity, diagnosis and verification

Ollama 0.40.26; inventory contained the exact pinned tag and original registry manifest SHA-256 `55fc3abd386771e5b5d1bbcc732f3c3f4df6e9f9f08f1131f9cc27ba2d1eec5b`. Installed wrapper manifest SHA-256 `fbb434e874a32675b2900404582bfa0767bd125f6e694a19e15dcd41063d8e7f`. Every local blob matched its declared SHA-256 and byte size (exit 0).

| Blob | Bytes | Verified SHA-256 |
|---|---:|---|
| Config | 562 | ba5fbb481ada654c85475473fa862b81eb5539cecc56da57f90ef5af56798be2 |
| Model | 828661152 | e554c6b9de016673fd2c732e0342967727e9659ca5f853a4947cc96263fa602b |
| Projector | 909777984 | 4cc1cb3660d87ff56432ebeb7884ad35d67c48c7b9f6b2856f305e39c38eed8f |
| License | 11357 | c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4 |
| Template | 77 | 4b021a3b4b4a58b06921bdf163d1b61e78b74d7df434a7f735edfdc807e68377 |
| Params | 65 | 9468773bdc1f9908492a3cdaab70bf5ac0a45d2d52717e8208c0deece2765262 |
| Original registry manifest | 1010 | 55fc3abd386771e5b5d1bbcc732f3c3f4df6e9f9f08f1131f9cc27ba2d1eec5b |

The download is complete; another pull would be redundant. The adapter rejects empty output, not the PNG; this repeats the one-token normal stop documented in [prior tests](keye-vision-empty-observation.md), including earlier alternate delimiter and native generation diagnostics. There is no established corrective code change that retains all current instruction and validation rules. I stopped after this bounded fresh smoke and existing prior diagnostics rather than loosen validation, force a different template or change pinned artifacts. The exact upstream runtime/tokenizer cause remains unverified. The missing precondition is a reproducible valid observation through the pinned local Moondream transport with existing untrusted-image instructions. To close, first isolate and fix the documented provider/template compatibility issue while preserving pins and safety, then run the same command below and require visible correct red-left/blue-right output. No switch to a different model and no new dependency.

The optional Qwen vision profile previously returned the correct red-left/blue-right observation in 45.135 s ([actual recorded smoke](../production-run/vision-cycle-2.json)); it is not the Moondream fast lane and no fresh Qwen result is claimed. Vision speed remains BLOCKED at that measured time: there is no verified faster pinned route or independently validated target for vision latency, so a numeric vision-specific threshold gap cannot honestly be computed. The 5-second CPU text gate is not a vision gate. Both observations remain unverified visual content, not authentication.

## Exact reproduction

Run on the local host with installed pinned Moondream and no competing inference. The command uses a synthetic two-color PNG and the existing adapter. Exit 1 on empty or incorrect observation (observed); exit 0 only on red/blue observation.

```sh
PYTHONPATH=services python3 -B - <<'PY'
import base64, struct, zlib, time
from orchestrator.vision import LocalVision, VisionError, PINNED_DIGEST, PNG, _chunk
raw = PNG + _chunk(b'IHDR', struct.pack('>IIBBBBB',256,128,8,2,0,0,0)) + _chunk(b'IDAT',zlib.compress((b'\0'+b'\xff\0\0'*128+b'\0\0\xff'*128)*128)) + _chunk(b'IEND',b'')
start = time.monotonic()
try:
    result = LocalVision(PINNED_DIGEST).analyze({'image':base64.b64encode(raw).decode(),'question':'What color is on the left and on the right?'})
except VisionError as exc:
    print('BLOCKED', exc.status, str(exc), time.monotonic()-start)
    raise SystemExit(1)
print(result, time.monotonic()-start)
text = result['observation'].lower()
raise SystemExit(0 if 'red' in text and 'blue' in text else 1)
PY
```

The actual instrumented transport additionally recorded terminal metadata and a hashed response without storing raw provider text. The required regression coverage already exists in test_local_vision.py: 24/24 passed locally, exit 0, including invalid empty outputs and synthetic-image validation. `ollama ps` after smoke showed no loaded models (exit 0). `python3 -B src/release_gate.py` exit 1, seven unchanged blockers. No runtime default, model pin, policy, dependency, threshold, contract or private evidence changed. Report-only rollback is a revert of this commit.
