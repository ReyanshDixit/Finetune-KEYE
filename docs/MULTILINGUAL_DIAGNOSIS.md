# Base vs SFT root-cause diagnostic

Hypothesis: the observed Hindi/Hinglish failures may originate in base
multilingual capability, SFT adaptation, or generation/template handling,
rather than a lack of preference contrasts. Test the fixed Qwen3 base and
verified SFT adapter using identical input IDs, same fixed dialogue histories,
greedy decoding, max 64 generated tokens, 40-second boundary, four CPU threads.
No optimization or weight changes. Check tokenizer equivalence between chat
template tokenization and manual tokenization with special tokens disabled.
Record actual raw text (before presentation formatting), EOS vs token cap,
generated length, latency and tokens/sec per case. A replacement character
may indicate generation stopped mid-byte sequence, not corrupted model weights.

Acceptance: all paired probes complete, input tokenization is equivalent,
reference hash verifies, and findings clearly distinguish measured behavior
from possible explanations. No production promotion. If both fail, investigate
a stronger multilingual base or prompt strategy; if only SFT fails, investigate
data distribution and assistant-only dialogue SFT. Do not repeat DPO until
those hypotheses are resolved. Eight probes are not exhaustive.
