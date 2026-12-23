# Local capacity check, no fine-tuning

Compare the official [Qwen3 0.6B](https://ollama.com/library/qwen3:0.6b)
and [Qwen3 4B Instruct 2507 Q4](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M)
packages using the same installed local Ollama runtime. The latter is the
[Apache-2.0 Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
non-thinking instruction checkpoint. These are different parameter counts,
instruction revisions and quantized packages, so this is a practical candidate
comparison, not an isolated causal size ablation.

The diagnostic uses new synthetic conversations, explicit offline loopback
only, no redirects or proxies, no keys, no web tools, no private transcripts.
Record runtime version, local model digest, package size, first-load latency,
generation time, token count and raw answers. Fixed seed, greedy sampling,
96 generated tokens, 1024 context, four threads. Actual timing includes cold
loads separately recorded, so compare warm turns separately from cold loads.

Pre-registered exploratory gates: correct Hindi/Hinglish replies, relevant
context retention, no invented cafe menu or falsely claimed access, accurate
password-hashing advice, and manageable measured latency. No production
promotion from this small sample; future fine-tuning only if base performance
justifies the expense. No weight changes or deployment.

Rollback: no adapter or default is changed; leave new local weights unused.
