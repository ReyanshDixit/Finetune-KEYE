# Local endpoint latency

I run the benchmark from the repository root with Python 3.11 or newer and a Git checkout.

```bash
python3 scripts/benchmark_latency.py --mode fake
```

I get the same mode without arguments. I write aggregate results to [latency-benchmark.json](../../reports/runtime/latency-benchmark.json), replacing the previous local run. I record the checked-out commit, Python version, operating system and architecture. I use the existing fake model, two temporary loopback listeners and a random in-process bearer key. I need no external network, downloaded weights, GPU or operator credentials.

## Workloads

I send 100 different general prompts across ten topics, 100 coding prompts across ten languages and 100 mixed prompts with four workers. I start fresh servers per workload and exercise each route separately with a new HTTP connection per call. That makes 600 HTTP attempts. I disable retrieval, leave Markdown at its default and request a maximum of 64 output tokens. I include the first request. I neither prime the cache nor repeat prompts within an endpoint run.

## Reading the report

- I start a monotonic timer immediately before each POST. For `ttft_ms` I stop at the first complete `message.delta` frame, ignoring start and status frames. I still read through completion and exclude failed streams from latency percentiles.
- For `total_ms` I stop after reading the full JSON response on the completions endpoint. The two timings measure different requests and services. I do not subtract them.
- I sort successful values and select rank `ceil(p × count / 100)`. The p50 is the middle observation by this rule. At p95 at least 95% of successful requests finished that measurement within the reported time. Empty distributions use null.
- I report prompt and completion counts, output lengths in Unicode characters and completion tokens divided by total elapsed seconds per request. I use the stream usage counters and the fake model's whitespace token rule for JSON. Streaming includes assembled context. JSON counts the submitted user prompt. These rates include HTTP overhead.
- I count failures and five-second socket inactivity timeouts in the denominator for error rates. I retain HTTP status counts. I do not retry failed requests. A nonzero exit signals a workload with no successes on an endpoint or a script failure. Partial failures remain visible in the report.

## Interpretation

I measure local fixture overhead. Millisecond timings for actual models are plausible for cached fast paths and warm first tokens. I make no such claim for full generated answers. The fixture produces short replies and cannot measure 64-token CPU generation, live throughput, answer quality or production capacity.

I use [the readiness gates](../PRODUCTION_READINESS.md) as the authority. The general CPU target requires at least 100 representative requests and p95 at most five seconds for 64-token answers, with separate coding and concurrent evidence. I found no TTFT target. I keep this report separate from the promotion inputs consumed by `src/release_gate.py`.
