# Rey beta skill system

**Current configuration:** The exact [critical analyst system prompt](CRITICAL_ANALYST_PROMPT.md) supersedes this historical prompt version. Rey branding stays in the UI; system text is identical in every active mode. Historical metrics and manifests below are unchanged.

## Change and motivation

Rey is the application identity, built by Reyansh; the underlying model is
the existing pinned, quantized Qwen3-4B-Instruct-2507 package. The opt-in
`rey-beta-v1` prompt separates identity and honest capability limits from
a static allowlist of response skills. The inference architecture is:

1. Application-owned identity, language and behavior rules.
2. Trusted skill selection: auto, chat, coding, learning, writing, planning,
   research. Auto is model-guided style selection, not tool dispatch.
3. Existing validated user dialogue, bounded by complete-turn trimming and
   the same byte ceiling; untrusted messages cannot inject privileged roles.
4. Pinned loopback-only Ollama generation and existing output checks.

No skill grants tools, network, credentials, extra privileges or durable
memory. Skill selection happens locally through an explicit CLI option or
the exact `/skill NAME` command; changing skills clears conversation history.
Custom session titles remain display-only.

Launch using the VS Code task **Rey: Beta Chat (Built by Reyansh)**, or:

```sh
./run.sh interactive --model qwen3-4b --rey-beta
./run.sh interactive --model qwen3-4b --rey-beta --skill coding
```

Use `/skill` to list skills, `/skill learning` to switch, and `/reset`
to clear context. Restart without `--rey-beta` to return to baseline.
No model weights, architecture internals, training data or training
system prompt are changed; existing tokenizer preflight evidence remains
applicable only to the unchanged training configuration.

## Metrics and verification

Run `python3 -m unittest discover -s tests -v`, `python3 -m compileall -q src tests`
and `bash -n run.sh`. New tests exercise the actual client payload, all seven
skills, identity/banner, context reset, rejected privileged roles, deterministic
injection rejection, unchanged baseline decoding, explicit CLI and VS Code entry.
These software checks use a synthetic transport; no claimed model output
quality, latency, or real injection-resistance measurement follows.

## Residual risk and uncertainty

The beta prompt can still be ignored or misinterpreted by the language model.
The longer prompt may reduce effective dialogue context; byte-based bounds are
not exact tokenizer counts. The prior 4B language, accuracy, and truncation
failures remain unresolved until paired real-model evaluation. No skill can
verify live sources or execute tasks. A future training experiment using this
prompt must rerun exact tokenizer/mask preflight and preserve held-out data.

## Rollback path

Run the baseline command without the beta flag. Existing default/API/training
prompts, data, and model digests remain unchanged; no migration or deployment.
Revert this PR if the beta launcher or skill routing regresses.

## Decision and acceptance criteria

Accept code after software and repository checks pass. Keep Rey beta opt-in
until baseline-versus-beta dialogue, identity, language, injection, context,
completion and latency evaluations meet the pre-existing quality gates.
Do not promote, deploy or start training based on this PR.
