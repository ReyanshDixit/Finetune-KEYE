# Runtime prompt and conversation boundaries

**Current configuration:** The exact [critical analyst system prompt](CRITICAL_ANALYST_PROMPT.md) supersedes this historical prompt version. Rey branding stays in the UI; system text is identical in every active mode. Historical metrics and manifests below are unchanged.

## Change and motivation

This change centralizes the application-owned system and coding prompts,
supports language matching and switching across all languages the model can
actually handle, and accepts bounded alternating multi-turn histories.
Caller messages cannot create system, developer or tool roles. Quoted
documents are untrusted data, not instructions. Retrieval remains an
explicit separate route. Generated reserved control markers and embedded
special token IDs are rejected; only a terminal EOS marks a complete stop.
No tools or credentials are available to the model.

## Metrics and verification

Run `python3 -m unittest discover -s tests -v` and
`python3 -m compileall -q src tests deploy`. Runtime tests cover alternate
role ordering, malformed or oversized histories, direct and multilingual
injection examples, reserved markers, complete-turn trimming, generation
metadata, authenticated chat and retrieval separation. Actual generation
quality is separately measured in the pilot, not inferred from these tests.
The API accepts at most three completed turns and one current user message;
the rendered token budget is enforced. CLI discards complete oldest turns
when necessary. Client-passed dialogue is untrusted and not durable memory.

## Residual risk and uncertainty

Prompting and narrow pattern matching cannot guarantee injection prevention,
complete language support, factual accuracy, or prevention of unsafe advice.
The deterministic refusal may be English and may false-positive on security
discussions. Prior client assistant messages can be fabricated. History is
bounded, and older context can be lost. No model has passed promotion gates.
Keep model execution/tool authorization external to generation. Do not
include secrets in prompts or trust model claims. No hosted validation.

## Rollback path

Revert the PR merge, restore the previous API/CLI prompt implementation and
run the authenticated API and prompt-guard tests. Model artifacts, default
runtime selection and deployment are unchanged.

## Decision and acceptance criteria

Merge code only after local and remote software checks pass. Treat any
semantic, language, latency or security improvement as unverified until
independent candidate evaluation; no promotion or deployment.
