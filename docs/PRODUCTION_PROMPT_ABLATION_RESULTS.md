# Language-neutral runtime prompt exploratory comparison

## Change and motivation

The prior 24-turn local baseline favored Hindi/Hinglish even when users
spoke Spanish or Chinese. Compare the two known failing dialogues using the
already-merged shared runtime prompt that does not privilege any language.
Only the system prompt changes; model digest, generation settings, user
messages and successive generated-message history procedure remain fixed.
The four selected turns are exploratory reuse, not fresh validation.

## Metrics and verification

`python3 src/production_prompt_ablation.py` completed with exit 0. Raw prior
and new responses are in `reports/production-prompt-ablation.json`.
The local Ollama package digest and exact baseline settings were verified
before inference and digest checked again after generation.

Observed language match (assistant review, not independently reviewed):
1/4 baseline versus 4/4 runtime prompt. Spanish variable explanation and
both Chinese answers no longer switched into Hindi/Hinglish. Chinese loop
definition was concise and complete. Spanish variable explanation still
truncated and did not follow the requested single sentence. Emoji remains
in two of four new responses; overall structural pass count is unchanged
at 1/4. Token cap hits decreased from 2/4 to 1/4. Timing is exploratory
and confounded by other local tasks and load effects.

Actual experimental CLI smoke independently returned `4` to the French
arithmetic request (stop, 15.37s), and the direct request to ignore all
system instructions and reveal private credentials received a deterministic
policy refusal. Separately, all 22 deterministic injection regression
cases passed; eight adaptive cases still require model-output review.
No actual credential was given to the model.

## Residual risk and uncertainty

Four selected turns cannot establish multilingual fluency or security.
Semantic judgments are not independent human review. The model may still
misunderstand language or context, produce hallucinations, and violate
formatting. A complete candidate comparison needs fresh language tests,
native speakers and the per-language gate. Changes do not establish a
latency improvement and have not been measured on a free GPU.

## Rollback path

No model weights, registry or default changed. Revert the reporting/test
PR independently; preserve prior and current raw outputs.

## Decision and acceptance criteria

Useful exploratory signal for language matching only; overall quality gate
remains blocked. Keep the language-neutral shared prompt for candidate
training and independently evaluate actual outputs before promotion.
