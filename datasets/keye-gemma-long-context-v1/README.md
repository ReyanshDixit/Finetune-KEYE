# Gemma long-context sample recipes

The 24 deterministic recipes (12 new training cases and 12 isolated holdout
cases) specify answerable needle retrieval and multi-document lookup at early,
middle and late positions. `training/gemma4_long_context.py prepare` expands
each to a measured token length using the exact pinned local tokenizer; it never
truncates. Synthetic values and distractors are generated separately for each
case. No private prompts, parent dataset, model files or previously frozen
holdout are included here. Recipe fixtures are not live model scores.

The expanded corpus is written to a new private directory, binds the recipe,
tokenizer and screened parent dataset manifest by hashes, retains the existing
assistant-only supervision and adds 16 deterministic, distinct replay rows
from the admitted parent training split. The parent validation split and new
holdout are never optimizer input. Do not use these holdout cases in training,
threshold selection, prompt tuning or reruns after examining model failures.

This is a small synthetic curriculum pilot, not a statistically sufficient
long-context training corpus. Independent non-synthetic holdout evaluation is
required before promotion.
