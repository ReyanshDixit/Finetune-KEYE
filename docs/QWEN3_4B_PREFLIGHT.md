# Qwen3-4B multilingual context-budget diagnostic

## Change and motivation

The initial 768-token budget was pre-registered with at least 85% retention in
**every** represented training and validation language. The purpose of this
CPU-only diagnostic is to determine whether the exact pinned tokenizer and
shared system prompt meet that gate on the new multilingual data, before GPU
optimization. The failed 768-token experiment remains recorded; larger token
budgets are a separate controlled diagnostic, not a retroactive change to the
original criterion. Only context budget changes. Model weights are never loaded.

The exact model revision is `cdbee75f17c01a7cc42f958dc650907174af0554`
(`Qwen/Qwen3-4B-Instruct-2507`); its five official tokenizer files are verified
against pinned model repository fingerprints. The final dataset is 24,996 train,
693 validation and 693 separately held-out records, with 71 language labels per
split. Train SHA-256 is
`d6c9de5bc4ffea90e2576458f898613dfc73c306df0b03df6a6f6cf26fa16782`.
Full split checksums are in the JSON report. The holdout split is checked for
integrity but not tokenized or scored.

## Metrics and verification

With the exact pinned fast tokenizer and production system prompt, all train
rows reached the original preflight retention check without unexpected
template or special-token errors. That invocation returned:

```text
ValueError: Excessive token-budget exclusions: train
```

The subsequent 9.758-second batched length-only diagnostic rendered the pinned
chat template, including system prompt and all messages, without truncation.
The following are **length retention**, not training or model-quality metrics:

| Maximum tokens | Train retained (of 24,996) | Validation retained (of 693) | Every language at least 85% |
| --- | ---: | ---: | --- |
| 768 | 24,197 | 678 | FAIL |
| 1,024 | 24,782 | 691 | PASS |
| 1,536 | 24,994 | 693 | PASS |
| 2,048 | 24,996 | 693 | PASS |

Failing labels at 768: train Telugu 434/601, Gujarati 350/601, Punjabi 453/601,
Sinhala 507/600. Validation Telugu 8/11, Gujarati 5/10, Burmese 8/10,
Punjabi 8/10. Aggregate retention alone would conceal these failures.
The minimum **tested** passing budget is 1,024; that does not establish the
mathematical minimum or GPU fit. At 1,024, both splits meet the same 85% threshold
for all 71 labels; 214 train rows and two validation rows exceed the limit.

The exact length-only procedure used a batch of 128 message histories, each
prefixed with the shared system prompt:

```python
from train_qwen3_4b import START, END, read_splits, verify_files, TOKENIZER_FILES
from prompt_system import SYSTEM_PROMPT
from transformers import AutoTokenizer

# 'snapshot' is the pinned local tokenizer-only download; 'data' is the
# final generated dataset directory. Both are pathlib.Path objects.
verify_files(snapshot, TOKENIZER_FILES)
tok = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False,
                                    local_files_only=True, use_fast=True)
rows, hashes = read_splits(data)
for split in ("train", "validation"):
    for start in range(0, len(rows[split]), 128):
        batch = rows[split][start:start + 128]
        formatted = [
            "".join(f"{START}{m['role']}\n{m['content']}{END}\n"
                    for m in [{"role": "system", "content": SYSTEM_PROMPT},
                              *row["messages"]])
            for row in batch
        ]
        lengths = tok(formatted, add_special_tokens=False,
                      return_length=True, truncation=False)["length"]
        # Count retained lengths at each fixed context by row["language"].
```

See `reports/qwen3-4b-token-budget-diagnostic.json` for recorded counts.
The initial real tokenizer smoke separately verified assistant-only masking
with exact decoded assistant answers plus EOS across Hindi, Tamil, Arabic,
Korean, French and Hinglish. The subsequent **exact assistant-mask corpus preflight passed at 1,024**
in 105.910 seconds. Every train and validation label passed the unchanged 85%
gate. Train accepted 24,782; excluded bn 1, gu 64, ml 16, my 2, pa 51, si 18,
te 62. Validation accepted 691; pa 1 and si 1 excluded. The 2,048 selected
training rows cover all 71 labels and 67 curated multi-turn dialogs, with
204,838 supervised tokens and max sequence length 1,012. The selected group
digest is
`a1d02d683eaac4c46c4b908e39a576f3432115e91c72fc62ec7d5c3d16410e2d`.
The shared system prompt SHA-256 is
`5f346e603ef08eccc62a7afa9805b9960952a1a4e1b0efbe03f8353d4a7159b8`.
The JSON report includes exact retained/total/selected counts by language,
tokenizer object SHA-256 values and validation statistics. No claim about
semantic fluency follows from token lengths or masks.

### Optional OASST1 multi-turn extension

The expanded source dataset separately passed manifest and split isolation
checks (25,216 train / 736 validation / 737 holdout). Every base split was
verified as the byte-identical prefix of the corresponding expanded split,
so the original exact-mask preflight remains valid. In 1.920 seconds,
incremental exact-mask checking of all appended train (220) and validation
(43) dialogs at 1,024 accepted every path: max sequence 700 and 708, with
45,757 and 8,893 supervised tokens respectively. The 44 new holdout dialogues
were integrity-checked only, not tokenized. Combined retention therefore is
25,002/25,216 train and 734/736 validation, with all labels still >=85%.
The combined pilot's deterministic sampling and actual training were not run;
the base pilot sampling evidence is not a claim about the expanded pilot.
The JSON report preserves both distinct dataset fingerprints, the exact
incremental language counts, and combined retention computed from unchanged
prefix plus validated appended rows.

## Residual risk and uncertainty

The diagnostic ran on the Mac's existing CPU container with no CUDA or model
weights. A 1,024-token NF4/LoRA run on a 14+ GiB GPU could still exceed available
memory or free-provider quotas; test bounded GPU memory before actual training.
Language-level retention does not ensure balanced semantic quality, and the
longest rows may contain important instruction types. Original and optional
imported dialogue corpora must be checked as distinct data versions. No
training, generation, GPU fit, production-readiness or universal-language
quality claim is supported by this result.

## Rollback path

The earlier 768-token plan is retained as failed experimental evidence.
No adapter, model registry, runtime setting or deployment was changed. Restore
the previous code via a reviewed revert PR if needed; no operational rollback
is applicable. Preserve all model and data fingerprints for comparison.

## Decision and acceptance criteria

768-token preflight: **FAIL**. 1,024-token length-only diagnostic and
exact corpus mask preflight: **PASS** against the unchanged retention criterion.
Change the default experiment context to 1,024 as a separate documented
decision, after preserving the original failure. GPU execution remains blocked
until a compatible free accelerator is available and verified; do not assume
memory fit from successful CPU tokenization. Quality and release gates remain **NOT RUN /
NOT PROMOTED**. No private data was uploaded and no paid compute was used.
