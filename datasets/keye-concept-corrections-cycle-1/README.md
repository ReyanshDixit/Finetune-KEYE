# Cycle 1 concept corrections — quarantined

I authored ten original, scenario-based correction dialogues after two concept failures in the live browser QA: a retrieval-augmented generation architecture was misclassified as a standalone model, and the machine-learning/deep-learning subset relationship was reversed. The failed evaluation prompts were not copied into this slice. The records are a candidate only, **not part of any active training split**, and `training_eligible` is false for every record. No adapter was trained, and no evaluation prompt or holdout prompt entered training.

| Concept family | Hinglish | English | Total |
| --- | ---: | ---: | ---: |
| Retrieval architecture | 4 | 1 | 5 |
| Learning hierarchy | 4 | 1 | 5 |
| Total | 8 | 2 | 10 |

## Factual review and provenance

- Patrick Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), 2020. The original paper describes combined retrieval-and-generation architectures; individual retrievers and generators can be models. The candidate wording distinguishes RAG as an approach from an individual model name without incorrectly asserting that researchers never call a composite architecture a RAG model. It does not promise accuracy from retrieval alone.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, [Deep Learning, Chapter 1: Introduction](https://www.deeplearningbook.org/contents/intro.html), 2016, including Figure 1.4. Deep learning is a class within machine learning; conventional learned methods such as linear/logistic regression and decision trees need not be deep neural networks. More training iterations alone do not make an algorithm deep learning.

I checked these references on 2026-12-30 local time. All prompts and responses are newly written synthetic scenarios with original wording, released under CC0-1.0 consistent with the existing quarantine convention. References are cited for facts; no source passage, review output, private text, raw adversarial payload, personal identifier, secret or credential is redistributed. The metadata preserves the existing `group_id`, `language`, `category`, `task_category`, `source`, `license`, `requires_search`, `retrieval_date`, `messages`, `content_hash` fields and adds explicit `concept_family`, `training_eligible: false`, `split: quarantine`. These static examples do not require runtime web search. `content_hash` uses the repository's existing canonical message-array hashing function, not a new format.

## Public-only leakage screen

Run from repository root:

```sh
python3 -B datasets/keye-concept-corrections-cycle-1/validate.py \
  --repository "$PWD" \
  --qa-prompts /path/to/local-qa-prompt-jsonl \
  --qa-scope complete \
  --output /tmp/keye-concept-public-screen.json
```

The QA file is local only, one nonempty JSON string per line, and must never be committed. A caller may declare `--qa-scope complete` only if a complete set of at least 60 distinct prompts is supplied; the report labels that declaration separately, not independent proof of completeness. Omit `--qa-prompts` only for a public-only screen. The validator enumerates tracked JSON/JSONL corpora, structured evaluation reports, corresponding public TSV dialogue/holdout files and test fixtures. It reuses `check_row`, `content_hash`, `normalize`, `contains_sensitive`, `step05_preflight.turns`, and the existing `PromptIndex` exact/digit-normalized signature and token-bigram Jaccard cutoff ≥0.8. It also rejects exact prior answers, exact repeated pairs, candidate-near duplicates, QA overlap, duplicate identities, inconsistent metadata and sensitive-content patterns. This lexical method does not prove semantic non-equivalence.

The final public screen at `2c68ff8c49f3f00fb680e6ece3dbf2b88e5d61f6` inventoried 132 tracked artifacts, of which 77 contributed prompts; 7,521 distinct normalized public prompts and 3,569 distinct normalized public answers. All ten candidates were screened and zero triggered any exact/near/pair/privacy overlap check, including against all 60 distinct prompts from the owner-declared complete cycle-one browser QA list supplied locally. A deliberately injected duplicate local QA input returned exit 1, `REJECT_OVERLAP`, with the exact-prompt check true. The complete-list scope is declared by the caller; independent proof of corpus completeness and private holdout/training bytes is **not** verified. Private inputs were deliberately neither read nor transferred. Before any admission, rerun the screen on any updated frozen QA set and the hash-verified private splits/756-row external holdout using the repository's separate private admission and review process, independently review every row, and run a separate matched evaluation. No row is admitted now.

Raw evidence: `public-screen.json`; exact candidate file SHA-256 `3bdbafeeee78f9af7b1a61791025f95cff644ac02190dbe2be745abbd352208a`, screen SHA-256 `3e5e828fd2bd7462feb60164aeb8d890447e2dabcd5a1254461026d54c15ae10`. Original plain text is contained only in `quarantine.jsonl`; no evaluation prompt bytes are included in the report. The existing canonical data, evaluation and holdout files are unchanged.
