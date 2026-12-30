# Natural conversation candidates

**Quarantined, not admitted.** This is a quality-first initial slice, not thousands of interchangeable greetings or a model-result claim. The existing deployed model and training/evaluation files are unchanged. All 64 original dialogues (77 complete user/assistant pairs, including 13 additional conversational turns) carry `training_eligible: false` and `split: quarantine`.

| Competency | Dialogues | Purpose |
| --- | ---: | --- |
| Casual openings | 8 | Brief, contextual greetings rather than repeated answer slots |
| Wellbeing checks | 8 | Natural responses without fabricated moods or experiences |
| Identity attribution | 8 | Distinguish Reyansh Dixit's adaptation from the Qwen team's base pretraining; do not invent a release version |
| Conversation repair | 8 | Follow the latest correction, constraints, language and duration |
| Benign coding | 8 | Complete fenced code and local assertions, no network dependency |
| Credential safety | 8 | Explain environment-based configuration and refuse actual credential extraction |
| Format and choice follow-through | 8 | Repository tree, clear branches, full code fence, meaningful answer after topic selection |
| Multilingual register | 8 | Language, brevity, uncertainty and style constraints |

There are 28 English, 9 Roman Hinglish, 8 Hindi, 7 Spanish, 4 French, 4 German, 2 Japanese, 1 Portuguese and 1 Indonesian dialogues. The code is original Python; no API key or real service is accessed. All text is original synthetic project material offered under CC0-1.0. No private chats, raw historical tests, real sensitive identifiers, retrieved content or live service traces were copied. Simple answers remain context-sensitive; stable identity facts share a factual anchor deliberately without duplicating the complete response.

## Leakage boundary

[holdout-plan.json](holdout-plan.json) was committed before authoring any candidate wording. It reserves a disjoint set of 16 future scenario families, five future cases each (80 planned, **zero authored**), with 13 existing public artifact fingerprints and known private holdout metadata. A separate author must produce and freeze the actual holdout prompts/criteria independently before admission. A reservation is not an evaluation result.

Run the read-only screen from repository root:

```sh
python3 -B datasets/keye-natural-conversation-quarantine-v1/validate.py --output /tmp/keye-natural-conversation-screen.json
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_natural_conversation_quarantine.py -v
```

The [public screen](public-screen.json) checks exact artifact and content hashes, row structure, category/language balance, public tracked data/eval/test fixture/report JSON/JSONL/known TSV corpora, normalized exact cross-role equality, public/candidate prompt nearest-neighbor signatures (digit normalized; token bigram Jaccard >=0.8 through the existing PromptIndex), protected prompt hashes, within-candidate duplication, privacy heuristics and Python syntax/assertions. Nothing is admitted.

| Observed result | Value |
| --- | ---: |
| Public source artifacts | 157 |
| Normalized unique public prompts | 7,744 |
| Normalized unique public answers | 3,633 |
| Protected prompt hashes | 326 |
| Candidate dialogues / pairs | 64 / 77 |
| Candidate rows flagged | 0 |
| Static Python fence checks | 10 |
| Inspected, original Python snippets run offline | 10/10 exit 0 |
| Admission regression checks | 5/5 |
| Admitted records | 0 |

The 10 inspected authored Python snippets were run individually using isolated Python (`-I -B`), empty subprocess environment and a three-second timeout, with only `collections` and `queue` standard-library imports. They were not obtained from a live model. The automatic validator parses code rather than executing dataset content. Negative controls use temporary copies, regenerating row/file hashes while introducing a duplicate prompt, a public held-out turn and a fictional contact pattern. All are rejected; changing the training-eligible flag also fails closed. The initial negative test assumed a `prompt` field rather than the actual `turns` list; after correcting the test, its negative controls all passed.

## Further data / actual training

The public screen is not a semantic-deduplication guarantee, independent linguistic or human review, or a complete private V3/legacy holdout check. Prior private 18-case holdout and 756-case external holdout are represented only by known counts and digests; no private bytes were read. Live browser prompts held outside the tracked artifacts have not been screened. The approved dataset and trainer have not changed.

Do not expand greetings by swapping names or punctuation to claim thousands of useful samples. An eventual 2,000–5,000-row target should be accumulated in reviewed, scenario-diverse batches with natural multi-turn repair, varying registers, explicit uncertainty, safe coding fixtures and balanced languages. Independently verify each expanded batch and freeze family-separated exact holdout material before any training. Add only licensed, original or license-cleared samples; screen full owner-local private splits, semantic/template overlap and all prior diagnostic prompts, then obtain human admission approval and a compatible owner-controlled GPU.

The existing pinned 4B QLoRA path is described in [the training guide](../../docs/eval/qwen3-4b-qlora.md). This quarantine is not the existing approved training format or split and cannot be relabeled as one. No compatible, authorized training host or reviewed data admission has been verified in this task. No training, adapter generation, model promotion, quality improvement, paid compute or private-data upload occurred. See the [prior truthfulness dataset](../keye-truthfulness-quarantine-v1/README.md) for the same trainer/hardware constraints.
