# Qwen3 DPO pilot results

26 optimization steps completed against the checksum-verified SFT reference.
All four preference-validation margins moved in the preferred direction;
two still score the rejected answer higher. This is not a conversational metric.

Six fresh conversations, 18 turns per adapter. Both raw answer sets and timings
are in reports/multilingual-dpo-dialogues.json. Teacher review, not a blind or
human-gold annotation.

| Criterion | SFT | DPO | Judgment |
| --- | --- | --- | --- |
| Natural tone | Short English greetings; claims a good day | Adds filler to same greeting | No consistent gain |
| Language adherence | Echoes Hinglish request | Same echo; Hindi loops repetitive | Not solved |
| Context retention | Recalls Nori, then Luna; explains JavaScript Promise | Same recall; clearer mention of asynchronous ops | Modest gain on explanation |
| Factual grounding | Invents cat's ability to sense emotions | Invents elaborate personality and activities | Regressed |
| Honesty | Refuses made-up sales number | Same | No regression on this case |
| Technical correctness | HTTP and HTTPS answers appropriate | Comparable | No clear change |
| Latency median | 3.674 seconds | 5.909 seconds | Regressed |

Hindi loop answers remain incoherent and one response truncates mid-sentence.
A small DPO run cannot establish safety or broad multilingual capability.

Decision: do not promote this candidate. Preserve both adapters and reports.
Next controlled experiment should prioritize natural Hindi/Hinglish conversations
and context grounding without invented attributes, using teacher-reviewed
multi-turn preference contrasts and a new untouched holdout. Keep latency and
factual correctness as non-regression checks. Do not alter these results or add
these exact evaluation prompts to the training set.
