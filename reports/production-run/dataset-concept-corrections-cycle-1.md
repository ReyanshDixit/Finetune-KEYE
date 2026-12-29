# Cycle 1 concept correction candidate

I observed two categories requiring a targeted dataset candidate from the browser QA: misclassification of retrieval-augmented generation as an individual model, and reversed ML/deep-learning hierarchy in a Hinglish answer. In a separate scratch directory I authored 10 distinct scenario-based records (5 per concept, 4 Hinglish + 1 English in each family). Each row includes original provenance, CC0-1.0 license, category/language, canonical content hash, explicit quarantine split and `training_eligible: false`. The RAG architecture nuance was checked against Lewis et al. (2020) and the subset relation against Goodfellow et al. (2016), chapter 1 and Figure 1.4. No source passages or live failed answer text were copied.

| Screen | Observed |
| --- | ---: |
| Public tracked artifacts inventoried | 132 |
| Artifacts contributing prompts | 77 |
| Distinct normalized public prompts | 7,521 |
| Distinct normalized public answers | 3,569 |
| Local QA prompts screened (caller-declared complete cycle-one list) | 60 |
| Candidate rows checked | 10 |
| Candidate exact/near/pair/privacy overlap failures | 0 |
| Admitted training rows | 0 |
| Private split screening / independent QA corpus completeness | UNVERIFIED |

Commands: `python3 -B validate.py --repository <checkout> --qa-prompts <local 60-prompt list> --qa-scope complete --output public-screen.json` exit 0. A negative screen using a synthetic duplicate local QA input exited 1 with `REJECT_OVERLAP` and exact prompt detected. AST parse exited 0; `git diff --exit-code -- data datasets eval` exited 0 before integration. The existing `check_row`, `content_hash`, `normalize`, `contains_sensitive`, and `PromptIndex` lexical checks are reused. This is not an embedding-level or private-data leakage proof. Candidate bytes SHA-256: `3bdbafeeee78f9af7b1a61791025f95cff644ac02190dbe2be745abbd352208a`. Screen SHA-256: `3e5e828fd2bd7462feb60164aeb8d890447e2dabcd5a1254461026d54c15ae10`.

The candidate is not integrated, trained on or promoted. Owner or authorized local review must continue to screen against any updated frozen QA list and hash-verified private training/validation/holdout and external 756-row holdout before admission, then review each row and run distinct paired evaluation. The caller-declared complete QA list was screened locally; its independent completeness is unverified and only hashes are included. No private data, raw attack or evaluation payloads, canonical source change, training threshold change or new dependency. Independent review is still required. The candidate should go in a separate PR, not the frontend/runtime PR.

Re-screen on merged base `1d485de9ce63c902259cc35da67c457acbf9750e`: exit 0, 132 tracked public artifacts, 7,521 prompts, 3,569 answers, 60 local QA prompts, 10 candidates, zero detected overlap, zero training admission; 22/22 dataset tests pass. [Updated screen](../../datasets/keye-concept-corrections-cycle-1/public-screen-merged-base.json). Independent machine review accepted quarantine only.
