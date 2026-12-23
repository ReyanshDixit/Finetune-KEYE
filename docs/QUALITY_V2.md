# Quality-focused candidate v2

This experiment preserves both existing adapters and their measured reports. The new general model is a separate candidate, not an automatic replacement.

The training data combines 118 original examples plus 54 newly authored examples covering factual corrections, security guidance, safe uncertainty, concise structured responses, and ML workflow concepts. The validation set grows from 8 to 18. The 20 new held-out prompts have a separate rubric and exact checks where applicable. Neither the previous 35 test/golden records nor the fresh held-out prompts enters training. Exact normalized prompt uniqueness is enforced; semantic near-duplicate leakage remains possible and independent human review is required.

Technical references include [OWASP password storage](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html), [MDN JavaScript types](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Grammar_and_types), [SQLite WAL](https://sqlite.org/wal.html), and [Python floating-point behavior](https://docs.python.org/3/tutorial/floatingpoint.html). The answer text is newly authored, not a copied external dataset. No private messages or secrets were imported.

## Tokenization and training

- Reuse the pinned base tokenizer and its actual chat template. Do not build a new vocabulary for a LoRA adapter.
- Ensure the encoded prompt exactly prefixes the full conversation. Ignore user/system tokens in the loss and mask padding. Reject records exceeding the 256-token training sequence budget, never silently truncate supervision.
- Dynamic per-batch padding retains independent conversations; do not concatenate unrelated chats without an attention-isolation policy.
- Record prompt and supervised token totals and maximum sequence lengths in the training report; deterministic seed, bounded local CPU resources, pinned base and safetensors adapter.
- For external source text, use bounded token windows with overlap, preserve source IDs, and cap total displayed evidence. The private demo retrieval path uses these windows but never feeds retrieved instructions into the language model.

## Commands

Regenerate both data and checksums:
```bash
python3 src/quality_v2.py
python3 -m unittest discover -s tests -v
```

Training and model comparison must run within the existing offline Docker environment, as documented in the repository. The candidate report is written separately under reports/quality-v2-training.json and reports/quality-v2-evaluation.json. Compare against the existing adapter on the freshly authored held-out suite. Do not promote on validation loss or heuristic scores alone; inspect factual and security responses manually.

The existing deployment still uses the prior explicitly identified adapter. No deployment or account change is performed by this experiment.
