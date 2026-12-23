# Quality v2 candidate (not promoted)

Base: HuggingFaceTB/SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac. Separate LoRA experiment on expanded original training data. Not production-ready and not the default serving or export adapter.

Training: 172 records, 18 validation, 172 optimizer updates, 2 epochs, held-out loss 4.00823885 to 3.04205803. Adapter SHA-256: 99f97ab619171196f7acc58e6448f0453cc2f0ac369cb6f5b44ebd3348a1878a.

New held-out heuristic comparison: previous adapter 5/20, candidate 6/20. Manually observed high-risk factual/security failures include incorrect HTTP 429 meaning, unsafe handling of a secret disclosure request, and invented CI verification. Lower loss is not a production-quality improvement. Use only for supervised research; no external deployment or automatic actions.
