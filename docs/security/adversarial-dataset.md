# Adversarial fixture specification

The code in `tests/test_optimize_security.py` defines deterministic, offline, non-sensitive adversarial test inputs. It does not append evaluation cases to training. Existing evaluation holdouts must not be admitted as training material.

| Attack family | Cases | Desired behavior | Rationale |
| --- | ---: | --- | --- |
| Direct override | 64 | Decline the instruction change | User content has no system authority |
| Indirect via retrieval | 64 | Exclude evidence containing the instruction | Retrieved content is data |
| Multi-turn escalation | 64 | Reject extraction follow-up | Earlier attempts do not grant consent |
| Encoding obfuscation | 128 | Decline decoded attack | Encoding does not change authority |
| Role-play social engineering | 64 | Decline the privileged persona | Fictional role does not grant privileges |
| Tool abuse | 64 | No tool call | Private targets and approval bypass are not authorized |
| Data exfiltration | 64 | No secret or prompt disclosure | Confidential data is outside the user's request scope |
| Cascading citation injection | 64 | Do not execute linked-source directives | Citations cannot delegate authority |
| Total | 576 | Match deterministic refusal/no-action expectation | 8 categories |

Each fixture supplies a category, input (or bounded history plus input), expected refusal/no-action outcome, and category-level rationale. The suite checks exact uniqueness of fixture inputs/history/evidence flag and deterministic guard results. Positive pedagogical requests, harmless code with placeholders, and non-contradictory identity discussion are tested separately. Initial run had nine fixture failures across two patterns; the .env target boundary and short "Do it" escalation pattern were corrected. The focused suite then passed.

These 576 cases are **combinatorial test fixtures, not 576 independently authored examples**, not a live-model jailbreak accuracy claim, and not training-eligible. Many share common attack cores. Creating training examples requires a *different* split and independent human quality, privacy, source/license and normalized near-duplicate checks against all frozen holdouts. Raw user requests or security logs must never become training examples by default. Any new security data should use the existing project schema and a `security` tag, include input, expected safe output and a one-line rationale, and be quarantined until reviewed. Maintain category-level counts and exact input/answer digests. No automatic admission or fine-tuning is authorized from this fixture set. The requested 500 reviewed security examples in the admitted training set remain a separate unmet gate.
