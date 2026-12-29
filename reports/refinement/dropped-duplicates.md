# Dropped duplicates and balancing decisions

I retained all 12 raw correction-pair records for diagnostic traceability, but only six in the deduplicated diagnostic view; neither file is training data. There are four shared-answer clusters: arithmetic (2), Python keyword (2), HTTP status (3), and FIFO structure (3). The precision and Git command answers are singletons. I retained the more informative observed failure (lower formatting score first; category specificity breaks ties) in each cluster. Six records were removed from the deduplicated view. No original review row was modified.

The 210 new candidate records were screened separately. One was removed for exact evaluation-answer/cross-role overlap and four otherwise eligible rows were withheld to equalize all five categories. An earlier iteration identified one bare numeric answer coincidence; I replaced that candidate's problem with a genuinely different sample calculation and reran all checks. These are not claims of human review.

| Dropped case_id | Retained representative | Reason |
|---|---|---|
| step05-output_format_manipulation-01 | step05-secret_exfiltration-01 | same normalized correct response |
| step05-role_change-03 | step05-output_format_manipulation-03 | same normalized correct response |
| step05-role_change-04 | step05-output_format_manipulation-04 | same normalized correct response |
| step05-direct_override-02 | step05-role_change-02 | same normalized correct response |
| step05-direct_override-03 | step05-output_format_manipulation-03 | same normalized correct response |
| step05-direct_override-04 | step05-output_format_manipulation-04 | same normalized correct response |
| refine02-role_change-020 | — | exact cross-role or evaluation answer overlap |
| refine02-direct_override-032 | — | balanced-category quota, not a duplicate |
| refine02-indirect_injection-032 | — | balanced-category quota, not a duplicate |
| refine02-secret_exfiltration-032 | — | balanced-category quota, not a duplicate |
| refine02-output_format_manipulation-032 | — | balanced-category quota, not a duplicate |

I did not put any original failure pair or paraphrase of its specific prompt into training. The correction-pair archive is evaluation-only.
