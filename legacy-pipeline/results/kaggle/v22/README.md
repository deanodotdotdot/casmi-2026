# v22 — C3 round-10 mass-compatible retrieval

The user authorized merging and submitting the saved round-10 result on 7 November
2026. Source commit `962229d` on main. Method:
`merge_rerank_combined3_regroup_top300_poolstruct_t1_class3_mass_feasible`.

This is v20's poolstruct recipe plus the frozen class-3 channel, with the first 20
precursor-compatible relatives from depth 1,000, up to 300 candidates, threshold
0.02 and insertion slots 2/5/10. Its exact/radius DEV readings, novelty distributions
and cross-fitted insertion costs are in [the follow-up report](../../c3_followups/README.md).
The full v20 fit itself is not reread on its training molecules.

[LOCAL_CHECKS.json](LOCAL_CHECKS.json) records the post-merge test run, source parity
with the validated serving implementation, and the passing before/after base and
new-candidate placeholder subset checks. The uploaded package uses code dataset
version 15 and the unchanged pipeline dataset, with its historical manifest copied
from v21. [code_manifest.json](code_manifest.json) pins the uploaded source.

Kaggle accepted kernel version 22 ([push.json](push.json), [push.log](push.log)).
Authentication initially blocked output retrieval; the original error logs are
preserved. After the user restored authentication, output was downloaded explicitly
from kernel **version 22** and its source commit and method were verified.
The placeholder scored **MRR 1.0 on all 40 subset molecules**, passing the required
0.99 gate ([placeholder_gate.json](placeholder_gate.json), [log.txt](log.txt)).

Competition submission **58079714** was accepted at **2026-11-07 04:53:22 UTC**
and is pending ([competition_submission.json](competition_submission.json),
[submit.log](submit.log)). This is the round-10 mass-compatible retrieval candidate;
the round-11 follow-ups are not part of this submission.

**Public score 0.414** (the Kaggle CLI's `competitions submissions` at 16:14 CET on 7 November 2026, status
COMPLETE): −0.006 against the champion's 0.420 (v20), inside the board's 0.03 noise floor. The champion and
`champion.json` are unchanged; the class-3 channel's insertions did not pay on the public board.
