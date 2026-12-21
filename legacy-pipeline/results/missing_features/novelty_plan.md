# Retrospective novelty diagnosis, 8 November 2026

The user supplied the other agent's novelty curves and asked whether they explain what the new feature blocks
are good or bad at. This is an analysis of the existing held-out predictions; no model fitting, new feature
selection, promotion, final-slice read or class-3 evaluation.

Before reading subgroup feature deltas: use the other agent's four bands (<0.5, 0.5–0.7, 0.7–0.85, >=0.85), its
existing near/far split at 0.7, and reference-count groups. Report both arms and all bands, including the joint
band × reference-count splits. Keep the five original groups and the per-molecule mean of regrouped kept and
resampled. Match the curves' 609 A/B molecules; class 1 then has 480 rather than our earlier 485 (five extra
reference molecules excluded). Verify archived baseline ranks and chart means before interpreting deltas.

Use paired molecule bootstrap intervals (4,000 resamples, fixed seed 20261108). For near-minus-far and
no-reference-minus-reference feature effects, independently resample the two disjoint populations. These
interactions distinguish baseline difficulty from evidence that a feature works differently across groups.
All intervals are nominal, exploratory, unadjusted for the many strata, and conditional on the existing seed-0
fits. Small cells cannot justify a routing threshold. No conditional training follow-up is specified here.

Definition checks: `refs=0` is zero non-query spectra in the assembled benchmark table, not proof that a molecule
has never been measured or is absent from every public source. Class 2 hides each answer's library spectra in
both reference-count groups. `nn_lib` is the archived exact class-3 visibility diagnostic (tier-1 answer keys and
aliases excluded), reused as a structural-proximity axis; it is not a per-query class-1 retrieval statistic.
