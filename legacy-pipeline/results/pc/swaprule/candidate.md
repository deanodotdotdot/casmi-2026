# Candidate decision: pc-swaprule

- Recorded at (UTC): 2026-11-07 15:43, before any comparative read.
- Discovery evidence and diagnosis: results/public_compare/README.md: in 35 of the 52 molecules where the public
  notebook is first and P is not, the answer sits at P's rank 2 to 5 behind a more documented same-composition isomer;
  results/gap/anatomy/README.md section 2: in refs-0 losses the spectral columns prefer the answer and the prior the
  leader.
- Selected candidate and why it tests the diagnosis: a fixed post-hoc rule on P's ranked lists (after metric-key
  deduplication): with A the first and B the second candidate, swap them when (1) composition(A) == composition(B),
  (2) B beats A on at least three of ranker_z, glacier_cos, analogue_ap, frag2_weighted (higher is better; B wins a
  column when B is not NaN and A is NaN or B > A strictly; a tie or a NaN in B is A's), (3) pop(A) > pop(B). Nothing
  else moves. It tests whether the spectral majority against a documentation-only leader is a reliable override.
- Related experiments, their scope, and what is different here: results/rankers/window (table-level, null);
  results/gap (documentation columns inside the trees, null). This is a rule outside the trees, at rank 1 only.
- Base revision, baseline and fitting procedure: base f682b18; baseline P (kernel v16, trees
  predict/rerank_model_combined3_regroup_top300_poolstruct.json, fitted on tier 2 only, out of sample on the dev
  molecules), scored as rankers/window/read.py does (labtools.evaluate.score_frame); no fitting.
- Evaluation population, exclusions and grouped folds: the 609 GLACIER-clean would-be A and B dev molecules (keys of
  results/gap/crossfit/folds.json), groups class1_refs, class2_A, class2_B, regrouped_kept, regrouped_resampled as in
  P's evaluation record, plus the refs-0 subsets; no final-slice molecules; answers read only through is_answer.
- Fixed candidate settings: the three conditions above; no thresholds; scorer columns from the input root's
  build/rankers/{frag2,glacier,analogue}/scores_t1*_top300.parquet (the same files score_frame joins).
- Evidence wanted and interpretation: paired MRR@25 differences (rule minus P) with molecule bootstrap (2,000, seed 0),
  the expected and test-like board deltas; swaps per group, gained and lost; the effect on the 52 their-first and 123
  ours-first molecules. Null: both board deltas inside the reseed floor (0.0013 expected, 0.003 test-like). A gain on
  class 2 with a loss on class 1 is a trade to report.
- Fallback and its triggering condition: none.
- Selected by: the manager (brief of 7 November 2026).
