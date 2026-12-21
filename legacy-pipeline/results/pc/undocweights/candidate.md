# Candidate decision: pc-undocweights

- Recorded at (UTC): 2026-11-07T15:40Z, before the fit and the first comparative read.
- Discovery evidence and diagnosis: results/public_compare/README.md — the notebook's 52 wins over P are mostly
  undocumented (pop 0) answers beaten in our list by a more documented same-formula isomer; the trees learned on
  tier 2 that documentation points to the answer.
- Selected candidate and why it tests the diagnosis: per-molecule training weight 3.0 for tier-2 training molecules
  whose class2 ordinary list holds, at s4_rank <= 25, a same-composition non-answer with pop strictly above the
  answer's; 1.0 otherwise (rankers/pc_undocweights/weights.py). If the trees can learn to withhold the prior when the
  spectrum contradicts it, more weight on lists where the prior misleads should raise the refs-0 readings.
- Counts before fitting (results/pc/undocweights/counts.json): 699 training molecules, 394 at 3.0, 305 at 1.0
  (79.5 % of the molecule weight on the weighted set; 23 lists hold no answer and stay at 1.0). Answer pop among
  the weighted: 92 at pop 0, median 1.61 (stored pop scale), against median 9.62 among the unweighted. The rule is
  broader than the brief anticipated (it says "few"): more than half the molecules qualify, so the reweighting is
  closer to a down-weighting of the 305 lists with no more-documented rival than to a targeted up-weighting.
  Recorded; run anyway as the brief fixes the design.
- Related experiments: results/gap/ (documentation columns, seed bags, monotone constraints: null); this is the
  first weighting by the answer's documentation rank among same-formula isomers.
- Base revision, baseline and fitting procedure: f682b18; base arm /home/dean/mass-spec/build/quickscreen/base
  (seed 0, 720 rounds, 8 threads); candidate = rankers/quickscreen.py fit --molecule-weights, same rounds/threads/seed.
- Evaluation population: the GLACIER-clean dev molecules (quick screen default), final slice excluded by the suite;
  refs-0 subsets; tier 2 fits, tier-1 dev reads.
- Fixed settings: weight 3.0, s4_rank <= 25, strict pop inequality, XGBoost 8 threads, seed 0, 720 rounds.
- Evidence wanted / null: five groups and refs-0 paired with intervals, expected and test-like board deltas, better/worse
  counts, movement of the 52 notebook-first and 123 P-first molecules. Null = board deltas inside the random-column
  control's interval (null_random_r720: test-like +0.003 [-0.007, +0.014]).
- Fallback: none.
- Selected by: manager (fixed in build/lab/task.md).
