# Candidate decision: pc-noorder

- Recorded at (UTC): 2026-11-07T15:35Z, before any fit or read of the candidate.
- Discovery evidence and diagnosis: the manager's brief (build/lab/task.md, "pc-noorder"): S4 = z(ranker) + 0.15 x pop
  enters the trees through `s4_rank` (gain share 0.51 in the base arm) and `order_score` (0.057), so the
  documentation prior is mixed with the spectral score at a fixed weight; the public comparison's losing lists
  (results/public_compare/README.md) are ones where that order put a documented isomer first.
- Selected candidate and why it tests the diagnosis: the quick screen with `--drop s4_rank order_score` and nothing
  else; the trees then see documentation only through pop/pop_pmid/pop_patent/n_taxa and must weigh it against the
  spectral columns themselves.
- Related experiments, their scope, and what is different here: gap-ablate kept both columns in every arm;
  results/gap/crossfit2 measured s4_rank's gain share. No earlier arm dropped the first-stage order.
- Base revision, baseline and fitting procedure: base commit f682b18; baseline the shared quick-screen base arm
  /home/dean/mass-spec/build/quickscreen/base (seed 0, 720 rounds, 8 threads); candidate fitted by
  rankers/quickscreen.py fit with the base arm's rounds (720).
- Evaluation population, exclusions and grouped folds: tier 2 for fitting, the 609 GLACIER-clean tier-1 dev molecules
  for reading (final slice excluded by the suite); the five required groups plus the refs-0 subsets; paired molecule
  bootstrap, 2,000 resamples, seed 0.
- Fixed candidate settings: seed 0, 8 XGBoost threads, 720 rounds, no column blocks, no weights.
- Evidence wanted and interpretation: the five groups and refs-0 subsets with intervals; expected and test-like board
  deltas; better/worse counts; remaining gain shares; movement of the 52 (notebook first, P not) and 123 (P first,
  notebook not) molecules. Null = board deltas inside the random-column control's intervals
  (build/quickscreen/null_random_r720: expected +0.0021 [-0.0007, +0.0052], test-like +0.0029 [-0.0074, +0.0136]).
  A loss measures what the fixed 0.15 mix is worth.
- Fallback and its triggering condition: none.
- Selected by: manager (fixed in the brief).
