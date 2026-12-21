# Candidate decision: pc-popgroup

- Recorded at (UTC): 2026-11-07 15:30, before the first comparative dev read.
- Discovery evidence and diagnosis: `results/public_compare/README.md` — where the public notebook is first and P is
  not (52), the answer is undocumented and P's first guess a documented same-composition isomer; where P is first and
  it is not (123), the documented isomer is the answer. No re-ranker column compares a candidate's documentation with
  its own same-formula group's.
- Selected candidate and why it tests the diagnosis: six columns per row within each list `(condition, molecule_id)`
  over the rows of the same `composition`, from the table's `pop` as it stands: `docg_n`, `docg_n_doc` (pop > 0),
  `docg_max`, `docg_rel` (pop − group max), `docg_rank` (descending pop, average ties, 1 = most documented),
  `docg_share` (exp(pop) / Σ_group exp(pop), i.e. (count + 1) shares with one pseudo-count per candidate). They let the
  trees see whether the prior separates isomers within a formula group or whether the whole group is undocumented.
- Related experiments, their scope, and what is different here: gap rounds' documentation columns (absolute, null or
  cost; `results/gap/README.md`, `results/gap2/README.md`); here the columns are relative to the same-formula group.
- Base revision, baseline and fitting procedure: base f682b18; the quick screen's base arm
  `/home/dean/mass-spec/build/quickscreen/base` (seed 0, 720 rounds, 8 threads); candidate fitted by
  `rankers/quickscreen.py fit` at the base's rounds.
- Evaluation population, exclusions and grouped folds: the 609 GLACIER-clean dev molecules (the quick screen's
  default), final slice excluded by the suite; refs-0 subsets; tier 2 for fitting only.
- Fixed candidate settings: seed 0, 720 rounds, 8 XGBoost threads; no tuning. Columns never read `is_answer`; in the
  resampled tables the retiered answers already carry a donor's `pop`, so the columns inherit that substitution.
- Evidence wanted and interpretation: the five groups and refs-0 subsets paired with intervals; expected and
  test-like board deltas against the random-column control (`null_random_r720`: test-like 0.003 [-0.007, +0.014],
  groups up to ~0.01); better/worse counts; movement on the 52 / 123 molecules. Null = board deltas inside the
  control's interval; a refs-0 gain paid by would-be-A with references is a trade.
- Fallback: none.
- Selected by: manager (fixed in the brief).
