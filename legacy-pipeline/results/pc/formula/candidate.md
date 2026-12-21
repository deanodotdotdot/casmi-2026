# Candidate decision: pc-formula

- Recorded at (UTC): 2026-11-07T15:25:46Z, before the first comparative read.
- Discovery evidence and diagnosis: the manager's brief (build/lab/task.md, "Your experiment: pc-formula"): in 15 to
  18 % of first-place flips between P and the public 0.482 notebook the two first guesses differ in composition
  (results/public_compare/README.md). The trees' within-list rank and gap columns are over the whole 300; the only
  formula-level base column, `formula_group`, is a window-wide count, so nothing describes a formula group's strength
  as a group inside the list.
- Selected candidate and why it tests the diagnosis: eight formula-group aggregate columns per row, computed per list
  `(condition, molecule_id)` over the rows of the same `composition`, from first-stage columns only: `fg_n`,
  `fg_share`, `fg_rank` (by the group's best `order_score`, 1 + groups strictly above), `fg_best_order` (group best
  minus list best `order_score`), `fg_best_ranker` (max `ranker_z`), `fg_best_frag` (max `frag_explained_max`),
  `fg_n_lib` (rows with `lib_above_cutoff > 0`), `fg_doc` (log(1 + sum(exp(pop) - 1)), NaN where every pop is NaN).
  Fixed by the manager; no variants.
- Related experiments, their scope, and what is different here: results/rankers/formula/ (4 November 2026) added
  predict/formula.py's fragment-subformula scores per formula as columns to P: expected board delta -0.0016
  [-0.0065, +0.0028], not adopted. That tested fragment evidence per formula; this tests aggregates of the existing
  first-stage columns (S4 order, ranker, library, documentation) per formula group.
- Base revision, baseline and fitting procedure: f682b18; the quick screen (rankers/quickscreen.py) against its shared
  base arm /home/dean/mass-spec/build/quickscreen/base (seed 0, 720 rounds, 8 threads); candidate fitted the same way
  at the base's rounds.
- Evaluation population: dev-v2-top300 restricted to the 609 GLACIER-clean dev molecules (379 A, 230 B; 129 refs 0),
  final slice excluded by the suite; tier 2 fits, tier-1 dev reads; paired molecule bootstrap, 2,000 resamples, seed 0.
- Fixed candidate settings: XGBoost seed 0, 8 threads, 720 rounds. Documentation rule: fg_doc is computed from the
  table's `pop` as it stands; in the two resampled tables the retiered answers already carry a donor's counts there
  (the table's donor, drawn from the whole 5 ppm window), so the column inherits the substitution. No column reads
  `is_answer` (never loaded) or the row order (asserted by recomputing on shuffled rows).
- Evidence wanted and interpretation: the five groups and refs-0 subsets with intervals, expected and test-like board
  deltas, gain shares, better/worse counts, and a split by whether P's leader has the answer's composition
  (results/public_compare/per_molecule.csv, our_first_same_comp). Null = the board deltas inside the random-column
  control's interval (null_random_r720: expected +0.0021 [-0.0007, +0.0052] at p2B 0; test-like +0.0029 [-0.0074, +0.0136]).
- Fallback: none.
- Selected by: the manager (brief); recorded by the worker.
