# Candidate decision: pc-isoweights

- Recorded at (UTC): 2026-11-07T15:37Z, before the candidate's fit and its first comparative dev read.
- Discovery evidence and diagnosis: results/public_compare (the notebook's wins over P are same-formula isomer flips;
  refs-0 losses are isomer ranking). Count before fitting (counts.json): of 699 tier-2 training molecules, 588 have at
  least five non-answer candidates of the answer's composition within s4_rank <= 10 of their class-2 ordinary list
  (354 have exactly 9, 97 have 10); 111 do not (23 of those have no answer row). The brief's premise that the isomer
  decision is a minority of tier-2 lists does not hold: the weighted set is 84 % of molecules and 91.4 % of the
  molecule-level training weight. The fixed candidate therefore acts mostly as a relative down-weighting (x0.5) of the
  111 lists that are not isomer-crowded. Above the 60-molecule floor, so the screen can move.
- Selected candidate and why it tests the diagnosis: the brief's fixed candidate, unchanged: --molecule-weights with
  2.0 for those 588 molecules, 1.0 otherwise (rankers/pc_isoweights/weights.py).
- Related experiments, their scope, and what is different here: gap rounds' seed bags, routed experts and column
  screens (results/gap, results/gap2); none reweighted training lists by isomer crowding.
- Base revision, baseline and fitting procedure: base f682b18; baseline the shared quick-screen base arm
  /home/dean/mass-spec/build/quickscreen/base (seed 0, 720 rounds, 8 threads); candidate rankers/quickscreen.py fit at
  the base arm's rounds, no column blocks.
- Evaluation population, exclusions and grouped folds: the 609 GLACIER-clean dev molecules (379 A, 230 B, 129 refs 0),
  final slice excluded by the suite; tier 2 for fitting, tier-1 dev for reading (no cross-fit).
- Fixed candidate settings: seed 0, 8 XGBoost threads, 720 rounds, weights 2.0/1.0.
- Evidence wanted and interpretation: the five groups and refs-0 subsets paired with 95 % molecule-bootstrap intervals
  (2,000, seed 0); expected and test-like board deltas against the random-column control
  (build/quickscreen/null_random_r720: test-like +0.0029 [-0.0074, +0.0136], expected +0.0022 at p2B 0.1) and the
  seed floor (expected 0.0013, test-like 0.003, group 0.017, refs-0 subset 0.032). A null is board deltas inside the
  control's interval. Plus the movement of the 52 notebook-first and 123 P-first molecules.
- Fallback and its triggering condition: none.
- Selected by: manager (fixed in build/lab/task.md); worker recorded the count.
