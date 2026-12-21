# Candidate decision: pc-evidence

- Recorded at (UTC): 2026-11-07T15:26:03Z, before the candidate's first comparative dev read.
- Discovery evidence and diagnosis: the manager's (build/lab/task.md, from results/public_compare/README.md): on
  spectra with under 25 peaks the public 0.482 notebook comes closest to P (−0.035 against −0.10 elsewhere); the
  trees have per-candidate fragment columns but no column describing how much evidence the query itself carries.
- Selected candidate and why it tests the diagnosis: seven query-level columns, constant within a list
  (q_peaks_mean/min/max, q_top5_share, q_entropy, q_below_precursor, q_peaks_total; rankers/pc_evidence/blocks.py),
  appended to the champion's recipe. If the trees can use evidence strength to weigh the documentation prior against
  the spectral columns, the refs-0 and few-peak readings should rise.
- Related experiments, their scope, and what is different here: the gap rounds' column screens (documentation,
  COCONUT, SID: results/gap/, results/gap2/) added per-candidate columns; none described the query spectrum.
- Base revision, baseline and fitting procedure: branch lab/pc-evidence at f682b18; base arm
  /home/dean/mass-spec/build/quickscreen/base (quick-screen fit, seed 0, 720 rounds, 8 threads); the candidate is the
  same quick-screen fit with the seven columns (--t2 blocks), at the base arm's rounds.
- Evaluation population, exclusions and grouped folds: quickscreen read on the GLACIER-clean dev molecules (the
  suite's groups, final slice excluded), refs-0 subsets, expected and test-like board deltas; plus the paired
  difference split at npeaks < 25 (results/public_compare/per_molecule.csv, 203 of 609) against the rest.
  Tier 2 for fitting, tier-1 dev for reading.
- Fixed candidate settings: seed 0, 720 rounds, 8 XGBoost threads (the defaults; both arms share them). Spectra as
  stored. The columns read no is_answer, tier_b or documentation column; not documentation columns, so the resampled
  tables' donor rule does not apply.
- Evidence wanted and interpretation of a null: the five groups and refs-0 subsets paired with intervals, the two board
  deltas, gain shares, and the few-peak split. Null = both board deltas inside the random-column control's interval
  (build/quickscreen/null_random_r720: test-like board delta 0.003 [-0.007, +0.014]).
- Fallback and its triggering condition: none.
- Selected by: the manager (fixed in the brief).
