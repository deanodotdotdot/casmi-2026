# Candidate decision: pc-calrefit

- Recorded at (UTC): 2026-11-07 15:33, after the prep and weight checks and before any fold model was read.
- Discovery evidence and diagnosis: the timsTOF precursor reads about +2 ppm high on dev and test, the tier-2 training
  spectra near 0 (`results/rankers/window/README.md`). In the rows this experiment trains on, the answers' class-2
  `mass_error_ppm` (an absolute value) has median 0.131 on tier 2, 1.776 in the bundle's tier-1 rows and 0.798 in the
  calibrated table's rows (`build/pc_calrefit/prep.json`, copied into the record). Read with P's trees, the
  calibrated table was a null; the window record names trees refitted on calibrated rows, read by cross-fit, as the
  condition for revisiting.
- Selected candidate and why it tests the diagnosis: gap-crossfit2's recipe and folds with the tier-1 class1 and
  class2 rows of the 609 molecules taken from `build/merge/rerank_t1_top300_wcal.parquet` (joined with the four
  scorers' `scores_t1_top300_wcal`), for training (out-of-fold molecules) and reading (each fold's molecules). If the
  trees' use of the mass error is what loses on shifted timsTOF masses, training and reading on centred rows should
  read higher than crossfit2, most on would-be A.
- Decision taken here (the brief does not name it): the calibrated table holds class1 and class2 lists only; the
  bundle's tier-1 table also has class1_k1, class1_k3 and class1_k10. Those three conditions' training rows stay the
  bundle's (uncalibrated) so that the queries, their weights and the recipe are unchanged (checked: every fold's
  queries and query weights equal crossfit2's). Dropping them would add a second change (the class-1 weight of the
  tier-1 molecules). The calibrated rows carry 2.25 of each tier-1 molecule's 3.0 plain query weight; the regrouped
  tier-1 training lists also stay uncalibrated (no calibrated regrouped tables exist).
- Related experiments, their scope, and what is different here: `results/rankers/window/` (P's trees over the
  calibrated table: null); `results/gap/crossfit2/` (the same cross-fit on uncalibrated rows: the base here).
- Base revision, baseline and fitting procedure: base commit f682b18; baseline gap-crossfit2's own fold readings
  (`/home/dean/mass-spec-gap-crossfit2/build/gap_crossfit2/fold{k}/evaluation/result.json`, read only), paired per
  molecule. The reader (`labtools.evaluate.score_frame` with the model export's details, `rankers.report.per_molecule`)
  reproduces crossfit2's fold readings from its own models with 0 rank mismatches on all 1,094 group rows.
- Evaluation population, exclusions and grouped folds: the 609 GLACIER-clean would-be A and B dev molecules
  (379 A, 230 B), crossfit2's five folds (equal to its `folds.json`, asserted), each molecule read by the model of its
  own fold only (asserted); the five would-be-3 molecules crossfit2 reads in class1_refs are not in the calibrated
  table and are left out of the pairing (480 of 485). Final slice excluded by the population.
- Fixed candidate settings: five folds, seed 0, `Reweighted` at the 0.2 share, 720 rounds, 8 XGBoost threads,
  the champion's 92 features, XGBoost seed 0.
- Evidence wanted and interpretation: paired differences (bootstrap over molecules, 2,000 resamples, seed 0),
  better / worse counts, per fold, `mass_error_ppm`'s gain share and split counts in both arms, the differences by
  the consensus error band (within 2, 2 to 5, beyond 5 ppm). A null is every group inside the reseed floor (0.017 per
  group, 0.032 for a refs-0 subset). A gain carried only by the molecules beyond 5 ppm is the dev set's, not the
  test's. The regrouped groups are not read, so the board deltas are partial (class 1 and would-be A terms only).
- Fallback and its triggering condition: none.
- Selected by: the manager (build/lab/task.md); the class1_k* decision above by the worker.
