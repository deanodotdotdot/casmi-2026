# Candidate decisions: missing fragment information

Recorded before any comparative read, 8 November 2026. Selected by the single working agent under the user's
request for experiments. Base revision `1bd4393`.

## Two independent candidates

- **mf-detail:** append candidate-specific match measurements to the champion's 92 columns: explained linear and
  square-root intensity at 5 and 12 mDa (each with a 10 ppm floor), top-3/5/10 peak coverage, high/low-mass explained
  intensity, intensity explained by one acyclic cut versus two-cut fragments, matched fragment mass-error residuals,
  and the fraction explained without a hydrogen shift. Include a formula-group-centred copy of each measurement.
  Reuse frag2's fragment enumeration, carriers, hydrogen shifts (-1, 0, 1), spectra selection and no-recleaning contract.
  This tests representation detail, not more fragments or different input cleaning.
- **mf-losses:** append an agreement and a conflict column for each of frag2's 15 diagnostic neutral losses, plus
  their formula-group-centred copies. Observed loss strength averaged over usable spectra; agreement = strength
  times candidate capability, conflict = strength times absence of capability. No fitted loss table. This tests
  whether the trees need individual loss identities instead of frag2's two aggregate loss scores.

The public notebook inspired the measurements, but the implementation is native code built on our scorer.
No notebook code is executed or vendored. Related experiments: frag3 changed chemistry, pc-evidence added query-only
strength, pc-votes aggregated contrastive ranks. None measured these exact blocks.

## Fixed comparison

Use gap-crossfit2's saved training frames, folds, baseline models and evaluator. All 609 GLACIER-clean A/B dev
molecules stay out of their scoring fold; the five extra class-1 molecules use fold 0 as before. No final-slice
spectra or outcomes are read. No class-3 or CASMI evaluation. Training: tier 2 plus four tier-1 folds; 720 rounds,
8 XGBoost threads, seed 0, original settings, regrouped class-2 weight share 0.2. Evaluate the five required groups,
refs-0 subsets, paired expected-board delta (p2B 0.2) and test-like delta, and report molecule-bootstrap intervals.
These are adaptive development readings, not independent confirmation or public-board predictions.

Baseline checks: saved 92 features equal champion feature order; scoring saved baseline models reproduces their
recorded per-molecule ranks; fold-0 refit without new features reproduces the saved model's predictions.
Finite/missing conventions, candidate order equivariance, no usable spectra, individual loss capability, and
hand-calculated fragment mass errors get tests before building tables.

Fallbacks: no alternative feature settings. If a feature build fails, repair implementation without looking at
dev scores. Combine only if both candidates' expected-board and test-like point estimates are positive. Repeat
the same candidate and baseline with seed 1 only if its expected-board lower 95% limit exceeds zero. No submission
or champion update is part of this experiment round.
