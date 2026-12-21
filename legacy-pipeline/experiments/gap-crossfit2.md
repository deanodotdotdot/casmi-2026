# gap-crossfit2

## Hypothesis

With the regrouped lists weight share held at the recipe 0.2, the cross-fit keeps its gains on the ordinary groups and stops losing on the regrouped ones.

## Outcome

Mostly supported. gap-crossfit's design and folds with one change: each fold's regrouped query weight is
`2 * 0.2 / 0.8 * (plain class-2 lists / regrouped lists)` (0.690 to 0.693 instead of 0.5), so the regrouped lists
carry 0.2000 of the class-2 weight in every fold (0.153 before). Candidate minus the quick screen's base, paired
bootstrap, 2,000 resamples, seed 0. A quick screen, not the champion's procedure.

- Ordinary groups keep their gains: class1_refs +0.028 [+0.017, +0.039] (n 485), class2_A +0.042 [+0.026, +0.058]
  (n 379); against gap-crossfit -0.001 and -0.000.
- The regrouped loss over all 230 molecules is gone but is not a gain: regrouped_kept -0.000 [-0.023, +0.023],
  regrouped_resampled -0.003 [-0.027, +0.021]; against gap-crossfit +0.011 [-0.001, +0.023] and +0.016
  [+0.006, +0.028].
- On the refs-0 molecules (n 78) the regrouped lists still read below base in the point estimate: -0.011
  [-0.055, +0.029] and -0.020 [-0.060, +0.017]; against gap-crossfit +0.0250 [+0.0016, +0.0523] and +0.0285
  [+0.0064, +0.0549].
- Expected board delta at p2B 0.2 +0.017 [+0.010, +0.024] (gap-crossfit +0.014; paired +0.002 [-0.001, +0.006]);
  test-like board delta +0.021 [+0.006, +0.037] (gap-crossfit +0.014 [-0.001, +0.030]; null control +0.003
  [-0.007, +0.014]).

## Evidence

- [results/gap/crossfit2/README.md](../results/gap/crossfit2/README.md), record
  [crossfit2.json](../results/gap/crossfit2/crossfit2.json), table [screen.md](../results/gap/crossfit2/screen.md);
  script `rankers/gap_crossfit2/crossfit2.py`.

## Revisit when

A model is to be trained on tier 2 plus tier-1 lists: use this weighting (share held at 0.2 over the combined rows),
not the fixed 0.5. Rerun only to test a way of removing the remaining refs-0 regrouped loss (regrouped lists for the
tier-1 would-be-A molecules, or a larger share), or when the champion's full fit procedure is run on these rows.

## Completion receipt

Recorded by `lab finish` at commit `66821787b91d223b7c1f48f3ce307bb2e04417ea` (`experiments/gap-crossfit2.result.json`).

- `/home/dean/mass-spec-gap-crossfit2/results/gap/crossfit2/crossfit2.json` — SHA256 `e224968e61d8dd3d4c03fc3411c931148753e017c5262b74af950325d3e5e527`
- `/home/dean/mass-spec-gap-crossfit2/results/gap/crossfit2/screen.md` — SHA256 `303303a6e6813ac6afda150fb5c805e9942fb377936c332d3cb82178ab5098b0`
- `/home/dean/mass-spec-gap-crossfit2/results/gap/crossfit2/README.md` — SHA256 `546f9add5db353230b533892a4d6027a9b297a80843d3a8634d687be1f1b41a6`
- `/home/dean/mass-spec-gap-crossfit2/rankers/gap_crossfit2/crossfit2.py` — SHA256 `8325ce4940b4b4fe69a4af7ad319683ab50511aa9b8d065822ffb0dc7c54504a`
