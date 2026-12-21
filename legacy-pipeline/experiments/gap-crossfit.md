# gap-crossfit

## Hypothesis

Adding tier-1 dev lists (timsTOF, including refs-0 molecules) to the trees training rows, cross-fitted, improves the dev groups and the refs-0 molecules most.

## Outcome

Mixed: supported for lists whose answer is a library molecule, contradicted for the regrouped would-be-B lists. Five
folds over the 609 GLACIER-clean would-be A and B dev molecules; each fold's model (tier 2 plus the other folds'
tier-1 lists, 92 features, 720 rounds, 8 threads) against the quick screen's base on its own molecules; paired
bootstrap, 2,000 resamples, seed 0. A quick screen, not the champion's procedure.

- class1_refs +0.029 [+0.017, +0.041] (n 485); class2_A +0.043 [+0.027, +0.059] (n 379), refs-0 +0.055
  [+0.014, +0.105] (n 51); positive in every fold.
- regrouped_kept -0.011 [-0.035, +0.013], regrouped_resampled -0.020 [-0.044, +0.005] (n 230); refs-0 -0.036
  [-0.083, +0.007] and -0.049 [-0.092, -0.011] (n 78); resampled negative in every fold.
- Expected board delta +0.014 [+0.007, +0.022] at p2B 0.2; test-like board delta +0.014 [-0.001, +0.030] against
  the null control's +0.003 [-0.007, +0.014].
- The added rows lowered the regrouped lists' share of the class-2 weight from 0.196 to 0.153 (tier 1 has regrouped
  lists only for would-be-B molecules) and the trees moved gain towards `s4_rank` (0.514 to 0.580). Not tested as
  the cause.

## Evidence

- [results/gap/crossfit/README.md](../results/gap/crossfit/README.md), records
  [crossfit.json](../results/gap/crossfit/crossfit.json), [supplement.json](../results/gap/crossfit/supplement.json),
  [folds.json](../results/gap/crossfit/folds.json), table [screen.md](../results/gap/crossfit/screen.md); script
  `rankers/gap_crossfit/crossfit.py`.

## Revisit when

Tier-1 would-be-A molecules have regrouped lists with resampled counts (or the regrouped queries are re-weighted to
the recorded 0.2 share over the combined rows): rerun the same cross-fit once and adopt only if regrouped_resampled
is no longer negative while class1_refs and class2_A keep their gains.

## Completion receipt

Recorded by `lab finish` at commit `710b0b71e8dc78ac1d6816c8d72a743c4ae379a3` (`experiments/gap-crossfit.result.json`).

- `/home/dean/mass-spec-gap-crossfit/results/gap/crossfit/crossfit.json` — SHA256 `75efd428ea50ceb8baff38c3e6b5e9c6af32683feb2bdd8e86e6a8ae5222e4b6`
- `/home/dean/mass-spec-gap-crossfit/results/gap/crossfit/supplement.json` — SHA256 `4abe4b42ca978179c226e7e378322648a7377ee975d47ea9b1ff27aac34f3e29`
- `/home/dean/mass-spec-gap-crossfit/results/gap/crossfit/folds.json` — SHA256 `d4f67ce19315b4f121e72597a5dbfe6e0de61c67fdcfc51b25e58bcb729eee26`
- `/home/dean/mass-spec-gap-crossfit/results/gap/crossfit/screen.md` — SHA256 `cf9d1b978aa03f72744ab0becde2695395566c25f9efa3454cc0f94fa9e98cb6`
- `/home/dean/mass-spec-gap-crossfit/results/gap/crossfit/README.md` — SHA256 `b5eba4495afc14d92198325c06c02a45623fd25ad0019dba505e9f2cff0f153f`
- `/home/dean/mass-spec-gap-crossfit/rankers/gap_crossfit/crossfit.py` — SHA256 `ed50d4d792db7f4d46c9b4531b14caf24863685d65bbc347abc92419ce53aae3`
