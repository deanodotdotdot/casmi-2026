# c3-radius

State: **completed** (evaluation tooling and evidence; no predictor change).

## Hypothesis

The exact-identity class-3 condition leaves close analogues of the answer visible in the library and pool, so class-3 readings of analogue-editing generators depend strongly on analogue proximity; a novelty-radius condition exposes that dependence and, calibrated to an independent novelty distribution, gives a less biased class-3 expectation.

## Outcome

**The dependence is real; the bias is not shown.**

- **Experiment 1** (tier 1 dev, the class-3 channel, rule committed first). The exact radius reproduces the recorded
  read exactly (0.0446; would-be A 0.0943; reach 235). Hiding every structure within Tanimoto t of the answer lowers the
  reading smoothly: 0.0428 (0.9), 0.0359 (0.8), 0.0248 (0.7), 0.0134 (0.6), 0.0039 (0.5); the scaffold variant 0.0158.
  Would-be A keeps 0.60 [0.53, 0.67] at r0.7 (pre-registered outcome: report both). Reach and the ranking both fall;
  methoxylation and methylation lose reach first.
- **Experiment 2** (frozen panels, method committed first). The independent references sit closer to known structures
  than the benchmark's class-3 set (nn_lib median 0.88 for R1, naturally absent; 0.91 for R2, CID > 165 M; tier-1 dev
  0.63). Post-stratification therefore raises the expectation: 0.129 (R1) and 0.122 (R2) against 0.0446. Its assumption
  fails, though: within a bin, would-be A reads up to 0.135 above would-be 3. The calibrated value is conditional, 0.06
  to 0.17. The references are 45 to 55 % acyclic lipid-like series (tier 1: 5 %); restricted to cyclic molecules, the
  range is 0.03 to 0.16 (post hoc). A 0.03 class-3 difference needs about 400 class-3 molecules. The radius view would
  have flagged tier C's gain (the answers' own structures).
- **Standing rule (recommended)**: report class 3 under exact and r0.7, each with the evaluated set's nn_lib
  distribution beside the references'; quote calibrated values only as a range over molecule mixes.

`lab finish` outcome (receipt `experiments/c3-radius.result.json`):

> Radius class-3 condition built and validated (exact reproduces read_c3.json exactly). The channel's class-3 reading falls smoothly with radius: dev 0.0446 exact, 0.0248 r0.7, 0.0039 r0.5, 0.0158 scaffold; would-be A keeps 0.60 [0.53, 0.67] at r0.7. Independent references (R1 naturally absent, R2 CID>165M) sit closer to known structures than tier-1 dev (nn_lib medians 0.88/0.91 vs 0.63), so post-stratification raises the expectation (0.129/0.122) but its within-bin assumption fails across molecule types (bounds 0.06-0.17; restricted to cyclic references 0.03-0.16). About 400 class-3 molecules resolve a 0.03 difference. Recommended standing rule: report class 3 under exact and r0.7 with the set's nn_lib distribution beside the references'.

## Evidence

- Branch `lab/c3-radius`: the package and experiment 1's rule `cee87aa`; the exact check `8c72afa`; experiment 1
  `fa3df66`; experiment 2's frozen panels and rule `0760a4b`; experiment 2's readings `0f477a3`.
- Records: `results/evaluation/class3-radius/exp1/` and `exp2/` (each with a README); code `benchmark/class3_radius/`;
  tests `tests/test_class3_radius.py`.

`lab finish` hashes (result commit `0f477a3451f4e340cbddaa0bbc8fc11e19e264ba`):

- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp1/readings.json` — SHA256 `645c2063980eeadc8b1860dddc5a4cfa9612e77d995050868e05c72eaf61b875`
- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp1/exact_check.json` — SHA256 `57a573c14dad68cf6bb1c1022d65119a3e2020998863575e1d88a084b719e602`
- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp1/README.md` — SHA256 `033c9c1019b31b2259d2df9a428bdfc39e53ed5ed0dbf36bb160bf7534c85a95`
- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp2/calibration.json` — SHA256 `87f5858ff8fadc0dfd5163a62b6fb2e0b7a5a5b6235c6edbe54c9c5cb857b396`
- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp2/calibration_posthoc.json` — SHA256 `b2682513d0819064d7f162dea3cab5f9604289c351d3fe6506626e8ea99bcd61`
- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp2/README.md` — SHA256 `355081fac2715d8ea41717039ff1c7b09ea700f90e33ad56978444ea06ac91d9`
- `/home/dean/mass-spec-c3-radius/results/evaluation/class3-radius/exp2/panels/panels.json` — SHA256 `b24647054057426215a3c5129641634f9eed121d73132c45941b46ceef6e1e69`

## Revisit when

When a measured cohort of truly absent natural products exists, a generator that does not edit library analogues is built, or the class-3 channel is read on the board.
