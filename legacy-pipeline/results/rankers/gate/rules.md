# The rules of branch rankers-gate (written and committed before the reads they govern)

Two fixes of the re-ranker's one global mixing of prior and spectral evidence (`results/rankers/gate/README.md`), each
read against **the current recipe** P = `combined3_regroup_top300_poolstruct` (`predict/rerank_model_combined3_regroup_top300_poolstruct.json`,
md5 `e6096eb05176ecee6cea62aab70e0080`; scorers frag2, glacier, analogue, poolstruct at S4's first 300, GLACIER's first
100, trained on the 699 GLACIER-clean tier-2 molecules with the resampled regrouped lists at weight share 0.20; public
0.404, CASMI 0.362 on the 392 new molecules). Every dev read is over the GLACIER-clean dev molecules
(`build/rankers/regroup/dev_glacier_clean.txt`: tier 1 without the final slice `benchmark/frozen/final_slice_t1.txt`,
md5 `17a8b76f9649527754297aaee448260f`, which is never read; no `--final`). Every job runs through
`rankers/gate/stages.sh` (the watchdog: 36 GB machine-wide, 5 s samples; heavy jobs one at a time, XGBoost at 12
threads). One candidate per read: one stacked run per fix, nothing re-run with a changed setting.

**The adoption rule** (both fixes; the second-final rule of the scope, frag3 and poolprior reads, `rankers/frag3/verdict.py`):
a candidate is adopted if its expected board delta against P at a tier-B share of 0.2 (p1 0.19 on class 1 over refs >= 1,
p2A 0.28 on would-be A, p2B 0.2 on the regrouped term, the mean of the kept and the resampled regrouped tables; joint
bootstrap over molecules) is above zero with its 95 % interval above zero, and its would-be-A and class-1 (refs >= 1)
differences are both >= -0.03. An adopted candidate is registered marked **NOT A SUBMISSION CANDIDATE** (submissions are
the user's decision), checked end to end on tier 1 and by the skew check (0 molecules differing); an unadopted export
stays under `build/rankers/gate/models/`.

## Fix 1: the molecule-level gate columns

**The mechanism check** (`rankers/gate/auc.py`, `auc.{json,md}`; its criterion is in the script's docstring, written
before the run): on tier 1's board pairing (would-be-A plain lists against would-be-B regrouped lists, both regrouped
tables, GLACIER-clean and all dev molecules) `gate_margin_ab` (AUC 0.13 to 0.15), `gate_phys_top_a` (0.26 to 0.29),
`gate_s4top_rank` (0.75 to 0.77) and the two tier-A shares (0.37 to 0.43) separate the populations, so fix 1 goes on.

**The candidate G** = `combined3_regroup_top300_poolstruct_gate`: P's recipe with the gate scorer appended (stage
`stack_gate`):

```
rankers/stack.py --scorers frag2 glacier analogue poolstruct gate --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300 \
    --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_poolstruct_gate \
    --export --oof-dir build/rankers/gate
```

with the gate's score tables of every table the run reads (`build/rankers/gate/scores_<table>.parquet`, built by
`rankers/score.py --scorer gate`, tier 2 over the GLACIER-clean molecules as GLACIER's tier-2 tables are).

**The dev read** (stages `compare_gate`, `verdict_gate`): `rankers/scope.py compare --pair G 300 P 300` with G's export
by `--model`, both runs' tier-2 out-of-fold files by `--oof`, `--no-rule`, to `compare_fix1.{json,md}`; then
`rankers/frag3/verdict.py` on the pair to `verdict_fix1.json`: the adoption rule above.

**The CASMI read** (stage `casmi_gate`): once, after the dev verdict and whatever it says, `rankers/casmidiag/read_casmi.py`
reads G's export on the CASMI 2022 new molecules' feature table (the gate's table `scores_casmi_top300.parquet` built
like the others) against S1's and P's served reads, per group, logged in `results/benchmark/casmi2022/reads.log`. It is
information; it adopts nothing.

## Fix 2: the prior as an explicit knob

final(candidate) = spectral(candidate) + beta x prior(candidate) (`predict/prior.py`).

**The spectral model** SP = `spectral_top300` (stage `stack_spectral`): P's scorers and procedure without any column
that embeds S4's prior, on tier 2's plain rows only:

```
rankers/stack.py --scorers frag2 glacier analogue poolstruct --drop-features tier_b tier_factor pop pop_pmid pop_patent n_taxa s4_rank \
    order_score ranker_score ranker_z window_margin --prior-file results/rankers/gate/prior_fit.json --keep-ids build/rankers/regroup/dev_glacier_clean.txt \
    --top 300 --max-rounds 800 --threads 12 --retier-eval resample --save-oof --oof-dir build/rankers/gate --label spectral_top300 --export
```

- Dropped: the tier (`tier_b`, `tier_factor`), the documentation (`pop`, `pop_pmid`, `pop_patent`, `n_taxa`), S4's
  position and order score (`s4_rank`, `order_score`), and the ranker's columns taken after the tier prior
  (`ranker_score` is the combined cosine with tier B times 0.6, `ranker_z` its z over the window, `window_margin` the
  window's best minus second of those scores). Kept: the ranker's evidence before the prior (`ranker_wmean`,
  `ranker_max`, `ranker_min`), the library evidence (`lib_*`), the fragment check, the window's size, the formula group,
  the mass error, the spectra counts (18 of FEATURES' 29), and the four scorers' 63 columns (frag2 22, glacier 7,
  analogue 12, poolstruct 22), as P has them: 81 columns against P's 92.
- No regrouped training rows: without a prior column a retiered answer's row is the plain answer's (only the list
  around it changes), so there is no membership to learn. `--retier-eval resample` reads tier 2's regrouped lists out of
  fold without training on them, and the dev curve reads both regrouped tables: the verification.

**The prior** (`rankers/gate/prior_fit.py`, `prior_fit.json`, fitted before this rule on tier 2 only): a conditional
logit over the plain tier-2 class-2 lists of S4's first 300 (the 699 GLACIER-clean molecules, 676 lists with an accepted
row), prior(c) = 0.255792 pop(c) - 8.071152 tier_b(c), both read as float32; copied into the export's meta.prior.

**The curve** (stage `curve_dev`, `rankers/gate/curve.py dev`, `curve_dev.{json,md}`): SP at every beta of the grid
0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3 with the served formula, against P: class 1
(refs >= 1), would-be A, would-be B on the plain rows, both regrouped readings, and the expected board delta at p2B 0,
0.1, 0.2 and 0.3; also tier 2 out of fold per beta (information).

**The choice of beta**: the grid's beta with the highest expected board delta against P at p2B 0.2; a tie at four
decimals goes to the smaller beta. It is written into this file (an appended section) and committed before any CASMI
read of SP. If the choice is at an end of the grid, that is recorded and not extended.

**The adoption read at the chosen beta**: SP's export with meta.prior_beta set to the chosen beta (a copy under
`build/rankers/gate/models/`), `rankers/scope.py compare` against P and `rankers/frag3/verdict.py`, as for fix 1: the
adoption rule above. The chosen beta is selected on the same dev reading, so its margin is optimistic (the winner of 15
points); the CASMI read is the independent check.

**The CASMI reads** (after the choice is committed): `rankers/gate/curve.py casmi` over the whole grid (information; no
beta is chosen on it) and `rankers/casmidiag/read_casmi.py` at the chosen beta against S1's and P's served reads, each
logged in `reads.log`.

If adopted, SP is registered at the chosen beta (the variant's `rerank.prior_beta`; its export's meta carries the same
beta) as `merge_rerank_spectral_top300_prior`, a copy of P's variant with SP's model, marked not a submission candidate,
then checked end to end and by the skew check.

## Fix 2: the chosen beta (appended after the dev curve, before any CASMI read of SP)

The dev curve (`curve_dev.{json,md}`, `rankers/gate/curve.py dev` at a83368d; 217 s, peak 12.4 GB) gives the highest
expected board delta against P at p2B 0.2 at **beta = 0.3**: -0.0291 [-0.0387, -0.0190] (the next, beta 0.2: -0.0301;
the choice is inside the grid, not at an end). The adoption read at beta 0.3 follows the rule above (`at_beta.py`
writes `build/rankers/gate/models/rerank_model_spectral_top300_prior.json`; `rankers/scope.py compare` to
`compare_fix2.{json,md}`; `rankers/frag3/verdict.py` to `verdict_fix2.json`); then the CASMI curve over the grid
(`results/benchmark/casmi2022/gate_curve.{json,md}`) and the CASMI read at beta 0.3 (`gate_fix2_read.{json,md}`),
each logged in `reads.log`.
