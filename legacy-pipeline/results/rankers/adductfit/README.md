# adductfit: can the candidate form the observed ions? (en-adduct, 6 November 2026)

Branch `lab/en-adduct`, base `2b4bbd3`. The scorer is `predict/scorers/adductfit.py` (version 1) with its likelihood
table `predict/scorers/adductfit_params.json`; the scripts are in `rankers/adductfit/`; the tests in
`tests/test_adductfit.py`. Pre-registrations: [stage 1](PREREGISTRATION.md) (commit `dd3efcd`) and
[stage 2](PREREGISTRATION_STAGE2.md) (commit `73641bd`), each committed before its reading.

## The question

Each test spectrum names its adduct. Whether a structure forms `[M-H]-`, `[M+NH4]+` or `[M+Cl]-` depends on its
ionisation energetics (an acidic site, a site whose proton affinity exceeds ammonia's, oxygens for a metal, a hydroxyl
to leave as water), and same-formula isomers can differ in exactly these groups. adductfit scores, per candidate, how
plausibly it forms each adduct observed for its molecule.

## The data (`describe.json`, no answers read)

- **Tier 2** (3,172 molecules, 19,614 spectra): all ten test adducts occur, and nothing else. 1,953 molecules (61.6 %)
  have more than one distinct adduct, and 1,458 have both polarities. Molecules per adduct: `[M+H]+` 2,597, `[M-H]-`
  1,641, `[M+Na]+` 951, `[M+NH4]+` 512, `[M+K]+` 364, `[M+CH2O2-H]-` 362, `[M+Cl]-` 264, `[M-H2O+H]+` 254,
  `[M-2H2O+H]+` 31, `[M-H2O-H]-` 29.
- **Tier-1 dev** (2,146 molecules, the final slice dropped before counting; 5,238 spectra): 2,072 molecules (96.6 %)
  have an `[M+H]+` spectrum and 1,682 (78.4 %) have only `[M+H]+`. 418 (19.5 %) have more than one adduct. Only 85
  have `[M-H]-`, and only 104 have any negative spectrum at all. The gnps slice (1,958 molecules) has no negative
  spectrum.
- **The consequence**, stated before any reading: the test-like set is almost all `[M+H]+`, so an adduct feature can
  only help there through what it says about `[M+H]+` (and `[M+Na]+`, 336 molecules). Tier 2 has the negative and
  minor adducts on which the chemistry is most specific.

## The rules (the module docstring has them exactly)

27 SMARTS groups (tested on 50 probe molecules) give each candidate a proton-affinity class (3: amine, amidine or
guanidine, pyridine-like N, at or above ~900 kJ/mol; 2: amide, aniline, imine, N-oxide, sulfoxide, phosphoryl, ~850-900;
1: other O/N/S; 0: none), an acidity class (strong acids, weak acids, other X-H, none), the hydroxyls that can leave
as water and the activated ones, oxygen pairs 3 or 4 bonds apart (chelation), neutral donors, and the net charge. A
capability in {0, 1/3, 2/3, 1} per test adduct follows from them; for example `[M+NH4]+` is 0 when a site above
ammonia's proton affinity would take the proton, and `[M+Cl]-` is low when a strong acid would deprotonate instead.
The columns are the minimum over the molecule's observed adducts (the primary), the mean, the ten per-adduct values,
a naive-Bayes likelihood version (`llr`) and its adduct-specific part (`llr_spec`), and rank, z and gap within the
same-formula group: 23 columns.

## Stage 1: does it separate isomers? (`stage1.json`, `stage1.md`)

Tier 2, class 2, S4's first 100; 3,017 of the 3,172 molecules have an answer and a same-formula rival. The likelihood
columns are out of fold (the stack's five folds). Bootstrap over molecules, 2,000 resamples, seed 0.

| column | discriminating share (of 3,172) | auc_within [95 %] |
|---|---|---|
| **`cap_min` (primary)** | **0.7336** | **0.5531 [0.5468, 0.5594]** |
| `cap_mean` | 0.8165 | 0.5675 [0.5599, 0.5748] |
| `llr` | 0.9379 | 0.5659 [0.5566, 0.5754] |
| `llr_spec` | 0.9379 | 0.5860 [0.5768, 0.5945] |
| `cap_mh` (`[M-H]-` only) | 0.4710 | 0.5375 [0.5321, 0.5429] |
| `cap_h` (`[M+H]+` only) | 0.4029 | 0.5087 [0.5041, 0.5135] |
| the contrastive ranker | | 0.9218 [0.9159, 0.9278] |

**The gate passes:** auc_within 0.5531 >= 0.53 with its lower limit above 0.5, and the discriminating share 0.7336 >=
0.20.

- **By adduct (primary):** `[M+CH2O2-H]-` 0.5880, `[M-H2O+H]+` 0.5756, `[M-H]-` 0.5696, `[M+Cl]-` 0.5608, `[M+H]+`
  0.5443, `[M+NH4]+` 0.5352, `[M+Na]+` 0.5188, `[M+K]+` 0.4997 [0.4815, 0.5169]. One adduct 0.5463 against several
  0.5573; gnps 0.5585 against the other sources 0.5518 (the gnps labels are no worse here).
- **The chemistry reads the right way where the adduct is specific** (`stage1.json`, `likelihood_rates_in_sample`,
  answer against rival): under `[M-H]-` strong acids 0.35 against 0.27 and weak acids 0.67 against 0.56; under
  `[M-H2O+H]+` a leaving hydroxyl 0.84 against 0.66 and an activated one 0.37 against 0.23; under `[M+CH2O2-H]-` and
  `[M+Cl]-` the answers carry fewer strong acids (0.10 against 0.15, 0.14 against 0.19) and more donors; under
  `[M+NH4]+` fewer strong bases (0.02 against 0.05), as ammonia's proton affinity predicts.
- **But not under `[M+H]+`:** answers carry a strong base at 0.38 against their rivals' 0.37; `cap_h` reads 0.5087.
  This is the adduct of 96.6 % of tier-1 dev.
- **The ranker is already right where the rule is:** on the 43,222 (answer, rival) pairs the primary orders for the
  answer, the contrastive score orders 0.9641 [0.9582, 0.9701] of them for the answer too; on ties 0.9138, and on the
  21,249 pairs the primary orders for the rival 0.9461. The rule's correct calls fall mostly where the ranker needs no
  help.

## Stage 2: does it add to the champion's trees? (`stage2.json`, `stage2.md`, `cost.json`)

**The verdict, by the pre-registered rule: not worth a follow-up.** The expected board delta at a tier-B share of 0.2
is positive in both required comparisons, but neither interval stays at or above 0.

### What was run

- **The tables** (`rankers/adductfit/tables.py`; `build/rankers/adductfit/blocks/blocks.json`): adductfit on every
  row of the bundle's five candidate tables (3,135,032 tier-1 dev rows, 996,532 + 194,849 tier-2 rows), with the
  shipped table `predict/scorers/adductfit_params.json` (3,017 tier-2 molecules). The tier-2 out-of-fold blocks join
  the bundle's frag2 OOF columns with adductfit's columns scored with tables fitted on each source fold's training
  molecules; those five tables are identical to stage 1's fold tables. Only the five likelihood columns differ from the
  full block. A test checks that the block builder returns exactly what the serving scorer returns.
- **The two refits** (`rankers/adductfit/refit.py`; `build/rankers/adductfit/fit_{base,adductfit}/`): the recipe's
  `stack_fit.train` on the bundle's 699 GLACIER-clean tier-2 molecules, XGBoost threads 12 for both arms. The base
  took 720 rounds and 2,803 s; the candidate (115 features) 774 rounds and 2,781 s, run side by side on 12 CPUs.
  `lab run` on the recipe's own `fit` stage fails on this bundle (below), hence the wrapper.
- **The dev readings:** the recipe's `predict` and `evaluate` stages with the refit models and the adductfit block as
  file inputs (`experiments/en-adduct.json`, `rankers/adductfit/base_refit.json`; registered serving of the
  champion's method), plus candidate against base through the same `evaluate` adapter
  (`rankers/adductfit/stage2.py cross`). The selection is 1,619 dev molecules: class 1 with references 485, would-be A
  379, would-be B 230.

### The readings (paired differences, the evaluator's 95 % intervals)

| comparison | class 1 refs | class 2 A | class 2 B | regrouped kept | regrouped resampled |
|---|---|---|---|---|---|
| candidate − champion | −0.0048 [−0.0125, +0.0028] | −0.0052 [−0.0191, +0.0083] | +0.0038 [−0.0121, +0.0199] | +0.0184 [+0.0042, +0.0326] | +0.0216 [+0.0086, +0.0352] |
| base refit − champion | −0.0070 [−0.0143, −0.0003] | −0.0106 [−0.0214, −0.0011] | −0.0011 [−0.0167, +0.0135] | +0.0085 [−0.0055, +0.0229] | +0.0043 [−0.0099, +0.0190] |
| **candidate − base refit** | +0.0022 [−0.0045, +0.0086] | +0.0054 [−0.0062, +0.0175] | +0.0049 [−0.0085, +0.0187] | +0.0098 [−0.0037, +0.0223] | +0.0173 [+0.0044, +0.0312] |

Expected board delta (`rankers.realistic.board_reading`, regrouped term "kept"; 1,000 joint resamples, seed 0):

| comparison | p2B 0 | 0.1 | **0.2** | 0.3 |
|---|---|---|---|---|
| candidate − champion | −0.0024 [−0.0071, +0.0021] | −0.0005 [−0.0054, +0.0044] | **+0.0013 [−0.0041, +0.0068]** | +0.0031 [−0.0032, +0.0096] |
| base refit − champion | −0.0043 [−0.0082, −0.0010] | −0.0034 [−0.0074, +0.0001] | −0.0026 [−0.0073, +0.0019] | −0.0017 [−0.0072, +0.0040] |
| candidate − base refit | +0.0019 [−0.0018, +0.0056] | +0.0029 [−0.0010, +0.0068] | **+0.0039 [−0.0008, +0.0083]** | +0.0049 [−0.0006, +0.0102] |

With the mean regrouped term (kept and resampled) at 0.2: candidate − champion +0.0016 [−0.0038, +0.0070], candidate −
base +0.0046 [−0.0001, +0.0089].

- **Tier 2 out of fold, candidate − base** (the 699 training molecules' plain rows): class 2 −0.0066 [−0.0182,
  +0.0050], class 1 −0.0015 [−0.0100, +0.0074], 20/40/40 −0.0029 [−0.0082, +0.0025]. The training tier, where the
  adducts are richest, shows no gain.
- **The trees' total-gain share** of the 23 columns is 1.46 %. The best column, `llr_z`, takes 0.48 % and ranks 18th
  of 115. The rule columns take almost nothing (`cap_min` 0.01 %, `cap_h` 0.01 %).
- **The pattern of the earlier scorers again** (frag3, iceberg, formula, mist): the columns-only comparison gains
  most on the regrouped would-be-B lists, the only interval clear of 0 (+0.0173 resampled). Class 1 and would-be A
  stay within noise, and the tier-2 out-of-fold reading is slightly negative.
- **The base refit is not the champion.** The same procedure without adductfit reads −0.0070 on class 1 and −0.0106
  on would-be A against the shipped export, both intervals below 0. The recipe reproduces the procedure, not the
  historical 601-tree fit (`docs/workflows/champion-stages.md`). This is why the pre-registered rule also required the
  columns-only comparison.

### Cost on Kaggle (`cost.json`)

A fresh scorer (no structure cache) on 4 processes scores 29,732 candidates of 100 seeded dev class-2 lists in
2.84 s: 95 µs per candidate, pool start-up included. At 6 times the remote's wall time for Kaggle's CPUs (the ratio
the ICEBERG projection used for the laptop), the placeholder's 400 molecules x 300 candidates cost about 69 s against
the 2,500 s budget. Cost is no obstacle. The structure step is 0.28 ms per structure per CPU
(`build/rankers/adductfit/structures_timing.json`, 271,403 structures).

## Eligibility

Nothing external was downloaded. The scorer uses RDKit (BSD-3-Clause, already in the shared environment) and the
benchmark's own tier-2 labels for its likelihood table. No model, no library spectra and no CASMI data are used.

## Limits

- **The capability levels are hand-set** (0, 1/3, 2/3, 1 from proton-affinity and acidity classes), not computed
  energies. A computed proton affinity or acidity is the obvious next step. It is unlikely to change the conclusion
  under `[M+H]+`, though: the answers' strong-base rate there equals their rivals' (0.38 against 0.37).
- **Tier-1 dev is 96.6 % `[M+H]+`**, so the dev readings cannot see the negative-mode signal stage 1 found. If the
  hidden test resembles tier 1, that signal has little room; if it resembles tier 2's adduct mix, it has more.
- **The refits deviate from `lab run` in one respect, identically in both arms:** the population check (below). Both
  arms ran with `OMP_NUM_THREADS=12`. XGBoost used about 2 threads under the session's stale `OMP_NUM_THREADS=2`
  despite `nthread` 12, so the first attempts were stopped and rerun
  (`build/rankers/adductfit/logs/*_aborted.log`).
- `stage2.json` and `cost.json` record `73641bd-dirty`: they were written from the working tree committed next
  (the stage-2 reader itself, the unused `joined` step removed from `tables.py`, the gain record in `refit.py`).

## Shared-interface notes for the manager

1. **`labtools.stages.stack_fit.run` cannot fit on the current bundle.** It raises "ordinary and regrouped actual
   populations differ" because 17 of the 699 training molecules have no regrouped list. The legacy
   `rankers.regroup.Augmented` it reproduces accepts regrouped molecules that are a subset of the ordinary ones. A
   subset check in `run()` would make the champion-training recipe runnable; `rankers/adductfit/refit.py` shows the
   change.
2. **Recipe overrides can replace stages but not add them**, so a new scorer's blocks enter as file inputs. A recipe
   parameter for extra scorer stages would let `lab run` produce and bind them.
3. **`export_xgb` drops split gains.** The refit wrapper records `total_gain` in `training.json`; the stage producer
   could do the same.
4. **`OMP_NUM_THREADS` caps XGBoost below `nthread`** in this environment. Agents re-pinned to more CPUs keep the old
   value, which silently changes a fit's effective thread count.
5. **The base refit reads below the shipped champion on class 1 and would-be A** (table above). Anyone comparing a
   refit candidate against the champion directly should expect this offset.
