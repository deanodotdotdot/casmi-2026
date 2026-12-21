# Gate columns and the prior as a knob (4 November 2026)

Branch `rankers-gate`, from `casmi-diagnostics` at 209a2d3, main (59fadc7) merged in before the first heavy job. Two
attacks on the trade every dev read shows: a change that gains on would-be-B molecules (the answer an undocumented
tier-B PubChem row, read through the regrouped tables) loses on would-be-A ones (a documented, biology-linked tier-A
row), because one ranking function mixes the prior evidence (tier, documentation, S4's order) with the spectral evidence
and no column says which population a molecule belongs to. Both are read against **the current recipe** P =
`combined3_regroup_top300_poolstruct` (public 0.404, CASMI 0.362 on the 392 new molecules) on the GLACIER-clean dev
molecules, under the rules of `rules.md`, written and committed before the reads they govern. Every number below names
its file.

**In short.**

- **Fix 1, the gate columns, is not adopted.** Seven per-list columns from the assembled feature matrix do separate the
  populations (on tier 1's board pairing the physics margin of the best tier-A over the best tier-B candidate has AUC 0.15
  for "the answer is tier B"), but the stacked trees barely use them (0.6 % of the gain) and the read loses: board delta
  at p2B 0.2 -0.0064 [-0.0111, -0.0014], the regrouped tables -0.014 and -0.031, would-be A -0.012, class 1 +0.007. CASMI
  says the same: -0.015 [-0.029, -0.001] on the new molecules against P, -0.031 on the PubChem-only ones.
- **Fix 2, spectral + beta x prior, is not adopted, and its curve is the finding.** A tree model without any column
  that embeds S4's prior, plus beta times a fixed documentation prior, never reaches P at a tier-B share of 0.1 or more:
  at beta 0 it matches P on the regrouped tables (-0.004 kept, +0.009 resampled) but loses 0.29 on would-be A; at beta
  0.75 to 1 it matches P on would-be A and gains 0.02 on class 1 but loses 0.38 to 0.50 on the regrouped tables. P holds
  both ends at once (would-be A 0.847 and regrouped 0.605), so **P is not one global mixing**: its trees already apply
  the prior conditionally, better than any single beta of this family. The rule's beta (0.3, the best board at p2B 0.2,
  -0.029 [-0.039, -0.019]) fails; on CASMI it reads -0.045 [-0.064, -0.025] against P.
- **What the user can choose.** Within this decomposition the front is the curve below; at p2B 0 the betas 0.5 to 1.5
  tie with P (+0.002 to +0.006, intervals across zero), at every p2B >= 0.1 P is ahead. On CASMI the spectral model alone
  (beta 0) gains +0.034 [+0.007, +0.057] on the PubChem-only molecules and loses 0.099 on the COCONUT and linked ones.
  Nothing is registered; the finals are unchanged.

## What was built

- **`predict/gate.py`**: the gate, one pure function of a list's rows (`molecule_gate`), constant over the list. Inputs:
  `s4_rank`, `tier_b` and five spectral columns, cast to float32 first (the score tables store float32), the rows put in
  S4's order before anything is summed (so the values never depend on the rows' order). Over S4's first 100:
  - **the physics order**: a fixed sum of z-scores of `ranker_wmean` (the ranker's adduct-weighted mean cosine *before*
    the tier prior: `ranker_score` and `ranker_z` carry the tier factor 0.6), `frag2_precision`, `frag2_weighted`,
    `glacier_cos` (where GLACIER scored) and `analogue_ap`; each z over the rows where the column exists, a missing value
    adding 0; no frag2 loss column (their table is fitted per fold on tier 2);
  - `gate_rho` (Spearman of S4's order against the physics order), `gate_margin_ab` (physics of the best tier-A row minus
    that of the best tier-B row; the reverse margin is its negative, the same split for a tree), `gate_phys_top_a` (the
    physics top is tier A), `gate_s4top_rank` (the physics rank of S4's top), `gate_share_a100` and `gate_share_a_list`
    (the tier-A share of the first 100 and of the whole list: the window's own composition is not in the matrix, so the
    list of S4's first 300 stands for it), `gate_n_near` (rows within 1.0 of the physics best).
  - The tier is the list's own `tier_b`, so a regrouped table's retiered answer is a tier-B row to the gate.
- **`predict/scorers/gate.py`**: the gate as a *matrix scorer*. The scorer contract gained `Scorer.matrix_inputs` and
  `MoleculeInput.matrix` (`predict/scorers/__init__.py`): at serving `Reranker.extra_features` hands a matrix scorer its
  columns of the matrix assembled so far (FEATURES, then the earlier scorers' columns; a scorer listed before one it
  reads is refused), and `rankers/score.py` builds the same columns from the candidate table and the earlier scorers'
  score tables, joined by key (`matrix_inputs`; the manifest records the sources' md5s). Every reader (`rankers/stack.py`,
  `scope.py compare`, `read_casmi.py`, `skew.py`) then joins the gate's score table like any scorer's: one function, both
  paths, nothing to drift.
- **`predict/prior.py`**: the knob. An export may declare a feature subset (`meta.feature_subset.dropped`) and carry a
  documentation prior (`meta.prior`: `{"kind": "linear", "weights": {...}}`); `served_model` wraps it as a `PriorModel`
  whose score is float64(trees' margin) + beta x prior, beta the variant's `rerank.prior_beta` (or the export's
  `meta.prior_beta`, both given must agree). The Reranker wraps its model with it (its features check now accepts the
  declared subset, nothing else), and so do `rankers/scope.py` and `rankers/regroup.py` (`model_of`, through which
  `read_casmi.py` reads), `rankers/skew.py` and `rankers/gate/curve.py`. `rankers/stack.py --drop-features ... --prior-file`
  trains on the subset and writes both into the export.
- **`rankers/gate/`**: `auc.py` (the mechanism check), `prior_fit.py` (the prior), `curve.py` (the beta curve on the dev
  set, tier 2 out of fold and CASMI), `membership_check.py`, `gain.py`, `at_beta.py`, `register.py` (unused: nothing was
  adopted), `stages.sh` and `run.sh` with `memory_watchdog.py` (the casmidiag watchdog with a second limit on the job's
  own tree).
- **Tests** (`tests/test_gate.py`, 10): the gate by hand; bit-for-bit order invariance and float32 inputs; the list's own
  tier (retiering the physics top flips `gate_phys_top_a` and the shares, not the physics order); the scorer contract;
  the table path (score tables in shuffled row order, joined by key) equal to the gate on the matrix; the serving path
  (stand-ins for frag2, glacier and analogue with their real columns, then the gate) equal to the gate on the assembled
  matrix, and a gate listed before its inputs refused; the prior's values, the subset and beta checks; the Reranker's
  lists equal to margin + beta x prior ordered and deduplicated, and `rankers.scope.model_of` wrapping the export
  identically, at beta 0, 0.3 and 50. The suite: 518 passed, 6 skipped (508 before the branch).

## The gate's score tables

`rankers/score.py --scorer gate` on every table of the scope (`build/rankers/gate/scores_<table>.json` records the
sources): `t1_top300` (3,858,335 rows, 20 s), `t1_retier_top300` and `t1_retier_resample_top300` (98,908 each),
`t2_top300` (996,532 rows) and `t2_retier_resample_top300` (194,849) over the 699 GLACIER-clean tier-2 molecules only,
as GLACIER's tier-2 tables are (a first run over all of tier 2 stopped on the rows GLACIER's table lacks, `logs/pipeline.log`
gate_t2 rc=1: the join refuses a missing row), and `casmi_top300` (109,379). `gate_margin_ab` is NaN where a list's first 100 hold one
tier (3.4 % of tier 1's rows, 13.6 % of tier 2's, 19.4 % of CASMI's); every other column is always defined.

## The mechanism check (`auc.{json,md}`, `rankers/gate/auc.py`)

One value per class-2 list, AUC = P(the column is higher on a list whose answer is tier B), 95 % bootstrap over
molecules. The criterion was written in the script before the run: a column separates when its AUC on a tier-1 board
set is outside [0.40, 0.60] with the interval excluding 0.5.

| column | tier 2: plain vs regrouped (699 vs 682; paired share) | tier 1 plain: would-be A vs B (379 vs 230) | tier 1 board: A plain vs B regrouped kept (379 vs 220) | same, all dev (894 vs 232) |
|---|---|---|---|---|
| `gate_rho` | 0.488 [0.484, 0.491] (0.14) | 0.525 [0.480, 0.576] | 0.518 [0.473, 0.566] | 0.514 [0.470, 0.558] |
| `gate_margin_ab` | **0.272** [0.253, 0.293] (0.20) | 0.559 [0.510, 0.608] | **0.148** [0.115, 0.180] | **0.132** [0.104, 0.163] |
| `gate_phys_top_a` | 0.357 [0.340, 0.374] (0.35) | 0.530 [0.487, 0.567] | **0.289** [0.256, 0.321] | **0.264** [0.238, 0.289] |
| `gate_s4top_rank` | 0.632 [0.612, 0.652] (0.63) | 0.513 [0.467, 0.559] | **0.750** [0.711, 0.790] | **0.767** [0.736, 0.802] |
| `gate_share_a100` | 0.492 [0.487, 0.496] (0.09) | 0.439 [0.395, 0.485] | 0.423 [0.378, 0.465] | **0.372** [0.336, 0.408] |
| `gate_share_a_list` | 0.493 [0.488, 0.497] (0.02) | 0.447 [0.401, 0.494] | 0.435 [0.390, 0.479] | **0.388** [0.352, 0.425] |
| `gate_n_near` | 0.500 [0.493, 0.506] (0.49) | 0.452 [0.411, 0.495] | 0.464 [0.421, 0.507] | 0.449 [0.413, 0.488] |
| `analogue_top_sim` (reference) | 0.501 | 0.492 | 0.500 | 0.418 |
| best `lib_best_cosine` of the first 100 (reference) | 0.500 | 0.460 | 0.465 | 0.398 |

The counts-resampled regrouped table reads within 0.003 of the kept one (the gate reads no count). The populations are
separable at the list level, through where the physics puts the tier-B rows: on a regrouped list the physics best is a
tier-B row (median margin -8.3 against +0.16 on would-be A) and S4's top sits at physics rank 28.5 (3 on would-be A). On
the plain would-be-B lists (the answer tier A through the library flag) nothing separates by the criterion (0.44 to 0.56): the gate reads
the answer's tier, not the molecule's documentation. On tier 2, the training rows, the separation is weaker (0.27 and
0.36), and within a molecule the regrouped list's margin is lower than the plain list's in 80 % of pairs.

## Fix 1: the stacked read (`compare_fix1.{json,md}`, `verdict_fix1.json`)

The candidate G = P + gate (`results/rankers/combined3_regroup_top300_poolstruct_gate/stack.{json,md}`; 349 s at 12
threads, peak 17.6 GB): tier-2 out of fold 20/40/40 0.4523 (P 0.4540), the regrouped lists 0.3871 (P 0.3790), refit 326
rounds (P 601; no fit at the 800 cap). Against P over the GLACIER-clean dev molecules:

| reading | n | G - P |
|---|---|---|
| class 1, refs >= 1 | 485 | +0.0069 [-0.0007, +0.0143] |
| class 2, would-be A | 379 | -0.0116 [-0.0226, -0.0013] |
| class 2, would-be B (plain rows, the answer tier A) | 230 | +0.0197 [+0.0027, +0.0369] |
| regrouped, counts kept | 220 | -0.0136 [-0.0315, +0.0060] |
| regrouped, counts resampled | 220 | -0.0307 [-0.0470, -0.0130] |
| tier 2 out of fold, 20/40/40 / regrouped lists | 699 / 682 | -0.0016 [-0.0055, +0.0021] / +0.0081 [-0.0028, +0.0205] |

| expected board delta (regrouped term: mean of kept and resampled) | p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| G - P | -0.0019 [-0.0059, +0.0017] | -0.0041 [-0.0083, -0.0001] | **-0.0064 [-0.0111, -0.0014]** | -0.0086 [-0.0145, -0.0022] |

**Not adopted** (the board at 0.2 is below zero with its interval; would-be A and class 1 pass). The trees put 0.6 % of
their gain on the seven gate columns (`gain_shares.json`: `gate_s4top_rank` 0.37 %, `gate_margin_ab` 0.11 %, the rest
less), against 47 % on `s4_rank` and 13 % on `order_score`: the regrouped lists are a fifth of the class-2 weight, the
gate separates them less on tier 2 than on tier 1, and the trees reach the regrouped lists through S4's columns
already. With so little gain on the gate, much of what separates G from P is the refit itself (another column
sample, 326 rounds against 601), and on the regrouped tables it points the wrong way. The export stays in `build/rankers/gate/models/` (md5 `e98fc4cea227d243ff62b1758341d758`).

## Fix 2: the prior as an explicit knob

**The prior** (`prior_fit.json`, `rankers/gate/prior_fit.py`): a conditional logit over the plain tier-2 class-2 lists of
S4's first 300, the 699 GLACIER-clean molecules (676 lists with an accepted row): **prior(c) = 0.2558 pop(c) - 8.0712
tier_b(c)** (standard errors 0.008 and 0.98; log-likelihood -2,091.9 against -3,770.5 for a uniform list). The tier weight
is large and loosely fixed because the training tier's tier-B answers almost always sit beside a tier-A accepted row of
the same molecule (4.5 % of answer rows are tier B, against 74.6 % of decoys); on all 3,172 tier-2 molecules the fit is
0.2618 and -8.8884 (not used). In this prior the tier dominates: at beta 0.3 it costs a tier-B row 2.4 margin units, and
pop only 0.08 per unit.

**The spectral model** SP (`results/rankers/spectral_top300/stack.{json,md}`; 343 s, peak 15.1 GB): P's scorers and
procedure without the eleven columns that embed S4's prior (the tier, the documentation, `s4_rank`, `order_score`, and
`ranker_score`, `ranker_z`, `window_margin`, which carry the tier factor), 81 columns, on tier 2's plain rows only; 740
trees. Its gain sits on the scorers (analogue 60 %, GLACIER 14 %, frag2 11 %, poolstruct 6 %, the 18 FEATURES left 8 %;
`gain_shares.json`), where P's sits on `s4_rank` (48 %).

**The verification that no membership is left** (`membership_check.json`; tier 1's 230 GLACIER-clean would-be-B dev
molecules): the answer is in the plain table's first 300 for 218 and in the regrouped table's for 197 (S4's median
position 1 there, 11 after the retiering). Of the 197 answers in both, 158 have all 81 columns equal and 173 the same
spectral margin. The differences: GLACIER's columns appear or vanish for 21 answers (equal wherever both exist; GLACIER
scores S4's first 100, which hold 214 plain answers but 176 retiered ones), the window and formula group of 3 answers
moved to the fill, one rank and two within-list values of the list around them, and `ranker_wmean` by 6e-17 at most
(`columns_differing_detail`). So without a prior column a
retiered answer *is* the plain answer to the trees: there is nothing for regrouped training rows to teach, and the one
leak is GLACIER's scope, which S4's (prior-ordered) first 100 define. On tier 2 out of fold the regrouped lists read
0.4427 at beta 0 against the plain class 2's 0.4883, the gap of the lists, not of the answers.

**The curve** (`curve_dev.{json,md}`; 217 s, peak 12.4 GB), SP at each beta with the served formula, against P over the
GLACIER-clean dev molecules (n 485 / 379 / 230 / 220 / 220):

| beta | class 1 | would-be A | would-be B (plain) | regrouped kept | regrouped resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| P | 0.9148 | 0.8470 | 0.7589 | 0.6052 | 0.5817 | | | | |
| 0 | 0.8772 | 0.5531 | 0.6586 | 0.6011 | 0.5906 | -0.089 | -0.089 | -0.089 [-0.102, -0.076] | -0.089 |
| 0.05 | 0.8938 | 0.6402 | 0.7124 | 0.5843 | 0.5760 | -0.062 | -0.063 | -0.065 | -0.066 |
| 0.1 | 0.9081 | 0.6985 | 0.7684 | 0.5664 | 0.5557 | -0.043 | -0.046 | -0.049 | -0.053 |
| 0.2 | 0.9277 | 0.7748 | 0.8020 | 0.5365 | 0.5266 | -0.018 | -0.024 | -0.030 | -0.036 |
| **0.3** | 0.9341 | 0.8101 | 0.8220 | 0.4879 | 0.4749 | -0.007 | -0.018 | **-0.029 [-0.039, -0.019]** | -0.040 |
| 0.5 | 0.9419 | 0.8346 | 0.8264 | 0.3954 | 0.3887 | +0.002 [-0.005, +0.010] | -0.019 | -0.039 | -0.059 |
| 0.75 | 0.9380 | 0.8518 | 0.8165 | 0.2224 | 0.2122 | +0.006 [-0.001, +0.013] | -0.032 | -0.070 | -0.107 |
| 1 | 0.9387 | 0.8518 | 0.8076 | 0.1056 | 0.0990 | +0.006 [-0.002, +0.014] | -0.043 | -0.092 | -0.142 |
| 2 | 0.9139 | 0.8288 | 0.7155 | 0.0466 | 0.0444 | -0.005 | -0.060 | -0.115 | -0.170 |
| 3 | 0.8639 | 0.8002 | 0.6345 | 0.0468 | 0.0444 | -0.023 | -0.078 | -0.132 | -0.187 |

(Every beta of the grid, with every paired interval, is in `curve_dev.md`.) Read along the rows: the prior buys would-be A with
the regrouped reading, cheaply at first (beta 0 to 0.3: would-be A +0.26 for regrouped -0.11), then dearly (0.3 to 1:
+0.04 for -0.38); class 1 gains up to beta 0.5 (+0.027 [+0.014, +0.041] against P) and loses beyond 1.5.
No beta reaches P's would-be A and P's regrouped reading at once, which P does: **P sits above the whole front at every
p2B >= 0.1**, and ties its best point at p2B 0. Tier 2 out of fold likes beta 0.5 to 0.75 (20/40/40 0.4317 and 0.4328,
against 0.3603 at beta 0 and P's 0.4540; `curve_dev.md`), the training tier's own taste for the prior.

**The rule's beta and the read** (`rules.md`, appended before any CASMI read; `compare_fix2.{json,md}`, `verdict_fix2.json`):
beta 0.3, read through `rankers/scope.py compare` on the export at that beta (`build/rankers/gate/models/rerank_model_spectral_top300_prior.json`,
md5 `2905bb3da8af7ce200c55b5b23218569`). The compare reproduces the curve's beta-0.3 row exactly (class 1 +0.0192
[+0.0051, +0.0332], would-be A -0.0368 [-0.0579, -0.0163], regrouped -0.1173 and -0.1068, board at 0.2 -0.0291
[-0.0387, -0.0190]): the curve's reader and the served formula agree. **Not adopted**: the board at 0.2 is below zero and
would-be A is below -0.03.

**Is the regrouped machinery still needed?** Regrouped *training rows*: not for the spectral model (above: the retiered
answer's columns are the plain answer's). The regrouped *tables* as readings: yes, more than before; the whole curve is
their reading, falling from 0.60 to 0.05 as beta rises, and nothing else in the dev set measures what the prior costs
tier-B answers. And P, whose recipe uses the regrouped training rows, beats the decomposition: whatever P's trees do
with the prior columns plus the regrouped rows is worth more than a single beta.

## The CASMI reads (`results/benchmark/casmi2022/`, each logged in `reads.log`)

| read (against P's served read, 392 new molecules) | new | would-be A (202) | would-be B (182) | eMolecules (29) |
|---|---|---|---|---|
| G (fix 1), `gate_fix1_read` | -0.0152 [-0.0288, -0.0009] | -0.0020 [-0.0219, +0.0180] | -0.0305 [-0.0483, -0.0125] | -0.0175 [-0.0595, +0.0101] |
| SP at beta 0.3 (fix 2), `gate_fix2_read` | -0.0448 [-0.0640, -0.0246] | -0.0159 [-0.0440, +0.0134] | -0.0788 [-0.1067, -0.0526] | +0.0133 [-0.0378, +0.0670] |

Against S1's served read: G +0.0159 [+0.0061, +0.0257] on the new molecules (P's own gain over S1 is +0.031), SP at 0.3
-0.0136 [-0.0324, +0.0046]. Both CASMI reads point the way the dev reads did, on the same populations: G loses where the
answer is a PubChem-only row (the regrouped tables' proxy), SP at 0.3 loses there most.

**The CASMI curve** (`gate_curve.{json,md}`, information: no beta was chosen on it). The new molecules read 0.327 to 0.331
for beta 0 to 0.1 and fall beyond (0.317 at 0.3, 0.244 at 1), all below P's 0.362. At beta 0 the spectral model gains
on the PubChem-only molecules (0.296 against P's 0.262, +0.0338 [+0.0073, +0.0572]) and loses 0.099 on the COCONUT and
linked ones (0.368 against 0.467); by beta 0.075 the PubChem-only gain is gone. The CASMI front lies below P everywhere
on the new molecules too, with its beta-0 end the one place where a prior-free order beats P on a group.

## Skew check

Nothing was adopted, so nothing was registered and no end-to-end run or skew check was made (the rule asks for them
only for an adopted candidate). What carries the train/serve equality instead: the tests of both paths
(`test_table_path_equals_the_matrix`, `test_serving_path_passes_the_assembled_matrix`,
`test_reranker_serves_margin_plus_beta_prior_and_the_readers_agree`), and the existing variants are unchanged by the
serving code (no variant has a matrix scorer, a subset or a prior; `served_model` returns their model itself).

## Memory and time (`logs/`: the watchdog traces and the pipeline log, copies of `build/rankers/gate/`)

Every job alone under `rankers/gate/run.sh` (36 GB of python machine-wide, 5 s samples; the job's own tree at 8 GB for a
light job, 36 GB for a heavy one, each heavy job started after `ps` showed no other heavy process; none killed).

| job | seconds | peak (job's tree) |
|---|---|---|
| gate score tables: t1 / t2 / t1 retier, t1 retier resample, t2 retier resample, CASMI | 20 / 10 / 5 each | 2.3 / 2.0 GB / under the 5 s sampling |
| the AUC check / the prior's fit | 15 / 5 | 1.3 GB / under the sampling |
| **fix 1 stacked run** (12 threads) | 349 | **17.3 GB** |
| fix 1 compare | 182 | 11.3 GB |
| fix 1 verdict / CASMI read | 5 / 5 | under the sampling |
| **fix 2 stacked run** (12 threads) | 343 | **14.8 GB** |
| fix 2 dev curve | 217 | 12.1 GB |
| fix 2 compare at beta 0.3 | 197 | 11.9 GB |
| fix 2 CASMI curve / CASMI read / membership check | 10 / 10 / 5 | 1.4 / 1.4 GB / under the sampling |

Jobs of 5 s or less end before the watchdog's first sample of the job (it sees the tree at 0.03 GB); their python
totals stay under 3.4 GB machine-wide in every trace.

## Deviations and notes

- **The gate's window share is the list's.** The brief asked for the tier-A share of the window; the matrix holds the
  list (S4's first 300), not the window (median 2,300 rows), so `gate_share_a_list` is over the list.
- **One margin column, not two.** The reverse margin (best tier B over best tier A) is the negative of
  `gate_margin_ab`: the same split for a tree.
- **The physics order uses `ranker_wmean`, not `ranker_z`.** `ranker_z` is the z of the score after the tier factor 0.6,
  so it is not physics-only.
- **Tier 2's gate tables cover the 699 GLACIER-clean molecules**, GLACIER's own coverage; the gate refuses a row
  without its inputs rather than read a missing GLACIER row as "not scored".
- **The mechanism check's tier-2 set** is the 699 GLACIER-clean molecules only (the script was edited for this before
  its first run, when the tier-2 tables turned out to hold only them).
- **The prior's form** follows the brief's example (a logistic-calibrated log-odds from pop and the tier flag fitted on
  tier 2), as a conditional logit over lists; its tier weight is large and loosely fixed (above), which makes this
  beta mostly a tier knob.
- **Three spectral columns were dropped beyond the brief's list** (`ranker_score`, `ranker_z`, `window_margin`): each is
  computed from the tier-adjusted score.
- **GLACIER's scope leaks S4's prior into the spectral model**: it scores only S4's first 100 positions, so a retiered
  answer pushed below 100 loses its GLACIER columns (21 of 197 in the membership check). Kept, as P keeps it.
- **The second CASMI log line carries `331d160-dirty`**: the first line of the same pair had just appended to the
  tracked `reads.log`; no code differed from 331d160. The CASMI curve's markdown table was re-rendered from its JSON after
  a header fix (`gate_curve.md`; no number changed, nothing re-read).
- **G's export is not in `predict/`**, nor SP's; `rankers/gate/register.py` exists for an adopted candidate and was not
  run.
- **Attribution.** Commits end with `Co-Authored-By: Claude Fable 5.1`, as the repository's README and the brief say.

## What is left

1. **The prior's shape, not its weight.** Fix 2 shows a single beta on this prior cannot match P. Two shapes were not
   tried (one candidate per read): S4's own term (z-score + 0.15 pop with the tier factor on the score) and a pop-only
   prior with the tier left to the spectral evidence; either moves the front, and only a dev read can say whether it
   reaches P.
2. **A conditional beta.** P's advantage over the front is a prior applied conditionally. The gate is the natural
   condition, and the gate's AUCs say it can tell the populations apart at the list level: beta as a function of the
   gate (for instance beta high when the physics top is tier A, low when it is tier B), fitted on tier 2's plain and
   regrouped lists, is the combination of the two fixes this branch did not run.
3. **The beta-0 end on PubChem-only molecules.** On CASMI the prior-free order gains +0.034 on the 182 PubChem-only
   molecules against P and loses 0.10 on the others. A test whose class 2 is mostly undocumented PubChem would favour it;
   the board's p2B is the user's estimate to make, and the curve is the number to read it against.
