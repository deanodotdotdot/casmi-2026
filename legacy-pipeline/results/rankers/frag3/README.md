# frag3: frag2's recorded next steps (3 November 2026)

Branch `frag3`, from `main` at `b887801`. The scorer is `predict/scorers/frag3.py` (frag2's enumeration, groups, spectra and
matching imported from `predict/scorers/frag2.py`, which is unchanged), its loss tables `predict/scorers/frag3_losses.json`
and `build/rankers/frag3/frag3_losses_fold{k}.json`, its scripts `rankers/frag3/`, its outputs `build/rankers/frag3/`.
The four improvements are the ones `results/rankers/frag2/README.md` ("What I would do next") recorded:

- **(a)** `loss_nb` with the rival rates fitted among the answer's first 5 same-formula rivals in S4's order;
- **(b)** pairwise peak differences as losses (sequential sugar losses, disaccharide units, the C2H4 step of alkyl chains,
  common fatty acids);
- **(c)** depth-3 ring fragments (a ring opening plus one acyclic cut), and retro-Diels-Alder cuts of the aromatic
  O-heterocycles that frag2's ring rule never cuts (below);
- **(d)** per-adduct carriers: [M+NH4]+ fragments after the loss of NH3, and whether [M+Na]+ and [M+K]+ need rules of
  their own.

**In short** (written after the reads; the sections below hold every number). On tier 2, (a) the top-5 rival rates
were dropped (out-of-fold AUC 0.6068 against frag2's 0.6105), (b) the pairwise losses kept (0.6231 against 0.6105 with
frag2's losses), (c) depth 3 dropped but retro-Diels-Alder cuts of the RDKit-aromatic O-heterocycles, which frag2 never
cut, kept (weighted, precision and coverage 0.7842, 0.7903 and 0.7709 against 0.7756, 0.7862 and 0.7578), (d) kept by
small margins (NH4+ as an extra carrier of [M+NH4]+; the metal alone for [M+Na]+ and [M+K]+). frag3 costs 0.376 ms per
candidate on 4 laptop processes, 271 s projected on Kaggle against a budget of 1,800 s. Stacked on the submitted recipe S1
it lifts the regrouped readings (+0.0137 kept, +0.0229 resampled) but loses class 1 (-0.0078) and would-be A (-0.0109);
the expected board delta at a tier-B share of 0.2 is -0.0009 [-0.0064, +0.0049], so by the pre-registered rule it is
**not adopted** and nothing is registered. S1's served lists are unchanged (30 of 30 under class2 and class1). A second
iteration ("Second iteration", below) tried frag3's columns in place of frag2's (R: level with S1, board at 0.2 -0.0022
[-0.0061, +0.0016]) and S1 plus only the RDA and pairwise-loss columns (A: -0.0040 [-0.0101, +0.0017]); neither passes
its pre-registered rule, so nothing is registered.

**Worker counts must be passed explicitly.** `PYTHON_CPU_COUNT` is inert on this venv's Python 3.12 (only Python 3.13
reads it): `os.cpu_count()` stays 16 whatever it says, so a job that sizes its pool from the CPU count runs 16 workers.
Every job here passes its count (`--processes 6`, `--threads 6`, `cost.py --processes 4`); see Deviations for the two
runs that did not.

## Pre-registered rules (written and committed before any reading they govern)

### The single-column decisions (tier 2, class 2)

Read by `rankers/frag3/explore.py` on tier 2's class-2 lists (all 3,172 molecules, S4's first 100,
`build/merge/rerank_t2.parquet`, the table frag2's own readings used), with `rankers/frag2/explore.py`'s measures. **The
deciding reading is the within-group AUC** (`auc_within`: the chance the answer beats a random same-formula rival, ties
half); the hard pairs, the within-formula MRR, S5's near misses and the AUC against the answer's first 5 rivals are
reported beside it. A fitted column (a loss table) is read **out of fold**: each molecule scored with the table fitted on
the other four folds of `rankers/folds.py` (`build/rankers/hygiene/folds_t2.json`), and frag2's `loss_nb` likewise with
its own per-fold tables (`build/rankers/hygiene/frag2_losses_fold{k}.json`).

- **(a)** is kept if `frag3_loss_nb` (top-5 rival rates, out of fold) has a higher AUC than `frag2_loss_nb` (out of fold).
- **(b)** is kept if the naive-Bayes score over frag2's losses and the pairwise ones together (the loss part with (a)'s
  table if (a) is kept, else the whole-group table, i.e. frag2's; the pairwise part fitted the same way) has a higher AUC
  than the loss part alone. Since the loss part is at least frag2's (by (a)'s rule), a kept (b) is also above
  `frag2_loss_nb`. (b)'s columns are `pair_nb` with its rank and gap and `pair_loss`, kept or dropped together.
- **(c)**: among the settings `c_depth3`, `c_rda`, `c_rda_depth3`, `c_all` and `c_all_w1` of `explore.py`, the one with
  the highest mean AUC over the three measures (the kind-weighted explained share `frag3_weighted`, `frag3_precision`, the
  weighted coverage `frag3_cover_w`) is chosen; (c) is kept if at least two of its three are above frag2's
  corresponding columns (`frag2_weighted`, `frag2_precision`, `frag2_cover_w`). `ring_cover` and `explained` are reported
  and ship with (c).
- **(d)**: the same rule over the tier-2 molecules with at least one [M+NH4]+ spectrum: the best of `d_mh`,
  `d_nh4carrier` and `d_mh_nh4carrier` (by the mean of the three AUCs), kept if at least two of its three are above
  frag2's on the same molecules. [M+Na]+ and [M+K]+ the same way (`na_metal`, `na_proton` and `k_metal`, `k_proton`
  against frag2's "both" carriers, on the molecules with a spectrum of that adduct); a passing rule is adopted with (d).
- If (c) is dropped and (d) kept, frag3 ships `explained`, `weighted`, `precision` and `cover_w` on frag2's fragments
  with (d)'s rules; if both are dropped, frag3 has no fragment columns.
- An improvement that is dropped is said so here, with its reading.

### The Kaggle budget

frag3 may take **30 minutes on Kaggle for 400 molecules at scope 300**, projected as the laptop's seconds per candidate
(`rankers/frag3/cost.py`: 40 seeded dev molecules, their first 100 against their first 500 keys, a fresh scorer,
`PYTHON_CPU_COUNT=4`, the way `results/rankers/scope/README.md` measured frag2) x 6 (Kaggle against the laptop) x 400 x
300. Over budget, the enumeration is capped (`RING3_MAX_HEAVY` lowered by 10 heavy atoms at a time, then depth 3 off)
until it fits. A first draft measured 0.30 ms per candidate, 218 s projected (`build/rankers/frag3/cost_draft1.json`;
frag2 0.13 ms in the same run).

### The stacked test and its adoption rule

S1's recipe exactly as `results/rankers/scope/README.md` records it (`rankers/scope_phase2.sh`, stage `stack_regroup`),
with frag3 appended to the scorers:

```
rankers/stack.py --scorers frag2 glacier analogue frag3 --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300 \
    --max-rounds 800 --threads 6 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_frag3 --export
```

(6 XGBoost threads against S1's 12: the compute cap of this brief; recorded as a deviation.) frag3's tier-2 out-of-fold
rows take frag3's per-fold tables, as frag2's take frag2's. **The read**: `rankers/scope.py compare --pair
combined3_regroup_top300_frag3 300 combined3_regroup_top300 300` against S1's exported model
(`predict/rerank_model_combined3_regroup_top300.json`, md5 `df7fe8ef0e253916777e1e92dc8cae2c`) over the GLACIER-clean dev
molecules (`build/rankers/regroup/dev_glacier_clean.txt`, tier 1 without the final slice, md5
`17a8b76f9649527754297aaee448260f`, never read): class 1 (refs >= 1), would-be A, would-be B, the regrouped tables (kept and
resampled), the expected board delta at p2B 0, 0.1, 0.2 and 0.3 (p1 0.19, p2A 0.28, the regrouped term the mean of the two
tables, joint bootstrap). **frag3 is adopted if the expected board delta at p2B 0.2 is above zero with its 95 % interval
above zero, and the would-be-A and class-1 differences are both >= -0.03** ("within 0.03 of S1": a loss of at most 0.03;
a gain is never a reason to reject). The control, information only: S1's recipe retrained at 6 threads without frag3
(label `combined3_regroup_top300_t6`), paired the same way, separates the thread count from frag3. Adopted, it is
registered as `merge_rerank_combined3_regroup_top300_frag3` with S1's kaggle block and checked end to end
(`benchmark/baselines.py ... --tiers 1 --processes 6`, then `rankers/skew.py`: 0 molecules differing, a consistency
check), and frag3's time in that run is recorded for the Kaggle projection.

## The four improvements: readings and decisions (tier 2 class 2)

`rankers/frag3/explore.py` (`explore_t2.json`, 846 s on 6 processes) then `rankers/frag3/decide.py`
(`decisions.json` and `decisions.md`, the full tables with the hard pairs, the top-5 AUC and the within-formula MRR). Two
checks first: frag3's matching with frag2's fragments and rules (`k123`) reproduces frag2's `explained`, `weighted`,
`precision` and `cover_w` exactly on all 315,502 class-2 rows, and the whole-group refit reproduces frag2's shipped loss table and,
per fold, frag2's fold tables (`frag3_loss_nb_whole_oof` reads 0.6105, as `frag2_loss_nb_oof`). frag2's own columns
reproduce its recorded readings (`weighted` 0.7756, `precision` 0.7862, `cover_w` 0.7578, `explained` 0.7621).

| improvement | frag3's column(s) | AUC | frag2's column | AUC | decision |
|---|---|---|---|---|---|
| (a) top-5 rival rates | `loss_nb` out of fold | 0.6068 | `frag2_loss_nb` out of fold | 0.6105 | **dropped** |
| (b) pairwise losses | frag2's losses + the pairwise ones (whole group, out of fold) | 0.6231 | the same without the pairwise part (= `frag2_loss_nb`) | 0.6105 | **kept** |
| (c) depth 3 alone (`c_depth3`) | weighted / precision / cover_w | 0.7745 / 0.7656 / 0.7681 | the same of frag2 | 0.7756 / 0.7862 / 0.7578 | fails (1 of 3) |
| (c) chosen: RDA cuts (`c_rda`) | weighted / precision / cover_w | 0.7842 / 0.7903 / 0.7709 | | 0.7756 / 0.7862 / 0.7578 | **kept** (3 of 3) |
| (d) [M+NH4]+ (512 molecules): NH4+ carrier | weighted / precision / cover_w | 0.7748 / 0.7929 / 0.7385 | | 0.7724 / 0.7895 / 0.7374 | **kept** (3 of 3) |
| (d) [M+Na]+ (951): Na+ alone | | 0.7312 / 0.7455 / 0.7168 | | 0.7303 / 0.7437 / 0.7140 | **kept** (3 of 3) |
| (d) [M+K]+ (364): K+ alone | | 0.7545 / 0.7655 / 0.7225 | | 0.7487 / 0.7635 / 0.7107 | **kept** (3 of 3) |

- **(a) is dropped.** Fitting the rival rates on the answer's first five same-formula rivals does not beat frag2's
  whole-group table out of fold (0.6068 against 0.6105; in sample 0.6105 against 0.6124). Against the first five rivals
  alone it is marginally ahead (0.5759 against 0.5737), but the rule reads the whole group. `frag3_loss_nb` and its rank
  and gap are not shipped (`RIVALS_TOP` None).
- **(b) is kept,** fitted on the whole group as the rule says once (a) is dropped. Alone the pairwise score is weak
  (0.5358 out of fold), but added to frag2's loss score it lifts the AUC by 0.0126 and the hard pairs from 0.344 / 0.239 to
  0.393 / 0.269 (prefers the answer / the rival). The signal is in the sequential hexose loss (observed in 565 molecules:
  answer 0.397 against rival 0.318 can lose it), the disaccharide units (hexose + deoxyhexose 0.329 against 0.183,
  hexose + pentose 0.306 against 0.144) and the C16 and C18 acids and ketenes (C18:0 acid 0.233 against 0.065; 41 to 75
  molecules each); the C2H4 step is observed in 2,295 of 3,015 molecules and carries nothing (0.355 against 0.378).
  Shipped: `pair_nb`, its rank and gap, and `pair_loss`.
- **(c): depth 3 is dropped, the RDA cuts are kept.** A ring opening plus one acyclic cut (kind 5; kinds 4 to 6 together
  add 56 to 67 fragments per structure to frag2's 67 to 70 in the draft's cost sample, `cost_draft1.json`) lowers the
  explained share (0.7484 against 0.7621) and the precision (0.7656 against 0.7862), and every setting with the depth-3
  kinds reads below the same setting without them on both (`c_rda_depth3` 0.7658 / 0.7859 and `c_all` 0.7560 / 0.7685
  against `c_rda`'s 0.7702 / 0.7903). (An interpretation, not measured: the extra ions match rivals' peaks about as often
  as the answer's.) What does help is a finding of the build: RDKit aromatizes the 4-pyranone C ring of flavones, flavonols and
  isoflavones (and coumarins, anthocyanidins, furans), and frag2 cuts only non-aromatic single bonds, so none of their
  retro-Diels-Alder fragments existed (quercetin's 1,3A+ at m/z 153.018, for one). Cutting the Kekule-single bonds of an
  aromatic ring that holds an oxygen, in pairs, outside ring fusions (`rda_bonds`, kind 4) lifts all three measures, the
  hard pairs most (weighted 0.490 / 0.314 against 0.463 / 0.320, cover_w 0.531 / 0.314 against 0.455 / 0.278). Shipped:
  `explained`, `weighted`, `precision`, `cover_w`, `ring_cover` and the rank and gap of the last four, with `DEPTH3` False
  and kinds 1 to 4. `ring_cover` alone is weak (0.5539: most candidates have few observable ring cleavages); it ships with
  (c) as the rule says.
- **(d) is kept, by small margins.** For [M+NH4]+, frag2's rule already matched the fragments as protonated (the ions after
  NH3 loss); keeping NH4+ as an extra carrier is the setting that reads best (+0.0024 / +0.0034 / +0.0011), while taking
  [M+H]+ as the precursor (`d_mh`) reads level with frag2. For [M+Na]+ and [M+K]+ the answer is yes, they need their own
  rule: the metal alone as the carrier beats frag2's "proton and metal" (Na +0.0009 / +0.0018 / +0.0028 over 951
  molecules, K +0.0058 / +0.0020 / +0.0118 over 364); the proton alone reads below the metal alone for both, and below
frag2's rule on all three measures for Na. The Na margins are within
  what a re-draw of molecules could move, and its hard pairs are a little worse than frag2's (weighted 0.534 / 0.269
  against 0.540 / 0.276); the rule as written keeps it.
- **The shipped setting together** (information, after the decisions: `rankers/frag3/explore.py --settings final`,
  `explore_t2_final.json`; (c)'s RDA cuts with (d)'s three carrier rules, over all 3,172 molecules): `weighted` 0.7859,
  `precision` 0.7919, `cover_w` 0.7736, `explained` 0.7720, each above `c_rda` alone and above frag2's.

## Cost and the Kaggle projection

`rankers/frag3/cost.py --processes 4` (`cost.json`; the depth-3 setting `cost_depth3.json`): 40 seeded dev molecules,
their first 100 (4,000 candidates) against their first 500 (19,052), fresh scorers, 4 worker processes.

| scorer | laptop ms per extra candidate (4 processes) | Kaggle projection, 400 molecules x 300 keys (x 6) | budget |
|---|---|---|---|
| frag2 (same run) | 0.238 | 171 s | |
| **frag3, shipped** (kinds 1 to 4, no depth 3) | **0.376** | **271 s (0.075 h)** | 1,800 s |
| frag3 with depth 3 (kinds 1 to 6) | 0.441 | 318 s | 1,800 s |

The budget never bound, so no cap was needed beyond frag2's own (pairs only up to 60 heavy atoms; depth 3, measured,
at the same 60). frag3 recomputes frag2's structure inside its own (it shares no cache with frag2 by design) and the
ring cleavages for its coverage; its structures are about four fifths of its time (6.66 of 8.04 s at 500 keys), its feature step runs in a persistent
pool of the run's worker count (`PARALLEL_MIN` molecules or more). frag2's 0.238 ms reproduces the scope's 0.239
(`results/rankers/scope/README.md`). The first draft's 0.30 ms per candidate (`cost_draft1.json`) was measured with 16
workers, not 4: `PYTHON_CPU_COUNT=4` has no effect on this venv's Python 3.12 (Deviations).

## Score tables at the submitted scope (`--top 300`)

`sh rankers/frag3/run.sh t1 t1r t1rs t2 t2r folds foldcheck` (run as the copy `build/rankers/frag3/run.sh`; each stage's
log in `build/rankers/frag3/logs/`), every table through `rankers/score.py --scorer frag3 ... --top 300 --processes 6`
(frag3 version 1, the 17 shipped columns). The record with each table's path, md5, rows, molecules and seconds is
`score_tables.json` (`rankers/frag3/tables.py`):

| table | rows | molecules | seconds | md5 |
|---|---|---|---|---|
| `build/rankers/frag3/scores_t1_top300.parquet` (tier 1, all conditions; read on the dev set only) | 3,858,335 | 2,634 | 264 | `75d42854e379cc0d1403d86e71fdf0eb` |
| `scores_t1_retier_top300.parquet` (regrouped, counts kept) | 98,908 | 334 | 24 | `edd4b0bbc5c2dee3db0fd848cd7e0bb6` |
| `scores_t1_retier_resample_top300.parquet` (regrouped, counts resampled) | 98,908 | 334 | 26 | `3e8f3f3aca4a454e8d7d9ba3c0f6fe29` |
| `scores_t2_top300.parquet` (tier 2, all 3,172) | 4,639,949 | 3,172 | 362 | `0b0d4eb5cc59c4bb753bdba17053a220` |
| `scores_t2_retier_resample_top300.parquet` (S1's regrouped training lists) | 901,835 | 3,077 | 216 | `f746b2ad186c65c1b8109b282dbc013c` |
| `scores_t2_top300_fold{0..4}.parquet` | 926,754 / 935,155 / 930,706 / 927,603 / 919,731 | 635 / 634 / 634 / 634 / 635 | 78 to 82 each | `score_tables.json` |
| `scores_t2_retier_resample_top300_fold{0..4}.parquet` | 180,699 / 181,220 / 181,317 / 180,297 / 178,302 | 619 / 614 / 616 / 614 / 614 | 45 to 48 each | `score_tables.json` |

The fold tables take each fold's test molecules with frag3's table fitted without them
(`build/rankers/frag3/frag3_losses_fold{k}.json`, on `build/rankers/hygiene/train_fold{k}.txt`, 2,408 to 2,415 molecules
with a same-formula rival each; their frag2-loss part equals frag2's own fold tables). `rankers/folds.py check --scorer
frag3 --top 300` (`fold_tables_check_top300.json`): the five fold tables cover the 4,639,949 plain and the 901,835
regrouped rows exactly once, and only `frag3_pair_nb` with its rank and gap differ from the full tables (`pair_nb` by at
most 1.40). The shipped table `predict/scorers/frag3_losses.json` is fitted on all 3,015 tier-2 molecules with a
same-formula rival (S4's first 100, as frag2's).

## The standard report (`report_top300_dev.md`, primary `frag3_weighted`)

`rankers/report.py --scorer frag3 --primary frag3_weighted --keep-ids build/rankers/regroup/dev_all.txt --top 300 --label
top300_dev` (`--top` is new: the `_top300` candidate and score tables; each column orders S4's first 300 alone; the
sections' "answer in S4's first 100" means the table's first 300 here). Tier-1 sets over the dev set:

| set | n | S5 | `frag3_weighted` alone | within-formula MRR, S5 / `frag3_weighted` | S5's near misses: `frag3_weighted` prefers the answer / S5's first guess |
|---|---|---|---|---|---|
| class 1, refs >= 1 | 1,011 | 0.8610 | 0.2775 | 0.8828 / 0.3608 | 0.454 / 0.294 (194) |
| class 2, would-be A | 894 | 0.8404 | 0.2218 | 0.8728 / 0.3000 | 0.530 / 0.271 (181) |
| class 2, would-be B | 242 | 0.6986 | 0.3875 | 0.7832 / 0.5197 | 0.568 / 0.159 (88) |
| class 2, regrouped would-be B (kept) | 232 | 0.1863 | **0.3495** | 0.3306 / 0.4794 | **0.741 / 0.083** (193) |
| tier 2 class 2 (secondary) | 3,172 | 0.7462 | 0.2439 | 0.7774 / 0.3020 | 0.400 / 0.270 (1,009) |

As frag2's report found, a fragment column alone beats S5 on the regrouped molecules (+0.1632 [+0.1142, +0.2124]),
where the documentation prior no longer carries the answer, and loses badly everywhere else; in 74 % of S5's regrouped
near misses `frag3_weighted` prefers the answer. (`pair_loss` alone reads high on class 1, 0.3776, only because it is NaN
for a molecule without an observed pairwise loss and NaN ties fall back to S4's order.)

## The stacked test on the submitted recipe

`sh rankers/frag3/run.sh stack control`, the commands of the pre-registered rule (`results/rankers/combined3_regroup_top300_frag3/stack.*`
and `results/rankers/combined3_regroup_top300_t6/stack.*`). Both train on the 699 GLACIER-clean tier-2 molecules and the 682
regrouped lists (query weight 0.5), at the 800-round cap; frag3's tier-2 out-of-fold rows came from its per-fold tables
(the record's `frag3_fold_losses.used`), frag2's from its own.

| run | features | tier-2 out of fold 20/40/40 (base) | regrouped lists out of fold, class 2 | refit rounds; fold rounds |
|---|---|---|---|---|
| S1, as exported (`results/rankers/combined3_regroup_top300/stack.json`, 12 threads) | 29 + 41 | 0.4565 (0.4178) | 0.3509 | 328; 312, 550, 733, 513, 471 |
| S1's recipe at 6 threads (`combined3_regroup_top300_t6`, the control) | 29 + 41 | 0.4565 (0.4178) | 0.3509 | 328 |
| **S1 + frag3** (`combined3_regroup_top300_frag3`) | 29 + 58 | 0.4567 (0.4178) | 0.3408 | 662; 426, 660, 326, 612, 381 |

The control's trees are S1's exported trees exactly (every tree, the base score and the features equal; the export
differs only in the XGBoost config's `nthread` 6 against 12 and the meta's commit and `plain_validation` False against
absent), so the thread count changes nothing and the read below is frag3's effect alone.

**The read** (`rankers/scope.py compare --pair combined3_regroup_top300_frag3 300 combined3_regroup_top300 300 --no-rule
--name compare_s1 --out-dir results/rankers/frag3`: `compare_s1.json` and `.md`; the rule applied by
`rankers/frag3/verdict.py`: `verdict.json`), S1 + frag3 against S1's exported model over the GLACIER-clean dev molecules:

| | class 1, refs >= 1 (485) | class 2, would-be A (379) | class 2, would-be B (230) | regrouped, kept (220) | regrouped, resampled (220) |
|---|---|---|---|---|---|
| S1 | 0.9195 | 0.8373 | 0.7792 | 0.5767 | 0.5400 |
| S1 + frag3 | 0.9117 | 0.8264 | 0.7694 | 0.5904 | 0.5629 |
| difference [95 %] | **-0.0078 [-0.0141, -0.0022]** | **-0.0109 [-0.0232, -0.0005]** | -0.0098 [-0.0268, +0.0062] | +0.0137 [-0.0049, +0.0354] | +0.0229 [+0.0039, +0.0443] |

| expected board delta (regrouped term) | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| **mean of kept and resampled (the rule's)** | -0.0045 [-0.0083, -0.0009] | -0.0027 [-0.0071, +0.0017] | **-0.0009 [-0.0064, +0.0049]** | +0.0010 [-0.0061, +0.0082] |
| kept | -0.0045 [-0.0083, -0.0009] | -0.0032 [-0.0076, +0.0013] | -0.0018 [-0.0074, +0.0041] | -0.0004 [-0.0077, +0.0072] |
| resampled | -0.0045 [-0.0083, -0.0009] | -0.0022 [-0.0065, +0.0022] | +0.0000 [-0.0055, +0.0059] | +0.0023 [-0.0049, +0.0098] |

**The rule: not adopted.** The board delta at p2B 0.2 is -0.0009 with its interval across zero (it needed to be above
zero with the interval above zero); would-be A (-0.0109) and class 1 (-0.0078) are within 0.03 of S1. frag3's evidence
moves the regrouped molecules the right way (+0.014 kept, +0.023 resampled, the latter's interval above zero) but costs a
significant 0.008 to 0.011 on the documented molecules, and the two cancel at every tier-B share from 0 to 0.3. So
`merge_rerank_combined3_regroup_top300_frag3` is **not registered**, no skew check or end-to-end run was made, and no
Kaggle time was measured beyond `cost.py`'s projection. The exported model is kept outside `predict/` (so that it does not
ship in `code.zip`): `build/rankers/frag3/models/rerank_model_combined3_regroup_top300_frag3.json` (md5
`ecdc4b1f633dd03008e28d3df102e9ad`, the md5 `compare_s1.md` records); to reread, pass it with `rankers/scope.py compare
--model combined3_regroup_top300_frag3=build/rankers/frag3/models/rerank_model_combined3_regroup_top300_frag3.json`. The
control's export is beside it. Nothing was tuned on the read: there is one stacked run with frag3, as pre-registered.

A reading for the next step, not a decision: on tier 2 the stacked frag3 model is level with S1 out of fold (0.4567 against
0.4565) and lower on the regrouped lists out of fold (0.3408 against 0.3509), with twice S1's refit rounds (662 against
328); 17 more columns on 699 training molecules look like more than the trees can use without losing the documented
molecules. The RDA columns' single-column gain (above) is large on the hard pairs; carrying only them, or replacing frag2's
fragment columns with frag3's instead of adding to them, is the natural next experiment (a new rule and a new read).

## The existing methods unchanged

- **The submitted variant's served lists**: `rankers/frag3/unchanged.py check --method merge_rerank_combined3_regroup_top300
  --n 30 --processes 6` (`unchanged_s1.json`; `rankers.scope.check_unchanged` with frag3's own hard-linked caches, so
  nothing is written outside `build/rankers/frag3/`): on the same seeded 30 dev molecules the scope used, **30 of 30 lists
  identical** to main's pre-push end-to-end run (`build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_{class2,class1}.csv`)
  under class2 and under class1. The opt-in test `tests/test_frag3.py::test_submitted_variant_lists_unchanged_on_a_sample`
  (`FRAG3_REAL_DATA=1`, 8 molecules, class2) runs the same check.
- **frag2**: `predict/scorers/frag2.py`, `frag2_losses.json` and frag2's score tables are untouched (frag3 only imports
  frag2); `tests/test_frag2.py` and `tests/test_hygiene.py` pass unchanged; the fold plumbing keeps frag2's defaults
  (`test_fold_plumbing_for_two_scorers`).
- **The registered models**: `predict/merge_params.json` and every `predict/rerank_model*.json` are unchanged; none of
  this branch's five exports (both iterations' candidates and controls) is in `predict/`.

## What changed in the code

New (frag3's own): `predict/scorers/frag3.py`, `predict/scorers/frag3_losses.json`, `rankers/frag3/` (`explore.py`,
`decide.py`, `losses.py`, `cost.py`, `tables.py`, `verdict.py`, `unchanged.py`, `run.sh`), `tests/test_frag3.py` (15 tests,
one opt-in on real data).
`predict/scorers/frag2.py`, `frag2_losses.json`, frag2's score tables and every registered model are untouched.

Shared harness files, every change additive and frag2's behaviour as before:

- `rankers/folds.py`: `FOLD_SCORERS` (frag2's columns and directory as `LOSS_COLUMNS` and `HYGIENE`, frag3's added);
  `loss_table`, `fold_score_path`, `oof_scores` and `check` take the scorer (frag2 by default, called as before);
  `loss_override_key`; `check --scorer --top` writes beside the scorer's fold tables. `folds()` finds the shared
  `build/merge/rerank_t2.parquet` when `folds_t2.json`'s recorded absolute path (in the removed `benchmark-hygiene`
  worktree) is gone, the md5 check unchanged (Deviations).
- `rankers/score.py`: `--fold` for every scorer of `FOLD_SCORERS`, each through its own `LOSS_OVERRIDE`.
- `rankers/stack.py`: the per-fold columns of every fold scorer among `--scorers` (frag2 and frag3); the record's
  `frag2_fold_losses` as before, `frag3_fold_losses` beside it when frag3 is used.
- `rankers/report.py`: `--top N` (the `_top<N>` candidate and score tables); `rankers/common.join_scores`: `top`.
- `rankers/scope.py compare`: `--out-dir` (default `results/rankers/scope/`, as before).
- Second iteration: `predict/scorers/frag3a.py` and `frag3r.py` (selections of frag3's columns; frag3 computes the
  RDA-only columns, its own 17 unchanged), `rankers/folds.py` `FOLD_SCORERS` and `LOSS_TABLE_OF` entries for them and a
  fold-check file per scorer, `rankers/frag3/check_selections.py`, `same_trees.py`, `register.py` (unused: no winner),
  `verdict.py` choosing between candidates; tests for the selections and for `folds()`'s fallback.

## Deviations, incidents and choices

- **(c) is more than the brief's depth 3.** The brief's (c) is a ring opening plus one acyclic cut; it was built
  (`DEPTH3`, kinds 5 and 6, checked against a brute-force enumeration in the tests), read and dropped by the rule
  (`c_depth3` passes 1 of 3). Building it showed that frag2's ring rule never cuts an RDKit-aromatic ring, so flavones,
  flavonols, isoflavones, coumarins, anthocyanidins and furans had no retro-Diels-Alder fragments at all; the RDA cuts
  (`rda_bonds`, kind 4) were added to (c)'s settings before the reading, are what the rule chose and are what ships.
- **(a) dropped, so (b) is fitted on the whole group.** The rule fits the pairwise table "the same way" as the loss part
  it is added to; with (a) dropped that is frag2's whole-group way (`RIVALS_TOP` None). The top-5 fit is kept as an option
  (`RIVALS_TRIED`, `rankers/frag3/losses.py --rivals 5`).
- **(d)'s reading for [M+NH4]+.** frag2 already matched [M+NH4]+ fragments as protonated ions, the ions after NH3 loss;
  the brief's rule in its literal form ([M+H]+ as the precursor, `d_mh`) reads level with frag2 (2 of 3 below). What is
  kept is NH4+ as an extra carrier. The Na and K rules pass by margins of 0.001 to 0.012 in AUC on 951 and 364 molecules.
- **Readings and fits on S4's first 100.** The single-column readings and every loss table use tier 2's TOP-100 table, as
  frag2's did (the readings comparable with frag2's recorded ones, the tables with frag2's); the score tables and the
  stacked test are at the submitted scope (300).
- **`PYTHON_CPU_COUNT` has no effect** on this venv's Python 3.12 (it is read from Python 3.13). The two first cost runs
  (`cost_draft1.json` and a first `cost.json`, 18 s each) therefore ran frag2's and frag3's pools with 16 workers, over the
  brief's cap of 6; the cost was remeasured with an explicit `--processes 4` (`cost.py`'s new argument), which is what
  `cost.json` holds. Every other job passed its worker count explicitly (`--processes 6`, `--threads 6`). The pre-registered
  rule's text names `PYTHON_CPU_COUNT=4`; the measurement it governs uses 4 workers as intended.
- **Idle workers.** In a score run frag3's persistent feature pool (6 workers) stays alive while the next batch's
  structures are computed by a second pool of 6, so up to 12 worker processes exist in one job, 6 of them busy at a time.
- **Out-of-fold files written to another branch's directory, then moved.** `rankers/stack.py --top` writes its
  per-molecule out-of-fold file to `build/rankers/scope/` unless `--oof-dir` is given; the two stacked runs wrote
  `oof_combined3_regroup_top300_frag3.parquet` (12:34) and `oof_combined3_regroup_top300_t6.parquet` (12:45) there (new names,
  nothing overwritten). Both were moved to `build/rankers/frag3/` after the runs; `rankers/frag3/run.sh` now passes
  `--oof-dir build/rankers/frag3` (the pre-registered command lacks it). No other file outside `build/rankers/frag3/` was
  written by this branch's runs (checked by modification time against the seeding; the new parts of
  `build/rankers/glacier/sim_cache/` and the `glacier2` and `iceberg` directories are the other builders').
- **`rankers/folds.py` fixed for the removed worktree.** `build/rankers/hygiene/folds_t2.json` records its table as an
  absolute path in the `benchmark-hygiene` worktree, which no longer exists, so `folds()` raised and every stacked run with
  frag2's fold tables (S1's recipe included) failed on main. `folds()` now falls back to the shared
  `build/merge/rerank_t2.parquet` of the same name; the md5 still has to match (it does, `e0e5aa9cf19d061b3a1a9b4666700b9e`).
- **XGBoost at 6 threads, S1 at 12**: the control shows the trees are identical, so this changed nothing.
- **frag3 has no disk fragment cache.** It keeps frag2's in-memory per-SMILES structure cache, so it writes no fragment
  cache at all (nothing under `build/merge/fragments/`). The S1 served-lists check used S5's fragment cache through
  `build/rankers/frag3/fragments/` (hard links of `build/rankers/scope/fragments/`, 16 parts) and GLACIER's simulations
  through `build/rankers/frag3/sim_cache/` (hard links of the default cache's 227 parts at 11:45); neither gained a part.
- **Shared harness files changed** (additively; "What changed in the code"): `rankers/folds.py`, `score.py`, `stack.py`,
  `report.py`, `common.py`, `scope.py`. The full suite passed before each commit (324 passed and 1 skipped on main; 338
  and 2 with this branch).
- **Not done, by the rule**: no registration, no end-to-end run, no skew check, no Kaggle step; the final slice was never
  read (no `--final`; `results/rankers/final_reads.log` untouched).

## Second iteration: two more candidates on S1's recipe (the coordinator's request, 3 November 2026)

The first read stays as recorded above (not adopted). This iteration builds two other uses of frag3 and reads each against
S1's export, under the rule below, written and committed before any tier-1 read of either.

### The candidates (built before the rule's read)

- **(R) frag3's columns in place of frag2's 22**: `--scorers glacier analogue frag3r`. `predict/scorers/frag3r.py` serves
  frag3's 17 shipped columns plus `loss_nb` with its rank and gap over frag2's 15 losses with the whole-group table (20
  columns). The loss trio is there because frag2 is absent in R and (b) was kept as the pairwise score *added to* frag2's
  loss score; with the whole-group table it equals frag2's `loss_nb`, rank and gap exactly (`selections_check.json`).
  frag2's other columns (`disc`, `llr`, `votes`, `loss`, `n_frag`, `group_n`, the rank and gap of `llr`) have no frag3
  counterpart and are not in R.
- **(A) S1 plus only the RDA and the pairwise-loss columns**: `--scorers frag2 glacier analogue frag3a`.
  `predict/scorers/frag3a.py` serves 9 columns that duplicate no frag2 column: `rda_explained` (the share of the peaks
  that only the candidate's RDA fragments explain, none of its other fragments; 0 for a candidate without RDA fragments)
  with its rank and gap in the formula group, `rda_precision` and `rda_cover` (the precision of the RDA fragments and the
  weighted coverage of the RDA ring cleavages, NaN without any), `pair_nb` with its rank and gap, `pair_loss`.
- Both are frag3's code (`predict/scorers/frag3.py` computes every column; the two modules choose and rename), with
  frag3's settings, loss table and per-fold tables (`rankers.folds.FOLD_SCORERS`, `LOSS_TABLE_OF`). Splitting the ion
  tables into the RDA fragments and the others leaves frag3's own 17 columns bit for bit as in the first iteration
  (`rankers/frag3/check_selections.py`, `selections_check.json`: 23,914 tier-1 rows of 40 molecules, class2 and class1).
- **The control**: S1's recipe at 6 threads again (`combined3_regroup_top300_t6_i2`), as in the first iteration.

### The rule (written before any tier-1 read of R or A)

The commands, each S1's recipe with the candidate's scorers (`sh rankers/frag3/run.sh tables_ar stack_r stack_a control2`):

```
rankers/stack.py --scorers glacier analogue frag3r --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300 --max-rounds 800 \
    --threads 6 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_frag3r --export --oof-dir build/rankers/frag3
rankers/stack.py --scorers frag2 glacier analogue frag3a ... --label combined3_regroup_top300_frag3a ...   (otherwise the same)
rankers/stack.py --scorers frag2 glacier analogue ... --label combined3_regroup_top300_t6_i2 ...           (the control)
```

**The read**: `rankers/scope.py compare --pair combined3_regroup_top300_frag3r 300 combined3_regroup_top300 300 --pair
combined3_regroup_top300_frag3a 300 combined3_regroup_top300 300 --pair combined3_regroup_top300_t6_i2 300
combined3_regroup_top300 300 --no-rule --name compare_s1_i2 --out-dir results/rankers/frag3`, against S1's export
(`predict/rerank_model_combined3_regroup_top300.json`, md5 `df7fe8ef0e253916777e1e92dc8cae2c`), over the GLACIER-clean dev
molecules (the final slice never read), and `rankers/frag3/verdict.py` with both candidates' pairs (`verdict_i2.json`).

**A candidate is adopted if its expected board delta against S1 at a tier-B share of 0.2** (p1 0.19, p2A 0.28, the
regrouped term the mean of the kept and the resampled tables, joint bootstrap) **is above zero with its 95 % interval
above zero, and its would-be-A and class-1 (refs >= 1) differences are both >= -0.03. If both pass, the one with the
higher delta at 0.2 wins (a tie at four decimals is broken at 0.3).** Reported for both: the deltas at 0, 0.1, 0.2 and
0.3 with their intervals, every realistic reading, and tier 2 out of fold. The winner, if any, is registered as
`merge_rerank_combined3_regroup_top300_frag3` with S1's kaggle block and its export in `predict/`, checked end to end
(`benchmark/baselines.py --methods merge_rerank_combined3_regroup_top300_frag3 --pool build/pool/pool.parquet --pool-tiers AB
--label-suffix @poolAB --tiers 1 --processes 6`, frag3's own caches, then `rankers/skew.py`: 0 molecules differing, a
consistency check), and its frag3 scorer's time in that run is recorded for the Kaggle projection. If neither passes,
this is recorded and the iteration stops.

### The RDA-only columns on tier 2 (information, not a rule)

`rankers/frag3/explore.py --settings final` with the three RDA-only columns (`explore_t2_rda.json`; all 3,172 molecules):
`rda_explained` 0.5073, `rda_precision` 0.5030, `rda_cover` 0.5022 within-group AUC. They sit near one half because most
answers and rivals have no aromatic O-heterocycle (0 or NaN, a tie). Where they differ they lean to the answer: in the
5,693 hard pairs they prefer the answer / the rival 0.084 / 0.068 (`rda_explained`), 0.051 / 0.028 (`rda_precision`) and
0.051 / 0.026 (`rda_cover`).

### Second iteration: score tables

`sh rankers/frag3/run.sh tables_ar`, every table through `rankers/score.py --scorer frag3a|frag3r ... --top 300 --processes 6`
(records with md5s: `score_tables_frag3a.json`, `score_tables_frag3r.json`; fold checks `fold_tables_check_top300_frag3a.json`
and `_frag3r.json`: every plain and regrouped row covered exactly once by the five fold tables, only the loss columns
differing).

| table | frag3a md5 | frag3r md5 |
|---|---|---|
| t1 (3,858,335 rows) | `aa89e46eb9e59bdce086382ff36b6fdf` | `a704b8e4a3d6ca8d160b86ce359fab24` |
| t1 regrouped, kept (98,908) | `be0a90af3fff4ca4dfc757fdc01476bd` | `a39aea473cf2e1d3abe6ac178a6032fe` |
| t1 regrouped, resampled (98,908) | `d8e298894df39b87a3cb4900f6975ad0` | `59224378aa992f777091b64696aaf0f6` |
| t2 (4,639,949) | `5bed40baba5ddc879332737be045b00b` | `ac03f1e07a2b4d14ad0491f2f252e90e` |
| t2 regrouped, resampled (901,835) | `852c6d1d6d0927ceea966e70ce889683` | `ac8d2521ff5bfb377f1146588588a0a2` |

### Second iteration: the stacked runs and the read

`sh rankers/frag3/run.sh stack_r stack_a control2` (records `results/rankers/combined3_regroup_top300_frag3r/`, `_frag3a/`,
`_t6_i2/`); each candidate's tier-2 out-of-fold rows took its own per-fold columns (frag2's and frag3a's, or frag3r's).

| run | features | tier-2 out of fold 20/40/40 (base) | regrouped lists out of fold, class 2 | refit rounds; fold rounds |
|---|---|---|---|---|
| S1 (exported) | 29 + 41 | 0.4565 (0.4178) | 0.3509 | 328; 312, 550, 733, 513, 471 |
| control, S1's recipe at 6 threads (`t6_i2`) | 29 + 41 | 0.4565 (0.4178) | 0.3509 | 328 |
| **R** (glacier, analogue, frag3r) | 29 + 39 | 0.4580 (0.4178) | 0.3431 | 366; 359, 761, 328, 339, 516 |
| **A** (frag2, glacier, analogue, frag3a) | 29 + 50 | 0.4545 (0.4178) | 0.3545 | 796; 452, 466, 600, 544, 437 |

The control is S1's model again: `rankers/frag3/same_trees.py` (`control_i2_trees.json`) finds every tree, the features,
the base score and the objective equal to S1's export; only the XGBoost config's thread count and the meta differ.

**The read** (`rankers/scope.py compare ... --name compare_s1_i2`: `compare_s1_i2.json` and `.md`, the command as written in
the rule; GLACIER-clean dev molecules, n 485 / 379 / 230 / 220), each candidate against S1's export:

| | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| S1 | 0.9195 | 0.8373 | 0.7792 | 0.5767 | 0.5400 |
| R | 0.9196 | 0.8322 | 0.7855 | 0.5754 | 0.5332 |
| R - S1 | +0.0001 [-0.0056, +0.0062] | -0.0051 [-0.0137, +0.0032] | +0.0063 [-0.0074, +0.0198] | -0.0013 [-0.0165, +0.0134] | -0.0069 [-0.0235, +0.0107] |
| A | 0.9109 | 0.8188 | 0.7730 | 0.5790 | 0.5655 |
| A - S1 | -0.0086 [-0.0158, -0.0014] | -0.0185 [-0.0337, -0.0052] | -0.0062 [-0.0208, +0.0074] | +0.0023 [-0.0166, +0.0241] | +0.0255 [+0.0066, +0.0473] |

| expected board delta against S1 (regrouped term: mean of kept and resampled) | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| R | -0.0014 [-0.0042, +0.0012] | -0.0018 [-0.0049, +0.0012] | **-0.0022 [-0.0061, +0.0016]** | -0.0026 [-0.0078, +0.0022] |
| A | -0.0068 [-0.0113, -0.0024] | -0.0054 [-0.0104, -0.0005] | **-0.0040 [-0.0101, +0.0017]** | -0.0026 [-0.0102, +0.0047] |
| control | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0000 | +0.0000 |

**The rule** (`rankers/frag3/verdict.py`, `verdict_i2.json`): **neither candidate is adopted.** Both are within 0.03 of S1
on would-be A and class 1, but neither has a board delta at p2B 0.2 above zero (R -0.0022, A -0.0040, both intervals
across zero). There is no winner, so nothing is registered, no end-to-end run or skew check was made, and frag3 has no
time from such a run (its projection stays `cost.py`'s 271 s). The iteration stops here, as the rule says.

What the read shows: R, frag3's columns in frag2's place, is level with S1 everywhere (every difference within +-0.007
and every interval across zero), so frag3's fragment evidence is a substitute for frag2's in the trees, not an addition.
A repeats the first iteration's pattern in smaller form: the RDA and pairwise columns move the resampled regrouped
molecules up (+0.0255, the interval above zero) and cost the documented ones (would-be A -0.0185, class 1 -0.0086, both
intervals below zero). The exports are kept outside `predict/`, in `build/rankers/frag3/models/`:
`rerank_model_combined3_regroup_top300_frag3r.json` (md5 `1795fb38b19bd2430ab866357e0f8ee0`),
`rerank_model_combined3_regroup_top300_frag3a.json` (md5 `d4b17ba798b74e48806aae67f6da75b0`) and the control's; to reread
them, pass `--model LABEL=build/rankers/frag3/models/rerank_model_<label>.json` to `rankers/scope.py compare`.
`rankers/frag3/register.py` (written for a winner) was not run; `predict/merge_params.json` is unchanged.

### Second iteration: deviations
- **Second iteration: two more score-table directories.** The harness writes a scorer's tables under
  `build/rankers/<scorer>/`, so frag3a's and frag3r's are in `build/rankers/frag3a/` and `build/rankers/frag3r/` (new
  directories of this branch's own scorers); their loss tables are frag3's, in `build/rankers/frag3/`.
- **Second iteration: a failed stage.** `rankers/frag3/run.sh tables_ar` first looped over the scorers with a variable `s`,
  which its `run()` helper overwrites with a clock reading; after frag3a's tier-1 table the next stage asked for a scorer
  named `1793730098` and stopped at the import (nothing written but its log, removed). The loop variable is now `sc` and
  each table is scored only if missing; the run resumed at frag3a's regrouped tier-1 table.
- **Second iteration: a fold check written over frag3's.** `rankers/folds.py check --scorer frag3a` wrote its record to
  frag3's file name in `build/rankers/frag3/`; the committed copy of frag3's (`fold_tables_check_top300.json`) restored it,
  and frag3a's and frag3r's checks now go to `fold_tables_check_<scorer>_top300.json` (copies in this directory).
