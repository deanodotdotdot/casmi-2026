# A stronger analogue term: variants read on the development folds

17 November 2026. Scripts: [`scripts/analogue_variants.py`](scripts/analogue_variants.py) (capture) and
[`scripts/analogue_variants_read.py`](scripts/analogue_variants_read.py) (read); records:
[`analogue_variants.json`](analogue_variants.json) (the development rounds) and
[`analogue_variants_external.json`](analogue_variants_external.json) (the external check, read once).

**Result.** One variant of the analogue term gains a little on every development reading and on CASMI 2022 transfer's
key row, and the gain on the key row is inside its interval's noise. The variant scores each shortlisted candidate by
its structural relation to the query's library relatives in two new ways. First, for the five best relatives whose
spectrum matches under a mass shift, a candidate that contains the relative as a substructure (when the unknown is
heavier) or is contained in it (when the unknown is lighter) counts as fully similar. Second, the term averages the
three closest relatives instead of taking the single closest one. It ships as the candidate set
`ranker-glacier-fragments-analogues-substructure`, not as the default. On CASMI 2022 transfer's key row (172 molecules)
it reads +0.011 [−0.002, +0.026]; the board forecast is +0.003 to +0.006 (0.412 to 0.415 against 0.409), under the
board's noise of 0.03. The "formula-consistent analogue" alone (the formula difference of candidate and relative
against the shift) changes nothing: see below.

## What was measured, and how

The default set is `ranker-glacier-fragments-analogues`. Its runs on the evaluation datasets are those of the
pubchem-only-share reading (`/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/`).

- **Capture** (`analogue_variants.py capture DATASET`). It runs the default set with the library off on one dataset, on
  that reading's inputs. The analogue search hides every reference spectrum of the molecule itself (the reading's
  `hide_noref.parquet`), as the reading does. The run's `ranked.parquet` equals the reading's, row for row and score
  for score, on all five datasets captured. It keeps every shortlisted row with its raw scorer values (prior, formula,
  ranker cosine, GLACIER, frag, loss, ana), the first 30 rows outside the shortlist (only those can reach a first 25),
  and each molecule's analogue lists 300 deep per polarity, ranked by entropy similarity and by modified cosine.
- **Read** (`analogue_variants_read.py dev`). For each variant it computes K for every shortlisted candidate from the
  captured lists, then ana = log((0.05 + K) / (0.05 + the mean of K over the shortlisted candidates of its formula))
  (the equal centring). It fits f, l and an again together, exactly as `fit.py --fit fragments --glacier-runs` fits
  them: the comparison sets are the shortlisted candidates of the answer's formula and class; the offset is the
  ranker's score plus GLACIER's term; the molecules are those of folds 0 to 4 of the three natural-product datasets
  that neither the ranker nor GLACIER saw (166 sets); L-BFGS-B with L2 1e-4. Then it orders the candidates again; a
  condition's library hits are formula-only's promoted candidates under it, as the reading puts them together.
- **Checks.** The default term computed by the harness equals the captured `ana` to 6e-8 on every dataset. The fit
  of the default term gives the shipped f = 3.0212, l = −0.1639, an = 2.2037 on 166 sets. With the shipped weights the
  harness gives the reading's place for every molecule the reading places (2,944 of 2,944 places over the three
  development datasets and three conditions; 387 of 387 on CASMI 2022 transfer and 159 of 159 on CASMI 2017
  board-like) and the same MRR@25 to the fourth decimal.
- **Development reading.** Folds 0 to 4: Enveda natural products (168 molecules), TIMS Bench plant standards (17),
  Public natural products, the molecules the ranker never saw (844). Each variant's f, l and an are cross-fitted by
  fold (fitted on the other four folds), and so is the default term it is compared with, molecule by molecule.
  "Board-like" is the query's library twins hidden; "no reference" is every reference spectrum of the molecule hidden.
  Intervals are 95 % bootstrap intervals over molecules (2,000 resamples).
- **Inside the answer's formula**: the answer's place by K alone among the shortlisted candidates of its formula (a
  tie counts half), its median and the share of molecules where it is first with no tie.

## The variants

K(c) of the shipped term is max over the 100 best relatives j of s_j³ T(c, j), s_j the entropy similarity of j's best
spectrum, T the Tanimoto of Morgan fingerprints (radius 2, 2,048 bits), 1 for the relative's own key.

- (a) the structural similarity T: Morgan radius 1 and 3; Morgan counts (min/max); atom-pair bits and counts;
  topological torsion; RDKit path fingerprint (paths up to 7 bonds); Tversky by the shift's direction (the share of
  the relative's bits found in the candidate when the unknown is heavier, the share of the candidate's bits found in
  the relative when it is lighter), on Morgan and on atom pairs; `substructure_topN`: T = 1 when the candidate
  contains one of the first N relatives (unknown heavier) or is contained in it (unknown lighter), RDKit
  HasSubstructMatch; `scaffold`: T = 1 for the same Murcko scaffold; `mean_m2_ap`: the mean of the Morgan and
  atom-pair Tanimoto. The maximum-common-substructure fraction was not run: at about 10 to 100 ms a pair it costs more
  than the term itself, and the substructure test asks the same question exactly for the shifted relatives.
- (b) the pooling: the power of s (1, 2, 5, 8; shipped 3); the mean of the 3 or 5 largest s³T (`top3_mean`,
  `top5_mean`); the s³-weighted mean and sum of T; a weight of 0.5 on relatives whose shift is not a common group
  (H2, CH2, O, H2O, CO, C2H4, CH2O, O2, acetyl, CO2, SO3, HPO3, malonyl, prenyl, pentose, deoxyhexose, hexose,
  glucuronide, galloyl, coumaroyl, caffeoyl, feruloyl, and three disaccharides, within 0.01 Da; zero shift counts).
- (c) the mass-shift evidence: `formula_consistent` keeps a relative for a candidate only when the candidate's formula
  mass minus the relative's (from its structure) is the shift within 0.02 Da; `formula_consistent_group` also needs
  the formula difference to be a pure addition or removal (every element count moves the same way);
  `formula_consistent_soft` weighs the others 0.5; `formula_consistent_substructure` is the group test with the
  substructure relation of the first 5 relatives.
- (d) the spectral match: eps 0.01, 0.02, 0.1, 0.2 (shipped 0.05); relatives ranked and weighed by the modified cosine
  (`cosine_list`) or ranked by entropy and weighed by cosine (`cosine_weight`); relatives with entropy similarity
  below 0.5 dropped; at least 6 matched peaks (shipped 4); 10, 25, 50, 200 or 300 relatives (shipped 100).
- (e) the library searched: relatives whose every spectrum is from enveda-180 (the Enamine HLL-200 screening
  library) dropped; relatives the isomer index files in COCONUT only. Both are filters of the deeper lists (300 per
  polarity), not a new search.
- (f) the modes: K from each polarity's own 100 relatives, then the mean over the polarities that have relatives
  (`mode_mean`), the polarity whose best relative matches best (`mode_best`), or the larger (`mode_max`).
- Rounds 2 and 3 combine what gained: `subN` is `substructure_topN`, `topN` the pooling, `fc` the group test,
  `mode_mean` as above.

## The development reading

MRR@25 difference against the default term, both cross-fitted by fold. `an` and the fit's mean log-probability of
the answer in its comparison set are from the fit on every development fold (166 sets; higher is better, shipped
−2.4846). Inside the formula: median place and share first, Enveda natural products / Public natural products.
The default term's own readings: Enveda no reference 0.673, Enveda board-like 0.833, TIMS Bench board-like 0.882,
Public natural products never-seen board-like 0.663 and no reference 0.506.

| variant | an | fit | inside the formula | Enveda, no reference (168) | Enveda, board-like (168) | TIMS Bench, board-like (17) | Public NP never-seen, board-like (844) | Public NP never-seen, no reference (844) |
|---|---:|---:|---|---|---|---|---|---|
| default | 2.20 | -2.4846 | 2.5, 0.31 / 3, 0.28 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| morgan_r1 | 2.91 | -2.4795 | 3, 0.22 / 4, 0.21 | -0.018 [-0.033, -0.006] | -0.004 [-0.012, +0.000] | +0.029 [+0.000, +0.088] | +0.001 [-0.004, +0.005] | +0.001 [-0.004, +0.006] |
| morgan_r3 | 1.86 | -2.4886 | 2.5, 0.28 / 3, 0.26 | -0.001 [-0.004, +0.001] | -0.000 [-0.002, +0.001] | +0.000 [+0.000, +0.000] | +0.001 [-0.003, +0.005] | +0.001 [-0.003, +0.006] |
| morgan_r2_counts | 2.62 | -2.4811 | 3, 0.27 / 3.5, 0.24 | -0.007 [-0.015, -0.000] | -0.001 [-0.003, +0.002] | +0.000 [+0.000, +0.000] | -0.003 [-0.007, +0.001] | -0.004 [-0.009, +0.002] |
| atom_pair | 3.96 | -2.4344 | 3, 0.27 / 4, 0.23 | -0.018 [-0.035, -0.003] | -0.002 [-0.013, +0.009] | +0.000 [+0.000, +0.000] | -0.003 [-0.009, +0.003] | -0.003 [-0.011, +0.005] |
| atom_pair_counts | 3.57 | -2.4384 | 3, 0.30 / 4, 0.23 | -0.011 [-0.026, +0.004] | -0.001 [-0.012, +0.009] | +0.000 [+0.000, +0.000] | -0.002 [-0.008, +0.004] | -0.001 [-0.009, +0.007] |
| torsion | 2.10 | -2.4663 | 3, 0.26 / 3.5, 0.22 | -0.010 [-0.022, +0.001] | -0.002 [-0.011, +0.006] | +0.029 [+0.000, +0.088] | -0.002 [-0.007, +0.004] | -0.004 [-0.010, +0.003] |
| rdkit_path | 4.30 | -2.3894 | 3, 0.29 / 4, 0.25 | -0.024 [-0.040, -0.010] | -0.009 [-0.021, -0.000] | -0.010 [-0.029, +0.000] | +0.005 [-0.001, +0.011] | +0.005 [-0.002, +0.013] |
| tversky_by_shift | 2.44 | -2.5059 | 2.25, 0.33 / 3.5, 0.25 | -0.009 [-0.019, -0.002] | -0.002 [-0.005, -0.001] | +0.000 [+0.000, +0.000] | -0.003 [-0.006, +0.001] | -0.001 [-0.006, +0.004] |
| tversky_by_shift_ap | 5.24 | -2.4492 | 3.5, 0.27 / 5, 0.22 | -0.016 [-0.031, -0.002] | -0.002 [-0.011, +0.007] | +0.000 [+0.000, +0.000] | -0.006 [-0.013, -0.000] | -0.007 [-0.015, +0.001] |
| substructure_top5 | 2.22 | -2.4675 | 2.5, 0.26 / 3, 0.23 | +0.003 [-0.006, +0.013] | +0.004 [-0.002, +0.011] | +0.000 [+0.000, +0.000] | +0.005 [+0.001, +0.009] | +0.006 [+0.002, +0.011] |
| mean_m2_ap | 3.11 | -2.4557 | 3, 0.34 / 3, 0.28 | -0.002 [-0.012, +0.008] | +0.000 [-0.009, +0.010] | +0.000 [+0.000, +0.000] | +0.004 [-0.001, +0.008] | +0.008 [+0.002, +0.013] |
| power_1 | 1.69 | -2.5078 | 3, 0.27 / 3.5, 0.24 | -0.010 [-0.019, -0.002] | -0.001 [-0.003, +0.000] | +0.000 [+0.000, +0.000] | -0.004 [-0.008, +0.001] | -0.006 [-0.012, -0.000] |
| power_2 | 2.04 | -2.4874 | 2.5, 0.31 / 3.25, 0.26 | -0.001 [-0.004, +0.001] | +0.000 [-0.000, +0.001] | +0.000 [+0.000, +0.000] | -0.001 [-0.003, +0.002] | -0.002 [-0.005, +0.001] |
| power_5 | 2.63 | -2.4747 | 2.75, 0.32 / 3, 0.28 | -0.005 [-0.017, +0.005] | -0.002 [-0.013, +0.007] | +0.000 [+0.000, +0.000] | +0.001 [-0.003, +0.004] | +0.003 [-0.002, +0.006] |
| power_8 | 3.41 | -2.4573 | 2.5, 0.34 / 3.5, 0.27 | -0.001 [-0.014, +0.011] | +0.000 [-0.011, +0.009] | +0.000 [+0.000, +0.000] | -0.001 [-0.006, +0.005] | +0.003 [-0.004, +0.010] |
| top3_mean | 2.90 | -2.4903 | 2, 0.48 / 3, 0.32 | +0.003 [-0.007, +0.014] | +0.005 [-0.001, +0.013] | +0.000 [+0.000, +0.000] | +0.003 [-0.000, +0.007] | +0.005 [+0.000, +0.010] |
| top5_mean | 3.05 | -2.5019 | 1, 0.52 / 2.5, 0.34 | +0.003 [-0.007, +0.014] | +0.004 [-0.001, +0.011] | +0.000 [+0.000, +0.000] | +0.004 [-0.000, +0.009] | +0.006 [+0.001, +0.012] |
| weighted_mean | 3.22 | -2.5404 | 2, 0.39 / 4, 0.28 | -0.023 [-0.041, -0.006] | -0.004 [-0.011, +0.002] | +0.000 [+0.000, +0.000] | -0.004 [-0.011, +0.002] | -0.010 [-0.018, -0.001] |
| weighted_sum | 2.39 | -2.5457 | 2, 0.39 / 4, 0.28 | -0.023 [-0.041, -0.006] | -0.004 [-0.011, +0.002] | +0.000 [+0.000, +0.000] | -0.007 [-0.013, -0.001] | -0.013 [-0.022, -0.005] |
| known_shift_weight | 1.95 | -2.4948 | 2.25, 0.29 / 3.5, 0.27 | +0.002 [-0.003, +0.010] | +0.004 [-0.001, +0.011] | +0.000 [+0.000, +0.000] | -0.002 [-0.005, +0.002] | -0.001 [-0.005, +0.003] |
| formula_consistent | 2.20 | -2.4846 | 2.5, 0.31 / 3, 0.28 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| formula_consistent_group | 2.14 | -2.4850 | 2.75, 0.27 / 3, 0.27 | -0.005 [-0.014, -0.000] | -0.004 [-0.013, +0.000] | +0.000 [+0.000, +0.000] | +0.002 [-0.000, +0.005] | +0.002 [-0.002, +0.006] |
| formula_consistent_soft | 2.20 | -2.4846 | 2.5, 0.31 / 3, 0.28 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| formula_consistent_substructure | 2.13 | -2.4700 | 2.5, 0.23 / 3, 0.21 | -0.001 [-0.013, +0.010] | -0.001 [-0.012, +0.009] | +0.000 [+0.000, +0.000] | +0.006 [+0.002, +0.011] | +0.008 [+0.003, +0.014] |
| eps_0.01 | 1.79 | -2.4844 | 2.5, 0.31 / 3, 0.28 | -0.004 [-0.011, +0.000] | -0.003 [-0.009, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [-0.002, +0.002] | -0.001 [-0.003, +0.001] |
| eps_0.02 | 1.91 | -2.4845 | 2.5, 0.31 / 3, 0.28 | -0.001 [-0.003, +0.001] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.000 [-0.001, +0.001] | -0.000 [-0.001, +0.001] |
| eps_0.1 | 2.63 | -2.4844 | 2.5, 0.31 / 3, 0.28 | +0.001 [-0.000, +0.002] | +0.000 [-0.000, +0.002] | +0.000 [+0.000, +0.000] | +0.001 [-0.002, +0.003] | +0.002 [-0.001, +0.004] |
| eps_0.2 | 3.38 | -2.4852 | 2.5, 0.31 / 3, 0.28 | -0.000 [-0.002, +0.002] | -0.001 [-0.003, +0.001] | +0.000 [+0.000, +0.000] | +0.001 [-0.002, +0.004] | +0.002 [-0.002, +0.004] |
| cosine_list | 2.48 | -2.4543 | 3, 0.30 / 3.5, 0.26 | -0.002 [-0.014, +0.009] | -0.003 [-0.015, +0.008] | +0.000 [+0.000, +0.000] | +0.000 [-0.004, +0.004] | +0.002 [-0.003, +0.007] |
| cosine_weight | 2.48 | -2.4599 | 2.75, 0.29 / 3.25, 0.26 | +0.004 [-0.001, +0.011] | +0.004 [-0.000, +0.010] | +0.000 [+0.000, +0.000] | -0.001 [-0.004, +0.003] | +0.002 [-0.003, +0.006] |
| min_sim_0.5 | 2.13 | -2.4920 | 2.5, 0.31 / 3.5, 0.26 | -0.001 [-0.004, +0.000] | -0.000 [-0.001, +0.000] | +0.000 [+0.000, +0.000] | -0.002 [-0.005, -0.000] | -0.003 [-0.005, -0.000] |
| matched_6 | 2.11 | -2.4916 | 2.5, 0.31 / 3.5, 0.26 | -0.006 [-0.015, -0.000] | -0.005 [-0.013, -0.000] | +0.000 [+0.000, +0.000] | -0.001 [-0.003, +0.001] | -0.004 [-0.007, -0.001] |
| depth_10 | 2.35 | -2.4675 | 3, 0.31 / 3, 0.27 | -0.003 [-0.012, +0.003] | -0.003 [-0.012, +0.003] | +0.000 [+0.000, +0.000] | -0.000 [-0.004, +0.003] | +0.000 [-0.004, +0.004] |
| depth_25 | 2.24 | -2.4808 | 2.5, 0.31 / 3, 0.27 | -0.004 [-0.012, +0.001] | -0.004 [-0.012, +0.001] | +0.000 [+0.000, +0.000] | +0.001 [-0.000, +0.003] | +0.002 [+0.000, +0.004] |
| depth_50 | 2.06 | -2.4946 | 2.5, 0.31 / 3, 0.28 | -0.001 [-0.003, +0.000] | -0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.000 [-0.001, +0.002] | -0.000 [-0.002, +0.002] |
| depth_200 | 2.22 | -2.4832 | 2.5, 0.31 / 3, 0.28 | +0.001 [-0.000, +0.002] | +0.001 [-0.000, +0.002] | +0.000 [+0.000, +0.000] | +0.000 [-0.000, +0.001] | +0.000 [-0.001, +0.001] |
| depth_300 | 2.24 | -2.4822 | 2.5, 0.31 / 3, 0.28 | +0.001 [-0.000, +0.002] | +0.001 [-0.000, +0.002] | +0.000 [+0.000, +0.000] | +0.000 [-0.000, +0.001] | +0.000 [-0.001, +0.001] |
| no_enamine_library | 2.17 | -2.4866 | 2.5, 0.32 / 3, 0.28 | -0.001 [-0.003, +0.000] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.000 [-0.001, +0.000] | -0.001 [-0.001, -0.000] |
| coconut_only | 2.24 | -2.4828 | 3, 0.31 / 3, 0.28 | -0.004 [-0.013, +0.001] | -0.004 [-0.012, +0.001] | +0.000 [+0.000, +0.000] | -0.000 [-0.002, +0.001] | +0.001 [-0.001, +0.003] |
| mode_mean | 2.81 | -2.4607 | 2, 0.35 / 3, 0.28 | +0.001 [-0.009, +0.010] | +0.002 [-0.008, +0.011] | +0.000 [+0.000, +0.000] | +0.003 [-0.001, +0.007] | +0.006 [+0.001, +0.011] |
| mode_best | 2.22 | -2.4872 | 2.25, 0.31 / 3.25, 0.28 | -0.004 [-0.012, +0.001] | -0.004 [-0.012, +0.000] | +0.000 [+0.000, +0.000] | -0.001 [-0.004, +0.001] | +0.000 [-0.003, +0.003] |
| mode_max | 2.35 | -2.4749 | 2.5, 0.31 / 3, 0.28 | +0.002 [+0.000, +0.004] | +0.002 [-0.000, +0.004] | +0.000 [+0.000, +0.000] | +0.000 [-0.001, +0.001] | +0.001 [-0.001, +0.002] |
| substructure_top1 | 2.31 | -2.4647 | 2.5, 0.27 / 3, 0.24 | +0.003 [-0.009, +0.014] | -0.000 [-0.008, +0.005] | +0.000 [+0.000, +0.000] | +0.001 [-0.002, +0.004] | +0.002 [-0.002, +0.006] |
| substructure_top10 | 2.17 | -2.4676 | 2.5, 0.26 / 3, 0.22 | +0.003 [-0.006, +0.012] | +0.004 [-0.002, +0.011] | +0.000 [+0.000, +0.000] | +0.005 [+0.001, +0.009] | +0.008 [+0.002, +0.013] |
| substructure_top20 | 2.09 | -2.4737 | 2.5, 0.26 / 3, 0.22 | +0.002 [-0.006, +0.012] | +0.004 [-0.002, +0.011] | +0.000 [+0.000, +0.000] | +0.005 [+0.001, +0.010] | +0.006 [+0.001, +0.013] |
| scaffold | 1.35 | -2.5221 | 8, 0.07 / 8, 0.12 | -0.028 [-0.047, -0.012] | -0.009 [-0.021, -0.002] | +0.000 [+0.000, +0.000] | -0.004 [-0.010, +0.001] | -0.012 [-0.019, -0.004] |
| sub5_top5 | 3.16 | -2.4891 | 1, 0.55 / 2, 0.36 | +0.012 [-0.003, +0.030] | +0.008 [+0.000, +0.019] | +0.000 [+0.000, +0.000] | +0.006 [+0.002, +0.011] | +0.012 [+0.006, +0.018] |
| sub5_top3 | 2.97 | -2.4752 | 1, 0.52 / 2, 0.35 | +0.014 [-0.000, +0.031] | +0.009 [+0.000, +0.020] | +0.000 [+0.000, +0.000] | +0.008 [+0.003, +0.013] | +0.013 [+0.007, +0.019] |
| sub10_top5 | 3.22 | -2.4837 | 1, 0.57 / 2, 0.36 | +0.013 [-0.002, +0.031] | +0.009 [+0.001, +0.021] | +0.000 [+0.000, +0.000] | +0.007 [+0.002, +0.012] | +0.012 [+0.006, +0.019] |
| sub5_mode_mean | 2.75 | -2.4457 | 2, 0.33 / 3, 0.26 | +0.002 [-0.013, +0.016] | -0.002 [-0.012, +0.009] | +0.000 [+0.000, +0.000] | +0.006 [+0.002, +0.011] | +0.012 [+0.006, +0.018] |
| top5_mode_mean | 4.25 | -2.4740 | 1, 0.54 / 2, 0.35 | +0.004 [-0.009, +0.016] | +0.002 [-0.007, +0.011] | +0.000 [+0.000, +0.000] | +0.006 [+0.001, +0.011] | +0.012 [+0.006, +0.019] |
| sub5_top5_mode_mean | 4.28 | -2.4616 | 1, 0.57 / 2, 0.37 | +0.012 [-0.003, +0.031] | +0.006 [-0.005, +0.019] | +0.029 [+0.000, +0.088] | +0.008 [+0.004, +0.014] | +0.017 [+0.010, +0.024] |
| fc_sub5_top5 | 3.27 | -2.4817 | 2, 0.48 / 3, 0.35 | +0.010 [-0.004, +0.026] | +0.004 [-0.009, +0.017] | +0.000 [+0.000, +0.000] | +0.008 [+0.003, +0.013] | +0.013 [+0.007, +0.020] |
| fc_sub5_top5_mode_mean | 4.44 | -2.4527 | 1.25, 0.50 / 2, 0.35 | +0.013 [-0.003, +0.030] | +0.004 [-0.009, +0.017] | +0.029 [+0.000, +0.088] | +0.007 [+0.003, +0.013] | +0.016 [+0.009, +0.024] |
| fc_sub10 | 2.08 | -2.4714 | 2.5, 0.22 / 3, 0.21 | -0.002 [-0.014, +0.009] | -0.001 [-0.012, +0.009] | +0.000 [+0.000, +0.000] | +0.007 [+0.003, +0.012] | +0.009 [+0.003, +0.015] |
| fc_sub20 | 2.03 | -2.4727 | 2.5, 0.22 / 3.5, 0.21 | -0.002 [-0.014, +0.010] | -0.001 [-0.012, +0.009] | +0.000 [+0.000, +0.000] | +0.006 [+0.001, +0.011] | +0.007 [+0.001, +0.013] |
| sub5_top3_mode_mean | 3.99 | -2.4441 | 1, 0.52 / 2, 0.36 | +0.009 [-0.008, +0.029] | +0.003 [-0.010, +0.017] | +0.029 [+0.000, +0.088] | +0.009 [+0.004, +0.015] | +0.018 [+0.011, +0.025] |
| fc_sub5_top3 | 2.92 | -2.4732 | 2, 0.47 / 3, 0.33 | +0.011 [-0.004, +0.029] | +0.003 [-0.009, +0.016] | +0.000 [+0.000, +0.000] | +0.007 [+0.002, +0.011] | +0.011 [+0.005, +0.018] |
| sub5_top3_cosine_weight | 3.16 | -2.4605 | 1.25, 0.50 / 3, 0.35 | +0.015 [+0.001, +0.032] | +0.009 [+0.001, +0.021] | +0.000 [+0.000, +0.000] | +0.006 [+0.002, +0.011] | +0.011 [+0.006, +0.018] |
| sub5_top3_power5 | 3.68 | -2.4667 | 1.25, 0.50 / 3, 0.35 | +0.011 [-0.004, +0.029] | +0.005 [-0.006, +0.018] | +0.000 [+0.000, +0.000] | +0.007 [+0.002, +0.013] | +0.014 [+0.007, +0.022] |
| sub3_top3 | 3.07 | -2.4714 | 1, 0.52 / 2, 0.34 | +0.011 [-0.001, +0.026] | +0.006 [+0.000, +0.013] | +0.000 [+0.000, +0.000] | +0.006 [+0.002, +0.011] | +0.011 [+0.005, +0.017] |
| sub5_top2 | 2.71 | -2.4693 | 1.5, 0.45 / 3, 0.31 | +0.012 [-0.002, +0.029] | +0.006 [-0.002, +0.018] | +0.000 [+0.000, +0.000] | +0.008 [+0.004, +0.012] | +0.011 [+0.005, +0.017] |

## What the reading says

- **No single change of the fingerprint helps.** Every other fingerprint fits the comparison sets better than Morgan
  radius 2 (the RDKit path fingerprint most: −2.3894 against −2.4846), but none reads better on the orders: the path
  fingerprint loses 0.024 on Enveda natural products with no reference and gains 0.005 on Public natural products.
  Counts, atom pairs, torsions, radius 1 and 3 and the Tversky forms lose or do nothing.
- **The pooling and the substructure relation each help a little, and together more.** The mean of the 3 best s³T
  and the substructure relation of the first 5 relatives each gain about +0.003 to +0.006 on Public natural products;
  together (`sub5_top3`) +0.008 [+0.003, +0.013] board-like and +0.013 [+0.007, +0.019] with no reference, and +0.014
  [−0.000, +0.031] and +0.009 [+0.000, +0.020] on Enveda natural products. Inside the answer's formula the answer's
  median place by the term alone goes from 2.5 to 1 on Enveda natural products (share first 0.31 to 0.52) and from 3
  to 2 on Public natural products (0.28 to 0.35).
- **The mass test of the formula-consistent analogue removes nothing.** The shift is the mass difference of the query
  and the relative's spectrum, and every candidate formula is within the formula stage's tolerance of the query, so
  "candidate formula minus relative's formula has the shift's mass" holds for every relative whose library precursor
  matches its structure: the variant reads exactly as the default (the same f, l and an to the fourth decimal). It is
  also one value for all candidates of a formula, so it cannot reorder them. The test that the formula difference is
  a pure addition or removal drops some relatives and reads −0.005 on Enveda natural products and +0.002 on Public
  natural products. With the substructure relation (`formula_consistent_substructure`, the per-candidate form of
  "the candidate is the relative plus or minus a group") it gains on Public natural products (+0.006 and +0.008) and
  not on Enveda natural products; with the pooling as well (`fc_sub5_top3`) it reads like `sub5_top3`, a little lower.
- **The library and the depth hardly matter.** Dropping the Enamine screening library, keeping COCONUT relatives
  only, more or fewer relatives, other eps: every reading within ±0.004.
- **The modes:** the mean over the polarities gains on Public natural products with no reference (+0.006, and with
  the substructure relation and the pooling +0.017 to +0.018) and not on Enveda natural products.

**The choice**, made on the development folds before any file of the external check was captured
(`build/analogue_variants/choice.json`, 14:12): `sub5_top3`. Three combinations read within noise of each other
(`sub5_top3`, `sub5_top5_mode_mean`, `sub5_top3_mode_mean`); `sub5_top3` is the simplest (no search per polarity) and
the best of the three on Enveda natural products, the dataset closest to the hidden test. 63 variants were read, so
the chosen one's development gain is optimistic; the external check below was read once.

## The external check, read once

`sub5_top3` with f, l and an fitted on every development fold (f 2.9796, l −0.1438, an 2.9731), against the default
set as shipped, board-like (twins hidden), paired by molecule, 95 % bootstrap interval.

| dataset | molecules | default | variant | difference | up / down |
|---|---:|---:|---:|---|---|
| CASMI 2022 transfer, key row: never seen, no reference spectrum left, annotated answer | 172 | 0.378 | 0.389 | +0.011 [−0.002, +0.026] | 20 / 11 |
| CASMI 2022 transfer, PubChem-only answers of the same stratum | 201 | 0.267 | 0.263 | −0.004 [−0.016, +0.005] | 20 / 11 |
| CASMI 2022 transfer, the whole stratum | 373 | 0.318 | 0.321 | +0.003 [−0.006, +0.011] | 40 / 22 |
| CASMI 2022 transfer, the whole dataset | 468 | 0.413 | 0.416 | +0.003 [−0.004, +0.009] | 43 / 22 |
| CASMI 2017, the same stratum, annotated answer | 16 | 0.398 | 0.404 | +0.005 [−0.088, +0.099] | 3 / 2 |
| CASMI 2017, the whole dataset | 164 | 0.708 | 0.714 | +0.006 [−0.005, +0.019] | 8 / 8 |

**Forecast.** The board has moved by 0.26 to 0.57 of the key row's gain: +0.003 to +0.006, from 0.409 to 0.412 to
0.415. That is under the board's noise of 0.03; a submission could not tell the variant from the default.

## The set, and its cost

- `pipeline/isomer_rank/weight_sets/ranker-glacier-fragments-analogues-substructure.json`, written by
  `analogue_variants_read.py write-set sub5_top3` from `analogue_variants.json` (nothing typed): the default set's
  block with f 2.9796, l −0.1438, an 2.9731 and `analogue_form` {substructure 5, pool top3, modes pooled}. The default
  set and `_stage.json` are unchanged; the default set's run on Enveda natural products with the changed code equals
  the reading's, row for row and score for score.
- The stage reads the form (`analogue_term.check_form`, `form_K`, `substructure_relation`; `combiner.configure` puts
  it in the configuration only when a set names another form than the shipped one; `AnalogueIndex.find(by_polarity=)`
  for the modes `mean`, which no set uses; `Structures.smiles_of` reads the table's SMILES column). Run end to end on
  Enveda natural products (library off, the molecule's own spectra hidden from the search), the stage gives the
  harness's answer place for all 171 molecules; 170 of 171 first-100 lists are identical, the last differs by a swap
  of two near-tied rows (the harness's Tanimoto is single precision).
- **Cost.** On Enveda natural products (171 molecules, this box under a load of 44) the analogue terms took 7.0 s
  against 3.9 s for the default set, the search 8.5 s against 8.0 s: about +18 ms a molecule, so about +7 s for the
  hidden test's 400 molecules on top of the 137 s the analogue term took on Kaggle (not measured on Kaggle; Kaggle's
  cores may be slower). No shipped file changes: `structures.parquet` already holds the SMILES the relation reads, and
  the notebook attaches it for any set with the analogue term.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants.py capture DATASET   # each of the five
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py dev --variants <VARIANTS' 43 names from default to mode_max> --out build/analogue_variants/dev.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py dev --variants default substructure_top1 substructure_top10 \
        substructure_top20 scaffold sub5_top5 sub5_top3 sub10_top5 sub5_mode_mean top5_mode_mean sub5_top5_mode_mean fc_sub5_top5 \
        fc_sub5_top5_mode_mean fc_sub10 fc_sub20 --out build/analogue_variants/dev2.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py dev --variants default sub5_top3 sub5_top5_mode_mean \
        sub5_top3_mode_mean fc_sub5_top3 sub5_top3_cosine_weight sub5_top3_power5 sub3_top3 sub5_top2 --out build/analogue_variants/dev3.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py record build/analogue_variants/dev*.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py external --variant sub5_top3
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py write-set sub5_top3
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py check-stage enveda_natural_products <the stage's output>

Capturing Public natural products takes about 7 minutes and 11 GB; a development round of 43 variants about 10
minutes on 5 processes.

## Next

- The substructure relation on more relatives with a softer credit (the share of the candidate's heavy atoms the
  relative covers), or a maximum common substructure on the first 3 relatives only, timed first.
- The modes' mean with the substructure relation, read on a dataset with both polarities like the hidden test.
- The RDKit path fingerprint fits the comparison sets best of all fingerprints but reads worse on Enveda natural
  products; read it inside `sub5_top3` before setting it aside.
