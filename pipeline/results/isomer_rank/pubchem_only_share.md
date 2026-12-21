# A lower class share for PubChem-only candidates: the readings

By the registration [pubchem-only-share.md](../../docs/pubchem-only-share.md), committed before any treatment was run or read. Written by [`scripts/pubchem_only_share.py`](scripts/pubchem_only_share.py) from [`pubchem_only_share.json`](pubchem_only_share.json).

**The base** is the default set `ranker-glacier-fragments-analogues` at the shipped class share (one third), public board 0.409. **The treatments** are the same set, every weight held: the share 0.15, the share 0.05, and annotated first (every annotated candidate of a molecule before every PubChem-only one, each class by its own score: the limit of a share of 0). Board-like MRR@25 (the library rule, the query's own twins hidden, an unreachable answer scored 0), each treatment against the base, paired by molecule [95 % interval from 2,000 resamples, seed 0].

## The result

Lowering the PubChem-only share helps the annotated answers little and costs the PubChem-only answers much. On CASMI 2022 transfer's key row (172 annotated answers) the paired differences of the share 0.15, the share 0.05, annotated first are +0.005 [+0.002, +0.009], +0.009 [+0.004, +0.015], +0.009 [+0.004, +0.016]; on the 201 PubChem-only answers of the same stratum they are -0.016 [-0.029, -0.006], -0.036 [-0.053, -0.021], -0.182 [-0.228, -0.137]. Even annotated first, which sets every annotated candidate above every PubChem-only one, gains little on the key row: what holds those answers below the first place is mostly other annotated candidates, which the share does not move. On the development folds Enveda natural products reads +0.001 [+0.000, +0.002], +0.001 [+0.000, +0.002], +0.001 [+0.000, +0.003] and the never-seen molecules of Public natural products +0.001 [+0.001, +0.002], +0.003 [+0.001, +0.006], +0.005 [+0.002, +0.009]. The forecasts lie within the board's noise of the base's 0.409, so by the registered rule no treatment is proposed and the share stays one third.

## The forecasts and the submission rule

The forecast: the board forecast of a treatment is 0.409 (the base's public score) plus a factor times its paired gain on CASMI 2022 transfer's key row: at 0.57 (the six earlier board moves without new GLACIER simulations), and the range at 0.26 to 0.35 (what the board moved for the last two submissions, the base among them). Board differences under 0.03 are noise. The rule: at most one treatment is proposed for submission: the one with the highest forecast at 0.57, and only if 0.57 times its gain on the key row is at least 0.03 and the key row's paired interval lies above 0; on a tie the larger share (0.15, then 0.05, then annotated first); otherwise none.

| treatment | the key row (172): the paired gain [interval] | the forecast at 0.57 | the range at 0.26 to 0.35 | 0.57 × gain ≥ 0.03 and interval above 0 |
|---|---|---:|---|---|
| the share 0.15 | +0.005 [+0.002, +0.009] | 0.412 | 0.410 to 0.411 | no |
| the share 0.05 | +0.009 [+0.004, +0.015] | 0.414 | 0.411 to 0.412 | no |
| annotated first | +0.009 [+0.004, +0.016] | 0.414 | 0.411 to 0.412 | no |

**What the rule gives: no treatment is proposed.** No treatment's gain on the key row reaches 0.053, the gain whose forecast move (0.57 × gain) is the board's noise of 0.03; every forecast lies within 0.03 of the base's 0.409.

### The probe reading of annotated first

X = +0.009 [+0.004, +0.016], the gain on the key row's 172 annotated answers; Y = +0.182 [+0.137, +0.228], the loss on the same stratum's 201 PubChem-only answers. The board score of annotated first if a share s of the hidden test's answers is PubChem-only: board(s) = 0.409 + k ((1 - s) X - s Y): X the paired gain of annotated first on the key row's annotated answers, Y the paired loss on the same stratum's PubChem-only answers, s the share of PubChem-only answers in the hidden test, k the board's factor.

| s | at k = 0.57 | at k = 0.26 | at k = 0.35 |
|---:|---:|---:|---:|
| 0 | 0.414 | 0.411 | 0.412 |
| 0.1 | 0.403 | 0.406 | 0.406 |
| 0.2 | 0.392 | 0.401 | 0.399 |
| 0.3 | 0.382 | 0.397 | 0.392 |

**How weak the estimate would be.** One board score B estimates s = (k X − (B − 0.409)) / (k (X + Y)). The board's noise of 0.03 moves that estimate by 0.274 at k = 0.57 (0.602 at 0.26, 0.447 at 0.35). k is itself known only to lie between about 0.26 and 0.57, and it scales the answer. CASMI 2022 transfer is not the hidden test (other instruments, other documentation), and the hidden test's answers that are in no database score 0 under every treatment, diluting X and Y alike. The estimate is a probe, not a rule.

## The development folds

Folds 0 to 4. Read on 2026-11-17, before the external check.

| dataset | molecules | answers | the share 0.15 | the share 0.05 | annotated first |
|---|---|---|---|---|---|
| Enveda natural products | every molecule | every answer | 0.830 → 0.831, +0.001 [+0.000, +0.002] (2 up, 0 down; n 168) | 0.830 → 0.831, +0.001 [+0.000, +0.002] (2 up, 0 down; n 168) | 0.830 → 0.832, +0.001 [+0.000, +0.003] (3 up, 0 down; n 168) |
| Enveda natural products | every molecule | annotated answers | 0.829 → 0.830, +0.001 [+0.000, +0.002] (2 up, 0 down; n 167) | 0.829 → 0.830, +0.001 [+0.000, +0.002] (2 up, 0 down; n 167) | 0.829 → 0.830, +0.001 [+0.000, +0.003] (3 up, 0 down; n 167) |
| Enveda natural products | every molecule | PubChem-only answers | 1.000 → 1.000, +0.000 [+0.000, +0.000] (0 up, 0 down; n 1) | 1.000 → 1.000, +0.000 [+0.000, +0.000] (0 up, 0 down; n 1) | 1.000 → 1.000, +0.000 [+0.000, +0.000] (0 up, 0 down; n 1) |
| TIMS Bench plant standards | every molecule | every answer | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down; n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down; n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down; n 17) |
| TIMS Bench plant standards | every molecule | annotated answers | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down; n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down; n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down; n 17) |
| TIMS Bench plant standards | every molecule | PubChem-only answers | – (n 0) | – (n 0) | – (n 0) |
| Public natural products | every molecule | every answer | 0.706 → 0.708, +0.002 [+0.001, +0.003] (84 up, 3 down; n 3226) | 0.706 → 0.709, +0.003 [+0.002, +0.004] (97 up, 5 down; n 3226) | 0.706 → 0.709, +0.003 [+0.002, +0.004] (104 up, 10 down; n 3226) |
| Public natural products | every molecule | annotated answers | 0.708 → 0.710, +0.002 [+0.001, +0.003] (82 up, 0 down; n 3156) | 0.708 → 0.711, +0.003 [+0.002, +0.004] (95 up, 0 down; n 3156) | 0.708 → 0.712, +0.004 [+0.002, +0.005] (102 up, 0 down; n 3156) |
| Public natural products | every molecule | PubChem-only answers | 0.614 → 0.611, -0.003 [-0.008, +0.001] (2 up, 3 down; n 70) | 0.614 → 0.610, -0.004 [-0.009, +0.000] (2 up, 5 down; n 70) | 0.614 → 0.580, -0.034 [-0.059, -0.013] (2 up, 10 down; n 70) |
| Public natural products | the ranker never saw | every answer | 0.663 → 0.664, +0.001 [+0.001, +0.002] (26 up, 0 down; n 844) | 0.663 → 0.666, +0.003 [+0.001, +0.006] (31 up, 0 down; n 844) | 0.663 → 0.668, +0.005 [+0.002, +0.009] (34 up, 0 down; n 844) |
| Public natural products | the ranker never saw | annotated answers | 0.663 → 0.664, +0.001 [+0.001, +0.002] (26 up, 0 down; n 844) | 0.663 → 0.666, +0.003 [+0.001, +0.006] (31 up, 0 down; n 844) | 0.663 → 0.668, +0.005 [+0.002, +0.009] (34 up, 0 down; n 844) |
| Public natural products | the ranker never saw | PubChem-only answers | – (n 0) | – (n 0) | – (n 0) |
| GNPS timsTOF stress | every molecule | every answer | 0.663 → 0.662, -0.001 [-0.001, -0.000] (54 up, 90 down; n 8012) | 0.663 → 0.660, -0.002 [-0.004, -0.001] (71 up, 157 down; n 8012) | 0.663 → 0.624, -0.039 [-0.043, -0.035] (80 up, 579 down; n 8012) |
| GNPS timsTOF stress | every molecule | annotated answers | 0.426 → 0.427, +0.001 [+0.000, +0.001] (28 up, 0 down; n 3454) | 0.426 → 0.428, +0.001 [+0.001, +0.002] (38 up, 1 down; n 3454) | 0.426 → 0.429, +0.003 [+0.002, +0.004] (45 up, 0 down; n 3454) |
| GNPS timsTOF stress | every molecule | PubChem-only answers | 0.842 → 0.840, -0.002 [-0.003, -0.001] (26 up, 90 down; n 4558) | 0.842 → 0.837, -0.005 [-0.007, -0.004] (33 up, 156 down; n 4558) | 0.842 → 0.771, -0.071 [-0.078, -0.064] (35 up, 579 down; n 4558) |
| GNPS timsTOF stress | the ranker never saw | every answer | 0.460 → 0.461, +0.000 [-0.001, +0.001] (27 up, 19 down; n 2341) | 0.460 → 0.460, -0.000 [-0.002, +0.001] (39 up, 32 down; n 2341) | 0.460 → 0.442, -0.018 [-0.024, -0.013] (48 up, 96 down; n 2341) |
| GNPS timsTOF stress | the ranker never saw | annotated answers | 0.376 → 0.376, +0.001 [+0.000, +0.002] (20 up, 0 down; n 1841) | 0.376 → 0.377, +0.001 [+0.001, +0.002] (28 up, 1 down; n 1841) | 0.376 → 0.378, +0.003 [+0.002, +0.004] (36 up, 0 down; n 1841) |
| GNPS timsTOF stress | the ranker never saw | PubChem-only answers | 0.773 → 0.772, -0.001 [-0.005, +0.003] (7 up, 19 down; n 500) | 0.773 → 0.767, -0.005 [-0.013, +0.002] (11 up, 31 down; n 500) | 0.773 → 0.677, -0.096 [-0.120, -0.074] (12 up, 96 down; n 500) |

The two classes of the answers (below, "Two definitions of the class"):

| dataset | molecules | annotated answers (the readings' class) | of them, the stage scores PubChem-only | PubChem-only answers | of them, the stage scores annotated | answers not among the candidates |
|---|---|---:|---:|---:|---:|---:|
| Enveda natural products | every molecule | 167 | 0 | 1 | 1 | 2 |
| TIMS Bench plant standards | every molecule | 17 | 0 | 0 | 0 | 0 |
| Public natural products | every molecule | 3156 | 22 | 70 | 57 | 58 |
| Public natural products | the ranker never saw | 844 | 0 | 0 | 0 | 16 |
| GNPS timsTOF stress | every molecule | 3454 | 1473 | 4558 | 2723 | 709 |
| GNPS timsTOF stress | the ranker never saw | 1841 | 864 | 500 | 240 | 217 |

### The checks

| dataset | the base equals the branch's reading | annotated answers ranked lower, library off (all; the stage scores the answer PubChem-only; explained by a changed shortlist; unexplained): the share 0.15, the share 0.05, annotated first | counts by class add up |
|---|---|---|---|
| Enveda natural products | yes (171 molecules, 0 differ) | 0, 0, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0 | yes |
| TIMS Bench plant standards | yes (17 molecules, 0 differ) | 0, 0, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0 | yes |
| Public natural products | yes (3332 molecules, 0 differ) | 19, 11, 8, 0; 21, 14, 7, 0; 27, 21, 6, 0 | yes |
| GNPS timsTOF stress | yes (8033 molecules, 0 differ) | 296, 296, 0, 0; 455, 454, 1, 0; 1272, 1272, 0, 0 | yes |

Why the answers the stage scores annotated and that ranked lower did (a molecule can count under two): the answer left the 100 kept: 3; a candidate whose shortlist terms changed overtook it: 22; the answer's own shortlist term fell: 13.

**Two definitions of the class.** The readings split the answers by the evaluation build's class (`pubchem_only`: in PubChem and not in COCONUT, over every key of the answer), the one the standard page and the key row use. The share acts on the stage's class (any of the 13 database flags of `score.ANNOTATION_FLAGS` on the candidate's own key). Where they disagree, an "annotated" answer can be one the stage scores PubChem-only, and it falls by design. The tables give, per stratum, how many answers the two classes put differently.

## The external check (read once)

Read on 2026-11-17.

| dataset | molecules | answers | the share 0.15 | the share 0.05 | annotated first |
|---|---|---|---|---|---|
| CASMI 2022 transfer | every molecule | every answer | 0.413 → 0.408, -0.005 [-0.010, -0.000] (31 up, 41 down; n 468) | 0.413 → 0.402, -0.012 [-0.019, -0.004] (35 up, 59 down; n 468) | 0.413 → 0.339, -0.074 [-0.095, -0.053] (38 up, 98 down; n 468) |
| CASMI 2022 transfer | every molecule | annotated answers | 0.505 → 0.509, +0.004 [+0.002, +0.007] (27 up, 0 down; n 250) | 0.505 → 0.512, +0.007 [+0.003, +0.012] (31 up, 0 down; n 250) | 0.505 → 0.513, +0.009 [+0.004, +0.014] (34 up, 1 down; n 250) |
| CASMI 2022 transfer | every molecule | PubChem-only answers | 0.308 → 0.293, -0.015 [-0.026, -0.006] (4 up, 41 down; n 218) | 0.308 → 0.275, -0.033 [-0.049, -0.020] (4 up, 59 down; n 218) | 0.308 → 0.140, -0.168 [-0.210, -0.128] (4 up, 97 down; n 218) |
| CASMI 2022 transfer | **the key row**: never seen, reachable, no reference spectrum left, annotated answer | every answer | 0.378 → 0.383, +0.005 [+0.002, +0.009] (23 up, 0 down; n 172) | 0.378 → 0.387, +0.009 [+0.004, +0.015] (27 up, 0 down; n 172) | 0.378 → 0.388, +0.009 [+0.004, +0.016] (30 up, 1 down; n 172) |
| CASMI 2022 transfer | **the key row**: never seen, reachable, no reference spectrum left, annotated answer | annotated answers | 0.378 → 0.383, +0.005 [+0.002, +0.009] (23 up, 0 down; n 172) | 0.378 → 0.387, +0.009 [+0.004, +0.015] (27 up, 0 down; n 172) | 0.378 → 0.388, +0.009 [+0.004, +0.016] (30 up, 1 down; n 172) |
| CASMI 2022 transfer | **the key row**: never seen, reachable, no reference spectrum left, annotated answer | PubChem-only answers | – (n 0) | – (n 0) | – (n 0) |
| CASMI 2022 transfer | the same stratum, PubChem-only answer | every answer | 0.267 → 0.251, -0.016 [-0.029, -0.006] (4 up, 41 down; n 201) | 0.267 → 0.231, -0.036 [-0.053, -0.021] (4 up, 59 down; n 201) | 0.267 → 0.085, -0.182 [-0.228, -0.137] (4 up, 97 down; n 201) |
| CASMI 2022 transfer | the same stratum, PubChem-only answer | annotated answers | – (n 0) | – (n 0) | – (n 0) |
| CASMI 2022 transfer | the same stratum, PubChem-only answer | PubChem-only answers | 0.267 → 0.251, -0.016 [-0.029, -0.006] (4 up, 41 down; n 201) | 0.267 → 0.231, -0.036 [-0.053, -0.021] (4 up, 59 down; n 201) | 0.267 → 0.085, -0.182 [-0.228, -0.137] (4 up, 97 down; n 201) |
| CASMI 2022 transfer | the stratum, both classes | every answer | 0.318 → 0.312, -0.006 [-0.013, -0.001] (27 up, 41 down; n 373) | 0.318 → 0.303, -0.015 [-0.025, -0.007] (31 up, 59 down; n 373) | 0.318 → 0.224, -0.094 [-0.119, -0.070] (34 up, 98 down; n 373) |
| CASMI 2022 transfer | the stratum, both classes | annotated answers | 0.378 → 0.383, +0.005 [+0.002, +0.009] (23 up, 0 down; n 172) | 0.378 → 0.387, +0.009 [+0.004, +0.015] (27 up, 0 down; n 172) | 0.378 → 0.388, +0.009 [+0.004, +0.016] (30 up, 1 down; n 172) |
| CASMI 2022 transfer | the stratum, both classes | PubChem-only answers | 0.267 → 0.251, -0.016 [-0.029, -0.006] (4 up, 41 down; n 201) | 0.267 → 0.231, -0.036 [-0.053, -0.021] (4 up, 59 down; n 201) | 0.267 → 0.085, -0.182 [-0.228, -0.137] (4 up, 97 down; n 201) |
| CASMI 2017 | every molecule | every answer | 0.708 → 0.709, +0.001 [-0.000, +0.002] (5 up, 2 down; n 164) | 0.708 → 0.709, +0.001 [-0.000, +0.002] (5 up, 2 down; n 164) | 0.708 → 0.704, -0.004 [-0.019, +0.007] (7 up, 4 down; n 164) |
| CASMI 2017 | every molecule | annotated answers | 0.720 → 0.721, +0.001 [+0.000, +0.002] (5 up, 0 down; n 158) | 0.720 → 0.721, +0.001 [+0.000, +0.003] (5 up, 0 down; n 158) | 0.720 → 0.724, +0.005 [+0.001, +0.011] (7 up, 0 down; n 158) |
| CASMI 2017 | every molecule | PubChem-only answers | 0.407 → 0.402, -0.006 [-0.014, +0.000] (0 up, 2 down; n 6) | 0.407 → 0.395, -0.013 [-0.031, +0.000] (0 up, 2 down; n 6) | 0.407 → 0.181, -0.227 [-0.546, -0.037] (0 up, 4 down; n 6) |

The two classes of the answers:

| dataset | molecules | annotated answers (the readings' class) | of them, the stage scores PubChem-only | PubChem-only answers | of them, the stage scores annotated | answers not among the candidates |
|---|---|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 250 | 1 | 218 | 35 | 8 |
| CASMI 2022 transfer | the key row | 172 | 0 | 0 | 0 | 4 |
| CASMI 2022 transfer | the same stratum, PubChem-only answer | 0 | 0 | 201 | 20 | 0 |
| CASMI 2017 | every molecule | 158 | 0 | 6 | 1 | 1 |

### The checks

| dataset | the base equals the branch's reading | annotated answers ranked lower, library off (all; the stage scores the answer PubChem-only; explained by a changed shortlist; unexplained): the share 0.15, the share 0.05, annotated first | counts by class add up |
|---|---|---|---|
| CASMI 2022 transfer | yes (468 molecules, 0 differ) | 0, 0, 0, 0; 0, 0, 0, 0; 1, 0, 1, 0 | yes |
| CASMI 2017 | yes (164 molecules, 0 differ) | 0, 0, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0 | yes |

Why the answers the stage scores annotated and that ranked lower did (a molecule can count under two): the answer's own shortlist term fell: 1; a candidate whose shortlist terms changed overtook it: 1.

**Two definitions of the class.** The readings split the answers by the evaluation build's class (`pubchem_only`: in PubChem and not in COCONUT, over every key of the answer), the one the standard page and the key row use. The share acts on the stage's class (any of the 13 database flags of `score.ANNOTATION_FLAGS` on the candidate's own key). Where they disagree, an "annotated" answer can be one the stage scores PubChem-only, and it falls by design. The tables give, per stratum, how many answers the two classes put differently.

## The Kaggle path: the local dry runs

On the public test file (/home/dean/mass-spec/data/competition/test.parquet), 2026-11-17. The default path before the change (commit 4f8bead92d9df1921c77749baf52255de2393493) and after it (commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa): `submission.csv` the same byte for byte (SHA-256 706a83b7969c… and 706a83b7969c…). The treatment run (q 0.3333, annotated first True) passes the submission's own check (400 molecules, every guess parsed in RDKit); its first guess differs from the default path's for 11 molecules. The same treatment run as the notebook would run it (build/pubchem_only_share/dry_run/annotated_first_codezip: the SHARE line `kaggle_upload.py notebook --share` writes, `notebook.share_options`, `submission.run` from the extracted `code.zip`, no store of simulations: 37874 structures simulated in the run) writes the same `submission.csv` byte for byte.

## The runs read

Each checked before it was read: the set, the share, the class order, the library off, the tree's candidates.

- Enveda natural products, the base: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/enveda_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues_nolib` (q 0.3333, annotated first False; GLACIER: 16914 structures, 0 simulated in the run; commit 4f8bead92d9df1921c77749baf52255de2393493)
- Enveda natural products, the share 0.15: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/enveda_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p15_nolib` (q 0.15, annotated first False; GLACIER: 16892 structures, 8 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- Enveda natural products, the share 0.05: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/enveda_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p05_nolib` (q 0.05, annotated first False; GLACIER: 16873 structures, 10 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- Enveda natural products, annotated first: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/enveda_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__annotated_first_nolib` (q 0.3333, annotated first True; GLACIER: 16798 structures, 34 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- TIMS Bench plant standards, the base: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/timsbench_plant_standards/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues_nolib` (q 0.3333, annotated first False; GLACIER: 1700 structures, 0 simulated in the run; commit 4f8bead92d9df1921c77749baf52255de2393493)
- TIMS Bench plant standards, the share 0.15: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/timsbench_plant_standards/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p15_nolib` (q 0.15, annotated first False; GLACIER: 1700 structures, 1 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- TIMS Bench plant standards, the share 0.05: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/timsbench_plant_standards/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p05_nolib` (q 0.05, annotated first False; GLACIER: 1700 structures, 5 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- TIMS Bench plant standards, annotated first: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/timsbench_plant_standards/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__annotated_first_nolib` (q 0.3333, annotated first True; GLACIER: 1700 structures, 4 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- Public natural products, the base: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/public_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues_nolib` (q 0.3333, annotated first False; GLACIER: 244270 structures, 0 simulated in the run; commit 4f8bead92d9df1921c77749baf52255de2393493)
- Public natural products, the share 0.15: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/public_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p15_nolib` (q 0.15, annotated first False; GLACIER: 239582 structures, 229 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- Public natural products, the share 0.05: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/public_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p05_nolib` (q 0.05, annotated first False; GLACIER: 234755 structures, 200 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- Public natural products, annotated first: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/public_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__annotated_first_nolib` (q 0.3333, annotated first True; GLACIER: 222376 structures, 367 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- GNPS timsTOF stress, the base: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/gnps_timstof_stress/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues_nolib` (q 0.3333, annotated first False; GLACIER: 732100 structures, 0 simulated in the run; commit 4f8bead92d9df1921c77749baf52255de2393493)
- GNPS timsTOF stress, the share 0.15: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/gnps_timstof_stress/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p15_nolib` (q 0.15, annotated first False; GLACIER: 725249 structures, 634 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- GNPS timsTOF stress, the share 0.05: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/gnps_timstof_stress/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p05_nolib` (q 0.05, annotated first False; GLACIER: 714143 structures, 652 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- GNPS timsTOF stress, annotated first: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/gnps_timstof_stress/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__annotated_first_nolib` (q 0.3333, annotated first True; GLACIER: 633980 structures, 2052 simulated in the run; commit b73eaa39e76b5e06ba229e82349b6ceb1b083faa)
- CASMI 2022 transfer, the base: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2022_transfer/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues_nolib` (q 0.3333, annotated first False; GLACIER: 37249 structures, 0 simulated in the run; commit 4f8bead92d9df1921c77749baf52255de2393493)
- CASMI 2022 transfer, the share 0.15: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2022_transfer/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p15_nolib` (q 0.15, annotated first False; GLACIER: 37034 structures, 7 simulated in the run; commit 2e8926866f0afa96deb8811a39115f964aeb7cf6)
- CASMI 2022 transfer, the share 0.05: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2022_transfer/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p05_nolib` (q 0.05, annotated first False; GLACIER: 36836 structures, 19 simulated in the run; commit 2e8926866f0afa96deb8811a39115f964aeb7cf6)
- CASMI 2022 transfer, annotated first: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2022_transfer/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__annotated_first_nolib` (q 0.3333, annotated first True; GLACIER: 36419 structures, 43 simulated in the run; commit 2e8926866f0afa96deb8811a39115f964aeb7cf6)
- CASMI 2017, the base: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2017/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues_nolib` (q 0.3333, annotated first False; GLACIER: 15316 structures, 0 simulated in the run; commit 4f8bead92d9df1921c77749baf52255de2393493)
- CASMI 2017, the share 0.15: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2017/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p15_nolib` (q 0.15, annotated first False; GLACIER: 15268 structures, 10 simulated in the run; commit 2e8926866f0afa96deb8811a39115f964aeb7cf6)
- CASMI 2017, the share 0.05: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2017/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__share_0p05_nolib` (q 0.05, annotated first False; GLACIER: 15218 structures, 5 simulated in the run; commit 2e8926866f0afa96deb8811a39115f964aeb7cf6)
- CASMI 2017, annotated first: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/casmi2017/up_to_3_spectra/isomer_rank_ranker_glacier_fragments_analogues__annotated_first_nolib` (q 0.3333, annotated first True; GLACIER: 15047 structures, 10 simulated in the run; commit 2e8926866f0afa96deb8811a39115f964aeb7cf6)
