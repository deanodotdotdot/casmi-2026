# gap2-npanatomy: where the recipe loses on the Enveda natural-product slice (6 November 2026)

**Question.** On the `np` dev slice (the organisers' `enveda-np-examples`: 171 dev molecules, all would-be A, 799
timsTOF spectra, nine adducts, both polarities), where does the recipe lose reciprocal rank with the molecule's
reference spectra visible (class 1) and hidden (class 2), and does the loss sit in particular adducts, polarities or
spectrum counts? A diagnosis: one fit, no new columns, beside the would-be A molecules of the `gnps` slice.

**Answer.**

- Both classes lose 0.12, nearly all of it to same-formula isomers ranked above the answer (32 of 32 and 29 of 30
  leaders). The first stage costs at most 0.012. This is the gnps slice's main cause too.
- **On this slice the visible references buy the model nothing**: class 1 minus class 2 is -0.001 [-0.044, +0.043]
  (gnps: +0.041 [+0.020, +0.064]). Yet ordering the 300 by `lib_best_cosine` alone reads 0.952 [0.924, 0.977] in
  class 1 against the model's 0.877: the model is 0.075 [0.044, 0.110] below one of its own columns (29 molecules
  worse, 4 better). The gap sits at molecules with more than 50 reference spectra, on np (-0.084, n 133) and on gnps
  (-0.084, n 116) alike, and np is 78 % such molecules.
- In class 2 a third of the leaders (10 of 30) are isomers that are library hits themselves (gnps: 17 of 152).
- No interpretable adduct, polarity or spectrum-count cell differs from the rest beyond its interval. The direction,
  in both classes: molecules without an `[M+H]+` spectrum and with one spectrum are weaker, with five or more stronger.

**Method.** `rankers/quickscreen.py fit --out build/quickscreen/base_ng --drop` GLACIER's seven columns (85 features
left, tier 2, 720 rounds, 8 threads, seed 0; [fit.json](fit.json)), read once against itself over all 2,146 dev
molecules ([screen_all.json](screen_all.json): every difference 0; np 0.8775 and 0.8781).
`rankers/gap2_npanatomy/npanatomy.py` scores the ordinary tier-1 table with `labtools.evaluate.score_frame`, checks
its ranks against that read's per-molecule ranks (825 class-1 and 877 class-2 molecules, all agree), and decomposes
the loss. Every number here is in [npanatomy.json](npanatomy.json); [tables.md](tables.md) holds every table,
including the gnps cells. MRR@25; intervals are 95 % bootstraps over molecules, 2,000 resamples, seed 0. Class 1 is
read over molecules with other reference spectra (all 171 np; 654 gnps), class 2 over all (171; 706). The final slice
is never loaded.

**Read against.** The model has no GLACIER columns, so its readings are a lower bound on the champion. Seed noise
(`results/gap/bag/README.md`): a dev group moves by up to 0.017 and a refs-0 subset (51 to 78 molecules) by up to
0.032 on a reseed; the bootstrap intervals do not contain that. The cells of section 4 are 13 to 142 molecules.

## 1. Loss decomposition (molecules; MRR@25 lost)

| population | n | MRR | not in the 300 | in 300, rank > 25 | rank 2 to 25 | rank 1 |
|---|---:|---|---|---|---|---:|
| np_class1 | 171 | 0.877 [0.836, 0.916] | 1; 0.006 [0.000, 0.018] | 1; 0.006 [0.000, 0.018] | 31; 0.111 [0.075, 0.151] | 138 |
| np_class2 | 171 | 0.878 [0.836, 0.918] | 2; 0.012 [0.000, 0.029] | 0; 0.000 [0.000, 0.000] | 30; 0.110 [0.073, 0.148] | 139 |
| gnps_A_class1 | 654 | 0.877 [0.854, 0.899] | 12; 0.018 [0.008, 0.029] | 7; 0.011 [0.003, 0.020] | 88; 0.094 [0.074, 0.112] | 547 |
| gnps_A_class2 | 706 | 0.820 [0.794, 0.843] | 23; 0.033 [0.020, 0.047] | 9; 0.013 [0.006, 0.023] | 143; 0.135 [0.114, 0.155] | 531 |

Rank of the answer (molecules): np_class1: 1 138, 2 18, 3 4, 4-5 5, 6-10 3, 11-25 1, 26-300 1; np_class2: 1 139, 2 16, 3 6, 4-5 3, 6-10 3, 11-25 2, 26-300 0; gnps_A_class1: 1 547, 2 33, 3 14, 4-5 13, 6-10 15, 11-25 13, 26-300 7; gnps_A_class2: 1 531, 2 61, 3 26, 4-5 19, 6-10 25, 11-25 12, 26-300 9

Class 1 minus class 2 on the same molecules (refs >= 1): np: -0.0006 [-0.0438, +0.0426], n 171, class 1 better on 21, worse on 26; gnps_A: +0.0414 [+0.0195, +0.0637], n 654, class 1 better on 89, worse on 61

## 2. Who is first (answer among the 300, not first)

| population | lists | leader same formula | leader tier B | leader a library hit | answer a library hit | lost to: isomer hit / isomer no hit / other-formula hit / other-formula no hit (n; MRR) |
|---|---:|---:|---:|---:|---:|---|
| np_class1 | 32 | 32 | 2 | 11 | 18 | 11; 0.046 / 21; 0.070 / 0; 0.000 / 0; 0.000 |
| np_class2 | 30 | 29 | 2 | 10 | 0 | 10; 0.035 / 19; 0.072 / 0; 0.000 / 1; 0.003 |
| gnps_A_class1 | 95 | 88 | 15 | 10 | 30 | 10; 0.009 / 78; 0.086 / 0; 0.000 / 7; 0.009 |
| gnps_A_class2 | 152 | 143 | 36 | 17 | 0 | 17; 0.014 / 126; 0.123 / 0; 0.000 / 9; 0.010 |

"Library hit" is `lib_above_cutoff`. In class 1 the answer is itself a hit in 124 of 171 np molecules (MRR 0.911 on
them) and 466 of 654 gnps ones (0.961). Leader and answer by hit, lists and MRR lost:

| population | leader hit, answer hit | leader hit, answer not | leader not, answer hit | neither |
|---|---|---|---|---|
| np_class1 | 6; 0.023 | 5; 0.024 | 12; 0.042 | 9; 0.028 |
| np_class2 | 0; 0.000 | 10; 0.035 | 0; 0.000 | 20; 0.075 |
| gnps_A_class1 | 8; 0.007 | 2; 0.002 | 22; 0.021 | 63; 0.074 |
| gnps_A_class2 | 0; 0.000 | 17; 0.014 | 0; 0.000 | 135; 0.133 |

Answer against the leader, shares better / equal / worse (NaN counts as worst):

| column | np_class1 (32) | np_class2 (30) | gnps_A_class1 (95) | gnps_A_class2 (152) |
|---|---|---|---|---|
| `lib_best_cosine` | 0.75 / 0.03 / 0.22 | 0.00 / 0.57 / 0.43 | 0.74 / 0.17 / 0.09 | 0.00 / 0.84 / 0.16 |
| `lib_rank` | 0.66 / 0.03 / 0.31 | 0.00 / 0.57 / 0.43 | 0.78 / 0.09 / 0.13 | 0.00 / 0.81 / 0.19 |
| `pop` | 0.72 / 0.03 / 0.25 | 0.57 / 0.10 / 0.33 | 0.84 / 0.01 / 0.15 | 0.59 / 0.14 / 0.27 |
| `n_taxa` | 0.75 / 0.03 / 0.22 | 0.57 / 0.20 / 0.23 | 0.60 / 0.22 / 0.18 | 0.30 / 0.46 / 0.24 |
| `ranker_z` | 0.50 / 0.00 / 0.50 | 0.60 / 0.00 / 0.40 | 0.44 / 0.00 / 0.56 | 0.45 / 0.00 / 0.55 |
| `frag2_weighted` | 0.16 / 0.53 / 0.31 | 0.20 / 0.30 / 0.50 | 0.27 / 0.35 / 0.38 | 0.28 / 0.28 / 0.45 |
| `analogue_ap` | 0.59 / 0.03 / 0.38 | 0.23 / 0.00 / 0.77 | 0.52 / 0.07 / 0.41 | 0.18 / 0.05 / 0.76 |
| `poolstruct_np` | 0.44 / 0.00 / 0.56 | 0.60 / 0.00 / 0.40 | 0.53 / 0.00 / 0.47 | 0.56 / 0.00 / 0.44 |
| `mass_error_ppm` | 0.22 / 0.78 / 0.00 | 0.23 / 0.73 / 0.03 | 0.23 / 0.56 / 0.21 | 0.28 / 0.53 / 0.19 |

In np class 1 the answer has the higher library cosine than the leader in 24 of the 32 lists (0.082 of MRR lost in
them), the higher `pop` in 23 and the higher `analogue_ap` in 19: the columns named in the brief mostly favour the
answer, and the model still orders the leader first. Its gain is 53 % `s4_rank` ([fit.json](fit.json)), and S4's own
order reads 0.887 there. In np class 2 the analogue score prefers the leader in 77 % and the library columns in 43 %
(never the answer: its references are hidden); the documentation counts prefer the answer in 57 %.

MRR at stake if one kind of competitor above the answer were removed (kinds overlap; bounds, not gains):

| removed | np_class1 | np_class2 | gnps_A_class1 | gnps_A_class2 |
|---|---|---|---|---|
| same_formula_isomers | +0.117 [0.079, 0.157] | +0.107 [0.071, 0.145] | +0.091 [0.073, 0.110] | +0.131 [0.111, 0.151] |
| other_formulas | +0.000 [0.000, 0.000] | +0.003 [0.000, 0.009] | +0.003 [0.000, 0.006] | +0.006 [0.002, 0.011] |
| tier_A_competitors | +0.080 [0.054, 0.109] | +0.088 [0.058, 0.122] | +0.069 [0.054, 0.085] | +0.089 [0.073, 0.106] |
| tier_B_competitors | +0.012 [0.003, 0.024] | +0.006 [0.001, 0.013] | +0.013 [0.007, 0.019] | +0.025 [0.016, 0.033] |
| library_hits | +0.014 [0.004, 0.025] | +0.023 [0.009, 0.039] | +0.006 [0.003, 0.011] | +0.009 [0.005, 0.015] |
| non_hits | +0.075 [0.049, 0.105] | +0.076 [0.046, 0.107] | +0.094 [0.075, 0.114] | +0.132 [0.111, 0.153] |
| same_formula_library_hits | +0.014 [0.004, 0.025] | +0.023 [0.009, 0.039] | +0.006 [0.003, 0.011] | +0.009 [0.005, 0.015] |
| same_formula_non_hits | +0.075 [0.049, 0.105] | +0.073 [0.044, 0.104] | +0.081 [0.064, 0.098] | +0.116 [0.097, 0.134] |

## 3. Single-column orders within the 300 (ties by S4's position, NaN last)

| order | np_class1 | np_class2 | gnps_A_class1 | gnps_A_class2 |
|---|---|---|---|---|
| the model (`base_ng`) | 0.877 [0.836, 0.916] | 0.878 [0.836, 0.918] | 0.877 [0.854, 0.899] | 0.820 [0.794, 0.843] |
| `position` | 0.887 [0.846, 0.924] | 0.729 [0.680, 0.779] | 0.873 [0.850, 0.895] | 0.746 [0.718, 0.772] |
| `lib_best_cosine` | 0.952 [0.924, 0.977] | 0.279 [0.236, 0.323] | 0.884 [0.862, 0.904] | 0.351 [0.326, 0.374] |
| `lib_rank` | 0.898 [0.861, 0.932] | 0.261 [0.219, 0.304] | 0.878 [0.855, 0.899] | 0.294 [0.273, 0.316] |
| `pop` | 0.746 [0.693, 0.802] | 0.740 [0.687, 0.799] | 0.680 [0.652, 0.707] | 0.653 [0.625, 0.679] |
| `n_taxa` | 0.700 [0.643, 0.756] | 0.693 [0.635, 0.749] | 0.540 [0.511, 0.571] | 0.498 [0.469, 0.525] |
| `ranker_z` | 0.545 [0.489, 0.603] | 0.542 [0.485, 0.600] | 0.645 [0.616, 0.673] | 0.624 [0.595, 0.653] |
| `frag2_weighted` | 0.179 [0.139, 0.226] | 0.169 [0.131, 0.213] | 0.247 [0.219, 0.275] | 0.236 [0.211, 0.262] |
| `analogue_ap` | 0.900 [0.861, 0.939] | 0.450 [0.393, 0.505] | 0.857 [0.831, 0.882] | 0.336 [0.308, 0.363] |
| `poolstruct_np` | 0.115 [0.082, 0.152] | 0.114 [0.081, 0.152] | 0.101 [0.087, 0.116] | 0.095 [0.081, 0.108] |
| `mass_error_ppm` | 0.208 [0.157, 0.265] | 0.169 [0.123, 0.218] | 0.154 [0.130, 0.178] | 0.135 [0.114, 0.155] |

The model minus each single-column order, paired on the same molecules (molecules where the model is better / worse):

| order | np_class1 | np_class2 | gnps_A_class1 | gnps_A_class2 |
|---|---|---|---|---|
| `position` | -0.010 [-0.051, +0.031] (17 / 22) | +0.149 [+0.098, +0.198] (60 / 13) | +0.004 [-0.013, +0.022] (64 / 66) | +0.074 [+0.055, +0.095] (162 / 63) |
| `lib_best_cosine` | -0.075 [-0.110, -0.044] (4 / 29) | +0.599 [+0.540, +0.656] (142 / 7) | -0.006 [-0.026, +0.013] (61 / 74) | +0.469 [+0.442, +0.494] (524 / 28) |
| `lib_rank` | -0.021 [-0.059, +0.017] (14 / 24) | +0.617 [+0.560, +0.672] (145 / 6) | -0.001 [-0.021, +0.019] (60 / 75) | +0.525 [+0.498, +0.552] (566 / 23) |
| `pop` | +0.132 [+0.072, +0.187] (52 / 20) | +0.138 [+0.084, +0.186] (53 / 10) | +0.198 [+0.165, +0.231] (266 / 74) | +0.167 [+0.140, +0.195] (275 / 87) |
| `n_taxa` | +0.178 [+0.117, +0.242] (62 / 22) | +0.185 [+0.132, +0.238] (66 / 10) | +0.337 [+0.304, +0.371] (354 / 47) | +0.322 [+0.294, +0.351] (391 / 41) |
| `ranker_z` | +0.333 [+0.271, +0.391] (100 / 7) | +0.336 [+0.274, +0.395] (97 / 10) | +0.232 [+0.205, +0.261] (275 / 29) | +0.195 [+0.172, +0.222] (289 / 43) |
| `frag2_weighted` | +0.698 [+0.642, +0.748] (152 / 1) | +0.709 [+0.654, +0.760] (154 / 1) | +0.630 [+0.601, +0.661] (524 / 10) | +0.584 [+0.554, +0.613] (563 / 12) |
| `analogue_ap` | -0.023 [-0.056, +0.009] (13 / 23) | +0.428 [+0.372, +0.484] (115 / 3) | +0.020 [+0.001, +0.038] (73 / 43) | +0.484 [+0.454, +0.516] (508 / 16) |
| `poolstruct_np` | +0.763 [+0.711, +0.811] (159 / 2) | +0.764 [+0.706, +0.817] (157 / 4) | +0.776 [+0.750, +0.802] (611 / 10) | +0.725 [+0.698, +0.752] (648 / 11) |
| `mass_error_ppm` | +0.670 [+0.600, +0.735] (139 / 8) | +0.709 [+0.647, +0.764] (149 / 4) | +0.724 [+0.690, +0.756] (547 / 23) | +0.685 [+0.656, +0.716] (597 / 28) |

S4 recall of the answer at positions 1 / 5 / 25 / 100 / 300: np_class1: 0.825 / 0.971 / 0.988 / 0.988 / 0.994; np_class2: 0.573 / 0.953 / 0.977 / 0.983 / 0.988; gnps_A_class1: 0.826 / 0.936 / 0.965 / 0.979 / 0.982; gnps_A_class2: 0.635 / 0.892 / 0.948 / 0.963 / 0.967

## 4. The loss by what the query looks like

### np

| cell | n | class 1 MRR | class 1: cell minus rest | class 2 MRR | class 2: cell minus rest |
|---|---:|---|---|---|---|
| ion_modes: positive only | 71 | 0.882 [0.824, 0.940] | +0.008 [-0.065, +0.089] | 0.914 [0.859, 0.961] | +0.062 [-0.016, +0.141] |
| ion_modes: negative only (under 15: not interpreted) | 13 | 0.827 [0.673, 0.962] | -0.055 [-0.209, +0.089] | 0.756 [0.603, 0.885] | -0.132 [-0.286, +0.013] |
| ion_modes: both | 87 | 0.881 [0.825, 0.933] | +0.007 [-0.069, +0.089] | 0.867 [0.804, 0.923] | -0.023 [-0.104, +0.056] |
| has_[M+H]+: yes | 142 | 0.888 [0.848, 0.929] | +0.064 [-0.044, +0.184] | 0.893 [0.850, 0.934] | +0.088 [-0.026, +0.215] |
| has_[M+H]+: no | 29 | 0.825 [0.710, 0.922] | -0.064 [-0.183, +0.044] | 0.805 [0.690, 0.914] | -0.088 [-0.215, +0.029] |
| has_adduct: [M+CH2O2-H]- | 28 | 0.875 [0.786, 0.964] | -0.003 [-0.109, +0.096] | 0.804 [0.662, 0.924] | -0.089 [-0.233, +0.036] |
| has_adduct: [M+Cl]- (under 15: not interpreted) | 4 | 0.875 [0.625, 1.000] | -0.003 [-0.253, +0.151] | 0.875 [0.625, 1.000] | -0.003 [-0.257, +0.154] |
| has_adduct: [M+H]+ | 142 | 0.888 [0.848, 0.929] | +0.064 [-0.044, +0.184] | 0.893 [0.850, 0.934] | +0.088 [-0.026, +0.215] |
| has_adduct: [M+K]+ (under 15: not interpreted) | 10 | 0.850 [0.600, 1.000] | -0.029 [-0.266, +0.133] | 0.900 [0.700, 1.000] | +0.023 [-0.194, +0.151] |
| has_adduct: [M+NH4]+ | 25 | 0.867 [0.753, 0.967] | -0.013 [-0.132, +0.097] | 0.821 [0.691, 0.940] | -0.067 [-0.201, +0.059] |
| has_adduct: [M+Na]+ | 39 | 0.870 [0.782, 0.949] | -0.010 [-0.110, +0.080] | 0.893 [0.803, 0.970] | +0.019 [-0.082, +0.111] |
| has_adduct: [M-2H2O+H]+ (under 15: not interpreted) | 3 | 0.667 [0.500, 1.000] | -0.215 [-0.409, +0.100] | 1.000 [1.000, 1.000] | +0.124 [+0.084, +0.163] |
| has_adduct: [M-H2O+H]+ (under 15: not interpreted) | 11 | 0.864 [0.727, 1.000] | -0.015 [-0.163, +0.110] | 0.879 [0.697, 1.000] | +0.001 [-0.178, +0.142] |
| has_adduct: [M-H]- | 81 | 0.863 [0.798, 0.918] | -0.028 [-0.107, +0.047] | 0.853 [0.786, 0.911] | -0.048 [-0.128, +0.030] |
| n_adducts: 1 | 65 | 0.845 [0.771, 0.909] | -0.053 [-0.136, +0.026] | 0.873 [0.810, 0.931] | -0.008 [-0.089, +0.069] |
| n_adducts: 2 | 64 | 0.918 [0.859, 0.966] | +0.064 [-0.013, +0.142] | 0.888 [0.816, 0.949] | +0.017 [-0.070, +0.097] |
| n_adducts: 3+ | 42 | 0.867 [0.778, 0.944] | -0.014 [-0.111, +0.079] | 0.870 [0.775, 0.948] | -0.011 [-0.111, +0.084] |
| n_query_spectra: 1 | 23 | 0.824 [0.692, 0.940] | -0.062 [-0.199, +0.062] | 0.828 [0.715, 0.935] | -0.058 [-0.179, +0.054] |
| n_query_spectra: 2-4 | 76 | 0.861 [0.798, 0.919] | -0.030 [-0.106, +0.051] | 0.857 [0.790, 0.916] | -0.039 [-0.120, +0.041] |
| n_query_spectra: 5+ | 72 | 0.912 [0.854, 0.961] | +0.060 [-0.017, +0.134] | 0.917 [0.858, 0.968] | +0.067 [-0.012, +0.141] |
| mass_bin: <348 | 80 | 0.896 [0.838, 0.944] | +0.035 [-0.045, +0.110] | 0.901 [0.848, 0.949] | +0.043 [-0.037, +0.123] |
| mass_bin: >=348 | 91 | 0.861 [0.801, 0.914] | -0.035 [-0.113, +0.040] | 0.858 [0.794, 0.914] | -0.043 [-0.121, +0.034] |
| refs: 1-5 (under 15: not interpreted) | 3 | 0.750 [0.250, 1.000] | -0.130 [-0.624, +0.147] | 0.667 [0.500, 1.000] | -0.215 [-0.411, +0.095] |
| refs: 6-50 | 35 | 0.890 [0.814, 0.957] | +0.016 [-0.071, +0.099] | 0.847 [0.750, 0.933] | -0.039 [-0.151, +0.062] |
| refs: >50 | 133 | 0.877 [0.831, 0.920] | -0.003 [-0.083, +0.091] | 0.891 [0.848, 0.932] | +0.058 [-0.041, +0.165] |

### Class 1: the model minus the `lib_best_cosine` order, by cell (paired; molecules where the model is better / worse)

| cell | np | gnps_A |
|---|---|---|
| refs: 1-5 | n 3: -0.083 [-0.250, +0.000] (0 / 1) | n 289: +0.030 [+0.002, +0.058] (35 / 18) |
| refs: 6-50 | n 35: -0.038 [-0.105, +0.029] (2 / 6) | n 249: -0.012 [-0.040, +0.014] (15 / 25) |
| refs: >50 | n 133: -0.084 [-0.124, -0.049] (2 / 22) | n 116: -0.084 [-0.148, -0.023] (11 / 31) |
| n_query_spectra: 1 | n 23: -0.118 [-0.217, -0.031] (0 / 6) | n 165: -0.020 [-0.064, +0.023] (19 / 24) |
| n_query_spectra: 2-4 | n 76: -0.090 [-0.141, -0.043] (1 / 16) | n 355: -0.007 [-0.032, +0.018] (31 / 39) |
| n_query_spectra: 5+ | n 72: -0.044 [-0.095, +0.000] (3 / 7) | n 134: +0.012 [-0.029, +0.053] (11 / 11) |
| ion_modes: both | n 87: -0.063 [-0.105, -0.024] (2 / 13) |  |
| ion_modes: negative only | n 13: -0.135 [-0.250, -0.038] (0 / 4) |  |
| ion_modes: positive only | n 71: -0.078 [-0.134, -0.025] (2 / 12) | n 654: -0.006 [-0.026, +0.013] (61 / 74) |
| has_[M+H]+: no | n 29: -0.124 [-0.210, -0.052] (0 / 7) | n 15: +0.164 [-0.068, +0.388] (7 / 2) |
| has_[M+H]+: yes | n 142: -0.065 [-0.101, -0.030] (4 / 22) | n 639: -0.010 [-0.029, +0.010] (54 / 72) |
| mass_bin: <348 | n 80: -0.081 [-0.134, -0.038] (1 / 13) | n 246: -0.043 [-0.081, -0.007] (23 / 41) |
| mass_bin: >=348 | n 91: -0.069 [-0.117, -0.027] (3 / 16) | n 408: +0.016 [-0.007, +0.039] (38 / 33) |

## 5. Conclusion

1. **Class 1 (MRR 0.877, lost 0.123): isomers above an answer whose library evidence is better, 0.08.** All 32
   leaders are same-formula isomers (0.117 at stake); in 24 lists the answer has the higher `lib_best_cosine` (0.082).
   The single column reads 0.952, so 0.075 [0.044, 0.110] is the model's own shortfall; at the board's class-1 share
   (0.19) that is 0.014 if the test's class 1 looks like this slice. The first stage is 0.012.
2. **Class 2 (0.878, lost 0.122): isomers, 0.107**, tier A (0.088). 20 of 30 leaders have no library hit (0.075
   lost); 10 are library-hit isomers (0.035 lost; 0.023 [0.009, 0.039] at stake). The answer has the higher `pop` in
   17 lists (0.059 lost). The first stage is 0.012 (2 answers outside the mass window).
3. **Against gnps:** the same main cause (isomers: 0.091 and 0.131 at stake there), with three differences. np has
   almost no first-stage loss (gnps class 2: 0.033 not in the 300); hiding the references costs np nothing and gnps
   0.041; and library-hit isomers lead a third of np's class-2 losses against a ninth of gnps's. Alone, `pop` and
   `n_taxa` order np better than gnps (0.740 and 0.693 against 0.653 and 0.498 in class 2) and `ranker_z` worse
   (0.542 against 0.624).
4. **Adducts, polarity, spectrum count:** nothing established on np. Largest interpretable differences from the
   rest: no `[M+H]+` (29 molecules) -0.064 [-0.183, +0.044] and -0.088 [-0.215, +0.029]; one spectrum (23) -0.062 and
   -0.058; five or more (72) +0.060 and +0.067; all intervals include 0. The gnps slice shows the spectrum-count
   gradient beyond noise (one spectrum -0.113 [-0.175, -0.054] in class 1). Negative-only molecules are 13: not
   interpreted. The class-1 shortfall against `lib_best_cosine` is negative in every interpretable cell and largest
   with one spectrum (-0.118 [-0.217, -0.031], n 23) and without `[M+H]+` (-0.124 [-0.210, -0.052], n 29).
5. **Evidence that would address each.** Class 1: trees (or a rule) that let a strong library match of a heavily
   referenced molecule decide; training on timsTOF lists is the known lever (gap-transfer read +0.051 [+0.030,
   +0.078] on this slice's class 1, 26 better and 1 worse, most plausibly this item). Class 2: isomer-level spectral
   evidence that does not come from library neighbours (the analogue score and the library columns point at the
   library's isomer), and a documentation prior for the 17 lists where `pop` already prefers the answer.

## Limits: what the tables cannot tell

- Whether the champion, with GLACIER's columns, has the same class-1 shortfall: it can be read on 14 np molecules only.
- Whether the hidden test's class-1 molecules are as heavily referenced as this slice (133 of 171 with more than 50
  reference spectra, 3 with 1 to 5). With 1 to 5 references on gnps the model is above the cosine order
  (+0.030 [+0.002, +0.058], n 289).
- Whether a rule that trusts the best library cosine pays overall. The order by `lib_best_cosine` is a diagnostic,
  not a candidate: it reads 0.279 in class 2, and serving does not know a molecule's class. The tables here do not
  say at which cosine a top library hit stops being the answer on timsTOF.
- How much of the 0.075 the experiment-8 model already recovers: it trained on 609 GLACIER-clean dev molecules, 14 of
  them np.
- One fit, seed 0. Removal stakes are bounds and overlap. `poolstruct_np`'s direction is a choice.

## Recommendation

Follow up; nothing here is a model change to adopt.

1. **One reading, no fit, on these tables:** per list, the top library hit's `lib_best_cosine` (and its margin over
   the second hit) against whether that hit is the answer, class 1 beside class 2, np and gnps by reference count.
   If a cosine or margin separates the two classes on timsTOF, the candidate is a gated leader rule (the recipe's
   variant B is the existing mechanism) or that margin as a column; if not, the class-1 gap is the price of class 2
   and only training on timsTOF lists moves it.
2. **Read gap-transfer's GLACIER-free arm (trained on gnps timsTOF lists) on np class 1 against the
   `lib_best_cosine` order**, by reference count: that tells how much of the 0.075 training on the instrument
   already takes, and so what the experiment-8 model is likely to have taken.
3. Adduct- or polarity-specific work is not supported by this slice.

Reproducing: `npanatomy.py` needs `build/quickscreen/base_ng` with its `tables_all/` and `evaluation_all/`, which the
`quickscreen.py read --keep-ids <all dev ids> --tag all` call writes (deleted after this record, as the brief asks).
