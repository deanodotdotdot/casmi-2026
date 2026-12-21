# Four changes of 17 November 2026 combined into one set of weights

Branch `exp-combined`. Script: [`scripts/combined.py`](scripts/combined.py). Records: [combined_dev.json](combined_dev.json)
(the development reading and the rule, committed before the external check), [combined_guard.json](combined_guard.json),
[combined_external.json](combined_external.json), [combined_check_sets.json](combined_check_sets.json),
[combined_stage_check.json](combined_stage_check.json), [combined_kaggle.json](combined_kaggle.json).

**The result.** The four changes that gained today run together as one candidate set,
**`ranker-mean-of-three-glacier-fragments-substructure-npshare-before`**: the ranker's cosine from three checkpoints,
the class-share natural-product prior before the shortlist, the substructure form of the analogue term and npflag,
with f, l and an refitted around that base. On the development folds the rule written before the external check keeps
all four (objective 0.64 × real view + 0.36 × pseudo-PubChem-only view: +0.0268, against +0.0110 to +0.0246 for each
combination without one change). On CASMI 2022 transfer, read once: the key row (172 annotated answers) **+0.0165
[−0.0093, +0.0406]**, its PubChem-only answers (201) **+0.0577 [+0.0336, +0.0833]**, the stratum (373) +0.0387
[+0.0207, +0.0570], the whole dataset +0.0326 [+0.0186, +0.0486]; CASMI 2017 +0.0048 [−0.0151, +0.0266]. The
gains added on the PubChem-only row (the singles sum to +0.049) but not on the key row (the three named singles sum to
+0.037, with npflag +0.050). The repository's forecast for the public board is 0.413 to 0.418 (0.409 now); the
manager's regression, not the repository's rule, gives about 0.453. The guard (GNPS timsTOF stress) does not warn. The
default set and its output are unchanged. On Kaggle it would take about 2.1 to 2.8 hours (estimated; the default 1.4 hours), and a submission needs sim50.pt and final30.pt shipped beside sim67.pt; the deployment code for that is written and tested locally.

**Round 2** (the section of that name below): the embedding-analogue term joined as a fifth change, and two sibling
sets were built that differ in the NP share only. The rule kept every change in both families. The annotated-side set
`ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding` reads CASMI 2022 transfer's key row **+0.0287
[+0.0066, +0.0518]** and its PubChem-only answers −0.0069 [−0.0275, +0.0129]; the both-sides set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding` reads **+0.0252 [−0.0005, +0.0504]** and
**+0.0566 [+0.0327, +0.0823]**. Paired against each other, they differ by −0.0034 [−0.0200, +0.0131] on the key row and
+0.0635 [+0.0428, +0.0872] on the PubChem-only answers. The embedding term's refitted weight is negative in both
sets: read the warning in round 2 before using it.

**Round 5** (the last section): npobt added to the pair, read once each on the external check, with a caveat on its independence.

**The pair put forward** (the manager's decision of 19:10, the last section of this page): the round-1 set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (submitted to Kaggle tonight) and its sibling
without the NP share, `ranker-mean-of-three-glacier-fragments-substructure-npflag`. They differ in the NP share only
and ship the same files. Read once on CASMI 2022 transfer, the sibling gains +0.0242 [+0.0032, +0.0462] on the key row
and −0.0088 [−0.0299, +0.0120] on the PubChem-only answers; the round-1 set minus the sibling reads −0.0077 [−0.0236,
+0.0079] on the key row and +0.0665 [+0.0437, +0.0920] on the PubChem-only answers.

**Round 3**: the batch-analogue term was merged and read in both families in four forms; the rule kept round 2's
sets, so nothing new was read on the external check. The branch's reading now covers Public natural products. The last
section of this page sets every set side by side and names the pair to put forward.

## What was combined

Four changes gained on their own today, each on a branch from the same main commit (`f0cdf2de`), each with its own page:

| change | branch, commit | set of weights | what it does |
|---|---|---|---|
| ensemble | `exp-ranker-ensemble`, `741aa7af` | `ranker-mean-of-three-glacier-fragments-analogues` | the ranker's cosine is the mean of three checkpoints (sim67, sim50, final30), b 30.3994 ([ranker_ensemble.md](ranker_ensemble.md)) |
| npshare | `exp-structure-prior`, `788c746d` | `ranker-glacier-fragments-analogues-npshare-before` | each class's share of the prior divided among its candidates in proportion to exp(w × NP-likeness), w 0.5654 (annotated) and 2.47 (PubChem-only), before the shortlist ([structure_prior.md](structure_prior.md)) |
| substructure | `exp-analogue-variants`, `c3733f61` | `ranker-glacier-fragments-analogues-substructure` | the analogue term credits a candidate that contains one of the 5 best relatives (or is contained in it), and averages the 3 best relatives ([analogue_variants.md](analogue_variants.md)) |
| npflag | `exp-annotated-subclass`, `13a5f4fb` | `ranker-glacier-fragments-analogues-npflag` | inside the annotated class, a candidate in COCONUT or the taxonomy sources gets 30 times the share of one without, after the shortlist ([annotated_subclass.md](annotated_subclass.md)); added at the manager's request before any reading |

**The merge.** `exp-structure-prior` merged by fast-forward. The other three conflicted only where each branch added
its own line to the same list: the table of sets in `pipeline/isomer_rank/README.md` (every row kept);
`combiner.needs` (the ensemble's check of each named checkpoint and the NP prior's RDKit check, both kept);
`kaggle_upload.LETTERS` (merged without conflict); and two tests of `pipeline/tests/test_isomer_rank.py` that list the
shipped sets (each list now holds every new set; the annotated-subclass branch had rewritten the shipped-set test from
the structure-prior branch's, so the merged test checks all four NP sets and the substructure set). `stage.py`,
`scorers.py` and the rest of `combiner.py` merged without conflict.

**Checks of the merge.** Each merged set run through this branch's stage gives exactly its own branch's output on TIMS
Bench plant standards (library off, the same inputs: the 1,700 ranked rows in the same order, every score equal), and
the default set gives main's ([combined_check_sets.json](combined_check_sets.json)). The tests of the changed files
pass; `test_a_simulation_made_by_the_stage_is_the_store_s` fails with its whole module, as on main, and passes alone.

## The set: what is held and what is refitted

`ranker-mean-of-three-glacier-fragments-substructure-npshare-before`, written by `combined.py write-set` from the
development record (no number typed):

| weights | value | from |
|---|---|---|
| a, λ, the adduct weights, the pooling | 2.0887, 0.0143 | the `ranker` set, as every set |
| b, the three checkpoints | 30.3994; sim67, sim50, final30 | `ranker-mean-of-three` (fitted relative to sim67's) |
| c and GLACIER's setting; the fragment and analogue constants; the equal centring; the shortlist of 100 | 17.767 | the default set's, as in all four sets |
| np_annotated, np_pubchem_only, before the shortlist | 0.5654, 2.47, yes | `ranker-glacier-fragments-analogues-npshare-before` |
| analogue_form | substructure 5, the mean of the 3 best | `ranker-glacier-fragments-analogues-substructure` |
| npflag, after the shortlist | log 30 = 3.4012 | `ranker-glacier-fragments-analogues-npflag` |
| **f, l, an** | **2.6899, −0.1623, 1.8607** | **refitted** around the combined base |

f, l and an are refitted because the repository fits them around their base (`fit.py --fit fragments
--glacier-runs`): the comparison sets are the shortlisted candidates of the answer's formula and class, the offset the
prior + formula + spectral + GLACIER's term, the molecules those of folds 0 to 4 of the three natural-product
development datasets that neither the ranker nor GLACIER saw (168 sets here), L-BFGS-B with L2 1e-4
(`analogue_variants_read.fit`). The same fit on the default base gives the shipped f, l and an exactly (3.0212,
−0.1639, 2.2037 on 166 sets). Across the held-out folds the combined set's f runs from 1.90 to 3.56, l from −0.45 to
+0.17 and an from 1.37 to 2.43. b, c and the NP weights are held: b and the NP weights were chosen by their own
experiments, and the joint fit of every weight (branch `exp-joint-fit`) found nothing beyond noise on top of the NP
prior.

## The development reading

**How.** Every combination of the four changes (16 cells), each with f, l and an refitted as above and cross-fitted
by fold (each fold read with the weights fitted on the other four), and each change's own set as shipped. The
ranking stage itself was run, library off, on the reading's inputs, for each of the four shortlist bases (sim67 or
the mean of three; the NP share before the shortlist or not), keeping every shortlisted row's raw scorer values
(`combined.py capture`); its new shortlist entrants were simulated by GLACIER (into this checkout's cache; the other
experiments' caches were read). The analogue term's two forms were computed from each molecule's analogue lists (the
analogue experiment's capture: they do not depend on the shortlist) and centred on each base's shortlist. npflag acts
after the shortlist is drawn: it changes the final prior (its division runs over every annotated candidate of the
molecule), not the shortlist. Molecules: folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and Public natural
products' molecules the ranker never saw (844): 1,029. Board-like: twins hidden, formula-only's library hits first,
MRR@25, an unreachable answer 0; 95 % bootstrap intervals over molecules.

**The pseudo-PubChem-only view** (the structure-prior experiment's): every development answer re-classed PubChem-only
(no source flag, no literature), the shortlist drawn again from every candidate's values; a candidate that enters
that shortlist and was not in the base's real shortlist has no GLACIER, fragment or analogue term (it was not
simulated), and the centring is not recomputed. Pooled over the same 1,029 molecules (one Public natural products
molecule has no candidate and reads 0 in both views).

**Checks.** The harness's analogue term equals the stage's to 6e-8 on every base and dataset; the full table of every
candidate reproduces each configuration's real-view place on every molecule; and the combined set through the stage
end to end (pipeline_readings.py's treatment run) places every molecule of Enveda natural products and TIMS Bench plant
standards as the harness does, under both library conditions ([combined_stage_check.json](combined_stage_check.json)).

The default set's own levels on these molecules (MRR@25): real view board-like 0.6941, no reference
0.5355, pseudo view 0.5401. Each row below is the change against the default
set, paired by molecule. "As shipped": the change's own set, its own f, l and an. "Refit": f, l and an fitted around that
row's base and cross-fitted by fold ("none, refit" is the default set with its f, l and an cross-fitted: the control of
the refit itself). The objective is 0.64 × the real view's board-like change + 0.36 × the pseudo view's. The
development reading ran three times: a test on two datasets, a first full run whose pseudo view read NaN for the one
molecule without candidates (now 0), and the run recorded; nothing else changed between them.

| configuration | f, l, an (every fold) | real view, board-like (pooled) | real view, no reference (pooled) | pseudo view, board-like (pooled) | objective |
|---|---|---|---|---|---:|
| default | 3.02, -0.16, 2.20 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 |
| ensemble alone, as shipped | 3.02, -0.16, 2.20 | +0.0057 [-0.0004, +0.0122] | +0.0138 [+0.0051, +0.0230] | +0.0043 [+0.0001, +0.0084] | +0.0052 |
| npshare alone, as shipped | 3.02, -0.16, 2.20 | -0.0027 [-0.0085, +0.0030] | -0.0048 [-0.0111, +0.0020] | +0.0482 [+0.0386, +0.0582] | +0.0156 |
| substructure alone, as shipped | 2.98, -0.14, 2.97 | +0.0074 [+0.0039, +0.0113] | +0.0126 [+0.0073, +0.0183] | +0.0055 [+0.0026, +0.0086] | +0.0067 |
| npflag alone, as shipped | 3.02, -0.16, 2.20 | +0.0075 [+0.0043, +0.0114] | +0.0138 [+0.0093, +0.0186] | +0.0018 [+0.0001, +0.0038] | +0.0054 |
| none, refit | 3.02, -0.16, 2.20 | +0.0007 [-0.0014, +0.0029] | +0.0004 [-0.0021, +0.0029] | +0.0001 [-0.0006, +0.0008] | +0.0005 |
| ensemble, refit | 2.07, -0.33, 1.67 | +0.0022 [-0.0041, +0.0081] | +0.0074 [-0.0014, +0.0162] | +0.0013 [-0.0034, +0.0057] | +0.0019 |
| npshare, refit | 2.95, 0.00, 2.20 | -0.0036 [-0.0093, +0.0020] | -0.0072 [-0.0138, -0.0005] | +0.0480 [+0.0388, +0.0580] | +0.0150 |
| substructure, refit | 2.98, -0.14, 2.97 | +0.0084 [+0.0043, +0.0131] | +0.0129 [+0.0070, +0.0189] | +0.0063 [+0.0030, +0.0099] | +0.0076 |
| npflag, refit | 3.02, -0.12, 1.97 | +0.0053 [+0.0020, +0.0092] | +0.0107 [+0.0061, +0.0157] | -0.0001 [-0.0026, +0.0025] | +0.0034 |
| ensemble+npshare, refit | 2.73, -0.28, 1.51 | +0.0004 [-0.0072, +0.0079] | +0.0013 [-0.0085, +0.0116] | +0.0515 [+0.0420, +0.0623] | +0.0188 |
| ensemble+substructure, refit | 2.04, -0.25, 2.20 | +0.0078 [+0.0013, +0.0144] | +0.0156 [+0.0062, +0.0248] | +0.0049 [-0.0002, +0.0097] | +0.0068 |
| ensemble+npflag, refit | 2.15, -0.31, 1.42 | +0.0108 [+0.0037, +0.0179] | +0.0197 [+0.0107, +0.0295] | +0.0001 [-0.0046, +0.0047] | +0.0069 |
| npshare+substructure, refit | 2.90, 0.08, 2.88 | +0.0047 [-0.0018, +0.0111] | +0.0059 [-0.0023, +0.0136] | +0.0564 [+0.0459, +0.0668] | +0.0233 |
| npshare+npflag, refit | 2.97, 0.03, 2.02 | +0.0016 [-0.0049, +0.0081] | +0.0034 [-0.0050, +0.0115] | +0.0466 [+0.0375, +0.0561] | +0.0178 |
| substructure+npflag, refit | 2.96, -0.08, 2.73 | +0.0139 [+0.0089, +0.0195] | +0.0232 [+0.0168, +0.0307] | +0.0045 [+0.0009, +0.0084] | +0.0105 |
| ensemble+npshare+substructure, refit | 2.72, -0.21, 2.05 | +0.0053 [-0.0024, +0.0132] | +0.0102 [-0.0004, +0.0213] | +0.0573 [+0.0469, +0.0686] | +0.0240 |
| ensemble+npshare+npflag, refit | 2.72, -0.24, 1.33 | +0.0067 [-0.0011, +0.0146] | +0.0120 [+0.0019, +0.0231] | +0.0503 [+0.0410, +0.0605] | +0.0224 |
| ensemble+substructure+npflag, refit | 2.11, -0.23, 1.94 | +0.0151 [+0.0080, +0.0226] | +0.0273 [+0.0174, +0.0372] | +0.0037 [-0.0015, +0.0088] | +0.0110 |
| npshare+substructure+npflag, refit | 2.90, 0.12, 2.70 | +0.0074 [+0.0004, +0.0142] | +0.0142 [+0.0052, +0.0228] | +0.0551 [+0.0452, +0.0654] | +0.0246 |
| ensemble+npshare+substructure+npflag, refit | 2.69, -0.16, 1.86 | +0.0102 [+0.0020, +0.0183] | +0.0184 [+0.0080, +0.0293] | +0.0564 [+0.0464, +0.0671] | +0.0268 |

By dataset (board-like unless named):

| configuration | Enveda, board-like | TIMS Bench, board-like | Public NP never seen, board-like | Enveda, no reference | Enveda, pseudo | TIMS Bench, pseudo | Public NP never seen, pseudo |
|---|---|---|---|---|---|---|---|
| default | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| ensemble alone, as shipped | +0.0049 [-0.0081, +0.0208] | +0.0196 [-0.0294, +0.0882] | +0.0056 [-0.0018, +0.0127] | +0.0053 [-0.0134, +0.0251] | +0.0161 [+0.0045, +0.0305] | -0.0033 [-0.0161, +0.0059] | +0.0021 [-0.0025, +0.0065] |
| npshare alone, as shipped | -0.0030 [-0.0127, +0.0067] | +0.0000 [+0.0000, +0.0000] | -0.0027 [-0.0094, +0.0043] | -0.0120 [-0.0258, +0.0002] | +0.0369 [+0.0165, +0.0607] | +0.0363 [-0.0613, +0.1246] | +0.0507 [+0.0400, +0.0614] |
| substructure alone, as shipped | +0.0088 [+0.0006, +0.0200] | +0.0000 [+0.0000, +0.0000] | +0.0072 [+0.0032, +0.0118] | +0.0144 [+0.0004, +0.0316] | +0.0074 [+0.0017, +0.0151] | +0.0055 [+0.0000, +0.0145] | +0.0051 [+0.0018, +0.0087] |
| npflag alone, as shipped | +0.0043 [+0.0001, +0.0119] | +0.0294 [+0.0000, +0.0882] | +0.0077 [+0.0040, +0.0122] | +0.0064 [+0.0011, +0.0141] | +0.0032 [+0.0006, +0.0067] | +0.0003 [+0.0000, +0.0008] | +0.0015 [-0.0005, +0.0040] |
| none, refit | +0.0027 [-0.0012, +0.0097] | +0.0000 [+0.0000, +0.0000] | +0.0003 [-0.0019, +0.0026] | +0.0034 [-0.0007, +0.0105] | +0.0006 [+0.0000, +0.0015] | -0.0011 [-0.0042, +0.0008] | -0.0000 [-0.0008, +0.0008] |
| ensemble, refit | +0.0040 [-0.0076, +0.0166] | +0.0196 [-0.0294, +0.0882] | +0.0015 [-0.0059, +0.0086] | -0.0006 [-0.0195, +0.0183] | +0.0174 [+0.0058, +0.0318] | -0.0343 [-0.0970, +0.0025] | -0.0011 [-0.0060, +0.0034] |
| npshare, refit | +0.0013 [-0.0094, +0.0127] | +0.0000 [+0.0000, +0.0000] | -0.0047 [-0.0111, +0.0019] | -0.0119 [-0.0294, +0.0036] | +0.0341 [+0.0160, +0.0554] | +0.0255 [-0.0663, +0.1079] | +0.0513 [+0.0408, +0.0619] |
| substructure, refit | +0.0113 [+0.0014, +0.0238] | +0.0000 [+0.0000, +0.0000] | +0.0080 [+0.0034, +0.0136] | +0.0173 [+0.0019, +0.0351] | +0.0062 [+0.0008, +0.0136] | +0.0045 [+0.0000, +0.0134] | +0.0063 [+0.0025, +0.0106] |
| npflag, refit | +0.0031 [-0.0016, +0.0109] | +0.0294 [+0.0000, +0.0882] | +0.0053 [+0.0016, +0.0096] | +0.0042 [-0.0017, +0.0126] | +0.0023 [-0.0012, +0.0062] | -0.0022 [-0.0074, +0.0008] | -0.0005 [-0.0034, +0.0027] |
| ensemble+npshare, refit | +0.0084 [-0.0049, +0.0253] | +0.0196 [-0.0294, +0.0882] | -0.0015 [-0.0105, +0.0073] | -0.0024 [-0.0239, +0.0200] | +0.0417 [+0.0240, +0.0631] | +0.0250 [-0.0946, +0.1206] | +0.0539 [+0.0431, +0.0649] |
| ensemble+substructure, refit | +0.0133 [+0.0020, +0.0280] | +0.0490 [-0.0196, +0.1373] | +0.0059 [-0.0016, +0.0137] | +0.0132 [-0.0045, +0.0326] | +0.0191 [+0.0065, +0.0343] | -0.0274 [-0.0931, +0.0128] | +0.0027 [-0.0027, +0.0078] |
| ensemble+npflag, refit | +0.0142 [-0.0014, +0.0340] | +0.0490 [-0.0196, +0.1373] | +0.0093 [+0.0011, +0.0172] | +0.0167 [-0.0037, +0.0398] | +0.0125 [+0.0019, +0.0260] | -0.0352 [-0.0990, +0.0030] | -0.0016 [-0.0070, +0.0033] |
| npshare+substructure, refit | +0.0056 [-0.0075, +0.0198] | +0.0294 [+0.0000, +0.0882] | +0.0040 [-0.0028, +0.0118] | +0.0056 [-0.0135, +0.0264] | +0.0477 [+0.0254, +0.0753] | +0.0868 [-0.0466, +0.2176] | +0.0575 [+0.0463, +0.0691] |
| npshare+npflag, refit | +0.0012 [-0.0098, +0.0126] | +0.0294 [+0.0000, +0.0882] | +0.0012 [-0.0059, +0.0089] | -0.0070 [-0.0224, +0.0090] | +0.0367 [+0.0185, +0.0585] | +0.0206 [-0.0735, +0.1025] | +0.0491 [+0.0388, +0.0595] |
| substructure+npflag, refit | +0.0144 [+0.0028, +0.0301] | +0.0294 [+0.0000, +0.0882] | +0.0135 [+0.0080, +0.0198] | +0.0256 [+0.0104, +0.0454] | +0.0097 [+0.0033, +0.0179] | -0.0249 [-0.0882, +0.0134] | +0.0041 [-0.0002, +0.0086] |
| ensemble+npshare+substructure, refit | +0.0101 [-0.0066, +0.0296] | +0.0490 [-0.0196, +0.1373] | +0.0034 [-0.0059, +0.0133] | +0.0091 [-0.0144, +0.0344] | +0.0523 [+0.0302, +0.0766] | +0.0250 [-0.0946, +0.1206] | +0.0589 [+0.0472, +0.0709] |
| ensemble+npshare+npflag, refit | +0.0122 [-0.0018, +0.0303] | +0.0490 [-0.0196, +0.1373] | +0.0048 [-0.0046, +0.0142] | +0.0080 [-0.0130, +0.0308] | +0.0420 [+0.0244, +0.0633] | +0.0230 [-0.0980, +0.1186] | +0.0525 [+0.0420, +0.0632] |
| ensemble+substructure+npflag, refit | +0.0163 [+0.0041, +0.0326] | +0.0490 [-0.0196, +0.1373] | +0.0142 [+0.0057, +0.0230] | +0.0219 [+0.0047, +0.0415] | +0.0184 [+0.0056, +0.0335] | -0.0288 [-0.0949, +0.0125] | +0.0015 [-0.0041, +0.0070] |
| npshare+substructure+npflag, refit | +0.0083 [-0.0070, +0.0251] | +0.0294 [+0.0000, +0.0882] | +0.0068 [-0.0006, +0.0154] | +0.0105 [-0.0081, +0.0319] | +0.0482 [+0.0271, +0.0733] | +0.0691 [-0.0510, +0.1961] | +0.0562 [+0.0451, +0.0675] |
| ensemble+npshare+substructure+npflag, refit | +0.0091 [-0.0071, +0.0283] | +0.0490 [-0.0196, +0.1373] | +0.0096 [+0.0000, +0.0193] | +0.0114 [-0.0095, +0.0345] | +0.0513 [+0.0310, +0.0748] | +0.0279 [-0.0907, +0.1226] | +0.0579 [+0.0467, +0.0700] |


## The rule, written before the external check, and its application

The rule (`combined.py`, RULE; committed with the development record before any external reading): Written before any external reading of the combination (17 November 2026, 15:45; the fourth change, npflag, added at the manager's request at 15:50, before any reading). The combination is every change together, f, l and an refitted around its base and cross-fitted by fold. For each change, the combination without it (the other changes, f, l and an refitted the same way) is read on the same development molecules. The objective is 0.64 x the real view's board-like MRR@25 change + 0.36 x the pseudo-PubChem-only view's, pooled over the development molecules (Enveda natural products, TIMS Bench plant standards, Public natural products never seen; folds 0 to 4), each against the default set. A change is dropped when the combination without it reads a higher objective than the combination with it by more than 0.0005; when more than one would be, the one whose removal raises the objective most is dropped and the rule is applied again to what remains.

Applied once: every change together reads +0.0268; without the ensemble +0.0246, without npflag
+0.0240, without the substructure form +0.0224, without the NP share
+0.0110. No combination without one change reads higher, so **all four are kept** (the manager's fourth
change, npflag, included by the same rule).

**Do the gains add?** On the development folds, mostly. The four sets as shipped sum to +0.0179 on the real view
(board-like), +0.0598 on the pseudo view and +0.0330 on the objective; the combination reads
+0.0102, +0.0564 and +0.0268. The pseudo view adds almost fully
(94%); the real view does not (57%): the NP share costs the real view more inside the combination
(the combination without it reads +0.0151 on the real view, -0.0049 with it) than alone
(-0.0027). The three changes the manager named (without npflag) sum to +0.0104 (real) and +0.0580
(pseudo); together, refitted, they read +0.0053 and +0.0573.

The ensemble's own gain is smaller here than on its page once f, l and an are refitted around it (refit +0.0022 against
as shipped +0.0057): its gain on the development folds sits partly in the held f, l and an. Within the
combination it still adds (the objective without it is +0.0246 against +0.0268), and so does each other change.
The intervals of these differences overlap: the rule's choice among them is a choice among readings within each other's noise, as the rule allows.

## The guard (read before the external check, never fitted on)

GNPS timsTOF stress, the never-seen molecules of folds 0 to 4: the ensemble experiment's sample of 150 PubChem-only and 150 annotated answers (seed 0; 297 molecules have candidates), the set run through the stage end to end (`combined.py capture gnps_timstof_stress --base final`), against the default set's reading.

| answers | condition | n | default | the set | difference | up / down |
|---|---|---:|---:|---:|---|---|
| pubchem only | board-like | 150 | 0.8205 | 0.8163 | -0.0042 [-0.0323, +0.0209] | 11 / 9 |
| annotated | board-like | 147 | 0.5837 | 0.6068 | +0.0232 [+0.0040, +0.0450] | 23 / 8 |
| pubchem only | no reference | 150 | 0.6889 | 0.6838 | -0.0051 [-0.0416, +0.0321] | 15 / 22 |
| annotated | no reference | 147 | 0.5346 | 0.5687 | +0.0341 [+0.0104, +0.0600] | 30 / 10 |

No warning: the PubChem-only answers (mostly synthetic products here) move by less than their noise, and the annotated answers gain. The NP share was built to lift natural-product-like PubChem-only candidates; on these synthetic answers it does not hurt.


## The external check (read once, with the set the rule chose)

The set run through the ranking stage end to end by `pipeline_readings.py --treatment-set` (library off, the reading's inputs, the three checkpoints' cosine caches, GLACIER simulating the 1,015 structures of CASMI 2022 transfer that no store held), assembled board-like as the reading assembles every set (formula-only's library hits with the twins hidden first, MRR@25, an unreachable answer 0), paired by molecule against the default set in the same tree (whose places equal the pubchem-only-share reading's on every molecule of both datasets). Read once, after the rule's choice and the guard were committed.

| dataset | row | n | default | the set | difference [95 %] | up / down | hit@25 |
|---|---|---:|---:|---:|---|---|---|
| CASMI 2022 transfer | key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3949 | +0.0165 [-0.0093, +0.0406] | 43 / 41 | 0.802 → 0.808 |
| CASMI 2022 transfer | PubChem-only answers of the same stratum | 201 | 0.2671 | 0.3248 | +0.0577 [+0.0336, +0.0833] | 69 / 13 | 0.577 → 0.657 |
| CASMI 2022 transfer | the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3571 | +0.0387 [+0.0207, +0.0570] | 112 / 54 | 0.681 → 0.727 |
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4458 | +0.0326 [+0.0186, +0.0486] | 116 / 56 | 0.720 → 0.759 |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7130 | +0.0048 [-0.0151, +0.0266] | 16 / 17 | 0.933 → 0.939 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.3993 | 0.4589 | +0.0596 [-0.0005, +0.1389] | 7 / 3 | 0.900 → 0.900 |
| CASMI 2017 | the same, annotated answer | 16 | 0.3985 | 0.4200 | +0.0215 [-0.0155, +0.0621] | 4 / 3 | 0.875 → 0.875 |
| CASMI 2017 | the same, PubChem-only answer | 4 | 0.4028 | 0.6146 | +0.2118 [+0.0069, +0.5035] | 3 / 0 | 1.000 → 1.000 |

**The forecast.** By the repository's rule (the board has moved by 0.26 to 0.57 of the key row's gain): +0.004 to +0.009, a board of **0.413 to 0.418** against 0.409, under the board's noise of 0.03. **The manager's regression, not the repository's rule** (0.44 × the key row's change + 0.63 × the PubChem-only row's, fitted over the ten pipelines the board scored, error about 0.02): +0.0436, a board of about **0.453**. The two disagree because no submission has yet measured the board's response to PubChem-only answers; the rule rests on moves of annotated answers.

**Did the gains add?** On the PubChem-only row, yes: +0.0577 against the singles' sum of +0.049 (the NP share +0.057, the ensemble −0.004, the substructure form −0.004; npflag −0.004 more: +0.045 with it). On the key row, no: +0.0165 against +0.037 for the three named changes' singles (the ensemble +0.026, the substructure form +0.011, the NP share +0.000) and +0.050 with npflag's +0.013. The NP share moved 18 key-row answers up and 35 down on its own; inside the combination the key row moves 43 up and 41 down. The likeliest reading is that the share's losses on annotated answers cancel much of what the ensemble, the substructure form and npflag gain there; the combination without the share was not read on the external check (one reading only), but the development folds point the same way (the real view adds 57 % of the singles' sum, and the share costs the real view −0.0049 inside the combination against −0.0027 alone). CASMI 2017 moves by less than its noise.


## The Kaggle path (locally; nothing uploaded, nothing submitted)

**The dry run.** `pipeline/submission.py --spectra data/competition/test.parquet --out build/submission_combined
--weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before --ranker build/kaggle/ranker --processes 4`
ran end to end on the public test file in **2,304 s** on this box (4 processes, the box under a load of about 30 on 32
cores). `build/kaggle/ranker` was the ranker dataset as `kaggle_upload.py prepare --weights <the set>` assembles it,
so the stage read the three checkpoints from that directory, as the notebook will. `submission.csv` passes the
submission's own check with every guess parsed in RDKit (400 molecules, none with the fallback guess); its first guess
differs from the default's local dry run for 8 molecules ([combined_kaggle.json](combined_kaggle.json)).

| step (this box, 4 processes) | seconds |
|---|---:|
| spectra, formula, formula scoring, isomer stage | 3.5 |
| the ranker's cosine, three checkpoints (3,694,256 candidates fingerprinted once) | 1,664.7 |
| NP-likeness of every candidate (the class-share form) | 132.1 |
| GLACIER: 39,213 shortlisted structures, 26,184 from the stores, 13,029 simulated (29.6 a second) | 456.4 |
| fragments and analogues | 41.0 |
| the rest of the ranking stage (reading, the score, the library, the order) | 4.0 |
| start-up and submission.csv | 1.9 |
| **total** | **2,304** |

**On Kaggle (estimated, not measured).** The default ran 5,129 s there (GLACIER 3,398 s, the ranker's cosine about
1,380 s, the rest about 350 s). The combined set adds the two checkpoints' cosines (+2,000 s by the ensemble
experiment's CPU scaling; +4,320 s if today's ratio of three checkpoints to one, 1,665 s against 403 s on this box,
carries over, inflated by the load), NP-likeness of every candidate (about 450 s: 132 s × 1,380/403), GLACIER on
3.5 % more structures (Kaggle simulates every shortlisted structure: about +120 s) and the substructure form (about
+7 s). Total about **7,700 to 10,000 s (2.1 to 2.8 hours)**, against the competition's limit of 9 hours: about 2,600 to
4,900 s more than the default for the hidden test's 400 molecules.

**What a submission needs that is not shipped today.**
- `sim50.pt` and `final30.pt` (424.5 MB each) and their install records, in the ranker dataset beside `sim67.pt`:
  `kaggle_upload.py ranker --variant <name> --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before`
  (the `--weights` option is new: without it the dataset holds one checkpoint, as before).
- The code dataset of this branch (`kaggle_upload.py code --variant <name>`: the set file, `structure_prior.py`,
  `annotation_kind.py`, the analogue form, `scorers.checkpoint_mean`); then `kaggle_upload.py notebook --variant <name>
  --weights <the set>`.
- Nothing else: the NP model is inside RDKit's wheel, which the ranker dataset ships; `structures.parquet` holds the
  SMILES the substructure relation reads; the flags of npflag are the index's columns; GLACIER's checkpoint is shipped.

**What changed in `pipeline/deploy/` (and the stage) for it, tested without uploading.** `notebook.inputs` names every
checkpoint of a set of several (`checkpoints`), and `main` copies them into one directory under /tmp and passes it as
the stage's `ranker`; `scorers.checkpoint_folder` makes a set of several checkpoints read them from a directory given
as `ranker` (else `build/isomer_rank/ranker/`), and `combiner.needs` names the missing ones there;
`kaggle_upload.ranker_dir(weights)` ships the further checkpoints a set names (`further_checkpoints`), checked against
their install records' SHA-256; `ranker` and `prepare` take `--weights`. The default set's path is unchanged (its
notebook inputs, its ranker dataset and its stage arguments). Tests: `pipeline/tests/test_combined_set.py`; the local
`prepare` and the dry run above.

## The branch's reading

The change moves the pipeline's output only for the new set, which is not the default, so the branch's reading
([readings/exp-combined/](../evaluation/readings/exp-combined/pipeline_readings.md)) holds the default pipeline's
standard readings and the new set as a treatment beside them. The smallest honest way, done here:

- `combined.py reading-tree` seeds the branch's tree with the standard runs of the pubchem-only-share reading (copies,
  no links): this branch leaves the default set's output unchanged (checked above against main's code), and
  `pipeline_readings.py` checks each run's record against what it would run, so it reads them as this run's.
- `pipeline_readings.py --treatment-set NAME` (new, beside `--q` and `--annotated-first`) runs the named set as the
  reading `<name>__set`, library off, assembled under the library conditions as every set is, with its own cosine
  caches (`--treatment-cosines`, one root per checkpoint). `pipeline_summary.py` now writes a section on treatments
  (each against the default, paired by molecule, and CASMI 2022 transfer's strata) and keeps their places in
  `per_molecule.csv`.
- **Run on four datasets: Enveda natural products, TIMS Bench plant standards, CASMI 2022 transfer and CASMI 2017.
  Not run on Public natural products and GNPS timsTOF stress**: the caches of sim50 and final30 cover only the
  never-seen subsets the experiments read (844 and 300 molecules); computing the two checkpoints' cosines, NP-likeness
  and GLACIER's new entrants for the whole of Public natural products (about 15 million candidate rows) would take
  about an hour and a quarter of 8 processes (estimated), GNPS timsTOF stress far more. Their standard readings are the
  pubchem-only-share reading's, copied (its own treatments left out). Only the three-spectrum view was read.

On the four datasets the reading gives the same rows as the harness and the external check above (CASMI 2022
transfer's key row 0.3784 → 0.3949, its PubChem-only answers 0.2671 → 0.3248; Enveda natural products board-like
+0.0149 over all 171 molecules).

# Round 2 (17:10 to 19:00): the embedding term, and the sibling set without the NP share

The recorded set gained on CASMI 2022 transfer's PubChem-only answers and on the whole dataset, but its key-row gains did not add. The manager asked for two candidates that differ in one thing, the NP share, so that their difference on the board would measure how the board responds to natural-product PubChem-only answers: the **annotated-side** set (no NP share; the repository's forecast rule reads its key row) and the **both-sides** set (the recorded one, with any change the rule adds). A fifth change joined both families: the embedding-analogue term of branch `exp-embedding-analogues` (`fb438096`, [embedding_analogues.md](embedding_analogues.md)): analogues among the 20 library molecules nearest the query in the ranker's spectrum embedding, weight e beside the existing analogue term. The recorded set and its reading above are kept as they are.

**The merge** (`e97155d8`) conflicted where both sides extend the same lists: the scorers, weights, centred scorers and the weight letters held by a set in `combiner.py` (`emb`/`e` and the NP scorers both kept); `combiner.needs` (both checks kept); the stage's record (both entries); `scorers.py` (both helpers); `kaggle_upload.LETTERS`; the README rows and the tests' lists of sets. One real seam: the embedding term reads the query spectra's embeddings that the ranker's cosine computed, and its embeddings file was made with sim67's tower; a set of three checkpoints now hands it sim67's query embeddings (`scorers.query_sha256`; `contrastive.cosines_of_several` returns each checkpoint's query vectors). Checks on TIMS Bench plant standards, library off, the same inputs: the embedding set gives its own branch's output exactly, the default gives main's, and the recorded set gives its reading's output exactly after the merge ([combined_check_sets.json](combined_check_sets.json)).

## Round 2's development reading

Every base was captured through the stage again with the embedding term computed (its raw values; the same shortlists), and the both-sides base also at w_pubchem_only 1.0 and 1.5 (new shortlists, GLACIER simulating their new entrants). Every combination of the five changes (32 cells) was read as in round 1, with f, l, an and e refitted around each base and cross-fitted by fold. The full table reproduces each configuration's real-view place on every molecule. The rule (RULE2, committed before the reading): round 1's rule, applied from every change of a family together; the annotated-side family on the real view's board-like change alone, the both-sides family on 0.64 × real + 0.36 × pseudo.

| configuration | f, l, an, e (every fold) | real view, board-like | real view, no reference | pseudo view, board-like | 0.64 real + 0.36 pseudo |
|---|---|---|---|---|---:|
| default | 3.02, -0.16, 2.20 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 |
| embedding alone, as shipped | 3.02, -0.16, 2.20, 0.76 | +0.0002 [-0.0018, +0.0025] | +0.0025 [-0.0004, +0.0059] | +0.0014 [+0.0003, +0.0027] | +0.0006 |
| recorded both-sides set (4 changes), as written | 2.69, -0.16, 1.86 | +0.0121 [+0.0040, +0.0203] | +0.0202 [+0.0094, +0.0314] | +0.0558 [+0.0461, +0.0665] | +0.0278 |
| ensemble+substructure+npflag, refit | 2.11, -0.23, 1.94 | +0.0151 [+0.0080, +0.0226] | +0.0273 [+0.0174, +0.0372] | +0.0037 [-0.0015, +0.0088] | +0.0110 |
| ensemble+substructure+embedding, refit | 2.11, -0.08, 3.07, -2.17 | +0.0108 [+0.0034, +0.0182] | +0.0186 [+0.0083, +0.0284] | +0.0066 [+0.0014, +0.0116] | +0.0093 |
| ensemble+npflag+embedding, refit | 2.28, -0.22, 1.83, -1.58 | +0.0114 [+0.0038, +0.0190] | +0.0170 [+0.0074, +0.0273] | -0.0015 [-0.0063, +0.0031] | +0.0068 |
| substructure+npflag+embedding, refit | 2.94, -0.00, 3.30, -1.31 | +0.0155 [+0.0101, +0.0219] | +0.0236 [+0.0165, +0.0315] | +0.0047 [+0.0008, +0.0086] | +0.0116 |
| ensemble+npshare+substructure+npflag, refit | 2.69, -0.16, 1.86 | +0.0102 [+0.0020, +0.0183] | +0.0184 [+0.0080, +0.0293] | +0.0564 [+0.0464, +0.0671] | +0.0268 |
| ensemble+npshare+substructure+embedding, refit | 2.57, -0.03, 2.92, -2.12 | +0.0069 [-0.0011, +0.0151] | +0.0100 [-0.0013, +0.0210] | +0.0605 [+0.0500, +0.0718] | +0.0262 |
| ensemble+npshare+npflag+embedding, refit | 2.69, -0.15, 1.72, -1.44 | +0.0071 [-0.0012, +0.0153] | +0.0103 [-0.0001, +0.0211] | +0.0478 [+0.0389, +0.0575] | +0.0217 |
| ensemble+substructure+npflag+embedding, refit | 2.24, -0.07, 2.77, -2.10 | +0.0186 [+0.0108, +0.0269] | +0.0275 [+0.0174, +0.0380] | +0.0056 [+0.0001, +0.0112] | +0.0139 |
| npshare+substructure+npflag+embedding, refit | 2.93, 0.19, 3.13, -0.96 | +0.0093 [+0.0024, +0.0164] | +0.0144 [+0.0053, +0.0236] | +0.0568 [+0.0465, +0.0669] | +0.0264 |
| ensemble+npshare+substructure+npflag+embedding, refit | 2.64, -0.00, 2.67, -1.93 | +0.0130 [+0.0051, +0.0213] | +0.0191 [+0.0080, +0.0306] | +0.0574 [+0.0475, +0.0682] | +0.0290 |
| ensemble+npshare+substructure+npflag at w_pubchem_only 1.0, refit | 2.70, -0.16, 1.86 | +0.0156 [+0.0082, +0.0235] | +0.0263 [+0.0169, +0.0368] | +0.0292 [+0.0228, +0.0358] | +0.0205 |
| ensemble+npshare+substructure+npflag+embedding at w_pubchem_only 1.0, refit | 2.65, -0.00, 2.68, -1.95 | +0.0175 [+0.0101, +0.0254] | +0.0261 [+0.0158, +0.0365] | +0.0302 [+0.0241, +0.0369] | +0.0221 |
| ensemble+npshare+substructure+npflag at w_pubchem_only 1.5, refit | 2.69, -0.16, 1.86 | +0.0132 [+0.0057, +0.0214] | +0.0222 [+0.0125, +0.0325] | +0.0437 [+0.0359, +0.0529] | +0.0242 |
| ensemble+npshare+substructure+npflag+embedding at w_pubchem_only 1.5, refit | 2.64, -0.01, 2.67, -1.94 | +0.0159 [+0.0082, +0.0243] | +0.0221 [+0.0113, +0.0329] | +0.0456 [+0.0371, +0.0548] | +0.0266 |

**The rule.** Annotated side (real view): every change together +0.0186; without embedding +0.0151, without ensemble +0.0155, without npflag +0.0108, without substructure +0.0114: all four kept, embedding included. Both sides (0.64/0.36): every change together +0.0290; without embedding +0.0268, without ensemble +0.0264, without npflag +0.0262, without npshare +0.0139, without substructure +0.0217: all five kept. The written sets: `ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding` and `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding` ([combined_dev2.json](combined_dev2.json)).

**A warning about the embedding term's weight.** Refitted beside the substructure form, e is **negative** (−2.10 in the annotated-side set, −1.93 in the both-sides set; +0.76 in its own set), while an rises (1.94 → 2.77 on the annotated side). The sign flips whenever an is fitted together with e, even beside the default analogue form (the default with the embedding term, refitted: e −0.93, an 2.20 → 2.45); its own experiment held an and fitted e alone (+0.76). The term then enters as a correction to the analogue term (their overlap is large: Spearman 0.69 in its own experiment), not as evidence of its own. The rule keeps it on cross-fitted development readings (each held-out fold read with weights fitted on the other four; e is negative in every fold, −1.29 to −2.54), and the external check below was read once with it; but its sign is the opposite of what its own experiment measured, and a reader should weigh that.

**The both-sides set at lower PubChem-only NP weights** (development only, no external reading, no choice): at w_pubchem_only 1.0 the real view gains more and the pseudo view about half as much as at 2.47; at 1.5 in between (the rows "at w_pubchem_only" above).

## Round 2's guards (read before the external checks)

| set | PubChem-only answers, board-like (150) | annotated answers, board-like (147) |
|---|---|---|
| annotated side | -0.0070 [-0.0338, +0.0155] | +0.0034 [-0.0144, +0.0220] |
| both sides with the embedding term | -0.0060 [-0.0347, +0.0197] | +0.0184 [-0.0007, +0.0407] |

No warning: the PubChem-only answers move within their noise.

## Round 2's external checks (each new set read once, through the stage end to end)

Both sets run by `pipeline_readings.py --treatment-set` (library off, the three checkpoints' caches, the embeddings file `--embedding-library`), assembled board-like, paired by molecule against the default set in the same tree. Each new set was read once; the recorded set's reading (above) was not read again.

| CASMI 2022 transfer | n | annotated side | both sides with the embedding term | recorded both-sides set (round 1) |
|---|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | +0.0287 [+0.0066, +0.0518] (47 up, 31 down; hit@25 0.802 → 0.826) | +0.0252 [-0.0005, +0.0504] (43 up, 37 down; hit@25 0.814) | +0.0165 [-0.0093, +0.0406] |
| PubChem-only answers of the same stratum | 201 | -0.0069 [-0.0275, +0.0129] (32 up, 34 down; hit@25 0.577 → 0.572) | +0.0566 [+0.0327, +0.0823] (68 up, 11 down; hit@25 0.662) | +0.0577 [+0.0336, +0.0833] |
| the whole stratum (never seen, no reference spectrum left) | 373 | +0.0095 [-0.0062, +0.0248] (79 up, 65 down; hit@25 0.681 → 0.689) | +0.0421 [+0.0245, +0.0607] (111 up, 48 down; hit@25 0.732) | +0.0387 [+0.0207, +0.0570] |
| whole dataset | 468 | +0.0097 [-0.0031, +0.0227] (85 up, 67 down; hit@25 0.720 → 0.731) | +0.0354 [+0.0214, +0.0509] (115 up, 50 down; hit@25 0.763) | +0.0326 [+0.0186, +0.0486] |
| CASMI 2017, whole dataset | 164 | +0.0144 [-0.0037, +0.0343] (16 up, 13 down) | +0.0105 [-0.0086, +0.0310] (18 up, 14 down) | +0.0048 [-0.0151, +0.0266] |

**The two families against each other** (paired by molecule, CASMI 2022 transfer):

| row | both sides with the embedding term minus annotated side | recorded both-sides set minus annotated side | both sides with the embedding term minus the recorded set |
|---|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | -0.0034 [-0.0200, +0.0131] (15 up, 41 down) | -0.0122 [-0.0329, +0.0079] (17 up, 45 down) | +0.0087 [-0.0062, +0.0259] (20 up, 17 down) |
| PubChem-only answers of the same stratum | +0.0635 [+0.0428, +0.0872] (75 up, 6 down) | +0.0646 [+0.0425, +0.0901] (74 up, 8 down) | -0.0011 [-0.0074, +0.0063] (11 up, 23 down) |
| the whole stratum (never seen, no reference spectrum left) | +0.0326 [+0.0187, +0.0477] (90 up, 47 down) | +0.0292 [+0.0138, +0.0453] (91 up, 53 down) | +0.0034 [-0.0040, +0.0116] (31 up, 40 down) |
| whole dataset | +0.0257 [+0.0145, +0.0379] (90 up, 51 down) | +0.0229 [+0.0105, +0.0364] (92 up, 57 down) | +0.0028 [-0.0035, +0.0100] (32 up, 41 down) |

**What round 2 says.** The NP share is not the main reason the key-row gains did not add: without it (the annotated side) the key row reads +0.0287 against a sum of singles near +0.06 (ensemble +0.026, substructure +0.011, npflag +0.013, embedding +0.010). With the embedding term in both, the two families differ on the key row by -0.0034 [-0.0200, +0.0131] (15 molecules up, 41 down: the share moves many annotated answers down by small steps) and on the PubChem-only row by +0.0635 [+0.0428, +0.0872]. The embedding term raised the both-sides key row from +0.0165 to +0.0252 (the paired difference +0.0087 [-0.0062, +0.0259], within noise).

**Forecasts.** The repository's rule (0.26 to 0.57 of the key row's gain): annotated side 0.416 to 0.425, both sides with the embedding term 0.416 to 0.423. **The manager's regression, not the repository's rule** (0.44 × key row + 0.63 × PubChem-only row): annotated side about 0.417, both sides with the embedding term about 0.456. A board difference between the two of more than 0.03 would measure the share; the regression expects about 0.04, the rule about 0.

**Not merged: the batch-analogue term** (branch `exp-batch-analogues`, `7290b41a`), offered at about 17:50, after both
of round 2's external checks had been read. It was not merged in the time: its term is a second pass of the ranking
stage that reads the set's own first-pass order, and its development batches for Public natural products are the
source libraries, so an honest development reading of each family with and without it would need new captures of both
families on the three datasets with that pass (about an hour with the processes the two Kaggle dry runs held), which
threatened the 19:30 report. Its own page reads it on top of the recorded set on Enveda natural products (ba held):
+0.008 no reference, +0.004 board-like. No external reading of a six-change set was made.

## Round 2's Kaggle path (locally; nothing uploaded, nothing submitted)

Both new sets ran end to end on the public test file with `pipeline/submission.py --processes 4`, reading the three
checkpoints from a directory given as `--ranker` and the embeddings file from `--embedding-library` (both new options
of `submission.py` and `run.py` on this branch); each `submission.csv` passes the submission's own check with every
guess parsed in RDKit ([combined_kaggle_annotated_side.json](combined_kaggle_annotated_side.json),
[combined_kaggle_both_sides_embedding.json](combined_kaggle_both_sides_embedding.json)).

| step (this box, 4 processes) | annotated side | both sides with the embedding term |
|---|---:|---:|
| the ranker's cosine, three checkpoints | 1,042.6 s | 1,029.2 s |
| NP-likeness of every candidate | none | 126.3 s |
| GLACIER (structures simulated here / held by the stores) | 151.8 s (4,695 / 34,581) | 13.8 s (0 / 39,213) |
| the embedding-analogue term | 9.5 s | 10.2 s |
| fragments and analogues | 38.2 s | 37.8 s |
| **wall** | **1,254 s** | **1,226 s** |

The box was less loaded than during round 1's dry run, whose cosines took 1,665 s against about 1,035 s here; the
same arithmetic as round 1 (the default's 5,129 s on Kaggle, the cosines scaled by 1,380/403, NP-likeness and the
embedding term by the same ratio, GLACIER by the shortlisted structures' count) gives on Kaggle's 4 cores about
**7,295 to 7,485 s** for the annotated side and **7,723 to 7,867 s** for both sides (estimated, not
measured; the limit is 9 hours). The embedding term adds about 30 s.

**What the two sets need shipped beyond today:** `sim50.pt` and `final30.pt` (424.5 MB each, `kaggle_upload.py ranker
--weights <set>`), the branch's code, and **the embeddings file** (`embeddings.npy`, `keys.npy`, `observation_key.npy`,
`record.json`: 563 MB). For the file, `kaggle_upload.py embedding` (new) copies it into `build/kaggle/embedding/` and
uploads it as the dataset `mass-spec-embedding-library`; the notebook attaches it only to a set with e, finds
`embeddings.npy` and hands its directory to the stage (tested with a stand-in file; not uploaded). Its builder is
`pipeline/results/isomer_rank/scripts/reference_embeddings.py` (`plan`, `embed --worker I --workers N`, `merge`,
`library`), runnable from the repository: about 2 hours on 8 cores for the 274,785 library molecules, written to the
checkout's `build/isomer_rank/embedding_library`. The integrator would copy that directory (or the one in the
embedding worktree, 546 MiB) to the main checkout's `build/isomer_rank/embedding_library`, where the stage looks by
default (`embedding_term.LIBRARY_DIR`).

**The branch's reading** ([readings/exp-combined/](../evaluation/readings/exp-combined/pipeline_readings.md)) now holds
the three sets as treatments on Enveda natural products, TIMS Bench plant standards, CASMI 2022 transfer and CASMI
2017. Public natural products and GNPS timsTOF stress are still not read with them: the caches of sim50 and final30 for
the rest of Public natural products were not built in the time, and GNPS timsTOF stress stays out (its whole set is
far larger).

## Every set of this branch side by side

CASMI 2022 transfer (board-like MRR@25, each set against the default, paired, 95 % interval) and CASMI 2017; each set
read once. The recorded set's Kaggle estimate comes from a dry run on a more loaded box (its cosines 1,665 s here
against about 1,035 s for the two later runs).

| set | key row (172) | PubChem-only row (201) | stratum (373) | whole dataset (468) | CASMI 2017 (164) | forecast, the repository's rule | forecast, the manager's regression (not the repository's rule) | Kaggle time | what ships beyond today |
|---|---|---|---|---|---|---|---|---|---|
| default `ranker-glacier-fragments-analogues` | 0.3784 | 0.2671 | 0.3184 | 0.4132 | 0.7082 | 0.409 (its board score) | 0.409 | 5,129 s (measured on Kaggle) | what ships today |
| recorded both-sides set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (round 1) | 0.3949 (+0.0165 [-0.0093, +0.0406]) | 0.3248 (+0.0577 [+0.0336, +0.0833]) | 0.3571 (+0.0387 [+0.0207, +0.0570]) | 0.4458 (+0.0326 [+0.0186, +0.0486]) | 0.7130 (+0.0048 [-0.0151, +0.0266]) | 0.413 to 0.418 | 0.453 | about 7,708 to 10,028 s (estimated) | sim50.pt and final30.pt (849 MB) with their records; the branch's code |
| both-sides set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding` | 0.4036 (+0.0252 [-0.0005, +0.0504]) | 0.3237 (+0.0566 [+0.0327, +0.0823]) | 0.3606 (+0.0421 [+0.0245, +0.0607]) | 0.4486 (+0.0354 [+0.0214, +0.0509]) | 0.7187 (+0.0105 [-0.0086, +0.0310]) | 0.416 to 0.423 | 0.456 | about 7,723 to 7,867 s (estimated) | sim50.pt, final30.pt (849 MB); the embeddings file (563 MB, a new dataset); the branch's code |
| annotated-side set `ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding` | 0.4071 (+0.0287 [+0.0066, +0.0518]) | 0.2603 (-0.0069 [-0.0275, +0.0129]) | 0.3280 (+0.0095 [-0.0062, +0.0248]) | 0.4229 (+0.0097 [-0.0031, +0.0227]) | 0.7226 (+0.0144 [-0.0037, +0.0343]) | 0.416 to 0.425 | 0.417 | about 7,295 to 7,485 s (estimated) | sim50.pt, final30.pt (849 MB); the embeddings file (563 MB, a new dataset); the branch's code |


# Round 3 (18:10 to 20:30): the batch-analogue term, and the branch reading on Public natural products

The manager asked for the batch-analogue term of branch `exp-batch-analogues` (`7290b41a`, [batch_analogues.md](batch_analogues.md)) to be read properly in both families: a second pass of the ranking stage that finds the run's other queries whose spectra match a molecule's under a mass shift, and credits each candidate for its Tanimoto to those relatives' first candidates (its own set: ba = 2.0404, every other weight the default's). With this term the run is the batch.

**The merge** (`2fb781d8`) conflicted, as before, where both sides extend the same lists (the scorers and weights in `combiner.py` with `SECOND_PASS`, the combiner's doc, `scorers.py`'s helpers, the stage's record, `kaggle_upload.LETTERS`, the README rows and the tests' lists); every entry was kept. The batch pass sits after every other scorer in the stage (the embedding term and the NP prior included), so its first pass is the set's own order. Checks on TIMS Bench plant standards, library off: the batch set gives its own branch's output exactly, the default main's, and the three written sets (round 1's and round 2's two) their earlier outputs exactly ([combined_check_sets.json](combined_check_sets.json)).

## Round 3's development reading

**How.** Each family in four forms: with the embedding and the batch term, the batch term only, the embedding term only (round 2's), neither. The batch forms were captured through the stage with the batch pass, its first pass each form's own order (each form's own weights fitted on every development fold in round 2 (the round-2 sets, or round 2's fit of the form without e); the raw batch values held while f, l, an, e and ba are refitted). Batches: Enveda natural products and TIMS Bench plant standards one batch each; Public natural products' never-seen molecules of folds 0 to 4 split by source library (the relatives among those molecules only: the other molecules of a library are not in the run). f, l, an, e and ba were refitted around each base and cross-fitted by fold; the raw batch values were held while the weights moved (the first pass would move a little with them: a stated approximation). The pseudo view gives a candidate outside the base's shortlist no batch term (as for the other shortlist terms), so for the batch forms on Public natural products the full table reproduces the capture's real-view place on 825 to 833 of 844 molecules (every molecule elsewhere); the real-view figures come from the captures themselves.

**The rule (RULE3, committed before the reading):** Round 3 (written 18:20, before any reading of round 3): each family is read in four forms (with the embedding and the batch term, with the batch term only, with the embedding term only, with neither), f, l, an, e and ba refitted around each form's base and cross-fitted by fold. The chosen form of a family is the one with the largest value of its own criterion (the annotated side: the real view's board-like change; both sides: 0.64 x real + 0.36 x pseudo); within 0.001 of the largest, the form with fewer components; between the embedding and the batch term at equal count, the batch term. A form already read on the external check (round 1 or 2) is not read again; a new one is read once.

| family, form | f, l, an, e, ba (every fold) | real view, board-like | real view, no reference | pseudo view, board-like | criterion |
|---|---|---|---|---|---:|
| annotated side: neither | f 2.11, l -0.23, an 1.94 | +0.0151 [+0.0080, +0.0226] | +0.0273 [+0.0174, +0.0372] | +0.0037 [-0.0015, +0.0088] | +0.0151 |
| annotated side: embedding only | f 2.24, l -0.07, an 2.77, e -2.10 | +0.0186 [+0.0108, +0.0269] | +0.0275 [+0.0174, +0.0380] | +0.0056 [+0.0001, +0.0112] | +0.0186 |
| annotated side: batch only | f 2.12, l -0.24, an 2.09, ba -0.74 | +0.0164 [+0.0092, +0.0237] | +0.0302 [+0.0203, +0.0402] | +0.0035 [-0.0017, +0.0085] | +0.0164 |
| annotated side: embedding and batch | f 2.22, l -0.09, an 2.80, e -1.94, ba -0.36 | +0.0179 [+0.0101, +0.0259] | +0.0312 [+0.0211, +0.0416] | +0.0049 [-0.0005, +0.0103] | +0.0179 |
| both sides: neither | f 2.69, l -0.16, an 1.86 | +0.0102 [+0.0020, +0.0183] | +0.0184 [+0.0080, +0.0293] | +0.0564 [+0.0464, +0.0671] | +0.0268 |
| both sides: embedding only | f 2.64, l -0.00, an 2.67, e -1.93 | +0.0130 [+0.0051, +0.0213] | +0.0191 [+0.0080, +0.0306] | +0.0574 [+0.0475, +0.0682] | +0.0290 |
| both sides: batch only | f 2.68, l -0.17, an 2.01, ba -0.59 | +0.0120 [+0.0037, +0.0201] | +0.0227 [+0.0117, +0.0342] | +0.0563 [+0.0463, +0.0671] | +0.0279 |
| both sides: embedding and batch | f 2.61, l 0.00, an 2.58, e -1.89, ba 0.57 | +0.0132 [+0.0049, +0.0219] | +0.0211 [+0.0101, +0.0326] | +0.0584 [+0.0484, +0.0697] | +0.0295 |

**The rule's choice.** Annotated side (the real view): the largest is the embedding term only (+0.0186); the embedding and batch terms together read +0.0179, within 0.001, but have more components; the batch term alone +0.0164, neither +0.0151. Both sides (the objective): the largest is the embedding and batch terms together (+0.0295), and the embedding term only (+0.0290) is within 0.001 with fewer components; the batch term alone +0.0279, neither +0.0268. **Both families keep round 2's sets, read on the external check before; nothing new is written or read** (steps 2 and 3 of the request have nothing to do).

**The batch term's weight, refitted, is negative too**, as the embedding term's: ba is −0.74 (annotated side, batch only), −0.36 (annotated side, with the embedding term), −0.59 (both sides, batch only) and +0.57 (both sides, with the embedding term), with folds of either sign; its own experiment held every other weight and fitted +2.04. Beside a freely refitted analogue weight both second analogue terms act as corrections of the analogue term rather than as evidence of their own. The batch term's development gains are small either way (+0.0013 on the real view of the annotated side alone, +0.0010 of the objective of both sides alone), and its own page's gain on the default set (+0.008 on Enveda natural products, ba held) did not survive the refit here.

## Round 3: the branch's reading on Public natural products

With the full caches of sim50 and final30 for Public natural products (all 3,332 molecules; built by another agent in
`/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/cosines_full/`, on the reading's candidate list), the
branch's reading now holds the three written sets as treatments on Public natural products too
([readings/exp-combined/](../evaluation/readings/exp-combined/pipeline_readings.md)). The default pipeline's standard
runs of Public natural products were copied in from the pubchem-only-share reading and read as this run's; the default's
places equal that reading's on all 3,332 molecules. Each treatment ran through the stage end to end (about
10 to 13 minutes on 12 processes; GLACIER simulated about 24,000 and 22,000 new shortlisted structures for the two
shortlists). On the 844 never-seen molecules of folds 0 to 4 the stage places every molecule of both round-2 sets as the
harness did on the subset caches (no tie moved; [combined_stage_check2.json](combined_stage_check2.json)).

| set | Public natural products, every molecule (3,332) | never seen by the ranker (867) |
|---|---|---|
| annotated side with the embedding term | +0.0209 [+0.0157, +0.0259] (451 up, 185 down) | +0.0179 [+0.0095, +0.0263] (121 up, 46 down) |
| recorded both-sides set (round 1) | +0.0138 [+0.0083, +0.0191] (410 up, 272 down) | +0.0120 [+0.0026, +0.0211] (97 up, 73 down) |
| both sides with the embedding term | +0.0137 [+0.0081, +0.0189] (417 up, 268 down) | +0.0124 [+0.0035, +0.0215] (106 up, 67 down) |

Board-like MRR@25 against the default set, paired by molecule. These are not out-of-sample: f, l, an and e were fitted on
the never-seen molecules of folds 0 to 4 of this dataset (the development molecules), and the ranker was trained on the
other 2,465. **GNPS timsTOF stress stays out of the treatments**: no cosine caches of sim50 and final30 exist for its
8,033 molecules. The other two views (one and eight spectra) were not read with the treatments.

## Every set of this branch side by side (final)

CASMI 2022 transfer (board-like MRR@25, each set against the default, paired, 95 % interval), CASMI 2017 and Public
natural products; each set read once on the external check. Round 3's rule wrote no new set; the sibling without the NP share was written and read on the manager's decision (the
last section). The recorded set's Kaggle estimate comes from a dry run on a more loaded box (its cosines 1,665 s
against about 1,035 s in the two later runs).

| set | key row (172) | PubChem-only row (201) | stratum (373) | whole dataset (468) | CASMI 2017 (164) | Public natural products (3,332; never seen 867) | forecast, the repository's rule | forecast, the manager's regression (not the repository's rule) | Kaggle time | what ships beyond today |
|---|---|---|---|---|---|---|---|---|---|---|
| default `ranker-glacier-fragments-analogues` | 0.3784 | 0.2671 | 0.3184 | 0.4132 | 0.7082 | 0.7048; never seen 0.6607 | 0.409 (its board score) | 0.409 | 5,129 s (measured on Kaggle) | what ships today |
| recorded both-sides set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (round 1) | 0.3949 (+0.0165 [-0.0093, +0.0406]) | 0.3248 (+0.0577 [+0.0336, +0.0833]) | 0.3571 (+0.0387 [+0.0207, +0.0570]) | 0.4458 (+0.0326 [+0.0186, +0.0486]) | 0.7130 (+0.0048 [-0.0151, +0.0266]) | 0.413 to 0.418 | 0.453 | about 7,708 to 10,028 s (estimated) | sim50.pt and final30.pt (849 MB) with their records; the branch's code |
| both-sides set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding` | 0.4036 (+0.0252 [-0.0005, +0.0504]) | 0.3237 (+0.0566 [+0.0327, +0.0823]) | 0.3606 (+0.0421 [+0.0245, +0.0607]) | 0.4486 (+0.0354 [+0.0214, +0.0509]) | 0.7187 (+0.0105 [-0.0086, +0.0310]) | 0.416 to 0.423 | 0.456 | about 7,723 to 7,867 s (estimated) | sim50.pt, final30.pt (849 MB); the embeddings file (563 MB, a new dataset); the branch's code |
| the sibling without the NP share `ranker-mean-of-three-glacier-fragments-substructure-npflag` (put forward with the round-1 set) | 0.4026 (+0.0242 [+0.0032, +0.0462]) | 0.2584 (-0.0088 [-0.0299, +0.0120]) | 0.3249 (+0.0064 [-0.0093, +0.0213]) | 0.4203 (+0.0071 [-0.0059, +0.0202]) | 0.7160 (+0.0078 [-0.0087, +0.0262]) | 0.415 to 0.423 | 0.414 | about 7,262 to 7,471 s (estimated) | sim50.pt and final30.pt (849 MB) with their records, as the round-1 set; the branch's code |
| round-1 set + npobt `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (round 5; f, l, an not refitted) | 0.4500 (+0.0716 [+0.0387, +0.1054]) | 0.3187 (+0.0516 [+0.0265, +0.0774]) | 0.3793 (+0.0608 [+0.0400, +0.0825]) | 0.4643 (+0.0512 [+0.0344, +0.0688]) | 0.7234 (+0.0153 [-0.0071, +0.0389]) | 0.428 to 0.450 | 0.473 | about 7,669 to 7,522 s (estimated) | as the round-1 set, and the 1 MB table of keys (not attached by kaggle_upload.py yet) |
| sibling + npobt `ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable` (round 5; f, l, an not refitted) | 0.4508 (+0.0724 [+0.0434, +0.1032]) | 0.2572 (-0.0100 [-0.0313, +0.0110]) | 0.3465 (+0.0280 [+0.0090, +0.0469]) | 0.4385 (+0.0253 [+0.0094, +0.0411]) | 0.7222 (+0.0141 [-0.0056, +0.0359]) | 0.428 to 0.450 | 0.435 | not measured | as the round-1 set, and the 1 MB table of keys (not attached by kaggle_upload.py yet) |
| annotated-side set `ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding` | 0.4071 (+0.0287 [+0.0066, +0.0518]) | 0.2603 (-0.0069 [-0.0275, +0.0129]) | 0.3280 (+0.0095 [-0.0062, +0.0248]) | 0.4229 (+0.0097 [-0.0031, +0.0227]) | 0.7226 (+0.0144 [-0.0037, +0.0343]) | 0.416 to 0.425 | 0.417 | about 7,295 to 7,485 s (estimated) | sim50.pt, final30.pt (849 MB); the embeddings file (563 MB, a new dataset); the branch's code |

## The pair I proposed at 19:06 (before the manager's decision)

**By the rule of round 3**, the pair is round 2's two sets: the annotated side
`ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding` and both sides
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding`. They differ in the NP share alone, and on
CASMI 2022 transfer by −0.003 [−0.020, +0.013] on the key row and +0.064 [+0.043, +0.087] on the PubChem-only answers,
so their board difference would measure the share. Against them: each needs the two further checkpoints (849 MB) and the
embeddings file (563 MB) as a new dataset, whose builder lives in `pipeline/results/isomer_rank/scripts/` and whose file
is not yet in the main checkout's `build/` (the Kaggle path for it is tested only with a stand-in file); the embedding
term's refitted weight is negative (−2.10 and −1.93), the opposite of its own experiment, and its gain is within the
noise on development (+0.0035 on the annotated side's real view) and on the external check (+0.009 [−0.006, +0.026] on
the key row, both sides); and each rests on one external reading. **My own choice differs:** the round-1 set (both
sides; being submitted now by another agent; no embeddings file, no negative weight; key row +0.017, PubChem-only
answers +0.058, one external reading) paired with its sibling without the NP share, `ensemble + substructure + npflag`
(development real view +0.0151 against +0.0186 with the embedding term). That pair differs in the share alone, ships
nothing beyond the two checkpoints and has no weight of the wrong sign; against it, its annotated half has not been
written or read on the external check (the rule did not choose it), so it needs one external reading and a dry run
before it can be submitted, and its development reading is 0.0035 below the rule's choice.

# The pair put forward (the manager's decision, 19:10)

> The pair put forward is the round-1 set (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before`, submitted to Kaggle tonight) and its sibling without the NP share: ensemble + substructure analogue form + npflag, no embedding term, no batch term. This goes beyond the round-2 and round-3 rules, on the manager's decision, for three reasons: the two sets then differ in the NP share only AND ship the same files (the two further checkpoints, no embeddings dataset); neither holds a weight of the wrong sign; and the forms the rules preferred are 0.0035 or less better on development, inside noise. The sibling was one of the 32 development combinations of round 2 ("annotated side, 3 changes": real view +0.0151, pseudo view +0.0037), so its composition was fixed before any external reading of it.

**The sibling** `ranker-mean-of-three-glacier-fragments-substructure-npflag`, written by `combined.py write-set3 --form neither` from round 3's record with that decision in its provenance: the ensemble's block (b 30.3994, the three checkpoints), the substructure analogue form, npflag log 30 after the shortlist, c 17.767, and f 2.1137, l −0.2268, an 1.9384 fitted on every development fold as for every other set here. Its stage run places every molecule of Enveda natural products and TIMS Bench plant standards as the harness does, under both library conditions; no pipeline code changed since the merge checks of round 3 (the default and every recorded set unchanged). Guard (GNPS timsTOF stress, never seen, read before the external check): PubChem-only answers -0.0012 [-0.0255, +0.0194], annotated +0.0024 [-0.0099, +0.0147]; no warning.

**Its external check, read once through the stage** (board-like, against the default):

| dataset | row | n | default | the sibling | difference [95 %] | up / down | hit@25 |
|---|---|---:|---:|---:|---|---|---|
| CASMI 2022 transfer | key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.4026 | +0.0242 [+0.0032, +0.0462] | 45 / 29 | 0.802 → 0.814 |
| CASMI 2022 transfer | PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2584 | -0.0088 [-0.0299, +0.0120] | 34 / 32 | 0.577 → 0.587 |
| CASMI 2022 transfer | the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3249 | +0.0064 [-0.0093, +0.0213] | 79 / 61 | 0.681 → 0.692 |
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4203 | +0.0071 [-0.0059, +0.0202] | 84 / 63 | 0.720 → 0.731 |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7160 | +0.0078 [-0.0087, +0.0262] | 14 / 14 | 0.933 → 0.933 |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.3993 | 0.4350 | +0.0356 [-0.0203, +0.1143] | 4 / 5 | 0.900 → 0.850 |
| CASMI 2017 | the same, annotated answer | 16 | 0.3985 | 0.4053 | +0.0069 [-0.0276, +0.0476] | 3 / 3 | 0.875 → 0.812 |
| CASMI 2017 | the same, PubChem-only answer | 4 | 0.4028 | 0.5536 | +0.1508 [-0.0317, +0.4940] | 1 / 2 | 1.000 → 1.000 |

Forecast by the repository's rule: 0.415 to 0.423. The manager's regression (not the repository's rule): about 0.414.

**The pair's difference** (the round-1 set minus the sibling, paired by molecule): the difference a pair of board submissions would test.

| row | round-1 set minus the sibling | up / down |
|---|---|---|
| CASMI 2022 transfer, key row: never seen, no reference spectrum left, annotated answer | -0.0077 [-0.0236, +0.0079] | 11 / 38 |
| CASMI 2022 transfer, PubChem-only answers of the same stratum | +0.0665 [+0.0437, +0.0920] | 72 / 8 |
| CASMI 2022 transfer, the whole stratum (never seen, no reference spectrum left) | +0.0323 [+0.0172, +0.0478] | 83 / 46 |
| CASMI 2022 transfer, whole dataset | +0.0254 [+0.0135, +0.0381] | 83 / 49 |
| CASMI 2017, whole dataset | -0.0030 [-0.0152, +0.0081] | 7 / 13 |

By the manager's regression the two would differ on the board by about +0.039 (0.44 × -0.0077 + 0.63 × +0.0665); by the repository's rule, which reads the key row only, by -0.002 to -0.004. A difference of more than 0.03 on the board (its noise) in favour of the round-1 set would say that the hidden test holds natural-product PubChem-only answers in a share like CASMI 2022 transfer's.

**The sibling's Kaggle path** (locally; nothing uploaded). `pipeline/submission.py --weights
ranker-mean-of-three-glacier-fragments-substructure-npflag --processes 4` on the public test file: **1,107 s** on this box
(the cosines of the three checkpoints 1,048.1 s; GLACIER 8.1 s, all 39,276 shortlisted
structures held by the stores from the earlier dry runs; fragments and analogues 36.6 s); `submission.csv` passes the
submission's own check with every guess parsed in RDKit ([combined_kaggle_sibling.json](combined_kaggle_sibling.json)).
On Kaggle's 4 cores, by the arithmetic of the other sets (GLACIER simulating every shortlisted structure there): about
**7,262 to 7,471 s** (estimated, not measured), against 5,129 s for the default.

**It ships exactly what the round-1 set ships**: the same datasets attached (index, reference spectra, code, the ranker
dataset, the analogue structures; no embeddings dataset), the same three checkpoints (sim67.pt, sim50.pt, final30.pt) and
the same notebook inputs (`pipeline/tests/test_combined_set.py`, `test_the_pair_put_forward_ships_the_same_files`). So
the ranker dataset uploaded tonight for the round-1 set (`kaggle_upload.py ranker --weights <the round-1 set>`, holding
the three checkpoints) serves the sibling too. A submission of the sibling would still need only: `kaggle_upload.py code`
from a commit of this branch that holds the sibling's set file (with the `--variant` used tonight, or a new one), and
`kaggle_upload.py notebook --weights ranker-mean-of-three-glacier-fragments-substructure-npflag` (its WEIGHTS line).

# Round 5 (20:30 to 21:08): npobt on the pair

Branch `exp-annotated-subclass` gained a second column inside the annotated class after the commit merged in round 1, **npobt**: the compound is in two or more COCONUT collections and a vendor sells it (a vendor catalogue number among its synonyms, or a vendor's collection), weight log 3 on top of npflag, read from a 1 MB table of keys (`isomer_rank/coconut_obtainable.parquet`, built by `coconut_fields.py obtainable-table`; copied into this checkout's `build/`). Merged as `5114a11a` (the usual lists kept on both sides). Checks on TIMS Bench plant standards: its own set gives its branch's output exactly, the default main's, and the round-1 set and its sibling their earlier outputs exactly; the round-2 sets were not checked again in the time.

**The two sets** (`combined.py write-obtainable`): `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` and `ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable`, each the pair's set entry for entry with npobt = log 3 added. **f, l and an were not refitted** (no time; the column is a prior inside the annotated class after the shortlist); the provenance says so.

> **Caveat (from the column's own experiment):** the column was chosen partly from CASMI 2022 transfer's own key-row composition, so that reading is not independent; development's answers without a PubMed record read +0.0035 (8 up, 3 down) and CASMI 2017 +0.011 over npflag; a diagnostic showed the gain does not come from the AnalytiCon collection (93 % survives without it) but from vendor catalogue numbers.

**External checks, read once each through the stage** (board-like):

| CASMI 2022 transfer | n | round-1 set + npobt, vs default | vs the round-1 set | sibling + npobt, vs default | vs the sibling | the two with npobt: round-1 + npobt minus sibling + npobt |
|---|---:|---|---|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | +0.0716 [+0.0387, +0.1054] (67 up, 24 down; hit@25 0.802 → 0.843) | +0.0551 [+0.0311, +0.0810] (41/13) | +0.0724 [+0.0434, +0.1032] (68 up, 21 down; hit@25 0.837) | +0.0482 [+0.0221, +0.0757] (40/16) | -0.0008 [-0.0186, +0.0184] (13/37) |
| PubChem-only answers of the same stratum | 201 | +0.0516 [+0.0265, +0.0774] (70 up, 14 down; hit@25 0.577 → 0.662) | -0.0061 [-0.0165, +0.0012] (12/8) | -0.0100 [-0.0313, +0.0110] (36 up, 34 down; hit@25 0.587) | -0.0012 [-0.0035, +0.0003] (10/8) | +0.0615 [+0.0394, +0.0851] (73/9) |
| the whole stratum (never seen, no reference spectrum left) | 373 | +0.0608 [+0.0400, +0.0825] (137 up, 38 down; hit@25 0.681 → 0.745) | +0.0221 [+0.0100, +0.0352] (53/21) | +0.0280 [+0.0090, +0.0469] (104 up, 55 down; hit@25 0.702) | +0.0216 [+0.0097, +0.0341] (50/24) | +0.0328 [+0.0179, +0.0482] (86/46) |
| whole dataset | 468 | +0.0512 [+0.0344, +0.0688] (144 up, 40 down; hit@25 0.720 → 0.776) | +0.0186 [+0.0082, +0.0304] (57/22) | +0.0253 [+0.0094, +0.0411] (111 up, 57 down; hit@25 0.741) | +0.0181 [+0.0077, +0.0293] (54/25) | +0.0259 [+0.0140, +0.0390] (86/50) |
| CASMI 2017, whole dataset | 164 | +0.0153 [-0.0071, +0.0389] (22 up, 13 down) | +0.0105 [-0.0017, +0.0245] | +0.0141 [-0.0056, +0.0359] (19 up, 14 down) | +0.0063 [-0.0065, +0.0192] | +0.0012 [-0.0084, +0.0107] |

Forecasts by the repository's rule (0.26 to 0.57 of the key row's gain): round-1 set + npobt 0.428 to 0.450, sibling + npobt 0.428 to 0.450. **The manager's regression, not the repository's rule:** about 0.473 and 0.435. Both forecasts read CASMI 2022 transfer's key row, the row the column was partly chosen on: read them with the caveat above.

**Development** (`combined.py dev-obtainable`, every other weight as written, the same molecules as before), with npobt minus without: …-npshare-before-obtainable: real view +0.0188 [+0.0136, +0.0247], no reference +0.0382 [+0.0306, +0.0455], pseudo view -0.0025 [-0.0062, +0.0007]; …-npflag-obtainable: real view +0.0198 [+0.0141, +0.0256], no reference +0.0363 [+0.0291, +0.0435], pseudo view +0.0008 [-0.0012, +0.0027] ([combined_dev_obtainable.json](combined_dev_obtainable.json)). The column was chosen on development's answers without a PubMed record, so these rows are partly in sample.

**What ships.** The 1 MB table of keys. `kaggle_upload.py` does not attach it yet, and the notebook cannot pass it: on Kaggle `annotation_kind.default_table()` finds neither the shared inputs nor a checkout's `build/`. What would have to change (not built now): ship the table in a dataset (a new entry of `DATASETS`, or inside the analogue structures' dataset), attached for a set with npobt (`attached`); `notebook.inputs` gives `obtainable` for a set with npobt and `main` finds `coconut_obtainable.parquet` under /kaggle/input; `run.py` and `submission.py` take an `obtainable` argument and hand it to the stage (which already takes `obtainable=`). The rest ships as for the pair (the three checkpoints).

**Dry run** of the round-1 set + npobt on the public test file (`submission.py --processes 4`, the table read from this checkout's `build/`): **1,117 s** here; `submission.csv` passes the submission's own check with every guess parsed in RDKit. On Kaggle about 7,669 to 7,522 s (estimated, not measured), once the table ships. The sibling + npobt was not dry-run in the time.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py capture DATASET --base B   # B in b00 b10 b01 b11; the three development datasets
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py dev                       # the development reading and the rule: build/combined/dev.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py write-set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py capture gnps_timstof_stress --base final && ... guard
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py check-sets                 # each merged set against its own branch's code
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py reading-tree               # the branch's reading tree, seeded with the default's runs
    .venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --reuse /home/dean/mass-spec/build/evaluation_runs \
        --datasets enveda_natural_products timsbench_plant_standards casmi2022_transfer casmi2017 \
        --cosines /home/dean/mass-spec/build/evaluation_cosines/sim67 --treatment-set ranker-mean-of-three-glacier-fragments-substructure-npshare-before \
        --treatment-cosines <sim67 root> <sim50 root> <final30 root> --simulations <the stores>   # build/combined/stores.txt
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py stage-check && ... external && ... tables
    .venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_summary.py

Rounds 2 and 3:

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py capture DATASET --base B   # B in e00 e10 e01 e11 e11w10 e11w15 (round 2), bA_eb bA_b bB_eb bB_b (round 3)
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py dev2 && ... write-set2 --family annotated-side && ... write-set2 --family both-sides
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py dev3 && ... write-set3 --family "annotated side"   # writes nothing when the rule keeps a read set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py capture gnps_timstof_stress --base finalA && ... guard --set <set>
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py external --set <set> && ... versus <set> <other set> && ... stage-check2 --set <set>
    pipeline_readings.py ... --treatment-set <set> --embedding-library <dir> (also on public_natural_products, with the full caches of
        /home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/cosines_full as --treatment-cosines)

The inputs read in other checkouts (read only): the default set's reading
(`/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share`), the pooled cosines and
cosine caches of sim50 and final30 and the never-seen subsets (`/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble`),
every candidate's NP-likeness (`/home/dean/mass-spec-exp-structure-prior/build/structure_prior/np_all`), the analogue
lists (`/home/dean/mass-spec-exp-analogue-variants/build/analogue_variants`) and GLACIER's caches of five worktrees.

# The Kaggle path of the set with npobt (branch `ship-obtainable`, 18 November 2026; local only)

Round 5 left `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` runnable from a checkout
only: on Kaggle the stage's own default for npobt's table (`annotation_kind.default_table()`) finds nothing. This
branch ships the table and hands it to the stage. Nothing was uploaded and no `kaggle` command ran.

**What changed.**
- `pipeline/deploy/kaggle_upload.py`: a new dataset `<user>/mass-spec-coconut-obtainable` (`kaggle_upload.py
  obtainable [--obtainable FILE]`): `coconut_obtainable.parquet`, copied (not linked) into `build/kaggle/obtainable/`
  with `obtainable_manifest.json` (its SHA-256). `attached` adds it for a set with npobt only; `prepare --weights SET`
  also assembles it for such a set. It stays shared under `--variant`, as the analogue structures do.
- `pipeline/deploy/notebook.py`: `inputs` gives `obtainable` (true for a set with npobt); `main` finds
  `coconut_obtainable.parquet` under /kaggle/input before anything long runs and passes it to `submission.run` as
  `obtainable`. Without it the notebook stops at once.
- `pipeline/run.py`, `pipeline/submission.py` and the ranking stage's command line: `--obtainable FILE` (and
  `obtainable=`), handed to the stage only when given.
- `pipeline/isomer_rank/combiner.py` (`needs`): a set with npobt whose table is missing is refused before any scorer
  runs, with the path in the message. Before, such a run failed after the ranker's cosines, with a bare file error.
- Tests (`pipeline/tests/test_combined_set.py`): the datasets and the notebook's inputs of the set with npobt; the
  notebook's main hands the table to `submission.run` and stops without it; `--obtainable` from both command lines to
  the stage; the early refusal. Three existing tests know the new dataset and the new key of `inputs`.
- `pipeline/deploy/README.md`: the dataset's row.

**Checks.**
- The test suite: `.venv/bin/python -m pytest -q pipeline/tests`: 408 passed, 1 skipped (405 and 1 before; the three
  new tests).
- **The two sets already on Kaggle generate the same as before** ([ship_obtainable_check.json](ship_obtainable_check.json),
  `scripts/ship_obtainable_check.py`, which loads `kaggle_upload.py` and `notebook.py` of `bcb31daf` and of this branch
  side by side). For `ranker-glacier-fragments-analogues` (the default) and
  `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (submitted on 17 November): the datasets attached
  (index, reference, code, ranker, analogue), the kernel metadata `push_notebook` would write, the further checkpoints
  of the ranker dataset, the notebook's inputs (but the new key, false) and the keyword arguments the notebook's `main`
  hands to `submission.run` are equal. The notebook's source differs in the 16 lines of this change to `notebook.py`
  only, the same for every set; its WEIGHTS line is equal. The weight sets and `paths.py` did not change.
- **Without the table the set with npobt stops at once.** The notebook from `code.zip`, every other input present:
  `SystemExit: expected exactly one coconut_obtainable.parquet under /kaggle/input, found []`, 0.3 s after the start,
  no stage run. From the checkout (`submission.py --obtainable <a missing file>`): the stage refuses 4 s after the
  start (`... needs what this run does not have: npobt's table of keys <path> ...`), before the ranker.
- **The dry run, as the notebook would run it from code.zip**
  ([dry_run_notebook_ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable.json](dry_run_notebook_ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable.json),
  `scripts/dry_run_notebook.py`, after `kaggle_upload.py prepare --weights <the set>`): `notebook.py` itself, its
  WEIGHTS line set as `kaggle_upload.py notebook` sets it, in a fresh interpreter pinned to 4 CPUs, on the whole public
  test file. The code came from `build/kaggle/code/code.zip` (commit `3f486a93`), extracted by the notebook's own
  `main`. The three checkpoints and GLACIER's came from `build/kaggle/ranker/`, RDKit from its cp312 wheel. npobt's
  table was found in a stand-in input directory in the session's scratch space, outside every `build/`. GLACIER read
  no store and no cache: it simulated all 39,213 shortlisted structures, as on Kaggle. **2,449 s** wall (the cosines of
  the three checkpoints 982.8 s, NP-likeness 448.8 s, GLACIER 959.6 s, fragments and analogues 45.2 s); the stage
  recorded the table's path and 1,393 annotated candidates in it, as in Round 5. `submission.csv`: 400 molecules, none
  with the fallback guess. It passes the submission's own check with every guess parsed in RDKit, and **it equals
  Round 5's dry run byte for byte** (`build/submission_r5_both/submission.csv` of exp-combined, from the checkout with
  GLACIER's stores; SHA-256 `2a6f0fec…`).
- **The same from the checkout**, `submission.py --processes 4 --ranker build/kaggle/ranker --obtainable <the stand-in
  directory's table> --no-simulation-cache --simulations <Round 5's ten stores and caches, read only>`, pinned to 4
  other CPUs: **1,313 s** (the cosines 1,144.2 s, NP-likeness 115.4 s, GLACIER 10.3 s, every structure from the
  stores); the check passes with RDKit, and `submission.csv` is again byte for byte Round 5's.

**What a submission of the set needs on Kaggle.** The three checkpoints (sim67.pt, sim50.pt, final30.pt), GLACIER's
checkpoint and the wheels, as for the round-1 set; the index, the reference spectra and the analogue structures,
unchanged; this branch's code; and the new 1 MB dataset. The commands, in order, **written down and not run** (each
needs the Kaggle CLI logged in; the last is the user's call):

    cd /home/dean/mass-spec-ship-obtainable     # this branch's commit; code.zip records it (a dirty tree is marked -dirty)
    # 1. creates the private dataset <user>/mass-spec-coconut-obtainable on Kaggle (1 MB)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py obtainable
    # 2. creates <user>/mass-spec-pipeline-code-obtainable (this commit's code.zip)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant obtainable
    # 3. creates <user>/mass-spec-ranker-obtainable: sim67.pt, sim50.pt, final30.pt, glacier_msg.ckpt, the wheels (1.4 GB)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker --variant obtainable --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable
    # 4. creates the notebook <user>/mass-spec-pipeline-submit-obtainable (version 1), runs it on the public test file, downloads its output
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --variant obtainable --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable --wait-minutes 240
    # 5. the submission, after its output is checked (build/kaggle/notebook/output/)
    kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k <user>/mass-spec-pipeline-submit-obtainable -v 1 -f submission.csv -m "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable (npobt), code <commit>"

Steps 1 to 5 each create something on Kaggle; nothing else does. Step 3 can be left out by reusing the ranker dataset
of 17 November (`--variant combined` in steps 2 and 4, and `-k <user>/mass-spec-pipeline-submit-combined -v <the
version step 4 pushed>` in step 5): `mass-spec-ranker-combined` version 1 holds the same files (SHA-256 sim67.pt
24749485…, sim50.pt 75377ed0…, final30.pt 00120a54…, glacier_msg.ckpt f43322c7…, equal to `build/kaggle/ranker/` here).
That adds a version to that variant's code dataset and notebook, and a push cuts off a run of that notebook still
going, so it is safe only when no other line of work uses `combined`.

**On Kaggle (estimated, not measured):** about **7,900 to 8,000 s (2.2 hours)**, against the limit of 9 hours. The
round-1 set's notebook ran 7,910 s there (17 November: the three checkpoints' cosines 2,985 s, NP-likeness 1,360 s,
GLACIER 3,224 s for all 39,213 structures); this set runs the same scorers and adds the read of the 1 MB table and one
lookup of the candidates' keys in it. The default `--wait-minutes` of 120 is too short for it.
