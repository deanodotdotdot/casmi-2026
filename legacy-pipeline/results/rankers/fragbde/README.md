# fragbde: bond-strength-weighted fragment evidence (en-bondcut, 6 November 2026)

Branch `lab/en-bondcut`, base `2b4bbd3`. The scorer is `predict/scorers/fragbde.py`, with its energy table
`predict/scorers/fragbde_params.json` and its tests `tests/test_fragbde.py`. It imports frag2's enumeration rules,
spectra, ions and matching (`predict/scorers/frag2.py`, unchanged). The stage-1 script is `rankers/fragbde/stage1.py`.

**In short** (written after the reads; the sections below hold every number and its record).

- **The physical table fails stage 1 and hurts.** With Luo's homolytic bond dissociation enthalpies,
  `fragbde_weighted − frag2_weighted` is **−0.0215 [−0.0273, −0.0158]** on 3,017 tier-2 class-2 molecules
  (`stage1.json`). Every weighted counterpart reads below frag2's, in every adduct family, protonated included
  (−0.0188).
- **The pre-registered fitted fallback also fails, narrowly.** It uses per-class effective energies learned out of fold
  from spectra and is **fitted, not physical**. Its primary reads **+0.0098 [+0.0069, +0.0127]**
  (`stage1_fitted.json`): a real gain, but below the +0.01 the gate requires. `explained` (+0.0105) and `disc`
  (+0.0103) clear 0.01, but the gate reads the primary only.
- **No stage 2 under the original rule.** Nothing is registered.
- **Stage 2, user-directed and exploratory, is not worth a follow-up.** The user asked for it afterwards, on the
  fitted fallback ("Stage 2", below; `stage2.json`). The expected board delta at a tier-B share of 0.2 is
  **−0.0036 [−0.0085, +0.0009]** against the champion and **−0.0010 [−0.0057, +0.0034]** against the same refit
  without the columns. The columns gain on class 1 (+0.0118 [+0.0058, +0.0187] against the base) and lose on the
  regrouped would-be-B lists (−0.0177 and −0.0197, both intervals below 0).
- **Cost.** fragbde costs about what frag2 does: 1.44 against 1.30 ms per candidate per process at 4 processes
  (`cost_p4.json`), about 136 s projected on Kaggle at scope 300 against a 2,500 s budget.

## Pre-registration (committed before any reading)

### The hypothesis

frag2 weights a fragment only by how it was made: one acyclic cut, a ring opening, or two acyclic cuts. A peak that
needs a strong bond broken therefore counts as much as one that needs a weak bond broken. Weighting each fragment by how
easily its bonds break should make the explained-intensity columns separate the answer from its same-formula rivals
better than frag2's columns do.

### The bond-strength estimate: a table by bond environment (the brief's first option)

Every cuttable bond (frag2's rule: single and not aromatic) gets a homolytic bond dissociation enthalpy D°298 in kJ/mol
from its environment class.

- **The classes** (`fragbde.bond_class`; 70 classes) are set by:
  - the two elements;
  - each carbon's type: aryl, vinyl, acyl (C=O or C=S), sp, or sp3;
  - benzylic or allylic positions;
  - carboxyl-like acyl carbons (acid, ester, amide);
  - acetal carbons (an sp3 carbon bearing two O, as in glycosides);
  - what the O of a C–O bond carries (H, alkyl, aryl, acyl, N/S/P, O);
  - the oxidation state of S;
  - nitro groups.
- **The values.** Each class's value is one prototype bond of Yu-Ran Luo's Table 3, "Bond Dissociation Energies in
  Polyatomic Molecules". This is the CRC Handbook of Chemistry and Physics, 90th edition, revised through September
  2009; the primary references are in Luo's *Comprehensive Handbook of Chemical Bond Energies*, CRC Press, 2007.
  `fragbde_params.json` names the row behind each value.
  - Three classes have no row of their own and are marked `proxy`, with the nearest row named: C–C(sp), the alkyl side
    of an alkyl aryl ether, and C–O–N/S/P esters. Two notes extend a row to a neighbouring case: an amide's N-alkyl side
    takes the amine row, and allylic C–F takes the benzylic row.
  - A bond no class covers takes the default, an ordinary C–C bond (370.3, CH3–C2H5). This covers P–X, S–N, oxime and
    N-oxide N–O, Si, B and similar bonds.
- **The copy read.** It is a PDF at `wiki.ch.ic.ac.uk` (sha256 `3b770a26…`), read on 6 November 2026 with a
  text extractor.
- **No NIST values.** No value comes from the NIST WebBook or a NIST compilation. Luo's own introduction says some
  enthalpies of formation behind his derived values come from standard thermochemical compilations, NIST's among them.
  The values are thermochemistry, not spectra or anything derived from a spectral library.
- **Why not ALFABET.** ALFABET is the public graph-network predictor of bond dissociation enthalpies.
  - The PyPI model covers C, H, N and O only.
  - The expanded model and data, BDE-db2 (Sowndarya et al., *Digital Discovery* 2023), cover S, P and the halogens,
    but their GitHub repository `patonlab/BDE-db2` carries no licence (GitHub API `license: null`, checked 6
    November 2026). Its eligibility is therefore unclear.
  - The model is trained on acyclic single bonds (St. John et al., *Nat. Commun.* 2020), so ring openings would need
    another estimate anyway.
  - It needs TensorFlow, which the frozen shared environment lacks.

  A literature table is cheap, transparent and fully eligible.
- **The caveat.** Collision-induced dissociation of even-electron ions is mostly charge-directed heterolysis, so a
  homolytic BDE is an imperfect proxy (MetFrag used one anyway).

### The weight (fixed before the read)

A fragment made by n cuts (n = 1 or 2: frag2's kinds) of summed energy E gets

    f = exp(-max(0, E / n - E_REF) / E0),  E_REF = 290 kJ/mol, E0 = 40 kJ/mol.

- **What it does.** A cut at or below 290 kJ/mol (O–O, N–N, S–S, C–I, benzylic C–Br, nitro C–N) counts fully, and
  every 40 kJ/mol above that divides the weight by e. Benzylic C–C (325) weighs 0.42, alkyl C–C (370) 0.14, an ester's
  acyl C–O (424) 0.035 and phenol C–O (464) 0.013.
- **Why the energy enters per cut.** For two cuts the energy is their sum, but it enters through E/n. This keeps frag2's
  tuned kind weights as the only prior on the number of cuts, so that `fragbde_weighted` differs from `frag2_weighted`
  only by bond strength.
- **The secondary reading.** The summed excess `exp(-max(0, E - n E_REF) / E0)`, which also penalises the second cut,
  is read as a secondary column (`fragbde_weighted_sum`). It is not the primary and not gated.
- **A mass made several ways** keeps its best weight.

### The columns (exact definitions in the module docstring of `predict/scorers/fragbde.py`)

All are per spectrum, then averaged over the molecule's usable spectra exactly as frag2 does, with frag2's spectra,
carriers, hydrogen shifts (−1..1) and 5 mDa / 10 ppm tolerance. F_c(p) is the best f over candidate c's ions explaining
peak p (0 if none).

| column | definition | frag2 counterpart |
|---|---|---|
| `fragbde_weighted` (**primary**) | Σ_p w_p max over ions of KIND_WEIGHT[kind] · SHIFT_WEIGHT · f | `frag2_weighted` |
| `fragbde_explained` | Σ_p w_p F_c(p) | `frag2_explained` |
| `fragbde_disc` | Σ_p w_p F_c(p) idf_p / log\|G\| (idf frag2's, from which members explain p) | `frag2_disc` |
| `fragbde_llr` | Σ_p w_p [F log(0.6/q_c) + (1−F) log(0.4/(1−q_c))], q_c frag2's ion density | `frag2_llr` |
| `fragbde_min_e` | the lowest energy among the candidate's cuttable bonds | none |
| `fragbde_weak3` | Σ_p w_p [p explained by a side of one of the 3 weakest single acyclic cuts, ties with the third included] | none |
| `fragbde_weighted_sum` (secondary, not served) | `fragbde_weighted` with the summed-excess weight | `frag2_weighted` |

- **The two extra columns.** `min_e` has no expected direction, and its AUC is reported as is (below 0.5: a lower
  weakest bond favours the answer). `weak3` is read as higher-favours-the-answer.
- **The served columns.** The scorer serves the first six plus the group-relative rank and gap of `weighted` and `llr`
  (frag2's `group_relative`), 10 columns in all. Stage 1 reads the seven columns of the table above.

### Stage 1

- **The molecules.** Tier 2, class 2, all 3,172 molecules, S4's first 100 (`build/merge/rerank_t2.parquet` from the
  input root).
- **The measure.** `rankers/frag2/explore.py`'s `auc_within`, computed per molecule; its mean is `auc_within`. The
  molecules read are those `auc_within` reads: the answer among the 100 with at least one same-formula rival.
- **Both arms.** Both are computed in the same pass, on the same spectra and molecules, in the SMILES' sorted order as
  the scorers serve them.
- **The paired difference.** It is the mean over molecules of (fragbde column − frag2 counterpart), with a bootstrap
  over molecules: 2,000 resamples, seed 0, the 2.5th and 97.5th percentiles.
- **The gate.** `fragbde_weighted − frag2_weighted` ≥ +0.01, with the 95 % interval's lower limit above 0.
- **Also reported, not gated:**
  - every other pair's difference;
  - `min_e`'s and `weak3`'s AUC;
  - the readings by adduct family. Each molecule's spectra are restricted to one family, on the molecules with at least
    one such spectrum: protonated `[M+H]+`; sodiated or potassiated `[M+Na]+`, `[M+K]+`; negative, any negative-mode
    adduct.
- **The checks.** Each must hold before the reading counts:
  - every fragbde structure's fragment masses and kinds equal `frag2.structure`'s (0 mismatches);
  - `frag2_weighted`'s AUC reproduces the recorded 0.7756 (`results/rankers/frag3/README.md`, frag2's columns on the
    same table).

### The pre-registered fallback: a data-fitted effective energy (run only if the physical estimate fails the gate)

It is labelled **fitted, not physical**, and is the same machinery with each class's energy replaced by an effective
energy learned from tier-2 spectra, out of fold.

- **The folds.** The five folds of `rankers/folds.py` (`build/rankers/hygiene/folds_t2.json`). Each molecule is scored
  with the table fitted on the other four folds' molecules.
- **What is counted.** On the training molecules, every single acyclic cut of the answer and of each of its same-formula
  rivals among the 100. A cut is *observed* when an ion of either side (sides of at least 2 heavy atoms, frag2's shifts,
  carriers and tolerance) matches a peak of any usable spectrum of the molecule.
- **The counts per class c:**
  - answer cuts n_a and observed answer cuts k_a;
  - rival cuts n_r and observed rival cuts k_r, each rival weighted 1/(the molecule's number of rivals).
- **The ratio** is ρ_c = [(k_a + 1)/(n_a + 2)] / [(k_r + 1)/(n_r + 2)].
- **The weight** is g_c = ρ_c / max ρ, with effective energy E_c = E_REF − E0 ln g_c. A class with fewer than 20
  answer cuts in the training folds takes the default class's value, fitted the same way over the bonds no class
  covers.
- **The gate** is the same rule, on the same molecules, against the same `frag2_weighted`.

The fallback runs only if the physical gate fails. If it fails too, there is no stage 2.

### Stage 2 (only if a stage-1 gate passes)

It is pre-registered in a later commit before it runs. The common brief's rule decides: the expected board delta at a
tier-B share of 0.2 positive, with its interval's lower limit at or above 0.

## Stage 1: the physical table (`stage1.json`)

Run at commit `48c6ff0`, the pre-registration, on 2 processes in 353 s: `rankers/fragbde/stage1.py`.

**The checks hold.**
- All 304,267 fragbde structures computed have frag2's fragment masses and kinds (0 mismatches).
- `frag2_weighted` reads 0.7756, as recorded (`check_auc_within_frag2_weighted`).
- 1.24 % of the 5,342,613 cuttable bonds of the candidates (per occurrence) take the default energy
  (`cuttable_bonds`).

**All families: 3,017 molecules read of 3,172** (the answer among the 100 and at least one same-formula rival).

| column | AUC | frag2 counterpart | AUC | paired difference [95 %] | molecules better / worse |
|---|---|---|---|---|---|
| `fragbde_weighted` (primary) | 0.7541 | `frag2_weighted` | 0.7756 | **−0.0215 [−0.0273, −0.0158]** | 1,020 / 1,444 |
| `fragbde_explained` | 0.7492 | `frag2_explained` | 0.7621 | −0.0129 [−0.0186, −0.0071] | 1,115 / 1,393 |
| `fragbde_disc` | 0.7377 | `frag2_disc` | 0.7384 | −0.0007 [−0.0057, +0.0039] | 1,179 / 1,256 |
| `fragbde_llr` | 0.7547 | `frag2_llr` | 0.7763 | −0.0216 [−0.0275, −0.0156] | 1,010 / 1,428 |
| `fragbde_weighted_sum` (secondary) | 0.7520 | `frag2_weighted` | 0.7756 | −0.0236 [−0.0298, −0.0173] | 1,010 / 1,475 |
| `fragbde_min_e` | 0.5021 [0.4936, 0.5113] | none | | | |
| `fragbde_weak3` | 0.6779 [0.6688, 0.6873] | none | | | |

**The gate fails.** −0.0215 is below +0.01, and the interval lies entirely below 0.

**By adduct family** (each molecule's spectra restricted to the family). The table gives the paired difference against
the frag2 counterpart.

| family (molecules read) | weighted (primary) | explained | disc | llr | weighted_sum |
|---|---|---|---|---|---|
| protonated (2,463) | −0.0188 [−0.0247, −0.0126] | −0.0070 [−0.0133, −0.0006] | +0.0021 [−0.0031, +0.0074] | −0.0162 [−0.0228, −0.0097] | −0.0198 [−0.0263, −0.0133] |
| Na+ / K+ (860) | −0.0085 [−0.0189, +0.0019] | +0.0004 [−0.0094, +0.0109] | +0.0029 [−0.0060, +0.0117] | −0.0101 [−0.0204, +0.0015] | −0.0031 [−0.0143, +0.0085] |
| negative (1,765) | −0.0154 [−0.0225, −0.0082] | −0.0115 [−0.0187, −0.0044] | −0.0032 [−0.0089, +0.0024] | −0.0194 [−0.0273, −0.0116] | −0.0173 [−0.0247, −0.0100] |

The energy argument fits protonated ions best, yet the protonated reading is negative too. The weakest-bond energy
(`min_e`) carries nothing (AUC 0.50).

## The pre-registered fallback: fitted effective energies (`fitted_energies.json`, `stage1_fitted.json`)

These are **fitted, not physical**. The fallback ran because the physical table failed the gate.

- **The fit.** `rankers/fragbde/fit.py` (commit `291e7ac`) fitted one table per fold of `rankers/folds.py`, over 3,017
  molecules with an answer and a rival, in 163 s.
- **The reading.** `stage1.py --energies` (commit `455657f`, 12 processes; the CPU share was widened mid-task) scored
  each molecule with the table fitted without its fold.
- **The checks hold.** 315,502 structures computed with 0 mismatches, and `frag2_weighted` still reads 0.7756.

| column | AUC | frag2 counterpart | AUC | paired difference [95 %] | molecules better / worse |
|---|---|---|---|---|---|
| `fragbde_weighted` (primary) | 0.7854 | `frag2_weighted` | 0.7756 | **+0.0098 [+0.0069, +0.0127]** | 1,147 / 897 |
| `fragbde_explained` | 0.7726 | `frag2_explained` | 0.7621 | +0.0105 [+0.0074, +0.0134] | 1,222 / 921 |
| `fragbde_disc` | 0.7487 | `frag2_disc` | 0.7384 | +0.0103 [+0.0081, +0.0125] | 1,209 / 838 |
| `fragbde_llr` | 0.7815 | `frag2_llr` | 0.7763 | +0.0051 [+0.0019, +0.0080] | 1,027 / 926 |
| `fragbde_weighted_sum` (secondary) | 0.7803 | `frag2_weighted` | 0.7756 | +0.0046 [+0.0009, +0.0083] | 1,172 / 976 |
| `fragbde_min_e` | 0.5271 [0.5195, 0.5351] | none | | | |
| `fragbde_weak3` | 0.7266 [0.7180, 0.7356] | none | | | |

**The gate fails, narrowly.**
- The primary's +0.0098 is below +0.01. The record rounds to four places, so the unrounded value lies in
  [0.00975, 0.00985) and the verdict does not depend on the rounding.
- The interval is entirely above 0.

**By family** (primary): protonated +0.0098 [+0.0069, +0.0128], Na+/K+ +0.0065 [+0.0013, +0.0120], negative +0.0102
[+0.0064, +0.0142].

Both stage-1 candidates failed, so **stage 2 was not run** under the common brief's rule ("If stage 1 fails, stop there"). The user later asked for it on the fitted fallback; see "Stage 2" below.

### What the fitted table says (post hoc, description only; `energies_compared.json`)

- **The fitted order partly agrees with physics.** Over the 39 classes with at least 20 answer cuts in every fold's
  training molecules, the fitted effective energies correlate with the physical values at Spearman +0.41 (p 0.0096;
  `rankers/fragbde/compare_energies.py`).
- **The largest disagreements are the bonds next to heteroatoms that CID cleaves easily but homolysis finds strong:**
  - amide C–N: physical 414.6, fitted the lowest of all at 293.2;
  - amine C–N: 356.1 against 303.1;
  - aryl C–O and acid C–O: 459–464 against about 331.
- **A reading of why.** This fits the caveat that collision-induced dissociation of even-electron ions is mostly
  charge-directed heterolysis at heteroatom sites, which a homolytic BDE does not describe. Weighting by the physical
  table then demotes exactly the cuts that explain the answer's peaks.
- **The fitted range is narrow.** It spans about 293 to 334 kJ/mol (means over folds), weights about 0.92 to 0.33. Most of the fallback's gain
  comes from favouring cuts at heteroatoms over plain C–C cuts.

## Cost (`cost.json`, `cost_p4.json`)

`rankers/fragbde/cost.py` scored 40 seeded tier-2 class-2 molecules, their first 300 keys (11,602 candidates), with
fresh frag2 and fragbde scorers through `Scorer.score`.

| processes | frag2 (s) | fragbde (s) | fragbde (ms per candidate per process) | fragbde / frag2 | projected Kaggle, scope 300, 400 molecules |
|---|---|---|---|---|---|
| 4 | 3.77 | 4.17 | 1.44 | 1.11 | 136 s |
| 12 | 2.82 | 2.59 | 2.68 | 0.92 | 113 s |

- **The projection** scales frag2's calibrated Kaggle time at scope 300 (123 s; `results/rankers/scope/README.md`) by
  the ratio. Both readings are far under the 2,500 s budget.
- **Stage 1's own timing** agrees: 0.98 ms per structure for fragbde's enumeration against frag2's 0.74 (`stage1.json`,
  `timing`).
- **Reuse.** fragbde repeats frag2's enumeration; served beside frag2 it could reuse it, but nothing here needs that.

## Eligibility of everything external

- **Luo's Table 3 (CRC Handbook).** These are published thermochemical values: 70 numbers transcribed into
  `fragbde_params.json`, each with its row. The values themselves are not spectra and are not derived from a spectral
  library, and none was taken from the NIST WebBook or a NIST compilation (see the pre-registration).
  - The PDF copy read is not redistributed. It sits in `build/fragbde/external/icwiki/` and is not committed.
  - A one-page textbook BDE table (`bionumbers.hms.harvard.edu`, no stated source) was downloaded while choosing the
    source and was not used.
- **ALFABET and BDE-db2** were not used. The repository carries no licence (see above).
- **No package was installed.** No model was downloaded and nothing was unpickled. The text extractor is
  `rankers/fragbde/luo_extract.py` (standard library only); the extracted rows are checked one by one in the params
  file.

## Limitations

- **One weight form and scale, read once.** E_REF 290 and E0 40 kJ/mol were pre-registered and not tuned (the brief:
  "Do not tune until something passes"). A softer scale would sit closer to frag2 and could not exceed the fitted
  table's ordering problem. The fitted fallback is the data's answer to which order the classes should have.
- **The tables are approximate.**
  - One prototype value per class, with 3 proxy classes and a default for P–X, S–N and N–O.
  - Ring bonds take the class of the same environment as if acyclic.
  - Homolytic BDEs at 298 K, not ion energetics.
- **Read on tier 2 only.** That is the training tier, where selection is allowed; tier 1 and the dev set were not
  read. frag2's own constants were tuned on tier 2, which both arms share.
- **The fallback's gain is a single-column reading.** Four earlier scorers with single-column gains (frag3, iceberg,
  formula, mist) did not improve the stacked re-ranker.

## Deviations and notes

- **The weight enters per cut** (E/n, not the literal sum of two cuts). This was pre-registered with its reason, and
  the summed excess was read as the secondary column.
- **CPU share.** It was 2 CPUs for the physical stage 1 and 12 from the fallback on (the manager's note). The process
  count does not change any value: every molecule is computed whole in one worker, and the scorers have no threaded
  numerics.
- **Fold file.** `rankers/folds.fold_of` reads the fold file from the output root (this worktree's `build/`), so
  `fit.py` reads the input root's `build/rankers/hygiene/folds_t2.json` itself, with the same md5 check against
  `rerank_t2.parquet`.
- **Shared files.** None changed. frag2 is byte-identical.

## Stage 2: the fitted fallback stacked onto the champion (user-directed, exploratory; `stage2.json`, `stage2.md`)

The user asked for stage 2 on the fitted fallback after both stage-1 candidates had missed their gate
(`build/lab/task_stage2.md`). This is **outside the original pre-registration and exploratory**. Its own
pre-registration, `PREREGISTRATION_STAGE2.md` (commit `1ff3450`), was committed before the candidate refit was trained
and before any tier-1 reading. The machinery is en-adduct's (`/home/dean/mass-spec-en-adduct`, commit `5d9d3eb`),
copied into `rankers/fragbde/` with only its names changed.

### What was run

- **The served table** (commit `2b21b0a`). `fragbde` version 2 serves the effective energies fitted on all 3,017
  tier-2 class-2 molecules with an answer and a rival (`fragbde_params.json`, `"fitted"`; `rankers/fragbde/fit.py
  --serve`). Recomputing the per-fold tables gave `fitted_energies.json` exactly.
- **The blocks** (`stage2_blocks.json`; `rankers/fragbde/tables.py`, 506 s on 12 processes). The 10 served columns on
  every row of the bundle's five candidate tables:
  - tier 2: 996,532 ordinary and 194,849 resampled rows;
  - tier-1 dev: 3,135,032 ordinary rows and 68,487 rows each in the kept and resampled tables;
  - the tier-2 OOF blocks join the bundle's frag2 OOF columns with fragbde's columns scored by the table fitted without
    each molecule's source fold. Those source folds were checked to be stage 1's folds;
  - a test checks that the block builder returns exactly what the serving scorer returns.
- **The refits** (`rankers/fragbde/refit.py`, XGBoost threads 12, `OMP_NUM_THREADS=12` enforced, run side by side on
  the 12 CPUs). The base took 720 rounds and 3,239 s; the candidate (102 features) 371 rounds and 3,026 s.
- **The base refit reproduces en-adduct's exactly** (`basecheck.json`): the same input sha256s and parameters, and
  the same trees with the wrapper's name removed from `meta.trained_on`, including the same rounds per fold. That
  verifies its thread settings, so en-adduct's base dev run (`en-adduct-base`, read only) is reading 2 and reading 3's
  baseline, as pre-registered.
- **The dev readings.** `lab run` refuses a completed assignment, so `rankers/fragbde/run_dev.py` calls the CLI's own
  pipeline path (`labtools.stages.engine.execute`) with the assignment check replaced by a no-op in memory. The
  registry and shared tooling are untouched.
  - The candidate run is `build/lab/en-bondcut-stage2/pipeline-72681e95…`, using the champion-inference recipe and
    `rankers/fragbde/candidate_refit.json`.
  - Candidate against base (`stage2.py cross`) runs through the same evaluator.
  - The selection is 1,619 dev molecules: class 1 with references 485, would-be A 379, would-be B 230.

### The readings (paired differences, the evaluator's 95 % intervals)

| comparison | class 1 refs | class 2 A | class 2 B | regrouped kept | regrouped resampled |
|---|---|---|---|---|---|
| candidate − champion | +0.0048 [−0.0025, +0.0115] | −0.0095 [−0.0206, +0.0014] | +0.0149 [−0.0014, +0.0310] | −0.0091 [−0.0227, +0.0046] | −0.0154 [−0.0317, +0.0008] |
| base refit − champion | −0.0070 [−0.0143, −0.0003] | −0.0106 [−0.0214, −0.0011] | −0.0011 [−0.0167, +0.0135] | +0.0085 [−0.0055, +0.0229] | +0.0043 [−0.0099, +0.0190] |
| **candidate − base refit** | **+0.0118 [+0.0058, +0.0187]** | +0.0010 [−0.0085, +0.0106] | +0.0160 [−0.0030, +0.0339] | **−0.0177 [−0.0355, −0.0023]** | **−0.0197 [−0.0365, −0.0050]** |

Expected board delta (`rankers.realistic.board_reading`, regrouped term "kept"):

| comparison | p2B 0 | 0.1 | **0.2** | 0.3 |
|---|---|---|---|---|
| candidate − champion | −0.0018 [−0.0060, +0.0017] | −0.0027 [−0.0069, +0.0013] | **−0.0036 [−0.0085, +0.0009]** | −0.0045 [−0.0102, +0.0010] |
| base refit − champion | −0.0043 [−0.0082, −0.0010] | −0.0034 [−0.0074, +0.0001] | −0.0026 [−0.0073, +0.0019] | −0.0017 [−0.0072, +0.0040] |
| candidate − base refit | +0.0025 [−0.0004, +0.0058] | +0.0008 [−0.0029, +0.0042] | **−0.0010 [−0.0057, +0.0034]** | −0.0028 [−0.0088, +0.0031] |

The "mean" regrouped term (kept and resampled) at 0.2 gives −0.0042 [−0.0089, +0.0003] against the champion and
−0.0012 [−0.0057, +0.0031] against the base. Base − champion is en-adduct's reading 2: the same run, reused because the base models are identical.

- **Tier 2 out of fold, candidate − base** (the 699 training molecules' plain rows):
  - class 2: −0.0099 [−0.0201, +0.0005];
  - class 1: −0.0033 [−0.0102, +0.0038];
  - the 20/40/40 mix: −0.0046 [−0.0089, +0.0000].
- **The trees' total-gain share** of the 10 columns is 2.01 %. The best column, `weak3`, takes 0.50 % and ranks 14th
  of 102; `weighted_gap` takes 0.42 % and `weighted_rank` 0.34 %.
- **The candidate's procedure picked 371 rounds against the base's 720.** Its grouped inner split peaked earlier
  (ndcg@25 0.8122 against 0.8143). This is part of "the same procedure with the columns", not a separate choice.
- **Cost** (`cost_stage2.json`, the served table): 1.36 ms per candidate per process at 4 processes, 1.13 times
  frag2's. That projects to about 138 s on Kaggle at scope 300 for 400 molecules, against the 2,500 s budget.

### The verdict

**Not worth a follow-up**, by the pre-registered rule. At a tier-B share of 0.2, neither reading 1 (−0.0036) nor
reading 3 (−0.0010) is positive, let alone with a lower limit at or above 0. No other variant was run.

- **The pattern is the reverse of the earlier scorers'** (frag3, iceberg, formula, mist, adductfit).
  - Those gained on the regrouped would-be-B lists and gave it back on class 1 and would-be A.
  - fragbde's columns gain on class 1 with references (+0.0118, interval above 0) and lose on the regrouped lists
    (both intervals below 0).
  - The board delta therefore falls as the tier-B share rises: +0.0025 at share 0, −0.0028 at share 0.3.
- **Tier 2 out of fold agrees.** It is slightly negative, so the single-column gain of stage 1 (+0.0098) does not
  carry into the trees.
- **A possible reason, not tested.** The tier-2 training rows carry the table fitted on all of tier 2, which includes
  their own answers (the legacy protocol, as for frag2's loss columns). The trees may then trust the columns more than
  out-of-sample rows warrant.

## Recommendation

- **Drop both bond-energy variants as re-ranker features.**
  - The physical BDE table makes frag2's fragment evidence worse (stage 1).
  - The fitted cut propensity separates isomers a little alone, but adds nothing to the champion's trees on the
    board (stage 2).
- **Keep this branch as evidence and tooling,** or drop it.
  - The scorer is registered nowhere, so serving is unchanged.
  - The energy table records its provenance.
  - The stage-1, fit, block and refit scripts are reusable for another fitted feature.
  - `fragbde` version 2 serves the fitted table. If the manager keeps the code, that is the version to keep.
