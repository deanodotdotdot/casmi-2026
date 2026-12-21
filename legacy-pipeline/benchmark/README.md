# The offline benchmark

Current repository policy is centralized in [POLICY.md](../POLICY.md); this page documents procedures and evidence.

Query sets cut from the cleaned table (`build/clean/combined.parquet`) to look like the hidden test, the three
novelty-class conditions made by hiding, the competition's scorer reproduced exactly, a runner that reports per
class with bootstrap intervals, and five anchor methods. Built 26 October 2026; the definitions are frozen under
`frozen/` and the derived tables are rebuilt under `build/benchmark/` (gitignored). Rebuilt 28 October 2026 after the
cleaned table admitted MoNA MetaboBASE, the Snyder libraries and margheRita (`results/clean/README.md`): the query sets,
the answers' molecules and `exclude_keys.txt` are unchanged (the query and meta tables byte-identical), only the
references grew (67 tier-1 and 135 tier-2 molecules gained reference spectra); the base pool gained the 21 new library
molecules outside COCONUT, and the composition, anchor and slice tables below are regenerated.

Why it exists: a 400-molecule dev set cut from train predicted 0.3–0.55 for the first pipeline and the leaderboard
said 0.219, because train molecules are richly referenced and always in the candidate database. This benchmark
separates the three things the test mixes — molecules with public spectra, molecules in a database without
spectra, molecules in neither — and controls how many references a molecule has.

## Contents

| file | what |
|---|---|
| `build.py` | builds both tiers from the cleaned table; writes the frozen definitions on the first run, re-uses them afterwards |
| `frozen/tier1.json`, `frozen/tier2.json` | the committed definitions: per molecule its metric key, slice, query library, the observation keys of its query spectra, and the references kept under `class1_k1`, `k3`, `k10` (seed 0) |
| `frozen/exclude_keys.txt` | every benchmark molecule's metric key: exclude these from any training split |
| `frozen/alias_keys_t1.json`, `frozen/alias_keys_t2.json`, `frozen/exclude_alias_keys.txt` | the answers' pool aliases per molecule, and all of them in one list (never drawn as a ranker negative) |
| `frozen/final_slice_t1.txt` | the held-out final slice of tier 1 (`rankers/final_slice.py`, seed 0): 488 of the would-be A and B molecules, read only for a candidate final, each read logged; every rankers reading of tier 1 is over the rest, the dev set (`rankers/README.md`, `docs/evaluation/rankers_review.md`) |
| `conditions.py` | `library_mask` (which rows of the cleaned table a method may see: the query spectra and their twins hidden) and `hidden_candidate_keys` per condition (class 3: the molecules and their pool aliases) |
| `peak_hash.py` | the per-row peak-list hash of the cleaned table and the query spectra's twins (`build/benchmark/peak_hash.parquet`, `peak_twins.parquet`), read by `library_mask` |
| `aliases.py` | the answers' pool aliases (`frozen/alias_keys_t{1,2}.json`, `frozen/exclude_alias_keys.txt`), read by `hidden_candidate_keys` and by `ranker/negatives.py` |
| `hygiene.py` | the records of the benchmark-hygiene branch (`results/benchmark/hygiene/`) |
| `scorer.py` | the metric: MRR@25 on the tautomer-canonical InChIKey first block with the heavy-atom rule, the format errors, the diagnostics, bootstrap and paired intervals; metric keys cached in `build/benchmark/key_cache.parquet` |
| `run.py` | score a submission on a tier and condition; compare two; combine class scores under assumed mixes |
| `pool.py` | the candidate pool: COCONUT 2.0 plus the library's molecules, one row per metric key (`build/benchmark/pool.parquet`) |
| `baselines.py` | the anchor methods (`predict/methods.py`: `precursor_count`, `formula_random`, `cosine_library`, `cosine_padded`, `router`) on every tier and condition, run through the same search and ranking code the Kaggle notebook submits; the merge methods (`predict/merge.py`) through its ranker hook; `--check` verifies the fast cosine against the reference implementation (`results/benchmark/similarity_check_t{1,2}.json`) |
| `merge_build_report.py` | the merge methods' end-to-end readings, mixes, paired differences and checks (`results/merge/build.json`) |
| `merge_prior.py` | the documentation prior's λ sweep on the feature tables and `merge_prior`'s end-to-end reading next to S0 (`results/merge/prior.json`) |
| `rerank_features.py` | the re-ranker's feature tables: S4's first 100 candidates per tier, condition and molecule with `predict.rerank.FEATURES` and `is_answer`, made by the method's own code (`build/merge/rerank_t{1,2}.parquet`, `rerank_t1_retier.parquet`; `results/merge/rerank_features.json`) |
| `merge_rerank.py`, `merge_rerank_tables.py` | the tree re-ranker: the fragment check alone, XGBoost chosen by grouped CV on tier 2, its JSON export (`predict/rerank_model.json`), the tier-1 readings, importances, ablations and `merge_rerank`'s end-to-end reading (`results/merge/reranker.json`) |
| `report.py` | the tables of this page |
| `build/benchmark/tier{1,2}_queries.parquet` | the queries in exactly `test.parquet`'s schema (`molecule_id`, `spectrum_id`, peaks, adduct, precursor, energies; tier 1's `instrument_type` is written as `timsTOF`, as in the test) |
| `build/benchmark/tier{1,2}_meta.parquet` | provenance per query spectrum: observation key, source id, library, original instrument string and class, precursor error, peak count |
| `build/benchmark/tier{1,2}_answers.parquet` | one row per molecule: `smiles`, `molecule_key`, formula, exact mass, `slice`, `query_lib`, counts of query and reference spectra, reference libraries and instrument classes, `refs` bucket, `in_coconut`, NP-likeness, `mass_bin`, adducts, ion modes |
| `results/benchmark/<label>_t<tier>_<condition>.scores.json` and `.per_molecule.csv` | every scored run |

```
.venv/bin/python -I benchmark/build.py                 # the query sets (a few minutes)
.venv/bin/python -I benchmark/pool.py                  # the candidate pool (about ten minutes)
.venv/bin/python -I benchmark/baselines.py             # the anchors on every tier and condition
.venv/bin/python -I benchmark/run.py --tier 1 --condition class1 --label mine build/benchmark/submissions/mine_t1_class1.csv
.venv/bin/python -I benchmark/run.py --mix results/benchmark/mine_t1_class{1,2,3}.scores.json
.venv/bin/python -I benchmark/report.py
```

## Recipe

**Tier 1, timsTOF queries** — the test's instrument, in three slices:

- `np`: every `enveda-np-examples` molecule, the organisers' "closest library to the test" (the same Enveda protocol: eV
  energy lists, both polarities, the test adducts).
- `tb`: every TIMS-Bench plant spike-in molecule that the cleaning could label.
- `gnps`: train's gnps timsTOF uploads (the "ToF" rows) of molecules with Ertl NP-likeness above 0 and at most
  16 query spectra. They are what gives the benchmark molecules with few or no other references; their energies
  are unknown and most are drug-like rather than natural products, so the `np` slice is reported on its own as the
  closest proxy and `gnps` as the larger, sparser one.

**Tier 2, off-instrument queries** — for tuning with more molecules: COCONUT molecules with public spectra in at
least two libraries, excluding the Enveda sources and the tier-1 molecules. The query library is the one with the
most test-adduct Orbitrap or QTOF spectra of the molecule; up to 8 of its spectra are the queries (taken round-robin
over adducts); the other libraries' spectra are the class-1 references, so class 1 is always a cross-library and
usually a cross-instrument search. 3,000 molecules are drawn per mass bin to the `np` slice's mass shape with its
median moved to the test's 348 Da, then every molecule whose query library has `[M+Cl]-` spectra (up to 150) or
`[M-H2O-H]-` spectra (up to 100) is added, since tier 1 has neither adduct.

Both tiers: queries carry the ten test adducts only; molecules are 157–1,159 Da; molecule and spectrum ids are
hashes of the metric key and the observation key.

**Conditions** (`conditions.py`), applied to all of a tier's molecules at once:

| condition | hidden from the library | hidden from the candidate pool |
|---|---|---|
| `class1` | the query spectra | nothing |
| `class1_k1`, `_k3`, `_k10` | the query spectra and every reference of the molecule beyond a frozen 1, 3 or 10 | nothing |
| `class2` | every spectrum of the molecule | nothing |
| `class3` | every spectrum of the molecule | the molecule |

Under every condition the query spectra's **twins** are hidden too: rows of the same molecule that are a query spectrum
under another observation key (the same peak list written to 4 decimals, or the same peak count with every m/z and
intensity within 1e-4; `peak_hash.py`, cached in `build/benchmark/peak_hash.parquet` and `peak_twins.parquet`). The
cleaned table's deduplication left 220 of them on tier 2 (220 query spectra of 166 molecules) and none on tier 1; a `k`
condition hides a twin even when it is a kept reference (`results/benchmark/hygiene/README.md`, F2, since 2 November
2026). Class 3 also hides the answers' **aliases**, the pool rows of the answer's metric key under another InChIKey
block (`aliases.py`, `frozen/alias_keys_t{1,2}.json`; F1).

`enveda-180` counts as a public library: a molecule's enveda-180 spectra are references in class 1 (none of the
tier-1 molecules occur in it; the rule matters for tier 2 and for training splits). Class 2 is meaningful for the
molecules in COCONUT (the `in_coconut` column); the others are class 3 by nature once their spectra are hidden.

**The scorer** follows the organisers' rules as `README.md` records them. The paired bootstrap over molecules is what
makes two methods comparable: with 282 molecules in `np` + `tb` the MRR interval is about ±0.05, with the whole of tier
1 about ±0.02.

## Composition (`report.py`)

| | tier 1 (timsTOF) | tier 2 (off-instrument) |
|---|---|---|
| molecules | 2,634 | 3,172 |
| query spectra | 6,913 | 19,614 |
| spectra per molecule (median / p90 / max) | 2 / 6 / 16 | 8 / 8 / 8 |
| molecules with several adducts | 604 | 1,953 |
| energies known | 17% | 83% |
| slices | gnps 2,365, np 245, tb 24 | tier2 3,172 |
| query libraries | gnps 2,365, enveda-np-examples 245, tims_bench:plant_spikein_lib 24 | pluskal_ms2 821, mona 615, gnps 492, massbank 430, riken 339, multims2 272 |
| reference spectra per molecule (none / 1-5 / 6-50 / >50) | 1,190 / 639 / 411 / 394 | 0 / 1,051 / 1,617 / 504 |
| reference spectra per molecule (p10 / median / p90) | 0 / 1 / 87 | 2 / 11 / 72 |
| in COCONUT | 912 | 3,172 |
| exact mass (min / p10 / median / p90 / max) | 158.1 / 283.2 / 432.3 / 556.3 / 1108.6 | 157.1 / 210.1 / 350.2 / 604.3 / 1153.7 |
| mass bins (<348 / >=348) | 747 / 1,887 | 1,553 / 1,619 |
| NP-likeness, median | 1.23 |  |
| query spectra by adduct | [M+H]+ 5,270, [M+Na]+ 873, [M-H]- 280, [M-H2O+H]+ 170, [M+NH4]+ 126, [M+CH2O2-H]- 105, [M+K]+ 61, [M-2H2O+H]+ 20, [M+Cl]- 7, [M-H2O-H]- 1 | [M+H]+ 9,211, [M-H]- 4,609, [M+Na]+ 1,972, [M+NH4]+ 1,095, [M+CH2O2-H]- 907, [M+K]+ 671, [M+Cl]- 597, [M-H2O+H]+ 464, [M-2H2O+H]+ 48, [M-H2O-H]- 40 |
| query spectra by instrument class | timsTOF 6,913 | Orbitrap 12,739, QTOF 6,875 |

## Anchor methods, tier 1 (MRR@25 with 95 % bootstrap interval)

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 |
|---|---|---|---|---|---|---|
| cosine_library | 0.484 [0.466, 0.503] | 0.309 [0.293, 0.328] | 0.416 [0.397, 0.435] | 0.460 [0.441, 0.479] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| cosine_padded | 0.539 [0.521, 0.557] | 0.376 [0.360, 0.395] | 0.473 [0.456, 0.491] | 0.516 [0.498, 0.533] | 0.099 [0.092, 0.107] | 0.000 [0.000, 0.000] |
| formula_random | 0.178 [0.168, 0.189] | 0.178 [0.168, 0.189] | 0.178 [0.168, 0.189] | 0.178 [0.168, 0.189] | 0.178 [0.168, 0.189] | 0.000 [0.000, 0.000] |
| precursor_count | 0.276 [0.261, 0.291] | 0.074 [0.067, 0.082] | 0.125 [0.115, 0.135] | 0.177 [0.165, 0.188] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| router | 0.542 [0.525, 0.559] | 0.371 [0.355, 0.389] | 0.457 [0.441, 0.475] | 0.514 [0.497, 0.532] | 0.168 [0.158, 0.179] | 0.000 [0.000, 0.000] |
| merge@poolAB | 0.632 [0.616, 0.649] | 0.568 [0.552, 0.585] | 0.592 [0.576, 0.609] | 0.614 [0.598, 0.630] | 0.512 [0.496, 0.528] | 0.006 [0.004, 0.009] |
| merge_prior@poolAB | 0.670 [0.655, 0.686] | 0.636 [0.621, 0.651] | 0.646 [0.631, 0.662] | 0.660 [0.645, 0.676] | 0.597 [0.582, 0.613] | 0.009 [0.006, 0.012] |
| merge_rerank@poolAB | 0.659 [0.642, 0.675] | 0.644 [0.628, 0.661] | 0.638 [0.622, 0.654] | 0.647 [0.631, 0.663] | 0.648 [0.632, 0.665] | 0.000 [0.000, 0.000] |
| merge_tierA@poolA | 0.646 [0.630, 0.662] | 0.581 [0.565, 0.598] | 0.606 [0.590, 0.622] | 0.627 [0.612, 0.644] | 0.524 [0.508, 0.539] | 0.005 [0.003, 0.007] |
| merge_nolib@poolAB | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.006 [0.004, 0.009] |
| merge_random@poolA | 0.481 [0.464, 0.498] | 0.325 [0.309, 0.340] | 0.398 [0.381, 0.414] | 0.450 [0.434, 0.468] | 0.145 [0.136, 0.156] | 0.002 [0.001, 0.003] |

## Anchor methods, tier 2 (MRR@25 with 95 % bootstrap interval)

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 |
|---|---|---|---|---|---|---|
| cosine_library | 0.861 [0.851, 0.871] | 0.587 [0.572, 0.602] | 0.767 [0.754, 0.779] | 0.835 [0.824, 0.845] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| cosine_padded | 0.867 [0.857, 0.877] | 0.607 [0.593, 0.621] | 0.774 [0.762, 0.786] | 0.841 [0.830, 0.851] | 0.098 [0.092, 0.105] | 0.000 [0.000, 0.000] |
| formula_random | 0.179 [0.169, 0.190] | 0.179 [0.169, 0.190] | 0.179 [0.169, 0.190] | 0.179 [0.169, 0.190] | 0.179 [0.169, 0.190] | 0.000 [0.000, 0.000] |
| precursor_count | 0.509 [0.494, 0.522] | 0.183 [0.173, 0.193] | 0.300 [0.288, 0.312] | 0.418 [0.405, 0.430] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| router | 0.857 [0.846, 0.866] | 0.572 [0.556, 0.587] | 0.752 [0.739, 0.765] | 0.828 [0.816, 0.838] | 0.144 [0.135, 0.154] | 0.000 [0.000, 0.000] |
| merge@poolAB | 0.858 [0.848, 0.869] | 0.656 [0.642, 0.670] | 0.716 [0.702, 0.730] | 0.779 [0.766, 0.792] | 0.510 [0.496, 0.524] | 0.007 [0.005, 0.010] |
| merge_prior@poolAB | 0.880 [0.871, 0.890] | 0.728 [0.715, 0.743] | 0.770 [0.757, 0.782] | 0.823 [0.812, 0.835] | 0.607 [0.593, 0.622] | 0.009 [0.006, 0.012] |
| merge_rerank@poolAB | 0.890 [0.881, 0.899] | 0.767 [0.755, 0.779] | 0.800 [0.789, 0.811] | 0.848 [0.838, 0.858] | 0.746 [0.733, 0.759] | 0.000 [0.000, 0.000] |
| merge_tierA@poolA | 0.862 [0.852, 0.873] | 0.663 [0.649, 0.677] | 0.724 [0.711, 0.738] | 0.786 [0.774, 0.799] | 0.514 [0.501, 0.528] | 0.007 [0.004, 0.009] |
| merge_nolib@poolAB | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.008 [0.005, 0.010] |
| merge_random@poolA | 0.808 [0.795, 0.820] | 0.424 [0.408, 0.439] | 0.567 [0.551, 0.583] | 0.701 [0.687, 0.715] | 0.120 [0.112, 0.128] | 0.002 [0.001, 0.004] |

The five anchors' tier-2 class-1 columns are read under the twin rule (2 November 2026); the `merge*` rows' tier-2
class-1 columns predate it (`results/benchmark/hygiene/README.md`, F2: S4 read from the rebuilt tier-2 table gives
class 1 0.8757 against the 0.8802 of `merge_prior@poolAB` above, `results/merge/rerank_features.json`, `s4_check`).

The `merge*` rows are the merge method (`predict/merge.py`, `docs/merges/merge_build.md`) and its three variants, the four
submissions of 29 October 2026: `merge` (S0: the library's hits with a mean cosine of at least 0.7, then the ranker's
5 ppm window over tiers A and B with tier B behind the prior 0.6, then the other hits, a 10 ppm fill), `merge_tierA`
(S1: tier A only), `merge_nolib` (S3: no library) and `merge_random` (S2: tier A, the window in a seeded random order);
and `merge_prior` (S4, 30 October 2026, `docs/merges/merge_prior.md`): S0 with the window, tier A within 10 ppm and tier B
within 5 ppm, ordered by z(score) + 0.15 · pop, a documentation prior from the pool's PubMed and patent counts; and
`merge_rerank` (S5, 30 October 2026, `docs/merges/merge_reranker.md`): S4's first 100 candidates re-ordered by XGBoost trees
(`predict/rerank_model.json`, trained on tier 2, so its tier-2 row is in sample) over features without library
membership, a fragmentation check among them.
They run through `baselines.py`'s ranker hook on `build/pool/pool.parquet` (`@poolAB` or `@poolA`, the tiers the method
proposes from). S5's class 3 reads 0.000 on both tiers since 2 November 2026, when class 3 began hiding the answers'
pool aliases (`results/benchmark/hygiene/README.md`, F1: every one of its 63 and 89 class-3 hits before was an alias);
the other `merge*` rows' class 3 predate that and are not exactly 0 because the PubChem-keyed pool holds tautomers of
some answers under other keys. S5's class-1 and class-2 columns predate the one-guess-per-metric-key rule of its
re-ranked lists (F1 c; on the tables it moves them by +0.00002 to +0.0004, `results/benchmark/hygiene/f1_dedup.json`). The mixes, slices, paired differences and checks are in `results/merge/README.md`, "The method end to end"
(S4's in its subsection "S4 `merge_prior` end to end", and the choice of its λ in "The documentation prior"; S5's in
"S5 `merge_rerank` end to end", its model in "The tree re-ranker and the fragmentation feature").

## Slices of the cosine anchor

`cosine_library`, tier 1, class1: MRR 0.484, hit@1 0.465, hit@25 0.513, formula of the top guess right 0.711

- by slice: gnps (n=2365) 0.434; np (n=245) 0.927; tb (n=24) 0.881
- by mass_bin: <348 (n=747) 0.662; >=348 (n=1887) 0.413
- by in_coconut: False (n=1722) 0.302; True (n=912) 0.826
- by refs: 0 (n=1190) 0.000; 1-5 (n=639) 0.855; 6-50 (n=411) 0.900; >50 (n=394) 0.908
- by ion_modes: negative (n=18) 0.833; negative+positive (n=133) 0.933; positive (n=2483) 0.457

`cosine_padded`, tier 1, class2: MRR 0.099, hit@1 0.027, hit@25 0.489, formula of the top guess right 0.567

- by slice: gnps (n=2365) 0.103; np (n=245) 0.065; tb (n=24) 0.055
- by mass_bin: <348 (n=747) 0.037; >=348 (n=1887) 0.124
- by in_coconut: False (n=1722) 0.115; True (n=912) 0.069
- by refs: 0 (n=1190) 0.116; 1-5 (n=639) 0.105; 6-50 (n=411) 0.083; >50 (n=394) 0.056
- by ion_modes: negative (n=18) 0.128; negative+positive (n=133) 0.060; positive (n=2483) 0.101

`cosine_library`, tier 2, class1: MRR 0.861, hit@1 0.816, hit@25 0.935, formula of the top guess right 0.953

- by slice: tier2 (n=3172) 0.861
- by mass_bin: <348 (n=1553) 0.843; >=348 (n=1619) 0.879
- by in_coconut: True (n=3172) 0.861
- by refs: 1-5 (n=1051) 0.723; 6-50 (n=1617) 0.919; >50 (n=504) 0.967
- by ion_modes: negative (n=368) 0.617; negative+positive (n=1458) 0.922; positive (n=1346) 0.863

`cosine_padded`, tier 2, class2: MRR 0.098, hit@1 0.034, hit@25 0.439, formula of the top guess right 0.678

- by slice: tier2 (n=3172) 0.098
- by mass_bin: <348 (n=1553) 0.077; >=348 (n=1619) 0.119
- by in_coconut: True (n=3172) 0.098
- by refs: 1-5 (n=1051) 0.094; 6-50 (n=1617) 0.102; >50 (n=504) 0.095
- by ion_modes: negative (n=368) 0.106; negative+positive (n=1458) 0.104; positive (n=1346) 0.090

## Reading the anchors

The cosine anchor is the exact tolerance-matched cosine (peaks within 0.01 Da, each used once, strongest products
first, square-root intensities, all cleaned peaks). It is computed fast by using a sparse product over 0.001 Da bins
as an upper bound (it sums over a superset of the matchable pairs), skipping the rows of a query's 10 ppm window whose
bound is below 0.05, and running the exact greedy matching on the rest with a vectorised pair search. `--check`
compares it with the plain per-pair implementation on 3,000 random query-window pairs per tier: 99.7 % (tier 1)
and 99.9 % (tier 2) of pairs agree to floating-point precision; the rest differ by the greedy's tie order among equal
products (largest difference 0.066 on tier 1, 0.013 on tier 2). A plain 0.01 Da binning was tried first and rejected:
it changes the measure (bin edges split real matches, and a box-kernel variant double-counts peaks in dense spectra,
up to cosines above 1).

- `precursor_count` and `cosine_library` see only the library, so they score zero on class 2 and class 3 by
  construction, and also on the 1,190 tier-1 molecules that have no reference at all (the `refs = 0` bucket, all
  from the `gnps` slice): those are class 2 or 3 in disguise, so class 1 is best read over the molecules with at
  least one reference. On tier 1 the cosine search then scores about 0.88, and the `np` slice — richly referenced
  natural products queried on the test instrument — 0.927 with hit@25 0.992: plain cosine search finds well-known
  molecules across instruments.
- Scarcity is the real cost. With one reference per molecule (`class1_k1`) the `np` slice falls to 0.457, and the
  richly referenced molecules fall *below* the sparse ones (`>50` references 0.398, `1-5` references 0.691): the one
  kept reference of a rich molecule is a random acquisition on another instrument, adduct or energy, while a sparse
  molecule's few references tend to be the same conditions. That gap is instrument and condition transfer in
  miniature, and it is what the `k` conditions are for.
- `precursor_count`'s tie-break (how many reference spectra a molecule has) counts only the rows the condition leaves
  visible since 2 November 2026 (`predict.methods.reference_counts(lib, visible)`; `results/benchmark/hygiene/README.md`,
  F6). Before, it counted the whole library, the query spectra and the hidden references included, so the answer, a
  richly referenced molecule, won ties it should not have seen: tier 1 `class1_k1` read 0.156, now 0.074; tier 2 0.304,
  now 0.186 (0.183 with the twin rule; the old score files are listed in the record). The other anchors never read the counts.
- `formula_random` sees only the candidate pool: its class-2 number (0.178 on tier 1, hit@25 0.609) is what the
  formula alone buys — the 5 ppm pool holds the answer for 61 % of molecules, in random order — and its class-3
  number is zero.
- `cosine_padded` is the first pipeline's shape (library first, then the mass window). On class 1 it is the library
  search plus a fill (0.539); on class 2 it scores *less* than `formula_random` alone (0.099 against 0.178): the
  library's hits for a hidden molecule are wrong molecules and they occupy the top slots. That is the first
  pipeline's failure mode in one number and the case for calibrated confidence before merging.
- `router` is the cheapest such confidence: `cosine_padded` when the best cosine reaches 0.7, otherwise the formula
  window first and the cosine candidates after it. It keeps class 1 (0.542 on tier 1 against `cosine_padded`'s 0.539;
  0.857 against 0.867 on tier 2) and recovers most of the formula's class-2 score (0.168 against 0.099 on tier 1,
  0.144 against 0.098 on tier 2). The remaining gap to `formula_random` on class 2 is the hidden molecules whose
  wrong library hit scores above 0.7. The two methods were submitted to Kaggle (built on the 26 October table, when
  these numbers were 0.104 and 0.171 on tier 1) as the first probes of the real test (`results/kaggle/README.md`):
  they differ only on molecules whose best hit is below 0.7, so the difference of their leaderboard scores says how
  many of those the hidden test has. The public scores were 0.169
  (`cosine_padded`) and 0.160 (`router`): about one test molecule in six is found by the library at all, and the
  formula window over this pool adds nothing measurable, so the hidden molecules are mostly outside COCONUT plus
  the library. The reading is in `results/kaggle/README.md`.
- Tier 2's class 1 is much easier (cosine 0.861; 0.871 before the twin rule of 2 November hid 220 copies of its query
  spectra): off-instrument queries whose references include same-instrument and near-duplicate acquisitions in other
  libraries. Use tier 2 for tuning and the `k` conditions; let tier 1's
  `np` slice and `class1_k1` be the claims.
- Runtime: about 25 seconds per condition on tier 2 and less on tier 1, the matching loop compiled with numba. The
  first runs took 8 to 18 minutes per condition because `library_mask` rebuilt the set of query keys once per row of
  the library; that was a bug in the harness, not a property of the matching, and the scores were unaffected.

## The pool's tiers

The anchors above use the benchmark's own pool (`pool.py`: COCONUT plus the library's molecules). The candidate pool
of `pool/` adds PubChem in two tiers, and `baselines.py --pool build/pool/pool.parquet --pool-tiers A --label-suffix
@poolA` runs the same anchors on it; the scores sit next to the base ones in `results/pool/README.md`, with the
coverage of each tier-1 slice per tier and the crowding of a 5 ppm window. In short: tier A reaches nearly all the
Enveda examples through PubChem's biology links, costs a random order about 0.04 to 0.06 on class 2, and the gnps
slice turns out to be largely outside PubChem and COCONUT both, which makes it the benchmark's proxy for class 3.

**What the class-3 proxy is** (4 November 2026, `results/rankers/class3pool/README.md`): the gnps slice's would-be-3
molecules (in neither PubChem nor COCONUT; 1,010, all in the dev set) are the products of the multiplex
reverse-metabolomics synthesis program (the GNPS multiplex synthesis libraries, `other_data.md` 5.4) measured on
timsTOF in train's gnps uploads. The program's own Orbitrap libraries (the FILTERED partitions) hold 690 of them
(68.3 %) by metric key, mostly bile-acid esters and amides with non-standard partners, and the other 320 are the same
chemistry; they hold none of CASMI 2022's 392 new molecules. A class-3 reading of these molecules (the would-be-3
group, and their share of any class-3 reading over the gnps slice or the dev set) therefore measures that one
combinatorial chemistry and its isomers, not the hidden test's class 3 in general; only the board can say how much of
the test resembles it.

## Differences from the hidden test, to keep in mind

- Chemistry: the `np` and `tb` molecules are well-known natural products; the `gnps` slice is NP-like by a score,
  not by origin; tier 2 is COCONUT membership. None of them is the organisers' "natural product analogs and synthetic
  molecules that might plausibly occur in nature".
- The `gnps` and `tb` queries carry no collision energy; the test always does.
- Tier 1 has no `[M+Cl]-` or `[M-H2O-H]-` query spectra; tier 2 does, off-instrument.
- Tier 2's queries are Orbitrap and QTOF spectra, so its class-1 condition measures library search across
  libraries and instruments in the reverse direction from the test (off-instrument query, mixed library).
- Every benchmark molecule is in the cleaned table by construction; the test's class-3 molecules are in nothing.
