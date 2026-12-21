# isdb: ISDB's simulated spectra as evidence for candidates without a measured spectrum (4 November 2026)

Branch `rankers-isdb`, from `main` at `3bdb9ba`. Item 2 of the plan: a precomputed simulated reference library as evidence
for the candidates that have no measured spectrum, starting with ISDB, the In Silico Spectral Database of natural products
(CFM-ID 4.4.7 predictions for the LOTUS natural products; Zenodo 14887271, CC BY 4.0; the host allows CFM-ID 4 and spectra
generated with it, `other_data.md` section 3). The scorer is `predict/scorers/isdb.py`, the scripts `rankers/isdb/`, the
tests `tests/test_isdb.py`, the large outputs `build/rankers/isdb/`, the records this directory.

**In short** (written after the reads; every number below names its file). ISDB's LOTUS energy-summed files give a CFM-ID 4
prediction for 150,117 of the pool's 1,140,414 tier-A rows (13.2 %) and 44 tier-B rows; 34 % of the dev set's would-be-A
answers, 45 % of tier 2's and 67 % of CASMI's new would-be-A molecules have one, and 1 of the 424 would-be-B answers of the
dev set and CASMI. Where
both the answer and its rivals have a prediction, the cosine separates them well (the answer's AUC against its list's valued
rivals 0.78 on tier 2, 0.82 on the dev set's would-be A), but the column's presence also marks LOTUS membership (AUC 0.674 on
tier 2's plain rows, 0.542 among tier-A rows alone), and the scorer's tier-B rule only cleans the regrouped tables. Stacked on
the current recipe P, **the candidate is not adopted**: expected board delta +0.0021 [-0.0024, +0.0070] at p2B 0.2 (would-be
A +0.0053, class 1 -0.0028); tier 2 out of fold flat (+0.0004). CASMI 2022's 392 new molecules read +0.0030 [-0.0115,
+0.0158] against P's served read (would-be A +0.0116 [-0.0089, +0.0328]): **unresolved** by the rule's naming. Nothing is
registered; the export stays in `build/rankers/isdb/models/`. The evidence is real but rare at the lists' scale (4.3 % of
tier 1's rows valued): the trees give its seven columns 1.9 % of their gain.

## The source

`data/isdb/` (`scripts/download_raw.py --only isdb`, `data/isdb/SOURCE.md`): ISDB version 5.0.0, Zenodo record 14887271
(P.-M. Allard, J. Bisson, A. Rutz; CC BY 4.0), the two LOTUS energy-summed MGFs, fetched on 4 November 2026 with aria2c
(8 connections) and verified against the record's md5:

| file | bytes | records | provider md5 |
|---|---|---|---|
| `isdb_lotus_pos_energySum.mgf` ([M+H]+) | 939,416,359 | 149,176 | `c025e3365ca913b46ec4f6637d381911` |
| `isdb_lotus_neg_energySum.mgf` ([M-H]-) | 724,305,972 | 148,908 | `030bafb2b7b17b4ce49aa4d6ed9d2ef3` |

Each record is one structure's CFM-ID 4.4.7 prediction summed over 10, 20 and 40 eV (the record's description of
`energySum`), with its SMILES, InChI, InChIKey and formula; peaks are float32 values in m/z order, the precursor ion
included. The record's Wikidata files (energySum 4.4 and 3.4 GB, about a million structures) and its per-energy files
were not taken.

**The LOTUS file is a subset of LOTUS, and the two polarities differ.** Each file holds about 149,000 structures, not the
1,002,894 `other_data.md` section 5.9 quotes (that is the Wikidata file). Of fourteen well-known natural products
(`coverage.json`, `spot_checks`: by the records' InChIKey first block, before any filter), the positive file lacks
quercetin, kaempferol, luteolin, apigenin, naringenin and chlorogenic acid (it has 37 other C15H10O7 structures), which
the negative file has; the negative file lacks berberine (a quaternary cation, no [M-H]-); caffeine, nicotine, morphine,
rutin, artemisinin, paclitaxel and camptothecin are in both. Why the positive file lacks those flavonoids is not
documented on the record.

## The index (`rankers/isdb/build_index.py`; `index.json`, a copy of the shipped manifest)

| stage | what | seconds | peak resident |
|---|---|---|---|
| `parse` | both MGFs through `clean.readers.iter_mgf`, in 32 MB chunks cut after an END IONS line; one row per record (`build/rankers/isdb/parsed_{pos,neg}.parquet`) | 34 | 1.8 GB |
| `keys` | the metric key (`benchmark.scorer.key_and_composition`) of the 150,455 distinct (SMILES, InChI) pairs, 6 processes: all keyed from the SMILES, none needed the InChI; 148,935 distinct keys | 607 | 0.4 GB parent; six workers of 0.3 to 0.4 GB each (a ps snapshot, not logged) |
| `tiera` | the metric key of every tier-A pool row's SMILES (1,140,414): 810,471 from the benchmark's key cache (`build/benchmark/key_cache.parquet`, read only; 2,000 seeded cached values recomputed, 0 disagree), 329,943 computed on 6 processes; 6 rows have no key; 1,122,334 rows' metric key equals their pool key | 308 | 7.4 GB parent; with six workers of the `keys` stage's size, about 9.5 GB in all, over the 8 GB bound for light work (below) |
| `dataset` | the shipped index, the tier-A map, the manifest | 5 | 2.4 GB |

Times and peaks from `/usr/bin/time -l` (`logs/`, copies of `build/rankers/isdb/logs/`). **The `tiera` stage went over the 8 GB bound** the brief set for light work: its parent reads the benchmark's key cache and streams the 93 M-row pool through pyarrow, whose memory pool keeps what it took (7.4 GB), and its six keying workers ran beside it; a rerun should read the pool's tier column per row group first. Every other stage stayed under 2.5 GB.

- **Dropped**: the one-peak predictions, CFM-ID's failures (a single peak at the precursor): 34 positive, 106 negative.
  No record lacked a key; every record's adduct is its file's.
- **One prediction per (metric key, polarity)**: 1,402 positive and 1,408 negative keys have several records (tautomers,
  stereoisomers and salts keyed alike; 1,389 and 1,401 of them with different peaks); the record with the smallest
  InChIKey is kept. The metric key differs from the record's own InChIKey first block for 17,497 of the 149,176
  positive records (12 %, `per_polarity`; RDKit's canonical tautomer moves many natural products' keys), which is why the index is keyed
  by the metric key and the pool rows are mapped through their own.
- **The index**: 148,891 metric keys, 147,648 with a positive and 147,298 with a negative prediction (146,055 both).
- **The tier-A map**: 150,117 tier-A rows (13.2 % of the pool's 1,140,414) have a prediction, 148,860 a positive and
  148,543 a negative one; 148,719 of the index's keys sit on a tier-A row, 15 only on a tier-B row (by pool key) and 157
  on no pool row. By pool key, 44 of the 91,863,037 tier-B rows match an entry (`coverage.json`, `pool`).
- **The shipped dataset** `mass-spec-isdb` (`build/rankers/isdb/kaggle_dataset/`; not uploaded): only the predictions of
  keys a tier-A row maps to (294,645 rows, 39,307,971 peaks), **242.6 MB** in all:

| file | bytes | md5 |
|---|---|---|
| `isdb_spectra.parquet` (metric_key, polarity, source InChIKey, precursor m/z, mz and intensity as float32 lists) | 239,836,639 | `b63cf19e91c592f001f976a10b29c335` |
| `isdb_tierA.parquet` (candidate_key -> metric_key) | 2,730,696 | `9d10a347e13f2165dbfe76f84b908b18` |
| `README.md` (the attribution CC BY 4.0 asks for, and what was changed) | 889 | `b0ad5bd58bb16e25607f761c28e083f4` |
| `dataset-metadata.json` | 117 | `5db3bbceaf07394e79860252d344000a` |

## Coverage (`coverage.json` and `coverage.md`, `rankers/isdb/coverage.py`)

By the metric key of the answer's SMILES (equal to the answers tables' `molecule_key` for every answer), "on a tier-A
row" meaning the scorer can value it:

| set | n | with a prediction (either polarity) | positive | negative | on a tier-A row |
|---|---|---|---|---|---|
| tier 1 dev (the final slice excluded), all | 2,146 | 309 (14.4 %) | 258 | 309 | 309 |
| tier 1 dev, would-be A | 894 | 308 (34.4 %) | 257 | 308 | 308 |
| tier 1 dev, would-be B | 242 | 1 (0.4 %) | 1 | 1 | 1 |
| tier 1 dev, would-be 3 | 1,010 | 0 | 0 | 0 | 0 |
| tier 1 dev, slice np / tb / gnps | 171 / 17 / 1,958 | 139 (81.3 %) / 17 (100 %) / 153 (7.8 %) | | | |
| tier 2 (all would-be A) | 3,172 | 1,439 (45.4 %) | 1,342 | 1,426 | 1,439 |
| CASMI 2022 new molecules, all | 392 | 135 (34.4 %) | 134 | 135 | 135 |
| CASMI 2022 new, would-be A | 202 | 135 (66.8 %) | 134 | 135 | 135 |
| CASMI 2022 new, would-be B | 182 | 0 | 0 | 0 | 0 |
| CASMI 2022 new, would-be 3 | 8 | 0 | 0 | 0 | 0 |
| CASMI 2022 new, AnalytiCon / eMolecules | 363 / 29 | 135 (37.2 %) / 0 | | | |

ISDB reaches only answers that are tier-A natural products, by construction: no would-be-B or would-be-3 answer of
any set has a prediction (one tier-1 would-be-B answer does), so on the test it can only inform class 2's tier-A
half, and class 1 where the answer is a LOTUS compound.

## The scorer (`predict/scorers/isdb.py`, version 1)

- **Lookup without RDKit.** The candidate's key goes through the shipped tier-A map to its metric key, then to the
  prediction of the spectrum's polarity, so the kernel parses no SMILES to find a spectrum (the composition for `_frank`
  is parsed only for the valued rows, cached per SMILES).
- **Which rows**: every row the list holds as tier A whose key the map holds; **NaN in every column for a row the list
  holds as tier B** (and for an unknown tier); a list without tiers is refused, as poolprior refuses it.
- **Which spectra and how they are compared**: the rules' "Choices fixed before any read" below (GLACIER's cosine and
  cuts; [M+H]+ and its three proxies against the [M+H]+ prediction, the four negative adducts against the [M-H]-
  prediction; [M+Na]+ and [M+K]+ nothing).
- **Caching**: the per-spectrum cosines per (molecule's spectra, metric key), so that the five benchmark conditions
  share them; values never depend on the keys' order (`tests/test_isdb.py::test_order_invariance`).
- **Smoke run** (`run.sh smoke`: `rankers/score.py --scorer isdb --tier 1 --top 300 --limit 50`; 74,785 rows of 50
  molecules in about a second): 7.4 % of rows valued, the mean cosine's median 0.15 (max 0.52), 3.4 spectra compared
  per valued row on average (`build/rankers/isdb/scores_t1_top300_limit50.json`; no label read). `_frank` is close to
  `_rank` because a 5 ppm window's candidates are mostly isomers of one composition.

## The membership trap (`coverage.json`, `membership`)

ISDB covers LOTUS natural products, which are tier-A pool rows by construction (150,117 tier-A rows, 44 tier-B rows by
key), so "has an ISDB spectrum" is a database-membership signal of the kind that sank the pool-evidence columns
(`results/rankers/poolprior/README.md`: tier 2's answers are 94 % COCONUT). Two halves:

- **The regrouped tables**, where the retiered answer is a library natural product held as tier B: by key it would still
  carry its prediction. The scorer's rule (NaN for a row held as tier B) removes that: on tier 2's regrouped lists
  (`rerank_t2_retier_resample_top300`, class 2), the answer rows with a value fall from 40.7 % (by key) to 0.4 % under
  the rule, and the AUC of "has a value" for "is the answer" from 0.662 to 0.461 (decoys 8.3 %). `tests/test_isdb.py::
  test_tier_b_rows_get_nan` proves a retiered row gets NaN in every column and does not count among the list's valued
  rows.
- **The plain rows, which the rule cannot clean.** On tier 2's plain rows (`rerank_t2_top300`, class 2, 927,982 rows of
  3,063 lists with the answer), 42.8 % of answer rows have a prediction against 8.1 % of decoys: **AUC 0.674** pooled,
  0.677 as the mean within-list AUC. Most of that is the tier itself (tier-B rows never have one, and the trees already
  see `tier_b`); **among tier-A rows alone it is 45.2 % against 36.7 %, AUC 0.542**: a value's mere presence still marks
  LOTUS membership within tier A, which the trees can learn from tier 2's COCONUT answers. On tier 1's dev set (a
  table statistic, no model read, as poolprior's flag rates), the same within-tier-A rates are 35.5 % against 31.8 % on
  would-be A (AUC 0.519) and **0.4 % against 19.1 % on would-be B** (AUC 0.407: there the would-be-B answers are tier-A
  library rows without a LOTUS prediction, among tier-A decoys that have one). So the lean the trees can learn from tier 2
  is weak on would-be A and points the wrong way on would-be B's plain rows; the stacked read below measures what it
  costs. Only a simulated spectrum for every candidate (phase 3) removes the presence signal altogether.

## Leakage

CFM-ID 4 (Wang et al. 2021, Anal. Chem., doi 10.1021/acs.analchem.1c01465) was fitted on METLIN's measured spectra,
which may include spectra of benchmark molecules (tier 1's and tier 2's answers are library molecules with public
spectra; many are commercial standards METLIN also holds). It is a small parametric model of fragmentation (learned
transition probabilities between enumerated fragments), not a memoriser, so a molecule it was fitted on may be predicted
better but its measured spectrum is not stored or reproduced. No
METLIN list is available to remove them (METLIN is closed and banned here), so the benchmark readings carry that
possible flattery. **CASMI 2022's 392 new molecules are the honest reading**: outside our cleaned table (391 outside
MassSpecGym too), their challenge spectra were not public before 2022, after CFM-ID 4's fit; whether METLIN held other
spectra of some of them cannot be checked here.

## The rules (written and committed before any score table, report or stacked read)

### What is read, and in which order

1. **The standard report** (`rankers/report.py --scorer isdb --primary isdb_cos --keep-ids build/rankers/regroup/dev_all.txt
   --top 300 --label top300_dev`; `sh build/rankers/isdb/run.sh report`): each column alone orders S4's first 300 over the dev
   set (tier 1 without the final slice `benchmark/frozen/final_slice_t1.txt`, md5 `17a8b76f9649527754297aaee448260f`, never
   read; no `--final`). Information only: it decides nothing.
2. **One stacked run** of the current recipe P (`combined3_regroup_top300_poolstruct`: scorers frag2 glacier analogue
   poolstruct, registered as `merge_rerank_combined3_regroup_top300_poolstruct`, model md5 `e6096eb05176ecee6cea62aab70e0080`)
   with isdb's seven columns appended, label `combined3_regroup_top300_poolstruct_isdb` (the candidate C):
   ```
   rankers/stack.py --scorers frag2 glacier analogue poolstruct isdb --keep-ids build/rankers/regroup/dev_glacier_clean.txt \
       --top 300 --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 \
       --label combined3_regroup_top300_poolstruct_isdb --export --oof-dir build/rankers/isdb
   ```
   (`sh build/rankers/isdb/run.sh stack`; the export is moved to `build/rankers/isdb/models/`, so that nothing ships in
   `code.zip` unless registered). One run, nothing tuned on a read.
3. **The read** (`rankers/scope.py compare --pair C 300 P 300 --model C=build/rankers/isdb/models/... --oof C=... --oof P=...
   --no-rule --name compare_p --out-dir results/rankers/isdb`; `run.sh compare verdict`): C against P's exported model over
   the GLACIER-clean dev molecules (`build/rankers/regroup/dev_glacier_clean.txt`, the final slice excluded): class 1 (refs
   >= 1), would-be A, would-be B, the regrouped tables kept and resampled, the expected board delta at p2B 0, 0.1, 0.2 and 0.3
   (p1 0.19, p2A 0.28, the regrouped term the mean of the kept and the resampled tables' differences, joint bootstrap), and
   tier 2 out of fold paired through the runs' `oof_<label>.parquet`. The rule is applied by `rankers/frag3/verdict.py`
   (`verdict.json`):

   **C is adopted if its expected board delta against P at a tier-B share of 0.2 is above zero with its 95 % interval above
   zero, and its would-be-A and class-1 (refs >= 1) differences against P are both >= -0.03.**

4. **The CASMI 2022 read**, once, whatever the dev verdict (it is the honest reading of the leakage note below, not a
   selector): isdb's score table on the CASMI feature table (`rankers/score.py --scorer isdb --external casmi`), then
   `rankers/casmidiag/read_casmi.py --models C --model C=<export> --name isdb_read --log "..."` against P's (and S1's)
   recorded served reads on the 392 new molecules and the groups, appended to `results/benchmark/casmi2022/reads.log`.
   Named before the read: the CASMI reading **confirms** the dev verdict when C - P on the 392 new molecules has its 95 %
   interval on the same side of zero as the dev board delta at 0.2, **contradicts** it when the interval is on the other
   side, and leaves it **unresolved** when the interval spans zero. It changes neither the adoption nor the registration.
5. **If adopted**: registered as `merge_rerank_combined3_regroup_top300_poolstruct_isdb`, a copy of P's variant (settings,
   `top` 300, `keep` 350, GLACIER's G 100, kaggle block) with the model moved into `predict/`, `extra` frag2, glacier,
   analogue, poolstruct, isdb, the dataset `mass-spec-isdb` (`build/rankers/isdb/kaggle_dataset`) added to the kaggle block,
   and a `submission` string that begins "NOT A SUBMISSION CANDIDATE: do not submit": submissions are the user's decision.
   Then the skew check: `benchmark/baselines.py --methods <variant> --pool build/pool/pool.parquet --pool-tiers AB
   --label-suffix @poolAB_isdb --tiers 1` with this branch's own caches, and `rankers/skew.py --method <variant> --tier 1
   --suffix @poolAB_isdb`, which must find 0 molecules differing (a consistency check over all of tier 1, not a reading). If
   not adopted, nothing is registered and the export stays in `build/rankers/isdb/models/`.

Every score table, the stacked run, the compare, the CASMI score table and read and the skew check's serving run are heavy
jobs on this laptop. As first written, each was to run alone under a 36 GB kill and at most 8 python processes; **the user
lifted the process caps, the one-heavy-job rule and the kills on 4 November 2026** (before any of them ran), so
`rankers/isdb/run.sh` keeps `rankers/poolprior/memory_watchdog.py` in log-only mode (5 s samples, limits out of reach) to
record each job's peak, and another agent's chain may run at the same time. Nothing of the readings or the rule changes.

### Choices fixed before any read

- **The comparison is GLACIER's** (`predict.scorers.glacier._scorer.cosine` and its constants): sqrt intensities, peaks
  matched one to one within max(0.01 Da, 15 ppm), the measured spectrum's 60 strongest peaks at or above 0.5 % of its base
  peak and below the compared ion minus 1.5 Da, the prediction's 100 strongest below the same cut.
- **Adducts.** The [M+H]+ prediction for [M+H]+ and, as GLACIER's proxies, [M+NH4]+ (cut below the [M+H]+ ion),
  [M-H2O+H]+ and [M-2H2O+H]+ (below the precursor); the [M-H]- prediction for [M-H]-, [M+CH2O2-H]- and [M+Cl]- (cut below
  the [M-H]- ion, the precursor minus HCOOH or HCl, as glacier2) and [M-H2O-H]- (below the precursor). [M+Na]+ and
  [M+K]+ get no value: ISDB has no cationised prediction, and GLACIER keeps them out of its [M+H]+ family too.
- **Columns**: `isdb_cos` (the mean over the molecule's compared spectra, both polarities pooled), `isdb_cos_max`, the
  mean's `_rank`, `_gap` and `_z` within the list's valued rows (`predict.scorers.poolprior.within_list`, NaN without a
  rival), `_frank` within the valued rows of the candidate's heavy-atom composition (1 for a lone member, as GLACIER's
  rank), and `isdb_n`, the number of spectra compared. NaN where nothing is compared.
- **The membership rule** (below): NaN in every column for a row the list holds as tier B.

## The score tables (`score_tables.json`, `rankers/isdb/tables.py`; the manifests `scores_*.json`)

`sh build/rankers/isdb/run.sh t1 t1r t1rs t2 t2r casmi`, the six in parallel (the user's rule change), each a single
process (the scorer needs no pool):

| table | rows | molecules | valued | seconds | md5 |
|---|---|---|---|---|---|
| `build/rankers/isdb/scores_t1_top300.parquet` (tier 1, five conditions; read on the dev set only) | 3,858,335 | 2,634 | 4.33 % | 9.1 | `4629329f520dadcf0255338d49372dd8` |
| `scores_t1_retier_top300.parquet` (regrouped, counts kept) | 98,908 | 334 | 2.18 % | 1.3 | `3d4be56bc29186f80809ad078a3298be` |
| `scores_t1_retier_resample_top300.parquet` (regrouped, counts resampled) | 98,908 | 334 | 2.18 % | 1.4 | `1103846f53115d5e013006e2129ecd3f` |
| `scores_t2_top300.parquet` (tier 2, all 3,172) | 4,639,949 | 3,172 | 8.12 % | 18.7 | `f91579e448a26b4992000abe8e8dbf32` |
| `scores_t2_retier_resample_top300.parquet` (P's regrouped training lists) | 901,835 | 3,077 | 8.14 % | 12.4 | `24adb63cc7a5007b0d83591c7eb108a6` |
| `scores_casmi_top300.parquet` (CASMI's new molecules, `--external casmi`) | 109,379 | 391 | 14.01 % | 2.8 | `f1c06c789dd334de161f1cb615323a66` |

The membership AUC on the score table's values (`coverage.json`, `isdb_cos present in the score table`) equals the rule's
reading above to two decimals (tier 2 plain class 2: 0.670 pooled, 0.540 among tier-A rows; regrouped lists 0.461).

## The standard report (`report_top300_dev.md`, primary `isdb_cos`; information only)

`run.sh report`: each column alone orders S4's first 300 over the dev set (`--keep-ids build/rankers/regroup/dev_all.txt`).
Ordered alone, `isdb_cos` puts every valued row first, so these readings mix the cosine with LOTUS membership:

| set | n | S5 | contrastive | `isdb_cos` alone | S5's near misses: `isdb_cos` prefers the answer / S5's first guess / no value |
|---|---|---|---|---|---|
| class 1, refs >= 1 | 1,011 | 0.8610 | 0.6480 | 0.5042 [0.4804, 0.5267] | 14.4 % / 9.3 % / 76.3 % (194) |
| class 2, would-be A | 894 | 0.8404 | 0.6072 | 0.4588 [0.4320, 0.4848] | 7.2 % / 5.5 % / 87.3 % (181) |
| class 2, would-be B | 242 | 0.6986 | 0.6982 | 0.3950 [0.3492, 0.4395] | 0 / 0 / 100 % (88) |
| class 2, regrouped would-be B | 232 | 0.1863 | 0.1575 | 0.1257 [0.1019, 0.1513] | 0 / 0 / 100 % (193) |
| tier 2, class 2 (secondary) | 3,172 | 0.7462 | 0.5563 | 0.4535 | 23.5 % / 13.1 % / 61.6 % (1,009) |

**The spectral evidence with membership taken out** (`spectral.json` and `.md`, `rankers/isdb/spectral.py`; added after
the rules, information only): over the lists whose answer has a value, the answer against the list's other valued rows
(the within-list AUC of `isdb_cos`, ties half, mean over lists [bootstrap 95 %]; and the share where it is first):

| set | lists read | AUC against the list's valued rivals | answer first | median valued rivals | AUC within the answer's composition | first |
|---|---|---|---|---|---|---|
| tier 2, class 2 | 1,232 of 3,172 | 0.7834 [0.7689, 0.7982] | 33.9 % | 21 | 0.7699 [0.7522, 0.7866] | 31.6 % |
| tier 1 dev, class 2, would-be A | 256 of 894 | 0.8169 [0.7838, 0.8464] | 42.6 % | 15 | 0.8051 [0.7705, 0.8394] | 40.1 % |
| tier 1 dev, class 1, refs >= 1 | 255 of 1,011 | 0.8166 [0.7838, 0.8460] | 42.4 % | 15 | 0.8031 [0.7651, 0.8375] | 39.8 % |
| tier 1 dev, class 2, would-be B | 1 of 242 | | | | | |

Where it applies, the CFM-ID cosine is about as discriminating as GLACIER's (within-group AUC 0.77 to 0.89 in
`results/rankers/glacier2/README.md`), on the leakage caveat above. It applies to a quarter to two fifths of the lists, and
within those to a median 15 to 21 rivals of 300.

## The stacked read (`compare_p.json` and `.md`, `verdict.json`; the run's record `stack.json` and `.md`, copies of
`results/rankers/combined3_regroup_top300_poolstruct_isdb/`)

`run.sh stack compare verdict`, the commands of the rules: 99 features (P's 92 and isdb's 7), 684 trees, fold rounds 654,
498, 800, 800, 325 (two folds at the 800-round cap, the refit not), 528 s at 12 XGBoost threads; trained on the 699
GLACIER-clean tier-2 molecules and their 682 regrouped lists. Export
`build/rankers/isdb/models/rerank_model_combined3_regroup_top300_poolstruct_isdb.json` (md5
`0b68ae9256fb7c8822d1fcada4dd0ffe`). C against P's export over the GLACIER-clean dev molecules (n 485 / 379 / 230 / 220):

| | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| P | 0.9148 | 0.8470 | 0.7589 | 0.6052 | 0.5817 |
| C (P + isdb) | 0.9120 | 0.8523 | 0.7539 | 0.6107 | 0.5882 |
| C - P | -0.0028 [-0.0116, +0.0053] | +0.0053 [-0.0054, +0.0160] | -0.0050 [-0.0213, +0.0101] | +0.0055 [-0.0105, +0.0237] | +0.0065 [-0.0084, +0.0236] |

| expected board delta, C - P (regrouped term: mean of kept and resampled) | p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| | +0.0009 [-0.0030, +0.0047] | +0.0015 [-0.0026, +0.0056] | **+0.0021 [-0.0024, +0.0070]** | +0.0027 [-0.0027, +0.0086] |

Tier 2 out of fold, paired with P's run (n 699): 20/40/40 +0.0004 [-0.0035, +0.0048], class 1 -0.0053 [-0.0133, +0.0019],
class 2 +0.0037 [-0.0052, +0.0128]; the regrouped lists (682) -0.0037 [-0.0127, +0.0053].

**The rule, evaluated (`verdict.json`): not adopted.** The board delta at p2B 0.2 is +0.0021 with its interval reaching
-0.0024; would-be A (+0.0053) and class 1 (-0.0028) are within 0.03 of P, which the rule needs but does not suffice.
Nothing was tuned; one run, as pre-registered. The trees give isdb's columns 1.9 % of their total gain (`importances_gain.json`,
`rankers/isdb/importances.py`: `isdb_cos_gap` 0.58 %, 13th of 99; `_z` 0.49 %; `isdb_cos` itself 0.20 %; `isdb_n` 0.02 %).

Reading it: every difference is a small fraction of its interval, and the signs follow the membership analysis rather
than contradict it: a lean up where the answer is a LOTUS compound (would-be A, the regrouped lists), a lean down where it is
not (would-be B's plain rows, class 1). The trap did not do E's damage (the within-tier-A presence signal is 0.54, not
`in_coconut`'s 94 % against 18.5 %), and the spectral evidence, strong where present, reaches too few rows to move the
lists: of tier 1's rows 4.3 % are valued, and in S5's near misses `isdb_cos` has no value for 76 to 87 % of them.

## The CASMI 2022 read (`results/benchmark/casmi2022/isdb_read.{json,md}`, logged in its `reads.log`)

`run.sh casmi_read`: C read on the CASMI feature table (`build/rankers/casmidiag/rerank_casmi_top300.parquet`, md5
`8818d0286c55b33eb10c0d3ece6174e4`) with isdb's score table, against the recorded served reads (the table path reproduces
them exactly, `results/benchmark/casmi2022/README.md` section 10):

| group | n | C | C - P (served) | C - S1 (served) |
|---|---|---|---|---|
| new (outside the cleaned table) | 392 | 0.3653 [0.3278, 0.4031] | **+0.0030 [-0.0115, +0.0158]** | +0.0342 [+0.0202, +0.0482] |
| new, would-be A | 202 | 0.4783 [0.4279, 0.5358] | +0.0116 [-0.0089, +0.0328] | +0.0287 [+0.0071, +0.0523] |
| new, would-be B | 182 | 0.2559 [0.2083, 0.3045] | -0.0063 [-0.0221, +0.0090] | +0.0417 [+0.0246, +0.0609] |
| AnalytiCon | 363 | 0.3498 | +0.0058 [-0.0071, +0.0179] | +0.0377 [+0.0228, +0.0532] |
| eMolecules | 29 | 0.5589 | -0.0316 [-0.0920, +0.0046] | -0.0097 [-0.0796, +0.0498] |
| mass < 348 | 159 | 0.2397 | +0.0092 [+0.0006, +0.0196] | +0.0255 [+0.0115, +0.0406] |
| mass >= 348 | 233 | 0.4509 | -0.0012 [-0.0210, +0.0198] | +0.0401 [+0.0191, +0.0627] |

**By the rule's naming: unresolved** (the interval on the 392 new molecules spans zero, as the dev board's does). The
CASMI pattern repeats the dev one: up on would-be A, where 67 % of the answers have a prediction (+0.012), down on would-be B
and the eMolecules synthetics, where none has (-0.006, -0.032). The C - S1 column is P's own gain over S1 plus C - P.

## Registration and the skew check

**Not registered**: the rule did not adopt C, so `rankers/isdb/register.py` (which refuses without an adopting
`verdict.json`) was not run, `predict/merge_params.json` is unchanged, and no skew check or serving run was made. The export
and its `.xgb.json` stay in `build/rankers/isdb/models/`; to reread them, pass `--model LABEL=PATH` as the commands above do.

## The Kaggle dataset and the kernel cost (`kernel_cost.json`, `rankers/isdb/kernel_cost.py`)

Had C been adopted, it would ship the dataset `mass-spec-isdb` (242.6 MB; not uploaded). On the laptop the index loads in
0.3 s at a 1.9 GB peak (arrow to numpy) and scores the 391 CASMI molecules' 109,379 rows in 2.8 s (32,943 cosines); at six
times the laptop, about 19 s on Kaggle's CPUs. The index lookup needs no RDKit; the composition for `_frank` is parsed
only for valued rows.

## Memory and time per job (`logs/`: `run.log` and `memory_<job>.log`, the watchdog in log-only mode at 5 s)

| job | seconds | peak of the job's tree | all python on the machine (other agents included) |
|---|---|---|---|
| parse / keys / tiera / dataset (`/usr/bin/time`) | 34 / 607 / 308 / 5 | 1.8 / 0.4 parent / 7.4 parent / 2.4 GB | not sampled |
| t1 / t2 / t2r score tables (in parallel with the next three) | 21 / 31 / 21 | 2.95 / 2.99 / 2.42 GB | 18.0 GB |
| t1r / t1rs / casmi score tables | 6 / 6 / 6 | not measured (each ended between two 5 s samples) | 18.0 GB |
| coverage with the scores / report (in parallel with the stack) | 106 / 96 | 2.64 / 4.46 GB | 14.8 GB |
| stack (12 XGBoost threads) | 528 | **9.44 GB** | 14.8 GB |
| compare (in parallel with the CASMI read) / verdict / CASMI read | 247 / 6 / 10 | 9.37 / under 0.1 / 1.25 GB | 14.3 GB |

None was killed; the whole chain from the first score table to the verdict took 14 minutes.

## Deviations

- **The rule change.** The rules as committed (cf8f890) ran every heavy job alone under a 36 GB kill and 8 processes; the
  user lifted those before any heavy job ran (df2baf0), so the score tables ran six at a time, the report and the coverage
  beside the stacked run, the CASMI read beside the compare, with the watchdog logging only. No reading depends on it.
- **The tier-A keying stage exceeded the 8 GB light bound** of the first brief (above, "The index").
- **The spectral-evidence reading and the gain importances were added after the rules**, as information; they decide nothing.
- **Records outside `results/rankers/isdb/`**: `rankers/stack.py` writes `results/rankers/<label>/stack.{json,md}` (copied
  here), and the CASMI reader writes `results/benchmark/casmi2022/isdb_read.*` and appends to that directory's
  append-only `reads.log`, as every CASMI read has.
- **The ISDB coverage is lower than the catalogue suggested**: the LOTUS file holds about 149,000 structures, and the
  positive file lacks several of the commonest flavonoids (above, "The source").
- **One prediction per (metric key, polarity)**: the smallest InChIKey's, for the 1 % of keys with several records.
- **`isdb_cos_frank` is nearly `isdb_cos_rank`**: at 5 ppm most candidates share one composition.

## Phase 3, a recommendation (not built)

- **A GLACIER-simulated library over all tier-A rows** (about 2.3 million simulations): worth building only as an answer
  to the two things this branch measured, and only if the cost is paid once offline. (1) Coverage: ISDB values 4 % of
  tier 1's rows and a quarter to two fifths of the lists' answers; a simulation for every tier-A row would value every tier-A
  candidate. (2) The trap: with a value on every tier-A row, the presence of a value says nothing beyond the tier, which
  the trees already see, so the within-tier-A membership lean (AUC 0.54 here) disappears by construction. ISDB's
  cosine, where present, separates the answer from its valued rivals at AUC 0.78 to 0.82, about as GLACIER's simulations
  do within formula groups; GLACIER already scores S4's first 100 same-formula candidates at serving, so a precomputed
  library adds only the candidates beyond position 100 and those without a same-formula rival there. For tier-B
  candidates (would-be B, where every ISDB reading here is empty and where the losses are, `results/benchmark/casmi2022/README.md`
  section 9), a library over tier A does nothing; that needs on-the-fly simulation or a tier-B library, which is the larger
  cost. I would build the tier-A library only after the cheaper step below says the evidence moves lists when it covers
  them; ISDB's Wikidata energy-summed files (4.4 and 3.4 GB, about a million structures, the same CFM-ID predictions) are
  that cheaper step for coverage: they may fill the LOTUS file's gaps (quercetin's positive prediction among them) at the
  cost of a download and this branch's pipeline rerun.
- **The ISDB cosine in S4's window order before the cut at 300**: not on this evidence. It values 8 % of tier 2's rows and
  none of a would-be-B answer's, so in the window order it would act mostly as a LOTUS-membership boost, the documentation
  prior the regrouped readings correct against; and the answers it could lift into the 300 are would-be A, of which only 3
  of CASMI's 202 sit below position 300 (section 9). The formula-scorer branch's mechanism would be the place to test it,
  with the same tier-B rule, if a full-coverage library existed.
