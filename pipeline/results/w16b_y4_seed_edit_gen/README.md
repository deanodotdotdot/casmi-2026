# W16 Track Y4: live seed-edit candidate source for the Class 3 placer (dev_2_3)

**Verdict: INFRA.** This run builds a fast, live seed-edit candidate source for the Big 1C Class 3 placer. It covers
all five placer conditions on the canonical `boardsim_ac dev_2_3` primary pool (1,175 queries). It uses no GPU
(0 CU). No placer, ranking or board reading is made here.

**Chosen config: `D_lite_noC4_cap100`.** It uses the best 10 surviving shortlist seeds with C1 and C2 edits (no C4),
plus the products of the 25 best spectral parents (B_local). Only the first 100 products in a provenance order are
scored with ens4. It is the only config whose projected Kaggle time fits 15 minutes at the assumed 2x vCPU slowdown.

Plug-in pools: `build/w16b_y4_seed_edit_gen/seed_edit_pools_dev23.parquet` (3,457,176 bytes, SHA-256
`9fcc1b638023e4cdf6fcb6e54ff4c6a2844fa8efaf4a445768504a6ab9a8e14c`, 142,420 rows, Top-25 per (dataset, molecule,
condition) with an `in_top12` flag, 5,804 non-empty pools of 5,875). Answer labels are kept apart in
`seed_edit_eval_dev23.parquet`. All configs are in `seed_edit_pools_dev23_all_configs.parquet`. Paths, sizes and
SHA-256 are in `results.json`.

## Results

"Net-new" means the answer is in the seed-edit rows and nowhere in the Big 1C Phase 2 union of the same episode.
The union is the novel rows of `cands_p2_full.parquet`: unbiased one-hop Reach, Big 1B-SYM two-hop and Big 1D v1
de novo. The seed-edit rows enter the episode as Big 1C's `build_episode` adds a plug-in source: best first, skipping
keys already in the episode or in the condition's known rows, at most 12 (`m_other`). The intervals are 95%
cluster-bootstrap intervals in percentage points (2,000 resamples of the congener cluster).

**Chosen config `D_lite_noC4_cap100`:**

| Condition | Dataset (dev_2_3) | N | Hit@12 | Hit@25 | Big 1C union | Union + seed edits | Net-new@12 [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| B_tier3b (Class 3B) | all | 1,175 | 279 | 326 | 381 | 447 | **66** (5.62 pp [4.06, 7.58]) |
| B_tier3b | Enveda natural products | 105 | 63 | 70 | 81 | 86 | 5 (4.76 pp [0.95, 8.91]) |
| B_tier3b | TIMS Bench plant standards | 13 | 9 | 11 | 10 | 12 | 2 (15.38 pp [0.00, 38.46]) |
| B_tier3a (Class 3A) | all | 1,175 | 371 | 431 | 521 | 566 | **45** (3.83 pp [2.78, 5.00]) |
| B_tier3a | Enveda natural products | 105 | 74 | 83 | 91 | 92 | 1 (0.95 pp [0.00, 2.91]) |
| B_tier3a | TIMS Bench plant standards | 13 | 9 | 11 | 11 | 12 | 1 (7.69 pp [0.00, 23.08]) |

Most net-new answers are GNPS timsTOF stress queries (59 of 66 in `B_tier3b`). On Enveda, the union already holds 81
(Class 3B) and 91 (Class 3A) of 105 answers. Against a wider union (every one-hop Reach row, the two-hop Top-100 and
every de novo row on the blind formulas), the Top-25 rows add 81 net-new in `B_tier3b` (6.89 pp [5.22, 8.96]) and 57
in `B_tier3a`.

**All configs, `B_tier3b`, all 1,175** (`hit_tables.json` has every condition, dataset and paired difference):

| Config | Hit@12 | Net-new@12 (episode union) | Enveda net-new | TIMS Bench net-new | ens4-scored pool (median) | Kaggle 2,000 queries at 1x / 2x / 3x |
|---|---:|---|---:|---:|---:|---|
| `C_K10` | 225 | 70 (5.96 pp [4.36, 8.00]) | 3 | 1 | 251 | 14.9 / 29.8 / 44.7 min |
| `C_K25` | 230 | 66 (5.62 pp [3.98, 7.64]) | 2 | 1 | 413 | 21.6 / 43.2 / 64.8 min |
| `D_Blocal25_or_C10` | 261 | 76 (6.47 pp [4.75, 8.62]) | 5 | 2 | 338 | 17.7 / 35.4 / 53.1 min |
| `D_fast_c4top3_cap100` | 291 | 82 (6.98 pp [5.30, 9.00]) | 5 | 2 | 100 | 9.0 / 18.0 / 27.0 min |
| **`D_lite_noC4_cap100`** | **279** | **66 (5.62 pp [4.06, 7.58])** | **5** | **2** | **100** | **7.4 / 14.7 / 22.1 min** |

- Capping the ens4 pool raises Hit@12 instead of lowering it. The pre-order (more routes first, then the best seed or
  parent rank) removes many single-route decoys before ens4 sees them: `B_tier3b` Hit@12 is 261 for uncapped D and
  291 for `D_fast` (same seeds and parents, C4 only for the best 3 seeds). In `B_tier3a` it is 292 against 370.
- `D_fast` minus `D_lite`, net-new@12 in `B_tier3b`: +1.36 pp [0.65, 2.15] (16 queries, all GNPS; 0 on Enveda and
  TIMS Bench). It costs 0.19 s more CPU per query (the C4 round trips of 3 seeds) and projects 18.0 minutes at 2x.
- `D_lite` minus uncapped D, net-new@12 in `B_tier3b`: -0.85 pp [-2.03, 0.16]; Hit@12 +1.53 pp [-0.10, 3.36].
- The choice rule was set after the first runtime reading. The first rule (most `B_tier3b` net-new) picked uncapped
  D, but D needs 2.09 CPU seconds per query (17.7 minutes at 1x). The two capped configs were then built and the rule
  became: among configs that fit 15 minutes at 2x, the most `B_tier3b` net-new. All configs and their records are
  kept; `report.py --config D_fast_c4top3_cap100` writes the plug-in parquet for `D_fast` instead.

**Answer in Cond A pools: 0** in every config (3 x 1,175 episodes each). In the A conditions the answer is in the
formula index, so the known-key filter removes it.

## Leak audit (`verify.py`, `leak_audit.json`)

**0 violations** in 29,375 pools (5 configs x 5 conditions x 1,175 molecules), 706,003 rows, 712,216 seed checks
and 78,771 parent checks. The audit shares no filtering code with the generator. It re-derives everything with RDKit
from the saved rows, the saved condition inputs and the formula index:

- Every generating seed is one of the condition's own saved seeds of rank <= K at a blind formula, a surviving known
  row of the condition, and not a protected (`final_slice_t1`) key.
- Class 3: no generating seed or B_local parent is an answer key. In `B_tier3b` every seed and parent has Morgan-2048
  Tanimoto < 0.72 to the answer; the largest values are 0.7195 (seed) and 0.7193 (parent).
- Every emitted key equals the competition key recomputed from its SMILES. Its RDKit formula equals its formula key,
  and that formula is one of the condition's blind Top-3 formulas.
- No emitted key is protected, a surviving known row, or a formula-index key the condition did not delete.
- No answer in any Cond A pool; no duplicate key and no rank gap in any pool.
- The plug-in parquet has no answer, cluster, fold, similarity or label column. All 142,420 rows load through the
  vendored Big 1C `PluginCandidate.from_mapping` with the same 7 score fields.
- 0 sealed clusters in the cohort. The read receipts (`read_guard_*.json`) record 0 CASMI files, 0 external-check
  rows and 0 denied reads in every stage.

## Condition-symmetry audit (`sym_audit.json`)

The question is whether the editor rows alone can tell a Cond A episode from a Class 3 episode. For each episode, the
mean of every placer field over the Top-12 rows (and the row count, pool size and seeds used) is compared between
Cond A (3 x 1,175) and `B_tier3a` or `B_tier3b` (1,175 each) by AUC. "Symmetric AUC" is max(AUC, 1 - AUC).

`D_lite_noC4_cap100`:

| Feature family | With answer rows | Without answer rows |
|---|---:|---:|
| Candidate counts (`n_rows`, pool size) | 0.503 | 0.503 |
| ens4 rank and score (`ranker_z`, `rank_score`, `editor_beam_rank`) | 0.519 | 0.523 |
| Seed rank (`min_parent_rank`) | 0.505 | 0.510 |
| Edit type (`edit_hops`, C1 / C2 / C4 / B_local flags) | 0.527 | 0.514 |
| Every field, including `editor_n_parents`, `n_routes`, `formula_llr` and seeds used | 0.527 | 0.543 |
| Row level (`ranker_z`, `rank_score` of every Top-12 row) | 0.519 | 0.524 |

All values are at or below 0.55. "Without answer rows" removes the answer rows from the Top-25 pool, moves the rows
below up and takes the Top-12 again. This is the pool the generator would emit if it had not made the answer, which
is what a Cond A pool is (there the known-key filter removes the answer before ranking). Removing the answer rows
without moving rows up leaves a Class 3 pool one row short with a gap in the ranks; then the row count alone reads
0.654. That is a property of the removal, not of the pools: with the answer rows kept, the mean row count is 11.76,
11.75 and 11.76 (Cond A, `B_tier3a`, `B_tier3b`).

The largest remaining value is `editor_n_parents` (distinct seeds or parents behind a row) without answer rows:
0.543 for `D_lite`, 0.551 for uncapped D and 0.559 for `D_fast`. In Cond A the answer is in the database, so it is
usually one of the seeds; its products overlap with those of its congeners and get more producing seeds. In Class 3
the answer is deleted from the seeds and this overlap is gone (`D_lite` means of non-answer rows: Cond A 1.14,
`B_tier3a` 1.12, `B_tier3b` 1.11). The pools are still a pure function of each condition's own inputs.

## Runtime (`runtime.py`, `runtime.json`)

Measured on this host (AMD Ryzen 9 7950X3D) on 120 random episodes, with nothing cached between queries:

| Config | Edits | B_local | Keys | Fingerprints | CPU s per query (mean; p50 / p90 / max) |
|---|---:|---:|---:|---:|---|
| `C_K10` | 0.780 | 0 | 0.277 | 0.722 | 1.779; 1.12 / 4.14 / 9.58 |
| `C_K25` | 1.082 | 0 | 0.257 | 1.245 | 2.584; 1.54 / 6.15 / 16.62 |
| `D_Blocal25_or_C10` | 0.705 | 0.170 | 0.359 | 0.861 | 2.095; 1.49 / 4.33 / 9.22 |
| `D_fast_c4top3_cap100` | 0.370 | 0.173 | 0.345 | 0.161 | 1.048; 0.72 / 1.86 / 6.95 |
| **`D_lite_noC4_cap100`** | **0.192** | **0.158** | **0.345** | **0.159** | **0.854; 0.53 / 1.32 / 6.52** |

- On Kaggle the CPU does the edits, B_local, the competition keys and the structure fingerprints (1.70 ms per
  structure in one process). The GPU takes the structure embeddings (0.74 ms per structure on one CPU thread here)
  and the cosines. The query spectrum embeddings are made by production anyway, with the same 4 checkpoints, for the
  query's own shortlist.
- Projection for 2,000 queries on 4 vCPUs: 2,000 x CPU seconds per query / 4, plus the one-off loads (B_local parent
  pool 11.3 s in this run and 80.2 s in an earlier run, ens4 checkpoints 3.8 s, MMP library 0.3 s), times an
  assumed per-process slowdown of 1x, 2x or 3x against this host. The slowdown is not measured: a Kaggle run needs
  the user's approval. This host's cores are fast desktop cores (up to 5.7 GHz), and Kaggle notebook vCPUs are
  usually hyper-threads of slower server cores, so 2x is the central assumption and 3x is possible.
- `D_lite`: 7.4 / 14.7 / 22.1 minutes. The competition keys are now the largest part (0.345 s). The pools are
  emitted at Top-25; a production run that keeps only what the placer takes (12 rows plus a few for deduplication)
  computes fewer keys.
- Not counted: the 512,878-parent B_local pool must be shipped as a Kaggle dataset (fingerprints 131 MB, parents
  35 MB, spectra 534 MB); the B_local stage here peaked at 6.0 GB of memory.

## ens4 parity (`run.py parity`, `ens4_parity.json`)

24 cohort molecules, 600 known cube rows re-scored with `seed_edit_gen.ens4`: the largest difference from the cube's
`ranker_ens4` channel is 1.2e-7 (`cos_A_ema`), 1.5e-7 (`cos_B_ema`), 4.2e-7 (`cos_sim67`) and 1.8e-7 (`cos_final30B`),
with no NaN mismatch. `ranker_z` of a known row equals the cube's `cos_ens4_zscore_mean` to 1.0e-7.

## Pre-order check (`cap_scan.py`, `cap_scan.json`)

Of the 553 Class 3 episodes whose uncapped D Top-12 holds the answer, the answer is among the first 100 products for
505 under "most routes first" (479 under "best seed rank first"). With C4 limited to the best 3 seeds it is 513, and
without C4 it is 487. Run on dev folds 0 to 4 only.

## Limitations

- The B_local parent deletion follows Big 1B-SYM: the answer keys are removed from the parents in the A conditions
  too, so a Cond A episode never uses the answer as a spectral parent.
- The B_local parent pool and the verify script read Track Y3's build files in its worktree
  (`build/w16b_y3_precomp_bench/parent_pool/`). A production run needs that pool installed in `build/`.
- 11,100 of the 706,003 audited rows (all configs) are charged structures (for example `[n+]` N-oxides and quaternary
  ammonium). Their formula follows the pipeline's neutral convention (hydrogens minus the net formal charge), which
  the audit checks.
- No placer, end-to-end or board reading is made. The numbers are coverage of a candidate source.


## What the generator does

The generator makes new structures (not in the formula index) for one query and one placer condition. It uses only
that condition's own inputs:

1. **Seeds:** the condition's surviving shortlist rows in their production order, Top-K (K = 10 or 25), kept only when
   the seed's formula is one of the condition's blind Top-3 formulas. In `B_tier3a` the answer is already deleted from
   the shortlist; in `B_tier3b` every index entry with Morgan-2048 Tanimoto >= 0.72 to the answer is deleted too, so no
   seed can be the answer or a close congener. Protected (`final_slice_t1`) keys and Enveda-180-only keys are never
   seeds, in any condition.
2. **Edits (Track Y3 Method C, `pipeline/seed_edit_gen/edits.py`):**
   - C1: same-formula local moves (OH, NH2, CH3 and OCH3 migrations at most 5 bonds away, O- and N-methyl swaps,
     ketone C=O migration, glycoside attachment swaps, C=C shifts), up to 200 per seed;
   - C2: same-formula COCONUT matched-molecular-pair swaps, up to 64 per seed;
   - C4: two-step round trips (a curated biosynthetic reaction, then a curated reaction with the opposite formula
     change), only for seeds of rank <= 10.
   C3 (moves to another blind formula) is empty by mass balance in Y3 and is not used. Every product keeps the seed's
   formula (checked with RDKit), has no stereo marks and is one canonical SMILES.
3. **B_local (hybrid config only, `pipeline/seed_edit_gen/parents.py`):** one-step curated biosynthetic products of the
   25 best producing spectral parents from Y3's 512,878-parent pool, ranked by Y3's hybrid spectral score. The parent
   deletion copies Big 1B-SYM: answer keys in the A conditions and `B_tier3a`; answer keys and every parent with
   Tanimoto >= 0.72 to the answer in `B_tier3b`.
4. **Score:** `rank_score = a * formula_llr + b * ranker_z` with the default board weights (`a` = 2.0887,
   `b` = 30.3994). `ranker_z` is the lossless `ranker_ens4` score (4 checkpoints, production adduct weights, pooling
   and instrument override, CPU) mapped onto the molecule's known `cos_ens4_zscore_mean` scale with production's
   `virtual_np_stage._map_virtual_ranker_zscore`. This is the same mapping that gives one-hop Reach rows their
   `ranker_z`, so editor rows and Reach rows of a molecule share one scale. The score depends only on the query
   spectra, the structure and its formula, so a structure has the same score in every condition.
5. **Filter:** walk the pool best first and compute the competition key (tautomer-canonical InChIKey first block)
   only until 25 rows survive. A row is dropped when its key is a seed, a surviving known key of the condition (the
   formula index minus the condition's deleted keys, plus the condition's shortlist), a protected key, or a key already
   kept.

Configs: `C_K10` (pure seed edits, K = 10), `C_K25` (K = 25), `D_Blocal25_or_C10` (C_K10 plus B_local from 25
parents), and the two fast variants of D, `D_fast_c4top3_cap100` (C4 for the best 3 seeds only) and
`D_lite_noC4_cap100` (no C4). The fast variants score only the first 100 products of a pool with ens4, in the order
"more routes, then best seed or parent rank, then fewer edit steps" (`generator.cap_pool`). This order reads only the
pool's provenance, so it is the same in every condition.

## Plug-in rows (`pipeline/seed_edit_gen/plugin.py`)

Every row is a Big 1C `PluginCandidate` with source `editor` (one of Big 1C's `NOVEL_SOURCES`). The schema is
vendored byte for byte in `pipeline/seed_edit_gen/placer_schema.py` (from Big 1C branch commit `53716688`, schema
SHA-256 `069a1d76...`); a test fails if the two copies differ. The score fields are `ranker_z`, `formula_llr`,
`min_parent_rank`, `n_routes`, `edit_hops`, `editor_n_parents` and `editor_beam_rank`. All are on every row, so no
mask bit differs between rows. `placer_pools(path, top=12)` returns `{(dataset, molecule_id, condition): rows}` for
`episodes.build_episode(..., other_pools={"editor": rows})` of the same condition. The pool parquet holds no answer,
cluster, fold or similarity-to-answer column; the answer flags are in a separate evaluation parquet.

## Files

| File | What it is |
|---|---|
| `pipeline/seed_edit_gen/` | The package: `edits` (Method C), `parents` (B_local), `generator` (pool, score, lazy key filter), `ens4` (lossless scores and scale), `live` (one live query), `plugin` (Big 1C rows), `placer_schema` (vendored Big 1C schema) |
| `run.py` | The dev_2_3 experiment: `prepare` (cohort, per-condition inputs from the Big 1C replay), `edits`, `blocal`, `score` (ens4 once per distinct molecule and SMILES), `emit` (per condition and config), `parity` (ens4 against the cube) |
| `report.py` | Plug-in parquet, coverage, net-new over the Big 1C Phase 2 union, symmetry audit |
| `verify.py` | Independent leak audit with RDKit; shares no filtering code with the generator |
| `runtime.py` | Live per-query timing and the Kaggle projection |
| `cap_scan.py` | Which pre-order keeps the answer under an ens4 cap |
| `results.json`, `hit_tables.json`, `sym_audit.json`, `leak_audit.json`, `runtime.json`, `ens4_parity.json`, `cap_scan.json` | The records |
| `read_guard_*.json` | Read receipts of every stage |

## How it was run

All stages ran on CPU (0 CU) with at most 4 worker processes, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`nice -n 10` and `.venv/bin/python -I`:

```
R=pipeline/results/w16b_y4_seed_edit_gen
run.py prepare                       # 417 s, peak 4.5 GB
run.py edits --workers 4             # 327 s, 24,591 distinct seeds, peak 0.3 GB per process
run.py blocal --workers 4            # 592 s, 2,353 distinct B_local runs, peak 6.0 GB
run.py score                         # 3,478 s, 1,093,114 (molecule, structure) rows, peak 4.9 GB
run.py emit --workers 4              # 244 s (C_K10, C_K25, D_Blocal25_or_C10)
run.py emit --workers 4 --add-configs D_fast_c4top3_cap100,D_lite_noC4_cap100   # 224 s
run.py parity; report.py; verify.py; runtime.py --n 120; cap_scan.py
```
