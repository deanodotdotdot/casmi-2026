# LCHO-08 — Exact `(C, H, O)` Subformula & Rearrangement-Tolerant Connected-Subgraph Stoichiometry Specialist

- **Branch:** `exp-lcho-08-subformula-graph` · **Track:** `track3` · **Compute:** `0 CU` (100% local CPU, `80.96 s` end-to-end; `0.227 ms / unique SMILES` across `33,529` light-CHO structures)
- **Verdict:** **`DROP`** (not kept / do not bundle; genuine global within-formula signal `AUC 0.56–0.63` and `95.75%` unambiguous `<= 5 mDa` peak subformula resolution, but loses against neural rank-1 decoys on beaten light-CHO near-misses `37.9%–43.9%`, yielding incremental `np_cho_light_le348 noref -0.00053 [-0.00236, +0.00118]` and breaching the `timsbench >= -0.0015` guard at `-0.00980`; `np_chno == +0.00000` bit-exact, null control PASS `-0.001502`, zero CASMI reads).
- **Pre-run prediction:** `np_cho_light_le348 noref +0.004` to `+0.010` (board forecast `+0.001` to `+0.002`).
- **Proposed graveyard entry:** `lcho-08-subformula-graph-04dec` (for integrator's `pipeline/docs/graveyard.jsonl`).

## 1. Hypothesis & Exact Graph-Stoichiometry Physics

On pure `C_C H_H O_O` formulas `<= 350 Da`, `max(5 mDa, 10 ppm)` mass accuracy resolves `CO` vs `C2H4` (`36.4 mDa`) and `CH4` vs `O` (`36.4 mDa`), assigning MS2 fragment peaks and complementary neutral losses to unique exact subformulas `(c, h_neut, o)` and ion RDBEs. Even when terpenoids or phenolics undergo `±2, ±3 H` rearrangements during CID that defeat `fragments.py` (`±1 H`), skeletal heavy-atom `(C, O)` connectivity is conserved.

In [`lcho_subformula_graph.py`](../../isomer_rank/lcho_subformula_graph.py) we built:
1. **Exact `(C, H, O)` Peak Subformula Solver (`<= 5 mDa / 10 ppm`, Numba-JIT):** Parent-constrained per adduct polarity (supporting `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`), assigning `27,933 / 45,487` (`61.41%`) light-CHO MS2 peaks with **`95.75%` unambiguous unique `(c, o)`** resolution.
2. **Rearrangement-Tolerant Connected Heavy-Atom `(C, O, RDBE)` Subgraph Enumerator (`uint64` bitmask BFS in Numba, `<= 3` bond cuts, stereo-stripped via `Chem.RemoveStereochemistry`):** Runs in **`0.227 ms / unique SMILES`** across all `33,529` light-CHO SMILES (`33,529 / 33,529` OK, verified bit-for-bit against brute-force RDKit BFS in `test_lcho_subformula_graph.py`), tracking minimum cut depth `k in {1, 2, 3}`, resonance-invariant intrinsic subgraph RDBE (`bo2 in {2, 3, 4, 6}`), and `h_orig` bounds (`±3 H` tolerance).
3. **Three Physically Positive Features** (strictly gated to shortlisted pure-CHO `<= 350.0 Da` formula groups of size `>= 2`, mean-centered within `(dataset, molecule_id, formula_key)`, fitted with non-negative `L-BFGS-B` `w >= 0` via 5-fold nested OOF CLL on `np_0_4`, `0.0%` prior shrinkage, exported to pure-NumPy JSON with `max_abs_diff = 0.000e+00`):
   - `f_feasible_int`: Intensity-weighted share of `(c, o)` peak subformulas realizable as connected heavy-atom subgraphs (`1.0` for `k <= 2`, `0.5` for `k == 3`, allowing `±3 H` rearrangement shifts),
   - `f_rdbe_match`: Intensity-weighted exponential RDBE concordance between observed peak `(c, h, o)` unsaturation and the candidate subgraph's intrinsic bond/ring unsaturation,
   - `f_oxy_cluster`: Intensity-weighted oxygen-cluster proximity match on `o >= 2` fragment ions and `o_loss >= 2, c_loss >= 1` complementary neutral losses.

## 2. Within-Formula Diagnostics & Root-Cause Diagnosis (`np_0_4`, `<= 350 Da`)

| Feature | Active Var Groups | Mean Within-Group AUC | Win Rate vs Group Mean | Wins vs Beaten Rank-1 Decoy | `r` vs `tot_base` | `r` vs `raw_frag_v2` |
|---|---:|---:|---:|---:|---:|---:|
| `f_feasible_int` | `313` | `0.5984` | `71.88%` | `50 / 132` (`37.88%`) | `0.1711` | `0.3993` |
| `f_rdbe_match` | `314` | `0.6339` | `72.61%` | `58 / 133` (`43.61%`) | `0.2201` | `0.4980` |
| `f_oxy_cluster` | `312` | `0.5574` | `63.46%` | `58 / 132` (`43.94%`) | `0.1022` | `0.2357` |

- **Root cause:** All three graph-stoichiometry features carry genuine global within-formula signal across the 100-candidate shortlist (`AUC 0.56–0.63`, `63–73%` win rate over formula-group mean), confirming the physics is sound. However, on the hard beaten pairs (`answer != top1` under `wave_d_s4_t1a_v2_t1c`), **all three lose to the neural rank-1 decoy more often than they win (`37.9%–43.9% < 50%`)**. The `0.491` neural stack (`ens4 + GLACIER v2 + FLARE v1/v2 + raw_frag_v2`) has already filtered out isomers with incompatible heavy-atom `(C, O, RDBE)` subgraphs; remaining rank-1 decoys are closely matched constitutional/regioisomers that often have at least as many feasible connected subgraphs as the true answer.
- **5-fold nested OOF CLL weights (`l2 = 1.0`, `46,323` active rows, `0%` prior shrinkage):**
  - `mean_w_std(f_feasible_int, f_rdbe_match, f_oxy_cluster) = [0.000000, 0.000000, 0.048025]` (`f_feasible_int` and `f_rdbe_match` clamped to `0.0` in `5/5` folds; `f_oxy_cluster` per fold: `0: 0.0394`, `1: 0.0534`, `2: 0.0503`, `3: 0.0528`, `4: 0.0442`).

## 3. Incremental 5-Fold Nested OOF Evaluation vs `wave_d_s4_t1a_v2_t1c` (`10,000`-rep Paired Bootstrap)

### `noref` (Primary)

| Slice | N | Base | Cand | Diff | 95% CI | +/- |
|---|---:|---:|---:|---:|---:|---:|
| **`np_cho_light_le348`** | `335` | `0.6227` | `0.6221` | **`-0.00053`** | `[-0.00236, +0.00118]` | `+7/-5` |
| **`np_cho`** | `717` | `0.6496` | `0.6494` | **`-0.00025`** | `[-0.00113, +0.00060]` | `+7/-5` |
| `np_cho_heavy_gt348` | `382` | `0.6732` | `0.6732` | `+0.00000` | `[+0.00000, +0.00000]` | `+0/-0` |
| `np_0_4` | `1029` | `0.7181` | `0.7180` | `-0.00017` | `[-0.00078, +0.00039]` | `+7/-5` |
| `enveda_0_4` | `168` | `0.8590` | `0.8580` | `-0.00099` | `[-0.00298, +0.00000]` | `+0/-1` |
| `enveda_light_le348` | `79` | `0.8697` | `0.8676` | `-0.00211` | `[-0.00633, +0.00000]` | `+0/-1` |
| `enveda_cho` | `87` | `0.7987` | `0.7968` | `-0.00192` | `[-0.00575, +0.00000]` | `+0/-1` |
| `timsbench` | `17` | `0.9118` | `0.9020` | **`-0.00980`** | `[-0.02941, +0.00000]` | `+0/-1` |
| `np_chno` | `277` | `0.8824` | `0.8824` | `+0.00000` | `[+0.00000, +0.00000]` | `+0/-0` |
| `dev_pubchem_only` | `501` | `0.7029` | `0.7030` | `+0.00004` | `[+0.00000, +0.00011]` | `+1/-0` |
| `gnps_0_4` | `2341` | `0.6236` | `0.6237` | `+0.00005` | `[+0.00000, +0.00012]` | `+5/-2` |

- **`twins`:** `np_cho_light_le348 -0.00003 [-0.00070, +0.00052]` (`+6/-3`), `np_cho -0.00002`, `np_0_4 -0.00001`, `enveda_0_4 +0.00000`, `timsbench +0.00000`, `np_chno +0.00000`.
- **`nolib`:** `np_cho_light_le348 -0.00152 [-0.00524, +0.00110]` (`+7/-5`), `np_cho -0.00071`, `enveda_0_4 -0.00298`, `timsbench -0.00980`, `np_chno +0.00000`.
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`:** [`judge_cube_dev04.json`](judge_cube_dev04.json) (`np_0_4 noref +0.0155 [+0.0102, +0.0213]` vs `wave_d_s4_t1a`, i.e., `-0.00017` below `wave_d_s4_t1a_v2_t1c` `+0.0157`; `np_cho_light_le348 0.6221` vs `0.6227`; `timsbench -0.0098`).
- **Mandatory 5-seed within-formula null control:** `np_cho_light_le348 noref` mean **`-0.001502 <= +0.0002` (PASS)** (`per_seed: [-0.003891, -0.002037, -0.001589, -0.000935, +0.000945]`).
- **Secondary diagnostic (`> 350 Da` heavy CHO, `94,948` active rows / `60,343` unique SMILES):** `L-BFGS-B` CLL selected `w = [0.0, 0.0, 0.0]` on `5/5` folds (`np_cho_heavy_gt348 noref +0.00000 [+0.00000, +0.00000]`).

## 4. Artifacts & Reproducibility

- [`subformula_graph_model.json`](subformula_graph_model.json): pure-NumPy JSON weights (`SHA-256: 0b3a1048e6a729f939afe24b38928acc0306e568ef1c35678687fb318cc303dc`, parity `max_abs_diff = 0.000e+00`, zero `.joblib`).
- [`oof_scores.parquet`](oof_scores.parquet): 396,292-row zstd aligned table (`dataset, molecule_id, key, orig_row, s_centered, oof_delta`; `SHA-256: 9afeb3572227f507006bbb04e60f0c5e6aadb4e83c53d7e053525da0f8cfe046`).
- [`experiment_report.json`](experiment_report.json), [`judge_cube_dev04.json`](judge_cube_dev04.json), [`summary.json`](summary.json), [`cube_hook.py`](cube_hook.py), [`run_experiment.py`](run_experiment.py).
- **No files outside git required on `main`.**
