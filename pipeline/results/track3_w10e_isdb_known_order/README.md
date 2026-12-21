# W10-E2: Class-2 Known-Candidate Orthogonal ISDB v5.0.0 Order Check (`#55-order`)

- **Branch:** `exp-w10e-isdb-known-order`
- **Track:** `track3` (0-CU CPU order check on `dev04_cube`)
- **Verdict:** **`DROP`**
- **Compute / Compliance:** 0.0 GPU CU, 0 CASMI files read, zero production files modified, zero writes to `/home/dean/mass-spec/build/`.
- **Hypothesis:** Strictly `has_isdb`-conditioned (zero missingness/fame bonus) ISDB v5.0.0 10/20/40 eV CFM-ID 4.4.7 spectral similarity adds orthogonal CHO order signal on `dev04_cube` (`np_cho >= +0.010`, `enveda_0_4 >= 0.0000`, `timsbench >= 0.0000`, `np_chno >= -0.005`, strictly beating `shuffled-ISDB-within-covered`).
- **Outcome:** **`DROP`**. Once the `in_wikidata` presence/fame bias (`84.21%` of `np_0_4` answers vs `12.67%` of shortlist unique IK14s) is strictly removed via per-molecule centering over `has_isdb_pol == True` (`|C_m| >= 2`, uncovered = `0.0`), 5-fold OOF `w_isdb >= 0` yields `np_cho = -0.0001 [-0.0033, +0.0029]` (`noref`) / `+0.0003 [-0.0040, +0.0046]` (`nolib`), regresses `enveda_0_4` (`-0.0040` noref / `-0.0058` nolib) and `timsbench` (`-0.0098`), and under ultra-strict `covered_only_swap` (zero rank crossing between covered and uncovered) drops `np_cho` to `-0.0015 [-0.0039, +0.0002]`.

---

## 1. Deconfounding Design & Standalone Diagnostics (`isdb_scores_stats.json`)

Computed via [`compute_isdb_scores.py`](compute_isdb_scores.py) against read-only `/home/dean/mass-spec/build/isdb_v5/` (`48,792` polarity-matched shortlist rows with `>=2` peaks across `dev04_cube`):

- **Similarity metric:** Energy-matched `isdb_hybrid = 0.5 * cosine + 0.5 * weighted_entropy` using `pipeline/isomer_rank/simulated.py` (`peaks_of`, `cosine`, `entropy_similarity`) mapped to separate `10 / 20 / 40 eV` spectra by query CE, plus `10->40 eV` breakdown-slope agreement (`isdb_slope`).
- **Zero presence/fame leakage:** Within each query molecule `m`, `isdb_hybrid_centered` subtracts `mean(isdb_hybrid)` strictly over covered candidates `C_m` (`|C_m| >= 2`) and sets uncovered (`has_isdb_pol == False`) and singleton-covered (`|C_m| < 2`) rows to exact `0.0` (verified: mean over covered = `0.0`, mean over uncovered = `0.0`). We also test:
  1. Ultra-strict `covered_only_swap`: preserves the exact sorted score slots occupied by covered candidates within each molecule and only reorders covered candidates among those slots (literally `0` rank crossings against uncovered candidates).
  2. Mandatory negative control `shuffled-ISDB-within-covered`: randomly permutes `isdb_hybrid` across `C_m` within each molecule (`seed=42`) and applies the exact same centering and OOF weights.

| Slice (`dev04`) | Covered Rows | Spearman vs `g2_hybrid` | Mols (`\|C_m\|>=2`, ans cov) | Standalone MRR ISDB | Standalone MRR GLACIER v2 | Standalone MRR Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| `dev04_all` | `47,250` | `0.7159` | `1,644` | `0.6285` | `0.7787` | `0.2950` |
| `dev04_np_0_4` | `24,860` | `0.6513` | `797` | `0.4822` | `0.6893` | `0.2033` |
| `dev04_np_cho` | `20,917` | `0.6265` | `540` | `0.3912` | `0.6223` | `0.1654` |
| `dev04_np_chno` | `3,627` | `0.7360` | `230` | `0.6546` | `0.8208` | `0.2759` |
| `dev04_enveda_0_4` | `3,289` | `0.6457` | `156` | `0.5608` | `0.7501` | `0.2396` |

---

## 2. 5-Fold OOF Sweep (`oof_sweep_summary.json`)

Evaluated on `dev04_cube` (`wave_d_s4_t1a_v2_t1c`, `light_lib_cutoff=0.80`, `noref`, `w_isdb >= 0`, `0%` shrinkage, frozen priors) via [`run_oof_sweep.py`](run_oof_sweep.py):

| Variant | OOF Weights (`f0..f4`) | OOF `Δnp_cho` (`noref`) | OOF `Δnp_0_4` (`noref`) |
|---|---|---:|---:|
| `isdb_hybrid_centered_add` | `{0: 1.5, 1: 0.75, 2: 0.75, 3: 0.75, 4: 1.0}` | `+0.00018` | `+0.00045` |
| `isdb_hybrid_z_add` | `{0: 0.02, 1: 0.02, 2: 0.02, 3: 0.05, 4: 0.02}` | `+0.00026` | `+0.00018` |
| `isdb_hybrid_centered_swap` (zero crossing) | `{0: 1.5, 1: 0.05, 2: 0.05, 3: 1.0, 4: 0.0}` | `-0.00133` | `-0.00093` |
| `isdb_maxe_centered_add` | `{0: 0.05, 1: 0.2, 2: 0.05, 3: 1.0, 4: 0.0}` | `-0.00098` | `-0.00068` |
| `isdb_slope_centered_add` (`10->40 eV` slope) | `{0: 0.35, 1: 0.0, 2: 0.35, 3: 0.35, 4: 0.35}` | `-0.00005` | `-0.00020` |

---

## 3. Official `judge.py cube --tier dev04` Paired Diffs & 95% CIs

Evaluated via `pipeline/evaluation/judge.py cube --tier dev04 --preset wave_d_s4_t1a --baseline wave_d_s4_t1a --hook pipeline.results.track3_w10e_isdb_known_order.isdb_hook:apply_isdb_hook` (10,000-rep paired bootstrap 95% CIs; note `nolib` is identical between `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c`):

### 3a. `isdb_hybrid_centered` (OOF Additive, [`judge_isdb_centered_add_pure_vs_t1a.json`](judge_isdb_centered_add_pure_vs_t1a.json))

| Mode | `np_cho` (`N=717`) | `np_chno` (`N=277`) | `np_0_4` (`N=1029`) | `enveda_0_4` (`N=168`) | `timsbench` (`N=17`) | `dev_pubchem_only` (`N=501`) |
|---|---|---|---|---|---|---|
| `noref` | `-0.0001 [-0.0033, +0.0029]` | `+0.0018 [-0.0004, +0.0058]` | `+0.0002 [-0.0021, +0.0026]` | `-0.0040 [-0.0115, +0.0005]` | `-0.0098 [-0.0294, +0.0000]` | `+0.0042 [+0.0014, +0.0077]` |
| `twins` | `+0.0008 [-0.0016, +0.0034]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0005 [-0.0011, +0.0023]` | `+0.0002 [-0.0009, +0.0015]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0022 [+0.0004, +0.0047]` |
| `nolib` | `+0.0003 [-0.0040, +0.0046]` | `+0.0018 [-0.0004, +0.0058]` | `+0.0005 [-0.0025, +0.0036]` | `-0.0058 [-0.0152, +0.0007]` | `-0.0098 [-0.0294, +0.0000]` | `+0.0042 [+0.0014, +0.0077]` |

### 3b. `isdb_hybrid_centered` Ultra-Strict `covered_only_swap` ([`judge_isdb_covered_swap_vs_t1a.json`](judge_isdb_covered_swap_vs_t1a.json))

| Mode | `np_cho` (`N=717`) | `np_chno` (`N=277`) | `np_0_4` (`N=1029`) | `enveda_0_4` (`N=168`) | `timsbench` (`N=17`) | `dev_pubchem_only` (`N=501`) |
|---|---|---|---|---|---|---|
| `noref` | `-0.0015 [-0.0039, +0.0002]` | `+0.0000 [+0.0000, +0.0000]` | `-0.0011 [-0.0027, +0.0002]` | `-0.0040 [-0.0115, +0.0000]` | `-0.0098 [-0.0294, +0.0000]` | `+0.0001 [+0.0000, +0.0003]` |
| `twins` | `-0.0003 [-0.0020, +0.0008]` | `+0.0000 [+0.0000, +0.0000]` | `-0.0002 [-0.0014, +0.0005]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0001 [+0.0000, +0.0003]` |
| `nolib` | `-0.0013 [-0.0044, +0.0017]` | `+0.0000 [+0.0000, +0.0000]` | `-0.0009 [-0.0030, +0.0013]` | `-0.0060 [-0.0149, +0.0000]` | `-0.0098 [-0.0294, +0.0000]` | `+0.0001 [+0.0000, +0.0003]` |

### 3c. Mandatory Negative Control: `shuffled-ISDB-within-covered` ([`judge_shuffled_control_vs_t1a.json`](judge_shuffled_control_vs_t1a.json))

| Mode | `np_cho` (`N=717`) | `np_chno` (`N=277`) | `np_0_4` (`N=1029`) | `enveda_0_4` (`N=168`) | `timsbench` (`N=17`) | `dev_pubchem_only` (`N=501`) |
|---|---|---|---|---|---|---|
| `noref` | `-0.0002 [-0.0045, +0.0041]` | `-0.0039 [-0.0094, -0.0001]` | `-0.0012 [-0.0044, +0.0020]` | `-0.0064 [-0.0156, -0.0002]` | `-0.0098 [-0.0294, +0.0000]` | `-0.0006 [-0.0032, +0.0017]` |
| `twins` | `+0.0014 [-0.0024, +0.0051]` | `-0.0018 [-0.0054, +0.0000]` | `+0.0005 [-0.0022, +0.0032]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `-0.0008 [-0.0032, +0.0007]` |
| `nolib` | `+0.0001 [-0.0053, +0.0056]` | `-0.0014 [-0.0080, +0.0046]` | `-0.0003 [-0.0044, +0.0037]` | `-0.0022 [-0.0129, +0.0079]` | `-0.0098 [-0.0294, +0.0000]` | `-0.0006 [-0.0032, +0.0017]` |

---

## 4. Proposed `graveyard.jsonl` Entry

```json
{"id": "w10e2-isdb-known-order-04dec", "date": "2026-12-04", "branch": "exp-w10e-isdb-known-order", "idea": "#55-order", "track": "track3", "verdict": "DROP", "summary": "Strictly deconfounded (per-molecule centered over has_isdb_pol==True, zero presence/fame bonus) ISDB v5.0.0 10/20/40 eV hybrid similarity and 10->40 eV slope fail Track 3 order gates on dev04_cube: 5-fold OOF additive np_cho -0.0001 [-0.0033,+0.0029] (< +0.010), enveda_0_4 -0.0040, timsbench -0.0098; ultra-strict covered_only_swap np_cho -0.0015; shuffled control np_cho -0.0002 / np_0_4 -0.0012 confirms zero fame leakage. CFM-ID 4.4.7 standalone MRR on covered np_cho (0.3912) is strictly weaker than GLACIER v2 (0.6223; Spearman 0.6265).", "record": "pipeline/results/track3_w10e_isdb_known_order/README.md"}
```
