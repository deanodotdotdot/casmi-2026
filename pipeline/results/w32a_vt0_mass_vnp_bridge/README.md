# Wave 32A (`w32a-vt0-mass-vnp-bridge`): `VT0` / `vtlp` / `vtpid` Bridge Audit & `Clean-LP Full` Stage-1 Plausibility Prior (`DROP`)

## Executive Verdict

- **Overall Wave 32A Verdict: `DROP` (both `casmi26-{vt0,vtlp,vtpid}` attachment in Phase 1 AND `Clean-LP Full` Stage-1 Top-25 admission reranking in Phase 2). Zero production code or `main` files were modified.**
- **Phase 1 (`0.0 CU`) — Attaching `ishankarnick/casmi26-{vt0,vtlp,vtpid}` (`4.669 GiB` total) to our pipeline: `DROP`.**
  - Our merged `w30a U3_B2_bio` (`149.3 MiB`, `277` pure-biogenic 1-step reactions on `1,113,305` clean Tier-0/1 parents) already contains **`76.2%`** of `VT0`'s unique SMILES and beats `VT0` solo by **`+17.5%`** on `3A` pool recall (`50.81%` vs `33.28%`) and **`+14.8%`** on `3B` `regime_blind` pool recall (`37.28%` vs `22.47%`).
  - Adding `VT0` (`±5 ppm`, excluding our held-out `final_slice_t1.txt` parents) adds **`+596k` decoy rows (`+14.5%` candidate bloat)** for only **`+3 / 1,175` (`+0.26%`)** net-new clean `3B` pool hits (`+0` on Enveda 105, `+0` on TIMS Bench 13, `+0` from missing clean parents). In Stage-1 (`ens4 + H1`), the clean union hurts (`3A MRR@25 Δ = -0.00267 [-0.00565, -0.00029]`; `3B R@25 Δ = -0.00085 [-0.00406, +0.00200]`).
  - `vtpid` gives exact **`+0.00000`** Stage-1 `R@25` and **`+0.00000`** Stage-2 lift because `w30a`'s `lib_consensus.npz` (`499,450` consensus spectra) already scores our Tier-0/1 parents directly (`99.29%` of `casmi26-v2-pool` is already in `w30a`).
  - Pre-trained `vtlp` overlaps `320 / 1,175` `dev_2_3` molecules in its positive training set (`tr_pos`) and `136` `final_slice_t1.txt` structures. On those `320` in-sample molecules `vtlp_g1` jumped `+0.03125` (`3A R@25`), while on the **`855` strictly held-out molecules (`vtlp_strictly_heldout_855`, including `105 / 105` Enveda)** it gave **`+0.00000` `R@25`** and **`-0.00164` `MRR@25` (`3B`)**.
- **Phase 2 (`~0.70 CU` own Colab T4; `1.96 CU` combined account delta incl. concurrent Wave 31A L4) — Wiring zero-leakage strict `T < 0.72` `Clean-LP Full` as a Stage-1 Top-25 admission reranker atop `w30a U3_B2_bio` feeding frozen `MV.V2_U3B2_C1_STAGE2_WEIGHTS`: `DROP`.**
  - Although strict `T < 0.72` `Clean-LP Full` lifted Stage-1 `3B R@25` (`+0.00936` `top400` / `+0.01021` `all`, `+12/-0`) and standalone Stage-2 `3B MRR@25` (`+0.00334 [+0.00025, +0.00670]` `top400` / `+0.00369 [+0.00087, +0.00691]` `all`; `Real-NP 637` `+0.00548` / `+0.00536`, CI > 0), **coupled `boardsim_ac dev_2_3` (`base_0501`, `n_boot = 10,000`, `4/4` `w30a` parity = `0.00000`) failed to clear noise in ALL `4/4` placement modes (`0/8` arm × mode tests with `95% CI > 0`)**:
    - **PRIMARY `v2_u3b2_c1_r2r3_t30_raw` (`KEEP1`, `n_r1=0, n_tail=0`):**
      - Production-feasible **`clean_lp_top400`** (`+77s` Kaggle CPU): `canon_m7 = 0.50953` vs `0.50946` (**`+0.00007 [-0.00015, +0.00094]`**), **`probe2_honest = 0.50795` vs `0.50788` (`+0.00007`)**, `22W / 31L`, `Class 3A = -0.00165 (4W/16L)`, `Class 2B = -0.00017 (0W/12L)`, `Enveda = +0.00000 (0W/0L)`, `TIMS Bench = +0.00000 (0W/0L)`. Also regresses **`-0.00055 [-0.00199, +0.00037]`** with **`H_top1 = 5`** in `sufmax2_flag` / `frnt`!
      - Full-pool **`clean_lp_all`** (`+11.8 min` Kaggle CPU): `canon_m7 = 0.50980` vs `0.50946` (**`+0.00034 [-0.00009, +0.00049]`**), **`probe2_honest = 0.50821` vs `0.50788` (`+0.00034`)**, `23W / 29L`, `Enveda = +0.00000`, `TIMS Bench = +0.00000`, `boardsim Class 3B strictly-novel (n=821) = -0.00006 [-0.00079, +0.00056]` (`3W/6L`).
    - **Why it failed on coupled `boardsim_ac`:** Admitting chemically cleaner candidates in Stage-1 simultaneously admits harder, more plausible virtual decoys into the Top-25 slate (`3B` Stage-2 `R@1` barely moved: `282 -> 282` `top400` / `283` `all`; `3A R@1`: `420 -> 417 / 420`), increasing `n_obs_inserted` (`1,516 -> 1,551 / 1,530`) and incurring slight `Class 2B` displacement without raising `Enveda` or `TIMS Bench`. See Section 7.

---

## 1. Provenance, Compliance & Kaggle Attachment Feasibility (`step1`)

Audited from `ishankarnick/casmi26-{vt0,vtlp,vtpid}`, `ahmedberatozer/casmi26-v2-pool`, `ishankarnick/casmi26-vt-training-code` (MIT license), and `cosmorin` Stage-16 `cell_34_unpacked_0.py` (`vt_core.py`, `vt_runner.py`). All `.npy`/`.npz` files were verified `allow_pickle=False`; zero downloaded scripts were executed; zero CASMI, `sealed_1_3`, or `final_slice_t1.txt` queries were read.

| Dataset | Format & Size | Rows / Schema | `other_data.md` Status |
|---|---:|---|---|
| `ishankarnick/casmi26-vt0` | `4.225 GiB` (6 `.npy` + `vt_tf_names.json`) | `47,702,392` 1-step derivatives (`98.91%` `n_par==1`, `45` `derive.py` transforms) | **Permitted** (`CC-BY-NC-SA-4.0`, threads 741857/745072/748882/757309/761952; 0 NIST, 0 vendor libs, 0 spectra) |
| `ishankarnick/casmi26-vtlp` | `0.267 GiB` (3 `float16` `.npy`: `e1`, `g1`, `j1`) | 4-model blend (`g1` LightGBM + `m1/m3/m4` MLPs) trained on `v2-pool` positives + RDKit `NP_Score` | **Permitted** (MIT training code published), **but overlaps `320` `dev_2_3` & `136` `final_slice_t1` keys** |
| `ishankarnick/casmi26-vtpid` | `0.178 GiB` (`vt_pid.npy`, `int32`) | First parent index into `casmi26-v2-pool` (`710,701` parents) | **Permitted**; `31,135` (`0.0653%`) VT0 rows trace to `488` `final_slice_t1.txt` parents |
| **Total Direct Kaggle Attach** | **`4.669 GiB`** (`0.0 MB` upload cost) | `mmap_mode='r'` binary search: `13.87 ms` / `1,175` mols; decode: `3.19 ms/mol` | **Feasible to attach, but scientifically `DROP`ped (Sections 2–4)** |

### Two Critical Benchmark Findings from Provenance Audit

1. **Parent Overlap with `w30a`:** `705,624 / 710,701` (`99.29%`) of `casmi26-v2-pool` (`436,515` COCONUT + `248,440` train + `25,746` LOTUS) are already inside `w30a`'s `clean_parents.parquet` (`1,113,305` parents; `0` `final_slice_t1` overlap). Of the `5,077` missing parents, `488` are `final_slice_t1.txt` (intentionally excluded by us).
2. **`in_pool < 0` Drop Artifact in Literal `casmi26-vt0`:** `export_tier.py` dropped all `252,141` `in_pool >= 0` rows (derivatives already present in `v2-pool`). Because **`1,175 / 1,175` (`100.00%`)** of `boardsim_ac dev_2_3` true answers are in `v2-pool`, literal `casmi26-vt0` excludes `dev_2_3` true answers by construction (`1 / 1,175` exact SMILES, `62 / 1,175` tautomer-key hits). On hidden-test Class-3 molecules (`in_pool < 0`), `VT0` retains them. Therefore, we built an exact **pre-drop `VT0` reconstruction** using the exact 45 `derive.py` transforms on `v2-pool` (including forward pre-enumeration of the 6 unconstrained cleavage SMARTS `dehexose`, `depentose`, `dedeoxyhexose`, `demalonyl`, `desulfate`, `deprenyl`).
   - **Exact 20-molecule stratified verification vs literal `casmi26-vt0`:** **`32,144 / 32,144`** unique `ik14` matches (**`1.00000` recall, `1.00000` precision, `0` missed, `0` extra**).
   - **Exact `3B` (`regime_blind`) hygiene:** `max_surviving_3b_parent_tanimoto = 0.719512 < 0.72` (exact `w30a` rule).
   - **Pure-Numba zero-pickle `model_g1.txt` verification on `2,000` literal `VT0` rows:** Pearson `r(pred, vt_lp_g1) = 0.98454` (`MAE = 0.2369`), `r(pred, vt_lp_e1) = 0.92029`.

---

## 2. Honest `3A` & `3B` Pool Recall & Complementarity vs `w30a U3_B2_bio` (`step2`)

Measured on `boardsim_ac dev_2_3` (`1,175` mols) comparing merged `w30a U3_B2_bio` (`277` rxns, `3,500` cands/mol) against exact pre-drop `VT0` (`native [-3.0, +4.6] ppm`: `1,837` cands/mol; `±5 ppm`: `2,166` cands/mol).

| Cohort (`n`) | Cond | `w30a U3_B2_bio` | `VT0` (`native`) | `VT0` (`±5ppm`) | Union (`±5ppm`) | Net-New Raw (`±5ppm`) | **Net-New Clean (non-`t1`)** | `w30a`-Only (VT0 missed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All `dev_2_3` (`1,175`)** | `3A` | **597 (50.81%)** | 370 (31.49%) | 391 (33.28%) | 612 (52.09%) | +15 (+1.28%) | **+11 (+0.94%)** | **+221** |
| **Real-NP (`637`)** | `3A` | **435 (68.29%)** | 284 (44.58%) | 292 (45.84%) | 440 (69.07%) | +5 (+0.78%) | **+2 (+0.31%)** | **+148** |
| Enveda (`105`) | `3A` | **101 (96.19%)** | 89 (84.76%) | 90 (85.71%) | 101 (96.19%) | +0 (0.00%) | **+0 (0.00%)** | +11 |
| TIMS Bench (`13`) | `3A` | **13 (100.0%)** | 13 (100.0%) | 13 (100.0%) | 13 (100.0%) | +0 (0.00%) | **+0 (0.00%)** | +0 |
| GNPS-COCO (`519`) | `3A` | **321 (61.85%)** | 182 (35.07%) | 189 (36.42%) | 326 (62.81%) | +5 (+0.96%) | **+2 (+0.39%)** | +137 |
| GNPS-Analog (`538`) | `3A` | **162 (30.11%)** | 86 (15.99%) | 99 (18.40%) | 172 (31.97%) | +10 (+1.86%) | **+9 (+1.67%)** | +73 |
| **All `dev_2_3` (`1,175`)** | **`3B`** | **438 (37.28%)** | 254 (21.62%) | 264 (22.47%) | 447 (38.04%) | +9 (+0.77%) | **+3 (+0.26%)** | **+183** |
| **Real-NP (`637`)** | **`3B`** | **360 (56.51%)** | 225 (35.32%) | 232 (36.42%) | 368 (57.77%) | +8 (+1.26%) | **+3 (+0.47%)** | **+136** |
| Enveda (`105`) | `3B` | **92 (87.62%)** | 72 (68.57%) | 73 (69.52%) | 92 (87.62%) | +0 (0.00%) | **+0 (0.00%)** | +19 |
| TIMS Bench (`13`) | `3B` | **13 (100.0%)** | 13 (100.0%) | 13 (100.0%) | 13 (100.0%) | +0 (0.00%) | **+0 (0.00%)** | +0 |
| GNPS-COCO (`519`) | `3B` | **255 (49.13%)** | 140 (26.98%) | 146 (28.13%) | 263 (50.67%) | +8 (+1.54%) | **+3 (+0.58%)** | +117 |
| GNPS-Analog (`538`) | `3B` | **78 (14.50%)** | 29 (5.39%) | 32 (5.95%) | 79 (14.68%) | +1 (+0.19%) | **+0 (0.00%)** | +47 |

### Root-Cause Autopsy of Net-New `VT0` Hits

- **`3A` (`15` raw net-new):** `4` came solely from `final_slice_t1.txt` parents; `8` came from missing `src=1` (train) bile-acid ester parents in `GNPS-Analog` (`0` in Enveda/TIMS Bench); `3` came from slightly narrower SMARTS in `w30a`.
- **`3B` (`9` raw net-new):** **`6 / 9` came solely from `final_slice_t1.txt` parents!** Only **`3 / 1,175` (`+0.26%`)** are clean non-`t1` net-new hits — all 3 in `GNPS-COCO` from narrower SMARTS (`2` vinylic `hydroxyl_ch`, `1` amide `hydrogenate_CO`). **`0` came from missing clean parents; `0` came from the 2 `derive.py` transforms lacking delta matches in `w30a` (`carboxyl_CH3`, `amine_c`); `0` came from Enveda or TIMS Bench.**

---

## 3. Stage-1 Scoring Synergy & `vtlp` Leakage Dissection (`step3b`, `n_boot = 10,000`)

Exact parity verified against merged `w30a U3_B2_bio` baseline (`max_abs_diff = 0.00000`):
- `w30a U3_B2_bio` `3A`: `R@25 = 0.44426`, `MRR@25 = 0.32184` (`Real-NP 637`: `0.64207` / `0.49170`; `Enveda`: `0.95238` / `0.81911`; `Held-out 855`: `0.35556` / `0.26445`).
- `w30a U3_B2_bio` `3B` (`regime_blind`): `R@25 = 0.32000`, `MRR@25 = 0.20920` (`Real-NP 637`: `0.50863` / `0.34233`; `Enveda`: `0.81905` / `0.60076`; `Held-out 855`: `0.25263` / `0.17299`).

### 3A. `VT0` Solo Ranking (`±5 ppm`)

| `VT0` Solo Ranker | `3A` All `R@25` / `MRR` | `3A` Enveda `R@25` | `3B` All `R@25` / `MRR` | `3B` Real-NP `R@25` | `3B` Enveda `R@25` | `3B` Held-out 855 `R@25` |
|---|---:|---:|---:|---:|---:|---:|
| `heuristic + vtpid` (0-NN) | 0.2323 / 0.1257 | 0.8000 | 0.1438 / 0.0724 | 0.2402 | 0.5524 | 0.0819 |
| `vtlp_g1 + vtpid` (0-NN) | 0.2681 / 0.1424 | 0.8476 | 0.1651 / 0.0747 | 0.2716 | 0.5905 | 0.0901 |
| `ens4 + H1 + clean_lp_struct + vtpid` | 0.2928 / 0.2039 | 0.8571 | 0.2009 / 0.1323 | 0.3344 | 0.6571 | 0.1041 |
| `ens4 + H1 + vtlp_g1 + vtpid` | 0.3064 / 0.2197 | 0.8571 | 0.2017 / 0.1408 | 0.3360 | 0.6667 | 0.1053 |
| **Merged `w30a U3_B2_bio` (Ref)** | **0.4443 / 0.3218** | **0.9524** | **0.3200 / 0.2092** | **0.5086** | **0.8190** | **0.2526** |

### 3B. Union `U3_B2_bio ∪ VT0` vs `U3_B2_bio` Only (`0` Extra Candidates) — Paired Δ vs `w30a U3_B2_bio`

| Arm (`cands/mol` in `3A`) | `3A` All `R@25` Δ `[95% CI]` | `3A` All `MRR` Δ | `3B` All `R@25` Δ `[95% CI]` | `3B` All `MRR` Δ `[95% CI]` | `3B` Real-NP `R@25` Δ | `3B` Enveda `R@25` Δ | `3B` Held-out 855 `R@25` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Union (clean non-t1) 14f`** (`4,007`) | `+0.00085 [-0.00398,+0.00511]` | **`-0.00267`** `[-0.00565,-0.00029]` | **`-0.00085`** `[-0.00406,+0.00200]` | `-0.00124 [-0.00304,+0.00035]` | `+0.00157` | `+0.00000` | `-0.00117` |
| `Union (clean non-t1) + clean_lp_struct + vtpid` (`4,007`) | `+0.00000 [-0.00506,+0.00592]` | `+0.00235` | `+0.00085 [-0.00509,+0.00574]` | `+0.00527 [+0.00022,+0.01107]` | `+0.00157` | `+0.00952` | `+0.00000` |
| `U3_B2_bio + vtpid_only` (`3,500`) | `+0.00000 [+0.00000,+0.00000]` | `-0.00006` | `+0.00000 [+0.00000,+0.00000]` | `-0.00010 [-0.00029,+0.00000]` | `+0.00000` | `+0.00000` | `+0.00000` |
| `U3_B2_bio + rdkit_npscore_only` (`3,500`) | `+0.00000 [-0.00502,+0.00497]` | `-0.00258` | `+0.00000 [-0.00347,+0.00340]` | `+0.00336` | `+0.00000` | `+0.00000` | `+0.00000` |
| `U3_B2_bio + vtlp_g1 (overlap only)` (`3,500`) | `+0.00851 [-0.00101,+0.01697]`* | `+0.00879`* | `+0.00000 [-0.00798,+0.00688]` | `+0.00942`* | `+0.00000` | `+0.00000` | **`+0.00000`** (`MRR -0.00164`) |
| `U3_B2_bio + clean_lp_struct (0-leak)` (`3,500`) | `+0.00255 [-0.00097,+0.00690]` | `+0.00226` | `+0.00340 [-0.00100,+0.00713]` | **`+0.00624 [+0.00124,+0.01207]`** | `+0.00314` | `+0.00952` | `+0.00234` |
| **`U3_B2_bio + clean_lp_full (0-leak, ALL)`** (`3,500`) | **`+0.00766 [+0.00253,+0.01248]`** | `+0.00239` | **`+0.01021 [+0.00431,+0.01544]`** | **`+0.00593 [+0.00040,+0.01264]`** | **`+0.01256 [+0.00477,+0.02171]`** | **`+0.00952`** | **`+0.00819 [+0.00266,+0.01432]`** |
| **`U3_B2_bio + clean_lp_full (Top-400 rerank)`** (`379` scored) | **`+0.00936 [+0.00284,+0.01578]`** | `+0.00328` | **`+0.00851 [+0.00202,+0.01437]`** | **`+0.00698 [+0.00170,+0.01352]`** | **`+0.00942`** | **`+0.00952`** | **`+0.00819`** |

\* **Smoking-gun proof of `vtlp_g1` leakage:** Splitting `dev_2_3` into the `320` queries inside `vtlp tr_pos` vs the `855` strictly held-out queries shows `vtlp_g1` gained **`+0.03125` `3A R@25` / `+0.03897` `3B MRR`** on the `320` in-sample molecules and **`+0.00000` `R@25` / `-0.00164` `3B MRR`** on the `855` held-out molecules (`-0.01598` on Enveda `3B MRR`). By contrast, our zero-leakage `clean_lp_full` gains cleanly on **both** splits (`Held-out 855`: `3A R@25 +0.00702`, `3B R@25 +0.00819 [+0.00266, +0.01432]`).

### Why `Clean-LP Full` Works Mechanistically

In `clean_lp_full`'s feature importances, **`log1p_nt0` (`32.8%`)**, **`any_t0` (`14.0%`)**, **`n_vinyl_oh` (`7.6%`, `#1` structural feature at `13.3%` in struct-only)**, **`best_lo` (`7.2%`)**, **`any_vng67` (`4.2%`)**, **`n_ketone` (`3.6%`)**, **`n_enol_ether` (`1.7%`)**, **`rot` (`1.5%`)**, **`n_halogen` (`1.5%`)**, and **`np_conf` (`1.4%`)** dominate. Single-step SMARTS reactions inevitably synthesize chemically unstable enols (`n_vinyl_oh`), enol ethers (`n_enol_ether`), and non-NP-like isomers alongside true natural products; our linear 14-feature Stage-1 ranker had zero structural plausibility filter, whereas `clean_lp_full` filters those decoys cleanly (`+12` gained / `-0` lost in `3B` Top-25 across all `1,175` molecules!).

---

## 4. Stage-2 (`0.0 CU`) Replay on Fixed `w30a U3_B2_bio` Top-25 (`step3b`)

Holding the Top-25 candidate set fixed at `w30a U3_B2_bio`'s existing Stage-1 Top-25 (`0.0 CU`, reusing `w30a`'s verified Colab-T4 `top25_U3_B2_bio_neural_scores_dev23.parquet` atop `w27a` on `base_0501`):

- **Standalone Stage-2 `C1` MRR@25:** `u3b2_plus_lp_full_22f` lifts `3A ALL = 0.38147 -> 0.38592` (`+0.00444 [-0.00012, +0.00852]`, `Enveda +0.02154`) and `3B ALL = 0.26512 -> 0.26881` (`+0.00369 [-0.00013, +0.00856]`, `NP637 +0.00562`). `u3b2_plus_vt_ps_22f` is exact `+0.00000`.
- **Coupled `boardsim_ac` (`base_0501`, `H_top1 = 0` everywhere):**
  - On `v2_u2_c1_sufmax2_k1`: `u3b2_plus_lp_full_22f` improves `canon_m7 = 0.51086 -> 0.51104` (`+0.00018`), `NP3B = +0.00155 [+0.00030, +0.00312]`, `Enveda = +0.00019`, `TIMS Bench = +0.00000`.
  - On `v2_u2_c1_sufmax2_frnt` / `flag`: adding an uncalibrated `c_lp_full` (`w = 0.859`) changes the Stage-2 `C1` score gap `gap_sc` used by Rank-1 promotion, slightly lowering `canon_m7` (`0.51579 -> 0.51544`, `-0.00035 [-0.00091, +0.00121]`).
  - **Actionable Phase-2 design rule:** Deploy `Clean-LP Full` strictly as a **Stage-1 Top-25 admission ranker** feeding **`w30a + w27a`'s frozen Stage-2 `C1` weights** (`0` Rank-1 gap distortion, while admitting `+10..12` net-new true Class-3B answers into Stage-2!).

---

## 5. Phase-2 Sizing, 6-Cache Reuse & Kaggle `2× T4` Budget (`step3b`, `step3c`)

Verified against all 6 existing `mass_vnp` neural caches (`w19a` `61,805`, `w20c` `32,428`, `w23b` `31,349`, `w24b` `31,078`, `w26b` `37,842`, `w30a` `37,089`; note `w29a` has no `mass_vnp` cache yet):

| Phase-2 Candidate | Full Top-25 Union Pairs | 6-Cache Reused (%) | Net-New Pairs (Uniq SMILES) | Colab T4 Delta Time (CU) | Added Asset Size | Added Kaggle 4-Core CPU (1,200 mols) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`U3_B2_bio + clean_lp_full` (`Top-400` rerank)** | ~31,200 | ~94.8% | ~1,600 | ~19m (`0.38–0.63 CU`) | **`+1.241 MiB`** UBJSON (`150.6 MiB < 175 MiB`) | **`+77.0s` (`+1.28 min` -> `4.50 h`)** | **PRIMARY `GO`** |
| **`U3_B2_bio + clean_lp_full` (`ALL`)** | 31,224 | 29,543 (`94.62%`) | 1,681 (1,646) | `19.6m` (`0.39–0.64 CU`) | `+1.241 MiB` UBJSON | `+711.0s` (`+11.8 min` -> `4.68 h`) | **ALT `GO`** |
| `U3_B2_bio + clean_lp_struct` (`ALL`) | 31,290 | 30,121 (`96.26%`) | 1,169 (1,155) | `18.2m` (`0.36–0.59 CU`) | `+1.1 MiB` UBJSON | `+711.0s` | Weaker (`+0.0034` 3B) |
| `Union clean non-t1 14f` (`VT0` attach) | 31,345 | 29,470 (`94.02%`) | 1,875 (1,847) | `20.2m` (`0.40–0.66 CU`) | `+4.669 GiB` public attach | `+0.6 min` + `+14.5%` Stage-1 bloat | **`DROP`** (`-0.00085` 3B) |

## 6. Phase-2 Prep Complete (`0.0 CU` Local CPU — Strict `T < 0.72` Leak-Free, Ready for Opus R2 Pre-GPU Audit)

All Phase-2 scoring, strict `T < 0.72` hygiene, pure-RDKit parity, and coupled-evaluation checks are verified locally at `0.0 CU` (zero Colab VMs allocated, zero production files modified):

1. **Blocker-1 Fix — Strict `T < 0.72` Training-Positive Filtering in Every Fold (`0..4`):**
   - In every fold `f in 0..4`, every training positive (`y = 1`) with Morgan `r=2, 2048` `Tanimoto >= 0.72` to ANY held-out answer in fold `f` (`primary_smiles` + all `U3` answer SMILES) is stripped before training, with hard programmatic assertion `max_train_pos_to_val_ans_tanimoto < 0.72` in all 5 folds (`100–131` positives dropped/fold; max surviving Tanimoto across all 5 folds = **`0.719298 < 0.72` PASS**; mean OOF clean-NP AUC = `0.94534`).
   - **TRUE `T < 0.72` Leak-Free Stage-1 Lift (`n_boot = 10,000`, `0.0 CU` Self-Gate = `PASS` for BOTH arms!):**
     - **`clean_lp_top400` (`+77s` Kaggle CPU, `1.17–1.19 MiB` UBJSON):** `3A R@25 = +0.00766 [+0.00253, +0.01248]` (`+10/-1`), **`3B R@25 = +0.00936 [+0.00298, +0.01530]` (`+12/-1`)**, `3B MRR = +0.00660 [+0.00163, +0.01288]`, **`Real-NP 637 3B = +0.01099 [+0.00160, +0.02154]`**, `Enveda 3B = +0.00952`, `TIMS Bench 3B = +0.00000`.
     - **`clean_lp_all`:** `3A R@25 = +0.00766 [+0.00253, +0.01248]` (`+10/-1`), **`3B R@25 = +0.01021 [+0.00431, +0.01544]` (`+12/-0`, zero regressions!)**, `3B MRR = +0.00668 [+0.00124, +0.01355]`, **`Real-NP 637 3B = +0.01256 [+0.00477, +0.02171]`**, `Enveda 3B = +0.00952`, `TIMS Bench 3B = +0.00000`.
     - **Near-Analogue vs Strictly-Novel `3B` Split** (`Pool-3A 597`: `160` formerly near-analogue vs `437` strictly novel; `Pool-3B 438`: `113` near vs `325` novel; `All 1,175`: `225` near vs `950` novel):
       - `clean_lp_top400`: `All 950 strictly-novel 3B R@25 = +0.00632 [+0.00107, +0.01235]` (`Pool-3B 325 novel = +0.01846 [+0.00307, +0.03614]`); `All 225 formerly-near = +0.02222 [+0.00000, +0.04930]`.
       - `clean_lp_all`: `All 950 strictly-novel 3B R@25 = +0.00737 [+0.00230, +0.01286]` (`Pool-3B 325 novel = +0.02154 [+0.00637, +0.03835]`); `All 225 formerly-near = +0.02222 [+0.00775, +0.04412]`.
2. **Pure-RDKit Zero-Pickle Feature Parity (`MASS_SPEC_DISABLE_FAST_CHEM=1`):**
   - [clean_lp_features.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/clean_lp_features.py) computes all 61 `Clean-LP Full` features purely with RDKit, loading Ertl's public NP-Score table from a zero-pickle `allow_pickle=False` `.npz` (`np_fscore.npz`, `1.24 MB`, `266,104` fragments) and XGBoost models via UBJSON `Booster.load_model()` (`1.171–1.193 MiB` per fold).
   - Isolated subprocess verification with `MASS_SPEC_DISABLE_FAST_CHEM=1` over 500 diverse `U3_B2_bio` SMILES ([phase2_clean_lp_parity_and_top25_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_clean_lp_parity_and_top25_report.json)): `fast_chem_module_loaded = False`, `np_fscore_zero_pickle_vs_rdkit_max_abs = 0.0`, `lp52_max_abs_diff = 0.0`, `x61_max_abs_diff = 0.0`, `ubjson_margin_max_abs_diff = 0.0` (**ALL PASS**).
3. **Fail-Closed 6-Cache Union Delta Pack (`clean_lp_top400 ∪ clean_lp_all` in ONE T4 pass):**
   - Adding `clean_lp_all` (`1,622` net-new) alongside `clean_lp_top400` (`1,716` net-new) adds only **`+227 < 500`** extra net-new pairs -> packed **both** arms in one pass!
   - **15/15 6-way pointwise invariance pairs** (`W19A + W20C + W23B + W24B + W26B + W30A`, pinned in [phase2_cache_manifest.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_cache_manifest.json)): `max_abs = 0.000e+00`, `nan_mis = 0`.
   - **Union totals** ([phase2_delta_pack_manifest.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_delta_pack_manifest.json)): `32,747` pairs, **`30,804` cached (`94.07%`)**, **`1,943` net-new pairs** + **`280` 10-mol parity overlap rows covering all 6 caches** (`w19a: 132, w20c: 67, w23b: 12, w24b: 13, w26b: 9, w30a: 47`) = **`2,223` delta pass pairs (`2,181` unique SMILES)**.
   - **4/4 fresh slate-matched `F7-AnaCross` bundles** (`anacross_t400_3a/3b`, `anacross_all_3a/3b`): all `t72_violations = 0`; blind tarball `phase2_delta_data.tar.gz` (`111.10 MB`, SHA `623fe3b18636fdb2`, `0` truth columns).
4. **Fresh Option-A Local CPU `ens4` Pre-Score, 1-Mol Parity Smoke, & Colab `T4` Dry-Run (`0.0 CU`):**
   - Fresh local CPU `ens4` pre-score on the `2,223` strict `T < 0.72` delta pairs ([phase2_local_ens4_prescore_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_local_ens4_prescore_report.json)): **`5/5` PASS** across all `280` 10-mol parity rows across all 6 caches (`max_abs <= 4.89e-6`, `r = 1.00000000`), trimming **`1,619.51 MiB`** from Colab upload.
   - Local 1-mol Stages 1–5 CPU parity smoke ([phase2_local_parity_smoke.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_local_parity_smoke.json), 10 scans pos+neg): **`10/10` PASS** (`rk_* <= 1.63e-6`, `fiora_hybrid max_abs=1.01e-7 r=1.000000`, `flare_v1/v2 r>=0.999993`, `g2_hybrid r=0.999996`, `w13_h2 r=0.999999`, `w13_h1 r=1.000000`).
   - Colab `T4` `--dry-run` ([phase2_colab_dryrun_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_colab_dryrun_report.json)): `-s w32a-clean-lp-p2`, `--gpu T4` (never touches Wave 31A's L4), `12` upload files / **`1,370.53 MiB`**, `timeout = 3600s`, `max_cu_budget = 2.0 CU`, est. **`~23.4 min` (`0.47–0.77 CU`)**, guaranteed `colab stop -s w32a-clean-lp-p2` in `try/finally`, `0.0 CU` spent.
5. **Blocker-2 Fix — Independent `4/4` `w30a` Baseline Parity Assertion (`phase2_eval_clean_lp.py --dry-run-synthetic`, `0.0 CU`):**
   - Strictly evaluates `Clean-LP Full` as a **Stage-1 Top-25 admission ranker feeding frozen `MV.V2_U3B2_C1_STAGE2_WEIGHTS`** on PRIMARY `base_0501` across all 4 modes, reporting **both `canon_m7` and `probe2_honest_canon_m7`**.
   - **ALL 4/4 exact `0.00000` `w30a U3_B2_bio` baseline parity assertions PASS** ([phase2_eval_clean_lp_dryrun.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_eval_clean_lp_dryrun.json)):
     - `v2_u3b2_c1_r2r3_t30_raw = 0.50946` (`probe2_honest = 0.50788`, `n_r1 = 0`, `n_tail = 0`, `H1 = 0`) — independently verified via literal `MV.score_stage2_c1_centered` (`7.1e-15` max diff) + `MV.place_mass_vnp_keep1` with **`0/8,000` obs mismatch** (audited legacy `MV.V2_U2_C1_STAGE2_WEIGHTS` = `0.50929`, `probe2_honest = 0.50775`).
     - `v2_u2_c1_sufmax2_k1 = 0.51080` (`probe2_honest = 0.50921`, `diff = 0.0`), `v2_u2_c1_sufmax2_flag = 0.51564` (`probe2_honest = 0.51246`, `diff = 0.0`), `v2_u2_c1_sufmax2_frnt = 0.51573` (`probe2_honest = 0.51256`, `diff = 0.0`).

## 7. Phase 2 Real Colab `T4` Scoring & Coupled `boardsim_ac dev_2_3` Evaluation (`DROP`)

Following Opus 5.5 high R2 Pre-GPU Audit **`PASS`**, we executed the Colab `T4` delta-scoring run (`-s w32a-clean-lp-p2`, `--gpu T4`, `timeout = 3600s`, `max_cu_budget = 2.0 CU`; Wave 31A's concurrent L4 session was never touched and remained active).

### 7A. Colab `T4` Execution, VM Stop Verification & `16/16` Parity Merge

- **Runtime & CU ledger:** `1,362.8s` GPU compute (`1,662.8s` total wall, `27m43s`); Colab account balance `365.05 -> 363.09 CU` (`1.96 CU` combined delta during concurrent Wave 31A L4 at `2.73 CU/hr`, implying `~0.70 CU` own T4 spend). `-s w32a-clean-lp-p2` stopped immediately in `try/finally` and verified absent via `colab status` (`No active sessions`).
- **`16/16` 6-cache parity merge (`phase2_parity_merge_report.json`):** `ALL PASS` across all `280` 10-mol parity overlap rows (`271` on `T4_caches_5`: `rk_* <= 4.89e-6 r=1.0`, `fiora_hybrid <= 2.38e-7 r=1.0`, `flare_v1/v2 <= 1.19e-7 r=1.0`, `w13_h2 <= 1.37e-6 r=1.0`, `w13_h1 <= 3.05e-5 r=1.0`, `g2_hybrid mean_abs=4.22e-5 r=0.9999997`; `9` on `w26b_L4_only`: `ALL PASS`, `0` NaN mismatches).
- **`4/4` fresh slate-matched `F7-AnaCross` runs:** `P3 blind_max_abs = 0.0` on all 4 slates (`anacross_t400_3a/3b`, `anacross_all_3a/3b`); `32,747` full union pairs (`30,804` cached + `1,943` net-new GPU) merged cleanly into per-arm 43-col neural parquets (`clean_lp_top400`: `31,222` rows; `clean_lp_all`: `31,231` rows).

### 7B. Standalone Stage-2 Frozen `C1` (`MV.V2_U3B2_C1_STAGE2_WEIGHTS`, `1,175` mols)

| Arm (`3B` / `3A` Stage-2 Frozen `C1`) | `R@25` | `R@3` | `R@1` | All `1,175` `MRR@25` Δ `[95% CI]` (`W/L`) | `NP-637` Δ `[95% CI]` | `Enveda 105` Δ | `TIMS 13` Δ | `Novel 950` Δ | `Near 225` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w30a U3_B2_bio` (`3A` Ref) | 522 | 477 | 420 | `0.38522` (base) | `0.57570` | `0.89206` | `0.84615` | `0.36069` | `0.48883` |
| `clean_lp_top400` (`3A`) | 531 | 478 | **417** | `-0.00022 [-0.00294,+0.00307]` (`20/15`) | `+0.00224 [-0.00142,+0.00676]` | `+0.00472` | `+0.00000` | `-0.00231` | `+0.00864` |
| `clean_lp_all` (`3A`) | 531 | 480 | 420 | `+0.00124 [-0.00142,+0.00433]` (`20/14`) | `+0.00293 [-0.00091,+0.00778]` | `+0.00464` | `+0.00000` | `-0.00122` | `+0.01161` |
| `w30a U3_B2_bio` (`3B` Ref) | 376 | 338 | 282 | `0.26650` (base) | `0.42774` | `0.69031` | `0.81624` | `0.25384` | `0.31992` |
| `clean_lp_top400` (`3B`) | 387 | 345 | **282** | **`+0.00334 [+0.00025,+0.00670]`** (`19/8`) | **`+0.00548 [+0.00036,+0.01155]`** | `+0.00628` | `+0.00107` | `+0.00190` | `+0.00940` |
| `clean_lp_all` (`3B`) | 388 | 345 | **283** | **`+0.00369 [+0.00087,+0.00691]`** (`16/7`) | **`+0.00536 [+0.00040,+0.01139]`** | `+0.00618` | `+0.00107` | `+0.00247` | `+0.00884` |

### 7C. Coupled `boardsim_ac dev_2_3` (`base_0501`, `n_boot = 10,000`, `4/4` `w30a` Parity `0.00000` PASS)

Exact baseline parity verified on all 4/4 modes (`abs_diff = 0.0`, including independent `0/8,000` obs mismatch on `v2_u3b2_c1_r2r3_t30_raw`). **Zero of 8 coupled arm × mode tests achieve `95% CI > 0` (`phase2_eval_clean_lp_report.json`):**

| Placement Mode (`base_0501`) | Arm | `canon_m7` (`Δ vs w30a` `[95% CI]`) | **`probe2_honest`** (`Δ vs w30a`) | `C2B` Δ | `C3A` Δ | `C3B` Δ (`Novel 821` / `Near 379`) | `NP-637` Δ | `Ev` / `TB` Δ | `H1` | `W/L` (8k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2_u3b2_c1_r2r3_t30_raw` (PRIMARY `KEEP1`)** | `w30a` Ref | `0.50946` | **`0.50788`** | — | — | — | `0.53543` | — | 0 | — |
| `v2_u3b2_c1_r2r3_t30_raw` | `clean_lp_top400` | `0.50953` (`+0.00007 [-0.00015,+0.00094]`) | **`0.50795` (`+0.00007`)** | `-0.00017` | `-0.00165` | `+0.00334` (`+0.00213` / `+0.00597`) | `+0.00049` | `0.0` / `0.0` | 0 | `22/31` |
| `v2_u3b2_c1_r2r3_t30_raw` | `clean_lp_all` | `0.50980` (`+0.00034 [-0.00009,+0.00049]`) | **`0.50821` (`+0.00034`)** | `-0.00013` | `+0.00079` | `+0.00184` (**`-0.00006`** / `+0.00597`) | `+0.00050` | `0.0` / `0.0` | 0 | `23/29` |
| `v2_u2_c1_sufmax2_k1` (`KEEP1`) | `w30a` Ref | `0.51080` | `0.50921` | — | — | — | `0.54712` | — | 0 | — |
| `v2_u2_c1_sufmax2_k1` | `clean_lp_top400` | `0.51116` (`+0.00036 [-0.00015,+0.00063]`) | `0.50957` (`+0.00036`) | `+0.00007` | `+0.00063` | `+0.00267` (`+0.00095` / `+0.00641`) | `+0.00035` | `+0.00019` / `0.0` | 0 | `71/38` |
| `v2_u2_c1_sufmax2_k1` | `clean_lp_all` | `0.51132` (`+0.00052 [-0.00002,+0.00075]`) | `0.50974` (`+0.00052`) | `-0.00003` | `+0.00135` | `+0.00248` (`+0.00066` / `+0.00641`) | `+0.00038` | `+0.00020` / `0.0` | 0 | `69/23` |
| `v2_u2_c1_sufmax2_flag` (R1 unlocked) | `w30a` Ref | `0.51564` | `0.51246` | — | — | — | `0.55569` | — | 0 | — |
| `v2_u2_c1_sufmax2_flag` | `clean_lp_top400` | `0.51509` (**`-0.00055 [-0.00199,+0.00037]`**) | **`0.51191` (`-0.00055`)** | `+0.00007` | `-0.00100` | `+0.00267` (`+0.00095` / `+0.00641`) | `-0.00027` | `+0.00019` / `0.0` | **5** | `71/43` |
| `v2_u2_c1_sufmax2_flag` | `clean_lp_all` | `0.51631` (`+0.00067 [-0.00002,+0.00094]`) | `0.51313` (`+0.00067`) | `-0.00003` | `+0.00217` | `+0.00248` (`+0.00066` / `+0.00641`) | `+0.00038` | `+0.00020` / `0.0` | 0 | `69/23` |
| `v2_u2_c1_sufmax2_frnt` (R1 unlocked) | `w30a` Ref | `0.51573` | `0.51256` | — | — | — | `0.56093` | — | 0 | — |
| `v2_u2_c1_sufmax2_frnt` | `clean_lp_top400` | `0.51518` (**`-0.00055 [-0.00199,+0.00037]`**) | **`0.51201` (`-0.00055`)** | `+0.00007` | `-0.00100` | `+0.00267` (`+0.00095` / `+0.00641`) | `-0.00030` | `+0.00019` / `0.0` | **5** | `71/43` |
| `v2_u2_c1_sufmax2_frnt` | `clean_lp_all` | `0.51640` (`+0.00067 [-0.00002,+0.00094]`) | `0.51323` (`+0.00067`) | `-0.00003` | `+0.00217` | `+0.00248` (`+0.00066` / `+0.00641`) | `+0.00038` | `+0.00020` / `0.0` | 0 | `69/23` |

*Note on `NP3A`/`NP3B` cohorts:* On PRIMARY `r2r3_t30_raw`, both arms gave `NP3A = +0.00132 [0.0, +0.00348]` (`3W/0L`, Enveda `+0.00318`, TIMS `+0.00000`) and `NP3B = +0.00242 [-0.00040, +0.00567]` (`6W/1L`, Enveda `+0.00318`, TIMS `+0.00000`). On `sufmax2_{k1,flag,frnt}`, `NP3B TIMS Bench` regressed `-0.00242`.

### 7D. Root-Cause Autopsy & Decision (`DROP`)

1. **Why Stage-1 `+12/-0` shrank to `+0.00007` (`top400`) / `+0.00034` (`all`) coupled:** Of the `12` newly admitted `3B` true hits in `clean_lp_all`, only `2` achieved Stage-2 Rank 1 (`4` Rank 2, `1` Rank 3, `5` Ranks 5–22). Meanwhile, replacing unstable-enol decoys with chemically plausible virtual isomers introduced harder virtual decoys into the Top-25 slate, holding standalone Stage-2 `R@1` flat (`3B`: `282 -> 282/283`; `3A`: `420 -> 417/420`, dropping 1 `3A` Rank-1 hit `ev-c55ea06bc5a8b581` out of Top-25) and slightly raising `r2r3_t30_raw` insertions (`1,516 -> 1,551 / 1,530`), causing minor `Class 2B` displacement (`-0.00017 / -0.00013`).
2. **Production verdict (`DROP`):** Production-feasible `clean_lp_top400` (`+77s` Kaggle CPU) is flat (`+0.00007`, `22W/31L`, `Class 3A -0.00165`) on PRIMARY `r2r3_t30_raw` and regresses (`-0.00055`, `H_top1 = 5`) on `flag`/`frnt`. Full-pool `clean_lp_all` requires `~+11.8 min` Kaggle CPU yet still yields sub-noise `+0.00034 [-0.00009, +0.00049]` (`23W/29L`, `Enveda 0.0`, `TIMS 0.0`, `strictly-novel 3B -0.00006`). Neither arm justifies added model/runtime complexity.

### Archived `graveyard.jsonl` Entry (`w32a-vt0-clean-lp-bridge-13dec`)

```json
{"id": "w32a-vt0-clean-lp-bridge-13dec", "date": "2026-12-13", "track": "track2", "idea": "Phase 1: attaching permitted public ishankarnick/casmi26-{vt0,vtlp,vtpid} (4.669 GiB, 47.7M 1-step NP derivatives) to merged w30a U3_B2_bio; Phase 2: zero-leakage strict T<0.72 5-fold OOF Clean-LP Full (61f RDKit/SMARTS NP+unstable-enol + route XGBoost prior, 1.19 MiB UBJSON) as a Stage-1 Top-25 admission reranker (top400 and all) feeding frozen MV.V2_U3B2_C1_STAGE2_WEIGHTS", "verdict": "DROP", "evidence": "Phase 1 (0.0 CU, 20-mol pre-drop VT0 parity 32,144/32,144=1.00000, 0 CASMI/sealed_1_3/t1): w30a U3_B2_bio dominates VT0 solo (3A 50.81% vs 33.28%, 3B 37.28% vs 22.47%); clean non-t1 VT0 union adds +596k decoys for +3/1,175 (+0.26%) clean 3B hits (+0 Enveda/TIMS) and hurts Stage-1 (3A MRR -0.00267, 3B R@25 -0.00085); vtpid gives +0.00000; pre-trained vtlp leaks 320 dev_2_3 queries (+0.00000 R@25 / -0.00164 3B MRR on 855 held-out). Phase 2 (Colab T4 -s w32a-clean-lp-p2, ~0.70 CU own T4 / 1.96 CU combined account delta incl. concurrent Wave 31A L4, 16/16 6-cache parity PASS on 280 rows, 4/4 F7-AnaCross P3=0.0, 4/4 w30a baseline parity 0.00000 incl. 0/8000 obs mismatch, n_boot=10,000, strict max_tan=0.7193<0.72): standalone Stage-2 3B MRR rose +0.00334 [+0.00025,+0.00670] (top400) / +0.00369 [+0.00087,+0.00691] (all), but coupled boardsim_ac base_0501 had 0/8 arm x mode tests with CI>0. On PRIMARY KEEP1 v2_u3b2_c1_r2r3_t30_raw (base 0.50946 / probe2_honest 0.50788): clean_lp_top400 (+77s Kaggle CPU) gave +0.00007 [-0.00015,+0.00094] (honest +0.00007, 22W/31L, C3A -0.00165, C2B -0.00017, Enveda 0.0, TIMS 0.0) and regressed -0.00055 [-0.00199,+0.00037] with H_top1=5 in sufmax2_flag/frnt; clean_lp_all (+11.8m Kaggle CPU) gave +0.00034 [-0.00009,+0.00049] (honest +0.00034, 23W/29L, Enveda 0.0, TIMS 0.0, strictly-novel 3B -0.00006 [-0.00079,+0.00056], 3W/6L) and +0.00052/-0.00002 (k1) / +0.00067/-0.00002 (flag/frnt) with NP3B TIMS -0.00242.", "why_failed": "In Phase 1, w30a U3_B2_bio already covers 99.29% of v2-pool parents and 76.2% of VT0 structures with 277 cleaner reactions. In Phase 2, replacing unstable-enol virtual decoys with chemically cleaner isomers in Stage-1 Top-25 admission simultaneously admits harder plausible virtual decoys into Stage-2, holding standalone Stage-2 R@1 flat (3B 282->282/283, 3A 420->417/420) and slightly raising false insertions under the strict DB-gap gate, so +12/-0 Stage-1 3B R@25 collapses to sub-noise +0.00007..+0.00034 coupled m7.", "rule": "Do not attach casmi26-{vt0,vtlp,vtpid} or add Stage-1 structural-plausibility rerankers atop w30a U3_B2_bio feeding frozen Stage-2 C1; verify Stage-1 Class-3 admission gains end-to-end on coupled probe2_honest r2r3_t30_raw because higher Top-25 recall with flat Stage-2 R@1 does not move leaderboard MRR.", "ref": "pipeline/results/w32a_vt0_mass_vnp_bridge/README.md"}
```

## 8. Artifacts & Scripts

- Phase 1: [step1_audit_vt0_provenance_and_literal.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/step1_audit_vt0_provenance_and_literal.py), [step2_reconstruct_vt0_predrop_and_complementarity.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/step2_reconstruct_vt0_predrop_and_complementarity.py), [step3a_score_vt0_ens4_and_lp_feats.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/step3a_score_vt0_ens4_and_lp_feats.py), [step3b_eval_stage1_stage2_and_sizing.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/step3b_eval_stage1_stage2_and_sizing.py), [step3c_clean_lp_kaggle_feasibility.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/step3c_clean_lp_kaggle_feasibility.py) -> [phase1_vt0_audit_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase1_vt0_audit_report.json), [step3c_clean_lp_feasibility.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/step3c_clean_lp_feasibility.json)
- Phase 2: [clean_lp_features.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/clean_lp_features.py), [phase2_build_clean_lp_top25_and_parity.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_build_clean_lp_top25_and_parity.py), [phase2_build_delta_pack.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_build_delta_pack.py), [phase2_colab_score_delta.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_colab_score_delta.py), [phase2_eval_clean_lp.py](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_eval_clean_lp.py) -> [phase2_cache_manifest.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_cache_manifest.json), [phase2_delta_pack_manifest.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_delta_pack_manifest.json), [phase2_local_ens4_prescore_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_local_ens4_prescore_report.json), [phase2_local_parity_smoke.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_local_parity_smoke.json), [phase2_colab_dryrun_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_colab_dryrun_report.json), [phase2_eval_clean_lp_dryrun.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_eval_clean_lp_dryrun.json), [phase2_parity_merge_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_parity_merge_report.json), [phase2_eval_clean_lp_report.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/phase2_eval_clean_lp_report.json)
- Summary: [summary.json](file:///home/dean/mass-spec-w32a-vt0-mass-vnp-bridge/pipeline/results/w32a_vt0_mass_vnp_bridge/summary.json)
