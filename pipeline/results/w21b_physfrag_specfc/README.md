# Wave 21B (`w21b-physfrag-specfc`): 0-CU Audit of `PhysFrag-v3` and `Spectral-FC` on `0.501`

- **Branch:** `w21b-physfrag-specfc` (base `main` @ `8efb5fec`)
- **Track:** Track 2 / zero-GPU physical & structural inference reranking
- **Anchor Baseline:** Exact `0.501` (`w18_0500_lse_fiora_v2`: `LSE + FIORA v2`), verified to `0.000e+00` max abs diff on `dev04_cube` (`3,370` molecules) and `1.110e-16` on `boardsim_ac dev_2_3` (`m7_probes = 0.502894`, `20 × 400` virtual boards).
- **Compute & Guards:** `0.0 CU` (CPU-only), `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` reads, `0` production files modified (`0` diff in `pipeline/config.py`, `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`), exact `stdR == 1.0` (`max_stdr_err = 5.55e-16`, `0%` prior shrinkage), `weight >= 0`, `MASS_SPEC_DISABLE_FAST_CHEM=1` verified, `P3 stereo == 0.0` verified.
- **Verdicts:**
  - **Arm A (`PhysFrag-v3`):** **`DROP`** at the Phase-0 kill-switch (`1,029` molecules).
  - **Arm B (`Spectral-FC`):** **`DROP`** on both `dev04_cube` strict nested OOF and coupled `boardsim_ac dev_2_3` strict 5-fold cluster-disjoint nested OOF.

---

## 1. Arm A — `PhysFrag-v3` (Zero-Training Physical Fragmentation Matcher)

### Design & Standalone Validation (`1,029` Phase-0 Molecules: `Enveda 168 + TIMS Bench 17 + Public NP 844`)

`PhysFrag-v3` ([`physfrag_v3.py`](physfrag_v3.py)) upgrades legacy `frag2` (`pipeline/isomer_rank/fragments.py`) with pure RDKit + NumPy (`MASS_SPEC_DISABLE_FAST_CHEM=1` safe) and exact stereo-invariance (`P3 stereo == 0.0` via canonical stereo-free SMILES):
1. Continuous exact-mass Gaussian ppm matching (`sigma_ppm = 7.0`, cutoff `20 ppm`) with Stein-Scott peak weighting (`sqrt(intensity) * sqrt(mz)`) across top 48 peaks above 1% floor below `precursor_mz - 1.5 Da`.
2. Bond-depth / dissociation-energy hierarchy (`1-bond labile 1.00 > 1-bond C-C 0.88 > 2-bond hetero-aromatic RDA 0.85 > 2-bond alicyclic ring 0.72 > 2-bond acyclic 0.60/0.48/0.38 > depth-3 deglycosylated aglycone cascade 0.45`). Crucially, allowing 2-bond cuts across heterocyclic aromatic rings captures flavonoid Retro-Diels-Alder ions (e.g., quercetin `${}^{1,3}A^+$` at `m/z 153.0182` matched to `0.23 ppm`, vs `22.99 Da` miss in `frag2`; rutin deglycosylated aglycone `303.0500` and RDA `153.0182` both matched to `< 1 ppm`).
3. Broader H-shift window (`dH in {-2, -1, 0, +1, +2}`) and 14 functional-group-gated neutral-loss cascades (`H2O, 2*H2O, CO, CO2, NH3, CH3OH, C2H2O, HCOOH, SO3, H3PO4, Pentose, Deoxyhexose, Hexose, Glucuronide`) on both precursor and 1-bond fragments.
4. Orthogonal specificity sub-scores (`spec_bg_excess`, `spec_log_pen`, `spec_precision`, `neg_log_complexity`, `frag_llr_ss`) pooled over all `<= 16` scans with `formate_equal` weights (`mean`, `lse10`, `lse15`) across all 10 adducts.

Standalone zero-prior ranking (`82,362` unique SMILES fragmented in `17.2 s`; `696,828` candidate-scan pairs scored in `28.5 s`):

| Solo Scorer (Zero Prior, MRR@25) | `Enveda (168)` | `TIMS Bench (17)` | `Public NP (844)` | `All 1,029` |
|---|---:|---:|---:|---:|
| Legacy `raw_frag_v2` | `0.0770` | `0.0891` | `0.1237` | `0.1155` |
| `PhysFrag-v3 explained_ss (mean)` | `0.1304` | `0.1135` | `0.1770` | `0.1683` |
| `PhysFrag-v3 spec_log_pen (mean)` | `0.1438` | `0.1720` | `0.1890` | `0.1813` |
| `PhysFrag-v3 phys_comb_llr_spec (mean)` | `0.1153` | `0.1835` | `0.1628` | `0.1554` |
| `PhysFrag-v3 phys_comb_prec (lse10)` | **`0.1479`** | `0.1346` | **`0.1938`** | **`0.1853`** |
| `P3 blind` (m/z-shuffled null, `explained_ss`) | `0.0283` | `0.0174` | `0.0259` | `0.0261` |
| Existing `GLACIER v2` (in `0.501`) | `0.5712` | `0.2964` | `0.5150` | `0.5205` |
| Existing `FIORA v2` (in `0.501`) | `0.4557` | `0.5021` | `0.4571` | `0.4576` |
| Existing `sp_0501` combined spectral | `0.7499` | `0.7114` | `0.6316` | `0.6522` |

Within-molecule correlations (`1,029` mols, `mean` pooling): `explained_ss` correlates `r = +0.572` (`rho = +0.528`) with `frag_v2`, `r = +0.452` (`rho = +0.402`) with `GLACIER v2`, `r = +0.459` (`rho = +0.411`) with `FIORA v2`, and `r = +0.535` (`rho = +0.492`) with `sp_0501`.

### Phase-0 Paired Lift vs Exact `0.501` (`stdR == 1.0`, `0%` Prior Shrinkage) -> Kill-Switch `DROP`

| Config (`w >= 0`, `stdR == 1.0`) | `Enveda noref` (`W/L`) | `TIMS Bench noref` | `Public NP noref` `[95% CI]` | `Public NP nolib` |
|---|---:|---:|---|---:|
| `lse10_explained_ss__allSL__w0.03` | `-0.00321` (`0W/2L`) | `+0.00000` | `-0.00023` `[-0.00285, +0.00285]` | `-0.00085` |
| `lse10_spec_bg_excess__allSL__w0.03` | `-0.00321` (`0W/2L`) | `+0.00000` | `-0.00026` `[-0.00288, +0.00283]` | `-0.00087` |
| `mean_frag_llr_ss__allSL__w0.03` | `-0.00321` (`0W/2L`) | `+0.00000` | `-0.00044` `[-0.00341, +0.00282]` | `-0.00065` |
| `mean_spec_log_pen__allSL__w0.03` | `-0.00321` (`0W/2L`) | `+0.00000` | `-0.00051` `[-0.00350, +0.00273]` | `-0.00110` |
| `mean_explained_ss__allSL__w0.10` | `-0.00123` (`1W/3L`) | `-0.00980` | `-0.00165` `[-0.00621, +0.00273]` | `-0.00325` |
| `mean_phys_comb_llr_bg__sameF__w0.03__KEEP1` | `-0.00024` | `+0.00000` | `-0.00004` `[-0.00099, +0.00094]` | `-0.00004` |
| `BLIND_mean_explained_ss__allSL__w0.06` | `+0.00000` | `+0.00000` | `-0.00368` `[-0.00771, -0.00033]` | `-0.00348` |

**Kill-switch verdict (`DROP`):** `PhysFrag-v3` beat legacy `frag_v2` by `+57%` to `+93%` solo (`0.1853` vs `0.1155` MRR@25), confirming that heterocyclic aromatic RDA, glycosidic cascades, Gaussian ppm matching, and Stein-Scott specificity substantially improve rule-based fragmentation physics. However, `0.501` already combines learned forward-physics simulators (`GLACIER v2` `0.5205`, `FIORA v2` `0.4576`) and multi-channel spectral scorers (`sp_0501` `0.6522`) that are `2.5–3.5×` stronger solo and already correlate `r = +0.535` with `PhysFrag-v3`. Blending a `0.185`-MRR zero-training bond cutter into a `0.652`-MRR spectral stack under `stdR == 1.0` strictly hurt both `Enveda` and `Public NP` across all `108` tested configurations (`0` configs passed the non-negative Enveda/TIMS guard). Per the Phase-0 kill-switch, Arm A stopped cleanly here without spending compute on `GNPS` or `boardsim_ac`.

---

## 2. Arm B — `Spectral-FC` (Zero-Prior Formula-Level Spectral Consensus)

### Phase-0 Exact `0.501` Formula Accuracy Diagnostic

| Slice | `n` | Multi-F Shortlist | `F@1` | `F@5` | `F@25` | `R1 wrong & Top-25 right` (`non-prom`) |
|---|---:|---:|---:|---:|---:|---:|
| `dev04 Enveda (noref)` | `168` | `44.0%` | `98.81%` | `98.81%` | `98.81%` | `0` (`0.00%`) |
| `dev04 TIMS Bench (noref)` | `17` | `35.3%` | `100.00%` | `100.00%` | `100.00%` | `0` (`0.00%`) |
| `dev04 Public NP (noref)` | `843` | `40.3%` | `97.98%` | `97.98%` | `98.22%` | `2` (`0.24%`) |
| `dev04 GNPS (noref)` | `2,330` | `71.5%` | `87.98%` | `89.53%` | `90.60%` | `61` (`2.62%`, `59`) |
| `dev04 light <= 348 Da` | `1,114` | `28.5%` | `94.34%` | `94.79%` | `95.06%` | `8` (`0.72%`, `8`) |
| `dev04 heavy > 348 Da` | `2,244` | `78.8%` | `89.48%` | `90.86%` | `91.93%` | `55` (`2.45%`, `53`) |
| `boardsim Class1_twins` | `1,600` | `33.1%` | `100.00%` | `100.00%` | `100.00%` | `0` (`0.00%`) |
| `boardsim Class2A_coconut` | `1,760` | `36.5%` | `96.88%` | `97.78%` | `98.12%` | `22` (`1.25%`, `22`) |
| `boardsim Class2B_unannot` | `1,600` | `49.4%` | `86.12%` | `87.69%` | `88.81%` | `43` (`2.69%`, `37`) |
| `boardsim C2B light <= 348 Da` | `769` | `34.5%` | `92.72%` | `93.63%` | `94.41%` | `13` (`1.69%`, `13`) |
| `boardsim C2B heavy > 348 Da` | `831` | `63.3%` | `80.02%` | `82.19%` | `83.63%` | `30` (`3.61%`, `24`) |
| `boardsim Class3A_1hop` | `1,840` | `65.5%` | `72.01%` | `76.09%` | `78.21%` | `114` (`6.20%`, `109`) |
| `boardsim Class3B_cluster` | `1,200` | `64.6%` | `75.83%` | `80.50%` | `81.25%` | `65` (`5.42%`, `60`) |

### Strict Nested 5-Fold OOF Results (`dev04_cube` & Coupled `boardsim_ac dev_2_3`, `stdR == 1.0`, `0%` Prior Shrinkage)

#### A. `dev04_cube` Strict 5-Fold Nested OOF (`TIMS Bench` 100% Zero-Shot, `noref`)

| Group (`n_formulas >= 2` gated) | `Enveda` | `TIMS Bench` | `Public NP` | `GNPS` | `dev_0_4 noref` `[95% CI]` | `dev_0_4 nolib` |
|---|---:|---:|---:|---:|---|---:|
| `FULL_all` | `+0.00000` | **`-0.00980`** | `+0.00022` | `+0.00011` | `+0.00008` `[-0.00062, +0.00080]` | `+0.00008` |
| `FULL_count_inv` | `+0.00000` | **`-0.00980`** | `+0.00022` | `+0.00011` | `+0.00008` `[-0.00062, +0.00080]` | `+0.00008` |
| `KEEP1_all` (`H_top1 == 0`) | `+0.00000` | **`-0.00980`** | `+0.00029` | `-0.00046` | `-0.00029` `[-0.00060, -0.00000]` | `-0.00029` |
| `KEEP1_count_inv` (`H_top1 == 0`) | `+0.00000` | **`-0.00980`** | `+0.00029` | `-0.00045` | `-0.00029` `[-0.00059, +0.00000]` | `-0.00029` |

#### B. Coupled `boardsim_ac dev_2_3` (`20 × 400`, Cluster-Disjoint 5-Fold Nested OOF, `m7_probes`)

| Group (vs Exact `0.501`) | Consensus (`folds 0..4`) | `m7_probes` `[95% CI]` | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `H_top1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `POST_FULL_all` | `fwd_phys max w0.35` (`3/5`) | **`-0.00101`** `[-0.00223, -0.00005]` | `+0.0001` | `-0.0007` | **`-0.0048`** | `+0.0000` | `+0.0000` | `0.0013` |
| `POST_FULL_count_inv` | `sp_pure max_evd05 w0.35` (`3/5`) | **`-0.00184`** `[-0.00444, -0.00006]` | `-0.0016` | `-0.0025` | **`-0.0038`** | `+0.0000` | `+0.0000` | `0.0027` |
| `PRE_FULL_all` | `sp_pure top3_mean w0.35` (`2/5`) | **`-0.00109`** `[-0.00226, +0.00028]` | `+0.0008` | `-0.0002` | **`-0.0084`** | `+0.0004` | `+0.0003` | `0.0019` |
| `POST_KEEP1_all` | `sp_pure lse_mean_t05 w0.10` (`3/5`) | **`-0.00028`** `[-0.00073, -0.00002]` | `-0.0000` | `-0.0002` | **`-0.0013`** | `+0.0000` | `+0.0000` | `0.0000` |
| `ALL_FULL` | `fwd_phys max w0.35` (`2/5`) | **`-0.00143`** `[-0.00250, -0.00041]` | `+0.0001` | `-0.0007` | **`-0.0080`** | `+0.0000` | `+0.0002` | `0.0018` |
| `ALL_COUNT_INV` | `sp_pure max_evd05 w0.35` (`2/5`) | **`-0.00226`** `[-0.00488, -0.00047]` | `-0.0016` | `-0.0022` | **`-0.0074`** | `+0.0000` | `-0.0002` | `0.0032` |

All 5-seed shuffled-spectrum null controls passed (`<= +0.0002`): on `dev04_cube`, null deltas ranged from `-0.00023` (`KEEP1`) to `-0.00181` (`FULL`); on `boardsim_ac`, null `m7_probes` deltas ranged from `-0.00026` to `+0.00008` (with `null C2B = -0.00131` to `-0.00270`).

### Forensic Root Cause for Arm B (`DROP`)

Under an exact total-variance lock (`stdR == 1.0`, `0%` prior shrinkage), a multi-formula shortlist satisfies `Var(sp) = Var_between_F(sp) + Var_within_F(sp)`. Injecting a pure between-formula consensus term `w * fc(F)` (constant across isomers of each formula) and rescaling total spectral standard deviation back to `std(sp_base)` necessarily **compresses within-formula spectral variance `Var_within_F(sp)` relative to within-formula database priors**.
- On unannotated **`Class 2B`** molecules (where the true molecule has a low masked prior and relies on within-formula spectral separation against annotated same-formula decoys), this compression caused severe losses (`-0.0038` to `-0.0103` across fixed and OOF arms, and `-0.0013` to `-0.0027` even under shuffled-spectrum noise!).
- On **`TIMS Bench`**, the same within-formula compression moved 1 molecule from Rank 2 to Rank 3 (`-0.00980`) even under `KEEP1` at `w = 0.05`.
- Meanwhile, `0.501` already achieves `98.81%` (`Enveda`), `100.00%` (`TIMS Bench`), `97.98%` (`Public NP`), and `96.88%` (`Class 2A`) Top-1 formula accuracy, leaving too few fixable wrong-formula errors to offset within-formula isomer degradation.

---

## 3. Proposed `graveyard.jsonl` Line (For Integrator; Not Edited on `main`)

```json
{"id": "w21b-physfrag-specfc-12dec", "date": "2026-12-12", "track": "track2", "idea": "Two 0-CU zero-training physical/structural upgrades on exact 0.501 (LSE + FIORA v2): (Arm A) PhysFrag-v3 MAGMA-style continuous Gaussian ppm (sigma=7 ppm, cutoff=20 ppm), Stein-Scott mass-weighted, hetero-aromatic RDA + glycosidic cascade + 14-loss functional-group-gated fragment matcher with specificity penalty across <=16 scans and all 10 adducts; (Arm B) Spectral-FC zero-prior formula-level spectral consensus aggregation (max, Blom/EVD count-normalized, top-3, top-20%, LSE-mean) on pure MS2 scores (sp_pure, GLACIER+FIORA) under exact stdR==1.0 (0% prior shrinkage), FULL and KEEP1", "verdict": "DROP", "evidence": "0.0 CU, 0 CASMI reads, 0.000e+00 dev04 parity and 1.11e-16 boardsim_ac parity vs exact 0.501, max_stdr_err=5.55e-16, MASS_SPEC_DISABLE_FAST_CHEM=1 & P3 stereo==0.0 verified. Arm A Phase-0 (1,029 mols: Enveda 168 + TIMS Bench 17 + Public NP 844): PhysFrag-v3 improved standalone solo MRR@25 by +57-93% over legacy raw_frag_v2 (0.1853 vs 0.1155 overall; Enveda 0.1479 vs 0.0770, TIMS 0.1835 vs 0.0891, PubNP 0.1938 vs 0.1237; P3 blind drops to 0.0261; r=+0.535 vs sp_0501), but triggered the Phase-0 kill-switch on top of 0.501: every one of 108 real configs (mean/lse10/lse15, allSL/sameF, FULL/KEEP1, w=0.03..0.15) was strictly negative on Enveda (-0.00024 to -0.00917) and Public NP (-0.00004 to -0.00787) and non-positive on TIMS Bench (+0.00000 to -0.00980). Arm B diagnostic: 0.501 already achieves F@1 98.81% Enveda (0 R1-wrong/T25-right), 100% TIMS Bench, 97.98% Public NP (2), 87.98% GNPS (61), 96.88% Class2A (22), 86.12% Class2B (43; 3.61% heavy C2B). Arm B strict 5-fold nested OOF on dev04_cube: FULL +0.00008 [-0.00062,+0.00080] (Env +0.00000, TIMS -0.00980, PubNP +0.00022, GNPS +0.00011), KEEP1 -0.00029 [-0.00060,-0.00000] (TIMS -0.00980). Coupled boardsim_ac dev_2_3 strict 5-fold cluster-disjoint nested OOF (m7_probes): all 6 OOF groups negative (POST_FULL_all -0.00101 [-0.00223,-0.00005] C2B -0.0048; POST_FULL_count_inv -0.00184 [-0.00444,-0.00006]; PRE_FULL_all -0.00109 [-0.00226,+0.00028] C2B -0.0084; POST_KEEP1_all -0.00028 [-0.00073,-0.00002] C2B -0.0013; ALL_FULL -0.00143; ALL_COUNT_INV -0.00226); all 5-seed null controls passed <= +0.0002.", "why_failed": "(A) Despite beating legacy frag2 by +60% solo via hetero-aromatic RDA and glycosidic cascades, zero-training rule-based fragmentation (0.185 solo MRR) still trails GLACIER v2 (0.521), FIORA v2 (0.458), and sp_0501 (0.652) by 2.5-3.5x while correlating r=+0.535 with sp_0501, so blending it under stdR==1.0 dilutes far stronger learned forward-physics channels. (B) Under exact total-variance locking (stdR==1.0), adding a formula-constant consensus term shifts spectral variance from within-formula to between-formula, compressing within-formula spectral separation against database priors and hammering unannotated Class 2B (-0.0038 to -0.0103) and TIMS Bench (-0.00980) where 0.501 already has 97-100% Top-1 formula accuracy.", "rule": "Do not blend zero-training bond-cutting fragment matchers (<0.20 solo MRR) into 0.501's 0.65-MRR spectral stack, and do not add formula-constant spectral consensus terms under total-shortlist stdR==1.0 variance locks (between-formula variance inflation compresses within-formula spectral contrast and hurts unannotated Class 2B).", "ref": "pipeline/results/w21b_physfrag_specfc/README.md"}
```

---

## 4. Artifacts & Reproducibility

- [`physfrag_v3.py`](physfrag_v3.py) — Pure-RDKit, stereo-invariant `PhysFrag-v3` implementation.
- [`spectral_fc.py`](spectral_fc.py) — Zero-prior `Spectral-FC` implementation with 9 aggregation modes and exact `stdR == 1.0`.
- [`diag_armB_formula.py`](diag_armB_formula.py) -> [`armB_formula_diag.json`](armB_formula_diag.json) — Exact `0.501` formula accuracy diagnostic on `dev04_cube` and `boardsim_ac dev_2_3`.
- [`eval_armA_phase0.py`](eval_armA_phase0.py) -> [`armA_physfrag_report.json`](armA_physfrag_report.json) — Arm A Phase-0 evaluation (`1,029` molecules, solo MRR, correlations, `P3 stereo`, `P3 blind`, paired lift, kill-switch).
- [`eval_armB_specfc.py`](eval_armB_specfc.py) -> [`armB_specfc_report.json`](armB_specfc_report.json) — Arm B full `dev04_cube` (`224` configs + OOF + 5-seed null) and coupled `boardsim_ac dev_2_3` (`130` arms + OOF + 5-seed null).
- [`phase0_diag.json`](phase0_diag.json) — Combined Phase-0 diagnostics for both arms.
- [`summary.json`](summary.json) — Validated `experiment_summary/v1` record.
- [`pipeline/tests/test_w21b_physfrag_specfc.py`](../../tests/test_w21b_physfrag_specfc.py) — Unit tests verifying `P3 stereo == 0.0`, `P3 blind`, `MASS_SPEC_DISABLE_FAST_CHEM=1`, all 10 adducts, flavonoid RDA/glycoside cascades, and `stdR == 1.0` (`0%` prior shrinkage).
