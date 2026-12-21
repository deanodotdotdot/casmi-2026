# Wave 23B (`w23b-mass-vnp-v3-reach`) — Mass-VNP v3 (`C11`): Joint `w22b + w20c` Synergy, Tier-2 PubMed/NP Parents, `+42` NP Reactions & Production-Matched Phase-2 Audit

This experiment evaluates three upgrades strictly on top of shipped Wave 20C (`w20c-mass-vnp-v2`, `5b`) and Wave 22B (`w22b-lib-promotion-guard`, `a4b_dem_b2_s25_t95`) with **`0` CASMI reads**, **`0` `sealed_1_3` reads**, **`0` `final_slice_t1.txt` + alias overlap**, and **`0` `e180_only_keys` in Tier-2**.

> **Final Verdict (`summary.json` = `INCONCLUSIVE` — `0/12` Phase-2 Keep Gates `PASS` on Exact Production-Matched Features; HOLD / DO NOT MERGE AHEAD OF `w20c`):**
> - **Upgrade 0 (`w22b + w20c`, ALREADY ON `main`) IS A CLEAR WIN:** Stacking merged `w22b_libguard` (`a4b_dem_b2_s25_t95`) and `w20c_mass_vnp_v2` (`5b`) is additive to 5 decimal places (`interaction_delta = 0.00000`): **`0.51194`** (`k1`, `+0.00904 [+0.00460, +0.01437]`) and **`0.51350`** (`cal_r1` fixed `tau1=9, lg=0.6`, `+0.01060 [+0.00535, +0.01661]`), with `Enveda +0.01756` (`-0.00002` incremental vs `w22b`), `TIMS +0.00000`, `C1 +0.0002`. `unblock_overridden` is **DROP** (`-0.00010`, `0W/17L`).
> - **Critical B1 Production-vs-Phase-2 Parity Audit Discovery (`check_prod_phase2_parity.py` -> [`prod_phase2_parity_report.json`](prod_phase2_parity_report.json)):**
>   Recomputing exact production `mass_vnp.py` (`use_v3=True`) provenance across all `87,421` Phase-2 rows from `prod_assets_v3_c11/` (verified **`0.000e+00` max abs diff** across all 7 provenance columns on 20 stratified molecules = 1,500 rows against literal unmodified `mass_vnp.py`) revealed that `phase2_build_delta_pool.py` had inflated `n_par_t2` on **`10,690/87,421 (12.23%)`** rows (`mean 1.1690 -> 0.9708`, max diff `16`) from counting over the `2.93M` superset + negative-logodds reactions + double-counting cross-term parents.
> - **On Exact Production-Matched Features (`top25_C11_prod_matched_dev23.parquet`), `w23b_c11` FAILS ALL 12/12 Phase-2 Keep Gates:**
>   While standalone Class 3 neural MRR@25 stays strongly positive (`3A 0.3403 -> 0.4269 [+25.4%]`, `3B 0.2362 -> 0.2947 [+24.8%]`) and real `NP-637` Class 3 coupled gain stays `+33%` above `w20c`, on coupled `boardsim_ac dev_2_3` (`20×400`, `n_boot = 2,000`) `w23b_c11` **regresses Enveda (`-0.00345` vs base, `-0.00343` vs `w20c`)** and **Class 1 (`-0.00042` vs base, `-0.00034` vs `w20c`)** on every policy (plus `-0.00144` on `Class2A` vs `w20c` and lower real `TIMS Bench` Class 3 `+0.01269` vs `w20c +0.01318`). On production regime-blind `k1`, canonical `m7_probes` lift over `w20c` collapses to **`+0.00009 [-0.00166, +0.00292]`** (`0.51203` vs `0.51194`), and strict nested 5-fold OOF `cal_r1` (`regime_blind`) is **negative vs `w20c` (`0.51202` vs `0.51227`, `-0.00025 [-0.00199, +0.00281]`)**!
> - **Root Cause & 12-Variant Principled Check:** On Enveda fold-4 molecule `ev-c6ebd07fd87f9eb2` (`Class1_twins` & `Class2A_coconut`, DB truth at Rank 2), the old superset `n_par_t2` bug had accidentally inflated decoy `HLJSSTNTOILHJC` (`t2=2` instead of true `1`) above `AWYIOQYICCYKJZ` (`s_neural=24.09`, `margin_r2=+4.20 >= 3.0`, `anacross=-0.257`), masking a `0.50 -> 0.25` (`r2=2`) Rank-2 displacement (`-0.25` across 11 Enveda obs = `-0.00345` Enveda). Testing **12 principled non-leaking Stage-2 variants** (6 geometric/monotone tier encodings + 6 cohort/NP-balanced 5-fold OOF sample weightings) gave the exact same **`Ev = -0.00345`** and **`C1 = -0.00039..-0.00042`** in every single variant. Per `AGENTS.md` ("Never ship a neural-model change that lowers either set"), **`w23b_c11` is HELD (`INCONCLUSIVE`) — ship `w22b + w20c` (`0.51194` / `0.51350`, already on `main`) instead!**

---

## Phase-2 Production-Matched Results (`phase2_coupled_boardsim_report.json`)

Evaluated on exact production-matched provenance (`top25_C11_prod_matched_dev23.parquet`, `SHA-256 = 82d3663c97b242934ab8821ff67e132291bee4d30d47e09b0eb1b63cc28ff008`) with audited Colab T4 6-channel neural scores (`-s w23b-mass-vnp-p2`, `2,388s` compute, `~1.41 CU` T4 attributable, VM released & verified `active=0`; **16/16 10-mol T4-vs-T4 parity checks `r = 1.000000`, `0` NaN mismatches**; fresh full-slate `F7-AnaCross` `97.81%` in `3a`, `97.60%` in `3b`, `0` outside-mask values, `43.2%` `3A != 3B` distinctness, `blind_max_abs = 0.0`, `t72_violations = 0`).

### A. Production-vs-Phase-2 Feature Parity Audit (`check_prod_phase2_parity.py` -> [`prod_phase2_parity_report.json`](prod_phase2_parity_report.json))

- **Full `87,421`-row recomputation from `prod_assets_v3_c11/`:** Before fix, `n_par_t2` differed on `10,690/87,421 (12.23%)` rows (`mean 1.1690 -> 0.9708`, max diff `16`), `t2_np_pos` on `3.11%`, `best_logodds` on `0.67%`, `n_par_t0` on `0.33%`, `n_par_t1` on `0.21%`, `any_vng67` on `0.08%`, with `70` non-answer orphan rows (`0` answers; deuterium `[2H]` parents handled differently by `VNG._prepare_parent_mol` vs raw `Chem.MolFromSmiles`).
- **20-Molecule Stratified Literal Production Parity (`5` Enveda, `5` TIMS Bench, `5` GNPS-COCO, `5` GNPS-Analog = `1,500` rows across `base`/`3a`/`3b`):** Against literal unmodified `mass_vnp._enumerate_v2_e2_and_e3_screen_one_mol(..., use_v3=True)` + `_merge_v2_chunk_candidates`, **all 7 provenance columns (`n_par_t0`, `n_par_t1`, `n_par_t2`, `ps_modcos`, `best_logodds`, `t2_np_pos`, `any_vng67`) match with `0/1,500` differing rows and `max_abs_diff = 0.000e+00`**!
- **Stage-1 Top-25 Membership Note (`20` stratified mols, `65,161` 3A / `64,956` 3B prod candidates):** Exact production Stage-1 Top-25 overlap with the Phase-2 neural-scored pool is `23.95/25` (`Jaccard 0.9240`, `67` uncached neural pairs across 20 mols) on `3a` (R@25 `old=16/20 -> prod=15/20`) and `23.90/25` (`Jaccard 0.9192`) on `3b` (R@25 `old=13/20 -> prod=11/20`), confirming the Phase-1 superset bug also slightly inflated Stage-1 Top-25 recall.

### B. Standalone 6-Channel Neural Reranked MRR@25 (`n = 1,175`, Strict 5-Fold OOF, Production-Matched Features)

| System | Stage-2 Proto | **3A ALL** MRR@25 (R@25) | 3A `NP-637` | 3A `Enveda` (105) | 3A `TIMS` (13) | 3A `COCO` (519) | 3A `Analog` (538) | **3B ALL** MRR@25 (R@25) | 3B `NP-637` | 3B `Enveda` (105) | 3B `TIMS` (13) | 3B `COCO` (519) | 3B `Analog` (538) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w19a` | `nested_cond_oof` | `0.2534` (`30.6%`) | `0.3953` | `0.8177` | `0.8103` | `0.2994` | `0.0853` | `0.1714` (`20.9%`) | `0.2889` | `0.6288` | `0.7954` | `0.2075` | `0.0323` |
| `w19a` | `regime_blind_oof` | `0.2534` (`30.6%`) | `0.3953` | `0.8177` | `0.8103` | `0.2994` | `0.0853` | `0.1674` (`20.9%`) | `0.2820` | `0.6022` | `0.7461` | `0.2056` | `0.0317` |
| `w20c_5b` | `nested_cond_oof` | `0.3403` (`40.9%`) | `0.5270` | `0.8498` | `0.8231` | `0.4543` | `0.1193` | `0.2362` (`28.5%`) | `0.3872` | `0.6554` | `0.7949` | `0.3228` | `0.0573` |
| `w20c_5b` | `regime_blind_oof` | `0.3403` (`40.9%`) | `0.5270` | `0.8498` | `0.8231` | `0.4543` | `0.1193` | `0.2340` (`28.5%`) | `0.3835` | `0.6410` | `0.7932` | `0.3212` | `0.0569` |
| `w23b_c11` (mono) | `nested_cond_oof` | `0.4269` (`50.4%`, `+25.4%`) | `0.6288` | `0.8889` | `0.8269` | `0.5713` | `0.1877` | `0.2947` (`36.3%`, `+24.8%`) | `0.4600` | `0.7044` | `0.8333` | `0.4012` | `0.0991` |
| `w23b_c11` (mono) | `regime_blind_oof` | `0.4269` (`50.4%`, `+25.4%`) | `0.6288` | `0.8889` | `0.8269` | `0.5713` | `0.1877` | `0.2902` (`36.3%`, `+24.0%`) | `0.4553` | `0.6979` | `0.7756` | `0.3982` | `0.0947` |
| `w23b_c11_raw` (ablation) | `regime_blind_oof` | `0.4246` (`50.4%`) | `0.6253` | `0.8822` | `0.8269` | `0.5683` | `0.1869` | `0.2899` (`36.3%`) | `0.4562` | `0.6864` | `0.7885` | `0.4014` | `0.0930` |

### C. Coupled `boardsim_ac dev_2_3` (`20×400`, `n_boot = 2,000`, Production-Matched Features) on `0.501` and `0.501 + w22b_libguard`

Note on `cal_r1` protocols: **`cal_r1` fixed (`tau1=9, lg=0.6`)** evaluates the fixed W20C threshold parameters (`tau1=9.0, r1_lib_gate=0.60, ps1_min=0.0`); **`cal_r1` strict nested 5-fold OOF** re-selects `(tau1, r1_lib_gate, ps1_min)` strictly inside each outer training fold (falling back to pure KEEP1 `tau1=1e6` on 4/5 folds `0..3` because the training-fold Enveda non-regression guard rejects every threshold when fold `4` is in training!).

| Base + System + Policy | `m7_probes` | `Δ vs base` `[95% CI]` | `Δ vs w20c_5b` `[95% CI]` | `m6_sub1 Δ` | `NP-637 Δ` (`vs w20c`) | `C1` | `C2A` | `C3A` | `C3B` | `Ev Δ` | `TB Δ` | `H_top1` | Gates |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `0.501 + w20c_5b k1` (`cond` / `blind`) | `0.50778` / `0.50777` | `+0.00489` / `+0.00487` | ref | `+0.00529` / `+0.00527` | `+0.00961` / `+0.00967` | `-0.00008` | `+0.00162` | `+0.01674` | `+0.00650`/`+0.00636` | `-0.00002` | `+0.00000` | `0.0000` | ref |
| `0.501 + w23b_c11 k1` (`cond`) | `0.50818` | `+0.00529 [+0.00227, +0.01023]` | `+0.00040 [-0.00140, +0.00365]` | `+0.00619` | `+0.01280` (`+0.00319`) | `-0.00042` | `+0.00019` | `+0.01873` | `+0.01108` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `0.501 + w23b_c11 k1` (`blind`) | `0.50786` | `+0.00497 [+0.00194, +0.00943]` | `+0.00010 [-0.00166, +0.00292]` | `+0.00580` | `+0.01287` (`+0.00320`) | `-0.00042` | `+0.00019` | `+0.01873` | `+0.00833` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `0.501 + w20c_5b cal_r1` fixed (`tau1=9, lg=0.6`, `cond`/`blind`) | `0.50934` / `0.50933` | `+0.00645` / `+0.00643` | ref | `+0.00631` / `+0.00629` | `+0.01162` / `+0.01168` | `-0.00008` | `+0.00390` | `+0.01864` | `+0.00650`/`+0.00636` | `-0.00002` | `+0.00000` | `0.0000` | ref |
| `0.501 + w23b_c11 cal_r1` fixed (`tau1=9, lg=0.6`, `cond`) | `0.51017` | `+0.00727 [+0.00301, +0.01355]` | `+0.00083 [-0.00127, +0.00521]` | `+0.00768` | `+0.01550` (`+0.00388`) | `-0.00042` | `+0.00246` | `+0.02117` | `+0.01233` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `0.501 + w23b_c11 cal_r1` fixed (`tau1=9, lg=0.6`, `blind`) | `0.50985` | `+0.00695 [+0.00259, +0.01292]` | `+0.00052 [-0.00156, +0.00458]` | `+0.00728` | `+0.01557` (`+0.00389`) | `-0.00042` | `+0.00246` | `+0.02117` | `+0.00958` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `0.501 + w23b_c11 cal_r1` strict nested 5-fold OOF (`cond`/`blind`) | `0.50818` / `0.50786` | `+0.00528` / `+0.00496` | `+0.00006 [-0.00176,+0.00355]` / **`-0.00024 [-0.00199,+0.00281]`** | `+0.00619` / `+0.00579` | `+0.01439` / `+0.01446` | `-0.00042` | `+0.00019` | `+0.01873` | `+0.01108`/`+0.00833` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| **`w22b + w20c_5b k1`** (`cond` / `blind`) **[SHIPPED ON `main`]** | **`0.51195` / `0.51194`** | `+0.00488` / `+0.00487` | ref | `+0.00529` / `+0.00527` | `+0.00961` / `+0.00966` | `-0.00008` | `+0.00162` | `+0.01674` | `+0.00650`/`+0.00636` | `-0.00002` | `+0.00000` | `0.0000` | **PASS** |
| `w22b + w23b_c11 k1` (`cond`) | `0.51235` | `+0.00528 [+0.00226, +0.01023]` | `+0.00040 [-0.00141, +0.00365]` | `+0.00618` | `+0.01280` (`+0.00319`, `+33.2%`) | **`-0.00042`** | `+0.00019` | `+0.01873` | `+0.01108` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `w22b + w23b_c11 k1` (`blind`) | `0.51203` | `+0.00496 [+0.00193, +0.00943]` | **`+0.00009 [-0.00166, +0.00292]`** | `+0.00579` | `+0.01286` (`+0.00320`, `+33.1%`) | **`-0.00042`** | `+0.00019` | `+0.01873` | `+0.00833` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| **`w22b + w20c_5b cal_r1`** fixed (`tau1=9, lg=0.6`, `cond`/`blind`) **[SHIPPED ON `main`]** | **`0.51351` / `0.51350`** | `+0.00644` / `+0.00643` | ref | `+0.00631` / `+0.00629` | `+0.01162` / `+0.01168` | `-0.00008` | `+0.00390` | `+0.01864` | `+0.00650`/`+0.00636` | `-0.00002` | `+0.00000` | `0.0000` | **PASS** |
| `w22b + w23b_c11 cal_r1` fixed (`tau1=9, lg=0.6`, `cond`) | `0.51434` | `+0.00727 [+0.00301, +0.01355]` | `+0.00082 [-0.00128, +0.00521]` | `+0.00767` | `+0.01550` (`+0.00388`, `+33.4%`) | **`-0.00042`** | `+0.00246` | `+0.02117` | `+0.01233` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `w22b + w23b_c11 cal_r1` fixed (`tau1=9, lg=0.6`, `blind`) | `0.51402` | `+0.00695 [+0.00259, +0.01292]` | `+0.00052 [-0.00157, +0.00458]` | `+0.00728` | `+0.01557` (`+0.00389`, `+33.3%`) | **`-0.00042`** | `+0.00246` | `+0.02117` | `+0.00958` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `w22b + w20c_5b cal_r1` strict nested 5-fold OOF (`cond`/`blind`) | `0.51229` / `0.51227` | `+0.00522` / `+0.00520` | ref | `+0.00570` / `+0.00568` | `+0.01095` / `+0.01101` | `-0.00008` | `+0.00162` | `+0.01864` | `+0.00650`/`+0.00636` | `-0.00002` | `+0.00000` | `0.0000` | ref |
| `w22b + w23b_c11 cal_r1` strict nested 5-fold OOF (`cond`) | `0.51234` | `+0.00528 [+0.00226, +0.01023]` | `+0.00006 [-0.00176, +0.00355]` | `+0.00618` | `+0.01438` (`+0.00343`) | **`-0.00042`** | `+0.00019` | `+0.01873` | `+0.01108` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |
| `w22b + w23b_c11 cal_r1` strict nested 5-fold OOF (`blind`) | `0.51202` | `+0.00496 [+0.00193, +0.00943]` | **`-0.00025 [-0.00199, +0.00281]`** | `+0.00578` | `+0.01445` (`+0.00344`) | **`-0.00042`** | `+0.00019` | `+0.01873` | `+0.00833` | **`-0.00345`** | `+0.00000` | `0.0000` | **FAIL** |

- **Real `NP-637` per-cohort coupled lift on `w22b + w23b_c11 cal_r1 fixed (tau1=9, lg=0.6, blind)` vs `w22b + w20c_5b cal_r1 fixed (blind)`:**
  - **Enveda NP (105):** 3A `+0.01993` vs `+0.01517` (`+31.4%`), 3B `+0.03057` vs `+0.02651` (`+15.3%`). *(However, on `boardsim_ac dev_2_3` canonical C1/C2A/C2B, Enveda loses `-0.00345`!)*
  - **TIMS Bench (13):** 3A `+0.02564` vs `+0.02564` (tie), 3B `+0.06410` vs `+0.06410` (tie); combined `np_timsbench_delta_vs_base` is slightly lower than `w20c` (`+0.01269` vs `+0.01318` on KEEP1; `+0.01409` vs `+0.01440` on fixed `cal_r1`).
  - **GNPS-COCONUT (519):** 3A `+0.05117` vs `+0.03706` (`+38.1%`), 3B `+0.04906` vs `+0.02874` (`+70.7%`).
- **Why `w23b_c11` fails on exact production features (and what to test post-Day-3):**
  1. Adding `1.88M` Tier-2 PubMed/patent parents increases high-`comb_v2_fiora` virtual decoys on DB-present molecules (`Class1_twins`, `Class2A_coconut`), causing `ev-c6ebd07fd87f9eb2` (fold 4, `Class1_twins` & `Class2A_coconut`) to displace DB Rank 2 (`r2=2`, MRR `0.50 -> 0.25`) and `ev-14e8c0b6e21a74f7` (`Class2B_unannot`) to lose `-0.0042`.
  2. Even across 12 strictly principled non-leaking Stage-2 formulations (6 geometric/monotone tier encodings + 6 cohort/NP-balanced 5-fold OOF sample weightings), `Enveda = -0.00345` and `C1 = -0.00039..-0.00042` persist because the placement margin (`s_neural_virt - db_n[1] >= 3.0`) ignores negative `F7-AnaCross` (`-0.257`) and Tier-2 provenance precision.
  3. **Clean Post-Day-3 Follow-Up Ideas:** (a) Evaluate `U2_hits1_lo_ge_m35` (`+42` NP reactions on **Tier-0/1 ONLY**, `0 MiB` extra disk, zero Tier-2 decoys), or (b) add a principled `F7-AnaCross` / Stage-2 score-calibrated placement margin so Tier-2 decoys with negative analogue evidence cannot displace Rank-2 DB hits.

### D. Measured On-Disk Serialized Asset Sizes (`phase2_asset_size_measured.json`)

Self-contained 4-file bundle materialized locally under `build/w23b_mass_vnp_v3_reach/prod_assets_v3_c11/` (`0` `final_slice_t1` overlap, `0` `e180` in Tier-2, `0` duplicate `comp_key`; **DO NOT install into `/home/dean/mass-spec/build/` while `w23b_c11` is HELD**):

| Asset File | Exact Bytes (`zstd-9`) | Size (`MiB`) | Full SHA-256 | Notes |
|---|---:|---:|---|---|
| `clean_parents.parquet` | `110,069,468` | `104.97` | `8ec885757a203ce8a18bb5771b9767d0f68e0d6e5bc4f8135c0bdf5d7b766799` | `2,992,213` parents (`693,218` T0 + `420,087` T1 + `1,878,908` T2) |
| `lib_consensus.npz` | `116,174,865` | `110.79` | `eb7b3a1ff2734d6cd5f768a0d2986a73f28012f1c518869411d2fa378b6a3d31` | Unchanged from W19A/W20C (`allow_pickle=False`) |
| `rxn_logodds.json` | `38,874` | `0.04` | `577464c0710729d57bfe765c23b82937020e049dc381db1e18e309c5303219bd` | `67` VNG + `42` unsupervised U2 reactions (`26` `lo >= 0` on T2) |
| `cascades_2step.json` | `91,396` | `0.09` | `21513acdec9805653bba31b9c29be70d238a3805d99ca981a57093a34b260178` | Top-20 2-step cascades (unchanged from W20C) |
| **Total v3 (`C11`) Bundle** | **`226,374,603`** | **`215.89 MiB`** | — | `44.1 MiB` under `260 MiB` budget (vs W20C `149.23 MiB`; lean `C2` = `189.75 MiB`) |

- **Projected 400-mol Kaggle `2× T4` runtime:** Stage-1 `3,833` cands/mol (`1.47× w20c`, `1.93× w19a`), Stage-2 neural reranking identical Top-25 (`1.00× w20c`) -> `~4.64h <= 6.0h`.

---

## Phase-3 Experimental Wiring & Live Pure-RDKit Verification (`live_smoke_pure_rdkit_summary.json`)

*(Implemented & verified cleanly on branch `w23b-mass-vnp-v3-reach`; **HELD from `main` merge** due to `0/12` Phase-2 Keep Gates passing on production-matched features.)*

- **Zero-bloat experimental wiring:**
  - `pipeline/config.py`: `996` lines (`< 1000`, `0` new `OptionSpec`s) — added `"v3_k1_r2r3_t30_k25"` and `"v3_cal_r1_r2r3_t30_k25"` to `mass_vnp_mode` choices only.
  - `pipeline/isomer_rank/stage.py`: `0` lines changed (`git diff main...HEAD -- pipeline/isomer_rank/stage.py` is empty).
  - `pipeline/isomer_rank/mass_vnp.py`: wired `v3` (`109 = 67 + 42` reactions loaded from `rxn_logodds.json["u2_reactions"]`, fail-closed `ValueError` if a v2 asset dir is passed to a `v3_*` mode, `poslo_ge0` Tier-2 gate applied before RDKit parsing, `V3_STAGE1_WEIGHTS` [17, all `>= 0`] and production-matched monotone-tier `V3_STAGE2_WEIGHTS` [18, all `>= 0`]), preserving `OFF`, `v1`, and `v2` **100% bit-exact unchanged** with zero `pipeline.results`/`legacy`/`pickle` imports.
  - Added 4 experimental profiles under `pipeline/profiles/` (all clearly tagged `EXPERIMENTAL / HOLD`, added to `FB_PROFILES` in `pipeline/tests/test_w12_fallback_19_22.py`):
    - `w23b_0506_libguard_mvnp_v3.json`
    - `w23b_0506_libguard_mvnp_v3_calr1.json`
    - `w23b_0501_mvnp_v3.json`
    - `w23b_0501_mvnp_v3_calr1.json`
- **`boardsim_ac dev_2_3` `Enveda` / `TIMS Bench` check (`phase2_coupled_boardsim_report.json`):**
  - Canonical `boardsim_ac dev_2_3` Class 1–2 `Enveda`: **`-0.00345` (`FAIL`, vs W20C `-0.00002`)**; `TIMS Bench`: `+0.00000`; `H_top1 = 0.000000`.
  - Real NP Class 3A/3B `Enveda`: `+0.00636` (`k1` blind) / `+0.00917` (`cal_r1` fixed blind); `TIMS Bench`: `+0.01269` (`k1`, vs W20C `+0.01318`) / `+0.01409` (`cal_r1` fixed, vs W20C `+0.01440`).
- **Live 2-molecule pure-RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`) end-to-end `stage.py` smoke (`run_live_smoke_pure_rdkit.py` -> [`live_smoke_pure_rdkit_summary.json`](live_smoke_pure_rdkit_summary.json)):**
  - **OFF parity (`main` vs branch, `w18_0500_lse_fiora_v2`, 2 Enveda mols `ev-9e90a5499f0f0c88`, `ev-094a8dcf313cf975`):** `all_equal = True`, `200` rows, **`max_abs_diff = 0.0`**.
  - **Live `w23b_0506_libguard_mvnp_v3` (`A_noref`, `v3_k1`):** `n_rxns=109`, `2,992,213` parents (`1,878,908` T2), `12,896` Stage-1 cands (`20.93s` CPU), `50` Stage-2 cands, rescued `ev-9e90a5499f0f0c88` from `None -> Rank 2` (`source="mass_vnp"`, MRR `0.25 -> 0.50`, `H_top1=0`, `rank1_locked_verified=True`, `errors=0`, `15.93 GB` peak RSS).
  - **Live `w23b_0506_libguard_mvnp_v3_calr1` (`B_tier3a`, `v3_cal_r1`):** rescued `ev-9e90a5499f0f0c88` from `None -> Rank 1` (`rr=1.0`, `source="mass_vnp"`, `inserted_r1=1`, `errors=0`, `15.93 GB` peak RSS).
  - **Live Kaggle `commit_selftest` (`KAGGLE_KERNEL_RUN_TYPE=Batch`, 2 ref-matched Enveda mols `ev-bae9a025e3b61a5f`, `ev-0676489579f48737`, `eligible=0`, uncontended single-run CPU):** `PASS` (`triggered=True`, `v3_enabled=True`, `n_rxns=109`, `n_tier2_parents=1,878,908`, `9,072` S1 cands in `12.59s`, `50` S2 cands in `48.15s`, total `mass_vnp` `60.8s` [`30.4s/mol` CPU pure-RDKit], **`15.73 GB` peak RSS** [`15.93 GB` max across all 5 smoke runs], all 6 in-process models reused, `0` errors, `output_discarded_unchanged=True`).

---

## Executive Summary (Phase-1 Context)

1. **Immediate Day-3 Result (`Upgrade 0` — Joint `w22b + w20c`):**
   - `w22b_libguard` (`a4b_dem_b2_s25_t95`) and `w20c_mass_vnp_v2` (`5b`) are **additive to 5 decimal places** (`interaction_delta = 0.00000` rounded to 5 d.p.) on canonical `20×400` `boardsim_ac dev_2_3` (`m7_probes`):
     - **`0.501 + w22b + w20c_v2_k1`** (shipped `w22b_0506_libguard_mvnp_v2.json`): **`0.51194`** (**`+0.00904 [+0.00460, +0.01437]`**, `C1 +0.0002`, `Enveda +0.01756`, `TIMS +0.00000`, `NP-bal +0.0139`, `m6_sub1 +0.00719 [CI > 0]`).
     - **`0.501 + w22b + w20c_v2_cal_r1`** (shipped `w22b_0506_libguard_mvnp_v2_calr1.json`): **`0.51350`** (**`+0.01060 [+0.00535, +0.01661]`**, `C1 +0.0002`, `Enveda +0.01756`, `TIMS +0.00000`, `NP-bal +0.0159`, `m6_sub1 +0.00821 [CI > 0]`).
   - **Verdict on `unblock_overridden`:** **DROP.** Unblocking `mass_vnp` on `0.80 <= raw_lib_max < 0.95` & `promoted == False` degrades every affected stratum (`0W / 17L`, `Δm7 = -0.00010 [-0.00026, 0.0]`, `C1 = -0.00063`, `C3A = -0.00006`, `C3B = -0.00008`), because `w22b` already demotes borderline Class 1 hits to Rank 2 and unblocks `deep_reach` on false-promoted Class 3 molecules. Keep the existing `lib_max < 0.80` gate as shipped.

2. **Phase-1 -> Phase-2 Go/No-Go Decision (`Upgrade 1 + Upgrade 2`):** **GO to Phase-2 Neural Verification (`7.7×`–`8.9×` above the `+3.0%` relative Stage-1 Top-25 gate, within linear runtime & asset-size budgets).**
   - **Recommended Primary Phase-2 Candidate (`C11_v3aNp15Pos_plus_U2m35`):**
     - **Tier-2 Clean Parents (`P_v3a_np15`):** `2,992,213` total clean parents (`693k` Tier-0 + `420k` Tier-1 + `1,878,908` net-new Tier-2 matching `bio_meta | (pmid>=1 & np>=0) | pmid>=2 | np>=1.5`), running **only unsupervised positive-logodds (`lo >= 0.0`) reactions** on Tier-2 to eliminate 80% of candidate bloat.
     - **Expanded NP Reactions (`U2_hits1_lo_ge_m35`):** `+42` strictly unsupervised (`coco_hits >= 1 & coco_logodds >= -3.5`, `0` eval reads) biochemical SMIRKS reactions (`79/79` pure-RDKit verified under `MASS_SPEC_DISABLE_FAST_CHEM=1`), applied to Tier-0/1 plus `26` `lo >= 0` reactions on Tier-2.
     - **Strict 5-Fold OOF Stage-1 Lift over `w20c` (`5b`, `n = 1,175`):**
       - **Class 3A R@25:** `40.94% -> 50.38%` (**`+0.0945 [+0.0703, +0.1242]`**, **`+23.1%` relative**, R@50 `42.4% -> 52.3%`, MRR@25 `0.2963 -> 0.3642`); **Enveda `93.3% -> 96.2%` (`101/105`, MRR `0.817`)**, **NP-637 `61.2% -> 71.0%`**, **GNPS-Analog `16.9% -> 26.0%` (`+53.8%` rel)**.
       - **TIMS Bench Class 3A Stage-1 note (`n = 13`):** 1-molecule Stage-1 Top-25 dip (`13/13 -> 12/13`, MRR `0.820 -> 0.732`), whereas **TIMS Bench Class 3B** stays at `12/13` (`92.3%`) while MRR jumps **`0.496 -> 0.610` (`cond-OOF`) / `0.668` (`regime-blind`)**.
       - **Strict Class 3B (`T < 0.72`) R@25:** `28.51% -> 36.25%` (`regime-blind` Stage-1 weights, `36.09%` `cond-OOF`, **`+0.0757 [+0.0495, +0.1061]`**, **`+26.6%` relative**, R@50 `30.0% -> 38.3%`, MRR@25 `0.1903 -> 0.2286`); **Enveda `77.1% -> 82.9%` (`87/105`, `+6` rescues, MRR `0.589`–`0.590`)**, **TIMS Bench `92.3%` (`12/13`, MRR `0.610`–`0.668`)**, **NP-637 `46.3% -> 55.6%`–`55.9%`**, **GNPS-Analog `7.4% -> 13.0%` (`+75%` rel)**.
     - **Linear Budget Projections (to be measured directly in Phase-2/wiring):** `3,833` cands/mol (**`1.47× w20c_5b <= 1.60×`**, **`1.93× w19a <= 2.10×`**), **`~224.8 MB <= 260 MB`** linear-estimated asset dir, **`~4.64h <= 6.0h`** linear-projected 400-mol Kaggle `2× T4` runtime.
     - **Explicit Phase-2 Keep Gates:** **No TIMS Bench or Enveda loss** on coupled `boardsim_ac dev_2_3` / `dev04` (vs both `base` and `w20c_5b`), positive coupled `m7_probes` & `NP-637` lift over `w20c_5b`, `H_top1 == 0.0` on KEEP1, and `Class 1` non-regression (`>= -0.0002`).
     - **Exact Verified Phase-2 Delta Cost (`regime_blind_3a` Top-25 pack, strict `(ds, mid, smi, cls)` AnaCross keying, `0` 3A->3B copy):**
       - Stages 1–5 (5 pointwise channels, `max_abs = 0.000e+00` across `22,059` W19A∩W20C overlap & `1,703` cross-condition rows): **`12,197` net-new full 6-channel pairs** + `341` 10-molecule parity overlap (`206` W19A + `135` W20C) = **`12,538` delta pairs** (`61.09%` pointwise cached!).
       - Stage 6 (`F7-AnaCross`): strict cache check finds **`443` AnaCross-3B-only backfill pairs** (`12,035` total uncached 3B) and `394` AnaCross-3A-only backfill pairs (`11,626` total uncached 3A). On GPU, Stage 6 runs **fresh full-slate** `anacross_3a` (`cond_col="in_3a"`, `29,151` rows) and `anacross_3b` (`cond_col="in_3b", exclude_t72=True`, `29,119` rows, `t72_violations=0`) — ZERO cached `anacross_3a` is ever copied into `anacross_3b`!
       - Calibrated GPU estimate (anchored to W20C's measured `phase2_delta_score_meta.json`): **`~49.1 min` (`~0.98 CU` nominal @ `1.20 CU/hr`, `~1.60 CU` conservative @ `1.96 CU/hr`) on Colab T4**, or **`~27.6 min` (`~1.25 CU` @ `2.73 CU/hr`) on Colab L4**.
   - **Lean Runner-Up (`C2_nphi15Pos_plus_U2m35`, linear est `~194.8 MB`, `1.35× w20c`, `~4.44h`):** `49.45%` 3A (`+20.8%` rel) / `35.23%` 3B (`+23.6%` rel), `Enveda 96.2% / 82.9%`, `TIMS 92.3% (3A) / 92.3% (3B)`.
   - **Max-Recall Stretch (`C6_v3bNp20Pos_plus_U2m35`, linear est `~246.0 MB`, `1.52× w20c`, `~4.74h`):** `51.91%` 3A (`+26.8%` rel) / `36.51%` 3B (`+28.1%` rel), `NP-637 73.9% / 55.9%` (trades `-1/13` TIMS 3B and `-3/105` Enveda 3B vs `C11` due to excluding `np_score in [1.5, 2.0)`).

---

## 1. Upgrade 0 — Exact Coupled `boardsim_ac dev_2_3` (`20×400`, `m7_probes`) Joint `w22b + w20c` Evaluation

Verified `0.000e+00` bit-exact baseline parity across all 8,000 canonical observations and 1,274 real `637-NP` Class 3A/3B observations against W20C & W22B caches (`base_0501 = 0.50289`, `w22b = +0.00417`, `w20c_k1 = 0.50777`, `w20c_cal_r1 = 0.50933`; `n_boot = 2,000` cluster-paired bootstrap; [`upgrade0_w22b_w20c_synergy.json`](upgrade0_w22b_w20c_synergy.json)):

| System | Canon `m7_probes` | `Δ vs 0.501` `[95% CI]` | `C1` | `C2A` | `C3A` | `C3B` | `Enveda Δ` | `TIMS Δ` | `NP-bal Δ` | `NP-637 Δ` | `m6_sub1 Δ` (`32.8%` C1) | `H_top1` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_base_0501` | `0.50289` | ref | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `1_w22b_libguard` (`a4b_dem_b2_s25_t95`) | `0.50707` | `+0.00417 [+0.00103, +0.00842]` | `+0.0003` | `+0.0089` | `+0.0004` | `+0.0005` | `+0.0176` | `+0.0000` | `+0.0042` | `+0.0042` | `+0.0019` | `0.0010` |
| `2_w20c_v2_k1` (`5b` `KEEP1`) | `0.50777` | `+0.00487 [+0.00176, +0.00807]` | `-0.0001` | `+0.0016` | `+0.0167` | `+0.0064` | `-0.0000` | `+0.0000` | `+0.0097` | `+0.0097` | `+0.0053` (`CI>0`) | `0.0000` |
| `3_w20c_v2_cal_r1` (`tau1=9, lg=0.6`) | `0.50933` | `+0.00643 [+0.00243, +0.01088]` | `-0.0001` | `+0.0039` | `+0.0186` | `+0.0064` | `-0.0000` | `+0.0000` | `+0.0116` | `+0.0117` | `+0.0063` (`CI>0`) | `0.0000` |
| **`4_w22b + w20c_v2_k1`** (`lib < 0.80`) | **`0.51194`** | **`+0.00904 [+0.00460, +0.01437]`** | **`+0.0002`** | **`+0.0105`** | **`+0.0171`** | **`+0.0068`** | **`+0.0176`** | **`+0.0000`** | **`+0.0139`** | **`+0.0138`** | **`+0.0072` (`CI>0`)** | `0.0010` |
| **`5_w22b + w20c_v2_cal_r1`** (`lib < 0.80`) | **`0.51350`** | **`+0.01060 [+0.00535, +0.01661]`** | **`+0.0002`** | **`+0.0128`** | **`+0.0190`** | **`+0.0068`** | **`+0.0176`** | **`+0.0000`** | **`+0.0159`** | **`+0.0158`** | **`+0.0082` (`CI>0`)** | `0.0010` |
| `6_w22b + w20c_v2_k1 + unblock_overridden` | `0.51184` | `+0.00894 [+0.00447, +0.01433]` | `-0.0004` | `+0.0105` | `+0.0171` | `+0.0067` | `+0.0176` | `+0.0000` | `+0.0139` | `+0.0137` | `+0.0070` (`CI>0`) | `0.0010` |
| `7_w22b + w20c_v2_cal_r1 + unblock_overridden` | `0.51340` | `+0.01051 [+0.00525, +0.01658]` | `-0.0004` | `+0.0128` | `+0.0190` | `+0.0067` | `+0.0176` | `+0.0000` | `+0.0158` | `+0.0158` | `+0.0080` (`CI>0`) | `0.0010` |

- **Additivity to 5 decimal places:** `4` (`+0.00904 = +0.00417 + +0.00487`) and `5` (`+0.01060 = +0.00417 + +0.00643`) show `interaction_delta = 0.00000` rounded to 5 d.p., and `H_top1` vs `w22b` alone is strictly `0.000000 (0/8,000)`.
- **Forensic breakdown of `unblock_overridden` (`DROP`):** Across `67` newly eligible overridden observations (`0.80 <= raw_lib_max < 0.95` & `promoted == False`), `mass_vnp` inserted on `18` obs (`4` Class 1: `0W/4L, -1.000` MRR sum; `1` Class 2B: `0W/0L`; `8` Class 3A: `0W/8L, -0.112` MRR sum; `5` Class 3B: `0W/5L, -0.101` MRR sum) -> head-to-head `Δm7 = -0.00010 [-0.00026, 0.0]`. Allowing R1 override on the overridden band (`8_unblock_r1_too`) changed `0` observations (`+0.00000`).

---

## 2. Upgrade 1 (`U1`) — Tier-2 Clean Parent Pool Expansion (`index.arrow` + `index_np_score.npy`)

Scanning all `90,476,057` rows of `build/formula_to_isomer/index/index.arrow` + `index_np_score.npy` (`mass 80..1200 Da`, excluding all `1,113,305` `w20c` parents, all `579` `final_slice_t1.txt` + alias keys, and all `180,650` `e180_only_keys.npy` on BOTH `comp_key` and `ik14`, then RDKit-validating `VNG._prepare_parent_mol` + `VNG._is_simulable_mol` + exact `fast_chem.batch_competition_keys`) produced **`2,933,592` clean net-new Tier-2 parents** (`117.88 MB` zstd; [`u1_tier2_superset_stats.json`](u1_tier2_superset_stats.json)). Note: `pool.parquet` `patent >= 1` rows missing from `index.arrow` were verified to be non-CHONPSFClBrI elements (`B`, `Si`, `Se`) or tautomer-merged into `v2`, while `index.arrow` cleanly captures `6,000` net-new `metabolomics_workbench` + `6,806` `biological` + `2.07M` `pmid >= 1` + `904k` `np_score >= 1.5` (`354k` `>= 2.0`) parents.

**Critical Architectural Discovery (`poslo_ge0` on Tier-2):** Running all 67 reactions on `2–3M` Tier-2 parents blows past the candidate budget (`4,898`–`9,208` cands/mol = `1.87×`–`3.52× w20c`), because negative-logodds reactions (`hydroxylation`, `dehydrogenation_cc`, `c_methylation_arom`, forward glycosylations) produce **80% of Tier-2 candidates**. Restricting Tier-2 parents strictly to **unsupervised `rxn_logodds >= 0.0` routes (`poslo_ge0`, 0 eval reads!)** cuts Tier-2 candidate bloat by **4×–5×** while preserving **75–85%** of all Stage-0 rescues ([`u1_tier2_stage0_report.json`](u1_tier2_stage0_report.json)):

| Tier-2 Pool (`poslo_ge0` unless noted) | Net-New Tier-2 Parents | Linear Est Asset Dir (`MB`) | Stage-1 Cands/mol (`vs 5b`) | 3A Pool (`+Rescues`) | 3B Pool (`+Rescues`) | Linear Budget (`<=1.6x 5b, <=260MB`) |
|---|---:|---:|---:|---:|---:|---|
| `P_v2` (`w20c 5b` baseline) | `0` (`1.11M` tot) | `149.2` | `2,614` (`1.00×`) | `46.21%` (ref) | `33.11%` (ref) | Baseline |
| `P_v3_lean__poslo` (`bio_meta \| (pmid>=1&np>=0)`) | `+274,828` | `160.3` | `2,761` (`1.06×`) | `51.91%` (`+67`) | `37.70%` (`+54`) | **PASS** |
| `P_v3_lean__all_rxns` (all 67 rxns) | `+274,828` | `160.3` | `3,293` (`1.26×`) | `54.30%` (`+95`) | `39.57%` (`+76`) | **PASS** |
| `P_v3a__poslo` (`+ pmid>=2`) | `+1,021,305` | `190.3` | `3,050` (`1.17×`) | `52.77%` (`+77`) | `38.30%` (`+61`) | **PASS** |
| `P_v3_nphi15__poslo` (`+ np>=1.5`) | `+1,132,431` | `194.8` | `3,236` (`1.24×`) | `53.87%` (`+90`, Ev `+2`) | `40.26%` (`+84`, Ev `+2`) | **PASS** |
| **`P_v3a_np15__poslo` (`+ pmid>=2 \| np>=1.5`)** | **`+1,878,908`** | **`224.8`** | **`3,530` (`1.35×`)** | **`55.0%` (`+103`, Ev `+2`)** | **`41.0%` (`+93`, Ev `+2`)** | **PASS (Sweet Spot)** |
| `P_v3b__poslo` (`+ all pmid>=1`) | `+2,075,989` | `232.7` | `3,429` (`1.31×`) | `55.49%` (`+109`) | `39.57%` (`+76`) | **PASS** |
| `P_v3b_np20__poslo` (`+ pmid>=1 \| np>=2.0`) | `+2,406,226` | `246.0` | `3,672` (`1.41×`) | `56.51%` (`+121`) | `40.85%` (`+91`) | **PASS** |
| `P_v3c__poslo` (`+ pmid>=1 \| np>=1.5`) | `+2,933,592` | `267.1` | `3,904` (`1.49×`) | `57.45%` (`+132`) | `42.13%` (`+106`) | Over 260 MB (`+7.1 MB`) |

---

## 3. Upgrade 2 (`U2`) — Expanded Natural-Product Biochemical Reactions & 2-Step Cascades

We designed and pure-RDKit self-tested (`MASS_SPEC_DISABLE_FAST_CHEM=1`, `79/79` exact formula conservation PASS, max mass error `4.7e-9 Da`) **79 net-new natural-product SMIRKS reactions** covering forward/reverse phenolic acylations, phenolamides, aliphatic/terpenoid acylations (`tigloyl`, `senecioyl`, `isovaleryl`, `2-methylbutyryl`, `butyryl`, `isobutyryl`, `propionyl`), disaccharides & acyl-glycosides (`dihexose`, `rutinose`, `neohesperidose`, `acetylhexose`, `malonylhexose`, `C-hexose`), chain/terpene/heteroatom steps (`chain_elongate_c2`, `geranyl`, `N-formyl`, `N-oxide`, `S-oxide`, `phosphate`, `lactam_hydrolysis`, `S-methyl`, `carbamoyl`, `Br`/`F`), and amino-acid conjugations (`glycine`, `alanine`, `glutamate`, `taurine`). Every reaction was calibrated strictly unsupervised on `20,000` clean COCONUT parents (`0` eval reads, empirical-Bayes centered against W19A's `background_logit = -3.9467`; [`u2_rxn_logodds.json`](u2_rxn_logodds.json)).

- **Strictly unsupervised reaction subset benchmarks on `P_v2` (`0 MB` extra disk, [`u2_newrxns_stage0_report.json`](u2_newrxns_stage0_report.json)):**
  - **`U2_poslo_hits1` (`26` rxns, `coco_hits >= 1 & lo >= 0.0`):** `+9.9` cands/mol (`1.004× 5b`, `0.014s/mol` 1-core), `+9` 3A / `+8` 3B pool rescues -> Stage-1 R@25 **`+0.0077 [+0.0029, +0.0130]`** 3A, **`+0.0068 [+0.0026, +0.0129]`** 3B (`Enveda 3A 94.3% / 0.819`, `3B 79.0% / 0.574`).
  - **`U2_hits1_lo_ge_m35` (`42` rxns, `coco_hits >= 1 & lo >= -3.5`):** `+291.6` cands/mol (`1.111× 5b`, `0.135s/mol` 1-core), `+26` 3A / `+24` 3B pool rescues -> Stage-1 R@25 **`+0.0179 [+0.0100, +0.0273]` (`+4.4%` rel)** 3A, **`+0.0179 [+0.0095, +0.0283]` (`+6.3%` rel)** 3B (`Enveda 3A 94.3% / 0.820`, `3B 79.0% / 0.578`) — **clears the `+3.0%` Phase-2 Go Gate standalone at `0 MB` disk!**
- **2-Step Cascade Expansion (`Top-20 -> Top-35 / Top-50`, [`u2_cascades_top50_report.json`](u2_cascades_top50_report.json)):** Diminishing returns — `Top-35` adds `+59.8` cands/mol for `0.0000` Stage-1 R@25 change (`-0.0005` 3A MRR, `-0.0014` 3B MRR); `#36..#50` filtered to `lo >= 1.5` adds `+2.6` cands/mol for only `+1` 3A / `+2` 3B rescues. Keep existing Top-20 2-step cascades unchanged.

---

## 4. Full Stage-1 Top-25 & Top-50 Comparison (`U1`, `U2`, `U1+U2`, Strict 5-Fold OOF, `n = 1,175`)

From [`u1_u2_stage1_fusion_report.json`](u1_u2_stage1_fusion_report.json) and [`u1_u2_sweetspot_champions.json`](u1_u2_sweetspot_champions.json) (exact W19A & W20C `5b` parity verified: `0.2299/0.1402` and `0.2963/0.1903`; exact `U1×U2` cross-term included in all combined configs; all weights strictly `>= 0`; `Asset (MB)` and `Kaggle 2×T4 (h)` are linear estimates to be measured directly in Phase-2/wiring):

### Class 3A (Leave-IK14-Out)

| Config | Cands/mol (`vs 5b / 19a`) | Linear Est Asset (`MB`) | Linear Est Kaggle (`h`) | ALL Pool / R@25 / R@50 / MRR@25 | `ΔR@25 vs 5b` (`rel`, `[95% CI]`) | `NP-637` R@25 / MRR | `Enveda` (`105`) R@25 / MRR | `TIMS` (`13`) R@25 / MRR | `GNPS-COCO` (`519`) R@25 / MRR | `GNPS-Analog` (`538`) R@25 / MRR |
|---|---:|---:|---:|---|---|---|---|---|---|---|
| `0_w19a_baseline` | `1,987` (`0.76× / 1.00×`) | `134.6` | `3.37` | `34.4 / 30.6 / 32.0 / 0.2299` | `-0.1030 (-25.2%)` | `45.8% / 0.3639` | `90.5% / 0.814` | `92.3% / 0.803` | `35.6% / 0.2619` | `12.6% / 0.071` |
| **`1_w20c_5b_baseline`** | `2,614` (`1.00× / 1.32×`) | `149.2` | `3.80` | `46.2 / 40.9 / 42.4 / 0.2963` | ref | `61.2% / 0.4661` | `93.3% / 0.809` | `100.0% / 0.820` | `53.8% / 0.3878` | `16.9% / 0.095` |
| `U2b_lo_m35_42` (`U2` alone) | `2,906` (`1.11× / 1.46×`) | `149.3` | `4.00` | `48.4 / 42.7 / 44.5 / 0.3099` | `+0.0179 (+4.4%) [+0.0100,+0.0273]` | `62.6% / 0.4749` | `94.3% / 0.820` | `92.3% / 0.780` | `55.3% / 0.3976` | `19.1% / 0.115` |
| `U1d_nphi15_poslo` (`U1` alone) | `3,236` (`1.24× / 1.63×`) | `194.8` | `4.23` | `53.9 / 48.0 / 49.9 / 0.3428` | `+0.0706 (+17.3%) [+0.0449,+0.0999]` | `68.0% / 0.5217` | `95.2% / 0.804` | `92.3% / 0.735` | `61.8% / 0.4594` | `24.3% / 0.131` |
| `U1f_v3b_np20_poslo` (`U1` alone) | `3,672` (`1.41× / 1.85×`) | `246.0` | `4.53` | `56.5 / 50.6 / 52.3 / 0.3566` | `+0.0962 (+23.5%) [+0.0665,+0.1289]` | `72.7% / 0.5457` | `94.3% / 0.795` | `92.3% / 0.726` | `67.8% / 0.4908` | `24.3% / 0.133` |
| **`C2_nphi15Pos + U2m35`** (Lean) | **`3,538`** (`1.35× / 1.78×`) | **`194.8`** | **`4.44`** | `55.6 / 49.4 / 51.2 / 0.3579` | **`+0.0851 (+20.8%) [+0.0626,+0.1123]`** | `69.1% / 0.5292` | **`96.2% / 0.802`** | `92.3% / 0.726` | `63.0% / 0.4692` | **`26.2% / 0.155`** |
| **`C11_v3aNp15Pos + U2m35`** (**Primary**) | **`3,833`** (`1.47× / 1.93×`) | **`224.8`** | **`4.64`** | **`56.6 / 50.4 / 52.3 / 0.3642`** | **`+0.0945 (+23.1%) [+0.0703,+0.1242]`** | **`71.0% / 0.5464`** | **`96.2% / 0.817`** | `92.3% / 0.732` | **`65.3% / 0.4869`** | **`26.0% / 0.148`** |
| `C6_v3bNp20Pos + U2m35` (Max) | `3,985` (`1.52× / 2.01×`) | `246.0` | `4.74` | `58.6 / 51.9 / 54.3 / 0.3689` | `+0.1098 (+26.8%) [+0.0805,+0.1427]` | `73.9% / 0.5533` | `95.2% / 0.795` | `92.3% / 0.724` | `69.2% / 0.5002` | `25.8% / 0.151` |

### Strict Class 3B (Leave-Congener-Cluster-Out, `T < 0.72`)

| Config | Cands/mol (`vs 5b / 19a`) | ALL Pool / R@25 / R@50 / MRR@25 | `ΔR@25 vs 5b` (`rel`, `[95% CI]`) | `NP-637` R@25 / MRR | `Enveda` (`105`) R@25 / MRR | `TIMS` (`13`) R@25 / MRR | `GNPS-COCO` (`519`) R@25 / MRR | `GNPS-Analog` (`538`) R@25 / MRR |
|---|---:|---|---|---|---|---|---|---|
| `0_w19a_baseline` | `1,982` (`0.76× / 1.00×`) | `23.6 / 20.9 / 21.8 / 0.1402` | `-0.0766 (-26.9%)` | `34.9% / 0.2359` | `74.3% / 0.555` | `92.3% / 0.606` | `25.4% / 0.1620` | `4.3% / 0.027` |
| **`1_w20c_5b_baseline`** | `2,607` (`1.00× / 1.32×`) | `33.1 / 28.5 / 30.0 / 0.1903` | ref | `46.3% / 0.3137` | `77.1% / 0.555` | `92.3% / 0.496` | `38.9% / 0.2604` | `7.4% / 0.044` |
| `U2b_lo_m35_42` (`U2` alone) | `2,899` (`1.11× / 1.46×`) | `35.1 / 30.3 / 31.7 / 0.1991` | `+0.0179 (+6.3%) [+0.0095,+0.0283]` | `48.2% / 0.3260` | `79.0% / 0.578` | `92.3% / 0.495` | `40.8% / 0.2708` | `9.1% / 0.049` |
| `U1d_nphi15_poslo` (`U1` alone) | `3,227` (`1.24× / 1.63×`) | `40.3 / 34.1 / 36.2 / 0.2245` | `+0.0562 (+19.7%) [+0.0349,+0.0822]` | `52.7% / 0.3571` | `81.9% / 0.573` | `92.3% / 0.623` | `45.9% / 0.3069` | `12.1% / 0.067` |
| `U1f_v3b_np20_poslo` (`U1` alone) | `3,663` (`1.40× / 1.85×`) | `40.9 / 35.1 / 36.9 / 0.2233` | `+0.0655 (+23.0%) [+0.0435,+0.0928]` | `54.5% / 0.3566` | `78.1% / 0.556` | `84.6% / 0.566` | `49.1% / 0.3110` | `12.1% / 0.065` |
| **`C2_nphi15Pos + U2m35`** (Lean) | **`3,529`** (`1.35× / 1.78×`) | `41.9 / 35.2 / 37.6 / 0.2268` | **`+0.0672 (+23.6%) [+0.0415,+0.0972]`** | `54.0% / 0.3640` | **`82.9% / 0.587`** | **`92.3% / 0.604`** | `47.2% / 0.3129` | **`13.0% / 0.064`** |
| **`C11_v3aNp15Pos + U2m35`** (**Primary, cond-OOF**) | **`3,824`** (`1.47× / 1.93×`) | **`42.5 / 36.1 / 38.3 / 0.2286`** | **`+0.0757 (+26.6%) [+0.0495,+0.1061]`** | **`55.6% / 0.3650`** | **`82.9% / 0.590`** | **`92.3% / 0.610`** | **`49.1% / 0.3133`** | **`13.0% / 0.067`** |
| **`C11_v3aNp15Pos + U2m35`** (**Primary, regime-blind 3A wts**) | **`3,824`** (`1.47× / 1.93×`) | **`42.5 / 36.3 / 38.3 / 0.2284`** | **`+0.0774 (+27.1%)`** | **`55.9% / 0.3666`** | **`82.9% / 0.589`** | **`92.3% / 0.668`** | **`49.5% / 0.3124`** | **`13.0% / 0.066`** |
| `C6_v3bNp20Pos + U2m35` (Max) | `3,977` (`1.52× / 2.01×`) | `42.8 / 36.5 / 38.7 / 0.2282` | `+0.0800 (+28.1%) [+0.0544,+0.1108]` | `55.9% / 0.3652` | `80.0% / 0.568` | `84.6% / 0.549` | `50.3% / 0.3196` | `13.6% / 0.066` |

- **Why `C11_v3aNp15Pos + U2m35` (`regime_blind_3a` Stage-1 weights) is the Phase-2 primary:** It beats `C6` on BOTH **Enveda natural products** (`3A 96.2%/0.817` vs `95.2%/0.795`; `3B 82.9%/0.589` vs `80.0%/0.568`) and **TIMS Bench plant standards** (`3B 92.3%/0.668` vs `84.6%/0.549`), uses `21.2 MB` less linear-estimated disk (`224.8 MB`) and `152` fewer cands/mol (`1.47× w20c`, `4.64h` projected Kaggle), while delivering `+23.1%` (3A) / `+27.1%` (3B regime-blind) relative Stage-1 R@25 lift over `w20c_5b`. The 1-molecule TIMS Bench Class 3A Stage-1 dip (`13/13 -> 12/13`, MRR `0.820 -> 0.732`) is explicitly gated in Phase-2: **no TIMS Bench or Enveda loss on coupled `boardsim_ac` / `dev04`**.

---

## 5. Committed Phase-2 Scripts, Hash-Pinned Cache Manifest & Strict `(ds, mid, smi, cls)` Delta Plan (`0.0 CU` Pre-Audit Ready)

All Phase-2 scripts, SHA-256 manifest, and verified local delta pack are committed and unit-tested (`pipeline/tests/test_w23b_mass_vnp_v3_reach.py`):
- **Hash-pinned cache manifest:** [`phase2_cache_manifest.json`](phase2_cache_manifest.json) pins exact byte size and SHA-256 of EVERY reused W19A, W20C, and W23B Phase-1 file; all loaders fail closed on any mismatch.
- **Verified pointwise cache invariance:** Across all `22,059` overlapping `(ds, mid, smi)` rows between W19A (`61,805`) and W20C (`32,428`) — including `1,703` cross-condition rows where `in_3a` or `in_3b` differed — ALL 16 pointwise neural columns (`ens4`, `FLARE v1/v2`, `W13-C1 H1/H2`, `GLACIER v2`, `FIORA-timsTOF v2`) match with **`max_abs_diff = 0.000e+00`** and **`0` NaN mismatches**.
- **Strict `(dataset, molecule_id, smiles, cls)` `F7-AnaCross` keying (ZERO 3A->3B leak):**
  - Cache hits for `anacross_{cls}` require BOTH `in_{cls} == True` AND `np.isfinite(anacross_{cls})`. `anacross_3a` is NEVER copied into `anacross_3b`.
  - Exact verified counts for `C11_v3aNp15Pos_plus_U2m35` (`regime_blind_3a`, [`phase2_delta_pack_manifest.json`](phase2_delta_pack_manifest.json)):
    - Full Top-25 union pool: **`31,349` pairs** (`29,151` in `3a`, `29,119` in `3b`, `26,921` in both)
    - **Stages 1–5 (5 pointwise channels):** `19,152` cached (`12,913` W19A + `6,239` W20C-only = `61.09%`), **`12,197` net-new full 6-channel pairs** + `341` 10-molecule parity overlap (`206` W19A + `135` W20C) = **`12,538` GPU delta pairs** (`12,088` unique SMILES).
    - **Stage 6 (`F7-AnaCross`):** `17,525/29,151` valid cached 3A (`394` 3A-only backfill), `17,084/29,119` valid cached 3B (**`443` AnaCross-3B-only backfill pairs**). On GPU, Stage 6 scores **fresh full-slate** `anacross_3a` (`cond_col="in_3a"`, `1,821` ctx) and `anacross_3b` (`cond_col="in_3b", exclude_t72=True`, `1,847` ctx, **`t72_violations=0`**), masking `~in_3a` / `~in_3b` to `NaN` and verifying `blind_max_abs == 0.0`.
    - **Blind tarball verified (`0` truth columns):** `phase2_delta_data.tar.gz` (`56.3 MB`, `SHA-256 = b518a1293468eab6...`).
    - **Revised Calibrated GPU Estimate (anchored to W20C's measured `phase2_delta_score_meta.json`):** **`~49.1 min` (`~0.98 CU` nominal @ `1.20 CU/hr`, `~1.60 CU` conservative @ `1.96 CU/hr`) on Colab T4**, or **`~27.6 min` (`~1.25 CU` @ `2.73 CU/hr`) on Colab L4**.
- **Colab discipline:** Named session `-s w23b-mass-vnp-p2`, `allow_pickle=False`, `weights_only=True`, explicit `--timeout-seconds` & `--max-cu-budget`, and guaranteed outer `finally: colab stop -s w23b-mass-vnp-p2` guard (`--launch-colab --dry-run` verified at `0.0 CU`).

Once Opus Round-2 Pre-GPU Audit returns `PASS` and GPU budget is approved:
```bash
# 1. (Already built & verified locally at 0.0 CU) Build Phase-2 delta pack for C11:
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_build_delta_pool.py \
  --config C11_v3aNp15Pos_plus_U2m35 --workers 12

# 2. Launch Colab T4 delta GPU scoring (~0.98-1.60 CU, auto-stop VM in finally:):
.venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_colab_score_delta.py \
  --launch-colab -s w23b-mass-vnp-p2 --gpu T4 --max-cu-budget 3.5 --timeout-seconds 5400

# 3. Local 0-CU 10-mol T4-vs-T4 parity check & cache merge + coupled boardsim_ac dev_2_3 (0.501 & 0.501+w22b):
.venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_colab_score_delta.py --verify-and-merge
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_eval_coupled_boardsim.py --n-boot 2000
```

---

## 6. Reproduce Phase 1 & Pre-GPU Dry-Runs (`0.0 CU`, Local CPU)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/upgrade0_w22b_w20c_synergy.py --n-boot 2000
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u1_build_tier2_parents.py --workers 14
MASS_SPEC_DISABLE_FAST_CHEM=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u2_reactions_catalog.py --n-sample 20000 --workers 8
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u2_bench_new_rxns.py --workers 10 --torch-threads 10
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u2_bench_cascades_top50.py --workers 10 --torch-threads 10
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u1_stage0_enum_tier2.py --workers 14
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u1_score_selected_tier2.py --specs "P_v3_lean:all,P_v3c:poslo" --torch-threads 14
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u1_u2_crossterm.py --workers 8 --torch-threads 8
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u1_u2_stage1_fusion.py --threads 14 --n-boot 2000
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/u1_u2_sweetspot_check.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_build_delta_pool.py --config C11_v3aNp15Pos_plus_U2m35 --workers 12
.venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_colab_score_delta.py --launch-colab --dry-run -s w23b-mass-vnp-p2 --gpu T4 --max-cu-budget 3.5
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w23b_mass_vnp_v3_reach/phase2_eval_coupled_boardsim.py --dry-run-synthetic --n-boot 100
```
