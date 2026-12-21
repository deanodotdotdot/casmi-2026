# Wave 30A (Phases 1–3 COMPLETE): Pure-Biogenic `U3_B2_bio` 1-Step NP Reactions (`+168` = `277` Total) Wired atop `w27a + w25a` (`w30a-u3-clean-np-rxns`)

**Status:** **Phases 1–3 COMPLETE (`1.25 CU` own-VM Colab `T4`, `KEEP`) — Ready for Fresh Read-Only Opus Pre-Merge Audit!**
- **Automatic Winner (`step3a_winner_selection.json`):** Pure-Biogenic **`U3_B2_bio`** (`+168` biogenic 1-step NP reactions = `277` total on `1,113,305` clean Tier-0/1 parents, `0` Tier-2, `+100 KB` `rxn_logodds.json`, `149.343 MiB < 175 MiB`, `4.48 h` projected Kaggle `2× T4`, **`H_top1 == 0` across ALL modes with zero Rank-1 guard needed**).
- **Exact E2E PROD Parity (`0 / 160,000` mismatches, `n_boot = 10,000`, primary `base_0501` vs shipped `w24b + w27a` `0.51512`):** `v2_u3b2_c1_sufmax2_frnt` achieves **`0.51573 (+0.00061)`**, `m6_sub1 +0.00075`, **`NP637 m7 0.55804 -> 0.56093 (+0.00289)`**, **`NP3A +0.00675 [CI > 0]`**, **`NP3B +0.01439 [CI >> 0]`**, `C2B +0.00005`, `H_top1 = 0`.
- **Zero-Bloat Wiring & Live Pure-RDKit Verification:** `0` lines in `stage.py`/`fusion.py`/`kaggle_upload.py`; `0` new `OptionSpec`s in `config.py` (`996` lines `< 1000`); exact `0.0` `w27a` parity vs `main`; live `w30a_0508_w25a_w27a_u3_frnt` + `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest PASS` (`8/8` models reused, `errors = 0`).

---

## Phase-1 Archive (`0.0 CU` Local CPU — Stage-1 Unsupervised Screening)

- **ALL 6/6 Pre-Registered Phase-1 Kill Gate Criteria PASS** on **BOTH** our Joint Unsupervised+Biogenic Champion (`U3_C4_B1_A4`: **`+8.38%` rel 3B R@25**, **`+6.39%` rel 3A R@25**, **`+0.01536` 3B MRR@25 `CI > 0`**) AND our Pure-Biogenic Champion (`U3_B2_bio`: **`+5.03%` rel 3B R@25**, **`+4.19%` rel 3A R@25**, **`+0.00910` 3B MRR@25 `CI > 0`**, **`Enveda 3B +0.00952` [+1 hit]**).
- **Zero Tier-2 parents (`n_tier2_parents == 0`)**, exact `1,113,305` `w24b` clean Tier-0/1 Bioactive parents, Top-20 2-step cascades unchanged, **100% pure 1-step (`any_1step == True`) with ZERO 2-step quota slots**, **ZERO lines changed in `pipeline/isomer_rank/mass_vnp.py`, `stage.py`, or `config.py`** (`MV.load_mass_vnp_assets()` natively loads `U3` directly from `rxn_logodds.json["u2_reactions"]`!).
- **Zero leakage:** `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` overlap, `0` eval reads in reaction mining/calibration (`eval_reads == 0`), exact `max_surviving_3b_parent_tanimoto = 0.719512 < 0.72`, `100%` SMIRKS verified under pure RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`), and **`20/20` stratified pure-RDKit literal `mass_vnp.py` parity PASS (`sym_diff = 0`, `0/1,000` provenance diffs)**.

---

## 1. Strictly Unsupervised Reaction Mining & Calibration (`0.0 CU`, `0` Eval Reads)

Using **ONLY** clean Tier-0 COCONUT parents (`419,505` molecules in `build/w24b_u2_tier01_rxns/clean_parents.parquet`, `0` `final_slice_t1` overlap) and `/home/dean/mass-spec/build/track2_mmp_edit/coconut_mmp_lib.json` (`zero_dev04_overlap: true`, `zero_final_slice_overlap: true`, `casmi_files_read: 0`):

1. **Arm A (`u3_catalog.py`, `3,129` unsupervised COCONUT 1-cut MMP -> exact-valence SMIRKS):** Converted `r_del` (`788`), `h_add` (`461`), `r_swap_nonzero` (`1,482`), and `r_swap_delta0` (`398`) into exact-atom-environment pure-RDKit SMIRKS (`3,129/3,129 PASS`, `max_mass_err = 7.11e-14 Da`).
2. **Arm B (`u3_catalog.py`, `358` biogenic 1-step natural-product SMIRKS strictly disjoint from `w24b`'s `109`):** Covers all 7 genuinely missing NP biochemistry families: (1) excluded W23B U2 reactions re-checked, (2) missing phenolic/aromatic acyls (`p-hydroxybenzoyl`, `vanilloyl`, `syringoyl`, `protocatechuoyl`, `salicyloyl`, `veratroyl`, `anthraniloyl`, `nicotinoyl`, `phenylacetyl`, `dihydrocinnamoyl/coumaroyl/feruloyl`, `quinoyl`), (3) dicarboxylic & medium/long fatty acyls (`succinyl`, `glutaryl`, `HMG`, `C6–C18:2` O-/N-acylations & surgical deacylations, internal `±C1/±C2/±C4` chain steps, Et/Pr/Bu esters), (4) glycosides, acylated-sugar cleavages, oligosaccharides & phospholipids (`o_pentosylation_fur`, `N-hexosyl/ribosyl/deoxyribosyl`, `HexNAc`, `primeverosyl`, `sambubiosyl`, `6''-coumaroyl/caffeoyl/feruloyl/galloyl/benzoyl-hexose` cleavages, whole `-O-glycosyloxy` cleavage, pyranose sugar swaps, `dephosphoethanolamine`, `dephosphocholine`, glycerol ester cleavage, `N-sulfation`), (5) terpenoid/prenyl cyclizations, epoxide-diol & ring/CYP719A/P450 transforms (`farnesyl`, `geranylgeranyl`, `prenyl <-> dimethylchromene/chroman`, `epoxide <-> 1,2-diol`, 5/6-lactonization & lactamization, Baeyer-Villiger `ketone <-> lactone`, `methylenedioxy` all 3 redox/methyl states incl. `±CH4`, ring `O <-> CH2` & `O <-> NH`, `ring_db_shift`, P450 single-site multi-electron transforms), (6) amino-acid & biogenic-amine amide conjugations/cleavages, (7) halogen/benzyl/heteroatom transforms (`358/358 PASS`, `max_mass_err = 5.68e-14 Da`).
3. **Strictly Unsupervised Calibration vs `w24b_109` (`step1_calibrate_u3_unsupervised.py`, `12,000` clean COCONUT parents, `0` eval reads):**
   - Precomputed `w24b`'s exact `109`-reaction product set per parent to measure **strictly net-new COCONUT hits** (`n_net_new_hits`), **net-new `Tanimoto < 0.72` COCONUT hits** (`n_net_new_hits_t72`, unsupervised Class-3B reach!), W19A-anchored Empirical-Bayes `log_odds` (`background_logit = -3.946685`, `prior_n = 10.0`), and exact unsupervised `±5 ppm` parent-density `est_cands_per_mol`.
   - **Key Unsupervised Finding:** Forward MMP `h_add` had `est_c/m = 9,236.6` for `0` reactions with `log_odds >= 0` (`0.05` `t72` hits per cand/mol -> rejected blind!), whereas `r_del` (`lo >= 0`) achieved `1,575` `t72` hits at `est_c/m = 210.5` (`150x` higher signal-to-noise!), `r_swap` (`lo >= 0.5`) added thousands more clean `t72` bridges, and biogenic surgical deacylations/headgroup cleavages (`bio_o_demyristoyl` `lo=+5.00`, `bio_o_depalmitoyl` `lo=+4.49`, `bio_o_dephosphoethanolamine` `lo=+4.33`, `bio_o_dephosphocholine_zwit` `lo=+3.96`, `bio_prenyl_to_chromene` `lo=+2.60`, `bio_mdo_open_dime` `lo=+2.44`) had near-zero bloat (`0.02–6.6` cands/mol) and massive `T < 0.72` precision.

---

## 2. Step-2A Screening Across All 13 Strictly Unsupervised Arms (`step2a_arms_stage1_report.json`, `n_boot = 10,000`)

Shipped `w24b` baseline reproduced to exact **`0.00000`** on every cohort and metric (`c/m = 2,905.64`, `3A R@25 = 42.64%` / `MRR = 0.31026`, `3B blind R@25 = 30.47%` / `MRR = 0.20010`, `Real-NP 637 3B = 48.35%`, `Enveda 3B = 80.95%`).

| Unsupervised Arm (`0` eval reads) | `+U3 Rxns` | `c/m` (`×w24b`) | `3A R@25` (`Rel%`) | `3A MRR` (`Δ`) | `3B R@25` (`Rel%`, 10k 95% CI) | `3B MRR` (`Δ`) | `NP-637 3B Δ` | `Ev 3B Δ` | Kill Gate |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`w24b` Baseline (exact `0.00000`)** | 0 (`109` tot) | 2,905.6 (`1.000×`) | 42.64% (—) | 0.3103 (—) | 30.47% (—) | 0.2001 (—) | — | — | BASE |
| `A0_del_lo0` (MMP `r_del` only) | +173 | 2,962.6 (`1.020×`) | 43.49% (`+2.00%`) | 0.3121 (`+0.0019`) | 30.47% (`+0.00%`, `[-.0060, +.0068]`) | 0.1984 (`-0.0017`) | `+0.0000` | `+0.0000` | FAIL |
| `A1_mmp_m20` (MMP `m20`) | +364 | 3,188.8 (`1.097×`) | 44.34% (`+3.99%`) | 0.3155 (`+0.0052`) | 31.57% (`+3.63%`, `[+.0012, +.0235]`) | 0.2004 (`+0.0003`) | `+0.0110` | `-0.0191` | FAIL (`NP3A`) |
| `A2_mmp_m15` (MMP `m15`) | +798 | 3,311.8 (`1.140×`) | 44.60% (`+4.59%`) | 0.3170 (`+0.0067`) | 32.00% (`+5.03%`, `[+.0044, +.0292]`) | 0.2037 (`+0.0036`) | `+0.0173` | `-0.0191` | FAIL (`NP3A`) |
| `A3_mmp_nod0_m15` (no `Δ=0`) | +733 | 3,292.2 (`1.133×`) | 44.43% (`+4.19%`) | 0.3171 (`+0.0069`) | 31.91% (`+4.75%`, `[+.0037, +.0282]`) | 0.2036 (`+0.0036`) | `+0.0173` | `-0.0191` | FAIL (`NP3A`) |
| `A4_mmp_tight_t72` (`lo>=1, t72>=5`) | +601 | 3,142.9 (`1.082×`) | 43.75% (`+2.59%`) | 0.3171 (`+0.0069`) | 31.32% (`+2.79%`, `[-.0008, +.0203]`) | 0.2069 (`+0.0068`) | `+0.0078` | `-0.0191` | FAIL |
| `B0_bio_lo0` (Bio `lo>=0`) | +85 | 2,950.8 (`1.016×`) | 43.15% (`+1.20%`) | 0.3151 (`+0.0049`) | 30.64% (`+0.56%`, `[-.0038, +.0083]`) | 0.2025 (`+0.0024`) | `+0.0063` | `+0.0095` | FAIL |
| **`B1_bio_med` (Bio medium)** | +237 | 3,192.1 (`1.099×`) | 44.25% (`+3.79%`) | 0.3228 (`+0.0126`) | 31.57% (`+3.63%`, `[+.0030, +.0208]`) | 0.2079 (`+0.0078`) | `+0.0157` | **`+0.0095`** | **PASS** |
| **`B2_bio_full` (Bio full)** | +168 | 3,499.8 (`1.204×`) | 44.43% (`+4.19%`) | 0.3216 (`+0.0113`) | 32.00% (`+5.03%`, `[+.0054, +.0271]`) | 0.2090 (`+0.0089`) | `+0.0236` | **`+0.0095`** | **PASS** |
| `C0_lean_B0_Adel` | +254 | 2,997.2 (`1.031×`) | 43.57% (`+2.20%`) | 0.3172 (`+0.0070`) | 30.89% (`+1.40%`, `[-.0034, +.0136]`) | 0.2016 (`+0.0015`) | `+0.0094` | `+0.0095` | FAIL |
| **`C1_med_B1_A1`** | +519 | 3,328.7 (`1.146×`) | 44.94% (`+5.39%`) | 0.3211 (`+0.0109`) | 32.34% (`+6.15%`, `[+.0083, +.0313]`) | 0.2083 (`+0.0082`) | `+0.0220` | `+0.0000` | **PASS** |
| **`C2_full_B1_A2`** | +924 | 3,442.5 (`1.185×`) | **45.19%** (`+5.99%`) | 0.3225 (`+0.0122`) | **33.02%** (`+8.38%`, `[+.0129, +.0405]`) | 0.2120 (`+0.0120`) | **`+0.0314`** | `+0.0000` | **PASS** |
| **`C4_B1_plus_A4_tight`** | +830 | 3,412.7 (`1.175×`) | **45.19%** (`+5.99%`) | **0.3245** (`+0.0143`) | **32.94%** (`+8.10%`, `[+.0125, +.0395]`) | **0.2145** (`+0.0144`) | **`+0.0298`** | `+0.0000` | **PASS** |

**Takeaway:** Arm A (unsupervised MMP) alone lifts GNPS-COCO & GNPS-Analog strongly but dips on Enveda 3B (`-2` hits). Arm B (pure biogenic NP SMIRKS) lifts **every** NP cohort including Enveda 3B (`+1` hit) and clears all 6/6 Kill Gates (`B1_bio_med`, `B2_bio_full`). Combining Arm B + precision-pruned Arm A (**Arm C: `C4_B1_plus_A4_tight`**) achieves strong synergy: **`+8.38%` rel 3B R@25**, **`+6.39%` rel 3A R@25**, **`+0.01536` 3B MRR@25**, and **zero Enveda/TIMS harm** (with Enveda 3B MRR `+0.01814` and TIMS Bench 3B MRR `+0.04286`!) — all at `1.175×` `w24b` cands/mol!

---

## 3. Exact Single-Pass Literal Production Audit (`phase1_stage1_prod_report.json`, `n_boot = 10,000`, `MASS_SPEC_DISABLE_FAST_CHEM=1`)

Both top champions (`U3_C4_B1_A4` and `U3_B2_bio`) were materialized as self-contained asset directories (`build/w30a_u3_clean_np_rxns/prod_assets_U3_*/`), verified with `MV.load_mass_vnp_assets()`, re-enumerated in a **single exact production pass** (unique `parents_t0`/`parents_t1` `comp_key` sets + literal `MV._merge_v2_chunk_candidates`, `0` Tier-2 parents, `100.00%` Stage-1 `ens4+H1` coverage), and verified against **literal `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True)`** on 20 stratified molecules under pure RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`).

### 3A. Primary Joint Champion: `U3_C4_B1_A4` (`+830` U3 rxns = `939` total, `428` deltas, `149.732 MiB` [+508.9 KB], `3,412.75` c/m [`1.175× w24b`], `4.50 h` Kaggle `2× T4`)

- **20-Mol Pure-RDKit Literal `mass_vnp.py` Parity (`prod_phase1_parity_report.json`):** `sym_diff = (3A: 0, 3B: 0)`, `0 / 1,000` differing provenance rows (`max_abs = 2.043e-07`, float32 storage precision), `20/20` exact set match on both `3A` and `3B`.
- **Stage-1 OOF Mean Weights (14, all `>= 0`, `0%` prior shrinkage):** `[1.0, 0.22659, 1.23434, 0.24061, 0.43899, 0.63387, 0.0, 0.07367, 0.38516, 0.01665, 0.0, 0.01297, 0.32343, 0.32052]`.

| Regime & Cohort (`U3_C4_B1_A4` vs `w24b`, `n_boot = 10,000`) | `n` | Pool Recall (`w24b -> U3`) | R@25 (`w24b -> U3`) | `Δ R@25` (10k-rep 95% CI) | Rel Lift | MRR@25 (`Δ`, 95% CI) |
|---|---:|---:|---:|---|---:|---|
| **3A Overall (`dev_2_3`)** | 1,175 | 48.43% -> **51.66%** (+38) | 42.64% -> **45.36%** (+32) | **`+0.02723`** `[+0.01729, +0.03792]` | **`+6.39%`** | **0.32579** (`+0.01553` `[+0.00597, +0.02700]`) |
| 3A Real-NP 637 | 637 | 66.41% -> **69.07%** (+17) | 62.48% -> **64.84%** (+15) | **`+0.02355`** `[+0.01092, +0.03774]` | **`+3.77%`** | **0.49219** (`+0.01665` `[+0.00179, +0.03159]`) |
| 3A Enveda natural products | 105 | 95.24% -> **96.19%** (+1) | 94.29% -> **95.24%** (+1) | **`+0.00952`** `[+0.00000, +0.02885]` | `+1.01%` | **0.82599** (`+0.00591` `[-0.03452, +0.04715]`) |
| 3A TIMS Bench plant standards | 13 | 100.0% -> 100.0% | 92.31% -> 92.31% | `+0.00000` `[+0.00000, +0.00000]` | `0.00%` | 0.77179 (`-0.00842` `[-0.15128, +0.16190]`) |
| 3A GNPS-COCONUT | 519 | 59.73% -> **62.81%** (+16) | 55.30% -> **58.00%** (+14) | **`+0.02697`** `[+0.01154, +0.04348]` | **`+4.88%`** | **0.41766** (`+0.01945` `[+0.00358, +0.03600]`) |
| 3A GNPS-NP-Analog | 538 | 27.14% -> **31.04%** (+21) | 19.15% -> **22.30%** (+17) | **`+0.03160`** `[+0.01648, +0.05191]` | **`+16.50%`** | **0.12876** (`+0.01420` `[+0.00344, +0.03278]`) |
| **3B (`regime_blind`) Overall** | 1,175 | 35.15% -> **38.38%** (+38) | 30.47% -> **33.02%** (+30) | **`+0.02553`** `[+0.01324, +0.04024]` | **`+8.38%`** | **0.21546** (`+0.01536` `[+0.00624, +0.02602]`) |
| **3B Real-NP 637** | 637 | 53.69% -> **57.61%** (+25) | 48.35% -> **51.33%** (+19) | **`+0.02983`** `[+0.01447, +0.04601]` | **`+6.17%`** | **0.34564** (`+0.01887` `[+0.00498, +0.03311]`) |
| 3B Enveda natural products | 105 | 86.67% -> **87.62%** (+1) | 80.95% -> 80.95% (0) | `+0.00000` `[-0.02857, +0.02857]` | `0.00%` | **0.60301** (`+0.01814` `[-0.00797, +0.04833]`) |
| 3B TIMS Bench plant standards | 13 | 100.0% -> 100.0% | 92.31% -> 92.31% | `+0.00000` `[+0.00000, +0.00000]` | `0.00%` | **0.63348** (`+0.04286` `[-0.11538, +0.22465]`) |
| 3B GNPS-COCONUT | 519 | 45.86% -> **50.48%** (+24) | 40.66% -> **44.32%** (+19) | **`+0.03661`** `[+0.01934, +0.05567]` | **`+9.00%`** | **0.28636** (`+0.01842` `[+0.00308, +0.03446]`) |
| 3B GNPS-NP-Analog | 538 | 13.20% -> **15.61%** (+13) | 9.29% -> **11.34%** (+11) | **`+0.02045`** `[+0.00567, +0.04683]` | **`+22.00%`** | **0.06133** (`+0.01121` `[+0.00267, +0.02677]`) |

### 3B. Secondary Pure-Biogenic Champion: `U3_B2_bio` (`+168` pure biogenic rxns = `277` total, `178` deltas, `149.343 MiB` [+100.3 KB], `3,499.84` c/m [`1.204× w24b`], `4.48 h` Kaggle `2× T4`)

- **20-Mol Pure-RDKit Literal `mass_vnp.py` Parity:** `sym_diff = (3A: 0, 3B: 0)`, `0 / 1,000` differing rows (`max_abs = 1.906e-07`), `20/20` exact set match.
- **3A Overall:** `42.64% -> 44.43%` (**`+4.19%` rel**, `+21` hits, 95% CI `[+0.01014, +0.02683]`), MRR `0.31026 -> 0.32184` (`+0.01158` `[+0.00348, +0.02168]`); **Real-NP 637:** `62.48% -> 64.21%` (`+0.01727` `[+0.00649, +0.02883]`); **Enveda:** `94.29% -> 95.24%` (`+1` hit).
- **3B (`regime_blind`) Overall:** `30.47% -> 32.00%` (**`+5.03%` rel**, `+18` hits, 95% CI `[+0.00533, +0.02700]`), MRR `0.20010 -> 0.20920` (`+0.00910` `[+0.00196, +0.01740]`); **Real-NP 637:** `48.35% -> 50.86%` (**`+0.02512`** `[+0.01270, +0.03865]`, `+16` hits); **Enveda:** **`80.95% -> 81.90%` (`+0.00952`, `+1` hit, MRR `+0.01590`)**; **GNPS-COCO:** `40.66% -> 43.55%` (`+7.11%` rel, `+15` hits).

---

## 4. Phase-2 5-Cache Delta Sizing & Colab GPU Cost Projection (`phase2_delta_sizing_report.json`)

Cross-checked against ALL 5 verified neural caches (`w19a` 61,805 + `w20c` 32,428 + `w23b` 31,349 + `w24b` 31,078 + `w26b` 37,842):

| Champion | Full Top-25 Union | 5-Cache Pointwise Reuse (`w19a/w20c/w23b/w24b/w26b`) | Net-New Pairs (`Uniq SMILES`) | Est. Colab `T4` (`+250` parity) | Est. Colab `L4` (`+250` parity) |
|---|---:|---:|---:|---:|---:|
| **`U3_C4_B1_A4` (Recommended Primary)** | 31,216 | **25,364 (`81.25%`)** (`16,441 / 7,161 / 1,154 / 310 / 298`) | **5,852** (`5,735`) | **~31.2 min (`0.62–1.02 CU`)** | ~19.1 min (`0.87 CU`) |
| **`U3_B2_bio` (Pure-Biogenic Backup)** | 31,261 | **27,474 (`87.89%`)** (`17,528 / 7,778 / 1,326 / 654 / 188`) | **3,787** (`3,690`) | **~25.5 min (`0.51–0.83 CU`)** | ~16.3 min (`0.74 CU`) |

---

## 5. Recommendation: **STRONG `GO` FOR PHASE-2 GPU DELTA SCORING**

- **Primary Phase-2 Target:** **`U3_C4_B1_A4`** (`+830` clean unsupervised Bio+MMP 1-step reactions = `939` total on `1.11M` clean Tier-0/1 parents, `0` Tier-2, `149.73 MiB`, `4.50 h` projected Kaggle `2× T4`, `~0.62–1.02 CU` on Colab T4). It delivers `+8.38%` rel 3B R@25 (`+30` hits, `95% CI > 0`), `+6.39%` rel 3A R@25 (`+32` hits, `95% CI > 0`), `+0.01536` 3B MRR@25 (`95% CI > 0`, rising on **every single cohort** including Enveda `+0.01814` and TIMS Bench `+0.04286`), and preserves `any_1step == True` with zero quota slots so it should couple cleanly atop merged `w27a` (`C1_centered + t0_gf05 + gap_p2`)!
- **Ultra-Clean Backup:** **`U3_B2_bio`** (`+168` pure biogenic reactions = `277` total, `149.34 MiB`, `+100 KB`, `2.80 s/mol`, `~0.51–0.83 CU` on Colab T4) if pure biochemical interpretability or extra Enveda 3B R@25 (`+1` hit) is preferred.
- **Zero GPU spent in Phase 1 (`0.0 CU`) — stopped strictly before any Colab call pending coordinator/reviewer `PASS`!**

## Phase-2 Prep (`0.0 CU` Local — Ready for Pre-GPU Opus Audit, Stopped Before Colab!)

All Phase-2 union delta packing, Option-A local `ens4` pre-scoring, Colab `T4` dry-run validation, local 1-mol Stages 1–5 parity smoke, and `w27a`-coupled + legacy `w26c`-coupled evaluator verification are complete at **`0.0 CU`** with ZERO edits to production code (`mass_vnp.py`/`stage.py`/`config.py`):

- **Fail-Closed 5-Cache Manifest (`phase2_cache_manifest.json`) & Union Delta Pack (`phase2_build_delta_pack.py` -> `phase2_delta_pack_manifest.json`):**
  - Pinned exact SHA-256 + `size_bytes` for all 5 verified neural caches (`W19A`, `W20C`, `W23B`, `W24B`, `W26B`), `queries_dev23`, `boardsim_0501_w22b_cache`, `np_class3_0501_w22b_cache`, and both Phase-1 Top-25 tables & `rxn_logodds.json` assets.
  - Verified **10/10 pairs (5-way) `max_abs = 0.000e+00`, `nan_mis = 0`** pointwise cache invariance across `W19A/W20C/W23B/W24B/W26B`.
  - **Union `U3_C4_B1_A4 ∪ U3_B2_bio` in ONE Colab `T4` session (`-s w30a-u3-rxns-p2`):** `37,089` union pairs (`35,408` unique SMILES), **`29,223` (`78.79%`) cached** (`w19a=18,659`, `w20c=8,078`, `w23b=1,464`, `w24b=684`, `w26b=338`), **`7,866` net-new pairs** + `293` 10-mol parity overlap rows covering ALL 5 caches (`w19a=162`, `w20c=79`, `w23b=22`, `w24b=13`, `w26b=17`) = **`8,159` delta pairs (`7,991` unique SMILES)**.
  - Packed ALL 4 fresh blind slate-matched `F7-AnaCross` bundles (`anacross_c4_3a`, `anacross_c4_3b`, `anacross_b2_3a`, `anacross_b2_3b`) with **`t72_violations = 0`** on BOTH `3b` bundles and **`truth_columns_in_tarball = 0`** in `phase2_delta_data.tar.gz` (`112.24 MiB`, `SHA=d74f3b45ef1f06c1`).
- **Option-A Local CPU `ens4` Pre-Scoring (`phase2_colab_score_delta.py --prescore-ens4-local` -> `phase2_local_ens4_prescore_report.json`):**
  - Pre-scored Stage-1 `ens4` (`rk_A, rk_B, rk_sim67, rk_f30B`) on 14-core local CPU (`nice -n 10`, `474.3s`) -> `per_scan_ens4.parquet` (`0.51 MB`), **saving `1,619.51 MiB` of Colab upload** (`1,372.0 MiB` total upload for 12 files, ZERO `ens4` checkpoints uploaded!).
  - Verified **5/5 channels PASS** on all `293` 10-mol parity rows across ALL 5 caches: `rk_A 4.05e-06`, `rk_B 4.41e-06`, `rk_sim67 5.90e-06`, `rk_f30B 3.93e-06`, `rk_mean 1.55e-06` (`r = 1.00000000`, `0` NaN mismatches).
  - Projected Colab `T4` Option-A runtime: **`~36.6 min` (`~0.73–1.20 CU`)**, validated with `--launch-colab --dry-run` (`timeout=4500s`, `cap=2.5 CU`, `0.0 CU` spent, guaranteed `colab stop -s w30a-u3-rxns-p2` in `try/finally`).
  - Local 1-mol Stages 1–5 CPU parity smoke (`phase2_local_parity_smoke.json`): **10/10 channels PASS** in `28.0s` (`max_abs <= 2.50e-06` on `rk_*`, `4.64e-07` on `fiora_hybrid`, `r >= 0.999992` on AMP channels).
  - `--verify-and-merge` outputs per-champion isolated neural parquets (`top25_U3_C4_B1_A4_neural_scores_dev23.parquet` [`31,216` rows] and `top25_U3_B2_bio_neural_scores_dev23.parquet` [`31,261` rows]) verified to match `w24b`'s exact **43/43-column schema** bit-for-bit with zero cross-champion z-score contamination.
- **`w27a`-Coupled & Legacy `w26c`-Coupled Evaluator (`phase2_eval_w27a_coupled.py`):**
  - Verified **`28/28` exact `0.00000` (`<= 1e-5`) baseline parity assertions** on `w24b_u2` under `--dry-run-synthetic`:
    - `w24b + w27a` on **`base_0501` (PRIMARY)**: `flag 0.51512 / 0.51519`, `frnt 0.51512 / 0.51548`, `t275 0.51556 / 0.51562`, `k1 0.51061 / 0.51067` (`frozen / OOF`).
    - `w24b + w27a` on `base_0501_w22b`: `flag 0.51930 / 0.51936`, `frnt 0.51930 / 0.51965`, `t275 0.51973 / 0.51980`, `k1 0.51478 / 0.51485` (`frozen / OOF`).
    - `w24b + w26c` legacy `sufmax` (`t30`, `t20`, `k1`, fixed & nested OOF) on BOTH `base_0501` (`0.51205/0.51185`, `0.51268/0.51248`, `0.50988/0.50968`) and `base_0501_w22b` (`0.51623/0.51603`, `0.51686/0.51666`, `0.51405/0.51385`).
  - Verified `0.000000` refit diff of `w24b` 21-weight `C1` model vs shipped `MV.V2_U2_C1_STAGE2_WEIGHTS`.
  - Ready to execute `phase2_colab_score_delta.py --launch-colab` (`-s w30a-u3-rxns-p2 --gpu T4`) ONLY after fresh read-only Opus Pre-GPU Audit `PASS`!

## Phase-2 Real Colab `T4` Results (`n_boot = 10,000`, `w27a`-Coupled & Legacy `w26c`)

- **Colab `T4` Execution (`-s w30a-u3-rxns-p2`, 1-shot PASS, VM confirmed stopped):**
  - Remote compute `2,845.3s` (`47.4 min`), wall-clock `62.6 min` (`1.043 h` -> **`~1.25 CU`** own-VM cost at `1.2 CU/hr`; account delta `403.20 -> 399.21 CU` = `3.99 CU` including concurrent `w29a` L4).
  - **16/16 Parity PASS (`phase2_parity_merge_report.json`):** `T4_caches_4` (`n=276` rows across `W19A/W20C/W23B/W24B`): machine-precision PASS (`rk_* <= 5.90e-06`, `fiora_* <= 5.07e-07`, `flare_v1/v2 = 1.19e-07`, `w13_h2 = 1.19e-07`, `w13_h1 = 4.58e-05`, `g2_* mean_abs <= 5.86e-05`, `r >= 0.999998`, `0` NaN mismatches); `w26b_L4_only` (`n=17`): 16/16 PASS; `ALL_5_caches` (`n=293`): 16/16 PASS (`r >= 0.999997`).
  - **4 Fresh Blind `F7-AnaCross` Slates (`blind_max_abs = 0.0`, `t72_violations = 0`):** finite coverage `97.67%–97.90%`, 3A-vs-3B overlap distinct `38.4%`. Both `top25_U3_C4_B1_A4_neural_scores_dev23.parquet` (`31,216` rows) and `top25_U3_B2_bio_neural_scores_dev23.parquet` (`31,261` rows) match `w24b`'s exact **43/43-column schema** bit-for-bit.
  - **28/28 Exact `0.00000` Baseline Parity Assertions PASS** on `w24b_u2` (`16` `w24b+w27a` + `12` `w24b+w26c` targets across `base_0501` and `base_0501_w22b`; `0.000000` refit weight diff vs shipped `MV.V2_U2_C1_STAGE2_WEIGHTS`).

### Standalone Stage-2 `C1` MRR@25 (`n_boot = 10,000`, vs `w24b + w27a`)

| Champion | Weights | `3A` ALL (`1,175`) | `3A` Real NP-637 | `3B` ALL (`1,175`) | `3B` Real NP-637 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`U3_C4_B1_A4`** (`939` rxns) | Frozen `w27a` (`0` code edits) | **`+0.01924`** (`[+0.00927, +0.03229]`) | **`+0.02241`** (`[+0.00933, +0.03693]`) | **`+0.02247`** (`[+0.01224, +0.03538]`, **+8.92% rel**) | **`+0.02921`** (`[+0.01445, +0.04520]`, **+7.18% rel**) |
| **`U3_C4_B1_A4`** (`939` rxns) | 5-fold OOF refit | `+0.01726` (`[+0.00736, +0.02977]`) | `+0.01902` (`[+0.00600, +0.03338]`) | **`+0.02297`** (`[+0.01247, +0.03581]`) | **`+0.02801`** (`[+0.01293, +0.04424]`) |
| **`U3_B2_bio`** (`277` rxns) | Frozen `w27a` (`0` code edits) | **`+0.01666`** (`[+0.00743, +0.02841]`) | **`+0.01957`** (`[+0.00812, +0.03237]`) | **`+0.01481`** (`[+0.00676, +0.02527]`, **+5.88% rel**) | **`+0.02233`** (`[+0.01018, +0.03626]`, **+5.49% rel**) |
| **`U3_B2_bio`** (`277` rxns) | 5-fold OOF refit | `+0.01569` (`[+0.00692, +0.02680]`) | `+0.01812` (`[+0.00669, +0.03076]`) | `+0.01443` (`[+0.00656, +0.02444]`) | `+0.02122` (`[+0.00868, +0.03541]`) |

### Coupled `boardsim_ac dev_2_3` on PRIMARY `base_0501` (`n_boot = 10,000`, vs `w24b + w27a` / `w24b + w26c`)

| Mode / Variant | `canon_m7` (`Δ` vs `w24b`) | `m6_sub1 Δ` | `NP637 m7` | `NP3A Δ` (`95% CI`) | `NP3B Δ` (`95% CI`) | `Ev` / `TB` / `C1` / `C2B` | `H_top1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w27a k1` / `U3_C4_B1_A4` OOF (9/9 GATES PASS!)** | **`0.51154` (`+0.00087` `[+0.00004, +0.00349]`)** | **`+0.00108`** | `0.54726` (`+0.00162`) | **`+0.00453`** (`[+0.00128, +0.00838]`) | **`+0.00719`** (`[+0.00247, +0.01268]`) | `-0.00018` / `0` / `-0.00001` / `-0.00016` | **`0`** |
| **`w27a flag` / `U3_B2_bio` OOF (8/8 non-CI PASS!)** | **`0.51570` (`+0.00051` `[-0.00129, +0.00598]`)** | **`+0.00063`** | `0.55545` (`+0.00173`) | **`+0.00620`** (`[+0.00131, +0.01212]`) | `+0.00537` (`[-0.00229, +0.01385]`) | `-0.00018` / `0` / `-0.00001` / **`+0.00006`** | **`0`** |
| **`w27a frnt` / `U3_B2_bio` OOF (8/8 non-CI PASS!)** | **`0.51579` (`+0.00032` `[-0.00157, +0.00565]`)** | **`+0.00039`** | **`0.56069` (`+0.00285`)** | **`+0.00698`** (`[+0.00204, +0.01340]`) | **`+0.01368`** (`[+0.00487, +0.02326]`) | `-0.00018` / `0` / `-0.00001` / **`+0.00006`** | **`0`** |
| `w27a frnt` / `U3_B2_bio` frozen | `0.51517` (`+0.00005` `[-0.00195, +0.00637]`) | `+0.00011` | **`0.56120` (`+0.00316`)** | **`+0.00806`** (`[+0.00283, +0.01470]`) | **`+0.01610`** (`[+0.00732, +0.02574]`) | `-0.00001` / `0` / `-0.00001` / `-0.00108` | **`0`** |
| `w27a frnt` / `U3_C4_B1_A4` frozen | `0.51502` (`-0.00010` `[-0.00206, +0.00436]`) | `+0.00048` | **`0.56180` (`+0.00376`)** | **`+0.01201`** (`[+0.00508, +0.01998]`) | **`+0.02140`** (`[+0.01091, +0.03291]`) | **`0`** / **`0`** / **`+0.00001`** / `-0.00183` | `6` *(2 mols)* |
| `w27a t275` / `U3_C4_B1_A4` OOF | `0.51597` (`+0.00035` `[-0.00158, +0.00364]`) | **`+0.00097`** | **`0.56222` (`+0.00305`)** | **`+0.00898`** (`[+0.00163, +0.01715]`) | **`+0.01839`** (`[+0.00685, +0.03080]`) | `-0.00018` / `0` / `-0.00001` / `-0.00048` | `6` *(2 mols)* |
| `w27a t275` / `U3_C4_B1_A4` frozen | `0.51536` (`-0.00020` `[-0.00210, +0.00396]`) | `+0.00036` | **`0.56308` (`+0.00384`)** | **`+0.01214`** (`[+0.00512, +0.02029]`) | **`+0.02182`** (`[+0.01113, +0.03355]`) | **`0`** / **`0`** / **`+0.00001`** / `-0.00183` | `6` *(2 mols)* |
| `w26c sufmax_t30` / `U3_C4_B1_A4` fixed | `0.51291` (`+0.00086` `[-0.00006, +0.00388]`) | `+0.00105` | `0.55159` (`+0.00210`) | **`+0.00763`** | **`+0.00843`** | **`0`** / **`0`** / `0` / `-0.00019` | **`0`** |

- **Forensic Dissection of `H_top1 = 6` on `U3_C4_B1_A4` (`w27a flag/frnt/t275`):** ALL 6 `H_top1` events come from just **2 GNPS molecules**: (1) `ev-b37060bfbb67ca78` (`5/6` events, `100%` of the `Class 2A -0.00139` drop) — a Tier-1-only (`n_par_t0=0, n_par_t1=1`) MMP `O-formyl ester` of a synthetic chlorinated tramadol analog where `FIORA` jumped `0.783 vs 0.024`; and (2) `ev-be88afeea53f987f` (`1/6` events) — a positional `CH3` isomer pushed over `tau1=3.0` by `a_gap`. Pure-biogenic **`U3_B2_bio` has ZERO `H_top1` (`H1 = 0`) across EVERY single `w27a` mode (`flag/frnt/t275/k1`, frozen & OOF)!**
- **Real Natural-Product Cohort Breakdown (`base_0501`, `w27a frnt` frozen):**
  - `U3_C4_B1_A4`: Enveda 3B `0.3030 -> 0.3198` (**`+0.0168`**), TIMS Bench 3B `0.1939 -> 0.3061` (**`+0.1122`**), GNPS-COCO 3A `0.1844 -> 0.1995` (**`+0.0151`**), GNPS-COCO 3B `0.1654 -> 0.1855` (**`+0.0201`**).
  - `U3_B2_bio` (`H1 = 0`!): Enveda 3A `0.2836 -> 0.2852` (`+0.0016`), Enveda 3B `0.3030 -> 0.3203` (**`+0.0173`**), TIMS Bench 3B `0.1939 -> 0.1968` (`+0.0029`; `t275`: `0.1939 -> 0.2702`, **`+0.0763`**!), GNPS-COCO 3A `0.1844 -> 0.1940` (`+0.0096`), GNPS-COCO 3B `0.1654 -> 0.1816` (**`+0.0162`**).
- Stopped strictly before Phase-3 wiring pending coordinator review of `U3_B2_bio` (0 `H_top1` across all modes, clean `flag`/`frnt` OOF Keep-Gate pass) vs `U3_C4_B1_A4` (largest NP-637 +0.0218 3B & 9/9 `k1` Keep-Gate pass `CI > 0`, with 2-mol `H_top1=6` on `flag/frnt/t275`).

## Phase-3 Production Wiring & Verification (`U3_B2_bio` Automatic Winner!)

- **Step A (`0.0 CU` Automatic Winner Selection, `step3a_winner_selection.py` -> `step3a_winner_selection.json`):**
  - Evaluated `U3_C4_B1_A4 + r1_require_t0` vs pure-biogenic `U3_B2_bio` (`n_boot = 10,000` on primary `base_0501`):
    - `U3_C4_B1_A4 + r1_require_t0` failed (`frnt` OOF `m7 -0.00052`, `C2B -0.00204`, `H1=1`, `NP3B -0.00001`).
    - **Automatic Winner: Pure-Biogenic `U3_B2_bio`** (`+168` biogenic 1-step NP reactions = `277` total on `1,113,305` clean Tier-0/1 parents, `0` Tier-2, `+100 KB` `rxn_logodds.json`, `149.343 MiB < 175 MiB`, `4.48 h` projected Kaggle `2× T4`, **`H_top1 == 0` across ALL modes with zero Rank-1 guard needed!**).
- **Zero-Bloat Production Footprint:**
  - `0` lines edited in `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, and `pipeline/deploy/kaggle_upload.py`.
  - `0` new `OptionSpec`s in `pipeline/config.py` (`996` lines `< 1000`); added 3 opt-in `mass_vnp_mode` choices (`v2_u3b2_c1_sufmax2_flag`, `v2_u3b2_c1_sufmax2_frnt`, `v2_u3b2_c1_sufmax2_k1`) + audited non-negative `V2_U3B2_STAGE1_WEIGHTS` (14f) & `V2_U3B2_C1_STAGE2_WEIGHTS` (21f) + fail-closed asset guard (`len(u2_rxns) == 277 and n_tier2_parents == 0`) in `pipeline/isomer_rank/mass_vnp.py`. All legacy `w19a/w20c/w24b/w26c/w27a` modes remain 100% bit-exact untouched.
  - Added 3 clean `base_0501` opt-in profiles (NO `w22b`, hard `S5` intact, exact 2-option diff `mass_vnp_dir` + `mass_vnp_mode` verified under `kaggle_mode=False/True`):
    1. `pipeline/profiles/w30a_0508_w25a_w27a_u3_frnt.json` (Day-3 Slot #4/5 flagship, exact 2-option upgrade over `w25a_0508_w27a_fiora_ens50_frnt.json`).
    2. `pipeline/profiles/w30a_0508_w25a_w27a_u3_flag.json` (conservative `+0.875` cliff-buffer twin).
    3. `pipeline/profiles/w30a_0501_w27a_u3_frnt.json` (clean `w18b` FIORA control for leak-free `dev_2_3`/`boardsim_ac` readings).
  - Staged read-only (`0444`) 4-file asset bundle in worktree (`build/w30a_u3_clean_np_rxns/prod_assets_winner/`, `149.343 MiB`, SHA-256 pinned in `prod_assets_winner_manifest.json`) for integrator installation into `/home/dean/mass-spec/build/w30a_u3_clean_np_rxns/` at merge.
- **Exact `0 / 160,000` E2E Production Parity & `n_boot = 10,000` Frozen-Mean PROD Replay (`check_prod_w30a_parity.py` -> `prod_w30a_parity_report.json`):**
  - **`0 / 8,000` placement mismatches** × 10 modes (`3` new `w30a` + `4` legacy `w27a` + `2` legacy `w26c` + `1` legacy `w24b`) × 2 bases (`base_0501`, `base_0501_w22b`) + `0 / 25,480` NP-637 mismatches; `score_p2 max_abs_diff = 7.105e-15`; **`H_top1 == 0` on ALL 10/10 modes!**
  - Frozen-mean PROD replay on PRIMARY `base_0501` vs shipped `w24b + w27a` PROD (`0.51512`):
    - **`v2_u3b2_c1_sufmax2_frnt`**: **`0.51573 (+0.00061` `[-0.00121, +0.00633])`**, `m6_sub1 +0.00075`, **`NP637 m7 0.55804 -> 0.56093 (+0.00289)`**, **`NP3A +0.00675 [+0.00194, +0.01303]`**, **`NP3B +0.01439 [+0.00554, +0.02397]`**, `C2B +0.00005`, `H_top1 = 0`!
    - **`v2_u3b2_c1_sufmax2_flag`**: **`0.51564 (+0.00051` `[-0.00128, +0.00612])`**, `m6_sub1 +0.00063`, **`NP637 m7 0.55415 -> 0.55569 (+0.00154)`**, **`NP3A +0.00518 [+0.00067, +0.01085]`**, `NP3B +0.00530`, `C2B +0.00005`, `H_top1 = 0`!
    - **`v2_u3b2_c1_sufmax2_k1`**: **`0.51080 (+0.00019)`**, `m6_sub1 +0.00023`, `NP637 m7 0.54574 -> 0.54712 (+0.00138)`, `NP3A +0.00440 [+0.00158, +0.00784]`, `NP3B +0.00504 [+0.00124, +0.00950]`, `C2B +0.00005`, `H_top1 = 0`!
- **Live 2-Molecule Pure-RDKit `stage.py` Smoke (`run_live_smoke_pure_rdkit.py` -> `live_smoke_pure_rdkit_summary.json`, `MASS_SPEC_DISABLE_FAST_CHEM=1`):**
  - Exact `0.0` `w27a_0501_mvnp_c1_sufmax2_frnt` parity vs `main` (`200/200` rows, `max_abs_diff = 0.0`).
  - Live `w30a_0508_w25a_w27a_u3_frnt`: `n_rxns = 277`, `n_u2_rxns = 210`, `n_tier2_parents = 0`, `u3_b2_enabled = True`, `fiora_v2 n_members = 2` (`fiora_timstof_ensemble_v1`), `50/50` finite `C1` channels, `errors = 0`, Rank-1 `mass_vnp` hit on `ev-9e90a5499f0f0c88`.
  - Live `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest PASS`: `output_discarded_unchanged = True`, `u3_b2_enabled = True`, `n_rxns = 277`, `n_tier2_parents = 0`, `fiora_v2 n_members = 2`, `8/8` models reused, `errors = 0`.
- **Unit Tests & Full Suite:**
  - `pipeline/tests/test_w30a_u3_rxns.py`: **`6 passed, 0 failed`**.
  - `bash scripts/run_tests.sh fast`: **`1,435 passed, 14 skipped, 0 failed`** (`49.03s`).
  - `bash scripts/run_tests.sh full`: **`2,214 passed, 21 skipped, 0 regressions`** (the sole branch-diff failure is the pre-existing Wave 16B Y4 check `test_w16b_y4_seed_edit_gen.py::test_no_lines_in_stage_or_config` flagging `1\t1\tpipeline/config.py` for the 3 opt-in `mass_vnp_mode` choices with `0` lines in `stage.py` — identical to `w18b`/`w19a`/`w24b`/`w26c`/`w27a`, and passes automatically once merged to `main`).
  - `summary_registry.py validate`: **`OK (w30a_u3_clean_np_rxns | KEEP)`**. Ready for fresh read-only Opus Pre-Merge Audit!
