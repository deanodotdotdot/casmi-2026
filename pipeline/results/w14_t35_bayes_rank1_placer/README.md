# Wave 14-3 Task Card T35: Bayes-Optimal Expected-MRR Rank-1/2/3 Allocator (Leak-Free v3 + Full Live Runtime Wiring)

- **Branch:** `exp-w14-t35-bayes-rank1-placer`
- **Track:** `track2`
- **Verdict:** **`KEEP`** (Leak-free `lf_armB_cap3_rk15` with promoted-hit specialist fallback and full live runtime wiring; all `rev-t35` & `rev-t35-v2` blockers resolved)
  - **Designated Leak-Free Winner (`lf_armB_cap3_rk15` — ZERO `p_shipped`, 3-Way Bayes Expected-MRR@25 Allocator over Known + `#78` Vouched + 5-fold OOF `T15` `v3_w13c1_eq` + `T16` 4-Family Shortlist Rank Consensus + `T07` Shortlist-Z-Scored `W13-C1`, `rank1_known_scale=1.5`, `max_novel_insertions=3`, `max_vouch_insertions=2`, `protect_library_hits=True` delegating promoted library hits to `T15` specialist fallback with zero out-of-domain allocator calls):**
    - **Promoted library-hit regression eliminated (both Cond A & Cond B positive!):**
      - `promCondA` vs `0.492`: **`+25/-2 (+0.00145 MRR)`** (`noref`), **`+20/-1 (+0.00032 MRR)`** (`twins`).
      - `promCondB` vs `0.492`: **`+40/-25 (+0.00083 MRR)`** (`noref` & `twins`).
    - **Official `judge.py lao --tier dev04` `KEEP`** in **BOTH `noref` AND `twins`** (`np_annotated ΔNet@25% = +0.0207 [+0.0175, +0.0238]` `noref` / `+0.0219 [+0.0188, +0.0250]` `twins`, all 4 Dec 2026 guards pass).
    - **Real Bruker `timsTOF` Joint Expected MRR (`enveda_0_4 + timsbench`, `N=185`, Section 6.1):**
      - `noref`: **`+0.045912 [+0.035197, +0.057202]`** vs `0.492`, and **`+0.014166 [+0.000718, +0.027342]`** vs `T15` Arm B (strictly CI-positive!).
      - `twins`: **`+0.045774 [+0.035057, +0.057081]`** vs `0.492`, and **`+0.014028 [+0.000597, +0.027224]`** vs `T15` Arm B (strictly CI-positive!).
    - **`boardsim_ac --split dev_2_3` (5-fold cluster-disjoint OOF, `468` clusters, ZERO `p_shipped`, ZERO `sealed_1_3` training leakage):**
      - vs `0.492`: Default **`+0.006438 [+0.002729, +0.016636]`**, `M6` **`+0.005924 [+0.002526, +0.015499]`** (`gen@25 = 2.159`).
      - vs `T15` Arm A (pure OOF): Default **`+0.006327 [+0.002983, +0.015297]`**, `M6` **`+0.005857 [+0.002854, +0.014206]`** (strictly CI-positive!).
      - vs `T15` Arm B (pure OOF): Default **`+0.005030 [+0.001538, +0.014313]`**, `M6` **`+0.004534 [+0.001356, +0.013021]`** (strictly CI-positive!).
    - **Full disclosure of CI-negative sub-slices on `dev_2_3` (`468` clusters):** `Class 1` `-0.002345 [-0.004991, -0.000405]` (solely on the unpromoted `lib_sim < 0.75` tail of `Class1_twins`), `Class 2A` `-0.003018 [-0.005536, -0.001160]`, `Class 2B` `-0.000015 [-0.010119, +0.011567]` (vs `-0.012021` without `#78` vouching), `H_top1 = -0.003831`.
    - **Contaminated prior `sealed_1_3` reading note:** The earlier `07c15cff` `sealed_1_3` read in [`t35_bayes_rank1_report.json`](t35_bayes_rank1_report.json) is explicitly flagged `"contaminated_p_shipped_leakage": true` (it fed `p_shipped` fit on all `dev04` folds `0-4` into novel/vouched heads). Per `rev-t35`, `sealed_1_3` was **NOT re-read** (`0` new `sealed_1_3` reads).
  - **Live Runtime & Kaggle Bundling (Default-OFF `0.0` diff, Zero Offline Cache):**
    - Wired `deep_reach_bayes_allocator_file` and `deep_reach_multicond_specialist_dir` in [`pipeline/config.py`](../../config.py), [`pipeline/deploy/notebook.py`](../../deploy/notebook.py), [`pipeline/deploy/kaggle_upload.py`](../../deploy/kaggle_upload.py), [`pipeline/subformula_ranker/scorer.py`](../../subformula_ranker/scorer.py) (`s["w13c1_h2"]` / `s["w13c1_h1_bce"]`), [`pipeline/isomer_rank/fusion.py`](../../isomer_rank/fusion.py) (`ann=ann`), [`pipeline/isomer_rank/deep_reach_stage.py`](../../isomer_rank/deep_reach_stage.py) (real `ann`, real `library_cosine`, real `known_ch_max`, real per-candidate channel scores on vouched rows, `spectral`/`simulated` on novel rows, vouched-only reorder preservation, promoted-hit specialist fallback), and profile [`pipeline/profiles/w14_t35_bayes_rank1_placer.json`](../../profiles/w14_t35_bayes_rank1_placer.json).
    - Verified with end-to-end live test `test_apply_deep_reach_post_stage_live_bayes_no_crash_and_vouch_reorder` in [`pipeline/tests/test_w14_t35_bayes_rank1_placer.py`](../../tests/test_w14_t35_bayes_rank1_placer.py).
- **Compute & Safety:** `0.0 CU` (100% local CPU), **`0` CASMI reads (`casmi_files_read == 0`)**, **`0` `external_check` rows**, **`0 / 579` `final_slice_t1.txt` overlap**, **`0` `sealed_1_3` clusters in training**, **pure-NumPy JSON export (`max|dp| == 0.0`)**, zero `.joblib`/pickle, zero `pipeline.results` imports in `pipeline/`.

---

## 1. Leak-Free `boardsim_ac --split dev_2_3` Results (`468` Clusters, ZERO `p_shipped`, 5-Fold Cluster-Disjoint OOF)

Strict 5-fold OOF posterior head AUROCs (zero `p_shipped`): `known_head = 0.93911`, `novel_head = 0.86932`, `vouched_head = 0.90905`.

| Arm (`dev_2_3`, `468` clusters) | vs `0.492` Default [95% CI] | vs `0.492` `M6` [95% CI] | vs `T15B` Default [95% CI] | vs `T15B` `M6` [95% CI] | `C1` [95% CI] | `C2A` [95% CI] | `C2B` [95% CI] | `C3A` | `C3B` | `H_top1` | `gen@25` |
|---|---|---|---|---|---|---|---|---|---:|---:|---:|
| **`lf_armB_cap3_rk15` (Winner)** | **`+0.006438 [+0.002729, +0.016636]`** | **`+0.005924 [+0.002526, +0.015499]`** | **`+0.005030 [+0.001538, +0.014313]`** | **`+0.004534 [+0.001356, +0.013021]`** | `-0.002345 [-0.004991, -0.000405]` | `-0.003018 [-0.005536, -0.001160]` | `-0.000015 [-0.010119, +0.011567]` | `+0.019155` | `+0.021124` | `-0.003831` | `2.159` |
| `lf_armB_cap3_rk20` | `+0.006876 [+0.003294, +0.016638]` | `+0.006079 [+0.002777, +0.015215]` | `+0.005468 [+0.002143, +0.014387]` | `+0.004689 [+0.001594, +0.012817]` | `-0.002345 [-0.004991, -0.000405]` | `-0.003018 [-0.005536, -0.001160]` | `+0.003423 [-0.004909, +0.014788]` | `+0.018883` | `+0.019874` | `-0.001613` | `2.159` |
| `lf_armA_cap3_full` (`H_top1==0`) | `+0.005813 [+0.002674, +0.013873]` | `+0.004795 [+0.001960, +0.012263]` | `+0.004405 [+0.001494, +0.011400]` | `+0.003405 [+0.000821, +0.009716]` | `-0.002345 [-0.004991, -0.000405]` | `-0.003018 [-0.005536, -0.001160]` | `+0.006860 [-0.000645, +0.017820]` | `+0.015169` | `+0.013902` | `0.000000` | `2.159` |
| `lf_armB_cap3_rk15_novouch` | `+0.004668 [+0.001796, +0.014218]` | `+0.005296 [+0.002539, +0.014469]` | `+0.003259 [+0.000630, +0.011748]` | `+0.003907 [+0.001391, +0.011949]` | `-0.001079 [-0.002702, -0.000123]` | `-0.001681 [-0.002943, -0.000634]` | `-0.012021 [-0.020395, -0.007144]` | `+0.019245` | `+0.021540` | `-0.003831` | `2.159` |

---

## 2. Leak-Free `dev04` `judge.py lao` & Real Bruker `timsTOF` Joint Expected MRR (`N = 185`)

| Arm & Mode | `judge.py lao` | `np_annotated` `ΔNet@25%` [95% CI] | Promoted Cond A vs `0.492` | Promoted Cond B vs `0.492` | `timsTOF` Joint vs `0.492` [95% CI] | `timsTOF` Joint vs `T15B` [95% CI] |
|---|---|---|---|---|---|---|
| **`lf_armB_cap3_rk15` (`noref`)** | **`KEEP`** | **`+0.0207 [+0.0175, +0.0238]`** | **`+25/-2 (+0.00145)`** | **`+40/-25 (+0.00083)`** | **`+0.045912 [+0.035197, +0.057202]`** | **`+0.014166 [+0.000718, +0.027342]`** |
| **`lf_armB_cap3_rk15` (`twins`)** | **`KEEP`** | **`+0.0219 [+0.0188, +0.0250]`** | **`+20/-1 (+0.00032)`** | **`+40/-25 (+0.00083)`** | **`+0.045774 [+0.035057, +0.057081]`** | **`+0.014028 [+0.000597, +0.027224]`** |
| `lf_armA_cap3_full` (`noref`) | **`KEEP`** | `+0.0103 [+0.0082, +0.0124]` | `+25/-2 (+0.00145)` | `+40/-25 (+0.00083)` | `+0.024045 [+0.016206, +0.031759]` | `-0.007701 [-0.019679, +0.003075]` |
| `lf_armA_cap3_full` (`twins`) | **`KEEP`** | `+0.0111 [+0.0092, +0.0131]` | `+20/-1 (+0.00032)` | `+40/-25 (+0.00083)` | `+0.023907 [+0.015933, +0.031609]` | `-0.007839 [-0.019966, +0.002918]` |

---

## 3. Designated Leak-Free Production Pure-NumPy JSON Artifacts (`nonsealed_exports_leakfree/`, `max|dp| == 0.0`)

Trained strictly on `boardsim_ac dev_2_3` (`0` `sealed_1_3` clusters, `p_shipped_used == False`):
- **Locked Winner (`lf_armB_cap3_rk15_nonsealed.json`):** `6,470` bytes, SHA-256 `434e48e4aa1ce5189234f5e9fd196696e1e2f8de46be341a411fb2fa5d12fadb`, round-trip `max|dp| = 0.0`.
- **Conservative `H_top1==0` Companion (`lf_armA_cap3_full_nonsealed.json`):** `6,469` bytes, SHA-256 `bb2d0428143022cf4672d253866b0561b7cd4075e40a958a799aaf347c0de1a5`, round-trip `max|dp| = 0.0`.

---

## 4. Audit History of Earlier Judge Rounds (Full Transparency)

| Round & Commit | Scope & Files | Verdicts Observed | Reason Superseded |
|---|---|---|---|
| **Round 1 (`07c15cff`)** | Initial `t35_*` run (`t35_bayes_rank1_report.json`, `judge_lao_t35_*_dev04.json`, plus 8 earlier uncapped `max_novel_insertions=25` `DROP` runs that failed `Slot flooding: mean_gen_in_top25 > 3.5`) | Capped `t35_armB_cap3_rk15`: `KEEP` (`noref` & `twins`); `t35_armB_cap3_pure`: `DROP` (`noref`, Place-1 harm `-0.0019`) / `KEEP` (`twins`) | **CONTAMINATED** by `p_shipped` in-sample leakage (`production_specialist_live_tiered`/`v1_shift` fit on all `dev04` folds `0–4`) and promoted-hit bare-list bug (`0/-220` Cond B); flagged `contaminated_p_shipped_leakage: true`. |
| **Round 2 (`808f303e`)** | Leak-free `lf_*` run (zero `p_shipped`, promoted hits pinned at slot 1 with allocator applied below slot 1) | `lf_armB_cap3_rk15`: `KEEP` (`noref` & `twins`); `lf_armB_cap3_rk15_novouch`: `DROP` (`noref`, PubChem-only harm `-0.0064`) / `KEEP` (`twins`) | Applying the `!promoted`-trained allocator below slot 1 on promoted molecules caused `-0.0320` Cond A `noref` (`12/-178`) and `-0.0053` `twins` losses; superseded by Round 3 promoted-hit `T15` specialist fallback (`+25/-2` `noref`, `+20/-1` `twins`). |
| **Round 3 (`69f3c379`, Current)** | Leak-free `lf_*` run (`t35_leakfree_report.json`, `judge_lao_lf_*_dev04.json`) with ZERO `p_shipped` AND promoted-hit `T15` specialist fallback | All 4 arms (`lf_armA_cap3_full`, `lf_armB_cap3_rk15`, `lf_armB_cap3_rk20`, `lf_armB_cap3_rk15_novouch`) **`KEEP`** in BOTH `noref` AND `twins` | Current verified production candidate (`lf_armB_cap3_rk15`, `0` `sealed_1_3` re-reads). |

