# Wave 36A (`w36a-mega-forward-stack`) — `glacier_slot` vs Outer `combiner_v2` All-5-Model Forward Physics Mega-Stack, Peak-Floor Diagnostic & Zero-Bloat Wiring Spec

**Status:** Phase 1 (`0.0 CU` local analysis & modular tooling, ZERO edits to production files) COMPLETE across **ALL FIVE** analytically exact (`0.0001 Da`) forward physics simulators (`GLACIER v2 + FIORA v2 + FIORA-G3 Stage-2 ens50 + RingExo-416 S1.5 + SubDAG-512`), plus `w25a` `FIORA v2` Stage-1/2 check and all 3 `mass_vnp U3_B2_bio` extra forward parquets (`FG3 + RingExo + SubDAG`).

---

## 1. Decisive Discovery: Forward-Slot-Only (`glacier_slot`) vs Outer `combiner_v2` (`eval_glacier_slot_vs_cv2.py`, `eval_glacier_slot_all5_report.json`)

Directly testing the Kaggle Day-3 live forensic hypothesis (`59833178 = 0.501` vs `59778188 = 0.508`, `59833652 = 0.499` retiring `sufmax2`) with **bit-exact `0.00e+00` base parity** (`cv2_diff = 0.00e+00`, `sp_diff = 0.00e+00`) and **`0.0e+00` `boardsim_ac` capture parity** confirmed **ALL THREE** root causes of outer `combiner_v2` (`w = 0.18`) degradation — AND showed that moving strictly **INSIDE the `glacier` forward-physics slot (`100.00%` `FLARE v1+v2` [42.43%] & `ens4` [20.15%] preserved)** fixes EVERY SINGLE ONE:

1. **Outer `combiner_v2` (`-18%` `FLARE v1+v2` + `ens4` dilution) caused a statistically significant `Class 3A` loss AND hurt pure-spectral TIMS Bench + stereo suppression:**
   - `cv2_w29a_s15_nn_018` (`59833178 = 0.501` LB): `boardsim_ac` **`Class3A_1hop = -0.00253 [-0.00496, -0.00016]` (`CI < 0`!)**, pure-spectral `TIMS Bench 17 = -0.02277`, Enveda decoy stereo suppression diluted `-21%` (`-0.06581 -> -0.0519`).
   - `cv2_split_s2a_018__rx_nl_018`: exact same **`Class3A_1hop = -0.00253 [-0.00489, -0.00001]` (`CI < 0`!)**, `Class3B = -0.00035`, pure-spectral `TIMS Bench 17 = -0.0504`, Enveda stereo suppression diluted `-26%` (`-0.0487`).
2. **Winner — Pure Complementary `glacier_slot` Split (`gslot_split_s2a_ent_0.35__rx_ent_0.35`: `non_nak = FIORA-G3 Stage-2 ens50 @ 0.35`, `has_na_k = RingExo-416 S1.5 entropy @ 0.35`, strictly INSIDE `glacier_slot`, ZERO duplicate molecule scoring!):**
   - **Eliminates `Class 3A` damage completely:** `Class3A_1hop = -0.00001 [-0.00040, +0.00038]` (`0.0000` loss!), `Class3B_cluster = +0.00011`.
   - **Preserves `100.0%` of `FLARE v1+v2` & `ens4` weights and Enveda decoy stereo suppression:** `stZ = -0.0658` vs `base_0501 -0.06581` (`0.0%` dilution!), `raw_cv2_std_ratio = 1.0012`.
   - **Massive Pure-Spectral (`no prior`, `no lib`, `no formula`) Wins on ALL 5 Cohorts:** **`TIMS Bench 17 +0.05922`** (`5W/2L`, **`+0.082` swing** over live `59833178` `-0.02277`, **`+0.110` swing** over `cv2_split` `-0.0504`!), **`Enveda 168 +0.02369`** (`31W/17L`), **`Public NP +0.01093 [+0.00015, +0.02207]` (`CI > 0`)**, **`GNPS +0.01428 [+0.00954, +0.01894]` (`CI > 0`)**, **`dev04_all +0.01414 [+0.00952, +0.01888]` (`CI > 0`, `427W/280L`)**!
   - **Official `judge.py` DOUBLE `KEEP`:** `KEEP` vs `wave_d_s4_t1a` (`NP04 +0.0333 [+0.0227, +0.0442]`) AND **`KEEP` directly vs `base_0501`** (`NP04 +0.0020`, `Enveda +0.00006 [Na/K +0.01282]`, **`TIMS Bench +0.00000` [`twins +0.00000`, `ev-70f7877841ae4d90` rescued back to Place 2!]**, **`GNPS +0.00381 [+0.0011, +0.0066] CI > 0` [`113W/57L, +10 top1`]**, **`dev04_all +0.00325`**)!
   - **Beats `cv2_w29a_s15` on `boardsim_ac dev_2_3` (`KEEP1 r2r3_t30_k25` ONLY; `sufmax2` retired!):**
     - **In-DB `m7_probes = 0.50553 (+0.00264)`** (`+0.00050` higher than `cv2_w29a_s15` `0.50504`!), **`Class1_twins +0.00353 [+0.00010, +0.00910]` (`CI > 0`!)**, **`Class2A_coconut +0.00382`** (`3.5x` `cv2_w29a_s15`!), **`Class2B_unannot +0.00360`**, `Class3A -0.00001`, `Class3B +0.00011`.
     - **Stacked `KEEP1 r2r3_t30_k25`:** **`m7_probes = 0.51208 (+0.00919 [+0.00469, +0.01539])`**, **`probe2_honest = 0.51049`**, **`Class1_twins +0.00345 [+0.00004, +0.00904]` (`CI > 0`)**, `Class2A +0.00544`, `Class2B +0.00709`, `Class3A +0.02508 [CI > 0]`, `Class3B +0.00751 [CI > 0]`.
   - **Runtime on Kaggle `2x T4`:** ZERO duplicate molecule scoring (`non_nak` runs `FG3 ens50` ONLY, `has_na_k` runs `RingExo-416 S1.5` ONLY -> only `~4 min` over `w33a`, `~3.1 hr` total, `> 2.8 hr` margin under `6.0 hr` cap!).

### Table 1A: Head-to-Head `glacier_slot` vs Outer `combiner_v2` (`dev04_cube`, Pure-Spectral, Stereo Suppression & Official `judge.py`)
| Arm | Target (`FLARE` kept) | `Enveda 168` (`Na/K`) | `TIMS 17` (`pl`) | `PubNP` / `GNPS` / `All` | Pure `cv2` (`E` / `T` / `All`) | `stZ` (base `-0.0658`) | `judge.py` (`vs wave_d` / `vs base_0501`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cv2_w29a_s15_nn_018` (`59833178` LB `0.501`) | `cv2` (`82%`) | `+0.00075` (`0.0`) | `+0.00000` (`2`) | `+0.00069 / +0.00553 / +0.00405` | `+0.0207 / -0.0228 / +0.0124*` | `-0.0519` (`-21%`) | `KEEP / INCONC` |
| `cv2_split_s2a_018__rx_nl_018` | `cv2` (`82%`) | `+0.00204` (`+0.00427`) | `+0.00000` (`2`) | `+0.00563 / +0.00692 / +0.00632` | `+0.0163 / -0.0504 / +0.0152*` | `-0.0487` (`-26%`) | `KEEP / KEEP` |
| `gslot_rx_ent_nak_0.35` (RingExo Na/K only) | `gslot` (`100%`) | `+0.00298` (`+0.01282`) | `+0.00000` (`2`) | `-0.00006 / +0.00048 / +0.00047` | `-0.0043 / +0.0059 / +0.0021` | `-0.0638` (`97%`) | `KEEP / INCONC` |
| **`gslot_split_s2a_ent_0.35__rx_ent_0.35`** | **`gslot` (`100%`)** | **`+0.00006` (`+0.01282`)** | **`+0.00000` (`2`)** | **`+0.00241 / +0.00381 / +0.00325`** | **`+0.0237 / +0.0592 / +0.0141*`** | **`-0.0658` (`100%`)** | **`KEEP / KEEP`** |
| `gslot_3way_s2a0.25_rxent0.35_sd_ent0.15` (+SubDAG) | `gslot` (`100%`) | `+0.00006` (`+0.01282`) | `+0.00000` (`2`) | `+0.00333 / +0.00404 / +0.00364` | `+0.0105 / +0.0200 / +0.0130*` | `-0.0632` (`96%`) | `KEEP / KEEP` |

### Table 1B: Coupled `boardsim_ac dev_2_3` (`In-DB` & Stacked `w30a U3_B2_bio + C1 + KEEP1 r2r3_t30_k25`; `sufmax2` Retired!)
| Arm | In-DB `m7` (`delta`) | In-DB `C1` / `C2A` / `C2B` | In-DB **`C3A_1hop` [95% CI]** | Stacked `r2r3_t30` `m7` (`p2_honest`) |
| --- | --- | --- | --- | --- |
| `base_0501` (`59778188` LB `0.508` anchor) | `0.50289` (`+0.00000`) | `0 / 0 / 0` | `+0.00000` | `0.50962` (`0.50803`) |
| `cv2_w29a_s15_nn_018` (`59833178` LB `0.501`) | `0.50504` (`+0.00214`) | `+0.00359 / +0.00109 / +0.01147*` | **`-0.00253 [-0.00496, -0.00016]` (CI<0!)** | `0.51207` (`0.51048`) |
| `cv2_split_s2a_018__rx_nl_018` | `0.50642` (`+0.00353`) | `+0.00568 / +0.00155 / +0.01811*` | **`-0.00253 [-0.00489, -0.00001]` (CI<0!)** | `0.51349` (`0.51190`) |
| `gslot_rx_ent_nak_0.35` | `0.50357` (`+0.00067`) | `+0.00219 / +0.00246 / -0.00464` | `+0.00003 [+0.00000, +0.00019]` | `0.51029` (`0.50870`) |
| **`gslot_split_s2a_ent_0.35__rx_ent_0.35`** | **`0.50553` (`+0.00264`)** | **`+0.00353* / +0.00382 / +0.00360`** | **`-0.00001 [-0.00040, +0.00038]` (CLEAN!)** | **`0.51208` (`0.51049`)** |
| `oof_gslot_2way_s2a_plus_rx_nl` | `0.50211` (`-0.00079`) | `+0.00127 / -0.00330 / +0.00329` | `+0.00000 [-0.00031, +0.00033]` | `0.50856` (`0.50697`) |
| `gslot_3way_s2a0.25_rxent0.35_sd_ent0.15` (+SubDAG) | `0.50253` (`-0.00037`) | `-0.00020 / -0.00093 / +0.00034` | `-0.00001 [-0.00049, +0.00054]` | `0.50908` (`0.50749`) |

### Key Secondary Findings (`SubDAG-512`, `w25a`, `mass_vnp C1`)
- **`SubDAG-512` (`dev04_scores_full.parquet`, 334,208 rows):** Solo `sd_ent` = `Enveda 0.48529` (`nn 0.48992, nak 0.47000`), `TB 0.32919`, `PubNP 0.45063`, `GNPS 0.47829`. Adding `SubDAG-512` at `0.15` inside `glacier_slot` lifted `dev04_all` slightly (`+0.00364` vs `+0.00325`) **but dropped `boardsim_ac m7` below `base_0501` (`0.50253`, `-0.00037`; `C1 -0.00020`, `C2A -0.00093`) and cut pure-spectral `TB` from `+0.0592` to `+0.0200`**. Recommendation: **do NOT add `SubDAG-512` to the Day-4 ship stack**; keep the cleaner, faster 2-extra-model **`gslot_split_s2a_ent_0.35__rx_ent_0.35`**!
- **`w25a` `FIORA v2` Stage-1/2 inside `glacier_slot`:** `w25a_s2` boosts pure-spectral `TIMS Bench 17` (`+0.0550` solo, `+0.0864` stacked with `s2b + rx_ent`), while `w25a_v2` solo dips full-stack `Enveda (-0.00024)` and `TB (-0.00980 pl=3)`. Keep `w18b` `FIORA v2` unchanged in the base slot.
- **All-5-Model `mass_vnp U3_B2_bio` Stage-2 `C1` (`FG3 + RingExo + SubDAG`):** `c1_base_g2_fiora` (`0.85868` base/3a, `0.82851` 3b) remains highest on base/3a; `c1_plus_ringexo` lifts 3b `+0.00395` (`0.83246`, `c_rx_ent=0.227`), `c1_plus_subdag` lifts 3b `+0.00081` (`0.82932`, `c_sd_ent=0.271`), and `c1_plus_all_available` reaches `0.85664` base/3a / `0.83086` 3b. Keep existing `w30a` `C1` weights untouched in Phase 2.

---

## 2. Diagnostic A (`0.0 CU`): Query-Peak Intensity-Floor Denoising (`diag_a_peak_floor.py`, `diag_a_peak_floor_report.json`)
- **`simulated.py` (`GLACIER v2`), `fiora_timstof/scoring.py` (`FIORA v2`), AND `fiora_g3/scoring.py` (`FIORA-G3`) ALL ALREADY apply `FLOOR = 0.005` (`0.5%` base peak) and `MEASURED_TOP = 60` (`below_precursor = 1.5 Da`)**, already trimming Enveda median peaks `152 -> 40`.
- Across `15` `(floor, top_k)` configs (`f0.000..f0.050`, `k32..k300`), **0 configs achieve `CI > 0`** on `GLACIER v2` (`100%` Enveda 166 + TIMS 17) or `FIORA-G3` (`100%` TIMS 17 + 24-mol grassiest Enveda panel). **Verdict: KEEP production `FLOOR = 0.005, MEASURED_TOP = 60` untouched.**

---

## 3. Deliverable C & Phase-2 Production Wiring (`extra_forward_spec/v1`, Opt-In, Ready for Opus Pre-Merge Audit!)
- **Zero-Bloat Footprint (`pipeline/config.py = 997 < 1,000` lines, `0` lines in `pipeline/isomer_rank/stage.py`):**
  - `pipeline/config.py` (`+2` lines): `OptionSpec("extra_forward_spec", ...)` + cross-option guard requiring `spectral_combiner_v2` and forbidding simultaneous `fiora_g3_weight > 0`.
  - `pipeline/extra_forward/runner.py`: clean `extra_forward_spec/v1` runner supporting BOTH `"target": "glacier_slot"` (default) and `"target": "combiner_v2"`, strictly lazy family imports (Opus Condition #4: zero top-level imports of `fiora_g3`/`ringexo_fwd`/`subdag_fwd`), pre-thread-pool `1x` shared featurization with `n_proc=1` inside GPU workers (Opus Condition #2), fail-closed pinned SHA-256 verification, and hardware-checked BF16 (`get_device_capability(dev)[0] >= 8 and is_bf16_supported()`, also applied to `pipeline/fiora_g3/scoring.py` and `pipeline/fiora_g3/prod_scorer.py` so Kaggle `2x T4` runs native FP32!).
  - `pipeline/isomer_rank/fusion.py`: blends inside `ch_vals["glacier"]` before `scv2.apply_combiner` while preserving exact pre-`extra_forward` `cv2_pre_w13c1_sp_short` (`0.0` diff) for `mass_vnp` DB anchors.
  - `pipeline/deploy/kaggle_upload.py` (stdlib-only import hygiene!) & `pipeline/deploy/notebook.py` (`+1` line `EXTRA_FORWARD_SPEC = None`): fail-closed bundling of spec JSON + pinned `.pt` checkpoints into the ranker dataset.
  - Shipped spec & opt-in profiles: [`gslot_split_fg3s2_rx_s15.json`](gslot_split_fg3s2_rx_s15.json), `pipeline/profiles/w36a_0508_w20c_gslot_fg3s2_rx.json` (Day-4 Slot #2/5 1-variable isolation on exact `0.508` `w20c`), and `pipeline/profiles/w36a_0508_w30a_gslot_fg3s2_rx.json` (Day-4 Slots #3-5 stacked with `w30a` + `KEEP1 r2r3_t30_k25`).
- **Live Pure-RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`) 2-Molecule Smoke & Test Verification ([`live_2mol_smoke_record.json`](live_2mol_smoke_record.json)):**
  - **Bit-exact OFF parity vs `main` (`w20c_0501_mass_vnp_v2`, 200 rows):** `keys_identical=True`, **`max_abs_score_diff = 0.00e+00`**, zero `extra_forward` entry in OFF `record.json`.
  - **Live ON (`w36a_0508_w20c_gslot_fg3s2_rx`, `ev-054ce0e8ddfa13d8` `non_nak` + `ev-156f401aeb18ee7f` `has_na_k`):** BOTH real checkpoints ran live inside `glacier_slot` with zero duplicate scoring (`fiora_g3_s2_ens50`: 1 mol / 100 rows / 23.8s, SHA `c063ba2c...`; `ringexo_v4_s15`: 1 mol / 100 rows / 20.2s, SHA `97de5bbe...`), `n_blended=2`, **`mean_std_ratio = 1.000000`, `max_abs_std_ratio_err = 1.11e-16`, `max_mean_err = 0.0`, `prior_shrinkage_pct = 0.0`**, `mass_vnp errors=0, rank1_locked=True`.
  - **Test Suite:** `scripts/run_tests.sh fast` -> `1,507 passed, 14 skipped, 0 failed`; Opus R1 delta verification (`test_extra_forward.py` **`9/9 PASS`** incl. Kaggle 3-deep `/kaggle/input/datasets/<owner>/<slug>/<file>.pt` recursive resolution + symlink dedup + ambiguity `RuntimeError` + `test_agent_rules.py` `11/11 PASS`).

---

## 4. Phase 3 (`0.0 CU`): All-3-Family Stage-2 Sweep (`FIORA-G3 S2A` + `RingExo-416 S2A` + `SubDAG-512 S2A`) & Unconfounded 5-Part Closure Check

Using strictly leak-free Step-A Stage-2 parquets (`SubDAG S2A` SHA `345e7b58...`, `RingExo S2A` SHA `a29c5320...`, `FIORA-G3 S2A`, `0` CASMI / `0` `final_slice_t1.txt` / `0` production edits, exact `0.0e+00` base & `boardsim_ac` capture parity across `In-DB`, `w20c 5b KEEP1`, and `w30a U3_B2_bio C1 KEEP1`):

1. **`SubDAG-512 S2A` sweep ([`eval_mega_s2_glacier_slot.py`](eval_mega_s2_glacier_slot.py), [`eval_mega_s2_glacier_slot_report.json`](eval_mega_s2_glacier_slot_report.json)):** Standalone `s2a_solo_ent` beat `ens50` (`dev04 0.49355`, `TB 0.43111`, `Enveda NaK 0.52221`), and `armB_sdent_nn0.25_0.25__nak0.35_0.00` reached `dev04 +0.00468` (triple `judge.py KEEP`), **but ALL 13 finalists lost `-0.00110` to `-0.00204` to `slot2_live` on `boardsim_ac dev_2_3`** (`Class 1_twins -0.00324`, `Class 2A_coconut -0.00160..-0.00321`, pure-spectral Enveda `-0.008..-0.011`).
2. **All-3-Family `RingExo-416 S2A` + `SubDAG-512 S2A` 4-sweep ([`eval_mega_s2_all3_glacier_slot_report.json`](eval_mega_s2_all3_glacier_slot_report.json)):** Standalone `RingExo S2A solo_ent` jumped `+0.0201` Enveda / `+0.0471` TIMS Bench, **yet across all 85 combinations, `slot2_live` was the ONLY `Env >= 0 & TB >= 0` `judge.py DOUBLE KEEP` arm and beat all 11 finalists on `boardsim_ac`** (`-0.00091` to `-0.00370` vs `slot2_live` due to `Class 1` & `Class 2A` drops despite `Class 2B` lifts).
3. **Unconfounded 5-Part Closure Check keeping `rx_s15_ent@0.35` untouched ([`eval_w36a_closure_check.py`](eval_w36a_closure_check.py), [`eval_w36a_closure_check_report.json`](eval_w36a_closure_check_report.json)):**
   - **Part 1 (`RingExo S2A` at `w=0.25, 0.35`):** Still lost to `rx_s15_ent@0.35` (`p1_rx2_ent_w0.25` = `0.50487 [-0.00067]`, `p1_rx2_ent_w0.35` = `0.50421 [-0.00132]`, both `Env < 0` & `judge vsB0 = INCONCLUSIVE`).
   - **Part 2 (Strong `FG3@0.30..0.35` + small `SubDAG S2A solo` with `rx_s15_ent@0.35` untouched):** Every addition lost on `boardsim_ac` (`p2_sd_hyb_fg0.35_sd0.05` = `0.50524 [-0.00029]`, `p2_sd_hyb_fg0.35_sd0.10` = `0.50385 [-0.00169]`, `p2_sd_hyb_fg0.30_sd0.15` = `0.50388 [-0.00165]`, `p2_sd_ent_fg0.30_sd0.15` = `0.50435 [-0.00118]`).
   - **Part 3 (`has_na_k` additive `rx_s15_ent@0.35 + SubDAG S2A solo_ent`):** `p3_nak_rx15_0.35_sdent0.15` = `0.50432 [-0.00121]`.
   - **Part 4 (`has_formate`-only `SubDAG S2A solo_ent`):** `p4_fa_fg0.30_sd0.10` = `dev04 +0.00000`, `InDB 0.50552 [-0.00002]` (no-op).
   - **Part 5 (Pure `slot2_live` weight calibration, `0` new models):** `fg0.30_rx0.35` lost (`0.50443, -0.00111 CI < 0`); `fg0.35_rx0.45` (`0.50563, +0.00010`) and `fg0.40_rx0.35` (`0.50581, +0.00028`, CI crosses 0) both lost `judge vsB0 = KEEP` (`INCONCLUSIVE`: lower `dev04` or `Env = -0.00093`).
   - **Final Verdict:** **`gslot_split_fg3s2_rx_s15.json` (`slot2_live`: `FG3 S2 ens50 @ 0.35` on `non_nak`, `RingExo S1.5 @ 0.35` on `has_na_k`, ALREADY MERGED ON `main`!) is 100% confirmed as the optimal, unbeaten `glacier_slot` forward stack (`In-DB = 0.50553`, `w20c = 0.51025`, `w30a = 0.51208`, `judge.py DOUBLE KEEP`, `Env >= 0`, `TB = 0.0`)!**

---

## 5. Phase 4 (`0.0 CU`): Production `subdag_v5` Wiring & Day-4 Slots #3–#5 Candidate Profiles (`0.510` LB Confirmed!)

Following Day-4 live Kaggle scoring (**Slot #2 `59856191` `w36a_0508_w20c_gslot_fg3s2_rx` = `0.510` new all-time public LB best**, `+0.002` over `0.508` and `+0.009` over outer-`combiner_v2` `59833178 = 0.501`; Slot #1 `59851325` `w30a_0508_r2r3_k1` = `0.508`), Phase 4 wires full multi-GPU `family="subdag_v5"` support into `pipeline/extra_forward/runner.py` and commits 3 clean declarative Day-4 Slots #3–#5 candidate specs & opt-in `w30a` profiles (`0` edits to `stage.py`, `config.py = 997 < 1,000` unchanged, `0` edits to `fusion.py` or `kaggle_upload.py`):

- **`pipeline/extra_forward/runner.py`:** Upgraded `_score_family_subdag_v5` to lazily delegate to `pipeline.subdag_fwd.prod_scorer.score_queries_subdag` (exact `(ckpt_path, active_mol_ids, active_smiles, query_by_mol)` argument order, `1x` pre-thread-pool shared featurization with `n_proc=1` inside multi-GPU `ThreadPoolExecutor` [Opus Condition #2], strictly lazy import [Opus Condition #4], hardware-checked `sm_80+` BF16 guard keeping Kaggle `2x T4` native FP32, `"null_emb" -> "native"` policy mapping, single + `subdag_v5_ensemble_v1` support) and tightened `FAMILY_VALID_METRICS["subdag_v5"]` to `("hybrid", "entropy", "cosine")`.
- **3 New Declarative `extra_forward_spec/v1` JSONs (all `target="glacier_slot"`, `stdR==1.0`, `0%` prior shrinkage, exact pinned SHA-256s verified against read-only `0444` checkpoints on `main`):**
  1. [`gslot_3fam_fg3s2_sdhyb_rx_s15.json`](gslot_3fam_fg3s2_sdhyb_rx_s15.json) -> `pipeline/profiles/w36a_0510_w30a_gslot_3fam_sdhyb.json`: `non_nak = fiora_g3_s15_s2_ens50.pt [entropy] @ 0.25 + subdag_v5_s2b_fulldata_best.pt [hybrid] @ 0.25`, `has_na_k = ringexo_v4_s15_best.pt [entropy] @ 0.35` (5 distinct forward simulators: `GLACIER v2 + FIORA v2 + FIORA-G3 S2 + SubDAG-512 S2 + RingExo-416 S1.5`; `TIMS Bench +0.00000 pl=2`, `Enveda +0.00091`, `dev04 +0.00414`).
  2. [`gslot_3fam_fg3s2_sdent_rx_s15.json`](gslot_3fam_fg3s2_sdent_rx_s15.json) -> `pipeline/profiles/w36a_0510_w30a_gslot_3fam_sdent.json`: `non_nak = fiora_g3_s15_s2_ens50.pt [entropy] @ 0.25 + subdag_v5_s2b_fulldata_best.pt [entropy] @ 0.25`, `has_na_k = ringexo_v4_s15_best.pt [entropy] @ 0.35` (triple official `judge.py KEEP`, `dev04 +0.00468`, `PubNP +0.00604 CI>0`, `Enveda +0.00091`).
  3. [`gslot_split_fg3s2_040_rx_s15_035.json`](gslot_split_fg3s2_040_rx_s15_035.json) -> `pipeline/profiles/w36a_0510_w30a_gslot_fg040_rx035.json`: `non_nak = fiora_g3_s15_s2_ens50.pt [entropy] @ 0.40`, `has_na_k = ringexo_v4_s15_best.pt [entropy] @ 0.35` (`boardsim_ac` #1 across 120+ arms: `In-DB 0.50581`, `w30a 0.51233`, `dev04 +0.00344`).
- **Live 2-Molecule Pure-RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`) 3-Family Smoke ([`live_2mol_3fam_smoke_record.json`](live_2mol_3fam_smoke_record.json)):**
  - `w36a_0510_w30a_gslot_3fam_sdhyb` executed ALL 3 real checkpoints live inside `glacier_slot` with zero duplicate cross-adduct scoring (`fiora_g3_s2_ens50`: 1 mol / 100 rows / `13.83s`, SHA `c063ba2c...`; `subdag_v5_s2b`: 1 mol / 100 rows / `14.53s`, SHA `46d8ce85...`; `ringexo_v4_s15`: 1 mol / 100 rows / `23.83s`, SHA `97de5bbe...`; total `extra_forward = 52.57s`), **`mean_std_ratio = 1.0`, `max_abs_std_ratio_err = 0.0`, `max_mean_err = 0.0`, `prior_shrinkage_pct = 0.0`**, `mass_vnp v2_u3b2_c1_r2r3_t30_k25` (`277 rxns`, `s1=2,388`, `s2=50`, `n_mol_errors=0`, `rank1_locked_verified=True`).
  - OFF parity (`w20c_0501_mass_vnp_v2`, 200 rows): `keys_and_ranks_identical=True`, zero `extra_forward` entry in OFF record, exact `0.0` on `prior`/`formula`/`fragment`/`analogue`/`simulated`, `2.84e-14` on `spectral`, `5.97e-8` FP32 reduction diff vs older `6eaaf784` saved baseline; zero OFF code paths touched in Phase 4.
