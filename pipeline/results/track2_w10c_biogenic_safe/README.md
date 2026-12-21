# W10-C Track 2 Results: Idea #58 Biogenic COCONUT 2.0 SAFE + FLARE v2 Beam Kill-Test, W9-E #51b 350–400 Da Follow-Up, #59 Unmeasured-COCONUT Oracle Check, and Refreshed Condition B `a2_local_loss`

- **Branch:** `exp-w10c-biogenic-safe`
- **Compute / Safety:** `0.0 CU` GPU (100% CPU, `<= 4` cores under `nice -n 10`, `OMP_NUM_THREADS=1`), `casmi_files_read = 0`, zero production files modified (existing `reach_novel_formula_min_mass=350.0` / `reach_novel_formula_min_modcos=0.72` options already wired in `pipeline/isomer_rank/deep_reach_stage.py` and verified by `pipeline/tests/test_w10c_biogenic_safe.py`).

## Summary of Verdicts

| Task / Idea | Description | Verdict | Key Result | Record |
|---|---|---|---|---|
| **#58** | Biogenic COCONUT 2.0 SAFE vocabulary + FLARE v2 beam decoration & linker morphing | **DROP** | **`0 / 36` (`0.00%`)** at `K <= 6` (gate `>= 3/36 = 8.3%`), `0 / 36` at `K <= 10`, **`5 / 36` (`13.89%`)** raw (`0/8` unseen Enveda, `5/28` unseen Public NP at FLARE v2 ranks `30–256`). | [`idea58_killtest.json`](idea58_killtest.json) |
| **#51b Follow-up** | Extend `#51b` `min_mass` `400 -> 350 Da` (`modcos >= 0.72`, verifying `0.65..0.75`) + Cond A/B `wrong_formula` audit | **PASS** | **`0 / 3,370`** Condition A unmasked triggers (`noref` = 0, `twins` = 0; `0` proposed in `350–400 Da`). Condition C `350–400 Da` (`N=147`): **`97/147` (`65.99%`)** formula / **`60/147` (`40.82%`)** Stage-1 IK14 at `mc72` (`115/147` / `70/147` at `mc65`). `0` Cond A/B `wrong_formula` rescues (100% already in `index.arrow`). | [`idea51b_followup.json`](idea51b_followup.json) |
| **#59 Oracle** | 0-network 1-step `vnp1` / `mmp_edit` parent coverage among `445,319` leak-free non-reference COCONUT 2.0 structures | **PASS** | **`15 / 21` (`71.43%`)** union hits (gate `>= 4/21 = 19.0%`): `14/21` (`66.67%`) `vnp1` + `10/21` (`47.62%`) `mmp_edit` (`12/18` Enveda + `3/3` TIMS Bench). Unblocks Idea #59 once ISDB v5.0.0 is built. | [`idea59_coconut_oracle.json`](idea59_coconut_oracle.json) |
| **Condition B `a2_local_loss` Refresh** | Refresh Condition B buckets from `reach_v3` (`0.16`) to `reach_v3_p12_hygiene_metasci` (`0.12` + `#51a/#51b` + `#54`) | **DONE** | `np_0_4` (`N=1,028` annotated) placed Top-25 `480 -> 490` (`+10`), `enveda_0_4` (`N=168`) `110 -> 111` (`+1`, `MRR@25_B` `0.1795 -> 0.1806`), `gnps` `375 -> 419` (`+44`). `#54` MetaSci has `0/21` 1-step `vnp1` parent overlap on `not_generated` timsTOF. | [`a2_local_loss_refreshed.json`](a2_local_loss_refreshed.json) |

---

## 1. Idea #59: Unmeasured-COCONUT 0-Network Oracle Check (`PASS`, `15 / 21 = 71.43%`)

Script: [`run_59_coconut_oracle.py`](run_59_coconut_oracle.py) | Record: [`idea59_coconut_oracle.json`](idea59_coconut_oracle.json) (`173.4s` CPU, `0.0 CU`, `casmi_files_read = 0`).

- **Leak-free non-reference COCONUT 2.0 pool:** `445,319` unique IK14s (`471,562` `in_coconut == True` minus `in_library`, `ref.keys`, `collect_banned_keys()` = `15,330` keys, and self-deletion).
- **Coverage on the `21` `not_generated` timsTOF targets** (`pipeline/results/track2_mmp2_neg_grounding/oracle_18_diagnosis.json`):

| Dataset | Targets | `vnp1` (`CURATED_REACTIONS`) | `mmp_edit` (`nonzero ΔF`) | `mmp_edit` (`ΔF = 0`) | Union (`vnp1` ∪ `mmp_edit`) |
|---|---:|---:|---:|---:|---:|
| `enveda_natural_products` | 18 | 11 (61.1%) | 7 (38.9%) | 0 (0.0%) | **12 (66.7%)** |
| `timsbench_plant_standards` | 3 | 3 (100.0%) | 3 (100.0%) | 0 (0.0%) | **3 (100.0%)** |
| **Total timsTOF `not_generated`** | **21** | **14 (66.67%)** | **10 (47.62%)** | **0 (0.0%)** | **15 (71.43%)** |

- **Gate:** `>= 4 / 21 (19.0%)` -> **PASS** (`15 / 21 = 71.43%`). Strong signal to proceed with Idea #59 once ISDB v5.0.0 is built.

---

## 2. W9-E `#51b` Follow-Up & Refreshed Condition B `a2_local_loss`

### 2.1 `#51b` `350–400 Da` Extension & `wrong_formula` Audit (`PASS`)

Script: [`run_51b_followup.py`](run_51b_followup.py) | Record: [`idea51b_followup.json`](idea51b_followup.json) (`238.1s` CPU, `0.0 CU`, `casmi_files_read = 0`).

1. **Condition A Unmasked Zero-Harm Gate (`N = 3,370` dev04 molecules, `noref` & `twins`):**
   - `base_400_mc65`: `11` proposed before LLR gate, **`0 / 3,370`** triggered (`noref` = 0, `twins` = 0).
   - `ext_350_mc65`, `ext_350_mc68`, `ext_350_mc70`, `ext_350_mc72`, `ext_350_mc75`: **ALL `0 / 3,370`** triggered (`noref` = 0, `twins` = 0).
   - Inside `350–400 Da` specifically: **`0`** proposed and **`0`** triggered across all `3,370` molecules.
2. **Condition A / Condition B `wrong_formula` Audit (`np_0_4`, `noref`):**
   - `100%` of Condition A and Condition B `wrong_formula` molecules (`13/13` Enveda, `1/1` TIMS Bench, `122/122` Public NP in legacy cube) already have `true_fk_in_index == True`. By construction, `#51b` skips formulas already present in `index.arrow`, so it rescues `0` Condition A/B `wrong_formula` cases and acts purely on genuine Condition C (out-of-index novel-formula) blind spots.
3. **Condition C (Leave-Formula-Out) Recall on `np_0_4` (`noref`):**

| Mass Band | N | `modcos >= 0.65` (Formula / Stage-1 IK14) | `modcos >= 0.70` (Formula / Stage-1 IK14) | `modcos >= 0.72` (Formula / Stage-1 IK14) | `modcos >= 0.75` (Formula / Stage-1 IK14) |
|---|---:|---|---|---|---|
| **`350–400 Da`** | 147 | `115` (`78.23%`) / `70` (`47.62%`) | `103` (`70.07%`) / `63` (`42.86%`) | **`97` (`65.99%`) / `60` (`40.82%`)** | `85` (`57.82%`) / `56` (`38.10%`) |
| **`> 400 Da`** | 376 | `274` (`72.87%`) / `183` (`48.67%`) | `256` (`68.09%`) / `175` (`46.54%`) | `246` (`65.43%`) / `170` (`45.21%`) | `237` (`63.03%`) / `165` (`43.88%`) |
| **`> 350 Da` (all)** | 523 | `389` (`74.38%`) / `253` (`48.37%`) | `359` (`68.64%`) / `238` (`45.51%`) | `343` (`65.58%`) / `230` (`43.98%`) | `322` (`61.57%`) / `221` (`42.26%`) |

- **Recommendation:** Already wired via existing `reach_novel_formula_min_mass=350.0` + `reach_novel_formula_min_modcos=0.72` (or `0.65`) in `pipeline/config.py` / `deep_reach_stage.py`, verified by `pipeline/tests/test_w10c_biogenic_safe.py` (`test_51b_350_da_extension_gate_and_zero_harm`).

### 2.2 Refreshed Condition B `a2_local_loss` (`reach_v3` `0.16` -> `reach_v3_p12_hygiene_metasci`)

Script: [`run_a2_local_loss_refresh.py`](run_a2_local_loss_refresh.py) | Record: [`a2_local_loss_refreshed.json`](a2_local_loss_refreshed.json) (`186.6s` CPU, `0.0 CU`, `casmi_files_read = 0`).

| Slice (`noref` = `twins`, dev04 folds 0–4) | N | `reach_v3` (`0.16`) Placed Top-25 (Top-3 / 4–25) | `p12_hygiene_metasci` Placed Top-25 (Top-3 / 4–25) | `Δ Placed` | `in_live_not_placed` | `wf` (`legacy` / `w5_ppm`) | `MRR@25_B` (`0.16 -> 0.12+hyg`) |
|---|---:|---|---|---:|---:|---|---|
| `enveda_0_4` | 168 | `110` (`48` / `62`) | **`111`** (`48` / `63`) | **`+1`** | `25 -> 24` | `9` / `5` | `0.1795 -> 0.1806` (`+0.0011`) |
| `timsbench` | 17 | `10` (`1` / `9`) | **`10`** (`1` / `9`) | `+0` | `3 -> 3` | `0` / `0` | `0.1201 -> 0.1201` (`+0.0000`) |
| `public_natural_products` | 843 | `360` (`123` / `237`) | **`369`** (`124` / `245`) | **`+9`** | `171 -> 162` | `90` / `50` | `0.1131 -> 0.1148` (`+0.0017`) |
| **`np_0_4`** | **1,028** | **`480`** (`172` / `308`) | **`490`** (`173` / `317`) | **`+10`** | **`199 -> 189`** | **`99` / `55`** | **`0.1241 -> 0.1257` (`+0.0016`)** |
| `gnps_timstof_stress` | 2,330 | `375` (`88` / `287`) | **`419`** (`89` / `330`) | **`+44`** | `427 -> 383` | `687` / `518` | `0.0397 -> 0.0435` (`+0.0038`) |

- `#54` MetaSci (`metasci_clean.parquet`, 846 spectra / 542 IK14s) yields `0 / 21` 1-step `vnp1` parent overlap on the `21` `not_generated` timsTOF targets.

---

## 3. Idea #58: Biogenic COCONUT 2.0 SAFE + FLARE v2 Beam Kill-Test (`DROP`, `0 / 36` at `K <= 6`)

Script: [`run_58_biogenic_safe_killtest.py`](run_58_biogenic_safe_killtest.py) | Record: [`idea58_killtest.json`](idea58_killtest.json) (`109.6s` CPU, `0.0 CU`, `casmi_files_read = 0`).

- **Leak-free COCONUT 2.0 Biogenic Vocabulary (pure RDKit):** Mined `11,507` 1-attachment sidechains (`2,764` ΔF) and `14,773` 2-attachment linkers (`1,839` ΔF) from leak-free non-reference COCONUT 2.0 (`zero_target_overlap = True`, excluding `in_library`, `ref.keys`, `collect_banned_keys()`, `final_slice_t1.txt`, and all 50 targets).
- **Generation & FLARE v2 (`flare_v2_ema.pt`, `strip_stereo=False`) Ranking:** `9,475` exact-formula completions across `50` targets (`177.1` mean/mol on `36` unseen).

| Slice | N | `K <= 6` Exact IK14 | `K <= 10` Exact IK14 | Raw Exact IK14 | Mean Scored / Mol | Mean Best Tanimoto (Top-6 / All) |
|---|---:|---:|---:|---:|---:|---|
| **MSG-unseen `not_generated` (Primary Gate)** | **36** | **0 (0.00%)** | **0 (0.00%)** | **5 (13.89%)** | 177.08 | `0.1737` / `0.3687` |
| └─ Unseen Enveda NP | 8 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 175.62 | `0.2068` / `0.3180` |
| └─ Unseen Public NP | 28 | 0 (0.00%) | 0 (0.00%) | 5 (17.86%) | 177.50 | `0.1642` / `0.3831` |
| **All timsTOF `not_generated`** | **22** | 0 (0.00%) | 1 (4.55%) | 3 (13.64%) | 204.77 | `0.3034` / `0.4713` |
| **All 50 evaluated** | **50** | 0 (0.00%) | 1 (2.00%) | 8 (16.00%) | 189.50 | `0.2255` / `0.4219` |

- **Diagnosis of DROP:** Switching from ZINC/ChEMBL SAFE-GPT (`0/36` raw) to leak-free COCONUT 2.0 biogenic fragments raises raw unseen recall to `5/36` (`13.89%`, `8/50` overall), confirming that biogenic fragment priors cover some missing structures. However, across ~177 exact-formula constitutional isomers per molecule, FLARE v2 Peak-to-Atom MaxSim alone cannot distinguish the true natural-product isomer from ~100+ near-iso-scoring decoys (including chemically unstable peroxide/anhydride decorations), ranking the 5 unseen raw hits at `#30`, `#36`, `#151`, `#190`, and `#256` (`0 / 36` at `K <= 6` and `K <= 10`). Killed cleanly at `0.0 CU` before any Stage-2 scoring or GPU allocation.

---

## Proposed `pipeline/docs/graveyard.jsonl` Entry (for Dropped Idea #58)

```json
{"id": "w10c-biogenic-safe-flare-04dec", "date": "2026-12-04", "track": "track2", "idea": "#58 Biogenic COCONUT 2.0 SAFE + FLARE v2 Beam Decoration & Linker Morphing", "verdict": "DROP", "reason": "0/36 (0.00%) K<=6 and 0/36 K<=10 exact IK14 recall on MassSpecGym-unseen not_generated targets (gate >=3/36 = 8.3%) despite 5/36 (13.89%) raw recall (0/8 unseen Enveda, 5/28 unseen Public NP) from 11,507 leak-free COCONUT 2.0 sidechains + 14,773 linkers (9,475 exact-formula completions). Across ~177 isomers/mol, FLARE v2 Peak-to-Atom MaxSim ranks the 5 unseen raw hits at #30, #36, #151, #190, and #256 (mean best Tanimoto 0.1737 Top-6 vs 0.3687 all). Killed at 0.0 CU CPU (109.6s, 0 CASMI reads).", "record": "pipeline/results/track2_w10c_biogenic_safe/idea58_killtest.json", "branch": "exp-w10c-biogenic-safe"}
```
