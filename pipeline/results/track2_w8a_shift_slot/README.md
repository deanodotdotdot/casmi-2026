# Wave 8-A: Track 2 Specialist Discrimination & Placement (Ideas #37 & #36 + Official `reach_v3_p12` Record + Dead-Known Tier-1 Audit)

- **Branch:** `exp-w8a-shift-slot`
- **Track:** Track 2 (Novel Candidate Discrimination & Placement)
- **Compute:** `0.0` GPU CUs (strict CPU-only run, `<= 5` cores under `nice -n 10`, `OMP_NUM_THREADS=1`), `0` CASMI files read.
- **Production code touched:** None (`git diff main -- pipeline/isomer_rank/` is empty — record-only archival).

## Executive Verdict

| Component | Verdict | Key Metric (`dev04` 5-fold OOF `np_annotated` `noref` `Net@25%`) | Gate / Reason |
|---|---|---|---|
| **Official `reach_v3_p12` Record** (`prob=0.12`, `tier3=0.70`, `tier2=0.90/1.5`) | **VERIFIED (`KEEP` LAO / `INCONCLUSIVE` dirs)** | `0.0310` (`+0.0065 [+0.0056, +0.0076]` vs `live_v1_reachv2`; `+0.0021 [+0.0013, +0.0029]` vs `live_v1_nested_t3t2`) | Official `judge.py lao` (`KEEP` both modes) + `judge.py dirs` (`INCONCLUSIVE`, `H=-0.0005`, `H_top1=0.0000`) completed. |
| **Idea #37** (Decoupled `slot1` on `!promoted` / `slot2` tiered placement) | **DROP** | Strict nested OOF: `0.0309` (`-0.0001 [-0.0004, +0.0002]` vs `p12`); relaxed-guard nested OOF (`H >= -0.00048`): `0.0311` (`+0.0002 [-0.0001, +0.0004]` vs `p12`) | Fails nested-OOF keep gate (`< +0.0004` vs `reach_v3_p12`, `< +0.0010` vs `reach_v3_fixed`). Fixed all-fold best (`0.09/0.16/0.14`) is `+0.0006` vs `p12` (`+0.0008` vs `v3_fixed`), does not survive nested selection. |
| **Dead-Known Tier-1 (`Place 1`) Audit** | **DROP (strict p10 rule dead)** | `0` Condition A triggers, `0` Condition B triggers under bottom-decile `max_known_sp <= 15.15` | Bottom-decile `max_known_sp` never co-occurs with `prob >= 0.96`. *(Observational note below: removing the p10 cap yields `0` Cond A triggers and `12/13` Cond B hits = 92.3% precision, `10/10` on NP.)* |
| **Idea #36** (Double-Differential Parent-to-Product Shift + SIMILE Laplacian Shift) | **INCONCLUSIVE / BELOW-GATE DROP** | `0.0319` (`+0.0009 [+0.0004, +0.0015]` vs `reach_v3_p12`; `enveda_0_4 +0.0020 [+0.0005, +0.0038]`; `OOF AP 0.7253 -> 0.7343`) | Genuine, statistically significant, zero-harm signal (`H=-0.00045` better than `p12`'s `-0.00048`, `H_top1=0.0000`, `1,350/1,350` same-parent regioisomer groups differentiated), **but falls below the pre-committed `+0.0015` `np_annotated` gate (`+0.00094 < +0.0015`; `+0.00127` even combined with fixed `#37`)**. |

---

## 1. Official `reach_v3_p12` Nested-OOF Record (`judge.py lao` + `judge.py dirs`)

- **Judge records:**
  - [`judge_lao_reach_v3_p12_noref_dev04.json`](judge_lao_reach_v3_p12_noref_dev04.json): **`KEEP`** (`np_annotated Net@25% = +0.0310 [0.0286, 0.0335]`, `H = -0.0005`, `H_top1 = 0.0000`, `dev_pubchem_only = +0.0090`)
  - [`judge_lao_reach_v3_p12_twins_dev04.json`](judge_lao_reach_v3_p12_twins_dev04.json): **`KEEP`**
  - [`judge_dirs_reach_v3_p12_condA_dev04.json`](judge_dirs_reach_v3_p12_condA_dev04.json): **`INCONCLUSIVE`** (`NP04 noref -0.0005 CI [-0.0008, -0.0002] within noise (guards passed)`)

### Paired Bootstrap Diffs (`reach_v3_p12`, 10k resamples)

| Slice | N | Mode | `reach_v3_p12` | vs `live_v1_reachv2` (`ΔNet@25%`, 95% CI, `+/-`) | vs `live_v1_nested_t3t2` (`ΔNet@25%`, 95% CI, `+/-`) | vs `reach_v3_fixed` (`ΔNet@25%`, 95% CI, `+/-`) |
|---|---:|---|---:|---|---|---|
| `np_annotated` | 1028 | `noref` | `0.0310` | `+0.0065 [+0.0056, +0.0076]` (`+176/-0`) | `+0.0021 [+0.0013, +0.0029]` (`+71/-29`) | `+0.0002 [-0.0001, +0.0006]` (`+10/-21`) |
| `np_annotated` | 1028 | `twins` | `0.0312` | `+0.0065 [+0.0056, +0.0076]` (`+176/-0`) | `+0.0021 [+0.0013, +0.0029]` (`+71/-28`) | `+0.0003 [-0.0000, +0.0006]` (`+10/-19`) |
| `np_0_4` | 1029 | `noref` | `0.0310` | `+0.0065 [+0.0056, +0.0076]` (`+176/-0`) | `+0.0021 [+0.0013, +0.0028]` (`+71/-29`) | `+0.0002 [-0.0001, +0.0006]` (`+10/-21`) |
| `np_0_4` | 1029 | `twins` | `0.0311` | `+0.0065 [+0.0056, +0.0076]` (`+176/-0`) | `+0.0021 [+0.0013, +0.0029]` (`+71/-28`) | `+0.0003 [-0.0000, +0.0006]` (`+10/-19`) |
| `enveda_0_4` | 168 | `noref` | `0.0447` | `+0.0106 [+0.0078, +0.0137]` (`+50/-0`) | `+0.0034 [+0.0013, +0.0057]` (`+20/-5`) | `+0.0000 [-0.0004, +0.0006]` (`+1/-3`) |
| `enveda_0_4` | 168 | `twins` | `0.0447` | `+0.0106 [+0.0078, +0.0137]` (`+50/-0`) | `+0.0034 [+0.0013, +0.0057]` (`+20/-5`) | `+0.0000 [-0.0004, +0.0006]` (`+1/-3`) |
| `timsbench` | 17 | `noref` | `0.0285` | `+0.0020 [+0.0000, +0.0059]` (`+1/-0`) | `+0.0005 [-0.0044, +0.0059]` (`+1/-1`) | `-0.0015 [-0.0044, +0.0000]` (`+0/-1`) |
| `timsbench` | 17 | `twins` | `0.0285` | `+0.0020 [+0.0000, +0.0059]` (`+1/-0`) | `+0.0005 [-0.0044, +0.0059]` (`+1/-1`) | `-0.0015 [-0.0044, +0.0000]` (`+0/-1`) |
| `np_cho` | 717 | `noref` | `0.0285` | `+0.0054 [+0.0043, +0.0066]` (`+101/-0`) | `+0.0021 [+0.0012, +0.0031]` (`+47/-20`) | `+0.0003 [-0.0001, +0.0007]` (`+7/-16`) |
| `np_cho` | 717 | `twins` | `0.0286` | `+0.0054 [+0.0043, +0.0066]` (`+101/-0`) | `+0.0021 [+0.0012, +0.0031]` (`+47/-20`) | `+0.0003 [-0.0001, +0.0007]` (`+7/-15`) |
| `dev_pubchem_only` | 501 | `noref` | `0.0090` | `+0.0007 [+0.0003, +0.0013]` (`+10/-0`) | `+0.0015 [+0.0007, +0.0024]` (`+17/-2`) | `+0.0014 [+0.0006, +0.0022]` (`+13/-3`) |
| `dev_pubchem_only` | 501 | `twins` | `0.0091` | `+0.0007 [+0.0003, +0.0013]` (`+10/-0`) | `+0.0015 [+0.0007, +0.0024]` (`+17/-2`) | `+0.0014 [+0.0006, +0.0022]` (`+13/-3`) |
| `dev_0_4` | 3370 | `noref` | `0.0165` | `+0.0029 [+0.0025, +0.0033]` (`+264/-5`) | `+0.0013 [+0.0010, +0.0017]` (`+147/-64`) | `+0.0006 [+0.0004, +0.0009]` (`+57/-51`) |
| `dev_0_4` | 3370 | `twins` | `0.0166` | `+0.0029 [+0.0025, +0.0033]` (`+264/-5`) | `+0.0014 [+0.0010, +0.0017]` (`+147/-63`) | `+0.0006 [+0.0004, +0.0009]` (`+57/-48`) |

---

## 2. Idea #37 (Decoupled `slot1` on `!promoted` / `slot2`) & Dead-Known Tier-1 Audit

### Idea #37 Results (`part1_slot_and_tier1_report.json` + `part2_double_diff_shift_report.json`)
Swept `prob_threshold_slot1` on `!promoted` in `{0.08, 0.09, 0.10, 0.12}` (with `slot1` on `promoted` at `0.16` or matched) × `prob_threshold_slot2` in `{0.14, 0.16, 0.18, 0.20}` with leak-free inner-OOF nested selection (`assert_no_selection_leak` verified, `tier3=0.70, tier2=0.90/1.5, kmax=2, H_top1=0.0000`):

- **Strict nested OOF (`idea37_nested_decoupled`, `SEL_MAX_NP_COND_A = -0.0004`):** `np_annotated = 0.0309`, `-0.0001 [-0.0004, +0.0002]` vs `reach_v3_p12`, `+0.0001 [+0.0000, +0.0003]` vs `reach_v3_fixed`. (`judge.py dirs`: `INCONCLUSIVE`).
- **Relaxed-guard nested OOF (`idea37_nested_h48`, `SEL_MAX_NP_COND_A = -0.00048` matching `reach_v3_p12`):**
  - Per-fold picks: fold 0 `(0.10/0.16/0.18)`, fold 1 `(0.12/0.12/0.12)`, fold 2 `(0.08/0.16/0.18)`, fold 3 `(0.12/0.12/0.12)`, fold 4 `(0.10/0.16/0.16)`, all `(0.09/0.16/0.14)`.
  - `noref` vs `reach_v3_p12`: `np_annotated +0.0002 [-0.0001, +0.0004]` (`+12/-5`), `np_0_4 +0.0002 [-0.0001, +0.0004]`, `enveda_0_4 -0.0001 [-0.0006, +0.0002]`, `timsbench +0.0015 [0.0, +0.0044]`, `np_cho -0.0000 [-0.0003, +0.0003]`, `dev_pubchem_only -0.0004 [-0.0009, -0.0000]`, `dev_0_4 +0.0001 [-0.0000, +0.0003]`.
  - `twins` vs `reach_v3_p12`: `np_annotated +0.0001 [-0.0001, +0.0004]` (`+11/-5`), `enveda_0_4 -0.0001 [-0.0006, +0.0002]`, `dev_pubchem_only -0.0003 [-0.0007, +0.0001]`.
  - `judge.py lao`: `KEEP` (both modes); `judge.py dirs`: `INCONCLUSIVE` (`NP04 noref -0.0005`).
- **Un-nested all-fold best (`idea37_s09_p16_s214`: `slot1_unp=0.09, slot1_pro=0.16, slot2=0.14`):** `np_annotated +0.0006 [+0.0002, +0.0009]` vs `p12` (`enveda_0_4 +0.0006 [+0.0001, +0.0013]`, `dev_pubchem_only -0.0001 [-0.0007, +0.0004]`), `+0.0008 [+0.0004, +0.0013]` vs `reach_v3_fixed`. Fails nested-OOF generalization (`+0.0002 < +0.0004`). **Verdict: DROP.**

### Dead-Known Tier-1 (`Place 1`) Audit
- `dev04` `!promoted` `max_known_sp` 10th percentile = `15.1505` (20th percentile = `19.2809`).
- **Strict rule (`!promoted`, `max_known_sp <= 15.15`, `prob >= 0.96`, `sp_plus_f - max_known_sp >= 2.5`, multi-parent):** **`0` triggers in Condition A, `0` triggers in Condition B** (in both `noref` and `twins`). Even relaxing to p20 (`<= 19.28`) or `prob >= 0.90, margin >= 2.0` still yields `0` triggers. **Verdict: DROP (dead rule).**
- **Observational diagnostic (without the `max_known_sp` p10 cap: `!promoted`, `prob >= 0.96`, `sp_plus_f - max_known_sp >= 2.5`, multi-parent):**
  - Condition A (`noref` & `twins`): **`0` triggers across all 3,370 dev04 molecules (`H_top1 = 0.0000` exact, `H = 0.0000` exact)**.
  - Condition B (`noref` & `twins`): **`13` triggers -> `12/13` hits (92.3% precision; `10/10` = 100% on NP: 2/2 Enveda, 8/8 Public NP; 2/3 GNPS)**. Logged for coordinator awareness; Place 1 remains strictly protected (`MIN_TIER_PLACE = 2`).

---

## 3. Idea #36 — Double-Differential Parent-to-Product Spectral Shift + SIMILE Laplacian Shift

- **CPU Simulation Cache:** Resolved `2,208 / 2,527` unique grounded `best_parent_key` SMILES for top-12 generated candidates per molecule; found `271` in read-only `build/glacier_v2/simulations_{pos,neg}` and simulated `10,095` missing SMILES (`7,554` pos `s3_arm3_v2.pt`, `2,541` neg `s3_neg_v2.pt`) on 5 CPU cores in `191.1 s` (`build/track2_w8a_shift_slot/glacier_v2_shift_sim_cache.parquet`).
- **Leak-safety:** Strictly enforced `hide_noref.parquet` (`noref`), `hide_twins.parquet` (`twins`), and Condition B `del_map` (deleted truth keys never used as parent reference). All 8 added shift features (`dd_conserved_cos`, `dd_gain_overlap`, `dd_loss_overlap`, `dd_rxn_shift_cos`, `dd_simile_shift_cos`, `dd_composite`, `dd_composite_vs_pool_max`, `dd_composite_vs_pool_second`) enforced `monotone_cst = +1` (`w >= 0` verified across all 5 folds).
- **SIMILE algorithm:** Implemented deterministic pure-NumPy Laplacian mass-delta transition coherence profile matching `biorack/simile` (Treen et al. 2022, BSD-3-Clause; zero external trained weights).
- **Same-parent regioisomer differentiation diagnostic (Condition B `noref`, where `parent_modcos` is identical within every group):**
  - `1,350 / 1,350` (`100%`) same-parent groups (`>= 2` candidates) have non-zero variance in `dd_composite`.
  - Pairwise accuracy on `518` same-parent `(pos, neg)` pairs: **`61.97%`** (vs `50.0%` tied `parent_modcos`, `67.95%` standalone `glacier_v2`).
- **5-fold OOF `LocalIsomerSpecialist` (`v1_shift` vs `v1`):**
  - `np` OOF AUROC: `0.9632 -> 0.9650` (`+0.0018`)
  - `np` OOF AP: `0.7253 -> 0.7343` (**`+0.0090`**)

### Paired Bootstrap Diffs (`shift_on_reach_v3_p12` vs `reach_v3_p12`, 10k resamples)

| Slice | N | Mode | `v1_shift` | `reach_v3_p12` | `ΔNet@25%` (95% CI) | `ΔH` | `+/-` |
|---|---:|---|---:|---:|---|---:|---|
| `np_annotated` | 1028 | `noref` | `0.0319` | `0.0310` | **`+0.0009 [+0.0004, +0.0015]`** | `+0.0000` | `+39/-13` |
| `np_annotated` | 1028 | `twins` | `0.0321` | `0.0312` | **`+0.0009 [+0.0004, +0.0014]`** | `-0.0000` | `+37/-11` |
| `np_0_4` | 1029 | `noref` | `0.0319` | `0.0310` | **`+0.0009 [+0.0004, +0.0015]`** | `+0.0000` | `+39/-13` |
| `np_0_4` | 1029 | `twins` | `0.0320` | `0.0311` | **`+0.0009 [+0.0004, +0.0014]`** | `-0.0000` | `+37/-11` |
| `enveda_0_4` | 168 | `noref` | `0.0467` | `0.0447` | **`+0.0020 [+0.0005, +0.0038]`** | `+0.0000` | `+11/-2` |
| `enveda_0_4` | 168 | `twins` | `0.0467` | `0.0447` | **`+0.0020 [+0.0005, +0.0038]`** | `+0.0000` | `+11/-2` |
| `timsbench` | 17 | `noref` | `0.0285` | `0.0285` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000` | `+0/-0` |
| `timsbench` | 17 | `twins` | `0.0285` | `0.0285` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000` | `+0/-0` |
| `np_cho` | 717 | `noref` | `0.0295` | `0.0285` | **`+0.0010 [+0.0004, +0.0016]`** | `+0.0000` | `+27/-4` |
| `np_cho` | 717 | `twins` | `0.0296` | `0.0286` | **`+0.0010 [+0.0004, +0.0016]`** | `-0.0000` | `+26/-3` |
| `dev_pubchem_only` | 501 | `noref` | `0.0093` | `0.0090` | `+0.0003 [-0.0002, +0.0008]` | `-0.0001` | `+10/-5` |
| `dev_pubchem_only` | 501 | `twins` | `0.0095` | `0.0091` | `+0.0004 [-0.0001, +0.0009]` | `+0.0000` | `+10/-2` |
| `dev_0_4` | 3370 | `noref` | `0.0170` | `0.0165` | `+0.0004 [+0.0002, +0.0007]` | `+0.0000` | `+88/-40` |
| `dev_0_4` | 3370 | `twins` | `0.0171` | `0.0166` | `+0.0005 [+0.0002, +0.0007]` | `+0.0000` | `+86/-34` |

- **Judge records:** `judge_lao_shift_on_reach_v3_p12_{noref,twins}_dev04.json` = **`KEEP`**, `judge_dirs_shift_on_reach_v3_p12_condA_dev04.json` = **`INCONCLUSIVE`** (`NP04 noref -0.0004 CI [-0.0007, -0.0002]`, `H_top1 = 0.0000`).
- **Verdict:** **INCONCLUSIVE / BELOW-GATE DROP** (`+0.00094 < +0.0015` pre-committed `np_annotated` gate; combined with fixed `#37` reaches `+0.00127 [+0.0007, +0.0019]`, still `< +0.0015`). Worth revisiting only if Track 2 candidate generation expands grounded parent coverage or if `enveda_0_4` (`+0.0020`) alone justifies parent GLACIER v2 simulation at Kaggle inference time.

---

## 4. Proposed `graveyard.jsonl` Lines (for Integrator)

```json
{"id": "w8a-decoupled-slot-tier1-03dec", "date": "2026-12-03", "track": "track2", "idea": "#37 + Dead-Known Tier-1", "status": "DROP", "reason": "Decoupled slot1 on !promoted / slot2 tiered placement yields only +0.0002 [-0.0001, +0.0004] np_annotated Net@25% under strict 5-fold nested OOF vs reach_v3_p12 (fails +0.0004 gate; fixed all-fold best 0.09/0.16/0.14 is +0.0006 vs p12 / +0.0008 vs v3_fixed). Strict bottom-decile Dead-Known Tier-1 (max_known_sp<=15.15, prob>=0.96, margin>=2.5, multi-parent) has 0 Condition A and 0 Condition B triggers.", "record": "pipeline/results/track2_w8a_shift_slot/README.md"}
{"id": "w8a-double-diff-shift-03dec", "date": "2026-12-03", "track": "track2", "idea": "#36", "status": "INCONCLUSIVE", "reason": "Leak-safe double-differential parent-to-product shift + SIMILE Laplacian shift (8 monotone +1 features on schema v1, top-12 grounded candidates) gives genuine zero-harm signal (OOF AP 0.7253->0.7343, same-parent regioisomer pairwise acc 61.97% on 1350 groups, np_annotated +0.0009 [+0.0004, +0.0015], enveda_0_4 +0.0020 [+0.0005, +0.0038], H=-0.00045, H_top1=0.0000), but falls below the +0.0015 np_annotated keep gate (+0.0013 even combined with fixed #37).", "record": "pipeline/results/track2_w8a_shift_slot/README.md"}
```
