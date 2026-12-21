# W9-E Track 2 Reach & Formula Hygiene Kill-Tests (Ideas #51a, #51b, #52)

**Branch:** `exp-w9e-formula-reach-hygiene`  
**Compute:** `0.0 CU` (CPU-only, `<= 4` cores under `nice -n 10`, `0` CASMI files read, `0` production files edited).

## Summary of Verdicts

| Idea | Description | Verdict | Key Result | Wiring Recommendation |
|---|---|---|---|---|
| **#51a** | Exclude `e180_only_keys.npy` from `RefParentIndex` | **KEEP (hygiene + Stage-1 rescue)** | `65.81%` of `RefParentIndex` (`180,650 / 274,512`) is `e180` with **`0 / 679` NP** & **`0 / 802` GNPS** hits (`0.00%` precision). Cache-level filter: LAO `KEEP`, `H_top1=0.0000`, `dirs` vs `p12` `INCONCLUSIVE`. Stage-1 parent-cap rescue (`np_0_4`, `N=1,029`): **`+2/-0` union hits** (`542 -> 544`, `vnp1 +1/-0`, `vnp2 +3/-0`, `0` lost). | Wire `exclude_keys` into `RefParentIndex` once `exp-w8b-grounded-fb` releases `virtual_np_grounded.py`, passing `e180_exclude_keys` from `deep_reach_stage.py`. |
| **#51b** | Novel-formula proposal `F_parent + ΔF` (`> 400 Da` / `> 500 Da`, Leave-Formula-Out `Condition C`) | **KEEP (kill-test PASS)** | Under strict Leave-Formula-Out (`0.00%` baseline): `no_e180_mc65` recovers **`72.22%` Top-1 / `72.75%` Top-2 exact formula** (`275/378`) and **`51.59%` Stage-1 exact IK14** (`195/378`) on `> 400 Da` (`70.67%` / `51.44%` on `> 500 Da`, `N=208`). Unmasked Condition A: `1.59%` trigger rate, **`0 / 378` (`0.00%`)** beat best known `formula_rank` LLR. | Wire as opt-in fallback (`n_known_formulas == 0` OR `novel_llr > best_known_llr`, `modcos >= 0.65`, `e180`-excluded, top-2 novel formulas fed to `vnp_1step` + `glyco_recomb`) behind a fresh Opus 5.5 review. |
| **#52** | `[M]+` closed-shell cation parity in `formula` & `structures.py` | **DROP** | **`0` `[M]+` spectra** across `tier1_dev` (`N=2,146`), `tier2` (`N=3,172`), and `dev04` (`N=3,389`) (`[M]+` is absent from `TEST_ADDUCTS`). Only `1 / 3,389` (`0.03%`) permanent cation in `dev04` (`8 / 3,172` in `tier2`), all acquired under `[M+H]+`/`[M+Na]+`/`[M-H]-`. Recovers **`0`** molecules. | Do not wire; archive in `pipeline/docs/graveyard.jsonl`. |

---

## 1. Idea #51 Part A: `e180` Parent Exclusion in `RefParentIndex`

Script: `run_51a_e180_parents.py` | Report: `51a_e180_parents_report.json`

### 1.1 Audit (`RefParentIndex` & `score_cache/pools/*_live.parquet`)
- `RefParentIndex(idx, ref, np_only=False)` holds **`274,512`** parents, of which **`180,650` (`65.81%`)** belong to `e180_only_keys.npy` (only `43` flagged `is_np`). Excluding `e180` reduces `RefParentIndex` to **`93,862`** real/non-e180 parents.
- Across `dev04` `live` pools (`noref` & `twins`, Conditions A & B):

| Slice / Mode / Cond | Total Cands | `e180`-parent-only Cands | Share | Total Hits | `e180`-only Hits |
|---|---:|---:|---:|---:|---:|
| `np_0_4` `noref` Cond A | 25,275 | 307 | 1.21% | 0 | **0** |
| `np_0_4` `noref` Cond B | 25,239 | 296 | 1.17% | 679 | **0** |
| `np_0_4` `twins` Cond B | 25,239 | 296 | 1.17% | 679 | **0** |
| `gnps_0_4` `noref` Cond A | 48,243 | 1,524 | 3.16% | 0 | **0** |
| `gnps_0_4` `noref` Cond B | 48,469 | 1,513 | 3.12% | 802 | **0** |
| `gnps_0_4` `twins` Cond B | 48,469 | 1,513 | 3.12% | 802 | **0** |

### 1.2 Level (i): Cache-Level Filter on `reach_v3_p12` (5-fold OOF, `0 CU`)
Official judge records:
- `judge_lao_51a_base_p12_{noref,twins}_dev04.json` (`KEEP` / `KEEP`)
- `judge_lao_51a_cache_filter_{noref,twins}_dev04.json` (`KEEP` / `KEEP`)
- `judge_dirs_51a_cache_filter_vs_p12_condA_dev04.json` (`INCONCLUSIVE` — zero Condition A harm vs `reach_v3_p12`)
- `judge_dirs_51a_cache_filter_vs_t1a_condA_dev04.json` (`DROP` — expected, reflects `reach_v3_p12`'s `-0.0005` Cond A vs `t1a` baseline)

Key paired deltas (`cache_filter` vs `reach_v3_p12` baseline):
- `noref`: `np_0_4` `d_net25 = -0.0000` (`+11/-9`), `enveda_0_4` `G_mrr25` `0.1796 -> 0.1806` (`+0.0010`), `dev_pubchem_only` `d_net25 = +0.0000` (`+4/-2`), **`H_top1 = 0.0000`** on all slices.
- `twins`: `np_0_4` `d_net25 = +0.0001` (`+10/-7`), `enveda_0_4` `G_mrr25` `0.1796 -> 0.1806` (`+0.0010`), `dev_pubchem_only` `d_net25 = +0.0000` (`+4/-2`), **`H_top1 = 0.0000`** on all slices.

### 1.3 Level (ii): Stage-1 Parent-Cap Rescue (`np_0_4`, `N=1,029`, Cond B, `0 CU`)
Excluding `e180_only_keys.npy` BEFORE `find_grounded_parents` (`max_vnp1_parents=12`) and `find_grounded_2step_parents` (`max_vnp2_parents=16`):

| Dataset (`noref` = `twins`) | `vnp1` `e180` Slots | `vnp2` `e180` Slots | Raw Union Hits (Full -> No-e180) | Rescued / Lost | Net-new Raw Pairs |
|---|---:|---:|---:|---:|---:|
| `enveda_natural_products` (`N=168`) | 127 / 1,394 (9.11%) | 117 / 979 (11.95%) | 113 -> 113 | +0 / -0 | 1,555 |
| `timsbench_plant_standards` (`N=17`) | 22 / 124 (17.74%) | 13 / 87 (14.94%) | 10 -> 10 | +0 / -0 | 57 |
| `public_natural_products` (`N=844`) | 216 / 5,548 (3.89%) | 158 / 3,911 (4.04%) | 419 -> 421 | **+2 / -0** | 7,231 |
| **`np_0_4` Total (`N=1,029`)** | **365 / 7,066 (5.17%)** | **288 / 4,977 (5.79%)** | **542 -> 544** | **+2 / -0** (`vnp1 +1/-0`, `vnp2 +3/-0`) | **8,843** |

*(Net-new raw pairs = `8,843 > 5,000`, so per brief we report exact Stage-1 lift & pair count without CPU Stage-2 scoring.)*

---

## 2. Idea #51 Part B: Zero-Known-Isomer Novel-Formula Blind Spot (`> 400 Da` / `> 500 Da` — Condition C)

Script: `run_51b_novel_formula_condc.py` | Report: `51b_novel_formula_condc_report.json`

Leak-safe **Leave-Formula-Out (`Condition C`)** on `dev04` `np_0_4` (`> 400 Da`: `N=378`; `> 500 Da`: `N=208`): true `formula_key` masked from `formula_keys.npy`, `index.arrow`, and candidates; `hide_{noref,twins}` and `del_map` enforced on `reference/`. Proposes `F_novel = F_parent + ΔF` (union of `41` `vnp_1step` + `50` `glyco_recomb` = `88` unique deltas) inside `±15 ppm` (`+1.45 ppm` timsTOF offset), scored by `formula_rank` (`window5_prior_ppm`), top `1–2` fed to `vnp_1step` + `glyco_recomb`.

### 2.1 Condition C Recall (`noref` = `twins`; baseline = `0.00%`)

| Config | Slice | N | Triggered | Exact Formula Top-1 | Exact Formula Top-2 | Stage-1 IK14 (Top-1 F) | Stage-1 IK14 (Top-2 F) | (`vnp1` / `glyco`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `full_mc70` | `> 400 Da` | 378 | 258 (68.25%) | 256 (67.72%) | 258 (68.25%) | 189 (50.00%) | **190 (50.26%)** | 179 / 37 |
| `full_mc70` | `> 500 Da` | 208 | 140 (67.31%) | 138 (66.35%) | 140 (67.31%) | 103 (49.52%) | **104 (50.00%)** | 95 / 26 |
| `no_e180_mc70` | `> 400 Da` | 378 | 257 (67.99%) | 255 (67.46%) | 257 (67.99%) | 188 (49.74%) | **189 (50.00%)** | 178 / 37 |
| `no_e180_mc70` | `> 500 Da` | 208 | 140 (67.31%) | 138 (66.35%) | 140 (67.31%) | 103 (49.52%) | **104 (50.00%)** | 95 / 26 |
| **`no_e180_mc65`** | **`> 400 Da`** | **378** | **275 (72.75%)** | **273 (72.22%)** | **275 (72.75%)** | **194 (51.32%)** | **195 (51.59%)** | **183 / 38** |
| **`no_e180_mc65`** | **`> 500 Da`** | **208** | **147 (70.67%)** | **145 (69.71%)** | **147 (70.67%)** | **106 (50.96%)** | **107 (51.44%)** | **97 / 27** |

### 2.2 Condition A Unmasked Harm Check (`np_0_4 > 400 Da`, `N=378`, `noref`)
- `no_e180_mc70`: triggers on **`5 / 378` (`1.32%`)**, **`0 / 378` (`0.00%`)** beat the best known formula's `formula_rank` LLR.
- `no_e180_mc65`: triggers on **`6 / 378` (`1.59%`)**, **`0 / 378` (`0.00%`)** beat the best known formula's `formula_rank` LLR.
- **Zero-harm gate:** Triggering novel-formula generation only when `n_known_formulas == 0` (or `novel_llr > best_known_llr`) alters `0 / 378` unmasked `dev04` molecules (`dirs == 0.0000`, `H_top1 == 0.0000` by construction) while recovering **>51% exact IK14 recall** on genuine novel-formula natural products `> 400 Da`.

---

## 3. Idea #52: `[M]+` Closed-Shell Cation Parity Diagnostic

Script: `run_52_cation_parity.py` | Report: `52_cation_parity_report.json`

| Dataset | N | `[M]+` Spectra | Permanent Cations (`q != 0`) | Zwitterions (`q == 0`) | `[M]+` Rule Recovered |
|---|---:|---:|---:|---:|---:|
| `tier1_dev` (excl. `final_slice_t1`) | 2,146 | **0** | 0 | 18 | **0** |
| `tier2` | 3,172 | **0** | 8 (`6 [N+]`, `2 [O+]`) | 102 | **0** |
| `enveda_natural_products` (`dev04`) | 168 | **0** | 0 | 3 | **0** |
| `timsbench_plant_standards` (`dev04`) | 17 | **0** | 0 | 0 | **0** |
| `public_natural_products` (`dev04`) | 853 | **0** | 1 (`1 [N+]`) | 5 | **0** |
| `gnps_timstof_stress` (`dev04`) | 2,351 | **0** | 0 | 29 | **0** |
| **`dev04` Total** | **3,389** | **0** | **1 (0.03%)** | **37** | **0** |

**Root cause of DROP:** `[M]+` is not among the 10 competition test adducts (`clean.adducts.TEST_ADDUCTS`). The rare permanent cations (`8` in `tier2`, `1` in `dev04`) are acquired under `[M+H]+`/`[M+Na]+`/`[M-H]-` with precursor m/z computed from the odd-parity cation mass (`+1.0078 Da` above `structures.py`'s `F_cat - H`). A `[M]+`-specific rule recovers `0` molecules, while relaxing parity globally across `[M+H]+`/`[M+Na]+`/`[M-H]-` would double the formula search space for `0.03%` of `dev04`.

---

## 4. Locked External CASMI Check (`casmi_external_check.json`, `0.0 CU`)

Authorized after fresh read-only independent pre-merge review (`reviewer_pass_record.md`, `rev-w9e-premerge` `claude-opus-5-5-high`, commit `37d2c5a32347e8407c8206c8597121e8cc81042b`, board `#59`, `VERDICT: PASS`). Run ONCE via `eval_casmi_w9e_hygiene.py --casmi-locked --reviewer-pass-record pipeline/results/track2_w9e_formula_reach/reviewer_pass_record.md` (zero fitting/tuning on CASMI):

### 4.1 Idea #51a (`e180` parent exclusion on `casmi_reach_v2_cache`, `reach_v3_p12`)

| Dataset (`noref` = `twins`) | N | `e180`-only Cond B Cands | `e180`-only Hits | `net_p25` | `ΔNet@25%` (95% CI) | `ΔH` | `H_top1` |
|---|---:|---:|---:|---:|---|---:|---:|
| `casmi2022_transfer` | 467 | 93 / 11,451 | **0** | 0.0025 | **`+0.0000 [0.0, 0.0]` (`+0/-0`)** | `+0.0000` | **`0.0000`** |
| `casmi2017` | 164 | 25 / 4,317 | **0** | 0.0126 | **`+0.0000 [0.0, 0.0]` (`+0/-0`)** | `+0.0000` | **`0.0000`** |

### 4.2 Idea #51b (wired `VNG.propose_novel_formulas` + penalized `ppm_penalty` LLR gate, `> 400 Da`)

| Dataset (`noref` = `twins`) | `> 400 Da` N | Cond A Wired Triggers | Cond C Exact Formula Top-1 / Top-2 (`no_e180_mc65`) | Cond C Stage-1 Exact IK14 (Top-2 F) |
|---|---:|---:|---:|---:|
| `casmi2022_transfer` | 250 | **`0 / 250` (`0.00%`)** | **`124 / 250` (`49.60%`)** / **`124 / 250` (`49.60%`)** | **`48 / 250` (`19.20%`)** |
| `casmi2017` | 69 | **`0 / 69` (`0.00%`)** | **`45 / 69` (`65.22%`)** / **`45 / 69` (`65.22%`)** | **`29 / 69` (`42.03%`)** |

---

## Proposed `pipeline/docs/graveyard.jsonl` Entry (for Dropped Idea #52)

```json
{"id": "w9e-m-plus-cation-parity-03dec", "date": "2026-12-03", "track": "track2", "idea": "#52 [M]+ closed-shell cation parity", "verdict": "DROP", "reason": "0 [M]+ spectra across tier1_dev (N=2146), tier2 (N=3172), and dev04 (N=3389) because [M]+ is not in the 10 competition TEST_ADDUCTS; only 1/3389 (0.03%) permanent cation in dev04 (8/3172 in tier2), all acquired under non-[M]+ adducts ([M+H]+/[M+Na]+/[M-H]-). [M]+-specific rule recovers 0 molecules.", "record": "pipeline/results/track2_w9e_formula_reach/52_cation_parity_report.json", "branch": "exp-w9e-formula-reach-hygiene"}
```
