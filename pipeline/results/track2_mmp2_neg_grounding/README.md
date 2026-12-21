# Wave 6-D: Stage-1 `not_generated` Kill-Test — Negative-Mode / `[M+NH4]+` Parent Grounding (D1) & Leak-Free `maxCuts=2` COCONUT MMP Audit (D2)

**Branch:** `exp-w6d-mmp2-grounding` · **Track:** Track 2 · **Verdict:** **`DROP` (stopped cleanly at the `0-CU` Stage-1 kill-test)**  
**Compute:** `0 CU` (`0` GPU sessions) · **CASMI files read:** `0` · **Production code modified:** None (`virtual_np_grounded.py` and `mmp_edit_gen.py` are 100% bit-exact with `main`).

---

## 1. Kill-Test Decision Summary

The Stage-1 kill-test gate required D1, D2, or D1+D2 to rescue **`>= 3/18`** (`>= 16.7%`) of the `enveda_0_4 + timsbench` Condition B `not_generated` answers (or reach a Stage-1 `Net@25%` oracle ceiling **`>= +0.0015`** on `enveda_0_4` / `np_0_4` beyond what `#19` `track2_mmp_edit_v2` already tested).

Both arms cleanly tripped the stop rule:

- **Part D1 (Negative-mode, `[M+NH4]+` / `[M+CH2O2-H]-`, and alkali cross-adduct parent grounding):**
  - Rescued **`0 / 18`** `not_generated` misses on `enveda_0_4` and **`0 / 3`** on `timsbench` in BOTH `noref` and `twins` across all 4 variants (`D1a`, `D1b`, `D1ab`, `D1abc`).
  - Rescued only **`+6` net union (`+8` to `+10` disjoint)** on `public_natural_products` (`N = 844`), giving a `np_0_4` (`N = 1,029`) Stage-1 oracle ceiling of **`+0.00036`** (all at place 4) to **`+0.00073`** (all at place 2; realistic `~25%` shortlist/placement survival `~+0.00018`), far below `+0.0015`.
- **Part D2 (Leak-free `maxCuts=2` COCONUT 2.0 MMP transforms vs `#19` `track2_mmp_edit_v2`):**
  - **`0 / 21`** (`0/18` `enveda_0_4`, `0/3` `timsbench`) genuine `2cut_disubstituent`-only rescues from Top-5 Condition B seeds or `modcos >= 0.45` grounded reference parents.
  - All `6 / 18` `enveda_0_4` (`0 / 3` `timsbench`) genuine `2cut_linker` matches (`swap <= 12` heavy atoms) are synthetic drugs or `10–12` heavy-atom core rearrangements outside frequent COCONUT natural-product chemistry — `#19` (`track2_mmp_edit_v2`) already mined `6,000` leak-free COCONUT `maxCuts=2` linker swaps and read `+0.0003` (`INCONCLUSIVE`) on Reach v2 and `-0.00001` refit / `+0.00051` fallback on Reach v3 (`track2_reach_combined_eval`).

---

## 2. Part D1 — Negative-Mode & Cross-Adduct Parent Grounding Audit

Script: [`audit_d1_grounding.py`](audit_d1_grounding.py) · Record: [`d1_grounding_audit.json`](d1_grounding_audit.json)

All variants strictly enforce `hide_{mode}.parquet` and `excluded_parent_keys_by_mol = del_map` (Condition B answer hidden from both reference spectra and parent keys) across `is_dev04` (`enveda_0_4` `N=168`, `timsbench` `N=17`, `public_natural_products` `N=844`):

- **`D1a_expanded_same_pol`:** Bidirectional same-polarity cross-adduct map (`[M+H]+ <-> [M+NH4]+ / [M-H2O+H]+ / [M-2H2O+H]+`, `[M-H]- <-> [M+CH2O2-H]- / [M+Cl]- / [M+C2H4O2-H]- / [M-H2O-H]-`).
- **`D1b_adduct_strip`:** Adduct-aware precursor stripping (stripping `[M-H]-` in `[M+CH2O2-H]-`/`[M+C2H4O2-H]-`/`[M+Cl]-` and `[M+H]+` in `[M+NH4]+`).
- **`D1ab_same_pol_plus_strip`:** `D1a + D1b`.
- **`D1abc_plus_alkali_shift`:** `D1ab` plus `[M+Na]+ / [M+K]+ <-> [M+H]+` using precursor-shifted modified cosine (`qprec - rprec`).

| Dataset (`dev04`, right-formula misses outside `live`) | Mode | `baseline_current` | `D1a` (`+disjoint`) | `D1b` (`+disjoint`) | `D1ab` (`+disjoint`) | `D1abc` (`+disjoint`) |
|---|---|---:|---:|---:|---:|---:|
| **`enveda_natural_products`** (`31` missed `live`; `18` `not_generated`) | `noref` / `twins` | `7/31` | `7/31` (`+0`) | `7/31` (`+0`) | `7/31` (`+0`) | `7/31` (`+0`) |
| **`timsbench_plant_standards`** (`4` missed `live`; `3` `not_generated`) | `noref` / `twins` | `0/4` | `0/4` (`+0`) | `0/4` (`+0`) | `0/4` (`+0`) | `0/4` (`+0`) |
| **`public_natural_products`** (`291` missed `live`) | `noref` / `twins` | `56/291` | `62/291` (`+8`, net `+6`) | `56/291` (`+0`) | `62/291` (`+8`, net `+6`) | `62/291` (`+10`, net `+6`) |

### Root-Cause Oracle Proof (`oracle_18_diagnosis.json`)

Script: [`audit_18_oracle_and_d2.py`](audit_18_oracle_and_d2.py) · Record: [`oracle_18_diagnosis.json`](oracle_18_diagnosis.json)

Why did D1 rescue **`0 / 21`** (`0/18` Enveda + `0/3` TIMS Bench) despite `10 / 19` Enveda misses having no `[M+H]+` spectrum?

1. **`17 / 21` (`14/18` Enveda, `3/3` TIMS Bench) have ZERO non-hidden 1-step `VNG.CURATED_REACTIONS` reference parent in `RefParentIndex` under ANY adduct (positive or negative).**
2. On all **`4 / 21`** Enveda misses that DO have an oracle 1-step reference parent, existing exact/`COMPATIBLE_ADDUCTS` paths **already cover the adduct pair**:
   - `ev-95a99864c8e50194` (`C26H40O5`): `JGZRPRSJSQLFBO` (`hydrogenation_cc`, `[M-H2O+H]+` vs `[M+H]+`, `modcos = 0.4185`, missed by `top-16` parent cap).
   - `ev-b72668f097fc8f4d` (`C23H22O6`): `DTFARBHXORYQBF` (`dehydrogenation_cc`, `[M+CH2O2-H]-` vs `[M-H]-`, `modcos = 0.4145`, missed by `top-16` parent cap).
   - `ev-bd5acfebb60c7c15` (`C22H25NO8`): `BCXXBFMWUYYHIF` (`o_methylation`, `[M-H]-` vs `[M+CH2O2-H]-`, `modcos = 0.1703 < 0.25`).
   - `ev-d7c8273e4158e8ad` (`C22H30O5`): `XUXGTZICZNXXLF` (`o_deacetylation`, `[M+H]+` vs `[M+H]+`, `modcos = 0.5250`, missed by `top-16` parent cap).

---

## 3. Part D2 — Leak-Free `maxCuts=2` COCONUT 2.0 MMP Audit vs `#19`

Script: [`audit_d2_mmp2.py`](audit_d2_mmp2.py) · Record: [`d2_mmp2_audit.json`](d2_mmp2_audit.json)

- `#19` (`track2_mmp_edit_v2`) already mined `6,000` leak-free COCONUT `maxCuts=2` linker swaps (`max_middle_heavy=8`, `min_pair_count=2`, excluding all `7,655` banned keys) alongside `V2_CUT_PATTERN` 1-cut swaps and `14` ring edits, yielding only `1` Enveda / `0` TIMS Bench / `6` Public NP two-cut disjoint rescues and **`+0.0003` (`INCONCLUSIVE`) on Reach v2** / **`-0.00001` refit (`+0.00051` fallback) on Reach v3** (`track2_reach_combined_eval`).
- Checking genuine `maxCuts=2` **di-substituent swaps** (both R-groups changed on a shared `>= 50%` heavy-atom core, `<= 12` swapped heavy atoms) and **expanded linker swaps** (`<= 12` heavy atoms) from Top-5 Condition B seeds (`Mode A`) AND `modcos >= 0.45` grounded reference parents (`Mode B`):
  - **`enveda_0_4` (`18` `not_generated`):** `0 / 18` `2cut_disubstituent`-only; `6 / 18` `2cut_linker` (`ev-17975d338f0ed4d9` ramipril, `ev-3c3a91a4754ecd0d` tetramic acid core, `ev-752f78d56b41e420` actinonin, `ev-dcb003fd0133f1c9` ketorolac, `ev-deddec338e5c4adb` zotarolimus, `ev-e8d911a75e7b32d1` famotidine — 5 of 6 are synthetic drugs or `10–12`-heavy-atom core rearrangements absent from frequent COCONUT NP transforms).
  - **`timsbench` (`3` `not_generated`):** `0 / 3` (`0` seed 2-cut, `0` parent 2-cut).

---

## 4. Implications for Wave 7 (`#33` Pickaxe vs `#32` DiffMS)

This `0-CU` audit closes local 1-step adduct-grounding tweaks and 2-cut COCONUT MMP expansion:
- **`81%` (`17/21`)** of `enveda_0_4 + timsbench` `not_generated` misses have **no 1-step reference parent at all** and **`0/21`** are genuine 2-cut di-substituent MMPs.
- Remaining `not_generated` answers split into:
  1. **Multi-step biosynthetic / enzymatic pathways** (`2–3` steps from known natural-product seeds) -> prioritize **`#33` Pickaxe / MINE** enzymatic expansion.
  2. **Scaffold hops & non-NP / synthetic-analog cores** (e.g., ramipril, ketorolac, zotarolimus, famotidine, fused alkaloids) -> prioritize **`#32` scaffold-conditioned DiffMS**.

## 5. Files

- [`inspect_not_generated.py`](inspect_not_generated.py) → [`not_generated_profile.json`](not_generated_profile.json)
- [`audit_d1_grounding.py`](audit_d1_grounding.py) → [`d1_grounding_audit.json`](d1_grounding_audit.json)
- [`audit_18_oracle_and_d2.py`](audit_18_oracle_and_d2.py) → [`oracle_18_diagnosis.json`](oracle_18_diagnosis.json)
- [`audit_d2_mmp2.py`](audit_d2_mmp2.py) → [`d2_mmp2_audit.json`](d2_mmp2_audit.json)
- [`summary.json`](summary.json)
- Unit tests: [`pipeline/tests/test_mmp2_neg_grounding.py`](../../tests/test_mmp2_neg_grounding.py)
