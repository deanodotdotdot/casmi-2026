# W8-D: Alkali / Non-`[M+H]+` Combiner & Selective Routing (#48) + Crowded-Light Shortlist Expansion (#46)

- **Branch:** `exp-w8d-adduct-shortlist`
- **Track:** Track 1 / Track 3
- **Baseline:** `wave_d_s4_t1a` (and `wave_d_s4_t1a_v2` with `light_lib_cutoff=0.80`) on `build/dev04_cube`
- **Compute:** **0 Colab GPU CUs** (CPU-only, `<= 4` workers under `nice -n 10`, `OMP_NUM_THREADS=1`), **0 CASMI reads**
- **Verdict:** **DROP** on both **Idea #48** (`#48a` + `#48b`) and **Idea #46** (Phase 0 immediate kill gate). Production files (`spectral_combiner_v2.py`, `shortlist.py`) left untouched.

---

## 1. Idea #48a — Alkali (`[M+Na]+`/`[M+K]+`) `no_g2` ICEBERG Re-Scale & NL-Aligned `GLACIER v2` `[M+H]+` (**DROP**)

### Setup
- Audited all `38` `no_g2` backfill-only `dev04` molecules (`15` `public_np` `pos_na_k`, `1` `public_np` `neg_mh` `[M+Na]+,[M-H]-`, `22` `gnps_0_4` `pos_na_k`).
- Kept all `with_g2` molecules **100% bit-exact** (`max_abs_diff = 0.0`) and maintained **exact `0.0%` spectral-to-prior shrinkage** via correlation-aware variance renormalization (`Gate #5`, `weight >= 0`).
- Evaluated strict 5-fold OOF `w_bf in {0.0, 0.02, 0.05, 0.08, 0.12, 0.20, 0.3741}` (`part48a_wbf_sweep.json`) AND CPU-simulated `s3_arm3_v2.pt` `[M+H]+` spectra (`3,748` unique SMILES, `9,667` jobs) scored with precursor-neutral-loss alignment (`Δm = m_prec - m_frag`), direct `[M+H]+`, and 50/50 blend (`part48a_nl_glacier_results.json`).

### Standalone Shortlist MRR@25 on `38` `no_g2` Molecules
| Channel | All 38 `no_g2` | `np` (16) | `gnps` (22) |
|---|---:|---:|---:|
| `iceberg_hybrid` | `0.1052` | `0.1416` | `0.0787` |
| `ranker_ens4_z` | `0.1596` | `0.1401` | `0.1737` |
| `flare_v1` | `0.2086` | `0.1861` | `0.2250` |
| `flare_v2` | `0.1653` | `0.1786` | `0.1556` |
| `g2_nl_hybrid` (NL-aligned `[M+H]+`) | `0.0536` | `0.0754` | `0.0377` |
| `g2_direct_hybrid` (unshifted `[M+H]+`) | `0.0867` | `0.0875` | `0.0861` |
| `g2_nl_direct_50_50` | `0.1074` | `0.1253` | `0.0943` |

### `w_bf` Sweep & Strict 5-Fold OOF Results (`noref` MRR@25 vs `wave_d_s4_t1a`)
- `w_bf = 0.00` (drop ICEBERG): `all38 = -0.0192`, `pos_na_k(15) = +0.0063`, `np_0_4 = +0.0001`, `gnps_0_4 = -0.0004`, `dev_0_4 = -0.0002` (removing ICEBERG harms `gnps_0_4` `pos_na_k` molecules).
- Best oracle `w_bf = 0.12`: `all38 = +0.0083`, `pos_na_k(15) = +0.0049`, `np_0_4 = +0.0001`, `dev_0_4 = +0.0001`.
- **Strict 5-fold OOF `w_bf`:** `all38 = -0.0196`, `pos_na_k(15) = -0.0017`, `np_0_4 = -0.0000 [-0.0001, +0.0000]` (`+1/-2`), `enveda_0_4 = +0.0000 [0.0, 0.0]`, `timsbench = +0.0000 [0.0, 0.0]`, `np_cho = -0.0000 [-0.0001, +0.0001]`, `gnps_0_4 = -0.0003 [-0.0010, +0.0001]`, `dev_0_4 = -0.0002 [-0.0007, +0.0000]`, `dev_pubchem_only = +0.0001 [0.0, +0.0003]` -> Judge **INCONCLUSIVE / DROP**.
- **NL-aligned `GLACIER v2` `[M+H]+`:** `g2_nl_hybrid` degrades every tested blend (`all38 = -0.0133` to `-0.1083`, `pos_na_k(15) = -0.0292` to `-0.0802`, `np_0_4 = -0.0004` to `-0.0012`). Even oracle unshifted `g2_direct_hybrid` + ICEBERG (`w_bf=0.12, w_alt=0.20`) yields only `all38 = +0.0058`, `pos_na_k(15) = +0.0375`, `np_0_4 = +0.0005`, `dev_0_4 = +0.0001` (below the `+0.0010` `np_0_4` drop threshold).

---

## 2. Idea #48b — Selective Non-`[M+H]+` (`[M-H2O+H]+` / `[M+NH4]+`) `adduct_energy` Routing on `s3_arm3_v2.pt` (**DROP**)

### Setup
- On all `70` `pos_other` `dev04` molecules (`40` `np_0_4` + `30` `gnps_0_4`), identified the `63 / 70` molecules with `>= 1` `[M-H2O+H]+` or `[M+NH4]+` spectrum.
- Simulated `s3_arm3_v2.pt` natively in `adduct_energy` mode specifically on `[M-H2O+H]+` / `[M+NH4]+` spectra (`16,140` jobs across `11` settings, `5,869` unique SMILES + `800` neg SMILES for dual-mode molecules; `6,239` rows scored, `0` KeyErrors, `5,607` rows changed), keeping `[M+H]+` and negative spectra identical and `combiner_v2.json` locked with zero refit (`part48b_pos_other_judge.json`).

### Standalone & Full `judge.py cube --tier dev04` Results (`noref` MRR@25, 10,000-rep Paired Bootstrap)
- **Standalone GLACIER v2 MRR@25 on `pos_other`:** drops from `0.4481 -> 0.4201` (`-0.0280`) on `all70` and **`0.4218 -> 0.3666` (`-0.0552`)** on `np40` (`gnps30`: `0.4832 -> 0.4916`), because `s3_arm3_v2.pt` was trained on far fewer `[M+NH4]+`/`[M-H2O+H]+` spectra (`val` `cos_term` `0.438 / 0.553` vs `0.794` for `[M+H]+`).

| Slice | `n` | Base (`wave_d_s4_t1a`) | Variant (`#48b`) | Paired Diff | 95% CI | Better / Worse |
|---|---:|---:|---:|---:|---|---:|
| `pos_other` (`np_0_4`) | 40 | `0.7161` | `0.7180` | `+0.0019` | `[+0.0000, +0.0043]` | `+3 / -0` |
| `pos_other` (all `dev04`) | 70 | `0.7132` | `0.6993` | `-0.0139` | `[-0.0364, +0.0029]` | `+6 / -4` |
| `np_0_4` | 1029 | `0.7025` | `0.7025` | `+0.0001` | `[+0.0000, +0.0002]` | `+3 / -0` |
| `enveda_0_4` | 168 | `0.8353` | `0.8353` | `+0.0000` | `[+0.0000, +0.0000]` | `+0 / -0` |
| `timsbench` | 17 | `0.9118` | `0.9118` | `+0.0000` | `[+0.0000, +0.0000]` | `+0 / -0` |
| `public_np_0_4` | 844 | `0.6718` | `0.6719` | `+0.0001` | `[+0.0000, +0.0002]` | `+3 / -0` |
| `gnps_0_4` | 2341 | `0.6199` | `0.6194` | `-0.0004` | `[-0.0011, +0.0001]` | `+3 / -4` |
| `dev_0_4` | 3370 | `0.6451` | `0.6448` | `-0.0003` | `[-0.0008, +0.0001]` | `+6 / -4` |
| `np_cho` | 717 | `0.6322` | `0.6323` | `+0.0001` | `[+0.0000, +0.0002]` | `+3 / -0` |
| `np_na_k` | 127 | `0.6981` | `0.6983` | `+0.0001` | `[+0.0000, +0.0003]` | `+2 / -0` |
| `dev_pubchem_only` | 501 | `0.7009` | `0.7000` | `-0.0009` | `[-0.0030, +0.0002]` | `+1 / -2` |

- Under `wave_d_s4_t1a_v2` (`light_lib_cutoff=0.80`): identical **INCONCLUSIVE** (`np_0_4 +0.0001 [0.0, +0.0002]`, `enveda_0_4 +0.0000`).
- **Combined `#48a + #48b` OOF on `pos_na_k (15) + pos_other (40)`:** `+0.0009` slice MRR (`<< +0.015` drop threshold) and `np_0_4 = +0.0001` (`<< +0.0010` drop threshold) -> **DROP**.

---

## 3. Idea #46 — Selective Crowded-Light Shortlist Expansion (`K = 100 -> 250` on `<= 350 Da`, `>= 1,000` Index Isomers) (**DROP at Phase 0, 0 CU**)

### Phase 0 Audit (`idea46_phase0_audit.json`)
Using exact `n_formula_isomers` from `build/formula_to_isomer/index/{formula_keys,formula_starts}.npy` and exact `wave_d_s4_t1a` pre-shortlist order (`prior + a * formula_llr_fix3 + b * cos_ens4_zscore_mean`, `npflag_before_shortlist=True, npobt_before_shortlist=True`):

#### Primary Definition: `top1_formula_isomers >= 1,000` & `neutral_mass <= 350 Da`
| Slice | `n_slice` | `n_CL` | Ans `<= 100` | Ans `101..250` | `% 101..250` | Missing from Cube | Upper Bound `%` | Net-New Pairs (`101..250`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | 168 | 57 | **57** | **0** | **0.00%** | 0 | **0.00%** | 8,550 |
| `timsbench` | 17 | 10 | **10** | **0** | **0.00%** | 0 | **0.00%** | 1,500 |
| `public_np_0_4` | 844 | 296 | 292 | 3 | 1.01% | 1 | 1.35% | 44,400 |
| **`np_0_4`** | **1029** | **363** | **359** | **3** | **0.83%** | **1** | **1.10%** | **54,450** |
| `np_cho` | 717 | 231 | 228 | 3 | 1.30% | 0 | 1.30% | 34,650 |
| `gnps_0_4` | 2341 | 430 | 379 | 34 | 7.91% | 17 | 11.86% | 64,500 |
| `dev_0_4` | 3370 | 793 | 738 | 37 | 4.67% | 18 | 6.94% | 118,950 |
| `dev_pubchem_only` | 501 | 112 | 102 | 5 | 4.46% | 5 | 8.93% | 16,800 |

- Even under the looser `any_formula_isomers >= 1,000 & mass <= 350 Da` definition: `np_0_4` has only `4 / 427` (**`0.94% < 1.5%`**) at ranks `101..250`, and `enveda_0_4` (`0 / 64`, `0.00%`) and `timsbench` (`0 / 13`, `0.00%`) still have **0** answers at `101..250`.
- **Immediate kill gate triggered (`0.83% < 1.5%` on `np_0_4`, `0.00%` on `enveda_0_4` and `timsbench` making `+0.0020` `enveda_0_4` mathematically unreachable)** -> stopped at 0 CU, **DROP**.

---

## 4. Proposed `pipeline/docs/graveyard.jsonl` Entries

```json
{"id": "w8d-alkali-adduct-routing-03dec", "date": "2026-12-03", "track": "track1", "idea": "Idea #48: Alkali no_g2 ICEBERG re-scaling + NL-aligned GLACIER v2 [M+H]+ (#48a) and selective [M-H2O+H]+/[M+NH4]+ adduct_energy routing on s3_arm3_v2.pt (#48b) with 0% spectral shrinkage", "verdict": "DROP", "evidence": "0-CU CPU kill-test on dev04_cube vs wave_d_s4_t1a (with_g2 bit-exact, 0% shrinkage): #48a strict 5-fold OOF w_bf over 38 no_g2 mols read all38 -0.0196, np pos_na_k(15) -0.0017, np_0_4 -0.0000 [-0.0001,+0.0000], dev_0_4 -0.0002 [-0.0007,+0.0000] (dropping ICEBERG hurts gnps_0_4 by -0.0004); NL-aligned GLACIER v2 [M+H]+ degraded all38 by -0.0133 to -0.1083 (standalone MRR 0.0536 vs ICEBERG 0.1052). #48b native adduct_energy on 63/70 pos_other mols with [M-H2O+H]+/[M+NH4]+ degraded standalone GLACIER v2 np40 MRR 0.4218->0.3666 (-0.0552) and read judge INCONCLUSIVE: pos_other np40 +0.0019 [0.0,+0.0043], pos_other all70 -0.0139 [-0.0364,+0.0029], np_0_4 +0.0001 [0.0,+0.0002], enveda_0_4 +0.0000, timsbench +0.0000, dev_0_4 -0.0003 (identical under t1a_v2). Combined pos_na_k+pos_other OOF +0.0009 (<< +0.015 gate)", "why_failed": "ICEBERG backfill already helps gnps_0_4 alkali molecules so downweighting hurts OOF, alkali spectra do not align cleanly to [M+H]+ neutral losses, and s3_arm3_v2.pt [M+NH4]+/[M-H2O+H]+ adduct conditioning is under-trained relative to its [M+H]+ proxy", "rule": "Keep combiner_v2.json iceberg_backfill_scale and s3_arm3_v2.pt pos_mode='mh' untouched; do not re-scale no_g2 ICEBERG weights, apply NL-shifted [M+H]+ GLACIER to alkali adducts, or enable adduct_energy on s3_arm3_v2.pt", "ref": "pipeline/results/track13_w8d_adduct_shortlist/README.md"}
{"id": "w8d-crowded-light-shortlist-03dec", "date": "2026-12-03", "track": "track1", "idea": "Idea #46: Selective crowded-light shortlist expansion (K = 100 -> 250 on <= 350 Da formulas with >= 1,000 index isomers)", "verdict": "DROP", "evidence": "0-CU Phase 0 audit under exact wave_d_s4_t1a pre-shortlist order (prior + a*formula_llr_fix3 + b*cos_ens4_zscore_mean, npflag/npobt_before_shortlist=True) with exact index isomer counts: on top1_formula_isomers>=1000 & <=350 Da, only 3/363 (0.83%, UB 1.10% < 1.5% kill gate) crowded-light np_0_4 answers sit at ranks 101..250 (359/363 = 98.90% already <=100), with 0/57 (0.00%) on enveda_0_4 and 0/10 (0.00%) on timsbench (54,450 net-new np_0_4 pairs; 0.94% on np_0_4 under looser any_formula>=1000)", "why_failed": "ens4 zscore_mean + npflag/npobt_before_shortlist already captures 98.9% of crowded-light np_0_4 answers (100% of enveda_0_4 and timsbench) inside K=100, leaving zero reachable enveda_0_4 gain", "rule": "Keep K=100 shortlist on <=350 Da formulas; do not spend GPU or CPU scoring ranks 101..250 for crowded-light shortlist expansion", "ref": "pipeline/results/track13_w8d_adduct_shortlist/README.md"}
```
