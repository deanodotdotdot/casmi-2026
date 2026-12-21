# W10-C2 Track 2 Idea #59: ISDB v5.0.0 1M PredictedParentIndex Grounding for Unmeasured COCONUT 2.0 Precursors (Phase-1 Flat-0.70 + Phase-2 Rank-TopK)

- **Final Verdict:** **DROP** (`0.0 CU` GPU, `0` CASMI reads, zero production files modified, zero ISDB child lookup):
  - **Phase 1 (Flat `modcos >= 0.70` Kill-Test on 21 `not_generated` timsTOF targets):** **`0 / 21` (`0.00%`)** survive at `modcos >= 0.70` (and `0 / 21` even at `modcos >= 0.60, mp >= 2`), although `4 / 21` (`19.0%`) hit **Rank #1–#2** at `modcos = 0.325–0.570`.
  - **Phase 2 (Rank-TopK Stage-1 across full `dev04` on `!promoted & n_admitted_live < 2` queries):** `top-2 vnp1 + top-1 mmp_edit` (`modcos >= 0.30, mp >= 4`, `FLARE v2` top-3 children) recovers only **`6` disjoint `np_0_4` hits** (`2` Enveda, `0` TIMS Bench, `4` Public NP) at **`214.8 : 1`** Stage-1 decoy:hit (`1,295` `np_0_4` / `3,848` `dev04` pairs). At `min_place = 4` (`1/4` MRR), the 100%-oracle zero-harm mathematical upper bound on `np_annotated` `ΔNet@25%` is **`+0.000365`** (`0.25 * 6 * 0.25 / 1,028`), **3.3× below** the `+0.0012` gate (even uncapped `14` raw hits at `340.6:1` decoy:hit cap at `+0.000851 < +0.0012`).
- **Branch:** `exp-w10c-isdb-predicted-parents`

---

## 1. Phase-1 Kill-Test: Flat `modcos` Cutoff on 21 `not_generated` timsTOF Targets (`killtest_21.json`)

Script: [`run_killtest_21.py`](run_killtest_21.py) | Record: [`killtest_21.json`](killtest_21.json) (`73.86s` CPU, `0.0 CU`, `casmi_files_read = 0`).

- **Pool:** `445,319` leak-free unmeasured COCONUT 2.0 structures (`in_coconut == True`, excluding `in_library`, `ref.keys`, `collect_banned_keys()`, and self-deletion), of which **`165,756` (`37.22%`)** have predicted spectra in `/home/dean/mass-spec/build/isdb_v5/`.
- **Oracle ISDB coverage:** `15 / 21` (`71.43%`) have a 1-step unmeasured COCONUT 2.0 parent; **`13 / 21` (`61.90%`)** have an ISDB-covered parent (`12 / 21` `vnp1`, `13 / 21` `vnp1 ∪ mmp_edit`).

| Mode | `mc >= 0.60, mp >= 2` | `mc >= 0.65, mp >= 2` | `mc >= 0.70, mp >= 2` | `mc >= 0.72, mp >= 2` | `mc >= 0.70, mp >= 5` | Mean / Median / Max Passing Parents (`mc70_mp5`) |
|---|---:|---:|---:|---:|---:|---|
| `vnp1_max_ce` | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | `0.48` / `0.0` / `5` |
| `vnp1_energy_matched` | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | `0.19` / `0.0` / `4` |
| `all_max_ce` (`vnp1+mmp`) | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | `7.14` / `0.0` / `110` |
| `all_energy_matched` (`vnp1+mmp`) | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | **0 / 21** | `3.33` / `0.0` / `41` |

- **Top-ranked oracle parents (`4 / 21` at Rank #1–#2):** `ev-17975d338f0ed4d9` (`#1 / 5,589`, `mc=0.5697, mp=23`), `ev-3622816c7de0e112` (`#1 / 165`, `mc=0.5040, mp=4`), `ev-cb06a61b40c49d88` (`#1 / 474`, `mc=0.3733, mp=44`), `ev-bd5acfebb60c7c15` (`#2 / 205`, `mc=0.3250, mp=8`).

---

## 2. Phase-2 Check: Rank-TopK Stage-1 Across Full `dev04` (`phase2_stage1_rank_topk.json`)

Script: [`run_phase2_stage1.py`](run_phase2_stage1.py) | Record: [`phase2_stage1_rank_topk.json`](phase2_stage1_rank_topk.json) (`545.35s` CPU, `0.0 CU`, `casmi_files_read = 0`).

- **Setup:** Strictly on `!promoted & n_admitted_live < 2` queries under `reach_v3_p12_hygiene` (`2,693` eligible `dev04` queries: `692` `np_0_4` Cond B, `1,858` `gnps` Cond B). Takes strictly rank-based `top-2 vnp1` + `top-1 mmp_edit` ISDB-covered unmeasured COCONUT parents (`modcos >= 0.30, mp >= 4`, strict self-deletion `del_map`, ZERO ISDB child lookup), deduplicates against `index.arrow` and `live` pools, and ranks generated children per query by FLARE v2 (`flare_v2_ema.pt`, `strip_stereo=False`).

| Config | `dev04` Pairs (A∪B) | `np_0_4` Cond B Pairs | `np_0_4` Disjoint Hits (`Enveda` / `TIMS` / `Public NP`) | `np_0_4` Stage-1 Decoy:Hit | `gnps` Disjoint Hits (`Pairs B`) | Max Oracle `np_annotated ΔNet@25%` (`min_place=4`, 0 harm) |
|---|---:|---:|---|---:|---|---:|
| **`vnp1_plus_mmp_nlive_lt2_k3`** | **3,848** | **1,295** | **6** (`2` / `0` / `4`) | **214.8 : 1** | 8 (`2,256`) | **`+0.000365`** (`< +0.0012`) |
| `vnp1_plus_mmp_nlive_lt2_k2` | 2,663 | 898 | 4 (`2` / `0` / `2`) | 223.5 : 1 | 6 (`1,561`) | `+0.000243` |
| `vnp1_only_nlive_lt2_k3` | 2,719 | 1,045 | 6 (`1` / `0` / `5`) | 173.2 : 1 | 6 (`1,438`) | `+0.000365` |
| `vnp1_only_nlive_lt2_k2` | 1,979 | 753 | 4 (`1` / `0` / `3`) | 187.2 : 1 | 5 (`1,055`) | `+0.000243` |
| `vnp1_only_nlive_0_k2` | 1,563 | 628 | 3 (`1` / `0` / `2`) | 208.3 : 1 | 5 (`896`) | `+0.000182` |
| `raw_uncapped_all` | 14,234 | 4,783 | 14 (`4` / `0` / `10`) | 340.6 : 1 | 14 (`8,381`) | `+0.000851` (`< +0.0012`) |

### Root Cause of DROP

1. **Mathematical ceiling below `+0.0012` gate:** Even with 100% oracle Stage-2 recall at `min_place = 4` and literally `0.0000` Condition A decoy harm, `6` disjoint `np_0_4` hits (`k=3`) cap `np_annotated ΔNet@25%` at **`+0.000365`** (`3.3×` below `+0.0012`), and even uncapped `14` raw hits (`14,234` pairs) cap at **`+0.000851`**.
2. **Severe decoy:hit ratio (`173:1` to `341:1`):** Because CFM-ID 4.4.7 vs timsTOF modified cosine sits at `0.30–0.57`, rank-top-K still fires on `85–90%` of eligible queries, generating `215` decoys per true disjoint hit on `np_0_4` and `281` decoys per hit on `gnps`. Stopped cleanly before wasting Stage-2 CPU/GPU scoring.

---

## Proposed `pipeline/docs/graveyard.jsonl` Entry

```json
{"id": "w10c-isdb-predicted-parents-04dec", "date": "2026-12-04", "track": "track2", "idea": "#59 ISDB v5.0.0 1M PredictedParentIndex Grounding for Unmeasured COCONUT 2.0 Precursors", "verdict": "DROP", "reason": "Phase-1 flat-cutoff kill-test: 0/21 (0.00%) survival at modcos>=0.70 (and 0/21 at >=0.60, mp>=2) on not_generated timsTOF targets despite 13/21 ISDB-covered parents (CFM-ID 4.4.7 vs timsTOF modcos peaks at 0.5697, though 4/21 reach Rank #1-#2). Phase-2 rank-topK Stage-1 across dev04 (!promoted & n_live<2, top-2 vnp1 + top-1 mmp_edit at modcos>=0.30, mp>=4, FLARE v2 top-3): yields only 6 disjoint np_0_4 hits (2 Enveda, 0 TIMS, 4 Public NP) across 1,295 Cond-B pairs (214.8:1 decoy:hit; 3,848 dev04 pairs; uncapped 14 hits at 340.6:1). At min_place=4, 100%-oracle zero-harm ceiling on np_annotated delta Net@25% is +0.000365 (uncapped +0.000851), strictly below +0.0012 gate. Stopped cleanly at 0.0 CU CPU (0 CASMI reads).", "record": "pipeline/results/track2_w10c_isdb_predicted_parents/phase2_stage1_rank_topk.json", "branch": "exp-w10c-isdb-predicted-parents"}
```
