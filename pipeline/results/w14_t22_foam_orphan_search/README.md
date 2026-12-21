# Wave 14-3 Task Card T22 (`E05`) — FOAM-Style Exact-Formula Orphan Search

**Final Verdict:** **`DROP`** (isolated `!promoted & n_live == 0` orphan fallback)
- **Phase 1 (`0 CU`):** **PASS (`GO_PHASE2`)** — `6.67%` (`1/15`) `dev_2_3` `n_live == 0` Top-10 recall (`>= 4.0%` gate) and `20.00%` (`12/60`) on `dev_2_3` `enveda_0_4 + timsbench` Class 3B Reach misses (`0` `T >= 0.72` congeners in COCONUT fragment table, blind Top-1 formula, `1.05 s/mol` CPU).
- **Phase 2 (`1,501` pairs scored on Colab L4/T4; `0` `sealed_1_3` reads, `0` CASMI reads, `0` `fold == -1` reads):** **DROP** — on `boardsim_ac dev_2_3` (`20 × 400`, `470` clusters), 5-fold cluster-disjoint nested OOF selects **`kmax = 0` (OFF) on 5/5 folds** (`+0.000000 [0.000000, +0.000000]` under both default and M6 joint weights; `H_top1 == 0.0000`) for both `n_live == 0` and `n_live <= 2`. `sealed_1_3` was NOT read.

---

## 1. Class-3B-Uncontaminated COCONUT 2.0 Fragment Table (`coconut_frag_table_c3b_dev23.json.gz`)

Built by `pipeline/formula_to_isomer/foam_orphan_gen.py` (`build_coconut_fragment_table(..., exclude_congener_smiles=dev23_primary_smiles, congener_tau=0.72)`):
- Strictly excluded `15,330` `collect_banned_keys()` (`579` `final_slice_t1.txt`, `5,806` `exclude_keys.txt`, `683` `exclude_alias_keys.txt`, `12,007` `dev04` truth keys; `casmi_files_read == 0`), skipping `7,401` banned COCONUT rows AND **`629` Morgan-2048 (`r=2`) `T >= 0.72` congeners** of the `1,869` unique `dev_2_3` (`folds 0..4` ONLY) target `primary_smiles`.
- Mined `58,329` leak-free COCONUT 2.0 natural products -> `12,533` `(sig, exact_subformula)` keys (`8,501` `1:S` + `4,032` `2:SS`), `43,878` fragments, **`420,951` bytes (`0.42 MB` << `15 MB` cap)**, SHA-256 `5765ed88654b5047ee5fd29a2948339ce9660a57ed7e5aaaf73542a1acb73ace`.

---

## 2. Phase 1 `0-CU` Kill-Test (`phase1_killtest.json`)

Strictly `dev_2_3` (`folds 0..4` ONLY), blind predicted Top-1 surviving formula, `100.00%` exact formula & exact RDBE across all `58,907` generated candidates, `strip_stereo = False`:

| Slice (`dev_2_3` `Class 3B`, blind Top-1 formula, `0` `T>=0.72` table congeners) | `N` | Full Pool (`IK14` = `CK`) | `Top-24` (`IK14` = `CK`) | `Top-10` (`IK14` = `CK`) | Mean Pool | Mean CPU Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dev23_c3b_nlive0` (`n_live == 0`, primary gate)** | **15** | **4 (26.67%)** | **1 (6.67%)** | **1 (6.67%)** | 373.3 | **1.05 s/mol** |
| `dev23_c3b_nlive0_enveda_tims` (`n_live == 0` Enveda+TIMS) | 4 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 300.0 | 1.17 s/mol |
| `dev23_c3b_nlive_le2` (`n_live <= 2`) | 44 | 10 (22.73%) | 3 (6.82%) | **2 (4.55%)** | 349.2 | 0.90 s/mol |
| **`dev23_c3b_enveda_tims_misses` (all `dev_2_3` Enveda+TIMS misses)** | **60** | **22 (36.67%)** | **12 (20.00%)** | **12 (20.00%)** | 377.8 | **1.04 s/mol** |
| **`dev23_c3b_all_evaluated_misses` (all evaluated Class 3B misses)** | **152** | **38 (25.00%)** | **20 (13.16%)** | **19 (12.50%)** | 377.3 | **0.94 s/mol** |

---

## 3. Phase 2 Stage-2 Colab Scoring & End-to-End Evaluation (`phase2_eval.json`, `phase2_lao_diag.json`)

### 3A. Sequential Colab Scoring Artifacts (`1,501` pairs total, all 3 VMs cleanly released)
- Balance before/after (`colab usage`, shared swarm account): `1,232.52 -> 1,229.88 CU` (total account delta `2.64 CU` across concurrent swarm runs; T22 ran sequentially on 1 slot: `enveda` on L4, `gnps` & `timsbench` on fallback T4).
- `build/foam_orphan/phase2_scores/enveda_natural_products/scores.parquet`: `530` rows, `55,234` bytes, SHA-256 `91dc7a3c7f339da9cb8b3e0c5248b7db10eff9a717097bed4f91bced5e28e445`.
- `build/foam_orphan/phase2_scores/gnps_timstof_stress/scores.parquet`: `910` rows, `85,918` bytes, SHA-256 `82df3d461c9c405679c1fa446d16ebadc1862b707d5e1c66dab32d95116dc559`.
- `build/foam_orphan/phase2_scores/timsbench_plant_standards/scores.parquet`: `61` rows, `14,740` bytes, SHA-256 `d3de55fbcd81359b2246c891d2cf8713a2ce34a68f9a4528dbb91ca090f96dda`.

### 3B. Within-Pool Stage-2 Ranking Quality (`sp_neural` + `W13-C1` vs Phase 1 PRM)
| Slice | Scored Mols | Top-10 Hits | Stage-2 Top-1 | Stage-2 Top-2 | Stage-2 Top-3 | `MRR@10 \| hit` (Stage-2) | `MRR@10 \| hit` (PRM only) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nlive0` (`n_live == 0`) | 14 | 1 | 0 | 0 | 0 | 0.2500 | 1.0000 |
| `nlive_le2` (`n_live <= 2`) | 40 | 2 | 1 | 1 | 1 | 0.6250 | 0.6250 |
| `enveda_tims_misses` (all `dev_2_3`) | 60 | 13 | **9** | **11** | **12** | **0.8077** | 0.7440 |
| `all_evaluated` (`dev_2_3` misses) | 151 | 20 | **14** | **16** | **18** | **0.8042** | 0.6963 |

### 3C. `boardsim_ac dev_2_3` (`20 × 400`, `470` clusters, baseline `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: default `0.425272`, M6 `0.489351`, `C3B = 0.013926`)
Strict isolated fallback (`!promoted`, `min_place = 4`, `tier1_prob = None`, `H_top1 == 0.0000`):
- **5-fold cluster-disjoint nested OOF (`nlive0`):** selects `kmax = 0` on **5/5 folds** -> default **`+0.000000 [0.000000, +0.000000]`**, M6 **`+0.000000 [0.000000, +0.000000]`**, `Class3B` **`+0.000000 [0.000000, +0.000000]`**, `H_top1 = 0`.
- **5-fold cluster-disjoint nested OOF (`nlive_le2`):** selects `kmax = 0` on **5/5 folds** -> default **`+0.000000 [0.000000, +0.000000]`**, M6 **`+0.000000 [0.000000, +0.000000]`**, `Class3B` **`+0.000000 [0.000000, +0.000000]`**, `H_top1 = 0`.
- **Fixed `nlive0_k1..k4`:** `18` slots routed, `0` improved, `1` harmed (rank >= 4 shift on an in-DB molecule), `C3B = +0.000000`, default `-0.000001` to `-0.000004`.
- **Why:** (1) Strict `n_live == 0` orphans are too rare under `reach_v4_shift_p59v2` (`15/1,175 = 1.28%` of `dev_2_3`), because `regio_swap` / `mmp_edit` / `vnp_1step` almost always emit `>= 3` decoys even when `k*` is missed (`median n_live = 14`); (2) on the single `n_live == 0` hit (`ev-ed4b998c9a262c5e`), Stage-2 `sp_neural` ranked it `#4` inside Top-10 (`0/15` rescued at `kmax <= 3`).

### 3D. Diagnostic Condition-B LAO (`phase2_lao_diag.json`, `min_place = 4`, `H_top1 == 0.0`)
- `dev23_c3b_nlive0` (`n=15`): `k1..k3` `0` rescued (`+0.000000`), `k4` `1` rescued (`+0.009524`).
- `dev23_c3b_enveda_tims_misses` (`n=60`, wider diagnostic beyond `n_live == 0`): `k1` `8/60` (`+0.033333`), `k2` `10/60` (`+0.040000`), `k3` `11/60` (`+0.042778`).
- `dev23_c3b_all_evaluated_misses` (`n=152`, wider diagnostic): `k1` `13/152` (`+0.021382`), `k2` `15/152` (`+0.024013`), `k3` `17/152` (`+0.026206`).

---

## 4. Proposed `graveyard.jsonl` Line (9 Keys)

```json
{"id": "w14-t22-foam-orphan-nlive0-05dec", "date": "2026-12-05", "track": "track2", "idea": "T22 / E05: 2-round FOAM-style exact-formula graph crossover & COCONUT fragment-swap search gated on !promoted & n_live == 0 orphans (min_place=4, tier1_prob=None)", "verdict": "DROP", "evidence": "Phase 1 0-CU kill-test (0 CASMI, 0 sealed_1_3, 0 T>=0.72 table congeners, blind Top-1 formula, 100% exact formula/RDBE across 58,907 cands) passed >=4% gate: dev_2_3 n_live==0 1/15 (6.67%), n_live<=2 2/44 (4.55%), enveda+tims C3B misses 12/60 (20.00%). Phase 2 Stage-2 Colab scoring of all 1,501 Top-10 pairs (enveda=530, gnps=910, timsbench=61): on boardsim_ac dev_2_3 (20x400, 470 clusters), 5-fold cluster-disjoint nested OOF selects kmax=0 (OFF) on 5/5 folds for both n_live==0 and n_live<=2 (+0.000000 [0.000000,+0.000000] default & M6, C3B +0.000000, H_top1=0; fixed nlive0_k1..k4 0 improved vs 1 harmed, -0.000001..-0.000004). sealed_1_3 not read (0 reads).", "why_failed": "Under shipped reach_v4_shift_p59v2, strict n_live==0 orphans are only 15/1,175 (1.28%) of dev_2_3 because regio/MMP/vnp_1step almost always emit >=3 decoys even on misses (median n_live=14), and the sole n_live==0 Top-10 hit ranked #4 under Stage-2 sp_neural (0/15 rescued at kmax<=3); meanwhile FOAM's genuine de novo rescues (13/60 Enveda+TIMS C3B misses, 9/13 Stage-2 Rank-1, +0.0428 LAO MRR@25 at k3) occur on queries with n_live > 2.", "rule": "Do not wire FOAM-style exact-formula search behind an n_live==0 or n_live<=2 orphan gate on top of reach_v4_shift_p59v2; if revisiting FOAM exact-formula crossover in a future wave, trigger it on weak-spectral-margin / low-parent-confidence Class 3B misses rather than n_live==0.", "ref": "pipeline/results/w14_t22_foam_orphan_search/README.md"}
```
