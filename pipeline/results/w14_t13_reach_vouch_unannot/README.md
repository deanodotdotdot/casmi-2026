# Wave 14-2 Task Card T13 — Reach Evidence Vouching for Unannotated In-DB Candidates (`#78`)

- **Branch:** `exp-w14-t13-reach-vouch-unannot`
- **Track:** Track 2 (`deep_reach_stage.py`)
- **Baseline:** `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`
- **Compute / Hygiene:** `0.0` CU (100% CPU; `0` extra GPU forward passes in the cached evaluation and Stage-2 neural scoring), `0` CASMI reads, `0` `external_check` rows, `0` `boardsim_ac sealed_1_3` reads (skipped because `dev04` / Section 6.1 gates did not pass), default-OFF (`reach_vouch_unannotated_shortlist=False`) bit-exact (`0.0` diff).
- **Verdict:** **`INCONCLUSIVE`** (determined directly by `eval_t13_boardsim.py` and `eval_t13_dev04.py`; no `judge.py` run).

## 1. Summary

We implemented opt-in Reach evidence vouching (`reach_vouch_unannotated_shortlist: bool = False`) in `pipeline/isomer_rank/deep_reach_stage.py`. When enabled on an unpromoted (`!promoted`) query, any Reach-generated structure matching an unannotated (`PubChem-only`, zero `ANNOTATION_FLAGS`) shortlisted database candidate at base Rank `>= 4` (with strict `cand_key != seed_key` self-seed exclusion) is retained as a `"vouched_db"` entry. It reuses the candidate's already-computed shortlist neural scores (yielding `0` extra GPU forward passes in the cached evaluation and skipping Stage-2 neural scoring in `deep_reach_stage.py`; note that in live pipeline execution, vouched keys still pass through Stage-1 prefiltering and `#36` shift feature attachment and compete for per-molecule generator/Stage-1 caps, an unmodeled limit of the cached evaluation), attaches `#36` shift features from read-only GLACIER v2 stores, scores through `LocalIsomerSpecialist`, promotes strictly upward without demotion, and deduplicates the lower copy across top-25 (`0` duplicate keys).

On `boardsim_ac` `dev_2_3` (`20 x 400`, `8,000` obs, `470` clusters; bit-exact parity `0.00e+00` vs `BAC.evaluate_board`), the conservative Place-2+ arm (`place2_locked`, `H_top1 == 0.000000` exact) is **strictly CI-positive** on `Class 2B` (`+0.008112 [+0.002922, +0.016535]` 5-fold nested OOF; `+0.009367` fixed) and under **both** default weights (`+0.001536 [+0.000555, +0.003324]`) and `M6` joint weights (`+0.000835 [+0.000223, +0.001859]`). Unlocking Place 1 (`place1_unlocked`, `vouch_tier1_prob` enabled per `#69`) harms `Class 2A` (`-0.006211 [-0.016213, -0.000125]` OOF) and makes overall OOF flat/negative (`+0.000027` default, `-0.000357` M6).

However, on `dev04` (`3,135` folds 0–4 molecules), the mechanism fails the `enveda_0_4 >= 0.0000` gate, the `condB_noref` (LAO) zero-harm check, and the `#69` Section 6.1 joint expected MRR gate (`0.635 * dMRR_CondA + 0.365 * dMRR_CondB > +0.002` on `enveda_0_4 + timsbench`). Because unmasked `enveda_0_4 + timsbench` (`n=183`) is `99.5%` annotated (`182/183`; the sole `pubchem_only` molecule is already Rank 2) and `condB_noref` has zero in-DB answers, unannotated DB vouching can only act as a decoy there (`-0.000143` on `enveda_0_4` CondA; `-0.004088` on `enveda_0_4` CondB under `place2_locked`, reduced 60x to `-0.000067` under `place2_tiered`). Per the sealed-split lock, `boardsim_ac sealed_1_3` was **not** read.

## 2. `boardsim_ac` `dev_2_3` 5-Fold Nested OOF (`boardsim_dev_2_3_oof.json`)

Parity check on board 0 vs `BAC.evaluate_board`: `max_abs_diff = 0.00e+00`. Zero duplicate keys (`n_dup_violations = 0`) across all 212 evaluated configs.

| Arm | Eval Mode | Default Overall (95% CI) | M6 Overall (95% CI) | Class 2B (95% CI) | Class 2A (95% CI) | Class 1 | Class 3A | Class 3B | `H_top1` |
|---|---|---|---|---|---|---|---|---|---|
| `place2_locked` (`H_top1==0`) | 5-fold OOF | **`+0.001536`** `[+0.000555, +0.003324]` | **`+0.000835`** `[+0.000223, +0.001859]` | **`+0.008112`** `[+0.002922, +0.016535]` | `-0.000245` `[-0.000568, +0.000000]` | `-0.000149` | `-0.000002` | `-0.000014` | `0.000000` |
| `place2_locked` (`p=0.12, m=0.0, pg=True`) | Fixed winner | `+0.001787` | `+0.000979` | `+0.009367` | `-0.000245` | `-0.000149` | `-0.000002` | `-0.000014` | `0.000000` |
| `place1_unlocked` (`vouch_tier1_prob`) | 5-fold OOF | `+0.000027` `[-0.002546, +0.002173]` | `-0.000357` `[-0.002197, +0.001168]` | `+0.007127` `[+0.001349, +0.015256]` | `-0.006211` `[-0.016213, -0.000125]` | `-0.000149` | `-0.000002` | `-0.000014` | `>0` |
| `place1_unlocked` (`t1_p=0.12, t1_m=2.0`) | Fixed best | `+0.001800` | `+0.000862` | `+0.011929` | `-0.002518` | `-0.000149` | `-0.000002` | `-0.000014` | `0.000750` |

## 3. `dev04` Evaluation (`dev04_full_results.json`, Folds 0–4, `N=3,135`)

| Arm | Mode | `enveda_0_4` (`n=166`) | `timsbench` (`n=17`) | `np_0_4` (`n=828`) | `gnps_0_4` (`n=2,124`) | `dev_0_4` (`n=3,135`) | `dev_pubchem_only` (`n=467`) | Sec 6.1 Joint `enveda+tims` (`n=183`) |
|---|---|---|---|---|---|---|---|---|
| `place2_locked` | `condA_noref` | `-0.000143` (`+0/-1`) | `+0.000000` | `-0.001221` (`+0/-12`) | `+0.000604` (`+9/-14`) | `+0.000079` (`+9/-27`) | `+0.001687` (`+4/-1`) | — |
| `place2_locked` | `condA_twins` *(Enveda + TIMS Bench only)* | `-0.000143` (`+0/-1`) | `+0.000000` | `N/A (no twins vouch pool)` | `N/A (no twins vouch pool)` | `-0.000008` (`+0/-1`, Enveda+TIMS only) | `N/A (no twins vouch pool)` | — |
| `place2_locked` | `condB_noref` (LAO) | `-0.004088` (`+0/-10`) | `+0.000000` | `-0.001324` (`+0/-27`) | `-0.000476` (`+0/-22`) | `-0.000888` (`+0/-59`) | `-0.000009` (`+0/-1`) | **`-0.001436`** `[-0.002537, -0.000548]` |
| `place2_tiered` | `condA_noref` | `-0.000143` (`+0/-1`) | `+0.000000` | `-0.000448` (`+0/-6`) | `+0.000300` (`+4/-4`) | `+0.000077` (`+4/-11`) | `+0.000958` (`+1/-0`) | — |
| `place2_tiered` | `condB_noref` (LAO) | `-0.000067` (`+0/-1`) | `+0.000000` | `-0.000246` (`+0/-7`) | `-0.000082` (`+0/-5`) | `-0.000124` (`+0/-13`) | `-0.000009` (`+0/-1`) | **`-0.000105`** `[-0.000292, +0.000000]` |
| `place1_unlocked` | `condA_noref` | `-0.000143` (`+0/-1`) | `+0.000000` | `-0.001221` (`+0/-12`) | `+0.000055` (`+9/-16`) | `-0.000293` (`+9/-29`) | `+0.001687` (`+4/-1`) | — |
| `place1_unlocked` | `condB_noref` (LAO) | `-0.004088` (`+0/-10`) | `+0.000000` | `-0.001324` (`+0/-27`) | `-0.000554` (`+0/-23`) | `-0.000941` (`+0/-60`) | `-0.000366` (`+0/-2`) | **`-0.001436`** `[-0.002537, -0.000548]` |

## 4. Key Takeaways & Re-open Condition

1. **Class 2B lift is real and large (`+0.0081` OOF / `+0.0094` fixed on `boardsim_ac dev_2_3`, `+0.0017` on `dev_pubchem_only`)** with `0` extra GPU forward passes in the cached evaluation and `H_top1 == 0.000000` exact when Place 1 is locked (`vouch_tier1_prob=None`) and restricted to parent-grounded Reach sources (`parent_grounded_only=True`). Note that in live pipeline execution, vouched DB keys still pass through Stage-1 prefiltering (`prefilter_wide_stage1`) and `#36` shift feature attachment and compete for per-molecule generator/Stage-1 caps (an unmodeled limit of the cached evaluation).
2. **Unlocking Place 1 (`vouch_tier1_prob`) is strictly dominated by Place-2+ locking:** overriding an annotated COCONUT Rank-1 hit with a vouched unannotated isomer costs `-0.006211` on `Class 2A` OOF, wiping out the `Class 2B` gain.
3. **Why `INCONCLUSIVE` (from `eval_t13_boardsim.py` and `eval_t13_dev04.py`; no `judge.py` run):** Overall `boardsim_ac` lift (`+0.0015` default / `+0.0008` M6) is below the `+0.003` target, `enveda_0_4` CondA drops `-0.000143` (`+0/-1`), and `condB_noref` (LAO) drops `-0.004088` (`place2_locked`) / `-0.000067` (`place2_tiered`) because inserting a vouched DB decoy at Place 2–4 pushes already-admitted `is_generated` novel Reach answers down by one rank. This result applies strictly to fixed-margin insertion (`admit_vouched_db_candidates`) and does **not** close calibrated/Bayesian joint vouching (`T35`). Re-open fixed-margin insertion only if live LB probe `SUB1` confirms a high hidden-board `Class 2B` share (`>= 20%`) AND `vouched_db` is gated strictly behind `place2_tiered` (or only on queries where `is_generated` novel Reach admitted 0 candidates).

## 5. Proposed `graveyard.jsonl` Line (9 Keys)

```json
{"id": "w14-t13-reach-vouch-unannot-05dec", "date": "2026-12-05", "track": "track2", "idea": "#78 / T13: Let Reach evidence vouch for unannotated (PubChem-only) shortlisted DB candidates at base Rank >= 4 on !promoted queries", "verdict": "INCONCLUSIVE", "evidence": "0-CU 5-fold nested OOF via eval_t13_boardsim.py on boardsim_ac dev_2_3 (470 clusters, 0 CASMI/sealed_1_3 reads, parity 0.0) and eval_t13_dev04.py on dev04 (no judge.py run) vs wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1: place2_locked (H_top1=0.0, parent_grounded_only=True) gains Class2B +0.008112 [+0.002922, +0.016535], default +0.001536 [+0.000555, +0.003324], M6 +0.000835 [+0.000223, +0.001859], C2A -0.000245, C3A -0.000002, C3B -0.000014; place1_unlocked hurts C2A -0.006211 [-0.016213, -0.000125] (default +0.000027, M6 -0.000357). On dev04 (N=3,135 folds 0-4): dev_pubchem_only +0.001687 (+4/-1), but enveda_0_4 CondA -0.000143 (+0/-1), np_0_4 CondA -0.001221 (+0/-12), enveda_0_4 CondB LAO -0.004088 (+0/-10; -0.000067 under place2_tiered), Section 6.1 joint enveda+tims -0.001436 [-0.002537, -0.000548] (-0.000105 under place2_tiered).", "why_failed": "Overall boardsim_ac lift (+0.0008 M6 / +0.0015 default) is below +0.003, unlocking Place 1 hurts Class 2A by -0.0062, and fixed-margin insertion of vouched unannotated DB decoys above Rank 4 pushes already-admitted novel Reach answers down on CondB LAO (-0.0041 Enveda) and annotated NP answers down on np_0_4 (-0.0012).", "rule": "Do not enable fixed-margin insertion (admit_vouched_db_candidates) by default or unlock Place 1 for vouched DB rows; only revisit fixed-margin insertion with tiered margins (min_place>=4, slot_margin>=1.0) and zero-novel-admitted gating if SUB1 confirms hidden Class 2B share >= 20%. This does not close calibrated/Bayesian joint vouching (T35).", "ref": "pipeline/results/w14_t13_reach_vouch_unannot/README.md"}
```

## 6. Files Committed

- `pipeline/isomer_rank/deep_reach_stage.py`: opt-in `reach_vouch_unannotated_shortlist: bool = False`, `_filter_self_seed_rows`, `_extract_vouch_eligible_shortlist_by_mol`, `admit_vouched_db_candidates` (default-False bit-exact).
- `pipeline/tests/test_w14_t13_reach_vouch_unannot.py`: 8 unit tests (default-False bit-exactness, Place-1 lock, opt-in Tier-1 unlock on `!promoted` parent-grounded only, exact top-25 deduplication, `cand_key != seed_key` self-seed guard, annotated DB exclusion, never-demote).
- `pipeline/results/w14_t13_reach_vouch_unannot/`: `generate_vouch_pools.py`, `eval_t13_boardsim.py`, `eval_t13_dev04.py`, `locked_arms.json`, `boardsim_dev_2_3_oof.json`, `dev04_full_results.json`, `README.md`, `summary.json`.
