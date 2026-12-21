# Wave 14-2 Task Card T16: 4-Family Epistemic Disagreement & Guaranteed-Risk `SGR` Placement Gate (`#71` + `E04`)

**Verdict:** **`INCONCLUSIVE`** overall (Arm A `H_top1 == 0.0` is a clean **`DROP`**; Arm B Place-1-unlocked passes `dev04` `judge.py lao` `KEEP` but fails `boardsim_ac --split dev_2_3` CI > 0 and degrades OOF `Class 2B`). `0` CU, `0` CASMI reads, `0` `external_check` rows, `0` `boardsim_ac sealed_1_3` reads; default-OFF `SelectiveRiskTierGate` is bit-exact (`0.0` diff).

- **Step 1 Kill-Test (AUROC `>= 0.70` Gate) — PASS:** Zero-prior 4-family rank consensus (`{cos_ens4, glacier_v2, flare_v2, w13c1_h2}` computed strictly within `in_shortlist == True`) strongly separates `Class 2A + 2B` true known hits at Ranks 1–3 from `Class 3A + 3B` decoys on `boardsim_ac --split dev_2_3`: **`known_k_max_fam_rank` AUROC = `0.7887`** across all `dev_2_3` episodes (`0.7913` unique molecules, `0.7920` unpromoted-with-gen, `0.8269` `Class 2B` vs `Class 3`), beating every individual neural family (`ens4 0.7149`, `glacier_v2 0.7319`, `flare_v2 0.6336`, `w13c1_h2 0.7254`).
- **Arm A (Conservative `H_top1 == 0.0`, `allow_place1=False`, Tier 2–3) — `DROP`:** Strict 5-fold cluster-grouped nested OOF on `boardsim_ac --split dev_2_3` reads `+0.00057 [-0.00011, +0.00111]` (default) / `+0.00056 [-0.00006, +0.00116]` (`M6`) vs `W13-C1` (`Class 1 +0.00000`, `Class 2A +0.00000`, `Class 2B -0.00021`, `H_top1 = 0.0000`), and official `judge.py lao --tier dev04` returns **`DROP`** (`enveda_0_4 ΔNet@25% = -0.0022 [-0.0052, 0.0000]`, `np_annotated ΔNet@25% = -0.0014 [-0.0022, -0.0006]`) because closing Place 1 gives up `shipped_reach_v4`'s existing Place-1 rescues.
- **Arm B (Section 6.1 Place-1-Unlocked Joint Expected-Board-MRR, `allow_place1=True`, `promoted == True` protected) — `INCONCLUSIVE`:**
  - On `boardsim_ac --split dev_2_3` (`20 x 400`, `470` clusters), Arm B's harm-limited inner-fold selection (`d_c2a >= 0` & `d_c2b >= 0`) had **`0` feasible configurations in all 5 folds**, so selection fell back to unconstrained maximization (`9–14` incremental Class 2 harms/fold, `2` Top-1 harms/fold). Strict 5-fold nested OOF reads **`+0.00078 [-0.00120, +0.00197]`** (default) / **`+0.00093 [-0.00071, +0.00208]`** (`M6`) vs `W13-C1` (`+0.00054 [-0.00103, +0.00145]` / `+0.00060 [-0.00063, +0.00139]` vs `reach_v4_tier_cal`), with a **statistically significant negative OOF `Class 2B` delta (`-0.00187 [-0.00566, -0.00024]`)**.
  - On real Bruker `timsTOF` (`dev04` folds 0–4, `enveda_0_4 + timsbench`, `n=185`), modal Arm B (`r1=8.0, r23=5.0, tier1=0.65/0.5/mp1, tier2=0.55/1.0, tier3=0.45`) combines looser Place-1 thresholds (`0.96/2.5 -> 0.65/0.5`) with the 4-family consensus gate, passing official `judge.py lao --tier dev04` (**`KEEP`** in both `noref` and `twins`) and Section 6.1 joint expected MRR (`0.635 * dMRR_CondA + 0.365 * dMRR_CondB`): **`+0.02801 [+0.01937, +0.03767]`** vs `shipped_reach_v4` (`CondA +0.00000`, `CondB +0.07675`, `0` Enveda/TIMS Bench `H_top1` flips) and **`+0.01073 [+0.00214, +0.01957]`** vs `reach_v4_tier_cal` (`CondA +0.00000`, `CondB +0.02941`, `0` flips).
  - Because `boardsim_ac --split dev_2_3` 95% CIs cross `0.0` (limited by ~12–16% `live` Class 3 generation recall) and OOF `Class 2B` is significantly negative, **`boardsim_ac --split sealed_1_3` was NOT read** (`0` reads), and T16 is held as **`INCONCLUSIVE`**.

---

## 1. Step 1 Kill-Test: Zero-Prior 4-Family Shortlist Rank Consensus (`dev_2_3`)

From [step1_killtest_auroc.json](step1_killtest_auroc.json) (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, `20 x 400` `dev_2_3` boards, `casmi_files_read = 0`, 1-based descending ranks computed strictly over `in_shortlist == True`):

| Subset (`Class 2A+2B` hits vs `Class 3A+3B` decoys) | `n_pos` | `n_neg` | `known_k_max_fam_rank` | `known_k_fam_rank_iqr` | `gen_beats_known_k_n_fams` | `ens4` | `glacier_v2` | `flare_v2` | `w13c1_h2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_board_episodes_k123` | 2,195 | 9,120 | **0.7887** | 0.7762 | 0.6740 | 0.7149 | 0.7319 | 0.6336 | 0.7254 |
| `all_board_episodes_k1` | 1,558 | 3,040 | 0.7551 | **0.7583** | 0.6652 | 0.6841 | 0.6868 | 0.6141 | 0.7134 |
| `all_board_episodes_k2` | 440 | 3,040 | **0.7838** | 0.7502 | 0.6538 | 0.6957 | 0.6724 | 0.6052 | 0.7067 |
| `all_board_episodes_k3` | 197 | 3,040 | **0.8224** | 0.7950 | 0.6783 | 0.6983 | 0.7342 | 0.6331 | 0.7272 |
| `unpromoted_with_gen_k123` | 2,005 | 8,373 | **0.7920** | 0.7796 | 0.6789 | 0.7196 | 0.7445 | 0.6333 | 0.7286 |
| `c2b_only_vs_c3_k123` | 746 | 9,120 | **0.8269** | 0.8110 | 0.6552 | 0.7378 | 0.8016 | 0.6750 | 0.7618 |
| `unique_mols_k123` | 623 | 1,857 | **0.7913** | 0.7816 | 0.6757 | 0.7120 | 0.7474 | 0.6497 | 0.7311 |

---

## 2. Step 2 & 3: Strict 5-Fold Cluster-Grouped Nested OOF on `boardsim_ac --split dev_2_3`

From [step2_sgr_nested_oof_dev23.json](step2_sgr_nested_oof_dev23.json) (`8,000` episodes, `470` clusters, `n_boot = 2,000`, `casmi_files_read = 0`, `sealed_1_3` reads = `0`; `sp_slot_margin = 1.0` strictly preserved for Places 4–25):

- **Baselines (`dev_2_3`):**
  - `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: default `0.42527`, M6 `0.48985` (`C1 0.89542`, `C2A 0.75795`, `C2B 0.36424`, `C3A 0.01958`, `C3B 0.01393`, `t1_ov_2b = 0`, `t1_h_2b = 0`).
  - `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal`: default `0.42551`, M6 `0.49018` (`C1 0.89535`, `C2A 0.75757`, `C2B 0.36293`, `C3A 0.02119`, `C3B 0.01544`, `t1_ov_2b = 0`, `t1_h_2b = 0`).
- **Nested OOF Fold Choices & Selection Notes:**
  - **Arm A (`H_top1 == 0.0`, `allow_place1=False`):** `4/5` folds `A_r2=3.0_r3=3.0_t2=0.9/1.5_t3=0.7/None`; `1/5` fold `A_r2=30.0_r3=15.0_t2=0.65/1.0_t3=0.5/None` (`inner_inc_c2_harms = 0` on all 5 folds, `oof_top1_harms_c2 = 0`).
  - **Arm B (Place-1-Unlocked, `allow_place1=True`, `promoted == True` protected):** Harm-limited inner-fold selection (`d_c2a >= 0` & `d_c2b >= 0`) had **`0` feasible configurations in all 5 folds**, falling back to unconstrained maximization (`inner_inc_c2_harms` = `9, 14, 11, 9, 11` and `inner_top1_harms = 2` across folds 0–4): `3/5` folds `B_r1=8.0_r23=5.0_t1=0.65/0.5/mp1_t2=0.55/1.0_t3=0.45`; `1/5` fold `B_r1=8.0_r23=5.0_t1=0.55/0.5/mp1_t2=0.5/1.0_t3=0.4`; `1/5` fold `B_r1=12.0_r23=8.0_t1=0.5/0.0/mp0_t2=0.45/1.0_t3=0.35`.
  - **Descriptive-only note on Clopper-Pearson SGR bounds:** The logged `inner_sgr_ub` values (`0.000174`–`0.000212` for Arm A) are **descriptive only**, not formal risk guarantees, for three reasons: (1) 20-board sampling resamples each unique molecule ~3.5x, violating i.i.d. binomial trials; (2) `max_loss_per_harm = 1/6` underestimates a 2-slot displacement before Known Rank 2 (`1/2 - 1/4 = 1/4`); and (3) the bound did not govern selection (Arm A selected on `inner_inc_c2_harms == 0`, while Arm B fell back to unconstrained argmax in all 5 folds).

| Arm & Comparison (`dev_2_3` Nested OOF) | Default `dMRR` [95% CI] | `M6` `dMRR` [95% CI] | `Class1` | `Class2A` | `Class2B` | `Class3A` | `Class3B` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Arm A (`H_top1 == 0`) vs `W13-C1`** | `+0.00057 [-0.00011, +0.00111]` | `+0.00056 [-0.00006, +0.00116]` | `+0.00000` | `+0.00000` | `-0.00021` | `+0.00166` | `+0.00152` |
| **Arm A (`H_top1 == 0`) vs `tier_cal`** | `+0.00033 [-0.00041, +0.00090]` | `+0.00023 [-0.00043, +0.00066]` | `+0.00007` | `+0.00038` | `+0.00110` | `+0.00005` | `+0.00000` |
| **Arm B (P1-unlock) vs `W13-C1`** | `+0.00078 [-0.00120, +0.00197]` | `+0.00093 [-0.00071, +0.00208]` | `+0.00000` | `-0.00133` | `-0.00187` | `+0.00254` | `+0.00575` |
| **Arm B (P1-unlock) vs `tier_cal`** | `+0.00054 [-0.00103, +0.00145]` | `+0.00060 [-0.00063, +0.00139]` | `+0.00007` | `-0.00095` | `-0.00057` | `+0.00093` | `+0.00424` |

*(Exact 95% CIs on `Class1` vs `W13-C1`: `[+0.00000, +0.00000]`, vs `tier_cal`: `[+0.00001, +0.00018]`. Exact 95% CI on Arm B `Class2B` vs `W13-C1`: `[-0.00566, -0.00024]`. Full-grid diagnostic for modal Arm B `B_r1=8.0_r23=5.0_t1=0.65/0.5/mp1_t2=0.55/1.0_t3=0.45`: `d_def = +0.00182`, `d_m6 = +0.00180`, `d_c2a = -0.00076`, `d_c2b = -0.00042`, `top1_harms = 2`, `t1_h_2b = 0` vs `top1_harms = 6`, `t1_h_2b = 3` at `r1=5.0`.)*

---

## 3. Step 3: `dev04` LAO (`judge.py lao`) & Section 6.1 Bruker `timsTOF` Joint Expected MRR

From [step3_dev04_lao_eval.json](step3_dev04_lao_eval.json) and `judge_lao_*_dev04.json` (strictly folds `0..4`, `3,358` molecules, `0` `external_check` rows, `0` CASMI reads, strict 5-fold OOF `v1` specialist). Note that Arm B's gain vs `shipped_reach_v4` reflects the combined effect of looser Place-1 thresholds (`0.96/2.5 -> 0.65/0.5`, with direct Place-1 insertion enabled in `_apply_tier1_and_tail` when `selective_risk_gate.enabled=True`) together with the 4-family rank consensus gate (`r1=8.0, r23=5.0`):

| Config vs Baseline (`dev04`) | Mode | `enveda_0_4 + timsbench` (`n=185`) Joint `0.635*A + 0.365*B` [95% CI] | `CondA` | `CondB` | `enveda_0_4` `judge.py` `ΔNet@25%` [95% CI] | `np_annotated` `judge.py` `ΔNet@25%` [95% CI] | `H_top1` (`env+tims` / `np_ann`) | `judge.py lao` |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| **Arm A modal vs `shipped_reach_v4`** | `noref` | `-0.00296 [-0.00691, +0.00000]` | `+0.00000` | `-0.00811` | `-0.0022 [-0.0052, +0.0000]` | `-0.0014 [-0.0022, -0.0006]` | `0 / 0` | `DROP` |
| **Arm A modal vs `shipped_reach_v4`** | `twins` | `-0.00296 [-0.00691, +0.00000]` | `+0.00000` | `-0.00811` | `-0.0022 [-0.0052, +0.0000]` | `-0.0014 [-0.0022, -0.0006]` | `0 / 0` | `DROP` |
| **Arm B modal vs `shipped_reach_v4`** | `noref` | **`+0.02801 [+0.01937, +0.03767]`** | `+0.00000` | `+0.07675` | **`+0.0211 [+0.0146, +0.0284]`** | **`+0.0108 [+0.0083, +0.0132]`** | `0 / 1` | **`KEEP`** |
| **Arm B modal vs `shipped_reach_v4`** | `twins` | **`+0.02801 [+0.01937, +0.03767]`** | `+0.00000` | `+0.07675` | **`+0.0211 [+0.0146, +0.0284]`** | **`+0.0113 [+0.0090, +0.0136]`** | `0 / 0` | **`KEEP`** |
| **Arm B modal vs `reach_v4_tier_cal`** | `noref` | **`+0.01073 [+0.00214, +0.01957]`** | `+0.00000` | `+0.02941` | — | — | `0 / 1` | — |
| **Arm B modal vs `reach_v4_tier_cal`** | `twins` | **`+0.01073 [+0.00214, +0.01957]`** | `+0.00000` | `+0.02941` | — | — | `0 / 0` | — |

---

## 4. Proposed `graveyard.jsonl` Line (Arm A `H_top1 == 0.0` Place-1-Closed `DROP`)

For integrator archive of Arm A's clean `DROP` (do not append directly on this branch):

```json
{"id": "w14-t16-arm-a-place1-closed-05dec", "date": "2026-12-05", "track": "track2", "idea": "#71 / E04 / T16 Arm A: Close Place 1 (allow_place1=False, H_top1==0.0) with 4-family rank consensus protection on Places 2-3", "verdict": "DROP", "evidence": "0-CU dev04 LAO & boardsim_ac dev_2_3 (0 CASMI, 0 sealed_1_3): Step 1 4-family shortlist rank consensus passed (known_k_max_fam_rank AUROC 0.7887 dev_2_3 episodes / 0.8269 Class 2B vs Class 3), but Arm A (allow_place1=False, 4/5 folds r2=3/r3=3/t2=0.90/1.5/t3=0.70) returned judge.py lao DROP in both noref and twins (enveda_0_4 dNet@25% -0.0022 [-0.0052, +0.0000], np_annotated -0.0014 [-0.0022, -0.0006], enveda+timsbench joint -0.00296 [-0.00691, +0.00000]) and failed boardsim_ac dev_2_3 CI (+0.00057 [-0.00011, +0.00111] def / +0.00056 [-0.00006, +0.00116] M6 vs W13-C1, C2B -0.00021).", "why_failed": "Closing Place 1 unconditionally forfeits reach_v4's existing high-precision Place-1 rescues on real timsTOF natural products without delivering a CI-positive gain on boardsim_ac.", "rule": "Do not close Place 1 (allow_place1=False) on reach_v4 to enforce H_top1==0.0; evaluate 4-family rank consensus only with Place 1 unlocked (Arm B) once Class 3 generation recall rises.", "ref": "pipeline/results/w14_t16_selective_risk_tiers/README.md"}
```

---

## 5. Implementation, Provenance & Artifacts

- **Code:** Opt-in `SelectiveRiskTierGate`, `compute_shortlist_family_ranks`, `compute_known_rank_consensus`, `clopper_pearson_upper`, `sgr_mrr_loss_upper_bound`, and `sgr_passes_risk_bound` in [local_isomer_reranker.py](../../isomer_rank/local_isomer_reranker.py) (default `enabled=False` 100% bit-exact, zero database priors, zero `.joblib`/pickle, zero `pipeline.results` imports). When `selective_risk_gate.enabled=True` and `allow_place1=True`, `_apply_tier1_and_tail` inserts a qualifying `scored[0]` directly at Place 1 even if it was not already present in `merged` under `sp_slot_margin`. This shifts every existing row down one place, and the row at Place 25 drops off the list; the `sp_slot_margin` admission rule for Places 4–25 is unchanged.
- **Tests:** [test_w14_t16_selective_risk_tiers.py](../../tests/test_w14_t16_selective_risk_tiers.py) covering default-OFF bit-exactness, exact Clopper-Pearson SGR bounds, 4-family rank consensus on synthetic ties and missing channels, `H_top1 == 0` guard, and Place 1–3 consensus protection / `promoted=True` lock.
- **Scripts & JSONs:**
  - [step1_killtest_auroc.py](step1_killtest_auroc.py) -> [step1_killtest_auroc.json](step1_killtest_auroc.json)
  - [step2_sgr_nested_oof_dev23.py](step2_sgr_nested_oof_dev23.py) -> [step2_sgr_nested_oof_dev23.json](step2_sgr_nested_oof_dev23.json)
  - [step3_dev04_lao_eval.py](step3_dev04_lao_eval.py) -> [step3_dev04_lao_eval.json](step3_dev04_lao_eval.json) + `judge_lao_*_dev04.json`
