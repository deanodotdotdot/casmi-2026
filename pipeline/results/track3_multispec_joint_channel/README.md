# Wave 7 Idea #35: Joint Multi-Channel (`ens4` + `FLARE v2`, `44.41%` Weight) Multi-Spectrum Alignment — CPU OOF Kill-Test & Oracle Audit

**Verdict:** **`DROP` (KILLED BEFORE GPU — NOT KEPT)** (`0.0 CU` GPU compute, **`0`** external CASMI files read).

- **Branch:** `exp-w7c-multispec`
- **Code & Tests (archived on `origin/exp-w7c-multispec @ b065e661`, not merged):** `pipeline/isomer_rank/multispec_joint_channel.py`, `pipeline/tests/test_multispec_joint_channel.py`
- **Scripts:** [`extract_per_spec.py`](extract_per_spec.py), [`run_kill_test_and_oracles.py`](run_kill_test_and_oracles.py)
- **Records:** [`kill_test_and_oracles_record.json`](kill_test_and_oracles_record.json), [`summary.json`](summary.json), [`judge_control_refused.json`](judge_control_refused.json), [`judge_T4_full_joint_lowl2_vs_t1a.json`](judge_T4_full_joint_lowl2_vs_t1a.json), [`judge_T4_full_joint_lowl2_vs_t1a_v2.json`](judge_T4_full_joint_lowl2_vs_t1a_v2.json), [`judge_oracle_joint_single.json`](judge_oracle_joint_single.json), [`judge_oracle_joint_polarity.json`](judge_oracle_joint_polarity.json), [`judge_oracle_indep_single.json`](judge_oracle_indep_single.json), [`judge_oracle_ranker_only.json`](judge_oracle_ranker_only.json), [`judge_oracle_flare_only.json`](judge_oracle_flare_only.json)

## 1. Per-Spectrum Extraction & Exact Zero-Control Parity (`0 CU`)

Extracted genuine per-spectrum `(cos_A_ema, cos_B_ema, cos_sim67, cos_final30B, flare_v2_score_fe)` matrices across all **`849`** `K >= 2` `dev04` shortlisted NP molecules (`84,698` candidate rows, `100%` of `np_0_4` multi-spectrum molecules; `K == 1` molecules are untouched / bit-exact):

| Dataset (`dev04`, `up_to_3_spectra`) | `K >= 2` Mols | Dual-Pol Mols | Shortlist Rows | `ens4` Parity `max\|diff\|` | `FLARE v2` Parity `max\|diff\|` | Standalone Joint Oracle `ΔMRR` |
|---|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` | `145` | `85` | `14,487` | `5.66e-7` | `7.15e-6` | `+0.1049` |
| `timsbench_plant_standards` | `15` | `3` | `1,500` | `4.46e-7` | `3.36e-6` | `+0.1065` |
| `public_natural_products` | `689` | `484` | `68,711` | `5.21e-7` | `6.10e-6` | `+0.0991` |

**Official `judge.py cube` zero control (`control_refused`):** exact **`+0.000000`** on every slice (`np_0_4`, `np_cho`, `enveda_0_4`, `timsbench`, `np_both_polarities`) in both `nolib` and `noref`.

## 2. Test 1 — Mandatory 5-Fold OOF CPU Kill-Test (`folds 0–4`, `w >= 0`, `0%` Train Shrinkage)

All 7 variants fit strictly on `np_0_4` (`fold != f`, never GNPS, never `external_check`, never CASMI), enforce non-negative simplex weights (`w >= 0`, `AGENTS.md` Gate #5), lock `0.0%` training-fold spectral-to-prior variance shrinkage (no per-query z-scoring, frozen database priors & `combiner_v2`), and update **both `ens4` (all 4 checkpoints) AND `FLARE v2` (`44.41%` combiner share)** simultaneously.

**Kill-test gate:** Kill before allocating any GPU if 5-fold OOF `enveda_0_4 nolib` `< +0.0040` (and Track 3 non-GPU gate does not pass).

| Variant (official `judge.py cube --tier dev04`) | Verdict | `nolib enveda_0_4` `[95% CI]` | `noref enveda_0_4` | `noref np_cho` `[95% CI]` | `noref np_0_4` | `noref timsbench` | `twins np_0_4` |
|---|---|---:|---:|---:|---:|---:|---:|
| `T1_lse_minmax` (`wmean/lse2/lse6/max/min`) | `INCONCLUSIVE` | `+0.0002 [0.0000, +0.0006]` | `+0.0002` | `-0.0008 [-0.0024, +0.0001]` | `-0.0004` | `+0.0000` | `-0.0002` |
| `T2_cross_pol_ce` (+ cross-pol & cross-CE) | `INCONCLUSIVE` | `-0.0001 [-0.0004, +0.0000]` | `-0.0001` | `-0.0008 [-0.0024, +0.0001]` | `-0.0004` | `+0.0000` | `-0.0002` |
| `T3_joint_bilinear` (`ens4 x FLARE v2` per-spec) | `INCONCLUSIVE` | `+0.0000 [0.0000, +0.0000]` | `+0.0000` | `+0.0000 [0.0000, +0.0000]` | `+0.0000` | `+0.0000` | `+0.0000` |
| `T4_full_joint` (all 13 features, `l2=0.05`) | `INCONCLUSIVE` | `+0.0002 [0.0000, +0.0006]` | `+0.0002` | `+0.0001 [-0.0004, +0.0007]` | `+0.0001` | `+0.0000` | `+0.0001` |
| **`T4_full_joint_lowl2` (best, `l2=0.005`)** | **`INCONCLUSIVE`** | **`+0.0005 [0.0000, +0.0015]`** | **`+0.0005`** | **`+0.0005 [-0.0001, +0.0013]`** | **`+0.0004`** | **`+0.0000`** | **`+0.0002`** |
| `T4_full_joint_nol2` (unregularized `l2=0.0`) | `INCONCLUSIVE` | `+0.0005 [0.0000, +0.0015]` | `+0.0005` | `+0.0003 [-0.0019, +0.0026]` | `+0.0001` | `+0.0000` | `+0.0001` |
| `T5_adduct_refit_joint` (6 adduct families) | `INCONCLUSIVE` | `-0.0031 [-0.0094, +0.0000]` | `-0.0031` | `-0.0005 [-0.0022, +0.0006]` | `-0.0008` | `+0.0000` | `-0.0003` |
| `T4_full_joint_lowl2` vs **`wave_d_s4_t1a_v2` proxy** (`light_lib_cutoff=0.80`) | `INCONCLUSIVE` | `+0.0005 [0.0000, +0.0015]` | `+0.0005` | `+0.0005 [-0.0001, +0.0013]` | `+0.0004` | `+0.0000` | `+0.0002` |

**Result:** **KILLED BEFORE GPU.** Best 5-fold OOF `enveda_0_4 nolib` is **`+0.0005`** (`8×` below the `+0.0040` kill-test threshold, and `np_cho` `+0.0005` is `20×` below the `+0.010` non-GPU Track 3 gate).

## 3. Test 2 — Joint `ens4 + FLARE v2` (`44.41%` Weight) Oracle Ceiling & Secondary 4-Weight Combiner Diagnostic

Official `judge.py cube --tier dev04 --modes noref,nolib --no-log` against locked `wave_d_s4_t1a`:

| Oracle (`--no-log`, per-molecule scale-matched) | Combiner Share | `noref np_cho` `[95% CI]` | `nolib np_cho` `[95% CI]` | `noref enveda_0_4` `[95% CI]` | `nolib enveda_0_4` `[95% CI]` | `timsbench` |
|---|---:|---:|---:|---:|---:|---:|
| `control_refused` (exact zero control) | `44.41%` | `+0.0000 [0.0000, 0.0000]` | `+0.0000 [0.0000, 0.0000]` | `+0.0000 [0.0000, 0.0000]` | `+0.0000 [0.0000, 0.0000]` | `+0.0000` |
| `oracle_ranker_only` (`#17` Phase 0 ref) | `20.15%` | `+0.0092 [+0.0046, +0.0141]` | `+0.0124 [+0.0070, +0.0182]` | `-0.0015 [-0.0089, +0.0035]` | `+0.0005 [-0.0084, +0.0094]` | `+0.0000` |
| `oracle_flare_only` | `24.26%` | `+0.0078 [+0.0028, +0.0135]` | `+0.0113 [+0.0055, +0.0177]` | `-0.0028 [-0.0089, +0.0006]` | `+0.0002 [-0.0087, +0.0091]` | `+0.0000` |
| **`oracle_joint_single` (same `s*` for both)** | **`44.41%`** | **`+0.0161 [+0.0100, +0.0227]`** | **`+0.0218 [+0.0141, +0.0300]`** | **`-0.0019 [-0.0089, +0.0030]`** | **`+0.0011 [-0.0078, +0.0099]`** | **`+0.0000`** |
| `oracle_joint_polarity` (better polarity for both) | `44.41%` | `+0.0110 [+0.0062, +0.0165]` | `+0.0138 [+0.0085, +0.0198]` | `+0.0003 [0.0000, +0.0007]` | `+0.0003 [0.0000, +0.0008]` | `+0.0000` |
| `oracle_indep_single` (independent `s*_R, s*_F`) | `44.41%` | `+0.0178 [+0.0113, +0.0249]` | `+0.0230 [+0.0154, +0.0309]` | `-0.0019 [-0.0089, +0.0030]` | `+0.0011 [-0.0078, +0.0099]` | `+0.0000` |

**Secondary Diagnostic (`swarm_coordinator_prompt.md` Section 4 — 5-fold OOF refit of ONLY the 4 `combiner_v2` spectral weights, `w >= 0`, `0%` shrinkage, frozen priors):**
- `shipped_channels`: mean weights `{ranker: 0.120, glacier: 0.342, flare_v1: 0.206, flare_v2: 0.332}` -> `nolib enveda_0_4 = -0.0064`, `np_cho = -0.0028`.
- `best_oof_T4_full_joint_lowl2`: mean weights `{ranker: 0.118, glacier: 0.342, flare_v1: 0.207, flare_v2: 0.333}` -> `nolib enveda_0_4 = -0.0061`, `np_cho = -0.0022`.
- `oracle_joint_single`: mean weights `{ranker: 0.214, glacier: 0.292, flare_v1: 0.041, flare_v2: 0.453}` (`ens4 + FLARE v2` boosted to `66.6%`) -> `nolib enveda_0_4 = -0.0057`, `np_cho = +0.0148` (still lower than locked `combiner_v2`'s `+0.0218`).

## 4. Scientific Conclusion & Proposed Graveyard Line

Even when controlling **44.41%** of `combiner_v2` (`ens4` + `FLARE v2` jointly), multi-spectrum pooling / spectrum selection has **virtually zero ceiling on Enveda NPs (`+0.0011 nolib`, `-0.0019 noref`) and TIMS Bench (`+0.0000`)** — even under an omniscient independent-channel label-using oracle — and its `np_cho noref` oracle ceiling (`+0.0161`) remains below the `+0.020` Track 3 gate. Refitting the 4 spectral weights out-of-fold hurts `enveda_0_4` (`-0.0057` to `-0.0064`). **Do NOT allocate GPU compute to Idea #35.**

Proposed graveyard line (for integrator):
```json
{"id": "multispec-joint-channel-03dec", "date": "2026-12-03", "track": "track3", "idea": "Idea #35: Joint multi-channel (ens4 + FLARE v2, 44.41% combiner_v2 share) multi-spectrum/adduct-interaction alignment", "verdict": "DEAD", "evidence": "0-CU CPU OOF kill-test across 849 K>=2 np_0_4 mols (exact <=5.66e-7 ens4 & <=7.15e-6 FLARE v2 parity; control_refused +0.000000): all 7 non-negative 0%-shrinkage OOF combiners return INCONCLUSIVE, best T4_full_joint_lowl2 enveda_0_4 nolib +0.0005 [0.0, +0.0015] (8x below +0.0040 gate), noref np_cho +0.0005 [-0.0001, +0.0013]. Joint 44.41% label-using best-single-spectrum oracle through locked stack reads enveda_0_4 nolib +0.0011 (noref -0.0019), timsbench +0.0000, np_cho noref +0.0161 [+0.0100, +0.0227] (nolib +0.0218); 4-weight OOF combiner refit hurts enveda_0_4 (-0.0057 to -0.0064). 0 CU, 0 CASMI reads", "why_failed": "Even at 44.41% combiner weight, GLACIER v2 (37.4%), FLARE v1 (18.2%), and frozen database priors already decide almost all Enveda and TIMS Bench rankings, while per-spectrum pooling/interaction features add no OOF signal over formate_equal weighted mean", "rule": "Do not spend GPU on multi-spectrum pooling or cross-adduct attention over ens4 + FLARE v2 (44.41% share): even an omniscient joint best-single-spectrum oracle moves enveda_0_4 nolib by only +0.0011 (noref -0.0019), timsbench by +0.0000, and np_cho noref by +0.0161 (< +0.020 Track 3 gate)", "ref": "pipeline/results/track3_multispec_joint_channel/README.md"}
```
