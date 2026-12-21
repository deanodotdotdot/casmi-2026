# Wave 6 W6-B + Idea #31: Adaptive `kmax`, Multi-Family Convergence Margin Discount, and SMARTS NLC (`track2_adaptive_kmax_nlc`)

**Verdict: `DROP` (all parts B1, B2, B3, and combined B4).**

Zero GPU compute units (`0 CU`), zero CASMI files read. Evaluated strictly on the read-only `dev04` `live` Stage-2 score cache (`/home/dean/mass-spec/build/track2_reach_v2/score_cache/`, `145,377` scored pairs) using leak-free 5-fold nested out-of-fold (OOF) selection (`inner OOF` models behind fold `f`'s choice never saw fold `f`; `assert_no_selection_leak` verified) against the exact Reach v3 baseline (`reach_v3_base` = `live_v1_nested_t3t2`, merged at `0ab94ddd`).

## Hypothesis

On top of Reach v3 tiered placement (`live_v1_nested_t3t2`), test three mechanisms individually and combined:
- **Part B1 (Adaptive `kmax`):** Suppress generated candidates (`kmax=0`) on library-promoted or strong known-leader queries (`max_known_sp > tau_strong`), and expand `kmax` to `3–4` strictly on weak unpromoted queries (`!promoted & max_known_sp <= tau_weak`) to rescue Condition B answers sitting in `in_shortlist_not_in_25`, while maintaining dataset-wide `mean_gen <= 2.0` and `H_top1 == 0.0000`.
- **Part B2 (Multi-parent / multi-family convergence margin discount, `VT x Analog`):** Discount `slot_margin` (and optionally tier margins, floored at `0.0` so `sp_plus_f > known_sp` is still strictly required) strictly when a candidate has independent family convergence (`n_fam >= 2` or `3` across `{vnp, regio, glyco, mmp}`, or `n_parent_fam >= 2` or `3` across `{vnp, glyco_parent, mmp_parent}`). Never opens place 1.
- **Part B3 (Idea #31 SMARTS diagnostic sugar/acyl neutral-loss consistency `NLC` + convergence features in `LocalIsomerSpecialist`):** Keep all 42 `FEATURE_SCHEMA_V1` columns intact (no sparse source un-aliasing) and append 5 features (`schema="v1_nlc"`): `n_fam`, `n_parent_fam`, `nlc_matched_intensity`, `nlc_n_matched` (all `monotone_cst = +1`, Gate #5), and `nlc_missing_labile` (`0`), checking `162.0528` hexose, `146.0579` deoxyhexose, `132.0423` pentose, `176.0321` glucuronide, `162.0317` caffeoyl, and `146.0368` coumaroyl Da against `dev04` `up_to_3_spectra.parquet` query MS2 peaks (`±0.015 Da`) and RDKit SMARTS.
- **Part B4 (Combined stack):** Stack any part clearing `>= +0.0010` `np_annotated` nested OOF `ΔNet@25%` with zero `dirs DROP` and `H_top1 == 0.0000` (and also measure full B1+B2 and B1+B2+B3 interactions).

## Root-Cause Diagnostics (Before Nested OOF)

1. **Condition B miss anatomy under Reach v3 (`live` pool, OOF `v1`):**
   - `enveda_0_4` (`135` in pool, `110` in top 25, `25` missed): only **`1/25`** is blocked by `kmax=2` (rank 3–4, `p >= 0.16`), while **`12/25`** are already rank 1–2 in `specialist_prob` with `p < 0.16`, `2/25` fail `min_sp_minus_maxk < -3.0`, `1/25` fails placement margin, and `9/25` are rank `>= 5`.
   - `np_annotated` (`679` in pool, `480` in top 25, `199` missed): only **`3/199`** are blocked by `kmax=2` (`p >= 0.16`; `8/199` at `0.08 <= p < 0.16`), while **`84/199`** are already rank 1–2 with `p < 0.16`, `30/199` fail `sp - maxk < -3.0`, `6/199` fail placement margin, and `68/199` are rank `>= 5`.
2. **Multi-family convergence precision (`np_annotated` Cond B):** `n_fam == 1`: `1.00%` (`239/23,802`), `n_fam == 2`: `20.14%` (`233/1,157`), `n_fam == 3`: `75.55%` (`173/229`), `n_fam == 4`: `91.89%` (`34/37`); `n_parent_fam == 2`: `34.93%` (`234/670`), `n_parent_fam == 3`: `96.55%` (`28/29`).
3. **SMARTS NLC signal (`enveda_0_4` Cond B):** `1,271/4,339` rows (`42/137` answers) have `>= 1` observed diagnostic sugar/acyl loss in the query MS2; SMARTS-matched candidates show `3.97%` (`16/403`) vs `3.00%` (`26/868`) precision, but OOF `v1_nlc` specialist AP is completely flat vs `v1` (`0.7253` vs `0.7253`; AUROC `0.9630` vs `0.9632`) because the neural spectral channels (`GLACIER v2`, `FLARE v1/v2`, `ens4`) and `n_src`/`multi_src`/`log1p_n_routes` already capture this signal.

## Strict 5-Fold Nested OOF Results vs Reach v3 (`reach_v3_base` = `live_v1_nested_t3t2`)

All numbers from [`ablation_report.json`](ablation_report.json) (`run_ablation.py`, 10,000-replicate paired bootstrap, `seed=2026`). `H_top1 == 0.0000` and `place_1 == 0` on every variant, slice, and mode; `dev_0_4 mean_gen_in_top25 <= 0.353` (well under `2.0`).

| Variant (`noref`) | `np_annotated` Net@25% (`Δ` [95% CI], `b/w`) | `enveda_0_4` `ΔNet@25%` [95% CI] | `timsbench` `Δ` | `np_cho` `Δ` | `dev_pubchem_only` `Δ` (`dH`) | `judge lao` (`noref`/`twins`) | `judge dirs` (Cond A) |
|---|---:|---:|---:|---:|---:|---|---|
| **`reach_v3_base`** (baseline) | `+0.0289` (`+0.0000`) | `+0.0000` (`+0.0413`) | `+0.0000` (`+0.0281`) | `+0.0000` (`+0.0264`) | `+0.0000` (`+0.0075`) | `KEEP` / `KEEP` | `INCONCLUSIVE` (`-0.0005`) |
| **B1 `b1_adaptive_kmax`** | `+0.0289` (`-0.0000 [-0.0000, +0.0000]`, `0/2`) | `+0.0000 [0.0000, 0.0000]` | `+0.0000` | `-0.0000` | `+0.0001` (`+0.0000`) | `KEEP` / `KEEP` | `INCONCLUSIVE` (`-0.0005`) |
| **B2 `b2_conv_discount`** | `+0.0291` (`+0.0002 [-0.0000, +0.0005]`, `8/2`) | `+0.0010 [+0.0001, +0.0021]` | `+0.0000` | `+0.0002` | `+0.0000` (`+0.0000`) | `KEEP` / `KEEP` | **`DROP`** (`np_0_4 -0.0006`) |
| **B3 `b3_nlc_fixed_pol`** | `+0.0291` (`+0.0001 [-0.0001, +0.0004]`, `7/4`) | `-0.0003 [-0.0011, +0.0002]` | `+0.0000` | `+0.0001` | `+0.0000` (`+0.0000`) | `KEEP` / `KEEP` | `INCONCLUSIVE` (`-0.0005`) |
| **B3 `b3_nlc_nested`** | `+0.0291` (`+0.0001 [-0.0001, +0.0004]`, `7/4`) | `-0.0003 [-0.0011, +0.0002]` | `+0.0000` | `+0.0001` | `+0.0000` (`+0.0000`) | `KEEP` / `KEEP` | `INCONCLUSIVE` (`-0.0005`) |
| **B4 `b4_b1_b2_v1`** | `+0.0291` (`+0.0002 [-0.0000, +0.0005]`, `8/4`) | `+0.0010 [+0.0001, +0.0021]` | `+0.0000` | `+0.0002` | `+0.0001` (`+0.0000`) | `KEEP` / `KEEP` | **`DROP`** (`np_0_4 -0.0006`) |
| **B4 `b4_b1_b2_b3_nlc`** | `+0.0293` (`+0.0004 [+0.0000, +0.0007]`, `15/8`) | `+0.0006 [-0.0005, +0.0019]` | `+0.0000` | `+0.0003` | `+0.0001` (`+0.0000`) | `KEEP` / `KEEP` | **`DROP`** (`np_0_4 -0.0006`) |

`twins` paired differences match `noref` closely (`b1_adaptive_kmax`: `np_annotated -0.0000`; `b2_conv_discount`: `+0.0003 [+0.0001, +0.0006]`; `b3_nlc_nested`: `+0.0002 [-0.0000, +0.0004]`, `enveda_0_4 -0.0002`; `b4_b1_b2_b3_nlc`: `+0.0005 [+0.0002, +0.0008]`).

## Why Dropped

1. **B1 (`-0.0000`):** Fixed `kmax=2` is not the bottleneck (`1/25` Enveda and `3/199` `np_annotated` missed answers sit at specialist rank 3–4 with `p >= 0.16`; `12/25` and `84/199` are already rank 1–2 below `0.16`).
2. **B2 (`+0.0002`, `dirs DROP`):** Discounting placement margin on converged candidates moves `np_annotated` by only `+0.0002` (5× below `+0.0010`) while pushing Condition A `np_0_4` harm across the `-0.0005` `judge.py dirs` threshold (`-0.0006 [-0.0010, -0.0003]`).
3. **B3 (`+0.0001`, Enveda `-0.0003`):** Adding SMARTS sugar/acyl NLC + `n_fam`/`n_parent_fam` (`schema="v1_nlc"`, monotone `+1`) leaves OOF AP unchanged (`0.7253` vs `0.7253`), hurts `enveda_0_4` (`-0.0003`), and is 10× below `+0.0010`.
4. **B4 (`+0.0004`, `dirs DROP`):** Even combining all three falls short of `+0.0010` and triggers `judge.py dirs DROP`. No production specialist was exported and no `main` code change is proposed.

## Files in This Record

- [`run_ablation.py`](run_ablation.py): 0-CU 5-fold nested OOF ablation harness.
- [`ablation_report.json`](ablation_report.json): full OOF diagnostics, per-fold policy picks, slice summaries, paired bootstrap CIs vs Reach v3, place counts, and judge verdicts.
- `judge_lao_*_{noref,twins}_dev04.json` and `judge_dirs_*_condA_dev04.json`: official `judge.py` outputs for all 7 variants.
- [`summary.json`](summary.json): validated experiment summary (`summary_registry.py validate`).
