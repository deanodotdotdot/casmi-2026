# Wave 12: Reach v4 Unlocked Stack (`reach-v4-unlocked-stack`)

- **Branch:** `exp-w12-reach-v4-unlocked`
- **Track:** Track 2 (Novel Candidate Placement, Adaptive Tail `kmax`, and `350 Da` Novel-Formula Rescue)
- **Profile:** [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_unlocked.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_unlocked.json)
- **Baseline:** `wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene_metasci` (`80f8adfd`, `#51a`-filtered `reach_v3_p12_hygiene` on `score_cache`)
- **Compute:** `0.0` GPU CUs (100% CPU, `<= 14` cores under `nice -n 10`, `OMP_NUM_THREADS=1`), `0` CASMI files read.
- **Verdict:** **`KEEP` (`CI-Positive Bundling` under 4 December 2026 ruling)** — ready for independent pre-merge review.

---

## 1. Executive Summary

All `bench_02` evaluations call production `LIR.admit_specialist_candidates` directly (**0.0 production-vs-benchmark divergence**).

| Component | Script / Record | Key Result vs `reach_v3_p12_hygiene` (`dev04` 5-fold nested OOF) | Kaggle `2× T4` Overhead | Wired in `reach_v4_unlocked`? |
|---|---|---|---:|:---:|
| **#57 Uncapped Multi-Parent Tier-1** (`prob>=0.96, margin>=2.5`, `!promoted`) | [`bench_02_adaptive_tail_tier1.json`](bench_02_adaptive_tail_tier1.json) | `np_annotated +0.0013 [+0.0006, +0.0022]`, `enveda_0_4 +0.0022`, `timsbench +0.0000`, **`H_top1 = 0.0000`** | `+0.0 min` | **YES** |
| **Adaptive Tail `kmax=5`** (`Places >= 8`, `!promoted`, `prob>=0.04, margin=0.0`, strictly below higher-prob admitted gen) | [`bench_02_adaptive_tail_tier1.json`](bench_02_adaptive_tail_tier1.json) | `np_annotated +0.0015 [+0.0011, +0.0020]`, `enveda_0_4 +0.0014 [+0.0004, +0.0027]`, `timsbench +0.0000`, `dev_pubchem_only +0.0008`, `gen_A=0.957 <= 3.5`, **`H_top1 = 0.0000`** | `+0.0 min` | **YES** |
| **Combined `#57 + Adaptive Tail` (`t1_plus_tail_v1`)** | [`bench_02_adaptive_tail_tier1.json`](bench_02_adaptive_tail_tier1.json) | **`np_annotated +0.0028 [+0.0020, +0.0038]`** (`twins +0.0029`), **`enveda_0_4 +0.0037 [+0.0012, +0.0066]`**, **`timsbench +0.0000`**, `np_cho +0.0020`, `dev_pubchem_only +0.0011`, **`H_top1 = 0.0000`** | **`+0.0 min`** | **YES (shipped profile)** |
| **#36 Double-Diff Parent Shift + `#57` + Tail (`t1_shift_plus_tail`)** | [`bench_02_adaptive_tail_tier1.json`](bench_02_adaptive_tail_tier1.json) | `np_annotated +0.0032 [+0.0022, +0.0042]`, `enveda_0_4 +0.0054 [+0.0026, +0.0086]`, `timsbench -0.0015` vs hyg (`+0.0000` vs `p12`), **`H_top1 = 0.0000`** | `+0.5–1.8 min` (9,911 SMILES = 148.4s on 12 CPU cores) | Follow-up (needs new `v1_shift` specialist artifact) |
| **#51b Novel-Formula Rescue at `350–400 Da`** (`min_mass=350.0, modcos>=0.72`) | [`bench_01_51b_350da.json`](bench_01_51b_350da.json) | **`0 / 144` Cond A triggers (`0.00%` harm)**; Cond C (`N=144`): **`66.7%` exact formula Top-1**, **`40.3%` Stage-1 IK14** (`79.2%` / `47.9%` at `modcos>=0.65`) | `< +0.5 min` | **YES** |
| **Wider Stage-1 -> Stage-2 Caps (`60–80`/mol on `!promoted`)** | [`bench_03_wider_caps.json`](bench_03_wider_caps.json) | `(10,6,10) -> (30,20,30)`: `+8` Public NP raw hits (`526->534`), **`+0` Enveda hits (`107->107`)**, `9,733` net-new uncached pairs | `+30–40 min` | No (`+0` Enveda hits; `FLARE v2` top-26 already saturates Enveda) |
| **Shortlist `top=200–250`** | [`bench_03_wider_caps.json`](bench_03_wider_caps.json) + W8-D `#46` | Kept `top_high_mw=250, high_mw_threshold=500.0` unchanged (W8-D proved `100%` Enveda/TIMS `<=350 Da` already in `K=100`; every shipped option in `reach_v4_unlocked` is 100% end-to-end verified) | `+0.0 min` | Unchanged (`500.0 Da`) |
| **Isolated `fallback_19_22_v3` (`#19 + #22`)** | `track2_reach_combined_eval/README.md` | `#19` (`track2_mmp_edit_v2`) and `#22` (`track2_formula_rescue`) Stage-2 caches are not installed in `main/build/`; omitted from this 0-CU profile (archived result: `+0.00081 [+0.00040, +0.00129]`, `+14/-0`, `timsbench +0.0029`) | N/A | Omitted (not in `main/build/`) |

---

## 2. Strict 5-Fold Nested OOF Paired Bootstrap Diffs (`10,000` resamples, vs `reach_v3_p12_hygiene`)

| Variant | Mode | `np_annotated` (`N=1028`) | `enveda_0_4` (`N=168`) | `timsbench` (`N=17`) | `np_cho` (`N=717`) | `dev_pubchem_only` (`N=501`) | `gen_A` | `H_top1` (NP / Ev) |
|---|---|---|---|---|---|---|---:|---:|
| `t1_v1` | `noref` | `+0.0013 [+0.0006, +0.0022]` | `+0.0022 [0.0, +0.0052]` | `+0.0000 [0.0, 0.0]` | `+0.0007 [+0.0002, +0.0014]` | `+0.0002 [0.0, +0.0007]` | `0.401` | `0.0000 / 0.0000` |
| `tail_only_v1` | `noref` | `+0.0015 [+0.0011, +0.0020]` | `+0.0014 [+0.0004, +0.0027]` | `+0.0000 [0.0, 0.0]` | `+0.0013 [+0.0007, +0.0018]` | `+0.0008 [+0.0003, +0.0014]` | `0.957` | `0.0000 / 0.0000` |
| **`t1_plus_tail_v1`** | **`noref`** | **`+0.0028 [+0.0020, +0.0038]`** | **`+0.0037 [+0.0012, +0.0066]`** | **`+0.0000 [0.0, 0.0]`** | **`+0.0020 [+0.0011, +0.0029]`** | **`+0.0011 [+0.0004, +0.0018]`** | **`0.957`** | **`0.0000 / 0.0000`** |
| **`t1_plus_tail_v1`** | **`twins`** | **`+0.0029 [+0.0020, +0.0038]`** | **`+0.0037 [+0.0012, +0.0066]`** | **`+0.0000 [0.0, 0.0]`** | **`+0.0020 [+0.0012, +0.0029]`** | **`+0.0011 [+0.0005, +0.0019]`** | **`0.718`** | **`0.0000 / 0.0000`** |
| `t1_shift_plus_tail` | `noref` | `+0.0032 [+0.0022, +0.0042]` | `+0.0054 [+0.0026, +0.0086]` | `-0.0015 [-0.0044, 0.0]` | `+0.0024 [+0.0016, +0.0034]` | `+0.0013 [+0.0005, +0.0022]` | `1.050` | `0.0000 / 0.0000` |
| `t1_shift_plus_tail` | `twins` | `+0.0032 [+0.0022, +0.0041]` | `+0.0052 [+0.0024, +0.0085]` | `-0.0015 [-0.0044, 0.0]` | `+0.0024 [+0.0015, +0.0033]` | `+0.0014 [+0.0006, +0.0023]` | `0.768` | `0.0000 / 0.0000` |

- **Official `judge.py` records (all committed):**
  - `judge_lao_t1_plus_tail_v1_{noref,twins}_dev04.json`: **`KEEP` / `KEEP`** (`np_annotated Net@25% = +0.0338`, `enveda_0_4 = +0.0484`, `H_top1 = 0.0000`).
  - `judge_dirs_t1_plus_tail_v1_condA_vs_hyg_dev04.json`: **`INCONCLUSIVE`** (no `DROP`, `H_top1 = 0.0000` exact, guards passed).
  - `judge_lao_t1_shift_plus_tail_{noref,twins}_dev04.json`: **`KEEP` / `KEEP`**; `judge_dirs_t1_shift_plus_tail_condA_vs_hyg_dev04.json`: **`INCONCLUSIVE`** (`NP04 noref -0.0002`, `enveda_0_4 +0.0001`, `timsbench +0.0000`, `H_top1 = 0.0000`).

---

## 3. Parity, Composability & Kaggle `2× T4` Runtime Projection

- **Zero outside-git artifacts needed:** `wave_d_s4_t1a_v2_t1c_reach_v4_unlocked` reuses the already-installed pure-NumPy `production_specialist_live_tiered` (`monotone_hgbr.json`) and `metasci_clean.parquet`.
- **`strip_stereo=False` parity:** Zero edits to SMILES normalization, stereochemistry handling, or neural checkpoints; `enveda_0_4` and `timsbench` keep exact stereo-intact scoring.
- **Composability with `#61a` / `#61`:** All options live cleanly in `pipeline/config.py` (`OPTION_SPECS`), so `#61a` `(0.64, 0.24, 0.12)` merge weights or a `#61` checkpoint compose orthogonally with `--set`.
- **Kaggle `2× T4` runtime projection:** `~115–140 min` total (`+0.0 min` for `#57` + adaptive tail `kmax=5`, `< +0.5 min` for `#51b` 350 Da), leaving **`~250 min` headroom** under the authorized `390 min` cap (`540 min` hard limit).

---

## 4. Single Locked External CASMI Check (`casmi_external_check.json`, `0.0 CU`)

Authorized after fresh read-only independent pre-CASMI & pre-merge review ([`reviewer_pass_record.md`](reviewer_pass_record.md), `rev-w12-reach-v4`, commit `8e137b5d`, board `#130`, **`Verdict: PASS`**). Executed ONCE via `eval_casmi_w12_reach_v4.py --casmi-locked --reviewer-pass-record pipeline/results/track2_w12_reach_v4_unlocked/reviewer_pass_record.md` (zero fitting/tuning on CASMI).

### 4.1 LAO `wave_d_s4_t1a_v2_t1c_reach_v4_unlocked` vs `reach_v3_p12_hygiene` (`casmi_reach_v2_cache`)

| Dataset | Mode | N | `hyg` `Net@25%` | `v4` `Net@25%` | Paired `ΔNet@25%` (95% CI, `+/-`) | `H_mrr25` | `H_top1` | `mean_gen_in_top25` | `t1A / t1B` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `casmi2022_transfer` | `noref` | 467 | `0.0025` | **`0.0035`** | **`+0.0010 [+0.0004, +0.0016]`** (`+22/-19`) | `-0.0022` | **`0.0000`** | `0.615` | `0 / 0` |
| `casmi2022_transfer` | `twins` | 467 | `0.0025` | **`0.0035`** | **`+0.0010 [+0.0004, +0.0016]`** (`+22/-18`) | `-0.0021` | **`0.0000`** | `0.572` | `0 / 0` |
| `casmi2017` | `noref` | 164 | `0.0126` | **`0.0142`** | **`+0.0016 [+0.0006, +0.0028]`** (`+10/-4`) | `-0.0002` | **`0.0000`** | `0.695` | `0 / 0` |
| `casmi2017` | `twins` | 164 | `0.0126` | **`0.0142`** | **`+0.0016 [+0.0006, +0.0028]`** (`+10/-3`) | `-0.0002` | **`0.0000`** | `0.573` | `0 / 0` |

### 4.2 Condition A `judge.py dirs` (`judge_dirs_casmi_reach_v4_vs_hyg.json`) & `#51b` `350 Da`

- **`casmi2022_transfer` `unseen_noref_annotated` (`key172`, `N=171`, `noref` & `twins`):** `0.5555 -> 0.5552` (`-0.0003 [-0.0005, -0.0001]`, `top1 72 -> 72`, `hit25 0.9123 -> 0.9123` exact).
- **`casmi2017` `unseen_noref_annotated` (`N=16`, `noref` & `twins`):** `0.5578 -> 0.5578` (`+0.0000 [0.0, 0.0]`, `top1 6 -> 6`, `hit25 0.8750 -> 0.8750` exact); all `N=164`: `0.6978 -> 0.6977` (`-0.0002`, `top1 96 -> 96`).
- **`#51b` `350 Da` (`min_mass=350.0, modcos>=0.72`) Condition A wired triggers:** **`0 / 467`** (`0.00%`) on `casmi2022_transfer`, **`0 / 163`** (`0.00%`) on `casmi2017`.

