# Wave 14 Task Card T08: Molecule-Level Conditional `W13-C1` Weighting (`mol_top1_pubchem`, `w_pub = 0.25`)

- **Branch:** `exp-w14-t08-w13c1-cond-weight`
- **Track:** `track3`
- **Verdict:** **KEEP**
- **Compute & Locks:** `0 CU` (local CPU only), **`0` CASMI reads (`casmi_files_read == 0`)**, exact per-molecule variance lock (`max_abs_std_ratio_err == 4.44e-16 < 1e-12`, `0.00%` prior shrinkage, 100% frozen DB priors, `w >= 0`, zero candidate-level prior distortion), exact per-shortlist z-scoring from raw `h2` and `h1_bce` (`0.75 * z_h2 + 0.25 * z_h1_bce`, fixing the T05 all-candidate z-score mismatch).
- **Code & Tests:** [`pipeline/subformula_ranker/conditional_blend.py`](../../subformula_ranker/conditional_blend.py), [`pipeline/tests/test_w14_t08_w13c1_cond_weight.py`](../../tests/test_w14_t08_w13c1_cond_weight.py) (`7/7` passing).
- **Artifacts:** [`dev04_and_boardsim_dev23.json`](dev04_and_boardsim_dev23.json), [`judge_dev04_mol_top1_pubchem_w250.json`](judge_dev04_mol_top1_pubchem_w250.json), [`boardsim_sealed_1_3_locked.json`](boardsim_sealed_1_3_locked.json), [`cube_hook.py`](cube_hook.py), [`eval_dev04_and_boardsim_dev23.py`](eval_dev04_and_boardsim_dev23.py), [`eval_sealed_confirm.py`](eval_sealed_confirm.py), [`summary.json`](summary.json).

---

## 1. Implementation (`pipeline/subformula_ranker/conditional_blend.py`)

Pure-NumPy (zero PyTorch/RDKit/`pipeline.results` imports) per-molecule variance-locked conditional blending with three modes:
- `mode="uniform"`: constant `w_base` across all molecules, bit-exact (`np.array_equal`) with `pipeline.subformula_ranker.scorer.apply_variance_locked_blend`.
- `mode="mol_top1_pubchem"`: inspects pre-`W13-C1` shortlist `top1 = argmax(base_score)`; applies `w_pub` if `top1` has zero NP/bio/literature annotation flags (`PubChem-only`), else `w_base = 0.015`. Every candidate in molecule `m` receives the exact same scalar `w_m >= 0`.
- `mode="mol_top3_pubchem_frac"`: soft continuous molecule-level interpolation `w_m = w_base + frac_pub_top3 * (w_pub - w_base)`.
- `compute_shortlist_zscores` & `blend_from_raw_w13c1`: always recompute `z_h2` and `z_h1_bce` strictly over each molecule's shortlisted candidates (exact parity with `scorer.py:97-108,473-474`) and guarantee zero NaN/Inf.

---

## 2. Head-to-Head Nested 5-Fold OOF on `dev04_cube` (`dev04_and_boardsim_dev23.json`)

Grid: `w_pub in {0.15, 0.20, 0.25, 0.30}` with `w_base = 0.015`, `h1_frac = 0.25`, selecting on 4 training folds to maximize `dev_pubchem_only` (`noref`) subject to strict `enveda_0_4 >= 0` and `timsbench >= 0` across all 3 modes (`nolib`, `noref`, `twins`).

| OOF Family | Fold Consensus | Strict (`env/tb >= 0` 3 modes) | `enveda_0_4` (`noref`) | `timsbench` (`noref`) | `np_0_4` (`noref`) | `dev_pubchem_only` vs base [95% CI] | `dev_0_4` vs base [95% CI] | `dev_pubchem_only` vs `w=0.015` [95% CI] | `dev_0_4` vs `w=0.015` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mol_top1_pubchem`** | **`mol_top1_pubchem_w250` (5/5)** | **PASS** | `+0.0000` | `+0.0000` | `-0.0009` | **`+0.0158 [+0.0085, +0.0237]`** | **`+0.0028 [+0.0008, +0.0049]`** | **`+0.0135 [+0.0066, +0.0209]`** | **`+0.0022 [+0.0002, +0.0040]`** |
| `mol_top3_pubchem_frac` | `w300` (2/5), `w250` (2/5), `w200` (1/5) | PASS | `+0.0000` | `+0.0000` | `-0.0018` | `+0.0159 [+0.0079, +0.0244]` | `+0.0024 [+0.0004, +0.0045]` | `+0.0136 [+0.0061, +0.0218]` | `+0.0018 [-0.0001, +0.0036]` |
| `combined` | `mol_top3_pubchem_frac_w300` (2/5) | PASS | `+0.0000` | `+0.0000` | `-0.0018` | `+0.0142 [+0.0067, +0.0219]` | `+0.0023 [+0.0002, +0.0044]` | `+0.0119 [+0.0051, +0.0191]` | `+0.0016 [-0.0004, +0.0035]` |

### Locked Winner (`mol_top1_pubchem`, `w_base = 0.015`, `w_pub = 0.25`) Across All 3 `dev04_cube` Modes

| Comparison | Mode | `enveda_0_4` | `timsbench` | `np_0_4` | `np_cho` | `dev_pubchem_only` [95% CI] | `dev_0_4` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| vs `wave_d_s4_t1a_v2_t1c` (`w=0`) | `nolib` | `+0.0000` | `+0.0000` | `-0.0008` | `-0.0009` | `+0.0167 [+0.0088, +0.0250]` | `+0.0031 [+0.0007, +0.0054]` |
| vs `wave_d_s4_t1a_v2_t1c` (`w=0`) | `noref` | `+0.0000` | `+0.0000` | `-0.0009` | `-0.0010` | `+0.0158 [+0.0085, +0.0237]` | `+0.0028 [+0.0008, +0.0049]` |
| vs `wave_d_s4_t1a_v2_t1c` (`w=0`) | `twins` | `+0.0000` | `+0.0000` | `-0.0023` | `-0.0031` | `+0.0106 [+0.0043, +0.0176]` | `+0.0013 [-0.0006, +0.0032]` |
| **vs shipped `w=0.015`** | `nolib` | **`+0.0000`** | **`+0.0000`** | `-0.0009` | `-0.0011` | **`+0.0137 [+0.0064, +0.0216]`** | **`+0.0022 [+0.0000, +0.0043]`** |
| **vs shipped `w=0.015`** | `noref` | **`+0.0000`** | **`+0.0000`** | `-0.0010` | `-0.0012` | **`+0.0135 [+0.0066, +0.0209]`** | **`+0.0022 [+0.0002, +0.0040]`** |
| **vs shipped `w=0.015`** | `twins` | **`+0.0000`** | **`+0.0000`** | `-0.0022` | `-0.0030` | **`+0.0084 [+0.0027, +0.0147]`** | `+0.0007 [-0.0010, +0.0024]` |

### Official `judge.py cube` Record & Incremental Delta Disclosure

Exact command used to generate [`judge_dev04_mol_top1_pubchem_w250.json`](judge_dev04_mol_top1_pubchem_w250.json):

```bash
W13C1_COND_MODE=mol_top1_pubchem W13C1_W_BASE=0.015 W13C1_W_PUB=0.25 W13C1_H1_FRAC=0.25 \
  .venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 \
  --baseline wave_d_s4_t1a --preset wave_d_s4_t1a \
  --hook pipeline.results.w14_t08_w13c1_cond_weight.cube_hook:apply_w13c1_cond_weight \
  --modes nolib,noref,twins --boot 2000 --branch exp-w14-t08-w13c1-cond-weight \
  --track track3 --out-json pipeline/results/w14_t08_w13c1_cond_weight/judge_dev04_mol_top1_pubchem_w250.json --no-log
```

- **Full-stack `judge.py` reading vs frozen `wave_d_s4_t1a` cube baseline:** **`KEEP`** (`np_0_4 noref +0.0148 [+0.0086, +0.0216]`, `enveda_0_4 noref +0.0237 [+0.0053, +0.0441]`, `timsbench +0.0000`, `dev_pubchem_only noref +0.0179 [+0.0100, +0.0261]`, `dev_0_4 noref +0.0102 [+0.0074, +0.0130]`). Note that this baseline is the frozen `wave_d_s4_t1a` cube baseline, so these totals include the already-shipped `t1a_v2 + t1c + w13c1` stack.
- **Exact incremental delta of T08 vs shipped `wave_d_s4_t1a_v2_t1c + w13c1 (w=0.015)`:** `enveda_0_4 +0.0000` and `timsbench +0.0000` across all 3 modes (`nolib`, `noref`, `twins`), `dev_pubchem_only noref +0.0135 [+0.0066, +0.0209]` (`nolib +0.0137`, `twins +0.0084`), and `dev_0_4 noref +0.0022 [+0.0002, +0.0040]` (`nolib +0.0022 [+0.0000, +0.0043]`, `twins +0.0007 [-0.0010, +0.0024]`). Minor annotated-NP trade-offs vs shipped `w=0.015` (disclosed): `np_0_4 noref -0.0010 [-0.0041, +0.0019]`, `np_0_4 twins -0.0022 [-0.0050, -0.0001]`, and `np_cho twins -0.0030 [-0.0066, +0.0000]`.
- **Board forecast:** `+0.000` from `enveda_0_4` / `timsbench` alone, `+0.001–+0.002` from `boardsim_ac` `Class 2B`, within the `0.03` board-noise band.

---

## 3. `boardsim_ac` Open `dev_2_3` Selection & Single Locked `sealed_1_3` Confirmation

Base profile: `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` (`20 x 400` boards, cluster-grouped 95% CIs; parity check `|uniform_w015 - native shipped_w015| == 0.00e+00`, `max_abs_std_ratio_err == 4.44e-16`).

### Open `dev_2_3` (`1,175` primary mols / `882` clusters)
- `mol_top1_pubchem_w250` beats every `mol_top3_pubchem_frac` config on overall MRR (`+0.00183` vs max `+0.00127`) and is **strictly positive on every stratum** (`C1`, `C2A`, `C2B`, `C3A`, `C3B`), whereas `mol_top3_pubchem_frac` drops `C2A` across its entire grid (`-0.00031` to `-0.00201`) because soft top-3 mixing elevates weight on annotated molecules whose ranks 2-3 are PubChem-only.

### Locked Winner (`mol_top1_pubchem`, `w_base = 0.015`, `w_pub = 0.25`) Summary Across `dev_2_3` and Single Locked `sealed_1_3` (`526` primary mols / `420` unseen clusters)

| Split | Comparison | Overall MRR `Δ` [95% CI] | `Class 1` | `Class 2A` | `Class 2B` `Δ` [95% CI] | `Class 3A` | `Class 3B` |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev_2_3` | vs `no_w13c1` (`0.42501`) | **`+0.00183 [+0.00011, +0.00408]`** | `+0.00193` | `+0.00326` | `+0.00274 [-0.00344, +0.00886]` | `+0.00068` | `+0.00016` |
| `dev_2_3` | vs `shipped_w015` (`0.42527`) | `+0.00157 [-0.00010, +0.00370]` | `+0.00186` | `+0.00307` | `+0.00175 [-0.00373, +0.00657]` | `+0.00067` | `+0.00012` |
| **`sealed_1_3` (locked)** | vs `no_w13c1` (`0.47780`) | **`+0.00305 [+0.00005, +0.00625]`** | `+0.00002` | `+0.00068` | **`+0.01456 [-0.00013, +0.03031]`** | `+0.00011` | `-0.00025` |
| **`sealed_1_3` (locked)** | vs `shipped_w015` (`0.47809`) | `+0.00276 [-0.00015, +0.00589]` | `+0.00000` | `+0.00066` | **`+0.01311 [-0.00092, +0.02878]`** | `+0.00016` | `-0.00031` |

All `dev04_cube` and `boardsim_ac` (`dev_2_3` + single locked `sealed_1_3`) gates pass: `dev_pubchem_only` & `dev_0_4` 95% CIs `> 0`, `enveda_0_4 >= 0.0000` and `timsbench >= 0.0000` across all 3 modes, and `boardsim_ac` positive across `C1`, `C2A`, and `C2B` on both `dev_2_3` and the single locked `sealed_1_3` holdout.

**Pending external check & integration notes:**
- The single locked external CASMI check is **pending** and will be run once centrally on the bundled Wave 14 stack in `T33` after pre-CASMI review `PASS` (`casmi_files_read == 0` here).
- `T07` owns the missing-adduct / `0%` subformula-coverage guard.
- In `T33` central wiring, note that `conditional_blend.py` inspects shortlist-only `argmax(base_score)`, whereas `boardsim_ac.py`'s existing native `mol_top1_pubchem` branch inspects `argmax(tot_base)` over all candidates; `T33` should wire `conditional_blend.py` consistently across production and `boardsim_ac`.
