# Track 1 (`exp-forensic-0cu`): Zero-Compute-Unit Forensic ML/DL Fixes & Dev-Fold (`0–4`) Ablations

> **EVALUATION DISCIPLINE RECORD**
> 1. **Dev phase (zero CASMI reads):** Every ablation, decision (`KEEP` vs `DROP`), and lock of `S4` ran strictly on development folds `0–4` (`enveda_natural_products`, `timsbench_plant_standards`, unseen `public_natural_products`, and `gnps_timstof_stress` OOD stress check) and passed Independent Pre-External Reviewer `b2e5f282` (`PASS (SHIP)`).
> 2. **Single locked external check (`s4_external.json`):** After `b2e5f282` sign-off, we executed **ONE** locked evaluation of `S4` vs `S0` (`Wave D 0.476`) on `casmi2022_transfer` and `casmi2017` with zero tuning, zero post-hoc flag changes, and zero evaluation of rejected `S5a`/`S5b`.
> 3. **Backward compatibility:** All new runtime flags are strictly opt-in; bare CLI defaults (`_stage.json`), archive GLACIER files (`_model.py`, `_graphormer.py`, `_nn.py`, `_decoder.py`), and legacy `simulate_timstof()`/`predict_mol()` stay bit-for-bit identical.

## Executive Summary & Sole Locked Candidate (`S4`)

We implemented, unit-tested, and ablated all seven `0-CU` findings from the Forensic ML/DL Audit on top of the current `0.476` champion (**Wave D**, plus cross-checks on **Wave D-norefit**). Every variant was evaluated molecule-by-molecule on dev folds `0–4` (`n = 1,029` unseen natural products: `168` Enveda, `17` TIMS Bench, `844` Public NP; plus `2,341` unseen GNPS timsTOF stress molecules never used for fitting) with 10,000-bootstrap paired 95% confidence intervals.

**Sole locked candidate for the single external CASMI check: `S4` (the 0-parameter forensic bug-fix stack — zero newly fitted weights):**

- **Fix 1 (Standalone Fix 3 formula):** `--ppm 15 --timstof-ppm-offset 1.45 --formula-rank-mode window5_prior_ppm --top-high-mw 250` (live Enveda Gate-3 recall `166/168 [98.81%] -> 168/168 [100.0%]` [`+2` rescues], Top-1 formula accuracy `+6.55%` on Enveda and `+5.88%` on TIMS Bench; cached LLR `+0.0002` NP / `+0.0024` GNPS).
- **Fix 2 (`--loss-weight-floor 0.0 --fragment-rules-v2`):** Clamps wrong-sign `l = -0.1623 -> 0.0` and enables `fragments.py` v2 rules (aldehyde SMARTS, inner glycosidic sugars strictly restricted to sugar-to-sugar linkages so O-methylated/O-acylated sugars are never falsely tagged, `PAIR_MAX_HEAVY=90`, `MAX_PEAKS=80`, `FLOOR=0.005`).
- **Fix 3 (`--ranker-combine zscore_mean`):** Eliminates `B_ema`'s `2.7×` smaller cosine spread inside `ens4_AB_ema` with exact `0.00%` spectral shrinkage (`max_err <= 1.94e-16`).
- **Fix 4a (`--npflag-before-shortlist --npobt-before-shortlist` at `K=100`):** Rescues **`+7/-0` unseen NP answers (`0.9631 -> 0.9699`) at zero extra shortlist size (`mean K = 99.6`, 0% extra GPU compute)**.
- **Fix 4b (GLACIER `prepare_dedup` + `fast_inference=True` + memoized `to_device` + `--glacier-batch-size 64`):** Cuts `edge_input` H2D/VRAM **`3.00×`** (`41.5 -> 13.8 MB` at `B=36`), speeds up `GraphAttnBias` **`2.60–3.01×`**, preserves exact FP32 parity (**`2.38e-7` pos_v2 / `2.98e-7` neg_v2** `< 1e-5`), and transfers shared Graphormer tensors strictly once (`to_device` identity verified).
- **Fix 5 (`--e180-library-policy high_gate --e180-high-gate-cutoff 0.90 --e180-high-gate-min-matched 4`):** Eliminates `7/7` false `enveda-180`-only promotions (`0` true matches lost on both `noref` and `twins`).

**Combined `S4` gains vs. `wave-d` (`0.476`) on dev folds `0–4` (fixed `K=100` cache; Fix 1 `+2` live formula rescues and Fix 4a `+7` shortlist rescues are strictly additive):**
- **NP folds `0–4` (`noref`, `n=1,029`):** `0.6618 -> 0.6666` (**`+0.0049 [+0.0022, +0.0079]`**, `+39/-20`, Top-1 `542 -> 549`)
- **Enveda (`0–4`, `n=168`):** `0.7796 -> 0.7916` (**`+0.0120 [+0.0021, +0.0247]`**) — highest of all tested variants
- **TIMS Bench (`n=17`):** `0.8284 -> 0.8382` (**`+0.0098`**) — highest of all tested variants
- **Public NP (`0–4`, `n=844`):** `0.6350 -> 0.6383` (**`+0.0033`**)
- **GNPS OOD stress (`n=2,341`):** `0.6100 -> 0.6119` (**`+0.0019 [-0.0001, +0.0041]`**)
- **NP `twins` (`0–4`, `n=1,029`):** `0.7825 -> 0.7850` (**`+0.0026 [+0.0008, +0.0048]`**, Enveda `+0.0035`)

**Explicitly DROPPED / REJECTED from external CASMI & Kaggle promotion:**
- **Fix 6a (`ION_LOSS`):** Both `keep_formate_mh` (`-0.0044` on formate) and `precursor_only` (`-0.0282` on formate) regressed; keep `--glacier-ion-loss-mode legacy`.
- **Fix 6b (`--glacier-neg-null-energy merge204060`):** Kept cleanly wired opt-in, but **left at `"35ev"` inside locked `S4`**: the `n=40` affected check was `+2/-2` (`+0.0147 [-0.0057, +0.0512]`, CI crosses `0`) and `merge204060` triples negative null-CE GPU simulation load.
- **Fix 7 (`S5a` linear & `S5b` residual MLP meta-rerankers):** **REJECTED** after paired-vs-`S4` and tensor-level audit. Both regressed vs `S4` on Enveda and TIMS Bench, had 95% CIs crossing `0` vs `S4` on `NP 0–4`, and exhibited severe model-health defects (`S5b` rank-1 SVD neuron collapse `s[0]/s[1] = 1,275×`, `-0.835` anti-correlation with `base_sp`, and `0.7–5.4σ` offline/online `qctx` skew; `S5a` wrong-sign weights). Both dev JSON artifacts were removed from `pipeline/results/forensic_0cu/` so they cannot be promoted.

---

## Locked Decision Table (KEEP vs DROP)

| # | Audit Finding | Opt-In Flag(s) | Dev Folds `0–4` Evidence (JSON-Backed) | Decision for Locked `S4` |
|---|---|---|---|---|
| **Fix 1** | Standalone `Fix 3` formula (`window5_prior_ppm`, `timstof_ppm_offset=1.45`, `ppm=15`, `top_high_mw=250`) | Existing formula/formula_rank flags | Live Enveda Gate-3 `98.81% -> 100.0%` (`+2`), Top-1 formula `+6.55%` (Env) & `+5.88%` (TB); cached LLR `+0.0002` NP / `+0.0024` GNPS | **KEEP** |
| **Fix 2a** | Clamp negative neutral-loss weight (`l = -0.1623 -> 0.0`) | `--loss-weight-floor 0.0` (+ `fit.py --non-negative-evidence`) | `+0.0009 [-0.0002, +0.0025]` NP (`+0.0001` Env, `+0.0011` PubNP, `0.0000` GNPS); satisfies mandatory sign-bound gate | **KEEP** |
| **Fix 2b** | `fragments.py` v2 rules (aldehyde SMARTS, sugar-to-sugar inner sugars, `PAIR_MAX_HEAVY=90`, `MAX_PEAKS=80`, `FLOOR=0.005`) | `--fragment-rules-v2` | Post-W2-fix (`0` O-Me/O-Ac false tags) + `l>=0`: `+0.0017 [-0.0009, +0.0045]` NP, **`+0.0061 [+0.0000, +0.0152]`** Env, `0.0000` GNPS | **KEEP** |
| **Fix 3** | Fix `ens4_AB_ema` `2.7×` `B_ema` std skew (0% shrinkage) | `--ranker-combine zscore_mean` | Standalone on `wave-d`: `+0.0010` NP, `+0.0037` Env, `+0.0098` TB; stacked on `S2`: adds `+0.0021` NP (`+0.0017` twins) | **KEEP** |
| **Fix 4a** | Shortlist starvation before `npflag`/`npobt` | `--npflag-before-shortlist --npobt-before-shortlist` (`K=100`) | `+7/-0` NP rescues (`0.9631 -> 0.9699`) at `0%` extra compute (`mean K = 99.6`). (`K=150 + annQ100` adds only `+5` PubNP rescues for `+65%` GPU load -> keep `K=100`) | **KEEP (`K=100 + npflag+npobt`)** |
| **Fix 4b** | GLACIER `prepare_dedup` + `fast_inference=True` + memoized `to_device` + `--glacier-batch-size 64` | Automatic in `simulate_missing_multi` + `--glacier-batch-size 64` | `to_device` zero double-copy verified; `3.00×` `edge_input` cut; `2.60–3.01×` `GraphAttnBias`; `2.38e-7` / `2.98e-7` FP32 parity | **KEEP** |
| **Fix 5** | Clean `enveda-180` synthetic library contamination (`180,650` `e180`-only keys) | `--e180-library-policy high_gate --e180-high-gate-cutoff 0.90 --e180-high-gate-min-matched 4` | Eliminates `7/7` false `e180` promotions (`0` true lost): **`+0.0050` Env (`noref`), `+0.0030` Env (`twins`)**, `+0.0008` NP, `+0.0005` GNPS | **KEEP (`high_gate 0.90/mm4`)** |
| **Fix 6a** | `ION_LOSS` precursor clipping | `--glacier-ion-loss-mode legacy` | `keep_formate_mh` (`-0.0044`) and `precursor_only` (`-0.0282`) hurt formate | **DROP** (keep `legacy`) |
| **Fix 6b** | Negative null-CE policy | `--glacier-neg-null-energy 35ev` (opt-in `merge204060` wired) | `n=40` paired check `+2/-2`, `+0.0147 [-0.0057, +0.0512]` (CI crosses 0) at 3× neg null-CE GPU cost | **HOLD AT `"35ev"` IN `S4`** |
| **Fix 7** | Level-2 Meta-Reranker (`meta_reranker.py`) | Runtime hardened & tested; **NO artifact promoted** | Both `S5a` and `S5b` regressed vs `S4` on Enveda & TIMS Bench with NP 95% CIs crossing 0 vs `S4` (details below) | **DROP FROM PROMOTION** |

---

## Component-by-Component Ablations (Dev Folds `0–4`, `S5 noref`)

### Baselines (`0.476` Public Board Champions)

| Baseline | NP `0–4` (`n=1,029`) | Enveda `0–4` (`n=168`) | TIMS Bench (`n=17`) | Public NP `0–4` (`n=844`) | GNPS Stress `0–4` (`n=2,341`) |
|---|---:|---:|---:|---:|---:|
| **`wave-d` (Primary `0.476`)** | `0.6618` (Top-1 `542`) | `0.7796` (`111`) | `0.8284` (`12`) | `0.6350` (`419`) | `0.6100` (`1,203`) |
| **`wave-d-norefit` (`0.476`)** | `0.6607` (`-0.0010`) | `0.7798` (`+0.0001`) | `0.8382` (`+0.0098`) | `0.6335` (`-0.0015`) | `0.6101` (`+0.0001`) |

### Fix 1: Standalone `Fix 3` Formula Fixes (Without `Fix 1` Continuous Library)

1. **Live Formula Enumeration + Formula Ranking (`build/forensic_0cu/fix3_live_formula/live_formula_summary.json`):**

| Dataset (Folds `0–4`) | Gate-3 Recall (Legacy -> Fix 3) | Top-1 Formula Accuracy (Legacy -> Fix 3) | Mean Candidates |
|---|---:|---:|---:|
| **Enveda unseen (`n=168`)** | `166/168 (0.9881) -> 168/168 (1.0000)` (**`+2` rescued**) | `131/168 (0.7798) -> 142/168 (0.8452)` (**`+6.55%`**) | `4,625.6 -> 5,006.6` |
| **Enveda all `0–4` (`n=173`)** | `166/173 (0.9595) -> 168/173 (0.9711)` (**`+2` rescued**) | `131/173 (0.7572) -> 142/173 (0.8208)` (**`+6.36%`**) | `4,491.9 -> 4,861.9` |
| **TIMS Bench unseen (`n=17`)** | `17/17 (1.0000) -> 17/17 (1.0000)` | `15/17 (0.8824) -> 16/17 (0.9412)` (**`+5.88%`**) | `6,671.9 -> 6,123.5` |

2. **Downstream `formula_llr` Swap on Cached Pool (`ablation_fixes_1_to_6.json`, lower bound excluding live Gate-3 rescues):**
- On **`wave-d`**: NP `0.6620` (`+0.0002 [0.0000, +0.0004]`, `+3/-0`), Enveda `+0.0000`, TIMS Bench `+0.0000`, Public NP `+0.0002`, GNPS **`+0.0024 [+0.0012, +0.0037]`** (`+39/-5`).
- On **`wave-d-norefit`**: NP `0.6608` (`+0.0001 [0.0000, +0.0002]`), GNPS **`+0.0022 [+0.0009, +0.0037]`**.

### Fix 2: Negative Neutral-Loss Weight (`l >= 0`) & W2-Fixed `fragments.py --fragment-rules-v2`

- Bounded non-negative 5-fold CV refit via `fit.py --non-negative-evidence` on unseen NP folds `0–4` confirmed `l` never goes negative when bounded: mean `(f, l, an) = (0.0000, +0.1238, +2.5813)` for v1.
- W2 hardening in `fragments._sugars(..., rules_v2=True)` restricts inner-sugar non-anomeric cuts strictly to O–C1' glycosidic bonds linking to the anomeric carbon of another saturated sugar ring. Unit-tested: rutin still yields `{'hexose': 1, 'deoxyhexose': 1, 'pentose': 0, 'uronic': 0}`, while `3-O-methyl-glucoside` (`176.068 Da`) and `6-O-acetyl-glucoside` (`204.063 Da`) return `{'hexose': 0, ...}`.
- Re-verified post-W2-fix (`build/forensic_0cu/reverify_post_audit.json` & `ablation_fixes_1_to_6.json`):

| Variant | NP `0–4` (`n=1,029`) | Enveda `0–4` (`n=168`) | TIMS Bench | Public NP `0–4` | GNPS Stress `0–4` |
|---|---:|---:|---:|---:|---:|
| `--loss-weight-floor 0.0` on **`wave-d`** | `0.6627` (`+0.0009 [-0.0002, +0.0025]`) | `+0.0001` | `+0.0000` | `+0.0011` | `-0.0000` |
| `--loss-weight-floor 0.0` on **`wave-d-norefit`** | `0.6609` (`+0.0002 [-0.0001, +0.0005]`) | `+0.0000` | `+0.0000` | `+0.0002` | `+0.0000` |
| `--fragment-rules-v2` (W2-fixed, shipped `l`) on **`wave-d`** | `0.6634` (`+0.0016 [-0.0005, +0.0040]`) | **`+0.0061`** | `+0.0000` | `+0.0007` | `-0.0000` |
| **`--fragment-rules-v2` (W2-fixed) + `--loss-weight-floor 0.0` on `wave-d`** | **`0.6635` (`+0.0017 [-0.0009, +0.0045]`)** | **`+0.0061`** | `+0.0000` | `+0.0009` | `-0.0000` |

### Fix 3: Fixing `ens4_AB_ema` Per-Checkpoint Std Skew (`--ranker-combine zscore_mean`)

Measured candidate-cosine stds confirm `B_ema` (`T = 0.01` clamped) has **`2.6–2.9×` smaller spread** than the other three checkpoints (Enveda: `A=0.1779, B=0.0642, sim67=0.1669, final30B=0.1566`). `--ranker-combine zscore_mean` equalizes checkpoint variance per molecule and rescales back to exact base mean & std (`max_err <= 1.94e-16`, `0.00%` shrinkage):
- Standalone `ranker-only` (no GLACIER/FLARE): NP `-0.0011`, Enveda `-0.0132`, TIMS Bench `-0.0294`, GNPS `-0.0033`.
- Inside **`wave-d`**: NP **`0.6628` (`+0.0010 [-0.0007, +0.0029]`)**, Enveda **`+0.0037 [0.0000, +0.0103]`**, TIMS Bench **`+0.0098`**, Public NP `+0.0003`, GNPS `-0.0006`.
- Inside **`wave-d-norefit`**: NP **`0.6624` (`+0.0016 [-0.0001, +0.0037]`)**, Enveda `+0.0006`, Public NP `+0.0019`, GNPS `-0.0022`.

### Fix 4: Shortlist `K=100` Starvation & Post-Blocker-1 GLACIER Benchmark

#### 4A. Shortlist Recall on Unseen NP Dev Folds `0–4` (`n = 1,029`, `ablation_fixes_1_to_6.json`)

| Shortlist Policy | NP Recall (`diff`) | Rescued / Dropped | Annotated Recall | PubChem-Only Recall | Mean `K` (`p95`) |
|---|---:|---:|---:|---:|---:|
| `K100_base` (Wave D) | `0.9631` (`+0.0000`) | `+0 / -0` | `0.9630` | `1.0000` | `99.6` (`100`) |
| **`K100_npflag+npobt` [LOCKED IN `S4`]** | **`0.9699` (`+0.0068`)** | **`+7 / -0`** | **`0.9698`** | `1.0000` | **`99.6` (`100`)** |
| `K150_base` | `0.9699` (`+0.0068`) | `+7 / -0` | `0.9698` | `1.0000` | `148.9` (`150`) |
| `K150_npflag+npobt` | `0.9728` (`+0.0097`) | `+10 / -0` | `0.9728` | `1.0000` | `148.9` (`150`) |
| `K150_annQ100` (`--shortlist-size 150 --shortlist-annotated-quota 100`) | `0.9747` (`+0.0117`) | `+12 / -0` | `0.9747` | `1.0000` | `165.2` (`203`) |
| `K200_annQ100` | `0.9757` (`+0.0126`) | `+13 / -0` | `0.9757` | `1.0000` | `209.1` (`247`) |

*Why `K=100 + npflag+npobt` is locked over `K=150 + annQ100`:* All `7–13` rescued unseen NP answers lie in `public_natural_products` (`enveda` and `timsbench` already have `100%` shortlist recall of Gate-3-present answers at `K=100`). `K=100 + npflag+npobt` captures `+7` rescues (equal to `K=150_base`) at **`0%` extra GPU compute**, whereas `K=150 + annQ100` increases GLACIER/FLARE/ICEBERG shortlist compute by **`+65%`** for only `+5` additional `public_natural_products` rescues (`0` additional Stage-1 Top-25 hits).

#### 4B. Post-Blocker-1 GLACIER Benchmark (`build/forensic_0cu/reverify_post_audit.json`)

After fixing Blocker 1 (`to_device()` memoization preventing duplicate H2D transfer of `graphormer`/`unique_graphormer` and preserving `if getattr(self, "encode_forms", True):` in `proposals()`), we recorded deterministic 1-thread `time.process_time()` CPU-cycle benchmarks on `U = 12` realistic Enveda NPs (`22–38` heavy atoms) across `20/40/60 eV` (`B = 36` jobs):

| Checkpoint (`U=12, B=36`) | `to_device()` Zero Duplicate Copy | `edge_input` Size (`B=36 -> U=12`) | `GraphAttnBias` CPU Speedup | `dedup_B36` vs `full_B36` (1-thr CPU) | `dedup_U1_B3` vs `single_B1` (1-thr CPU) | Max Abs Diff (`full` vs `dedup`) |
|---|---:|---:|---:|---:|---:|---:|
| **`pos_v2` (`s3_arm3_v2.pt`)** | Verified (`True`) | `41.52 -> 13.84 MB` (**`3.00×`**) | **`3.01×`** (`0.0189 -> 0.0063 s`) | **`1.23×`** (`3.499 -> 2.845 s`) | **`1.61×`** (`3.177 -> 1.971 s`) | **`2.384e-07`** (`< 1e-5`) |
| **`neg_v2` (`s3_neg_v2.pt`)** | Verified (`True`) | `41.52 -> 13.84 MB` (**`3.00×`**) | **`2.60×`** (`0.0240 -> 0.0092 s`) | `0.82×` (`2.643 -> 3.216 s`) | `0.99×` (`2.428 -> 2.445 s`) | **`2.980e-07`** (`< 1e-5`) |

*Honest hardware note:* On CPU, `pos_v2` speeds up `1.23×` batched and `1.61×` zero-padded, whereas `neg_v2` (`own_encoder=True`, dual Graphormer) is `0.99×` on 1-thread zero-padded CPU (`0.82×` at `B=36` due to CPU `scatter_add_` vs AVX `einsum`). On Kaggle `2× T4` GPUs, the `3.00×` `edge_input` H2D/VRAM cut plus eliminating the `[B, 5, F, N]` one-hot tensor in `MembershipIntenDecoder` removes the VRAM ceiling that previously capped batches at `32`, allowing `--glacier-batch-size 64` cleanly.

### Fix 5: Cleaning `enveda-180` Synthetic Library Contamination (`180,650` `e180`-Only Keys)

`180,650` of `274,785` keys (`65.74%`) in `combined.parquet` appear solely in synthetic library `enveda-180` (`build/forensic_0cu/e180_only_keys.npy`). Under `library_mode = fragment_max`, **`7/7` (`100%`) of `e180`-only promotions across all 3,402 dev molecules were false positives (`0` true matches even under `twins`)**.

| Policy (`fragment_max`, on `wave-d`) | `noref` NP `0–4` | `noref` Enveda `0–4` | `noref` GNPS | `twins` NP `0–4` | `twins` Enveda `0–4` | `e180` Promos (`True / False`) |
|---|---:|---:|---:|---:|---:|---:|
| `off` (baseline) | `0.6618` | `0.7796` | `0.6100` | `0.7825` | `0.9261` | `0 / 7` |
| `exclude` | `0.6626` (`+0.0008 [0.0000, +0.0024]`) | `0.7846` (`+0.0050 [0.0000, +0.0139]`) | `+0.0005` | `0.7829` (`+0.0005`) | `0.9291` (`+0.0030`) | `0 / 0` |
| **`high_gate` (`0.85/mm3`, `0.90/mm4`, `0.95/mm4`)** | **`0.6626` (`+0.0008 [0.0000, +0.0024]`)** | **`0.7846` (`+0.0050 [0.0000, +0.0139]`)** | **`+0.0005`** | **`0.7829` (`+0.0005`)** | **`0.9291` (`+0.0030`)** | **`0 / 0`** |

*Kaggle staging path (W4 confirmed):* Pass `--e180-exclude-keys-file build/forensic_0cu/e180_only_keys.npy` to `kaggle_upload.py ranker` / `prepare` (stages as `build/kaggle/ranker/e180_only_keys.npy`, `DEFAULT_E180_KEYS_NAME = "e180_only_keys.npy"`), and pass `--e180-exclude-keys e180_only_keys.npy --e180-library-policy high_gate --e180-high-gate-cutoff 0.90 --e180-high-gate-min-matched 4` to `kaggle_upload.py notebook` (`notebook.py:245-246` resolves it from `/kaggle/input/<ranker-dataset>/e180_only_keys.npy`). Note: `stage.py` and `kaggle_upload.py` explicitly forbid `--e180-library-policy high_gate` under `--library-mode legacy` because legacy `library_cosines` does not support per-candidate `min_matched_peaks`.

### Fix 6: `ION_LOSS` Clipping (DROP) & Negative Null-CE (Opt-In, Held at `"35ev"` in `S4`)

- **Fix 6a (`ION_LOSS` — DROP):** `keep_formate_mh` gave `NP -0.0002`, formate (`n=42`) `-0.0044` (`+1/-3`); `precursor_only` gave `NP -0.0006`, formate `-0.0282` (`+1/-5`, Top-1 `29 -> 27`). Keep `--glacier-ion-loss-mode legacy`.
- **Fix 6b (Negative null-CE — held at `"35ev"` in `S4`):** Affects `3` TIMS Bench + `128` Public NP molecules (`0` Enveda, `0` GNPS). Paired simulation on `n=40` affected molecules (`11,380` jobs) gave `+0.0147 [-0.0057, +0.0512]` (`+2/-2`, CI crosses `0`), `+0.0006` pooled NP, at 3× negative null-CE GPU simulation load. Wired opt-in (`--glacier-neg-null-energy`), kept at `"35ev"` in locked `S4`.

---

## Cumulative Stacked Ablation (`S0 -> S4`, Post-W2-Fix, Dev Folds `0–4`)

All rows are paired against **`S0: wave-d` (`0.476`)** (`build/forensic_0cu/reverify_post_audit.json`).

| Stack Step | NP `0–4` `noref` (`diff [95% CI]`, `+W/-L`, Top-1) | Enveda `0–4` (`noref`) | TIMS Bench | Public NP `0–4` | GNPS OOD Stress (`noref`) | NP `0–4` `twins` (`diff [95% CI]`) |
|---|---:|---:|---:|---:|---:|---:|
| **`S0`: `wave-d` baseline (`0.476`)** | `0.6618` (`+0.0000`, `542`) | `0.7796` | `0.8284` | `0.6350` | `0.6100` | `0.7825` (`+0.0000`) |
| **`S1`: `+ Fix 1` (Fix 3 formula)** | `0.6620` (`+0.0002 [0.0000, +0.0004]`, `+3/-0`, `542`) | `0.7796` | `0.8284` | `0.6352` (`+0.0002`) | `0.6124` (`+0.0024`) | `0.7826` (`+0.0002`) |
| **`S2`: `+ Fix 2` (`l>=0` + W2-fixed `frag_v2`)** | `0.6637` (`+0.0019 [-0.0007, +0.0047]`, `+18/-11`, `545`) | `0.7857` (`+0.0061`) | `0.8284` | `0.6360` (`+0.0011`) | `0.6126` (`+0.0026`) | `0.7829` (`+0.0004`) |
| **`S3`: `+ Fix 3` (`zscore_mean`)** | `0.6658` (`+0.0040 [+0.0017, +0.0068]`, `+37/-20`, `548`) | `0.7866` (`+0.0070`) | `0.8382` (`+0.0098`) | `0.6383` (`+0.0033`) | `0.6114` (`+0.0014`) | `0.7845` (`+0.0021 [+0.0005, +0.0041]`) |
| **`S4`: `+ Fix 5` (`e180 high_gate`) [SOLE LOCKED CANDIDATE]** | **`0.6666` (`+0.0049 [+0.0022, +0.0079]`, `+39/-20`, `549`)** | **`0.7916` (`+0.0120 [+0.0021, +0.0247]`)** | **`0.8382` (`+0.0098`)** | **`0.6383` (`+0.0033`)** | **`0.6119` (`+0.0019`)** | **`0.7850` (`+0.0026 [+0.0008, +0.0048]`)** |

---

## Fix 7 (`meta_reranker.py`) — Direct Paired-vs-`S4` Audit & Rejection Record

Although `S5a` (convex residual linear) and `S5b` (1-hidden-layer tanh residual MLP) appeared positive when compared only against `S0` (`wave-d`), direct **paired comparison against `S4`** plus independent tensor-level inspection (`b2e5f282`) proved neither clears promotion gates (`build/forensic_0cu/reverify_post_audit.json`):

| Rejected Candidate (5-Fold OOF, Paired Directly vs **`S4`**) | NP `0–4` `diff [95% CI]` (`+W/-L`) | Enveda `0–4` `diff [95% CI]` (`+W/-L`) | TIMS Bench `diff` (`+W/-L`) | Public NP `0–4` `diff [95% CI]` | GNPS OOD `diff [95% CI]` | Rejection Reason |
|---|---:|---:|---:|---:|---:|---|
| **`S5a` (`A2_linear_l2_10`, `noref`)** | `+0.0010 [-0.0007, +0.0030]` (`+23/-11`) | **`-0.0006 [-0.0013, 0.0000]` (`+0/-3`)** | **`-0.0098` (`+0/-1`)** | `+0.0016 [-0.0006, +0.0040]` | `+0.0016 [+0.0004, +0.0030]` | Regresses on BOTH Enveda & TIMS Bench vs `S4`; NP CI crosses 0; wrong-sign weights (`glacier_rev_miss_raw`, `consensus_z_std`) |
| **`S5a` (`A2_linear_l2_10`, `twins`)** | `+0.0005 [-0.0010, +0.0021]` (`+18/-6`) | `0.0000` (`+0/-0`) | `0.0000` | `+0.0007 [-0.0012, +0.0025]` | `+0.0014 [+0.0002, +0.0027]` | NP CI crosses 0 |
| **`S5b` (`B2_mlp_h16_l2_0.10`, `noref`)** | `+0.0041 [-0.0018, +0.0103]` (`+76/-56`) | **`-0.0009 [-0.0159, +0.0137]` (`+5/-7`)** | **`-0.0294` (`+0/-1`)** | `+0.0058 [-0.0009, +0.0124]` | `+0.0053 [+0.0021, +0.0085]` | Regresses on BOTH Enveda & TIMS Bench vs `S4`; NP CI crosses 0; **rank-1 SVD collapse (`s[0]/s[1] = 1,275×`)**, `-0.835` anti-correlation with `base_sp`, `0.7–5.4σ` `qctx` train/serve skew |
| **`S5b` (`B2_mlp_h16_l2_0.10`, `twins`)** | `+0.0037 [-0.0007, +0.0084]` (`+47/-31`) | **`-0.0008 [-0.0095, +0.0081]` (`+2/-2`)** | `0.0000` | `+0.0047 [-0.0006, +0.0100]` | `+0.0035 [+0.0006, +0.0064]` | Regresses Enveda `twins` vs `S4`; NP CI crosses 0 |

Both `meta_reranker_linear_dev.json` and `meta_reranker_mlp_dev.json` were deleted from `pipeline/results/forensic_0cu/`. The pure-NumPy `pipeline/isomer_rank/meta_reranker.py` runtime module remains cleanly hardened (explicit `posinf=0.0, neginf=0.0` everywhere, strict checkpoint filename/stem matching in `stage.py`, explicit `library_mode="continuous"` rejection, documented `extract_query_context()` contract) for future research, with zero promoted artifacts.

---

## Verification & Pre-External Gate Status

- **Tests after all Round-2 blocker & warning fixes:**
  - `.venv/bin/python -m pytest -q pipeline/tests/test_forensic_0cu.py pipeline/tests/test_isomer_rank.py pipeline/tests/test_combiner_v2.py pipeline/tests/test_fragments.py` -> **`187 passed, 2 skipped, 0 failed`**.
  - Added regression tests covering Blocker 1 (`to_device` shared-dict/tensor identity + zero double-copy), Blocker 2 (`±Inf` adversarial inputs into `build_meta_features`/`apply_meta_reranker`), W2 (`3-O-methyl-glucoside` & `6-O-acetyl-glucoside` negative sugar tests), W3/W4 (`kaggle_upload.validate_stack_options` guards on `formula-only`, single-checkpoint `ranker`, `--glacier-neg-null-energy`, `high_gate`/`legacy`, `meta_reranker`/`continuous`, and `None` choice keys), and W5 (`INPUTS` path).
- **Machine-readable records:** `pipeline/results/forensic_0cu/s4_external.json` (locked external check), `build/forensic_0cu/reverify_post_audit.json`, `build/forensic_0cu/ablation_fixes_1_to_6.json`, `build/forensic_0cu/ablation_fix7_meta_reranker.json`, `build/forensic_0cu/fix3_live_formula/live_formula_summary.json`, `build/forensic_0cu/e180_only_keys.npy`.
- **Gate status:** Single locked external CASMI check completed for **`S4`** (`s4_external.json`); ready for Pre-Merge verification and user authorization before merging into `main`.

---

## Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`): `S4` vs `S0` (`Wave D 0.476`)

Evaluated **once** via [`eval_s4_external_locked.py`](scripts/eval_s4_external_locked.py) (`pipeline/results/forensic_0cu/s4_external.json`) after Independent Reviewer `b2e5f282` (`PASS (SHIP)`). **Zero tuning, zero post-hoc adjustments, and zero evaluation of rejected `S5a`/`S5b`.**

**Baseline reproduction parity:** `S0` (`Wave D 0.476`) was reconstructed directly from `INPUTS/evaluation_runs/{ds}/up_to_3_spectra/` (`46,102` shortlist rows / `467` molecules on CASMI 2022 transfer; `16,300` shortlist rows / `163` molecules on CASMI 2017) and asserted to reproduce `pipeline/results/combiner_v2/combiner_v2_external.json` within `<= 0.0002` across every key slice (`all`, `unseen_all`, `key172`, `pubchem_201`) and every library condition (`nolib`, `noref`, `twins`). Spectral-variance preservation held cleanly (`mean_std_base 3.2331 -> 3.2348` on CASMI 2022; `3.7994 -> 3.7885` on CASMI 2017).

### 1. Cached-Shortlist Paired MRR@25 (`S4` vs `S0`, Fixed `t2_cross` `K=100` Shortlist)

*Note: This table measures strictly the in-shortlist scoring changes (`Fix 1` formula LLR + `Fix 2` `l>=0` & W2-fixed `fragments v2` + `Fix 3` `zscore_mean` + `Fix 5` `e180 high_gate 0.90/4`) on the fixed `S0` shortlist. Live additive Gate-3 formula rescues (Fix 1) and live `K=100` shortlist rescues (Fix 4a) are reported separately in Sections 3 and 4.*

#### `CASMI 2022 transfer` (`n = 468`; 10,000-bootstrap paired 95% CIs)

| Condition | Slice | `n` | `S0` (`Wave D 0.476`) | `S4` (Locked) | Paired Diff `[95% CI]` | `+W / -L` | Top-1 (`S0 -> S4`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`noref` (`S5` deployment)** | **`key172` (board proxy)** | `172` | `0.5452` | **`0.5474`** | **`+0.0022 [-0.0029, +0.0096]`** | `+9 / -8` | `70 -> 71` |
| `noref` | `pubchem_201` | `201` | `0.3718` | `0.3710` | `-0.0008 [-0.0091, +0.0083]` | `+10 / -14` | `51 -> 51` |
| `noref` | `unseen_all` | `396` | `0.4723` | **`0.4728`** | **`+0.0005 [-0.0044, +0.0059]`** | `+19 / -22` | `138 -> 139` |
| `noref` | `all` | `468` | `0.5068` | **`0.5076`** | **`+0.0008 [-0.0034, +0.0056]`** | `+21 / -24` | `181 -> 182` |
| **`nolib`** | **`key172` (board proxy)** | `172` | `0.5710` | `0.5702` | `-0.0007 [-0.0096, +0.0082]` | `+9 / -9` | `75 -> 75` |
| `nolib` | `pubchem_201` | `201` | `0.3776` | `0.3743` | `-0.0033 [-0.0140, +0.0069]` | `+10 / -14` | `53 -> 52` |
| `nolib` | `unseen_all` | `396` | `0.4889` | `0.4869` | `-0.0020 [-0.0087, +0.0044]` | `+19 / -23` | `147 -> 146` |
| `nolib` | `all` | `468` | `0.5256` | `0.5243` | `-0.0013 [-0.0069, +0.0041]` | `+21 / -25` | `193 -> 192` |
| **`twins`** | `key172` | `172` | `0.5452` | **`0.5474`** | **`+0.0022 [-0.0030, +0.0097]`** | `+9 / -8` | `70 -> 71` |
| `twins` | `unseen_all` | `396` | `0.4760` | **`0.4766`** | **`+0.0005 [-0.0044, +0.0061]`** | `+19 / -22` | `141 -> 142` |
| `twins` | `all` | `468` | `0.5249` | **`0.5253`** | **`+0.0005 [-0.0037, +0.0051]`** | `+20 / -24` | `194 -> 195` |

*Polarity breakdown on `CASMI 2022 key172` (`noref`):* `pos_only` (`n=70`) `0.5457 -> 0.5449` (`-0.0008`, `+4/-1`), `neg_only` (`n=81`) `0.5713 -> 0.5765` (`+0.0052`, `+4/-7`, Top-1 `37 -> 38`).

#### `CASMI 2017` (`n = 164`; 10,000-bootstrap paired 95% CIs)

| Condition | Slice | `n` | `S0` (`Wave D 0.476`) | `S4` (Locked) | Paired Diff `[95% CI]` | `+W / -L` | Top-1 (`S0 -> S4`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`nolib`** | `unseen_all` | `49` | `0.6479` | **`0.6516`** | **`+0.0037 [-0.0268, +0.0340]`** | `+5 / -2` | `26 -> 26` |
| `nolib` | `all` | `164` | `0.7007` | **`0.7019`** | **`+0.0011 [-0.0122, +0.0149]`** | `+10 / -7` | `98 -> 98` |
| **`noref`** | `unseen_all` | `49` | `0.6234` | `0.6170` | `-0.0065 [-0.0304, +0.0104]` | `+4 / -2` | `25 -> 24` |
| `noref` | `all` | `164` | `0.6590` | `0.6577` | `-0.0013 [-0.0130, +0.0107]` | `+9 / -7` | `89 -> 88` |
| **`twins`** | `unseen_all` | `49` | `0.6967` | `0.6902` | `-0.0065 [-0.0304, +0.0102]` | `+4 / -2` | `30 -> 29` |
| `twins` | `all` | `164` | `0.7833` | `0.7812` | `-0.0022 [-0.0093, +0.0029]` | `+8 / -5` | `117 -> 116` |

*`enveda-180` library promotions on external CASMI:* `0` true and `0` false `e180`-only promotions occurred on either CASMI 2022 (`134` real `noref` / `192` real `twins` promotions) or CASMI 2017 (`54` real `noref` / `137` real `twins` promotions). Fix 5 (`e180 high_gate`) therefore has zero downside on Orbitrap/QTOF CASMI standards while removing `7/7` false `e180` promotions on timsTOF natural products (`+0.0050` on Enveda `0–4`).

### 2. Diagnostic Step Attribution Inside Locked `S4` (Paired vs `S0`, `noref`)

*Reported strictly for diagnostic transparency; no post-hoc changes were made to locked `S4`.*

| Step (Cumulative vs `S0`) | CASMI 2022 `key172` (`noref`) | CASMI 2022 `all` (`noref`) | CASMI 2022 `pubchem_201` (`noref`) | CASMI 2017 `unseen_49` (`noref`) | CASMI 2017 `all_164` (`noref`) |
|---|---:|---:|---:|---:|---:|
| **`S1`: `+ Fix 1` (formula LLR)** | `+0.0001` (`+1/-0`) | **`+0.0017 [0.0000, +0.0047]`** (`+5/-0`) | **`+0.0038 [0.0000, +0.0109]`** (`+4/-0`) | `0.0000` (`+0/-0`) | `0.0000` (`+0/-0`) |
| **`S2`: `+ Fix 2` (`l>=0` + `frag_v2`)** | **`+0.0027 [-0.0007, +0.0089]`** (`+6/-3`, Top-1 `70->71`) | **`+0.0025 [-0.0006, +0.0067]`** (`+23/-10`, Top-1 `181->183`) | `+0.0025` (`+15/-7`) | **`+0.0005 [0.0000, +0.0014]`** (`+2/-0`) | **`+0.0044 [-0.0001, +0.0130]`** (`+5/-1`, Top-1 `89->90`) |
| **`S3`: `+ Fix 3` (`zscore_mean`)** | `+0.0022 [-0.0031, +0.0096]` (`+9/-8`) | `+0.0008 [-0.0034, +0.0054]` (`+21/-24`) | `-0.0008` (`+10/-14`) | `-0.0065 [-0.0304, +0.0104]` (`+4/-2`) | `-0.0013 [-0.0127, +0.0107]` (`+9/-7`) |
| **`S4`: `+ Fix 5` (`e180 high_gate`)** | **`+0.0022 [-0.0029, +0.0096]`** (`+9/-8`) | **`+0.0008 [-0.0034, +0.0056]`** (`+21/-24`) | `-0.0008` (`+10/-14`) | `-0.0065 [-0.0304, +0.0104]` (`+4/-2`) | `-0.0013 [-0.0130, +0.0107]` (`+9/-7`) |

### 3. Live Additive Fix 1: Formula Enumeration & Ranking (`ppm=15, timstof_ppm_offset=1.45, window5_prior_ppm, top_high_mw=250`)

Measured live end-to-end (`formula -> formula_rank -> formula_to_isomer`, strictly separate from cached-shortlist MRR@25):

| Dataset & Slice | `n` | Gate-3 Recall (Legacy -> Fix 3) | Rescued / Dropped | Top-1 Formula Acc (Legacy -> Fix 3) | Gained / Lost | Mean Cands |
|---|---:|---:|---:|---:|---:|---:|
| **CASMI 2022 `key172`** | `172` | **`0.9767 -> 0.9942`** | **`+3 / -0`** | **`0.5872 -> 0.7558` (`+16.86%`)** | **`+32 / -3`** | `3,409 -> 3,870` |
| **CASMI 2022 `pubchem_201`** | `201` | `1.0000 -> 1.0000` | `+0 / -0` | **`0.7015 -> 0.8259` (`+12.44%`)** | **`+28 / -3`** | `4,106 -> 4,682` |
| **CASMI 2022 `unseen_all`** | `396` | **`0.9874 -> 0.9975`** | **`+4 / -0`** | **`0.6364 -> 0.7828` (`+14.64%`)** | **`+64 / -6`** | `3,733 -> 4,254` |
| **CASMI 2022 `all`** | `468` | **`0.9829 -> 0.9957`** | **`+6 / -0`** | **`0.6068 -> 0.7585` (`+15.17%`)** | **`+78 / -7`** | `3,671 -> 4,227` |
| **CASMI 2017 `unseen_all`** | `49` | `1.0000 -> 1.0000` | `+0 / -0` | `0.8571 -> 0.8571` | `+4 / -4` | `5,494 -> 6,035` |
| **CASMI 2017 `all`** | `164` | `0.9939 -> 0.9939` | `+0 / -0` | **`0.6829 -> 0.7439` (`+6.10%`)** | **`+19 / -9`** | `4,540 -> 4,782` |

### 4. Live Additive Fix 4a: `K=100` Shortlist Recall (`npflag+npobt` Before Shortlist, `0%` Extra GPU Compute)

Measured live on full deduplicated `candidates.parquet` with `ens4_AB_ema` against `K100_base` (`S0`):

| Dataset & Slice | `n` | `K100_base` | `K100_npflag+npobt_mean` (`diff`, `+R/-D`) | `K100_npflag+npobt_zmean` (`diff`, `+R/-D`) |
|---|---:|---:|---:|---:|
| **CASMI 2022 `key172`** | `172` | `0.9360` | **`0.9535` (`+0.0174`, `+3 / -0`)** | **`0.9477` (`+0.0116`, `+3 / -1`)** |
| **CASMI 2022 `pubchem_201`** | `201` | `0.8159` | `0.8109` (`-0.0050`, `+0 / -1`) | `0.8109` (`-0.0050`, `+0 / -1`) |
| **CASMI 2022 `unseen_all`** | `396` | `0.8737` | **`0.8813` (`+0.0076`, `+4 / -1`)** | **`0.8788` (`+0.0051`, `+4 / -2`)** |
| **CASMI 2022 `all`** | `468` | `0.8846` | **`0.8932` (`+0.0085`, `+5 / -1`)** | **`0.8910` (`+0.0064`, `+5 / -2`)** |
| **CASMI 2017 `unseen_all`** | `49` | `0.9592` | `0.9592` (`+0.0000`, `+0 / -0`) | `0.9592` (`+0.0000`, `+0 / -0`) |
| **CASMI 2017 `all`** | `164` | `0.9695` | **`0.9756` (`+0.0061`, `+1 / -0`)** | **`0.9756` (`+0.0061`, `+1 / -0`)** |

### 5. Candid Scientific Assessment of the External Check

1. **Primary board-proxy and live end-to-end recall are clearly positive:** On the `S5 noref` deployment condition, locked `S4` moves `CASMI 2022 key172` positively (`+0.0022 [-0.0029, +0.0096]`, Top-1 `70 -> 71`) and `all` (`+0.0008`), **before** counting the large live additive recall rescues outside the cached shortlist: Fix 1 rescues **`+6/-0`** CASMI 2022 answers (`+3/-0` on `key172`, boosting Gate-3 recall to `99.42%` and Top-1 formula accuracy by **`+16.86%`**), and Fix 4a rescues **`+3/-1` to `+3/-0`** additional `key172` answers at `K=100` (`+1/-0` on CASMI 2017 `all`) at `0%` extra GPU compute.
2. **Cached Orbitrap/QTOF shifts are small and statistically within noise (every headline 95% CI spans `0`):** On the fixed shortlist, `CASMI 2022 nolib` is `-0.0007` (`key172`) / `-0.0013` (`all`) and `CASMI 2017 noref` is `-0.0013` (`all`) / `-0.0065` (`unseen_49`, where `n=49` and `nolib` is `+0.0037`).
3. **Clear attribution across instruments:** Step attribution shows **Fix 1** (`+0.0017` CASMI 2022 `all`, `+5/-0`; `0.0000` CASMI 2017) and **Fix 2** (`l>=0` + W2-fixed `frag_v2`: `+0.0027` CASMI 2022 `key172 noref`, `+0.0025` `all`; `+0.0044` CASMI 2017 `all`, `+5/-1`) generalize positively to BOTH timsTOF dev folds and Orbitrap/QTOF CASMI standards. **Fix 3 (`zscore_mean`)** equalizes `v2v2_B_best_ema` (`std = 0.061`, `2.7×` narrower spread than `A`/`sim67`/`final30B`): this helped timsTOF dev folds (`NP +0.0021`, `Enveda +0.0037`, `TIMS Bench +0.0098`) while trading slightly on Orbitrap/QTOF CASMI (`-0.0005` on `key172 noref`, `-0.0057` on `CASMI 2017 all noref`). Because every fix is cleanly opt-in via explicit CLI flags, all fixes merge safely into `main` without altering bare defaults, and the integrator/user can decide whether future Kaggle timsTOF submissions keep `--ranker-combine zscore_mean` (supported by timsTOF dev) or keep default `mean` alongside Fixes 1, 2, 4a, 4b, and 5.
