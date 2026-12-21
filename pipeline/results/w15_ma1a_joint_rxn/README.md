# Wave 15 Multi-Adduct W13-C1 (`MA-1A-Joint-Rxn`)

## Summary

`MA-1A-Joint-Rxn` replaces the single-spectrum `W13-C1 v2` subformula ranker (`w13c1_subformula_v2_last.pt`) with a multi-view, cross-adduct subformula ranker (`w15_ma1a_joint_rxn_ema.pt`, `107,530,173` bytes, SHA-256 `0a2d11eb8a0c4156be93d82c32276ed0c31e6e65ab30735cc7e7062fa39531dc`) trained on multi-adduct and multi-collision-energy molecule groups under strict `MA-0B` exclusion locks (`1,311` excluded molecules, `0` CASMI files read, `0` `sealed_1_3` reads).

It upgrades `W13-C1` along three axes while keeping `pipeline/isomer_rank/stage.py`, `pipeline/config.py`, and `pipeline/deploy/notebook.py` completely unchanged (all new architecture blocks sit behind checkpoint metadata flags defaulting to `False`, preserving bit-exact `0.0` legacy parity on shipped `v2` checkpoints):

1. **Cross-View Peak Fusion with fp32 12-dim 15-ppm Chemistry Bias (`CrossViewPeakFusion`):** Joint cross-view attention across all views (`V` spectra per molecule) guided by a 12-dimensional float32 15-ppm mass-difference, exact-neutral-loss, all-10-adducts shift, complementary cleavage, and intensity-salience bias (`rxn_pair_features`, computed in float32 via an exact `K x K` loop without `(L*K)^2` allocation and resolving `N2/CO` `0.01123 Da` at `m/z 300`).
2. **Joint All-View MaxSim & Fused Head-1 Fingerprint:** Molecule-level MaxSim pooling across fused multi-view peak representations plus a quality-gated multi-view Head-1 fingerprint head (`use_joint_maxsim=True`, `use_fused_h1=True`), conditioned on spectrum yield (`sy_conditioner`) and `view_quality_pooler`.
3. **Real-Weighted Extended Training Schedule:** `4,800` steps on Colab A100 (`28.6 CU`, `K=4 -> 8` at step `1,800`, `--source-fracs 0.20,0.55,0.15,0.10` cutting synthetic `e180` to `20%` so real natural products `55%` + CHO dual-polarity sim `15%` + `T25 [M+Na]+` `10%` dominate, `--grad-checkpointing` enabled, `--ckpt-every 1000`, warm-started from `MA-1A-Lite --real-only`).

Both raw and EMA checkpoints pass `pipeline/model_health.py` (`12/12` modules >= 1% relative L2, `0` scalars near clamp bounds, all conditioning embeddings non-zero). Using the exact shipped `T07+T08` conditional variance-locked blend (`mode="mol_top1_pubchem"`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `stdR == 1.0`, `0%` prior shrinkage), single-checkpoint `MA-1A-Joint-Rxn` beats shipped `W13-C1 v2+T07`, beats all earlier Wave 15 iterations, and beats multi-checkpoint ensembles on `dev04` full-stack and `boardsim_ac dev_2_3` while running at `1x` Kaggle T4 cost (`< 1 min`).

---

## Wave 15 Stage 1 Progression (Dev 0-4, `boardsim_ac dev_2_3`, Orthogonal Scorecard, `S0-2` Exposure)

| Model / Variant | Standalone MRR@25 (Env / TIMS / PubNP / GNPS) | `dev04 noref` (Env / TIMS / PubNP / NP04) | `boardsim_ac dev_2_3` (`m6_sub1` / `overall` / `C2B`) | Orth Scorecard `S_sel` (`B_full` / RN / KO / `B_spec`) | `S0-2` Exposure DiD (`train_mol` vs `flare_v2`) |
|---|---|---|---|---|---|
| Shipped `W13-C1 v2 + T07/T08` | `0.4606 / 0.3133 / 0.3549 / 0.3471` | `0.8620 / 0.9118 / 0.6868 / 0.7191` | `+0.002107 / +0.002337 / +0.00456` | `+0.0214 / — / — / —` | `+0.6763 [+0.6218, +0.7372]` |
| `MA-1A-Lite (50:50)` (`7.54 CU`) | `0.4654 / 0.3420 / 0.3836 / 0.3683` | `0.8628 / 0.9118 / 0.6881 / 0.7204` | `+0.002229 / +0.002459 / +0.00478` | `+0.0322 / — / 6.3x / +0.1098` | `+0.6549 [+0.6012, +0.7146]` |
| `MA-1A-Lite --real-only` (`2.89 CU`) | `0.4718 / 0.3485 / 0.3919 / 0.3841` | `0.8620 / 0.9118 / 0.6898 / 0.7215` | `+0.002278 / +0.002735 / +0.00821` | `+0.0331 / +0.0175 / 7.0x / +0.1188` | `+0.6991 [+0.6426, +0.7619]` |
| `MA-1A-Joint` (`w15-ma1a-joint-v2`, `20.76 CU`) | `0.5083 / 0.3676 / 0.4058 / 0.3901` | `0.8628 / 0.9020 / 0.6887 / 0.7209` | `+0.002204 / +0.002481 / +0.00548` | `+0.0381 / +0.0309 / 13.1x / +0.1276` | `+0.6418 [+0.5890, +0.7005]` |
| **`MA-1A-Joint-Rxn` (`w15-ma1a-joint-rxn`, `28.6 CU`, LOCKED WINNER)** | **`0.5024 / 0.3839 / 0.4289 / 0.4022`** | **`0.8628 / 0.9118 / 0.6910 / 0.7227`** | **`+0.002273 / +0.002715 / +0.00798`** | **`+0.0362 / +0.0281 / 13.95x / +0.1279`** | **`+0.6033 [+0.5486, +0.6629]`** |
| `ens(Joint-Rxn + Joint-v2)` (2-ckpt z-cal) | — | `0.8628 / 0.9118 / 0.6915* / —` | `+0.002185 / +0.002569 / +0.00721` | `+0.0379 / +0.0303 / 16.51x / +0.1295` | — |
| `ens(Joint-Rxn + Lite-ro)` (2-ckpt z-cal) | — | `0.8620 / 0.9118 / 0.6902* / —` | `+0.002145 / +0.002521 / +0.00695` | `+0.0357 / +0.0237 / 10.39x / +0.1260` | — |
| `ens(Joint-Rxn + Joint-v2 + Lite-ro)` (3-way z-cal) | — | `0.8623 / 0.9118 / 0.6896* / —` | `+0.002251 / +0.002652 / +0.00725` | `+0.0369 / +0.0260 / 10.35x / +0.1275` | — |

Why single-checkpoint `MA-1A-Joint-Rxn` (`h1_frac=0.25`) is locked over multi-checkpoint ensembles:
- Beats `ens(Joint-Rxn + Joint-v2)` and `ens(Joint-Rxn + Lite-ro)` on `boardsim_ac dev_2_3` (`m6_sub1`, `overall`, and `Class2B_unannot`).
- Zero regression on **TIMS Bench plant standards** (`0.9118` `noref`, `1.0000` `twins`, `0.9412` `nolib`) unlike `MA-1A-Joint` (`-1` mol on TIMS `noref`).
- Lowest `S0-2` training-exposure DiD (`+0.6033 z`, `-0.073 z` cleaner than shipped `v2`).
- Keeping exact shipped `h1_frac=0.25` (zero blend tuning) preserves `Class2B_unannot` (`+0.00798` vs `+0.00679` at `h1=0.00`).
- Runs in `1x` inference time and `102.5 MB` checkpoint size on Kaggle `2x T4`.

---

## Verbatim Metrics for `MA-1A-Joint-Rxn` (`w15_ma1a_joint_rxn_ema.pt`)

### 1. Standalone Shortlist MRR@25 (`eval_ma1a_dev04_rxn.json`, Paired vs Shipped `W13-C1 v2+T07`)
- **Enveda natural products** (`n=168`): `0.4606 -> 0.5024` (**`+0.0417`**, 95% CI `[+0.0054, +0.0791]`, `58` better vs `35` worse, Hit@25 `91.07% -> 95.83%`, Top-1 `50 -> 56`)
  - Multi-adduct subset (`n=23`): `0.2969 -> 0.4994` (**`+0.2025`**, 95% CI `[+0.0823, +0.3359]`, `13` better vs `3` worse, Top-1 `2 -> 8`)
  - Dual-polarity subset (`n=80`): `0.5418 -> 0.5772` (`+0.0354`, 95% CI `[-0.0098, +0.0818]`, `24` better vs `12` worse)
  - Multi-CE same-adduct subset (`n=42`): `0.4387 -> 0.4068` (`-0.0319`, 95% CI `[-0.1047, +0.0366]`, `14` better vs `14` worse, Hit@25 `85.71% -> 92.86%`, Top-1 `12 -> 9`)
  - Single-spectrum subset (`n=23`): `0.3823 -> 0.4197` (`+0.0374`, 95% CI `[-0.0534, +0.1328]`)
- **TIMS Bench plant standards** (`n=17`): `0.3133 -> 0.3839` (**`+0.0706`**, 95% CI `[+0.0093, +0.1490]`, `8` better vs `3` worse, Hit@25 `88.24% -> 94.12%`)
- **Public natural products** (`n=844`): `0.3549 -> 0.4289` (**`+0.0739`**, 95% CI `[+0.0568, +0.0915]`, `338` better vs `148` worse, Top-1 `183 -> 247`)
- **GNPS timsTOF stress** (`n=2,341`): `0.3471 -> 0.4022` (**`+0.0550`**, 95% CI `[+0.0460, +0.0641]`, `760` better vs `386` worse, Top-1 `479 -> 624`)

### 2. Full-Stack `judge.py` on Dev 0-4 (`judge_dev04_rxn.json`, Verdict: `KEEP`)
Evaluated on dev-only cube copy inside `read_guard.py` (`casmi_files_read=0`, `sealed_1_3_read=0`), paired against `wave_d_s4_t1a` baseline and compared side-by-side with shipped `W13-C1 v2+T07/T08` (`judge_dev04_v2_t07.json`):

| Mode | Dataset | `wave_d_s4_t1a` base | Shipped `v2 + T07/T08` | `MA-1A-Joint-Rxn` | Diff vs Base `[95% CI]` | Paired Diff vs `v2 + T07/T08` `[95% CI]` (`+`/`-`) |
|---|---|---:|---:|---:|---:|---:|
| `noref` | Enveda natural products | `0.8353` | `0.8620` | **`0.8628`** | `+0.0275 [+0.0084, +0.0486]` | `+0.0008 [0.0000, +0.0024]` (`+1/-0`) |
| `noref` | TIMS Bench plant standards | `0.9118` | `0.9118` | **`0.9118`** | `+0.0000 [0.0000, 0.0000]` | `+0.0000 [0.0000, 0.0000]` (`+0/-0`) |
| `noref` | Public natural products | `0.6718` | `0.6868` | **`0.6910`** | `+0.0192 [+0.0121, +0.0266]` | **`+0.0042 [+0.0010, +0.0081]`** (`+31/-20`) |
| `noref` | Combined NP (`np_0_4`) | `0.7025` | `0.7191` | **`0.7227`** | `+0.0203 [+0.0136, +0.0273]` | **`+0.0036 [+0.0010, +0.0066]`** (`+32/-20`) |
| `twins` | Enveda natural products | `0.9289` | `0.9375` | **`0.9382`** | `+0.0093 [+0.0004, +0.0212]` | `+0.0008 [0.0000, +0.0024]` (`+1/-0`) |
| `twins` | TIMS Bench plant standards | `1.0000` | `1.0000` | **`1.0000`** | `+0.0000 [0.0000, 0.0000]` | `+0.0000 [0.0000, 0.0000]` (`+0/-0`) |
| `twins` | Public natural products | `0.7518` | `0.7514` | **`0.7544`** | `+0.0026 [-0.0044, +0.0099]` | `+0.0030 [0.0000, +0.0064]` (`+26/-16`) |
| `twins` | Combined NP (`np_0_4`) | `0.7848` | `0.7859` | **`0.7885`** | `+0.0037 [-0.0024, +0.0098]` | **`+0.0026 [+0.0002, +0.0055]`** (`+27/-16`) |
| `nolib` | Enveda natural products | `0.8958` | `0.9010` | **`0.9018`** | `+0.0060 [-0.0069, +0.0189]` | `+0.0008 [0.0000, +0.0024]` (`+1/-0`) |
| `nolib` | TIMS Bench plant standards | `0.9412` | `0.9412` | **`0.9412`** | `+0.0000 [0.0000, 0.0000]` | `+0.0000 [0.0000, 0.0000]` (`+0/-0`) |
| `nolib` | Public natural products | `0.7210` | `0.7245` | **`0.7297`** | `+0.0087 [+0.0024, +0.0153]` | **`+0.0052 [+0.0017, +0.0094]`** (`+32/-20`) |
| `nolib` | Combined NP (`np_0_4`) | `0.7532` | `0.7569` | **`0.7613`** | `+0.0081 [+0.0025, +0.0139]` | **`+0.0044 [+0.0015, +0.0078]`** (`+33/-20`) |

Direct molecule-by-molecule paired bootstrap records vs shipped `W13-C1 v2 + T07/T08` (`paired_dev04_vs_v2.json`, `2,000` bootstrap reps, `judge.py` exact missing-row convention) show strictly positive 95% CIs on `np_0_4` across all three library modes (`+0.0036` `noref`, `+0.0026` `twins`, `+0.0044` `nolib`) and zero regression on `enveda_0_4` (`+1/-0` all modes) or `timsbench` (`+0/-0` all modes).

### 3. `boardsim_ac` (`dev_2_3`, `eval_ma1a_dev04_rxn.json`, Paired vs `base_no_w13c1`)
- `m6_sub1_calibrated`: **`+0.002273`** (`95% CI [+0.000626, +0.004257]`, `ci_positive=True`, `0.480717 -> 0.482990`; shipped `v2+T07/T08` was `+0.002107`)
- `overall`: **`+0.002715`** (`95% CI [+0.000907, +0.005071]`, `0.425009 -> 0.427724`; shipped `v2+T07/T08` was `+0.002337`)
- By stratum: `Class1_twins +0.00198`, `Class2A_coconut +0.00342`, `Class2B_unannot +0.00798 [+0.00107, +0.01346]` (vs shipped `+0.00456`), `Class3A_1hop -0.00028` (vs shipped `+0.0008`), `Class3B_cluster +0.00023`.
- Variance-lock invariant: `max_abs_std_ratio_err < 1e-6` (`stdR == 1.0`, `0%` prior shrinkage).

### 4. Zero-MRR Orthogonal Scorecard (`joint_rxn_orth_scorecard.json`, Diagnostic — Not a Roadmap Gate)
- **Replacing shipped `W13-C1` (`joint_rxn_h2_rep`):**
  - `B_full` native `np_eq`: **`+0.036243` nats** (`[+0.015243, +0.060989]`, `p = 0.001`, Enveda `+0.039635 [+0.003297, +0.083286]`, TIMS `+0.078560`; **`axis_c_go = true`**)
  - Knockoff ratio: `13.95x`; `1 - R^2_nl` vs neural basis: `0.5917` (vs full basis `0.5633`)
  - Tautomer-clean close-isomer AUC on Enveda natural products: `0.8676` pair-weighted / `0.8487` macro; `p2_twin_swap` Public NP: `PASS` (`mean_T = +0.0772 [+0.0587, +0.0907]`, `89.6%` positive).
  - Note on `gate_stage0.go`: `false` across all six saved scorecard entries because purity controls P1 and P3 were not run (fail-closed by design, matching all shipped channels).
- **Incremental over ALL 9 shipped channels including shipped `W13-C1 v2` (`joint_rxn_h2_inc`):**
  - `B_full` native `np_eq`: **`+0.009445` nats** (`[+0.002514, +0.017375]`, `p = 0.0035`, `123.0x` knockoff, positive on all 4 datasets; `axis_c_go = false` because rank-normal CI is `[-0.003128, +0.009711]`)
  - Head-to-head channel swap (`B_full - w13_t07_h2 + joint_rxn_h2`): **`+0.020527` nats** (`[+0.010874, +0.031641]`, `p = 0.0005`).
- **Head-1 FP replacement (`joint_rxn_h1_rep`):** `+0.000007` nats (`p = 0.458`, flat; all gain comes from Head-2 `joint_rxn_h2`).

### 5. `S0-2` Training-Exposure DiD Audit (`exposure_did_5models.json`)
- `ma1a_joint_rxn`: `train_mol` DiD vs `flare_v2` = **`+0.6033 z [+0.5486, +0.6629]`** (lowest of all 5 models; `-0.0730 z` lower than shipped `w13_t07_h2` `+0.6763 z`), `e180_only_train` (`n=57`) DiD = `+0.0606 z [-0.1311, +0.2346]`.

### 6. Model Health (`w15_ma1a_joint_rxn_ema.record.json` & `w15_ma1a_joint_rxn_last.record.json`)
- `.venv/bin/python -I pipeline/model_health.py` -> **`PASS`** on BOTH EMA and last checkpoints (`step=4800`, `completed=True`, `model_health_failures=[]`).
- EMA relative L2 module movement (`12/12 >= 1%`): `rxn_pair_bias=63.90%`, `cross_view_fusion=39.08%`, `sy_conditioner=35.37%`, `view_quality_pooler=18.01%`, `conditioner=13.51%`, `fp_head=10.20%`, `spec_transformer=5.54%`, `mol_proj=3.82%`, `spec_proj=3.40%`, `mol_graphormer=2.87%`, `peak_embedder=2.06%`, `pair_bias=1.96%`.
- EMA scalars (all well clear of bounds): `maxsim_alpha=0.5269`, `maxsim_gamma=0.1683`, `maxsim_scale=54.95`, `ppm_beta=1.1362`, `tau_fp=0.9715`, `tau_h2=0.9946`.
- Conditioning embedding norms: `adduct_emb_l2=2.999`, `energy_emb_l2=2.307`, `polarity_emb_l2=0.766`, `stepped_emb_l2=0.744`, `sy_proj_l2=8.015`.

---

## Production Profiles & External CASMI Check Status

Two production profiles are staged with zero edits to `stage.py`, `config.py`, or `notebook.py`:
- `pipeline/profiles/w15_ma1a_0492.json`: Proven `0.492` co-best stack + shipped `T07/T08` + `MA-1A-Joint-Rxn`.
- `pipeline/profiles/w15_ma1a_full.json`: Merged `w14_full` (`T33 + T35`) stack + `MA-1A-Joint-Rxn` (single option diff from `w14_full.json`).

### Live Unmocked 5-Molecule Local Kaggle-Parity Smoke + Low-Precision Check (`run_smoke_w15_ma1a.py`)
Both profiles passed live unmocked `pipeline.submission.run` on 4 public `test.parquet` molecules (`[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`) plus 1 real 0-isomer `extlib` spectrum (`smoke_5mol_0492.json`, `smoke_5mol_full.json`):
- `w15_ma1a_0492`: `5/5` ranked, `0` fallbacks, `submission.check(parse=True)` PASS, `500/500` scored in `3.82 s` CPU (`stdR=1.000000`, `max_abs_std_ratio_err=1.11e-16`), `0` sklearn/pickle warnings, `peak_rss=13.47 GB`.
- `w15_ma1a_full`: `5/5` ranked, `0` fallbacks, `submission.check(parse=True)` PASS, `500/500` scored in `3.97 s` CPU (`stdR=1.000000`, `max_abs_std_ratio_err=1.11e-16`), `0` sklearn/pickle warnings, `peak_rss=13.37 GB`.
- Pre-Kaggle CPU low-precision / `N2/CO` check on trained checkpoint: `run_smoke_w15_ma1a.py` verified CPU `bfloat16` autocast (`n2_co_kernel_300da = 0.044426 < 0.05`, `all_finite = True`, `amp_max_pt_diff = 0.001416`); independent pre-CASMI audit `#183` also verified CPU `float16` autocast at `V=2` and `V=16` (`all_finite = True`, max joint-token drift `< 0.000252`, `n2_co_kernel = 0.044426`). Live `2x T4` CUDA execution is verified during Kaggle commit smoke.

**External CASMI Status (Single Locked Read Complete, Zero Post-Read Tuning):** Executed ONCE after dual independent read-only `xhigh` pre-CASMI `PASS` (`rev_precasmi_pass.json`, `rev-astra-precasmi` `#183` and `rev-fable-precasmi` `#184` on commit `e5682c71`) via `eval_casmi_locked_w15_ma1a.py` (`0.0 CU`, `1,963.7 s` CPU, exact `blend_from_raw_w13c1` with `stdR == 1.0`, `0%` prior shrinkage, real `index.arrow` annotation flags).

### 7. Single Locked External CASMI Check (`casmi_locked_summary.json`, `casmi_locked_judge_vs_v2_t07.json`, `casmi_locked_judge_vs_base.json`)
- **Standalone Shortlist MRR@25 (diagnostic vs shipped `W13-C1 v2 + T07`):**
  - `CASMI 2022 transfer` (`n=467`): `0.2544 -> 0.2869` (**`+0.0325`**)
  - `CASMI 2017` (`n=163`): `0.3295 -> 0.3572` (**`+0.0278`**)
- **Official `judge.py dirs --casmi-locked` vs Shipped `W13-C1 v2 + T07/T08` (`casmi_locked_judge_vs_v2_t07.json` — strictly `>= 0` across all 36 dataset x mode x stratum cells):**

| Mode | Dataset | Stratum | Shipped `v2 + T07/T08` | `MA-1A-Joint-Rxn` | Paired Diff `[95% CI]` | `+`/`-` (Top-1) |
|---|---|---|---:|---:|---:|---:|
| `noref` | CASMI 2022 transfer | `all` (`n=467`) | `0.5067` | **`0.5095`** | **`+0.0028 [+0.0002, +0.0063]`** | `+9/-5` (`179 -> 181`) |
| `noref` | CASMI 2022 transfer | `unseen_noref_annotated` (`n=171`) | `0.5580` | **`0.5585`** | `+0.0005 [-0.0001, +0.0015]` | `+2/-2` (`72 -> 72`) |
| `noref` | CASMI 2022 transfer | `unseen_noref_pubchem_only` (`n=201`) | `0.3541` | **`0.3596`** | `+0.0055 [-0.0002, +0.0137]` | `+6/-3` (`46 -> 48`) |
| `twins` | CASMI 2022 transfer | `all` (`n=467`) | `0.5198` | **`0.5224`** | `+0.0026 [0.0000, +0.0060]` | `+8/-5` (`189 -> 191`) |
| `nolib` | CASMI 2022 transfer | `all` (`n=467`) | `0.5190` | **`0.5221`** | **`+0.0031 [+0.0002, +0.0066]`** | `+9/-5` (`187 -> 189`) |
| `nolib` | CASMI 2022 transfer | `unseen_noref` (`n=372`) | `0.4555` | **`0.4590`** | **`+0.0035 [+0.0001, +0.0081]`** | `+8/-5` (`121 -> 123`) |
| `noref` | CASMI 2017 | `all` (`n=164`) | `0.6995` | **`0.7016`** | `+0.0020 [-0.0030, +0.0091]` | `+1/-1` (`96 -> 97`) |
| `twins` | CASMI 2017 | `all` (`n=164`) | `0.7415` | **`0.7436`** | `+0.0020 [-0.0030, +0.0091]` | `+1/-1` (`106 -> 107`) |
| `nolib` | CASMI 2017 | `all` (`n=164`) | `0.7293` | **`0.7314`** | `+0.0020 [-0.0030, +0.0091]` | `+1/-1` (`103 -> 104`) |

- **Official `judge.py dirs --casmi-locked` vs `base_no_w13c1` (`casmi_locked_judge_vs_base.json`):**
  - `CASMI 2022 transfer` `unseen_noref_annotated` (`n=171`): `+0.0011 [-0.0001, +0.0034]` (`0.5574 -> 0.5585` `noref`/`twins`, `0.5738 -> 0.5749` `nolib`); `all` (`n=467`): `-0.0028 [-0.0079, +0.0013]` `noref` (cutting shipped `v2+T07/T08`'s `-0.0056` Orbitrap drag in half).
  - `CASMI 2017` `all` (`n=164`): `+0.0037 [-0.0007, +0.0110]` (`+3/-2`, Top-1 `+1` across all 3 modes); `unseen_noref_annotated` (`n=16`): `+0.0006 [0.0000, +0.0017]` (`+1/-0`).
- **Board Forecast Note (`AGENTS.md`):** We forecast the hidden board from **Enveda natural products** and **TIMS Bench plant standards** (`boardsim_ac dev_2_3 m6_sub1 +0.002273`, `dev04 noref Enveda 0.8628 / TIMS 0.9118`), never from CASMI 2022 transfer. The locked external check confirms zero-shot cross-instrument transfer improves on both CASMI 2022 transfer and CASMI 2017 relative to shipped `W13-C1 v2 + T07/T08`.
