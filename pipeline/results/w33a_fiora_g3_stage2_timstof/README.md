# Wave 33A (`w33a-fiora-g3-stage2-timstof`) — Real-timsTOF-NP Stage-2 Fine-Tune, `50/50` Ensemble & Phase-3 Opt-In Production Wiring for `FIORA-Graphormer v3`

**Status:** **Phase 3 Opt-In Production Wiring COMPLETE** (rebased cleanly onto `main` `ac94a3f7`, **TRIPLE OFFICIAL `judge.py KEEP`**, live 2-mol pure-RDKit `stage.py` smoke & `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest PASS`, `0` edits to `pipeline/config.py` [`995 < 1,000` lines], `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/deploy/kaggle_upload.py`, or `pipeline/deploy/notebook.py`). Stopped strictly before merge pending fresh read-only Opus 5.5 high Pre-Merge Audit.

## 1. Training, Model Health & Safety Summary (`30.45 CU` total across `A100` sessions; `Active assignments: 0`)
- **Warm-start:** Merged `build/w29a_fiora_g3_graphormer/fiora_g3_s15_best.pt` (`221,102,061 B`, SHA-256 `3c03c33b875a753face7bec225bed2402079c66ed0b6dfebddd7450eb407ae85`; verified 100% untouched).
- **Input Integrity & Launch Hygiene:** All `20` immutable dataset/checkpoint inputs (`pack_s2a`, `pack_s2b`, `dev04_bundle`, `metasci45`, `fiora_g3_s15_best.pt`, `s15_dev04_scores`) are fail-closed SHA-256 pinned in `colab_run_w33a.py` (while the transient code archive `w33a_code.tar.gz` hash is regenerated dynamically on each launch run).
- **Stage-1.5-calibrated differential LR schedule:** `3` epochs × `192,000` samples (`bs = 128`, cosine `base_lr = 1.2e-4 -> 1.5e-5`, `ema_decay = 0.995`, `slow_lookup_emb = 45.0x`, `med_lookup_emb = 16.0x`, `node_edge = 6.0x`, `cond_mlp = 2.5x`, `backbone = 1.0x`, `e180_frac = 0.22`).
- **Step A (`s2a_leakfree`, `fiora_g3_s2a_leakfree_best.pt`, `Ep 3/3`, SHA-256 `326daf1b6b14895bfc0bfe31e7a459ed1888f96035e347c099552a893e3ef5dc`):**
  - **100% leak-free** (`0` overlap with `Enveda 168`, `TIMS Bench 17`, `Public NP 844`, `GNPS 2,341`, `MetaSci 45/47`, `final_slice_t1.txt`, and `exclude_keys`/CASMI).
  - Spectral validation: `val_pub_np` (`8,012` spectra) `0.37848 -> 0.42439` (**`+0.04591`**), `val_non_e180` (`12,000`) `0.56934 -> 0.58098` (**`+0.01164`**), zero-shot `MetaSci` Bruker timsTOF Pro 2 (`154`) `0.66897 -> 0.67637` (`+0.00740`, Ep 1 `0.68012`).
  - **Official `pipeline/model_health.py` CLI: `22/22 PASS (rc = 0)` on ALL 3 epochs** (`Ep 1 min = 0.02129`, `Ep 2 = 0.02493`, `Ep 3 = 0.02619`; slow tables `polarity_emb = 0.0426`, `frag_type_emb = 0.0497`, `ce_kind_emb = 0.0490`; `gt_layers = 0.0688`; `step1_zero_grad = []`; peak VRAM `8.80 GB`).
  - **Invariants:** `P3 blind = 0.0`, `P3 stereo = 0.0` (`1,000` pairs), `200`-row GPU-vs-CPU parity `FP32 r = 0.99999985` / `BF16 r = 0.99998851`, two-sided spread ratio `1.003–1.019x <= 1.25x`, `S0-2` rival DiD vs `s15`: `train_all = -0.00005 z`, `non_e180 = +0.00024 z`, `unlocked_new = +0.01513 z` (`PASS <= +0.10 z`).
  - **Step A -> Step B Gate:** **`PASS`** on BOTH `s2a_solo` AND `ens50_s15_s2a` (also re-verified under tightened fail-closed missing-key checks).
- **Step B (`s2b_fulldata`, clean single warm-start from `fiora_g3_s15_best.pt` on audited `w25a/pack_stage2`, `Ep 1` best, SHA-256 `5043481a2656b0f803051d8a856c66b7028145a579d65d06a5b3b44c85293edc`):**
  - Unlocks `176` non-held-out Enveda NP molecules (`813` spectra) + `404` MetaSci Bruker timsTOF Pro 2 molecules (`627` spectra) + `5,620` GNPS timsTOF molecules (`14,357` spectra, remapped `-> QTOF`) + `2,986` PubNP molecules + Stage-1 replay; **strictly `0` overlap with `final_slice_t1.txt`, `TIMS Bench 17/40`, and `non_enveda_exclude_keys`/CASMI**.
  - **Official `pipeline/model_health.py` CLI: `22/22 PASS (rc = 0)` on ALL 3 epochs** (`Ep 1 best min = 0.02169`: `pol = 0.0508`, `ftype = 0.0252`, `cek = 0.0377`, `add = 0.0266`, `inst = 0.0453`, `gt = 0.0476`; `step1_zero_grad = []`; peak VRAM `8.83 GB`).
  - **Invariants:** `P3 ens50 = 0.0 / 0.0` (`366` pairs), `200`-row GPU-vs-CPU parity on `ens50`: `FP32 r = 0.99999988` (`max_diff = 0.00089`) / `BF16 r = 0.99999831` (`max_diff = 0.00115`), two-sided spread ratio `1.012x / 1.024x <= 1.25x`, **ALL 4 `S0-2` slices PASS** (including native Enveda+MetaSci `n = 106` queries: `ens50 = -0.01194 z`, `s2b = -0.02963 z`!). Note: cross-GPU TIMS Bench comparison between A100 BF16 `ens50` bundle and cached L4 BF16 `s15` + A100 BF16 `s2b` gave `r = 0.99999781`, `mean_abs_diff = 0.000199`, `p99 = 0.001415`, `max = 0.004852` (exceeding our strict `0.002` cross-GPU max threshold solely due to L4-vs-A100 BF16 rounding; same-machine FP32/BF16 bundle parity is `0.00089`/`0.00115`).

## 2. Standalone MRR@25 Results (`merge204060`, Paired 10k-Bootstrap vs Merged `s15`)
### Step A (`s2a_leakfree`, 100% Leak-Free — Sole Enveda Stand-In)
| Dataset / Slice (`n`) | `s15` Hyb / Ent | `s2a_solo` Delta Hyb / Ent | `ens50_s15_s2a` Delta Hyb / Ent |
| --- | --- | --- | --- |
| **`dev04_all` (`3,358`)** | `0.48455 / 0.48999` | **`+0.01942 [CI>0]` / `+0.02103 [CI>0]`** | **`+0.01478 [CI>0]` / `+0.01529 [CI>0]`** (`485W/283L`) |
| **`Enveda 168` (`168`)** | `0.50935 / 0.51148` | `+0.00490` / `+0.00040` | **`+0.00619` / `+0.00516`** (`non_nak`: **`+0.01085` / `+0.00803`**) |
| **`Enveda has_na_k` (`37`)** | `0.41557 / 0.42643` | `-0.00321` / `-0.00625` | `-0.01029` / `-0.00499` (confirms keep `non_nak` routing!) |
| **`TIMS Bench 17` (`17`)** | `0.35149 / 0.34821` | `+0.05238 (8W/1L)` / **`+0.10313 [CI>0] (8W/0L)`** | **`+0.01630 [CI>0] (6W/0L)` / `+0.04684 [CI>0] (8W/0L)`** |
| **`MetaSci 45` (`45`)** | `0.43238 / 0.43814` | `-0.00618` / `-0.00105` | **`+0.00785` / `+0.00249`** |
| **`Public NP` (`843`)** | `0.46641 / 0.47402` | **`+0.03478 [CI>0]` / `+0.03588 [CI>0]`** | **`+0.02678 [CI>0]` / `+0.02775 [CI>0]`** |
| **`GNPS timsTOF` (`2,330`)** | `0.49029 / 0.49525` | **`+0.01467 [CI>0]` / `+0.01654 [CI>0]`** | **`+0.01104 [CI>0]` / `+0.01128 [CI>0]`** |

### Step B (`s2b_fulldata` + `50/50` `ens50`, Strictly Unseen `3,038` Mols; Enveda Excluded!)
| Strictly Unseen Slice (`n`) | `s15` Hyb / Ent | `s2b_solo` Delta Hyb / Ent | `ens50_s15_s2b` Delta Hyb / Ent |
| --- | --- | --- | --- |
| **`TIMS Bench 17` (100% ZS)** | `0.35149 / 0.34821` | **`+0.06426 [CI>0] (6W/1L)` / `+0.06792 (7W/1L)`** | `+0.00503 (5W/1L)` / **`+0.04789 [CI>0] (6W/0L)`** |
| **`TIMS non_nak` (`7`)** | `0.11077 / 0.11096` | **`+0.16082 [CI>0] (6W/0L)` / `+0.16155 [CI>0] (5W/0L)`** | **`+0.01699 [CI>0] (5W/0L)` / `+0.04488 [CI>0] (5W/0L)`** |
| **`Public NP unseen` (`744`)** | `0.46270 / 0.46546` | **`+0.03688 [CI>0]` / `+0.03473 [CI>0]`** | **`+0.01930 [CI>0]` / `+0.02155 [CI>0]`** |
| **`GNPS unseen` (`2,277`)** | `0.49217 / 0.49713` | **`+0.00996 [CI>0]` / `+0.01272 [CI>0]`** | **`+0.00851 [CI>0]` / `+0.00836 [CI>0]`** |
| **`Unseen dev04_all` (`3,038`)** | `0.48417 / 0.48855` | **`+0.01686 [CI>0]` / `+0.01842 [CI>0]`** | **`+0.01114 [CI>0]` / `+0.01181 [CI>0]`** |

## 3. Full-Stack `base_0501` (`dev04_cube` + `boardsim_ac`, `stdR == 1.0`, `0%` Prior Shrinkage) & Triple Official `judge.py KEEP`
- **Selected Production Configuration: `ens50` (`non_nak`, `entropy`, `w = 0.18`) — ALL 5 nested OOF folds independently chose `0.18` (`[0.18, 0.18, 0.18, 0.18, 0.18]`):**
  - **Step A (`100%` leak-free `dev04_cube` `noref` vs `base_0501`):** `Enveda +0.00105` (beats `s15 +0.00075`; `twins +0.00006` fixes `s15 -0.00024`!), `Public NP +0.00517` (`7.5x` `s15 +0.00069`!), `GNPS +0.00631` (vs `s15 +0.00553`), **`dev04_all +0.00568` fixed & OOF** (**`+0.00163 [CI +0.00036, +0.00297]` directly over merged `s15`, `CI > 0`!!**; `twins +0.00445`, `nolib +0.00660`).
  - **Step B (`3,050` strictly unseen `dev04` `noref` vs `base_0501`):** `Public NP_u +0.00458`, `GNPS_u +0.00596`, **`UnseenAll +0.00553`** (**`+0.00124 [CI +0.00002, +0.00257]` directly over merged `s15`, `CI > 0`!!**).
  - **Coupled `boardsim_ac dev_2_3 m7_probes` (in-DB, Step A):** `ens50_nn_ent_18` achieves **`0.50536`** (**`+0.00247` over `base_0501`, `+0.00032` over merged `s15` `0.50504`**, `m6_sub1 +0.00027` over `s15`), beating merged `s15` on **ALL 4 active strata** (`C1 +0.00391` vs `+0.00359`, `C2A +0.00152` vs `+0.00109`, `C2B +0.01201` vs `+0.01147`, `C3A -0.00243` vs `-0.00253`).
- **Triple Official `judge` Comparison on Leak-Free Step-A Proxy (`w33a_ens50_s15_s2a_non_nak_entropy_w0.18`, via `judge.compare_per_molecule` + `decide_verdict`, `n_boot = 10,000`, `require_twins = True`, zero CASMI reads; note `s15+s2b` trained on `176` non-held-out Enveda molecules and therefore has no held-out Enveda reading):**
  | Baseline | Verdict | `dev_0_4` (`noref`) | `np_0_4` (`noref`) | `enveda_0_4` | `timsbench` (`noref` / `twins`) | Record JSON |
  | --- | --- | --- | --- | --- | --- | --- |
  | `wave_d_s4_t1a` | **`KEEP`** | **`+0.0247 [+0.0198, +0.0296]`** | **`+0.0356 [+0.0252, +0.0462]`** | `+0.0240` | `-0.0098` / `+0.0000` | `judge_vs_wave_d_s4_t1a.json` |
  | `base_0501` | **`KEEP`** | **`+0.0057 [+0.0030, +0.0085]`** | `+0.0043 [-0.0002, +0.0089]` | `+0.0011` | `-0.0098` / `+0.0000` | `judge_vs_base_0501.json` |
  | Merged `w29a s15_w0.18` | **`KEEP`** | **`+0.0016 [+0.0003, +0.0029]`** | **`+0.0036 [+0.0008, +0.0067]`** | `+0.0003` | `-0.0098` / `+0.0000` | `judge_vs_s15_w018.json` |
- **Transparent Forensic Note & Shipping Gate (`ev-70f7877841ae4d90`, `eval_w33a_step1_forensic_judge.json`):**
  - Inside full-stack `base_0501` `noref`, **one single TIMS Bench molecule (`ev-70f7877841ae4d90`, `has_na_k = False`) moved `place 2 -> 3` (`-0.00980`, `twins = place 1 / +0.00000` across all 4 arms)** even though standalone zero-shot `TIMS Bench 17` `entropy` jumped **`+0.04789 [CI +0.00654, +0.11305] (6W/0L)`** on `ens50_s15_s2b` and **`+0.04684 [CI>0] (8W/0L)`** on `ens50_s15_s2a`.
  - Candidate-level inspection shows `base_0501` held Rank 2 (`ZCCUUQDIBDJBTK`, true answer, `31.587014`) over Rank 3 (`XDROKJSWHURZGO`, rival, `31.586195`) by `0.000819`, while the new `s2b` `FIORA-G3` entropy channel itself scores the rival higher (`0.6672` vs `0.6329`, vs `s15` `0.6455` vs `0.6500`), pushing the rival ahead by `0.172` in total score (a real single-molecule loss, not just a baseline tie flip). Per `AGENTS.md`'s TIMS Bench non-regression rule, these profiles are merged strictly as **opt-in / not cleared to ship solo** until evaluated stacked with Wave 31A (`RingExo-416`) / Wave 35A (`SubDAG-512`) showing `enveda_0_4 >= 0` and `timsbench >= 0` (or explicit user waiver).

## 4. Phase-3 Opt-In Production Wiring, Artifact Install Manifest & Live Pure-RDKit Smoke
- **Minimal, Zero-Bloat Code Diff:**
  - `pipeline/config.py`: **0 lines changed (`995 < 1,000` hard cap intact)**.
  - `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/deploy/kaggle_upload.py`, `pipeline/deploy/notebook.py`: **0 lines changed** (existing generic `kaggle_filename=True` & `fiora_g3_bundle_files` stage any filename cleanly!).
  - `pipeline/fiora_g3/infer.py` & `pipeline/fiora_g3/prod_scorer.py`: native `format == "fiora_g3_ensemble_v1"` (`combine == "raw_mean"`, `weights_only=True`) + checkpoint-metadata `default_metric = ckpt.get("default_metric", "hybrid")` (`metric_source`: `"checkpoint_metadata"` vs `"default_fallback"` vs `"explicit"`) + verified **`1x` shared stereo-free CPU featurization** across BOTH EMA models and multi-GPU shards! Single-ckpt `fiora_g3_s15_best.pt` has no `default_metric` -> defaults strictly to `"hybrid"` (**bit-exact `0.0` parity**).
  - Opt-in profiles added (1-variable diff vs `w29a_0508_w30a_fg3_{r2r3,sufmax}_k1.json` — ONLY `fiora_g3_checkpoint` changes):
    - `pipeline/profiles/w33a_0508_w30a_fg3s2_r2r3_k1.json` (`w = 0.18`, `v2_u3b2_c1_r2r3_t30_k25` strict `KEEP1`)
    - `pipeline/profiles/w33a_0508_w30a_fg3s2_sufmax_k1.json` (`w = 0.18`, `v2_u3b2_c1_sufmax2_k1` strict `KEEP1`)
- **Artifact Install Manifest (for integrator to install read-only `0444` into `/home/dean/mass-spec/build/` on merge):**
  - **Source file (worktree):** `/home/dean/mass-spec-w33a-fiora-g3-stage2-timstof/build/w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt`
  - **Main install path:** `build/w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt`
  - **Size (bytes):** `221,101,381` (`210.86 MiB`, `-680 B` vs single `fiora_g3_s15_best.pt` — `0 MB` net disk growth!)
  - **SHA-256:** `c063ba2c2d7a1894c7d68750a9c8770f04fb18399cbbbb009b6cf392548e7af6`
  - **Reproducible repack script:** `repack_w33a_ens50_bundle.py` (from Colab `s2b` bundle SHA `870afd1dc0b2e1d0d6809af1538239bf499e200838e7f8d65f95589660e7f55c`, adding `"default_metric": "entropy"`, verified bit-exact `torch.equal` across all `800` tensors / `55,210,784` elements under `weights_only=True`).
- **Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`, `phase3_live_smoke_report.json`):**
  1. **Merged W29A Parity (`w29a_0508_w30a_fg3_r2r3_k1`, branch vs `main`):** **`all_equal = True`, `max_abs_diff = 0.0`** (`bundle_format = fiora_g3_single_v1`, `metric = hybrid`, `metric_source = default_fallback`, `15.87 s` CPU).
  2. **Live W33A Ensemble (`w33a_0508_w30a_fg3s2_r2r3_k1`):** `bundle_format = fiora_g3_ensemble_v1`, `combine = raw_mean`, `is_ensemble = True`, `n_members = 2`, `shared_featurization = True`, `metric = entropy`, `metric_source = checkpoint_metadata`, `n_blended = 1`, `n_skipped_nak = 1`, `mean_std_ratio = 1.0`, `max_abs_std_ratio_err = 2.22e-16`, `prior_shrinkage_pct = 0.0`, `25.6 s` CPU (`1.61x` single-ckpt CPU thanks to `1x` shared featurization!), `mass_vnp rank1_locked_verified = True`, `n_mol_errors = 0`, `fast_chem_available = False`.
  3. **Live Kaggle Batch `commit_selftest` (`KAGGLE_KERNEL_RUN_TYPE=Batch`):** **`PASS`** (`triggered = True`, `output_discarded_unchanged = True`, `rank1_locked_verified = True`, `n_mol_errors = 0`, `fiora_g3` ensemble active `metric = entropy`, `14.19 s` CPU, `max_abs_std_ratio_err = 0.0`).
