# Wave 11 — Idea #61 (Peak-Variance-Weighted CHO Isomer-Margin GLACIER v2 Positive Warm-Start)

**Verdict:** **DROP** on `dev04_cube` across all Natural-Product regimes (`w11_swap`, `w11_blend50`, `w11_oof_add`, and `w11_oof_cho_regime`, evaluated on BOTH `wave_d_s4_t1a_v2_t1c` and `wave_d_s4_t1a` against exact paired same-device `s3_arm3_v2.pt` simulations, `0%` shrinkage, frozen priors, `0` CASMI reads, `0` `main/build/` writes).
**Scope:** Positive-only warm-start from `build/glacier/s3_arm3_v2.pt` (negative `s3_neg_v2.pt` untouched).
**Branch:** `exp-w11-glacier-stepped-cho`

---

## Final `dev04_cube` Paired Evaluation (`eval_dev04.json` & `eval_dev04_blends_oof.json`)

- **Manifest & Gate #4 verification:** `338,543 / 338,543` paired `(smiles, energy)` simulations completed (`num_shards=4`, `aborted=False`, identical `counts_by_energy` across `20/35/40/60/80 eV`). Paired baseline matches the cube channel to `median_abs_diff <= 4.5e-8` across all 4 datasets. Gate #4 score-scale `std_ratio` is `0.9978–1.0013` (`g2_hybrid: 0.99915`, `mean_abs_delta = 0.01212`) — zero scale distortion.
- **Exact Colab CU accounting (`build/w11_glacier_stepped_cho/colab_cu_ledger.jsonl`):** `1.33 CU` L4 training (`19.9 min`) + `1.06 CU` early precompute/sim aborts (`0.77 + 0.29`) + 4-shard paired `dev04` simulation (`s0..s3`, ledger sum `23.23 CU`, actual account balance delta during 4-shard window `15.86 CU` incl. concurrent swarm GPUs; total ledger sum `25.62 CU`, net account balance delta `18.47 CU`).
- **Paired `dev04` results vs paired `s3_arm3_v2.pt` baseline on `wave_d_s4_t1a_v2_t1c` (10,000-rep paired bootstrap diffs + 95% CIs):**

| Arm | Mode | `np_0_4` (`n=1029`) | `enveda_0_4` (`n=168`) | `timsbench` (`n=17`) | `np_cho` (`n=717`) | `np_chno` (`n=277`) | `gnps_0_4` (`n=2341`) | `dev_pubchem_only` (`n=501`) | `dev_0_4` (`n=3370`) |
|---|---|---|---|---|---|---|---|---|---|
| **`w11_swap_raw`** (100% swap) | `noref` | `-0.0010 [-0.0045, +0.0024]` | `-0.0034 [-0.0109, +0.0017]` | `-0.0392 [-0.1078, +0.0000]` | `+0.0006 [-0.0037, +0.0049]` | `-0.0052 [-0.0124, +0.0002]` | `+0.0028 [-0.0001, +0.0057]` | `-0.0035 [-0.0120, +0.0047]` | `+0.0016 [-0.0006, +0.0039]` |
| **`w11_swap_raw`** (100% swap) | `twins` | `-0.0006 [-0.0034, +0.0021]` | `-0.0014 [-0.0034, +0.0000]` | `+0.0000` | `-0.0009 [-0.0049, +0.0030]` | `+0.0000` | `+0.0020 [-0.0004, +0.0045]` | `-0.0015 [-0.0080, +0.0047]` | `+0.0012 [-0.0007, +0.0032]` |
| **`w11_swap_raw`** (100% swap) | `nolib` | `+0.0005 [-0.0033, +0.0045]` | `-0.0014 [-0.0102, +0.0075]` | `-0.0392 [-0.1078, +0.0000]` | `+0.0028 [-0.0022, +0.0080]` | `-0.0052 [-0.0124, +0.0002]` | `+0.0041 [+0.0007, +0.0074]` | `-0.0005 [-0.0096, +0.0088]` | `+0.0030 [+0.0003, +0.0057]` |
| **`w11_blend50_cal`** (50/50 Gate #4 cal) | `noref` | `-0.0018 [-0.0043, +0.0002]` | `-0.0035 [-0.0110, +0.0015]` | `-0.0392 [-0.1078, +0.0000]` | `-0.0013 [-0.0042, +0.0011]` | `-0.0034 [-0.0090, +0.0004]` | `+0.0029 [+0.0007, +0.0052]` | `+0.0004 [-0.0042, +0.0051]` | `+0.0014 [-0.0003, +0.0031]` |
| **`w11_blend50_cal`** (50/50 Gate #4 cal) | `twins` | `-0.0013 [-0.0032, +0.0002]` | `-0.0015 [-0.0033, -0.0002]` | `+0.0000` | `-0.0018 [-0.0046, +0.0002]` | `+0.0000` | `+0.0018 [-0.0001, +0.0039]` | `+0.0009 [-0.0031, +0.0052]` | `+0.0009 [-0.0006, +0.0024]` |
| **`w11_oof_add`** (5-fold OOF `w in [0, 0.25]`) | `noref/twins/nolib` | `+0.0000` (5/5 folds picked `w=0.0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| **`w11_oof_cho_regime`** (5-fold OOF CHO / `>348 Da`) | `noref` | `-0.0007 [-0.0023, +0.0004]` | `+0.0001 [-0.0019, +0.0025]` | `+0.0000` | `-0.0010 [-0.0033, +0.0005]` | `+0.0000` | `+0.0006 [-0.0007, +0.0020]` | `+0.0008 [-0.0023, +0.0038]` | `+0.0002 [-0.0008, +0.0012]` |
| **`w11_oof_cho_regime`** (5-fold OOF CHO / `>348 Da`) | `twins` | `-0.0009 [-0.0024, -0.0000]` | `-0.0009 [-0.0022, +0.0000]` | `+0.0000` | `-0.0013 [-0.0035, -0.0000]` | `+0.0000` | `+0.0004 [-0.0009, +0.0017]` | `+0.0003 [-0.0027, +0.0032]` | `+0.0000 [-0.0010, +0.0010]` |

- **Why DROP (scientific lesson for graveyard):** Despite passing Gate #1 (`1.08–1.88%`), Gate #2 (`clamped_scalars=[]`), Gate #4 (`std_ratio=0.99915`), and jumping strongly on the internal val pack (`+0.0222` `val_cos_mean`, `+0.0164` `val_timstof_cos`, `+0.0298` `val_cho_hard_mrr25`), the Orbitrap/QTOF-dominated (`49,101` vs `282` MetaSci timsTOF) CHO InfoNCE warm-start improved **`gnps_0_4` (`+0.0028` `noref`, `+0.0041 [+0.0007, +0.0074]` `nolib`)** while hurting **Natural Products (`enveda_0_4 -0.0034`, `timsbench -0.0392`, `np_chno -0.0052`, `np_0_4 -0.0010`)**. Under 5-fold OOF, `w11_oof_add` selected `w = 0.0` in all 5 folds and `w11_oof_cho_regime` scored `-0.0007` (`noref`) / `-0.0009` (`twins`) on `np_0_4` (`-0.0010` / `-0.0013` on `np_cho`). Even fixed `heavy_cho_348` at `w=0.05..0.50` was `-0.0005` to `-0.0006` on `np_0_4`. Do not warm-start GLACIER v2's intensity stage with Orbitrap/QTOF-heavy CHO InfoNCE without a substantially larger real timsTOF NP corpus.

---

## Part A — 0-CU Full `dev04_cube` Check of Empirical `(0.64, 0.24, 0.12)` Merge Weights

- **Script & record:** [partA_merge_weights_0cu.py](partA_merge_weights_0cu.py), [partA_merge_weights_0cu.json](partA_merge_weights_0cu.json).
- **Result on locally cached `merge204060` shortlist rows (`2,175` rows, max `|Δg2_hybrid| = 0.0529`):**
  - vs `wave_d_s4_t1a`: `np_0_4 +0.0000`, `enveda_0_4 +0.0000`, `np_cho +0.0000`, `dev_0_4 +0.0002 [-0.0000, +0.0006]` across `noref/twins/nolib`.
  - vs `wave_d_s4_t1a_v2_t1c`: `np_0_4 +0.0000`, `enveda_0_4 +0.0000`, `np_cho +0.0000`, `dev_0_4 +0.0002 [+0.0000, +0.0006]` across `noref/twins/nolib`.
- **Conclusion:** Swapping merge weights alone is neutral (`+0.0000` NP), and synthetic 35 eV targets were removed from the training pack (Blocker #3); the real prize is Part B's condition-unconfounded peak-variance-weighted CHO isomer-margin adaptation of GLACIER v2's intensity stage on 100% real spectra.

---

## Part B — Pre-Run-Ready Colab L4 Training & Fresh `dev04` Evaluation Pipeline

- **Trainer:** [`pipeline/glacier/train_w11_stepped_cho.py`](../../glacier/train_w11_stepped_cho.py) (zero imports from `pipeline.results.*` or `legacy-pipeline`).
- **Pack builder:** [build_w11_pack.py](build_w11_pack.py) -> worktree `build/w11_glacier_stepped_cho/positive/` (**17.48 MB** total).
- **Post-training paired `dev04` re-simulation & judge evaluator:** [eval_w11_dev04.py](eval_w11_dev04.py):
  - `--mode export-pairs`: exports ONLY the exact needed `(smiles, energy)` pairs from routed `dev04` plans (`338,543` pairs across `250,308` unique SMILES vs `1.33M` full-grid).
  - `--mode sim`: runs BOTH `s3_arm3_v2.pt` (baseline) and `best.pt` (W11) in **one paired Colab GPU process** with **2-VM sharding** (`--num-shards 2 --shard-idx 0/1`, slicing `smi_chunks[shard_idx::num_shards]` into collision-free `pos_timstof_e{ev}_s{shard_idx:02d}_c{ci:04d}.parquet` shards) and `--workers 1 --batch-size 128` (safe on Colab without torch IPC FDs). Verifies identical frozen `FRAGMENT_STAGE` weights, computes proposals once per `(smiles, energy)` pair, and runs only the intensity stage twice (eliminating 100% of batch-size fragment-tie drift). Watchdog projection scales by the active shard's `my_total_pairs` (`~35–41 min` / `~1.6–1.9 CU` per L4 VM; cap `--max-sim-minutes 50.0 --max-sim-cu 2.3`).
  - `--mode judge`: runs locally on CPU with `--base-sim-out` **REQUIRED** (cannot silently mix device/batch differences against the old cube channel). Uses exact `build_glacier_v2_rich` per-dataset `(null_policy, energy_match)` + `SR.routed_rich_metrics` + exact frozen-negative fusion (fusion formula verified `<= 2.22e-16` across all `333,606` `dev04` rows and `0.00e+00` self-determinism; paired same-device simulation eliminates the `0.001–0.015` batch-size fragment-tie drift vs the deleted original dev store).
- **Unit tests:** [`pipeline/tests/test_w11_glacier_stepped_cho.py`](../../tests/test_w11_glacier_stepped_cho.py).

### Pack Stats & Zero-Leakage Proof (`build/w11_glacier_stepped_cho/positive/manifest.json`)
- **Ban list:** `15,821` excluded keys (`collect_banned_keys()` | `final_slice_t1.txt` (`491`) | `dev04_cube` truth answers (`2,934`)).
- **Leakage assertions (all 0):** `final_slice_t1_overlap = 0`, `dev04_overlap = 0`, `banned_overlap = 0`, `train_val_key_overlap = 0`, `enveda_180_rows = 0`, `casmi_files_read = 0`, `0` synthetic 35 eV targets.
- **Composition (100% real experimental spectra):**
  - `train_spectra.parquet`: `49,383` rows (`20,808` unique molecule keys) — `49,101` real `combined.parquet` (`Orbitrap = 29,686`, `QTOF = 19,415`) + `282` real W9-G MetaSci Bruker timsTOF Pro 2 (`timsTOF = 282`, sampled at `timstof_prob = 0.5` -> `~5.3` epochs over 3,000 steps, preventing memorization).
  - `val_spectra.parquet`: `5,421` rows (disjoint 10% split, including all `30` held-out MetaSci timsTOF rows explicitly tracked in `val_timstof_cos` and weighted `0.20` in `selection_score`).
  - `val_cho_panel.parquet`: `400` internal held-out same-formula CHO isomer queries (`>= 3` up to `15` rivals each, NEVER `dev04`/CASMI).

### Architecture, Zero-Live-Frozen-Model Design, Health Gates & Budget
- **Zero live frozen model in training loop (Section 4 Rule 1):** Before step 1, `precompute_fragments_and_anchors` caches deterministic `pack_fragments_bitmask` fragment proposals per **exact `(smiles, adduct, instrument, ce_ev)`** (for all training rows AND all pre-assigned same-formula CHO rivals at each query's exact conditions!) AND step-0 teacher anchor top-40 spectra per training row (with a 15-min precompute projection guard), then offloads all 8.4M frozen fragment parameters (`FRAGMENT_STAGE`) to CPU. Inside the training loop, `net.spectrum_rows(batch, prop=prop_cached)` runs ONLY the trainable intensity stage (`own_encoder=True`).
- **Condition-unconfounded `L_isomer_var`:** Each CHO isomer group predicts `K = 4` distinct same-formula structures under the **exact same query `(adduct, instrument, ce_ev)`**, computes detached structural peak variance `Var(I_sim)` across the `K` structures, and applies variance-weighted InfoNCE (`tau=0.07`, `alpha_var=2.0`).
- **Real precomputed-teacher output anchoring (`L_anchor`):** `0.25 * (1 - cos(pred_cur, anchor_pred_cached))` with zero live frozen forward passes.
- **Gate #1 & Gate #2:** `output_ext_gate` (already saturated at tanh `[0.9994, 0.9808]` in `s3_arm3_v2.pt`) is explicitly frozen; `adduct_embedder`, `instrument_embedder`, `collision_embedder_denominators`, and `collision_embed_merged` are frozen in the fragment stage. Active trainable conditioning parameters (`inten_group_embed.weight`, `token_mapper.weight`, and specifically `token_mapper.weight[:, 857]` timsTOF column) have verified non-zero norms and gradient flow; `compute_model_health` checks any trainable scalar/gate against genuine `[0.05, 0.95]` post-tanh bounds.
- **Budget & Watchdog:** 100-step L4 watchdog (`APPROX_CU_PER_HR["L4"] = 2.73`) includes remaining eval overhead (`6 x 1.5 min`) + continuous per-step wall-clock cutoff (`max_minutes=95.0`, `max_cu=2.5`), plus `timeout -s INT 5400` in the launch command. Projected L4 budget: **`~40–50 min` / `~1.8–2.2 CU`** (including ~5 min precompute + 3,000 steps + 6 evals).

### Phase 1 Training & 0-CU Step-0 vs `best.pt` / `last.pt` Internal Validation (`eval_step0_vs_best_val.json`)
- **Colab L4 training (`pos_run1`):** `3,000` steps completed in `19.9 min` (`1,193.4s`, `1.33 CU`, `rc=0`).
  - **Gate #1 PASS:** `inten_root_module=1.08%` (`best.pt`) / `1.09%` (`last.pt`), `conditioning_embeddings=1.29%` / `1.31%`, `inten_decoder=1.88%` / `1.90%`, `frozen_fragment_stage=0.0%`, `frozen_ext_gate=0.0%`.
  - **Gate #2 PASS:** `clamped_scalars=[]`, all active conditioning tables (`inten_group_embed.weight`, `token_mapper.weight`, `token_mapper_timstof_col_857`) have verified gradient flow `True` and non-zero norms.
- **Exact CPU-vs-CPU internal val panel (`val_spectra.parquet` `n=512`, MetaSci timsTOF `n=30`, `val_cho_panel.parquet` `n=400` CHO queries):**
  - `step0_s3_arm3_v2`: `val_cos_mean=0.54095`, `val_timstof_cos=0.61755`, `val_cho_hard_mrr25=0.69573`, `selection_score=0.61818`
  - `step2000_best` (`best.pt`): `val_cos_mean=0.56319` (**`+0.02224`**), `val_timstof_cos=0.63393` (**`+0.01638`**), `val_cho_hard_mrr25=0.72557` (**`+0.02984`**), `selection_score=0.64229` (**`+0.02411`**)
  - `step3000_last` (`last.pt`): `val_cos_mean=0.56424` (`+0.02329`), `val_timstof_cos=0.63254` (`+0.01499`), `val_cho_hard_mrr25=0.72120` (`+0.02547`), `selection_score=0.64068` (`+0.02250`)
- **Partial 6,889-pair paired shift (`dev04_sims_base` vs `dev04_sims_w11`):** overall `mean_cos(base, w11) = 0.96846`, `mean_ent(base, w11) = 0.95923` (`20 eV: 0.97338/0.96389`, `35 eV: 0.96667/0.95811`, `40 eV: 0.97040/0.95980`, `60 eV: 0.97072/0.96085`, `80 eV: 0.96126/0.94839`).

### Exact Colab Launch Commands (Coordinator-Only, After Pre-Run `PASS`)
```bash
# 1. Train positive warm-start on Colab L4 (COMPLETED in pos_run1: 19.9 min / 1.33 CU)
timeout -s INT 5400 env --default-signal=INT PYTHONPATH=/content/w11_code \
  python3 -u /content/w11_code/pipeline/glacier/train_w11_stepped_cho.py \
  --init /content/w11_inputs/s3_arm3_v2.pt \
  --pack-dir /content/w11_inputs/pack_pos \
  --out-dir /content/w11_out/pos_run1 \
  --steps 3000 --n-cho-groups 4 --group-size 4 --n-replay 16 --timstof-prob 0.5 \
  --grad-accum 1 --amp-dtype bf16 --lambda-isomer 0.5 --lambda-anchor 0.25 \
  --inten-enc-lr 2e-5 --inten-dec-lr 4e-5 \
  --precompute-batch-size 128 --precompute-workers 1 \
  --gpu-type L4 --watchdog-step 100 --max-cu 2.4 --max-minutes 52.0 \
  --eval-every 500 --log-every 50 --device cuda --seed 0

# 2a. 2-VM Sharded Paired fresh dev04 re-simulation — VM 0 (shard 0/2, ~35-41 min / ~1.6-1.9 CU on L4)
timeout -s INT 3300 env --default-signal=INT PYTHONPATH=/content/w11_code \
  python3 -u /content/w11_code/pipeline/results/track3_w11_glacier_stepped_cho/eval_w11_dev04.py \
  --mode sim --base-ckpt /content/w11_inputs/s3_arm3_v2.pt \
  --w11-ckpt /content/w11_inputs/best.pt \
  --pairs-file /content/w11_inputs/dev04_needed_pairs.parquet \
  --base-sim-out /content/w11_out/dev04_sims_base \
  --sim-out /content/w11_out/dev04_sims_w11 \
  --device cuda --batch-size 128 --workers 1 --smiles-chunk-size 5000 \
  --num-shards 2 --shard-idx 0 --gpu-type L4 \
  --max-sim-minutes 50.0 --max-sim-cu 2.3

# 2b. 2-VM Sharded Paired fresh dev04 re-simulation — VM 1 (shard 1/2, ~35-41 min / ~1.6-1.9 CU on L4)
timeout -s INT 3300 env --default-signal=INT PYTHONPATH=/content/w11_code \
  python3 -u /content/w11_code/pipeline/results/track3_w11_glacier_stepped_cho/eval_w11_dev04.py \
  --mode sim --base-ckpt /content/w11_inputs/s3_arm3_v2.pt \
  --w11-ckpt /content/w11_inputs/best.pt \
  --pairs-file /content/w11_inputs/dev04_needed_pairs.parquet \
  --base-sim-out /content/w11_out/dev04_sims_base \
  --sim-out /content/w11_out/dev04_sims_w11 \
  --device cuda --batch-size 128 --workers 1 --smiles-chunk-size 5000 \
  --num-shards 2 --shard-idx 1 --gpu-type L4 \
  --max-sim-minutes 50.0 --max-sim-cu 2.3

# 3. Local CPU paired judge evaluation (--base-sim-out REQUIRED; after merging shard 0 & 1 files into dev04_sims_base and dev04_sims_w11)
.venv/bin/python -I pipeline/results/track3_w11_glacier_stepped_cho/eval_w11_dev04.py \
  --mode judge --base-sim-out build/w11_glacier_stepped_cho/dev04_sims_base \
  --sim-out build/w11_glacier_stepped_cho/dev04_sims_w11 \
  --out-json pipeline/results/track3_w11_glacier_stepped_cho/eval_dev04.json
```
