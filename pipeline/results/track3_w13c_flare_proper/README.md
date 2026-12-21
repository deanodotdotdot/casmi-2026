# W13-C2 (`FLARE v3_proper`) — Full-Horizon `B = 512` Retrain (`DROP`)

- **Verdict:** `DROP` (`0` CASMI files read; weights/code NOT merged into `main`, no Kaggle submission spent)
- **Branch:** `exp-w13c-flare-v3-proper`
- **Track:** Track 3 (Neural Spectral Scoring)
- **Final Checkpoint (archived locally in worktree `build/` only):** `seg9_final_ema.pt` (`399,873,357` bytes, SHA-256 `34d729279a55afb4d02ff0a63bba38fcba57416eb4d76da368ea868cecb682ad`), `model_health.py` **PASS** (`seg9_final_ema.record.json`).

## Hypothesis

Retraining `FLARE` from clean `v2_A_clean` + `GLACIER v2` Graphormer initialization at full contrastive batch size `B = 512` (15,000 steps / 30 epochs) on the unified `timsTOF` + `GLACIER v2` pack (`~27.5%` `enveda-180` real Bruker `timsTOF Pro 2`, `~22.5%` non-`e180` real, `~50%` native `GLACIER v2` Pos+Neg + 4-adduct hard-CHO sims), while fixing all four post-Wave-D bugs (`attention_mask_mode="key"`, `use_instrument_token=False`, `strip_stereo=False`, `max_scale=150.0`) and incorporating all three `PG-01` anti-shortcut controls (online real-profile sim-matching augmentation, shared-3 adduct-ratio matching, and Tanimoto-stratified exact-formula hard negatives `v2` ramped in the final 35% of steps), would improve real unseen Bruker `timsTOF` natural-product ranking either in the `FLARE v1` slot or as a variance-locked 5th/6th spectral channel (`0%` prior shrinkage, `weight >= 0`).

## Training Trajectory & Model Health

- Trained across 9 resumed Colab GPU segments (`15,000 / 15,000` steps, 30 epochs, `B = 512`, EMA `0.999`, `0` NaNs, `0` leaks against `collect_banned_keys()`).
- Internal `IK14`-disjoint validation progressed cleanly to `step 15,000`: `VAL overall = 0.5920`, `non_e180 = 0.4990`, `scale = 63.20` (well below `max_scale = 150.0`), `alpha = 0.2989`, `gamma = 0.1291`.
- `pipeline/model_health.py seg9_final_ema.record.json`: **PASS** (every adapted module moved `>= 1%` relative L2; zero learnable scalars within 5% of clamp bounds; every conditioning embedding had positive gradient flow and non-zero trained norm).
- `seg9_final_ema.pt` and `seg9_final_best_ema.pt` produced bit-exact identical scores on `enveda_natural_products` (`combined 0.3172` / Top-1 `0.1716`; `maxsim 0.3093` / Top-1 `0.1598`) and `timsbench_plant_standards` (`combined 0.2341` / Top-1 `0.0588`; `maxsim 0.2621` / Top-1 `0.1176`).

## Official `dev04_cube` Evaluation (`0` CASMI Reads)

All shortlisted `dev04_cube` candidates (`337,406 / 337,406` finite rows, `0` unsimulable) were scored on CPU and evaluated under exact per-molecule variance locking (`stdR == 1.0000`, `0%` prior shrinkage, `w >= 0`) against `wave_d_s4_t1a_v2_t1c` (`final_dev04_sweep.json`, `judge_w13c2_final_dev04.json`):

| Variant (vs `wave_d_s4_t1a_v2_t1c`) | Strict `env>=0 & tims>=0` (all 3 modes) | `enveda_0_4` (`nr`/`tw`/`nl`) | `timsbench` (`nr`/`tw`/`nl`) | `np_0_4` (`noref`) | `gnps_0_4` (`noref`) | `dev_pubchem_only` (`noref`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref `W13-C1` v2 (`w=0.015, h1=0.25`) | **PASS** | `+0.0000/+0.0000/+0.0000` | `+0.0000/+0.0000/+0.0000` | `+0.0001 [-0.0004,+0.0006]` | `+0.0009` | `+0.0023 [+0.0006,+0.0050]` |
| Solo `FLARE v1` slot `b1=0.005` | FAIL | `-0.0002/-0.0002/-0.0002` | `+0.0000/+0.0000/+0.0000` | `-0.0000` | `-0.0000` | `-0.0000 [-0.0001,+0.0000]` |
| Solo `FLARE v1` slot `b1=0.10` | FAIL | `-0.0003/-0.0003/-0.0003` | `+0.0000/+0.0000/+0.0000` | `+0.0006 [-0.0002,+0.0017]` | `+0.0010` | `+0.0006 [+0.0002,+0.0013]` |
| Solo `FLARE v1` slot `b1=0.50` | FAIL | `-0.0070/-0.0040/-0.0040` | `-0.0098/+0.0000/-0.0098` | `-0.0011 [-0.0045,+0.0020]` | `+0.0022` | `+0.0054 [+0.0004,+0.0108]` |
| Solo 5th-ch `w=0.008` | PASS | `+0.0000/+0.0000/+0.0000` | `+0.0000/+0.0000/+0.0000` | `-0.0000` | `-0.0001` | `+0.0003 [+0.0000,+0.0008]` |
| Solo 5th-ch `w=0.050` | FAIL | `+0.0003/+0.0003/+0.0033` | `-0.0098/+0.0000/-0.0098` | `+0.0001` | `+0.0008` | `+0.0036 [+0.0007,+0.0069]` |
| Joint `C1 + FL1 b1=0.02` | PASS | `+0.0000/+0.0000/+0.0000` | `+0.0000/+0.0000/+0.0000` | `-0.0001` | `+0.0008` | `+0.0026 [+0.0007,+0.0054]` |
| Joint `C1 + FL1 b1=0.10` | FAIL | `-0.0003/-0.0003/-0.0003` | `-0.0098/+0.0000/-0.0098` | `+0.0005 [-0.0004,+0.0017]` | `+0.0022` | `+0.0051 [+0.0019,+0.0090]` |
| Joint `C1 + 5ch w=0.050` | FAIL | `+0.0003/+0.0003/+0.0033` | `-0.0098/+0.0000/-0.0098` | `+0.0004 [-0.0018,+0.0024]` | `+0.0011` | `+0.0042 [+0.0013,+0.0076]` |

## `boardsim_ac` Virtual-Leaderboard Evaluation (`20 x 400`, `0` CASMI Reads)

Evaluated end-to-end on `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` (`boardsim_and_micro.json`):

| Variant | Mean MRR | Delta vs Base (`reach_v4_shift_p59_fb`) | `Class2B_unannot` vs Base | Delta vs `W13-C1` v2 (`overall` / `C2B`) |
| --- | :---: | :---: | :---: | :---: |
| `reach_v4_shift_p59_fb` (base) | `0.4313` | — | — | — |
| `w13c1_v2_w015` (shipped `W13-C1` v2) | `0.4315` | `+0.0003 [-0.0000,+0.0005]` | `+0.0011 [-0.0001,+0.0025]` | — |
| `pass_solo_5ch_w008` | `0.4311` | `-0.0002 [-0.0005,+0.0001]` | `-0.0004 [-0.0011,+0.0001]` | `-0.0004 [-0.0008,-0.0001]` / `-0.0015 [-0.0027,-0.0004]` |
| `pass_joint_c1+fl1_b020` | `0.4312` | `-0.0001 [-0.0009,+0.0004]` | `-0.0004 [-0.0040,+0.0019]` | `-0.0003 [-0.0010,+0.0000]` / `-0.0015 [-0.0045,+0.0001]` |
| `solo_w13c2_fl1_b010` | `0.4310` | `-0.0003 [-0.0011,+0.0002]` | `-0.0018 [-0.0055,+0.0006]` | `-0.0006 [-0.0013,-0.0000]` / `-0.0029 [-0.0062,-0.0005]` |
| `solo_w13c2_fl1_b050` | `0.4316` | `+0.0003 [-0.0009,+0.0014]` | `-0.0009 [-0.0064,+0.0037]` | `+0.0001 [-0.0011,+0.0011]` / `-0.0020 [-0.0069,+0.0023]` |
| `solo_w13c2_5ch_w050` | `0.4309` | `-0.0004 [-0.0013,+0.0004]` | `-0.0025 [-0.0065,+0.0006]` | `-0.0006 [-0.0015,+0.0000]` / `-0.0036 [-0.0072,-0.0008]` |
| `joint_c1+fl1_b010` | `0.4313` | `-0.0000 [-0.0008,+0.0005]` | `-0.0004 [-0.0042,+0.0022]` | `-0.0003 [-0.0009,+0.0002]` / `-0.0015 [-0.0046,+0.0006]` |
| `joint_c1+5ch_w050` | `0.4308` | `-0.0004 [-0.0016,+0.0004]` | `-0.0023 [-0.0075,+0.0015]` | `-0.0007 [-0.0017,+0.0001]` / `-0.0034 [-0.0080,-0.0001]` |

## Root-Cause Diagnosis

1. **Domain mismatch on `dev_pubchem_only` vs unseen real Bruker `timsTOF` natural products:** `W13-C2`'s `dev_pubchem_only` lifts (`+0.003` to `+0.007`) come from GNPS non-`timsTOF` molecules (`gnps_0_4 +0.0010..+0.0035`), whereas on unseen real Bruker `timsTOF` natural products (`boardsim_ac` `Class2B_unannot`) **every** `W13-C2` configuration (solo and 6-channel joint) is negative (`-0.0004` to `-0.0025` vs baseline; `-0.0015` to `-0.0036` incremental vs `W13-C1` v2).
2. **Board-proxy boundary regressions:** No `FLARE v1` slot blend weight (`0.005..1.00`) passes `enveda_0_4 >= 0` across all 3 modes, and every 5th-channel weight `>= 0.01` (or `>= 0.002` stacked on `W13-C1` v2) flips `timsbench` (`-0.0098`).
3. **Architecture lesson:** Retraining the same DreaMS-peak + Graphormer `FLARE` contrastive architecture with `50%` simulated `GLACIER v2` spectra cannot beat the already-shipped `FLARE v1 + v2 + ranker_ens4 + GLACIER v2 + W13-C1` ensemble on real unseen Bruker `timsTOF` natural products; orthogonal chemical representations (such as `W13-C1`'s M2 subformula + pairwise neutral-loss Transformer) generalize much better to real `timsTOF` NPs.

## Files

- `judge_w13c2_final_dev04.json`: Official `judge.py cube --tier dev04` record scoring `wave_d_s4_t1a_v2_t1c + 5ch w=0.050` against cube baseline `wave_d_s4_t1a` (incremental deltas vs `wave_d_s4_t1a_v2_t1c` are in `final_dev04_sweep.json` and `boardsim_and_micro.json`).
- `final_dev04_sweep.json`: Complete solo (`FL1` slot + 5th-ch) and 6-channel joint `dev04_cube` sweep.
- `boardsim_and_micro.json`: Full `20 x 400` `boardsim_ac` paired comparisons + micro-weight boundary sweep.
- `seg9_final_ema.record.json`: Final step-15,000 EMA checkpoint `model_health.py` record (`PASS`).
- `cube_hook.py`, `eval_w13c2_dev04.py`, `run_final_sweep.py`, `run_boardsim_and_micro.py`, `colab_train_w13c2.py`: Reproducible training and evaluation scripts.
- `summary.json`: Machine-readable `DROP` summary.
