# W9-A Pre-Run Plan: Track 3 Idea #39 Stage-2 Pilot (Multi-Adduct GLACIER v2 50k Hard-CHO Pack + Warm-Start Ranker v2 B & FLARE v2 Retrain)

- **Branch:** `exp-w9a-g2pack-pilot`
- **Track:** Track 3 (Idea #39 Stage-2 Pilot)
- **Hypothesis:** Pre-generating a leak-free 50,000-molecule × 4-spectrum GLACIER v2 simulated pack (`50% [M+H]+` at 2 distinct energies in `mh` mode, `25% [M-H]-`, `25% [M+CH2O2-H]-` in native `adduct_energy` mode on `s3_neg_v2.pt`; `35k` hard CHO + `15k` CHNO/other COCONUT 2.0, pruned to top-100 peaks) and warm-start retraining `ranker_v2_v2_B_best_ema.pt` and `flare_v2_ema.pt` with exact base scalar init (`T≈0.0101`, `scale≈99.994`), `strip_stereo=False` locked, separated `simulated_timsTOF` instrument token (`ID 7` in `INSTRUMENT_VOCAB_V31`), `1:2` sim:real mixing (`e180 <= 25%`), and `p_adduct_drop=0.10` / `p_energy_drop=0.50` lifts `np_cho >= +0.0080` and `enveda_0_4 >= +0.0030` on `dev04_cube` (`wave_d_s4_t1a` baseline) without regressing `np_chno` or `timsbench`.
- **Gate status:** All 6 blockers and 6 warnings from `@rev-w9a-prerun` fixed; manifest rebuilt, unit tests (`16/16`), host featurization benchmark, and 0-CU CPU smokes passed. **Zero Colab GPU allocated; zero CASMI files read.**

---

## 1. Anti-Leakage & Replay Balance Proof (`manifest_stats.json`)

Built deterministically on CPU in `67.4s` (`build_pilot_manifest.py`, `casmi_files_read: 0`, `strip_stereo: false`):

| Check | Value |
|---|---:|
| Superset banned keys (full / 14-char prefix) | `16,430` / `15,942` (`collect_banned_keys()` ∪ `build_banned_key_set()` ∪ `final_slice_t1.txt`) |
| Holdout verification (`verify_banned_keys_cover_holdouts`) | `7,216` checked, `0` missing full, `0` missing 14-char |
| COCONUT 2.0 50k pilot (`coconut_50k_manifest.parquet`) | `50,000` mols (`35,000` CHO, `10,581` CHNO, `4,419` other); train `47,516` / val `2,484`; mass bands `348-500` (`25,722`), `100-348` (`15,064`), `500-850` (`9,214`) |
| COCONUT banned / reference overlaps | **`0` full, `0` prefix-14, `0` `reference/keys.npy` overlaps** |
| Real replay (`real_replay_manifest.parquet`) | `199,778` spectra across `105,104` mols (`369,221` banned rows dropped; `0` full / `0` prefix-14 / `0` `inchikey14` overlaps) |
| **`enveda-180` (`e180`) share in real replay** | **`50,000 / 199,778` = `25.03%`** (strictly `<= 30%` cap!) |
| Real replay `ingest_lib` breakdown (top sources) | `pluskal_ms2: 89,512`, `enveda-180: 50,000`, `gnps: 17,429`, `spectraverse: 13,434`, `riken: 9,345`, `massbank: 7,981`, `mona: 3,623`, `msdial: 3,252`, `multims2: 2,141`, + 19 NP/reference libs |
| Real replay element classes & instruments | `other: 84,479`, `CHNO: 69,214`, `CHO: 46,085`; `Orbitrap: 113,515`, `timsTOF: 50,000`, `QTOF: 27,998`, `unknown: 4,644`, `ion trap: 2,226`, `QQQ: 1,395` |
| Same-formula hard-negative pools (`isomer_pools.parquet`) | `38,147` formulas (`mean_pool = 41.59`), scrubbed of all banned keys AND all internal val keys |

*(Note: `pool.parquet` and `combined.parquet` store canonical connectivity SMILES with ~0% stereo tags at source; `strip_stereo=False` remains strictly locked in code and checkpoint metadata so inference on stereochemical PubChem/dev04 candidates preserves stereochemistry.)*

---

## 2. Exact Coordinator Commands, Measured Host Cost & CU Budget

All Colab runs use `pipeline/colab_client.py` (`APPROX_CU_PER_HR["L4"] = 2.73`, `colab usage > 1,000 CU` guard, `<= 2` active sessions cap, isolated `--config`, chunked SHA-256 transfers, guaranteed `colab stop`). No frozen model runs live inside the training loop.

### Step 1 — Pre-Generate 50k × 4-Spectrum GLACIER v2 Pack (1 × Colab L4)
- **Adduct schedule (Graveyard #48b compliant):** `[M-H2O+H]+` dropped (no forbidden `adduct_energy` on `s3_arm3_v2.pt`). Uses `[M+H]+` × 2 distinct energies (`20/40/60 eV`, `mh` mode, 50% share) + `[M-H]-` (25%) + `[M+CH2O2-H]-` (25%) on `s3_neg_v2.pt` (native `adduct_energy`). Every simulated spectrum is pruned at write time to top `N_PEAKS = 100` peaks (`< 150 MB` total parquet).
- **Expected:** `200,000` spectra, `~10–15 min`, **`~0.45–0.65 CU`** (hard cap `--max-cu-budget 1.5`, `--timeout-seconds 1800`, batch-100 auto-abort).
```bash
cd /home/dean/mass-spec-exp-w9a-g2pack-pilot
.venv/bin/python -I pipeline/results/track3_w9a_g2pack_pilot/colab_sim_50k_g2.py \
  --mode colab --gpu L4 --session w9a-g2-sim \
  --batch-size 128 --energy-mode cycle --timing-batches 100 \
  --timeout-seconds 1800 --max-cu-budget 1.5
```

### Step 2 — Warm-Start Pilot Training (2 × Colab L4 in parallel, or sequential)
- **Measured local host cost (4 CPU workers, `OMP_NUM_THREADS=1`, `nice -n 10`):**
  - `ranker_b` Morgan fingerprints: `~0.08 s/step` -> 1 epoch (`~3,000` steps at `batch_size=128`) ≈ `~20–25 min` on L4 (**`~0.9–1.1 CU`**).
  - `flare_v2` parallel compact graphs (`featurize_graphs_parallel`): **`0.156 s` for 320 COCONUT graphs (`0.49 ms/graph`) on 4 workers** -> `~0.08–0.10 s/step` on L4's 12 vCPUs (`--num-workers 8`) + 100k LRU cache. At `--batch-size 64 --k-neg 4 --max-steps 2500`, total L4 wall-clock ≈ `~18–25 min` (**`~0.8–1.2 CU`**), well inside the `2.5 CU / 50 min` cap.
- **Total pilot CU estimate:** `~0.5 CU` (sim) + `~1.0 CU` (Ranker v2 B) + `~1.1 CU` (FLARE v2) = **`~2.6 CU`**.

```bash
# Session 1: Ranker v2 B warm-start (lr_backbone=1.41e-5, lr_heads=1e-4, lr_cond=3e-4, T_init=0.0101)
.venv/bin/python -I pipeline/results/track3_w9a_g2pack_pilot/colab_train_pilot.py \
  --mode colab --model ranker_b --gpu L4 --session w9a-train-ranker \
  --epochs 1 --batch-size 128 --k-neg 16 --sim-fraction 0.333 \
  --lr-backbone 1.41e-5 --lr 1e-4 --lr-cond 3e-4 \
  --p-adduct-drop 0.10 --p-inst-drop 0.10 --p-energy-drop 0.50 \
  --timing-step 100 --timeout-seconds 3000 --max-cu-budget 2.5

# Session 2: FLARE v2 warm-start (lr_backbone=3e-5, lr_heads=1e-4, lr_cond=3e-4, scale_init=99.994 in [1, 150])
.venv/bin/python -I pipeline/results/track3_w9a_g2pack_pilot/colab_train_pilot.py \
  --mode colab --model flare_v2 --gpu L4 --session w9a-train-flare \
  --epochs 1 --max-steps 2500 --batch-size 64 --k-neg 4 --num-workers 8 --sim-fraction 0.333 \
  --lr-backbone 3e-5 --lr 1e-4 --lr-cond 3e-4 \
  --p-adduct-drop 0.10 --p-inst-drop 0.10 --p-energy-drop 0.50 \
  --timing-step 100 --timeout-seconds 3000 --max-cu-budget 2.5
```

### Step 3 — Official `dev04_cube` Evaluation (`wave_d_s4_t1a` baseline, CPU, 0 CU, ZERO CASMI Reads)
```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track3_w9a_g2pack_pilot/eval_pilot_dev04.py \
  --ranker-ckpt build/track3_w9a_g2pack_pilot/train_runs/ranker_b_g2pilot_ema.pt \
  --flare-ckpt build/track3_w9a_g2pack_pilot/train_runs/flare_v2_g2pilot_ema.pt \
  --device cpu --threads 4 --processes 4
```

---

## 3. Pre-Registered Primary Variants & Drop Criteria

To avoid multiple-testing cherry-picking, **exactly one primary variant per model** is pre-registered for the Stage-2 gate (all other variants in `eval_pilot_dev04.py` are logged as `is_primary: false` diagnostics):
- **Ranker v2 B primary:** `ranker_ens5_vm` (0%-shrinkage 5-way variance-matched ensemble on `wave_d_s4_t1a`).
- **FLARE v2 primary:** `flare_blend50_vm` (0%-shrinkage 50/50 variance-matched blend on `wave_d_s4_t1a`).
- **Joint primary:** `joint_ens5_blend50_vm`.

Promote to Stage-3 full scaling **ONLY IF** a pre-registered primary variant passes ALL of:
- `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` verdict == `KEEP`
- `np_cho >= +0.0080`
- `enveda_0_4 >= +0.0030`
- `np_chno >= -0.0050`
- `timsbench >= 0.0`
- All ML/DL health gates (#1 per-module `rel_l2 >= 0.01` & `reverted_to_step0 == false`, #2 scalar headroom `>= 5%` & non-zero conditioning norms/grad flow, #4 std skew `<= 1.25x`) pass tensor-level independent review.
