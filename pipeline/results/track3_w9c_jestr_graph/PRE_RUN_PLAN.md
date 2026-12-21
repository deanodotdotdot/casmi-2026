# W9-C Pre-Run Plan: JESTR-Style Pure-PyTorch 2D Molecular-Graph Contrastive Structure Tower (Idea #42 Pilot)

## 1. Hypothesis & Pre-Gate Motivation
- **Pre-gate evidence** (`pipeline/results/wave8_diag_and_w9_gates/audit2_morgan_collision.json`):
  - On `t1a_v2_t1c` `np_cho` `places_2_to_3`, folded Morgan-4096 `cos_FP(answer, winner) >= 0.85` occurs in `30.6%` (`nolib`, `41/134`) / `32.2%` (`noref`, `58/180`), and `ens4` ranks winner > answer with `cos_FP >= 0.85` in `17.9%` (`24/134`, `nolib`) / `14.4%` (`26/180`, `noref`) -> `CONDITIONAL_GO` for a cheap `<= 1.8 CU` (`< 45 min` L4) pilot.
- **Hypothesis:** Replacing the folded 4,096-bit Morgan fingerprint bottleneck with a clean-room 100% pure-PyTorch 6-layer 2D Graphormer structure tower (`JestrGraphTower`, ~12.52M params, zero `torch_geometric`, offline Kaggle-safe) aligned directly to pre-computed L2-normalized `ranker_v2_v2_B_best_ema.pt` spectrum embeddings (`d = 1024`) with same-formula CHO regioisomer hard-negative InfoNCE will resolve Morgan-4096 collisions and lift `np_cho >= +0.0100` and `enveda_0_4 >= +0.0030` inside the full `dev04_cube` stack.

## 2. Provenance, Architecture & Dead-End Rules Compliance
- **Inspiration provenance:** `HassounLab/JESTR1` (`MIT` license, commit `a5619c18a85a49171d60ead079684ae667cc0dd0`, documented in `PROVENANCE.json`). Clean-room pure-PyTorch implementation; zero code copied.
- **Fast 2D Graphormer (`jestr_graph_tower.py`):**
  - Atom features: atomic number, degree, formal charge, total H, hybridization, aromaticity, smallest ring size, ring count, chirality.
  - Incident bond aggregation via exact `counts @ table` (`(F.one_hot(idx, V) * bonded).sum(2) @ W / deg`, eliminating `(B, L, L, D)` tensor allocation for ~60× speedup).
  - Pairwise 2D attention bias: shortest-path distance (`<= 6` hops) + direct bond type/stereo/conjugation/ring biases; exact key-padding mask (masks KEYS, never queries).
  - Centered learnable temperature `T in [0.01, 0.20]` initialized at `0.05` (`21.1%` lower headroom, `78.9%` upper headroom), in its own AdamW param group (`weight_decay=0.0`, `lr = 0.05 * base_lr`).
  - Similarity matrix and InfoNCE loss computed strictly in `float32` outside `bf16` autocast.
- **`v31-clean-retrain-01dec` (#18):** `strip_stereo = False` LOCKED during training; stereo-free ablation (`strip_stereo = True`) evaluated automatically at `dev04_cube` eval time.
- **`flare-cross-stoich-03dec` (#40):** Judged strictly through the full `dev04_cube` stack (`wave_d_s4_t1a` baseline) via official `judge.py cube --tier dev04 --out-json` (variance-matched `zscore_mean` blend with `ens4`, primary & nostereo) plus 5-fold OOF `0%`-shrinkage `w >= 0` added channel, reporting every `(method, mode)` cell individually.
- **No-Frozen-Model-In-Loop Rule:** `ranker_v2_v2_B_best_ema.pt` runs ONCE in Phase 1 (`prep_cached_embeddings.py preembed`) to cache `train_E_spec.npy` (float16) and `val_E_spec.npy` (float32), then is deleted from GPU memory BEFORE Phase 2 training starts.

## 3. Anti-Leakage Proof (Zero CASMI Reads + RDKit SMILES-IK14 Tautomer Ban)
- Source training data: `/home/dean/mass-spec/build/track3_train_pack_glacier_v1/train_pack/` (`casmi_files_read: 0`, `strip_stereo: false`).
- `prep_cached_embeddings.py build-pack` independently loads the union of `collect_banned_keys()` (`final_slice_t1.txt`, `exclude_keys.txt`, `exclude_alias_keys.txt`, and all `dev04_cube` truth keys — zero CASMI files opened) AND `train_pack/banned_keys.txt`.
- Filters `molecules`, `spectra`, `structures`, `isomer_pools`, and `val_panel` on **BOTH** `molecule_key[:14]` **AND** freshly computed RDKit `Chem.MolToInchiKey(mol)[:14]` (`smiles_ik14`, catching tautomer aliases!). Preserves `uint64` `formula_key` without int64 wrap. Hard-asserts `0` hits across all fields in `leakage_audit.json`.

## 4. Pilot Dataset & Compute Budget (`<= 1.8 CU`, `< 45 min` on Colab L4)
- **Pilot training pack (`build/track3_w9c_jestr_graph/pilot_pack/`, ~216 MB):**
  - ~345k training spectra (~185k real incl. 100% real CHO + 160k sim incl. 120k sim CHO) + 829 `val_panel` queries + ~59k same-formula pools.
  - Length-bucketed batching (`LengthBucketBatchSampler` on `n_atoms`, `bucket_mult=16`) + `num_workers=10` on L4 (12 vCPU) cuts padded tokens ~2.5-3× vs unbucketed batches.
- **Colab L4 wall-clock & CU budget (`APPROX_CU_PER_HR["L4"] = 2.73`):**
  - Default schedule: `epochs = 6`, `max_steps = 16000`, `batch_size = 128`, `k_hard = 3`.
  - Setup + upload (~216 MB pack + 405 MB ranker ckpt): ~3 min (`~0.14 CU`)
  - Phase 1 (`preembed`, ~345k spectra on L4): ~2 min (`~0.09 CU`)
  - Phase 2 (`train`, up to 16,000 steps, length-bucketed `bf16` + `counts@table`): ~20–26 min (`~0.91–1.18 CU`)
  - **Total projected:** **~25–31 min / ~1.14–1.41 CU** (below `45 min / 1.80 CU` cap).
  - **Dual Budget Guards:** (a) Step-100 projection prints `ms_per_step`, `projected_total_min`, `projected_cu` and hard-aborts if `> 1.8 CU` / `> 45 min`; (b) Continuous in-loop wall-clock & CU guard at every 200 steps stops cleanly (`max_minutes - 3`, `max_cu - 0.14`), evaluates EMA, and saves `jestr_graph_pilot_best_ema.pt` + `.record.json`.

## 5. Exact Commands (Coordinator-Only After Pre-Run Reviewer `PASS`)
1. 0-CU pre-flight plan check (zero `colab` calls):
   ```bash
   OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
     pipeline/results/track3_w9c_jestr_graph/colab_train_jestr_pilot.py --mode plan
   ```
2. Coordinator-only Colab L4 launch (uses `pipeline/colab_client.py` `ColabSession`, guaranteed `colab stop` in `finally`, timeout `<= 3000s`):
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/python -I \
     pipeline/results/track3_w9c_jestr_graph/colab_train_jestr_pilot.py \
     --mode colab --session-name w9c-jestr-l4 --gpu-type L4 \
     --epochs 6 --max-steps 16000 --batch-size 128 --k-hard 3 --num-workers 10 \
     --lr 5e-4 --max-cu 1.8 --max-minutes 45.0
   ```
3. Local `dev04_cube` evaluation (0 CU, zero CASMI reads, runs official `judge.py cube --tier dev04 --out-json`):
   ```bash
   OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
     pipeline/results/track3_w9c_jestr_graph/eval_jestr_dev04.py \
     --ckpt build/track3_w9c_jestr_graph/train_out/jestr_graph_pilot_best_ema.pt \
     --device cpu --processes 4 --boot 1000
   ```

## 6. Mandatory ML/DL Health Gates & Pilot Drop Thresholds
- **Gate #1:** Per-module `rel_l2 >= 0.01` for `blocks` and `proj` in `jestr_graph_pilot_best_ema.record.json`.
- **Gate #2:** `temperature` headroom `>= 5%` from `[0.01, 0.20]` bounds; every embedding table norm `> 0`.
- **Gate #4:** `dev04` score std calibration vs `cos_B_ema` recorded in `dev04_eval_summary.json`.
- **Gate #5:** 5-fold OOF added-channel weight strictly constrained to `w >= 0`.
- **Pilot DROP threshold:** `DROP` if `enveda_0_4 < +0.0030` OR `np_cho < +0.0100` OR OOF `w == 0`.
