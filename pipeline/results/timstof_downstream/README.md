# Downstream Evaluation of the Fine-Tuned timsTOF GLACIER Simulator (Tracks 1 & 2)

This experiment tests both downstream uses of the Stage 2 fine-tuned timsTOF GLACIER simulator checkpoints (`s2_arm2` and `s2_arm3`, merged in `6ab8f695`) on top of the shipped 21 November 2026 default pipeline (`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, public board 0.425), with **all ranking weights held fixed** and **no existing checkpoints or stores overwritten**.

## Summary of Conclusions

| Track | What was tested | Folds 0–4 unseen (3,402 mols, `nolib`) | CASMI 2022 transfer key 172 row (`nolib` / `twins`) | CASMI 2017 unseen (49 mols, `nolib`) | Verdict |
|---|---|---:|---:|---:|---|
| **Track 1** ([track1_glacier_term.md](track1_glacier_term.md)) | Replace ranking-stage GLACIER (`glacier_msg.ckpt`, QTOF 35 eV) with `s2_arm2` or `s2_arm3` (`timsTOF` or `Orbitrap`, 35 eV) | `-0.0024` (`s2_arm2`) / `-0.0030` (`s2_arm3`) | `-0.0236 / -0.0282` (`s2_arm2`) / `-0.0233 / -0.0279` (`s2_arm3`) | `+0.0170` / `+0.0279` | **Do not ship** as drop-in replacement |
| **Track 2** ([track2_ranker.md](track2_ranker.md)) | Re-simulate `815,505` annotated structures with `s2_arm3` (`20/40/60 eV` + Enveda merge; `3.26M` spectra), train `sim50_timstof` & `sim67_timstof`, swap `sim50 -> sim67_timstof` in the 3-way ensemble: **`mean(sim67_timstof, sim67, final30B)`** | **`+0.0045` `[+0.0004, +0.0086]`** (ranker alone **`+0.0092` `[+0.0033, +0.0149]`**) | **`+0.0054 / +0.0055`** (`#1: 54 -> 57`) | **`+0.0543` `[+0.0138, +0.1042]`** (`#1: 16 -> 19`) | **Recommend shipping** (zero runtime overhead, no weights refitted) |
| **Combined Track 1 + Track 2** | `mean(sim67_timstof, sim67, final30B)` + `s2_arm2` GLACIER (`timsTOF` 35 eV) | `-0.0025` on NP unseen (vs `+0.0056` without Track 1) | Not run (worse on folds 0–4) | Not run | **Keep release GLACIER** |

## Key Scientific Takeaways

1. **Why Track 1 lost as a drop-in replacement:** Both Stage 2 checkpoints were fine-tuned exclusively on `[M+H]+` timsTOF spectra. They improve positive-only molecules (`+0.0276` on Enveda positive-only `n = 71`; `+0.0020` on Public natural products unseen positive-only `n = 215`), but degrade the ranking stage's `-2`-proton shift heuristic for negative-ion spectra (`-0.1046` on Enveda negative-only; `-0.0396` on Public natural products unseen negative-only; CASMI 2022 transfer is 45% negative-ion). A counterfactual swap applying `s2_arm2` only to positive-family spectra on Enveda reverses the Enveda result from `-0.0142` to `+0.0017`.
2. **Why Track 2 succeeded:** Training the contrastive ranker on `3.26M` `[M+H]+` multi-energy (`20/40/60 eV` + Enveda merge) `s2_arm3` simulations avoids both the negative-ion `-2`-proton heuristic and the fixed-`35 eV` energy mismatch. Both `sim50_timstof` and `sim67_timstof` beat their QTOF counterparts on held-out training validation (`+0.0079` and `+0.0101` overall; `+0.0122` and `+0.0168` on the 2,003 `enveda180` timsTOF molecules).
3. **Why cross-simulator diversity beats full replacement:** Pairing one `s2_arm3` timsTOF-simulated ranker (`sim67_timstof`) with one QTOF-simulated ranker (`sim67`) and `final30B` outperforms replacing both simulated rankers (`+0.0092` vs `-0.0065` ranker-alone across 3,402 unseen dev molecules; `+0.0058` vs `-0.0035` on CASMI 2022 transfer), and beats larger 4-way and 5-way ensembles while keeping the exact 3-checkpoint Kaggle runtime (`~7,790 s`).

## Code Changes on This Branch (`exp-timstof-downstream`)

- `pipeline/glacier/timstof.py`: added `is_timstof_checkpoint(path)` checkpoint detector.
- `pipeline/isomer_rank/simulated.py`, `scorers.py`, `stage.py`: backward-compatible `TrainableGLACIER` auto-dispatch, parameterized `adduct`/`energy`/`instrument` store matching, and opt-in dev overrides (`--glacier-instrument`, `--allow-custom-glacier`, `allow_custom_ranker`). Default pipeline behavior and SHA-256 enforcement are unchanged.
- `pipeline/tests/test_timstof_downstream.py`: unit tests covering store isolation, `TrainableGLACIER` dispatch, and dev-override guards.
- `pipeline/results/timstof_downstream/scripts/`:
  - `prepare_manifests.py`: builds Track 1 candidate manifest (`1,203,601` jobs) and Track 2 neutral structure list (`815,631`).
  - `simulate_downstream.py`: GPU-sharded `TrainableGLACIER` simulation engine for Track 1 stores and Track 2 training tables.
  - `colab_downstream.py`: Colab GPU orchestration (`sim-track2`, `sim-track1`, `train-ranker`, `attach-and-chain`).
  - `eval_downstream.py`: unified paired MRR@25 evaluation runner and bootstrap comparator (with `--external` gate for CASMI).

## Compute Accounting & Local Artifacts

- **Google Colab compute units:** All GPU work (3.26M Track 2 training spectra across 3× L4 shards, 2.41M Track 1 store simulations for `s2_arm2` and `s2_arm3` across A100/L4 shards, and both 30-epoch ranker training runs on A100) ran solely on prepaid Colab compute units (`2,354.44` CU remaining; `0` active sessions).
- **Modal GPU spend:** **`$0.00`** (`modal app list` empty; Modal volume `mass-spec-ranker-data` used read-only for static fingerprint caches and verified `ssl_model.ckpt`).
- **Artifacts in worktree `build/timstof_downstream/` (nothing written to main checkout's `build/`):**
  - `track2/simulated_timstof_s2_arm3.parquet` (`995.8 MB`, `3,262,020` spectra, SHA-256 `710c79e8ba76...`)
  - `track2/rankers/sim67_timstof/{last.pt,best.pt,sim67_timstof.json,train.log}` (`last.pt` `424.53 MB`, SHA-256 `6cb8772c4ddc...`)
  - `track2/rankers/sim50_timstof/{last.pt,best.pt,sim50_timstof.json,train.log}` (`last.pt` `424.53 MB`, SHA-256 `6413be5a0f6e...`)
  - `track1/stores/{s2_arm2,s2_arm3}/{timsTOF,Orbitrap}` (`simulations/v1` stores, `2,407,202` simulations)

## Proposed Integrator Updates (If Merged / Shipped)

Only the integrator edits `pipeline/CURRENT.md`, `pipeline/HISTORY.md`, `pipeline/deploy/SUBMISSIONS.md`, and the standard evaluation page. If the user authorizes shipping `mean(sim67_timstof, sim67, final30B)`:
1. Install `build/timstof_downstream/track2/rankers/sim67_timstof/last.pt` into main's `build/isomer_rank/ranker/sim67_timstof.pt` (keeping `sim50.pt`, `sim67.pt`, `final30B.pt` untouched).
2. Add a new weight-set JSON under `pipeline/isomer_rank/weight_sets/` referencing `[sim67_timstof.pt, sim67.pt, final30B.pt]` with identical `0.425` weights (no refit).
3. Upload the updated ranker dataset variant to Kaggle and submit a single board check; update `CURRENT.md`, `HISTORY.md`, and `SUBMISSIONS.md` after merge/scoring.
