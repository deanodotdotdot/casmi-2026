# Pre-CASMI / Pre-Merge Independent Review of `exp-w1-deep-reach-wire`

Reviewer: `rev-deep-reach-wire` (fresh read-only reviewer, board message `#20`, 2026-12-02 05:54:35)
Target: `exp-w1-deep-reach-wire` (`8320eb4b78fa3263630a9c568410d64383450497`)

**Blockers:** None.

**Warnings (non-blocking):**
1. **`eval_casmi_lao.py --mode score` schema mismatch with `colab_batch_score.py` (L533, L564, L567):** `colab_batch_score.py` writes `<out>/scores.parquet` with columns `glacier_v2_hybrid` and `iceberg_hybrid`, whereas `eval_casmi_lao.py --mode score` reads `<scores_dir>/<ds>_stage2_scores.parquet` expecting `glacier_v2` and `iceberg_bf`. `--mode plan` and `--mode local` (`VNS.score_virtual_candidates_live`, expected for 632 CASMI molecules if `<= 10,000` pairs) are unaffected; if `--mode plan` reports `> 10,000` pairs and Colab scoring is used, map `glacier_v2_hybrid -> glacier_v2` and `iceberg_hybrid -> iceberg_bf` when staging `<ds>_stage2_scores.parquet`.
2. **Minor Condition B `max_known_rk` conservatism (`eval_casmi_lao.py` L325-347, L454):** `max_known_rk[mid]` uses the `noref` rank-1 anchor even for Cond B regio pre-filtering; when rank-1 is the deleted true answer this is slightly conservative (zero upward leakage).

**Verification Outputs (strictly read-only, 0 files written, 0 CASMI files read, 0 GPUs):**
- **Git & Cleanliness:** `HEAD=8320eb4b78fa3263630a9c568410d64383450497`, clean working tree (`status --porcelain=v1` empty), 12 files changed (`+3772/-71`), zero integrator-only or cross-worker edits, `pipeline/config.py` = 974 lines (`< 1000`).
- **Config, Profiles & Kaggle Parity:** All 9 `deep_reach*` `OptionSpec`s declared once in `config.py` with matching `DEEP_REACH*` constants in `notebook.py`; `deep_reach=True` + `virtual_np_kmax > 0` mutual exclusion enforced in `config.py`, `stage.py`, and `fusion.py`; `wave_d_s4_t1a` emits zero `deep_reach*` keys in `to_stage_kwargs()` / `to_stack_options()`; both `wave_d_s4_t1a_deep_reach.json` and `wave_d_s4_t1a_v2_t1c_deep_reach.json` round-trip cleanly through `PipelineConfig.from_profile(..., kaggle_mode=True)` -> `to_stack_options()` -> `kaggle_upload.notebook_source(...)`; `prefilter_regio_with_ens4` resolves checkpoints via `scorers.checkpoint_folder(ranker)` (Kaggle-safe) and clears CUDA cache.
- **Live Post-Stage & `timsbench_plant_standards` Parity (`build/parity_timsbench/`):** `apply_deep_reach_post_stage` unconditionally enforces `1 <= kmax <= 2`, `protect_top_m=2`, `min_place >= 3` (default 4), `protect_library_hits=True`, `prior=0.0`, intra-generated-only `modcos_tier_weight`/`route_weight`/`multi_source_bonus`, exact `combiner_v2` `sp_plus_f` parity (`kept_sp[ri]`), and strict `mode_hide` (`hidden` + `excluded_parent_keys_by_mol`). Verified on `build/parity_timsbench/`: `base_off` vs `explicit_off` `ranked.parquet` `byte_eq=True`; `wired_on` has 3 admitted (`deep_reach_vnp1: 1`, `deep_reach_vnp2: 2`), `min_rank=4`, `max_gen_per_mol=1`, `nonzero_prior=0`, `promoted=0`, `nan_scores=0`, `dup_keys=0`, `top1_eq=True`, `top3_eq=True`.
- **Locked External CASMI Runner (`eval_casmi_lao.py`):** Safe for the single locked external CASMI check. Enforces both `judge.enforce_casmi_guard` and `CBS.enforce_casmi_lock` at L243 before touching any CASMI file/dir; Cond A & Cond B LAO leak-freedom verified (`hide_{mode}.parquet` on `vnp1`/`vnp2`, Cond B removes true answer from `seeds_B` and `known_B` and passes `deleted_keys_by_mol` + `excluded_parent_keys_by_mol` to all 3 sources); apples-to-apples Cond A/B vs live `base_a` with bootstrap CIs on `all`, `annotated`, `pubchem_only`, `unseen_noref`, `unseen_noref_annotated`, `unseen_noref_pubchem_only`.
- **Records & Read-Only Tests:**
  - `judge_dirs_condA_dev04.json`: `baseline_source: "live_dirs"`, `live_vs_cube_baseline: false`, `NP04 noref -0.0005 CI [-0.0008, -0.0002]`, `top1_base == top1_var`.
  - `summary_registry.py validate`: `OK ... (track3_deep_reach | KEEP)`.
  - `pytest -p no:cacheprovider --basetemp /tmp/rev-deep-reach-wire-pytest -q test_deep_reach.py test_pipeline_profiles.py test_repo_invariants.py`: **31 passed in 13.91s**.

VERDICT: PASS
