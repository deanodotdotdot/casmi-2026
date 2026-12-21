# Independent Pre-CASMI Reviewer Pass Record (`rev-glyco-recomb`, Board `#86`)

@coordinator [done] Pre-merge / pre-CASMI read-only audit of `exp-w2-glyco-recomb` (`a08138d409b8c7330691d5744b6d22cdf2815d40`, `#83`) complete (zero writes, zero CASMI reads, zero GPU allocations).

### Blockers
- None.

### Warnings
1. **Hardcoded sibling worktree paths in eval scripts (non-blocking):** `pipeline/results/track2_glyco_recomb/run_dev04_eval.py:47` (`DEEP_REACH_CACHE`) and `stage1_reach.py:33-34` (`DEEP_REACH_CACHE`, `DEEP_REACH_REPO`) reference `/home/dean/mass-spec-exp-w1-t3-deep-reach/...`. Production module `pipeline/formula_to_isomer/glyco_recomb.py` is 100% clean (zero hardcoded paths, zero `pipeline.results.*` or `legacy-pipeline/` imports). *(Fixed in commit `933e7546`.)*
2. **Conservative `max_known_rk` threshold in Condition B core pre-filter (`run_dev04_eval.py:484-489, 585`):** `filter_core_with_ens4_cache` passes all-known `max_known_rk` to `vcB` without excluding `del_map[mid]`. Direction is strictly conservative/anti-truth (higher `k_top` makes `rz >= k_top - 0.015` slightly stricter, never optimistic leakage), but excluding `del_map[mid]` in Cond B would be cleaner.

### Audit Findings
- **Git diff & cleanliness:** Clean tree at `a08138d409b8c7330691d5744b6d22cdf2815d40`; ONLY owned files added (14 files: `glyco_recomb.py`, `results/track2_glyco_recomb/*`, `tests/test_glyco_recomb.py`; 0 existing files modified).
- **Leakage, Hide & Condition B Guards:** `hide_{mode}.parquet` strictly enforced in `find_grounded_conjugate_parents` -> `VNG.find_grounded_parents`. Condition B `del_map` strictly enforced on `excluded_parent_keys_by_mol`, `deleted_keys_by_mol`, and `seeds_B` (answer stripped before `.head(5)`). Direct audit of all 8 Cond B generation caches (`4,582` `mB` rows): **`0`** `best_parent_key` in truth. Zero DB/parent/`NP_Score` prior (`prior == 0.0`), `parent_modcos`/`ms2_support`/`route_weight` intra-generated only, `1 <= kmax <= 2`, places `1..3` & all `promoted=True` rows unconditionally protected (`H_top1 == 0.0000`), exact formula conservation (`ΔF = 0`).
- **Direct Parquet Audit (`build/track2_glyco_recomb/`):**
  - `stacked_dr_glyco` (16 files, `6,196` generated rows): `max_gen=2`, `min_rank=4`, **0 violations** (`max_gen_gt2=0`, `min_rank_lt4=0`, `top3_changed=0`, `prom_displaced=0`, `nonzero_prior=0`, `nan_score=0`, `dup_key=0`).
  - `standalone_glyco` (16 files, `752` generated rows): `max_gen=2`, `min_rank=4`, **0 violations** across all checks.
- **Reproduced `judge.py --no-log` (`dev04`, stacked `deep_reach + glyco_recomb`, `live_vs_cube_baseline: false`):**
  - `lao --mode noref`: **`KEEP`** (100% exact match to `judge_lao_stacked_noref_dev04.json`): `np_annotated` `Net@25%=+0.0192 [+0.0176, +0.0209]`, `Net@35%=+0.0271`, `H=-0.0005`, `H_top1=0.0000`, `Hit@25=36.67%`; `enveda_0_4` `+0.0294 [+0.0251, +0.0338]`, `H=0.0000`, `Hit@25=55.95%`; `dev_pubchem_only` `+0.0037 [+0.0024, +0.0050]`; `np_heavy_gt348` `+0.0164`; `dev_0_4` `+0.0092`.
  - `lao --mode twins`: **`KEEP`** (100% exact match to `judge_lao_stacked_twins_dev04.json`): `np_annotated` `+0.0194 [+0.0178, +0.0211]`, `H=-0.0003`; `enveda_0_4` `+0.0294 [+0.0252, +0.0338]`, `H=0.0000`; `dev_pubchem_only` `+0.0037`.
  - `dirs` (Cond A): **`INCONCLUSIVE`** (100% exact match to `judge_dirs_stacked_condA_dev04.json`, `live_vs_cube_baseline: false`, all guards passed).
- **Read-Only Tests & Registry:**
  - `pytest -p no:cacheprovider --basetemp /tmp/rev-glyco-recomb-pytest -q test_glyco_recomb.py test_repo_invariants.py`: **13 passed in 5.07s**.
  - `summary_registry.py validate summary.json`: **OK** (`track2_glyco_recomb | KEEP`).

VERDICT: PASS
