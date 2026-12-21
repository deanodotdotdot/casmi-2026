# Hotfix: `exp-fix-reach-v4-fallback` (`#59` Predicted Parents & `#22` Formula Rescue Live Hardening)

## Hypothesis
Kaggle submission `59353025` (`mass-spec-pipeline-submit-reach-v4-full` v1, profile `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`) crashed on the hidden test set because the 10-molecule commit smoke had `n_fb_mols = 0` for both isolated fallbacks (`#59` predicted parents and `#22` formula rescue), leaving live-only defects unexercised. Fixing all live fallback defects and streaming `PredictedParentIndex` eliminates the crash and RAM hazard on the 30 GB Kaggle VM.

## Root Causes Found & Fixed
1. **Guaranteed `NameError` in `#22` (`pipeline/isomer_rank/deep_reach_stage.py`):** `_apply_formula_rescue_fallback` called undefined `score_novel_candidates_live(...)` when `virtual_scorer_fn is None`. Replaced with `VNS._score_virtual_candidates_runtime(..., return_details=True)` matching `_apply_predicted_parent_fallback`.
2. **Hidden `IndexError` / Molecule-Mismatch Bug in `#59` FLARE v2 Pre-Filter (`pipeline/isomer_rank/deep_reach_stage.py`):** `_apply_predicted_parent_fallback` passed `np.ones(len(vsmis), dtype=bool)` as the `short` argument to `flare_scorer.score_shortlist(...)`, which casts `short` to `int64` row indices (`[1, 1, ..., 1]`). This raised `IndexError` whenever `len(raw_fb) == 1` and scored every candidate against molecule `vmol[1]` whenever `len(raw_fb) > 1`. Fixed to `np.arange(len(vsmis), dtype=np.int64)`.
3. **Peak RAM Hazard in `#59` `PredictedParentIndex` (`pipeline/formula_to_isomer/predicted_parent_index.py` & `deep_reach_stage.py`):**
   - Refactored `PredictedParentIndex.__init__` to stream 32,768-row batches via `pq.ParquetFile(fp).iter_batches(...)`, reading Arrow `ListArray` offsets and contiguous `float32` peak buffers directly without `.to_pylist()` or reorder copies, and calling `pa.default_memory_pool().release_unused()`.
   - Added immediate `del pp_idx, flat_spec_fb; pa.default_memory_pool().release_unused(); gc.collect()` in `_apply_predicted_parent_fallback` right after `find_predicted_grounded_parents` finishes (before candidate expansion, `FLARE v2`, and `VNS._score_virtual_candidates_runtime`).
4. **Defensive Live Hardening:**
   - Made `fr_dir / "scores.parquet"` reading in `_apply_formula_rescue_fallback` Arrow-type-safe (`try/except` fallback from predicate pushdown to `astype(str).isin(...)`) so non-string `molecule_id` columns cannot raise `ArrowInvalid`.
   - Guarded `None`/empty `ik14`, `smiles`, `mz`/`inten`, and edge-case adduct strings in `PredictedParentIndex`, `find_predicted_grounded_parents`, and `generate_predicted_parent_candidates`.

## Measurements (`0` CASMI reads, `0.0 CU` GPU)
### `PredictedParentIndex` Benchmark on Full `coconut_glacier_parents.parquet` (`839,012` rows, `83,886,804` peaks)
| Metric | Before (`main`) | After (streaming `float32`) | Improvement |
|---|---:|---:|---:|
| Load time (s) | `76.95` | `7.66` | **10.0x faster** |
| Peak RSS (MB) | `12,053.8` | `1,987.2` | **6.1x lower** |
| Peak RSS delta (MB) | `11,881.1` | `1,817.8` | **6.5x lower** |
| Resident RSS after load (MB) | `6,677.2` | `1,827.3` | **3.7x lower** |
| Resident RSS after `del pp_idx` + `release_unused()` (MB) | `6,677.2` (never freed) | `254.2` | **96% released** |

- **Bit-exact parity (`25,000`-row real slice, `20` Enveda queries, `462` scored pairs, `44` matched parents):** `max_modcos_diff = 0.0`, identical `parent_ik14`, `n_matched`, `target_fkey`, and `delta` (`BIT_EXACT`).

### Unmocked End-to-End Live Smoke (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`, `virtual_scorer_fn=None`)
Ran the full pipeline on 5 unpromoted `enveda_natural_products` molecules (`hide_noref.parquet`) with the real `839,012`-row `coconut_glacier_parents.parquet` on CPU:
- `#59` `deep_reach_predicted_parent_stats`: `n_fb_mols=2`, `n_grounded_mols=2`, `n_prefiltered=39`, `n_scored=39`, `n_admitted=4`.
- `#22` `deep_reach_formula_rescue_stats`: `n_fb_mols=1`, `n_raw_candidates=4`, `n_prefiltered=4`, `n_scored=4`, `n_admitted=0`.
- Peak RSS across entire pipeline: **`14,397.8 MB` (`14.06 GB << 30 GB`)**, zero exceptions, `submission.check(parse=True): PASS`.

## Regression Tests Added
- `test_ast_no_undefined_names_in_fallback_modules` in `pipeline/tests/test_w12_fallback_19_22.py` (AST undefined-name invariant across `deep_reach_stage.py`, `predicted_parent_index.py`, and `formula_rescue_gen.py`).
- `test_formula_rescue_fallback_live_dispatch_virtual_scorer_none` (verifies `virtual_scorer_fn=None` dispatches to `VNS._score_virtual_candidates_runtime` with exact kwargs and handles `int64` `molecule_id` in `scores.parquet`).
- `test_predicted_parent_fallback_live_dispatch_short_indices_and_pp_idx_release` (verifies integer `short` indices in `flare_scorer.score_shortlist` even for `len==1` and verifies `pp_idx` is garbage-collected before candidate generation and neural scoring).
- `test_streaming_predicted_parent_index_edge_cases_and_float32` in `pipeline/tests/test_w12_coconut_glacier_parents.py`.
