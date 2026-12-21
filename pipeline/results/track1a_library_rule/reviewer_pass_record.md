# Independent Reviewer Pre-CASMI & Pre-Merge PASS Record (`exp-t1a-library-safe`)

- **Reviewer:** `rev-t1a-premerge` (fresh read-only independent reviewer, swarm board message `#26`, 2026-12-01 19:52:44)
- **Branch:** `exp-t1a-library-safe`
- **Commit SHA:** `70be813f54df188b17a479eef2b8329148fbc47e`
- **Profile:** `wave_d_s4_t1a` (`library_cutoff=0.75`, `library_min_matched=4`, `library_polarity_blend=0.75`)
- **VERDICT: PASS**

## Summary of Reviewer Verification (`#23` & `#26`)

- **Blocker #1 resolved:** `notebook_const="LIBRARY_CUTOFF"` and `notebook_const="LIBRARY_POLARITY_BLEND"` added to `pipeline/config.py`; `LIBRARY_CUTOFF = None` and `LIBRARY_POLARITY_BLEND = 1.0` added to `pipeline/deploy/notebook.py`. Verified `PipelineConfig.from_profile("wave_d_s4_t1a", kaggle_mode=True).to_stack_options()` preserves `library_cutoff=0.75`, `library_polarity_blend=0.75`, and `library_min_matched=4`, and `parse_set_override(..., kaggle_mode=True)` accepts both.
- **Warning #1 resolved:** `pipeline/isomer_rank/fusion.py` forwards `library_cutoff` and `library_polarity_blend` into `library_record_block()`, which accurately records them and updates `per_candidate` when `polarity_blend < 1.0`.
- **Math, defaults & hide-mask leakage:** Defaults (`library_cutoff=None`, `library_polarity_blend=1.0`) are bit-for-bit identical to `main`. `expand_groups()` filters both `hidden` and `visible` before polarity availability and blending (zero hidden-spectrum leakage).
- **Dead-end rules & parity:** Hard S5 promotion kept, zero candidate-score gating, `0%` weight shrinkage (`nolib` `+0.0000`), `dev04_cube` 100% ref-key coverage verified, live `timsbench` `judge.py dirs` exact parity verified (`+0.0735` `noref`, `+0.0000` `twins`/`nolib`), positive on all 5 dev folds (`+0.0279, +0.0313, +0.0482, +0.0194, +0.0539`).
- **Tests:** Clean working tree at `70be813f54df188b17a479eef2b8329148fbc47e`; `scripts/run_tests.sh full` passed (`878 passed, 11 skipped, 0 failed`); reviewer read-only targeted suite passed (`30 passed, 0 failed`).
