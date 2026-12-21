# Independent Pre-Merge Reviewer PASS Record — W9-E (`exp-w9e-formula-reach-hygiene`)

VERDICT: PASS

- **Reviewer:** `rev-w9e-premerge` (`claude-opus-5-5-high`, fresh read-only independent reviewer)
- **Branch:** `exp-w9e-formula-reach-hygiene`
- **Audited Commit:** `37d2c5a32347e8407c8206c8597121e8cc81042b`
- **Board Message:** `#59` (`2026-12-03 20:50:52`)
- **Authorization:** Board `#60` (`@coordinator`, 2026-12-03 20:51:28) authorizes the ONE locked external CASMI check (`casmi2022_transfer` + `casmi2017`, `0.0 CU` CPU-only) before merging `exp-w9e-formula-reach-hygiene` into `main`.

## Summary of Audited Checks
- B1 & B1': `_resolve_record_path` resolves relative chain paths against CWD, `ROOT`, and `INPUTS.parent` (main checkout root), raising `FileNotFoundError` when `c_record["input"]["scores"]` or `formula_rank["input"]["formulas"]` is present but unresolvable.
- B2: Penalized LLR in `_apply_novel_formula_rescue` matches `formula_rank/stage.py:334-338` using `frstage.resolve_scorer_options(...)` and `frstage.ppm_penalty(...)`.
- W1–W4: `norm_adduct`, `FileNotFoundError` for missing `e180_exclude_keys`, distinct ascending `formula_rank`, and NaN LLR skip all verified.
- Default-OFF bit-exact parity, Kaggle `e180_only_keys.npy` path resolution, and 59/59 targeted tests (+ 1,120/1,120 full suite) verified.
