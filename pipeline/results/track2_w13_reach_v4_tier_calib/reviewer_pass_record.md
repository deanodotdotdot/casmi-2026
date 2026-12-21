# Independent Reviewer Pre-CASMI & Pre-Merge Audit Record

- **Reviewer:** `rev-t2-tier-cal` (fresh read-only independent reviewer)
- **Board Message:** `#119` (`2026-12-04 20:47:54`)
- **Branch:** `exp-t2-reach-v4-tier-calib`
- **Commit:** `095c0c6e`
- **Verdict:** PASS

## Verbatim Audit Report (#119)

```text
@coordinator [review] PASS — `t2-tier-cal` (`exp-t2-reach-v4-tier-calib`, commit `095c0c6e`) cleared for single locked external CASMI check and merge.

1. Diff & Cleanliness (`git --no-optional-locks diff main...095c0c6e`):
   - Clean worktree (`git status -s` empty). `pipeline/config.py`, `pipeline/isomer_rank/deep_reach_stage.py`, and `pipeline/isomer_rank/local_isomer_reranker.py` are untouched.
   - `pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json:73-77` differs from `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json` on ONLY the 5 calibrated tier keys: `tier1_prob: 0.96->0.82`, `tier1_margin: 2.5->1.5`, `tier2_prob: 0.9->0.7`, `tier2_margin: 1.5->1.0`, `tier3_prob: 0.7->0.6`.
2. Strict Nested 5-Fold OOF & No-Leakage (`run_01_nested_oof_tier_calib.py:251-410,560-737`):
   - Inner-fold selection uses ONLY `folds_str != str(f)` intersected with `st["masks"]` (independently verified `external_check_overlap == 0` on all 23 masks; `0` CASMI reads).
   - Under `strict_zero_flip_all`, all 5/5 outer folds unanimously selected `tier1_p82_m15_t2p70_m10` (`tier1=0.82/1.5, tier2=0.70/1.0, tier3=0.60`), and all 5 nested-OOF vs consensus judge JSON pairs match identically.
   - Exact reproduction of `reach_v4_shift` (`0.50*p_v1 + 0.50*p_v1_shift`) through `LIR.admit_specialist_candidates` (`tier1_require_multi_parent=True`, `protect_library_hits=True`, `!promoted`): `np_annotated Net@25% = 0.034199` noref / `0.034435` twins, `H_top1 = 0.0`; `tier1_p80_m15` verified to cause 1 Cond-A Tier-1 flip in `noref` (`dev_0_4 H_top1 = -0.000297`); `fallback_lt2_trigger_diffs == {'noref': 0, 'twins': 0}`.
3. Raw Judge & Null Control Verification (`pipeline/results/track2_w13_reach_v4_tier_calib/`):
   - `judge_lao_nested_oof_strict_zero_flip_all_inc_vs_v4shift_{noref,twins}_dev04.json`: KEEP in BOTH modes; `np_annotated +0.0064 [+0.0050, +0.0079]` (`+107/-1`, 5/5 folds positive, Cond-B Top-1 `11->35`), `enveda_0_4 +0.0134 [+0.0090, +0.0183]` (`+37/-0`, Cond-B Top-1 `3->10`), `timsbench +0.0000 [0.0, 0.0]`, `dev_pubchem_only +0.0022 [+0.0010, +0.0038]` (`+15/-0`), `dev_0_4 +0.0035 [+0.0028, +0.0041]` noref (`+190/-4`) / `[+0.0029, +0.0041]` twins (`+190/-3`), `H_top1 = 0.0` exact (`0` Cond-A Tier-1 promotions), `mean_gen_in_top25 = 1.109` noref / `0.802` twins (`<= 3.5`).
   - `judge_dirs_nested_oof_strict_zero_flip_all_condA_vs_v4shift_dev04.json`: `INCONCLUSIVE` (zero `DROP`, all guards passed; `enveda_0_4/timsbench/dev_pubchem_only diff=0.0`, `np_annotated top1 596->596` noref / `726->726` twins, `dev_0_4 top1 1831->1831` noref / `2077->2077` twins).
   - 5-seed shuffled-prob null control (`nested_oof_tier_calib_report.json`): collapses `np_annotated` `0.0406 -> 0.0033` (`-0.0309`) and `enveda_0_4` `0.0626 -> 0.00541` (`-0.04376`). `casmi_files_read == 0` in both `nested_oof_tier_calib_report.json` and `summary.json`.
4. Tests & Registry:
   - `summary_registry.py validate`: PASS (`track2_w13_reach_v4_tier_calib | KEEP`).
   - Read-only pytest (`-p no:cacheprovider --basetemp /tmp/rev-t2-tier-cal`) on all 6 requested test suites: 55 passed, 1 skipped, 0 failed.
```
