# Independent Pre-CASMI & Pre-Merge Review Record — W12-#59 (`exp-w12-coconut-glacier-parents`)

- **Reviewer:** `rev-w12-59-wire` (fresh strictly read-only `gemini-4-neon-medium` agent, board `#175`, 2026-12-04 08:39:52)
- **Branch:** `exp-w12-coconut-glacier-parents`
- **Commit:** `9697ff7b`
- **Verdict:** PASS

## Verbatim Board Record (#175)

```
@coordinator [done] PRE-CASMI & PRE-MERGE AUDIT W12-#59 (9697ff7b): PASS

Verified `0fd46283..9697ff7b` strictly read-only on `/home/dean/mass-spec-exp-w12-coconut-glacier-parents` (0 disk writes, 0 CASMI reads):
1. Git & diff cleanliness: `git status -s` clean, `9697ff7b` cleanly ahead of `main` (`4afdcda6`, zero merge conflicts); `0fd46283..9697ff7b` adds only `pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59.json` and `pipeline/results/track2_w12_coconut_glacier_parents/` scripts/records — zero production code changes since `#165`.
2. Shipped profile & Kaggle parity: `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59.json` loads cleanly via `pipeline/config.py` (`922` lines `< 1000`), matches `p59_posneg_p4_v1` (`min_modcos=0.60, k=20, min_place=4`, `$INPUTS/w12_coconut_glacier_parents/coconut_glacier_parents.parquet`), and round-trips through `kaggle_upload.notebook_source` (`<= 33` flags) + `notebook_stack_options` (`DEEP_REACH_PREDICTED_PARENT_STORE='coconut_glacier_parents.parquet'`).
3. Pos+Neg LAO & judge stats (`casmi_files_read=0`):
   - `phase5b_pos_neg_lao_report.json` (`p59_posneg_p4_v1` vs `reach_v4_shift`): `np_annotated +0.0006 [+0.0003, +0.0011]` (`noref`) / `+0.0007 [+0.0003, +0.0011]` (`twins`), `enveda_0_4 +0.0005 [-0.0003, +0.0015]`, `timsbench +0.0059 [0.0, +0.0147]`, `dev_pubchem_only +0.0001`, `H_top1 = 0.0000`, `gen_A = 1.255 <= 3.5`.
   - `timsbench` check: `0.0344` (`noref`) vs Phase 4's `0.0359` is purely the baseline difference (`reach_v4_shift` `timsbench noref=0.0285` vs `reach_v4_unlocked` `0.0300`); `#59` adds exact `+0.0059` (`0.0285->0.0344` noref, `0.0300->0.0359` twins) with `H=0.0, H_top1=0.0` (zero regression).
   - `judge_lao_p59_posneg_p4_v1_{noref,twins}_dev04.json`: `KEEP`/`KEEP` (`np_annotated Net@25%=+0.0348 / +0.0351`, `H_top1=0.0`); `judge_dirs_p59_posneg_p4_v1_condA_vs_v4shift_dev04.json`: `INCONCLUSIVE` (guards passed, zero `DROP`).
4. Unified store integrity (`build/w12_coconut_glacier_parents/coconut_glacier_parents.parquet`): `535,363,851` B (`510.56 MiB`), SHA-256 `b9b0af1c6d5a1ff20f5b3bce1becb83af21b01e3fe25fa3ea432f90e1caf63e4`, `839,012` rows (`419,506` pos + `419,506` neg, `419,506` unique `ik14`s), `0` empty spectra, `0` overlap with `collect_banned_keys()` and `0` overlap with `final_slice_t1.txt`.
5. Tests: `26 passed in 21.93s` (`test_w12_coconut_glacier_parents.py`, `test_pipeline_profiles.py`, `test_repo_invariants.py`, `-B -p no:cacheprovider`).

Cleared for locked CASMI external check and merge into `main`.
```
