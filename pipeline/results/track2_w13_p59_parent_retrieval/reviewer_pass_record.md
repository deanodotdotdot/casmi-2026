# Independent Read-Only Pre-CASMI Review Record — `T2-#59-rerank` (`exp-t2-p59-parent-retrieval`)

- **Reviewer:** `rev-t2-p59-final` (fresh read-only independent reviewer)
- **Board Message:** `#180` (`2026-12-04 22:32:24`)
- **Authorization:** Coordinator `#181` (`2026-12-04 22:32:38`)
- **Reviewed Branch & Commit:** `exp-t2-p59-parent-retrieval` @ `525b34d9`
- **Verdict:** **`PASS`** (cleared for single locked external CASMI check: `CASMI 2022 transfer` + `CASMI 2017`)

## Summary of Audited Checks (`#180`)
1. **Git & CASMI lock:** Clean worktree, `HEAD == origin/exp-t2-p59-parent-retrieval == 525b34d9`. Zero CASMI files read or written (`casmi_files_read: 0` across all records).
2. **Raw `judge.py` JSONs & Stage-2 `scores.parquet`:**
   - `scores.parquet` (`25,577` rows, `1,476` mols, SHA-256 `05cd114c8cf3...`): real `1× L4` GPU scores (`tf32_disabled=True`, `strip_stereo=False`, `n_failed=0`, `n_unsimulable=0`), `25,577/25,577` finite (`both_nan=0`).
   - `pareto1_fb_lt2_hyb60mp45_p4` vs `shipped_p59_p4`: official `judge.py lao` **`KEEP`** in both `noref` (`np_annotated +0.0007 [+0.0002, +0.0012]`, `+24/-19`; `enveda_0_4 +0.0006`; `timsbench +0.0000 (+0/-0)`; `H_top1=0.0000`) and `twins` (`np_annotated +0.0007 [+0.0002, +0.0012]`, `+24/-18`; `enveda_0_4 +0.0006`; `timsbench +0.0000 (+0/-0)`; `H_top1=0.0000`). `judge.py dirs` Cond A: `INCONCLUSIVE` (all guards passed, `0` DROP, `T1 596/726` preserved).
3. **Production wiring:** `pipeline/config.py` (`932` lines <= 1000), `pipeline/deploy/notebook.py`, `predicted_parent_index.py`, `deep_reach_stage.py`, and `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2.json`. Legacy defaults (`metric="modcos"`, `max_parents=12`) 100% bit-exact; zero new external files.
4. **Read-only tests & registry:** `pytest -p no:cacheprovider` on all 7 suites (`67 passed, 1 skipped`); `summary_registry.py validate` OK (`track2_w13_p59_parent_retrieval | KEEP`).
