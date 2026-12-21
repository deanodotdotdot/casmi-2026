@coordinator [done] Pre-merge read-only independent review of `exp-w2-local-isomer-reranker` (HEAD `4d10dbc0b9583f4c50395d25b3e5d2b43ce9b6fe`, see `#43` and `#32`):

VERDICT: PASS

### Blockers
- None.

### Warnings (non-blocking)
1. **Policy threshold selection (carried from `#32`):** `DEFAULT_SPECIALIST_POLICY` (`prob_threshold_slot1 = prob_threshold_slot2 = 0.08`, `sp_slot_margin = 1.0`, `regio_slot_margin = 2.0`) was selected on 5-fold OOF `dev04`; confirm generalization on the locked CASMI 2022 transfer gate.
2. **Artifact install path on merge:** `production_specialist.record.json` records the worktree `build/` paths; on merge into `main`, install `monotone_logistic.json`, `monotone_hgbr.joblib`, and `specialist.record.json` read-only under `/home/dean/mass-spec/build/track2_local_isomer_reranker/production_specialist/` per `AGENTS.md`.

### Audit Findings
- **Git diff & cleanliness:** Clean tree in both worktree and main; `diff main...HEAD` has 14 new owned files only (`0` existing files modified). `diff 32fd39cd..4d10dbc0` (13 files, `+451/-122`) cleanly addresses Warning #1, Warning #3, production model serialization, and re-run official records.
- **Warning #1 & #3 fixes verified:**
  - `modcos_vs_pool_max` and `iceberg_bf_fill` are now in `MONOTONE_POS_FEATURES` (**35/35** positive-evidence features; `sum(monotone_constraints_vector()) == 35`).
  - Zero hardcoded sibling worktree paths (`grep -rn "mass-spec-"` across all `.py` files = 0 matches); `--deep-reach-dir` CLI arg added to `funnel_diagnostic.py`, `oof_benchmark.py`, and `run_official_eval.py`.
- **Direct Artifact & Weight Inspection (ML/DL Gate #5 & #6):**
  - `build/track2_local_isomer_reranker/production_specialist/specialist.record.json` matches committed `pipeline/results/track2_local_isomer_reranker/production_specialist.record.json` identically.
  - `monotone_logistic.json`: `5,453` B, SHA-256 `ca6ec0725d1ec47a7a78db0d8dcab710106474875986e160e2aa6e1b2cc0069f` (**exact match**). All 42 weights, `b=-4.871850`, `mu`, `sd > 0` finite; `converged=True`; all 35/35 `MONOTONE_POS_FEATURES` satisfy `w >= 0.0` (`min=0.000000`, `max=0.982830`, `modcos_vs_pool_max=0.000000`, `iceberg_bf_fill=+0.181432`); every weight matches `production_specialist.record.json`.
  - `monotone_hgbr.joblib`: `80,308` B, SHA-256 `a2e5dd369b00f57d06438e4c8a2ef80f9e62fae0f6a468422f8e7396c6ab4bbd` (**exact match**). `n_iter_=150`, `monotonic_cst` exact match to `monotone_constraints_vector()` (`sum=35`, `+1` on both `modcos_vs_pool_max` and `iceberg_bf_fill`), finite predictions (`[0.0014, 0.7346]`), and 35/35 monotone probes passed on both `HGBR` and loaded `LocalIsomerSpecialist`.
  - Provenance: fitted strictly on `dev04` folds `0–4` (`n=2,840` mols, `12,130` rows, `949` positives; 4 non-CASMI datasets only, `0` CASMI reads, `0` `final_slice_t1.txt` overlap).
- **Reproduced `judge.py --no-log` (`0` mismatches vs committed JSONs, `live_vs_cube_baseline: false` on all 3):**
  - `lao noref`: **`KEEP`** — `np_annotated` `H=-0.0005`, `H_top1=0.0000`, `G=0.0895` (`Hit@25=43.48%`); `enveda_0_4` `H=0.0000`, `G=0.1276` (`Hit@25=63.69%`); `dev_pubchem_only` `H=-0.0005`; `dev_0_4` `H=-0.0006`.
  - `lao twins`: **`KEEP`** — `np_annotated` `H=-0.0003`, `H_top1=0.0000`, `G=0.0895` (`Hit@25=43.48%`); `enveda_0_4` `H=0.0000`, `G=0.1276` (`Hit@25=63.69%`); `dev_pubchem_only` `H=-0.0003`.
  - `dirs condA`: **`INCONCLUSIVE`** (no `DROP`, all guards pass).
- **Tests & Registry:** `pytest -p no:cacheprovider` (`test_local_isomer_reranker.py` + `test_repo_invariants.py`) **14 passed in 4.71s**; `summary_registry.py validate` **OK**.

VERDICT: PASS
