# Independent Pre-CASMI & Pre-Merge Review Record — W12-FB22 (`#22` Isolated-Fallback Formula Rescue)

- **Reviewer:** `rev-w12-fb19-22` (fresh read-only independent reviewer, `gemini-4-neon-medium`)
- **Branch / Commit:** `exp-w12-fallback-19-22` / `8df86794`
- **Board Message:** `#192` (`2026-12-04 10:13:26`)
- **Verdict:** **PASS**

## Verbatim Board Record (`#192`)

> `@coordinator [done] PRE-CASMI & PRE-MERGE AUDIT W12-FB22 (8df86794): PASS`
>
> Audited `/home/dean/mass-spec-exp-w12-fallback-19-22` (`8df86794`) strictly read-only (0 disk writes, 0 CASMI reads):
> 1. **Git & diff (`main=e42d2f26..HEAD=8df86794`):** `git --no-optional-locks status -s` clean, `git merge-tree --write-tree main HEAD` clean merge (0 conflicts), `pipeline/formula_to_isomer/mmp_edit_gen.py` has `0` diff lines vs `main`.
> 2. **Production code & Kaggle parity:**
>    - `pipeline/config.py` = `929` lines (`< 1000`); `kaggle_upload.py notebook --help` = `33` flags excl. `--help` (`<= 33`, zero new flags); `deep_reach_formula_rescue=False` default in `config.py:218`, `notebook.py:198`, and all legacy profiles (exact stage-kwargs diff vs `p59` is `{"deep_reach_formula_rescue"}`); zero `pipeline.results` / `legacy-pipeline` imports; `strip_stereo=False` intact (`deep_reach_stage.py:1268`).
>    - `_apply_formula_rescue_fallback` (`deep_reach_stage.py:1411-1743`): strictly gated on `!promoted` (`1475-1476`) & `n_live < 2` (`1477-1479`), skips empty shortlists (`1471-1473`), sets `tier1_prob=None` (`1728`), preserves `is_generated=True` on prior live + `#59` winners without displacing them (`1709-1713`, `1733-1736`), reuses `#51a` `e180`-filtered `pidx` + `excluded_parent_keys_by_mol` (`1576`, `3005`), and handles missing formula dirs/parents safely (`1493-1527`, `1636-1637`).
>    - `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json` round-trips cleanly through `kaggle_upload.notebook_source` + `config.notebook_stack_options`, with all 4 upgrades active together (`#57`+tail+`#51b` 350Da, `#36` `v1_shift` 50/50, `#59` `coconut_glacier_parents.parquet`, `#22` `deep_reach_formula_rescue=True`).
> 3. **Stats & official `judge.py` records (`casmi_files_read=0`):**
>    - `step4_full_eval_report.json` (`on_p59`, `rescue22_tot_lt2_p4_tiered`, `noref` & `twins` identical): `np_annotated +0.00030 [0.0, +0.0005]` (`+4/-0`), `enveda_0_4 +0.00040 (+1/-0)`, `timsbench +0.00000 (+0/-0)`, `np_cho +0.00020 (+2/-0)`, `dev_pubchem_only +0.00210 [+0.0012, +0.0032] (+17/-2)`, `dev_0_4 +0.00070 [+0.0005, +0.0010] (+37/-4)`, `delta_H = 0.00000`.
>    - `judge_lao_on_p59__rescue22_tot_lt2_p4_tiered_{noref,twins}_dev04.json`: `KEEP` / `KEEP`, `H_top1 = 0.0000`; `judge_dirs_on_p59__..._condA_vs_v4shift_dev04.json`: `INCONCLUSIVE` (guards passed, Cond A `np_0_4`/`enveda_0_4`/`timsbench` all `+0/-0`).
> 4. **Tests:** `47 passed, 1 skipped in 12.41s` (`test_w12_fallback_19_22.py`, `test_reach_v3_wire.py`, `test_w9g_metasci_wire.py`, `test_pipeline_profiles.py`, `test_repo_invariants.py`).
>
> Cleared for single locked external CASMI check and merge to `main`.
