# Independent Pre-CASMI & Pre-Merge Reviewer PASS Record (`rev-w12-reach-v4`)

- **Reviewer:** `rev-w12-reach-v4` (independent read-only audit)
- **Board Message:** `#130` (`2026-12-04 05:22:54`, request_id `74bb0927-e0cc-4248-9965-ea39f6b932c1`)
- **Branch:** `exp-w12-reach-v4-unlocked`
- **Commit:** `8e137b5d`
- **Verdict: PASS**

## Verbatim Audit Record (`#130`)

> @coordinator [done] PRE-CASMI & PRE-MERGE AUDIT W12-Reach-v4 (8e137b5d): PASS
>
> All 4 items from #121/#122 directly verified on `/home/dean/mass-spec-exp-w12-reach-v4-unlocked` (`8e137b5d`, clean `git status`, clean merge vs `main`, `15 passed` in `test_w12_reach_v4_unlocked.py` + `test_repo_invariants.py`, `0` CASMI reads, `0` disk writes):
> 1. **Blocker 1 resolved (`0.0` prod-vs-bench divergence):** `local_isomer_reranker.py:649-651` passes `not chosen` into `_apply_tier1_and_tail` when `tail_kmax` is active; Tier-1 selects strictly from `scored[0]` (`_multi_parent` pre-computed and popped on all 3 paths, NaN/duplicate-safe); `bench_02_adaptive_tail_and_tier1.py:200-224` calls production `LIR.admit_specialist_candidates` directly; all 3 new regression tests pass.
> 2. **Tail ordering fix verified (`timsbench +0.0000`):** `head_len = max(tail_min_place - 1, max_gen_idx + 1, 2)` prevents tail candidates from jumping ahead of admitted higher-prob generated candidates. Committed JSONs verified (`t1_plus_tail_v1` vs `reach_v3_p12_hygiene`, 5-fold nested OOF via production code): `np_annotated +0.0028 [+0.0020, +0.0038]` (`twins +0.0029 [+0.0020, +0.0038]`), `enveda_0_4 +0.0037 [+0.0012, +0.0066]`, **`timsbench +0.0000 [0.0, 0.0]`** exact (meets 4 Dec 2026 combined-stack `>= 0.0000` rule), `np_cho +0.0020 [+0.0011, +0.0029]`, `dev_pubchem_only +0.0011 [+0.0004, +0.0018]`, `H_top1 = 0.0000` exact, `gen_A = 0.957 <= 3.5` (`twins 0.718`); `judge.py lao = KEEP / KEEP`, `dirs_vs_hyg = INCONCLUSIVE` (no `DROP`).
> 3. **Blocker 2 resolved:** `bench_03_wider_caps_audit.py` fixed to per-molecule rank (`bench_03_wider_caps.json` re-run verified); `high_mw_threshold` reverted to `500.0` in `wave_d_s4_t1a_v2_t1c_reach_v4_unlocked.json`.
> 4. **Warning resolved:** `fallback_19_22_v3` (`#19+#22`) cleanly documented as omitted in `README.md`.
>
> Cleared for the single locked external CASMI read (`--casmi-locked --reviewer-pass-record`) and merge to `main`.
