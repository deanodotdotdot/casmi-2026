# Independent Reviewer Pre-CASMI & Pre-Merge PASS Record (`exp-w1-t1a-lib-v2`)

- **Reviewer:** `rev-t1a-v2` (fresh read-only independent reviewer, swarm board messages `#21` & `#24`, 2026-12-02)
- **Branch:** `exp-w1-t1a-lib-v2`
- **Commit SHA:** `f8fa7981` (code commit `c70711b3a1b7812f7b9e6ff4decf6e94873ebbf3`)
- **Profile:** `wave_d_s4_t1a_v2` (`library_cutoff=0.75`, `library_light_cutoff=0.80`, `library_light_precursor_mz=350.0`, `library_min_matched=4`, `library_polarity_blend=0.75`, `library_min_linear_cosine=0.50`)
- **VERDICT: PASS**

## Summary of Reviewer Verification (`#21` & `#24`)

- **Full diff & production wiring:** Audited `pipeline/config.py` (990 lines, `< 1000` invariant clean), `pipeline/deploy/notebook.py`, `pipeline/isomer_rank/{library_match.py, stage.py, fusion.py}`, and `pipeline/profiles/wave_d_s4_t1a_v2.json`. Zero `pipeline.results.*` imports in production code; full `config.py <-> notebook.py` parity.
- **Backward compatibility & dead-end rules:** Legacy, `wave_d_s4`, and `wave_d_s4_t1a` remain bit-for-bit unchanged at defaults (`library_min_linear_cosine=0.0`, `library_light_cutoff=None`). Hard S5 promotion kept (`fragment_max`), zero candidate-score gating, `0%` weight/prior shrinkage (`nolib dev_0_4` `+0.0000`).
- **Warning #1 closed (`c70711b3` / `f8fa7981`):** `effective_library_cutoff` clamps with `np.where(row_light, np.maximum(eff, float(light_cutoff)), eff)` so `light_cutoff < base_cutoff` can never lower the cutoff below `base_cutoff`; unit test added and verified.
- **Judge records & Roadmap 1A gates:** Independently reproduced `judge.py cube --tier dev04 --no-log`: `KEEP` (`np_0_4 noref +0.0128 [+0.0085, +0.0176]`, `enveda_light_le348 +0.0433 [+0.0148, +0.0781]`, `np_cho +0.0135`, `np_both_polarities +0.0153`, `np_0_4 twins -0.0006`, `enveda_0_4 twins -0.0006`, `np_0_4 has_ref_twins -0.0012`, sparse `has_ref_twins -0.0017`, all 5 dev folds positive). Exact live `timsbench_plant_standards` parity verified (`judge_dirs_timsbench.json`).
- **Tests:** `scripts/run_tests.sh full` passed (`977 passed, 11 skipped, 0 failed`); reviewer read-only targeted suite passed (`27 passed`); `summary_registry.py validate` passed (`OK`).
