# Wave 14-1 T09 — `W13-C1 H1` + `FLARE v2` Fast Same-Formula Stage-1 Pre-Filter

- **Branch:** `exp-w14-t09-stage1-h1-prefilter` (kept pushed so Wave 14-3 `T20`/`T21` can reuse the fast bit-packed `h1_bce` helper on wide `500 -> 30 -> 10` pools; only `pipeline/results/w14_t09_stage1_h1_prefilter/` merges to `main`).
- **Track:** Track 2 (`deep_reach_wide.py` opt-in `stage1_mode = "h1_flare_v2"`, default `"flare_10_6_10"` 100% bit-exact)
- **Compute & Locks:** **`0.0 CU`** local CPU only (`OMP_NUM_THREADS=1`, `<= 4` MP workers, `nice -n 10`). **`casmi_files_read = 0`**, **`external_check_rows = 0`**, **`final_slice_t1_overlap = 0`**, **`0` writes to `/home/dean/mass-spec/build/`**.
- **Verdict:** **`INCONCLUSIVE`** against shipped `flare_full` inside fixed `10/6/10` caps (positive only against an unshipped `flare_top10` cut; does not beat shipped `flare_full` on `timsbench`, `dev_0_4`, or `boardsim_ac` `C2B`/`C3B`).
- **Artifacts:**
  - Code: [`pipeline/isomer_rank/deep_reach_wide.py`](../../isomer_rank/deep_reach_wide.py)
  - Tests: [`pipeline/tests/test_w14_t09_stage1_h1_prefilter.py`](../../tests/test_w14_t09_stage1_h1_prefilter.py)
  - Scripts: [`step1_extract_dev04_h1_logits.py`](step1_extract_dev04_h1_logits.py), [`step2_nested_oof_alpha_and_stage1_eval.py`](step2_nested_oof_alpha_and_stage1_eval.py), [`step3_end_to_end_lao_and_boardsim.py`](step3_end_to_end_lao_and_boardsim.py), [`step4_raw_gen_cache_coverage_audit.py`](step4_raw_gen_cache_coverage_audit.py)
  - Data JSONs: [`stage1_nested_oof_results.json`](stage1_nested_oof_results.json), [`end_to_end_lao_boardsim.json`](end_to_end_lao_boardsim.json), [`raw_gen_cache_audit.json`](raw_gen_cache_audit.json), [`judge_lao_h1_top10_vs_flare_full_noref_dev04.json`](judge_lao_h1_top10_vs_flare_full_noref_dev04.json), [`judge_lao_h1_top10_vs_flare_full_twins_dev04.json`](judge_lao_h1_top10_vs_flare_full_twins_dev04.json), [`judge_lao_h1_top10_vs_flare_top10_noref_dev04.json`](judge_lao_h1_top10_vs_flare_top10_noref_dev04.json), [`judge_lao_h1_top10_vs_flare_top10_twins_dev04.json`](judge_lao_h1_top10_vs_flare_top10_twins_dev04.json)

---

## 1. Summary & Verdict (`INCONCLUSIVE` vs Shipped `flare_full`)

Against the **shipped `flare_full` baseline** inside fixed `10/6/10` per-source caps, replacing `ens4 + FLARE v2` (`flare_10_6_10`) with opt-in `stage1_mode = "h1_flare_v2"` (`h1_alpha = 0.45`, locked via strict 5-fold nested OOF) is **`INCONCLUSIVE`**:
- **End-to-end `judge.py lao --tier dev04` vs shipped `flare_full` (~24 cands/mol):** **`INCONCLUSIVE`** in both `noref` and `twins` — `np_annotated` `+0.0003 [-0.0006, +0.0013]` (`twins +0.0004 [-0.0005, +0.0013]`), `enveda_0_4` `+0.0014 [-0.0014, +0.0040]` (`twins +0.0012 [-0.0015, +0.0038]`), **`timsbench -0.0002`**, **`dev_0_4 -0.0003`**, `H_top1 = 0.0000`.
- **End-to-end `boardsim_ac` vs shipped `flare_full`:** `dev_2_3` overall `-0.00010 [-0.00100, +0.00133]` (`C3A +0.00023`, `C3B -0.00050`, `C2B -0.00036`); `sealed_1_3` overall `+0.00003 [-0.00140, +0.00171]` (`C3A +0.00112`, **`C3B -0.00128`**, **`C2B -0.00018 [-0.00040, -0.00001]`**).
- **Raw Stage-1 pool audit (`10/6/10` caps, Cond B `noref`):** `enveda_0_4` (`168` mols, canonical raw hits `144/168`) `ship 130 -> h1_flare_v2 133` (`+8/-5`, net `+3`), but **`timsbench` (`17` mols, canonical raw hits `13/17`) drops `13 -> 11` (`+0/-2`, net `-2`)**.

Where `h1_flare_v2` **does** show strong signal is **within-cached-pool re-ranking** (at tighter `Top-5`/`Top-10` cuts) and **CPU speed**: within the cached `dev04` Stage-1 pools (`~24` cands/mol), nested-OOF `h1_flare_v2` raises `R@5`/`R@10` by `+6.7` to `+20.0 pp` over `flare_10_6_10`, and beats an unshipped `flare_top10` cut in `judge.py lao` (`KEEP`: `np_annotated +0.0028`, `enveda_0_4 +0.0057`, `timsbench +0.0035`). On cold-cache raw Stage-1 pools (`~121` raw cands/mol on `enveda_0_4`), pure CSR `h1_bce` dot products run in `0.077 ms/mol` (`0.013 s` total for `20,291` candidates) and total cold-cache pre-filtering drops from `212.07 s` to `85.51 s` (`168` Enveda mols). This reinforces `w10a-stage1-rxnshift-04dec`: swapping Stage-1 scorers inside fixed `10/6/10` caps is already near ceiling, so we reserve the fast bit-packed `h1_bce` scorer on this branch for wide-pool Wave 14-3 generation (`T20`/`T21`, `500 -> 30 -> 10`).

We also implemented a safe missing-logits fallback in `deep_reach_wide.py`: if `stage1_mode = "h1_flare_v2"` is called with `mean_fp_logits_by_mol = None` (or no valid logits), `prefilter_wide_stage1` logs a warning and falls back bit-exact to shipped `flare_10_6_10` (`ens4 + FLARE v2`). Shipped default `stage1_mode = "flare_10_6_10"` remains 100% bit-exact (`0.0` diff).

---

## 2. End-to-End 0-CU Impact (`judge.py lao --tier dev04` & `boardsim_ac`)

Evaluated on existing cached `dev04` Stage-2 pools using locked `alpha = 0.45` (source: [`end_to_end_lao_boardsim.json`](end_to_end_lao_boardsim.json)):

### A. Official `judge.py lao --tier dev04` (`noref` & `twins`)

| Comparison | Mode | Verdict | `np_annotated` `ΔNet@25%` (95% CI) | `enveda_0_4` `ΔNet@25%` (95% CI) | `timsbench` `ΔNet@25%` | `dev_0_4` `ΔNet@25%` | `H_top1` |
|---|---|---|---:|---:|---:|---:|---:|
| **`h1_top10` vs shipped `flare_full` (~24/mol)** | `noref` | **`INCONCLUSIVE`** | `+0.0003 [-0.0006, +0.0013]` | `+0.0014 [-0.0014, +0.0040]` | `-0.0002` | `-0.0003` | `0.0000` |
| **`h1_top10` vs shipped `flare_full` (~24/mol)** | `twins` | **`INCONCLUSIVE`** | `+0.0004 [-0.0005, +0.0013]` | `+0.0012 [-0.0015, +0.0038]` | `-0.0002` | `-0.0003` | `0.0000` |
| `h1_top10` vs unshipped `flare_top10` | `noref` | `KEEP` | `+0.0028 [+0.0017, +0.0040]` | `+0.0057 [+0.0025, +0.0091]` | `+0.0035` | `+0.0012` | `0.0000` |
| `h1_top10` vs unshipped `flare_top10` | `twins` | `KEEP` | `+0.0028 [+0.0017, +0.0039]` | `+0.0056 [+0.0024, +0.0089]` | `+0.0035` | `+0.0012` | `0.0000` |

### B. `boardsim_ac` (`dev_2_3` and `sealed_1_3`)

**`sealed_1_3` read history disclosure:** An initial buggy Step 3 run (prior to adding `ctx._prob_cache.clear()` at `step3:471`) executed against `sealed_1_3` and produced invalid scrambled probabilities because `h1_top10` hit `flare_top10`'s stale length-10 `ctx._prob_cache` entries. After fixing that cache-key aliasing bug, Step 3 was rerun cleanly with **zero tuning on `sealed_1_3`** (the exact same `alpha = 0.45` locked from dev04 nested OOF was used unchanged).

| Split | Comparison | Overall Delta (95% CI) | `C1` | `C2A` | `C2B` (95% CI) | `C3A` | `C3B` |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev_2_3` | **`h1_top10` vs shipped `flare_full`** | `-0.00010 [-0.00100, +0.00133]` | `+0.00000` | `-0.00003` | `-0.00036 [-0.00067, +0.00002]` | `+0.00023` | `-0.00050` |
| `sealed_1_3` | **`h1_top10` vs shipped `flare_full`** | `+0.00003 [-0.00140, +0.00171]` | `+0.00000` | `-0.00001` | `-0.00018 [-0.00040, -0.00001]` | `+0.00112` | `-0.00128` |
| `dev_2_3` | `h1_top10` vs unshipped `flare_top10` | `+0.00084 [-0.00108, +0.00205]` | `+0.00000` | `+0.00000` | `-0.00022 [-0.00060, +0.00010]` | `+0.00332` | `+0.00083` |
| `sealed_1_3` | `h1_top10` vs unshipped `flare_top10` | `-0.00019 [-0.00208, +0.00176]` | `+0.00000` | `-0.00001` | `-0.00001 [-0.00018, +0.00017]` | `+0.00068` | `-0.00231` |

---

## 3. Within-Cached-Pool Re-Ranking (`dev04` Strict 5-Fold Nested OOF `alpha` Selection)

Evaluated strictly as **within-cached-pool re-ranking** on `build/track2_reach_v2/score_cache/pools/*_noref_live.parquet` (Condition B, `3,370` strict `dev04` molecules, `1,481` pools with a ground-truth answer, `0` `external_check` rows). Outer-fold selections over `{0.35, 0.45, 0.55, 0.65, 0.75}`: `fold 0 = 0.45`, `fold 1 = 0.55`, `fold 2 = 0.45`, `fold 3 = 0.45`, `fold 4 = 0.45` -> **locked `alpha = 0.45`** (source: [`stage1_nested_oof_results.json`](stage1_nested_oof_results.json)).

| Dataset (`n_ans`) | Metric | `flare_10_6_10` | `h1_flare_v2` (nested OOF) | Paired Delta | 95% Bootstrap CI (10k reps) |
|---|---|---:|---:|---:|---|
| `enveda_0_4` (`135`) | `R@5` | `0.5778` | `0.7778` | `+0.2000` | `[+0.1185, +0.2889]` |
| `enveda_0_4` (`135`) | `R@10` | `0.7852` | `0.9037` | `+0.1185` | `[+0.0519, +0.1926]` |
| `enveda_0_4` (`135`) | `R@20` | `0.9630` | `0.9778` | `+0.0148` | `[-0.0222, +0.0519]` |
| `enveda_0_4` (`135`) | `MRR` | `0.4675` | `0.5947` | `+0.1272` | `[+0.0587, +0.1969]` |
| `timsbench` (`13`) | `R@5` | `0.6154` | `0.7692` | `+0.1538` | `[-0.2308, +0.5385]` |
| `timsbench` (`13`) | `R@10` | `0.8462` | `0.9231` | `+0.0769` | `[-0.1538, +0.3077]` |
| `timsbench` (`13`) | `R@20` | `0.9231` | `1.0000` | `+0.0769` | `[+0.0000, +0.2308]` |
| `timsbench` (`13`) | `MRR` | `0.4489` | `0.6676` | `+0.2186` | `[-0.0353, +0.4548]` |
| `np_0_4` (`531`) | `R@5` | `0.5725` | `0.7175` | `+0.1450` | `[+0.0979, +0.1940]` |
| `np_0_4` (`531`) | `R@10` | `0.7514` | `0.8682` | `+0.1168` | `[+0.0810, +0.1525]` |
| `np_0_4` (`531`) | `R@20` | `0.9567` | `0.9736` | `+0.0169` | `[+0.0000, +0.0339]` |
| `np_0_4` (`531`) | `MRR` | `0.4349` | `0.5475` | `+0.1126` | `[+0.0784, +0.1473]` |
| `gnps_timstof_stress` (`802`) | `R@5` | `0.5299` | `0.5973` | `+0.0673` | `[+0.0287, +0.1060]` |
| `gnps_timstof_stress` (`802`) | `R@10` | `0.7070` | `0.8067` | `+0.0998` | `[+0.0686, +0.1322]` |
| `gnps_timstof_stress` (`802`) | `R@20` | `0.9277` | `0.9601` | `+0.0324` | `[+0.0162, +0.0499]` |
| `gnps_timstof_stress` (`802`) | `MRR` | `0.3865` | `0.4174` | `+0.0309` | `[+0.0042, +0.0582]` |
| `dev_0_4` (`1,481`) | `R@5` | `0.5503` | `0.6583` | `+0.1080` | `[+0.0797, +0.1364]` |
| `dev_0_4` (`1,481`) | `R@10` | `0.7313` | `0.8386` | `+0.1074` | `[+0.0844, +0.1303]` |
| `dev_0_4` (`1,481`) | `R@20` | `0.9413` | `0.9669` | `+0.0257` | `[+0.0142, +0.0371]` |
| `dev_0_4` (`1,481`) | `MRR` | `0.4118` | `0.4824` | `+0.0706` | `[+0.0503, +0.0910]` |

---

## 4. Raw Stage-1 Generation, Cold-Cache Timing & Stage-2 Score Cache Audit

Full raw 3-source Stage-1 generation (`vnp1` max 24, `vnp2` max 16, `regio_swap` max 120) -> `prefilter_wide_stage1` `(10, 6, 10)` on `185` strict `dev04` real timsTOF NP molecules (`enveda_0_4` 168 + `timsbench` 17, Condition B `noref`) with **canonical competition keys** and **separate cold caches** for both `ship` and `h1_flare_v2` (source: [`raw_gen_cache_audit.json`](raw_gen_cache_audit.json)):

- **`enveda_0_4` (`168` mols, `20,291` raw pairs = `120.8` raw cands/mol):**
  - Canonical raw hits = `144/168` (`85.71%`); shipped `flare_10_6_10` kept `130/168` (`77.38%`); `h1_flare_v2` kept `133/168` (`79.17%`, `+8/-5`, net `+3`).
  - Newly promoted pairs = `1,247`, of which **`875` lack Stage-2 scores** in `build/track2_reach_v2/score_cache/` (including `3` ground-truth answers).
  - Cold-cache wall time: shipped `212.07 s` (`ens4 = 143.61 s`, `flare2 = 50.90 s` on `8,237` misses, `keys = 17.42 s`) vs `h1_flare_v2` `85.51 s` (`ens4 = 0.0 s`, `h1_bce = 19.11 s` single-core [`19.09 s` RDKit `FP5286` + `0.013 s` CSR dot], `flare2 = 49.03 s` on `8,199` misses, `keys = 17.24 s`).
- **`timsbench` (`17` mols, `1,464` raw pairs = `86.1` raw cands/mol):**
  - Canonical raw hits = `13/17` (`76.47%`); shipped `flare_10_6_10` kept `13/17` (`76.47%`); `h1_flare_v2` kept **`11/17` (`64.71%`, `+0/-2`, net `-2`)**.
  - Newly promoted pairs = `94`, of which **`67` lack Stage-2 scores** (`0` truth).
  - Cold-cache wall time: shipped `24.82 s` (`ens4 = 15.67 s`, `flare2 = 6.36 s`, `keys = 2.78 s`) vs `h1_flare_v2` `10.46 s` (`h1_bce = 1.03 s`, `flare2 = 6.38 s`, `keys = 3.04 s`).
- **Total newly promoted unscored pairs (`enveda_0_4 + timsbench`):** **`942` pairs** (`3` truth), `~0.031 CU` on L4 (or extrapolated `~17,160` pairs / `~0.57 CU` across all `3,370` `dev04` molecules). Zero Colab GPU was allocated; an L4 delta scoring pass is **not** recommended inside fixed `10/6/10` caps given the `INCONCLUSIVE` verdict and `timsbench` raw drop (`13 -> 11`).
- **Cold-cache raw-pool CPU timing projection (400 molecules):** On actual raw pools (`~121` raw cands/mol on `enveda_0_4`), single-core uncached `h1_bce` featurization + CSR dot takes `113.8 ms/mol` -> **`45.5 s` (`+0.76 min`) per 400 mols** (`0.077 ms/mol` pure CSR dot), while eliminating Stage-1 `ens4` (`854.8 ms/mol` -> `341.9 s` per 400 mols on CPU). On narrower cached pools (`~24` cands/mol), single-core `h1_bce` takes `23.07 ms/mol` (`9.23 s` per 400 mols; `0.020 ms/mol` CSR dot).

---

## 5. Proposed `pipeline/docs/graveyard.jsonl` Line (For Integrator)

```json
{"id": "w14-t09-stage1-h1-prefilter-05dec", "date": "2026-12-05", "track": "track2", "idea": "Replace ens4 + FLARE v2 with bit-packed W13-C1 H1 BCE + FLARE v2 (alpha=0.45) inside fixed 10/6/10 Stage-1 caps in deep_reach_wide.py", "verdict": "INCONCLUSIVE", "evidence": "vs shipped flare_full (~24/mol): judge.py lao dev04 INCONCLUSIVE in noref & twins (np_annotated +0.0003/+0.0004, enveda_0_4 +0.0014/+0.0012, timsbench -0.0002, dev_0_4 -0.0003); boardsim_ac sealed_1_3 overall +0.00003 (C3B -0.00128, C2B -0.00018 [-0.00040, -0.00001]); raw 10/6/10 audit enveda_0_4 130->133 (+8/-5) but timsbench 13->11 (+0/-2)", "why_failed": "Shipped flare_10_6_10 already captures most recall inside fixed 10/6/10 caps (enveda 130/144, timsbench 13/13), so swapping Stage-1 scorers inside narrow caps yields no net end-to-end gain over flare_full and loses 2 timsbench raw hits", "rule": "Do not swap Stage-1 pre-filter scorers inside fixed 10/6/10 caps (reinforces w10a-stage1-rxnshift-04dec); reserve fast bit-packed H1 BCE + FLARE v2 (0.013s CSR dot for 20k cands) for wide-pool Wave 14-3 generation (T20/T21, 500->30->10)", "ref": "pipeline/results/w14_t09_stage1_h1_prefilter/README.md"}
```
