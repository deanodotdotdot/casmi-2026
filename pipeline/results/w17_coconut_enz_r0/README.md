# Wave 17 Live Wiring: Unannotated `COCONUT-420k` + `Bioactive-898k` Enzymatic Expansion (`w17_coconut_enz_r0`)

- **Branch:** `w17-coconut-enz-r0`
- **Verdict:** `INFRA` (opt-in production wiring, zero default-OFF drift)
- **Installed artifact (outside git, read-only on `main`):**
  - `build/w17_bioactive_898k/bioactive_898k_parents.parquet` (`26,686,116` bytes / `25.45 MB`, `886,115` rows, `507,023` non-COCONUT bioactive/drug/metabolite parents from permitted `pool.parquet`, `0` formula_key mismatches across all `379,092` COCONUT overlaps, SHA-256 `2a77d18271b54e9abac42095a4ce1305494efc0ff88481e7504c0f6d4cc91331`).

## Summary
- Added [`pipeline/c3_placer/live_coconut_enz.py`](../../c3_placer/live_coconut_enz.py) (`CoconutEnzStore` with optional `extra_store_path` for `Bioactive-898k`, `135` `VNG + GR` enzymatic reactions, dual zero-reference retrieval `Top-100 Sim-ModCos ∪ Top-500 ens4`, direct Tier-2 `GLACIER v2 + W13-C1 h2` bypass, strict leak-free exclusions, and `WallClockDeadlineController` compliance).
- Wired opt-in into `pipeline/c3_placer/live_glacier_search.py`, `pipeline/c3_placer/live_stage.py`, and `pipeline/deploy/kaggle_upload.py` (clean deduplication of `coconut_glacier_parents.parquet` and `bioactive_898k_parents.parquet`).
- Added opt-in profiles `pipeline/profiles/w17_sub_coconut_enz.json` and `pipeline/profiles/w17_sub_bioactive_enz.json`.

## Verification (`0.0 CU`, `0` CASMI reads)
- **Unit tests:** `10/10` passed in `pipeline/tests/test_w17_coconut_enz_r0.py` + `O1` + profile + deploy tests.
- **Bit-exact OFF parity (`TIMS Bench`, Cond A, 3 mols):** `main (w16_sub2_w1a_search) == branch (w16_sub2_w1a_search) == branch (w17_sub_bioactive_enz, coconut_enz.enabled=false)` (`300/300` exact rows, `0.0` diff).
- **Live module benchmark ([bioactive_898k_live_benchmark.json](bioactive_898k_live_benchmark.json), `64` queries, strict `T < 0.72`):**
  - Store loaded `926,529` unique parents (`419,506` COCONUT + `507,023` extra bioactive) in `8.15 s`.
  - **Enveda 24 hard misses:** `COCONUT-420k` `7/24 (29.2%)` → **`Bioactive-898k` `11/24 (45.8%, +4 hits, 0 losses)`** (`7/16` on the `16` unsolved beyond `w950r ∪ E2`).
  - **`60`-query `boardsim_ac` `B_tier3b` miss slice (`20` Enveda + `40` GNPS):** `8/60 (13.3%)` → **`13/60 (21.7%, +5 hits, 0 losses)`**; median `668.5` products/query (`1,000` cap), median `1.264 s/query` CPU.
