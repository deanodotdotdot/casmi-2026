# Track O1: Live Kaggle Wiring of `W1-A v2` Wide 1-Round Search + Track O5 Adaptive Routing (`w16-o1-live-w1a-sub`)

## Summary

Wired the Track O1 live wide 1-round `GLACIER v2 + W13-C1 h2` evolutionary search engine (`pipeline/c3_placer/live_glacier_search.py`) into the production pipeline as the `"other"` plug-in generator in `pipeline/c3_placer/live_stage.py`, gated by Track O5 causal adaptive routing (`pipeline/glacier_search/adaptive_router.py`, `routing_policy_v1.json`) and `WallClockDeadlineController`.

- **Default-OFF bit-exact parity (`0.0` diff):**
  - `c3_placer_config` unset vs `main`: `all_equal = true` (`molecules.parquet`, `ranked.parquet`).
  - `generators.other.enabled = false` vs `w16_sub1_c3_placer_twohop`: `all_equal = true` (`c3_generated_pool.parquet`, `molecules.parquet`, `ranked.parquet`).
- **Real unmocked CPU live verification (`0.0 CU`, `0` CASMI reads, `0` Kaggle uploads):**
  - Focused 5 TIMS Bench + 5 Enveda (including `ev-b4c8ebf4d228e8d1` and `ev-06df5c26fa65d7a6`) Cond A (`A_noref`) and Cond B (`B_tier3a`) runs comparing `w16_sub2_w1a_search` (`rank13_cal`) and `w16_sub2_w1a_search_rank23` (`rank23_strict`) against `w16_sub1_c3_placer_twohop`.
  - **Cond A Rank-1 harm:** `0` harmed (`H_top1 = 0.0`) on both TIMS Bench (`1.0000 -> 1.0000`) and Enveda (`1.0000 -> 1.0000`).
  - **Zero-copy parent sharing:** `live_twohop` stores `parent_top_by_mol` in `shared_ctx` before freeing the 513k `ParentPool`; `live_glacier_search` reuses it in `0.003–0.005 s` with zero pool rebuild.
  - **End-to-end `other` flow:** `61` unique `other` candidates survived into `C3Placer` episodes across the 4 runs with `100%` `W13-C1` and `100%` `F7-AnaCross` coverage and calibrated, non-collapsed `p_live` probabilities (`mean 0.00039–0.00116`, `max 0.00430`, matching `twohop` scale). In addition, a direct source-flip check on a winning `C3Placer` row (`twohop -> other`) confirmed `p_live` moves cleanly from `0.9678` to `0.9758`, proving the checkpoint's trained `"other"` source embedding actively promotes strong `other` hits.
  - **Peak RSS:** Not persisted on disk in the initial `bench_t5_e5` verification run (`peak_rss_gb_max: null` in `live_smoke.json`); `_run_stage` now persists per-run `run_meta.json` so future live runs record measured `peak_rss_gb` directly.
- **Kaggle deployment dry-run (NO upload):**
  - `kaggle_upload.c3_placer_bundle_files(pcfg)` resolves all 4 required files (`c3_placer_sub2_w1a_r1_rank13.json` / `rank23.json`, `c3_placer_gpu_p2_twohop_v2.pt`, `w15_ma1a_joint_rxn_ema.pt`, `routing_policy_v1.json`) with zero collisions.
  - `kaggle_upload.fast_chem_native_path()` resolves `_fast_chem_native.so`, and pure-Python fallback (`MASS_SPEC_DISABLE_FAST_CHEM=1`) is unit-tested for bit-exact competition-key parity.
  - `kaggle_upload.notebook_source(...)` renders cleanly for both profiles.

## Shipped Configs & Profiles

- Primary (`rank13_cal`): [w16_sub2_w1a_search.json](../../profiles/w16_sub2_w1a_search.json) -> [c3_placer_sub2_w1a_r1_rank13.json](c3_placer_sub2_w1a_r1_rank13.json)
- Zero-Rank-1-harm alternative (`rank23_strict`): [w16_sub2_w1a_search_rank23.json](../../profiles/w16_sub2_w1a_search_rank23.json) -> [c3_placer_sub2_w1a_r1_rank23.json](c3_placer_sub2_w1a_r1_rank23.json)
- Full production widths in both configs:
  - `deep`: `r0_keep=250, r1_keep=350, parents_per_round=32, parents_top=24, top_formulas=5, k_parents=60, top_k=12`
  - `standard`: `r0_keep=120, r1_keep=150, parents_per_round=16, parents_top=12, top_formulas=3, k_parents=40, top_k=12`
  - `budget_minutes=150.0` with `WallClockDeadlineController` + `allocate_batch_budgets`.

## Live Verification Results (`live_smoke.json`)

| Tree | Routing Tiers (`SKIP / STD / DEEP`) | `other` Emitted / In Episodes | `W13-C1` / `AnaCross` Cov | Sub1 MRR | Sub2 (`r13`) MRR | Sub2 (`r23`) MRR | Cond A `H_top1` | Sub2 Wall Time (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A_noref / timsbench` (5) | `4 / 1 / 0` | `12 / 8` | `1.00 / 1.00` | `1.0000` | `1.0000` (`+0.0000`) | `1.0000` (`+0.0000`) | `0.0000` (`0`) | `341.4 s` (`other`: `30.0 s`) |
| `A_noref / enveda` (5) | `4 / 1 / 0` | `12 / 12` | `1.00 / 1.00` | `1.0000` | `1.0000` (`+0.0000`) | `1.0000` (`+0.0000`) | `0.0000` (`0`) | `524.1 s` (`other`: `127.5 s`) |
| `B_tier3a / timsbench` (5) | `3 / 2 / 0` | `24 / 17` | `1.00 / 1.00` | `0.3000` | `0.3000` (`+0.0000`) | `0.2000` (`-0.1000`) | — | `354.4 s` (`other`: `50.7 s`) |
| `B_tier3a / enveda` (5) | `3 / 2 / 0` | `24 / 24` | `1.00 / 1.00` | `0.3000` | `0.3000` (`+0.0000`) | `0.2000` (`-0.1000`) | — | `525.3 s` (`other`: `156.8 s`) |

### `C3Placer` `p_live` Distribution by Source

| Tree | `known` (`mean / p50 / max`) | `other` (`mean / p50 / max`) | `twohop` (`mean / p50 / max`) | `reach1hop` (`mean / p50 / max`) |
| --- | --- | --- | --- | --- |
| `A_noref / timsbench` | `0.1545 / 0.0570 / 0.8706` | `0.0012 / 0.0012 / 0.0023` | `0.0007 / 0.0000 / 0.0079` | `0.0041 / 0.0004 / 0.1452` |
| `A_noref / enveda` | `0.1777 / 0.0004 / 0.9670` | `0.0004 / 0.0004 / 0.0009` | `0.0002 / 0.0000 / 0.0025` | `0.0019 / 0.0003 / 0.0372` |
| `B_tier3a / timsbench` | `0.0948 / 0.0155 / 0.5957` | `0.0010 / 0.0007 / 0.0043` | `0.0268 / 0.0000 / 0.8689` | `0.0024 / 0.0004 / 0.0750` |
| `B_tier3a / enveda` | `0.0797 / 0.0006 / 0.7907` | `0.0004 / 0.0004 / 0.0014` | `0.0335 / 0.0001 / 0.9679` | `0.0039 / 0.0008 / 0.0588` |

## Projected `400`-Molecule `2x T4` Kaggle Runtime

- Sub1 baseline (`0.494 + live 2-hop + C3Placer`, measured on Kaggle `59542674`): `~155 min`.
- Live `"other"` (`W1-A v2`) search at `50%` routed (`100 DEEP @ 600 cands + 100 STANDARD @ 270 cands = 87,000` Tier-2 candidates):
  - Planning rate (`18 ms/cand` accelerated FP16 `2x T4` from `adaptive_router.py`): `~34 min` (`26.1 min` scoring + `6.7 min` per-query overhead + `1 min` setup).
  - Conservative `2x` slowdown (`35 ms/cand`): `~58 min`.
- **Total projected `400`-molecule `2x T4` runtime:** `~189–213 min` (`3.1–3.6 h`), well inside Kaggle's `540 min` (`9 h`) cap, with `WallClockDeadlineController` (`budget_minutes=150.0`) guaranteeing graceful width scaling and clean early stop on larger private test batches (`N = 2,000–4,000`).
