# The pipeline now

What the pipeline is on `main` today, in one place. Only the integrator edits this file, after a merge that changes one
of these facts (`AGENTS.md`, "Working beside other agents"); a branch proposes changes in its report. Full chronological
history is in [HISTORY.md](HISTORY.md), and every Kaggle submission is in [deploy/SUBMISSIONS.md](deploy/SUBMISSIONS.md).

*Proposed compact replacement prepared by `w17-repo-cleanup` (11 December 2026; target file: `pipeline/CURRENT.md`).*

## Current best model (public board best **0.494**; cube baseline **0.486**)

The public leaderboard co-best is **`0.494`**, shared by two stacks anchored on `flare_v1` intact + `combiner_v2.json`
(`0%` prior shrinkage, `stdR == 1.0`, NO `T08`, NO `T35`):

1. **Wave 15 Clean `0.492` + 2-seed `F7-AnaCross` ([`w15_0492_anacross.json`](profiles/w15_0492_anacross.json), submission `59504538`, `COMPLETE = 0.494`, [record](results/orth_anacross/README.md)):**
   Adds the 2-seed neural relative-spectrum comparator (`anacross_seed1.pt` `22a796a8…` + `anacross_seed2.pt` `950ea268…`,
   `ref_structs_v1.parquet` `8bf7be6e…`, `ref_meta.npz` `28b0618b…`, `anacross_weight = 0.25`, `raw`, `stdR == 1.0`) on
   top of clean `0.492` (`w13c1-p59v2`: `#59v2` + `#22` + `W13-C1 v2` `w = 0.015`, `flare_v1` kept).
2. **Wave 16 Sub #1 `C3Placer` + Live 2-Hop ([`w16_sub1_c3_placer_twohop.json`](profiles/w16_sub1_c3_placer_twohop.json), submission `59542674`, `COMPLETE = 0.494`, `+0.000` vs `59504538`, [record](results/w16_c3_sub1_live/README.md)):**
   Extends `w15_0492_anacross` with default-OFF `pipeline/c3_placer/` (on-the-fly `513,366`-parent condition-symmetric
   two-hop generation + `C3Placer` Set Transformer `c3_placer_gpu_p2_twohop_v2.pt` SHA-256 `5218e474791ada6af652b71c01de455a8d5c3b372a291d3fce14adabb44689ce`,
   `rank13_cal` `theta=0.20, gamma=1.5, theta1=0.85, gamma1=1.5, kmax=2`, library-promoted rows immune; `MA-1A` used only
   for CPU two-hop pre-ranking, never inside `combiner_v2`). Companion reach-only checkpoint: `c3_placer_gpu_p2_reach_v2.pt`
   (SHA-256 `fa206361ff82b836b5a64648a9b660f84d01385ca0898bd4eed95ed2501bd017`).

**Latest submitted candidate (`PENDING`):**
- **Wave 16 Sub #2 Live `W1-A v2` Wide 1-Round Search + Track `O5` Routing ([`w16_sub2_w1a_search.json`](profiles/w16_sub2_w1a_search.json), submission `59663882`, `d0938a33`, [record](results/w16_o1_live_w1a_sub/README.md)):**
  Extends `w16_sub1_c3_placer_twohop` with `"other"` plug-in generator `pipeline/c3_placer/live_glacier_search.py` (wide
  1-round `GLACIER v2 + W13-C1 h2` search, `250/350/32p` DEEP / `120/150/16p` STANDARD, Track `O5` `r50` adaptive routing
  `routing_policy_v1.json`, C++ `_fast_chem_native.so` + `2× T4` speedups, `150.0 min` `WallClockDeadlineController`).
  Zero-Rank-1-harm alternative profile: [`w16_sub2_w1a_search_rank23.json`](profiles/w16_sub2_w1a_search_rank23.json).

**Hidden-board calibration (`m7_probes`, 8 December 2026, [record](results/w16_probe_calibration/README.md)):**
Four zero-noise Kaggle probes (`59517049 = 0.000` pre-shortlist; `59564988 = 0.400` non-promoted; `59564617 = 0.053`
unannotated DB; `59565395 = 0.025` generated-pool-only) jointly solved on `boardsim_ac dev_2_3` pin **`Class 1 = 12.2%`,
`Class 2A = 43.7%` (`0.347` = `70%` of score), `Class 2B = 14.6%`, `Class 3 = 29.5%`**, predict Probe 3 out-of-sample
(`0.0270` vs `0.025`) and Sub #1 (`+0.0028` vs `+0.000`), and permanently close `K=200` pre-shortlist rescue. Dropping
`flare_v1` and routing exposed `MA-1A` (`+0.647 z` DiD) into `combiner_v2` dropped monotonically (`59504538` `0.494` ->
`59504391` `0.484` -> `59504794` `0.477`), confirming `flare_v1` must stay intact.

## Installed production checkpoints & artifacts (`main/build/`, read-only)

| Component | Path in `main/build/` | SHA-256 prefix | Role in `0.494` / Wave 16 stack |
|---|---|---|---|
| **Contrastive ranker (`ens4_AB_ema`)** | `build/isomer_rank/ranker/{ranker_v2_v2_A_best_ema,ranker_v2_v2_B_best_ema,sim67,final30B}.pt` | `1d9474e8…`, `6aa0d7ef…`, `24749485…`, `947dda5f…` | 4-ckpt `zscore_mean`, `formate_equal`, `S4` fixes |
| **`GLACIER v2` pos + neg** | `build/glacier/s3_arm3_v2.pt`, `build/glacier/s3_neg_v2.pt` | `64efd4b9…`, `4cad8b0d…` | `timsTOF`, `hybrid` cosine+entropy, `energy_match` |
| **`FLARE v1` + `FLARE v2`** | `build/flare/flare_v1_last.pt`, `build/flare/flare_v2_ema.pt` | `d159c14f…`, `4036190d…` | Bidirectional MaxSim (`strip_stereo=False`, keep `v1`!) |
| **`ICEBERG 2.1 timsTOF`** | `build/iceberg/iceberg_timstof_inten_best.pt` | `b002c197…` | `[M+Na]+`/`[M+K]+`-only backfill (`scale=1.2003`) |
| **`Spectral Combiner v2`** | `pipeline/results/combiner_v2/combiner_v2.json` | `bb9fd99b…` | `w={0.2015, 0.3741, 0.1817, 0.2426}`, `0%` shrinkage |
| **`W13-C1 v2` subformula** | `build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt` | `9d0b1839…` | 5th orthogonal neural channel (`w=0.015`, `h1=0.25`) |
| **`F7-AnaCross` (2-seed)** | `build/orth_anacross/{anacross_seed1,anacross_seed2}.pt`, `ref_structs_v1.parquet`, `ref_meta.npz` | `22a796a8…`, `950ea268…`, `8bf7be6e…`, `28b0618b…` | Relative-spectrum comparator (`w=0.25`, `stdR==1.0`) |
| **MetaSci timsTOF overlay** | `build/track1_w9g_metasci_timstof/metasci_clean.parquet` | `90f6de4c…` | `+846` CC0 timsTOF Pro 2 reference spectra |
| **Track 2 Reach v4 stores** | `build/track2_mmp_edit/coconut_mmp_lib.json`, `build/track2_reach_v3_placement/production_specialist_live_tiered/`, `build/track2_w12_idea36_parent_shift/production_specialist_v1_shift/`, `build/w12_coconut_glacier_parents/coconut_glacier_parents.parquet` | `d2c63ebb…`, `9dc5239c…`, `9eebde8d…`, `b9b0af1c…` | 1-hop MMP/glyco/regio + pure-NumPy 50/50 shift specialist + `839,012` predicted COCONUT parents (`#59v2`) |
| **Wave 16 `C3Placer` + `MA-1A` pre-ranker + `O5` router** | `build/w16_c3_sub1_live/c3_placer_gpu_p2_twohop_v2.pt`, `build/w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt`, `pipeline/results/w16_o5_adaptive_routing/routing_policy_v1.json` | `5218e474…`, `0a2d11eb…` | Live 2-hop + `W1-A v2` search placement & adaptive routing |
| **Cube & frozen baselines** | `build/dev04_cube/`, `build/frozen_baselines/{wave_d_s4,wave_d_s4_t1a}/`, `build/eval_boardsim_ac/` | `ee6d4b40…`, `8ae9cf47…` | Canonical `dev04_cube` (`wave_d_s4_t1a`) & `boardsim_ac` |

*Core order layers on `wave_d_s4_t1a` (`0.486`):* Track 1 `S4` fixes (`ppm=15.0`, `timstof_ppm_offset=1.45`,
`window5_prior_ppm`, `top_high_mw=250`, `zscore_mean`, `loss_weight_floor=0.0`, `fragment_rules_v2`, pre-shortlist
`npflag`/`npobt`, `e180 high_gate 0.90/4`), Track 1A Phase 1 (`cutoff=0.75, min_matched=4, polarity_blend=0.75`) +
Phase 2 (`library_min_linear_cosine=0.50`, `library_light_cutoff=0.80` for `<=350 Da`), and Track 1C `batch_delta_net`.
Retired `v3.1` checkpoints remain installed on disk but are never shipped (`59210399 = 0.469`).

## What runs with bare defaults (`_stage.json`)

The bare CLI default in `pipeline/isomer_rank/weight_sets/_stage.json` (`0.425`, submission `58660446`, 21 Nov 2026:
`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, legacy
`glacier_msg.ckpt` + legacy library matcher, `score.Q = 1/3`, `coconut_obtainable.parquet`) stays unchanged so
regression tests and bit-exact default-OFF invariance remain green. Use `--profile <name>` for every modern stack.

## Public leaderboard milestones (differences `< 0.03` are noise)

Every scored run and probe is logged in full in [deploy/SUBMISSIONS.md](deploy/SUBMISSIONS.md). Key milestones:

| Milestone / Profile | Sub ref | Public score | Date (UTC) | Record |
|---|---:|---:|---|---|
| `ranker-glacier` (first GLACIER stack) | `58319770` | `0.392` | 13 Nov 2026 | [simulated_feature](results/simulated_feature/README.md) |
| Bare CLI default (`water-final30b`, `_stage.json`) | `58660446` | `0.425` | 21 Nov 2026 | [water_final30b_submission.json](results/isomer_rank/water_final30b_submission.json) |
| Refit-collapse lesson (`…-obtainable-refit-c`, unmerged) | `58516553` | `0.381` | 18 Nov 2026 | [SUBMISSIONS.md](deploy/SUBMISSIONS.md) |
| Wave 1 Champion (`s3_arm3` + `s2_neg` + `fragment_max/entropy`) | `58906530` | `0.461` | 25 Nov 2026 | [wave1_stack/README.md](results/wave1_stack/README.md) |
| Wave 3 `W1_t2 + FLARE v1` | `58961370` | `0.473` | 26 Nov 2026 | [flare/README.md](results/flare/README.md) |
| Wave D Primary (`wave_d.json`: `ens4` + `G2` + `FL1+2` + `ICEBERG` + `cv2`) | `59033168` | `0.476` | 28 Nov 2026 | [combiner_v2.json](results/combiner_v2/combiner_v2.json) |
| Wave D + `S4` forensic fixes (`wave_d_s4.json`) | `59127707` | `0.482` | 29 Nov 2026 | [wave_d_s4.json](profiles/wave_d_s4.json) |
| Clean `v3.1` stereo-stripped (`v31_r6_fl31B_v2_t2q.json`, retired) | `59210399` | `0.469` | 1 Dec 2026 | [SUBMISSIONS.md](deploy/SUBMISSIONS.md) |
| **Cube baseline:** Wave D + S4 + Track 1A (`wave_d_s4_t1a.json`) | `59224763` | `0.486` | 1 Dec 2026 | [track1a_library_rule/README.md](results/track1a_library_rule/README.md) |
| Track 2A grounded 1-step VNP (`wave_d_s4_t1a_t2a.json`) | `59226860` | `0.488` | 1 Dec 2026 | [track2a_virtual_np/README.md](results/track2a_virtual_np/README.md) |
| Unified Reach v2 (`59258970`), Reach v3 `p12` (`59312437`), +MetaSci (`59321153`), +Shift (`59343778`) | 4 subs | `0.491` | 2–4 Dec 2026 | [SUBMISSIONS.md](deploy/SUBMISSIONS.md) |
| Wave 12 Reach v4 Full (`59361080`) & Wave 13 `+W13-C1 v2 + #59v2` (`59382872`) | 2 subs | `0.492` | 4–5 Dec 2026 | [track3_w13c_subformula_ranker/README.md](results/track3_w13c_subformula_ranker/README.md) |
| Wave 14 `w14_fast_bundle` (`59421778`) / `w14_full` (`59449008`) & Wave 15 `MA-1A+T08` (`59485178`, `59486012`) | 4 subs | `0.485–0.487` | 6–7 Dec 2026 | [w14_t34_full_bundle/README.md](results/w14_t34_full_bundle/README.md) |
| Wave 15 exposed `MA-1A` in `cv2` (`flare_v1` dropped: `w=0.30` `59504391`, `w=0.377` `59504794`) | 2 subs | `0.484` / `0.477` | 7 Dec 2026 | [orth_anacross/README.md](results/orth_anacross/README.md) |
| **Co-best:** Wave 15 Clean `0.492` + `F7-AnaCross` (`w15_0492_anacross.json`) | `59504538` | **`0.494`** | 7 Dec 2026 | [orth_anacross/README.md](results/orth_anacross/README.md) |
| **Co-best:** Wave 16 Sub #1 `C3Placer` + Live 2-Hop (`w16_sub1_c3_placer_twohop.json`) | `59542674` | **`0.494`** | 8 Dec 2026 | [w16_c3_sub1_live/README.md](results/w16_c3_sub1_live/README.md) |
| **Latest:** Wave 16 Sub #2 Live `W1-A v2` Search + `O5` (`w16_sub2_w1a_search.json`) | `59663882` | `PENDING` | 10 Dec 2026 | [w16_o1_live_w1a_sub/README.md](results/w16_o1_live_w1a_sub/README.md) |

## Supporting tools on `main` (do not change pipeline output)

- **Standard evaluation page ([results/evaluation/pipeline_readings.md](results/evaluation/pipeline_readings.md)):**
  Historical Nov 2026 readings for the legacy `_stage.json` sets; modern changes are evaluated via `judge.py` (`dev04_cube`)
  and `boardsim_ac.py` (`m7_probes`).
- **Study dataset "Answers at places 2 to 25" (`build/answers_at_places_2_to_25/dataset/`):** Diagnostic only — never
  report a change on it (`AGENTS.md`).
- **Query dashboard (`pipeline/dashboard/server.py`, `build/dashboard/`):** Local inspection UI on port `8765`.
- **Active priorities:** See [docs/going_big_class3_strategy.md](docs/going_big_class3_strategy.md) and
  [docs/three_track_roadmap.md](docs/three_track_roadmap.md).
