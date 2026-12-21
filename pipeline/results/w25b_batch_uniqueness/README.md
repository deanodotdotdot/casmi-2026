# Wave 25B (`w25b-batch-uniqueness`): Batch-Level Duplicate-Structure Conflict Resolution (`DROP`)

**Verdict: `DROP` (Fast Kill Gate triggered; 0.0 CU, 0 production files touched, 0 CASMI / `sealed_1_3` / `final_slice_t1.txt` reads).**

We tested whether resolving duplicate Rank-1 structure predictions across a 400-molecule competition batch improves `boardsim_ac dev_2_3` (`20×400`) on top of shipped `w22b + w20c` (`0.51194` `KEEP1` / `0.51350` `cal_r1`). It fails the fast kill gate on every metric:

1. **Theoretical distinct-molecule oracle headroom is 2.5× below the `+0.0010` kill gate:** After separating out `5.95` artifactual cross-dataset ground-truth duplicates per `boardsim_ac` board (`Enveda+GNPS` and `TIMS Bench+GNPS` sharing identical stereo-free `inchikey14`), genuine distinct-molecule Rank-1 collisions occur only `3.70` times per 400-molecule board (`74` across 20 boards: `62` both-wrong, only `12` one-true-owner). Even an omniscient oracle choosing the exact optimal Rank-1 owner gains only **`+0.00040` `m7_probes`** (`12` wins across `8,000` observations; `+0.00068` even for an omniscient R1-vs-Top25 oracle across all 25 ranks).
2. **Strict nested 5-fold OOF (`10,000` cluster-paired bootstrap reps) across 263 configs in 4 original algorithm families fails on every duplicate regime (`0%`, `1.5%`, `2%`, `5%`):**
   - `0%` ground-truth duplicates (`clean_0pct`): **`+0.00003` `[-0.00004, +0.00004]`** (`ci_pos = False`; best fixed `+0.00031`; symmetric single-slot R1<->R2 swap best in-sample `+0.00034`).
   - Canonical `boardsim_ac` (`1.49%` true duplicates): **`-0.00040` `[-0.00143, 0.00000]`** (`Enveda = -0.00402`, `H_top1 = 5`).
   - `2%` true-duplicate stress test: **`+0.00020` `[-0.00023, +0.00070]`** (`ci_pos = False`, `Enveda = -0.00023`, `H_top1 = 3`).
   - `5%` true-duplicate stress test: **`-0.00008` `[-0.00034, 0.00000]`** (`ci_pos = False`).
3. **Zero collisions on our closest timsTOF natural-product benchmarks and hidden-test stereoisomer hazard:** On `dev04_cube` (`0.501 + w22b`), `Enveda natural products` (`n = 168`, `noref` & `twins`) and `TIMS Bench plant standards` (`n = 17`, `noref` & `twins`) have **zero** Rank-1 collisions (`0.0 / batch`, oracle `+0.00000`), and public `test.parquet` (`n = 400`) also has zero Rank-1 collisions (`400 / 400` distinct). On `Public natural products` / `NP04` (`20×400`, `0%` duplicates), distinct-molecule oracle headroom reaches `+0.0035..+0.0043`, yet blind resolution still scores **negative (`-0.00013` to `-0.00276`)** due to MRR loss asymmetry (`-0.96` wrong Rank-1 demotion vs `+0.50` Rank-2 rescue). Moreover, competition documentation does not guarantee zero stereoisomers (epimers/diastereomers share identical stereo-free `inchikey14` under the organizer scorer); because `~59%` of hidden test molecules (`Class 2A/2B`) have no public reference spectrum (`lib_sim == 0.0`), no library threshold `tau_own` can protect true Class 2A/2B duplicate `inchikey14` pairs.

---

## 1. Hypothesis & Exact Baseline Parity

**Hypothesis:** If molecules in a 400-molecule competition batch are distinct compounds, resolving Rank-1 `inchikey14` collisions by demoting the colliding structure in the weaker query (while protecting strong library matches with `lib_B >= tau_own`) will flip Rank-2 true isomers to Rank 1 with `0.0 CU` and `< 2 s` runtime.

**Exact baseline parity (`diag_collisions.py` -> [`diag_collisions.json`](diag_collisions.json)):**
We rebuilt full per-candidate Top-25 arrays (`keys`, `scores`, `eff_scores`, `lib_sim`, `lib_cut`, `promoted`, `sp_plus_f`, `prior`, `is_generated`) on `boardsim_ac dev_2_3` (`20×400`) and verified exact parity before running any collision tests:
- `base_0501`: `0.0e+00` max abs diff and `8,000 / 8,000` identical Top-25 keys vs W23B/W20C cache; `m7_probes = 0.502894` (`0.50289`).
- `base_0501_w22b`: `0.0e+00` max abs diff and `8,000 / 8,000` identical Top-25 keys; `m7_probes = 0.507068` (`0.50706`).
- `w22b + w20c KEEP1`: `m7_probes = 0.511936` (`0.51194`).
- `w22b + w20c cal_r1`: `m7_probes = 0.513496` (`0.51350`).

---

## 2. Phase-0 Collision & Theoretical Oracle Headroom Audit (`boardsim_ac dev_2_3`)

Across all `20×400` canonical boards (`8,000` observations), `w22b + w20c KEEP1` and `w22b + w20c cal_r1` produce identical Rank-1 collision statistics (`157` duplicate Rank-1 `inchikey14` groups = `7.85 / board`, `min = 3`, `max = 12`). However, forensic inspection uncovered a critical evaluation artifact: `boardsim_ac` deduplicates by `(dataset, molecule_id)` rather than stereo-free `inchikey14`, so **`5.95` ground-truth duplicate `inchikey14`s per 400-molecule board (`1.49%`; `99` `Enveda+GNPS` and `20` `TIMS Bench+GNPS` pairs across 20 boards)** appear in canonical boards.

| Collision Slice (`w22b + w20c`, 20×400) | Groups (20b) | `0_true` / `1_true` / `2+_true` | Oracle 1 Best Single Owner (`Δm7`, W) | Oracle 2 Best Subset (`Δm7`, W) | Oracle 3 R1-vs-Top25 (`Δm7`, W) |
|---|---:|---|---:|---:|---:|
| **All canonical R1 collisions** | `157` (`7.85/b`) | `78 / 12 / 67` | `+0.00185` (`28W`) | `+0.00248` (`44W`) | `+0.00276` (`94W`) |
| ↳ Artifactual GT-duplicate pairs (`1.49%`) | `83` (`4.15/b`) | `16 / 0 / 67` | `+0.00145` (`16W`) | `+0.00208` (`32W`) | `+0.00208` (`36W`) |
| ↳ **Genuine distinct-GT pairs (`0%` dups)** | **`74` (`3.70/b`)** | **`62 / 12 / 0`** | **`+0.00040` (`12W`)** | **`+0.00040` (`12W`)** | **`+0.00068` (`58W`)** |

Key diagnostic findings:
- Only `16` unique `(rank1_key, molecule_pair)` distinct-GT collisions occur across all `20` boards (`3.70` per 400-molecule board), and `62 / 74` (`83.8%`) are `0_true` (both queries wrong, predominantly `Class 3A/3B` analogs).
- Even an omniscient oracle on genuine distinct-GT collisions gains only **`+0.00040`** (`+0.00068` across all 25 ranks), falling **2.5× below the `+0.0010` kill gate**.
- Naive blind demotion (`tau_own = 0.85`) collapses by **`-0.00822` to `-0.00992`** (`Enveda -0.031..-0.039`, `66–71` Rank-1 harms) on canonical `1.49%`-duplicate boards because `67` true-duplicate collisions lose `-0.96` MRR each.

---

## 3. Four-Family Strict Nested 5-Fold OOF & Duplicate Stress Tests (`10,000` Bootstrap Reps)

Evaluated in [`eval_uniqueness_killgate.py`](eval_uniqueness_killgate.py) -> [`eval_uniqueness_killgate.json`](eval_uniqueness_killgate.json) across **263 configs** spanning 4 original families (`F1` greedy highest-confidence R1 demotion, `F2` baseline-order-preserving soft margin penalty, `F3` global Hungarian bipartite linear assignment with duplicate slack, `F4` strict zero-Rank-1-harm R2..25 pruning, plus `OFF`), with strict 5-fold cluster-disjoint nested OOF (`Enveda >= -0.0002`, `TIMS >= -0.0002`, `C1 >= -0.0005` inner guardrails) and `10,000` cluster-paired bootstrap replicates. Results are identical on `w22b + w20c KEEP1` (`0.51194`) and `cal_r1` (`0.51350`):

| Regime (`w22b + w20c KEEP1` & `cal_r1`) | `gt_dup/b` | `r1_dup/b` | Best Fixed (`F1..F4`) `Δm7 [95% CI]` | Strict Nested 5-Fold OOF `Δm7 [95% CI]` | `ci_pos` | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `Ev Δ` | `TB Δ` | `H_top1` |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`clean_0pct` (`0%` GT dups)** | `0.0` | `3.7` | `F2_p8.0_t95_ol0_r1`: `+0.00031 [0.00000, +0.00087]` | **`+0.00003 [-0.00004, +0.00004]`** | `False` | `+0.0000` | `+0.0000` | `-0.0002` | `+0.0002` | `+0.0001` | `+0.00000` | `+0.00000` | `0.00013` (`1`) |
| **`canonical_1.5pct` (`boardsim_ac`)** | `6.0` | `7.8` | `F4_r2p_ol90_om4_pr0`: `+0.00000` (`F1..F3 < 0`) | **`-0.00040 [-0.00143, 0.00000]`** | `False` | `+0.0000` | `+0.0000` | `-0.0027` | `+0.0000` | `+0.0000` | **`-0.00402`** | `+0.00000` | `0.00063` (`5`) |
| **`stress_2pct` (`2%` dups)** | `8.0` | `10.2` | `F2_p0.5_t75_ol0_all`: `+0.00024 [-0.00025, +0.00072]` | **`+0.00020 [-0.00023, +0.00070]`** | `False` | `+0.0000` | `+0.0009` | `-0.0015` | `+0.0002` | `+0.0001` | **`-0.00023`** | `+0.00392` | `0.00037` (`3`) |
| **`stress_5pct` (`5%` dups)** | `20.0` | `20.9` | `F4_r2p_ol95_om0_pr0`: `+0.00000` (`F1..F3 < 0`) | **`-0.00008 [-0.00034, 0.00000]`** | `False` | `+0.0000` | `+0.0000` | `-0.0006` | `+0.0000` | `+0.0000` | `+0.00000` | `+0.00000` | `0.00012` (`1`) |

An additional 720-config sweep of symmetric single-slot Rank-1<->Rank-2 swaps (reducing wrong-demotion loss from `-0.96` to `-0.50`) still topped out in-sample at `+0.00034 [0.00000, +0.00092]` on `clean_0pct`, `-0.00002` on `canonical_1.5pct` (`Enveda -0.00046`), `+0.00029 [-0.00010, +0.00080]` on `stress_2pct`, and `+0.00000` on `stress_5pct`.

---

## 4. `dev04_cube` Cross-Dataset Check (`3,370` Molecules, Exact `0.501 + w22b`, `0%` GT Duplicates)

| Batch Definition (`dev04_cube`, `0%` GT dups) | `n_obs` | `r1_dup/b` | `0t / 1t / 2+t` | Oracle 1 (`ΔMRR`, W) | Oracle 3 (`ΔMRR`) | Blind `F2_p2_t85` (`ΔMRR`, W/L) | Blind `F4_r2p_ol85` (`ΔMRR`, W/L) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`Enveda natural products` (`168`, `noref` & `twins`)** | `168` | **`0.0`** | `0 / 0 / 0` | **`+0.00000` (`0W`)** | `+0.00000` | `+0.00000` (`0W/0L`) | `+0.00000` (`0W/0L`) |
| **`TIMS Bench plant standards` (`17`, `noref` & `twins`)** | `17` | **`0.0`** | `0 / 0 / 0` | **`+0.00000` (`0W`)** | `+0.00000` | `+0.00000` (`0W/0L`) | `+0.00000` (`0W/0L`) |
| `Public NP` `source_studies` (`noref` / `twins`) | `833` | `0.7 / 0.6` | `3/8/0` / `2/7/0` | `+0.00370` / `+0.00300` | `+0.00411` / `+0.00347` | `-0.00276` / `-0.00096` | `-0.00154` / `-0.00128` |
| `NP04` `20×400` distinct (`noref` / `twins`) | `8,000` | `4.8 / 4.6` | `39/57/0` / `22/70/0` | `+0.00354` / `+0.00426` | `+0.00410` / `+0.00481` | `-0.00188` / `-0.00013` | `-0.00068` / `-0.00025` |
| `NP04` `20×400` mixed `20% twins / 80% noref` | `8,000` | `4.8` | `36 / 59 / 0` | `+0.00381` (`95W`) | `+0.00461` | **`-0.00138`** (`35W/32L`) | **`-0.00055`** (`27W/15L`) |
| `dev_0_4` `20×400` distinct (`noref` / `twins`) | `8,000` | `3.8 / 4.0` | `41/35/0` / `40/40/0` | `+0.00279` / `+0.00302` | `+0.00373` / `+0.00390` | `-0.00068` / `-0.00027` | `-0.00182` / `-0.00159` |

Even on zero-duplicate `NP04` batches where isomer collisions are slightly denser (`4.8/board`), blind resolution is strictly negative (`-0.00013` to `-0.00276`) because ownership scoring errs on `~35–45%` of colliding pairs while MRR penalizes wrong Rank-1 demotions (`-0.96`) nearly twice as heavily as Rank-2 rescues (`+0.50`).

---

## 5. Why It Failed & Archival Artifacts

1. **High existing precision on `0.501 + w22b + w20c`:** Our neural + guarded library stack leaves `0` Rank-1 collisions on `Enveda natural products` (`168`), `TIMS Bench plant standards` (`17`), and public `test.parquet` (`400`), and only `3.70` distinct-molecule Rank-1 collisions per 400-molecule `boardsim_ac` board (`+0.00040` oracle ceiling).
2. **Severe MRR downside asymmetry:** Demoting a true Rank-1 owner costs `-0.96` MRR (`-0.50` even with a 1-slot swap) vs `+0.50` for a Rank-2 rescue (and `+0.17` for Rank-3->2), turning even `>55%` pair-selection accuracy net negative.
3. **Unprotectable Class 2A/2B stereoisomer hazard:** Under the competition's stereo-free `inchikey14` metric, any `1.5%–5%` stereoisomer/duplicate rate in Class 2A/2B (`lib_sim == 0.0`) cannot be shielded by a library threshold `tau_own`, turning batch-uniqueness demotion negative (`Enveda -0.00402` on canonical `boardsim_ac`).

**Artifacts & reproducibility (`0.0 CU`):**
- [`diag_collisions.py`](diag_collisions.py) -> [`diag_collisions.json`](diag_collisions.json) — Exact parity verification, ground-truth duplicate audit, collision counts, and theoretical oracle headroom.
- [`eval_uniqueness_killgate.py`](eval_uniqueness_killgate.py) -> [`eval_uniqueness_killgate.json`](eval_uniqueness_killgate.json) — 263-config 4-family sweep, strict nested 5-fold OOF (`10,000` bootstrap reps), `0%`/`1.5%`/`2%`/`5%` duplicate stress tests, and `dev04_cube` cross-dataset check.
- [`summary.json`](summary.json) — Schema-validated `experiment_summary/v1` record (`verdict: "DROP"`).
- Dead-end entry recorded in [`../../docs/graveyard.jsonl`](../../docs/graveyard.jsonl) (`w25b-batch-uniqueness-13dec`).
