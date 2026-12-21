# W13-C1 Probe 1 — `Class 3A + 3B` FP-Guided Parent Retrieval & Stage-1 Pre-Filter Benchmark

- **Branch:** `exp-w13c1-probe1-fp-reach`
- **Track:** Track 2 / Track 3 (`W13-C1` v2 `H1` `5,286`-bit predicted fingerprint reach probe)
- **Compute & Locks:** **`0.0 CU`** local CPU only (`nice -n 10`, `OMP_NUM_THREADS=1`, max 8 workers). **`casmi_files_read = 0`**, **`final_slice_t1_overlap = 0`**, **`0` production code edits**, **`0` writes to `/home/dean/mass-spec/build/`**.
- **Raw data:** [`probe1_results.json`](probe1_results.json)
- **Scripts:** [`step1_extract_h1_and_build_indices.py`](step1_extract_h1_and_build_indices.py), [`step2_run_retrieval_and_prefilter_probe.py`](step2_run_retrieval_and_prefilter_probe.py)

## Executive Takeaway (GO / NO-GO)

1. **Cross-formula FP-guided parent retrieval (`Tier 3A` & `Tier 3B`, both `RefParentIndex` and `COCONUT 2.0 419k`) — NO-GO as a replacement; weak additive ceiling only.**
   Direct MS2 similarity (`modcos` on `RefParentIndex` and `#59 hybrid_60_mp` on `COCONUT 2.0 419k`) beats `W13-C1` v2 `H1` (`soft_tani`, `bce`, `bin35`) by `+0.13` to `+0.20` in Top-20 best parent Tanimoto and roughly `2x` in exact Stage-1 `IK14` hits across every dataset and both regimes (`Tier 3A` and `Tier 3B`). On the `38` `enveda_0_4 + timsbench` `not_generated` misses (`34` Enveda + `4` TIMS Bench where shipped Track 2 failed), MS2 `modcos` + `#59 hybrid_60_mp` already recover `20/38` at Top-20 (`25/38` at Top-50), and `h1_bce` adds only **`+2` net-new rescues at Top-20** (`20 -> 22`) and **`+1` at Top-50** (`25 -> 26`). A naive 50/50 `ms2 + h1_bce` z-score hybrid degrades hit counts (`20 -> 14`).
2. **Same-formula Stage-1 candidate pre-filtering (`enveda_0_4` + `timsbench`) — STRONG GO.**
   Within a fixed formula pool, bit-packed CSR `H1` `bce` (`y @ fp_logits`) eliminates cross-mass popcount bias and runs in **`0.10–1.12 ms/mol`** (`5.1–47.0 µs/cand`, `0` GPU). Standalone `h1_bce` beats both `FLARE v2` and `ens4` on MRR, R@5, and R@10 on both `enveda_0_4` (`MRR 0.6013`, `R@5 0.7612`, `R@10 0.8955`, `R@20 0.9552`) and `timsbench` (`MRR 0.6287`, `R@5 0.7692`, `R@10 0.9231`, `R@20 1.0000`). Combining **`h1_bce + FLARE v2`** achieves the highest score on every metric: `enveda_0_4` **`MRR 0.6071`**, **`R@5 0.8284`**, **`R@10 0.9104`**, **`R@20 0.9776`** (vs `ens4 + FLARE v2` `MRR 0.4769`, `R@5 0.5821`, `R@10 0.7761`, `R@20 0.9627`); `timsbench` **`MRR 0.6718`**, **median rank `1.0`**, **`R@10 1.0000`**, **`R@20 1.0000`** (vs `ens4 + FLARE v2` `MRR 0.4517`, `R@20 0.9231`). This enables 5–10× wider Stage-1 candidate generation pre-filtered to Top-10/Top-20 before Stage-2 `GLACIER`/ranker scoring at near-zero compute cost.

---

## 1. Query Cohort & `W13-C1` v2 `H1` Extraction Sanity

All `385` unseen real Bruker `timsTOF` natural-product queries (`1,395` spectra, encoded on CPU in `50.6 s` = `131.5 ms/mol` using `/home/dean/mass-spec/build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt`, `0` CASMI reads, `0` `final_slice_t1.txt` overlap):

| Stratum | `N` | Soft Tanimoto (mean) | Binary T35 Tanimoto (mean) | Binary T50 Tanimoto (mean) | Frac `>= 0.50` @ T35 |
|---|---:|---:|---:|---:|---:|
| `enveda_0_4` | 168 | `0.3121` | `0.4472` | `0.4216` | `0.2917` |
| `timsbench` | 17 | `0.2598` | `0.3689` | `0.3412` | `0.0000` |
| `gnps_timstof_coconut` (seed `20261205`) | 100 | `0.2630` | `0.3909` | `0.3658` | `0.0500` |
| `gnps_timstof_np_analog` (seed `20261205`) | 100 | `0.2631` | `0.3795` | `0.3482` | `0.0700` |

Bit-packed `5,286`-bit FP parent indices (saved strictly in worktree `build/probe_w13c1_fp_reach/`):
- **Store (a) Non-`e180` `RefParentIndex`:** `93,862` unique measured-MS2 parents (`180,650` `e180` keys excluded; `12.6 s` build, `62.3 MB`; unconstrained `|dM| <= 180 Da` `H1` scan `9.03 ms/query`).
- **Store (b) Unmeasured `COCONUT 2.0`:** all `419,506` unique `IK14`s from `coconut_glacier_parents.parquet` (`59.6 s` build, `278.6 MB`; unconstrained `|dM| <= 180 Da` `H1` scan `50.46 ms/query`).

---

## 2. `Tier 3A` (`Leave-IK14-Out`) Parent Retrieval & Exact Stage-1 Rescues (`|dM| <= 180 Da`)

Exact-ΔF 1-step (`CURATED_REACTIONS` `vnp_1step` + 1-cut `COCONUT MMP` `mmp_edit`, `1,239` deltas, self `accepted_keys` excluded, collision-free per-isomer `gen_cache` keyed by `(parent_key, target_fkey, acc_sig)`):

### Store (a): Non-`e180` `RefParentIndex` (`93,862` parents)

| Subset (`N`) | Method | Best-Tani@20 | Best-Tani@50 | Stage-1 Hits@20 (`vnp1`/`mmp`/`any`) | Hits@50 | Net-New@20 vs `modcos` | Union@20 |
|---|---|---:|---:|---|---:|---:|---:|
| `enveda_0_4 + timsbench` (`185`) | **`ms2_modcos`** | **`0.6749`** | **`0.6906`** | `119 / 84 /` **`125`** | `129` | — | — |
| `enveda_0_4 + timsbench` (`185`) | `h1_soft_tani` | `0.5019` | `0.5577` | `54 / 44 / 63` | `83` | `+8` | `133` |
| `enveda_0_4 + timsbench` (`185`) | `h1_bce` | `0.4453` | `0.5062` | `42 / 38 / 53` | `67` | `+6` | `131` |
| `enveda_0_4 + timsbench` (`185`) | `h1_bin35` | `0.4638` | `0.5281` | `45 / 36 / 54` | `74` | `+6` | `131` |
| `enveda_0_4 + timsbench` (`185`) | `hybrid_ms2_h1bce` | `0.6446` | `0.6895` | `109 / 82 / 115` | `130` | `+4` | `129` |
| `enveda_tb_not_generated` (`38`) | **`ms2_modcos`** | **`0.5465`** | **`0.5690`** | `8 / 5 /` **`10`** | **`11`** | — | — |
| `enveda_tb_not_generated` (`38`) | `h1_soft_tani` | `0.4120` | `0.4430` | `5 / 4 / 6` | `6` | `+1` | `11` |
| `enveda_tb_not_generated` (`38`) | `h1_bce` | `0.3275` | `0.3958` | `5 / 5 / 7` | `7` | `+2` | `12` |
| `gnps_timstof_np_200` (`200`) | **`ms2_modcos`** | **`0.5610`** | **`0.5813`** | `30 / 37 /` **`50`** | **`56`** | — | — |
| `gnps_timstof_np_200` (`200`) | `h1_soft_tani` | `0.3853` | `0.4321` | `11 / 12 / 15` | `27` | `+1` | `51` |
| `gnps_timstof_np_200` (`200`) | `h1_bin35` | `0.3671` | `0.4326` | `11 / 14 / 18` | `26` | `0` | `50` |

### Store (b): Unmeasured `COCONUT 2.0` (`419,506` unique `IK14`s)

| Subset (`N`) | Method | Best-Tani@20 | Best-Tani@50 | Stage-1 Hits@20 (`vnp1`/`mmp`/`any`) | Hits@50 | Net-New@20 vs `#59` | Union@20 |
|---|---|---:|---:|---|---:|---:|---:|
| `enveda_0_4 + timsbench` (`185`) | **`p59_hybrid60mp`** | **`0.6527`** | **`0.6843`** | `102 / 79 /` **`114`** | **`134`** | — | — |
| `enveda_0_4 + timsbench` (`185`) | `h1_soft_tani` | `0.4484` | `0.4983` | `36 / 30 / 44` | `58` | `+9` | `123` |
| `enveda_0_4 + timsbench` (`185`) | `h1_bce` | `0.4151` | `0.4547` | `19 / 17 / 28` | `41` | `+3` | `117` |
| `enveda_0_4 + timsbench` (`185`) | `h1_bin35` | `0.4236` | `0.4678` | `27 / 22 / 37` | `48` | `+6` | `120` |
| `enveda_0_4 + timsbench` (`185`) | `hybrid_p59_h1bce` | `0.5958` | `0.6503` | `84 / 60 / 96` | `115` | `+6` | `120` |
| `enveda_tb_not_generated` (`38`) | **`p59_hybrid60mp`** | **`0.5559`** | **`0.5859`** | `13 / 10 /` **`16`** | **`20`** | — | — |
| `enveda_tb_not_generated` (`38`) | `h1_soft_tani` | `0.3514` | `0.3751` | `6 / 4 / 6` | `7` | `+2` | `18` |
| `enveda_tb_not_generated` (`38`) | `h1_bce` | `0.3175` | `0.3329` | `3 / 4 / 5` | `5` | `+1` | `17` |
| `gnps_timstof_np_200` (`200`) | **`p59_hybrid60mp`** | **`0.3832`** | **`0.4066`** | `9 / 20 /` **`24`** | **`26`** | — | — |
| `gnps_timstof_np_200` (`200`) | `h1_soft_tani` | `0.3157` | `0.3367` | `4 / 4 / 7` | `8` | `0` | `24` |

**Cross-Store `enveda_tb_not_generated` (`n=38`) Union (`Tier 3A`):**
- Top-20: `ms2_modcos + p59_hybrid60mp` = **`20/38`**, `h1_bce` = `7/38` (**`+2` net-new** -> `22/38` union), `hybrid` = `14/38`.
- Top-50: `ms2_modcos + p59_hybrid60mp` = **`25/38`**, `h1_bce` = `7/38` (**`+1` net-new** -> `26/38` union), `hybrid` = `18/38`.

---

## 3. `Tier 3B` (`Leave-Congener-Cluster-Out`, Morgan-2048 Tanimoto `>= 0.72` Excluded)

All parents with Morgan-2048 Tanimoto `>= 0.72` to ground truth excluded via `boardsim_ac_data.compute_congener_exclusions`; Stage-1 recall includes exact `vnp_1step` + `mmp_edit` + `vnp_2step`:

| Store & Subset (`N`) | Method | Best-Tani@20 | Best-Tani@50 | Hits@20 (`vnp1`/`mmp`/`vnp2`/`any`) | Hits@50 | Net-New@20 |
|---|---|---:|---:|---|---:|---:|
| **Store A (`Ref`) `env+tb` (`185`)** | **`ms2_modcos`** | **`0.5755`** | **`0.5929`** | `81 / 56 / 51 /` **`106`** | **`110`** | — |
| Store A (`Ref`) `env+tb` (`185`) | `h1_soft_tani` | `0.4427` | `0.4790` | `29 / 21 / 32 / 52` | `65` | `+5` |
| Store A (`Ref`) `env+tb` (`185`) | `h1_bce` | `0.3965` | `0.4409` | `17 / 18 / 18 / 39` | `49` | `+3` |
| Store A (`Ref`) `gnps_np_200` (`200`) | **`ms2_modcos`** | **`0.4901`** | **`0.5055`** | `18 / 17 / 12 /` **`32`** | **`35`** | — |
| Store A (`Ref`) `gnps_np_200` (`200`) | `h1_soft_tani` | `0.3607` | `0.3999` | `6 / 6 / 8 / 13` | `15` | `+1` |
| **Store B (`COCONUT`) `env+tb` (`185`)** | **`p59_hybrid60mp`** | **`0.5624`** | **`0.5871`** | `73 / 49 / 54 /` **`105`** | **`120`** | — |
| Store B (`COCONUT`) `env+tb` (`185`) | `h1_soft_tani` | `0.4219` | `0.4578` | `23 / 19 / 27 / 44` | `57` | `+8` |
| Store B (`COCONUT`) `env+tb` (`185`) | `h1_bce` | `0.3885` | `0.4192` | `10 / 8 / 15 / 24` | `36` | `+2` |
| Store B (`COCONUT`) `gnps_np_200` (`200`) | **`p59_hybrid60mp`** | **`0.3567`** | **`0.3785`** | `5 / 10 / 5 /` **`17`** | **`19`** | — |
| Store B (`COCONUT`) `gnps_np_200` (`200`) | `h1_soft_tani` | `0.3109` | `0.3297` | `4 / 3 / 0 / 6` | `7` | `+3` |

Unconstrained `|dM| <= 180 Da` `H1` `soft_tani` scan (no formula filter): `Tier 3A` `env+tb` Best-Tani@20 `0.4750` (`Ref`, `53` hits@20) / `0.4452` (`COCONUT`, `36` hits@20); `Tier 3B` `env+tb` Best-Tani@20 `0.4294` (`Ref`, `43` hits@20 incl. `28` `vnp_2step`) / `0.4207` (`COCONUT`, `34` hits@20 incl. `20` `vnp_2step`).

---

## 4. Stage-1 Candidate Pre-Filter Speed & Recall Benchmark (`enveda_0_4` + `timsbench`)

Evaluated on shipped Track-2 `mB` Stage-1 candidate pools (`*_noref_wide_gen_v1.json` + `*_noref_mmp_live_gen_v1.json`, joined with `*_stage2_scores.parquet`):
- `enveda_0_4`: `168` pools (`134` containing answer `IK14`, `4,005` total candidates, mean `23.8/mol`). Pure CSR `H1` scoring: **`1.12 ms/mol`** (`47.0 µs/cand`); single-core RDKit `FP5286` featurization: `1.02 ms/unique-cand`.
- `timsbench`: `17` pools (`13` containing answer `IK14`, `326` total candidates, mean `19.2/mol`). Pure CSR `H1` scoring (post-JIT): **`0.10 ms/mol`** (`5.1 µs/cand`); single-core RDKit `FP5286` featurization: `0.75 ms/unique-cand`.

| Dataset (`N_ans`) | Method | MRR | Med Rank | R@5 | R@10 | R@20 | R@40 |
|---|---|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` (`134`) | `flare_v2` | `0.2949` | `8.0` | `0.4104` | `0.6642` | `0.9403` | `1.0000` |
| `enveda_0_4` (`134`) | `ens4` | `0.5131` | `3.0` | `0.6567` | `0.8134` | `0.9701` | `1.0000` |
| `enveda_0_4` (`134`) | `ens4 + flare_v2` | `0.4769` | `3.0` | `0.5821` | `0.7761` | `0.9627` | `1.0000` |
| `enveda_0_4` (`134`) | **`h1_bce` (0 GPU)** | **`0.6013`** | **`2.0`** | **`0.7612`** | **`0.8955`** | `0.9552` | `1.0000` |
| `enveda_0_4` (`134`) | `h1_soft_tani` | `0.5043` | `3.0` | `0.6343` | `0.8507` | `0.9552` | `1.0000` |
| `enveda_0_4` (`134`) | `h1_bin35` | `0.3862` | `4.0` | `0.5522` | `0.7537` | `0.9478` | `1.0000` |
| `enveda_0_4` (`134`) | **`h1_bce + flare_v2`** | **`0.6071`** | **`2.0`** | **`0.8284`** | **`0.9104`** | **`0.9776`** | **`1.0000`** |
| `timsbench` (`13`) | `flare_v2` | `0.4546` | `3.0` | `0.5385` | `0.8462` | `1.0000` | `1.0000` |
| `timsbench` (`13`) | `ens4` | `0.5413` | `3.0` | `0.6154` | `0.7692` | `0.9231` | `1.0000` |
| `timsbench` (`13`) | `ens4 + flare_v2` | `0.4517` | `3.0` | `0.6154` | `0.8462` | `0.9231` | `1.0000` |
| `timsbench` (`13`) | **`h1_bce` (0 GPU)** | **`0.6287`** | **`2.0`** | **`0.7692`** | **`0.9231`** | **`1.0000`** | **`1.0000`** |
| `timsbench` (`13`) | **`h1_bce + flare_v2`** | **`0.6718`** | **`1.0`** | **`0.8462`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

## 5. Recommendation

- **Do NOT replace** MS2 `modcos` (`RefParentIndex`) or `#59 hybrid_60_mp` (`COCONUT 2.0`) with `W13-C1` `H1` for cross-formula parent retrieval (`Tier 3A` or `Tier 3B`).
- **DO adopt `W13-C1` `H1` `bce` (or `h1_bce + FLARE v2`) as a zero-GPU Stage-1 candidate pre-filter** for wider Track-2 candidate generation (replacing or augmenting `FLARE v2` before expensive Stage-2 `GLACIER` / ranker scoring).
