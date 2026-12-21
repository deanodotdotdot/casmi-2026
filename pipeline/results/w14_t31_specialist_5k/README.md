# Wave 14-4 Task Card T31: 5,000-Molecule Leak-Free COCONUT Corpus & Specialist v3 Scale-Up

- **Branch:** `exp-w14-t31-specialist-5k`
- **Track:** `track2`
- **Verdict:** **`DROP`** (determined strictly by the `boardsim_ac dev_2_3` gate; no `judge.py` record was generated because `dev_2_3` failed to beat `T15`). Expanding `T15` (`180` trees) with `4,227` leak-free COCONUT episodes (`+641` LAO pos, `+325` Class 3B pos) at matched `hgbr_max_iter = 180` lifted raw `dev04_minus_sealed` 5-fold OOF `C3B` AP (peaking at `+0.00435` Arm A / `+0.00591` Arm B at `ew=0.25`), but did **not** beat `T15` end-to-end on `boardsim_ac dev_2_3` at any `external_weight in {0.10, 0.25, 0.50, 1.00}`: best Arm A (`ew=0.50`) `-0.000139 [-0.000425, +0.000269]` default / `-0.000133` M6, best Arm B (`ew=0.10`) `-0.000322 [-0.001036, +0.000887]` default / `-0.000341` M6. Stopped cleanly with `0` `sealed_1_3` reads and `0` further GPU spend.
- **Compute & Safety:**
  - **Own Colab `1× L4` compute:** `2,762.1s` wall time (**`~2.095 CU`** at `2.73 CU/hr`) across 2 segments:
    - Segment 1 (`t31-coco5k-l4-seg1`, `660.5s` / `0.501 CU` own L4, account delta `2.31 CU`): hit the default `30s` remote reassembly timeout on the `405 MB` `ranker_v2_v2_A_best_ema.pt` upload and cleanly released the VM. Between segment 1 and segment 2, we raised `reassembly_remote_timeout=180s` / `reassembly_local_timeout=210s` in `colab_score_5k_coconut.py`.
    - Segment 2 (`t31-coco5k-l4-r2-seg1`, `2,101.6s` / `1.594 CU` own L4, account delta `8.59 CU`): uploaded all 8 checkpoints cleanly and completed + SHA-verified `4/10` shards (`54,427` pairs / `2,000` molecules).
    - Total account-wide balance delta across both windows was **`10.90 CU`** (`1207.75 -> 1196.85`, reflecting concurrent swarm `A100` + `L4` sessions on the shared account), so the conservative `max(spent_cu, elapsed_s*rate/3600) <= 6.5 CU` cap prevented launching segment 3; all T31 VMs were verified stopped via `colab sessions`.
  - **Zero leakage:** `casmi_files_read == 0`, `sealed_1_3_evaluated == false`, `0` overlaps against all `15,330` banned keys (`579` `final_slice_t1` protected keys via `identity.load_protected()`, `6,489` frozen excludes, `12,007` `dev04` dual keys) on BOTH `IK14` and RDKit `competition_key`, and `0` `T >= 0.72` Morgan-2048 congener overlaps against all `3,148` `dev04` SMILES (`max_tanimoto_to_dev04 = 0.71875 < 0.72`).
  - **Pure-NumPy parity:** Both exported non-sealed JSON bundles (`monotone_logistic.json` + `monotone_hgbr.json`) verified `max |dp| = 0.0 <= 1e-12`, `all_monotone_pos_ge_zero = True`, `hgbr_monotonic_cst_verified = True`, zero `.joblib`/pickle, default-OFF.

---

## 1. Leak-Free Corpus Selection & Colab `1× L4` Stage-2 Scoring (`4/10` Shards)

1. **5,000-Molecule Leak-Free COCONUT Corpus (`selected_5k_manifest.json`):**
   - Sampled from `build/w13_unified_timstof_pack/` (`443,419` COCONUT mols -> `17,529` with qualifying real spectra -> rejected `557` `dev04` `T >= 0.72` congeners + `11` non-simulable -> `5,000` clean molecules, `323` real `timsTOF`, `3,991` pos / `1,009` neg; core CSV SHA-256 `6cd9f30d9e0acfbc33cc2adb79214f7be58104810168fcfa8499360ae6dfe0fc`).
   - Local `0-CU` Reach Stage-1 pools (`RefParentIndex` `79,560` non-banned/non-e180 parents, 1-step + 2-step VNP): `lao` `1,662 / 5,000` truth hits (`33.24%`), `cluster_out_072` `872 / 5,000` truth hits (`17.44%`), `135,195` unique Stage-2 pairs (`115,472` unique SMILES) across `10` deterministic shards (`500` mols/shard).
2. **Colab `1× L4` Stage-2 Scoring (`4/10` Shards Completed & SHA-Verified):**
   - `shard_0000..0003`: **`54,427` scored rows** across **`2,000` leak-free COCONUT molecules** (`0` non-finite in `cos_ens4`/`flare_v1`/`flare_v2`, `761` expected non-finite `glacier_v2` on unsupported adducts/ion modes), scoring at `~275s` / shard (`~49 pairs/s` pure compute).
   - Built **`4,227` external training episodes** (`65,613` candidate rows, `+966` positive hits): `lao` `1,493` episodes (`641` pos), `cluster_out_072` `1,310` episodes (`325` pos), `class2b_masked_indb` `1,424` episodes (`0` pos).

---

## 2. Unconfounded Paired Benchmark vs `T15` (`hgbr_max_iter = 180`, `boardsim_ac dev_2_3`, `470` Clusters)

Trained strictly 5-fold cluster-disjoint OOF on `dev04_minus_sealed` (`12,639` episodes, `420` `sealed_1_3` clusters excluded) augmented with the `4,227` leak-free COCONUT episodes at matched `hgbr_max_iter = 180` across `external_weight in {0.10, 0.25, 0.50, 1.00}`, evaluated head-to-head against `T15` (`180` trees, `Arm A` & `Arm B`) on `boardsim_ac dev_2_3` (`t31_scaleup_report.json`):

| Arm & `external_weight` | `C3B` OOF AP (`Δ` vs T15) | `LAO` OOF AP | `dev_2_3` Default `ΔMRR` vs `T15` [95% CI] | `dev_2_3` M6 `ΔMRR` vs `T15` [95% CI] | `Class 3B` vs `T15` | `Class 3A` vs `T15` | `H_top1` |
|---|---:|---:|---|---|---|---|---:|
| `T15` Arm A (`ew=0.0`, 180 trees) | `0.52784` (`—`) | `0.57315` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.00000` |
| Arm A `ew=0.10` | `0.52970` (`+0.00186`) | `0.57437` | `-0.000188 [-0.000379, +0.000000]` | `-0.000180 [-0.000386, +0.000000]` | `+0.000000` | `-0.000815` | `0.00000` |
| Arm A `ew=0.25` | `0.53219` (`+0.00435`) | `0.57460` | `-0.000192 [-0.000380, +0.000000]` | `-0.000182 [-0.000390, +0.000000]` | `+0.000000` | `-0.000815` | `0.00000` |
| Arm A `ew=0.50` **(best)** | `0.52916` (`+0.00132`) | `0.57151` | `-0.000139 [-0.000425, +0.000269]` | `-0.000133 [-0.000431, +0.000210]` | `-0.000917` | `+0.000000` | `0.00000` |
| Arm A `ew=1.00` | `0.52743` (`-0.00041`) | `0.56969` | `-0.000240 [-0.000506, +0.000165]` | `-0.000228 [-0.000532, +0.000166]` | `-0.001333` | `-0.000155` | `0.00000` |
| `T15` Arm B (`ew=0.0`, 180 trees) | `0.52060` (`—`) | `0.57085` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `-0.00040` |
| Arm B `ew=0.10` **(best)** | `0.52354` (`+0.00294`) | `0.57144` | `-0.000322 [-0.001036, +0.000887]` | `-0.000341 [-0.001073, +0.000692]` | `+0.000839` | `-0.001738` | `-0.00040` |
| Arm B `ew=0.25` | `0.52651` (`+0.00591`) | `0.57227` | `-0.000376 [-0.000930, +0.000666]` | `-0.000379 [-0.000970, +0.000493]` | `+0.000542` | `-0.001621` | `-0.00040` |
| Arm B `ew=0.50` | `0.52353` (`+0.00293`) | `0.56892` | `-0.000515 [-0.001190, +0.000656]` | `-0.000515 [-0.001220, +0.000490]` | `+0.000264` | `-0.002074` | `-0.00040` |
| Arm B `ew=1.00` | `0.52350` (`+0.00290`) | `0.56773` | `-0.001034 [-0.001844, +0.000097]` | `-0.001004 [-0.001860, +0.000082]` | `-0.002764` | `-0.002255` | `-0.00040` |

- **Root Cause:** Although adding `4,227` leak-free COCONUT episodes (`+966` positive hits) improves out-of-fold ranking discrimination (`C3B` AP peaks at `+0.00435` Arm A / `+0.00591` Arm B at `ew=0.25`), the external episodes come from predominantly non-timsTOF (`~94%` QTOF) spectra scored with simple per-molecule z-summed neural channels without `dev04`'s exact `combiner_v2` weights, `formula_llr`, `mmp`/`regio`/`p59` provenance flags, or `W13-C1` known-shortlist context. This feature-distribution shift slightly miscalibrates probability thresholds against `T15`'s fixed tier gates, yielding net `-0.000139` (Arm A, `ew=0.50`) and `-0.000322` (Arm B, `ew=0.10`) on `boardsim_ac dev_2_3`. Because `dev_2_3` did not beat `T15`, we stopped cleanly with `0` `sealed_1_3` reads, no `judge.py` run, and `0` further GPU spend on shards 4–9.

---

## 3. Proposed `pipeline/docs/graveyard.jsonl` Entry (for Integrator)

```json
{"id": "w14-t31-specialist-5k-coconut-06dec", "date": "2026-12-06", "track": "track2", "idea": "T31 / E02B + #79: Augment T15 LocalIsomerSpecialist v3 (dev04_minus_sealed) with 5,000 leak-free real COCONUT multi-condition Reach episodes scored on Colab 1x L4", "verdict": "DROP", "evidence": "2.095 CU own 1x L4 wall time (10.90 CU account delta incl. concurrent swarm GPUs; 6.5 CU cap stopped launching seg3; 0 CASMI reads, 0 sealed_1_3 reads, 0/15,330 banned-key and 0/3,148 dev04 T>=0.72 congener overlaps). 4/10 SHA-verified shards (54,427 pairs, 2,000 mols -> 4,227 episodes, +641 LAO & +325 C3B pos) at matched hgbr_max_iter=180 lifted dev04_minus_sealed 5-fold OOF C3B AP (peaking +0.00435 Arm A 0.52784->0.53219; +0.00591 Arm B 0.52060->0.52651 at ew=0.25), but failed to beat T15 end-to-end on boardsim_ac dev_2_3 (470 clusters, no judge.py record) across external_weight in {0.10, 0.25, 0.50, 1.00}: best Arm A (ew=0.50) -0.000139 [-0.000425, +0.000269] def / -0.000133 M6 (H_top1=0.0), best Arm B (ew=0.10) -0.000322 [-0.001036, +0.000887] def / -0.000341 M6 (degrading to -0.001034 at ew=1.00). Stopped cleanly without scoring shards 4..9 or reading sealed_1_3.", "why_failed": "External COCONUT episodes (~94% non-timsTOF QTOF spectra) lack dev04's exact combiner_v2 channel calibration, formula_llr, mmp/regio/p59 provenance mix, and W13-C1 shortlist context; mixing them into Specialist v3 improves global ranking AP slightly but shifts probability calibration on dev04 tier gates, causing net -0.000139 to -0.000322 MRR vs T15.", "rule": "Do not augment LocalIsomerSpecialist v3 with external non-timsTOF COCONUT Reach episodes unless they are scored through the exact full production combiner_v2 + formula_llr + all Reach sources + W13-C1 shortlist pipeline so feature and probability calibration match dev04.", "ref": "pipeline/results/w14_t31_specialist_5k/README.md"}
```

---

## Reproducibility

Note: runnable scripts live on branch `exp-w14-t31-specialist-5k`.

```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t31_specialist_5k/prepare_5k_corpus.py --processes 4
.venv/bin/python -I pipeline/results/w14_t31_specialist_5k/colab_score_5k_coconut.py --dry-run
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t31_specialist_5k/run_t31_specialist_v3_scaleup.py --hgbr-max-iter 180 --ext-weights 0.1,0.25,0.5,1.0
.venv/bin/python -m pytest -q pipeline/tests/test_w14_t31_specialist_5k.py pipeline/tests/test_repo_invariants.py
```
