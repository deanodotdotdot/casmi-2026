# PG-03: Frozen-Backbone Fingerprint Ceiling & Same-Formula Bit-Collision Probe (`0 CU`)

- **Branch:** `exp-pg03-frozen-fp-ceiling`
- **Track:** `track3` (CPU-only `0 CU` pre-gate diagnostic pairing with `W13-B` `MS-BART` Stage-1 conditioning and `W13-C1` Head-1 bit-target selection)
- **Constraints honored:** `0` GPU compute units (`100%` local CPU `bfloat16` under `nice -n 10`, `OMP_NUM_THREADS=1`), `0` CASMI file reads (`casmi_files_read = 0`), `0` `IK14` leaks, `0` non-empty Bemis-Murcko scaffold leaks against `dev04`, `strip_stereo = False` untouched on all shipped encoders, zero edits outside owned paths (`pipeline/results/pregate_pg03_fp_ceiling/`, `pipeline/tests/test_pg03_fp_ceiling.py`).

## Executive Summary & Gate Recommendations

1. **For `W13-B` (`MS-BART` Stage-1 Fingerprint Conditioning):**
   - A leak-free (`IK14` + Murcko-scaffold-disjoint) `0-CU` calibrated probe (`bce_blend_linear_mlp`) over frozen shipped `ens4 + FLARE v2` embeddings (`4,352`-d) achieves **`0.5845` binary Tanimoto** (`tau = 0.35`, `0.5645` at `tau = 0.50`, `76.8% >= 0.50`, **`0.4249` continuous soft Tanimoto**, **`0.7805` micro PR-AUC**, **`ECE = 0.00095`**) on unseen `enveda_0_4` (`N = 168`).
   - However, on **`enveda_0_4_condB_missed`** (`N = 33`, the Enveda natural products missed by Reach v2 Condition B — `MS-BART`'s exact target population), real achieved fingerprint quality drops by **`-0.0824` binary Tanimoto** to **`0.5021` binary Tanimoto** (`0.4764` at `tau = 0.50`, `45.5% >= 0.50`, **`0.3599` soft Tanimoto**, `0.6847` micro PR-AUC, `ECE = 0.00243`), and on `timsbench` (`N = 17`) to **`0.4685` binary Tanimoto** (`0.3352` soft Tanimoto).
   - **Actionable Gate:** Evaluate `W13-B` `MS-BART` directly on the exported real `0-CU` `dev04_fp_posteriors.npz` (and match synthetic noise sweeps down to binary Tanimoto **`0.47–0.50`** / soft Tanimoto **`0.34–0.36`** rather than assuming `>= 0.60`). Because the posteriors are tightly calibrated (`ECE = 0.00095` on `enveda_0_4`, `89.1` predicted vs `91.1` true active bits), `MS-BART` can consume continuous calibrated probabilities directly rather than hard-thresholded bits.
2. **For `W13-C1` Head-1 (Fingerprint Target Width: `4,262` vs `5,286` vs `6,144` Bits):**
   - Across `198,226` unique stereo-free `dev04` same-formula constitutional isomers, the standard **`4,262`-bit target** (`Morgan-4096 r=2 + MACCS-166`) suffers **`2.28%`** exact bit-collisions (`101/4,422`) on `all_dev04` answer-vs-competitor pairs with `Tanimoto >= 0.70` (**`3.07%`** on `np_cho`, **`5.16%`** on shortlist top-25 all-pairs, and **`17.47%–22.32%`** on `Tanimoto >= 0.85` ultra-close regioisomers).
   - Adding **`Morgan-1024 (r=3)` alone (`4,262 -> 5,286` bits)** eliminates **`80.2%`** of all exact collisions (`101 -> 20`, `2.28% -> 0.45%`), **`100.0%`** of `enveda_0_4` exact and `Hamming <= 2` collisions (`4 -> 0`, `7 -> 0`), **`88.5%`** of `np_cho` exact collisions (`52 -> 6`), and increases median Hamming separation on `Tanimoto >= 0.70` by **`2.8×`** (`16 -> 45` bits).
   - Adding `TopologicalTorsion-512` (`5,286 -> 5,798`) resolves **`0`** additional exact or `Hamming <= 2` collisions, and adding `346` explicit ring/functional-group/heteroatom-distance count bits (`5,798 -> 6,144`) resolves only **`1`** additional exact collision (`20 -> 19` on `gnps_0_4`, `0` on `np_0_4` and `enveda_0_4`).
   - **Actionable Gate:** **Upgrade `W13-C1` Head-1 from `4,262` bits to `5,286` bits (`Morgan-4096 r=2 + MACCS-166 + Morgan-1024 r=3`)**. This captures `98.8%` of the collision reduction of `6,144` bits (`100%` on Enveda and `np_0_4`) at `+24%` head width instead of `+44%`.
   - On `dev04_cube` same-formula candidate ranking (zero priors), Platt-calibrated Bernoulli log-likelihood (`y · logit(p)`) from the frozen `0-CU` probe beats standalone `FLARE v2` on `enveda_0_4` (`Top-1 0.2349` vs `0.1747`, `MRR@25 0.3718` vs `0.3547`) but trails direct contrastive `ens4` (`0.2831 / 0.4667`; `np_0_4 0.2860` vs `0.4112`), confirming `W13-C1` Head-1 should be trained jointly inside the new subformula/Graphormer backbone rather than as a frozen post-encoder head.

---

## 1. Leak-Free Frozen Embedding & Probe Protocol

- **Shipped frozen encoders (`strip_stereo = False` untouched):**
  - `ens4`: `ranker_v2_v2_A_best_ema.pt`, `ranker_v2_v2_B_best_ema.pt`, `sim67.pt`, `final30B.pt` (`4 × 1,024 = 4,096` dims, L2-normalized per checkpoint).
  - `FLARE v2`: `flare_v2_ema.pt` (`global_vec` `128`-d + `peak_weights`-weighted mean of `peak_tokens` `128`-d = `256` dims).
  - Total frozen spectrum representation: `4,352` dims.
- **Training slice (`25,000` unique `IK14`s from `w13_unified_timstof_pack/real_spectra.parquet`):**
  - Strictly excludes all `15,330` keys from `collect_banned_keys()` (`final_slice_t1.txt`, `exclude_keys.txt`, `exclude_alias_keys.txt`, and all `dev04` truth keys) AND excludes `6,912` candidate `IK14`s sharing any non-empty Bemis-Murcko scaffold with `dev04` (`1,439` unique `dev04` scaffolds).
  - Composition: `13,701` `in_coconut`, `7,853` `is_cho`, `17,852` `real_combined_other`, `6,681` `real_combined_e180`, `253` `real_metasci_timstof`, `214` `real_timsbench_iimn` (`13,742` unique non-empty Murcko scaffolds + `1,003` acyclic molecules).
  - 5-fold OOF split grouped by non-empty Murcko scaffold (acyclic grouped by `IK14`): `0` `IK14` overlap and `0` non-empty Murcko-scaffold overlap across folds.
- **Evaluation slice (`dev04` strictly `fold in {'0'..'4'}`, `0` CASMI, `0` `external_check`):**
  - All `3,370` `dev04` molecules (`12,684` spectra from `up_to_16_spectra.parquet`, pooled per molecule with shipped `adduct_weights = formate_equal`).
  - Ground-truth `4,262`-bit targets (`Morgan-4096 r=2 + MACCS-166`) computed with explicit `Chem.RemoveStereochemistry` (verified `0` bit difference against `morgan4096_packed.npy` + `maccs166_packed.npy`).

---

## 2. Probe Comparison (5-Fold OOF & Unseen `dev04`)

Model selection was performed strictly on 5-fold OOF soft Tanimoto (zero `dev04` tuning).

| Probe Model | OOF Soft Tanimoto | OOF Bin Tanimoto (`tau*`) | OOF ECE | `enveda_0_4` Soft Tanimoto | `enveda_0_4` Bin Tanimoto (`tau*`) | `enveda_0_4` Cond-B Missed (`N=33`) Bin Tanimoto | `timsbench` (`N=17`) Soft Tanimoto | `np_cho` (`N=717`) Soft Tanimoto | `np_0_4` (`N=1028`) Soft Tanimoto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ridge_ens4_only` | `0.4078` | `0.5769` (`0.25`) | `0.00364` | `0.3782` | `0.5363` | `0.4731` | `0.2986` | `0.3707` | `0.3613` |
| `ridge_flare_v2_only` | `0.3796` | `0.5444` (`0.25`) | `0.00294` | `0.3426` | `0.4972` | `0.4520` | `0.2620` | `0.3310` | `0.3255` |
| `ridge_ens4_plus_flare_v2` | `0.4067` | `0.5751` (`0.25`) | `0.00351` | `0.3750` | `0.5342` | `0.4749` | `0.2932` | `0.3668` | `0.3578` |
| `bce_linear_ens4_flare` | `0.4412` | `0.5805` (`0.35`) | `0.00021` | `0.3929` | `0.5478` | `0.4802` | `0.3141` | `0.3941` | `0.3798` |
| `bce_mlp_ens4_flare` | `0.4644` | `0.6015` (`0.30`) | `0.00097` | `0.4214` | `0.5906` | `0.5023` | `0.3263` | `0.4116` | `0.3986` |
| **`bce_blend_linear_mlp` (best OOF)** | **`0.4743`** | **`0.6068` (`0.35`)** | **`0.00049`** | **`0.4249`** | **`0.5845`** | **`0.5021`** | **`0.3352`** | **`0.4189`** | **`0.4054`** |

### Detailed `dev04` Metrics for Best Probe (`bce_blend_linear_mlp`, `tau* = 0.35`)

| Slice | `N` | Soft Tanimoto (Mean / Med) | Bin Tanimoto `@0.50` | Bin Tanimoto `@0.35` (Mean / Med / `>=0.50`) | Micro PR-AUC | Macro PR-AUC | ECE (15-bin) | Pred / True Active Bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | `168` | `0.4249` / `0.4065` | `0.5645` | `0.5845` / `0.5611` / `76.8%` | `0.7805` | `0.6778` | `0.00095` | `89.1` / `91.1` |
| `enveda_0_4_condB_missed` | `33` | `0.3599` / `0.3609` | `0.4764` | `0.5021` / `0.4962` / `45.5%` | `0.6847` | `0.8255` | `0.00243` | `98.0` / `107.6` |
| `enveda_0_4_top1_missed` | `44` | `0.4771` / `0.4448` | `0.6283` | `0.6372` / `0.6348` / `84.1%` | `0.8360` | `0.9026` | `0.00167` | `86.4` / `84.5` |
| `timsbench` | `17` | `0.3352` / `0.3242` | `0.4390` | `0.4685` / `0.4649` / `29.4%` | `0.6884` | `0.8735` | `0.00248` | `63.3` / `73.9` |
| `np_cho` | `717` | `0.4189` / `0.4021` | `0.5462` | `0.5634` / `0.5492` / `67.5%` | `0.7740` | `0.3769` | `0.00031` | `81.6` / `82.2` |
| `np_0_4` | `1,028` | `0.4054` / `0.3859` | `0.5304` | `0.5507` / `0.5379` / `64.2%` | `0.7569` | `0.3250` | `0.00051` | `84.0` / `86.1` |
| `gnps_0_4` | `2,341` | `0.3549` / `0.3551` | `0.4524` | `0.4764` / `0.4783` / `40.8%` | `0.6746` | `0.1474` | `0.00301` | `87.9` / `99.6` |
| `all_dev04` | `3,370` | `0.3703` / `0.3631` | `0.4762` | `0.4991` / `0.4933` / `47.9%` | `0.6965` | `0.1586` | `0.00219` | `86.7` / `95.5` |

### Same-Formula Candidate Ranking on `dev04_cube` (Zero Priors)

| Slice | `N` | FP-BCE Dot Top-1 / MRR@25 | FP Soft-Tanimoto Top-1 / MRR@25 | Standalone `ens4` Top-1 / MRR@25 | Standalone `FLARE v2` Top-1 / MRR@25 |
|---|---:|---:|---:|---:|---:|
| `enveda_0_4` | `166` | **`0.2349` / `0.3718`** | `0.1867` / `0.3202` | `0.2831` / `0.4667` | `0.1747` / `0.3547` |
| `timsbench` | `17` | `0.1765` / `0.2628` | `0.1176` / `0.1958` | `0.2353` / `0.3918` | `0.1765` / `0.3448` |
| `np_cho` | `709` | `0.1622` / `0.2732` | `0.1481` / `0.2478` | `0.2539` / `0.3987` | `0.1678` / `0.3186` |
| `np_0_4` | `1,010` | `0.1713` / `0.2860` | `0.1535` / `0.2612` | `0.2614` / `0.4112` | `0.1871` / `0.3418` |
| `gnps_0_4` | `2,124` | `0.1064` / `0.2150` | `0.1224` / `0.2328` | `0.2660` / `0.4110` | `0.2787` / `0.4240` |
| `all_dev04` | `3,135` | `0.1273` / `0.2379` | `0.1324` / `0.2420` | `0.2644` / `0.4111` | `0.2491` / `0.3975` |

---

## 3. Same-Formula Close-Isomer Bit-Collision Audit (`4,262` vs `6,144` Bits)

Evaluated across `198,226` unique stereo-free constitutional structures in `dev04_cube/base_candidates.parquet` (stereoisomers deduplicated by stereo-stripped canonical SMILES so every pair is two distinct constitutional isomers).

| Pair Population & Stratum | `N` Pairs | `4,262` Std Exact (`H=0`) | `4,262` Std `H<=2` | `+r3` (`5,286`) Exact (`H=0`) | `+r3` (`5,286`) `H<=2` | `+r3+Tors` (`5,798`) Exact | `6,144` Aug Exact (`H=0`) | Median Hamming (`4262 -> 5286 -> 6144`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_dev04` Ans vs Comp (`T>=0.50`) | `21,306` | `101` (`0.47%`) | `127` (`0.60%`) | `20` (`0.09%`) | `28` (`0.13%`) | `20` (`0.09%`) | `19` (`0.09%`) | `28 -> 70 -> 88` |
| `all_dev04` Ans vs Comp (`T>=0.70`) | `4,422` | `101` (`2.28%`) | `127` (`2.87%`) | `20` (`0.45%`) | `28` (`0.63%`) | `20` (`0.45%`) | `19` (`0.43%`) | `16 -> 45 -> 56` |
| `all_dev04` Ans vs Comp (`T>=0.85`) | `578` | `101` (`17.47%`) | `127` (`21.97%`) | `20` (`3.46%`) | `28` (`4.84%`) | `20` (`3.46%`) | `19` (`3.29%`) | `6 -> 24 -> 27` |
| `enveda_0_4` Ans vs Comp (`T>=0.70`) | `553` | `4` (`0.72%`) | `7` (`1.27%`) | **`0` (`0.00%`)** | **`0` (`0.00%`)** | `0` (`0.00%`) | `0` (`0.00%`) | `17 -> 49 -> 59` |
| `np_0_4` Ans vs Comp (`T>=0.70`) | `2,287` | `58` (`2.54%`) | `74` (`3.24%`) | `6` (`0.26%`) | `9` (`0.39%`) | `6` (`0.26%`) | `6` (`0.26%`) | `15 -> 45 -> 54` |
| `np_cho` Ans vs Comp (`T>=0.70`) | `1,696` | `52` (`3.07%`) | `67` (`3.95%`) | `6` (`0.35%`) | `8` (`0.47%`) | `6` (`0.35%`) | `6` (`0.35%`) | `15 -> 44 -> 52` |
| Shortlist Top-25 All-Pairs (`T>=0.70`) | `10,394` | `536` (`5.16%`) | `770` (`7.41%`) | `104` (`1.00%`) | `184` (`1.77%`) | `104` (`1.00%`) | `103` (`0.99%`) | `15 -> 43 -> 51` |
| Shortlist Top-25 All-Pairs (`T>=0.85`) | `2,401` | `536` (`22.32%`) | `770` (`32.07%`) | `104` (`4.33%`) | `184` (`7.66%`) | `104` (`4.33%`) | `103` (`4.29%`) | `4 -> 19 -> 21` |

---

## 4. Exported Artifacts & Scripts

- **Worktree-local real `0-CU` `dev04` predicted FP posteriors (outside git, ready for `W13-B` `MS-BART`):**
  - Path: `/home/dean/mass-spec-exp-pg03-frozen-fp-ceiling/build/pregate_pg03_fp_ceiling/dev04_fp_posteriors.npz`
  - Shape / dtype: `(3370, 4262)` `float16` (`26,462,402` bytes, `25.24 MiB`)
  - SHA-256: `f275e2211a85b0e541bf720ff0b3b45853e58b24c779e858629ce43d8714b62d`
- **Reproducible scripts & reports (committed in `pipeline/results/pregate_pg03_fp_ceiling/`):**
  - [`fp_features.py`](fp_features.py): Stereo-stripped `4,262`-bit & `6,144`-bit featurizers (`0` bit diff vs `w13_unified_timstof_pack`).
  - [`extract_embeddings.py`](extract_embeddings.py): Leak-free `ens4 + FLARE v2` CPU `bf16` embedding extractor.
  - [`train_and_eval_probes.py`](train_and_eval_probes.py): 5-fold OOF Ridge / Logistic-BCE Linear / Residual MLP probes, `dev04` evaluation, candidate ranking, and posterior exporter.
  - [`bit_collision_audit.py`](bit_collision_audit.py): `4,262` vs `6,144` same-formula close-isomer bit-collision audit.
  - [`fp_ceiling_report.json`](fp_ceiling_report.json), [`bit_collision_audit.json`](bit_collision_audit.json), [`summary.json`](summary.json).
- **Unit tests:** [`pipeline/tests/test_pg03_fp_ceiling.py`](../../tests/test_pg03_fp_ceiling.py).
