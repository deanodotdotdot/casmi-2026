# Wave 14-3 T20: Conditional 2-Hop SMIRKS & 2-Cut Bridge MMPs Filtered by W13-C1 H1 PRM + FLARE v2

- **Branch:** `exp-w14-t20-prm-2hop-gen`
- **Track:** `track2`
- **Final Verdict:** **`DROP`** (Phase 1 `0-CU` recall kill-test **PASS**, Phase 2 Stage-2 end-to-end admission **DROP** — `0` `sealed_1_3` reads, `0` CASMI reads)
- **Compute Spent:** **`0.86 CU` total** (`1232.72 -> 1231.86 CU` on `1x L4` for `w14-t20-gnps`, VM released cleanly; `0.00 CU` local CPU via `colab_batch_score.py --mode local` for the `133` Enveda + `44` TIMS Bench pairs)
- **Leakage & Lock Invariants:** `0` CASMI files read (`casmi_files_read = 0`), **`0` `sealed_1_3` molecules evaluated or exported** (`assert sealed_1_3_evaluated == 0`, strictly filtered via `filter_manifest_by_split(..., split="dev_2_3")`), `strict_tier3b = true` (`tau_cluster = 0.72` Morgan-2048), `194` `T >= 0.72` congener parents explicitly dropped, `0` `cand_key == best_parent_key` self-matches, `0` failed/unsimulable Stage-2 rows (`3,352 / 3,352` finite).

## 1. Method (`pipeline/formula_to_isomer/prm_2hop_gen.py`)

1. **Conditional Routing:** Fires strictly on unpromoted weak-parent / cluster-out queries:
   `!promoted & (max_1hop_modcos < 0.65 or n_live < 2)`.
   Routes `769 / 1,175` (`65.45%`) on `boardsim_ac dev_2_3` (`Class 3B`) and `32 / 118` (`27.12%`) on `enveda_0_4 + timsbench` (`dev_2_3`).
2. **Candidate Generation (up to `500` raw candidates/mol):**
   - Exact delta-targeted 2-hop `VNG.CURATED_REACTIONS` (`621` unique 2-hop deltas across all `67` curated reactions, including zero-delta isomerizations with strict `cand_key != best_parent_key`).
   - 2-cut scaffold-preserving bridge swaps (`125` exact-delta generic NP linker swaps via `rdMMPA.FragmentMol(maxCuts=2)`) + 2-site scaffold-preserving COCONUT MMPs from `build/track2_mmp_edit/coconut_mmp_lib.json`.
   - Grounded via `RefParentIndex` (`hide_noref.parquet` + `e180` + `Tier 3B` `T >= 0.72` excluded) supplemented by surviving `#59v2` predicted parents (`T < 0.72`).
3. **2-Stage PRM Pruning (`All -> Top-30 -> Top-10`):**
   - **Stage 1a (`All -> Top-30`):** Bit-packed `W13-C1 H1` (`FP5286` CSR dot product `Y_cand @ mean_fp_logits`, `28,229 -> 9,526` candidates in `24.335 s` CPU = `31.65 ms/routed mol`).
   - **Stage 1b (`Top-30 -> Top-10`):** `0.45 * z(h1_bce) + 0.55 * z(flare_v2)` using `flare_v2_ema.pt` (`formate_equal`, `combined`, `strip_stereo=False`), pruning `9,526 -> 3,636` verified canonical `competition_key` candidates (`3,352` net-new after deduplicating `284` already-cached Stage-2 pairs).
   - Projected Kaggle `2x T4` delta (`400` mols): **`+2.86 min`** (`171.87 s <= +7 min`).

## 2. Phase 1 `0-CU` Recall Kill-Test (`phase1_killtest.json`, Strictly `dev_2_3`, 10,000-rep Bootstrap)

Phase 1 **PASSED** (`Class 3B dev_2_3` Top-10 relative recall lift `+8.42%` vs `+4.0%` gate; weak-parent recall `17.30%` vs `10.0%` gate; `95.8%` hit retention from Top-30 to Top-10 at `2.6x` fewer pairs):

| Evaluation Slice (`split == "dev_2_3"`, `strict_tier3b=True`, `T >= 0.72` excluded) | N (Clusters, Routed) | `live + #59v2` Base | `+ T20 Top-30` (Rel Lift) | `+ T20 Top-10` (Rel Lift) | Top-10 Abs Delta (Mol 95% CI / Cluster 95% CI) |
|---|---:|---:|---:|---:|---|
| `boardsim_ac dev_2_3` Class 3B | 1,175 (882, 769) | 273 (`23.23%`) | 297 (`25.28%`, `+8.79%`) | **296 (`25.19%`, `+8.42%`)** | `+0.0196` (`[+0.0119, +0.0281]` / `[+0.0108, +0.0308]`, `+23/-0`) |
| `boardsim_ac dev_2_3` weak-parent | 769 (605, 769) | 110 (`14.30%`) | 134 (`17.43%`, `+21.82%`) | **133 (`17.30%`, `+20.91%`)** | `+0.0299` (`[+0.0182, +0.0429]` / `[+0.0168, +0.0475]`, `+23/-0`) |
| `enveda_0_4 + timsbench` (`dev_2_3`) Class 3B | 118 (109, 32) | 59 (`50.00%`) | 63 (`53.39%`, `+6.78%`) | **62 (`52.54%`, `+5.08%`)** | `+0.0254` (`[0.0000, +0.0593]` / `[0.0000, +0.0588]`, `+3/-0`; CI lower bound is `0.0000`) |
| `enveda_0_4 + timsbench` (`dev_2_3`) weak-parent | 32 (29, 32) | 10 (`31.25%`) | 14 (`43.75%`, `+40.00%`) | **13 (`40.62%`, `+30.00%`)** | `+0.0938` (`[0.0000, +0.2188]` / `[0.0000, +0.2121]`, `+3/-0`; CI lower bound is `0.0000`) |

- Standalone Top-10 hits by source family (`769` `dev_2_3` routed mols): `prm_2hop_smirks = 24`, `prm_2site_mmp = 7`, `prm_2cut_bridge = 0`.

## 3. Phase 2 Stage-2 Scoring Receipts (`0.86 CU` Total, `0` Failures)

All `3,352` net-new `dev_2_3` pairs (`pairs_to_score.parquet`, SHA-256 `d6eaea91…`) were scored via `pipeline/isomer_rank/colab_batch_score.py` (`profile = wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, `strip_stereo = False`, `tf32 = False`, `0` failed, `0` unsimulable):
- `gnps_timstof_stress` (`3,175` pairs, `1x L4`, session `w14-t20-gnps`, `115.6 s` GPU / `19m53s` wall, **`0.86 CU`**, VM released): `build/w14_t20_prm_2hop_gen/stage2_gnps_timstof_stress/scores.parquet` (`293,294 B`, SHA-256 `ebb853bf5f6e18079348372030c569f583e512911807cdc47ca7298092695e4c`).
- `enveda_natural_products` (`133` pairs, `--mode local --device cpu`, `82.34 s`, `0.00 CU`): `build/w14_t20_prm_2hop_gen/stage2_enveda_natural_products/scores.parquet` (`20,852 B`, SHA-256 `241a602e218684ded48b456daa7d41eb602cfd55448f0209a6f4977178084fd0`).
- `timsbench_plant_standards` (`44` pairs, `--mode local --device cpu`, `30.37 s`, `0.00 CU`): `build/w14_t20_prm_2hop_gen/stage2_timsbench_plant_standards/scores.parquet` (`13,160 B`, SHA-256 `3e28a059146fde8b7facb43b76d16396b39b7e69cc21a8fb821c69feef321e4c`).

## 4. Phase 2 End-to-End Evaluation (`phase2_eval_dev_2_3.json` & `phase2_forensic_dev_2_3.json`) — **DROP**

Injecting the `3,352` Stage-2-scored T20 Top-10 candidates into the shipped `LocalIsomerSpecialist` pool on `dev_2_3` **failed to produce a statistically positive end-to-end gain and lowered `enveda_0_4 + timsbench`** (`0` `sealed_1_3` reads taken):

| Benchmark (`split == "dev_2_3"`, `0` `sealed_1_3` reads) | Base MRR@25 | `+ T20` MRR@25 | Paired Delta [95% CI] | Wins / Losses |
|---|---:|---:|---|---:|
| `boardsim_ac dev_2_3` (`0.492` stack, default weights, 20×400) | `0.425272` | `0.425861` | `+0.000589 [-0.000112, +0.002211]` | CI crosses 0 |
| `boardsim_ac dev_2_3` (`0.492` stack, `M6` joint weights, 20×400) | `0.489351` | `0.489916` | `+0.000565 [-0.000104, +0.002056]` | CI crosses 0 |
| `boardsim_ac dev_2_3` `Class 3B` (`0.492` stack, 20×400) | `0.013926` | `0.015419` | `+0.001493 [-0.000479, +0.007735]` | CI crosses 0 |
| `boardsim_ac dev_2_3` `Class 1 / 2A / 2B` (`0.492` stack) | unchanged | unchanged | `+0.000000 [0.0, 0.0]` (`0` `tier1_harms_2b`) | `+0/-0` |
| `boardsim_ac dev_2_3` (`tier_cal_p59v2`, default / `M6`) | `0.425511` / `0.489681` | `0.426370` / `0.490506` | `+0.000859 [-0.000112, +0.003293]` / `+0.000825 [-0.000104, +0.003083]` | CI crosses 0 |
| **Full `dev_2_3` `Class 3B` (`N=1,175`, `0.492` stack, all routed)** | `0.047255` | `0.046988` | **`-0.000267 [-0.001433, +0.000943]`** | **`+7 / -13`** |
| **Full `dev_2_3` `Class 3B` (`N=1,175`, `isolated_nlive_lt2`)** | `0.047255` | `0.047255` | **`+0.000000 [0.0, 0.0]`** | **`+0 / -0`** |
| **`enveda_0_4 + timsbench` (`dev_2_3`, `N=118`) `Cond B Class 3B`** | `0.149249` | `0.147342` | **`-0.001907 [-0.004873, 0.000000]`** | **`+0 / -2`** |
| **`enveda_0_4 + timsbench` (`dev_2_3`, `N=118`) `Cond B LAO (3A)`** | `0.201434` | `0.200587` | **`-0.000847 [-0.002542, 0.000000]`** | negative |
| **`enveda_0_4 + timsbench` (`dev_2_3`, `N=118`) Section 6.1 Joint (3B)** | `0.598621` | `0.597925` | **`-0.000696 [-0.001779, 0.000000]`** | negative |

### Root Cause of `DROP`

Although 2-hop `CURATED_REACTIONS` + 2-site COCONUT MMPs pruned by `W13-C1 H1 + FLARE v2` genuinely lifted `dev_2_3 Class 3B` exact canonical `IK14` Top-10 recall (`273 -> 296`, `+23/-0`, `+8.42%` rel), mixing those `3,352` noisier 2-hop candidates into the existing `LocalIsomerSpecialist` pool caused **`13` false-positive displacements** of existing `live` hits (`ev-2380823eb4c738cc` on Enveda `0.10 -> 0.00`, `ev-17db81917eaeb260` on TIMS Bench `0.25 -> 0.125`, plus `11` GNPS hits with `n_live = 10..34`) against only `7` GNPS wins (`-0.000267` net on full `N=1,175` `Class 3B`). Restricting T20 strictly to isolated fallback (`n_live < 2`) eliminated all `13` displacements (`-0`) but yielded **`+0/-0`** admissions (`+0.000000`), because `LocalIsomerSpecialist` cannot reliably separate 2-hop true hits from 2-hop false positives on weak-parent molecules.

## 5. Proposed `pipeline/docs/graveyard.jsonl` Line (for Integrator)

```json
{"id": "w14-t20-prm-2hop-gen-05dec", "date": "2026-12-05", "track": "track2", "idea": "#70 / E01 / T20: Conditional 2-hop CURATED_REACTIONS + 2-cut bridge / 2-site COCONUT MMPs pruned <=500 -> Top-30 (W13-C1 H1) -> Top-10 (0.45*z(h1_bce)+0.55*z(flare_v2)) routed to !promoted & (max_1hop_modcos < 0.65 or n_live < 2)", "verdict": "DROP", "evidence": "0.86 CU (1x L4 for 3,175 gnps pairs + local CPU for 133 enveda & 44 timsbench pairs; 0 CASMI reads, 0 sealed_1_3 reads, strict_tier3b=True). Phase 1 Top-10 exact IK14 recall passed on dev_2_3 Class 3B (273->296, +23/-0, +8.42% rel, 95.8% retention from Top-30), but Phase 2 Stage-2 end-to-end admission failed: boardsim_ac dev_2_3 (0.492 stack) overall +0.000589 [-0.000112, +0.002211] default / +0.000565 [-0.000104, +0.002056] M6 (all CIs cross 0); full N=1,175 dev_2_3 Class 3B -0.000267 [-0.001433, +0.000943] (+7/-13); enveda+timsbench dev_2_3 (N=118) CondB Class 3B -0.001907 (+0/-2) & Sec 6.1 joint -0.000696; isolated fallback (n_live < 2) +0.000000 (+0/-0).", "why_failed": "Mixing 3,352 noisier 2-hop/2-site candidates into active live pools (n_live=10..34) caused 13 false-positive displacements of existing live hits (including 1 Enveda and 1 TIMS Bench hit) against only 7 wins, while restricting to isolated fallback (n_live < 2) yielded 0 specialist admissions.", "rule": "Do not inject 2-hop SMIRKS or 2-site MMP candidates into the shared LocalIsomerSpecialist pool alongside active 1-hop live pools (n_live >= 2); any future 2-hop generator must either stay strictly isolated below live candidates with a dedicated calibrated 2-hop admission head or achieve higher Stage-2 spectral separation first.", "ref": "pipeline/results/w14_t20_prm_2hop_gen/README.md"}
```
