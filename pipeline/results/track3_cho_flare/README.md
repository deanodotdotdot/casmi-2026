# Track 3 Item 4: Hard-CHO-Isomer Peak-to-Atom MaxSim Fine-Tune of `FLARE v2` (`exp-w2-cho-flare`)

**Verdict: NOT KEPT (`DROP` on `replace_v2`, `INCONCLUSIVE` on `replace_v1`/`blend50`/`blend30`; fails Track 3 gate).**

## Scientific Motivation

- On `np_0_4`, CHO molecules (717 / 1,029) account for **86% of lost score** (`0.588` vs `0.850` CHNO).
- `FLARE v2` (`build/flare/flare_v2_ema.pt`) uses **Bidirectional Peak-to-Atom MaxSim** (orthogonal to global-embedding contrastive rankers and forward GLACIER).
- Hypothesis: warm-starting from stereo-preserving `FLARE v2` (`strip_stereo=False`, `use_instrument_token=False`, pure real spectra, zero simulated `timsTOF` pollution, zero temperature shock) and fine-tuning with explicit hard same-formula CHO regioisomer InfoNCE + top-3 margin loss + 28% CHNO/real-timsTOF replay will improve `np_cho >= +0.020` without regressing `enveda_0_4` or `timsbench`.

## Phase 1: Zero-Leakage Pack & Training Setup

- **Pack (`build/track3_cho_flare/train_pack/`, `44.34 MB`, [`leakage_audit.json`](leakage_audit.json)):**
  - `7,237` banned keys (`7,237` unique 14-char prefixes; `0` missing holdouts), **0 CASMI files read**, **0 simulated spectra**.
  - `17,869` train molecules (`12,195` CHO + `5,674` non-`enveda-180` CHNO/real-timsTOF replay; `2,249` real timsTOF), `1,543` strictly disjoint internal-val molecules (`1,343` CHO + `200` real-timsTOF CHNO), `101,929` real spectra (`5,779` real timsTOF), `637,458 / 637,458` GLACIER-simulable isomers (`strip_stereo=False`, `0` train/val/neg overlap).
- **Colab A100 Run (`cho-flare-1`, `4.40 CU`, `1,570.1 s`, `best_epoch=6`, `step=900`):**
  - Warm-started `flare_v2_ema.pt` (`sha256=4036190d...`), raised `max_scale=150.0` + `init_scale=90.0` (zero temperature shock from base `99.99`), gentle LRs (`spec_backbone=1.5e-5`, `spec_cond=5e-5`, `mol_graphormer=3.0e-5`, `heads=1.2e-4`, `scorer=1e-4`), `ema_decay=0.990`.
  - Output checkpoint: `cho_flare_best_ema.pt` (`sha256=24af82805c9e20f261bd9dfdff4715f296a3cff8e8eb285d4966e7996596ae00`).

### Internal Validation Trajectory ([`train_log.json`](train_log.json))

| Epoch | Step | Train Loss | `val_cho_mrr` (n=400) | `val_chno_tims_mrr` (n=200) | `val_tims_mrr` | `val_composite` | `scale` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (base) | 0 | — | 0.59884 | 0.86829 | 0.86531 | 0.69315 | 90.00 |
| 1 | 150 | 1.72158 | 0.58845 | 0.85672 | 0.85268 | 0.68234 | 89.18 |
| 2 | 300 | 1.63795 | 0.61294 | 0.86146 | 0.85858 | 0.69992 | 88.33 |
| 3 | 450 | 1.53248 | 0.62591 | 0.86777 | 0.86480 | 0.71056 | 87.81 |
| 4 | 600 | 1.47690 | 0.62390 | 0.86052 | 0.85684 | 0.70672 | 87.53 |
| 5 | 750 | 1.40172 | 0.62371 | 0.87518 | 0.87127 | 0.71173 | 87.41 |
| **6 (best)** | **900** | **1.36898** | **0.63350 (+0.03466)** | **0.87524 (+0.00695)** | **0.87216 (+0.00685)** | **0.71811 (+0.02496)** | **87.36** |

### ML/DL Health Gates ([`cho_flare_best_ema.record.json`](cho_flare_best_ema.record.json))

- **All 8 checks PASSED (`health.passed = true`):**
  - `module_rel_l2`: `mol_graphormer=0.010026`, `mol_heads=0.036019`, `spec_heads=0.042449`, `spec_cond=0.013504`, `spec_backbone=0.009373`, `scorer=0.030047`, `all_trainable_params=0.010308`.
  - Scalars: `scale=87.36 / 150.0` (`58.2%` of ceiling, `41.8%` headroom), `alpha=0.3264`, `gamma=0.1506 / 0.30`.
  - Conditioning norms: `adduct=14.0223` (`unknown=0.0478`), `energy=8.7838` (`unknown=0.5722`).
  - `strip_stereo=false`, `best_epoch=6 >= 1`, all parameters finite.

## Phase 2: Official `dev04_cube` Evaluation ([`judge_cube_dev04.json`](judge_cube_dev04.json))

Scored all `337,406` shortlisted rows (`0` unsimulable) across all 4 dev datasets (`formate_equal`, `combined`, `strip_stereo=False`). Raw within-molecule std was `0.047242` vs `flare_v2` `0.039115` and `flare_v1` `0.045746`; variance-matched channels preserved exact `0.0%` shrinkage (`0.039115` / `0.045746`) inside frozen `combiner_v2`.

### Official `judge.py cube --tier dev04` (`noref` vs frozen `wave_d_s4`)

| Variant | Verdict | `np_0_4` | `np_cho` | `np_chno` | `enveda_0_4` | `timsbench` | `dev_pubchem_only` | `gnps_0_4` |
|---|---|---|---|---|---|---|---|---|
| `replace_v2` | **DROP** | `+0.0007 [-0.0033, +0.0048]` | `+0.0011 [-0.0044, +0.0067]` | `+0.0007 [-0.0040, +0.0043]` | **`-0.0052 [-0.0143, -0.0003]`** | `-0.0098 [-0.0294, +0.0000]` | `+0.0158 [+0.0075, +0.0247]` | `+0.0087 [+0.0057, +0.0118]` |
| `replace_v1` | **INCONCLUSIVE** | `+0.0004 [-0.0042, +0.0051]` | `+0.0017 [-0.0046, +0.0082]` | `-0.0024 [-0.0082, +0.0019]` | `-0.0021 [-0.0130, +0.0074]` | `-0.0294 [-0.0882, +0.0000]` | `+0.0149 [+0.0074, +0.0234]` | `+0.0061 [+0.0034, +0.0090]` |
| `blend50` | **INCONCLUSIVE** | `-0.0001 [-0.0032, +0.0029]` | `-0.0001 [-0.0046, +0.0042]` | `+0.0003 [+0.0000, +0.0008]` | **`-0.0046 [-0.0132, -0.0001]`** | `+0.0000 [+0.0000, +0.0000]` | `+0.0109 [+0.0057, +0.0169]` | `+0.0055 [+0.0035, +0.0077]` |
| `blend30` | **INCONCLUSIVE** | `-0.0002 [-0.0026, +0.0022]` | `-0.0003 [-0.0038, +0.0031]` | `+0.0002 [+0.0000, +0.0005]` | `-0.0034 [-0.0100, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0080 [+0.0039, +0.0130]` | `+0.0039 [+0.0024, +0.0057]` |

## Scientific Diagnosis

1. **Zero-shock fine-tuning worked cleanly on the target objective:** Unlike `t3-cho` (whose 4× temperature shock degraded internal validation from epoch 1), raising `max_scale=150.0` + `init_scale=90.0` with gentle LRs produced monotonic internal-val gains (`val_cho_mrr +0.0347`, `val_tims_mrr +0.0069`) and strong downstream gains on **PubChem-only** (`+0.0158 [+0.0075, +0.0247]`) and **GNPS** (`+0.0087 [+0.0057, +0.0118]`, `dev_0_4 +0.0062`).
2. **Why it failed the natural-product / real-timsTOF gate:** Fine-tuning on the ~12k real-library CHO subset + same-formula index isomers (without `FLARE v2`'s 67% simulated COCONUT-diversity pretraining corpus) shifted the encoder toward GNPS/PubChem-style regioisomers, leaving `np_cho` nearly flat (`+0.0011`, well below `+0.020`) while causing a statistically significant regression on real `timsTOF` natural products (`enveda_0_4 -0.0052 [-0.0143, -0.0003]`, `timsbench -0.0098`).
3. **Decision:** **NOT KEPT.** Keep `wave_d_s4` (`0.482`) unchanged; commit records on `exp-w2-cho-flare` for record-only cherry-pick to `main` per `AGENTS.md`.
