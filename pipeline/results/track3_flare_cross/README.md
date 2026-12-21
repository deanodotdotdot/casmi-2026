# Track 3 GPU: Orthogonal 2-Layer Bidirectional Peak-to-Bond/Atom Cross-Attention Reranker (`FLARE-Cross`)

**Verdict: `DROP`** (Colab L4 v2 run `flare-cross-v2`, `3.1 CU`, completed 3.2 epochs cleanly and scored all `337,406/337,406` `dev04_eval_pack` rows across `11/11` chunks in `417.1s` with zero OOM; however, all 12 tested `dev04_cube` integration variants fail both `judge.py` `KEEP` and the Track 3 `+0.020 np_cho` gate, and standalone `FLARE-Cross` trails `FLARE v2` by `-0.0300` on `np_0_4`, `-0.0304` on `np_cho`, and `-0.1955` on `timsbench`. A Gate-#2-fixed 6-epoch retrain is **not** justified.)

## Hypothesis & Architecture (`pipeline/isomer_rank/flare_cross.py`, `arch="flare_cross_bond_v1"`)

- `FlareCrossBondModel` (`101,871,798` total params; `1,336,130` compact cross-fusion params):
  - **Spectrum encoder:** warm-started from `build/flare/flare_v2_ema.pt` (`strip_stereo=False`, `use_instrument_token=False`, `attention_mask_mode="keys"`).
  - **Molecule encoder:** warm-started from `build/glacier/s3_arm3_v2.pt` (`inten_root_module`) emitting heavy-atom tokens and symmetric covalent bond tokens (`[h_u+h_v, |h_u-h_v|, bond_type_emb, is_ring, is_conjugated, is_rotatable]`).
  - **Fusion head:** 2-layer pre-norm bidirectional SDPA cross-attention (`d_cross=192`, 4 heads) over `Peak <-> Mol[Atoms+Bonds]` + residual MaxSim anchor via learnable `beta` and `logit_scale` inside `[5.0, 150.0]`.
- **v2 Infrastructure Fix (`exp-w1-flare-cross-v2`):**
  - Refactored `score_shortlist_cross` to shard unique candidate SMILES into chunks of `<= 25,000` with in-place padded concatenation and per-chunk `gc.collect()` + `torch.cuda.empty_cache()` (peak host RAM `< 6 GiB`, `11/11` chunks scored in `417.1s`, `337,406/337,406` finite, zero OOM).
  - Decoupled Colab training from `dev04_eval_pack` scoring so `flare_cross_best_ema.pt`, `.record.json`, and `train_log.json` download with SHA-256 verification before scoring starts.

## Zero-Leakage Pack (`leakage_audit.json`)

- `build/track3_flare_cross/train_pack/` (`236.32 MB`): `218,039` train molecules (`98,039` real + `120,000` simulated COCONUT, `97,081` CHO), `512,159` spectra (`392,159` real + `120,000` simulated), `1,011` disjoint internal-val panel, `1,410,775` unique `strip_stereo=False` structures across `51,090` same-formula pools.
- `build/track3_flare_cross/dev04_eval_pack/` (`12.94 MB`): `337,406` shortlisted rows across the 4 dev datasets ONLY (`266,783` unique SMILES, `7,045` spectra).
- **Leakage audit:** `0` hits across all tables, `0` train/val 14-char overlap, `0` CASMI files read.

## Colab L4 v2 Training (`flare-cross-v2`, `3.1 CU`, `3,073.9s` train + `417.1s` score)

- **Checkpoint:** `build/track3_flare_cross/colab_run/flare_cross_best_ema.pt` (`sha256=047cee29b87436dc7f98a35f31917eba6b79a9bf7c99d3a44145e85f27c0ab5d`)
- **Internal validation convergence (3 full epochs + 82 steps of epoch 4 = `1,282` steps):**
  - Ep 0: `val_composite = 0.13827` (`cho=0.14883`, `neg=0.14449`, `tims=0.11849`, `chno=0.12616`)
  - Ep 1 (400 steps): `val_composite = 0.52968` (`cho=0.41214`, `neg=0.54623`, `tims=0.64941`, `chno=0.65590`)
  - Ep 2 (800 steps): `val_composite = 0.58546` (`cho=0.45707`, `neg=0.58895`, `tims=0.72708`, `chno=0.73317`)
  - Ep 3 (1200 steps): `val_composite = 0.60957` (`cho=0.47622`, `neg=0.62091`, `tims=0.75487`, `chno=0.75252`)
  - **Ep 4 (1282 steps, best EMA):** **`val_composite = 0.61339`** (`cho=0.49214`, `neg=0.61320`, `tims=0.75202`, `chno=0.75221`)
- **ML/DL Health Gates:**
  - Movement PASSED: `bond_encoder=18.35%`, `cross_fusion=19.44%`, `mol_heads=20.02%`, `spec_heads=18.42%`, `spec_cond=5.27%`, `mol_graphormer=4.35%`, `spec_backbone=1.80%`, `adapted_params=11.01%`.
  - Scalars PASSED: `alpha=0.4846`, `gamma=0.1297/0.30`, `beta=0.4807`, `scale=41.61/150.0` (27.7% of ceiling).
  - Gate #2 Flag: `adduct_unknown_row_norm == 0.0` (`conditioning_and_unknown_norms_nonzero: False`), because all training spectra have known adducts (`unk_adduct_frac = 0.000` on `dev04_eval_pack` as well).

## Standalone Shortlist MRR@25 (Pure Spectral, No Priors/Library)

| Slice | N | `FLARE v1` | `FLARE v2` | `FLARE-Cross` | `FC_only` | `FC_maxsim` | `FC - v2` | `FC - v1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 1,029 | 0.3173 | 0.3320 | 0.3021 | 0.2850 | 0.2652 | -0.0300 | -0.0152 |
| `enveda_0_4` | 168 | 0.3209 | 0.3463 | 0.3374 | 0.3040 | 0.2901 | -0.0088 | +0.0166 |
| `timsbench` | 17 | 0.3725 | 0.3448 | 0.1493 | 0.2287 | 0.1045 | -0.1955 | -0.2232 |
| `np_cho` | 709 | 0.3031 | 0.3178 | 0.2874 | 0.2750 | 0.2572 | -0.0304 | -0.0157 |
| `np_chno` | 270 | 0.3680 | 0.3825 | 0.3488 | 0.3149 | 0.2938 | -0.0337 | -0.0192 |
| `gnps_0_4` | 2,341 | 0.3563 | 0.3544 | 0.3165 | 0.3067 | 0.2911 | -0.0379 | -0.0398 |
| `dev_pubchem_only` | 501 | 0.4989 | 0.5177 | 0.4203 | 0.4243 | 0.3682 | -0.0974 | -0.0786 |

Key finding: while the 2-layer cross-attention head adds `+0.0369` over its own MaxSim anchor (`0.2652 -> 0.3021`), joint fine-tuning on `120k` simulated COCONUT + `98k` real spectra degraded the pretrained `flare_v2_ema.pt` representation (`0.3320 -> 0.2652`) and lost substantial accuracy on `timsbench` (`-0.1955`) and `np_cho` (`-0.0304`).

## Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` Results (`eval_cube_variants.json`, `judge_cube_dev04.json`)

All 12 tested integration modes (0% shrinkage, variance-matched replacements/blends & non-negative additive 5th channel `w in [0.05, 0.50]`) failed `judge.py` `KEEP` (`9 DROP`, `3 INCONCLUSIVE`) and missed the Track 3 `+0.020 np_cho` gate:

| Variant (`noref`) | Verdict | `np_0_4` | `enveda_0_4` | `timsbench` | `np_cho` | `np_chno` | `gnps_0_4` | `dev_pubchem_only` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `orth_5th_w0.10` (`judge_cube_dev04.json`) | `INCONCLUSIVE` | -0.0007 `[-0.0025, +0.0006]` | -0.0060 `[-0.0151, +0.0002]` | -0.0098 `[-0.0294, +0.0000]` | -0.0005 `[-0.0024, +0.0009]` | -0.0014 `[-0.0054, +0.0008]` | +0.0010 `[-0.0000, +0.0022]` | +0.0030 `[-0.0005, +0.0068]` |
| `replace_v1` | `INCONCLUSIVE` | +0.0007 `[-0.0042, +0.0057]` | -0.0040 `[-0.0152, +0.0055]` | -0.0392 `[-0.1078, +0.0000]` | +0.0039 `[-0.0022, +0.0101]` | -0.0069 `[-0.0169, +0.0016]` | +0.0090 `[+0.0057, +0.0125]` | +0.0221 `[+0.0124, +0.0324]` |
| `blend50_v2` | `DROP` | -0.0027 `[-0.0070, +0.0015]` | -0.0100 `[-0.0216, -0.0010]` | -0.0392 `[-0.1078, +0.0000]` | -0.0003 `[-0.0054, +0.0048]` | -0.0085 `[-0.0182, -0.0009]` | +0.0083 `[+0.0054, +0.0114]` | +0.0183 `[+0.0103, +0.0269]` |
| `replace_v2` | `DROP` | -0.0037 `[-0.0090, +0.0014]` | -0.0100 `[-0.0216, -0.0010]` | -0.0392 `[-0.1078, +0.0000]` | -0.0007 `[-0.0070, +0.0056]` | -0.0114 `[-0.0220, -0.0025]` | +0.0088 `[+0.0050, +0.0128]` | +0.0178 `[+0.0067, +0.0290]` |

## Decision

- **`DROP`:** Do not promote to `main`, do not run CASMI, and do not spend additional Colab CU on a Gate-#2-fixed 6-epoch retrain.
- **Records:** `pipeline/results/track3_flare_cross/judge_cube_dev04.json`, `pipeline/results/track3_flare_cross/eval_cube_variants.json`, `pipeline/results/track3_flare_cross/leakage_audit.json`, `pipeline/results/track3_flare_cross/summary.json`.
