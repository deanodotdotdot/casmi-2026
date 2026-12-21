# Track 3 CHO: Exact Parent-Formula-Constrained Subformula & Neutral-Loss Peak Stoichiometry (`SubformulaStoichModel`)

**Verdict: `INCONCLUSIVE`** (strict 5-fold OOF `w >= 0` selects `w = 0.0` on 5/5 folds -> exact `+0.0000 [+0.0000, +0.0000]` vs `wave_d_s4_t1a`; all fixed weights `w in {0.05..0.50}` degrade `np_cho` by `-0.0012` to `-0.0086` and `enveda_0_4` by `-0.0027` to `-0.0126`).

## 1. Hypothesis & Components
- **Solver (`pipeline/spectra/subformula.py`):** Numba `@njit` exact-mass parent-formula-constrained subformula & neutral-loss solver (`tol=20 ppm`, `2 mDa` floor, SENIOR/nitrogen/valence/RDBE rules, pos+neg adducts `[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M+CH2O2-H]-`, `[M+Cl]-`, water losses):
  - Speed on `dev04` CHO spectra (1,857 spectra): **`0.35 ms/spectrum`** on CPU (`< 1 ms` target).
  - Match rate: **`58.42%`** peaks / **`74.09%`** intensity-weighted.
  - **36.4 mDa diagnostic resolution:** **`82/82` (100.0%)** `C2H4 vs CO` uniquely resolved; **`67/67` (100.0%)** `CH4 vs O` uniquely resolved.
- **Model (`pipeline/isomer_rank/subformula_scorer.py`, `arch="subformula_stoich_v1"`, `5,021,059` params):**
  - 4-layer Pre-Norm Transformer (`d_model=256, nhead=4, attention_mask_mode="keys"`) over 20-dim continuous subformula/neutral-loss peak tokens + RDKit chiral Morgan (r2+r3) + MACCS + Atom-Pair + 48 CHO functional-group descriptors (`MOL_FEAT_DIM=2263`, `strip_stereo=False`) with hybrid global cosine + intensity-weighted Peak-to-Motif MaxSim scoring.
- **Zero-Leakage Dual-Polarity Pack (`leakage_audit.json`, `feature_parity_report.json`):**
  - `0` leakage hits across all 7 checks, `casmi_files_read = 0`, 20/20 active input columns `std > 1e-4` & non-zero first-layer weight gradients, tight train-vs-`dev04` parity (`max_abs_z_shift = 0.4978`).
  - `189,541` train mols (`92,435` CHO), `394,688` train spectra (`249,191` pos / `145,497` neg; `220,027` real incl. `53,109` timsTOF + `54,906` `GLACIER v2 pos` + `44,757` `GLACIER v2 neg` + `74,998` `GLACIER v1 COCONUT`), `979` 14-char-disjoint val mols, `1,906,668` isomer pool structures.

## 2. Colab GPU Run (`subformula-stoich-l4`, `T4` fallback, `2.04 CU`, `2,348.7 s`)
- Two-phase immediate checkpoint download saved `subformula_stoich_best_ema.pt` (SHA-256 `6b8819d9e249ba17349094c608792017492e81a76aa47466d1433d59c588d08e`), `.record.json`, and `train_log.json` cleanly before Phase-2 scoring timed out on T4's 2 vCPUs.
- **Training progress (`413` steps / 1.03 epochs in 1,600s due to on-the-fly RDKit CPU bottleneck on T4):**
  - Epoch 0 (init): `val_composite = 0.13715` (`val_cho = 0.1467`, `val_neg = 0.1448`, `val_tims = 0.0926`)
  - Epoch 1 (400 steps): `val_composite = 0.49583` (`val_cho = 0.5330`, `val_neg = 0.4960`, `val_tims = 0.5253`)
  - Epoch 2 (413 steps): `val_composite = 0.50194` (`val_cho = 0.5402`, `val_neg = 0.5043`, `val_chno = 0.3592`, `val_tims = 0.5261`)
- **All 8 ML/DL Health Gates PASSED (`all_gates_passed = True`):** `rel_l2` (`spec_encoder = 3.92%`, `mol_encoder = 5.74%`), `logit_scale = 20.13` (`20.2%` headroom), `alpha_peak = 0.508` (`23.5%` headroom), `alpha_motif = 0.256` (`10.6%` headroom), `adduct_emb_norm = 2.928`.

## 3. Standalone MRR@25 & Within-Molecule Correlation (`dev04`, 0 CU local CPU scoring in 208.2s)

| Slice | N | Standalone `SubformulaStoich` | `ens4` | `GLACIER v2` | `FLARE v1` | `FLARE v2` | Spearman vs `ens4` / `g2` / `fl2` |
|---|---:|---:|---:|---:|---:|---:|---|
| `np_0_4` | 1,028 | **0.1233** | 0.3292 | 0.4806 | 0.3176 | 0.3324 | `0.158 / 0.150 / 0.222` |
| `np_cho` | 717 | **0.1210** | 0.3148 | 0.4506 | 0.2997 | 0.3143 | `0.166 / 0.160 / 0.244` |
| `np_chno` | 276 | **0.1265** | 0.3720 | 0.5498 | 0.3600 | 0.3742 | `0.147 / 0.133 / 0.179` |
| `enveda_0_4` | 168 | **0.1121** | 0.3574 | 0.5389 | 0.3209 | 0.3463 | `0.151 / 0.167 / 0.213` |
| `timsbench` | 17 | **0.1529** | 0.3847 | 0.2967 | 0.3725 | 0.3448 | `0.169 / 0.144 / 0.205` |
| `dev_pubchem_only` | 501 | **0.0834** | — | — | — | — | — |
| `gnps_0_4` | 2,330 | **0.0920** | 0.2776 | 0.4810 | 0.3579 | 0.3561 | `0.059 / 0.087 / 0.112` |

## 4. Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (`judge_cube_dev04.json`, `0%` shrinkage)

| Variant | Verdict | `np_0_4` (`noref`) | `np_cho` (`noref`) | `enveda_0_4` (`noref`) | `timsbench` (`noref`) | `dev_pubchem_only` (`noref`) | `np_cho` (`nolib`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `orth_5th_oof` (`w=0.0` on 5/5 folds) | `INCONCLUSIVE` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `orth_5th_w0.05` | `INCONCLUSIVE` | `-0.0014 [-0.0033, +0.0001]` | `-0.0013 [-0.0036, +0.0005]` | `-0.0030` | `+0.0000` | `-0.0003` | `-0.0018` |
| `orth_5th_w0.10` | `INCONCLUSIVE` | `-0.0008 [-0.0036, +0.0019]` | `-0.0012 [-0.0049, +0.0022]` | `-0.0027` | `+0.0000` | `-0.0005` | `-0.0020` |
| `orth_5th_w0.15` | `DROP` | `-0.0025 [-0.0060, +0.0008]` | `-0.0040 [-0.0085, +0.0002]` | `-0.0087` | `+0.0000` | `+0.0005` | `-0.0056` |
| `orth_5th_w0.20` | `DROP` | `-0.0031 [-0.0068, +0.0005]` | `-0.0048 [-0.0097, -0.0002]` | `-0.0087` | `+0.0000` | `+0.0013` | `-0.0069` |
| `orth_5th_w0.30` | `DROP` | `-0.0032 [-0.0080, +0.0013]` | `-0.0041 [-0.0102, +0.0020]` | `-0.0087` | `+0.0000` | `-0.0003` | `-0.0056` |
| `orth_5th_w0.50` | `DROP` | `-0.0060 [-0.0117, -0.0001]` | `-0.0086 [-0.0161, -0.0014]` | `-0.0126` | `+0.0000` | `-0.0018` | `-0.0099` |

## 5. Honest Assessment: Is a Full 12-Epoch L4 Retrain Justified?
**No — NOT as a standalone 5M-param from-scratch fingerprint-MLP model.**
- Although `SubformulaStoichModel` is genuinely orthogonal to existing channels (`r = 0.16–0.24` Spearman on `np_cho`), its standalone MRR@25 on `dev04` (`0.1210` `np_cho`, `0.1121` `enveda_0_4`) is **3.7x weaker** than `GLACIER v2` (`0.4506`) and **2.6x weaker** than `ens4`/`FLARE v2` (`0.314–0.315`).
- Even if precomputing fingerprints and training 12 full epochs on L4 doubled standalone CHO MRR (`0.121 -> ~0.24`), it would still sit well below the existing `0.31–0.45` channels and below the standalone accuracy needed to lift `wave_d_s4_t1a` by `+0.020 np_cho` (consistent with `iceberg-nonbackfill-na-k-02dec` and `iceberg-ensemble-every-molecule-27nov`).
- **Takeaway for future work:** Keep the fast `0.35 ms/spectrum` exact-mass `pipeline/spectra/subformula.py` solver (100% 36.4 mDa `C2H4 vs CO` / `CH4 vs O` resolution), and if revisited, inject its stoichiometry peak tokens **into a pretrained `100M`-param Graphormer/DreaMS backbone (`FLARE`/`Ranker`)** rather than a small from-scratch fingerprint MLP.
