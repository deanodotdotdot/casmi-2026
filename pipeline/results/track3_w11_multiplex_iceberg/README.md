# Wave 11 Pilot — Idea #66: Clean 0-Isomer MULTIPLEX Partitions 1–4 Multi-Adduct Warm-Start for ICEBERG 2.1 Alkali Backfill

- **Branch:** `exp-w11-multiplex-iceberg`
- **Track:** Track 3 (ICEBERG 2.1 `IcebergInten` warm-start from `build/iceberg/iceberg_timstof_inten_best.pt`)
- **Verdict:** **DROP** (`all38 no_g2` MRR@25 `-0.02197` swap / `-0.02032` calibrated 50/50 blend vs `+0.030` pilot gate; official `judge.py cube --tier dev04` **INCONCLUSIVE**, `np_0_4 -0.0004 [-0.0015, +0.0001]`, `enveda_0_4 +0.0000`, `dev_0_4 -0.0005`).
- **Compute spent:** **1.28 Colab L4 CU** (`971.6 s` / 16.2 min, `rc=0`, session `w11-66-iceberg`, VM stopped cleanly; balance `1404.48 -> 1403.20 CU`); **0 CASMI reads**.
- **Trained Checkpoint (not installed to `main/build/`):**
  - `build/w11_multiplex_iceberg/run_l4/iceberg_w11_multiplex_best.pt` (`28,360,018` B, SHA-256 `624b8d1ca450359bf715aced49fea70ce5414e02ee4295c2ebc9f606cc19732d`, `best_step=3000`)
  - `build/w11_multiplex_iceberg/run_l4/iceberg_w11_multiplex_last.pt` (`28,364,754` B, SHA-256 `0bbe822bcc3b...`)

---

## 1. Colab L4 Training Health & Internal Validation (`iceberg_w11_multiplex_last.record.json`)

- **Training Pack (`train_pack.parquet`, 22.33 MB, SHA-256 `d206078d8ed524685965e1ae1069491ccdf5767f2c83b7cb229ee9a37f4cf78a`):**
  - 67,128 leak-free spectra (63,723 train / 3,405 val, 0 banned keys across 15,330 `collect_banned_keys()`, 0 train/val IK14 overlap, 0 synthetic `enveda-180` rows): 22,507 MULTIPLEX P1–P3 (`known isomers: 0` & `isobaric peaks: 0` & `|Δm/z| <= 0.02 Da`; 4,941 Na/NH4, 38 K, 1,318 water-loss) + 391 real W9-G MetaSci timsTOF (356 train / 35 val) + 44,230 real non-e180 replay.
- **Watchdogs & Runtime:** Unbiased random-sample precompute probe projected `10.40 min` vs `6.47 min` actual (`40,473` unique DAG keys); step-100 watchdog projected `15.78 min / 0.72 CU` vs `16.19 min` actual (`1.28 CU` total incl. VM spin-up/download).
- **Mandatory Health Gates (#1 & #2): PASS**
  - Gate #1 (`per_module_rel_l2 >= 0.01`): `overall = 0.0567`, `gnn = 0.0436`, `intermediate_out = 0.0533`, `trans_layers = 0.0647`, `output_map = 0.0650`, `isomer_attn_out = 0.0663`.
  - Gate #2 (`gate2_healthy = True`): 0 non-finite params, 0 dead conditioning tables, 0 zero-grad modules; step-1 `gnn.input_project` slice grad norms all non-zero (`adduct_na = 0.0318`, `adduct_k = 0.0078`, `adduct_nh4 = 0.0060`, `ce_pe = 0.2703`, `instrument_timstof = 0.0076`).
- **Internal Held-Out Val (`n=600`, step 0 -> step 3000):**
  - `overall_hybrid`: `0.42712 -> 0.45183` (`+0.02471`)
  - `timstof_hybrid`: `0.48282 -> 0.55479` (`+0.07197`)
  - `[M+NH4]+`: `0.46169 -> 0.49200` (`+0.03031`) | `[M+K]+`: `0.09467 -> 0.10496` (`+0.01029`) | `[M+H]+`: `0.51953 -> 0.56081` (`+0.04128`)
  - **`[M+Na]+`: `0.18992 -> 0.18080` (`-0.00912`)** — early warning that Orbitrap MULTIPLEX conjugates at unknown 35 eV degrade `[M+Na]+` fidelity!

---

## 2. Live `dev04` Evaluation on All 38 `no_g2` Molecules (`eval_no_g2_report.json` & `full_eval_summary.json`)

- **Step-0 Parity Verified (`eval_step0_parity.json`):** `max_abs_diff = 1.51e-08` across 600 live-simulated shortlist rows (`from_stores=0`).
- **Gate #4 Score-Scale Check (`n=3,800 no_g2` rows):** `overall_std_base = 0.08338`, `overall_std_w11 = 0.07983` (`overall_std_ratio = 0.9574`, `mean_within_mol_std_ratio = 0.9739`, within `1.25×` gate; `mean_within_mol_pearson = 0.8184`; `with_g2_max_abs_diff = 0.0`).

### Standalone `all38 no_g2` MRR@25 (Pilot Gate: `>= +0.030` vs Baseline `0.10519`)

| Slice | `n` | Baseline (`iceberg_timstof_inten_best.pt`) | W11-#66 Swap (`best.pt`) | Delta (Swap) | Calibrated 50/50 Blend | Delta (50/50) |
|---|---:|---:|---:|---:|---:|---:|
| **All 38 `no_g2`** | **38** | **0.10519** | **0.08322** | **`-0.02197`** | **0.08487** | **`-0.02032`** |
| `public_natural_products` | 16 | 0.14164 | 0.09679 | `-0.04485` | 0.09975 | `-0.04189` |
| `gnps_timstof_stress` | 22 | 0.07869 | 0.07336 | `-0.00533` | 0.07405 | `-0.00463` |
| `[M+Na]+` only | 35 | 0.11421 | 0.09036 | `-0.02385` | 0.09215 | `-0.02206` |
| `[M+K]+` only | 2 | 0.00000 | 0.00000 | `+0.00000` | 0.00000 | `+0.00000` |
| `[M+Na]+,[M-H]-` | 1 | 0.00000 | 0.00000 | `+0.00000` | 0.00000 | `+0.00000` |

### Official `judge.py cube --tier dev04` (10,000-rep Paired Bootstrap, `noref` / `twins` / `nolib`)

| Variant | Mode | `np_0_4` | `enveda_0_4` | `timsbench` | `gnps_0_4` | `dev_0_4` | `np_na_k` | `np_cho` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`t1a` Swap** (`judge_dev04_t1a_swap.json`) | `noref` | `-0.0004 [-0.0015,+0.0001]` (+2/-2) | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) | `-0.0005 [-0.0014,+0.0000]` (+1/-3) | `-0.0005 [-0.0011,+0.0000]` (+3/-5) | `-0.0011 [-0.0037,+0.0003]` | `-0.0006 [-0.0021,+0.0002]` | **INCONCLUSIVE** |
| **`t1a` Swap** | `twins` | `+0.0001 [-0.0000,+0.0001]` (+2/-1) | `+0.0000` | `+0.0000` | `-0.0005 [-0.0014,+0.0000]` (+1/-3) | `-0.0003 [-0.0009,+0.0000]` (+3/-4) | `+0.0001` | `+0.0001` | **INCONCLUSIVE** |
| **`t1a` 50/50 Blend** (`judge_dev04_t1a_blend50.json`) | `noref` | `-0.0005 [-0.0015,+0.0001]` (+2/-2) | `+0.0000` | `+0.0000` | `-0.0001 [-0.0004,+0.0000]` (+0/-2) | `-0.0002 [-0.0006,+0.0000]` (+2/-4) | `-0.0011 [-0.0037,+0.0002]` | `-0.0006 [-0.0021,+0.0001]` | **INCONCLUSIVE** |
| **`t1a_v2` Swap** (`judge_dev04_t1av2_swap.json`) | `noref` | `-0.0004 [-0.0015,+0.0001]` (+2/-2) | `+0.0000` | `+0.0000` | `-0.0005 [-0.0014,+0.0000]` (+1/-3) | `-0.0005 [-0.0011,+0.0000]` (+3/-5) | `-0.0011 [-0.0037,+0.0003]` | `-0.0006 [-0.0021,+0.0002]` | **INCONCLUSIVE** |
| **`t1a_v2` 50/50 Blend** (`judge_dev04_t1av2_blend50.json`) | `noref` | `-0.0005 [-0.0015,+0.0001]` (+2/-2) | `+0.0000` | `+0.0000` | `-0.0001 [-0.0004,+0.0000]` (+0/-2) | `-0.0002 [-0.0006,+0.0000]` (+2/-4) | `-0.0011 [-0.0037,+0.0002]` | `-0.0006 [-0.0021,+0.0001]` | **INCONCLUSIVE** |

---

## 3. Root Cause & Proposed `pipeline/docs/graveyard.jsonl` Entry

**Why it failed:** Although all training health gates passed (`rel_l2 = 4.36%–6.63%`, `gate2_healthy = True`) and internal val lifted strongly on `[M+H]+` (`+0.041`), `[M+NH4]+` (`+0.030`), `[M+K]+` (`+0.010`), and `timsTOF` (`+0.072`), **`[M+Na]+` degraded both in internal val (`0.1899 -> 0.1808`) and on `dev04` `no_g2` (`35/38` molecules are `[M+Na]+`: `0.1142 -> 0.0904`, `public_np -0.0449`)**. MULTIPLEX-SYNTHESIS-LIBRARY consists of reverse-metabolomics bile-acid/acyl conjugates acquired on Orbitrap with no collision-energy metadata (defaulted to 35 eV); training `IcebergInten` heavily on these conjugate `[M+Na]+` spectra shifts `[M+Na]+` intensity distributions away from diverse plant/microbial natural-product `[M+Na]+` fragmentation. Keep `build/iceberg/iceberg_timstof_inten_best.pt` untouched.

```json
{"id": "w11-multiplex-iceberg-alkali-04dec", "date": "2026-12-04", "track": "track3", "idea": "Idea #66: Warm-start ICEBERG 2.1 IcebergInten on strictly 0-isomer, 0-isobaric, <=0.02 Da leak-free MULTIPLEX P1-3 (22,507 spectra) + W9-G MetaSci timsTOF (391) + decontaminated non-e180 replay (44,230) to lift all38 no_g2 alkali backfill MRR >= +0.030", "verdict": "DROP", "evidence": "Colab L4 3,000 steps (1.28 CU, 16.2 min, Gate #1 rel_l2 4.36%-6.63% PASS, Gate #2 PASS, Gate #4 std ratio 0.974 PASS, with_g2 max_abs_diff=0.0): standalone all38 no_g2 MRR@25 dropped 0.10519 -> 0.08322 (-0.02197 swap; 0.08487 / -0.02032 calibrated 50/50 blend; public_np 0.14164 -> 0.09679, gnps 0.07869 -> 0.07336; [M+Na]+ 35 mols 0.11421 -> 0.09036) vs +0.030 gate. Official judge.py cube --tier dev04 INCONCLUSIVE across t1a & t1a_v2 swap/blend50: np_0_4 noref -0.0004 [-0.0015,+0.0001] (+2/-2), enveda_0_4 +0.0000, timsbench +0.0000, gnps_0_4 -0.0005, dev_0_4 -0.0005", "why_failed": "Even though internal val lifted [M+H]+ (+0.041), [M+NH4]+ (+0.030), [M+K]+ (+0.010), and timsTOF (+0.072), [M+Na]+ dropped in both internal val (0.1899 -> 0.1808) and dev04 no_g2 (35/38 mols are [M+Na]+); Orbitrap MULTIPLEX bile-acid/acyl conjugates without CE headers (35 eV default) shift [M+Na]+ intensity predictions away from diverse NP alkali fragmentation", "rule": "Do not warm-start ICEBERG 2.1 [M+Na]+ intensity weights on Orbitrap MULTIPLEX conjugate libraries; keep build/iceberg/iceberg_timstof_inten_best.pt untouched for alkali backfill", "ref": "pipeline/results/track3_w11_multiplex_iceberg/README.md"}
```
