# W9-A Results: Track 3 Idea #39 Stage-2 Pilot (Multi-Adduct GLACIER v2 50k Hard-CHO Pack + Warm-Start Ranker v2 B & FLARE v2)

- **Verdict:** **`DROP`** (do NOT scale to 200k–800k GLACIER v2 pack)
- **Branch:** `exp-w9a-g2pack-pilot`
- **Track:** Track 3 (Idea #39 Stage-2 Pilot)
- **CASMI files read:** `0` | **Production files modified:** `0`
- **Colab GPU spend:** Step 1 (`200,000` GLACIER v2 simulated spectra across 2 shards) + Step 2a (`flare_v2` L4, `1.68 CU`, 2,500 steps) + Step 2b (`ranker_b` L4, `3.05 CU` incl. upload, 2,969 steps).

---

## 1. Training Health Gates (Both Models Passed Pre-Eval Health Checks)

| Model | Gate #1 (`rel_l2 >= 1%`) | Gate #2 (Scalars & Embeddings) | NaNs | Gate #4 (`dev04` std skew `<= 1.25x`) |
|---|---|---|---|---|
| `ranker_b_g2pilot_ema.pt` | **PASS** (`spec_cond=9.71%`, `mol_encoder=3.91%`, `spec_backbone=0.046%`) | **PASS** (`T=0.01046` in `[0.005, 0.25]`, `inst_tims=0.3088`, `inst_sim=0.2777`, all 7 grad flows `True`) | `0` | **PASS** (`0.044889` vs `0.044494`, `1.0089x`) |
| `flare_v2_g2pilot_ema.pt` | **PASS** (`spec_cond=8.81%`, `scorer=3.41%`, `mol_graphormer=1.70%`, `spec_backbone=0.085%`) | **PASS** (`scale=89.75` in `[1, 150]`, `alpha=0.3263`, `gamma=0.1446`, `inst_sim=0.1698`, all 7 grad flows `True`) | `0` | **FAIL raw** (`0.055314` vs `0.039115`, `1.4141x`; variance-matched in blends) |

---

## 2. Official `dev04_cube` Results (`judge.py cube --tier dev04 --baseline wave_d_s4_t1a`)

Pre-registered pilot gate: `verdict == KEEP`, `np_cho noref >= +0.0080`, `enveda_0_4 noref >= +0.0030`, `np_chno >= -0.0050`, `timsbench >= 0.0`.

| Variant | Primary? | Verdict | `np_cho` (`noref`) | `enveda_0_4` (`noref`) | `timsbench` (`noref`) | `np_0_4` (`noref` / `twins`) | `dev_pubchem_only` (`noref`) |
|---|---|---|---|---|---|---|---|
| **`ranker_ens5_vm`** | **PRIMARY** | **DROP** | `-0.0024 [-0.0071, +0.0021]` | **`-0.0116 [-0.0240, -0.0017]`** | `-0.0098 [-0.0294, +0.0000]` | `-0.0028` / `-0.0013` | `-0.0001` |
| `ranker_replaceB_vm` | diag | DROP | `-0.0023 [-0.0072, +0.0026]` | `-0.0093 [-0.0209, -0.0003]` | `-0.0098 [-0.0294, +0.0000]` | `-0.0027` / `-0.0017` | `+0.0002` |
| `ranker_added_oof_vm` (`w=0.3`) | diag | DROP | `-0.0016 [-0.0074, +0.0042]` | `-0.0117 [-0.0241, -0.0018]` | `-0.0098 [-0.0294, +0.0000]` | `-0.0027` / `-0.0020` | `-0.0008` |
| `ranker_ens5_t2q_vm` (`timsTOF->QTOF`) | diag | DROP | `-0.0022 [-0.0069, +0.0023]` | `-0.0116 [-0.0240, -0.0017]` | `+0.0000` | `-0.0026` / `-0.0013` | `-0.0015` |
| **`flare_blend50_vm`** | **PRIMARY** | **DROP** | `-0.0030 [-0.0076, +0.0011]` | **`-0.0077 [-0.0191, -0.0002]`** | `+0.0000` | `-0.0028` / `-0.0010` | `+0.0056` |
| `flare_replace_vm` | diag | DROP | `-0.0042 [-0.0108, +0.0018]` | `-0.0180 [-0.0347, -0.0047]` | `+0.0000` | `-0.0054` / `-0.0024` | **`+0.0078 [+0.0003, +0.0155]`** |
| `flare_added_oof_vm` (`w=0.3–0.5`) | diag | DROP | `-0.0011 [-0.0052, +0.0025]` | `-0.0074 [-0.0188, -0.0002]` | `+0.0000` | `-0.0016` / `-0.0008` | `+0.0066` (`+0.0083 nolib`) |
| **`joint_ens5_blend50_vm`** | **PRIMARY** | **DROP** | `-0.0036 [-0.0088, +0.0012]` | **`-0.0131 [-0.0273, -0.0030]`** | `+0.0000` | `-0.0036` / `-0.0020` | `+0.0034` |
| `joint_added_oof_vm` | diag | DROP | `-0.0036 [-0.0096, +0.0021]` | `-0.0151 [-0.0298, -0.0032]` | `+0.0000` | `-0.0042` / `-0.0027` | `+0.0024` |

*(Note: `dev04_cube` baseline is `wave_d_s4_t1a`; `lib_t1a_v2` / `aprior` channels for `wave_d_s4_t1a_v2_t1c` are not installed in `dev04_cube/channels/`, and all 3 pre-registered primary variants fail decisively against `wave_d_s4_t1a`.)*

---

## 3. Root-Cause Diagnosis & Takeaways

1. **`timsTOF` instrument token (`row 0`) was 100% synthetic `enveda-180` in leak-free replay:** Because every non-`e180` `timsTOF` row in `combined.parquet` belongs to the banned `gnps_timstof_stress` dev dataset, all `50,000` `timsTOF` replay spectra were synthetic `enveda-180`. On standalone `enveda_natural_products`, remapping `timsTOF->QTOF` jumped raw MRR by **`+0.0494`** on `ranker_b` (`0.4117 -> 0.4611`) and **`+0.0129`** on `flare_v2` (`0.3123 -> 0.3252`), and recovered `timsbench` from `-0.0098` to `+0.0000`.
2. **Even with `timsTOF->QTOF` override, full-stack `enveda_0_4` (`-0.0116`) and `np_cho` (`-0.0022`) still regressed:** Warm-start fine-tuning on a 1/3 GLACIER v2 simulated pack (domain linear AUC `0.9555` vs real spectra) + 2/3 real replay shifted the shared DreaMS/molecule representation away from real timsTOF natural products.
3. **Genuine positive sub-slice signal in FLARE v2 (`dev_pubchem_only +0.0078`, `np_cho_heavy_gt348 +0.0030` `noref` / `+0.0055` `nolib`, `gnps_0_4 +0.0032`):** The 50k hard-CHO COCONUT pack DID help heavy CHO (`>348 Da`) and PubChem-only queries in FLARE v2, but caused larger regressions on light CHO (`<=348 Da`: `-0.0057` to `-0.0101`) and `enveda_0_4` (`-0.0074` to `-0.0180`). Scaling the same warm-start recipe to 200k–800k GLACIER v2 spectra is NOT justified.
4. **Stereo check (`enveda`):** `ranker_b` `nostereo` MRR = `0.4117` (exact tie with `default = 0.4117`).

---

## 4. Proposed `pipeline/docs/graveyard.jsonl` Entry

```json
{"id": "w9a-g2pack-50k-pilot-03dec", "date": "2026-12-03", "track": "track3", "branch": "exp-w9a-g2pack-pilot", "verdict": "DROP", "summary": "50k COCONUT 2.0 (35k CHO + 15k CHNO/other) x 4-spectrum GLACIER v2 pack (200k sim spectra) + 1:2 sim:real warm-start retrain of ranker_v2_v2_B and flare_v2_ema with separated simulated_timsTOF token (ID 7) and e180<=25% replay passed all training health gates but failed dev04_cube (ranker_ens5_vm np_cho -0.0024, enveda -0.0116; flare_blend50_vm np_cho -0.0030, enveda -0.0077; joint_ens5_blend50_vm np_cho -0.0036, enveda -0.0131; even timsTOF->QTOF override kept ranker enveda -0.0116). Do not scale GLACIER v2 warm-start retrain to 200k-800k."}
```

## 5. Artifacts
- Manifest & anti-leakage proof: `manifest_stats.json` (`0` banned overlaps, `0` CASMI reads)
- Training health records: `ranker_b_g2pilot_ema.record.json`, `flare_v2_g2pilot_ema.record.json`
- Official `judge.py cube --tier dev04` records: `judge_cube_dev04_ranker.json`, `judge_cube_dev04_ranker_t2q.json`, `judge_cube_dev04_flare.json`, `judge_cube_dev04_joint.json`
- Structured summary: `summary.json`
