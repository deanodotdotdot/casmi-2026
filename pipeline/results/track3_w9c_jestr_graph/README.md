# W9-C Pilot (Track 3 Idea #42): JESTR-Style Pure-PyTorch 2D Molecular-Graph Contrastive Structure Tower

**Verdict:** **`DROP`** (do **NOT** scale up to a 6-epoch / 16k-step run).
**Branch:** `exp-w9c-jestr-graph` | **Compute:** `2.88 CU` billed on Colab L4 (`w9c-jestr-l4-r5`, 3 epochs / 8,000 steps; `1.53 CU` training script time + upload/pre-embed overhead) + `0.0 CU` CPU evaluation (`0` CASMI files read).

## 1. Hypothesis & Training Health
- **Hypothesis:** Aligning a clean-room 100% pure-PyTorch 6-layer 2D Graphormer structure tower (`JestrGraphTower`, 12.52M params, zero `torch_geometric`, `strip_stereo=False`) directly to frozen, pre-cached `ranker_v2_v2_B_best_ema.pt` spectrum embeddings (`d = 1024`) with same-formula CHO regioisomer hard-negative InfoNCE resolves folded Morgan-4096 collisions and lifts `np_cho >= +0.0100` and `enveda_0_4 >= +0.0030` inside the full `dev04_cube` stack.
- **Data & Anti-Leakage ([`leakage_audit.json`](leakage_audit.json)):** `345,770` training spectra (`185,771` real incl. `37,967` real CHO; `159,999` GLACIER v1 sim incl. `120,000` sim CHO), `59,361` same-formula hard-negative pools (`uint64` formula keys), `1,340,159` structures filtered on BOTH `molecule_key[:14]` and freshly computed RDKit `smiles_ik14` (`3` tautomer aliases removed; **`0` leakage hits** across all checks, `casmi_files_read=0`).
- **Training & ML/DL Health Gates ([`jestr_graph_pilot_best_ema.record.json`](jestr_graph_pilot_best_ema.record.json)):** **`all_gates_ok = True`**.
  - Unseen `val_panel` (`n = 829` / `cho = 393`): Epoch 1 `0.5822 / 0.4466` -> Epoch 2 `0.6619 / 0.5371` -> Epoch 3 **`0.6773 / 0.5507`** (`val_hit1 = 52.8%`, `val_cho_hit1 = 36.9%`).
  - Gate #1: `blocks rel_l2 = 0.5512`, `proj rel_l2 = 0.8758`.
  - Gate #2: `T = 0.04436` in `[0.01, 0.20]` (`18.1%` lower headroom >= `5%`), `dead_embeddings = []`.

## 2. Gate #4 Calibration, Orthogonality & Standalone MRR@25 (`dev04_cube`)
From [`dev04_eval_summary.json`](dev04_eval_summary.json) (`337,406` shortlisted rows; `71,491` on `np_cho`):
- **Score-scale ratio (Gate #4):** On `np_cho`, `jestr_std = 0.1282` vs `cos_B_ema_std = 0.0491` (`2.61×`), `cos_ens4_mean_std = 0.1049` (`1.22×`), `flare_v2_std = 0.0525` (`2.44×`) -> per-query z-scoring is mandatory before blending.
- **Collinearity (NOT orthogonal):** On `np_cho`, Pearson `r = 0.7869` vs `cos_ens4_mean`, `r = 0.7065` vs `cos_B_ema`, `r = 0.7092` vs `flare_v2_score_fe`.
- **Standalone MRR@25 (shortlist):**

| Slice (`dev04`) | N | `cos_jestr_graph` (`stereo=False`) | `cos_jestr_graph` (`nostereo`) | `cos_B_ema` | `cos_ens4_zscore` | `flare_v2` |
|---|---:|---:|---:|---:|---:|---:|
| `dev_0_4` | 3,370 | 0.3158 | 0.2236 | 0.2965 | 0.3561 | 0.3476 |
| `np_0_4` | 1,029 | 0.2641 | 0.1982 | 0.3511 | 0.4001 | 0.3320 |
| `enveda_0_4` | 168 | 0.2828 | 0.2040 | 0.3810 | 0.4593 | 0.3463 |
| `timsbench` | 17 | 0.1834 | 0.1433 | 0.3195 | 0.3918 | 0.3448 |
| `np_cho` | 717 | 0.2556 | 0.1944 | 0.3417 | 0.3924 | 0.3143 |
| `dev_pubchem_only` | 501 | **0.4671** | **0.3255** | 0.3151 | 0.3832 | 0.5177 |

## 3. Full-Stack `dev04_cube` Paired 10,000-Rep Bootstrap Results

### A. Official `judge.py cube --tier dev04` vs `wave_d_s4_t1a`
Records: [`judge_dev04_zblend.json`](judge_dev04_zblend.json), [`judge_dev04_zblend_nostereo.json`](judge_dev04_zblend_nostereo.json), [`dev04_eval_summary.json`](dev04_eval_summary.json).

| Method vs `wave_d_s4_t1a` | Mode | `enveda_0_4` | `np_cho` | `np_0_4` | `timsbench` | `dev_pubchem_only` | `dev_0_4` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `zscore_mean` 5th ranker | `noref` | **-0.0107** `[-0.0233,-0.0007]` | -0.0017 `[-0.0068,+0.0032]` | -0.0006 `[-0.0046,+0.0032]` | -0.0392 `[-0.1078,+0.0000]` | +0.0048 `[+0.0001,+0.0098]` | +0.0008 `[-0.0008,+0.0024]` | **`DROP`** |
| `zscore_mean` 5th ranker | `twins` | +0.0005 `[+0.0000,+0.0015]` | -0.0007 `[-0.0049,+0.0035]` | +0.0001 `[-0.0031,+0.0031]` | -0.0294 `[-0.0882,+0.0000]` | +0.0043 `[-0.0002,+0.0091]` | +0.0009 `[-0.0005,+0.0023]` | — |
| `zscore_mean` 5th ranker | `nolib` | **-0.0126** `[-0.0268,-0.0020]` | -0.0039 `[-0.0096,+0.0014]` | -0.0021 `[-0.0065,+0.0020]` | -0.0392 `[-0.1078,+0.0000]` | +0.0055 `[+0.0005,+0.0109]` | +0.0006 `[-0.0013,+0.0024]` | — |
| `zscore_mean` (`nostereo`) | `noref` | **-0.0110** `[-0.0238,-0.0010]` | -0.0015 `[-0.0068,+0.0036]` | -0.0005 `[-0.0046,+0.0034]` | -0.0392 `[-0.1078,+0.0000]` | **-0.0013** `[-0.0059,+0.0028]` | -0.0009 `[-0.0027,+0.0007]` | **`DROP`** |
| 5-fold OOF `w>=0` (`mean_w=0.8`) | `noref` | **-0.0139** `[-0.0285,-0.0027]` | -0.0033 `[-0.0105,+0.0041]` | -0.0028 `[-0.0081,+0.0025]` | -0.0098 `[-0.0294,+0.0000]` | +0.0132 `[+0.0039,+0.0222]` | +0.0020 `[-0.0008,+0.0048]` | **`DROP`** |

### B. Incremental vs `wave_d_s4_t1a_v2_t1c` (Current-Best Order Stack)

| Method vs `wave_d_s4_t1a_v2_t1c` | Mode | `enveda_0_4` | `np_cho` | `np_0_4` | `timsbench` | `dev_pubchem_only` | `dev_0_4` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `zscore_mean` 5th ranker | `noref` | -0.0039 `[-0.0115,+0.0000]` | -0.0027 `[-0.0074,+0.0016]` | -0.0012 `[-0.0048,+0.0021]` | -0.0392 `[-0.1078,+0.0000]` | +0.0065 `[+0.0015,+0.0121]` | +0.0014 `[-0.0002,+0.0031]` | `INCONCLUSIVE` / Pilot **`DROP`** |
| `zscore_mean` 5th ranker | `twins` | +0.0000 `[-0.0007,+0.0009]` | -0.0012 `[-0.0051,+0.0023]` | +0.0002 `[-0.0028,+0.0031]` | -0.0294 `[-0.0882,+0.0000]` | +0.0059 `[+0.0011,+0.0112]` | +0.0016 `[+0.0002,+0.0032]` | — |
| `zscore_mean` 5th ranker | `nolib` | -0.0059 `[-0.0151,+0.0003]` | **-0.0049** `[-0.0098,-0.0002]` | -0.0023 `[-0.0060,+0.0013]` | -0.0392 `[-0.1078,+0.0000]` | +0.0072 `[+0.0019,+0.0131]` | +0.0011 `[-0.0008,+0.0030]` | — |
| `zscore_mean` (`nostereo`) | `noref` | -0.0042 `[-0.0119,+0.0000]` | -0.0016 `[-0.0063,+0.0028]` | -0.0001 `[-0.0036,+0.0034]` | -0.0392 `[-0.1078,+0.0000]` | **-0.0010** `[-0.0056,+0.0032]` | -0.0003 `[-0.0019,+0.0013]` | Pilot **`DROP`** |
| 5-fold OOF `w>=0` (`mean_w=0.6`) | `noref` | -0.0070 `[-0.0168,+0.0002]` | -0.0001 `[-0.0071,+0.0070]` | -0.0009 `[-0.0060,+0.0043]` | -0.0098 `[-0.0294,+0.0000]` | +0.0121 `[+0.0038,+0.0202]` | +0.0031 `[+0.0006,+0.0057]` | Pilot **`DROP`** |

## 4. Root-Cause Analysis & Scale-Up Recommendation
1. **Do NOT scale up to a 6-epoch / 16k-step L4/A100 run.**
2. **Frozen-target ceiling:** Training a 2D graph tower against frozen `ranker_v2_v2_B` spectrum embeddings cannot surpass what `ranker_v2_v2_B` itself encodes (`cos_B_ema` beats `cos_jestr_graph` by `+0.086` to `+0.136` MRR@25 on `np_cho`, `enveda_0_4`, and `timsbench`), and yields high collinearity (`r = 0.787` with `cos_ens4_mean`).
3. **PubChem stereo-mark artifact (`dev_pubchem_only`):** Just as in `flare-cross-stoich-03dec` (#40), 100% of the apparent `dev_0_4` / `dev_pubchem_only` gain (`+0.0065` -> `-0.0010` under `strip_stereo=True`; standalone `0.4671` -> `0.3255`) comes from PubChem stereo-mark presence/absence shortcuts, which actively regress real natural products (`enveda_0_4`, `np_cho`, `timsbench`).

## 5. Proposed `graveyard.jsonl` Entry
```json
{"id": "w9c-jestr-graph-03dec", "date": "2026-12-03", "branch": "exp-w9c-jestr-graph", "track": "track3", "idea_num": 42, "verdict": "DROP", "cu_spent": 2.88, "summary": "Pure-PyTorch 6-layer 2D Graphormer structure tower (12.5M params) aligned to frozen ranker_v2_v2_B spectrum embeddings (345.8k spectra, 3 epochs / 8k steps, all ML/DL health gates passed) lags cos_B_ema by -0.086 to -0.136 standalone MRR@25 on real NP slices, correlates r=0.787 with ens4 on np_cho, and regresses enveda_0_4 (-0.0107 vs t1a, -0.0039 vs t1a_v2_t1c) and np_cho (-0.0017 / -0.0027); 100% of dev_pubchem_only lift (+0.0065 -> -0.0010) is a stereo-mark artifact. Do not train a 2D graph structure tower against a frozen Morgan-FP-trained spectrum encoder.", "record": "pipeline/results/track3_w9c_jestr_graph/dev04_eval_summary.json"}
```
