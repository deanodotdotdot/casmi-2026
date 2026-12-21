# LCHO-04: Zero-Training Entropic Sinkhorn Optimal Transport & Mass-Matched Connected-Subgraph Pooling over Shipped `FLARE v1/v2`

- **Branch:** `exp-lcho-04-sinkhorn-flare` (Track 3, `0 CU` local CPU, `0` CASMI reads)
- **Date:** 4 December 2026
- **Verdict:** **`INCONCLUSIVE` (not kept / do not bundle)**
- **Pre-run prediction:** `np_cho_light_le348 noref +0.004` to `+0.010` (board forecast `+0.001` to `+0.002`).
- **Observed outcome:** Strict 5-fold nested OOF CLL (`w >= 0`, `0.0%` prior shrinkage) selected **`w = [0.0, 0.0]` on 5/5 outer folds and on the full-dev04 production fit** (`+0.0000 [+0.0000, +0.0000]` incremental vs `wave_d_s4_t1a_v2_t1c` across all 11 slices and all 3 modes). All 10 fixed-weight sensitivity ablations (`w = 1..6` across `v2` and `v1+v2`) were slightly negative on `np_cho_light_le348 noref` (`-0.0002` to `-0.0009`, all 95% CIs crossing `0`).

---

## 1. Method & Exact Parity Verification

We ran zero-training CPU inference (`torch.inference_mode()`, float32, autocast off, `strip_stereo = False` preserved bit-exact) over shipped `build/flare/flare_v1_last.pt` (`adduct_weights = "legacy"`) and `build/flare/flare_v2_ema.pt` (`adduct_weights = "formate_equal"`) strictly on the **Top-25 candidates** (ranked by frozen `nolib` score inside each shortlisted pure-`{C, H, O}`, `<= 350.0 Da`, `group_size >= 2` `(molecule_id, formula_key)` group across all 4 `dev04` datasets: `46,323` active rows, `11,944` Top-25 target rows, `9,559` unique SMILES, `100.0%` finite).

From each `(query_spectrum, candidate)` `[N_peaks, N_atoms]` cosine matrix $M_{i,j} = \langle p_i, a_j \rangle$, we computed:
1. **Sinkhorn Earth-Mover Score (`tau in {0.05, 0.10}`):** 12-iteration stabilized log-domain Sinkhorn-Knopp coupling $T^* = \text{Sinkhorn}(M/\tau; r=w_p, c=\mathbf{1}/N_{\text{atoms}})$ and $\langle T^*, M \rangle$.
2. **Mass-Matched Connected-Subgraph Pooling (`mean`, `top3`):** Fast bounded enumeration (`<= 512` unique connected heavy-atom subgraphs per molecule from 1-bond cuts, 2-bond cuts, and radius 1–4 BFS neighborhoods), matching fragment peaks (`m_i < precursor - 1.5 Da`) to connected subgraphs with exact neutral mass in `[m_i - 18 Da, m_i + 4 Da]` and pooling intensity-weighted best subgraph `mean` and `top-3` similarity.

Non-Top-25 rows in active groups received the finite Top-25 group mean before within-`(molecule_id, formula_key)` centering, yielding exact `0.0` delta on non-Top-25, singleton, non-shortlisted, `CHNO`/heteroatom, and `> 350.0 Da` rows.

### Parity Checks
- **`FLARE v1` vs `dev04_cube/channels/flare_v1_v2.parquet` (`n = 11,944`):** `max_abs_diff = 3.457e-05`
- **`FLARE v2` vs `dev04_cube/channels/flare_v1_v2.parquet` (`n = 11,944`):** `max_abs_diff = 3.362e-05`
- **Pure-NumPy JSON model (`lcho04_model.json`, `0` `.joblib` files):** `max_abs_diff = 0.000e+00`
- **Inactive / non-Top-25 zero-delta check:** `max_abs_diff = 0.000e+00`

---

## 2. Root-Cause Diagnosis: Standalone Top-25 MRR & Collinearity

On the `305` `np_0_4` light-CHO Top-25 groups whose answer sits inside Top-25, every post-hoc re-pooling operator is **both highly collinear with shipped `FLARE MaxSim`** (`r = 0.74–0.86`) **and strictly weaker standalone** (`-0.0110` to `-0.0411` MRR@25):

| Feature (`np_0_4` Top-25 light CHO) | Standalone Top-25 MRR | Top-1 (`n=305`) | Spearman `r(fl_v1)` | Spearman `r(fl_v2)` | Spearman `r(tot_base)` | Centered `std` |
|---|---:|---:|---:|---:|---:|---:|
| `flare_v1_maxsim` (shipped) | **`0.3065`** | `41 (13.4%)` | `1.0000` | — | — | — |
| `sinkhorn_t005_v1` | `0.2955` | `38 (12.5%)` | `0.8325` | `0.7705` | `0.4771` | `0.02051` |
| `sinkhorn_t010_v1` | `0.2933` | `37 (12.1%)` | `0.7800` | `0.7304` | `0.4358` | `0.02025` |
| `subgraph_mean_v1` | `0.2773` | `32 (10.5%)` | `0.8592` | `0.7567` | `0.5102` | `0.02145` |
| `subgraph_top3_v1` | `0.2880` | `34 (11.1%)` | `0.8494` | `0.7306` | `0.5197` | `0.02242` |
| `flare_v2_maxsim` (shipped) | **`0.3077`** | `41 (13.4%)` | — | `1.0000` | — | — |
| `sinkhorn_t005_v2` | `0.2856` | `34 (11.1%)` | `0.6735` | `0.8019` | `0.4859` | `0.01873` |
| `sinkhorn_t010_v2` | `0.2797` | `31 (10.2%)` | `0.6056` | `0.7395` | `0.4269` | `0.01845` |
| `subgraph_mean_v2` | `0.2666` | `27 (8.9%)` | `0.7236` | `0.8206` | `0.5041` | `0.01983` |
| `subgraph_top3_v2` | `0.2932` | `36 (11.8%)` | `0.7516` | `0.8258` | `0.5429` | `0.02059` |

**Physical explanation:** Shipped `FLARE v1` (`alpha = 0.295`) and `FLARE v2` (`alpha = 0.329`) already weight `Atom -> Peak` coverage at `67–70%` of `MaxSim` (which forces every heavy atom to match a peak) plus a trained global skip (`gamma = 0.136–0.153`), and `combiner_v2` already weights both channels optimally. Re-pooling the same frozen `MaxSim`-trained embeddings with entropic OT or connected-subgraph averaging degrades alignment with the trained metric space without introducing new spectral information.

---

## 3. Strict 5-Fold Nested OOF Evaluation & Null Control

### Nested OOF Fit (`np_0_4`, `fold in {'0'..'4'}`, `0%` prior shrinkage, `w >= 0`)
- All 5 outer folds (`0..4`) and the production fit selected **`w = [0.0, 0.0]`** (`base_inner_cll = 1.577136 -> 1.577136`, `n_train_groups = 314`).
- **Incremental 10,000-rep paired bootstrap vs `wave_d_s4_t1a_v2_t1c` (`noref`, `twins`, `nolib`):** exact **`+0.0000 [+0.0000, +0.0000]` (`+0/-0`)** on all 11 required slices (`np_cho_light_le348`, `np_cho`, `np_cho_heavy_gt348`, `np_0_4`, `enveda_0_4`, `enveda_light_le348`, `enveda_cho`, `timsbench`, `np_chno`, `dev_pubchem_only`, `gnps_0_4`).
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (`judge_dev04.json`):** `np_0_4 noref +0.0157 [+0.0104, +0.0215]` (`enveda_0_4 +0.0237`, `timsbench +0.0000`, `np_cho_light_le348 +0.0221`), bit-exact with `wave_d_s4_t1a_v2_t1c`.

### 5-Seed Within-`(molecule_id, formula_key)` Shuffled Null Control
- **OOF delta (`w = 0`):** `mean_np_cho_light_le348_noref = +0.000000`, `mean_np_0_4_noref = +0.000000 <= +0.0002` (**PASS**).
- **Non-zero fixed-weight probe (`w = 2.0` on `0.5 * sinkhorn_t005_v2 + 0.5 * subgraph_mean_v2`):** `mean_np_cho_light_le348_noref = -0.000980`, `mean_np_0_4_noref = -0.000300 <= +0.0002` (**PASS**).

### Fixed-Weight Sensitivity Ablations (Incremental vs `wave_d_s4_t1a_v2_t1c`, `noref`)

| Ablation | `np_cho_light_le348` (`n=335`) | `+/-` | `enveda_0_4` (`n=168`) | `timsbench` (`n=17`) |
|---|---:|---:|---:|---:|
| `sinkhorn_t005_v2` (`w=1.0`) | `-0.0002 [-0.0017, +0.0012]` | `+1/-2` | `+0.0000` | `+0.0000` |
| `sinkhorn_t005_v2` (`w=3.0`) | `-0.0002 [-0.0017, +0.0013]` | `+3/-6` | `+0.0000` | `+0.0000` |
| `sinkhorn_t005_v2` (`w=6.0`) | `-0.0008 [-0.0027, +0.0010]` | `+7/-12` | `+0.0000` | `+0.0000` |
| `sinkhorn_t010_v2` (`w=3.0`) | `-0.0003 [-0.0018, +0.0012]` | `+2/-5` | `+0.0000` | `+0.0000` |
| `subgraph_mean_v2` (`w=1.0`) | `-0.0002 [-0.0017, +0.0012]` | `+1/-2` | `+0.0000` | `+0.0000` |
| `subgraph_mean_v2` (`w=3.0`) | `-0.0004 [-0.0024, +0.0014]` | `+4/-6` | `+0.0000` | `+0.0000` |
| `subgraph_top3_v2` (`w=3.0`) | `-0.0004 [-0.0017, +0.0006]` | `+5/-5` | `+0.0000` | `+0.0000` |
| `sinkhorn_t005_v1+v2` (`w=3.0`) | `-0.0007 [-0.0026, +0.0010]` | `+3/-7` | `+0.0000` | `+0.0000` |
| `subgraph_mean_v1+v2` (`w=3.0`) | `-0.0009 [-0.0031, +0.0011]` | `+5/-7` | `+0.0000` | `+0.0000` |
| `comb_t005_mean_v1+v2` (`w=3.0`) | `-0.0009 [-0.0031, +0.0011]` | `+4/-7` | `+0.0000` | `+0.0000` |

---

## 4. Proposed Graveyard Entry (for Integrator)

```json
{"id":"lcho-04-sinkhorn-flare-04dec","date":"2026-12-04","track":"track3","idea":"Zero-training entropic Sinkhorn OT (tau=0.05/0.10, 12 iters) and mass-matched connected-subgraph pooling over shipped FLARE v1/v2 peak-atom matrices on Top-25 light CHO <=350 Da isomers","verdict":"INCONCLUSIVE","evidence":"0-CU CPU run on all 11,944 dev04 Top-25 light-CHO rows (100% finite, strip_stereo=False, FLARE v1/v2 cube parity 3.4e-5): strict 5-fold nested OOF CLL selected w=[0,0] on 5/5 folds (+0.0000 vs wave_d_s4_t1a_v2_t1c); 10/10 fixed-weight ablations were negative on np_cho_light_le348 noref (-0.0002 to -0.0009, all 95% CIs crossing 0); standalone Top-25 MRR@25 (n=305) was 0.2666-0.2955 vs shipped FLARE v1/v2 MaxSim 0.3065/0.3077","why_failed":"Shipped FLARE v1/v2 already weight Atom->Peak coverage at 67-70% of MaxSim; post-hoc OT or subgraph re-pooling of the same frozen MaxSim-trained cosine matrix is highly collinear (Spearman r=0.74-0.86) and strictly weaker standalone than the trained MaxSim objective","rule":"Do not apply zero-training post-hoc Sinkhorn OT or connected-subgraph re-pooling on top of frozen FLARE v1/v2 MaxSim matrices expecting light-CHO isomer gains","ref":"pipeline/results/lcho_sinkhorn_flare/README.md"}
```
