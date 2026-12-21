# Wave 18 Class 2A Experiment 2: FIORA-timsTOF Bond-Cleavage Forward Simulator (`w18-c2a-fiora-timstof`)

**Verdict: DROP.** We built, trained, and evaluated a pure-PyTorch bond-cleavage forward MS/MS simulator (`FIORA-timsTOF`, `9.97M` parameters, zero `torch_geometric` dependency) on `799,458` real measured spectra across all 10 competition adducts with zero `dev04` IK14 overlap and zero `dev04` non-empty Murcko-scaffold overlap. The model learned genuine, prior-free fragmentation physics (`model_health.py PASS`, `P3 blind = 0.0`, `P3 stereo = 0.0`, `P2 twin swap PASS`, Enveda close-isomer AUC `0.8117`, `methyl_methoxy_position` AUC `0.7448`, TIMS Bench standalone MRR `0.3150`, and `+0.0137` to `+0.0164` MRR on unannotated `Class2B_unannot`). However, it did not improve the production `0.492` or `0.494` stacks: `orth_s0_scorecard` on `S_sel` returned `gate_stage0.go = false` (`B_full` native union `+0.00308 nats [-0.00333, +0.01063]`, `p = 0.194`), nested 5-fold OOF on `dev04_cube` chose weight `0.0` on all 5 folds on both `0.492` and `0.494` (uniform positive weights lower Enveda by `-0.00615` to `-0.02906`), and `boardsim_ac dev_2_3` (`m7_probes.json`) showed no statistically significant 5-class board gain (`+0.00061 [-0.00076, +0.00197]` on `0.492` and `+0.00092 [-0.00001, +0.00207]` on `0.494` at `w = 0.05`; negative at `w >= 0.15`). No production integration or `main` changes are proposed.

## Hypothesis and architecture

Forward MS/MS simulation (`SMILES -> predicted peaks -> spectral match`) has zero candidate-prior leakage (`P3 blind == 0.0`). In the current pipeline, `GLACIER v2` (a formula-DAG Graphormer) is the strongest neural channel (`+0.1341 nats` vs `B_full`), but it operates on coarse subformulas rather than specific bond cuts, weakens on `methyl_methoxy_position` (`0.728`) and `hydroxyl_position` (`0.799`), and has zero native coverage on `[M+Na]+` and `[M+K]+`.

We implemented `pipeline/fiora_timstof/` (inspired by upstream FIORA, MIT license, archived in `build/fiora/downloads/fiora_repo/`, with zero NIST data and zero `torch_geometric` dependencies):

- **Stereo-free bond-cleavage enumerator (`chemistry.py`):** Canonicalizes every input SMILES with stereochemistry removed (`strip_stereo`), then deterministically enumerates up to `128` fragments per molecule: 1-bond acyclic cleavages (both sides), 2-bond same-ring cuts (retro-Diels-Alder and cross-ring cleavages), 2-bond acyclic middle-core cuts, and 18 formula-checked parent small neutral losses (`-H2O`, `-2H2O`, `-CO`, `-CO2`, `-CH3`, `-OCH3`, `-CH3OH`, `-NH3`, `-C2H4`, `-C2H2O`, `-HCOOH`, `-CH3COOH`, `-hexose`, `-deoxyhexose`, `-pentose`, `-glucuronide`, `-SO3`, `-H3PO4`). Each fragment predicts `3` adduct-specific ion-carrier channels across `5` H-transfer shifts (`-2H, -H, 0, +H, +2H`), plus a dedicated precursor survival slot.
- **Pure-PyTorch Edge-GINE + Fragment Competition Transformer (`model.py`):** `9,965,280` parameters (`d_model = 288`, `d_frag = 256`, `6` structure Edge-GINE layers + `2` FiLM-conditioned Edge-GINE layers using `index_add_`, exact 128-bit subgraph mask pooling via `torch.bmm`, loss-specific atom attention pooling for neutral losses, and `2` Pre-LN Fragment Competition Transformer layers). Conditioned explicitly on all 10 competition adducts plus `unknown` (`11` tokens), instrument class (`timsTOF`, `Orbitrap`, `QTOF`, `other`, `unknown`), collision-energy kind (`missing`, `single`, `stepped`), and Fourier-encoded continuous collision energy (`eV`).
- **Differentiable spectral loss:** Exact `Cos_sqrt + EntSim (JSD) + Cos_lin` computed in `fp32` (`80%` fragment-only below `precursor_mz - 1.5 Da` + `20%` full spectrum including precursor survival), summing degenerate/symmetric cleavage probabilities onto their closest matched measured peak within `max(0.01 Da, 15 ppm)` before taking `sqrt` and entropy.

## Leak-free training pack and training run

- **Pack (`pack_manifest.json`, built locally at `0` CU, `0` CASMI reads):** `225,281` unique stereo-free molecules (`215,768` train / `9,513` scaffold-held-out val) and `799,458` cleaned real measured spectra (`449,458` non-`e180` + `350,000` `e180`; zero simulated spectra; zero NIST) from `combined.parquet`, `metasci_clean.parquet`, and `iimn_propagated_pack.parquet`.
- **Anti-leakage verification:** `0` IK14 overlap with the full `15,953`-key ban union (both source keys and freshly recomputed RDKit IK14), `0` non-empty Murcko-scaffold overlap with all `12,073` `dev04` answers (`31,365` molecules dropped across `6,405` `dev04` scaffolds), and `0` Murcko-scaffold overlap between train and val.
- **Phase 0 Kill-Gate (Colab A100, `5` epochs, `phase0_report.json`):** `val_cos_frag = 0.6069`, `val_ent_frag = 0.5791`, `model_health.py PASS` (`min_rel_l2 = 0.0477`). Enveda standalone hybrid MRR reached `0.3273` (`entropy = 0.3408`, passing `>= 0.30`; native `timsTOF` token beat `unknown` by `+0.0214`), Public NP reached `0.3470` (`Spearman r = 0.722` vs `GLACIER v2`), TIMS Bench cosine reached `0.3145` (beating `GLACIER v2` `0.2967`), and a naive `75/25` same-formula blend gained `+0.0135` on Enveda and `+0.0089` on Public NP over `GLACIER v2` alone. Phase 0 passed GO.
- **Full training (Colab A100, `30` epochs total, `train_summary.json`):** Continued from `ep05` with cosine LR (`1e-3 -> 1e-5`), strict `e180 <= 22%` per epoch (`<= 18%` with `timsTOF`/`QTOF` natural-product upweighting in epochs `26..30`), and conditioning dropout (`5%` adduct, `15%` instrument, `15%` CE). Held-out-scaffold validation improved monotonically to Epoch 30 (`best == ep30`: `val_loss = 0.3750`, `val_cos_frag = 0.6248`, `val_ent_frag = 0.5993`, `tr_cos_frag = 0.6987`).
- **Final checkpoint artifact (kept locally in worktree `build/`, NOT installed to `main`):**
  - `build/w18_c2a_fiora_timstof/final/fiora_timstof_best.pt` (`80,350,860` bytes, SHA-256 `8a5af7222585ffe221d76274086a59f5dbefe2e7a1f222406d81227f3563b9c8`).
  - `model_health.py`: **PASS** (`fiora_timstof_best.record.json`, all `16` tracked modules moved `>= 0.1044`, every conditioning embedding token including `unknown` has non-zero norm, zero clamped scalars).
  - Colab A100 session `w18-c2a-fiora-timstof` was terminated immediately after downloading artifacts (`~15–18 CU` estimated across Phase 0, Phase 1, and full `3,370`-molecule scoring, within the `<= 28 CU` budget).

## Standalone performance, purity, and `S_sel` orthogonal scorecard

Standalone MRR across all `3,370` `dev04_cube` molecules (`eval_full_report.json`):

| Dataset (`n`) | FIORA-timsTOF `u3` hybrid | FIORA-timsTOF `u16` hybrid | `GLACIER v2` (`bf`) | Median Spearman `r` (`u3`) | `GLACIER v2` misses rescued (`u3` / `u16`) |
|---|---:|---:|---:|---:|---|
| Enveda natural products (`168`) | `0.3597` | `0.3667` | `0.5389` | `0.790` | `42/103` (`41%`) / `45/103` (`44%`) |
| TIMS Bench plant standards (`17`) | **`0.3150`** | `0.2554` | `0.2967` | `0.665` | `7/15` (`47%`) / `7/15` (`47%`) |
| Public natural products (`844`) | `0.3487` | `0.3733` | `0.4755` | `0.702` | `207/518` (`40%`) / `218/518` (`42%`) |
| GNPS timsTOF stress (`2,341`) | `0.3888` | `0.3885` | `0.4817` | `0.700` | `467/1,118` (`42%`) / `465/1,118` (`42%`) |

On the `38` pure `GLACIER`-absent `[M+Na]+`/`[M+K]+`-only `dev04` molecules, `FIORA-timsTOF` beat `ICEBERG 2.1 timsTOF` on GNPS (`0.1227` `u3` / `0.1269` `u16` vs `0.0787`, `n = 22`) and matched it on Public NP (`0.1410` `u3` / `0.1425` entropy vs `0.1416`, `n = 16`).

**Purity and `orth_s0_scorecard` on `S_sel` (`s_sel_scorecard_fiora_u3_hybrid.json`, `2,052` mols, `155,856` rows, `S_conf` never loaded, `0` CASMI reads):**

- **P3 blind:** exact `0.0` (`AUC = 0.5000`, **PASS**).
- **P3 stereo invariance:** exact `0.0` max abs diff in `fp32` (`6.6e-8` cross-batch-size diff; **PASS**). *(Note: during `bf16` GPU scoring, batch-padding differences produced up to `0.0139` numeric drift; `scoring.py` now defaults to `use_amp=False` for exact `fp32` inference invariance.)*
- **P2 twin swap:** **PASS** (`85.7%` of `77` Public NP pairs positive, `mean_T = +0.2808 [+0.2089, +0.3603]`; `67.2%` of `436` GNPS pairs positive).
- **Training exposure (`exposure_did_vs_flare_v2`):** `mean_dz = +0.0457 z [-0.0547, +0.1513]` (`shift_signal = +0.0356 z [-0.0299, +0.0963]`, statistically indistinguishable from zero; strict `ci_hi <= +0.10` fails only on interval width across `1,074` seen rivals vs `152,251` unseen rivals).
- **Axis A close-isomer tautomer-clean AUC:** `0.8117` on Enveda (`1,269` pairs), `0.7801` on Public NP (`5,675` pairs), `0.7573` on GNPS (`6,979` pairs), `0.7448` on `methyl_methoxy_position` (`3,916` pairs, above `GLACIER v2`'s `0.728`), `0.7323` on `hydroxyl_position` (`1,059` pairs), `0.8838` on `double_bond_position` (`241` pairs). Standalone OOF same-formula ΔNLL is `1.4854 nats` on Enveda (`33.8%` of `log K`) and `1.3883 nats` on `np_eq`.
- **Axis B orthogonality:** `1 - R²_nl(B_full) = 0.5353`, `1 - R²_nl(B_neural) = 0.5649`, Cohen's kappa vs `glacier_v2_bf = 0.2968`, `B_neural` effective rank rises `2.83 -> 3.13` (participation ratio) and `3.82 -> 4.34` (Shannon rank). Replacing `glacier_v2_bf` with `FIORA-timsTOF` loses `-0.0960 nats [-0.1367, -0.0623]`.
- **Axis C decisive gate (`gate_stage0.go = false`, `axis_c_go = false`):**
  - `B_full | native | S` union (`np_eq`): `+0.003079 nats [-0.003327, +0.010625]` (`p = 0.194`, **FAIL** `ci_lo > 0`). Per dataset: Enveda `+0.005769 [-0.005687, +0.018720]`, **TIMS Bench `+0.025295 [+0.003336, +0.050745]`** (`p = 0.013`), Public NP `+0.000390 [-0.006437, +0.006998]`, GNPS `+0.002171 [-0.001639, +0.006175]`.
  - `B_full | rank_normal | S` union (`np_eq`): `+0.011232 nats [-0.006617, +0.029912]` (**FAIL** `ci_lo > 0`).
  - `B_spec | native | S` union (`np_eq`): `+0.002345 nats [-0.003369, +0.007802]` (**FAIL** minimum threshold).
  - Knockoff check: `+0.011232` vs `q95 = 0.000881` (`12.7×`, **PASS**).
  - `P1` spectrum-centered `B_full | native | S*` (`np_eq`): `-0.000681 [-0.003073, +0.001446]` (**FAIL**).

## Nested 5-fold OOF `dev04_cube` evaluation (`stdR == 1.0`, `0%` prior shrinkage)

Evaluated with `eval_all.py` (`flare_v1` intact, `w >= 0`, no prior refit, `timsbench` 100% zero-shot holdout, `0` CASMI reads) across all `7` scored variants (`u3_hybrid`, `u16_hybrid`, `u3_entropy`, `u3_cosine`, `u3_hybrid_m204060`, `u3_hybrid_inst_qtof`, `u16_entropy`). On **`fiora_u3_hybrid`**, nested 5-fold OOF chose **`w = 0.0` on 5/5 folds** on both `0.492` (`wave_d_s4_t1a_v2_t1c + W13-C1 w=0.015`) and `0.494` (`+ F7-AnaCross w=0.25`):

### Exact unrounded `dev04_cube` paired deltas for `fiora_u3_hybrid` (`dev04_oof_fiora_u3_hybrid.json`)

| Stack / Arm | Mode | `enveda_0_4` (`168`) | `timsbench` (`17`) | `public_np_0_4` (`844`) | `gnps_0_4` (`2,341`) | `dev_pubchem_only` (`501`) |
|---|---|---|---|---|---|---|
| `0.492` + OOF (`w=0.0` 5/5) | `noref`/`twins`/`nolib` | `+0.000000` (`0/0/168`) | `+0.000000` (`0/0/17`) | `+0.000000` (`0/0/844`) | `+0.000000` (`0/0/2341`) | `+0.000000` (`0/0/501`) |
| `0.492` + fixed `w=0.15` | `noref` | `-0.013265 [-0.027550, -0.002125]` (`1/9/158`) | `+0.000000` (`0/0/17`) | `-0.004777 [-0.011201, +0.001391]` (`55/57/732`) | `-0.000634 [-0.003963, +0.002662]` (`112/143/2086`) | `+0.000777 [-0.008415, +0.010392]` (`31/32/438`) |
| `0.492` + fixed `w=0.15` | `twins` | `-0.008284 [-0.019593, -0.000595]` (`0/5/163`) | `+0.000000` (`0/0/17`) | `-0.001703 [-0.006913, +0.003492]` (`45/39/760`) | `-0.001102 [-0.004032, +0.001772]` (`93/129/2119`) | `+0.000167 [-0.006974, +0.007385]` (`20/23/458`) |
| `0.492` + fixed `w=0.15` | `nolib` | `-0.013265 [-0.029328, +0.000496]` (`1/9/158`) | `+0.000000` (`0/0/17`) | `-0.002801 [-0.010173, +0.004507]` (`63/59/722`) | `-0.000444 [-0.004213, +0.003239]` (`118/149/2074`) | `-0.000121 [-0.009873, +0.009796]` (`32/32/437`) |
| `0.492` + fixed `w=0.25` | `noref` | `-0.013815 [-0.030585, +0.000475]` (`2/10/156`) | `+0.000000` (`0/0/17`) | `-0.007251 [-0.015951, +0.001568]` (`71/81/692`) | `-0.003725 [-0.008108, +0.000444]` (`128/188/2025`) | `-0.002524 [-0.014308, +0.009739]` (`34/42/425`) |
| `0.494` + OOF (`w=0.0` 5/5) | `noref`/`twins`/`nolib` | `+0.000000` (`0/0/168`) | `+0.000000` (`0/0/17`) | `+0.000000` (`0/0/844`) | `+0.000000` (`0/0/2341`) | `+0.000000` (`0/0/501`) |
| `0.494` + fixed `w=0.15` | `noref` | `-0.009793 [-0.022293, -0.000928]` (`0/7/161`) | `+0.029412 [+0.000000, +0.088235]` (`1/0/16`) | `-0.003255 [-0.009864, +0.003167]` (`60/58/726`) | `-0.000669 [-0.003857, +0.002563]` (`104/133/2104`) | `-0.002506 [-0.011724, +0.006599]` (`28/31/442`) |
| `0.494` + fixed `w=0.15` | `twins` | `-0.004812 [-0.013343, -0.000248]` (`0/4/164`) | `+0.000000` (`0/0/17`) | `-0.001526 [-0.006645, +0.003585]` (`45/38/761`) | `-0.001558 [-0.004374, +0.001332]` (`86/122/2133`) | `-0.003506 [-0.010611, +0.003494]` (`18/23/460`) |
| `0.494` + fixed `w=0.15` | `nolib` | `-0.013265 [-0.029328, +0.000496]` (`1/9/158`) | `+0.000000` (`0/0/17`) | `-0.002801 [-0.010173, +0.004507]` (`63/59/722`) | `-0.000444 [-0.004213, +0.003239]` (`118/149/2074`) | `-0.000121 [-0.009873, +0.009796]` (`32/32/437`) |
| `0.494` + fixed `w=0.25` | `noref` | `-0.010343 [-0.025856, +0.002388]` (`1/8/159`) | `+0.029412 [+0.000000, +0.088235]` (`1/0/16`) | `-0.008751 [-0.017152, -0.000445]` (`74/81/689`) | `-0.004437 [-0.008693, -0.000258]` (`117/189/2035`) | `-0.005322 [-0.017626, +0.007000]` (`29/43/429`) |

Within-formula rank-normal blending (`-0.00642` to `-0.01227` on Enveda), global rank-normal blending (`-0.00642` to `-0.01227`), `u16_hybrid` (`5/5` OOF `w = 0.0`), `u3_cosine` (`5/5` OOF `w = 0.0`), `u3_hybrid_m204060` (`5/5` OOF `w = 0.0`), `u3_hybrid_inst_qtof` (`5/5` OOF `w = 0.0`), and `GLACIER`-absent `[M+Na]+`/`[M+K]+`-only backfill (`+0.000167` `dev_0_4`, `3W/3L`, `0` Enveda, `0` TIMS Bench) all showed the same negative or flat result.

## Coupled `boardsim_ac dev_2_3` evaluation (`m7_probes.json`)

Evaluated on `20 × 400` stratified virtual boards (`split="dev_2_3"`, `sealed_confirm_locked=False`, `0` CASMI reads; `boardsim_dev23_fiora_u3_hybrid.json`):

| Arm | Baseline | `m7_probes` 5-class MRR (`Δ` + 95% CI) | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `Class3A_1hop` | `Class3B_cluster` |
|---|---|---|---:|---:|---:|---:|---:|
| `0492 + fiora w=0.05` | `0.498726` | `+0.000611 [-0.000757, +0.001971]` | `-0.000139` | `-0.000281` | **`+0.005429`** | `-0.000175` | `-0.000108` |
| `0492 + fiora w=0.15` | `0.498726` | `+0.000147 [-0.002788, +0.002994]` | `-0.000503` | `-0.004610` | **`+0.015957`** | `-0.000413` | `-0.000350` |
| `0492 + fiora w=0.25` | `0.498726` | `-0.003248 [-0.008603, +0.001754]` | `-0.004452` | `-0.011002` | **`+0.016447`** | `-0.001094` | `-0.000964` |
| `0494 + fiora w=0.05` | `0.502743` | `+0.000918 [-0.000007, +0.002068]` | `+0.000170` | `+0.000213` | **`+0.005463`** | `+0.000098` | `-0.000112` |
| `0494 + fiora w=0.15` | `0.502743` | `-0.000370 [-0.003196, +0.002900]` | `-0.003483` | `-0.003855` | **`+0.013723`** | `-0.001237` | `-0.000423` |
| `0494 + fiora w=0.25` | `0.502743` | `-0.003519 [-0.008443, +0.001432]` | `-0.003939` | `-0.010342` | **`+0.013431`** | `-0.002105` | `-0.000965` |

## Why it failed and key takeaway

Strict removal of all `6,405` `dev04` non-empty Murcko scaffolds (which removes common natural-product cores such as benzene, flavone, flavanone, steroid, indole, and pyridine from training) plus the `<= 128`-fragment 2-bond cleavage ceiling left `FIORA-timsTOF` `~0.17–0.18` MRR below `GLACIER v2` standalone on annotated natural products (`0.3597` vs `0.5389` on Enveda; `0.3487` vs `0.4755` on Public NP). While the model is genuinely non-redundant (`1 - R² = 0.535`), completely prior-free (`P3 blind == 0.0`), and delivers `+0.0137` to `+0.0164` MRR on unannotated `Class2B_unannot`, uniformly blending a `0.36`-MRR forward channel into a `0.76`-MRR `Class2A_coconut` / `0.86`-MRR Enveda stack dilutes `GLACIER v2`, failing both the Enveda board-forecast guard and the `S_sel` `Axis C` gate.

## Files

- `pack_manifest.json`: anti-leakage audit (`0` IK14 overlap, `0` dev04 non-empty Murcko overlap, `0` CASMI reads).
- `train_summary.json`, `fiora_timstof_best.record.json`: 30-epoch training curve and `model_health.py PASS` record.
- `phase0_report.json`, `eval_full_report.json`: Phase 0 (Epoch 5) and full (Epoch 30) standalone diagnostics.
- `s_sel_scorecard_fiora_u3_hybrid.json`: full `S_sel` `orth_s0_scorecard` + `exposure_did_vs_flare_v2`.
- `dev04_oof_*.json`: nested 5-fold OOF `dev04_cube` evaluations across all 7 variants on `0.492` and `0.494`.
- `boardsim_dev23_fiora_u3_hybrid.json`: coupled `boardsim_ac dev_2_3` (`m7_probes.json`) evaluation on `0.492` and `0.494`.
- `eval_all.py`: reproducible `0`-CU evaluation script.
- `summary.json`: machine-validated `experiment_summary/v1` record.
