# Wave 14-4 T32 — Flagship W13-C1 v3 (E12) (`INCONCLUSIVE`)

- **Branch:** `exp-w14-t32-w13c1-v3` (record-only archive on `main`; runnable `v3` scripts in this directory depend on `pipeline/subformula_ranker/` changes on branch `exp-w14-t32-w13c1-v3`).
- **Track:** Track 3 (Spectral modeling / subformula ranker)
- **Compute / Leakage:** `32.41 CU` total account balance delta (`+0.41 CU` over the `32.0 CU` persistent ledger cap: `~28.6 CU` on `1× A100` across `2.385 hr × 12.0 CU/hr` over 2 full training segments + 2 step-100 timing probes, plus `~3–4 CU` concurrent `L4` / balance lag; all VMs cleanly released via `colab stop -s w14-t32-w13c1-v3`), `0` CASMI files read, `0` `sealed_1_3` reads, `0` `external_check` rows.
- **Verdict:** **`INCONCLUSIVE`** (stopped cleanly at the `32.0 CU` persistent ledger cap after `2,218` steps / `17.3` effective epochs; `pipeline/model_health.py` **PASS** on all 11 modules and all 6 scalars, `val_sf_mrr = 0.8432`, `val_sf_top1 = 0.7363`, but standalone `enveda_0_4` MRR@25 reached **`0.31340`** — paired diff **`-0.14724 [-0.19284, -0.10257]`** vs shipped `W13-C1 v2 + T07` `0.46064` — below the `> 0.415` gate, with `3.26×` fewer optimization steps than `v2`'s `7,234` steps).

## Hypothesis

Adding three gated architectural upgrades on top of `W13-C1 v2` — (a) `<= 2`-bond-cut connected-subgraph stoichiometry tokens plus `O/N` `2..4`-bond topological alkali-chelation features on the molecule tower, (b) precursor Survival Yield (`SY`), unassigned-TIC fraction, and log peak count conditioning in `SpectrumConditioner`, and (c) cross-adduct and dual-polarity canonical neutral-subformula cross-attention — pushes standalone Enveda natural products MRR past `0.425` and lifts CHO, `[M+Na]+`, and Class 2B molecules.

## Multi-View Molecule Incidence (`0` `sealed_1_3`, `0` CASMI)

Computed by [`check_multiview_incidence.py`](check_multiview_incidence.py) and stored verbatim in [`multiview_incidence.json`](multiview_incidence.json):

| Dataset | Molecules | Spectra | `V > 1` (%) | Multi-Adduct (%) | Dual-Polarity (%) | Mean Views |
|---|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | `168` | `423` | `145` (`86.31%`) | `103` (`61.31%`) | `85` (`50.60%`) | `2.518` |
| `np_both_polarities` | `2,028` | `5,916` | `2,028` (`100.00%`) | `2,028` (`100.00%`) | `2,028` (`100.00%`) | `2.917` |
| `public_natural_products` (primary) | `3,332` | `8,488` | `2,758` (`82.77%`) | `2,276` (`68.31%`) | `2,028` (`60.86%`) | `2.547` |
| `boardsim_ac dev_2_3` | `1,175` | `2,455` | `722` (`61.45%`) | `312` (`26.55%`) | `53` (`4.51%`) | `2.089` |
| `w13_pack_real_spectra` | `255,256` | `1,505,789` | `240,118` (`94.07%`) | `99,774` (`39.09%`) | `86,307` (`33.81%`) | `5.899` |

## Training Trajectory, Model Health, & Throughput Notes

- **Architecture & Backward Compatibility:** All three `v3` upgrades are gated behind `SubformulaRankerConfig` boolean flags (`use_subgraph_tokens`, `use_sy_conditioning`, `use_multiview_neutral_fusion`) defaulting to `False` (verified exact `0.0` diff loading `w13c1_subformula_v2_last.pt`).
- **A100 Implementation Notes (per `rev-t32-vec`):**
  1. Effective batch size `B_eff = 512` ran as `batch_size = 256 × grad_accum = 2` (doubling in-batch negatives per micro-batch vs `128 × 4`), with `memory_bank_size = 256` and `K = 4 -> 8` Tanimoto-stratified hard-negative ramp activating at Epoch 16 (`60%` of `24` epochs).
  2. `torch.set_float32_matmul_precision("high")` (TF32) was enabled for CUDA training (`2.17 s/step` at `K=4`, `3.16 s/step` at `K=8`, `95–100%` A100 GPU util, `18.9 -> 25.9 GB / 40.9 GB` VRAM; measured `~138 steps/CU` on A100 at `K=4` vs `v2`'s measured `~679 steps/CU` on L4; `v3` on L4 was not measured).
  3. Vectorized `MultiViewNeutralFusion` pads multi-view groups in a batch to `V_max` (up to `3` views per molecule in training/val, chunked at `<= 6`), scaling attention memory as `O(G · (V_max · (1 + N_p))^2)`.
- **Held-out Same-Formula Validation (`512` IK14-disjoint real molecules vs `16` close isomers; [`train_summary_seg1.json`](train_summary_seg1.json), [`train_summary_seg2.json`](train_summary_seg2.json)):**
  - Epoch 2 (`step 256`): `val_sf_mrr = 0.3711`, `val_sf_top1 = 0.1641`, `val_fp_binT35 = 0.0356`
  - Epoch 6 (`step 768`): `val_sf_mrr = 0.5320`, `val_sf_top1 = 0.3203`, `val_fp_binT35 = 0.3359`
  - Epoch 10 (`step 1,180`, partial): `val_sf_mrr = 0.6789`, `val_sf_top1 = 0.4922`, `val_fp_binT35 = 0.3658`
  - Epoch 14 (`step 1,820`): `val_sf_mrr = 0.8089`, `val_sf_top1 = 0.6797`, `val_fp_binT35 = 0.3941`
  - **Epoch 18 (`step 2,218`, `17.3` effective epochs, `K=8` active):** **`val_sf_mrr = 0.8432`**, **`val_sf_top1 = 0.7363`**, **`val_fp_binT35 = 0.4072`**, **`val_fp_softT = 0.2417`**
- **Model Health ([`last.record.json`](last.record.json)):** `pipeline/model_health.py` **`PASS`** on all 11 module groups (`mol_graphormer = 0.0701`, `subgraph_encoder = 0.3582`, `multiview_fusion = 0.3403`, `sy_conditioner = 0.3495` with `sy_proj_l2 = 8.1618`, `pair_bias = 0.6764`, `fp_head = 0.4281`) and all 6 scalars (`subgraph_gate = -0.3546`, `multiview_gate = +0.4459`, `maxsim_scale = 31.15`, `maxsim_alpha = 0.4313`, `maxsim_gamma = 0.1367`, `ppm_beta = 1.0815`).

## Standalone `enveda_0_4` + `timsbench` Evaluation (`0` `sealed_1_3`, `0` CASMI)

Scored by [`eval_w13c1_v3.py`](eval_w13c1_v3.py) (`T07` fixes: `per_candidate_formula=True`, `infer_missing_adduct=True`) and compared molecule-by-molecule (`10,000`-resample paired bootstrap 95% CIs) by [`compare_enveda_v2_vs_v3.py`](compare_enveda_v2_vs_v3.py), stored verbatim in [`enveda_v2_vs_v3_comparison.json`](enveda_v2_vs_v3_comparison.json):

| Model / Blend | `enveda_0_4` (`n=168`) MRR@25 (blend) | Paired Diff vs `v2+T07` `[95% CI]` | `enveda_0_4` H2 / H1 | `timsbench` (`n=17`) MRR@25 (blend) | Paired Diff vs `v2+T07` `[95% CI]` |
|---|---:|---:|---:|---:|---:|
| Shipped `W13-C1 v2 + T07` (`7,234` steps) | **`0.46064`** | baseline | `0.34929` / `0.24386` | `0.31329` | baseline |
| `W13-C1 v3` ep 10 (`1,180` steps, `last.pt`) | `0.21435` | — | `0.19820` / — | `0.12011` | — |
| **`W13-C1 v3` ep 18 (`2,218` steps, `last.pt`)** | **`0.31340`** | **`-0.14724 [-0.19284, -0.10257]`** (`+25/-101`) | `0.29562` / `0.12381` | **`0.19008`** | **`-0.12321 [-0.23785, -0.02796]`** (`+2/-12`) |
| Ensemble `0.85 × v2_t07 + 0.15 × v3_ep18` | `0.45656` | `-0.00408 [-0.02018, +0.01213]` (`+18/-23`) | `0.34961` / — | `0.33854` | `+0.02525 [-0.01331, +0.08984]` (`+4/-2`, crosses 0 — noise) |
| Ensemble `0.75 × v2_t07 + 0.25 × v3_ep18` | `0.45695` | — | `0.34653` / — | `0.34082` | — |

## Why It Stopped (`INCONCLUSIVE`)

1. **Optimization Horizon on `12.0 CU/hr` A100:** At `2.17 s/step` (`K=4`, `~138 steps/CU`) and `3.16 s/step` (`K=8`) on `1× A100`, the `32.0 CU` persistent ledger cap was reached at `2,218` steps (`17.3` effective epochs; `1,718` post-warmup steps) — `3.26×` fewer optimization steps than shipped `W13-C1 v2` (`7,234` steps at `~679 steps/CU` on `1× L4`; `v3` on L4 was not measured). While `v3` Head 2 closed rapidly (`0.198 -> 0.296` from step `1,180` to `2,218`; paired diff `-0.05367 [-0.09000, -0.01684]` vs `v2`), Head 1 (`FP5286`) was still severely under-trained (`0.12381` vs `v2`'s `0.24386`, paired diff `-0.12005 [-0.15744, -0.08450]`).
2. **Inference Runtime:** Per-SMILES `<= 2`-cut subgraph extraction across `18,447` shortlisted candidates took `2,439 ms/mol` on 3 CPU cores (`~390 s` projected on `2× T4` for 400 mols, above the `< 300 s` target without offline subgraph caching).
3. **No `sealed_1_3` or full `dev04_cube` spend:** Because standalone `enveda_0_4` (`0.31340`) missed the `> 0.415` gate and `v2 + v3` (`85/15`) showed `-0.00408 [-0.02018, +0.01213]` on `enveda_0_4` (with `timsbench +0.02525 [-0.01331, +0.08984]` crossing 0 / noise), we stopped cleanly with `0` `sealed_1_3` reads and `0` CASMI reads.

## Proposed `pipeline/docs/graveyard.jsonl` Line (9 Keys)

```json
{"id": "w14-t32-w13c1-v3-a100-coldstart-06dec", "date": "2026-12-06", "track": "track3", "idea": "W14-4 T32: Cold-start train W13-C1 v3 (subgraph+chelation tokens, SY/unassigned-TIC conditioning, 3-view neutral-subformula cross-attention, K=4->8 ramp) on 1x A100 within <=32 CU to push standalone Enveda MRR@25 > 0.425", "verdict": "INCONCLUSIVE", "evidence": "2x A100 segments + 2 timing probes (32.41 CU account delta, +0.41 CU over 32.0 cap: ~28.6 CU A100 across 2.385 hr x 12 CU/hr + ~3-4 CU concurrent L4/lag; 2,218 steps / 17.3 eff ep; 0 CASMI / 0 sealed_1_3 reads): model_health.py PASS all 11 modules & 6 scalars (val_sf_mrr=0.8432, val_sf_top1=0.7363, subgraph_gate=-0.3546, multiview_gate=+0.4459, sy_proj_l2=8.16), but standalone enveda_0_4 MRR@25 reached 0.31340 (paired diff -0.14724 [-0.19284, -0.10257] vs shipped v2+T07 0.46064; H2 -0.05367 [-0.09000, -0.01684]; H1 -0.12005 [-0.15744, -0.08450]) and timsbench 0.19008 (-0.12321 [-0.23785, -0.02796]); 85/15 v2+v3 ensemble gave enveda_0_4 -0.00408 [-0.02018, +0.01213] and timsbench +0.02525 [-0.01331, +0.08984] (noise).", "why_failed": "Measured v3 throughput on 1x A100 (12.0 CU/hr, 2.17 s/step K=4, 3.16 s/step K=8, ~138 steps/CU vs v2's ~679 steps/CU on L4; v3 on L4 unmeasured) exhausted the 32 CU cap at 2,218 steps (3.26x fewer than v2's 7,234 steps) while Head-1 FP5286 (0.1238 vs 0.2439) was still under-trained.", "rule": "Do not cold-start W13-C1-class Graphormer+Transformer models on 1x A100 at <=32 CU; warm-start gated v3 modules directly from converged v2 weights or benchmark steps/CU on L4 before launching a full ~7,000-step run.", "ref": "pipeline/results/w14_t32_w13c1_v3/README.md"}
```

## Artifacts

- [`check_multiview_incidence.py`](check_multiview_incidence.py) & [`multiview_incidence.json`](multiview_incidence.json): Multi-view incidence audit (`86.31%` `V > 1` on `enveda_0_4`, `0` `sealed_1_3`, `0` CASMI).
- [`colab_train_w13c1_v3.py`](colab_train_w13c1_v3.py): `1× A100` Colab launcher with persistent `colab_cu_ledger.jsonl` cap and 100-step + `K=8` timing guards.
- [`eval_w13c1_v3.py`](eval_w13c1_v3.py), [`compare_enveda_v2_vs_v3.py`](compare_enveda_v2_vs_v3.py), & [`enveda_v2_vs_v3_comparison.json`](enveda_v2_vs_v3_comparison.json): Standalone `enveda_0_4` + `timsbench` scoring and paired 10,000-resample bootstrap comparison vs `v2+T07`.
- [`last.record.json`](last.record.json), [`train_summary_seg1.json`](train_summary_seg1.json), [`train_summary_seg2.json`](train_summary_seg2.json), [`colab_cu_ledger.jsonl`](colab_cu_ledger.jsonl): Full training, `model_health.py` (`PASS`), and CU audit trail.
- [`summary.json`](summary.json): Validated `experiment_summary/v1` record (`INCONCLUSIVE`).
