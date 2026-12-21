# `QM-02` — Spectrum-Guided Inverse-QM Cleavage Enthalpy (`ΔE_cleave`), Adiabatic Bond Stiffness (`ΔE_stretch`), & Condensed Fukui Indices

## Status & Verdict

**Verdict: `INCONCLUSIVE` (fast-kill gate FAILED on `dev04` at `0.11 CU` on `1× L4` — STOP before `full_dev04`, do NOT merge into `main`; `QM-04` stays LOCKED/GATED).**

## Hypothesis

Using observed top-8 intense MS2 peaks to select exact candidate 1-bond acyclic and 2-bond ring (RDA) cleavages, then scoring their quantum thermodynamics via clean-room `MIT` `AIMNet2` (`ωB97M-D3`) + `AIMNet2-NSE` (`0%` NIST) — (1) product reaction enthalpy `ΔE_cleave = E(f^±) + E(N) - E(parent_ion)` + Stevenson charge competition, (2) adiabatic bond-stretch stiffness `ΔE_stretch = E(r0 + 0.30 Å) - E(r0)`, and (3) open-shell condensed Fukui reactivity `(f+, f-, f0)` — with `coef >= 0` and `0%` prior shrinkage could break close-isomer (`Tanimoto >= 0.5`) ties on `enveda_0_4` and `np_cho`.

## Compute & Artifacts (`fast_kill` Scope)

- **Scope:** `enveda_natural_products` + `timsbench_plant_standards` + `np_cho` (`N = 804` molecules, `20,100` top-25 shortlist rows, `16,973` unique stereo-stripped SMILES; zero CASMI reads, `external_check` excluded).
- **Reused read-only shared caches (`build/qm_shared_cache/`):**
  - `neutral_conformers_fast_kill_top25.parquet` (`16,961 / 16,973` = `99.93%` stereo-stripped neutral conformers, SHA-256 `47d0bffa…`)
  - `aimnet_cache_fast_kill_aimnet2.parquet` (`183,249` `ωB97M-D3` neutral + protomer/deprotomer energies & charges, SHA-256 `71a1c6e8…`)
- **Local CPU geometry prep (`0 CU`, `4` workers, `25m 46s`):**
  - `72,406 / 74,131` (`97.67%`) unique stereo-stripped fragment/neutral-loss conformers OK (`ETKDGv3 + MMFF94s`, hard `3.0 s` watchdog timeout).
  - `128,322` `frag + stretch` geometries (`72,406` fragment/neutral + `55,916` `δr = +0.30 Å` adiabatic bond stretches) + `50,883` vertical Fukui geometries (`179,205` total = `10.56 geom/SMILES`).
- **Colab `1× L4` `AIMNet2` + `AIMNet2-NSE` evaluation (`0.11 CU`, `4m 32s` wall-clock):**
  - Fragment + bond-stretch (`aimnet2`, `wB97M-D3`): **`128,322 / 128,322` (`100.00%`)** finite geometries in `24.9 s` (`5,147.2 geom/s`; Mode 1 `mol_idx` parity `4.98e-05 kcal/mol`, SHA-256 `04f90e25f73737911b18cd6df3fd49b77539195c0d6c9431265c90def5c0978b`).
  - Open-shell Fukui (`aimnet2-nse`, `mult=2` radical ions): **`39,555 / 50,883` (`77.74%`)** finite geometries in `36.7 s`.

## Results (`dev04` 5-Fold Nested OOF, `0%` Prior Shrinkage, `coef >= 0`)

- **QM feature coverage:** `75.64%` (`15,203 / 20,100` shortlist rows).
- **Strict 5-fold nested OOF (`NonNegativeQMCombiner`, `coef >= 0`, pure-NumPy JSON parity `max_abs_diff = 0.0`):**
  - Clamped **all 7 coefficients to `0.0000` on 3/5 folds and the production fit** (folds 1 and 4 assigned tiny `0.0022–0.0028` to `qm02_cleave_ring_enthalpy_int` and `0.0003` to `qm02_stevenson_agree_int`).
  - Paired OOF MRR@25 vs `wave_d_s4_t1a_v2_t1c` (`N = 804` `fast_kill` molecules, `nolib`): **`+0.0000 [+0.0000, +0.0000]` (`+0/-0`)** across `all`, `enveda_0_4`, `timsbench`, `np_cho`, `np_cho_light_le348`, and `np_annotated`.
  - Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a --hook ...:apply_qm02_oof` (`judge_cube_dev04.json`): matches `wave_d_s4_t1a_v2_t1c` bit-for-bit (`+0.0000` incremental over `wave_d_s4_t1a_v2_t1c`).
  - Close-isomer (`Tanimoto >= 0.5`, `N = 663` mols, `5,326` pairs) pairwise accuracy vs `GLACIER v2` (`g2_hybrid`): `0.8002 -> 0.8002` (**`+0.0000`** lift; OOF AUC `0.5293`).
- **Head-to-head vs archived baselines (`nolib`, `N = 804`):**
  - `QM-02 vs LCHO-02`: `+0.0019 [-0.0007, +0.0045]` (`+6/-5`); `LCHO-02 + QM-02 vs LCHO-02`: `+0.0000` (`+0/-0`).
  - `QM-02 vs LCHO-07`: `+0.0009 [-0.0000, +0.0028]` (`+2/-1`); `LCHO-07 + QM-02 vs LCHO-07`: `+0.0000` (`+0/-0`).
  - `QM-02 vs LCHO-03`: `+0.0000` (`+0/-0`); `LCHO-03 + QM-02 vs LCHO-03`: `+0.0000` (`+0/-0`).
  - `QM-02 vs QM-01`: `+0.0000` (`+0/-0`); `QM-01 + QM-02 vs QM-01`: `+0.0000` (`+0/-0`).
  - `QM-02 vs LCHO-all`: `+0.0021 [-0.0007, +0.0051]` (`+6/-6`); `LCHO-all + QM-02 vs LCHO-all`: `+0.0000` (`+0/-0`).
- **Anti-leakage controls (both PASS):**
  - 5-seed within-formula shuffled-score null control: `mean = +0.000058` (`max = +0.000166 <= +0.0002`, **PASS**).
  - 5-seed query-spectrum permutation test (`LCHO-07` static-prior guard): `mean = -0.000412` (`max = +0.000025`, **PASS** — zero spectrum-blind static prior leakage).

### Univariate Diagnostics (Standalone Physics Signal vs Top-25 Neural Stack)

| Feature | Raw Mean ± Std | Non-zero Frac | `AUC_all` | `AUC` (`Tan >= 0.5`) |
|---|---:|---:|---:|---:|
| `qm02_cleave_enthalpy_int` | `0.1359 ± 0.1782` | `74.4%` | **`0.6173`** | **`0.5827`** |
| `qm02_stretch_softness_int` | `0.1268 ± 0.1401` | `75.6%` | `0.5877` | `0.5555` |
| `qm02_stevenson_agree_int` | `0.2789 ± 0.3317` | `60.6%` | `0.5715` | `0.5473` |
| `qm02_fukui_radical_int` | `0.0045 ± 0.0063` | `75.5%` | `0.5705` | **`0.5610`** |
| `qm02_fukui_polar_int` | `0.0167 ± 0.0274` | `72.9%` | `0.5481` | `0.5361` |
| `qm02_cleave_ring_enthalpy_int` | `0.0265 ± 0.0715` | `39.0%` | `0.5312` | `0.5397` |
| `qm02_stretch_ring_softness_int` | `0.0339 ± 0.0733` | `40.4%` | `0.5070` | `0.5086` |

## `QM-04` Gate Readout

**`QM-04` (2D-DFT MPNN Surrogate -> `1.71M` Pack / `GLACIER v3`) REMAINS LOCKED/GATED.** Neither `QM-01` nor `QM-02` achieved a verified `dev04` `KEEP` over `wave_d_s4_t1a_v2_t1c` (`+0.0000` incremental MRR@25 on both). Although `QM-02`'s standalone `ΔE_cleave` (`AUC 0.6173` all / `0.5827` close isomers), `ΔE_stretch` (`0.5877 / 0.5555`), Stevenson (`0.5715 / 0.5473`), and open-shell `AIMNet2-NSE` radical Fukui (`0.5705 / 0.5610`) carry genuine close-isomer separation, post-hoc linear reranking on top-25 shortlists cannot outperform the `ens4 + GLACIER v2 + FLARE v1+v2` neural stack.

## Proposed `pipeline/docs/graveyard.jsonl` Entry

```json
{"id":"qm02-inverse-cleavage-enthalpy-04dec","date":"2026-12-04","track":"track3","idea":"QM-02: AIMNet2 (wB97M-D3, MIT) inverse-QM product cleavage enthalpy (dE_cleave + Stevenson charge competition), adiabatic bond-stretch stiffness (dE_stretch, dr=+0.30 A), and open-shell AIMNet2-NSE condensed Fukui indices (f+, f-, f0) coupled to top-8 MS2 peaks on dev04 fast_kill top-25 shortlists","verdict":"INCONCLUSIVE","evidence":"Colab 1x L4 (0.11 CU, 128,322/128,322 finite frag+stretch at 5,147.2 geom/s, 39,555/50,883 finite open-shell aimnet2-nse Fukui, 75.64% QM coverage, pure-NumPy JSON parity 0.0, null shuffle +0.000058 PASS, query-spectrum permutation -0.000412 PASS): strict 5-fold nested OOF (coef>=0, 0% shrinkage) clamped all 7 features to 0.0 on 3/5 folds and production fit (+0.0000 [+0.0000,+0.0000] incremental vs wave_d_s4_t1a_v2_t1c and vs LCHO-02/07/03/all and QM-01 across all slices; close-isomer Tan>=0.5 pairwise acc lift vs GLACIER v2 = +0.0000)","why_failed":"Although standalone inverse-QM features carry real close-isomer signal (dE_cleave AUC 0.6173 all / 0.5827 Tan>=0.5, dE_stretch 0.5877 / 0.5555, Fukui f0 0.5705 / 0.5610, Stevenson 0.5715 / 0.5473), post-hoc non-negative linear reranking on top-25 shortlists adds zero net lift over ens4+GLACIER v2+FLARE v1+v2","rule":"Do not build standalone top-25 post-hoc linear rerankers from AIMNet2 cleavage enthalpy, bond-stretch stiffness, or condensed Fukui indices on top of wave_d_s4_t1a_v2_t1c; QM-04 remains gated/locked until a QM specialist demonstrates verified dev04 KEEP","ref":"pipeline/results/qm02_inverse_cleavage/README.md"}
```
