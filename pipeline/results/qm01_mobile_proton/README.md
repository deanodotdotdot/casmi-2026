# `QM-01` — `AIMNet2` Mobile-Proton & Deprotonation-Site Boltzmann Specialist

## Status & Verdict

**Verdict: `INCONCLUSIVE` (fast-kill gate FAILED on `dev04` at `0.22 CU` on `1× L4` — STOP before `full_dev04`, do NOT merge into `main`).**

## Hypothesis

Under ESI-CID ("Mobile Proton Model"), heterolytic bond cleavage, Retro-Diels–Alder (RDA) ring fission, and neutral losses (`-H2O`, `-CO`, `-CO2`) depend on collision-energy-scaled Boltzmann protonation (`+1`) / deprotonation (`-1`) site occupancies $p_i(\text{CE})$ and the proton-lock gap $\Delta E_{\text{gap}} = E^{(2)} - E^{(1)}$. Coupling real `AIMNet2` (`ωB97M-D3`, `MIT` license, `0%` NIST) site energetics and neutral partial-charge bond polarizations $\Delta q_{ij}$ explicitly to observed query MS2 peaks and precursor survival yield (`SY`) with `coef >= 0` and `0%` prior shrinkage could break close-isomer (`Tanimoto >= 0.5`) ties on `enveda_0_4` and `np_cho`.

## Compute & Artifacts (`fast_kill` Scope)

- **Scope:** `enveda_natural_products` + `timsbench_plant_standards` + `np_cho` (`N = 804` molecules, `20,100` top-25 shortlist rows, `16,973` unique stereo-stripped SMILES; zero CASMI reads, `external_check` excluded).
- **Local CPU geometry prep (`0 CU`, `6` workers, `9m 09s`):**
  - `16,961 / 16,973` (**`99.93%`**) neutral stereo-stripped `ETKDGv3 + MMFF94s` conformers OK (`12` failed = `0.07%`, including `5` cleanly killed by the hard `3.0 s` watchdog timeout).
  - `183,249` neutral + polarity-filtered neutral-anchored `+1`/`-1` geometries (`10.80` geometries/SMILES, local `MMFF94s` `maxIters=40` preserving neutral backbone conformer).
  - Reusable shared conformer cache: `build/qm01_mobile_proton/neutral_conformers_fast_kill_top25.parquet` (`11 MB`, SHA-256 `47d0bffaa4562c8824200feeee51a5d9b39437485159e8286cdccb24a1773760`).
- **Colab `1× L4` `AIMNet2` evaluation (`0.22 CU`, `6m 16s` wall-clock, `38.3 s` GPU = `4,787 geom/s`):**
  - **`183,249 / 183,249` (`100.00%`)** finite real `aimnet2_wb97m_d3_0.pt` energies and atomic charges (`16,961` neutral, `112,686` `+1` protomers, `53,602` `-1` deprotomers; smoke `H2O = -47,989.951 kcal/mol = -76.476 Ha`; Mode 1 `mol_idx` parity `4.98e-05 kcal/mol`).
  - Reusable shared `AIMNet2` cache: `build/qm01_mobile_proton/aimnet_cache_fast_kill_aimnet2.parquet` (SHA-256 `71a1c6e8109c871dc5ac8d1a92dd1a1874cdad5e3a8e83ef3b0f81a742b32c80`).

## Results (`dev04` 5-Fold Nested OOF, `0%` Prior Shrinkage, `coef >= 0`)

- **QM feature coverage:** `97.32%` (`19,562 / 20,100` shortlist rows).
- **Strict 5-fold nested OOF (`NonNegativeQMCombiner`, `coef >= 0`, pure-NumPy JSON parity `max_abs_diff = 0.0`):**
  - Clamped **all 6 coefficients to `0.0000` on 4/5 folds** and the production fit (fold 2 assigned `0.0002–0.0003` to the 3 heterolytic terms).
  - Paired OOF MRR@25 vs `wave_d_s4_t1a_v2_t1c` (`N = 804` `fast_kill` molecules, `nolib`): **`+0.0000 [+0.0000, +0.0000]` (`+0/-0`)** across `all_fast_kill`, `enveda_0_4`, `timsbench`, `np_cho`, and `np_cho_light_le348`.
  - Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a --hook ...:apply_qm01_oof` (`judge_cube_dev04.json`): matches `wave_d_s4_t1a_v2_t1c` bit-for-bit (`np_0_4 noref +0.0157 [+0.0104, +0.0215]` vs `wave_d_s4_t1a`, i.e., **`+0.0000` incremental** over `wave_d_s4_t1a_v2_t1c`).
- **Head-to-head vs archived `LCHO` baselines (`nolib`, `N = 804`):**
  - `QM-01 vs LCHO-02`: `+0.0019 [-0.0007, +0.0045]` (`+6/-5`); `LCHO-02 + QM-01 vs LCHO-02`: `+0.0000` (`+0/-0`).
  - `QM-01 vs LCHO-07`: `+0.0009 [-0.0000, +0.0028]` (`+2/-1`); `LCHO-07 + QM-01 vs LCHO-07`: `+0.0000` (`+0/-0`).
  - `QM-01 vs LCHO-03`: `+0.0000` (`+0/-0`); `LCHO-03 + QM-01 vs LCHO-03`: `+0.0000` (`+0/-0`).
  - `QM-01 vs LCHO-all`: `+0.0021 [-0.0007, +0.0051]` (`+6/-6`); `LCHO-all + QM-01 vs LCHO-all`: `+0.0000` (`+0/-0`).
- **Anti-leakage controls (both PASS):**
  - 5-seed within-formula shuffled-score null control: `mean = +0.000000` (`<= +0.0002`, PASS).
  - 5-seed query-spectrum permutation test (`LCHO-07` static-prior guard): `mean = +7.33e-08` (`max = +0.000478`, PASS — zero spectrum-blind static prior leakage).

### Univariate Diagnostics & Fixed-Weight Sensitivity (Why It Failed)

| Feature | Raw Mean ± Std | `AUC_all` | `AUC` (`Tan >= 0.5`) | Win vs Rank-1 on Beaten Near-Misses (`N = 248`) |
|---|---:|---:|---:|---:|
| `qm_heterolytic_boltz_int` | `0.0199 ± 0.0706` | `0.5160` | `0.5064` | `82/248` (`33.1%`, `67` ties) |
| `qm_heterolytic_pol_int` | `0.0407 ± 0.0665` | **`0.5996`** | **`0.5591`** | `87/248` (`35.1%`, `31` ties) |
| `qm_heterolytic_joint_int` | `0.0089 ± 0.0332` | `0.5242` | `0.5101` | `83/248` (`33.5%`, `66` ties) |
| `qm_rda_boltz_int` | `0.0270 ± 0.0725` | `0.5026` | `0.5032` | `89/248` (`35.9%`, `60` ties) |
| `qm_nl_boltz_int` | `0.0113 ± 0.0470` | `0.5209` | `0.5063` | `43/248` (`17.3%`, `169` ties) |
| `qm_lock_sy_consistency` | `0.4388 ± 0.2617` | `0.4944` | `0.5052` | `120/248` (`48.4%`, `8` ties) |

- **Fixed-weight equal-z sweep (`nolib`, vs `wave_d_s4_t1a_v2_t1c`):** monotonically negative (`w = 0.05`: `-0.0020` all / `-0.0002` Enveda / `-0.0022` `np_cho`; `w = 0.10`: `-0.0023` / `-0.0032` / `-0.0026`; `w = 0.25`: `-0.0057` / `-0.0164` / `-0.0056`; `w = 0.50`: `-0.0085` / `-0.0199` / `-0.0086`).
- **Root cause:** Although `AIMNet2` neutral partial-charge bond polarization matched to 1-bond cleavages (`qm_heterolytic_pol_int`) carries genuine standalone close-isomer separation (`AUC = 0.5996` overall, `0.5591` on `Tanimoto >= 0.5`), all 6 features lose to the `0.491` neural Rank-1 decoy on beaten near-misses (`33.1%–48.4% < 50%`), and 1-bond/RDA mobile-proton site occupancies alone are too coarse to outperform `ens4 + GLACIER v2 + FLARE v1+v2` on surviving regioisomers.

## Proposed `pipeline/docs/graveyard.jsonl` Entry

```json
{"id":"qm01-mobile-proton-boltzmann-04dec","date":"2026-12-04","track":"track3","idea":"QM-01: AIMNet2 (wB97M-D3, MIT) CE-scaled mobile-proton (+1) and deprotonation-site (-1) Boltzmann occupancies + proton-lock gap + neutral bond polarization coupled to 1-bond/RDA/neutral-loss MS2 peaks and SY on dev04 fast_kill top-25 shortlists","verdict":"INCONCLUSIVE","evidence":"Colab 1x L4 (0.22 CU, 183,249/183,249 finite geometries at 4,787 geom/s, 99.93% stereo-stripped neutral conformers, 97.32% QM coverage, pure-NumPy JSON parity 0.0, null shuffle +0.000000 PASS, query-spectrum permutation +7.33e-8 PASS): strict 5-fold nested OOF (coef>=0, 0% shrinkage) clamped all 6 features to 0.0 on 4/5 folds (+0.0000 [+0.0000,+0.0000] incremental vs wave_d_s4_t1a_v2_t1c and vs LCHO-02/07/03/all across all slices; OOF close-isomer Tan>=0.5 AUC=0.4972). Fixed-weight equal-z sweep degraded monotonically (-0.0020 to -0.0085 all; -0.0002 to -0.0199 Enveda)","why_failed":"While AIMNet2 neutral bond-polarization x 1-bond cleavage carries genuine standalone close-isomer signal (AUC 0.5996 all / 0.5591 Tan>=0.5), all 6 mobile-proton/polarization features lose to the 0.491 neural Rank-1 decoy on beaten near-misses (33.1%-48.4% < 50% across 248 beaten queries), so post-hoc linear reranking on top-25 shortlists adds zero net lift over ens4+GLACIER v2+FLARE v1+v2","rule":"Do not build standalone top-25 rerankers from AIMNet2 mobile-proton Boltzmann site occupancies or 1-bond neutral polarization coupled to MS2 peaks on top of wave_d_s4_t1a_v2_t1c; reuse the cached 16,961 neutral conformers/AIMNet2 single-points for QM-02 (product-ion cleavage enthalpy) or QM-03 (alkali chelation) instead","ref":"pipeline/results/qm01_mobile_proton/README.md"}
```
