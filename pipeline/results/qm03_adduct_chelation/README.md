# QM-03 — AIMNet2 Alkali-Adduct (`[M+Na]+`/`[M+K]+`) Chelation Pocket, `[M+Cl]-` Anion Binding & `[M-H2O+H]+`/`[M-2H2O+H]+` Dehydration Specialist

## Verdict
- **Verdict:** **`INCONCLUSIVE`** (Kill/Keep Gate FAILED cleanly at `0.22 CU` on `1× L4`, zero CASMI reads).
- **Branch:** `exp-qm03-sodiated-chelation-pocket`
- **Track:** `track3`
- **Proposed graveyard ID:** `qm03-adduct-chelation-04dec`
- **Clean-room provenance:** `MIT`-licensed `aimnet` (`0.2.6`, `isayevlab/aimnetcentral`, `aimnet2_wb97m_d3`, `0%` NIST, pure DFT) ONLY. Zero `UMA`, `fairchem`, `bondnet`, `ORCA`, or `qmdesc`.

## Hypothesis
`GLACIER v2` has zero simulated spectra for `[M+Na]+` and `[M+K]+`, while `[M+Na]+`, `[M+K]+`, `[M+Cl]-`, `[M-H2O+H]+`, and `[M-2H2O+H]+` are major natural-product adduct failure modes. Coupling three clean-room `AIMNet2` (`ωB97M-D3`) adduct-specific observables strictly to observed MS2 spectrum observables (`coef >= 0`, `0%` prior shrinkage, symmetric agreement `s_qm * s_spec + (1 - s_qm) * (1 - s_spec)`) was hypothesized to lift paired 5-fold `IK14`-nested OOF MRR@25 by `>= +0.008` on the routed `dev04` slice:

1. **`[M+Na]+` / `[M+K]+` Chelation Pocket (`V_min` + denticity):** Clash-free bidentate/tridentate/crown `O/N` pockets (`d_{O-O} <= 4.5 Å`) on stereo-stripped 3D conformers, exact 3D `AIMNet2` electrostatic potential minima $V_{\min}(\mathbf{r}_{\text{pocket}})$ (kcal/mol) from `AIMNet2` partial charges, coupled to observed `SY(CE)` and high-mass backbone fragment retention.
2. **`[M+Cl]-` H-Bond Anion Binding (`Z=17` `Cl-` natively supported by `AIMNet2`):** Clash-free bidentate/monodentate `O-H`/`N-H`/`S-H` H-bond donor pockets (`~2.15 Å`), $\Delta E_{\text{bind}}(\text{Cl}^-) = \min_p [E([\text{M}+\text{Cl}]^-_p) - E(\text{M}) - E(\text{Cl}^-)]$, coupled to observed `SY(CE)` and `-HCl` (`35.9767 Da`) retention.
3. **`[M-H2O+H]+` / `[M-2H2O+H]+` Dehydration Enthalpy ($\Delta E_{-\text{H}_2\text{O}}$):** Up to `K <= 6` symmetry-unique `-OH` sites, neutral-anchored `[c - H2O + H]+` (`charge = +1`, `mult = 1`) 3D ions with `MMFF94s` relaxation, $\Delta E_{-\text{H}_2\text{O}} = \min_{\text{site}}[E([c - \text{H}_2\text{O} + \text{H}]^+) + E(\text{H}_2\text{O}) - E([c + \text{H}]^+)]$, coupled to observed `-18.0106 Da` / `-36.0211 Da` water neutral losses and `[M-H2O+H]+` vs `[M+H]+` adduct ratio.

## Exact `dev04` Adduct-Routed Scope & Execution (`0.22 CU`)
- **Routed queries (`top_k = 25`, zero CASMI):** `883` unique molecules (`22,075` shortlist rows, `20,789` unique stereo-stripped canonical SMILES) — `enveda_natural_products: 42`, `timsbench_plant_standards: 10`, `public_natural_products: 388`, `gnps_timstof_stress: 443`.
  - `[M+Na]+`: `720` mols / `17,082` unique SMILES
  - `[M+K]+`: `154` mols / `3,745` unique SMILES
  - `[M-H2O+H]+`: `109` mols / `2,644` unique SMILES
  - `[M+Cl]-`: `31` mols / `775` unique SMILES
  - `[M-2H2O+H]+`: `8` mols / `182` unique SMILES
- **Shared cache reuse & GPU eval (`1× L4`):** `8,708` neutral conformers reused from `build/qm_shared_cache/neutral_conformers_fast_kill_top25.parquet` (`20,770 / 20,789 = 99.91%` ok); `183,249` shared `AIMNet2` keys skipped; **`24,363 / 24,363` (`100%`)** new `QM-03` geometries evaluated in **`5.3 s`** (`4,566.5 geom/s`, `0.22 CU`, SHA-256 `9e5e187ea47986c39980faaf458e98cdce2631f7800e7549eb378e07dcca2160`).
- **Remote physics checks:** `na_z11_supported = false` (cleanly handled via exact `AIMNet2` partial-charge `V_min`), `ref_h2o_kcal = -47989.9512` (`ok = true`), `ref_cl_ok = true` (`ref_cl_kcal = -288857.6874`), **`99.60%` QM coverage** (`n_vmin_ok = 19,666`, `n_cl_bind_ok = 724`, `n_dehyd_ok = 2,264`).

## OOF Evaluation & Anti-Leakage Results (`eval_qm03_oof.py`)
- **Strict 5-fold `IK14`-nested OOF (`coef >= 0`, `0%` prior shrinkage, `qm03_combiner.json` pure-NumPy parity `max_abs_diff = 0.0`):**
  - All 5 folds selected maximum regularization `best_l2 = 32.0` with tiny positive weights (`qm_alkali_vmin_backbone_match: 0.001058`, `qm_alkali_vmin_sy_match: 0.000661`, `qm_cl_bind_sy_match: 0.000294`; other 4 features `0.0`).
  - **Paired OOF MRR@25 delta on routed `dev04` (`N = 883`, `nolib`):** **`+0.0000`** (`95% CI [0.0000, 0.0000]`, `+0/-0` flips) — identical `0.0000` on `enveda_0_4` (`42`), `timsbench` (`10`), `np_0_4` (`440`), `gnps_0_4` (`443`), and every individual adduct (`[M+Na]+`, `[M+K]+`, `[M+Cl]-`, `[M-H2O+H]+`, `[M-2H2O+H]+`). Gate (`>= +0.008`) **FAILED**.
- **Anti-leakage controls (both PASS):**
  - 5-seed within-formula null shuffle: `mean_lift = -0.000231` (`max = 0.000000 <= +0.0002`, **PASS**).
  - 5-seed query-spectrum permutation test (`LCHO-07` static-prior guard): `mean_lift = -0.000028` (`max = +0.000005 <= +0.0005`, **PASS**).
- **Univariate within-query centered feature AUCs (active rows only):**
  - `qm_cl_bind_sy_match`: `0.5428` (`N = 744`)
  - `qm_alkali_vmin_backbone_match`: `0.5191` (`N = 19,843`)
  - `qm_alkali_vmin_sy_match`: `0.4883` (`N = 19,968`)
  - `qm_alkali_dent_sy_match`: `0.4673` (`N = 14,656`)
  - `qm_dehyd_adduct_ratio_match`: `0.4369` (`N = 2,897`)
  - `qm_dehyd_nl_match`: `0.4125` (`N = 2,897`)
  - `qm_cl_bind_hcl_match`: `0.4108` (`N = 744`)
- **Fixed-weight equal-z sweep on routed `dev04` (`nolib`):** monotonically negative (`alpha = 0.01 -> -0.00022 [+1/-4]`, `0.05 -> -0.00072 [+5/-10]`, `0.10 -> -0.00088 [+15/-19]`, `0.25 -> -0.00332 [+30/-39]`, `0.50 -> -0.01133 [+38/-71]`).
- **Official `judge.py cube --tier dev04` (`judge_cube_dev04.json`):** matches frozen `wave_d_s4_t1a_v2_t1c` identically (`nolib`: `dev_0_4 = 0.6806`, `np_0_4 = 0.7558`, `enveda_0_4 = 0.8980`, `timsbench = 0.9412`), confirming zero incremental lift from `QM-03`.

## Reason & Takeaway
Consistent with `QM-01` and `LCHO-01`, single-conformer `AIMNet2` scalar energetics (`V_min`, `ΔE_bind(Cl-)`, `ΔE_{-H2O}`) coupled only to coarse global MS2 spectrum summaries (`SY(CE)`, high-mass backbone fraction, `-HCl` / `-18/-36 Da` loss fractions) carry near-chance within-formula discrimination (`AUC 0.41–0.54`) and cannot improve over the `~0.79` MRR@25 `wave_d_s4_t1a_v2_t1c` stack on routed `dev04` top-25 shortlists.

## Files
- [adduct_chelation.py](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/qm/adduct_chelation.py)
- [colab_run_qm03.py](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/results/qm03_adduct_chelation/colab_run_qm03.py)
- [eval_qm03_oof.py](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/results/qm03_adduct_chelation/eval_qm03_oof.py)
- [cube_hook.py](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/results/qm03_adduct_chelation/cube_hook.py)
- [qm03_report.json](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/results/qm03_adduct_chelation/qm03_report.json)
- [qm03_combiner.json](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/results/qm03_adduct_chelation/qm03_combiner.json)
- [judge_cube_dev04.json](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/results/qm03_adduct_chelation/judge_cube_dev04.json)
- [test_qm03_adduct_chelation.py](file:///home/dean/mass-spec-exp-qm03-sodiated-chelation-pocket/pipeline/tests/test_qm03_adduct_chelation.py)
