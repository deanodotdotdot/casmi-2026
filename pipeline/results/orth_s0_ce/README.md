# Acquisition-aware energy audit

NO-GO for promotion on the Stage-0 signal gate; physical cohort infrastructure is ready. The probe verdict is **INCONCLUSIVE**.

The audit excludes 15,953 keys: 15,330 canonical exclusions and 623 extra aliases. The retained cohort has 1,842,046 spectra and no banned-key overlap. Molecule/scaffold train and validation assignments precede all ladder indexing and sampling.

| Physical cohort | All | Non-enveda-180 |
|---|---:|---:|
| Single-CE ladders, at least two energies | 398,858 | 86,431 |
| Single-CE ladders, at least three energies | 257,387 | 76,602 |
| Single plus stepped acquisition groups | 361,335 | 71,621 |

An acquisition group is one molecule/adduct/instrument-type/library combination. A single-energy ladder also fixes the original energy units. Group counts differ from Cartesian scan-pair counts, which are recorded separately. All instrument, library, adduct, chemical-class and source breakdowns are in s0_ce_report.json.

## Physical mixture reconstruction

The deterministic sample contains 2,000 non-enveda-180 groups. Each target has at least two matching measured single-energy scans. We fit nonnegative weights summing to one on normalized intensity distributions, then compute cosine and weighted-entropy similarity.

| Reconstruction | Mean cosine | Mean weighted-entropy similarity |
|---|---:|---:|
| Optimal simplex | 0.962967 | 0.932325 |
| Uniform mixture | 0.922076 | 0.926926 |
| Middle-energy scan | 0.810860 | 0.763823 |
| Matched null control | 0.317360 | 0.276729 |

Null support: {'unmatched': 1139, 'same_formula_isomer': 860, 'wrong_energy_list': 1}. Null means use the supported subset; the paired differences in the JSON use identical targets in both arms. Donor isomers match formula, adduct, instrument type, library, partition and exact energy support; otherwise a disjoint wrong-energy list is used when available. Unmatched targets are counted explicitly. Simplex weights use the target itself, so this is a physical fit and cannot establish generalization.

The stricter discrimination subset has 674 different-isomer pairs with measured stepped scans on both sides and the same complete energy list. Its bidirectional discrimination, middle-energy and best-single controls are recorded separately.

## Selection-only query acquisition coverage

Counts use the exact global component hash and omit all eight inspected Enveda molecules. The two query views are audited separately. Only the three-spectrum view feeds the probe.

| Dataset | View | Molecules | Physical ladders ≥2 | Physical ladders ≥3 | Stepped molecules |
|---|---|---:|---:|---:|---:|
| enveda_natural_products | up_to_3_spectra | 107 | 36 | 7 | 70 |
| timsbench_plant_standards | up_to_3_spectra | 10 | 0 | 0 | 0 |
| public_natural_products | up_to_3_spectra | 604 | 174 | 51 | 28 |
| gnps_timstof_stress | up_to_3_spectra | 1618 | 0 | 0 | 0 |
| enveda_natural_products | up_to_16_spectra | 107 | 60 | 57 | 90 |
| timsbench_plant_standards | up_to_16_spectra | 10 | 0 | 0 | 0 |
| public_natural_products | up_to_16_spectra | 604 | 396 | 395 | 52 |
| gnps_timstof_stress | up_to_16_spectra | 1618 | 0 | 0 | 0 |

Exact stepped energy lists and adjacent-energy peak matching at 10 mDa versus 15 ppm are in the report. The broad same-adduct counts are also retained, separately from physically compatible ladders.

## Relative-energy-order probe

The fixed Ridge probe maps 28 stereo-free graph descriptors to ten raw spectral trajectory features: precursor survival changes, fragment mass-region slopes, entropy/peak-count slopes and fragment onset order. The score is a bilinear observed-versus-predicted trajectory term. Training excludes the outer fold, and each outer training score uses an additional inner fold exclusion. No absolute energy feature enters the predictor.

Of the same-formula choice sets, 36 Enveda and 166 Public natural products molecules have covered ladders. GNPS timsTOF stress and TIMS Bench plant standards have no covered three-spectrum ladders. Standalone OOF deviance gain is +0.006136 nats; its scaffold-clustered interval is [-0.01022194520030275, 0.023258886036406145]. The identical-spectra order-scrambling control reads -0.002381 nats.

The spectrum-blind branch is identically zero by construction. The descriptor stereo-invariance check passes. A common-map Twin-Swap test excludes both molecules' folds from fitting; its Public natural products interval includes zero, and Enveda lacks supported pairs. The signal gate therefore does not pass. Full and spectral-only nested basis comparisons, native/rank-normal scales, compatible-donor centering and twenty knockoffs are in the scorecard section of the report.

`B_full` contains six neural channels, fragment evidence, analogue and library scores, with the original prior kept as a fixed offset. `B_spec` keeps the neural channels, fragments and analogue evidence, and omits the prior and direct-library score. `NP_eq` weights Enveda natural products and Public natural products equally. Positive ΔNLL means lower conditional loss.

| Relative-order signal | Covered NP_eq ΔNLL | Scaffold-clustered 95% interval |
|---|---:|---|
| Raw, beyond B_full | -0.009944 | [-0.034579, +0.006656] |
| Raw, beyond B_spec | +0.001436 | [-0.018140, +0.019711] |
| Scrambled, beyond B_full | -0.000406 | [-0.003155, +0.001232] |
| Scrambled, beyond B_spec | -0.000347 | [-0.002873, +0.001177] |

The full-population raw effect beyond B_full is -0.002808 nats. The raw rank-normal effect is -0.000320, below the twenty-knockoff 95th percentile +0.000027. Compatible null-ladder support exists for only 104 of 2,052 queries; the centered signal is approximately zero. All-candidate stereo stripping changes the score by at most 0 across 155,856 rows.

The scorecard close-pair diagnostic uses 2,048-bit Morgan radius-2 fingerprints, while the sibling structural collision audit uses 4,096 bits. Their pair counts are distinct estimands. The selected data contain no multiple-answer choice sets (verified on all 2,052 queries).

## Reproduction and retained artifacts

Run from this worktree with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 .venv/bin/python -I pipeline/results/orth_s0_ce/audit_s0_ce.py STAGE`. Stages are `cohort`, `mixture`, `discrimination`, `dev`, `features`, `probe`, `scorecard`, `selftest`, `report`. Run `features` after `dev`; `probe` and `scorecard` after `features`; and `discrimination` after `mixture`.

The scorecard snapshot is commit `94224bfe` from the sibling S0-0 branch. Restore `94224bfe:pipeline/evaluation/orthogonal_scorecard.py` and `94224bfe:pipeline/evaluation/basis_registry.json` together under `build/orth_s0_ce/scorecard_snapshot/` using `git show` before the scorecard stage. These are paths in the sibling commit; the report records both hashes.

Validation passed: the numerical self-check, all 11 agent-rule tests, summary schema validation, and branch preflight. Test logs remain under `build/orth_s0_ce/`.

Every data stage writes an opened-path manifest from observed Python opens and explicit file handles used by Arrow. Locked-path counts derive from the observed paths. Split identities and exclusion-only answer keys are the only metadata read before selection. No confirmation spectrum or outcome enters an audit or probe.

Parquet indices, individual reconstruction results, trajectory features and opened-path manifests remain under `build/orth_s0_ce/`. Their absolute paths, sizes and SHA-256 hashes are in the report. Keep this worktree until the integrator retains these inputs. Resource logs record peak resident memory; every run uses CPU only and 0.0 CU.

The coordinator must arrange independent review and any experiment archive entry. The current record does not authorize compute or promotion.
