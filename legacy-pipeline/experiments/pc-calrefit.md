# pc-calrefit

## Hypothesis

Trees refitted on precursor-calibrated tier-1 rows (the champion recipe, cross-fitted) learn a centred mass error and read higher than the same recipe on uncalibrated rows.

## Outcome

Null on the test-like population. gap-crossfit2's recipe and folds with the tier-1 class1/class2 rows taken from the
calibrated table (training and reading), paired per molecule against crossfit2: class1_refs −0.0035 [−0.0116, +0.0048]
(480), class2_A −0.0033 [−0.0145, +0.0088] (379), class2_B +0.0195 [−0.0008, +0.0392] (230); within 5 ppm (the test
spectra's range) class2_A −0.0077, class2_B +0.0113, partial board delta −0.0028 [−0.0062, +0.0003], all inside the
reseed floor (0.017). The B gain is carried by the dev set's tail beyond 5 ppm (answers the shifted window brings into
the table), which the test spectra do not have. `mass_error_ppm` is an absolute error: calibration shrinks the
answers' median from 1.78 to 0.80 ppm, and the refitted trees use it slightly less (splits 137–148 against 162–187).
Regrouped groups not read; class1_k* and regrouped training rows stay uncalibrated. Recommendation: drop.

## Evidence

`results/pc/calrefit/README.md`, `calrefit.json`, `screen.md`, `per_molecule.csv`, `candidate.md`;
script `rankers/pc_calrefit/calrefit.py` (procedure check `control.py`: 720 of 720 trees equal crossfit2's fold-0 model).

## Revisit when

A signed mass-error column computed from the calibrated precursor exists (the trees cannot learn a signed bias from an
absolute error), or test spectra are found beyond 5 ppm; read then with calibrated regrouped tables too.

## Completion receipt

Recorded by `lab finish` at commit `9842bf4e3d407f49d40c6d789dcb7a1745dc914b` (`experiments/pc-calrefit.result.json`).

- `/home/dean/mass-spec-pc-calrefit/results/pc/calrefit/README.md` — SHA256 `68e5afafba19628154e32d55f34d7352a195f13df8c62aa9c5436af3fde3cc9a`
- `/home/dean/mass-spec-pc-calrefit/results/pc/calrefit/calrefit.json` — SHA256 `549ece790d94c34beb5c22aad4c0f0878497e1772b0c666f7f72be2f095b5be2`
- `/home/dean/mass-spec-pc-calrefit/results/pc/calrefit/screen.md` — SHA256 `1faff31187792dc81754a3644b620e3028f2a6dfcaec9448b075b2b7385677c4`
- `/home/dean/mass-spec-pc-calrefit/results/pc/calrefit/candidate.md` — SHA256 `ec64fa792ee6a764dfca8476fa7ce275226449da836ce21a7d11ed68f1efb0fa`
- `/home/dean/mass-spec-pc-calrefit/results/pc/calrefit/per_molecule.csv` — SHA256 `8d0ff090752ec0b4b05a8dbe879aca25bc628c4b619b07d66f85e635636495c5`
- `/home/dean/mass-spec-pc-calrefit/experiments/pc-calrefit.md` — SHA256 `38f293f00dbf59536c3df3d9832a089edc979c8872d072e616f43d26f2325367`
