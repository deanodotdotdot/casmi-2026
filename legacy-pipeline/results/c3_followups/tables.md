# Class-3 follow-up tables

Source: [readings.json](readings.json), produced by [run.py](../../rankers/class3_followups/run.py). Deltas use paired molecule bootstrap 95% intervals (4,000 draws, seed 20261107). Each candidate is compared independently with the frozen original channel.

All panels are adaptive development evidence. Exact and radius-0.7 conditions use the recorded depth-1000 search; radius is a post-filter approximation. The original screen is part of all DEV; the additional panel is not independent confirmation. The full [novelty distributions](novelty.md) apply to every arm in the corresponding population.

## all_dev

| Condition / population | n | Method | MRR | Δ MRR vs original [95% CI] | Answer reached | Gained / lost |
|---|---:|---|---:|---|---:|---:|
| exact / all | 2146 | Original channel | 0.0446 | +0.0000 [+0.0000, +0.0000] | 237 | 0 / 0 |
| exact / all | 2146 | Mass-compatible retrieval | 0.0508 | +0.0062 [+0.0037, +0.0089] | 279 | 39 / 9 |
| exact / all | 2146 | Conjugate exchange | 0.0474 | +0.0028 [+0.0014, +0.0045] | 252 | 13 / 0 |
| exact / all | 2146 | Conjugate + core | 0.0467 | +0.0021 [+0.0005, +0.0040] | 264 | 16 / 7 |
| exact / would-be 3 | 1010 | Original channel | 0.0051 | +0.0000 [+0.0000, +0.0000] | 15 | 0 / 0 |
| exact / would-be 3 | 1010 | Mass-compatible retrieval | 0.0065 | +0.0014 [-0.0001, +0.0034] | 18 | 3 / 1 |
| exact / would-be 3 | 1010 | Conjugate exchange | 0.0078 | +0.0027 [+0.0007, +0.0051] | 22 | 6 / 0 |
| exact / would-be 3 | 1010 | Conjugate + core | 0.0059 | +0.0008 [-0.0001, +0.0021] | 22 | 3 / 1 |
| r0.7 / all | 2146 | Original channel | 0.0248 | +0.0000 [+0.0000, +0.0000] | 154 | 0 / 0 |
| r0.7 / all | 2146 | Mass-compatible retrieval | 0.0300 | +0.0052 [+0.0030, +0.0076] | 196 | 32 / 9 |
| r0.7 / all | 2146 | Conjugate exchange | 0.0276 | +0.0028 [+0.0014, +0.0045] | 171 | 14 / 0 |
| r0.7 / all | 2146 | Conjugate + core | 0.0269 | +0.0021 [+0.0007, +0.0037] | 178 | 14 / 4 |
| r0.7 / would-be 3 | 1010 | Original channel | 0.0007 | +0.0000 [+0.0000, +0.0000] | 8 | 0 / 0 |
| r0.7 / would-be 3 | 1010 | Mass-compatible retrieval | 0.0018 | +0.0011 [-0.0001, +0.0027] | 14 | 4 / 1 |
| r0.7 / would-be 3 | 1010 | Conjugate exchange | 0.0036 | +0.0029 [+0.0009, +0.0054] | 16 | 7 / 0 |
| r0.7 / would-be 3 | 1010 | Conjugate + core | 0.0015 | +0.0008 [-0.0001, +0.0021] | 15 | 3 / 1 |

## original600

| Condition / population | n | Method | MRR | Δ MRR vs original [95% CI] | Answer reached | Gained / lost |
|---|---:|---|---:|---|---:|---:|
| exact / all | 600 | Original channel | 0.0385 | +0.0000 [+0.0000, +0.0000] | 60 | 0 / 0 |
| exact / all | 600 | Mass-compatible retrieval | 0.0472 | +0.0087 [+0.0038, +0.0143] | 77 | 14 / 2 |
| exact / all | 600 | Conjugate exchange | 0.0418 | +0.0033 [+0.0008, +0.0067] | 66 | 4 / 0 |
| exact / all | 600 | Conjugate + core | 0.0402 | +0.0017 [-0.0017, +0.0053] | 68 | 4 / 2 |
| exact / would-be 3 | 200 | Original channel | 0.0075 | +0.0000 [+0.0000, +0.0000] | 4 | 0 / 0 |
| exact / would-be 3 | 200 | Mass-compatible retrieval | 0.0100 | +0.0025 [+0.0000, +0.0075] | 5 | 1 / 0 |
| exact / would-be 3 | 200 | Conjugate exchange | 0.0125 | +0.0050 [+0.0000, +0.0125] | 6 | 2 / 0 |
| exact / would-be 3 | 200 | Conjugate + core | 0.0075 | +0.0000 [+0.0000, +0.0000] | 4 | 0 / 0 |
| r0.7 / all | 600 | Original channel | 0.0213 | +0.0000 [+0.0000, +0.0000] | 38 | 0 / 0 |
| r0.7 / all | 600 | Mass-compatible retrieval | 0.0272 | +0.0058 [+0.0018, +0.0107] | 53 | 8 / 1 |
| r0.7 / all | 600 | Conjugate exchange | 0.0263 | +0.0050 [+0.0017, +0.0092] | 46 | 6 / 0 |
| r0.7 / all | 600 | Conjugate + core | 0.0235 | +0.0022 [+0.0000, +0.0050] | 43 | 4 / 1 |
| r0.7 / would-be 3 | 200 | Original channel | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1 | 0 / 0 |
| r0.7 / would-be 3 | 200 | Mass-compatible retrieval | 0.0025 | +0.0025 [+0.0000, +0.0075] | 4 | 1 / 0 |
| r0.7 / would-be 3 | 200 | Conjugate exchange | 0.0075 | +0.0075 [+0.0000, +0.0175] | 4 | 3 / 0 |
| r0.7 / would-be 3 | 200 | Conjugate + core | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1 | 0 / 0 |

## additional1546

| Condition / population | n | Method | MRR | Δ MRR vs original [95% CI] | Answer reached | Gained / lost |
|---|---:|---|---:|---|---:|---:|
| exact / all | 1546 | Original channel | 0.0470 | +0.0000 [+0.0000, +0.0000] | 177 | 0 / 0 |
| exact / all | 1546 | Mass-compatible retrieval | 0.0522 | +0.0052 [+0.0023, +0.0082] | 202 | 25 / 7 |
| exact / all | 1546 | Conjugate exchange | 0.0496 | +0.0027 [+0.0010, +0.0045] | 186 | 9 / 0 |
| exact / all | 1546 | Conjugate + core | 0.0493 | +0.0023 [+0.0005, +0.0044] | 196 | 12 / 5 |
| exact / would-be 3 | 810 | Original channel | 0.0046 | +0.0000 [+0.0000, +0.0000] | 11 | 0 / 0 |
| exact / would-be 3 | 810 | Mass-compatible retrieval | 0.0057 | +0.0011 [-0.0002, +0.0031] | 13 | 2 / 1 |
| exact / would-be 3 | 810 | Conjugate exchange | 0.0067 | +0.0021 [+0.0002, +0.0046] | 16 | 4 / 0 |
| exact / would-be 3 | 810 | Conjugate + core | 0.0056 | +0.0010 [-0.0001, +0.0026] | 18 | 3 / 1 |
| r0.7 / all | 1546 | Original channel | 0.0261 | +0.0000 [+0.0000, +0.0000] | 116 | 0 / 0 |
| r0.7 / all | 1546 | Mass-compatible retrieval | 0.0311 | +0.0050 [+0.0023, +0.0078] | 143 | 24 / 8 |
| r0.7 / all | 1546 | Conjugate exchange | 0.0281 | +0.0019 [+0.0006, +0.0036] | 125 | 8 / 0 |
| r0.7 / all | 1546 | Conjugate + core | 0.0282 | +0.0021 [+0.0005, +0.0039] | 135 | 10 / 3 |
| r0.7 / would-be 3 | 810 | Original channel | 0.0009 | +0.0000 [+0.0000, +0.0000] | 7 | 0 / 0 |
| r0.7 / would-be 3 | 810 | Mass-compatible retrieval | 0.0016 | +0.0007 [-0.0001, +0.0023] | 10 | 3 / 1 |
| r0.7 / would-be 3 | 810 | Conjugate exchange | 0.0026 | +0.0017 [+0.0002, +0.0038] | 12 | 4 / 0 |
| r0.7 / would-be 3 | 810 | Conjugate + core | 0.0019 | +0.0010 [-0.0001, +0.0026] | 14 | 3 / 1 |

## Class-1/2 insertion costs

The base ranks are the held-out fold predictions from gap-crossfit2, which follows the v20 fitting recipe. No fit contains the molecule whose rank is read. The 609-ID A/B universe has 480 class1_refs predictions. The groups overlap and must not be added together.

Pool answers remain visible for costs. The class-3 channel cannot rescue those answers; its insertions can only shift their existing positions. These are channel-insertion effects on the frozen cross-fit, not a rerun or refit of the entire pipeline.

| Group | n | Method | Pool MRR | With channel | Δ vs pool-only [95% CI] | Δ vs original channel [95% CI] | Insertion share |
|---|---:|---|---:|---:|---|---|---:|
| class1_refs | 480 | Original channel | 0.9375 | 0.9353 | -0.0022 [-0.0038, -0.0008] | +0.0000 [+0.0000, +0.0000] | 24.6% |
| class1_refs | 480 | Mass-compatible retrieval | 0.9375 | 0.9344 | -0.0032 [-0.0051, -0.0015] | -0.0010 [-0.0022, +0.0000] | 30.8% |
| class1_refs | 480 | Conjugate exchange | 0.9375 | 0.9353 | -0.0022 [-0.0038, -0.0008] | +0.0000 [+0.0000, +0.0000] | 25.0% |
| class1_refs | 480 | Conjugate + core | 0.9375 | 0.9345 | -0.0030 [-0.0050, -0.0014] | -0.0009 [-0.0023, +0.0002] | 28.5% |
| class2_A | 379 | Original channel | 0.8787 | 0.8737 | -0.0051 [-0.0077, -0.0026] | +0.0000 [+0.0000, +0.0000] | 22.4% |
| class2_A | 379 | Mass-compatible retrieval | 0.8787 | 0.8735 | -0.0053 [-0.0080, -0.0028] | -0.0002 [-0.0021, +0.0018] | 28.5% |
| class2_A | 379 | Conjugate exchange | 0.8787 | 0.8737 | -0.0051 [-0.0077, -0.0026] | +0.0000 [+0.0000, +0.0000] | 22.4% |
| class2_A | 379 | Conjugate + core | 0.8787 | 0.8732 | -0.0055 [-0.0083, -0.0030] | -0.0004 [-0.0013, +0.0000] | 26.1% |
| class2_B | 230 | Original channel | 0.8168 | 0.8132 | -0.0036 [-0.0065, -0.0011] | +0.0000 [+0.0000, +0.0000] | 17.8% |
| class2_B | 230 | Mass-compatible retrieval | 0.8168 | 0.8096 | -0.0072 [-0.0115, -0.0033] | -0.0036 [-0.0068, -0.0010] | 33.9% |
| class2_B | 230 | Conjugate exchange | 0.8168 | 0.8132 | -0.0036 [-0.0065, -0.0011] | +0.0000 [+0.0000, +0.0000] | 17.8% |
| class2_B | 230 | Conjugate + core | 0.8168 | 0.8102 | -0.0067 [-0.0109, -0.0028] | -0.0030 [-0.0061, -0.0007] | 22.2% |
| regrouped_kept | 230 | Original channel | 0.5866 | 0.5758 | -0.0108 [-0.0155, -0.0064] | +0.0000 [+0.0000, +0.0000] | 17.8% |
| regrouped_kept | 230 | Mass-compatible retrieval | 0.5866 | 0.5711 | -0.0154 [-0.0212, -0.0104] | -0.0047 [-0.0095, -0.0003] | 33.9% |
| regrouped_kept | 230 | Conjugate exchange | 0.5866 | 0.5758 | -0.0108 [-0.0155, -0.0064] | +0.0000 [+0.0000, +0.0000] | 17.8% |
| regrouped_kept | 230 | Conjugate + core | 0.5866 | 0.5735 | -0.0131 [-0.0182, -0.0083] | -0.0023 [-0.0055, +0.0006] | 22.2% |
| regrouped_resampled | 230 | Original channel | 0.5568 | 0.5462 | -0.0106 [-0.0152, -0.0062] | +0.0000 [+0.0000, +0.0000] | 17.8% |
| regrouped_resampled | 230 | Mass-compatible retrieval | 0.5568 | 0.5416 | -0.0151 [-0.0208, -0.0100] | -0.0045 [-0.0094, -0.0002] | 33.9% |
| regrouped_resampled | 230 | Conjugate exchange | 0.5568 | 0.5462 | -0.0106 [-0.0152, -0.0062] | +0.0000 [+0.0000, +0.0000] | 17.8% |
| regrouped_resampled | 230 | Conjugate + core | 0.5568 | 0.5439 | -0.0129 [-0.0180, -0.0081] | -0.0023 [-0.0054, +0.0006] | 22.2% |

No public-board score is projected. The repository's public-board noise floor is 0.03; a smaller public-score difference would not establish that a candidate is better.
