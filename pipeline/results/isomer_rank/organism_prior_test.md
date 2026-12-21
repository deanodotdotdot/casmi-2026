# The organism prior's test

2026-11-13. Written by [`scripts/organism_prior_test.py`](scripts/organism_prior_test.py) from [`organism_prior.json`](organism_prior.json) (`evaluation_refit.py`, with the readings' page [organism_prior.md](organism_prior.md)). The change and the rule are section 10 of [the design note](../../docs/ranking-evidence-model.md), committed before the run: each source's share spread in proportion to (1 + organisms), everything else as the flat tier 3 (`joint_ana`).

**The rule's verdict: the organism prior fails.** CASMI 2022 transfer's never-seen molecules with no reference left and an annotated answer (172), board-like MRR@25: 0.367 → 0.387, +0.020 [-0.005, +0.046] (43 up, 39 down).

Board-like MRR@25, the flat tier 3 → with the organism prior, paired by molecule (95 % interval). The development datasets are read on folds 0 to 4; CASMI 2022 transfer and CASMI 2017 are the external check, read once.

| dataset | every molecule | never seen | never seen, no reference left | … annotated answer | never seen, PubChem-only answer |
|---|---|---|---|---|---|
| Enveda natural products | 0.824 → 0.866, +0.042 [+0.019, +0.066] (21 up, 1 down) | 0.824 → 0.866, +0.042 [+0.019, +0.066] (21 up, 1 down) | – | – | 1.000 → 1.000, +0.000 [+0.000, +0.000] (0 up, 0 down) |
| TIMS Bench plant standards | 0.882 → 0.971, +0.088 [+0.000, +0.176] (3 up, 0 down) | 0.882 → 0.971, +0.088 [+0.000, +0.176] (3 up, 0 down) | – | – | – |
| Public natural products | 0.708 → 0.711, +0.004 [-0.003, +0.010] (391 up, 371 down) | 0.659 → 0.678, +0.019 [+0.008, +0.031] (126 up, 79 down) | 0.485 → 0.538, +0.053 [+0.012, +0.100] (10 up, 5 down) | 0.485 → 0.538, +0.053 [+0.012, +0.100] (10 up, 5 down) | – |
| GNPS timsTOF stress | 0.661 → 0.663, +0.002 [+0.001, +0.004] (122 up, 58 down) | 0.458 → 0.466, +0.008 [+0.004, +0.011] (71 up, 20 down) | 0.405 → 0.410, +0.004 [-0.007, +0.017] (11 up, 7 down) | 0.510 → 0.520, +0.010 [-0.003, +0.033] (1 up, 2 down) | 0.753 → 0.754, +0.001 [-0.003, +0.005] (17 up, 7 down) |
| CASMI 2022 transfer (external) | 0.395 → 0.403, +0.008 [-0.003, +0.019] (75 up, 54 down) | 0.321 → 0.330, +0.009 [-0.004, +0.021] (71 up, 52 down) | 0.294 → 0.302, +0.009 [-0.004, +0.021] (70 up, 52 down) | 0.367 → 0.387, +0.020 [-0.005, +0.046] (43 up, 39 down) | 0.231 → 0.230, -0.001 [-0.010, +0.008] (27 up, 13 down) |
| CASMI 2017 (external) | 0.702 → 0.726, +0.023 [-0.001, +0.050] (19 up, 9 down) | 0.563 → 0.549, -0.014 [-0.055, +0.016] (7 up, 5 down) | 0.318 → 0.350, +0.032 [+0.008, +0.060] (6 up, 1 down) | 0.336 → 0.375, +0.039 [+0.010, +0.073] (5 up, 1 down) | 0.246 → 0.249, +0.003 [+0.000, +0.007] (1 up, 0 down) |
