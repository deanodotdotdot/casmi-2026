# Stacked test: frag2 (frag2_clean)

Code 80c593f-dirty; molecules {'tier2': 699, 'tier1': 1875, 'regrouped': 315}; restricted to build/rankers/glacier/clean_ids.txt; 80.4 s.

Tier 2 out of fold (20/40/40 mix): base 0.4227, stacked 0.4338; stacked - base {'n': 699, 'difference': 0.0111, 'ci95': [0.004, 0.0188], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.593 | 0.593 | 0.5771 | 0.3494 |
| base | 0.5806 | 0.5796 | 0.5578 | 0.3392 |
| S5 shipped | 0.5825 | 0.58 | 0.5618 | 0.3412 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0124 [+0.0065, +0.0179] | +0.0193 [+0.0132, +0.0253] | +0.0102 [+0.0068, +0.0133] |
| stacked - S5 shipped | +0.0105 [+0.0039, +0.0169] | +0.0153 [+0.0084, +0.0217] | +0.0082 [+0.0044, +0.0118] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 538 | 0.4894 | 0.4795 | 0.0098 [0.0014, 0.0183] | 0.8098 | 0.7922 |
| would-be B | 327 | 0.4493 | 0.4344 | 0.0149 [0.0045, 0.026] | 0.7287 | 0.6977 |
| np slice | 14 | 0.4457 | 0.4429 | 0.0029 [-0.0469, 0.0517] | 0.7738 | 0.7738 |

Regrouped would-be-B (class2, n = 315): stacked 0.2166, base 0.1717, S5 shipped 0.1738; stacked - S5 shipped 0.0429 [0.026, 0.0608].
