# Stacked test: frag2, analogue (frag2_analogue_plain_dev)

Code 3d1a86b; molecules {'tier2': 3172, 'tier1': 2146, 'regrouped': 232}; restricted to build/rankers/regroup/dev_all.txt; 388.1 s.

Tier 2 out of fold (20/40/40 mix): base 0.4608, stacked 0.487; stacked - base {'n': 3172, 'difference': 0.0263, 'ci95': [0.0227, 0.0296], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6866 | 0.6705 | 0.668 | 0.4045 |
| base | 0.6232 | 0.6126 | 0.6147 | 0.3705 |
| S5 shipped | 0.6232 | 0.6126 | 0.6147 | 0.3705 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0634 [+0.0542, +0.0728] | +0.0532 [+0.0449, +0.0619] | +0.0340 [+0.0291, +0.0388] |
| stacked - S5 shipped | +0.0634 [+0.0542, +0.0728] | +0.0532 [+0.0449, +0.0619] | +0.0340 [+0.0291, +0.0388] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 894 | 0.5211 | 0.5037 | 0.0174 [0.0117, 0.0231] | 0.8664 | 0.8403 |
| would-be B | 242 | 0.4774 | 0.4343 | 0.0432 [0.0257, 0.0613] | 0.7749 | 0.6983 |
| np slice | 171 | 0.5428 | 0.5389 | 0.0039 [-0.0074, 0.0154] | 0.9192 | 0.9231 |

Regrouped would-be-B (class2, n = 232): stacked 0.3132, base 0.187, S5 shipped 0.187; stacked - S5 shipped 0.1262 [0.0971, 0.155].

Exported predict/rerank_model_frag2_analogue_plain_dev.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, read only, not trained on) out of fold, class2 (n = 3077): stacked 0.1754 [0.1661, 0.1849], base 0.0932; stacked - base 0.0822 [0.0768, 0.0882].
