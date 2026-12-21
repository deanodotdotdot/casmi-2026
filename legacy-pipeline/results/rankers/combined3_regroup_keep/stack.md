# Stacked test: frag2, glacier, analogue (combined3_regroup_keep)

Code 3d1a86b; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 120.5 s.

Tier 2 out of fold (20/40/40 mix): base 0.426, stacked 0.4571; stacked - base {'n': 699, 'difference': 0.0311, 'ci95': [0.0205, 0.0409], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6301 | 0.6221 | 0.607 | 0.3688 |
| base | 0.5351 | 0.5318 | 0.5102 | 0.3111 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0950 [+0.0803, +0.1098] | +0.0968 [+0.0824, +0.1122] | +0.0577 [+0.0494, +0.0664] |
| stacked - S5 shipped | +0.0806 [+0.0665, +0.0952] | +0.0753 [+0.0613, +0.0904] | +0.0462 [+0.0380, +0.0551] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5182 | 0.4835 | 0.0347 [0.0221, 0.048] | 0.8519 | 0.7966 |
| would-be B | 230 | 0.4712 | 0.4315 | 0.0397 [0.0191, 0.0617] | 0.7687 | 0.6949 |
| np slice | 14 | 0.444 | 0.4429 | 0.0012 [-0.0607, 0.0714] | 0.75 | 0.7738 |

Regrouped would-be-B (class2, n = 220): stacked 0.52, base 0.2747, S5 shipped 0.1846; stacked - S5 shipped 0.3354 [0.2935, 0.3815].

Exported predict/rerank_model_combined3_regroup_keep.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (keep, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.6677 [0.6358, 0.7002], base 0.6385; stacked - base 0.0292 [0.0113, 0.0475].
