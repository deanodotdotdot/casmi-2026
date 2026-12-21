# Re-rank variants side by side (merge_rerank_combined4, merge_rerank_combined3, merge_rerank_frag2_glacier, merge_rerank)

Code b0a7f49-dirty; tier 1 molecules 1428, regrouped 212; restricted to build/rankers/combined/clean_mist_glacier.txt.

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| merge_rerank_combined4 | 0.6046 | 0.603 | 0.5912 | 0.3574 [0.3444, 0.3689] |
| merge_rerank_combined3 | 0.6139 | 0.6045 | 0.5989 | 0.3623 [0.3492, 0.3734] |
| merge_rerank_frag2_glacier | 0.5691 | 0.5666 | 0.5631 | 0.3391 [0.3266, 0.3508] |
| merge_rerank | 0.5018 | 0.4973 | 0.4871 | 0.2952 [0.2824, 0.3072] |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| merge_rerank_combined3 - merge_rerank_combined4 | +0.0092 [+0.0031, +0.0161] | +0.0076 [+0.0013, +0.0146] | +0.0049 [+0.0014, +0.0087] |
| merge_rerank_frag2_glacier - merge_rerank_combined4 | -0.0355 [-0.0476, -0.0236] | -0.0281 [-0.0394, -0.0166] | -0.0183 [-0.0248, -0.0121] |
| merge_rerank - merge_rerank_combined4 | -0.1028 [-0.1178, -0.0887] | -0.1041 [-0.1198, -0.0887] | -0.0622 [-0.0708, -0.0536] |

| group (20/40/40) | n | merge_rerank_combined4 | merge_rerank_combined3 | merge_rerank_frag2_glacier | merge_rerank |
|---|---|---|---|---|---|
| would-be A | 204 | 0.4662 | 0.4716 | 0.4614 | 0.4407 |
| would-be B | 223 | 0.4867 | 0.4899 | 0.4717 | 0.4229 |
| np slice | 9 | 0.3926 | 0.413 | 0.3963 | 0.3722 |

Regrouped would-be-B (class2, n = 212): merge_rerank_combined4 0.3452, merge_rerank_combined3 0.3451, merge_rerank_frag2_glacier 0.2561, merge_rerank 0.1653; merge_rerank_combined3 - merge_rerank_combined4 -0.0001 [-0.0168, +0.0156]; merge_rerank_frag2_glacier - merge_rerank_combined4 -0.0892 [-0.1171, -0.0645]; merge_rerank - merge_rerank_combined4 -0.1800 [-0.2185, -0.1467].
