| group | n | base | routed | delta [95 %] | better / worse |
|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | 0.9179 | +0.0111 [+0.0023, +0.0203] | 30 / 16 |
| class2_A | 379 | 0.8364 | 0.8225 | -0.0139 [-0.0284, -0.0006] | 27 / 32 |
| class2_B | 230 | 0.7556 | 0.7523 | -0.0033 [-0.0215, +0.0149] | 14 / 15 |
| regrouped_kept | 230 | 0.5868 | 0.5888 | +0.0020 [-0.0126, +0.0177] | 21 / 17 |
| regrouped_resampled | 230 | 0.5602 | 0.5800 | +0.0198 [+0.0055, +0.0355] | 27 / 9 |
| class2_A_refs0 | 51 | 0.6505 | 0.6072 | -0.0433 [-0.0989, +0.0045] | 4 / 9 |
| class2_B_refs0 | 78 | 0.6157 | 0.5851 | -0.0307 [-0.0663, +0.0012] | 4 / 9 |
| regrouped_kept_refs0 | 78 | 0.4032 | 0.4186 | +0.0155 [-0.0041, +0.0432] | 9 / 3 |
| regrouped_resampled_refs0 | 78 | 0.3862 | 0.4126 | +0.0264 [+0.0036, +0.0576] | 11 / 2 |

Expected board delta (headline groups, regrouped term the mean of the two tables): p2B 0: -0.0018 [-0.0066, +0.0025], p2B 0.1: -0.0007 [-0.0056, +0.0040], p2B 0.2: +0.0004 [-0.0049, +0.0059], p2B 0.3: +0.0015 [-0.0045, +0.0076]
Test-like board delta (0.19 x class1_refs + 0.28 x class2_A (refs 0) + 0.16 x mean of the two regrouped tables (refs 0)): -0.0067 [-0.0223, +0.0077]

| group, slice | n | base | routed | delta [95 %] |
|---|---|---|---|---|
| class1_refs_gnps | 470 | 0.9102 | 0.9213 | +0.0111 [+0.0023, +0.0202] |
| class1_refs_np | 14 | 0.7857 | 0.7976 | +0.0119 [+0.0000, +0.0298] |
| class1_refs_tb | 1 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] |
| class2_A_gnps | 364 | 0.8387 | 0.8267 | -0.0120 [-0.0254, +0.0011] |
| class2_A_np | 14 | 0.7643 | 0.7000 | -0.0643 [-0.2286, +0.0714] |
| class2_A_tb | 1 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] |
| class2_B_gnps | 230 | 0.7556 | 0.7523 | -0.0033 [-0.0215, +0.0149] |
| regrouped_kept_gnps | 230 | 0.5868 | 0.5888 | +0.0020 [-0.0126, +0.0177] |
| regrouped_resampled_gnps | 230 | 0.5602 | 0.5800 | +0.0198 [+0.0055, +0.0355] |

Dev lists by the gate:

| group | n | hit | none | no list | hit share |
|---|---|---|---|---|---|
| class1_refs | 485 | 359 | 126 | 0 | 0.740 |
| class2_A | 379 | 34 | 345 | 0 | 0.090 |
| class2_A_refs0 | 51 | 9 | 42 | 0 | 0.176 |
| class2_B | 230 | 9 | 221 | 0 | 0.039 |
| class2_B_refs0 | 78 | 2 | 76 | 0 | 0.026 |
| regrouped_kept | 230 | 9 | 211 | 10 | 0.039 |
| regrouped_kept_refs0 | 78 | 2 | 66 | 10 | 0.026 |
| regrouped_resampled | 230 | 9 | 211 | 10 | 0.039 |
| regrouped_resampled_refs0 | 78 | 2 | 66 | 10 | 0.026 |

Readings over the lists routed to each expert:

| group / expert | n | base | routed | delta [95 %] | better / worse |
|---|---|---|---|---|---|
| class1_refs/hit | 359 | 0.9537 | 0.9658 | +0.0121 [+0.0031, +0.0221] | 17 / 3 |
| class1_refs/none | 126 | 0.7732 | 0.7814 | +0.0082 [-0.0131, +0.0311] | 13 / 13 |
| class2_A/hit | 34 | 0.7265 | 0.6393 | -0.0872 [-0.1998, +0.0162] | 6 / 10 |
| class2_A/none | 345 | 0.8472 | 0.8405 | -0.0067 [-0.0188, +0.0041] | 21 / 22 |
| class2_A_refs0/hit | 9 | 0.4815 | 0.5529 | +0.0714 [-0.0073, +0.1892] | 3 / 1 |
| class2_A_refs0/none | 42 | 0.6868 | 0.6189 | -0.0679 [-0.1265, -0.0198] | 1 / 8 |
| class2_B/hit | 9 | 0.7222 | 0.7222 | +0.0000 [-0.2037, +0.1667] | 2 / 1 |
| class2_B/none | 221 | 0.7570 | 0.7535 | -0.0034 [-0.0213, +0.0128] | 12 / 14 |
| class2_B_refs0/hit | 2 | 0.3333 | 0.3333 | +0.0000 [+0.0000, +0.0000] | 0 / 0 |
| class2_B_refs0/none | 76 | 0.6231 | 0.5917 | -0.0315 [-0.0693, +0.0007] | 4 / 9 |
| regrouped_kept/hit | 9 | 0.5394 | 0.5926 | +0.0532 [-0.0116, +0.1667] | 2 / 1 |
| regrouped_kept/none | 211 | 0.6166 | 0.6166 | -0.0000 [-0.0162, +0.0155] | 19 / 16 |
| regrouped_kept_refs0/hit | 2 | 0.1979 | 0.2083 | +0.0104 [+0.0000, +0.0208] | 1 / 0 |
| regrouped_kept_refs0/none | 66 | 0.4705 | 0.4884 | +0.0180 [-0.0047, +0.0497] | 8 / 3 |
| regrouped_resampled/hit | 9 | 0.5410 | 0.6521 | +0.1111 [-0.0053, +0.2724] | 3 / 1 |
| regrouped_resampled/none | 211 | 0.5875 | 0.6044 | +0.0168 [+0.0037, +0.0315] | 24 / 8 |
| regrouped_resampled_refs0/hit | 2 | 0.2051 | 0.2292 | +0.0240 [+0.0000, +0.0481] | 1 / 0 |
| regrouped_resampled_refs0/none | 66 | 0.4502 | 0.4807 | +0.0305 [+0.0039, +0.0646] | 10 / 2 |

Shares of total gain (the union of each model's 15 largest):

| column | base | hit expert | none expert |
|---|---|---|---|
| analogue_a1 | 0.0062 | 0.0133 | 0.0049 |
| analogue_ap |  | 0.0022 | 0.0016 |
| analogue_ap_ent |  | 0.0014 | 0.0016 |
| analogue_gap | 0.0347 | 0.0310 | 0.0375 |
| analogue_n |  | 0.0000 | 0.0000 |
| analogue_n50 |  | 0.0033 | 0.0029 |
| analogue_rank | 0.0810 | 0.1857 | 0.0715 |
| analogue_tan_max | 0.0130 | 0.0032 | 0.0218 |
| analogue_tan_top | 0.0190 | 0.0517 | 0.0098 |
| analogue_tan_wmean |  | 0.0025 | 0.0017 |
| analogue_top_sim |  | 0.0017 | 0.0007 |
| analogue_zero |  | 0.0040 | 0.0010 |
| formula_group |  | 0.0006 | 0.0008 |
| frag2_cover |  | 0.0035 | 0.0025 |
| frag2_cover_w | 0.0064 | 0.0058 | 0.0074 |
| frag2_cover_w_gap |  | 0.0025 | 0.0020 |
| frag2_cover_w_rank | 0.0057 | 0.0048 | 0.0065 |
| frag2_precision_rank | 0.0043 | 0.0062 | 0.0050 |
| frag2_weighted_rank | 0.0040 | 0.0064 | 0.0036 |
| glacier_cos_gap | 0.0105 | 0.0059 | 0.0119 |
| glacier_cos_max | 0.0045 | 0.0109 | 0.0075 |
| glacier_cos_rank | 0.0042 | 0.0039 | 0.0048 |
| glacier_cos_z | 0.0164 | 0.0057 | 0.0212 |
| lib_rank | 0.0041 | 0.0066 | 0.0033 |
| n_taxa | 0.0044 | 0.0054 | 0.0035 |
