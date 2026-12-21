| group | n | P | rule | rule − P [95 %] | swapped | gained / lost |
|---|---:|---:|---:|---|---:|---|
| class1_refs | 480 | 0.9169 | 0.9096 | -0.0073 [-0.0135, -0.0021] | 10 | 1 / 8 |
| class2_A | 379 | 0.8470 | 0.8166 | -0.0303 [-0.0435, -0.0185] | 32 | 2 / 25 |
| class2_B | 230 | 0.7567 | 0.7632 | +0.0065 [+0.0000, +0.0152] | 4 | 3 / 0 |
| regrouped_kept | 230 | 0.5782 | 0.5717 | -0.0065 [-0.0152, +0.0000] | 11 | 0 / 3 |
| regrouped_resampled | 230 | 0.5559 | 0.5559 | +0.0000 [+0.0000, +0.0000] | 8 | 0 / 0 |
| class2_A_refs0 | 51 | 0.6423 | 0.6129 | -0.0294 [-0.0588, +0.0000] | 4 | 0 / 3 |
| class2_B_refs0 | 78 | 0.6149 | 0.6278 | +0.0128 [+0.0000, +0.0321] | 3 | 2 / 0 |
| regrouped_kept_refs0 | 78 | 0.4042 | 0.4042 | +0.0000 [+0.0000, +0.0000] | 6 | 0 / 0 |
| regrouped_resampled_refs0 | 78 | 0.3821 | 0.3821 | +0.0000 [+0.0000, +0.0000] | 6 | 0 / 0 |
| their_first (52) | 52 | 0.3160 | 0.3353 | +0.0192 [+0.0000, +0.0481] | 3 | 2 / 0 |
| ours_first (123) | 123 | 1.0000 | 0.9634 | -0.0366 [-0.0610, -0.0163] | 9 | 0 / 9 |

Expected board delta (regrouped term the mean of the two tables): p2B 0: -0.0099 [-0.0143, -0.0057], p2B 0.1: -0.0102 [-0.0148, -0.0061], p2B 0.2: -0.0105 [-0.0150, -0.0064], p2B 0.3: -0.0109 [-0.0154, -0.0067]
Test-like board delta (0.19 x class1_refs + 0.28 x class2_A (refs 0) + 0.16 x mean of the two regrouped tables (refs 0)): -0.0096 [-0.0198, -0.0014]

Condition counts: class1_refs: {'lists_with_two': 480, 'same_composition': 438, 'same_and_votes_ge3': 16, 'swapped': 10}; class2_A: {'lists_with_two': 379, 'same_composition': 327, 'same_and_votes_ge3': 35, 'swapped': 32}; class2_B: {'lists_with_two': 230, 'same_composition': 189, 'same_and_votes_ge3': 9, 'swapped': 4}; regrouped_kept: {'lists_with_two': 220, 'same_composition': 186, 'same_and_votes_ge3': 17, 'swapped': 11}; regrouped_resampled: {'lists_with_two': 220, 'same_composition': 185, 'same_and_votes_ge3': 13, 'swapped': 8}
