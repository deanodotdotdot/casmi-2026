| group | n | base (tier 2 only) | crossfit2 | calrefit | calrefit − crossfit2 [95 %] | better / worse | recovered / lost |
|---|---:|---:|---:|---:|---|---|---|
| class1_refs | 480 | 0.9098 | 0.9375 | 0.9340 | -0.0035 [-0.0116, +0.0048] | 11 / 14 | 0 / 0 |
| class2_A | 379 | 0.8364 | 0.8787 | 0.8755 | -0.0033 [-0.0145, +0.0088] | 15 / 22 | 2 / 0 |
| class2_B | 230 | 0.7556 | 0.8168 | 0.8363 | +0.0195 [-0.0008, +0.0392] | 20 / 6 | 6 / 1 |
| class2_A_refs0 | 51 | 0.6505 | 0.7155 | 0.7180 | +0.0025 [-0.0252, +0.0309] | 4 / 6 | 1 / 0 |
| class2_B_refs0 | 78 | 0.6157 | 0.6616 | 0.6920 | +0.0305 [-0.0144, +0.0763] | 10 / 1 | 6 / 1 |

Partial board delta (0.19 x class1_refs + 0.28 x class2_A; the regrouped term (p2B x regrouped) is not read): all -0.0016 [-0.0050, +0.0021]; test-like (class2_A refs 0) +0.0000 [-0.0084, +0.0080]; within 5 ppm -0.0028 [-0.0062, +0.0003]

Per fold (calrefit − crossfit2):

| fold | class1_refs | class2_A | class2_B |
|---|---|---|---|
| 0 | -0.0155 (n 96, 1/4) | -0.0114 (n 75, 1/7) | +0.0192 (n 47, 5/1) |
| 1 | -0.0002 (n 96, 2/2) | +0.0129 (n 75, 3/3) | +0.0213 (n 47, 4/2) |
| 2 | +0.0133 (n 96, 5/1) | +0.0016 (n 76, 5/3) | +0.0304 (n 46, 5/1) |
| 3 | -0.0003 (n 96, 2/1) | -0.0062 (n 77, 3/2) | +0.0113 (n 45, 3/1) |
| 4 | -0.0149 (n 96, 1/6) | -0.0131 (n 76, 3/7) | +0.0148 (n 45, 3/1) |

By the consensus precursor error |ppm_consensus| (results/public_compare/per_molecule.csv):

| group | band | n | crossfit2 | calrefit | calrefit − crossfit2 [95 %] | better / worse |
|---|---|---:|---:|---:|---|---|
| class1_refs | within 2 ppm | 284 | 0.9378 | 0.9270 | -0.0107 [-0.0231, -0.0001] | 5 / 11 |
| class1_refs | 2 to 5 ppm | 190 | 0.9401 | 0.9472 | +0.0071 [-0.0007, +0.0189] | 5 / 3 |
| class1_refs | beyond 5 ppm | 6 | 0.8431 | 0.8452 | +0.0021 [+0.0000, +0.0063] | 1 / 0 |
| class1_refs | within 5 ppm (the test spectra's range) | 474 | 0.9387 | 0.9351 | -0.0036 [-0.0121, +0.0042] | 10 / 14 |
| class2_A | within 2 ppm | 218 | 0.8918 | 0.8843 | -0.0075 [-0.0207, +0.0053] | 7 / 11 |
| class2_A | 2 to 5 ppm | 146 | 0.9065 | 0.8985 | -0.0079 [-0.0240, +0.0056] | 4 / 10 |
| class2_A | beyond 5 ppm | 15 | 0.4197 | 0.5231 | +0.1034 [+0.0002, +0.2699] | 4 / 1 |
| class2_A | within 5 ppm (the test spectra's range) | 364 | 0.8977 | 0.8900 | -0.0077 [-0.0180, +0.0022] | 11 / 21 |
| class2_B | within 2 ppm | 125 | 0.8702 | 0.8820 | +0.0118 [-0.0007, +0.0274] | 7 / 3 |
| class2_B | 2 to 5 ppm | 85 | 0.8494 | 0.8600 | +0.0106 [-0.0151, +0.0378] | 7 / 2 |
| class2_B | beyond 5 ppm | 20 | 0.3444 | 0.4497 | +0.1052 [-0.0718, +0.2917] | 6 / 1 |
| class2_B | within 5 ppm (the test spectra's range) | 210 | 0.8618 | 0.8731 | +0.0113 [-0.0012, +0.0248] | 14 / 5 |

mass_error_ppm gain share per fold: calrefit {'0': 0.00219, '1': 0.00216, '2': 0.00196, '3': 0.00197, '4': 0.00183}; crossfit2 {'0': None, '1': None, '2': None, '3': None, '4': 0.00262} (None: below its 25th share); base arm None
mass_error_ppm splits per fold: calrefit {'0': {'splits': 148, 'share_of_splits': 0.01502}, '1': {'splits': 137, 'share_of_splits': 0.01392}, '2': {'splits': 141, 'share_of_splits': 0.01424}, '3': {'splits': 147, 'share_of_splits': 0.01493}, '4': {'splits': 139, 'share_of_splits': 0.01402}}; crossfit2 {'0': {'splits': 178, 'share_of_splits': 0.01791}, '1': {'splits': 162, 'share_of_splits': 0.0165}, '2': {'splits': 167, 'share_of_splits': 0.017}, '3': {'splits': 187, 'share_of_splits': 0.01887}, '4': {'splits': 179, 'share_of_splits': 0.01816}}; base arm {'splits': 107, 'share_of_splits': 0.01123}
