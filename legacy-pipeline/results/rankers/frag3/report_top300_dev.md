# frag3: the standard report (top300_dev)

Primary column `frag3_weighted` (higher is better); code 9b025ff-dirty; restricted to build/rankers/regroup/dev_all.txt; tier-1 sets over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f).

**Headline: `frag3_weighted` alone, S5 and the contrastive score on the realistic groups** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | S5 | contrastive | frag3_weighted alone |
|---|---|---|---|---|
| class1, refs >= 1 | 1011 | 0.8610 [0.8427, 0.8767] | 0.6480 [0.6234, 0.6706] | 0.2775 [0.2551, 0.2995] |
| class2, would-be A | 894 | 0.8404 [0.8223, 0.8608] | 0.6072 [0.5821, 0.6329] | 0.2218 [0.2015, 0.2444] |
| class2, would-be B | 242 | 0.6986 [0.6527, 0.7417] | 0.6982 [0.6477, 0.7433] | 0.3875 [0.3363, 0.4395] |
| class2, regrouped would-be B | 232 | 0.1863 [0.1541, 0.2214] | 0.1575 [0.1298, 0.1894] | 0.3495 [0.3003, 0.3992] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| frag3_weighted alone - S5 | -0.5835 [-0.6073, -0.5577] | -0.6186 [-0.6449, -0.5917] | -0.3111 [-0.3642, -0.2588] | +0.1632 [+0.1142, +0.2124] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| frag3_weighted alone - S5 | 0.0496 (1011) | 0.0532 (894) | 0.1054 (242) | 0.0982 (232) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| frag3_weighted alone - S5 | -0.2841 [-0.2955, -0.2723] | -0.2678 [-0.2800, -0.2544] | -0.2514 [-0.2667, -0.2355] | -0.2351 [-0.2539, -0.2153] |

## t1 class1, refs >= 1 (n = 1011, answer in S4's first 100 for 0.9862)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.861 | 0.7943 | 0.9486 | 0.8828 |
| s4 | 0.8793 | 0.8299 | 0.9426 |  |
| contrastive | 0.648 | 0.5232 | 0.82 | 0.6831 |
| frag3_explained | 0.2386 | 0.1474 | 0.3373 | 0.3305 |
| frag3_weighted | 0.2775 | 0.182 | 0.3778 | 0.3608 |
| frag3_precision | 0.1702 | 0.0791 | 0.271 | 0.2952 |
| frag3_cover_w | 0.1476 | 0.0673 | 0.2216 | 0.283 |
| frag3_ring_cover | 0.0674 | 0.0237 | 0.089 | 0.1989 |
| frag3_pair_loss | 0.3776 | 0.3264 | 0.4382 | 0.4614 |
| frag3_pair_nb | 0.292 | 0.1968 | 0.4125 | 0.4339 |
| frag3_weighted_rank | 0.0147 | 0.0109 | 0.0188 | 0.063 |
| frag3_weighted_gap | 0.1096 | 0.0455 | 0.1573 | 0.3608 |
| frag3_precision_rank | 0.0153 | 0.0119 | 0.0198 | 0.0606 |
| frag3_precision_gap | 0.0826 | 0.0267 | 0.1197 | 0.2952 |
| frag3_cover_w_rank | 0.0187 | 0.0138 | 0.0247 | 0.067 |
| frag3_cover_w_gap | 0.0763 | 0.0257 | 0.1118 | 0.28 |
| frag3_ring_cover_rank | 0.1265 | 0.1118 | 0.1424 | 0.2492 |
| frag3_ring_cover_gap | 0.0549 | 0.0247 | 0.0752 | 0.1982 |
| frag3_pair_nb_rank | 0.084 | 0.0504 | 0.1187 | 0.225 |
| frag3_pair_nb_gap | 0.232 | 0.1494 | 0.3462 | 0.4339 |

Rank 1 against S5: both right 0.1731, only `frag3_weighted` 0.0089, only S5 0.6212, neither 0.1968; `frag3_weighted` right where S5 is wrong (answer listed): 0.0464.
In S5's 194 near misses `frag3_weighted` scores the answer above S5's first guess 0.4536, below 0.2938, tie 0.2526, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 148 | 0.4466 | 0.8658 | 0.7723 | 0.1923 |
| NP-likeness > 2 | 170 | 0.085 | 0.7169 | 0.4217 | 0.0 |
| single spectrum | 216 | 0.2758 | 0.8137 | 0.5968 | 0.0 |
| np slice | 171 | 0.19 | 0.8483 | 0.5446 | 0.0256 |

## t1 class2, would-be A (n = 894, answer in S4's first 100 for 0.972)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8404 | 0.7696 | 0.9251 | 0.8728 |
| s4 | 0.7426 | 0.6219 | 0.9049 |  |
| contrastive | 0.6072 | 0.4776 | 0.7875 | 0.6489 |
| frag3_explained | 0.1946 | 0.1096 | 0.2852 | 0.2768 |
| frag3_weighted | 0.2218 | 0.1309 | 0.3132 | 0.3 |
| frag3_precision | 0.1536 | 0.0671 | 0.2438 | 0.2548 |
| frag3_cover_w | 0.1214 | 0.047 | 0.1902 | 0.2382 |
| frag3_ring_cover | 0.0662 | 0.0246 | 0.0861 | 0.1835 |
| frag3_pair_loss | 0.3227 | 0.2528 | 0.406 | 0.3994 |
| frag3_pair_nb | 0.2655 | 0.1633 | 0.3937 | 0.3912 |
| frag3_weighted_rank | 0.0148 | 0.0101 | 0.0201 | 0.0622 |
| frag3_weighted_gap | 0.0862 | 0.0324 | 0.1208 | 0.3 |
| frag3_precision_rank | 0.0154 | 0.0112 | 0.0213 | 0.0604 |
| frag3_precision_gap | 0.07 | 0.0213 | 0.0996 | 0.2548 |
| frag3_cover_w_rank | 0.0222 | 0.0157 | 0.0313 | 0.0698 |
| frag3_cover_w_gap | 0.0609 | 0.0201 | 0.0872 | 0.2358 |
| frag3_ring_cover_rank | 0.0956 | 0.0738 | 0.1219 | 0.1993 |
| frag3_ring_cover_gap | 0.0506 | 0.0213 | 0.066 | 0.1826 |
| frag3_pair_nb_rank | 0.0789 | 0.0403 | 0.1174 | 0.2045 |
| frag3_pair_nb_gap | 0.2166 | 0.1286 | 0.3333 | 0.3912 |

Rank 1 against S5: both right 0.1242, only `frag3_weighted` 0.0067, only S5 0.6454, neither 0.2237; `frag3_weighted` right where S5 is wrong (answer listed): 0.0331.
In S5's 181 near misses `frag3_weighted` scores the answer above S5's first guess 0.5304, below 0.2707, tie 0.1989, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 47 | 0.1445 | 0.4864 | 0.6165 | 0.0333 |
| NP-likeness > 2 | 173 | 0.0724 | 0.7043 | 0.3879 | 0.0 |
| single spectrum | 218 | 0.2201 | 0.7921 | 0.5563 | 0.04 |
| np slice | 171 | 0.179 | 0.9235 | 0.5416 | 0.0 |

## t1 class2, would-be B (n = 242, answer in S4's first 100 for 0.9504)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6986 | 0.5868 | 0.8347 | 0.7832 |
| s4 | 0.6502 | 0.5207 | 0.8058 |  |
| contrastive | 0.6982 | 0.5909 | 0.8182 | 0.781 |
| frag3_explained | 0.3332 | 0.2273 | 0.4545 | 0.4766 |
| frag3_weighted | 0.3875 | 0.2769 | 0.5207 | 0.5197 |
| frag3_precision | 0.1811 | 0.0868 | 0.281 | 0.4068 |
| frag3_cover_w | 0.207 | 0.1157 | 0.2851 | 0.4177 |
| frag3_ring_cover | 0.0466 | 0.0124 | 0.062 | 0.1997 |
| frag3_pair_loss | 0.3692 | 0.2769 | 0.4793 | 0.4981 |
| frag3_pair_nb | 0.1697 | 0.0785 | 0.281 | 0.3312 |
| frag3_weighted_rank | 0.0057 | 0.0 | 0.0083 | 0.0693 |
| frag3_weighted_gap | 0.1661 | 0.0744 | 0.2479 | 0.5197 |
| frag3_precision_rank | 0.0059 | 0.0 | 0.0083 | 0.0694 |
| frag3_precision_gap | 0.1122 | 0.0372 | 0.1653 | 0.4068 |
| frag3_cover_w_rank | 0.0117 | 0.0041 | 0.0165 | 0.0807 |
| frag3_cover_w_gap | 0.1203 | 0.0413 | 0.1777 | 0.4134 |
| frag3_ring_cover_rank | 0.2032 | 0.1653 | 0.2562 | 0.38 |
| frag3_ring_cover_gap | 0.0481 | 0.0248 | 0.0744 | 0.199 |
| frag3_pair_nb_rank | 0.063 | 0.0289 | 0.0909 | 0.2082 |
| frag3_pair_nb_gap | 0.1118 | 0.0372 | 0.2314 | 0.3312 |

Rank 1 against S5: both right 0.2273, only `frag3_weighted` 0.0496, only S5 0.3595, neither 0.3636; `frag3_weighted` right where S5 is wrong (answer listed): 0.1364.
In S5's 88 near misses `frag3_weighted` scores the answer above S5's first guess 0.5682, below 0.1591, tie 0.2727, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 160 | 0.4267 | 0.6833 | 0.7242 | 0.1833 |
| NP-likeness > 2 | 23 | 0.1024 | 0.5139 | 0.5866 | 0.0 |
| single spectrum | 75 | 0.2497 | 0.5397 | 0.5367 | 0.0323 |

## t1 regrouped would-be B (class2) (n = 232, answer in S4's first 100 for 0.9009)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1863 | 0.069 | 0.2931 | 0.3306 |
| s4 | 0.1572 | 0.0431 | 0.2543 |  |
| contrastive | 0.1575 | 0.0431 | 0.2845 | 0.2815 |
| frag3_explained | 0.297 | 0.1897 | 0.4267 | 0.4299 |
| frag3_weighted | 0.3495 | 0.2284 | 0.5 | 0.4794 |
| frag3_precision | 0.1689 | 0.0733 | 0.2802 | 0.3955 |
| frag3_cover_w | 0.1883 | 0.0948 | 0.2802 | 0.3982 |
| frag3_ring_cover | 0.0353 | 0.0129 | 0.0388 | 0.1589 |
| frag3_pair_loss | 0.1316 | 0.0474 | 0.2371 | 0.2535 |
| frag3_pair_nb | 0.0554 | 0.0043 | 0.0948 | 0.1852 |
| frag3_weighted_rank | 0.0009 | 0.0 | 0.0043 | 0.0486 |
| frag3_weighted_gap | 0.1479 | 0.0603 | 0.2198 | 0.4794 |
| frag3_precision_rank | 0.0015 | 0.0 | 0.0043 | 0.0492 |
| frag3_precision_gap | 0.1024 | 0.0302 | 0.1552 | 0.3955 |
| frag3_cover_w_rank | 0.0036 | 0.0 | 0.0086 | 0.0551 |
| frag3_cover_w_gap | 0.1099 | 0.0345 | 0.1681 | 0.3934 |
| frag3_ring_cover_rank | 0.08 | 0.0388 | 0.125 | 0.199 |
| frag3_ring_cover_gap | 0.0388 | 0.0259 | 0.0474 | 0.1557 |
| frag3_pair_nb_rank | 0.0285 | 0.0043 | 0.0474 | 0.1346 |
| frag3_pair_nb_gap | 0.0356 | 0.0 | 0.0905 | 0.1852 |

Rank 1 against S5: both right 0.0431, only `frag3_weighted` 0.1853, only S5 0.0259, neither 0.7457; `frag3_weighted` right where S5 is wrong (answer listed): 0.2228.
In S5's 193 near misses `frag3_weighted` scores the answer above S5's first guess 0.7409, below 0.0829, tie 0.1762, missing 0.0.

## t1 class2, would-be A+B (n = 1136, answer in S4's first 100 for 0.9674) (secondary: the two would-be groups pooled)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8102 | 0.7306 | 0.9058 | 0.8541 |
| s4 | 0.7229 | 0.6004 | 0.8838 |  |
| contrastive | 0.6266 | 0.5018 | 0.794 | 0.6765 |
| frag3_explained | 0.2242 | 0.1347 | 0.3213 | 0.3187 |
| frag3_weighted | 0.2571 | 0.162 | 0.3574 | 0.346 |
| frag3_precision | 0.1594 | 0.0713 | 0.2518 | 0.2867 |
| frag3_cover_w | 0.1396 | 0.0616 | 0.2104 | 0.2757 |
| frag3_ring_cover | 0.062 | 0.022 | 0.081 | 0.1869 |
| frag3_pair_loss | 0.3326 | 0.2579 | 0.4217 | 0.42 |
| frag3_pair_nb | 0.2451 | 0.1452 | 0.3697 | 0.3786 |
| frag3_weighted_rank | 0.0129 | 0.0079 | 0.0176 | 0.0637 |
| frag3_weighted_gap | 0.1032 | 0.0414 | 0.1479 | 0.346 |
| frag3_precision_rank | 0.0134 | 0.0088 | 0.0185 | 0.0623 |
| frag3_precision_gap | 0.079 | 0.0246 | 0.1136 | 0.2867 |
| frag3_cover_w_rank | 0.02 | 0.0132 | 0.0282 | 0.0721 |
| frag3_cover_w_gap | 0.0736 | 0.0246 | 0.1065 | 0.273 |
| frag3_ring_cover_rank | 0.1185 | 0.0933 | 0.1505 | 0.2371 |
| frag3_ring_cover_gap | 0.05 | 0.022 | 0.0678 | 0.186 |
| frag3_pair_nb_rank | 0.0755 | 0.0379 | 0.1118 | 0.2053 |
| frag3_pair_nb_gap | 0.1943 | 0.1092 | 0.3116 | 0.3786 |

Rank 1 against S5: both right 0.1461, only `frag3_weighted` 0.0158, only S5 0.5845, neither 0.2535; `frag3_weighted` right where S5 is wrong (answer listed): 0.0669.
In S5's 269 near misses `frag3_weighted` scores the answer above S5's first guess 0.5428, below 0.2342, tie 0.223, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 207 | 0.3626 | 0.6386 | 0.6997 | 0.1333 |
| NP-likeness > 2 | 196 | 0.0759 | 0.682 | 0.4112 | 0.0 |
| single spectrum | 293 | 0.2277 | 0.7275 | 0.5513 | 0.037 |
| np slice | 171 | 0.179 | 0.9235 | 0.5416 | 0.0 |

## t1 class2, all (n = 2146, answer in S4's first 100 for 0.9101) (secondary: includes would-be 3; not a test-like class-2 reading)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6146 | 0.5144 | 0.7386 | 0.7033 |
| s4 | 0.5715 | 0.4422 | 0.7414 |  |
| contrastive | 0.5316 | 0.4035 | 0.7004 | 0.6184 |
| frag3_explained | 0.1747 | 0.109 | 0.2418 | 0.2895 |
| frag3_weighted | 0.204 | 0.1291 | 0.2801 | 0.3212 |
| frag3_precision | 0.1244 | 0.0582 | 0.1897 | 0.2646 |
| frag3_cover_w | 0.1195 | 0.0564 | 0.1757 | 0.2593 |
| frag3_ring_cover | 0.047 | 0.0163 | 0.0601 | 0.1728 |
| frag3_pair_loss | 0.2966 | 0.2092 | 0.3942 | 0.3981 |
| frag3_pair_nb | 0.1487 | 0.0829 | 0.2288 | 0.2684 |
| frag3_weighted_rank | 0.0192 | 0.0116 | 0.0252 | 0.0831 |
| frag3_weighted_gap | 0.0942 | 0.0419 | 0.1375 | 0.3212 |
| frag3_precision_rank | 0.0208 | 0.0135 | 0.028 | 0.0831 |
| frag3_precision_gap | 0.0688 | 0.0261 | 0.0946 | 0.2646 |
| frag3_cover_w_rank | 0.0337 | 0.0224 | 0.0471 | 0.1013 |
| frag3_cover_w_gap | 0.0712 | 0.0326 | 0.1021 | 0.2577 |
| frag3_ring_cover_rank | 0.1454 | 0.1044 | 0.1957 | 0.2989 |
| frag3_ring_cover_gap | 0.0419 | 0.0182 | 0.0568 | 0.1728 |
| frag3_pair_nb_rank | 0.064 | 0.027 | 0.0876 | 0.1895 |
| frag3_pair_nb_gap | 0.1139 | 0.0606 | 0.1873 | 0.2684 |

Rank 1 against S5: both right 0.1076, only `frag3_weighted` 0.0214, only S5 0.4068, neither 0.4641; `frag3_weighted` right where S5 is wrong (answer listed): 0.0542.
In S5's 849 near misses `frag3_weighted` scores the answer above S5's first guess 0.4558, below 0.2049, tie 0.3286, missing 0.0106.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1217 | 0.1814 | 0.4362 | 0.4715 | 0.0597 |
| NP-likeness > 2 | 603 | 0.0573 | 0.4286 | 0.3736 | 0.0082 |
| single spectrum | 1105 | 0.1745 | 0.4773 | 0.4495 | 0.0512 |
| np slice | 171 | 0.179 | 0.9235 | 0.5416 | 0.0 |

## t1 class1, all (n = 2146, answer in S4's first 100 for 0.9143) (secondary: includes the molecules without a reference spectrum)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6231 | 0.5261 | 0.7451 | 0.7079 |
| s4 | 0.632 | 0.5354 | 0.7563 |  |
| contrastive | 0.5346 | 0.4063 | 0.7036 | 0.6189 |
| frag3_explained | 0.1783 | 0.1132 | 0.2465 | 0.2946 |
| frag3_weighted | 0.2079 | 0.1333 | 0.2847 | 0.3255 |
| frag3_precision | 0.1267 | 0.0606 | 0.1929 | 0.2673 |
| frag3_cover_w | 0.1223 | 0.0592 | 0.1785 | 0.2621 |
| frag3_ring_cover | 0.0482 | 0.0168 | 0.0615 | 0.176 |
| frag3_pair_loss | 0.3184 | 0.2404 | 0.4021 | 0.4208 |
| frag3_pair_nb | 0.1646 | 0.1039 | 0.2381 | 0.2898 |
| frag3_weighted_rank | 0.0201 | 0.0126 | 0.0261 | 0.0854 |
| frag3_weighted_gap | 0.0952 | 0.0429 | 0.1393 | 0.3255 |
| frag3_precision_rank | 0.0217 | 0.0144 | 0.0289 | 0.0855 |
| frag3_precision_gap | 0.0699 | 0.027 | 0.0965 | 0.2673 |
| frag3_cover_w_rank | 0.0343 | 0.0228 | 0.048 | 0.1036 |
| frag3_cover_w_gap | 0.0721 | 0.0336 | 0.1034 | 0.2606 |
| frag3_ring_cover_rank | 0.1506 | 0.1123 | 0.1966 | 0.3079 |
| frag3_ring_cover_gap | 0.0427 | 0.0186 | 0.0582 | 0.1761 |
| frag3_pair_nb_rank | 0.0689 | 0.0336 | 0.0909 | 0.2004 |
| frag3_pair_nb_gap | 0.126 | 0.0755 | 0.1957 | 0.2898 |

Rank 1 against S5: both right 0.1156, only `frag3_weighted` 0.0177, only S5 0.4105, neither 0.4562; `frag3_weighted` right where S5 is wrong (answer listed): 0.0456.
In S5's 833 near misses `frag3_weighted` scores the answer above S5's first guess 0.4226, below 0.2209, tie 0.3457, missing 0.0108.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1217 | 0.1826 | 0.4572 | 0.4715 | 0.0535 |
| NP-likeness > 2 | 603 | 0.0577 | 0.4252 | 0.3736 | 0.0081 |
| single spectrum | 1105 | 0.1767 | 0.4769 | 0.4495 | 0.0455 |
| np slice | 171 | 0.19 | 0.8483 | 0.5446 | 0.0256 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9656) (secondary: tier 2: all would-be A, its own training tier for S5)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7462 | 0.6475 | 0.8711 | 0.7774 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.589 |
| frag3_explained | 0.2316 | 0.1475 | 0.3241 | 0.2919 |
| frag3_weighted | 0.2439 | 0.151 | 0.3462 | 0.302 |
| frag3_precision | 0.1939 | 0.1053 | 0.29 | 0.2625 |
| frag3_cover_w | 0.1717 | 0.0902 | 0.2576 | 0.2527 |
| frag3_ring_cover | 0.0602 | 0.0221 | 0.0895 | 0.1483 |
| frag3_pair_loss | 0.3218 | 0.2396 | 0.4253 | 0.3886 |
| frag3_pair_nb | 0.2394 | 0.1403 | 0.3566 | 0.3305 |
| frag3_weighted_rank | 0.0172 | 0.011 | 0.0221 | 0.0569 |
| frag3_weighted_gap | 0.1192 | 0.0552 | 0.1715 | 0.302 |
| frag3_precision_rank | 0.0151 | 0.0104 | 0.0186 | 0.0523 |
| frag3_precision_gap | 0.0947 | 0.0429 | 0.1327 | 0.2625 |
| frag3_cover_w_rank | 0.019 | 0.0132 | 0.0233 | 0.0567 |
| frag3_cover_w_gap | 0.093 | 0.04 | 0.1381 | 0.2503 |
| frag3_ring_cover_rank | 0.1018 | 0.0753 | 0.1286 | 0.1845 |
| frag3_ring_cover_gap | 0.0495 | 0.0224 | 0.0709 | 0.1502 |
| frag3_pair_nb_rank | 0.1026 | 0.0612 | 0.146 | 0.2023 |
| frag3_pair_nb_gap | 0.1802 | 0.0955 | 0.2872 | 0.3305 |

Rank 1 against S5: both right 0.1368, only `frag3_weighted` 0.0142, only S5 0.5107, neither 0.3383; `frag3_weighted` right where S5 is wrong (answer listed): 0.0446.
In S5's 1009 near misses `frag3_weighted` scores the answer above S5's first guess 0.4004, below 0.2696, tie 0.329, missing 0.001.

