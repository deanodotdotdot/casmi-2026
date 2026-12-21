# isdb: the standard report (top300_dev)

Primary column `isdb_cos` (higher is better); code df2baf0; restricted to build/rankers/regroup/dev_all.txt; tier-1 sets over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f).

**Headline: `isdb_cos` alone, S5 and the contrastive score on the realistic groups** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | S5 | contrastive | isdb_cos alone |
|---|---|---|---|---|
| class1, refs >= 1 | 1011 | 0.8610 [0.8427, 0.8767] | 0.6480 [0.6234, 0.6706] | 0.5042 [0.4804, 0.5267] |
| class2, would-be A | 894 | 0.8404 [0.8223, 0.8608] | 0.6072 [0.5821, 0.6329] | 0.4588 [0.4320, 0.4848] |
| class2, would-be B | 242 | 0.6986 [0.6527, 0.7417] | 0.6982 [0.6477, 0.7433] | 0.3950 [0.3492, 0.4395] |
| class2, regrouped would-be B | 232 | 0.1863 [0.1541, 0.2214] | 0.1575 [0.1298, 0.1894] | 0.1257 [0.1019, 0.1513] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| isdb_cos alone - S5 | -0.3568 [-0.3810, -0.3313] | -0.3816 [-0.4077, -0.3558] | -0.3036 [-0.3441, -0.2637] | -0.0606 [-0.0828, -0.0413] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| isdb_cos alone - S5 | 0.0497 (1011) | 0.0519 (894) | 0.0804 (242) | 0.0415 (232) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| isdb_cos alone - S5 | -0.1746 [-0.1851, -0.1634] | -0.1807 [-0.1917, -0.1691] | -0.1868 [-0.1985, -0.1744] | -0.1928 [-0.2054, -0.1795] |

## t1 class1, refs >= 1 (n = 1011, answer in S4's first 100 for 0.9862)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.861 | 0.7943 | 0.9486 | 0.8828 |
| s4 | 0.8793 | 0.8299 | 0.9426 |  |
| contrastive | 0.648 | 0.5232 | 0.82 | 0.6831 |
| isdb_cos | 0.5042 | 0.365 | 0.6884 | 0.6329 |
| isdb_cos_max | 0.5049 | 0.365 | 0.6894 | 0.6337 |
| isdb_cos_rank | 0.4545 | 0.362 | 0.5846 | 0.5723 |
| isdb_cos_gap | 0.5535 | 0.4609 | 0.6884 | 0.6592 |
| isdb_cos_z | 0.5535 | 0.4609 | 0.6884 | 0.6592 |
| isdb_cos_frank | 0.4106 | 0.272 | 0.5885 | 0.5461 |
| isdb_n | 0.5776 | 0.4599 | 0.731 | 0.7063 |

Rank 1 against S5: both right 0.3383, only `isdb_cos` 0.0267, only S5 0.456, neither 0.179; `isdb_cos` right where S5 is wrong (answer listed): 0.1392.
In S5's 194 near misses `isdb_cos` scores the answer above S5's first guess 0.1443, below 0.0928, tie 0.0, missing 0.7629.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 148 | 0.4671 | 0.8658 | 0.7723 | 0.0385 |
| NP-likeness > 2 | 170 | 0.2603 | 0.7169 | 0.4217 | 0.0952 |
| single spectrum | 216 | 0.511 | 0.8137 | 0.5968 | 0.1064 |
| np slice | 171 | 0.5754 | 0.8483 | 0.5446 | 0.3333 |

## t1 class2, would-be A (n = 894, answer in S4's first 100 for 0.972)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8404 | 0.7696 | 0.9251 | 0.8728 |
| s4 | 0.7426 | 0.6219 | 0.9049 |  |
| contrastive | 0.6072 | 0.4776 | 0.7875 | 0.6489 |
| isdb_cos | 0.4588 | 0.3177 | 0.6465 | 0.5746 |
| isdb_cos_max | 0.4585 | 0.3154 | 0.6477 | 0.5749 |
| isdb_cos_rank | 0.3849 | 0.2785 | 0.5291 | 0.4959 |
| isdb_cos_gap | 0.4979 | 0.3915 | 0.6477 | 0.5979 |
| isdb_cos_z | 0.4979 | 0.3915 | 0.6477 | 0.5979 |
| isdb_cos_frank | 0.3513 | 0.2103 | 0.5324 | 0.4726 |
| isdb_n | 0.5136 | 0.3781 | 0.6924 | 0.6308 |

Rank 1 against S5: both right 0.3031, only `isdb_cos` 0.0145, only S5 0.4664, neither 0.2159; `isdb_cos` right where S5 is wrong (answer listed): 0.0718.
In S5's 181 near misses `isdb_cos` scores the answer above S5's first guess 0.0718, below 0.0552, tie 0.0, missing 0.8729.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 47 | 0.2177 | 0.4864 | 0.6165 | 0.0333 |
| NP-likeness > 2 | 173 | 0.2477 | 0.7043 | 0.3879 | 0.0484 |
| single spectrum | 218 | 0.4393 | 0.7921 | 0.5563 | 0.04 |
| np slice | 171 | 0.5662 | 0.9235 | 0.5416 | 0.1176 |

## t1 class2, would-be B (n = 242, answer in S4's first 100 for 0.9504)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6986 | 0.5868 | 0.8347 | 0.7832 |
| s4 | 0.6502 | 0.5207 | 0.8058 |  |
| contrastive | 0.6982 | 0.5909 | 0.8182 | 0.781 |
| isdb_cos | 0.395 | 0.219 | 0.6281 | 0.6029 |
| isdb_cos_max | 0.3971 | 0.2231 | 0.6281 | 0.6029 |
| isdb_cos_rank | 0.4521 | 0.3223 | 0.624 | 0.6318 |
| isdb_cos_gap | 0.4542 | 0.3223 | 0.6281 | 0.6318 |
| isdb_cos_z | 0.4542 | 0.3223 | 0.6281 | 0.6318 |
| isdb_cos_frank | 0.3929 | 0.219 | 0.624 | 0.6029 |
| isdb_n | 0.3971 | 0.2231 | 0.6281 | 0.6029 |

Rank 1 against S5: both right 0.219, only `isdb_cos` 0.0, only S5 0.3678, neither 0.4132; `isdb_cos` right where S5 is wrong (answer listed): 0.0.
In S5's 88 near misses `isdb_cos` scores the answer above S5's first guess 0.0, below 0.0, tie 0.0, missing 1.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 160 | 0.4088 | 0.6833 | 0.7242 | 0.0 |
| NP-likeness > 2 | 23 | 0.1859 | 0.5139 | 0.5866 | 0.0 |
| single spectrum | 75 | 0.2845 | 0.5397 | 0.5367 | 0.0 |

## t1 regrouped would-be B (class2) (n = 232, answer in S4's first 100 for 0.9009)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1863 | 0.069 | 0.2931 | 0.3306 |
| s4 | 0.1572 | 0.0431 | 0.2543 |  |
| contrastive | 0.1575 | 0.0431 | 0.2845 | 0.2815 |
| isdb_cos | 0.1257 | 0.0259 | 0.2026 | 0.2808 |
| isdb_cos_max | 0.1257 | 0.0259 | 0.2026 | 0.2808 |
| isdb_cos_rank | 0.1283 | 0.0259 | 0.2069 | 0.2835 |
| isdb_cos_gap | 0.1283 | 0.0259 | 0.2069 | 0.2835 |
| isdb_cos_z | 0.1283 | 0.0259 | 0.2069 | 0.2835 |
| isdb_cos_frank | 0.1257 | 0.0259 | 0.2026 | 0.2808 |
| isdb_n | 0.1257 | 0.0259 | 0.2026 | 0.2808 |

Rank 1 against S5: both right 0.0259, only `isdb_cos` 0.0, only S5 0.0431, neither 0.931; `isdb_cos` right where S5 is wrong (answer listed): 0.0.
In S5's 193 near misses `isdb_cos` scores the answer above S5's first guess 0.0, below 0.0, tie 0.0, missing 1.0.

## t1 class2, would-be A+B (n = 1136, answer in S4's first 100 for 0.9674) (secondary: the two would-be groups pooled)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8102 | 0.7306 | 0.9058 | 0.8541 |
| s4 | 0.7229 | 0.6004 | 0.8838 |  |
| contrastive | 0.6266 | 0.5018 | 0.794 | 0.6765 |
| isdb_cos | 0.4452 | 0.2967 | 0.6426 | 0.5805 |
| isdb_cos_max | 0.4454 | 0.2958 | 0.6435 | 0.5807 |
| isdb_cos_rank | 0.3992 | 0.2879 | 0.5493 | 0.5243 |
| isdb_cos_gap | 0.4886 | 0.3768 | 0.6435 | 0.605 |
| isdb_cos_z | 0.4886 | 0.3768 | 0.6435 | 0.605 |
| isdb_cos_frank | 0.3601 | 0.2121 | 0.5519 | 0.4998 |
| isdb_n | 0.4887 | 0.3451 | 0.6787 | 0.625 |

Rank 1 against S5: both right 0.2852, only `isdb_cos` 0.0114, only S5 0.4454, neither 0.2579; `isdb_cos` right where S5 is wrong (answer listed): 0.0483.
In S5's 269 near misses `isdb_cos` scores the answer above S5's first guess 0.0483, below 0.0372, tie 0.0, missing 0.9145.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 207 | 0.3654 | 0.6386 | 0.6997 | 0.0111 |
| NP-likeness > 2 | 196 | 0.2404 | 0.682 | 0.4112 | 0.0411 |
| single spectrum | 293 | 0.3997 | 0.7275 | 0.5513 | 0.0247 |
| np slice | 171 | 0.5662 | 0.9235 | 0.5416 | 0.1176 |

## t1 class2, all (n = 2146, answer in S4's first 100 for 0.9101) (secondary: includes would-be 3; not a test-like class-2 reading)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6146 | 0.5144 | 0.7386 | 0.7033 |
| s4 | 0.5715 | 0.4422 | 0.7414 |  |
| contrastive | 0.5316 | 0.4035 | 0.7004 | 0.6184 |
| isdb_cos | 0.3153 | 0.1845 | 0.4697 | 0.4557 |
| isdb_cos_max | 0.3154 | 0.1841 | 0.4702 | 0.4559 |
| isdb_cos_rank | 0.3051 | 0.205 | 0.4212 | 0.4343 |
| isdb_cos_gap | 0.3525 | 0.2521 | 0.4711 | 0.4797 |
| isdb_cos_z | 0.3525 | 0.2521 | 0.4711 | 0.4797 |
| isdb_cos_frank | 0.2702 | 0.1398 | 0.4217 | 0.4103 |
| isdb_n | 0.3383 | 0.2102 | 0.4888 | 0.4808 |

Rank 1 against S5: both right 0.1775, only `isdb_cos` 0.007, only S5 0.3369, neither 0.4786; `isdb_cos` right where S5 is wrong (answer listed): 0.0177.
In S5's 849 near misses `isdb_cos` scores the answer above S5's first guess 0.0153, below 0.0118, tie 0.0, missing 0.9729.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1217 | 0.2025 | 0.4362 | 0.4715 | 0.0045 |
| NP-likeness > 2 | 603 | 0.1481 | 0.4286 | 0.3736 | 0.011 |
| single spectrum | 1105 | 0.2298 | 0.4773 | 0.4495 | 0.0076 |
| np slice | 171 | 0.5662 | 0.9235 | 0.5416 | 0.1176 |

## t1 class1, all (n = 2146, answer in S4's first 100 for 0.9143) (secondary: includes the molecules without a reference spectrum)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6231 | 0.5261 | 0.7451 | 0.7079 |
| s4 | 0.632 | 0.5354 | 0.7563 |  |
| contrastive | 0.5346 | 0.4063 | 0.7036 | 0.6189 |
| isdb_cos | 0.3326 | 0.206 | 0.4814 | 0.4732 |
| isdb_cos_max | 0.3327 | 0.2055 | 0.4818 | 0.4733 |
| isdb_cos_rank | 0.3249 | 0.2325 | 0.4324 | 0.4535 |
| isdb_cos_gap | 0.3725 | 0.2801 | 0.4823 | 0.4986 |
| isdb_cos_z | 0.3725 | 0.2801 | 0.4823 | 0.4986 |
| isdb_cos_frank | 0.2876 | 0.1612 | 0.4334 | 0.428 |
| isdb_n | 0.3671 | 0.2507 | 0.5014 | 0.5103 |

Rank 1 against S5: both right 0.1911, only `isdb_cos` 0.0149, only S5 0.335, neither 0.459; `isdb_cos` right where S5 is wrong (answer listed): 0.0384.
In S5's 833 near misses `isdb_cos` scores the answer above S5's first guess 0.0336, below 0.0216, tie 0.0, missing 0.9448.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1217 | 0.2086 | 0.4572 | 0.4715 | 0.0063 |
| NP-likeness > 2 | 603 | 0.149 | 0.4252 | 0.3736 | 0.0189 |
| single spectrum | 1105 | 0.2379 | 0.4769 | 0.4495 | 0.0133 |
| np slice | 171 | 0.5754 | 0.8483 | 0.5446 | 0.3333 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9656) (secondary: tier 2: all would-be A, its own training tier for S5)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7462 | 0.6475 | 0.8711 | 0.7774 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.589 |
| isdb_cos | 0.4535 | 0.3146 | 0.6299 | 0.5236 |
| isdb_cos_max | 0.4449 | 0.3052 | 0.6239 | 0.515 |
| isdb_cos_rank | 0.3462 | 0.2421 | 0.4754 | 0.4161 |
| isdb_cos_gap | 0.4773 | 0.3584 | 0.6293 | 0.5355 |
| isdb_cos_z | 0.4773 | 0.3584 | 0.6293 | 0.5355 |
| isdb_cos_frank | 0.3302 | 0.2065 | 0.4811 | 0.4041 |
| isdb_n | 0.4862 | 0.3443 | 0.6718 | 0.5573 |

Rank 1 against S5: both right 0.2777, only `isdb_cos` 0.0369, only S5 0.3698, neither 0.3156; `isdb_cos` right where S5 is wrong (answer listed): 0.116.
In S5's 1009 near misses `isdb_cos` scores the answer above S5's first guess 0.2349, below 0.1308, tie 0.0188, missing 0.6155.

