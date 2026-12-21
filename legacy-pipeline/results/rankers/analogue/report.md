# analogue: the standard report

Primary column `analogue_ap` (higher is better); code 8612457; all molecules.

## t1 class2, would-be A+B (n = 1624, answer in S4's first 100 for 0.9569)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8052 | 0.7254 | 0.9021 | 0.8579 |
| s4 | 0.7189 | 0.5998 | 0.8732 |  |
| contrastive | 0.6208 | 0.4982 | 0.7796 | 0.6782 |
| analogue_ap | 0.401 | 0.2648 | 0.5751 | 0.464 |
| analogue_a1 | 0.3939 | 0.2531 | 0.5677 | 0.4571 |
| analogue_ap_ent | 0.4174 | 0.2802 | 0.593 | 0.4782 |
| analogue_tan_max | 0.3521 | 0.2112 | 0.524 | 0.4178 |
| analogue_tan_top | 0.3399 | 0.2303 | 0.4717 | 0.4043 |
| analogue_tan_wmean | 0.2894 | 0.1847 | 0.407 | 0.3652 |
| analogue_rank | 0.015 | 0.0062 | 0.0222 | 0.0793 |
| analogue_gap | 0.401 | 0.2648 | 0.5751 | 0.464 |
| analogue_n50 | 0.577 | 0.4372 | 0.7574 | 0.6424 |
| analogue_zero | 0.6358 | 0.5351 | 0.766 | 0.6927 |
| analogue_top_sim | 0.7189 | 0.5998 | 0.8732 | 0.7787 |
| analogue_n | 0.7189 | 0.5998 | 0.8732 | 0.7787 |

Rank 1 against S5: both right 0.2204, only `analogue_ap` 0.0443, only S5 0.5049, neither 0.2303; `analogue_ap` right where S5 is wrong (answer listed): 0.1915.
In S5's 376 near misses `analogue_ap` scores the answer above S5's first guess 0.5612, below 0.3856, tie 0.008, missing 0.0452.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 312 | 0.4434 | 0.6475 | 0.6932 | 0.2833 |
| NP-likeness > 2 | 277 | 0.3573 | 0.6682 | 0.3871 | 0.1683 |
| single spectrum | 422 | 0.3764 | 0.7118 | 0.5359 | 0.1858 |
| np slice | 245 | 0.4818 | 0.9298 | 0.5442 | 0.1818 |

## t1 class2, all (n = 2634, answer in S4's first 100 for 0.9043)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6479 | 0.5513 | 0.7673 | 0.7423 |
| s4 | 0.597 | 0.4711 | 0.7612 |  |
| contrastive | 0.5457 | 0.4195 | 0.7088 | 0.6376 |
| analogue_ap | 0.3775 | 0.2491 | 0.5395 | 0.4696 |
| analogue_a1 | 0.3714 | 0.2369 | 0.5361 | 0.4622 |
| analogue_ap_ent | 0.3891 | 0.2585 | 0.5497 | 0.4794 |
| analogue_tan_max | 0.3259 | 0.1898 | 0.4886 | 0.4175 |
| analogue_tan_top | 0.3299 | 0.2232 | 0.4544 | 0.4174 |
| analogue_tan_wmean | 0.2921 | 0.1819 | 0.4138 | 0.3873 |
| analogue_rank | 0.0148 | 0.0057 | 0.0216 | 0.0814 |
| analogue_gap | 0.3775 | 0.2491 | 0.5395 | 0.4696 |
| analogue_n50 | 0.48 | 0.3451 | 0.6519 | 0.5749 |
| analogue_zero | 0.5401 | 0.4275 | 0.6856 | 0.6321 |
| analogue_top_sim | 0.597 | 0.4711 | 0.7612 | 0.6945 |
| analogue_n | 0.597 | 0.4711 | 0.7612 | 0.6945 |

Rank 1 against S5: both right 0.1856, only `analogue_ap` 0.0634, only S5 0.3656, neither 0.3853; `analogue_ap` right where S5 is wrong (answer listed): 0.1796.
In S5's 930 near misses `analogue_ap` scores the answer above S5's first guess 0.5978, below 0.3398, tie 0.0151, missing 0.0473.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.3642 | 0.4546 | 0.4883 | 0.1914 |
| NP-likeness > 2 | 684 | 0.319 | 0.4534 | 0.3685 | 0.1554 |
| single spectrum | 1234 | 0.3411 | 0.4983 | 0.4551 | 0.1636 |
| np slice | 245 | 0.4818 | 0.9298 | 0.5442 | 0.1818 |

## t1 class1, all (n = 2634, answer in S4's first 100 for 0.9104)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6589 | 0.5657 | 0.7771 | 0.7474 |
| s4 | 0.6696 | 0.5809 | 0.7844 |  |
| contrastive | 0.5497 | 0.4229 | 0.7134 | 0.6379 |
| analogue_ap | 0.6571 | 0.5923 | 0.7335 | 0.7518 |
| analogue_a1 | 0.6568 | 0.5896 | 0.7339 | 0.7502 |
| analogue_ap_ent | 0.6596 | 0.5934 | 0.7373 | 0.7525 |
| analogue_tan_max | 0.6243 | 0.5475 | 0.7164 | 0.7179 |
| analogue_tan_top | 0.5939 | 0.5338 | 0.6617 | 0.6828 |
| analogue_tan_wmean | 0.4737 | 0.3717 | 0.5896 | 0.5658 |
| analogue_rank | 0.0134 | 0.0076 | 0.0175 | 0.0738 |
| analogue_gap | 0.6571 | 0.5923 | 0.7335 | 0.7518 |
| analogue_n50 | 0.5625 | 0.4465 | 0.7118 | 0.6479 |
| analogue_zero | 0.677 | 0.6025 | 0.7703 | 0.769 |
| analogue_top_sim | 0.6696 | 0.5809 | 0.7844 | 0.7626 |
| analogue_n | 0.6696 | 0.5809 | 0.7844 | 0.7626 |

Rank 1 against S5: both right 0.4685, only `analogue_ap` 0.1238, only S5 0.0972, neither 0.3106; `analogue_ap` right where S5 is wrong (answer listed): 0.359.
In S5's 908 near misses `analogue_ap` scores the answer above S5's first guess 0.6564, below 0.2775, tie 0.0154, missing 0.0507.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.4729 | 0.4829 | 0.4892 | 0.2688 |
| NP-likeness > 2 | 684 | 0.5262 | 0.4499 | 0.3718 | 0.3375 |
| single spectrum | 1234 | 0.4535 | 0.4989 | 0.4575 | 0.2292 |
| np slice | 245 | 0.8998 | 0.8404 | 0.5473 | 0.7241 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9578)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7458 | 0.6475 | 0.8704 | 0.783 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.594 |
| analogue_ap | 0.4439 | 0.3026 | 0.6267 | 0.4791 |
| analogue_a1 | 0.4241 | 0.2762 | 0.6132 | 0.4597 |
| analogue_ap_ent | 0.4537 | 0.3134 | 0.6324 | 0.4885 |
| analogue_tan_max | 0.3772 | 0.2254 | 0.5712 | 0.4141 |
| analogue_tan_top | 0.3976 | 0.2881 | 0.5337 | 0.4339 |
| analogue_tan_wmean | 0.3744 | 0.2588 | 0.5063 | 0.4156 |
| analogue_rank | 0.0121 | 0.0066 | 0.0167 | 0.0575 |
| analogue_gap | 0.4439 | 0.3026 | 0.6267 | 0.4791 |
| analogue_n50 | 0.5261 | 0.3808 | 0.7096 | 0.5655 |
| analogue_zero | 0.5098 | 0.395 | 0.6513 | 0.5467 |
| analogue_top_sim | 0.6069 | 0.4723 | 0.7853 | 0.6476 |
| analogue_n | 0.6069 | 0.4723 | 0.7853 | 0.6476 |

Rank 1 against S5: both right 0.2566, only `analogue_ap` 0.046, only S5 0.3909, neither 0.3064; `analogue_ap` right where S5 is wrong (answer listed): 0.1484.
In S5's 984 near misses `analogue_ap` scores the answer above S5's first guess 0.4573, below 0.4939, tie 0.0224, missing 0.0264.

## t1 regrouped would-be B (class2) (n = 334, answer in S4's first 100 for 0.8054)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1773 | 0.0659 | 0.2814 | 0.3639 |
| s4 | 0.1517 | 0.0419 | 0.2545 |  |
| contrastive | 0.1592 | 0.0509 | 0.2964 | 0.3171 |
| analogue_ap | 0.3968 | 0.2844 | 0.5329 | 0.558 |
| analogue_a1 | 0.3948 | 0.2754 | 0.5479 | 0.5647 |
| analogue_ap_ent | 0.3986 | 0.2904 | 0.5299 | 0.5612 |
| analogue_tan_max | 0.3555 | 0.2335 | 0.515 | 0.514 |
| analogue_tan_top | 0.3287 | 0.2425 | 0.4311 | 0.4769 |
| analogue_tan_wmean | 0.2567 | 0.1527 | 0.3862 | 0.4172 |
| analogue_rank | 0.006 | 0.003 | 0.006 | 0.0863 |
| analogue_gap | 0.3968 | 0.2844 | 0.5329 | 0.558 |
| analogue_n50 | 0.3024 | 0.1766 | 0.4521 | 0.465 |
| analogue_zero | 0.1527 | 0.0389 | 0.2695 | 0.3188 |
| analogue_top_sim | 0.1517 | 0.0419 | 0.2545 | 0.3213 |
| analogue_n | 0.1517 | 0.0419 | 0.2545 | 0.3213 |

Rank 1 against S5: both right 0.0359, only `analogue_ap` 0.2485, only S5 0.0299, neither 0.6856; `analogue_ap` right where S5 is wrong (answer listed): 0.336.
In S5's 247 near misses `analogue_ap` scores the answer above S5's first guess 0.7449, below 0.2429, tie 0.004, missing 0.0081.

