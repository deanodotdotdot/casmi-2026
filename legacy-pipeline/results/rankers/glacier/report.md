# glacier: the standard report

Primary column `glacier_cos` (higher is better); code 80c593f; all molecules.

## t1 class2, would-be A+B (n = 1624, answer in S4's first 100 for 0.9569)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8052 | 0.7254 | 0.9021 | 0.8579 |
| s4 | 0.7189 | 0.5998 | 0.8732 |  |
| contrastive | 0.6208 | 0.4982 | 0.7796 | 0.6782 |
| glacier_cos | 0.5943 | 0.455 | 0.7716 | 0.6535 |
| glacier_cos_max | 0.594 | 0.4544 | 0.7672 | 0.6531 |
| glacier_cos_rank | 0.026 | 0.0117 | 0.0265 | 0.106 |
| glacier_cos_gap | 0.4938 | 0.3504 | 0.6669 | 0.6535 |
| glacier_cos_z | 0.5084 | 0.3584 | 0.7032 | 0.6535 |
| glacier_n | 0.7099 | 0.5942 | 0.8596 | 0.7787 |
| glacier_na_cos | 0.6325 | 0.5 | 0.8017 | 0.6938 |

Rank 1 against S5: both right 0.3707, only `glacier_cos` 0.0844, only S5 0.3547, neither 0.1903; `glacier_cos` right where S5 is wrong (answer listed): 0.3644.
In S5's 376 near misses `glacier_cos` scores the answer above S5's first guess 0.6888, below 0.2154, tie 0.0053, missing 0.0904.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 312 | 0.6373 | 0.6475 | 0.6932 | 0.5083 |
| NP-likeness > 2 | 277 | 0.4655 | 0.6682 | 0.3871 | 0.2871 |
| single spectrum | 422 | 0.5123 | 0.7118 | 0.5359 | 0.292 |
| np slice | 245 | 0.5983 | 0.9298 | 0.5442 | 0.2727 |

## t1 class2, all (n = 2634, answer in S4's first 100 for 0.9043)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6479 | 0.5513 | 0.7673 | 0.7423 |
| s4 | 0.597 | 0.4711 | 0.7612 |  |
| contrastive | 0.5457 | 0.4195 | 0.7088 | 0.6376 |
| glacier_cos | 0.5288 | 0.3979 | 0.6959 | 0.6249 |
| glacier_cos_max | 0.5296 | 0.399 | 0.6936 | 0.6257 |
| glacier_cos_rank | 0.0266 | 0.011 | 0.0281 | 0.1101 |
| glacier_cos_gap | 0.4477 | 0.3189 | 0.6006 | 0.6249 |
| glacier_cos_z | 0.4644 | 0.3254 | 0.6443 | 0.6249 |
| glacier_n | 0.5889 | 0.4666 | 0.7483 | 0.6945 |
| glacier_na_cos | 0.5406 | 0.4077 | 0.713 | 0.6366 |

Rank 1 against S5: both right 0.2863, only `glacier_cos` 0.1116, only S5 0.265, neither 0.3371; `glacier_cos` right where S5 is wrong (answer listed): 0.3161.
In S5's 930 near misses `glacier_cos` scores the answer above S5's first guess 0.6452, below 0.2301, tie 0.0183, missing 0.1065.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.4738 | 0.4546 | 0.4883 | 0.3234 |
| NP-likeness > 2 | 684 | 0.4306 | 0.4534 | 0.3685 | 0.2824 |
| single spectrum | 1234 | 0.4491 | 0.4983 | 0.4551 | 0.2862 |
| np slice | 245 | 0.5983 | 0.9298 | 0.5442 | 0.2727 |

## t1 class1, all (n = 2634, answer in S4's first 100 for 0.9104)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6589 | 0.5657 | 0.7771 | 0.7474 |
| s4 | 0.6696 | 0.5809 | 0.7844 |  |
| contrastive | 0.5497 | 0.4229 | 0.7134 | 0.6379 |
| glacier_cos | 0.5317 | 0.3998 | 0.7005 | 0.6265 |
| glacier_cos_max | 0.5327 | 0.4013 | 0.6982 | 0.6275 |
| glacier_cos_rank | 0.0279 | 0.0125 | 0.0296 | 0.1135 |
| glacier_cos_gap | 0.45 | 0.3208 | 0.6036 | 0.6265 |
| glacier_cos_z | 0.467 | 0.3273 | 0.6477 | 0.6265 |
| glacier_n | 0.6581 | 0.5718 | 0.7699 | 0.7626 |
| glacier_na_cos | 0.6004 | 0.497 | 0.7339 | 0.6951 |

Rank 1 against S5: both right 0.3018, only `glacier_cos` 0.0979, only S5 0.2639, neither 0.3364; `glacier_cos` right where S5 is wrong (answer listed): 0.2841.
In S5's 908 near misses `glacier_cos` scores the answer above S5's first guess 0.6123, below 0.2555, tie 0.0187, missing 0.1134.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.4743 | 0.4829 | 0.4892 | 0.2992 |
| NP-likeness > 2 | 684 | 0.4335 | 0.4499 | 0.3718 | 0.272 |
| single spectrum | 1234 | 0.452 | 0.4989 | 0.4575 | 0.2717 |
| np slice | 245 | 0.6091 | 0.8404 | 0.5473 | 0.2931 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9578)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7458 | 0.6475 | 0.8704 | 0.783 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.594 |
| glacier_cos | 0.5511 | 0.4042 | 0.7465 | 0.5955 |
| glacier_cos_max | 0.5507 | 0.4029 | 0.7465 | 0.5951 |
| glacier_cos_rank | 0.0885 | 0.0545 | 0.1179 | 0.1435 |
| glacier_cos_gap | 0.4809 | 0.3395 | 0.6595 | 0.5955 |
| glacier_cos_z | 0.5076 | 0.3572 | 0.7078 | 0.5955 |
| glacier_n | 0.6036 | 0.4719 | 0.779 | 0.6476 |
| glacier_na_cos | 0.5462 | 0.4127 | 0.7204 | 0.5902 |

Rank 1 against S5: both right 0.3238, only `glacier_cos` 0.0804, only S5 0.3238, neither 0.2721; `glacier_cos` right where S5 is wrong (answer listed): 0.2591.
In S5's 984 near misses `glacier_cos` scores the answer above S5's first guess 0.5437, below 0.1778, tie 0.0346, missing 0.2439.

## t1 regrouped would-be B (class2) (n = 334, answer in S4's first 100 for 0.8054)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1773 | 0.0659 | 0.2814 | 0.3639 |
| s4 | 0.1517 | 0.0419 | 0.2545 |  |
| contrastive | 0.1592 | 0.0509 | 0.2964 | 0.3171 |
| glacier_cos | 0.4768 | 0.3802 | 0.5988 | 0.629 |
| glacier_cos_max | 0.4779 | 0.3832 | 0.5958 | 0.6304 |
| glacier_cos_rank | 0.0058 | 0.0 | 0.0 | 0.1017 |
| glacier_cos_gap | 0.3724 | 0.2754 | 0.5 | 0.629 |
| glacier_cos_z | 0.3586 | 0.2246 | 0.5419 | 0.629 |
| glacier_n | 0.1582 | 0.0509 | 0.2605 | 0.3213 |
| glacier_na_cos | 0.2496 | 0.1467 | 0.3623 | 0.4088 |

Rank 1 against S5: both right 0.0479, only `glacier_cos` 0.3323, only S5 0.018, neither 0.6018; `glacier_cos` right where S5 is wrong (answer listed): 0.4494.
In S5's 247 near misses `glacier_cos` scores the answer above S5's first guess 0.6721, below 0.0972, tie 0.0, missing 0.2308.

