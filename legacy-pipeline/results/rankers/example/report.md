# example: the standard report

Primary column `example_heavy` (higher is better); code 96562c0-dirty; all molecules.

## t1 class2, would-be A+B (n = 1624, answer in S4's first 100 for 0.9569)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8052 | 0.7254 | 0.9021 | 0.8579 |
| s4 | 0.7189 | 0.5998 | 0.8732 |  |
| contrastive | 0.6208 | 0.4982 | 0.7796 | 0.6782 |
| example_heavy | 0.3465 | 0.2297 | 0.4883 | 0.7787 |
| example_heavy_z | 0.3465 | 0.2297 | 0.4883 | 0.7787 |
| example_positive_share | 0.7189 | 0.5998 | 0.8732 | 0.7787 |

Rank 1 against S5: both right 0.2266, only `example_heavy` 0.0031, only S5 0.4988, neither 0.2716; `example_heavy` right where S5 is wrong (answer listed): 0.0133.
In S5's 376 near misses `example_heavy` scores the answer above S5's first guess 0.016, below 0.0665, tie 0.9176, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 284 | 0.1996 | 0.7012 | 0.7573 | 0.0165 |
| NP-likeness > 2 | 277 | 0.3195 | 0.6682 | 0.3871 | 0.0198 |
| single spectrum | 422 | 0.3668 | 0.7118 | 0.5359 | 0.0088 |
| np slice | 245 | 0.4656 | 0.9298 | 0.5442 | 0.0455 |

## t1 class2, all (n = 2634, answer in S4's first 100 for 0.9043)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6479 | 0.5513 | 0.7673 | 0.7423 |
| s4 | 0.597 | 0.4711 | 0.7612 |  |
| contrastive | 0.5457 | 0.4195 | 0.7088 | 0.6376 |
| example_heavy | 0.2816 | 0.1716 | 0.4096 | 0.6945 |
| example_heavy_z | 0.2816 | 0.1716 | 0.4096 | 0.6945 |
| example_positive_share | 0.597 | 0.4711 | 0.7612 | 0.6945 |

Rank 1 against S5: both right 0.1678, only `example_heavy` 0.0038, only S5 0.3834, neither 0.445; `example_heavy` right where S5 is wrong (answer listed): 0.0108.
In S5's 930 near misses `example_heavy` scores the answer above S5's first guess 0.0462, below 0.0559, tie 0.8978, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1112 | 0.212 | 0.5379 | 0.5794 | 0.0104 |
| NP-likeness > 2 | 684 | 0.2161 | 0.4534 | 0.3685 | 0.0104 |
| single spectrum | 1234 | 0.2418 | 0.4983 | 0.4551 | 0.0093 |
| np slice | 245 | 0.4656 | 0.9298 | 0.5442 | 0.0455 |

## t1 class1, all (n = 2634, answer in S4's first 100 for 0.9104)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6589 | 0.5657 | 0.7771 | 0.7474 |
| s4 | 0.6696 | 0.5809 | 0.7844 |  |
| contrastive | 0.5497 | 0.4229 | 0.7134 | 0.6379 |
| example_heavy | 0.3245 | 0.2308 | 0.4286 | 0.7626 |
| example_heavy_z | 0.3245 | 0.2308 | 0.4286 | 0.7626 |
| example_positive_share | 0.6696 | 0.5809 | 0.7844 | 0.7626 |

Rank 1 against S5: both right 0.2069, only `example_heavy` 0.0239, only S5 0.3588, neither 0.4104; `example_heavy` right where S5 is wrong (answer listed): 0.0694.
In S5's 908 near misses `example_heavy` scores the answer above S5's first guess 0.0496, below 0.0507, tie 0.8998, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1116 | 0.2317 | 0.5712 | 0.5788 | 0.0144 |
| NP-likeness > 2 | 684 | 0.2521 | 0.4499 | 0.3718 | 0.0453 |
| single spectrum | 1234 | 0.2609 | 0.4989 | 0.4575 | 0.0314 |
| np slice | 245 | 0.5592 | 0.8404 | 0.5473 | 0.1552 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9578)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7458 | 0.6475 | 0.8704 | 0.783 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.594 |
| example_heavy | 0.3314 | 0.2096 | 0.482 | 0.6476 |
| example_heavy_z | 0.3314 | 0.2096 | 0.482 | 0.6476 |
| example_positive_share | 0.6069 | 0.4723 | 0.7853 | 0.6476 |

Rank 1 against S5: both right 0.2078, only `example_heavy` 0.0019, only S5 0.4398, neither 0.3506; `example_heavy` right where S5 is wrong (answer listed): 0.0061.
In S5's 984 near misses `example_heavy` scores the answer above S5's first guess 0.0051, below 0.0091, tie 0.9858, missing 0.0.

## t1 regrouped would-be B (class2) (n = 334, answer in S4's first 100 for 0.8054)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1773 | 0.0659 | 0.2814 | 0.3639 |
| s4 | 0.1517 | 0.0419 | 0.2545 |  |
| contrastive | 0.1592 | 0.0509 | 0.2964 | 0.3171 |
| example_heavy | 0.0478 | 0.009 | 0.0719 | 0.3213 |
| example_heavy_z | 0.0478 | 0.009 | 0.0719 | 0.3213 |
| example_positive_share | 0.1517 | 0.0419 | 0.2545 | 0.3213 |

Rank 1 against S5: both right 0.006, only `example_heavy` 0.003, only S5 0.0599, neither 0.9311; `example_heavy` right where S5 is wrong (answer listed): 0.004.
In S5's 247 near misses `example_heavy` scores the answer above S5's first guess 0.0688, below 0.2105, tie 0.7206, missing 0.0.

