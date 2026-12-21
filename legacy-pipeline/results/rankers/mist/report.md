# mist: the standard report

Primary column `mist_cos` (higher is better); code bcd7d92; all molecules.

## t1 class2, would-be A+B (n = 1624, answer in S4's first 100 for 0.9569)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8052 | 0.7254 | 0.9021 | 0.8579 |
| s4 | 0.7189 | 0.5998 | 0.8732 |  |
| contrastive | 0.6208 | 0.4982 | 0.7796 | 0.6782 |
| mist_cos | 0.6027 | 0.5062 | 0.7211 | 0.6825 |
| mist_ll | 0.5419 | 0.4483 | 0.6484 | 0.6473 |
| mist_tani | 0.6006 | 0.5031 | 0.7248 | 0.6849 |
| mist_rank | 0.012 | 0.0086 | 0.0135 | 0.0663 |
| mist_gap | 0.012 | 0.0086 | 0.0135 | 0.0663 |
| mist_z | 0.6027 | 0.5062 | 0.7211 | 0.6825 |
| mist_frank | 0.0121 | 0.0086 | 0.0142 | 0.0663 |
| mist_fz | 0.519 | 0.4193 | 0.6355 | 0.6825 |
| mist_explained | 0.4378 | 0.3023 | 0.6059 | 0.7787 |
| mist_nspec | 0.7189 | 0.5998 | 0.8732 | 0.7787 |

Rank 1 against S5: both right 0.4372, only `mist_cos` 0.069, only S5 0.2882, neither 0.2057; `mist_cos` right where S5 is wrong (answer listed): 0.2979.
In S5's 376 near misses `mist_cos` scores the answer above S5's first guess 0.6782, below 0.3218, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 312 | 0.4829 | 0.6475 | 0.6932 | 0.3167 |
| NP-likeness > 2 | 277 | 0.5517 | 0.6682 | 0.3871 | 0.2475 |
| single spectrum | 422 | 0.5036 | 0.7118 | 0.5359 | 0.2389 |
| np slice | 245 | 0.8143 | 0.9298 | 0.5442 | 0.4545 |

## t1 class2, all (n = 2634, answer in S4's first 100 for 0.9043)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6479 | 0.5513 | 0.7673 | 0.7423 |
| s4 | 0.597 | 0.4711 | 0.7612 |  |
| contrastive | 0.5457 | 0.4195 | 0.7088 | 0.6376 |
| mist_cos | 0.4514 | 0.3554 | 0.5638 | 0.5716 |
| mist_ll | 0.3935 | 0.3041 | 0.4909 | 0.5321 |
| mist_tani | 0.4473 | 0.35 | 0.5626 | 0.5685 |
| mist_rank | 0.0114 | 0.0061 | 0.0144 | 0.0723 |
| mist_gap | 0.0114 | 0.0061 | 0.0144 | 0.0723 |
| mist_z | 0.4514 | 0.3554 | 0.5638 | 0.5716 |
| mist_frank | 0.0104 | 0.0061 | 0.0118 | 0.0723 |
| mist_fz | 0.3986 | 0.3003 | 0.5118 | 0.5716 |
| mist_explained | 0.3541 | 0.2361 | 0.4962 | 0.6945 |
| mist_nspec | 0.597 | 0.4711 | 0.7612 | 0.6945 |

Rank 1 against S5: both right 0.2965, only `mist_cos` 0.0588, only S5 0.2547, neither 0.3899; `mist_cos` right where S5 is wrong (answer listed): 0.1667.
In S5's 930 near misses `mist_cos` scores the answer above S5's first guess 0.5849, below 0.414, tie 0.0011, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.273 | 0.4546 | 0.4883 | 0.1202 |
| NP-likeness > 2 | 684 | 0.3359 | 0.4534 | 0.3685 | 0.114 |
| single spectrum | 1234 | 0.3026 | 0.4983 | 0.4551 | 0.1097 |
| np slice | 245 | 0.8143 | 0.9298 | 0.5442 | 0.4545 |

## t1 class1, all (n = 2634, answer in S4's first 100 for 0.9104)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6589 | 0.5657 | 0.7771 | 0.7474 |
| s4 | 0.6696 | 0.5809 | 0.7844 |  |
| contrastive | 0.5497 | 0.4229 | 0.7134 | 0.6379 |
| mist_cos | 0.4566 | 0.3607 | 0.5695 | 0.5743 |
| mist_ll | 0.3977 | 0.3079 | 0.4958 | 0.5347 |
| mist_tani | 0.453 | 0.3561 | 0.568 | 0.572 |
| mist_rank | 0.0122 | 0.0072 | 0.0152 | 0.075 |
| mist_gap | 0.0122 | 0.0072 | 0.0152 | 0.075 |
| mist_z | 0.4566 | 0.3607 | 0.5695 | 0.5743 |
| mist_frank | 0.0113 | 0.0072 | 0.0125 | 0.075 |
| mist_fz | 0.4003 | 0.3022 | 0.5137 | 0.5724 |
| mist_explained | 0.401 | 0.3003 | 0.5201 | 0.7618 |
| mist_nspec | 0.6696 | 0.5809 | 0.7844 | 0.7626 |

Rank 1 against S5: both right 0.2938, only `mist_cos` 0.0668, only S5 0.2718, neither 0.3675; `mist_cos` right where S5 is wrong (answer listed): 0.1938.
In S5's 908 near misses `mist_cos` scores the answer above S5's first guess 0.5727, below 0.4196, tie 0.0022, missing 0.0055.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.2737 | 0.4829 | 0.4892 | 0.0992 |
| NP-likeness > 2 | 684 | 0.3416 | 0.4499 | 0.3718 | 0.1461 |
| single spectrum | 1234 | 0.307 | 0.4989 | 0.4575 | 0.1201 |
| np slice | 245 | 0.8285 | 0.8404 | 0.5473 | 0.6724 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9578)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7458 | 0.6475 | 0.8704 | 0.783 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.594 |
| mist_cos | 0.6058 | 0.5063 | 0.7295 | 0.6648 |
| mist_ll | 0.5415 | 0.43 | 0.6775 | 0.6209 |
| mist_tani | 0.6015 | 0.4997 | 0.7292 | 0.6597 |
| mist_rank | 0.0633 | 0.0416 | 0.0911 | 0.1049 |
| mist_gap | 0.0633 | 0.0416 | 0.0911 | 0.1049 |
| mist_z | 0.6058 | 0.5063 | 0.7295 | 0.6648 |
| mist_frank | 0.0645 | 0.0419 | 0.0914 | 0.1049 |
| mist_fz | 0.5584 | 0.4555 | 0.6797 | 0.665 |
| mist_explained | 0.4024 | 0.2746 | 0.5678 | 0.6476 |
| mist_nspec | 0.6069 | 0.4723 | 0.7853 | 0.6476 |

Rank 1 against S5: both right 0.4218, only `mist_cos` 0.0845, only S5 0.2257, neither 0.268; `mist_cos` right where S5 is wrong (answer listed): 0.2724.
In S5's 984 near misses `mist_cos` scores the answer above S5's first guess 0.5071, below 0.3272, tie 0.0091, missing 0.1565.

## t1 regrouped would-be B (class2) (n = 334, answer in S4's first 100 for 0.8054)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1773 | 0.0659 | 0.2814 | 0.3639 |
| s4 | 0.1517 | 0.0419 | 0.2545 |  |
| contrastive | 0.1592 | 0.0509 | 0.2964 | 0.3171 |
| mist_cos | 0.4061 | 0.2784 | 0.5539 | 0.6162 |
| mist_ll | 0.3228 | 0.2186 | 0.4341 | 0.5537 |
| mist_tani | 0.404 | 0.2844 | 0.5509 | 0.6144 |
| mist_rank | 0.0015 | 0.0 | 0.0 | 0.0701 |
| mist_gap | 0.0015 | 0.0 | 0.0 | 0.0701 |
| mist_z | 0.4061 | 0.2784 | 0.5539 | 0.6162 |
| mist_frank | 0.0019 | 0.0 | 0.003 | 0.0701 |
| mist_fz | 0.3588 | 0.2605 | 0.4731 | 0.6162 |
| mist_explained | 0.1171 | 0.0329 | 0.1856 | 0.3213 |
| mist_nspec | 0.1517 | 0.0419 | 0.2545 | 0.3213 |

Rank 1 against S5: both right 0.0329, only `mist_cos` 0.2455, only S5 0.0329, neither 0.6886; `mist_cos` right where S5 is wrong (answer listed): 0.332.
In S5's 247 near misses `mist_cos` scores the answer above S5's first guess 0.7733, below 0.2267, tie 0.0, missing 0.0.

