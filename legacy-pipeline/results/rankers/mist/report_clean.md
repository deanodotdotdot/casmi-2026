# mist: the standard report (clean)

Primary column `mist_cos` (higher is better); code bcd7d92; restricted to build/rankers/mist/clean_ids.txt.

## t1 class2, would-be A+B (n = 476, answer in S4's first 100 for 0.9433)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7268 | 0.6197 | 0.8487 | 0.7999 |
| s4 | 0.6793 | 0.5588 | 0.8319 |  |
| contrastive | 0.6454 | 0.5315 | 0.7878 | 0.7238 |
| mist_cos | 0.4474 | 0.313 | 0.6113 | 0.5595 |
| mist_ll | 0.3639 | 0.2437 | 0.5 | 0.5109 |
| mist_tani | 0.4409 | 0.313 | 0.605 | 0.5566 |
| mist_rank | 0.011 | 0.0063 | 0.0147 | 0.0904 |
| mist_gap | 0.011 | 0.0063 | 0.0147 | 0.0904 |
| mist_z | 0.4474 | 0.313 | 0.6113 | 0.5595 |
| mist_frank | 0.0118 | 0.0084 | 0.0126 | 0.0904 |
| mist_fz | 0.3717 | 0.2563 | 0.5084 | 0.5595 |
| mist_explained | 0.4002 | 0.2731 | 0.5399 | 0.7615 |
| mist_nspec | 0.6793 | 0.5588 | 0.8319 | 0.7615 |

Rank 1 against S5: both right 0.2521, only `mist_cos` 0.0609, only S5 0.3676, neither 0.3193; `mist_cos` right where S5 is wrong (answer listed): 0.1883.
In S5's 154 near misses `mist_cos` scores the answer above S5's first guess 0.6429, below 0.3571, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 206 | 0.3667 | 0.6769 | 0.7047 | 0.1667 |
| NP-likeness > 2 | 81 | 0.3763 | 0.5522 | 0.4156 | 0.075 |
| single spectrum | 137 | 0.3421 | 0.5705 | 0.4723 | 0.2182 |
| np slice | 18 | 0.5892 | 0.787 | 0.5056 | 0.0 |

## t1 class2, all (n = 1477, answer in S4's first 100 for 0.8599)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.5017 | 0.3832 | 0.6466 | 0.622 |
| s4 | 0.4908 | 0.3595 | 0.6615 |  |
| contrastive | 0.496 | 0.3703 | 0.6567 | 0.6184 |
| mist_cos | 0.2844 | 0.176 | 0.4076 | 0.4321 |
| mist_ll | 0.2212 | 0.1266 | 0.3209 | 0.384 |
| mist_tani | 0.2771 | 0.1699 | 0.3988 | 0.4222 |
| mist_rank | 0.0107 | 0.0034 | 0.0156 | 0.0863 |
| mist_gap | 0.0107 | 0.0034 | 0.0156 | 0.0863 |
| mist_z | 0.2844 | 0.176 | 0.4076 | 0.4321 |
| mist_frank | 0.0091 | 0.0041 | 0.0095 | 0.0863 |
| mist_fz | 0.2577 | 0.155 | 0.3758 | 0.4321 |
| mist_explained | 0.2767 | 0.1754 | 0.3893 | 0.616 |
| mist_nspec | 0.4908 | 0.3595 | 0.6615 | 0.616 |

Rank 1 against S5: both right 0.1273, only `mist_cos` 0.0487, only S5 0.2559, neither 0.568; `mist_cos` right where S5 is wrong (answer listed): 0.1023.
In S5's 704 near misses `mist_cos` scores the answer above S5's first guess 0.5483, below 0.4517, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1207 | 0.2342 | 0.4428 | 0.4727 | 0.0884 |
| NP-likeness > 2 | 488 | 0.2202 | 0.3479 | 0.3657 | 0.0677 |
| single spectrum | 941 | 0.2185 | 0.4142 | 0.4221 | 0.0924 |
| np slice | 18 | 0.5892 | 0.787 | 0.5056 | 0.0 |

## t1 class1, all (n = 1477, answer in S4's first 100 for 0.8612)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.5154 | 0.4056 | 0.6513 | 0.634 |
| s4 | 0.5217 | 0.4076 | 0.6703 |  |
| contrastive | 0.4967 | 0.371 | 0.6574 | 0.6182 |
| mist_cos | 0.2847 | 0.176 | 0.4083 | 0.4318 |
| mist_ll | 0.2215 | 0.1266 | 0.3216 | 0.3838 |
| mist_tani | 0.2775 | 0.1699 | 0.3995 | 0.4221 |
| mist_rank | 0.0107 | 0.0034 | 0.0156 | 0.0862 |
| mist_gap | 0.0107 | 0.0034 | 0.0156 | 0.0862 |
| mist_z | 0.2847 | 0.176 | 0.4083 | 0.4318 |
| mist_frank | 0.0091 | 0.0041 | 0.0095 | 0.0862 |
| mist_fz | 0.2577 | 0.155 | 0.3758 | 0.4315 |
| mist_explained | 0.2957 | 0.2024 | 0.3988 | 0.6442 |
| mist_nspec | 0.5217 | 0.4076 | 0.6703 | 0.6442 |

Rank 1 against S5: both right 0.1307, only `mist_cos` 0.0454, only S5 0.2749, neither 0.5491; `mist_cos` right where S5 is wrong (answer listed): 0.0996.
In S5's 673 near misses `mist_cos` scores the answer above S5's first guess 0.5275, below 0.4695, tie 0.0, missing 0.003.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1207 | 0.2341 | 0.4552 | 0.4727 | 0.0868 |
| NP-likeness > 2 | 488 | 0.2202 | 0.3485 | 0.3657 | 0.0708 |
| single spectrum | 941 | 0.2185 | 0.4191 | 0.4221 | 0.0896 |
| np slice | 18 | 0.5892 | 0.7269 | 0.5056 | 0.2 |

## t2 class2, all (n = 622, answer in S4's first 100 for 0.9518)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7032 | 0.5916 | 0.8537 | 0.7471 |
| s4 | 0.5512 | 0.4148 | 0.7315 |  |
| contrastive | 0.5184 | 0.4051 | 0.6527 | 0.5599 |
| mist_cos | 0.3646 | 0.2428 | 0.5177 | 0.4424 |
| mist_ll | 0.3262 | 0.2058 | 0.4727 | 0.4214 |
| mist_tani | 0.3657 | 0.2444 | 0.5193 | 0.4415 |
| mist_rank | 0.1238 | 0.0756 | 0.1897 | 0.1869 |
| mist_gap | 0.1238 | 0.0756 | 0.1897 | 0.1869 |
| mist_z | 0.3646 | 0.2428 | 0.5177 | 0.4424 |
| mist_frank | 0.1273 | 0.0772 | 0.1913 | 0.1869 |
| mist_fz | 0.323 | 0.2138 | 0.4421 | 0.4424 |
| mist_explained | 0.3662 | 0.2556 | 0.5161 | 0.5957 |
| mist_nspec | 0.5512 | 0.4148 | 0.7315 | 0.5957 |

Rank 1 against S5: both right 0.2219, only `mist_cos` 0.0209, only S5 0.3698, neither 0.3875; `mist_cos` right where S5 is wrong (answer listed): 0.058.
In S5's 224 near misses `mist_cos` scores the answer above S5's first guess 0.308, below 0.3973, tie 0.0089, missing 0.2857.

## t1 regrouped would-be B (class2) (n = 212, answer in S4's first 100 for 0.816)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1653 | 0.0566 | 0.2689 | 0.3563 |
| s4 | 0.1607 | 0.0472 | 0.2453 |  |
| contrastive | 0.177 | 0.0613 | 0.316 | 0.3478 |
| mist_cos | 0.3585 | 0.2075 | 0.533 | 0.5754 |
| mist_ll | 0.2541 | 0.1321 | 0.3821 | 0.5055 |
| mist_tani | 0.3523 | 0.217 | 0.5189 | 0.5656 |
| mist_rank | 0.0011 | 0.0 | 0.0 | 0.0836 |
| mist_gap | 0.0011 | 0.0 | 0.0 | 0.0836 |
| mist_z | 0.3585 | 0.2075 | 0.533 | 0.5754 |
| mist_frank | 0.001 | 0.0 | 0.0 | 0.0836 |
| mist_fz | 0.3281 | 0.2217 | 0.4434 | 0.5754 |
| mist_explained | 0.1217 | 0.033 | 0.1934 | 0.3359 |
| mist_nspec | 0.1607 | 0.0472 | 0.2453 | 0.3359 |

Rank 1 against S5: both right 0.0283, only `mist_cos` 0.1792, only S5 0.0283, neither 0.7642; `mist_cos` right where S5 is wrong (answer listed): 0.236.
In S5's 161 near misses `mist_cos` scores the answer above S5's first guess 0.7516, below 0.2484, tie 0.0, missing 0.0.

