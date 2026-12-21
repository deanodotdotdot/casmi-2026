# glacier: the standard report (clean)

Primary column `glacier_cos` (higher is better); code 80c593f-dirty; restricted to build/rankers/glacier/clean_ids.txt.

## t1 class2, would-be A+B (n = 865, answer in S4's first 100 for 0.9503)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7565 | 0.6543 | 0.8775 | 0.8228 |
| s4 | 0.7066 | 0.5919 | 0.852 |  |
| contrastive | 0.6593 | 0.5445 | 0.8058 | 0.7335 |
| glacier_cos | 0.5993 | 0.4613 | 0.7746 | 0.6789 |
| glacier_cos_max | 0.6029 | 0.4671 | 0.7699 | 0.6822 |
| glacier_cos_rank | 0.0174 | 0.0058 | 0.0173 | 0.1194 |
| glacier_cos_gap | 0.4945 | 0.3572 | 0.6647 | 0.6789 |
| glacier_cos_z | 0.4995 | 0.3445 | 0.7017 | 0.6789 |
| glacier_n | 0.6893 | 0.5792 | 0.8289 | 0.7797 |
| glacier_na_cos | 0.6275 | 0.4983 | 0.7908 | 0.7068 |

Rank 1 against S5: both right 0.348, only `glacier_cos` 0.1133, only S5 0.3064, neither 0.2324; `glacier_cos` right where S5 is wrong (answer listed): 0.3828.
In S5's 256 near misses `glacier_cos` scores the answer above S5's first guess 0.707, below 0.1914, tie 0.0078, missing 0.0938.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 250 | 0.629 | 0.6858 | 0.7097 | 0.4824 |
| NP-likeness > 2 | 96 | 0.4171 | 0.5338 | 0.4001 | 0.2449 |
| single spectrum | 269 | 0.5064 | 0.6496 | 0.5417 | 0.3152 |
| np slice | 14 | 0.4595 | 0.7738 | 0.3655 | 0.0 |

## t1 class2, all (n = 1875, answer in S4's first 100 for 0.88)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.5618 | 0.448 | 0.7013 | 0.6736 |
| s4 | 0.542 | 0.4155 | 0.7061 |  |
| contrastive | 0.5331 | 0.4091 | 0.6923 | 0.6472 |
| glacier_cos | 0.5045 | 0.3776 | 0.6667 | 0.6249 |
| glacier_cos_max | 0.5076 | 0.3824 | 0.6651 | 0.628 |
| glacier_cos_rank | 0.0229 | 0.008 | 0.0245 | 0.1187 |
| glacier_cos_gap | 0.4293 | 0.3093 | 0.5728 | 0.6249 |
| glacier_cos_z | 0.4425 | 0.3056 | 0.6197 | 0.6249 |
| glacier_n | 0.5304 | 0.408 | 0.6891 | 0.6577 |
| glacier_na_cos | 0.5011 | 0.3696 | 0.672 | 0.6177 |

Rank 1 against S5: both right 0.2416, only `glacier_cos` 0.136, only S5 0.2064, neither 0.416; `glacier_cos` right where S5 is wrong (answer listed): 0.3148.
In S5's 810 near misses `glacier_cos` scores the answer above S5's first guess 0.6444, below 0.2247, tie 0.021, missing 0.1099.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1260 | 0.4642 | 0.4528 | 0.4815 | 0.3099 |
| NP-likeness > 2 | 503 | 0.4088 | 0.3505 | 0.3643 | 0.2754 |
| single spectrum | 1081 | 0.4387 | 0.4526 | 0.4451 | 0.2901 |
| np slice | 14 | 0.4595 | 0.7738 | 0.3655 | 0.0 |

## t1 class1, all (n = 1875, answer in S4's first 100 for 0.8832)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.5825 | 0.4805 | 0.7083 | 0.6916 |
| s4 | 0.5864 | 0.4827 | 0.72 |  |
| contrastive | 0.5342 | 0.4101 | 0.6933 | 0.6462 |
| glacier_cos | 0.5058 | 0.3781 | 0.6688 | 0.6254 |
| glacier_cos_max | 0.5089 | 0.3829 | 0.6672 | 0.6285 |
| glacier_cos_rank | 0.0229 | 0.008 | 0.0245 | 0.1197 |
| glacier_cos_gap | 0.4302 | 0.3099 | 0.5739 | 0.6254 |
| glacier_cos_z | 0.4436 | 0.3061 | 0.6213 | 0.6254 |
| glacier_n | 0.5722 | 0.4715 | 0.7019 | 0.698 |
| glacier_na_cos | 0.534 | 0.4176 | 0.6843 | 0.6495 |

Rank 1 against S5: both right 0.2624, only `glacier_cos` 0.1157, only S5 0.2181, neither 0.4037; `glacier_cos` right where S5 is wrong (answer listed): 0.2874.
In S5's 755 near misses `glacier_cos` scores the answer above S5's first guess 0.6185, below 0.2424, tie 0.0225, missing 0.1166.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1260 | 0.4645 | 0.4666 | 0.4815 | 0.2936 |
| NP-likeness > 2 | 503 | 0.4088 | 0.3502 | 0.3643 | 0.2725 |
| single spectrum | 1081 | 0.4397 | 0.4583 | 0.4451 | 0.2815 |
| np slice | 14 | 0.4595 | 0.6667 | 0.3655 | 0.0 |

## t2 class2, all (n = 699, answer in S4's first 100 for 0.9528)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6876 | 0.5694 | 0.8383 | 0.7277 |
| s4 | 0.5363 | 0.3963 | 0.7167 |  |
| contrastive | 0.5004 | 0.372 | 0.6552 | 0.5359 |
| glacier_cos | 0.4578 | 0.3019 | 0.6481 | 0.5037 |
| glacier_cos_max | 0.4636 | 0.3119 | 0.6567 | 0.51 |
| glacier_cos_rank | 0.2044 | 0.1273 | 0.2861 | 0.2602 |
| glacier_cos_gap | 0.4073 | 0.2675 | 0.5608 | 0.5037 |
| glacier_cos_z | 0.4212 | 0.269 | 0.6009 | 0.5037 |
| glacier_n | 0.5316 | 0.3934 | 0.7124 | 0.5807 |
| glacier_na_cos | 0.4847 | 0.3433 | 0.6595 | 0.5322 |

Rank 1 against S5: both right 0.2546, only `glacier_cos` 0.0472, only S5 0.3147, neither 0.3834; `glacier_cos` right where S5 is wrong (answer listed): 0.1231.
In S5's 268 near misses `glacier_cos` scores the answer above S5's first guess 0.3507, below 0.1604, tie 0.0261, missing 0.4627.

## t1 regrouped would-be B (class2) (n = 315, answer in S4's first 100 for 0.7937)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1738 | 0.0635 | 0.2825 | 0.3678 |
| s4 | 0.1498 | 0.0444 | 0.2508 |  |
| contrastive | 0.1566 | 0.054 | 0.2889 | 0.3215 |
| glacier_cos | 0.459 | 0.3619 | 0.581 | 0.6174 |
| glacier_cos_max | 0.4617 | 0.3683 | 0.5778 | 0.6209 |
| glacier_cos_rank | 0.0062 | 0.0 | 0.0 | 0.105 |
| glacier_cos_gap | 0.3657 | 0.2762 | 0.4794 | 0.6174 |
| glacier_cos_z | 0.3476 | 0.219 | 0.5206 | 0.6174 |
| glacier_n | 0.1567 | 0.054 | 0.2571 | 0.3261 |
| glacier_na_cos | 0.2531 | 0.1556 | 0.3651 | 0.4194 |

Rank 1 against S5: both right 0.0476, only `glacier_cos` 0.3143, only S5 0.0159, neither 0.6222; `glacier_cos` right where S5 is wrong (answer listed): 0.4304.
In S5's 230 near misses `glacier_cos` scores the answer above S5's first guess 0.6522, below 0.1043, tie 0.0, missing 0.2435.

