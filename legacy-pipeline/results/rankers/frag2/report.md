# frag2: the standard report

Primary column `frag2_precision` (higher is better); code dc1ec6d; all molecules.

## t1 class2, would-be A+B (n = 1624, answer in S4's first 100 for 0.9569)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8052 | 0.7254 | 0.9021 | 0.8579 |
| s4 | 0.7189 | 0.5998 | 0.8732 |  |
| contrastive | 0.6208 | 0.4982 | 0.7796 | 0.6782 |
| frag2_explained | 0.2921 | 0.1841 | 0.4076 | 0.3784 |
| frag2_weighted | 0.3222 | 0.2106 | 0.4384 | 0.4019 |
| frag2_disc | 0.1773 | 0.0837 | 0.2716 | 0.3262 |
| frag2_cover | 0.2491 | 0.1367 | 0.3639 | 0.3726 |
| frag2_cover_w | 0.2645 | 0.1472 | 0.3953 | 0.3825 |
| frag2_precision | 0.2207 | 0.1034 | 0.3344 | 0.3334 |
| frag2_llr | 0.2545 | 0.1422 | 0.3855 | 0.3312 |
| frag2_votes | 0.2662 | 0.1404 | 0.4083 | 0.4596 |
| frag2_loss | 0.6302 | 0.5191 | 0.7648 | 0.6957 |
| frag2_loss_nb | 0.154 | 0.0868 | 0.2174 | 0.2779 |
| frag2_n_frag | 0.0367 | 0.0117 | 0.0474 | 0.1121 |
| frag2_group_n | 0.5519 | 0.4532 | 0.6798 | 0.7787 |
| frag2_weighted_rank | 0.0198 | 0.0105 | 0.0234 | 0.0904 |
| frag2_weighted_gap | 0.1822 | 0.0751 | 0.2783 | 0.4019 |
| frag2_precision_rank | 0.0199 | 0.0111 | 0.0259 | 0.0859 |
| frag2_precision_gap | 0.1457 | 0.0554 | 0.2155 | 0.3334 |
| frag2_cover_w_rank | 0.0552 | 0.0394 | 0.0677 | 0.1383 |
| frag2_cover_w_gap | 0.1688 | 0.0677 | 0.2605 | 0.3798 |
| frag2_llr_rank | 0.0119 | 0.0049 | 0.0154 | 0.0756 |
| frag2_llr_gap | 0.1409 | 0.0511 | 0.2118 | 0.3312 |
| frag2_loss_nb_rank | 0.0429 | 0.0148 | 0.0585 | 0.1429 |
| frag2_loss_nb_gap | 0.1235 | 0.0548 | 0.1915 | 0.2779 |

Rank 1 against S5: both right 0.0874, only `frag2_precision` 0.016, only S5 0.6379, neither 0.2586; `frag2_precision` right where S5 is wrong (answer listed): 0.0691.
In S5's 376 near misses `frag2_precision` scores the answer above S5's first guess 0.5878, below 0.3005, tie 0.1117, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 312 | 0.2432 | 0.6475 | 0.6932 | 0.0833 |
| NP-likeness > 2 | 277 | 0.0954 | 0.6682 | 0.3871 | 0.0198 |
| single spectrum | 422 | 0.1783 | 0.7118 | 0.5359 | 0.0619 |
| np slice | 245 | 0.1751 | 0.9298 | 0.5442 | 0.0 |

## t1 class2, all (n = 2634, answer in S4's first 100 for 0.9043)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6479 | 0.5513 | 0.7673 | 0.7423 |
| s4 | 0.597 | 0.4711 | 0.7612 |  |
| contrastive | 0.5457 | 0.4195 | 0.7088 | 0.6376 |
| frag2_explained | 0.244 | 0.1492 | 0.3432 | 0.3561 |
| frag2_weighted | 0.2768 | 0.1781 | 0.3781 | 0.3873 |
| frag2_disc | 0.1633 | 0.0778 | 0.2487 | 0.318 |
| frag2_cover | 0.2296 | 0.1234 | 0.3394 | 0.3654 |
| frag2_cover_w | 0.2471 | 0.1382 | 0.3614 | 0.3743 |
| frag2_precision | 0.1904 | 0.0881 | 0.2904 | 0.3229 |
| frag2_llr | 0.2147 | 0.1192 | 0.3193 | 0.317 |
| frag2_votes | 0.2376 | 0.1264 | 0.3447 | 0.4384 |
| frag2_loss | 0.5401 | 0.4218 | 0.6868 | 0.6375 |
| frag2_loss_nb | 0.1462 | 0.0752 | 0.2187 | 0.2819 |
| frag2_n_frag | 0.0332 | 0.0106 | 0.0425 | 0.1153 |
| frag2_group_n | 0.462 | 0.3607 | 0.5938 | 0.6945 |
| frag2_weighted_rank | 0.0258 | 0.0129 | 0.0311 | 0.1034 |
| frag2_weighted_gap | 0.171 | 0.0763 | 0.2604 | 0.3873 |
| frag2_precision_rank | 0.0265 | 0.0144 | 0.0353 | 0.1004 |
| frag2_precision_gap | 0.133 | 0.0513 | 0.1967 | 0.3229 |
| frag2_cover_w_rank | 0.0544 | 0.0361 | 0.0706 | 0.1417 |
| frag2_cover_w_gap | 0.1642 | 0.0756 | 0.2449 | 0.3726 |
| frag2_llr_rank | 0.0109 | 0.0038 | 0.0133 | 0.077 |
| frag2_llr_gap | 0.1268 | 0.0494 | 0.1849 | 0.317 |
| frag2_loss_nb_rank | 0.0326 | 0.0106 | 0.0433 | 0.1251 |
| frag2_loss_nb_gap | 0.1191 | 0.0475 | 0.1936 | 0.2819 |

Rank 1 against S5: both right 0.0702, only `frag2_precision` 0.0178, only S5 0.481, neither 0.4309; `frag2_precision` right where S5 is wrong (answer listed): 0.0505.
In S5's 930 near misses `frag2_precision` scores the answer above S5's first guess 0.5054, below 0.3366, tie 0.1505, missing 0.0075.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.1658 | 0.4546 | 0.4883 | 0.046 |
| NP-likeness > 2 | 684 | 0.0908 | 0.4534 | 0.3685 | 0.013 |
| single spectrum | 1234 | 0.1538 | 0.4983 | 0.4551 | 0.0409 |
| np slice | 245 | 0.1751 | 0.9298 | 0.5442 | 0.0 |

## t1 class1, all (n = 2634, answer in S4's first 100 for 0.9104)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6589 | 0.5657 | 0.7771 | 0.7474 |
| s4 | 0.6696 | 0.5809 | 0.7844 |  |
| contrastive | 0.5497 | 0.4229 | 0.7134 | 0.6379 |
| frag2_explained | 0.2497 | 0.156 | 0.3478 | 0.3625 |
| frag2_weighted | 0.2821 | 0.1841 | 0.3827 | 0.3929 |
| frag2_disc | 0.1658 | 0.0797 | 0.2521 | 0.3231 |
| frag2_cover | 0.2353 | 0.1298 | 0.3443 | 0.3719 |
| frag2_cover_w | 0.2525 | 0.1443 | 0.3664 | 0.3807 |
| frag2_precision | 0.1939 | 0.0911 | 0.2938 | 0.3267 |
| frag2_llr | 0.2175 | 0.1215 | 0.3231 | 0.3202 |
| frag2_votes | 0.2517 | 0.1344 | 0.369 | 0.4573 |
| frag2_loss | 0.5976 | 0.5072 | 0.7062 | 0.6916 |
| frag2_loss_nb | 0.1576 | 0.0892 | 0.2263 | 0.2969 |
| frag2_n_frag | 0.0337 | 0.011 | 0.0429 | 0.1174 |
| frag2_group_n | 0.5202 | 0.4484 | 0.6116 | 0.7626 |
| frag2_weighted_rank | 0.0276 | 0.0152 | 0.0326 | 0.1072 |
| frag2_weighted_gap | 0.1738 | 0.079 | 0.2635 | 0.3929 |
| frag2_precision_rank | 0.0282 | 0.0167 | 0.0364 | 0.104 |
| frag2_precision_gap | 0.1353 | 0.0532 | 0.1993 | 0.3267 |
| frag2_cover_w_rank | 0.0605 | 0.0456 | 0.0729 | 0.1513 |
| frag2_cover_w_gap | 0.1674 | 0.0786 | 0.2475 | 0.3787 |
| frag2_llr_rank | 0.0122 | 0.0057 | 0.0137 | 0.0802 |
| frag2_llr_gap | 0.1286 | 0.0509 | 0.1875 | 0.3202 |
| frag2_loss_nb_rank | 0.0337 | 0.0114 | 0.044 | 0.1286 |
| frag2_loss_nb_gap | 0.1281 | 0.0569 | 0.2008 | 0.2969 |

Rank 1 against S5: both right 0.0756, only `frag2_precision` 0.0156, only S5 0.4901, neither 0.4188; `frag2_precision` right where S5 is wrong (answer listed): 0.0452.
In S5's 908 near misses `frag2_precision` scores the answer above S5's first guess 0.4802, below 0.3392, tie 0.1729, missing 0.0077.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1322 | 0.1665 | 0.4829 | 0.4892 | 0.0448 |
| NP-likeness > 2 | 684 | 0.0913 | 0.4499 | 0.3718 | 0.0101 |
| single spectrum | 1234 | 0.1556 | 0.4989 | 0.4575 | 0.0407 |
| np slice | 245 | 0.18 | 0.8404 | 0.5473 | 0.0172 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9578)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7458 | 0.6475 | 0.8704 | 0.783 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.594 |
| frag2_explained | 0.2908 | 0.181 | 0.4177 | 0.3462 |
| frag2_weighted | 0.3013 | 0.1866 | 0.4281 | 0.3561 |
| frag2_disc | 0.206 | 0.1066 | 0.3074 | 0.3084 |
| frag2_cover | 0.2548 | 0.14 | 0.3777 | 0.3283 |
| frag2_cover_w | 0.2547 | 0.1403 | 0.3811 | 0.3255 |
| frag2_precision | 0.2601 | 0.1463 | 0.3808 | 0.3203 |
| frag2_llr | 0.2667 | 0.1554 | 0.3934 | 0.3148 |
| frag2_votes | 0.2036 | 0.1025 | 0.2963 | 0.3842 |
| frag2_loss | 0.5011 | 0.3811 | 0.6453 | 0.555 |
| frag2_loss_nb | 0.1898 | 0.1028 | 0.2743 | 0.2779 |
| frag2_n_frag | 0.031 | 0.0069 | 0.0407 | 0.0923 |
| frag2_group_n | 0.5122 | 0.3931 | 0.6687 | 0.6476 |
| frag2_weighted_rank | 0.0284 | 0.0148 | 0.0353 | 0.0792 |
| frag2_weighted_gap | 0.1921 | 0.0921 | 0.2922 | 0.3561 |
| frag2_precision_rank | 0.0235 | 0.0132 | 0.0277 | 0.0697 |
| frag2_precision_gap | 0.1687 | 0.0813 | 0.2349 | 0.3203 |
| frag2_cover_w_rank | 0.0426 | 0.0277 | 0.0526 | 0.0963 |
| frag2_cover_w_gap | 0.1668 | 0.0728 | 0.2582 | 0.3221 |
| frag2_llr_rank | 0.0152 | 0.0054 | 0.0189 | 0.0605 |
| frag2_llr_gap | 0.1629 | 0.0719 | 0.2427 | 0.3148 |
| frag2_loss_nb_rank | 0.048 | 0.0139 | 0.0643 | 0.1178 |
| frag2_loss_nb_gap | 0.1486 | 0.0656 | 0.2276 | 0.2779 |

Rank 1 against S5: both right 0.1258, only `frag2_precision` 0.0205, only S5 0.5218, neither 0.332; `frag2_precision` right where S5 is wrong (answer listed): 0.0661.
In S5's 984 near misses `frag2_precision` scores the answer above S5's first guess 0.4441, below 0.3171, tie 0.2348, missing 0.0041.

## t1 regrouped would-be B (class2) (n = 334, answer in S4's first 100 for 0.8054)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1773 | 0.0659 | 0.2814 | 0.3639 |
| s4 | 0.1517 | 0.0419 | 0.2545 |  |
| contrastive | 0.1592 | 0.0509 | 0.2964 | 0.3171 |
| frag2_explained | 0.3481 | 0.2275 | 0.497 | 0.5061 |
| frag2_weighted | 0.384 | 0.2545 | 0.5509 | 0.5505 |
| frag2_disc | 0.2263 | 0.1108 | 0.3623 | 0.4594 |
| frag2_cover | 0.248 | 0.1228 | 0.4072 | 0.4635 |
| frag2_cover_w | 0.2822 | 0.1557 | 0.4461 | 0.5055 |
| frag2_precision | 0.2302 | 0.1138 | 0.3413 | 0.4676 |
| frag2_llr | 0.3357 | 0.2156 | 0.485 | 0.52 |
| frag2_votes | 0.1829 | 0.0958 | 0.2635 | 0.4513 |
| frag2_loss | 0.1683 | 0.0509 | 0.2784 | 0.3313 |
| frag2_loss_nb | 0.0569 | 0.012 | 0.0928 | 0.206 |
| frag2_n_frag | 0.0438 | 0.015 | 0.0599 | 0.1471 |
| frag2_group_n | 0.1203 | 0.0479 | 0.1766 | 0.3213 |
| frag2_weighted_rank | 0.003 | 0.0 | 0.006 | 0.0767 |
| frag2_weighted_gap | 0.228 | 0.1108 | 0.3473 | 0.5505 |
| frag2_precision_rank | 0.0037 | 0.0 | 0.009 | 0.0785 |
| frag2_precision_gap | 0.1696 | 0.0749 | 0.2665 | 0.4676 |
| frag2_cover_w_rank | 0.0076 | 0.0 | 0.012 | 0.0837 |
| frag2_cover_w_gap | 0.2054 | 0.0988 | 0.2904 | 0.5055 |
| frag2_llr_rank | 0.0025 | 0.0 | 0.003 | 0.0738 |
| frag2_llr_gap | 0.1943 | 0.0838 | 0.3054 | 0.52 |
| frag2_loss_nb_rank | 0.0205 | 0.006 | 0.024 | 0.128 |
| frag2_loss_nb_gap | 0.0536 | 0.018 | 0.0749 | 0.206 |

Rank 1 against S5: both right 0.012, only `frag2_precision` 0.1018, only S5 0.0539, neither 0.8323; `frag2_precision` right where S5 is wrong (answer listed): 0.1377.
In S5's 247 near misses `frag2_precision` scores the answer above S5's first guess 0.7733, below 0.166, tie 0.0607, missing 0.0.

