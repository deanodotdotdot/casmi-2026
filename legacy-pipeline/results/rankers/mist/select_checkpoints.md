# mist: checkpoints (rankers/mist/select.py)

Molecules: t2 class2 clean 729, t1 class2 clean would-be A+B 895

## t2 class2 clean

| checkpoint | column | MRR@25 | hit@1 | within-formula MRR |
|---|---|---|---|---|
| mist_msg_noaug | mist_cos | 0.1862 | 0.1166 | 0.2603 |
| mist_msg_noaug | mist_ll | 0.2081 | 0.1317 | 0.2837 |
| mist_msg_noaug | mist_tani | 0.1903 | 0.1166 | 0.2594 |
| mist_msg_aug | mist_cos | 0.4189 | 0.3004 | 0.4887 |
| mist_msg_aug | mist_ll | 0.3904 | 0.273 | 0.4772 |
| mist_msg_aug | mist_tani | 0.4149 | 0.2922 | 0.484 |
| mist_canopus_noaug | mist_cos | 0.2472 | 0.1454 | 0.3209 |
| mist_canopus_noaug | mist_ll | 0.2503 | 0.144 | 0.3347 |
| mist_canopus_noaug | mist_tani | 0.2479 | 0.1468 | 0.3195 |
| mist_canopus_aug | mist_cos | 0.3225 | 0.1879 | 0.3979 |
| mist_canopus_aug | mist_ll | 0.2991 | 0.1879 | 0.3875 |
| mist_canopus_aug | mist_tani | 0.3208 | 0.1866 | 0.3974 |
| S4 | - | 0.5704 | 0.4348 | |

## t1 class2 clean would-be A+B

| checkpoint | column | MRR@25 | hit@1 | within-formula MRR |
|---|---|---|---|---|
| mist_msg_noaug | mist_cos | 0.069 | 0.0324 | 0.1695 |
| mist_msg_noaug | mist_ll | 0.0723 | 0.0313 | 0.1851 |
| mist_msg_noaug | mist_tani | 0.0683 | 0.0212 | 0.1737 |
| mist_msg_aug | mist_cos | 0.4723 | 0.3441 | 0.5809 |
| mist_msg_aug | mist_ll | 0.3928 | 0.2771 | 0.5298 |
| mist_msg_aug | mist_tani | 0.4691 | 0.3419 | 0.5818 |
| mist_canopus_noaug | mist_cos | 0.1254 | 0.0547 | 0.2362 |
| mist_canopus_noaug | mist_ll | 0.1359 | 0.0737 | 0.2545 |
| mist_canopus_noaug | mist_tani | 0.1399 | 0.0715 | 0.2483 |
| mist_canopus_aug | mist_cos | 0.3195 | 0.2089 | 0.4115 |
| mist_canopus_aug | mist_ll | 0.2493 | 0.1564 | 0.3823 |
| mist_canopus_aug | mist_tani | 0.3132 | 0.2078 | 0.4089 |
| S4 | - | 0.7114 | 0.5989 | |

