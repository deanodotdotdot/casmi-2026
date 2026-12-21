# mist: checkpoints (rankers/mist/select.py; clean lists msg_aug, canopus)

Molecules: t2 class2 clean 521, t1 class2 clean would-be A+B 457

## t2 class2 clean

| checkpoint | column | MRR@25 | hit@1 | within-formula MRR |
|---|---|---|---|---|
| mist_msg_noaug | mist_cos | 0.1616 | 0.096 | 0.2345 |
| mist_msg_noaug | mist_ll | 0.1826 | 0.1094 | 0.2562 |
| mist_msg_noaug | mist_tani | 0.1682 | 0.096 | 0.234 |
| mist_msg_aug | mist_cos | 0.3771 | 0.2572 | 0.4504 |
| mist_msg_aug | mist_ll | 0.3442 | 0.2265 | 0.4357 |
| mist_msg_aug | mist_tani | 0.3761 | 0.2534 | 0.4478 |
| mist_canopus_noaug | mist_cos | 0.2279 | 0.1267 | 0.296 |
| mist_canopus_noaug | mist_ll | 0.2313 | 0.1248 | 0.3068 |
| mist_canopus_noaug | mist_tani | 0.2328 | 0.1305 | 0.303 |
| mist_canopus_aug | mist_cos | 0.3025 | 0.1747 | 0.3702 |
| mist_canopus_aug | mist_ll | 0.2715 | 0.1708 | 0.3522 |
| mist_canopus_aug | mist_tani | 0.3011 | 0.167 | 0.3709 |
| S4 | - | 0.5492 | 0.4107 | |

## t1 class2 clean would-be A+B

| checkpoint | column | MRR@25 | hit@1 | within-formula MRR |
|---|---|---|---|---|
| mist_msg_noaug | mist_cos | 0.0622 | 0.0263 | 0.1675 |
| mist_msg_noaug | mist_ll | 0.0638 | 0.0263 | 0.1832 |
| mist_msg_noaug | mist_tani | 0.0684 | 0.0219 | 0.1741 |
| mist_msg_aug | mist_cos | 0.4383 | 0.2998 | 0.5531 |
| mist_msg_aug | mist_ll | 0.3523 | 0.2298 | 0.4983 |
| mist_msg_aug | mist_tani | 0.4287 | 0.2954 | 0.5443 |
| mist_canopus_noaug | mist_cos | 0.1485 | 0.0656 | 0.26 |
| mist_canopus_noaug | mist_ll | 0.1719 | 0.1028 | 0.2887 |
| mist_canopus_noaug | mist_tani | 0.1702 | 0.0897 | 0.2784 |
| mist_canopus_aug | mist_cos | 0.3658 | 0.2363 | 0.4613 |
| mist_canopus_aug | mist_ll | 0.287 | 0.186 | 0.431 |
| mist_canopus_aug | mist_tani | 0.3629 | 0.2495 | 0.454 |
| S4 | - | 0.6722 | 0.5514 | |

