# The default set of 21 November 2026 on the evaluation datasets

`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable` against the default before it, `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (the "vendor set"), molecule by molecule. The new default is the vendor set with the checkpoint `final30B` in place of `final30` and the fragment term's water rule on. MRR@25 of the first accepted answer, the three-spectrum view. The interval is the 95% bootstrap interval of the mean paired difference (10,000 resamples). Written by `scripts/water_final30b_reading.py read`; the numbers are in `water_final30b_reading.json`.

## The library off

| dataset | molecules | group | vendor set | new default | difference | interval | better | worse | first place, vendor set | first place, new default |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | 171 | every molecule | 0.8404 | 0.8420 | +0.0016 | [-0.0089, +0.0129] | 5 | 5 | 130 | 131 |
| Enveda natural products | 171 | the ranker never saw | 0.8404 | 0.8420 | +0.0016 | [-0.0090, +0.0128] | 5 | 5 | 130 | 131 |
| TIMS Bench plant standards | 17 | every molecule | 0.9020 | 0.9020 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 14 | 14 |
| TIMS Bench plant standards | 17 | the ranker never saw | 0.9020 | 0.9020 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 14 | 14 |
| CASMI 2022 transfer | 468 | every molecule | 0.4636 | 0.4619 | -0.0016 | [-0.0087, +0.0053] | 43 | 40 | 165 | 162 |
| CASMI 2022 transfer | 396 | the ranker never saw | 0.4085 | 0.4106 | +0.0021 | [-0.0046, +0.0091] | 41 | 34 | 115 | 115 |
| CASMI 2022 transfer | 72 | the ranker was trained on | 0.7661 | 0.7440 | -0.0221 | [-0.0517, +0.0009] | 2 | 6 | 50 | 47 |
| CASMI 2022 transfer | 373 | never seen, no reference spectrum left | 0.3855 | 0.3891 | +0.0036 | [-0.0029, +0.0103] | 41 | 33 | 98 | 99 |
| CASMI 2022 transfer | 172 | never seen, no reference spectrum left, annotated answer | 0.4598 | 0.4618 | +0.0020 | [-0.0075, +0.0116] | 16 | 17 | 55 | 55 |
| CASMI 2017 | 164 | every molecule | 0.5964 | 0.5930 | -0.0034 | [-0.0136, +0.0063] | 16 | 17 | 76 | 76 |
| CASMI 2017 | 49 | the ranker never saw | 0.4970 | 0.4901 | -0.0069 | [-0.0236, +0.0068] | 8 | 6 | 16 | 16 |
| CASMI 2017 | 115 | the ranker was trained on | 0.6387 | 0.6368 | -0.0019 | [-0.0145, +0.0111] | 8 | 11 | 60 | 60 |
| CASMI 2017 | 20 | never seen, no reference spectrum left | 0.5136 | 0.5169 | +0.0033 | [-0.0023, +0.0125] | 2 | 2 | 7 | 7 |
| CASMI 2017 | 16 | never seen, no reference spectrum left, annotated answer | 0.4884 | 0.4933 | +0.0050 | [-0.0014, +0.0160] | 2 | 1 | 5 | 5 |
| Public natural products | 3,332 | every molecule | 0.7319 | 0.7306 | -0.0014 | [-0.0041, +0.0013] | 141 | 171 | 2086 | 2079 |
| Public natural products | 867 | the ranker never saw | 0.6430 | 0.6436 | +0.0005 | [-0.0052, +0.0062] | 47 | 51 | 459 | 461 |
| Public natural products | 2,465 | the ranker was trained on | 0.7632 | 0.7612 | -0.0020 | [-0.0051, +0.0011] | 94 | 120 | 1627 | 1618 |
| Public natural products | 35 | never seen, no reference spectrum left | 0.5538 | 0.5580 | +0.0042 | [-0.0595, +0.0615] | 3 | 3 | 14 | 14 |
| Public natural products | 35 | never seen, no reference spectrum left, annotated answer | 0.5538 | 0.5580 | +0.0042 | [-0.0579, +0.0607] | 3 | 3 | 14 | 14 |
| the four development datasets together | 3,520 | every molecule | 0.7380 | 0.7368 | -0.0012 | [-0.0038, +0.0014] | 146 | 176 | 2230 | 2224 |
| the four development datasets together | 1,055 | the ranker never saw | 0.6792 | 0.6799 | +0.0007 | [-0.0043, +0.0059] | 52 | 56 | 603 | 606 |
| the four development datasets together | 2,465 | the ranker was trained on | 0.7632 | 0.7612 | -0.0020 | [-0.0051, +0.0010] | 94 | 120 | 1627 | 1618 |

## The query's own library twins hidden

| dataset | molecules | group | vendor set | new default | difference | interval | better | worse | first place, vendor set | first place, new default |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | 171 | every molecule | 0.8585 | 0.8646 | +0.0061 | [-0.0000, +0.0151] | 3 | 1 | 134 | 136 |
| Enveda natural products | 171 | the ranker never saw | 0.8585 | 0.8646 | +0.0061 | [-0.0000, +0.0151] | 3 | 1 | 134 | 136 |
| TIMS Bench plant standards | 17 | every molecule | 0.9412 | 0.9412 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 15 | 15 |
| TIMS Bench plant standards | 17 | the ranker never saw | 0.9412 | 0.9412 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 15 | 15 |
| CASMI 2022 transfer | 468 | every molecule | 0.4643 | 0.4652 | +0.0009 | [-0.0052, +0.0067] | 40 | 35 | 167 | 167 |
| CASMI 2022 transfer | 396 | the ranker never saw | 0.4021 | 0.4049 | +0.0029 | [-0.0034, +0.0094] | 39 | 32 | 113 | 114 |
| CASMI 2022 transfer | 72 | the ranker was trained on | 0.8068 | 0.7968 | -0.0100 | [-0.0293, +0.0001] | 1 | 3 | 54 | 53 |
| CASMI 2022 transfer | 373 | never seen, no reference spectrum left | 0.3793 | 0.3823 | +0.0031 | [-0.0036, +0.0099] | 39 | 32 | 96 | 97 |
| CASMI 2022 transfer | 172 | never seen, no reference spectrum left, annotated answer | 0.4500 | 0.4514 | +0.0014 | [-0.0079, +0.0109] | 15 | 16 | 54 | 54 |
| CASMI 2017 | 164 | every molecule | 0.7234 | 0.7242 | +0.0008 | [-0.0012, +0.0032] | 10 | 6 | 102 | 102 |
| CASMI 2017 | 49 | the ranker never saw | 0.5877 | 0.5922 | +0.0044 | [-0.0001, +0.0112] | 6 | 2 | 22 | 22 |
| CASMI 2017 | 115 | the ranker was trained on | 0.7813 | 0.7805 | -0.0007 | [-0.0027, +0.0008] | 4 | 4 | 80 | 80 |
| CASMI 2017 | 20 | never seen, no reference spectrum left | 0.4683 | 0.4699 | +0.0016 | [-0.0023, +0.0073] | 2 | 2 | 6 | 6 |
| CASMI 2017 | 16 | never seen, no reference spectrum left, annotated answer | 0.4317 | 0.4346 | +0.0029 | [-0.0011, +0.0097] | 2 | 1 | 4 | 4 |
| Public natural products | 3,332 | every molecule | 0.7402 | 0.7396 | -0.0006 | [-0.0026, +0.0014] | 91 | 119 | 2093 | 2090 |
| Public natural products | 867 | the ranker never saw | 0.6920 | 0.6936 | +0.0016 | [-0.0027, +0.0060] | 30 | 31 | 506 | 509 |
| Public natural products | 2,465 | the ranker was trained on | 0.7572 | 0.7558 | -0.0014 | [-0.0036, +0.0008] | 61 | 88 | 1587 | 1581 |
| Public natural products | 35 | never seen, no reference spectrum left | 0.5333 | 0.5375 | +0.0042 | [-0.0595, +0.0615] | 3 | 3 | 13 | 13 |
| Public natural products | 35 | never seen, no reference spectrum left, annotated answer | 0.5333 | 0.5375 | +0.0042 | [-0.0577, +0.0613] | 3 | 3 | 13 | 13 |
| the four development datasets together | 3,520 | every molecule | 0.7469 | 0.7466 | -0.0003 | [-0.0022, +0.0016] | 94 | 120 | 2242 | 2241 |
| the four development datasets together | 1,055 | the ranker never saw | 0.7230 | 0.7253 | +0.0023 | [-0.0014, +0.0061] | 33 | 32 | 655 | 660 |
| the four development datasets together | 2,465 | the ranker was trained on | 0.7572 | 0.7558 | -0.0014 | [-0.0036, +0.0008] | 61 | 88 | 1587 | 1581 |

## Every reference spectrum of the molecule hidden

| dataset | molecules | group | vendor set | new default | difference | interval | better | worse | first place, vendor set | first place, new default |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| Enveda natural products | 171 | every molecule | 0.7158 | 0.7181 | +0.0023 | [-0.0078, +0.0133] | 5 | 4 | 95 | 96 |
| Enveda natural products | 171 | the ranker never saw | 0.7158 | 0.7181 | +0.0023 | [-0.0081, +0.0132] | 5 | 4 | 95 | 96 |
| TIMS Bench plant standards | 17 | every molecule | 0.7917 | 0.7917 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 11 | 11 |
| TIMS Bench plant standards | 17 | the ranker never saw | 0.7917 | 0.7917 | +0.0000 | [+0.0000, +0.0000] | 0 | 0 | 11 | 11 |
| CASMI 2022 transfer | 468 | every molecule | 0.4479 | 0.4469 | -0.0009 | [-0.0079, +0.0057] | 41 | 38 | 156 | 154 |
| CASMI 2022 transfer | 396 | the ranker never saw | 0.3988 | 0.4004 | +0.0016 | [-0.0049, +0.0084] | 39 | 33 | 111 | 111 |
| CASMI 2022 transfer | 72 | the ranker was trained on | 0.7178 | 0.7029 | -0.0149 | [-0.0404, +0.0035] | 2 | 5 | 45 | 43 |
| CASMI 2022 transfer | 373 | never seen, no reference spectrum left | 0.3793 | 0.3823 | +0.0031 | [-0.0033, +0.0098] | 39 | 32 | 96 | 97 |
| CASMI 2022 transfer | 172 | never seen, no reference spectrum left, annotated answer | 0.4500 | 0.4514 | +0.0014 | [-0.0079, +0.0112] | 15 | 16 | 54 | 54 |
| CASMI 2017 | 164 | every molecule | 0.4906 | 0.4908 | +0.0003 | [-0.0065, +0.0086] | 16 | 15 | 54 | 55 |
| CASMI 2017 | 49 | the ranker never saw | 0.4393 | 0.4367 | -0.0025 | [-0.0164, +0.0085] | 8 | 5 | 13 | 13 |
| CASMI 2017 | 115 | the ranker was trained on | 0.5125 | 0.5139 | +0.0014 | [-0.0062, +0.0120] | 8 | 10 | 41 | 42 |
| CASMI 2017 | 20 | never seen, no reference spectrum left | 0.4683 | 0.4699 | +0.0016 | [-0.0023, +0.0075] | 2 | 2 | 6 | 6 |
| CASMI 2017 | 16 | never seen, no reference spectrum left, annotated answer | 0.4317 | 0.4346 | +0.0029 | [-0.0011, +0.0097] | 2 | 1 | 4 | 4 |
| Public natural products | 3,332 | every molecule | 0.6548 | 0.6535 | -0.0013 | [-0.0036, +0.0010] | 129 | 161 | 1702 | 1696 |
| Public natural products | 867 | the ranker never saw | 0.5645 | 0.5646 | +0.0002 | [-0.0050, +0.0053] | 45 | 48 | 357 | 358 |
| Public natural products | 2,465 | the ranker was trained on | 0.6866 | 0.6848 | -0.0018 | [-0.0044, +0.0008] | 84 | 113 | 1345 | 1338 |
| Public natural products | 35 | never seen, no reference spectrum left | 0.5333 | 0.5375 | +0.0042 | [-0.0581, +0.0615] | 3 | 3 | 13 | 13 |
| Public natural products | 35 | never seen, no reference spectrum left, annotated answer | 0.5333 | 0.5375 | +0.0042 | [-0.0599, +0.0612] | 3 | 3 | 13 | 13 |
| the four development datasets together | 3,520 | every molecule | 0.6585 | 0.6574 | -0.0011 | [-0.0034, +0.0011] | 134 | 165 | 1808 | 1803 |
| the four development datasets together | 1,055 | the ranker never saw | 0.5927 | 0.5932 | +0.0005 | [-0.0040, +0.0051] | 50 | 52 | 463 | 465 |
| the four development datasets together | 2,465 | the ranker was trained on | 0.6866 | 0.6848 | -0.0018 | [-0.0045, +0.0008] | 84 | 113 | 1345 | 1338 |
