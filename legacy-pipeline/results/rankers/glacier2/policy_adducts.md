# glacier2 policy read: adducts

Code a76adec-dirty; 450.6 s; simulations made 8,464.

## Set (a): GLACIER-clean tier-2 molecules

660 molecules with the answer in a simulated group, 500 with read spectra, 499 paired.

| setting | mean AUC [95 %] | top-1 | answer cos | rivals cos | AUC -  [95 %] |
|---|---|---|---|---|---|
| N_direct | 0.6766 [0.6481, 0.7048] | 0.243 | 0.181 | 0.124 |  |
| N_shift | 0.6979 [0.6716, 0.7242] | 0.246 | 0.174 | 0.116 |  |
| K_direct | 0.5699 [0.5050, 0.6292] | 0.113 | 0.076 | 0.068 |  |
| K_na | 0.5534 [0.4774, 0.6229] | 0.113 | 0.076 | 0.066 |  |

Secondary, N:adduct=[M+CH2O2-H]- (85 paired): N_direct 0.6403; N_shift 0.6519

Secondary, N:adduct=[M+Cl]- (53 paired): N_direct 0.6491; N_shift 0.6626

Secondary, N:adduct=[M-H2O-H]- (13 paired): N_direct 0.6538; N_shift 0.5855

Secondary, N:adduct=[M-H]- (377 paired): N_direct 0.6869; N_shift 0.7018

Secondary, N:family=N (419 paired): N_direct 0.6766; N_shift 0.6979

Secondary, N:instrument_class=Orbitrap (330 paired): N_direct 0.6701; N_shift 0.6878

Secondary, N:instrument_class=QTOF (141 paired): N_direct 0.6898; N_shift 0.7088

Secondary, K:adduct=[M+K]+ (80 paired): K_direct 0.5699; K_na 0.5534

Secondary, K:family=K (80 paired): K_direct 0.5699; K_na 0.5534

Secondary, K:instrument_class=Orbitrap (72 paired): K_direct 0.5761; K_na 0.5609

Secondary, K:instrument_class=QTOF (8 paired): K_direct 0.5139; K_na 0.4861

Paired N_shift - N_direct: {'molecules': 419, 'auc_difference': 0.0213, 'ci': [0.0049, 0.0385]}
Paired K_na - K_direct: {'molecules': 80, 'auc_difference': -0.0165, 'ci': [-0.0769, 0.0432]}

## Set (b): tier-1 dev molecules, unclean included (leaky in level, not in the contrast)

1,891 molecules with the answer in a simulated group, 130 with read spectra, 130 paired.

| setting | mean AUC [95 %] | top-1 | answer cos | rivals cos | AUC -  [95 %] |
|---|---|---|---|---|---|
| N_direct | 0.7112 [0.6617, 0.7585] | 0.198 | 0.280 | 0.212 |  |
| N_shift | 0.6815 [0.6325, 0.7288] | 0.158 | 0.284 | 0.215 |  |
| K_direct | 0.5623 [0.4741, 0.6513] | 0.172 | 0.019 | 0.013 |  |
| K_na | 0.5761 [0.5000, 0.6571] | 0.138 | 0.026 | 0.016 |  |

Secondary, N:adduct=[M+CH2O2-H]- (25 paired): N_direct 0.6467; N_shift 0.6133

Secondary, N:adduct=[M+Cl]- (4 paired): N_direct 0.6250; N_shift 0.5694

Secondary, N:adduct=[M-H]- (83 paired): N_direct 0.7108; N_shift 0.6834

Secondary, N:family=N (101 paired): N_direct 0.7112; N_shift 0.6815

Secondary, K:adduct=[M+K]+ (29 paired): K_direct 0.5623; K_na 0.5761

Secondary, K:family=K (29 paired): K_direct 0.5623; K_na 0.5761

Paired N_shift - N_direct: {'molecules': 101, 'auc_difference': -0.0297, 'ci': [-0.06, -0.0017]}
Paired K_na - K_direct: {'molecules': 29, 'auc_difference': 0.0139, 'ci': [-0.0364, 0.0632]}

