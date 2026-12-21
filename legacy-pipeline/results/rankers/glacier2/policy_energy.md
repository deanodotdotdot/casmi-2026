# glacier2 policy read: energy

Code a76adec-dirty; 979.9 s; simulations made 26,124.

## Set (a): GLACIER-clean tier-2 molecules

660 molecules with the answer in a simulated group, 239 with read spectra, 239 paired.

| setting | mean AUC [95 %] | top-1 | answer cos | rivals cos | AUC - fixed35 [95 %] |
|---|---|---|---|---|---|
| fixed35 | 0.7745 [0.7427, 0.8056] | 0.368 | 0.347 | 0.215 |  |
| fixed20 | 0.7959 [0.7623, 0.8287] | 0.423 | 0.336 | 0.198 | +0.0215 [-0.0018, +0.0446] |
| fixed40 | 0.7574 [0.7229, 0.7909] | 0.377 | 0.322 | 0.209 | -0.0171 [-0.0405, +0.0057] |
| fixed50 | 0.7453 [0.7121, 0.7792] | 0.343 | 0.290 | 0.195 | -0.0291 [-0.0593, +0.0000] |
| fixed60 | 0.7289 [0.6927, 0.7635] | 0.322 | 0.263 | 0.187 | -0.0456 [-0.0791, -0.0132] |
| mol_mean | 0.7833 [0.7490, 0.8144] | 0.389 | 0.358 | 0.227 | +0.0088 [-0.0147, +0.0320] |
| spec_mean | 0.7866 [0.7546, 0.8163] | 0.398 | 0.381 | 0.241 | +0.0121 [-0.0091, +0.0339] |
| each_mean | 0.7840 [0.7518, 0.8141] | 0.406 | 0.377 | 0.238 | +0.0095 [-0.0128, +0.0316] |
| each_max | 0.7876 [0.7560, 0.8174] | 0.402 | 0.387 | 0.247 | +0.0131 [-0.0092, +0.0365] |
| each_sum | 0.7883 [0.7553, 0.8184] | 0.418 | 0.385 | 0.244 | +0.0138 [-0.0079, +0.0367] |

Secondary, family=H (234 paired): fixed35 0.7612; fixed20 0.7875; fixed40 0.7517; fixed50 0.7393; fixed60 0.7238; mol_mean 0.7753; spec_mean 0.7831; each_mean 0.7805; each_max 0.7842; each_sum 0.7849

Secondary, family=Na (89 paired): fixed35 0.5973; fixed20 0.6039; fixed40 0.6067; fixed50 0.6412; fixed60 0.5923; mol_mean 0.6175; spec_mean 0.6044; each_mean 0.6031; each_max 0.6031; each_sum 0.6037

Secondary, instrument_class=Orbitrap (196 paired): fixed35 0.7620; fixed20 0.7777; fixed40 0.7394; fixed50 0.7310; fixed60 0.7173; mol_mean 0.7608; spec_mean 0.7632; each_mean 0.7611; each_max 0.7661; each_sum 0.7670

Secondary, instrument_class=QTOF (67 paired): fixed35 0.7374; fixed20 0.7743; fixed40 0.7423; fixed50 0.7316; fixed60 0.7269; mol_mean 0.7814; spec_mean 0.7759; each_mean 0.7726; each_max 0.7709; each_sum 0.7709


## Set (b): tier-1 dev molecules, unclean included (leaky in level, not in the contrast)

1,891 molecules with the answer in a simulated group, 155 with read spectra, 155 paired.

| setting | mean AUC [95 %] | top-1 | answer cos | rivals cos | AUC - fixed35 [95 %] |
|---|---|---|---|---|---|
| fixed35 | 0.8882 [0.8588, 0.9147] | 0.568 | 0.608 | 0.372 |  |
| fixed20 | 0.8839 [0.8530, 0.9111] | 0.535 | 0.581 | 0.342 | -0.0043 [-0.0258, +0.0186] |
| fixed40 | 0.8674 [0.8351, 0.8968] | 0.529 | 0.595 | 0.381 | -0.0208 [-0.0423, +0.0007] |
| fixed50 | 0.8516 [0.8208, 0.8810] | 0.458 | 0.552 | 0.362 | -0.0366 [-0.0602, -0.0115] |
| fixed60 | 0.8373 [0.8036, 0.8688] | 0.465 | 0.506 | 0.342 | -0.0509 [-0.0789, -0.0236] |
| mol_mean | 0.8824 [0.8523, 0.9097] | 0.535 | 0.598 | 0.375 | -0.0057 [-0.0208, +0.0100] |
| spec_mean | 0.8953 [0.8666, 0.9219] | 0.581 | 0.631 | 0.393 | +0.0072 [-0.0072, +0.0215] |
| each_mean | 0.8910 [0.8624, 0.9168] | 0.581 | 0.610 | 0.385 | +0.0029 [-0.0172, +0.0237] |
| each_max | 0.8961 [0.8695, 0.9197] | 0.568 | 0.644 | 0.410 | +0.0079 [-0.0093, +0.0265] |
| each_sum | 0.8853 [0.8573, 0.9111] | 0.542 | 0.628 | 0.400 | -0.0029 [-0.0222, +0.0158] |

Secondary, family=H (154 paired): fixed35 0.8838; fixed20 0.8817; fixed40 0.8636; fixed50 0.8499; fixed60 0.8304; mol_mean 0.8824; spec_mean 0.8932; each_mean 0.8874; each_max 0.8932; each_sum 0.8867

Secondary, family=Na (34 paired): fixed35 0.7418; fixed20 0.7386; fixed40 0.6830; fixed50 0.6634; fixed60 0.6699; mol_mean 0.7108; spec_mean 0.7157; each_mean 0.7288; each_max 0.7320; each_sum 0.6993


