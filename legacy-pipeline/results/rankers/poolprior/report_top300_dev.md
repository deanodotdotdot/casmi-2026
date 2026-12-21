# poolprior: the standard report (top300_dev)

Primary column `poolprior_np` (higher is better); code fdcbe5e-dirty; restricted to build/rankers/regroup/dev_all.txt; tier-1 sets over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f).

**Headline: `poolprior_np` alone, S5 and the contrastive score on the realistic groups** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | S5 | contrastive | poolprior_np alone |
|---|---|---|---|---|
| class1, refs >= 1 | 1011 | 0.8610 [0.8427, 0.8767] | 0.6480 [0.6234, 0.6706] | 0.1031 [0.0912, 0.1144] |
| class2, would-be A | 894 | 0.8404 [0.8223, 0.8608] | 0.6072 [0.5821, 0.6329] | 0.0994 [0.0864, 0.1136] |
| class2, would-be B | 242 | 0.6986 [0.6527, 0.7417] | 0.6982 [0.6477, 0.7433] | 0.0789 [0.0610, 0.0993] |
| class2, regrouped would-be B | 232 | 0.1863 [0.1541, 0.2214] | 0.1575 [0.1298, 0.1894] | 0.0726 [0.0555, 0.0924] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| poolprior_np alone - S5 | -0.7579 [-0.7762, -0.7373] | -0.7410 [-0.7638, -0.7190] | -0.6198 [-0.6651, -0.5745] | -0.1137 [-0.1522, -0.0774] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| poolprior_np alone - S5 | 0.0389 (1011) | 0.0448 (894) | 0.0906 (242) | 0.0748 (232) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| poolprior_np alone - S5 | -0.3515 [-0.3609, -0.3426] | -0.3628 [-0.3732, -0.3530] | -0.3742 [-0.3867, -0.3626] | -0.3856 [-0.4007, -0.3716] |

## t1 class1, refs >= 1 (n = 1011, answer in S4's first 100 for 0.9862)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.861 | 0.7943 | 0.9486 | 0.8828 |
| s4 | 0.8793 | 0.8299 | 0.9426 |  |
| contrastive | 0.648 | 0.5232 | 0.82 | 0.6831 |
| poolprior_in_coconut | 0.5989 | 0.5134 | 0.6973 | 0.7515 |
| poolprior_in_taxonomy | 0.6914 | 0.5856 | 0.8289 | 0.7944 |
| poolprior_in_pathway | 0.8112 | 0.7161 | 0.9327 | 0.8526 |
| poolprior_in_pubchemlite | 0.7508 | 0.6795 | 0.8289 | 0.8402 |
| poolprior_in_chebi | 0.7186 | 0.6212 | 0.8506 | 0.8157 |
| poolprior_in_norman | 0.7383 | 0.6182 | 0.907 | 0.8247 |
| poolprior_chebi_id | 0.6654 | 0.549 | 0.8417 | 0.7849 |
| poolprior_drugbank | 0.7922 | 0.6795 | 0.9486 | 0.8668 |
| poolprior_hmdb | 0.7642 | 0.6489 | 0.9219 | 0.8371 |
| poolprior_kegg | 0.7756 | 0.6578 | 0.9377 | 0.8448 |
| poolprior_lipidmaps | 0.8009 | 0.7221 | 0.8961 | 0.8472 |
| poolprior_metabolights | 0.802 | 0.7013 | 0.9288 | 0.8474 |
| poolprior_metabolomics_workbench | 0.7107 | 0.6053 | 0.8417 | 0.8024 |
| poolprior_lite_agrochem | 0.8488 | 0.7735 | 0.9416 | 0.8923 |
| poolprior_lite_biopathway | 0.8052 | 0.7062 | 0.9337 | 0.8509 |
| poolprior_lite_drugmedic | 0.7392 | 0.5846 | 0.9407 | 0.8416 |
| poolprior_lite_food | 0.8029 | 0.7092 | 0.9298 | 0.8507 |
| poolprior_lite_pharmaco | 0.6814 | 0.5223 | 0.9031 | 0.7884 |
| poolprior_lite_safety | 0.5928 | 0.4085 | 0.8487 | 0.7489 |
| poolprior_lite_toxicity | 0.6131 | 0.4639 | 0.8318 | 0.7422 |
| poolprior_lite_knownuse | 0.6997 | 0.5371 | 0.9248 | 0.8019 |
| poolprior_lite_disorder | 0.759 | 0.6231 | 0.9456 | 0.8459 |
| poolprior_lite_identification | 0.8494 | 0.7715 | 0.9436 | 0.884 |
| poolprior_lite_normansle | 0.7262 | 0.6063 | 0.8971 | 0.8216 |
| poolprior_taxa_plant | 0.5989 | 0.4728 | 0.7616 | 0.7085 |
| poolprior_taxa_animal | 0.668 | 0.5183 | 0.8595 | 0.7583 |
| poolprior_taxa_fungi | 0.6682 | 0.542 | 0.8358 | 0.7514 |
| poolprior_taxa_bacteria | 0.7002 | 0.5648 | 0.8863 | 0.773 |
| poolprior_taxa_other | 0.7656 | 0.6597 | 0.9159 | 0.8177 |
| poolprior_taxa_src | 0.5708 | 0.4184 | 0.7715 | 0.7046 |
| poolprior_np | 0.1031 | 0.0346 | 0.1454 | 0.1821 |
| poolprior_sa | 0.0281 | 0.0049 | 0.0277 | 0.087 |
| poolprior_heavy | 0.3366 | 0.271 | 0.4144 | 0.9057 |
| poolprior_rings | 0.0873 | 0.0376 | 0.1296 | 0.2769 |
| poolprior_arom_rings | 0.1363 | 0.0979 | 0.1771 | 0.4044 |
| poolprior_fsp3 | 0.0752 | 0.0307 | 0.1048 | 0.2193 |
| poolprior_stereo | 0.1128 | 0.0376 | 0.1652 | 0.2021 |
| poolprior_hbd | 0.1229 | 0.0692 | 0.1682 | 0.2211 |
| poolprior_hba | 0.242 | 0.1494 | 0.3551 | 0.5362 |
| poolprior_halogen | 0.2629 | 0.1691 | 0.3709 | 0.9057 |
| poolprior_has_f | 0.3412 | 0.2532 | 0.4431 | 0.9057 |
| poolprior_has_s | 0.4381 | 0.3363 | 0.5618 | 0.9057 |
| poolprior_has_p | 0.6554 | 0.5252 | 0.82 | 0.9057 |
| poolprior_n_atoms | 0.2734 | 0.1988 | 0.3521 | 0.9057 |
| poolprior_sugar | 0.7428 | 0.6528 | 0.8675 | 0.8254 |
| poolprior_rdbe | 0.2743 | 0.2067 | 0.3581 | 0.9037 |
| poolprior_o_c | 0.3745 | 0.2354 | 0.55 | 0.9057 |
| poolprior_n_c | 0.2045 | 0.1266 | 0.2967 | 0.9057 |
| poolprior_h_c | 0.2343 | 0.1256 | 0.3462 | 0.9032 |
| poolprior_np_rank | 0.0005 | 0.0 | 0.001 | 0.044 |
| poolprior_np_z | 0.1031 | 0.0346 | 0.1454 | 0.1821 |
| poolprior_np_gap | 0.1031 | 0.0346 | 0.1454 | 0.1821 |

Rank 1 against S5: both right 0.0297, only `poolprior_np` 0.0049, only S5 0.7646, neither 0.2008; `poolprior_np` right where S5 is wrong (answer listed): 0.0258.
In S5's 194 near misses `poolprior_np` scores the answer above S5's first guess 0.6289, below 0.3711, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 148 | 0.0969 | 0.8658 | 0.7723 | 0.0385 |
| NP-likeness > 2 | 170 | 0.137 | 0.7169 | 0.4217 | 0.0635 |
| single spectrum | 216 | 0.1045 | 0.8137 | 0.5968 | 0.0213 |
| np slice | 171 | 0.1143 | 0.8483 | 0.5446 | 0.0513 |

## t1 class2, would-be A (n = 894, answer in S4's first 100 for 0.972)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8404 | 0.7696 | 0.9251 | 0.8728 |
| s4 | 0.7426 | 0.6219 | 0.9049 |  |
| contrastive | 0.6072 | 0.4776 | 0.7875 | 0.6489 |
| poolprior_in_coconut | 0.5981 | 0.4787 | 0.7371 | 0.7166 |
| poolprior_in_taxonomy | 0.6541 | 0.5324 | 0.8166 | 0.7349 |
| poolprior_in_pathway | 0.7118 | 0.5783 | 0.8937 | 0.7661 |
| poolprior_in_pubchemlite | 0.7594 | 0.6588 | 0.8837 | 0.8068 |
| poolprior_in_chebi | 0.7089 | 0.5951 | 0.8479 | 0.7784 |
| poolprior_in_norman | 0.7122 | 0.5895 | 0.8814 | 0.7796 |
| poolprior_chebi_id | 0.6501 | 0.5213 | 0.8289 | 0.7431 |
| poolprior_drugbank | 0.7406 | 0.613 | 0.9183 | 0.8106 |
| poolprior_hmdb | 0.7219 | 0.5951 | 0.8982 | 0.7826 |
| poolprior_kegg | 0.7189 | 0.5839 | 0.9038 | 0.7811 |
| poolprior_lipidmaps | 0.6925 | 0.5626 | 0.8602 | 0.7479 |
| poolprior_metabolights | 0.7 | 0.5615 | 0.8859 | 0.757 |
| poolprior_metabolomics_workbench | 0.6726 | 0.5492 | 0.8277 | 0.7473 |
| poolprior_lite_agrochem | 0.7195 | 0.5839 | 0.9016 | 0.7737 |
| poolprior_lite_biopathway | 0.7076 | 0.5705 | 0.8937 | 0.7663 |
| poolprior_lite_drugmedic | 0.712 | 0.5537 | 0.9172 | 0.8082 |
| poolprior_lite_food | 0.7056 | 0.5694 | 0.8937 | 0.7666 |
| poolprior_lite_pharmaco | 0.6592 | 0.5067 | 0.8736 | 0.7549 |
| poolprior_lite_safety | 0.5753 | 0.4027 | 0.8098 | 0.7089 |
| poolprior_lite_toxicity | 0.5964 | 0.4508 | 0.8043 | 0.7022 |
| poolprior_lite_knownuse | 0.6593 | 0.5 | 0.8915 | 0.7506 |
| poolprior_lite_disorder | 0.723 | 0.5861 | 0.9116 | 0.8008 |
| poolprior_lite_identification | 0.7291 | 0.5984 | 0.9049 | 0.7767 |
| poolprior_lite_normansle | 0.7035 | 0.5817 | 0.8736 | 0.776 |
| poolprior_taxa_plant | 0.5446 | 0.4094 | 0.7204 | 0.6522 |
| poolprior_taxa_animal | 0.6379 | 0.4911 | 0.8289 | 0.7182 |
| poolprior_taxa_fungi | 0.5949 | 0.4485 | 0.7864 | 0.6789 |
| poolprior_taxa_bacteria | 0.6206 | 0.4631 | 0.8345 | 0.701 |
| poolprior_taxa_other | 0.6712 | 0.5302 | 0.8725 | 0.736 |
| poolprior_taxa_src | 0.5502 | 0.4027 | 0.7517 | 0.6647 |
| poolprior_np | 0.0994 | 0.0336 | 0.1409 | 0.1668 |
| poolprior_sa | 0.0277 | 0.0056 | 0.0302 | 0.0787 |
| poolprior_heavy | 0.2978 | 0.2036 | 0.415 | 0.7839 |
| poolprior_rings | 0.0849 | 0.0336 | 0.1298 | 0.2628 |
| poolprior_arom_rings | 0.1282 | 0.0828 | 0.1801 | 0.3513 |
| poolprior_fsp3 | 0.0734 | 0.0313 | 0.1007 | 0.2126 |
| poolprior_stereo | 0.1078 | 0.0369 | 0.1577 | 0.1892 |
| poolprior_hbd | 0.1213 | 0.066 | 0.17 | 0.2142 |
| poolprior_hba | 0.2125 | 0.1085 | 0.3412 | 0.4735 |
| poolprior_halogen | 0.2273 | 0.1197 | 0.3624 | 0.7839 |
| poolprior_has_f | 0.2858 | 0.1767 | 0.4239 | 0.7839 |
| poolprior_has_s | 0.393 | 0.2707 | 0.5492 | 0.7839 |
| poolprior_has_p | 0.5613 | 0.3937 | 0.7864 | 0.7839 |
| poolprior_n_atoms | 0.2423 | 0.1544 | 0.3501 | 0.7839 |
| poolprior_sugar | 0.6443 | 0.5022 | 0.8423 | 0.7274 |
| poolprior_rdbe | 0.247 | 0.1622 | 0.3624 | 0.7825 |
| poolprior_o_c | 0.3276 | 0.17 | 0.5358 | 0.7839 |
| poolprior_n_c | 0.1865 | 0.1029 | 0.2886 | 0.7839 |
| poolprior_h_c | 0.2115 | 0.0984 | 0.3289 | 0.7839 |
| poolprior_np_rank | 0.0002 | 0.0 | 0.0 | 0.0394 |
| poolprior_np_z | 0.0994 | 0.0336 | 0.1409 | 0.1668 |
| poolprior_np_gap | 0.0994 | 0.0336 | 0.1409 | 0.1668 |

Rank 1 against S5: both right 0.0302, only `poolprior_np` 0.0034, only S5 0.7394, neither 0.2271; `poolprior_np` right where S5 is wrong (answer listed): 0.0166.
In S5's 181 near misses `poolprior_np` scores the answer above S5's first guess 0.6298, below 0.3702, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 47 | 0.0453 | 0.4864 | 0.6165 | 0.0333 |
| NP-likeness > 2 | 173 | 0.1281 | 0.7043 | 0.3879 | 0.0323 |
| single spectrum | 218 | 0.092 | 0.7921 | 0.5563 | 0.0 |
| np slice | 171 | 0.1139 | 0.9235 | 0.5416 | 0.0588 |

## t1 class2, would-be B (n = 242, answer in S4's first 100 for 0.9504)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6986 | 0.5868 | 0.8347 | 0.7832 |
| s4 | 0.6502 | 0.5207 | 0.8058 |  |
| contrastive | 0.6982 | 0.5909 | 0.8182 | 0.781 |
| poolprior_in_coconut | 0.1307 | 0.0165 | 0.219 | 0.4026 |
| poolprior_in_taxonomy | 0.3341 | 0.1446 | 0.6033 | 0.5698 |
| poolprior_in_pathway | 0.6117 | 0.4628 | 0.8017 | 0.7174 |
| poolprior_in_pubchemlite | 0.195 | 0.0248 | 0.3884 | 0.5057 |
| poolprior_in_chebi | 0.2664 | 0.0702 | 0.5455 | 0.5379 |
| poolprior_in_norman | 0.4295 | 0.219 | 0.7273 | 0.6394 |
| poolprior_chebi_id | 0.2887 | 0.0909 | 0.5744 | 0.5492 |
| poolprior_drugbank | 0.539 | 0.3471 | 0.7934 | 0.6914 |
| poolprior_hmdb | 0.4599 | 0.2479 | 0.7479 | 0.6463 |
| poolprior_kegg | 0.5267 | 0.3306 | 0.7851 | 0.692 |
| poolprior_lipidmaps | 0.5888 | 0.4421 | 0.7769 | 0.7106 |
| poolprior_metabolights | 0.6168 | 0.4669 | 0.8017 | 0.7306 |
| poolprior_metabolomics_workbench | 0.3623 | 0.1736 | 0.6322 | 0.5826 |
| poolprior_lite_agrochem | 0.6329 | 0.4876 | 0.8058 | 0.7404 |
| poolprior_lite_biopathway | 0.5993 | 0.4421 | 0.7975 | 0.715 |
| poolprior_lite_drugmedic | 0.5225 | 0.3347 | 0.781 | 0.6925 |
| poolprior_lite_food | 0.6097 | 0.4587 | 0.7934 | 0.7239 |
| poolprior_lite_pharmaco | 0.4532 | 0.2438 | 0.7438 | 0.6558 |
| poolprior_lite_safety | 0.3797 | 0.1612 | 0.6777 | 0.6367 |
| poolprior_lite_toxicity | 0.3828 | 0.186 | 0.6612 | 0.6143 |
| poolprior_lite_knownuse | 0.4805 | 0.2727 | 0.7769 | 0.6789 |
| poolprior_lite_disorder | 0.5067 | 0.3017 | 0.781 | 0.6836 |
| poolprior_lite_identification | 0.637 | 0.5 | 0.8017 | 0.7402 |
| poolprior_lite_normansle | 0.3948 | 0.1736 | 0.7066 | 0.6282 |
| poolprior_taxa_plant | 0.4633 | 0.3017 | 0.6818 | 0.6477 |
| poolprior_taxa_animal | 0.4514 | 0.2479 | 0.719 | 0.6393 |
| poolprior_taxa_fungi | 0.5325 | 0.3678 | 0.7562 | 0.6904 |
| poolprior_taxa_bacteria | 0.5524 | 0.376 | 0.781 | 0.6865 |
| poolprior_taxa_other | 0.6124 | 0.4669 | 0.7893 | 0.723 |
| poolprior_taxa_src | 0.3355 | 0.1446 | 0.6033 | 0.5709 |
| poolprior_np | 0.0789 | 0.0165 | 0.1116 | 0.1953 |
| poolprior_sa | 0.0161 | 0.0 | 0.0041 | 0.0997 |
| poolprior_heavy | 0.1394 | 0.0702 | 0.2107 | 0.743 |
| poolprior_rings | 0.0479 | 0.0165 | 0.0826 | 0.2248 |
| poolprior_arom_rings | 0.0556 | 0.0248 | 0.0744 | 0.369 |
| poolprior_fsp3 | 0.0542 | 0.0165 | 0.0744 | 0.1961 |
| poolprior_stereo | 0.1073 | 0.0289 | 0.157 | 0.2057 |
| poolprior_hbd | 0.1027 | 0.0455 | 0.1446 | 0.2329 |
| poolprior_hba | 0.1193 | 0.0537 | 0.1942 | 0.3724 |
| poolprior_halogen | 0.143 | 0.062 | 0.2107 | 0.743 |
| poolprior_has_f | 0.2381 | 0.1612 | 0.3058 | 0.743 |
| poolprior_has_s | 0.2329 | 0.1157 | 0.3719 | 0.743 |
| poolprior_has_p | 0.3871 | 0.2107 | 0.6116 | 0.743 |
| poolprior_n_atoms | 0.1208 | 0.0537 | 0.1777 | 0.743 |
| poolprior_sugar | 0.4955 | 0.343 | 0.6777 | 0.6285 |
| poolprior_rdbe | 0.1046 | 0.0455 | 0.157 | 0.7421 |
| poolprior_o_c | 0.1986 | 0.0909 | 0.314 | 0.743 |
| poolprior_n_c | 0.0794 | 0.0289 | 0.1322 | 0.743 |
| poolprior_h_c | 0.1144 | 0.0372 | 0.1777 | 0.743 |
| poolprior_np_rank | 0.0 | 0.0 | 0.0 | 0.0584 |
| poolprior_np_z | 0.0789 | 0.0165 | 0.1116 | 0.1953 |
| poolprior_np_gap | 0.0789 | 0.0165 | 0.1116 | 0.1953 |

Rank 1 against S5: both right 0.0124, only `poolprior_np` 0.0041, only S5 0.5744, neither 0.4091; `poolprior_np` right where S5 is wrong (answer listed): 0.0114.
In S5's 88 near misses `poolprior_np` scores the answer above S5's first guess 0.4773, below 0.5227, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 160 | 0.0894 | 0.6833 | 0.7242 | 0.0167 |
| NP-likeness > 2 | 23 | 0.0745 | 0.5139 | 0.5866 | 0.0 |
| single spectrum | 75 | 0.0624 | 0.5397 | 0.5367 | 0.0 |

## t1 regrouped would-be B (class2) (n = 232, answer in S4's first 100 for 0.9009)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.1863 | 0.069 | 0.2931 | 0.3306 |
| s4 | 0.1572 | 0.0431 | 0.2543 |  |
| contrastive | 0.1575 | 0.0431 | 0.2845 | 0.2815 |
| poolprior_in_coconut | 0.0631 | 0.0043 | 0.0733 | 0.2217 |
| poolprior_in_taxonomy | 0.1178 | 0.0259 | 0.194 | 0.2766 |
| poolprior_in_pathway | 0.1545 | 0.0431 | 0.25 | 0.2894 |
| poolprior_in_pubchemlite | 0.0897 | 0.0086 | 0.1422 | 0.2619 |
| poolprior_in_chebi | 0.108 | 0.0216 | 0.1595 | 0.2652 |
| poolprior_in_norman | 0.141 | 0.0345 | 0.2371 | 0.2812 |
| poolprior_chebi_id | 0.1117 | 0.0216 | 0.1681 | 0.2682 |
| poolprior_drugbank | 0.1488 | 0.0345 | 0.2414 | 0.2846 |
| poolprior_hmdb | 0.137 | 0.0302 | 0.2328 | 0.279 |
| poolprior_kegg | 0.1497 | 0.0388 | 0.2284 | 0.2881 |
| poolprior_lipidmaps | 0.1499 | 0.0388 | 0.2414 | 0.2889 |
| poolprior_metabolights | 0.1538 | 0.0388 | 0.2543 | 0.2913 |
| poolprior_metabolomics_workbench | 0.1234 | 0.0216 | 0.2069 | 0.2754 |
| poolprior_lite_agrochem | 0.157 | 0.0431 | 0.2543 | 0.2913 |
| poolprior_lite_biopathway | 0.153 | 0.0431 | 0.2414 | 0.2894 |
| poolprior_lite_drugmedic | 0.1462 | 0.0345 | 0.2241 | 0.2824 |
| poolprior_lite_food | 0.1518 | 0.0388 | 0.2543 | 0.2888 |
| poolprior_lite_pharmaco | 0.135 | 0.0302 | 0.2155 | 0.2824 |
| poolprior_lite_safety | 0.1288 | 0.0216 | 0.2155 | 0.2821 |
| poolprior_lite_toxicity | 0.1244 | 0.0216 | 0.194 | 0.2746 |
| poolprior_lite_knownuse | 0.14 | 0.0302 | 0.2155 | 0.2848 |
| poolprior_lite_disorder | 0.1464 | 0.0388 | 0.2284 | 0.2836 |
| poolprior_lite_identification | 0.1567 | 0.0431 | 0.2543 | 0.2913 |
| poolprior_lite_normansle | 0.13 | 0.0259 | 0.2328 | 0.2794 |
| poolprior_taxa_plant | 0.1382 | 0.0345 | 0.2112 | 0.289 |
| poolprior_taxa_animal | 0.1347 | 0.0345 | 0.2198 | 0.2805 |
| poolprior_taxa_fungi | 0.1427 | 0.0302 | 0.2457 | 0.2901 |
| poolprior_taxa_bacteria | 0.1449 | 0.0302 | 0.2457 | 0.2888 |
| poolprior_taxa_other | 0.1557 | 0.0431 | 0.25 | 0.2907 |
| poolprior_taxa_src | 0.118 | 0.0259 | 0.194 | 0.2767 |
| poolprior_np | 0.0726 | 0.0129 | 0.1078 | 0.189 |
| poolprior_sa | 0.015 | 0.0 | 0.0 | 0.0911 |
| poolprior_heavy | 0.0318 | 0.0043 | 0.0431 | 0.2913 |
| poolprior_rings | 0.0164 | 0.0 | 0.0216 | 0.142 |
| poolprior_arom_rings | 0.018 | 0.0043 | 0.0216 | 0.1981 |
| poolprior_fsp3 | 0.0321 | 0.0086 | 0.0388 | 0.1329 |
| poolprior_stereo | 0.077 | 0.0129 | 0.0991 | 0.1615 |
| poolprior_hbd | 0.0736 | 0.0302 | 0.0862 | 0.1729 |
| poolprior_hba | 0.0593 | 0.0172 | 0.0905 | 0.2113 |
| poolprior_halogen | 0.0362 | 0.0043 | 0.0431 | 0.2913 |
| poolprior_has_f | 0.0617 | 0.0086 | 0.1078 | 0.2913 |
| poolprior_has_s | 0.0543 | 0.0086 | 0.0776 | 0.2913 |
| poolprior_has_p | 0.1058 | 0.0259 | 0.1595 | 0.2913 |
| poolprior_n_atoms | 0.0296 | 0.0043 | 0.0345 | 0.2913 |
| poolprior_sugar | 0.1374 | 0.0302 | 0.2328 | 0.2744 |
| poolprior_rdbe | 0.0212 | 0.0 | 0.0388 | 0.2913 |
| poolprior_o_c | 0.0646 | 0.0086 | 0.0776 | 0.2913 |
| poolprior_n_c | 0.022 | 0.0043 | 0.0302 | 0.2913 |
| poolprior_h_c | 0.0376 | 0.0043 | 0.0345 | 0.2913 |
| poolprior_np_rank | 0.0 | 0.0 | 0.0 | 0.0522 |
| poolprior_np_z | 0.0726 | 0.0129 | 0.1078 | 0.189 |
| poolprior_np_gap | 0.0726 | 0.0129 | 0.1078 | 0.189 |

Rank 1 against S5: both right 0.0, only `poolprior_np` 0.0129, only S5 0.069, neither 0.9181; `poolprior_np` right where S5 is wrong (answer listed): 0.0155.
In S5's 193 near misses `poolprior_np` scores the answer above S5's first guess 0.5959, below 0.4041, tie 0.0, missing 0.0.

## t1 class2, would-be A+B (n = 1136, answer in S4's first 100 for 0.9674) (secondary: the two would-be groups pooled)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.8102 | 0.7306 | 0.9058 | 0.8541 |
| s4 | 0.7229 | 0.6004 | 0.8838 |  |
| contrastive | 0.6266 | 0.5018 | 0.794 | 0.6765 |
| poolprior_in_coconut | 0.4985 | 0.3803 | 0.6268 | 0.6509 |
| poolprior_in_taxonomy | 0.5859 | 0.4498 | 0.7711 | 0.7003 |
| poolprior_in_pathway | 0.6904 | 0.5537 | 0.8741 | 0.7559 |
| poolprior_in_pubchemlite | 0.6392 | 0.5238 | 0.7782 | 0.7437 |
| poolprior_in_chebi | 0.6146 | 0.4833 | 0.7835 | 0.7281 |
| poolprior_in_norman | 0.652 | 0.5106 | 0.8486 | 0.7502 |
| poolprior_chebi_id | 0.5731 | 0.4296 | 0.7746 | 0.7025 |
| poolprior_drugbank | 0.6977 | 0.5563 | 0.8917 | 0.7857 |
| poolprior_hmdb | 0.6661 | 0.5211 | 0.8662 | 0.754 |
| poolprior_kegg | 0.6779 | 0.5299 | 0.8785 | 0.7625 |
| poolprior_lipidmaps | 0.6704 | 0.537 | 0.8424 | 0.7401 |
| poolprior_metabolights | 0.6823 | 0.5414 | 0.868 | 0.7514 |
| poolprior_metabolomics_workbench | 0.6065 | 0.4692 | 0.7861 | 0.7128 |
| poolprior_lite_agrochem | 0.7011 | 0.5634 | 0.8812 | 0.7667 |
| poolprior_lite_biopathway | 0.6845 | 0.5431 | 0.8732 | 0.7556 |
| poolprior_lite_drugmedic | 0.6717 | 0.507 | 0.8882 | 0.784 |
| poolprior_lite_food | 0.6852 | 0.5458 | 0.8724 | 0.7576 |
| poolprior_lite_pharmaco | 0.6154 | 0.4507 | 0.846 | 0.7341 |
| poolprior_lite_safety | 0.5336 | 0.3512 | 0.7817 | 0.6938 |
| poolprior_lite_toxicity | 0.5509 | 0.3944 | 0.7738 | 0.6838 |
| poolprior_lite_knownuse | 0.6212 | 0.4516 | 0.8671 | 0.7356 |
| poolprior_lite_disorder | 0.6769 | 0.5255 | 0.8838 | 0.7763 |
| poolprior_lite_identification | 0.7094 | 0.5775 | 0.8829 | 0.769 |
| poolprior_lite_normansle | 0.6377 | 0.4947 | 0.838 | 0.745 |
| poolprior_taxa_plant | 0.5273 | 0.3864 | 0.7121 | 0.6512 |
| poolprior_taxa_animal | 0.5982 | 0.4393 | 0.8055 | 0.7017 |
| poolprior_taxa_fungi | 0.5816 | 0.4313 | 0.7799 | 0.6813 |
| poolprior_taxa_bacteria | 0.6061 | 0.4445 | 0.8231 | 0.698 |
| poolprior_taxa_other | 0.6587 | 0.5167 | 0.8548 | 0.7333 |
| poolprior_taxa_src | 0.5044 | 0.3477 | 0.7201 | 0.6451 |
| poolprior_np | 0.095 | 0.0299 | 0.1347 | 0.1728 |
| poolprior_sa | 0.0252 | 0.0044 | 0.0246 | 0.0831 |
| poolprior_heavy | 0.264 | 0.1752 | 0.3715 | 0.7753 |
| poolprior_rings | 0.077 | 0.0299 | 0.1197 | 0.2548 |
| poolprior_arom_rings | 0.1127 | 0.0704 | 0.1576 | 0.355 |
| poolprior_fsp3 | 0.0693 | 0.0282 | 0.0951 | 0.2091 |
| poolprior_stereo | 0.1077 | 0.0352 | 0.1576 | 0.1926 |
| poolprior_hbd | 0.1174 | 0.0616 | 0.1646 | 0.2181 |
| poolprior_hba | 0.1927 | 0.0968 | 0.3099 | 0.4523 |
| poolprior_halogen | 0.2094 | 0.1074 | 0.3301 | 0.7753 |
| poolprior_has_f | 0.2756 | 0.1734 | 0.3988 | 0.7753 |
| poolprior_has_s | 0.3589 | 0.2377 | 0.5114 | 0.7753 |
| poolprior_has_p | 0.5242 | 0.3548 | 0.7491 | 0.7753 |
| poolprior_n_atoms | 0.2164 | 0.1329 | 0.3134 | 0.7753 |
| poolprior_sugar | 0.6126 | 0.4683 | 0.8072 | 0.7067 |
| poolprior_rdbe | 0.2167 | 0.1373 | 0.3187 | 0.774 |
| poolprior_o_c | 0.3001 | 0.1532 | 0.4886 | 0.7753 |
| poolprior_n_c | 0.1637 | 0.0871 | 0.2553 | 0.7753 |
| poolprior_h_c | 0.1908 | 0.0854 | 0.2967 | 0.7753 |
| poolprior_np_rank | 0.0001 | 0.0 | 0.0 | 0.0434 |
| poolprior_np_z | 0.095 | 0.0299 | 0.1347 | 0.1728 |
| poolprior_np_gap | 0.095 | 0.0299 | 0.1347 | 0.1728 |

Rank 1 against S5: both right 0.0264, only `poolprior_np` 0.0035, only S5 0.7042, neither 0.2658; `poolprior_np` right where S5 is wrong (answer listed): 0.0149.
In S5's 269 near misses `poolprior_np` scores the answer above S5's first guess 0.5799, below 0.4201, tie 0.0, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 207 | 0.0794 | 0.6386 | 0.6997 | 0.0222 |
| NP-likeness > 2 | 196 | 0.1218 | 0.682 | 0.4112 | 0.0274 |
| single spectrum | 293 | 0.0844 | 0.7275 | 0.5513 | 0.0 |
| np slice | 171 | 0.1139 | 0.9235 | 0.5416 | 0.0588 |

## t1 class2, all (n = 2146, answer in S4's first 100 for 0.9101) (secondary: includes would-be 3; not a test-like class-2 reading)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6146 | 0.5144 | 0.7386 | 0.7033 |
| s4 | 0.5715 | 0.4422 | 0.7414 |  |
| contrastive | 0.5316 | 0.4035 | 0.7004 | 0.6184 |
| poolprior_in_coconut | 0.301 | 0.2083 | 0.3849 | 0.4543 |
| poolprior_in_taxonomy | 0.3848 | 0.2642 | 0.5312 | 0.5168 |
| poolprior_in_pathway | 0.5389 | 0.3979 | 0.7288 | 0.6427 |
| poolprior_in_pubchemlite | 0.4282 | 0.3062 | 0.5727 | 0.5722 |
| poolprior_in_chebi | 0.411 | 0.2829 | 0.5564 | 0.5527 |
| poolprior_in_norman | 0.4875 | 0.3388 | 0.6901 | 0.6172 |
| poolprior_chebi_id | 0.3921 | 0.2558 | 0.5587 | 0.5395 |
| poolprior_drugbank | 0.5418 | 0.3947 | 0.7418 | 0.661 |
| poolprior_hmdb | 0.4902 | 0.3448 | 0.6855 | 0.6078 |
| poolprior_kegg | 0.5225 | 0.3737 | 0.7255 | 0.6389 |
| poolprior_lipidmaps | 0.496 | 0.363 | 0.6626 | 0.6046 |
| poolprior_metabolights | 0.5369 | 0.3952 | 0.7269 | 0.638 |
| poolprior_metabolomics_workbench | 0.4015 | 0.2777 | 0.5508 | 0.5348 |
| poolprior_lite_agrochem | 0.5576 | 0.4194 | 0.7395 | 0.6577 |
| poolprior_lite_biopathway | 0.5335 | 0.3896 | 0.7265 | 0.6411 |
| poolprior_lite_drugmedic | 0.524 | 0.3635 | 0.7377 | 0.6557 |
| poolprior_lite_food | 0.5314 | 0.39 | 0.7195 | 0.6354 |
| poolprior_lite_pharmaco | 0.4628 | 0.3043 | 0.6831 | 0.6004 |
| poolprior_lite_safety | 0.4313 | 0.2623 | 0.6608 | 0.5919 |
| poolprior_lite_toxicity | 0.4296 | 0.2712 | 0.6514 | 0.5842 |
| poolprior_lite_knownuse | 0.4842 | 0.3197 | 0.7181 | 0.6208 |
| poolprior_lite_disorder | 0.5287 | 0.3784 | 0.7344 | 0.6554 |
| poolprior_lite_identification | 0.562 | 0.4264 | 0.74 | 0.6594 |
| poolprior_lite_normansle | 0.473 | 0.3225 | 0.6747 | 0.6103 |
| poolprior_taxa_plant | 0.3838 | 0.2512 | 0.5401 | 0.5147 |
| poolprior_taxa_animal | 0.4394 | 0.294 | 0.6202 | 0.5633 |
| poolprior_taxa_fungi | 0.4399 | 0.2992 | 0.6137 | 0.5557 |
| poolprior_taxa_bacteria | 0.4661 | 0.3085 | 0.6743 | 0.5845 |
| poolprior_taxa_other | 0.5066 | 0.3635 | 0.6994 | 0.6121 |
| poolprior_taxa_src | 0.3426 | 0.2106 | 0.5047 | 0.4864 |
| poolprior_np | 0.0704 | 0.0182 | 0.1021 | 0.1479 |
| poolprior_sa | 0.0163 | 0.0023 | 0.0154 | 0.0825 |
| poolprior_heavy | 0.1747 | 0.1072 | 0.2498 | 0.6641 |
| poolprior_rings | 0.049 | 0.0163 | 0.0736 | 0.2058 |
| poolprior_arom_rings | 0.072 | 0.0424 | 0.103 | 0.2724 |
| poolprior_fsp3 | 0.0489 | 0.0163 | 0.0652 | 0.1769 |
| poolprior_stereo | 0.0937 | 0.0275 | 0.1375 | 0.1845 |
| poolprior_hbd | 0.0929 | 0.0461 | 0.1295 | 0.2079 |
| poolprior_hba | 0.141 | 0.0624 | 0.219 | 0.4481 |
| poolprior_halogen | 0.1583 | 0.0708 | 0.2479 | 0.6641 |
| poolprior_has_f | 0.2004 | 0.109 | 0.2982 | 0.6641 |
| poolprior_has_s | 0.2515 | 0.1486 | 0.3607 | 0.6641 |
| poolprior_has_p | 0.3634 | 0.2158 | 0.541 | 0.6641 |
| poolprior_n_atoms | 0.1362 | 0.0811 | 0.1938 | 0.6641 |
| poolprior_sugar | 0.4748 | 0.3374 | 0.6496 | 0.5969 |
| poolprior_rdbe | 0.1357 | 0.0811 | 0.1999 | 0.6626 |
| poolprior_o_c | 0.2116 | 0.0965 | 0.343 | 0.6641 |
| poolprior_n_c | 0.1041 | 0.0531 | 0.158 | 0.6641 |
| poolprior_h_c | 0.1203 | 0.0513 | 0.1836 | 0.6641 |
| poolprior_np_rank | 0.0002 | 0.0 | 0.0 | 0.0515 |
| poolprior_np_z | 0.0704 | 0.0182 | 0.1021 | 0.1479 |
| poolprior_np_gap | 0.0704 | 0.0182 | 0.1021 | 0.1479 |

Rank 1 against S5: both right 0.0158, only `poolprior_np` 0.0023, only S5 0.4986, neither 0.4832; `poolprior_np` right where S5 is wrong (answer listed): 0.0059.
In S5's 849 near misses `poolprior_np` scores the answer above S5's first guess 0.4311, below 0.5677, tie 0.0012, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1217 | 0.0489 | 0.4362 | 0.4715 | 0.0045 |
| NP-likeness > 2 | 603 | 0.0662 | 0.4286 | 0.3736 | 0.0055 |
| single spectrum | 1105 | 0.0547 | 0.4773 | 0.4495 | 0.0019 |
| np slice | 171 | 0.1139 | 0.9235 | 0.5416 | 0.0588 |

## t1 class1, all (n = 2146, answer in S4's first 100 for 0.9143) (secondary: includes the molecules without a reference spectrum)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.6231 | 0.5261 | 0.7451 | 0.7079 |
| s4 | 0.632 | 0.5354 | 0.7563 |  |
| contrastive | 0.5346 | 0.4063 | 0.7036 | 0.6189 |
| poolprior_in_coconut | 0.3343 | 0.2586 | 0.4003 | 0.4922 |
| poolprior_in_taxonomy | 0.4167 | 0.3103 | 0.5433 | 0.5494 |
| poolprior_in_pathway | 0.5832 | 0.4609 | 0.7437 | 0.6829 |
| poolprior_in_pubchemlite | 0.4618 | 0.3593 | 0.5797 | 0.6062 |
| poolprior_in_chebi | 0.4413 | 0.3281 | 0.5718 | 0.5832 |
| poolprior_in_norman | 0.5128 | 0.3728 | 0.7046 | 0.6431 |
| poolprior_chebi_id | 0.4197 | 0.295 | 0.5764 | 0.5691 |
| poolprior_drugbank | 0.5741 | 0.4394 | 0.7572 | 0.6927 |
| poolprior_hmdb | 0.5211 | 0.3877 | 0.699 | 0.6378 |
| poolprior_kegg | 0.5552 | 0.4189 | 0.7418 | 0.6707 |
| poolprior_lipidmaps | 0.5441 | 0.4362 | 0.6771 | 0.6496 |
| poolprior_metabolights | 0.5814 | 0.4576 | 0.7437 | 0.6783 |
| poolprior_metabolomics_workbench | 0.4315 | 0.3211 | 0.5624 | 0.5654 |
| poolprior_lite_agrochem | 0.6145 | 0.5042 | 0.7554 | 0.7124 |
| poolprior_lite_biopathway | 0.5776 | 0.4525 | 0.7423 | 0.6807 |
| poolprior_lite_drugmedic | 0.5437 | 0.3872 | 0.7512 | 0.6748 |
| poolprior_lite_food | 0.5743 | 0.4525 | 0.7344 | 0.6731 |
| poolprior_lite_pharmaco | 0.4807 | 0.3239 | 0.6985 | 0.6172 |
| poolprior_lite_safety | 0.4472 | 0.2768 | 0.6785 | 0.6093 |
| poolprior_lite_toxicity | 0.4472 | 0.2912 | 0.6678 | 0.6038 |
| poolprior_lite_knownuse | 0.5084 | 0.3462 | 0.7339 | 0.6446 |
| poolprior_lite_disorder | 0.5546 | 0.4105 | 0.7502 | 0.6806 |
| poolprior_lite_identification | 0.615 | 0.5033 | 0.7558 | 0.7087 |
| poolprior_lite_normansle | 0.4984 | 0.3569 | 0.6897 | 0.6367 |
| poolprior_taxa_plant | 0.4054 | 0.2787 | 0.5541 | 0.5331 |
| poolprior_taxa_animal | 0.4587 | 0.3169 | 0.6328 | 0.5808 |
| poolprior_taxa_fungi | 0.4692 | 0.3383 | 0.63 | 0.5827 |
| poolprior_taxa_bacteria | 0.4986 | 0.3518 | 0.6938 | 0.6134 |
| poolprior_taxa_other | 0.5452 | 0.4175 | 0.7167 | 0.646 |
| poolprior_taxa_src | 0.3591 | 0.2297 | 0.5158 | 0.5028 |
| poolprior_np | 0.0711 | 0.0186 | 0.1025 | 0.1502 |
| poolprior_sa | 0.0166 | 0.0023 | 0.0158 | 0.0845 |
| poolprior_heavy | 0.2041 | 0.1486 | 0.2614 | 0.7211 |
| poolprior_rings | 0.0515 | 0.0182 | 0.0755 | 0.2129 |
| poolprior_arom_rings | 0.0798 | 0.0531 | 0.1062 | 0.2916 |
| poolprior_fsp3 | 0.0497 | 0.0163 | 0.0676 | 0.1805 |
| poolprior_stereo | 0.0949 | 0.0275 | 0.1407 | 0.1882 |
| poolprior_hbd | 0.0956 | 0.0494 | 0.1323 | 0.2128 |
| poolprior_hba | 0.1579 | 0.0843 | 0.2288 | 0.4821 |
| poolprior_halogen | 0.1798 | 0.0979 | 0.2591 | 0.7211 |
| poolprior_has_f | 0.2252 | 0.1417 | 0.3094 | 0.7211 |
| poolprior_has_s | 0.2804 | 0.1869 | 0.376 | 0.7211 |
| poolprior_has_p | 0.4116 | 0.2833 | 0.5578 | 0.7211 |
| poolprior_n_atoms | 0.1572 | 0.1076 | 0.2036 | 0.7211 |
| poolprior_sugar | 0.5245 | 0.411 | 0.6664 | 0.6486 |
| poolprior_rdbe | 0.1587 | 0.1109 | 0.2111 | 0.7192 |
| poolprior_o_c | 0.2384 | 0.13 | 0.3574 | 0.7211 |
| poolprior_n_c | 0.1186 | 0.0685 | 0.1705 | 0.7211 |
| poolprior_h_c | 0.1349 | 0.0666 | 0.199 | 0.7199 |
| poolprior_np_rank | 0.0004 | 0.0 | 0.0005 | 0.0534 |
| poolprior_np_z | 0.0711 | 0.0186 | 0.1025 | 0.1502 |
| poolprior_np_gap | 0.0711 | 0.0186 | 0.1025 | 0.1502 |

Rank 1 against S5: both right 0.0158, only `poolprior_np` 0.0028, only S5 0.5103, neither 0.4711; `poolprior_np` right where S5 is wrong (answer listed): 0.0072.
In S5's 833 near misses `poolprior_np` scores the answer above S5's first guess 0.4346, below 0.5642, tie 0.0012, missing 0.0.

| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |
|---|---|---|---|---|---|
| undocumented answer (pop 0) | 1217 | 0.0489 | 0.4572 | 0.4715 | 0.0031 |
| NP-likeness > 2 | 603 | 0.0662 | 0.4252 | 0.3736 | 0.0108 |
| single spectrum | 1105 | 0.0548 | 0.4769 | 0.4495 | 0.0038 |
| np slice | 171 | 0.1143 | 0.8483 | 0.5446 | 0.0513 |

## t2 class2, all (n = 3172, answer in S4's first 100 for 0.9656) (secondary: tier 2: all would-be A, its own training tier for S5)

| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |
|---|---|---|---|---|
| s5 | 0.7462 | 0.6475 | 0.8711 | 0.7774 |
| s4 | 0.6069 | 0.4723 | 0.7853 |  |
| contrastive | 0.5563 | 0.4278 | 0.7153 | 0.589 |
| poolprior_in_coconut | 0.6441 | 0.5192 | 0.8058 | 0.6757 |
| poolprior_in_taxonomy | 0.5304 | 0.3966 | 0.7068 | 0.5914 |
| poolprior_in_pathway | 0.5682 | 0.4196 | 0.7595 | 0.6173 |
| poolprior_in_pubchemlite | 0.4944 | 0.3796 | 0.6173 | 0.5682 |
| poolprior_in_chebi | 0.552 | 0.4228 | 0.7178 | 0.6171 |
| poolprior_in_norman | 0.5206 | 0.378 | 0.7081 | 0.5908 |
| poolprior_chebi_id | 0.5445 | 0.4102 | 0.7185 | 0.6116 |
| poolprior_drugbank | 0.5382 | 0.3774 | 0.7613 | 0.6147 |
| poolprior_hmdb | 0.5398 | 0.401 | 0.7169 | 0.6036 |
| poolprior_kegg | 0.543 | 0.3922 | 0.7342 | 0.6062 |
| poolprior_lipidmaps | 0.554 | 0.4142 | 0.7355 | 0.6001 |
| poolprior_metabolights | 0.5655 | 0.4215 | 0.75 | 0.6084 |
| poolprior_metabolomics_workbench | 0.5327 | 0.4023 | 0.7011 | 0.5941 |
| poolprior_lite_agrochem | 0.5923 | 0.4496 | 0.7825 | 0.6344 |
| poolprior_lite_biopathway | 0.5625 | 0.4124 | 0.7576 | 0.614 |
| poolprior_lite_drugmedic | 0.5164 | 0.3443 | 0.7563 | 0.601 |
| poolprior_lite_food | 0.5548 | 0.4083 | 0.7481 | 0.5999 |
| poolprior_lite_pharmaco | 0.5032 | 0.3531 | 0.6945 | 0.5794 |
| poolprior_lite_safety | 0.4418 | 0.2844 | 0.6466 | 0.5419 |
| poolprior_lite_toxicity | 0.441 | 0.2863 | 0.6409 | 0.5355 |
| poolprior_lite_knownuse | 0.4965 | 0.3285 | 0.7298 | 0.5826 |
| poolprior_lite_disorder | 0.5329 | 0.3695 | 0.7604 | 0.6087 |
| poolprior_lite_identification | 0.5927 | 0.4492 | 0.7809 | 0.6364 |
| poolprior_lite_normansle | 0.5121 | 0.3726 | 0.6926 | 0.5878 |
| poolprior_taxa_plant | 0.4431 | 0.3014 | 0.622 | 0.5137 |
| poolprior_taxa_animal | 0.4872 | 0.3386 | 0.6753 | 0.5556 |
| poolprior_taxa_fungi | 0.4885 | 0.3465 | 0.6642 | 0.5445 |
| poolprior_taxa_bacteria | 0.5006 | 0.3443 | 0.6958 | 0.559 |
| poolprior_taxa_other | 0.5377 | 0.3963 | 0.7185 | 0.5825 |
| poolprior_taxa_src | 0.4572 | 0.3156 | 0.6434 | 0.5347 |
| poolprior_np | 0.0571 | 0.0142 | 0.0892 | 0.1044 |
| poolprior_sa | 0.0233 | 0.0054 | 0.0353 | 0.0734 |
| poolprior_heavy | 0.2566 | 0.1608 | 0.3783 | 0.6425 |
| poolprior_rings | 0.0577 | 0.0211 | 0.0848 | 0.1833 |
| poolprior_arom_rings | 0.1482 | 0.0829 | 0.2241 | 0.3591 |
| poolprior_fsp3 | 0.0495 | 0.0192 | 0.0668 | 0.1341 |
| poolprior_stereo | 0.0702 | 0.0214 | 0.1009 | 0.1359 |
| poolprior_hbd | 0.094 | 0.0394 | 0.1365 | 0.1695 |
| poolprior_hba | 0.1471 | 0.0675 | 0.2371 | 0.3142 |
| poolprior_halogen | 0.1936 | 0.0999 | 0.3036 | 0.6425 |
| poolprior_has_f | 0.2073 | 0.1069 | 0.3241 | 0.6425 |
| poolprior_has_s | 0.3182 | 0.2134 | 0.4499 | 0.6425 |
| poolprior_has_p | 0.4514 | 0.2891 | 0.6652 | 0.6425 |
| poolprior_n_atoms | 0.2188 | 0.1302 | 0.3272 | 0.6425 |
| poolprior_sugar | 0.5079 | 0.3584 | 0.7096 | 0.579 |
| poolprior_rdbe | 0.219 | 0.1277 | 0.3386 | 0.6415 |
| poolprior_o_c | 0.2848 | 0.1419 | 0.465 | 0.6425 |
| poolprior_n_c | 0.1617 | 0.0772 | 0.2654 | 0.6425 |
| poolprior_h_c | 0.1872 | 0.0794 | 0.3055 | 0.6425 |
| poolprior_np_rank | 0.0023 | 0.0003 | 0.0028 | 0.0469 |
| poolprior_np_z | 0.0571 | 0.0142 | 0.0892 | 0.1044 |
| poolprior_np_gap | 0.0571 | 0.0142 | 0.0892 | 0.1044 |

Rank 1 against S5: both right 0.0104, only `poolprior_np` 0.0038, only S5 0.6371, neither 0.3487; `poolprior_np` right where S5 is wrong (answer listed): 0.0119.
In S5's 1009 near misses `poolprior_np` scores the answer above S5's first guess 0.4936, below 0.4926, tie 0.0139, missing 0.0.

