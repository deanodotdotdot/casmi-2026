# frag3's single-column decisions (rankers/frag3/decide.py on results/rankers/frag3/explore_t2.json)

Tier 2 class 2, S4's first 100. Columns: within-group AUC (deciding) | AUC against the first 5 rivals | hard pairs: prefers the answer / the rival | within-formula MRR.

frag2's shipped loss table reproduced by the whole-group fit: True; frag3's path with frag2's fragments and rules reproduces frag2's columns: {'explained': True, 'weighted': True, 'precision': True, 'cover_w': True}.

## (a) and (b), out of fold unless named

| column | AUC | AUC top 5 | hard pairs | within-formula MRR |
|---|---|---|---|---|
| frag2_loss_nb_oof | 0.6105 | 0.5737 | 0.344 / 0.239 | 0.2864 |
| frag3_loss_nb_oof | 0.6068 | 0.5759 | 0.347 / 0.236 | 0.2726 |
| frag2_loss_nb_insample | 0.6124 | 0.5765 | 0.350 / 0.233 | 0.2779 |
| frag3_loss_nb_insample | 0.6105 | 0.5777 | 0.348 / 0.236 | 0.2739 |
| frag3_loss_nb_whole_oof | 0.6105 | 0.5737 | 0.344 / 0.239 | 0.2864 |
| frag3_loss_nb_whole_oof | 0.6105 | 0.5737 | 0.344 / 0.239 | 0.2864 |
| frag3_lossall_nb_whole_oof | 0.6231 | 0.5781 | 0.393 / 0.269 | 0.2367 |
| frag3_pair_nb_oof | 0.5145 | 0.5152 | 0.139 / 0.128 | 0.3608 |
| frag3_pair_nb_whole_oof | 0.5358 | 0.5143 | 0.166 / 0.100 | 0.3803 |
| frag3_pair_nb_insample | 0.5219 | 0.5231 | 0.140 / 0.127 | 0.3619 |
| frag3_pair_loss | 0.5133 | 0.5124 | 0.081 / 0.093 | 0.4238 |

(a): frag3_loss_nb_oof AUC > frag2_loss_nb_oof AUC: **dropped**. (b): frag3_lossall_nb_whole_oof AUC > frag3_loss_nb_whole_oof AUC: **kept**.

## (c) the ring fragments (all)

| setting | weighted | precision | cover_w | mean | explained | ring_cover | 2 of 3 above frag2 |
|---|---|---|---|---|---|---|---|
| frag2 | 0.7756 | 0.7862 | 0.7578 | 0.7732 | 0.7621 | | |
| c_depth3 | 0.7745 | 0.7656 | 0.7681 | 0.7694 | 0.7484 | 0.5463 | no |
| c_rda (chosen) | 0.7842 | 0.7903 | 0.7709 | 0.7818 | 0.7702 | 0.5539 | yes |
| c_rda_depth3 | 0.7827 | 0.7859 | 0.7709 | 0.7798 | 0.7658 | 0.5539 | yes |
| c_all | 0.7837 | 0.7685 | 0.7709 | 0.7744 | 0.7560 | 0.5539 | yes |
| c_all_w1 | 0.7530 | 0.7685 | 0.7709 | 0.7641 | 0.7560 | 0.5539 | no |

Hard pairs of the chosen setting (prefers the answer / the rival): weighted 0.490 / 0.314, precision 0.566 / 0.321, cover_w 0.531 / 0.314; frag2: weighted 0.463 / 0.320, precision 0.544 / 0.324, cover_w 0.455 / 0.278.

Chosen c_rda: **kept**.

## (d) [M+NH4]+ ([M+NH4]+)

| setting | weighted | precision | cover_w | mean | explained | ring_cover | 2 of 3 above frag2 |
|---|---|---|---|---|---|---|---|
| frag2 | 0.7724 | 0.7895 | 0.7374 | 0.7664 | 0.7578 | | |
| d_mh | 0.7722 | 0.7897 | 0.7368 | 0.7662 | 0.7577 | 0.5804 | no |
| d_nh4carrier (chosen) | 0.7748 | 0.7929 | 0.7385 | 0.7687 | 0.7578 | 0.5843 | yes |
| d_mh_nh4carrier | 0.7744 | 0.7925 | 0.7357 | 0.7675 | 0.7575 | 0.5844 | yes |

Hard pairs of the chosen setting (prefers the answer / the rival): weighted 0.628 / 0.319, precision 0.702 / 0.271, cover_w 0.607 / 0.300; frag2: weighted 0.621 / 0.319, precision 0.693 / 0.278, cover_w 0.586 / 0.309.

Chosen d_nh4carrier: **kept**.

## (d) [M+Na]+ ([M+Na]+)

| setting | weighted | precision | cover_w | mean | explained | ring_cover | 2 of 3 above frag2 |
|---|---|---|---|---|---|---|---|
| frag2 | 0.7303 | 0.7437 | 0.7140 | 0.7293 | 0.7164 | | |
| na_metal (chosen) | 0.7312 | 0.7455 | 0.7168 | 0.7312 | 0.7194 | 0.5412 | yes |
| na_proton | 0.7188 | 0.7276 | 0.6981 | 0.7148 | 0.7045 | 0.5409 | no |

Hard pairs of the chosen setting (prefers the answer / the rival): weighted 0.534 / 0.269, precision 0.587 / 0.302, cover_w 0.489 / 0.276; frag2: weighted 0.540 / 0.276, precision 0.593 / 0.302, cover_w 0.490 / 0.284.

Chosen na_metal: **kept**.

## (d) [M+K]+ ([M+K]+)

| setting | weighted | precision | cover_w | mean | explained | ring_cover | 2 of 3 above frag2 |
|---|---|---|---|---|---|---|---|
| frag2 | 0.7487 | 0.7635 | 0.7107 | 0.7410 | 0.7366 | | |
| k_metal (chosen) | 0.7545 | 0.7655 | 0.7225 | 0.7475 | 0.7435 | 0.5647 | yes |
| k_proton | 0.7496 | 0.7523 | 0.7130 | 0.7383 | 0.7360 | 0.5622 | yes |

Hard pairs of the chosen setting (prefers the answer / the rival): weighted 0.575 / 0.315, precision 0.661 / 0.261, cover_w 0.575 / 0.245; frag2: weighted 0.607 / 0.295, precision 0.663 / 0.261, cover_w 0.579 / 0.259.

Chosen k_metal: **kept**.

