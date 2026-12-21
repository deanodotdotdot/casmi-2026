# Re-rank variants side by side (merge_rerank, merge_rerank_frag2, merge_rerank_analogue)

Code 27b0c14; all molecules; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 molecules 2146 (of 2634; 1010 of them would-be 3), regrouped 232 (of 334). Paired differences are against merge_rerank.

**Headline: the realistic readings** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | merge_rerank | merge_rerank_frag2 | merge_rerank_analogue |
|---|---|---|---|---|
| class1, refs >= 1 | 1011 | 0.8610 [0.8428, 0.8767] | 0.8648 [0.8472, 0.8811] | 0.8937 [0.8768, 0.9083] |
| class2, would-be A | 894 | 0.8403 [0.8222, 0.8607] | 0.8547 [0.8360, 0.8728] | 0.8673 [0.8493, 0.8870] |
| class2, would-be B | 242 | 0.6983 [0.6522, 0.7414] | 0.7363 [0.6919, 0.7791] | 0.7612 [0.7147, 0.8047] |
| class2, regrouped would-be B | 232 | 0.1870 [0.1545, 0.2225] | 0.2587 [0.2217, 0.2981] | 0.2689 [0.2294, 0.3100] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| merge_rerank_frag2 - merge_rerank | +0.0037 [-0.0040, +0.0121] | +0.0144 [+0.0057, +0.0227] | +0.0380 [+0.0184, +0.0586] | +0.0716 [+0.0513, +0.0933] |
| merge_rerank_analogue - merge_rerank | +0.0326 [+0.0211, +0.0446] | +0.0271 [+0.0172, +0.0370] | +0.0629 [+0.0349, +0.0930] | +0.0818 [+0.0593, +0.1063] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| merge_rerank_frag2 - merge_rerank | 0.0161 (1011) | 0.0170 (894) | 0.0402 (242) | 0.0420 (232) |
| merge_rerank_analogue - merge_rerank | 0.0235 (1011) | 0.0198 (894) | 0.0581 (242) | 0.0470 (232) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| merge_rerank_frag2 - merge_rerank | +0.0047 [+0.0016, +0.0082] | +0.0119 [+0.0080, +0.0158] | +0.0191 [+0.0140, +0.0244] | +0.0262 [+0.0196, +0.0336] |
| merge_rerank_analogue - merge_rerank | +0.0138 [+0.0101, +0.0177] | +0.0220 [+0.0176, +0.0268] | +0.0302 [+0.0242, +0.0367] | +0.0383 [+0.0307, +0.0469] |

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| merge_rerank | 0.6232 | 0.6126 | 0.6147 | 0.3705 [0.3601, 0.381] |
| merge_rerank_frag2 | 0.6333 | 0.6282 | 0.631 | 0.3791 [0.3686, 0.3892] |
| merge_rerank_analogue | 0.6856 | 0.6691 | 0.6654 | 0.4033 [0.3932, 0.4131] |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| merge_rerank_frag2 - merge_rerank | +0.0100 [+0.0045, +0.0156] | +0.0163 [+0.0108, +0.0220] | +0.0085 [+0.0055, +0.0115] |
| merge_rerank_analogue - merge_rerank | +0.0623 [+0.0533, +0.0716] | +0.0507 [+0.0422, +0.0590] | +0.0328 [+0.0282, +0.0373] |

| group (20/40/40) | n | merge_rerank | merge_rerank_frag2 | merge_rerank_analogue |
|---|---|---|---|---|
| would-be A | 894 | 0.5037 | 0.5106 | 0.5211 |
| would-be B | 242 | 0.4343 | 0.452 | 0.4738 |
| np slice | 171 | 0.5389 | 0.5372 | 0.5452 |

Regrouped would-be-B (class2, n = 232): merge_rerank 0.187, merge_rerank_frag2 0.2587, merge_rerank_analogue 0.2689; merge_rerank_frag2 - merge_rerank +0.0716 [+0.0513, +0.0933]; merge_rerank_analogue - merge_rerank +0.0818 [+0.0593, +0.1063].
