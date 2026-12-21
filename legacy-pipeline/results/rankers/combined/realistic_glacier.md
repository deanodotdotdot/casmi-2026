# Re-rank variants side by side (merge_rerank_frag2_glacier, merge_rerank_combined3, merge_rerank)

Code 8b6840a; restricted to build/rankers/glacier/clean_ids.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 molecules 1619 (of 1875; 1010 of them would-be 3), regrouped 220 (of 315). Paired differences are against merge_rerank_frag2_glacier.

**Headline: the realistic readings** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | merge_rerank_frag2_glacier | merge_rerank_combined3 | merge_rerank |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9129 [0.8905, 0.9317] | 0.9260 [0.9046, 0.9433] | 0.8736 [0.8483, 0.8957] |
| class2, would-be A | 379 | 0.8478 [0.8139, 0.8780] | 0.8529 [0.8185, 0.8811] | 0.7966 [0.7637, 0.8279] |
| class2, would-be B | 230 | 0.7832 [0.7359, 0.8259] | 0.8152 [0.7675, 0.8529] | 0.6949 [0.6437, 0.7431] |
| class2, regrouped would-be B | 220 | 0.2773 [0.2333, 0.3241] | 0.3743 [0.3254, 0.4262] | 0.1846 [0.1513, 0.2184] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| merge_rerank_combined3 - merge_rerank_frag2_glacier | +0.0131 [+0.0016, +0.0257] | +0.0051 [-0.0100, +0.0202] | +0.0320 [+0.0109, +0.0548] | +0.0971 [+0.0739, +0.1207] |
| merge_rerank - merge_rerank_frag2_glacier | -0.0393 [-0.0578, -0.0230] | -0.0512 [-0.0733, -0.0309] | -0.0883 [-0.1240, -0.0571] | -0.0927 [-0.1223, -0.0678] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| merge_rerank_combined3 - merge_rerank_frag2_glacier | 0.0241 (485) | 0.0302 (379) | 0.0439 (230) | 0.0468 (220) |
| merge_rerank - merge_rerank_frag2_glacier | 0.0348 (485) | 0.0424 (379) | 0.0669 (230) | 0.0545 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| merge_rerank_combined3 - merge_rerank_frag2_glacier | +0.0039 [-0.0016, +0.0094] | +0.0136 [+0.0078, +0.0198] | +0.0233 [+0.0163, +0.0308] | +0.0330 [+0.0245, +0.0426] |
| merge_rerank - merge_rerank_frag2_glacier | -0.0218 [-0.0293, -0.0140] | -0.0311 [-0.0391, -0.0222] | -0.0403 [-0.0501, -0.0301] | -0.0496 [-0.0612, -0.0377] |

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| merge_rerank_frag2_glacier | 0.6145 | 0.6138 | 0.6056 | 0.3652 [0.352, 0.3766] |
| merge_rerank_combined3 | 0.6551 | 0.6471 | 0.6374 | 0.386 [0.3736, 0.3978] |
| merge_rerank | 0.5495 | 0.5466 | 0.5317 | 0.3226 [0.3091, 0.3346] |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| merge_rerank_combined3 - merge_rerank_frag2_glacier | +0.0406 [+0.0304, +0.0508] | +0.0317 [+0.0224, +0.0413] | +0.0208 [+0.0154, +0.0263] |
| merge_rerank - merge_rerank_frag2_glacier | -0.0650 [-0.0753, -0.0549] | -0.0740 [-0.0856, -0.0635] | -0.0426 [-0.0489, -0.0364] |

| group (20/40/40) | n | merge_rerank_frag2_glacier | merge_rerank_combined3 | merge_rerank |
|---|---|---|---|---|
| would-be A | 379 | 0.5121 | 0.5172 | 0.4835 |
| would-be B | 230 | 0.4767 | 0.4981 | 0.4315 |
| np slice | 14 | 0.4595 | 0.4512 | 0.4429 |

Regrouped would-be-B (class2, n = 220): merge_rerank_frag2_glacier 0.2773, merge_rerank_combined3 0.3743, merge_rerank 0.1846; merge_rerank_combined3 - merge_rerank_frag2_glacier +0.0971 [+0.0739, +0.1207]; merge_rerank - merge_rerank_frag2_glacier -0.0927 [-0.1223, -0.0678].
