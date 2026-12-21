# combined3 against combined4, and the shipped variants, re-read on the dev set's realistic groups (2 November 2026)

The decision of `compare.md` (combined3 over combined4 by +0.0049 [+0.0014, +0.0087]) was read on the all-molecule
20/40/40 mix of the 1,428 tier-1 molecules clean for both MIST and GLACIER. 1,001 of them are would-be 3: class 3 on the
hidden test, where their class-2 reading rewards a tier-A flag the answer has only through library membership. On the
test-like groups the same record was inside the noise: would-be A +0.0054 [−0.0025, +0.0140], would-be B +0.0032
[−0.0045, +0.0106], regrouped −0.0001 [−0.0168, +0.0156] (`compare.json`, `groups` and `regrouped_would_be_B_class2`).
This page re-reads the choice on the realistic groups of the dev set (`rankers/realistic.py`, `docs/evaluation/rankers_review.md`).

## The rule (written and committed before the run)

Reading: `rankers/compare.py` over the MIST-and-GLACIER-clean dev molecules (`clean_mist_glacier.txt` minus the final
slice `benchmark/frozen/final_slice_t1.txt`), methods in the order `merge_rerank_combined3` (the reference),
`merge_rerank_combined4`, `merge_rerank_frag2_glacier`, `merge_rerank`. d is combined4 − combined3, paired over the same
molecules (1,000 bootstrap resamples, seed 0).

**combined4 replaces combined3 only if both hold:**

1. d on class 2 over would-be B is at least +0.010 with its 95 % interval excluding zero, **or** d on the regrouped
   would-be-B class 2 is at least +0.010 with its 95 % interval excluding zero;
2. d on class 2 over would-be A is no worse than −0.005 (the point estimate).

**Otherwise combined3 stays.** Class 1 over the molecules with a reference spectrum and the expected board delta are
recorded beside the rule but do not enter it. The final slice is not read for this choice.

The sets are small (dev molecules, counted from the masks before any model was read): class 1 with refs >= 1: 234;
class 2 would-be A: 151; would-be B: 154; regrouped would-be B: 145 (of 1,306 dev molecules, 1,001 of them would-be 3).
The interval widths of the run are recorded below so the reader sees what these sets can resolve.

Two re-reads carry no decision; they give the earlier records' all-molecule numbers a realistic counterpart:

- (b) `merge_rerank`, `merge_rerank_frag2`, `merge_rerank_analogue` over the full dev set (no leaky scorer);
  dev counts: class 1 1,011, would-be A 894, would-be B 242, regrouped 232 (of 2,146).
- (c) `merge_rerank_frag2_glacier`, `merge_rerank_combined3`, `merge_rerank` over the GLACIER-clean dev molecules
  (`build/rankers/glacier/clean_ids.txt` minus the final slice); dev counts: class 1 485, would-be A 379, would-be B
  230, regrouped 220 (of 1,619).

```
.venv/bin/python -I rankers/compare.py --methods merge_rerank_combined3 merge_rerank_combined4 merge_rerank_frag2_glacier merge_rerank \
    --keep-ids results/rankers/combined/clean_mist_glacier.txt --label combined --name realistic_mist_glacier
.venv/bin/python -I rankers/compare.py --methods merge_rerank merge_rerank_frag2 merge_rerank_analogue --label combined --name realistic_full
.venv/bin/python -I rankers/compare.py --methods merge_rerank_frag2_glacier merge_rerank_combined3 merge_rerank \
    --keep-ids build/rankers/glacier/clean_ids.txt --label combined --name realistic_glacier
```

## The result (run after the rule's commit `e202ee4`)

The records: `realistic_mist_glacier.json` / `.md` (a), `realistic_full.json` / `.md` (b), `realistic_glacier.json` /
`.md` (c), written by `rankers/compare.py` at `27b0c14` (a, b) and `8b6840a` (c; a README-only commit after `27b0c14`).
A first run with the readers uncommitted (`e202ee4-dirty`) gave identical JSON apart from the commit. No final slice
was read for these comparisons.

### The decision: combined3 stays

combined4 − combined3 over the MIST-and-GLACIER-clean dev molecules:

| rule's reading | difference [95 % interval] | width (n) | condition |
|---|---|---|---|
| class 2, would-be B | −0.0054 [−0.0260, +0.0139] | 0.0399 (154) | needs ≥ +0.010 and lower bound > 0: fails |
| class 2, regrouped would-be B | −0.0057 [−0.0228, +0.0130] | 0.0358 (145) | needs ≥ +0.010 and lower bound > 0: fails |
| class 2, would-be A | −0.0088 [−0.0269, +0.0089] | 0.0358 (151) | needs ≥ −0.005: fails |
| class 1, refs >= 1 (recorded only) | −0.0066 [−0.0170, +0.0026] | 0.0196 (234) | |
| expected board, p2B 0 / 0.3 (recorded only) | −0.0037 [−0.0098, +0.0020] / −0.0054 [−0.0138, +0.0021] | | |

Neither half of condition 1 holds and condition 2 fails as well, so **combined3 stays**. Every realistic difference
points the same way as the earlier record but none excludes zero: the reading is "no evidence that combined4 is
better", not "combined3 is better". The only interval here that excludes zero is the secondary all-molecule one
(20/40/40 mix −0.0050 [−0.0089, −0.0012] over the 1,306 dev molecules), and 1,001 of those molecules are would-be 3.

### What the sets can resolve

The 95 % interval widths of the paired differences between close variants:

| comparison | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B | regrouped would-be B | board, p2B 0 |
|---|---|---|---|---|---|
| (a) combined4 − combined3, MIST-and-GLACIER-clean dev | 0.020 (234) | 0.036 (151) | 0.040 (154) | 0.036 (145) | 0.012 |
| (c) combined3 − frag2_glacier, GLACIER-clean dev | 0.024 (485) | 0.030 (379) | 0.044 (230) | 0.047 (220) | 0.011 |
| (b) frag2 − S5, full dev | 0.016 (1,011) | 0.017 (894) | 0.040 (242) | 0.042 (232) | 0.007 |

On the MIST-and-GLACIER-clean dev molecules a class-2 difference has to be about 0.02 before its interval can exclude
zero: the rule's +0.010 with an interval excluding zero is out of reach there unless the difference is about twice
the threshold. The would-be-B and regrouped sets are small everywhere (145 to 242 molecules, intervals 0.036 to 0.058
wide); class 1 and would-be A on the full dev set are the only sets that resolve about ±0.01.

### The other two re-reads (no decision)

- (b), the full dev set: frag2 − S5 is +0.0037 [−0.0040, +0.0121] on class 1, +0.0144 [+0.0057, +0.0227] on would-be
  A, +0.0380 [+0.0184, +0.0586] on would-be B and +0.0716 [+0.0513, +0.0933] regrouped; expected board +0.0047 (p2B 0)
  to +0.0262 (p2B 0.3). analogue − S5: +0.0326 [+0.0211, +0.0446], +0.0271 [+0.0172, +0.0370], +0.0629 [+0.0349,
  +0.0930], +0.0818 [+0.0593, +0.1063]; board +0.0138 to +0.0383. The public board said +0.045 (frag2, v10) and +0.040
  (analogue, v11) over S5's 0.280 (`results/kaggle/submissions.csv`): frag2's is above even its p2B-0.3 expectation.
  Caveat: `merge_rerank_analogue`'s model was trained on analogue version 1's tables (`build/rankers/analogue/v1_tables/`);
  `compare.py` reads the current version-2 tables, what the repository's code would serve now, not what kernel v11 ran.
- (c), the GLACIER-clean dev molecules: combined3 − frag2_glacier (analogue added) is +0.0131 [+0.0016, +0.0257] on
  class 1, +0.0051 [−0.0100, +0.0202] on would-be A, +0.0320 [+0.0109, +0.0548] on would-be B and +0.0971 [+0.0739,
  +0.1207] regrouped; expected board +0.0039 [−0.0016, +0.0094] at p2B 0 to +0.0330 [+0.0245, +0.0426] at p2B 0.3.
  The board's 0.359 − 0.342 = +0.017 is inside its 0.03 noise floor.

## The tables

### (a) MIST-and-GLACIER-clean dev molecules

`realistic_mist_glacier.json` and `.md` (code 27b0c14): 1306 dev molecules of 1428 (1001 would-be 3), regrouped 145 of 212; paired against `merge_rerank_combined3`.

| set | n | merge_rerank_combined3 | merge_rerank_combined4 | merge_rerank_frag2_glacier | merge_rerank |
|---|---|---|---|---|---|
| class1, refs >= 1 | 234 | 0.9014 [0.8672, 0.9317] | 0.8948 [0.8594, 0.9263] | 0.8828 [0.8478, 0.9173] | 0.8440 [0.8062, 0.8817] |
| class2, would-be A | 151 | 0.8013 [0.7439, 0.8529] | 0.7925 [0.7336, 0.8416] | 0.7864 [0.7313, 0.8392] | 0.7444 [0.6872, 0.7953] |
| class2, would-be B | 154 | 0.8092 [0.7531, 0.8586] | 0.8039 [0.7494, 0.8568] | 0.7718 [0.7157, 0.8279] | 0.6645 [0.6029, 0.7261] |
| class2, regrouped would-be B | 145 | 0.3476 [0.2927, 0.4068] | 0.3420 [0.2865, 0.4020] | 0.2462 [0.2048, 0.2926] | 0.1642 [0.1292, 0.2019] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | -0.0066 [-0.0170, +0.0026] | -0.0088 [-0.0269, +0.0089] | -0.0054 [-0.0260, +0.0139] | -0.0057 [-0.0228, +0.0130] |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | -0.0186 [-0.0335, -0.0028] | -0.0149 [-0.0389, +0.0061] | -0.0374 [-0.0679, -0.0056] | -0.1015 [-0.1323, -0.0738] |
| merge_rerank - merge_rerank_combined3 | -0.0574 [-0.0850, -0.0299] | -0.0568 [-0.0962, -0.0184] | -0.1447 [-0.1908, -0.0963] | -0.1834 [-0.2226, -0.1454] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | 0.0196 (234) | 0.0358 (151) | 0.0399 (154) | 0.0358 (145) |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | 0.0307 (234) | 0.0450 (151) | 0.0623 (154) | 0.0585 (145) |
| merge_rerank - merge_rerank_combined3 | 0.0551 (234) | 0.0778 (151) | 0.0945 (154) | 0.0772 (145) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | -0.0037 [-0.0098, +0.0020] | -0.0043 [-0.0106, +0.0019] | -0.0048 [-0.0121, +0.0019] | -0.0054 [-0.0138, +0.0021] |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | -0.0077 [-0.0159, -0.0003] | -0.0179 [-0.0261, -0.0103] | -0.0280 [-0.0377, -0.0195] | -0.0381 [-0.0501, -0.0272] |
| merge_rerank - merge_rerank_combined3 | -0.0268 [-0.0400, -0.0135] | -0.0452 [-0.0585, -0.0312] | -0.0635 [-0.0785, -0.0484] | -0.0818 [-0.0991, -0.0651] |

### (b) the full dev set

`realistic_full.json` and `.md` (code 27b0c14): 2146 dev molecules of 2634 (1010 would-be 3), regrouped 232 of 334; paired against `merge_rerank`.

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

### (c) GLACIER-clean dev molecules

`realistic_glacier.json` and `.md` (code 8b6840a): 1619 dev molecules of 1875 (1010 would-be 3), regrouped 220 of 315; paired against `merge_rerank_frag2_glacier`.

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
