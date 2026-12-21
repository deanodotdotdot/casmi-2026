# pc-swaprule: a fixed isomer swap at rank 1 of P's lists

**Question.** Does a fixed rule that swaps ranks 1 and 2 of P's list, when they are same-composition isomers, the
second wins the spectral evidence and the first's only advantage is documentation, gain more than it loses?

**Method.** P (kernel v16, trees fitted on tier 2 only, out of sample on the dev molecules) scored over the three
tier-1 tables as `rankers/window/read.py` does (`labtools.evaluate.score_frame`, metric-key deduplication), on the
609 GLACIER-clean would-be A and B dev molecules (`results/gap/crossfit/folds.json`). The unmodified ranks reproduce
P's evaluation record on every molecule of every group (asserted; `swap.json` "reproduction"; the 10 regrouped
molecules whose lists are absent from the regrouped tables keep rank 0 on both sides, as in the record). Rule: with A
first and B second, swap when composition(A) == composition(B), B beats A on at least three of `ranker_z`,
`glacier_cos`, `analogue_ap`, `frag2_weighted` (NaN in B: A's; NaN in A: B's; ties: A's), and pop(A) > pop(B). No
fitting, no tuning. Paired MRR@25, bootstrap over molecules (2,000, seed 0). Script `rankers/pc_swaprule/swap.py`;
numbers from `swap.json` (table `swap.md`), the diagnosis from `diagnosis.json` (`rankers/pc_swaprule/diagnose.py`);
per list `per_molecule.csv`. Decision recorded beforehand in `candidate.md`.

## Readings (rule − P)

| group | n | P | rule | rule − P [95 %] | swapped | gained / lost |
|---|---:|---:|---:|---|---:|---|
| class1_refs | 480 | 0.9169 | 0.9096 | −0.0073 [−0.0135, −0.0021] | 10 | 1 / 8 |
| class2_A | 379 | 0.8470 | 0.8166 | −0.0303 [−0.0435, −0.0185] | 32 | 2 / 25 |
| class2_B | 230 | 0.7567 | 0.7632 | +0.0065 [+0.0000, +0.0152] | 4 | 3 / 0 |
| regrouped_kept | 230 | 0.5782 | 0.5717 | −0.0065 [−0.0152, +0.0000] | 11 | 0 / 3 |
| regrouped_resampled | 230 | 0.5559 | 0.5559 | +0.0000 [+0.0000, +0.0000] | 8 | 0 / 0 |
| class2_A refs 0 | 51 | 0.6423 | 0.6129 | −0.0294 [−0.0588, +0.0000] | 4 | 0 / 3 |
| class2_B refs 0 | 78 | 0.6149 | 0.6278 | +0.0128 [+0.0000, +0.0321] | 3 | 2 / 0 |
| regrouped_kept refs 0 | 78 | 0.4042 | 0.4042 | +0.0000 | 6 | 0 / 0 |
| regrouped_resampled refs 0 | 78 | 0.3821 | 0.3821 | +0.0000 | 6 | 0 / 0 |
| their first, we not (public compare) | 52 | 0.3160 | 0.3353 | +0.0192 [+0.0000, +0.0481] | 3 | 2 / 0 |
| we first, they not | 123 | 1.0000 | 0.9634 | −0.0366 [−0.0610, −0.0163] | 9 | 0 / 9 |

- **Expected board delta** (regrouped term the mean of the two tables): −0.0105 [−0.0150, −0.0064] at p2B 0.2
  (−0.0099 to −0.0109 over p2B 0 to 0.3). The reseed floor is 0.0013: a real loss, 8 times the floor.
- **Test-like board delta** (0.19 class1 + 0.28 class2_A refs 0 + 0.16 regrouped refs 0): −0.0096
  [−0.0198, −0.0014], three times the 0.003 floor.

## Why

- The rule fires mostly where P is already right: of the 32 swaps on class2_A, 25 moved a correct answer from rank 1
  to 2; on class1_refs 8 of 10 (`diagnosis.json`, "swapped_lists_by_p_answer_rank"). Where the documented leader
  is the answer, the spectral columns often still prefer its second-ranked isomer: three of four spectral votes
  against a documented leader are not evidence the leader is wrong.
- Where the public notebook wins, the rule's conditions rarely hold: of the 52 their-first molecules, 23 have the
  answer at P's rank 2; 22 of those are same-composition pairs, but B wins three or more spectral votes in only 5 (the
  modal count is 1 of 4), and pop(A) > pop(B) holds in only 5 (both conditions, i.e. swapped: 2). So the premise
  "the spectral columns prefer the answer, the prior the leader" is not what these lists show at rank 1/2 by these
  four columns.
- The trade: +0.0065 on class2_B (4 swaps, 3 gained) and +0.019 on the 52 their-first molecules, against −0.030 on
  class2_A and −0.007 on class 1.

## Limits

- One fixed rule over P's lists (not the champion's, whose trees trained on these molecules); its constants were not
  tuned and no variant was tried. Other spectral columns or a learned isomer re-ranker are not tested here.
- The regrouped tables carry donor documentation only for the retiered answer; the rule reads the tables' `pop` as is.
- Dev answers are library molecules (documentation flattered); the loss on class2_A may be smaller on the board, but
  the test-like reading (refs 0) is negative too.

## Recommendation

**Drop.** Both board deltas are negative beyond the noise floor. Do not revisit a rank-1 swap on these spectral columns;
the their-first losses need evidence that separates the answer from the leader better than these four columns do.
