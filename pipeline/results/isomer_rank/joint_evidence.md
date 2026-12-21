# Tier 3 on the tier-1 weights of 12 November, its evidence weights fitted together on natural products (13 November 2026)

**In short.** The ranking stage's tier 3 is now one flat score:

    score = tier 1's score + f × frag + l × loss + an × ana        (f 2.3578, l 0.2871, an 3.1566)

- **Tier 1 is back on the weights of 12 November 2026** (a 2.0887, λ 0.0143, b 24.8251: notebook version 8, public score
  0.348). The weights chosen by MRR@25 on the development folds on 13 November (λ 0.5, b 70) scored 0.328 and are
  withdrawn ([ranking_evidence.md](ranking_evidence.md)).
- **Every evidence term is computed from tier 1's score alone**, over tier 1's first 100 candidates. Before, the
  analogue term was computed from tier 2's score, and each weight was fitted on the score before it.
- **The three evidence weights are fitted together, in one pass of seconds**, inside each answer's same-formula,
  same-class candidates, on the natural-product development datasets only. GNPS timsTOF stress is read and not fitted on.
- **On the external check** (read once): CASMI 2022 transfer's molecules most like the hidden test (the ranker never saw
  them, no reference spectrum left; 373) go **0.232 → 0.294, +0.061 [+0.045, +0.079]** against tier 1 (130 up, 20
  down); CASMI 2017 +0.045 [+0.021, +0.071].
- **Against the tier 3 submitted on 13 November (public score 0.371) the local sets read a tie or a little lower**:
  CASMI 2022's same 373 molecules 0.300 → 0.294, −0.006 [−0.021, +0.009]. The local sets also read that pipeline's
  tier-1 weights above the old ones, and the board scored them 0.020 lower. The case for this change is the board's
  verdict on those weights, not a local gain. Only a submission can settle it.
- **Predicted on the public board: 0.39, range 0.37 to 0.41**
  ([board_prediction_tier3_joint.json](board_prediction_tier3_joint.json)).
- **On the public board it scored 0.386** (submission 58316440, notebook version 12, 13 November 2026): +0.038 over
  tier 1's 0.348 and **+0.015 over the tier 3 submitted earlier that day (0.371)**, which every local set read level
  with it or above it. The board followed the annotated answers a third time (below, "What the board appears to
  follow").

## Why the stage was changed again

The board split the change of 13 November in two ([ranking_evidence.md](ranking_evidence.md)): the fragment and analogue
terms added 0.043, and the tier-1 weights chosen by MRR@25 on the development folds cost 0.020. Two questions followed.

1. **Why did weights chosen on the development folds fail on the board?**
   [evidence_weights_probe.md](evidence_weights_probe.md) fitted each development population on its own. GNPS timsTOF
   stress alone chooses λ 0.8 and b 70; Public natural products, and Enveda natural products with TIMS Bench plant
   standards, each choose λ 0.1 and b 24.8. Two thirds of the molecules behind the choice of 13 November were GNPS
   timsTOF stress's: the shipped λ 0.5 and b 70 were the stress set's optimum, not the natural products'.
2. **Is a chain of fits the right design?** Each tier's weight was fitted with the score before it held fixed, and the
   analogue term itself read tier 2's score. A change to one weight made every later fit stale, and a term could not be
   added or removed without refitting what followed.

## The design

- **One scope and one reference score.** The scope is each molecule's first 100 candidates in tier 1's order with the
  library off. `frag`, `loss` and `ana` are each a ratio against the other likely isomers of the candidate's formula,
  weighted by tier 1's probabilities ([`fragment_term.py`](../../isomer_rank/fragment_term.py),
  [`analogue_term.py`](../../isomer_rank/analogue_term.py)). No term reads another term's weight.
- **A tier's evidence weights are fitted together** (`fit.py --population evaluation --evidence`,
  [`fit_evidence_evaluation.json`](fit_evidence_evaluation.json)): tier 2's f and l in one fit, tier 3's f, l and an
  in another, each with tier 1's score as the fixed offset. Adding or removing a term is one more fit of this kind.
- **The fit is made inside comparison sets.** A molecule's comparison set is the candidates of the answer's formula and
  class (annotated or PubChem-only) among its 100. Inside a set the class term and the formula term of the score are
  constants. So the fit learns how far each evidence term separates an answer from the isomers it must beat. It learns
  nothing about which molecules a dataset holds, which is what the development datasets get wrong about the hidden test.
- **The molecules are natural products**: the development folds of Enveda natural products, TIMS Bench plant standards
  and Public natural products, the molecules the ranker never saw, whose answer is in the scope with at least one other
  candidate of its set: 955 comparison sets.

## The fit

| | comparison sets | f | l | an | answer first in its set: tier 1 alone → with the shipped weights |
|---|---:|---:|---:|---:|---|
| **shipped: the natural products together** | 955 | **2.3578** | **0.2871** | **3.1566** | 37.8 % → 45.9 % |
| across the five folds | | 2.06 to 2.84 | 0.12 to 0.43 | 3.10 to 3.22 | |
| Enveda natural products and TIMS Bench plant standards alone | 177 | 1.75 | 0.62 | 3.54 | 50.3 % → 58.2 % |
| Public natural products alone | 778 | 2.45 | 0.22 | 3.09 | 35.0 % → 43.1 % |
| GNPS timsTOF stress alone (not fitted on) | 1,743 | 3.02 | 1.39 | 5.99 | 47.1 % → 57.7 % (61.5 % with its own weights) |

- **The two natural-product populations agree** on the analogue weight (3.5 and 3.1) and on the fragment weight within
  its spread. The shipped weights read each of them as well as its own weights do.
- **GNPS timsTOF stress wants an analogue weight twice as large.** Its synthetic libraries hold close relatives of
  their own molecules. With the natural products' weights it still gains most of what its own weights give.
- Tier 2's fit, without the analogue term: f 2.7476, l 0.5488.

## The readings

MRR@25, board-like, paired by molecule; development molecules are read with weights fitted without their fold
([evaluation_joint.md](evaluation_joint.md)).

| dataset, molecules | tier 1 (notebook version 8) → this tier 3 |
|---|---|
| Enveda natural products, 168 | 0.805 → 0.824, +0.019 [+0.004, +0.038] |
| TIMS Bench plant standards, 17 | 0.882 → 0.882, +0.000 [−0.088, +0.088] |
| Public natural products, the ranker never saw, 844 | 0.621 → 0.659, +0.038 [+0.028, +0.049] |
| GNPS timsTOF stress, the ranker never saw, 2,341 | 0.443 → 0.458, +0.015 [+0.011, +0.019] |
| GNPS timsTOF stress, never seen, no reference left, 138 | 0.309 → 0.405, +0.097 [+0.063, +0.134] |
| **CASMI 2022 transfer** (external), every molecule, 468 | 0.343 → 0.395, +0.052 [+0.038, +0.067] |
| **CASMI 2022 transfer, never seen, no reference left, 373** | **0.232 → 0.294, +0.061 [+0.045, +0.079]** (130 up, 20 down) |
| CASMI 2022 transfer, never seen, PubChem-only answer, 201 | 0.177 → 0.231, +0.054 [+0.034, +0.074] |
| CASMI 2017 (external), every molecule, 164 | 0.657 → 0.702, +0.045 [+0.021, +0.071] |

**Against the tier 3 submitted on 13 November** (tier-1 weights chosen by MRR@25, each further weight fitted on the
score before it; [evaluation_joint_against_submitted.md](evaluation_joint_against_submitted.md)):

| dataset, molecules | submitted tier 3 → this tier 3 |
|---|---|
| Enveda natural products, 168 | 0.856 → 0.824, −0.032 [−0.054, −0.013] |
| Public natural products, the ranker never saw, 844 | 0.682 → 0.659, −0.023 [−0.033, −0.013] |
| GNPS timsTOF stress, the ranker never saw, 2,341 | 0.466 → 0.458, −0.008 [−0.013, −0.004] |
| CASMI 2022 transfer, never seen, no reference left, 373 | 0.300 → 0.294, −0.006 [−0.021, +0.009] |
| CASMI 2022 transfer, never seen, PubChem-only answer, 201 | 0.269 → 0.231, −0.039 [−0.059, −0.018] |
| CASMI 2017, every molecule, 164 | 0.714 → 0.702, −0.012 [−0.032, +0.006] |

**No local set prefers this pipeline to the submitted one.** That is the same picture as for the tier-1 weights alone:
the local sets read λ 0.5 and b 70 above the old weights (+0.015 on CASMI 2022's 373), and the board read them 0.020
below.

## What the board appears to follow

CASMI 2022's 373 molecules split into 172 annotated answers and 201 PubChem-only answers. Board-like MRR@25:

| pipeline | annotated answers (172) | PubChem-only answers (201) | public board |
|---|---:|---:|---:|
| tier 1, the weights of 12 November (notebook version 8) | 0.297 | 0.177 | 0.348 |
| tier 1, λ 0.5 and b 70 (version 10) | 0.268 | 0.229 | 0.328 |
| tier 3 on those weights (version 9) | 0.336 | 0.269 | 0.371 |
| **this tier 3** (version 12) | **0.367** | 0.231 | predicted 0.39; **scored 0.386** |

- **Both board moves follow the annotated column.** Version 10 lost 0.029 on annotated answers and gained 0.052 on
  PubChem-only ones, and the board fell 0.020. Version 9 gained 0.039 and 0.092, and the board rose 0.023. Solved for
  two weights, the board moves by 0.65 of the gain on annotated answers and by −0.02 of the gain on PubChem-only ones.
- **So the hidden test appears to hold very few PubChem-only answers.** Enveda natural products, the closest public
  set, has 1 in 168. CASMI 2022's stratum has 201 in 373, which is why its whole reading misled.
- **This is two board readings fitted with two numbers**: it has no residual to check it by. With each board reading
  moved by 0.008, the weight on PubChem-only answers runs from −0.14 to +0.09 and the prediction from 0.376 to 0.409.
- **The third board reading checks it** (added after the submission). The two weights forecast 0.392 for this tier 3;
  it scored 0.386. Over the three board moves, one weight of 0.57 on the gain on annotated answers fits each within
  0.004. One weight on the whole 373 molecules (0.42) misses by up to 0.026, and it gets two directions wrong: it puts
  version 10 above version 8, and this tier 3 below version 9.
- **So the local reading to judge a change by is CASMI 2022 transfer's annotated answers** among the never-seen
  molecules with no reference left (172 molecules); the standard page has that row.
- *Note of 14 November 2026:* over all eight board moves between the nine scored pipelines, the six that did not bring
  GLACIER's simulations in follow 0.57 of the gain on that row within 0.01 (three of them are the moves the factor was
  fitted on, above, and of the other three only version 3 → 4 moved the board by 0.03 or more), and the two that
  brought them in (the first ranker trained with them, sim50, and GLACIER's term, which also gained 0.061 on the
  PubChem-only answers) moved the board 0.069 and 0.025 more than that forecast. The factor does not forecast a change
  of that kind: [board_moves.md](../evaluation/board_moves/board_moves.md).
- **This tier 3 has the highest annotated reading**: +0.070 over notebook version 8, against +0.039 for the submitted
  tier 3. The weights chosen by MRR@25 raised the ranker and the terms against the class prior. That moves
  PubChem-only candidates above annotated ones: right for CASMI 2022, wrong for a test of annotated answers.

## What to test next: a lower class share for PubChem-only candidates

Not done here; recorded as the next experiment (the user's note of 13 November 2026).

- **Why.** The score gives PubChem-only candidates one third of the prior (`score.Q`, the user's decision of 10
  November 2026). The three board moves put next to no weight on PubChem-only answers: −0.02 against 0.59 on annotated
  answers, and at most about a sixth of the total within the two-point fit's range. If the hidden test holds few
  PubChem-only answers, one third is too much.
- **What to run.** The ranking stage at a lower share (`stage.py --q`), with values fixed before any reading, for
  example 0.15 and 0.05. The evidence weights need no refit: they are fitted inside same-class sets, where the class
  term cancels. Tier 1's a, λ and b were fitted with the class term at one third; a fit at 0.15 is on record (a 1.68,
  λ −0.015, b 25.6: `legacy_q15` in [`fit_tier1_sim67.json`](fit_tier1_sim67.json)). Decide before the reading whether
  tier 1 keeps its shipped weights or takes that fit.
- **How to read it.** CASMI 2022 transfer's annotated answers among the never-seen molecules with no reference left
  (172) should gain, and the PubChem-only answers of the same molecules (201) should lose. Forecast the board as the
  current 0.386 plus 0.57 of the gain on the annotated answers, and write the forecast down before the submission.
  (*14 November 2026:* the factor holds within 0.01 for the six board moves that did not bring GLACIER's simulations
  in, three of which it was fitted on, and not for the two that did: [board_moves.md](../evaluation/board_moves/board_moves.md).)
- **What cannot choose the share.** No local set: each has its own mix of classes (Enveda natural products 1
  PubChem-only answer in 168, CASMI 2022 transfer's stratum 201 in 373). CASMI 2022 transfer is the external check:
  read each fixed value once, and do not search over the share on it. The board is the judge.
- **The risk.** Every hidden-test molecule with a PubChem-only answer loses. The evidence for few of them is three
  board moves on one day. A first step to 0.15 costs less than a step to 0.05 if that evidence misled.

## What it costs

As the submitted tier 3: the fragmenting of each molecule's first 100 candidates, the analogue index over the reference
file, the search, and the library molecules' structure table ([ranking_evidence.md](ranking_evidence.md), "What it
costs"). The scope is now one for both terms, so the same 100 candidates are fragmented and fingerprinted.

## Caveats

- **The tier-1 weights are kept, not refitted.** λ and b decide how far the evidence may overrule the class prior and
  the literature counts. The development datasets cannot teach that about the hidden test, and the one reading that
  can, the board, has scored two settings.
- **Inside the comparison sets the literature count is the strongest feature of all** on the development datasets: with
  λ free it rises from 0.0143 to between 0.26 and 0.46, and the answers of Enveda natural products and TIMS Bench plant
  standards are placed first in 89 % of their sets ([evidence_weights_probe.md](evidence_weights_probe.md)). The development answers are well-known molecules
  among less-known isomers. λ 0.5 was part of the weights the board scored lower, so it is left where it was.
- **The fit weighs every comparison set the same**: 778 of the 955 are Public natural products', measured on other
  instruments than the hidden test's. Enveda natural products and TIMS Bench plant standards alone give the same
  analogue weight and a smaller fragment weight (1.75), on 177 sets.
- **The class split of the board rests on three board moves** (four submissions), all made on 13 November 2026 with
  one ranker. It says the hidden test holds few PubChem-only answers. The score's class share still gives PubChem-only
  candidates one third (`score.Q`, the user's setting); that share was not changed here.
