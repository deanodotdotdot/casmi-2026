# pc-isoweights: train harder on isomer-crowded lists (public-comparison round, 7 November 2026)

**Question.** Does doubling the training weight of tier-2 molecules whose class-2 list is crowded with isomers of the
answer (at least five non-answer candidates of the answer's composition within `s4_rank <= 10`) raise the refs-0 and
would-be-A readings?

**Method.** `rankers/pc_isoweights/weights.py` builds the weights from the bundle's `candidates_t2_ordinary` (class 2;
`is_answer` read on tier 2 only, for the weighting). `rankers/quickscreen.py fit --molecule-weights` at the base arm's
720 rounds, seed 0, 8 threads, no new columns; `read` against the shared base arm on the 609 GLACIER-clean dev
molecules. `rankers/pc_isoweights/groups.py` splits the class-2 per-molecule readings by the public comparison's groups.
All numbers: [record.json](record.json) (from [counts.json](counts.json), [screen.json](screen.json),
[groups.json](groups.json), [fit.json](fit.json)). Decision recorded before the read: [candidate.md](candidate.md).

**The count changes the premise.** 588 of the 699 training molecules qualify (84 %; 91.4 % of the molecule-level
training weight); 354 have exactly nine isomers in the top ten, 97 have ten. Isomer-crowded lists are the large
majority of tier 2, not a minority, so the candidate is in effect a relative halving of the 111 other lists.

**Readings** (candidate minus base, 95 % molecule bootstrap, 2,000 resamples, seed 0; seed floor: group 0.017,
refs-0 subset 0.032, expected board 0.0013, test-like 0.003):

| group | n | delta [95 %] | better / worse |
|---|---|---|---|
| class1_refs | 485 | +0.0032 [-0.0034, +0.0105] | 15 / 15 |
| class2_A | 379 | +0.0048 [-0.0063, +0.0162] | 18 / 23 |
| class2_B | 230 | -0.0105 [-0.0269, +0.0055] | 12 / 19 |
| regrouped_kept | 230 | -0.0077 [-0.0232, +0.0073] | 16 / 24 |
| regrouped_resampled | 230 | -0.0007 [-0.0149, +0.0122] | 20 / 18 |
| class2_A_refs0 | 51 | -0.0026 [-0.0336, +0.0247] | 4 / 5 |
| class2_B_refs0 | 78 | -0.0192 [-0.0518, +0.0092] | 6 / 7 |
| regrouped_kept_refs0 | 78 | -0.0008 [-0.0128, +0.0153] | 4 / 8 |
| regrouped_resampled_refs0 | 78 | +0.0042 [-0.0088, +0.0201] | 7 / 6 |

Expected board delta (p2B 0.1, mean of the regrouped tables) **+0.0015 [-0.0022, +0.0061]**; test-like board delta
**+0.0001 [-0.0086, +0.0090]**. The random-column control (`null_random_r720`) reads +0.0022 [-0.0008, +0.0056] and
+0.0029 [-0.0074, +0.0136]: both board deltas sit inside the control's interval and below it. Every group is inside
the seed floor.

Public-comparison groups (class-2 ordinary reciprocal rank; groups defined against P, read here against the base arm):

| group | n | delta [95 %] | better / worse | base arm first → candidate first |
|---|---|---|---|---|
| theirs 1st only | 52 | +0.0095 [-0.0207, +0.0441] | 6 / 9 | 2 → 4 |
| ours 1st only | 123 | +0.0183 [-0.0122, +0.0481] | 10 / 4 | 110 → 114 |
| neither 1st | 106 | -0.0190 [-0.0426, +0.0068] | 12 / 24 | 5 → 4 |
| both 1st | 328 | -0.0041 [-0.0122, +0.0046] | 2 / 5 | 324 → 321 |
| refs 0 (all) | 129 | -0.0127 [-0.0363, +0.0092] | 10 / 12 | 69 → 66 |

The 52 isomer flips the notebook wins did not move (two more firsts, more worse than better); the movement there is
no larger than in the 123 where we already win.

**Limits.** One seed, one weight value (fixed by the brief); a quick screen, not the full recipe; the per-group split
reads the base arm, not P, so "ours 1st only" starts at 110 of 123. The weight share is counted per molecule, not per
query after the recipe's 2:1 and regrouped weighting.

**Recommendation: drop.** A null by the brief's definition. Because almost every tier-2 list is isomer-crowded, the
isomer decision already dominates the gradient; list weighting by crowding cannot redirect capacity. If isomer
ranking is to be trained harder, the lever is the information the trees see within a composition (columns that
separate same-formula isomers), not the weight of the lists.
