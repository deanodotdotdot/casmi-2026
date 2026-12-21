# Enumerate and score: the pilot (Step 2), read once

The pilot of [the design](../../docs/enumerate-and-score.md) was run as research with no runtime limit, on the user's
decision of 16 November 2026, and read once ([pilot.json](pilot.json); the registration of that day in section 11 fixed
the panel, the two settings and the reading before any outcome was read). It is not the decision step: Steps 3 and 4
are not run.

**In short.** With the answer hidden, the search at depth 1 places the answer in the first 25 for 27 of 256 molecules,
none of them first: G, the treatment's MRR@25 there, is 0.015 (95% interval 0.009 to 0.023). With the ordinary
database it moves no answer: H is 0 (0 to 0). All of the gain comes from molecules MIST saw in training: on the 73
molecules MIST never saw, the answer is admitted for 6 and in the first 25 for none (G = 0). Depth 3 does worse than depth
1 (G 0.009). Random seeds do much worse than the guide's seeds. The design's bar to continue is not met: the rank bar
fails (44% of the admitted answers in the first 25, below half), and the board share pB is above 1.

## The panel

256 identity groups of Public natural products in folds 0 and 1, the first by the SHA-256 of `[20261114,
component_id]` (Step 1's 24 are its first 24). 187 have a native [M+H]+ or [M+Na]+ spectrum and were searched; 69 were not
(they stay in every denominator). Exposure (Step 0's flags): MIST saw 183, the ranker 201 and GLACIER 165; **9 are unseen
by all three**, too few to read anything on, and 73 are unseen by MIST.

Checks made before any figure was used: 256 molecules in every condition; the answer-hidden baseline places no answer
(the masking holds); with the ordinary database no answer is retained or admitted as a new structure (the index holds
every answer); every search finished; the answer-hidden reach is exact (read from the ledger's SMILES).

## Readings (all 256 molecules; intervals from 5,000 paired resamples grouped by global identity)

| Measurement | Depth 1 (the submission's) | Depth 3 (the recipe) |
|---|---|---|
| Answer among the scored neighbours | 80 | 86 (80 at the first edit, 5 at the second, 1 at the third) |
| Answer among the retained proposals | 64 | 63 |
| Answer among the admitted candidates | 62 (24%, 19 to 30%) | 59 (23%, 18 to 28%) |
| Admitted answer qualified for GLACIER's term | 40 | 29 |
| Answer in the first 25 | 27 (44% of the admitted, 31 to 56%) | 16 (27%, 16 to 39%) |
| Answer first | 0 | 0 |
| **G** (MRR@25, answer hidden) | **0.0153** (0.0085 to 0.0234) | 0.0091 (0.0042 to 0.0150) |
| **H** (baseline less treatment, ordinary database) | **0** (0 to 0) | 0 (0 to 0) |
| p0 = H / (G + H) | 0 | 0 |
| pB = (0.03 + H) / (G + H) | 1.96 (1.28 to 3.53) | 3.30 (2.00 to 7.10) |
| Expected change p G - (1 - p) H at p = 0.1 / 0.37 | +0.0015 / +0.0057 | +0.0009 / +0.0034 |

- **By the seed's rank** (depth 1): of the 80 answers reached, 57 came from the best seed, 13 from the second and 10
  from the other three; of the 64 retained, 51 came from the best seed. At depth 3 the second and third edits add 6
  answers reached but only 2 retained and admitted: the deeper search mostly adds competitors.
- **The ordinary condition:** baseline and treatment are equal in every molecule (MRR@25 0.699, Hit@1 150, Hit@10 231,
  Hit@25 240): 533 generated rows enter the first 25 at depth 1 (331 at depth 3), but none above an answer the baseline
  places there. That was checked apart from the reader. This panel's answers mostly rank first, and the hidden test's do
  not (its board score is 0.392), so H may be larger there.
- **The molecules MIST never saw (73):** the answer is reached for 13 (depth 1), admitted for 6 and in the first 25 for
  none: G = 0 there. The search's recovery on this panel rests on molecules MIST saw.
- **The unseen subset (9):** nothing is reached; no figure.
- **The prior-offset curve** (depth 1, G / H): -4: 0.002 / 0; 0: 0.015 / 0; +4: 0.046 / 0.002; +8: 0.093 / 0.043; the
  withdrawn r / N_new: 0.070 / 0.011. It describes and selects nothing.
- **The random-seed control** (answer hidden): at depth 1 the answer is reached for 16 molecules against 80 with the
  guide's seeds, admitted for 11 against 62, in the first 25 for 3 against 27; G 0.001 against 0.015 (difference -0.014,
  -0.022 to -0.008). At depth 3: 39 against 86 reached, G 0.001 against 0.009. The guide's choice of seeds carries the
  search.
- **Plausibility:** of the 533 generated rows in the first 25 at depth 1, 56 hold a new ring of 3 or 4 atoms and 149 an
  atom environment no known candidate of their formula has.
- **What the charge rule costs:** 19,852 database structures were refused as seeds for a formal charge and 163 as
  radicals; 2 of the 256 answers carry a formal charge.
- **Cost** (CPU seconds of one core per searched molecule, 32 workers): depth 1, median 15, 90th percentile 152, at most
  520; depth 3, median 40, 90th percentile 606, at most 2,154.

## Section 10.3's criteria on this panel

Not on the registered population: the pilot holds 9 of the 138 molecules unseen by all three models, so the criteria
are read here on the whole panel, which is exposed. The reach bar is met (24% > 10%). The rank bar is not met (44% < 50%
at depth 1; 27% at depth 3). The loss bar is met (H = 0 < 0.005). The board-share bar is not met (pB 1.96 > 1/3).
**Evidence to continue: no.** The submission made on the user's instruction is a probe of the board, not evidence for
this rule.

Two defects were found and fixed on the way: the skeleton key depended on the order of a graph's atoms (twice; see the
design's notes of 16 November 2026), and the pilot's first two starts stopped on the premise check, as they should
have. Every reading above is of operator version 4.

```sh
setsid nohup /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/pilot.py run > build/isomer_search/pilot_run.log 2>&1 &
/home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/pilot.py read --record pipeline/results/isomer_search/pilot.json
```
