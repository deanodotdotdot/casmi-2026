# Experiment 1: the novelty-radius class-3 condition on tier 1's dev set

Assignment `c3-radius`. The rule was committed before any radius outcome was computed
([PREREGISTRATION.md](PREREGISTRATION.md), commit `cee87aa`). Records: [readings.json](readings.json) (every number
below unless named otherwise), [exact_check.json](exact_check.json), [dump.json](dump.json),
[per_molecule.parquet](per_molecule.parquet) (one row per dev molecule and condition), [novelty_per_molecule.parquet](novelty_per_molecule.parquet),
[oracle_per_molecule.parquet](oracle_per_molecule.parquet). Code: `benchmark/class3_radius/` (`dump.py`, `tables.py`,
`oracle.py`, `novelty.py`, `read1.py`), tests `tests/test_class3_radius.py`.

## In short

- **The exact radius reproduces the recorded read exactly** (`exact_check.json`): class-3 MRR 0.0446 over the dev set,
  0.0943 on would-be A, 0.0256 on would-be B, 0.0051 on would-be 3; reach 235 (205, 15, 15); the answer's slots and the
  molecules taking candidates per group equal `results/rankers/class3/read_c3.json`'s to the molecule.
- **The class-3 reading falls smoothly as close analogues are hidden.** Over the dev set: 0.0446 (exact), 0.0428 (r0.9),
  0.0359 (r0.8), **0.0248 (r0.7)**, 0.0134 (r0.6), 0.0039 (r0.5); **0.0158 with the scaffold variant**. On would-be A:
  0.0943, 0.0915, 0.0772, **0.0563**, 0.0314, 0.0088; scaffold 0.0365.
- **The pre-registered decision read** (the share of the exact MRR retained at r0.7 on would-be A):
  **0.60 [0.53, 0.67]**, between the rule's 0.5 and 0.8 limits: the outcome is "report both", and experiment 2's
  calibration weighs them. Over all dev molecules r0.7 keeps 0.56 [0.49, 0.62]; the scaffold variant keeps 0.35
  [0.29, 0.42] (would-be A 0.39 [0.31, 0.46]); r0.5 keeps 0.09 [0.05, 0.13].
- **Both reach and ranking fall.** Real reach over the dev set 235, 228, 203, 152, 98, 48 molecules from exact to r0.5
  (oracle reach 444 to 164); rank given reach 0.79, 0.79, 0.76, 0.71, 0.64, 0.43: the relatives left are further from
  the answer, the generator makes the answer from fewer of them, and the channel ranks it first less often.
- **Methoxylation and methylation lose reach first** (kept 0.37 and 0.51 of their exact reach at r0.7, 0.03 and 0.10
  under the scaffold variant); the sugar edits keep most (hexose 0.69 at r0.7, 1.03 under the scaffold variant: a
  glycoside's relatives through its aglycone change the generic scaffold).
- **The would-be-3 proxy's small reading is proximity too**: 0.0051 at exact, 0.0007 [0.0000, 0.0019] at r0.7, 0 at r0.5.
- **No truncation**: the 1,000-deep list leaves at least 20 relatives and 100 analogues wherever the search found them,
  for every (molecule, condition) (`truncated_20`, `truncated_100` 0 throughout).


## Method

**The condition.** Per dev molecule, the standard class-3 hidden set (the tier's molecules and aliases,
`benchmark.conditions`) plus, at radius t, every library structure and pool row with Morgan (radius 2, 2,048 bits)
Tanimoto to the answer >= t; the scaffold variant hides the structures with the answer's generic Murcko scaffold (107 dev
answers are acyclic: the variant hides nothing more for them). `benchmark/class3_radius/core.py`.

**The library side.** The served analogue search (`AnalogueScorer.find`) ran once for the 2,146 dev molecules under the
standard class-3 mask, 1,000 deep instead of 100 (`dump.py`; 46 s on 10 CPUs; `dump.json`). Each condition's list is
the deep list without the hidden keys, cut at 100 (`core.filter_analogues`): the channel's 20 relatives and all its
analogue features come from it. Checks (`dump.json`): the standard search's 100 equal the deep list's first 100 for
100 of 100 sampled molecules; against the real search under each of 60 sampled molecules' own masks, the first 20
analogues are identical in 180 of 180 (molecule, condition) pairs at r0.7, r0.5 and scaffold, the full 100 in 60, 58 and
57 of 60. 1,809 of 2,146 molecules have a full 1,000-deep list, 82 none; the conditions hide a median of 0 to 3 of a
molecule's deep analogues (`hidden_in_deep_median`).

**The pool side.** The pool's own list never holds the answer under class 3 (poolstruct reads 0.0000), so the channel's
reciprocal rank is 1/slot of the first chosen candidate that the competition's scorer accepts. A chosen candidate that
is a pool row at its own mass is left to the pool only when the condition leaves that row visible (`core.select_radius`).
The slots need at least 9 pool keys before slot 10: 3 dev molecules have fewer than 9 visible keys within the merge's 5
ppm window and 28 fewer than 50 (`exact_check.json`, `base_length`); among them one answer is put in by any condition
(`b1_673dd423` at slot 10 under r0.9), and its window holds 33 visible keys within 10 ppm (checked by hand), so no
reading depends on a short list.

**Unchanged**: the model `predict/class3/channel_c3.json`, the rule (slots 2, 5 and 10, P >= 0.02, no library gate),
the edit table, 20 relatives, 300 candidates, pairs on; the channel's own table builder (`rankers/class3/table.py`'s
workers, the ranker's structure encoder at 4 torch threads). Identical analogue lists share one job: 5,336 jobs for
2,146 x 7 (molecule, condition) pairs (`build/radius/tables.json`, 95 s).

**Intervals**: 2,000 bootstrap resamples of molecules (seed 0), the same resamples for every condition, so each
molecule's readings stay paired (clustered by molecule).

## The readings

#### MRR (class 3, the channel's rule)

| condition | all (n 2,146) | would-be A (n 894) | would-be B (n 242) | would-be 3 (n 1,010) |
|---|---|---|---|---|
| `exact` | 0.0446 [0.0387, 0.0507] | 0.0943 [0.0815, 0.1070] | 0.0256 [0.0124, 0.0401] | 0.0051 [0.0025, 0.0084] |
| `r0.9` | 0.0428 [0.0369, 0.0487] | 0.0915 [0.0789, 0.1043] | 0.0236 [0.0112, 0.0368] | 0.0043 [0.0018, 0.0071] |
| `r0.8` | 0.0359 [0.0305, 0.0415] | 0.0772 [0.0663, 0.0893] | 0.0194 [0.0083, 0.0318] | 0.0034 [0.0012, 0.0059] |
| `r0.7` | 0.0248 [0.0203, 0.0295] | 0.0563 [0.0466, 0.0667] | 0.0091 [0.0021, 0.0182] | 0.0007 [0.0000, 0.0019] |
| `r0.6` | 0.0134 [0.0101, 0.0171] | 0.0314 [0.0240, 0.0393] | 0.0021 [0.0000, 0.0062] | 0.0002 [0.0000, 0.0006] |
| `r0.5` | 0.0039 [0.0022, 0.0059] | 0.0088 [0.0049, 0.0133] | 0.0021 [0.0000, 0.0062] | 0.0000 [0.0000, 0.0000] |
| `scaffold` | 0.0158 [0.0123, 0.0194] | 0.0365 [0.0282, 0.0450] | 0.0021 [0.0000, 0.0062] | 0.0007 [0.0000, 0.0020] |

#### Paired difference against exact, and the share of the exact MRR retained

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `r0.9` | -0.0018 [-0.0032, -0.0006]; kept 0.96 [0.93, 0.99] | -0.0028 [-0.0055, -0.0004]; kept 0.97 [0.94, 0.99] | -0.0021 [-0.0062, 0.0000]; kept 0.92 [0.74, 1.00] | -0.0009 [-0.0025, 0.0002]; kept 0.83 [0.55, 1.05] |
| `r0.8` | -0.0087 [-0.0113, -0.0062]; kept 0.81 [0.75, 0.86] | -0.0171 [-0.0230, -0.0117]; kept 0.82 [0.76, 0.87] | -0.0062 [-0.0145, 0.0000]; kept 0.76 [0.50, 1.00] | -0.0018 [-0.0043, 0.0005]; kept 0.65 [0.33, 1.10] |
| `r0.7` | -0.0198 [-0.0240, -0.0160]; kept 0.56 [0.49, 0.62] | -0.0380 [-0.0466, -0.0301]; kept 0.60 [0.53, 0.67] | -0.0165 [-0.0289, -0.0062]; kept 0.35 [0.08, 0.63] | -0.0045 [-0.0074, -0.0020]; kept 0.13 [0.00, 0.38] |
| `r0.6` | -0.0312 [-0.0363, -0.0263]; kept 0.30 [0.24, 0.36] | -0.0629 [-0.0735, -0.0527]; kept 0.33 [0.27, 0.40] | -0.0236 [-0.0380, -0.0112]; kept 0.08 [0.00, 0.26] | -0.0050 [-0.0079, -0.0020]; kept 0.04 [0.00, 0.14] |
| `r0.5` | -0.0407 [-0.0466, -0.0351]; kept 0.09 [0.05, 0.13] | -0.0855 [-0.0980, -0.0738]; kept 0.09 [0.05, 0.14] | -0.0236 [-0.0380, -0.0112]; kept 0.08 [0.00, 0.26] | -0.0051 [-0.0084, -0.0025]; kept 0.00 [0.00, 0.00] |
| `scaffold` | -0.0288 [-0.0339, -0.0240]; kept 0.35 [0.29, 0.42] | -0.0578 [-0.0686, -0.0479]; kept 0.39 [0.31, 0.46] | -0.0236 [-0.0376, -0.0112]; kept 0.08 [0.00, 0.28] | -0.0045 [-0.0074, -0.0020]; kept 0.13 [0.00, 0.38] |

#### Reach: real (the channel's candidates) and oracle (perfect retrieval), molecules

| condition | all real / oracle | would-be A real / oracle | would-be B real / oracle | would-be 3 real / oracle |
|---|---|---|---|---|
| `exact` | 235 (10.9 %) / 444 (20.7 %) | 205 (22.9 %) / 362 (40.5 %) | 15 (6.2 %) / 38 (15.7 %) | 15 (1.5 %) / 44 (4.4 %) |
| `r0.9` | 228 (10.6 %) / 439 (20.5 %) | 202 (22.6 %) / 359 (40.2 %) | 13 (5.4 %) / 37 (15.3 %) | 13 (1.3 %) / 43 (4.3 %) |
| `r0.8` | 203 (9.5 %) / 408 (19.0 %) | 179 (20.0 %) / 335 (37.5 %) | 11 (4.5 %) / 33 (13.6 %) | 13 (1.3 %) / 40 (4.0 %) |
| `r0.7` | 152 (7.1 %) / 345 (16.1 %) | 139 (15.6 %) / 288 (32.2 %) | 5 (2.1 %) / 25 (10.3 %) | 8 (0.8 %) / 32 (3.2 %) |
| `r0.6` | 98 (4.6 %) / 268 (12.5 %) | 91 (10.2 %) / 234 (26.2 %) | 1 (0.4 %) / 13 (5.4 %) | 6 (0.6 %) / 21 (2.1 %) |
| `r0.5` | 48 (2.2 %) / 164 (7.6 %) | 47 (5.3 %) / 149 (16.7 %) | 1 (0.4 %) / 6 (2.5 %) | 0 (0.0 %) / 9 (0.9 %) |
| `scaffold` | 90 (4.2 %) / 212 (9.9 %) | 83 (9.3 %) / 192 (21.5 %) | 2 (0.8 %) / 8 (3.3 %) | 5 (0.5 %) / 12 (1.2 %) |

#### Rank given reach (mean 1/rank by P among the candidates, over reached molecules; share first)

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `exact` | 0.794 [0.750, 0.836]; first 0.71 | 0.793 [0.746, 0.840]; first 0.71 | 0.856 [0.685, 1.000]; first 0.80 | 0.747 [0.543, 0.924]; first 0.67 |
| `r0.9` | 0.787 [0.741, 0.830]; first 0.70 | 0.785 [0.737, 0.833]; first 0.70 | 0.896 [0.738, 1.000]; first 0.85 | 0.712 [0.493, 0.917]; first 0.62 |
| `r0.8` | 0.760 [0.710, 0.810]; first 0.67 | 0.764 [0.709, 0.816]; first 0.68 | 0.877 [0.684, 1.000]; first 0.82 | 0.606 [0.392, 0.817]; first 0.46 |
| `r0.7` | 0.710 [0.647, 0.770]; first 0.61 | 0.726 [0.662, 0.787]; first 0.63 | 0.900 [0.667, 1.000]; first 0.80 | 0.304 [0.132, 0.553]; first 0.12 |
| `r0.6` | 0.642 [0.565, 0.719]; first 0.52 | 0.657 [0.579, 0.737]; first 0.54 | 1.000 [1.000, 1.000]; first 1.00 | 0.344 [0.113, 0.654]; first 0.17 |
| `r0.5` | 0.428 [0.327, 0.541]; first 0.27 | 0.416 [0.308, 0.523]; first 0.26 | 1.000 [1.000, 1.000]; first 1.00 | n/a (none reached) |
| `scaffold` | 0.746 [0.669, 0.817]; first 0.64 | 0.769 [0.692, 0.844]; first 0.67 | 0.600 [0.200, 1.000]; first 0.50 | 0.423 [0.183, 0.750]; first 0.20 |

#### Molecules taking candidates, the answer's slots (2 / 5 / 10), truncation (20 / 100)

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `exact` | 27.8 %; 184 / 16 / 5; 0 / 0 | 37.8 %; 162 / 14 / 5; 0 / 0 | 21.9 %; 12 / 1 / 0; 0 / 0 | 20.3 %; 10 / 1 / 0; 0 / 0 |
| `r0.9` | 27.6 %; 176 / 16 / 6; 0 / 0 | 37.6 %; 157 / 14 / 5; 0 / 0 | 21.9 %; 11 / 1 / 0; 0 / 0 | 20.1 %; 8 / 1 / 1; 0 / 0 |
| `r0.8` | 26.7 %; 146 / 18 / 5; 0 / 0 | 35.7 %; 131 / 15 / 5; 0 / 0 | 20.7 %; 9 / 1 / 0; 0 / 0 | 20.2 %; 6 / 2 / 0; 0 / 0 |
| `r0.7` | 25.4 %; 100 / 14 / 4; 0 / 0 | 33.8 %; 95 / 12 / 4; 0 / 0 | 19.0 %; 4 / 1 / 0; 0 / 0 | 19.6 %; 1 / 1 / 0; 0 / 0 |
| `r0.6` | 22.3 %; 55 / 5 / 3; 0 / 0 | 28.7 %; 54 / 4 / 3; 0 / 0 | 13.6 %; 1 / 0 / 0; 0 / 0 | 18.7 %; 0 / 1 / 0; 0 / 0 |
| `r0.5` | 19.9 %; 15 / 4 / 1; 0 / 0 | 23.7 %; 14 / 4 / 1; 0 / 0 | 12.8 %; 1 / 0 / 0; 0 / 0 | 18.3 %; 0 / 0 / 0; 0 / 0 |
| `scaffold` | 19.8 %; 64 / 8 / 2; 0 / 0 | 27.5 %; 62 / 7 / 2; 0 / 0 | 10.7 %; 1 / 0 / 0; 0 / 0 | 15.2 %; 1 / 1 / 0; 0 / 0 |

#### Novelty diagnostics (spec t1class3): nn_lib bin shares [0,0.3) / [0.3,0.5) / [0.5,0.7) / [0.7,0.85) / [0.85,1], median


**nn_lib**

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `exact` | 1 / 17 / 53 / 24 / 6; 0.63 | 1 / 21 / 38 / 30 / 10; 0.65 | 1 / 26 / 41 / 25 / 7; 0.63 | 0 / 11 / 68 / 19 / 2; 0.62 |
| `r0.9` | 1 / 17 / 53 / 26 / 4; 0.63 | 1 / 21 / 39 / 33 / 6; 0.64 | 1 / 26 / 42 / 25 / 7; 0.63 | 0 / 11 / 68 / 19 / 2; 0.62 |
| `r0.8` | 1 / 17 / 55 / 27 / 0; 0.62 | 1 / 21 / 42 / 36 / 0; 0.63 | 1 / 26 / 46 / 27 / 0; 0.62 | 0 / 11 / 69 / 20 / 0; 0.62 |
| `r0.7` | 1 / 18 / 81 / 0 / 0; 0.61 | 1 / 23 / 75 / 0 / 0; 0.61 | 1 / 29 / 71 / 0 / 0; 0.60 | 0 / 11 / 89 / 0 / 0; 0.62 |
| `r0.6` | 1 / 21 / 78 / 0 / 0; 0.57 | 2 / 28 / 70 / 0 / 0; 0.55 | 1 / 36 / 64 / 0 / 0; 0.54 | 0 / 12 / 88 / 0 / 0; 0.58 |
| `r0.5` | 1 / 99 / 0 / 0 / 0; 0.49 | 2 / 98 / 0 / 0 / 0; 0.48 | 1 / 99 / 0 / 0 / 0; 0.47 | 0 / 100 / 0 / 0 / 0; 0.49 |
| `scaffold` | 1 / 26 / 60 / 10 / 3; 0.56 | 2 / 36 / 44 / 13 / 5; 0.54 | 2 / 37 / 48 / 11 / 2; 0.53 | 0 / 15 / 77 / 7 / 1; 0.57 |

**nn_poolA**

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `exact` | 0 / 6 / 41 / 40 / 14; 0.71 | 0 / 5 / 22 / 46 / 27; 0.78 | 0 / 16 / 36 / 37 / 10; 0.69 | 0 / 4 / 58 / 35 / 4; 0.67 |
| `r0.9` | 0 / 6 / 41 / 42 / 12; 0.71 | 0 / 5 / 23 / 50 / 22; 0.78 | 0 / 16 / 36 / 38 / 10; 0.69 | 0 / 4 / 58 / 36 / 3; 0.67 |
| `r0.8` | 0 / 6 / 43 / 51 / 0; 0.70 | 0 / 6 / 26 / 68 / 0; 0.75 | 0 / 17 / 41 / 42 / 0; 0.67 | 0 / 4 / 58 / 38 / 0; 0.67 |
| `r0.7` | 0 / 6 / 94 / 0 / 0; 0.67 | 0 / 6 / 94 / 0 / 0; 0.68 | 0 / 17 / 83 / 0 / 0; 0.63 | 0 / 4 / 96 / 0 / 0; 0.65 |
| `r0.6` | 0 / 7 / 93 / 0 / 0; 0.59 | 0 / 8 / 92 / 0 / 0; 0.59 | 0 / 21 / 79 / 0 / 0; 0.58 | 0 / 4 / 96 / 0 / 0; 0.59 |
| `r0.5` | 0 / 100 / 0 / 0 / 0; 0.49 | 0 / 100 / 0 / 0 / 0; 0.49 | 0 / 100 / 0 / 0 / 0; 0.49 | 0 / 100 / 0 / 0 / 0; 0.49 |
| `scaffold` | 0 / 10 / 60 / 23 / 6; 0.63 | 0 / 11 / 42 / 36 / 12; 0.69 | 0 / 24 / 54 / 20 / 3; 0.60 | 0 / 7 / 79 / 13 / 2; 0.61 |

**scaffold_seen** (seen / unseen / acyclic)

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `exact` | 1584 / 455 / 107 | 691 / 162 / 41 | 182 / 52 / 8 | 711 / 241 / 58 |
| `r0.9` | 1582 / 457 / 107 | 689 / 164 / 41 | 182 / 52 / 8 | 711 / 241 / 58 |
| `r0.8` | 1568 / 471 / 107 | 680 / 173 / 41 | 179 / 55 / 8 | 709 / 243 / 58 |
| `r0.7` | 1534 / 505 / 107 | 660 / 193 / 41 | 174 / 60 / 8 | 700 / 252 / 58 |
| `r0.6` | 1480 / 559 / 107 | 635 / 218 / 41 | 168 / 66 / 8 | 677 / 275 / 58 |
| `r0.5` | 1422 / 617 / 107 | 599 / 254 / 41 | 161 / 73 / 8 | 662 / 290 / 58 |
| `scaffold` | 0 / 2039 / 107 | 0 / 853 / 41 | 0 / 234 / 8 | 0 / 952 / 58 |

#### Edit families (reached dev molecules; share kept against exact)

| family | exact | `r0.9` | `r0.8` | `r0.7` | `r0.6` | `r0.5` | `scaffold` |
|---|---|---|---|---|---|---|---|
| O (hydroxylation, oxidation) | 153 | 148 (0.97) | 132 (0.86) | 97 (0.63) | 59 (0.39) | 29 (0.19) | 49 (0.32) |
| CH2 (methylation) | 123 | 118 (0.96) | 99 (0.81) | 63 (0.51) | 37 (0.30) | 17 (0.14) | 12 (0.10) |
| CH2O (methoxylation) | 76 | 75 (0.99) | 59 (0.78) | 28 (0.37) | 14 (0.18) | 6 (0.08) | 2 (0.03) |
| H2 (hydrogenation) | 72 | 70 (0.97) | 63 (0.88) | 49 (0.68) | 30 (0.42) | 16 (0.22) | 28 (0.39) |
| H2O (hydration) | 55 | 51 (0.93) | 46 (0.84) | 35 (0.64) | 23 (0.42) | 13 (0.24) | 14 (0.26) |
| C6H10O5 (hexose) | 35 | 33 (0.94) | 31 (0.89) | 24 (0.69) | 18 (0.51) | 8 (0.23) | 36 (1.03) |
| C2H2O (acetylation) | 34 | 34 (1.00) | 32 (0.94) | 21 (0.62) | 14 (0.41) | 2 (0.06) | 4 (0.12) |
| C6H10O4 (deoxyhexose) | 29 | 28 (0.97) | 24 (0.83) | 19 (0.66) | 11 (0.38) | 1 (0.03) | 29 (1.00) |
| C5H8O4 (pentose) | 14 | 14 (1.00) | 10 (0.71) | 8 (0.57) | 4 (0.29) | 1 (0.07) | 13 (0.93) |
| CO2 (carboxylation) | 13 | 13 (1.00) | 13 (1.00) | 8 (0.61) | 4 (0.31) | 1 (0.08) | 7 (0.54) |
| C5H8 (prenyl) | 8 | 8 (1.00) | 8 (1.00) | 7 (0.88) | 3 (0.38) | 2 (0.25) | 1 (0.12) |
| C6H8O6 (glucuronide) | 8 | 8 (1.00) | 7 (0.88) | 4 (0.50) | 2 (0.25) | 0 (0.00) | 6 (0.75) |


## What it says

- The exact condition's class-3 reading rests in large part on near analogues: on would-be A, 40 % of it needs an
  analogue at Tanimoto >= 0.7 to the answer, 91 % one at >= 0.5. The fall is gradual between 0.9 and 0.5, with no
  cliff, so no single radius is "the" class-3 condition; experiment 2 asks which part of the curve test-like novel
  molecules sit on.
- The nn_lib distributions under the standard condition (the shared reference): dev set median 0.63, would-be A 0.65,
  would-be B 0.63, would-be 3 0.62; nn_poolA medians 0.71, 0.78, 0.69 and 0.67. Under a radius t nn_lib is below t by
  construction.
- Hidden analogues are few (median 0 to 3 of a molecule's 1,000) but they are the relatives one edit away: methylation
  and methoxylation products are exactly the structures the radius hides first.

## Limits

- **Post-filtering against the real search**: the real search under a larger mask scores rows that enter its
  10,000-row exact stage once hidden rows leave it. The channel's relatives (the first 20) agree in every sampled case;
  the features over all 100 analogues may differ for about 3 % of molecules at r0.5 and the scaffold variant. Accepted
  in the pre-registration.
- **The pool's list is not rebuilt per condition**: under class 3 only its length matters to the class-3 MRR, checked
  above. The class-1 and class-2 costs are not read here (they do not depend on the class-3 condition).
- **Tier 1's dev set only**, one read per condition. The would-be-B and would-be-3 groups have 15 reached molecules at
  exact; their curves are noisy (would-be B r0.6 to r0.5 rest on one molecule).
- **Exposure**: tier-1 molecules are excluded from the contrastive ranker's training; the channel was fitted on tier 2;
  the readings are free of the ranker's training exposure. No GLACIER, MIST or DreaMS feature enters the channel.
