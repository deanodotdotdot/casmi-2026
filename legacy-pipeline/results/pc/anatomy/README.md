# pc-anatomy: what P's columns say on the lists where the public notebook and P differ (7 November 2026)

A discovery assignment of the public-comparison round. Nothing was fitted and nothing was read comparatively. Every
number below is in [anatomy.json](anatomy.json), written by `rankers/pc_anatomy/anatomy.py`, with its inputs' sha256
and the git commit. The per-list table of the notebook's first guesses is `build/pc_anatomy/lists.csv`, which is not
committed.

## Question

The notebook is first and P is not on 52 molecules; P is first and the notebook is not on 123
([public_compare](../../public_compare/README.md)). On those lists:

- What do P's 92 columns say about the answer against P's strongest wrong candidate?
- What do they say about the notebook's first guess?
- Where do the notebook's first guesses sit in our candidate space?

## Method

**Population.** The 609 GLACIER-clean dev molecules, class 2, on the ordinary tier-1 table (S4's first 300) with the
four scorers' blocks joined.

**P's ranks.** Rebuilt from P's prediction table: `stage_order` descending, ties by S4's position, invalid and
duplicate metric keys removed. They agree with P's evaluation record on all 609 molecules, for both rank and
retrieval (MRR 0.8129), and with `our_rank` in the comparison table.

**Column directions.** Each column takes the sign of its mean within-list Spearman correlation with P's order over
the 609 lists. These are P's own directions, and no answer is read to set them. Seven columns have no direction:
six that are constant within every list (`window_margin`, `window_size`, `n_spectra`, `positive_share`,
`analogue_top_sim`, `analogue_n`), plus `glacier_n`, which varies only between scored and unscored rows
(`list_constant_columns`). A
family's score is the mean of its columns' within-list ranks, with NaN counted as worst.

**What is compared.** Per list, the answer is set against P's strongest wrong candidate:
- On the 52 and the 106, that is P's leader.
- On the 123 and the 328, where the answer leads, it is P's rank-2 row.
- On the 123, the answer is also set against the notebook's wrong first guess where that guess is in P's 300.

Intervals are 95 % bootstraps over molecules (2,000 resamples, seed 0).

**Two different noise floors.** The round's 0.017 seed floor applies to MRR differences, not to these shares. The
shares are counts on 47 to 98 lists, and their bootstrap intervals are ±0.12 to 0.14.

## 1. The answer against the strongest wrong candidate, by family

Each cell gives the share of lists where the family's mean rank puts the answer above the comparator, then the share
where it puts it below; equal makes up the rest. The interval is for the first share.

| family | 52: answer vs P's leader (n 47) | 123: answer vs the notebook's guess (n 98) | 123: vs P's rank 2 (n 123) | 106: vs P's leader (n 90) | 328: vs P's rank 2 |
|---|---|---|---|---|---|
| fragments (26) | **0.70 / 0.26** [0.57, 0.83] | 0.38 / **0.58** [0.29, 0.47] | 0.51 / 0.43 | 0.43 / 0.47 | 0.60 / 0.29 |
| first-stage order (2) | **0.57** / 0.36 [0.43, 0.72] | **0.89** / 0.10 [0.82, 0.95] | 0.86 / 0.13 | 0.40 / 0.59 | 0.91 / 0.08 |
| mass window (4, mostly the tier flag) | **0.60** / 0.13 [0.45, 0.72] | 0.39 / 0.16 [0.29, 0.49] | 0.67 / 0.14 | 0.37 / 0.16 | 0.79 / 0.10 |
| poolstruct (22) | 0.57 / 0.43 [0.43, 0.72] | 0.62 / 0.38 [0.53, 0.71] | 0.55 / 0.45 | 0.44 / 0.56 | 0.55 / 0.44 |
| documentation (4) | 0.30 / 0.32 [0.17, 0.43] | **0.61** / 0.20 [0.51, 0.70] | 0.58 / 0.16 | 0.33 / 0.41 | 0.72 / 0.11 |
| ranker (5) | 0.40 / **0.60** [0.26, 0.53] | **0.74** / 0.24 [0.66, 0.83] | 0.59 / 0.41 | 0.38 / 0.61 | 0.60 / 0.39 |
| GLACIER (6) | 0.40 / **0.57** [0.28, 0.55] | **0.79** / 0.19 [0.70, 0.87] | 0.60 / 0.37 | 0.33 / 0.61 | 0.71 / 0.28 |
| analogue (10) | 0.21 / **0.70** [0.11, 0.34] | **0.61** / 0.39 [0.52, 0.70] | 0.54 / 0.44 | 0.27 / 0.66 | 0.48 / 0.51 |
| library match (6) | 0.00 / 0.19 | 0.00 / 0.17 | 0.00 / 0.07 | 0.00 / 0.19 | 0.00 / 0.07 |

Selected columns, with the same cells for the first two sets and then the net share (better minus worse) on the
others (all columns are in `answer_vs_strongest_wrong.*.columns`):

| column | 52 vs P's leader | 123 vs the notebook's guess | 123 net | 106 net | 328 net |
|---|---|---|---|---|---|
| `ranker_score` (S4's score, tier B × 0.6) | 0.66 / 0.34 | 0.83 / 0.17 | +0.63 | +0.02 | +0.77 |
| `order_score` | 0.64 / 0.36 | 0.90 / 0.10 | +0.74 | −0.11 | +0.84 |
| `tier_b` | 0.43 / 0.00 | 0.24 / 0.00 | +0.54 | +0.23 | +0.69 |
| `frag2_llr` | 0.60 / 0.34 | 0.39 / 0.52 | +0.10 | +0.04 | +0.37 |
| `frag2_precision` | 0.57 / 0.30 | 0.39 / 0.49 | +0.00 | +0.08 | +0.32 |
| `pop` | 0.28 / 0.32 | 0.63 / 0.17 | +0.45 | −0.08 | +0.64 |
| `pop_pmid` | 0.17 / 0.34 | 0.65 / 0.13 | +0.48 | −0.10 | +0.53 |
| `glacier_cos` | 0.38 / 0.55 | 0.80 / 0.18 | +0.27 | −0.28 | +0.45 |
| `ranker_wmean` (the same mean before the tier factor) | 0.30 / 0.70 | 0.71 / 0.29 | +0.06 | −0.31 | +0.04 |
| `ranker_max` | 0.28 / 0.72 | 0.69 / 0.31 | +0.12 | −0.36 | −0.02 |
| `analogue_ap` | 0.15 / 0.77 | 0.64 / 0.32 | +0.11 | −0.40 | +0.03 |
| `analogue_tan_top` | 0.17 / 0.72 | 0.69 / 0.26 | +0.16 | −0.19 | +0.09 |

**What P's leader is on the 52** (`answer_vs_strongest_wrong.theirs_first_52.counts`):
- It is a same-formula isomer in 40 of 47 lists: 19 tier A and 21 tier B. The other 7 are tier A with another formula.
- It is more documented than the answer in only 15 lists. The answer is more documented in 13, and both have pop 0
  in 19.
- In 17 of the 21 tier-B leaders, `ranker_score` prefers the answer but `ranker_wmean` prefers the leader: the raw
  spectral match favours the tier-B isomer, S4's 0.6 tier factor reverses it, and P's trees side with the raw match.
  The same split occurs on 35 of the 123 and 121 of the 328, where P kept the answer first.

**Single orders: how often each puts the answer at rank 1** (`rank1_by_order`; the last column is MRR over all 609):

| order | 52 | 123 | 106 | 328 | all 609 | MRR, 609 |
|---|---:|---:|---:|---:|---:|---:|
| P | 0.00 | 1.00 | 0.00 | 1.00 | 0.74 | 0.813 |
| S4's position | 0.25 [0.13, 0.37] | 0.62 | 0.14 | 0.76 | 0.58 | 0.701 |
| `order_score` | 0.31 | 0.63 | 0.19 | 0.79 | 0.61 | 0.723 |
| `ranker_score` | 0.31 | 0.52 | 0.19 | 0.69 | 0.54 | 0.655 |
| ranker family | 0.17 [0.08, 0.29] | 0.24 | 0.12 | 0.28 | 0.23 | 0.331 |
| fragments family | 0.13 [0.04, 0.23] | 0.07 | 0.04 | 0.19 | 0.13 | 0.243 |
| GLACIER family | 0.13 [0.04, 0.23] | 0.37 | 0.07 | 0.50 | 0.37 | 0.499 |
| documentation family | 0.06 [0.00, 0.13] | 0.24 | 0.08 | 0.31 | 0.23 | 0.372 |
| analogue family | 0.04 [0.00, 0.10] | 0.23 | 0.07 | 0.25 | 0.19 | 0.317 |
| `analogue_ap` | 0.02 | 0.32 | 0.05 | 0.28 | 0.23 | 0.344 |
| `pop` | 0.02 | 0.20 | 0.09 | 0.35 | 0.25 | 0.397 |

**S4 against P at rank 1** (`s4_vs_p_rank1`): S4 had the answer first on 13 of the 52 and 15 of the 106, and P's trees
moved it away in every one. Over the 609, the trees take the answer off S4's first place 28 times and put it there 127
times.

**Families that would put the answer first on the 52.** None does so often. S4's order would on 13 of the 52, the
ranker family's mean rank on 9, and fragments or GLACIER on 7 each. Each of these does worse than P on the 123.

## 2. The notebook's first guess in our candidate space (`notebook_first_guess`)

| set | n | parses | in our pool | in P's 300 | P rank 1 / 2–5 / 6–25 / >25 | S4 rank, median | same composition as the answer |
|---|---:|---:|---:|---:|---|---:|---:|
| notebook first, P not (52) | 52 | 52 | 52 | 47 | 0 / 35 / 11 / 1 | 2 | 52 (it is the answer) |
| P first, notebook not (123) | 123 | 123 | 113 | 98 | 0 / 44 / 26 / 28 | 10 | 101 |
| neither first (106) | 106 | 106 | 103 | 93 | 33 / 22 / 24 / 14 | 4 | 86 |
| all 609 | 609 | 609 | 596 | 566 | 361 / 101 / 61 / 43 | 1 | 567 |

- **Pool.** Of the notebook's 229 wrong first guesses, 216 are in our pool.
- **Mass window.** All but 5 lie within the approximate window: ±10 ppm of the consensus mass for pool tier A, ±5 ppm
  otherwise.
- **P's 300.** 191 of the 229 are in P's 300.
- **The 5 of the 52 not in P's 300** are absent answers. Four lie within 2 ppm, in large windows where S4's 300 did
  not reach them; one is at 10 ppm.
- **S4's 350.** Positions 301 to 350 are not in the remote's tables, so "among S4's 350" is read as "in P's 300".

**Corrections to [public_compare](../../public_compare/README.md).**
- Its "outside our 300 for 95 of 609 (36 of the 123)" comes from a different key match: that table misses 22
  "both first" guesses, which are answers at P's rank 1. Matched by the scorer's metric key, the count is **43 of 609
  (25 of the 123)**.
- The notebook has **5** of the 21 absent answers at rank 1, not 4: b1_9e7f431a, at 10 ppm, is also its rank 1.

## 3. The 10 answers in P's table beyond rank 25, and the 21 absent (`beyond_25`, `absent_from_300`)

Nine of the 10 have refs 0 and nine are "neither first". Percentiles are within the list, by P's direction, with 1 as
best.

| molecule | group | would-be | refs | S4 rank | P rank | leader same formula | pop, answer / leader | worst columns: answer vs P's leader percentile | answer's ranker / analogue / fragments family percentile |
|---|---|---|---|---:|---:|---|---|---|---|
| b1_0344574d | neither | B | 0 | 220 | 99 | yes | 0.0 / 2.56 | frag2_llr_gap 0.17 vs 0.94, frag2_llr_rank 0.16 vs 0.92, frag2_weighted_rank 0.10 vs 0.84 | 0.11 / 0.82 / 0.34 |
| b1_1d4a0126 | neither | A | 0 | 150 | 32 | yes | 12.78 / 17.12 | order_score 0.16 vs 1.00, frag2_llr 0.18 vs 0.90, frag2_explained 0.25 vs 0.93 | 0.01 / 0.90 / 0.42 |
| b1_2f28653b | theirs | B | 0 | 173 | 31 | yes | 0.0 / 1.1 | frag2_loss_nb 0.03 vs 0.91, frag2_loss_nb_gap 0.06 vs 0.87, order_score 0.43 vs 0.97 | 0.23 / 0.67 / 0.63 |
| b1_5f523c3e | neither | B | 0 | 102 | 244 | yes | 0.0 / 1.39 | frag2_loss_nb 0.11 vs 0.91, frag2_loss_nb_gap 0.12 vs 0.91, frag2_llr_rank 0.20 vs 0.99 | 0.38 / 0.49 / 0.34 |
| b1_6e7fa754 | neither | A | 0 | 2 | 28 | yes | 7.73 / 0.0 | analogue_gap 0.16 vs 0.98, analogue_rank 0.16 vs 0.98, analogue_ap 0.16 vs 0.98 | 0.59 / 0.29 / 0.63 |
| b1_965fd3a3 | neither | B | 0 | 64 | 95 | no | 2.2 / 0.0 | frag2_precision 0.03 vs 0.91, ranker_max 0.11 vs 0.90, poolstruct_fsp3 0.08 vs 0.85 | 0.31 / 0.47 / 0.42 |
| b1_ab29acf1 | neither | B | 0 | 13 | 79 | yes | 0.0 / 1.1 | ranker_wmean 0.05 vs 0.96, ranker_max 0.05 vs 0.96, ranker_min 0.05 vs 0.96 | 0.42 / 0.58 / 0.45 |
| b1_d741c252 | neither | B | 0 | 27 | 254 | yes | 0.0 / 13.13 | poolstruct_sa 0.01 vs 0.91, poolstruct_np_rank 0.20 vs 0.98, poolstruct_np 0.20 vs 0.98 | 0.39 / 0.50 / 0.76 |
| b1_d7b93ccd | neither | B | 0 | 14 | 38 | yes | 0.0 / 0.69 | frag2_llr 0.12 vs 0.71, frag2_llr_gap 0.12 vs 0.64, pop_pmid 0.47 vs 0.96 | 0.86 / 0.77 / 0.37 |
| b1_d8bb4dda | neither | A | 1-5 | 79 | 49 | no | 8.11 / 0.0 | ranker_wmean 0.00 vs 0.86, ranker_z 0.00 vs 0.78, ranker_score 0.00 vs 0.78 | 0.02 / 0.50 / 0.69 |

**What sank the 10.**
- **Six were already deep in S4's order** (S4 rank 64 to 220), where the ranker and fragment columns were against them.
- **The trees sank the other four:**
  - b1_6e7fa754 (S4 rank 2 → P 28): the analogue columns, against a pop-0 leader.
  - b1_ab29acf1 (13 → 79): the raw per-spectrum cosines.
  - b1_d741c252 (27 → 254): NP-likeness and the synthetic-accessibility (SA) score.
  - b1_d7b93ccd (14 → 38): frag2_llr and documentation.

**The 21 absent answers:** 16 are in "neither first" and 5 in "notebook first". The notebook ranks 8 of the 21 within
25, 5 of them at rank 1.

## Diagnosis

**Observation.**
- **On the 52, P loses a same-formula contest.** P's leader shares the answer's formula in 40 of the 47 lists where the
  answer is in P's 300.
- **Who sides with the answer on the 52:** our fragment family (0.70 against 0.26), S4's tier-weighted score
  (`ranker_score` 0.66, `order_score` 0.64) and the tier flag.
- **Who sides with P's leader:** the analogue family (0.70 against 0.21), the raw per-spectrum ranker cosines
  (`ranker_max` 0.72, `ranker_wmean` 0.70) and GLACIER (0.57 against 0.40).
- **Documentation splits evenly on the 52:** P's leader is more documented in 15 lists, less in 13, and equal at pop 0
  in 19.
- **On the 123 the families reverse.** Against the notebook's wrong guess, analogue (0.61), GLACIER (0.79), the ranker
  family (0.74) and documentation (0.61) favour the answer. Fragments favour the notebook's guess, 0.58 against 0.38.
- **S4's order favours the answer in both sets.** Even so, P's trees take the answer off S4's first place only 28
  times in 609 and put it there 127 times.

**Interpretation.**
- **The notebook's choices track our fragment-explanation evidence.** Our fragment family agrees with the notebook
  where the notebook is right (the 52) and where it is wrong (the 123). P's choices track spectral similarity: raw
  cosines, GLACIER and analogue relatives.
- **Leaning towards the notebook is a trade, not a gain.** Weighting fragment evidence more in isomer contests would
  win about 33 of the 47 head-to-heads on the 52 and lose about 57 of the 98 on the 123. That is consistent with fusion
  reading below P alone.
- **Documentation is not what loses the 52.** The public comparison's "more documented isomer" account fits about a
  third of these lists.
- **The family that most often decides against the answer is analogue.** The gap-ablate round found it is also the
  family that carries the test-like lists ([results/gap/ablate](../../gap/ablate/README.md)). Without it, the refs-0
  regrouped lists drop by −0.10 and the test-like board delta by −0.024 [−0.042, −0.007].

**Uncertainty.**
- **Small n.** These are 47, 98, 90, 123 and 328 lists, and a family share's interval spans about ±0.13 on 47.
- **Selection bias.** The comparisons are head-to-heads on lists selected by P's own verdict. Families that P weights
  heavily lean against the answer where P loses and for it where P wins. What carries information is a family that
  goes against P's verdict (fragments and S4's order on the 52) or that reverses across comparators (fragments on the
  123, against the notebook's guess).
- **The "33 against 57" trade** counts head-to-heads, not a counterfactual MRR.
- **Directions are P's own.**
- **One table only.** This is the ordinary class-2 table, where the dev answers are library molecules: the answer is
  tier A in 46 of 47 lists, so the tier flag favours it by construction. The regrouped tables were not read.
- **The notebook's lists are optimistic.** Its models trained on these spectra.

## Recommendation

**No candidate. The full decision is in [candidate.md](candidate.md).**
- Reweighting P's families has nothing safe to gain here:
  - The evidence that would win the 52 (fragments) loses more of the 123.
  - The evidence that loses the 52 (analogue, GLACIER) is what the earlier ablations showed carries the test-like
    lists.
  - Documentation is not the 52's sinker.
  - Protecting S4's first place would trade 28 lists against 127.
- **Not run:**
  - The regrouped tables.
  - Contributions per tree path (P's trees are read through within-list percentiles, not SHAP).
  - The 301 to 350 positions of S4's keep.
