# c3-temporal, experiment 2: the class-3 channel on the as-of-T panel

The rule is `rule.json`, committed in `7c399f6` before any stage of this experiment labelled a candidate. The code is
`benchmark/class3_temporal/read.py`. The panel is experiment 1's frozen `panel.json` (sha256 in `panel_manifest.json`),
and only its dev part is read here.

## Method

Each molecule is read in four steps.

1. **Retrieval.** The served path's analogue search (`AnalogueScorer.find`, called as `rankers/class3/dump.py` calls
   it) runs on the molecule's frozen query spectra (at most 16). It searches the library rows the view leaves visible.
   - The spectra are the cleaned table's rows, written in `test.parquet`'s schema and never cleaned again.
   - Tier 1's query rows are the cleaned table's rows in the same way: 300 of 300 sampled rows have identical peaks,
     intensities, precursor and adduct.
   - Under loo, the search covers the whole library and the molecule's own keys are dropped from its analogue list,
     which leaves at most 99 analogues instead of 100.
2. **Candidates and features.** `rankers/class3/table.py`'s own worker functions run the generator on the first 20
   analogues that have a SMILES and keep at most 300 candidates. The 34 features follow, and the ranker's four columns
   are computed in the main process from the query embeddings and the structure encoder (torch at 4 threads, as in
   `table.py`).
3. **The channel's P and the choice.** P comes from `predict/class3/channel_c3.json`, unchanged. The rule is the
   registered one:
   - slots 2, 5 and 10;
   - P of at least 0.02;
   - one candidate per metric key;
   - no pool row that the view leaves visible at the candidate's own mass (the molecule's own keys are never one);
   - no library gate.
4. **Scoring.** The reciprocal rank is 1/slot when a chosen candidate is the answer by metric key and heavy-atom
   composition, and 0 otherwise. The pool's own list cannot hold the hidden answer.

Reach means the answer is among the scored candidates. Rank given reach is the answer's rank by P. Intervals are a 95 %
bootstrap over generic Murcko scaffold clusters (2,000 resamples, seed 0).

## Readings (`read.json`; per molecule `per_molecule.csv`)

The MRR is **exposure-affected**: 881 of the 906 dev molecules were not held out of the contrastive ranker's training,
and four of the channel's 34 features are the ranker's. The "ranker neutralised" column sets those four to NaN; it is
information, not a candidate. Intervals are 95 %, clustered by scaffold.

| group (dev) | view | n | channel MRR | ranker neutralised | reach | answer first by P, given reach | answer put in (slot 2 / 5 / 10) |
|---|---|---|---|---|---|---|---|
| **headline** | **asof** | 733 | **0.138 [0.113, 0.164]** | 0.106 [0.084, 0.129] | **38.7 % [32.3, 45.4]** (284) | 177 | 236 (183 / 45 / 8) |
| headline | exact | 733 | 0.138 [0.113, 0.164] | 0.106 | 38.7 % | 177 | 236 |
| headline | loo | 733 | 0.228 [0.205, 0.252] | 0.168 | 60.0 % [54.0, 65.8] (440) | 287 | 400 |
| all | asof | 906 | 0.152 [0.126, 0.176] | 0.123 [0.101, 0.144] | 40.2 % [33.9, 46.3] (364) | 246 | 311 (255 / 46 / 10) |
| all | exact | 906 | 0.152 [0.126, 0.176] | 0.123 | 40.2 % | 246 | 311 |
| all | loo | 906 | 0.229 [0.205, 0.250] | 0.179 | 58.5 % [52.8, 63.7] (530) | 364 | 485 |
| NP-like | asof | 764 | 0.147 [0.119, 0.174] | 0.115 | 40.6 % | 197 | 259 |
| not NP-like | asof | 142 | 0.178 [0.131, 0.234] | 0.170 | 38.0 % | 49 | 52 |
| timsTOF | asof | 49 | 0.094 [0.038, 0.181] | 0.082 | 20.4 % (10) | 9 | 10 |
| multiplex | asof | 42 | 0.360 [0.285, 0.417] | 0.326 | 81.0 % (34) | 28 | 31 |
| not multiplex | asof | 864 | 0.142 [0.119, 0.164] | 0.114 | 38.2 % | 218 | 280 |
| tier 1 (not ranker-exposed) | asof | 25 | 0.064 [0.003, 0.219] | 0.052 | 16.0 % (4) | 3 | 4 |

The documented (4) and enveda-180 (3) strata are too small to read; they are in `read.json`.

**Asof and exact are identical** in every group to four decimals. Only 164 post-T library molecules lie outside the panel
(experiment 1), and none of them changes a chosen candidate; only 5 more molecules get candidates under exact (624
against 619). **Loo, the exact-identity condition one molecule at a time, reads +0.09 higher** in MRR (0.228 against
0.138 in the headline), with intervals that do not overlap.

## The comparison with tier 1, as registered

The tier-1 dev readings under the class-3 condition (`results/rankers/class3/README.md`, `read_c3.json`) are:
- would-be A: +0.0943, reach 22.9 %;
- would-be 3: +0.0051, reach 1.5 %;
- would-be B: +0.0256, reach 6.2 %.

Their perfect-retrieval ceilings are 40.5 %, 4.4 % and 15.7 %.

- **The headline MRR under asof (0.138 [0.113, 0.164]) lies above the span [+0.0051, +0.0943]**, with its interval
  excluding +0.0943 (`read.json`, `verdict`). Its reach, 38.7 %, is within a factor of 2 of would-be A's 22.9 %.
- **By the registered criterion, the panel therefore disagrees with the tier-1 proxies.** It reads the class-3 channel
  higher than even would-be A.
- **The model transfers.** When the answer is generated, the channel puts it first by P for 246 of 364 dev molecules.
  On tier 1 it did so for 167 of 235.

## Consistency with the board (`read.json`, `board_consistency`)

Tier C's coverage is the share of dev answers that are multiplex-library structures:
- 42 of 906 (4.6 %) over the dev part;
- 31 of 764 among the NP-like;
- 0 in the headline, by construction.

The implied bound on tier C's class-3 gain is 4.6 % × 0.374 = 0.017. At p3 0.3 that is 0.005 on the board, under the
0.03 noise floor. The panel is consistent with the board's tier-C reading (public 0.401 against 0.404).

This check sees only the `data/gnps_multiplex` FILTERED partitions. The panel's fatty-acyl conjugate series (below)
are of the same synthetic kind but are not in those files. The board has never seen the channel itself, so it cannot
confirm or refute the panel's +0.14.

## Power (`read.json`, `power`)

Under asof, the per-molecule standard deviation of the reciprocal rank is 0.214 in the headline (0.222 over all dev),
and the scaffold clustering's design effect is 2.66 (3.06). Resolving a class-3 difference of 0.03 at 80 % power and a
two-sided 5 % level then needs:
- **about 1,070 headline molecules** against a base scoring 0 (1,320 over all dev);
- **about 2,130** for two channels with uncorrelated per-molecule differences (2,640 over all dev).

Correlated channels need fewer. Between two uncorrelated channels, the dev headline (733) resolves about 0.05 and the
whole headline (1,040) about 0.04: 2.80 × 0.214 × √2 × √(2.66 / n).

## What the panel's reading is made of (`posthoc.json`; post hoc, information only)

These groups were chosen after `read.json` and experiment 1's `describe.json` were read, and are not in the rule.

| group (dev, asof) | n | channel MRR | ranker neutralised | reach |
|---|---|---|---|---|
| fatty-acyl conjugates (N-acyl amino acids and amines, fatty-acid esters) | 447 | 0.207 [0.178, 0.231] | 0.156 | 58.6 % |
| not fatty-acyl | 459 | 0.099 [0.075, 0.121] | 0.092 | 22.2 % |
| headline, ring-containing | 420 | 0.105 [0.054, 0.148] | 0.084 | 27.1 % |
| headline, not fatty-acyl | 350 | 0.095 [0.067, 0.126] | 0.087 | 21.4 % |
| **headline, ring-containing, not fatty-acyl** | **327** | **0.076 [0.048, 0.109]** | 0.068 | **17.4 %** |
| timsTOF | 49 | 0.094 [0.038, 0.181] | 0.082 | 20.4 % |
| tier 1 (not ranker-exposed) | 25 | 0.064 [0.003, 0.219] | 0.052 | 16.0 % |

- **The excess over would-be A is the fatty-acyl series'.** Chain-homologue edits (CH2 and the fatty-acyl conjugations
  of the edit table) reach 58.6 % of them, and the ranker separates the homologues well. Most of the ranker
  neutralisation's loss (0.207 to 0.156) is there.
- **The remaining molecules read like tier 1's would-be A, or just under it.** That covers the ring-containing,
  non-fatty-acyl headline (0.076, reach 17.4 %), the timsTOF molecules (0.094) and the exposure-free tier-1 members
  (0.064). All three lie inside the tier-1 span.
- **The ranker's features add little outside the fatty-acyl series** (0.076 to 0.068). The exposure therefore matters
  less there.

## The registered recommendation rule, and the recommendation

The rule (`rule.json`) has three conditions, all met:
1. **Size.** The dev headline has at least 150 molecules: it has 733.
2. **The board.** The panel is consistent with the tier-C reading: implied board 0.005.
3. **A different view.** Asof differs from loo, by experiment 1's median `nn_lib` (0.923 against 0.973) and reach
   (58.1 % against 74.3 %), and by this read's MRR, whose intervals do not overlap. The panel also disagrees with the
   tier-1 proxies.

**The rule's verdict is therefore "recommend as a standing class-3 evaluation, asof, T 2024-01-01".**

**My recommendation is to modify, not adopt as is.** The verdict rests on a headline that is half synthetic
fatty-acyl conjugate series (experiment 1, `describe.json`). They are GNPS uploads of the same kind as the multiplex
products, which the board showed are not the test's class 3 in visible numbers. They make the channel look better than
on any tier-1 group.

The modified panel should:
- keep the time split (the deposition CID, the aliases and the as-of-T view, which hides the cohort at once);
- exclude the fatty-acyl conjugate families from the headline by the SMARTS families of `describe.py`, or require a
  ring system;
- prefer timsTOF spectra.

A modified headline was defined here only after the dev read, so it must be read once on the **confirmation part**,
which this session never read. It holds about 140 ring-containing, non-fatty-acyl headline molecules if the dev
proportion holds. That is too few to resolve 0.03, so the panel adds a third class-3 group beside would-be A and
would-be 3, not a decisive one. The **view** should be asof: it equals exact here, and it is the definition that stays
right when later cutoffs leave more siblings outside the panel. The **T** should be 2024-01-01. 2023-07-01 adds 223
molecules (1,517) at the cost of a smaller hidden cohort; 2024-07-01 leaves 444.

## Limits

- **Exposure.** The channel's MRR is exposure-affected for every molecule but the 25 tier-1 members. Neutralising the
  ranker's four features lowers the headline from 0.138 to 0.106, but the trees were fitted with them, so this is not
  an exposure-free reading.
- **Spectra.** The query spectra are mostly QTOF and Orbitrap, with one spectrum at the median; the test has timsTOF
  spectra in several adducts. The timsTOF stratum (49) reads 0.094.
- **The clusters.** The bootstrap clusters by generic Murcko scaffold, and an acyclic molecule is its own cluster.
  Acyclic chain-homologue series (355 of 906 dev molecules are acyclic) are correlated but resampled as independent,
  so the intervals of the fatty-acyl groups are too narrow.
- **Cost not read.** Only class 3 is read. The channel's cost on class-1 and class-2 molecules (tier 1: -0.005 to
  -0.012) is not part of this panel.
- **Loo is approximate.** It reuses the all-visible search with the molecule's own key dropped (at most 99 analogues).
  The molecule's own rows could take prefilter slots, which can only lower loo's reading.
