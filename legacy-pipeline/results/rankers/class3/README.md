# class3: candidates for molecules in no database (item 12)

Branch `rankers-class3`, from `main` at `3bdb9ba` (4 November 2026). About a third of the hidden test is class 3 (the
structure is in no database) by the probes' arithmetic, and every pool-based method scores 0 there: the benchmark's
class-3 condition reads 0.000 for the current recipe. This branch generates candidates for such molecules by editing
the structures of their library analogues, scores them with evidence that needs no pool row, and inserts the best at
fixed slots after the pool's leader. The code is `predict/class3/` (shipped in `code.zip`), the scripts
`rankers/class3/`, the outputs `build/rankers/class3/`, the records this directory.

**In short** (written after the reads; every number names its file below).

- **The generator** edits the analogue search's 20 best library relatives by 134 biotransformations and their pairs
  (`predict/class3/edits.json`) at every site. With perfect retrieval it reaches 53.9 % of tier 2's answers and 20.7 % of
  tier 1's dev molecules, but **4.4 % of the gnps class-3 proxy** (`oracle_t*.json`). With the real analogues it reaches
  1,043 of tier 2's 3,172 answers, and on tier 1's dev set **15 of the 1,010 would-be-3 answers**, 205 of 894 would-be A
  and 15 of 242 would-be B.
- **The channel** (34 features without a pool row, XGBoost fitted out of fold on tier 2's class-3 condition) ranks the
  answer first among the candidates for 167 of the 235 dev molecules where it is generated. **Rule** (chosen on tier 2
  before the read): candidates at slots 2, 5 and 10 when P >= 0.02, no library gate.
- **Tier 1's dev read** (`read_c3.json`): class 3 **+0.0446 [+0.0389, +0.0504]** over the dev set, but **+0.0051 on
  would-be 3**, +0.0943 on would-be A, +0.0256 on would-be B. The cost is class 1 -0.0055, would-be A -0.0053, would-be B
  -0.0085, regrouped -0.0122 and -0.0125.
- **The extended board** at p3 0.3 and p2B 0.2 is **+0.0084 [+0.0065, +0.0105]**, so the pre-registered rule
  **adopts** the channel. With the would-be-3 group as the class-3 term it is **-0.0035 [-0.0050, -0.0018]**. At p3 0.1
  the board is about zero or negative for p2B >= 0.2.
- **Registered** as `merge_rerank_combined3_regroup_top300_poolstruct_class3_c3`, marked NOT A SUBMISSION CANDIDATE.
  Its end-to-end runs match the table readings by metric key in every one of 2,634 molecules under class 3, class 1 and
  class 2 (`skew_c3.json`).
- **CASMI 2022** (information): -0.0149 [-0.0191, -0.0107] on the 392 new molecules. CASMI has no class-3 molecule in the
  test's range, so this is pure cost.
- **Kaggle**: about 15 to 17 minutes for 400 molecules at CASMI's rate.
- **The user's decision**: whether the hidden test's class 3 looks like the would-be-A molecules read under class 3 (the
  channel gains) or like the gnps proxy (it costs). Only a board submission can tell.

## What was built

- **The edit table** `predict/class3/edits.json` (written by `rankers/class3/build_edits.py`; md5
  `dfb95bbc667b5f331ee3860b614ba641`): 134 edits, each a biotransformation in one direction ("add": the query is the
  relative plus the group; "remove": the relative minus it) with its formula change, exact mass and sites (158 reaction
  SMARTS in all). The families, each with its reverse:
  - the brief's list: methylation CH2 (O-, N-, aromatic N-, aromatic C-methylation, chain elongation at a terminal
    methyl), hydroxylation O (aliphatic and aromatic C-H, epoxidation, S-oxidation), methoxylation CH2O (aromatic),
    hydrogenation H2 (C=C and carbonyl reduction; the reverse: C-C desaturation of carbons without a heteroatom, alcohol
    oxidation), hydration H2O (C=C hydration; alcohol dehydration), acetylation C2H2O (O and N), hexose C6H10O5 (O- and
    aromatic C-glycosides), deoxyhexose C6H10O4, pentose C5H8O4 (pyranose and furanose), glucuronide C6H8O6, prenyl C5H8
    (aromatic C- and phenolic O-prenylation), sulfation SO3, carboxylation CO2 (aromatic; the reverse: decarboxylation);
  - the conjugations the gnps proxy suggests: N-acyl amides of a carboxylic acid with glycine, taurine, the other 19
    proteinogenic amino acids and ethanolamine; esters of a carboxylic acid with ethanol, ethylene glycol, glycerol and a
    hexitol; O-acyl esters of an alcohol or phenol with the saturated fatty acids C3 to C18 and palmitoleic, oleic and
    linoleic acid;
  - the plant acylations: malonyl, benzoyl, galloyl, cinnamoyl, p-coumaroyl, caffeoyl, feruloyl, sinapoyl, tigloyl.
  Pairs of two edits are drawn from the brief's 13 families only, never an edit with its own reverse (338 pairs; 472
  single and paired combinations with a mass change of at least 0.5 Da).
  Sources: the common mass differences of GNPS molecular networking and of phase I and II metabolism, the reaction classes
  of BioTransformer and MINE (`other_data.md` 5.8); every site pattern is written here and checked by
  `tests/test_class3.py` (each product changes the probe's mass by exactly its edit's, every "add" site applies to a
  probe, and every "add" edit is undone by its family's "remove" edit).
- **The generator** `predict/class3/generate.py`: for a molecule of neutral mass M and its library relatives (the
  analogue search's best, best first) with Delta = M minus the relative's exact mass from its structure, every edit or
  pair whose mass is within 5 ppm of M of Delta, applied at every match of every site (RDKit `RunReactants` on the
  relative with its stereochemistry removed); products sanitised, their exact mass checked against the relative's plus
  the edits' (1e-4 Da) and their charge against the relative's, written as canonical SMILES; at most 400 products per
  relative and edit (a pair carries at most 60 first-edit products into its second edit, in both orders). The product's
  composition is the relative's plus the edits', so its mass is within 5 ppm of M: the heavy-atom composition the
  precursor allows. Then one candidate per canonical SMILES with its provenance (relatives, edits, products of each), one
  per metric key, and the pool rows dropped (a candidate whose metric key or InChIKey first block is a key of a pool row
  at its mass that the run may propose; the benchmark's class 3 forbids the answers and their aliases, which are then not
  such rows).
- **The channel** `predict/class3/channel.py` and `predict/merge.py` (`channel_insert`, `channel_list`,
  `MergeRanker.smiles_gen`): per molecule the analogue scorer's analogues (`AnalogueScorer.find`, the search the
  re-ranker's analogue columns already run, reused through its cache), the first 20 with a SMILES as relatives, the
  generator's candidates (at most 300 by a pre-order: fewest edits, best relative, fewest products, then SMILES), 34
  features that read no pool row (provenance: relatives, edits, site specificity, the edit prior; the analogue scorer's
  Tanimoto terms; the contrastive ranker's score of the candidate's structure embedded as tier-B rows are, with its rank,
  z and gap among the candidates; frag2's fragment features among the candidates; NP-likeness and SA), a tree model's P
  (`ChannelModel`, the export format of `predict.rerank.TreeModel`), and the choice: by P descending, at or above a
  threshold, one per metric key, none a visible pool row, at most one per slot; a molecule with a library hit whose mean
  cosine reaches the merge's cutoff (a promoted leader) left alone when the rule gates on it. A variant's
  `rerank.class3` block runs it from `predict.rerank.Reranker.lists`, after the pool's list is deduplicated (read to 25
  plus the slots, so that the slots push the pool's last keys out); the channel's keys are `c3:<its canonical SMILES>`.
- **The tools**: `rankers/class3/oracle.py` (the reach with perfect retrieval), `dump.py` (the heavy job: analogues and
  library hits per tier and mask, and the CASMI queries), `table.py` (the candidate tables through the channel's own
  functions), `fit.py`, `rule.py`, `read.py`, `skew.py`, `register.py`, `run.sh` (one job under
  `rankers/poolprior/memory_watchdog.py`: 5 s samples, 36 GB, 8 python processes).
- **Shared files** (additive): `predict/scorers/analogue.py` (`find`, the search factored out of `score`, its analogues
  kept for the last context; the scores unchanged, `tests/test_analogue.py` passes), `predict/merge.py`,
  `predict/rerank.py` (the `class3` hook; without the block every variant's lists are as before), `deploy/kaggle.py`
  (`code.zip` ships `predict/class3/*.json`).

## The generator's reach with perfect retrieval (`oracle_t2.json`)

`rankers/class3/oracle.py --tier 2`: for each tier-2 molecule under its class-3 condition, the library molecules the
condition leaves visible whose exact mass differs from the answer's by an edit or pair of the table and whose Morgan
Tanimoto to the answer is at least 0.3 (the oracle's stand-in for the analogue search: it reads the answer's structure,
so it is a ceiling, never a reading), the best 30 of them; then the generator. Of 3,172 molecules, **1,708 (53.9 %)**
have the answer among the candidates, 1,405 of them through a single edit; 232 have no such relative. The candidates
number 47 per molecule at the median and 515 at the 90th percentile; the generator takes 0.077 s per molecule. The
edits that reach answers most often are demethylation (327 molecules), hydroxylation (297), dehydroxylation (289) and
methylation (286), then pairs of them with methoxylation and the sugars. Tier 1's reach is read after the tier-1
readings, as information.

## The training-tier fit and the rule (tier 2; committed before the tier-1 read)

**The analogue dump** (`rankers/class3/dump.py`, alone under the watchdog, 465 s, peak 16.9 GB of python resident set;
`jobs/dump.json`): tier 2's class-3 mask 122 s of analogue search for 3,172 molecules (3,118 with analogues, 100 each at
the median), its class-1 mask 120 s; tier 1's 57 s each; the CASMI queries 8 s.

**Tier 2's candidate tables** (`rankers/class3/table.py`, 6 processes; `jobs/cands_t2_class3.json`,
`jobs/cands_t2_class1.json`): under the class-3 mask 142,965 candidates for 2,023 of the 3,172 molecules (29 per
molecule at the median, 300 at most), **the answer among them for 1,043 molecules (32.9 %)**, against the oracle's 1,708
with perfect retrieval; 143 s wall, peak 8.9 GB (the pool's 1 ppm windows at the candidates' 2,285 masses held in the
main process with six workers).

**The fit** (`rankers/class3/fit.py --label c3`, `fit_c3.json`, 15 s): out of fold (5 molecule folds), AUC 0.968 over
the class-3 candidates; of the 1,043 molecules with the answer generated, the channel's P puts it first for 610, within
3 for 812 and within 5 for 883 (MRR within the candidates 0.700). The export (`build/rankers/class3/models/channel_c3.json`)
reproduces the booster to 4e-8. The trees split most on the ranker's rank among the candidates (19.6 % of the gain), the
fewest products of the candidate's relative and edits (19.4 %), the edit prior (11.1 %) and the ranker's gap (7.8 %).

**The rule** (`rankers/class3/rule.py --label c3`, `rule_c3.json`, the grid in `rule_grid_c3.json`, 131 s): **slots 2, 5
and 10, threshold 0.02, no library gate.** On tier 2 out of fold: class 3 0.1169 (the channel takes candidates for 46.7 %
of molecules), the cost class 1 -0.0074, class 2 -0.0108, regrouped -0.0126 (over poolstruct's 699 and 682 out-of-fold
molecules); board +0.0281. The grid is flat near its top: (2, 4, 6) at 0.02 reads 0.0281 too, (2, 5) 0.0279, the
thresholds 0.05 0.0272 to 0.0274; all 220 rules read above zero, the single slot 2 at 0.3 reads +0.0186 with a cost of
-0.0006 on class 1. The library gate lowers every board (it removes class-3 gains on molecules whose wrong library hit
reaches 0.7). This rule and model are what tier 1 reads; nothing below changes them.

## The readings (tier 1, dev set; `read_c3.json`)

`rankers/class3/read.py --label c3` (201 s, peak 3.3 GB), the rule and model committed before it (`b5ea68f`): poolstruct's
served tier-1 lists with the channel's candidates put in by `predict.merge.channel_list`, scored by the competition's
scorer, over the dev set (2,146 molecules; the final slice never read).

| reading | n | poolstruct | with the channel | difference [95 % interval] | molecules taking candidates |
|---|---|---|---|---|---|
| class 3, dev set | 2,146 | 0.0000 | 0.0446 | **+0.0446 [+0.0389, +0.0504]** | 27.8 % |
| class 3, would-be 3 | 1,010 | 0.0000 | 0.0051 | +0.0051 [+0.0025, +0.0084] | 20.3 % |
| class 3, would-be A | 894 | 0.0000 | 0.0943 | +0.0943 [+0.0810, +0.1067] | 37.8 % |
| class 3, would-be B | 242 | 0.0000 | 0.0256 | +0.0256 [+0.0124, +0.0397] | 21.9 % |
| class 1, refs >= 1 | 1,011 | 0.8880 | 0.8825 | -0.0055 [-0.0073, -0.0039] | 31.9 % |
| class 2, would-be A | 894 | 0.8579 | 0.8526 | -0.0053 [-0.0072, -0.0035] | 28.1 % |
| class 2, would-be B | 242 | 0.7607 | 0.7522 | -0.0085 [-0.0128, -0.0048] | 19.4 % |
| regrouped would-be B, counts kept | 232 | 0.6148 | 0.6026 | -0.0122 [-0.0173, -0.0078] | |
| regrouped would-be B, counts resampled | 232 | 0.5897 | 0.5772 | -0.0125 [-0.0177, -0.0080] | |

**The extended expected board** against poolstruct: 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped, the mean of
kept and resampled) + p3 d(class 3 over the dev set), joint bootstrap (1,000 resamples, seed 0):

| p3 \ p2B | 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| 0.1 | +0.0019 [+0.0011, +0.0027] | +0.0007 [-0.0002, +0.0016] | -0.0005 [-0.0018, +0.0007] | -0.0018 [-0.0035, -0.0001] |
| 0.2 | +0.0064 [+0.0051, +0.0077] | +0.0052 [+0.0039, +0.0066] | +0.0039 [+0.0024, +0.0056] | +0.0027 [+0.0008, +0.0047] |
| 0.3 | +0.0108 [+0.0091, +0.0128] | +0.0096 [+0.0078, +0.0116] | **+0.0084 [+0.0065, +0.0105]** | +0.0071 [+0.0049, +0.0095] |
| 0.37 | +0.0140 [+0.0118, +0.0163] | +0.0127 [+0.0105, +0.0151] | +0.0115 [+0.0092, +0.0139] | +0.0103 [+0.0078, +0.0129] |

With the would-be-3 group alone as the class-3 term (information, as pre-registered): **-0.0035 [-0.0050, -0.0019]** at
p3 0.3 and p2B 0.2 (interval [-0.0050, -0.0018] after the correction below).

**The rule's verdict: adopted** (the board at p3 0.3 and p2B 0.2 above zero with its interval above zero; the floors
class 1 -0.0055, would-be A -0.0053, would-be B -0.0085, regrouped -0.0122 and -0.0125, each >= -0.03).

**A correction after the read, before any end-to-end list was trusted.** The first end-to-end class-3 run (below) differed
from these tables in 2 of 2,634 molecules, only in the order of the channel's own candidates: the pool-row check read the
pool's keys at every candidate's mass of the whole tier in the table path and at the chosen candidates' masses in the
served path, and a key of the same InChIKey first block at another mass (another protonation state of a zwitterionic
phosphatidylcholine) counted in one path only. The check now counts a pool key only at the candidate's own mass, in both
paths (`predict.class3.generate.is_pool_row`, `tests/test_class3.py`); a row at another mass is not one the pool's window
proposes. The tables above are re-read with it (`read_c3.json`; the first read, committed in `b0d2261`, differed at the
fourth decimal: class 3 on would-be A +0.0944, class 2 on would-be A -0.0054, one answer at slot 5 now at slot 10; the
board at p3 0.3 and p2B 0.2 and the verdict unchanged); tier 2's rule, re-run with the correction, is the same rule with
the same readings (`rule_c3_poolfix_check.json`); the model and the rule are as committed.

**The generator's yield and the answer's rank** (the class-3 mask's candidates, dev set):

| group | molecules | with candidates | answer generated | answer ranked first by P | answer within 3 | molecules taking candidates | answer put in (slot 2 / 5 / 10) |
|---|---|---|---|---|---|---|---|
| would-be 3 | 1,010 | 332 | **15 (1.5 %)** | 10 | 11 | 205 | 11 (10 / 1 / 0) |
| would-be A | 894 | 472 | 205 (22.9 %) | 145 | 174 | 338 | 181 (162 / 14 / 5) |
| would-be B | 242 | 89 | 15 (6.2 %) | 12 | 13 | 53 | 13 (12 / 1 / 0) |

What it says:

- **When the generator reaches the answer, the channel finds it**: the answer is first by P for 167 of the 235 dev
  molecules where it is generated, and 205 of the 235 are put in, nearly all at slot 2. The model learned on tier 2
  transfers.
- **The gain is the would-be-A molecules', not the class-3 proxy's.** Under the class-3 condition a would-be-A answer is
  a known natural product whose library relatives (its glycosides, methyl ethers, hydroxylated congeners) are in the
  library, so one edit reaches it (22.9 %). The gnps proxy's molecules, the bile-acid esters and amides of the
  multiplex synthesis libraries, are reached for 1.5 %: their relatives are other conjugates of the same core with
  another alcohol or amine, which no edit of the table makes, and the condition hides every tier-1 molecule at once, so
  the proxy's own siblings in the gnps slice are out of the library too. Which of the two groups the hidden test's class
  3 resembles decides whether the channel gains or costs on the board (the user's decision, below).
- **The cost is the slots, as built**: the channel takes candidates for about 30 % of class-1 and class-2 molecules (the
  generator finds relatives one edit away from any library-rich molecule), and each insertion before the answer costs it
  one or more places: -0.005 to -0.009 on the documented groups, -0.012 on the regrouped would-be B.

## Tier 1's reach with perfect retrieval (`oracle_t1.json`, information, after the read)

`rankers/class3/oracle.py --tier 1` over the dev set (the oracle of tier 2's section: visible library relatives at Tanimoto
>= 0.3 to the answer, the best 30): the answer among the candidates for 444 of 2,146 molecules (20.7 %); **would-be 3: 44
of 1,010 (4.4 %)**, would-be A 362 of 894 (40.5 %), would-be B 38 of 242 (15.7 %). The channel's real yields (the
readings above: 15, 205 and 15) are a third to a half of these ceilings. For the gnps proxy the ceiling is the table,
not the retrieval: its answers are esters and amides of a bile-acid core with an alcohol or amine that no edit adds (the
multiplex synthesis libraries' combinatorial partners), and the condition hides the proxy's siblings in the gnps slice.

## CASMI 2022, as information (`casmi_c3.json`; logged in `results/benchmark/casmi2022/reads.log`)

`rankers/class3/read_casmi.py --label c3` (logged three times: the first read, then after each correction below; the
numbers are the last read's, which differ from the first only in the third decimal of three intervals): poolstruct's served CASMI lists (the base reproduces poolstruct's recorded
served read exactly) with the channel put in by the same rule and model, the analogues from the whole library (5 s of
search in the dump), nothing forbidden, every pool row dropped.

| group | n | poolstruct | with the channel | difference [95 % interval] | molecules taking candidates |
|---|---|---|---|---|---|
| new | 392 | 0.3622 | 0.3473 | -0.0149 [-0.0191, -0.0107] | 138 |
| new, would-be A | 202 | 0.4667 | 0.4495 | -0.0172 [-0.0237, -0.0107] | 76 |
| new, would-be B | 182 | 0.2622 | 0.2490 | -0.0132 [-0.0195, -0.0079] | 62 |
| new, would-be 3 | 8 | 0.0000 | 0.0000 | 0.0000 | 0 |
| new, AnalytiCon | 363 | 0.3440 | 0.3284 | -0.0155 [-0.0199, -0.0113] | 133 |
| new, eMolecules | 29 | 0.5905 | 0.5830 | -0.0075 [-0.0207, 0.0000] | 5 |
| in table | 105 | 0.8041 | 0.7942 | -0.0100 [-0.0169, -0.0041] | 30 |

The 8 would-be-3 molecules: 4 tiny eMolecules synthetics (87 to 139 Da, below the test's range), a C11H16O5 and three
AnalytiCon glycosides of 1,249 to 1,383 Da (above it). The generator reaches one answer, N-methyl-2-pyridone
(`c22_d731bc76`, decarboxylation plus methylation of a library relative), and ranks it first among its 5 candidates, but
at P 0.010, under the rule's 0.02, so nothing was put in; the two saponins get 300 candidates each without their answer.
CASMI has no class-3 molecule in the test's range, so it reads only the channel's cost: -0.015 on the new molecules,
larger than the tier-1 read's -0.005 to -0.009 on class 2, with candidates put in for 35 % of them (138 of 392).

## Yield and cost (`yields.json`, `jobs/`)

`rankers/class3/yields.py` (tier 1 over the dev set only):

| table | molecules | with candidates | answer among them | candidates per molecule (median / p90 / max) | laptop s per molecule |
|---|---|---|---|---|---|
| tier 2, class-3 mask | 3,172 | 2,023 | 1,043 | 29 / 239 / 300 | 0.218 |
| tier 2, class-1 mask | 3,172 | 2,060 | 1,125 | 28 / 231 / 300 | 0.217 |
| tier 1, class-3 mask (dev) | 2,146 | 892 | 235 | 18 / 147 / 300 | 0.075 (first build) / 0.093 (rebuilt) |
| tier 1, class-1 mask (dev) | 2,146 | 956 | 326 | 19 / 154 / 300 | 0.083 / 0.102 |
| CASMI 2022, served (all 496) | 496 | 332 | 91 | 62 / 300 / 300 | 0.362 / 0.428 |

The rows are the tables the readings use (tier 1's and CASMI's rebuilt with the served path's relative SMILES, the
end-to-end section). The seconds per molecule are the table builds' worker seconds of generation and features plus the
main process's structure encoder and InChIKeys, over every molecule of the set (with or without candidates): the first
builds ran 6 workers on an otherwise idle machine, the rebuilds 12 workers beside another agent's jobs, which inflates
worker seconds. The edit combinations that
make tier 2's answers most often, with the candidates each makes (`by_combination`): demethylation 160 answers of 830
candidates, methylation 158 of 4,240, hydroxylation 157 of 5,974, dehydroxylation 130 of 1,935, demethoxylation +
methylation 104 of 2,476, demethylation + methoxylation 103 of 4,018, hydrogenation 79 of 755, hydroxylation + methylation
77 of 18,301, dehydrogenation 73 of 2,309. The removing edits are the specific ones (a relative with one more methyl,
hydroxyl or sugar than the answer has few sites to remove it from); the adding edits and the pairs make most of the
candidates and the edit prior and the site count (`products_min`) are what the trees use to discount them.

## Kaggle

The channel runs inside the re-ranker after the analogue scorer, whose search it reuses (no second library search). Its
own cost on the laptop: 0.075 to 0.093 s per molecule on tier 1, 0.218 on tier 2, **0.362 to 0.428 on CASMI's natural
products** (the most candidates per molecule; the yield table's two builds); in the end-to-end class-3 run the channel's whole step (the analogues' reuse, generation,
features, the structure encoder, the pool reader at the chosen candidates' masses and the choice) took 552.9 s for the
three conditions of 2,634 molecules (`results/rankers/runs_merge_rerank_combined3_regroup_top300_poolstruct_class3_c3.json`,
`class3_s`; 181.5, 189.9 and 181.5 s per condition in the log, 0.070 s a molecule). At
the brief's factor 6 for 400 molecules: **about 15 to 17 minutes at CASMI's rate (870 to 1,030 s), 3 to 9 minutes at
tier 1's and tier 2's**, against poolstruct's 5,870 s kernel (`results/kaggle/README.md`, v16): well inside the 9 hours. GLACIER is not run
on the channel's candidates; its bound at v15's 108 ms per simulation on Kaggle: the 3 inserted candidates of 400
molecules are 1,200 simulations, about 130 s; 10 per molecule about 430 s. Memory: the channel adds the edit table, the
model (both under 1 MB, in `code.zip`) and one molecule's candidates at a time; the end-to-end runs peaked as poolstruct's
do (below). The registered variant needs no new dataset: its kaggle block is poolstruct's (`mass-spec-glacier`,
`mass-spec-analogue`).

## End to end and the skew check (`skew_c3.json`)

`benchmark/baselines.py --methods merge_rerank_combined3_regroup_top300_poolstruct_class3_c3 --pool build/pool/pool.parquet
--pool-tiers AB --label-suffix @poolAB_c3 --tiers 1 --processes 3 --conditions class3 class1 class2` (this branch's
fragment links and key cache; GLACIER on its 4 threads and default cache, every one of its simulations cached), the
served path with the registered variant over all of tier 1 (a consistency check, not a reading:
`results/benchmark/merge_rerank_combined3_regroup_top300_poolstruct_class3_c3@poolAB_c3_t1_*.scores.json`): class 3 MRR
0.051 over the 2,634 molecules (hit@25 0.109), class 1 0.706, class 2 0.689 (poolstruct's own run read 0.7128 and 0.6960
over the same molecules, `results/rankers/poolprior/README.md`); the channel put in 1,470, 1,348 and 1,229 candidates
under the three conditions. **`rankers/class3/skew.py`: 0 of 2,634 molecules differ from the table readings' lists by
metric key under each of the three conditions** (under class 3 one list differs as text only: two tautomers of one
metric key, the served key's naming then, now `c3:<SMILES>`).

Two corrections came out of the first end-to-end runs, each a train/serve skew in the table path, neither touching the
model or the rule (tier 2's training tables are as committed):
- **the pool-row check** (the readings' note: a pool key counts only at the candidate's own mass);
- **the relatives' SMILES**: the tables read them from the pool's in_library rows, the served path from the ranker's tier-A
  pool cache (`build/ranker/pool_A.parquet`, the kernel's copy), which also holds the library molecules whose tier-A row has
  no in_library flag: among the analogues' first 40, 54 rows of 45 tier-1 molecules (class-3 mask), 48 of 40 (class-1 mask),
  14 of 13 CASMI molecules and 175 of 114 tier-2 molecules. The tier-1 and CASMI tables were rebuilt from the served source
  (`table.py`'s `relative_smiles`) and every reading above re-read on them: no reading changed at the fourth decimal
  (`read_c3.json`; class 1's share of molecules taking candidates 31.85 % to 31.75 %, would-be 3 with candidates 332 to
  331). Tier 2's training tables keep the narrower source: 114 of its 3,172 molecules saw up to their 20th relative from a
  set lacking those molecules.

## Jobs, memory and time (`logs/`: `pipeline.log` and the 5 s memory traces, byte-identical copies)

| job | seconds | peak of the job's process tree |
|---|---|---|
| the analogue dump (`dump.py`, tiers 2 and 1, three masks, CASMI) | 465 | 16.9 GB |
| tier 2's tables (class-3 mask, class-1 mask; 6 workers) | 143, 138 | 8.9, 9.2 GB |
| tier 1's tables, CASMI's (first build; 6 workers) | 51, 50, 56 | 6.4, 6.6, 7.6 GB |
| tier 1's tables and CASMI's rebuilt (12 workers, without the logger) | 30, 32, 39 | not traced |
| fit, rule, read | 15, 131, 201 | 1.3, 1.4, 3.3 GB |
| end to end, class 3, killed by the 8-process cap (7 workers) | 147 | 19.0 GB |
| end to end, class 3, killed by the 8-process cap (6 workers) | 782 | 19.7 GB |
| end to end, class 3 (3 workers) | 1,082 | 19.2 GB |
| end to end, class 3, class 1, class 2 (3 workers, after the pool-row correction) | 1,686 | 23.8 GB |

No job came near the 36 GB limit.

## Pre-registered rules (written and committed before any tier-1 read)

### What is fixed now

- The edit table (md5 above), the generator's settings (20 relatives, 300 candidates, pairs on, 5 ppm), the 34
  features, the model's recipe (`rankers/class3/fit.py`: XGBoost `binary:logistic`, eta 0.05, depth 4,
  min_child_weight 5, subsample and colsample 0.8, 300 rounds, seed 0; 5 molecule folds, seed 0; the edit prior a
  target encoding smoothed with 20 pseudo-candidates, nested inside each training fold), the rule grid and its criterion
  (`rankers/class3/rule.py`), the readings and the adoption rule below. A change to any of them after the analogue dump
  is allowed only on tier 2's evidence, before the tier-1 read, and is recorded here with its reason.
- **One candidate per read**: one model and one rule are read on tier 1, once; nothing is tuned on a tier-1 reading.
  The final slice (`benchmark/frozen/final_slice_t1.txt`, md5 `17a8b76f9649527754297aaee448260f`) is never read; every
  would-be-3 molecule is in the dev set.

### The training tier

Tier 2 under its class-3 condition (3,172 COCONUT molecules; the molecule and its aliases hidden from the pool, its
spectra from the library): its class-3-mask candidate table (`cands_t2_class3.parquet`) trains the model out of fold;
its class-1-mask table gives the class-1 cost. `rankers/class3/rule.py` reads every rule of its grid on tier 2 out of
fold (slots (2), (3), (5), (2, 3), (2, 4), (2, 5), (3, 6), (2, 3, 4), (2, 4, 6), (2, 5, 10), (3, 6, 10); thresholds 0,
0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6; the library gate on and off): class 3 over all 3,172 molecules (1/slot
when the channel puts the answer in, the pool's list holding none), the cost on class 1, class 2 and the regrouped lists
from the out-of-fold positions of poolstruct's own stacked run (`build/rankers/poolprior/oof_combined3_regroup_top300_
poolstruct.parquet`, model "stacked": 699 molecules, 682 regrouped) moved down by the channel's candidates chosen under
each condition. **The rule with the highest 0.19 d(class 1) + 0.28 d(class 2) + 0.2 d(regrouped) + 0.3 d(class 3) on
tier 2 is the rule read on tier 1** (ties: fewer slots, then the higher threshold). If no rule's tier-2 board is above
zero, nothing is read on tier 1 and that is recorded.

### The tier-1 read (`rankers/class3/read.py`)

The base is poolstruct (`merge_rerank_combined3_regroup_top300_poolstruct`, the last submitted recipe, public 0.404),
its served lists from its end-to-end run (`build/benchmark/submissions/..._poolstruct@poolAB_pp_t1_<condition>.csv`);
the channel's lists are those lists with the chosen candidates put in by `predict.merge.channel_list`, the function the
served path calls; both scored by the competition's scorer. Over the dev set (2,146 molecules):

- class 3: the class-3 condition's lists, over the dev set, and separately over its would-be-3 (1,010), would-be-A and
  would-be-B molecules; with the generator's yield (the answer among the candidates), the answer's rank by P, how many
  molecules took candidates and at which slot the answer sits;
- the cost: class 1 over the molecules with a reference spectrum, class 2 over would-be A and over would-be B, the
  regrouped would-be B (counts kept and resampled: poolstruct's export on the regrouped tables, the answer's position
  moved down by the class-2 choice);
- each paired against poolstruct with a 95 % bootstrap interval; **the extended expected board** 0.19 d(class 1) +
  0.28 d(would-be A) + p2B d(regrouped, the mean of kept and resampled) + p3 d(class 3 over the dev set), at p3 0.1, 0.2,
  0.3, 0.37 and p2B 0, 0.1, 0.2, 0.3, with a joint bootstrap (`rankers.realistic.joint_bootstrap`, 1,000 resamples, seed
  0); the same with the would-be-3 group as the class-3 term, as information.
- **The adoption rule: the channel is adopted if its board at p3 0.3 and p2B 0.2 is above zero with its 95 % interval
  above zero, and its differences on class 1 (refs >= 1), would-be A, would-be B and both regrouped readings are each
  >= -0.03.**

### After the read

- **Adopted**: registered by `rankers/class3/register.py` as `merge_rerank_combined3_regroup_top300_poolstruct_class3_<label>`
  (poolstruct's variant with the `class3` block; the model moved into `predict/class3/`), its `submission` string
  beginning "NOT A SUBMISSION CANDIDATE: do not submit"; submissions are the user's decision. Then the end-to-end runs
  (`benchmark/baselines.py ... --tiers 1`, the class-3 condition first, then class 1 and class 2, each alone under
  `run.sh`) and `rankers/class3/skew.py`: the end-to-end lists against the table readings' lists, molecule by molecule;
  a differing molecule is train/serve skew.
- **Not adopted**: the export stays in `build/rankers/class3/models/`; the class-3 condition is still run end to end
  once, through a variant written by `register.py --temporary` into the working tree and never committed, as the
  end-to-end reading of class 3 and its skew check; class 1 and class 2 are not run end to end.
- **CASMI 2022, as information** (after the tier-1 read, logged in `results/benchmark/casmi2022/reads.log`): the 392
  new molecules with poolstruct's served lists (`build/rankers/poolprior/casmi/submissions/..._poolstruct_served.csv`)
  and the channel put in by the same rule and model (the analogues from the whole library, nothing forbidden), per group
  of `benchmark/casmi2022.py` with paired intervals; the 8 would-be-3 molecules and the 29 eMolecules synthetics named.
- **Kaggle**: the laptop seconds per molecule of the channel (generation, features, the ranker's structure encoder,
  the choice; the analogue search is the analogue scorer's, already in the kernel) times 6, for 400 molecules.

## Registration

`rankers/class3/register.py --label c3` (`40d0179`), as the pre-registered rule says for an adopted channel:
**`merge_rerank_combined3_regroup_top300_poolstruct_class3_c3`** in `predict/merge_params.json`, inserted right after its
base so that every other variant keeps its place: poolstruct's variant (its rerank block, scorers, model and kaggle block
unchanged) plus `rerank.class3`: the model `predict/class3/channel_c3.json` (md5 `081a3e65eee36d5b9e2a52a4b822484d`, 300
trees over the 34 features, with the edit prior's table), slots 2, 5 and 10, threshold 0.02, no library gate, 20
relatives, 300 candidates, pairs on. Its `submission` string begins **"NOT A SUBMISSION CANDIDATE: do not submit"** with
the reasons (the gain is the would-be-A molecules' read under the class-3 condition; the gnps proxy's board term is
negative); `tests/test_class3.py::test_registered_variant_is_marked_not_a_candidate`. `tests/test_twostage.py`'s
unchanged-lists test skips the class3 variants, which change the lists by design. Submissions are the user's decision.

## Deviations, choices and notes

- **The pool-row check was corrected after the read** (the readings' note): a key counts only at the candidate's own
  mass. Fourth-decimal changes; the board, the verdict, the rule and the model unchanged.
- **The end-to-end runs ran with 3 worker processes**, not the 7 the coordinator named: the first two class-3 runs were
  killed by the watchdog's cap of 8 python processes (7 workers, the main process and multiprocessing's resource tracker
  made 9; then two pools at once made 14), both far below the memory limit (peaks 19.0 and 19.7 GB). The user then lifted
  the caps; raising the watchdog's process cap was refused by the session's permission classifier, so the runs kept the
  watchdog unchanged (5 s, 36 GB, 8 processes) and fitted under it with 3 workers. Their logs:
  `build/rankers/class3/logs/e2e_class3_killed{,2}.log` and the memory traces beside them.
- **The tier-2 table jobs peaked at 8.9 GB**, above the 8 GB of a light job: the pool's 1 ppm windows at the candidates'
  masses in the main process with six workers; they ran when the machine was free.
- **No GLACIER on the channel's candidates** (optional in the brief): the base variant's GLACIER (4 threads, its default
  cache) runs as before on the pool's candidates.
- **The class-3 board term is over all dev molecules under the class-3 condition**, as the brief's "class-3 reading";
  the would-be-3-only term is reported beside it and is negative. The test's class 3 resembles neither group for sure.
- **Tier-1 counts are over the dev set only**; the committed copies of the tier-1 table records drop their all-molecule
  answer count (the final slice was never read). The end-to-end runs score all of tier 1 as every skew check does (a
  consistency check, not a reading).
- **The library gate is off** in the chosen rule: tier 2's grid read every gated rule lower (a wrong library hit at 0.7
  takes the slot from class-3 molecules whose relatives are good).

## What is left

1. **The class-3 proxy needs another edit**: the gnps proxy's answers are bile-acid (and other acid) cores conjugated to
   an alcohol or amine their relatives do not carry. A partner-swap edit (hydrolyse a relative's ester or amide, re-form
   it with partners taken from the visible library's own conjugates) would reach them; tier 1's oracle says the present
   table reaches 4.4 % of them even with perfect retrieval.
2. **The cost is the slots on molecules the pool already answers**: a gate that predicts class 3 (the pool leader's
   evidence against the channel's best P, the analogue's similarity at the query's own mass) would keep the class-3 gain
   and cut the 30 % of class-1 and class-2 molecules that take candidates now; it needs a training set with both classes
   per molecule (tier 2's class-2 and class-3 tables are that).
3. **GLACIER on the channel's top candidates** (about 130 s on Kaggle for 3 per molecule) as a feature, and the MINE and
   multiplex libraries (`other_data.md` 5.4, 5.8) as pools of class-3 hypotheses.
4. **A board check** decides whether the hidden test's class 3 resembles the would-be-A reading (+) or the gnps proxy (-);
   the registered variant is not a submission candidate until the user says otherwise.

## Review (4 November 2026, before the merge into main)

- **The analogue refactor leaves the scores unchanged, now with a record.** The claim above rested on
  `tests/test_analogue.py`, which never compares against the scorer as it was before `find` was factored out.
  `rankers/class3/analogue_unchanged.py` (added in review) scores one sample with the analogue scorer of main at `507e1fb`
  (whose `predict/scorers/analogue.py` is the base's, `3bdb9ba`) and of this branch, rankers/score.py's path with its writes
  redirected outside `build/`: CASMI's first 20 new molecules (the whole library visible), tier 1's first 12 molecules of the
  `_top300` table under class 1 and the first 30 under class 2. All 18,348 rows and 12 columns are bit-identical
  (`analogue_unchanged.json`, `equal: true`).
- The registered variant's `submission` string quotes the first read (would-be A -0.0054, would-be A under class 3
  +0.0944, the would-be-3 board's interval [-0.0050, -0.0019]); `read_c3.json` after the pool-row correction reads -0.0053,
  +0.0943 and [-0.0050, -0.0018]. Fourth-decimal, left as registered.
- The CASMI read was made three times (each logged in `reads.log`), the tier-1 dev read three times on the same model and
  rule, each after a train/serve correction of the table path; the board and the verdict did not change. Information only.
- "What was built" names `run.sh`'s watchdog limits (36 GB, 8 processes) as they were; since 4 November 2026 the
  watchdog only logs (`AGENTS.md`).
