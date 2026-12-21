# CASMI 2022 as a held-out read (3 November 2026)

Branch `data-casmi2022`, from `main` at 316e881. Item 8 of the review of 3 November: the CASMI 2022 challenge data,
downloaded on 23 October (`data/casmi2022/`, MassFormer's copy of the 500 challenges, CC BY 4.0) and never mapped.
This page: the mapping of the answer key to the runs' scans, what the copy records of the instrument and energies,
the cleaning of the mapped scans as a held-out source, the classification of the 497 structures, the pre-registered
rule of the read (`rule.md`, committed before any run), the reads of the two finals and two anchors, and what is left.
Every number names the file it comes from; the scripts are `clean/casmi2022.py`, `scripts/casmi2022_classify.py` and
`benchmark/casmi2022.py`.

**In short.** 499 of the 500 key rows map to scans (6,153 of them, the chromatographic peak of each compound;
`results/clean/casmi2022_mapping.json`). 392 of the 497 structures are outside the cleaned table and 391 of those outside
MassSpecGym as well, so for them neither the contrastive ranker nor GLACIER nor the trees has seen the answer: the most
test-like labelled set the project has (`classification.json`). The copy carries no instrument or energy; it is Thermo
Orbitrap data with up to three fragmentation patterns per precursor (`data/casmi2022/SOURCE.md`). The reads (section 6): on
the 392 new molecules the submitted final S1 scores 0.331, 0.450 on the 202 in COCONUT or biology-linked and 0.214 on
the 182 PubChem-only ones, against about 0.85 and 0.58 for the same classes on the dev set; the in-table molecules read
0.83 as class 1 and 0.81 as class 2 (79 of them are the ranker's training molecules). The dev set over-reads class 2 by
about 0.4 on molecules nobody has seen, which is where the board's level comes from. S1 minus combined3 is +0.034 on the
new molecules (+0.108 PubChem-only, −0.032 COCONUT and linked), the trade the board showed. Nothing was admitted into the
library and no variant changed.

## 1. The mapping (`clean/casmi2022.py`; `results/clean/casmi2022_mapping.{json,csv}`)

The archive holds 130 runs' MSPs with every MS2 scan (82,922: precursor m/z, retention time, scan number; polarity in
the run's name) and the key's 500 rows (run, retention time, theoretical precursor m/z, adduct, InChIKey, SMILES). A key
row's scans are the scans of its run within 10 ppm of its precursor and 0.2 min of its retention time; the apex is the
scan of the largest total ion current and the kept scans are those with at least a tenth of the apex's.

How the window was chosen (measured on the archive before the rule was fixed; `casmi2022_mapping.json`, `rows`):

| what | value |
|---|---|
| key rows with a scan within 10 ppm in their run | 500 of 500 |
| nearest such scan's retention-time offset: median / p90 / p99 / max | 0.007 / 0.051 / 0.068 / 0.341 min |
| apex offset from the key's retention time: p90 / max (matched rows) | 0.054 / 0.170 min; 3 rows above 0.1 min |
| rows matched / unmatched | 499 / 1 (row 393, `A_M18_negPFP_03`, nearest scan 0.34 min away) |
| scans within 10 ppm per row: median / p90 | 24 / 119 (the DDA re-triggers the mass through the run) |
| scans within the window per row: median / p90 | 20 / 35 |
| scans kept per row: p10 / median / p90 / max | 5 / 10 / 23 / 45 |
| span of the kept scans: median / p90 | 0.078 / 0.196 min (the peak's body) |
| kept scans in all / apex scans | 6,153 / 499 |
| measured minus theoretical precursor m/z, median | −1.2 ppm (the key's m/z is theoretical) |

MassFormer's own preprocessing of these files matches at 0.005 Da and 0.1 min and keeps the one scan of the largest
summed intensity (`SOURCE.md`); a 0.1 min window would miss three of the apexes here, and one scan per compound throws
away the other fragmentation patterns (next paragraph), which is why the mapping keeps the peak.

**The scans of one precursor are not replicates.** Within a key row's kept scans the cosine to the apex scan (0.01 Da
bins, square-root intensities) is below 0.5 for 947 of the 5,654 non-apex scans, in 229 rows. Looking at them, the
scans rotate through distinct fragmentation patterns in strict order: key row 10 (`E_M86_posPFP_01`, m/z 472.2092) has
44 kept scans alternating A, B, C, A, B, C, where A's base peak is m/z 289.108 with few fragments, C's is 172.063 with
120 peaks, and B is between. That is what a method cycling several collision energies per precursor produces. Clustered
by average linkage at a cosine of 0.75, the kept scans of a row fall into 1 to 3 clusters of two or more scans for 445
of the 499 rows (0 for 48 rows with weak signal, 4 or more for 6), and within a cluster the cosine to its strongest
scan is 0.92 at the median (0.79 at p10). The copy records no energy, so the levels are kept as separate observations
with the energy null; the three-cluster structure is what the query set below samples.

## 2. Instrument and energies (`data/casmi2022/SOURCE.md`, "Instrument and energies")

Not in this copy. Thermo, Orbitrap family, by the `.raw` files and Thermo's native scan ids; MassFormer's preprocessing
hard-codes `inst_type = "FT"` and `frag_mode = "HCD"` and leaves the energy unknown; the MassIVE record MSV000089239
(PI Oliver Fiehn, CC0) lists the instrument as "Unknown". The organisers' pages (fiehnlab.ucdavis.edu/casmi), the
MassIVE file server (where the mzML would give the model and the per-scan energy), casmi-contest.org/2022 and the
MassFormer article could not be reached from the session that looked. The cleaning therefore stores `instrument_type`
"Orbitrap (Thermo; model not recorded in this copy)", class Orbitrap, activation HCD by the class rule, energies null
with units "unknown". A PFP column and a 10-minute gradient, by the run names and retention times.

## 3. The cleaning (`clean/clean_source.py casmi2022`; `results/clean/casmi2022.json`, `build/clean/casmi2022.parquet`)

The source `casmi2022` is registered in a new group, `held`: cleaned through the same seven conversions and reported like
every source, never combined into `combined.parquet` (`clean/combine.py` reads the `yes` and `flagged` orders only), so
the library, the Kaggle dataset and the benchmark's reference sets are untouched. 6,153 records read, 6,153 rows kept:
no structure, adduct, precursor or peak drop; `[M+FA-H]-` maps to `[M+CH2O2-H]-`; every row within 20 ppm of its structure
and adduct (the scans' own m/z); validation passes; 496 molecule keys (the unmatched row's molecule has no spectrum);
adducts [M+H]+ 2,445, [M-H]- 1,659, [M+CH2O2-H]- 671, [M+Na]+ 573, [M+NH4]+ 547, [M+Cl]- 258.

**What admission would add** (the user's decision; not done): 6,153 spectra, 392 new molecules (none of which has a
public spectrum in the cleaned table), and for the 105 molecules the table already holds 15 (molecule, adduct) pairs it
lacks; 15 of those 105 have no library row of any of their CASMI adducts. Admitting it also makes the 392 new molecules
library molecules, which is what removes them as a held-out set, and the combine step's deduplication would merge the
within-level replicates (cosine ≥ 0.99).

## 4. The 497 structures (`scripts/casmi2022_classify.py`; `molecules.csv`, `classification.json`)

| set | molecules |
|---|---|
| structures (InChIKey first blocks) / metric keys | 497 / 497 (27 metric keys differ from the first block) |
| in train.parquet | 103 |
| in the cleaned table (train plus the admitted sources) | 105; their library rows 1 to 724, median 16 |
| of those: the contrastive ranker's training molecules / benchmark molecules / validation molecules | 79 / 26 / 0 |
| in MassSpecGym, any split, by metric key or first block (GLACIER's rule) | 66 |
| outside the cleaned table ("new") | 392: AnalytiCon 363, eMolecules 29 |
| new and outside MassSpecGym (honest for the ranker, GLACIER and the trees alike) | 391 |
| new, by would-be class: A (COCONUT or biology-linked) / B (PubChem only) / 3 (in neither) | 202 / 182 / 8 |
| new, in the pool / in COCONUT / in PubChem / biology-linked | 384 / 183 / 377 / 172 |
| new, inside the test's mass range 157 to 1,159 Da | 374 (the 8 would-be-3 molecules: 7 are outside the range, the pool stops there; one C11H16O5 is in no database) |

Two things stand out. The AnalytiCon natural products are half tier A and half tier B (177 and 182): a natural-product
vendor's catalogue is largely PubChem-only, like the test's "hypothesised natural products and analogs". And the in-table
molecules are mostly ranker-training molecules (79 of 105), so their class-2 reading is leaked for the ranker; their
class-1 reading is the honest one.

## 5. The query set (`benchmark/casmi2022.py build`; `queries.json`, `build/rankers/casmi2022/`)

Per key row the strongest scan of each of the three largest similarity clusters (section 1), as a molecule's energy
levels; raw peak lists in `test.parquet`'s schema, the scan's measured precursor m/z, `instrument_type` "Orbitrap",
energies null. 1,092 spectra of 496 molecules (the unmatched row's molecule has none and scores 0): 1, 2 or 3 spectra
per key row for 102, 201 and 196 rows; 13 / 31 / 102 peaks per spectrum at p10 / median / p90; positive 667, negative
425; [M+H]+ 353, [M-H]- 211, [M+Na]+ 160, [M+CH2O2-H]- 155, [M+NH4]+ 154, [M+Cl]- 59. The in-table subset
(`queries_in_table.parquet`): 228 spectra of 105 molecules.

Differences from the hidden test to keep in mind: Orbitrap, not timsTOF; no energies, so the ranker's energy token is
"unknown" and GLACIER's energy is its fixed 35 eV as always; replicate levels of one acquisition rather than the test's
listed energies; the key's adducts are six of the test's ten.

## 6. The reads (`benchmark/casmi2022.py score`; `reads.json`, `reads.md`, `<method>_<condition>.per_molecule.csv`)

Run once each under the rule (`rule.md`; the chain `runs/chain.sh`, its stamps `runs/chain.log`, the records
`runs/<method>_<condition>.json`): the served condition through `predict/run.py` with the full cleaned library, the AB
pool, the kernel's `pool_counts.parquet`, the shipped checkpoint and tier-A embeddings, 8 processes, 4 torch threads,
GLACIER on 4 threads with its default cache (S1 1,085 s, of which GLACIER 859 s for 19,879 simulations; combined3 213 s
on S1's cache; `merge_prior` 57 s; `cosine_padded` 13 s, tier A); the hidden condition through the driver on the 105
in-table molecules with every library row of their keys masked. MRR@25 with the 95 % bootstrap interval; hit@1, hit@25
and the formula of the top guess follow in `reads.md`.

**The new molecules, served** (392 outside the cleaned table: class 2 for the 384 the pool holds, class 3 for 8):

| group | n | S1 | combined3 | S4 `merge_prior` | `cosine_padded` | the dev reading it sits beside |
|---|---|---|---|---|---|---|
| new | 392 | **0.331** [0.296, 0.369] | 0.297 [0.258, 0.334] | 0.198 [0.169, 0.229] | 0.040 | |
| new, would-be A | 202 | 0.450 [0.399, 0.504] | 0.481 [0.428, 0.531] | 0.326 [0.278, 0.378] | 0.077 | S1 on the GLACIER-clean dev set: about 0.85 |
| new, would-be B | 182 | 0.214 [0.168, 0.262] | 0.106 [0.072, 0.141] | 0.064 [0.041, 0.090] | 0.000 | the regrouped would-be B: about 0.58 |
| new, would-be 3 | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0 by construction (7 of the 8 are outside the pool's mass range) |
| new, GLACIER-clean | 391 | 0.329 | 0.295 | 0.196 | 0.040 | |
| new, AnalytiCon | 363 | 0.312 | 0.271 | 0.174 | 0.031 | |
| new, eMolecules | 29 | 0.569 | 0.621 | 0.492 | 0.153 | |
| new, mass < 348 | 159 | 0.214 | 0.207 | 0.118 | 0.012 | |
| new, mass >= 348 | 233 | 0.411 | 0.359 | 0.253 | 0.059 | |

S1 minus combined3, paired over the same molecules: new +0.034 [+0.015, +0.053]; would-be A −0.032 [−0.055, −0.009];
would-be B +0.108 [+0.079, +0.139]; AnalytiCon +0.041; eMolecules −0.053 [−0.109, −0.004]; mass >= 348 +0.052, mass
< 348 +0.008 [−0.020, +0.036].

**The in-table molecules** (105; 79 of them the ranker's training molecules):

| condition | n | S1 | combined3 | S4 | `cosine_padded` | the dev reading |
|---|---|---|---|---|---|---|
| served (class 1: their other public spectra visible) | 105 | 0.827 [0.761, 0.887] | 0.815 | 0.816 | 0.804 | class 1 over molecules with references: about 0.86 |
| served, GLACIER-clean | 40 | 0.797 | 0.799 | 0.774 | 0.757 | |
| hidden (class 2; leaked for the ranker) | 105 | 0.809 [0.743, 0.869] | 0.817 | 0.664 | 0.195 | would-be A: about 0.85 |
| hidden, GLACIER-clean | 40 | 0.747 | 0.782 | 0.638 | 0.264 | |

S1's hidden reading by the ranker's role: training molecules 0.784 (79), benchmark molecules 0.888 (26). S1 minus
combined3, hidden: −0.007 [−0.025, +0.010].

**What the reads say.**

- **The dev set over-reads class 2 by about 0.4 on molecules nobody has seen.** On the 202 new would-be-A molecules,
  natural products in COCONUT or biology-linked with no public spectrum anywhere, S1 reads 0.450 where the GLACIER-clean
  dev set reads about 0.85 for the same class; on the 182 PubChem-only ones 0.214 against the regrouped 0.58. The
  hidden condition shows the same thing from the other side: the 105 in-table molecules, 79 of them the ranker's own
  training molecules, read 0.809 as class 2, in line with the dev set. The dev set's class-2 molecules are library
  molecules and the ranker has learned them; CASMI's new molecules are what the hidden test's class 2 looks like. The
  board's level (0.387 against a dev-implied 0.49, the review's diagnosis) has the same cause.
- **Recall is not the problem on tier A, ordering is.** For the new would-be-A molecules the answer is within 25 for
  86 % of S1's lists (hit@25 0.861; rank 1 for 59 of 202, ranks 2 to 5 for 68, 6 to 25 for 47, missed for 28) and the
  top guess has the right formula for 98 %. On tier B the list holds the answer for 53 % (85 of 182 missed), so there
  both recall and order are short.
- **The regrouped training transferred as the board said.** S1 beats combined3 by +0.108 on the PubChem-only molecules
  and loses −0.032 on the COCONUT and linked ones, +0.034 over all new molecules: the trade the dev set predicted, at a
  size the board's +0.028 agrees with. On these 392 molecules the implied tier-B share is 46 % (182 of 392), which is
  what the AnalytiCon catalogue looks like; the test's share is the board's question, not this set's.
- **Class 1 holds.** Served, the in-table molecules read 0.83 against the dev set's 0.86, with every method within
  noise of each other; the library side is not where the test's loss is.
- **Heavier molecules are easier** (0.411 from 348 Da against 0.214 below), the opposite of the first pipeline's
  reading on tier 1 (`benchmark/README.md`): the small ones sit in crowded PubChem windows. The eMolecules compounds (29)
  read far above the natural products (0.569 against 0.312), with wide intervals.
- These reads chose nothing and are not to be read again with changed settings; a candidate final should be read here
  once, like the final slice, if the user adopts the set for that purpose.

## 7. The driver's check (`check_<method>.json`)

`benchmark/casmi2022.py check` runs the driver without a mask on the 105-molecule subset and compares every list with
`predict/run.py`'s served submission for the same molecules: S1 0 of 105 molecules differing (0 first guesses),
combined3 0 of 105. The hidden reads therefore come from the serving path's computation with only the library mask
added, as the rule required.

## 8. Deviations and notes

- The window and the ion-current floor were chosen on the archive's own distributions before the rule was fixed
  (section 1); nothing was tuned on a reading.
- The organisers' documentation could not be reached; the instrument class is an inference from the file format,
  recorded as such, and the energies are null. If the mzML on MassIVE becomes reachable, its scan filters would give the
  model and the per-scan energy, and the three levels could be labelled.
- `scripts/casmi2022_classify.py` computes the MassSpecGym keys in memory (30,221 of its 31,602 SMILES were not in the
  scorer's key cache) and writes nothing under `build/` except its own directory.
- The driver `benchmark/casmi2022.py run` is not the serving code; it reproduces `predict.run.predict_merge` with one
  addition, the library mask. The served condition was read through `predict/run.py` itself, and the driver's unmasked
  lists were checked equal to it (section 7).

## 9. The recall diagnostic (`rankers/casmidiag/diagnostic.py`; `recall_diagnostic.{json,md}`, `recall_diagnostic.per_molecule.csv`)

Branch `casmi-diagnostics`, 4 November 2026. Where each of the 392 new molecules' answers is lost along the pipeline,
from the whole-list positions table (`rankers/casmidiag/tables.py positions`: the served path of the submitted scope
with every window candidate kept, S4's order to the end of the list, `build/rankers/casmidiag/rerank_casmi_topall.parquet`,
1,238,646 rows of 391 molecules; one new molecule has no usable spectrum and reads 0 everywhere; `tables.json`),
the served reads of S1 and poolstruct (section 6) and GLACIER's score table on the features table (section 10). The
stages, one per molecule: no usable spectrum (nothing is searched); not in the pool; in the pool but outside the window
(the answer's mass error against the molecule's consensus mass beyond 5 ppm for a tier-B row or 10 ppm for a tier-A
row); in range but absent from the list; in the list but below S4's position 300 (the re-ranker never sees it); within
300 but re-ranked out of the 25; within 25.

S1 (`merge_rerank_combined3_regroup_top300`), counts (share of the group):

| group | n | no usable spectrum | not in pool | outside window (mass) | in range, absent | in list, below 300 | within 300, out of 25 | within 25 |
|---|---|---|---|---|---|---|---|---|
| new | 392 | 1 (0.003) | 8 (0.020) | 1 (0.003) | 0 | 51 (0.130) | 60 (0.153) | 271 (0.691) |
| would-be A | 202 | 1 (0.005) | 0 | 0 | 0 | 3 (0.015) | 24 (0.119) | 174 (0.861) |
| would-be B | 182 | 0 | 0 | 1 (0.005) | 0 | 48 (0.264) | 36 (0.198) | 97 (0.533) |
| would-be 3 | 8 | 0 | 8 (1.000) | 0 | 0 | 0 | 0 | 0 |
| AnalytiCon | 363 | 1 (0.003) | 4 (0.011) | 1 (0.003) | 0 | 51 (0.141) | 60 (0.165) | 246 (0.678) |
| eMolecules | 29 | 0 | 4 (0.138) | 0 | 0 | 0 | 0 | 25 (0.862) |

The molecule without a usable spectrum is `c22_6da78093` (JCZHPSVJKBHAGR, C41H66O12, would-be A, AnalytiCon): its only
key row, 393 (`A_M18_negPFP_03`, [M+FA-H]-), is the one the mapping left unmatched, its nearest scan within 10 ppm
0.34 min from the key's retention time against the 0.2 min window (section 1, `results/clean/casmi2022_mapping.csv`), so
it has no query and is absent from the positions table. The one would-be-B answer outside the window, `c22_0dd750a3`, is
a tier-B row at 7.04 ppm in a 941-row window that takes no fill.

poolstruct (`merge_rerank_combined3_regroup_top300_poolstruct`) differs only in the last two stages: new 48 (0.122)
out of 25 and 283 (0.722) within; would-be A 19 (0.094) and 179 (0.886); would-be B 29 (0.159) and 104 (0.571).

The reach and the positions (the answer's position in S4's whole list; the median over the molecules named):

| group | n | in list | within 25 / 100 / 300 / 500 | median position: all in list / within 300 but out of 25 (S1) / below 300 | answer mass error, ppm: median abs / p90 abs / beyond 5 / beyond 10 | window size median / p90 / max | with a library hit |
|---|---|---|---|---|---|---|---|
| new | 392 | 383 | 224 / 289 / 332 / 344 | 17 / 108 / 795 | 1.26 / 2.21 / 12 / 0 | 2,318 / 7,319 / 22,329 | 310 |
| would-be A | 202 | 201 | 166 / 189 / 198 / 199 | 5 / 78 / 2,931 | 1.27 / 2.29 / 6 / 0 | 2,252 / 6,585 / 11,818 | 154 |
| would-be B | 182 | 181 | 58 / 100 / 133 / 144 | 77 / 125.5 / 788 | 1.24 / 2.13 / 6 / 0 | 2,504 / 8,063 / 22,329 | 151 |

GLACIER's reach (`glacier_cos` not NaN on the answer's row of the features table: the answer within the first 100, its
heavy-atom composition occurring twice or more among them, and a spectrum GLACIER simulates): of the 289 answers
within 100, 123 are in a simulated group (would-be A 78 of 189, would-be B 45 of 100); the simulator never sees the
other 166.

Notes. The 8 would-be-3 molecules are the ones outside the pool; one of them has a pool row of its metric key under
another InChIKey block at position 122 of its list (an alias), which the stage rule counts as "not in pool" because the
molecule's own key is not. Five would-be-B answers with a mass error between 5 and 10 ppm are in their lists
(`recall_diagnostic.per_molecule.csv`, `answer_ppm`, `answer_source`, `answer_tier_b`): four through the 10 ppm fill window
(`answer_source` fill), and one, `c22_7c5e5dff` (6.99 ppm, position 47), as a tier-A pool row of its metric key within the
10 ppm tier-A window; 44 of the 48 would-be-B answers below 300 are window rows, 4 fill rows; 180 of the 181 would-be-B
answers in a list are tier-B rows, the exception being `c22_7c5e5dff`.

**What the losses point to.** For would-be B the pool and the window are not the loss: 181 of 182 answers are in the
list and the mass errors are at 1.2 ppm. The loss is S4's order over windows of a median 2,500 rows: 48 answers
(26 %) sit below position 300, at a median position of 788, where no re-ranker reaches them, and 36 more (20 %) are
within 300 but the trees leave them out of 25, from a median position of 125.5. Both halves are the ranker's score plus
the documentation prior failing to lift an undocumented tier-B structure above thousands of tier-B rivals; the levers
are the order of the whole window (a formula-level scorer before the cut, a stronger ranker: the leak-free simulator
or a cross-encoder), not the window's width or the pool: the scope-500 experiment on branch `rankers-scope500` reached
11 more of these answers (144 against 133) and the trees did not place them. For would-be A the loss is ordering
within reach: 24 answers within 300 but out of 25 against 3 below 300; and GLACIER, the isomer evidence, sees fewer
than half of the reachable answers (78 of 189) because its formula-group rule needs a same-composition rival among the
first 100 and a positive-mode spectrum. The would-be-3 molecules are a pool question only: candidates for molecules in
no database.

## 10. The feature tables (`rankers/casmidiag/tables.py features`; `rankers/score.py --external casmi`; `rankers/casmidiag/read_casmi.py`; `tables.json`, `tables_check.{json,md}`)

The re-ranker's candidate table of the new molecules at the submitted scope, so that any exported model is read on
CASMI without a 12 GB serving run: `build/rankers/casmidiag/rerank_casmi_top300.parquet` (S4's first 300, keep 350,
class 2: nothing to hide; `predict.rerank.FEATURES`, `composition`, `is_answer`; 109,379 rows of 391 molecules, 45
lists shorter than 300, 332 answers in the table, md5 in `tables.json`), with `key_smiles_casmi.parquet` and
`candidate_metric_keys_casmi.parquet` (the shared metric-key files plus 64,599 keys they lacked) for the
one-guess-per-metric-key rule. The score tables of frag2, glacier (G 100), analogue and poolstruct on it are
`build/rankers/<scorer>/scores_casmi_top300.parquet` (`rankers/score.py --scorer <s> --external casmi`, a table outside
the tiers: every library row visible, condition class2, GLACIER's default cache); every fragment and every GLACIER
simulation came from the served runs' caches (0 fragmented now, 0 simulated), as the lists are the served ones.

**The serving-equality check** (`tables_check.{json,md}`, logged in `reads.log`): S1 and poolstruct read on the tables
through `benchmark.merge_rerank.order_key` with the dedup rule give exactly their served reads, 0 of 392 molecules
differing for each (S1 0.3311, poolstruct 0.3622 on the new molecules; the paired difference +0.0311 [+0.0169,
+0.0454] as section 6's read). From here `rankers/casmidiag/read_casmi.py --models <labels> --name <stem> [--model
LABEL=PATH] --log "<what>"` reads any export against both, per group, with paired intervals; every read is appended to
`reads.log`.

Memory and time, every job alone under the watchdog (`build/rankers/casmidiag/memory_<job>.log`; AGENTS.md): the
positions build 17.6 GB in 328 s (279 s of it keying 539,789 candidate SMILES), the features build 18.5 GB in 56 s,
analogue 14.9 GB in 20 s, glacier 3.3 GB, frag2 1.5 GB, poolstruct 2.5 GB, the control reads 1.6 GB; none killed.

**Review of sections 9 and 10 (4 November 2026, `casmi-diagnostics (review)`).** Appended by the branch's reviewer.
Checked against the files: the stage counts and median positions reproduced from the positions table, `diag_molecules`
and the served per-molecule files by a script of the reviewer's own, with ten molecules checked by hand across the
stages; the serving-equality check rerun (0 of 392 differing for S1 and poolstruct); the tables' counts against
`tables.json`. No reading changed. What the review changed in these sections, and why:

- **The stage "no usable spectrum".** `rankers/casmidiag/diagnostic.py` sent the one new molecule without a query
  spectrum, `c22_6da78093`, to "outside window (mass)", because it has no mass error at all; it now has its own stage
  (the molecules of `diag_molecules.parquet` are the ones with a usable spectrum), and `recall_diagnostic.{json,md}` and
  `recall_diagnostic.per_molecule.csv` are regenerated (commit `2884016`; the per-molecule file gains the column
  `usable_spectrum`, and that molecule's two stages are its only other change). Section 9's table moves that molecule:
  "outside window (mass)" becomes 1 for the new molecules (was 2), 0 for would-be A (was 1) and 1 for AnalytiCon (was 2);
  the would-be-B molecule outside the window is a real mass loss. The diagnostic now takes its commit stamp before
  writing its records, which made every run `-dirty` before.
- **The fill sentence of the notes.** Four of the five would-be-B answers between 5 and 10 ppm are fill rows; the fifth
  is a tier-A pool row of its metric key in the 10 ppm tier-A window (`recall_diagnostic.per_molecule.csv`).
- **The median position of 126** in "What the losses point to" is the table's 125.5.
