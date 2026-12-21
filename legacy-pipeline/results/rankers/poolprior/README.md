# poolprior: the pool's evidence and the candidate's own structure as re-ranker features (3 November 2026)

Branch `rankers-poolprior`, from `main` at `316e881`. Item 9 of the review of 3 November: the pool computes a dozen link
flags, PubChemLite's annotation categories and an organism lineage per structure, and the trees see only the tier flag,
`pop` and `n_taxa`; and nothing in the feature table says what a candidate's structure looks like before a spectrum is
read. The scorer `predict/scorers/poolprior.py` adds both, as two column groups that are also served as two selection
scorers (`predict/scorers/poolevid.py`, `predict/scorers/poolstruct.py`) so that the stacked test reads each alone. The
scripts are `rankers/poolprior/`, the outputs `build/rankers/poolprior/`, the records this directory.

**In short** (written after the reads; every number below names its file). Three candidates were stacked on S1 under a
rule committed first: the pool evidence alone (E), the structure priors alone (S), both (B). **E and B fail badly** (board
delta at a tier-B share of 0.2: -0.055 and -0.041; class 1 and would-be A each down 0.10 to 0.14): the trees learn the
flags from tier 2's construction, where 94 % of the answers are COCONUT compounds because tier 2 *is* COCONUT, and tier
1's documented answers, only 46 % of them in COCONUT, pay for it. **S passes by a noise-sized margin** (+0.0089 [+0.0035,
+0.0146] at 0.2; would-be A +0.010, class 1 -0.005, both within noise; regrouped +0.029 kept and +0.042 resampled), all
of it on the regrouped reading, which every benchmark set flatters for a structure prior. By the rule it is registered as
`merge_rerank_combined3_regroup_top300_poolstruct` (skew 0 molecules differing on every condition; S1's lists unchanged on
2,634 of 2,634 molecules under all six conditions) and marked **NOT A SUBMISSION CANDIDATE**: whether NP-likeness is worth
anything on the hidden test, whose scope includes analogs and synthetic molecules, only a board check can say, and that
is the user's decision. The finals stay S1 and combined3. Substance-record counts were skipped, for the reason E gives.
**The CASMI 2022 held-out read** (the coordinator's follow-up, "The CASMI 2022 held-out read" below; branch
`integrate-poolprior-casmi`): on the 392 molecules outside the cleaned table, none selected by database membership, S
reads 0.362 against S1's 0.331, +0.031 [+0.017, +0.045]; on the 182 PubChem-only ones +0.048 [+0.029, +0.068], which
**matches** the dev regrouped gain of +0.035; on the 202 COCONUT or linked ones +0.017 [-0.003, +0.039]. E's dev loss
on the documented molecules does not reappear there (would-be A -0.018 [-0.050, +0.013]) because 90 % of CASMI's new
would-be-A answers are COCONUT compounds, like tier 2's; it reappears where it should, on the 29 eMolecules synthetics
(-0.174) and the 105 in-table molecules (-0.066). The structure prior is the one candidate that gains on every new
group and loses nowhere outside noise; its registered variant stays not a submission candidate, and the board check
stays the user's call.

## What was built

- **The scorer** (`predict/scorers/poolprior.py`, 52 columns `poolprior_*`):
  - **The pool evidence** (30 columns) of the candidate's tier-A pool row, from the shipped table
    `build/rankers/poolprior/kaggle_dataset/poolprior_tierA.parquet` (`rankers/poolprior/build_table.py`; the manifest
    `poolprior_tierA.json`, copied here): the pool's 13 link flags beyond the tier (`in_coconut`, `in_taxonomy`,
    `in_pathway`, `in_pubchemlite`, `in_chebi`, `in_norman`, and the identifier flags ChEBI, DrugBank, HMDB, KEGG, LIPID
    MAPS, MetaboLights, Metabolomics Workbench; never `in_library`, the flag every benchmark answer carries and no
    hidden-test class-2 answer can, `docs/merges/merge_reranker.md`); PubChemLite's eleven annotation categories as the CSV
    counts them (`lite_agrochem`, `lite_biopathway`, `lite_drugmedic`, `lite_food`, `lite_pharmaco`, `lite_safety`,
    `lite_toxicity`, `lite_knownuse`, `lite_disorder`, `lite_identification`, `lite_normansle`); and the taxonomy
    lineage from PubChem's `taxonomy2cid` joined to `taxonomy2info`: the distinct organisms linked to the structure in
    each kingdom (`taxa_plant` Viridiplantae, `taxa_animal` Metazoa, `taxa_fungi`, `taxa_bacteria` with Archaea,
    `taxa_other`: viruses, protists, algae) and the distinct data sources linking it (`taxa_src`: LOTUS, NPASS, FooDB,
    HMDB, KNApSAcK, NP Atlas, ...), per InChIKey first block over every CID of the block (`build/pool/pubchem.parquet`),
    else by the row's CID.
  - **The structure priors** (22 columns) of the candidate's SMILES, RDKit, cached per SMILES: `np` (Ertl's
    natural-product-likeness, RDKit Contrib `NP_Score`, the function `benchmark/build.py` cuts the gnps slice with), `sa`
    (the synthetic-accessibility score, Contrib `SA_Score`), `heavy`, `rings`, `arom_rings`, `fsp3`, `stereo` (potential
    stereocentres), `hbd`, `hba`, `halogen`, `has_f`, `has_s`, `has_p`, `n_atoms` (nitrogens), `sugar` (frag2's glycosidic
    residues: hexose, deoxyhexose, pentose, uronic acid), `rdbe`, `o_c`, `n_c`, `h_c`; then `np_rank` (1 = the highest),
    `np_z` and `np_gap` (to the best other candidate) within the molecule's list, NaN without a rival. NaN throughout for
    a SMILES RDKit cannot read.
- **The tier reaches the scorer** (the leakage trap of the brief). In a regrouped table the retiered answer is a tier-B row
  whose key still carries its true flags in `pool.parquet`; read by key, the evidence columns would mark it as the only
  documented, biology-linked tier-B row of its list, which is the membership artefact the regrouped reading exists to
  remove. So `predict.scorers.MoleculeInput` gained an optional field `tier_b` (each candidate's tier as the list holds
  it: the `tier_b` feature of `predict.rerank.FEATURES`), filled by `rankers/score.py` from the candidate table's
  `tier_b` column and by `predict/rerank.py`'s `Reranker.extra_features` from the feature matrix at serving (the same
  column), so that the tables and the served path agree by construction. The scorer gives every evidence column 0 for a
  row held as tier B (a real tier-B row has no flag by the pool's definition), NaN for a tier-A key the table lacks,
  and refuses a list without tiers rather than read the pool's own tier (`tests/test_poolprior.py`:
  `test_retiered_row_gets_zero_evidence`, `test_score_table_passes_the_tables_tier`, `test_reranker_passes_the_rows_tier`).
  Every other scorer ignores the field; a fixture table without the column passes None.
- **The two selections**: `poolevid` (the 30 evidence columns, `poolevid_*`) and `poolstruct` (the 22 structure columns,
  `poolstruct_*`), the same code choosing a group. Their score tables are poolprior's columns renamed
  (`rankers/poolprior/derive.py`, manifests naming the source table and its md5), which is what scoring them would
  compute (`test_selections_equal_the_full_scorer_and_order_invariance`, `test_derived_tables_are_the_renamed_columns`).
- **The Kaggle dataset** `mass-spec-poolprior` (`build/rankers/poolprior/kaggle_dataset/`: the table, 11.7 MB, and
  `dataset-metadata.json`), to be declared in a registered variant's kaggle block beside `mass-spec-glacier` and
  `mass-spec-analogue`; the scorer finds it with `find_input` as the analogue scorer finds its structures. Not uploaded
  (no Kaggle on this branch).
- `rankers/poolprior/run.sh`: the stages (`table smoke t1 t1r t1rs t2 t2r derive report stack_both stack_evid
  stack_struct compare verdict`), each logged under `build/rankers/poolprior/logs/`.

## The tier-A table (`poolprior_tierA.json`)

Built in 15 s from the pool's 1,140,414 tier-A rows. Coverage against the pool's own flags: 191,293 of the 195,000
`in_taxonomy` rows have a lineage (181,482 by block, 9,811 by the row's CID; 0 rows have a lineage without the flag);
411,063 of the 411,707 `in_pubchemlite` rows have a category (363,160 by CID, 47,903 by block; 0 without the flag). Rows
with an organism per kingdom: plants 98,997, animals 81,473, fungi 33,772, bacteria 21,361, other 12,801. The 1,143,952
NCBI taxa map to plant 381,957, animal 399,299, fungi 70,538, bacteria 60,870, other 231,288.

## Pre-registered rules (written and committed before any tier-1 read)

### The selection bias, stated first

Every benchmark answer is natural-product-like by construction: tier 2 is COCONUT membership, tier 1's gnps slice was cut
at NP-likeness above 0 and its np and tb slices are known natural products (`benchmark/README.md`), while the tier-B
decoys of a 5 ppm window are mostly synthetic (`results/pool/README.md`: enveda-180's screening compounds are tier B).
The structure priors therefore separate answers from decoys on every benchmark reading, the regrouped ones included (a
retiered answer keeps its structure), by more than they can on the hidden test, whose answers are "confirmed natural
products, hypothesised natural products, natural product analogs, and synthetic molecules that might plausibly occur in
nature" (`other_data.md`, section 3). The evidence columns are flattered the way `pop` and `n_taxa` are, which the
regrouped training rows and the resampled regrouped reading correct for; the structure priors have no such correction in
the benchmark. **The rule below can adopt a candidate for registration; the board check is the user's, and a candidate
with the structure priors is never a submission candidate on this branch's evidence alone.**

### The candidates (built before the rule's read)

Three stacked runs, each S1's recipe exactly as `results/rankers/scope/README.md` records it with one scorer appended
(`rankers/poolprior/run.sh`, stages `stack_both`, `stack_evid`, `stack_struct`):

```
rankers/stack.py --scorers frag2 glacier analogue <scorer> --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300 \
    --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_<scorer> --export
```

| candidate | scorer appended | columns | label |
|---|---|---|---|
| **E** | `poolevid`: the pool evidence alone | 30 | `combined3_regroup_top300_poolevid` |
| **S** | `poolstruct`: the structure priors alone | 22 | `combined3_regroup_top300_poolstruct` |
| **B** | `poolprior`: both | 52 | `combined3_regroup_top300_poolprior` |

The exports go to `build/rankers/poolprior/models/`, not `predict/`, so that nothing ships in `code.zip` unless registered.
XGBoost at S1's 12 threads (the brief's one exception to the 8-process cap), so the recipe is S1's exactly; the control of
`results/rankers/frag3/README.md` showed the thread count changes nothing.

### The read and the adoption rule

`rankers/scope.py compare --pair combined3_regroup_top300_<scorer> 300 combined3_regroup_top300 300` for the three
candidates against S1's exported model (`predict/rerank_model_combined3_regroup_top300.json`, md5
`df7fe8ef0e253916777e1e92dc8cae2c`), over the GLACIER-clean dev molecules (`build/rankers/regroup/dev_glacier_clean.txt`:
tier 1 without the final slice `benchmark/frozen/final_slice_t1.txt`, md5 `17a8b76f9649527754297aaee448260f`, never read;
no `--final`): class 1 (refs >= 1), would-be A, would-be B, the regrouped tables (kept and resampled), the expected board
delta at p2B 0, 0.1, 0.2 and 0.3 (p1 0.19, p2A 0.28, the regrouped term the mean of the two tables, joint bootstrap), and
tier 2 out of fold paired through the runs' `oof_<label>.parquet`. Then `rankers/frag3/verdict.py` with the three pairs
(`verdict.json`), whose rule is the second-final rule as the scope, b75 and frag3 reads used it:

**A candidate is adopted if its expected board delta against S1 at a tier-B share of 0.2 is above zero with its 95 %
interval above zero, and its would-be-A and class-1 (refs >= 1) differences are both >= -0.03. Of the adopted candidates
the one with the highest delta at 0.2 wins (a tie at four decimals is broken at 0.3).**

The winner, if any, is registered as `merge_rerank_<label>` with S1's kaggle block plus the dataset `mass-spec-poolprior`
when its scorer reads the table (E and B), its export moved into `predict/`, checked end to end (`benchmark/baselines.py
... --tiers 1`, this branch's own caches, then `rankers/skew.py`: 0 molecules differing, a consistency check), and its
`submission` string begins "NOT A SUBMISSION CANDIDATE: do not submit", as `merge_rerank_combined3_regroup_top300_glacier2`
does: submissions are the user's decision, and the selection bias above applies to S and B whatever they read. If no
candidate passes, this is recorded and nothing is registered.

Reported beside the rule, information only: the standard report of `poolprior_np` alone (`rankers/report.py --top 300`
over the dev set), the single columns' readings, and permutation importances where cheap. Nothing is tuned on a read:
one stacked run per candidate, as pre-registered.

## Score tables at the submitted scope (`--top 300`)

`sh build/rankers/poolprior/run.sh t1 t1r t1rs t2 t2r derive` (a copy of `rankers/poolprior/run.sh`; each stage's log under
`build/rankers/poolprior/logs/`), every poolprior table through `rankers/score.py --scorer poolprior ... --top 300 --processes 8`
after a `--limit 50` smoke run (74,785 rows, 14,935 structures in 3.4 s); the selections' tables derived from them
(`rankers/poolprior/derive.py --top 300`, `build/rankers/poolprior/derived_tables.json`). The record with every table's
path, md5, rows, molecules and seconds is `score_tables.json` (`rankers/poolprior/tables.py`):

| table | rows | molecules | poolprior seconds | poolprior md5 | poolevid md5 | poolstruct md5 |
|---|---|---|---|---|---|---|
| `scores_t1_top300.parquet` (tier 1, all conditions; read on the dev set only) | 3,858,335 | 2,634 | 95.5 | `89cc41d7c99ca0d57a0d26901e44580d` | `03274bb660ebebe45ad5affe6451115c` | `8cf7e80390e290651a9a904f29260185` |
| `scores_t1_retier_top300.parquet` (regrouped, counts kept) | 98,908 | 334 | 13.8 | `c0ae8820d4b5eea4da58ad4daec191e4` | `7fca3c6a96ae7b6714e4c9195c19cc7b` | `af1407bdcd75f5929537c168263ba95f` |
| `scores_t1_retier_resample_top300.parquet` (regrouped, counts resampled) | 98,908 | 334 | 13.4 | `53d29157970c883b1e6231e195ab3354` | `46c31cb47a1613ffbf1e5c3d2024f3db` | `53301120e43ca0936c6ec2347d75a9c4` |
| `scores_t2_top300.parquet` (tier 2, all 3,172) | 4,639,949 | 3,172 | 115.6 | `4679004e69e199bbf890af000f778b93` | `04b1035149decb366f01f389dbb19bc9` | `8ebb85a99bb5fbfe825893c1a5c3f8dc` |
| `scores_t2_retier_resample_top300.parquet` (S1's regrouped training lists) | 901,835 | 3,077 | 107.0 | `de6532f07352f48500da4e3b07efa872` | `8c17cc8b736ff538b9debcd517ca67e7` | `15a5a59c18f4b09b7bdfdac78d7369f7` |

No tier-A key of any table was missing from the shipped table (`evidence_missing_keys` 0 in every manifest); the only NaN
column is `poolprior_stereo` for the structures whose stereo perception RDKit refuses (0.01 % of rows). The structure
priors cost about 0.2 ms per new SMILES on 8 processes (the scorer caches per SMILES; the tier-1 table computed 637,688).

## The standard report (`report_top300_dev.md`, primary `poolprior_np`)

`rankers/report.py --scorer poolprior --primary poolprior_np --keep-ids build/rankers/regroup/dev_all.txt --top 300 --label
top300_dev`; each column orders S4's first 300 alone; the tier-1 sets over the dev set.

| set | n | S5 | `poolprior_np` alone | within-formula MRR, S5 / `np` | S5's near misses: `np` prefers the answer / S5's first guess |
|---|---|---|---|---|---|
| class 1, refs >= 1 | 1,011 | 0.8610 | 0.1031 | 0.8828 / 0.1821 | 0.629 / 0.371 (194) |
| class 2, would-be A | 894 | 0.8404 | 0.0994 | 0.8728 / 0.1668 | 0.630 / 0.370 (181) |
| class 2, would-be B | 242 | 0.6986 | 0.0789 | 0.7832 / 0.1890 | 0.477 / 0.523 (88) |
| class 2, regrouped would-be B (kept) | 232 | 0.1863 | 0.0726 | 0.3306 / 0.1890 | 0.596 / 0.404 (193) |

- **NP-likeness alone is near a random order of the 300** (0.07 to 0.10 against S5's 0.19 to 0.86), and within a formula
  group it is below a coin flip (0.17 to 0.19): same-formula rivals are about as natural-product-like as the answer. What
  it carries is a weak lean in S5's near misses (the answer above S5's first guess in 60 to 63 % of them on the documented
  sets, 48 % on would-be B). `sa`, the counts and the ratios read lower still alone; `sugar` alone reads 0.64 to 0.74 on the
  documented sets only because most candidates tie at 0 and the tie falls back to S4's order.
- **The evidence columns behave as designed on the regrouped molecules.** Alone, each flag reads between S4 and S5 on
  class 1 and would-be A (`in_taxonomy` 0.69 and 0.65, `in_pathway` 0.81: rows with the flag first, then S4's order), and
  below S4 on the regrouped set (`in_coconut` 0.063 and `in_pubchemlite` 0.090 against S4's 0.157): the retiered answer
  carries no flag there, so a flag-first order pushes it behind every flagged decoy. That is the membership artefact the
  tier passing removes from the training rows; whether the trees still learn the flags as answer markers from the plain
  rows is what the stacked read measures.

## The stacked test on the submitted recipe

`sh build/rankers/poolprior/run.sh stack_both stack_evid stack_struct compare verdict`, the commands of the pre-registered
rule (`results/rankers/combined3_regroup_top300_{poolprior,poolevid,poolstruct}/stack.{json,md}`; 410, 472 and 457 s at
12 threads). All three train on the 699 GLACIER-clean tier-2 molecules and the 682 regrouped lists (query weight 0.5) at the
800-round cap, frag2's tier-2 out-of-fold rows from its per-fold tables.

| run | features | tier-2 out of fold 20/40/40 (base 0.4178) | regrouped lists out of fold, class 2 (base 0.1432) | refit rounds |
|---|---|---|---|---|
| S1, as exported (`results/rankers/combined3_regroup_top300/stack.json`) | 29 + 41 | 0.4565 | 0.3509 | 328 |
| **B** S1 + poolprior (both groups) | 29 + 93 | 0.4650 | 0.3834 | 514 |
| **E** S1 + poolevid (the evidence) | 29 + 71 | 0.4657 | 0.3763 | 798 (the cap) |
| **S** S1 + poolstruct (the structure priors) | 29 + 63 | 0.4540 | 0.3790 | 601 |

**The read** (`rankers/scope.py compare`, the command as written in the rule: `compare_s1.json` and `.md`; the rule applied by
`rankers/frag3/verdict.py`: `verdict.json`), each candidate against S1's exported model over the GLACIER-clean dev
molecules (n 485 / 379 / 230 / 220):

| | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| S1 | 0.9195 | 0.8373 | 0.7792 | 0.5767 | 0.5400 |
| B | 0.8023 | 0.7365 | 0.5758 | 0.6128 | 0.5973 |
| B - S1 | **-0.1172 [-0.1393, -0.0952]** | **-0.1008 [-0.1300, -0.0738]** | -0.2034 [-0.2425, -0.1660] | +0.0361 [+0.0118, +0.0629] | +0.0573 [+0.0330, +0.0834] |
| E | 0.7838 | 0.7021 | 0.5604 | 0.6065 | 0.5989 |
| E - S1 | **-0.1357 [-0.1596, -0.1132]** | **-0.1351 [-0.1659, -0.1044]** | -0.2188 [-0.2572, -0.1791] | +0.0298 [+0.0030, +0.0573] | +0.0589 [+0.0364, +0.0846] |
| S | 0.9148 | 0.8470 | 0.7589 | 0.6052 | 0.5817 |
| S - S1 | -0.0046 [-0.0130, +0.0045] | +0.0097 [-0.0024, +0.0226] | -0.0203 [-0.0400, +0.0005] | **+0.0285 [+0.0115, +0.0461]** | **+0.0417 [+0.0252, +0.0614]** |

| expected board delta against S1 (regrouped term: mean of kept and resampled) | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| B | -0.0505 [-0.0620, -0.0399] | -0.0458 [-0.0576, -0.0343] | **-0.0411 [-0.0533, -0.0289]** | -0.0365 [-0.0493, -0.0229] |
| E | -0.0636 [-0.0758, -0.0517] | -0.0592 [-0.0716, -0.0472] | **-0.0548 [-0.0680, -0.0415]** | -0.0503 [-0.0644, -0.0363] |
| S | +0.0018 [-0.0023, +0.0066] | +0.0053 [+0.0005, +0.0103] | **+0.0089 [+0.0035, +0.0146]** | +0.0124 [+0.0061, +0.0192] |

**The rule** (`verdict.json`): **B and E fail** (the board delta at p2B 0.2 below zero, would-be A and class 1 both below
-0.03); **S passes** (the delta at 0.2 above zero with its interval above zero, would-be A +0.0097 and class 1 -0.0046
within 0.03 of S1) and, as the only candidate adopted, **wins and is registered** (below). Nothing was tuned on the read:
one stacked run per candidate, as pre-registered.

### What the three reads say

- **The evidence columns teach the trees tier 2's construction, not the test's.** E loses 0.135 on class 1 and 0.135 on
  would-be A, with `poolevid_in_coconut` the third feature of its booster by gain (0.060 of the total gain,
  `importances_gain.json`, `rankers/poolprior/importances.py`) and `in_chebi` next among its own. The cause is in
  `flag_rates.json` (`rankers/poolprior/flag_rates.py`): on the training tier 94.0 % of the class-2 answers carry
  `in_coconut` against 18.5 % of the decoys, because **tier 2 is COCONUT membership by construction**
  (`benchmark/README.md`); on tier 1's dev would-be-A molecules only 45.7 % of the answers do, while 59.1 % of their
  tier-A decoys do. A tree that learned "in COCONUT, so the answer" on tier 2 pushes the half of tier 1's documented
  answers that are not in COCONUT behind every COCONUT decoy of their window. The other flags point the same way in
  smaller measure (`in_chebi` 68.9 % of tier-2 answers against 60.2 % on tier 1; `in_pubchemlite` the other way, 58.9 %
  against 85.7 %). This is the artefact the brief feared, from the training side: the regrouped rows at 20 % weight
  (where the retiered answer carries no flag) are not enough against 80 % of plain rows on which a flag is an answer
  marker. The regrouped gain of E and B (+0.03 to +0.06) is real and of the same kind as the structure priors' (a
  flagged decoy is a tier-A row, and tier-A rows are pushed up over tier-B answers less often when the trees have the
  flags to tell them apart), but it cannot pay for the documented sets. **Not adopted, and not to be retried as is**:
  the flags would need a training tier whose answers are not selected by database membership (CASMI 2022's molecules,
  item 8 of the review, or the hidden test itself).
- **The structure priors are a small, consistent lean on the tier-B-heavy lists and nothing on the documented ones.** S
  gains +0.029 (kept) and +0.042 (resampled) on the regrouped molecules, where NP-likeness separates the mostly synthetic
  tier-B decoys from the natural-product answer (`flag_rates.json`: median `np` of the answers 0.62 against -0.43 for
  tier-B decoys on tier 1's would-be A; 1.30 against -0.25 on tier 2), and +0.010 on would-be A, -0.005 on class 1,
  -0.020 on would-be B on the plain rows (every interval across zero). The trees use it lightly: poolstruct's 22 columns
  take 2.9 % of the booster's total gain (`np` 0.7 %, `np_gap` and `np_z` 0.55 % each, `sa` 0.4 %, `np_rank` 0.3 %;
  `n_atoms` and `has_s` unused), against 48 % for `s4_rank` and 10 % for `analogue_rank`. On tier 2 out of fold S is
  below S1 on the plain rows (0.4540 against 0.4565) and above on the regrouped lists (0.3790 against 0.3509), the
  pattern of frag3's read: a column family that helps where the answer is a tier-B row and costs a little where it is
  not. The expected board delta at p2B 0.2, +0.0089, is under a third of the board's noise floor and is carried
  entirely by the regrouped term, the reading the selection bias of this page's first rule flatters: tier-A decoys are
  as natural-product-like as the answers (median `np` 0.81 against 0.62 on tier 1, 1.73 against 1.30 on tier 2), so the
  prior cannot tell isomers apart within tier A, and what it does on the test depends on how synthetic the test's
  tier-B answers look, which no benchmark set measures.
- **Both groups together (B) read as E with S's lean added**: the flags' loss dominates (class 1 -0.117, would-be A
  -0.101), the regrouped gain is E's plus a little (+0.036 kept, +0.057 resampled).

## Registration

`rankers/poolprior/register.py --label combined3_regroup_top300_poolstruct --reason "..."`: the variant
`merge_rerank_combined3_regroup_top300_poolstruct` in `predict/merge_params.json`, a copy of S1's (settings, kaggle block
`mass-spec-glacier` and `mass-spec-analogue`, `top` 300, `keep` 350, `scorer_extra.glacier_top_positions` 100) with the
model `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, 601 trees,
92 features: S1's 70 then poolstruct's 22; moved from `build/rankers/poolprior/models/`) and `extra` frag2, glacier,
analogue, poolstruct. poolstruct needs no dataset: it reads the candidates' SMILES and no table, so the kaggle block is
S1's. Every other variant is byte-identical. Its `submission` string begins "NOT A SUBMISSION CANDIDATE: do not submit"
with the reasons of this page (the noise-sized margin carried by the regrouped reading, which every benchmark set
flatters for a structure prior; `tests/test_poolprior.py::test_registered_variant_is_marked_not_a_candidate`). **The
finals stay S1 and combined3.** The exports of E and B stay outside `predict/`
(`build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_{poolevid,poolprior}.json`, md5
`68b55daea260e4e6deb65fb9c49d62a1` and `d444703498f3677062656a3a2f3c0b69`, the md5s `compare_s1.md` records); to reread
them, pass `--model LABEL=PATH` to `rankers/scope.py compare`.

## The skew check and the existing methods

- **The end-to-end run** (`GLACIER_SIM_CACHE=build/rankers/poolprior/sim_cache benchmark/baselines.py --methods
  merge_rerank_combined3_regroup_top300_poolstruct merge_rerank_combined3_regroup_top300 --pool build/pool/pool.parquet
  --pool-tiers AB --label-suffix @poolAB_pp --tiers 1 --processes 8 --fragment-cache build/rankers/poolprior/fragments
  --key-cache build/rankers/poolprior/benchmark_key_cache.parquet`, 20:07 to 20:34; the run record
  `results/rankers/runs_merge_rerank_combined3_regroup_top300_merge_rerank_combined3_regroup_top300_poolstruct.json`):
  GLACIER found all 527,039 simulations cached and wrote no new part; poolstruct took 91.5 s over the six conditions of
  2,634 molecules on 8 processes (the structures computed once under the first condition, then cached), so its Kaggle
  cost for 400 molecules is seconds.
- **The skew check** (`rankers/skew.py --method merge_rerank_combined3_regroup_top300_poolstruct --tier 1 --suffix @poolAB_pp`,
  `results/rankers/combined3_regroup_top300_poolstruct/skew_t1.json`): **0 molecules differing on every condition**
  (class1 0.7128, class1_k1 0.6956, class1_k3 0.6973, class1_k10 0.7051, class2 0.6960, end to end equal to the tables).
  All of tier 1, the final slice and the would-be-3 molecules included: a consistency check, not a reading. For the
  record, S1 in the same run reads 0.727, 0.708, 0.711, 0.717 and 0.702 over the same 2,634 molecules: on the all-molecule
  sets, where the gnps slice's 1,010 would-be-3 molecules are class 3 in disguise and most lists are tier-A-heavy, the
  structure priors cost about 0.01 per condition, consistent with the dev-set reading that they lean only on the
  tier-B-heavy lists.
- **S1's lists unchanged** (`rankers/poolprior/unchanged.py`, `unchanged_s1.json`): S1 ran in the same end-to-end run on
  this branch's code, and its lists equal the pre-push run's on main (3 November,
  `build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_<condition>.csv`) for **2,634 of 2,634
  molecules under all six conditions**. The one change on the serving path, the tier passed to the scorers, is ignored by
  S1's scorers (`tests/test_poolprior.py::test_records_of_the_skew_and_unchanged_checks`).

## The CASMI 2022 held-out read (`results/benchmark/casmi2022/poolprior_rule.md`, `poolprior_reads.{json,md}`)

The read the dev page said the benchmark lacks: the CASMI 2022 set of branch `data-casmi2022`
(`results/benchmark/casmi2022/README.md`), 392 molecules outside the cleaned table, 391 outside MassSpecGym, not selected
by database membership (202 would-be A, 182 would-be B, 8 would-be 3), with S1's recorded served read as the control.
The rule was written and committed first (`poolprior_rule.md`, d74c3eb), the read is logged in
`results/benchmark/casmi2022/reads.log`. S, E and B were served on the CASMI query set through `predict/run.py` exactly
as S1 was (`poolprior_chain.sh`, `poolprior_runs/`: 12 processes, torch and GLACIER on 4 threads, GLACIER's default cache
with every one of the 527,039 simulations cached, this branch's fragment cache; 237, 218 and 234 s), E and B through
temporary variants in the integration worktree's `merge_params.json` with their exports named by absolute path
(`poolprior_runs/temporary_variants.json`; reverted, never committed). `rankers/poolprior/casmi_reads.py` scored the three
submissions with the competition's scorer per group of `benchmark/casmi2022.py`, re-scored S1's recorded submission and
checked it equal to its recorded per-molecule file, and paired each candidate against S1 over the same molecules.

| group | n | S1 | S: poolstruct | E: poolevid | B: poolprior |
|---|---|---|---|---|---|
| new (outside the cleaned table) | 392 | 0.331 [0.296, 0.369] | **0.362** [0.324, 0.402] | 0.337 [0.301, 0.375] | 0.345 [0.306, 0.383] |
| new, would-be A (COCONUT or linked) | 202 | 0.450 [0.399, 0.504] | 0.467 [0.414, 0.519] | 0.432 [0.381, 0.484] | 0.453 [0.402, 0.507] |
| new, would-be B (PubChem only) | 182 | 0.214 [0.168, 0.262] | **0.262** [0.211, 0.316] | 0.247 [0.199, 0.300] | 0.240 [0.193, 0.289] |
| new, eMolecules (synthetic) | 29 | 0.569 | 0.591 | 0.395 | 0.447 |
| in table (class 1) | 105 | 0.827 | 0.804 | 0.762 | 0.764 |

| paired against S1 | new (392) | new, would-be A (202) | new, would-be B (182) | eMolecules (29) | in table (105) |
|---|---|---|---|---|---|
| S - S1 | **+0.0311 [+0.0169, +0.0454]** | +0.0172 [-0.0031, +0.0386] | **+0.0480 [+0.0291, +0.0683]** | +0.0219 [-0.0094, +0.0650] | -0.0231 [-0.0509, +0.0019] |
| E - S1 | +0.0061 [-0.0108, +0.0230] | -0.0180 [-0.0497, +0.0133] | +0.0331 [+0.0201, +0.0491] | **-0.1741 [-0.3148, -0.0469]** | **-0.0657 [-0.1111, -0.0222]** |
| B - S1 | +0.0137 [-0.0020, +0.0297] | +0.0032 [-0.0223, +0.0295] | +0.0259 [+0.0101, +0.0420] | -0.1219 [-0.2403, -0.0168] | -0.0633 [-0.0987, -0.0295] |

Against the dev readings, by the rule's naming (`poolprior_reads.md`, "The structure prior's CASMI reading"):

| candidate | new, would-be B against the dev regrouped gain | new, would-be A against the dev would-be-A reading |
|---|---|---|
| S | +0.0480 [+0.0291, +0.0683] against +0.035: **matches** (the point above it) | +0.0172 [-0.0031, +0.0386] against +0.010: vanishes by the naming (the interval touches zero), the point above the dev value |
| E | +0.0331 [+0.0201, +0.0491] against +0.044: matches | -0.0180 [-0.0497, +0.0133] against -0.135: vanishes |
| B | +0.0259 [+0.0101, +0.0420] against +0.047: falls short | +0.0032 [-0.0223, +0.0295] against -0.101: vanishes |

What it says:

- **The structure prior's gain holds on molecules nobody has seen.** On the PubChem-only natural products, where the
  dev page's regrouped tables are the proxy, S gains +0.048 against the proxy's +0.035; on the whole new set +0.031
  with the interval above zero; on the COCONUT and linked ones +0.017, positive but not resolved by 202 molecules. The
  selection bias the dev page warned of was real on the dev set but did not inflate this reading: CASMI's new molecules
  are a vendor's natural products, half of them PubChem-only, and the prior lifts them over the synthetic tier-B decoys
  of their windows as it did the regrouped answers. The eMolecules synthetics (29) are not hurt (+0.022, wide). The cost
  is on the in-table molecules, class 1 with references, -0.023 [-0.051, +0.002], the dev class-1 reading's -0.005 at a
  size 105 molecules cannot resolve.
- **E's dev loss was tier 1's construction as much as tier 2's.** On CASMI's new would-be-A molecules E reads -0.018
  with the interval across zero, not the dev set's -0.135, because 183 of the 202 are COCONUT compounds (90 %, like the
  training tier's 94 %), so the `in_coconut` split the trees learned is right for them; the loss appears exactly where
  the answer is not a database natural product: the 29 eMolecules synthetics (-0.174) and, as on the dev set's class 1,
  the 105 in-table molecules (-0.066). The hidden test's scope names "natural product analogs and synthetic molecules";
  E's and B's readings on the eMolecules group are what that part of the test would do to them. Nothing here reopens the
  dev page's rejection of E and B.
- **The numbers S1 sits beside.** S1 0.331 on the new molecules against combined3's 0.297 (the CASMI page); S 0.362.
  Each of these new-molecule gains is a tenth of the gap between the dev set's class 2 (about 0.85 and 0.58) and what
  the same classes read here (0.45 and 0.21); the levers that close that gap are the CASMI page's, not this scorer.

## What changed in the code

New (poolprior's own): `predict/scorers/poolprior.py`, `poolevid.py`, `poolstruct.py`; `rankers/poolprior/`
(`build_table.py`, `derive.py`, `tables.py`, `importances.py`, `flag_rates.py`, `unchanged.py`, `register.py`, `run.sh`);
`tests/test_poolprior.py` (10 tests); the registered variant and its export (above); the dataset directory
`build/rankers/poolprior/kaggle_dataset/` (gitignored, 11.7 MB, not uploaded).

Shared files, every change additive and every existing scorer's values as before (the suite, 498 passed and 6 skipped
before and after; the end-to-end run below reads S1 unchanged):

- `predict/scorers/__init__.py`: `MoleculeInput.tier_b`, an optional last field (default None), so every existing
  constructor (the harness, the scorers' scripts, the tests) is unchanged.
- `rankers/score.py`: reads the candidate table's `tier_b` column beside the keys and passes it per molecule; a fixture
  table without the column passes None (`test_score_table_passes_the_tables_tier`).
- `predict/rerank.py`: `Reranker.extra_features` passes each molecule's `tier_b` column of the feature matrix
  (`test_reranker_passes_the_rows_tier`: the probe scorer sees the pool's tiers of S4's keys and a stump on its column
  puts the tier-B rows first).
- `rankers/README.md`: the field in the contract and this scorer's tools.
- `predict/merge_params.json`: the registered variant (every other variant byte-identical).

## Deviations, choices and notes

- **Three score-table directories.** The harness writes a scorer's tables under `build/rankers/<scorer>/`, so the
  selections' derived tables are in `build/rankers/poolevid/` and `build/rankers/poolstruct/` (new directories of this
  branch's own scorers, as frag3's second iteration made `frag3a/` and `frag3r/`); everything else of this branch is under
  `build/rankers/poolprior/`. The derived tables cost 9 s where rescoring would have cost about 12 minutes; the equality
  of derivation and scoring is a test, not an assumption.
- **The selections' manifests carry no `seconds`**: they are derived, and `score_tables.json` says so (`derived_from`).
- **12 XGBoost threads** in the stacked runs, S1's setting, as the brief allowed; every other job ran at 8 processes.
- **Permutation importances were not run** (`rankers/stack.py --importances` permutes over the dev set's rows, slow);
  `importances_gain.json` gives the boosters' total-gain shares instead, which say which columns the trees split on,
  not what they are worth out of sample.
- **The end-to-end run appended nothing to a shared cache**: it read this branch's fragment cache (the shared 15 parts
  hard-linked into `build/rankers/poolprior/fragments/`, `rankers.scope.link_parts`), its own copy of the benchmark's
  key cache (`benchmark_key_cache.parquet`) and GLACIER's simulations through `GLACIER_SIM_CACHE=build/rankers/poolprior/sim_cache`
  (the default cache's 277 parts hard-linked in; a new part, if any, lands there). Inherent to `baselines.py`: twelve
  new submission files `build/benchmark/submissions/<method>@poolAB_pp_t1_<condition>.csv` (new names, nothing
  overwritten).
- **`np_rank`, `np_z` and `np_gap` are order-independent**: the mean and standard deviation behind `np_z` are summed
  over the sorted values (a permutation test found a 2e-16 difference before that), so the tables and the served path
  agree bit for bit whatever the keys' order.
- **A SMILES whose stereo perception RDKit refuses** gets NaN in `stereo` only (0.01 % of rows); every other structure
  column is computed.

## What is left

- **Substance-record counts (PubChem SID-Map, 3.6 GB): skipped, deliberately.** They are count-like and
  documentation-like, so they are honest only through the resample override the regrouped tables apply to `pmid_count`,
  `patent_count` and `n_taxa`, which lives in `predict.merge.PoolCounts` and the retier path and would mean rebuilding
  the shared `_top300` tables (out of this branch's scope). And E's read gives the reason not to: on the training tier
  every class-2 answer is a COCONUT compound with the depositor records that come with it, so substance counts would be
  learned as an answer marker from tier 2's construction exactly as `in_coconut` was, and the resample override corrects
  the regrouped rows only. A documentation column of any kind needs a training tier whose answers are not selected by
  database membership first.
- **The Kaggle dataset `mass-spec-poolprior` is built, not uploaded**, and no registered variant needs it (the winner
  reads no table). It is there for a later use of the evidence table under a training set that can bear it.
- **The structure priors on the board** are the user's decision; the registered variant is not a submission candidate.

## The submission (3 November 2026)

**The user decided on 3 November 2026 to submit `merge_rerank_combined3_regroup_top300_poolstruct` once**, after the
CASMI 2022 held-out read above: as a platform sanity check of the structure-prior scorer path on Kaggle's image (the
NP-likeness and SA models are read from RDKit's own Contrib directory at serving time) and as a candidate for the finals,
read as a sanity check and not as a selector, since both its readings against S1 (dev +0.0089 at p2B 0.2, CASMI +0.031
on new molecules) are under the board's 0.03 noise floor. The variant's `submission` string in
`predict/merge_params.json` says so in place of the "NOT A SUBMISSION CANDIDATE" label of the registration, which was a
procedural label of the pre-registered rule (submissions are the user's decision), not a verdict. The submission's record
is `results/kaggle/README.md`, "The reading of 4 November 2026 (S1 with the structure priors)", written in two parts: the
expectation before the push, the reading after the score. S1 and combined3 stay the finals until the finals rule says
otherwise.

**The score (4 November 2026):** kernel version 16, submission 57972932, **public 0.404**, +0.017 against S1's 0.387:
under the 0.03 noise floor, as both readings said, and on the gaining side of them (dev +0.009 at p2B 0.2, CASMI +0.031
on new molecules give about +0.01 at the probes' shares). The record: `results/kaggle/README.md`, "The reading of
4 November 2026", and `results/kaggle/v16/`.
