# The candidate pool

Built by `pool/pubchem.py`, `pool/build.py`; this page by `pool/coverage.py`. Counts: `build_counts.json`, `pubchem_counts.json`.

## Coverage of test-like molecules

Every benchmark molecule is a library molecule and library membership is a tier-A flag, so `tier A` is 100 % by construction;
`linked via PubChem` is the share tier A would reach through PubChem's biology links alone (any flag other than COCONUT and library).

| set | molecules | in pool | in PubChem | linked via PubChem | in neither PubChem nor COCONUT | in_coconut | in_library | in_taxonomy | in_pathway | in_pubchemlite | in_chebi | in_norman | chebi_id | drugbank | hmdb | kegg | lipidmaps | metabolights | metabolomics_workbench |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tier1 np | 245 | 245 | 245 | 236 | 0 | 244 | 245 | 226 | 115 | 228 | 225 | 203 | 224 | 138 | 202 | 187 | 74 | 68 | 228 |
| tier1 tb | 24 | 24 | 24 | 24 | 0 | 24 | 24 | 24 | 6 | 24 | 23 | 20 | 23 | 7 | 23 | 17 | 7 | 4 | 23 |
| tier1 gnps | 2,365 | 2,365 | 1,353 | 933 | 1,010 | 649 | 2,365 | 571 | 138 | 894 | 745 | 656 | 593 | 556 | 573 | 497 | 115 | 66 | 579 |
| enveda-180 (synthetic contrast) | 182,941 | 182,941 | 178,071 | 259 | 4,870 | 51 | 182,941 | 9 | 2 | 233 | 36 | 11 | 35 | 5 | 4 | 1 | 0 | 1 | 6 |

## Crowding of a 5 ppm mass window at the tier-1 molecules' masses

`random order` is the expected MRR@25 and hit@25 of proposing the window in random order when the answer is in it (what `formula_random` does).

| pool | rows | median | p75 | p90 | max | share with at most 25 | random order MRR@25 | random order hit@25 |
|---|---|---|---|---|---|---|---|---|
| tier A | 1,140,414 | 38.5 | 88 | 168 | 686 | 0.382 | 0.160 | 0.630 |
| tier A + B | 93,003,451 | 1908.5 | 4428 | 8503.2 | 43,807 | 0.000 | 0.006 | 0.037 |

## Benchmark anchors with the tier-A pool (MRR@25)

`base` is the benchmark's COCONUT + library pool (721,154 molecules since the cleaned table's admission of 28 October 2026,
721,133 before; every cell rescored that day), `tier A` this pool's tier A; `results/benchmark/*@poolA*`.

| benchmark | method | class 1, base | class 1, tier A | class 2, base | class 2, tier A |
|---|---|---|---|---|---|
| tier 1 | formula_random | 0.178 | 0.143 | 0.178 | 0.143 |
| tier 1 | cosine_padded | 0.539 | 0.534 | 0.099 | 0.085 |
| tier 1 | router | 0.542 | 0.523 | 0.168 | 0.136 |
| tier 2 | formula_random | 0.179 | 0.123 | 0.179 | 0.123 |
| tier 2 | cosine_padded | 0.876 | 0.875 | 0.098 | 0.073 |
| tier 2 | router | 0.866 | 0.862 | 0.144 | 0.102 |

## What it says

- **Natural products are reached by the links.** Of the 245 Enveda natural-product examples, 236 are in tier A through PubChem's biology links alone and 244 are in COCONUT; tier A would hold them without the library.
- **The gnps slice is largely outside every database.** Of its 2,365 molecules, 1,353 are in PubChem at all, 933 are biology-linked, and 1,010 are in neither PubChem nor COCONUT: natural-product derivatives (bile-acid amides and esters, glycoside esters) that are class 3 by the organisers' definition. That slice is the benchmark's proxy for class 3.
- **Synthetic screening compounds are tier B.** Of 182,941 enveda-180 molecules, 178,071 are in PubChem and 259 are biology-linked: a pool that stops at tier A cannot propose a synthetic molecule, which the test's scope includes.
- **Crowding.** A 5 ppm window holds a median of 38.5 tier-A candidates (1908.5 with tier B), so a random order scores an expected 0.160 on tier A and 0.006 on the whole pool when the answer is in the window. Tier B is only usable behind a ranker, and tier A already needs one.
- **The submission default is tier A** (`predict.POOL_TIERS`): the same fill as before with a wider net, at a cost on class 2 that the anchor table shows.
