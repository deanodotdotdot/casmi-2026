# Isomers for the top-20 formulas: what the two sources offer

Measurements for the stage after the formula scorer ([design note](../../docs/formula-to-isomers.md)): given a
molecule's 20 best formulas, where do the candidate structures come from? Two sources are measured on the dev
tiers: the **known isomers** of each formula (structures that some database already lists), and **generation**
(every constitutional isomer the formula allows). This page is written by `scripts/render_readme.py` from the
records beside it.

## What was read

- **Known structures.** The list is the table the legacy pipeline assembled, `build/pool/pool.parquet`: 93,003,451 structures (COCONUT, the
  spectral libraries' molecules, and PubChem's organic single-component compounds of 150-1,200 Da). It is used
  only as a list of known structures, indexed here by molecular formula (`scripts/pool_formulas.py`, RDKit
  2026.03.3). 89,702,482 entries are usable (neutral, the ten elements, valid under the formula stage's rules),
  carrying 2,781,006 distinct formulas; 3,117,618 are charged or hold another element,
  113,641 are isotope-labelled, 41,436 fail the rules and 28,274 do not parse.
  **bio** below is the subset with a biological annotation (COCONUT, a library molecule, or a PubChem compound with an organism or
  pathway link or a metabolite-database identifier): 1,111,282 usable entries, 177,849 formulas. **all** is every entry.
- **The shortlists** (`scripts/shortlist.py`): each molecule's 20 formulas by the scorer's `llr` (revision 4), ties against
  the answer. A molecule with more than 10,000 formulas was scored on a sample, so its top 20 is rebuilt here:
  - tier 1: 1,990 molecules read from the scores; 36 large tables below 900 Da scored in full here; 5 above it estimated (the answer and every formula with a known structure scored exactly, their ranks scaled from the sample). On the 36 exact ones the estimate names 153 formulas with a known structure in the top 20 against 132 in truth (126 shared) and calls the answer the same way for 34 of 36.
  - tier 2: 2,911 molecules read from the scores; 33 large tables below 700 Da scored in full here; 198 above it estimated (the answer and every formula with a known structure scored exactly, their ranks scaled from the sample). On the 33 exact ones the estimate names 161 formulas with a known structure in the top 20 against 162 in truth (158 shared) and calls the answer the same way for 33 of 33.
- **The sets.** Tier 1 is read without its final held-out slice. Its GNPS uploads are split by where the legacy
  benchmark found the molecule once its own library entry is set aside: in COCONUT or a biologically annotated
  PubChem record, in PubChem only, or in no database (1,010 molecules, the benchmark's stand-in for the test's
  third class). The answer's own entries are left out of every count of isomers: the counts are of rivals.

## Reach: is the answer among the known isomers of the 20 formulas?

| set | molecules | answer's formula enumerated | in the 20 | answer known under its formula | **both** | in PubChem | in COCONUT | in neither | legacy mass window holds it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** (Enveda NP examples, TIMS-Bench) | 188 | 100.0 % | 96.8 % | 98.9 % | **95.7 %** | 100.0 % | 99.5 % | 0.0 % | 98.9 % |
| tier 1, GNPS uploads: in COCONUT or a biological source | 706 | 98.3 % | 80.7 % | 99.3 % | **80.3 %** | 100.0 % | 64.0 % | 0.0 % | 97.0 % |
| tier 1, GNPS uploads: in PubChem only | 242 | 97.1 % | 78.9 % | 100.0 % | **78.9 %** | 100.0 % | 0.0 % | 0.0 % | 95.9 % |
| tier 1, GNPS uploads: in no database | 1,010 | 90.5 % | 69.2 % | 100.0 % | **69.2 %** | 0.0 % | 0.0 % | 100.0 % | 87.8 % |
| **tier 1, all** | 2,146 | 94.6 % | 76.5 % | 99.7 % | **76.3 %** | 52.9 % | 29.8 % | 47.1 % | 92.7 % |
| **tier 2, all** | 3,172 | 99.1 % | 84.5 % | 98.8 % | **83.8 %** | 99.9 % | 100.0 % | 0.0 % | 97.1 % |

- **Both** is the stage's recall at its cut for a lookup of known isomers: the formula is shortlisted and the structure is
  listed under it. Every dev molecule is a library molecule, so the table lists all of them; a molecule *in neither* PubChem
  nor COCONUT is listed only because a library measured it. Under the test's third class (not in PubChem) that entry does
  not exist, and the lookup's reach on those molecules is **0 by definition**; their row shows the formula stage's part alone.
- **Answer known under its formula** misses 2 test-like molecules and 38 tier-2 molecules that the table does list: it files them in a charged form or with another element (2 test-like, 35 tier-2) or isotope-labelled (0 test-like, 3 tier-2), so the entry's formula is not the neutral molecule's. An index built for this stage would file each structure under its neutral form.
- **Legacy mass window**: the entries within 5 ppm of the consensus mass, bio entries out to 10 ppm (the legacy champion's
  candidate set), for comparison.
- **Against the committed recall page** ([pipeline/results](../README.md)): the answer's formula is in the 20 for 182 of the 188 test-like molecules here and 183 there; tier 1 as a whole 1,642 here and 1,642 there. The page scales a sampled molecule's rank from its sample, and this reading scores those tables in full where it can: a 810 Da np answer from rank 9 there to 25 here; a 676 Da gnps answer from rank 21 there to 18 here. Tier 2: 2,679 here, 2,679 there.

### Reach by cut

The same reading if only the first k formulas were used, with the known isomers that k formulas bring (all sources, median / p90).

| set | k = 1 | 3 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| **tier 1, test-like** (Enveda NP examples, TIMS-Bench): answer's formula in the first k | 79.8 % | 88.8 % | 90.4 % | 94.2 % | 96.8 % |
| reach | 79.3 % | 88.3 % | 89.9 % | 93.1 % | 95.7 % |
| known isomers | 721 / 8,590 | 1,094 / 10,808 | 1,260 / 11,212 | 2,062 / 12,437 | 2,831 / 13,713 |
| tier 1, GNPS uploads: in COCONUT or a biological source: answer's formula in the first k | 48.3 % | 61.1 % | 66.1 % | 73.2 % | 80.7 % |
| reach | 48.2 % | 60.9 % | 65.9 % | 72.8 % | 80.3 % |
| known isomers | 303 / 6,040 | 762 / 8,623 | 1,015 / 9,820 | 1,661 / 11,532 | 2,676 / 13,200 |
| tier 1, GNPS uploads: in PubChem only: answer's formula in the first k | 31.8 % | 45.9 % | 52.9 % | 65.3 % | 78.9 % |
| reach | 31.8 % | 45.9 % | 52.9 % | 65.3 % | 78.9 % |
| known isomers | 154 / 2,887 | 428 / 6,486 | 791 / 7,603 | 1,443 / 9,920 | 2,350 / 11,984 |
| tier 1, GNPS uploads: in no database: answer's formula in the first k | 32.6 % | 52.4 % | 58.6 % | 64.4 % | 69.2 % |
| reach | 32.6 % | 52.4 % | 58.6 % | 64.4 % | 69.2 % |
| known isomers | 18 / 578 | 131 / 1,334 | 204 / 1,983 | 266 / 2,757 | 364 / 4,307 |
| **tier 1, all**: answer's formula in the first k | 41.8 % | 57.7 % | 63.2 % | 70.0 % | 76.5 % |
| reach | 41.7 % | 57.6 % | 63.1 % | 69.8 % | 76.3 % |
| known isomers | 79 / 3,462 | 275 / 6,384 | 384 / 7,342 | 543 / 9,073 | 780 / 11,011 |
| **tier 2, all**: answer's formula in the first k | 57.7 % | 70.4 % | 75.2 % | 80.1 % | 84.5 % |
| reach | 57.4 % | 70.0 % | 74.7 % | 79.5 % | 83.8 % |
| known isomers | 220 / 5,957 | 671 / 8,075 | 976 / 8,860 | 1,593 / 10,325 | 2,470 / 11,961 |

## The field: how many known isomers the 20 formulas have

Median / 90th percentile per molecule.

| set | known isomers of the 20, all | bio | formulas of the 20 with a known isomer (all / bio, median) | of the answer's formula, all | bio | legacy mass window | the 20's isomers over the window's entries (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** (Enveda NP examples, TIMS-Bench) | 2,831 / 13,713 | 79 / 210 | 10.5 / 3 | 904 / 9,596 | 70 / 181 | 3,408 / 10,944 | 1.05 |
| tier 1, GNPS uploads: in COCONUT or a biological source | 2,676 / 13,200 | 47 / 217 | 10 / 3 | 772 / 7,865 | 24 / 167 | 3,025 / 10,600 | 1.03 |
| tier 1, GNPS uploads: in PubChem only | 2,350 / 11,984 | 38 / 183 | 9 / 3 | 458 / 4,622 | 12 / 90 | 2,952 / 7,530 | 1.04 |
| tier 1, GNPS uploads: in no database | 364 / 4,307 | 15 / 100 | 8 / 1 | 244 / 1,913 | 23 / 97 | 567 / 4,058 | 0.85 |
| **tier 1, all** | 780 / 11,011 | 29 / 174 | 9 / 2 | 345 / 5,414 | 23 / 138 | 1,402 / 7,894 | 0.95 |
| **tier 2, all** | 2,470 / 11,961 | 55 / 240 | 9 / 3 | 891 / 7,197 | 40 / 213 | 3,218 / 9,806 | 0.98 |

### Where the answer's formula sits in that field

| set | answer's formula in the 20 | it is the first of the 20 with a known isomer (all / bio) | known isomers under formulas ranked above it, all (median / p90) | its isomers' share of the 20's (median) | share of the legacy window's entries with the answer's formula (median) | with one of the 20 | share of the bio entries within 5 ppm with the answer's formula (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** (Enveda NP examples, TIMS-Bench) | 182 | 85.2 % / 90.1 % | 0 / 38 | 43.6 % | 42.6 % | 85.2 % | 89.1 % |
| tier 1, GNPS uploads: in COCONUT or a biological source | 570 | 63.2 % / 74.4 % | 0 / 1,162 | 44.5 % | 30.9 % | 71.6 % | 71.3 % |
| tier 1, GNPS uploads: in PubChem only | 191 | 42.9 % / 56.0 % | 38 / 5,065 | 35.1 % | 23.6 % | 53.8 % | 49.5 % |
| tier 1, GNPS uploads: in no database | 699 | 51.8 % / 82.8 % | 0 / 167 | 59.3 % | 32.2 % | 59.7 % | 86.4 % |
| **tier 1, all** | 1,642 | 58.4 % / 77.6 % | 0 / 733 | 49.4 % | 31.9 % | 64.3 % | 80.0 % |
| **tier 2, all** | 2,679 | 72.8 % / 85.1 % | 0 / 241 | 50.2 % | 34.8 % | 69.9 % | 81.4 % |

### By mass band (Da)

| set | band | molecules | reach | known isomers of the 20, all | bio | of the answer's formula, all | bio | legacy mass window |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tier 1, test-like | 157-300 | 72 | 98.6 % | 6,326 / 18,060 | 111 / 200 | 3,136 / 13,908 | 96 / 176 | 4,236 / 15,242 |
| tier 1, test-like | 300-500 | 82 | 96.3 % | 2,959 / 10,088 | 88 / 266 | 832 / 5,793 | 76 / 226 | 4,233 / 8,198 |
| tier 1, test-like | 500-700 | 23 | 87.0 % | 256 / 794 | 21 / 116 | 91 / 264 | 21 / 116 | 810 / 1,142 |
| tier 1, test-like | 700-900 | 6 | 83.3 % | 61 / 180 | 5 / 17 | 38 / 55 | 5 / 14 | 229 / 288 |
| tier 1, test-like | 900-1200 | 5 | 100.0 % | 42 / 95 | 18 / 23 | 35 / 53 | 18 / 23 | 72 / 111 |
| tier 1, all | 157-300 | 307 | 93.5 % | 8,924 / 22,070 | 107 / 208 | 4,263 / 16,728 | 83 / 188 | 5,750 / 16,680 |
| tier 1, all | 300-500 | 1,262 | 79.5 % | 1,148 / 9,241 | 38 / 179 | 448 / 3,488 | 26 / 133 | 2,176 / 7,218 |
| tier 1, all | 500-700 | 547 | 60.3 % | 243 / 732 | 9 / 41 | 112 / 313 | 11 / 51 | 462 / 1,472 |
| tier 1, all | 700-900 | 25 | 48.0 % | 34 / 135 | 0 / 10 | 25 / 49 | 4 / 19 | 106 / 354 |
| tier 1, all | 900-1200 | 5 | 100.0 % | 42 / 95 | 18 / 23 | 35 / 53 | 18 / 23 | 72 / 111 |
| tier 2, all | 157-300 | 1,114 | 93.8 % | 5,374 / 15,441 | 97 / 242 | 2,670 / 10,638 | 81 / 226 | 3,935 / 12,123 |
| tier 2, all | 300-500 | 1,489 | 83.4 % | 2,719 / 10,574 | 58 / 268 | 884 / 5,219 | 42 / 226 | 4,117 / 9,319 |
| tier 2, all | 500-700 | 358 | 69.3 % | 160 / 837 | 11 / 64 | 71 / 276 | 12 / 69 | 987 / 2,018 |
| tier 2, all | 700-900 | 148 | 54.7 % | 32 / 123 | 2 / 44 | 23 / 108 | 6 / 53 | 181 / 313 |
| tier 2, all | 900-1200 | 63 | 68.2 % | 25 / 92 | 4 / 48 | 14 / 71 | 5 / 50 | 108 / 192 |

## Generation: how many isomers the 20 formulas allow

No exact count is published above 18 heavy atoms, so these are extrapolations (`scripts/isomer_counts.py`): 55 published exact counts
(10-18 heavy atoms; Surge, MAYGEN and OMG/MOLGEN tables) fitted as log10(isomers) = -5.892 + 0.943 x heavy atoms + 0.516 x RDBE (R2 0.904,
residual sd 0.7 in log10), then read at the shortlisted formulas. Counts grow faster than exponentially with size, so a line
fitted at 10-18 atoms and read at 30 understates; read the exponents as orders of magnitude at best. A dash: the band's
shortlists are the estimated ones, which list only the formulas with a known structure.

| set | band | molecules | answer's heavy atoms (median) | log10 isomers of the answer's formula (median) | of the median shortlisted formula | of the smallest shortlisted formula | of all 20 together |
|---|---|---:|---:|---:|---:|---:|---:|
| tier 1, test-like | all | 188 | 24 | 21.5 | 18.3 | 13.0 | 24.1 |
| tier 1, test-like | 157-300 | 72 | 18 | 15.1 | 10.7 | 8.5 | 16.6 |
| tier 1, test-like | 300-500 | 82 | 28 | 24.7 | 21.0 | 17.0 | 27.8 |
| tier 1, test-like | 500-700 | 23 | 42 | 40.4 | 36.8 | 26.7 | 46.6 |
| tier 1, test-like | 700-900 | 6 | 56 | 56.3 | 55.4 | 41.8 | 67.2 |
| tier 1, test-like | 900-1200 | 5 | 73 | 70.2 | - | - | - |
| tier 1, all | all | 2,146 | 32 | 28.3 | 25.0 | 19.6 | 31.5 |
| tier 1, all | 157-300 | 307 | 19 | 15.6 | 12.1 | 9.2 | 17.2 |
| tier 1, all | 300-500 | 1,262 | 30 | 27.1 | 23.9 | 18.3 | 30.2 |
| tier 1, all | 500-700 | 547 | 39 | 34.9 | 32.7 | 26.2 | 40.9 |
| tier 1, all | 700-900 | 25 | 55 | 51.2 | 48.5 | 40.2 | 57.8 |
| tier 1, all | 900-1200 | 5 | 73 | 70.2 | - | - | - |
| tier 2, all | all | 3,172 | 25 | 22.2 | 17.4 | 13.0 | 23.8 |
| tier 2, all | 157-300 | 1,114 | 17 | 13.7 | 10.2 | 8.3 | 15.3 |
| tier 2, all | 300-500 | 1,489 | 27 | 24.3 | 20.7 | 15.4 | 27.7 |
| tier 2, all | 500-700 | 358 | 41 | 38.5 | 35.5 | 26.2 | 44.7 |
| tier 2, all | 700-900 | 148 | 55 | 52.1 | 47.2 | 34.0 | 57.8 |
| tier 2, all | 900-1200 | 63 | 68 | 68.0 | - | - | - |

- **What a notebook can look up.** Generating is not the limit; keying is. 9 hours on 4 vCPUs at 5,500 InChIKeys a second per core
  (measured on this box by the legacy research notes) keys 7.1e+08 structures in all: 1.8e+06 per molecule for 400
  molecules (10^6.25), 8.9e+04 per formula. The share of molecules whose 20 formulas fit that budget together:
  - tier 1, test-like: 0.0 % of 183 molecules with a complete list; the answer's formula is within the published sizes (at most 18 heavy atoms) for 19.7 %; known isomers are 10^-18.8 of the answer's formula's isomers (median).
  - tier 1, all: 0.1 % of 2,015 molecules with a complete list; the answer's formula is within the published sizes (at most 18 heavy atoms) for 5.9 %; known isomers are 10^-25.7 of the answer's formula's isomers (median).
  - tier 2, all: 0.3 % of 2,942 molecules with a complete list; the answer's formula is within the published sizes (at most 18 heavy atoms) for 22.0 %; known isomers are 10^-19.1 of the answer's formula's isomers (median).

## The records

- `pool_formulas.json`: the formula of every known structure, counts by status.
- `shortlist_t1.json`, `shortlist_t2.json`, `shortlist_check_t*.csv`: how each molecule's top 20 was obtained, and the estimate against the exact lists.
- `known_isomers.json`, `known_isomers_t1.csv`, `known_isomers_t2.csv`: the reach and field readings, by set and band, and one row per molecule.
- `isomer_counts.json`: the fit, the published counts' sources, and the extrapolated sizes by set and band.
- The derived tables (`build/isomers/pool_formulas.parquet`, `shortlist_t*.parquet`) are rebuilt by the scripts in the order above.

The stage's own records, read on [the recall page](../README.md) and in [the stage's README](../../formula_to_isomer/README.md):

- `recall_top20_t1.json`, `recall_top50_t1.json`, `recall_top100_t1.json` and the same for tier 2, each with a `.csv` of one row per molecule: the stage's recall at cuts 20, 50 and 100 (`pipeline/formula_to_isomer/recall.py`, on the output of `pipeline/run.py`).
- `recall_plain_top20_t1.*`, `recall_plain_top20_t2.*`: the stage's first run, on the plain top 20 of the shortlists above.
- `cut_compare_t1.json`, `cut_compare_t2.json` (`scripts/cut_compare.py`): the two runs at 20, molecule by molecule.
- `scoring_cost_t1.json`, `scoring_cost_t2.json` (`scripts/scoring_cost.py`): what the scorer costs on the formulas with a known structure against every formula, by mass band, and the check that the two give the same scores.
