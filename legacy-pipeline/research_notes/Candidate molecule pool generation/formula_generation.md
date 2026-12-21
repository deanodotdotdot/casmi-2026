# Generating plausible molecular formulas for natural-product-like molecules (157–1,159 Da): enumeration, plausibility bounds, priors and pre-population

Research date 8–9 November 2026. Web sources were read at the URLs given. Numbers labelled **own measurement** were computed for these notes on the remote. They read the repository's `build/pool/pool.parquet` (93,003,451 rows), `data/competition/train.parquet` and the dev split of `results/evaluation/class3-absent/exp1/cohort.json` (final-slice keys excluded). The scripts are committed beside these notes in `scripts/formula/` (`enum.c`, `fg_sets.py`, `fg_analyze.py`, `fg_halogen.py`, `iso_check.py`, `iso_ratio.py`). Nothing downloaded was executed, imported or unpickled. No repository file other than this one was changed. While I inspected the cohort file's columns, one confirmation-split row (row 0) was printed to the terminal; no confirmation-split row entered any count.

How the own measurements were made, so that they can be reproduced:
- **Formula of a pool row.** Heavy atoms come from the SMILES via the repository's `predict.formula.composition`. Hydrogens are round((exact_mass − heavy mass) / 1.00782503207), and a row is kept only when the residual is under 3 mDa. Rows with any element outside C, H, N, O, P, S, F, Cl, Br, I are excluded: B, Si, Se and metals account for 2,098,209 rows (2.3 %), and 103,317 rows have an unreadable SMILES or an inconsistent H count. Formulas are packed into int64 keys.
- **Sets.** "PubChem" means pool rows with a PubChem CID (`cid > 0`; library-only rows carry `cid = -1`): 3,095,083 distinct formulas. "COCONUT" means rows flagged `in_coconut`: 470,454 rows (446,483 with formula mass 157–1,159 Da) and 93,782 distinct formulas (84,438 in 157–1,159 Da). Tier A has 188,589 distinct formulas, library rows included.
- **Query masses.** 400 masses were drawn from COCONUT rows (seed 20261108), 50 in each band: 157–250, 250–350, 350–450, 450–550, 550–700, 700–850, 850–1,000 and 1,000–1,159 Da.
- **Enumerator.** Own C code: mass-bounded nested loops over I, Br, Cl, S, P, F, O and N, then C, with H solved in closed form. The element ranges are msbuddy's defaults with halogens on: C ≤ 80, H ≤ 150, N ≤ 20, O ≤ 30, P ≤ 10, S ≤ 15, F ≤ 20, Cl ≤ 15, Br ≤ 10, I ≤ 10. One thread per query on the 32-core remote. This is a naive search tree, not a round-robin.
- **Filter stages, applied cumulatively.**
  - S1: Kind and Fiehn rule 1 caps, the higher of the DNP and Wiley values (Table 1). Iodine has no published cap, so 8 was used.
  - S2: the three SENIOR conditions with valences C 4, N 3, O 2, P 5, S 6, H and halogens 1.
  - S3: H/C between 0.2 and 3.1.
  - S4: N/C ≤ 1.3, O/C ≤ 1.2, P/C ≤ 0.3, S/C ≤ 0.8, F/C ≤ 1.5, Cl/C ≤ 0.8, Br/C ≤ 0.8.
  - S5: the HNOPS probability rule (Table 3).
  - S6: RDBE ≥ 0.

  "Plausible" below means passing S1–S6.

## 1. Mass decomposition and enumeration: algorithms, implementations, speed and licences

### Takeaway
Exact enumeration of every formula in a ppm window is a solved, fast problem. Böcker and Lipták's round-robin / extended-residue-table (ERT) algorithm is the standard (SIRIUS `decomp`, CDK, OpenMS/pyOpenMS `RealMassDecomposer`, Rdisop). Even a naive nested-loop enumerator (own measurement) needs a median of 4.3 s per query at 1,000–1,159 Da and 5 ppm with all ten elements. The binding problem is the size of the output, not the speed: a median of 6.6 million raw formulas per window at 1,000–1,159 Da. For a no-internet Kaggle notebook, use our own code or a permissive library (OpenMS BSD-3, CDK LGPL-2.1). SIRIUS's CLI has a reported login gate, and msbuddy's formula lookup is a pickled database with a NIST20-trained ranker.

### Cited Findings
- **Algorithm lineage.** "Böcker and Lipták [4,5] presented an algorithm that requires only little memory and is swift in practice." The 2013 paper adds three engineering techniques: iterative instead of recursive decomposition, an optimised blowup factor, and range decomposition — [Dührkop, Ludwig, Meusel, Böcker, *Faster Mass Decomposition*, WABI 2013, arXiv:1307.7805](https://arxiv.org/abs/1307.7805) ([LNCS 8126, doi:10.1007/978-3-642-40453-5_5](https://dx.doi.org/10.1007/978-3-642-40453-5_5)).
- **Measured speed (2013, Java, Xeon E5645, 20 ppm, all peaks of a dataset).**
  - Orbitrap dataset: 97 compounds, maximum mass 1,153 Da, median 205.
  - Alphabet CHNOPSClBrI: the best algorithm (Iterative+Range) took 66.88 s, against 166.0 min for a naive search tree.
  - Alphabet CHNOPS: 4.71 s against 221.97 s.
  - The best algorithm is 56-fold faster than the search tree for CHNOPS and 150-fold for CHNOPSClBrI, and about 1,000-fold at 1 ppm. The ERT for maximal mass 1,153.395 needs 3.5 MB, against 124 MB for the integer knapsack table — [arXiv:1307.7805, Table 4 and text](https://arxiv.org/abs/1307.7805) (numbers read from the PDF text and the ar5iv rendering).
- **SIRIUS decomposition.**
  - MIST-CF enumerates candidates with "the mass decomposition algorithm embedded within the SIRIUS software (independent module from the rest of their pipeline)", SIRIUS 5.6.3 — [Goldman et al., MIST-CF, JCIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12570388/).
  - A SIRIUS CLI help listing describes `decomp` as "a small standalone tool for decomposing masses with a given deviation, ionization, chemical alphabet and chemical filter" — [blog reproduction of the CLI help](https://analyticalbiotechnology.blogspot.com/2024/04/). This is secondary; I did not read SIRIUS's own help text.
- **SIRIUS licence and status.**
  - AGPL-3.0 since version 4.4.27. The web services (CSI:FingerID, CANOPUS, MSNovelist) are "for academic research and education use only" — [SIRIUS README and LICENSE](https://github.com/sirius-ms/sirius).
  - Latest release v6.5.4 (2026-08-25); repository pushed 2026-11-08 — [GitHub API, releases](https://github.com/sirius-ms/sirius/releases).
- **SIRIUS login conflict.**
  - The docs say: "Fragmentation tree computation and isotope pattern analysis are performed on your local computer and do not require license" — [SIRIUS 6 docs, Account and License](https://v6.docs.sirius-ms.io/account-and-license/).
  - Contradicted in practice: SIRIUS 6.3.3 CLI `formulas`, run while logged out, prints "Login ERROR: Please Login to use the SIRIUS command line tool!". The reporter adds that the 6.3.3 GUI also fails while logged out. The issue is open, filed 2025-11-11 — [sirius-ms/sirius issue #286](https://github.com/sirius-ms/sirius/issues/286).
  - FIDDLE's installer (pinned to SIRIUS 6.5.4) tells users "SIRIUS needs a free account … Log in once" — [FIDDLE install_sirius.sh](https://github.com/josiehong/FIDDLE/blob/main/running_scripts/install_sirius.sh).
- **CDK `MolecularFormulaGenerator`.** "The Round Robin algorithm … is used on most inputs" (Böcker et al. 2008, originally for SIRIUS 3). A full enumeration (Pluskal et al. 2012, MZmine 2) is used "for special cases (e.g. single elements, extremely large mass ranges)" — [CDK 2.13 API](https://cdk.github.io/cdk/latest/docs/api/org/openscience/cdk/formula/MolecularFormulaGenerator.html). Licence LGPL-2.1; Java; repository pushed 2026-11-08 — [cdk/cdk](https://github.com/cdk/cdk).
- **OpenMS / pyOpenMS.**
  - `ims::RealMassDecomposer` "Decomposes a real-valued mass over a real-valued alphabet of Weights, within a configurable absolute mass error". It runs an integer decomposer over each integer mass in the window and drops decompositions outside the error. It supports per-element (min, max) count constraints — [RealMassDecomposer.h](https://github.com/OpenMS/OpenMS/blob/develop/src/openms/include/OpenMS/CHEMISTRY/MASSDECOMPOSITION/IMS/RealMassDecomposer.h).
  - Python bindings `IMSWeights` and `RealMassDecomposer` (for example `getNumberOfDecompositions(mass, error)`) are in `bind_chemistry.cpp` on the develop branch — [bind_chemistry.cpp](https://github.com/OpenMS/OpenMS/blob/develop/src/pyOpenMS/bindings/bind_chemistry.cpp).
  - OpenMS is "released under a three-clause BSD license"; repository pushed 2026-11-08 — [OpenMS LICENSE](https://github.com/OpenMS/OpenMS).
- **Rdisop** (Bioconductor 3.23, v1.72.0, GPL-2, R with C++ via Rcpp). Decomposes "measured masses … into potential element combinations" and ranks them with isotope peaks when available. Authors Pervukhin and Neumann — [Bioconductor Rdisop](https://bioconductor.org/packages/release/bioc/html/Rdisop.html).
- **GenForm** (C++, LGPLv2, last file update 2023-03-01) — [SourceForge](https://sourceforge.net/projects/genform/).
  - Its paper tested 10 compounds up to cyclosporin C (C62H111N11O13, 1,217 u) on an Orbitrap with sub-ppm to 2 ppm errors.
  - With elements H, C, N, O, S, Cl, Br, I at 10 ppm, the windows held 2,699 candidates with at least one carbon for C30H52O26 (828 u) and 135,611 for cyclosporin C.
  - Combining MS isotope and MS/MS match values gave a mean relative ranking position of 0.02366, against 0.159–0.181 for MS isotope match values alone — [Meringer et al., MATCH Commun. Math. Comput. Chem. 65, 259–290 (2011)](https://www.molgen.de/download/pubs/MolFormMsMsMatch.pdf) (text extracted from the PDF).
  - ZODIAC's authors (2020): "GenForm is the only publicly available tool for molecular formula inference besides SIRIUS" — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf).
- **msbuddy (BUDDY) 1.0.0.**
  - Released 2026-11-05 (commit "Release msbuddy 1.0.0 with validated formula APIs and faster annotation"); Apache-2.0 — [Philipbear/msbuddy](https://github.com/Philipbear/msbuddy).
  - `mass_to_formula` and `mz_to_formula` search the bundled neutral formula database (`query_neutral_mass`); they do not enumerate — [query.py](https://github.com/Philipbear/msbuddy/blob/main/msbuddy/query.py). Since 0.3.11 they "only output formulas that pass SENIOR rules" — [changelog](https://github.com/Philipbear/msbuddy/blob/main/changelog.md).
  - Default element ranges: C 0–80, H 0–150, N 0–20, O 0–30, P 0–10, S 0–15, F 0–20, Cl 0–15, Br 0–10, I 0–10, Na/K 0. Halogens are forced to 0 unless `halogen=True`, which is off by default — [main.py](https://github.com/Philipbear/msbuddy/blob/main/msbuddy/main.py), [config docs](https://github.com/Philipbear/msbuddy/blob/main/docs/config.rst).
  - Data and model files are joblib files fetched from GitHub releases: `formula_db_v0.2.4.joblib`, `common_db_v0.2.4.joblib` and `ml_v0.3.0.joblib` — [load.py](https://github.com/Philipbear/msbuddy/blob/main/msbuddy/load.py).
- **molmass** (BSD-3, pushed 2026-11-01) has no mass→formula decomposition. Its public functions are `analyze`, `Formula`, `from_string`, `from_elements`, `from_fractions`, `from_sequence`, `from_peptide`, `from_oligo` and similar — [molmass.py source](https://github.com/cgohlke/molmass).
- **HR2 (Kind and Fiehn, 2007).**
  - The original HiRes generator produced eight billion CHNOPS formulas below 2,000 Da in 29 hours.
  - HR2, with the element count, ratio and probability restrictions, took 455 s and produced 623 million formulas.
  - For Cangrelor (774.95 Da, 8 elements) at 1 ppm, HR2 generated 4,465 formulas in 60 s — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/). HR2's licence and current availability were not verified.
- **CoreMS.** BSD-2-Clause, pushed 2026-10-23, built for FT-ICR formula assignment; not audited further — [EMSL-Computing/CoreMS](https://github.com/EMSL-Computing/CoreMS).
- **MS-FINDER / MS-DIAL.** Repository `systemsomicslab/MsdialWorkbench`, C#, pushed 2026-11-08; the GitHub API reports no licence — [GitHub](https://github.com/systemsomicslab/MsdialWorkbench). Its manual lists LEWIS/SENIOR, element-ratio checks (for example "H/C ratio should be between 0 and 3.33 for 'Common range (99.7%)'") and an element-probability check — [MS-FINDER tutorial](https://systemsomicslab.github.io/mtbinfo.github.io/MS-FINDER/tutorial).
- **Own measurement: speed and raw output of naive enumeration, all ten elements, ±5 ppm, median of 50 COCONUT masses per band.**

| band (Da) | median mass | median ms per query (p90; max) | raw ±5 ppm | S1 rule-1 caps | S2 +SENIOR | S3 +H/C | S4 +hetero ratios | S5 +HNOPS | S6 +RDBE≥0 | CHNOPS-only raw | CHNOPS-only S6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 157-250 | 205 | 0.3 (1; 1) | 70 | 69.5 | 6.5 | 4.5 | 4 | 4 | 3.5 | 12.5 | 1 |
| 250-350 | 318 | 1.8 (3; 3) | 899 | 881 | 48 | 30.5 | 28.5 | 28.5 | 21.5 | 83 | 6 |
| 350-450 | 398 | 6.8 (12; 21) | 3,862 | 3,714 | 196 | 124 | 116 | 114 | 82.5 | 230 | 16 |
| 450-550 | 492 | 27.4 (46; 54) | 15,168 | 14,964 | 508 | 352 | 336 | 330 | 238 | 547 | 37 |
| 550-700 | 611 | 111.3 (211; 272) | 67,689 | 67,352 | 1,582 | 1,272 | 860 | 826 | 563 | 1,362 | 64.5 |
| 700-850 | 766 | 483.1 (798; 989) | 410,286 | 387,960 | 32,092 | 19,633 | 9,095 | 7,701 | 5,888 | 3,482 | 128 |
| 850-1000 | 918 | 1,652.2 (2,613; 2,802) | 2,346,024 | 1,937,104 | 514,194 | 312,758 | 142,357 | 99,948 | 87,094 | 8,940 | 271 |
| 1000-1159 | 1045 | 4,255.8 (6,931; 7,685) | 6,572,926 | 6,257,780 | 1,490,794 | 874,336 | 390,803 | 261,229 | 210,192 | 12,089 | 579 |

### Inferences
- Speed does not decide the choice.
  - At about 4–8 s per 1,000–1,159 Da query, a naive enumerator covers 400 molecules in about a minute on 32 cores (my arithmetic).
  - The literature puts round-robin/ERT 56–150× faster than a naive search tree.
  - What matters is that at high mass the raw window holds millions of formulas, so element caps and the halogen policy dominate both cost and crowding.
- Licence and offline fit for the Kaggle notebook (OSI licence, no commercial restriction):
  - Our own enumerator (about 150 lines; trivially auditable).
  - pyOpenMS `RealMassDecomposer` (BSD-3, if the wheel exposes it).
  - CDK (LGPL-2.1, needs a JVM).
  - Rdisop (GPL-2, needs R).
  - GenForm (LGPLv2, C++; last update 2023).
  - SIRIUS is risky offline because of the login gate (issue #286), and its CLI is AGPL-3.0 Java.
  - msbuddy's lookup tables are joblib pickles, which POLICY.md forbids unpickling. The same formula set can be rebuilt from PubChem and COCONUT formula strings, which we already hold.
- Enumeration is only needed when a window holds no known formula, or as the "novel formula" channel. The rest of these notes shows that known formulas cover most class-3-like answers.

### Gaps
- No primary source gives the single-query time of a round-robin/ERT decomposition at exactly 1,159 Da and 5 ppm over CHNOPSFClBrI. Dührkop et al. plot per-mass times (Fig. 3, log axis), but the values could not be extracted, and their Table 3 peak counts did not parse from the PDF text.
- Not verified: whether the released pyopenms wheel (not only the develop branch) exposes `RealMassDecomposer.getDecompositions`; HR2's licence; GenForm's current build on Linux. Nothing was installed or run.

## 2. Plausibility rules: exact values, validity for natural products above 500 Da, and data-driven limits

### Takeaway
The Seven Golden Rules (Kind and Fiehn 2007) were verified at the source and are tabulated below. They were developed on 68,237 Wiley + DNP formulas (Wiley centred near 400 Da) and reject only 0.6 % of PubChem (2006) formulas. Below 2,000 Da they remove about 80 % of candidates, not 99 %, and they are hard filters. Above 500 Da their own authors say a database is needed, and ZODIAC's authors show that valid, high-confidence natural-product formulas with P, S or halogens violate them. Data-driven alternatives exist only as priors:
- SIRIUS's KEGG-fitted root prior (published parameters);
- MIST-CF's learned formula-only FastFilter;
- BUDDY's skew-normal fits;
- the COCONUT-derived limits measured here.
I found no newer peer-reviewed natural-product-specific bounds table. Own measurement on COCONUT: the rules (1, 2, 4–6 and RDBE ≥ 0) keep 99.8 % of even-parity molecule formulas and at least 99.4 % in every mass band, 1,000–1,159 Da included. So they are valid for natural products above 500 Da, but weak: they cut a 1,000–1,159 Da ±5 ppm window from a median 6.6 M raw formulas only to 210 k. Per-band COCONUT 99.9th-percentile caps are much tighter than the published caps; for example, at 450–550 Da N ≤ 9, P ≤ 2, S ≤ 3, Cl ≤ 4, Br ≤ 4, F ≤ 1 and I ≤ 1.

### Cited Findings
- **Senior's theorem** (as quoted by Kind and Fiehn): "i) The sum of valences or the total number of atoms having odd valences is even; ii) The sum of valences is greater than or equal to twice the maximum valence; iii) The sum of valences is greater than or equal to twice the number of atoms minus 1." Kind and Fiehn test LEWIS and SENIOR "by allowing maximum valence states" (Table 4 uses vN = 5, vS = 6, vP = 5). Using N valence 3 instead lowers the count below 2,000 Da from 623 to 598 million — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).
- **LEWIS rule.** A strictly enforced LEWIS rule flags odd-electron molecules (non-integer RDBE). Radicals such as nitroxides and "all nitroso compounds" would then be disallowed — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).
- **RDBE.**
  - SIRIUS defines RDBE = 1 + ½(2#C − #H + #N + #P − #Cl − #Br − #I − #F). It requires RDBE ≥ 0 (Senior iii) as an "uninformative prior" for the root — [Böcker and Dührkop, Fragmentation trees reloaded, J Cheminform 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/).
  - Kind and Fiehn did not use RDBE as a constraint: "More than 64 substances were found to have negative RDBE numbers" in NIST and Wiley, mostly with Cl or F plus N, O, S or P — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).
- **Nitrogen rule.** For a neutral even-electron molecule it is the parity condition of Senior (i) (inference). I did not fetch a separate primary source for it.
- **Rule 1, element maxima (Table 1), DNP | Wiley; the rule takes the higher value per element** — [Kind and Fiehn 2007, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/):

| mass | C | H | N | O | P | S | F | Cl | Br | Si |
|---|---|---|---|---|---|---|---|---|---|---|
| < 500 Da | 29 \| 39 | 72 \| 72 | 10 \| 20 | 18 \| 20 | 4 \| 9 | 7 \| 10 | 15 \| 16 | 8 \| 10 | 5 \| 4 | – \| 8 |
| < 1,000 Da | 66 \| 78 | 126 \| 126 | 25 \| 20 | 27 \| 27 | 6 \| 9 | 8 \| 14 | 16 \| 34 | 11 \| 12 | 8 \| 8 | – \| 14 |
| < 2,000 Da | 115 \| 156 | 236 \| 180 | 32 \| 20 | 63 \| 40 | 6 \| 9 | 8 \| 14 | 16 \| 48 | 11 \| 12 | 8 \| 10 | – \| 15 |
| < 3,000 Da (DNP only) | 162 | 208 | 48 | 78 | 6 | 9 | 16 | 11 | 8 | – |

  Iodine is not in the table.
- **Rules 4 and 5, element ratios** (45,000 Wiley formulas, 30–1,500 Da; common range covers 99.7 %, extended 99.99 %) — [Kind and Fiehn 2007, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/):
  - Common ranges: H/C 0.2–3.1, F/C 0–1.5, Cl/C 0–0.8, Br/C 0–0.8, N/C 0–1.3, O/C 0–1.2, P/C 0–0.3, S/C 0–0.8, Si/C 0–0.5.
  - Extended ranges: H/C 0.1–6, F/C 0–6, Cl/C 0–2, Br/C 0–2, N/C 0–4, O/C 0–3, P/C 0–2, S/C 0–3, Si/C 0–1.
  - Text: H/C "should not be less than 0.125", and "most typical ratios are found between 2.0 > H/C > 0.5".
- **Rule 6, HNOPS probability** (Beilstein and DNP, < 2,000 Da; Table 3), each condition given as "if … then require":
  - N, O, P, S all > 1: N < 10, O < 20, P < 4, S < 3.
  - N, O, P all > 3: N < 11, O < 22, P < 6.
  - O, P, S all > 1: O < 14, P < 3, S < 3.
  - P, S, N all > 1: P < 3, S < 3, N < 4.
  - N, O, S all > 6: N < 19, O < 14, S < 8.

  Rule 3 is the isotope pattern and rule 7 is the TMS check (GC-MS only) — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).
- **Retention and validation figures** — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/):
  - 432,968 unique formulas from 5 million PubChem compounds (February 2006): "Only 0.6% of these compounds did not pass all rules."
  - Exhaustive CHNOPS formula counts (Table 4), in the order: maximum, with ratio check, with probability check, with probability check plus element-count restriction:
    - < 500 Da: 2,707,540; 1,772,483; 729,617; 724,270.
    - < 1,000 Da: 139,735,355; 87,888,303; 32,555,050; 30,077,741.
    - < 2,000 Da: 7,995,776,805; 4,926,973,096; 1,170,870,061; 623,270,049.
  - "The well-known explosion of chemically possible formulas at higher mass ranges is restricted by around 80% even at 2,000 Da."
  - Simulated ±3 ppm with ±5 % isotope error on 1,200 DNP natural products (92–2,020 Da): correct formula top hit 99 % with the DNP as target database and 84 % with PubChem (10 % false top hit); top 3 with no database 81 % (Table 5).
  - "Up to about 800 Da, the scoring function alone is sufficient to rank the correct formula at the top without use of database queries with an accuracy of 80%."
  - "As a rule of thumb, the ranking function alone works well up to 500 Dalton, but at higher masses a small molecule library is needed."
  - "For novel formulas that are not included in these libraries, the correct elemental composition will be among the top three matches at a probability of 65%."
  - All of these validations assume a measured MS1 isotope pattern (rule 3), which the competition does not provide (see section 6).
- **Development bias** (Kind and Fiehn 2007, Discussion):
  - The rules came from Wiley (~47,000 unique compositions) and the DNP (~31,000), 68,237 combined.
  - "The Wiley mass spectral database … comprised compounds in the range of 100 Da – 700 Da with a maximum at around 400Da."
  - "More specialized databases might be useful to improve element ratio limits if needed for special applications."
- **Validity on natural products** — [ZODIAC reprint, Ludwig et al. 2020](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf), Extended Data Fig. 5:
  - "All but one molecular formula in the dendroides dataset adhere to the Seven Golden Rules … molecular formulas are mainly comprised of CHNO."
  - In diatom and tomato samples, which have P, S and halogens, "numerous molecular formulas do not adhere to the Seven Golden Rules; this includes molecular formulas with high ZODIAC score. We argue that using heuristic filters to exclude 'exotic' molecular formulas will in practice often exclude valid molecular formulas".
- **SIRIUS soft priors, fitted on KEGG (17,529 structures)** — [Fragmentation trees reloaded](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/):
  - Odd sum of valences (radical or intrinsically charged): prior 0.1.
  - Hetero-minus-oxygen-to-carbon ratio (HMOTCR): uniform density 1.8969 on [0, 0.4], then Pareto with x_min = 0.4 and α = 3.1453.
  - Corrected RDBE = RDBE / m^(2/3), normal with μ = 0.1482 and σ = 0.0734.
  - Each "special" element (anything but C, H, N, O): ×0.25 per element present, not per atom.
  - P with (O + S) < 2P: ×0.05. "For more than 99 % of the phosphorus-containing compounds in the KEGG metabolite database, the sum of oxygen and sulfur atoms is at least twice the number of phosphorus atoms."
  - "These priors are no filters". Removing them drops SIRIUS 3's top-1 formula rate from 76.0 % to 68.7 %.
- **Element limits other tools ship.**
  - MIST-CF: C, N, O, H unrestricted; S ≤ 5, P ≤ 3, each halogen ≤ 1. This recovers "96% of formulae in the public NPLIB1 dataset" — [MIST-CF](https://pmc.ncbi.nlm.nih.gov/articles/PMC12570388/).
  - BUDDY's formula database: elements C, H, N, O, P, S, F, Cl, Br, I, Si, B, Se, Na, K; DBE ≥ −5; monoisotopic mass ≤ 1,500 — [BUDDY preprint, Methods](https://www.researchsquare.com/article/rs-1927294/v1).
  - FIDDLE's training filter: elements C, H, O, N, F, S, Cl, P, B, I, Br, Na, K; at most 300 atoms; m/z ≤ 1,500 — [FIDDLE, Nat Commun 2025](https://www.nature.com/articles/s41467-025-66060-9).
- **Own measurement: share of COCONUT molecules, and of distinct COCONUT and PubChem formulas, that pass each cumulative stage, by mass band.** S1 = rule 1 caps; S2 = + SENIOR; S3 = + H/C; S4 = + heteroatom ratios; S5 = + HNOPS; S6 = + RDBE ≥ 0.

| band (Da) | COCONUT molecules: n; S2; S6; S6 if even-parity | COCONUT distinct formulas: n; S2; S6; S6 if even-parity | PubChem distinct formulas: n; S2; S6; S6 if even-parity |
|---|---|---|---|
| 157-250 | 39,245; 98.1 %; 97.5 %; 99.4 % | 4,895; 91.1 %; 87.7 %; 96.2 % | 74,010; 75.4 %; 57.4 %; 75.8 % |
| 250-350 | 96,422; 98.6 %; 98.4 %; 99.8 % | 11,030; 92.7 %; 91.7 %; 98.9 % | 224,566; 82.8 %; 76.5 %; 92.2 % |
| 350-450 | 121,495; 99.1 %; 99.0 %; 100.0 % | 16,204; 95.4 %; 95.2 %; 99.7 % | 422,057; 86.9 %; 84.7 %; 97.4 % |
| 450-550 | 67,860; 99.1 %; 99.0 %; 99.9 % | 14,407; 96.6 %; 96.2 %; 99.6 % | 572,128; 89.2 %; 88.1 %; 98.6 % |
| 550-700 | 45,055; 98.4 %; 98.3 %; 99.9 % | 13,555; 95.9 %; 95.7 %; 99.8 % | 793,435; 91.8 %; 90.9 %; 99.0 % |
| 700-850 | 32,408; 97.8 %; 97.7 %; 100.0 % | 10,924; 94.7 %; 94.6 %; 99.9 % | 467,034; 92.6 %; 91.5 %; 98.7 % |
| 850-1000 | 30,987; 98.1 %; 98.1 %; 99.5 % | 7,710; 95.2 %; 95.1 %; 99.1 % | 294,752; 93.0 %; 91.9 %; 98.2 % |
| 1000-1159 | 13,011; 98.3 %; 98.2 %; 99.9 % | 5,713; 97.4 %; 97.2 %; 99.8 % | 206,185; 94.3 %; 93.0 %; 98.5 % |
| all | 446,483; 98.6 %; 98.5 %; 99.8 % | 84,438; 95.1 %; 94.6 %; 99.4 % | 3,054,167; 90.0 %; 88.0 %; 97.6 % |

Odd-parity formulas (sum of valences odd, i.e. permanently charged species, whose H count derived from the charged mass breaks parity) are 1.3 % of COCONUT molecules, 4.8 % of COCONUT distinct formulas and 9.9 % of PubChem distinct formulas. They account for most S2 failures. S1 (rule-1 caps) keeps 99.97 % of COCONUT molecules, 99.94 % of COCONUT distinct formulas and 99.88 % of PubChem distinct formulas.

- **Own measurement: COCONUT element and ratio percentiles, molecule-weighted over the 446,483 COCONUT pool rows with formula mass 157–1,159 Da, by mass band.**

| band (Da) | molecules | C p99.9 / max | H p99.9 / max | N p99.9 / max | O p99.9 / max | P p99.9 / max | S p99.9 / max | F p99.9 / max | Cl p99.9 / max | Br p99.9 / max | I p99.9 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 157-250 | 39,245 | 18 / 19 | 34 / 36 | 6 / 8 | 8 / 9 | 1 / 3 | 4 / 6 | 2 / 7 | 3 / 6 | 2 / 3 | 1 / 1 |
| 250-350 | 96,422 | 24 / 27 | 44 / 50 | 7 / 11 | 11 / 14 | 1 / 4 | 3 / 8 | 3 / 9 | 4 / 7 | 2 / 4 | 1 / 2 |
| 350-450 | 121,495 | 31 / 34 | 58 / 64 | 8 / 10 | 12 / 16 | 2 / 5 | 3 / 8 | 2 / 10 | 4 / 9 | 3 / 5 | 1 / 3 |
| 450-550 | 67,860 | 40 / 42 | 70 / 80 | 9 / 13 | 16 / 19 | 2 / 6 | 3 / 8 | 1 / 17 | 4 / 12 | 4 / 6 | 1 / 3 |
| 550-700 | 45,055 | 47 / 52 | 87 / 98 | 10 / 14 | 21 / 24 | 2 / 6 | 4 / 7 | 0 / 17 | 4 / 8 | 5 / 7 | 1 / 4 |
| 700-850 | 32,408 | 58 / 63 | 106 / 122 | 12 / 19 | 26 / 30 | 3 / 8 | 4 / 8 | 0 / 6 | 3 / 10 | 4 / 8 | 1 / 4 |
| 850-1000 | 30,987 | 67 / 70 | 124 / 138 | 14 / 21 | 31 / 31 | 3 / 6 | 4 / 8 | 0 / 9 | 2 / 8 | 4 / 8 | 0 / 4 |
| 1000-1159 | 13,011 | 81 / 82 | 148 / 154 | 17 / 21 | 36 / 42 | 4 / 8 | 6 / 7 | 0 / 9 | 2 / 11 | 6 / 8 | 0 / 6 |

| band (Da) | H/C p0.1–p99.9 (max) | N/C p99.9 | O/C p99.9 | S/C p99.9 | P/C p99.9 | Cl/C p99.9 | Br/C p99.9 | RDBE p0.1 / median / p99.9 | RDBE/m^(2/3) p0.1 / median / p99.9 | non-integer RDBE |
|---|---|---|---|---|---|---|---|---|---|---|
| 157-250 | 0.40–2.80 (6.00) | 1.00 | 2.00 | 1.00 | 0.33 | 0.60 | 0.38 | 0.0 / 5.0 / 13.0 | 0.000 / 0.149 / 0.334 | 1.87 % |
| 250-350 | 0.44–2.33 (4.00) | 0.62 | 1.33 | 0.30 | 0.17 | 0.33 | 0.29 | 0.0 / 8.0 / 17.0 | 0.000 / 0.177 / 0.361 | 1.40 % |
| 350-450 | 0.45–2.09 (2.71) | 0.50 | 1.00 | 0.20 | 0.10 | 0.29 | 0.27 | 0.0 / 11.0 / 20.0 | 0.000 / 0.198 / 0.361 | 0.91 % |
| 450-550 | 0.47–2.09 (2.75) | 0.50 | 1.10 | 0.19 | 0.14 | 0.24 | 0.31 | 0.0 / 12.0 / 24.0 | 0.000 / 0.188 / 0.374 | 0.87 % |
| 550-700 | 0.47–2.06 (3.00) | 0.46 | 1.00 | 0.15 | 0.12 | 0.15 | 0.36 | 0.0 / 13.0 / 28.0 | 0.000 / 0.179 / 0.373 | 1.64 % |
| 700-850 | 0.59–2.05 (3.33) | 0.45 | 0.93 | 0.15 | 0.14 | 0.08 | 0.20 | 1.0 / 11.0 / 32.0 | 0.012 / 0.127 / 0.369 | 2.23 % |
| 850-1000 | 0.62–2.00 (2.09) | 0.38 | 0.86 | 0.09 | 0.12 | 0.05 | 0.15 | 2.0 / 10.0 / 36.0 | 0.020 / 0.107 / 0.389 | 1.47 % |
| 1000-1159 | 0.58–1.98 (2.05) | 0.37 | 1.14 | 0.14 | 0.09 | 0.04 | 0.19 | 2.0 / 14.0 / 41.5 | 0.019 / 0.132 / 0.388 | 1.74 % |

- **Own measurement: element occurrence in COCONUT** (470,454 pool rows): any halogen 6.7 % (Cl 4.5 %, Br 2.0 %, F 0.3 %, I 0.2 %); S 8.6 %; P 1.9 %; CHNO only 83.7 %; 99.9th percentile of halogen atoms per molecule = 5. Share of distinct formulas containing a halogen: COCONUT 18.3 %, PubChem (pool, CID > 0) 66.8 %.

### Inferences
- **Reasonable bounds for natural-product-like generation** (my synthesis of the sources and measurements above):
  - Keep SENIOR (ii) and (iii) and the parity condition (even-electron neutral) as hard filters. They are chemistry, not statistics.
  - Use per-mass-band element caps at roughly COCONUT's 99.9th percentile, which are tighter than Kind and Fiehn's Wiley values for N, P, S and the halogens.
  - Kind and Fiehn rules 1, 2 and 4–6 plus RDBE ≥ 0 keep at least 99.4 % of even-parity COCONUT molecule formulas in every band, 99.8 % overall (own measurement), so they are safe as hard filters for neutral natural products. The roughly 1.3 % of COCONUT molecules that fail are permanently charged species. None of the ten test adducts is [M]+, so those are probably out of scope (an inference). But the rules remove little above 700 Da: about 98.6 % of the raw candidates go (6.57 M to 0.21 M at 1,000–1,159 Da), and 210,192 per ±5 ppm window remain.
  - Treat the finer statistics as soft priors in the SIRIUS style: the HMOTCR Pareto, corrected RDBE, the special-element penalty and the P/(O + S) rule.
- **Halogens are the crowding lever.**
  - Only about 6.7 % of COCONUT molecules contain any halogen, against two thirds of PubChem's distinct formulas.
  - At 1,000–1,159 Da, all-element plausible windows are about 360 times the CHNOPS ones (table in section 1 and section 6).
  - A sensible default is CHNOPS plus at most 1–2 Cl or Br, with F and I off unless a fragment, isotope or adduct signal supports them.
- Above 500 Da the rules alone leave tens to hundreds of thousands of formulas when halogens are free. They cannot replace a known-formula restriction or spectral evidence. This agrees with Kind and Fiehn's own "rule of thumb".

### Gaps
- I found no peer-reviewed natural-product-specific (COCONUT, LOTUS or DNP) element-limit table newer than 2007. BUDDY's fitted distributions are in Supplementary Tables 18–19, which I did not read. MS-FINDER's full ratio table (paper SI Table S7) was not read.
- The COCONUT percentiles above are over pool rows (2D-deduplicated, 157–1,159 Da). The DNP is licensed and was not used.

## 3. Learned formula priors and scorers (BUDDY/msbuddy, SIRIUS + ZODIAC, MIST-CF, FIDDLE, newer)

### Takeaway
- **Pure priors (no MS/MS):**
  - the Seven Golden Rules (hard filters);
  - SIRIUS's root prior (analytic, parameters published);
  - MIST-CF's FastFilter, a formula-only network trained on 200,388 biologically relevant formulas, with 99 % top-256 recall;
  - msbuddy's MS1-only path. BUDDY's published ranker is NIST20-trained, and the training data of msbuddy's current ranker is unstated, so treat it as ineligible.
- **What a prior alone achieves:** MIST-CF's "MS1 Only" baseline reaches 62.3 % top-1 on NPLIB1, against 74.1 % with the spectrum.
- **Spectrum-conditioned scorers:** FIDDLE (2025; v2.3.0 of 2026-10-24 adds a timsTOF model trained on the CASMI 2026 training library), MIST-CF (public NPLIB1 weights), SIRIUS fragmentation trees (+ ZODIAC for dataset-level joint assignment) and BUDDY.
- **Eligible and offline:** MIST-CF's public weights and code, FIDDLE's timsTOF checkpoint (provenance needs a check), and our own refits of the SIRIUS priors. FIDDLE's Q-TOF and Orbitrap checkpoints, MIST-CF's NIST variant and BUDDY's ranker are NIST-trained and banned.

### Cited Findings
**FIDDLE** — [Hong, Li, Ye, Tang, Nat Commun 2025](https://www.nature.com/articles/s41467-025-66060-9); [code](https://github.com/JosieHong/FIDDLE)
- **What it does.** A TCN predicts a formula from the binned MS/MS (0.2 Da bins up to m/z 1,500). A breadth-first refinement adds or removes one heavy atom at a time and fixes H to give "formulas that comply with the SENIOR rules and match a target precursor mass within a specified tolerance" (10 ppm Q-TOF, 5 ppm Orbitrap; k candidates, default 5). A second network rescores them.
- **Training data.** "131,224 MS/MS spectra from 15,399 molecules [Q-TOF] and 965,656 … from 28,383 molecules [Orbitrap]" from NIST23, NIST20, Agilent PCDL, MoNA, GNPS and an internal Waters set.
- **Accuracy.**
  - Top-1 88.3 % and top-5 93.6 % on compounds new in NIST23; ">10-fold" faster than BUDDY and "100-fold" faster than SIRIUS.
  - Above 800 Da, top-1 0.642 (Q-TOF) and 0.813 (Orbitrap), against BUDDY 0.427 and 0.684. SIRIUS reached 0.187 on Q-TOF and returned nothing in time on Orbitrap.
  - External top-5 75.1 % (positive) and 66.2 % (negative), 80.0 % and 73.8 % when combined with SIRIUS and BUDDY candidates.
  - A formula-disjoint split costs about 10 %.
- **Licence.** Code Apache-2.0.
- **v2.3.0 (2026-10-24) adds `--instrument_type timstof`.**
  - The release script trains the timsTOF model only on `casmi2026` (the Kaggle `train.parquet`, i.e. the enveda-180 and enveda-np-examples libraries) with a scaffold split, holding `enveda-np-examples` out as the test set.
  - The config says it "trains from scratch (958k spectra, 181k compounds)".
  - The Q-TOF and Orbitrap release jobs list `nist20 nist23` — [train_release_v2.3.sh](https://github.com/josiehong/FIDDLE/blob/main/running_scripts/train_release_v2.3.sh), [fiddle_tcn_timstof.yml](https://github.com/josiehong/FIDDLE/blob/main/msfiddle/config/fiddle_tcn_timstof.yml), [CHANGELOG](https://github.com/josiehong/FIDDLE/blob/main/CHANGELOG.md).
  - Release assets: `fiddle_timstof.zip` 80,529,904 bytes (also Q-TOF and Orbitrap zips) — [release v2.3.0](https://github.com/josiehong/FIDDLE/releases). PyPI `msfiddle` 2.3.0 (2026-10-24), Apache-2.0, Python ≥ 3.8 — [PyPI](https://pypi.org/project/msfiddle/).
- **v2.2 checkpoints** (Q-TOF and Orbitrap, NIST-trained), held-out top-1 per spectrum / per compound: Q-TOF 78.8 % / 82.9 %, Orbitrap 63.2 % / 68.7 %.
- **Known issue:** for molecules below about 200 Da, "a precursor error under 1 mDa can exceed 5 ppm, and the true formula is then not generated" — [CHANGELOG](https://github.com/josiehong/FIDDLE/blob/main/CHANGELOG.md).

**MIST-CF** — [Goldman, Xin, Provenzano, Coley, JCIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12570388/); [code, MIT, last push 2023-09-20](https://github.com/samgoldman97/mist-cf)
- **What it does.** An energy-based Formula Transformer ranks (formula, adduct) pairs given the MS/MS. Candidates come from SIRIUS decomp at 10 ppm. Positive mode only; adducts [M+H]+, [M+Na]+, [M−H2O+H]+, [M+NH4]+, [M]+ and [M−2H2O+H]+.
- **FastFilter, a pure formula prior.** A feedforward network "predict[s] an energy value based solely on the formula — not information about the spectrum", trained on "200,388 chemical formulae extracted from … KNApSAcK, HMDB, KEGG, and PubChem". "We are able to recover the true formula 99% of the time within the top 256 candidates". "Over 15% of spectra have greater than 5,000 formula candidates" with the RDBE filter.
- **Accuracy.**
  - NPLIB1 (10,709 spectra, 8,553 structures, 5,433 formulas; formula-disjoint test): top-1 0.741 trained on NPLIB1 alone, 0.769 with NIST20 added. "MS1 Only" baseline 0.623.
  - Against SIRIUS on NPLIB1: 71 % top-1 formula (80 % joint formula and adduct) against SIRIUS's 48 %. SIRIUS failed on 10.77 % of spectra under 300 s timeouts (mean mass of the failures 700.80 Da).
  - CASMI 2022: joint accuracy 0.862 (0.842 with default parameters).
  - About one third of SIRIUS's wall time.
- **Licence and data.** The public model is trained on NPLIB1 (GNPS-derived). Data are on [Zenodo 8151490](https://zenodo.org/record/8151490) — [README](https://github.com/samgoldman97/mist-cf). The repository's data catalogue records the NPLIB1 MIST-CF weights as CC BY 4.0 — `other_data.md` §5.10 (not re-verified here).

**BUDDY / msbuddy** — [Xing et al., Nat Methods 2023](https://www.nature.com/articles/s41592-023-01850-x); figures below are from the open [preprint](https://www.researchsquare.com/article/rs-1927294/v1)
- **What it does.** "Bottom-up" interrogation: fragment and neutral-loss pairs are searched against a database of 3,514,066 formulas from 26 sources (PubChem 3,507,371; COCONUT 64,404; DSSTox 150,250; NORMAN 40,322; UNPD 28,899; …), stitched together, filtered by SENIOR, and ranked by a LightGBM ranker (MLR) with 38 features (14 MS1, 24 MS/MS).
- **Training data.** "NIST20 was purchased … 25,456 positively ionized and 11,583 negatively ionized unique chemicals". So the published ranker is NIST-trained. The msbuddy changelog says the models were updated in 0.2.0 and 0.3.0 without naming new training data — [changelog](https://github.com/Philipbear/msbuddy/blob/main/changelog.md).
- **Accuracy.**
  - Average +30.1 % top-1 over SIRIUS on MassBank, GNPS, Fiehn HILIC and VF-NPL (24,216 spectra, 11,667 molecules, structure-disjoint).
  - 93.0 % for m/z < 400 and 63.8 % for m/z ≥ 400.
  - Bottom-up candidate spaces are smaller than full decomposition by a mean 42.8 %; by LOWESS 7.9-fold at m/z 400, 12.2-fold at 600 and 20.7-fold at 800. "Misdisposition" (correct formula excluded) is 0.05 %.
- **Status.** msbuddy 1.0.0, Apache-2.0, needs `lightgbm` for annotation — [README](https://github.com/Philipbear/msbuddy).

**SIRIUS (local trees) and ZODIAC**
- **SIRIUS 3.** 76.0 % top-1 formula on GNPS and Agilent data. Ranking PubChem formulas by mass error alone gives 17.1 % top-1 and 59.8 % top-5 — [Fragmentation trees reloaded](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/).
- **ZODIAC** takes SIRIUS's top 50 formula candidates per compound and re-ranks them jointly over the dataset by Gibbs sampling. Results on five datasets — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf), [Nat Mach Intell 2020](https://www.nature.com/articles/s42256-020-00234-6):
  - dendroides (mostly above 700 Da): correct 49.75 % → 96.95 %, "an 16.50-fold decrease in error rate";
  - NIST1950 error 9.57 % → 6.38 %;
  - tomato 4.81 % → 1.48 %;
  - diatoms 12.90 % → 6.45 %;
  - mice stool 32.56 % → 18.60 %.
- **Licence and access.** AGPL-3.0; login status as in section 1.

**Training-data eligibility.** The competition bans NIST, METLIN, mzCloud and vendor libraries "and anything trained on them" (the brief; `POLICY.md`). That excludes FIDDLE's Q-TOF and Orbitrap checkpoints, MIST-CF's NIST variant and BUDDY's published ranker. Both FIDDLE and BUDDY list NIST20 among their training data (above).

**Newer work (2024–2026).** The searches turned up no newer dedicated formula-annotation model than FIDDLE v2.3 and msbuddy 1.0 (both November 2026 maintenance releases). Formula-free structure generators such as MARLIN sidestep formula prediction (already covered in `lab/c3x-lit`).

### Inferences
- **A pure formula prior we can own.** Refit SIRIUS's five root priors, or train a FastFilter-style classifier of "formula seen in COCONUT ∪ tier A versus enumerated decoys in the same window", on our formula sets. Use it to order the enumerated candidates in a window before any spectrum is involved. It is cheap, offline and free of licence problems.
- **Spectrum-conditioned formula scorers worth testing for formula reach:**
  - FIDDLE timsTOF. It is trained on the same timsTOF platform; enveda-np-examples is its test set.
  - MIST-CF NPLIB1.
  - Our existing subformula scorer (`predict/formula.py`).

  Note what `results/rankers/formula/README.md` found: inside the current pool, 99.6 % of the rows above a missed answer share its formula. Formula scoring helps only for answers whose formula is absent or outnumbered by other formulas, i.e. class-3 reach, not class-2 crowding.
- **FIDDLE's timsTOF model is trained on the competition's own training library.** Before any dev reading, its compound split must be intersected with our dev and final-slice molecules, or it will leak.
- **ZODIAC's dataset-level joint assignment** fits the hidden test (about 400 molecules from shared extracts, `lab/c3x-lit` §1), but only through SIRIUS. A reimplementation over our own candidates would avoid the login gate.

### Gaps
- No published accuracy for FIDDLE's timsTOF checkpoint. The release notes and docs give none, and I did not run it. The released checkpoint's training data is inferred from the release script and config, not from a stated provenance record.
- Whether msbuddy 0.3.0's `ml_v0.3.0` ranker was retrained without NIST is not stated anywhere I found. Treat it as NIST-derived.
- BUDDY's peer-reviewed figures may differ slightly from the preprint's; the Nature full text is paywalled.

## 4. Formula novelty: how often do truly new natural products have a formula already in PubChem (or another database)?

### Takeaway
- **New structures mostly reuse known formulas.**
  - Own measurement: **3,494 of 3,547 (98.5 %)** dev molecules of the repository's class-3 absent cohort (structures absent from PubChem and COCONUT) have a formula already present among PubChem compounds in our pool, and 71.1 % have one in COCONUT. The share is 93–99.8 % in every mass band with more than 100 molecules.
  - In BUDDY's repository-scale application, only 226 of 5,191 formulas absent from HMDB/KEGG were absent from PubChem (4.4 %).
- **Database-restricted versus de novo.** Restriction helps most at high mass, where windows explode. SIRIUS restricted to PubChem formulas is "on par" up to 600 Da and better above. FIDDLE loses about 10 % on a formula-disjoint split.

### Cited Findings
- **BUDDY on ARUS libraries** (human plasma and urine, recurrent unidentified spectra): 155,321 spectra; 153,079 (98.6 %) resolved; "5,191 formulae unarchived in HMDB or KEGG at < 5% of the estimated FDR … we discovered 173 and 53 completely novel molecular formulae absent from PubChem in plasma and urine". "Transformations with up to two steps can link 95.4% (plasma) and 100% (urine) of novel formulae to known formulae", and the rest are homologues of known lipids with more than 60 carbons — [BUDDY preprint](https://www.researchsquare.com/article/rs-1927294/v1).
- **ZODIAC:** "We confirmed two novel molecular formulas discovered by ZODIAC which were not contained in PubChem or ChemSpider". Extended Data Fig. 6 lists further candidates with ZODIAC score ≥ 0.98 — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf).
- **SIRIUS 3 restricted to PubChem formulas:** "Up to 600 Da, identification rates are on par with SIRIUS 3 considering all possible molecular formulas. For larger mass, identification rates for the smaller PubChem candidate lists outperform the regular SIRIUS 3". The number of candidate formulas in PubChem peaks in the 400–600 Da bin — [Fragmentation trees reloaded](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/).
- **Kind and Fiehn's DNP subsample:** top hit 99 % against the DNP itself and 84 % against PubChem (2007); "the correct formula … ranked top … about 88% even at extended mass ranges" with PubChem — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).
- **FIDDLE:** a split "by unique chemical formula … decreased by only about 10%" relative to a SMILES split — [FIDDLE](https://www.nature.com/articles/s41467-025-66060-9).
- **BUDDY's meta-score** (database-presence) option raised accuracy by up to 6.2 % on three of four metabolomics datasets — [BUDDY preprint](https://www.researchsquare.com/article/rs-1927294/v1).
- **Own measurement: formula novelty of class-3-like molecules.**
  - Cohort: the dev split of the `c3-absent cohort v1`, i.e. library molecules whose structures are absent from PubChem and COCONUT (`results/evaluation/class3-absent/exp1/`), with final-slice keys excluded.
  - Test: whether each molecule's formula is in the pool's PubChem formula set or COCONUT formula set.

| band (Da) | molecules | formula in PubChem (pool, CID > 0) | pass S1–S6 |
|---|---|---|---|
| 157-250 | 535 | 99.8 % | 99.6 % |
| 250-350 | 1,424 | 99.2 % | 99.1 % |
| 350-450 | 662 | 98.6 % | 99.7 % |
| 450-550 | 340 | 97.1 % | 100.0 % |
| 550-700 | 188 | 93.1 % | 100.0 % |
| 700-850 | 162 | 98.8 % | 100.0 % |
| 850-1000 | 230 | 97.8 % | 100.0 % |
| 1000-1159 | 6 | 66.7 % | 100.0 % |
| all | 3,547 | 98.5 % | 99.5 % |

- Formula also in COCONUT's formula set: 71.1 %.
- The 3,547 molecules have 2,556 distinct formulas, 98.0 % of them in PubChem.
- The 49 cohort molecules that are also tier-1 dev molecules: 95.9 %.
- 4 molecules were skipped because they have an element outside the ten or an unreadable SMILES; no final-slice key was in the dev split.
- Correction made during this work: the pool marks library-only rows with `cid == -1`, not null. A first pass that counted all non-null CIDs as PubChem included the cohort molecules themselves and gave a spurious 100 %. The numbers above use CID > 0.
- Caveat: the cohort comes from GNPS-deposited library molecules (natural-product derivatives such as acyl and amide conjugates and bile-acid and steroid esters, with multiplex-like products removed by rule C6b), not from newly isolated natural products.

### Inferences
- **Generating structures only for formulas already known** (PubChem ∪ COCONUT ∪ library, about 3.1 M distinct formulas in our pool) gives up only the class-3 molecules whose formula is new; the cohort measurement above sizes that loss. Per window, it cuts the formula count from hundreds to hundreds of thousands of plausible formulas (section 6) to a median of 4.5–47.5 known formulas at ±5 ppm. This gives the best reach per added crowding of any formula-level choice.
- **The residual new-formula fraction** can be targeted with mass-difference expansion of known formulas (section 5) rather than blind enumeration. BUDDY's ARUS result (two transformation steps link 95–100 % of new formulas to known ones) suggests that reach.

### Gaps
- No published study measures, for natural products first reported after a database snapshot, how many had a formula already present in that snapshot. The temporal panel (`benchmark/class3_temporal/`) could answer this with older PubChem formula sets, which we do not hold.

## 5. Generating formulas for pre-population (not tied to a query)

### Takeaway
I found no published generative model that samples molecular formulas themselves from a natural-product-like distribution. Formula-level work is either query-time enumeration plus scoring (SIRIUS, BUDDY, FIDDLE, MIST-CF) or formula propagation along mass-difference networks across features of one dataset (NetID, mass-difference networks). The practical answer is:
1. reuse the union of PubChem, COCONUT and library formulas (3.1 M distinct in our pool; BUDDY's curated version 3.5 M);
2. extend it by one to two biotransformation formula differences;
3. enumerate under natural-product caps and priors only for windows that remain empty.

Measured occupancy: Known formulas fill a shrinking share of the plausible window as mass rises. All-element medians: 14 % at 450–550 Da (37 of 238), 0.5 % at 700–850, 0.01 % at 1,000–1,159 (24 of 210,192). CHNOPS-only medians: 29 % (12 of 37), 10 % and 2.8 % (16.5 of 579). A median of 4.5–47.5 PubChem formulas lie within ±5 ppm.

### Cited Findings
- **NetID** (Chen et al., Nat Methods 2021):
  - Generates new candidate formulas "by modifying formulae of known metabolites using characteristic biochemically feasible atom transformations that match observed MS1 mass differences (e.g. 2.016 for 2H)".
  - Seeds come from a database within 10 ppm; extension is accepted within 5 ppm.
  - Global consistency comes from linear programming, which takes "minutes to hours on a personal computer".
  - It needs a whole LC-MS peak table, not single queries — [NetID, PMC8733904](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733904/).
- **Mass-difference networks:** "the formula assignment of an entire network component can be made from a single reliably annotated node". Edges are fixed formula changes, for example CO2 43.98983 and methylation 14.01565 — [Traquete et al., Front Mol Biosci 2022 (review)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9353772/).
- **BUDDY:** novel formulas link to known formulas within one or two transformations in 95.4 % and 100 % of cases (above). BUDDY's formula database curates 26 sources into 3,514,066 formulas ≤ 1,500 Da — [BUDDY preprint](https://www.researchsquare.com/article/rs-1927294/v1).
- **Theoretical versus known formula space** — [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/):
  - Exhaustive CHNOPS formulas below 1,000 Da: 139.7 M, or 30.1 M after rules 1, 2, 4, 5 and 6.
  - PubChem (2006) held 432,968 unique formulas, "27% of all elemental compositions … between 400–500 Dalton".
- **Own measurement: occupancy of the plausible window by known formulas.** Plausible = S1–S6 at ±5 ppm with all ten elements, median per band; the CHNOPS-only columns restrict to formulas without halogens.

| band (Da) | plausible formulas (S1–S6), all elements | of which in PubChem | median share in PubChem | plausible, CHNOPS only | of which in PubChem | median share |
|---|---|---|---|---|---|---|
| 157-250 | 3.5 | 2.5 | 100.0 % | 1 | 1 | 100.0 % |
| 250-350 | 20.5 | 11.5 | 45.2 % | 6 | 4 | 66.7 % |
| 350-450 | 82.5 | 23.5 | 26.8 % | 16 | 7.5 | 46.6 % |
| 450-550 | 238 | 37 | 14.1 % | 37 | 12 | 29.3 % |
| 550-700 | 563 | 31 | 5.8 % | 64.5 | 15.5 | 21.1 % |
| 700-850 | 5,888 | 24.5 | 0.5 % | 128 | 14.5 | 9.7 % |
| 850-1000 | 87,094 | 6 | 0.0 % | 271 | 5 | 3.5 % |
| 1000-1159 | 210,192 | 24 | 0.0 % | 579 | 16.5 | 2.8 % |

Medians are per query over the 50 COCONUT masses per band. Queries with no plausible formula have no dump file and are left out (4 of 50 in 157–250 Da, 2 in 250–350). COCONUT's own formula set holds a median of 1–2 formulas per ±5 ppm window at COCONUT masses.

- **Previously tried here.**
  - Structure-level biotransformation edits (134 edits and pairs; 30 more families added zero reach) and offset seeds — `results/rounds/c3x.md` and `c3-novel30` (per the brief).
  - Hypothetical structure libraries: MINE 2.0, DeepMet, the 67 M RNN library (net-negative because of crowding).
  - None of these were formula-level. A formula-level filter differs from them: only formulas absent from the known set would be new, and the measurements above size how rare those are.

### Inferences
- **For pre-population, the known formula set is the right backbone.** It already contains the formula of most class-3-like molecules (section 4). Per window it holds a median of 4.5–47.5 formulas at ±5 ppm (section 6), against hundreds to hundreds of thousands of plausible enumerated ones.
- **A formula-level expansion that would differ from what was tried:** apply the 134 edit mass differences to formulas, not structures. Add a new formula to the pool only if it is absent from the known set and passes the natural-product caps and priors. Then allocate structure generation (for example formula-constrained generators or isomer enumeration) only to those few new formulas and to the known formulas in the window. This keeps crowding bounded by formula count rather than by structure count.
- **A formula language model is not needed.** The occupancy and novelty numbers say the known set plus a one- or two-step transformation closure covers nearly everything, and a SIRIUS-style prior or a FastFilter-style classifier can rank the rest.

### Gaps
- No published formula-only generative model was found (searches on formula generation, formula priors and natural-product formula distributions). Structure generators such as the RNN library of Tay et al., NPGPT and NIMO imply formula distributions but do not sample formulas directly.
- NetID's code licence and repository were not located; the GitHub search found no `LiChenUCSD/NetID`.

## 6. Candidate formula counts per mass window (mass × ppm), what timsTOF accuracy implies, and information beyond the precursor

### Takeaway
- **Published counts explode with mass.**
  - CHNOPS with LEWIS/SENIOR at 5 ppm: 115 formulas at 500 Da, 538 at 700 and 1,712 at 900. At 1 ppm: 21, 108 and 345.
  - With halogens, windows at about 1 kDa hold 10^5–10^6 formulas: GenForm 135,611 at 1,217 u and 10 ppm; own count a median of 210,192 plausible at 1,000–1,159 Da and 5 ppm.
- **timsTOF accuracy.** The enveda timsTOF library spectra read about +1.7 ppm high (5th–95th percentile −0.24 to +3.44). After the repository's calibration the residual 5th–95th percentile is about ±1.5 ppm. A ±2–3 ppm window around a calibrated mass therefore cuts formula counts by roughly 40–60 % against ±5 ppm.
- **Beyond the precursor.**
  - MS/MS subformula explainability shrinks the space 8–21-fold (BUDDY).
  - An MS1 isotope pattern would remove more than 95 % of false candidates (Kind and Fiehn 2006), but the test gives no MS1.
  - Own finding: the MS2 spectra often keep the M+1 isotope peak, at about natural abundance, so it is a weak carbon-count signal.

### Cited Findings
- **Kind and Fiehn 2006** (CHNOPS, LEWIS and SENIOR, "smart H"; randomly chosen targets), formulas per window by ppm — [Kind and Fiehn, BMC Bioinformatics 7:234 (2006), Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC1464138/):

| mass (Da) | 10 ppm | 5 ppm | 3 ppm | 1 ppm | 0.1 ppm |
|---|---|---|---|---|---|
| 150 | 2 | 1 | 1 | 1 | 1 |
| 200 | 3 | 2 | 2 | 1 | 1 |
| 300 | 24 | 11 | 7 | 2 | 1 |
| 400 | 78 | 37 | 23 | 7 | 1 |
| 500 | 266 | 115 | 64 | 21 | 2 |
| 600 | 505 | 257 | 155 | 50 | 5 |
| 700 | 1,046 | 538 | 321 | 108 | 10 |
| 800 | 1,964 | 973 | 599 | 200 | 20 |
| 900 | 3,447 | 1,712 | 1,045 | 345 | 32 |

  - "A mass spectrometer capable of 3 ppm mass accuracy and 2% error for isotopic abundance patterns outperforms mass spectrometers with less than 1 ppm mass accuracy or even hypothetical mass spectrometers with 0.1 ppm".
  - Isotope abundance "removes >95% of false candidates". With 2 % isotope accuracy at 3 ppm the counts are 3 at 500 Da and 18 at 900 Da.
  - Unique formulas are impossible above 185.9760 Da even at 0.1 ppm, and above 126 Da at 1 ppm (CHNOPS).
- **Other published counts.**
  - Kind and Fiehn 2007 Table 4: exhaustive CHNOPS counts per mass range (section 2).
  - GenForm (elements HCNOSClBrI, 10 ppm, at least one C): 2,699 candidates at 828 u and 135,611 at 1,217 u — [Meringer et al. 2011](https://www.molgen.de/download/pubs/MolFormMsMsMatch.pdf).
  - MIST-CF: more than 15 % of NPLIB1 + NIST20 spectra have more than 5,000 candidates at 10 ppm with the RDBE filter — [MIST-CF](https://pmc.ncbi.nlm.nih.gov/articles/PMC12570388/).
  - BUDDY: generating the whole decomposition space for large masses "can be extremely computationally expensive (up to hours or even days for a single query)" in their pipeline, so they excluded precursors above 1,000 Da from that analysis — [BUDDY preprint](https://www.researchsquare.com/article/rs-1927294/v1).
- **Own measurement: plausible formulas per window** (S1–S6, median of 50 COCONUT masses per band; all ten elements and CHNOPS-only), with the distinct-formula count of the pool's PubChem set in the same windows:

| band (Da) | plausible, all 10 elements: ±5 / ±3 / ±2 / ±1 ppm | plausible, CHNOPS only: ±5 / ±3 / ±2 / ±1 | PubChem distinct formulas (pool, CID > 0): ±5 / ±3 / ±2 / ±1 | COCONUT distinct formulas ±5 / ±1 |
|---|---|---|---|---|
| 157-250 | 3.5 / 2 / 2 / 1 | 1 / 1 / 1 / 1 | 4.5 / 4 / 3 / 1 | 1 / 1 |
| 250-350 | 21.5 / 12.5 / 7 / 5 | 6 / 4 / 2 / 1 | 17 / 9.5 / 6 / 3 | 2 / 1 |
| 350-450 | 82.5 / 52 / 34 / 18 | 16 / 10.5 / 7 / 4 | 31 / 20.5 / 12.5 / 6 | 2 / 1 |
| 450-550 | 238 / 146 / 99 / 48.5 | 37 / 24 / 17 / 8 | 47.5 / 30 / 20 / 9.5 | 2 / 1 |
| 550-700 | 563 / 342 / 228 / 116 | 64.5 / 38.5 / 26 / 13.5 | 36 / 21.5 / 15.5 / 7 | 2 / 1 |
| 700-850 | 5,888 / 3,530 / 2,340 / 1,169 | 128 / 79.5 / 52.5 / 26.5 | 26.5 / 15.5 / 10.5 / 4.5 | 1 / 1 |
| 850-1000 | 87,094 / 52,272 / 34,876 / 17,472 | 271 / 162 / 109 / 57 | 7 / 4.5 / 4 / 2 | 1 / 1 |
| 1000-1159 | 210,192 / 126,138 / 84,155 / 42,091 | 579 / 347 / 233 / 118 | 25 / 15.5 / 9.5 / 5.5 | 1.5 / 1 |

- **timsTOF mass accuracy.**
  - Library timsTOF rows (Kaggle training library, enveda-180), one value per molecule, 182,941 molecules: median +1.72 ppm, 5th–95th percentile −0.24 to +3.44, 93 % positive, none beyond 5 ppm. The bias falls with m/z: [M+H]+ +2.6 ppm below 250, +1.8 at 450–500 and +1.0 above 500.
  - After the per-adduct, per-m/z-band calibration the residual is +0.06 ppm (5th–95th percentile −1.5 to +1.4) — [repository: results/rankers/window/README.md](../../results/rankers/window/README.md).
  - Caveat: the "test spectra" row of that README uses `data/competition/test.parquet`, which `other_data.md` §3 records as a placeholder made of enveda-180 training rows. The hidden test's precursor error itself is unknown.
  - The dev set's GNPS refs-0 records are noisier: 24 % beyond 5 ppm, against 2.3 % on the Enveda slice — [results/gap/window/README.md](../../results/gap/window/README.md).
  - Facility listings give "< 2 ppm" mass accuracy for timsTOF instruments — [OIST](https://oist.jp/node/41273), [UF](https://mass-spec.chem.ufl.edu/instruments/bruker-timstof-pro2-trapped-ion-mobility/). Unverified: seen only as search snippets.
- **How tool authors model mass error.**
  - BUDDY: real precursor deviations follow a Gaussian whose standard deviation is "closer to 1/5 of the common relative mass tolerance", rather than the 1/3 used by Böcker et al. — [BUDDY preprint](https://www.researchsquare.com/article/rs-1927294/v1).
  - FIDDLE and MIST-CF use 10 ppm (Q-TOF) and 5 ppm (Orbitrap) tolerances.
- **MS/MS subformula explanation.**
  - BUDDY: MS/MS-explainable candidate space is 7.9-fold smaller at m/z 400, 12.2-fold at 600 and 20.7-fold at 800 (misdisposition 0.05 %); using MS/MS improved accuracy in every dataset, by up to 34.2 % — [BUDDY preprint](https://www.researchsquare.com/article/rs-1927294/v1).
  - MIST-CF: top-1 rises from 0.623 (no peaks) to 0.673 (1 peak), 0.719 (3), 0.729 (5), 0.754 (10) and 0.774 (50 peaks) — [MIST-CF](https://pmc.ncbi.nlm.nih.gov/articles/PMC12570388/).
  - GenForm's combined MS + MS/MS match value cut the mean relative ranking position from about 0.16 (MS only) to 0.024 — [Meringer et al. 2011](https://www.molgen.de/download/pubs/MolFormMsMsMatch.pdf).
- **Isotope pattern in the competition's MS2 spectra (own measurement on `train.parquet`).**
  - Presence:
    - enveda-180 (200,000 timsTOF spectra): a peak within 10 mDa of the precursor m/z in 46.0 %, an M+1 peak (+1.00335) in 38.7 %, an M+2 peak in 21.7 %.
    - enveda-np-examples (1,184 spectra): 55.6 %, 47.1 % and 3.4 %.
  - Ratio, on 298,044 enveda-180 spectra with both peaks:
    - The median M+1/M ratio is 0.91 times the natural-abundance expectation (1.08 % per C + 0.37 % per N + 0.79 % per S); 10th–90th percentile 0.40–1.45 times.
    - Median ratio by carbon count: 0.126 for C8–13, 0.170 for C14–17, 0.203 for C18–21, 0.241 for C22–25 and 0.303 for C26–29.
    - Spearman correlation with C count: 0.35.
  - Interpretation: the M+1 peak is co-isolated at roughly natural proportion, but the per-spectrum spread is wide. ([iso_check.py and iso_ratio.py in the scratchpad.])
  - The host's cleaning removes only peaks above precursor + 2 Da (`other_data.md` §3), so M+1 and M+2 survive when co-isolated.
  - MS1 isotope patterns are "not in train" (`other_data.md` §5, enveda-180 notes).

### Inferences
- **Window width.** For the timsTOF test, a ±3 ppm window around the precursor mass after the library calibration should keep at least 95 % of answers (calibrated 5th–95th percentile ±1.5 ppm). It holds about 60 % of the ±5 ppm formulas (own table: for example 146 of 238 plausible at 450–550 Da; PubChem 30 of 47.5). ±2 ppm would hold about 40 %, at a small reach cost. These are inferences from library-level calibration; the hidden test's error distribution is unverified.
- **Ranking order of the levers for cutting formula candidates.**
  1. Halogen policy and element caps (factor of about 360 at 1 kDa).
  2. Restriction to known formulas (a median 25 known against 210 k plausible at 1,000–1,159 Da).
  3. MS/MS explainability (8–21×).
  4. ppm width (about 1.7–2.5×).
  5. The MS2 M+1 ratio, a weak C-count prior, about ±40 % per spectrum. Averaging over a molecule's spectra may tighten it (unmeasured).

### Gaps
- Not done: a measurement of the per-molecule averaged M+1 ratio (several spectra per molecule) and of its carbon-count resolution.
- The hidden test's precursor error is unknown, since the public `test.parquet` is a placeholder.
- The "< 2 ppm" vendor figure was not read at a primary Bruker source.
