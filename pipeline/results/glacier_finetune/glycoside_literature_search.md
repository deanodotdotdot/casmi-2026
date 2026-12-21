# Glycoside isomer ranking: methods not tried yet (a literature and web search, 21 November 2026)

**What this page is.** The report of a researcher subagent (Claude Opus 5.5), asked on 21 November 2026 to search the
literature and the web for methods that could improve the ranking of glycoside structures and that the repository had
not tried. It read the repository's records and searched the web; it changed nothing. The report is kept as it was
delivered. **It is evidence to check, not a finding of the repository:** the main session verified three of its
claims about our own files (the analogue term's 200 Da window, the test file's columns, and the 0.64 share in
`gly_more.txt`) and did not open the papers. None of the methods below has been built or measured here.

---

**Summary.** The strongest lead is to judge glycoside candidates by their **aglycone**, the part left when the sugars
are removed. Published work and our own records both show that the aglycone's own fragment ions carry the identity of
the molecule. Our current terms do not read that part of the spectrum on its own.

The largest kind of glycoside failure is "isomeric aglycone, same split of the atoms": 37% of the development
failures and 53% of the external-check failures. In those failures, the median share of the query's peak weight that
lies below the aglycone ion is 0.64. That share is in `gly_more.txt` in the failure study's `build/isomer_chemistry/`
folder.

The three methods I would try first:
1. **Aglycone-level relatives in the analogue term.** It is cheap, it attacks the largest kind of failure, and both
   the literature and our own probe show a strong signal.
2. **Matching the aglycone part of the query against a simulation of each candidate's aglycone.** It reaches
   candidates that have no relative in the library.
3. **A prior on glycosylation patterns built from COCONUT.** It is cheap and covers the failures where the spectra
   barely differ: another attachment site, another linkage between sugars, isomeric sugar units.

**Expected size.** Glycosides are about one molecule in six. A gain of +0.06 in glycoside MRR moves the overall score
by about +0.01. That is under the board's noise of 0.03, so none of these methods alone reaches 0.5.

**What the query file offers.** I read the schema of `test.parquet` with a parquet parser. It holds only the spectrum
identifier, the peaks, the base-peak intensity, the adduct, the ion mode, the instrument, the precursor m/z and the
collision energies. There is no CCS, no retention time and no MS1 isotope pattern, so the CCS and retention-time leads
are closed. The adduct set per molecule is there, but the adduct-propensity term was already tried.

## 1. Aglycone-level relatives in the analogue term

1. **What it is.** For each glycoside candidate, find library spectra of its aglycone, and also of other glycosides
   built on the same aglycone. Compare them with the part of the query below the aglycone ion. Then credit candidates
   by the identity of their aglycone instead of by Tanimoto on the whole molecule.
2. **Sources.**
   - Rodríguez et al., *Anal Chem* 2023 (full text opened). They studied 71 glycoside/aglycone pairs. The sugar-loss
     ion appeared for only 68% of glycosides, but "most aglycone MS/MS product ions were conserved". They searched a
     library of 3,057 aglycone spectra with sugar mass shifts from +133 to +324 Da added to the precursor. The right
     answer was first for 28/71, in the top 5 for 54/71 and in the top 10 for 61/71. That library did not separate
     sugar-position isomers: 12/71 came out as a "near identical isomer".
   - Li et al., *J Pharm Biomed Anal* 2023 (abstract read). "Glycosides sharing identical aglycones produced the same
     MS3 spectra for Y0+", while isomeric aglycones gave different spectra.
   - Huber et al., *Anal Bioanal Chem* 2022. They cut the spectrum below the aglycone mass and searched an aglycone
     library: 75 glucuronides annotated.
3. **Why it fits our failure.** Our earlier probe put the right aglycone first among isomers for 55% of library
   glycosides, against 17% by chance. Our current analogue term cannot do this, for two reasons:
   - The search window is 200 Da (`WINDOW_DA` in `analogue.py`), so it never retrieves the aglycone of a diglycoside
     (294 to 324 Da) or of a glycoside with sugars at two or more sites. Those glycosides have the lowest MRR on the
     external check (0.412).
   - Its Tanimoto is computed on the whole molecule, where the sugar atoms dominate. The substructure form credits
     only a free aglycone among the first 5 relatives.

   **What would make it fail:**
   - **Coverage.** A free aglycone has a library spectrum for only 28% of the failing external glycosides, and the
     coverage that other glycosides of the same aglycone add is unmeasured.
   - **Energy.** Our own transplant probe compared 66 aglycone/hexoside pairs at the same collision energy. The median
     cosine was 0.03 to 0.09, and only 16% of the aglycone's intensity fell at peaks the glycoside shows. Rodríguez
     compared at a high energy (65 NCE). So compare the query's highest-energy spectrum, use only the peaks below the
     aglycone ion, and remove the aglycone ion itself and the sugar ions.
4. **What it needs.** The library and COCONUT, which we already hold, and RDKit deglycosylation. `_glycosidic` and
   `_aglycones` already exist in the `exp-fragment-rules` worktree. A small precomputed table of aglycone keys. It
   runs offline in minutes.
5. **Cheapest test.**
   - First, 1 to 2 hours: count the development and external glycoside answers whose aglycone key occurs in any other
     library molecule, free or glycosylated.
   - Then, about 1 day: add an `analogue_form` with sugar-sum shifts and the aglycone relation, fit `an` only on the
     development folds, and read the external check once.
6. **Confidence: medium.** Not verified: the gain in coverage, and whether spectra of other glycosides on the same
   aglycone work as well as the free aglycone's spectrum.

## 2. Matching the aglycone part of the query against a simulated aglycone

1. **What it is.** Cut the query at the aglycone ion and set the precursor to that ion. Compare the result with
   GLACIER's [M+H]+ simulation of each candidate's aglycone, not of the whole glycoside. A second form compares the
   ranker's embedding of the cut spectrum with its embedding of the aglycone structure.
2. **Sources.** Li 2023: the MS3 spectrum of the aglycone ion "agreed with MS2 spectra of [A+H]+". Huber 2022 used the
   same move of the precursor to the aglycone mass. I found no paper that simulates the aglycone in place of the
   glycoside; that part is my inference.
3. **Why it fits.** It reaches candidates with no library relative. In our study, GLACIER's cosine falls with size:
   for glycosides over 60 heavy atoms it is 0.30 against 0.48 on the development folds, and 0.15 against 0.31 on the
   external check. A smaller molecule should be easier ground for the simulator.

   **What would make it fail:** GLACIER is weak on unseen molecules (cosine about 0.2). The ranker also prefers the
   wrong isomer among non-glycoside aromatics (83% of those failures), so the ranker form may inherit that weakness.
4. **What it needs.** GLACIER as it is now, run only on glycoside molecules, with repeated aglycones simulated once.
   That adds roughly a sixth of GLACIER's 3,400 s on Kaggle.
5. **Cheapest test.** Half a day to a day. On the 404 development glycosides the ranker never saw, compare the share
   of molecules where the answer's aglycone comes first by the aglycone simulation against the share by the
   whole-glycoside simulation. Read the 159 failures apart from the 245 at place 1.
6. **Confidence: low to medium.**

## 3. A glycosylation-pattern prior from COCONUT

1. **What it is.** Split each candidate into its aglycone, its sugar units, the atom each sugar is attached to, and
   the linkage between sugars. Score each candidate by how often COCONUT holds that pattern for that class of
   aglycone.
2. **Sources.** The Sugar Removal Utility (Schaub et al., *J Cheminform* 2020; MIT licence according to a project
   listing) and its analysis of COCONUT's sugar residues (*Biomolecules* 2021). I could not extract that paper's
   numbers. Rodríguez gives 11.9% of COCONUT as glycosylated.
3. **Why it fits.** It covers the failures where the spectra barely differ. As shares of glycoside failures
   (development / external):
   - another attachment site: 9% / 8%;
   - another linkage between sugars: 5% / 4%;
   - one chain against separate sites: 3% / 3%;
   - isomeric sugar units: 13% / 5%.

   **What would make it fail:** our prior already favours the rival in 43% / 64% of failures, and priors based on
   documentation have failed to transfer before.
4. **What it needs.** The COCONUT CSV (on disk, CC0) and an offline table. It is fast.
5. **Cheapest test.** Half a day. Count patterns with the molecule itself left out, fit one weight on the development
   folds, and read the pairs in these relations apart from the rest.
6. **Confidence: low to medium.**

## 4. A decisive rule for the aglycone and sugar-loss ions

1. **What it is.** List each candidate's ions after the loss of each set of terminal sugars, the aglycone ion
   included, in both polarities and from the formate and ammonium reference ions. Give a fixed likelihood ratio only
   to the ions that one candidate has and its rivals lack.
2. **Source: our own study.** When two candidates' aglycone ions differ and the query shows only one of them, it is
   the answer's in 19 of 23 development pairs and 107 of 121 external pairs. The ranker still favoured the rival in
   74% and 83% of those pairs. This is a reweighting of evidence the fragment term already has: the
   aglycone-as-fragment rule gained +0.004 on CASMI 2022 glycosides.
3. **Why it fits.** It targets the "other split of atoms between aglycone and sugars" failures (10% / 14%) and part
   of "one chain against separate sites". It is a small class, and the ranker's lead in these cases is large (median
   +4.9 on the external check).
4. **What it needs.** RDKit only.
5. **Cheapest test.** A few hours on the development folds.
6. **Confidence: low to medium.**

## 5. Negative-mode rules for the sugar's attachment site on flavonoid O-glycosides

- **Sources.**
  - Yang et al., *Rapid Commun Mass Spectrom* 2014: 69 flavonoid O-glycosides on an ion trap. A radical aglycone ion
    forms from 3-O, 3,7-di-O and 3,6,7-tri-O flavonols, and "was not observed for the other subtypes". Sugars linked
    1→2 give more of it than 1→3 or 1→6.
  - Hvattum & Ekeberg 2003 (abstract only): flavanone 7-O-glycosides give no radical.
  - Beszterda & Frański, *Phytochem Anal* 2021: 5-O-glycosides give no radical aglycone ion.
- **Why it fits, and the limit.** Negative-mode spectra are 44% of the glycoside query spectra, but this applies only
  to flavonoids within the attachment-site class, which is a few molecules.
- **Cheapest test.** One day. Measure the radical-to-even ratio by site in the library's negative spectra and check
  how well it separates the sites.
- **Confidence:** medium that the signal exists, low that it moves the score.

## 6. Ranker fine-tune on glycoside spectra made from aglycone spectra (GPU)

- **What it is.** Build training pairs from library aglycone spectra with sugar-shifted ions, paired with COCONUT
  glycosides on that aglycone. Add hard negatives that keep the same sugars on an isomeric aglycone.
- **Sources.** Rodríguez's glycoside library made this way worked for searching (61/71 in the top 10). Our fine-tunes
  on simulated spectra helped twice. The warning is the transplant result in item 1: at the same energy the two
  spectra match poorly.
- **Cost and confidence.** About 2.5 GPU hours per run on Modal. Confidence low.

## Leads checked and rejected

- **CCS, retention time, MS1:** not in the test file (schema read). The 2026 cyclic ion-mobility study of glycosylated
  (iso)flavonoids depends on CCS.
- **Energy-resolved breakdown curves:** the only recent source (Jiang & Gates 2024) is on aglycones, with energy ramps
  of 0 to 50 eV. The test has one to three energies per molecule, often merged.
- **C-glycoside losses of 90 and 120 Da:** Rodríguez saw these ions at 0.8% abundance or less. The rules for 6-C
  against 8-C disagree between sources. C-glycosides are 1 of 159 development failures.
- **Linkage rules in positive mode:** Cuyckens 2001 (abstract) says they work only for flavone O-diglycosides.
- **Sodium-adduct rules:** only 13 of 255 glycoside spectra are [M+Na]+.
- **MassKG (CSBJ 2024):** it scores which peaks a structure explains, like our fragment term (33 variants failed). It
  was not evaluated on isomers, and the article states no licence.
- **Vision transformer for flavonoid glycoside isomers (Plants 2024):** a classifier over a fixed set of standards,
  not a ranker of unseen structures.
- **CandyCrunch:** for glycans, not small-molecule glycosides.
- **MS2LDA 2.0:** its sugar-loss motifs are presence features that the loss term already covers.
- **MARASON (ICML 2025):** 27–28% against 19% top-1, but on NIST data with weights trained on NIST, which is banned;
  retraining it is a GPU project.
- **Rodríguez's GitHub library:** built from the Vaniya/Fiehn natural-products library, which we already hold.
- **New timsTOF glycoside data:** none found, consistent with the survey.
- **SIRIUS CSI:FingerID and CANOPUS:** they need a web service.

## Ledger items the literature suggests were tested too narrowly

1. **The analogue window of 200 Da.** It excludes the aglycone relatives of diglycosides; Rodríguez used shifts up to
   +324 Da.
2. **The analogue similarity variants.** Every one was on the whole molecule or its Murcko scaffold, which keeps the
   sugar rings. None was at the level of the aglycone.
3. **The fragment rules "aglycone as one fragment" and "two-site".** They only add the aglycone ion's mass, which is
   the same for the answer and the rival in the largest kind of failure. The literature puts the evidence in the ions
   below that mass.
4. **The transplant probe.** It compared spectra at the same collision energy. Rodríguez compared at a high energy,
   and the title of one of his supplementary figures says the match score rises with energy; I did not see those
   numbers.
5. **FIORA's negative-mode term.** It was closed at the overall mix of 7% negative-only molecules. Among glycosides,
   44% of the query spectra are negative, and 52% of the failing external glycosides are negative-only. Note that
   FIORA was also weak on Enveda's negative spectra.

## Sources

- Rodríguez EP et al., *Anal Chem* 2023, 95:10618, doi 10.1021/acs.analchem.3c00957 — full text opened:
  https://escholarship.org/content/qt3xk387z0/qt3xk387z0.pdf
- Li T et al., *J Pharm Biomed Anal* 2023, 234:115559 — abstract via Europe PMC:
  https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:37393693%20AND%20SRC:MED&resultType=core&format=json
- Huber C et al., *Anal Bioanal Chem* 2022, 414:2629 — abstract via Europe PMC:
  https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC8888480&resultType=core&format=json
- Zhang X et al., *Anal Chem* 2022, 94:16604 — https://api.openalex.org/works/doi:10.1021/acs.analchem.2c02362
- Yang WZ et al., *Rapid Commun Mass Spectrom* 2014, 28:385 —
  https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1002/rcm.6794&resultType=core&format=json
- Beszterda M, Frański R, *Phytochem Anal* 2021, 32:433 —
  https://agris.fao.org/search/en/providers/122535/records/65dfe43363b8185d9cafcae5
- Hvattum & Ekeberg 2003, abstract only via search — https://scilit.net/publications/44ae37fb0a5649512dcf9403c1b80a52
- Sugar Removal Utility (Schaub 2020), seen in search — https://jonasschaub.github.io/SugarRemoval ; COCONUT sugar
  analysis (Schaub 2021), doi 10.3390/biom11040486
- MassKG (Zhu et al., CSBJ 2024) — https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11415640/fullTextXML
- Seen in search only, not opened:
  - Vision transformer paper — https://mdpi.com/2223-7747/13/23/3401
  - MS2LDA 2.0 — https://www.biorxiv.org/content/10.1101/2025.06.19.659491.full.pdf
  - MARASON — https://arxiv.org/abs/2502.17874v1
  - Cuyckens 2001 — https://repository.uantwerpen.be/link/irua/71492
  - Jiang & Gates 2024 — https://www.mdpi.com/1420-3049/29/22/5246
- Our own records:
  - The failure study's tables in `/home/dean/mass-spec-study-isomer-chemistry/build/isomer_chemistry/`: `gly_read.txt`,
    `gly_more.txt` and `transplant/`.
  - The analogue search and its variants: `pipeline/isomer_rank/analogue.py` and
    `pipeline/results/isomer_rank/analogue_variants.md`.
  - The fragment-rule readings: `/home/dean/mass-spec-exp-fragment-rules/build/fragment_rule_variants/read.txt` and
    `read_external.txt`.
  - The schema of `data/competition/test.parquet`.

One web record (OpenAlex) held text asking an AI to create and email an API key. The researcher ignored it.
